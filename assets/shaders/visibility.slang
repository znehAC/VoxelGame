// ara-engine #44: visibility pass — one ray per pixel, voxel DDA into a G-buffer
//
// The walk is the GPU twin of `src/world/Raycast.cpp` (two-level Amanatides–Woo):
// clip the ray to the world AABB carried in the UBO (before the top grid is
// consulted, so a ray that leaves the loaded world misses instead of reading the
// wrapped terrain of the opposite edge), walk bricks by the 128^3 top grid,
// skip bricks with no solid voxel, then walk the 8^3 voxels of a brick by
// occupancy + material id. The first solid voxel writes the G-buffer.
//
// The image is time-independent: the same camera and world produce the same
// G-buffer however many frames the run stepped.

struct FrameConstants
{
    float4x4 view;
    float4x4 proj;
    float4x4 invViewProj;
    float4 cameraPos;     // xyz = eye in metres, w = simulated seconds
    float4 clearColor;
    int4 worldMinBrick;   // inclusive brick AABB, min > max on an axis = empty
    int4 worldMaxBrick;   // inclusive
};

[[vk::binding(1, 0)]] ConstantBuffer<FrameConstants> g_frame;
[[vk::binding(2, 0)]] StructuredBuffer<uint> g_topGrid;   // 128^3 brick indices (ring)
[[vk::binding(3, 0)]] StructuredBuffer<uint> g_pool;      // 2 voxels per u32, Morton order
[[vk::binding(4, 0)]] StructuredBuffer<uint> g_occupancy; // 512 bits per brick
[[vk::binding(5, 0)]] StructuredBuffer<uint4> g_headers;  // .z = solid voxels in the brick
[[vk::binding(6, 0)]] RWTexture2D<float> g_depth;         // R32F, linear view depth (m)
[[vk::binding(7, 0)]] RWTexture2D<float> g_distance;      // R32F, euclidean distance (m)
[[vk::image_format("rgb10a2")]] [[vk::binding(8, 0)]] RWTexture2D<float4> g_normal; // A2B10G10R10_UNORM packed
[[vk::image_format("r16ui")]] [[vk::binding(9, 0)]] RWTexture2D<uint> g_material; // R16_UINT, voxel id

static const uint kGridSize = 128u;
static const uint kBrickEmpty = 0xffffffffu;
static const int kBrickSize = 8;
static const int kBrickVolume = 512;
static const uint kWordsPerBrick = 256u;
static const uint kOccupancyWordsPerBrick = 16u;
static const float kVoxelSize = 0.05; // metres
static const float kInfinity = 1e30;
static const float kDirectionEpsilon = 1e-8;
static const float kEntryEpsilon = 1e-4; // voxel units, nudges off a boundary

uint wrapGrid(int value)
{
    int wrapped = value % int(kGridSize);
    return uint(wrapped < 0 ? wrapped + int(kGridSize) : wrapped);
}

// Same layout as BrickMap::topGridIndex: x fastest, then y, then z, wrapping at 128.
uint topGridIndex(int3 brickCoord)
{
    const uint x = wrapGrid(brickCoord.x);
    const uint y = wrapGrid(brickCoord.y);
    const uint z = wrapGrid(brickCoord.z);
    return z * kGridSize * kGridSize + y * kGridSize + x;
}

uint spreadBits3(uint value)
{
    uint v = value & 0x7u;
    v = (v | (v << 4)) & 0x43u;
    v = (v | (v << 2)) & 0x49u;
    return v;
}

// Same bit interleave as world/Morton.h: z2 y2 x2 z1 y1 x1 z0 y0 x0.
uint mortonEncode(uint x, uint y, uint z)
{
    return spreadBits3(x) | (spreadBits3(y) << 1) | (spreadBits3(z) << 2);
}

int3 clampCell(int3 cell, int3 lo, int3 hi)
{
    return clamp(cell, lo, hi);
}

bool insideBounds(int3 brick)
{
    return brick.x >= g_frame.worldMinBrick.x && brick.x <= g_frame.worldMaxBrick.x &&
           brick.y >= g_frame.worldMinBrick.y && brick.y <= g_frame.worldMaxBrick.y &&
           brick.z >= g_frame.worldMinBrick.z && brick.z <= g_frame.worldMaxBrick.z;
}

// Face the ray sees when it crosses a cell boundary along `axis`: moving +X
// enters through the -X face (1), moving -X through the +X face (0), etc.
uint faceFromStep(int axis, int step)
{
    if (axis == 0)
        return step > 0 ? 1u : 0u;
    if (axis == 1)
        return step > 0 ? 3u : 2u;
    return step > 0 ? 5u : 4u;
}

// One axis of Amanatides–Woo, expressed in the ray parameter t (voxel units when
// `cellScale` is 1, brick units when it is 8).
void setupAxis(float origin, float direction, int cell, float cellScale, out int step, out float tMax,
               out float tDelta)
{
    if (abs(direction) < kDirectionEpsilon)
    {
        step = 0;
        tMax = kInfinity;
        tDelta = kInfinity;
        return;
    }
    step = direction > 0.0 ? 1 : -1;
    const float boundary = float(cell + (step > 0 ? 1 : 0)) * cellScale;
    tMax = (boundary - origin) / direction;
    tDelta = cellScale / abs(direction);
}

struct Hit
{
    bool hit;
    float distance; // metres from the camera
    float depth;    // linear view depth, metres
    int3 voxel;
    uint face;
    uint material;
};

Hit miss()
{
    Hit h;
    h.hit = false;
    h.distance = -1.0;
    h.depth = -1.0;
    h.voxel = int3(0);
    h.face = 0u;
    h.material = 0u;
    return h;
}

Hit traceRay(float3 origin, float3 direction)
{
    Hit result = miss();

    // Work in voxel units: t is a distance in voxels, converted to metres only
    // when the hit is reported.
    const float3 o = origin / kVoxelSize;
    const float3 d = direction;

    const float3 lo = float3(g_frame.worldMinBrick.xyz) * float(kBrickSize);
    const float3 hi = float3(g_frame.worldMaxBrick.xyz + int3(1, 1, 1)) * float(kBrickSize);

    // ── Clip the ray to the world AABB (slab method) ─────────────────────
    float tEnter = 0.0;
    float tExit = kInfinity;
    int entryAxis = -1;
    int entryStep = 0;
    for (int axis = 0; axis < 3; ++axis)
    {
        if (abs(d[axis]) < kDirectionEpsilon)
        {
            if (o[axis] < lo[axis] || o[axis] > hi[axis])
                return result; // parallel to this slab and outside it
            continue;
        }
        float t0 = (lo[axis] - o[axis]) / d[axis];
        float t1 = (hi[axis] - o[axis]) / d[axis];
        if (t0 > t1)
        {
            const float swap = t0;
            t0 = t1;
            t1 = swap;
        }
        if (t0 > tEnter)
        {
            tEnter = t0;
            entryAxis = axis;
            entryStep = d[axis] > 0.0 ? 1 : -1;
        }
        tExit = min(tExit, t1);
    }
    if (tEnter > tExit)
        return result;
    tEnter = max(tEnter, 0.0);

    // ── Brick-level DDA ──────────────────────────────────────────────────
    int3 brick = clampCell(int3(floor((o + d * tEnter) / float(kBrickSize))),
                           g_frame.worldMinBrick.xyz, g_frame.worldMaxBrick.xyz);
    int brickStep[3];
    float brickTMax[3];
    float brickTDelta[3];
    for (int axis = 0; axis < 3; ++axis)
        setupAxis(o[axis], d[axis], brick[axis], float(kBrickSize), brickStep[axis],
                  brickTMax[axis], brickTDelta[axis]);
    uint brickFace = entryAxis >= 0 ? faceFromStep(entryAxis, entryStep) : 0u;

    float tBrickEnter = tEnter;
    for (int guard = 0; guard < 4096; ++guard)
    {
        if (tBrickEnter > tExit || !insideBounds(brick))
            break;
        const uint index = g_topGrid[topGridIndex(brick)];
        const float tBrickExit = min(brickTMax[0], min(brickTMax[1], brickTMax[2]));

        if (index != kBrickEmpty && g_headers[index].z != 0u)
        {
            // ── Voxel-level DDA inside this brick ────────────────────────
            const float tVoxelEnd = min(tBrickExit, tExit);
            const float3 entryPoint = o + d * (tBrickEnter + kEntryEpsilon);
            const int3 brickMin = brick * int3(kBrickSize, kBrickSize, kBrickSize);
            int3 cell = clampCell(int3(floor(entryPoint)), brickMin,
                                  brickMin + int3(kBrickSize - 1, kBrickSize - 1, kBrickSize - 1));
            int voxelStep[3];
            float voxelTMax[3];
            float voxelTDelta[3];
            for (int axis = 0; axis < 3; ++axis)
                setupAxis(o[axis], d[axis], cell[axis], 1.0, voxelStep[axis], voxelTMax[axis],
                          voxelTDelta[axis]);
            uint face = brickFace;
            float tVoxelEnter = tBrickEnter;

            for (int voxelGuard = 0; voxelGuard < 64; ++voxelGuard)
            {
                if (cell.x < brickMin.x || cell.x >= brickMin.x + kBrickSize ||
                    cell.y < brickMin.y || cell.y >= brickMin.y + kBrickSize ||
                    cell.z < brickMin.z || cell.z >= brickMin.z + kBrickSize)
                    break; // left the brick through a corner

                const int3 local = cell - brickMin;
                const uint morton = mortonEncode(uint(local.x), uint(local.y), uint(local.z));
                const uint occupancyWord =
                    index * kOccupancyWordsPerBrick + (morton >> 5);
                const bool occupied = ((g_occupancy[occupancyWord] >> (morton % 32u)) & 1u) != 0;
                if (occupied)
                {
                    const uint wordIndex = index * kWordsPerBrick + (morton >> 1);
                    const uint word = g_pool[wordIndex];
                    const uint packed = ((morton & 1u) != 0) ? (word >> 16) : (word & 0xffffu);
                    const uint material = packed & 0x1ffu; // id 0 = air
                    if (material != 0u)
                    {
                        const float3 hitPoint = (o + d * tVoxelEnter) * kVoxelSize;
                        const float4 viewPos = mul(g_frame.view, float4(hitPoint, 1.0));
                        result.hit = true;
                        result.distance = tVoxelEnter * kVoxelSize;
                        result.depth = -viewPos.z;
                        result.voxel = cell;
                        result.face = face;
                        result.material = material;
                        return result;
                    }
                }

                if (voxelTMax[0] <= voxelTMax[1] && voxelTMax[0] <= voxelTMax[2])
                {
                    tVoxelEnter = voxelTMax[0];
                    face = faceFromStep(0, voxelStep[0]);
                    voxelTMax[0] += voxelTDelta[0];
                    cell.x += voxelStep[0];
                }
                else if (voxelTMax[1] <= voxelTMax[2])
                {
                    tVoxelEnter = voxelTMax[1];
                    face = faceFromStep(1, voxelStep[1]);
                    voxelTMax[1] += voxelTDelta[1];
                    cell.y += voxelStep[1];
                }
                else
                {
                    tVoxelEnter = voxelTMax[2];
                    face = faceFromStep(2, voxelStep[2]);
                    voxelTMax[2] += voxelTDelta[2];
                    cell.z += voxelStep[2];
                }
                if (tVoxelEnter > tVoxelEnd)
                    break;
            }
        }

        // ── Advance the brick DDA ────────────────────────────────────────
        if (brickTMax[0] <= brickTMax[1] && brickTMax[0] <= brickTMax[2])
        {
            tBrickEnter = brickTMax[0];
            brickFace = faceFromStep(0, brickStep[0]);
            brickTMax[0] += brickTDelta[0];
            brick.x += brickStep[0];
        }
        else if (brickTMax[1] <= brickTMax[2])
        {
            tBrickEnter = brickTMax[1];
            brickFace = faceFromStep(1, brickStep[1]);
            brickTMax[1] += brickTDelta[1];
            brick.y += brickStep[1];
        }
        else
        {
            tBrickEnter = brickTMax[2];
            brickFace = faceFromStep(2, brickStep[2]);
            brickTMax[2] += brickTDelta[2];
            brick.z += brickStep[2];
        }
    }
    return result;
}

// Pack a signed unit normal into A2B10G10R10_UNORM with the dominant axis in the
// 2-bit alpha field (0 = X, 1 = Y, 2 = Z), so a reader can recover the face
// without a second channel.
uint packNormal(float3 normal, uint face)
{
    const uint r = uint(round((normal.x * 0.5 + 0.5) * 1023.0));
    const uint g = uint(round((normal.y * 0.5 + 0.5) * 1023.0));
    const uint b = uint(round((normal.z * 0.5 + 0.5) * 1023.0));
    const uint axis = face >> 1; // 0/1 -> X, 2/3 -> Y, 4/5 -> Z
    return (r & 0x3ffu) | ((g & 0x3ffu) << 10) | ((b & 0x3ffu) << 20) | ((axis & 0x3u) << 30);
}

float3 faceNormal(uint face)
{
    if (face == 0u)
        return float3(1.0, 0.0, 0.0);
    if (face == 1u)
        return float3(-1.0, 0.0, 0.0);
    if (face == 2u)
        return float3(0.0, 1.0, 0.0);
    if (face == 3u)
        return float3(0.0, -1.0, 0.0);
    if (face == 4u)
        return float3(0.0, 0.0, 1.0);
    return float3(0.0, 0.0, -1.0);
}

// The normal image is A2B10G10R10_UNORM: a store takes floats in [0,1] and the
// hardware quantises to 10 bits (alpha to 2). Turn the packed integer into that
// representation so the readback sees the same bits it would unpack itself.
float4 unpackPackedNormal(uint packed)
{
    const float r = float(packed & 0x3ffu) / 1023.0;
    const float g = float((packed >> 10) & 0x3ffu) / 1023.0;
    const float b = float((packed >> 20) & 0x3ffu) / 1023.0;
    const float a = float((packed >> 30) & 0x3u) / 3.0;
    return float4(r, g, b, a);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint width, height;
    g_distance.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height)
        return;

    // Screen -> NDC. Row 0 of the image is the top of the frame, so y is flipped.
    const float2 uv = (float2(tid.xy) + 0.5) / float2(width, height);
    const float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);

    const float4 nearH = mul(g_frame.invViewProj, float4(ndc, 0.0, 1.0));
    const float4 farH = mul(g_frame.invViewProj, float4(ndc, 1.0, 1.0));
    const float3 nearPoint = nearH.xyz / nearH.w;
    const float3 farPoint = farH.xyz / farH.w;
    const float3 direction = normalize(farPoint - nearPoint);

    const Hit hit = traceRay(g_frame.cameraPos.xyz, direction);

    if (hit.hit)
    {
        g_depth[tid.xy] = hit.depth;
        g_distance[tid.xy] = hit.distance;
        g_normal[tid.xy] = unpackPackedNormal(packNormal(faceNormal(hit.face), hit.face));
        g_material[tid.xy] = hit.material;
    }
    else
    {
        g_depth[tid.xy] = -1.0;
        g_distance[tid.xy] = -1.0;
        g_normal[tid.xy] = float4(0.0, 0.0, 0.0, 0.0);
        g_material[tid.xy] = 0u;
    }
}
