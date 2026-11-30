// ara-engine #43: coarse terrain probe
//
// Marches the brick top grid at brick resolution (one 8^3 brick of 0.4 m is one
// cell) and flat-shades the first non-empty brick it hits. This is the path
// proof for the terrain card: world data -> GPU buffers -> camera -> pixels.
// #44 replaces the march with a per-voxel DDA and a G-buffer.
//
// The image is time-independent on purpose (fixed sky, no animated clear colour):
// a capture of the same camera and world is byte-identical however many frames
// the run stepped.

struct FrameConstants
{
    float4x4 view;
    float4x4 proj;
    float4x4 invViewProj;
    float4 cameraPos;   // xyz = eye in metres, w = simulated seconds
    float4 clearColor;
};

[[vk::binding(0, 0)]] RWTexture2D<float4> g_output;
[[vk::binding(1, 0)]] ConstantBuffer<FrameConstants> g_frame;
[[vk::binding(2, 0)]] StructuredBuffer<uint> g_topGrid;    // 128^3 brick indices
[[vk::binding(3, 0)]] StructuredBuffer<uint> g_pool;       // voxels (the coarse probe does not read them)
[[vk::binding(4, 0)]] StructuredBuffer<uint> g_occupancy;  // occupancy bits (same)
[[vk::binding(5, 0)]] StructuredBuffer<uint4> g_headers;   // .z = solid voxels in the brick

static const uint kGridSize = 128u;
static const uint kBrickEmpty = 0xffffffffu;
static const float kBrickMetres = 0.4; // 8 voxels of 5 cm
static const int kMaxSteps = 512;      // 512 bricks = 205 m; the terrain is 25.6 m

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

bool brickIsSolid(int3 brickCoord)
{
    const uint index = g_topGrid[topGridIndex(brickCoord)];
    return index != kBrickEmpty && g_headers[index].z != 0u;
}

uint hashU32(uint value)
{
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    value ^= value >> 16;
    return value;
}

float hashToUnit(uint value)
{
    return float(hashU32(value) & 0xffffffu) / float(0x1000000u);
}

// One axis of the Amanatides-Woo setup: step sign, first boundary crossing and
// the distance between crossings.
void setupAxis(float origin, float direction, inout int cell, out int step, out float tMax,
               out float tDelta)
{
    if (abs(direction) < 1e-6)
    {
        step = 0;
        tMax = 1e30;
        tDelta = 1e30;
        return;
    }
    step = direction > 0.0 ? 1 : -1;
    const float boundary = float(cell + (step > 0 ? 1 : 0));
    tMax = (boundary - origin) / direction;
    tDelta = 1.0 / abs(direction);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint width, height;
    g_output.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height)
        return;

    // Screen -> NDC. Row 0 of the output image is the top of the frame, so y is
    // flipped here, not in the writer.
    const float2 uv = (float2(tid.xy) + 0.5) / float2(width, height);
    const float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);

    const float4 nearH = mul(g_frame.invViewProj, float4(ndc, 0.0, 1.0));
    const float4 farH = mul(g_frame.invViewProj, float4(ndc, 1.0, 1.0));
    const float3 nearPoint = nearH.xyz / nearH.w;
    const float3 farPoint = farH.xyz / farH.w;
    const float3 direction = normalize(farPoint - nearPoint);

    const float3 sky = lerp(float3(0.62, 0.76, 0.94), float3(0.12, 0.20, 0.36),
                            saturate(0.5 + 0.5 * direction.y));
    float3 color = sky;

    // Brick space: one unit is one brick. The ray is the same line, just scaled.
    const float3 origin = nearPoint / kBrickMetres;
    const float3 delta = direction;

    int3 cell = int3(floor(origin));
    int3 step;
    float3 tMax;
    float3 tDelta;
    setupAxis(origin.x, delta.x, cell.x, step.x, tMax.x, tDelta.x);
    setupAxis(origin.y, delta.y, cell.y, step.y, tMax.y, tDelta.y);
    setupAxis(origin.z, delta.z, cell.z, step.z, tMax.z, tDelta.z);

    bool hit = false;
    int3 hitCell = int3(0);
    float hitDistance = 0.0; // bricks
    float tEnter = 0.0;

    for (int i = 0; i < kMaxSteps; ++i)
    {
        if (brickIsSolid(cell))
        {
            hit = true;
            hitCell = cell;
            hitDistance = tEnter;
            break;
        }

        // Advance across the closest boundary. tEnter becomes that boundary, so
        // the hit distance is where the ray entered the cell it stopped in.
        if (tMax.x <= tMax.y && tMax.x <= tMax.z)
        {
            tEnter = tMax.x;
            tMax.x += tDelta.x;
            cell.x += step.x;
        }
        else if (tMax.y <= tMax.z)
        {
            tEnter = tMax.y;
            tMax.y += tDelta.y;
            cell.y += step.y;
        }
        else
        {
            tEnter = tMax.z;
            tMax.z += tDelta.z;
            cell.z += step.z;
        }
    }

    if (hit)
    {
        const float distanceMetres = max(hitDistance, 0.0) * kBrickMetres;
        const uint index = g_topGrid[topGridIndex(hitCell)];
        const float fill = saturate(float(g_headers[index].z) / 512.0);
        const float tone = hashToUnit(uint(hitCell.x) * 73856093u ^ uint(hitCell.y) * 19349663u ^
                                     uint(hitCell.z) * 83492791u);
        // Flat shade per brick coordinate: the point of the probe is to show the
        // brick the ray stopped in, not a shaded voxel.
        float3 ground = lerp(float3(0.13, 0.20, 0.10), float3(0.42, 0.36, 0.22), tone);
        ground *= 0.55 + 0.45 * fill;
        const float fade = saturate((distanceMetres - 20.0) / 60.0);
        color = lerp(ground, sky, fade * fade);
    }

    g_output[tid.xy] = float4(color, 1.0);
}
