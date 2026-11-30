#pragma once
// ara-engine: CPU voxel raycast — the oracle the GPU visibility pass is checked
// against (no GPU, no window). Pure ara-world code.
//
// Two-level Amanatides–Woo DDA: clip the ray to the terrain AABB, walk the brick
// grid by the top grid (skipping bricks the pool has no solid voxels in), then
// walk the 8³ voxels of a hit brick. The AABB clip happens BEFORE the top grid
// is consulted, so a ray that leaves the loaded world misses instead of reading
// the wrapped terrain of the opposite edge.

#include "core/Types.h"
#include "world/BrickMap.h"
#include "world/Terrain.h"

namespace ara {

struct RaycastHit {
    bool hit = false;
    f32 t = 0.0f;   // euclidean distance from the origin, metres
    IVec3 voxel{0}; // world voxel coordinate of the first solid voxel
    // 0 = +X, 1 = -X, 2 = +Y, 3 = -Y, 4 = +Z, 5 = -Z. Only meaningful for
    // t > 0: an origin already inside a solid voxel returns t = 0 with an
    // arbitrary face (the visibility shader behaves the same way).
    u8 face = 0;
    u16 material = 0; // PackedVoxel::id() of the voxel hit
};

// Ray from `origin` (metres) along `direction` (any non-zero length; normalised
// internally), up to `maxDistance` metres. `bounds` is the inclusive brick AABB
// of the generated world; rays outside it miss.
RaycastHit raycastWorld(const BrickMap &map, const TerrainBounds &bounds, Vec3 origin,
                        Vec3 direction, f32 maxDistance);

} // namespace ara
