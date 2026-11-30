#pragma once
// ara-engine: deterministic CPU terrain for the brick map (no GPU, no window)
//
// The generator is a pure function of `seed`: same seed and radius produce the
// same bricks, byte for byte, which is what makes the golden capture stable and
// `terrainHash()` usable as a regression check.

#include "core/Base.h"
#include "world/BrickMap.h"

namespace ara {

// Inclusive brick-space AABB of the bricks a generation produced. `empty()` is
// true when min > max on any axis (radius 0, or a pool too small for one brick).
struct TerrainBounds {
    IVec3 minBrick{0, 0, 0};
    IVec3 maxBrick{-1, -1, -1};

    [[nodiscard]] bool empty() const noexcept {
        return minBrick.x > maxBrick.x || minBrick.y > maxBrick.y || minBrick.z > maxBrick.z;
    }
};

// Largest radius the top grid can hold without aliasing: the ring is 128 bricks
// wide and the generator covers the half-open range [-R, R), so 128 bricks on an
// axis is exactly one ring and R = 64 is the maximum that does not wrap onto
// itself. The app clamps to this; the generator itself honours whatever it gets.
inline constexpr i32 kMaxTerrainRadiusBricks = kTopGridSize / 2; // 64

struct TerrainParams {
    u32 seed = 1;
    // Generation radius in bricks, half-open on x and z: bx in [-R, R). One brick
    // is 8 voxels of 5 cm, so 0.4 m: radius 64 is the full 25.6 m of the top ring.
    i32 radiusBricks = 64;
};

// Fills `map` with a heightmap: solid below the surface (grass on top, dirt for
// the next two voxels, stone below), air above. Bricks are generated one at a
// time through beginGeneration()/setVoxel()/revealPending(), so a brick is never
// visible half generated — and the generator never calls allocate().
//
// Returns the inclusive AABB of the bricks actually generated.
TerrainBounds generateTerrain(BrickMap &map, TerrainParams params);

// Stable 64-bit hash (FNV-1a) of the resident world content: for every page
// with at least one published brick, its coordinate and page hash, in (x,y,z)
// order. It is independent of the pool capacity and of the page slot, and it
// deliberately ignores telemetry (lastAccessFrame, reserved) — equal hashes
// mean the same voxel content in the same world pages.
u64 terrainHash(const BrickMap &map);

} // namespace ara
