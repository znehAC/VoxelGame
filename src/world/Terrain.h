#pragma once
// ara-engine: deterministic CPU terrain for the brick map (no GPU, no window)
//
// The generator is a pure function of `seed`: same seed and radius produce the
// same bricks, byte for byte, which is what makes the golden capture stable and
// `terrainHash()` usable as a regression check.

#include "core/Base.h"
#include "world/BrickMap.h"

namespace ara {

struct TerrainParams {
    u32 seed = 1;
    // Generation radius in bricks around the origin, on x and z. One brick is
    // 8 voxels of 5 cm, so 0.4 m: radius 64 is the full 25.6 m of the top ring.
    i32 radiusBricks = 64;
};

// Fills `map` with a heightmap: solid below the surface (grass on top, dirt for
// the next two voxels, stone below), air above. Bricks are generated one at a
// time through beginGeneration()/setVoxel()/revealPending(), so a brick is never
// visible half generated — and the generator never calls allocate().
void generateTerrain(BrickMap &map, TerrainParams params);

// Stable 64-bit hash (FNV-1a) of the whole resident state: top grid, pool,
// occupancy and headers. Equal hashes mean two maps are byte-identical.
u64 terrainHash(const BrickMap &map);

} // namespace ara
