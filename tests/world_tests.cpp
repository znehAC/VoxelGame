// ara-engine: tests for the CPU brick map (no GPU, no window)
//
// The first seven cases are the Rust prototype's brick_map tests, ported; the
// rest cover the Morton inverse, the resident-size accounting and the behaviour
// the GPU layout depends on (word packing, occupancy, eviction, deferred reveal).

#include "world/BrickMap.h"
#include "world/Morton.h"
#include "world/Terrain.h"
#include "world/Voxel.h"

#include <array>
#include <cstdio>
#include <cstring>

namespace {

int g_failures = 0;

void check(bool condition, const char *expression, const char *file, int line) {
    if (!condition) {
        ++g_failures;
        // Cap the noise: a broken invariant can fail thousands of checks in a
        // loop, and the count at the end is what matters.
        if (g_failures <= 20) {
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", file, line, expression);
        }
    }
}

#define CHECK(expr) check((expr), #expr, __FILE__, __LINE__)

using ara::BrickMap;
using ara::PackedVoxel;

// 1. Positive coordinates: row-major x, then y, then z.
void topGridIndexPositive() {
    const std::size_t grid = static_cast<std::size_t>(ara::kTopGridSize);
    const std::size_t index = BrickMap::topGridIndex(IVec3{5, 10, 20});
    CHECK(index == std::size_t{20} * grid * grid + std::size_t{10} * grid + std::size_t{5});
}

// 2. Negative coordinates wrap.
void topGridIndexWrapsNegative() {
    const std::size_t wrapped = BrickMap::topGridIndex(IVec3{-1, 0, 0});
    const std::size_t expected = BrickMap::topGridIndex(IVec3{ara::kTopGridSize - 1, 0, 0});
    CHECK(wrapped == expected);
}

// 3. Coordinates past the ring wrap back to zero.
void topGridIndexWrapsOverflow() {
    CHECK(BrickMap::topGridIndex(IVec3{ara::kTopGridSize, 0, 0}) ==
          BrickMap::topGridIndex(IVec3{0, 0, 0}));
}

// 4. Every axis wraps independently.
void topGridIndexNegativeAllAxes() {
    const i32 grid = ara::kTopGridSize;
    CHECK(BrickMap::topGridIndex(IVec3{-1, -2, -3}) ==
          BrickMap::topGridIndex(IVec3{grid - 1, grid - 2, grid - 3}));
}

// 5. Every index stays inside the top grid for a wide range of brick coords.
void topGridIndexBounds() {
    const i32 grid = ara::kTopGridSize;
    for (i32 bz = -grid; bz < grid * 2; ++bz) {
        for (i32 by = -grid; by < grid * 2; ++by) {
            for (i32 bx = -grid; bx < grid * 2; ++bx) {
                const std::size_t index = BrickMap::topGridIndex(IVec3{bx, by, bz});
                CHECK(index < ara::kTopGridVolume);
            }
        }
    }
}

// 6. World -> brick -> local reconstructs the world coordinate, negatives included.
void worldToBrickAndLocalRoundtrip() {
    const std::array<i32, 8> xs{0, 7, 8, 15, 63, 511, -1, -9};
    const std::array<i32, 6> ys{0, 1, 8, 100, -1, -8};
    const std::array<i32, 6> zs{0, 7, 16, 511, -1, -9};
    for (const i32 wx : xs) {
        for (const i32 wy : ys) {
            for (const i32 wz : zs) {
                const IVec3 brick = ara::worldToBrick(IVec3{wx, wy, wz});
                const IVec3 local = ara::worldToLocal(IVec3{wx, wy, wz});
                CHECK(brick.x * ara::kBrickSize + local.x == wx);
                CHECK(brick.y * ara::kBrickSize + local.y == wy);
                CHECK(brick.z * ara::kBrickSize + local.z == wz);
                CHECK(local.x >= 0 && local.x < ara::kBrickSize);
                CHECK(local.y >= 0 && local.y < ara::kBrickSize);
                CHECK(local.z >= 0 && local.z < ara::kBrickSize);
            }
        }
    }
}

// 7. Every local coordinate maps to a distinct 9-bit Morton code in range.
void mortonRange() {
    std::array<bool, 512> seen{};
    for (u32 lz = 0; lz < 8; ++lz) {
        for (u32 ly = 0; ly < 8; ++ly) {
            for (u32 lx = 0; lx < 8; ++lx) {
                const u32 code = ara::mortonEncode(lx, ly, lz);
                CHECK(code < 512);
                CHECK(!seen[code]);
                seen[code] = true;
            }
        }
    }
}

// 8. The inverse round-trips both ways.
void mortonInverseRoundtrip() {
    for (u32 code = 0; code < 512; ++code) {
        const IVec3 local = ara::mortonDecode(code);
        CHECK(ara::mortonEncode(static_cast<u32>(local.x), static_cast<u32>(local.y),
                                static_cast<u32>(local.z)) == code);
    }
    for (u32 lz = 0; lz < 8; ++lz) {
        for (u32 ly = 0; ly < 8; ++ly) {
            for (u32 lx = 0; lx < 8; ++lx) {
                const IVec3 local = ara::mortonDecode(ara::mortonEncode(lx, ly, lz));
                CHECK(local.x == static_cast<i32>(lx));
                CHECK(local.y == static_cast<i32>(ly));
                CHECK(local.z == static_cast<i32>(lz));
            }
        }
    }
}

// 9. The resident-size accounting adds up to kBytesPerBrick.
void brickBytesAccount() {
    const std::size_t capacity = 16;
    const BrickMap map(capacity);
    CHECK(BrickMap::kBytesPerBrick == 1104);
    CHECK(map.poolBytes() == capacity * 1024);
    CHECK(map.occupancyBytes() == capacity * 64);
    CHECK(map.headerBytes() == capacity * 16);
    CHECK(map.poolBytes() + map.occupancyBytes() + map.headerBytes() ==
          capacity * BrickMap::kBytesPerBrick);
    CHECK(BrickMap::bricksForBudget(std::size_t{1104} * 100) == 100);
    CHECK(BrickMap::bricksForBudget(1103) == 0);
    CHECK(sizeof(ara::BrickHeader) == 16);
}

// 10. Voxel packing: 9 bits id, 2 variant, 3 level, active and dirty flags.
void voxelPacking() {
    PackedVoxel voxel;
    voxel.setId(511);
    voxel.setVariant(3);
    voxel.setLevel(7);
    voxel.setActive(true);
    voxel.setDirty(true);
    CHECK(voxel.id() == 511);
    CHECK(voxel.variant() == 3);
    CHECK(voxel.level() == 7);
    CHECK(voxel.isActive());
    CHECK(voxel.isDirty());
    CHECK(!voxel.isAir());

    PackedVoxel overflow;
    overflow.setId(1024);
    overflow.setVariant(0xFF);
    overflow.setLevel(0xFF);
    CHECK(overflow.id() == 0);
    CHECK(overflow.variant() == 3);
    CHECK(overflow.level() == 7);
    CHECK(overflow.isAir());
}

// 11. Writing two voxels that share a u32 word keeps both, and occupancy follows.
void voxelWordAndOccupancy() {
    BrickMap map(4);
    const BrickIndex index = map.allocate(IVec3{0, 0, 0});
    CHECK(index == 0);

    PackedVoxel lo;
    lo.setId(3);
    PackedVoxel hi;
    hi.setId(7);
    // Local (0,0,0) and (1,0,0) are Morton codes 0 and 1: same word.
    CHECK(map.setVoxel(IVec3{0, 0, 0}, lo));
    CHECK(map.setVoxel(IVec3{1, 0, 0}, hi));

    CHECK(map.voxelAt(IVec3{0, 0, 0}).id() == 3);
    CHECK(map.voxelAt(IVec3{1, 0, 0}).id() == 7);
    CHECK(map.voxelAt(IVec3{2, 0, 0}).isAir());

    CHECK(map.headerData()[index].solidCount == 2);
    CHECK(map.occupancyData()[0] == 0x3u); // bits 0 and 1 set

    // Clearing one voxel updates occupancy and the solid count.
    CHECK(map.setVoxel(IVec3{0, 0, 0}, PackedVoxel::air()));
    CHECK(map.voxelAt(IVec3{0, 0, 0}).isAir());
    CHECK(map.voxelAt(IVec3{1, 0, 0}).id() == 7);
    CHECK(map.headerData()[index].solidCount == 1);
    CHECK(map.occupancyData()[0] == 0x2u);
}

// 12. Eviction invalidates through the top grid and leaves the pool alone;
//     the next allocation is what clears it.
void evictionKeepsPoolUntilReuse() {
    BrickMap map(1);
    const BrickIndex index = map.allocate(IVec3{0, 0, 0});
    CHECK(index == 0);
    PackedVoxel stone;
    stone.setId(5);
    CHECK(map.setVoxel(IVec3{3, 4, 5}, stone));

    bool poolHadData = false;
    for (const u32 word : map.poolData()) {
        if (word != 0) {
            poolHadData = true;
        }
    }
    CHECK(poolHadData);

    map.release(IVec3{0, 0, 0});
    CHECK(map.brickAt(IVec3{0, 0, 0}) == ara::kBrickEmpty);
    CHECK(map.voxelAt(IVec3{3, 4, 5}).isAir()); // invalidated by the top grid
    poolHadData = false;
    for (const u32 word : map.poolData()) {
        if (word != 0) {
            poolHadData = true;
        }
    }
    CHECK(poolHadData); // pool contents survive the eviction

    const BrickIndex reused = map.allocate(IVec3{0, 0, 0});
    CHECK(reused == 0);
    CHECK(map.voxelAt(IVec3{3, 4, 5}).isAir()); // cleared on allocation
    CHECK(map.headerData()[reused].solidCount == 0);
}

// 13. Deferred reveal: a brick being generated is invisible to readers until
//     revealPending(), but it can be filled meanwhile.
void deferredReveal() {
    BrickMap map(2);
    const BrickIndex index = map.beginGeneration(IVec3{0, 0, 0});
    CHECK(index == 0);
    CHECK(map.brickAt(IVec3{0, 0, 0}) == ara::kBrickEmpty);
    CHECK(map.voxelAt(IVec3{0, 0, 0}).isAir());

    PackedVoxel dirt;
    dirt.setId(2);
    CHECK(map.setVoxel(IVec3{0, 0, 0}, dirt));

    map.revealPending();
    CHECK(map.brickAt(IVec3{0, 0, 0}) == index);
    CHECK(map.voxelAt(IVec3{0, 0, 0}).id() == 2);
}

// 14. Pool exhaustion fails cleanly; a second allocation in the same slot fails.
void poolExhaustion() {
    BrickMap map(1);
    CHECK(map.allocate(IVec3{0, 0, 0}) != ara::kBrickEmpty);
    CHECK(map.allocate(IVec3{0, 0, 0}) == ara::kBrickEmpty); // slot taken
    CHECK(map.allocate(IVec3{8, 0, 0}) == ara::kBrickEmpty); // pool empty
    CHECK(map.allocatedCount() == 1);
}

// 15. The top grid is a ring: negative and wrapped coordinates alias.
void topGridRingAliases() {
    BrickMap map(1);
    const BrickIndex index = map.allocate(IVec3{-1, 0, 0});
    CHECK(index != ara::kBrickEmpty);
    CHECK(map.brickAt(IVec3{ara::kTopGridSize - 1, 0, 0}) == index);
}

// 16. The generator is a pure function of the seed: same seed, same bytes.
void terrainDeterministic() {
    const std::size_t budget = std::size_t{1} << 20; // ~950 bricks, plenty for radius 3
    BrickMap a(ara::BrickMap::bricksForBudget(budget));
    BrickMap b(ara::BrickMap::bricksForBudget(budget));
    ara::generateTerrain(a, {1, 3});
    ara::generateTerrain(b, {1, 3});

    CHECK(a.allocatedCount() > 0);
    CHECK(a.allocatedCount() == b.allocatedCount());
    CHECK(ara::terrainHash(a) == ara::terrainHash(b));
    // The hash covers the pool; a direct read pins down what "same" means.
    for (i32 x = -16; x <= 16; x += 7) {
        for (i32 z = -16; z <= 16; z += 7) {
            for (i32 y = 0; y < 32; y += 5) {
                CHECK(a.voxelAt(IVec3{x, y, z}).packed == b.voxelAt(IVec3{x, y, z}).packed);
            }
        }
    }
    CHECK(!a.voxelAt(IVec3{0, 0, 0}).isAir()); // ground below the surface, never air
}

// 17. A different seed is a different world.
void terrainSeedDiffers() {
    const std::size_t budget = std::size_t{1} << 20;
    BrickMap a(ara::BrickMap::bricksForBudget(budget));
    BrickMap b(ara::BrickMap::bricksForBudget(budget));
    ara::generateTerrain(a, {1, 3});
    ara::generateTerrain(b, {2, 3});

    CHECK(ara::terrainHash(a) != ara::terrainHash(b));

    std::size_t differences = 0;
    for (i32 x = -16; x <= 16; ++x) {
        for (i32 z = -16; z <= 16; ++z) {
            for (i32 y = 0; y < 32; ++y) {
                if (a.voxelAt(IVec3{x, y, z}).packed != b.voxelAt(IVec3{x, y, z}).packed) {
                    ++differences;
                }
            }
        }
    }
    CHECK(differences > 0);
}

// 18. Nothing is generated (or left pending) outside the requested brick radius.
void terrainRadiusBounds() {
    constexpr i32 kRadius = 2;
    constexpr i32 kBricksY = 4; // the heightmap fits in brick layers 0..3
    BrickMap map(4096);
    ara::generateTerrain(map, {9, kRadius});
    CHECK(map.allocatedCount() > 0);

    std::size_t resident = 0;
    for (i32 bz = -kRadius - 2; bz <= kRadius + 2; ++bz) {
        for (i32 bx = -kRadius - 2; bx <= kRadius + 2; ++bx) {
            for (i32 by = -1; by <= kBricksY; ++by) {
                const bool inside = bx >= -kRadius && bx <= kRadius && bz >= -kRadius &&
                                    bz <= kRadius && by >= 0 && by < kBricksY;
                const BrickIndex index = map.brickAt(IVec3{bx, by, bz});
                if (inside) {
                    if (index != ara::kBrickEmpty) {
                        ++resident;
                    }
                } else {
                    CHECK(index == ara::kBrickEmpty);
                }
            }
        }
    }
    CHECK(resident == map.allocatedCount()); // every resident brick is inside the radius
    CHECK(map.brickAt(IVec3{0, 0, 0}) != ara::kBrickEmpty); // and they were all revealed
}

// 19. allocate() refuses a slot a pending (unrevealed) brick already owns.
void allocatePendingCoord() {
    BrickMap map(2);
    const BrickIndex first = map.beginGeneration(IVec3{0, 0, 0});
    CHECK(first != ara::kBrickEmpty);

    // Without the pending check this would hand out a second pool index for the
    // same slot; the later reveal would orphan the first one.
    CHECK(map.allocate(IVec3{0, 0, 0}) == ara::kBrickEmpty);
    CHECK(map.allocatedCount() == 1);

    map.revealPending();
    CHECK(map.brickAt(IVec3{0, 0, 0}) == first);
    CHECK(map.allocate(IVec3{0, 0, 0}) == ara::kBrickEmpty); // published already
    CHECK(map.allocate(IVec3{8, 0, 0}) != ara::kBrickEmpty); // a free slot still works
    CHECK(map.allocatedCount() == 2);
}

struct TestCase {
    const char *name;
    void (*run)();
};

// Each case is addressable by name, so ctest reports one test per case
// (`ara-world-tests <name>`); with no argument the binary runs them all.
constexpr TestCase kTests[] = {
    {"top-grid-index-positive", topGridIndexPositive},
    {"top-grid-index-wraps-negative", topGridIndexWrapsNegative},
    {"top-grid-index-wraps-overflow", topGridIndexWrapsOverflow},
    {"top-grid-index-negative-all-axes", topGridIndexNegativeAllAxes},
    {"top-grid-index-bounds", topGridIndexBounds},
    {"world-to-brick-and-local-roundtrip", worldToBrickAndLocalRoundtrip},
    {"morton-range", mortonRange},
    {"morton-inverse-roundtrip", mortonInverseRoundtrip},
    {"brick-bytes-account", brickBytesAccount},
    {"voxel-packing", voxelPacking},
    {"voxel-word-and-occupancy", voxelWordAndOccupancy},
    {"eviction-keeps-pool-until-reuse", evictionKeepsPoolUntilReuse},
    {"deferred-reveal", deferredReveal},
    {"pool-exhaustion", poolExhaustion},
    {"top-grid-ring-aliases", topGridRingAliases},
    {"terrain-deterministic", terrainDeterministic},
    {"terrain-seed-differs", terrainSeedDiffers},
    {"terrain-radius-bounds", terrainRadiusBounds},
    {"allocate-pending-coord", allocatePendingCoord},
};

} // namespace

int main(int argc, char **argv) {
    int ran = 0;
    for (const TestCase &test : kTests) {
        if (argc > 1 && std::strcmp(argv[1], test.name) != 0) {
            continue;
        }
        test.run();
        ++ran;
    }

    if (ran == 0) {
        std::fprintf(stderr, "ara-world: no test named '%s'\n", argv[1]);
        return 2;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "ara-world: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ara-world: all checks passed\n");
    return 0;
}
