// ara-engine: tests for the CPU brick map (no GPU, no window)
//
// The first seven cases are the Rust prototype's brick_map tests, ported; the
// rest cover the Morton inverse, the resident-size accounting and the behaviour
// the GPU layout depends on (word packing, occupancy, eviction, deferred reveal).

#include "world/BrickMap.h"
#include "world/Edits.h"
#include "world/Journal.h"
#include "world/Morton.h"
#include "world/Raycast.h"
#include "world/Terrain.h"
#include "world/Voxel.h"

#include <algorithm>
#include <array>
#include <cmath>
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

// generateTerrain() returns Result<TerrainBounds> (D11). The happy-path cases
// unwrap it here; the failure cases call ara::generateTerrain() directly.
ara::TerrainBounds generateOrFail(BrickMap &map, ara::TerrainParams params) {
    const auto generated = ara::generateTerrain(map, params);
    CHECK(generated.has_value());
    return generated.value_or(ara::TerrainBounds{});
}

// In-memory journal sink: keeps the encoded blocks and the records, so a test
// can decode the format and replay the live world.
class MemorySink final : public ara::JournalSink {
  public:
    Result<void> append(std::span<const ara::JournalRecord> records) override {
        const auto encoded = ara::encodeJournalBatch(records);
        if (!encoded) {
            return std::unexpected(encoded.error());
        }
        bytes.insert(bytes.end(), encoded->begin(), encoded->end());
        allRecords.insert(allRecords.end(), records.begin(), records.end());
        return {};
    }
    Result<void> sync() override {
        ++syncs;
        return {};
    }

    std::vector<u8> bytes;
    std::vector<ara::JournalRecord> allRecords;
    int syncs{0};
};

class FailingSink final : public ara::JournalSink {
  public:
    Result<void> append(std::span<const ara::JournalRecord>) override {
        return std::unexpected(ErrorCode::InvalidArgument);
    }
    Result<void> sync() override { return {}; }
};

// A sink whose sync() can fail. The block written by append() is buffered and
// only becomes visible (lands in `committed`) once sync() succeeds — that is the
// JournalSink contract the file sink will follow (write aside, publish after the
// flush). A failed sync discards the buffered block, so nothing is exposed and
// the caller must not have mutated anything either.
class FlakySyncSink final : public ara::JournalSink {
  public:
    Result<void> append(std::span<const ara::JournalRecord> records) override {
        m_pending.assign(records.begin(), records.end());
        return {};
    }
    Result<void> sync() override {
        if (m_failSync) {
            m_pending.clear();
            return std::unexpected(ErrorCode::InvalidArgument);
        }
        ++syncs;
        m_committed.insert(m_committed.end(), m_pending.begin(), m_pending.end());
        m_pending.clear();
        return {};
    }

    bool m_failSync{true};
    int syncs{0};
    std::vector<ara::JournalRecord> m_committed;

  private:
    std::vector<ara::JournalRecord> m_pending;
};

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

// 9. The resident-size accounting adds up to kBytesPerBrick, and a budget is
//    rounded down to whole pages of 64 bricks.
void brickBytesAccount() {
    const std::size_t capacity = 128; // two whole pages
    const BrickMap map(capacity);
    CHECK(BrickMap::kBytesPerBrick == 1104);
    CHECK(map.poolBytes() == capacity * 1024);
    CHECK(map.occupancyBytes() == capacity * 64);
    CHECK(map.headerBytes() == capacity * 16);
    CHECK(map.poolBytes() + map.occupancyBytes() + map.headerBytes() ==
          capacity * BrickMap::kBytesPerBrick);
    CHECK(map.capacity() == capacity);
    CHECK(map.capacityPages() == 2);
    CHECK(BrickMap::bricksForBudget(std::size_t{1104} * 100) == 64);
    CHECK(BrickMap::bricksForBudget(std::size_t{1104} * 64) == 64);
    CHECK(BrickMap::bricksForBudget(std::size_t{1104} * 63) == 0);
    CHECK(BrickMap::bricksForBudget(1103) == 0);
    // 256 MiB / 1104 B = 243.148 bricks, i.e. 3.799 whole pages = 243.136 bricks.
    CHECK(BrickMap::bricksForBudget(std::size_t{256} << 20) == 243136);
    CHECK(BrickMap::bricksForBudget(std::size_t{256} << 20) == 3799 * 64);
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
    BrickMap map(64);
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

// 12. Releasing a brick invalidates it through the top grid and leaves the pool
//     (and the resident page) alone; the next allocation is what clears it.
void evictionKeepsPoolUntilReuse() {
    BrickMap map(128);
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
    BrickMap map(64);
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

// 14. Pages are the allocation unit: two pages fit 128 bricks, a third page
//     fails cleanly, and a second allocation of the same brick fails.
void poolExhaustion() {
    BrickMap map(128);                                        // two pages
    CHECK(map.allocate(IVec3{0, 0, 0}) != ara::kBrickEmpty);  // page 0
    CHECK(map.allocate(IVec3{0, 0, 0}) == ara::kBrickEmpty);  // brick taken
    CHECK(map.allocate(IVec3{1, 0, 0}) != ara::kBrickEmpty);  // same page, free brick
    CHECK(map.allocate(IVec3{8, 0, 0}) != ara::kBrickEmpty);  // page 2
    CHECK(map.allocate(IVec3{16, 0, 0}) == ara::kBrickEmpty); // no page left
    CHECK(map.allocatedCount() == 3);
}

// 15. The top grid is a ring: negative and wrapped coordinates alias.
void topGridRingAliases() {
    BrickMap map(64);
    const BrickIndex index = map.allocate(IVec3{-1, 0, 0});
    CHECK(index != ara::kBrickEmpty);
    CHECK(map.brickAt(IVec3{ara::kTopGridSize - 1, 0, 0}) == index);
}

// 16. The generator is a pure function of the seed: same seed, same bytes.
void terrainDeterministic() {
    const std::size_t budget = std::size_t{1} << 20; // ~950 bricks, plenty for radius 3
    BrickMap a(ara::BrickMap::bricksForBudget(budget));
    BrickMap b(ara::BrickMap::bricksForBudget(budget));
    generateOrFail(a, {1, 3});
    generateOrFail(b, {1, 3});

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
    generateOrFail(a, {1, 3});
    generateOrFail(b, {2, 3});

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

// 18. Nothing is generated (or left pending) outside the half-open brick radius.
void terrainRadiusBounds() {
    constexpr i32 kRadius = 2;  // half-open: x/z in [-2, 2)
    constexpr i32 kBricksY = 4; // the heightmap fits in brick layers 0..3
    BrickMap map(4096);
    const ara::TerrainBounds bounds = generateOrFail(map, {9, kRadius});
    CHECK(map.allocatedCount() > 0);
    CHECK(!bounds.empty());

    std::size_t resident = 0;
    for (i32 bz = -kRadius - 2; bz <= kRadius + 2; ++bz) {
        for (i32 bx = -kRadius - 2; bx <= kRadius + 2; ++bx) {
            for (i32 by = -1; by <= kBricksY; ++by) {
                const bool inside = bx >= -kRadius && bx < kRadius && bz >= -kRadius &&
                                    bz < kRadius && by >= 0 && by < kBricksY;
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
    // The half-open ring has no +R column: it used to inherit the -R terrain.
    CHECK(map.brickAt(IVec3{kRadius, 0, 0}) == ara::kBrickEmpty);
    CHECK(map.brickAt(IVec3{0, 0, kRadius}) == ara::kBrickEmpty);
    CHECK(map.brickAt(IVec3{-kRadius, 0, 0}) != ara::kBrickEmpty);
    CHECK(map.brickAt(IVec3{0, 0, -kRadius}) != ara::kBrickEmpty);
}

// 19. allocate() refuses a slot a pending (unrevealed) brick already owns.
void allocatePendingCoord() {
    BrickMap map(64); // one page
    const BrickIndex first = map.beginGeneration(IVec3{0, 0, 0});
    CHECK(first != ara::kBrickEmpty);
    CHECK(map.allocatedCount() == 0); // pending is not published

    // Without the pending check this would hand out a second pool index for the
    // same slot; the later reveal would orphan the first one.
    CHECK(map.allocate(IVec3{0, 0, 0}) == ara::kBrickEmpty);
    CHECK(map.allocatedCount() == 0);

    map.revealPending();
    CHECK(map.brickAt(IVec3{0, 0, 0}) == first);
    CHECK(map.allocatedCount() == 1);
    CHECK(map.allocate(IVec3{0, 0, 0}) == ara::kBrickEmpty); // published already
    CHECK(map.allocate(IVec3{1, 0, 0}) != ara::kBrickEmpty); // same page, free brick
    CHECK(map.allocatedCount() == 2);
}

// 20. The radius is half-open on x and z: [-R, R) leaves the +R column empty.
void terrainRadiusHalfopen() {
    constexpr i32 kRadius = 3;
    BrickMap map(4096);
    const ara::TerrainBounds bounds = generateOrFail(map, {1, kRadius});
    CHECK(!bounds.empty());
    CHECK(bounds.minBrick.x == -kRadius);
    CHECK(bounds.minBrick.z == -kRadius);
    CHECK(bounds.maxBrick.x == kRadius - 1);
    CHECK(bounds.maxBrick.z == kRadius - 1);

    // The whole +R column and row are air: nothing aliases the -R side.
    for (i32 by = 0; by < 8; ++by) {
        CHECK(map.brickAt(IVec3{kRadius, by, 0}) == ara::kBrickEmpty);
        CHECK(map.brickAt(IVec3{0, by, kRadius}) == ara::kBrickEmpty);
        CHECK(map.brickAt(IVec3{kRadius, by, kRadius}) == ara::kBrickEmpty);
    }
    // And the -R side is real terrain.
    CHECK(map.brickAt(IVec3{-kRadius, 0, 0}) != ara::kBrickEmpty);
}

// 21. generateTerrain() returns the exact inclusive AABB of the published bricks.
void terrainBounds() {
    constexpr i32 kRadius = 3;
    BrickMap map(4096);
    const ara::TerrainBounds bounds = generateOrFail(map, {7, kRadius});

    // Recompute the AABB the slow way and compare.
    IVec3 minBrick{1000, 1000, 1000};
    IVec3 maxBrick{-1000, -1000, -1000};
    std::size_t resident = 0;
    for (i32 bz = -kRadius - 1; bz <= kRadius + 1; ++bz) {
        for (i32 bx = -kRadius - 1; bx <= kRadius + 1; ++bx) {
            for (i32 by = -1; by <= 8; ++by) {
                if (map.brickAt(IVec3{bx, by, bz}) == ara::kBrickEmpty) {
                    continue;
                }
                ++resident;
                minBrick = IVec3{std::min(minBrick.x, bx), std::min(minBrick.y, by),
                                 std::min(minBrick.z, bz)};
                maxBrick = IVec3{std::max(maxBrick.x, bx), std::max(maxBrick.y, by),
                                 std::max(maxBrick.z, bz)};
            }
        }
    }
    CHECK(resident == map.allocatedCount());
    CHECK(bounds.minBrick.x == minBrick.x && bounds.minBrick.y == minBrick.y &&
          bounds.minBrick.z == minBrick.z);
    CHECK(bounds.maxBrick.x == maxBrick.x && bounds.maxBrick.y == maxBrick.y &&
          bounds.maxBrick.z == maxBrick.z);
    CHECK(bounds.maxBrick.y >= 0); // there is ground under y = 0
}

// 22. A ray dropped onto the terrain stops at the first solid voxel.
void raycastHitsTerrain() {
    BrickMap map(4096);
    const ara::TerrainBounds bounds = generateOrFail(map, {1, 4});
    CHECK(!bounds.empty());

    const ara::RaycastHit hit =
        ara::raycastWorld(map, bounds, Vec3{0.0f, 5.0f, 0.0f}, Vec3{0.0f, -1.0f, 0.0f}, 100.0f);
    CHECK(hit.hit);
    CHECK(hit.material == ara::kVoxelGrass || hit.material == ara::kVoxelDirt ||
          hit.material == ara::kVoxelStone);
    CHECK(!map.voxelAt(hit.voxel).isAir());
    CHECK(map.voxelAt(hit.voxel + IVec3{0, 1, 0}).isAir()); // it is the top of the column
    CHECK(hit.face == 2);                                   // entered through the +Y face
    // t is euclidean from the origin: 5 m down to the top of the voxel.
    const f32 expected = 5.0f - static_cast<f32>(hit.voxel.y + 1) * ara::kVoxelSize;
    CHECK(std::abs(hit.t - expected) < 1e-3f);
}

// 23. Rays that leave the terrain (up, or past maxDistance) miss.
void raycastMissesSky() {
    BrickMap map(4096);
    const ara::TerrainBounds bounds = generateOrFail(map, {1, 4});

    CHECK(!ara::raycastWorld(map, bounds, Vec3{0.0f, 5.0f, 0.0f}, Vec3{0.0f, 1.0f, 0.0f}, 100.0f)
               .hit);
    // Straight down but stopped before the ground.
    CHECK(
        !ara::raycastWorld(map, bounds, Vec3{0.0f, 5.0f, 0.0f}, Vec3{0.0f, -1.0f, 0.0f}, 0.1f).hit);
    // Zero direction and zero distance are misses, not hits at the origin.
    CHECK(!ara::raycastWorld(map, bounds, Vec3{0.0f, 5.0f, 0.0f}, Vec3{0.0f}, 100.0f).hit);
    CHECK(
        !ara::raycastWorld(map, bounds, Vec3{0.0f, 5.0f, 0.0f}, Vec3{0.0f, -1.0f, 0.0f}, 0.0f).hit);
}

// 24. The AABB clip happens before the top grid: a ray outside the loaded world
// misses instead of reading the terrain of the wrapped opposite edge.
void raycastBounds() {
    constexpr i32 kRadius = 4;
    BrickMap map(4096);
    const ara::TerrainBounds bounds = generateOrFail(map, {1, kRadius});
    CHECK(!bounds.empty());

    // x = 128 bricks wraps onto slot 0 in the 128-wide ring, where terrain lives.
    const f32 wrappedX = 128.0f * static_cast<f32>(ara::kBrickSize) * ara::kVoxelSize; // 51.2 m
    CHECK(map.brickAt(IVec3{128, 0, 0}) != ara::kBrickEmpty); // the slot is occupied...
    const ara::RaycastHit outside =
        ara::raycastWorld(map, bounds, Vec3{wrappedX, 5.0f, 0.0f}, Vec3{0.0f, -1.0f, 0.0f}, 100.0f);
    CHECK(!outside.hit); // ...but the world bounds say it is outside

    // Inside the AABB the same ray still hits.
    CHECK(ara::raycastWorld(map, bounds, Vec3{0.0f, 5.0f, 0.0f}, Vec3{0.0f, -1.0f, 0.0f}, 100.0f)
              .hit);
}

// 25. A page owns 64 contiguous pool slots, in the fixed brick order.
void pageAllocatesContiguous() {
    BrickMap map(128);
    const BrickIndex p0 = map.allocatePage(ara::PageCoord{0, 0, 0});
    const BrickIndex p1 = map.allocatePage(ara::PageCoord{1, 0, 0});
    CHECK(p0 == 0);
    CHECK(p1 == 1);
    CHECK(map.capacityPages() == 2);
    CHECK(map.allocate(IVec3{0, 0, 0}) == p0 * 64 + 0);
    CHECK(map.allocate(IVec3{1, 0, 0}) == p0 * 64 + 1);  // bx = 1
    CHECK(map.allocate(IVec3{0, 1, 0}) == p0 * 64 + 4);  // by = 1
    CHECK(map.allocate(IVec3{0, 0, 1}) == p0 * 64 + 16); // bz = 1
    CHECK(map.allocate(IVec3{4, 0, 0}) == p1 * 64 + 0);  // next page
}

// 26. Allocating a page clears all 64 bricks; the pool is never handed out dirty.
void pageClearedOnAllocation() {
    BrickMap map(128);
    CHECK(map.allocate(IVec3{0, 0, 0}) != ara::kBrickEmpty);
    PackedVoxel stone;
    stone.setId(5);
    CHECK(map.setVoxel(IVec3{1, 1, 1}, stone));
    const ara::PageCoord page{0, 0, 0};
    map.releasePage(page);
    CHECK(map.brickAt(IVec3{0, 0, 0}) == ara::kBrickEmpty);
    const BrickIndex slot = map.allocatePage(page);
    CHECK(slot != ara::kBrickEmpty);
    CHECK(map.allocate(IVec3{0, 0, 0}) == slot * 64);
    CHECK(map.voxelAt(IVec3{1, 1, 1}).isAir());
    CHECK(map.headerData()[slot * 64].solidCount == 0);
}

// 27. Ring alias: a page coord that wraps onto the same 32³ page-ring cell
//     evicts the resident page and clears its bricks from the top grid.
void pageAliasEvicts() {
    BrickMap map(128);
    CHECK(map.allocate(IVec3{0, 0, 0}) != ara::kBrickEmpty);
    PackedVoxel stone;
    stone.setId(5);
    CHECK(map.setVoxel(IVec3{1, 1, 1}, stone));
    CHECK(map.voxelAt(IVec3{1, 1, 1}).id() == 5);

    // Brick 128 -> page (32,0,0), which wraps to page-ring cell 0, like page (0,0,0).
    CHECK(map.allocate(IVec3{128, 0, 0}) != ara::kBrickEmpty);
    CHECK(map.voxelAt(IVec3{1, 1, 1}).isAir()); // the old page's content is gone
    CHECK(map.allocatedCount() == 1);
    CHECK(map.pagesResident() == 1);
    CHECK(map.pageSlot(ara::PageCoord{0, 0, 0}) == ara::kBrickEmpty);
    CHECK(map.pageSlot(ara::PageCoord{32, 0, 0}) != ara::kBrickEmpty);
}

// 28. A page hash depends on content, not on which pool slot holds it.
void pageHashSlotIndependent() {
    BrickMap a(128);
    BrickMap b(128);
    const ara::PageCoord pa{0, 0, 0};
    const ara::PageCoord pb{1, 0, 0};
    CHECK(a.allocatePage(pa) == 0);
    CHECK(b.allocatePage(pb) != ara::kBrickEmpty);
    CHECK(a.allocate(IVec3{0, 0, 0}) != ara::kBrickEmpty);
    CHECK(b.allocate(IVec3{4, 0, 0}) != ara::kBrickEmpty);
    PackedVoxel stone;
    stone.setId(5);
    CHECK(a.setVoxel(IVec3{2, 3, 4}, stone));
    CHECK(b.setVoxel(IVec3{34, 3, 4}, stone)); // page (1,0,0) starts at voxel 32
    CHECK(a.pageHash(pa) == b.pageHash(pb));
    CHECK(a.pageHash(pa) != a.pageHash(ara::PageCoord{2, 0, 0})); // empty page: zeros
}

// 29. The world hash is content, not capacity or page slot assignment.
void worldHashCapacityIndependent() {
    BrickMap small(4096);
    BrickMap large(8192);
    generateOrFail(small, {1, 3});
    generateOrFail(large, {1, 3});
    CHECK(small.allocatedCount() > 0);
    CHECK(small.allocatedCount() == large.allocatedCount());
    CHECK(ara::terrainHash(small) == ara::terrainHash(large));
}

// 30. One changed voxel changes the world hash.
void worldHashOneVoxel() {
    BrickMap map(4096);
    generateOrFail(map, {1, 3});
    const u64 before = ara::terrainHash(map);
    CHECK(!map.voxelAt(IVec3{0, 1, 0}).isAir());
    PackedVoxel stone;
    stone.setId(7);
    CHECK(map.setVoxel(IVec3{0, 1, 0}, stone));
    CHECK(ara::terrainHash(map) != before);
}

// 31. A journal block round-trips through the binary format.
void journalRoundtrip() {
    const std::array<ara::JournalRecord, 2> input{ara::JournalRecord{1, -2, 3, 4, 7},
                                                  ara::JournalRecord{-5, 6, -7, 0, 7}};
    const auto encoded = ara::encodeJournalBatch(input);
    CHECK(encoded.has_value());
    if (!encoded) {
        return;
    }
    CHECK(encoded->size() == ara::kJournalHeaderBytes + input.size() * ara::kJournalRecordBytes);
    CHECK(encoded->size() >= 4 && (*encoded)[0] == 0x41 && (*encoded)[1] == 0x52 &&
          (*encoded)[2] == 0x41 && (*encoded)[3] == 0x31); // "ARA1"
    const auto decoded = ara::decodeJournalBatch(*encoded);
    CHECK(decoded.has_value());
    if (!decoded || decoded->size() != input.size()) {
        return;
    }
    for (std::size_t i = 0; i < input.size(); ++i) {
        CHECK((*decoded)[i].x == input[i].x);
        CHECK((*decoded)[i].y == input[i].y);
        CHECK((*decoded)[i].z == input[i].z);
        CHECK((*decoded)[i].voxel == input[i].voxel);
        CHECK((*decoded)[i].seq == input[i].seq);
    }
    // A flipped payload byte fails the CRC check.
    std::vector<u8> corrupted = *encoded;
    corrupted.back() ^= 0xFFu;
    CHECK(!ara::decodeJournalBatch(corrupted).has_value());
    // A truncated block is rejected too.
    CHECK(!ara::decodeJournalBatch(std::span<const u8>(corrupted).first(corrupted.size() - 1))
               .has_value());
}

// 32. A failing sink aborts the apply with no mutation at all.
void journalSinkFailureAborts() {
    BrickMap map(4096);
    generateOrFail(map, {1, 3});
    const u64 before = ara::terrainHash(map);
    FailingSink sink;
    ara::Edits edits(map, &sink);
    const std::array<ara::VoxelEdit, 1> batch{ara::VoxelEdit{0, 1, 0, 7}};
    CHECK(!edits.apply(batch, ara::EditOrigin::Edit).has_value());
    CHECK(ara::terrainHash(map) == before);
    CHECK(map.voxelAt(IVec3{0, 1, 0}).id() != 7);
    CHECK(edits.dirtyPages().empty());
}

// 33. The batch is validated before the store is touched.
void editsRejectOutOfRange() {
    BrickMap map(4096);
    generateOrFail(map, {1, 3});
    const u64 before = ara::terrainHash(map);
    MemorySink sink;
    ara::Edits edits(map, &sink);
    const std::array<ara::VoxelEdit, 1> batch{ara::VoxelEdit{ara::kMaxWorldCoord, 0, 0, 1}};
    CHECK(!edits.apply(batch, ara::EditOrigin::Edit).has_value());
    CHECK(ara::terrainHash(map) == before);
    CHECK(sink.allRecords.empty());
    CHECK(edits.dirtyPages().empty());
}

// 34. Replaying the journal over the seed rebuilds the live world.
void replayMatchesLive() {
    BrickMap live(4096);
    generateOrFail(live, {7, 3});
    MemorySink sink;
    ara::Edits edits(live, &sink);
    const std::array<ara::VoxelEdit, 3> batch{
        ara::VoxelEdit{1, 30, 1, 5}, ara::VoxelEdit{2, 41, 2, 5}, ara::VoxelEdit{0, 1, 0, 0}};
    const auto applied = edits.apply(batch, ara::EditOrigin::Edit);
    CHECK(applied.has_value());
    CHECK(edits.dirtyPages().size() == 2);
    CHECK(sink.syncs == 1);

    const auto decoded = ara::decodeJournalBatch(sink.bytes);
    CHECK(decoded.has_value());
    if (!decoded) {
        return;
    }
    BrickMap replayed(4096);
    CHECK(ara::replayJournal(replayed, 7, 3, *decoded).has_value());
    CHECK(ara::terrainHash(replayed) == ara::terrainHash(live));

    const std::array<IVec3, 10> samples{
        IVec3{1, 30, 1},  IVec3{2, 41, 2}, IVec3{0, 1, 0}, IVec3{-3, 2, 4},  IVec3{5, 10, -2},
        IVec3{-8, 0, -8}, IVec3{0, 25, 0}, IVec3{3, 3, 3}, IVec3{-1, 1, -1}, IVec3{6, 20, 6}};
    for (const IVec3 &sample : samples) {
        CHECK(replayed.voxelAt(sample).packed == live.voxelAt(sample).packed);
    }
}

// 35. Replay fails closed when the block sequence is out of order.
void replayRejectsOrder() {
    BrickMap live(4096);
    generateOrFail(live, {7, 3});
    MemorySink sink;
    ara::Edits edits(live, &sink);
    const std::array<ara::VoxelEdit, 1> first{ara::VoxelEdit{0, 1, 0, 5}};
    const std::array<ara::VoxelEdit, 1> second{ara::VoxelEdit{1, 1, 0, 5}};
    CHECK(edits.apply(first, ara::EditOrigin::Edit).has_value());
    CHECK(edits.apply(second, ara::EditOrigin::Edit).has_value());
    CHECK(sink.allRecords.size() == 2);

    std::vector<ara::JournalRecord> swapped = sink.allRecords;
    std::swap(swapped[0], swapped[1]);
    BrickMap replayed(4096);
    CHECK(!ara::replayJournal(replayed, 7, 3, swapped).has_value());
}

// 36. Edit order matters: two writes to the same voxel hash by their final value.
void worldHashOrderMatters() {
    const auto build = [](bool stoneFirst) {
        BrickMap map(4096);
        generateOrFail(map, {1, 3});
        MemorySink sink;
        ara::Edits edits(map, &sink);
        std::array<ara::VoxelEdit, 2> batch{ara::VoxelEdit{0, 1, 0, 5}, ara::VoxelEdit{0, 1, 0, 0}};
        if (!stoneFirst) {
            std::swap(batch[0], batch[1]);
        }
        CHECK(edits.apply(batch, ara::EditOrigin::Edit).has_value());
        return ara::terrainHash(map);
    };
    CHECK(build(true) != build(false));
}

// 37. A generation that does not fit the page pool is an error, never a
//     silently truncated world (D11).
void terrainDoesNotFit() {
    // 4 pages = 256 bricks; radius 8 spans 4 x 4 x 1 = 16 pages.
    BrickMap map(256);
    CHECK(map.capacityPages() == 4);
    CHECK(ara::terrainPages({1, 8}) == 16);
    const auto generated = ara::generateTerrain(map, {1, 8});
    CHECK(!generated.has_value());
    CHECK(generated.error() == ErrorCode::WorldDoesNotFit);
    CHECK(map.contentEvictions() == 0); // failed on exhaustion, not on an alias
}

// 38. A world that fits the pool exactly is generated without evicting any page
//     that held revealed terrain, and the page count is terrainPages().
void terrainFitsWithoutEvictions() {
    constexpr i32 kRadius = 16; // 8 x 8 x 1 = 64 pages, exactly the pool below
    BrickMap map(4096);         // 4096 bricks = 64 pages
    CHECK(map.capacityPages() == 64);
    CHECK(ara::terrainPages({1, kRadius}) == 64);
    const auto generated = ara::generateTerrain(map, {1, kRadius});
    CHECK(generated.has_value());
    CHECK(!generated->empty());
    CHECK(map.contentEvictions() == 0);
    CHECK(map.pagesResident() == 64);
    CHECK(map.allocatedCount() > 0);
    // The boot numbers: 256 MiB and the default radius.
    CHECK(BrickMap::bricksForBudget(std::size_t{256} << 20) == 243136);
    CHECK(ara::terrainPages({1, 64}) == 1024);
}

// 39. An Origin::Edit eviction is a normal eviction (D8), not a failure.
void editEvictsWithoutError() {
    BrickMap map(128); // two pages
    MemorySink sink;
    ara::Edits edits(map, &sink);
    const std::array<ara::VoxelEdit, 1> first{ara::VoxelEdit{1, 1, 1, 5}};
    CHECK(edits.apply(first, ara::EditOrigin::Edit).has_value());
    CHECK(map.voxelAt(IVec3{1, 1, 1}).id() == 5);

    // Voxel x = 1024 is page x = 32, the same ring cell as page 0: the edit
    // evicts a page with revealed terrain and still succeeds.
    const std::array<ara::VoxelEdit, 1> alias{ara::VoxelEdit{1024, 1, 1, 7}};
    CHECK(edits.apply(alias, ara::EditOrigin::Edit).has_value());
    CHECK(map.contentEvictions() == 1);
    CHECK(map.voxelAt(IVec3{1, 1, 1}).isAir());
    CHECK(map.voxelAt(IVec3{1024, 1, 1}).id() == 7);
}

// 40. The 32³ page ring caps the world at radius 64 bricks: a larger radius
//     aliases pages even when the pool holds every page the generation asks
//     for, and losing revealed terrain fails the boot (D11, commit F).
void terrainRingAliasFails() {
    const ara::TerrainParams params{1, 66};
    const std::size_t pages = ara::terrainPages(params);
    CHECK(pages == 1156);                      // 34 x 34 x 1 pages: two past the 32-page ring on x
    BrickMap map(pages * ara::kBricksPerPage); // the pool holds all of them
    CHECK(map.capacityPages() == pages);
    const auto generated = ara::generateTerrain(map, params);
    CHECK(!generated.has_value());
    CHECK(generated.error() == ErrorCode::WorldDoesNotFit);
    // The pool was big enough for every requested page, so this is the alias
    // guard and not exhaustion: a page with published terrain was evicted by
    // the ring before the loop ended.
    CHECK(map.contentEvictions() > 0);
}

// 41. An Origin::Edit that runs out of page slots fails before the journal
//     block: no record of an edit that did not happen, no reused seq, and the
//     next commit continues the sequence (commit F).
void editsOutOfMemoryKeepsJournal() {
    BrickMap live(64); // one page: the first batch fills it, the next cannot fit
    MemorySink sink;
    ara::Edits edits(live, &sink);

    const std::array<ara::VoxelEdit, 1> first{ara::VoxelEdit{0, 1, 0, 5}};
    CHECK(edits.apply(first, ara::EditOrigin::Edit).has_value());
    const u64 afterFirst = ara::terrainHash(live);

    // Voxel x = 32 is page (1,0,0): another ring cell, and the pool is full.
    const std::array<ara::VoxelEdit, 1> full{ara::VoxelEdit{32, 1, 0, 7}};
    CHECK(!edits.apply(full, ara::EditOrigin::Edit).has_value());
    CHECK(edits.dirtyPages().empty());
    CHECK(ara::terrainHash(live) == afterFirst); // nothing changed, not even a page
    CHECK(live.voxelAt(IVec3{32, 1, 0}).isAir());

    const std::array<ara::VoxelEdit, 1> second{ara::VoxelEdit{1, 1, 0, 6}};
    CHECK(edits.apply(second, ara::EditOrigin::Edit).has_value());
    CHECK(sink.syncs == 2); // only the applies that committed reached the sink

    // Blocks carry seq 1 then 2: the failed apply consumed no sequence number,
    // so the sink never repeats one (the old bug wrote "1 2 2").
    std::vector<u64> seqs;
    std::size_t pos = 0;
    while (pos + ara::kJournalHeaderBytes <= sink.bytes.size()) {
        u64 seq = 0;
        u32 count = 0;
        for (u32 i = 0; i < 8; ++i) {
            seq |= static_cast<u64>(sink.bytes[pos + 8 + i]) << (8 * i);
        }
        for (u32 i = 0; i < 4; ++i) {
            count |= static_cast<u32>(sink.bytes[pos + 16 + i]) << (8 * i);
        }
        CHECK(count > 0);
        seqs.push_back(seq);
        pos +=
            ara::kJournalHeaderBytes + static_cast<std::size_t>(count) * ara::kJournalRecordBytes;
    }
    CHECK(seqs.size() == 2);
    CHECK(seqs.size() == 2 && seqs[0] == 1 && seqs[1] == 2);
    CHECK(sink.allRecords.size() == 2); // one record per committed apply

    // Replaying the sink rebuilds the live store exactly.
    BrickMap replayed(64);
    CHECK(ara::replayJournal(replayed, 1, 0, sink.allRecords).has_value());
    CHECK(ara::terrainHash(replayed) == ara::terrainHash(live));
    CHECK(replayed.voxelAt(IVec3{0, 1, 0}).id() == 5);
    CHECK(replayed.voxelAt(IVec3{1, 1, 0}).id() == 6);
    CHECK(replayed.voxelAt(IVec3{32, 1, 0}).isAir());
}

// 42. An Origin::Edit that would alias-evict a page with published content and
//     then fails in the journal must leave the store untouched: nothing is
//     evicted before the block is durable (commit G), so live == replay(sink).
void editAliasFailsJournalKeepsStore() {
    BrickMap live(128); // two pages
    MemorySink sink;
    ara::Edits edits(live, &sink);
    const std::array<ara::VoxelEdit, 1> first{ara::VoxelEdit{1, 1, 1, 5}};
    CHECK(edits.apply(first, ara::EditOrigin::Edit).has_value());
    CHECK(live.voxelAt(IVec3{1, 1, 1}).id() == 5);

    const u64 before = ara::terrainHash(live);
    const std::size_t pagesBefore = live.pagesResident();
    const std::size_t bricksBefore = live.allocatedCount();
    CHECK(pagesBefore == 1);

    // Voxel x = 1024 is page x = 32, the same ring cell as page 0: the edit
    // aliases the page that holds the journaled brick. The sink fails at append,
    // before any mutation is allowed to happen.
    FailingSink failing;
    ara::Edits failingEdits(live, &failing);
    const std::array<ara::VoxelEdit, 1> alias{ara::VoxelEdit{1024, 1, 1, 7}};
    CHECK(!failingEdits.apply(alias, ara::EditOrigin::Edit).has_value());
    CHECK(failingEdits.dirtyPages().empty());
    CHECK(ara::terrainHash(live) == before);
    CHECK(live.pagesResident() == pagesBefore);
    CHECK(live.allocatedCount() == bricksBefore);
    CHECK(live.voxelAt(IVec3{1, 1, 1}).id() == 5); // the journaled brick survived

    // The successful journal replays to the live store.
    BrickMap replayed(128);
    CHECK(ara::replayJournal(replayed, 1, 0, sink.allRecords).has_value());
    CHECK(ara::terrainHash(replayed) == ara::terrainHash(live));
    CHECK(replayed.voxelAt(IVec3{1, 1, 1}).id() == 5);
}

// 43. A sync() failure is handled like an append failure: the block is not
//     exposed, nothing mutates and no sequence number is consumed (commit G).
void journalSyncFailureAborts() {
    BrickMap live(4096);
    generateOrFail(live, {1, 3});
    const u64 before = ara::terrainHash(live);
    FlakySyncSink sink;
    sink.m_failSync = true;
    ara::Edits edits(live, &sink);
    const std::array<ara::VoxelEdit, 1> batch{ara::VoxelEdit{0, 1, 0, 7}};
    CHECK(!edits.apply(batch, ara::EditOrigin::Edit).has_value());
    CHECK(edits.dirtyPages().empty());
    CHECK(ara::terrainHash(live) == before);
    CHECK(live.voxelAt(IVec3{0, 1, 0}).id() != 7);
    CHECK(sink.m_committed.empty()); // the block was not exposed

    // The next apply succeeds and its block carries seq 1: the failed apply
    // consumed no sequence number.
    sink.m_failSync = false;
    CHECK(edits.apply(batch, ara::EditOrigin::Edit).has_value());
    CHECK(sink.syncs == 1);
    CHECK(sink.m_committed.size() == 1 && sink.m_committed[0].seq == 1);
    CHECK(live.voxelAt(IVec3{0, 1, 0}).id() == 7);

    BrickMap replayed(4096);
    CHECK(ara::replayJournal(replayed, 1, 3, sink.m_committed).has_value());
    CHECK(ara::terrainHash(replayed) == ara::terrainHash(live));
}

// 44. After a batch fails, the store is still healthy: a later Origin::Edit that
//     alias-evicts on purpose succeeds (D8) and replay still matches live.
void editAliasSucceedsAfterFailedEdit() {
    BrickMap live(128); // two pages
    MemorySink sink;
    ara::Edits edits(live, &sink);
    const std::array<ara::VoxelEdit, 1> first{ara::VoxelEdit{1, 1, 1, 5}};
    CHECK(edits.apply(first, ara::EditOrigin::Edit).has_value());

    // A batch that would alias page 0 fails at the journal: nothing is evicted.
    FailingSink failing;
    ara::Edits failingEdits(live, &failing);
    const std::array<ara::VoxelEdit, 1> alias{ara::VoxelEdit{1024, 1, 1, 7}};
    CHECK(!failingEdits.apply(alias, ara::EditOrigin::Edit).has_value());
    CHECK(live.voxelAt(IVec3{1, 1, 1}).id() == 5);

    // The same edit on the real sink now commits and evicts page 0 normally.
    CHECK(edits.apply(alias, ara::EditOrigin::Edit).has_value());
    CHECK(live.contentEvictions() == 1);
    CHECK(live.voxelAt(IVec3{1, 1, 1}).isAir());
    CHECK(live.voxelAt(IVec3{1024, 1, 1}).id() == 7);

    BrickMap replayed(128);
    CHECK(ara::replayJournal(replayed, 1, 0, sink.allRecords).has_value());
    CHECK(ara::terrainHash(replayed) == ara::terrainHash(live));
    CHECK(replayed.voxelAt(IVec3{1024, 1, 1}).id() == 7);
    CHECK(replayed.voxelAt(IVec3{1, 1, 1}).isAir());
}

// 45. A batch whose later edit alias-evicts the page of an earlier edit must
//     not let that earlier write land in the memory the eviction handed over:
//     the slice-2 ghost (commit H). The batch is applied, the evicted page's
//     voxel is gone, and the surviving page matches a store written by its own
//     edit alone.
void editBatchAliasWritesToOwner() {
    BrickMap live(256); // four pages
    MemorySink sink;
    ara::Edits edits(live, &sink);
    const std::array<ara::VoxelEdit, 1> first{ara::VoxelEdit{0, 1, 0, 5}};
    CHECK(edits.apply(first, ara::EditOrigin::Edit).has_value());
    CHECK(live.voxelAt(IVec3{0, 1, 0}).id() == 5);

    // (1,1,2) is page 0; (1024,1,1) is page 32, the same ring cell. The second
    // edit evicts page 0; the first must not write into page 32's brick.
    const std::array<ara::VoxelEdit, 2> batch{ara::VoxelEdit{1, 1, 2, 9},
                                              ara::VoxelEdit{1024, 1, 1, 7}};
    CHECK(edits.apply(batch, ara::EditOrigin::Edit).has_value());
    CHECK(live.pageSlot(ara::PageCoord{0, 0, 0}) == ara::kBrickEmpty);
    CHECK(live.pageSlot(ara::PageCoord{32, 0, 0}) != ara::kBrickEmpty);
    CHECK(live.voxelAt(IVec3{1025, 1, 2}).isAir()); // the ghost that used to appear
    CHECK(live.voxelAt(IVec3{1024, 1, 1}).id() == 7);
    CHECK(edits.dirtyPages().size() == 1); // only the page that still exists
    CHECK(edits.dirtyPages()[0].x == 32);

    // Page 32 holds exactly what its own edit wrote: no smuggled voxel.
    BrickMap reference(256);
    MemorySink referenceSink;
    ara::Edits referenceEdits(reference, &referenceSink);
    const std::array<ara::VoxelEdit, 1> onlyB{ara::VoxelEdit{1024, 1, 1, 7}};
    CHECK(referenceEdits.apply(onlyB, ara::EditOrigin::Edit).has_value());
    CHECK(live.pageHash(ara::PageCoord{32, 0, 0}) == reference.pageHash(ara::PageCoord{32, 0, 0}));

    // Replay applies the same blocks to an empty store and lands on the same
    // content: both lose page 0, neither grows a ghost.
    BrickMap replayed(256);
    CHECK(ara::replayJournal(replayed, 1, 0, sink.allRecords).has_value());
    CHECK(ara::terrainHash(replayed) == ara::terrainHash(live));
    CHECK(replayed.voxelAt(IVec3{1025, 1, 2}).isAir());
    CHECK(replayed.voxelAt(IVec3{1024, 1, 1}).id() == 7);
    CHECK(replayed.voxelAt(IVec3{0, 1, 0}).isAir()); // page 0 was evicted in both
}

// 46. The same multi-page batch without any alias writes every voxel where it
//     belongs and marks both pages dirty.
void editBatchTwoPagesNoAlias() {
    BrickMap live(1024); // many pages: (0,0,0) and (1,0,0) both fit, no alias
    MemorySink sink;
    ara::Edits edits(live, &sink);
    const std::array<ara::VoxelEdit, 2> batch{ara::VoxelEdit{1, 1, 1, 9},
                                              ara::VoxelEdit{36, 2, 2, 7}};
    CHECK(edits.apply(batch, ara::EditOrigin::Edit).has_value());
    CHECK(live.voxelAt(IVec3{1, 1, 1}).id() == 9);
    CHECK(live.voxelAt(IVec3{36, 2, 2}).id() == 7);
    CHECK(live.pagesResident() == 2);
    CHECK(live.contentEvictions() == 0);
    CHECK(edits.dirtyPages().size() == 2);

    BrickMap replayed(1024);
    CHECK(ara::replayJournal(replayed, 1, 0, sink.allRecords).has_value());
    CHECK(ara::terrainHash(replayed) == ara::terrainHash(live));
    CHECK(replayed.voxelAt(IVec3{1, 1, 1}).id() == 9);
    CHECK(replayed.voxelAt(IVec3{36, 2, 2}).id() == 7);
}

// 47. A Generation alias that would discard revealed terrain is refused even
//     when the target brick's wrapped top-grid slot is already published by the
//     page the ring aliases. findBrickForWrite() resolves through the wrapped
//     128³ grid, so a plan that trusts it as-is skips the D11 check and the
//     commit evicts the page with its terrain (regression from G).
void editGenerationAliasRefusesContent() {
    BrickMap live(256); // four pages
    MemorySink sink;
    ara::Edits edits(live, &sink);
    const std::array<ara::VoxelEdit, 1> seed{ara::VoxelEdit{1, 1, 1, 5}}; // page 0, brick (0,0,0)
    CHECK(edits.apply(seed, ara::EditOrigin::Edit).has_value());
    CHECK(live.voxelAt(IVec3{1, 1, 1}).id() == 5);
    const u64 before = ara::terrainHash(live);
    const std::size_t pagesBefore = live.pagesResident();
    const std::size_t bricksBefore = live.allocatedCount();

    // (1025,1,1) is brick (128,0,0), page (32,0,0): the same ring cell AND the
    // same wrapped top-grid slot (x=0) as brick (0,0,0), which page 0 published.
    // On 9879223 the plan read the wrapped slot as "already there", skipped the
    // reservation and the D11 check, and the commit evicted page 0.
    const std::array<ara::VoxelEdit, 1> occupiedSlot{ara::VoxelEdit{1025, 1, 1, 9}};
    const auto refused = edits.apply(occupiedSlot, ara::EditOrigin::Generation);
    CHECK(!refused.has_value());
    if (!refused) {
        CHECK(refused.error() == ErrorCode::WorldDoesNotFit);
    }
    CHECK(live.contentEvictions() == 0);
    CHECK(live.pagesResident() == pagesBefore);
    CHECK(live.allocatedCount() == bricksBefore);
    CHECK(live.voxelAt(IVec3{1, 1, 1}).id() == 5); // revealed terrain survived
    CHECK(ara::terrainHash(live) == before);
    CHECK(edits.dirtyPages().empty());

    // Control: the same alias when the target brick's wrapped slot is empty
    // (brick (129,0,0), slot x=1) must also refuse — it already did on 9879223;
    // the fix must not disturb it.
    const std::array<ara::VoxelEdit, 1> emptySlot{ara::VoxelEdit{1032, 1, 1, 9}};
    const auto controlRefused = edits.apply(emptySlot, ara::EditOrigin::Generation);
    CHECK(!controlRefused.has_value());
    if (!controlRefused) {
        CHECK(controlRefused.error() == ErrorCode::WorldDoesNotFit);
    }
    CHECK(live.contentEvictions() == 0);
    CHECK(ara::terrainHash(live) == before);
}

// 48. A batch that cycles one ring cell through more pages than the pool holds
//     free still fits: a page the plan evicted and then re-allocated is not
//     counted twice, and its second eviction hands the slot back. On 9879223
//     the stale `m_evicted` entry made the plan report OutOfMemory for a batch
//     that fits (the slice-2 multi-page world.edit).
void editBatchReusesRingCellPages() {
    BrickMap live(256); // four pages, one free after the seed
    MemorySink sink;
    ara::Edits edits(live, &sink);
    const std::array<ara::VoxelEdit, 3> seed{ara::VoxelEdit{1, 1, 1, 5},   // page 0, ring cell 0
                                             ara::VoxelEdit{33, 1, 1, 5},  // page 1, ring cell 1
                                             ara::VoxelEdit{65, 1, 1, 5}}; // page 2, ring cell 2
    CHECK(edits.apply(seed, ara::EditOrigin::Edit).has_value());
    CHECK(live.pagesResident() == 3);
    CHECK(live.freePageCount() == 1);

    // Six bricks over pages 32 / 0 / 64 / 0 / 32 / 64 — all ring cell x=0, the
    // cell page 0 already holds. Only one of the three can be resident at once.
    const std::array<ara::VoxelEdit, 6> batch{
        ara::VoxelEdit{1032, 1, 1, 7}, ara::VoxelEdit{16, 1, 1, 8},
        ara::VoxelEdit{2056, 1, 1, 9}, ara::VoxelEdit{24, 1, 1, 8},
        ara::VoxelEdit{1040, 1, 1, 7}, ara::VoxelEdit{2064, 1, 1, 9}};
    const auto batched = edits.apply(batch, ara::EditOrigin::Edit);
    CHECK(batched.has_value()); // red on 9879223: OutOfMemory

    // Only the page resident at commit (64) is written and dirty; the pages the
    // ring moved away from are gone from the store.
    CHECK(live.pagesResident() == 3);
    CHECK(live.freePageCount() == 1);
    CHECK(live.contentEvictions() == 1); // page 0 held revealed terrain
    CHECK(live.voxelAt(IVec3{2056, 1, 1}).id() == 9);
    CHECK(live.voxelAt(IVec3{2064, 1, 1}).id() == 9);
    CHECK(edits.dirtyPages().size() == 1);
    if (edits.dirtyPages().size() == 1) {
        CHECK(edits.dirtyPages()[0].x == 64);
    }

    // The same blocks replayed over the seed land on the same content.
    BrickMap replayed(256);
    CHECK(ara::replayJournal(replayed, 1, 0, sink.allRecords).has_value());
    CHECK(ara::terrainHash(replayed) == ara::terrainHash(live));
    CHECK(replayed.voxelAt(IVec3{2056, 1, 1}).id() == 9);
    CHECK(replayed.voxelAt(IVec3{2064, 1, 1}).id() == 9);
}

// 49. Phase 3 must not write out of the pool when the plan and the commit
//     disagree: a release build has no assert, so an unresolved index is a
//     runtime error (InvariantViolation) instead of writeLocal(kBrickEmpty).
void editRuntimeGuardRejectsUnresolved() {
    // The seam the commit calls before every writeLocal(): a real pool index
    // passes, kBrickEmpty is refused with a visible error code.
    CHECK(ara::edit_detail::requireResolvedIndex(BrickIndex{0}).has_value());
    const auto unresolved = ara::edit_detail::requireResolvedIndex(ara::kBrickEmpty);
    CHECK(!unresolved.has_value());
    if (!unresolved) {
        CHECK(unresolved.error() == ErrorCode::InvariantViolation);
    }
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
    {"terrain-radius-halfopen", terrainRadiusHalfopen},
    {"terrain-bounds", terrainBounds},
    {"raycast-hits-terrain", raycastHitsTerrain},
    {"raycast-misses-sky", raycastMissesSky},
    {"raycast-bounds", raycastBounds},
    {"page-allocates-contiguous", pageAllocatesContiguous},
    {"page-cleared-on-allocation", pageClearedOnAllocation},
    {"page-alias-evicts", pageAliasEvicts},
    {"page-hash-slot-independent", pageHashSlotIndependent},
    {"world-hash-capacity-independent", worldHashCapacityIndependent},
    {"world-hash-one-voxel", worldHashOneVoxel},
    {"journal-roundtrip", journalRoundtrip},
    {"journal-sink-failure-aborts", journalSinkFailureAborts},
    {"edits-reject-out-of-range", editsRejectOutOfRange},
    {"replay-matches-live", replayMatchesLive},
    {"replay-rejects-order", replayRejectsOrder},
    {"world-hash-order-matters", worldHashOrderMatters},
    {"terrain-does-not-fit", terrainDoesNotFit},
    {"terrain-fits-without-evictions", terrainFitsWithoutEvictions},
    {"edit-evicts-without-error", editEvictsWithoutError},
    {"terrain-ring-alias-fails", terrainRingAliasFails},
    {"edits-out-of-memory-keeps-journal", editsOutOfMemoryKeepsJournal},
    {"edit-alias-fails-journal-keeps-store", editAliasFailsJournalKeepsStore},
    {"journal-sync-failure-aborts", journalSyncFailureAborts},
    {"edit-alias-succeeds-after-failed-edit", editAliasSucceedsAfterFailedEdit},
    {"edit-batch-alias-writes-to-owner", editBatchAliasWritesToOwner},
    {"edit-batch-two-pages-no-alias", editBatchTwoPagesNoAlias},
    {"edit-generation-alias-refuses-content", editGenerationAliasRefusesContent},
    {"edit-batch-reuses-ring-cell-pages", editBatchReusesRingCellPages},
    {"edit-runtime-guard-rejects-unresolved", editRuntimeGuardRejectsUnresolved},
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
