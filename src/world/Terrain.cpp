// ara-engine: deterministic terrain generation (CPU only)

#include "world/Terrain.h"

#include <algorithm>
#include <cstddef>

namespace ara {
namespace {

// Surface height in voxels above y = 0 (y grows up). 20..31 voxels is 1.0..1.55 m
// of rolling ground, so the whole terrain fits in four brick layers.
constexpr i32 kBaseHeightVoxels = 20;
constexpr i32 kCoarseAmplitudeVoxels = 8; // 40 cm hills
constexpr i32 kFineAmplitudeVoxels = 3;   // 15 cm steps
constexpr i32 kTopHeightVoxels = kBaseHeightVoxels + kCoarseAmplitudeVoxels + kFineAmplitudeVoxels;
// Brick layers 0..kBricksPerColumn-1 cover every solid voxel of the heightmap.
constexpr i32 kBricksPerColumn = (kTopHeightVoxels + kBrickSize) / kBrickSize;

constexpr u32 mixU32(u32 value) {
    value ^= value >> 16;
    value *= 0x7FEB352Du;
    value ^= value >> 15;
    value *= 0x846CA68Bu;
    value ^= value >> 16;
    return value;
}

u32 hashColumn(i32 x, i32 z, u32 seed) {
    u32 hash = mixU32(static_cast<u32>(x) * 0x9E3779B1u);
    hash = mixU32(hash ^ (static_cast<u32>(z) * 0x85EBCA77u));
    return mixU32(hash ^ (seed * 0xC2B2AE3Du));
}

// Two octaves of hashed value noise: a coarse 8-voxel (40 cm) hill field plus a
// fine per-voxel step. No interpolation, so it is cheap and trivially stable.
i32 surfaceHeight(i32 x, i32 z, u32 seed) {
    const u32 coarse = hashColumn(x >> kBrickShift, z >> kBrickShift, seed);
    const u32 fine = hashColumn(x, z, seed ^ 0xA5A5A5A5u);
    return kBaseHeightVoxels +
           static_cast<i32>(coarse % static_cast<u32>(kCoarseAmplitudeVoxels + 1)) +
           static_cast<i32>(fine % static_cast<u32>(kFineAmplitudeVoxels + 1));
}

// Material by depth below the surface: top layer grass, two of dirt, stone below.
u16 materialAtDepth(i32 depth) {
    if (depth == 0) {
        return kVoxelGrass;
    }
    if (depth <= 2) {
        return kVoxelDirt;
    }
    return kVoxelStone;
}

} // namespace

TerrainBounds generateTerrain(BrickMap &map, TerrainParams params) {
    const i32 radius = std::max(params.radiusBricks, 0);

    // Accumulated over the bricks actually published, so the AABB never claims a
    // brick that a full pool or a ring collision kept out.
    constexpr i32 kSentinelMin = 0x7FFFFFFF;
    constexpr i32 kSentinelMax = -0x7FFFFFFF;
    IVec3 boundsMin{kSentinelMin, kSentinelMin, kSentinelMin};
    IVec3 boundsMax{kSentinelMax, kSentinelMax, kSentinelMax};

    // Half-open on x and z: [-R, R). At R = 64 that is exactly the 128-wide top
    // grid, so no brick inherits the terrain of the opposite edge.
    for (i32 bz = -radius; bz < radius; ++bz) {
        for (i32 bx = -radius; bx < radius; ++bx) {
            // The 8x8 column heights of this brick footprint, computed once per
            // brick instead of once per voxel (8 hashes per column, 64 per brick).
            i32 heights[kBrickSize][kBrickSize];
            i32 maxHeight = 0;
            for (i32 lz = 0; lz < kBrickSize; ++lz) {
                for (i32 lx = 0; lx < kBrickSize; ++lx) {
                    const i32 height =
                        surfaceHeight(bx * kBrickSize + lx, bz * kBrickSize + lz, params.seed);
                    heights[lz][lx] = height;
                    maxHeight = std::max(maxHeight, height);
                }
            }

            for (i32 by = 0; by < kBricksPerColumn; ++by) {
                const i32 brickBaseY = by * kBrickSize;
                if (maxHeight <= brickBaseY) {
                    continue; // the whole brick is above the surface: air
                }
                const IVec3 brickCoord{bx, by, bz};
                if (map.beginGeneration(brickCoord) == kBrickEmpty) {
                    // Pool exhausted, or the slot is already taken (the top grid
                    // is a 128-wide ring: opposite edges of a large radius alias).
                    continue;
                }
                for (i32 lz = 0; lz < kBrickSize; ++lz) {
                    for (i32 lx = 0; lx < kBrickSize; ++lx) {
                        const i32 height = heights[lz][lx];
                        for (i32 ly = 0; ly < kBrickSize; ++ly) {
                            const i32 worldY = brickBaseY + ly;
                            if (worldY >= height) {
                                break; // solid below the surface, air above
                            }
                            PackedVoxel voxel;
                            voxel.setId(materialAtDepth(height - 1 - worldY));
                            map.setVoxel(IVec3{bx * kBrickSize + lx, worldY, bz * kBrickSize + lz},
                                         voxel);
                        }
                    }
                }
                // Publish this brick before starting the next one: the pending
                // list stays one entry long, and no reader ever sees half a brick.
                map.revealPending();

                boundsMin = IVec3{std::min(boundsMin.x, bx), std::min(boundsMin.y, by),
                                  std::min(boundsMin.z, bz)};
                boundsMax = IVec3{std::max(boundsMax.x, bx), std::max(boundsMax.y, by),
                                  std::max(boundsMax.z, bz)};
            }
        }
    }

    TerrainBounds bounds;
    if (boundsMax.x >= boundsMin.x && boundsMax.y >= boundsMin.y && boundsMax.z >= boundsMin.z) {
        bounds.minBrick = boundsMin;
        bounds.maxBrick = boundsMax;
    }
    return bounds;
}

u64 terrainHash(const BrickMap &map) {
    constexpr u64 kOffsetBasis = 1469598103934665603ull;
    constexpr u64 kPrime = 1099511628211ull;

    u64 hash = kOffsetBasis;
    const auto feed = [&hash](const void *data, std::size_t bytes) {
        const auto *bytesData = static_cast<const unsigned char *>(data);
        for (std::size_t i = 0; i < bytes; ++i) {
            hash ^= bytesData[i];
            hash *= kPrime;
        }
    };

    for (const u32 word : map.topGridData()) {
        feed(&word, sizeof word);
    }
    for (const u32 word : map.poolData()) {
        feed(&word, sizeof word);
    }
    for (const u32 word : map.occupancyData()) {
        feed(&word, sizeof word);
    }
    for (const BrickHeader &header : map.headerData()) {
        feed(&header, sizeof header);
    }
    return hash;
}

} // namespace ara
