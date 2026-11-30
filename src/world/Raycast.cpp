// ara-engine: CPU voxel raycast (two-level DDA, no GPU calls)

#include "world/Raycast.h"

#include "world/Morton.h"
#include "world/Voxel.h"

#include <algorithm>
#include <cmath>

namespace ara {
namespace {

constexpr f32 kDirectionEpsilon = 1e-8f; // treat an axis as parallel below this
constexpr f32 kEntryEpsilon = 1e-4f;     // voxel units, nudges the start off a boundary
constexpr f32 kInfinity = 1e30f;

[[nodiscard]] i32 floorToInt(f32 value) { return static_cast<i32>(std::floor(value)); }

[[nodiscard]] IVec3 floorToInt(Vec3 value) {
    return IVec3{floorToInt(value.x), floorToInt(value.y), floorToInt(value.z)};
}

[[nodiscard]] IVec3 clampCell(IVec3 cell, IVec3 lo, IVec3 hi) {
    return IVec3{std::clamp(cell.x, lo.x, hi.x), std::clamp(cell.y, lo.y, hi.y),
                 std::clamp(cell.z, lo.z, hi.z)};
}

[[nodiscard]] bool insideBounds(IVec3 brick, const TerrainBounds &bounds) {
    return brick.x >= bounds.minBrick.x && brick.x <= bounds.maxBrick.x &&
           brick.y >= bounds.minBrick.y && brick.y <= bounds.maxBrick.y &&
           brick.z >= bounds.minBrick.z && brick.z <= bounds.maxBrick.z;
}

// Face normal the ray sees when it crosses a cell boundary along `axis`: moving
// +X enters through the -X face (1), moving -X through the +X face (0), etc.
[[nodiscard]] u8 faceFromStep(i32 axis, i32 step) {
    if (axis == 0) {
        return static_cast<u8>(step > 0 ? 1 : 0);
    }
    if (axis == 1) {
        return static_cast<u8>(step > 0 ? 3 : 2);
    }
    return static_cast<u8>(step > 0 ? 5 : 4);
}

struct AxisDDA {
    i32 step = 0;
    f32 tMax = kInfinity;
    f32 tDelta = kInfinity;
};

// One axis of Amanatides–Woo, expressed in the ray parameter t (voxel units when
// `cellScale` is 1, brick units when it is 8). `origin`/`direction` are in voxel
// units; boundary positions are `(cell + (step>0)) * cellScale` in voxel units.
[[nodiscard]] AxisDDA setupAxis(f32 origin, f32 direction, i32 cell, f32 cellScale) {
    AxisDDA axis;
    if (std::abs(direction) < kDirectionEpsilon) {
        return axis;
    }
    axis.step = direction > 0.0f ? 1 : -1;
    const f32 boundary = static_cast<f32>(cell + (axis.step > 0 ? 1 : 0)) * cellScale;
    axis.tMax = (boundary - origin) / direction;
    axis.tDelta = cellScale / std::abs(direction);
    return axis;
}

} // namespace

RaycastHit raycastWorld(const BrickMap &map, const TerrainBounds &bounds, Vec3 origin,
                        Vec3 direction, f32 maxDistance) {
    RaycastHit result;
    if (bounds.empty() || !(maxDistance > 0.0f)) {
        return result;
    }
    const f32 length = glm::length(direction);
    if (!(length > kDirectionEpsilon)) {
        return result;
    }
    const Vec3 d = direction / length;

    // Work in voxel units throughout: t is a distance in voxels, converted back
    // to metres only when the hit is reported.
    const Vec3 o = origin / kVoxelSize;
    const Vec3 lo{static_cast<f32>(bounds.minBrick.x * kBrickSize),
                  static_cast<f32>(bounds.minBrick.y * kBrickSize),
                  static_cast<f32>(bounds.minBrick.z * kBrickSize)};
    const Vec3 hi{static_cast<f32>((bounds.maxBrick.x + 1) * kBrickSize),
                  static_cast<f32>((bounds.maxBrick.y + 1) * kBrickSize),
                  static_cast<f32>((bounds.maxBrick.z + 1) * kBrickSize)};
    const f32 tDistanceLimit = maxDistance / kVoxelSize;

    // ── Clip the ray to the terrain AABB (slab method) ─────────────────
    f32 tEnter = 0.0f;
    f32 tExit = tDistanceLimit;
    i32 entryAxis = -1;
    i32 entryStep = 0;
    for (i32 axis = 0; axis < 3; ++axis) {
        if (std::abs(d[axis]) < kDirectionEpsilon) {
            if (o[axis] < lo[axis] || o[axis] > hi[axis]) {
                return result; // parallel to this slab and outside it
            }
            continue;
        }
        f32 t0 = (lo[axis] - o[axis]) / d[axis];
        f32 t1 = (hi[axis] - o[axis]) / d[axis];
        if (t0 > t1) {
            std::swap(t0, t1);
        }
        if (t0 > tEnter) {
            tEnter = t0;
            entryAxis = axis;
            entryStep = d[axis] > 0.0f ? 1 : -1;
        }
        tExit = std::min(tExit, t1);
    }
    if (tEnter > tExit) {
        return result;
    }
    tEnter = std::max(tEnter, 0.0f);

    // ── Brick-level DDA ────────────────────────────────────────────────
    IVec3 brick = clampCell(floorToInt((o + d * tEnter) / static_cast<f32>(kBrickSize)),
                            bounds.minBrick, bounds.maxBrick);
    AxisDDA brickAxis[3];
    for (i32 axis = 0; axis < 3; ++axis) {
        brickAxis[axis] = setupAxis(o[axis], d[axis], brick[axis], static_cast<f32>(kBrickSize));
    }
    u8 brickFace = entryAxis >= 0 ? faceFromStep(entryAxis, entryStep) : 0;

    f32 tBrickEnter = tEnter;
    for (i32 guard = 0; guard < 4096; ++guard) {
        if (tBrickEnter > tExit || !insideBounds(brick, bounds)) {
            break;
        }
        const BrickIndex index = map.brickAt(brick);
        const f32 tBrickExit =
            std::min(brickAxis[0].tMax, std::min(brickAxis[1].tMax, brickAxis[2].tMax));

        if (index != kBrickEmpty && map.headerData()[index].solidCount != 0) {
            // ── Voxel-level DDA inside this brick ──────────────────────
            const f32 tVoxelEnd = std::min(tBrickExit, tExit);
            const Vec3 entryPoint = o + d * (tBrickEnter + kEntryEpsilon);
            const IVec3 brickMin{brick.x * kBrickSize, brick.y * kBrickSize, brick.z * kBrickSize};
            IVec3 cell =
                clampCell(floorToInt(entryPoint), brickMin,
                          brickMin + IVec3{kBrickSize - 1, kBrickSize - 1, kBrickSize - 1});
            AxisDDA voxelAxis[3];
            for (i32 axis = 0; axis < 3; ++axis) {
                voxelAxis[axis] = setupAxis(o[axis], d[axis], cell[axis], 1.0f);
            }
            u8 face = brickFace;
            f32 tVoxelEnter = tBrickEnter;

            for (i32 voxelGuard = 0; voxelGuard < 64; ++voxelGuard) {
                if (cell.x < brickMin.x || cell.x >= brickMin.x + kBrickSize ||
                    cell.y < brickMin.y || cell.y >= brickMin.y + kBrickSize ||
                    cell.z < brickMin.z || cell.z >= brickMin.z + kBrickSize) {
                    break; // left the brick through a corner
                }
                const IVec3 local = cell - brickMin;
                const u32 morton =
                    mortonEncode(static_cast<u32>(local.x), static_cast<u32>(local.y),
                                 static_cast<u32>(local.z));
                const std::size_t occupancyWord =
                    static_cast<std::size_t>(index) * BrickMap::kOccupancyWordsPerBrick +
                    (morton >> 5);
                const bool occupied =
                    ((map.occupancyData()[occupancyWord] >> (morton % 32u)) & 1u) != 0;
                if (occupied) {
                    const PackedVoxel voxel = map.voxelAt(cell);
                    if (!voxel.isAir()) {
                        result.hit = true;
                        result.t = tVoxelEnter * kVoxelSize;
                        result.voxel = cell;
                        result.face = face;
                        result.material = voxel.id();
                        return result;
                    }
                }
                if (voxelAxis[0].tMax <= voxelAxis[1].tMax &&
                    voxelAxis[0].tMax <= voxelAxis[2].tMax) {
                    tVoxelEnter = voxelAxis[0].tMax;
                    face = faceFromStep(0, voxelAxis[0].step);
                    voxelAxis[0].tMax += voxelAxis[0].tDelta;
                    cell.x += voxelAxis[0].step;
                } else if (voxelAxis[1].tMax <= voxelAxis[2].tMax) {
                    tVoxelEnter = voxelAxis[1].tMax;
                    face = faceFromStep(1, voxelAxis[1].step);
                    voxelAxis[1].tMax += voxelAxis[1].tDelta;
                    cell.y += voxelAxis[1].step;
                } else {
                    tVoxelEnter = voxelAxis[2].tMax;
                    face = faceFromStep(2, voxelAxis[2].step);
                    voxelAxis[2].tMax += voxelAxis[2].tDelta;
                    cell.z += voxelAxis[2].step;
                }
                if (tVoxelEnter > tVoxelEnd) {
                    break;
                }
            }
        }

        // ── Advance the brick DDA ──────────────────────────────────────
        if (brickAxis[0].tMax <= brickAxis[1].tMax && brickAxis[0].tMax <= brickAxis[2].tMax) {
            tBrickEnter = brickAxis[0].tMax;
            brickFace = faceFromStep(0, brickAxis[0].step);
            brickAxis[0].tMax += brickAxis[0].tDelta;
            brick.x += brickAxis[0].step;
        } else if (brickAxis[1].tMax <= brickAxis[2].tMax) {
            tBrickEnter = brickAxis[1].tMax;
            brickFace = faceFromStep(1, brickAxis[1].step);
            brickAxis[1].tMax += brickAxis[1].tDelta;
            brick.y += brickAxis[1].step;
        } else {
            tBrickEnter = brickAxis[2].tMax;
            brickFace = faceFromStep(2, brickAxis[2].step);
            brickAxis[2].tMax += brickAxis[2].tDelta;
            brick.z += brickAxis[2].step;
        }
    }
    return result;
}

} // namespace ara
