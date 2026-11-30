#pragma once
// ara-engine: packed voxel format and brick/world coordinate helpers
//
// This is the data layer of the world. No Vulkan, no Slang, no GLFW: the arrays
// built by BrickMap are exactly the bytes the GPU will receive, so the upload is
// a plain memcpy when #43 wires it up.

#include "core/Types.h"

#include <type_traits>

namespace ara {

// ── World and brick constants ──────────────────────────────────────────
// One voxel is 5 cm on a side. Every length crossing this API is in metres;
// conversion to voxels happens at the boundary, never inside the store.
inline constexpr f32 kVoxelSize = 0.05f;

// A brick is an 8³ cube: 512 voxels indexed by a 9-bit Morton code.
inline constexpr i32 kBrickSize = 8;
inline constexpr i32 kBrickShift = 3;
inline constexpr i32 kBrickAxisMask = kBrickSize - 1;
inline constexpr i32 kBrickVolume = kBrickSize * kBrickSize * kBrickSize;

// A page is 32³ voxels = 4³ bricks = 64 bricks: the unit of pool residency,
// dirty tracking, page hashing and journal records. Pool slots are handed out
// as contiguous pages, so a future per-page upload is a single 70.656 B copy.
inline constexpr i32 kPageBricksPerAxis = 4;
inline constexpr i32 kPageVoxelsPerAxis = kPageBricksPerAxis * kBrickSize; // 32
inline constexpr i32 kPageShift = 5;                                       // 32 == 1 << 5
inline constexpr std::size_t kBricksPerPage = static_cast<std::size_t>(kPageBricksPerAxis) *
                                              static_cast<std::size_t>(kPageBricksPerAxis) *
                                              static_cast<std::size_t>(kPageBricksPerAxis); // 64

// The top grid is a 128³ ring of brick-pool indices that wraps modulo 128 on
// all three axes (Y included), so the resident set stays centred on the player.
// 128 bricks × 8 voxels × 5 cm = 51.2 m per axis — the logical ring. The radius
// with full detail is whatever the pool can hold, not this constant.
inline constexpr i32 kTopGridSize = 128;
inline constexpr std::size_t kTopGridVolume =
    std::size_t{kTopGridSize} * std::size_t{kTopGridSize} * std::size_t{kTopGridSize};

// Empty slot in the top grid.
inline constexpr u32 kBrickEmpty = 0xFFFFFFFFu;

// ── Minimal material palette ───────────────────────────────────────────
// 0 is air. These three are what the #43 terrain generator writes; ids are
// just numbers to the store, and a table of names/properties is a later card.
inline constexpr u16 kVoxelStone = 1;
inline constexpr u16 kVoxelDirt = 2;
inline constexpr u16 kVoxelGrass = 3;

// ── Packed voxel ───────────────────────────────────────────────────────
// A voxel is a single u16, laid out exactly like the Rust prototype and the
// Slang shaders so the pool can be uploaded with a memcpy:
//   bits  0-8   material id (0 = air, 511 max)
//   bits  9-10  variant
//   bits 11-13  level (LOD)
//   bit     14  active flag
//   bit     15  dirty flag
struct PackedVoxel {
    u16 packed{0};

    static constexpr u16 kIdMask = 0x1FF;
    static constexpr u32 kVariantShift = 9;
    static constexpr u16 kVariantMask = 0x3;
    static constexpr u32 kLevelShift = 11;
    static constexpr u16 kLevelMask = 0x7;
    static constexpr u16 kActiveBit = static_cast<u16>(1u << 14);
    static constexpr u16 kDirtyBit = static_cast<u16>(1u << 15);

    static constexpr PackedVoxel air() { return {}; }

    constexpr u16 id() const { return static_cast<u16>(packed & kIdMask); }
    constexpr u16 variant() const {
        return static_cast<u16>((static_cast<u32>(packed) >> kVariantShift) & kVariantMask);
    }
    constexpr u16 level() const {
        return static_cast<u16>((static_cast<u32>(packed) >> kLevelShift) & kLevelMask);
    }
    constexpr bool isActive() const { return (packed & kActiveBit) != 0; }
    constexpr bool isDirty() const { return (packed & kDirtyBit) != 0; }
    constexpr bool isAir() const { return id() == 0; }

    constexpr void setId(u16 value) {
        packed = static_cast<u16>((packed & static_cast<u16>(~kIdMask)) | (value & kIdMask));
    }
    constexpr void setVariant(u16 value) {
        const u32 mask = static_cast<u32>(kVariantMask) << kVariantShift;
        packed = static_cast<u16>((static_cast<u32>(packed) & ~mask) |
                                  ((static_cast<u32>(value) & kVariantMask) << kVariantShift));
    }
    constexpr void setLevel(u16 value) {
        const u32 mask = static_cast<u32>(kLevelMask) << kLevelShift;
        packed = static_cast<u16>((static_cast<u32>(packed) & ~mask) |
                                  ((static_cast<u32>(value) & kLevelMask) << kLevelShift));
    }
    constexpr void setActive(bool value) {
        packed = value ? static_cast<u16>(packed | kActiveBit)
                       : static_cast<u16>(packed & static_cast<u16>(~kActiveBit));
    }
    constexpr void setDirty(bool value) {
        packed = value ? static_cast<u16>(packed | kDirtyBit)
                       : static_cast<u16>(packed & static_cast<u16>(~kDirtyBit));
    }
};

static_assert(sizeof(PackedVoxel) == 2, "PackedVoxel must stay a single u16");
static_assert(std::is_trivially_copyable_v<PackedVoxel>, "PackedVoxel is uploaded as bytes");

// ── Coordinate helpers ─────────────────────────────────────────────────
// Floor division for a positive divisor: `-1 / 8` truncates to 0, this gives -1.
// Brick coordinates must be exact for negative world positions.
constexpr i32 floorDiv(i32 value, i32 divisor) {
    const i32 quotient = value / divisor;
    const i32 remainder = value % divisor;
    return (remainder != 0 && remainder < 0) ? quotient - 1 : quotient;
}

// 64-bit floor division (negative dividend) for world coordinates. The ring
// top grid is an i32 cache; world-space edits speak i64 per axis (ADR-0001
// §4.1) and are mapped down to it inside src/world/ only.
constexpr i64 floorDiv64(i64 value, i64 divisor) {
    const i64 quotient = value / divisor;
    const i64 remainder = value % divisor;
    return (remainder != 0 && remainder < 0) ? quotient - 1 : quotient;
}

// World coordinates outside [-(1<<40), 1<<40) are rejected before any
// narrowing: that is the range the edit/journal layer guarantees.
inline constexpr i64 kMaxWorldCoord = i64{1} << 40;

// A brick coordinate in world space (i64 per axis); converted to the ring only
// when it reaches the top grid.
struct BrickCoord64 {
    i64 x{0};
    i64 y{0};
    i64 z{0};

    friend constexpr bool operator==(const BrickCoord64 &, const BrickCoord64 &) = default;
};

// A page coordinate in world space: floorDiv(worldVoxel, 32) per axis. It is
// the stable identity of a page across the ring and across capacities.
struct PageCoord {
    i64 x{0};
    i64 y{0};
    i64 z{0};

    friend constexpr bool operator==(const PageCoord &, const PageCoord &) = default;
    friend constexpr bool operator<(const PageCoord &a, const PageCoord &b) noexcept {
        if (a.x != b.x) {
            return a.x < b.x;
        }
        if (a.y != b.y) {
            return a.y < b.y;
        }
        return a.z < b.z;
    }
};

// World voxel coordinate -> brick coordinate in i64 (floor, negatives correct).
constexpr BrickCoord64 worldToBrick64(i64 x, i64 y, i64 z) {
    return {floorDiv64(x, kBrickSize), floorDiv64(y, kBrickSize), floorDiv64(z, kBrickSize)};
}

// Brick coordinate -> page coordinate (4 bricks per axis).
constexpr PageCoord brickToPage(BrickCoord64 brick) {
    return {floorDiv64(brick.x, kPageBricksPerAxis), floorDiv64(brick.y, kPageBricksPerAxis),
            floorDiv64(brick.z, kPageBricksPerAxis)};
}

// World voxel coordinate -> page coordinate (32 voxels per axis).
constexpr PageCoord worldToPage(i64 x, i64 y, i64 z) {
    return {floorDiv64(x, kPageVoxelsPerAxis), floorDiv64(y, kPageVoxelsPerAxis),
            floorDiv64(z, kPageVoxelsPerAxis)};
}

// Position of a brick inside its page, in the fixed 64-slot order: x fastest,
// then y, then z (index == bx + 4*by + 16*bz). Every per-page loop uses it.
constexpr std::size_t brickIndexInPage(i32 bx, i32 by, i32 bz) noexcept {
    return static_cast<std::size_t>(bx) +
           static_cast<std::size_t>(kPageBricksPerAxis) * static_cast<std::size_t>(by) +
           static_cast<std::size_t>(kPageBricksPerAxis) *
               static_cast<std::size_t>(kPageBricksPerAxis) * static_cast<std::size_t>(bz);
}

// Local 0..3 coordinate of a brick inside its page.
constexpr i32 brickLocalInPage(i64 brick, i64 page) noexcept {
    return static_cast<i32>(brick - page * kPageBricksPerAxis);
}

// Local 0..7 coordinate of a voxel inside its brick (works for negatives).
constexpr i32 voxelLocalInBrick(i64 world) noexcept {
    return static_cast<i32>(world & (kBrickSize - 1));
}

// World voxel coordinate -> brick coordinate (floor, correct for negatives).
constexpr IVec3 worldToBrick(IVec3 world) {
    return {floorDiv(world.x, kBrickSize), floorDiv(world.y, kBrickSize),
            floorDiv(world.z, kBrickSize)};
}

// World voxel coordinate -> local 0..7 coordinate inside its brick. Works for
// negatives too: -1 & 7 == 7.
constexpr IVec3 worldToLocal(IVec3 world) {
    return {world.x & kBrickAxisMask, world.y & kBrickAxisMask, world.z & kBrickAxisMask};
}

} // namespace ara
