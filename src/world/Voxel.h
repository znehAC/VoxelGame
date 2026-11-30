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
