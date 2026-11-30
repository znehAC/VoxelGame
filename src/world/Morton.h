#pragma once
// ara-engine: 9-bit Morton Z-order codec for 8³ brick-local coordinates
//
// The encoding is bit-for-bit identical to the Rust prototype and to the Slang
// shaders that walk a brick. Bit interleave: z2 y2 x2 z1 y1 x1 z0 y0 x0.

#include "core/Types.h"

namespace ara {

// Spread the low 3 bits of `value` into every third bit position.
//   0b00000abc -> 0b00a00b00c
constexpr u32 spreadBits3(u32 value) {
    u32 v = value & 0x7u;
    v = (v | (v << 4)) & 0x43u;
    v = (v | (v << 2)) & 0x49u;
    return v;
}

// Compact every third bit back into the low 3 bits. Inverse of spreadBits3.
constexpr u32 compactBits3(u32 value) {
    u32 v = value & 0x49u;
    v = (v | (v >> 2)) & 0x43u;
    v = (v | (v >> 4)) & 0x7u;
    return v;
}

// Encode local coordinates (each 0..7) into a 9-bit Morton code (0..511).
constexpr u32 mortonEncode(u32 x, u32 y, u32 z) {
    return spreadBits3(x) | (spreadBits3(y) << 1) | (spreadBits3(z) << 2);
}

// Decode a 9-bit Morton code back into local coordinates (each 0..7).
constexpr IVec3 mortonDecode(u32 code) {
    return {static_cast<i32>(compactBits3(code)), static_cast<i32>(compactBits3(code >> 1)),
            static_cast<i32>(compactBits3(code >> 2))};
}

} // namespace ara
