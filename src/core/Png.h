#pragma once
// ara-engine: minimal PNG writer (8-bit RGB, no alpha, no colour metadata)

#include "core/Base.h"
#include "core/Error.h"

namespace ara {

// Writes `width x height` pixels, read from an R16G16B16A16_SFLOAT buffer
// (8 bytes per pixel: r, g, b, a as little-endian binary16, top-down as the GPU
// hands it back), into an 8-bit RGB PNG.
//
// Quantisation rule — fixed, decided for reproducible goldens; do not "improve"
// it here:
//   c = clamp(rgb, 0, 1)  in LINEAR space
//   sRGB transfer function, the exact curve (NOT gamma 2.2)
//   round(x * 255)
// Alpha is ignored. No dithering, no gAMA/iCCP chunks, rows are written in the
// order they arrive (no vertical flip).
Result<void> writePngFromRGBA16F(const char *path, const u8 *pixels, u32 width, u32 height);

} // namespace ara
