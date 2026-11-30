// ara-engine: minimal PNG writer (8-bit RGB, uncompressed deflate "stored"
// blocks). No zlib/libpng dependency: the file is bigger, but the output is
// byte-identical for identical input, which is what the golden captures need.

#include "core/Png.h"
#include "core/Log.h"

#include <array>
#include <bit>

namespace {

// ── CRC32 (PNG / IEEE 802.3) ──────────────────────────────────────────

constexpr std::array<u32, 256> makeCrcTable() {
    std::array<u32, 256> table{};
    for (u32 n = 0; n < 256; ++n) {
        u32 c = n;
        for (int k = 0; k < 8; ++k) {
            c = (c & 1u) != 0 ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
        table[n] = c;
    }
    return table;
}

constexpr std::array<u32, 256> kCrcTable = makeCrcTable();

// ── Adler-32 (zlib trailer) ───────────────────────────────────────────

u32 adler32(const u8 *data, std::size_t size) {
    u32 a = 1;
    u32 b = 0;
    for (std::size_t i = 0; i < size; ++i) {
        a = (a + data[i]) % 65521u;
        b = (b + a) % 65521u;
    }
    return (b << 16) | a;
}

// ── Pixel conversion ──────────────────────────────────────────────────

// IEEE 754 binary16 → binary32. Written out by hand because the project builds
// without RTTI/exceptions and this must not depend on <stdfloat> support.
f32 halfToFloat(u16 half) {
    const u32 sign = static_cast<u32>(half & 0x8000u) << 16;
    const u32 exponent = static_cast<u32>(half >> 10) & 0x1Fu;
    const u32 mantissa = static_cast<u32>(half) & 0x3FFu;

    if (exponent == 0) {
        if (mantissa == 0) {
            return std::bit_cast<f32>(sign); // +0 / -0
        }
        // Subnormal half: renormalise through float arithmetic.
        const f32 value = static_cast<f32>(mantissa) * (1.0f / 16777216.0f);
        return std::bit_cast<f32>(std::bit_cast<u32>(value) | sign);
    }
    if (exponent == 0x1F) {
        return std::bit_cast<f32>(sign | 0x7F800000u | (mantissa << 13)); // inf / nan
    }
    return std::bit_cast<f32>(sign | ((exponent + (127u - 15u)) << 23) | (mantissa << 13));
}

// Exact sRGB opto-electronic transfer function (linear → non-linear).
f64 linearToSrgb(f64 c) {
    if (c <= 0.0031308) {
        return 12.92 * c;
    }
    return 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
}

u8 quantize(f32 linear) {
    f64 c = static_cast<f64>(linear);
    if (!(c > 0.0)) { // also catches NaN
        c = 0.0;
    }
    if (c > 1.0) {
        c = 1.0;
    }
    f64 srgb = linearToSrgb(c);
    if (srgb < 0.0) {
        srgb = 0.0;
    }
    if (srgb > 1.0) {
        srgb = 1.0;
    }
    return static_cast<u8>(std::floor(srgb * 255.0 + 0.5));
}

// ── PNG chunk writing ─────────────────────────────────────────────────

bool writeBigEndian(std::FILE *file, u32 value) {
    const std::array<u8, 4> bytes = {
        static_cast<u8>((value >> 24) & 0xFFu),
        static_cast<u8>((value >> 16) & 0xFFu),
        static_cast<u8>((value >> 8) & 0xFFu),
        static_cast<u8>(value & 0xFFu),
    };
    return std::fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size();
}

// The CRC covers the chunk type plus its payload, in that order.
u32 chunkCrc(const std::array<u8, 4> &typeBytes, const u8 *data, std::size_t size) {
    u32 crc = 0xFFFFFFFFu;
    for (const u8 byte : typeBytes) {
        crc = kCrcTable[(crc ^ byte) & 0xFFu] ^ (crc >> 8);
    }
    for (std::size_t i = 0; i < size; ++i) {
        crc = kCrcTable[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFu;
}

bool writeChunk(std::FILE *file, const char type[4], const u8 *data, std::size_t size) {
    if (!writeBigEndian(file, static_cast<u32>(size))) {
        return false;
    }

    const std::array<u8, 4> typeBytes = {static_cast<u8>(type[0]), static_cast<u8>(type[1]),
                                         static_cast<u8>(type[2]), static_cast<u8>(type[3])};
    if (std::fwrite(typeBytes.data(), 1, typeBytes.size(), file) != typeBytes.size()) {
        return false;
    }
    if (size > 0 && std::fwrite(data, 1, size, file) != size) {
        return false;
    }

    return writeBigEndian(file, chunkCrc(typeBytes, data, size));
}

} // namespace

Result<void> ara::writePngFromRGBA16F(const char *path, const u8 *pixels, u32 width, u32 height) {
    if (path == nullptr || pixels == nullptr || width == 0 || height == 0) {
        return std::unexpected(ErrorCode::InvalidArgument);
    }

    // Raw scanlines: one filter byte (0 = None) + width * 3 RGB bytes.
    const std::size_t stride = 1 + (static_cast<std::size_t>(width) * 3);
    std::vector<u8> raw(stride * height, 0);

    for (u32 y = 0; y < height; ++y) {
        u8 *row = raw.data() + (static_cast<std::size_t>(y) * stride);
        row[0] = 0; // filter type: None
        const u8 *src = pixels + (static_cast<std::size_t>(y) * width * 8);
        u8 *dst = row + 1;
        for (u32 x = 0; x < width; ++x) {
            const u16 r = static_cast<u16>(src[0] | (static_cast<u16>(src[1]) << 8));
            const u16 g = static_cast<u16>(src[2] | (static_cast<u16>(src[3]) << 8));
            const u16 b = static_cast<u16>(src[4] | (static_cast<u16>(src[5]) << 8));
            dst[0] = quantize(halfToFloat(r));
            dst[1] = quantize(halfToFloat(g));
            dst[2] = quantize(halfToFloat(b));
            src += 8; // skip alpha
            dst += 3;
        }
    }

    std::FILE *file = std::fopen(path, "wb");
    if (file == nullptr) {
        LOG_ERROR("Could not open '%s' for writing", path);
        return std::unexpected(ErrorCode::CaptureFailed);
    }

    bool ok = true;

    // Signature
    const std::array<u8, 8> signature = {137, 80, 78, 71, 13, 10, 26, 10};
    ok = ok && std::fwrite(signature.data(), 1, signature.size(), file) == signature.size();

    // IHDR: 8-bit, truecolour (type 2), deflate, adaptive filtering, no interlace
    if (ok) {
        std::array<u8, 13> ihdr{};
        ihdr[0] = static_cast<u8>(width >> 24);
        ihdr[1] = static_cast<u8>(width >> 16);
        ihdr[2] = static_cast<u8>(width >> 8);
        ihdr[3] = static_cast<u8>(width);
        ihdr[4] = static_cast<u8>(height >> 24);
        ihdr[5] = static_cast<u8>(height >> 16);
        ihdr[6] = static_cast<u8>(height >> 8);
        ihdr[7] = static_cast<u8>(height);
        ihdr[8] = 8;  // bit depth
        ihdr[9] = 2;  // colour type: RGB
        ihdr[10] = 0; // compression: deflate
        ihdr[11] = 0; // filter method: adaptive
        ihdr[12] = 0; // interlace: none
        ok = writeChunk(file, "IHDR", ihdr.data(), ihdr.size());
    }

    if (ok) {
        // IDAT is one chunk holding the whole zlib stream; build it in memory so
        // its size and CRC can be written before the payload.
        std::vector<u8> compressed;
        compressed.reserve(raw.size() + (raw.size() / 65535 + 1) * 5 + 6);
        compressed.push_back(0x78);
        compressed.push_back(0x01);
        std::size_t offset = 0;
        do {
            const std::size_t blockSize = std::min<std::size_t>(raw.size() - offset, 65535);
            const bool last = (offset + blockSize) >= raw.size();
            compressed.push_back(static_cast<u8>(last ? 0x01 : 0x00));
            compressed.push_back(static_cast<u8>(blockSize & 0xFFu));
            compressed.push_back(static_cast<u8>((blockSize >> 8) & 0xFFu));
            compressed.push_back(static_cast<u8>(~blockSize & 0xFFu));
            compressed.push_back(static_cast<u8>((~blockSize >> 8) & 0xFFu));
            compressed.insert(compressed.end(), raw.begin() + static_cast<std::ptrdiff_t>(offset),
                              raw.begin() + static_cast<std::ptrdiff_t>(offset + blockSize));
            offset += blockSize;
        } while (offset < raw.size());
        const u32 checksum = adler32(raw.data(), raw.size());
        compressed.push_back(static_cast<u8>((checksum >> 24) & 0xFFu));
        compressed.push_back(static_cast<u8>((checksum >> 16) & 0xFFu));
        compressed.push_back(static_cast<u8>((checksum >> 8) & 0xFFu));
        compressed.push_back(static_cast<u8>(checksum & 0xFFu));

        ok = writeChunk(file, "IDAT", compressed.data(), compressed.size());
    }

    if (ok) {
        ok = writeChunk(file, "IEND", nullptr, 0);
    }

    if (std::fclose(file) != 0) {
        ok = false;
    }
    if (!ok) {
        LOG_ERROR("Failed while writing PNG '%s'", path);
        return std::unexpected(ErrorCode::CaptureFailed);
    }

    LOG_INFO("Wrote %ux%u PNG: %s", width, height, path);
    return {};
}
