#pragma once
// ara-engine: foundational type aliases and standard library includes

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// ── Fixed-width type aliases ───────────────────────────────────────────
using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i8 = std::int8_t;
using i16 = std::int16_t;
using i32 = std::int32_t;
using i64 = std::int64_t;
using f32 = float;
using f64 = double;

// ── Sentinel for invalid brick pool index ──────────────────────────────
inline constexpr u32 kInvalidBrick = ~0u;
using BrickIndex = u32;

// ── Process run mode ───────────────────────────────────────────────────
// Explicit, never inferred from the "headless" flag: the MCP server is also
// windowless but has no frame budget and a very different loop.
enum class RunMode {
    Windowed,
    Headless,
    Mcp,
};

// ── Assert macro ───────────────────────────────────────────────────────
#ifdef ARA_DEBUG
#define ARA_ASSERT(cond, msg)                                                                      \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "ASSERT [%s:%d] %s: %s\n", __FILE__, __LINE__, #cond, msg);       \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)
#else
#define ARA_ASSERT(cond, msg) ((void)0)
#endif

// ── Vulkan result check macro ──────────────────────────────────────────
#define VK_CHECK(expr)                                                                             \
    do {                                                                                           \
        VkResult _vk_result = (expr);                                                              \
        if (_vk_result != VK_SUCCESS) {                                                            \
            std::fprintf(stderr, "VULKAN ERROR %d [%s:%d] %s\n", static_cast<int>(_vk_result),     \
                         __FILE__, __LINE__, #expr);                                               \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)
