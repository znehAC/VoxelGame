#pragma once
// ara-engine: error codes

#include "Base.h"

enum class ErrorCode : u32 {
    Success = 0,

    // Vulkan
    VulkanInitFailed,
    DeviceLost,
    SurfaceCreationFailed,
    SwapchainCreationFailed,
    OutOfGPUMemory,

    // Slang
    SlangCompileFailed,
    ShaderNotFound,

    // General
    InvalidArgument,
    WindowCreationFailed,
};

template <typename T> using Result = std::expected<T, ErrorCode>;

// Human-readable description
const char *errorString(ErrorCode code);
