// ara-engine: error code string descriptions

#include "core/Error.h"

const char *errorString(ErrorCode code) {
    switch (code) {
    case ErrorCode::Success:
        return "Success";
    case ErrorCode::VulkanInitFailed:
        return "Vulkan initialization failed";
    case ErrorCode::DeviceLost:
        return "Vulkan device lost";
    case ErrorCode::SurfaceCreationFailed:
        return "Window surface creation failed";
    case ErrorCode::SwapchainCreationFailed:
        return "Swapchain creation failed";
    case ErrorCode::OutOfGPUMemory:
        return "Out of GPU memory";
    case ErrorCode::SlangCompileFailed:
        return "Slang shader compilation failed";
    case ErrorCode::ShaderNotFound:
        return "Shader file not found";
    case ErrorCode::InvalidArgument:
        return "Invalid argument";
    case ErrorCode::WindowCreationFailed:
        return "Window creation failed";
    case ErrorCode::OutOfRange:
        return "Coordinate out of range";
    case ErrorCode::OutOfMemory:
        return "Out of page pool memory";
    case ErrorCode::WorldDoesNotFit:
        return "World does not fit the page pool";
    case ErrorCode::InvariantViolation:
        return "Internal invariant violation";
    case ErrorCode::ReadbackFailed:
        return "GPU readback failed";
    case ErrorCode::CaptureFailed:
        return "Frame capture failed";
    case ErrorCode::QuitRequested:
        return "Quit requested";
    }
    return "Unknown error";
}
