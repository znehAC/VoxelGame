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

    // Capture
    ReadbackFailed,
    CaptureFailed,

    // General
    InvalidArgument,
    WindowCreationFailed,
    // A world coordinate outside [-(1<<40), 1<<40) reached the edit layer, or a
    // journal block failed its sequence/format check.
    OutOfRange,
    // The page pool could not satisfy an allocation.
    OutOfMemory,
    // A generation needed more 32^3 pages than the pool holds and would have
    // evicted already-revealed terrain: the boot fails instead of losing world
    // content silently (spec D11).
    WorldDoesNotFit,
    // Phase 3 of world::Edits could not resolve a brick its plan had proven
    // reservable: an internal invariant was violated (a bug). Returned at
    // runtime rather than assert()ing so release never writes out of the pool;
    // the store and, for Origin::Edit, the journal may be partially committed
    // when it fires.
    InvariantViolation,
    // A SIGTERM/SIGINT landed while a blocking wait was in progress: the caller
    // must leave the loop and shut down normally (this is not a failure).
    QuitRequested,
};

template <typename T> using Result = std::expected<T, ErrorCode>;

// Human-readable description
const char *errorString(ErrorCode code);
