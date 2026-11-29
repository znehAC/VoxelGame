# ── ara-engine sources ─────────────────────────────────────────────────

# ── Core library (types, logging, errors) ──────────────────────────────
add_library(ara-core STATIC
    core/Log.cpp
    core/Error.cpp
)
target_include_directories(ara-core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/core"
)
target_link_libraries(ara-core PUBLIC
    glm::glm
)

# ── Platform library (window, input, timer) ────────────────────────────
add_library(ara-platform STATIC
    platform/Window.cpp
    platform/InputManager.cpp
    platform/Timer.cpp
)
target_include_directories(ara-platform PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/platform"
)
target_link_libraries(ara-platform PUBLIC
    ara-core
    glfw
)

# ── GPU library (Vulkan context, swapchain, buffers, descriptors) ──────
add_library(ara-gpu STATIC
    gpu/VulkanContext.cpp
    gpu/DeviceFeatures.cpp
    gpu/Swapchain.cpp
    gpu/DescriptorManager.cpp
    gpu/CommandContext.cpp
    gpu/Buffer.cpp
    gpu/Texture.cpp
)
target_include_directories(ara-gpu PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/gpu"
)
target_link_libraries(ara-gpu PUBLIC
    ara-core
    ara-platform
    Vulkan::Vulkan
    GPUOpen::VulkanMemoryAllocator   # header-only VMA
)

# ── Slang library (shader compilation) ─────────────────────────────────
add_library(ara-slang STATIC
    slang/SlangCompiler.cpp
    slang/ShaderRegistry.cpp
)
target_include_directories(ara-slang PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/slang"
)
target_link_libraries(ara-slang PUBLIC
    ara-core
    ara-gpu
    Slang::Compiler
    Slang::GLSLang
)

# ── App library (application loop, rendering glue) ─────────────────────
add_library(ara-app STATIC
    app/Application.cpp
)
target_include_directories(ara-app PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/app"
)
target_link_libraries(ara-app PUBLIC
    ara-core
    ara-platform
    ara-gpu
    ara-slang
)

# ── Pre-compile Slang shaders to SPIR-V ───────────────────────────────
add_slang_shader(clear_image "assets/shaders/clear_image.slang" "main")

# ── Executable ─────────────────────────────────────────────────────────
add_executable(ara
    main.cpp
)
target_link_libraries(ara PRIVATE
    ara-app
)
# Ensure SPIR-V is built before the executable runs
add_dependencies(ara clear_image_spv_target)
add_custom_target(clear_image_spv_target DEPENDS ${clear_image_SPV})
