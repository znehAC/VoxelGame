# ── ara-engine sources ─────────────────────────────────────────────────

# ── Core library (types, logging, errors) ──────────────────────────────
add_library(ara-core STATIC
    core/Log.cpp
    core/Error.cpp
    core/Signals.cpp
    core/Png.cpp
)
target_include_directories(ara-core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/core"
)
target_link_libraries(ara-core PUBLIC
    glm::glm
)
target_link_libraries(ara-core PRIVATE
    ara-flags
)

# ── World library (brick map, voxel format — CPU only) ─────────────────
add_library(ara-world STATIC
    world/BrickMap.cpp
    world/Edits.cpp
    world/Journal.cpp
    world/Raycast.cpp
    world/Terrain.cpp
)
target_include_directories(ara-world PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/world"
)
target_link_libraries(ara-world PUBLIC
    ara-core
)
target_link_libraries(ara-world PRIVATE
    ara-flags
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
target_link_libraries(ara-platform PRIVATE
    ara-flags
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
    gpu/ImageReadback.cpp
)
target_include_directories(ara-gpu PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/gpu"
)
# VMA is third-party: include its headers as SYSTEM so they never emit warnings
# (vk_mem_alloc.h alone is ~180 warnings under the project's warning set).
target_include_directories(ara-gpu SYSTEM PRIVATE
    $<TARGET_PROPERTY:GPUOpen::VulkanMemoryAllocator,INTERFACE_INCLUDE_DIRECTORIES>
)
target_link_libraries(ara-gpu PUBLIC
    ara-core
    ara-platform
    Vulkan::Vulkan
    GPUOpen::VulkanMemoryAllocator   # header-only VMA
)
target_link_libraries(ara-gpu PRIVATE
    ara-flags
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
# Shader include root, so the compiler finds .slang files regardless of CWD.
target_compile_definitions(ara-slang PRIVATE
    ARA_ASSET_SHADER_DIR="${CMAKE_SOURCE_DIR}/assets/shaders"
)
target_link_libraries(ara-slang PUBLIC
    ara-core
    ara-gpu
    Slang::Compiler
    Slang::GLSLang
)
target_link_libraries(ara-slang PRIVATE
    ara-flags
)

# ── App library (application loop, rendering glue) ─────────────────────
add_library(ara-app STATIC
    app/Application.cpp
    app/Cli.cpp
    app/Json.cpp
    app/Mcp.cpp
)
target_include_directories(ara-app PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/app"
)
# Directory the build writes compiled SPIR-V into (see cmake/ShaderBuild.cmake),
# so the app finds its shaders regardless of the working directory.
target_compile_definitions(ara-app PRIVATE
    ARA_SHADER_DIR="${CMAKE_BINARY_DIR}/shaders"
)
target_link_libraries(ara-app PUBLIC
    ara-core
    ara-platform
    ara-gpu
    ara-slang
    ara-world
)
target_link_libraries(ara-app PRIVATE
    ara-flags
)

# ── Pre-compile Slang shaders to SPIR-V ───────────────────────────────
add_slang_shader(clear_image "assets/shaders/clear_image.slang" "main")
add_slang_shader(visibility "assets/shaders/visibility.slang" "main")
add_slang_shader(shade "assets/shaders/shade.slang" "main")

# ── Executable ─────────────────────────────────────────────────────────
add_executable(ara
    main.cpp
)
target_link_libraries(ara PRIVATE
    ara-app
    ara-flags
)
# Ensure SPIR-V is built before the executable runs
add_dependencies(ara clear_image_spv_target visibility_spv_target shade_spv_target)
add_custom_target(clear_image_spv_target DEPENDS ${clear_image_SPV})
add_custom_target(visibility_spv_target DEPENDS ${visibility_SPV})
add_custom_target(shade_spv_target DEPENDS ${shade_SPV})
