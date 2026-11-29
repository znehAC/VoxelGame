# ── Third-party dependencies ───────────────────────────────────────────
include(FetchContent)

# ── Vulkan ─────────────────────────────────────────────────────────────
find_package(Vulkan REQUIRED)

# ── GLFW (system package) ──────────────────────────────────────────────
find_package(glfw3 REQUIRED)

# ── glm (system header-only) ───────────────────────────────────────────
find_package(glm REQUIRED)

# ── VulkanMemoryAllocator (header-only, FetchContent) ──────────────────
FetchContent_Declare(
    vulkan-memory-allocator
    GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator.git
    GIT_TAG        v3.2.1
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(vulkan-memory-allocator)
# VMA is header-only; we add its include dir in src/CMakeLists.txt.
# VMA_IMPLEMENTATION is defined in the single .cpp file that includes vk_mem_alloc.h.

# ── Slang shader compiler (pre-built at /opt/shader-slang-bin) ─────────
# Header
find_path(SLANG_INCLUDE_DIR
    NAMES shader-slang/slang.h
    PATHS "${SLANG_ROOT}/include"
    NO_DEFAULT_PATH
)
# Library (the compiler core)
find_library(SLANG_COMPILER_LIB
    NAMES slang-compiler
    PATHS "${SLANG_ROOT}/lib"
    NO_DEFAULT_PATH
)
# GLSLang backend for SPIR-V emission
find_library(SLANG_GLSLANG_LIB
    NAMES slang-glslang-2026.14
    PATHS "${SLANG_ROOT}/lib"
    NO_DEFAULT_PATH
)
if(NOT SLANG_INCLUDE_DIR OR NOT SLANG_COMPILER_LIB OR NOT SLANG_GLSLANG_LIB)
    message(FATAL_ERROR
        "Slang not found at ${SLANG_ROOT}.\n"
        "  SLANG_INCLUDE_DIR=${SLANG_INCLUDE_DIR}\n"
        "  SLANG_COMPILER_LIB=${SLANG_COMPILER_LIB}\n"
        "  SLANG_GLSLANG_LIB=${SLANG_GLSLANG_LIB}\n"
        "Install shader-slang-bin or set SLANG_ROOT to the install prefix."
    )
endif()
message(STATUS "Slang include: ${SLANG_INCLUDE_DIR}")
message(STATUS "Slang compiler lib: ${SLANG_COMPILER_LIB}")
message(STATUS "Slang glslang lib: ${SLANG_GLSLANG_LIB}")

# Create an imported target for convenience
add_library(Slang::Compiler SHARED IMPORTED)
set_target_properties(Slang::Compiler PROPERTIES
    IMPORTED_LOCATION "${SLANG_COMPILER_LIB}"
    INTERFACE_INCLUDE_DIRECTORIES "${SLANG_INCLUDE_DIR}"
)

add_library(Slang::GLSLang SHARED IMPORTED)
set_target_properties(Slang::GLSLang PROPERTIES
    IMPORTED_LOCATION "${SLANG_GLSLANG_LIB}"
    INTERFACE_INCLUDE_DIRECTORIES "${SLANG_INCLUDE_DIR}"
    INTERFACE_LINK_LIBRARIES "Slang::Compiler"
)
