# ── Third-party dependencies ───────────────────────────────────────────
include(FetchContent)

# ── Vulkan ─────────────────────────────────────────────────────────────
find_package(Vulkan REQUIRED)

# ── GLFW (system package) ──────────────────────────────────────────────
find_package(glfw3 REQUIRED)

# ── glm (system package if installed, else header-only FetchContent) ───
# Prefer whatever the distribution ships; fall back to fetching 1.0.1 so a
# clean machine configures without installing anything system-wide.
find_package(glm QUIET)
if(NOT glm_FOUND)
    message(STATUS "glm not found on the system — fetching 1.0.1 (network needed on first configure)")
    FetchContent_Declare(
        glm
        GIT_REPOSITORY https://github.com/g-truc/glm.git
        GIT_TAG        1.0.1
        GIT_SHALLOW    TRUE
    )
    # Header-only by default: the headers are all ara-engine needs, and it keeps
    # the build small. Cache entry (not a plain variable) so -DGLM_BUILD_LIBRARY=ON
    # still works: glm pins policy 3.6, where option() ignores normal variables.
    set(GLM_BUILD_LIBRARY OFF CACHE BOOL "glm: header-only for ara-engine")
    # Note: glm 1.0.1 still declares cmake_minimum_required(VERSION 3.5), so
    # CMake 4 prints a deprecation notice for _deps/glm-src during configure.
    # It is upstream's, harmless, and goes away when glm updates.
    FetchContent_MakeAvailable(glm)

    # glm is third-party: list its headers as SYSTEM at directory scope so CMake
    # emits -isystem for them (instead of the plain -I the link brings along)
    # and its warnings never land in our translation units next to -Werror.
    include_directories(SYSTEM "${glm_SOURCE_DIR}")
endif()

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
# GLSLang backend for SPIR-V emission.
# The package ships it versioned (libslang-glslang-<version>.so), so the soname
# changes on every Slang update: keep SLANG_GLSLANG_LIB as an explicit override,
# otherwise take the highest version found in ${SLANG_ROOT}/lib.
if(NOT SLANG_GLSLANG_LIB)
    file(GLOB _slang_glslang_candidates "${SLANG_ROOT}/lib/libslang-glslang-*.so")
    if(_slang_glslang_candidates)
        list(SORT _slang_glslang_candidates COMPARE NATURAL ORDER DESCENDING)
        list(GET _slang_glslang_candidates 0 SLANG_GLSLANG_LIB)
    endif()
endif()
if(NOT SLANG_INCLUDE_DIR OR NOT SLANG_COMPILER_LIB)
    set(_slang_error "Slang not found at ${SLANG_ROOT}")
elseif(NOT SLANG_GLSLANG_LIB)
    set(_slang_error "GLSLang backend not found in ${SLANG_ROOT}/lib")
else()
    set(_slang_error "")
endif()
if(_slang_error)
    file(GLOB _slang_lib_entries RELATIVE "${SLANG_ROOT}/lib" "${SLANG_ROOT}/lib/*")
    message(FATAL_ERROR
        "${_slang_error}.\n"
        "  SLANG_INCLUDE_DIR=${SLANG_INCLUDE_DIR}\n"
        "  SLANG_COMPILER_LIB=${SLANG_COMPILER_LIB}\n"
        "  SLANG_GLSLANG_LIB=${SLANG_GLSLANG_LIB}\n"
        "Contents of ${SLANG_ROOT}/lib:\n"
        "  ${_slang_lib_entries}\n"
        "Install shader-slang-bin or set SLANG_ROOT to the install prefix.\n"
        "Set SLANG_GLSLANG_LIB to point at the GLSLang backend if it has an unexpected name."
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
