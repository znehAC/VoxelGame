cmake_minimum_required(VERSION 3.28)
project(ara-engine VERSION 0.1.0 LANGUAGES CXX)

# ── C++23 ──────────────────────────────────────────────────────────────
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ── Slang installation prefix ──────────────────────────────────────────
set(SLANG_ROOT "/opt/shader-slang-bin" CACHE PATH "Slang shader compiler installation root")

# ── Include cmake modules ──────────────────────────────────────────────
list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")
include(CompilerSettings)
include(FetchDependencies)
include(ShaderBuild)

# ── Subdirectories ─────────────────────────────────────────────────────
add_subdirectory(src)

# ── Tests (CPU-only; CI wiring comes later) ────────────────────────────
enable_testing()
add_subdirectory(tests)
