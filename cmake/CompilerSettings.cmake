# ── Compiler Settings for ara-engine ───────────────────────────────────
# Target: RTX 4070 Ti, Vulkan 1.3+, C++23

# ── Policy flags: project targets only ─────────────────────────────────
# An INTERFACE target, not add_compile_options(): directory-scope options leak
# into third-party sources built in-tree (glm with its library on, Jolt,
# miniaudio, ImGui...), where -Werror / -fno-exceptions / -fno-rtti are wrong
# and break the dependency instead of our code. Every project target links
# `ara-flags` PRIVATE (see src/CMakeLists.txt).
add_library(ara-flags INTERFACE)

target_compile_options(ara-flags INTERFACE
    # Warnings
    -Wall -Wextra -Wpedantic
    -Wshadow -Wnon-virtual-dtor -Wold-style-cast
    -Wcast-align -Woverloaded-virtual -Wconversion -Wsign-conversion
    -Wno-missing-field-initializers
    # Project code builds warning-free.
    -Werror
    # No RTTI (we don't use it); keep exceptions off.
    -fno-rtti -fno-exceptions
)

# ── Baseline: machine and build type, project-wide ─────────────────────
add_compile_options(-march=native -mtune=native)

if(CMAKE_BUILD_TYPE MATCHES Debug)
    add_compile_options(-g3 -O0 -DARA_DEBUG)
    add_link_options(-g3)
else()
    add_compile_options(-O3 -DNDEBUG -flto=auto)
    add_link_options(-O3 -flto=auto -Wl,--gc-sections)
endif()
