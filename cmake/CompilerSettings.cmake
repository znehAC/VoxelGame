# ── Compiler Settings for ara-engine ───────────────────────────────────
# Target: RTX 4070 Ti, Vulkan 1.3+, C++23

# Optimisation baseline
add_compile_options(-march=native -mtune=native)

# Warnings
add_compile_options(-Wall -Wextra -Wpedantic)
add_compile_options(-Wshadow -Wnon-virtual-dtor -Wold-style-cast)
add_compile_options(-Wcast-align -Woverloaded-virtual -Wconversion -Wsign-conversion)
add_compile_options(-Wno-missing-field-initializers)
# Project code builds warning-free; anything third-party is included as SYSTEM.
add_compile_options(-Werror)

# No RTTI (we don't use it); keep exceptions off for now
add_compile_options(-fno-rtti -fno-exceptions)

# Build-type specifics
if(CMAKE_BUILD_TYPE MATCHES Debug)
    add_compile_options(-g3 -O0 -DARA_DEBUG)
    add_link_options(-g3)
else()
    add_compile_options(-O3 -DNDEBUG)
    add_link_options(-O3 -flto=auto -Wl,--gc-sections)
endif()

# LTO for release
if(NOT CMAKE_BUILD_TYPE MATCHES Debug)
    add_compile_options(-flto=auto)
endif()
