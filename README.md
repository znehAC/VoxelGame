# voxel-engine (ara-engine)

A from-scratch voxel engine in **C++23 + Vulkan 1.3 + Slang**.

Phase 1: a window, a swapchain, and a compute shader painting an animated
colour into a storage image that is blitted to the screen. No world, no camera,
no gameplay yet.

## Build

Needs CMake ≥ 3.28, Ninja, a C++23 compiler, Vulkan + GLFW 3.4 from the
distribution, and a prebuilt Slang at `/opt/shader-slang-bin` (or set
`SLANG_ROOT`). glm and VulkanMemoryAllocator are fetched on the first configure,
so that first run needs network.

```sh
cmake --preset debug && cmake --build --preset debug
./build/debug/src/ara
```

Release (LTO): `cmake --preset release && cmake --build --preset release`.

Needs a Vulkan-capable GPU and a display on the first step; there is no headless
mode yet.

## Where things are

`src/app` frame loop and rendering glue, `src/gpu` Vulkan plumbing,
`src/slang` shader tooling, `cmake/` build modules, `assets/shaders` Slang
sources. See [AGENTS.md](AGENTS.md) for the full map, dependency sources, the
real state of the code and git rules.
