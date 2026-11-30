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

## Run

Windowed (needs a Vulkan-capable GPU and a display):

```sh
./build/debug/src/ara                        # until the window closes or SIGTERM
./build/debug/src/ara --width 1280 --height 720 --capture /tmp/frame.png
```

Headless — no window, no display, no GLFW — with a PNG of the last frame:

```sh
./build/debug/src/ara --headless --frames 120 --capture /tmp/frame.png
```

`--help` lists every flag. Exit codes: `0` success (including a run stopped by
`SIGTERM`/`SIGINT`), `1` runtime failure, `2` bad usage.

### Control surface (MCP)

`./build/debug/src/ara --mcp --width 320 --height 240` is a headless server
speaking JSON-RPC 2.0 on stdio, one message per line. Tools: `state.get`,
`run.frames`, `capture`, `quit`. It is single-instance (exclusive lock under
`$XDG_RUNTIME_DIR`, falling back to `/tmp`) and keeps stdout for protocol frames
only — the log goes to stderr or `--log-file`. Message shapes and the full tool
list are in [AGENTS.md](AGENTS.md).

## Where things are

`src/app` frame loop and rendering glue, `src/gpu` Vulkan plumbing,
`src/slang` shader tooling, `cmake/` build modules, `assets/shaders` Slang
sources. See [AGENTS.md](AGENTS.md) for the full map, dependency sources, the
real state of the code and git rules.
