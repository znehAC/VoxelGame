# voxel-engine (ara-engine)

A from-scratch voxel engine in **C++23 + Vulkan 1.3 + Slang**.

Card #43: a deterministic terrain is generated on the CPU into the sparse brick
map, uploaded to four storage buffers and drawn by a compute shader that
ray-marches the brick top grid at brick resolution. First real world on screen,
with a camera and a versioned golden capture. Per-voxel raycasting, LOD, physics
and gameplay come next (#44).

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

`--seed N` and `--world-radius N` (radius in bricks of 8 voxels = 0.4 m) choose
the world; the defaults, 1 and 64, are the golden camera/world pair.
`--help` lists every flag. Exit codes: `0` success (including a run stopped by
`SIGTERM`/`SIGINT`), `1` runtime failure, `2` bad usage.

### Control surface (MCP)

`./build/debug/src/ara --mcp --width 320 --height 240` is a headless server
speaking JSON-RPC 2.0 on stdio, one message per line. Tools: `state.get` (frame,
time, extent, camera, world stats), `camera.set`, `run.frames`, `capture`,
`quit`. It is single-instance (exclusive lock under `$XDG_RUNTIME_DIR`, falling
back to `/tmp`) and keeps stdout for protocol frames only — the log goes to
stderr or `--log-file`. A JSON-RPC line is capped at 1 MiB: an oversized one gets
a single `-32700` and is dropped up to its newline while the server keeps
serving; a closed stdout is reported as an EPIPE failure (exit 1), never as
SIGPIPE (141). Message shapes and the full tool list are in
[AGENTS.md](AGENTS.md).

### Tests

`ctest --preset debug` (or `release`) runs 19 named cases against `ara-world` —
no GPU, no window. `tests/golden/` holds the versioned reference capture and its
SHA-256, with the command that regenerates it.

## Where things are

`src/app` frame loop and rendering glue, `src/world` the CPU brick map and terrain
generator, `src/gpu` Vulkan plumbing, `src/slang` shader tooling, `tests` the
ctest cases plus the golden, `cmake/` build modules, `assets/shaders` Slang
sources. See [AGENTS.md](AGENTS.md) for the full map, dependency sources, the
real state of the code and git rules.
