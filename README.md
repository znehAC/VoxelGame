# voxel-engine (ara-engine)

A from-scratch voxel engine in **C++23 + Vulkan 1.3 + Slang**.

Card #44: a deterministic terrain is generated on the CPU into the sparse brick
map and uploaded to four storage buffers. Two compute passes draw it: a
per-pixel DDA over bricks then voxels (`visibility.slang`) fills a G-buffer
(linear depth, euclidean distance, normal + face axis, material), and
`shade.slang` shades it with a directional light, Lambert + GGX and a procedural
sky. The same DDA exists on the CPU (`ara::raycastWorld`), so an agent can pick a
pixel and ask both for the answer and compare them. A camera, two versioned
golden captures, and an MCP surface that drives the camera, raycasts and samples
the G-buffer. LOD, streaming, physics and gameplay come next.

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
the world; the defaults, 1 and 64, are the golden camera/world pair. The radius is
half-open — `[0, R)` bricks on each horizontal axis, `R` up to 64 — so `64` covers
exactly the 128-brick ring of the top grid with no wrap alias; larger values are
clamped with a warning and `state.get` always reports the effective radius. A radius
that needs more pages than the resident budget holds fails the boot instead of
truncating the world: reduce `--world-radius`.
`--help` lists every flag. Exit codes: `0` success (including a run stopped by
`SIGTERM`/`SIGINT`), `1` runtime failure, `2` bad usage.

### Control surface (MCP)

`./build/debug/src/ara --mcp --width 320 --height 240` is a headless server
speaking JSON-RPC 2.0 on stdio, one message per line. Tools: `state.get` (frame,
time, extent, camera, world stats and brick bounds), `camera.set` (position in
metres, yaw/pitch in degrees, RH `+Y`: yaw 0 looks down `-Z`, `+90` down `-X`),
`raycast` (the CPU oracle: first solid voxel, distance, face, material; `face`
is only meaningful when `t > 0` — an origin inside solid returns `t = 0` with an
arbitrary face),
`gbuffer.sample` (one texel of the last frame's G-buffer: hit, distance, depth,
material, face, normal), `run.frames`, `capture`, `quit`. It is single-instance (exclusive lock under `$XDG_RUNTIME_DIR`, falling
back to `/tmp`) and keeps stdout for protocol frames only — the log goes to
stderr or `--log-file`. A JSON-RPC line is capped at 1 MiB: an oversized one gets
a single `-32700` and is dropped up to its newline while the server keeps
serving; a closed stdout is reported as an EPIPE failure (exit 1), never as
SIGPIPE (141). Message shapes and the full tool list are in
[AGENTS.md](AGENTS.md).

### Tests

`ctest --preset debug` (or `release`) runs 40 named cases: 39 world cases against
`ara-world` (no GPU, no window) plus `ara-app.headless-silent`, which boots the
real binary once and fails on any `VK[...]` line (warnings included) or `VUID`.
`tests/golden/` holds
two versioned reference captures (default camera and `yaw 90`) with their SHA-256
and the commands that regenerate them.

## Where things are

`src/app` frame loop and rendering glue, `src/world` the CPU brick map and terrain
generator, `src/gpu` Vulkan plumbing, `src/slang` shader tooling, `tests` the
ctest cases plus the golden, `cmake/` build modules, `assets/shaders` Slang
sources. See [AGENTS.md](AGENTS.md) for the full map, dependency sources, the
real state of the code and git rules.
