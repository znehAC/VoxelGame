# AGENTS.md — working on ara-engine

Practical notes for humans and coding agents. Keep it short and true.

## What this is

`ara-engine` is a from-scratch Vulkan voxel-engine experiment (project name
`voxel-engine` in the repo folder). C++23, Vulkan 1.3, Slang shaders.
Current state is **card #44**: a deterministic terrain is generated on the CPU
into the sparse brick map (`ara-world`) and uploaded to four storage buffers. A
compute `visibility` pass ray-casts one ray per pixel through bricks and voxels
into a G-buffer, a second `shade` pass lights it into a storage image that is
blitted to the swapchain. Camera (driven over MCP), `--seed`/`--world-radius`, a
CPU `raycastWorld` oracle, `gbuffer.sample` and two versioned golden captures
exist; the world is grown and hashed per 32^3-voxel page and `world::Edits`
is the mutation point (journaled in memory only, no file sink yet).
LOD/streaming, physics and gameplay do not.

## Requirements

| Thing | Where it comes from |
|---|---|
| CMake ≥ 3.28, Ninja, a C++23 compiler (GCC 16 here) | system |
| Vulkan loader + dev headers | system (`find_package(Vulkan)`) |
| GLFW 3.4+ | system, CMake package (`/usr/lib/cmake/glfw3`) |
| Slang compiler + runtime | prebuilt at `/opt/shader-slang-bin` (headers, libs and `slangc`; override with `-DSLANG_ROOT=`) |
| glm 1.0.1 | system package if installed, else fetched by CMake |
| VulkanMemoryAllocator 3.2.1 | fetched by CMake, pinned tag |

Only glm and VMA are fetched (into the shared `build/_deps/`), so the **first
configure needs network**. Nothing has to be installed system-wide.

## Build and run

```sh
cmake --preset debug        # configure -> build/debug
cmake --build --preset debug
./build/debug/src/ara       # runs from any working directory
```

```sh
cmake --preset release      # -O3 + LTO -> build/release
cmake --build --preset release
./build/release/src/ara
```

A frame without a window, written to a PNG (no display needed at all):

```sh
./build/debug/src/ara --headless --frames 120 --width 640 --height 480 \
                       --capture /tmp/frame.png
```

- `build/<preset>/compile_commands.json` is generated (clangd, editors, agents).
- The project builds with `-Werror` plus a wide warning set. Those flags (and
  `-fno-rtti`/`-fno-exceptions`) live on the `ara-flags` INTERFACE target in
  `cmake/CompilerSettings.cmake` and are linked PRIVATE on each project target,
  so third-party sources built in-tree never inherit them. Third-party headers
  are included as `SYSTEM`; do not "fix" warnings that come from `_deps/`.
- Release uses `-flto=auto`, so linking is slower than compiling.
- `build/` is git-ignored. Never commit it.

## Run modes and the CLI

`ara` parses its own flags in `src/app/Cli.cpp` (hand written, no dependency).
`--help` lists them and exits 0:

| Flag | Meaning |
|---|---|
| `--headless` | no window, no surface, no swapchain; needs `--frames` |
| `--mcp` | serve the MCP control surface on stdio (headless, single instance; no `--frames`/`--capture`) |
| `--frames N` | run N frames and exit (1..10000000). Windows default: until close/quit signal |
| `--width W --height H` | frame size. Windowed default 1920x1080, headless default 640x480 |
| `--capture PATH.png` | write one frame as a PNG |
| `--capture-frame N` | which frame to capture, 0-based (default: the last one of the run) |
| `--seed N` | terrain seed, u32 (default 1). Same seed, same world |
| `--world-radius N` | world radius in bricks of 8 voxels = 0.4 m, half-open `[0,64]` (default 64); larger values are clamped with a warning |
| `--no-validation` | do not enable the validation layer |
| `--log-file PATH` | mirror the log to a file; overrides `ARA_LOG_FILE` |

Exit codes: `0` success (also a run stopped by `SIGTERM`/`SIGINT`, and `--help`),
`1` init/runtime failure (Vulkan, device, pipeline, readback, PNG), `2` usage
error (unknown flag, missing value, `--width 0`, `--headless` without `--frames`).

- A headless run advances a **fixed 1/60 s timestep**. The render does not depend
  on time (fixed light and sky, `.w` of `cameraPos` is not read), so the captured
  PNG is reproducible for the default camera/world. It does
  not touch GLFW at all: no `glfwInit`, no instance extensions from GLFW, no
  `VK_KHR_swapchain` in the device extensions.
- A windowed run uses real deltas and FIFO present. `--capture` without
  `--frames` captures the frame the loop stopped on, including after a quit
  signal; so does a headless run interrupted before its final frame.
- The capture rule is fixed: clamp the `R16G16B16A16_SFLOAT` output in linear
  space, apply the exact sRGB transfer function (not gamma 2.2), then
  `round(x * 255)`. No alpha, no dithering, no `gAMA`/`iCCP` chunks, rows written
  top-down as read back. Size always comes from the **output image**, never from
  the swapchain. The writer is `src/core/Png.cpp` (stored deflate blocks, no
  zlib/libpng dependency).

## MCP control surface (`--mcp`)

`./build/debug/src/ara --mcp [--width W --height H] [--no-validation] [--log-file PATH]`
is a long-lived headless server speaking JSON-RPC 2.0 over stdio, one message
per line. It refuses `--frames`, `--capture` and `--capture-frame` (usage error,
exit 2): frames and captures are commands, not a run budget.

- **stdout is the protocol.** Only JSON-RPC frames are written there; the log
  stays on stderr or `--log-file`, and `--help` never mixes with the protocol.
- **One thread.** The loop polls stdin with a 200 ms timeout and steps frames in
  the same thread, so nothing in `Application`/`VulkanContext` is shared and
  `SIGTERM` lands in well under a second.
- **Single instance.** The MCP process holds an exclusive `flock` on
  `$XDG_RUNTIME_DIR/ara.lock` (unset *or* empty falls back to
  `/tmp/ara-<uid>.lock`, mode 0600). A second `--mcp` exits 1 naming the lock
  file. The CLI modes take no lock, so parallel QA runs still work.
- `quit`, `SIGTERM`/`SIGINT` and stdin EOF all shut down cleanly (exit 0); a
  fatal runtime failure (init, device lost, unwritable stdout) exits 1; invalid
  argv still exits 2.

Methods: `initialize` (echoes the client's protocolVersion when it is one of
`2025-06-18`/`2025-03-26`/`2024-11-05`, else the newest), `notifications/initialized`
(no response), `ping`, `tools/list`, `tools/call`. Bad JSON → `-32700`, unknown
method → `-32601`, bad params or unknown tool → `-32602`; the server answers and
keeps running. A tool result is
`{content:[{type:"text",text:"<compact JSON>"}],isError:bool}`.

A JSON-RPC line is capped at 1 MiB: an oversized one gets a single `-32700` and
is dropped up to its newline without buffering, and the server keeps serving.
`SIGPIPE` is ignored; a write to a closed stdout is logged as
`stdout pipe closed (EPIPE)` and exits 1 — never 141.

| Tool | Arguments | Result text |
|---|---|---|
| `state.get` | — | `frame`, `sim_time_s`, `wall_time_s`, `fps` (frames / wall time since init), `mode`, `headless`, `validation`, `extent`, `capture_done`, `camera{pos,yaw,pitch}`, `world{capacity_pages,capacity_bricks,pages_resident,bricks_allocated,seed,radius_bricks,bounds{min,max},world_hash}` (radius and bounds are the effective ones, after the clamp). `pages_resident ≤ capacity_pages` and `bricks_allocated ≤ pages_resident*64`; `world_hash` is `%016llx` over the resident pages' content and does not depend on the pool capacity |
| `camera.set` | `pos` `[x,y,z]` metres, `yaw`, `pitch` degrees | the camera as stored; `pitch` is clamped to ±89. Right-handed about `+Y`: yaw 0 looks down `-Z`, `+90` down `-X`. Values are checked after the `f32` cast, so NaN/inf and shapes like `pos` with 2 entries are `-32602` and leave the camera untouched |
| `raycast` | `origin` `[x,y,z]` metres, `dir` `[dx,dy,dz]` (normalised here, zero/NaN rejected), `max_distance` metres (optional) | `{hit,t,voxel,face,material}` from `ara::raycastWorld` — the CPU oracle for what `visibility.slang` does on the GPU: two-level DDA clipped to the world bounds, `t` euclidean in metres, face `0=+X 1=-X 2=+Y 3=-Y 4=+Z 5=-Z`, `material` the voxel id |
| `gbuffer.sample` | `x`, `y` pixel of the last rendered frame | `{hit,distance,depth,material,face,normal}` read back from one texel of the G-buffer. This is the only readout outside `capture`; coordinates are validated as integers **before** narrowing, so `2^32+5` is rejected, and a pixel outside the extent is `-32602`. With no frame rendered yet the result is an `isError` tool result (`no frame rendered yet`), not `-32602` |
| `run.frames` | `n` (1..1000000), `timeout_ms` (default 10000) | `frame`, `advanced`, `timed_out`; the deadline and the quit flag are checked between frames |
| `capture` | `path` | `path`, `width`, `height`, `bytes`; same readback + PNG rule as `--capture`, size from the output image. With no frame rendered yet the result is an `isError` tool result, not `-32602` |
| `quit` | — | `{ok:true}`, then a clean shutdown |

```sh
printf '%s\n' \
 '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' \
 '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"run.frames","arguments":{"n":90}}}' \
 '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"capture","arguments":{"path":"/tmp/f.png"}}}' \
 '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"quit","arguments":{}}}' \
 | ./build/debug/src/ara --mcp --width 320 --height 240
```

## Shaders

`assets/shaders/*.slang` are compiled to SPIR-V at build time by `slangc`
(`cmake/ShaderBuild.cmake`) into `build/<preset>/shaders/`. The binary gets that
absolute path as `ARA_SHADER_DIR`, so the working directory never matters. The
Slang session's first search path is `ARA_ASSET_SHADER_DIR`
(`assets/shaders/`), also absolute.

To add a shader: call `add_slang_shader(<name> "assets/shaders/<file>.slang" <entry>)`
in `src/CMakeLists.txt` and load `<name>.spv` from `ARA_SHADER_DIR`.

The render is two compute passes over the same 16x16 dispatch:

- `visibility.slang` — one ray per pixel from `invViewProj`, the same two-level
  DDA as `ara::raycastWorld` (brick DDA over the top grid, then voxel
  Amanatides–Woo; `solidCount == 0` skips a brick). The ray is clipped to
  `worldMinBrick`/`worldMaxBrick` from the UBO **before** the top grid wraps, so
  outside the generated region is a miss, never a mirrored hit. Writes four
  storage images: `R32F` linear view depth, `R32F` euclidean distance,
  `A2B10G10R10_UNORM` normal (`n*0.5+0.5`, face axis in `A`), `R16_UINT`
  material; miss writes the sentinel (distance −1) and leaves the others zero.
- `shade.slang` — reads the G-buffer: miss → procedural sky gradient by
  direction; hit → position `cameraPos + dir * distance`, one directional light
  with Lambert + GGX per albedo (1 stone, 2 dirt, 3 grass), Reinhard tone map,
  written **linear** to the `RGBA16F` output (the capture applies sRGB; never
  apply it twice).

`clear_image.slang` (the phase-1 clear) is still built but nothing binds it.

## Layout

```
src/main.cpp            entry point: parse args, install signal handlers, init/run/shutdown
src/app/                Application: init sequence, frame loops (windowed/headless),
                        one offscreen frame step, the two compute passes, the
                        G-buffers and the per-slot UBO ring; Camera (position +
                        yaw/pitch, view/proj, RH +Y); Cli: argument parser;
                        Mcp: JSON-RPC stdio server; Json: strict parser/writer
src/core/               Base.h (types/aliases), Log, Error, Signals (quit flag),
                        Types (glm aliases), Png: 8-bit RGB PNG writer for the capture
src/platform/           Window (GLFW), InputManager (not wired yet), Timer
src/gpu/                VulkanContext (instance/device/swapchain),
                        DescriptorManager, CommandContext, Buffer, Texture,
                        ImageReadback (staging copy for the capture),
                        DeviceFeatures; VMA is used through VulkanContext
src/slang/              SlangCompiler (runtime compilation, unused for now),
                        ShaderRegistry
src/world/              ara-world: Voxel (packed u16, 5 cm), Morton, BrickMap
                        (8^3 bricks, 32^3-voxel pages of 64 contiguous slots,
                        128^3-visible residence ring, deferred reveal),
                        Edits (single mutation point, i64 world coords),
                        Journal (ARA1 WAL format + JournalSink, no filesystem),
                        Terrain (deterministic heightmap generator, bounds,
                        world hash), Raycast (two-level DDA + world bounds).
                        No Vulkan/Slang/GLFW, linkable by tests alone
tests/                  world tests (one ctest case each) + tests/golden/
cmake/                  CompilerSettings, FetchDependencies, ShaderBuild
```

Libraries: `ara-core` → `ara-world` → `ara-app` → executable `ara`, plus
`ara-core` → `ara-platform` → `ara-gpu` → `ara-slang` → `ara-app`. `ara-world`
links only `ara-core`, so the world and its tests never pull in Vulkan, Slang or
GLFW. Link order matters; keep the dependency direction one-way.

## Tests

`ctest --preset debug` (or `release`) runs 50 named cases: 49 `ara-world.<case>`
against the `ara-world-tests` binary (no GPU, no window) plus
`ara-app.headless-silent`, which runs the real `ara --headless --frames 1` and
fails if stderr carries a `VK[` (any level, warnings included) or `VUID` line. Each world case is
registered in `tests/CMakeLists.txt`; running the binary with no argument runs
all of them, with a name runs just that one (unknown name → exit 2, failure →
exit 1).

To add a case: a function in `tests/world_tests.cpp`, an entry in its `kTests`
table, and the same name in `ara_world_cases` in `tests/CMakeLists.txt` —
without the third it runs in the binary but ctest never lists it.

`tests/golden/` holds two reference captures — `terrain_default_320x240.png`
(default camera and world) and `terrain_yaw90_320x240.png` (`camera.set yaw 90
pitch 0`, which pins the yaw handedness) — each with its SHA-256, and the
commands that regenerate them in `tests/golden/README.md`. The passes do their
arithmetic on the GPU, so a hash is exact only for the same GPU/driver/preset;
debug and release already differ on a few silhouette pixels (measured: 71 of
76,800, worst channel delta 119). A CI check must compare with tolerance.

## State of the code — be honest about it

- No physics, no UI, no file formats, no LOD, no gameplay. The world is a
  deterministic terrain in `BrickMap`; the visibility pass ray-marches it per
  voxel (brick DDA + voxel DDA) into a G-buffer, and the shade pass lights it.
  There is no reverse-Z (no graphics pipeline yet), no shadows/AO/GI, no
  jitter/TAA, and the whole world must fit the brick pool. The pool is allocated
  in **pages**: 32^3 voxels = 4^3 bricks = 64 contiguous brick slots, 70,656 B
  each, so 256 MiB buys 3,799 pages = **243,136 bricks** (12 bricks of the
  1,104-byte-per-brick budget stay unaddressable). `state.get` reports
  `capacity_pages`/`capacity_bricks` after any clamp by `maxStorageBufferRange`,
  plus `pages_resident` and `bricks_allocated`. A generation that needs more
  pages than the pool holds fails the boot (`WorldDoesNotFit`; reduce
  `--world-radius`) instead of evicting revealed terrain — only an explicit
  `Origin::Edit` eviction (D8) discards a page without error.
- Writing: `world::Edits` is the single mutation point — a batch of voxels in
  i64 world coordinates (`ara::VoxelEdit`), validated as a whole, with
  `Generation` (not journaled) and `Edit` (write-ahead to a `JournalSink`)
  origins. An apply runs in three phases: (1) plan — a read-only pass that proves
  every brick fits without allocating or evicting anything, the only fallible
  step; (2) write and sync the journal block (`Origin::Edit` only); (3) commit —
  resolve every page/brick of the batch first (allocate/evict), then write the
  voxels, publish. An index derived before an eviction is never used for a
  write, and a coordinate whose page the batch alias-evicted (D8) is not
  written at all: it stays in the journal and returns with the page's
  regeneration. A batch that returns an error changed nothing: no voxel, no page
  eviction and no journal record, and it consumes no sequence number. The
  journal format (`ARA1`, seq + CRC-32) and
  `decode` live in `src/world/Journal`; the file sink belongs to `src/platform/`
  and does not exist yet. `src/world/` owns the mapping from world coordinates
  to the 128^3-page residence ring; nothing outside it sees a page or the wrap,
  and only `Origin::Edit` may discard a page (D8) without failing. Before every
  write the resolved pool index is re-checked at runtime
  (`edit_detail::requireResolvedIndex`); an unresolved index returns
  `InvariantViolation` instead of writing out of the pool — the plan makes that
  path unreachable, so it is a release-safe guard, not a user error.
- `InputManager` exists but is never instantiated; only GLFW close events are used.
  The camera is moved only through `Application::setCamera` (`camera.set` over
  MCP); there is no mouse/keyboard camera yet.
- `SlangCompiler::compileFile` compiles shaders at runtime and is **dead code**
  right now; the build-time `slangc` step is what feeds the app.
- `clear_image.slang` is still compiled but nothing binds it any more; the app
  loads `visibility.spv` and `shade.spv`.
- There are tests (`ctest --preset debug|release`, 50 cases) and two versioned
  goldens, but **no CI** yet. The CLI, the headless run, the PNG capture and the
  MCP control surface (`--mcp`: `state.get`, `camera.set`, `raycast`,
  `gbuffer.sample`, `run.frames`, `capture`, `quit`) exist; `world.edit`, `bench.report`, `log.tail`, JSON logs,
  log level filtering and a separate `ara-mcp` binary do not.
- `Window` owns GLFW: `glfwInit` happens in `Window::init`, `glfwTerminate` in its
  destructor, and GLFW is never touched by a headless run.
- Validation layers are enabled by default and a normal run is silent. "Silent"
  is defined by what is measured: stderr has no line containing `VK[` (any level,
  warnings included) or `VUID` — the `ara-app.headless-silent` ctest case asserts
  exactly that for `ara --headless --frames 1`.
- The swapchain is recreated on resize (and on `OUT_OF_DATE`/`SUBOPTIMAL`), the
  output image is reallocated with it; `renderFinished` is one semaphore per
  swapchain image.
- `SIGTERM`/`SIGINT` stop the frame loop and exit with 0. `ARA_LOG_FILE=<path>`
  mirrors the log into a file; every line carries `YYYY-MM-DD HH:MM:SS.mmm`.
- Starting a frame tolerates up to 3 consecutive `OUT_OF_DATE` swapchain
  rebuilds and then stops the process with `LOG_ERROR`; a failed rebuild is
  logged with the `VkResult` number and name and also stops it (exit 1). The
  quit flag is checked on every pass of that retry loop, so `SIGTERM` exits 0
  even while the surface refuses images; a minimised window (0x0 framebuffer)
  waits for the compositor instead of counting a retry.

## Git rules

- Branch `feat/ara-engine`; commits are local unless explicitly agreed.
- **Never** run `git clean -fd` or `git checkout -- .` in this repo. They have
  already destroyed uncommitted work once: for months the tree held a full
  C++ rewrite while git still tracked the deleted Rust project.
- Don't commit `build/`, `_deps/`, `*.spv` — all ignored, all disposable.
- Never `git push` without being asked.

## Gotchas

- glm 1.0.1 pins CMake policy 3.6, so it prints a deprecation notice during
  configure (`build/<preset>/_deps/glm-src/CMakeLists.txt`). Harmless; it is
  upstream's, not ours.
- `GLM_BUILD_LIBRARY` defaults to `OFF` (header-only). `-DGLM_BUILD_LIBRARY=ON`
  works if you ever need glm's compiled library; it no longer inherits our
  warning flags, so it builds.
- The Slang GLSLang backend has a versioned soname
  (`libslang-glslang-<version>.so`). `cmake/FetchDependencies.cmake` globs it and
  takes the highest version; set `SLANG_GLSLANG_LIB` to override.
- Scratch builds, logs and one-off scripts go to `~/dev/tmp`, never in the repo.
- **VUID-VkDeviceCreateInfo-pNext-02830 on this machine** used to come from the
  Monado implicit layer (`VK_LAYER_MND_enable_timeline_semaphore`,
  `/usr/share/vulkan/implicit_layer.d`), which injects
  `VkPhysicalDeviceTimelineSemaphoreFeatures` next to our
  `VkPhysicalDeviceVulkan12Features`. The engine's own chain is a single path
  (Vulkan12 → Vulkan13, with `timelineSemaphore` inside Vulkan12), so
  `createInstance` opts out of that layer for its own process: it sets the
  layer's documented `NO_ENABLE_TIMELINE_SEMAPHORE=1` disable_environment when
  it is unset. The implicit-layer loader disables a layer by the **presence** of
  the variable, not by its value, so exporting it with `=0` does not keep the
  layer. To use it again (VR/Monado), force it with
  `VK_INSTANCE_LAYERS=VK_LAYER_MND_enable_timeline_semaphore` or remove the
  package.
