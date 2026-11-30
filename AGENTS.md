# AGENTS.md — working on ara-engine

Practical notes for humans and coding agents. Keep it short and true.

## What this is

`ara-engine` is a from-scratch Vulkan voxel-engine experiment (project name
`voxel-engine` in the repo folder). C++23, Vulkan 1.3, Slang shaders.
Current state is **Phase 1**: open a window, create a swapchain, run a compute
shader that fills a storage image with an animated colour, blit it to the
swapchain. That is all it does.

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
| `--no-validation` | do not enable the validation layer |
| `--log-file PATH` | mirror the log to a file; overrides `ARA_LOG_FILE` |

Exit codes: `0` success (also a run stopped by `SIGTERM`/`SIGINT`, and `--help`),
`1` init/runtime failure (Vulkan, device, pipeline, readback, PNG), `2` usage
error (unknown flag, missing value, `--width 0`, `--headless` without `--frames`).

- A headless run advances a **fixed 1/60 s timestep**, so the clear colour — and
  therefore the captured PNG — is reproducible for a given frame count. It does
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

| Tool | Arguments | Result text |
|---|---|---|
| `state.get` | — | `frame`, `sim_time_s`, `wall_time_s`, `fps` (frames / wall time since init), `mode`, `headless`, `validation`, `extent`, `capture_done` |
| `run.frames` | `n` (1..1000000), `timeout_ms` (default 10000) | `frame`, `advanced`, `timed_out`; the deadline and the quit flag are checked between frames |
| `capture` | `path` | `path`, `width`, `height`, `bytes`; same readback + PNG rule as `--capture`, size from the output image |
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

## Layout

```
src/main.cpp            entry point: parse args, install signal handlers, init/run/shutdown
src/app/                Application: init sequence, frame loops (windowed/headless),
                        one offscreen frame step, compute pass; Cli: argument parser;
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
cmake/                  CompilerSettings, FetchDependencies, ShaderBuild
```

Libraries: `ara-core` → `ara-platform` → `ara-gpu` → `ara-slang` → `ara-app` →
executable `ara`. Link order matters; keep the dependency direction one-way.

## State of the code — be honest about it

- No camera, no world/voxel data, no physics, no UI, no file formats.
- `InputManager` exists but is never instantiated; only GLFW close events are used.
- `SlangCompiler::compileFile` compiles shaders at runtime and is **dead code**
  right now; the build-time `slangc` step is what feeds the app.
- No tests, no CI. The CLI, the headless run, the PNG capture and the MCP
  control surface (`--mcp`: `state.get`, `run.frames`, `capture`, `quit`) exist;
  `camera.set`, `world.edit`, `bench.report`, `log.tail`, log level filtering
  and a separate `ara-mcp` binary do not.
- `Window` owns GLFW: `glfwInit` happens in `Window::init`, `glfwTerminate` in its
  destructor, and GLFW is never touched by a headless run.
- Validation layers are enabled by default and a normal run is silent (no
  VUIDs). The one exception is this machine's Monado implicit layer — see
  Gotchas.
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
- **VUID-VkDeviceCreateInfo-pNext-02830 on this machine** is not ours. Monado
  installs an implicit layer (`VK_LAYER_MND_enable_timeline_semaphore`,
  `/usr/share/vulkan/implicit_layer.d`) that injects
  `VkPhysicalDeviceTimelineSemaphoreFeatures` next to our
  `VkPhysicalDeviceVulkan12Features` chain. Run with
  `NO_ENABLE_TIMELINE_SEMAPHORE=1` (or remove the package) to get a clean
  validation log; the app itself chains a single struct path.
