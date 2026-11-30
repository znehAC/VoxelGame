# Golden captures

Card #44 renders the terrain through a per-pixel DDA: `visibility.slang` walks the
same brick/voxel grid as `ara::raycastWorld` and writes a G-buffer, `shade.slang`
shades it. These two captures pin that pipeline.

| file | camera | frame |
|---|---|---|
| `terrain_default_320x240.png` | `pos [0, 3, 8]`, `yaw 0`, `pitch -10` (the default) | 320x240, `--seed 1 --world-radius 64`, frame 90 |
| `terrain_yaw90_320x240.png` | `pos [0, 3, 8]`, `yaw 90`, `pitch 0` (looking down -X) | 320x240, `--seed 1 --world-radius 64`, frame 90 |

`yaw 90` looks towards **-X** (right-handed rotation about +Y: yaw 0 is -Z). The
yaw90 capture is above the terrain looking along the horizon, so it pins the yaw
handedness: a flipped sign produces a visibly different image.

The render is time-independent (fixed sky, the shade pass does not read `.w`), so
any frame count >= 1 produces the same image.

## Regenerate

Default (CLI path):

```sh
cmake --preset debug && cmake --build --preset debug
./build/debug/src/ara --headless --frames 90 --width 320 --height 240 \
                      --capture tests/golden/terrain_default_320x240.png
sha256sum tests/golden/terrain_default_320x240.png > tests/golden/terrain_default_320x240.sha256
```

yaw 90 (MCP path, `camera.set` then `run.frames` then `capture`):

```sh
./build/debug/src/ara --mcp --width 320 --height 240 <<'EOF2'
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"golden","version":"1"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"camera.set","arguments":{"pos":[0,3,8],"yaw":90,"pitch":0}}}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"run.frames","arguments":{"n":90}}}
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"capture","arguments":{"path":"tests/golden/terrain_yaw90_320x240.png"}}}
{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"quit"}}
EOF2
sha256sum tests/golden/terrain_yaw90_320x240.png > tests/golden/terrain_yaw90_320x240.sha256
```

## Comparing

Byte-exact only on the same GPU, driver and preset. The pass does its arithmetic
on the GPU and the CPU-side frame constants contract floats differently in debug
(`-O0`) and release (`-O3`), so silhouette pixels differ between presets: measured
here on the RTX 4070 Ti, **71 of 76,800 pixels** differ between debug and release
for the default capture (median channel delta 34, worst 119; mean absolute diff
over all channels 0.027/255) — one-pixel edge shifts, not different geometry. A
CI check must compare with a tolerance (e.g. at most ~0.2 % of pixels off by more
than a small delta), never by hash.
