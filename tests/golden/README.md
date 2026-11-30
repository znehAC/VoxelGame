# Golden capture

`terrain_probe_320x240.png` is the reference frame of the coarse terrain probe
(card #43): 320x240, the default camera (`pos [0, 3, 8]`, `yaw 0`, `pitch -10`)
and the default world (`--seed 1 --world-radius 64`). `terrain_probe_320x240.sha256`
is its SHA-256.

The image is time-independent (fixed sky, the animated clear colour is not used by
the probe), so any frame count produces it.

## Regenerate

```sh
cmake --preset debug && cmake --build --preset debug
./build/debug/src/ara --headless --frames 90 --width 320 --height 240 \
                      --capture tests/golden/terrain_probe_320x240.png
sha256sum tests/golden/terrain_probe_320x240.png > tests/golden/terrain_probe_320x240.sha256
```

`--mcp` produces the same file through `run.frames 90` + `capture`, with or
without an explicit `camera.set` of the default values.

## Comparing

Byte-exact only on the same GPU, driver and preset: the probe does its arithmetic
on the GPU, and the C++ side contracts floats differently in debug (`-O0`) and
release (`-O3`), so a few pixels on brick boundaries differ between presets
(measured here: 19 of 76,800, worst channel delta 25). A CI check should compare
with a tolerance instead of a hash.
