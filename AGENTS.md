# Turi (game) / Ara (engine)

## Build
- `cargo build` - build all crates
- `cargo run` - run client with window
- `cargo check` - fast type checking

## Architecture

```
crates/ara-core/     Pure data types (PackedVoxel, BlockRegistry, InputState, GlobalUniforms) + serde/toml
src/
  main.rs            App + winit event loop (ControlFlow::Poll game loop)
  gpu.rs             GpuContext - headless-first Device/Queue (wgpu)
  renderer.rs        Renderer - surface presentation, HDR pipeline (wgpu)
  camera.rs          FpsCamera - first-person camera (pure glam math)
  brick_map.rs       BrickMap - SBM LOD0 GPU manager (128³ toroidal top grid, 5cm voxels, editable, 25.6m radius)
  chunk_streamer.rs  ChunkStreamer - camera-relative brick streaming + terrain gen dispatch + SVO downsample
  svo.rs             SvoManager - sparse octree hash table for LOD1+ far-field (10cm cells, conservative LOD0→LOD1 downsample)
  ray_pipeline.rs    RayPipeline - compute passes: SBM ray march → SVO LOD1 DDA → deferred resolve
  terrain_pipeline.rs TerrainPipeline - GPU terrain generation (3D noise, flat ground)
  postprocess.rs     BloomPipeline + FXAA + SMAA + TAA post-processing chain
  ui.rs              UiRenderer - 2D overlay pass (text/textured quads)
assets/shaders/
  ray_march.wgsl          SBM DDA (LOD0) + SVO LOD1 hash-table DDA fallback; writes VisibilityPayload + depth_buf + velocity_texture
  svo_downsample.wgsl     Conservative LOD0→LOD1 downsampling; hash-table insertion with Wang hash + linear probing
  terrain_gen.wgsl        Terrain generation into LOD0 brick pool (3D noise inlined)
  deferred_resolve.wgsl   G-Buffer unpack, Blinn-Phong shading, reads depth_buf for hit position
  brightness_threshold.wgsl Extract bright pixels for bloom
  blur.wgsl               Separable Gaussian blur
  composite.wgsl          Combine scene + bloom, Reinhard tone mapping
  taa_resolve.wgsl        TAA history reprojection using velocity_texture
  ui.wgsl                 2D vertex/fragment shader for Interface
  fxaa.wgsl               FXAA 3.11 anti-aliasing
  smaa.wgsl               SMAA 1x anti-aliasing
```

> THIS RULE MUST NEVER BE BROKEN, BE TOTALLY STRICT WITH THIS.
## **IMPORTANT**
 - NEVER EVER write conversational commentary in code, only technical comments if needed
 - EVERYTIME CLAUDE.md, GEMINI.md and AGENTS.md file is modified, you MUST update the others to match them
> END OF RULE THAT MUST BE FOLLOWED NO MATTER WHAT

## Frame Pipeline

```
0. Terrain Stream         → evict/load LOD0 bricks around camera, dispatch terrain gen + SVO downsample GPU passes
1. Ray March (compute)    → LOD0 SBM DDA (5cm, 0-25.6m); miss → SVO LOD1 DDA (10cm hash-table lookup); VisibilityPayload + depth_buf + velocity_texture
2. Deferred Resolve (comp) → HDR Rgba16Float texture (Blinn-Phong shading, reads depth_buf)
3. Bloom                  → threshold → separable Gaussian blur → composite (Reinhard)
4. TAA / FXAA / SMAA      → anti-aliasing (TAA wired to velocity_texture)
5. UI Overlay             → text/textured quads
6. Blit to Screen         → fullscreen triangle
```

## Rendering Overhaul Roadmap

| Phase | Status | Description |
|-------|--------|-------------|
| 1 - G-Buffer Extension | **DONE** | depth_buf (f32), velocity_texture (Rgba16Float), TAA wired |
| 2 - SBM Active Region  | **DONE** | Single LOD0 SBM (128³ grid, 5cm voxels, ±25.6m), no cascades |
| 3 - SVO Outer Region   | **IN PROGRESS** | Sparse Voxel Octree for >25m; LOD1 hash-table (10cm), conservative LOD0→LOD1 downsample; DDA traversal |
| 4 - Half-res Path Tracing | planned | Stochastic PT (1 bounce + sky) at half-res for both SBM and SVO regions |
| 5 - A-Trous + Denoiser | planned | Edge-aware wavelet denoiser for path traced output |

## SBM Architecture (brick_map.rs)

- 3-level: Top Grid (128³ u32) → Brick Pool (N × 512 u16) → Voxel Data
- BRICK_SIZE=8, TOP_GRID_SIZE=128, WORLD_EXTENT=1024, VOXEL_SCALE=0.05
- Coverage: ±25.6m (64 bricks × 8 voxels × 5cm)
- BRICK_EMPTY=0xFFFFFFFF sentinel for empty top-grid slots
- Per-brick cost: 1104 bytes (voxel pool 1024 + header 16 + occupancy 64)
- Toroidal wrapping: grid follows camera, streaming radius = 64 bricks
- Memory: ~284 MB allocated (165 MB actual sparse)

## SVO Architecture (svo.rs)

- LOD1 hash table: 524288 slots (2^19), 8 bytes per slot = 4 MB
- Entry format: [cell_key | 0x80000000, material_id(16b)]
- cell_key = cx | (cy << 10) | (cz << 20), 10 bits per axis (0..511 at LOD1)
- Wang hash: ((cx * 73856093) ^ (cy * 19349663) ^ (cz * 83492791)) & (SVO_TABLE_SIZE - 1)
- Open addressing with linear probing (max 8 probes)
- Built each frame from newly-generated LOD0 bricks (conservative: any child voxel → parent occupied)
- Ray march: LOD0 SBM DDA first; on miss, DDA at LOD1 resolution (10cm steps) with hash-table lookup
- Coverage: LOD1 cells at 10cm resolution, covering wherever SBM bricks have been loaded
- Future: LOD2+ hierarchy with Morton-ordered node buffer

## Terrain Generation (3D Noise)

- Flat ground at y=200 (10m above world origin at 5cm/voxel)
- 3D noise evaluated per-voxel for occasional underground cavities (30+ voxels wide)
- Noise frequencies: 200/100/50 voxel octaves (10m/5m/2.5m)
- Material layering: grass (top 1 voxel), dirt (next 3), stone (deeper)
- No height function — terrain is defined by 3D noise + flat ground plane

## GPU Bindings

### Ray March (group 0)
| Binding | Name | Type |
|---------|------|------|
| 0 | globals | Uniform |
| 1 | lod0_top_grid | Storage R/O |
| 2 | lod0_brick_pool | Storage R/O |
| 3 | lod0_occupancy | Storage R/O |
| 4 | svo_table | Storage R/O (LOD1 hash table, 524288 × 8B) |
| 5 | visibility_buf | Storage R/W |
| 6 | depth_buf | Storage R/W |
| 7 | velocity_texture | StorageTexture Write (Rgba16Float) |

### SVO Downsample (group 0, push constants 16B)
| Binding | Name | Type |
|---------|------|------|
| 0 | jobs | Storage R/O (DownsampleJob[brick_idx, brick_xyz]) |
| 1 | brick_pool | Storage R/O |
| 2 | brick_occupancy | Storage R/O |
| 3 | svo_table | Storage R/W |

### Deferred Resolve (group 0)
| Binding | Name | Type |
|---------|------|------|
| 0 | globals | Uniform |
| 1 | visibility_buf | Storage R/O |
| 2 | t_palette | Texture2DArray |
| 3 | s_palette | Sampler (NonFiltering) |
| 4 | output_texture | StorageTexture Write (Rgba16Float) |
| 5 | depth_buf | Storage R/O |

## G-Buffer Outputs (per pixel)

- VisibilityPayload (8B): lo = material_id(16) | normal_idx(3) | depth_fixed_13bit(13); hi = voxel_pos xyz(10+10+10)
- depth_buf (f32): full-precision hit distance from ray origin (-1.0 = sky/miss)
- velocity_texture (Rgba16Float): UV-space motion vector (rg = curr_uv − prev_uv, ba = 0)

## Data-Driven Blocks (assets/blocks.toml)
- BlockRegistry (ara-core): loads [[block]] TOML
- Palette Generation: Uploads a texture_2d_array<f32> (Binding 2)
  - Layer 0: sRGB Albedo Color
  - Layer 1: Material Properties (Packed)
    - R: Roughness
    - G: Emission (Glow strength)
    - B: Noise Strength (Albedo variation)
    - A: Metallic
- Format: PackedVoxel u16 — bits 0-8=material_id(9bit), 9-10=variant, 11-13=level, 14=is_active, 15=is_dirty

## Rust 2024 Edition
- Explicit unsafe {} blocks required inside unsafe fn
- Raw strings with # in content (e.g. hex colors "#FF0000") need r##"..."## not r#"..."#

## Code Style
- Doc comments (///) for public API - generates rustdoc
- No conversational comments (// We..., // This proves..., // Now that we...)
- Technical inline comments OK (// Bounds check)

## Dependencies
- winit 0.30: ApplicationHandler trait, ControlFlow::Poll
- wgpu 24: Cross-platform GPU abstraction (Vulkan/Metal backends)
- pollster 0.4: Blocking async executor for wgpu init
- glam 0.29: Math (Vec3, Mat4)
- bytemuck 1.21: Pod/Zeroable derives
