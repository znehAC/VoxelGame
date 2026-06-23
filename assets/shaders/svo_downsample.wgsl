// Conservative LOD0→LOD1 SVO construction — two entry points:
// 1. build_lod1: downsampling from SBM brick data (per-frame, per-brick)
// 2. build_extended: direct terrain-function eval over a region (startup fill)

const BRICK_SIZE: u32 = 8u;
const BRICK_VOLUME: u32 = 512u;
const SVO_TABLE_SIZE: u32 = 524288u;
const MAX_PROBES: u32 = 8u;
const PI2: f32 = 6.28318530718;

struct DownsampleJob {
    brick_idx: u32,
    brick_x: i32,
    brick_y: i32,
    brick_z: i32,
}

// Push constants for the extended terrain-eval pass.
struct ExtendedBuildConstants {
    base_cell: u32,       // starting linear cell index
    cell_count: u32,      // total cells in the region
    origin_cx: i32,       // LOD1 cell X at camera origin
    origin_cy: i32,
    origin_cz: i32,
    half_ext: i32,        // half-extent in LOD1 cells per axis
    surf_y_lo: i32,       // surface Y range (LOD1 cells)
    surf_y_hi: i32,
}

@group(0) @binding(0) var<storage, read>       jobs:            array<DownsampleJob>;
@group(0) @binding(1) var<storage, read>       brick_pool:      array<u32>;
@group(0) @binding(2) var<storage, read>       brick_occupancy: array<u32>;
@group(0) @binding(3) var<storage, read_write> svo_table:       array<u32>;

// --- helpers -------------------------------------------------

fn morton_encode(x: u32, y: u32, z: u32) -> u32 {
    var vx = x & 7u; vx = (vx | (vx << 4u)) & 0x43u; vx = (vx | (vx << 2u)) & 0x49u;
    var vy = y & 7u; vy = (vy | (vy << 4u)) & 0x43u; vy = (vy | (vy << 2u)) & 0x49u;
    var vz = z & 7u; vz = (vz | (vz << 4u)) & 0x43u; vz = (vz | (vz << 2u)) & 0x49u;
    return vx | (vy << 1u) | (vz << 2u);
}

fn read_voxel_material(brick_idx: u32, lx: u32, ly: u32, lz: u32) -> u32 {
    let morton = morton_encode(lx, ly, lz);
    let linear = brick_idx * BRICK_VOLUME + morton;
    let word = brick_pool[linear >> 1u];
    let shift = (linear & 1u) * 16u;
    return (word >> shift) & 0xFFFFu;
}

fn svo_hash(cx: u32, cy: u32, cz: u32) -> u32 {
    return ((cx * 73856093u) ^ (cy * 19349663u) ^ (cz * 83492791u)) & (SVO_TABLE_SIZE - 1u);
}

fn pack_cell_key(cx: u32, cy: u32, cz: u32) -> u32 {
    return cx | (cy << 10u) | (cz << 20u) | 0x80000000u; // MSB = occupied
}

// --- terrain function (identical to terrain_gen.wgsl) --------

const SURFACE_MARGIN_ABOVE: i32 = 2;  // LOD1 cells above surface to check
const SURFACE_MARGIN_BELOW: i32 = 4;  // LOD1 cells below surface to check

fn height_at(wx: i32, wz: i32) -> i32 {
    let x = f32(wx);
    let z = f32(wz);
    let h = 100.0
        + sin(x / 3200.0 * PI2) * cos(z / 3200.0 * PI2) * 60.0
        + sin(x / 800.0  * PI2) * sin(z / 800.0  * PI2) * 20.0
        + sin(x / 160.0  * PI2) * sin(z / 160.0  * PI2) *  5.0;
    return i32(h);
}

fn voxel_material(wx: i32, wy: i32, wz: i32) -> u32 {
    let h = height_at(wx, wz);
    if wy > h        { return 0u; }
    else if wy == h  { return 1u; }  // grass
    else if wy >= h - 3 { return 2u; }  // dirt
    else             { return 3u; }  // stone
}

// --- per-brick LOD0→LOD1 downsampling ------------------------

@compute @workgroup_size(64, 1, 1)
fn build_lod1(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
    let job = jobs[wg.x];
    let thread_id = lid.x;

    let bx = thread_id & 3u;
    let by = (thread_id >> 2u) & 3u;
    let bz = thread_id >> 4u;

    let base_lx = bx * 2u;
    let base_ly = by * 2u;
    let base_lz = bz * 2u;

    var any_occupied = false;
    var best_mat: u32 = 0u;

    for (var dz = 0u; dz < 2u; dz++) {
        for (var dy = 0u; dy < 2u; dy++) {
            for (var dx = 0u; dx < 2u; dx++) {
                let mat = read_voxel_material(job.brick_idx, base_lx + dx, base_ly + dy, base_lz + dz);
                if mat != 0u {
                    any_occupied = true;
                    best_mat = mat;
                }
            }
        }
    }

    let wx = u32(((job.brick_x % 128) + 128) % 128) * BRICK_SIZE + base_lx;
    let wy = u32(((job.brick_y % 128) + 128) % 128) * BRICK_SIZE + base_ly;
    let wz = u32(((job.brick_z % 128) + 128) % 128) * BRICK_SIZE + base_lz;
    let world_cx = wx / 2u;
    let world_cy = wy / 2u;
    let world_cz = wz / 2u;

    if world_cx >= 512u || world_cy >= 512u || world_cz >= 512u { return; }

    if !any_occupied {
        // Clear stale entry from build_extended that SBM data disagrees with
        let key = pack_cell_key(world_cx, world_cy, world_cz);
        let h = svo_hash(world_cx, world_cy, world_cz);
        for (var probe = 0u; probe < MAX_PROBES; probe++) {
            let slot = ((h + probe) & (SVO_TABLE_SIZE - 1u)) * 2u;
            if svo_table[slot] == key {
                svo_table[slot] = 0u;
                svo_table[slot + 1u] = 0u;
                return;
            }
            if svo_table[slot] == 0u { return; }
        }
        return;
    }

    let key = pack_cell_key(world_cx, world_cy, world_cz);
    let h = svo_hash(world_cx, world_cy, world_cz);
    for (var probe = 0u; probe < MAX_PROBES; probe++) {
        let slot = ((h + probe) & (SVO_TABLE_SIZE - 1u)) * 2u;
        let existing = svo_table[slot];
        if existing == 0u || existing == key {
            svo_table[slot] = key;
            svo_table[slot + 1u] = best_mat & 0xFFFFu;
            return;
        }
    }
}

// --- extended terrain eval → LOD1 SVO (startup fill) ---------

var<push_constant> ext: ExtendedBuildConstants;

@compute @workgroup_size(64, 1, 1)
fn build_extended(@builtin(global_invocation_id) gid: vec3u) {
    let cell_idx = ext.base_cell + gid.x;
    if cell_idx >= ext.cell_count { return; }

    // Linear → 3D: Z-major order over the XY-slab × Y-range.
    // Y iterates TOP-DOWN (surf_y_hi → surf_y_lo) so surface cells are inserted first.
    let dim_xz = u32(ext.half_ext * 2);
    let dim_y  = u32(ext.surf_y_hi - ext.surf_y_lo);

    let sy_raw = cell_idx / (dim_xz * dim_xz);
    let sy = dim_y - 1u - sy_raw;  // reverse: top-down
    let rem = cell_idx % (dim_xz * dim_xz);
    let sz = rem / dim_xz;
    let sx = rem % dim_xz;

    let cx = ext.origin_cx - ext.half_ext + i32(sx);
    let cy = ext.surf_y_lo + i32(sy);
    let cz = ext.origin_cz - ext.half_ext + i32(sz);

    // Early-out: skip cells far from the terrain surface.
    // height_at returns LOD0 voxel height; divide by 2 for LOD1 cell space.
    let wx0 = cx * 2;
    let wz0 = cz * 2;
    let lod0_surf = height_at(wx0, wz0);
    let lod1_surf = lod0_surf / 2;
    let depth = lod1_surf - cy;  // positive = below surface
    if depth < -SURFACE_MARGIN_ABOVE || depth > SURFACE_MARGIN_BELOW { return; }

    // Conservative 2×2×2 LOD0 voxel check
    let wy0 = cy * 2;

    var any_occupied = false;
    var best_mat: u32 = 0u;

    for (var dz = 0; dz < 2; dz++) {
        for (var dy = 0; dy < 2; dy++) {
            for (var dx = 0; dx < 2; dx++) {
                let mat = voxel_material(wx0 + dx, wy0 + dy, wz0 + dz);
                if mat != 0u {
                    any_occupied = true;
                    best_mat = mat;
                }
            }
        }
    }

    if !any_occupied { return; }

    // Wrap to hash-table coordinate space (mod 512)
    let wcx = u32((cx % 512 + 512) % 512);
    let wcy = u32((cy % 512 + 512) % 512);
    let wcz = u32((cz % 512 + 512) % 512);

    let key = pack_cell_key(wcx, wcy, wcz);
    let h = svo_hash(wcx, wcy, wcz);
    for (var probe = 0u; probe < MAX_PROBES; probe++) {
        let slot = ((h + probe) & (SVO_TABLE_SIZE - 1u)) * 2u;
        let existing = svo_table[slot];
        if existing == 0u || existing == key {
            svo_table[slot] = key;
            svo_table[slot + 1u] = best_mat & 0xFFFFu;
            return;
        }
    }
}
