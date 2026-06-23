//! Sparse Voxel Octree — GPU-managed octree for LOD1+ far-field geometry.
//!
//! LOD1 (10cm) nodes are stored in a hash table for fast spatial lookup during DDA.
//! Built by conservative downsampling from LOD0 SBM brick data (build_lod1) and
//! direct terrain function evaluation over an extended region (build_extended).

use crate::brick_map::BrickMap;
use crate::gpu::GpuContext;
use ara_core::bytemuck;

/// SVO hash table size — power of 2 for fast modulo.
pub const SVO_TABLE_BITS: u32 = 19;
pub const SVO_TABLE_SIZE: u32 = 1 << SVO_TABLE_BITS; // 524288 slots
const SVO_TABLE_BYTES: u64 = SVO_TABLE_SIZE as u64 * 8; // 4 MB

/// Max downsampling jobs per frame.
const MAX_JOBS: u32 = 1024;

/// Job for the LOD0→LOD1 downsampling pass.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DownsampleJob {
    pub brick_idx: u32,
    pub brick_x: i32,
    pub brick_y: i32,
    pub brick_z: i32,
}

/// Push constants for the extended terrain-eval build pass.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ExtendedBuildConstants {
    pub base_cell: u32,
    pub cell_count: u32,
    pub origin_cx: i32,
    pub origin_cy: i32,
    pub origin_cz: i32,
    pub half_ext: i32,
    pub surf_y_lo: i32,
    pub surf_y_hi: i32,
}

pub struct SvoManager {
    hash_table_buf: wgpu::Buffer,
    build_pipeline: wgpu::ComputePipeline,
    build_bgl: wgpu::BindGroupLayout,
    job_buf: wgpu::Buffer,
    pub max_jobs: u32,
    extended_pipeline: wgpu::ComputePipeline,
    extended_bgl: wgpu::BindGroupLayout,
}

impl SvoManager {
    pub fn new(gpu: &GpuContext) -> Self {
        let device = gpu.device();

        let hash_table_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("SVO Hash Table"),
            size: SVO_TABLE_BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let zeros = vec![0u8; SVO_TABLE_BYTES as usize];
        gpu.queue().write_buffer(&hash_table_buf, 0, &zeros);

        let max_jobs = MAX_JOBS;
        let job_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("SVO Downsample Jobs"),
            size: max_jobs as u64 * std::mem::size_of::<DownsampleJob>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // BGL for per-brick downsampling (bindings 0-3)
        let build_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("SVO Build BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        // BGL for extended terrain eval (only svo_table at binding 3)
        let extended_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("SVO Extended BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let build_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("SVO Downsample Shader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../assets/shaders/svo_downsample.wgsl").into(),
            ),
        });

        let build_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("SVO Build Pipeline Layout"),
            bind_group_layouts: &[&build_bgl],
            push_constant_ranges: &[],
        });

        let build_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("SVO Build Pipeline"),
            layout: Some(&build_layout),
            module: &build_shader,
            entry_point: Some("build_lod1"),
            compilation_options: Default::default(),
            cache: None,
        });

        let extended_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("SVO Extended Pipeline Layout"),
            bind_group_layouts: &[&extended_bgl],
            push_constant_ranges: &[wgpu::PushConstantRange {
                stages: wgpu::ShaderStages::COMPUTE,
                range: 0..std::mem::size_of::<ExtendedBuildConstants>() as u32,
            }],
        });

        let extended_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("SVO Extended Pipeline"),
            layout: Some(&extended_layout),
            module: &build_shader,
            entry_point: Some("build_extended"),
            compilation_options: Default::default(),
            cache: None,
        });

        Self { hash_table_buf, build_pipeline, build_bgl, job_buf, max_jobs, extended_pipeline, extended_bgl }
    }

    pub fn hash_table_buf(&self) -> &wgpu::Buffer {
        &self.hash_table_buf
    }

    pub fn dispatch_build(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        jobs: &[DownsampleJob],
        brick_map: &BrickMap,
    ) {
        if jobs.is_empty() {
            return;
        }
        debug_assert!(jobs.len() <= self.max_jobs as usize);

        gpu.queue()
            .write_buffer(&self.job_buf, 0, bytemuck::cast_slice(jobs));

        let bind_group = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("SVO Build Bind Group"),
            layout: &self.build_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.job_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: brick_map.brick_pool_buf().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: brick_map.brick_occupancy_buf().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.hash_table_buf.as_entire_binding(),
                },
            ],
        });

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("SVO Build LOD1 Pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.build_pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        let wg_count = jobs.len() as u32;
        pass.dispatch_workgroups(wg_count, 1, 1);
    }

    /// Dispatch the extended terrain-eval build pass.
    /// Each workgroup (64 threads) evaluates one LOD1 cell via the terrain function.
    /// The region is split into chunks of ≤ 65535 workgroups per dispatch.
    pub fn dispatch_extended_build(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        constants: &ExtendedBuildConstants,
    ) {
        let total_cells = constants.cell_count;
        if total_cells == 0 {
            return;
        }

        let bind_group = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("SVO Extended Bind Group"),
            layout: &self.extended_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 3,
                resource: self.hash_table_buf.as_entire_binding(),
            }],
        });

        let max_wg_per_dispatch: u32 = 65535;
        let threads_per_wg: u32 = 64;
        let cells_per_dispatch: u32 = max_wg_per_dispatch * threads_per_wg;

        let mut remaining = total_cells;
        let mut base: u32 = 0;
        while remaining > 0 {
            let chunk_cells = remaining.min(cells_per_dispatch);
            let wg_count = (chunk_cells + threads_per_wg - 1) / threads_per_wg;

            let pc = ExtendedBuildConstants {
                base_cell: base,
                cell_count: chunk_cells,
                ..*constants
            };

            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("SVO Extended Build Pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.extended_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.set_push_constants(0, bytemuck::bytes_of(&pc));
            pass.dispatch_workgroups(wg_count, 1, 1);

            remaining -= chunk_cells;
            base += chunk_cells;
        }
    }

    /// Compute the region constants for an extended fill centered on a LOD1 origin.
    pub fn compute_extended_region(&self, lod1_origin: [i32; 3], half_ext: i32, surf_y_lo: i32, surf_y_hi: i32) -> ExtendedBuildConstants {
        let dim_xz = (half_ext as u32 * 2).max(1);
        let dim_y = ((surf_y_hi - surf_y_lo) as u32).max(1);
        let total_cells = dim_xz * dim_xz * dim_y;
        ExtendedBuildConstants {
            base_cell: 0,
            cell_count: total_cells,
            origin_cx: lod1_origin[0],
            origin_cy: lod1_origin[1],
            origin_cz: lod1_origin[2],
            half_ext,
            surf_y_lo,
            surf_y_hi,
        }
    }
}
