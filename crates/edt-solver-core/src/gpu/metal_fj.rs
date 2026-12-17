//! Real Apple Metal / WebGPU (`wgpu`) compute backend for batched Feasibility Jump.
//!
//! Compiled strictly behind `--features gpu` using 100% safe Rust (`unsafe_code = "forbid"`).
//! Uploads the shared sparse CSR/CSC matrix once per batch, dispatches a single persistent
//! `@compute @workgroup_size(64)` pass, and uses a lightweight `SoA` gather pass to read back
//! only the compact summary plus winning candidate vectors for exact CPU verification.

use std::sync::{OnceLock, mpsc};

use wgpu::util::DeviceExt;

use crate::budget::Timer;
use crate::gpu::{
    BatchedPrimalModel, GpuBackend, GpuPrimalConfig, MAX_CANDIDATE_READBACK, RawBatchOutput,
    TrajectorySummary, select_winning_tids,
};

const WORKGROUP_SIZE: u32 = 32;
const WGSL_SOURCE: &str = include_str!("fj_kernel.wgsl");

const GATHER_WGSL_SOURCE: &str = r"
struct GatherParams {
    num_cols: u32,
    num_trajectories: u32,
    num_slots: u32,
    pad0: u32,
};

@group(0) @binding(0) var<uniform> gp: GatherParams;
@group(0) @binding(1) var<storage, read> traj_x: array<f32>;
@group(0) @binding(2) var<storage, read> traj_best_x: array<f32>;
@group(0) @binding(3) var<storage, read> slots: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_x: array<f32>;

@compute @workgroup_size(32)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    let slot = gid.y;
    if (j >= gp.num_cols || slot >= gp.num_slots) {
        return;
    }
    let tid = slots[slot * 2u];
    let use_best = slots[slot * 2u + 1u];
    let src_idx = j * gp.num_trajectories + tid;
    var val: f32 = 0.0;
    if (use_best != 0u) {
        val = traj_best_x[src_idx];
    } else {
        val = traj_x[src_idx];
    }
    out_x[slot * gp.num_cols + j] = val;
}
";

struct MetalContext {
    adapter_name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    gather_pipeline: wgpu::ComputePipeline,
    gather_bgl: wgpu::BindGroupLayout,
    max_storage_binding_bytes: u64,
    max_buffer_bytes: u64,
}

static METAL_CTX: OnceLock<Option<MetalContext>> = OnceLock::new();

fn get_context() -> Option<&'static MetalContext> {
    METAL_CTX.get_or_init(init_metal_context).as_ref()
}

fn init_metal_context() -> Option<MetalContext> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..wgpu::RequestAdapterOptions::default()
    }))
    .ok()?;

    let info = adapter.get_info();
    let adapter_name = format!("{} ({:?})", info.name, info.backend);
    let adapter_limits = adapter.limits();

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("solver-gpu-primal"),
        required_features: wgpu::Features::empty(),
        required_limits: adapter_limits,
        default_queue: wgpu::QueueDescriptor::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .ok()?;

    let (bind_group_layout, pipeline) = create_fj_pipeline(&device);
    let (gather_bgl, gather_pipeline) = create_gather_pipeline(&device);

    let limits = device.limits();
    Some(MetalContext {
        adapter_name,
        device,
        queue,
        pipeline,
        bind_group_layout,
        gather_pipeline,
        gather_bgl,
        max_storage_binding_bytes: limits.max_storage_buffer_binding_size,
        max_buffer_bytes: limits.max_buffer_size,
    })
}

fn create_fj_pipeline(device: &wgpu::Device) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fj_kernel_wgsl"),
        source: wgpu::ShaderSource::Wgsl(WGSL_SOURCE.into()),
    });
    let entries = [
        bgl_entry(0, wgpu::BufferBindingType::Uniform),
        bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
        bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
        bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: false }),
        bgl_entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
        bgl_entry(5, wgpu::BufferBindingType::Storage { read_only: false }),
        bgl_entry(6, wgpu::BufferBindingType::Storage { read_only: false }),
    ];
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("fj_bind_group_layout"),
        entries: &entries,
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("fj_pipeline_layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("fj_compute_pipeline"),
        layout: Some(&layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    (bgl, pipeline)
}

fn create_gather_pipeline(device: &wgpu::Device) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fj_gather_wgsl"),
        source: wgpu::ShaderSource::Wgsl(GATHER_WGSL_SOURCE.into()),
    });
    let entries = [
        bgl_entry(0, wgpu::BufferBindingType::Uniform),
        bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
        bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
        bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
        bgl_entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
    ];
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("fj_gather_bgl"),
        entries: &entries,
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("fj_gather_layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("fj_gather_pipeline"),
        layout: Some(&layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    (bgl, pipeline)
}

const fn bgl_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

struct PackedInputs {
    params: [u32; 24],
    u32_meta: Vec<u32>,
    f32_meta: Vec<f32>,
}

fn pack_device_inputs(
    model: &BatchedPrimalModel,
    lp_hint: Option<&[f32]>,
    config: GpuPrimalConfig,
) -> PackedInputs {
    let mut u32_meta = Vec::with_capacity(
        model.row_starts.len()
            + model.row_cols.len()
            + model.col_starts.len()
            + model.col_rows.len()
            + model.is_bin.len()
            + model.obj_cols.len()
            + 4,
    );
    let off_row_starts = u32_meta.len() as u32;
    u32_meta.extend_from_slice(&model.row_starts);
    let off_row_cols = u32_meta.len() as u32;
    u32_meta.extend_from_slice(&model.row_cols);
    let off_col_starts = u32_meta.len() as u32;
    u32_meta.extend_from_slice(&model.col_starts);
    let off_col_rows = u32_meta.len() as u32;
    u32_meta.extend_from_slice(&model.col_rows);
    let off_is_bin = u32_meta.len() as u32;
    u32_meta.extend_from_slice(&model.is_bin);
    let off_obj_cols = u32_meta.len() as u32;
    u32_meta.extend_from_slice(&model.obj_cols);
    if u32_meta.is_empty() {
        u32_meta.push(0);
    }

    let n = model.num_cols as usize;
    let mut f32_meta = Vec::with_capacity(
        model.row_vals.len()
            + model.col_vals.len()
            + model.row_lhs.len()
            + model.row_rhs.len()
            + model.col_lb.len()
            + model.col_ub.len()
            + model.obj.len()
            + n
            + 4,
    );
    let off_row_vals = f32_meta.len() as u32;
    f32_meta.extend_from_slice(&model.row_vals);
    let off_col_vals = f32_meta.len() as u32;
    f32_meta.extend_from_slice(&model.col_vals);
    let off_row_lhs = f32_meta.len() as u32;
    f32_meta.extend_from_slice(&model.row_lhs);
    let off_row_rhs = f32_meta.len() as u32;
    f32_meta.extend_from_slice(&model.row_rhs);
    let off_col_lb = f32_meta.len() as u32;
    f32_meta.extend_from_slice(&model.col_lb);
    let off_col_ub = f32_meta.len() as u32;
    f32_meta.extend_from_slice(&model.col_ub);
    let off_obj = f32_meta.len() as u32;
    f32_meta.extend_from_slice(&model.obj);
    let off_lp_hint = f32_meta.len() as u32;
    let has_lp_hint = if let Some(hint) = lp_hint
        && hint.len() == n
    {
        f32_meta.extend_from_slice(hint);
        1_u32
    } else {
        f32_meta.resize(f32_meta.len() + n, 0.0_f32);
        0_u32
    };
    if f32_meta.is_empty() {
        f32_meta.push(0.0);
    }

    let params = [
        model.num_cols,
        model.num_rows,
        model.nnz,
        config.trajectories,
        config.steps,
        config.seed as u32,
        (config.seed >> 32) as u32,
        has_lp_hint,
        off_row_starts,
        off_row_cols,
        off_col_starts,
        off_col_rows,
        off_is_bin,
        off_row_vals,
        off_col_vals,
        off_row_lhs,
        off_row_rhs,
        off_col_lb,
        off_col_ub,
        off_obj,
        off_lp_hint,
        model.inv_obj_scale.to_bits(),
        model.obj_cols.len() as u32,
        off_obj_cols,
    ];

    PackedInputs {
        params,
        u32_meta,
        f32_meta,
    }
}

struct DeviceBuffers {
    traj_x: wgpu::Buffer,
    traj_best_x: wgpu::Buffer,
    traj_out: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    out_bytes: u64,
}

fn allocate_device_buffers(
    ctx: &MetalContext,
    model: &BatchedPrimalModel,
    packed: &PackedInputs,
    trajectories: u32,
) -> Option<DeviceBuffers> {
    let t = u64::from(trajectories);
    let n = u64::from(model.num_cols);
    let m = u64::from(model.num_rows);

    let x_bytes = n.checked_mul(t)?.checked_mul(4)?.max(4);
    let row_state_bytes = m.checked_mul(t)?.checked_mul(8)?.max(8);
    let out_bytes = t.checked_mul(16)?.max(16);
    let u32_bytes = (packed.u32_meta.len() as u64).checked_mul(4)?;
    let f32_bytes = (packed.f32_meta.len() as u64).checked_mul(4)?;

    let max_binding = ctx.max_storage_binding_bytes.min(ctx.max_buffer_bytes);
    if [x_bytes, row_state_bytes, out_bytes, u32_bytes, f32_bytes]
        .into_iter()
        .any(|sz| sz > max_binding)
    {
        return None;
    }

    let params_buf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fj_params"),
            contents: bytemuck::cast_slice(&packed.params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
    let u32_buf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fj_u32_meta"),
            contents: bytemuck::cast_slice(&packed.u32_meta),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let f32_buf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fj_f32_meta"),
            contents: bytemuck::cast_slice(&packed.f32_meta),
            usage: wgpu::BufferUsages::STORAGE,
        });

    let traj_x = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fj_traj_x"),
        size: x_bytes,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let traj_best_x = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fj_traj_best_x"),
        size: x_bytes,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let traj_row_state = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fj_traj_row_state"),
        size: row_state_bytes,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let traj_out = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fj_traj_out"),
        size: out_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("fj_bind_group"),
        layout: &ctx.bind_group_layout,
        entries: &[
            bg_entry(0, &params_buf),
            bg_entry(1, &u32_buf),
            bg_entry(2, &f32_buf),
            bg_entry(3, &traj_x),
            bg_entry(4, &traj_best_x),
            bg_entry(5, &traj_row_state),
            bg_entry(6, &traj_out),
        ],
    });

    Some(DeviceBuffers {
        traj_x,
        traj_best_x,
        traj_out,
        bind_group,
        out_bytes,
    })
}

fn bg_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn readback_bytes(
    ctx: &MetalContext,
    staging: &wgpu::Buffer,
    encoder: wgpu::CommandEncoder,
) -> Option<Vec<u8>> {
    ctx.queue.submit(Some(encoder.finish()));
    let slice = staging.slice(..);
    let (tx, rx) = mpsc::sync_channel(1);
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    ctx.device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
    rx.recv().ok()?.ok()?;

    let mapped = slice.get_mapped_range().ok()?;
    let bytes = mapped.to_vec();
    drop(mapped);
    staging.unmap();
    Some(bytes)
}

fn readback_summaries(
    ctx: &MetalContext,
    bufs: &DeviceBuffers,
    trajectories: u32,
) -> Option<Vec<TrajectorySummary>> {
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fj_out_staging"),
        size: bufs.out_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fj_out_copy"),
        });
    encoder.copy_buffer_to_buffer(&bufs.traj_out, 0, &staging, 0, bufs.out_bytes);
    let raw_bytes = readback_bytes(ctx, &staging, encoder)?;
    let words: &[u32] = bytemuck::cast_slice(&raw_bytes);

    let mut summaries = Vec::with_capacity(trajectories as usize);
    for tid in 0..trajectories {
        let base = (tid as usize) * 4;
        let packed_tail = words[base + 3];
        summaries.push(TrajectorySummary {
            tid,
            best_viol_count: words[base],
            best_viol_sum: f32::from_bits(words[base + 1]),
            best_obj: f32::from_bits(words[base + 2]),
            final_viol_count: packed_tail & 0x7fff_ffff,
            has_snapshot: (packed_tail >> 31) != 0,
        });
    }
    Some(summaries)
}

fn readback_winning_candidates(
    ctx: &MetalContext,
    bufs: &DeviceBuffers,
    num_cols: u32,
    trajectories: u32,
    summaries: &[TrajectorySummary],
    winning_tids: &[u32],
) -> Option<Vec<(u32, Vec<f32>)>> {
    let n = num_cols as usize;
    if winning_tids.is_empty() {
        return Some(Vec::new());
    }
    if n == 0 {
        return Some(winning_tids.iter().map(|&tid| (tid, Vec::new())).collect());
    }

    let num_slots = winning_tids.len() as u32;
    let total_bytes = (winning_tids.len() as u64)
        .checked_mul(u64::from(num_cols))?
        .checked_mul(4)?;
    let mut slot_pairs = Vec::with_capacity(winning_tids.len() * 2);
    for &tid in winning_tids {
        let use_best = u32::from(summaries[tid as usize].has_snapshot);
        slot_pairs.push(tid);
        slot_pairs.push(use_best);
    }

    let gparams = [num_cols, trajectories, num_slots, 0];
    let gp_buf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fj_gather_params"),
            contents: bytemuck::cast_slice(&gparams),
            usage: wgpu::BufferUsages::UNIFORM,
        });
    let slots_buf = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fj_gather_slots"),
            contents: bytemuck::cast_slice(&slot_pairs),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let out_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fj_gather_out"),
        size: total_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fj_cand_staging"),
        size: total_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let gather_bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("fj_gather_bg"),
        layout: &ctx.gather_bgl,
        entries: &[
            bg_entry(0, &gp_buf),
            bg_entry(1, &bufs.traj_x),
            bg_entry(2, &bufs.traj_best_x),
            bg_entry(3, &slots_buf),
            bg_entry(4, &out_buf),
        ],
    });

    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fj_gather_encoder"),
        });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("fj_gather_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ctx.gather_pipeline);
        pass.set_bind_group(0, &gather_bg, &[]);
        pass.dispatch_workgroups(num_cols.div_ceil(WORKGROUP_SIZE), num_slots, 1);
    }
    encoder.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, total_bytes);

    let raw_bytes = readback_bytes(ctx, &staging, encoder)?;
    let floats: &[f32] = bytemuck::cast_slice(&raw_bytes);
    let mut candidates = Vec::with_capacity(winning_tids.len());
    for (slot, &tid) in winning_tids.iter().enumerate() {
        let start = slot * n;
        candidates.push((tid, floats[start..start + n].to_vec()));
    }
    Some(candidates)
}

/// Executes batched Feasibility Jump natively on the Metal/WebGPU device.
///
/// Returns `None` if no compatible adapter is available or the problem exceeds device buffer
/// limits, allowing the caller to fall back cleanly to the CPU reference backend.
pub(crate) fn try_run_metal_batch(
    model: &BatchedPrimalModel,
    lp_hint: Option<&[f32]>,
    config: GpuPrimalConfig,
) -> Option<RawBatchOutput> {
    let ctx = get_context()?;

    let upload_timer = Timer::start();
    let packed = pack_device_inputs(model, lp_hint, config);
    let bufs = allocate_device_buffers(ctx, model, &packed, config.trajectories)?;
    let upload_s = upload_timer.elapsed_s();

    let kernel_timer = Timer::start();
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fj_compute_encoder"),
        });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("fj_compute_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ctx.pipeline);
        pass.set_bind_group(0, &bufs.bind_group, &[]);
        let workgroups = config.trajectories.div_ceil(WORKGROUP_SIZE);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }
    ctx.queue.submit(Some(encoder.finish()));
    ctx.device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
    let kernel_s = kernel_timer.elapsed_s();

    let readback_timer = Timer::start();
    let summaries = readback_summaries(ctx, &bufs, config.trajectories)?;
    let winning_tids = select_winning_tids(&summaries, MAX_CANDIDATE_READBACK);
    let candidates = readback_winning_candidates(
        ctx,
        &bufs,
        model.num_cols,
        config.trajectories,
        &summaries,
        &winning_tids,
    )?;
    let readback_s = readback_timer.elapsed_s();

    Some(RawBatchOutput {
        adapter_name: ctx.adapter_name.clone(),
        backend_used: GpuBackend::MetalGpu,
        summaries,
        candidates,
        upload_s,
        kernel_s,
        readback_s,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::run_batched_primal_search;
    use crate::gpu::tests::{identity_map, synthetic_binary_mip};
    use crate::lp::{LpProblem, ScaledLpModel};
    use crate::search::heuristics::verify_original_solution;

    #[test]
    fn metal_gpu_kernel_verifies_and_matches_cpu_reference_parity() {
        let prob = synthetic_binary_mip();
        let map = identity_map(&prob);
        let lp = LpProblem::from_mip(&prob, None, None);
        let scaled = ScaledLpModel::from_lp(&lp);

        let gpu_cfg = GpuPrimalConfig {
            trajectories: 32,
            steps: 64,
            seed: 42,
            backend: GpuBackend::MetalGpu,
        };
        let cpu_cfg = GpuPrimalConfig {
            backend: GpuBackend::CpuReference,
            ..gpu_cfg
        };

        let gpu_out = run_batched_primal_search(&prob, &prob, &map, scaled.clone(), None, gpu_cfg);
        let cpu_out = run_batched_primal_search(&prob, &prob, &map, scaled, None, cpu_cfg);

        assert_ne!(gpu_out.report.adapter_name, "");
        if get_context().is_some() {
            assert_eq!(
                gpu_out.report.backend_used,
                GpuBackend::MetalGpu,
                "expected real GPU execution when adapter is present ({})",
                gpu_out.report.adapter_name
            );
        }

        assert!(gpu_out.report.feasible_trajectories > 0);
        assert!(gpu_out.report.verified_incumbents > 0);
        assert_eq!(
            gpu_out.report.feasible_trajectories, cpu_out.report.feasible_trajectories,
            "GPU and CPU reference feasible trajectory counts should match"
        );

        assert!(gpu_out.best_solution.is_some());
        assert!(cpu_out.best_solution.is_some());
        if let (Some((gpu_obj, gpu_vals)), Some((cpu_obj, _))) =
            (gpu_out.best_solution, cpu_out.best_solution)
        {
            assert_eq!(verify_original_solution(&prob, &gpu_vals), Some(gpu_obj));
            assert!(
                (gpu_obj - 6.0).abs() <= 1e-6,
                "expected optimal obj 6.0 on GPU, got {gpu_obj}"
            );
            assert!(
                (gpu_obj - cpu_obj).abs() <= 1e-6,
                "GPU obj {gpu_obj} differed from CPU reference obj {cpu_obj}"
            );
        }
    }

    #[test]
    fn metal_gpu_matches_cpu_reference_on_equality_assignment_portfolio() {
        let prob = crate::gpu::tests::synthetic_assignment_mip();
        let map = identity_map(&prob);
        let lp = LpProblem::from_mip(&prob, None, None);
        let scaled = ScaledLpModel::from_lp(&lp);

        let gpu_cfg = GpuPrimalConfig {
            trajectories: 64,
            steps: 128,
            seed: 42,
            backend: GpuBackend::MetalGpu,
        };
        let cpu_cfg = GpuPrimalConfig {
            backend: GpuBackend::CpuReference,
            ..gpu_cfg
        };
        let gpu_out = run_batched_primal_search(&prob, &prob, &map, scaled.clone(), None, gpu_cfg);
        let cpu_out = run_batched_primal_search(&prob, &prob, &map, scaled, None, cpu_cfg);

        assert_eq!(
            gpu_out.report.feasible_trajectories, cpu_out.report.feasible_trajectories,
            "GPU and CPU feasible counts should match on 4-role assignment portfolio"
        );
        assert_eq!(
            gpu_out.report.distinct_verified_solutions, cpu_out.report.distinct_verified_solutions,
            "GPU and CPU distinct verified solution counts should match"
        );
        assert!(gpu_out.best_solution.is_some());
        if let (Some((gpu_obj, gpu_vals)), Some((cpu_obj, _))) =
            (gpu_out.best_solution, cpu_out.best_solution)
        {
            assert_eq!(verify_original_solution(&prob, &gpu_vals), Some(gpu_obj));
            assert!((gpu_obj - 6.0).abs() <= 1e-6, "expected 6.0, got {gpu_obj}");
            assert!((gpu_obj - cpu_obj).abs() <= 1e-6);
        }
    }
}
