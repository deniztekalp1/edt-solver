//! Deterministic single-threaded CPU reference implementation of batched multi-trajectory
//! objective-guided Feasibility Jump (exact parity with `fj_kernel.wgsl`).

use crate::budget::Timer;
use crate::gpu::cpu_ops::{
    RoleParams, clamp_to_col_bounds_f32, improving_bound_step, init_var_val_f32,
    max_feasible_polish_val, propose_repair_val, rng_next_u32, role_params, row_viol_f32,
    traj_role_and_mode, xorshift_jitter, xorshift32,
};
use crate::gpu::{
    BatchedPrimalModel, GpuBackend, GpuPrimalConfig, MAX_CANDIDATE_READBACK, NO_BOUND_LO_CHECK,
    RawBatchOutput, TrajectorySummary, select_winning_tids,
};

const MAX_CANDS: usize = 32;
const NO_COL: u32 = u32::MAX;
const RESTART_STAGNANT_STEPS: u32 = 32;
const POLISH_KICK_MISSES: u32 = 4;
const KICK_VARS: usize = 12;

pub(crate) fn run_cpu_reference_batch(
    model: &BatchedPrimalModel,
    lp_hint: Option<&[f32]>,
    config: GpuPrimalConfig,
    adapter_label: &str,
) -> RawBatchOutput {
    let kernel_timer = Timer::start();
    let t_count = config.trajectories;
    let mut summaries = Vec::with_capacity(t_count as usize);
    let mut best_vecs = Vec::with_capacity(t_count as usize);
    for tid in 0..t_count {
        let (summary, best_x) = run_cpu_trajectory(model, lp_hint, config, tid);
        summaries.push(summary);
        best_vecs.push(best_x);
    }
    let kernel_s = kernel_timer.elapsed_s();

    let readback_timer = Timer::start();
    let winning_tids = select_winning_tids(&summaries, MAX_CANDIDATE_READBACK);
    let candidates = winning_tids
        .into_iter()
        .map(|tid| (tid, best_vecs[tid as usize].clone()))
        .collect();
    let readback_s = readback_timer.elapsed_s();

    RawBatchOutput {
        adapter_name: adapter_label.to_string(),
        backend_used: GpuBackend::CpuReference,
        summaries,
        candidates,
        upload_s: 0.0,
        kernel_s,
        readback_s,
    }
}

struct CpuTrajState {
    x: Vec<f32>,
    best_x: Vec<f32>,
    act: Vec<f32>,
    weights: Vec<f32>,
    tabu_ring: [u32; 8],
    tabu_head: usize,
    viol_cache: [usize; 16],
    viol_cache_len: usize,
    viol_cache_cur: usize,
    rng: u32,
    role: u32,
    init_mode: u32,
    restart_epoch: u32,
    stagnant_steps: u32,
    polish_misses: u32,
    cur_obj: f32,
    viol_count: u32,
    viol_sum: f32,
    best_viol_count: u32,
    best_viol_sum: f32,
    best_obj: f32,
    has_snapshot: bool,
    x_is_best: bool,
    row_cursor: usize,
    col_cursor: usize,
}

fn run_cpu_trajectory(
    model: &BatchedPrimalModel,
    lp_hint: Option<&[f32]>,
    config: GpuPrimalConfig,
    tid: u32,
) -> (TrajectorySummary, Vec<f32>) {
    let mut st = init_cpu_trajectory(model, lp_hint, config, tid);
    let (n, m) = (model.num_cols as usize, model.num_rows as usize);
    let (seed_lo, seed_hi) = (config.seed as u32, (config.seed >> 32) as u32);

    for step in 0..config.steps {
        let mut step_rng = xorshift32(
            seed_lo
                ^ seed_hi.wrapping_mul(0x9e37_79b9)
                ^ tid.wrapping_add(1).wrapping_mul(0x85eb_ca6b)
                ^ step.wrapping_add(1).wrapping_mul(0xc2b2_ae35),
        );
        if st.role == 3
            && st.stagnant_steps >= RESTART_STAGNANT_STEPS
            && n > 0
            && step + 6 < config.steps
        {
            cpu_periodic_restart(model, lp_hint, &mut st, &mut step_rng);
            continue;
        }
        let rp = role_params(st.role, st.best_viol_count == 0);
        let (move_opt, is_polish) = if st.viol_count > 0 && m > 0 {
            (cpu_repair_step(model, &mut st, rp, &mut step_rng), false)
        } else if !model.obj_cols.is_empty() {
            cpu_polish_or_kick_step(model, &mut st, rp, step, config.steps, &mut step_rng)
        } else {
            (None, false)
        };
        if let Some((j, new_val)) = move_opt {
            apply_cpu_move(model, &mut st, j, new_val, is_polish);
        } else {
            st.stagnant_steps = st.stagnant_steps.saturating_add(1);
        }
    }

    let use_best_buf = !st.x_is_best && st.has_snapshot;
    let chosen_vec = if use_best_buf { st.best_x } else { st.x };
    let summary = TrajectorySummary {
        tid,
        best_viol_count: st.best_viol_count,
        best_viol_sum: st.best_viol_sum,
        best_obj: st.best_obj,
        final_viol_count: st.viol_count,
        has_snapshot: use_best_buf,
    };
    (summary, chosen_vec)
}

fn init_cpu_trajectory(
    model: &BatchedPrimalModel,
    lp_hint: Option<&[f32]>,
    config: GpuPrimalConfig,
    tid: u32,
) -> CpuTrajState {
    let (n, m) = (model.num_cols as usize, model.num_rows as usize);
    let mut rng = (config.seed as u32)
        ^ ((config.seed >> 32) as u32).wrapping_mul(0x9e37_79b9)
        ^ tid.wrapping_add(1).wrapping_mul(0x85eb_ca6b);
    let _ = (rng_next_u32(&mut rng), rng_next_u32(&mut rng));

    let (role, init_mode) = traj_role_and_mode(tid, config.trajectories);
    let mut x = Vec::with_capacity(n);
    let mut cur_obj = 0.0_f32;
    for j in 0..n {
        let hint = lp_hint.and_then(|h| h.get(j).copied());
        let xj = init_var_val_f32(model, j, hint, init_mode, &mut rng);
        x.push(xj);
        cur_obj += model.obj[j] * xj;
    }

    let row_cursor = if m > 0 {
        (rng_next_u32(&mut rng) as usize) % m
    } else {
        0
    };
    let n_obj = model.obj_cols.len();
    let col_cursor = if n_obj > 0 {
        (rng_next_u32(&mut rng) as usize) % n_obj
    } else {
        0
    };

    let (mut act, mut viol_count, mut viol_sum) = (Vec::with_capacity(m), 0_u32, 0.0_f32);
    let (mut viol_cache, mut viol_cache_len) = ([0_usize; 16], 0_usize);
    for r in 0..m {
        let mut a_r = 0.0_f32;
        for p in (model.row_starts[r] as usize)..(model.row_starts[r + 1] as usize) {
            a_r += model.row_vals[p] * x[model.row_cols[p] as usize];
        }
        act.push(a_r);
        let v = row_viol_f32(a_r, model.row_lhs[r], model.row_rhs[r]);
        if v > 0.0 {
            viol_count += 1;
            viol_sum += v;
            if viol_cache_len < 16 && r >= row_cursor {
                viol_cache[viol_cache_len] = r;
                viol_cache_len += 1;
            }
        }
    }

    CpuTrajState {
        x,
        best_x: vec![0.0_f32; n],
        act,
        weights: vec![1.0_f32; m],
        tabu_ring: [NO_COL; 8],
        tabu_head: 0,
        viol_cache,
        viol_cache_len,
        viol_cache_cur: 0,
        rng,
        role,
        init_mode,
        restart_epoch: 0,
        stagnant_steps: 0,
        polish_misses: 0,
        cur_obj,
        viol_count,
        viol_sum,
        best_viol_count: viol_count,
        best_viol_sum: viol_sum,
        best_obj: cur_obj,
        has_snapshot: false,
        x_is_best: viol_count == 0,
        row_cursor,
        col_cursor,
    }
}

fn snapshot_if_best(st: &mut CpuTrajState) {
    if st.x_is_best {
        st.best_x.copy_from_slice(&st.x);
        st.has_snapshot = true;
        st.x_is_best = false;
    }
}

fn cpu_periodic_restart(
    model: &BatchedPrimalModel,
    lp_hint: Option<&[f32]>,
    st: &mut CpuTrajState,
    step_rng: &mut u32,
) {
    snapshot_if_best(st);
    st.restart_epoch = st.restart_epoch.wrapping_add(1);
    st.stagnant_steps = 0;
    st.polish_misses = 0;
    st.tabu_ring = [NO_COL; 8];
    st.tabu_head = 0;

    let n = model.num_cols as usize;
    let restart_mode = (st.init_mode + st.restart_epoch) & 7;
    let kick_n = n.min(KICK_VARS);
    let kick_stride = (n / kick_n).max(1);
    *step_rng = xorshift32(*step_rng);
    let kick_off = (*step_rng as usize) % n;

    for k in 0..kick_n {
        let j = (kick_off + k * kick_stride) % n;
        let hint = lp_hint.and_then(|h| h.get(j).copied());
        let new_val = init_var_val_f32(model, j, hint, restart_mode, &mut st.rng);
        let dx = new_val - st.x[j];
        if dx.abs() > 1.0e-6_f32 {
            st.x[j] = new_val;
            st.cur_obj += model.obj[j] * dx;
            update_col_activities(model, st, j, dx, true);
        }
    }
    record_best_state(st);
}

fn next_violated_row(model: &BatchedPrimalModel, st: &mut CpuTrajState) -> Option<usize> {
    let m = model.num_rows as usize;
    while st.viol_cache_len > 0 {
        let idx = st.viol_cache_cur % st.viol_cache_len;
        let r = st.viol_cache[idx];
        if row_viol_f32(st.act[r], model.row_lhs[r], model.row_rhs[r]) > 0.0 {
            st.viol_cache_cur = (idx + 1) % st.viol_cache_len;
            return Some(r);
        }
        st.viol_cache_len -= 1;
        st.viol_cache[idx] = st.viol_cache[st.viol_cache_len];
    }

    let scan_limit = m.min(2048);
    for scan in 0..scan_limit {
        let r = (st.row_cursor + scan) % m;
        if row_viol_f32(st.act[r], model.row_lhs[r], model.row_rhs[r]) > 0.0 {
            st.viol_cache[st.viol_cache_len] = r;
            st.viol_cache_len += 1;
            if st.viol_cache_len >= 16 {
                st.row_cursor = (r + 1) % m;
                break;
            }
        }
    }
    if st.viol_cache_len > 0 {
        st.viol_cache_cur = 1 % st.viol_cache_len;
        Some(st.viol_cache[0])
    } else if scan_limit < m {
        st.row_cursor = (st.row_cursor + scan_limit) % m;
        None
    } else {
        st.viol_count = 0;
        st.viol_sum = 0.0;
        None
    }
}

fn cpu_repair_step(
    model: &BatchedPrimalModel,
    st: &mut CpuTrajState,
    rp: RoleParams,
    step_rng: &mut u32,
) -> Option<(usize, f32)> {
    let r = next_violated_row(model, st)?;
    let (act_t, lhs_t, rhs_t) = (st.act[r], model.row_lhs[r], model.row_rhs[r]);
    let is_low = lhs_t > NO_BOUND_LO_CHECK && act_t < lhs_t;
    let need = if is_low { lhs_t - act_t } else { rhs_t - act_t };

    let (r_start, r_end) = (
        model.row_starts[r] as usize,
        model.row_starts[r + 1] as usize,
    );
    let r_len = r_end - r_start;
    let sample_n = r_len.min(MAX_CANDS);
    let (offset, stride) = if r_len > MAX_CANDS {
        (
            (rng_next_u32(&mut st.rng) as usize) % r_len,
            (r_len / MAX_CANDS).max(1),
        )
    } else {
        (0, 1)
    };

    let mut best: Option<(usize, f32, f32)> = None;
    let mut fallback: Option<(usize, f32, f32)> = None;
    for k in 0..sample_n {
        let pos = r_start + ((offset + k * stride) % r_len);
        let j = model.row_cols[pos] as usize;
        let Some(cand_x) = propose_repair_val(model, st.x[j], j, model.row_vals[pos], is_low, need)
        else {
            continue;
        };
        let (base_score, dv) = eval_move_score(model, st, j, cand_x - st.x[j], rp.obj_weight);
        let jitter = if rp.noise_amp > 0.0 {
            xorshift_jitter(step_rng) * rp.noise_amp
        } else {
            0.0_f32
        };
        let score = base_score + jitter;
        let next_vc = i64::from(st.viol_count) + i64::from(dv);
        let aspires = next_vc <= 0 || next_vc < i64::from(st.best_viol_count);
        let is_tabu = st.tabu_ring.contains(&(j as u32)) && !aspires;

        if !is_tabu && best.is_none_or(|(_, _, bs)| score < bs) {
            best = Some((j, cand_x, score));
        }
        if fallback.is_none_or(|(_, _, fs)| score < fs) {
            fallback = Some((j, cand_x, score));
        }
    }

    if let Some((j, v, s)) = best
        && s < -1.0e-7_f32
    {
        return Some((j, v));
    }
    st.weights[r] = (st.weights[r] + rp.weight_step).min(1000.0_f32);
    best.or(fallback).map(|(j, v, _)| (j, v))
}

fn eval_move_score(
    model: &BatchedPrimalModel,
    st: &CpuTrajState,
    j: usize,
    dx: f32,
    obj_weight: f32,
) -> (f32, i32) {
    let (mut delta_score, mut delta_vcount) = (0.0_f32, 0_i32);
    for cp in (model.col_starts[j] as usize)..(model.col_starts[j + 1] as usize) {
        let r2 = model.col_rows[cp] as usize;
        let old_a = st.act[r2];
        let new_a = old_a + model.col_vals[cp] * dx;
        let ov = row_viol_f32(old_a, model.row_lhs[r2], model.row_rhs[r2]);
        let nv = row_viol_f32(new_a, model.row_lhs[r2], model.row_rhs[r2]);
        delta_score += st.weights[r2] * (nv - ov);
        if ov > 0.0 && nv == 0.0 {
            delta_vcount -= 1;
        } else if ov == 0.0 && nv > 0.0 {
            delta_vcount += 1;
        }
    }
    let norm_dobj = ((model.obj[j] * dx) * model.inv_obj_scale).clamp(-20.0_f32, 20.0_f32);
    (delta_score + obj_weight * norm_dobj, delta_vcount)
}

fn cpu_polish_or_kick_step(
    model: &BatchedPrimalModel,
    st: &mut CpuTrajState,
    rp: RoleParams,
    step: u32,
    num_steps: u32,
    step_rng: &mut u32,
) -> (Option<(usize, f32)>, bool) {
    let n_obj = model.obj_cols.len();
    let sample_n = n_obj.min(MAX_CANDS);
    let mut best_delta_obj = -1.0e-7_f32;
    let mut chosen: Option<(usize, f32)> = None;
    let mut kick: Option<(usize, f32, f32)> = None;

    for k in 0..sample_n {
        let j = model.obj_cols[(st.col_cursor + k) % n_obj] as usize;
        let old_x = st.x[j];
        let Some((dir, bound_step)) = improving_bound_step(model, j, old_x) else {
            continue;
        };
        if let Some(cand_x) = max_feasible_polish_val(model, old_x, &st.act, j, dir, bound_step) {
            let delta_obj = model.obj[j] * (cand_x - old_x);
            if delta_obj < best_delta_obj {
                best_delta_obj = delta_obj;
                chosen = Some((j, cand_x));
            }
        } else if st.role != 0 && !st.tabu_ring.contains(&(j as u32)) {
            let (lb, ub) = (model.col_lb[j], model.col_ub[j]);
            let kv = match model.is_bin[j] {
                1 => {
                    if dir < 0.0_f32 {
                        0.0_f32
                    } else {
                        1.0_f32
                    }
                }
                2 => clamp_to_col_bounds_f32(old_x + dir, lb, ub),
                _ => clamp_to_col_bounds_f32(old_x + dir * bound_step.min(1.0_f32), lb, ub),
            };
            let kdx = kv - old_x;
            if kdx.abs() > 1.0e-6_f32 {
                let deg = (model.col_starts[j + 1] - model.col_starts[j]) as f32;
                let imp = ((model.obj[j] * kdx).abs() * model.inv_obj_scale).min(20.0_f32);
                let k_noise = if rp.noise_amp > 0.0 {
                    xorshift_jitter(step_rng) * 0.5_f32
                } else {
                    0.0_f32
                };
                let k_score = deg - 2.0_f32 * imp + k_noise;
                if kick.is_none_or(|(_, _, ks)| k_score < ks) {
                    kick = Some((j, kv, k_score));
                }
            }
        }
    }
    st.col_cursor = (st.col_cursor + sample_n) % n_obj;

    if chosen.is_some() {
        st.polish_misses = 0;
        (chosen, true)
    } else {
        st.polish_misses = st.polish_misses.saturating_add(1);
        if st.role != 0 && st.polish_misses >= POLISH_KICK_MISSES && step + 4 < num_steps {
            st.polish_misses = 0;
            (kick.map(|(j, v, _)| (j, v)), false)
        } else {
            (None, false)
        }
    }
}

fn update_col_activities(
    model: &BatchedPrimalModel,
    st: &mut CpuTrajState,
    j: usize,
    dx: f32,
    decay_weights: bool,
) {
    for cp in (model.col_starts[j] as usize)..(model.col_starts[j + 1] as usize) {
        let r2 = model.col_rows[cp] as usize;
        let old_a = st.act[r2];
        let new_a = old_a + model.col_vals[cp] * dx;
        st.act[r2] = new_a;
        if decay_weights {
            st.weights[r2] = (st.weights[r2] * 0.5_f32).max(1.0_f32);
        }
        let ov = row_viol_f32(old_a, model.row_lhs[r2], model.row_rhs[r2]);
        let nv = row_viol_f32(new_a, model.row_lhs[r2], model.row_rhs[r2]);
        if ov > 0.0 && nv == 0.0 {
            st.viol_count = st.viol_count.saturating_sub(1);
        } else if ov == 0.0 && nv > 0.0 {
            st.viol_count += 1;
            if st.viol_cache_len < 16 {
                st.viol_cache[st.viol_cache_len] = r2;
                st.viol_cache_len += 1;
            }
        }
        st.viol_sum = (st.viol_sum + (nv - ov)).max(0.0_f32);
    }
}

fn record_best_state(st: &mut CpuTrajState) {
    let mut improved = false;
    if st.viol_count == 0 {
        if st.best_viol_count > 0 || st.cur_obj < st.best_obj - 1.0e-7_f32 {
            st.best_viol_count = 0;
            st.best_viol_sum = 0.0;
            st.best_obj = st.cur_obj;
            st.x_is_best = true;
            improved = true;
        }
    } else if st.viol_count < st.best_viol_count
        || (st.viol_count == st.best_viol_count && st.viol_sum < st.best_viol_sum - 1.0e-5_f32)
    {
        st.best_viol_count = st.viol_count;
        st.best_viol_sum = st.viol_sum;
        st.best_obj = st.cur_obj;
        improved = true;
    }
    st.stagnant_steps = if improved {
        0
    } else {
        st.stagnant_steps.saturating_add(1)
    };
}

fn apply_cpu_move(
    model: &BatchedPrimalModel,
    st: &mut CpuTrajState,
    j: usize,
    new_val: f32,
    is_polish: bool,
) {
    if !is_polish {
        snapshot_if_best(st);
    }
    let dx = new_val - st.x[j];
    st.x[j] = new_val;
    st.tabu_ring[st.tabu_head] = j as u32;
    st.tabu_head = (st.tabu_head + 1) & 7;
    st.cur_obj += model.obj[j] * dx;
    update_col_activities(model, st, j, dx, false);
    record_best_state(st);
}
