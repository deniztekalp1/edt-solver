//! Deterministic single-threaded CPU reference implementation of batched Feasibility Jump.
//!
//! Executes the exact same `u32` PRNG, `f32` violation arithmetic, candidate sampling,
//! Lagrangian weight updates, and tabu escape rule as `fj_kernel.wgsl` so unit tests
//! can assert direct parity between the CPU reference and the Metal GPU compute shader.

use crate::budget::Timer;
use crate::gpu::{
    BatchedPrimalModel, FEAS_TOL_F32, GpuBackend, GpuPrimalConfig, MAX_CANDIDATE_READBACK,
    NO_BOUND_HI_CHECK, NO_BOUND_LO_CHECK, RawBatchOutput, TrajectorySummary, select_winning_tids,
};

const MAX_CANDS: usize = 32;
const NO_COL: u32 = u32::MAX;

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
    cur_obj: f32,
    viol_count: u32,
    viol_sum: f32,
    best_viol_count: u32,
    best_viol_sum: f32,
    best_obj: f32,
    has_snapshot: bool,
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
    let n = model.num_cols as usize;
    let m = model.num_rows as usize;

    for _step in 0..config.steps {
        let move_opt = if st.viol_count > 0 && m > 0 {
            cpu_repair_step(model, &mut st)
        } else if n > 0 {
            cpu_polish_step(model, &mut st)
        } else {
            None
        };
        if let Some((j, new_val)) = move_opt {
            apply_cpu_move(model, &mut st, j, new_val);
        }
    }

    if !st.has_snapshot {
        st.best_x.copy_from_slice(&st.x);
    }

    let summary = TrajectorySummary {
        tid,
        best_viol_count: st.best_viol_count,
        best_viol_sum: st.best_viol_sum,
        best_obj: st.best_obj,
        final_viol_count: st.viol_count,
        has_snapshot: st.has_snapshot,
    };
    (summary, st.best_x)
}

fn init_cpu_trajectory(
    model: &BatchedPrimalModel,
    lp_hint: Option<&[f32]>,
    config: GpuPrimalConfig,
    tid: u32,
) -> CpuTrajState {
    let n = model.num_cols as usize;
    let m = model.num_rows as usize;
    let seed_lo = config.seed as u32;
    let seed_hi = (config.seed >> 32) as u32;
    let mut rng =
        seed_lo ^ seed_hi.wrapping_mul(0x9e37_79b9) ^ tid.wrapping_add(1).wrapping_mul(0x85eb_ca6b);
    let _ = rng_next_u32(&mut rng);
    let _ = rng_next_u32(&mut rng);

    let mode = (tid * 8) / config.trajectories.max(1);
    let mut x = Vec::with_capacity(n);
    let mut cur_obj = 0.0_f32;
    for j in 0..n {
        let hint = lp_hint.and_then(|h| h.get(j).copied());
        let xj = init_var_val_f32(
            model.is_bin[j],
            model.col_lb[j],
            model.col_ub[j],
            model.obj[j],
            hint,
            mode,
            &mut rng,
        );
        x.push(xj);
        cur_obj += model.obj[j] * xj;
    }

    let row_cursor = if m > 0 {
        (rng_next_u32(&mut rng) as usize) % m
    } else {
        0
    };
    let col_cursor = if n > 0 {
        (rng_next_u32(&mut rng) as usize) % n
    } else {
        0
    };

    let mut act = Vec::with_capacity(m);
    let mut viol_count = 0_u32;
    let mut viol_sum = 0.0_f32;
    let mut viol_cache = [0_usize; 16];
    let mut viol_cache_len = 0_usize;
    for r in 0..m {
        let start = model.row_starts[r] as usize;
        let end = model.row_starts[r + 1] as usize;
        let mut a_r = 0.0_f32;
        for p in start..end {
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

    let has_snapshot = viol_count == 0;
    let best_x = if has_snapshot {
        x.clone()
    } else {
        vec![0.0_f32; n]
    };

    CpuTrajState {
        x,
        best_x,
        act,
        weights: vec![1.0_f32; m],
        tabu_ring: [NO_COL; 8],
        tabu_head: 0,
        viol_cache,
        viol_cache_len,
        viol_cache_cur: 0,
        rng,
        cur_obj,
        viol_count,
        viol_sum,
        best_viol_count: viol_count,
        best_viol_sum: viol_sum,
        best_obj: cur_obj,
        has_snapshot,
        row_cursor,
        col_cursor,
    }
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
        let r = st.viol_cache[0];
        st.viol_cache_cur = 1 % st.viol_cache_len;
        Some(r)
    } else if scan_limit < m {
        st.row_cursor = (st.row_cursor + scan_limit) % m;
        None
    } else {
        st.viol_count = 0;
        st.viol_sum = 0.0;
        None
    }
}

fn cpu_repair_step(model: &BatchedPrimalModel, st: &mut CpuTrajState) -> Option<(usize, f32)> {
    let r = next_violated_row(model, st)?;

    let act_t = st.act[r];
    let lhs_t = model.row_lhs[r];
    let rhs_t = model.row_rhs[r];
    let is_low = lhs_t > NO_BOUND_LO_CHECK && act_t < lhs_t;
    let need = if is_low { lhs_t - act_t } else { rhs_t - act_t };

    let r_start = model.row_starts[r] as usize;
    let r_end = model.row_starts[r + 1] as usize;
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
        let (score, delta_vcount) = eval_move_score(model, st, j, cand_x - st.x[j]);
        let next_vc = i64::from(st.viol_count) + i64::from(delta_vcount);
        let aspires = next_vc <= 0 || next_vc < i64::from(st.best_viol_count);
        let j_u32 = j as u32;
        let in_ring = st.tabu_ring.contains(&j_u32);
        let is_tabu = in_ring && !aspires;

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
    st.weights[r] = (st.weights[r] + 1.0_f32).min(1000.0_f32);
    best.or(fallback).map(|(j, v, _)| (j, v))
}

fn propose_repair_val(
    model: &BatchedPrimalModel,
    old_x: f32,
    j: usize,
    a_t: f32,
    is_low: bool,
    need: f32,
) -> Option<f32> {
    let kind = model.is_bin[j];
    if kind == 0 || a_t.abs() <= 1.0e-9_f32 {
        return None;
    }
    if kind == 1 {
        let cand_x = if old_x > 0.5_f32 { 0.0_f32 } else { 1.0_f32 };
        let dx = cand_x - old_x;
        if (is_low && a_t * dx <= 0.0_f32) || (!is_low && a_t * dx >= 0.0_f32) {
            return None;
        }
        return Some(cand_x);
    }
    let step_raw = need / a_t;
    let mut raw = old_x + step_raw;
    if kind == 2 {
        raw = if step_raw > 0.0_f32 {
            (raw - 1.0e-6_f32).ceil()
        } else {
            (raw + 1.0e-6_f32).floor()
        };
    }
    let cand_x = clamp_to_col_bounds_f32(raw, model.col_lb[j], model.col_ub[j]);
    ((cand_x - old_x).abs() > 1.0e-6_f32).then_some(cand_x)
}

fn eval_move_score(model: &BatchedPrimalModel, st: &CpuTrajState, j: usize, dx: f32) -> (f32, i32) {
    let c_start = model.col_starts[j] as usize;
    let c_end = model.col_starts[j + 1] as usize;
    let mut delta_score = 0.0_f32;
    let mut delta_vcount = 0_i32;
    for cp in c_start..c_end {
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
    let delta_obj = model.obj[j] * dx;
    let score = delta_score + 1.0e-4_f32 * delta_obj.clamp(-100.0_f32, 100.0_f32);
    (score, delta_vcount)
}

fn cpu_polish_step(model: &BatchedPrimalModel, st: &mut CpuTrajState) -> Option<(usize, f32)> {
    let n = model.num_cols as usize;
    let sample_n = n.min(MAX_CANDS);
    let mut best_delta_obj = -1.0e-7_f32;
    let mut chosen = None;

    for k in 0..sample_n {
        let j = (st.col_cursor + k) % n;
        let Some(cand_x) = propose_polish_val(model, st.x[j], j) else {
            continue;
        };
        let dx = cand_x - st.x[j];
        let c_start = model.col_starts[j] as usize;
        let c_end = model.col_starts[j + 1] as usize;
        let mut ok = true;
        for cp in c_start..c_end {
            let r2 = model.col_rows[cp] as usize;
            let new_a = st.act[r2] + model.col_vals[cp] * dx;
            if row_viol_f32(new_a, model.row_lhs[r2], model.row_rhs[r2]) > 0.0 {
                ok = false;
                break;
            }
        }
        if ok {
            let delta_obj = model.obj[j] * dx;
            if delta_obj < best_delta_obj {
                best_delta_obj = delta_obj;
                chosen = Some((j, cand_x));
            }
        }
    }
    st.col_cursor = (st.col_cursor + sample_n) % n;
    chosen
}

fn propose_polish_val(model: &BatchedPrimalModel, old_x: f32, j: usize) -> Option<f32> {
    let kind = model.is_bin[j];
    let obj_j = model.obj[j];
    if kind == 0 || obj_j.abs() <= 1.0e-9_f32 {
        return None;
    }
    let lb = model.col_lb[j];
    let ub = model.col_ub[j];
    let cand_x = if kind == 1 {
        if obj_j > 0.0_f32 && old_x > 0.5_f32 {
            0.0_f32
        } else if obj_j < 0.0_f32 && old_x < 0.5_f32 {
            1.0_f32
        } else {
            return None;
        }
    } else if kind == 2 {
        let next = if obj_j > 0.0_f32 {
            old_x - 1.0_f32
        } else {
            old_x + 1.0_f32
        };
        clamp_to_col_bounds_f32(next, lb, ub)
    } else if obj_j > 0.0_f32 && lb > NO_BOUND_LO_CHECK {
        lb
    } else if obj_j < 0.0_f32 && ub < NO_BOUND_HI_CHECK {
        ub
    } else {
        return None;
    };
    ((cand_x - old_x).abs() > 1.0e-6_f32).then_some(cand_x)
}

fn apply_cpu_move(model: &BatchedPrimalModel, st: &mut CpuTrajState, j: usize, new_val: f32) {
    let dx = new_val - st.x[j];
    st.x[j] = new_val;
    st.tabu_ring[st.tabu_head] = j as u32;
    st.tabu_head = (st.tabu_head + 1) & 7;
    st.cur_obj += model.obj[j] * dx;

    let c_start = model.col_starts[j] as usize;
    let c_end = model.col_starts[j + 1] as usize;
    for cp in c_start..c_end {
        let r2 = model.col_rows[cp] as usize;
        let old_a = st.act[r2];
        let new_a = old_a + model.col_vals[cp] * dx;
        st.act[r2] = new_a;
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

    if st.viol_count == 0 {
        let mut exact_vc = 0_u32;
        let mut exact_vs = 0.0_f32;
        for r in 0..(model.num_rows as usize) {
            let v = row_viol_f32(st.act[r], model.row_lhs[r], model.row_rhs[r]);
            if v > 0.0 {
                exact_vc += 1;
                exact_vs += v;
            }
        }
        st.viol_count = exact_vc;
        st.viol_sum = exact_vs;
    }

    if st.viol_count == 0 {
        if st.best_viol_count > 0 || st.cur_obj < st.best_obj - 1.0e-6_f32 {
            st.best_viol_count = 0;
            st.best_viol_sum = 0.0;
            st.best_obj = st.cur_obj;
            st.best_x.copy_from_slice(&st.x);
            st.has_snapshot = true;
        }
    } else if st.viol_count < st.best_viol_count
        || (st.viol_count == st.best_viol_count && st.viol_sum < st.best_viol_sum - 1.0e-5_f32)
    {
        st.best_viol_count = st.viol_count;
        st.best_viol_sum = st.viol_sum;
        st.best_obj = st.cur_obj;
    }
}

#[inline]
fn rng_next_u32(state: &mut u32) -> u32 {
    let s = state.wrapping_add(0x9e37_79b9);
    *state = s;
    let mut z = s;
    z = (z ^ (z >> 16)).wrapping_mul(0x85eb_ca6b);
    z = (z ^ (z >> 13)).wrapping_mul(0xc2b2_ae35);
    z ^ (z >> 16)
}

#[inline]
fn rng_f32(state: &mut u32) -> f32 {
    (rng_next_u32(state) >> 8) as f32 * (1.0_f32 / 16_777_216.0_f32)
}

#[inline]
fn row_viol_f32(act: f32, lhs: f32, rhs: f32) -> f32 {
    let mut v = 0.0_f32;
    if lhs > NO_BOUND_LO_CHECK && act < lhs {
        v = v.max(lhs - act);
    }
    if rhs < NO_BOUND_HI_CHECK && act > rhs {
        v = v.max(act - rhs);
    }
    if v <= FEAS_TOL_F32 { 0.0_f32 } else { v }
}

#[inline]
fn clamp_to_col_bounds_f32(mut v: f32, lb: f32, ub: f32) -> f32 {
    if lb > NO_BOUND_LO_CHECK && v < lb {
        v = lb;
    }
    if ub < NO_BOUND_HI_CHECK && v > ub {
        v = ub;
    }
    v
}

fn init_var_val_f32(
    kind: u32,
    lb: f32,
    ub: f32,
    obj_j: f32,
    hint: Option<f32>,
    mode: u32,
    rng: &mut u32,
) -> f32 {
    if kind == 0 {
        return clamp_to_col_bounds_f32(lb, lb, ub);
    }
    if kind == 1 {
        let u = rng_f32(rng);
        let one = match mode {
            0 => false,
            1 => obj_j < 0.0_f32,
            2 => hint.map_or(u < 0.02_f32, |h| h >= 0.5_f32),
            3 => hint.map_or(u < 0.05_f32, |h| u < h.clamp(0.02_f32, 0.98_f32)),
            4 => u < 0.05_f32,
            5 => u < 0.15_f32,
            6 => u < 0.50_f32,
            _ => u < 0.85_f32,
        };
        return if one { 1.0_f32 } else { 0.0_f32 };
    }

    let lo = if lb <= NO_BOUND_LO_CHECK {
        -100.0_f32
    } else {
        lb
    };
    let hi = (if ub >= NO_BOUND_HI_CHECK {
        100.0_f32
    } else {
        ub
    })
    .max(lo);

    let mut v = if let Some(h) = hint
        && (mode == 2 || mode == 3)
    {
        clamp_to_col_bounds_f32(h, lb, ub)
    } else if mode == 1 {
        if obj_j < 0.0_f32 { hi } else { lo }
    } else if kind == 2 && mode >= 4 {
        let span = (hi - lo).min(20.0_f32);
        lo + (rng_f32(rng) * span + 0.5_f32).floor()
    } else {
        clamp_to_col_bounds_f32(0.0_f32, lb, ub)
    };
    if kind == 2 {
        v = clamp_to_col_bounds_f32((v + 0.5_f32).floor(), lb, ub);
    }
    v
}
