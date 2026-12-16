//! Low-level scalar PRNG, initialization, violation, and move-proposal helpers for `cpu_fj`.
//!
//! Mirrors the exact `u32` and `f32` operations in `fj_kernel.wgsl`.

use crate::gpu::{BatchedPrimalModel, FEAS_TOL_F32, NO_BOUND_HI_CHECK, NO_BOUND_LO_CHECK};

#[derive(Clone, Copy)]
pub(crate) struct RoleParams {
    pub(crate) obj_weight: f32,
    pub(crate) weight_step: f32,
    pub(crate) noise_amp: f32,
}

#[inline]
pub(crate) const fn role_params(role: u32, found_feas: bool) -> RoleParams {
    let (obj_weight, weight_step, noise_amp) = match role {
        0 => (1.0e-4, 2.0, 0.0),
        1 => (if found_feas { 0.25 } else { 0.06 }, 1.0, 0.0),
        2 => (if found_feas { 0.10 } else { 0.02 }, 4.0, 0.06),
        _ => (if found_feas { 0.15 } else { 0.04 }, 1.5, 0.02),
    };
    RoleParams {
        obj_weight,
        weight_step,
        noise_amp,
    }
}

/// Assigns trajectory role `(0..4)` and initialization mode `(0..8)` contiguously per
/// 32-thread Apple M2 `SIMDgroup` when `num_trajectories >= 128` to avoid lane divergence.
#[inline]
pub(crate) const fn traj_role_and_mode(tid: u32, num_trajectories: u32) -> (u32, u32) {
    let denom = if num_trajectories > 0 {
        num_trajectories
    } else {
        1
    };
    let role = (tid * 4) / denom;
    let role_start = (role * denom) / 4;
    let role_len = (((role + 1) * denom) / 4).saturating_sub(role_start);
    let local_tid = tid.saturating_sub(role_start);
    let mode = match (local_tid * 8).checked_div(role_len) {
        Some(m) => m,
        None => tid & 7,
    };
    (role & 3, mode & 7)
}

#[inline]
pub(crate) fn rng_next_u32(state: &mut u32) -> u32 {
    let s = state.wrapping_add(0x9e37_79b9);
    *state = s;
    let mut z = (s ^ (s >> 16)).wrapping_mul(0x85eb_ca6b);
    z = (z ^ (z >> 13)).wrapping_mul(0xc2b2_ae35);
    z ^ (z >> 16)
}

#[inline]
pub(crate) fn rng_f32(state: &mut u32) -> f32 {
    (rng_next_u32(state) >> 8) as f32 * (1.0_f32 / 16_777_216.0_f32)
}

#[inline]
pub(crate) const fn xorshift32(mut x: u32) -> u32 {
    if x == 0 {
        x = 0x9e37_79b9;
    }
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    x
}

#[inline]
pub(crate) fn xorshift_jitter(state: &mut u32) -> f32 {
    *state = xorshift32(*state);
    (*state >> 8) as f32 * (1.0_f32 / 16_777_216.0_f32) - 0.5_f32
}

#[inline]
pub(crate) fn row_viol_f32(act: f32, lhs: f32, rhs: f32) -> f32 {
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
pub(crate) fn clamp_to_col_bounds_f32(mut v: f32, lb: f32, ub: f32) -> f32 {
    if lb > NO_BOUND_LO_CHECK && v < lb {
        v = lb;
    }
    if ub < NO_BOUND_HI_CHECK && v > ub {
        v = ub;
    }
    v
}

pub(crate) fn init_var_val_f32(
    model: &BatchedPrimalModel,
    j: usize,
    hint: Option<f32>,
    mode: u32,
    rng: &mut u32,
) -> f32 {
    let (kind, lb, ub, obj_j) = (
        model.is_bin[j],
        model.col_lb[j],
        model.col_ub[j],
        model.obj[j],
    );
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
            4 => u < 0.10_f32,
            5 => u < 0.25_f32,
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
    let mid = f32::midpoint(lo, hi);
    let mut v = match mode {
        0 => clamp_to_col_bounds_f32(0.0_f32, lb, ub),
        1 => {
            if obj_j < 0.0_f32 {
                hi
            } else {
                lo
            }
        }
        2 => hint.map_or_else(
            || clamp_to_col_bounds_f32(0.0_f32, lb, ub),
            |h| clamp_to_col_bounds_f32(h, lb, ub),
        ),
        3 => hint.map_or(lo, |h| clamp_to_col_bounds_f32(h, lb, ub)),
        4 => {
            if kind == 2 {
                lo + rng_f32(rng) * (hi - lo).min(4.0_f32)
            } else {
                clamp_to_col_bounds_f32(0.0_f32, lb, ub)
            }
        }
        5 => lo + rng_f32(rng) * (hi - lo).min(10.0_f32),
        6 => mid,
        _ => lo + rng_f32(rng) * (hi - lo).min(25.0_f32),
    };
    if kind == 2 {
        v = clamp_to_col_bounds_f32((v + 0.5_f32).floor(), lb, ub);
    }
    v
}

pub(crate) fn propose_repair_val(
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
        let prod = a_t * (cand_x - old_x);
        return (!((is_low && prod <= 0.0_f32) || (!is_low && prod >= 0.0_f32))).then_some(cand_x);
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

pub(crate) fn improving_bound_step(
    model: &BatchedPrimalModel,
    j: usize,
    old_x: f32,
) -> Option<(f32, f32)> {
    let (kind, obj_j) = (model.is_bin[j], model.obj[j]);
    if kind == 0 || obj_j.abs() <= 1.0e-9_f32 {
        return None;
    }
    let dir = if obj_j > 0.0_f32 { -1.0_f32 } else { 1.0_f32 };
    if kind == 1 {
        return ((dir < 0.0_f32 && old_x > 0.5_f32) || (dir > 0.0_f32 && old_x < 0.5_f32))
            .then_some((dir, 1.0_f32));
    }
    let bound_step = if dir < 0.0_f32 {
        if model.col_lb[j] > NO_BOUND_LO_CHECK {
            old_x - model.col_lb[j]
        } else {
            1.0e6_f32
        }
    } else if model.col_ub[j] < NO_BOUND_HI_CHECK {
        model.col_ub[j] - old_x
    } else {
        1.0e6_f32
    };
    let min_req = if kind == 2 {
        1.0_f32 - 1.0e-5_f32
    } else {
        1.0e-6_f32
    };
    (bound_step >= min_req).then_some((dir, bound_step))
}

pub(crate) fn max_feasible_polish_val(
    model: &BatchedPrimalModel,
    x_j: f32,
    act: &[f32],
    j: usize,
    dir: f32,
    bound_step: f32,
) -> Option<f32> {
    let kind = model.is_bin[j];
    let (c_start, c_end) = (
        model.col_starts[j] as usize,
        model.col_starts[j + 1] as usize,
    );
    let mut max_step = bound_step;
    for cp in c_start..c_end {
        let r2 = model.col_rows[cp] as usize;
        let slope = model.col_vals[cp] * dir;
        let old_a = act[r2];
        if slope > 1.0e-9_f32 && model.row_rhs[r2] < NO_BOUND_HI_CHECK {
            max_step = max_step.min((model.row_rhs[r2] - old_a).max(0.0_f32) / slope);
        } else if slope < -1.0e-9_f32 && model.row_lhs[r2] > NO_BOUND_LO_CHECK {
            max_step = max_step.min((old_a - model.row_lhs[r2]).max(0.0_f32) / (-slope));
        }
        if max_step <= 1.0e-6_f32 {
            return None;
        }
    }
    let (lb, ub) = (model.col_lb[j], model.col_ub[j]);
    let cand_x = match kind {
        1 => {
            if max_step < 1.0_f32 - 1.0e-5_f32 {
                return None;
            }
            if dir < 0.0_f32 { 0.0_f32 } else { 1.0_f32 }
        }
        2 => {
            let step_i = (max_step + 1.0e-5_f32).floor();
            if step_i < 1.0_f32 {
                return None;
            }
            clamp_to_col_bounds_f32(x_j + dir * step_i, lb, ub)
        }
        _ => clamp_to_col_bounds_f32(x_j + dir * (max_step * 0.99999_f32), lb, ub),
    };
    let dx = cand_x - x_j;
    if dx.abs() <= 1.0e-6_f32 {
        return None;
    }
    for cp in c_start..c_end {
        let r2 = model.col_rows[cp] as usize;
        if row_viol_f32(
            act[r2] + model.col_vals[cp] * dx,
            model.row_lhs[r2],
            model.row_rhs[r2],
        ) > 0.0
        {
            return None;
        }
    }
    Some(cand_x)
}
