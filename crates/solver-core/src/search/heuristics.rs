//! Deterministic primal heuristics (rounding, LP-repair, and fractional/guided diving).
//!
//! Every candidate solution is verified directly against the original unmodified `MipProblem`
//! before being returned, guaranteeing zero infeasible incumbents.

use crate::lp::{Basis, LpConfig, LpProblem, LpStatus, solve_lp_with_basis};
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, RowSense, VarType};
use std::time::Instant;

const INT_TOL: f64 = 1e-6;
const FEAS_TOL: f64 = 1e-6;

/// Verifies a full original-space solution vector against the unmodified `MipProblem`.
///
/// Returns `Some(orig_obj)` if all bounds, integrality constraints, and linear rows pass
/// within MIPLIB tolerances; otherwise returns `None`.
#[must_use]
pub fn verify_original_solution(orig_problem: &MipProblem, values: &[f64]) -> Option<f64> {
    if values.len() != orig_problem.num_vars() {
        return None;
    }

    for (var, &val) in orig_problem.vars.iter().zip(values.iter()) {
        if !val.is_finite() {
            return None;
        }
        if val < var.lb - FEAS_TOL || val > var.ub + FEAS_TOL {
            return None;
        }
        if matches!(var.var_type, VarType::Binary | VarType::Integer)
            && (val - val.round()).abs() > INT_TOL
        {
            return None;
        }
    }

    for row in &orig_problem.rows {
        if row.sense == RowSense::Free {
            continue;
        }
        let mut act = 0.0_f64;
        for (&col, &coeff) in row.cols.iter().zip(row.vals.iter()) {
            act += coeff * values[col.as_usize()];
        }
        if act < row.lhs - FEAS_TOL || act > row.rhs + FEAS_TOL {
            return None;
        }
    }

    let obj = orig_problem.eval_obj(values);
    if obj.is_finite() { Some(obj) } else { None }
}

/// Cleans near-integer values to exact integers and clamps tiny bound noise.
pub fn polish_reduced_solution(reduced: &MipProblem, values: &mut [f64]) {
    for (var, val) in reduced.vars.iter().zip(values.iter_mut()) {
        if matches!(var.var_type, VarType::Binary | VarType::Integer) {
            let r = val.round();
            if (*val - r).abs() <= 1e-5 {
                *val = r;
            }
        }
        if var.lb.is_finite() && *val < var.lb && var.lb - *val <= 1e-6 {
            *val = var.lb;
        }
        if var.ub.is_finite() && *val > var.ub && *val - var.ub <= 1e-6 {
            *val = var.ub;
        }
    }
}

/// Fast rounding heuristic with lock-guided and nearest-integer strategies plus optional LP repair
/// for mixed-integer problems.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn try_rounding_heuristic(
    orig_problem: &MipProblem,
    reduced: &MipProblem,
    map: &PresolveMap,
    lp: &LpProblem,
    lp_primal: &[f64],
    basis: &Basis,
    down_locks: &[u32],
    up_locks: &[u32],
    has_continuous: bool,
    remaining_time_s: f64,
    seed: u64,
    lp_iters_used: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    if remaining_time_s <= 0.005 {
        return None;
    }

    let n = reduced.num_vars();
    let mut best: Option<(f64, Vec<f64>)> = None;

    // Strategy 0: nearest integer; Strategy 1: lock-guided; Strategy 2: floor; Strategy 3: ceil.
    for strategy in 0..4u8 {
        let mut cand = lp_primal.to_vec();
        for j in 0..n {
            if !matches!(reduced.vars[j].var_type, VarType::Binary | VarType::Integer) {
                continue;
            }
            let x = cand[j];
            let frac = (x - x.round()).abs();
            if frac <= INT_TOL {
                cand[j] = x.round().clamp(reduced.vars[j].lb, reduced.vars[j].ub);
                continue;
            }
            let rounded = match strategy {
                0 => x.round(),
                1 => {
                    if up_locks[j] < down_locks[j] {
                        x.ceil()
                    } else if down_locks[j] < up_locks[j] || lp.obj[j] >= 0.0 {
                        x.floor()
                    } else {
                        x.ceil()
                    }
                }
                2 => x.floor(),
                _ => x.ceil(),
            };
            cand[j] = rounded.clamp(reduced.vars[j].lb, reduced.vars[j].ub);
        }

        // Fast direct check without LP solve.
        let orig_cand = map.unmap_solution(&cand);
        if let Some(obj) = verify_original_solution(orig_problem, &orig_cand) {
            update_best_orig(orig_problem.obj_sense, &mut best, obj, orig_cand);
            continue;
        }

        // If the problem has continuous variables, repair continuous vars via one warm-started LP!
        // Strategy 3 (ceil) is especially effective on fixed-charge models (opens all positive setups).
        if has_continuous && remaining_time_s > 0.02 {
            let mut repair_lp = lp.clone();
            for j in 0..n {
                if matches!(reduced.vars[j].var_type, VarType::Binary | VarType::Integer) {
                    repair_lp.col_lb[j] = cand[j];
                    repair_lp.col_ub[j] = cand[j];
                }
            }
            let cfg = LpConfig {
                max_iters: 800,
                time_limit_s: remaining_time_s.min(0.25),
                seed,
                ..LpConfig::default()
            };
            let sol = solve_lp_with_basis(&repair_lp, basis, &cfg);
            *lp_iters_used += sol.iters;
            if sol.status == LpStatus::Optimal {
                let mut repaired = sol.primal;
                polish_reduced_solution(reduced, &mut repaired);
                let orig_rep = map.unmap_solution(&repaired);
                if let Some(obj) = verify_original_solution(orig_problem, &orig_rep) {
                    update_best_orig(orig_problem.obj_sense, &mut best, obj, orig_rep);
                }
            }
        }
    }

    best
}

/// LP-guided fractional/coefficient diving heuristic starting from a warm-started LP solution.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
#[must_use]
pub fn try_diving_heuristic(
    orig_problem: &MipProblem,
    reduced: &MipProblem,
    map: &PresolveMap,
    base_lp: &LpProblem,
    start_primal: &[f64],
    start_basis: &Basis,
    down_locks: &[u32],
    up_locks: &[u32],
    mode: u8,
    max_dive_steps: usize,
    time_budget_s: f64,
    seed: u64,
    lp_iters_used: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    let t0 = Instant::now();
    let n = reduced.num_vars();
    let mut dive_lp = base_lp.clone();
    let mut cur_primal = start_primal.to_vec();
    let mut cur_basis = start_basis.clone();

    let mut fracs: Vec<(usize, f64, f64)> = Vec::new();
    let mut single_var_mode = false;

    for _step in 0..max_dive_steps {
        if t0.elapsed().as_secs_f64() >= time_budget_s {
            return None;
        }

        // Collect all fractional integer variables with mode-specific priority score.
        fracs.clear();
        for j in 0..n {
            if !matches!(reduced.vars[j].var_type, VarType::Binary | VarType::Integer) {
                continue;
            }
            let x = cur_primal[j];
            let fl = x.floor();
            let cl = x.ceil();
            let frac_down = x - fl;
            let frac_up = cl - x;
            let min_frac = frac_down.min(frac_up);
            if min_frac <= INT_TOL {
                continue;
            }

            let (target, score) = match mode {
                0 => {
                    let t = if frac_down <= frac_up { fl } else { cl };
                    (t, min_frac)
                }
                1 => match up_locks[j].cmp(&down_locks[j]) {
                    std::cmp::Ordering::Less => {
                        (cl, frac_up * (1.0 + 0.1 * f64::from(up_locks[j])))
                    }
                    std::cmp::Ordering::Greater => {
                        (fl, frac_down * (1.0 + 0.1 * f64::from(down_locks[j])))
                    }
                    std::cmp::Ordering::Equal => {
                        let t = if frac_down <= frac_up { fl } else { cl };
                        (t, min_frac * 1.5)
                    }
                },
                _ => {
                    if dive_lp.obj[j] > 1e-9 {
                        (fl, frac_down)
                    } else if dive_lp.obj[j] < -1e-9 {
                        (cl, frac_up)
                    } else {
                        let t = if frac_down <= frac_up { fl } else { cl };
                        (t, min_frac + 0.25)
                    }
                }
            };

            let target = target.clamp(dive_lp.col_lb[j], dive_lp.col_ub[j]);
            fracs.push((j, target, score));
        }

        if fracs.is_empty() {
            polish_reduced_solution(reduced, &mut cur_primal);
            let orig_sol = map.unmap_solution(&cur_primal);
            return verify_original_solution(orig_problem, &orig_sol).map(|obj| (obj, orig_sol));
        }

        fracs.sort_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0)));

        // Fix a batch of top fractional candidates on large instances so dives finish quickly.
        let batch_size = if single_var_mode {
            1
        } else {
            (fracs.len() / 12).clamp(1, 16)
        };
        let mut saved_bounds: Vec<(usize, f64, f64)> = Vec::with_capacity(batch_size);
        for &(j, target, _) in fracs.iter().take(batch_size) {
            saved_bounds.push((j, dive_lp.col_lb[j], dive_lp.col_ub[j]));
            dive_lp.col_lb[j] = target;
            dive_lp.col_ub[j] = target;
        }

        let rem = (time_budget_s - t0.elapsed().as_secs_f64()).max(0.001);
        let cfg = LpConfig {
            max_iters: 400,
            time_limit_s: rem,
            seed,
            ..LpConfig::default()
        };
        let sol = solve_lp_with_basis(&dive_lp, &cur_basis, &cfg);
        *lp_iters_used += sol.iters;

        if sol.status == LpStatus::Optimal {
            cur_primal = sol.primal;
            cur_basis = sol.basis;
            single_var_mode = false;
        } else if sol.status == LpStatus::Infeasible {
            // Restore batch bounds.
            for &(j, old_l, old_u) in &saved_bounds {
                dive_lp.col_lb[j] = old_l;
                dive_lp.col_ub[j] = old_u;
            }
            if batch_size > 1 {
                // Retry with single-variable fixing instead of giving up!
                single_var_mode = true;
                continue;
            }
            // Single-step backtrack: try opposite rounding of the single variable.
            let (j, old_lb, old_ub) = saved_bounds[0];
            let best_target = fracs[0].1;
            let alt = if (best_target - cur_primal[j].floor()).abs() < 0.5 {
                cur_primal[j].ceil()
            } else {
                cur_primal[j].floor()
            };
            if alt >= old_lb - 1e-9 && alt <= old_ub + 1e-9 && (alt - best_target).abs() > 0.5 {
                dive_lp.col_lb[j] = alt;
                dive_lp.col_ub[j] = alt;
                let rem2 = (time_budget_s - t0.elapsed().as_secs_f64()).max(0.001);
                let cfg2 = LpConfig {
                    max_iters: 400,
                    time_limit_s: rem2,
                    seed,
                    ..LpConfig::default()
                };
                let sol2 = solve_lp_with_basis(&dive_lp, &cur_basis, &cfg2);
                *lp_iters_used += sol2.iters;
                if sol2.status == LpStatus::Optimal {
                    cur_primal = sol2.primal;
                    cur_basis = sol2.basis;
                    continue;
                }
            }
            return None;
        } else {
            return None;
        }
    }

    None
}

/// Relaxation Induced Neighborhood Search (RINS) diving: fixes integer variables where
/// `lp_primal` agrees with the current incumbent, then dives on the small remaining subproblem.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn try_rins_dive(
    orig_problem: &MipProblem,
    reduced: &MipProblem,
    map: &PresolveMap,
    base_lp: &LpProblem,
    lp_primal: &[f64],
    inc_orig_sol: &[f64],
    start_basis: &Basis,
    down_locks: &[u32],
    up_locks: &[u32],
    time_budget_s: f64,
    seed: u64,
    lp_iters_used: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    if time_budget_s <= 0.01 {
        return None;
    }
    let n = reduced.num_vars();
    let mut sub_lp = base_lp.clone();
    let mut fixed_cnt = 0usize;
    let mut int_cnt = 0usize;

    for j in 0..n {
        if !matches!(reduced.vars[j].var_type, VarType::Binary | VarType::Integer) {
            continue;
        }
        int_cnt += 1;
        let orig_j = map.reduced_to_orig[j];
        let inc_val = inc_orig_sol[orig_j].round();
        if (lp_primal[j] - inc_val).abs() <= 1e-4
            && inc_val >= sub_lp.col_lb[j] - 1e-9
            && inc_val <= sub_lp.col_ub[j] + 1e-9
        {
            sub_lp.col_lb[j] = inc_val;
            sub_lp.col_ub[j] = inc_val;
            fixed_cnt += 1;
        }
    }

    // Only worth running if RINS fixed a meaningful subset while leaving room to improve.
    if int_cnt == 0 || fixed_cnt == 0 || fixed_cnt == int_cnt {
        return None;
    }

    let cfg = LpConfig {
        max_iters: 600,
        time_limit_s: time_budget_s * 0.4,
        seed,
        ..LpConfig::default()
    };
    let sol = solve_lp_with_basis(&sub_lp, start_basis, &cfg);
    *lp_iters_used += sol.iters;
    if sol.status != LpStatus::Optimal {
        return None;
    }

    try_diving_heuristic(
        orig_problem,
        reduced,
        map,
        &sub_lp,
        &sol.primal,
        &sol.basis,
        down_locks,
        up_locks,
        2, // objective-guided diving inside RINS neighborhood
        80,
        time_budget_s * 0.6,
        seed,
        lp_iters_used,
    )
}

fn update_best_orig(
    sense: crate::problem::ObjSense,
    best: &mut Option<(f64, Vec<f64>)>,
    obj: f64,
    sol: Vec<f64>,
) {
    let better = match best {
        None => true,
        Some((b_obj, _)) => match sense {
            crate::problem::ObjSense::Minimize => obj < *b_obj,
            crate::problem::ObjSense::Maximize => obj > *b_obj,
        },
    };
    if better {
        *best = Some((obj, sol));
    }
}
