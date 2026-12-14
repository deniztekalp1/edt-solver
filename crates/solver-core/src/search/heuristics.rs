//! Deterministic primal heuristics (rounding, LP-repair, and fractional/guided diving).
//!
//! Every candidate solution is verified directly against the original unmodified `MipProblem`
//! before being returned, guaranteeing zero infeasible incumbents.

use crate::budget::Budget;
use crate::lp::{Basis, DualSimplexSolver, LpConfig, LpProblem, LpStatus};
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, RowSense, VarType};
use std::collections::{BTreeSet, VecDeque};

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
    lp_solver: &mut DualSimplexSolver,
    cur_lb: &[f64],
    cur_ub: &[f64],
    lp_primal: &[f64],
    basis: &Basis,
    down_locks: &[u32],
    up_locks: &[u32],
    has_continuous: bool,
    budget: Budget,
    seed: u64,
    lp_iters_used: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    if budget.remaining_secs() <= 0.005 || budget.lp_iters_exceeded(*lp_iters_used) {
        return None;
    }

    let n = reduced.num_vars();
    let mut best: Option<(f64, Vec<f64>)> = None;
    let mut repair_lb = Vec::new();
    let mut repair_ub = Vec::new();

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
                cand[j] = x.round().clamp(cur_lb[j], cur_ub[j]);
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
            cand[j] = rounded.clamp(cur_lb[j], cur_ub[j]);
        }

        // Fast direct check without LP solve.
        let orig_cand = map.unmap_solution(&cand);
        if let Some(obj) = verify_original_solution(orig_problem, &orig_cand) {
            update_best_orig(orig_problem.obj_sense, &mut best, obj, orig_cand);
            continue;
        }

        // If the problem has continuous variables, repair continuous vars via one warm-started LP!
        // Strategy 3 (ceil) is especially effective on fixed-charge models (opens all positive setups).
        if has_continuous
            && budget.remaining_secs() > 0.02
            && !budget.lp_iters_exceeded(*lp_iters_used)
        {
            repair_lb.clear();
            repair_lb.extend_from_slice(cur_lb);
            repair_ub.clear();
            repair_ub.extend_from_slice(cur_ub);
            for j in 0..n {
                if matches!(reduced.vars[j].var_type, VarType::Binary | VarType::Integer) {
                    repair_lb[j] = cand[j];
                    repair_ub[j] = cand[j];
                }
            }
            let max_iters = budget.remaining_lp_iters(*lp_iters_used, 800) as u64;
            if max_iters == 0 {
                break;
            }
            let cfg = LpConfig {
                max_iters,
                time_limit_s: budget.lp_time_limit_s(0.25),
                seed,
                ..LpConfig::default()
            };
            let sol = lp_solver.solve_with_bounds(&repair_lb, &repair_ub, Some(basis), &cfg);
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
    lp_solver: &mut DualSimplexSolver,
    start_lb: &[f64],
    start_ub: &[f64],
    start_primal: &[f64],
    start_basis: &Basis,
    down_locks: &[u32],
    up_locks: &[u32],
    mode: u8,
    max_dive_steps: usize,
    budget: Budget,
    seed: u64,
    lp_iters_used: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    let n = reduced.num_vars();
    let mut dive_lb = start_lb.to_vec();
    let mut dive_ub = start_ub.to_vec();
    let mut cur_primal = start_primal.to_vec();
    let mut cur_basis = start_basis.clone();

    let mut fracs: Vec<(usize, f64, f64)> = Vec::new();
    let mut single_var_mode = mode == 4;
    let mut backtracks_left = 8u32;
    let mut prop_queue: VecDeque<usize> = VecDeque::new();
    let mut prop_in_q = vec![false; base_lp.num_rows];
    let mut saved_bounds: Vec<(usize, f64, f64)> = Vec::new();
    let mut fixed_cols: Vec<usize> = Vec::new();

    for _step in 0..max_dive_steps {
        if budget.is_time_exceeded() || budget.lp_iters_exceeded(*lp_iters_used) {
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
                2 => {
                    if base_lp.obj[j] > 1e-9 {
                        (fl, frac_down)
                    } else if base_lp.obj[j] < -1e-9 {
                        (cl, frac_up)
                    } else {
                        let t = if frac_down <= frac_up { fl } else { cl };
                        (t, min_frac + 0.25)
                    }
                }
                _ => {
                    // Up-biased setup diving: rounds fractional vars with x > 0.15 up to ceil first.
                    if frac_down >= 0.15 {
                        (cl, frac_up)
                    } else {
                        (fl, frac_down + 0.2)
                    }
                }
            };

            let target = target.clamp(dive_lb[j], dive_ub[j]);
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
        saved_bounds.clear();
        fixed_cols.clear();
        for &(j, target, _) in fracs.iter().take(batch_size) {
            saved_bounds.push((j, dive_lb[j], dive_ub[j]));
            dive_lb[j] = target;
            dive_ub[j] = target;
            fixed_cols.push(j);
        }

        // Propagation-guided diving: cascade dirty-queue FBBT before calling simplex!
        let prop_ok = dive_propagate_with_undo(
            reduced,
            base_lp,
            &fixed_cols,
            &mut dive_lb,
            &mut dive_ub,
            &mut saved_bounds,
            &mut prop_queue,
            &mut prop_in_q,
            (base_lp.num_rows / 2).clamp(64, 400),
        );

        let sol_opt = if prop_ok {
            let max_iters = budget.remaining_lp_iters(*lp_iters_used, 1200) as u64;
            if max_iters == 0 {
                return None;
            }
            let cfg = LpConfig {
                max_iters,
                time_limit_s: budget.lp_time_limit_s(f64::INFINITY),
                seed,
                ..LpConfig::default()
            };
            let sol = lp_solver.solve_with_bounds(&dive_lb, &dive_ub, Some(&cur_basis), &cfg);
            *lp_iters_used += sol.iters;
            Some(sol)
        } else {
            None
        };

        let is_infeas = match sol_opt {
            None => true,
            Some(ref sol) => sol.status == LpStatus::Infeasible,
        };

        if let Some(sol) = sol_opt
            && sol.status == LpStatus::Optimal
        {
            cur_primal = sol.primal;
            cur_basis = sol.basis;
            if mode != 4 {
                single_var_mode = false;
            }
        } else if is_infeas {
            // Restore all batch + FBBT-propagated bounds in exact reverse order.
            for &(j, old_l, old_u) in saved_bounds.iter().rev() {
                dive_lb[j] = old_l;
                dive_ub[j] = old_u;
            }
            if batch_size > 1 {
                // Retry with single-variable fixing instead of giving up!
                single_var_mode = true;
                continue;
            }
            if backtracks_left == 0 {
                return None;
            }
            backtracks_left -= 1;
            // Single-step backtrack: try opposite rounding of the single variable + FBBT.
            let (j, old_lb, old_ub) = saved_bounds[0];
            let best_target = fracs[0].1;
            let alt = if (best_target - cur_primal[j].floor()).abs() < 0.5 {
                cur_primal[j].ceil()
            } else {
                cur_primal[j].floor()
            };
            if alt >= old_lb - 1e-9 && alt <= old_ub + 1e-9 && (alt - best_target).abs() > 0.5 {
                saved_bounds.clear();
                saved_bounds.push((j, dive_lb[j], dive_ub[j]));
                dive_lb[j] = alt;
                dive_ub[j] = alt;
                let alt_prop_ok = dive_propagate_with_undo(
                    reduced,
                    base_lp,
                    &[j],
                    &mut dive_lb,
                    &mut dive_ub,
                    &mut saved_bounds,
                    &mut prop_queue,
                    &mut prop_in_q,
                    (base_lp.num_rows / 2).clamp(64, 400),
                );
                if alt_prop_ok {
                    let max_iters = budget.remaining_lp_iters(*lp_iters_used, 1200) as u64;
                    if max_iters == 0 {
                        return None;
                    }
                    let cfg2 = LpConfig {
                        max_iters,
                        time_limit_s: budget.lp_time_limit_s(f64::INFINITY),
                        seed,
                        ..LpConfig::default()
                    };
                    let sol2 =
                        lp_solver.solve_with_bounds(&dive_lb, &dive_ub, Some(&cur_basis), &cfg2);
                    *lp_iters_used += sol2.iters;
                    if sol2.status == LpStatus::Optimal {
                        cur_primal = sol2.primal;
                        cur_basis = sol2.basis;
                        continue;
                    }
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
    lp_solver: &mut DualSimplexSolver,
    start_lb: &[f64],
    start_ub: &[f64],
    lp_primal: &[f64],
    inc_orig_sol: &[f64],
    start_basis: &Basis,
    down_locks: &[u32],
    up_locks: &[u32],
    budget: Budget,
    seed: u64,
    lp_iters_used: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    if budget.remaining_secs() <= 0.01 || budget.lp_iters_exceeded(*lp_iters_used) {
        return None;
    }
    let n = reduced.num_vars();
    let mut sub_lb = start_lb.to_vec();
    let mut sub_ub = start_ub.to_vec();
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
            && inc_val >= sub_lb[j] - 1e-9
            && inc_val <= sub_ub[j] + 1e-9
        {
            sub_lb[j] = inc_val;
            sub_ub[j] = inc_val;
            fixed_cnt += 1;
        }
    }

    // Only worth running if RINS fixed a meaningful subset while leaving room to improve.
    if int_cnt == 0 || fixed_cnt == 0 || fixed_cnt == int_cnt {
        return None;
    }

    let max_iters = budget.remaining_lp_iters(*lp_iters_used, 600) as u64;
    if max_iters == 0 {
        return None;
    }
    let cfg = LpConfig {
        max_iters,
        time_limit_s: budget.lp_time_limit_s(budget.remaining_secs() * 0.4),
        seed,
        ..LpConfig::default()
    };
    let sol = lp_solver.solve_with_bounds(&sub_lb, &sub_ub, Some(start_basis), &cfg);
    *lp_iters_used += sol.iters;
    if sol.status != LpStatus::Optimal {
        return None;
    }

    try_diving_heuristic(
        orig_problem,
        reduced,
        map,
        base_lp,
        lp_solver,
        &sub_lb,
        &sub_ub,
        &sol.primal,
        &sol.basis,
        down_locks,
        up_locks,
        2, // objective-guided diving inside RINS neighborhood
        80,
        budget,
        seed,
        lp_iters_used,
    )
}

/// Reduced-cost-guided 1-opt binary polishing heuristic on the lean (un-cut) LP:
/// solves the continuous LP at the incumbent's binary assignment, ranks promising
/// `1 -> 0` and `0 -> 1` binary flips by reduced cost and objective, and accepts
/// every feasible improving flip via warm-started Dual Simplex.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
#[must_use]
pub fn polish_binary_incumbent(
    orig_problem: &MipProblem,
    reduced: &MipProblem,
    map: &PresolveMap,
    lean_lp: &LpProblem,
    lean_solver: &mut DualSimplexSolver,
    inc_orig_sol: &[f64],
    budget: Budget,
    seed: u64,
    lp_iters_used: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    if budget.remaining_secs() <= 0.01 || budget.lp_iters_exceeded(*lp_iters_used) {
        return None;
    }

    let n = reduced.num_vars();
    let mut polish_lb = lean_lp.col_lb.clone();
    let mut polish_ub = lean_lp.col_ub.clone();
    let mut int_cols: Vec<usize> = Vec::new();

    for j in 0..n {
        if !matches!(reduced.vars[j].var_type, VarType::Binary | VarType::Integer) {
            continue;
        }
        let orig_j = map.reduced_to_orig[j];
        let val = inc_orig_sol[orig_j].round();
        polish_lb[j] = val;
        polish_ub[j] = val;
        int_cols.push(j);
    }

    if int_cols.is_empty() {
        return None;
    }

    // Solve base continuous LP at the incumbent to obtain exact dual reduced costs and warm basis.
    let base_max_iters = budget.remaining_lp_iters(*lp_iters_used, 2_000) as u64;
    if base_max_iters == 0 {
        return None;
    }
    let base_cfg = LpConfig {
        max_iters: base_max_iters,
        time_limit_s: budget.lp_time_limit_s((budget.remaining_secs() * 0.25).max(0.01)),
        seed,
        ..LpConfig::default()
    };
    let base_sol = lean_solver.solve_with_bounds(&polish_lb, &polish_ub, None, &base_cfg);
    *lp_iters_used += base_sol.iters;
    if base_sol.status != LpStatus::Optimal {
        return None;
    }

    let obj_sign = match orig_problem.obj_sense {
        crate::problem::ObjSense::Minimize => 1.0,
        crate::problem::ObjSense::Maximize => -1.0,
    };
    let mut best_orig_obj = orig_problem.eval_obj(inc_orig_sol);
    let mut best_min_obj = obj_sign * best_orig_obj;
    let mut best_orig_sol: Option<Vec<f64>> = None;
    let mut cur_basis = base_sol.basis;
    let mut cur_rc = base_sol.reduced_costs;

    // Check if continuous re-optimization alone already improved the incumbent!
    {
        let mut repaired = base_sol.primal;
        polish_reduced_solution(reduced, &mut repaired);
        let orig_rep = map.unmap_solution(&repaired);
        if let Some(orig_obj) = verify_original_solution(orig_problem, &orig_rep) {
            let min_obj = obj_sign * orig_obj;
            if min_obj < best_min_obj - 1e-7 {
                best_min_obj = min_obj;
                best_orig_obj = orig_obj;
                best_orig_sol = Some(orig_rep);
            }
        }
    }

    // Up to 3 passes of 1-opt binary/integer steps ranked by reduced-cost improvement and direct cost.
    for _pass in 0..3u8 {
        if budget.is_time_exceeded() || budget.lp_iters_exceeded(*lp_iters_used) {
            break;
        }
        let mut candidates: Vec<(usize, f64, f64)> = Vec::new();
        for &j in &int_cols {
            let val = polish_lb[j];
            let rc = cur_rc[j];
            let c = lean_lp.obj[j];
            if val - 1.0 >= lean_lp.col_lb[j] - 1e-9 {
                let score = rc.max(0.0) + 0.5 * c.max(0.0);
                if score > 1e-6 {
                    candidates.push((j, val - 1.0, score));
                }
            }
            if val + 1.0 <= lean_lp.col_ub[j] + 1e-9 {
                let score = (-rc).max(0.0) + 0.5 * (-c).max(0.0);
                if score > 1e-6 {
                    candidates.push((j, val + 1.0, score));
                }
            }
        }

        if candidates.is_empty() {
            break;
        }
        candidates.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

        let mut improved_in_pass = false;
        for (j, alt_val, _) in candidates.into_iter().take(200) {
            if budget.is_time_exceeded() || budget.lp_iters_exceeded(*lp_iters_used) {
                break;
            }
            let old_val = polish_lb[j];
            polish_lb[j] = alt_val;
            polish_ub[j] = alt_val;

            let max_iters = budget.remaining_lp_iters(*lp_iters_used, 250) as u64;
            if max_iters == 0 {
                polish_lb[j] = old_val;
                polish_ub[j] = old_val;
                break;
            }
            let cfg = LpConfig {
                max_iters,
                time_limit_s: budget.lp_time_limit_s(f64::INFINITY),
                seed,
                dual_obj_cutoff: Some(best_min_obj - 1e-6),
                ..LpConfig::default()
            };
            let sol = lean_solver.solve_with_bounds(&polish_lb, &polish_ub, Some(&cur_basis), &cfg);
            *lp_iters_used += sol.iters;

            if sol.status == LpStatus::Optimal {
                let mut repaired = sol.primal;
                polish_reduced_solution(reduced, &mut repaired);
                let orig_rep = map.unmap_solution(&repaired);
                if let Some(orig_obj) = verify_original_solution(orig_problem, &orig_rep) {
                    let min_obj = obj_sign * orig_obj;
                    if min_obj < best_min_obj - 1e-7 {
                        best_min_obj = min_obj;
                        best_orig_obj = orig_obj;
                        best_orig_sol = Some(orig_rep);
                        cur_basis = sol.basis;
                        cur_rc = sol.reduced_costs;
                        improved_in_pass = true;
                        continue;
                    }
                }
            }
            polish_lb[j] = old_val;
            polish_ub[j] = old_val;
        }

        if !improved_in_pass {
            break;
        }
    }

    best_orig_sol.map(|sol| (best_orig_obj, sol))
}

/// Objective Feasibility Pump (Fischetti-Glover-Lodi / Achterberg-Berthold) heuristic:
/// alternates between rounding the LP solution to an integer point `x_tilde` and projecting
/// back onto the LP polytope under a blended L1-distance + original-objective cost vector,
/// with deterministic stall/cycle flip perturbations.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
#[must_use]
pub fn try_feasibility_pump(
    orig_problem: &MipProblem,
    reduced: &MipProblem,
    map: &PresolveMap,
    base_lp: &LpProblem,
    lp_solver: &mut DualSimplexSolver,
    start_lb: &[f64],
    start_ub: &[f64],
    start_primal: &[f64],
    start_basis: &Basis,
    has_continuous: bool,
    budget: Budget,
    seed: u64,
    lp_iters_used: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    if budget.remaining_secs() <= 0.01 || budget.lp_iters_exceeded(*lp_iters_used) {
        return None;
    }

    let n = reduced.num_vars();
    let int_cols: Vec<usize> = (0..n)
        .filter(|&j| matches!(reduced.vars[j].var_type, VarType::Binary | VarType::Integer))
        .collect();
    if int_cols.is_empty() {
        return None;
    }

    // Precompute normalized minimization objective for objective-blended pumping.
    let c_norm_sq: f64 = base_lp.obj.iter().map(|&c| c * c).sum();
    let c_scale = if c_norm_sq > 1e-12 {
        1.0 / c_norm_sq.sqrt()
    } else {
        0.0
    };

    let mut cur_primal = start_primal.to_vec();
    let mut cur_basis = start_basis.clone();
    let mut x_tilde: Vec<f64> = int_cols
        .iter()
        .map(|&j| cur_primal[j].round().clamp(start_lb[j], start_ub[j]))
        .collect();

    let mut fp_obj = vec![0.0_f64; n];
    let mut repair_lb = start_lb.to_vec();
    let mut repair_ub = start_ub.to_vec();
    let mut visited: BTreeSet<u64> = BTreeSet::new();
    let mut alpha = 0.25_f64;
    let mut rng = seed ^ 0xA5A5_5A5A_F0F0_0F0F;
    if rng == 0 {
        rng = 1;
    }
    let mut cycle_count = 0u32;

    for iter in 0..28u32 {
        if budget.is_time_exceeded() || budget.lp_iters_exceeded(*lp_iters_used) {
            break;
        }

        // Check if current rounded point `x_tilde` is directly feasible (or repairable if mixed).
        let mut cand = cur_primal.clone();
        for (&j, &val) in int_cols.iter().zip(x_tilde.iter()) {
            cand[j] = val;
        }
        let orig_cand = map.unmap_solution(&cand);
        if let Some(obj) = verify_original_solution(orig_problem, &orig_cand) {
            return Some((obj, orig_cand));
        }

        // If continuous variables exist and integer violations are small, try one quick LP repair.
        let int_l1: f64 = int_cols
            .iter()
            .zip(x_tilde.iter())
            .map(|(&j, &t)| (cur_primal[j] - t).abs())
            .sum();
        if has_continuous && int_l1 <= 2.5 && iter > 0 && budget.remaining_secs() > 0.015 {
            let rep_max_iters = budget.remaining_lp_iters(*lp_iters_used, 600) as u64;
            if rep_max_iters > 0 {
                repair_lb.copy_from_slice(start_lb);
                repair_ub.copy_from_slice(start_ub);
                for (&j, &t) in int_cols.iter().zip(x_tilde.iter()) {
                    repair_lb[j] = t;
                    repair_ub[j] = t;
                }
                let rep_cfg = LpConfig {
                    max_iters: rep_max_iters,
                    time_limit_s: budget.lp_time_limit_s(0.1),
                    seed: seed.wrapping_add(u64::from(iter) + 500),
                    ..LpConfig::default()
                };
                let rep =
                    lp_solver.solve_with_bounds(&repair_lb, &repair_ub, Some(&cur_basis), &rep_cfg);
                *lp_iters_used += rep.iters;
                if rep.status == LpStatus::Optimal {
                    let mut rep_p = rep.primal;
                    polish_reduced_solution(reduced, &mut rep_p);
                    let orig_rep = map.unmap_solution(&rep_p);
                    if let Some(obj) = verify_original_solution(orig_problem, &orig_rep) {
                        return Some((obj, orig_rep));
                    }
                }
            }
        }

        visited.insert(hash_rounded_vec(&x_tilde));

        // Construct blended L1-distance + original-objective cost vector.
        for j in 0..n {
            fp_obj[j] = alpha * base_lp.obj[j] * c_scale;
        }
        let dist_w = 1.0 - alpha;
        for (&j, &t) in int_cols.iter().zip(x_tilde.iter()) {
            let l = start_lb[j];
            let u = start_ub[j];
            let grad = if l.is_finite() && t <= l + 1e-9 {
                1.0
            } else if u.is_finite() && t >= u - 1e-9 {
                -1.0
            } else if cur_primal[j] > t + 1e-6 {
                0.5
            } else if cur_primal[j] < t - 1e-6 {
                -0.5
            } else {
                0.0
            };
            fp_obj[j] += dist_w * grad;
        }
        alpha *= 0.82;

        let max_iters = budget.remaining_lp_iters(*lp_iters_used, 1_500) as u64;
        if max_iters == 0 {
            break;
        }
        let cfg = LpConfig {
            max_iters,
            time_limit_s: budget.lp_time_limit_s(0.15),
            seed: seed.wrapping_add(u64::from(iter)),
            ..LpConfig::default()
        };
        let sol = lp_solver.solve_with_bounds_and_obj(
            start_lb,
            start_ub,
            Some(&fp_obj),
            Some(&cur_basis),
            &cfg,
        );
        *lp_iters_used += sol.iters;
        if sol.status != LpStatus::Optimal {
            break;
        }

        cur_primal = sol.primal;
        cur_basis = sol.basis;

        // Check if projected LP solution is already integer feasible!
        let max_viol = int_cols
            .iter()
            .map(|&j| (cur_primal[j] - cur_primal[j].round()).abs())
            .fold(0.0_f64, f64::max);
        if max_viol <= INT_TOL {
            let mut polished = cur_primal.clone();
            polish_reduced_solution(reduced, &mut polished);
            let orig_sol = map.unmap_solution(&polished);
            if let Some(obj) = verify_original_solution(orig_problem, &orig_sol) {
                return Some((obj, orig_sol));
            }
        }

        // Round new LP point and check for stall or cycle.
        let mut new_tilde: Vec<f64> = int_cols
            .iter()
            .map(|&j| cur_primal[j].round().clamp(start_lb[j], start_ub[j]))
            .collect();
        let new_hash = hash_rounded_vec(&new_tilde);
        let stalled = new_tilde == x_tilde || visited.contains(&new_hash);

        if stalled {
            cycle_count += 1;
            // Rank integer variables by descending fractional distance from `new_tilde`.
            let mut order: Vec<(usize, f64)> = int_cols
                .iter()
                .enumerate()
                .filter(|&(_, &j)| (start_ub[j] - start_lb[j]) > 0.5)
                .map(|(idx, &j)| (idx, (cur_primal[j] - new_tilde[idx]).abs()))
                .collect();
            order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let flip_cnt = if cycle_count >= 3 {
                // Stronger restart perturbation: flip ~15% of unfixed integer variables.
                cycle_count = 0;
                (order.len() / 6).clamp(8, 60)
            } else {
                rng = xorshift64(rng);
                (5 + (rng as usize % 12)).min(order.len())
            };

            for &(idx, _) in order.iter().take(flip_cnt) {
                let j = int_cols[idx];
                let t = new_tilde[idx];
                let flipped = if cur_primal[j] >= t {
                    if t + 1.0 <= start_ub[j] + 1e-9 {
                        t + 1.0
                    } else {
                        t - 1.0
                    }
                } else if t - 1.0 >= start_lb[j] - 1e-9 {
                    t - 1.0
                } else {
                    t + 1.0
                };
                new_tilde[idx] = flipped.clamp(start_lb[j], start_ub[j]);
            }
        }

        x_tilde = new_tilde;
    }

    None
}

/// Lightweight dirty-queue FBBT propagation with exact undo logging for diving and
/// Shift-and-Propagate heuristics.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn dive_propagate_with_undo(
    reduced: &MipProblem,
    lp: &LpProblem,
    seed_cols: &[usize],
    lb: &mut [f64],
    ub: &mut [f64],
    undo: &mut Vec<(usize, f64, f64)>,
    queue: &mut VecDeque<usize>,
    in_queue: &mut [bool],
    max_pops: usize,
) -> bool {
    queue.clear();
    for &c in seed_cols {
        for &r in &lp.col_rows[lp.col_starts[c]..lp.col_starts[c + 1]] {
            if !in_queue[r] {
                in_queue[r] = true;
                queue.push_back(r);
            }
        }
    }

    let mut pops = 0usize;
    let mut ok = true;
    while let Some(i) = queue.pop_front() {
        in_queue[i] = false;
        pops += 1;
        if pops > max_pops {
            break;
        }

        let start = lp.row_starts[i];
        let end = lp.row_starts[i + 1];
        let mut fin_min = 0.0_f64;
        let mut fin_max = 0.0_f64;
        let mut inf_min = 0u32;
        let mut inf_max = 0u32;

        for pos in start..end {
            let j = lp.row_cols[pos];
            let a = lp.row_vals[pos];
            let (tmin, tmax) = if a > 0.0 {
                (a * lb[j], a * ub[j])
            } else {
                (a * ub[j], a * lb[j])
            };
            if tmin.is_finite() {
                fin_min += tmin;
            } else {
                inf_min += 1;
            }
            if tmax.is_finite() {
                fin_max += tmax;
            } else {
                inf_max += 1;
            }
        }

        let lhs = lp.row_lhs[i];
        let rhs = lp.row_rhs[i];
        if (inf_min == 0 && fin_min > rhs + FEAS_TOL) || (inf_max == 0 && fin_max < lhs - FEAS_TOL)
        {
            ok = false;
            break;
        }
        if inf_min > 1 && inf_max > 1 {
            continue;
        }

        for pos in start..end {
            let j = lp.row_cols[pos];
            let a = lp.row_vals[pos];
            if a.abs() <= 1e-9 {
                continue;
            }
            let (mut nl, mut nu) = (lb[j], ub[j]);

            if rhs.is_finite() {
                let term_min = if a > 0.0 { a * lb[j] } else { a * ub[j] };
                let min_wo = if term_min.is_finite() {
                    if inf_min == 0 {
                        Some(fin_min - term_min)
                    } else {
                        None
                    }
                } else if inf_min == 1 {
                    Some(fin_min)
                } else {
                    None
                };
                if let Some(mwo) = min_wo {
                    let b = (rhs - mwo) / a;
                    if b.is_finite() && b.abs() <= 1e14 {
                        if a > 0.0 {
                            nu = nu.min(b);
                        } else {
                            nl = nl.max(b);
                        }
                    }
                }
            }

            if lhs.is_finite() {
                let term_max = if a > 0.0 { a * ub[j] } else { a * lb[j] };
                let max_wo = if term_max.is_finite() {
                    if inf_max == 0 {
                        Some(fin_max - term_max)
                    } else {
                        None
                    }
                } else if inf_max == 1 {
                    Some(fin_max)
                } else {
                    None
                };
                if let Some(mwo) = max_wo {
                    let b = (lhs - mwo) / a;
                    if b.is_finite() && b.abs() <= 1e14 {
                        if a > 0.0 {
                            nl = nl.max(b);
                        } else {
                            nu = nu.min(b);
                        }
                    }
                }
            }

            if matches!(reduced.vars[j].var_type, VarType::Binary | VarType::Integer) {
                if nl.is_finite() && nl > lb[j] + 1e-9 {
                    nl = (nl - 1e-7).ceil();
                }
                if nu.is_finite() && nu < ub[j] - 1e-9 {
                    nu = (nu + 1e-7).floor();
                }
            }

            let imp_l = nl > lb[j] + 1e-7 * (1.0 + lb[j].abs());
            let imp_u = nu < ub[j] - 1e-7 * (1.0 + ub[j].abs());
            if imp_l || imp_u {
                let eff_l = if imp_l { nl } else { lb[j] };
                let eff_u = if imp_u { nu } else { ub[j] };
                if eff_l > eff_u + 1e-9 {
                    ok = false;
                    break;
                }
                undo.push((j, lb[j], ub[j]));
                lb[j] = eff_l;
                ub[j] = eff_u;
                for &r2 in &lp.col_rows[lp.col_starts[j]..lp.col_starts[j + 1]] {
                    if r2 != i && !in_queue[r2] {
                        in_queue[r2] = true;
                        queue.push_back(r2);
                    }
                }
            }
        }
        if !ok {
            break;
        }
    }

    while let Some(r) = queue.pop_front() {
        in_queue[r] = false;
    }
    ok
}

/// Berthold & Hendel Shift-and-Propagate zero-LP constructive primal heuristic.
///
/// Iteratively fixes unfixed integer variables (in descending column-degree / minimum-violation
/// shift order) with dirty-queue FBBT propagation between every step, finishing with a single
/// LP solve to repair continuous variables.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
#[must_use]
pub fn try_shift_and_propagate(
    orig_problem: &MipProblem,
    reduced: &MipProblem,
    map: &PresolveMap,
    base_lp: &LpProblem,
    lp_solver: &mut DualSimplexSolver,
    start_lb: &[f64],
    start_ub: &[f64],
    lp_primal: &[f64],
    start_basis: &Basis,
    budget: Budget,
    seed: u64,
    lp_iters_used: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    let n = reduced.num_vars();
    let m = base_lp.num_rows;
    if n == 0 || budget.remaining_secs() <= 0.01 || budget.lp_iters_exceeded(*lp_iters_used) {
        return None;
    }

    let mut int_cols: Vec<usize> = (0..n)
        .filter(|&j| matches!(reduced.vars[j].var_type, VarType::Binary | VarType::Integer))
        .collect();
    if int_cols.is_empty() {
        return None;
    }

    // Order integer variables by descending column degree (most constraining first).
    int_cols.sort_by(|&a, &b| {
        let da = base_lp.col_starts[a + 1] - base_lp.col_starts[a];
        let db = base_lp.col_starts[b + 1] - base_lp.col_starts[b];
        db.cmp(&da).then_with(|| a.cmp(&b))
    });

    let mut prop_queue: VecDeque<usize> = VecDeque::new();
    let mut prop_in_q = vec![false; m];
    let mut undo: Vec<(usize, f64, f64)> = Vec::new();

    // Try 2 initialization strategies: (0) LP-nearest target, (1) best-objective bound target.
    for strategy in 0..2u8 {
        if budget.is_time_exceeded() || budget.lp_iters_exceeded(*lp_iters_used) {
            break;
        }
        let mut cur_lb = start_lb.to_vec();
        let mut cur_ub = start_ub.to_vec();
        let mut cur_val = vec![0.0_f64; n];
        for j in 0..n {
            cur_val[j] = if matches!(reduced.vars[j].var_type, VarType::Binary | VarType::Integer) {
                let raw = if strategy == 0 {
                    lp_primal[j].round()
                } else if base_lp.obj[j] >= 0.0 && cur_lb[j].is_finite() {
                    cur_lb[j].ceil()
                } else if cur_ub[j].is_finite() {
                    cur_ub[j].floor()
                } else {
                    0.0
                };
                raw.clamp(cur_lb[j], cur_ub[j])
            } else {
                lp_primal[j].clamp(cur_lb[j], cur_ub[j])
            };
        }

        // Compute current row activities to score shift violation reductions in O(col_deg).
        let mut row_act = vec![0.0_f64; m];
        for (r, slot) in row_act.iter_mut().enumerate() {
            let mut s = 0.0_f64;
            for pos in base_lp.row_starts[r]..base_lp.row_starts[r + 1] {
                s += base_lp.row_vals[pos] * cur_val[base_lp.row_cols[pos]];
            }
            *slot = s;
        }

        let row_viol = |r: usize, act: f64| -> f64 {
            let mut v = 0.0_f64;
            if base_lp.row_rhs[r].is_finite() && act > base_lp.row_rhs[r] {
                v += act - base_lp.row_rhs[r];
            }
            if base_lp.row_lhs[r].is_finite() && act < base_lp.row_lhs[r] {
                v += base_lp.row_lhs[r] - act;
            }
            v
        };

        let mut feasible = true;
        for &j in &int_cols {
            if budget.is_time_exceeded() {
                feasible = false;
                break;
            }
            if (cur_ub[j] - cur_lb[j]) <= 1e-9 {
                let fixed_v = cur_lb[j].round().clamp(cur_lb[j], cur_ub[j]);
                let delta = fixed_v - cur_val[j];
                if delta.abs() > 1e-12 {
                    cur_val[j] = fixed_v;
                    for pos in base_lp.col_starts[j]..base_lp.col_starts[j + 1] {
                        row_act[base_lp.col_rows[pos]] += base_lp.col_vals[pos] * delta;
                    }
                }
                continue;
            }

            // Pick best candidate integer value for `j` minimizing total row violation delta.
            let mut cands = [0.0_f64; 3];
            let mut n_cands = 0usize;
            let mut push_cand = |v: f64| {
                if v.is_finite()
                    && v >= cur_lb[j] - 1e-9
                    && v <= cur_ub[j] + 1e-9
                    && !cands[..n_cands].iter().any(|&p| (p - v).abs() <= 0.5)
                    && n_cands < 3
                {
                    cands[n_cands] = v;
                    n_cands += 1;
                }
            };
            push_cand(cur_val[j].round().clamp(cur_lb[j], cur_ub[j]));
            if cur_lb[j].is_finite() {
                push_cand(cur_lb[j].ceil());
            }
            if cur_ub[j].is_finite() {
                push_cand(cur_ub[j].floor());
            }
            if n_cands == 0 {
                feasible = false;
                break;
            }

            // Score each candidate by change in incident row violation.
            let mut scored: [(f64, f64); 3] = [(0.0, 0.0); 3];
            for (k, &cand_v) in cands[..n_cands].iter().enumerate() {
                let delta = cand_v - cur_val[j];
                let mut viol_sum = 0.0_f64;
                for pos in base_lp.col_starts[j]..base_lp.col_starts[j + 1] {
                    let r = base_lp.col_rows[pos];
                    let new_act = row_act[r] + base_lp.col_vals[pos] * delta;
                    viol_sum += row_viol(r, new_act);
                }
                scored[k] = (cand_v, viol_sum);
            }
            scored[..n_cands].sort_by(|a, b| a.1.total_cmp(&b.1));

            let mut step_ok = false;
            for &(cand_v, _) in &scored[..n_cands] {
                undo.clear();
                undo.push((j, cur_lb[j], cur_ub[j]));
                cur_lb[j] = cand_v;
                cur_ub[j] = cand_v;
                if dive_propagate_with_undo(
                    reduced,
                    base_lp,
                    &[j],
                    &mut cur_lb,
                    &mut cur_ub,
                    &mut undo,
                    &mut prop_queue,
                    &mut prop_in_q,
                    (m / 2).clamp(64, 300),
                ) {
                    // Sync cur_val and row_act for `j` and any variables tightened by FBBT.
                    for &(col, _, _) in &undo {
                        let clamped = cur_val[col].clamp(cur_lb[col], cur_ub[col]);
                        let delta = clamped - cur_val[col];
                        if delta.abs() > 1e-12 {
                            cur_val[col] = clamped;
                            for pos in base_lp.col_starts[col]..base_lp.col_starts[col + 1] {
                                row_act[base_lp.col_rows[pos]] += base_lp.col_vals[pos] * delta;
                            }
                        }
                    }
                    step_ok = true;
                    break;
                }
                for &(col, ol, ou) in undo.iter().rev() {
                    cur_lb[col] = ol;
                    cur_ub[col] = ou;
                }
            }
            if !step_ok {
                feasible = false;
                break;
            }
        }

        if !feasible {
            continue;
        }

        // Fast direct verification before calling LP repair.
        let mut direct = cur_val.clone();
        polish_reduced_solution(reduced, &mut direct);
        let orig_direct = map.unmap_solution(&direct);
        if let Some(obj) = verify_original_solution(orig_problem, &orig_direct) {
            return Some((obj, orig_direct));
        }

        // Single LP solve to repair continuous variables under the fixed integer vector.
        let max_iters = budget.remaining_lp_iters(*lp_iters_used, 3_000) as u64;
        if max_iters == 0 {
            break;
        }
        let cfg = LpConfig {
            max_iters,
            time_limit_s: budget.lp_time_limit_s(f64::INFINITY),
            seed: seed.wrapping_add(u64::from(strategy) * 17),
            ..LpConfig::default()
        };
        let sol = lp_solver.solve_with_bounds(&cur_lb, &cur_ub, Some(start_basis), &cfg);
        *lp_iters_used += sol.iters;
        if sol.status == LpStatus::Optimal {
            let mut polished = sol.primal;
            polish_reduced_solution(reduced, &mut polished);
            let orig_sol = map.unmap_solution(&polished);
            if let Some(obj) = verify_original_solution(orig_problem, &orig_sol) {
                return Some((obj, orig_sol));
            }
        }
    }

    None
}

fn hash_rounded_vec(vals: &[f64]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325_u64;
    for &v in vals {
        let bits = (v.round() as i64) as u64;
        h ^= bits;
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    h
}

const fn xorshift64(mut x: u64) -> u64 {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    x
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
