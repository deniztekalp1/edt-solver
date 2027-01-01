//! Deterministic primal heuristics (rounding, LP-repair, and 1-opt binary polishing)
//! plus original-space solution verification.
//!
//! Every candidate solution is verified directly against the original unmodified `MipProblem`
//! before being returned, guaranteeing zero infeasible incumbents.

use crate::budget::Budget;
use crate::lp::{Basis, DualSimplexSolver, LpConfig, LpProblem, LpStatus};
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, ObjSense, RowSense, VarType};
use crate::row_activity::{obj_lower_bound_exceeds_cutoff, row_activity_contradicts};
use crate::search::types::to_min_obj;

pub(super) const INT_TOL: f64 = 1e-6;
pub(super) const FEAS_TOL: f64 = 1e-6;

/// Shared read-only context for rounding, diving, and RINS-dive heuristics.
#[derive(Debug, Clone, Copy)]
pub struct HeurCtx<'a> {
    pub orig_problem: &'a MipProblem,
    pub reduced: &'a MipProblem,
    pub map: &'a PresolveMap,
    pub lp: &'a LpProblem,
    pub cur_lb: &'a [f64],
    pub cur_ub: &'a [f64],
    pub lp_primal: &'a [f64],
    pub basis: &'a Basis,
    pub down_locks: &'a [u32],
    pub up_locks: &'a [u32],
    pub budget: Budget,
    pub seed: u64,
    pub best_min_obj: Option<f64>,
    pub max_repair_iters: u64,
}

/// Shared read-only context for [`polish_binary_incumbent`].
#[derive(Debug, Clone, Copy)]
pub struct PolishCtx<'a> {
    pub orig_problem: &'a MipProblem,
    pub reduced: &'a MipProblem,
    pub map: &'a PresolveMap,
    pub lean_lp: &'a LpProblem,
    pub inc_orig_sol: &'a [f64],
    pub budget: Budget,
    pub seed: u64,
}

#[inline]
fn neumaier_add(sum: &mut f64, comp: &mut f64, term: f64) -> bool {
    if !term.is_finite() {
        return false;
    }
    let t = *sum + term;
    if !t.is_finite() {
        return false;
    }
    if sum.abs() >= term.abs() {
        *comp += (*sum - t) + term;
    } else {
        *comp += (term - t) + *sum;
    }
    *sum = t;
    comp.is_finite()
}

#[inline]
fn within_tol(viol: f64, tol: f64) -> bool {
    viol.is_finite() && tol.is_finite() && viol <= tol
}

#[inline]
fn bound_diff_nonneg(lhs: f64, rhs: f64, skip: bool) -> f64 {
    if skip {
        return 0.0;
    }
    let diff = lhs - rhs;
    if diff.is_nan() {
        f64::INFINITY
    } else {
        diff.max(0.0)
    }
}

/// Verifies a full original-space solution vector against the unmodified `MipProblem`.
#[must_use]
pub fn verify_original_solution(orig_problem: &MipProblem, values: &[f64]) -> Option<f64> {
    if values.len() != orig_problem.num_vars() {
        return None;
    }

    for (var, &val) in orig_problem.vars.iter().zip(values.iter()) {
        if !val.is_finite() {
            return None;
        }
        let lb_viol = bound_diff_nonneg(var.lb, val, var.lb == f64::NEG_INFINITY);
        let ub_viol = bound_diff_nonneg(val, var.ub, var.ub == f64::INFINITY);
        if !within_tol(lb_viol.max(ub_viol), FEAS_TOL) {
            return None;
        }
        if matches!(var.var_type, VarType::Binary | VarType::Integer)
            && !within_tol((val - val.round()).abs(), INT_TOL)
        {
            return None;
        }
    }

    for row in &orig_problem.rows {
        if row.sense == RowSense::Free {
            continue;
        }
        let mut sum = 0.0_f64;
        let mut comp = 0.0_f64;
        for (&col, &coeff) in row.cols.iter().zip(row.vals.iter()) {
            let x = values[col.as_usize()];
            if !coeff.is_finite() || !x.is_finite() {
                return None;
            }
            if !neumaier_add(&mut sum, &mut comp, coeff * x) {
                return None;
            }
        }
        let act = sum + comp;
        if !act.is_finite() {
            return None;
        }
        let low_viol = bound_diff_nonneg(row.lhs, act, row.lhs == f64::NEG_INFINITY);
        let high_viol = bound_diff_nonneg(act, row.rhs, row.rhs == f64::INFINITY);
        if !within_tol(low_viol.max(high_viol), FEAS_TOL) {
            return None;
        }
    }

    if !orig_problem.obj_offset.is_finite() {
        return None;
    }
    let mut obj_sum = orig_problem.obj_offset;
    let mut obj_comp = 0.0_f64;
    for (var, &val) in orig_problem.vars.iter().zip(values.iter()) {
        if !var.obj.is_finite() || !neumaier_add(&mut obj_sum, &mut obj_comp, var.obj * val) {
            return None;
        }
    }
    let obj = obj_sum + obj_comp;
    obj.is_finite().then_some(obj)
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

/// Evaluates the LP minimization objective for a reduced-space vector.
#[inline]
fn eval_lp_min_obj(lp: &LpProblem, x: &[f64]) -> f64 {
    let mut sum = lp.min_obj_offset;
    for (&c, &v) in lp.obj.iter().zip(x.iter()) {
        sum += c * v;
    }
    sum
}

/// Computes a rounded integer value for variable `j` under strategy `0..4`.
#[inline]
fn round_var_for_strategy(ctx: &HeurCtx<'_>, j: usize, x: f64, strategy: u8) -> f64 {
    let rounded = match strategy {
        0 => x.round(),
        1 => {
            if ctx.up_locks[j] < ctx.down_locks[j] {
                x.ceil()
            } else if ctx.down_locks[j] < ctx.up_locks[j] || ctx.lp.obj[j] >= 0.0 {
                x.floor()
            } else {
                x.ceil()
            }
        }
        2 => x.floor(),
        _ => x.ceil(),
    };
    rounded.clamp(ctx.cur_lb[j], ctx.cur_ub[j])
}

fn collect_integer_touched_rows(
    reduced: &MipProblem,
    lp: &LpProblem,
    cur_lb: &[f64],
    cur_ub: &[f64],
) -> Vec<usize> {
    let mut seen = vec![false; lp.num_rows];
    let mut rows = Vec::new();
    for (j, var) in reduced.vars.iter().enumerate() {
        if matches!(var.var_type, VarType::Binary | VarType::Integer)
            && (cur_ub[j] - cur_lb[j]).abs() > 1e-9
        {
            for &r in &lp.col_rows[lp.col_starts[j]..lp.col_starts[j + 1]] {
                if !seen[r] {
                    seen[r] = true;
                    rows.push(r);
                }
            }
        }
    }
    rows
}

fn repair_bounds_screened_infeasible(
    lp: &LpProblem,
    touched_rows: &[usize],
    lb: &[f64],
    ub: &[f64],
    cutoff: Option<f64>,
) -> bool {
    for &r in touched_rows {
        let s = lp.row_starts[r];
        let e = lp.row_starts[r + 1];
        crate::work::add((e - s) as u64);
        if row_activity_contradicts(
            &lp.row_cols[s..e],
            &lp.row_vals[s..e],
            lb,
            ub,
            lp.row_lhs[r],
            lp.row_rhs[r],
        ) {
            return true;
        }
    }
    if let Some(c) = cutoff {
        crate::work::add(lp.num_cols as u64);
        if obj_lower_bound_exceeds_cutoff(lp.min_obj_offset, &lp.obj, lb, ub, c) {
            return true;
        }
    }
    false
}

/// Runs a single cutoff-pruned Dual Simplex LP repair for a rounded integer assignment.
fn repair_rounded_candidate(
    ctx: &HeurCtx<'_>,
    lp_solver: &mut DualSimplexSolver,
    cand: &[f64],
    cur_best_min: Option<f64>,
    work: (&mut Vec<f64>, &mut Vec<f64>),
    touched_rows: &[usize],
    lp_iters_used: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    if ctx.max_repair_iters == 0
        || ctx.budget.is_stopped()
        || ctx.budget.lp_iters_exceeded(*lp_iters_used)
    {
        return None;
    }
    let (repair_lb, repair_ub) = work;
    repair_lb.clear();
    repair_lb.extend_from_slice(ctx.cur_lb);
    repair_ub.clear();
    repair_ub.extend_from_slice(ctx.cur_ub);
    for (j, var) in ctx.reduced.vars.iter().enumerate() {
        if matches!(var.var_type, VarType::Binary | VarType::Integer) {
            repair_lb[j] = cand[j];
            repair_ub[j] = cand[j];
        }
    }
    let cutoff = cur_best_min.map(|b| b - 1e-7);
    if repair_bounds_screened_infeasible(ctx.lp, touched_rows, repair_lb, repair_ub, cutoff) {
        return None;
    }
    let max_iters =
        ctx.budget
            .remaining_lp_iters(*lp_iters_used, ctx.max_repair_iters as usize) as u64;
    if max_iters == 0 {
        return None;
    }
    let cfg = LpConfig {
        max_iters,
        time_limit_s: ctx.budget.lp_time_limit_s(f64::INFINITY),
        seed: ctx.seed,
        dual_obj_cutoff: cutoff,
        skip_safe_dual: true,
        ..LpConfig::default()
    };
    let sol = lp_solver.solve_with_bounds(repair_lb, repair_ub, Some(ctx.basis), &cfg);
    *lp_iters_used += sol.iters;
    if sol.status != LpStatus::Optimal {
        return None;
    }
    if cutoff.is_some_and(|c| to_min_obj(ctx.orig_problem.obj_sense, sol.obj_value) >= c + 1e-9) {
        return None;
    }
    let mut repaired = sol.primal;
    polish_reduced_solution(ctx.reduced, &mut repaired);
    let orig_rep = ctx.map.unmap_solution(&repaired);
    verify_original_solution(ctx.orig_problem, &orig_rep).map(|obj| (obj, orig_rep))
}

/// Fast rounding heuristic with strategy deduplication, objective cutoff, and optional LP repair.
#[must_use]
pub fn try_rounding_heuristic(
    ctx: &HeurCtx<'_>,
    lp_solver: &mut DualSimplexSolver,
    has_continuous: bool,
    enable_shifted_rounding: bool,
    lp_iters_used: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    if ctx.budget.is_stopped() || ctx.budget.lp_iters_exceeded(*lp_iters_used) {
        return None;
    }

    let mut base_cand = ctx.lp_primal.to_vec();
    let mut frac_ints: Vec<usize> = Vec::new();
    for (j, var) in ctx.reduced.vars.iter().enumerate() {
        if !matches!(var.var_type, VarType::Binary | VarType::Integer) {
            continue;
        }
        let x = base_cand[j];
        if (x - x.round()).abs() <= INT_TOL {
            base_cand[j] = x.round().clamp(ctx.cur_lb[j], ctx.cur_ub[j]);
        } else {
            frac_ints.push(j);
        }
    }

    let mut cur_best_min = ctx.best_min_obj;
    if frac_ints.is_empty() {
        if cur_best_min.is_some_and(|b| eval_lp_min_obj(ctx.lp, &base_cand) >= b - 1e-7) {
            return None;
        }
        let orig_cand = ctx.map.unmap_solution(&base_cand);
        return verify_original_solution(ctx.orig_problem, &orig_cand).map(|obj| (obj, orig_cand));
    }

    let mut best: Option<(f64, Vec<f64>)> = None;
    let mut cand = base_cand.clone();
    let use_shifted =
        enable_shifted_rounding && frac_ints.len() <= 2_000 && ctx.lp.row_vals.len() <= 500_000;
    let num_strategies: u8 = if use_shifted { 5 } else { 4 };
    let mut tried: Vec<Vec<f64>> = Vec::with_capacity(usize::from(num_strategies));
    let mut repair_lb = Vec::new();
    let mut repair_ub = Vec::new();
    let mut touched_rows: Option<Vec<usize>> = None;

    for strategy in 0..num_strategies {
        let frac_vals = if strategy == 4 {
            round_activity_shifted(ctx, &base_cand, &frac_ints, &mut cand)
        } else {
            let mut vals = Vec::with_capacity(frac_ints.len());
            for &j in &frac_ints {
                let v = round_var_for_strategy(ctx, j, base_cand[j], strategy);
                vals.push(v);
                cand[j] = v;
            }
            vals
        };
        if tried.iter().any(|prev| prev == &frac_vals) {
            continue;
        }
        tried.push(frac_vals);

        if !has_continuous
            && cur_best_min.is_some_and(|b| eval_lp_min_obj(ctx.lp, &cand) >= b - 1e-7)
        {
            continue;
        }

        let orig_cand = ctx.map.unmap_solution(&cand);
        if let Some(obj) = verify_original_solution(ctx.orig_problem, &orig_cand) {
            let min_obj = to_min_obj(ctx.orig_problem.obj_sense, obj);
            if cur_best_min.is_none_or(|b| min_obj < b - 1e-7) {
                cur_best_min = Some(min_obj);
                update_best_orig(ctx.orig_problem.obj_sense, &mut best, obj, orig_cand);
            }
            continue;
        }

        if has_continuous {
            let rows = touched_rows.get_or_insert_with(|| {
                collect_integer_touched_rows(ctx.reduced, ctx.lp, ctx.cur_lb, ctx.cur_ub)
            });
            if let Some((obj, orig_rep)) = repair_rounded_candidate(
                ctx,
                lp_solver,
                &cand,
                cur_best_min,
                (&mut repair_lb, &mut repair_ub),
                rows,
                lp_iters_used,
            ) {
                let min_obj = to_min_obj(ctx.orig_problem.obj_sense, obj);
                if cur_best_min.is_none_or(|b| min_obj < b - 1e-7) {
                    cur_best_min = Some(min_obj);
                    update_best_orig(ctx.orig_problem.obj_sense, &mut best, obj, orig_rep);
                }
            }
        }
    }

    best
}

struct PolishState {
    polish_lb: Vec<f64>,
    polish_ub: Vec<f64>,
    best_orig_obj: f64,
    best_min_obj: f64,
    best_orig_sol: Option<Vec<f64>>,
    cur_basis: Basis,
    cur_rc: Vec<f64>,
}

/// Reduced-cost-guided 1-opt binary polishing heuristic on the lean (un-cut) LP.
#[must_use]
pub fn polish_binary_incumbent(
    ctx: &PolishCtx<'_>,
    lean_solver: &mut DualSimplexSolver,
    lp_iters_used: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    if ctx.budget.is_stopped() || ctx.budget.lp_iters_exceeded(*lp_iters_used) {
        return None;
    }

    let mut polish_lb = ctx.lean_lp.col_lb.clone();
    let mut polish_ub = ctx.lean_lp.col_ub.clone();
    let mut int_cols = Vec::new();
    for j in 0..ctx.reduced.num_vars() {
        if !matches!(
            ctx.reduced.vars[j].var_type,
            VarType::Binary | VarType::Integer
        ) {
            continue;
        }
        let val = ctx.inc_orig_sol[ctx.map.reduced_to_orig[j]].round();
        polish_lb[j] = val;
        polish_ub[j] = val;
        int_cols.push(j);
    }
    if int_cols.is_empty() {
        return None;
    }

    let base_max_iters = ctx.budget.remaining_lp_iters(*lp_iters_used, 2_000) as u64;
    if base_max_iters == 0 {
        return None;
    }
    let base_cfg = LpConfig {
        max_iters: base_max_iters,
        time_limit_s: ctx.budget.lp_time_limit_s(f64::INFINITY),
        seed: ctx.seed,
        skip_safe_dual: true,
        ..LpConfig::default()
    };
    let base_sol = lean_solver.solve_with_bounds(&polish_lb, &polish_ub, None, &base_cfg);
    *lp_iters_used += base_sol.iters;
    if base_sol.status != LpStatus::Optimal {
        return None;
    }

    let obj_sign = match ctx.orig_problem.obj_sense {
        ObjSense::Minimize => 1.0,
        ObjSense::Maximize => -1.0,
    };
    let best_orig_obj = ctx.orig_problem.eval_obj(ctx.inc_orig_sol);
    let mut st = PolishState {
        polish_lb,
        polish_ub,
        best_orig_obj,
        best_min_obj: obj_sign * best_orig_obj,
        best_orig_sol: None,
        cur_basis: base_sol.basis,
        cur_rc: base_sol.reduced_costs,
    };

    let mut repaired = base_sol.primal;
    polish_reduced_solution(ctx.reduced, &mut repaired);
    let orig_rep = ctx.map.unmap_solution(&repaired);
    if let Some(orig_obj) = verify_original_solution(ctx.orig_problem, &orig_rep) {
        let min_obj = obj_sign * orig_obj;
        if min_obj < st.best_min_obj - 1e-7 {
            st.best_min_obj = min_obj;
            st.best_orig_obj = orig_obj;
            st.best_orig_sol = Some(orig_rep);
        }
    }

    for _pass in 0..3u8 {
        if ctx.budget.is_time_exceeded()
            || ctx.budget.lp_iters_exceeded(*lp_iters_used)
            || !run_polish_1opt_pass(
                ctx,
                &int_cols,
                obj_sign,
                &mut st,
                lean_solver,
                lp_iters_used,
            )
        {
            break;
        }
    }

    st.best_orig_sol.map(|sol| (st.best_orig_obj, sol))
}

fn run_polish_1opt_pass(
    ctx: &PolishCtx<'_>,
    int_cols: &[usize],
    obj_sign: f64,
    st: &mut PolishState,
    lean_solver: &mut DualSimplexSolver,
    lp_iters_used: &mut u64,
) -> bool {
    let mut candidates: Vec<(usize, f64, f64)> = Vec::new();
    for &j in int_cols {
        let val = st.polish_lb[j];
        let rc = st.cur_rc[j];
        let c = ctx.lean_lp.obj[j];
        if val - 1.0 >= ctx.lean_lp.col_lb[j] - 1e-9 {
            let score = rc.max(0.0) + 0.5 * c.max(0.0);
            if score > 1e-6 {
                candidates.push((j, val - 1.0, score));
            }
        }
        if val + 1.0 <= ctx.lean_lp.col_ub[j] + 1e-9 {
            let score = (-rc).max(0.0) + 0.5 * (-c).max(0.0);
            if score > 1e-6 {
                candidates.push((j, val + 1.0, score));
            }
        }
    }
    if candidates.is_empty() {
        return false;
    }
    candidates.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

    let mut improved_in_pass = false;
    for (j, alt_val, _) in candidates.into_iter().take(200) {
        if ctx.budget.is_time_exceeded() || ctx.budget.lp_iters_exceeded(*lp_iters_used) {
            break;
        }
        let old_val = st.polish_lb[j];
        st.polish_lb[j] = alt_val;
        st.polish_ub[j] = alt_val;

        let max_iters = ctx.budget.remaining_lp_iters(*lp_iters_used, 250) as u64;
        if max_iters == 0 {
            st.polish_lb[j] = old_val;
            st.polish_ub[j] = old_val;
            break;
        }
        let cfg = LpConfig {
            max_iters,
            time_limit_s: ctx.budget.lp_time_limit_s(f64::INFINITY),
            seed: ctx.seed,
            dual_obj_cutoff: Some(st.best_min_obj - 1e-6),
            skip_safe_dual: true,
            ..LpConfig::default()
        };
        let sol =
            lean_solver.solve_with_bounds(&st.polish_lb, &st.polish_ub, Some(&st.cur_basis), &cfg);
        *lp_iters_used += sol.iters;

        if sol.status == LpStatus::Optimal {
            let mut repaired = sol.primal;
            polish_reduced_solution(ctx.reduced, &mut repaired);
            let orig_rep = ctx.map.unmap_solution(&repaired);
            if let Some(orig_obj) = verify_original_solution(ctx.orig_problem, &orig_rep) {
                let min_obj = obj_sign * orig_obj;
                if min_obj < st.best_min_obj - 1e-7 {
                    st.best_min_obj = min_obj;
                    st.best_orig_obj = orig_obj;
                    st.best_orig_sol = Some(orig_rep);
                    st.cur_basis = sol.basis;
                    st.cur_rc = sol.reduced_costs;
                    improved_in_pass = true;
                    continue;
                }
            }
        }
        st.polish_lb[j] = old_val;
        st.polish_ub[j] = old_val;
    }
    improved_in_pass
}

fn update_best_orig(sense: ObjSense, best: &mut Option<(f64, Vec<f64>)>, obj: f64, sol: Vec<f64>) {
    let better = match best {
        None => true,
        Some((b_obj, _)) => match sense {
            ObjSense::Minimize => obj < *b_obj,
            ObjSense::Maximize => obj > *b_obj,
        },
    };
    if better {
        *best = Some((obj, sol));
    }
}

pub(super) fn round_activity_shifted(
    ctx: &HeurCtx<'_>,
    base_cand: &[f64],
    frac_ints: &[usize],
    cand: &mut [f64],
) -> Vec<f64> {
    let mut act = vec![0.0_f64; ctx.lp.num_rows];
    for (r, slot) in act.iter_mut().enumerate() {
        let (s, e) = (ctx.lp.row_starts[r], ctx.lp.row_starts[r + 1]);
        let mut sum = 0.0_f64;
        for (&c, &a) in ctx.lp.row_cols[s..e]
            .iter()
            .zip(ctx.lp.row_vals[s..e].iter())
        {
            sum += a * base_cand[c];
        }
        *slot = sum;
    }
    let mut order: Vec<usize> = frac_ints.to_vec();
    order.sort_by(|&a, &b| {
        ctx.up_locks[a]
            .min(ctx.down_locks[a])
            .cmp(&ctx.up_locks[b].min(ctx.down_locks[b]))
            .then_with(|| {
                (base_cand[a] - base_cand[a].round())
                    .abs()
                    .total_cmp(&(base_cand[b] - base_cand[b].round()).abs())
            })
            .then_with(|| a.cmp(&b))
    });
    for &j in &order {
        let x = base_cand[j];
        let fl = x.floor().clamp(ctx.cur_lb[j], ctx.cur_ub[j]);
        let cl = x.ceil().clamp(ctx.cur_lb[j], ctx.cur_ub[j]);
        let chosen = if (cl - fl).abs() <= 1e-9 {
            fl
        } else {
            let (mut v_fl, mut v_cl) = (0.0_f64, 0.0_f64);
            let (cs, ce) = (ctx.lp.col_starts[j], ctx.lp.col_starts[j + 1]);
            for (&r, &a) in ctx.lp.col_rows[cs..ce]
                .iter()
                .zip(ctx.lp.col_vals[cs..ce].iter())
            {
                let a_fl = act[r] + a * (fl - x);
                let a_cl = act[r] + a * (cl - x);
                v_fl += (ctx.lp.row_lhs[r] - a_fl).max(0.0) + (a_fl - ctx.lp.row_rhs[r]).max(0.0);
                v_cl += (ctx.lp.row_lhs[r] - a_cl).max(0.0) + (a_cl - ctx.lp.row_rhs[r]).max(0.0);
            }
            if v_fl + 1e-7 < v_cl {
                fl
            } else if v_cl + 1e-7 < v_fl {
                cl
            } else if ctx.lp.obj[j] * (fl - cl) <= 0.0 {
                fl
            } else {
                cl
            }
        };
        cand[j] = chosen;
        let delta = chosen - x;
        let (cs, ce) = (ctx.lp.col_starts[j], ctx.lp.col_starts[j + 1]);
        for (&r, &a) in ctx.lp.col_rows[cs..ce]
            .iter()
            .zip(ctx.lp.col_vals[cs..ce].iter())
        {
            act[r] += a * delta;
        }
    }
    frac_ints.iter().map(|&j| cand[j]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::presolve::PresolveMap;
    use crate::problem::{ConstraintRow, Variable};

    #[test]
    fn rounding_respects_cutoff_and_repairs_mixed_integer() {
        // min x + 2*y  s.t.  2*x + y >= 1.5, x in {0,1}, y >= 0 continuous
        // LP optimum: x = 0.75, y = 0 (obj = 0.75).
        // Rounding x -> 1 gives y = 0 (obj = 1.0); rounding x -> 0 repairs y = 1.5 (obj = 3.0).
        let prob = MipProblem::new(
            "round_cutoff".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 1.0,
                },
                Variable {
                    name: "y".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: 2.0,
                },
            ],
            vec![ConstraintRow {
                name: "c1".to_string(),
                sense: RowSense::Ge,
                lhs: 1.5,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![2.0, 1.0],
            }],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let map = PresolveMap {
            orig_num_vars: 2,
            reduced_to_orig: vec![0, 1],
            fixed_values: Vec::new(),
            postsolve_ops: Vec::new(),
        };
        let mut solver = DualSimplexSolver::new(&lp, true);
        let root_sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &LpConfig::default());
        assert_eq!(root_sol.status, LpStatus::Optimal);
        let locks = [0u32, 0];

        let mut iters_no_cut = 0u64;
        let ctx_no_cut = HeurCtx {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            lp: &lp,
            cur_lb: &lp.col_lb,
            cur_ub: &lp.col_ub,
            lp_primal: &root_sol.primal,
            basis: &root_sol.basis,
            down_locks: &locks,
            up_locks: &locks,
            budget: Budget::unbounded(),
            seed: 42,
            best_min_obj: None,
            max_repair_iters: 250,
        };
        let res = try_rounding_heuristic(&ctx_no_cut, &mut solver, true, false, &mut iters_no_cut);
        assert!(res.is_some(), "must find feasible rounded solution");
        if let Some((obj, _)) = res {
            assert!((obj - 1.0).abs() <= 1e-6);
        }

        // With incumbent already at 1.0, no candidate strictly improves it.
        let mut iters_cut = 0u64;
        let ctx_cut = HeurCtx {
            best_min_obj: Some(1.0),
            ..ctx_no_cut
        };
        assert!(
            try_rounding_heuristic(&ctx_cut, &mut solver, true, false, &mut iters_cut).is_none()
        );
    }

    #[test]
    fn verify_original_solution_rejects_overflow_nan_and_cancellation() {
        let overflow_prob = MipProblem::new(
            "overflow_nan".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: 0.0,
                },
                Variable {
                    name: "y".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: 0.0,
                },
            ],
            vec![ConstraintRow {
                name: "r_overflow".to_string(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1e308, -1e308],
            }],
        );
        assert!(
            verify_original_solution(&overflow_prob, &[2.0, 2.0]).is_none(),
            "1e308*2 - 1e308*2 >= 1 overflow to NaN must be rejected"
        );

        let cancel_prob = MipProblem::new(
            "cancel".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 1e16,
                },
                Variable {
                    name: "y".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 1.0,
                },
                Variable {
                    name: "z".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1e16,
                },
            ],
            vec![ConstraintRow {
                name: "r_cancel".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 0.5,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![1e16, 1.0, -1e16],
            }],
        );
        assert!(
            verify_original_solution(&cancel_prob, &[1.0, 1.0, 1.0]).is_none(),
            "exact activity 1e16 + 1 - 1e16 = 1.0 violates rhs 0.5"
        );
    }

    #[test]
    fn activity_shifted_rounding_resolves_coupled_equality_row_deterministically() {
        let prob = MipProblem::new(
            "shift_round".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 3.0,
                },
                Variable {
                    name: "x1".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 2.0,
                },
                Variable {
                    name: "x2".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 1.0,
                },
            ],
            vec![ConstraintRow {
                name: "part".into(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![1.0, 1.0, 1.0],
            }],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let map = PresolveMap {
            orig_num_vars: 3,
            reduced_to_orig: vec![0, 1, 2],
            fixed_values: Vec::new(),
            postsolve_ops: Vec::new(),
        };
        let mut solver = DualSimplexSolver::new(&lp, true);
        let root_sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &LpConfig::default());
        let locks = [1u32, 1, 1];
        let frac_primal = [0.4, 0.35, 0.25];
        let ctx = HeurCtx {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            lp: &lp,
            cur_lb: &lp.col_lb,
            cur_ub: &lp.col_ub,
            lp_primal: &frac_primal,
            basis: &root_sol.basis,
            down_locks: &locks,
            up_locks: &locks,
            budget: Budget::unbounded(),
            seed: 42,
            best_min_obj: None,
            max_repair_iters: 800,
        };
        let (mut it1, mut it2) = (0u64, 0u64);
        let res1 = try_rounding_heuristic(&ctx, &mut solver, false, true, &mut it1);
        let res2 = try_rounding_heuristic(&ctx, &mut solver, false, true, &mut it2);
        assert_eq!(res1, res2);
        assert!(res1.is_some(), "shifted rounding must resolve x0+x1+x2=1");
        if let Some((obj, sol)) = res1 {
            assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
            assert!((sol[0] + sol[1] + sol[2] - 1.0).abs() <= 1e-6);
        }
    }
}
