//! Deterministic primal heuristics (rounding, LP-repair, and 1-opt binary polishing)
//! plus original-space solution verification.
//!
//! Every candidate solution is verified directly against the original unmodified `MipProblem`
//! before being returned, guaranteeing zero infeasible incumbents.

use crate::budget::Budget;
use crate::lp::{Basis, DualSimplexSolver, LpConfig, LpProblem, LpStatus};
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, RowSense, VarType};
use crate::row_activity::{obj_lower_bound_exceeds_cutoff, row_activity_contradicts};
use crate::search::local_model::{
    LpRepairCfg, ProblemView, compute_lp_activities, fill_fixed_int_bounds, imp_limit,
    neumaier_add, raw_row_violation,
};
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

impl<'a> HeurCtx<'a> {
    #[inline]
    fn view(&self) -> ProblemView<'a> {
        ProblemView {
            orig_problem: self.orig_problem,
            reduced: self.reduced,
            map: self.map,
        }
    }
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
fn bound_viol(lhs: f64, rhs: f64, skip: bool) -> f64 {
    if skip {
        0.0
    } else {
        let d = lhs - rhs;
        if d.is_nan() {
            f64::INFINITY
        } else {
            d.max(0.0)
        }
    }
}

/// Verifies a full original-space solution vector against the unmodified `MipProblem`.
#[must_use]
pub fn verify_original_solution(orig_problem: &MipProblem, values: &[f64]) -> Option<f64> {
    if values.len() != orig_problem.num_vars() {
        return None;
    }

    for (var, &val) in orig_problem.vars.iter().zip(values.iter()) {
        let lb_viol = bound_viol(var.lb, val, var.lb == f64::NEG_INFINITY);
        let ub_viol = bound_viol(val, var.ub, var.ub == f64::INFINITY);
        if !val.is_finite() || lb_viol.max(ub_viol) > FEAS_TOL {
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
        let (mut sum, mut comp) = (0.0_f64, 0.0_f64);
        for (&col, &coeff) in row.cols.iter().zip(row.vals.iter()) {
            let x = values[col.as_usize()];
            if !coeff.is_finite() || !x.is_finite() || !neumaier_add(&mut sum, &mut comp, coeff * x)
            {
                return None;
            }
        }
        let act = sum + comp;
        let low_viol = bound_viol(row.lhs, act, row.lhs == f64::NEG_INFINITY);
        let high_viol = bound_viol(act, row.rhs, row.rhs == f64::INFINITY);
        if !act.is_finite() || low_viol.max(high_viol) > FEAS_TOL {
            return None;
        }
    }

    if !orig_problem.obj_offset.is_finite() {
        return None;
    }
    let (mut obj_sum, mut obj_comp) = (orig_problem.obj_offset, 0.0_f64);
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

#[inline]
fn eval_lp_min_obj(lp: &LpProblem, x: &[f64]) -> f64 {
    lp.obj
        .iter()
        .zip(x.iter())
        .fold(lp.min_obj_offset, |acc, (&c, &v)| acc + c * v)
}

/// Computes a rounded integer value for variable `j` under strategy `0..4`.
#[inline]
fn round_var_for_strategy(ctx: &HeurCtx<'_>, j: usize, x: f64, strategy: u8) -> f64 {
    let rounded = match strategy {
        0 => x.round(),
        1 if ctx.up_locks[j] < ctx.down_locks[j] => x.ceil(),
        1 if ctx.down_locks[j] < ctx.up_locks[j] || ctx.lp.obj[j] >= 0.0 => x.floor(),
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
    let mut seen = crate::search::local_model::StampList::new(lp.num_rows, 64);
    for (j, var) in reduced.vars.iter().enumerate() {
        if matches!(var.var_type, VarType::Binary | VarType::Integer)
            && (cur_ub[j] - cur_lb[j]).abs() > 1e-9
        {
            for &r in &lp.col_rows[lp.col_starts[j]..lp.col_starts[j + 1]] {
                seen.insert(r);
            }
        }
    }
    seen.items
}

fn repair_bounds_screened_infeasible(
    lp: &LpProblem,
    touched_rows: &[usize],
    lb: &[f64],
    ub: &[f64],
    cutoff: Option<f64>,
) -> bool {
    let row_bad = touched_rows.iter().any(|&r| {
        let (s, e) = (lp.row_starts[r], lp.row_starts[r + 1]);
        crate::work::add((e - s) as u64);
        row_activity_contradicts(
            &lp.row_cols[s..e],
            &lp.row_vals[s..e],
            lb,
            ub,
            lp.row_lhs[r],
            lp.row_rhs[r],
        )
    });
    row_bad
        || cutoff.is_some_and(|c| {
            crate::work::add(lp.num_cols as u64);
            obj_lower_bound_exceeds_cutoff(lp.min_obj_offset, &lp.obj, lb, ub, c)
        })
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
) -> Option<(f64, f64, Vec<f64>)> {
    if ctx.max_repair_iters == 0
        || ctx.budget.is_stopped()
        || ctx.budget.lp_iters_exceeded(*lp_iters_used)
    {
        return None;
    }
    let (repair_lb, repair_ub) = work;
    fill_fixed_int_bounds(
        ctx.reduced,
        ctx.cur_lb,
        ctx.cur_ub,
        cand,
        repair_lb,
        repair_ub,
    );
    let cutoff = imp_limit(cur_best_min, false);
    if repair_bounds_screened_infeasible(ctx.lp, touched_rows, repair_lb, repair_ub, cutoff) {
        return None;
    }
    let cfg = LpRepairCfg {
        budget: ctx.budget,
        seed: ctx.seed,
        max_iters_cap: ctx.max_repair_iters as usize,
        dual_obj_cutoff: cutoff,
        min_obj_limit: cutoff,
    };
    ctx.view()
        .solve_lp_repair(
            lp_solver,
            (repair_lb, repair_ub),
            None,
            Some(ctx.basis),
            cfg,
            lp_iters_used,
        )
        .map(|sol| (sol.inc.orig_obj, sol.inc.min_obj, sol.inc.orig_sol))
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
        if matches!(var.var_type, VarType::Binary | VarType::Integer) {
            let x = base_cand[j];
            if (x - x.round()).abs() <= INT_TOL {
                base_cand[j] = x.round().clamp(ctx.cur_lb[j], ctx.cur_ub[j]);
            } else {
                frac_ints.push(j);
            }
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

    let use_shifted =
        enable_shifted_rounding && frac_ints.len() <= 2_000 && ctx.lp.row_vals.len() <= 500_000;
    let num_strategies: u8 = if use_shifted { 5 } else { 4 };
    let (mut best, mut cand) = (None, base_cand.clone());
    let mut tried: Vec<Vec<f64>> = Vec::with_capacity(usize::from(num_strategies));
    let (mut repair_lb, mut repair_ub, mut touched_rows) = (Vec::new(), Vec::new(), None);

    for strategy in 0..num_strategies {
        let frac_vals = if strategy == 4 {
            round_activity_shifted(ctx, &base_cand, &frac_ints, &mut cand)
        } else {
            frac_ints
                .iter()
                .map(|&j| {
                    cand[j] = round_var_for_strategy(ctx, j, base_cand[j], strategy);
                    cand[j]
                })
                .collect()
        };
        if tried.contains(&frac_vals) {
            continue;
        }
        tried.push(frac_vals);
        if !has_continuous
            && cur_best_min.is_some_and(|b| eval_lp_min_obj(ctx.lp, &cand) >= b - 1e-7)
        {
            continue;
        }
        if let Some(inc) = ctx.view().verify_orig(ctx.map.unmap_solution(&cand), None) {
            if cur_best_min.is_none_or(|b| inc.min_obj < b - 1e-7) {
                cur_best_min = Some(inc.min_obj);
                best = Some((inc.orig_obj, inc.orig_sol));
            }
            continue;
        }
        if has_continuous {
            let rows = touched_rows.get_or_insert_with(|| {
                collect_integer_touched_rows(ctx.reduced, ctx.lp, ctx.cur_lb, ctx.cur_ub)
            });
            if let Some((orig_obj, min_obj, orig_rep)) = repair_rounded_candidate(
                ctx,
                lp_solver,
                &cand,
                cur_best_min,
                (&mut repair_lb, &mut repair_ub),
                rows,
                lp_iters_used,
            ) {
                cur_best_min = Some(min_obj);
                best = Some((orig_obj, orig_rep));
            }
        }
    }
    best
}

struct PolishState {
    polish_lb: Vec<f64>,
    polish_ub: Vec<f64>,
    best_min_obj: f64,
    best: Option<crate::search::local_model::VerifiedInc>,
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

    let (mut polish_lb, mut polish_ub) = (ctx.lean_lp.col_lb.clone(), ctx.lean_lp.col_ub.clone());
    let mut int_cols = Vec::new();
    for (j, var) in ctx.reduced.vars.iter().enumerate() {
        if matches!(var.var_type, VarType::Binary | VarType::Integer) {
            let val = ctx.inc_orig_sol[ctx.map.reduced_to_orig[j]].round();
            (polish_lb[j], polish_ub[j]) = (val, val);
            int_cols.push(j);
        }
    }
    let base_max_iters = ctx.budget.remaining_lp_iters(*lp_iters_used, 2_000) as u64;
    if int_cols.is_empty() || base_max_iters == 0 {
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

    let mut st = PolishState {
        polish_lb,
        polish_ub,
        best_min_obj: to_min_obj(
            ctx.orig_problem.obj_sense,
            ctx.orig_problem.eval_obj(ctx.inc_orig_sol),
        ),
        best: None,
        cur_basis: base_sol.basis,
        cur_rc: base_sol.reduced_costs,
    };
    let view = ProblemView {
        orig_problem: ctx.orig_problem,
        reduced: ctx.reduced,
        map: ctx.map,
    };
    if let Some(inc) =
        view.verify_reduced(&base_sol.primal, imp_limit(Some(st.best_min_obj), false))
    {
        st.best_min_obj = inc.min_obj;
        st.best = Some(inc);
    }

    for _ in 0..3u8 {
        if ctx.budget.is_time_exceeded()
            || ctx.budget.lp_iters_exceeded(*lp_iters_used)
            || !run_polish_1opt_pass(ctx, view, &int_cols, &mut st, lean_solver, lp_iters_used)
        {
            break;
        }
    }

    st.best.map(|inc| (inc.orig_obj, inc.orig_sol))
}

fn run_polish_1opt_pass(
    ctx: &PolishCtx<'_>,
    view: ProblemView<'_>,
    int_cols: &[usize],
    st: &mut PolishState,
    lean_solver: &mut DualSimplexSolver,
    lp_iters_used: &mut u64,
) -> bool {
    let mut candidates: Vec<(usize, f64, f64)> = Vec::new();
    for &j in int_cols {
        let (val, rc, c) = (st.polish_lb[j], st.cur_rc[j], ctx.lean_lp.obj[j]);
        for (alt, in_bounds, sign) in [
            (val - 1.0, val - 1.0 >= ctx.lean_lp.col_lb[j] - 1e-9, 1.0),
            (val + 1.0, val + 1.0 <= ctx.lean_lp.col_ub[j] + 1e-9, -1.0),
        ] {
            let score = (sign * rc).max(0.0) + 0.5 * (sign * c).max(0.0);
            if in_bounds && score > 1e-6 {
                candidates.push((j, alt, score));
            }
        }
    }
    candidates.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

    let mut improved_in_pass = false;
    for (j, alt_val, _) in candidates.into_iter().take(200) {
        if ctx.budget.is_time_exceeded() || ctx.budget.lp_iters_exceeded(*lp_iters_used) {
            break;
        }
        let old_val = st.polish_lb[j];
        (st.polish_lb[j], st.polish_ub[j]) = (alt_val, alt_val);
        let cfg = LpRepairCfg {
            budget: ctx.budget,
            seed: ctx.seed,
            max_iters_cap: 250,
            dual_obj_cutoff: Some(st.best_min_obj - 1e-6),
            min_obj_limit: imp_limit(Some(st.best_min_obj), false),
        };
        if let Some(sol) = view.solve_lp_repair(
            lean_solver,
            (&st.polish_lb, &st.polish_ub),
            None,
            Some(&st.cur_basis),
            cfg,
            lp_iters_used,
        ) {
            st.best_min_obj = sol.inc.min_obj;
            st.best = Some(sol.inc);
            (st.cur_basis, st.cur_rc) = (sol.basis, sol.reduced_costs);
            improved_in_pass = true;
            continue;
        }
        (st.polish_lb[j], st.polish_ub[j]) = (old_val, old_val);
    }
    improved_in_pass
}

pub(super) fn round_activity_shifted(
    ctx: &HeurCtx<'_>,
    base_cand: &[f64],
    frac_ints: &[usize],
    cand: &mut [f64],
) -> Vec<f64> {
    let mut act =
        compute_lp_activities(ctx.lp, base_cand).unwrap_or_else(|| vec![0.0_f64; ctx.lp.num_rows]);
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
        let (cs, ce) = (ctx.lp.col_starts[j], ctx.lp.col_starts[j + 1]);
        let chosen = if (cl - fl).abs() <= 1e-9 {
            fl
        } else {
            let (mut v_fl, mut v_cl) = (0.0_f64, 0.0_f64);
            for pos in cs..ce {
                let (r, a) = (ctx.lp.col_rows[pos], ctx.lp.col_vals[pos]);
                let (lhs, rhs) = (ctx.lp.row_lhs[r], ctx.lp.row_rhs[r]);
                v_fl += raw_row_violation(act[r] + a * (fl - x), lhs, rhs);
                v_cl += raw_row_violation(act[r] + a * (cl - x), lhs, rhs);
            }
            if v_fl + 1e-7 < v_cl
                || ((v_fl - v_cl).abs() <= 1e-7 && ctx.lp.obj[j] * (fl - cl) <= 0.0)
            {
                fl
            } else {
                cl
            }
        };
        cand[j] = chosen;
        let delta = chosen - x;
        for pos in cs..ce {
            act[ctx.lp.col_rows[pos]] += ctx.lp.col_vals[pos] * delta;
        }
    }
    frac_ints.iter().map(|&j| cand[j]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::presolve::PresolveMap;
    use crate::problem::{ConstraintRow, ObjSense, Variable};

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
