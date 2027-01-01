//! Verification and exact unscaled LP repair for integer-feasible LP leaves,
//! plus live `--features paranoia` node-containment checks.

use crate::budget::Budget;
use crate::lp::{DualSimplexSolver, LpConfig, LpProblem, LpSolution, LpStatus};
use crate::paranoia::DebugSolution;
pub(super) use crate::paranoia::assert_node_not_pruned as paranoia_assert_node_not_pruned;
use crate::presolve::PresolveMap;
use crate::problem::MipProblem;
use crate::search::types::{
    has_sub_int_fractional, is_integer_feasible, node_safe_dual, to_min_obj,
};
use crate::solution::{polish_reduced_solution, verify_original_solution};
use crate::stats::LpTelemetry;
use crate::types::{PrimalBound, min_obj_gap_closed_with_offset};

pub(super) enum IntegralLeafOutcome {
    Verified(Vec<f64>),
    Infeasible,
    PrunedByBound(f64),
    Fractional {
        lp_sol: Box<LpSolution>,
        incumbent: Option<Vec<f64>>,
    },
    Unresolved {
        incumbent: Option<Vec<f64>>,
        safe_min_dual: f64,
    },
}

#[derive(Clone, Copy)]
pub(super) struct LeafVerifyCtx<'a> {
    pub(super) orig_problem: &'a MipProblem,
    pub(super) reduced: &'a MipProblem,
    pub(super) map: &'a PresolveMap,
    pub(super) lp: &'a LpProblem,
    pub(super) int_vars: &'a [usize],
    pub(super) obj_is_integral: bool,
    pub(super) budget: Budget,
    pub(super) seed: u64,
}

#[derive(Clone, Copy)]
pub(super) struct LeafBounds<'a> {
    pub(super) lb: &'a [f64],
    pub(super) ub: &'a [f64],
    pub(super) safe_min_dual: f64,
    pub(super) primal_bound: Option<PrimalBound>,
    pub(super) min_obj_offset: f64,
}

fn try_polish_and_verify(
    orig_problem: &MipProblem,
    reduced: &MipProblem,
    map: &PresolveMap,
    primal: &[f64],
) -> Option<(Vec<f64>, f64)> {
    let mut polished = primal.to_vec();
    polish_reduced_solution(reduced, &mut polished);
    let orig_vals = map.unmap_solution(&polished);
    verify_original_solution(orig_problem, &orig_vals).map(|obj| (orig_vals, obj))
}

fn solve_unscaled_tight(
    unscaled: &mut DualSimplexSolver,
    bounds: (&[f64], &[f64]),
    basis: Option<&crate::lp::Basis>,
    budget: Budget,
    seed: u64,
    work: (&mut u64, &mut LpTelemetry),
) -> LpSolution {
    let (lb, ub) = bounds;
    let (lp_iters, lp_tel) = work;
    let cfg = LpConfig {
        use_scaling: false,
        primal_tol: 1e-9,
        dual_tol: 1e-9,
        max_iters: budget.remaining_lp_iters(*lp_iters, 20_000) as u64,
        time_limit_s: budget.lp_time_limit_s(f64::INFINITY),
        seed,
        ..LpConfig::default()
    };
    let mut sol = unscaled.solve_with_bounds(lb, ub, basis, &cfg);
    *lp_iters += sol.iters;
    lp_tel.merge(&unscaled.take_telemetry());
    if sol.status == LpStatus::NumericalError && basis.is_some() {
        let retry_cfg = LpConfig {
            max_iters: budget.remaining_lp_iters(*lp_iters, 20_000) as u64,
            ..cfg
        };
        sol = unscaled.solve_with_bounds(lb, ub, None, &retry_cfg);
        *lp_iters += sol.iters;
        lp_tel.merge(&unscaled.take_telemetry());
    }
    sol
}

fn leaf_obj_matches(
    sense: crate::problem::ObjSense,
    orig_obj: f64,
    lp_sol: &LpSolution,
    safe_min_dual: f64,
    int_vars: &[usize],
) -> bool {
    let min_obj = to_min_obj(sense, orig_obj);
    let lp_min = to_min_obj(sense, lp_sol.obj_value);
    let ref_min = if safe_min_dual.is_finite() {
        lp_min.min(safe_min_dual)
    } else {
        lp_min
    };
    let tol = 1e-9 * (1.0 + ref_min.abs().max(min_obj.abs()));
    if min_obj <= ref_min + tol {
        return true;
    }
    int_vars
        .iter()
        .all(|&j| (lp_sol.primal[j] - lp_sol.primal[j].round()).abs() <= 1e-12)
}

fn keep_better_incumbent(
    slot: &mut Option<(Vec<f64>, f64)>,
    sense: crate::problem::ObjSense,
    orig_vals: Vec<f64>,
    orig_obj: f64,
) {
    let min_obj = to_min_obj(sense, orig_obj);
    if slot.as_ref().is_none_or(|(_, best)| min_obj < *best) {
        *slot = Some((orig_vals, min_obj));
    }
}

fn try_fixed_int_leaf(
    ctx: &LeafVerifyCtx<'_>,
    bounds: LeafBounds<'_>,
    ref_primal: &[f64],
    basis: &crate::lp::Basis,
    unscaled: &mut DualSimplexSolver,
    work: (&mut u64, &mut LpTelemetry),
) -> (bool, Option<(Vec<f64>, f64)>) {
    let mut fix_lb = bounds.lb.to_vec();
    let mut fix_ub = bounds.ub.to_vec();
    let mut all_ints_already_fixed = true;
    for &j in ctx.int_vars {
        if bounds.ub[j] - bounds.lb[j] >= 0.5 {
            all_ints_already_fixed = false;
        }
        let r = ref_primal[j].round().clamp(bounds.lb[j], bounds.ub[j]);
        fix_lb[j] = r;
        fix_ub[j] = r;
    }
    let fixed_sol = solve_unscaled_tight(
        unscaled,
        (&fix_lb, &fix_ub),
        Some(basis),
        ctx.budget,
        ctx.seed.wrapping_add(1),
        work,
    );
    let verified = if fixed_sol.status == LpStatus::Optimal {
        try_polish_and_verify(ctx.orig_problem, ctx.reduced, ctx.map, &fixed_sol.primal)
    } else {
        None
    };
    (all_ints_already_fixed, verified)
}

pub(super) fn resolve_integral_leaf(
    ctx: &LeafVerifyCtx<'_>,
    bounds: LeafBounds<'_>,
    lp_sol: &LpSolution,
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> IntegralLeafOutcome {
    let sense = ctx.orig_problem.obj_sense;
    let mut best_inc: Option<(Vec<f64>, f64)> = None;
    if let Some((orig_vals, orig_obj)) =
        try_polish_and_verify(ctx.orig_problem, ctx.reduced, ctx.map, &lp_sol.primal)
    {
        if leaf_obj_matches(sense, orig_obj, lp_sol, bounds.safe_min_dual, ctx.int_vars) {
            return IntegralLeafOutcome::Verified(orig_vals);
        }
        keep_better_incumbent(&mut best_inc, sense, orig_vals, orig_obj);
    }

    let mut unscaled = DualSimplexSolver::new(ctx.lp, false);
    let tight = solve_unscaled_tight(
        &mut unscaled,
        (bounds.lb, bounds.ub),
        Some(&lp_sol.basis),
        ctx.budget,
        ctx.seed,
        (lp_iters, lp_tel),
    );

    let eff_safe_min_dual = if matches!(
        tight.status,
        LpStatus::Optimal | LpStatus::DualCutoff | LpStatus::IterationLimit | LpStatus::TimeLimit
    ) {
        node_safe_dual(&tight, bounds.safe_min_dual, sense, ctx.obj_is_integral)
    } else {
        bounds.safe_min_dual
    };
    if tight.status == LpStatus::Infeasible {
        return IntegralLeafOutcome::Infeasible;
    }
    if tight.status == LpStatus::Optimal {
        if !is_integer_feasible(&tight.primal, ctx.int_vars) {
            return IntegralLeafOutcome::Fractional {
                lp_sol: Box::new(tight),
                incumbent: best_inc.map(|(v, _)| v),
            };
        }
        if let Some((orig_vals, orig_obj)) =
            try_polish_and_verify(ctx.orig_problem, ctx.reduced, ctx.map, &tight.primal)
        {
            if leaf_obj_matches(sense, orig_obj, &tight, eff_safe_min_dual, ctx.int_vars) {
                return IntegralLeafOutcome::Verified(orig_vals);
            }
            keep_better_incumbent(&mut best_inc, sense, orig_vals, orig_obj);
        }
    }

    if bounds
        .primal_bound
        .is_some_and(|pb| pb.fathoms_min_dual_with_offset(eff_safe_min_dual, bounds.min_obj_offset))
    {
        return IntegralLeafOutcome::PrunedByBound(eff_safe_min_dual);
    }

    let ref_primal = if tight.status == LpStatus::Optimal {
        &tight.primal
    } else {
        &lp_sol.primal
    };
    let (all_ints_already_fixed, fixed_verified) = try_fixed_int_leaf(
        ctx,
        bounds,
        ref_primal,
        &lp_sol.basis,
        &mut unscaled,
        (lp_iters, lp_tel),
    );
    if let Some((orig_vals, orig_obj)) = fixed_verified {
        let min_obj = to_min_obj(sense, orig_obj);
        let cutoff_only_blocks = bounds
            .primal_bound
            .is_some_and(|pb| pb.cutoff_rejects_candidate(min_obj));
        if all_ints_already_fixed
            || (!cutoff_only_blocks
                && min_obj_gap_closed_with_offset(
                    min_obj,
                    eff_safe_min_dual,
                    bounds.min_obj_offset,
                ))
        {
            return IntegralLeafOutcome::Verified(orig_vals);
        }
        keep_better_incumbent(&mut best_inc, sense, orig_vals, orig_obj);
    }

    let incumbent = best_inc.map(|(v, _)| v);
    let ref_sol = if tight.status == LpStatus::Optimal {
        tight
    } else {
        lp_sol.clone()
    };
    if has_sub_int_fractional(&ref_sol.primal, bounds.lb, bounds.ub, ctx.int_vars) {
        return IntegralLeafOutcome::Fractional {
            lp_sol: Box::new(ref_sol),
            incumbent,
        };
    }

    IntegralLeafOutcome::Unresolved {
        incumbent,
        safe_min_dual: eff_safe_min_dual,
    }
}

/// Returns `true` iff `debug_sol` is strictly better than the current incumbent and lies in `[lb, ub]`.
#[inline]
pub(super) fn debug_sol_in_node(
    debug_sol: Option<&DebugSolution>,
    orig_problem: &MipProblem,
    reduced_to_orig: &[usize],
    primal_bound: Option<PrimalBound>,
    bounds: (&[f64], &[f64]),
) -> bool {
    debug_sol.is_some_and(|dbg| {
        let better = primal_bound
            .is_none_or(|pb| pb.debug_sol_is_strictly_better(dbg.min_obj(orig_problem)));
        better && dbg.in_reduced_box(reduced_to_orig, bounds.0, bounds.1)
    })
}

/// Checks under `--features paranoia` that a strictly better `debug_sol` is preserved after bound tightening.
pub(super) fn paranoia_check_node_bounds(
    dbg_in_node: bool,
    debug_sol: Option<&DebugSolution>,
    orig_problem: &MipProblem,
    reduced_to_orig: &[usize],
    primal_bound: Option<PrimalBound>,
    bounds: (&[f64], &[f64]),
    context: &str,
) {
    #[cfg(feature = "paranoia")]
    if dbg_in_node && let Some(dbg) = debug_sol {
        let better = primal_bound
            .is_none_or(|pb| pb.debug_sol_is_strictly_better(dbg.min_obj(orig_problem)));
        if better {
            dbg.check_reduced_bounds(reduced_to_orig, bounds.0, bounds.1, context);
        }
    }
    #[cfg(not(feature = "paranoia"))]
    let _ = (
        dbg_in_node,
        debug_sol,
        orig_problem,
        reduced_to_orig,
        primal_bound,
        bounds,
        context,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::lp::solve_lp;
    use crate::problem::{ConstraintRow, ObjSense, RowSense, VarType, Variable};

    fn identity_map(n: usize) -> PresolveMap {
        PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: vec![None; n],
            postsolve_ops: Vec::new(),
        }
    }

    #[test]
    fn resolve_integral_leaf_prunes_by_bound_using_tight_safe_dual() {
        let prob = MipProblem::new(
            "leaf_prune_by_tight_dual".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 100.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: 1.0,
                },
                Variable {
                    name: "x2".to_string(),
                    var_type: VarType::Continuous,
                    lb: 1.0,
                    ub: 10.0,
                    obj: 10.0,
                },
            ],
            vec![ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Ge,
                lhs: 5.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1e7, 1.0],
            }],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let lp_sol = solve_lp(&lp, &LpConfig::default());
        assert_eq!(lp_sol.status, LpStatus::Optimal);
        assert!(is_integer_feasible(&lp_sol.primal, &[0]));

        let map = identity_map(3);
        let ctx = LeafVerifyCtx {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            lp: &lp,
            int_vars: &[0],
            obj_is_integral: false,
            budget: Budget::unbounded(),
            seed: 42,
        };
        let bounds = LeafBounds {
            lb: &lp.col_lb,
            ub: &lp.col_ub,
            safe_min_dual: 0.0,
            primal_bound: Some(PrimalBound::Verified(10.0)),
            min_obj_offset: 0.0,
        };
        let mut lp_iters = 0u64;
        let mut lp_tel = LpTelemetry::default();
        let outcome = resolve_integral_leaf(&ctx, bounds, &lp_sol, &mut lp_iters, &mut lp_tel);
        assert!(matches!(outcome, IntegralLeafOutcome::PrunedByBound(_)));
        if let IntegralLeafOutcome::PrunedByBound(db) = outcome {
            assert!(
                db >= 10.0 - 1e-6,
                "expected certified bound >= 10.0, got {db}"
            );
        }
    }

    #[test]
    fn resolve_integral_leaf_certifies_self_optimal_leaf_via_tight_safe_dual() {
        let prob = MipProblem::new(
            "leaf_self_optimal_tight_dual".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 1e-3,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: 1e-7,
                },
                Variable {
                    name: "x2".to_string(),
                    var_type: VarType::Continuous,
                    lb: 1.0,
                    ub: 10.0,
                    obj: 10.0,
                },
            ],
            vec![ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Ge,
                lhs: 5.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1e7, 1.0],
            }],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let lp_sol = solve_lp(&lp, &LpConfig::default());
        assert_eq!(lp_sol.status, LpStatus::Optimal);
        assert!(is_integer_feasible(&lp_sol.primal, &[0]));

        let map = identity_map(3);
        let ctx = LeafVerifyCtx {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            lp: &lp,
            int_vars: &[0],
            obj_is_integral: false,
            budget: Budget::unbounded(),
            seed: 42,
        };
        let bounds = LeafBounds {
            lb: &lp.col_lb,
            ub: &lp.col_ub,
            safe_min_dual: 0.0,
            primal_bound: None,
            min_obj_offset: 0.0,
        };
        let mut lp_iters = 0u64;
        let mut lp_tel = LpTelemetry::default();
        let outcome = resolve_integral_leaf(&ctx, bounds, &lp_sol, &mut lp_iters, &mut lp_tel);
        assert!(matches!(outcome, IntegralLeafOutcome::Verified(_)));
        if let IntegralLeafOutcome::Verified(vals) = outcome {
            assert!(verify_original_solution(&prob, &vals).is_some());
            assert!((vals[0] - 0.0).abs() <= 1e-9);
            assert!((vals[1] - 5.0).abs() <= 1e-6);
        }
    }
}
