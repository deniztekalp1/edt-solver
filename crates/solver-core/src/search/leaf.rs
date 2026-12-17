//! Verification and exact unscaled LP repair for integer-feasible LP leaves,
//! plus live `--features paranoia` node-containment checks.

use crate::budget::Budget;
use crate::index::NodeId;
use crate::lp::{DualSimplexSolver, LpConfig, LpProblem, LpSolution, LpStatus};
use crate::paranoia::DebugSolution;
use crate::presolve::PresolveMap;
use crate::problem::MipProblem;
use crate::search::heuristics::{polish_reduced_solution, verify_original_solution};
use crate::search::root::{RootEnv, RootState};
use crate::search::types::{
    SearchOutput, gap_closed, has_sub_int_fractional, is_integer_feasible, node_safe_dual,
    to_min_obj,
};
use crate::stats::{LpTelemetry, SolveStatus, TraceEvent};

/// Result of verifying (and if needed, unscaled-repairing) an integer-feasible LP leaf.
pub(super) enum IntegralLeafOutcome {
    Verified(Vec<f64>),
    Infeasible,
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

/// Node variable bounds and valid dual bound passed into [`resolve_integral_leaf`].
#[derive(Clone, Copy)]
pub(super) struct LeafBounds<'a> {
    pub(super) lb: &'a [f64],
    pub(super) ub: &'a [f64],
    pub(super) safe_min_dual: f64,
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

/// Verifies an integer-feasible LP leaf against `orig_problem`.
///
/// Fast path checks the polished LP primal directly. If scaled-LP residuals exceed
/// `verify_original_solution`'s unscaled tolerance (`1e-6`), re-solves the node LP
/// unscaled with `1e-9` tolerances so valid optima are recovered and unverified
/// leaves are never silently fathomed.
pub(super) fn resolve_integral_leaf(
    ctx: &LeafVerifyCtx<'_>,
    bounds: LeafBounds<'_>,
    lp_sol: &LpSolution,
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> IntegralLeafOutcome {
    if let Some((orig_vals, _)) =
        try_polish_and_verify(ctx.orig_problem, ctx.reduced, ctx.map, &lp_sol.primal)
    {
        return IntegralLeafOutcome::Verified(orig_vals);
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

    let mut eff_safe_min_dual = bounds.safe_min_dual;
    match tight.status {
        LpStatus::Infeasible => return IntegralLeafOutcome::Infeasible,
        LpStatus::Optimal => {
            eff_safe_min_dual = node_safe_dual(
                &tight,
                eff_safe_min_dual,
                ctx.orig_problem.obj_sense,
                ctx.obj_is_integral,
            );
            if !is_integer_feasible(&tight.primal, ctx.int_vars) {
                return IntegralLeafOutcome::Fractional {
                    lp_sol: Box::new(tight),
                    incumbent: None,
                };
            }
            if let Some((orig_vals, _)) =
                try_polish_and_verify(ctx.orig_problem, ctx.reduced, ctx.map, &tight.primal)
            {
                return IntegralLeafOutcome::Verified(orig_vals);
            }
        }
        _ => {}
    }

    let ref_primal = if tight.status == LpStatus::Optimal {
        &tight.primal
    } else {
        &lp_sol.primal
    };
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
        &mut unscaled,
        (&fix_lb, &fix_ub),
        Some(&lp_sol.basis),
        ctx.budget,
        ctx.seed.wrapping_add(1),
        (lp_iters, lp_tel),
    );
    let mut incumbent = None;
    if fixed_sol.status == LpStatus::Optimal
        && let Some((orig_vals, orig_obj)) =
            try_polish_and_verify(ctx.orig_problem, ctx.reduced, ctx.map, &fixed_sol.primal)
    {
        let min_obj = to_min_obj(ctx.orig_problem.obj_sense, orig_obj);
        if all_ints_already_fixed || gap_closed(min_obj, eff_safe_min_dual) {
            return IntegralLeafOutcome::Verified(orig_vals);
        }
        incumbent = Some(orig_vals);
    }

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

fn tighten_root_dual(st: &mut RootState, restart_idx: u32, dual: f64) {
    let valid_dual = match (restart_idx > 0, st.inc.min_obj) {
        (true, Some(bm)) => dual.min(bm),
        _ => dual,
    };
    st.root_min_dual = st.root_min_dual.max(valid_dual);
}

fn finish_infeasible_root(
    st: &mut RootState,
    restart_idx: u32,
    extra_cuts_s: f64,
) -> Box<SearchOutput> {
    st.metrics.cuts_s += extra_cuts_s;
    st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
    let (status, pb, db, s) = if restart_idx > 0 && st.inc.orig_obj.is_some() {
        (
            SolveStatus::Optimal,
            st.inc.orig_obj,
            st.inc.orig_obj,
            st.inc.orig_sol.take(),
        )
    } else {
        (SolveStatus::Infeasible, None, None, None)
    };
    Box::new(
        st.metrics
            .clone()
            .finish(status, pb, db, s, 1, std::mem::take(&mut st.trace)),
    )
}

/// Verifies (and unscaled-repairs if needed) an integer-feasible root LP solution.
pub(super) fn try_finish_integral_root(
    env: &RootEnv<'_>,
    st: &mut RootState,
    lp: &LpProblem,
    sol: &mut LpSolution,
    int_vars: &[usize],
    restart_meta: (u32, f64),
) -> Option<Box<SearchOutput>> {
    let (restart_idx, extra_cuts_s) = restart_meta;
    if !is_integer_feasible(&sol.primal, int_vars) {
        return None;
    }
    let root_min_dual = sol.safe_dual_bound.map_or_else(
        || to_min_obj(env.orig_problem.obj_sense, sol.obj_value) - 1e-6,
        |d| d.to_min(env.orig_problem.obj_sense).value(),
    );
    let leaf_ctx = LeafVerifyCtx {
        orig_problem: env.orig_problem,
        reduced: &st.reduced,
        map: &st.map,
        lp,
        int_vars,
        obj_is_integral: env.obj_is_integral,
        budget: env.budget,
        seed: env.config.seed,
    };
    let bounds = LeafBounds {
        lb: &lp.col_lb,
        ub: &lp.col_ub,
        safe_min_dual: root_min_dual,
    };
    let orig_vals = match resolve_integral_leaf(
        &leaf_ctx,
        bounds,
        sol,
        &mut st.metrics.lp_iters,
        &mut st.metrics.telemetry.lp,
    ) {
        IntegralLeafOutcome::Verified(vals) => vals,
        IntegralLeafOutcome::Infeasible => {
            return Some(finish_infeasible_root(st, restart_idx, extra_cuts_s));
        }
        IntegralLeafOutcome::Fractional {
            lp_sol: tight_sol,
            incumbent,
        } => {
            if let Some(vals) = incumbent {
                st.inc
                    .try_accept(env.orig_problem, vals, NodeId(0), env.budget, &mut st.trace);
            }
            let tight_dual = node_safe_dual(
                &tight_sol,
                root_min_dual,
                env.orig_problem.obj_sense,
                env.obj_is_integral,
            );
            tighten_root_dual(st, restart_idx, tight_dual);
            *sol = *tight_sol;
            return None;
        }
        IntegralLeafOutcome::Unresolved {
            incumbent,
            safe_min_dual,
        } => {
            if let Some(vals) = incumbent {
                st.inc
                    .try_accept(env.orig_problem, vals, NodeId(0), env.budget, &mut st.trace);
            }
            tighten_root_dual(st, restart_idx, safe_min_dual);
            return None;
        }
    };
    let accepted = st.inc.try_accept(
        env.orig_problem,
        orig_vals,
        NodeId(0),
        env.budget,
        &mut st.trace,
    );
    if !(accepted || (restart_idx > 0 && st.inc.orig_obj.is_some())) {
        return None;
    }
    let obj = st.inc.orig_obj.unwrap_or(sol.obj_value);
    st.metrics.cuts_s += extra_cuts_s;
    st.metrics.telemetry.search.nodes_integral += 1;
    if restart_idx == 0 {
        st.trace.push(TraceEvent::RootBound {
            dual_bound: obj,
            elapsed_s: env.budget.elapsed_secs(),
        });
    }
    Some(Box::new(st.metrics.clone().finish(
        SolveStatus::Optimal,
        Some(obj),
        Some(obj),
        st.inc.orig_sol.take(),
        1,
        std::mem::take(&mut st.trace),
    )))
}

/// Returns `true` iff `debug_sol` is strictly better than the current incumbent and lies in `[lb, ub]`.
#[inline]
pub(super) fn debug_sol_in_node(
    debug_sol: Option<&DebugSolution>,
    orig_problem: &MipProblem,
    reduced_to_orig: &[usize],
    inc_min_obj: Option<f64>,
    bounds: (&[f64], &[f64]),
) -> bool {
    debug_sol.is_some_and(|dbg| {
        let better = inc_min_obj.is_none_or(|bm| dbg.min_obj(orig_problem) < bm - 1e-5);
        better && dbg.in_reduced_box(reduced_to_orig, bounds.0, bounds.1)
    })
}

/// Checks under `--features paranoia` that a node containing a strictly better `debug_sol`
/// is not pruned by FBBT, LP infeasibility, dual cutoff, or an invalid dual bound.
pub(super) fn paranoia_assert_node_not_pruned(dbg_in_node: bool, context: &str) {
    #[cfg(feature = "paranoia")]
    assert!(
        !dbg_in_node,
        "PARANOIA: {context} pruned a B&B node containing a strictly better debug_sol"
    );
    #[cfg(not(feature = "paranoia"))]
    let _ = (dbg_in_node, context);
}

/// Checks under `--features paranoia` that a strictly better `debug_sol` is preserved after bound tightening.
pub(super) fn paranoia_check_node_bounds(
    dbg_in_node: bool,
    debug_sol: Option<&DebugSolution>,
    orig_problem: &MipProblem,
    reduced_to_orig: &[usize],
    inc_min_obj: Option<f64>,
    bounds: (&[f64], &[f64]),
    context: &str,
) {
    #[cfg(feature = "paranoia")]
    if dbg_in_node && let Some(dbg) = debug_sol {
        let better = inc_min_obj.is_none_or(|bm| dbg.min_obj(orig_problem) < bm - 1e-5);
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
        inc_min_obj,
        bounds,
        context,
    );
}
