//! Unified B&B node evaluation (bound reconstruction, FBBT, LP solve + retry, and worker execution)
//! shared by both the 1-thread serial loop and the deterministic batch-parallel workers.

use crate::budget::Budget;
use crate::index::NodeId;
use crate::lp::{Basis, DualSimplexSolver, LpConfig, LpProblem, LpSolution, LpStatus};
use crate::search::branching::BranchDecision;
use crate::search::conflict_trail::apply_node_bounds_trailed;
use crate::search::leaf::{
    IntegralLeafOutcome, LeafBounds, LeafVerifyCtx, debug_sol_in_node,
    paranoia_assert_node_not_pruned, paranoia_check_node_bounds, resolve_integral_leaf,
};
use crate::search::restart::{
    apply_sb_common_deductions, pop_adaptive_serial_node, push_domain_fixed_child,
    push_serial_branch_children, select_tree_branch_decision,
};
use crate::search::root_heuristics::run_serial_node_heuristics;
use crate::search::submip::try_serial_local_rc_fix;
use crate::search::types::{
    BoundChange, BranchParentMeta, SearchNode, gap_closed, is_integer_feasible, node_safe_dual,
    to_min_obj,
};
use crate::search::worker::{NodeLpOut, solve_unscaled_fallback};
use crate::search::{ABS_GAP_TOL, LoopControl, TreeEnv, TreeState, check_stop_limits};
use crate::stats::SolveStatus;
use std::sync::Arc;

/// Builds the node LP configuration with optional objective cutoff.
pub(super) fn build_node_lp_config(
    budget: Budget,
    lp_iters: u64,
    seed: u64,
    inc_min_obj: Option<f64>,
    obj_is_integral: bool,
) -> LpConfig {
    LpConfig {
        max_iters: budget.remaining_lp_iters(lp_iters, 25_000) as u64,
        time_limit_s: budget.lp_time_limit_s(f64::INFINITY),
        seed,
        dual_obj_cutoff: inc_min_obj.map(|b| {
            if obj_is_integral {
                b - 0.999
            } else {
                b - ABS_GAP_TOL * 0.5
            }
        }),
        ..LpConfig::default()
    }
}

/// Solves a node LP with warm-start, cold scaled retry, and unscaled fallback on `NumericalError`.
pub(super) fn solve_node_lp_with_retry(
    lp_solver: &mut DualSimplexSolver,
    lp: &LpProblem,
    bounds: (&[f64], &[f64]),
    basis: Option<&Basis>,
    lp_cfg: &LpConfig,
    budget: Budget,
) -> NodeLpOut {
    let mut lp_sol = lp_solver.solve_with_bounds(bounds.0, bounds.1, basis, lp_cfg);
    let mut iters = lp_sol.iters;
    let mut extra_tel = None;
    if lp_sol.status != LpStatus::NumericalError {
        return NodeLpOut {
            sol: lp_sol,
            iters,
            recovered: false,
            extra_tel,
        };
    }
    if basis.is_some() && !budget.is_time_exceeded() {
        let rem = lp_cfg.max_iters.saturating_sub(iters);
        if rem > 0 {
            let retry_cfg = LpConfig {
                max_iters: rem,
                time_limit_s: budget.lp_time_limit_s(lp_cfg.time_limit_s),
                use_scaling: true,
                ..lp_cfg.clone()
            };
            lp_sol = lp_solver.solve_with_bounds(bounds.0, bounds.1, None, &retry_cfg);
            iters += lp_sol.iters;
        }
    }
    if lp_sol.status == LpStatus::NumericalError && !budget.is_time_exceeded() {
        let rem = lp_cfg.max_iters.saturating_sub(iters);
        if rem > 0 {
            let (mut unscaled, sol) = solve_unscaled_fallback(lp, bounds, lp_cfg, rem, budget);
            iters += sol.iters;
            extra_tel = Some(unscaled.take_telemetry());
            lp_sol = sol;
        }
    }
    let recovered = matches!(
        lp_sol.status,
        LpStatus::Optimal | LpStatus::DualCutoff | LpStatus::Infeasible
    );
    NodeLpOut {
        sol: lp_sol,
        iters,
        recovered,
        extra_tel,
    }
}

enum SerialPop {
    Node(SearchNode),
    Continue,
    Break,
}

fn pop_next_serial_node(env: &TreeEnv<'_>, st: &mut TreeState) -> SerialPop {
    let Some(node) = pop_adaptive_serial_node(st) else {
        return SerialPop::Break;
    };

    if let Some(best_min) = st.inc.min_obj
        && gap_closed(best_min, node.dual_bound)
    {
        if st.plunge_steps == 0
            && st
                .open_nodes
                .peek()
                .is_none_or(|n2| gap_closed(best_min, n2.dual_bound))
        {
            st.metrics.telemetry.search.nodes_pruned_bound += 1 + st.open_nodes.len() as u64;
            st.open_nodes.clear();
            return SerialPop::Break;
        }
        st.metrics.telemetry.search.nodes_pruned_bound += 1;
        st.plunge_steps = 0;
        return SerialPop::Continue;
    }

    if check_stop_limits(env, st) {
        st.open_nodes.push(node);
        return SerialPop::Break;
    }
    st.nodes_processed += 1;
    crate::work::add((st.lp.num_rows + st.lp.num_cols + 64) as u64);
    let max_d = &mut st.metrics.telemetry.search.max_depth;
    *max_d = (*max_d).max(node.depth as usize);
    if env.config.verbose && st.nodes_processed - st.last_log_nodes >= 500 {
        st.last_log_nodes = st.nodes_processed;
        eprintln!(
            "nodes={} open={} dual={:.6} primal={:?} iters={} t={:.2}s",
            st.nodes_processed,
            st.open_nodes.len(),
            st.lp
                .to_orig_obj(st.current_dual_bound(Some(node.dual_bound))),
            st.inc.orig_obj,
            st.metrics.lp_iters,
            env.budget.elapsed_secs()
        );
    }
    SerialPop::Node(node)
}

fn handle_serial_fbbt_infeasible(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    node: &SearchNode,
    dbg_in_node: bool,
    learn_conflict: bool,
) -> LoopControl {
    paranoia_assert_node_not_pruned(dbg_in_node, "node_fbbt_infeasible");
    st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
    if learn_conflict && st.handle_fbbt_infeasible(env, node) {
        st.open_nodes.clear();
        st.active_plunge = None;
        return LoopControl::Break;
    }
    st.plunge_steps = 0;
    LoopControl::Continue
}

pub(super) fn run_serial_node_step(env: &TreeEnv<'_>, st: &mut TreeState) -> LoopControl {
    let work_before = st.replay.is_some().then(crate::work::current).unwrap_or(0);
    let node = match pop_next_serial_node(env, st) {
        SerialPop::Node(n) => n,
        SerialPop::Continue => return LoopControl::Continue,
        SerialPop::Break => return LoopControl::Break,
    };

    if !apply_node_bounds_trailed(
        &st.root_lb,
        &st.root_ub,
        &node.bound_changes,
        &mut st.node_lb,
        &mut st.node_ub,
        &mut st.fbbt.trail,
    ) {
        st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
        st.plunge_steps = 0;
        return LoopControl::Continue;
    }

    let dbg_in_node = debug_sol_in_node(
        env.debug_sol,
        env.orig_problem,
        &st.map.reduced_to_orig,
        st.inc.min_obj,
        (&st.node_lb, &st.node_ub),
    );

    match propagate_serial_node_domains(env, st, &node, dbg_in_node) {
        DomainProp::Feasible => {}
        DomainProp::FbbtInfeasible => {
            return handle_serial_fbbt_infeasible(env, st, &node, dbg_in_node, true);
        }
        DomainProp::SymmetryPruned => {
            return handle_serial_fbbt_infeasible(env, st, &node, dbg_in_node, false);
        }
    }
    paranoia_check_node_bounds(
        dbg_in_node,
        env.debug_sol,
        env.orig_problem,
        &st.map.reduced_to_orig,
        st.inc.min_obj,
        (&st.node_lb, &st.node_ub),
        "node_fbbt_propagate",
    );

    let lp_cfg = build_node_lp_config(
        env.budget,
        st.metrics.lp_iters,
        env.config.seed,
        st.inc.min_obj,
        env.obj_is_integral,
    );
    let lp_out = solve_node_lp_with_retry(
        &mut st.lp_solver,
        &st.lp,
        (&st.node_lb, &st.node_ub),
        node.basis.as_deref(),
        &lp_cfg,
        env.budget,
    );
    st.metrics.lp_iters += lp_out.iters;
    if let Some(tel) = lp_out.extra_tel {
        st.metrics.telemetry.lp.merge(&tel);
    }
    if lp_out.recovered {
        st.metrics.telemetry.search.numerical_recoveries += 1;
    }
    st.record_serial_replay(
        &node,
        lp_cfg.dual_obj_cutoff.is_some(),
        &lp_out,
        work_before,
    );
    let lp_sol = lp_out.sol;

    match lp_sol.status {
        LpStatus::Infeasible => {
            return handle_serial_lp_infeasible(
                env,
                st,
                &node,
                lp_sol.farkas_ray.as_deref(),
                dbg_in_node,
            );
        }
        LpStatus::TimeLimit | LpStatus::IterationLimit => {
            st.open_nodes.push(node);
            st.incomplete = true;
            st.stop_reason = serial_lp_stop_reason(env.budget, st.metrics.lp_iters, lp_sol.status);
            return LoopControl::Break;
        }
        LpStatus::NumericalError | LpStatus::Unbounded => {
            st.plunge_steps = 0;
            return if st.record_unresolved_node(node) {
                LoopControl::Break
            } else {
                LoopControl::Continue
            };
        }
        LpStatus::DualCutoff | LpStatus::Optimal => {}
    }

    process_optimal_serial_node(env, st, node, lp_sol, dbg_in_node)
}

fn serial_lp_stop_reason(budget: Budget, lp_iters: u64, status: LpStatus) -> SolveStatus {
    if budget.is_work_exceeded() {
        SolveStatus::WorkLimit
    } else if budget.lp_iters_exceeded(lp_iters) || status == LpStatus::IterationLimit {
        SolveStatus::IterationLimit
    } else {
        SolveStatus::TimeLimit
    }
}

fn handle_serial_lp_infeasible(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    node: &SearchNode,
    farkas_ray: Option<&[(usize, f64)]>,
    dbg_in_node: bool,
) -> LoopControl {
    paranoia_assert_node_not_pruned(dbg_in_node, "node_lp_infeasible");
    st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
    let (w_lb, w_ub) = (st.node_lb.clone(), st.node_ub.clone());
    if st.handle_lp_infeasible(env, node, farkas_ray, (&w_lb, &w_ub), true) {
        st.open_nodes.clear();
        st.active_plunge = None;
        return LoopControl::Break;
    }
    st.plunge_steps = 0;
    LoopControl::Continue
}

fn handle_serial_integral_leaf(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    node_meta: (NodeId, u32),
    lp_sol: &mut LpSolution,
    bounds_pair: (&mut f64, &mut f64),
    dbg_in_node: bool,
) -> Option<LoopControl> {
    let (node_id, depth) = node_meta;
    let (node_lp_min_obj, node_safe_min_dual) = bounds_pair;
    let leaf_ctx = LeafVerifyCtx {
        orig_problem: env.orig_problem,
        reduced: &st.reduced,
        map: &st.map,
        lp: &st.lp,
        int_vars: &st.int_vars,
        obj_is_integral: env.obj_is_integral,
        budget: env.budget,
        seed: env.config.seed,
    };
    let bounds = LeafBounds {
        lb: &st.node_lb,
        ub: &st.node_ub,
        safe_min_dual: *node_safe_min_dual,
        inc_min_obj: st.inc.min_obj,
    };
    match resolve_integral_leaf(
        &leaf_ctx,
        bounds,
        lp_sol,
        &mut st.metrics.lp_iters,
        &mut st.metrics.telemetry.lp,
    ) {
        IntegralLeafOutcome::Verified(orig_vals) => {
            st.try_accept_incumbent(env.orig_problem, orig_vals, node_id, env.budget);
            st.metrics.telemetry.search.nodes_integral += 1;
            if !st.maybe_propagate_global_units() {
                st.open_nodes.clear();
                st.active_plunge = None;
                return Some(LoopControl::Break);
            }
            st.plunge_steps = 0;
            Some(LoopControl::Continue)
        }
        IntegralLeafOutcome::Infeasible => {
            paranoia_assert_node_not_pruned(dbg_in_node, "integral_leaf_unscaled_infeasible");
            st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
            st.plunge_steps = 0;
            Some(LoopControl::Continue)
        }
        IntegralLeafOutcome::PrunedByBound(db) => {
            *node_safe_min_dual = (*node_safe_min_dual).max(db);
            paranoia_assert_node_not_pruned(dbg_in_node, "integral_leaf_safe_dual_cutoff");
            st.metrics.telemetry.search.nodes_pruned_bound += 1;
            st.plunge_steps = 0;
            Some(LoopControl::Continue)
        }
        IntegralLeafOutcome::Fractional {
            lp_sol: tight_sol,
            incumbent,
        } => {
            if let Some(orig_vals) = incumbent {
                st.try_accept_incumbent(env.orig_problem, orig_vals, node_id, env.budget);
            }
            *lp_sol = *tight_sol;
            *node_lp_min_obj = to_min_obj(env.orig_problem.obj_sense, lp_sol.obj_value);
            *node_safe_min_dual = node_safe_dual(
                lp_sol,
                *node_safe_min_dual,
                env.orig_problem.obj_sense,
                env.obj_is_integral,
            );
            if st
                .inc
                .min_obj
                .is_some_and(|bm| gap_closed(bm, *node_safe_min_dual))
            {
                st.metrics.telemetry.search.nodes_pruned_bound += 1;
                st.plunge_steps = 0;
                return Some(LoopControl::Continue);
            }
            None
        }
        IntegralLeafOutcome::Unresolved {
            incumbent,
            safe_min_dual,
        } => {
            if let Some(orig_vals) = incumbent {
                st.try_accept_incumbent(env.orig_problem, orig_vals, node_id, env.budget);
            }
            *node_safe_min_dual = node_safe_min_dual.max(safe_min_dual);
            st.plunge_steps = 0;
            if st.record_unresolved_dual_node(node_id, depth, *node_safe_min_dual) {
                Some(LoopControl::Break)
            } else {
                Some(LoopControl::Continue)
            }
        }
    }
}

fn process_optimal_serial_node(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    node: SearchNode,
    mut lp_sol: LpSolution,
    dbg_in_node: bool,
) -> LoopControl {
    let (mut node_lp_min_obj, mut node_safe_min_dual) = (
        to_min_obj(env.orig_problem.obj_sense, lp_sol.obj_value),
        node_safe_dual(
            &lp_sol,
            node.dual_bound,
            env.orig_problem.obj_sense,
            env.obj_is_integral,
        ),
    );
    if dbg_in_node && let Some(dbg) = env.debug_sol {
        paranoia_assert_node_not_pruned(lp_sol.status == LpStatus::DualCutoff, "node_dual_cutoff");
        dbg.check_min_dual(env.orig_problem, node_safe_min_dual, "node_safe_min_dual");
    }

    if let Some(bvar) = node.branched_var {
        let gain = (node_lp_min_obj - node.parent_lp_obj).max(0.0);
        st.pseudocosts
            .record(bvar, node.branch_dir, gain, node.parent_frac);
        st.pc_var
            .record(bvar, node.branch_dir, gain, node.parent_frac);
    }

    if lp_sol.status == LpStatus::DualCutoff
        || st
            .inc
            .min_obj
            .is_some_and(|bm| gap_closed(bm, node_safe_min_dual))
    {
        st.metrics.telemetry.search.nodes_pruned_bound += 1;
        st.plunge_steps = 0;
        return LoopControl::Continue;
    }

    if is_integer_feasible(&lp_sol.primal, &st.int_vars)
        && let Some(ctrl) = handle_serial_integral_leaf(
            env,
            st,
            (node.id, node.depth),
            &mut lp_sol,
            (&mut node_lp_min_obj, &mut node_safe_min_dual),
            dbg_in_node,
        )
    {
        return ctrl;
    }

    if env.config.enable_heuristics {
        let pruned = run_serial_node_heuristics(env, st, node.id, node_safe_min_dual, &lp_sol);
        st.fathom_unresolved_nodes();
        if pruned {
            st.metrics.telemetry.search.nodes_pruned_bound += 1;
            st.plunge_steps = 0;
            return LoopControl::Continue;
        }
    }

    let mut extra_changes = node.bound_changes;
    if let Some(ctrl) = try_serial_local_rc_fix(env, st, &lp_sol, &mut extra_changes, dbg_in_node) {
        return ctrl;
    }

    branch_serial_node(
        env,
        st,
        (node.id, node.depth),
        (node_lp_min_obj, node_safe_min_dual),
        &lp_sol.primal,
        Arc::new(lp_sol.basis),
        (extra_changes, dbg_in_node),
    )
}

fn branch_serial_node(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    node_meta: (NodeId, u32),
    node_bounds: (f64, f64),
    primal: &[f64],
    child_basis: Arc<Basis>,
    changes_and_dbg: (Vec<BoundChange>, bool),
) -> LoopControl {
    let (node_id, depth) = node_meta;
    let (node_lp_min_obj, node_safe_min_dual) = node_bounds;
    let (mut extra_changes, dbg_in_node) = changes_and_dbg;
    let decision =
        select_tree_branch_decision(env, st, depth, node_lp_min_obj, primal, &child_basis, false);

    match decision {
        BranchDecision::Infeasible => {
            paranoia_assert_node_not_pruned(dbg_in_node, "sb_both_pruned");
            st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
            st.plunge_steps = 0;
        }
        BranchDecision::AllIntegral => {
            st.plunge_steps = 0;
            if st.record_unresolved_dual_node(node_id, depth, node_safe_min_dual) {
                return LoopControl::Break;
            }
        }
        BranchDecision::DomainFixed {
            var,
            is_lower,
            bound,
            from_cutoff,
            cert_dual,
            extra_deductions,
        } => {
            if !apply_sb_common_deductions(
                env,
                st,
                Some(&mut extra_changes),
                &extra_deductions,
                false,
                dbg_in_node,
            ) {
                st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
                st.plunge_steps = 0;
                return LoopControl::Continue;
            }
            let child_dual = node_safe_min_dual.max(cert_dual.unwrap_or(f64::NEG_INFINITY));
            if st.inc.min_obj.is_some_and(|bm| gap_closed(bm, child_dual)) {
                paranoia_assert_node_not_pruned(dbg_in_node, "sb_domain_fixed_dual_cutoff");
                st.metrics.telemetry.search.nodes_pruned_bound += 1;
                st.plunge_steps = 0;
                return LoopControl::Continue;
            }
            extra_changes.push(BoundChange {
                col: var as u32,
                is_lower,
                bound,
                from_rc_fix: from_cutoff,
            });
            push_domain_fixed_child(
                st,
                Some(node_id),
                depth + 1,
                (node_lp_min_obj, child_dual),
                Some(child_basis),
                extra_changes,
                true,
            );
        }
        BranchDecision::Branch {
            var,
            down_cert_dual,
            up_cert_dual,
            extra_deductions,
        } => {
            if !apply_sb_common_deductions(
                env,
                st,
                Some(&mut extra_changes),
                &extra_deductions,
                false,
                dbg_in_node,
            ) {
                st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
                st.plunge_steps = 0;
                return LoopControl::Continue;
            }
            let meta = BranchParentMeta {
                parent_id: node_id,
                bvar: var,
                x_val: primal[var],
                depth,
                dual_bound: node_safe_min_dual,
                parent_lp_obj: node_lp_min_obj,
                basis: &child_basis,
            };
            push_serial_branch_children(
                env,
                st,
                &meta,
                extra_changes,
                (down_cert_dual, up_cert_dual),
            );
        }
    }
    LoopControl::Continue
}

enum DomainProp {
    Feasible,
    FbbtInfeasible,
    SymmetryPruned,
}

fn propagate_serial_node_domains(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    node: &SearchNode,
    dbg_in_node: bool,
) -> DomainProp {
    if !st.fbbt.propagate_trailed(
        &st.reduced,
        &st.lp,
        &mut st.node_lb,
        &mut st.node_ub,
        &node.bound_changes,
        &mut st.conflicts,
    ) {
        return DomainProp::FbbtInfeasible;
    }
    if st.symmetry.has_node_lex_symmetry()
        && !st.symmetry.propagate_node(
            &st.reduced,
            &st.lp,
            &mut st.fbbt,
            &mut st.conflicts,
            (&mut st.node_lb, &mut st.node_ub),
            (dbg_in_node, env.debug_sol, &st.map.reduced_to_orig),
        )
    {
        return DomainProp::SymmetryPruned;
    }
    DomainProp::Feasible
}
