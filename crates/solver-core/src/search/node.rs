//! Unified B&B node evaluation (bound reconstruction, FBBT, LP solve + retry, and worker execution)
//! shared by both the 1-thread serial loop and the deterministic batch-parallel workers.

use crate::budget::Budget;
use crate::index::NodeId;
use crate::lp::{Basis, DualSimplexSolver, LpConfig, LpProblem, LpSolution, LpStatus};
use crate::problem::ObjSense;
use crate::search::branching::{BranchChoice, BranchCtx, BranchMut, select_branching_var};
use crate::search::conflict::{ConflictModel, learn_conflict_from_node};
use crate::search::leaf::{
    IntegralLeafOutcome, LeafBounds, LeafVerifyCtx, debug_sol_in_node,
    paranoia_assert_node_not_pruned, paranoia_check_node_bounds, record_unresolved_dual,
    resolve_integral_leaf,
};
use crate::search::node_cuts::{try_serial_local_rc_fix, try_shallow_node_cuts};
use crate::search::repair::run_node_repair_and_crossover;
use crate::search::root_heuristics::run_serial_node_heuristics;
use crate::search::types::{
    BoundChange, BranchDir, BranchParentMeta, SearchNode, gap_closed, is_integer_feasible,
    make_branch_children, round_min_dual, to_min_obj,
};
use crate::search::worker::{NodeLpOut, solve_unscaled_fallback};
use crate::search::{
    ABS_GAP_TOL, BOUND_TOL, LoopControl, MAX_CONFLICT_CLAUSES, MAX_PLUNGE_DEPTH, TreeEnv,
    TreeState, check_stop_limits,
};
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

/// Reconstructs `[node_lb, node_ub]` from `[root_lb, root_ub]` + `changes`. Returns `false` if domain is empty.
pub(super) fn apply_node_bounds(
    root_lb: &[f64],
    root_ub: &[f64],
    changes: &[BoundChange],
    node_lb: &mut [f64],
    node_ub: &mut [f64],
) -> bool {
    node_lb.copy_from_slice(root_lb);
    node_ub.copy_from_slice(root_ub);
    for bc in changes {
        let c = bc.col as usize;
        if bc.is_lower {
            node_lb[c] = node_lb[c].max(bc.bound);
        } else {
            node_ub[c] = node_ub[c].min(bc.bound);
        }
        if node_lb[c] > node_ub[c] + BOUND_TOL {
            return false;
        }
    }
    true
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

pub(super) fn node_safe_dual(sol: &LpSolution, dual: f64, sense: ObjSense, integral: bool) -> f64 {
    let db = sol
        .safe_dual_bound
        .map_or(dual, |d| d.to_min(sense).value());
    round_min_dual(db.max(dual), integral)
}

enum SerialPop {
    Node(SearchNode),
    Continue,
    Break,
}

fn pop_next_serial_node(env: &TreeEnv<'_>, st: &mut TreeState) -> SerialPop {
    let node = if let Some(p_node) = st.active_plunge.take() {
        p_node
    } else if let Some(top) = st.open_nodes.pop() {
        st.plunge_steps = 0;
        top
    } else {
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
) -> LoopControl {
    paranoia_assert_node_not_pruned(dbg_in_node, "node_fbbt_infeasible");
    st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
    if node.depth <= 20 && st.conflicts.len() < MAX_CONFLICT_CLAUSES {
        let model = ConflictModel {
            reduced: &st.reduced,
            map: &st.map,
            lp: &st.lp,
            debug_sol: env.debug_sol,
        };
        learn_conflict_from_node(
            &model,
            &mut st.root_lb,
            &mut st.root_ub,
            &node.bound_changes,
            true,
            &mut st.conflict_ws,
            (&mut st.fbbt, &mut st.conflicts),
        );
    }
    st.plunge_steps = 0;
    LoopControl::Continue
}

pub(super) fn run_serial_node_step(env: &TreeEnv<'_>, st: &mut TreeState) -> LoopControl {
    let node = match pop_next_serial_node(env, st) {
        SerialPop::Node(n) => n,
        SerialPop::Continue => return LoopControl::Continue,
        SerialPop::Break => return LoopControl::Break,
    };

    if !apply_node_bounds(
        &st.root_lb,
        &st.root_ub,
        &node.bound_changes,
        &mut st.node_lb,
        &mut st.node_ub,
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

    if !propagate_serial_node_domains(env, st, &node, dbg_in_node) {
        return handle_serial_fbbt_infeasible(env, st, &node, dbg_in_node);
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
    let lp_sol = lp_out.sol;

    match lp_sol.status {
        LpStatus::Infeasible => {
            paranoia_assert_node_not_pruned(dbg_in_node, "node_lp_infeasible");
            st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
            let (w_lb, w_ub) = (st.node_lb.clone(), st.node_ub.clone());
            if st.handle_lp_infeasible(env, &node, lp_sol.farkas_ray.as_deref(), (&w_lb, &w_ub)) {
                st.open_nodes.clear();
                st.active_plunge = None;
                return LoopControl::Break;
            }
            st.plunge_steps = 0;
            return LoopControl::Continue;
        }
        LpStatus::TimeLimit | LpStatus::IterationLimit => {
            st.open_nodes.push(node);
            st.incomplete = true;
            st.stop_reason = if env.budget.lp_iters_exceeded(st.metrics.lp_iters)
                || lp_sol.status == LpStatus::IterationLimit
            {
                SolveStatus::IterationLimit
            } else {
                SolveStatus::TimeLimit
            };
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

fn handle_serial_integral_leaf(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    node_id: NodeId,
    lp_sol: &mut LpSolution,
    bounds_pair: (&mut f64, &mut f64),
    dbg_in_node: bool,
) -> Option<LoopControl> {
    let (node_lp_min_obj, node_safe_min_dual) = bounds_pair;
    let leaf_ctx = LeafVerifyCtx {
        orig_problem: env.orig_problem,
        reduced: &st.reduced,
        map: &st.map,
        lp: &st.lp,
        int_vars: &st.int_vars,
        budget: env.budget,
        seed: env.config.seed,
    };
    let bounds = LeafBounds {
        lb: &st.node_lb,
        ub: &st.node_ub,
        safe_min_dual: *node_safe_min_dual,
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
        IntegralLeafOutcome::Fractional(tight_sol) => {
            *lp_sol = *tight_sol;
            *node_lp_min_obj = to_min_obj(env.orig_problem.obj_sense, lp_sol.obj_value);
            *node_safe_min_dual = node_safe_dual(
                lp_sol,
                *node_safe_min_dual,
                env.orig_problem.obj_sense,
                env.obj_is_integral,
            );
            None
        }
        IntegralLeafOutcome::Unresolved { incumbent } => {
            if let Some(orig_vals) = incumbent {
                st.try_accept_incumbent(env.orig_problem, orig_vals, node_id, env.budget);
            }
            st.incomplete = true;
            st.stop_reason = SolveStatus::Unknown;
            record_unresolved_dual(
                &mut st.lost_node_min_dual,
                *node_safe_min_dual,
                env.orig_problem.obj_sense,
            );
            st.plunge_steps = 0;
            Some(LoopControl::Continue)
        }
    }
}

fn process_optimal_serial_node(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    mut node: SearchNode,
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
            node.id,
            &mut lp_sol,
            (&mut node_lp_min_obj, &mut node_safe_min_dual),
            dbg_in_node,
        )
    {
        return ctrl;
    }

    if env.config.enable_heuristics {
        let pruned = run_serial_node_heuristics(env, st, node.id, node_safe_min_dual, &lp_sol)
            || run_node_repair_and_crossover(env, st, node.id, node_safe_min_dual, &lp_sol);
        st.fathom_unresolved_nodes();
        if pruned {
            st.metrics.telemetry.search.nodes_pruned_bound += 1;
            st.plunge_steps = 0;
            return LoopControl::Continue;
        }
    }

    let cut_pruned = try_shallow_node_cuts(
        env,
        st,
        &mut node,
        (&lp_sol, dbg_in_node),
        &mut node_safe_min_dual,
    );
    st.fathom_unresolved_nodes();
    if cut_pruned {
        return LoopControl::Continue;
    }

    let mut extra_changes = node.bound_changes;
    if let Some(ctrl) = try_serial_local_rc_fix(env, st, &lp_sol, &mut extra_changes, dbg_in_node) {
        return ctrl;
    }

    branch_serial_node(
        env,
        st,
        node.depth,
        (node_lp_min_obj, node_safe_min_dual),
        &lp_sol.primal,
        Arc::new(lp_sol.basis),
        extra_changes,
    );
    LoopControl::Continue
}

fn branch_serial_node(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    depth: u32,
    node_bounds: (f64, f64),
    primal: &[f64],
    child_basis: Arc<Basis>,
    mut extra_changes: Vec<BoundChange>,
) {
    let (node_lp_min_obj, node_safe_min_dual) = node_bounds;
    let use_sb = env.config.enable_strong_branching
        && depth <= 12
        && st.sb_lp_iters <= (st.metrics.lp_iters / 4) + 6_000;
    let choice = select_branching_var(
        &BranchCtx {
            reduced: &st.reduced,
            node_lb: &st.node_lb,
            node_ub: &st.node_ub,
            primal,
            basis: &child_basis,
            int_vars: &st.int_vars,
            conflicts: &st.conflicts,
            parent_min_obj: node_lp_min_obj,
            inc_min_obj: st.inc.min_obj,
            enable_strong_branching: use_sb,
            depth,
            seed: env.config.seed,
            threads: env.num_workers,
            budget: env.budget,
        },
        &mut BranchMut {
            lp_solver: &mut st.lp_solver,
            sb_lb: &mut st.sb_lb,
            sb_ub: &mut st.sb_ub,
            pseudocosts: &mut st.pseudocosts,
            lp_iters: &mut st.metrics.lp_iters,
            sb_lp_iters: &mut st.sb_lp_iters,
            telemetry: &mut st.metrics.telemetry,
        },
    );

    match choice {
        BranchChoice::Infeasible => {
            st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
            st.plunge_steps = 0;
        }
        BranchChoice::AllIntegral => {
            st.incomplete = true;
            st.stop_reason = SolveStatus::Unknown;
            record_unresolved_dual(
                &mut st.lost_node_min_dual,
                node_safe_min_dual,
                env.orig_problem.obj_sense,
            );
            st.plunge_steps = 0;
        }
        BranchChoice::DomainFixed {
            var,
            is_lower,
            bound,
        } => {
            extra_changes.push(BoundChange {
                col: var as u32,
                is_lower,
                bound,
                from_rc_fix: false,
            });
            let child = SearchNode {
                id: NodeId(st.next_node_id),
                depth: depth + 1,
                dual_bound: node_safe_min_dual,
                bound_changes: extra_changes,
                basis: Some(child_basis),
                branched_var: None,
                branch_dir: BranchDir::Down,
                parent_lp_obj: node_lp_min_obj,
                parent_frac: 0.5,
            };
            st.next_node_id += 1;
            push_single_child(st, child);
        }
        BranchChoice::Branch(bvar) => {
            let meta = BranchParentMeta {
                bvar,
                x_val: primal[bvar],
                depth,
                dual_bound: node_safe_min_dual,
                parent_lp_obj: node_lp_min_obj,
                basis: &child_basis,
            };
            push_serial_branch_children(env, st, &meta, extra_changes);
        }
    }
}

fn propagate_serial_node_domains(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    node: &SearchNode,
    dbg_in_node: bool,
) -> bool {
    if !st.fbbt.propagate_from_changes(
        &st.reduced,
        &st.lp,
        &mut st.node_lb,
        &mut st.node_ub,
        &node.bound_changes,
        &st.conflicts,
    ) {
        return false;
    }
    !st.symmetry.has_node_lex_symmetry()
        || st.symmetry.propagate_node(
            &st.reduced,
            &st.lp,
            &mut st.fbbt,
            &st.conflicts,
            (&mut st.node_lb, &mut st.node_ub),
            (dbg_in_node, env.debug_sol, &st.map.reduced_to_orig),
        )
}

fn push_serial_branch_children(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    meta: &BranchParentMeta<'_>,
    extra_changes: Vec<BoundChange>,
) {
    let (mut left, right) = make_branch_children(meta, extra_changes, &mut st.next_node_id);
    left.bound_changes
        .extend(st.symmetry.orbital_fixings_for_zero_branch(
            &st.reduced,
            meta.bvar,
            &st.node_lb,
            &st.node_ub,
            (env.debug_sol, &st.map.reduced_to_orig),
        ));
    let down_better = st.pseudocosts.avg_down(meta.bvar) * left.parent_frac
        <= st.pseudocosts.avg_up(meta.bvar) * right.parent_frac;
    let (preferred, other) = if down_better {
        (left, right)
    } else {
        (right, left)
    };
    st.open_nodes.push(other);
    push_single_child(st, preferred);
}

fn push_single_child(st: &mut TreeState, child: SearchNode) {
    if st.plunge_steps < MAX_PLUNGE_DEPTH {
        st.active_plunge = Some(child);
        st.plunge_steps += 1;
    } else {
        st.open_nodes.push(child);
        st.plunge_steps = 0;
    }
    st.record_open_nodes();
}
