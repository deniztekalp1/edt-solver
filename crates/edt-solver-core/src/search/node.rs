//! Unified B&B node evaluation (bound reconstruction, FBBT, LP solve + retry, and worker execution)
//! shared by both the 1-thread serial loop and the deterministic batch-parallel workers.

use crate::index::NodeId;
use crate::lp::{Basis, LpSolution, LpStatus};
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::search::branching::BranchDecision;
use crate::search::leaf::{
    IntegralLeafOutcome, LeafBounds, LeafVerifyCtx, debug_sol_in_node,
    paranoia_assert_node_not_pruned, paranoia_check_node_bounds, resolve_integral_leaf,
};
use crate::search::node_lp::{
    FbbtInfeasAction, SerialPop, build_node_lp_config, handle_serial_fbbt_infeasible,
    handle_serial_lp_infeasible, lp_bound_prune_site, pop_next_serial_node,
    push_serial_domain_fixed, record_serial_bound_prune, record_serial_infeas_prune,
    serial_lp_stop_reason, solve_serial_node_lp,
};
use crate::search::plunge_cache::{DomainProp, NodeBoundsInit, PropSnapFlags, PropStateSnap};
use crate::search::restart::{
    BranchScope, TreeBranchOpts, push_serial_branch_children, select_tree_branch_decision,
};
use crate::search::root_heuristics::run_serial_node_heuristics;
use crate::search::submip::try_serial_local_rc_fix;
use crate::search::tree_cuts::maybe_purge_tree_lp_cuts;
use crate::search::tree_sep::{TreeSepAction, maybe_separate_tree_cuts_serial};
use crate::search::tree_state::BoundChain;
use crate::search::tree_state::select_numerr_fallback_branch_var;
use crate::search::types::{
    BoundChange, BranchParentMeta, SearchNode, is_integer_feasible, node_safe_dual, to_min_obj,
};
use crate::search::{LoopControl, TreeEnv, TreeState};
use crate::stats::BoundPruneSite;
use crate::toggles::Component;
use std::sync::Arc;

#[derive(Clone, Copy)]
struct SerialNodeCtx {
    dbg_in_node: bool,
    prop_snap: PropStateSnap,
    cut_free_fallback: bool,
}

pub(super) fn run_serial_node_step(env: &TreeEnv<'_>, st: &mut TreeState<'_, '_>) -> LoopControl {
    let q_mark = ProfileMark::start();
    let pop_res = pop_next_serial_node(env, st);
    st.metrics
        .profiler
        .record(ProfileComponent::BranchAndQueue, q_mark);
    let node = match pop_res {
        SerialPop::Node(n) => n,
        SerialPop::Continue => return LoopControl::Continue,
        SerialPop::Break => return LoopControl::Break,
    };

    let incremental = match st.init_serial_node_bounds(&node) {
        NodeBoundsInit::Full => None,
        NodeBoundsInit::Incremental(ctx) => Some(ctx),
        NodeBoundsInit::DirectInfeasible { from_cutoff } => {
            if from_cutoff {
                record_serial_bound_prune(st, node.depth, BoundPruneSite::Other);
            } else {
                record_serial_infeas_prune(st, node.depth);
            }
            return LoopControl::Continue;
        }
    };

    let dbg_in_node = debug_sol_in_node(
        env.debug_sol,
        env.orig_problem,
        &st.model.map.reduced_to_orig,
        st.inc.primal_bound(),
        (&st.buf.node_lb, &st.buf.node_ub),
    );

    let prop_snap =
        match st.propagate_serial_node_domains(env, node.depth, dbg_in_node, incremental) {
            DomainProp::Feasible {
                cutoff_tightened,
                obj_at_fixpoint,
            } => st.capture_prop_snap(PropSnapFlags {
                cutoff_tightened,
                obj_at_fixpoint,
            }),
            DomainProp::FbbtInfeasible => {
                return handle_serial_fbbt_infeasible(
                    env,
                    st,
                    &node,
                    dbg_in_node,
                    FbbtInfeasAction::LearnConflict,
                );
            }
            DomainProp::SymmetryPruned => {
                return handle_serial_fbbt_infeasible(
                    env,
                    st,
                    &node,
                    dbg_in_node,
                    FbbtInfeasAction::PruneOnly,
                );
            }
            DomainProp::CutoffPruned => {
                paranoia_assert_node_not_pruned(dbg_in_node, "node_obj_cutoff_pruned");
                record_serial_bound_prune(st, node.depth, BoundPruneSite::Other);
                return LoopControl::Continue;
            }
        };
    paranoia_check_node_bounds(
        dbg_in_node,
        env.debug_sol,
        env.orig_problem,
        &st.model.map.reduced_to_orig,
        st.inc.primal_bound(),
        (&st.buf.node_lb, &st.buf.node_ub),
        "node_fbbt_propagate",
    );

    let lp_cfg = build_node_lp_config(
        env.budget,
        st.metrics.lp_iters,
        env.config.seed,
        st.inc.lp_dual_cutoff(env.obj_is_integral),
    );
    let lp_out = solve_serial_node_lp(env, st, &node, &lp_cfg);
    let lp_sol = lp_out.sol;
    let was_optimal = lp_sol.status == LpStatus::Optimal;
    let cut_free_fallback = lp_out.cut_free_fallback;
    let epoch_before = st.cuts.lp_epoch.id;
    let ctx = SerialNodeCtx {
        dbg_in_node,
        prop_snap,
        cut_free_fallback,
    };
    let ctrl = dispatch_serial_lp_result(env, st, node, lp_sol, ctx);
    if was_optimal
        && !cut_free_fallback
        && st.cuts.lp_epoch.id == epoch_before
        && matches!(ctrl, LoopControl::Continue)
    {
        let _ = maybe_purge_tree_lp_cuts(env, st);
    }
    ctrl
}

fn dispatch_serial_lp_result(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    node: SearchNode,
    lp_sol: LpSolution,
    ctx: SerialNodeCtx,
) -> LoopControl {
    let dbg_in_node = ctx.dbg_in_node;
    let cutoff_tightened = ctx.prop_snap.cutoff_tightened;
    match lp_sol.status {
        LpStatus::Infeasible if cutoff_tightened => {
            paranoia_assert_node_not_pruned(dbg_in_node, "node_lp_infeasible_after_obj_prop");
            let global_fathomed = if !ctx.cut_free_fallback
                && let Some(ray) = lp_sol.farkas_ray.as_deref()
            {
                let (w_lb, w_ub) = (st.buf.node_lb.clone(), st.buf.node_ub.clone());
                st.handle_lp_infeasible_after_cutoff(env, ray, (&w_lb, &w_ub))
            } else {
                false
            };
            record_serial_bound_prune(st, node.depth, BoundPruneSite::Other);
            if global_fathomed {
                st.finish_global_fathom();
                return LoopControl::Break;
            }
            LoopControl::Continue
        }
        LpStatus::Infeasible => {
            handle_serial_lp_infeasible(env, st, &node, lp_sol.farkas_ray.as_deref(), dbg_in_node)
        }
        LpStatus::TimeLimit | LpStatus::IterationLimit => {
            if lp_sol.status == LpStatus::TimeLimit
                || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
                || env.budget.is_stopped()
            {
                st.push_open_node(node);
                st.ctrl.incomplete = true;
                st.ctrl.stop_reason =
                    serial_lp_stop_reason(env.budget, st.metrics.lp_iters, lp_sol.status);
                LoopControl::Break
            } else {
                st.exec.plunge_mut().steps = 0;
                if st.record_unresolved_node(node) {
                    LoopControl::Break
                } else {
                    LoopControl::Continue
                }
            }
        }
        LpStatus::NumericalError => {
            st.exec.plunge_mut().steps = 0;
            let fallback_branch = select_numerr_fallback_branch_var(
                &st.model.int_vars,
                &st.cuts.lp_epoch.lp,
                (&st.buf.node_lb, &st.buf.node_ub),
                &st.br.pseudocosts,
            );
            if st.handle_numerical_error_node(node, fallback_branch) {
                LoopControl::Break
            } else {
                LoopControl::Continue
            }
        }
        LpStatus::Unbounded => {
            st.exec.plunge_mut().steps = 0;
            if st.record_unresolved_node(node) {
                LoopControl::Break
            } else {
                LoopControl::Continue
            }
        }
        LpStatus::DualCutoff | LpStatus::Optimal => {
            process_optimal_serial_node(env, st, &node, lp_sol, ctx)
        }
    }
}

fn accept_node(env: &TreeEnv<'_>, st: &mut TreeState<'_, '_>, vals: Vec<f64>, id: NodeId, s: &str) {
    st.try_accept_incumbent(env.orig_problem, vals, id, s, env.budget);
}

fn handle_serial_integral_leaf(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    node_meta: (NodeId, u32),
    lp_sol: &mut LpSolution,
    bounds_pair: (&mut f64, &mut f64),
    dbg_in_node: bool,
) -> Option<LoopControl> {
    let (node_id, depth) = node_meta;
    let (node_lp_min_obj, node_safe_min_dual) = bounds_pair;
    let leaf_ctx = LeafVerifyCtx {
        orig_problem: env.orig_problem,
        reduced: &st.model.reduced,
        map: &st.model.map,
        lp: &st.cuts.lp_epoch.lp,
        int_vars: &st.model.int_vars,
        obj_is_integral: env.obj_is_integral,
        budget: env.budget,
        seed: env.config.seed,
    };
    let bounds = LeafBounds {
        lb: &st.buf.node_lb,
        ub: &st.buf.node_ub,
        safe_min_dual: *node_safe_min_dual,
        primal_bound: st.inc.primal_bound(),
        min_obj_offset: st.inc.min_obj_offset(),
    };
    match resolve_integral_leaf(
        &leaf_ctx,
        bounds,
        lp_sol,
        &mut st.metrics.lp_iters,
        &mut st.metrics.telemetry.lp,
    ) {
        IntegralLeafOutcome::Verified(orig_vals) => {
            accept_node(env, st, orig_vals, node_id, "tree:lp_integral");
            st.record_pruned_node_weight(depth);
            st.metrics.telemetry.search.nodes_integral += 1;
            if !st.maybe_propagate_global_units() {
                st.ctrl.pruned_tree_weight = 1.0;
                st.clear_all_open_nodes();
                return Some(LoopControl::Break);
            }
            st.exec.plunge_mut().steps = 0;
            Some(LoopControl::Continue)
        }
        IntegralLeafOutcome::Infeasible => {
            paranoia_assert_node_not_pruned(dbg_in_node, "integral_leaf_unscaled_infeasible");
            record_serial_infeas_prune(st, depth);
            Some(LoopControl::Continue)
        }
        IntegralLeafOutcome::PrunedByBound(db) => {
            *node_safe_min_dual = (*node_safe_min_dual).max(db);
            paranoia_assert_node_not_pruned(dbg_in_node, "integral_leaf_safe_dual_cutoff");
            record_serial_bound_prune(st, depth, BoundPruneSite::LpOpt);
            Some(LoopControl::Continue)
        }
        IntegralLeafOutcome::Fractional {
            lp_sol: tight_sol,
            incumbent,
        } => {
            if let Some(orig_vals) = incumbent {
                accept_node(env, st, orig_vals, node_id, "tree:leaf_repair");
            }
            *lp_sol = *tight_sol;
            *node_lp_min_obj = to_min_obj(env.orig_problem.obj_sense, lp_sol.obj_value);
            *node_safe_min_dual = node_safe_dual(
                lp_sol,
                *node_safe_min_dual,
                env.orig_problem.obj_sense,
                env.obj_is_integral,
            );
            if st.inc.bound_fathoms(*node_safe_min_dual) {
                record_serial_bound_prune(st, depth, BoundPruneSite::LpOpt);
                return Some(LoopControl::Continue);
            }
            None
        }
        IntegralLeafOutcome::Unresolved {
            incumbent,
            safe_min_dual,
        } => {
            if let Some(orig_vals) = incumbent {
                accept_node(env, st, orig_vals, node_id, "tree:leaf_repair");
            }
            *node_safe_min_dual = node_safe_min_dual.max(safe_min_dual);
            st.exec.plunge_mut().steps = 0;
            if st.record_unresolved_dual_node(node_id, depth, *node_safe_min_dual) {
                Some(LoopControl::Break)
            } else {
                Some(LoopControl::Continue)
            }
        }
    }
}

fn apply_serial_tree_cuts(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    node: &SearchNode,
    lp_sol: &mut LpSolution,
    bounds_pair: (&mut f64, &mut f64),
    dbg_in_node: bool,
) -> Option<LoopControl> {
    match maybe_separate_tree_cuts_serial(
        env,
        st,
        node,
        lp_sol,
        (bounds_pair.0, bounds_pair.1),
        dbg_in_node,
    ) {
        TreeSepAction::None => None,
        TreeSepAction::PrunedInfeasible => {
            record_serial_infeas_prune(st, node.depth);
            Some(LoopControl::Continue)
        }
        TreeSepAction::PrunedByBound => {
            record_serial_bound_prune(st, node.depth, lp_bound_prune_site(lp_sol.status));
            Some(LoopControl::Continue)
        }
        TreeSepAction::Tightened => {
            if is_integer_feasible(&lp_sol.primal, &st.model.int_vars) {
                handle_serial_integral_leaf(
                    env,
                    st,
                    (node.id, node.depth),
                    lp_sol,
                    bounds_pair,
                    dbg_in_node,
                )
            } else {
                None
            }
        }
    }
}

fn record_serial_node_lp_obs(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    node: &SearchNode,
    lp_sol: &LpSolution,
    node_lp_min_obj: f64,
    cut_free_fallback: bool,
) {
    if !cut_free_fallback && let Some(origin) = node.origin {
        let gain = (node_lp_min_obj - origin.parent_lp_obj).max(0.0);
        st.br
            .pseudocosts
            .record(origin.var, origin.dir, gain, origin.parent_frac);
        st.br
            .pc_var
            .record(origin.var, origin.dir, gain, origin.parent_frac);
    }
    if lp_sol.status == LpStatus::Optimal
        && !cut_free_fallback
        && env.config.toggles.is_enabled(Component::TreeLpPurge)
        && !st.cuts.lp_epoch.active_cuts.is_empty()
    {
        st.cuts.cut_cache.pool.update_lp_activity(
            &st.cuts.lp_epoch.lp,
            &lp_sol.basis,
            &lp_sol.primal,
            &lp_sol.row_duals,
            &st.cuts.cut_cache.active,
            true,
        );
    }
}

fn process_optimal_serial_node(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    node: &SearchNode,
    mut lp_sol: LpSolution,
    ctx: SerialNodeCtx,
) -> LoopControl {
    let dbg_in_node = ctx.dbg_in_node;
    let cut_free_fallback = ctx.cut_free_fallback;
    let cutoff_tightened = ctx.prop_snap.cutoff_tightened;
    let clamp_dual = |st: &TreeState<'_, '_>, db: f64| -> f64 {
        if cutoff_tightened || st.prop.obj_prop.root_cutoff_tightened {
            st.inc.min_obj().map_or(db, |bm| db.min(bm))
        } else {
            db
        }
    };
    let (mut node_lp_min_obj, mut node_safe_min_dual) = (
        to_min_obj(env.orig_problem.obj_sense, lp_sol.obj_value),
        clamp_dual(
            st,
            node_safe_dual(
                &lp_sol,
                node.dual_bound,
                env.orig_problem.obj_sense,
                env.obj_is_integral,
            ),
        ),
    );
    if dbg_in_node && let Some(dbg) = env.debug_sol {
        paranoia_assert_node_not_pruned(lp_sol.status == LpStatus::DualCutoff, "node_dual_cutoff");
        dbg.check_min_dual(env.orig_problem, node_safe_min_dual, "node_safe_min_dual");
    }

    record_serial_node_lp_obs(env, st, node, &lp_sol, node_lp_min_obj, cut_free_fallback);
    if lp_sol.status == LpStatus::DualCutoff || st.inc.bound_fathoms(node_safe_min_dual) {
        let global_fathomed =
            !cut_free_fallback && st.handle_lp_bound_fathomed(env, &lp_sol, cutoff_tightened);
        record_serial_bound_prune(st, node.depth, lp_bound_prune_site(lp_sol.status));
        if global_fathomed {
            st.finish_global_fathom();
            return LoopControl::Break;
        }
        return LoopControl::Continue;
    }

    if is_integer_feasible(&lp_sol.primal, &st.model.int_vars)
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

    if !cut_free_fallback
        && let Some(ctrl) = apply_serial_tree_cuts(
            env,
            st,
            node,
            &mut lp_sol,
            (&mut node_lp_min_obj, &mut node_safe_min_dual),
            dbg_in_node,
        )
    {
        return ctrl;
    }
    node_safe_min_dual = clamp_dual(st, node_safe_min_dual);

    if env.config.enable_heuristics {
        let pruned = run_serial_node_heuristics(env, st, node.id, node_safe_min_dual, &lp_sol);
        st.fathom_unresolved_nodes();
        if pruned {
            record_serial_bound_prune(st, node.depth, BoundPruneSite::LpOpt);
            return LoopControl::Continue;
        }
    }

    let mut extra_delta = Vec::new();
    if let Some(ctrl) = try_serial_local_rc_fix(env, st, &lp_sol, &mut extra_delta, dbg_in_node) {
        if matches!(ctrl, LoopControl::Break) {
            st.ctrl.pruned_tree_weight = 1.0;
        } else {
            st.record_pruned_node_weight(node.depth);
        }
        return ctrl;
    }

    branch_serial_node(
        env,
        st,
        (node.id, node.depth),
        (node_lp_min_obj, node_safe_min_dual),
        &lp_sol.primal,
        Arc::new(lp_sol.basis),
        (&node.bound_changes, extra_delta, ctx),
    )
}

fn branch_serial_node(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    node_meta: (NodeId, u32),
    node_bounds: (f64, f64),
    primal: &[f64],
    child_basis: Arc<Basis>,
    changes_and_ctx: (&BoundChain, Vec<BoundChange>, SerialNodeCtx),
) -> LoopControl {
    let (node_id, depth) = node_meta;
    let (node_lp_min_obj, node_safe_min_dual) = node_bounds;
    let (parent_chain, extra_delta, ctx) = changes_and_ctx;
    let decision = select_tree_branch_decision(
        env,
        st,
        depth,
        node_lp_min_obj,
        primal,
        &child_basis,
        TreeBranchOpts {
            scope: BranchScope::Node,
            parent_cutoff_tightened: ctx.prop_snap.cutoff_tightened,
            allow_strong_branching: !ctx.cut_free_fallback,
        },
    );
    let bq_mark = ProfileMark::start();
    let ctrl = apply_serial_branch_decision(
        env,
        st,
        decision,
        (node_id, depth),
        (node_lp_min_obj, node_safe_min_dual),
        (primal, child_basis),
        (parent_chain, extra_delta, ctx),
    );
    st.metrics
        .profiler
        .record(ProfileComponent::BranchAndQueue, bq_mark);
    ctrl
}

fn apply_serial_branch_decision(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    decision: BranchDecision,
    (node_id, depth): (NodeId, u32),
    (node_lp_min_obj, node_safe_min_dual): (f64, f64),
    (primal, child_basis): (&[f64], Arc<Basis>),
    (parent_chain, mut extra_delta, ctx): (&BoundChain, Vec<BoundChange>, SerialNodeCtx),
) -> LoopControl {
    let (dbg_in_node, prop_snap) = (ctx.dbg_in_node, ctx.prop_snap);
    let had_rc_fix = !extra_delta.is_empty();
    match decision {
        BranchDecision::Infeasible { from_cutoff } => {
            paranoia_assert_node_not_pruned(dbg_in_node, "sb_both_pruned");
            if from_cutoff {
                record_serial_bound_prune(st, depth, BoundPruneSite::StrongBranch);
            } else {
                record_serial_infeas_prune(st, depth);
            }
            LoopControl::Continue
        }
        BranchDecision::AllIntegral => {
            st.exec.plunge_mut().steps = 0;
            if st.record_unresolved_dual_node(node_id, depth, node_safe_min_dual) {
                LoopControl::Break
            } else {
                LoopControl::Continue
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
            let Some(sb_mutated) = st.apply_sb_deductions_or_prune(
                env,
                depth,
                &mut extra_delta,
                &extra_deductions,
                dbg_in_node,
            ) else {
                return LoopControl::Continue;
            };
            let pushed = push_serial_domain_fixed(
                st,
                (node_id, depth),
                (node_lp_min_obj, node_safe_min_dual, cert_dual),
                child_basis,
                (parent_chain, extra_delta, dbg_in_node),
                BoundChange {
                    col: var as u32,
                    is_lower,
                    bound,
                    from_rc_fix: from_cutoff,
                },
            );
            if pushed && !had_rc_fix && !sb_mutated {
                st.arm_plunge_cache(node_id, parent_chain, prop_snap);
            }
            LoopControl::Continue
        }
        BranchDecision::Branch {
            var,
            down_cert_dual,
            up_cert_dual,
            extra_deductions,
        } => {
            let Some(sb_mutated) = st.apply_sb_deductions_or_prune(
                env,
                depth,
                &mut extra_delta,
                &extra_deductions,
                dbg_in_node,
            ) else {
                return LoopControl::Continue;
            };
            let active_cuts = Arc::clone(&st.cuts.lp_epoch.active_cuts);
            let meta = BranchParentMeta {
                parent_id: node_id,
                bvar: var,
                x_val: primal[var],
                depth,
                dual_bound: node_safe_min_dual,
                parent_lp_obj: node_lp_min_obj,
                basis: &child_basis,
                active_cuts: &active_cuts,
                record_pseudocost: !ctx.cut_free_fallback,
            };
            push_serial_branch_children(
                env,
                st,
                &meta,
                parent_chain,
                extra_delta,
                (down_cert_dual, up_cert_dual),
            );
            if !had_rc_fix && !sb_mutated {
                st.arm_plunge_cache(node_id, parent_chain, prop_snap);
            }
            LoopControl::Continue
        }
    }
}
