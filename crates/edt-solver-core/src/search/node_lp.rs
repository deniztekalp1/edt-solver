use crate::budget::{Budget, is_interrupted};
use crate::index::NodeId;
use crate::lp::{
    Basis, DualSimplexSolver, LpConfig, LpProblem, LpSolution, LpStatus, should_dualize,
    solve_lp_dualized,
};
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::search::leaf::paranoia_assert_node_not_pruned;
use crate::search::parallel_pool::{
    OptimalStepOutcome, RoundSnapshot, SlotStep, SlotStepKind, StaticTreeData,
};
use crate::search::restart::{pop_adaptive_serial_node, push_domain_fixed_child};
use crate::search::telemetry::SearchMetrics;
use crate::search::tree_cuts::{
    record_basis_migration_tel, resolve_node_basis_for_epoch, try_cut_free_fallback,
};
use crate::search::tree_state::BoundChain;
use crate::search::types::{
    BoundChange, BranchParentMeta, SearchNode, make_branch_children, select_plunge_branch_var,
};
use crate::search::worker::{BatchNodeOutcome, OptimalNodeResult, WorkerNodeResult};
use crate::search::{LoopControl, TreeEnv, TreeState};
use crate::stats::{BoundPruneSite, LpTelemetry, SolveStatus};
use std::sync::Arc;

pub(super) struct NodeLpOut {
    pub(super) sol: LpSolution,
    pub(super) iters: u64,
    pub(super) recovered: bool,
    pub(super) cut_free_fallback: bool,
    pub(super) extra_tel: Option<LpTelemetry>,
    pub(super) safe_dual_tel: LpTelemetry,
}

pub(super) fn build_node_lp_config(
    budget: Budget,
    lp_iters: u64,
    seed: u64,
    dual_obj_cutoff: Option<f64>,
) -> LpConfig {
    LpConfig {
        max_iters: budget.global_remaining_lp_iters(lp_iters),
        time_limit_s: budget.lp_time_limit_s(f64::INFINITY),
        seed,
        dual_obj_cutoff,
        safe_dual_mode: crate::lp::SafeDualPolicy::RecoverBeforeRefactor,
        ..LpConfig::default()
    }
}

pub(super) fn solve_unscaled_fallback(
    lp: &LpProblem,
    bounds: (&[f64], &[f64]),
    base_cfg: &LpConfig,
    rem_iters: u64,
    budget: Budget,
) -> (DualSimplexSolver, LpSolution) {
    let mut unscaled = DualSimplexSolver::new(lp, false);
    let cfg = LpConfig {
        max_iters: rem_iters,
        time_limit_s: budget.lp_time_limit_s(base_cfg.time_limit_s),
        seed: base_cfg.seed.wrapping_add(0x9e37_79b9),
        use_scaling: false,
        ..base_cfg.clone()
    };
    let mut sol = unscaled.solve_with_bounds(bounds.0, bounds.1, None, &cfg);
    sol.basis.dse_weights = None;
    (unscaled, sol)
}

pub(super) fn solve_node_lp_with_retry(
    lp_solver: &mut DualSimplexSolver,
    lp: &LpProblem,
    bounds: (&[f64], &[f64]),
    basis: Option<&Basis>,
    lp_cfg: &LpConfig,
    budget: Budget,
    allow_cut_free: bool,
) -> NodeLpOut {
    let mut lp_sol = lp_solver.solve_with_bounds(bounds.0, bounds.1, basis, lp_cfg);
    let mut iters = lp_sol.iters;
    let mut safe_dual_tel = lp_sol.telemetry;
    let mut extra_tel: Option<LpTelemetry> = None;
    let mut cut_free_fallback = false;
    if lp_sol.status != LpStatus::NumericalError {
        return NodeLpOut {
            sol: lp_sol,
            iters,
            recovered: false,
            cut_free_fallback,
            extra_tel,
            safe_dual_tel,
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
            safe_dual_tel.merge(&lp_sol.telemetry);
        }
    }
    if lp_sol.status == LpStatus::NumericalError && !budget.is_time_exceeded() {
        let rem = lp_cfg.max_iters.saturating_sub(iters);
        if rem > 0 {
            let (mut unscaled, sol) = solve_unscaled_fallback(lp, bounds, lp_cfg, rem, budget);
            iters += sol.iters;
            safe_dual_tel.merge(&sol.telemetry);
            extra_tel = Some(unscaled.take_telemetry());
            lp_sol = sol;
        }
    }
    if allow_cut_free && lp_sol.status == LpStatus::NumericalError && !budget.is_time_exceeded() {
        let rem = lp_cfg.max_iters.saturating_sub(iters);
        let (cf_sol, cf_iters, cf_tel, cf_safe_tel) =
            try_cut_free_fallback(lp, bounds, lp_cfg, rem, budget);
        iters += cf_iters;
        safe_dual_tel.merge(&cf_safe_tel);
        if cf_tel.solves > 0 {
            match extra_tel {
                Some(ref mut prev) => prev.merge(&cf_tel),
                None => extra_tel = Some(cf_tel),
            }
        }
        if let Some(sol) = cf_sol {
            cut_free_fallback = matches!(
                sol.status,
                LpStatus::Optimal | LpStatus::DualCutoff | LpStatus::Infeasible
            );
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
        cut_free_fallback,
        extra_tel,
        safe_dual_tel,
    }
}

pub(super) fn solve_root_lp_with_recovery(
    lp: &LpProblem,
    budget: Budget,
    seed: u64,
    metrics: &mut SearchMetrics,
) -> (DualSimplexSolver, LpSolution) {
    let mark = ProfileMark::start();
    let base_cfg = LpConfig {
        max_iters: budget.global_remaining_lp_iters(metrics.lp_iters),
        time_limit_s: budget.lp_time_limit_s(f64::INFINITY),
        seed,
        ..LpConfig::default()
    };
    let (mut solver, mut sol) = if should_dualize(lp, &base_cfg) {
        solve_lp_dualized(lp, &base_cfg)
    } else {
        let mut s = DualSimplexSolver::new(lp, true);
        let s_sol = s.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &base_cfg);
        (s, s_sol)
    };
    metrics
        .profiler
        .record_lp_split(ProfileComponent::RootLpSimplex, mark, &sol.telemetry);
    metrics.lp_iters += sol.iters;
    metrics.drain_lp(&mut solver);
    if sol.status != LpStatus::NumericalError {
        return (solver, sol);
    }
    let retry_iters = budget.global_remaining_lp_iters(metrics.lp_iters);
    if budget.is_time_exceeded() || retry_iters == 0 {
        return (solver, sol);
    }
    let rmark = ProfileMark::start();
    let (mut unscaled, retry_sol) =
        solve_unscaled_fallback(lp, (&lp.col_lb, &lp.col_ub), &base_cfg, retry_iters, budget);
    metrics
        .profiler
        .record_lp_split(ProfileComponent::RootLpSimplex, rmark, &retry_sol.telemetry);
    metrics.lp_iters += retry_sol.iters;
    metrics.drain_lp(&mut unscaled);
    if !matches!(
        retry_sol.status,
        LpStatus::NumericalError | LpStatus::TimeLimit | LpStatus::IterationLimit
    ) {
        metrics.telemetry.search.numerical_recoveries += 1;
        solver = unscaled;
    }
    sol = retry_sol;
    (solver, sol)
}

pub(super) fn solve_serial_node_lp(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    node: &SearchNode,
    lp_cfg: &LpConfig,
) -> NodeLpOut {
    let lp_mark = ProfileMark::start();
    let (warm_basis, resolve_kind) = resolve_node_basis_for_epoch(
        node.basis.as_ref(),
        st.cuts.root_basis.as_deref(),
        true,
        &st.cuts.lp_epoch,
        &mut st.buf.basis_unpack_buf,
    );
    let lp_out = solve_node_lp_with_retry(
        &mut st.cuts.lp_solver,
        &st.cuts.lp_epoch.lp,
        (&st.buf.node_lb, &st.buf.node_ub),
        warm_basis,
        lp_cfg,
        env.budget,
        true,
    );
    record_basis_migration_tel(
        &mut st.metrics.telemetry.lp_epochs,
        resolve_kind,
        lp_out.iters,
        lp_out.safe_dual_tel.refactorizations,
    );
    st.metrics
        .profiler
        .record_lp_split(ProfileComponent::NodeLp, lp_mark, &lp_out.safe_dual_tel);
    st.metrics.lp_iters += lp_out.iters;
    if let Some(tel) = lp_out.extra_tel {
        st.metrics.telemetry.lp.merge(&tel);
    }
    if lp_out.recovered {
        st.metrics.telemetry.search.numerical_recoveries += 1;
    }
    lp_out
}

pub(super) enum SerialPop {
    Node(SearchNode),
    Continue,
    Break,
}

pub(super) fn pop_next_serial_node(env: &TreeEnv<'_>, st: &mut TreeState<'_, '_>) -> SerialPop {
    let Some(node) = pop_adaptive_serial_node(st) else {
        return SerialPop::Break;
    };
    if st.inc.bound_fathoms(node.dual_bound) {
        if st.exec.plunge().steps == 0
            && st
                .ctrl
                .open_nodes
                .peek()
                .is_none_or(|n2| st.inc.bound_fathoms(n2.dual_bound))
        {
            st.record_bound_prune(BoundPruneSite::Queue, 1 + st.ctrl.open_nodes.len() as u64);
            st.record_pruned_node_weight(node.depth);
            while let Some(n2) = st.ctrl.open_nodes.pop() {
                st.record_pruned_node_weight(n2.depth);
            }
            return SerialPop::Break;
        }
        st.record_pruned_node_weight(node.depth);
        st.record_bound_prune(BoundPruneSite::Queue, 1);
        st.exec.plunge_mut().steps = 0;
        return SerialPop::Continue;
    }
    if check_stop_limits(env, st) {
        st.push_open_node(node);
        return SerialPop::Break;
    }
    st.ctrl.nodes_processed += 1;
    let cur_dual = st
        .current_dual_bound(Some(node.dual_bound))
        .max(st.br.root_min_dual);
    st.br
        .dual_stagnation
        .observe(cur_dual, st.ctrl.nodes_processed);
    crate::work::add((st.lp().num_rows + st.lp().num_cols + 64) as u64);
    let max_d = &mut st.metrics.telemetry.search.max_depth;
    *max_d = (*max_d).max(node.depth as usize);
    if env.config.verbosity.is_verbose() && st.ctrl.nodes_processed - st.ctrl.last_log_nodes >= 500
    {
        st.ctrl.last_log_nodes = st.ctrl.nodes_processed;
        eprintln!(
            "nodes={} open={} dual={:.6} primal={:?} iters={} t={:.2}s",
            st.ctrl.nodes_processed,
            st.ctrl.open_nodes.len(),
            st.lp()
                .to_orig_obj(st.current_dual_bound(Some(node.dual_bound))),
            st.inc.orig_obj(),
            st.metrics.lp_iters,
            env.budget.elapsed_secs()
        );
    }
    SerialPop::Node(node)
}

pub(super) fn convert_node_outcome(
    outcome: BatchNodeOutcome,
    node_bounds: (&[f64], &[f64]),
    throttled_cap: Option<u64>,
    static_data: &StaticTreeData,
    snap: &RoundSnapshot,
) -> (SlotStep, Option<SearchNode>) {
    let depth = outcome.node.depth;
    let node_id = outcome.node.id;
    let recovered = outcome.recovered;
    let extra_lp_tel = outcome.extra_lp_tel;
    let (iters, kind, dive) = match outcome.result {
        WorkerNodeResult::FbbtInfeasible => (0, SlotStepKind::FbbtInfeasible(outcome.node), None),
        WorkerNodeResult::CutoffPruned { iters, farkas } => {
            (iters, SlotStepKind::CutoffPruned(farkas), None)
        }
        WorkerNodeResult::LpInfeasible {
            iters,
            farkas_ray,
            node_lb,
            node_ub,
        } => (
            iters,
            SlotStepKind::LpInfeasible {
                node: outcome.node,
                farkas_ray,
                node_lb,
                node_ub,
            },
            None,
        ),
        WorkerNodeResult::Incomplete { iters } => (
            iters,
            SlotStepKind::Incomplete {
                node: outcome.node,
                budget_throttled: throttled_cap.is_some_and(|cap| iters >= cap),
            },
            None,
        ),
        WorkerNodeResult::UnresolvedNumerical {
            iters,
            fallback_branch,
        } => (
            iters,
            SlotStepKind::UnresolvedNumerical {
                node: outcome.node,
                fallback_branch,
            },
            None,
        ),
        WorkerNodeResult::Optimal(mut opt) => {
            let meta = if opt.cut_free_fallback {
                None
            } else {
                outcome.node.origin
            };
            let cut_obs = opt.cut_obs.take();
            let (opt_out, dive) =
                classify_optimal_step(node_id, depth, *opt, node_bounds, static_data, snap);
            (
                opt_out.0,
                SlotStepKind::Optimal {
                    meta,
                    node_lp_min_obj: opt_out.1,
                    extra_incumbent: opt_out.2,
                    cut_obs,
                    outcome: opt_out.3,
                },
                dive,
            )
        }
    };
    (
        SlotStep {
            depth,
            iters,
            recovered,
            extra_lp_tel,
            kind,
        },
        dive,
    )
}

type ClassifiedOpt = (u64, f64, Option<Vec<f64>>, OptimalStepOutcome);

fn classify_optimal_step(
    parent_id: NodeId,
    depth: u32,
    opt: OptimalNodeResult,
    node_bounds: (&[f64], &[f64]),
    static_data: &StaticTreeData,
    snap: &RoundSnapshot,
) -> (ClassifiedOpt, Option<SearchNode>) {
    let (iters, lp_obj, extra_inc) = (opt.iters, opt.node_lp_min_obj, opt.extra_incumbent);
    match opt.status {
        crate::search::worker::WorkerOptStatus::LeafUnresolved => {
            return (
                (
                    iters,
                    lp_obj,
                    extra_inc,
                    OptimalStepOutcome::LeafUnresolved(opt.node_safe_min_dual),
                ),
                None,
            );
        }
        crate::search::worker::WorkerOptStatus::IntegralLeaf(orig_sol) => {
            return (
                (
                    iters,
                    lp_obj,
                    extra_inc,
                    OptimalStepOutcome::IntegralLeaf(orig_sol),
                ),
                None,
            );
        }
        crate::search::worker::WorkerOptStatus::PrunedByBound { site, dual_proof } => {
            let out = OptimalStepOutcome::PrunedByBound(site, dual_proof);
            return ((iters, lp_obj, extra_inc, out), None);
        }
        crate::search::worker::WorkerOptStatus::Fractional => {}
    }
    if snap.search.primal_bound.is_some_and(|pb| {
        pb.fathoms_min_dual_with_offset(opt.node_safe_min_dual, snap.search.min_obj_offset)
    }) {
        let out = OptimalStepOutcome::PrunedByBound(BoundPruneSite::LpOpt, None);
        return ((iters, lp_obj, extra_inc, out), None);
    }
    let Some(bvar) = select_plunge_branch_var(
        &static_data.int_vars,
        &opt.primal,
        node_bounds,
        &snap.search.pseudocosts,
        snap.search.max_activity,
        &snap.search.activity,
    ) else {
        return (
            (
                iters,
                lp_obj,
                extra_inc,
                OptimalStepOutcome::AllIntegralUnresolved(opt.node_safe_min_dual),
            ),
            None,
        );
    };
    let arc_basis = Arc::new(opt.basis);
    let branch_meta = BranchParentMeta {
        parent_id,
        bvar,
        x_val: opt.primal[bvar],
        depth,
        dual_bound: opt.node_safe_min_dual,
        parent_lp_obj: lp_obj,
        basis: &arc_basis,
        active_cuts: &snap.model.lp_epoch.active_cuts,
        record_pseudocost: !opt.cut_free_fallback,
    };
    let mut tmp_id = 0u64;
    let (mut left, mut right) = make_branch_children(
        &branch_meta,
        &opt.parent_chain,
        opt.extra_changes,
        &mut tmp_id,
    );
    left.id = NodeId(0);
    right.id = NodeId(0);
    let frac_down = (branch_meta.x_val - branch_meta.x_val.floor()).clamp(1e-4, 1.0 - 1e-4);
    let down_better = snap.search.pseudocosts.avg_down(bvar) * frac_down
        <= snap.search.pseudocosts.avg_up(bvar) * (1.0 - frac_down);
    let (dive_child, sibling) = if down_better {
        (left, right)
    } else {
        (right, left)
    };
    (
        (
            iters,
            lp_obj,
            extra_inc,
            OptimalStepOutcome::Branched(sibling),
        ),
        Some(dive_child),
    )
}

pub(super) fn push_serial_domain_fixed(
    st: &mut TreeState<'_, '_>,
    (node_id, depth): (NodeId, u32),
    (node_lp_min_obj, node_safe_min_dual, cert_dual): (f64, f64, Option<f64>),
    child_basis: Arc<Basis>,
    (parent_chain, mut extra_delta, dbg_in_node): (&BoundChain, Vec<BoundChange>, bool),
    fix_bc: BoundChange,
) -> bool {
    let child_dual = node_safe_min_dual.max(cert_dual.unwrap_or(f64::NEG_INFINITY));
    if st.inc.bound_fathoms(child_dual) {
        paranoia_assert_node_not_pruned(dbg_in_node, "sb_domain_fixed_dual_cutoff");
        record_serial_bound_prune(st, depth, BoundPruneSite::StrongBranch);
        return false;
    }
    st.record_pruned_node_weight(depth + 1);
    extra_delta.push(fix_bc);
    push_domain_fixed_child(
        st,
        Some(node_id),
        depth + 1,
        (node_lp_min_obj, child_dual),
        Some(child_basis),
        parent_chain.extend_with(extra_delta),
        true,
    );
    true
}

#[inline]
pub(super) fn record_serial_bound_prune(
    st: &mut TreeState<'_, '_>,
    depth: u32,
    site: BoundPruneSite,
) {
    st.record_pruned_node_weight(depth);
    st.metrics.telemetry.search.record_bound_prune(site, 1);
    st.exec.plunge_mut().steps = 0;
}

#[inline]
pub(super) fn record_serial_infeas_prune(st: &mut TreeState<'_, '_>, depth: u32) {
    st.record_pruned_node_weight(depth);
    st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
    st.exec.plunge_mut().steps = 0;
}

#[inline]
pub(super) fn lp_bound_prune_site(status: LpStatus) -> BoundPruneSite {
    if status == LpStatus::DualCutoff {
        BoundPruneSite::LpCutoff
    } else {
        BoundPruneSite::LpOpt
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FbbtInfeasAction {
    PruneOnly,
    LearnConflict,
}

pub(super) fn handle_serial_fbbt_infeasible(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    node: &SearchNode,
    dbg_in_node: bool,
    action: FbbtInfeasAction,
) -> LoopControl {
    paranoia_assert_node_not_pruned(dbg_in_node, "node_fbbt_infeasible");
    st.record_pruned_node_weight(node.depth);
    st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
    if action == FbbtInfeasAction::LearnConflict && st.handle_fbbt_infeasible(env, node) {
        st.ctrl.pruned_tree_weight = 1.0;
        st.ctrl.open_nodes.clear();
        st.exec.plunge_mut().active_node = None;
        return LoopControl::Break;
    }
    st.exec.plunge_mut().steps = 0;
    LoopControl::Continue
}

pub(super) fn handle_serial_lp_infeasible(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    node: &SearchNode,
    farkas_ray: Option<&[(usize, f64)]>,
    dbg_in_node: bool,
) -> LoopControl {
    paranoia_assert_node_not_pruned(dbg_in_node, "node_lp_infeasible");
    st.record_pruned_node_weight(node.depth);
    st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
    let (w_lb, w_ub) = (st.buf.node_lb.clone(), st.buf.node_ub.clone());
    if st.handle_lp_infeasible(env, node, farkas_ray, (&w_lb, &w_ub), true) {
        st.ctrl.pruned_tree_weight = 1.0;
        st.ctrl.open_nodes.clear();
        st.exec.plunge_mut().active_node = None;
        return LoopControl::Break;
    }
    st.exec.plunge_mut().steps = 0;
    LoopControl::Continue
}

pub(super) fn check_stop_limits(env: &TreeEnv<'_>, st: &mut TreeState<'_, '_>) -> bool {
    let reason = if is_interrupted() {
        Some(SolveStatus::Interrupted)
    } else if env.budget.is_work_exceeded() {
        Some(SolveStatus::WorkLimit)
    } else if env.budget.is_time_exceeded() {
        Some(SolveStatus::TimeLimit)
    } else if env
        .effective_node_limit
        .cap()
        .is_some_and(|cap| st.ctrl.nodes_processed >= cap)
    {
        Some(SolveStatus::NodeLimit)
    } else if env.budget.lp_iters_exceeded(st.metrics.lp_iters) {
        Some(SolveStatus::IterationLimit)
    } else {
        None
    };
    if let Some(r) = reason {
        st.ctrl.incomplete = true;
        st.ctrl.stop_reason = r;
        return true;
    }
    false
}

pub(super) fn serial_lp_stop_reason(
    budget: Budget,
    lp_iters: u64,
    status: LpStatus,
) -> SolveStatus {
    if is_interrupted() {
        SolveStatus::Interrupted
    } else if budget.is_work_exceeded() {
        SolveStatus::WorkLimit
    } else if budget.lp_iters_exceeded(lp_iters) || status == LpStatus::IterationLimit {
        SolveStatus::IterationLimit
    } else {
        SolveStatus::TimeLimit
    }
}
