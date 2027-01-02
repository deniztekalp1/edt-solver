use crate::budget::{Budget, is_interrupted};
use crate::index::NodeId;
use crate::lp::basis_compact::NodeBasis;
use crate::lp::{Basis, DualSimplexSolver, LpConfig, LpProblem, LpSolution, LpStatus};
use crate::profiler::{ComponentProfiler, ProfileComponent, ProfileMark};
use crate::search::leaf::{
    IntegralLeafOutcome, LeafBounds, LeafVerifyCtx, paranoia_assert_node_not_pruned,
    resolve_integral_leaf,
};
use crate::search::restart::{pop_adaptive_serial_node, push_domain_fixed_child};
use crate::search::tree_cuts::{
    LpEpochData, record_basis_migration_tel, resolve_node_basis_for_epoch, try_cut_free_fallback,
};
use crate::search::tree_state::{BoundChain, select_numerr_fallback_branch_var};
use crate::search::types::{
    BoundChange, BranchOrigin, Pseudocosts, SearchNode, node_safe_dual, to_min_obj,
};
use crate::search::{LoopControl, TreeEnv, TreeState};
use crate::stats::{BoundPruneSite, LpEpochTelemetry, LpTelemetry, SolveStatus};
use std::sync::Arc;

#[inline]
pub(super) fn clamp_cutoff_dual(db: f64, cutoff_dependent: bool, inc_min: Option<f64>) -> f64 {
    if cutoff_dependent {
        inc_min.map_or(db, |bm| db.min(bm))
    } else {
        db
    }
}

pub(super) fn solve_epoch_node_lp(
    lp_solver: &mut DualSimplexSolver,
    epoch: &LpEpochData,
    bases: (Option<&NodeBasis>, Option<&Basis>, bool),
    basis_unpack_buf: &mut Option<Basis>,
    bounds: (&[f64], &[f64]),
    lp_cfg_and_budget: (&LpConfig, Budget),
    tel: (&mut ComponentProfiler, &mut LpEpochTelemetry),
) -> NodeLpOut {
    let (node_basis, root_basis, prefer_warm_root) = bases;
    let (lp_cfg, budget) = lp_cfg_and_budget;
    let (profiler, epoch_tel) = tel;
    let lp_mark = ProfileMark::start();
    let (warm_basis, resolve_kind) = resolve_node_basis_for_epoch(
        node_basis,
        root_basis,
        prefer_warm_root,
        epoch,
        basis_unpack_buf,
    );
    let mut lp_out = solve_node_lp_with_retry(
        lp_solver, &epoch.lp, bounds, warm_basis, lp_cfg, budget, true,
    );
    let (_, lp_work) = lp_mark.elapsed();
    lp_out.lp_work = lp_work;
    record_basis_migration_tel(
        epoch_tel,
        resolve_kind,
        lp_out.iters,
        lp_out.safe_dual_tel.refactorizations,
    );
    profiler.record_lp_split(ProfileComponent::NodeLp, lp_mark, &lp_out.safe_dual_tel);
    lp_out
}

pub(super) enum NodeLpOutcome {
    CutoffPruned {
        farkas_ray: Option<Vec<(usize, f64)>>,
    },
    LpInfeasible {
        farkas_ray: Option<Vec<(usize, f64)>>,
    },
    Incomplete {
        status: LpStatus,
    },
    UnresolvedNumerical {
        status: LpStatus,
        fallback_branch: Option<(usize, f64)>,
    },
    Optimal(Box<LpSolution>),
}

pub(super) fn classify_node_lp_status(
    lp_sol: LpSolution,
    int_vars: &[usize],
    lp: &LpProblem,
    bounds: (&[f64], &[f64]),
    pseudocosts: &Pseudocosts,
    flags: (bool, bool),
) -> NodeLpOutcome {
    let (cutoff_tightened, iter_limit_is_budget) = flags;
    match lp_sol.status {
        LpStatus::Infeasible if cutoff_tightened => NodeLpOutcome::CutoffPruned {
            farkas_ray: lp_sol.farkas_ray,
        },
        LpStatus::Infeasible => NodeLpOutcome::LpInfeasible {
            farkas_ray: lp_sol.farkas_ray,
        },
        LpStatus::TimeLimit => NodeLpOutcome::Incomplete {
            status: LpStatus::TimeLimit,
        },
        LpStatus::IterationLimit if iter_limit_is_budget => NodeLpOutcome::Incomplete {
            status: LpStatus::IterationLimit,
        },
        status @ (LpStatus::IterationLimit | LpStatus::Unbounded) => {
            NodeLpOutcome::UnresolvedNumerical {
                status,
                fallback_branch: None,
            }
        }
        LpStatus::NumericalError => NodeLpOutcome::UnresolvedNumerical {
            status: LpStatus::NumericalError,
            fallback_branch: select_numerr_fallback_branch_var(int_vars, lp, bounds, pseudocosts),
        },
        LpStatus::DualCutoff | LpStatus::Optimal => NodeLpOutcome::Optimal(Box::new(lp_sol)),
    }
}

pub(super) enum NodeLeafStep {
    Verified(Vec<f64>),
    Infeasible,
    PrunedByBound,
    Fractional(Option<Vec<f64>>),
    Unresolved(Option<Vec<f64>>),
}

pub(super) fn resolve_node_integral_leaf(
    leaf_ctx: &LeafVerifyCtx<'_>,
    bounds: LeafBounds<'_>,
    clamp_inc_min: Option<f64>,
    lp_sol: &mut LpSolution,
    objs: (&mut f64, &mut f64),
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> NodeLeafStep {
    let (node_lp_min_obj, node_safe_min_dual) = objs;
    let clamp = |db: f64| clamp_inc_min.map_or(db, |bm| db.min(bm));
    match resolve_integral_leaf(leaf_ctx, bounds, lp_sol, lp_iters, lp_tel) {
        IntegralLeafOutcome::Verified(vals) => NodeLeafStep::Verified(vals),
        IntegralLeafOutcome::Infeasible => NodeLeafStep::Infeasible,
        IntegralLeafOutcome::PrunedByBound(db) => {
            *node_safe_min_dual = clamp(node_safe_min_dual.max(db));
            NodeLeafStep::PrunedByBound
        }
        IntegralLeafOutcome::Fractional {
            lp_sol: tight_sol,
            incumbent,
        } => {
            *lp_sol = *tight_sol;
            *node_lp_min_obj = to_min_obj(leaf_ctx.orig_problem.obj_sense, lp_sol.obj_value);
            *node_safe_min_dual = clamp(node_safe_dual(
                lp_sol,
                *node_safe_min_dual,
                leaf_ctx.orig_problem.obj_sense,
                leaf_ctx.obj_is_integral,
            ));
            NodeLeafStep::Fractional(incumbent)
        }
        IntegralLeafOutcome::Unresolved {
            incumbent,
            safe_min_dual,
        } => {
            *node_safe_min_dual = clamp(node_safe_min_dual.max(safe_min_dual));
            NodeLeafStep::Unresolved(incumbent)
        }
    }
}

pub(super) struct NodeLpOut {
    pub(super) sol: LpSolution,
    pub(super) iters: u64,
    pub(super) lp_work: u64,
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
            lp_work: 0,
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
        lp_work: 0,
        recovered,
        cut_free_fallback,
        extra_tel,
        safe_dual_tel,
    }
}

pub(super) fn node_lp_config_for_dual_floor(base: &LpConfig, node_dual_bound: f64) -> LpConfig {
    let mut cfg = base.clone();
    if node_dual_bound.is_finite() {
        cfg.safe_dual_mode = crate::lp::SafeDualPolicy::LazyCertify {
            min_gain_floor: node_dual_bound,
        };
    }
    cfg
}

pub(super) fn maybe_certify_node_lp_for_rc_fix(
    lp_solver: &mut DualSimplexSolver,
    lp_out: &mut NodeLpOut,
    int_vars: &[usize],
    inc_min_obj: Option<f64>,
) {
    if !lp_out.cut_free_fallback
        && lp_out.extra_tel.is_none()
        && let Some(inc_min) = inc_min_obj
        && let Some(extra_sd) =
            lp_solver.maybe_certify_for_int_rc_fix(&mut lp_out.sol, int_vars, inc_min)
    {
        lp_out.safe_dual_tel.merge(&extra_sd);
    }
}

pub(super) fn solve_serial_node_lp(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    node: &SearchNode,
    lp_cfg: &LpConfig,
) -> NodeLpOut {
    let node_cfg = node_lp_config_for_dual_floor(lp_cfg, node.dual_bound);
    let mut lp_out = solve_epoch_node_lp(
        &mut st.cuts.lp_solver,
        &st.cuts.lp_epoch,
        (node.basis.as_ref(), st.cuts.root_basis.as_deref(), true),
        &mut st.buf.basis_unpack_buf,
        (&st.buf.node_lb, &st.buf.node_ub),
        (&node_cfg, env.budget),
        (
            &mut st.metrics.profiler,
            &mut st.metrics.telemetry.lp_epochs,
        ),
    );
    maybe_certify_node_lp_for_rc_fix(
        &mut st.cuts.lp_solver,
        &mut lp_out,
        &st.model.int_vars,
        st.inc.min_obj(),
    );
    st.metrics.lp_iters += lp_out.iters;
    if node.branch_origin == BranchOrigin::StrongBranch {
        let sb = &mut st.metrics.telemetry.search.sb_economics;
        sb.child_lp_work = sb.child_lp_work.saturating_add(lp_out.lp_work);
        sb.child_lp_iters = sb.child_lp_iters.saturating_add(lp_out.iters);
    }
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

pub(super) fn fathom_open_queue_from(st: &mut TreeState<'_, '_>, top_depth: u32) {
    st.record_bound_prune(BoundPruneSite::Queue, 1 + st.ctrl.open_nodes.len() as u64);
    st.record_pruned_node_weight(top_depth);
    while let Some(n2) = st.ctrl.open_nodes.pop() {
        st.record_pruned_node_weight(n2.depth);
    }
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
            fathom_open_queue_from(st, node.depth);
            return SerialPop::Break;
        }
        record_serial_bound_prune(st, node.depth, BoundPruneSite::Queue);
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
        (Some(node_id), depth + 1, BranchOrigin::StrongBranch),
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

fn finish_serial_infeasible_prune(
    st: &mut TreeState<'_, '_>,
    depth: u32,
    global_fathomed: bool,
) -> LoopControl {
    st.record_pruned_node_weight(depth);
    st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
    if global_fathomed {
        st.ctrl.pruned_tree_weight = 1.0;
        st.ctrl.open_nodes.clear();
        st.exec.plunge_mut().active_node = None;
        return LoopControl::Break;
    }
    st.exec.plunge_mut().steps = 0;
    LoopControl::Continue
}

pub(super) fn handle_serial_fbbt_infeasible(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    node: &SearchNode,
    dbg_in_node: bool,
    action: FbbtInfeasAction,
) -> LoopControl {
    paranoia_assert_node_not_pruned(dbg_in_node, "node_fbbt_infeasible");
    let global_fathomed =
        action == FbbtInfeasAction::LearnConflict && st.handle_fbbt_infeasible(env, node);
    finish_serial_infeasible_prune(st, node.depth, global_fathomed)
}

pub(super) fn handle_serial_lp_infeasible(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    node: &SearchNode,
    farkas_ray: Option<&[(usize, f64)]>,
    dbg_in_node: bool,
) -> LoopControl {
    paranoia_assert_node_not_pruned(dbg_in_node, "node_lp_infeasible");
    let (w_lb, w_ub) = (st.buf.node_lb.clone(), st.buf.node_ub.clone());
    let global_fathomed = st.handle_lp_infeasible(env, node, farkas_ray, (&w_lb, &w_ub), true);
    finish_serial_infeasible_prune(st, node.depth, global_fathomed)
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
