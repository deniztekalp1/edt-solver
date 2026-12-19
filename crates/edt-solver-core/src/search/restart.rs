//! Deterministic B&B search restarts and adaptive deterministic node selection.
//!
//! Never branches on wall-clock time: all restart triggers and node-selection transitions
//! are pure functions of deterministic search counters, global domain fixings, conflict counts,
//! incumbent objective, and certified dual bounds.

use crate::index::NodeId;
use crate::lp::Basis;
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::replay_trace::EpochReason;
use crate::search::bound_chain::BoundChain;
use crate::search::branching::{
    BranchCtx, BranchDecision, SoundBranchCtx, SoundBranchMut, select_branching_decision,
};
use crate::search::leaf::{
    debug_sol_in_node, paranoia_assert_node_not_pruned, paranoia_check_node_bounds,
};
use crate::search::types::{
    BoundChange, BranchParentMeta, SearchNode, gap_closed, make_branch_children,
};
use crate::search::{BOUND_TOL, MAX_PLUNGE_DEPTH, TreeEnv, TreeState};
use crate::toggles::Component;
use std::sync::Arc;

/// Maximum number of mid-tree deterministic restarts per B&B solve.
pub(super) const MAX_SEARCH_RESTARTS: u32 = 2;
/// Earliest node count at which a mid-tree restart may trigger.
pub(super) const RESTART_MIN_NODES: u64 = 150;
/// Latest node count at which a mid-tree restart may trigger.
pub(super) const RESTART_MAX_NODES: u64 = 2_000;
/// Minimum nodes processed between consecutive restarts.
pub(super) const RESTART_MIN_SPACING: u64 = 150;
/// Percentage of unfixed integer variables globally fixed required to trigger a domain restart.
pub(super) const RESTART_FIXED_INT_PCT: usize = 8;
/// Number of new global conflict clauses learned while dual bound is stuck to trigger a restart.
pub(super) const RESTART_NEW_CONFLICTS: usize = 32;

/// Deterministic adaptive node-selection regime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NodeSelectionMode {
    /// No feasible solution yet: deeper best-estimate plunging with periodic best-bound every 16 nodes.
    FeasibilitySeeking,
    /// Incumbent exists with relative gap > 5%: balanced hybrid plunging + best-bound.
    HybridBalanced,
    /// Incumbent exists with 2% < relative gap <= 5%: short plunges with strong best-bound bias.
    ProofClosing,
    /// Incumbent exists with relative gap <= 2%: best-bound with short frontier plunging to reuse LU factors.
    PureBestBound,
}

/// Deterministic relative gap `max(0, inc - dual) / max(|inc|, |dual|, 1)` in minimization space.
#[inline]
pub(super) fn relative_gap(inc_min: f64, dual_min: f64) -> f64 {
    if !inc_min.is_finite() || !dual_min.is_finite() {
        return f64::INFINITY;
    }
    let diff = (inc_min - dual_min).max(0.0);
    let denom = inc_min.abs().max(dual_min.abs()).max(1.0);
    diff / denom
}

/// Selects the deterministic node-selection regime from current incumbent and global dual bound.
#[inline]
pub(super) fn select_node_mode(inc_min_obj: Option<f64>, cur_dual: f64) -> NodeSelectionMode {
    let Some(inc) = inc_min_obj else {
        return NodeSelectionMode::FeasibilitySeeking;
    };
    let gap = relative_gap(inc, cur_dual);
    if gap <= 0.02 {
        NodeSelectionMode::PureBestBound
    } else if gap <= 0.05 {
        NodeSelectionMode::ProofClosing
    } else {
        NodeSelectionMode::HybridBalanced
    }
}

/// Maximum consecutive plunge steps allowed under `mode`.
#[inline]
pub(super) const fn max_plunge_depth_for_mode(mode: NodeSelectionMode) -> u32 {
    match mode {
        NodeSelectionMode::FeasibilitySeeking => MAX_PLUNGE_DEPTH + 4,
        NodeSelectionMode::HybridBalanced => MAX_PLUNGE_DEPTH,
        NodeSelectionMode::ProofClosing => 3,
        NodeSelectionMode::PureBestBound => 2,
    }
}

/// Returns `true` when the serial loop should interrupt plunging and pop the global best-bound node.
#[inline]
pub(super) const fn should_force_best_bound(mode: NodeSelectionMode, nodes_processed: u64) -> bool {
    match mode {
        NodeSelectionMode::PureBestBound => nodes_processed.is_multiple_of(3),
        NodeSelectionMode::ProofClosing => nodes_processed.is_multiple_of(8),
        NodeSelectionMode::FeasibilitySeeking => nodes_processed.is_multiple_of(16),
        NodeSelectionMode::HybridBalanced => nodes_processed.is_multiple_of(32),
    }
}

/// Pops the next serial B&B node according to the active adaptive [`NodeSelectionMode`].
pub(super) fn pop_adaptive_serial_node(st: &mut TreeState<'_, '_>) -> Option<SearchNode> {
    let cur_dual = st.current_dual_bound(None);
    let mode = select_node_mode(st.inc.min_obj, cur_dual);
    if should_force_best_bound(mode, st.nodes_processed) && !st.open_nodes.is_empty() {
        if let Some(p_node) = st.active_plunge.take() {
            st.push_open_node(p_node);
        }
        st.plunge_steps = 0;
        return st.open_nodes.pop();
    }
    if let Some(p_node) = st.active_plunge.take() {
        return Some(p_node);
    }
    st.plunge_steps = 0;
    st.open_nodes.pop()
}

/// Returns `true` if `child_dual` stays close enough to the global best open bound
/// to justify short plunging under `PureBestBound` without drifting from the proof frontier.
#[inline]
pub(super) fn within_best_bound_frontier(
    child_dual: f64,
    best_open_dual: Option<f64>,
    inc_min_obj: Option<f64>,
) -> bool {
    let Some(best_open) = best_open_dual else {
        return true;
    };
    let gap_margin = inc_min_obj.map_or(0.0, |inc| 0.05 * (inc - best_open).max(0.0));
    let tol = gap_margin.max(1e-6 * (1.0 + best_open.abs()));
    child_dual <= best_open + tol
}

/// Pushes a single preferred child either into `active_plunge` or `open_nodes` per [`NodeSelectionMode`].
pub(super) fn push_adaptive_single_child(st: &mut TreeState<'_, '_>, child: SearchNode) {
    let cur_dual = st.current_dual_bound(Some(child.dual_bound));
    let mode = select_node_mode(st.inc.min_obj, cur_dual);
    let cap = max_plunge_depth_for_mode(mode);
    let frontier_ok = mode != NodeSelectionMode::PureBestBound
        || within_best_bound_frontier(
            child.dual_bound,
            st.open_nodes.peek().map(|n| n.dual_bound),
            st.inc.min_obj,
        );
    if st.plunge_steps < cap && frontier_ok {
        st.active_plunge = Some(child);
        st.plunge_steps += 1;
    } else {
        st.push_open_node(child);
        st.plunge_steps = 0;
    }
    st.record_open_nodes();
}

/// Counts integer variables whose root domain is not yet fixed (`ub - lb > BOUND_TOL`).
pub(super) fn count_unfixed_ints(int_vars: &[usize], lb: &[f64], ub: &[f64]) -> usize {
    int_vars
        .iter()
        .filter(|&&j| ub[j] - lb[j] > BOUND_TOL)
        .count()
}

/// Deterministic tracker governing mid-tree search restarts.
#[derive(Debug, Clone)]
pub(super) struct RestartState {
    pub(super) restarts_done: u32,
    pub(super) last_restart_nodes: u64,
    pub(super) baseline_unfixed_ints: usize,
    pub(super) baseline_conflicts: usize,
    pub(super) baseline_dual: f64,
}

impl RestartState {
    pub(super) fn new(
        int_vars: &[usize],
        root_lb: &[f64],
        root_ub: &[f64],
        conflicts_len: usize,
        root_min_dual: f64,
    ) -> Self {
        Self {
            restarts_done: 0,
            last_restart_nodes: 0,
            baseline_unfixed_ints: count_unfixed_ints(int_vars, root_lb, root_ub),
            baseline_conflicts: conflicts_len,
            baseline_dual: root_min_dual,
        }
    }

    /// Evaluates the pure deterministic restart trigger condition.
    pub(super) fn should_restart(
        &self,
        nodes_processed: u64,
        cur_unfixed_ints: usize,
        cur_conflicts: usize,
        cur_dual: f64,
    ) -> bool {
        if self.restarts_done >= MAX_SEARCH_RESTARTS {
            return false;
        }
        if !(RESTART_MIN_NODES..=RESTART_MAX_NODES).contains(&nodes_processed) {
            return false;
        }
        if self.restarts_done > 0
            && nodes_processed < self.last_restart_nodes.saturating_add(RESTART_MIN_SPACING)
        {
            return false;
        }

        let newly_fixed = self.baseline_unfixed_ints.saturating_sub(cur_unfixed_ints);
        let domain_progress = self.baseline_unfixed_ints > 0
            && newly_fixed >= 2
            && newly_fixed.saturating_mul(100)
                >= self
                    .baseline_unfixed_ints
                    .saturating_mul(RESTART_FIXED_INT_PCT);

        let new_conflicts = cur_conflicts.saturating_sub(self.baseline_conflicts);
        let dual_stuck = !cur_dual.is_finite()
            || !self.baseline_dual.is_finite()
            || cur_dual <= self.baseline_dual + 1e-6 * (1.0 + self.baseline_dual.abs());
        let conflict_progress = new_conflicts >= RESTART_NEW_CONFLICTS && dual_stuck;

        domain_progress || conflict_progress
    }

    pub(super) fn record_restart(
        &mut self,
        nodes_processed: u64,
        unfixed_ints: usize,
        conflicts_len: usize,
        new_root_dual: f64,
    ) {
        self.restarts_done += 1;
        self.last_restart_nodes = nodes_processed;
        self.baseline_unfixed_ints = unfixed_ints;
        self.baseline_conflicts = conflicts_len;
        self.baseline_dual = new_root_dual;
    }
}

/// Outcome of attempting a deterministic mid-tree search restart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RestartExec {
    NoRestart,
    Restarted,
    TreeFinished,
}

/// Checks deterministic restart triggers and executes a sound mid-tree restart if warranted.
pub(super) fn maybe_run_search_restart(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
) -> RestartExec {
    if !env.config.toggles.is_enabled(Component::Restarts) || !can_safely_restart(st) {
        return RestartExec::NoRestart;
    }
    let cur_unfixed = count_unfixed_ints(&st.int_vars, &st.root_lb, &st.root_ub);
    let cur_dual = st.current_dual_bound(None);
    if !st.restart.should_restart(
        st.nodes_processed,
        cur_unfixed,
        st.conflicts.len(),
        cur_dual,
    ) {
        return RestartExec::NoRestart;
    }
    execute_search_restart(env, st)
}

fn can_safely_restart(st: &TreeState<'_, '_>) -> bool {
    !st.incomplete
        && !st.worker_failed
        && st.unresolved_nodes.is_empty()
        && st.lost_node_min_dual.is_none()
        && st.total_open_nodes() >= 2
}

/// Executes a sound tree restart preserving incumbents, pseudocosts, conflict clauses,
/// global root bounds, and certified dual bound.
pub(super) fn execute_search_restart(env: &TreeEnv<'_>, st: &mut TreeState<'_, '_>) -> RestartExec {
    if !can_safely_restart(st) {
        return RestartExec::NoRestart;
    }
    let cur_dual = st.current_dual_bound(None);
    if let Some(best_min) = st.inc.min_obj
        && gap_closed(best_min, cur_dual)
    {
        st.metrics.telemetry.search.nodes_pruned_bound += st.total_open_nodes() as u64;
        st.clear_all_open_nodes();
        return RestartExec::TreeFinished;
    }

    let prop_mark = ProfileMark::start();
    let prop_ok = st.fbbt.propagate_all(
        &st.reduced,
        &st.lp_epoch.lp,
        &mut st.root_lb,
        &mut st.root_ub,
    );
    st.metrics
        .profiler
        .record(ProfileComponent::Propagation, prop_mark);
    if !prop_ok {
        let dbg_better = env.debug_sol.is_some_and(|dbg| {
            st.inc
                .min_obj
                .is_none_or(|bm| dbg.min_obj(env.orig_problem) < bm - 1e-5)
        });
        paranoia_assert_node_not_pruned(dbg_better, "search_restart_root_fbbt_infeasible");
        st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
        st.clear_all_open_nodes();
        return RestartExec::TreeFinished;
    }

    let valid_dual = match st.inc.min_obj {
        Some(bm) => cur_dual.min(bm),
        None => cur_dual,
    };
    if valid_dual.is_finite() {
        st.root_min_dual = st.root_min_dual.max(valid_dual);
    }

    if let Some(dbg) = env.debug_sol {
        let dbg_better = st
            .inc
            .min_obj
            .is_none_or(|bm| dbg.min_obj(env.orig_problem) < bm - 1e-5);
        if dbg_better {
            dbg.check_reduced_bounds(
                &st.map.reduced_to_orig,
                &st.root_lb,
                &st.root_ub,
                "search_restart_root_bounds",
            );
            if st.root_min_dual.is_finite() {
                dbg.check_min_dual(env.orig_problem, st.root_min_dual, "search_restart_dual");
            }
        }
    }

    st.clear_all_open_nodes();
    push_domain_fixed_child(
        st,
        None,
        0,
        (st.root_min_dual, st.root_min_dual),
        st.root_basis.clone(),
        BoundChain::empty(),
        false,
    );

    let new_unfixed = count_unfixed_ints(&st.int_vars, &st.root_lb, &st.root_ub);
    st.restart.record_restart(
        st.nodes_processed,
        new_unfixed,
        st.conflicts.len(),
        st.root_min_dual,
    );
    st.tree_cuts.sep.on_restart(st.nodes_processed);
    st.tree_cuts.fresh.on_restart(st.nodes_processed);
    st.start_replay_epoch(EpochReason::SearchRestart);
    RestartExec::Restarted
}

/// Applies sound complementary-branch common deductions onto `lb`/`ub` and `extra_changes`,
/// checking live `--features paranoia` invariants when `dbg_in_node` holds.
///
/// Returns `false` iff the combined common deductions prove the node domain empty.
pub(super) fn apply_sb_common_deductions(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    extra_changes: Option<&mut Vec<BoundChange>>,
    deductions: &[BoundChange],
    is_root: bool,
    dbg_in_node: bool,
) -> bool {
    if deductions.is_empty() {
        return true;
    }
    let (lb, ub) = if is_root {
        (&mut st.root_lb, &mut st.root_ub)
    } else {
        (&mut st.node_lb, &mut st.node_ub)
    };
    let mut changes = extra_changes;
    for &bc in deductions {
        let c = bc.col as usize;
        let improved = if bc.is_lower && bc.bound > lb[c] + BOUND_TOL {
            lb[c] = bc.bound;
            true
        } else if !bc.is_lower && bc.bound < ub[c] - BOUND_TOL {
            ub[c] = bc.bound;
            true
        } else {
            false
        };
        if lb[c] > ub[c] + BOUND_TOL {
            paranoia_assert_node_not_pruned(dbg_in_node, "sb_common_deduction_infeasible");
            return false;
        }
        if improved && let Some(ref mut list) = changes {
            list.push(bc);
        }
    }
    let bounds = if is_root {
        (&st.root_lb[..], &st.root_ub[..])
    } else {
        (&st.node_lb[..], &st.node_ub[..])
    };
    paranoia_check_node_bounds(
        dbg_in_node,
        env.debug_sol,
        env.orig_problem,
        &st.map.reduced_to_orig,
        st.inc.min_obj,
        bounds,
        "sb_common_deductions",
    );
    true
}

/// Shared tree-level strong-branching / pseudocost selector used by both root seeding and serial nodes.
pub(super) fn select_tree_branch_decision(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    depth: u32,
    parent_min_obj: f64,
    primal: &[f64],
    basis: &Basis,
    is_root: bool,
) -> BranchDecision {
    let use_sb = if is_root {
        env.config.enable_strong_branching
    } else {
        env.config.enable_strong_branching
            && depth <= 12
            && st.sb_lp_iters <= (st.metrics.lp_iters / 4) + 6_000
    };
    let (node_lb, node_ub) = if is_root {
        (&st.root_lb[..], &st.root_ub[..])
    } else {
        (&st.node_lb[..], &st.node_ub[..])
    };
    select_branching_decision(
        &SoundBranchCtx {
            base: BranchCtx {
                reduced: &st.reduced,
                node_lb,
                node_ub,
                primal,
                basis,
                int_vars: &st.int_vars,
                conflicts: &st.conflicts,
                parent_min_obj,
                inc_min_obj: st.inc.min_obj,
                enable_strong_branching: use_sb,
                depth,
                seed: env.config.seed,
                threads: env.num_workers,
                budget: env.budget,
            },
            lp: &st.lp_epoch.lp,
            obj_is_integral: env.obj_is_integral,
        },
        &mut SoundBranchMut {
            lp_solver: &mut st.lp_solver,
            sb_scratch: &mut st.sb_scratch,
            pseudocosts: &mut st.pseudocosts,
            pc_var: &mut st.pc_var,
            lp_iters: &mut st.metrics.lp_iters,
            sb_lp_iters: &mut st.sb_lp_iters,
            telemetry: &mut st.metrics.telemetry,
            profiler: &mut st.metrics.profiler,
        },
    )
}

/// Seeds initial B&B children from the solved root LP with sound common deductions and certified duals.
pub(super) fn seed_root_children(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    root_primal: &[f64],
    root_basis: &Arc<Basis>,
    root_min_obj: f64,
) -> bool {
    let dbg_in_root = debug_sol_in_node(
        env.debug_sol,
        env.orig_problem,
        &st.map.reduced_to_orig,
        st.inc.min_obj,
        (&st.root_lb, &st.root_ub),
    );
    match select_tree_branch_decision(env, st, 0, root_min_obj, root_primal, root_basis, true) {
        BranchDecision::Branch {
            var: bvar,
            down_cert_dual,
            up_cert_dual,
            extra_deductions,
        } => {
            if !apply_sb_common_deductions(env, st, None, &extra_deductions, true, dbg_in_root) {
                st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
                return false;
            }
            let active_cuts = Arc::clone(&st.lp_epoch.active_cuts);
            let meta = BranchParentMeta {
                parent_id: NodeId(0),
                bvar,
                x_val: root_primal[bvar],
                depth: 0,
                dual_bound: st.root_min_dual,
                parent_lp_obj: root_min_obj,
                basis: root_basis,
                active_cuts: &active_cuts,
            };
            let (mut left, mut right) = make_branch_children(
                &meta,
                &BoundChain::empty(),
                Vec::new(),
                &mut st.next_node_id,
            );
            left.dual_bound = left
                .dual_bound
                .max(down_cert_dual.unwrap_or(f64::NEG_INFINITY));
            right.dual_bound = right
                .dual_bound
                .max(up_cert_dual.unwrap_or(f64::NEG_INFINITY));
            left.bound_changes =
                left.bound_changes
                    .extend_with(st.symmetry.orbital_fixings_for_zero_branch(
                        &st.reduced,
                        bvar,
                        &st.root_lb,
                        &st.root_ub,
                        (env.debug_sol, &st.map.reduced_to_orig),
                    ));
            st.push_open_node(left);
            st.push_open_node(right);
            st.record_open_nodes();
            true
        }
        BranchDecision::DomainFixed {
            var,
            is_lower,
            bound,
            from_cutoff,
            cert_dual,
            extra_deductions,
        } => {
            if !apply_sb_common_deductions(env, st, None, &extra_deductions, true, dbg_in_root) {
                st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
                return false;
            }
            let child_dual = st.root_min_dual.max(cert_dual.unwrap_or(f64::NEG_INFINITY));
            if st.inc.min_obj.is_some_and(|bm| gap_closed(bm, child_dual)) {
                paranoia_assert_node_not_pruned(dbg_in_root, "root_sb_domain_fixed_cutoff");
                st.metrics.telemetry.search.nodes_pruned_bound += 1;
                return false;
            }
            push_domain_fixed_child(
                st,
                Some(NodeId(0)),
                1,
                (root_min_obj, child_dual),
                Some(Arc::clone(root_basis)),
                BoundChain::from_vec(vec![BoundChange {
                    col: var as u32,
                    is_lower,
                    bound,
                    from_rc_fix: from_cutoff,
                }]),
                false,
            );
            true
        }
        BranchDecision::Infeasible => {
            paranoia_assert_node_not_pruned(dbg_in_root, "root_sb_both_pruned");
            st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
            false
        }
        BranchDecision::AllIntegral => {
            st.record_unresolved_dual_node(NodeId(0), 0, st.root_min_dual);
            false
        }
    }
}

/// Pushes both children of a serial B&B branch using certified child duals and adaptive plunging.
pub(super) fn push_serial_branch_children(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    meta: &BranchParentMeta<'_>,
    parent_chain: &BoundChain,
    extra_delta: Vec<BoundChange>,
    cert_duals: (Option<f64>, Option<f64>),
) {
    let (mut left, mut right) =
        make_branch_children(meta, parent_chain, extra_delta, &mut st.next_node_id);
    left.dual_bound = left
        .dual_bound
        .max(cert_duals.0.unwrap_or(f64::NEG_INFINITY));
    right.dual_bound = right
        .dual_bound
        .max(cert_duals.1.unwrap_or(f64::NEG_INFINITY));
    left.bound_changes =
        left.bound_changes
            .extend_with(st.symmetry.orbital_fixings_for_zero_branch(
                &st.reduced,
                meta.bvar,
                &st.node_lb,
                &st.node_ub,
                (env.debug_sol, &st.map.reduced_to_orig),
            ));
    let down_better = match cert_duals {
        (Some(dc), Some(uc)) => dc <= uc,
        _ => {
            st.pseudocosts.avg_down(meta.bvar) * left.parent_frac
                <= st.pseudocosts.avg_up(meta.bvar) * right.parent_frac
        }
    };
    let (preferred, other) = if down_better {
        (left, right)
    } else {
        (right, left)
    };
    st.push_open_node(other);
    push_adaptive_single_child(st, preferred);
}

/// Pushes a single child (or restarted root) via adaptive plunging or directly onto `open_nodes`.
pub(super) fn push_domain_fixed_child(
    st: &mut TreeState<'_, '_>,
    parent_id: Option<NodeId>,
    child_depth: u32,
    objs: (f64, f64),
    basis: Option<Arc<Basis>>,
    bound_changes: BoundChain,
    use_plunge: bool,
) {
    let child = st.make_domain_fixed_child(parent_id, child_depth, objs, basis, bound_changes);
    if use_plunge {
        push_adaptive_single_child(st, child);
    } else {
        st.push_open_node(child);
        st.record_open_nodes();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::Budget;
    use crate::index::ColIdx;
    use crate::paranoia::DebugSolution;
    use crate::presolve::PresolveMap;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::search::node::run_serial_node_step;
    use crate::search::root::{RootEnv, RootOutcome, solve_root_with_restarts};
    use crate::search::types::{SearchConfig, SearchProblem};
    use crate::search::{LoopControl, run_branch_and_bound};
    use crate::stats::SolveStatus;
    use crate::toggles::SolverToggles;

    #[test]
    fn adaptive_node_selection_modes_follow_deterministic_gap_thresholds() {
        assert_eq!(
            select_node_mode(None, -10.0),
            NodeSelectionMode::FeasibilitySeeking
        );
        assert_eq!(
            max_plunge_depth_for_mode(NodeSelectionMode::FeasibilitySeeking),
            MAX_PLUNGE_DEPTH + 4
        );
        assert!(should_force_best_bound(
            NodeSelectionMode::FeasibilitySeeking,
            16
        ));
        assert!(!should_force_best_bound(
            NodeSelectionMode::FeasibilitySeeking,
            15
        ));

        // Gap = (100 - 90) / 100 = 10% -> HybridBalanced
        assert_eq!(
            select_node_mode(Some(100.0), 90.0),
            NodeSelectionMode::HybridBalanced
        );
        // Gap = (100 - 96) / 100 = 4% -> ProofClosing
        assert_eq!(
            select_node_mode(Some(100.0), 96.0),
            NodeSelectionMode::ProofClosing
        );
        assert_eq!(
            max_plunge_depth_for_mode(NodeSelectionMode::ProofClosing),
            3
        );
        // Gap = (100 - 98.5) / 100 = 1.5% -> PureBestBound (short frontier plunge depth 2!)
        assert_eq!(
            select_node_mode(Some(100.0), 98.5),
            NodeSelectionMode::PureBestBound
        );
        assert_eq!(
            max_plunge_depth_for_mode(NodeSelectionMode::PureBestBound),
            2
        );
        assert!(should_force_best_bound(NodeSelectionMode::PureBestBound, 6));
        assert!(!should_force_best_bound(
            NodeSelectionMode::PureBestBound,
            7
        ));
        assert!(within_best_bound_frontier(98.55, Some(98.5), Some(100.0)));
        assert!(!within_best_bound_frontier(98.7, Some(98.5), Some(100.0)));
    }

    #[test]
    fn restart_trigger_checks_window_domain_fixings_conflicts_and_cap() {
        let mut rs = RestartState {
            restarts_done: 0,
            last_restart_nodes: 0,
            baseline_unfixed_ints: 50,
            baseline_conflicts: 0,
            baseline_dual: -100.0,
        };
        // Too early (< 150 nodes)
        assert!(!rs.should_restart(149, 40, 50, -100.0));
        // Too late (> 2000 nodes)
        assert!(!rs.should_restart(2_001, 40, 50, -100.0));
        // Below 8% fixed (3/50 = 6%) and < 32 conflicts
        assert!(!rs.should_restart(200, 47, 20, -100.0));
        // 8% fixed (4/50 = 8%) triggers!
        assert!(rs.should_restart(200, 46, 0, -90.0));
        // 32 conflicts with stuck dual triggers!
        assert!(rs.should_restart(200, 50, 32, -100.0));
        // 32 conflicts when dual has already advanced does NOT trigger!
        assert!(!rs.should_restart(200, 50, 32, -95.0));

        // After 1st restart at node 200, must wait >= 150 nodes before 2nd restart.
        rs.record_restart(200, 46, 32, -98.0);
        assert!(!rs.should_restart(300, 30, 100, -98.0));
        assert!(rs.should_restart(350, 40, 32, -98.0));

        // After 2nd restart, cap MAX_SEARCH_RESTARTS = 2 blocks further restarts.
        rs.record_restart(350, 40, 64, -98.0);
        assert!(!rs.should_restart(600, 10, 200, -98.0));
    }

    fn make_multi_node_binary_mip() -> (MipProblem, f64, Vec<f64>) {
        // 12-variable odd-capacity binary MIP with a genuine integrality gap (LP allows 0.5 per var
        // across odd-capacity triples; integer optimum requires branching across multiple nodes).
        let n = 12usize;
        let profits = [
            -11.0, -10.0, -10.0, -9.0, -9.0, -8.0, -8.0, -7.0, -7.0, -6.0, -5.0, -4.0,
        ];
        let vars: Vec<Variable> = (0..n)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: profits[j],
            })
            .collect();
        let triples: [([u32; 3], f64); 6] = [
            ([0, 1, 2], 3.0),
            ([3, 4, 5], 3.0),
            ([6, 7, 8], 3.0),
            ([9, 10, 11], 3.0),
            ([0, 3, 6], 3.0),
            ([1, 4, 7], 3.0),
        ];
        let mut rows: Vec<ConstraintRow> = triples
            .iter()
            .enumerate()
            .map(|(idx, &(cols, rhs))| ConstraintRow {
                name: format!("t{idx}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs,
                cols: cols.into_iter().map(ColIdx).collect(),
                vals: vec![2.0, 2.0, 2.0],
            })
            .collect();
        rows.push(ConstraintRow {
            name: "cap".to_string(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 7.0,
            cols: (0..n).map(|j| ColIdx(j as u32)).collect(),
            vals: vec![2.0; n],
        });
        let prob = MipProblem::new(
            "restart_exact_mip".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let mut best_obj = f64::INFINITY;
        let mut best_sol = vec![0.0; n];
        for mask in 0u64..(1u64 << n) {
            let x: Vec<f64> = (0..n).map(|j| f64::from(((mask >> j) & 1) as u8)).collect();
            let feas = prob.rows.iter().all(|r| {
                let act: f64 = r
                    .cols
                    .iter()
                    .zip(r.vals.iter())
                    .map(|(&c, &a)| a * x[c.as_usize()])
                    .sum();
                act <= r.rhs + 1e-9
            });
            if feas {
                let obj = prob.eval_obj(&x);
                if obj < best_obj {
                    best_obj = obj;
                    best_sol = x;
                }
            }
        }
        (prob, best_obj, best_sol)
    }

    fn run_forced_restart_session(
        prob: &MipProblem,
        sp: SearchProblem<'_>,
        cfg: &SearchConfig,
        dbg: &DebugSolution,
    ) -> Option<crate::search::types::SearchOutput> {
        let root_env = RootEnv {
            orig_problem: prob,
            config: cfg,
            debug_sol: Some(dbg),
            budget: Budget::deterministic(None, None),
            obj_is_integral: true,
        };
        let mut trace = crate::trace_log::TraceLog::default();
        let RootOutcome::Ready(ready) = solve_root_with_restarts(&root_env, sp, &mut trace, None)
        else {
            return None;
        };
        let env = TreeEnv {
            orig_problem: prob,
            config: cfg,
            debug_sol: Some(dbg),
            budget: Budget::deterministic(None, None),
            obj_is_integral: true,
            effective_node_limit: None,
            num_workers: 1,
        };
        let (mut st, root_primal, root_basis, root_obj) =
            TreeState::from_root(*ready, 1, true, &mut trace, None);
        let root_min_obj = crate::search::types::to_min_obj(prob.obj_sense, root_obj);
        assert!(seed_root_children(
            &env,
            &mut st,
            &root_primal,
            &root_basis,
            root_min_obj
        ));
        // Valid conflict clause: x0=1 & x1=1 is forbidden since 2*x0 + 2*x1 + 2*x2 <= 3!
        assert!(st.conflicts.add_clause(vec![(0, true), (1, true)]));
        let conflicts_before = st.conflicts.len();

        for _ in 0..3 {
            if matches!(run_serial_node_step(&env, &mut st), LoopControl::Break) {
                break;
            }
            if st.nodes_processed >= 3
                && st.open_nodes.len() + usize::from(st.active_plunge.is_some()) >= 2
            {
                break;
            }
        }
        let pc_before = st.pseudocosts.avg_down(0);
        let exec = execute_search_restart(&env, &mut st);
        assert_eq!(exec, RestartExec::Restarted);
        assert_eq!(st.restart.restarts_done, 1);
        assert_eq!(st.open_nodes.len(), 1);
        assert_eq!(st.conflicts.len(), conflicts_before);
        assert_eq!(st.pseudocosts.avg_down(0), pc_before);

        while !matches!(run_serial_node_step(&env, &mut st), LoopControl::Break) {}
        Some(st.finish())
    }

    #[test]
    fn mid_tree_deterministic_restart_preserves_exact_opt_knowledge_and_repeatability() {
        let (prob, true_opt, true_sol) = make_multi_node_binary_mip();
        let n = prob.num_vars();
        let map = PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: vec![None; n],
            postsolve_ops: Vec::new(),
        };
        let dbg = DebugSolution::new(true_sol, 1e-6);
        let cfg = SearchConfig {
            time_limit_s: 10.0,
            seed: 42,
            threads: 1,
            verbose: false,
            enable_strong_branching: false,
            enable_heuristics: false,
            max_nodes: None,
            allow_submip: false,
            toggles: SolverToggles::default(),
            lp_method: crate::lp::LpMethod::Auto,
            shadow_cut_pool: false,
        };
        let sp = SearchProblem {
            orig: &prob,
            reduced: &prob,
            map: &map,
            initial_conflicts: &[],
        };

        let out_a = run_forced_restart_session(&prob, sp, &cfg, &dbg);
        let out_b = run_forced_restart_session(&prob, sp, &cfg, &dbg);
        assert!(out_a.is_some() && out_b.is_some());
        if let (Some(out_a), Some(out_b)) = (out_a, out_b) {
            assert_eq!(out_a.status, SolveStatus::Optimal);
            assert!((out_a.primal_bound.unwrap_or(0.0) - true_opt).abs() < 1e-6);
            assert!((out_a.dual_bound.unwrap_or(0.0) - true_opt).abs() < 1e-6);
            assert_eq!(out_a.nodes, out_b.nodes);
            assert_eq!(out_a.lp_iters, out_b.lp_iters);
            assert_eq!(out_a.primal_bound, out_b.primal_bound);
        }

        let out_full = run_branch_and_bound(
            &sp,
            &cfg,
            Some(&dbg),
            Budget::deterministic(None, None),
            Vec::new(),
            None,
        );
        assert_eq!(out_full.status, SolveStatus::Optimal);
        assert!((out_full.primal_bound.unwrap_or(0.0) - true_opt).abs() < 1e-6);
    }
}
