//! Deterministic B&B search restarts and adaptive deterministic node selection.
//!
//! Never branches on wall-clock time: all restart triggers and node-selection transitions
//! are pure functions of deterministic search counters, global domain fixings, conflict counts,
//! incumbent objective, and certified dual bounds.

use crate::index::NodeId;
use crate::lp::Basis;
use crate::profiler::{ProfileComponent, ProfileMark};
#[cfg(test)]
use crate::search::MAX_PLUNGE_DEPTH;
use crate::search::branching::{
    BranchCtx, BranchDecision, SoundBranchCtx, SoundBranchMut, select_branching_decision,
};
use crate::search::leaf::{debug_sol_in_node, paranoia_assert_node_not_pruned};
#[cfg(test)]
use crate::search::tree_state::should_force_best_bound;
use crate::search::tree_state::{BoundChain, DeductionTarget};
pub(super) use crate::search::tree_state::{
    NodeSelectionMode, max_plunge_depth_for_mode, pop_adaptive_serial_node,
    push_adaptive_single_child, select_node_mode, within_best_bound_frontier,
};
use crate::search::types::{BoundChange, BranchOrigin, BranchParentMeta, make_branch_children};
use crate::search::{BOUND_TOL, TreeEnv, TreeState};
use crate::toggles::Component;
use std::sync::Arc;

pub(super) const MAX_SEARCH_RESTARTS: u32 = 5;
pub(super) const RESTART_MIN_NODES: u64 = 150;
pub(super) const RESTART_MAX_NODES: u64 = 20_000;
pub(super) const RESTART_MIN_SPACING: u64 = 150;
pub(super) const RESTART_FIXED_INT_PCT: usize = 8;
pub(super) const RESTART_NEW_CONFLICTS: usize = 32;
pub(super) const RESTART_MAX_PRUNED_WEIGHT: f64 = 0.50;
pub(super) const MAX_STAGNANT_RESTARTS: u32 = 2;
pub(super) const STAGNANT_RESTART_MIN_NODES_BACKED: u64 = 250;
pub(super) const STAGNANT_RESTART_MIN_NODES_PURE: u64 = 500;
pub(super) const STAGNANT_RESTART_MIN_NODES_CUTS: u64 = 300;
pub(super) const STAGNANT_RESTART_MAX_PRUNED_WEIGHT: f64 = 0.05;
pub(super) const STAGNANT_RESTART_PURE_MAX_PRUNED_WEIGHT: f64 = 0.02;
pub(super) const STAGNANT_RESTART_MIN_TREE_CUTS: u64 = 8;
pub(super) const STAGNANT_RESTART_ACCUM_CUTS: u64 = 16;
pub(super) const STAGNANT_RESTART_MIN_CONFLICTS: usize = 8;
pub(super) const STAGNANT_RESTART_MAX_GAP_CLOSED_FRAC: f64 = 0.10;

/// Counts integer variables whose root domain is not yet fixed (`ub - lb > BOUND_TOL`).
pub(super) fn count_unfixed_ints(int_vars: &[usize], lb: &[f64], ub: &[f64]) -> usize {
    int_vars
        .iter()
        .filter(|&&j| ub[j] - lb[j] > BOUND_TOL)
        .count()
}

#[derive(Debug, Clone, Copy)]
pub(super) struct StagnantRestartObs {
    pub(super) nodes_processed: u64,
    pub(super) stagnant_nodes: u64,
    pub(super) cur_unfixed_ints: usize,
    pub(super) cur_conflicts: usize,
    pub(super) cur_tree_cuts: u64,
    pub(super) cur_dual: f64,
    pub(super) inc_min_obj: Option<f64>,
    pub(super) pruned_tree_weight: f64,
}

/// Deterministic tracker governing mid-tree search restarts.
#[derive(Debug, Clone)]
pub(super) struct RestartState {
    pub(super) restarts_done: u32,
    pub(super) stagnant_restarts_done: u32,
    pub(super) last_restart_nodes: u64,
    pub(super) baseline_unfixed_ints: usize,
    pub(super) baseline_conflicts: usize,
    pub(super) baseline_tree_cuts: u64,
    pub(super) baseline_dual: f64,
}

impl RestartState {
    pub(super) fn new(
        int_vars: &[usize],
        root_lb: &[f64],
        root_ub: &[f64],
        conflicts_learned: usize,
        root_min_dual: f64,
    ) -> Self {
        Self {
            restarts_done: 0,
            stagnant_restarts_done: 0,
            last_restart_nodes: 0,
            baseline_unfixed_ints: count_unfixed_ints(int_vars, root_lb, root_ub),
            baseline_conflicts: conflicts_learned,
            baseline_tree_cuts: 0,
            baseline_dual: root_min_dual,
        }
    }

    fn min_spacing_for_next(&self) -> u64 {
        if self.restarts_done == 0 {
            0
        } else {
            RESTART_MIN_SPACING.saturating_mul(1u64 << (self.restarts_done - 1).min(10))
        }
    }

    fn min_conflicts_for_next(&self) -> usize {
        RESTART_NEW_CONFLICTS.saturating_mul(1usize << self.restarts_done.saturating_sub(1).min(10))
    }

    /// Evaluates the pure deterministic restart trigger condition.
    pub(super) fn should_restart(
        &self,
        nodes_processed: u64,
        cur_unfixed_ints: usize,
        cur_conflicts: usize,
        cur_dual: f64,
        pruned_tree_weight: f64,
    ) -> bool {
        if self.restarts_done >= MAX_SEARCH_RESTARTS
            || !(RESTART_MIN_NODES..=RESTART_MAX_NODES).contains(&nodes_processed)
            || !pruned_tree_weight.is_finite()
            || pruned_tree_weight >= RESTART_MAX_PRUNED_WEIGHT
            || (self.restarts_done > 0
                && nodes_processed
                    < self
                        .last_restart_nodes
                        .saturating_add(self.min_spacing_for_next()))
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
        let conflict_progress = new_conflicts >= self.min_conflicts_for_next() && dual_stuck;

        domain_progress || conflict_progress
    }

    /// Evaluates the bounded stagnant-tree restart trigger when the global dual bound stalls
    /// or early global tree cuts accumulate while almost none of the search tree has been pruned.
    pub(super) fn should_stagnant_restart(&self, obs: StagnantRestartObs) -> bool {
        if self.restarts_done >= MAX_SEARCH_RESTARTS
            || self.stagnant_restarts_done >= MAX_STAGNANT_RESTARTS
            || !(RESTART_MIN_NODES..=RESTART_MAX_NODES).contains(&obs.nodes_processed)
            || !obs.pruned_tree_weight.is_finite()
            || obs.pruned_tree_weight >= STAGNANT_RESTART_MAX_PRUNED_WEIGHT
        {
            return false;
        }
        let nodes_since_restart = obs.nodes_processed.saturating_sub(self.last_restart_nodes);
        let stagnant_since_restart = obs.stagnant_nodes.min(nodes_since_restart);
        let newly_fixed = self
            .baseline_unfixed_ints
            .saturating_sub(obs.cur_unfixed_ints);
        let new_conflicts = obs.cur_conflicts.saturating_sub(self.baseline_conflicts);
        let new_tree_cuts = obs.cur_tree_cuts.saturating_sub(self.baseline_tree_cuts);
        let has_new_info = new_tree_cuts >= STAGNANT_RESTART_MIN_TREE_CUTS
            || newly_fixed >= 1
            || new_conflicts >= STAGNANT_RESTART_MIN_CONFLICTS;
        let backed_min =
            STAGNANT_RESTART_MIN_NODES_BACKED.saturating_mul(1u64 << self.stagnant_restarts_done);
        let backed_trigger = has_new_info && stagnant_since_restart >= backed_min;
        let pure_trigger = self.stagnant_restarts_done == 0
            && stagnant_since_restart >= STAGNANT_RESTART_MIN_NODES_PURE
            && obs.pruned_tree_weight < STAGNANT_RESTART_PURE_MAX_PRUNED_WEIGHT;
        let slow_dual_progress = if !obs.cur_dual.is_finite() || !self.baseline_dual.is_finite() {
            true
        } else {
            let dual_gain = (obs.cur_dual - self.baseline_dual).max(0.0);
            match obs.inc_min_obj {
                Some(inc) if inc.is_finite() && inc > self.baseline_dual + 1e-6 => {
                    let init_gap = inc - self.baseline_dual;
                    dual_gain < init_gap * STAGNANT_RESTART_MAX_GAP_CLOSED_FRAC
                }
                _ => dual_gain <= 5e-3 * (1.0 + self.baseline_dual.abs()),
            }
        };
        let cut_accum_min =
            STAGNANT_RESTART_MIN_NODES_CUTS.saturating_mul(1u64 << self.stagnant_restarts_done);
        let cut_accum_trigger = new_tree_cuts >= STAGNANT_RESTART_ACCUM_CUTS
            && nodes_since_restart >= cut_accum_min
            && slow_dual_progress;
        backed_trigger || pure_trigger || cut_accum_trigger
    }

    pub(super) fn record_restart(
        &mut self,
        nodes_processed: u64,
        unfixed_ints: usize,
        conflicts_learned: usize,
        new_root_dual: f64,
    ) {
        self.restarts_done += 1;
        self.last_restart_nodes = nodes_processed;
        self.baseline_unfixed_ints = unfixed_ints;
        self.baseline_conflicts = conflicts_learned;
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
    let cur_unfixed = count_unfixed_ints(&st.model.int_vars, &st.model.root_lb, &st.model.root_ub);
    let cur_dual = st.current_dual_bound(None);
    let cur_conflicts = st.prop.conflicts.total_learned();
    let cur_tree_cuts = st
        .metrics
        .telemetry
        .lp_epochs
        .tree_cuts_from_pool
        .saturating_add(st.metrics.telemetry.lp_epochs.tree_cuts_fresh);
    let standard = st.br.restart.should_restart(
        st.ctrl.nodes_processed,
        cur_unfixed,
        cur_conflicts,
        cur_dual,
        st.ctrl.pruned_tree_weight,
    );
    let stagnant = !standard
        && st.br.restart.should_stagnant_restart(StagnantRestartObs {
            nodes_processed: st.ctrl.nodes_processed,
            stagnant_nodes: st
                .br
                .dual_stagnation
                .stagnant_nodes(st.ctrl.nodes_processed),
            cur_unfixed_ints: cur_unfixed,
            cur_conflicts,
            cur_tree_cuts,
            cur_dual,
            inc_min_obj: st.inc.min_obj(),
            pruned_tree_weight: st.ctrl.pruned_tree_weight,
        });
    if !standard && !stagnant {
        return RestartExec::NoRestart;
    }
    let exec = execute_search_restart(env, st);
    if exec == RestartExec::Restarted {
        st.br.restart.baseline_tree_cuts = cur_tree_cuts;
        if stagnant {
            st.br.restart.stagnant_restarts_done =
                st.br.restart.stagnant_restarts_done.saturating_add(1);
        }
    }
    exec
}

pub(super) fn can_safely_restart(st: &TreeState<'_, '_>) -> bool {
    !st.ctrl.incomplete
        && !st.ctrl.worker_failed
        && st.ctrl.unresolved_nodes.is_empty()
        && st.ctrl.lost_node_min_dual.is_none()
        && st.total_open_nodes() >= 2
}

/// Executes a sound tree restart preserving incumbents, pseudocosts, conflict clauses,
/// global root bounds, and certified dual bound.
pub(super) fn execute_search_restart(env: &TreeEnv<'_>, st: &mut TreeState<'_, '_>) -> RestartExec {
    if !can_safely_restart(st) {
        return RestartExec::NoRestart;
    }
    st.invalidate_plunge_cache();
    let cur_dual = st.current_dual_bound(None);
    if st.inc.bound_fathoms(cur_dual) {
        let open = st.total_open_nodes() as u64;
        st.record_bound_prune(crate::stats::BoundPruneSite::Queue, open);
        st.ctrl.pruned_tree_weight = 1.0;
        st.clear_all_open_nodes();
        return RestartExec::TreeFinished;
    }

    let prop_mark = ProfileMark::start();
    let prop_ok = st.prop.fbbt.propagate_all_with_conflicts(
        &st.model.reduced,
        &st.cuts.lp_epoch.lp,
        &mut st.model.root_lb,
        &mut st.model.root_ub,
        &mut st.prop.conflicts,
    );
    st.metrics
        .profiler
        .record(ProfileComponent::Propagation, prop_mark);
    if !prop_ok {
        let dbg_better = env.debug_sol.is_some_and(|dbg| {
            st.inc
                .debug_sol_is_strictly_better(dbg.min_obj(env.orig_problem))
        });
        paranoia_assert_node_not_pruned(dbg_better, "search_restart_root_fbbt_infeasible");
        st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
        st.ctrl.pruned_tree_weight = 1.0;
        st.clear_all_open_nodes();
        return RestartExec::TreeFinished;
    }
    st.refresh_obj_prop_baseline();
    if !st.run_restart_root_obj_prop(env) {
        return RestartExec::TreeFinished;
    }

    let valid_dual = st.inc.min_obj().map_or(cur_dual, |bm| cur_dual.min(bm));
    if valid_dual.is_finite() {
        st.br.root_min_dual = st.br.root_min_dual.max(valid_dual);
    }

    if let Some(dbg) = env.debug_sol {
        let dbg_better = st
            .inc
            .debug_sol_is_strictly_better(dbg.min_obj(env.orig_problem));
        if dbg_better {
            dbg.check_reduced_bounds(
                &st.model.map.reduced_to_orig,
                &st.model.root_lb,
                &st.model.root_ub,
                "search_restart_root_bounds",
            );
            if st.br.root_min_dual.is_finite() {
                dbg.check_min_dual(env.orig_problem, st.br.root_min_dual, "search_restart_dual");
            }
        }
    }

    st.clear_all_open_nodes();
    st.ctrl.pruned_tree_weight = 0.0;
    push_domain_fixed_child(
        st,
        (None, 0, BranchOrigin::Standard),
        (st.br.root_min_dual, st.br.root_min_dual),
        st.cuts.root_basis.clone(),
        BoundChain::empty(),
        false,
    );

    let new_unfixed = count_unfixed_ints(&st.model.int_vars, &st.model.root_lb, &st.model.root_ub);
    st.br.restart.record_restart(
        st.ctrl.nodes_processed,
        new_unfixed,
        st.prop.conflicts.total_learned(),
        st.br.root_min_dual,
    );
    st.cuts.tree_cuts.sep.on_restart(st.ctrl.nodes_processed);
    st.cuts.tree_cuts.fresh.on_restart(st.ctrl.nodes_processed);
    RestartExec::Restarted
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BranchScope {
    Root,
    Node,
}

#[derive(Clone, Copy)]
pub(super) struct TreeBranchOpts {
    pub(super) scope: BranchScope,
    pub(super) parent_cutoff_tightened: bool,
    pub(super) allow_strong_branching: bool,
}

/// Shared tree-level strong-branching / pseudocost selector used by both root seeding and serial nodes.
pub(super) fn select_tree_branch_decision(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    depth: u32,
    parent_min_obj: f64,
    primal: &[f64],
    basis: &Basis,
    opts: TreeBranchOpts,
) -> BranchDecision {
    let is_root = opts.scope == BranchScope::Root;
    let use_sb = if !opts.allow_strong_branching {
        false
    } else if is_root {
        env.config.enable_strong_branching
    } else {
        env.config.enable_strong_branching
            && depth <= 12
            && st.br.sb_lp_iters <= (st.metrics.lp_iters / 4) + 6_000
    };
    let obj_cutoff = st.current_obj_cutoff(env);
    let (node_lb, node_ub) = if is_root {
        (&st.model.root_lb[..], &st.model.root_ub[..])
    } else {
        (&st.buf.node_lb[..], &st.buf.node_ub[..])
    };
    select_branching_decision(
        &SoundBranchCtx {
            base: BranchCtx {
                reduced: &st.model.reduced,
                node_lb,
                node_ub,
                primal,
                basis,
                int_vars: &st.model.int_vars,
                conflicts: &st.prop.conflicts,
                parent_min_obj,
                primal_bound: st.inc.primal_bound(),
                min_obj_offset: st.inc.min_obj_offset(),
                enable_strong_branching: use_sb,
                depth,
                nodes_processed: st.ctrl.nodes_processed,
                seed: env.config.seed,
                threads: env.num_workers,
                budget: env.budget,
            },
            lp: &st.cuts.lp_epoch.lp,
            obj_is_integral: env.obj_is_integral,
            obj_prop: &st.prop.obj_prop.model,
            obj_cutoff,
            parent_cutoff_tightened: opts.parent_cutoff_tightened
                || st.prop.obj_prop.root_cutoff_tightened,
        },
        &mut SoundBranchMut {
            lp_solver: &mut st.cuts.lp_solver,
            sb_scratch: &mut st.buf.sb_scratch,
            pseudocosts: &mut st.br.pseudocosts,
            pc_var: &mut st.br.pc_var,
            lp_iters: &mut st.metrics.lp_iters,
            sb_lp_iters: &mut st.br.sb_lp_iters,
            telemetry: &mut st.metrics.telemetry,
            profiler: &mut st.metrics.profiler,
        },
    )
}

fn push_root_branch_pair(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    bvar: usize,
    root_primal: &[f64],
    root_basis: &Arc<Basis>,
    objs: (f64, Option<f64>, Option<f64>),
    branch_origin: BranchOrigin,
) {
    let (root_min_obj, down_cert_dual, up_cert_dual) = objs;
    let active_cuts = Arc::clone(&st.cuts.lp_epoch.active_cuts);
    let meta = BranchParentMeta {
        parent_id: NodeId(0),
        bvar,
        x_val: root_primal[bvar],
        depth: 0,
        dual_bound: st.br.root_min_dual,
        parent_lp_obj: root_min_obj,
        basis: root_basis,
        active_cuts: &active_cuts,
        record_pseudocost: true,
        branch_origin,
    };
    let (mut left, mut right) = make_branch_children(
        &meta,
        &BoundChain::empty(),
        Vec::new(),
        &mut st.ctrl.next_node_id,
    );
    left.dual_bound = left
        .dual_bound
        .max(down_cert_dual.unwrap_or(f64::NEG_INFINITY));
    right.dual_bound = right
        .dual_bound
        .max(up_cert_dual.unwrap_or(f64::NEG_INFINITY));
    left.bound_changes =
        left.bound_changes
            .extend_with(st.prop.symmetry.orbital_fixings_for_zero_branch(
                &st.model.reduced,
                bvar,
                &st.model.root_lb,
                &st.model.root_ub,
                (env.debug_sol, &st.model.map.reduced_to_orig),
            ));
    st.push_open_node(left);
    st.push_open_node(right);
    st.record_open_nodes();
}

/// Seeds initial B&B children from the solved root LP with sound common deductions and certified duals.
fn apply_root_sb_deductions(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    deductions: &[BoundChange],
    dbg_in_root: bool,
) -> bool {
    if st.apply_sb_common_deductions(env, DeductionTarget::Root, deductions, dbg_in_root) {
        return true;
    }
    st.record_pruned_node_weight(0);
    st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
    false
}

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
        &st.model.map.reduced_to_orig,
        st.inc.primal_bound(),
        (&st.model.root_lb, &st.model.root_ub),
    );
    match select_tree_branch_decision(
        env,
        st,
        0,
        root_min_obj,
        root_primal,
        root_basis,
        TreeBranchOpts {
            scope: BranchScope::Root,
            parent_cutoff_tightened: false,
            allow_strong_branching: true,
        },
    ) {
        BranchDecision::Branch {
            var: bvar,
            down_cert_dual,
            up_cert_dual,
            extra_deductions,
            origin,
        } => {
            if !apply_root_sb_deductions(env, st, &extra_deductions, dbg_in_root) {
                return false;
            }
            push_root_branch_pair(
                env,
                st,
                bvar,
                root_primal,
                root_basis,
                (root_min_obj, down_cert_dual, up_cert_dual),
                origin,
            );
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
            if !apply_root_sb_deductions(env, st, &extra_deductions, dbg_in_root) {
                return false;
            }
            let child_dual = st
                .br
                .root_min_dual
                .max(cert_dual.unwrap_or(f64::NEG_INFINITY));
            if st.inc.bound_fathoms(child_dual) {
                paranoia_assert_node_not_pruned(dbg_in_root, "root_sb_domain_fixed_cutoff");
                st.record_pruned_node_weight(0);
                st.record_bound_prune(crate::stats::BoundPruneSite::StrongBranch, 1);
                return false;
            }
            st.record_pruned_node_weight(1);
            push_domain_fixed_child(
                st,
                (Some(NodeId(0)), 1, BranchOrigin::StrongBranch),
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
        BranchDecision::Infeasible { from_cutoff } => {
            paranoia_assert_node_not_pruned(dbg_in_root, "root_sb_both_pruned");
            st.record_pruned_node_weight(0);
            if from_cutoff {
                st.record_bound_prune(crate::stats::BoundPruneSite::StrongBranch, 1);
            } else {
                st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
            }
            false
        }
        BranchDecision::AllIntegral => {
            st.record_unresolved_dual_node(NodeId(0), 0, st.br.root_min_dual);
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
        make_branch_children(meta, parent_chain, extra_delta, &mut st.ctrl.next_node_id);
    left.dual_bound = left
        .dual_bound
        .max(cert_duals.0.unwrap_or(f64::NEG_INFINITY));
    right.dual_bound = right
        .dual_bound
        .max(cert_duals.1.unwrap_or(f64::NEG_INFINITY));
    left.bound_changes =
        left.bound_changes
            .extend_with(st.prop.symmetry.orbital_fixings_for_zero_branch(
                &st.model.reduced,
                meta.bvar,
                &st.buf.node_lb,
                &st.buf.node_ub,
                (env.debug_sol, &st.model.map.reduced_to_orig),
            ));
    let frac_down = (meta.x_val - meta.x_val.floor()).clamp(1e-4, 1.0 - 1e-4);
    let down_better = match cert_duals {
        (Some(dc), Some(uc)) => dc <= uc,
        _ => {
            st.br.pseudocosts.avg_down(meta.bvar) * frac_down
                <= st.br.pseudocosts.avg_up(meta.bvar) * (1.0 - frac_down)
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
    node_meta: (Option<NodeId>, u32, BranchOrigin),
    objs: (f64, f64),
    basis: Option<Arc<Basis>>,
    bound_changes: BoundChain,
    use_plunge: bool,
) {
    let (parent_id, child_depth, branch_origin) = node_meta;
    let child = st.make_domain_fixed_child(
        parent_id,
        child_depth,
        objs,
        basis,
        bound_changes,
        branch_origin,
    );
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
            stagnant_restarts_done: 0,
            last_restart_nodes: 0,
            baseline_unfixed_ints: 50,
            baseline_conflicts: 0,
            baseline_tree_cuts: 0,
            baseline_dual: -100.0,
        };
        let initial_cases = [
            (149, 40, 50, -100.0, 0.1, false),
            (20_001, 40, 50, -100.0, 0.1, false),
            (2_500, 50, 32, -100.0, 0.28, true),
            (200, 47, 20, -100.0, 0.1, false),
            (200, 46, 0, -90.0, 0.1, true),
            (200, 50, 32, -100.0, 0.1, true),
            (200, 50, 32, -95.0, 0.1, false),
            (200, 50, 32, -100.0, 0.28, true),
            (200, 50, 32, -100.0, 0.49, true),
            (200, 50, 32, -100.0, 0.50, false),
            (200, 40, 100, -100.0, 0.75, false),
            (200, 40, 100, -100.0, f64::NAN, false),
        ];
        for (nodes, unfixed, conflicts, dual, avg_depth, expected) in initial_cases {
            assert_eq!(
                rs.should_restart(nodes, unfixed, conflicts, dual, avg_depth),
                expected
            );
        }

        let backoff_steps = [
            (200, 32, 349, 350, 200, 32, 0.28),
            (350, 64, 649, 650, 500, 64, 0.2),
            (650, 128, 1_249, 1_250, 1_000, 128, 0.2),
            (1_250, 256, 2_449, 2_450, 2_000, 256, 0.2),
        ];
        for (rec_n, rec_c, early_n, ok_n, big_c, delta_c, avg_d) in backoff_steps {
            rs.record_restart(rec_n, 50, rec_c, -100.0);
            assert!(!rs.should_restart(early_n, 50, big_c, -100.0, avg_d));
            assert!(!rs.should_restart(ok_n, 50, rec_c + delta_c - 1, -100.0, avg_d));
            assert!(rs.should_restart(ok_n, 50, rec_c + delta_c, -100.0, avg_d));
        }

        rs.record_restart(2_450, 50, 512, -100.0);
        assert!(!rs.should_restart(10_000, 10, 5_000, -100.0, 0.0));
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
            rhs: 9.0,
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
            obj_lattice: None,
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
            obj_lattice: None,
            effective_node_limit: crate::search::NodeLimit::Unlimited,
            num_workers: 1,
        };
        let (mut st, root_primal, root_basis, root_obj) =
            TreeState::from_root(*ready, 1, true, &mut trace);
        let root_min_obj = crate::search::types::to_min_obj(prob.obj_sense, root_obj);
        assert!(seed_root_children(
            &env,
            &mut st,
            &root_primal,
            &root_basis,
            root_min_obj
        ));
        // Valid conflict clause: x0=1 & x1=1 is forbidden since 2*x0 + 2*x1 + 2*x2 <= 3!
        assert!(st.prop.conflicts.add_clause(vec![(0, true), (1, true)]));
        let conflicts_before = st.prop.conflicts.len();

        for _ in 0..3 {
            if matches!(run_serial_node_step(&env, &mut st), LoopControl::Break) {
                break;
            }
            if st.ctrl.nodes_processed >= 3
                && st.ctrl.open_nodes.len() + usize::from(st.exec.plunge().active_node.is_some())
                    >= 2
            {
                break;
            }
        }
        let pc_before = st.br.pseudocosts.avg_down(0);
        let exec = execute_search_restart(&env, &mut st);
        assert_eq!(exec, RestartExec::Restarted);
        assert_eq!(st.br.restart.restarts_done, 1);
        assert_eq!(st.ctrl.open_nodes.len(), 1);
        assert_eq!(st.prop.conflicts.len(), conflicts_before);
        assert_eq!(st.br.pseudocosts.avg_down(0), pc_before);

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
            verbosity: crate::search::SearchVerbosity::Quiet,
            enable_strong_branching: false,
            enable_heuristics: false,
            max_nodes: None,
            role: crate::search::SearchRole::SubMip,
            toggles: SolverToggles::default(),
            lp_method: crate::lp::LpMethod::Auto,
            initial_primal_cutoff: None,
            ..SearchConfig::default()
        };
        let sp = SearchProblem {
            orig: &prob,
            reduced: &prob,
            map: &map,
            initial_conflicts: &[],
            block_proj_cert: None,
        };

        let out_a = run_forced_restart_session(&prob, sp, &cfg, &dbg);
        let out_b = run_forced_restart_session(&prob, sp, &cfg, &dbg);
        assert!(out_a.is_some() && out_b.is_some());
        if let (Some(out_a), Some(out_b)) = (out_a, out_b) {
            assert_eq!(out_a.status, SolveStatus::Optimal);
            assert!((out_a.primal_bound(&prob).unwrap_or(0.0) - true_opt).abs() < 1e-6);
            assert!((out_a.dual_bound.unwrap_or(0.0) - true_opt).abs() < 1e-6);
            assert_eq!(out_a.nodes, out_b.nodes);
            assert_eq!(out_a.lp_iters, out_b.lp_iters);
            assert_eq!(out_a.primal_bound(&prob), out_b.primal_bound(&prob));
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
        assert!((out_full.primal_bound(&prob).unwrap_or(0.0) - true_opt).abs() < 1e-6);
    }

    #[test]
    fn stagnant_restart_trigger_respects_stagnation_cuts_gap_pruned_weight_and_cap() {
        let mut rs = RestartState {
            restarts_done: 0,
            stagnant_restarts_done: 0,
            last_restart_nodes: 0,
            baseline_unfixed_ints: 100,
            baseline_conflicts: 0,
            baseline_tree_cuts: 0,
            baseline_dual: 100.0,
        };
        let obs = |nodes, stag, unfixed, conf, cuts, dual, inc, pw| StagnantRestartObs {
            nodes_processed: nodes,
            stagnant_nodes: stag,
            cur_unfixed_ints: unfixed,
            cur_conflicts: conf,
            cur_tree_cuts: cuts,
            cur_dual: dual,
            inc_min_obj: inc,
            pruned_tree_weight: pw,
        };

        assert!(!rs.should_stagnant_restart(obs(249, 249, 99, 0, 8, 100.0, Some(150.0), 0.01)));
        assert!(!rs.should_stagnant_restart(obs(600, 600, 99, 10, 20, 100.0, Some(150.0), 0.05)));
        assert!(!rs.should_stagnant_restart(obs(
            600,
            600,
            99,
            10,
            20,
            100.0,
            Some(150.0),
            f64::NAN
        )));

        assert!(rs.should_stagnant_restart(obs(250, 250, 100, 0, 8, 100.0, Some(150.0), 0.04)));
        assert!(rs.should_stagnant_restart(obs(250, 250, 99, 0, 0, 100.0, Some(150.0), 0.04)));
        assert!(rs.should_stagnant_restart(obs(250, 250, 100, 8, 0, 100.0, Some(150.0), 0.04)));
        assert!(!rs.should_stagnant_restart(obs(250, 250, 100, 0, 7, 100.0, Some(150.0), 0.01)));

        assert!(!rs.should_stagnant_restart(obs(499, 499, 100, 0, 0, 100.0, Some(150.0), 0.01)));
        assert!(!rs.should_stagnant_restart(obs(500, 500, 100, 0, 0, 100.0, Some(150.0), 0.02)));
        assert!(rs.should_stagnant_restart(obs(500, 500, 100, 0, 0, 100.0, Some(150.0), 0.019)));

        assert!(rs.should_stagnant_restart(obs(300, 10, 100, 0, 16, 104.9, Some(150.0), 0.04)));
        assert!(!rs.should_stagnant_restart(obs(300, 10, 100, 0, 16, 105.0, Some(150.0), 0.04)));
        assert!(!rs.should_stagnant_restart(obs(299, 10, 100, 0, 16, 100.0, Some(150.0), 0.01)));

        rs.record_restart(300, 100, 0, 104.0);
        rs.baseline_tree_cuts = 16;
        rs.stagnant_restarts_done = 1;
        assert!(!rs.should_stagnant_restart(obs(799, 799, 100, 0, 24, 104.0, Some(150.0), 0.01)));
        assert!(!rs.should_stagnant_restart(obs(
            1_500,
            1_500,
            100,
            0,
            16,
            104.0,
            Some(150.0),
            0.0
        )));
        assert!(rs.should_stagnant_restart(obs(800, 800, 100, 0, 24, 104.0, Some(150.0), 0.01)));
        assert!(!rs.should_stagnant_restart(obs(899, 10, 100, 0, 32, 104.0, Some(150.0), 0.01)));
        assert!(rs.should_stagnant_restart(obs(900, 10, 100, 0, 32, 104.0, Some(150.0), 0.01)));

        rs.stagnant_restarts_done = MAX_STAGNANT_RESTARTS;
        assert!(!rs.should_stagnant_restart(obs(
            5_000,
            5_000,
            90,
            50,
            100,
            104.0,
            Some(150.0),
            0.0
        )));
    }
}
