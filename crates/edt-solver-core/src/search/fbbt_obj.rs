//! Phase 2 objective-coupled FBBT + conflict propagation, bounded strong-branching probes,
//! and tree-level global root objective propagation.
//!
//! Keeps Phase 1 (unconditional FBBT + conflicts) strictly separated from Phase 2 (objective
//! cutoff propagation), guaranteeing that cutoff-pruned nodes never enter unconditional conflict
//! learning and that `PropBudget::PROBE` bounds total work across rows and objective sweeps.

use crate::conflict_graph::BinaryConflictGraph;
use crate::cuts::CutScope;
use crate::lp::LpProblem;
use crate::paranoia::DebugSolution;
use crate::problem::{MipProblem, VarType};
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::search::BOUND_TOL;
use crate::search::conflict::{ConflictPool, ConflictStore, WatchState};
use crate::search::conflict_trail::{FbbtConflict, TrailEntry, TrailReason};
use crate::search::fbbt::{FbbtWork, ProbePropOutcome, PropBudget, QueueOpts};
use crate::search::leaf::paranoia_assert_node_not_pruned;
use crate::search::obj_prop::{ObjCutoff, ObjPropModel, ObjSweepOpts, ObjSweepResult};
use crate::search::obj_prop_clique::{
    TREE_ROOT_CLIQUE_MAX_PROBES, TREE_ROOT_CLIQUE_WORK_BUDGET, run_root_obj_and_clique_rounds,
};
use crate::search::types::BoundChange;
use crate::search::{TreeEnv, TreeState};
use crate::toggles::Component;
use std::sync::Arc;

const MAX_OBJ_PROP_ROUNDS: usize = 8;

/// Objective-propagation state owned by [`TreeState`].
pub(super) struct TreeObjPropState {
    pub(super) model: Arc<ObjPropModel>,
    pub(super) conflict_graph: Option<Arc<BinaryConflictGraph>>,
    pub(super) last_global_inc: Option<f64>,
    pub(super) root_cutoff_tightened: bool,
    pub(super) root_proven_optimal: bool,
}

impl TreeObjPropState {
    pub(super) fn new(
        model: Arc<ObjPropModel>,
        conflict_graph: Option<Arc<BinaryConflictGraph>>,
        root_cutoff_tightened: bool,
    ) -> Self {
        Self {
            model,
            conflict_graph,
            last_global_inc: None,
            root_cutoff_tightened,
            root_proven_optimal: false,
        }
    }
}

/// Final status of Phase 2 objective-coupled propagation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ObjPropStatus {
    Feasible { cutoff_tightened: bool },
    CutoffPruned,
}

/// Telemetry and status returned by one objective-coupled propagation phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ObjPropOutcome {
    pub(super) status: ObjPropStatus,
    pub(super) calls: u64,
    pub(super) tightenings: u64,
}

/// Configuration for [`FbbtWork::propagate_objective_phase`].
#[derive(Debug, Clone, Copy)]
pub(super) struct ObjPhaseOpts {
    pub(super) use_root_baseline: bool,
    pub(super) can_use_root_span_break: bool,
    pub(super) record_trail: bool,
    pub(super) budget: PropBudget,
}

impl ObjPhaseOpts {
    #[inline]
    pub(super) fn full_root(num_rows: usize) -> Self {
        Self {
            use_root_baseline: false,
            can_use_root_span_break: true,
            record_trail: false,
            budget: PropBudget::full(num_rows),
        }
    }

    #[inline]
    pub(super) fn full_node(num_rows: usize, use_root_baseline: bool, record_trail: bool) -> Self {
        Self {
            use_root_baseline,
            can_use_root_span_break: true,
            record_trail,
            budget: PropBudget::full(num_rows),
        }
    }
}

/// Result of a strong-branching probe (Phase 1 unconditional FBBT + bounded Phase 2 obj prop).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ProbePropResult {
    Infeasible,
    CutoffPruned {
        calls: u64,
        tightenings: u64,
    },
    Feasible {
        tightened: bool,
        cutoff_tightened: bool,
        calls: u64,
        tightenings: u64,
    },
}

impl ProbePropResult {
    #[inline]
    pub(super) const fn is_feasible(self) -> bool {
        matches!(self, Self::Feasible { .. })
    }

    #[inline]
    pub(super) const fn tightened(self) -> bool {
        matches!(
            self,
            Self::Feasible {
                tightened: true,
                ..
            }
        )
    }

    #[inline]
    pub(super) const fn cutoff_tightened(self) -> bool {
        matches!(
            self,
            Self::Feasible {
                cutoff_tightened: true,
                ..
            }
        )
    }

    #[inline]
    pub(super) const fn is_cutoff_pruned(self) -> bool {
        matches!(self, Self::CutoffPruned { .. })
    }

    #[inline]
    pub(super) const fn obj_stats(self) -> (u64, u64, u64) {
        match self {
            Self::Infeasible => (0, 0, 0),
            Self::CutoffPruned { calls, tightenings } => (calls, tightenings, 1),
            Self::Feasible {
                calls, tightenings, ..
            } => (calls, tightenings, 0),
        }
    }
}

impl FbbtWork {
    /// Resets per-node objective touch tracking before Phase 1 propagation.
    pub(super) fn reset_obj_touch(&mut self, num_obj_terms: usize) {
        self.touched_obj_terms.clear();
        self.obj_dirty = false;
        if self.touched_obj_stamp.len() == num_obj_terms {
            self.touched_stamp = self.touched_stamp.wrapping_add(1);
            if self.touched_stamp == 0 {
                self.touched_obj_stamp.fill(0);
                self.touched_stamp = 1;
            }
        } else {
            self.touched_obj_stamp.resize(num_obj_terms, 0);
            self.touched_obj_stamp.fill(0);
            self.touched_stamp = 1;
        }
    }

    /// Records that `col` had its bound tightened in direction `is_lower`.
    #[inline]
    pub(super) fn record_obj_col_touch(
        &mut self,
        obj_prop: Option<&ObjPropModel>,
        col: usize,
        is_lower: bool,
    ) {
        let Some(op) = obj_prop else {
            return;
        };
        let Some(t_idx) = op.term_index(col) else {
            return;
        };
        if self.touched_obj_stamp.len() <= t_idx {
            self.touched_obj_stamp.resize(op.num_terms(), 0);
            if self.touched_stamp == 0 {
                self.touched_stamp = 1;
            }
        }
        if self.touched_obj_stamp[t_idx] != self.touched_stamp {
            self.touched_obj_stamp[t_idx] = self.touched_stamp;
            self.touched_obj_terms.push(t_idx);
        }
        if op.bound_change_tightens_min(t_idx, is_lower) {
            self.obj_dirty = true;
        }
    }

    /// Records all columns in `changes` as touched relative to the root objective baseline.
    pub(super) fn record_obj_changes(&mut self, obj_prop: &ObjPropModel, changes: &[BoundChange]) {
        for bc in changes {
            self.record_obj_col_touch(Some(obj_prop), bc.col as usize, bc.is_lower);
        }
    }

    /// Runs Phase 1 readonly FBBT + conflict propagation while tracking touched objective terms.
    pub(super) fn propagate_from_changes_readonly_tracked(
        &mut self,
        model: (&MipProblem, &LpProblem),
        bounds: (&mut [f64], &mut [f64]),
        changes: &[BoundChange],
        pool: (&ConflictStore, &mut WatchState),
        obj_prop: Option<&ObjPropModel>,
    ) -> bool {
        let mut budget = PropBudget::full(model.1.num_rows);
        self.propagate_dirty(
            model,
            bounds,
            changes,
            pool,
            &mut budget,
            QueueOpts::with_obj(false, obj_prop),
        )
        .is_feasible()
    }

    /// Runs Phase 1 trailed FBBT + conflict propagation while tracking touched objective terms.
    pub(super) fn propagate_trailed_tracked(
        &mut self,
        model: (&MipProblem, &LpProblem),
        bounds: (&mut [f64], &mut [f64]),
        changes: &[BoundChange],
        conflicts: &mut ConflictPool,
        obj_prop: Option<&ObjPropModel>,
    ) -> bool {
        if changes.is_empty() {
            return true;
        }
        let (reduced, lp) = model;
        let (lb, ub) = bounds;
        let (store, watches) = conflicts.split_mut();
        self.seed_queues_from_changes(reduced, lp, lb, ub, changes, store.has_gen_clauses());
        let mut budget = PropBudget::full(lp.num_rows);
        let ok = self
            .run_queue(
                (reduced, lp),
                (lb, ub),
                (store, watches),
                &mut budget,
                QueueOpts::with_obj(true, obj_prop),
            )
            .is_feasible();
        self.finish_queue();
        ok
    }

    pub(super) fn enqueue_obj_tightenings(
        &mut self,
        model: (&MipProblem, &LpProblem),
        obj_prop: &ObjPropModel,
        bounds: (&[f64], &[f64]),
        flags: (bool, bool),
    ) {
        let (reduced, lp) = model;
        let (lb, ub) = bounds;
        let (has_gen, record_trail) = flags;
        for idx in 0..self.obj_tight_buf.len() {
            let (col, is_lower, new_b, prev_b) = self.obj_tight_buf[idx];
            if record_trail {
                self.trail.push(TrailEntry {
                    col: col as u32,
                    is_lower,
                    bound: new_b,
                    prev_bound: prev_b,
                    decision_level: 0,
                    from_cutoff: true,
                    reason: TrailReason::ObjectiveCutoff,
                });
            }
            self.record_obj_col_touch(Some(obj_prop), col, is_lower);
            if reduced.vars[col].var_type == VarType::Binary
                && (ub[col] - lb[col]).abs() <= BOUND_TOL
            {
                self.fixed_bin_queue.push_back(col);
            }
            if has_gen {
                self.bound_change_queue.push_back((col, is_lower));
            }
            self.enqueue_col_rows(lp, col, None);
        }
    }

    /// Runs Phase 2 objective-coupled fixed-point propagation (`ObjProp -> FBBT/conflicts -> ObjProp`).
    pub(super) fn propagate_objective_phase(
        &mut self,
        model: (&MipProblem, &LpProblem),
        obj_prop: &ObjPropModel,
        cutoff: ObjCutoff,
        bounds: (&mut [f64], &mut [f64]),
        pool: (&ConflictStore, &mut WatchState),
        opts: ObjPhaseOpts,
    ) -> ObjPropOutcome {
        if obj_prop.is_empty() {
            return ObjPropOutcome {
                status: ObjPropStatus::Feasible {
                    cutoff_tightened: false,
                },
                calls: 0,
                tightenings: 0,
            };
        }
        let (reduced, lp) = model;
        let (lb, ub) = bounds;
        let (store, watches) = pool;
        let has_gen = store.has_gen_clauses();
        let mut budget = opts.budget;
        let (mut calls, mut total_tightenings, mut cutoff_tightened) = (0u64, 0u64, false);

        for round in 0..MAX_OBJ_PROP_ROUNDS {
            if (round > 0 && !self.obj_dirty) || budget.max_terms == 0 {
                break;
            }
            self.obj_dirty = false;
            calls += 1;
            self.obj_tight_buf.clear();
            let sweep_opts = ObjSweepOpts {
                touched_from_root: opts
                    .use_root_baseline
                    .then_some(self.touched_obj_terms.as_slice()),
                can_use_root_span_break: opts.can_use_root_span_break,
                max_terms: budget.max_terms,
            };
            let tight_buf = &mut self.obj_tight_buf;
            let sweep_out = obj_prop.sweep(
                reduced,
                cutoff,
                (lb, ub),
                sweep_opts,
                |col, is_l, nb, pb| {
                    tight_buf.push((col, is_l, nb, pb));
                },
            );
            budget.max_terms = budget.max_terms.saturating_sub(sweep_out.terms_used);

            match sweep_out.result {
                ObjSweepResult::CutoffPruned => {
                    if opts.record_trail {
                        self.trail.conflict = Some(FbbtConflict::ObjectiveCutoff);
                    }
                    self.finish_queue();
                    return ObjPropOutcome {
                        status: ObjPropStatus::CutoffPruned,
                        calls,
                        tightenings: total_tightenings,
                    };
                }
                ObjSweepResult::NoTightening => break,
                ObjSweepResult::Tightened(n_t) => {
                    cutoff_tightened = true;
                    total_tightenings += n_t;
                }
            }

            self.enqueue_obj_tightenings(
                (reduced, lp),
                obj_prop,
                (lb, ub),
                (has_gen, opts.record_trail),
            );
            let q_out = self.run_queue(
                (reduced, lp),
                (lb, ub),
                (store, watches),
                &mut budget,
                QueueOpts::with_obj(opts.record_trail, Some(obj_prop)),
            );
            self.finish_queue();
            if !q_out.is_feasible() {
                if opts.record_trail {
                    self.trail.conflict = Some(FbbtConflict::ObjectiveCutoff);
                }
                return ObjPropOutcome {
                    status: ObjPropStatus::CutoffPruned,
                    calls,
                    tightenings: total_tightenings,
                };
            }
        }

        ObjPropOutcome {
            status: ObjPropStatus::Feasible { cutoff_tightened },
            calls,
            tightenings: total_tightenings,
        }
    }

    /// Runs root-level Phase 2 objective propagation without a conflict pool (used in `root_rc`).
    pub(super) fn propagate_objective_root_no_conflicts(
        &mut self,
        model: (&MipProblem, &LpProblem),
        obj_prop: &ObjPropModel,
        cutoff: ObjCutoff,
        bounds: (&mut [f64], &mut [f64]),
    ) -> ObjPropOutcome {
        let mut empty = ConflictPool::new(0);
        let (store, watches) = empty.split_mut();
        self.propagate_objective_phase(
            model,
            obj_prop,
            cutoff,
            bounds,
            (store, watches),
            ObjPhaseOpts::full_root(model.1.num_rows),
        )
    }

    /// Runs a bounded strong-branching probe: Phase 1 unconditional FBBT + Phase 2 objective
    /// propagation sharing a single `PropBudget::PROBE` term budget.
    pub(super) fn propagate_probe_with_obj(
        &mut self,
        model: (&MipProblem, &LpProblem),
        bounds: (&mut [f64], &mut [f64]),
        ref_bounds: (&[f64], &[f64]),
        changes: &[BoundChange],
        conflicts: &ConflictPool,
        obj: (&ObjPropModel, Option<ObjCutoff>),
    ) -> ProbePropResult {
        let (lb, ub) = bounds;
        let store = conflicts.store();
        self.ext_watches
            .sync_from(store, ref_bounds.0, ref_bounds.1);
        let mut watches = std::mem::replace(&mut self.ext_watches, WatchState::new(0));
        let mut budget = PropBudget::PROBE;
        let phase1 = self.propagate_dirty(
            model,
            (lb, ub),
            changes,
            (store, &mut watches),
            &mut budget,
            QueueOpts::plain(false),
        );
        let tightened_p1 = match phase1 {
            ProbePropOutcome::Infeasible => {
                self.ext_watches = watches;
                return ProbePropResult::Infeasible;
            }
            ProbePropOutcome::Feasible { tightened } => tightened,
        };
        let (obj_prop, obj_cutoff) = obj;
        let Some(cutoff) = obj_cutoff.filter(|_| !obj_prop.is_empty() && budget.max_terms > 0)
        else {
            self.ext_watches = watches;
            return ProbePropResult::Feasible {
                tightened: tightened_p1,
                cutoff_tightened: false,
                calls: 0,
                tightenings: 0,
            };
        };
        let p2 = self.propagate_objective_phase(
            model,
            obj_prop,
            cutoff,
            (lb, ub),
            (store, &mut watches),
            ObjPhaseOpts {
                use_root_baseline: false,
                can_use_root_span_break: true,
                record_trail: false,
                budget,
            },
        );
        self.ext_watches = watches;
        match p2.status {
            ObjPropStatus::CutoffPruned => ProbePropResult::CutoffPruned {
                calls: p2.calls,
                tightenings: p2.tightenings,
            },
            ObjPropStatus::Feasible { cutoff_tightened } => ProbePropResult::Feasible {
                tightened: tightened_p1 || cutoff_tightened,
                cutoff_tightened,
                calls: p2.calls,
                tightenings: p2.tightenings,
            },
        }
    }
}

impl TreeState<'_, '_> {
    pub(super) fn refresh_obj_prop_baseline(&mut self) {
        Arc::make_mut(&mut self.obj_prop.model).refresh_root_baseline(&self.root_lb, &self.root_ub);
    }

    pub(super) fn mark_root_cutoff_tightened(&mut self) {
        self.obj_prop.root_cutoff_tightened = true;
        if let Some(inc_min) = self.inc.min_obj {
            let next = CutScope::CutoffDependent {
                cutoff_min_obj: inc_min,
            };
            if let Some(merged) = self.lp_bounds_scope.intersect(next) {
                self.lp_bounds_scope = merged;
            }
        }
    }

    pub(super) fn conflict_debug_sol<'c>(&self, env: &TreeEnv<'c>) -> Option<&'c DebugSolution> {
        let dbg = env.debug_sol?;
        if !self.obj_prop.root_cutoff_tightened {
            return Some(dbg);
        }
        self.inc
            .min_obj
            .is_none_or(|bm| dbg.min_obj(env.orig_problem) < bm - 1e-5)
            .then_some(dbg)
    }

    pub(super) fn current_obj_cutoff(&self, env: &TreeEnv<'_>) -> Option<ObjCutoff> {
        if !env.config.toggles.is_enabled(Component::ObjProp) || self.obj_prop.model.is_empty() {
            return None;
        }
        let inc_min = self.inc.min_obj?;
        ObjCutoff::from_incumbent(inc_min, env.obj_lattice, env.obj_is_integral)
    }

    pub(super) fn maybe_propagate_root_objective(&mut self, env: &TreeEnv<'_>) -> bool {
        let Some(cutoff) = self.current_obj_cutoff(env) else {
            return true;
        };
        let inc_min = cutoff.inc_min_obj;
        if self
            .obj_prop
            .last_global_inc
            .is_some_and(|prev| inc_min >= prev - 1e-9)
        {
            return true;
        }
        self.obj_prop.last_global_inc = Some(inc_min);
        self.run_root_obj_prop_inner(env, cutoff, "global_root_obj_prop")
    }

    pub(super) fn run_restart_root_obj_prop(&mut self, env: &TreeEnv<'_>) -> bool {
        let Some(cutoff) = self.current_obj_cutoff(env) else {
            return true;
        };
        self.obj_prop.last_global_inc = Some(cutoff.inc_min_obj);
        self.run_root_obj_prop_inner(env, cutoff, "search_restart_obj_prop")
    }

    fn run_root_obj_prop_inner(
        &mut self,
        env: &TreeEnv<'_>,
        cutoff: ObjCutoff,
        label: &str,
    ) -> bool {
        let inc_min = cutoff.inc_min_obj;
        let mark = ProfileMark::start();
        let old_lb = self.root_lb.clone();
        let old_ub = self.root_ub.clone();
        let out = run_root_obj_and_clique_rounds(
            (&self.reduced, &self.lp_epoch.lp),
            &self.obj_prop.model,
            self.obj_prop.conflict_graph.as_deref(),
            cutoff,
            (&mut self.root_lb, &mut self.root_ub),
            (&mut self.fbbt, Some(&mut self.conflicts)),
            (TREE_ROOT_CLIQUE_MAX_PROBES, TREE_ROOT_CLIQUE_WORK_BUDGET),
        );
        self.metrics
            .profiler
            .record(ProfileComponent::Propagation, mark);
        self.metrics.telemetry.search.obj_prop_calls += out.calls;
        self.metrics.telemetry.search.obj_prop_tightenings += out.tightenings;

        let dbg_better = env
            .debug_sol
            .filter(|dbg| dbg.min_obj(env.orig_problem) < inc_min - 1e-5);
        match out.status {
            ObjPropStatus::CutoffPruned => {
                paranoia_assert_node_not_pruned(dbg_better.is_some(), label);
                self.metrics.telemetry.search.obj_prop_pruned += 1;
                let rem = self.total_open_nodes() as u64 + self.unresolved_nodes.len() as u64;
                self.metrics.telemetry.search.nodes_pruned_bound += rem.max(1);
                self.metrics.telemetry.search.unresolved_nodes_fathomed +=
                    self.unresolved_nodes.len() as u64;
                self.clear_all_open_nodes();
                self.unresolved_nodes.clear();
                self.obj_prop.root_proven_optimal = true;
                false
            }
            ObjPropStatus::Feasible { cutoff_tightened } => {
                if cutoff_tightened {
                    if let Some(dbg) = dbg_better {
                        dbg.check_reduced_bounds(
                            &self.map.reduced_to_orig,
                            &self.root_lb,
                            &self.root_ub,
                            label,
                        );
                    }
                    self.mark_root_cutoff_tightened();
                    self.refresh_obj_prop_baseline();
                    for j in 0..self.root_lb.len() {
                        if (self.root_lb[j] - old_lb[j]).abs() > BOUND_TOL
                            || (self.root_ub[j] - old_ub[j]).abs() > BOUND_TOL
                        {
                            self.conflicts
                                .notify_root_fix(j, &self.root_lb, &self.root_ub);
                            let was_fixed = old_ub[j] - old_lb[j] <= BOUND_TOL;
                            let now_fixed = self.root_ub[j] - self.root_lb[j] <= BOUND_TOL;
                            if !was_fixed
                                && now_fixed
                                && matches!(
                                    self.reduced.vars[j].var_type,
                                    VarType::Binary | VarType::Integer
                                )
                            {
                                self.global_unit_fixings += 1;
                            }
                        }
                    }
                }
                true
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::Budget;
    use crate::index::{ColIdx, NodeId};
    use crate::lp::LpMethod;
    use crate::presolve::{PresolveMap, PresolveStatus, presolve_mip_with_options};
    use crate::problem::{ConstraintRow, ObjSense, RowSense, Variable};
    use crate::search::bound_chain::BoundChain;
    use crate::search::node::run_serial_node_step;
    use crate::search::restart::{RestartExec, execute_search_restart, seed_root_children};
    use crate::search::root::{RootEnv, RootOutcome, solve_root_with_restarts};
    use crate::search::types::{
        BranchDir, SearchConfig, SearchNode, SearchProblem, detect_exact_obj_lattice,
        is_objective_integral,
    };
    use crate::search::{LoopControl, run_branch_and_bound};
    use crate::stats::SolveStatus;
    use crate::toggles::SolverToggles;
    use crate::trace_log::TraceLog;

    fn mk_var(name: &str, var_type: VarType, lb: f64, ub: f64, obj: f64) -> Variable {
        Variable {
            name: name.to_string(),
            var_type,
            lb,
            ub,
            obj,
        }
    }

    fn mk_cfg(threads: usize, toggles: SolverToggles) -> SearchConfig {
        SearchConfig {
            time_limit_s: 10.0,
            seed: 42,
            threads,
            verbose: false,
            enable_strong_branching: true,
            enable_heuristics: false,
            max_nodes: None,
            allow_submip: false,
            toggles,
            lp_method: LpMethod::DualSimplex,
            shadow_cut_pool: false,
        }
    }

    fn identity_map(n: usize) -> PresolveMap {
        PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: vec![None; n],
            postsolve_ops: Vec::new(),
        }
    }

    type ReadyTree<'a, 'b> = (
        TreeEnv<'a>,
        TreeState<'a, 'b>,
        Vec<f64>,
        Arc<crate::lp::Basis>,
        f64,
    );

    fn setup_ready_tree<'a, 'b>(
        prob: &'a MipProblem,
        map: &'a PresolveMap,
        cfg: &'a SearchConfig,
        debug_sol: Option<&'a DebugSolution>,
        trace: &'b mut TraceLog<'b>,
    ) -> Option<ReadyTree<'a, 'b>> {
        let sp = SearchProblem {
            orig: prob,
            reduced: prob,
            map,
            initial_conflicts: &[],
        };
        let obj_is_integral = is_objective_integral(prob);
        let obj_lattice = detect_exact_obj_lattice(prob);
        let root_env = RootEnv {
            orig_problem: prob,
            config: cfg,
            debug_sol,
            budget: Budget::unbounded(),
            obj_is_integral,
            obj_lattice,
        };
        let root_out = solve_root_with_restarts(&root_env, sp, trace, None);
        assert!(matches!(root_out, RootOutcome::Ready(_)));
        let RootOutcome::Ready(ready) = root_out else {
            return None;
        };
        let env = TreeEnv {
            orig_problem: prob,
            config: cfg,
            debug_sol,
            budget: Budget::unbounded(),
            obj_is_integral,
            obj_lattice,
            effective_node_limit: None,
            num_workers: 1,
        };
        let (st, rp, rb, ro) = TreeState::from_root(*ready, 1, true, trace, None);
        Some((env, st, rp, rb, ro))
    }

    #[test]
    fn objective_constraint_objective_cascade_prunes_node_in_zero_lp_solves() {
        let prob = MipProblem::new(
            "obj_cascade".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                mk_var("x0", VarType::Integer, 0.0, 3.0, 5.0),
                mk_var("x1", VarType::Integer, 0.0, 3.0, 5.0),
                mk_var("x2", VarType::Integer, 0.0, 3.0, 1.0),
            ],
            vec![ConstraintRow {
                name: "r0".into(),
                sense: RowSense::Ge,
                lhs: 3.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            }],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let obj_prop = ObjPropModel::build(&lp, &lp.col_lb, &lp.col_ub);
        let cutoff = ObjCutoff::from_incumbent(14.0, None, true).unwrap_or(ObjCutoff {
            inc_min_obj: 14.0,
            cutoff_rhs: 13.0001,
        });
        let mut fbbt = FbbtWork::new(lp.num_rows);
        let (mut lb, mut ub) = (lp.col_lb.clone(), lp.col_ub.clone());
        let out = fbbt.propagate_objective_root_no_conflicts(
            (&prob, &lp),
            &obj_prop,
            cutoff,
            (&mut lb, &mut ub),
        );
        assert_eq!(out.status, ObjPropStatus::CutoffPruned);
        assert!(out.calls >= 2);
        assert!(out.tightenings >= 2);

        let mut prob_frac = prob;
        prob_frac
            .vars
            .push(mk_var("x3", VarType::Binary, 0.0, 1.0, 0.0));
        prob_frac.rows.push(ConstraintRow {
            name: "r_frac".into(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 1.5,
            cols: vec![ColIdx(0), ColIdx(3)],
            vals: vec![1.0, 2.0],
        });
        let map = identity_map(4);
        let cfg = mk_cfg(1, SolverToggles::default());
        let mut trace = TraceLog::default();
        let Some((env, mut st, _, _, _)) =
            setup_ready_tree(&prob_frac, &map, &cfg, None, &mut trace)
        else {
            return;
        };
        st.inc.min_obj = Some(14.0);
        st.inc.orig_obj = Some(14.0);
        let lp_iters_before = st.metrics.lp_iters;
        st.push_open_node(SearchNode {
            id: NodeId(10),
            parent_id: None,
            depth: 1,
            dual_bound: 0.0,
            bound_changes: BoundChain::empty(),
            basis: None,
            branched_var: None,
            branch_dir: BranchDir::Down,
            parent_lp_obj: 0.0,
            parent_frac: 0.5,
        });
        assert!(matches!(
            run_serial_node_step(&env, &mut st),
            LoopControl::Continue
        ));
        assert_eq!(st.metrics.lp_iters, lp_iters_before);
        assert!(st.metrics.telemetry.search.obj_prop_pruned >= 1);
        assert!(st.metrics.telemetry.search.nodes_pruned_bound >= 1);
        assert_eq!(st.conflicts.len(), 0);
        assert_eq!(st.conflicts.gen_len(), 0);
    }

    fn make_multi_optima_mip() -> MipProblem {
        MipProblem::new(
            "multi_optima".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                mk_var("x0", VarType::Binary, 0.0, 1.0, 1.0),
                mk_var("x1", VarType::Binary, 0.0, 1.0, 1.0),
                mk_var("x2", VarType::Binary, 0.0, 1.0, 1.0),
                mk_var("x3", VarType::Binary, 0.0, 1.0, 1.0),
            ],
            vec![
                ConstraintRow {
                    name: "r0".into(),
                    sense: RowSense::Ge,
                    lhs: 3.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                    vals: vec![2.0, 2.0, 2.0],
                },
                ConstraintRow {
                    name: "r1".into(),
                    sense: RowSense::Ge,
                    lhs: 2.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(3)],
                    vals: vec![1.0, 1.0, 1.0, 1.0],
                },
            ],
        )
    }

    #[test]
    fn paranoia_passes_for_strictly_better_and_tied_optima_debug_solutions() {
        let prob = make_multi_optima_mip();
        let map = identity_map(4);
        let mut toggles = SolverToggles::default();
        toggles.disable(Component::Symmetry);
        let cfg = mk_cfg(1, toggles);
        let sp = SearchProblem {
            orig: &prob,
            reduced: &prob,
            map: &map,
            initial_conflicts: &[],
        };

        // (a) Strictly better debug_sol passes paranoia and finds optimal.
        let dbg_opt = DebugSolution::new(vec![1.0, 1.0, 0.0, 0.0], 1e-6);
        let out_a = run_branch_and_bound(
            &sp,
            &cfg,
            Some(&dbg_opt),
            Budget::unbounded(),
            Vec::new(),
            None,
        );
        assert_eq!(out_a.status, SolveStatus::Optimal);
        assert!((out_a.primal_bound.unwrap_or(0.0) - 2.0).abs() < 1e-6);

        // (b) Tied debug_sol (obj = 2 at [0,1,1,0]) passes paranoia even when pruned by obj cutoff.
        let dbg_tied = DebugSolution::new(vec![0.0, 1.0, 1.0, 0.0], 1e-6);
        let mut trace = TraceLog::default();
        let Some((env, mut st, _, _, _)) =
            setup_ready_tree(&prob, &map, &cfg, Some(&dbg_tied), &mut trace)
        else {
            return;
        };
        assert!(st.try_accept_incumbent(
            &prob,
            vec![1.0, 1.0, 0.0, 0.0],
            NodeId(0),
            "test_seed_opt",
            Budget::unbounded(),
        ));
        st.push_open_node(SearchNode {
            id: NodeId(1),
            parent_id: None,
            depth: 2,
            dual_bound: 1.5,
            bound_changes: BoundChain::from_vec(vec![
                BoundChange {
                    col: 1,
                    is_lower: true,
                    bound: 1.0,
                    from_rc_fix: false,
                },
                BoundChange {
                    col: 2,
                    is_lower: true,
                    bound: 1.0,
                    from_rc_fix: false,
                },
            ]),
            basis: None,
            branched_var: None,
            branch_dir: BranchDir::Up,
            parent_lp_obj: 1.5,
            parent_frac: 0.5,
        });
        assert!(matches!(
            run_serial_node_step(&env, &mut st),
            LoopControl::Continue
        ));
        assert!(st.metrics.telemetry.search.obj_prop_pruned >= 1);
        assert_eq!(st.conflicts.len(), 0);
        assert_eq!(st.conflicts.gen_len(), 0);
        let _ = st.maybe_propagate_root_objective(&env);
    }

    fn make_fbbt_blind_lp_infeas_mip() -> MipProblem {
        // When x0 = 0, y1+y2<=1, y2+y3<=1, y1+y3<=1, y1+y2+y3>=1.6 is FBBT-blind
        // (zero row tightenings on [0,1]^3) yet LP-infeasible (2*(y1+y2+y3)<=3).
        let le_pair = |name: &str, a: u32, b: u32| ConstraintRow {
            name: name.into(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 1.0,
            cols: vec![ColIdx(a), ColIdx(b), ColIdx(0)],
            vals: vec![1.0, 1.0, -10.0],
        };
        MipProblem::new(
            "cutoff_lp_infeas".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                mk_var("x0", VarType::Binary, 0.0, 1.0, 10.0),
                mk_var("y1", VarType::Continuous, 0.0, 1.0, 0.0),
                mk_var("y2", VarType::Continuous, 0.0, 1.0, 0.0),
                mk_var("y3", VarType::Continuous, 0.0, 1.0, 0.0),
                mk_var("b", VarType::Binary, 0.0, 1.0, 1.0),
            ],
            vec![
                le_pair("c12", 1, 2),
                le_pair("c23", 2, 3),
                le_pair("c13", 1, 3),
                ConstraintRow {
                    name: "csum".into(),
                    sense: RowSense::Ge,
                    lhs: 1.6,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(1), ColIdx(2), ColIdx(3), ColIdx(0)],
                    vals: vec![1.0, 1.0, 1.0, 10.0],
                },
            ],
        )
    }

    #[test]
    fn cutoff_tainted_lp_infeasibility_learns_zero_conflict_clauses() {
        let prob = make_fbbt_blind_lp_infeas_mip();
        let map = identity_map(5);
        let mut toggles = SolverToggles::default();
        toggles.disable(Component::Symmetry);
        toggles.disable(Component::Gmi);
        toggles.disable(Component::Cmir);
        toggles.disable(Component::ZeroHalf);
        let mut cfg = mk_cfg(1, toggles);
        cfg.enable_heuristics = false;
        let mut trace = TraceLog::default();
        let dbg_worse = DebugSolution::new(vec![1.0, 1.0, 1.0, 1.0, 1.0], 1e-6);
        let Some((env, mut st, _, _, _)) =
            setup_ready_tree(&prob, &map, &cfg, Some(&dbg_worse), &mut trace)
        else {
            return;
        };
        st.inc.min_obj = Some(10.0);
        st.inc.orig_obj = Some(10.0);
        st.push_open_node(SearchNode {
            id: NodeId(2),
            parent_id: None,
            depth: 1,
            dual_bound: 0.0,
            bound_changes: BoundChain::from_vec(vec![BoundChange {
                col: 4,
                is_lower: false,
                bound: 0.0,
                from_rc_fix: false,
            }]),
            basis: None,
            branched_var: None,
            branch_dir: BranchDir::Down,
            parent_lp_obj: 0.0,
            parent_frac: 0.5,
        });
        assert!(matches!(
            run_serial_node_step(&env, &mut st),
            LoopControl::Continue
        ));
        assert!(st.metrics.telemetry.search.obj_prop_tightenings >= 1);
        assert_eq!(st.metrics.telemetry.search.obj_prop_pruned, 0);
        assert_eq!(st.metrics.telemetry.search.nodes_pruned_infeasible, 0);
        assert!(st.metrics.telemetry.search.nodes_pruned_bound >= 1);
        assert_eq!(st.conflicts.len(), 0);
        assert_eq!(st.conflicts.gen_len(), 0);
    }

    #[test]
    fn parallel_determinism_and_disable_toggle_for_obj_prop() {
        let weights = [7.0, 6.0, 5.0, 5.0, 4.0, 4.0, 3.0, 3.0, 2.0, 2.0, 6.0, 5.0];
        let profits = [
            -11.0, -9.0, -8.0, -7.0, -6.0, -5.0, -4.0, -4.0, -3.0, -2.0, -10.0, -8.0,
        ];
        let vars: Vec<Variable> = profits
            .iter()
            .enumerate()
            .map(|(i, &p)| mk_var(&format!("x{i}"), VarType::Binary, 0.0, 1.0, p))
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "cap".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 19.0,
                cols: (0..vars.len()).map(|i| ColIdx(i as u32)).collect(),
                vals: weights.to_vec(),
            },
            ConstraintRow {
                name: "g1".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(10)],
                vals: vec![1.0, 1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "g2".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: vec![ColIdx(3), ColIdx(4), ColIdx(5), ColIdx(11)],
                vals: vec![1.0, 1.0, 1.0, 1.0],
            },
        ];
        let prob = MipProblem::new(
            "par_obj_prop".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let pre =
            presolve_mip_with_options(&prob, None, Budget::unbounded(), &SolverToggles::default());
        assert_eq!(pre.status, PresolveStatus::Reduced);
        let sp = SearchProblem {
            orig: &prob,
            reduced: &pre.reduced,
            map: &pre.map,
            initial_conflicts: &pre.binary_conflicts,
        };
        let run = |threads: usize, disable_csv: &str| {
            let toggles = SolverToggles::from_disable_csv(disable_csv)
                .unwrap_or_else(|_| SolverToggles::default());
            let cfg = mk_cfg(threads, toggles);
            run_branch_and_bound(&sp, &cfg, None, Budget::wall_clock(10.0), Vec::new(), None)
        };

        let (out_1t, out_2a, out_2b, out_off) =
            (run(1, ""), run(2, ""), run(2, ""), run(1, "obj_prop"));
        assert_eq!(out_1t.status, SolveStatus::Optimal);
        assert_eq!(out_2a.status, SolveStatus::Optimal);
        assert_eq!(out_2b.status, SolveStatus::Optimal);
        assert_eq!(out_off.status, SolveStatus::Optimal);
        assert!(
            (out_1t.primal_bound.unwrap_or(0.0) - out_2a.primal_bound.unwrap_or(0.0)).abs() < 1e-6
        );
        assert!(
            (out_1t.primal_bound.unwrap_or(0.0) - out_off.primal_bound.unwrap_or(0.0)).abs() < 1e-6
        );
        assert_eq!(out_2a.nodes, out_2b.nodes);
        assert_eq!(out_2a.lp_iters, out_2b.lp_iters);
        assert_eq!(out_2a.primal_bound, out_2b.primal_bound);
        assert_eq!(out_2a.dual_bound, out_2b.dual_bound);
        assert_eq!(
            out_2a.telemetry.search.obj_prop_calls,
            out_2b.telemetry.search.obj_prop_calls
        );
        assert_eq!(
            out_2a.telemetry.search.obj_prop_tightenings,
            out_2b.telemetry.search.obj_prop_tightenings
        );
        assert_eq!(
            out_2a.telemetry.search.obj_prop_pruned,
            out_2b.telemetry.search.obj_prop_pruned
        );
        assert_eq!(out_off.telemetry.search.obj_prop_calls, 0);
        assert_eq!(out_off.telemetry.search.obj_prop_tightenings, 0);
        assert_eq!(out_off.telemetry.search.obj_prop_pruned, 0);
    }

    #[test]
    fn mid_tree_incumbent_triggers_global_root_obj_prop_and_restart() {
        // min 10*x0 + x1 + x2 + x3 s.t. x0 + x1 + x2 >= 1.5 (binary).
        // Incumbent (0,1,1,1) obj=3 -> cutoff=2.0001 fixes x0=0, row forces x1=1, x2=1.
        // Restart succeeds cleanly.
        // Better incumbent (0,1,1,0) obj=2 -> cutoff=1.0001 sees min=2 > 1.0001 -> proves Optimal!
        let prob = MipProblem::new(
            "mid_tree_global_prop".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                mk_var("x0", VarType::Binary, 0.0, 1.0, 10.0),
                mk_var("x1", VarType::Binary, 0.0, 1.0, 1.0),
                mk_var("x2", VarType::Binary, 0.0, 1.0, 1.0),
                mk_var("x3", VarType::Binary, 0.0, 1.0, 1.0),
            ],
            vec![ConstraintRow {
                name: "r0".into(),
                sense: RowSense::Ge,
                lhs: 1.5,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![1.0, 1.0, 1.0],
            }],
        );
        let map = identity_map(4);
        let cfg = mk_cfg(1, SolverToggles::default());
        let mut trace = TraceLog::default();
        let Some((env, mut st, rp, rb, ro)) = setup_ready_tree(&prob, &map, &cfg, None, &mut trace)
        else {
            return;
        };
        assert!(seed_root_children(&env, &mut st, &rp, &rb, ro));
        assert!(st.try_accept_incumbent(
            &prob,
            vec![0.0, 1.0, 1.0, 1.0],
            NodeId(1),
            "test_mid_tree",
            Budget::unbounded(),
        ));
        assert!(st.maybe_propagate_root_objective(&env));
        assert!((st.root_ub[0] - 0.0).abs() < 1e-9);
        assert!((st.root_lb[1] - 1.0).abs() < 1e-9);
        assert!((st.root_lb[2] - 1.0).abs() < 1e-9);
        assert!(st.obj_prop.root_cutoff_tightened);
        assert!(matches!(
            st.lp_bounds_scope,
            CutScope::CutoffDependent { .. }
        ));
        assert_eq!(
            execute_search_restart(&env, &mut st),
            RestartExec::Restarted
        );
        assert!((st.root_ub[0] - 0.0).abs() < 1e-9);
        assert!(st.try_accept_incumbent(
            &prob,
            vec![0.0, 1.0, 1.0, 0.0],
            NodeId(2),
            "test_mid_tree_opt",
            Budget::unbounded(),
        ));
        assert!(!st.maybe_propagate_root_objective(&env));
        assert!(st.obj_prop.root_proven_optimal);
        let final_out = st.finish();
        assert_eq!(final_out.status, SolveStatus::Optimal);
        assert!((final_out.primal_bound.unwrap_or(0.0) - 2.0).abs() < 1e-6);
    }
}
