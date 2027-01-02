use crate::conflict_graph::BinaryConflictGraph;
use crate::cuts::CutScope;
use crate::lp::LpProblem;
use crate::paranoia::DebugSolution;
use crate::problem::MipProblem;
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::row_activity::{
    ColBoundDelta, IncRowAct, RowActBaseline, bump_stamp, is_binary_fixed, is_integral_var,
};
use crate::search::conflict::{ConflictPool, ConflictStore, WatchState};
use crate::search::conflict_trail::{FbbtConflict, TrailReason};
use crate::search::fbbt::{
    ActBase, FbbtWork, MAX_PROBE_LAZY_SCAN_LEN, ProbePropOutcome, PropBudget, QueueOpts, TrailSeed,
    should_propagate_row,
};
use crate::search::leaf::paranoia_assert_node_not_pruned;
use crate::search::obj_prop::{ObjCutoff, ObjPropModel, ObjSweepOpts, ObjSweepResult};
use crate::search::obj_prop_clique::{
    TREE_ROOT_CLIQUE_MAX_PROBES, TREE_ROOT_CLIQUE_WORK_BUDGET, run_root_obj_and_clique_rounds,
};
use crate::search::types::BoundChange;
use crate::search::{BOUND_TOL, FEAS_TOL, TreeEnv, TreeState};
use crate::toggles::Component;
use std::sync::Arc;

const MAX_OBJ_PROP_ROUNDS: usize = 8;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ObjPropStatus {
    Feasible { cutoff_tightened: bool },
    CutoffPruned,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ObjPropOutcome {
    pub(super) status: ObjPropStatus,
    pub(super) calls: u64,
    pub(super) tightenings: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ObjBaseline {
    Full,
    RootTouched,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TrailMode {
    Ignore,
    Record,
}

#[derive(Clone, Copy)]
pub(super) struct ObjPhaseOpts<'a> {
    pub(super) baseline: ObjBaseline,
    pub(super) can_use_root_span_break: bool,
    pub(super) trail: TrailMode,
    pub(super) budget: PropBudget,
    pub(super) act_base: ActBase<'a>,
}

impl<'a> ObjPhaseOpts<'a> {
    #[inline]
    pub(super) fn full_root(num_rows: usize) -> Self {
        Self::full_node(
            num_rows,
            ObjBaseline::Full,
            TrailMode::Ignore,
            ActBase::LazyCurrent,
        )
    }

    #[inline]
    pub(super) fn full_node(
        num_rows: usize,
        baseline: ObjBaseline,
        trail: TrailMode,
        act_base: ActBase<'a>,
    ) -> Self {
        Self {
            baseline,
            can_use_root_span_break: true,
            trail,
            budget: PropBudget::full(num_rows),
            act_base,
        }
    }
}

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

/// Builds an immutable root-level incremental row activity baseline for `(lp, lb, ub)`.
#[must_use]
pub(super) fn build_row_act_baseline(lp: &LpProblem, lb: &[f64], ub: &[f64]) -> RowActBaseline {
    RowActBaseline::build(
        (&lp.row_lhs, &lp.row_rhs),
        (&lp.row_starts, &lp.row_cols, &lp.row_vals),
        (lb, ub),
        |r| should_propagate_row(lp, r),
    )
}

/// Incrementally updates `base` to match `(lb, ub)` (or rebuilds on structural/large change).
pub(super) fn sync_row_act_baseline(
    base: &mut RowActBaseline,
    lp: &LpProblem,
    lb: &[f64],
    ub: &[f64],
) -> bool {
    base.sync_bounds(
        (&lp.row_lhs, &lp.row_rhs),
        (&lp.col_starts, &lp.col_rows, &lp.col_vals),
        (&lp.row_starts, &lp.row_cols, &lp.row_vals),
        (lb, ub),
        |r| should_propagate_row(lp, r),
    )
}

impl FbbtWork {
    pub(super) fn apply_col_delta_lazy_node(
        &mut self,
        lp: &LpProblem,
        col_range: (usize, usize),
        side_delta: (bool, ColBoundDelta),
        skip_enqueue: Option<usize>,
        ref_cfg: (&[f64], &[f64], usize),
    ) -> u64 {
        let (cs, ce) = col_range;
        let (is_lower, cd) = side_delta;
        let (ref_lb, ref_ub, max_scan_len) = ref_cfg;
        let cur_stamp = self.act.stamp;
        let mut scan_work = 0u64;
        for pos in cs..ce {
            let r = lp.col_rows[pos];
            if !should_propagate_row(lp, r) {
                continue;
            }
            if !self.act.has_cur(r) {
                if !self.act.has_node_base(r) {
                    let (rs, re) = (lp.row_starts[r], lp.row_starts[r + 1]);
                    let len = re - rs;
                    if len > max_scan_len {
                        self.rows.push_if(r, skip_enqueue != Some(r));
                        continue;
                    }
                    scan_work = scan_work.saturating_add(len as u64);
                    let (b_act, b_span) = IncRowAct::scan_outward::<false>(
                        &lp.row_cols[rs..re],
                        &lp.row_vals[rs..re],
                        ref_lb,
                        ref_ub,
                    );
                    self.act
                        .set_node_base(r, b_act, b_span, lp.row_lhs[r], lp.row_rhs[r]);
                }
                let mut s = self.act.base[r];
                s.stamp = cur_stamp;
                self.act.cur[r] = s;
            }
            let slot = &mut self.act.cur[r];
            let a = lp.col_vals[pos];
            let affects_min = slot.apply_col_delta(a, is_lower, cd);
            if skip_enqueue != Some(r) && !self.rows.is_queued(r) {
                let m = self.act.base_meta[r];
                if slot
                    .to_act()
                    .side_can_trigger(affects_min, m.lhs, m.rhs, m.max_span, FEAS_TOL)
                {
                    self.rows.push(r);
                }
            }
        }
        scan_work
    }

    /// Continues incremental FBBT in place on live `ActBase::Root` row activities after binary
    /// symmetry fixings (`fixed` contains binary 0/1 transitions from `1.0 - bc.bound` to `bc.bound`).
    pub(super) fn propagate_binary_changes_with_base(
        &mut self,
        model: (&MipProblem, &LpProblem),
        bounds: (&mut [f64], &mut [f64]),
        changes: &[BoundChange],
        conflicts: &mut ConflictPool,
        row_act_base: &RowActBaseline,
    ) -> bool {
        let (reduced, lp) = model;
        let (lb, ub) = bounds;
        let (store, watches) = conflicts.split_mut();
        let has_gen = store.has_gen_clauses();
        self.finish_queue();
        let act_base = ActBase::Root(row_act_base);
        for bc in changes {
            let c = bc.col as usize;
            let prev_b = if bc.is_lower { 0.0 } else { 1.0 };
            if is_binary_fixed(reduced.vars[c].var_type, lb[c], ub[c]) {
                self.fixed_bin_queue.push_back(c);
            }
            if has_gen {
                self.bound_change_queue.push_back((c, bc.is_lower));
            }
            self.apply_col_bound_delta(lp, (c, bc.is_lower), (bc.bound, prev_b), None, act_base);
        }
        let mut budget = PropBudget::full(lp.num_rows);
        let out = self.run_queue(
            (reduced, lp),
            (lb, ub),
            (store, watches),
            &mut budget,
            QueueOpts::with_obj_base(false, None, act_base),
        );
        self.finish_queue();
        out.is_feasible()
    }

    pub(super) fn reset_obj_touch(&mut self, num_obj_terms: usize) {
        self.touched_obj_terms.clear();
        self.obj_dirty = false;
        if self.touched_obj_stamp.len() != num_obj_terms {
            self.touched_obj_stamp.resize(num_obj_terms, 0);
            self.touched_stamp = u32::MAX;
        }
        bump_stamp(&mut self.touched_stamp, &mut self.touched_obj_stamp, 0);
    }

    #[inline]
    pub(super) fn record_obj_col_touch(
        &mut self,
        obj_prop: Option<&ObjPropModel>,
        col: usize,
        is_lower: bool,
    ) {
        let Some(t_idx) = obj_prop.and_then(|op| op.term_index(col)) else {
            return;
        };
        let Some(op) = obj_prop else { return };
        if self.touched_obj_stamp.len() <= t_idx {
            self.touched_obj_stamp.resize(op.num_terms(), 0);
            self.touched_stamp = self.touched_stamp.max(1);
        }
        if self.touched_obj_stamp[t_idx] != self.touched_stamp {
            self.touched_obj_stamp[t_idx] = self.touched_stamp;
            self.touched_obj_terms.push(t_idx);
        }
        self.obj_dirty |= op.bound_change_tightens_min(t_idx, is_lower);
    }

    pub(super) fn record_obj_changes(&mut self, obj_prop: &ObjPropModel, changes: &[BoundChange]) {
        for bc in changes {
            self.record_obj_col_touch(Some(obj_prop), bc.col as usize, bc.is_lower);
        }
    }

    #[cfg(test)]
    pub(super) fn propagate_from_changes_readonly_with_trail(
        &mut self,
        model: (&MipProblem, &LpProblem),
        bounds: (&mut [f64], &mut [f64]),
        changes: &[BoundChange],
        pool: (&ConflictStore, &mut WatchState),
        obj_prop: Option<&ObjPropModel>,
        record_trail: bool,
    ) -> bool {
        let mut budget = PropBudget::full(model.1.num_rows);
        self.propagate_dirty(
            model,
            bounds,
            changes,
            pool,
            &mut budget,
            QueueOpts::with_obj(record_trail, obj_prop),
        )
        .is_feasible()
    }

    #[cfg(test)]
    pub(super) fn propagate_trailed_tracked(
        &mut self,
        model: (&MipProblem, &LpProblem),
        bounds: (&mut [f64], &mut [f64]),
        changes: &[BoundChange],
        conflicts: &mut ConflictPool,
        obj_prop: Option<&ObjPropModel>,
    ) -> bool {
        let (store, watches) = conflicts.split_mut();
        self.propagate_from_changes_readonly_with_trail(
            model,
            bounds,
            changes,
            (store, watches),
            obj_prop,
            true,
        )
    }

    /// Runs incremental event-driven FBBT seeded from `self.trail.entries` against `row_act_base`.
    pub(super) fn propagate_from_trail_with_base(
        &mut self,
        model: (&MipProblem, &LpProblem),
        bounds: (&mut [f64], &mut [f64]),
        seed: TrailSeed,
        pool: (&ConflictStore, &mut WatchState),
        obj_prop: Option<&ObjPropModel>,
        row_act_base: &RowActBaseline,
    ) -> bool {
        let (reduced, lp) = model;
        let (lb, ub) = bounds;
        let (store, watches) = pool;
        let has_gen = store.has_gen_clauses();
        self.finish_queue();
        let trail_start = match seed {
            TrailSeed::Full => {
                self.reset_act_cur(lp.num_rows);
                0
            }
            TrailSeed::Incremental { trail_start } => trail_start,
        };
        let act_base = ActBase::Root(row_act_base);
        let init_len = self.trail.entries.len();
        if matches!(seed, TrailSeed::Full) && init_len > 1 {
            let n = reduced.vars.len();
            if self.seed_dedup.side_stamp.len() < n {
                self.seed_dedup.side_stamp.resize(n, [0, 0]);
            }
            let stamp = bump_stamp(
                &mut self.seed_dedup.stamp,
                &mut self.seed_dedup.side_stamp,
                [0, 0],
            );
            for idx in 0..init_len {
                let e = self.trail.entries[idx];
                let c = e.col as usize;
                let side = usize::from(e.is_lower);
                if self.seed_dedup.side_stamp[c][side] == stamp {
                    continue;
                }
                let col_seen = self.seed_dedup.side_stamp[c][1 - side] == stamp;
                self.seed_dedup.side_stamp[c][side] = stamp;
                if !col_seen && is_binary_fixed(reduced.vars[c].var_type, lb[c], ub[c]) {
                    self.fixed_bin_queue.push_back(c);
                }
                if has_gen {
                    self.bound_change_queue.push_back((c, e.is_lower));
                }
                let cur_b = if e.is_lower { lb[c] } else { ub[c] };
                let root_b = row_act_base.root_bound(c, e.is_lower);
                self.apply_col_bound_delta(lp, (c, e.is_lower), (cur_b, root_b), None, act_base);
            }
        } else {
            for idx in trail_start..init_len {
                let e = self.trail.entries[idx];
                let c = e.col as usize;
                if is_binary_fixed(reduced.vars[c].var_type, lb[c], ub[c]) {
                    self.fixed_bin_queue.push_back(c);
                }
                if has_gen {
                    self.bound_change_queue.push_back((c, e.is_lower));
                }
                self.apply_col_bound_delta(
                    lp,
                    (c, e.is_lower),
                    (e.bound, e.prev_bound),
                    None,
                    act_base,
                );
            }
        }
        let mut budget = PropBudget::full(lp.num_rows);
        let out = self.run_queue(
            (reduced, lp),
            (lb, ub),
            (store, watches),
            &mut budget,
            QueueOpts::with_obj_base(true, obj_prop, act_base),
        );
        self.finish_queue();
        out.is_feasible()
    }

    /// Runs probe FBBT seeded by `changes` relative to `ref_bounds` using lazy node-baseline
    /// row activity caching shared across all probes of the same node.
    pub(super) fn propagate_dirty_lazy_node(
        &mut self,
        model: (&MipProblem, &LpProblem),
        bounds: (&mut [f64], &mut [f64]),
        ref_bounds: (&[f64], &[f64]),
        changes: &[BoundChange],
        pool: (&ConflictStore, &mut WatchState),
        budget: &mut PropBudget,
    ) -> ProbePropOutcome {
        if changes.is_empty() {
            return ProbePropOutcome::Feasible { tightened: false };
        }
        let (reduced, lp) = model;
        let (lb, ub) = bounds;
        let (store, watches) = pool;
        let has_gen = store.has_gen_clauses();
        self.finish_queue();
        self.reset_act_cur(lp.num_rows);
        let act_base = ActBase::LazyNode {
            ref_lb: ref_bounds.0,
            ref_ub: ref_bounds.1,
            max_scan_len: budget.max_terms.min(MAX_PROBE_LAZY_SCAN_LEN),
        };
        let dedup = changes.len() > 1;
        let stamp = if dedup {
            let n = reduced.vars.len();
            if self.seed_dedup.side_stamp.len() < n {
                self.seed_dedup.side_stamp.resize(n, [0, 0]);
            }
            bump_stamp(
                &mut self.seed_dedup.stamp,
                &mut self.seed_dedup.side_stamp,
                [0, 0],
            )
        } else {
            0
        };
        for bc in changes {
            let c = bc.col as usize;
            let side = usize::from(bc.is_lower);
            let mut col_seen = false;
            if dedup {
                if self.seed_dedup.side_stamp[c][side] == stamp {
                    continue;
                }
                col_seen = self.seed_dedup.side_stamp[c][1 - side] == stamp;
                self.seed_dedup.side_stamp[c][side] = stamp;
            }
            if !col_seen && is_binary_fixed(reduced.vars[c].var_type, lb[c], ub[c]) {
                self.fixed_bin_queue.push_back(c);
            }
            if has_gen {
                self.bound_change_queue.push_back((c, bc.is_lower));
            }
            let (new_b, prev_b) = if bc.is_lower {
                (lb[c], ref_bounds.0[c])
            } else {
                (ub[c], ref_bounds.1[c])
            };
            self.apply_col_bound_delta(lp, (c, bc.is_lower), (new_b, prev_b), None, act_base);
        }
        let out = self.run_queue(
            (reduced, lp),
            (lb, ub),
            (store, watches),
            budget,
            QueueOpts::with_obj_base(false, None, act_base),
        );
        self.finish_queue();
        out
    }

    pub(super) fn enqueue_obj_tightenings(
        &mut self,
        model: (&MipProblem, &LpProblem),
        obj_prop: &ObjPropModel,
        bounds: (&[f64], &[f64]),
        flags: (bool, bool),
        act_base: ActBase<'_>,
    ) {
        let (has_gen, record_trail) = flags;
        let opts = QueueOpts::with_obj_base(record_trail, Some(obj_prop), act_base);
        for idx in 0..self.obj_tight_buf.len() {
            let (col, is_lower, nb, pb) = self.obj_tight_buf[idx];
            self.commit_tightened_bound(
                model,
                bounds,
                (col, is_lower),
                (nb, pb),
                TrailReason::ObjectiveCutoff,
                (has_gen, opts),
            );
        }
    }

    pub(super) fn propagate_objective_phase(
        &mut self,
        model: (&MipProblem, &LpProblem),
        obj_prop: &ObjPropModel,
        cutoff: ObjCutoff,
        bounds: (&mut [f64], &mut [f64]),
        pool: (&ConflictStore, &mut WatchState),
        opts: ObjPhaseOpts<'_>,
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
        if matches!(opts.act_base, ActBase::LazyCurrent) {
            self.reset_act_cur(lp.num_rows);
        }
        let (mut calls, mut total_tightenings, mut cutoff_tightened, mut pruned) =
            (0u64, 0u64, false, false);

        for round in 0..MAX_OBJ_PROP_ROUNDS {
            if (round > 0 && !self.obj_dirty) || budget.max_terms == 0 {
                break;
            }
            self.obj_dirty = false;
            calls += 1;
            self.obj_tight_buf.clear();
            let sweep_opts = ObjSweepOpts {
                touched_from_root: (opts.baseline == ObjBaseline::RootTouched)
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
                    pruned = true;
                    break;
                }
                ObjSweepResult::NoTightening => break,
                ObjSweepResult::Tightened(n_t) => {
                    cutoff_tightened = true;
                    total_tightenings += n_t;
                }
            }

            let record_trail = opts.trail == TrailMode::Record;
            self.enqueue_obj_tightenings(
                (reduced, lp),
                obj_prop,
                (lb, ub),
                (has_gen, record_trail),
                opts.act_base,
            );
            let q_out = self.run_queue(
                (reduced, lp),
                (lb, ub),
                (store, watches),
                &mut budget,
                QueueOpts::with_obj_base(record_trail, Some(obj_prop), opts.act_base),
            );
            self.finish_queue();
            if !q_out.is_feasible() {
                pruned = true;
                break;
            }
        }

        let status = if pruned {
            if opts.trail == TrailMode::Record {
                self.trail.conflict = Some(FbbtConflict::ObjectiveCutoff);
            }
            self.finish_queue();
            ObjPropStatus::CutoffPruned
        } else {
            ObjPropStatus::Feasible { cutoff_tightened }
        };
        ObjPropOutcome {
            status,
            calls,
            tightenings: total_tightenings,
        }
    }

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

    pub(super) fn propagate_probe_with_obj(
        &mut self,
        model: (&MipProblem, &LpProblem),
        bounds: (&mut [f64], &mut [f64]),
        ref_bounds: (&[f64], &[f64]),
        changes: &[BoundChange],
        conflicts: &ConflictPool,
        obj: (&ObjPropModel, Option<ObjCutoff>),
    ) -> ProbePropResult {
        let store = conflicts.store();
        self.ext_watches
            .sync_from(store, ref_bounds.0, ref_bounds.1);
        let mut watches = std::mem::replace(&mut self.ext_watches, WatchState::new(0));
        let mut budget = PropBudget::PROBE;
        let res = match self.propagate_dirty_lazy_node(
            model,
            (bounds.0, bounds.1),
            ref_bounds,
            changes,
            (store, &mut watches),
            &mut budget,
        ) {
            ProbePropOutcome::Infeasible => ProbePropResult::Infeasible,
            ProbePropOutcome::Feasible { tightened: t1 } => {
                let (obj_prop, obj_cutoff) = obj;
                match obj_cutoff.filter(|_| !obj_prop.is_empty() && budget.max_terms > 0) {
                    Some(cutoff) => {
                        let p2 = self.propagate_objective_phase(
                            model,
                            obj_prop,
                            cutoff,
                            bounds,
                            (store, &mut watches),
                            ObjPhaseOpts {
                                baseline: ObjBaseline::Full,
                                can_use_root_span_break: true,
                                trail: TrailMode::Ignore,
                                budget,
                                act_base: ActBase::LazyNode {
                                    ref_lb: ref_bounds.0,
                                    ref_ub: ref_bounds.1,
                                    max_scan_len: budget.max_terms.min(MAX_PROBE_LAZY_SCAN_LEN),
                                },
                            },
                        );
                        match p2.status {
                            ObjPropStatus::CutoffPruned => ProbePropResult::CutoffPruned {
                                calls: p2.calls,
                                tightenings: p2.tightenings,
                            },
                            ObjPropStatus::Feasible { cutoff_tightened } => {
                                ProbePropResult::Feasible {
                                    tightened: t1 || cutoff_tightened,
                                    cutoff_tightened,
                                    calls: p2.calls,
                                    tightenings: p2.tightenings,
                                }
                            }
                        }
                    }
                    None => ProbePropResult::Feasible {
                        tightened: t1,
                        cutoff_tightened: false,
                        calls: 0,
                        tightenings: 0,
                    },
                }
            }
        };
        self.ext_watches = watches;
        res
    }
}

impl TreeState<'_, '_> {
    pub(super) fn refresh_obj_prop_baseline(&mut self) {
        Arc::make_mut(&mut self.prop.obj_prop.model)
            .refresh_root_baseline(&self.model.root_lb, &self.model.root_ub);
        let _ = sync_row_act_baseline(
            Arc::make_mut(&mut self.prop.row_act_base),
            &self.cuts.lp_epoch.lp,
            &self.model.root_lb,
            &self.model.root_ub,
        );
    }

    pub(super) fn mark_root_cutoff_tightened(&mut self) {
        self.prop.obj_prop.root_cutoff_tightened = true;
        if let Some(inc_min) = self.inc.min_obj() {
            let next = CutScope::CutoffDependent {
                cutoff_min_obj: inc_min,
            };
            if let Some(merged) = self.cuts.lp_bounds_scope.intersect(next) {
                self.cuts.lp_bounds_scope = merged;
            }
        }
    }

    pub(super) fn conflict_debug_sol<'c>(&self, env: &TreeEnv<'c>) -> Option<&'c DebugSolution> {
        let dbg = env.debug_sol?;
        if !self.prop.obj_prop.root_cutoff_tightened {
            return Some(dbg);
        }
        self.inc
            .debug_sol_is_strictly_better(dbg.min_obj(env.orig_problem))
            .then_some(dbg)
    }

    pub(super) fn current_obj_cutoff(&self, env: &TreeEnv<'_>) -> Option<ObjCutoff> {
        if !env.config.toggles.is_enabled(Component::ObjProp) || self.prop.obj_prop.model.is_empty()
        {
            return None;
        }
        let pb = self.inc.primal_bound()?;
        ObjCutoff::from_primal_bound(pb, env.obj_lattice, env.obj_is_integral)
    }

    pub(super) fn maybe_propagate_root_objective(&mut self, env: &TreeEnv<'_>) -> bool {
        self.run_root_obj_prop_if_ready(env, false, "global_root_obj_prop")
    }

    pub(super) fn run_restart_root_obj_prop(&mut self, env: &TreeEnv<'_>) -> bool {
        self.run_root_obj_prop_if_ready(env, true, "search_restart_obj_prop")
    }

    fn run_root_obj_prop_if_ready(&mut self, env: &TreeEnv<'_>, force: bool, label: &str) -> bool {
        let Some(cutoff) = self.current_obj_cutoff(env) else {
            return true;
        };
        if !force
            && self
                .prop
                .obj_prop
                .last_global_inc
                .is_some_and(|prev| cutoff.inc_min_obj >= prev - 1e-9)
        {
            return true;
        }
        self.prop.obj_prop.last_global_inc = Some(cutoff.inc_min_obj);
        self.invalidate_plunge_cache();
        let mark = ProfileMark::start();
        let (old_lb, old_ub) = (self.model.root_lb.clone(), self.model.root_ub.clone());
        let out = run_root_obj_and_clique_rounds(
            (&self.model.reduced, &self.cuts.lp_epoch.lp),
            &self.prop.obj_prop.model,
            self.prop.obj_prop.conflict_graph.as_deref(),
            cutoff,
            (&mut self.model.root_lb, &mut self.model.root_ub),
            (&mut self.prop.fbbt, Some(&mut self.prop.conflicts)),
            (TREE_ROOT_CLIQUE_MAX_PROBES, TREE_ROOT_CLIQUE_WORK_BUDGET),
        );
        self.metrics
            .profiler
            .record(ProfileComponent::Propagation, mark);
        self.metrics.telemetry.search.obj_prop_calls += out.calls;
        self.metrics.telemetry.search.obj_prop_tightenings += out.tightenings;

        let dbg_better = env.debug_sol.filter(|dbg| {
            self.inc
                .debug_sol_is_strictly_better(dbg.min_obj(env.orig_problem))
        });
        match out.status {
            ObjPropStatus::CutoffPruned => {
                paranoia_assert_node_not_pruned(dbg_better.is_some(), label);
                self.metrics.telemetry.search.obj_prop_pruned += 1;
                self.fathom_tree_at_root();
                false
            }
            ObjPropStatus::Feasible { cutoff_tightened } => {
                if cutoff_tightened {
                    if let Some(dbg) = dbg_better {
                        dbg.check_reduced_bounds(
                            &self.model.map.reduced_to_orig,
                            &self.model.root_lb,
                            &self.model.root_ub,
                            label,
                        );
                    }
                    self.mark_root_cutoff_tightened();
                    self.refresh_obj_prop_baseline();
                    for j in 0..self.model.root_lb.len() {
                        if (self.model.root_lb[j] - old_lb[j]).abs() > BOUND_TOL
                            || (self.model.root_ub[j] - old_ub[j]).abs() > BOUND_TOL
                        {
                            self.prop.conflicts.notify_root_fix(
                                j,
                                &self.model.root_lb,
                                &self.model.root_ub,
                            );
                            if old_ub[j] - old_lb[j] > BOUND_TOL
                                && self.model.root_ub[j] - self.model.root_lb[j] <= BOUND_TOL
                                && is_integral_var(self.model.reduced.vars[j].var_type)
                            {
                                self.prop.global_unit_fixings += 1;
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
    use crate::problem::{ConstraintRow, ObjSense, RowSense, VarType, Variable};
    use crate::search::node::run_serial_node_step;
    use crate::search::restart::{RestartExec, execute_search_restart, seed_root_children};
    use crate::search::root::{RootEnv, RootOutcome, solve_root_with_restarts};
    use crate::search::tree_state::BoundChain;
    use crate::search::types::{
        SearchConfig, SearchNode, SearchProblem, detect_exact_obj_lattice, is_objective_integral,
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
            verbosity: crate::search::SearchVerbosity::Quiet,
            enable_strong_branching: true,
            enable_heuristics: false,
            max_nodes: None,
            role: crate::search::SearchRole::SubMip,
            toggles,
            lp_method: LpMethod::DualSimplex,
            initial_primal_cutoff: None,
            ..SearchConfig::default()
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
            block_proj_cert: None,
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
            effective_node_limit: crate::search::NodeLimit::Unlimited,
            num_workers: 1,
        };
        let (st, rp, rb, ro) = TreeState::from_root(*ready, 1, true, trace);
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
        st.inc =
            crate::search::telemetry::IncumbentTracker::with_cutoff(ObjSense::Minimize, Some(14.0));
        let lp_iters_before = st.metrics.lp_iters;
        st.push_open_node(SearchNode {
            id: NodeId(10),
            parent_id: None,
            depth: 1,
            dual_bound: 0.0,
            bound_changes: BoundChain::empty(),
            basis: None,
            origin: None,
            branch_origin: crate::search::types::BranchOrigin::Standard,
        });
        assert!(matches!(
            run_serial_node_step(&env, &mut st),
            LoopControl::Continue
        ));
        assert_eq!(st.metrics.lp_iters, lp_iters_before);
        assert!(st.metrics.telemetry.search.obj_prop_pruned >= 1);
        assert!(st.metrics.telemetry.search.nodes_pruned_bound >= 1);
        assert_eq!(st.prop.conflicts.len(), 0);
        assert_eq!(st.prop.conflicts.gen_len(), 0);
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
            block_proj_cert: None,
        };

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
        assert!((out_a.primal_bound(&prob).unwrap_or(0.0) - 2.0).abs() < 1e-6);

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
            origin: None,
            branch_origin: crate::search::types::BranchOrigin::Standard,
        });
        assert!(matches!(
            run_serial_node_step(&env, &mut st),
            LoopControl::Continue
        ));
        assert!(st.metrics.telemetry.search.obj_prop_pruned >= 1);
        assert_eq!(st.prop.conflicts.len(), 0);
        assert_eq!(st.prop.conflicts.gen_len(), 0);
        let _ = st.maybe_propagate_root_objective(&env);
    }

    fn make_fbbt_blind_lp_infeas_mip() -> MipProblem {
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
        assert!(st.inc.try_accept(
            &prob,
            vec![1.0, 1.0, 1.0, 1.0, 0.0],
            NodeId(0),
            "test:inc",
            env.budget,
            st.trace,
        ));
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
            origin: None,
            branch_origin: crate::search::types::BranchOrigin::Standard,
        });
        assert!(matches!(
            run_serial_node_step(&env, &mut st),
            LoopControl::Continue
        ));
        assert!(st.metrics.telemetry.search.obj_prop_tightenings >= 1);
        assert_eq!(st.metrics.telemetry.search.obj_prop_pruned, 0);
        assert_eq!(st.metrics.telemetry.search.nodes_pruned_infeasible, 0);
        assert!(st.metrics.telemetry.search.nodes_pruned_bound >= 1);
        assert_eq!(st.prop.conflicts.len(), 0);
        assert_eq!(st.prop.conflicts.gen_len(), 0);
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
            block_proj_cert: None,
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
            (out_1t.primal_bound(&prob).unwrap_or(0.0) - out_2a.primal_bound(&prob).unwrap_or(0.0))
                .abs()
                < 1e-6
        );
        assert!(
            (out_1t.primal_bound(&prob).unwrap_or(0.0)
                - out_off.primal_bound(&prob).unwrap_or(0.0))
            .abs()
                < 1e-6
        );
        assert_eq!(out_2a.nodes, out_2b.nodes);
        assert_eq!(out_2a.lp_iters, out_2b.lp_iters);
        assert_eq!(out_2a.primal_bound(&prob), out_2b.primal_bound(&prob));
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
        assert!((st.model.root_ub[0] - 0.0).abs() < 1e-9);
        assert!((st.model.root_lb[1] - 1.0).abs() < 1e-9);
        assert!((st.model.root_lb[2] - 1.0).abs() < 1e-9);
        assert!(st.prop.obj_prop.root_cutoff_tightened);
        assert!(matches!(
            st.cuts.lp_bounds_scope,
            CutScope::CutoffDependent { .. }
        ));
        assert_eq!(
            execute_search_restart(&env, &mut st),
            RestartExec::Restarted
        );
        assert!((st.model.root_ub[0] - 0.0).abs() < 1e-9);
        assert!(st.try_accept_incumbent(
            &prob,
            vec![0.0, 1.0, 1.0, 0.0],
            NodeId(2),
            "test_mid_tree_opt",
            Budget::unbounded(),
        ));
        assert!(!st.maybe_propagate_root_objective(&env));
        assert!(st.prop.obj_prop.root_proven_optimal);
        let final_out = st.finish();
        assert_eq!(final_out.status, SolveStatus::Optimal);
        assert!((final_out.primal_bound(&prob).unwrap_or(0.0) - 2.0).abs() < 1e-6);
    }
}
