//! Event-driven dirty-queue FBBT + 2-watched binary & general-integer bound-disjunction
//! unit propagator with optional Achterberg 1-UIP reason-trail recording.

use crate::lp::LpProblem;
use crate::problem::{MipProblem, VarType};
use crate::search::conflict::WatchEntry;
use crate::search::conflict::{ConflictPool, ConflictStore, WatchState};
use crate::search::conflict_trail::BoundDisjLit;
use crate::search::conflict_trail::{FbbtConflict, FbbtTrail, TrailEntry, TrailReason};
use crate::search::obj_prop::ObjPropModel;
use crate::search::types::BoundChange;
use crate::search::{BOUND_TOL, FEAS_TOL};
use std::collections::VecDeque;

const MAX_PROBE_FBBT_TERMS: usize = 8_192;
const MAX_PROBE_FBBT_POPS: usize = 1_024;
const MAX_CUT_FBBT_ROW_LEN: usize = 32;

#[inline]
fn should_propagate_row(lp: &LpProblem, r: usize) -> bool {
    lp.orig_row_map.get(r).is_some_and(Option::is_some)
        || (lp.row_starts[r + 1] - lp.row_starts[r]) <= MAX_CUT_FBBT_ROW_LEN
}

/// Result of a bounded strong-branching FBBT probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ProbePropOutcome {
    Infeasible,
    Feasible { tightened: bool },
}

impl ProbePropOutcome {
    #[inline]
    pub(super) const fn is_feasible(self) -> bool {
        !matches!(self, Self::Infeasible)
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct PropBudget {
    pub(super) max_pops: usize,
    pub(super) max_terms: usize,
}

impl PropBudget {
    pub(super) const PROBE: Self = Self {
        max_pops: MAX_PROBE_FBBT_POPS,
        max_terms: MAX_PROBE_FBBT_TERMS,
    };

    #[inline]
    pub(super) fn full(num_rows: usize) -> Self {
        Self {
            max_pops: (num_rows * 2).max(64),
            max_terms: usize::MAX,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct QueueOpts<'a> {
    pub(super) record_trail: bool,
    pub(super) obj_prop: Option<&'a ObjPropModel>,
}

impl<'a> QueueOpts<'a> {
    #[inline]
    pub(super) const fn plain(record_trail: bool) -> Self {
        Self {
            record_trail,
            obj_prop: None,
        }
    }

    #[inline]
    pub(super) const fn with_obj(record_trail: bool, obj_prop: Option<&'a ObjPropModel>) -> Self {
        Self {
            record_trail,
            obj_prop,
        }
    }
}

struct RowDirtyQueue {
    queue: VecDeque<usize>,
    in_queue: Vec<bool>,
}

impl RowDirtyQueue {
    fn new(num_rows: usize) -> Self {
        Self {
            queue: VecDeque::with_capacity(num_rows.min(256)),
            in_queue: vec![false; num_rows],
        }
    }

    fn reset(&mut self, num_rows: usize) {
        self.queue.clear();
        self.in_queue.resize(num_rows, false);
        self.in_queue.fill(false);
    }

    fn clear(&mut self) {
        self.queue.clear();
        self.in_queue.fill(false);
    }

    fn push(&mut self, r: usize) {
        if !self.in_queue[r] {
            self.in_queue[r] = true;
            self.queue.push_back(r);
        }
    }

    fn pop(&mut self) -> Option<usize> {
        let r = self.queue.pop_front()?;
        self.in_queue[r] = false;
        Some(r)
    }

    fn drain_all(&mut self) {
        while let Some(r) = self.queue.pop_front() {
            self.in_queue[r] = false;
        }
    }
}

/// Reusable event-driven dirty-queue FBBT + conflict clause unit propagator.
pub(super) struct FbbtWork {
    rows: RowDirtyQueue,
    pub(super) fixed_bin_queue: VecDeque<usize>,
    pub(super) bound_change_queue: VecDeque<(usize, bool)>,
    pub(super) ext_watches: WatchState,
    pub(super) trail: FbbtTrail,
    pub(super) touched_obj_terms: Vec<usize>,
    pub(super) touched_obj_stamp: Vec<u32>,
    pub(super) touched_stamp: u32,
    pub(super) obj_dirty: bool,
    pub(super) obj_tight_buf: Vec<(usize, bool, f64, f64)>,
    seed_side_stamp: Vec<[u32; 2]>,
    seed_stamp: u32,
}

impl FbbtWork {
    pub(super) fn new(num_rows: usize) -> Self {
        Self {
            rows: RowDirtyQueue::new(num_rows),
            fixed_bin_queue: VecDeque::with_capacity(64),
            bound_change_queue: VecDeque::with_capacity(64),
            ext_watches: WatchState::new(0),
            trail: FbbtTrail::new(0),
            touched_obj_terms: Vec::new(),
            touched_obj_stamp: Vec::new(),
            touched_stamp: 0,
            obj_dirty: false,
            obj_tight_buf: Vec::new(),
            seed_side_stamp: Vec::new(),
            seed_stamp: 0,
        }
    }

    pub(super) fn resize(&mut self, num_rows: usize) {
        self.rows.reset(num_rows);
        self.fixed_bin_queue.clear();
        self.bound_change_queue.clear();
    }

    pub(super) fn enqueue_col_rows(&mut self, lp: &LpProblem, col: usize, skip_row: Option<usize>) {
        if self.rows.queue.len() == self.rows.in_queue.len() {
            return;
        }
        for &r in &lp.col_rows[lp.col_starts[col]..lp.col_starts[col + 1]] {
            if skip_row != Some(r) && should_propagate_row(lp, r) {
                self.rows.push(r);
            }
        }
    }

    pub(super) fn finish_queue(&mut self) {
        self.rows.drain_all();
        self.fixed_bin_queue.clear();
        self.bound_change_queue.clear();
    }

    /// Runs event-driven FBBT seeded by all rows (used at root after reduced-cost fixing).
    pub(super) fn propagate_all(
        &mut self,
        reduced: &MipProblem,
        lp: &LpProblem,
        lb: &mut [f64],
        ub: &mut [f64],
    ) -> bool {
        let mut empty = ConflictPool::new(0);
        self.propagate_all_with_conflicts(reduced, lp, lb, ub, &mut empty)
    }

    /// Runs event-driven FBBT + conflict propagation seeded by all rows and root-fixed binaries.
    pub(super) fn propagate_all_with_conflicts(
        &mut self,
        reduced: &MipProblem,
        lp: &LpProblem,
        lb: &mut [f64],
        ub: &mut [f64],
        conflicts: &mut ConflictPool,
    ) -> bool {
        self.rows.clear();
        self.fixed_bin_queue.clear();
        self.bound_change_queue.clear();
        for i in 0..lp.num_rows {
            if should_propagate_row(lp, i) {
                self.rows.push(i);
            }
        }
        let (store, watches) = conflicts.split_mut();
        if !store.is_empty() {
            for j in 0..reduced.vars.len() {
                if reduced.vars[j].var_type == VarType::Binary && (ub[j] - lb[j]).abs() <= BOUND_TOL
                {
                    self.fixed_bin_queue.push_back(j);
                }
            }
        }
        let mut budget = PropBudget::full(lp.num_rows);
        let ok = self
            .run_queue(
                (reduced, lp),
                (lb, ub),
                (store, watches),
                &mut budget,
                QueueOpts::plain(false),
            )
            .is_feasible();
        self.finish_queue();
        ok
    }

    /// Runs event-driven FBBT + 2-watched conflict propagation seeded by `changes` (no trail).
    pub(super) fn propagate_from_changes(
        &mut self,
        reduced: &MipProblem,
        lp: &LpProblem,
        lb: &mut [f64],
        ub: &mut [f64],
        changes: &[BoundChange],
        conflicts: &mut ConflictPool,
    ) -> bool {
        let (store, watches) = conflicts.split_mut();
        self.propagate_from_changes_readonly(reduced, lp, (lb, ub), changes, (store, watches))
    }

    #[cfg(test)]
    pub(super) fn propagate_from_changes_synced(
        &mut self,
        model: (&MipProblem, &LpProblem),
        lb: &mut [f64],
        ub: &mut [f64],
        ref_bounds: (&[f64], &[f64]),
        changes: &[BoundChange],
        conflicts: &ConflictPool,
    ) -> ProbePropOutcome {
        if changes.is_empty() {
            return ProbePropOutcome::Feasible { tightened: false };
        }
        let store = conflicts.store();
        self.ext_watches
            .sync_from(store, ref_bounds.0, ref_bounds.1);
        let mut watches = std::mem::replace(&mut self.ext_watches, WatchState::new(0));
        let mut budget = PropBudget::PROBE;
        let out = self.propagate_dirty(
            model,
            (lb, ub),
            changes,
            (store, &mut watches),
            &mut budget,
            QueueOpts::plain(false),
        );
        self.ext_watches = watches;
        out
    }

    pub(super) fn propagate_from_changes_readonly(
        &mut self,
        reduced: &MipProblem,
        lp: &LpProblem,
        bounds: (&mut [f64], &mut [f64]),
        changes: &[BoundChange],
        pool: (&ConflictStore, &mut WatchState),
    ) -> bool {
        self.propagate_from_changes_readonly_tracked((reduced, lp), bounds, changes, pool, None)
    }

    pub(super) fn propagate_dirty(
        &mut self,
        model: (&MipProblem, &LpProblem),
        bounds: (&mut [f64], &mut [f64]),
        changes: &[BoundChange],
        pool: (&ConflictStore, &mut WatchState),
        budget: &mut PropBudget,
        opts: QueueOpts<'_>,
    ) -> ProbePropOutcome {
        if changes.is_empty() {
            return ProbePropOutcome::Feasible { tightened: false };
        }
        let (reduced, lp) = model;
        let (lb, ub) = bounds;
        let (store, watches) = pool;
        self.seed_queues_from_changes(reduced, lp, lb, ub, changes, store.has_gen_clauses());
        let out = self.run_queue((reduced, lp), (lb, ub), (store, watches), budget, opts);
        self.finish_queue();
        out
    }

    #[cfg(test)]
    pub(super) fn propagate_trailed(
        &mut self,
        reduced: &MipProblem,
        lp: &LpProblem,
        lb: &mut [f64],
        ub: &mut [f64],
        changes: &[BoundChange],
        conflicts: &mut ConflictPool,
    ) -> bool {
        self.propagate_trailed_tracked((reduced, lp), (lb, ub), changes, conflicts, None)
    }

    pub(super) fn seed_queues_from_changes(
        &mut self,
        reduced: &MipProblem,
        lp: &LpProblem,
        lb: &[f64],
        ub: &[f64],
        changes: &[BoundChange],
        has_gen: bool,
    ) {
        self.rows.clear();
        self.fixed_bin_queue.clear();
        self.bound_change_queue.clear();
        let dedup = changes.len() > 1;
        let stamp = if dedup {
            let n = reduced.vars.len();
            if self.seed_side_stamp.len() < n {
                self.seed_side_stamp.resize(n, [0, 0]);
            }
            self.seed_stamp = self.seed_stamp.wrapping_add(1);
            if self.seed_stamp == 0 {
                self.seed_side_stamp.fill([0, 0]);
                self.seed_stamp = 1;
            }
            self.seed_stamp
        } else {
            0
        };
        for bc in changes {
            let c = bc.col as usize;
            let side = usize::from(bc.is_lower);
            let mut col_seen = false;
            if dedup {
                if self.seed_side_stamp[c][side] == stamp {
                    continue;
                }
                col_seen = self.seed_side_stamp[c][1 - side] == stamp;
                self.seed_side_stamp[c][side] = stamp;
            }
            if !col_seen {
                if reduced.vars[c].var_type == VarType::Binary && (ub[c] - lb[c]).abs() <= BOUND_TOL
                {
                    self.fixed_bin_queue.push_back(c);
                }
                self.enqueue_col_rows(lp, c, None);
            }
            if has_gen {
                self.bound_change_queue.push_back((c, bc.is_lower));
            }
        }
    }

    /// Runs event-driven FBBT + 2-watched conflict propagation seeded by binary literals `[(col, val)]`.
    pub(super) fn propagate_from_literals(
        &mut self,
        reduced: &MipProblem,
        lp: &LpProblem,
        lb: &mut [f64],
        ub: &mut [f64],
        lits: &[(u32, bool)],
        conflicts: &mut ConflictPool,
    ) -> bool {
        self.rows.clear();
        self.fixed_bin_queue.clear();
        self.bound_change_queue.clear();
        let (store, watches) = conflicts.split_mut();
        let has_gen = store.has_gen_clauses();
        for &(col_u32, val) in lits {
            let c = col_u32 as usize;
            let b = if val { 1.0 } else { 0.0 };
            lb[c] = lb[c].max(b);
            ub[c] = ub[c].min(b);
            if lb[c] > ub[c] + BOUND_TOL {
                self.finish_queue();
                return false;
            }
            self.fixed_bin_queue.push_back(c);
            if has_gen {
                self.bound_change_queue.push_back((c, val));
            }
            self.enqueue_col_rows(lp, c, None);
        }
        let mut budget = PropBudget::full(lp.num_rows);
        let ok = self
            .run_queue(
                (reduced, lp),
                (lb, ub),
                (store, watches),
                &mut budget,
                QueueOpts::plain(false),
            )
            .is_feasible();
        self.finish_queue();
        ok
    }

    #[inline]
    fn record_row_tightening(
        &mut self,
        row_idx: usize,
        col: usize,
        is_lower: bool,
        new_and_prev: (f64, f64),
        from_rhs: bool,
    ) {
        self.trail.push(TrailEntry {
            col: col as u32,
            is_lower,
            bound: new_and_prev.0,
            prev_bound: new_and_prev.1,
            decision_level: 0,
            from_cutoff: false,
            reason: TrailReason::Row { row_idx, from_rhs },
        });
    }

    fn propagate_row(
        &mut self,
        model: (&MipProblem, &LpProblem),
        i: usize,
        bounds: (&mut [f64], &mut [f64]),
        has_gen: bool,
        opts: QueueOpts<'_>,
    ) -> ProbePropOutcome {
        let (reduced, lp) = model;
        let (lb, ub) = bounds;
        let start = lp.row_starts[i];
        let end = lp.row_starts[i + 1];
        let act = crate::row_activity::scan::<false>(
            &lp.row_cols[start..end],
            &lp.row_vals[start..end],
            lb,
            ub,
        );
        let crate::row_activity::RowActivity {
            fin_min,
            fin_max,
            inf_min,
            inf_max,
        } = act;

        let lhs = lp.row_lhs[i];
        let rhs = lp.row_rhs[i];
        if inf_min == 0 && fin_min > rhs + FEAS_TOL {
            if opts.record_trail {
                self.trail.conflict = Some(FbbtConflict::RowActivity {
                    row_idx: i,
                    from_rhs: true,
                });
            }
            return ProbePropOutcome::Infeasible;
        }
        if inf_max == 0 && fin_max < lhs - FEAS_TOL {
            if opts.record_trail {
                self.trail.conflict = Some(FbbtConflict::RowActivity {
                    row_idx: i,
                    from_rhs: false,
                });
            }
            return ProbePropOutcome::Infeasible;
        }
        let (check_rhs, check_lhs) =
            row_sides_can_tighten(lhs, rhs, fin_min, fin_max, inf_min, inf_max);
        if !check_rhs && !check_lhs {
            return ProbePropOutcome::Feasible { tightened: false };
        }

        let mut tightened = false;
        for pos in start..end {
            let j = lp.row_cols[pos];
            if ub[j] - lb[j] <= BOUND_TOL {
                continue;
            }
            let a = lp.row_vals[pos];
            if a.abs() <= 1e-9 {
                continue;
            }
            let (nl, nu) = act.derive(
                check_lhs.then_some(lhs),
                check_rhs.then_some(rhs),
                a,
                lb[j],
                ub[j],
            );
            let nl_from_rhs = a < 0.0 && nl > lb[j];
            let nu_from_rhs = a > 0.0 && nu < ub[j];
            match self.apply_row_var_update(
                (reduced, lp),
                (i, j),
                (lb, ub),
                (nl, nu, nl_from_rhs, nu_from_rhs),
                has_gen,
                opts,
            ) {
                ProbePropOutcome::Infeasible => return ProbePropOutcome::Infeasible,
                ProbePropOutcome::Feasible { tightened: t } => tightened |= t,
            }
        }
        ProbePropOutcome::Feasible { tightened }
    }

    fn apply_row_var_update(
        &mut self,
        model: (&MipProblem, &LpProblem),
        row_col: (usize, usize),
        bounds: (&mut [f64], &mut [f64]),
        derived: (f64, f64, bool, bool),
        has_gen: bool,
        opts: QueueOpts<'_>,
    ) -> ProbePropOutcome {
        let (reduced, lp) = model;
        let (i, j) = row_col;
        let (lb, ub) = bounds;
        let (mut nl, mut nu, nl_from_rhs, nu_from_rhs) = derived;
        let record_trail = opts.record_trail;
        if matches!(reduced.vars[j].var_type, VarType::Binary | VarType::Integer) {
            if nl.is_finite() && nl > lb[j] + BOUND_TOL {
                nl = (nl - 1e-7).ceil();
            }
            if nu.is_finite() && nu < ub[j] - BOUND_TOL {
                nu = (nu + 1e-7).floor();
            }
        }
        let imp_l =
            nl.is_finite() && (!lb[j].is_finite() || nl > lb[j] + 1e-7 * (1.0 + lb[j].abs()));
        let imp_u =
            nu.is_finite() && (!ub[j].is_finite() || nu < ub[j] - 1e-7 * (1.0 + ub[j].abs()));
        let eff_l = if imp_l { nl } else { lb[j] };
        let eff_u = if imp_u { nu } else { ub[j] };
        if eff_l > eff_u + BOUND_TOL {
            if record_trail {
                if eff_l > ub[j] + BOUND_TOL {
                    self.trail.conflict = Some(FbbtConflict::RowActivity {
                        row_idx: i,
                        from_rhs: nl_from_rhs,
                    });
                } else if lb[j] > eff_u + BOUND_TOL {
                    self.trail.conflict = Some(FbbtConflict::RowActivity {
                        row_idx: i,
                        from_rhs: nu_from_rhs,
                    });
                } else {
                    let prev = lb[j];
                    lb[j] = eff_l;
                    self.record_row_tightening(i, j, true, (eff_l, prev), nl_from_rhs);
                    self.trail.conflict = Some(FbbtConflict::RowActivity {
                        row_idx: i,
                        from_rhs: nu_from_rhs,
                    });
                }
            }
            return ProbePropOutcome::Infeasible;
        }
        if imp_l {
            let prev = lb[j];
            lb[j] = nl;
            if record_trail {
                self.record_row_tightening(i, j, true, (nl, prev), nl_from_rhs);
            }
            self.record_obj_col_touch(opts.obj_prop, j, true);
            if has_gen {
                self.bound_change_queue.push_back((j, true));
            }
        }
        if imp_u {
            let prev = ub[j];
            ub[j] = nu;
            if record_trail {
                self.record_row_tightening(i, j, false, (nu, prev), nu_from_rhs);
            }
            self.record_obj_col_touch(opts.obj_prop, j, false);
            if has_gen {
                self.bound_change_queue.push_back((j, false));
            }
        }
        let tightened = imp_l || imp_u;
        if tightened {
            if reduced.vars[j].var_type == VarType::Binary && (ub[j] - lb[j]).abs() <= BOUND_TOL {
                self.fixed_bin_queue.push_back(j);
            }
            self.enqueue_col_rows(lp, j, Some(i));
        }
        ProbePropOutcome::Feasible { tightened }
    }

    pub(super) fn run_queue(
        &mut self,
        model: (&MipProblem, &LpProblem),
        bounds: (&mut [f64], &mut [f64]),
        pool: (&ConflictStore, &mut WatchState),
        budget: &mut PropBudget,
        opts: QueueOpts<'_>,
    ) -> ProbePropOutcome {
        let (reduced, lp) = model;
        let (lb, ub) = bounds;
        let (store, watches) = pool;
        let has_gen = store.has_gen_clauses();
        let mut pops = 0usize;
        let mut scanned_work = 0u64;
        let mut tightened = false;
        let mut infeasible = false;
        loop {
            match self.drain_conflict_units((reduced, lp), (lb, ub), (store, watches), opts) {
                ProbePropOutcome::Infeasible => {
                    infeasible = true;
                    break;
                }
                ProbePropOutcome::Feasible { tightened: t } => tightened |= t,
            }
            let Some(i) = self.rows.pop() else {
                break;
            };
            pops += 1;
            if pops > budget.max_pops {
                break;
            }
            let terms = lp.row_starts[i + 1] - lp.row_starts[i];
            let Some(left) = budget.max_terms.checked_sub(terms) else {
                break;
            };
            budget.max_terms = left;
            scanned_work = scanned_work.saturating_add(terms as u64 + 1);
            match self.propagate_row((reduced, lp), i, (lb, ub), has_gen, opts) {
                ProbePropOutcome::Infeasible => {
                    infeasible = true;
                    break;
                }
                ProbePropOutcome::Feasible { tightened: t } => tightened |= t,
            }
        }
        if scanned_work > 0 {
            crate::work::add(scanned_work);
        }
        if infeasible {
            return ProbePropOutcome::Infeasible;
        }
        ProbePropOutcome::Feasible { tightened }
    }
}

#[inline]
fn row_sides_can_tighten(
    lhs: f64,
    rhs: f64,
    fin_min: f64,
    fin_max: f64,
    inf_min: u32,
    inf_max: u32,
) -> (bool, bool) {
    let check_rhs = rhs.is_finite()
        && (inf_min == 1
            || (inf_min == 0 && (inf_max > 0 || fin_max > rhs - 1e-7 * (1.0 + rhs.abs()))));
    let check_lhs = lhs.is_finite()
        && (inf_max == 1
            || (inf_max == 0 && (inf_min > 0 || fin_min < lhs + 1e-7 * (1.0 + lhs.abs()))));
    (check_rhs, check_lhs)
}

impl FbbtWork {
    pub(super) fn apply_bin_unit(
        &mut self,
        lp: &LpProblem,
        store: &ConflictStore,
        bounds: (&mut [f64], &mut [f64]),
        unit: (usize, bool, usize),
        opts: QueueOpts<'_>,
    ) -> bool {
        let (lb, ub) = bounds;
        let (uc, forbid_val, cid) = unit;
        let record_trail = opts.record_trail;
        let (prev, is_lower, new_bnd) = if forbid_val {
            let p = ub[uc];
            ub[uc] = 0.0;
            (p, false, 0.0)
        } else {
            let p = lb[uc];
            lb[uc] = 1.0;
            (p, true, 1.0)
        };
        if lb[uc] > ub[uc] + BOUND_TOL {
            if record_trail {
                if is_lower {
                    lb[uc] = prev;
                } else {
                    ub[uc] = prev;
                }
                self.trail.conflict = Some(FbbtConflict::BinaryClause { cid });
            }
            return false;
        }
        if record_trail {
            self.trail.push(TrailEntry {
                col: uc as u32,
                is_lower,
                bound: new_bnd,
                prev_bound: prev,
                decision_level: 0,
                from_cutoff: false,
                reason: TrailReason::BinaryClause(cid),
            });
        }
        self.record_obj_col_touch(opts.obj_prop, uc, is_lower);
        self.fixed_bin_queue.push_back(uc);
        if store.has_gen_clauses() {
            self.bound_change_queue.push_back((uc, is_lower));
        }
        self.enqueue_col_rows(lp, uc, None);
        true
    }

    fn propagate_long_watches(
        &mut self,
        lp: &LpProblem,
        bounds: (&mut [f64], &mut [f64]),
        pool: (&ConflictStore, &mut WatchState),
        lit: (usize, bool),
        opts: QueueOpts<'_>,
    ) -> ProbePropOutcome {
        let (lb, ub) = bounds;
        let (store, watches) = pool;
        let (c, fixed_val) = lit;
        let slot = usize::from(fixed_val);
        if c >= watches.watches.len() || watches.watches[c][slot].is_empty() {
            return ProbePropOutcome::Feasible { tightened: false };
        }
        let mut wlist = std::mem::take(&mut watches.watches[c][slot]);
        let (mut i, mut j, mut conflict, mut tightened) = (0usize, 0usize, false, false);
        let mut work = 0u64;

        while i < wlist.len() {
            let mut w = wlist[i];
            i += 1;
            work = work.saturating_add(1);
            let (bc, bf) = (w.blocker.0 as usize, w.blocker.1);
            if (bf && ub[bc] < 0.5) || (!bf && lb[bc] > 0.5) {
                wlist[j] = w;
                j += 1;
                continue;
            }
            let cid = w.cid as usize;
            let clause = store.clause(cid);
            let (p0, p1) = watches.watch_pos[cid];
            let (self_is_p0, other_pos) = if clause[p0 as usize] == (c as u32, fixed_val) {
                (true, p1)
            } else {
                (false, p0)
            };
            let other = clause[other_pos as usize];
            let (oc, of) = (other.0 as usize, other.1);
            if (of && ub[oc] < 0.5) || (!of && lb[oc] > 0.5) {
                w.blocker = other;
                wlist[j] = w;
                j += 1;
                continue;
            }
            let other_falsified = (of && lb[oc] > 0.5) || (!of && ub[oc] < 0.5);
            work = work.saturating_add(clause.len() as u64);
            let (sat_pos, repl_pos, unass_other) =
                scan_clause_replacement(clause, (p0, p1), other_falsified, lb, ub);
            if let Some(sk) = sat_pos {
                w.blocker = clause[sk];
                wlist[j] = w;
                j += 1;
                continue;
            }
            if !other_falsified {
                if let Some(rk) = repl_pos {
                    move_long_watch(watches, cid, self_is_p0, rk, other, clause[rk]);
                    continue;
                }
                wlist[j] = w;
                j += 1;
                if !self.apply_bin_unit(lp, store, (lb, ub), (oc, of, cid), opts) {
                    conflict = true;
                    break;
                }
                tightened = true;
            } else if let Some(rk) = repl_pos {
                if unass_other.is_some() {
                    move_long_watch(watches, cid, self_is_p0, rk, other, clause[rk]);
                    continue;
                }
                wlist[j] = w;
                j += 1;
                let (rc, rf) = (clause[rk].0 as usize, clause[rk].1);
                if !self.apply_bin_unit(lp, store, (lb, ub), (rc, rf, cid), opts) {
                    conflict = true;
                    break;
                }
                tightened = true;
            } else {
                wlist[j] = w;
                j += 1;
                if opts.record_trail {
                    self.trail.conflict = Some(FbbtConflict::BinaryClause { cid });
                }
                conflict = true;
                break;
            }
        }
        while i < wlist.len() {
            wlist[j] = wlist[i];
            i += 1;
            j += 1;
        }
        wlist.truncate(j);
        watches.watches[c][slot] = wlist;
        if work > 0 {
            crate::work::add(work);
        }
        if conflict {
            ProbePropOutcome::Infeasible
        } else {
            ProbePropOutcome::Feasible { tightened }
        }
    }

    pub(super) fn drain_conflict_units(
        &mut self,
        model: (&MipProblem, &LpProblem),
        bounds: (&mut [f64], &mut [f64]),
        pool: (&ConflictStore, &mut WatchState),
        opts: QueueOpts<'_>,
    ) -> ProbePropOutcome {
        let (reduced, lp) = model;
        let (store, watches) = pool;
        if store.is_empty() {
            self.fixed_bin_queue.clear();
            self.bound_change_queue.clear();
            return ProbePropOutcome::Feasible { tightened: false };
        }
        let (lb, ub) = bounds;
        let mut tightened = false;
        let mut bin_work = 0u64;
        loop {
            let mut progressed = false;
            while let Some(c) = self.fixed_bin_queue.pop_front() {
                progressed = true;
                bin_work = bin_work.saturating_add(1);
                if lb[c] > ub[c] + BOUND_TOL {
                    crate::work::add(bin_work);
                    return ProbePropOutcome::Infeasible;
                }
                let fixed_val = if lb[c] > 0.5 {
                    true
                } else if ub[c] < 0.5 {
                    false
                } else {
                    continue;
                };
                for bw in store.bin_watches_for(c, fixed_val) {
                    bin_work = bin_work.saturating_add(1);
                    let (oc, of) = (bw.other_col as usize, bw.other_forbid);
                    if (of && ub[oc] < 0.5) || (!of && lb[oc] > 0.5) {
                        continue;
                    }
                    if (of && lb[oc] > 0.5) || (!of && ub[oc] < 0.5) {
                        if opts.record_trail {
                            self.trail.conflict = Some(FbbtConflict::BinaryClause {
                                cid: bw.cid as usize,
                            });
                        }
                        crate::work::add(bin_work);
                        return ProbePropOutcome::Infeasible;
                    }
                    if !self.apply_bin_unit(lp, store, (lb, ub), (oc, of, bw.cid as usize), opts) {
                        crate::work::add(bin_work);
                        return ProbePropOutcome::Infeasible;
                    }
                    tightened = true;
                }
                match self.propagate_long_watches(
                    lp,
                    (lb, ub),
                    (store, watches),
                    (c, fixed_val),
                    opts,
                ) {
                    ProbePropOutcome::Infeasible => {
                        crate::work::add(bin_work);
                        return ProbePropOutcome::Infeasible;
                    }
                    ProbePropOutcome::Feasible { tightened: t } => tightened |= t,
                }
            }
            if !store.has_gen_clauses() || self.bound_change_queue.is_empty() {
                break;
            }
            match self.drain_gen_clauses((reduced, lp), (lb, ub), store, opts) {
                ProbePropOutcome::Infeasible => {
                    if bin_work > 0 {
                        crate::work::add(bin_work);
                    }
                    return ProbePropOutcome::Infeasible;
                }
                ProbePropOutcome::Feasible { tightened: t } => tightened |= t,
            }
            if !progressed && self.fixed_bin_queue.is_empty() {
                break;
            }
        }
        if bin_work > 0 {
            crate::work::add(bin_work);
        }
        ProbePropOutcome::Feasible { tightened }
    }

    fn drain_gen_clauses(
        &mut self,
        model: (&MipProblem, &LpProblem),
        bounds: (&mut [f64], &mut [f64]),
        store: &ConflictStore,
        opts: QueueOpts<'_>,
    ) -> ProbePropOutcome {
        let (lb, ub) = bounds;
        let mut tightened = false;
        let mut gen_work = 0u64;
        while let Some((c, lb_increased)) = self.bound_change_queue.pop_front() {
            for &gid in store.gen_clauses_for(c, lb_increased) {
                let lits = &store.gen_clause(gid).lits;
                gen_work = gen_work.saturating_add(lits.len() as u64 + 1);
                let mut satisfied = false;
                let mut non_falsified = 0usize;
                let mut unit_lit = None;
                for &lit in lits {
                    if lit.is_satisfied(lb, ub) {
                        satisfied = true;
                        break;
                    }
                    if !lit.is_falsified(lb, ub) {
                        non_falsified += 1;
                        unit_lit = Some(lit);
                        if non_falsified > 1 {
                            break;
                        }
                    }
                }
                if satisfied || non_falsified > 1 {
                    continue;
                }
                if non_falsified == 0 {
                    if opts.record_trail {
                        self.trail.conflict = Some(FbbtConflict::GenClause { gid });
                    }
                    crate::work::add(gen_work);
                    return ProbePropOutcome::Infeasible;
                }
                let Some(ul) = unit_lit else {
                    continue;
                };
                match self.apply_gen_unit(model, (lb, ub), (ul, gid), opts) {
                    ProbePropOutcome::Infeasible => {
                        crate::work::add(gen_work);
                        return ProbePropOutcome::Infeasible;
                    }
                    ProbePropOutcome::Feasible { tightened: t } => tightened |= t,
                }
            }
        }
        if gen_work > 0 {
            crate::work::add(gen_work);
        }
        ProbePropOutcome::Feasible { tightened }
    }

    fn apply_gen_unit(
        &mut self,
        model: (&MipProblem, &LpProblem),
        bounds: (&mut [f64], &mut [f64]),
        unit: (BoundDisjLit, usize),
        opts: QueueOpts<'_>,
    ) -> ProbePropOutcome {
        let (reduced, lp) = model;
        let (lb, ub) = bounds;
        let (ul, gid) = unit;
        let record_trail = opts.record_trail;
        let uc = ul.col as usize;
        let is_int = matches!(
            reduced.vars[uc].var_type,
            VarType::Binary | VarType::Integer
        );
        let tightened = if ul.is_lower {
            let nl = if is_int {
                (ul.bound - 1e-7).ceil()
            } else {
                ul.bound
            };
            if nl > ub[uc] + BOUND_TOL {
                if record_trail {
                    self.trail.conflict = Some(FbbtConflict::GenClause { gid });
                }
                return ProbePropOutcome::Infeasible;
            }
            if !lb[uc].is_finite() || nl > lb[uc] + 1e-7 * (1.0 + lb[uc].abs()) {
                let prev = lb[uc];
                lb[uc] = nl;
                if record_trail {
                    self.trail.push(TrailEntry {
                        col: uc as u32,
                        is_lower: true,
                        bound: nl,
                        prev_bound: prev,
                        decision_level: 0,
                        from_cutoff: false,
                        reason: TrailReason::GenClause(gid),
                    });
                }
                true
            } else {
                false
            }
        } else {
            let nu = if is_int {
                (ul.bound + 1e-7).floor()
            } else {
                ul.bound
            };
            if lb[uc] > nu + BOUND_TOL {
                if record_trail {
                    self.trail.conflict = Some(FbbtConflict::GenClause { gid });
                }
                return ProbePropOutcome::Infeasible;
            }
            if !ub[uc].is_finite() || nu < ub[uc] - 1e-7 * (1.0 + ub[uc].abs()) {
                let prev = ub[uc];
                ub[uc] = nu;
                if record_trail {
                    self.trail.push(TrailEntry {
                        col: uc as u32,
                        is_lower: false,
                        bound: nu,
                        prev_bound: prev,
                        decision_level: 0,
                        from_cutoff: false,
                        reason: TrailReason::GenClause(gid),
                    });
                }
                true
            } else {
                false
            }
        };
        if tightened {
            self.record_obj_col_touch(opts.obj_prop, uc, ul.is_lower);
            self.bound_change_queue.push_back((uc, ul.is_lower));
            if reduced.vars[uc].var_type == VarType::Binary && (ub[uc] - lb[uc]).abs() <= BOUND_TOL
            {
                self.fixed_bin_queue.push_back(uc);
            }
            self.enqueue_col_rows(lp, uc, None);
        }
        ProbePropOutcome::Feasible { tightened }
    }
}

fn move_long_watch(
    watches: &mut WatchState,
    cid: usize,
    self_is_p0: bool,
    new_pos: usize,
    other: (u32, bool),
    new_lit: (u32, bool),
) {
    if self_is_p0 {
        watches.watch_pos[cid].0 = new_pos as u8;
    } else {
        watches.watch_pos[cid].1 = new_pos as u8;
    }
    watches.watches[new_lit.0 as usize][usize::from(new_lit.1)].push(WatchEntry {
        cid: cid as u32,
        blocker: other,
    });
}

fn scan_clause_replacement(
    clause: &[(u32, bool)],
    watched: (u8, u8),
    other_falsified: bool,
    lb: &[f64],
    ub: &[f64],
) -> (Option<usize>, Option<usize>, Option<usize>) {
    let (p0, p1) = (watched.0 as usize, watched.1 as usize);
    let mut repl_pos = None;
    let mut unass_other = None;
    for (k, &(lc_u32, lfv)) in clause.iter().enumerate() {
        if k == p0 || k == p1 {
            continue;
        }
        let lc = lc_u32 as usize;
        if (lfv && ub[lc] < 0.5) || (!lfv && lb[lc] > 0.5) {
            return (Some(k), repl_pos, unass_other);
        }
        let is_falsified = (lfv && lb[lc] > 0.5) || (!lfv && ub[lc] < 0.5);
        if !is_falsified {
            if repl_pos.is_none() {
                repl_pos = Some(k);
                if !other_falsified {
                    break;
                }
            } else if unass_other.is_none() {
                unass_other = Some(k);
                break;
            }
        }
    }
    (None, repl_pos, unass_other)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::problem::{ConstraintRow, ObjSense, RowSense, Variable};

    #[test]
    fn probe_exceeding_term_budget_halts_safely_as_feasible() {
        let n = MAX_PROBE_FBBT_TERMS + 2;
        let vars: Vec<Variable> = (0..n)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Integer,
                lb: 0.0,
                ub: 10.0,
                obj: 0.0,
            })
            .collect();
        let all_cols: Vec<ColIdx> = (0..n).map(|j| ColIdx(j as u32)).collect();
        let all_vals = vec![1.0; n];
        let rows = vec![
            ConstraintRow {
                name: "tighten".to_string(),
                sense: RowSense::Ge,
                lhs: 5.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            },
            ConstraintRow {
                name: "oversized_dense".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 100_000.0,
                cols: all_cols,
                vals: all_vals,
            },
        ];
        let mip = MipProblem::new(
            "budget_probe".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        let ref_lb = vec![0.0; n];
        let ref_ub = vec![10.0; n];
        let conflicts = ConflictPool::new(n);
        let mut work = FbbtWork::new(lp.num_rows);

        // First row tightens x1 >= 3; second row exceeds MAX_PROBE_FBBT_TERMS and stops cleanly.
        let mut lb = ref_lb.clone();
        let mut ub = ref_ub.clone();
        ub[0] = 2.0;
        let change = BoundChange {
            col: 0,
            is_lower: false,
            bound: 2.0,
            from_rc_fix: false,
        };
        let out = work.propagate_from_changes_synced(
            (&mip, &lp),
            &mut lb,
            &mut ub,
            (&ref_lb, &ref_ub),
            &[change],
            &conflicts,
        );
        assert_eq!(out, ProbePropOutcome::Feasible { tightened: true });
        assert!((lb[1] - 3.0).abs() < 1e-9);

        // Changing a column that only touches the oversized row halts immediately with tightened=false.
        let mut lb2 = ref_lb.clone();
        let mut ub2 = ref_ub.clone();
        lb2[2] = 5.0;
        let change2 = BoundChange {
            col: 2,
            is_lower: true,
            bound: 5.0,
            from_rc_fix: false,
        };
        let out2 = work.propagate_from_changes_synced(
            (&mip, &lp),
            &mut lb2,
            &mut ub2,
            (&ref_lb, &ref_ub),
            &[change2],
            &conflicts,
        );
        assert_eq!(out2, ProbePropOutcome::Feasible { tightened: false });

        // Subsequent probe on the same FbbtWork still propagates cleanly after early exit.
        let mut lb3 = ref_lb.clone();
        let mut ub3 = ref_ub.clone();
        ub3[0] = 1.0;
        let change3 = BoundChange {
            col: 0,
            is_lower: false,
            bound: 1.0,
            from_rc_fix: false,
        };
        let out3 = work.propagate_from_changes_synced(
            (&mip, &lp),
            &mut lb3,
            &mut ub3,
            (&ref_lb, &ref_ub),
            &[change3],
            &conflicts,
        );
        assert_eq!(out3, ProbePropOutcome::Feasible { tightened: true });
        assert!((lb3[1] - 4.0).abs() < 1e-9);
    }

    #[test]
    fn signed_and_infinite_bound_trails_record_exact_source_side() {
        let var = |name: &str, lb: f64, ub: f64| Variable {
            name: name.to_string(),
            var_type: VarType::Continuous,
            lb,
            ub,
            obj: 0.0,
        };
        let vars = vec![
            var("x0", f64::NEG_INFINITY, f64::INFINITY),
            var("x1", 0.0, 2.0),
            var("x2", 0.0, 10.0),
            var("y0", f64::NEG_INFINITY, f64::INFINITY),
            var("y1", 0.0, 10.0),
        ];
        let rows = vec![
            ConstraintRow {
                name: "r_pos".to_string(),
                sense: RowSense::Le,
                lhs: 2.0,
                rhs: 8.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![2.0, -3.0, 1.0],
            },
            ConstraintRow {
                name: "r_neg".to_string(),
                sense: RowSense::Le,
                lhs: 1.0,
                rhs: 5.0,
                cols: vec![ColIdx(3), ColIdx(4)],
                vals: vec![-2.0, 1.0],
            },
        ];
        let mip = MipProblem::new(
            "source_side".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        let mut lb = vec![f64::NEG_INFINITY, 0.0, 0.0, f64::NEG_INFINITY, 1.0];
        let mut ub = vec![f64::INFINITY, 2.0, 0.0, f64::INFINITY, 1.0];
        let changes = vec![
            BoundChange {
                col: 2,
                is_lower: false,
                bound: 0.0,
                from_rc_fix: false,
            },
            BoundChange {
                col: 4,
                is_lower: true,
                bound: 1.0,
                from_rc_fix: false,
            },
        ];
        let mut conflicts = ConflictPool::new(mip.vars.len());
        let mut work = FbbtWork::new(lp.num_rows);
        work.trail.clear(mip.vars.len());

        assert!(work.propagate_trailed(&mip, &lp, &mut lb, &mut ub, &changes, &mut conflicts));
        assert!((lb[0] - 1.0).abs() < 1e-9);
        assert!((ub[0] - 7.0).abs() < 1e-9);
        assert!((lb[3] - (-2.0)).abs() < 1e-9);
        assert!((ub[3] - 0.0).abs() < 1e-9);

        let find_side = |col: u32, is_lower: bool| {
            work.trail.entries.iter().find_map(|e| {
                (e.col == col && e.is_lower == is_lower)
                    .then_some(e.reason)
                    .and_then(|r| {
                        if let TrailReason::Row { from_rhs, .. } = r {
                            Some(from_rhs)
                        } else {
                            None
                        }
                    })
            })
        };
        assert_eq!(find_side(0, true), Some(false));
        assert_eq!(find_side(0, false), Some(true));
        assert_eq!(find_side(3, true), Some(true));
        assert_eq!(find_side(3, false), Some(false));
    }

    #[test]
    fn should_propagate_row_keeps_original_and_sparse_cuts_but_skips_dense_cuts() {
        let n = MAX_CUT_FBBT_ROW_LEN + 8;
        let vars: Vec<Variable> = (0..n)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 1.0,
            })
            .collect();
        let orig_row = ConstraintRow {
            name: "orig_dense".to_string(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 10.0,
            cols: (0..n).map(|j| ColIdx(j as u32)).collect(),
            vals: vec![1.0; n],
        };
        let mip = MipProblem::new(
            "fbbt_cut_filter".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            vec![orig_row],
        );
        let mut lp = LpProblem::from_mip(&mip, None, None);
        let sparse_cols: Vec<usize> = (0..MAX_CUT_FBBT_ROW_LEN).collect();
        let sparse_vals = vec![1.0; MAX_CUT_FBBT_ROW_LEN];
        let dense_cols: Vec<usize> = (0..n).collect();
        let dense_vals = vec![1.0; n];
        lp.add_rows_batch(&[
            (sparse_cols, sparse_vals, f64::NEG_INFINITY, 5.0),
            (dense_cols, dense_vals, f64::NEG_INFINITY, 5.0),
        ]);
        assert!(
            should_propagate_row(&lp, 0),
            "original dense row must propagate"
        );
        assert!(
            should_propagate_row(&lp, 1),
            "sparse cut row must propagate"
        );
        assert!(
            !should_propagate_row(&lp, 2),
            "dense cut row must be skipped"
        );
    }
}
