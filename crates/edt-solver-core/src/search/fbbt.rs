//! Event-driven dirty-queue FBBT + 2-watched binary & general-integer bound-disjunction
//! unit propagator with optional Achterberg 1-UIP reason-trail recording.

use crate::lp::LpProblem;
use crate::problem::MipProblem;
use crate::row_activity::{
    BoundTighten, DerivedBounds, RowDirtyQueue, TightenMode, is_binary_fixed, scan,
    tighten_var_bound,
};
use crate::search::conflict::{ConflictPool, ConflictStore, WatchEntry, WatchState};
use crate::search::conflict_trail::{
    BoundDisjLit, FbbtConflict, FbbtTrail, TrailEntry, TrailReason,
};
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

#[inline]
fn bin_lit_satisfied(col: usize, forbid_val: bool, lb: &[f64], ub: &[f64]) -> bool {
    if forbid_val {
        ub[col] < 0.5
    } else {
        lb[col] > 0.5
    }
}

#[inline]
fn bin_lit_falsified(col: usize, forbid_val: bool, lb: &[f64], ub: &[f64]) -> bool {
    bin_lit_satisfied(col, !forbid_val, lb, ub)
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

    #[inline]
    pub(super) fn fold(self, tightened: &mut bool) -> bool {
        match self {
            Self::Infeasible => false,
            Self::Feasible { tightened: t } => {
                *tightened |= t;
                true
            }
        }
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
        if self.rows.is_full() {
            return;
        }
        for &r in &lp.col_rows[lp.col_starts[col]..lp.col_starts[col + 1]] {
            if skip_row != Some(r) && should_propagate_row(lp, r) {
                self.rows.push(r);
            }
        }
    }

    pub(super) fn clear_queues(&mut self) {
        self.rows.clear();
        self.fixed_bin_queue.clear();
        self.bound_change_queue.clear();
    }

    pub(super) fn finish_queue(&mut self) {
        self.rows.drain_all();
        self.fixed_bin_queue.clear();
        self.bound_change_queue.clear();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BoundOrigin {
    Normal,
    Cutoff,
}

impl FbbtWork {
    #[inline]
    pub(super) fn push_trail_entry(
        &mut self,
        col: usize,
        is_lower: bool,
        bounds: (f64, f64),
        origin: BoundOrigin,
        reason: TrailReason,
    ) {
        self.trail.push(TrailEntry {
            col: col as u32,
            is_lower,
            bound: bounds.0,
            prev_bound: bounds.1,
            decision_level: 0,
            from_cutoff: matches!(origin, BoundOrigin::Cutoff),
            reason,
        });
    }

    #[inline]
    pub(super) fn record_bound_change(
        &mut self,
        col: usize,
        is_lower: bool,
        bounds: (f64, f64),
        origin: BoundOrigin,
        reason: TrailReason,
        flags: (bool, QueueOpts<'_>),
    ) {
        let (has_gen, opts) = flags;
        if opts.record_trail {
            self.push_trail_entry(col, is_lower, bounds, origin, reason);
        }
        self.record_obj_col_touch(opts.obj_prop, col, is_lower);
        if has_gen {
            self.bound_change_queue.push_back((col, is_lower));
        }
    }

    fn run_full_plain(
        &mut self,
        model: (&MipProblem, &LpProblem),
        bounds: (&mut [f64], &mut [f64]),
        pool: (&ConflictStore, &mut WatchState),
    ) -> bool {
        let mut budget = PropBudget::full(model.1.num_rows);
        let ok = self
            .run_queue(model, bounds, pool, &mut budget, QueueOpts::plain(false))
            .is_feasible();
        self.finish_queue();
        ok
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
        self.clear_queues();
        for i in 0..lp.num_rows {
            if should_propagate_row(lp, i) {
                self.rows.push(i);
            }
        }
        let (store, watches) = conflicts.split_mut();
        if !store.is_empty() {
            for j in 0..reduced.vars.len() {
                if is_binary_fixed(reduced.vars[j].var_type, lb[j], ub[j]) {
                    self.fixed_bin_queue.push_back(j);
                }
            }
        }
        self.run_full_plain((reduced, lp), (lb, ub), (store, watches))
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
        self.clear_queues();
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
                if is_binary_fixed(reduced.vars[c].var_type, lb[c], ub[c]) {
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
        self.clear_queues();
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
        self.run_full_plain((reduced, lp), (lb, ub), (store, watches))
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
        let (start, end) = (lp.row_starts[i], lp.row_starts[i + 1]);
        let act = scan::<false>(&lp.row_cols[start..end], &lp.row_vals[start..end], lb, ub);
        let (lhs, rhs) = (lp.row_lhs[i], lp.row_rhs[i]);
        if let Some(from_rhs) = act.violated_side(lhs, rhs, FEAS_TOL) {
            if opts.record_trail {
                self.trail.conflict = Some(FbbtConflict::RowActivity {
                    row_idx: i,
                    from_rhs,
                });
            }
            return ProbePropOutcome::Infeasible;
        }
        let (check_rhs, check_lhs) = act.sides_can_tighten(lhs, rhs);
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
            let Some(derived) = act.derive_tightened(
                reduced.vars[j].var_type,
                (check_lhs.then_some(lhs), check_rhs.then_some(rhs)),
                a,
                (lb[j], ub[j]),
            ) else {
                continue;
            };
            if !self
                .apply_row_var_update((reduced, lp), (i, j), (lb, ub), (derived, a), has_gen, opts)
                .fold(&mut tightened)
            {
                return ProbePropOutcome::Infeasible;
            }
        }
        ProbePropOutcome::Feasible { tightened }
    }

    fn apply_row_var_update(
        &mut self,
        model: (&MipProblem, &LpProblem),
        row_col: (usize, usize),
        bounds: (&mut [f64], &mut [f64]),
        derived_a: (DerivedBounds, f64),
        has_gen: bool,
        opts: QueueOpts<'_>,
    ) -> ProbePropOutcome {
        let (reduced, lp) = model;
        let (i, j) = row_col;
        let (lb, ub) = bounds;
        let (d, a) = derived_a;
        let (nl_from_rhs, nu_from_rhs) = (a < 0.0, a > 0.0);
        if d.eff_l > d.eff_u + BOUND_TOL {
            if opts.record_trail {
                let from_rhs = if d.eff_l > ub[j] + BOUND_TOL {
                    nl_from_rhs
                } else if lb[j] > d.eff_u + BOUND_TOL {
                    nu_from_rhs
                } else {
                    let prev = lb[j];
                    lb[j] = d.eff_l;
                    self.push_trail_entry(
                        j,
                        true,
                        (d.eff_l, prev),
                        BoundOrigin::Normal,
                        TrailReason::Row {
                            row_idx: i,
                            from_rhs: nl_from_rhs,
                        },
                    );
                    nu_from_rhs
                };
                self.trail.conflict = Some(FbbtConflict::RowActivity {
                    row_idx: i,
                    from_rhs,
                });
            }
            return ProbePropOutcome::Infeasible;
        }
        for (imp, is_lower, new_b, from_rhs) in [
            (d.imp_l, true, d.eff_l, nl_from_rhs),
            (d.imp_u, false, d.eff_u, nu_from_rhs),
        ] {
            if imp {
                let slot = if is_lower { &mut lb[j] } else { &mut ub[j] };
                let prev = *slot;
                *slot = new_b;
                self.record_bound_change(
                    j,
                    is_lower,
                    (new_b, prev),
                    BoundOrigin::Normal,
                    TrailReason::Row {
                        row_idx: i,
                        from_rhs,
                    },
                    (has_gen, opts),
                );
            }
        }
        if is_binary_fixed(reduced.vars[j].var_type, lb[j], ub[j]) {
            self.fixed_bin_queue.push_back(j);
        }
        self.enqueue_col_rows(lp, j, Some(i));
        ProbePropOutcome::Feasible { tightened: true }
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
        let (mut pops, mut scanned_work, mut tightened, mut infeasible) =
            (0usize, 0u64, false, false);
        loop {
            if !self
                .drain_conflict_units((reduced, lp), (lb, ub), (store, watches), opts)
                .fold(&mut tightened)
            {
                infeasible = true;
                break;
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
            if !self
                .propagate_row((reduced, lp), i, (lb, ub), has_gen, opts)
                .fold(&mut tightened)
            {
                infeasible = true;
                break;
            }
        }
        if scanned_work > 0 {
            crate::work::add(scanned_work);
        }
        if infeasible {
            ProbePropOutcome::Infeasible
        } else {
            ProbePropOutcome::Feasible { tightened }
        }
    }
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
        let (is_lower, new_bnd, slot) = if forbid_val {
            (false, 0.0, &mut ub[uc])
        } else {
            (true, 1.0, &mut lb[uc])
        };
        let prev = *slot;
        *slot = new_bnd;
        if lb[uc] > ub[uc] + BOUND_TOL {
            if opts.record_trail {
                if is_lower {
                    lb[uc] = prev;
                } else {
                    ub[uc] = prev;
                }
                self.trail.conflict = Some(FbbtConflict::BinaryClause { cid });
            }
            return false;
        }
        self.record_bound_change(
            uc,
            is_lower,
            (new_bnd, prev),
            BoundOrigin::Normal,
            TrailReason::BinaryClause(cid),
            (store.has_gen_clauses(), opts),
        );
        self.fixed_bin_queue.push_back(uc);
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
        let (mut i, mut j, mut conflict, mut tightened, mut work) =
            (0usize, 0usize, false, false, 0u64);

        while i < wlist.len() {
            let mut w = wlist[i];
            i += 1;
            work = work.saturating_add(1);
            if bin_lit_satisfied(w.blocker.0 as usize, w.blocker.1, lb, ub) {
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
            if bin_lit_satisfied(oc, of, lb, ub) {
                w.blocker = other;
                wlist[j] = w;
                j += 1;
                continue;
            }
            let other_falsified = bin_lit_falsified(oc, of, lb, ub);
            work = work.saturating_add(clause.len() as u64);
            let (sat_pos, repl_pos, unass_other) =
                scan_clause_replacement(clause, (p0, p1), other_falsified, lb, ub);
            if let Some(sk) = sat_pos {
                w.blocker = clause[sk];
                wlist[j] = w;
                j += 1;
                continue;
            }
            if let Some(rk) = repl_pos
                && (!other_falsified || unass_other.is_some())
            {
                move_long_watch(watches, cid, self_is_p0, rk, other, clause[rk]);
                continue;
            }
            wlist[j] = w;
            j += 1;
            let unit_lit = if other_falsified {
                repl_pos.map(|rk| (clause[rk].0 as usize, clause[rk].1))
            } else {
                Some((oc, of))
            };
            if let Some((uc, uf)) = unit_lit {
                if !self.apply_bin_unit(lp, store, (lb, ub), (uc, uf, cid), opts) {
                    conflict = true;
                    break;
                }
                tightened = true;
            } else {
                if opts.record_trail {
                    self.trail.conflict = Some(FbbtConflict::BinaryClause { cid });
                }
                conflict = true;
                break;
            }
        }
        wlist.copy_within(i.., j);
        wlist.truncate(j + (wlist.len() - i));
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
        let (mut tightened, mut infeasible, mut bin_work) = (false, false, 0u64);
        'outer: loop {
            let mut progressed = false;
            while let Some(c) = self.fixed_bin_queue.pop_front() {
                progressed = true;
                bin_work = bin_work.saturating_add(1);
                if lb[c] > ub[c] + BOUND_TOL {
                    infeasible = true;
                    break 'outer;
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
                    if bin_lit_satisfied(oc, of, lb, ub) {
                        continue;
                    }
                    if bin_lit_falsified(oc, of, lb, ub) {
                        if opts.record_trail {
                            self.trail.conflict = Some(FbbtConflict::BinaryClause {
                                cid: bw.cid as usize,
                            });
                        }
                        infeasible = true;
                        break 'outer;
                    }
                    if !self.apply_bin_unit(lp, store, (lb, ub), (oc, of, bw.cid as usize), opts) {
                        infeasible = true;
                        break 'outer;
                    }
                    tightened = true;
                }
                if !self
                    .propagate_long_watches(lp, (lb, ub), (store, watches), (c, fixed_val), opts)
                    .fold(&mut tightened)
                {
                    infeasible = true;
                    break 'outer;
                }
            }
            if !store.has_gen_clauses() || self.bound_change_queue.is_empty() {
                break;
            }
            if !self
                .drain_gen_clauses((reduced, lp), (lb, ub), store, opts)
                .fold(&mut tightened)
            {
                infeasible = true;
                break;
            }
            if !progressed && self.fixed_bin_queue.is_empty() {
                break;
            }
        }
        if bin_work > 0 {
            crate::work::add(bin_work);
        }
        if infeasible {
            ProbePropOutcome::Infeasible
        } else {
            ProbePropOutcome::Feasible { tightened }
        }
    }

    fn drain_gen_clauses(
        &mut self,
        model: (&MipProblem, &LpProblem),
        bounds: (&mut [f64], &mut [f64]),
        store: &ConflictStore,
        opts: QueueOpts<'_>,
    ) -> ProbePropOutcome {
        let (lb, ub) = bounds;
        let (mut tightened, mut infeasible, mut gen_work) = (false, false, 0u64);
        'drain: while let Some((c, lb_increased)) = self.bound_change_queue.pop_front() {
            for &gid in store.gen_clauses_for(c, lb_increased) {
                let lits = &store.gen_clause(gid).lits;
                gen_work = gen_work.saturating_add(lits.len() as u64 + 1);
                let (mut satisfied, mut non_falsified, mut unit_lit) = (false, 0usize, None);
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
                    infeasible = true;
                    break 'drain;
                }
                if let Some(ul) = unit_lit
                    && !self
                        .apply_gen_unit(model, (lb, ub), (ul, gid), opts)
                        .fold(&mut tightened)
                {
                    infeasible = true;
                    break 'drain;
                }
            }
        }
        if gen_work > 0 {
            crate::work::add(gen_work);
        }
        if infeasible {
            ProbePropOutcome::Infeasible
        } else {
            ProbePropOutcome::Feasible { tightened }
        }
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
        let uc = ul.col as usize;
        let var_type = reduced.vars[uc].var_type;
        match tighten_var_bound(
            var_type,
            ul.is_lower,
            ul.bound,
            (&mut lb[uc], &mut ub[uc]),
            TightenMode::Direct,
        ) {
            BoundTighten::Infeasible => {
                if opts.record_trail {
                    self.trail.conflict = Some(FbbtConflict::GenClause { gid });
                }
                ProbePropOutcome::Infeasible
            }
            BoundTighten::Unchanged => ProbePropOutcome::Feasible { tightened: false },
            BoundTighten::Tightened {
                new_bound,
                prev_bound,
            } => {
                self.record_bound_change(
                    uc,
                    ul.is_lower,
                    (new_bound, prev_bound),
                    BoundOrigin::Normal,
                    TrailReason::GenClause(gid),
                    (true, opts),
                );
                if is_binary_fixed(var_type, lb[uc], ub[uc]) {
                    self.fixed_bin_queue.push_back(uc);
                }
                self.enqueue_col_rows(lp, uc, None);
                ProbePropOutcome::Feasible { tightened: true }
            }
        }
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
    let (mut repl_pos, mut unass_other) = (None, None);
    for (k, &(lc_u32, lfv)) in clause.iter().enumerate() {
        if k == p0 || k == p1 {
            continue;
        }
        let lc = lc_u32 as usize;
        if bin_lit_satisfied(lc, lfv, lb, ub) {
            return (Some(k), repl_pos, unass_other);
        }
        if !bin_lit_falsified(lc, lfv, lb, ub) {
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
    use crate::problem::{ConstraintRow, ObjSense, RowSense, VarType, Variable};

    fn propagate_from_changes_synced(
        work: &mut FbbtWork,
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
        work.ext_watches
            .sync_from(store, ref_bounds.0, ref_bounds.1);
        let mut watches = std::mem::replace(&mut work.ext_watches, WatchState::new(0));
        let mut budget = PropBudget::PROBE;
        let out = work.propagate_dirty(
            model,
            (lb, ub),
            changes,
            (store, &mut watches),
            &mut budget,
            QueueOpts::plain(false),
        );
        work.ext_watches = watches;
        out
    }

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

        let mut run_probe = |col: u32, is_lower: bool, bound: f64| {
            let (mut lb, mut ub) = (ref_lb.clone(), ref_ub.clone());
            if is_lower {
                lb[col as usize] = bound;
            } else {
                ub[col as usize] = bound;
            }
            let ch = BoundChange {
                col,
                is_lower,
                bound,
                from_rc_fix: false,
            };
            let out = propagate_from_changes_synced(
                &mut work,
                (&mip, &lp),
                &mut lb,
                &mut ub,
                (&ref_lb, &ref_ub),
                &[ch],
                &conflicts,
            );
            (out, lb)
        };

        // First row tightens x1 >= 3; second row exceeds MAX_PROBE_FBBT_TERMS and stops cleanly.
        let (out, lb) = run_probe(0, false, 2.0);
        assert_eq!(out, ProbePropOutcome::Feasible { tightened: true });
        assert!((lb[1] - 3.0).abs() < 1e-9);

        // Changing a column that only touches the oversized row halts immediately with tightened=false.
        let (out2, _) = run_probe(2, true, 5.0);
        assert_eq!(out2, ProbePropOutcome::Feasible { tightened: false });

        // Subsequent probe on the same FbbtWork still propagates cleanly after early exit.
        let (out3, lb3) = run_probe(0, false, 1.0);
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
