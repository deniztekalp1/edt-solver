//! Event-driven dirty-queue FBBT + 2-watched binary & general-integer bound-disjunction
//! unit propagator with optional Achterberg 1-UIP reason-trail recording.

use crate::lp::LpProblem;
use crate::problem::{MipProblem, VarType};
use crate::search::conflict::{ConflictPool, ConflictStore, WatchState};
use crate::search::conflict_trail::{FbbtConflict, FbbtTrail, TrailEntry, TrailReason};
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

    #[inline]
    pub(super) const fn tightened(self) -> bool {
        matches!(self, Self::Feasible { tightened: true })
    }
}

#[derive(Clone, Copy)]
struct PropBudget {
    max_pops: usize,
    max_terms: usize,
}

impl PropBudget {
    const PROBE: Self = Self {
        max_pops: MAX_PROBE_FBBT_POPS,
        max_terms: MAX_PROBE_FBBT_TERMS,
    };

    #[inline]
    fn full(num_rows: usize) -> Self {
        Self {
            max_pops: (num_rows * 2).max(64),
            max_terms: usize::MAX,
        }
    }
}

/// Reusable event-driven dirty-queue FBBT + conflict clause unit propagator.
pub(super) struct FbbtWork {
    queue: VecDeque<usize>,
    in_queue: Vec<bool>,
    pub(super) fixed_bin_queue: VecDeque<usize>,
    pub(super) bound_change_queue: VecDeque<(usize, bool)>,
    ext_watches: WatchState,
    pub(super) trail: FbbtTrail,
}

impl FbbtWork {
    pub(super) fn new(num_rows: usize) -> Self {
        Self {
            queue: VecDeque::with_capacity(num_rows.min(256)),
            in_queue: vec![false; num_rows],
            fixed_bin_queue: VecDeque::with_capacity(64),
            bound_change_queue: VecDeque::with_capacity(64),
            ext_watches: WatchState::new(0),
            trail: FbbtTrail::new(0),
        }
    }

    pub(super) fn resize(&mut self, num_rows: usize) {
        self.queue.clear();
        self.fixed_bin_queue.clear();
        self.bound_change_queue.clear();
        self.in_queue.resize(num_rows, false);
        self.in_queue.fill(false);
    }

    pub(super) fn enqueue_col_rows(&mut self, lp: &LpProblem, col: usize, skip_row: Option<usize>) {
        for &r in &lp.col_rows[lp.col_starts[col]..lp.col_starts[col + 1]] {
            if skip_row != Some(r) && !self.in_queue[r] && should_propagate_row(lp, r) {
                self.in_queue[r] = true;
                self.queue.push_back(r);
            }
        }
    }

    fn finish_queue(&mut self) {
        while let Some(r) = self.queue.pop_front() {
            self.in_queue[r] = false;
        }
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
        self.queue.clear();
        self.fixed_bin_queue.clear();
        self.bound_change_queue.clear();
        self.in_queue.fill(false);
        for i in 0..lp.num_rows {
            if should_propagate_row(lp, i) {
                self.queue.push_back(i);
                self.in_queue[i] = true;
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
        let ok = self
            .run_queue(
                reduced,
                lp,
                (lb, ub),
                (store, watches),
                PropBudget::full(lp.num_rows),
                false,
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

    /// Runs event-driven FBBT + 2-watched conflict propagation using an internal synced `WatchState`
    /// (used by immutable `&ConflictPool` callers such as strong branching without mutating the pool).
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
        let out = self.propagate_dirty(
            model.0,
            model.1,
            (lb, ub),
            changes,
            (store, &mut watches),
            PropBudget::PROBE,
        );
        self.ext_watches = watches;
        out
    }

    /// Runs event-driven FBBT + 2-watched conflict propagation using an external `WatchState`
    /// (used by parallel workers and strong branching without mutating `ConflictPool`).
    pub(super) fn propagate_from_changes_readonly(
        &mut self,
        reduced: &MipProblem,
        lp: &LpProblem,
        bounds: (&mut [f64], &mut [f64]),
        changes: &[BoundChange],
        pool: (&ConflictStore, &mut WatchState),
    ) -> bool {
        self.propagate_dirty(
            reduced,
            lp,
            bounds,
            changes,
            pool,
            PropBudget::full(lp.num_rows),
        )
        .is_feasible()
    }

    fn propagate_dirty(
        &mut self,
        reduced: &MipProblem,
        lp: &LpProblem,
        bounds: (&mut [f64], &mut [f64]),
        changes: &[BoundChange],
        pool: (&ConflictStore, &mut WatchState),
        budget: PropBudget,
    ) -> ProbePropOutcome {
        if changes.is_empty() {
            return ProbePropOutcome::Feasible { tightened: false };
        }
        let (lb, ub) = bounds;
        let (store, watches) = pool;
        self.seed_queues_from_changes(reduced, lp, lb, ub, changes, store.has_gen_clauses());
        let out = self.run_queue(reduced, lp, (lb, ub), (store, watches), budget, false);
        self.finish_queue();
        out
    }

    /// Runs event-driven FBBT + 2-watched conflict propagation while recording a reason trail
    /// in `self.trail` (decision entries must already be populated by `apply_node_bounds_trailed`).
    pub(super) fn propagate_trailed(
        &mut self,
        reduced: &MipProblem,
        lp: &LpProblem,
        lb: &mut [f64],
        ub: &mut [f64],
        changes: &[BoundChange],
        conflicts: &mut ConflictPool,
    ) -> bool {
        if changes.is_empty() {
            return true;
        }
        let (store, watches) = conflicts.split_mut();
        self.seed_queues_from_changes(reduced, lp, lb, ub, changes, store.has_gen_clauses());
        let ok = self
            .run_queue(
                reduced,
                lp,
                (lb, ub),
                (store, watches),
                PropBudget::full(lp.num_rows),
                true,
            )
            .is_feasible();
        self.finish_queue();
        ok
    }

    fn seed_queues_from_changes(
        &mut self,
        reduced: &MipProblem,
        lp: &LpProblem,
        lb: &[f64],
        ub: &[f64],
        changes: &[BoundChange],
        has_gen: bool,
    ) {
        self.queue.clear();
        self.fixed_bin_queue.clear();
        self.bound_change_queue.clear();
        for bc in changes {
            let c = bc.col as usize;
            if reduced.vars[c].var_type == VarType::Binary && (ub[c] - lb[c]).abs() <= BOUND_TOL {
                self.fixed_bin_queue.push_back(c);
            }
            if has_gen {
                self.bound_change_queue.push_back((c, bc.is_lower));
            }
            self.enqueue_col_rows(lp, c, None);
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
        self.queue.clear();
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
        let ok = self
            .run_queue(
                reduced,
                lp,
                (lb, ub),
                (store, watches),
                PropBudget::full(lp.num_rows),
                false,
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
        reduced: &MipProblem,
        lp: &LpProblem,
        i: usize,
        bounds: (&mut [f64], &mut [f64]),
        has_gen: bool,
        record_trail: bool,
    ) -> ProbePropOutcome {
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
            if record_trail {
                self.trail.conflict = Some(FbbtConflict::RowActivity {
                    row_idx: i,
                    from_rhs: true,
                });
            }
            return ProbePropOutcome::Infeasible;
        }
        if inf_max == 0 && fin_max < lhs - FEAS_TOL {
            if record_trail {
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
                reduced,
                lp,
                (i, j),
                (lb, ub),
                (nl, nu, nl_from_rhs, nu_from_rhs),
                (has_gen, record_trail),
            ) {
                ProbePropOutcome::Infeasible => return ProbePropOutcome::Infeasible,
                ProbePropOutcome::Feasible { tightened: t } => tightened |= t,
            }
        }
        ProbePropOutcome::Feasible { tightened }
    }

    fn apply_row_var_update(
        &mut self,
        reduced: &MipProblem,
        lp: &LpProblem,
        row_col: (usize, usize),
        bounds: (&mut [f64], &mut [f64]),
        derived: (f64, f64, bool, bool),
        flags: (bool, bool),
    ) -> ProbePropOutcome {
        let (i, j) = row_col;
        let (lb, ub) = bounds;
        let (mut nl, mut nu, nl_from_rhs, nu_from_rhs) = derived;
        let (has_gen, record_trail) = flags;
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

    fn run_queue(
        &mut self,
        reduced: &MipProblem,
        lp: &LpProblem,
        bounds: (&mut [f64], &mut [f64]),
        pool: (&ConflictStore, &mut WatchState),
        budget: PropBudget,
        record_trail: bool,
    ) -> ProbePropOutcome {
        let (lb, ub) = bounds;
        let (store, watches) = pool;
        let has_gen = store.has_gen_clauses();
        let mut pops = 0usize;
        let mut terms_left = budget.max_terms;
        let mut scanned_work = 0u64;
        let mut tightened = false;
        let mut infeasible = false;
        loop {
            match self.drain_conflict_units(reduced, lp, (lb, ub), (store, watches), record_trail) {
                ProbePropOutcome::Infeasible => {
                    infeasible = true;
                    break;
                }
                ProbePropOutcome::Feasible { tightened: t } => tightened |= t,
            }
            let Some(i) = self.queue.pop_front() else {
                break;
            };
            self.in_queue[i] = false;
            pops += 1;
            if pops > budget.max_pops {
                break;
            }
            let terms = lp.row_starts[i + 1] - lp.row_starts[i];
            let Some(left) = terms_left.checked_sub(terms) else {
                break;
            };
            terms_left = left;
            scanned_work = scanned_work.saturating_add(terms as u64 + 1);
            match self.propagate_row(reduced, lp, i, (lb, ub), has_gen, record_trail) {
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
                    .and_then(|r| match r {
                        TrailReason::Row { from_rhs, .. } => Some(from_rhs),
                        _ => None,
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
