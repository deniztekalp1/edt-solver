//! Event-driven dirty-queue FBBT + conflict-clause unit propagator for B&B nodes.

use crate::lp::LpProblem;
use crate::problem::{MipProblem, VarType};
use crate::search::conflict::ConflictPool;
use crate::search::types::BoundChange;
use crate::search::{BOUND_TOL, FEAS_TOL};
use std::collections::VecDeque;

/// Reusable event-driven dirty-queue FBBT + conflict clause unit propagator.
pub(super) struct FbbtWork {
    queue: VecDeque<usize>,
    in_queue: Vec<bool>,
    fixed_bin_queue: VecDeque<usize>,
}

impl FbbtWork {
    pub(super) fn new(num_rows: usize) -> Self {
        Self {
            queue: VecDeque::with_capacity(num_rows.min(256)),
            in_queue: vec![false; num_rows],
            fixed_bin_queue: VecDeque::with_capacity(64),
        }
    }

    pub(super) fn resize(&mut self, num_rows: usize) {
        self.queue.clear();
        self.fixed_bin_queue.clear();
        self.in_queue.resize(num_rows, false);
        self.in_queue.fill(false);
    }

    fn enqueue_col_rows(&mut self, lp: &LpProblem, col: usize, skip_row: Option<usize>) {
        for &r in &lp.col_rows[lp.col_starts[col]..lp.col_starts[col + 1]] {
            if skip_row != Some(r) && !self.in_queue[r] {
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
    }

    /// Runs event-driven FBBT seeded by all rows (used at root after reduced-cost fixing).
    pub(super) fn propagate_all(
        &mut self,
        reduced: &MipProblem,
        lp: &LpProblem,
        lb: &mut [f64],
        ub: &mut [f64],
    ) -> bool {
        self.queue.clear();
        self.fixed_bin_queue.clear();
        self.in_queue.fill(false);
        for i in 0..lp.num_rows {
            self.queue.push_back(i);
            self.in_queue[i] = true;
        }
        let empty = ConflictPool::new(0);
        let ok = self.run_queue(reduced, lp, lb, ub, &empty, (lp.num_rows * 2).max(64));
        self.finish_queue();
        ok
    }

    /// Runs event-driven FBBT + conflict unit propagation seeded by `changes`.
    pub(super) fn propagate_from_changes(
        &mut self,
        reduced: &MipProblem,
        lp: &LpProblem,
        lb: &mut [f64],
        ub: &mut [f64],
        changes: &[BoundChange],
        conflicts: &ConflictPool,
    ) -> bool {
        if changes.is_empty() {
            return true;
        }
        self.queue.clear();
        self.fixed_bin_queue.clear();
        for bc in changes {
            let c = bc.col as usize;
            if reduced.vars[c].var_type == VarType::Binary && (ub[c] - lb[c]).abs() <= BOUND_TOL {
                self.fixed_bin_queue.push_back(c);
            }
            self.enqueue_col_rows(lp, c, None);
        }
        let ok = self.run_queue(reduced, lp, lb, ub, conflicts, (lp.num_rows * 2).max(64));
        self.finish_queue();
        ok
    }

    /// Runs event-driven FBBT + conflict unit propagation seeded by binary literals `[(col, val)]`.
    pub(super) fn propagate_from_literals(
        &mut self,
        reduced: &MipProblem,
        lp: &LpProblem,
        lb: &mut [f64],
        ub: &mut [f64],
        lits: &[(u32, bool)],
        conflicts: &ConflictPool,
    ) -> bool {
        self.queue.clear();
        self.fixed_bin_queue.clear();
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
            self.enqueue_col_rows(lp, c, None);
        }
        let ok = self.run_queue(reduced, lp, lb, ub, conflicts, (lp.num_rows * 2).max(64));
        self.finish_queue();
        ok
    }

    fn drain_conflict_units(
        &mut self,
        lp: &LpProblem,
        lb: &mut [f64],
        ub: &mut [f64],
        conflicts: &ConflictPool,
    ) -> bool {
        if conflicts.is_empty() {
            self.fixed_bin_queue.clear();
            return true;
        }
        while let Some(c) = self.fixed_bin_queue.pop_front() {
            if lb[c] > ub[c] + BOUND_TOL {
                return false;
            }
            let fixed_val = if lb[c] > 0.5 {
                true
            } else if ub[c] < 0.5 {
                false
            } else {
                continue;
            };
            for &cid in conflicts.clauses_for_lit(c, fixed_val) {
                let clause = conflicts.clause(cid);
                if clause.is_empty() {
                    continue;
                }
                let mut satisfied = false;
                let mut unassigned_cnt = 0usize;
                let mut unit_lit = (0usize, false);

                for &(lc_u32, forbid_val) in clause {
                    let lc = lc_u32 as usize;
                    let is_one = lb[lc] > 0.5;
                    let is_zero = ub[lc] < 0.5;
                    if (forbid_val && is_zero) || (!forbid_val && is_one) {
                        satisfied = true;
                        break;
                    }
                    if !is_one && !is_zero {
                        unassigned_cnt += 1;
                        unit_lit = (lc, forbid_val);
                        if unassigned_cnt > 1 {
                            break;
                        }
                    }
                }
                if satisfied || unassigned_cnt > 1 {
                    continue;
                }
                if unassigned_cnt == 0 {
                    return false;
                }
                let (uc, forbid_val) = unit_lit;
                if forbid_val {
                    ub[uc] = 0.0;
                } else {
                    lb[uc] = 1.0;
                }
                if lb[uc] > ub[uc] + BOUND_TOL {
                    return false;
                }
                self.fixed_bin_queue.push_back(uc);
                self.enqueue_col_rows(lp, uc, None);
            }
        }
        true
    }

    fn propagate_row(
        &mut self,
        reduced: &MipProblem,
        lp: &LpProblem,
        i: usize,
        lb: &mut [f64],
        ub: &mut [f64],
    ) -> bool {
        let start = lp.row_starts[i];
        let end = lp.row_starts[i + 1];
        let (mut fin_min, mut fin_max) = (0.0_f64, 0.0_f64);
        let (mut inf_min, mut inf_max) = (0u32, 0u32);

        for pos in start..end {
            let j = lp.row_cols[pos];
            let a = lp.row_vals[pos];
            let (tmin, tmax) = if a > 0.0 {
                (a * lb[j], a * ub[j])
            } else {
                (a * ub[j], a * lb[j])
            };
            if tmin.is_finite() {
                fin_min += tmin;
            } else {
                inf_min += 1;
            }
            if tmax.is_finite() {
                fin_max += tmax;
            } else {
                inf_max += 1;
            }
        }

        let lhs = lp.row_lhs[i];
        let rhs = lp.row_rhs[i];
        if (inf_min == 0 && fin_min > rhs + FEAS_TOL) || (inf_max == 0 && fin_max < lhs - FEAS_TOL)
        {
            return false;
        }
        if inf_min > 1 && inf_max > 1 {
            return true;
        }

        for pos in start..end {
            let j = lp.row_cols[pos];
            let a = lp.row_vals[pos];
            if a.abs() <= 1e-9 {
                continue;
            }
            let (mut nl, mut nu) = (lb[j], ub[j]);
            if rhs.is_finite()
                && let Some(mwo) = activity_without(
                    fin_min,
                    inf_min,
                    if a > 0.0 { a * lb[j] } else { a * ub[j] },
                )
            {
                let b = (rhs - mwo) / a;
                if b.is_finite() && b.abs() <= 1e14 {
                    if a > 0.0 {
                        nu = nu.min(b);
                    } else {
                        nl = nl.max(b);
                    }
                }
            }
            if lhs.is_finite()
                && let Some(mwo) = activity_without(
                    fin_max,
                    inf_max,
                    if a > 0.0 { a * ub[j] } else { a * lb[j] },
                )
            {
                let b = (lhs - mwo) / a;
                if b.is_finite() && b.abs() <= 1e14 {
                    if a > 0.0 {
                        nl = nl.max(b);
                    } else {
                        nu = nu.min(b);
                    }
                }
            }
            if matches!(reduced.vars[j].var_type, VarType::Binary | VarType::Integer) {
                if nl.is_finite() && nl > lb[j] + BOUND_TOL {
                    nl = (nl - 1e-7).ceil();
                }
                if nu.is_finite() && nu < ub[j] - BOUND_TOL {
                    nu = (nu + 1e-7).floor();
                }
            }
            let mut tightened = false;
            if nl.is_finite() && (!lb[j].is_finite() || nl > lb[j] + 1e-7 * (1.0 + lb[j].abs())) {
                lb[j] = nl;
                tightened = true;
            }
            if nu.is_finite() && (!ub[j].is_finite() || nu < ub[j] - 1e-7 * (1.0 + ub[j].abs())) {
                ub[j] = nu;
                tightened = true;
            }
            if lb[j] > ub[j] + BOUND_TOL {
                return false;
            }
            if tightened {
                if reduced.vars[j].var_type == VarType::Binary && (ub[j] - lb[j]).abs() <= BOUND_TOL
                {
                    self.fixed_bin_queue.push_back(j);
                }
                self.enqueue_col_rows(lp, j, Some(i));
            }
        }
        true
    }

    fn run_queue(
        &mut self,
        reduced: &MipProblem,
        lp: &LpProblem,
        lb: &mut [f64],
        ub: &mut [f64],
        conflicts: &ConflictPool,
        max_pops: usize,
    ) -> bool {
        let mut pops = 0usize;
        loop {
            if !self.drain_conflict_units(lp, lb, ub, conflicts) {
                return false;
            }
            let Some(i) = self.queue.pop_front() else {
                break;
            };
            self.in_queue[i] = false;
            pops += 1;
            if pops > max_pops {
                break;
            }
            if !self.propagate_row(reduced, lp, i, lb, ub) {
                return false;
            }
        }
        true
    }
}

#[inline]
fn activity_without(fin_sum: f64, inf_cnt: u32, term: f64) -> Option<f64> {
    if term.is_finite() {
        (inf_cnt == 0).then_some(fin_sum - term)
    } else {
        (inf_cnt == 1).then_some(fin_sum)
    }
}
