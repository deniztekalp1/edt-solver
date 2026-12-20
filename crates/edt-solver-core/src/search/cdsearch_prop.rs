//! Core trail, 2-watched-literal clause store, and linear-row bound propagation for `cdsearch`.

use crate::lp::LpProblem;
use std::collections::VecDeque;

pub(super) const FEAS_TOL: f64 = 1e-6;
pub(super) const MAX_PROP_ROW_LEN: usize = 2_048;

pub(super) struct RowIndexData {
    pub(super) col_rows: Vec<Vec<(u32, bool)>>,
    pub(super) row_has_lhs: Vec<bool>,
    pub(super) row_has_rhs: Vec<bool>,
    pub(super) row_prop_ok: Vec<bool>,
    pub(super) up_locks: Vec<u32>,
    pub(super) dn_locks: Vec<u32>,
}

pub(super) fn build_row_index(lp: &LpProblem, is_discrete: &[bool]) -> RowIndexData {
    let (num_cols, num_rows) = (lp.num_cols, lp.num_rows);
    let mut col_rows: Vec<Vec<(u32, bool)>> = vec![Vec::new(); num_cols];
    let mut row_has_lhs = vec![false; num_rows];
    let mut row_has_rhs = vec![false; num_rows];
    let mut row_prop_ok = vec![false; num_rows];
    let mut up_locks = vec![0u32; num_cols];
    let mut dn_locks = vec![0u32; num_cols];

    for row in 0..num_rows {
        let (start, end) = (lp.row_starts[row], lp.row_starts[row + 1]);
        let len = end - start;
        if len == 0 || len > MAX_PROP_ROW_LEN {
            continue;
        }
        let mut min_finite = lp.row_rhs[row].is_finite();
        let mut max_finite = lp.row_lhs[row].is_finite();
        for pos in start..end {
            let col = lp.row_cols[pos];
            let coeff = lp.row_vals[pos];
            if coeff == 0.0 || is_discrete[col] {
                continue;
            }
            if coeff > 0.0 {
                min_finite &= lp.col_lb[col].is_finite();
                max_finite &= lp.col_ub[col].is_finite();
            } else {
                min_finite &= lp.col_ub[col].is_finite();
                max_finite &= lp.col_lb[col].is_finite();
            }
        }
        if !min_finite && !max_finite {
            continue;
        }
        let has_lhs = max_finite;
        let has_rhs = min_finite;
        row_has_lhs[row] = has_lhs;
        row_has_rhs[row] = has_rhs;
        row_prop_ok[row] = true;
        for pos in start..end {
            let col = lp.row_cols[pos];
            let coeff = lp.row_vals[pos];
            if coeff.abs() <= 1e-12 {
                continue;
            }
            if is_discrete[col] {
                col_rows[col].push((row as u32, coeff > 0.0));
            }
            if (has_rhs && coeff > 0.0) || (has_lhs && coeff < 0.0) {
                up_locks[col] = up_locks[col].saturating_add(1);
            }
            if (has_rhs && coeff < 0.0) || (has_lhs && coeff > 0.0) {
                dn_locks[col] = dn_locks[col].saturating_add(1);
            }
        }
    }
    RowIndexData {
        col_rows,
        row_has_lhs,
        row_has_rhs,
        row_prop_ok,
        up_locks,
        dn_locks,
    }
}

pub(super) fn seed_init_conflicts(
    solver: &mut CdSolver<'_>,
    init_conflicts: &[(usize, bool, usize, bool)],
) {
    for idx in 0..solver.discrete_cols.len() {
        let col = solver.discrete_cols[idx];
        solver.heap_insert(col);
    }
    let num_cols = solver.num_cols;
    for &(c0, v0, c1, v1) in init_conflicts {
        if c0 < num_cols
            && c1 < num_cols
            && c0 != c1
            && solver.is_discrete[c0]
            && solver.is_discrete[c1]
        {
            let l0 = BoundLit {
                col: c0 as u32,
                is_lower: !v0,
                bound: i64::from(!v0),
            };
            let l1 = BoundLit {
                col: c1 as u32,
                is_lower: !v1,
                bound: i64::from(!v1),
            };
            solver.add_clause(vec![l0, l1]);
        }
    }
    solver.init_clause_count = solver.clauses.len();
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct BoundLit {
    pub(super) col: u32,
    pub(super) is_lower: bool,
    pub(super) bound: i64,
}

impl BoundLit {
    #[inline]
    pub(super) const fn negate(self) -> Self {
        if self.is_lower {
            Self {
                col: self.col,
                is_lower: false,
                bound: self.bound - 1,
            }
        } else {
            Self {
                col: self.col,
                is_lower: true,
                bound: self.bound + 1,
            }
        }
    }

    #[inline]
    pub(super) const fn watch_idx(self) -> usize {
        ((self.col as usize) << 1) | (self.is_lower as usize)
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum Reason {
    Decision,
    Row(u32, bool),
    Clause(u32),
}

#[derive(Debug, Clone, Copy)]
pub(super) struct TrailEntry {
    pub(super) col: u32,
    pub(super) is_lower: bool,
    pub(super) new_bound: i64,
    pub(super) old_bound: i64,
    pub(super) level: u32,
    pub(super) reason: Reason,
}

#[derive(Debug, Clone, Copy)]
pub(super) enum Conflict {
    Row(usize, bool),
    Clause(usize),
}

pub(super) struct CdSolver<'a> {
    pub(super) lp: &'a LpProblem,
    pub(super) num_cols: usize,
    pub(super) num_rows: usize,
    pub(super) is_discrete: Vec<bool>,
    pub(super) discrete_cols: Vec<usize>,
    pub(super) has_continuous: bool,
    pub(super) global_lb: Vec<i64>,
    pub(super) global_ub: Vec<i64>,
    pub(super) cur_lb: Vec<i64>,
    pub(super) cur_ub: Vec<i64>,
    pub(super) lb_level: Vec<u32>,
    pub(super) ub_level: Vec<u32>,
    pub(super) col_rows: Vec<Vec<(u32, bool)>>,
    pub(super) row_has_lhs: Vec<bool>,
    pub(super) row_has_rhs: Vec<bool>,
    pub(super) row_prop_ok: Vec<bool>,
    pub(super) clauses: Vec<Vec<BoundLit>>,
    pub(super) init_clause_count: usize,
    pub(super) watches: Vec<Vec<u32>>,
    pub(super) trail: Vec<TrailEntry>,
    pub(super) level_starts: Vec<usize>,
    pub(super) row_queue: VecDeque<usize>,
    pub(super) in_row_queue: Vec<bool>,
    pub(super) watch_queue: VecDeque<(usize, bool)>,
    pub(super) activity: Vec<f64>,
    pub(super) heap: Vec<usize>,
    pub(super) heap_pos: Vec<usize>,
    pub(super) var_inc: f64,
    pub(super) saved_phase: Vec<i8>,
    pub(super) pref_upper: Vec<bool>,
    pub(super) seen_stamp: Vec<u32>,
    pub(super) cur_stamp: u32,
    pub(super) work_used: u64,
    pub(super) work_cap: u64,
    pub(super) rng: u64,
}

impl CdSolver<'_> {
    #[inline]
    fn heap_gt(&self, a: usize, b: usize) -> bool {
        let ord = self.activity[a].total_cmp(&self.activity[b]);
        ord.is_gt() || (ord.is_eq() && a < b)
    }

    pub(super) fn heap_sift_up(&mut self, mut pos: usize) {
        let col = self.heap[pos];
        while pos > 0 {
            let parent = (pos - 1) >> 1;
            let pcol = self.heap[parent];
            if !self.heap_gt(col, pcol) {
                break;
            }
            self.heap[pos] = pcol;
            self.heap_pos[pcol] = pos;
            pos = parent;
        }
        self.heap[pos] = col;
        self.heap_pos[col] = pos;
    }

    fn heap_sift_down(&mut self, mut pos: usize) {
        let len = self.heap.len();
        let col = self.heap[pos];
        loop {
            let left = (pos << 1) + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let best = if right < len && self.heap_gt(self.heap[right], self.heap[left]) {
                right
            } else {
                left
            };
            let bcol = self.heap[best];
            if !self.heap_gt(bcol, col) {
                break;
            }
            self.heap[pos] = bcol;
            self.heap_pos[bcol] = pos;
            pos = best;
        }
        self.heap[pos] = col;
        self.heap_pos[col] = pos;
    }

    pub(super) fn heap_insert(&mut self, col: usize) {
        if self.heap_pos[col] != usize::MAX {
            return;
        }
        let pos = self.heap.len();
        self.heap.push(col);
        self.heap_pos[col] = pos;
        self.heap_sift_up(pos);
    }

    pub(super) fn heap_pop_max(&mut self) -> Option<usize> {
        let top = *self.heap.first()?;
        self.heap_pos[top] = usize::MAX;
        let last = self.heap.pop()?;
        if !self.heap.is_empty() {
            self.heap[0] = last;
            self.heap_pos[last] = 0;
            self.heap_sift_down(0);
        }
        Some(top)
    }

    #[inline]
    pub(super) fn cur_level(&self) -> u32 {
        self.level_starts.len() as u32
    }

    #[inline]
    pub(super) fn lit_is_true(&self, lit: BoundLit) -> bool {
        let col = lit.col as usize;
        if lit.is_lower {
            self.cur_lb[col] >= lit.bound
        } else {
            self.cur_ub[col] <= lit.bound
        }
    }

    #[inline]
    pub(super) fn lit_is_false(&self, lit: BoundLit) -> bool {
        let col = lit.col as usize;
        if lit.is_lower {
            self.cur_ub[col] < lit.bound
        } else {
            self.cur_lb[col] > lit.bound
        }
    }

    pub(super) fn add_clause(&mut self, lits: Vec<BoundLit>) -> usize {
        let cid = self.clauses.len();
        if lits.len() >= 2 {
            self.watches[lits[0].watch_idx()].push(cid as u32);
            self.watches[lits[1].watch_idx()].push(cid as u32);
        }
        self.clauses.push(lits);
        cid
    }

    pub(super) fn enqueue_bound(&mut self, lit: BoundLit, reason: Reason) -> bool {
        let col = lit.col as usize;
        if lit.is_lower {
            if lit.bound > self.cur_ub[col] {
                return false;
            }
            if lit.bound <= self.cur_lb[col] {
                return true;
            }
            let old = self.cur_lb[col];
            self.cur_lb[col] = lit.bound;
            self.lb_level[col] = self.cur_level();
            self.trail.push(TrailEntry {
                col: lit.col,
                is_lower: true,
                new_bound: lit.bound,
                old_bound: old,
                level: self.cur_level(),
                reason,
            });
            self.watch_queue.push_back((col, false));
            self.enqueue_rows_for_col(col, true, false);
        } else {
            if lit.bound < self.cur_lb[col] {
                return false;
            }
            if lit.bound >= self.cur_ub[col] {
                return true;
            }
            let old = self.cur_ub[col];
            self.cur_ub[col] = lit.bound;
            self.ub_level[col] = self.cur_level();
            self.trail.push(TrailEntry {
                col: lit.col,
                is_lower: false,
                new_bound: lit.bound,
                old_bound: old,
                level: self.cur_level(),
                reason,
            });
            self.watch_queue.push_back((col, true));
            self.enqueue_rows_for_col(col, false, true);
        }
        true
    }

    fn enqueue_rows_for_col(&mut self, col: usize, lb_up: bool, ub_dn: bool) {
        for &(row_u32, pos_coeff) in &self.col_rows[col] {
            let row = row_u32 as usize;
            if self.in_row_queue[row] {
                continue;
            }
            let can = (lb_up
                && ((pos_coeff && self.row_has_rhs[row]) || (!pos_coeff && self.row_has_lhs[row])))
                || (ub_dn
                    && ((pos_coeff && self.row_has_lhs[row])
                        || (!pos_coeff && self.row_has_rhs[row])));
            if can {
                self.in_row_queue[row] = true;
                self.row_queue.push_back(row);
            }
        }
    }

    pub(super) fn clear_queues(&mut self) {
        while let Some(row) = self.row_queue.pop_front() {
            self.in_row_queue[row] = false;
        }
        self.watch_queue.clear();
    }

    pub(super) fn pop_trail_entry(&mut self) -> Option<TrailEntry> {
        let entry = self.trail.pop()?;
        let col = entry.col as usize;
        if entry.is_lower {
            self.cur_lb[col] = entry.old_bound;
            self.lb_level[col] = 0;
        } else {
            self.cur_ub[col] = entry.old_bound;
            self.ub_level[col] = 0;
        }
        if self.cur_lb[col] == self.cur_ub[col] {
            self.saved_phase[col] = if self.cur_lb[col] == self.global_ub[col] {
                1
            } else {
                -1
            };
        } else {
            self.heap_insert(col);
        }
        Some(entry)
    }

    pub(super) fn backtrack_to(&mut self, target_level: u32) {
        self.clear_queues();
        let target = target_level as usize;
        if target >= self.level_starts.len() {
            return;
        }
        let cut = self.level_starts[target];
        self.level_starts.truncate(target);
        while self.trail.len() > cut {
            let _ = self.pop_trail_entry();
        }
        for entry in &self.trail {
            let col = entry.col as usize;
            if entry.is_lower {
                self.lb_level[col] = entry.level;
            } else {
                self.ub_level[col] = entry.level;
            }
        }
    }

    pub(super) fn propagate(&mut self) -> Option<Conflict> {
        loop {
            while let Some((col, falsified_is_lower)) = self.watch_queue.pop_front() {
                if let Some(conf) = self.propagate_watches(col, falsified_is_lower) {
                    self.clear_queues();
                    return Some(conf);
                }
            }
            let row = self.row_queue.pop_front()?;
            self.in_row_queue[row] = false;
            if let Some(conf) = self.propagate_row(row) {
                self.clear_queues();
                return Some(conf);
            }
        }
    }

    fn propagate_watches(&mut self, col: usize, falsified_is_lower: bool) -> Option<Conflict> {
        let widx = (col << 1) | usize::from(falsified_is_lower);
        let mut idx = 0usize;
        while idx < self.watches[widx].len() {
            let cid = self.watches[widx][idx] as usize;
            self.work_used = self.work_used.saturating_add(2);
            if self.clauses[cid].len() < 2 {
                idx += 1;
                continue;
            }
            if self.clauses[cid][0].watch_idx() == widx {
                self.clauses[cid].swap(0, 1);
            }
            let other = self.clauses[cid][0];
            if self.lit_is_true(other) || !self.lit_is_false(self.clauses[cid][1]) {
                idx += 1;
                continue;
            }
            let mut moved = false;
            for pos in 2..self.clauses[cid].len() {
                if !self.lit_is_false(self.clauses[cid][pos]) {
                    self.clauses[cid].swap(1, pos);
                    let new_w = self.clauses[cid][1].watch_idx();
                    self.watches[widx].swap_remove(idx);
                    self.watches[new_w].push(cid as u32);
                    moved = true;
                    break;
                }
            }
            if moved {
                continue;
            }
            idx += 1;
            if self.lit_is_false(other) || !self.enqueue_bound(other, Reason::Clause(cid as u32)) {
                return Some(Conflict::Clause(cid));
            }
        }
        None
    }

    fn row_activities(&self, row: usize) -> (f64, f64) {
        let (start, end) = (self.lp.row_starts[row], self.lp.row_starts[row + 1]);
        let want_min = self.row_has_rhs[row];
        let want_max = self.row_has_lhs[row];
        let mut min_act = 0.0_f64;
        let mut max_act = 0.0_f64;
        for pos in start..end {
            let col = self.lp.row_cols[pos];
            let coeff = self.lp.row_vals[pos];
            if coeff == 0.0 {
                continue;
            }
            let (lo, hi) = if self.is_discrete[col] {
                (self.cur_lb[col] as f64, self.cur_ub[col] as f64)
            } else {
                (self.lp.col_lb[col], self.lp.col_ub[col])
            };
            if coeff > 0.0 {
                if want_min {
                    min_act += coeff * lo;
                }
                if want_max {
                    max_act += coeff * hi;
                }
            } else {
                if want_min {
                    min_act += coeff * hi;
                }
                if want_max {
                    max_act += coeff * lo;
                }
            }
        }
        (min_act, max_act)
    }

    fn tighten_col_from_row(
        &mut self,
        row: usize,
        col: usize,
        coeff: f64,
        acts: (f64, f64),
    ) -> Option<Conflict> {
        let (min_act, max_act) = acts;
        let (cl, cu) = (self.cur_lb[col], self.cur_ub[col]);
        if cl == cu {
            return None;
        }
        if self.row_has_rhs[row] {
            let rhs = self.lp.row_rhs[row];
            let lit = if coeff > 0.0 {
                let imp = ((rhs - (min_act - coeff * (cl as f64))) / coeff + 1e-7).floor();
                (imp < (cu as f64)).then(|| BoundLit {
                    col: col as u32,
                    is_lower: false,
                    bound: imp.max((cl - 1) as f64) as i64,
                })
            } else {
                let imp = ((rhs - (min_act - coeff * (cu as f64))) / coeff - 1e-7).ceil();
                (imp > (cl as f64)).then(|| BoundLit {
                    col: col as u32,
                    is_lower: true,
                    bound: imp.min((cu + 1) as f64) as i64,
                })
            };
            if let Some(bound_lit) = lit
                && !self.enqueue_bound(bound_lit, Reason::Row(row as u32, true))
            {
                return Some(Conflict::Row(row, true));
            }
        }
        if self.row_has_lhs[row] && self.cur_lb[col] < self.cur_ub[col] {
            let lhs = self.lp.row_lhs[row];
            let (cl2, cu2) = (self.cur_lb[col], self.cur_ub[col]);
            let lit = if coeff > 0.0 {
                let imp = ((lhs - (max_act - coeff * (cu as f64))) / coeff - 1e-7).ceil();
                (imp > (cl2 as f64)).then(|| BoundLit {
                    col: col as u32,
                    is_lower: true,
                    bound: imp.min((cu2 + 1) as f64) as i64,
                })
            } else {
                let imp = ((lhs - (max_act - coeff * (cl as f64))) / coeff + 1e-7).floor();
                (imp < (cu2 as f64)).then(|| BoundLit {
                    col: col as u32,
                    is_lower: false,
                    bound: imp.max((cl2 - 1) as f64) as i64,
                })
            };
            if let Some(bound_lit) = lit
                && !self.enqueue_bound(bound_lit, Reason::Row(row as u32, false))
            {
                return Some(Conflict::Row(row, false));
            }
        }
        None
    }

    fn propagate_row(&mut self, row: usize) -> Option<Conflict> {
        let (start, end) = (self.lp.row_starts[row], self.lp.row_starts[row + 1]);
        self.work_used = self.work_used.saturating_add((end - start) as u64 + 1);
        let (min_act, max_act) = self.row_activities(row);
        let rhs = self.lp.row_rhs[row];
        let lhs = self.lp.row_lhs[row];
        if self.row_has_rhs[row] && min_act > rhs + FEAS_TOL * (1.0 + rhs.abs()) {
            return Some(Conflict::Row(row, true));
        }
        if self.row_has_lhs[row] && max_act < lhs - FEAS_TOL * (1.0 + lhs.abs()) {
            return Some(Conflict::Row(row, false));
        }
        for pos in start..end {
            let col = self.lp.row_cols[pos];
            let coeff = self.lp.row_vals[pos];
            if !self.is_discrete[col] || coeff.abs() <= 1e-9 {
                continue;
            }
            if let Some(conf) = self.tighten_col_from_row(row, col, coeff, (min_act, max_act)) {
                return Some(conf);
            }
        }
        None
    }
}
