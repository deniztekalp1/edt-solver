//! Lean pre-LP binary/integer Conflict-Driven Primal Search (`cdsearch` v1).
//!
//! Operates strictly as a primal heuristic:
//! - Branches and learns 1-UIP bound-literal nogood clauses over finite discrete variables only
//!   (continuous variables stay at global bounds during propagation and never enter conflict reasons).
//! - Seeds globally valid 2-literal binary conflicts from presolve into its 2-watched-literal store.
//! - Uses VSIDS activity with deterministic tie-breaking, phase saving with objective bias, and
//!   Luby restarts under a deterministic work-unit budget.
//! - Completes mixed-integer assignments via a `skip_safe_dual` LP solve and accepts candidates
//!   ONLY after exact original-space verification (`verify_original_solution`).
//! - NEVER claims global infeasibility and NEVER exports internal nogoods to the B&B tree.

use crate::budget::Budget;
use crate::lp::{DualSimplexSolver, LpConfig, LpProblem, LpStatus};
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, ObjSense, VarType};
use crate::search::heuristics::{polish_reduced_solution, verify_original_solution};
use std::collections::VecDeque;

const MAX_DISCRETE_BOUND: f64 = 1e9;
const MAX_LEARNED_CLAUSES: usize = 8_192;
const MAX_LEARNED_LEN: usize = 512;
const MAX_CONFLICTS: usize = 10_000;
const MAX_DECISIONS: usize = 120_000;
const MAX_LP_COMPLETIONS: usize = 32;

/// Input bundle for pre-LP conflict-driven primal search.
pub(super) struct CdSearchInput<'a> {
    pub(super) orig_problem: &'a MipProblem,
    pub(super) reduced: &'a MipProblem,
    pub(super) map: &'a PresolveMap,
    pub(super) lp: &'a LpProblem,
    pub(super) init_conflicts: &'a [(usize, bool, usize, bool)],
    pub(super) budget: Budget,
    pub(super) seed: u64,
}

fn build_solver<'a>(input: &'a CdSearchInput<'a>) -> Option<CdSolver<'a>> {
    let lp = input.lp;
    let (num_cols, num_rows) = (lp.num_cols, lp.num_rows);
    if num_cols == 0 || num_rows == 0 || num_cols > 60_000 || lp.row_vals.len() > 1_000_000 {
        return None;
    }
    let mut is_discrete = vec![false; num_cols];
    let mut discrete_cols = Vec::new();
    let mut global_lb = vec![0i64; num_cols];
    let mut global_ub = vec![0i64; num_cols];
    let mut has_continuous = false;

    for col in 0..num_cols {
        let vt = input.reduced.vars[col].var_type;
        let (lb, ub) = (lp.col_lb[col], lp.col_ub[col]);
        if matches!(vt, VarType::Binary | VarType::Integer)
            && lb.is_finite()
            && ub.is_finite()
            && lb.abs() <= MAX_DISCRETE_BOUND
            && ub.abs() <= MAX_DISCRETE_BOUND
        {
            let li = lb.ceil() as i64;
            let ui = ub.floor() as i64;
            if li > ui {
                return None;
            }
            is_discrete[col] = true;
            global_lb[col] = li;
            global_ub[col] = ui;
            if li < ui {
                discrete_cols.push(col);
            }
        } else {
            has_continuous = true;
        }
    }
    if discrete_cols.is_empty() {
        return None;
    }

    let ridx = build_row_index(lp, &is_discrete);
    let obj_sign = match input.reduced.obj_sense {
        ObjSense::Minimize => 1.0,
        ObjSense::Maximize => -1.0,
    };
    let mut activity = vec![0.0_f64; num_cols];
    let mut pref_upper = vec![false; num_cols];
    for &col in &discrete_cols {
        activity[col] = 1e-4 * (ridx.col_rows[col].len() as f64);
        let c_min = obj_sign * input.reduced.vars[col].obj;
        pref_upper[col] = if c_min < -1e-12 {
            true
        } else if c_min > 1e-12 {
            false
        } else {
            ridx.up_locks[col] < ridx.dn_locks[col]
        };
    }

    let nnz = lp.row_vals.len().max(1) as u64;
    let work_cap = nnz.saturating_mul(160).clamp(16_000_000, 64_000_000);
    let cur_lb = global_lb.clone();
    let cur_ub = global_ub.clone();
    let mut solver = CdSolver {
        lp,
        num_cols,
        num_rows,
        is_discrete,
        discrete_cols,
        has_continuous,
        global_lb,
        global_ub,
        cur_lb,
        cur_ub,
        lb_level: vec![0; num_cols],
        ub_level: vec![0; num_cols],
        col_rows: ridx.col_rows,
        row_has_lhs: ridx.row_has_lhs,
        row_has_rhs: ridx.row_has_rhs,
        row_prop_ok: ridx.row_prop_ok,
        clauses: Vec::new(),
        init_clause_count: 0,
        watches: vec![Vec::new(); num_cols.saturating_mul(2)],
        trail: Vec::with_capacity(num_cols.min(4_096)),
        level_starts: Vec::with_capacity(256),
        row_queue: VecDeque::new(),
        in_row_queue: vec![false; num_rows],
        watch_queue: VecDeque::new(),
        activity,
        heap: Vec::with_capacity(num_cols),
        heap_pos: vec![usize::MAX; num_cols],
        var_inc: 1.0,
        saved_phase: vec![0; num_cols],
        pref_upper,
        seen_stamp: vec![0; num_cols.saturating_mul(2)],
        cur_stamp: 1,
        work_used: 0,
        work_cap,
        rng: input.seed.wrapping_add(0x9E37_79B9_7F4A_7C15) | 1,
    };
    seed_init_conflicts(&mut solver, input.init_conflicts);
    Some(solver)
}

impl CdSolver<'_> {
    fn next_stamp(&mut self) -> u32 {
        self.cur_stamp = self.cur_stamp.wrapping_add(1);
        if self.cur_stamp == 0 {
            self.seen_stamp.fill(0);
            self.cur_stamp = 1;
        }
        self.cur_stamp
    }

    fn bump_var(&mut self, col: usize) {
        self.activity[col] += self.var_inc;
        if self.activity[col] > 1e100 {
            for val in &mut self.activity {
                *val *= 1e-100;
            }
            self.var_inc *= 1e-100;
        }
        let pos = self.heap_pos[col];
        if pos != usize::MAX {
            self.heap_sift_up(pos);
        }
    }

    fn push_reason_row(&self, row: usize, is_rhs: bool, skip_col: usize, out: &mut Vec<BoundLit>) {
        let (start, end) = (self.lp.row_starts[row], self.lp.row_starts[row + 1]);
        for pos in start..end {
            let col = self.lp.row_cols[pos];
            let coeff = self.lp.row_vals[pos];
            if col == skip_col || !self.is_discrete[col] || coeff.abs() <= 1e-12 {
                continue;
            }
            let need_lb = (is_rhs && coeff > 0.0) || (!is_rhs && coeff < 0.0);
            if need_lb {
                if self.cur_lb[col] > self.global_lb[col] {
                    out.push(
                        BoundLit {
                            col: col as u32,
                            is_lower: true,
                            bound: self.cur_lb[col],
                        }
                        .negate(),
                    );
                }
            } else if self.cur_ub[col] < self.global_ub[col] {
                out.push(
                    BoundLit {
                        col: col as u32,
                        is_lower: false,
                        bound: self.cur_ub[col],
                    }
                    .negate(),
                );
            }
        }
    }

    fn absorb_reason_lits(
        &mut self,
        lits: &[BoundLit],
        cur_lvl: u32,
        stamp: u32,
        learned: &mut Vec<BoundLit>,
        counts: &mut (usize, u32),
    ) {
        for &lit in lits {
            let col = lit.col as usize;
            let trail_is_lower = !lit.is_lower;
            let lvl = if trail_is_lower {
                self.lb_level[col]
            } else {
                self.ub_level[col]
            };
            if lvl == 0 {
                continue;
            }
            let key = (col << 1) | usize::from(trail_is_lower);
            if self.seen_stamp[key] == stamp {
                continue;
            }
            self.seen_stamp[key] = stamp;
            self.bump_var(col);
            if lvl == cur_lvl {
                counts.0 += 1;
            } else {
                learned.push(lit);
                counts.1 = counts.1.max(lvl);
            }
        }
    }

    fn analyze_conflict(&mut self, conflict: Conflict) -> (Vec<BoundLit>, u32) {
        let cur_lvl = self.cur_level();
        let stamp = self.next_stamp();
        let mut raw_lits = Vec::new();
        match conflict {
            Conflict::Row(row, is_rhs) => {
                self.push_reason_row(row, is_rhs, usize::MAX, &mut raw_lits);
            }
            Conflict::Clause(cid) => raw_lits.extend_from_slice(&self.clauses[cid]),
        }
        let mut learned = vec![BoundLit {
            col: 0,
            is_lower: true,
            bound: 0,
        }];
        let mut counts = (0usize, 0u32);
        self.absorb_reason_lits(&raw_lits, cur_lvl, stamp, &mut learned, &mut counts);

        let level_cut = self.level_starts[(cur_lvl - 1) as usize];
        let mut uip_lit = None;
        while self.trail.len() > level_cut {
            let Some(entry) = self.pop_trail_entry() else {
                break;
            };
            let col = entry.col as usize;
            let key = (col << 1) | usize::from(entry.is_lower);
            if self.seen_stamp[key] != stamp {
                continue;
            }
            self.seen_stamp[key] = 0;
            counts.0 = counts.0.saturating_sub(1);
            if counts.0 == 0 || matches!(entry.reason, Reason::Decision) {
                uip_lit = Some(
                    BoundLit {
                        col: entry.col,
                        is_lower: entry.is_lower,
                        bound: entry.new_bound,
                    }
                    .negate(),
                );
                break;
            }
            raw_lits.clear();
            match entry.reason {
                Reason::Decision => {}
                Reason::Row(row, is_rhs) => {
                    self.push_reason_row(row as usize, is_rhs, col, &mut raw_lits);
                }
                Reason::Clause(cid) => {
                    for &lit in &self.clauses[cid as usize] {
                        if lit.col != entry.col {
                            raw_lits.push(lit);
                        }
                    }
                }
            }
            self.absorb_reason_lits(&raw_lits, cur_lvl, stamp, &mut learned, &mut counts);
        }

        let mut bt_level = counts.1;
        learned[0] = uip_lit.unwrap_or_else(|| {
            let dec = self.trail.get(level_cut).copied().unwrap_or(TrailEntry {
                col: 0,
                is_lower: true,
                new_bound: 1,
                old_bound: 0,
                level: cur_lvl,
                reason: Reason::Decision,
            });
            bt_level = cur_lvl.saturating_sub(1);
            BoundLit {
                col: dec.col,
                is_lower: dec.is_lower,
                bound: dec.new_bound,
            }
            .negate()
        });
        if learned.len() >= 2 {
            let mut best_pos = 1usize;
            let mut best_lvl = 0u32;
            for (idx, &lit) in learned.iter().enumerate().skip(1) {
                let col = lit.col as usize;
                let lvl = if lit.is_lower {
                    self.ub_level[col]
                } else {
                    self.lb_level[col]
                };
                if lvl > best_lvl {
                    best_lvl = lvl;
                    best_pos = idx;
                }
            }
            learned.swap(1, best_pos);
            bt_level = best_lvl;
        }
        self.var_inc *= 1.0 / 0.95;
        (learned, bt_level)
    }

    fn pick_branch_var(&mut self) -> Option<usize> {
        while let Some(col) = self.heap_pop_max() {
            if self.cur_lb[col] < self.cur_ub[col] {
                return Some(col);
            }
        }
        None
    }

    fn next_rand(&mut self) -> u64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        self.rng
    }

    fn pick_branch_lit(&mut self, col: usize) -> BoundLit {
        let (lo, hi) = (self.cur_lb[col], self.cur_ub[col]);
        let go_upper = if self.saved_phase[col] != 0 {
            self.saved_phase[col] > 0
        } else if self.next_rand().trailing_zeros() >= 4 {
            !self.pref_upper[col]
        } else {
            self.pref_upper[col]
        };
        if hi - lo == 1 {
            if go_upper {
                BoundLit {
                    col: col as u32,
                    is_lower: true,
                    bound: hi,
                }
            } else {
                BoundLit {
                    col: col as u32,
                    is_lower: false,
                    bound: lo,
                }
            }
        } else {
            let mid = lo + (hi - lo) / 2;
            if go_upper {
                BoundLit {
                    col: col as u32,
                    is_lower: true,
                    bound: mid + 1,
                }
            } else {
                BoundLit {
                    col: col as u32,
                    is_lower: false,
                    bound: mid,
                }
            }
        }
    }

    fn verify_complete_assignment(
        &self,
        input: &CdSearchInput<'_>,
        lp_solver: &mut Option<DualSimplexSolver>,
        lp_iters_used: &mut u64,
    ) -> Option<(f64, Vec<f64>)> {
        let mut reduced_x = vec![0.0_f64; self.num_cols];
        if self.has_continuous {
            let mut flb = self.lp.col_lb.clone();
            let mut fub = self.lp.col_ub.clone();
            for col in 0..self.num_cols {
                if self.is_discrete[col] {
                    let val = self.cur_lb[col] as f64;
                    flb[col] = val;
                    fub[col] = val;
                }
            }
            let solver = lp_solver.get_or_insert_with(|| DualSimplexSolver::new(self.lp, true));
            let cfg = LpConfig {
                max_iters: 1_500,
                time_limit_s: input.budget.lp_time_limit_s(0.15),
                seed: input.seed,
                skip_safe_dual: true,
                ..LpConfig::default()
            };
            let sol = solver.solve_with_bounds(&flb, &fub, None, &cfg);
            *lp_iters_used = lp_iters_used.saturating_add(sol.iters);
            if sol.status != LpStatus::Optimal {
                return None;
            }
            reduced_x.copy_from_slice(&sol.primal);
        } else {
            for col in 0..self.num_cols {
                reduced_x[col] = self.cur_lb[col] as f64;
            }
        }
        polish_reduced_solution(input.reduced, &mut reduced_x);
        let orig_sol = input.map.unmap_solution(&reduced_x);
        verify_original_solution(input.orig_problem, &orig_sol).map(|obj| (obj, orig_sol))
    }

    fn apply_learned_clause(&mut self, learned: Vec<BoundLit>, bt_level: u32) -> bool {
        self.backtrack_to(bt_level);
        if learned.len() == 1 {
            self.enqueue_bound(learned[0], Reason::Decision)
        } else if learned.len() <= MAX_LEARNED_LEN
            && self.clauses.len() < self.init_clause_count + MAX_LEARNED_CLAUSES
        {
            let cid = self.add_clause(learned);
            let uip = self.clauses[cid][0];
            self.enqueue_bound(uip, Reason::Clause(cid as u32))
        } else {
            self.enqueue_bound(learned[0], Reason::Decision)
        }
    }

    fn learn_blocking_decision_clause(&self) -> Option<(Vec<BoundLit>, u32)> {
        if self.cur_level() == 0 {
            return None;
        }
        let mut lits = Vec::new();
        for &start in &self.level_starts {
            if let Some(entry) = self.trail.get(start) {
                lits.push(
                    BoundLit {
                        col: entry.col,
                        is_lower: entry.is_lower,
                        bound: entry.new_bound,
                    }
                    .negate(),
                );
            }
        }
        if lits.is_empty() {
            return None;
        }
        lits.reverse();
        Some((lits, self.cur_level().saturating_sub(1)))
    }

    fn run(
        &mut self,
        input: &CdSearchInput<'_>,
        lp_iters_used: &mut u64,
    ) -> Option<(f64, Vec<f64>)> {
        for row in 0..self.num_rows {
            if self.row_prop_ok[row] {
                self.in_row_queue[row] = true;
                self.row_queue.push_back(row);
            }
        }
        if self.propagate().is_some() {
            return None;
        }
        let mut lp_solver: Option<DualSimplexSolver> = None;
        let (mut conflicts, mut decisions, mut lp_completions) = (0usize, 0usize, 0usize);
        let (mut restart_idx, mut next_restart) = (1u32, 64usize);

        while conflicts < MAX_CONFLICTS
            && decisions < MAX_DECISIONS
            && self.work_used < self.work_cap
            && !input.budget.is_time_exceeded()
        {
            if conflicts >= next_restart && self.cur_level() > 0 {
                self.backtrack_to(0);
                restart_idx = restart_idx.saturating_add(1);
                next_restart = conflicts + (luby(restart_idx) as usize).saturating_mul(64);
                continue;
            }
            if let Some(col) = self.pick_branch_var() {
                let lit = self.pick_branch_lit(col);
                self.level_starts.push(self.trail.len());
                decisions += 1;
                let _ = self.enqueue_bound(lit, Reason::Decision);
                if self.cur_lb[col] < self.cur_ub[col] {
                    self.heap_insert(col);
                }
            } else {
                lp_completions += 1;
                if let Some(found) =
                    self.verify_complete_assignment(input, &mut lp_solver, lp_iters_used)
                {
                    crate::work::add(self.work_used.max(1));
                    return Some(found);
                }
                if lp_completions >= MAX_LP_COMPLETIONS {
                    break;
                }
                let Some((block, bt)) = self.learn_blocking_decision_clause() else {
                    break;
                };
                if !self.apply_learned_clause(block, bt) {
                    break;
                }
            }
            while let Some(conf) = self.propagate() {
                conflicts += 1;
                if self.cur_level() == 0
                    || conflicts >= MAX_CONFLICTS
                    || self.work_used >= self.work_cap
                {
                    crate::work::add(self.work_used.max(1));
                    return None;
                }
                let (learned, bt_level) = self.analyze_conflict(conf);
                if !self.apply_learned_clause(learned, bt_level) {
                    crate::work::add(self.work_used.max(1));
                    return None;
                }
            }
        }
        crate::work::add(self.work_used.max(1));
        None
    }
}

fn luby(mut idx: u32) -> u32 {
    let mut size = 1u32;
    let mut seq = 0u32;
    while size < idx.saturating_add(1) {
        seq += 1;
        size = size.saturating_mul(2).saturating_add(1);
    }
    while size.saturating_sub(1) != idx {
        size = (size.saturating_sub(1)) >> 1;
        seq = seq.saturating_sub(1);
        idx %= size;
    }
    1u32 << seq.min(20)
}

/// Runs lean pre-LP conflict-driven primal search (`cdsearch` v1).
#[must_use]
pub(super) fn try_cdsearch(
    input: &CdSearchInput<'_>,
    lp_iters_used: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    let mut solver = build_solver(input)?;
    solver.run(input, lp_iters_used)
}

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::problem::{ConstraintRow, RowSense, Variable};

    fn bin(name: &str, obj: f64) -> Variable {
        Variable {
            name: name.into(),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj,
        }
    }

    #[test]
    fn cdsearch_solves_conflict_backtracking_and_mixed_lp_completion() {
        let prob = MipProblem::new(
            "cd_mixed".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin("x0", -5.0),
                bin("x1", 2.0),
                bin("x2", -5.0),
                Variable {
                    name: "y".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: 1.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "r0".into(),
                    sense: RowSense::Eq,
                    lhs: 1.0,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "r1".into(),
                    sense: RowSense::Eq,
                    lhs: 1.0,
                    rhs: 1.0,
                    cols: vec![ColIdx(1), ColIdx(2)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "r2".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(2)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "r3".into(),
                    sense: RowSense::Ge,
                    lhs: 0.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(3), ColIdx(1)],
                    vals: vec![1.0, -2.5],
                },
            ],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let map = PresolveMap {
            orig_num_vars: prob.num_vars(),
            reduced_to_orig: (0..prob.num_vars()).collect(),
            fixed_values: vec![None; prob.num_vars()],
            postsolve_ops: Vec::new(),
        };
        let input = CdSearchInput {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            lp: &lp,
            init_conflicts: &[],
            budget: Budget::unbounded(),
            seed: 42,
        };
        let mut iters = 0u64;
        let res = try_cdsearch(&input, &mut iters);
        assert!(res.is_some(), "cdsearch must find verified mixed solution");
        if let Some((obj, sol)) = res {
            assert!((obj - 4.5).abs() <= 1e-6, "expected 4.5, got {obj}");
            assert!(verify_original_solution(&prob, &sol).is_some());
        }
    }

    #[test]
    fn cdsearch_returns_none_without_claiming_infeasible_on_unsat() {
        let prob = MipProblem::new(
            "cd_unsat".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin("x0", 1.0), bin("x1", 1.0)],
            vec![
                ConstraintRow {
                    name: "r0".into(),
                    sense: RowSense::Eq,
                    lhs: 1.0,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "r1".into(),
                    sense: RowSense::Ge,
                    lhs: 2.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
            ],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let map = PresolveMap {
            orig_num_vars: 2,
            reduced_to_orig: vec![0, 1],
            fixed_values: vec![None; 2],
            postsolve_ops: Vec::new(),
        };
        let input = CdSearchInput {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            lp: &lp,
            init_conflicts: &[],
            budget: Budget::unbounded(),
            seed: 42,
        };
        let mut iters = 0u64;
        assert!(try_cdsearch(&input, &mut iters).is_none());
    }
}
