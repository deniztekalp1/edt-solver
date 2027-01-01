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
use crate::search::watched::{
    BoundLit, VsidsHeap, WatchedClauseDb, luby, select_second_watch_by_level,
};
use std::collections::VecDeque;

const MAX_DISCRETE_BOUND: f64 = 1e9;
const MAX_LEARNED_CLAUSES: usize = 8_192;
const MAX_LEARNED_LEN: usize = 512;
const MAX_CONFLICTS: usize = 10_000;
const MAX_DECISIONS: usize = 120_000;
const MAX_LP_COMPLETIONS: usize = 32;
const FEAS_TOL: f64 = 1e-6;
const MAX_PROP_ROW_LEN: usize = 2_048;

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

#[derive(Debug, Clone, Copy)]
enum Reason {
    Decision,
    Row(u32, bool),
    Clause(u32),
}

#[derive(Debug, Clone, Copy)]
struct TrailEntry {
    col: u32,
    is_lower: bool,
    new_bound: i64,
    old_bound: i64,
    level: u32,
    reason: Reason,
}

#[derive(Debug, Clone, Copy)]
enum Conflict {
    Row(usize, bool),
    Clause(usize),
}

struct CdProblem<'a> {
    lp: &'a LpProblem,
    is_discrete: Vec<bool>,
    discrete_cols: Vec<usize>,
    has_continuous: bool,
    col_rows: Vec<Vec<(u32, bool)>>,
    row_has_lhs: Vec<bool>,
    row_has_rhs: Vec<bool>,
}

struct CdBounds {
    global_lb: Vec<i64>,
    global_ub: Vec<i64>,
    cur_lb: Vec<i64>,
    cur_ub: Vec<i64>,
    lb_level: Vec<u32>,
    ub_level: Vec<u32>,
}

impl CdBounds {
    fn new(global_lb: Vec<i64>, global_ub: Vec<i64>) -> Self {
        let n = global_lb.len();
        Self {
            cur_lb: global_lb.clone(),
            cur_ub: global_ub.clone(),
            global_lb,
            global_ub,
            lb_level: vec![0; n],
            ub_level: vec![0; n],
        }
    }

    #[inline]
    fn lit_is_true(&self, lit: BoundLit) -> bool {
        let col = lit.col as usize;
        if lit.is_lower {
            self.cur_lb[col] >= lit.bound
        } else {
            self.cur_ub[col] <= lit.bound
        }
    }

    #[inline]
    fn lit_is_false(&self, lit: BoundLit) -> bool {
        self.lit_is_true(lit.negate())
    }

    #[inline]
    fn level_of(&self, col: usize, is_lower: bool) -> u32 {
        if is_lower {
            self.lb_level[col]
        } else {
            self.ub_level[col]
        }
    }

    #[inline]
    fn slot_mut(&mut self, col: usize, is_lower: bool) -> (&mut i64, &mut u32) {
        if is_lower {
            (&mut self.cur_lb[col], &mut self.lb_level[col])
        } else {
            (&mut self.cur_ub[col], &mut self.ub_level[col])
        }
    }
}

struct CdTrail {
    entries: Vec<TrailEntry>,
    level_starts: Vec<usize>,
    row_queue: VecDeque<usize>,
    in_row_queue: Vec<bool>,
    watch_queue: VecDeque<(usize, bool)>,
    seen_stamp: Vec<u32>,
    cur_stamp: u32,
}

impl CdTrail {
    fn new(num_cols: usize, num_rows: usize) -> Self {
        Self {
            entries: Vec::with_capacity(num_cols.min(4_096)),
            level_starts: Vec::with_capacity(256),
            row_queue: VecDeque::new(),
            in_row_queue: vec![false; num_rows],
            watch_queue: VecDeque::new(),
            seen_stamp: vec![0; num_cols.saturating_mul(2)],
            cur_stamp: 1,
        }
    }

    #[inline]
    fn cur_level(&self) -> u32 {
        self.level_starts.len() as u32
    }

    fn next_stamp(&mut self) -> u32 {
        self.cur_stamp = self.cur_stamp.wrapping_add(1);
        if self.cur_stamp == 0 {
            self.seen_stamp.fill(0);
            self.cur_stamp = 1;
        }
        self.cur_stamp
    }

    fn clear_queues(&mut self) {
        while let Some(row) = self.row_queue.pop_front() {
            self.in_row_queue[row] = false;
        }
        self.watch_queue.clear();
    }

    #[inline]
    fn enqueue_row(&mut self, row: usize) {
        if !self.in_row_queue[row] {
            self.in_row_queue[row] = true;
            self.row_queue.push_back(row);
        }
    }

    fn enqueue_rows_for_col(&mut self, prob: &CdProblem<'_>, col: usize, lb_up: bool) {
        for &(row_u32, pos_coeff) in &prob.col_rows[col] {
            let row = row_u32 as usize;
            let active = if pos_coeff == lb_up {
                prob.row_has_rhs[row]
            } else {
                prob.row_has_lhs[row]
            };
            if active {
                self.enqueue_row(row);
            }
        }
    }

    fn enqueue_bound(
        &mut self,
        prob: &CdProblem<'_>,
        bounds: &mut CdBounds,
        lit: BoundLit,
        reason: Reason,
    ) -> bool {
        if bounds.lit_is_false(lit) {
            return false;
        }
        if bounds.lit_is_true(lit) {
            return true;
        }
        let (lvl, col) = (self.cur_level(), lit.col as usize);
        let (cur, level) = bounds.slot_mut(col, lit.is_lower);
        let old = std::mem::replace(cur, lit.bound);
        *level = lvl;
        self.entries.push(TrailEntry {
            col: lit.col,
            is_lower: lit.is_lower,
            new_bound: lit.bound,
            old_bound: old,
            level: lvl,
            reason,
        });
        self.watch_queue.push_back((col, !lit.is_lower));
        self.enqueue_rows_for_col(prob, col, lit.is_lower);
        true
    }
}

struct CdSolver<'a> {
    prob: CdProblem<'a>,
    bounds: CdBounds,
    db: WatchedClauseDb<BoundLit>,
    init_clauses: usize,
    trail: CdTrail,
    vsids: VsidsHeap,
    saved_phase: Vec<i8>,
    pref_upper: Vec<bool>,
    work_used: u64,
    work_cap: u64,
    rng: u64,
}

fn build_problem(
    lp: &LpProblem,
    is_discrete: Vec<bool>,
    discrete_cols: Vec<usize>,
    has_continuous: bool,
) -> (CdProblem<'_>, Vec<u32>, Vec<u32>) {
    let (num_cols, num_rows) = (lp.num_cols, lp.num_rows);
    let mut col_rows: Vec<Vec<(u32, bool)>> = vec![Vec::new(); num_cols];
    let (mut row_has_lhs, mut row_has_rhs) = (vec![false; num_rows], vec![false; num_rows]);
    let (mut up_locks, mut dn_locks) = (vec![0u32; num_cols], vec![0u32; num_cols]);

    for row in 0..num_rows {
        let (start, end) = (lp.row_starts[row], lp.row_starts[row + 1]);
        let len = end - start;
        if len == 0 || len > MAX_PROP_ROW_LEN {
            continue;
        }
        let (min_finite, max_finite) = (start..end)
            .map(|pos| (lp.row_cols[pos], lp.row_vals[pos]))
            .filter(|&(col, coeff)| coeff != 0.0 && !is_discrete[col])
            .fold(
                (lp.row_rhs[row].is_finite(), lp.row_lhs[row].is_finite()),
                |(mn, mx), (col, coeff)| {
                    let (lo, hi) = (lp.col_lb[col].is_finite(), lp.col_ub[col].is_finite());
                    if coeff > 0.0 {
                        (mn && lo, mx && hi)
                    } else {
                        (mn && hi, mx && lo)
                    }
                },
            );
        if !min_finite && !max_finite {
            continue;
        }
        let (has_lhs, has_rhs) = (max_finite, min_finite);
        (row_has_lhs[row], row_has_rhs[row]) = (has_lhs, has_rhs);
        for (col, coeff) in (start..end)
            .map(|pos| (lp.row_cols[pos], lp.row_vals[pos]))
            .filter(|&(_, coeff)| coeff.abs() > 1e-12)
        {
            if is_discrete[col] {
                col_rows[col].push((row as u32, coeff > 0.0));
            }
            let up = (has_rhs && coeff > 0.0) || (has_lhs && coeff < 0.0);
            let dn = (has_rhs && coeff < 0.0) || (has_lhs && coeff > 0.0);
            up_locks[col] = up_locks[col].saturating_add(u32::from(up));
            dn_locks[col] = dn_locks[col].saturating_add(u32::from(dn));
        }
    }
    let prob = CdProblem {
        lp,
        is_discrete,
        discrete_cols,
        has_continuous,
        col_rows,
        row_has_lhs,
        row_has_rhs,
    };
    (prob, up_locks, dn_locks)
}

fn build_solver<'a>(input: &'a CdSearchInput<'a>) -> Option<CdSolver<'a>> {
    let lp = input.lp;
    let (num_cols, num_rows) = (lp.num_cols, lp.num_rows);
    if num_cols == 0 || num_rows == 0 || num_cols > 60_000 || lp.row_vals.len() > 1_000_000 {
        return None;
    }
    let (mut is_discrete, mut discrete_cols) = (vec![false; num_cols], Vec::new());
    let (mut global_lb, mut global_ub) = (vec![0i64; num_cols], vec![0i64; num_cols]);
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
            let (li, ui) = (lb.ceil() as i64, ub.floor() as i64);
            if li > ui {
                return None;
            }
            is_discrete[col] = true;
            (global_lb[col], global_ub[col]) = (li, ui);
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

    let (prob, up_locks, dn_locks) = build_problem(lp, is_discrete, discrete_cols, has_continuous);
    let obj_sign = if matches!(input.reduced.obj_sense, ObjSense::Minimize) {
        1.0
    } else {
        -1.0
    };
    let (mut activity, mut pref_upper) = (vec![0.0_f64; num_cols], vec![false; num_cols]);
    for &col in &prob.discrete_cols {
        activity[col] = 1e-4 * (prob.col_rows[col].len() as f64);
        let c_min = obj_sign * input.reduced.vars[col].obj;
        pref_upper[col] = c_min < -1e-12 || (c_min <= 1e-12 && up_locks[col] < dn_locks[col]);
    }

    let work_cap = (lp.row_vals.len().max(1) as u64)
        .saturating_mul(160)
        .clamp(16_000_000, 64_000_000);
    let mut solver = CdSolver {
        prob,
        bounds: CdBounds::new(global_lb, global_ub),
        db: WatchedClauseDb::new(num_cols),
        init_clauses: 0,
        trail: CdTrail::new(num_cols, num_rows),
        vsids: VsidsHeap::new(activity),
        saved_phase: vec![0; num_cols],
        pref_upper,
        work_used: 0,
        work_cap,
        rng: input.seed.wrapping_add(0x9E37_79B9_7F4A_7C15) | 1,
    };
    solver.seed_init_conflicts(input.init_conflicts);
    Some(solver)
}

#[inline]
fn implied_bound_lit(
    col: usize,
    slack: f64,
    coeff: f64,
    tighten_upper: bool,
    cur: (i64, i64),
) -> Option<BoundLit> {
    if tighten_upper {
        let imp = (slack / coeff + 1e-7).floor();
        (imp < (cur.1 as f64))
            .then(|| BoundLit::new(col as u32, false, imp.max((cur.0 - 1) as f64) as i64))
    } else {
        let imp = (slack / coeff - 1e-7).ceil();
        (imp > (cur.0 as f64))
            .then(|| BoundLit::new(col as u32, true, imp.min((cur.1 + 1) as f64) as i64))
    }
}

impl CdSolver<'_> {
    fn seed_init_conflicts(&mut self, init_conflicts: &[(usize, bool, usize, bool)]) {
        for &col in &self.prob.discrete_cols {
            self.vsids.insert(col);
        }
        let num_cols = self.prob.lp.num_cols;
        for &(c0, v0, c1, v1) in init_conflicts {
            if c0 < num_cols
                && c1 < num_cols
                && c0 != c1
                && self.prob.is_discrete[c0]
                && self.prob.is_discrete[c1]
            {
                self.db.add_clause(vec![
                    BoundLit::from_bin_conflict(c0 as u32, v0),
                    BoundLit::from_bin_conflict(c1 as u32, v1),
                ]);
            }
        }
        self.init_clauses = self.db.clauses.len();
    }

    fn push_reason_row(&self, row: usize, is_rhs: bool, skip_col: usize, out: &mut Vec<BoundLit>) {
        let lp = self.prob.lp;
        for (col, coeff) in (lp.row_starts[row]..lp.row_starts[row + 1])
            .map(|pos| (lp.row_cols[pos], lp.row_vals[pos]))
            .filter(|&(col, coeff)| {
                col != skip_col && self.prob.is_discrete[col] && coeff.abs() > 1e-12
            })
        {
            let need_lb = (is_rhs && coeff > 0.0) || (!is_rhs && coeff < 0.0);
            let (cur, glob) = if need_lb {
                (self.bounds.cur_lb[col], self.bounds.global_lb[col])
            } else {
                (self.bounds.cur_ub[col], self.bounds.global_ub[col])
            };
            if cur != glob {
                out.push(BoundLit::new(col as u32, need_lb, cur).negate());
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
            let lvl = self.bounds.level_of(col, trail_is_lower);
            if lvl == 0 {
                continue;
            }
            let key = (col << 1) | usize::from(trail_is_lower);
            if self.trail.seen_stamp[key] == stamp {
                continue;
            }
            self.trail.seen_stamp[key] = stamp;
            self.vsids.bump_var(col);
            if lvl == cur_lvl {
                counts.0 += 1;
            } else {
                learned.push(lit);
                counts.1 = counts.1.max(lvl);
            }
        }
    }

    fn analyze_conflict(&mut self, conflict: Conflict) -> (Vec<BoundLit>, u32) {
        let cur_lvl = self.trail.cur_level();
        let stamp = self.trail.next_stamp();
        let mut raw_lits = Vec::new();
        match conflict {
            Conflict::Row(row, is_rhs) => {
                self.push_reason_row(row, is_rhs, usize::MAX, &mut raw_lits);
            }
            Conflict::Clause(cid) => raw_lits.extend_from_slice(&self.db.clauses[cid]),
        }
        let mut learned = vec![BoundLit::new(0, true, 0)];
        let mut counts = (0usize, 0u32);
        self.absorb_reason_lits(&raw_lits, cur_lvl, stamp, &mut learned, &mut counts);

        let level_cut = self.trail.level_starts[(cur_lvl - 1) as usize];
        let mut uip_lit = None;
        while self.trail.entries.len() > level_cut {
            let Some(entry) = self.pop_trail_entry() else {
                break;
            };
            let col = entry.col as usize;
            let key = (col << 1) | usize::from(entry.is_lower);
            if self.trail.seen_stamp[key] != stamp {
                continue;
            }
            self.trail.seen_stamp[key] = 0;
            counts.0 = counts.0.saturating_sub(1);
            if counts.0 == 0 || matches!(entry.reason, Reason::Decision) {
                uip_lit = Some(BoundLit::new(entry.col, entry.is_lower, entry.new_bound).negate());
                break;
            }
            raw_lits.clear();
            match entry.reason {
                Reason::Decision => {}
                Reason::Row(row, is_rhs) => {
                    self.push_reason_row(row as usize, is_rhs, col, &mut raw_lits);
                }
                Reason::Clause(cid) => raw_lits.extend(
                    self.db.clauses[cid as usize]
                        .iter()
                        .copied()
                        .filter(|lit| lit.col != entry.col),
                ),
            }
            self.absorb_reason_lits(&raw_lits, cur_lvl, stamp, &mut learned, &mut counts);
        }

        let mut bt_level = counts.1;
        learned[0] = uip_lit.unwrap_or_else(|| {
            bt_level = cur_lvl.saturating_sub(1);
            self.trail
                .entries
                .get(level_cut)
                .map_or(BoundLit::new(0, false, 0), |d| {
                    BoundLit::new(d.col, d.is_lower, d.new_bound).negate()
                })
        });
        if learned.len() >= 2 {
            bt_level = select_second_watch_by_level(&mut learned, |lit| {
                self.bounds.level_of(lit.col as usize, !lit.is_lower)
            });
        }
        self.vsids.var_inc *= 1.0 / 0.95;
        (learned, bt_level)
    }

    fn pick_branch_var(&mut self) -> Option<usize> {
        while let Some(col) = self.vsids.pop_max() {
            if self.bounds.cur_lb[col] < self.bounds.cur_ub[col] {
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
        let (lo, hi) = (self.bounds.cur_lb[col], self.bounds.cur_ub[col]);
        let go_upper = if self.saved_phase[col] != 0 {
            self.saved_phase[col] > 0
        } else {
            self.pref_upper[col] ^ (self.next_rand().trailing_zeros() >= 4)
        };
        let mid = lo + (hi - lo) / 2;
        BoundLit::new(col as u32, go_upper, mid + i64::from(go_upper))
    }

    fn verify_complete_assignment(
        &self,
        input: &CdSearchInput<'_>,
        lp_solver: &mut Option<DualSimplexSolver>,
        lp_iters_used: &mut u64,
    ) -> Option<(f64, Vec<f64>)> {
        let lp = self.prob.lp;
        let mut reduced_x = if self.prob.has_continuous {
            let (mut flb, mut fub) = (lp.col_lb.clone(), lp.col_ub.clone());
            for (col, &is_disc) in self.prob.is_discrete.iter().enumerate() {
                if is_disc {
                    let val = self.bounds.cur_lb[col] as f64;
                    (flb[col], fub[col]) = (val, val);
                }
            }
            let solver = lp_solver.get_or_insert_with(|| DualSimplexSolver::new(lp, true));
            let cfg = LpConfig {
                max_iters: 1_500,
                time_limit_s: input.budget.lp_time_limit_s(0.15),
                seed: input.seed,
                safe_dual_mode: crate::lp::SafeDualPolicy::Skip,
                ..LpConfig::default()
            };
            let sol = solver.solve_with_bounds(&flb, &fub, None, &cfg);
            *lp_iters_used = lp_iters_used.saturating_add(sol.iters);
            if sol.status != LpStatus::Optimal {
                return None;
            }
            sol.primal
        } else {
            self.bounds.cur_lb.iter().map(|&v| v as f64).collect()
        };
        polish_reduced_solution(input.reduced, &mut reduced_x);
        let orig_sol = input.map.unmap_solution(&reduced_x);
        verify_original_solution(input.orig_problem, &orig_sol).map(|obj| (obj, orig_sol))
    }

    fn apply_learned_clause(&mut self, learned: Vec<BoundLit>, bt_level: u32) -> bool {
        self.backtrack_to(bt_level);
        if learned.len() >= 2
            && learned.len() <= MAX_LEARNED_LEN
            && self.db.clauses.len() < self.init_clauses + MAX_LEARNED_CLAUSES
        {
            let cid = self.db.add_clause(learned);
            self.enqueue_bound(self.db.clauses[cid][0], Reason::Clause(cid as u32))
        } else {
            self.enqueue_bound(learned[0], Reason::Decision)
        }
    }

    fn learn_blocking_decision_clause(&self) -> Option<(Vec<BoundLit>, u32)> {
        let lvl = self.trail.cur_level();
        let lits: Vec<BoundLit> = self
            .trail
            .level_starts
            .iter()
            .filter_map(|&s| self.trail.entries.get(s))
            .map(|e| BoundLit::new(e.col, e.is_lower, e.new_bound).negate())
            .rev()
            .collect();
        (!lits.is_empty()).then(|| (lits, lvl.saturating_sub(1)))
    }

    fn run(
        &mut self,
        input: &CdSearchInput<'_>,
        lp_iters_used: &mut u64,
    ) -> Option<(f64, Vec<f64>)> {
        for row in 0..self.prob.lp.num_rows {
            if self.prob.row_has_lhs[row] || self.prob.row_has_rhs[row] {
                self.trail.enqueue_row(row);
            }
        }
        if self.propagate().is_some() {
            return None;
        }
        let mut lp_solver: Option<DualSimplexSolver> = None;
        let mut found: Option<(f64, Vec<f64>)> = None;
        let (mut conflicts, mut decisions, mut lp_completions) = (0usize, 0usize, 0usize);
        let (mut restart_idx, mut next_restart) = (1u32, 64usize);

        'search: while conflicts < MAX_CONFLICTS
            && decisions < MAX_DECISIONS
            && self.work_used < self.work_cap
            && !input.budget.is_time_exceeded()
        {
            if conflicts >= next_restart && self.trail.cur_level() > 0 {
                self.backtrack_to(0);
                restart_idx = restart_idx.saturating_add(1);
                next_restart = conflicts + (luby(restart_idx) as usize).saturating_mul(64);
                continue;
            }
            if let Some(col) = self.pick_branch_var() {
                let lit = self.pick_branch_lit(col);
                self.trail.level_starts.push(self.trail.entries.len());
                decisions += 1;
                let _ = self.enqueue_bound(lit, Reason::Decision);
                if self.bounds.cur_lb[col] < self.bounds.cur_ub[col] {
                    self.vsids.insert(col);
                }
            } else {
                lp_completions += 1;
                if let Some(sol) =
                    self.verify_complete_assignment(input, &mut lp_solver, lp_iters_used)
                {
                    found = Some(sol);
                    break;
                }
                if lp_completions >= MAX_LP_COMPLETIONS
                    || self
                        .learn_blocking_decision_clause()
                        .is_none_or(|(block, bt)| !self.apply_learned_clause(block, bt))
                {
                    break;
                }
            }
            while let Some(conf) = self.propagate() {
                conflicts += 1;
                if self.trail.cur_level() == 0
                    || conflicts >= MAX_CONFLICTS
                    || self.work_used >= self.work_cap
                {
                    break 'search;
                }
                let (learned, bt_level) = self.analyze_conflict(conf);
                if !self.apply_learned_clause(learned, bt_level) {
                    break 'search;
                }
            }
        }
        crate::work::add(self.work_used.max(1));
        found
    }

    #[inline]
    fn enqueue_bound(&mut self, lit: BoundLit, reason: Reason) -> bool {
        self.trail
            .enqueue_bound(&self.prob, &mut self.bounds, lit, reason)
    }

    fn pop_trail_entry(&mut self) -> Option<TrailEntry> {
        let entry = self.trail.entries.pop()?;
        let col = entry.col as usize;
        let (cur, level) = self.bounds.slot_mut(col, entry.is_lower);
        (*cur, *level) = (entry.old_bound, 0);
        if self.bounds.cur_lb[col] == self.bounds.cur_ub[col] {
            self.saved_phase[col] =
                i8::from(self.bounds.cur_lb[col] == self.bounds.global_ub[col]) * 2 - 1;
        } else {
            self.vsids.insert(col);
        }
        Some(entry)
    }

    fn backtrack_to(&mut self, target_level: u32) {
        self.trail.clear_queues();
        let target = target_level as usize;
        let Some(&cut) = self.trail.level_starts.get(target) else {
            return;
        };
        self.trail.level_starts.truncate(target);
        while self.trail.entries.len() > cut {
            let _ = self.pop_trail_entry();
        }
        for entry in &self.trail.entries {
            *self.bounds.slot_mut(entry.col as usize, entry.is_lower).1 = entry.level;
        }
    }

    fn propagate(&mut self) -> Option<Conflict> {
        loop {
            while let Some((col, falsified_is_lower)) = self.trail.watch_queue.pop_front() {
                let mut ctx = (&self.prob, &mut self.bounds, &mut self.trail);
                if let Some(cid) = self.db.propagate_watches(
                    (col, usize::from(falsified_is_lower)),
                    &mut self.work_used,
                    &mut ctx,
                    |(_, b, _), lit| (b.lit_is_true(lit), b.lit_is_false(lit)),
                    |(p, b, t), lit, cid| t.enqueue_bound(p, b, lit, Reason::Clause(cid as u32)),
                ) {
                    self.trail.clear_queues();
                    return Some(Conflict::Clause(cid));
                }
            }
            let row = self.trail.row_queue.pop_front()?;
            self.trail.in_row_queue[row] = false;
            if let Some(conf) = self.propagate_row(row) {
                self.trail.clear_queues();
                return Some(conf);
            }
        }
    }

    fn row_activities(&self, row: usize) -> (f64, f64) {
        let lp = self.prob.lp;
        let (want_min, want_max) = (self.prob.row_has_rhs[row], self.prob.row_has_lhs[row]);
        let (mut min_act, mut max_act) = (0.0_f64, 0.0_f64);
        for (col, coeff) in (lp.row_starts[row]..lp.row_starts[row + 1])
            .map(|pos| (lp.row_cols[pos], lp.row_vals[pos]))
            .filter(|&(_, coeff)| coeff != 0.0)
        {
            let (lo, hi) = if self.prob.is_discrete[col] {
                (
                    self.bounds.cur_lb[col] as f64,
                    self.bounds.cur_ub[col] as f64,
                )
            } else {
                (lp.col_lb[col], lp.col_ub[col])
            };
            let (min_b, max_b) = if coeff > 0.0 { (lo, hi) } else { (hi, lo) };
            if want_min {
                min_act += coeff * min_b;
            }
            if want_max {
                max_act += coeff * max_b;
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
        let (cl, cu) = (self.bounds.cur_lb[col], self.bounds.cur_ub[col]);
        if cl == cu {
            return None;
        }
        let lp = self.prob.lp;
        for (is_rhs, active, bound, act) in [
            (true, self.prob.row_has_rhs[row], lp.row_rhs[row], acts.0),
            (false, self.prob.row_has_lhs[row], lp.row_lhs[row], acts.1),
        ] {
            if !active || self.bounds.cur_lb[col] >= self.bounds.cur_ub[col] {
                continue;
            }
            let tighten_upper = (coeff > 0.0) == is_rhs;
            let ref_b = if tighten_upper { cl } else { cu };
            let slack = bound - (act - coeff * (ref_b as f64));
            let cur = (self.bounds.cur_lb[col], self.bounds.cur_ub[col]);
            if let Some(lit) = implied_bound_lit(col, slack, coeff, tighten_upper, cur)
                && !self.enqueue_bound(lit, Reason::Row(row as u32, is_rhs))
            {
                return Some(Conflict::Row(row, is_rhs));
            }
        }
        None
    }

    fn propagate_row(&mut self, row: usize) -> Option<Conflict> {
        let lp = self.prob.lp;
        let (start, end) = (lp.row_starts[row], lp.row_starts[row + 1]);
        self.work_used = self.work_used.saturating_add((end - start) as u64 + 1);
        let (min_act, max_act) = self.row_activities(row);
        let (rhs, lhs) = (lp.row_rhs[row], lp.row_lhs[row]);
        if self.prob.row_has_rhs[row] && min_act > rhs + FEAS_TOL * (1.0 + rhs.abs()) {
            return Some(Conflict::Row(row, true));
        }
        if self.prob.row_has_lhs[row] && max_act < lhs - FEAS_TOL * (1.0 + lhs.abs()) {
            return Some(Conflict::Row(row, false));
        }
        for pos in start..end {
            let (col, coeff) = (lp.row_cols[pos], lp.row_vals[pos]);
            if self.prob.is_discrete[col]
                && coeff.abs() > 1e-9
                && let Some(conf) = self.tighten_col_from_row(row, col, coeff, (min_act, max_act))
            {
                return Some(conf);
            }
        }
        None
    }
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
