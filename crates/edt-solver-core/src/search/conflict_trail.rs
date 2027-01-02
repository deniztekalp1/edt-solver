//! Bound-disjunction literals, node FBBT propagation trail, and Achterberg bound-widened
//! linear row infeasibility explanations.

use crate::index::ColIdx;
use crate::lp::LpProblem;
use crate::paranoia::DebugSolution;
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, VarType};
use crate::search::conflict::ConflictStore;
use crate::search::conflict::{ConflictPool, MAX_CONFLICT_CLAUSE_LEN};
use crate::search::conflict::{UipLearnResult, learn_farkas_uip_conflict};
use crate::search::fbbt::FbbtWork;
use crate::search::types::BoundChange;
use crate::search::{BOUND_TOL, FEAS_TOL};

/// A bound-disjunction literal representing `x[col] >= bound` (`is_lower = true`)
/// or `x[col] <= bound` (`is_lower = false`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct BoundDisjLit {
    pub(super) col: u32,
    pub(super) is_lower: bool,
    pub(super) bound: f64,
}

impl BoundDisjLit {
    #[inline]
    pub(super) fn from_bin_nogood(col: u32, forbid_val: bool) -> Self {
        if forbid_val {
            Self {
                col,
                is_lower: false,
                bound: 0.0,
            }
        } else {
            Self {
                col,
                is_lower: true,
                bound: 1.0,
            }
        }
    }

    #[inline]
    pub(super) fn is_falsified(self, lb: &[f64], ub: &[f64]) -> bool {
        let c = self.col as usize;
        if self.is_lower {
            ub[c] < self.bound - FEAS_TOL
        } else {
            lb[c] > self.bound + FEAS_TOL
        }
    }

    #[inline]
    pub(super) fn is_satisfied(self, lb: &[f64], ub: &[f64]) -> bool {
        let c = self.col as usize;
        if self.is_lower {
            lb[c] >= self.bound - BOUND_TOL
        } else {
            ub[c] <= self.bound + BOUND_TOL
        }
    }

    /// Returns `Some((col, forbid_val))` iff this literal is a canonical binary 0/1 literal.
    #[inline]
    pub(super) fn to_bin_nogood(self, reduced: &MipProblem) -> Option<(u32, bool)> {
        let c = self.col as usize;
        if c >= reduced.vars.len() || reduced.vars[c].var_type != VarType::Binary {
            return None;
        }
        if !self.is_lower && self.bound.abs() <= BOUND_TOL {
            Some((self.col, true))
        } else if self.is_lower && (self.bound - 1.0).abs() <= BOUND_TOL {
            Some((self.col, false))
        } else {
            None
        }
    }
}

/// Propagation reason recorded on the node FBBT trail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TrailReason {
    Decision,
    LocalCutoff,
    ObjectiveCutoff,
    Row { row_idx: usize, from_rhs: bool },
    BinaryClause(usize),
    GenClause(usize),
}

/// Single bound tightening entry recorded during node domain propagation.
#[derive(Debug, Clone, Copy)]
pub(super) struct TrailEntry {
    pub(super) col: u32,
    pub(super) is_lower: bool,
    pub(super) bound: f64,
    pub(super) prev_bound: f64,
    pub(super) decision_level: u32,
    pub(super) from_cutoff: bool,
    pub(super) reason: TrailReason,
}

/// Exact reason FBBT detected infeasibility on a node.
#[derive(Debug, Clone, Copy)]
pub(super) enum FbbtConflict {
    RowActivity { row_idx: usize, from_rhs: bool },
    BinaryClause { cid: usize },
    GenClause { gid: usize },
    DirectBound,
    ObjectiveCutoff,
}

/// Reusable node propagation trail with `O(1)` non-conflict recording and lazy level materialization.
pub(super) struct FbbtTrail {
    pub(super) entries: Vec<TrailEntry>,
    num_cols: usize,
    levels_ready: bool,
    pub(super) lb_level: Vec<u32>,
    pub(super) ub_level: Vec<u32>,
    pub(super) lb_cutoff: Vec<bool>,
    pub(super) ub_cutoff: Vec<bool>,
    pub(super) conflict: Option<FbbtConflict>,
}

impl FbbtTrail {
    pub(super) fn new(num_cols: usize) -> Self {
        Self {
            entries: Vec::with_capacity(64),
            num_cols,
            levels_ready: false,
            lb_level: Vec::new(),
            ub_level: Vec::new(),
            lb_cutoff: Vec::new(),
            ub_cutoff: Vec::new(),
            conflict: None,
        }
    }

    pub(super) fn clear(&mut self, num_cols: usize) {
        if self.levels_ready {
            for e in &self.entries {
                let c = e.col as usize;
                if c < self.lb_level.len() {
                    self.lb_level[c] = 0;
                    self.ub_level[c] = 0;
                    self.lb_cutoff[c] = false;
                    self.ub_cutoff[c] = false;
                }
            }
            self.levels_ready = false;
        }
        self.num_cols = num_cols;
        self.entries.clear();
        self.conflict = None;
    }

    #[inline]
    pub(super) fn is_levels_ready(&self) -> bool {
        self.levels_ready
    }

    #[inline]
    pub(super) fn num_cols(&self) -> usize {
        self.num_cols
    }

    #[inline]
    pub(super) fn push(&mut self, entry: TrailEntry) {
        self.entries.push(entry);
    }

    /// Lazily computes `decision_level` and `from_cutoff` for every propagated trail entry.
    /// Called only when a conflict actually occurs, avoiding `O(row_len^2)` work on normal nodes.
    pub(super) fn materialize_levels(&mut self, lp: &LpProblem, store: &ConflictStore) {
        if self.levels_ready {
            return;
        }
        let cols = self.num_cols.max(lp.num_cols);
        if self.lb_level.len() != cols {
            self.lb_level.resize(cols, 0);
            self.ub_level.resize(cols, 0);
            self.lb_cutoff.resize(cols, false);
            self.ub_cutoff.resize(cols, false);
            self.lb_level.fill(0);
            self.ub_level.fill(0);
            self.lb_cutoff.fill(false);
            self.ub_cutoff.fill(false);
        }
        let mut cached_row: Option<(usize, bool, u32, usize, u32, u32, usize)> = None;
        for idx in 0..self.entries.len() {
            let e = self.entries[idx];
            let c = e.col as usize;
            let (lvl, cut) = match e.reason {
                TrailReason::Decision => {
                    cached_row = None;
                    (e.decision_level, e.from_cutoff)
                }
                TrailReason::LocalCutoff | TrailReason::ObjectiveCutoff => {
                    cached_row = None;
                    (e.decision_level, true)
                }
                TrailReason::Row { row_idx, from_rhs } => {
                    let summary = match cached_row {
                        Some((r, fr, t1, t1c, t2, cc, ccol)) if r == row_idx && fr == from_rhs => {
                            (t1, t1c, t2, cc, ccol)
                        }
                        _ => {
                            let s = self.row_reason_summary(lp, row_idx, from_rhs);
                            cached_row = Some((row_idx, from_rhs, s.0, s.1, s.2, s.3, s.4));
                            s
                        }
                    };
                    let lvl = if c == summary.1 { summary.2 } else { summary.0 };
                    let cut = summary.3 > 1 || (summary.3 == 1 && summary.4 != c);
                    (lvl, cut)
                }
                TrailReason::BinaryClause(cid) => {
                    cached_row = None;
                    self.bin_clause_reason_meta(store.clause(cid), c)
                }
                TrailReason::GenClause(gid) => {
                    cached_row = None;
                    self.gen_clause_reason_meta(&store.gen_clause(gid).lits, c)
                }
            };
            self.entries[idx].decision_level = lvl;
            self.entries[idx].from_cutoff = cut;
            if c < self.lb_level.len() {
                if e.is_lower {
                    self.lb_level[c] = lvl;
                    self.lb_cutoff[c] = self.lb_cutoff[c] || cut;
                } else {
                    self.ub_level[c] = lvl;
                    self.ub_cutoff[c] = self.ub_cutoff[c] || cut;
                }
            }
        }
        self.levels_ready = true;
    }

    /// Computes `(top1_lvl, top1_col, top2_lvl, cut_cnt, cut_col)` over the contributing bounds
    /// of row `row_idx` in a single `O(row_len)` pass.
    fn row_reason_summary(
        &self,
        lp: &LpProblem,
        row_idx: usize,
        from_rhs: bool,
    ) -> (u32, usize, u32, u32, usize) {
        let mut top1_lvl = 0u32;
        let mut top1_col = usize::MAX;
        let mut top2_lvl = 0u32;
        let mut cut_cnt = 0u32;
        let mut cut_col = usize::MAX;
        let sign = if from_rhs { 1.0 } else { -1.0 };
        for pos in lp.row_starts[row_idx]..lp.row_starts[row_idx + 1] {
            let j = lp.row_cols[pos];
            let a = sign * lp.row_vals[pos];
            let (lvl, cut) = if a > 1e-12 {
                (self.lb_level[j], self.lb_cutoff[j])
            } else if a < -1e-12 {
                (self.ub_level[j], self.ub_cutoff[j])
            } else {
                continue;
            };
            if lvl > top1_lvl {
                top2_lvl = top1_lvl;
                top1_lvl = lvl;
                top1_col = j;
            } else if lvl > top2_lvl {
                top2_lvl = lvl;
            }
            if cut {
                cut_cnt = cut_cnt.saturating_add(1);
                cut_col = j;
            }
        }
        (top1_lvl, top1_col, top2_lvl, cut_cnt, cut_col)
    }

    /// Computes `(max_level, any_cutoff)` over all falsified literals of a binary clause.
    fn bin_clause_reason_meta(&self, clause: &[(u32, bool)], skip_col: usize) -> (u32, bool) {
        let mut max_lvl = 0u32;
        let mut any_cut = false;
        for &(lc_u32, forbid_val) in clause {
            let lc = lc_u32 as usize;
            if lc == skip_col {
                continue;
            }
            if forbid_val {
                max_lvl = max_lvl.max(self.lb_level[lc]);
                any_cut |= self.lb_cutoff[lc];
            } else {
                max_lvl = max_lvl.max(self.ub_level[lc]);
                any_cut |= self.ub_cutoff[lc];
            }
        }
        (max_lvl, any_cut)
    }

    /// Computes `(max_level, any_cutoff)` over all falsified literals of a general bound disjunction.
    fn gen_clause_reason_meta(&self, lits: &[BoundDisjLit], skip_col: usize) -> (u32, bool) {
        let mut max_lvl = 0u32;
        let mut any_cut = false;
        for lit in lits {
            let lc = lit.col as usize;
            if lc == skip_col {
                continue;
            }
            if lit.is_lower {
                max_lvl = max_lvl.max(self.ub_level[lc]);
                any_cut |= self.ub_cutoff[lc];
            } else {
                max_lvl = max_lvl.max(self.lb_level[lc]);
                any_cut |= self.lb_cutoff[lc];
            }
        }
        (max_lvl, any_cut)
    }
}

/// Applies `[root_lb, root_ub]` + `changes` into `[node_lb, node_ub]` while recording
/// decision entries onto `trail`. Returns `false` if a direct domain contradiction occurs.
pub(super) fn apply_node_bounds_trailed(
    root_lb: &[f64],
    root_ub: &[f64],
    changes: &[BoundChange],
    node_lb: &mut [f64],
    node_ub: &mut [f64],
    trail: &mut FbbtTrail,
) -> bool {
    node_lb.copy_from_slice(root_lb);
    node_ub.copy_from_slice(root_ub);
    trail.clear(root_lb.len());
    apply_suffix_bounds_trailed(changes, 0, node_lb, node_ub, trail)
}

/// Applies incremental `suffix` bound changes onto an already-propagated parent state
/// `(node_lb, node_ub, trail)` starting at decision level `base_level + 1`.
/// Returns `false` if a direct domain contradiction occurs.
pub(super) fn apply_suffix_bounds_trailed(
    suffix: &[BoundChange],
    base_level: u32,
    node_lb: &mut [f64],
    node_ub: &mut [f64],
    trail: &mut FbbtTrail,
) -> bool {
    debug_assert!(!trail.levels_ready);
    trail.conflict = None;
    for (idx, bc) in suffix.iter().enumerate() {
        let c = bc.col as usize;
        let level = base_level.saturating_add((idx + 1) as u32);
        let reason = if bc.from_rc_fix {
            TrailReason::LocalCutoff
        } else {
            TrailReason::Decision
        };
        if bc.is_lower {
            if bc.bound > node_lb[c] + BOUND_TOL {
                let prev = node_lb[c];
                node_lb[c] = bc.bound;
                trail.push(TrailEntry {
                    col: bc.col,
                    is_lower: true,
                    bound: bc.bound,
                    prev_bound: prev,
                    decision_level: level,
                    from_cutoff: bc.from_rc_fix,
                    reason,
                });
            }
        } else if bc.bound < node_ub[c] - BOUND_TOL {
            let prev = node_ub[c];
            node_ub[c] = bc.bound;
            trail.push(TrailEntry {
                col: bc.col,
                is_lower: false,
                bound: bc.bound,
                prev_bound: prev,
                decision_level: level,
                from_cutoff: bc.from_rc_fix,
                reason,
            });
        }
        if node_lb[c] > node_ub[c] + BOUND_TOL {
            trail.conflict = Some(FbbtConflict::DirectBound);
            return false;
        }
    }
    true
}

struct LinearCand {
    col: usize,
    lit_is_lower: bool,
    cur_bnd: f64,
    root_bnd: f64,
    abs_a: f64,
    gain: f64,
}

struct CollectedLinear {
    cur_min_act: f64,
    abs_act_sum: f64,
    cands: Vec<LinearCand>,
}

fn collect_linear_candidates(
    reduced: &MipProblem,
    terms: impl Iterator<Item = (usize, f64)>,
    rhs: f64,
    root_bounds: (&[f64], &[f64]),
    cur_bounds: (&[f64], &[f64]),
    forced: Option<(usize, bool, f64)>,
) -> Option<CollectedLinear> {
    let (root_lb, root_ub) = root_bounds;
    let (cur_lb, cur_ub) = cur_bounds;
    let mut cur_min_act = 0.0_f64;
    let mut abs_act_sum = rhs.abs();
    let mut cands: Vec<LinearCand> = Vec::new();

    for (j, a) in terms {
        if a == 0.0 {
            continue;
        }
        let is_forced = forced.is_some_and(|(fc, _, _)| fc == j);
        let (eff_bnd, root_bnd, lit_is_lower, abs_a) = if a > 0.0 {
            let eff = match forced {
                Some((fc, true, fb)) if fc == j => fb,
                _ => cur_lb[j],
            };
            (eff, root_lb[j], false, a)
        } else {
            let eff = match forced {
                Some((fc, false, fb)) if fc == j => fb,
                _ => cur_ub[j],
            };
            (eff, root_ub[j], true, -a)
        };
        if !eff_bnd.is_finite() {
            return None;
        }
        let is_int = matches!(reduced.vars[j].var_type, VarType::Binary | VarType::Integer);
        let tightened = if a > 0.0 {
            !root_bnd.is_finite() || eff_bnd > root_bnd + BOUND_TOL
        } else {
            !root_bnd.is_finite() || eff_bnd < root_bnd - BOUND_TOL
        };
        if !is_forced && tightened {
            if !is_int {
                if !root_bnd.is_finite() {
                    return None;
                }
                cur_min_act += a * root_bnd;
                abs_act_sum += abs_a * root_bnd.abs().max(1.0);
                continue;
            }
            let int_bnd = eff_bnd.round();
            if (eff_bnd - int_bnd).abs() > 1e-5 {
                return None;
            }
            let gain = if root_bnd.is_finite() {
                abs_a * (int_bnd - root_bnd).abs()
            } else {
                f64::INFINITY
            };
            cur_min_act += a * int_bnd;
            abs_act_sum += abs_a * int_bnd.abs().max(1.0);
            cands.push(LinearCand {
                col: j,
                lit_is_lower,
                cur_bnd: int_bnd,
                root_bnd,
                abs_a,
                gain,
            });
        } else {
            cur_min_act += a * eff_bnd;
            abs_act_sum += abs_a * eff_bnd.abs().max(1.0);
        }
    }
    Some(CollectedLinear {
        cur_min_act,
        abs_act_sum,
        cands,
    })
}

fn widen_linear_candidates(
    cands: &mut [LinearCand],
    cur_min_act: f64,
    rhs: f64,
    tol: f64,
) -> Vec<bool> {
    cands.sort_by(|a, b| {
        b.gain
            .total_cmp(&a.gain)
            .then_with(|| b.abs_a.total_cmp(&a.abs_a))
            .then_with(|| a.col.cmp(&b.col))
    });
    let mut kept = vec![true; cands.len()];
    let mut act = cur_min_act;
    for i in (0..cands.len()).rev() {
        let avail = act - rhs - tol;
        if avail <= 0.0 {
            break;
        }
        let c = &mut cands[i];
        if c.root_bnd.is_finite() {
            let full_cost = c.abs_a * (c.cur_bnd - c.root_bnd).abs();
            if full_cost < avail {
                kept[i] = false;
                act -= full_cost;
                continue;
            }
        }
        let max_steps = if c.root_bnd.is_finite() {
            (c.cur_bnd - c.root_bnd).abs().floor()
        } else {
            1e9
        };
        let delta = ((avail - 1e-12) / c.abs_a).floor().min(max_steps);
        if delta >= 1.0 {
            if c.lit_is_lower {
                c.cur_bnd += delta;
            } else {
                c.cur_bnd -= delta;
            }
            act -= c.abs_a * delta;
            if c.root_bnd.is_finite() && (c.cur_bnd - c.root_bnd).abs() <= BOUND_TOL {
                kept[i] = false;
            }
        }
    }
    kept
}

fn verify_linear_candidates(
    terms: impl Iterator<Item = (usize, f64)>,
    rhs: f64,
    root_bounds: (&[f64], &[f64]),
    forced: Option<(usize, bool, f64)>,
    cands: &[LinearCand],
    kept: &[bool],
) -> bool {
    let (root_lb, root_ub) = root_bounds;
    let mut verified_act = 0.0_f64;
    let mut verified_abs = rhs.abs();
    for (j, a) in terms {
        if a == 0.0 {
            continue;
        }
        let bnd = if let Some((fc, f_is_lb, fb)) = forced
            && fc == j
            && ((a > 0.0 && f_is_lb) || (a < 0.0 && !f_is_lb))
        {
            fb
        } else if let Some(pos) = cands.iter().position(|c| c.col == j)
            && kept[pos]
        {
            cands[pos].cur_bnd
        } else if a > 0.0 {
            root_lb[j]
        } else {
            root_ub[j]
        };
        if !bnd.is_finite() {
            return false;
        }
        verified_act += a * bnd;
        verified_abs += a.abs() * bnd.abs().max(1.0);
    }
    let verify_tol = 1e-5 * (1.0 + rhs.abs() + verified_act.abs() + 1e-3 * verified_abs);
    verified_act - rhs > verify_tol
}

/// Extracts a globally valid, Achterberg bound-widened disjunction from `sum a_k x_k <= rhs`
/// violated under `(cur_lb, cur_ub)` (optionally overriding `forced_col` with `forced_bnd`).
pub(super) fn explain_linear_infeasibility(
    reduced: &MipProblem,
    terms: impl Iterator<Item = (usize, f64)> + Clone,
    rhs: f64,
    root_bounds: (&[f64], &[f64]),
    cur_bounds: (&[f64], &[f64]),
    forced: Option<(usize, bool, f64)>,
) -> Option<Vec<BoundDisjLit>> {
    if !rhs.is_finite() {
        return None;
    }
    let mut col_lin =
        collect_linear_candidates(reduced, terms.clone(), rhs, root_bounds, cur_bounds, forced)?;
    let tol = 1e-5 * (1.0 + rhs.abs() + col_lin.cur_min_act.abs() + 1e-3 * col_lin.abs_act_sum);
    if col_lin.cur_min_act - rhs <= tol {
        return None;
    }
    let kept = widen_linear_candidates(&mut col_lin.cands, col_lin.cur_min_act, rhs, tol);
    if !verify_linear_candidates(terms, rhs, root_bounds, forced, &col_lin.cands, &kept) {
        return None;
    }
    let mut out = Vec::new();
    for (c, &k) in col_lin.cands.iter().zip(&kept) {
        if !k {
            continue;
        }
        let bound = if c.lit_is_lower {
            c.cur_bnd + 1.0
        } else {
            c.cur_bnd - 1.0
        };
        out.push(BoundDisjLit {
            col: c.col as u32,
            is_lower: c.lit_is_lower,
            bound,
        });
    }
    Some(out)
}

/// Reusable scratch buffers for Farkas dual-ray conflict analysis and FBBT conflict shrinking.
pub(super) struct ConflictWorkspace {
    pub(super) work_lb: Vec<f64>,
    pub(super) work_ub: Vec<f64>,
    dense: Vec<f64>,
    mark: Vec<u32>,
    idx: Vec<usize>,
    stamp: u32,
}

impl ConflictWorkspace {
    pub(super) fn new(root_lb: &[f64], root_ub: &[f64]) -> Self {
        let n = root_lb.len();
        Self {
            work_lb: root_lb.to_vec(),
            work_ub: root_ub.to_vec(),
            dense: vec![0.0; n],
            mark: vec![0; n],
            idx: Vec::new(),
            stamp: 1,
        }
    }

    pub(super) fn dense_terms(&self) -> impl Iterator<Item = (usize, f64)> + Clone + '_ {
        self.idx.iter().map(|&j| (j, self.dense[j]))
    }

    fn clear_dense(&mut self) {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.mark.fill(0);
            self.stamp = 1;
        }
        self.idx.clear();
    }

    fn add_dense(&mut self, col: usize, val: f64) {
        if self.mark[col] == self.stamp {
            self.dense[col] += val;
        } else {
            self.mark[col] = self.stamp;
            self.dense[col] = val;
            self.idx.push(col);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FarkasLearnResult {
    NoClause,
    ClauseAdded,
    UnitFixed,
    GlobalInfeasible,
}

/// Shared read-only model context for conflict learning.
pub(super) struct ConflictModel<'a> {
    pub(super) reduced: &'a MipProblem,
    pub(super) map: &'a PresolveMap,
    pub(super) lp: &'a LpProblem,
    pub(super) debug_sol: Option<&'a DebugSolution>,
}

struct FarkasCands {
    global_min_act: f64,
    abs_act_sum: f64,
    total_gain: f64,
    cands: Vec<(u32, bool, f64)>,
}

fn collect_farkas_candidates(
    reduced: &MipProblem,
    ws: &ConflictWorkspace,
    root_bounds: (&[f64], &[f64]),
    node_bounds: (&[f64], &[f64]),
    abs_b_sum: f64,
) -> Option<FarkasCands> {
    let (root_lb, root_ub) = root_bounds;
    let (node_lb, node_ub) = node_bounds;
    let (mut global_min_act, mut abs_act_sum, mut total_gain) = (0.0_f64, abs_b_sum, 0.0_f64);
    let mut cands: Vec<(u32, bool, f64)> = Vec::new();
    for &j in &ws.idx {
        let aj = ws.dense[j];
        if aj == 0.0 {
            continue;
        }
        let unfixed =
            reduced.vars[j].var_type == VarType::Binary && root_lb[j] < 0.5 && root_ub[j] > 0.5;
        let (root_bnd, lit_gain) = if aj > 0.0 {
            if !root_lb[j].is_finite() {
                return None;
            }
            (
                root_lb[j],
                (unfixed && node_lb[j] > 0.5).then(|| (true, aj * (1.0 - root_lb[j]))),
            )
        } else {
            if !root_ub[j].is_finite() {
                return None;
            }
            (
                root_ub[j],
                (unfixed && node_ub[j] < 0.5).then(|| (false, (-aj) * root_ub[j])),
            )
        };
        global_min_act += aj * root_bnd;
        abs_act_sum += aj.abs() * root_bnd.abs().max(1.0);
        if let Some((val, gain)) = lit_gain
            && gain > 1e-12
        {
            cands.push((j as u32, val, gain));
            total_gain += gain;
        }
    }
    Some(FarkasCands {
        global_min_act,
        abs_act_sum,
        total_gain,
        cands,
    })
}

/// Extracts a minimized global binary or general-integer 1-UIP conflict clause / unit fixing
/// from an LP Farkas dual ray.
pub(super) fn learn_farkas_conflict(
    model: &ConflictModel<'_>,
    ray: &[(usize, f64)],
    root_bounds: (&mut [f64], &mut [f64]),
    node_bounds: (&[f64], &[f64]),
    trail: Option<&mut FbbtTrail>,
    ws: &mut ConflictWorkspace,
    conflicts: &mut ConflictPool,
) -> FarkasLearnResult {
    let (root_lb, root_ub) = root_bounds;
    let Some((b, abs_b_sum)) = accumulate_farkas_ray(model.lp, ray, ws) else {
        return FarkasLearnResult::NoClause;
    };
    if let Some(mut fc) = collect_farkas_candidates(
        model.reduced,
        ws,
        (root_lb, root_ub),
        node_bounds,
        abs_b_sum,
    ) {
        let node_min_act = fc.global_min_act + fc.total_gain;
        let tol = 1e-5
            * (1.0
                + b.abs()
                + fc.global_min_act.abs()
                + node_min_act.abs()
                + 1e-3 * fc.abs_act_sum);
        if b - fc.global_min_act < -tol {
            verify_farkas_ineq_paranoia(model, ws, b, "farkas_global_infeasible");
            return FarkasLearnResult::GlobalInfeasible;
        }
        if b - node_min_act < -tol && !fc.cands.is_empty() {
            fc.cands.sort_by(|a, b_item| {
                b_item
                    .2
                    .total_cmp(&a.2)
                    .then_with(|| {
                        conflicts
                            .normalized_activity(b_item.0 as usize)
                            .total_cmp(&conflicts.normalized_activity(a.0 as usize))
                    })
                    .then_with(|| a.0.cmp(&b_item.0))
            });
            if b - (fc.global_min_act + fc.cands[0].2) < -tol {
                let mut units = Vec::new();
                for &(col, val, gain) in &fc.cands {
                    if b - (fc.global_min_act + gain) < -tol {
                        apply_unit_conflict(model, (col, val), root_lb, root_ub, "farkas_unit");
                        conflicts.notify_root_fix(col as usize, root_lb, root_ub);
                        units.push((col, val));
                    }
                }
                conflicts.bump_literals(&units);
                return FarkasLearnResult::UnitFixed;
            }
            let lits = minimize_farkas_literals(&fc.cands, fc.global_min_act, b, tol);
            if lits.len() >= 2 && lits.len() <= MAX_CONFLICT_CLAUSE_LEN {
                verify_clause_paranoia(model, &lits, "farkas_conflict_clause");
                return if conflicts.add_clause(lits) {
                    FarkasLearnResult::ClauseAdded
                } else {
                    FarkasLearnResult::NoClause
                };
            }
        }
    }

    match learn_farkas_uip_conflict(
        model,
        ws,
        b,
        (root_lb, root_ub),
        node_bounds,
        trail,
        conflicts,
    ) {
        UipLearnResult::GlobalInfeasible => FarkasLearnResult::GlobalInfeasible,
        UipLearnResult::UnitFixed => FarkasLearnResult::UnitFixed,
        UipLearnResult::ClauseAdded => FarkasLearnResult::ClauseAdded,
        UipLearnResult::NoClause => FarkasLearnResult::NoClause,
    }
}

fn minimize_farkas_literals(
    cands: &[(u32, bool, f64)],
    global_min_act: f64,
    rhs: f64,
    tol: f64,
) -> Vec<(u32, bool)> {
    let total_gain: f64 = cands.iter().map(|c| c.2).sum();
    let mut slack = rhs - (global_min_act + total_gain);
    if slack >= -tol {
        return Vec::new();
    }
    let mut keep = vec![true; cands.len()];
    for i in (0..cands.len()).rev() {
        let relaxed_slack = slack + cands[i].2;
        if relaxed_slack < -tol {
            keep[i] = false;
            slack = relaxed_slack;
        }
    }
    let mut verified_act = global_min_act
        + cands
            .iter()
            .zip(&keep)
            .filter_map(|(c, &k)| k.then_some(c.2))
            .sum::<f64>();
    if rhs - verified_act >= -tol {
        for (c, k) in cands.iter().zip(&mut keep) {
            if !*k {
                *k = true;
                verified_act += c.2;
                if rhs - verified_act < -tol {
                    break;
                }
            }
        }
        if rhs - verified_act >= -tol {
            return Vec::new();
        }
    }
    cands
        .iter()
        .zip(&keep)
        .filter_map(|(&(col, val, _), &k)| k.then_some((col, val)))
        .collect()
}

fn accumulate_farkas_ray(
    lp: &LpProblem,
    ray: &[(usize, f64)],
    ws: &mut ConflictWorkspace,
) -> Option<(f64, f64)> {
    let max_y = ray.iter().map(|&(_, y)| y.abs()).fold(0.0_f64, f64::max);
    if max_y <= 1e-12 || !max_y.is_finite() {
        return None;
    }
    let inv_max_y = 1.0 / max_y;
    ws.clear_dense();
    let (mut b, mut abs_b_sum) = (0.0_f64, 0.0_f64);
    let mut work = ray.len() as u64;
    for &(r, raw_y) in ray {
        if r >= lp.num_rows {
            crate::work::add(work.max(1));
            return None;
        }
        let yr = raw_y * inv_max_y;
        if yr.abs() <= 1e-12 {
            continue;
        }
        let side = if yr > 0.0 {
            lp.row_rhs[r]
        } else {
            lp.row_lhs[r]
        };
        let term = yr * side;
        if !side.is_finite() || !term.is_finite() {
            crate::work::add(work.max(1));
            return None;
        }
        b += term;
        abs_b_sum += term.abs();
        work = work.saturating_add((lp.row_starts[r + 1] - lp.row_starts[r]) as u64);
        for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
            ws.add_dense(lp.row_cols[pos], yr * lp.row_vals[pos]);
        }
    }
    crate::work::add(work.max(1));
    (b.is_finite() && !ws.idx.is_empty()).then_some((b, abs_b_sum))
}

/// Extracts and minimizes a globally valid binary conflict clause from an infeasible node.
pub(super) fn learn_conflict_from_node(
    model: &ConflictModel<'_>,
    root_lb: &mut [f64],
    root_ub: &mut [f64],
    changes: &[BoundChange],
    fbbt_failed: bool,
    ws: &mut ConflictWorkspace,
    fbbt_and_pool: (&mut FbbtWork, &mut ConflictPool),
) -> bool {
    let (fbbt, conflicts) = fbbt_and_pool;
    if changes.is_empty() || changes.len() > MAX_CONFLICT_CLAUSE_LEN {
        return false;
    }
    crate::work::add(changes.len() as u64);
    let mut lits: Vec<(u32, bool)> = Vec::with_capacity(changes.len());
    for bc in changes {
        let c = bc.col as usize;
        if bc.from_rc_fix || model.reduced.vars[c].var_type != VarType::Binary {
            return false;
        }
        let val = if bc.is_lower && bc.bound >= 0.5 {
            true
        } else if !bc.is_lower && bc.bound <= 0.5 {
            false
        } else {
            return false;
        };
        if (val && root_ub[c] < 0.5) || (!val && root_lb[c] > 0.5) {
            return false;
        }
        if (val && root_lb[c] > 0.5) || (!val && root_ub[c] < 0.5) {
            continue;
        }
        if let Some(&(_, prev_v)) = lits.iter().find(|&&(col, _)| col == bc.col) {
            if prev_v != val {
                return false;
            }
            continue;
        }
        lits.push((bc.col, val));
    }
    if lits.is_empty() {
        return false;
    }
    if fbbt_failed {
        let mut idx = 0usize;
        while idx < lits.len() && lits.len() > 1 {
            let removed = lits.remove(idx);
            ws.work_lb.copy_from_slice(root_lb);
            ws.work_ub.copy_from_slice(root_ub);
            let still_infeas = !fbbt.propagate_from_literals(
                model.reduced,
                model.lp,
                &mut ws.work_lb,
                &mut ws.work_ub,
                &lits,
                conflicts,
            );
            if !still_infeas {
                lits.insert(idx, removed);
                idx += 1;
            }
        }
    }
    if lits.len() == 1 {
        apply_unit_conflict(model, lits[0], root_lb, root_ub, "conflict_unit");
        conflicts.notify_root_fix(lits[0].0 as usize, root_lb, root_ub);
        conflicts.bump_literals(&lits);
        return true;
    }
    if lits.len() <= MAX_CONFLICT_CLAUSE_LEN {
        verify_clause_paranoia(model, &lits, "conflict_clause");
        conflicts.add_clause(lits);
    }
    false
}

pub(super) fn apply_unit_conflict(
    model: &ConflictModel<'_>,
    lit: (u32, bool),
    root_lb: &mut [f64],
    root_ub: &mut [f64],
    label: &str,
) {
    let (c, forbid_val) = (lit.0 as usize, lit.1);
    let (new_lb, new_ub) = if forbid_val {
        (root_lb[c], root_ub[c].min(0.0))
    } else {
        (root_lb[c].max(1.0), root_ub[c])
    };
    if let Some(dbg) = model.debug_sol {
        let orig_c = ColIdx(model.map.reduced_to_orig[c] as u32);
        dbg.check_var_bound(orig_c, new_lb, new_ub, label);
    }
    root_lb[c] = new_lb;
    root_ub[c] = new_ub;
}

fn verify_farkas_ineq_paranoia(
    model: &ConflictModel<'_>,
    ws: &ConflictWorkspace,
    rhs: f64,
    label: &str,
) {
    let Some(dbg) = model.debug_sol else { return };
    let (cols, vals): (Vec<_>, Vec<_>) = ws
        .idx
        .iter()
        .filter_map(|&j| {
            let aj = ws.dense[j];
            (aj != 0.0).then_some((ColIdx(model.map.reduced_to_orig[j] as u32), aj))
        })
        .unzip();
    dbg.check_le_cut(&cols, &vals, rhs, label);
}

pub(super) fn verify_clause_paranoia(model: &ConflictModel<'_>, lits: &[(u32, bool)], label: &str) {
    let Some(dbg) = model.debug_sol else { return };
    let zero_cnt = lits.iter().filter(|&&(_, fv)| !fv).count();
    let (cols, vals): (Vec<_>, Vec<_>) = lits
        .iter()
        .map(|&(c, fv)| {
            let orig = ColIdx(model.map.reduced_to_orig[c as usize] as u32);
            (orig, if fv { 1.0 } else { -1.0 })
        })
        .unzip();
    let rhs = ((lits.len() - 1) as f64) - (zero_cnt as f64);
    dbg.check_le_cut(&cols, &vals, rhs, label);
}

pub(super) fn verify_gen_clause_paranoia(
    model: &ConflictModel<'_>,
    lits: &[BoundDisjLit],
    label: &str,
) {
    let Some(dbg) = model.debug_sol else { return };
    let raw: Vec<(u32, bool, f64)> = lits.iter().map(|l| (l.col, l.is_lower, l.bound)).collect();
    dbg.check_bound_disjunction(&model.map.reduced_to_orig, &raw, label);
}
