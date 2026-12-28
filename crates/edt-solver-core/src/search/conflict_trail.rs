//! Bound-disjunction literals, node FBBT propagation trail, and Achterberg bound-widened
//! linear row infeasibility explanations.

use crate::lp::LpProblem;
use crate::problem::{MipProblem, VarType};
use crate::search::conflict::ConflictStore;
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
        if a.abs() <= 1e-12 {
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
        if a.abs() <= 1e-12 {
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
