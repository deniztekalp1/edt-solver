//! Shared cut-separation kernel primitives: O(1)-clear stamp sets, sparse row
//! operations, safe bound relaxation, minimal-cover pruning, and pair-occurrence graphs.

use std::cmp::Ordering;

use crate::cuts::Cut;
use crate::cuts::pool::{CutContext, DenseAcc, lit_is_neg, lit_var};
use crate::lp::LpProblem;

pub(super) struct StampSet {
    mark: Vec<u32>,
    stamp: u32,
}

impl StampSet {
    pub(super) fn new(len: usize) -> Self {
        Self {
            mark: vec![0; len],
            stamp: 1,
        }
    }

    pub(super) fn clear(&mut self) {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.mark.fill(0);
            self.stamp = 1;
        }
    }

    pub(super) fn contains(&self, idx: usize) -> bool {
        self.mark[idx] == self.stamp
    }

    pub(super) fn mark(&mut self, idx: usize) {
        self.mark[idx] = self.stamp;
    }

    pub(super) fn insert(&mut self, idx: usize) -> bool {
        let fresh = self.mark[idx] != self.stamp;
        self.mark[idx] = self.stamp;
        fresh
    }

    pub(super) fn raw(&self) -> (&[u32], u32) {
        (&self.mark, self.stamp)
    }
}

#[derive(Clone, Copy)]
pub(super) enum ColPairOcc {
    None,
    One(usize, f64),
    Two((usize, f64), (usize, f64)),
    Many,
}

impl ColPairOcc {
    pub(super) fn record(&mut self, node: usize, val: f64) {
        *self = match *self {
            Self::None => Self::One(node, val),
            Self::One(n1, v1) if n1 != node => Self::Two((n1, v1), (node, val)),
            Self::One(n1, v1) => Self::One(n1, v1),
            Self::Two(..) | Self::Many => Self::Many,
        };
    }
}

pub(super) fn is_eq_row(lp: &LpProblem, r: usize) -> bool {
    lp.row_lhs[r].is_finite()
        && lp.row_rhs[r].is_finite()
        && (lp.row_rhs[r] - lp.row_lhs[r]).abs() <= 1e-9
}

pub(super) fn is_cont_away_from_bound(lp: &LpProblem, c: usize, x: f64) -> bool {
    let (lb, ub) = (lp.col_lb[c], lp.col_ub[c]);
    (!lb.is_finite() || (x - lb) > 1e-5) && (!ub.is_finite() || (ub - x) > 1e-5)
}

pub(super) fn dist_from_lb(lp: &LpProblem, c: usize, x: f64) -> f64 {
    if lp.col_lb[c].is_finite() {
        (x - lp.col_lb[c]).max(0.0)
    } else {
        x.abs() + 1.0
    }
}

pub(super) fn row_sides(lp: &LpProblem, r: usize) -> [(u8, f64, f64); 2] {
    [(0u8, 1.0, lp.row_rhs[r]), (1u8, -1.0, -lp.row_lhs[r])]
}

pub(super) fn for_each_finite_row_side(lp: &LpProblem, r: usize, mut f: impl FnMut(u8, f64, f64)) {
    for (dir, sign, rhs) in row_sides(lp, r) {
        if rhs.is_finite() {
            f(dir, sign, rhs);
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct RowSideCand {
    pub(super) row: usize,
    pub(super) dir: u8,
    pub(super) sign: f64,
    pub(super) raw_rhs: f64,
    pub(super) len: usize,
    pub(super) is_tight: bool,
    pub(super) flag: bool,
    pub(super) rel_slack: f64,
}

pub(super) fn collect_row_side_cands(
    ctx: &CutContext<'_>,
    min_len: usize,
    use_flag: bool,
    mut inspect_row: impl FnMut(usize, usize, usize) -> Option<(f64, bool)>,
    mut keep_side: impl FnMut(&RowSideCand) -> bool,
) -> Vec<RowSideCand> {
    let lp = ctx.lp;
    let mut cands = Vec::new();
    for r in 0..ctx.orig_num_rows {
        let (start, end) = (lp.row_starts[r], lp.row_starts[r + 1]);
        let len = end - start;
        if len < min_len {
            continue;
        }
        let Some((row_act, flag)) = inspect_row(r, start, end) else {
            continue;
        };
        for_each_finite_row_side(lp, r, |dir, sign, raw_rhs| {
            let slack = raw_rhs - sign * row_act;
            let scale = 1.0 + raw_rhs.abs();
            let cand = RowSideCand {
                row: r,
                dir,
                sign,
                raw_rhs,
                len,
                is_tight: slack <= 1e-2 * scale,
                flag,
                rel_slack: (slack / scale).max(0.0),
            };
            if keep_side(&cand) {
                cands.push(cand);
            }
        });
    }
    cands.sort_by(|a, b| {
        b.is_tight
            .cmp(&a.is_tight)
            .then_with(|| {
                if use_flag {
                    b.flag.cmp(&a.flag)
                } else {
                    Ordering::Equal
                }
            })
            .then_with(|| (b.rel_slack <= 1e-5).cmp(&(a.rel_slack <= 1e-5)))
            .then_with(|| a.len.cmp(&b.len))
            .then_with(|| a.rel_slack.total_cmp(&b.rel_slack))
            .then_with(|| a.row.cmp(&b.row))
            .then_with(|| a.dir.cmp(&b.dir))
    });
    cands
}

pub(super) fn add_scaled_row(lp: &LpProblem, acc: &mut DenseAcc, r: usize, scale: f64) {
    for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
        acc.add(lp.row_cols[pos], scale * lp.row_vals[pos]);
    }
}

pub(super) fn exact_cancel_mult(a_base: f64, a_r2: f64) -> f64 {
    if a_base.to_bits() == (-a_r2).to_bits() {
        1.0
    } else if a_base.to_bits() == a_r2.to_bits() {
        -1.0
    } else {
        -a_base / a_r2
    }
}

/// Computes `mult` to cancel `a_base + mult * a_r2 = 0`, nudging by up to 2 ULPs so
/// any IEEE-754 residual lands on the bounded side of variable `c`.
pub(super) fn exact_safe_cancel_mult(lp: &LpProblem, c: usize, a_base: f64, a_r2: f64) -> f64 {
    let mut mult = exact_cancel_mult(a_base, a_r2);
    let (lb_fin, ub_fin) = (lp.col_lb[c].is_finite(), lp.col_ub[c].is_finite());
    if !mult.is_finite() || mult == 0.0 || lb_fin == ub_fin {
        return mult;
    }
    for _ in 0..2 {
        let resid = a_base + mult * a_r2;
        if (lb_fin && resid >= 0.0) || (!lb_fin && resid <= 0.0) {
            break;
        }
        mult = if (a_r2 > 0.0) == lb_fin {
            mult.next_up()
        } else {
            mult.next_down()
        };
    }
    mult
}

pub(super) fn min_bound_for_le(lp: &LpProblem, col: usize, coeff: f64) -> f64 {
    if coeff > 0.0 {
        lp.col_lb[col]
    } else {
        lp.col_ub[col]
    }
}

pub(super) fn max_bound_for_le(lp: &LpProblem, col: usize, coeff: f64) -> f64 {
    if coeff > 0.0 {
        lp.col_ub[col]
    } else {
        lp.col_lb[col]
    }
}

pub(super) fn relax_term_to_bound(lp: &LpProblem, col: usize, coeff: f64, rhs: &mut f64) -> bool {
    let bnd = min_bound_for_le(lp, col, coeff);
    if bnd.is_finite() {
        *rhs -= coeff * bnd;
        true
    } else {
        false
    }
}

pub(super) fn safe_retain_nonzero(
    lp: &LpProblem,
    acc: &mut DenseAcc,
    cur_rhs: &mut f64,
    tol: f64,
) -> bool {
    let (mut max_abs, mut min_abs) = (0.0_f64, f64::INFINITY);
    for &c in &acc.idx {
        let v = acc.vals[c];
        if !v.is_finite() {
            return false;
        }
        if v == 0.0 || (v.abs() <= tol && relax_term_to_bound(lp, c, v, cur_rhs)) {
            acc.vals[c] = 0.0;
            continue;
        }
        max_abs = max_abs.max(v.abs());
        min_abs = min_abs.min(v.abs());
    }
    acc.retain_nonzero(0.0);
    !acc.idx.is_empty()
        && cur_rhs.is_finite()
        && max_abs > 1e-12
        && min_abs > 0.0
        && (max_abs / min_abs) <= 1e7
}

pub(super) fn add_lit_term(cut_acc: &mut DenseAcc, lit: usize, coeff: f64, rhs: &mut f64) {
    let col = lit_var(lit);
    if lit_is_neg(lit) {
        cut_acc.add(col, -coeff);
        *rhs -= coeff;
    } else {
        cut_acc.add(col, coeff);
    }
}

pub(super) fn update_best_cut(best: &mut Option<Cut>, cand: Option<Cut>) {
    if let Some(cut) = cand
        && best
            .as_ref()
            .is_none_or(|prev| cut.efficacy > prev.efficacy)
    {
        *best = Some(cut);
    }
}

pub(super) fn sort_cuts_best_first(cuts: &mut [Cut]) {
    cuts.sort_by(|a, b| {
        b.efficacy
            .total_cmp(&a.efficacy)
            .then_with(|| a.cols.len().cmp(&b.cols.len()))
            .then_with(|| a.rhs.total_cmp(&b.rhs))
    });
}

pub(super) fn sort_dedup_vec<T: Ord>(v: &mut Vec<T>) {
    v.sort_unstable();
    v.dedup();
}

pub(super) fn push_unique_divisor(divisors: &mut Vec<f64>, val: f64, cap: usize) -> bool {
    if divisors.len() >= cap {
        return false;
    }
    if !divisors.iter().any(|&d| (d - val).abs() <= 1e-6 * val) {
        divisors.push(val);
    }
    true
}

pub(super) fn minimalize_cover<W, P>(
    order: &[usize],
    total_len: usize,
    threshold: f64,
    eps: f64,
    weight_of: W,
    mut prune_cmp: P,
) -> Option<(Vec<usize>, Vec<bool>, f64)>
where
    W: Fn(usize) -> f64,
    P: FnMut(usize, usize) -> Ordering,
{
    let (mut in_cover, mut cover, mut sum) = (vec![false; total_len], Vec::new(), 0.0_f64);
    for &idx in order {
        cover.push(idx);
        in_cover[idx] = true;
        sum += weight_of(idx);
        if sum > threshold + eps {
            break;
        }
    }
    if sum <= threshold + eps {
        return None;
    }
    cover.sort_by(|&i, &j| prune_cmp(i, j));
    let mut minimal = Vec::with_capacity(cover.len());
    for idx in cover {
        let w = weight_of(idx);
        if sum - w > threshold + eps {
            sum -= w;
            in_cover[idx] = false;
        } else {
            minimal.push(idx);
        }
    }
    Some((minimal, in_cover, sum))
}
