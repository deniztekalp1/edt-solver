use crate::cuts::pool::{CutContext, DenseAcc};
use crate::lp::LpProblem;
use std::collections::BTreeMap;

const MAX_AGG_ROW_LEN: usize = 200;
const MAX_COL_DEGREE_SCAN: usize = 250;
const MIN_MULT_ABS: f64 = 1e-4;
const MAX_MULT_ABS: f64 = 1e4;
const MIN_AGG_WORK_BUDGET: usize = 40_000;
const MAX_AGG_WORK_BUDGET: usize = 350_000;
const MIN_AGG_SEED_WORK_CAP: usize = 400;
const MAX_AGG_SEED_WORK_CAP: usize = 2_000;

pub(super) fn agg_work_budget(orig_nnz: usize) -> usize {
    orig_nnz
        .saturating_mul(4)
        .clamp(MIN_AGG_WORK_BUDGET, MAX_AGG_WORK_BUDGET)
}

pub(super) fn agg_seed_work_cap(total_budget: usize) -> usize {
    (total_budget / 40).clamp(MIN_AGG_SEED_WORK_CAP, MAX_AGG_SEED_WORK_CAP)
}

/// Precomputed LP row activities, integrality flags, and per-column aggregation priorities.
pub(super) struct AggPrecomp {
    pub(super) partners: BTreeMap<(usize, bool), Vec<usize>>,
    pub(super) row_act: Vec<f64>,
    pub(super) min_eq_len: Vec<usize>,
    pub(super) min_ineq_priority: Vec<usize>,
    pub(super) row_has_int: Vec<bool>,
    pub(super) row_has_frac_int: Vec<bool>,
    pub(super) row_active_cont: Vec<u16>,
}

impl AggPrecomp {
    pub(super) fn build(ctx: &CutContext<'_>) -> Self {
        let lp = ctx.lp;
        let orig_num_rows = ctx.orig_num_rows;
        let mut row_act = vec![0.0_f64; orig_num_rows];
        let mut min_eq_len = vec![usize::MAX; lp.num_cols];
        let mut min_ineq_priority = vec![usize::MAX; lp.num_cols];
        let mut row_has_int = vec![false; orig_num_rows];
        let mut row_has_frac_int = vec![false; orig_num_rows];
        let mut row_active_cont = vec![0u16; orig_num_rows];

        for r in 0..orig_num_rows {
            let mut s = 0.0_f64;
            let len = lp.row_starts[r + 1] - lp.row_starts[r];
            let is_eq = is_eq_row(lp, r);
            let mut has_int = false;
            let mut has_frac = false;
            let mut active_c = 0u16;

            for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
                let c = lp.row_cols[pos];
                let v = lp.row_vals[pos];
                let x = ctx.primal[c];
                s += v * x;
                if v.abs() > 1e-9 {
                    if ctx.is_int[c] {
                        has_int = true;
                        let dist = (x - x.floor()).min(x.ceil() - x);
                        if dist > 1e-5 {
                            has_frac = true;
                        }
                    } else if is_cont_away_from_bound(lp, c, x) {
                        active_c = active_c.saturating_add(1);
                    }
                    if len <= MAX_AGG_ROW_LEN {
                        if is_eq {
                            min_eq_len[c] = min_eq_len[c].min(len);
                        } else {
                            min_ineq_priority[c] = min_ineq_priority[c].min(len + 16);
                        }
                    }
                }
            }
            row_act[r] = s;
            row_has_int[r] = has_int;
            row_has_frac_int[r] = has_frac;
            row_active_cont[r] = active_c;
        }

        let mut pre = Self {
            partners: BTreeMap::new(),
            row_act,
            min_eq_len,
            min_ineq_priority,
            row_has_int,
            row_has_frac_int,
            row_active_cont,
        };
        pre.index_dense_columns(ctx);
        crate::work::add((orig_num_rows + lp.num_cols + lp.row_vals.len()).max(1) as u64);
        pre
    }
}

#[inline]
pub(super) fn is_eq_row(lp: &LpProblem, r: usize) -> bool {
    lp.row_lhs[r].is_finite()
        && lp.row_rhs[r].is_finite()
        && (lp.row_rhs[r] - lp.row_lhs[r]).abs() <= 1e-9
}

#[inline]
pub(super) fn is_cont_away_from_bound(lp: &LpProblem, c: usize, x: f64) -> bool {
    let lb = lp.col_lb[c];
    let ub = lp.col_ub[c];
    let away_l = !lb.is_finite() || (x - lb) > 1e-5;
    let away_u = !ub.is_finite() || (ub - x) > 1e-5;
    away_l && away_u
}

/// Computes `mult` to cancel `a_base + mult * a_r2 = 0`, nudging by up to 2 ULPs if needed
/// so any IEEE-754 residual lands on the bounded side of variable `c` (guaranteeing exact
/// soundness when dropping the tiny residual).
pub(super) fn exact_safe_cancel_mult(lp: &LpProblem, c: usize, a_base: f64, a_r2: f64) -> f64 {
    let mut mult = if a_base.to_bits() == (-a_r2).to_bits() {
        1.0
    } else if a_base.to_bits() == a_r2.to_bits() {
        -1.0
    } else {
        -a_base / a_r2
    };
    if !mult.is_finite() || mult == 0.0 {
        return mult;
    }
    let lb_fin = lp.col_lb[c].is_finite();
    let ub_fin = lp.col_ub[c].is_finite();
    if lb_fin && !ub_fin {
        // Need residual `a_base + mult * a_r2 >= 0` so dropping uses finite lower bound.
        for _ in 0..2 {
            if a_base + mult * a_r2 >= 0.0 {
                break;
            }
            mult = if a_r2 > 0.0 {
                mult.next_up()
            } else {
                mult.next_down()
            };
        }
    } else if ub_fin && !lb_fin {
        // Need residual `a_base + mult * a_r2 <= 0` so dropping uses finite upper bound.
        for _ in 0..2 {
            if a_base + mult * a_r2 <= 0.0 {
                break;
            }
            mult = if a_r2 > 0.0 {
                mult.next_down()
            } else {
                mult.next_up()
            };
        }
    }
    mult
}

/// Applies `base += mult * row(r2)`, `cur_rhs += mult * row2_rhs`, and safely drops
/// near-zero coefficients (`<= tol`) by conservatively relaxing `cur_rhs` using finite bounds.
/// Returns `false` if the result is empty, non-finite, or numerically ill-conditioned.
pub(super) fn apply_row_aggregation(
    lp: &LpProblem,
    base: &mut DenseAcc,
    cur_rhs: &mut f64,
    r2: usize,
    mult: f64,
    row2_rhs: f64,
) -> bool {
    *cur_rhs += mult * row2_rhs;
    if !cur_rhs.is_finite() {
        return false;
    }
    for pos in lp.row_starts[r2]..lp.row_starts[r2 + 1] {
        base.add(lp.row_cols[pos], mult * lp.row_vals[pos]);
    }
    safe_retain_nonzero(lp, base, cur_rhs, 1e-11)
}

/// Drops coefficients with `|v| <= tol` ONLY when `cur_rhs` can be conservatively relaxed
/// using a finite variable bound, preserving 100% mathematical validity.
pub(super) fn safe_retain_nonzero(
    lp: &LpProblem,
    acc: &mut DenseAcc,
    cur_rhs: &mut f64,
    tol: f64,
) -> bool {
    let mut keep = Vec::with_capacity(acc.idx.len());
    let mut max_abs = 0.0_f64;
    let mut min_abs = f64::INFINITY;

    for &c in &acc.idx {
        let v = acc.vals[c];
        if !v.is_finite() {
            return false;
        }
        if v == 0.0 {
            acc.vals[c] = 0.0;
            continue;
        }
        if v.abs() <= tol {
            if v > 0.0 && lp.col_lb[c].is_finite() {
                *cur_rhs -= v * lp.col_lb[c];
                acc.vals[c] = 0.0;
                continue;
            }
            if v < 0.0 && lp.col_ub[c].is_finite() {
                *cur_rhs -= v * lp.col_ub[c];
                acc.vals[c] = 0.0;
                continue;
            }
            // Unbounded on the unsafe side: keep term so downstream never drops it unsafely.
        }
        max_abs = max_abs.max(v.abs());
        min_abs = min_abs.min(v.abs());
        keep.push(c);
    }

    // Rebuild dense accumulator cleanly for kept columns.
    let vals_copy: Vec<(usize, f64)> = keep.iter().map(|&c| (c, acc.vals[c])).collect();
    acc.clear();
    for (c, v) in vals_copy {
        acc.add(c, v);
    }

    if acc.idx.is_empty() || !cur_rhs.is_finite() || max_abs <= 1e-12 {
        return false;
    }
    // Prevent runaway dynamic range across multi-row chains.
    min_abs > 0.0 && (max_abs / min_abs) <= 1e7
}

/// Checks whether row `r2` with multiplier `mult` forms a valid, tight `<=` aggregation step.
fn eligible_partner_rhs(
    lp: &LpProblem,
    pre: &AggPrecomp,
    r2: usize,
    mult: f64,
    allow_tight_ineq: bool,
) -> Option<(f64, bool)> {
    let is_eq = is_eq_row(lp, r2);
    if !is_eq && !allow_tight_ineq {
        return None;
    }
    if mult > 0.0 {
        let rhs = lp.row_rhs[r2];
        if !rhs.is_finite() || (!is_eq && rhs - pre.row_act[r2] > 1e-3 * (1.0 + rhs.abs())) {
            return None;
        }
        Some((rhs, is_eq))
    } else {
        let lhs = lp.row_lhs[r2];
        if !lhs.is_finite() || (!is_eq && pre.row_act[r2] - lhs > 1e-3 * (1.0 + lhs.abs())) {
            return None;
        }
        Some((lhs, is_eq))
    }
}

/// Finds an unused original equality or tight inequality row `r2` and multiplier `mult`
/// that cancels an active continuous variable in the current aggregated `<=` inequality.
pub(super) fn find_next_aggregation_row(
    ctx: &CutContext<'_>,
    pre: &AggPrecomp,
    base: &DenseAcc,
    used_rows: &[u32],
    used_stamp: u32,
    allow_tight_ineq: bool,
) -> Option<(usize, f64, f64)> {
    let (c, a_base) = pick_best_agg_col(ctx, pre, base, used_rows, used_stamp, allow_tight_ineq)?;
    pick_best_agg_row(
        ctx,
        pre,
        (c, a_base),
        used_rows,
        used_stamp,
        allow_tight_ineq,
    )
}

fn scan_col_agg_eligibility(
    ctx: &CutContext<'_>,
    pre: &AggPrecomp,
    col_info: (usize, f64, bool),
    used_rows: &[u32],
    used_stamp: u32,
    allow_tight_ineq: bool,
) -> (bool, bool) {
    let (c, a, col_has_eq) = col_info;
    let lp = ctx.lp;
    let mut has_eq_row = false;
    let mut has_tight_ineq = false;

    let indexed = pre.partner_positions(lp, c, a);
    let start = lp.col_starts[c];
    let count = indexed.map_or(lp.col_starts[c + 1] - start, <[usize]>::len);
    for i in 0..count {
        let pos = indexed.map_or(start + i, |positions| positions[i]);
        let r2 = lp.col_rows[pos];
        if r2 >= ctx.orig_num_rows || used_rows[r2] == used_stamp {
            continue;
        }
        if lp.row_starts[r2 + 1] - lp.row_starts[r2] > MAX_AGG_ROW_LEN {
            continue;
        }
        let a_r2 = lp.col_vals[pos];
        if a_r2.abs() <= 1e-9 {
            continue;
        }
        let mult = -a / a_r2;
        if !mult.is_finite() || !(MIN_MULT_ABS..=MAX_MULT_ABS).contains(&mult.abs()) {
            continue;
        }
        if let Some((_, is_eq)) = eligible_partner_rhs(lp, pre, r2, mult, allow_tight_ineq) {
            if is_eq {
                has_eq_row = true;
                break;
            }
            has_tight_ineq = true;
            if !col_has_eq {
                break;
            }
        }
    }
    (has_eq_row, has_tight_ineq)
}

fn pick_best_agg_row(
    ctx: &CutContext<'_>,
    pre: &AggPrecomp,
    col_info: (usize, f64),
    used_rows: &[u32],
    used_stamp: u32,
    allow_tight_ineq: bool,
) -> Option<(usize, f64, f64)> {
    let (c, a_base) = col_info;
    let lp = ctx.lp;
    let min_priority = if allow_tight_ineq {
        pre.min_eq_len[c].min(pre.min_ineq_priority[c])
    } else {
        pre.min_eq_len[c]
    };

    let mut best_row: Option<(usize, f64, f64, usize)> = None;
    let indexed = pre.partner_positions(lp, c, a_base);
    let start = lp.col_starts[c];
    let count = indexed.map_or(lp.col_starts[c + 1] - start, <[usize]>::len);
    for i in 0..count {
        let pos = indexed.map_or(start + i, |positions| positions[i]);
        let r2 = lp.col_rows[pos];
        if r2 >= ctx.orig_num_rows || used_rows[r2] == used_stamp {
            continue;
        }
        let a_r2 = lp.col_vals[pos];
        if a_r2.abs() <= 1e-9 {
            continue;
        }
        let mult = exact_safe_cancel_mult(lp, c, a_base, a_r2);
        if !mult.is_finite() || !(MIN_MULT_ABS..=MAX_MULT_ABS).contains(&mult.abs()) {
            continue;
        }
        let r_len = lp.row_starts[r2 + 1] - lp.row_starts[r2];
        if r_len > MAX_AGG_ROW_LEN {
            continue;
        }
        let Some((side_rhs, is_eq)) = eligible_partner_rhs(lp, pre, r2, mult, allow_tight_ineq)
        else {
            continue;
        };

        let priority_len = partner_priority(r_len, is_eq);
        if best_row.is_none_or(|(_, _, _, bl)| priority_len < bl) {
            best_row = Some((r2, mult, side_rhs, priority_len));
            if indexed.is_some() || priority_len == min_priority {
                break;
            }
        }
    }
    best_row.map(|(r2, mult, side_rhs, _)| (r2, mult, side_rhs))
}

/// Scores a candidate partner row `r2` for continuous-elimination c-MIR aggregation,
/// rewarding exact cancellation of active continuous variables and introduction of
/// fractional integer variables while penalizing fill-in of new active continuous terms.
fn score_partner_row(
    ctx: &CutContext<'_>,
    pre: &AggPrecomp,
    base: &DenseAcc,
    r2: usize,
    mult: f64,
    is_eq: bool,
) -> f64 {
    let lp = ctx.lp;
    let start = lp.row_starts[r2];
    let end = lp.row_starts[r2 + 1];
    let r_len = end - start;

    let mut canceled_active = 0i32;
    let mut added_active = 0i32;
    let mut canceled_any_cont = 0i32;
    let mut has_frac_int = pre.row_has_frac_int[r2];
    let mut has_int = pre.row_has_int[r2];

    for pos in start..end {
        let c = lp.row_cols[pos];
        if ctx.is_int[c] {
            has_int = true;
            continue;
        }
        let a2 = mult * lp.row_vals[pos];
        if a2.abs() <= 1e-11 {
            continue;
        }
        let a1 = base.get(c);
        let active = is_cont_away_from_bound(lp, c, ctx.primal[c]);
        if a1.abs() > 1e-11 {
            if (a1 + a2).abs() <= 1e-9 * a1.abs().max(a2.abs()) {
                canceled_any_cont += 1;
                if active {
                    canceled_active += 1;
                }
            }
        } else if active {
            added_active += 1;
        }
    }
    if !has_frac_int && has_int {
        has_frac_int = false;
    }

    let mut score = 4.0 * f64::from(canceled_active) + 0.75 * f64::from(canceled_any_cont)
        - 1.25 * f64::from(added_active)
        - 0.04 * (r_len as f64);
    if has_frac_int {
        score += 5.5;
    } else if has_int {
        score += 2.0;
    }
    if is_eq {
        score += 2.5;
    }
    score
}

/// Finds up to `max_candidates` best continuous-elimination partner steps `(r2, mult, side_rhs)`
/// for Marchand-Wolsey 2-row/3-row aggregation, strictly bounded by `work_remaining`.
pub(super) fn find_scored_agg_candidates(
    ctx: &CutContext<'_>,
    pre: &AggPrecomp,
    base: &DenseAcc,
    used_rows: &[u32],
    used_stamp: u32,
    max_candidates: usize,
    work_remaining: &mut usize,
) -> Vec<(usize, f64, f64)> {
    let lp = ctx.lp;
    if *work_remaining == 0 || max_candidates == 0 {
        return Vec::new();
    }

    let pivot_cols = collect_scored_pivot_cols(ctx, pre, base);

    let mut best: Vec<(usize, f64, f64, f64)> = Vec::new();
    for (c, a_base, _, eq_only) in pivot_cols {
        let col_start = lp.col_starts[c];
        let col_end = lp.col_starts[c + 1];
        for pos in col_start..col_end {
            if *work_remaining == 0 {
                break;
            }
            *work_remaining -= 1;

            let r2 = lp.col_rows[pos];
            if r2 >= ctx.orig_num_rows || used_rows[r2] == used_stamp {
                continue;
            }
            let r_len = lp.row_starts[r2 + 1] - lp.row_starts[r2];
            if r_len == 0 || r_len > MAX_AGG_ROW_LEN {
                continue;
            }
            let a_r2 = lp.col_vals[pos];
            if a_r2.abs() <= 1e-9 {
                continue;
            }
            let mult = exact_safe_cancel_mult(lp, c, a_base, a_r2);
            if !mult.is_finite() || !(MIN_MULT_ABS..=MAX_MULT_ABS).contains(&mult.abs()) {
                continue;
            }
            let Some((side_rhs, is_eq)) = eligible_partner_rhs(lp, pre, r2, mult, !eq_only) else {
                continue;
            };
            let sc = score_partner_row(ctx, pre, base, r2, mult, is_eq);
            if let Some(existing) = best.iter_mut().find(|x| x.0 == r2) {
                if sc > existing.3 {
                    *existing = (r2, mult, side_rhs, sc);
                }
            } else {
                best.push((r2, mult, side_rhs, sc));
            }
        }
    }

    best.sort_by(|a, b| b.3.total_cmp(&a.3).then_with(|| a.0.cmp(&b.0)));
    best.truncate(max_candidates);
    best.into_iter()
        .map(|(r2, mult, rhs, _)| (r2, mult, rhs))
        .collect()
}

impl AggPrecomp {
    // Tight sides are fixed for this separation round. Multiplier magnitude and
    // used rows depend on the aggregation chain and must still be checked live.
    pub(super) fn index_dense_columns(&mut self, ctx: &CutContext<'_>) {
        let lp = ctx.lp;
        for c in 0..lp.num_cols {
            let range = lp.col_starts[c]..lp.col_starts[c + 1];
            if ctx.is_int[c] || range.len() <= MAX_COL_DEGREE_SCAN {
                continue;
            }
            for negative in [false, true] {
                let mut positions = Vec::new();
                for pos in range.clone() {
                    let r = lp.col_rows[pos];
                    let coeff = lp.col_vals[pos];
                    if r >= ctx.orig_num_rows
                        || coeff.abs() <= 1e-9
                        || lp.row_starts[r + 1] - lp.row_starts[r] > MAX_AGG_ROW_LEN
                    {
                        continue;
                    }
                    // sign(-a / coeff) selects the permissible side.
                    let sign = if negative == coeff.is_sign_negative() {
                        -1.0
                    } else {
                        1.0
                    };
                    if eligible_partner_rhs(lp, self, r, sign, true).is_some() {
                        positions.push(pos);
                    }
                }
                // Preserve CSC order for equal priorities.
                positions.sort_by_key(|&pos| {
                    let r = lp.col_rows[pos];
                    partner_priority(lp.row_starts[r + 1] - lp.row_starts[r], is_eq_row(lp, r))
                });
                self.partners.insert((c, negative), positions);
            }
        }
    }

    pub(super) fn partner_positions(&self, lp: &LpProblem, c: usize, a: f64) -> Option<&[usize]> {
        if lp.col_starts[c + 1] - lp.col_starts[c] <= MAX_COL_DEGREE_SCAN {
            return None;
        }
        self.partners
            .get(&(c, a.is_sign_negative()))
            .map(Vec::as_slice)
    }
}

pub(super) fn partner_priority(len: usize, is_eq: bool) -> usize {
    if is_eq { len } else { len + 16 }
}

pub(super) fn pick_best_agg_col(
    ctx: &CutContext<'_>,
    pre: &AggPrecomp,
    base: &DenseAcc,
    used_rows: &[u32],
    used_stamp: u32,
    allow_tight_ineq: bool,
) -> Option<(usize, f64)> {
    let lp = ctx.lp;
    let mut best_cand: Option<(usize, f64, f64)> = None;

    for &c in &base.idx {
        if ctx.is_int[c] {
            continue;
        }
        let a = base.vals[c];
        if a.abs() <= 1e-9 {
            continue;
        }
        let x = ctx.primal[c];
        let is_free = !lp.col_lb[c].is_finite() && !lp.col_ub[c].is_finite();
        let dist_l = if lp.col_lb[c].is_finite() {
            (x - lp.col_lb[c]).max(0.0)
        } else {
            x.abs() + 1.0
        };
        let col_has_eq = pre.min_eq_len[c] != usize::MAX;
        let is_non_vub_eq_link = col_has_eq && ctx.vubs[c].is_none();
        if !is_free && dist_l <= 1e-5 && !is_non_vub_eq_link {
            continue;
        }
        if !allow_tight_ineq && !col_has_eq {
            continue;
        }
        let (has_eq_row, has_tight_ineq) = scan_col_agg_eligibility(
            ctx,
            pre,
            (c, a, col_has_eq),
            used_rows,
            used_stamp,
            allow_tight_ineq && (is_free || dist_l > 1e-5),
        );
        if !has_eq_row && !has_tight_ineq {
            continue;
        }
        let dist_u = if lp.col_ub[c].is_finite() {
            (lp.col_ub[c] - x).max(0.0)
        } else {
            dist_l
        };
        let base_flow = if dist_l > 1e-5 {
            if dist_u > 1e-5 { dist_l * 2.0 } else { dist_l }
        } else {
            0.25
        };
        let free_boost = if is_free { 100.0 } else { 1.0 };
        let eq_boost = if has_eq_row { 4.0 } else { 1.0 };
        let vub_factor = if ctx.vubs[c].is_none() {
            if has_eq_row { 6.0 } else { 1.5 }
        } else {
            1.0
        };
        let score = base_flow * a.abs() * free_boost * eq_boost * vub_factor;
        if best_cand.is_none_or(|(_, _, bs)| score > bs) {
            best_cand = Some((c, a, score));
        }
    }

    if best_cand.is_some() {
        return best_cand.map(|(c, a, _)| (c, a));
    }
    pick_wide_int_agg_col(ctx, pre, base, used_rows, used_stamp, allow_tight_ineq)
}

fn pick_wide_int_agg_col(
    ctx: &CutContext<'_>,
    pre: &AggPrecomp,
    base: &DenseAcc,
    used_rows: &[u32],
    used_stamp: u32,
    allow_tight_ineq: bool,
) -> Option<(usize, f64)> {
    let lp = ctx.lp;
    let mut best_cand: Option<(usize, f64, f64)> = None;
    for &c in &base.idx {
        if !ctx.is_int[c] || ctx.is_bin[c] {
            continue;
        }
        let lb = lp.col_lb[c];
        let ub = lp.col_ub[c];
        if lb.is_finite() && ub.is_finite() && (ub - lb) < 50.0 {
            continue;
        }
        let a = base.vals[c];
        if a.abs() <= 1e-9 {
            continue;
        }
        let x = ctx.primal[c];
        let dist_l = if lb.is_finite() {
            (x - lb).max(0.0)
        } else {
            x.abs() + 1.0
        };
        if dist_l <= 1e-5 {
            continue;
        }
        let col_has_eq = pre.min_eq_len[c] != usize::MAX;
        if !allow_tight_ineq && !col_has_eq {
            continue;
        }
        let (has_eq_row, has_tight_ineq) = scan_col_agg_eligibility(
            ctx,
            pre,
            (c, a, col_has_eq),
            used_rows,
            used_stamp,
            allow_tight_ineq,
        );
        if !has_eq_row && !has_tight_ineq {
            continue;
        }
        let score = dist_l * a.abs() * if has_eq_row { 4.0 } else { 1.0 };
        if best_cand.is_none_or(|(_, _, bs)| score > bs) {
            best_cand = Some((c, a, score));
        }
    }
    best_cand.map(|(c, a, _)| (c, a))
}

pub(super) fn collect_scored_pivot_cols(
    ctx: &CutContext<'_>,
    pre: &AggPrecomp,
    base: &DenseAcc,
) -> Vec<(usize, f64, f64, bool)> {
    let lp = ctx.lp;
    let mut pivot_cols: Vec<(usize, f64, f64, bool)> = Vec::new();
    for &c in &base.idx {
        if ctx.is_int[c] {
            continue;
        }
        let a = base.vals[c];
        if a.abs() <= 1e-9 {
            continue;
        }
        let col_deg = lp.col_starts[c + 1] - lp.col_starts[c];
        if !(2..=MAX_COL_DEGREE_SCAN).contains(&col_deg) {
            continue;
        }
        let x = ctx.primal[c];
        let is_free = !lp.col_lb[c].is_finite() && !lp.col_ub[c].is_finite();
        let away = is_cont_away_from_bound(lp, c, x);
        let non_vub_link = !away && ctx.vubs[c].is_none() && pre.min_eq_len[c] != usize::MAX;
        if !is_free && !away && !non_vub_link {
            continue;
        }
        let dist = if away {
            let dl = if lp.col_lb[c].is_finite() {
                (x - lp.col_lb[c]).max(0.0)
            } else {
                x.abs() + 1.0
            };
            let du = if lp.col_ub[c].is_finite() {
                (lp.col_ub[c] - x).max(0.0)
            } else {
                dl
            };
            dl.min(du).max(1e-4)
        } else {
            0.25
        };
        let vub_boost = if ctx.vubs[c].is_none() { 4.0 } else { 1.0 };
        let col_score = if is_free {
            1000.0 + a.abs()
        } else if away {
            10.0 + dist * a.abs() * vub_boost
        } else {
            8.0 + a.abs() * vub_boost
        };
        pivot_cols.push((c, a, col_score, non_vub_link));
    }

    if pivot_cols.is_empty() {
        for &c in &base.idx {
            if !ctx.is_int[c] || ctx.is_bin[c] {
                continue;
            }
            let lb = lp.col_lb[c];
            let ub = lp.col_ub[c];
            if lb.is_finite() && ub.is_finite() && (ub - lb) < 50.0 {
                continue;
            }
            let a = base.vals[c];
            if a.abs() <= 1e-9 {
                continue;
            }
            let col_deg = lp.col_starts[c + 1] - lp.col_starts[c];
            if !(2..=MAX_COL_DEGREE_SCAN).contains(&col_deg) {
                continue;
            }
            if !is_cont_away_from_bound(lp, c, ctx.primal[c]) {
                continue;
            }
            pivot_cols.push((c, a, 2.0 + a.abs(), false));
        }
    }

    pivot_cols.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    pivot_cols.truncate(3);
    pivot_cols
}
