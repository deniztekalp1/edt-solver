use std::collections::BTreeMap;

use crate::cuts::pool::{CutContext, DenseAcc};
use crate::cuts::sep_kernel::{
    add_scaled_row, dist_from_lb, exact_safe_cancel_mult, is_cont_away_from_bound, is_eq_row,
    safe_retain_nonzero,
};
use crate::lp::LpProblem;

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
        let (lp, orig_num_rows) = (ctx.lp, ctx.orig_num_rows);
        let mut row_act = vec![0.0_f64; orig_num_rows];
        let mut min_eq_len = vec![usize::MAX; lp.num_cols];
        let mut min_ineq_priority = vec![usize::MAX; lp.num_cols];
        let mut row_has_int = vec![false; orig_num_rows];
        let mut row_has_frac_int = vec![false; orig_num_rows];
        let mut row_active_cont = vec![0u16; orig_num_rows];

        for r in 0..orig_num_rows {
            let (start, end) = (lp.row_starts[r], lp.row_starts[r + 1]);
            let (len, is_eq) = (end - start, is_eq_row(lp, r));
            let (mut s, mut has_int, mut has_frac, mut active_c) = (0.0_f64, false, false, 0u16);

            for pos in start..end {
                let (c, v) = (lp.row_cols[pos], lp.row_vals[pos]);
                let x = ctx.primal[c];
                s += v * x;
                if v.abs() <= 1e-9 {
                    continue;
                }
                if ctx.is_int[c] {
                    has_int = true;
                    if (x - x.floor()).min(x.ceil() - x) > 1e-5 {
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

    fn index_dense_columns(&mut self, ctx: &CutContext<'_>) {
        let lp = ctx.lp;
        for c in 0..lp.num_cols {
            let range = lp.col_starts[c]..lp.col_starts[c + 1];
            if ctx.is_int[c] || range.len() <= MAX_COL_DEGREE_SCAN {
                continue;
            }
            for negative in [false, true] {
                let mut positions: Vec<usize> = range
                    .clone()
                    .filter(|&pos| {
                        let (r, coeff) = (lp.col_rows[pos], lp.col_vals[pos]);
                        if r >= ctx.orig_num_rows
                            || coeff.abs() <= 1e-9
                            || lp.row_starts[r + 1] - lp.row_starts[r] > MAX_AGG_ROW_LEN
                        {
                            return false;
                        }
                        let sign = if negative == coeff.is_sign_negative() {
                            -1.0
                        } else {
                            1.0
                        };
                        eligible_partner_rhs(lp, self, r, sign, true).is_some()
                    })
                    .collect();
                positions.sort_by_key(|&pos| {
                    let r = lp.col_rows[pos];
                    partner_priority(lp.row_starts[r + 1] - lp.row_starts[r], is_eq_row(lp, r))
                });
                self.partners.insert((c, negative), positions);
            }
        }
    }

    fn partner_positions(&self, lp: &LpProblem, c: usize, a: f64) -> Option<&[usize]> {
        (lp.col_starts[c + 1] - lp.col_starts[c] > MAX_COL_DEGREE_SCAN)
            .then(|| {
                self.partners
                    .get(&(c, a.is_sign_negative()))
                    .map(Vec::as_slice)
            })
            .flatten()
    }
}

#[inline]
fn partner_priority(len: usize, is_eq: bool) -> usize {
    if is_eq { len } else { len + 16 }
}

/// Applies `base += mult * row(r2)`, `cur_rhs += mult * row2_rhs`, and safely drops
/// near-zero coefficients (`<= tol`) by conservatively relaxing `cur_rhs` using finite bounds.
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
    add_scaled_row(lp, base, r2, mult);
    safe_retain_nonzero(lp, base, cur_rhs, 1e-11)
}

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
    let (bound, slack) = if mult > 0.0 {
        let rhs = lp.row_rhs[r2];
        (rhs, rhs - pre.row_act[r2])
    } else {
        let lhs = lp.row_lhs[r2];
        (lhs, pre.row_act[r2] - lhs)
    };
    (bound.is_finite() && (is_eq || slack <= 1e-3 * (1.0 + bound.abs()))).then_some((bound, is_eq))
}

#[derive(Clone, Copy)]
struct PartnerStep {
    row: usize,
    mult: f64,
    side_rhs: f64,
    is_eq: bool,
    row_len: usize,
}

fn eval_partner_at_pos(
    ctx: &CutContext<'_>,
    pre: &AggPrecomp,
    col_a: (usize, f64),
    pos: usize,
    used: (&[u32], u32),
    allow_tight_ineq: bool,
) -> Option<PartnerStep> {
    let lp = ctx.lp;
    let r2 = lp.col_rows[pos];
    if r2 >= ctx.orig_num_rows || used.0[r2] == used.1 {
        return None;
    }
    let row_len = lp.row_starts[r2 + 1] - lp.row_starts[r2];
    let a_r2 = lp.col_vals[pos];
    if row_len == 0 || row_len > MAX_AGG_ROW_LEN || a_r2.abs() <= 1e-9 {
        return None;
    }
    let mult = exact_safe_cancel_mult(lp, col_a.0, col_a.1, a_r2);
    if !mult.is_finite() || !(MIN_MULT_ABS..=MAX_MULT_ABS).contains(&mult.abs()) {
        return None;
    }
    let (side_rhs, is_eq) = eligible_partner_rhs(lp, pre, r2, mult, allow_tight_ineq)?;
    Some(PartnerStep {
        row: r2,
        mult,
        side_rhs,
        is_eq,
        row_len,
    })
}

fn scan_col_partners(
    ctx: &CutContext<'_>,
    pre: &AggPrecomp,
    col_a: (usize, f64),
    used: (&[u32], u32),
    allow_tight_ineq: bool,
    mut on_step: impl FnMut(PartnerStep, bool) -> bool,
) {
    let lp = ctx.lp;
    let indexed = pre.partner_positions(lp, col_a.0, col_a.1);
    let start = lp.col_starts[col_a.0];
    let count = indexed.map_or(lp.col_starts[col_a.0 + 1] - start, <[usize]>::len);
    for i in 0..count {
        let pos = indexed.map_or(start + i, |positions| positions[i]);
        if let Some(step) = eval_partner_at_pos(ctx, pre, col_a, pos, used, allow_tight_ineq)
            && on_step(step, indexed.is_some())
        {
            break;
        }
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
    let used = (used_rows, used_stamp);
    let col_a = pick_agg_col_pass(
        ctx,
        pre,
        base,
        used,
        allow_tight_ineq,
        AggPassKind::Continuous,
    )
    .or_else(|| pick_agg_col_pass(ctx, pre, base, used, allow_tight_ineq, AggPassKind::WideInt))?;
    let min_priority = if allow_tight_ineq {
        pre.min_eq_len[col_a.0].min(pre.min_ineq_priority[col_a.0])
    } else {
        pre.min_eq_len[col_a.0]
    };
    let mut best: Option<(PartnerStep, usize)> = None;
    scan_col_partners(ctx, pre, col_a, used, allow_tight_ineq, |step, is_idx| {
        let prio = partner_priority(step.row_len, step.is_eq);
        if best.is_none_or(|(_, bp)| prio < bp) {
            best = Some((step, prio));
            if is_idx || prio == min_priority {
                return true;
            }
        }
        false
    });
    best.map(|(s, _)| (s.row, s.mult, s.side_rhs))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AggPassKind {
    Continuous,
    WideInt,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ColEqStatus {
    NoEq,
    HasEq,
}

fn scan_col_agg_eligibility(
    ctx: &CutContext<'_>,
    pre: &AggPrecomp,
    col_a: (usize, f64),
    eq_status: ColEqStatus,
    used: (&[u32], u32),
    allow_tight_ineq: bool,
) -> (bool, bool) {
    let (mut has_eq_row, mut has_tight_ineq) = (false, false);
    scan_col_partners(ctx, pre, col_a, used, allow_tight_ineq, |step, _| {
        if step.is_eq {
            has_eq_row = true;
            true
        } else {
            has_tight_ineq = true;
            eq_status == ColEqStatus::NoEq
        }
    });
    (has_eq_row, has_tight_ineq)
}

fn score_partner_row(
    ctx: &CutContext<'_>,
    pre: &AggPrecomp,
    base: &DenseAcc,
    r2: usize,
    mult: f64,
    is_eq: bool,
) -> f64 {
    let lp = ctx.lp;
    let (start, end) = (lp.row_starts[r2], lp.row_starts[r2 + 1]);
    let (mut canceled_active, mut added_active, mut canceled_any_cont) = (0i32, 0i32, 0i32);

    for pos in start..end {
        let c = lp.row_cols[pos];
        if ctx.is_int[c] {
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
                canceled_active += i32::from(active);
            }
        } else {
            added_active += i32::from(active);
        }
    }

    let mut score = 4.0 * f64::from(canceled_active) + 0.75 * f64::from(canceled_any_cont)
        - 1.25 * f64::from(added_active)
        - 0.04 * ((end - start) as f64);
    if pre.row_has_frac_int[r2] {
        score += 5.5;
    } else if pre.row_has_int[r2] {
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
    if *work_remaining == 0 || max_candidates == 0 {
        return Vec::new();
    }
    let (lp, used) = (ctx.lp, (used_rows, used_stamp));
    let mut best: Vec<(usize, f64, f64, f64)> = Vec::new();

    for (c, a_base, _, eq_only) in collect_scored_pivot_cols(ctx, pre, base) {
        for pos in lp.col_starts[c]..lp.col_starts[c + 1] {
            if *work_remaining == 0 {
                break;
            }
            *work_remaining -= 1;
            let Some(step) = eval_partner_at_pos(ctx, pre, (c, a_base), pos, used, !eq_only) else {
                continue;
            };
            let sc = score_partner_row(ctx, pre, base, step.row, step.mult, step.is_eq);
            if let Some(existing) = best.iter_mut().find(|x| x.0 == step.row) {
                if sc > existing.3 {
                    *existing = (step.row, step.mult, step.side_rhs, sc);
                }
            } else {
                best.push((step.row, step.mult, step.side_rhs, sc));
            }
        }
    }

    best.sort_by(|a, b| b.3.total_cmp(&a.3).then_with(|| a.0.cmp(&b.0)));
    best.truncate(max_candidates);
    best.into_iter().map(|(r, m, rhs, _)| (r, m, rhs)).collect()
}

#[inline]
fn is_wide_nonbin_int(ctx: &CutContext<'_>, c: usize) -> bool {
    if !ctx.is_int[c] || ctx.is_bin[c] {
        return false;
    }
    let (lb, ub) = (ctx.lp.col_lb[c], ctx.lp.col_ub[c]);
    !lb.is_finite() || !ub.is_finite() || (ub - lb) >= 50.0
}

fn pick_agg_col_pass(
    ctx: &CutContext<'_>,
    pre: &AggPrecomp,
    base: &DenseAcc,
    used: (&[u32], u32),
    allow_tight_ineq: bool,
    pass_kind: AggPassKind,
) -> Option<(usize, f64)> {
    let lp = ctx.lp;
    let wide_int_pass = pass_kind == AggPassKind::WideInt;
    let mut best_cand: Option<(usize, f64, f64)> = None;

    for &c in &base.idx {
        if wide_int_pass {
            if !is_wide_nonbin_int(ctx, c) {
                continue;
            }
        } else if ctx.is_int[c] {
            continue;
        }
        let a = base.vals[c];
        if a.abs() <= 1e-9 {
            continue;
        }
        let x = ctx.primal[c];
        let is_free = !lp.col_lb[c].is_finite() && !lp.col_ub[c].is_finite();
        let dist_l = dist_from_lb(lp, c, x);
        let col_has_eq = pre.min_eq_len[c] != usize::MAX;
        if !allow_tight_ineq && !col_has_eq {
            continue;
        }
        let allow_ineq = if wide_int_pass {
            if dist_l <= 1e-5 {
                continue;
            }
            allow_tight_ineq
        } else {
            let is_non_vub_eq_link = col_has_eq && ctx.vubs[c].is_none();
            if !is_free && dist_l <= 1e-5 && !is_non_vub_eq_link {
                continue;
            }
            allow_tight_ineq && (is_free || dist_l > 1e-5)
        };
        let eq_status = if col_has_eq {
            ColEqStatus::HasEq
        } else {
            ColEqStatus::NoEq
        };
        let (has_eq_row, has_tight_ineq) =
            scan_col_agg_eligibility(ctx, pre, (c, a), eq_status, used, allow_ineq);
        if !has_eq_row && !has_tight_ineq {
            continue;
        }
        let eq_boost = if has_eq_row { 4.0 } else { 1.0 };
        let score = if wide_int_pass {
            dist_l * a.abs() * eq_boost
        } else {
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
            let vub_factor = if ctx.vubs[c].is_none() {
                if has_eq_row { 6.0 } else { 1.5 }
            } else {
                1.0
            };
            base_flow * a.abs() * free_boost * eq_boost * vub_factor
        };
        if best_cand.is_none_or(|(_, _, bs)| score > bs) {
            best_cand = Some((c, a, score));
        }
    }
    best_cand.map(|(c, a, _)| (c, a))
}

fn collect_scored_pivot_cols(
    ctx: &CutContext<'_>,
    pre: &AggPrecomp,
    base: &DenseAcc,
) -> Vec<(usize, f64, f64, bool)> {
    let lp = ctx.lp;
    let mut pivot_cols: Vec<(usize, f64, f64, bool)> = Vec::new();
    for &c in &base.idx {
        let a = base.vals[c];
        let col_deg = lp.col_starts[c + 1] - lp.col_starts[c];
        if ctx.is_int[c] || a.abs() <= 1e-9 || !(2..=MAX_COL_DEGREE_SCAN).contains(&col_deg) {
            continue;
        }
        let x = ctx.primal[c];
        let is_free = !lp.col_lb[c].is_finite() && !lp.col_ub[c].is_finite();
        let away = is_cont_away_from_bound(lp, c, x);
        let non_vub_link = !away && ctx.vubs[c].is_none() && pre.min_eq_len[c] != usize::MAX;
        if !is_free && !away && !non_vub_link {
            continue;
        }
        let vub_boost = if ctx.vubs[c].is_none() { 4.0 } else { 1.0 };
        let col_score = if is_free {
            1000.0 + a.abs()
        } else if away {
            let dl = dist_from_lb(lp, c, x);
            let du = if lp.col_ub[c].is_finite() {
                (lp.col_ub[c] - x).max(0.0)
            } else {
                dl
            };
            10.0 + dl.min(du).max(1e-4) * a.abs() * vub_boost
        } else {
            8.0 + a.abs() * vub_boost
        };
        pivot_cols.push((c, a, col_score, non_vub_link));
    }

    if pivot_cols.is_empty() {
        for &c in &base.idx {
            let a = base.vals[c];
            let col_deg = lp.col_starts[c + 1] - lp.col_starts[c];
            if is_wide_nonbin_int(ctx, c)
                && a.abs() > 1e-9
                && (2..=MAX_COL_DEGREE_SCAN).contains(&col_deg)
                && is_cont_away_from_bound(lp, c, ctx.primal[c])
            {
                pivot_cols.push((c, a, 2.0 + a.abs(), false));
            }
        }
    }

    pivot_cols.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    pivot_cols.truncate(3);
    pivot_cols
}
