use super::{
    AggPrecomp, CutContext, DenseAcc, MAX_COL_DEGREE_SCAN, is_cont_away_from_bound,
    scan_col_agg_eligibility,
};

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
