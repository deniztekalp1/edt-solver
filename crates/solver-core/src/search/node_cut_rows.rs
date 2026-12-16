//! Row-based local cutting-plane separators on a B&B node's `[node_lb, node_ub]` box:
//! - Local bound-substituted c-MIR (and integer-row rounding) with optional VUB substitution.
//! - Local lifted minimal knapsack cover cuts via exact 0-1 DP up-lifting.

use crate::lp::LpProblem;
use crate::problem::{MipProblem, VarType};
use crate::search::node_cut_sep::{LocalAcc, LocalCut, LocalSepCtx, finalize_local_cut};

const CMIR_FRAC_MIN: f64 = 1e-4;
const CMIR_FRAC_MAX: f64 = 1.0 - 1e-4;
const MAX_COVER_LEN: usize = 32;
const MAX_DP_TABLE: usize = 1024;

#[derive(Clone, Copy)]
pub(super) struct LocalVub {
    pub(super) bin_col: usize,
    pub(super) coeff: f64,
    pub(super) const_ub: f64,
}

pub(super) fn detect_local_vubs(
    reduced: &MipProblem,
    lp: &LpProblem,
    node_lb: &[f64],
    node_ub: &[f64],
    orig_num_rows: usize,
) -> Vec<Option<LocalVub>> {
    let mut vubs: Vec<Option<LocalVub>> = vec![None; lp.num_cols];
    for r in 0..orig_num_rows {
        let s = lp.row_starts[r];
        if lp.row_starts[r + 1] - s != 2 {
            continue;
        }
        let (c0, a0) = (lp.row_cols[s], lp.row_vals[s]);
        let (c1, a1) = (lp.row_cols[s + 1], lp.row_vals[s + 1]);
        let mut try_pair = |cont: usize, a_cont: f64, bin: usize, a_bin: f64, rhs: f64| {
            let bin_ok = matches!(
                reduced.vars[bin].var_type,
                VarType::Binary | VarType::Integer
            ) && node_lb[bin] >= -1e-9
                && node_ub[bin] <= 1.0 + 1e-9;
            if reduced.vars[cont].var_type != VarType::Continuous || !bin_ok {
                return;
            }
            if a_cont > 1e-9 && a_bin < -1e-9 {
                let coeff = -a_bin / a_cont;
                let const_ub = rhs / a_cont;
                if coeff.is_finite()
                    && coeff > 1e-9
                    && const_ub.abs() <= 1e9
                    && vubs[cont].is_none_or(|p| coeff < p.coeff)
                {
                    vubs[cont] = Some(LocalVub {
                        bin_col: bin,
                        coeff,
                        const_ub,
                    });
                }
            }
        };
        if lp.row_rhs[r].is_finite() {
            try_pair(c0, a0, c1, a1, lp.row_rhs[r]);
            try_pair(c1, a1, c0, a0, lp.row_rhs[r]);
        }
        if lp.row_lhs[r].is_finite() {
            try_pair(c0, -a0, c1, -a1, -lp.row_lhs[r]);
            try_pair(c1, -a1, c0, -a0, -lp.row_lhs[r]);
        }
    }
    vubs
}

pub(super) fn separate_local_cmir(ctx: &LocalSepCtx<'_>, out: &mut Vec<LocalCut>) {
    let lp = ctx.lp;
    let scan_all = ctx.orig_num_rows <= 600;
    let mut row_acc = LocalAcc::new(lp.num_cols);
    let mut cut_acc = LocalAcc::new(lp.num_cols);

    for r in 0..ctx.orig_num_rows {
        let s = lp.row_starts[r];
        let e = lp.row_starts[r + 1];
        let len = e - s;
        if !(2..=250).contains(&len) {
            continue;
        }
        let mut has_tight = false;
        let mut has_frac = false;
        let mut act = 0.0_f64;
        for pos in s..e {
            let c = lp.row_cols[pos];
            act += lp.row_vals[pos] * ctx.primal[c];
            if ctx.tightened[c] {
                has_tight = true;
            }
            if ctx.is_int[c] {
                let x = ctx.primal[c];
                if (x - x.round()).abs() > 1e-5 {
                    has_frac = true;
                }
            }
        }
        if !has_tight && !scan_all {
            continue;
        }

        let mut sides = [(0.0_f64, 0.0_f64); 2];
        let mut n_sides = 0usize;
        if lp.row_rhs[r].is_finite() {
            sides[n_sides] = (1.0, lp.row_rhs[r]);
            n_sides += 1;
        }
        if lp.row_lhs[r].is_finite() {
            sides[n_sides] = (-1.0, -lp.row_lhs[r]);
            n_sides += 1;
        }

        for &(row_sign, raw_rhs) in &sides[..n_sides] {
            let side_act = row_sign * act;
            let is_tight = raw_rhs - side_act <= 1e-2 * (1.0 + raw_rhs.abs());
            if !is_tight && !has_frac {
                continue;
            }
            if let Some(cut) =
                build_local_cmir_for_row(ctx, r, row_sign, raw_rhs, &mut row_acc, &mut cut_acc)
            {
                out.push(cut);
            }
        }
    }
}

fn build_local_cmir_for_row(
    ctx: &LocalSepCtx<'_>,
    r: usize,
    row_sign: f64,
    raw_rhs: f64,
    row_acc: &mut LocalAcc,
    cut_acc: &mut LocalAcc,
) -> Option<LocalCut> {
    let lp = ctx.lp;
    row_acc.clear();
    let mut rhs = raw_rhs;
    for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
        let c = lp.row_cols[pos];
        let a = row_sign * lp.row_vals[pos];
        if a == 0.0 {
            continue;
        }
        let lb = ctx.node_lb[c];
        let ub = ctx.node_ub[c];
        if lb.is_finite() && ub.is_finite() && (ub - lb).abs() <= 1e-11 {
            rhs -= a * lb;
            continue;
        }
        if !ctx.is_int[c]
            && a < -1e-9
            && let Some(vub) = ctx.vubs[c]
        {
            let vub_slack = vub.coeff * ctx.primal[vub.bin_col] + vub.const_ub - ctx.primal[c];
            let lb_slack = if lb.is_finite() {
                ctx.primal[c] - lb
            } else {
                f64::INFINITY
            };
            if vub_slack <= lb_slack + 1e-6 {
                rhs -= a * vub.const_ub;
                row_acc.add(vub.bin_col, a * vub.coeff);
                continue;
            }
        }
        row_acc.add(c, a);
    }

    let mut deltas = Vec::with_capacity(9);
    deltas.push(1.0);
    let mut frac_cands: Vec<(f64, f64)> = Vec::new();
    for &c in &row_acc.idx {
        if !ctx.is_int[c] {
            continue;
        }
        let a = row_acc.vals[c].abs();
        if a > 1e-6 && a < 1e7 {
            let x = ctx.primal[c];
            let dist = (x - x.floor()).min(x.ceil() - x);
            if dist > 1e-5 {
                frac_cands.push((a, a * dist));
            }
        }
    }
    frac_cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.0.total_cmp(&a.0)));
    for (a, _) in frac_cands {
        if deltas.len() >= 8 {
            break;
        }
        if !deltas.iter().any(|&d| (d - a).abs() <= 1e-6 * a) {
            deltas.push(a);
        }
    }

    let mut best: Option<LocalCut> = None;
    for delta in deltas {
        if let Some(cut) = eval_local_cmir_divisor(ctx, row_acc, rhs, delta, cut_acc)
            && best.as_ref().is_none_or(|p| cut.efficacy > p.efficacy)
        {
            best = Some(cut);
        }
    }
    best
}

fn eval_local_cmir_divisor(
    ctx: &LocalSepCtx<'_>,
    row_acc: &LocalAcc,
    agg_rhs: f64,
    delta: f64,
    cut_acc: &mut LocalAcc,
) -> Option<LocalCut> {
    let inv_d = 1.0 / delta;
    let mut b_hat = agg_rhs * inv_d;
    let mut shifted: Vec<(usize, f64, bool, f64)> = Vec::with_capacity(row_acc.idx.len());

    for &c in &row_acc.idx {
        let a_tilde = row_acc.vals[c] * inv_d;
        if a_tilde == 0.0 {
            continue;
        }
        let l = ctx.node_lb[c];
        let u = ctx.node_ub[c];
        if a_tilde.abs() <= 1e-12 {
            if a_tilde > 0.0 && l.is_finite() {
                b_hat -= a_tilde * l;
                continue;
            }
            if a_tilde < 0.0 && u.is_finite() {
                b_hat -= a_tilde * u;
                continue;
            }
            return None;
        }
        let x = ctx.primal[c];
        let use_ub = if l.is_finite() && u.is_finite() {
            (u - x) < (x - l)
        } else {
            u.is_finite() && !l.is_finite()
        };
        if ctx.is_int[c] {
            let (bnd, a_hat, is_lo) = if use_ub {
                if !u.is_finite() || (u - u.round()).abs() > 1e-9 {
                    return None;
                }
                (u, -a_tilde, false)
            } else {
                if !l.is_finite() || (l - l.round()).abs() > 1e-9 {
                    return None;
                }
                (l, a_tilde, true)
            };
            b_hat -= a_tilde * bnd;
            shifted.push((c, a_hat, is_lo, bnd));
        } else if use_ub {
            b_hat -= a_tilde * u;
            shifted.push((c, -a_tilde, false, u));
        } else if l.is_finite() {
            b_hat -= a_tilde * l;
            shifted.push((c, a_tilde, true, l));
        } else {
            return None;
        }
    }

    if !b_hat.is_finite() {
        return None;
    }
    let f = b_hat - b_hat.floor();
    if !(CMIR_FRAC_MIN..=CMIR_FRAC_MAX).contains(&f) {
        return None;
    }
    let inv_1mf = 1.0 / (1.0 - f);

    cut_acc.clear();
    let mut rhs_x = b_hat.floor();
    for &(c, a_hat, is_lower, bound_val) in &shifted {
        let mir = if ctx.is_int[c] {
            let fj = a_hat - a_hat.floor();
            if fj > f + 1e-12 {
                a_hat.floor() + (fj - f) * inv_1mf
            } else {
                a_hat.floor()
            }
        } else if a_hat < -1e-12 {
            a_hat * inv_1mf
        } else {
            0.0
        };
        if mir == 0.0 {
            continue;
        }
        if is_lower {
            rhs_x += mir * bound_val;
            cut_acc.add(c, mir);
        } else {
            rhs_x -= mir * bound_val;
            cut_acc.add(c, -mir);
        }
    }
    finalize_local_cut(ctx, cut_acc, rhs_x, "node_cmir")
}

#[derive(Clone, Copy)]
struct LocalKnapItem {
    col: usize,
    weight: f64,
    complemented: bool,
    y_lp: f64,
}

pub(super) fn separate_local_cover(ctx: &LocalSepCtx<'_>, out: &mut Vec<LocalCut>) {
    let lp = ctx.lp;
    let mut cut_acc = LocalAcc::new(lp.num_cols);

    for r in 0..ctx.orig_num_rows {
        let s = lp.row_starts[r];
        let e = lp.row_starts[r + 1];
        if !(3..=200).contains(&(e - s)) {
            continue;
        }
        if !(s..e).any(|pos| ctx.tightened[lp.row_cols[pos]]) {
            continue;
        }
        for dir in 0..2u8 {
            let (sign, raw_rhs) = if dir == 0 {
                if !lp.row_rhs[r].is_finite() {
                    continue;
                }
                (1.0, lp.row_rhs[r])
            } else {
                if !lp.row_lhs[r].is_finite() {
                    continue;
                }
                (-1.0, -lp.row_lhs[r])
            };
            if let Some(cut) = try_row_local_cover(ctx, r, sign, raw_rhs, &mut cut_acc) {
                out.push(cut);
            }
        }
    }
}

fn extract_local_knapsack(
    ctx: &LocalSepCtx<'_>,
    r: usize,
    sign: f64,
    raw_rhs: f64,
) -> Option<(f64, f64, Vec<LocalKnapItem>)> {
    let lp = ctx.lp;
    let mut b_knap = raw_rhs;
    let mut total_w = 0.0_f64;
    let mut has_frac = false;
    let mut items: Vec<LocalKnapItem> = Vec::new();

    for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
        let c = lp.row_cols[pos];
        let a = sign * lp.row_vals[pos];
        if a == 0.0 {
            continue;
        }
        if a.abs() > 1e-12 && ctx.is_bin[c] && (ctx.node_ub[c] - ctx.node_lb[c]) > 0.5 {
            let x = ctx.primal[c].clamp(0.0, 1.0);
            let (weight, complemented, y_lp) = if a > 0.0 {
                (a, false, x)
            } else {
                b_knap += -a;
                (-a, true, 1.0 - x)
            };
            total_w += weight;
            if y_lp > 1e-4 && y_lp < 1.0 - 1e-4 {
                has_frac = true;
            }
            items.push(LocalKnapItem {
                col: c,
                weight,
                complemented,
                y_lp,
            });
        } else if a > 0.0 && ctx.node_lb[c].is_finite() {
            b_knap -= a * ctx.node_lb[c];
        } else if a < 0.0 && ctx.node_ub[c].is_finite() {
            b_knap -= a * ctx.node_ub[c];
        } else {
            return None;
        }
    }

    let cover_eps = 1e-6 * (1.0 + b_knap.abs());
    if !has_frac
        || items.len() < 2
        || !b_knap.is_finite()
        || b_knap <= 1e-6
        || total_w <= b_knap + cover_eps
    {
        return None;
    }
    Some((b_knap, total_w, items))
}

fn find_local_minimal_cover(
    items: &[LocalKnapItem],
    b_knap: f64,
) -> Option<(Vec<usize>, Vec<bool>)> {
    let cover_eps = 1e-6 * (1.0 + b_knap.abs());
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|&i, &j| {
        let si = (1.0 - items[i].y_lp) / items[i].weight.max(1e-9);
        let sj = (1.0 - items[j].y_lp) / items[j].weight.max(1e-9);
        si.total_cmp(&sj)
            .then_with(|| items[j].weight.total_cmp(&items[i].weight))
            .then_with(|| items[i].col.cmp(&items[j].col))
    });

    let mut in_cover = vec![false; items.len()];
    let mut cover = Vec::new();
    let mut cover_w = 0.0_f64;
    for &idx in &order {
        cover.push(idx);
        in_cover[idx] = true;
        cover_w += items[idx].weight;
        if cover_w > b_knap + cover_eps {
            break;
        }
    }
    if cover_w <= b_knap + cover_eps || cover.len() < 2 {
        return None;
    }
    cover.sort_by(|&i, &j| {
        items[i]
            .y_lp
            .total_cmp(&items[j].y_lp)
            .then_with(|| items[i].weight.total_cmp(&items[j].weight))
            .then_with(|| items[i].col.cmp(&items[j].col))
    });
    let mut min_cover = Vec::with_capacity(cover.len());
    for idx in cover {
        if cover_w - items[idx].weight > b_knap + cover_eps {
            cover_w -= items[idx].weight;
            in_cover[idx] = false;
        } else {
            min_cover.push(idx);
        }
    }
    if !(2..=MAX_COVER_LEN).contains(&min_cover.len()) {
        return None;
    }
    Some((min_cover, in_cover))
}

fn try_row_local_cover(
    ctx: &LocalSepCtx<'_>,
    r: usize,
    sign: f64,
    raw_rhs: f64,
    cut_acc: &mut LocalAcc,
) -> Option<LocalCut> {
    let (b_knap, total_w, items) = extract_local_knapsack(ctx, r, sign, raw_rhs)?;
    let (mut min_cover, in_cover) = find_local_minimal_cover(&items, b_knap)?;

    let rhs_cur = min_cover.len() - 1;
    min_cover.sort_by(|&i, &j| items[i].weight.total_cmp(&items[j].weight));
    let dp_tol = 1e-6 * (1.0 + b_knap.abs() + total_w);
    let mut min_weight = vec![f64::INFINITY; rhs_cur + 1];
    min_weight[0] = 0.0;
    let mut pref = 0.0_f64;
    for (k, &idx) in min_cover.iter().take(rhs_cur).enumerate() {
        pref += items[idx].weight;
        min_weight[k + 1] = pref;
    }
    let mut coeffs = vec![0usize; items.len()];
    for &idx in &min_cover {
        coeffs[idx] = 1;
    }

    let mut non_cover: Vec<usize> = (0..items.len()).filter(|&i| !in_cover[i]).collect();
    non_cover.sort_by(|&i, &j| {
        items[j]
            .y_lp
            .total_cmp(&items[i].y_lp)
            .then_with(|| items[j].weight.total_cmp(&items[i].weight))
            .then_with(|| items[i].col.cmp(&items[j].col))
    });
    for idx in non_cover {
        let w = items[idx].weight;
        let b_rem = b_knap - w;
        let alpha = if b_rem < -dp_tol {
            rhs_cur
        } else {
            let mut k_star = 0usize;
            for (k, &mw) in min_weight.iter().enumerate() {
                if mw <= b_rem + dp_tol {
                    k_star = k;
                }
            }
            rhs_cur.saturating_sub(k_star)
        };
        if alpha == 0 || rhs_cur > MAX_DP_TABLE {
            continue;
        }
        coeffs[idx] = alpha;
        for k in (1..=rhs_cur).rev() {
            let cand = min_weight[k.saturating_sub(alpha)] + w;
            if cand < min_weight[k] {
                min_weight[k] = cand;
            }
        }
    }

    let lhs_y: f64 = coeffs
        .iter()
        .enumerate()
        .map(|(i, &a)| (a as f64) * items[i].y_lp)
        .sum();
    if lhs_y <= (rhs_cur as f64) + 1e-3 {
        return None;
    }

    cut_acc.clear();
    let mut rhs_x = rhs_cur as f64;
    for (idx, &alpha) in coeffs.iter().enumerate() {
        if alpha == 0 {
            continue;
        }
        let a_f = alpha as f64;
        if items[idx].complemented {
            rhs_x -= a_f;
            cut_acc.add(items[idx].col, -a_f);
        } else {
            cut_acc.add(items[idx].col, a_f);
        }
    }
    finalize_local_cut(ctx, cut_acc, rhs_x, "node_cover")
}
