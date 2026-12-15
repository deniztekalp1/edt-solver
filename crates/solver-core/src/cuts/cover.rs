//! Lifted Minimal Knapsack Cover cut separator with exact sequential 0-1 DP lifting.

use crate::cuts::Cut;
use crate::cuts::pool::{CutContext, DenseAcc};

#[derive(Clone, Copy)]
struct KnapItem {
    col: usize,
    weight: f64,
    complemented: bool,
    y_lp: f64,
}

/// Separates Lifted Minimal Knapsack Cover cuts using exact sequential 0-1 DP lifting.
pub(super) fn separate_knapsack_cover_cuts(ctx: &CutContext<'_>, out: &mut Vec<Cut>) {
    let mut cut_acc = DenseAcc::new(ctx.lp.num_cols);

    for r in 0..ctx.orig_num_rows {
        let len = ctx.lp.row_starts[r + 1] - ctx.lp.row_starts[r];
        if !(3..=200).contains(&len) {
            continue;
        }

        for dir in 0..2u8 {
            let (sign, raw_rhs) = if dir == 0 {
                if !ctx.lp.row_rhs[r].is_finite() {
                    continue;
                }
                (1.0, ctx.lp.row_rhs[r])
            } else {
                if !ctx.lp.row_lhs[r].is_finite() {
                    continue;
                }
                (-1.0, -ctx.lp.row_lhs[r])
            };

            let Some((b_knap, items)) = extract_binary_knapsack(ctx, r, sign, raw_rhs) else {
                continue;
            };

            let mut best_cut: Option<Cut> = None;
            for order_mode in 0..2u8 {
                if let Some(cut) =
                    build_lifted_cover_cut(ctx, b_knap, &items, order_mode, &mut cut_acc)
                    && best_cut
                        .as_ref()
                        .is_none_or(|prev| cut.efficacy > prev.efficacy)
                {
                    best_cut = Some(cut);
                }
            }
            if let Some(cut) = best_cut {
                out.push(cut);
            }
        }
    }
}

fn extract_binary_knapsack(
    ctx: &CutContext<'_>,
    r: usize,
    sign: f64,
    raw_rhs: f64,
) -> Option<(f64, Vec<KnapItem>)> {
    let lp = ctx.lp;
    let start = lp.row_starts[r];
    let end = lp.row_starts[r + 1];
    let mut b_knap = raw_rhs;
    let mut items = Vec::with_capacity(end - start);
    let mut total_w = 0.0_f64;
    let mut has_frac = false;

    for pos in start..end {
        let col = lp.row_cols[pos];
        let a = sign * lp.row_vals[pos];
        if a.abs() <= 1e-12 {
            continue;
        }
        if ctx.is_bin[col] && (lp.col_ub[col] - lp.col_lb[col]) > 0.5 {
            let x = ctx.primal[col].clamp(0.0, 1.0);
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
            items.push(KnapItem {
                col,
                weight,
                complemented,
                y_lp,
            });
        } else if a > 0.0 && lp.col_lb[col].is_finite() {
            b_knap -= a * lp.col_lb[col];
        } else if a < 0.0 && lp.col_ub[col].is_finite() {
            b_knap -= a * lp.col_ub[col];
        } else {
            return None;
        }
    }

    if !has_frac
        || items.len() < 3
        || b_knap <= 1e-6
        || total_w <= b_knap + 1e-6 * (1.0 + b_knap.abs())
    {
        return None;
    }
    Some((b_knap, items))
}

fn find_minimal_cover(
    items: &[KnapItem],
    b_knap: f64,
    order_mode: u8,
) -> Option<(Vec<usize>, Vec<bool>)> {
    let mut order: Vec<usize> = (0..items.len()).collect();
    if order_mode == 0 {
        order.sort_by(|&i, &j| {
            let si = (1.0 - items[i].y_lp) / items[i].weight.max(1e-9);
            let sj = (1.0 - items[j].y_lp) / items[j].weight.max(1e-9);
            si.total_cmp(&sj)
                .then_with(|| items[j].weight.total_cmp(&items[i].weight))
                .then_with(|| items[i].col.cmp(&items[j].col))
        });
    } else {
        order.sort_by(|&i, &j| {
            items[j]
                .y_lp
                .total_cmp(&items[i].y_lp)
                .then_with(|| items[j].weight.total_cmp(&items[i].weight))
                .then_with(|| items[i].col.cmp(&items[j].col))
        });
    }

    let cover_eps = 1e-6 * (1.0 + b_knap.abs());
    let mut in_cover = vec![false; items.len()];
    let mut cover: Vec<usize> = Vec::new();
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
    });
    let mut minimal_cover = Vec::with_capacity(cover.len());
    for idx in cover {
        if cover_w - items[idx].weight > b_knap + cover_eps {
            cover_w -= items[idx].weight;
            in_cover[idx] = false;
        } else {
            minimal_cover.push(idx);
        }
    }
    if !(2..=40).contains(&minimal_cover.len()) {
        return None;
    }
    Some((minimal_cover, in_cover))
}

fn build_lifted_cover_cut(
    ctx: &CutContext<'_>,
    b_knap: f64,
    items: &[KnapItem],
    order_mode: u8,
    cut_acc: &mut DenseAcc,
) -> Option<Cut> {
    let (mut minimal_cover, in_cover) = find_minimal_cover(items, b_knap, order_mode)?;
    let cover_rhs = minimal_cover.len() - 1;

    minimal_cover.sort_by(|&i, &j| items[i].weight.total_cmp(&items[j].weight));
    let mut min_weight = vec![f64::INFINITY; cover_rhs + 1];
    min_weight[0] = 0.0;
    let mut pref = 0.0_f64;
    for (k, &idx) in minimal_cover.iter().take(cover_rhs).enumerate() {
        pref += items[idx].weight;
        min_weight[k + 1] = pref;
    }

    let mut lifted_coeffs = vec![0usize; items.len()];
    for &idx in &minimal_cover {
        lifted_coeffs[idx] = 1;
    }

    let mut non_cover: Vec<usize> = (0..items.len()).filter(|&idx| !in_cover[idx]).collect();
    non_cover.sort_by(|&i, &j| {
        items[j]
            .y_lp
            .total_cmp(&items[i].y_lp)
            .then_with(|| items[j].weight.total_cmp(&items[i].weight))
            .then_with(|| items[i].col.cmp(&items[j].col))
    });

    let dp_tol = 1e-6 * (1.0 + b_knap.abs());
    for idx in non_cover {
        let w_j = items[idx].weight;
        let b_rem = b_knap - w_j;
        if b_rem < -dp_tol {
            continue;
        }
        let mut k_star = 0usize;
        for (k, &mw) in min_weight.iter().enumerate() {
            if mw <= b_rem + dp_tol {
                k_star = k;
            }
        }
        let alpha = cover_rhs.saturating_sub(k_star);
        if alpha > 0 {
            lifted_coeffs[idx] = alpha;
            for k in (1..=cover_rhs).rev() {
                let cand_w = min_weight[k.saturating_sub(alpha)] + w_j;
                if cand_w < min_weight[k] {
                    min_weight[k] = cand_w;
                }
            }
        }
    }

    let lhs_y: f64 = lifted_coeffs
        .iter()
        .enumerate()
        .map(|(idx, &a)| (a as f64) * items[idx].y_lp)
        .sum();
    if lhs_y <= (cover_rhs as f64) + 1e-3 {
        return None;
    }

    cut_acc.clear();
    let mut rhs_x = cover_rhs as f64;
    for (idx, &alpha) in lifted_coeffs.iter().enumerate() {
        if alpha == 0 {
            continue;
        }
        let item = items[idx];
        let a_f = alpha as f64;
        if item.complemented {
            rhs_x -= a_f;
            cut_acc.add(item.col, -a_f);
        } else {
            cut_acc.add(item.col, a_f);
        }
    }
    ctx.finalize_cut(cut_acc, rhs_x)
}
