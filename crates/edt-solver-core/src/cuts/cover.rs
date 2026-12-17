//! Lifted Minimal Knapsack Cover cut separator with exact sequential 0-1 DP
//! up-lifting and Gu-Nemhauser-Savelsbergh (GNS) down-lifting.

use crate::cuts::Cut;
use crate::cuts::pool::{CutContext, DenseAcc};

const MAX_COVER_LEN: usize = 40;
const MAX_DOWN_LIFT_VARS: usize = 24;
const MAX_DP_TABLE: usize = 2048;

#[derive(Clone, Copy)]
struct KnapItem {
    col: usize,
    weight: f64,
    complemented: bool,
    y_lp: f64,
}

/// Separates Lifted Minimal Knapsack Cover cuts using exact sequential 0-1 DP up-lifting
/// and GNS down-lifting of variables at `y_lp == 1`.
pub(super) fn separate_knapsack_cover_cuts(ctx: &CutContext<'_>, out: &mut Vec<Cut>) {
    let mut cut_acc = DenseAcc::new(ctx.lp.num_cols);
    let mut work = ctx.orig_num_rows as u64;

    for r in 0..ctx.orig_num_rows {
        let len = ctx.lp.row_starts[r + 1] - ctx.lp.row_starts[r];
        if !(3..=200).contains(&len) {
            continue;
        }
        work = work.saturating_add(len as u64);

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

            let Some((b_knap, total_w, items)) = extract_binary_knapsack(ctx, r, sign, raw_rhs)
            else {
                continue;
            };
            work = work.saturating_add((items.len() * 4) as u64);

            let mut best_std: Option<Cut> = None;
            for order_mode in 0..2u8 {
                if let Some(cut) = build_lifted_cover_cut(
                    ctx,
                    (b_knap, total_w),
                    &items,
                    order_mode,
                    false,
                    &mut cut_acc,
                ) && best_std
                    .as_ref()
                    .is_none_or(|prev| cut.efficacy > prev.efficacy)
                {
                    best_std = Some(cut);
                }
            }
            if let Some(cut) = best_std {
                out.push(cut);
            }

            if items.iter().any(|it| it.y_lp >= 1.0 - 1e-6) {
                let mut best_down: Option<Cut> = None;
                for order_mode in 0..2u8 {
                    if let Some(cut) = build_lifted_cover_cut(
                        ctx,
                        (b_knap, total_w),
                        &items,
                        order_mode,
                        true,
                        &mut cut_acc,
                    ) && best_down
                        .as_ref()
                        .is_none_or(|prev| cut.efficacy > prev.efficacy)
                    {
                        best_down = Some(cut);
                    }
                }
                if let Some(cut) = best_down {
                    out.push(cut);
                }
            }
        }
    }
    crate::work::add(work.max(1));
}

fn extract_binary_knapsack(
    ctx: &CutContext<'_>,
    r: usize,
    sign: f64,
    raw_rhs: f64,
) -> Option<(f64, f64, Vec<KnapItem>)> {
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
        if a == 0.0 {
            continue;
        }
        if a.abs() <= 1e-12 {
            if a > 0.0 && lp.col_lb[col].is_finite() {
                b_knap -= a * lp.col_lb[col];
                continue;
            }
            if a < 0.0 && lp.col_ub[col].is_finite() {
                b_knap -= a * lp.col_ub[col];
                continue;
            }
            return None;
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
        || !b_knap.is_finite()
        || b_knap <= 1e-6
        || total_w <= b_knap + 1e-6 * (1.0 + b_knap.abs())
    {
        return None;
    }
    Some((b_knap, total_w, items))
}

/// Selects a subset `F` of variables fixed at `y_lp == 1` to down-lift, ensuring the
/// remaining reduced knapsack `(N \ F, b_rem)` still admits a valid cover.
fn select_down_lift_set(
    items: &[KnapItem],
    b_knap: f64,
    total_w: f64,
) -> (Vec<usize>, Vec<bool>, f64) {
    let mut ones: Vec<usize> = (0..items.len())
        .filter(|&i| items[i].y_lp >= 1.0 - 1e-6)
        .collect();
    ones.sort_by(|&i, &j| {
        items[j]
            .weight
            .total_cmp(&items[i].weight)
            .then_with(|| items[i].col.cmp(&items[j].col))
    });

    let cover_eps = 1e-6 * (1.0 + b_knap.abs());
    let mut fixed = Vec::new();
    let mut is_fixed = vec![false; items.len()];
    let mut fixed_w = 0.0_f64;
    let mut rem_count = items.len();

    for idx in ones {
        if fixed.len() >= MAX_DOWN_LIFT_VARS || rem_count <= 2 {
            break;
        }
        let next_fixed_w = fixed_w + items[idx].weight;
        let next_b = b_knap - next_fixed_w;
        let next_rem_w = total_w - next_fixed_w;
        if next_b > cover_eps && next_rem_w > next_b + cover_eps {
            fixed.push(idx);
            is_fixed[idx] = true;
            fixed_w = next_fixed_w;
            rem_count -= 1;
        }
    }
    (fixed, is_fixed, fixed_w)
}

fn find_minimal_cover(
    items: &[KnapItem],
    is_fixed: &[bool],
    b_cur: f64,
    order_mode: u8,
) -> Option<(Vec<usize>, Vec<bool>)> {
    let mut order: Vec<usize> = (0..items.len()).filter(|&i| !is_fixed[i]).collect();
    if order.len() < 2 {
        return None;
    }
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

    let cover_eps = 1e-6 * (1.0 + b_cur.abs());
    let mut in_cover = vec![false; items.len()];
    let mut cover: Vec<usize> = Vec::new();
    let mut cover_w = 0.0_f64;
    for &idx in &order {
        cover.push(idx);
        in_cover[idx] = true;
        cover_w += items[idx].weight;
        if cover_w > b_cur + cover_eps {
            break;
        }
    }
    if cover_w <= b_cur + cover_eps || cover.len() < 2 {
        return None;
    }

    cover.sort_by(|&i, &j| {
        items[i]
            .y_lp
            .total_cmp(&items[j].y_lp)
            .then_with(|| items[i].weight.total_cmp(&items[j].weight))
            .then_with(|| items[i].col.cmp(&items[j].col))
    });
    let mut minimal_cover = Vec::with_capacity(cover.len());
    for idx in cover {
        if cover_w - items[idx].weight > b_cur + cover_eps {
            cover_w -= items[idx].weight;
            in_cover[idx] = false;
        } else {
            minimal_cover.push(idx);
        }
    }
    if !(2..=MAX_COVER_LEN).contains(&minimal_cover.len()) {
        return None;
    }
    Some((minimal_cover, in_cover))
}

#[inline]
fn dp_max_reachable_value(min_weight: &[f64], cap_with_tol: f64) -> usize {
    let mut k_star = 0usize;
    for (k, &mw) in min_weight.iter().enumerate() {
        if mw <= cap_with_tol {
            k_star = k;
        }
    }
    k_star
}

fn dp_add_item(min_weight: &mut Vec<f64>, alpha: usize, weight: f64, target_max_k: usize) {
    if min_weight.len() < target_max_k + 1 {
        min_weight.resize(target_max_k + 1, f64::INFINITY);
    }
    for k in (1..=target_max_k).rev() {
        let cand_w = min_weight[k.saturating_sub(alpha)] + weight;
        if cand_w < min_weight[k] {
            min_weight[k] = cand_w;
        }
    }
}

struct LiftState {
    min_weight: Vec<f64>,
    lifted_coeffs: Vec<usize>,
    rhs_cur: usize,
    sum_alpha: usize,
    dp_tol: f64,
}

impl LiftState {
    fn init(
        items: &[KnapItem],
        minimal_cover: &mut [usize],
        track_full_sum: bool,
        dp_tol: f64,
    ) -> Self {
        let rhs_cur = minimal_cover.len() - 1;
        let sum_alpha = minimal_cover.len();
        minimal_cover.sort_by(|&i, &j| items[i].weight.total_cmp(&items[j].weight));

        let table_max = if track_full_sum { sum_alpha } else { rhs_cur };
        let mut min_weight = vec![f64::INFINITY; table_max + 1];
        min_weight[0] = 0.0;
        let mut pref = 0.0_f64;
        for (k, &idx) in minimal_cover.iter().take(table_max).enumerate() {
            pref += items[idx].weight;
            min_weight[k + 1] = pref;
        }

        let mut lifted_coeffs = vec![0usize; items.len()];
        for &idx in minimal_cover.iter() {
            lifted_coeffs[idx] = 1;
        }
        Self {
            min_weight,
            lifted_coeffs,
            rhs_cur,
            sum_alpha,
            dp_tol,
        }
    }

    fn up_lift_item(&mut self, idx: usize, w_j: f64, b_cur: f64, track_full_sum: bool) {
        let b_rem = b_cur - w_j;
        let alpha = if b_rem < -self.dp_tol {
            // `y_j = 1` is infeasible at current capacity `b_cur`; `alpha = rhs_cur` is exact.
            self.rhs_cur
        } else {
            let k_star = dp_max_reachable_value(&self.min_weight, b_rem + self.dp_tol);
            self.rhs_cur.saturating_sub(k_star)
        };
        if alpha == 0 {
            return;
        }
        if track_full_sum && self.sum_alpha + alpha > MAX_DP_TABLE {
            return;
        }
        self.lifted_coeffs[idx] = alpha;
        self.sum_alpha += alpha;
        let target_max = if track_full_sum {
            self.sum_alpha
        } else {
            self.rhs_cur
        };
        dp_add_item(&mut self.min_weight, alpha, w_j, target_max);
    }

    fn down_lift_item(&mut self, idx: usize, w_f: f64, b_new: f64) -> bool {
        let zeta = dp_max_reachable_value(&self.min_weight, b_new + self.dp_tol);
        let gamma = zeta.saturating_sub(self.rhs_cur);
        self.rhs_cur += gamma;
        if gamma == 0 {
            return true;
        }
        if self.sum_alpha + gamma > MAX_DP_TABLE {
            return false;
        }
        self.lifted_coeffs[idx] = gamma;
        self.sum_alpha += gamma;
        dp_add_item(&mut self.min_weight, gamma, w_f, self.sum_alpha);
        true
    }
}

fn build_lifted_cover_cut(
    ctx: &CutContext<'_>,
    knap_bounds: (f64, f64),
    items: &[KnapItem],
    order_mode: u8,
    use_down_lift: bool,
    cut_acc: &mut DenseAcc,
) -> Option<Cut> {
    let (b_knap, total_w) = knap_bounds;
    let (fixed_ones, is_fixed, fixed_w) = if use_down_lift {
        select_down_lift_set(items, b_knap, total_w)
    } else {
        (Vec::new(), vec![false; items.len()], 0.0)
    };
    if use_down_lift && fixed_ones.is_empty() {
        return None;
    }

    let b_reduced = b_knap - fixed_w;
    let (mut minimal_cover, in_cover) =
        find_minimal_cover(items, &is_fixed, b_reduced, order_mode)?;
    let dp_tol = 1e-6 * (1.0 + b_knap.abs() + total_w);
    let has_down_lift = !fixed_ones.is_empty();
    let mut state = LiftState::init(items, &mut minimal_cover, has_down_lift, dp_tol);

    let mut non_cover_frac: Vec<usize> = Vec::new();
    let mut non_cover_zero: Vec<usize> = Vec::new();
    for idx in 0..items.len() {
        if in_cover[idx] || is_fixed[idx] {
            continue;
        }
        if items[idx].y_lp > 1e-6 {
            non_cover_frac.push(idx);
        } else {
            non_cover_zero.push(idx);
        }
    }
    let sort_non_cover = |list: &mut Vec<usize>| {
        list.sort_by(|&i, &j| {
            items[j]
                .y_lp
                .total_cmp(&items[i].y_lp)
                .then_with(|| items[j].weight.total_cmp(&items[i].weight))
                .then_with(|| items[i].col.cmp(&items[j].col))
        });
    };
    sort_non_cover(&mut non_cover_frac);
    sort_non_cover(&mut non_cover_zero);

    // Phase 1: Up-lift fractional non-cover variables on reduced capacity `b_reduced`.
    // In `order_mode == 1` with down-lifting, also up-lift zero-valued non-cover variables
    // before down-lifting `F` to strengthen coefficients on heavy `N_0` items.
    for idx in non_cover_frac {
        state.up_lift_item(idx, items[idx].weight, b_reduced, has_down_lift);
    }
    let lift_zeros_before_down = has_down_lift && order_mode == 1;
    if lift_zeros_before_down {
        for &idx in &non_cover_zero {
            state.up_lift_item(idx, items[idx].weight, b_reduced, true);
        }
    }

    // Phase 2: Down-lift all fixed `y_lp == 1` variables (must complete every one for validity).
    let mut rem_fixed_w = fixed_w;
    for (pos, &idx) in fixed_ones.iter().enumerate() {
        rem_fixed_w -= items[idx].weight;
        let b_new = if pos + 1 == fixed_ones.len() {
            b_knap
        } else {
            b_knap - rem_fixed_w.max(0.0)
        };
        if !state.down_lift_item(idx, items[idx].weight, b_new) {
            return None;
        }
    }

    // Phase 3: Up-lift remaining zero-valued non-cover variables on full capacity `b_knap`.
    if !lift_zeros_before_down {
        if state.min_weight.len() > state.rhs_cur + 1 {
            state.min_weight.truncate(state.rhs_cur + 1);
        }
        for idx in non_cover_zero {
            state.up_lift_item(idx, items[idx].weight, b_knap, false);
        }
    }

    let lhs_y: f64 = state
        .lifted_coeffs
        .iter()
        .enumerate()
        .map(|(idx, &a)| (a as f64) * items[idx].y_lp)
        .sum();
    if lhs_y <= (state.rhs_cur as f64) + 1e-3 {
        return None;
    }

    cut_acc.clear();
    let mut rhs_x = state.rhs_cur as f64;
    for (idx, &alpha) in state.lifted_coeffs.iter().enumerate() {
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
