//! Lifted Minimal Knapsack Cover cut separator with exact sequential 0-1 DP
//! up-lifting and Gu-Nemhauser-Savelsbergh (GNS) down-lifting.

use crate::cuts::Cut;
use crate::cuts::pool::{CutContext, DenseAcc, lit_neg, lit_pos};
use crate::cuts::sep_kernel::{
    add_lit_term, collect_row_side_cands, minimalize_cover, relax_term_to_bound, update_best_cut,
};

const MAX_COVER_LEN: usize = 40;
const MAX_DOWN_LIFT_VARS: usize = 24;
const MAX_DOWN_LIFT_ROW_LEN: usize = 250;
const MAX_DP_TABLE: usize = 2048;
const MAX_COVER_ENTRY_BUDGET: usize = 250_000;
const MAX_COVER_DP_WORK_PER_CALL: usize = 64_000;

#[derive(Clone, Copy)]
struct KnapItem {
    col: usize,
    weight: f64,
    complemented: bool,
    y_lp: f64,
}

fn separate_best_over_orders(
    ctx: &CutContext<'_>,
    knap_bounds: (f64, f64),
    items: &[KnapItem],
    use_down_lift: bool,
    cut_acc: &mut DenseAcc,
    work: &mut (u64, usize),
) -> Option<Cut> {
    let mut best = None;
    for order_mode in 0..2u8 {
        let (cut_opt, dp_work) =
            build_lifted_cover_cut(ctx, knap_bounds, items, order_mode, use_down_lift, cut_acc);
        work.0 = work.0.saturating_add(dp_work as u64);
        work.1 = work.1.saturating_add(dp_work / 8);
        update_best_cut(&mut best, cut_opt);
    }
    best
}

/// Separates Lifted Minimal Knapsack Cover cuts using exact sequential 0-1 DP up-lifting
/// and GNS down-lifting of variables at `y_lp == 1`.
pub(super) fn separate_knapsack_cover_cuts(ctx: &CutContext<'_>, out: &mut Vec<Cut>) {
    let lp = ctx.lp;
    let mut cut_acc = DenseAcc::new(lp.num_cols);
    let cands = collect_row_side_cands(
        ctx,
        3,
        false,
        |_, start, end| {
            let (mut row_act, mut has_frac_bin) = (0.0_f64, false);
            for pos in start..end {
                let (col, a) = (lp.row_cols[pos], lp.row_vals[pos]);
                let x = ctx.primal[col];
                row_act += a * x;
                has_frac_bin |= a.abs() > 1e-12
                    && ctx.is_bin[col]
                    && (lp.col_ub[col] - lp.col_lb[col]) > 0.5
                    && (1e-4..(1.0 - 1e-4)).contains(&x.clamp(0.0, 1.0));
            }
            has_frac_bin.then_some((row_act, false))
        },
        |c| c.is_tight || c.len <= 200,
    );
    let mut work = (
        (ctx.orig_num_rows + lp.row_starts[ctx.orig_num_rows]) as u64,
        0usize,
    );

    for cand in cands {
        if work.1 >= MAX_COVER_ENTRY_BUDGET {
            break;
        }
        work.1 = work.1.saturating_add(cand.len);
        work.0 = work.0.saturating_add(cand.len as u64);

        let Some((b_knap, total_w, items)) =
            extract_binary_knapsack(ctx, cand.row, cand.sign, cand.raw_rhs)
        else {
            continue;
        };
        work.0 = work.0.saturating_add((items.len() * 4) as u64);

        if let Some(cut) = separate_best_over_orders(
            ctx,
            (b_knap, total_w),
            &items,
            false,
            &mut cut_acc,
            &mut work,
        ) {
            out.push(cut);
        }
        if items.len() <= MAX_DOWN_LIFT_ROW_LEN
            && work.1 < MAX_COVER_ENTRY_BUDGET
            && items.iter().any(|it| it.y_lp >= 1.0 - 1e-6)
            && let Some(cut) = separate_best_over_orders(
                ctx,
                (b_knap, total_w),
                &items,
                true,
                &mut cut_acc,
                &mut work,
            )
        {
            out.push(cut);
        }
    }
    crate::work::add(work.0.max(1));
}

fn extract_binary_knapsack(
    ctx: &CutContext<'_>,
    r: usize,
    sign: f64,
    raw_rhs: f64,
) -> Option<(f64, f64, Vec<KnapItem>)> {
    let lp = ctx.lp;
    let (start, end) = (lp.row_starts[r], lp.row_starts[r + 1]);
    let (mut b_knap, mut total_w, mut has_frac) = (raw_rhs, 0.0_f64, false);
    let mut items = Vec::with_capacity(end - start);

    for pos in start..end {
        let col = lp.row_cols[pos];
        let a = sign * lp.row_vals[pos];
        if a == 0.0 {
            continue;
        }
        if a.abs() > 1e-12 && ctx.is_bin[col] && (lp.col_ub[col] - lp.col_lb[col]) > 0.5 {
            let x = ctx.primal[col].clamp(0.0, 1.0);
            let (weight, complemented, y_lp) = if a > 0.0 {
                (a, false, x)
            } else {
                b_knap += -a;
                (-a, true, 1.0 - x)
            };
            total_w += weight;
            has_frac |= (1e-4..(1.0 - 1e-4)).contains(&y_lp);
            items.push(KnapItem {
                col,
                weight,
                complemented,
                y_lp,
            });
        } else if !relax_term_to_bound(lp, col, a, &mut b_knap) {
            return None;
        }
    }

    (has_frac
        && items.len() >= 3
        && b_knap.is_finite()
        && b_knap > 1e-6
        && total_w > b_knap + 1e-6 * (1.0 + b_knap.abs()))
    .then_some((b_knap, total_w, items))
}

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
    let (mut fixed, mut is_fixed, mut fixed_w, mut rem_count) =
        (Vec::new(), vec![false; items.len()], 0.0_f64, items.len());

    for idx in ones {
        if fixed.len() >= MAX_DOWN_LIFT_VARS || rem_count <= 2 {
            break;
        }
        let next_fixed_w = fixed_w + items[idx].weight;
        let next_b = b_knap - next_fixed_w;
        if next_b > cover_eps && (total_w - next_fixed_w) > next_b + cover_eps {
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
    order.sort_by(|&i, &j| {
        let primary = if order_mode == 0 {
            let si = (1.0 - items[i].y_lp) / items[i].weight.max(1e-9);
            let sj = (1.0 - items[j].y_lp) / items[j].weight.max(1e-9);
            si.total_cmp(&sj)
        } else {
            items[j].y_lp.total_cmp(&items[i].y_lp)
        };
        primary
            .then_with(|| items[j].weight.total_cmp(&items[i].weight))
            .then_with(|| items[i].col.cmp(&items[j].col))
    });

    let cover_eps = 1e-6 * (1.0 + b_cur.abs());
    let (minimal_cover, in_cover, _) = minimalize_cover(
        &order,
        items.len(),
        b_cur,
        cover_eps,
        |idx| items[idx].weight,
        |i, j| {
            items[i]
                .y_lp
                .total_cmp(&items[j].y_lp)
                .then_with(|| items[i].weight.total_cmp(&items[j].weight))
                .then_with(|| items[i].col.cmp(&items[j].col))
        },
    )?;
    (2..=MAX_COVER_LEN)
        .contains(&minimal_cover.len())
        .then_some((minimal_cover, in_cover))
}

#[inline]
fn dp_max_reachable_value(min_weight: &[f64], cap_with_tol: f64) -> usize {
    min_weight
        .iter()
        .enumerate()
        .rev()
        .find_map(|(k, &mw)| (mw <= cap_with_tol).then_some(k))
        .unwrap_or(0)
}

fn dp_add_item(min_weight: &mut Vec<f64>, alpha: usize, weight: f64, target_max_k: usize) {
    if min_weight.len() < target_max_k + 1 {
        min_weight.resize(target_max_k + 1, f64::INFINITY);
    }
    for k in (1..=target_max_k).rev() {
        min_weight[k] = min_weight[k].min(min_weight[k.saturating_sub(alpha)] + weight);
    }
}

struct LiftState {
    min_weight: Vec<f64>,
    lifted_coeffs: Vec<usize>,
    rhs_cur: usize,
    sum_alpha: usize,
    dp_tol: f64,
    dp_work: usize,
}

impl LiftState {
    fn init(
        items: &[KnapItem],
        minimal_cover: &mut [usize],
        track_full_sum: bool,
        dp_tol: f64,
    ) -> Self {
        let (rhs_cur, sum_alpha) = (minimal_cover.len() - 1, minimal_cover.len());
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
            dp_work: table_max + 1,
        }
    }

    fn dot_lp(&self, items: &[KnapItem]) -> f64 {
        self.lifted_coeffs
            .iter()
            .zip(items.iter())
            .map(|(&a, it)| (a as f64) * it.y_lp)
            .sum()
    }

    fn commit_coeff(&mut self, idx: usize, coeff: usize, weight: f64, target_max: usize) {
        self.lifted_coeffs[idx] = coeff;
        self.sum_alpha += coeff;
        self.dp_work = self.dp_work.saturating_add(target_max);
        dp_add_item(&mut self.min_weight, coeff, weight, target_max);
    }

    fn up_lift_list(
        &mut self,
        items: &[KnapItem],
        list: &[usize],
        b_cur: f64,
        track_full_sum: bool,
    ) {
        for &idx in list {
            if self.dp_work >= MAX_COVER_DP_WORK_PER_CALL {
                break;
            }
            let (w_j, b_rem) = (items[idx].weight, b_cur - items[idx].weight);
            if b_rem >= -self.dp_tol && self.min_weight[self.rhs_cur] <= b_rem + self.dp_tol {
                self.dp_work = self.dp_work.saturating_add(1);
                continue;
            }
            let alpha = if b_rem < -self.dp_tol {
                self.dp_work = self.dp_work.saturating_add(1);
                self.rhs_cur
            } else {
                self.dp_work = self.dp_work.saturating_add(self.min_weight.len());
                self.rhs_cur.saturating_sub(dp_max_reachable_value(
                    &self.min_weight,
                    b_rem + self.dp_tol,
                ))
            };
            if alpha == 0 || (track_full_sum && self.sum_alpha + alpha > MAX_DP_TABLE) {
                continue;
            }
            let target_max = if track_full_sum {
                self.sum_alpha + alpha
            } else {
                self.rhs_cur
            };
            self.commit_coeff(idx, alpha, w_j, target_max);
        }
    }

    fn down_lift_item(&mut self, idx: usize, w_f: f64, b_new: f64) -> bool {
        self.dp_work = self.dp_work.saturating_add(self.min_weight.len());
        let gamma = dp_max_reachable_value(&self.min_weight, b_new + self.dp_tol)
            .saturating_sub(self.rhs_cur);
        self.rhs_cur += gamma;
        if gamma == 0 {
            return true;
        }
        if self.sum_alpha + gamma > MAX_DP_TABLE {
            return false;
        }
        self.commit_coeff(idx, gamma, w_f, self.sum_alpha + gamma);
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
) -> (Option<Cut>, usize) {
    let (b_knap, total_w) = knap_bounds;
    let (fixed_ones, is_fixed, fixed_w) = if use_down_lift {
        select_down_lift_set(items, b_knap, total_w)
    } else {
        (Vec::new(), vec![false; items.len()], 0.0)
    };
    if use_down_lift && fixed_ones.is_empty() {
        return (None, 0);
    }

    let b_reduced = b_knap - fixed_w;
    let Some((mut minimal_cover, in_cover)) =
        find_minimal_cover(items, &is_fixed, b_reduced, order_mode)
    else {
        return (None, 0);
    };
    let dp_tol = 1e-6 * (1.0 + b_knap.abs() + total_w);
    let has_down_lift = !fixed_ones.is_empty();
    let mut state = LiftState::init(items, &mut minimal_cover, has_down_lift, dp_tol);

    let (mut non_cover_frac, mut non_cover_zero) = (Vec::new(), Vec::new());
    for idx in 0..items.len() {
        if !in_cover[idx] && !is_fixed[idx] {
            if items[idx].y_lp > 1e-6 {
                non_cover_frac.push(idx);
            } else {
                non_cover_zero.push(idx);
            }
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
    state.up_lift_list(items, &non_cover_frac, b_reduced, has_down_lift);
    let lift_zeros_before_down = has_down_lift && order_mode == 1;
    if lift_zeros_before_down {
        sort_non_cover(&mut non_cover_zero);
        state.up_lift_list(items, &non_cover_zero, b_reduced, true);
    }

    let mut rem_fixed_w = fixed_w;
    for (pos, &idx) in fixed_ones.iter().enumerate() {
        rem_fixed_w -= items[idx].weight;
        let b_new = if pos + 1 == fixed_ones.len() {
            b_knap
        } else {
            b_knap - rem_fixed_w.max(0.0)
        };
        if !state.down_lift_item(idx, items[idx].weight, b_new) {
            return (None, state.dp_work);
        }
    }

    if !lift_zeros_before_down {
        let max_zero_gain =
            (state.rhs_cur as f64) * non_cover_zero.iter().map(|&i| items[i].y_lp).sum::<f64>();
        if state.dot_lp(items) + max_zero_gain <= (state.rhs_cur as f64) + 1e-3 {
            return (None, state.dp_work);
        }
        sort_non_cover(&mut non_cover_zero);
        state.min_weight.truncate(state.rhs_cur + 1);
        state.up_lift_list(items, &non_cover_zero, b_knap, false);
    }

    (
        emit_lifted_cover_cut(ctx, items, &state, cut_acc),
        state.dp_work,
    )
}

fn emit_lifted_cover_cut(
    ctx: &CutContext<'_>,
    items: &[KnapItem],
    state: &LiftState,
    cut_acc: &mut DenseAcc,
) -> Option<Cut> {
    if state.dot_lp(items) <= (state.rhs_cur as f64) + 1e-3 {
        return None;
    }
    cut_acc.clear();
    let mut rhs_x = state.rhs_cur as f64;
    for (idx, &alpha) in state.lifted_coeffs.iter().enumerate() {
        if alpha != 0 {
            let it = items[idx];
            let lit = if it.complemented {
                lit_neg(it.col)
            } else {
                lit_pos(it.col)
            };
            add_lit_term(cut_acc, lit, alpha as f64, &mut rhs_x);
        }
    }
    ctx.finalize_cut(cut_acc, rhs_x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::lp::LpProblem;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    #[test]
    fn long_tight_binary_knapsack_separates_valid_lifted_cover_cut() {
        let n = 260usize;
        let vars: Vec<Variable> = (0..n)
            .map(|j| Variable {
                name: format!("x{j}"),
                obj: -1.0,
                lb: 0.0,
                ub: 1.0,
                var_type: VarType::Binary,
            })
            .collect();
        let mut vals = vec![5.0; n];
        vals[0] = 4.0;
        vals[1] = 4.0;
        vals[2] = 4.0;
        let rows = vec![ConstraintRow {
            name: "knap".into(),
            cols: (0..n).map(|j| ColIdx(j as u32)).collect(),
            vals,
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 10.0,
        }];
        let prob = MipProblem::new(
            "long_cover".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&prob, None, None);

        let mut primal = vec![0.0; n];
        primal[0] = 1.0;
        primal[1] = 0.75;
        primal[2] = 0.75;
        let is_int = vec![true; n];
        let is_bin = vec![true; n];
        let row_is_int_slack = vec![true];
        let vubs = vec![None; n];
        let ctx = CutContext {
            lp: &lp,
            primal: &primal,
            is_int: &is_int,
            is_bin: &is_bin,
            row_is_int_slack: &row_is_int_slack,
            vubs: &vubs,
            vlbs: &[],
            orig_num_rows: 1,
            max_cut_nnz: n,
        };

        let mut cuts = Vec::new();
        separate_knapsack_cover_cuts(&ctx, &mut cuts);
        assert!(
            !cuts.is_empty(),
            "expected lifted cover cut from 260-column tight binary knapsack row"
        );

        let eval = |cut: &Cut, ones: &[usize]| -> f64 {
            cut.cols
                .iter()
                .zip(cut.vals.iter())
                .filter(|&(&c, _)| ones.contains(&c))
                .map(|(_, &v)| v)
                .sum()
        };
        for cut in &cuts {
            let lhs_lp: f64 = cut
                .cols
                .iter()
                .zip(cut.vals.iter())
                .map(|(&c, &v)| v * primal[c])
                .sum();
            assert!(
                lhs_lp > cut.rhs + 1e-4,
                "cover cut not violated: lhs={lhs_lp} rhs={}",
                cut.rhs
            );
            assert!(0.0 <= cut.rhs + 1e-7, "cover cut cuts off zero vector");
            for pair in [
                &[0usize, 1][..],
                &[0, 2],
                &[1, 2],
                &[0, 3],
                &[3, 4],
                &[0, 259],
                &[100, 200],
            ] {
                assert!(
                    eval(cut, pair) <= cut.rhs + 1e-7,
                    "cover cut cuts off feasible pair {pair:?}: lhs={} rhs={}",
                    eval(cut, pair),
                    cut.rhs
                );
            }
        }
    }
}
