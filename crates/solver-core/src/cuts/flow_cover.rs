//! Padberg-Van Roy-Wolsey Generalized Lifted Flow-Cover cut separator.

use crate::cuts::Cut;
use crate::cuts::pool::{CutContext, DenseAcc};

#[derive(Clone, Copy)]
struct FlowArc {
    cont_col: usize,
    bin_col: usize,
    scale: f64,
    cap: f64,
    y_lp: f64,
    z_lp: f64,
    lb_cont: f64,
}

struct FlowRow {
    d: f64,
    n_plus: Vec<FlowArc>,
    n_minus: Vec<FlowArc>,
    other_neg: Vec<(usize, f64, f64)>,
}

/// Separates Padberg-Van Roy-Wolsey Generalized Lifted Flow-Cover inequalities on
/// fixed-charge flow rows `sum_{N+} a_j y_j - sum_{N-} |a_j| y_j <= d` with `0 <= y_j <= u_j z_j`.
pub(super) fn separate_flow_cover_cuts(ctx: &CutContext<'_>, out: &mut Vec<Cut>) {
    let mut cut_acc = DenseAcc::new(ctx.lp.num_cols);

    for r in 0..ctx.orig_num_rows {
        let len = ctx.lp.row_starts[r + 1] - ctx.lp.row_starts[r];
        if !(2..=200).contains(&len) {
            continue;
        }

        for dir in 0..2u8 {
            let (row_sign, raw_rhs) = if dir == 0 {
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

            let Some(flow) = extract_flow_row(ctx, r, row_sign, raw_rhs) else {
                continue;
            };
            let Some(cover) = build_minimal_flow_cover(&flow) else {
                continue;
            };
            if let Some(cut) = emit_lifted_flow_cover(ctx, &flow, &cover, &mut cut_acc) {
                out.push(cut);
            }
        }
    }
}

fn extract_flow_row(
    ctx: &CutContext<'_>,
    r: usize,
    row_sign: f64,
    raw_rhs: f64,
) -> Option<FlowRow> {
    let lp = ctx.lp;
    let mut d = raw_rhs;
    let mut n_plus = Vec::new();
    let mut n_minus = Vec::new();
    let mut other_neg = Vec::new();

    for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
        let c = lp.row_cols[pos];
        let a = row_sign * lp.row_vals[pos];
        if a.abs() <= 1e-12 {
            continue;
        }

        if !ctx.is_int[c]
            && let Some(vub) = ctx.vubs[c]
            && lp.col_lb[c].is_finite()
            && (vub.const_ub - lp.col_lb[c]).abs() <= 1e-8
            && lp.col_lb[vub.bin_col] >= -1e-9
            && lp.col_ub[vub.bin_col] <= 1.0 + 1e-9
        {
            let lb_c = lp.col_lb[c];
            d -= a * lb_c;
            let scale = a.abs();
            let cap = scale * vub.coeff;
            if cap <= 1e-9 || !cap.is_finite() {
                return None;
            }
            let arc = FlowArc {
                cont_col: c,
                bin_col: vub.bin_col,
                scale,
                cap,
                y_lp: (scale * (ctx.primal[c] - lb_c)).max(0.0),
                z_lp: ctx.primal[vub.bin_col].clamp(0.0, 1.0),
                lb_cont: lb_c,
            };
            if a > 0.0 {
                n_plus.push(arc);
            } else {
                n_minus.push(arc);
            }
            continue;
        }

        if !lp.col_lb[c].is_finite() {
            return None;
        }
        let lb_c = lp.col_lb[c];
        d -= a * lb_c;
        if a < 0.0 {
            other_neg.push((c, a, lb_c));
        }
    }

    if n_plus.len() < 2 || d <= 1e-6 || !d.is_finite() {
        return None;
    }
    let sum_plus_cap: f64 = n_plus.iter().map(|a| a.cap).sum();
    if sum_plus_cap <= d + 1e-6 * (1.0 + d.abs()) {
        return None;
    }
    Some(FlowRow {
        d,
        n_plus,
        n_minus,
        other_neg,
    })
}

struct FlowCover {
    minimal_c: Vec<usize>,
    in_c_plus: Vec<bool>,
    lambda: f64,
    w_bar: f64,
}

fn build_minimal_flow_cover(flow: &FlowRow) -> Option<FlowCover> {
    let mut order: Vec<usize> = (0..flow.n_plus.len()).collect();
    order.sort_by(|&i, &j| {
        flow.n_plus[j]
            .z_lp
            .total_cmp(&flow.n_plus[i].z_lp)
            .then_with(|| {
                (flow.n_plus[j].y_lp / flow.n_plus[j].cap)
                    .total_cmp(&(flow.n_plus[i].y_lp / flow.n_plus[i].cap))
            })
            .then_with(|| flow.n_plus[j].cap.total_cmp(&flow.n_plus[i].cap))
    });

    let eps = 1e-6 * (1.0 + flow.d.abs());
    let mut in_c_plus = vec![false; flow.n_plus.len()];
    let mut c_plus: Vec<usize> = Vec::new();
    let mut cap_sum = 0.0_f64;
    for &idx in &order {
        c_plus.push(idx);
        in_c_plus[idx] = true;
        cap_sum += flow.n_plus[idx].cap;
        if cap_sum > flow.d + eps {
            break;
        }
    }
    if cap_sum <= flow.d + eps {
        return None;
    }

    c_plus.sort_by(|&i, &j| {
        flow.n_plus[i]
            .z_lp
            .total_cmp(&flow.n_plus[j].z_lp)
            .then_with(|| flow.n_plus[i].cap.total_cmp(&flow.n_plus[j].cap))
    });
    let mut minimal_c = Vec::with_capacity(c_plus.len());
    for idx in c_plus {
        if cap_sum - flow.n_plus[idx].cap > flow.d + eps {
            cap_sum -= flow.n_plus[idx].cap;
            in_c_plus[idx] = false;
        } else {
            minimal_c.push(idx);
        }
    }

    let lambda = cap_sum - flow.d;
    let w_bar = minimal_c
        .iter()
        .map(|&idx| flow.n_plus[idx].cap)
        .fold(0.0_f64, f64::max);
    if lambda <= eps
        || w_bar <= lambda + eps
        || minimal_c.iter().any(|&idx| flow.n_plus[idx].cap < lambda)
    {
        return None;
    }
    Some(FlowCover {
        minimal_c,
        in_c_plus,
        lambda,
        w_bar,
    })
}

fn emit_lifted_flow_cover(
    ctx: &CutContext<'_>,
    flow: &FlowRow,
    cover: &FlowCover,
    cut_acc: &mut DenseAcc,
) -> Option<Cut> {
    cut_acc.clear();
    let mut rhs_x = flow.d;

    for &idx in &cover.minimal_c {
        let arc = flow.n_plus[idx];
        cut_acc.add(arc.cont_col, arc.scale);
        rhs_x += arc.scale * arc.lb_cont;
        let excess = (arc.cap - cover.lambda).max(0.0);
        if excess > 1e-9 {
            cut_acc.add(arc.bin_col, -excess);
            rhs_x -= excess;
        }
    }

    for (idx, &arc) in flow.n_plus.iter().enumerate() {
        if cover.in_c_plus[idx] {
            continue;
        }
        let lift_c = cover.w_bar.max(arc.cap) - cover.lambda;
        if arc.y_lp - lift_c * arc.z_lp > 1e-6 {
            cut_acc.add(arc.cont_col, arc.scale);
            rhs_x += arc.scale * arc.lb_cont;
            cut_acc.add(arc.bin_col, -lift_c);
        }
    }

    for &arc in &flow.n_minus {
        let l_coeff = arc.cap.max(cover.lambda);
        if l_coeff * arc.z_lp < arc.y_lp - 1e-6 {
            cut_acc.add(arc.bin_col, -l_coeff);
        } else {
            cut_acc.add(arc.cont_col, -arc.scale);
            rhs_x -= arc.scale * arc.lb_cont;
        }
    }

    for &(col, neg_a, lb_c) in &flow.other_neg {
        cut_acc.add(col, neg_a);
        rhs_x += neg_a * lb_c;
    }

    ctx.finalize_cut(cut_acc, rhs_x)
        .filter(|cut| cut.efficacy > 0.05)
}
