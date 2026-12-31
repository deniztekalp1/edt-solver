//! Padberg-Van Roy-Wolsey Generalized Lifted Flow-Cover cut separator,
//! including bounded multi-period / linking-variable equality aggregation.

use std::collections::BTreeSet;

use crate::cuts::Cut;
use crate::cuts::flow_cover_ls::{
    emit_lifted_flow_cover, emit_reverse_flow_cuts, separate_forward_chain_ls_cuts,
};
use crate::cuts::pool::{CutContext, DenseAcc};
use crate::lp::LpProblem;

const MAX_FLOW_SINGLE_ENTRIES: usize = 350_000;
const MAX_EQ_ROW_LEN: usize = 200;
const MAX_AGG_ROWS: usize = 12;
const MAX_AGG_ROW_NNZ: usize = 220;
const MAX_AGG_CANDIDATES: usize = 800;
const MAX_AGG_CUTS_PER_ROUND: usize = 40;
const MAX_NEIGHBORS_PER_ROW: usize = 6;
pub(super) const MIN_MULT_ABS: f64 = 1e-3;
pub(super) const MAX_MULT_ABS: f64 = 1e3;

#[derive(Clone, Copy)]
pub(super) struct FlowArc {
    pub(super) cont_col: usize,
    pub(super) bin_col: usize,
    pub(super) scale: f64,
    pub(super) cap: f64,
    pub(super) y_lp: f64,
    pub(super) z_lp: f64,
    pub(super) lb_cont: f64,
}

pub(super) struct FlowRow {
    pub(super) d: f64,
    pub(super) n_plus: Vec<FlowArc>,
    pub(super) n_minus: Vec<FlowArc>,
    pub(super) other_neg: Vec<(usize, f64, f64)>,
}

#[derive(Clone, Copy)]
enum EqOcc {
    None,
    One(usize, f64),
    Two((usize, f64), (usize, f64)),
    Many,
}

#[derive(Clone, Copy)]
struct EqEdge {
    neighbor: usize,
    link_col: usize,
    coeff_neighbor: f64,
    is_non_vub: bool,
    lp_flow: f64,
}

#[derive(Clone, Copy)]
struct FlowRowSide {
    row: usize,
    dir: u8,
    sign: f64,
    raw_rhs: f64,
    len: usize,
    is_tight: bool,
    has_frac_vub_bin: bool,
    rel_slack: f64,
}

fn collect_flow_single_candidates(ctx: &CutContext<'_>) -> Vec<FlowRowSide> {
    let lp = ctx.lp;
    let mut cands = Vec::new();
    for r in 0..ctx.orig_num_rows {
        let start = lp.row_starts[r];
        let end = lp.row_starts[r + 1];
        let len = end - start;
        if len < 2 {
            continue;
        }
        let mut row_act = 0.0_f64;
        let mut vub_count = 0usize;
        let mut has_frac_vub_bin = false;
        for pos in start..end {
            let c = lp.row_cols[pos];
            let a = lp.row_vals[pos];
            row_act += a * ctx.primal[c];
            if a.abs() > 1e-12
                && !ctx.is_int[c]
                && let Some(vub) = ctx.vubs[c]
            {
                vub_count += 1;
                let z = ctx.primal[vub.bin_col].clamp(0.0, 1.0);
                if z > 1e-4 && z < 1.0 - 1e-4 {
                    has_frac_vub_bin = true;
                }
            }
        }
        if vub_count < 1 {
            continue;
        }
        for (dir, sign, bound) in [(0u8, 1.0, lp.row_rhs[r]), (1u8, -1.0, lp.row_lhs[r])] {
            if !bound.is_finite() {
                continue;
            }
            let raw_rhs = sign * bound;
            let slack = raw_rhs - sign * row_act;
            let scale = 1.0 + raw_rhs.abs();
            cands.push(FlowRowSide {
                row: r,
                dir,
                sign,
                raw_rhs,
                len,
                is_tight: slack <= 1e-2 * scale,
                has_frac_vub_bin,
                rel_slack: (slack / scale).max(0.0),
            });
        }
    }
    cands.sort_by(|a, b| {
        let va = a.rel_slack <= 1e-5;
        let vb = b.rel_slack <= 1e-5;
        b.is_tight
            .cmp(&a.is_tight)
            .then_with(|| b.has_frac_vub_bin.cmp(&a.has_frac_vub_bin))
            .then_with(|| vb.cmp(&va))
            .then_with(|| a.len.cmp(&b.len))
            .then_with(|| a.rel_slack.total_cmp(&b.rel_slack))
            .then_with(|| a.row.cmp(&b.row))
            .then_with(|| a.dir.cmp(&b.dir))
    });
    cands
}

/// Separates Padberg-Van Roy-Wolsey Generalized Lifted Flow-Cover inequalities on
/// single fixed-charge flow rows and bounded (2..=4 row) linking-variable equality aggregations.
pub(super) fn separate_flow_cover_cuts(ctx: &CutContext<'_>, out: &mut Vec<Cut>) {
    let mut cut_acc = DenseAcc::new(ctx.lp.num_cols);
    let cands = collect_flow_single_candidates(ctx);
    let mut work = (ctx.orig_num_rows + ctx.lp.row_starts[ctx.orig_num_rows]) as u64;
    let mut entries_used = 0usize;

    for cand in cands {
        if entries_used >= MAX_FLOW_SINGLE_ENTRIES {
            break;
        }
        entries_used = entries_used.saturating_add(cand.len);
        work = work.saturating_add(cand.len as u64);
        let start = ctx.lp.row_starts[cand.row];
        let end = ctx.lp.row_starts[cand.row + 1];
        separate_row_dir(
            ctx,
            ctx.lp.row_cols[start..end]
                .iter()
                .copied()
                .zip(ctx.lp.row_vals[start..end].iter().copied()),
            cand.sign,
            cand.raw_rhs,
            &mut cut_acc,
            out,
        );
    }

    crate::work::add(work.max(1));
    separate_aggregated_eq_flow_covers(ctx, &mut cut_acc, out);
    separate_forward_chain_ls_cuts(ctx, &mut cut_acc, out);
}

#[inline]
pub(super) fn is_eq_row(lp: &LpProblem, r: usize) -> bool {
    lp.row_lhs[r].is_finite()
        && lp.row_rhs[r].is_finite()
        && (lp.row_rhs[r] - lp.row_lhs[r]).abs() <= 1e-9
}

#[inline]
fn exact_cancel_mult(a_cur: f64, a_next: f64) -> f64 {
    if a_cur.to_bits() == (-a_next).to_bits() {
        1.0
    } else if a_cur.to_bits() == a_next.to_bits() {
        -1.0
    } else {
        -a_cur / a_next
    }
}

fn build_eq_link_graph(ctx: &CutContext<'_>) -> Vec<Vec<EqEdge>> {
    let lp = ctx.lp;
    let m = ctx.orig_num_rows;
    let mut col_occ = vec![EqOcc::None; lp.num_cols];

    for r in 0..m {
        let start = lp.row_starts[r];
        let end = lp.row_starts[r + 1];
        if !(2..=MAX_EQ_ROW_LEN).contains(&(end - start)) || !is_eq_row(lp, r) {
            continue;
        }
        for pos in start..end {
            let c = lp.row_cols[pos];
            let v = lp.row_vals[pos];
            if ctx.is_int[c] || v.abs() <= 1e-12 {
                continue;
            }
            col_occ[c] = match col_occ[c] {
                EqOcc::None => EqOcc::One(r, v),
                EqOcc::One(r1, v1) if r1 != r => EqOcc::Two((r1, v1), (r, v)),
                EqOcc::One(r1, v1) => EqOcc::One(r1, v1),
                EqOcc::Two(_, _) | EqOcc::Many => EqOcc::Many,
            };
        }
    }

    let mut adj: Vec<Vec<EqEdge>> = vec![Vec::new(); m];
    for (c, occ) in col_occ.into_iter().enumerate() {
        let EqOcc::Two((r1, v1), (r2, v2)) = occ else {
            continue;
        };
        if v1 * v2 >= 0.0 {
            continue;
        }
        let ratio = (v1 / v2).abs();
        if !(MIN_MULT_ABS..=MAX_MULT_ABS).contains(&ratio) {
            continue;
        }
        let is_non_vub = ctx.vubs[c].is_none();
        let lp_flow = if lp.col_lb[c].is_finite() {
            (ctx.primal[c] - lp.col_lb[c]).max(0.0)
        } else {
            ctx.primal[c].abs()
        };
        adj[r1].push(EqEdge {
            neighbor: r2,
            link_col: c,
            coeff_neighbor: v2,
            is_non_vub,
            lp_flow,
        });
        adj[r2].push(EqEdge {
            neighbor: r1,
            link_col: c,
            coeff_neighbor: v1,
            is_non_vub,
            lp_flow,
        });
    }

    for edges in &mut adj {
        edges.sort_by(|a, b| {
            b.is_non_vub
                .cmp(&a.is_non_vub)
                .then_with(|| b.lp_flow.total_cmp(&a.lp_flow))
                .then_with(|| a.neighbor.cmp(&b.neighbor))
                .then_with(|| a.link_col.cmp(&b.link_col))
        });
        let mut deduped: Vec<EqEdge> = Vec::with_capacity(edges.len().min(MAX_NEIGHBORS_PER_ROW));
        for e in edges.iter().copied() {
            if !deduped.iter().any(|d| d.neighbor == e.neighbor) {
                deduped.push(e);
                if deduped.len() >= MAX_NEIGHBORS_PER_ROW {
                    break;
                }
            }
        }
        *edges = deduped;
    }
    crate::work::add((m + lp.num_cols).max(1) as u64);
    adj
}

fn pick_next_chain_edge(
    adj: &[Vec<EqEdge>],
    rows_in_agg: &[usize],
    agg_acc: &DenseAcc,
) -> Option<(usize, f64)> {
    // Prefer continuing from the most recently added row (natural multi-period chaining),
    // falling back to earlier rows in the aggregate for small trees/stars.
    for &r in rows_in_agg.iter().rev() {
        for &edge in &adj[r] {
            if rows_in_agg.contains(&edge.neighbor) {
                continue;
            }
            if !agg_acc.idx.contains(&edge.link_col) {
                continue;
            }
            let a_cur = agg_acc.vals[edge.link_col];
            if a_cur.abs() <= 1e-12 || a_cur * edge.coeff_neighbor >= 0.0 {
                continue;
            }
            let mult = exact_cancel_mult(a_cur, edge.coeff_neighbor);
            if mult.is_finite() && (MIN_MULT_ABS..=MAX_MULT_ABS).contains(&mult.abs()) {
                return Some((edge.neighbor, mult));
            }
        }
    }
    None
}

fn sorted_eq_agg_seeds(ctx: &CutContext<'_>, adj: &[Vec<EqEdge>]) -> Vec<usize> {
    let lp = ctx.lp;
    let mut seed_rows: Vec<usize> = (0..ctx.orig_num_rows)
        .filter(|&r| !adj[r].is_empty())
        .collect();
    seed_rows.sort_by(|&a, &b| {
        let ra = lp.row_rhs[a].abs();
        let rb = lp.row_rhs[b].abs();
        (rb > 1e-6)
            .cmp(&(ra > 1e-6))
            .then_with(|| rb.total_cmp(&ra))
            .then_with(|| a.cmp(&b))
    });
    seed_rows
}

fn separate_aggregated_eq_flow_covers(
    ctx: &CutContext<'_>,
    cut_acc: &mut DenseAcc,
    out: &mut Vec<Cut>,
) {
    let lp = ctx.lp;
    let adj = build_eq_link_graph(ctx);
    let mut agg_acc = DenseAcc::new(lp.num_cols);
    let mut seen_sets: BTreeSet<Vec<usize>> = BTreeSet::new();
    let mut candidates_tried = 0usize;
    let mut seed_cuts: Vec<Cut> = Vec::new();
    let mut agg_cuts: Vec<Cut> = Vec::new();

    for r0 in sorted_eq_agg_seeds(ctx, &adj) {
        if candidates_tried >= MAX_AGG_CANDIDATES {
            break;
        }
        seed_cuts.clear();

        for &first_edge in adj[r0].iter().take(2) {
            if candidates_tried >= MAX_AGG_CANDIDATES {
                break;
            }
            agg_acc.clear();
            for pos in lp.row_starts[r0]..lp.row_starts[r0 + 1] {
                agg_acc.add(lp.row_cols[pos], lp.row_vals[pos]);
            }
            let mut agg_lhs = lp.row_lhs[r0];
            let mut agg_rhs = lp.row_rhs[r0];
            let mut rows_in_agg = Vec::with_capacity(MAX_AGG_ROWS);
            rows_in_agg.push(r0);

            let a0 = agg_acc.vals[first_edge.link_col];
            if a0.abs() <= 1e-12 || a0 * first_edge.coeff_neighbor >= 0.0 {
                continue;
            }
            let mut next_step = Some((
                first_edge.neighbor,
                exact_cancel_mult(a0, first_edge.coeff_neighbor),
            ));

            while let Some((r_next, mult)) = next_step {
                if !mult.is_finite() || !(MIN_MULT_ABS..=MAX_MULT_ABS).contains(&mult.abs()) {
                    break;
                }
                if mult > 0.0 {
                    agg_lhs += mult * lp.row_lhs[r_next];
                    agg_rhs += mult * lp.row_rhs[r_next];
                } else {
                    agg_lhs += mult * lp.row_rhs[r_next];
                    agg_rhs += mult * lp.row_lhs[r_next];
                }
                for pos in lp.row_starts[r_next]..lp.row_starts[r_next + 1] {
                    agg_acc.add(lp.row_cols[pos], mult * lp.row_vals[pos]);
                }
                agg_acc.retain_nonzero(0.0);
                rows_in_agg.push(r_next);

                if agg_acc.idx.len() > MAX_AGG_ROW_NNZ
                    || !agg_lhs.is_finite()
                    || !agg_rhs.is_finite()
                {
                    break;
                }

                let mut canonical = rows_in_agg.clone();
                canonical.sort_unstable();
                if seen_sets.insert(canonical) {
                    candidates_tried += 1;
                    separate_row_both_dirs(
                        ctx,
                        &agg_acc.idx.iter().map(|&c| (c, agg_acc.vals[c])),
                        agg_lhs,
                        agg_rhs,
                        cut_acc,
                        &mut seed_cuts,
                    );
                }

                if rows_in_agg.len() >= MAX_AGG_ROWS || candidates_tried >= MAX_AGG_CANDIDATES {
                    break;
                }
                next_step = pick_next_chain_edge(&adj, &rows_in_agg, &agg_acc);
            }
        }

        if let Some(best) = seed_cuts
            .drain(..)
            .filter(|c| c.efficacy > 0.10)
            .max_by(|a, b| {
                a.efficacy
                    .total_cmp(&b.efficacy)
                    .then_with(|| b.cols.len().cmp(&a.cols.len()))
                    .then_with(|| b.rhs.total_cmp(&a.rhs))
            })
        {
            agg_cuts.push(best);
        }
    }

    agg_cuts.sort_by(|a, b| {
        b.efficacy
            .total_cmp(&a.efficacy)
            .then_with(|| a.cols.len().cmp(&b.cols.len()))
            .then_with(|| a.rhs.total_cmp(&b.rhs))
    });
    agg_cuts.truncate(MAX_AGG_CUTS_PER_ROUND);
    out.extend(agg_cuts);
}

fn separate_row_dir<I>(
    ctx: &CutContext<'_>,
    terms: I,
    row_sign: f64,
    raw_rhs: f64,
    cut_acc: &mut DenseAcc,
    out: &mut Vec<Cut>,
) where
    I: Iterator<Item = (usize, f64)>,
{
    let Some(flow) = extract_flow_row_from_terms(ctx, terms, row_sign, raw_rhs) else {
        return;
    };
    if flow.d > 1e-6 {
        let Some(cover) = build_minimal_flow_cover(&flow) else {
            return;
        };
        if let Some(cut) = emit_lifted_flow_cover(ctx, &flow, &cover, cut_acc) {
            out.push(cut);
        }
    } else if flow.d < -1e-6 && !flow.n_minus.is_empty() {
        emit_reverse_flow_cuts(ctx, &flow, cut_acc, out);
    }
}

fn separate_row_both_dirs<I>(
    ctx: &CutContext<'_>,
    terms: &I,
    row_lhs: f64,
    row_rhs: f64,
    cut_acc: &mut DenseAcc,
    out: &mut Vec<Cut>,
) where
    I: Iterator<Item = (usize, f64)> + Clone,
{
    if row_rhs.is_finite() {
        separate_row_dir(ctx, terms.clone(), 1.0, row_rhs, cut_acc, out);
    }
    if row_lhs.is_finite() {
        separate_row_dir(ctx, terms.clone(), -1.0, -row_lhs, cut_acc, out);
    }
}

fn extract_flow_row_from_terms<I>(
    ctx: &CutContext<'_>,
    terms: I,
    row_sign: f64,
    raw_rhs: f64,
) -> Option<FlowRow>
where
    I: Iterator<Item = (usize, f64)>,
{
    let lp = ctx.lp;
    let mut d = raw_rhs;
    let mut n_plus = Vec::new();
    let mut n_minus = Vec::new();
    let mut other_neg = Vec::new();

    for (c, raw_a) in terms {
        let a = row_sign * raw_a;
        if a == 0.0 {
            continue;
        }
        if a.abs() <= 1e-12 {
            if a > 0.0 {
                if lp.col_lb[c].is_finite() {
                    d -= a * lp.col_lb[c];
                    continue;
                }
                return None;
            }
            if lp.col_ub[c].is_finite() {
                d -= a * lp.col_ub[c];
                continue;
            }
            return None;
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

    if !d.is_finite() {
        return None;
    }
    if d > 1e-6 {
        if n_plus.is_empty() || (n_plus.len() == 1 && n_minus.is_empty() && other_neg.is_empty()) {
            return None;
        }
        let sum_plus_cap: f64 = n_plus.iter().map(|a| a.cap).sum();
        if sum_plus_cap <= d + 1e-6 * (1.0 + d.abs()) {
            return None;
        }
        return Some(FlowRow {
            d,
            n_plus,
            n_minus,
            other_neg,
        });
    }
    if d < -1e-6 && !n_minus.is_empty() {
        return Some(FlowRow {
            d,
            n_plus,
            n_minus,
            other_neg,
        });
    }
    None
}

pub(super) struct FlowCover {
    pub(super) minimal_c: Vec<usize>,
    pub(super) in_c_plus: Vec<bool>,
    pub(super) lambda: f64,
    pub(super) w_bar: f64,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuts::VubInfo;
    use crate::index::ColIdx;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    #[test]
    fn long_flow_row_separates_valid_flow_cover_cut() {
        let num_arcs = 260usize;
        let num_cols = num_arcs * 2;
        let mut vars = Vec::with_capacity(num_cols);
        for k in 0..num_arcs {
            vars.push(Variable {
                name: format!("y{k}"),
                obj: -1.0,
                lb: 0.0,
                ub: 10.0,
                var_type: VarType::Continuous,
            });
            vars.push(Variable {
                name: format!("z{k}"),
                obj: 0.0,
                lb: 0.0,
                ub: 1.0,
                var_type: VarType::Binary,
            });
        }
        let rows = vec![ConstraintRow {
            name: "flow_cap".into(),
            cols: (0..num_arcs).map(|k| ColIdx((2 * k) as u32)).collect(),
            vals: vec![1.0; num_arcs],
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 6.0,
        }];
        let prob = MipProblem::new(
            "long_flow".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&prob, None, None);

        let mut primal = vec![0.0; num_cols];
        primal[0] = 4.0;
        primal[1] = 1.0;
        primal[2] = 2.0;
        primal[3] = 0.5;
        let mut is_int = vec![false; num_cols];
        let mut vubs = vec![None; num_cols];
        for k in 0..num_arcs {
            is_int[2 * k + 1] = true;
            vubs[2 * k] = Some(VubInfo {
                bin_col: 2 * k + 1,
                coeff: 4.0,
                const_ub: 0.0,
            });
        }
        let row_is_int_slack = vec![false];
        let ctx = CutContext {
            lp: &lp,
            primal: &primal,
            is_int: &is_int,
            is_bin: &is_int,
            row_is_int_slack: &row_is_int_slack,
            vubs: &vubs,
            vlbs: &[],
            orig_num_rows: 1,
            max_cut_nnz: num_cols,
        };

        let mut cuts = Vec::new();
        separate_flow_cover_cuts(&ctx, &mut cuts);
        assert!(
            !cuts.is_empty(),
            "expected flow-cover cut from 260-column flow row"
        );

        let mut feas1 = vec![0.0; num_cols];
        feas1[0] = 4.0;
        feas1[1] = 1.0;
        feas1[2] = 2.0;
        feas1[3] = 1.0;
        let mut feas2 = vec![0.0; num_cols];
        feas2[0] = 4.0;
        feas2[1] = 1.0;
        feas2[4] = 2.0;
        feas2[5] = 1.0;
        let feas3 = vec![0.0; num_cols];

        for cut in &cuts {
            assert!(
                eval_cut(cut, &primal) > cut.rhs + 1e-4,
                "flow-cover cut not violated at LP primal"
            );
            for (idx, pt) in [&feas1, &feas2, &feas3].iter().enumerate() {
                assert!(
                    eval_cut(cut, pt) <= cut.rhs + 1e-7,
                    "flow-cover cut cuts off feasible point {idx}: lhs={} rhs={}",
                    eval_cut(cut, pt),
                    cut.rhs
                );
            }
        }
    }

    fn eval_cut(cut: &Cut, pt: &[f64]) -> f64 {
        cut.cols
            .iter()
            .zip(cut.vals.iter())
            .map(|(&c, &v)| v * pt[c])
            .sum()
    }

    fn build_ls_chain_mip(demands: &[f64], cap: f64) -> MipProblem {
        let mut vars = Vec::new();
        let mut rows = Vec::new();
        for (t, &d) in demands.iter().enumerate() {
            vars.push(Variable {
                name: format!("y{t}"),
                obj: 1.0,
                lb: 0.0,
                ub: cap,
                var_type: VarType::Continuous,
            });
            vars.push(Variable {
                name: format!("z{t}"),
                obj: 100.0,
                lb: 0.0,
                ub: 1.0,
                var_type: VarType::Binary,
            });
            vars.push(Variable {
                name: format!("s{t}"),
                obj: 0.5,
                lb: 0.0,
                ub: 100.0,
                var_type: VarType::Continuous,
            });
            let mut cols = vec![ColIdx((3 * t) as u32), ColIdx((3 * t + 2) as u32)];
            let mut vals = vec![1.0, -1.0];
            if t > 0 {
                cols.push(ColIdx((3 * (t - 1) + 2) as u32));
                vals.push(1.0);
            }
            rows.push(ConstraintRow {
                name: format!("bal{t}"),
                cols,
                vals,
                sense: RowSense::Eq,
                lhs: d,
                rhs: d,
            });
        }
        MipProblem::new(
            "ls_chain".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn forward_chain_ls_cuts_separate_and_preserve_all_integer_vertices() {
        let demands = [3.0, 4.0, 2.0, 5.0];
        let cap = 20.0;
        let prob = build_ls_chain_mip(&demands, cap);
        let lp = LpProblem::from_mip(&prob, None, None);
        let num_cols = lp.num_cols;
        let mut primal = vec![0.0; num_cols];
        let mut is_int = vec![false; num_cols];
        let mut vubs = vec![None; num_cols];
        for (t, &d) in demands.iter().enumerate() {
            primal[3 * t] = d;
            primal[3 * t + 1] = d / cap;
            is_int[3 * t + 1] = true;
            vubs[3 * t] = Some(VubInfo {
                bin_col: 3 * t + 1,
                coeff: cap,
                const_ub: 0.0,
            });
        }
        let row_is_int_slack = vec![false; lp.num_rows];
        let ctx = CutContext {
            lp: &lp,
            primal: &primal,
            is_int: &is_int,
            is_bin: &is_int,
            row_is_int_slack: &row_is_int_slack,
            vubs: &vubs,
            vlbs: &[],
            orig_num_rows: lp.num_rows,
            max_cut_nnz: num_cols,
        };

        let mut cuts = Vec::new();
        let mut acc = DenseAcc::new(num_cols);
        separate_forward_chain_ls_cuts(&ctx, &mut acc, &mut cuts);
        assert!(
            !cuts.is_empty(),
            "expected violated (l, S) forward-chain cuts"
        );

        for mask in 1u32..16 {
            if (mask & 1) == 0 {
                continue;
            }
            let z: [f64; 4] = std::array::from_fn(|t| f64::from((mask >> t) & 1));
            let mut y = [0.0; 4];
            let mut last_open = 0usize;
            for t in 0..4 {
                if z[t] > 0.5 {
                    last_open = t;
                }
                y[last_open] += demands[t];
            }
            let mut pt = vec![0.0; num_cols];
            let mut inv = 0.0;
            let mut feas = true;
            for t in 0..4 {
                inv = inv + y[t] - demands[t];
                if y[t] > cap * z[t] + 1e-9 || inv < -1e-9 {
                    feas = false;
                    break;
                }
                pt[3 * t] = y[t];
                pt[3 * t + 1] = z[t];
                pt[3 * t + 2] = inv;
            }
            if !feas {
                continue;
            }
            for cut in &cuts {
                assert!(eval_cut(cut, &primal) > cut.rhs + 1e-4);
                assert!(
                    eval_cut(cut, &pt) <= cut.rhs + 1e-7,
                    "(l, S) cut cuts off feasible schedule mask={mask:04b}: lhs={} rhs={}",
                    eval_cut(cut, &pt),
                    cut.rhs
                );
            }
        }
    }

    #[test]
    fn reverse_flow_cover_cuts_separate_and_preserve_all_integer_vertices() {
        let cap = 3.0;
        let demand = 5.5;
        let vars: Vec<Variable> = (0..3)
            .flat_map(|j| {
                [
                    Variable {
                        name: format!("y{j}"),
                        obj: 0.0,
                        lb: 0.0,
                        ub: cap,
                        var_type: VarType::Continuous,
                    },
                    Variable {
                        name: format!("z{j}"),
                        obj: 1.0,
                        lb: 0.0,
                        ub: 1.0,
                        var_type: VarType::Binary,
                    },
                ]
            })
            .collect();
        let rows = vec![ConstraintRow {
            name: "demand_ge".into(),
            cols: vec![ColIdx(0), ColIdx(2), ColIdx(4)],
            vals: vec![1.0, 1.0, 1.0],
            sense: RowSense::Ge,
            lhs: demand,
            rhs: f64::INFINITY,
        }];
        let prob = MipProblem::new(
            "rev_flow".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let primal = [3.0, 1.0, 2.5, 2.5 / 3.0, 0.0, 0.0];
        let is_int = [false, true, false, true, false, true];
        let vubs: Vec<Option<VubInfo>> = (0..6)
            .map(|c| {
                (c % 2 == 0).then_some(VubInfo {
                    bin_col: c + 1,
                    coeff: cap,
                    const_ub: 0.0,
                })
            })
            .collect();
        let row_is_int_slack = [false];
        let ctx = CutContext {
            lp: &lp,
            primal: &primal,
            is_int: &is_int,
            is_bin: &is_int,
            row_is_int_slack: &row_is_int_slack,
            vubs: &vubs,
            vlbs: &[],
            orig_num_rows: 1,
            max_cut_nnz: 6,
        };

        let mut cuts = Vec::new();
        separate_flow_cover_cuts(&ctx, &mut cuts);
        assert!(!cuts.is_empty(), "expected violated reverse flow-cover cut");

        for mask in 0u32..8 {
            if f64::from(mask.count_ones()) * cap < demand - 1e-9 {
                continue;
            }
            let z: [f64; 3] = std::array::from_fn(|j| f64::from((mask >> j) & 1));
            let mut rem = demand;
            let mut y_min = [0.0; 3];
            for j in 0..3 {
                if z[j] > 0.5 {
                    let take = rem.min(cap);
                    y_min[j] = take;
                    rem -= take;
                }
            }
            let pts = [
                [y_min[0], z[0], y_min[1], z[1], y_min[2], z[2]],
                [cap * z[0], z[0], cap * z[1], z[1], cap * z[2], z[2]],
            ];
            for cut in &cuts {
                assert!(eval_cut(cut, &primal) > cut.rhs + 1e-4);
                for pt in &pts {
                    assert!(
                        eval_cut(cut, pt) <= cut.rhs + 1e-7,
                        "reverse flow cut violated at {pt:?}: lhs={} rhs={}",
                        eval_cut(cut, pt),
                        cut.rhs
                    );
                }
            }
        }
    }
}
