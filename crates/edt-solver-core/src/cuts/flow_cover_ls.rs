use std::collections::BTreeSet;

use crate::cuts::Cut;
use crate::cuts::flow_cover::{FlowArc, FlowCover, FlowRow, MAX_MULT_ABS, MIN_MULT_ABS, is_eq_row};
use crate::cuts::pool::{CutContext, DenseAcc};

struct ChainRow {
    demand: f64,
    prod_arcs: Vec<FlowArc>,
    pos_non_vub: Vec<(usize, f64, f64)>,
    out_link: Option<(usize, f64)>,
}

#[derive(Clone, Copy)]
struct ChainLink {
    row: usize,
    in_link_col: Option<usize>,
    scale: f64,
}

#[derive(Clone, Copy)]
struct ForwardLink {
    next_row: usize,
    link_col: usize,
    out_coeff: f64,
    in_coeff: f64,
}

fn orient_forward_chain_row(ctx: &CutContext<'_>, r: usize) -> Option<ChainRow> {
    let lp = ctx.lp;
    let start = lp.row_starts[r];
    let end = lp.row_starts[r + 1];
    if !(2..=32).contains(&(end - start)) || !is_eq_row(lp, r) {
        return None;
    }
    let mut vub_sign: Option<f64> = None;
    for pos in start..end {
        let c = lp.row_cols[pos];
        let v = lp.row_vals[pos];
        if v.abs() <= 1e-12 {
            continue;
        }
        if !ctx.is_int[c]
            && let Some(vub) = ctx.vubs[c]
            && vub.coeff > 1e-9
        {
            let s = if v > 0.0 { 1.0 } else { -1.0 };
            if let Some(prev) = vub_sign {
                if (prev - s).abs() > 0.5 {
                    return None;
                }
            } else {
                vub_sign = Some(s);
            }
        }
    }
    let sign = vub_sign?;
    let mut demand = sign * lp.row_rhs[r];
    let mut prod_arcs = Vec::new();
    let mut pos_non_vub = Vec::new();
    let mut out_link: Option<(usize, f64)> = None;

    for pos in start..end {
        let c = lp.row_cols[pos];
        let a = sign * lp.row_vals[pos];
        if a.abs() <= 1e-12 {
            continue;
        }
        let lb_c = lp.col_lb[c];
        if !lb_c.is_finite() {
            return None;
        }
        demand -= a * lb_c;
        if !ctx.is_int[c]
            && let Some(vub) = ctx.vubs[c]
            && vub.coeff > 1e-9
            && (vub.const_ub - lb_c).abs() <= 1e-8
            && lp.col_lb[vub.bin_col] >= -1e-9
            && lp.col_ub[vub.bin_col] <= 1.0 + 1e-9
        {
            if a < 0.0 {
                return None;
            }
            let cap = a * vub.coeff;
            if !cap.is_finite() || cap <= 1e-9 {
                return None;
            }
            prod_arcs.push(FlowArc {
                cont_col: c,
                bin_col: vub.bin_col,
                scale: a,
                cap,
                y_lp: (a * (ctx.primal[c] - lb_c)).max(0.0),
                z_lp: ctx.primal[vub.bin_col].clamp(0.0, 1.0),
                lb_cont: lb_c,
            });
            continue;
        }
        if a < 0.0 {
            if out_link.is_some() || ctx.is_int[c] {
                return None;
            }
            out_link = Some((c, -a));
        } else {
            pos_non_vub.push((c, a, lb_c));
        }
    }
    if prod_arcs.is_empty() || !demand.is_finite() || demand < -1e-12 {
        return None;
    }
    Some(ChainRow {
        demand: demand.max(0.0),
        prod_arcs,
        pos_non_vub,
        out_link,
    })
}

fn verify_chain_disjointness(oriented: &[Option<ChainRow>], chain: &[ChainLink]) -> bool {
    let mut internal_links: BTreeSet<usize> = BTreeSet::new();
    for link in chain.iter().skip(1) {
        if let Some(c) = link.in_link_col {
            internal_links.insert(c);
        }
    }
    let mut prod_seen: BTreeSet<usize> = BTreeSet::new();
    for link in chain {
        let Some(ref cr) = oriented[link.row] else {
            return false;
        };
        for arc in &cr.prod_arcs {
            if !prod_seen.insert(arc.cont_col) || internal_links.contains(&arc.cont_col) {
                return false;
            }
        }
        for &(col, _, _) in &cr.pos_non_vub {
            if link.in_link_col != Some(col) && internal_links.contains(&col) {
                return false;
            }
        }
    }
    true
}

fn separate_ls_cuts_on_chain(
    ctx: &CutContext<'_>,
    oriented: &[Option<ChainRow>],
    chain: &[ChainLink],
    cut_acc: &mut DenseAcc,
    ls_cuts: &mut Vec<Cut>,
) -> u64 {
    let len = chain.len();
    let mut prefix_d = vec![0.0_f64; len + 1];
    for (i, link) in chain.iter().enumerate() {
        let d = oriented[link.row]
            .as_ref()
            .map_or(0.0, |cr| link.scale * cr.demand);
        prefix_d[i + 1] = prefix_d[i] + d;
    }

    let mut work = len as u64;
    let mut chain_best: Vec<Cut> = Vec::new();
    for a in 0..len {
        for b in (a + 1)..len {
            let d_ab = prefix_d[b + 1] - prefix_d[a];
            if d_ab <= 1e-6 || !d_ab.is_finite() {
                continue;
            }
            cut_acc.clear();
            let mut rhs_x = -d_ab;
            let mut lhs_eval = 0.0_f64;
            let mut any_bin = false;

            for (t, link) in chain.iter().enumerate().take(b + 1).skip(a) {
                let Some(ref cr) = oriented[link.row] else {
                    continue;
                };
                work =
                    work.saturating_add((cr.prod_arcs.len() + cr.pos_non_vub.len()).max(1) as u64);
                let d_tb = prefix_d[b + 1] - prefix_d[t];
                for &arc in &cr.prod_arcs {
                    let cap_s = link.scale * arc.cap;
                    let y_s = link.scale * arc.y_lp;
                    let scale_s = link.scale * arc.scale;
                    let coeff_bin = cap_s.min(d_tb);
                    if coeff_bin > 1e-9 && coeff_bin * arc.z_lp < y_s - 1e-6 {
                        cut_acc.add(arc.bin_col, -coeff_bin);
                        lhs_eval += coeff_bin * arc.z_lp;
                        any_bin = true;
                    } else {
                        cut_acc.add(arc.cont_col, -scale_s);
                        rhs_x -= scale_s * arc.lb_cont;
                        lhs_eval += y_s;
                    }
                }
                for &(col, pos_a, lb_c) in &cr.pos_non_vub {
                    if t > a && link.in_link_col == Some(col) {
                        continue;
                    }
                    let a_s = link.scale * pos_a;
                    cut_acc.add(col, -a_s);
                    rhs_x -= a_s * lb_c;
                    lhs_eval += a_s * (ctx.primal[col] - lb_c).max(0.0);
                }
            }

            if any_bin
                && lhs_eval < d_ab - 1e-5
                && let Some(cut) = ctx
                    .finalize_cut(cut_acc, rhs_x)
                    .filter(|c| c.efficacy > 0.05)
            {
                chain_best.push(cut);
            }
        }
    }
    chain_best.sort_by(|a, b| {
        b.efficacy
            .total_cmp(&a.efficacy)
            .then_with(|| a.cols.len().cmp(&b.cols.len()))
    });
    ls_cuts.extend(chain_best.into_iter().take(12));
    work
}

fn build_forward_chain_links(
    ctx: &CutContext<'_>,
    oriented: &[Option<ChainRow>],
) -> (Vec<Option<ForwardLink>>, Vec<bool>) {
    let lp = ctx.lp;
    let m = ctx.orig_num_rows;
    let mut in_row_of_col: Vec<Option<(usize, f64)>> = vec![None; lp.num_cols];
    let mut multi_in = vec![false; lp.num_cols];
    for (r, cr_opt) in oriented.iter().enumerate() {
        let Some(cr) = cr_opt else {
            continue;
        };
        for &(c, a, _) in &cr.pos_non_vub {
            if !ctx.is_int[c] {
                if in_row_of_col[c].is_some() {
                    multi_in[c] = true;
                } else {
                    in_row_of_col[c] = Some((r, a));
                }
            }
        }
    }

    let mut next_row: Vec<Option<ForwardLink>> = vec![None; m];
    let mut has_pred = vec![false; m];
    for (r, cr_opt) in oriented.iter().enumerate() {
        let Some(cr) = cr_opt else {
            continue;
        };
        let Some((link_col, out_coeff)) = cr.out_link else {
            continue;
        };
        if multi_in[link_col] {
            continue;
        }
        let Some((rn, in_coeff)) = in_row_of_col[link_col] else {
            continue;
        };
        if rn == r || has_pred[rn] {
            continue;
        }
        let mult = out_coeff / in_coeff;
        if mult.is_finite() && (MIN_MULT_ABS..=MAX_MULT_ABS).contains(&mult) {
            next_row[r] = Some(ForwardLink {
                next_row: rn,
                link_col,
                out_coeff,
                in_coeff,
            });
            has_pred[rn] = true;
        }
    }
    (next_row, has_pred)
}

pub(super) fn separate_forward_chain_ls_cuts(
    ctx: &CutContext<'_>,
    cut_acc: &mut DenseAcc,
    out: &mut Vec<Cut>,
) {
    const MAX_CHAIN_LEN: usize = 32;
    const MAX_LS_CUTS: usize = 80;

    let lp = ctx.lp;
    let m = ctx.orig_num_rows;
    let oriented: Vec<Option<ChainRow>> =
        (0..m).map(|r| orient_forward_chain_row(ctx, r)).collect();
    let (next_row, has_pred) = build_forward_chain_links(ctx, &oriented);

    let mut visited = vec![false; m];
    let mut ls_cuts: Vec<Cut> = Vec::new();
    let mut work = (m + lp.num_cols) as u64;

    for start_r in 0..m {
        if oriented[start_r].is_none() || has_pred[start_r] || visited[start_r] {
            continue;
        }
        let mut chain: Vec<ChainLink> = Vec::new();
        let mut cur = start_r;
        let mut cur_scale = 1.0_f64;
        let mut in_link_col: Option<usize> = None;
        while !visited[cur] && chain.len() < MAX_CHAIN_LEN {
            visited[cur] = true;
            chain.push(ChainLink {
                row: cur,
                in_link_col,
                scale: cur_scale,
            });
            let Some(link) = next_row[cur] else {
                break;
            };
            let target = cur_scale * link.out_coeff;
            let mut next_scale = if link.out_coeff.to_bits() == link.in_coeff.to_bits() {
                cur_scale
            } else {
                target / link.in_coeff
            };
            if !next_scale.is_finite() || !(1e-4..=1e4).contains(&next_scale) {
                break;
            }
            for _ in 0..2 {
                if next_scale * link.in_coeff <= target {
                    break;
                }
                next_scale = next_scale.next_down();
            }
            if next_scale * link.in_coeff > target
                || (target - next_scale * link.in_coeff) > 1e-12 * target.max(1.0)
            {
                break;
            }
            cur = link.next_row;
            cur_scale = next_scale;
            in_link_col = Some(link.link_col);
        }
        if chain.len() < 2 || !verify_chain_disjointness(&oriented, &chain) {
            continue;
        }
        let chain_work = separate_ls_cuts_on_chain(ctx, &oriented, &chain, cut_acc, &mut ls_cuts);
        work = work.saturating_add(chain_work);
    }

    crate::work::add(work.max(1));
    ls_cuts.sort_by(|a, b| {
        b.efficacy
            .total_cmp(&a.efficacy)
            .then_with(|| a.cols.len().cmp(&b.cols.len()))
            .then_with(|| a.rhs.total_cmp(&b.rhs))
    });
    ls_cuts.truncate(MAX_LS_CUTS);
    out.extend(ls_cuts);
}

fn emit_reverse_subset_cap_cut(
    ctx: &CutContext<'_>,
    flow: &FlowRow,
    demand: f64,
    cut_acc: &mut DenseAcc,
    out: &mut Vec<Cut>,
) {
    cut_acc.clear();
    let mut rhs_x = -demand;
    let mut any_bin = false;
    let mut lhs_eval = 0.0_f64;
    for &arc in &flow.n_minus {
        let cap_d = arc.cap.min(demand);
        if cap_d * arc.z_lp < arc.y_lp - 1e-6 {
            cut_acc.add(arc.bin_col, -cap_d);
            lhs_eval += cap_d * arc.z_lp;
            any_bin = true;
        } else {
            cut_acc.add(arc.cont_col, -arc.scale);
            rhs_x -= arc.scale * arc.lb_cont;
            lhs_eval += arc.y_lp;
        }
    }
    if any_bin {
        for &(col, neg_a, lb_c) in &flow.other_neg {
            cut_acc.add(col, neg_a);
            rhs_x += neg_a * lb_c;
            lhs_eval += (-neg_a) * (ctx.primal[col] - lb_c).max(0.0);
        }
        if lhs_eval < demand - 1e-5
            && let Some(cut) = ctx
                .finalize_cut(cut_acc, rhs_x)
                .filter(|c| c.efficacy > 0.10)
        {
            out.push(cut);
        }
    }
}

pub(super) fn emit_reverse_flow_cuts(
    ctx: &CutContext<'_>,
    flow: &FlowRow,
    cut_acc: &mut DenseAcc,
    out: &mut Vec<Cut>,
) {
    let demand = -flow.d;
    let eps = 1e-6 * (1.0 + demand.abs());
    emit_reverse_subset_cap_cut(ctx, flow, demand, cut_acc, out);

    let sum_minus_cap: f64 = flow.n_minus.iter().map(|a| a.cap).sum();
    if flow.n_minus.len() < 2 || sum_minus_cap <= demand + eps {
        return;
    }
    let mut order: Vec<usize> = (0..flow.n_minus.len()).collect();
    order.sort_by(|&i, &j| {
        flow.n_minus[j]
            .z_lp
            .total_cmp(&flow.n_minus[i].z_lp)
            .then_with(|| flow.n_minus[i].cap.total_cmp(&flow.n_minus[j].cap))
    });
    let mut in_c = vec![false; flow.n_minus.len()];
    let mut cover = Vec::new();
    let mut cap_sum = 0.0_f64;
    for &idx in &order {
        cover.push(idx);
        in_c[idx] = true;
        cap_sum += flow.n_minus[idx].cap;
        if cap_sum > demand + eps {
            break;
        }
    }
    if cap_sum <= demand + eps {
        return;
    }
    cover.sort_by(|&i, &j| {
        flow.n_minus[i]
            .z_lp
            .total_cmp(&flow.n_minus[j].z_lp)
            .then_with(|| flow.n_minus[i].cap.total_cmp(&flow.n_minus[j].cap))
    });
    let mut minimal_c = Vec::with_capacity(cover.len());
    for idx in cover {
        if cap_sum - flow.n_minus[idx].cap > demand + eps {
            cap_sum -= flow.n_minus[idx].cap;
            in_c[idx] = false;
        } else {
            minimal_c.push(idx);
        }
    }
    let lambda = cap_sum - demand;
    if minimal_c.len() < 2
        || lambda <= eps
        || minimal_c
            .iter()
            .any(|&idx| flow.n_minus[idx].cap <= lambda + eps)
    {
        return;
    }

    cut_acc.clear();
    let mut rhs_c = 0.0_f64;
    for &idx in &minimal_c {
        let arc = flow.n_minus[idx];
        let coeff = arc.cap - lambda;
        cut_acc.add(arc.bin_col, -coeff);
        rhs_c -= coeff;
    }
    for (idx, &arc) in flow.n_minus.iter().enumerate() {
        if in_c[idx] {
            continue;
        }
        cut_acc.add(arc.cont_col, -arc.scale);
        rhs_c -= arc.scale * arc.lb_cont;
    }
    for &(col, neg_a, lb_c) in &flow.other_neg {
        cut_acc.add(col, neg_a);
        rhs_c += neg_a * lb_c;
    }
    if let Some(cut) = ctx
        .finalize_cut(cut_acc, rhs_c)
        .filter(|c| c.efficacy > 0.10)
    {
        out.push(cut);
    }
}

pub(super) fn emit_lifted_flow_cover(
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
