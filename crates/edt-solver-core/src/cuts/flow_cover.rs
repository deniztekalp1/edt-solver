use std::collections::BTreeSet;

use crate::cuts::Cut;
use crate::cuts::pool::{CutContext, DenseAcc};
use crate::cuts::sep_kernel::{
    ColPairOcc, add_scaled_row, collect_row_side_cands, exact_cancel_mult, is_eq_row,
    minimalize_cover, relax_term_to_bound, sort_cuts_best_first,
};

const MAX_FLOW_SINGLE_ENTRIES: usize = 250_000;
const MAX_EQ_ROW_LEN: usize = 120;
const MAX_AGG_ROWS: usize = 4;
const MAX_AGG_ROW_NNZ: usize = 80;
const MAX_AGG_CANDIDATES: usize = 400;
const MAX_AGG_CUTS_PER_ROUND: usize = 40;
const MAX_NEIGHBORS_PER_ROW: usize = 4;
const MIN_MULT_ABS: f64 = 1e-3;
const MAX_MULT_ABS: f64 = 1e3;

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

#[derive(Clone, Copy)]
struct EqEdge {
    neighbor: usize,
    link_col: usize,
    coeff_neighbor: f64,
    is_non_vub: bool,
    lp_flow: f64,
}

/// Separates Padberg-Van Roy-Wolsey Generalized Lifted Flow-Cover inequalities on
/// single fixed-charge flow rows and bounded (2..=4 row) linking-variable equality aggregations.
pub(super) fn separate_flow_cover_cuts(ctx: &CutContext<'_>, out: &mut Vec<Cut>) {
    let lp = ctx.lp;
    let mut cut_acc = DenseAcc::new(lp.num_cols);
    let cands = collect_row_side_cands(
        ctx,
        2,
        true,
        |_, start, end| {
            let (mut row_act, mut vub_count, mut has_frac) = (0.0_f64, 0usize, false);
            for pos in start..end {
                let (c, a) = (lp.row_cols[pos], lp.row_vals[pos]);
                row_act += a * ctx.primal[c];
                if a.abs() > 1e-12
                    && !ctx.is_int[c]
                    && let Some(vub) = ctx.vubs[c]
                {
                    vub_count += 1;
                    let z = ctx.primal[vub.bin_col].clamp(0.0, 1.0);
                    has_frac |= z > 1e-4 && z < 1.0 - 1e-4;
                }
            }
            (vub_count >= 2).then_some((row_act, has_frac))
        },
        |_| true,
    );
    let mut work = (ctx.orig_num_rows + lp.row_starts[ctx.orig_num_rows]) as u64;
    let mut entries_used = 0usize;

    for cand in cands {
        if entries_used >= MAX_FLOW_SINGLE_ENTRIES {
            break;
        }
        entries_used = entries_used.saturating_add(cand.len);
        work = work.saturating_add(cand.len as u64);
        let (start, end) = (lp.row_starts[cand.row], lp.row_starts[cand.row + 1]);
        separate_row_dir(
            ctx,
            lp.row_cols[start..end]
                .iter()
                .copied()
                .zip(lp.row_vals[start..end].iter().copied()),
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

fn build_eq_link_graph(ctx: &CutContext<'_>) -> Vec<Vec<EqEdge>> {
    let (lp, m) = (ctx.lp, ctx.orig_num_rows);
    let mut col_occ = vec![ColPairOcc::None; lp.num_cols];

    for r in 0..m {
        let (start, end) = (lp.row_starts[r], lp.row_starts[r + 1]);
        if !(2..=MAX_EQ_ROW_LEN).contains(&(end - start)) || !is_eq_row(lp, r) {
            continue;
        }
        for pos in start..end {
            let (c, v) = (lp.row_cols[pos], lp.row_vals[pos]);
            if !ctx.is_int[c] && v.abs() > 1e-12 {
                col_occ[c].record(r, v);
            }
        }
    }

    let mut adj: Vec<Vec<EqEdge>> = vec![Vec::new(); m];
    for (c, occ) in col_occ.into_iter().enumerate() {
        let ColPairOcc::Two((r1, v1), (r2, v2)) = occ else {
            continue;
        };
        if v1 * v2 >= 0.0 || !(MIN_MULT_ABS..=MAX_MULT_ABS).contains(&(v1 / v2).abs()) {
            continue;
        }
        let is_non_vub = ctx.vubs[c].is_none();
        let lp_flow = if lp.col_lb[c].is_finite() {
            (ctx.primal[c] - lp.col_lb[c]).max(0.0)
        } else {
            ctx.primal[c].abs()
        };
        for (src, dst, coeff_neighbor) in [(r1, r2, v2), (r2, r1, v1)] {
            adj[src].push(EqEdge {
                neighbor: dst,
                link_col: c,
                coeff_neighbor,
                is_non_vub,
                lp_flow,
            });
        }
    }

    for edges in &mut adj {
        edges.sort_by(|a, b| {
            b.is_non_vub
                .cmp(&a.is_non_vub)
                .then_with(|| b.lp_flow.total_cmp(&a.lp_flow))
                .then_with(|| a.neighbor.cmp(&b.neighbor))
                .then_with(|| a.link_col.cmp(&b.link_col))
        });
        edges.truncate(MAX_NEIGHBORS_PER_ROW);
    }
    crate::work::add((m + lp.num_cols).max(1) as u64);
    adj
}

#[inline]
fn edge_cancel_mult(agg_acc: &DenseAcc, edge: EqEdge) -> Option<f64> {
    if !agg_acc.idx.contains(&edge.link_col) {
        return None;
    }
    let a_cur = agg_acc.vals[edge.link_col];
    if a_cur.abs() <= 1e-12 || a_cur * edge.coeff_neighbor >= 0.0 {
        return None;
    }
    let mult = exact_cancel_mult(a_cur, edge.coeff_neighbor);
    (mult.is_finite() && (MIN_MULT_ABS..=MAX_MULT_ABS).contains(&mult.abs())).then_some(mult)
}

fn pick_next_chain_edge(
    adj: &[Vec<EqEdge>],
    rows_in_agg: &[usize],
    agg_acc: &DenseAcc,
) -> Option<(usize, f64)> {
    for &r in rows_in_agg.iter().rev() {
        for &edge in &adj[r] {
            if !rows_in_agg.contains(&edge.neighbor)
                && let Some(mult) = edge_cancel_mult(agg_acc, edge)
            {
                return Some((edge.neighbor, mult));
            }
        }
    }
    None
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
    let (mut seed_cuts, mut agg_cuts) = (Vec::new(), Vec::new());

    for r0 in 0..ctx.orig_num_rows {
        if candidates_tried >= MAX_AGG_CANDIDATES {
            break;
        }
        if adj[r0].is_empty() {
            continue;
        }
        seed_cuts.clear();

        for &first_edge in adj[r0].iter().take(2) {
            if candidates_tried >= MAX_AGG_CANDIDATES {
                break;
            }
            agg_acc.clear();
            add_scaled_row(lp, &mut agg_acc, r0, 1.0);
            let (mut agg_lhs, mut agg_rhs) = (lp.row_lhs[r0], lp.row_rhs[r0]);
            let mut rows_in_agg = Vec::with_capacity(MAX_AGG_ROWS);
            rows_in_agg.push(r0);
            let mut next_step =
                edge_cancel_mult(&agg_acc, first_edge).map(|m| (first_edge.neighbor, m));

            while let Some((r_next, mult)) = next_step {
                let (dl, dr) = if mult > 0.0 {
                    (lp.row_lhs[r_next], lp.row_rhs[r_next])
                } else {
                    (lp.row_rhs[r_next], lp.row_lhs[r_next])
                };
                agg_lhs += mult * dl;
                agg_rhs += mult * dr;
                add_scaled_row(lp, &mut agg_acc, r_next, mult);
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
                    let terms = agg_acc.idx.iter().map(|&c| (c, agg_acc.vals[c]));
                    for (sign, bound) in [(1.0, agg_rhs), (-1.0, -agg_lhs)] {
                        if bound.is_finite() {
                            separate_row_dir(
                                ctx,
                                terms.clone(),
                                sign,
                                bound,
                                cut_acc,
                                &mut seed_cuts,
                            );
                        }
                    }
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

    sort_cuts_best_first(&mut agg_cuts);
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
        if let Some(cut) = emit_lifted_flow_cover(ctx, &flow, cut_acc) {
            out.push(cut);
        }
    } else if flow.d < -1e-6 && !flow.n_minus.is_empty() && flow.n_plus.is_empty() {
        emit_reverse_flow_cuts(ctx, &flow, cut_acc, out);
    }
}

fn try_vub_flow_arc(
    ctx: &CutContext<'_>,
    c: usize,
    a: f64,
    lb_c: f64,
    require_pos_a: bool,
) -> Result<Option<FlowArc>, ()> {
    let lp = ctx.lp;
    if ctx.is_int[c] {
        return Ok(None);
    }
    let Some(vub) = ctx.vubs[c] else {
        return Ok(None);
    };
    if !lb_c.is_finite()
        || (vub.const_ub - lb_c).abs() > 1e-8
        || lp.col_lb[vub.bin_col] < -1e-9
        || lp.col_ub[vub.bin_col] > 1.0 + 1e-9
        || (require_pos_a && vub.coeff <= 1e-9)
    {
        return Ok(None);
    }
    if require_pos_a && a < 0.0 {
        return Err(());
    }
    let scale = a.abs();
    let cap = scale * vub.coeff;
    if !cap.is_finite() || cap <= 1e-9 {
        return Err(());
    }
    Ok(Some(FlowArc {
        cont_col: c,
        bin_col: vub.bin_col,
        scale,
        cap,
        y_lp: (scale * (ctx.primal[c] - lb_c)).max(0.0),
        z_lp: ctx.primal[vub.bin_col].clamp(0.0, 1.0),
        lb_cont: lb_c,
    }))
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
    let (mut n_plus, mut n_minus, mut other_neg) = (Vec::new(), Vec::new(), Vec::new());

    for (c, raw_a) in terms {
        let a = row_sign * raw_a;
        if a == 0.0 {
            continue;
        }
        if a.abs() <= 1e-12 {
            if relax_term_to_bound(lp, c, a, &mut d) {
                continue;
            }
            return None;
        }
        let lb_c = lp.col_lb[c];
        if let Some(arc) = try_vub_flow_arc(ctx, c, a, lb_c, false).ok()? {
            d -= a * lb_c;
            if a > 0.0 {
                n_plus.push(arc);
            } else {
                n_minus.push(arc);
            }
            continue;
        }
        if !lb_c.is_finite() {
            return None;
        }
        d -= a * lb_c;
        if a < 0.0 {
            other_neg.push((c, a, lb_c));
        }
    }

    if !d.is_finite() {
        return None;
    }
    let valid_pos = d > 1e-6
        && n_plus.len() >= 2
        && n_plus.iter().map(|a| a.cap).sum::<f64>() > d + 1e-6 * (1.0 + d.abs());
    let valid_neg = d < -1e-6 && !n_minus.is_empty();
    (valid_pos || valid_neg).then_some(FlowRow {
        d,
        n_plus,
        n_minus,
        other_neg,
    })
}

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
    let (start, end) = (lp.row_starts[r], lp.row_starts[r + 1]);
    if !(2..=32).contains(&(end - start)) || !is_eq_row(lp, r) {
        return None;
    }
    let mut vub_sign: Option<f64> = None;
    for pos in start..end {
        let (c, v) = (lp.row_cols[pos], lp.row_vals[pos]);
        if v == 0.0 {
            continue;
        }
        // PR #179 soundness guard: reject any tiny nonzero coefficient in chain equality rows.
        if v.abs() <= 1e-12 {
            return None;
        }
        if !ctx.is_int[c]
            && let Some(vub) = ctx.vubs[c]
            && vub.coeff > 1e-9
        {
            let s = v.signum();
            if vub_sign.is_some_and(|prev| (prev - s).abs() > 0.5) {
                return None;
            }
            vub_sign = Some(s);
        }
    }
    let sign = vub_sign?;
    let mut demand = sign * lp.row_rhs[r];
    let (mut prod_arcs, mut pos_non_vub, mut out_link) = (Vec::new(), Vec::new(), None);

    for pos in start..end {
        let c = lp.row_cols[pos];
        let a = sign * lp.row_vals[pos];
        if a == 0.0 {
            continue;
        }
        let lb_c = lp.col_lb[c];
        if !lb_c.is_finite() {
            return None;
        }
        demand -= a * lb_c;
        if let Some(arc) = try_vub_flow_arc(ctx, c, a, lb_c, true).ok()? {
            prod_arcs.push(arc);
        } else if a < 0.0 {
            if out_link.is_some() || ctx.is_int[c] {
                return None;
            }
            out_link = Some((c, -a));
        } else {
            pos_non_vub.push((c, a, lb_c));
        }
    }
    (!prod_arcs.is_empty() && demand.is_finite() && demand >= -1e-12).then_some(ChainRow {
        demand: demand.max(0.0),
        prod_arcs,
        pos_non_vub,
        out_link,
    })
}

fn verify_chain_disjointness(oriented: &[Option<ChainRow>], chain: &[ChainLink]) -> bool {
    let internal_links: BTreeSet<usize> =
        chain.iter().skip(1).filter_map(|l| l.in_link_col).collect();
    let mut prod_seen: BTreeSet<usize> = BTreeSet::new();
    chain.iter().all(|link| {
        oriented[link.row].as_ref().is_some_and(|cr| {
            cr.prod_arcs.iter().all(|arc| {
                prod_seen.insert(arc.cont_col) && !internal_links.contains(&arc.cont_col)
            }) && cr
                .pos_non_vub
                .iter()
                .all(|&(col, _, _)| link.in_link_col == Some(col) || !internal_links.contains(&col))
        })
    })
}

#[inline]
fn add_arc_bin_or_cont(
    arc: FlowArc,
    cap_coeff: f64,
    scale_s: f64,
    y_s: f64,
    cut_acc: &mut DenseAcc,
    rhs_x: &mut f64,
    lhs_eval: &mut f64,
) -> bool {
    if cap_coeff > 1e-9 && cap_coeff * arc.z_lp < y_s - 1e-6 {
        cut_acc.add(arc.bin_col, -cap_coeff);
        *lhs_eval += cap_coeff * arc.z_lp;
        true
    } else {
        cut_acc.add(arc.cont_col, -scale_s);
        *rhs_x -= scale_s * arc.lb_cont;
        *lhs_eval += y_s;
        false
    }
}

fn add_other_neg_terms(other_neg: &[(usize, f64, f64)], cut_acc: &mut DenseAcc, rhs_x: &mut f64) {
    for &(col, neg_a, lb_c) in other_neg {
        cut_acc.add(col, neg_a);
        *rhs_x += neg_a * lb_c;
    }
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
        prefix_d[i + 1] = prefix_d[i]
            + oriented[link.row]
                .as_ref()
                .map_or(0.0, |cr| link.scale * cr.demand);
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
            let (mut rhs_x, mut lhs_eval, mut any_bin) = (-d_ab, 0.0_f64, false);

            for (t, link) in chain.iter().enumerate().take(b + 1).skip(a) {
                let Some(ref cr) = oriented[link.row] else {
                    continue;
                };
                work =
                    work.saturating_add((cr.prod_arcs.len() + cr.pos_non_vub.len()).max(1) as u64);
                let d_tb = prefix_d[b + 1] - prefix_d[t];
                for &arc in &cr.prod_arcs {
                    any_bin |= add_arc_bin_or_cont(
                        arc,
                        (link.scale * arc.cap).min(d_tb),
                        link.scale * arc.scale,
                        link.scale * arc.y_lp,
                        cut_acc,
                        &mut rhs_x,
                        &mut lhs_eval,
                    );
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
    let m = ctx.orig_num_rows;
    let mut in_occ = vec![ColPairOcc::None; ctx.lp.num_cols];
    for (r, cr_opt) in oriented.iter().enumerate() {
        if let Some(cr) = cr_opt {
            for &(c, a, _) in &cr.pos_non_vub {
                if !ctx.is_int[c] {
                    in_occ[c].record(r, a);
                }
            }
        }
    }

    let (mut next_row, mut has_pred) = (vec![None; m], vec![false; m]);
    for (r, cr_opt) in oriented.iter().enumerate() {
        let Some((link_col, out_coeff)) = cr_opt.as_ref().and_then(|cr| cr.out_link) else {
            continue;
        };
        let ColPairOcc::One(rn, in_coeff) = in_occ[link_col] else {
            continue;
        };
        let mult = out_coeff / in_coeff;
        if rn != r
            && !has_pred[rn]
            && mult.is_finite()
            && (MIN_MULT_ABS..=MAX_MULT_ABS).contains(&mult)
        {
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

    let m = ctx.orig_num_rows;
    let oriented: Vec<Option<ChainRow>> =
        (0..m).map(|r| orient_forward_chain_row(ctx, r)).collect();
    let (next_row, has_pred) = build_forward_chain_links(ctx, &oriented);

    let (mut visited, mut ls_cuts) = (vec![false; m], Vec::new());
    let mut work = (m + ctx.lp.num_cols) as u64;

    for start_r in 0..m {
        if oriented[start_r].is_none() || has_pred[start_r] || visited[start_r] {
            continue;
        }
        let mut chain: Vec<ChainLink> = Vec::new();
        let (mut cur, mut cur_scale, mut in_link_col) = (start_r, 1.0_f64, None);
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
            (cur, cur_scale, in_link_col) = (link.next_row, next_scale, Some(link.link_col));
        }
        if chain.len() >= 2 && verify_chain_disjointness(&oriented, &chain) {
            work = work.saturating_add(separate_ls_cuts_on_chain(
                ctx,
                &oriented,
                &chain,
                cut_acc,
                &mut ls_cuts,
            ));
        }
    }

    crate::work::add(work.max(1));
    sort_cuts_best_first(&mut ls_cuts);
    ls_cuts.truncate(MAX_LS_CUTS);
    out.extend(ls_cuts);
}

fn find_flow_arc_cover(
    arcs: &[FlowArc],
    order: &[usize],
    demand: f64,
    eps: f64,
) -> Option<(Vec<usize>, Vec<bool>, f64)> {
    let (minimal_c, in_c, cap_sum) = minimalize_cover(
        order,
        arcs.len(),
        demand,
        eps,
        |idx| arcs[idx].cap,
        |i, j| {
            arcs[i]
                .z_lp
                .total_cmp(&arcs[j].z_lp)
                .then_with(|| arcs[i].cap.total_cmp(&arcs[j].cap))
        },
    )?;
    let lambda = cap_sum - demand;
    (lambda > eps).then_some((minimal_c, in_c, lambda))
}

fn emit_reverse_flow_cuts(
    ctx: &CutContext<'_>,
    flow: &FlowRow,
    cut_acc: &mut DenseAcc,
    out: &mut Vec<Cut>,
) {
    let demand = -flow.d;
    let eps = 1e-6 * (1.0 + demand.abs());

    // 1. Subset capacity cut.
    cut_acc.clear();
    let (mut rhs_x, mut any_bin, mut lhs_eval) = (-demand, false, 0.0_f64);
    for &arc in &flow.n_minus {
        any_bin |= add_arc_bin_or_cont(
            arc,
            arc.cap.min(demand),
            arc.scale,
            arc.y_lp,
            cut_acc,
            &mut rhs_x,
            &mut lhs_eval,
        );
    }
    if any_bin {
        add_other_neg_terms(&flow.other_neg, cut_acc, &mut rhs_x);
        lhs_eval += flow
            .other_neg
            .iter()
            .map(|&(col, neg_a, lb_c)| (-neg_a) * (ctx.primal[col] - lb_c).max(0.0))
            .sum::<f64>();
        if lhs_eval < demand - 1e-5
            && let Some(cut) = ctx
                .finalize_cut(cut_acc, rhs_x)
                .filter(|c| c.efficacy > 0.10)
        {
            out.push(cut);
        }
    }

    // 2. Minimal reverse flow-cover cut.
    if flow.n_minus.len() < 2 || flow.n_minus.iter().map(|a| a.cap).sum::<f64>() <= demand + eps {
        return;
    }
    let mut order: Vec<usize> = (0..flow.n_minus.len()).collect();
    order.sort_by(|&i, &j| {
        flow.n_minus[j]
            .z_lp
            .total_cmp(&flow.n_minus[i].z_lp)
            .then_with(|| flow.n_minus[i].cap.total_cmp(&flow.n_minus[j].cap))
    });
    let Some((minimal_c, in_c, lambda)) = find_flow_arc_cover(&flow.n_minus, &order, demand, eps)
    else {
        return;
    };
    if minimal_c.len() < 2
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
        if !in_c[idx] {
            cut_acc.add(arc.cont_col, -arc.scale);
            rhs_c -= arc.scale * arc.lb_cont;
        }
    }
    add_other_neg_terms(&flow.other_neg, cut_acc, &mut rhs_c);
    if let Some(cut) = ctx
        .finalize_cut(cut_acc, rhs_c)
        .filter(|c| c.efficacy > 0.10)
    {
        out.push(cut);
    }
}

fn emit_lifted_flow_cover(
    ctx: &CutContext<'_>,
    flow: &FlowRow,
    cut_acc: &mut DenseAcc,
) -> Option<Cut> {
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
    let (minimal_c, in_c_plus, lambda) = find_flow_arc_cover(&flow.n_plus, &order, flow.d, eps)?;
    let w_bar = minimal_c
        .iter()
        .map(|&idx| flow.n_plus[idx].cap)
        .fold(0.0_f64, f64::max);
    if w_bar <= lambda + eps || minimal_c.iter().any(|&idx| flow.n_plus[idx].cap < lambda) {
        return None;
    }

    cut_acc.clear();
    let mut rhs_x = flow.d;
    for &idx in &minimal_c {
        let arc = flow.n_plus[idx];
        cut_acc.add(arc.cont_col, arc.scale);
        rhs_x += arc.scale * arc.lb_cont;
        let excess = (arc.cap - lambda).max(0.0);
        if excess > 1e-9 {
            cut_acc.add(arc.bin_col, -excess);
            rhs_x -= excess;
        }
    }
    for (idx, &arc) in flow.n_plus.iter().enumerate() {
        if !in_c_plus[idx] {
            let lift_c = w_bar.max(arc.cap) - lambda;
            if arc.y_lp - lift_c * arc.z_lp > 1e-6 {
                cut_acc.add(arc.cont_col, arc.scale);
                rhs_x += arc.scale * arc.lb_cont;
                cut_acc.add(arc.bin_col, -lift_c);
            }
        }
    }
    for &arc in &flow.n_minus {
        let l_coeff = arc.cap.max(lambda);
        if l_coeff * arc.z_lp < arc.y_lp - 1e-6 {
            cut_acc.add(arc.bin_col, -l_coeff);
        } else {
            cut_acc.add(arc.cont_col, -arc.scale);
            rhs_x -= arc.scale * arc.lb_cont;
        }
    }
    add_other_neg_terms(&flow.other_neg, cut_acc, &mut rhs_x);
    ctx.finalize_cut(cut_acc, rhs_x)
        .filter(|cut| cut.efficacy > 0.05)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuts::VubInfo;
    use crate::index::ColIdx;
    use crate::lp::LpProblem;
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

    #[test]
    fn orient_forward_chain_row_rejects_tiny_nonzero_coeff() {
        let prob = MipProblem::new(
            "chain_tiny_coeff".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "y0".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 4.0,
                    obj: 0.0,
                },
                Variable {
                    name: "z0".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 0.0,
                },
                Variable {
                    name: "s".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 2e12,
                    obj: 0.0,
                },
            ],
            vec![ConstraintRow {
                name: "bal".into(),
                sense: RowSense::Eq,
                lhs: 3.0,
                rhs: 3.0,
                cols: vec![ColIdx(0), ColIdx(2)],
                vals: vec![1.0, 1e-12],
            }],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let primal = [1.0, 0.25, 2e12];
        let is_int = [false, true, false];
        let vubs = [
            Some(VubInfo {
                bin_col: 1,
                coeff: 4.0,
                const_ub: 0.0,
            }),
            None,
            None,
        ];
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
        assert!(orient_forward_chain_row(&ctx, 0).is_none());
    }
}
