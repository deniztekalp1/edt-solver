//! Structural Mixing-Set, Binary Star, Multi-Period Flow-Aggregation `(l, S)` /
//! Wagner-Whitin, Cumulative Mixing, and Lifted Single-Node Flow-Cover separator.

mod detect;

use std::collections::BTreeMap;

use crate::cuts::Cut;
use crate::cuts::pool::{CutContext, DenseAcc, collect_merged_row};

pub(super) use detect::MixingFlowStruct;
use detect::{
    FlowChain, LB_ZERO_TOL, MfVub, MixingGroup, dedup_min_y, push_top_cuts, suffix_min_idx,
};

const MAX_WINDOW: usize = 24;
const MAX_MIXING_T1_CANDS: usize = 200;
const MAX_DIRECT_CUTS: usize = 40;
const MAX_CHAIN_CUTS_PER_CHAIN: usize = 40;
const MAX_CHAIN_CUTS_TOTAL: usize = 120;
const MAX_SN_CUTS: usize = 24;
const MIN_VIOL: f64 = 1e-4;

/// Exact Type I & Type II separation for `s + a * y_k >= b_k` (`s >= 0`, `a > 0`, `y_k in Z`).
fn separate_constant_mixing(
    s_val: f64,
    a: f64,
    entries: &[(f64, f64, usize)],
) -> Vec<(Vec<(usize, f64)>, f64)> {
    if a <= 1e-7 || entries.is_empty() {
        return Vec::new();
    }
    let mut shifted: Vec<(f64, f64, (f64, usize))> = entries
        .iter()
        .filter_map(|&(b_k, y_val, key)| {
            let mut q_k = ((b_k - 1e-11) / a).ceil() - 1.0;
            let mut f_k = b_k - q_k * a;
            if f_k > a + 1e-9 {
                q_k += 1.0;
                f_k = b_k - q_k * a;
            }
            f_k = f_k.min(a);
            (f_k > 1e-9 && q_k.is_finite() && q_k.abs() <= 1e9).then_some((
                f_k,
                y_val - q_k,
                (q_k, key),
            ))
        })
        .collect();
    if shifted.is_empty() {
        return Vec::new();
    }
    dedup_min_y(&mut shifted);
    let mut out = Vec::new();

    let t_idx = suffix_min_idx(&shifted, 0, 1.0);
    if !t_idx.is_empty() {
        let (mut f_prev, mut rhs, mut lhs) = (0.0, shifted[*t_idx.last().unwrap_or(&0)].0, s_val);
        let mut terms = Vec::with_capacity(t_idx.len());
        for &idx in &t_idx {
            let (fk, zk, (qk, key)) = shifted[idx];
            let w = fk - f_prev;
            if w > 1e-11 {
                terms.push((key, w));
                rhs += w * qk;
                lhs += w * (zk + qk);
                f_prev = fk;
            }
        }
        if rhs - lhs > MIN_VIOL && !terms.is_empty() {
            out.push((terms, rhs));
        }
    }
    if let Some(t2) = separate_mixing_type2(s_val, a, &shifted) {
        out.push(t2);
    }
    out
}

fn separate_mixing_type2(
    s_val: f64,
    a: f64,
    dedup: &[(f64, f64, (f64, usize))],
) -> Option<(Vec<(usize, f64)>, f64)> {
    let mut cand_t1: Vec<usize> = (0..dedup.len()).filter(|&i| dedup[i].1 < -1e-9).collect();
    if cand_t1.len() > MAX_MIXING_T1_CANDS {
        cand_t1.sort_by(|&i, &j| dedup[i].1.total_cmp(&dedup[j].1));
        cand_t1.truncate(MAX_MIXING_T1_CANDS);
    }
    let mut best: Option<(f64, Vec<usize>)> = None;
    for i1 in cand_t1 {
        let z1 = dedup[i1].1;
        let mut seq = vec![i1];
        seq.extend(suffix_min_idx(dedup, i1 + 1, 1.0 + z1));
        let f_last = dedup[*seq.last().unwrap_or(&i1)].0;
        let (mut slack, mut f_prev) = (s_val + (a - f_last) * z1 - f_last, 0.0);
        for &idx in &seq {
            slack += (dedup[idx].0 - f_prev) * dedup[idx].1;
            f_prev = dedup[idx].0;
        }
        let viol = -slack;
        if viol > MIN_VIOL && best.as_ref().is_none_or(|b| viol > b.0) {
            best = Some((viol, seq));
        }
    }
    let (_, seq) = best?;
    let f_last = dedup[*seq.last().unwrap_or(&0)].0;
    let (mut cmap, mut rhs, mut f_prev) = (BTreeMap::new(), f_last, 0.0);
    let w0 = a - f_last;
    if w0 > 1e-11 {
        let (q1, key1) = dedup[seq[0]].2;
        *cmap.entry(key1).or_insert(0.0) += w0;
        rhs += w0 * q1;
    }
    for &idx in &seq {
        let (fk, _, (qk, key)) = dedup[idx];
        let w = fk - f_prev;
        if w > 1e-11 {
            *cmap.entry(key).or_insert(0.0) += w;
            rhs += w * qk;
            f_prev = fk;
        }
    }
    let terms: Vec<(usize, f64)> = cmap.into_iter().filter(|&(_, v)| v.abs() > 1e-11).collect();
    (!terms.is_empty()).then_some((terms, rhs))
}

fn separate_binary_star(
    s_val: f64,
    entries: &[(f64, f64, f64, usize)],
) -> Option<(Vec<(usize, f64)>, f64)> {
    let l_shift = entries
        .iter()
        .map(|&(a, b, _, _)| b - a)
        .fold(0.0_f64, f64::max);
    let mut items: Vec<(f64, f64, usize)> = entries
        .iter()
        .filter_map(|&(_, b, y, key)| (b - l_shift > 1e-8).then_some((b - l_shift, y, key)))
        .collect();
    if items.is_empty() {
        return None;
    }
    dedup_min_y(&mut items);
    let t_idx = suffix_min_idx(&items, 0, 1.0);
    if t_idx.is_empty() {
        return None;
    }
    let (mut f_prev, rhs, mut lhs) = (0.0, items[*t_idx.last().unwrap_or(&0)].0 + l_shift, s_val);
    let mut terms = Vec::with_capacity(t_idx.len());
    for &idx in &t_idx {
        let (bp, yv, key) = items[idx];
        let w = bp - f_prev;
        if w > 1e-11 {
            terms.push((key, w));
            lhs += w * yv;
            f_prev = bp;
        }
    }
    (rhs - lhs > MIN_VIOL && !terms.is_empty()).then_some((terms, rhs))
}

fn emit_direct_mixing_cut(
    ctx: &CutContext<'_>,
    grp: &MixingGroup,
    terms_eff: &[(usize, f64)],
    rhs_eff: f64,
    acc: &mut DenseAcc,
) -> Option<Cut> {
    acc.clear();
    let mut rhs = rhs_eff;
    if grp.s_comp {
        acc.add(grp.s_col, 1.0);
        rhs -= grp.s_shift;
    } else {
        acc.add(grp.s_col, -1.0);
        rhs += grp.s_shift;
    }
    for &(ridx, w) in terms_eff {
        let dr = grp.rows[ridx];
        if dr.y_comp {
            acc.add(dr.y_col, w);
            rhs -= w * dr.y_ub;
        } else {
            acc.add(dr.y_col, -w);
        }
    }
    ctx.finalize_cut(acc, -rhs)
}

fn separate_direct_mixing(
    ctx: &CutContext<'_>,
    groups: &[MixingGroup],
    acc: &mut DenseAcc,
    out: &mut Vec<Cut>,
) {
    let mut cands = Vec::new();
    for grp in groups {
        let s_val = if grp.s_comp {
            grp.s_shift - ctx.primal[grp.s_col]
        } else {
            ctx.primal[grp.s_col] - grp.s_shift
        }
        .max(0.0);
        let mut bin_entries = Vec::new();
        let mut by_a: BTreeMap<i64, Vec<(f64, f64, usize, f64)>> = BTreeMap::new();
        for (idx, dr) in grp.rows.iter().enumerate() {
            let yv = if dr.y_comp {
                dr.y_ub - ctx.primal[dr.y_col]
            } else {
                ctx.primal[dr.y_col]
            };
            if dr.is_binary {
                bin_entries.push((dr.a, dr.b, yv, idx));
            }
            if dr.a <= 1e10 {
                by_a.entry((dr.a * 1e6).round() as i64)
                    .or_default()
                    .push((dr.b, yv, idx, dr.a));
            }
        }
        if bin_entries.len() >= 2
            && let Some((te, re)) = separate_binary_star(s_val, &bin_entries)
            && let Some(cut) = emit_direct_mixing_cut(ctx, grp, &te, re, acc)
        {
            cands.push(cut);
        }
        for items in by_a.values() {
            let a_val = items[0].3;
            if items.len() < 2
                || items
                    .iter()
                    .any(|it| (it.3 - a_val).abs() > 1e-8 * a_val.max(1.0))
            {
                continue;
            }
            let entries: Vec<(f64, f64, usize)> =
                items.iter().map(|&(b, y, i, _)| (b, y, i)).collect();
            for (te, re) in separate_constant_mixing(s_val, a_val, &entries) {
                if let Some(cut) = emit_direct_mixing_cut(ctx, grp, &te, re, acc) {
                    cands.push(cut);
                }
            }
        }
    }
    push_top_cuts(cands, MAX_DIRECT_CUTS, out);
}

#[inline]
fn best_bin_vub(
    primal: &[f64],
    vubs: &[Vec<MfVub>],
    j: usize,
    c: f64,
    cap_d: f64,
) -> (usize, f64, f64, bool) {
    let (mut best_v, mut chosen) = (c * primal[j], None);
    for vi in &vubs[j] {
        if vi.is_binary {
            let u_eff = (c * vi.coeff).min(cap_d);
            let vv = u_eff * primal[vi.y_col];
            if vv < best_v - 1e-7 {
                best_v = vv;
                chosen = Some((vi.y_col, u_eff));
            }
        }
    }
    chosen.map_or((j, c, best_v, false), |(yc, u)| (yc, u, best_v, true))
}

fn separate_chain_ls(
    ctx: &CutContext<'_>,
    ch: &FlowChain,
    vubs: &[Vec<MfVub>],
    pref_d: &[f64],
    acc: &mut DenseAcc,
    out: &mut Vec<(f64, Cut)>,
) {
    let t_len = ch.period_rhs.len();
    for t1 in 0..t_len {
        for t2 in t1..t_len.min(t1 + MAX_WINDOW) {
            let d_tot = pref_d[t2 + 1] - pref_d[t1];
            if d_tot <= 1e-7 {
                continue;
            }
            let sub_bwd = (t1..t2).any(|tau| !ch.bwd_links[tau].is_empty());
            let can_suf = !sub_bwd && (t1..=t2).all(|tau| pref_d[t2 + 1] - pref_d[tau] >= -1e-9);
            acc.clear();
            let (mut lhs, mut used) = (0.0_f64, false);
            let mut add_term = |j: usize, c: f64, d_cap: f64| {
                let (col, coeff, val, u) = best_bin_vub(ctx.primal, vubs, j, c, d_cap);
                acc.add(col, -coeff);
                lhs += val;
                used |= u;
            };
            if t1 > 0 {
                for &(j, c) in &ch.fwd_links[t1 - 1] {
                    add_term(j, c, d_tot);
                }
            }
            if t2 + 1 < t_len {
                for &(j, c) in &ch.bwd_links[t2] {
                    add_term(j, c, d_tot);
                }
            }
            let mut agg: BTreeMap<usize, (usize, f64)> = BTreeMap::new();
            for (tau, pos_tau) in ch.nonlink_pos.iter().enumerate().take(t2 + 1).skip(t1) {
                for &(j, c) in pos_tau {
                    agg.entry(j).and_modify(|e| e.1 += c).or_insert((tau, c));
                }
            }
            for (j, (tau_min, c)) in agg {
                let d_cap = if can_suf {
                    (pref_d[t2 + 1] - pref_d[tau_min]).max(0.0)
                } else {
                    d_tot
                };
                add_term(j, c, d_cap);
            }
            let viol = d_tot - lhs;
            if used
                && viol > MIN_VIOL * (1.0 + d_tot * 1e-3)
                && let Some(cut) = ctx.finalize_cut(acc, -d_tot)
            {
                let rel_score = viol / d_tot.max(1.0);
                out.push((rel_score, cut));
            }
        }
    }
}

fn separate_chain_cum_mixing(
    ctx: &CutContext<'_>,
    ch: &FlowChain,
    vubs: &[Vec<MfVub>],
    pref_d: &[f64],
    acc: &mut DenseAcc,
    out: &mut Vec<(f64, Cut)>,
) {
    if ch.has_backlogging {
        return;
    }
    let t_len = ch.period_rhs.len();
    let p_cap: Vec<Option<(f64, Vec<usize>)>> = (0..t_len)
        .map(|t| {
            let (mut mc, mut ys) = (0.0_f64, Vec::with_capacity(ch.nonlink_pos[t].len()));
            for &(j, c) in &ch.nonlink_pos[t] {
                let vi = vubs[j].first()?;
                mc = mc.max(c * vi.coeff);
                ys.push(vi.y_col);
            }
            Some((mc, ys))
        })
        .collect();
    for t1 in 0..t_len {
        let (s_term, s_val) = if t1 == 0 {
            (None, 0.0)
        } else if ch.fwd_links[t1 - 1].len() == 1 {
            let (sc, sm) = ch.fwd_links[t1 - 1][0];
            (Some((sc, sm)), (sm * ctx.primal[sc]).max(0.0))
        } else {
            continue;
        };
        let mut cum_ys: Vec<usize> = Vec::new();
        let mut entries: Vec<(f64, f64, usize)> = Vec::new();
        let mut y_sets: Vec<Vec<usize>> = Vec::new();
        let mut cap_val: Option<f64> = None;
        for (t2, info) in p_cap
            .iter()
            .enumerate()
            .take(t_len.min(t1 + MAX_WINDOW))
            .skip(t1)
        {
            let Some((ct, ys_t)) = info else { break };
            if *ct > 0.0 {
                if let Some(cv) = cap_val {
                    if (*ct - cv).abs() > 1e-6 * cv.max(1.0) {
                        break;
                    }
                } else {
                    cap_val = Some(*ct);
                }
            }
            cum_ys.extend_from_slice(ys_t);
            let d_tot = pref_d[t2 + 1] - pref_d[t1];
            if let Some(cv) = cap_val
                && cv > 1e-9
                && d_tot > 1e-7
                && !cum_ys.is_empty()
            {
                let y_sum: f64 = cum_ys.iter().map(|&y| ctx.primal[y]).sum();
                entries.push((d_tot, y_sum, y_sets.len()));
                y_sets.push(cum_ys.clone());
            }
        }
        let Some(cv) = cap_val else { continue };
        if entries.len() < 2 {
            continue;
        }
        for (terms_k, rhs_m) in separate_constant_mixing(s_val, cv, &entries) {
            acc.clear();
            if let Some((sc, sm)) = s_term {
                acc.add(sc, -sm);
            }
            for (k_idx, w) in terms_k {
                for &yc in &y_sets[k_idx] {
                    acc.add(yc, -w);
                }
            }
            if let Some(cut) = ctx.finalize_cut(acc, -rhs_m) {
                let score = cut.efficacy;
                out.push((score, cut));
            }
        }
    }
}

fn separate_sn_geq(
    ctx: &CutContext<'_>,
    st: &MixingFlowStruct,
    acc: &mut DenseAcc,
    cands: &mut Vec<Cut>,
) {
    let mut terms = Vec::new();
    for &r in &st.sn_geq_rows {
        for (sgn, d_val) in [(1.0_f64, ctx.lp.row_lhs[r]), (-1.0_f64, -ctx.lp.row_rhs[r])] {
            if !d_val.is_finite() || d_val <= 1e-8 {
                continue;
            }
            collect_merged_row(ctx.lp, r, sgn, &mut terms);
            let (mut nv, mut slacks, mut ok) = (Vec::new(), Vec::new(), true);
            for &(j, ca) in &terms {
                if ctx.lp.col_lb[j] < LB_ZERO_TOL {
                    ok = false;
                    break;
                }
                if ca > 1e-12 {
                    if let Some(vi) = st.vubs[j].first().filter(|v| v.is_binary) {
                        nv.push((j, ca, vi.y_col, ca * vi.coeff));
                    } else {
                        slacks.push((j, ca));
                    }
                }
            }
            if !ok || nv.len() < 2 {
                continue;
            }
            let mut order: Vec<usize> = (0..nv.len()).collect();
            order.sort_by(|&a, &b| {
                ctx.primal[nv[b].2]
                    .total_cmp(&ctx.primal[nv[a].2])
                    .then_with(|| nv[b].3.total_cmp(&nv[a].3))
            });
            let (mut peeled, mut mu) = (vec![false; nv.len()], d_val);
            let mut peels = vec![(peeled.clone(), d_val)];
            for &k in &order {
                if ctx.primal[nv[k].2] > 0.5 && mu - nv[k].3 > 1e-7 {
                    peeled[k] = true;
                    mu -= nv[k].3;
                    peels.push((peeled.clone(), mu));
                }
            }
            let mut best: Option<Cut> = None;
            for (mask, mu_c) in peels {
                acc.clear();
                for &(sj, sc) in &slacks {
                    acc.add(sj, -sc);
                }
                let mut used = false;
                for (k, &(xj, cx, yj, uj)) in nv.iter().enumerate() {
                    if mask[k] {
                        continue;
                    }
                    let u_eff = uj.min(mu_c);
                    if u_eff * ctx.primal[yj] < cx * ctx.primal[xj] - 1e-7 {
                        acc.add(yj, -u_eff);
                        used = true;
                    } else {
                        acc.add(xj, -cx);
                    }
                }
                if used
                    && let Some(cut) = ctx.finalize_cut(acc, -mu_c)
                    && best.as_ref().is_none_or(|p| cut.efficacy > p.efficacy)
                {
                    best = Some(cut);
                }
            }
            if let Some(cut) = best {
                cands.push(cut);
            }
        }
    }
}

fn separate_sn_leq(
    ctx: &CutContext<'_>,
    st: &MixingFlowStruct,
    acc: &mut DenseAcc,
    cands: &mut Vec<Cut>,
) {
    let mut terms = Vec::new();
    for &r in &st.sn_leq_rows {
        for (sgn, b_val) in [(1.0_f64, ctx.lp.row_rhs[r]), (-1.0_f64, -ctx.lp.row_lhs[r])] {
            if !b_val.is_finite() || b_val <= 1e-8 {
                continue;
            }
            collect_merged_row(ctx.lp, r, sgn, &mut terms);
            let (mut nv, mut slacks, mut ok) = (Vec::new(), Vec::new(), true);
            for &(j, ca) in &terms {
                if ctx.lp.col_lb[j] < LB_ZERO_TOL {
                    ok = false;
                    break;
                }
                if ca > 1e-12 {
                    if let Some(vi) = st.vubs[j].first().filter(|v| v.is_binary) {
                        nv.push((j, ca, vi.y_col, ca * vi.coeff));
                    }
                } else if ca < -1e-12 {
                    slacks.push((j, -ca));
                }
            }
            if !ok || nv.len() < 2 {
                continue;
            }
            let mut order: Vec<usize> = (0..nv.len()).collect();
            order.sort_by(|&a, &b| {
                let ra = (nv[a].1 * ctx.primal[nv[a].0]) / nv[a].3.max(1e-9);
                let rb = (nv[b].1 * ctx.primal[nv[b].0]) / nv[b].3.max(1e-9);
                rb.total_cmp(&ra).then_with(|| nv[b].3.total_cmp(&nv[a].3))
            });
            let (mut cover, mut u_sum) = (Vec::new(), 0.0_f64);
            for k in order {
                cover.push(k);
                u_sum += nv[k].3;
                if u_sum > b_val + 1e-7 {
                    break;
                }
            }
            if u_sum <= b_val + 1e-7 {
                continue;
            }
            cover.sort_by(|&a, &b| nv[a].3.total_cmp(&nv[b].3));
            let (mut minimal, mut in_cov) =
                (Vec::with_capacity(cover.len()), vec![false; nv.len()]);
            for k in cover {
                if u_sum - nv[k].3 > b_val + 1e-7 {
                    u_sum -= nv[k].3;
                } else {
                    minimal.push(k);
                    in_cov[k] = true;
                }
            }
            let lam = u_sum - b_val;
            if lam <= 1e-8 || minimal.iter().any(|&k| nv[k].3 <= lam + 1e-8) {
                continue;
            }
            let u_bar = minimal.iter().map(|&k| nv[k].3).fold(0.0_f64, f64::max);
            acc.clear();
            let mut rhs = b_val;
            for &k in &minimal {
                let (xj, cx, yj, uj) = nv[k];
                let w = uj - lam;
                acc.add(xj, cx);
                acc.add(yj, -w);
                rhs -= w;
            }
            for (k, &(xj, cx, yj, uj)) in nv.iter().enumerate() {
                let alpha = u_bar.max(uj) - lam;
                if !in_cov[k] && alpha > 0.0 && cx * ctx.primal[xj] - alpha * ctx.primal[yj] > 1e-7
                {
                    acc.add(xj, cx);
                    acc.add(yj, -alpha);
                }
            }
            for &(sj, sc) in &slacks {
                acc.add(sj, -sc);
            }
            if let Some(cut) = ctx.finalize_cut(acc, rhs) {
                cands.push(cut);
            }
        }
    }
}

/// Separates direct mixing/star, chain `(l, S)`, cumulative mixing, and single-node flow covers.
pub(super) fn separate_mixing_flow_cuts(
    ctx: &CutContext<'_>,
    st: &MixingFlowStruct,
    out: &mut Vec<Cut>,
) {
    if st.is_empty() {
        return;
    }
    let mut acc = DenseAcc::new(ctx.lp.num_cols);
    separate_direct_mixing(ctx, &st.mixing_groups, &mut acc, out);
    if !st.chains.is_empty() {
        let mut per_chain: Vec<Vec<Cut>> = Vec::with_capacity(st.chains.len());
        for ch in &st.chains {
            let mut pref_d = vec![0.0_f64; ch.period_rhs.len() + 1];
            for (t, &d) in ch.period_rhs.iter().enumerate() {
                pref_d[t + 1] = pref_d[t] + d;
            }
            let mut scored = Vec::new();
            separate_chain_ls(ctx, ch, &st.vubs, &pref_d, &mut acc, &mut scored);
            separate_chain_cum_mixing(ctx, ch, &st.vubs, &pref_d, &mut acc, &mut scored);
            scored.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| b.1.efficacy.total_cmp(&a.1.efficacy))
                    .then_with(|| a.1.cols.len().cmp(&b.1.cols.len()))
            });
            let cuts: Vec<Cut> = scored
                .into_iter()
                .take(MAX_CHAIN_CUTS_PER_CHAIN)
                .map(|(_, c)| c)
                .collect();
            if !cuts.is_empty() {
                per_chain.push(cuts);
            }
        }
        // Round-robin across chains so every chain gets fair representation in each round.
        let mut pushed = 0usize;
        for rank in 0..MAX_CHAIN_CUTS_PER_CHAIN {
            for bucket in &per_chain {
                if pushed >= MAX_CHAIN_CUTS_TOTAL {
                    break;
                }
                if let Some(cut) = bucket.get(rank) {
                    out.push(cut.clone());
                    pushed += 1;
                }
            }
            if pushed >= MAX_CHAIN_CUTS_TOTAL {
                break;
            }
        }
    }
    let mut sn_cuts = Vec::new();
    separate_sn_geq(ctx, st, &mut acc, &mut sn_cuts);
    separate_sn_leq(ctx, st, &mut acc, &mut sn_cuts);
    push_top_cuts(sn_cuts, MAX_SN_CUTS, out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuts::{CutConfig, CutEnv, run_root_cut_loop};
    use crate::index::ColIdx;
    use crate::lp::{LpConfig, LpProblem, LpStatus, solve_lp, solve_lp_with_basis};
    use crate::paranoia::DebugSolution;
    use crate::presolve::PresolveMap;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::stats::SubsystemTelemetry;
    use crate::toggles::SolverToggles;

    fn identity_map(n: usize) -> PresolveMap {
        PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: vec![None; n],
            postsolve_ops: Vec::new(),
        }
    }

    fn run_mixing_flow_only(prob: &MipProblem, debug_x: &[f64]) -> (f64, f64, usize) {
        let mut lp = LpProblem::from_mip(prob, None, None);
        let sol0 = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol0.status, LpStatus::Optimal);
        let mut basis = sol0.basis;
        let mut lp_iters = 0u64;
        let mut tel = SubsystemTelemetry::default();
        let toggles_res = SolverToggles::from_disable_csv(
            "cmir,flow_cover,knapsack_cover,zero_half,gmi,cliques,disjunctive",
        );
        assert!(toggles_res.is_ok());
        let toggles = toggles_res.unwrap_or_default();
        let cfg = CutConfig {
            toggles,
            ..CutConfig::default()
        };
        let map = identity_map(prob.num_vars());
        let dbg = DebugSolution::new(debug_x.to_vec(), 1e-6);
        let env = CutEnv {
            reduced: prob,
            map: &map,
            debug_sol: Some(&dbg),
            cut_cfg: &cfg,
        };
        let added = run_root_cut_loop(
            &env,
            &mut lp,
            &mut basis,
            &sol0.primal,
            &mut lp_iters,
            &mut tel,
        );
        let sol1 = solve_lp_with_basis(&lp, &basis, &LpConfig::default());
        assert_eq!(sol1.status, LpStatus::Optimal);
        (sol0.obj_value, sol1.obj_value, added)
    }

    #[test]
    fn direct_mixing_set_exhaustive_verification_and_full_gap_closure() {
        let cap = 10.0;
        let bs = [3.5, 17.2, 8.1, 24.6, 12.9];
        let cs = [6.0, 5.5, 7.0, 4.5, 6.5];
        let mut vars = vec![Variable {
            name: "s".into(),
            var_type: VarType::Continuous,
            lb: 0.0,
            ub: f64::INFINITY,
            obj: 1.5,
        }];
        let mut rows = Vec::new();
        for k in 0..5 {
            vars.push(Variable {
                name: format!("y{k}"),
                var_type: VarType::Integer,
                lb: 0.0,
                ub: 3.0,
                obj: cs[k],
            });
            rows.push(ConstraintRow {
                name: format!("mix{k}"),
                sense: RowSense::Ge,
                lhs: bs[k],
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx((k + 1) as u32)],
                vals: vec![1.0, cap],
            });
        }
        let prob = MipProblem::new(
            "mix5".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let sol0 = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol0.status, LpStatus::Optimal);

        let mut all_pts = Vec::with_capacity(1024);
        let mut best_obj = f64::INFINITY;
        let mut best_x = Vec::new();
        for code in 0..1024usize {
            let mut x = vec![0.0; 6];
            let mut s_min = 0.0_f64;
            let mut rem = code;
            for k in 0..5 {
                let y = (rem % 4) as f64;
                rem /= 4;
                x[k + 1] = y;
                s_min = s_min.max(bs[k] - cap * y);
            }
            x[0] = s_min;
            let obj = prob.eval_obj(&x);
            if obj < best_obj {
                best_obj = obj;
                best_x = x.clone();
            }
            all_pts.push(x);
        }

        let is_int = [false, true, true, true, true, true];
        let st = MixingFlowStruct::build(&lp, &is_int, lp.num_rows);
        assert_eq!(st.mixing_groups.len(), 1);
        let vubs = vec![None; lp.num_cols];
        let row_int = vec![false; lp.num_rows];
        let ctx = CutContext {
            lp: &lp,
            primal: &sol0.primal,
            is_int: &is_int,
            is_bin: &[false; 6],
            row_is_int_slack: &row_int,
            vubs: &vubs,
            orig_num_rows: lp.num_rows,
            max_cut_nnz: 60,
        };
        let mut cuts = Vec::new();
        separate_mixing_flow_cuts(&ctx, &st, &mut cuts);
        assert!(!cuts.is_empty(), "expected violated mixing cuts");
        for cut in &cuts {
            for pt in &all_pts {
                let lhs: f64 = cut
                    .cols
                    .iter()
                    .zip(cut.vals.iter())
                    .map(|(&c, &v)| v * pt[c])
                    .sum();
                assert!(
                    lhs <= cut.rhs + 1e-6 * (1.0 + cut.rhs.abs()),
                    "mixing cut violated feasible point: lhs={lhs} > rhs={}",
                    cut.rhs
                );
            }
        }

        let (lp0, lp1, added) = run_mixing_flow_only(&prob, &best_x);
        assert!(added > 0);
        assert!(
            (lp1 - best_obj).abs() < 1e-4 && lp1 > lp0 + 0.5,
            "expected ~100% mixing hull closure: lp0={lp0} lp1={lp1} opt={best_obj}"
        );
    }

    fn build_lotsizing_mip(
        demands: &[f64],
        cap: f64,
        setup_cost: f64,
        hold_cost: f64,
        backlog_cost: Option<f64>,
    ) -> MipProblem {
        let t_len = demands.len();
        let mut vars = Vec::new();
        for t in 0..t_len {
            vars.push(Variable {
                name: format!("x{t}"),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: cap,
                obj: 1.0,
            });
        }
        for t in 0..t_len {
            vars.push(Variable {
                name: format!("y{t}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: setup_cost,
            });
        }
        for t in 0..t_len {
            vars.push(Variable {
                name: format!("I{t}"),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: if t + 1 == t_len { 0.0 } else { f64::INFINITY },
                obj: hold_cost,
            });
        }
        if let Some(bc) = backlog_cost {
            for t in 0..t_len {
                vars.push(Variable {
                    name: format!("B{t}"),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: if t + 1 == t_len { 0.0 } else { f64::INFINITY },
                    obj: bc,
                });
            }
        }
        let mut rows = Vec::new();
        for (t, &dem) in demands.iter().enumerate() {
            rows.push(ConstraintRow {
                name: format!("vub{t}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 0.0,
                cols: vec![ColIdx(t as u32), ColIdx((t_len + t) as u32)],
                vals: vec![1.0, -cap],
            });
            let mut cols = vec![ColIdx(t as u32), ColIdx((2 * t_len + t) as u32)];
            let mut vals = vec![1.0, -1.0];
            if t > 0 {
                cols.push(ColIdx((2 * t_len + t - 1) as u32));
                vals.push(1.0);
            }
            if backlog_cost.is_some() {
                cols.push(ColIdx((3 * t_len + t) as u32));
                vals.push(1.0);
                if t > 0 {
                    cols.push(ColIdx((3 * t_len + t - 1) as u32));
                    vals.push(-1.0);
                }
            }
            rows.push(ConstraintRow {
                name: format!("bal{t}"),
                sense: RowSense::Eq,
                lhs: dem,
                rhs: dem,
                cols,
                vals,
            });
        }
        MipProblem::new(
            "ls".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn uncap_lotsizing_exhaustive_and_paranoia() {
        let demands = [12.0, 15.0, 10.0, 18.0, 14.0, 16.0];
        let total_d: f64 = demands.iter().sum();

        let prob_u = build_lotsizing_mip(&demands, total_d, 80.0, 1.5, None);
        let mut best_u = (f64::INFINITY, Vec::new());
        let mut feas_u = Vec::new();
        for mask in 1usize..64 {
            if (mask & 1) == 0 {
                continue;
            }
            let mut x = vec![0.0; prob_u.num_vars()];
            for (t, &dem) in demands.iter().enumerate() {
                let mut prod_t = t;
                while ((mask >> prod_t) & 1) == 0 {
                    prod_t -= 1;
                }
                x[prod_t] += dem;
                x[6 + prod_t] = 1.0;
            }
            let mut inv = 0.0;
            for (t, &dem) in demands.iter().enumerate() {
                inv = inv + x[t] - dem;
                x[12 + t] = inv;
            }
            let obj = prob_u.eval_obj(&x);
            if obj < best_u.0 {
                best_u = (obj, x.clone());
            }
            feas_u.push(x);
        }
        let lp_u = LpProblem::from_mip(&prob_u, None, None);
        let sol0_u = solve_lp(&lp_u, &LpConfig::default());
        let is_int_u: Vec<bool> = prob_u
            .vars
            .iter()
            .map(|v| v.var_type != VarType::Continuous)
            .collect();
        let st_u = MixingFlowStruct::build(&lp_u, &is_int_u, lp_u.num_rows);
        assert_eq!(st_u.chains.len(), 1);
        let vubs_u = vec![None; lp_u.num_cols];
        let row_int_u = vec![false; lp_u.num_rows];
        let ctx_u = CutContext {
            lp: &lp_u,
            primal: &sol0_u.primal,
            is_int: &is_int_u,
            is_bin: &is_int_u,
            row_is_int_slack: &row_int_u,
            vubs: &vubs_u,
            orig_num_rows: lp_u.num_rows,
            max_cut_nnz: 60,
        };
        let mut cuts_u = Vec::new();
        separate_mixing_flow_cuts(&ctx_u, &st_u, &mut cuts_u);
        assert!(!cuts_u.is_empty());
        for cut in &cuts_u {
            for pt in &feas_u {
                let lhs: f64 = cut
                    .cols
                    .iter()
                    .zip(cut.vals.iter())
                    .map(|(&c, &v)| v * pt[c])
                    .sum();
                assert!(lhs <= cut.rhs + 1e-5 * (1.0 + cut.rhs.abs()));
            }
        }
        let (lp0, lp1, added) = run_mixing_flow_only(&prob_u, &best_u.1);
        assert!(added > 0);
        let closed = (lp1 - lp0) / (best_u.0 - lp0);
        assert!(
            closed > 0.99 && lp1 <= best_u.0 + 1e-4,
            "uncap lot-sizing expected ~100% closure: lp0={lp0} lp1={lp1} opt={} ({:.1}%)",
            best_u.0,
            closed * 100.0
        );
    }

    #[test]
    fn cap_and_backlog_lotsizing_paranoia() {
        let demands = [12.0, 15.0, 10.0, 18.0, 14.0, 16.0];
        let total_d: f64 = demands.iter().sum();

        let prob_c = build_lotsizing_mip(&demands, 25.0, 60.0, 1.0, None);
        let mut feas_c = vec![0.0; prob_c.num_vars()];
        let prod_c = [25.0, 12.0, 0.0, 18.0, 14.0, 16.0];
        let mut inv_c = 0.0;
        for (t, &dem) in demands.iter().enumerate() {
            feas_c[t] = prod_c[t];
            feas_c[6 + t] = if prod_c[t] > 0.0 { 1.0 } else { 0.0 };
            inv_c = inv_c + prod_c[t] - dem;
            feas_c[12 + t] = inv_c;
        }
        let (c_lp0, c_lp1, c_added) = run_mixing_flow_only(&prob_c, &feas_c);
        assert!(
            c_added > 0 && c_lp1 > c_lp0 + 15.0,
            "cap ls: {c_lp0} -> {c_lp1}"
        );

        let prob_b = build_lotsizing_mip(&demands, total_d, 80.0, 1.5, Some(2.0));
        let mut feas_b = vec![0.0; prob_b.num_vars()];
        feas_b[2] = total_d;
        feas_b[6 + 2] = 1.0;
        feas_b[18] = demands[0];
        feas_b[18 + 1] = demands[0] + demands[1];
        let mut inv_b = total_d - demands[0] - demands[1] - demands[2];
        feas_b[12 + 2] = inv_b;
        for (t, &dem) in demands.iter().enumerate().skip(3) {
            inv_b -= dem;
            feas_b[12 + t] = inv_b;
        }
        let (b_lp0, b_lp1, b_added) = run_mixing_flow_only(&prob_b, &feas_b);
        assert!(
            b_added > 0 && b_lp1 > b_lp0 + 30.0,
            "backlog ls: {b_lp0} -> {b_lp1}"
        );
    }
}
