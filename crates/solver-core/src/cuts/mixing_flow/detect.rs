//! Cached `O(nnz)` structural detection for mixing groups, 1/2-hop/multi-variable VUBs,
//! telescoping flow-balance chains, and single-node flow-cover rows.

use std::collections::{BTreeMap, BTreeSet};

use crate::cuts::Cut;
use crate::cuts::pool::{collect_merged_row, is_unfixed_bin01};
use crate::lp::LpProblem;

pub(super) const LB_ZERO_TOL: f64 = -1e-11;
const MAX_MULTI_VUB_LEN: usize = 200;
const MAX_SN_ROW_LEN: usize = 240;

type LinkMap = BTreeMap<(usize, usize), Vec<(usize, f64, f64)>>;

struct EqLinkGraph {
    adj: BTreeMap<usize, Vec<usize>>,
    edge_rel: BTreeMap<(usize, usize), f64>,
    valid: LinkMap,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct MixingRow {
    pub(super) y_col: usize,
    pub(super) y_comp: bool,
    pub(super) y_ub: f64,
    pub(super) a: f64,
    pub(super) b: f64,
    pub(super) is_binary: bool,
}

#[derive(Debug, Clone)]
pub(super) struct MixingGroup {
    pub(super) s_col: usize,
    pub(super) s_comp: bool,
    pub(super) s_shift: f64,
    pub(super) rows: Vec<MixingRow>,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct MfVub {
    pub(super) y_col: usize,
    pub(super) coeff: f64,
    pub(super) is_binary: bool,
}

#[derive(Debug, Clone)]
pub(super) struct FlowChain {
    pub(super) fwd_links: Vec<Vec<(usize, f64)>>,
    pub(super) bwd_links: Vec<Vec<(usize, f64)>>,
    pub(super) nonlink_pos: Vec<Vec<(usize, f64)>>,
    pub(super) period_rhs: Vec<f64>,
    pub(super) has_backlogging: bool,
}

/// Cached mixing-set, VUB, flow-chain, and single-node flow structures.
#[derive(Debug, Default)]
pub(in crate::cuts) struct MixingFlowStruct {
    pub(super) mixing_groups: Vec<MixingGroup>,
    pub(super) vubs: Vec<Vec<MfVub>>,
    pub(super) chains: Vec<FlowChain>,
    pub(super) sn_leq_rows: Vec<usize>,
    pub(super) sn_geq_rows: Vec<usize>,
}

impl MixingFlowStruct {
    /// Extracts direct mixing groups, 1/2-hop/multi-var VUBs, and telescoping flow chains.
    pub(in crate::cuts) fn build(lp: &LpProblem, is_int: &[bool], orig_num_rows: usize) -> Self {
        let is_bin: Vec<bool> = (0..lp.num_cols)
            .map(|c| is_unfixed_bin01(lp, is_int, c))
            .collect();
        let mixing_groups = detect_mixing_groups(lp, is_int, &is_bin, orig_num_rows);
        let vubs = extract_vubs(lp, is_int, &is_bin, orig_num_rows);
        let has_vubs = vubs.iter().any(|v| !v.is_empty());
        let chains = if has_vubs {
            detect_flow_chains(lp, is_int, &vubs, orig_num_rows)
        } else {
            Vec::new()
        };
        let (sn_leq_rows, sn_geq_rows) = if has_vubs {
            detect_sn_rows(lp, &vubs, orig_num_rows)
        } else {
            (Vec::new(), Vec::new())
        };
        Self {
            mixing_groups,
            vubs,
            chains,
            sn_leq_rows,
            sn_geq_rows,
        }
    }

    #[must_use]
    pub(super) fn is_empty(&self) -> bool {
        self.mixing_groups.is_empty()
            && self.chains.is_empty()
            && self.sn_leq_rows.is_empty()
            && self.sn_geq_rows.is_empty()
    }
}

#[inline]
fn is_fixed(lp: &LpProblem, c: usize) -> bool {
    lp.col_lb[c].is_finite()
        && lp.col_ub[c].is_finite()
        && (lp.col_ub[c] - lp.col_lb[c]).abs() <= 1e-12
}

fn detect_mixing_groups(
    lp: &LpProblem,
    is_int: &[bool],
    is_bin: &[bool],
    orig_num_rows: usize,
) -> Vec<MixingGroup> {
    let mut groups: BTreeMap<(usize, bool), Vec<MixingRow>> = BTreeMap::new();
    let mut terms = Vec::new();
    for r in 0..orig_num_rows {
        if lp.row_starts[r + 1] - lp.row_starts[r] != 2 {
            continue;
        }
        collect_merged_row(lp, r, 1.0, &mut terms);
        if terms.len() != 2 {
            continue;
        }
        let ((c0, a0), (c1, a1)) = (terms[0], terms[1]);
        if is_int[c0] == is_int[c1] || is_fixed(lp, c0) || is_fixed(lp, c1) {
            continue;
        }
        let (s_col, as_, y_col, ay) = if is_int[c0] {
            (c1, a1, c0, a0)
        } else {
            (c0, a0, c1, a1)
        };
        for (cs, cy, rhs) in [(as_, ay, lp.row_lhs[r]), (-as_, -ay, -lp.row_rhs[r])] {
            if !rhs.is_finite() {
                continue;
            }
            let (s_comp, s_shift, inv) = if cs > 1e-12 && lp.col_lb[s_col].is_finite() {
                (false, lp.col_lb[s_col], 1.0 / cs)
            } else if cs < -1e-12 && lp.col_ub[s_col].is_finite() {
                (true, lp.col_ub[s_col], 1.0 / (-cs))
            } else {
                continue;
            };
            let (ay_n, b_n) = (cy * inv, (rhs - cs * s_shift) * inv);
            if !ay_n.is_finite() || !b_n.is_finite() {
                continue;
            }
            let row = if ay_n > 1e-12 {
                Some(MixingRow {
                    y_col,
                    y_comp: false,
                    y_ub: lp.col_ub[y_col],
                    a: ay_n,
                    b: b_n,
                    is_binary: is_bin[y_col],
                })
            } else if ay_n < -1e-12 && lp.col_ub[y_col].is_finite() {
                let u_int = lp.col_ub[y_col].round();
                ((lp.col_ub[y_col] - u_int).abs() <= 1e-9).then_some(MixingRow {
                    y_col,
                    y_comp: true,
                    y_ub: u_int,
                    a: -ay_n,
                    b: b_n - ay_n * u_int,
                    is_binary: is_bin[y_col],
                })
            } else {
                None
            };
            if let Some(mr) = row {
                groups.entry((s_col, s_comp)).or_default().push(mr);
            }
        }
    }
    groups
        .into_iter()
        .filter_map(|((s_col, s_comp), rows)| {
            (rows.len() >= 2).then(|| MixingGroup {
                s_col,
                s_comp,
                s_shift: if s_comp {
                    lp.col_ub[s_col]
                } else {
                    lp.col_lb[s_col]
                },
                rows,
            })
        })
        .collect()
}

fn record_vub(
    lp: &LpProblem,
    is_bin: &[bool],
    best: &mut BTreeMap<(usize, usize), MfVub>,
    xc: usize,
    yc: usize,
    coeff: f64,
) {
    if !coeff.is_finite()
        || coeff <= 1e-12
        || coeff > 1e12
        || lp.col_lb[xc] < LB_ZERO_TOL
        || lp.col_lb[yc] < LB_ZERO_TOL
    {
        return;
    }
    if best.get(&(xc, yc)).is_none_or(|p| coeff < p.coeff - 1e-9) {
        best.insert(
            (xc, yc),
            MfVub {
                y_col: yc,
                coeff,
                is_binary: is_bin[yc],
            },
        );
    }
}

fn extract_multi_vub(
    lp: &LpProblem,
    is_int: &[bool],
    is_bin: &[bool],
    terms: &[(usize, f64)],
    sgn: f64,
    best: &mut BTreeMap<(usize, usize), MfVub>,
) {
    let mut neg_int: Option<(usize, f64)> = None;
    for &(j, a) in terms {
        let aj = sgn * a;
        if aj < -1e-12 {
            if is_int[j] && lp.col_lb[j] >= LB_ZERO_TOL && neg_int.is_none() {
                neg_int = Some((j, -aj));
            } else {
                return;
            }
        } else if aj > 1e-12 && (is_int[j] || lp.col_lb[j] < LB_ZERO_TOL) {
            return;
        }
    }
    if let Some((y_col, m_tot)) = neg_int {
        for &(j, a) in terms {
            let aj = sgn * a;
            if aj > 1e-12 {
                record_vub(lp, is_bin, best, j, y_col, m_tot / aj);
            }
        }
    }
}

fn extract_vubs(
    lp: &LpProblem,
    is_int: &[bool],
    is_bin: &[bool],
    orig_num_rows: usize,
) -> Vec<Vec<MfVub>> {
    let mut best: BTreeMap<(usize, usize), MfVub> = BTreeMap::new();
    let mut cont_cont: Vec<Vec<(usize, f64)>> = vec![Vec::new(); lp.num_cols];
    let mut terms = Vec::new();
    for r in 0..orig_num_rows {
        let rlen = lp.row_starts[r + 1] - lp.row_starts[r];
        if !(2..=MAX_MULTI_VUB_LEN).contains(&rlen) {
            continue;
        }
        collect_merged_row(lp, r, 1.0, &mut terms);
        for (sgn, rhs) in [(1.0_f64, lp.row_rhs[r]), (-1.0_f64, -lp.row_lhs[r])] {
            if !rhs.is_finite() || rhs > 1e-9 {
                continue;
            }
            if terms.len() == 2 {
                let ((c0, a0), (c1, a1)) = (terms[0], terms[1]);
                for (xc, ax, yc, ay) in [(c0, sgn * a0, c1, sgn * a1), (c1, sgn * a1, c0, sgn * a0)]
                {
                    if ax > 1e-12 && ay < -1e-12 && !is_int[xc] {
                        let m = (-ay) / ax;
                        if is_int[yc] {
                            record_vub(lp, is_bin, &mut best, xc, yc, m);
                        } else if lp.col_lb[xc] >= LB_ZERO_TOL && lp.col_lb[yc] >= LB_ZERO_TOL {
                            cont_cont[xc].push((yc, m));
                        }
                    }
                }
            } else if terms.len() >= 3 {
                extract_multi_vub(lp, is_int, is_bin, &terms, sgn, &mut best);
            }
        }
    }
    let mut by_w: Vec<Vec<MfVub>> = vec![Vec::new(); lp.num_cols];
    for (&(xc, _), &info) in &best {
        by_w[xc].push(info);
    }
    for (xc, wlist) in cont_cont.iter().enumerate() {
        for &(wc, c1) in wlist {
            for &info in &by_w[wc] {
                record_vub(lp, is_bin, &mut best, xc, info.y_col, c1 * info.coeff);
            }
        }
    }
    let mut out: Vec<Vec<MfVub>> = vec![Vec::new(); lp.num_cols];
    for (&(xc, _), &info) in &best {
        out[xc].push(info);
    }
    for list in &mut out {
        list.sort_by(|a, b| {
            b.is_binary
                .cmp(&a.is_binary)
                .then_with(|| a.coeff.total_cmp(&b.coeff))
                .then_with(|| a.y_col.cmp(&b.y_col))
        });
        list.truncate(4);
    }
    out
}

fn collect_eq_link_graph(lp: &LpProblem, is_int: &[bool], orig_num_rows: usize) -> EqLinkGraph {
    let mut eq_inc: Vec<Vec<(usize, f64)>> = vec![Vec::new(); lp.num_cols];
    let mut terms = Vec::new();
    for r in 0..orig_num_rows {
        let (lo, hi) = (lp.row_lhs[r], lp.row_rhs[r]);
        if !lo.is_finite() || !hi.is_finite() || (hi - lo).abs() > 1e-9 {
            continue;
        }
        collect_merged_row(lp, r, 1.0, &mut terms);
        for &(j, a) in &terms {
            if !is_int[j] && !is_fixed(lp, j) && lp.col_lb[j] >= LB_ZERO_TOL && eq_inc[j].len() < 3
            {
                eq_inc[j].push((r, a));
            }
        }
    }
    let mut pair_links: LinkMap = BTreeMap::new();
    for (j, inc) in eq_inc.iter().enumerate() {
        if inc.len() != 2 {
            continue;
        }
        let ((mut r1, mut a1), (mut r2, mut a2)) = (inc[0], inc[1]);
        if r1 == r2 || (a1.abs() - a2.abs()).abs() > 1e-9 * 1.0_f64.max(a1.abs()).max(a2.abs()) {
            continue;
        }
        if r1 > r2 {
            std::mem::swap(&mut r1, &mut r2);
            std::mem::swap(&mut a1, &mut a2);
        }
        pair_links.entry((r1, r2)).or_default().push((j, a1, a2));
    }
    let mut adj: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut edge_rel: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    let mut valid: LinkMap = BTreeMap::new();
    for ((r1, r2), links) in pair_links {
        let opp_sign = links[0].1 * links[0].2 < 0.0;
        if links.iter().any(|&(_, a1, a2)| (a1 * a2 < 0.0) != opp_sign) {
            continue;
        }
        let rel = if opp_sign { 1.0 } else { -1.0 };
        valid.insert((r1, r2), links);
        edge_rel.insert((r1, r2), rel);
        edge_rel.insert((r2, r1), rel);
        adj.entry(r1).or_default().push(r2);
        adj.entry(r2).or_default().push(r1);
    }
    EqLinkGraph {
        adj,
        edge_rel,
        valid,
    }
}

fn detect_flow_chains(
    lp: &LpProblem,
    is_int: &[bool],
    vubs: &[Vec<MfVub>],
    orig_num_rows: usize,
) -> Vec<FlowChain> {
    let EqLinkGraph {
        adj,
        edge_rel,
        valid,
    } = collect_eq_link_graph(lp, is_int, orig_num_rows);
    let (mut visited, mut chains) = (BTreeSet::new(), Vec::new());
    let nodes: Vec<usize> = adj.keys().copied().collect();
    let trace = |start: usize, first: usize, vis: &mut BTreeSet<usize>| -> Vec<usize> {
        let mut path = vec![start];
        vis.insert(start);
        let (mut prev, mut curr) = (start, first);
        while !vis.contains(&curr) {
            path.push(curr);
            vis.insert(curr);
            let nbrs = &adj[&curr];
            if nbrs.len() != 2 {
                break;
            }
            let nxt = if nbrs[0] == prev { nbrs[1] } else { nbrs[0] };
            prev = curr;
            curr = nxt;
        }
        path
    };
    for pass in [1usize, 2usize] {
        for &r in &nodes {
            if visited.contains(&r) || adj[&r].len() != pass {
                continue;
            }
            let nxt = adj[&r][0];
            let path = if pass == 1 && adj[&nxt].len() > 2 {
                visited.insert(r);
                vec![r, nxt]
            } else {
                trace(r, nxt, &mut visited)
            };
            if path.len() >= 2
                && let Some(ch) = build_flow_chain(lp, &path, &valid, &edge_rel, vubs)
            {
                chains.push(ch);
            }
        }
    }
    chains
}

fn build_flow_chain(
    lp: &LpProblem,
    raw_path: &[usize],
    valid: &LinkMap,
    edge_rel: &BTreeMap<(usize, usize), f64>,
    vubs: &[Vec<MfVub>],
) -> Option<FlowChain> {
    let mut path = raw_path.to_vec();
    let mut signs = vec![1.0_f64; path.len()];
    for t in 0..(path.len() - 1) {
        signs[t + 1] = signs[t] * edge_rel[&(path[t], path[t + 1])];
    }
    if path
        .iter()
        .enumerate()
        .map(|(t, &r)| signs[t] * lp.row_rhs[r])
        .sum::<f64>()
        < -1e-9
    {
        for s in &mut signs {
            *s = -*s;
        }
    }
    let classify = |p: &[usize], sg: &[f64]| {
        let (mut fwd, mut bwd) = (
            Vec::with_capacity(p.len() - 1),
            Vec::with_capacity(p.len() - 1),
        );
        for t in 0..(p.len() - 1) {
            let (ra, rb) = (p[t], p[t + 1]);
            let key = if ra < rb { (ra, rb) } else { (rb, ra) };
            let (mut ft, mut bt) = (Vec::new(), Vec::new());
            for &(j, a1, a2) in &valid[&key] {
                let a_here = (if ra < rb { a1 } else { a2 }) * sg[t];
                if a_here < 0.0 {
                    ft.push((j, a_here.abs()));
                } else {
                    bt.push((j, a_here.abs()));
                }
            }
            fwd.push(ft);
            bwd.push(bt);
        }
        (fwd, bwd)
    };
    let (mut fwd_links, mut bwd_links) = classify(&path, &signs);
    if fwd_links.iter().all(Vec::is_empty) && bwd_links.iter().any(|b| !b.is_empty()) {
        path.reverse();
        signs.reverse();
        (fwd_links, bwd_links) = classify(&path, &signs);
    }
    let has_backlogging = bwd_links.iter().any(|b| !b.is_empty());
    let mut nonlink_pos = Vec::with_capacity(path.len());
    let mut period_rhs = Vec::with_capacity(path.len());
    let mut terms = Vec::new();
    let mut has_vub = false;
    for (t, &r) in path.iter().enumerate() {
        collect_merged_row(lp, r, signs[t], &mut terms);
        let mut pos = Vec::new();
        for &(j, ca) in &terms {
            if lp.col_lb[j] < LB_ZERO_TOL {
                return None;
            }
            has_vub |= !vubs[j].is_empty();
            let entering = (t > 0 && fwd_links[t - 1].iter().any(|&(c, _)| c == j))
                || (t + 1 < path.len() && bwd_links[t].iter().any(|&(c, _)| c == j));
            if ca > 1e-12 && !entering {
                pos.push((j, ca));
            }
        }
        nonlink_pos.push(pos);
        period_rhs.push(signs[t] * lp.row_rhs[r]);
    }
    has_vub.then_some(FlowChain {
        fwd_links,
        bwd_links,
        nonlink_pos,
        period_rhs,
        has_backlogging,
    })
}

fn detect_sn_rows(
    lp: &LpProblem,
    vubs: &[Vec<MfVub>],
    orig_num_rows: usize,
) -> (Vec<usize>, Vec<usize>) {
    let (mut leq, mut geq) = (Vec::new(), Vec::new());
    for r in 0..orig_num_rows {
        let (s, e) = (lp.row_starts[r], lp.row_starts[r + 1]);
        if !(2..=MAX_SN_ROW_LEN).contains(&(e - s)) {
            continue;
        }
        let (mut vp, mut vn) = (0usize, 0usize);
        for pos in s..e {
            if vubs[lp.row_cols[pos]].first().is_some_and(|v| v.is_binary) {
                if lp.row_vals[pos] > 0.0 {
                    vp += 1;
                } else if lp.row_vals[pos] < 0.0 {
                    vn += 1;
                }
            }
        }
        if (lp.row_rhs[r].is_finite() && vp >= 2) || (lp.row_lhs[r].is_finite() && vn >= 2) {
            leq.push(r);
        }
        if (lp.row_lhs[r].is_finite() && vp >= 2) || (lp.row_rhs[r].is_finite() && vn >= 2) {
            geq.push(r);
        }
    }
    (leq, geq)
}

/// Sorts by `(f, y)` ascending and keeps the minimum `y` per distinct `f`.
pub(super) fn dedup_min_y<T: Copy>(items: &mut Vec<(f64, f64, T)>) {
    items.sort_by(|x, y| x.0.total_cmp(&y.0).then_with(|| x.1.total_cmp(&y.1)));
    let mut w = 0usize;
    for r in 0..items.len() {
        if w > 0 && (items[r].0 - items[w - 1].0).abs() <= 1e-9 {
            if items[r].1 < items[w - 1].1 {
                items[w - 1] = items[r];
            }
        } else {
            items[w] = items[r];
            w += 1;
        }
    }
    items.truncate(w);
}

/// Right-to-left suffix-min indices in `start..items.len()` strictly below `best`.
pub(super) fn suffix_min_idx<T>(
    items: &[(f64, f64, T)],
    start: usize,
    mut best: f64,
) -> Vec<usize> {
    let mut out = Vec::new();
    for idx in (start..items.len()).rev() {
        if items[idx].1 < best - 1e-9 {
            out.push(idx);
            best = items[idx].1;
        }
    }
    out.reverse();
    out
}

/// Sorts candidate cuts by descending efficacy and appends up to `limit` cuts to `out`.
pub(super) fn push_top_cuts(mut cands: Vec<Cut>, limit: usize, out: &mut Vec<Cut>) {
    cands.sort_by(|a, b| {
        b.efficacy
            .total_cmp(&a.efficacy)
            .then_with(|| a.cols.len().cmp(&b.cols.len()))
            .then_with(|| a.rhs.total_cmp(&b.rhs))
    });
    out.extend(cands.into_iter().take(limit));
}
