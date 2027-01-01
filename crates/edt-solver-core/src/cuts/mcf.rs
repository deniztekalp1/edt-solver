use crate::cuts::Cut;
use crate::cuts::VubInfo;
use crate::cuts::pool::{CutContext, DenseAcc, collect_merged_row};
use crate::lp::LpProblem;

const MAX_SEEDS: usize = 96;
const MAX_CUTSET_NODES: usize = 16;
const MAX_MCF_CUTS_PER_ROUND: usize = 48;
const MAX_SAVED_CUTSETS: usize = 48;
const MAX_DIVISORS: usize = 8;

#[derive(Clone, Copy)]
enum SingleUb {
    Vub(usize, f64, f64),
    Bundle(usize, f64, f64),
    Const(f64),
}

struct SavedCutSet {
    comp: usize,
    rows: Vec<(usize, f64)>,
    shared_bundles: Vec<usize>,
}

struct McfWs {
    row_acc: DenseAcc,
    int_acc: DenseAcc,
    cut_acc: DenseAcc,
    covered: Vec<bool>,
    cuts_added: usize,
}

impl McfWs {
    fn new(n: usize) -> Self {
        Self {
            row_acc: DenseAcc::new(n),
            int_acc: DenseAcc::new(n),
            cut_acc: DenseAcc::new(n),
            covered: vec![false; n],
            cuts_added: 0,
        }
    }
}

pub(super) fn separate_mcf_cuts(ctx: &CutContext<'_>, graph: &McfGraph, out: &mut Vec<Cut>) {
    if graph.is_empty() {
        return;
    }
    let mut seeds: Vec<(usize, f64)> = graph
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(u, n)| (n.demand.abs() > 1e-6).then_some((u, n.demand.abs())))
        .collect();
    if seeds.is_empty() {
        crate::work::add(graph.nodes.len().max(1) as u64);
        return;
    }
    seeds.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    seeds.truncate(MAX_SEEDS);

    let mut ws = McfWs::new(ctx.lp.num_cols);
    let mut in_set = vec![false; graph.nodes.len()];
    let mut saved: Vec<SavedCutSet> = Vec::new();
    let mut comp_cnt = vec![0usize; graph.nodes.len()];

    for &(seed_u, _) in &seeds {
        if ws.cuts_added >= MAX_MCF_CUTS_PER_ROUND {
            break;
        }
        explore_seed(
            ctx,
            graph,
            seed_u,
            &mut in_set,
            &mut ws,
            (&mut saved, &mut comp_cnt),
            out,
        );
    }
    if ws.cuts_added < MAX_MCF_CUTS_PER_ROUND && saved.len() >= 2 {
        separate_multi_commodity(ctx, graph, &saved, &mut ws, out);
    }
    crate::work::add((graph.nodes.len() + seeds.len() * 16 + saved.len() * 8).max(1) as u64);
}

fn explore_seed(
    ctx: &CutContext<'_>,
    graph: &McfGraph,
    seed_u: usize,
    in_set: &mut [bool],
    ws: &mut McfWs,
    saved_state: (&mut Vec<SavedCutSet>, &mut [usize]),
    out: &mut Vec<Cut>,
) {
    let (saved, comp_cnt) = saved_state;
    let s0 = if graph.nodes[seed_u].demand > 0.0 {
        1.0
    } else {
        -1.0
    };
    let mut members = vec![(seed_u, s0)];
    let mut signed_rows = vec![(graph.nodes[seed_u].row, s0)];
    let mut shared = Vec::new();
    let mut net_demand = s0 * graph.nodes[seed_u].demand;
    let comp = graph.nodes[seed_u].comp;
    in_set[seed_u] = true;

    for step in 0..MAX_CUTSET_NODES {
        if ws.cuts_added >= MAX_MCF_CUTS_PER_ROUND {
            break;
        }
        if net_demand.abs() > 1e-6 {
            let flip = if net_demand > 0.0 { 1.0 } else { -1.0 };
            let oriented: Vec<(usize, f64)> =
                signed_rows.iter().map(|&(r, s)| (r, s * flip)).collect();
            shared.clear();
            try_emit_cutset(ctx, graph, &oriented, ws, &mut shared, out);
            if !shared.is_empty() && saved.len() < MAX_SAVED_CUTSETS && comp_cnt[comp] < 2 {
                saved.push(SavedCutSet {
                    comp,
                    rows: oriented,
                    shared_bundles: shared.clone(),
                });
                comp_cnt[comp] += 1;
            }
        }
        if step + 1 >= MAX_CUTSET_NODES {
            break;
        }
        let mut best_next: Option<(usize, f64, f64)> = None;
        for &(u, su) in &members {
            for &e in &graph.adj[u] {
                if in_set[e.neighbor] {
                    continue;
                }
                let score = ctx.primal[e.flow_col].abs();
                if best_next.is_none_or(|(bn, _, bs)| {
                    score > bs + 1e-9 || ((score - bs).abs() <= 1e-9 && e.neighbor < bn)
                }) {
                    best_next = Some((e.neighbor, su * e.rel_sign, score));
                }
            }
        }
        let Some((nu, ns, _)) = best_next else { break };
        in_set[nu] = true;
        members.push((nu, ns));
        signed_rows.push((graph.nodes[nu].row, ns));
        net_demand += ns * graph.nodes[nu].demand;
    }
    for &(u, _) in &members {
        in_set[u] = false;
    }
}

fn separate_multi_commodity(
    ctx: &CutContext<'_>,
    graph: &McfGraph,
    saved: &[SavedCutSet],
    ws: &mut McfWs,
    out: &mut Vec<Cut>,
) {
    let mut bundle_users: Vec<Vec<usize>> = vec![Vec::new(); graph.bundles.len()];
    for (sid, cs) in saved.iter().enumerate() {
        for &bid in &cs.shared_bundles {
            bundle_users[bid].push(sid);
        }
    }
    let mut dummy = Vec::new();
    let mut seen_rows = vec![false; ctx.orig_num_rows];
    for users in &bundle_users {
        if ws.cuts_added >= MAX_MCF_CUTS_PER_ROUND || users.len() < 2 {
            continue;
        }
        let (mut combined, mut comps) = (Vec::new(), Vec::new());
        for &sid in users {
            let cs = &saved[sid];
            if comps.contains(&cs.comp) || cs.rows.iter().any(|&(r, _)| seen_rows[r]) {
                continue;
            }
            for &(r, s) in &cs.rows {
                seen_rows[r] = true;
                combined.push((r, s));
            }
            comps.push(cs.comp);
            if comps.len() >= 4 {
                break;
            }
        }
        if comps.len() >= 2 {
            try_emit_cutset(ctx, graph, &combined, ws, &mut dummy, out);
        }
        for &(r, _) in &combined {
            seen_rows[r] = false;
        }
    }
}

fn try_emit_cutset(
    ctx: &CutContext<'_>,
    graph: &McfGraph,
    signed_rows: &[(usize, f64)],
    ws: &mut McfWs,
    shared_out: &mut Vec<usize>,
    out: &mut Vec<Cut>,
) {
    let lp = ctx.lp;
    ws.row_acc.clear();
    let mut rhs_lb = 0.0_f64;
    for &(r, sign) in signed_rows {
        let b = if sign > 0.0 {
            lp.row_lhs[r]
        } else {
            -lp.row_rhs[r]
        };
        if !b.is_finite() {
            return;
        }
        rhs_lb += b;
        for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
            ws.row_acc.add(lp.row_cols[pos], sign * lp.row_vals[pos]);
        }
    }
    ws.int_acc.clear();
    let mut pos_cont = Vec::new();
    for &c in &ws.row_acc.idx {
        let v = ws.row_acc.vals[c];
        if v == 0.0 {
            continue;
        }
        if v < 0.0 {
            if !lp.col_lb[c].is_finite() {
                return;
            }
            rhs_lb -= v * lp.col_lb[c];
        } else if ctx.is_int[c] {
            if !lp.col_lb[c].is_finite() {
                return;
            }
            ws.int_acc.add(c, v);
        } else {
            pos_cont.push((c, v));
        }
    }
    if bound_positive_flows(ctx, graph, &pos_cont, ws, &mut rhs_lb, shared_out) {
        emit_rounded_cuts(ctx, ws, rhs_lb, out);
    }
}

fn bound_positive_flows(
    ctx: &CutContext<'_>,
    graph: &McfGraph,
    pos_cont: &[(usize, f64)],
    ws: &mut McfWs,
    rhs_lb: &mut f64,
    shared_out: &mut Vec<usize>,
) -> bool {
    for &(c, _) in pos_cont {
        for &bid in &graph.col_to_bundles[c] {
            if graph.bundles[bid].flows.len() >= 2 {
                shared_out.push(bid);
            }
        }
    }
    shared_out.sort_unstable();
    shared_out.dedup();

    for &bid in shared_out.iter() {
        let b = &graph.bundles[bid];
        let matched: Vec<(usize, f64, f64)> = b
            .flows
            .iter()
            .filter_map(|&(fc, w)| {
                (!ws.covered[fc])
                    .then(|| pos_cont.iter().find(|&&(pc, _)| pc == fc))
                    .flatten()
                    .map(|&(_, coeff)| (fc, coeff, w))
            })
            .collect();
        if matched.len() < 2 {
            continue;
        }
        let Some((lambda, const_part, lp_ub)) = eval_bundle_ub(ctx, b, &matched) else {
            continue;
        };
        let indiv_ub: f64 = matched
            .iter()
            .map(|&(fc, coeff, _)| {
                find_best_single_ub(ctx, graph, fc, coeff).map_or(f64::INFINITY, |(_, u)| u)
            })
            .sum();
        if lp_ub <= indiv_ub + 1e-9 {
            for &(fc, _, _) in &matched {
                ws.covered[fc] = true;
            }
            *rhs_lb -= const_part;
            for &(cap_col, u) in &b.caps {
                ws.int_acc.add(cap_col, lambda * u);
            }
        }
    }

    let mut ok = true;
    for &(c, coeff) in pos_cont {
        if ws.covered[c] {
            continue;
        }
        match find_best_single_ub(ctx, graph, c, coeff) {
            Some((SingleUb::Vub(bin, u, cst), _)) => {
                ws.int_acc.add(bin, u);
                *rhs_lb -= cst;
            }
            Some((SingleUb::Bundle(bid, lambda, cst), _)) => {
                *rhs_lb -= cst;
                for &(cap_col, u) in &graph.bundles[bid].caps {
                    ws.int_acc.add(cap_col, lambda * u);
                }
            }
            Some((SingleUb::Const(cst), _)) => *rhs_lb -= cst,
            None => {
                ok = false;
                break;
            }
        }
    }
    for &(c, _) in pos_cont {
        ws.covered[c] = false;
    }
    ok && rhs_lb.is_finite()
}

fn eval_bundle_ub(
    ctx: &CutContext<'_>,
    bundle: &CapBundle,
    matched: &[(usize, f64, f64)],
) -> Option<(f64, f64, f64)> {
    let lp = ctx.lp;
    let lambda = matched
        .iter()
        .map(|&(_, c, w)| c / w)
        .fold(0.0_f64, f64::max);
    if !lambda.is_finite() || lambda <= 1e-12 {
        return None;
    }
    let mut const_part = lambda * bundle.rhs;
    for &(fc, w) in &bundle.flows {
        let lb = lp.col_lb[fc];
        if !lb.is_finite() {
            return None;
        }
        let c_in = matched
            .iter()
            .find(|&&(mc, _, _)| mc == fc)
            .map_or(0.0, |&(_, c, _)| c);
        const_part -= (lambda * w - c_in).max(0.0) * lb;
    }
    let mut lp_ub = const_part;
    for &(cap_col, u) in &bundle.caps {
        if !ctx.is_int[cap_col] || !lp.col_lb[cap_col].is_finite() {
            return None;
        }
        lp_ub += lambda * u * ctx.primal[cap_col];
    }
    (const_part.is_finite() && lp_ub.is_finite()).then_some((lambda, const_part, lp_ub))
}

fn find_best_single_ub(
    ctx: &CutContext<'_>,
    graph: &McfGraph,
    col: usize,
    coeff: f64,
) -> Option<(SingleUb, f64)> {
    let lp = ctx.lp;
    let mut best: Option<(SingleUb, f64)> = None;
    if let Some(vub) = ctx.vubs[col]
        && lp.col_lb[vub.bin_col].is_finite()
    {
        let ub = coeff * (vub.coeff * ctx.primal[vub.bin_col] + vub.const_ub);
        if ub.is_finite() {
            best = Some((
                SingleUb::Vub(vub.bin_col, coeff * vub.coeff, coeff * vub.const_ub),
                ub,
            ));
        }
    }
    for &bid in &graph.col_to_bundles[col] {
        let b = &graph.bundles[bid];
        if let Some(&(_, w)) = b.flows.iter().find(|&&(fc, _)| fc == col)
            && let Some((lambda, cst, ub)) = eval_bundle_ub(ctx, b, &[(col, coeff, w)])
            && best.is_none_or(|(_, cur)| ub < cur - 1e-9)
        {
            best = Some((SingleUb::Bundle(bid, lambda, cst), ub));
        }
    }
    if lp.col_ub[col].is_finite() {
        let ub = coeff * lp.col_ub[col];
        if best.is_none_or(|(_, cur)| ub < cur - 1e-9) {
            best = Some((SingleUb::Const(ub), ub));
        }
    }
    best
}

fn emit_rounded_cuts(ctx: &CutContext<'_>, ws: &mut McfWs, rhs_lb: f64, out: &mut Vec<Cut>) {
    let lp = ctx.lp;
    let mut terms = Vec::with_capacity(ws.int_acc.idx.len());
    let mut d_prime = rhs_lb;
    for &m in &ws.int_acc.idx {
        let u = ws.int_acc.vals[m];
        if u <= 1e-12 {
            if u < -1e-12 {
                return;
            }
            continue;
        }
        if !lp.col_lb[m].is_finite() {
            return;
        }
        let lb_int = (lp.col_lb[m] - 1e-7).ceil();
        d_prime -= u * lb_int;
        terms.push((m, u, lb_int));
    }
    let d_safe = d_prime - 1e-7 * (1.0 + d_prime.abs());
    if terms.is_empty() || !d_safe.is_finite() || d_safe <= 1e-5 {
        return;
    }

    let (mut capped, mut divisors, mut capped_lp, mut max_u) = (
        Vec::with_capacity(terms.len()),
        Vec::new(),
        0.0_f64,
        0.0_f64,
    );
    for &(m, u, lb_int) in &terms {
        let u_cap = u.min(d_safe);
        let z_lp = (ctx.primal[m] - lb_int).max(0.0);
        capped_lp += u_cap * z_lp;
        capped.push((m, u_cap, lb_int));
        max_u = max_u.max(u_cap);
        if z_lp > 1e-4 && u_cap > 1e-7 {
            divisors.push(u_cap);
        }
    }
    if d_safe - capped_lp > 1e-5 && ws.cuts_added < MAX_MCF_CUTS_PER_ROUND {
        ws.cut_acc.clear();
        let mut rhs_le = -d_safe;
        for &(m, u_cap, lb_int) in &capped {
            ws.cut_acc.add(m, -u_cap);
            rhs_le -= u_cap * lb_int;
        }
        if let Some(cut) = ctx.finalize_cut(&ws.cut_acc, rhs_le) {
            out.push(cut);
            ws.cuts_added += 1;
        }
    }

    if max_u > 1e-7 {
        divisors.push(max_u);
    }
    divisors.sort_by(f64::total_cmp);
    divisors.dedup_by(|a, b| (*a - *b).abs() <= 1e-6 * a.abs().max(b.abs()).max(1.0));
    divisors.truncate(MAX_DIVISORS);

    for delta in divisors {
        if ws.cuts_added >= MAX_MCF_CUTS_PER_ROUND {
            break;
        }
        let b = d_safe / delta;
        let b_fl = b.floor();
        let f0 = b - b_fl;
        if !b.is_finite() || b > 1e8 || !(1e-3..=(1.0 - 1e-3)).contains(&f0) {
            continue;
        }
        let b_ceil = b_fl + 1.0;
        ws.cut_acc.clear();
        let (mut rhs_le, mut lhs_z) = (-b_ceil, 0.0_f64);
        for &(m, u_cap, lb_int) in &capped {
            let a = u_cap / delta;
            let a_safe = a + 1e-11 * (1.0 + a);
            let a_fl = a_safe.floor();
            let coeff = a_fl + (a_safe - a_fl).min(f0) / f0;
            if coeff > 1e-12 {
                ws.cut_acc.add(m, -coeff);
                rhs_le -= coeff * lb_int;
                lhs_z += coeff * (ctx.primal[m] - lb_int);
            }
        }
        if b_ceil - lhs_z > 1e-5
            && let Some(cut) = ctx.finalize_cut(&ws.cut_acc, rhs_le)
        {
            out.push(cut);
            ws.cuts_added += 1;
        }
    }
}

const MAX_ROW_LEN: usize = 128;
const MAX_BUNDLES: usize = 8_000;
const MAX_BUNDLES_PER_COL: usize = 4;
const MAX_FLOW_NODES: usize = 4_000;

pub(super) struct CapBundle {
    pub(super) flows: Vec<(usize, f64)>,
    pub(super) caps: Vec<(usize, f64)>,
    pub(super) rhs: f64,
}

pub(super) struct FlowNode {
    pub(super) row: usize,
    pub(super) demand: f64,
    pub(super) comp: usize,
}

#[derive(Clone, Copy)]
pub(super) struct FlowEdge {
    pub(super) neighbor: usize,
    pub(super) flow_col: usize,
    pub(super) rel_sign: f64,
}

#[derive(Clone, Copy)]
enum FlowOcc {
    None,
    One(usize, f64),
    Two((usize, f64), (usize, f64)),
    Many,
}

#[derive(Default)]
pub(super) struct McfGraph {
    pub(super) nodes: Vec<FlowNode>,
    pub(super) adj: Vec<Vec<FlowEdge>>,
    pub(super) bundles: Vec<CapBundle>,
    pub(super) col_to_bundles: Vec<Vec<usize>>,
}

impl McfGraph {
    pub(super) fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub(super) fn build(
        lp: &LpProblem,
        is_int: &[bool],
        vubs: &[Option<VubInfo>],
        orig_num_rows: usize,
    ) -> Self {
        if is_int.iter().all(|&b| b) {
            return Self::default();
        }
        let mut terms = Vec::new();
        let cand_rows = collect_candidate_flow_rows(lp, is_int, orig_num_rows, &mut terms);
        if cand_rows.is_empty() || !cand_rows.iter().any(|&(_, d)| d.abs() > 1e-6) {
            return Self::default();
        }
        let mut g = Self {
            nodes: Vec::new(),
            adj: Vec::new(),
            bundles: Vec::new(),
            col_to_bundles: vec![Vec::new(); lp.num_cols],
        };
        extract_cap_bundles(lp, is_int, orig_num_rows, &mut terms, &mut g);
        filter_flow_nodes(lp, is_int, vubs, &cand_rows, &mut terms, &mut g);
        if g.nodes.is_empty() || !g.nodes.iter().any(|n| n.demand.abs() > 1e-6) {
            return Self::default();
        }
        build_flow_adjacency(lp, is_int, &mut terms, &mut g);
        assign_components(&mut g);
        crate::work::add((orig_num_rows + lp.num_cols + lp.row_vals.len()).max(1) as u64);
        g
    }
}

fn extract_cap_bundles(
    lp: &LpProblem,
    is_int: &[bool],
    orig_num_rows: usize,
    terms: &mut Vec<(usize, f64)>,
    g: &mut McfGraph,
) {
    for r in 0..orig_num_rows {
        if g.bundles.len() >= MAX_BUNDLES {
            break;
        }
        let len = lp.row_starts[r + 1] - lp.row_starts[r];
        if !(2..=MAX_ROW_LEN).contains(&len) {
            continue;
        }
        for (sign, rhs) in [(1.0, lp.row_rhs[r]), (-1.0, -lp.row_lhs[r])] {
            if !rhs.is_finite() || rhs.abs() > 1e9 || g.bundles.len() >= MAX_BUNDLES {
                continue;
            }
            collect_merged_row(lp, r, sign, terms);
            let (mut flows, mut caps, mut ok) = (Vec::new(), Vec::new(), terms.len() >= 2);
            for &(c, v) in terms.iter() {
                if !v.is_finite() || !lp.col_lb[c].is_finite() {
                    ok = false;
                    break;
                }
                if !is_int[c] && v > 1e-9 {
                    flows.push((c, v));
                } else if is_int[c] && v < -1e-9 {
                    caps.push((c, -v));
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok || flows.is_empty() || caps.is_empty() {
                continue;
            }
            let bid = g.bundles.len();
            for &(c, _) in &flows {
                if g.col_to_bundles[c].len() < MAX_BUNDLES_PER_COL {
                    g.col_to_bundles[c].push(bid);
                }
            }
            g.bundles.push(CapBundle { flows, caps, rhs });
        }
    }
}

fn collect_candidate_flow_rows(
    lp: &LpProblem,
    is_int: &[bool],
    orig_num_rows: usize,
    terms: &mut Vec<(usize, f64)>,
) -> Vec<(usize, f64)> {
    let mut cand = Vec::new();
    for r in 0..orig_num_rows {
        let is_eq = lp.row_lhs[r].is_finite()
            && lp.row_rhs[r].is_finite()
            && (lp.row_rhs[r] - lp.row_lhs[r]).abs() <= 1e-9;
        let len = lp.row_starts[r + 1] - lp.row_starts[r];
        if !is_eq || !(2..=MAX_ROW_LEN).contains(&len) {
            continue;
        }
        let demand = f64::midpoint(lp.row_lhs[r], lp.row_rhs[r]);
        if !demand.is_finite() || demand.abs() > 1e9 {
            continue;
        }
        collect_merged_row(lp, r, 1.0, terms);
        let (mut cont_cnt, mut ok) = (0usize, terms.len() >= 2);
        for &(c, v) in terms.iter() {
            if !v.is_finite() || !lp.col_lb[c].is_finite() {
                ok = false;
                break;
            }
            if !is_int[c] {
                if (v.abs() - 1.0).abs() > 1e-9 {
                    ok = false;
                    break;
                }
                cont_cnt += 1;
            }
        }
        if ok && cont_cnt >= 2 {
            cand.push((r, demand));
        }
    }
    cand
}

fn filter_flow_nodes(
    lp: &LpProblem,
    is_int: &[bool],
    vubs: &[Option<VubInfo>],
    cand_rows: &[(usize, f64)],
    terms: &mut Vec<(usize, f64)>,
    g: &mut McfGraph,
) {
    for &(r, demand) in cand_rows {
        if g.nodes.len() >= MAX_FLOW_NODES {
            break;
        }
        collect_merged_row(lp, r, 1.0, terms);
        let has_cap = terms
            .iter()
            .any(|&(c, _)| !is_int[c] && (!g.col_to_bundles[c].is_empty() || vubs[c].is_some()));
        if has_cap {
            g.nodes.push(FlowNode {
                row: r,
                demand,
                comp: 0,
            });
        }
    }
}

fn build_flow_adjacency(
    lp: &LpProblem,
    is_int: &[bool],
    terms: &mut Vec<(usize, f64)>,
    g: &mut McfGraph,
) {
    let mut occ = vec![FlowOcc::None; lp.num_cols];
    for (u, node) in g.nodes.iter().enumerate() {
        collect_merged_row(lp, node.row, 1.0, terms);
        for &(c, v) in terms.iter() {
            if is_int[c] {
                continue;
            }
            let s = if v > 0.0 { 1.0 } else { -1.0 };
            occ[c] = match occ[c] {
                FlowOcc::None => FlowOcc::One(u, s),
                FlowOcc::One(u0, s0) => FlowOcc::Two((u0, s0), (u, s)),
                FlowOcc::Two(..) | FlowOcc::Many => FlowOcc::Many,
            };
        }
    }
    g.adj = vec![Vec::new(); g.nodes.len()];
    for (c, &state) in occ.iter().enumerate() {
        if let FlowOcc::Two((u, su), (v, sv)) = state
            && u != v
        {
            let rel_sign = -su * sv;
            g.adj[u].push(FlowEdge {
                neighbor: v,
                flow_col: c,
                rel_sign,
            });
            g.adj[v].push(FlowEdge {
                neighbor: u,
                flow_col: c,
                rel_sign,
            });
        }
    }
}

fn assign_components(g: &mut McfGraph) {
    let mut visited = vec![false; g.nodes.len()];
    let mut queue = Vec::with_capacity(64);
    let mut comp_id = 0usize;
    for start in 0..g.nodes.len() {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        queue.clear();
        queue.push(start);
        let mut head = 0usize;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            g.nodes[u].comp = comp_id;
            for &e in &g.adj[u] {
                if !visited[e.neighbor] {
                    visited[e.neighbor] = true;
                    queue.push(e.neighbor);
                }
            }
        }
        comp_id += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuts::pool::{detect_integer_slack_rows, detect_vubs};
    use crate::index::ColIdx;
    use crate::lp::{LpConfig, LpProblem, LpStatus, solve_lp};
    use crate::paranoia::DebugSolution;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    fn var(name: &str, vt: VarType, lb: f64, ub: f64, obj: f64) -> Variable {
        Variable {
            name: name.to_string(),
            var_type: vt,
            lb,
            ub,
            obj,
        }
    }

    fn eq_row(name: &str, rhs: f64, cols: &[u32], vals: &[f64]) -> ConstraintRow {
        ConstraintRow {
            name: name.to_string(),
            sense: RowSense::Eq,
            lhs: rhs,
            rhs,
            cols: cols.iter().copied().map(ColIdx).collect(),
            vals: vals.to_vec(),
        }
    }

    fn le_row(name: &str, rhs: f64, cols: &[u32], vals: &[f64]) -> ConstraintRow {
        ConstraintRow {
            name: name.to_string(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs,
            cols: cols.iter().copied().map(ColIdx).collect(),
            vals: vals.to_vec(),
        }
    }

    #[test]
    fn mcf_separates_valid_network_cutset_without_cutting_integer_optimum() {
        let prob = MipProblem::new(
            "mcf_network".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                var("f01", VarType::Continuous, 0.0, 5.0, 0.0),
                var("f02", VarType::Continuous, 0.0, 5.0, 0.0),
                var("f13", VarType::Continuous, 0.0, 5.0, 0.0),
                var("f23", VarType::Continuous, 0.0, 5.0, 0.0),
                var("y01", VarType::Binary, 0.0, 1.0, 10.0),
                var("y02", VarType::Binary, 0.0, 1.0, 12.0),
                var("y13", VarType::Binary, 0.0, 1.0, 10.0),
                var("y23", VarType::Binary, 0.0, 1.0, 12.0),
            ],
            vec![
                eq_row("n0", 7.0, &[0, 1], &[1.0, 1.0]),
                eq_row("n1", 0.0, &[0, 2], &[-1.0, 1.0]),
                eq_row("n2", 0.0, &[1, 3], &[-1.0, 1.0]),
                eq_row("n3", -7.0, &[2, 3], &[-1.0, -1.0]),
                le_row("c01", 0.0, &[0, 4], &[1.0, -5.0]),
                le_row("c02", 0.0, &[1, 5], &[1.0, -5.0]),
                le_row("c13", 0.0, &[2, 6], &[1.0, -5.0]),
                le_row("c23", 0.0, &[3, 7], &[1.0, -5.0]),
            ],
        );

        let lp = LpProblem::from_mip(&prob, None, None);
        let sol = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!(sol.obj_value < 35.0);

        let is_int = [false, false, false, false, true, true, true, true];
        let is_bin = is_int;
        let row_is_int = detect_integer_slack_rows(&lp, &is_int);
        let vubs = detect_vubs(&prob, &lp);
        let graph = McfGraph::build(&lp, &is_int, &vubs, lp.num_rows);
        assert!(!graph.is_empty());

        let ctx = CutContext {
            lp: &lp,
            primal: &sol.primal,
            is_int: &is_int,
            is_bin: &is_bin,
            row_is_int_slack: &row_is_int,
            vubs: &vubs,
            vlbs: &[],
            orig_num_rows: lp.num_rows,
            max_cut_nnz: 60,
        };
        let mut cuts = Vec::new();
        separate_mcf_cuts(&ctx, &graph, &mut cuts);
        assert!(!cuts.is_empty(), "expected violated MCF cut-set cuts");

        let dbg = DebugSolution::new(vec![5.0, 2.0, 5.0, 2.0, 1.0, 1.0, 1.0, 1.0], 1e-6);
        for cut in &cuts {
            let orig_cols: Vec<ColIdx> = cut.cols.iter().map(|&c| ColIdx(c as u32)).collect();
            dbg.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "mcf_unit_test");
        }
    }

    #[test]
    fn mcf_separates_multi_commodity_shared_bundle_cutset() {
        let prob = MipProblem::new(
            "mcf_two_commodities".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                var("f1a", VarType::Continuous, 0.0, 5.0, 0.0),
                var("f1b", VarType::Continuous, 0.0, 5.0, 0.0),
                var("f2a", VarType::Continuous, 0.0, 5.0, 0.0),
                var("f2b", VarType::Continuous, 0.0, 5.0, 0.0),
                var("ya", VarType::Binary, 0.0, 1.0, 10.0),
                var("yb", VarType::Binary, 0.0, 1.0, 15.0),
            ],
            vec![
                ConstraintRow {
                    name: "c1_s".into(),
                    sense: RowSense::Eq,
                    lhs: 3.0,
                    rhs: 3.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "c1_t".into(),
                    sense: RowSense::Eq,
                    lhs: -3.0,
                    rhs: -3.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![-1.0, -1.0],
                },
                ConstraintRow {
                    name: "c2_s".into(),
                    sense: RowSense::Eq,
                    lhs: 4.0,
                    rhs: 4.0,
                    cols: vec![ColIdx(2), ColIdx(3)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "c2_t".into(),
                    sense: RowSense::Eq,
                    lhs: -4.0,
                    rhs: -4.0,
                    cols: vec![ColIdx(2), ColIdx(3)],
                    vals: vec![-1.0, -1.0],
                },
                ConstraintRow {
                    name: "cap_a".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(0), ColIdx(2), ColIdx(4)],
                    vals: vec![1.0, 1.0, -5.0],
                },
                ConstraintRow {
                    name: "cap_b".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(1), ColIdx(3), ColIdx(5)],
                    vals: vec![1.0, 1.0, -5.0],
                },
            ],
        );

        let lp = LpProblem::from_mip(&prob, None, None);
        let sol = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!(sol.obj_value < 20.0);

        let is_int = [false, false, false, false, true, true];
        let is_bin = is_int;
        let row_is_int = detect_integer_slack_rows(&lp, &is_int);
        let vubs = detect_vubs(&prob, &lp);
        let graph = McfGraph::build(&lp, &is_int, &vubs, lp.num_rows);
        assert!(!graph.is_empty());

        let ctx = CutContext {
            lp: &lp,
            primal: &sol.primal,
            is_int: &is_int,
            is_bin: &is_bin,
            row_is_int_slack: &row_is_int,
            vubs: &vubs,
            vlbs: &[],
            orig_num_rows: lp.num_rows,
            max_cut_nnz: 60,
        };
        let mut cuts = Vec::new();
        separate_mcf_cuts(&ctx, &graph, &mut cuts);
        assert!(
            !cuts.is_empty(),
            "expected multi-commodity shared-bundle cutset cut"
        );

        let dbg = DebugSolution::new(vec![3.0, 0.0, 2.0, 2.0, 1.0, 1.0], 1e-6);
        for cut in &cuts {
            let orig_cols: Vec<ColIdx> = cut.cols.iter().map(|&c| ColIdx(c as u32)).collect();
            dbg.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "mcf_two_comm_test");
        }
    }

    #[test]
    fn fast_exits_empty_on_non_network_models() {
        let pure_ip = MipProblem::new(
            "pure_ip".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 1.0,
                },
                Variable {
                    name: "x1".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 1.0,
                },
            ],
            vec![ConstraintRow {
                name: "eq".into(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            }],
        );
        let lp_ip = LpProblem::from_mip(&pure_ip, None, None);
        let is_int_ip = [true, true];
        let vubs_ip = detect_vubs(&pure_ip, &lp_ip);
        let g_ip = McfGraph::build(&lp_ip, &is_int_ip, &vubs_ip, lp_ip.num_rows);
        assert!(g_ip.is_empty());
        assert!(g_ip.bundles.is_empty());
        assert_eq!(g_ip.col_to_bundles.len(), 0);

        let ineq_mip = MipProblem::new(
            "ineq_mip".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "f0".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 5.0,
                    obj: 0.0,
                },
                Variable {
                    name: "f1".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 5.0,
                    obj: 0.0,
                },
                Variable {
                    name: "y".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 5.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "cap".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                    vals: vec![1.0, 1.0, -5.0],
                },
                ConstraintRow {
                    name: "dem".into(),
                    sense: RowSense::Ge,
                    lhs: 3.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
            ],
        );
        let lp_ineq = LpProblem::from_mip(&ineq_mip, None, None);
        let is_int_ineq = [false, false, true];
        let vubs_ineq = detect_vubs(&ineq_mip, &lp_ineq);
        let g_ineq = McfGraph::build(&lp_ineq, &is_int_ineq, &vubs_ineq, lp_ineq.num_rows);
        assert!(g_ineq.is_empty());
        assert!(g_ineq.bundles.is_empty());
        assert_eq!(g_ineq.col_to_bundles.len(), 0);
    }
}
