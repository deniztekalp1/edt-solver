//! Exact binary conflict-graph clique cut separator over positive (`x_j`) and
//! complemented (`1 - x_j`) literals, with bounded exact/greedy clique extension
//! and maximal zero-LP lifting.

use std::cmp::Ordering;
use std::collections::BTreeSet;

use crate::cuts::Cut;
use crate::cuts::manage::{TINY_ROW_CLIQUE_THRESHOLD, clique_cap_reached};
use crate::cuts::pool::{
    CutContext, DenseAcc, collect_merged_row, emit_forced_zero_cuts, is_unfixed_bin01, lit_is_neg,
    lit_lp_val, lit_neg, lit_pos, lit_var,
};
use crate::lp::LpProblem;

const MAX_EXTRACT_ROW_LEN: usize = 1500;
const MAX_PAIRWISE_CLIQUE_LEN: usize = 48;
const MAX_ADJ_EDGES: usize = 300_000;
const MAX_CLIQUE_ENTRIES: usize = 300_000;
const MAX_BUILD_WORK: usize = 2_000_000;
const MAX_CLOSURE_DEG: usize = 16;
const MAX_CLOSURE_EDGES: usize = 40_000;
const MAX_CLOSURE_WORK: usize = 400_000;

const SEED_FRAC_MIN: f64 = 0.02;
const SEED_FRAC_MAX: f64 = 0.98;
const ACTIVE_LIT_MIN: f64 = 1e-4;
const MIN_CLIQUE_VIOL: f64 = 1e-3;
const MAX_SEEDS_PER_ROUND: usize = 200;
const MAX_SEED_NEIGHBORS: usize = 256;
const EXACT_SUBGRAPH_CAP: usize = 24;
const EXACT_BNB_NODE_LIMIT: usize = 96;
const MAX_LIFT_SCAN: usize = 256;
const MAX_CLIQUE_CUT_LEN: usize = 80;
const MAX_CLIQUE_CUTS_PER_ROUND: usize = 60;

/// Precomputed exact binary conflict graph over `2 * num_cols` literals.
#[derive(Default)]
pub(super) struct CliqueGraph {
    num_lits: usize,
    cliques: Vec<Vec<usize>>,
    lit_to_cliques: Vec<Vec<usize>>,
    adj: Vec<Vec<usize>>,
    forced_zero: Vec<usize>,
    has_conflicts: bool,
}

struct GraphBuilder<'a> {
    lp: &'a LpProblem,
    is_int: &'a [bool],
    graph: CliqueGraph,
    edge_count: usize,
    clique_entries: usize,
    work_rem: usize,
}

impl<'a> GraphBuilder<'a> {
    fn new(lp: &'a LpProblem, is_int: &'a [bool]) -> Self {
        let num_lits = lp.num_cols * 2;
        Self {
            lp,
            is_int,
            graph: CliqueGraph {
                num_lits,
                cliques: Vec::new(),
                lit_to_cliques: vec![Vec::new(); num_lits],
                adj: vec![Vec::new(); num_lits],
                forced_zero: Vec::new(),
                has_conflicts: false,
            },
            edge_count: 0,
            clique_entries: 0,
            work_rem: MAX_BUILD_WORK,
        }
    }

    #[inline]
    fn add_edge(&mut self, u: usize, v: usize) -> bool {
        if lit_var(u) == lit_var(v) || self.edge_count >= MAX_ADJ_EDGES {
            return false;
        }
        self.graph.adj[u].push(v);
        self.graph.adj[v].push(u);
        self.edge_count += 1;
        true
    }

    fn add_clique_lits(&mut self, lits: &mut Vec<usize>) {
        lits.sort_unstable();
        lits.dedup();
        if lits.len() < 2 {
            return;
        }
        if lits.len() <= MAX_PAIRWISE_CLIQUE_LEN {
            for i in 0..lits.len() {
                for j in (i + 1)..lits.len() {
                    if self.work_rem == 0 || !self.add_edge(lits[i], lits[j]) {
                        return;
                    }
                    self.work_rem -= 1;
                }
            }
            return;
        }
        if self.clique_entries + lits.len() > MAX_CLIQUE_ENTRIES || self.work_rem < lits.len() {
            return;
        }
        let cid = self.graph.cliques.len();
        for &u in lits.iter() {
            self.graph.lit_to_cliques[u].push(cid);
        }
        self.clique_entries += lits.len();
        self.work_rem -= lits.len();
        self.graph.cliques.push(std::mem::take(lits));
    }

    fn extract_row_dir(
        &mut self,
        terms: &[(usize, f64)],
        bin_buf: &mut Vec<(f64, usize)>,
        raw_rhs: f64,
    ) {
        let mut b_eff = raw_rhs;
        let mut err_scale = 1.0 + raw_rhs.abs();
        bin_buf.clear();

        for &(col, a) in terms {
            if !a.is_finite() {
                return;
            }
            if a.abs() > 1e-12 && is_unfixed_bin01(self.lp, self.is_int, col) {
                if a > 0.0 {
                    bin_buf.push((a, lit_pos(col)));
                    err_scale += a;
                } else {
                    b_eff += -a;
                    err_scale += -a;
                    bin_buf.push((-a, lit_neg(col)));
                }
            } else {
                let bound = if a > 0.0 {
                    self.lp.col_lb[col]
                } else {
                    self.lp.col_ub[col]
                };
                if !bound.is_finite() {
                    return;
                }
                let contrib = a * bound;
                b_eff -= contrib;
                err_scale += contrib.abs();
            }
        }
        if bin_buf.is_empty() || !b_eff.is_finite() {
            return;
        }
        let tol = 1e-7 * (err_scale + b_eff.abs());
        if b_eff < -tol {
            return;
        }
        bin_buf.sort_by(|lhs, rhs| rhs.0.total_cmp(&lhs.0).then_with(|| lhs.1.cmp(&rhs.1)));

        let mut start = 0usize;
        while start < bin_buf.len() && bin_buf[start].0 > b_eff + tol {
            self.graph.forced_zero.push(bin_buf[start].1);
            start += 1;
        }
        let active = &bin_buf[start..];
        if active.len() < 2 || active[0].0 + active[1].0 <= b_eff + tol {
            return;
        }
        let mut prefix_len = 2usize;
        while prefix_len < active.len()
            && active[prefix_len - 1].0 + active[prefix_len].0 > b_eff + tol
        {
            prefix_len += 1;
        }
        let mut clique_lits: Vec<usize> = active[..prefix_len].iter().map(|&(_, l)| l).collect();
        self.add_clique_lits(&mut clique_lits);

        for &(wi, li) in &active[..prefix_len] {
            if prefix_len >= active.len() || wi + active[prefix_len].0 <= b_eff + tol {
                break;
            }
            for &(wj, lj) in &active[prefix_len..] {
                if wi + wj <= b_eff + tol {
                    break;
                }
                if self.work_rem == 0 || !self.add_edge(li, lj) {
                    return;
                }
                self.work_rem -= 1;
            }
        }
    }

    fn apply_implication_closure(&mut self) {
        let mut new_edges: Vec<(usize, usize)> = Vec::new();
        let mut work_rem = MAX_CLOSURE_WORK;
        for lit in 0..self.graph.adj.len() {
            let comp = lit ^ 1;
            let (l_len, c_len) = (self.graph.adj[lit].len(), self.graph.adj[comp].len());
            if l_len == 0 || c_len == 0 || l_len > MAX_CLOSURE_DEG || c_len > MAX_CLOSURE_DEG {
                continue;
            }
            'outer: for &lhs in &self.graph.adj[comp] {
                for &rhs in &self.graph.adj[lit] {
                    if work_rem == 0 || new_edges.len() >= MAX_CLOSURE_EDGES {
                        break 'outer;
                    }
                    work_rem -= 1;
                    if lhs == rhs {
                        self.graph.forced_zero.push(lhs);
                    } else if lit_var(lhs) != lit_var(rhs)
                        && self.graph.adj[lhs].binary_search(&rhs).is_err()
                    {
                        new_edges.push(if lhs < rhs { (lhs, rhs) } else { (rhs, lhs) });
                    }
                }
            }
        }
        new_edges.sort_unstable();
        new_edges.dedup();
        for (u, v) in new_edges {
            if !self.add_edge(u, v) {
                break;
            }
        }
    }

    fn finalize(mut self) -> CliqueGraph {
        let sort_dedup = |lists: &mut [Vec<usize>]| {
            for list in lists {
                list.sort_unstable();
                list.dedup();
            }
        };
        sort_dedup(&mut self.graph.adj);
        self.apply_implication_closure();
        sort_dedup(&mut self.graph.adj);
        sort_dedup(&mut self.graph.lit_to_cliques);
        self.graph.forced_zero.sort_unstable();
        self.graph.forced_zero.dedup();
        self.graph.has_conflicts = !self.graph.forced_zero.is_empty()
            || !self.graph.cliques.is_empty()
            || self.graph.adj.iter().any(|nbrs| !nbrs.is_empty());
        self.graph
    }
}

impl CliqueGraph {
    /// Builds the exact binary conflict graph from original rows `0..orig_num_rows`.
    pub(super) fn build(lp: &LpProblem, is_int: &[bool], orig_num_rows: usize) -> Self {
        if !(0..lp.num_cols).any(|c| is_unfixed_bin01(lp, is_int, c)) {
            return Self::default();
        }
        let mut builder = GraphBuilder::new(lp, is_int);
        let init_work_rem = builder.work_rem;
        let (mut terms, mut bin_buf) = (Vec::new(), Vec::new());

        for r in 0..orig_num_rows {
            if builder.work_rem == 0 {
                break;
            }
            if !(1..=MAX_EXTRACT_ROW_LEN).contains(&(lp.row_starts[r + 1] - lp.row_starts[r])) {
                continue;
            }
            for (sign, rhs) in [(1.0, lp.row_rhs[r]), (-1.0, -lp.row_lhs[r])] {
                if rhs.is_finite() && builder.work_rem > 0 {
                    collect_merged_row(lp, r, sign, &mut terms);
                    builder.extract_row_dir(&terms, &mut bin_buf, rhs);
                }
            }
        }
        let used = init_work_rem.saturating_sub(builder.work_rem) as u64;
        crate::work::add(used.saturating_add(orig_num_rows as u64).max(1));
        builder.finalize()
    }

    #[inline]
    fn degree_hint(&self, lit: usize) -> usize {
        self.adj[lit].len() + self.lit_to_cliques[lit].len() * 8
    }

    #[inline]
    fn conflicts(&self, lhs: usize, rhs: usize) -> bool {
        if lit_var(lhs) == lit_var(rhs) {
            return false;
        }
        if self.adj[lhs].binary_search(&rhs).is_ok() {
            return true;
        }
        let (lhs_c, rhs_c) = (&self.lit_to_cliques[lhs], &self.lit_to_cliques[rhs]);
        let (mut idx_l, mut idx_r) = (0usize, 0usize);
        while idx_l < lhs_c.len() && idx_r < rhs_c.len() {
            match lhs_c[idx_l].cmp(&rhs_c[idx_r]) {
                Ordering::Equal => return true,
                Ordering::Less => idx_l += 1,
                Ordering::Greater => idx_r += 1,
            }
        }
        false
    }

    fn collect_active_neighbors(
        &self,
        seed: usize,
        primal: &[f64],
        mark: &mut [u32],
        stamp: u32,
        out: &mut Vec<(usize, f64)>,
    ) {
        out.clear();
        let seed_var = lit_var(seed);
        let push_slice = |slice: &[usize], mark: &mut [u32], out: &mut Vec<(usize, f64)>| {
            for &cand in slice {
                if out.len() >= MAX_SEED_NEIGHBORS {
                    break;
                }
                if lit_var(cand) == seed_var || mark[cand] == stamp {
                    continue;
                }
                let lv = lit_lp_val(primal, cand);
                if lv > ACTIVE_LIT_MIN {
                    mark[cand] = stamp;
                    out.push((cand, lv));
                }
            }
        };
        push_slice(&self.adj[seed], mark, out);
        for &cid in &self.lit_to_cliques[seed] {
            if out.len() >= MAX_SEED_NEIGHBORS {
                break;
            }
            push_slice(&self.cliques[cid], mark, out);
        }
        out.sort_by(|lhs, rhs| rhs.1.total_cmp(&lhs.1).then_with(|| lhs.0.cmp(&rhs.0)));
    }

    fn lift_clique(&self, clique: &mut Vec<usize>, max_len: usize) {
        if clique.len() >= max_len {
            return;
        }
        let anchor = clique
            .iter()
            .copied()
            .min_by_key(|&lit| (self.degree_hint(lit), lit))
            .unwrap_or(clique[0]);
        let mut scanned = 0usize;
        let slices = std::iter::once(self.adj[anchor].as_slice()).chain(
            self.lit_to_cliques[anchor]
                .iter()
                .map(|&cid| self.cliques[cid].as_slice()),
        );
        for slice in slices {
            for &cand in slice {
                if clique.len() >= max_len || scanned >= MAX_LIFT_SCAN {
                    return;
                }
                scanned += 1;
                let cv = lit_var(cand);
                if !clique.iter().any(|&m| lit_var(m) == cv)
                    && clique.iter().all(|&m| self.conflicts(cand, m))
                {
                    clique.push(cand);
                }
            }
        }
    }
}

struct ExactCliqueBnb {
    adj_mask: [u32; EXACT_SUBGRAPH_CAP],
    weights: [f64; EXACT_SUBGRAPH_CAP],
    best_mask: u32,
    best_w: f64,
    nodes_rem: usize,
}

impl ExactCliqueBnb {
    fn solve(graph: &CliqueGraph, seed_w: f64, nbrs: &[(usize, f64)]) -> (u32, f64) {
        let count = nbrs.len().min(EXACT_SUBGRAPH_CAP);
        let mut bnb = Self {
            adj_mask: [0u32; EXACT_SUBGRAPH_CAP],
            weights: [0.0; EXACT_SUBGRAPH_CAP],
            best_mask: 0,
            best_w: 1.0 + MIN_CLIQUE_VIOL,
            nodes_rem: EXACT_BNB_NODE_LIMIT,
        };
        for i in 0..count {
            bnb.weights[i] = nbrs[i].1;
            for j in (i + 1)..count {
                if graph.conflicts(nbrs[i].0, nbrs[j].0) {
                    bnb.adj_mask[i] |= 1u32 << j;
                    bnb.adj_mask[j] |= 1u32 << i;
                }
            }
        }
        bnb.dfs((1u32 << count) - 1, 0, seed_w);
        (bnb.best_mask, bnb.best_w)
    }

    fn dfs(&mut self, mut cand: u32, cur_mask: u32, cur_w: f64) {
        if cur_w > self.best_w {
            self.best_w = cur_w;
            self.best_mask = cur_mask;
        }
        if cand == 0 || self.nodes_rem == 0 {
            return;
        }
        let mut rem_w = 0.0_f64;
        let mut bits = cand;
        while bits != 0 {
            rem_w += self.weights[bits.trailing_zeros() as usize];
            bits &= bits - 1;
        }
        if cur_w + rem_w <= self.best_w + 1e-9 {
            return;
        }
        self.nodes_rem -= 1;
        while cand != 0 {
            if cur_w + rem_w <= self.best_w + 1e-9 || self.nodes_rem == 0 {
                break;
            }
            let idx = cand.trailing_zeros() as usize;
            let bit = 1u32 << idx;
            cand &= !bit;
            rem_w -= self.weights[idx];
            self.dfs(
                cand & self.adj_mask[idx],
                cur_mask | bit,
                cur_w + self.weights[idx],
            );
        }
    }
}

fn find_violated_clique_for_seed(
    graph: &CliqueGraph,
    seed: usize,
    seed_w: f64,
    nbrs: &[(usize, f64)],
    max_len: usize,
) -> Option<Vec<usize>> {
    let (best_mask, best_w) = ExactCliqueBnb::solve(graph, seed_w, nbrs);
    let mut clique = vec![seed];
    let (mut clique_w, tail) = if best_mask != 0 {
        let mut bits = best_mask;
        while bits != 0 {
            clique.push(nbrs[bits.trailing_zeros() as usize].0);
            bits &= bits - 1;
        }
        (best_w, &nbrs[nbrs.len().min(EXACT_SUBGRAPH_CAP)..])
    } else if nbrs.len() > EXACT_SUBGRAPH_CAP {
        (seed_w, nbrs)
    } else {
        return None;
    };
    for &(cand, w) in tail {
        if clique.len() >= max_len {
            break;
        }
        if clique.iter().all(|&m| graph.conflicts(m, cand)) {
            clique.push(cand);
            clique_w += w;
        }
    }
    (clique.len() >= 2 && clique_w > 1.0 + MIN_CLIQUE_VIOL).then_some(clique)
}

fn emit_clique_cut(ctx: &CutContext<'_>, clique: &[usize], cut_acc: &mut DenseAcc) -> Option<Cut> {
    cut_acc.clear();
    let mut rhs = 1.0_f64;
    for &lit in clique {
        if lit_is_neg(lit) {
            cut_acc.add(lit_var(lit), -1.0);
            rhs -= 1.0;
        } else {
            cut_acc.add(lit_var(lit), 1.0);
        }
    }
    ctx.finalize_cut(cut_acc, rhs)
}

/// Separates violated binary clique inequalities `sum_{l in C} l <= 1` from `graph`.
pub(super) fn separate_clique_cuts(ctx: &CutContext<'_>, graph: &CliqueGraph, out: &mut Vec<Cut>) {
    let active_cuts = ctx.lp.num_rows.saturating_sub(ctx.orig_num_rows);
    if !graph.has_conflicts || clique_cap_reached(ctx.orig_num_rows, active_cuts) {
        return;
    }
    let round_cap = if ctx.orig_num_rows <= TINY_ROW_CLIQUE_THRESHOLD {
        let rem = ctx
            .orig_num_rows
            .saturating_mul(2)
            .saturating_sub(active_cuts);
        MAX_CLIQUE_CUTS_PER_ROUND
            .min(ctx.orig_num_rows.max(24))
            .min(rem)
    } else {
        MAX_CLIQUE_CUTS_PER_ROUND
    };
    if round_cap == 0 {
        return;
    }
    let mut cut_acc = DenseAcc::new(ctx.lp.num_cols);
    let mut emitted = emit_forced_zero_cuts(ctx, &graph.forced_zero, round_cap, &mut cut_acc, out);

    let mut seeds: Vec<(usize, f64, usize)> = (0..graph.num_lits)
        .filter_map(|lit| {
            let deg = graph.degree_hint(lit);
            let val = lit_lp_val(ctx.primal, lit);
            (deg > 0 && val > SEED_FRAC_MIN && val < SEED_FRAC_MAX).then_some((lit, val, deg))
        })
        .collect();
    if seeds.is_empty() {
        crate::work::add(graph.num_lits.max(1) as u64);
        return;
    }
    seeds.sort_by(|lhs, rhs| {
        rhs.1
            .total_cmp(&lhs.1)
            .then_with(|| rhs.2.cmp(&lhs.2))
            .then_with(|| lhs.0.cmp(&rhs.0))
    });
    seeds.truncate(MAX_SEEDS_PER_ROUND);

    let max_len = ctx.max_cut_nnz.min(MAX_CLIQUE_CUT_LEN);
    let (mut mark, mut stamp) = (vec![0u32; graph.num_lits], 0u32);
    let (mut nbrs, mut seen) = (Vec::new(), BTreeSet::new());
    let mut work = graph.num_lits as u64;

    for (seed, seed_w, _) in seeds {
        if emitted >= round_cap {
            break;
        }
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            mark.fill(0);
            stamp = 1;
        }
        graph.collect_active_neighbors(seed, ctx.primal, &mut mark, stamp, &mut nbrs);
        work = work.saturating_add(nbrs.len() as u64 + 1);
        if nbrs.is_empty()
            || seed_w + nbrs.iter().map(|&(_, w)| w).sum::<f64>() <= 1.0 + MIN_CLIQUE_VIOL
        {
            continue;
        }
        let Some(mut clique) = find_violated_clique_for_seed(graph, seed, seed_w, &nbrs, max_len)
        else {
            continue;
        };
        graph.lift_clique(&mut clique, max_len);
        work = work.saturating_add((clique.len() * 4) as u64);
        clique.sort_unstable();
        if seen.insert(clique.clone())
            && let Some(cut) = emit_clique_cut(ctx, &clique, &mut cut_acc)
        {
            out.push(cut);
            emitted += 1;
        }
    }
    crate::work::add(work.max(1));
}
