//! Zero-Half ({0, 1/2}-CG) cut separator over 1-row, 2-row, shortest odd-cycle,
//! and sparse GF(2) tight-row combinations.

use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap};

use crate::cuts::Cut;
use crate::cuts::pool::{CutContext, DenseAcc};
use crate::cuts::sep_kernel::{StampSet, is_eq_row, row_sides};

const MAX_ZH_SCAN_ENTRIES: usize = 400_000;
const MAX_ZH_ROWS: usize = 24_000;
const MAX_ZH_ROW_LEN: usize = 64;
const MAX_ODD_CYCLE_ADJ: usize = 48;
const MAX_ODD_CYCLE_SOURCES: usize = 256;
const MAX_ODD_CYCLE_HOPS: u8 = 7;
const MAX_ODD_CYCLE_POPS_PER_SRC: usize = 256;
const MAX_ODD_CYCLE_TOTAL_POPS: usize = 32_000;
const MAX_ODD_CYCLE_CUTS: usize = 240;
const MAX_ODD_CYCLE_COST: u32 = 950_000;
const GF2_MAX_ROWS: usize = 384;
const GF2_MAX_COLS: usize = 256;
const GF2_MAX_COMB: usize = 10;
const GF2_MAX_CUTS: usize = 60;

/// Pure-integer `<=` row candidate for Zero-Half (`{0, 1/2}`-CG) cut separation.
struct ZhRow {
    orig_row: usize,
    is_negated: bool,
    cols: Vec<usize>,
    coeffs: Vec<i64>,
    rhs: i64,
    slack: f64,
    eff_weight: f64,
    odd_cols: Vec<usize>,
    frac_odd_cols: Vec<usize>,
    shifted_rhs_odd: bool,
}

struct ZhEmitter<'a> {
    ctx: &'a CutContext<'a>,
    zh_rows: &'a [ZhRow],
    best_bound: &'a [Option<(bool, i64, f64)>],
    cut_acc: DenseAcc,
    int_vals: Vec<i64>,
    int_seen: StampSet,
    int_idx: Vec<usize>,
}

impl<'a> ZhEmitter<'a> {
    fn new(
        ctx: &'a CutContext<'a>,
        zh_rows: &'a [ZhRow],
        best_bound: &'a [Option<(bool, i64, f64)>],
    ) -> Self {
        let n = ctx.lp.num_cols;
        Self {
            ctx,
            zh_rows,
            best_bound,
            cut_acc: DenseAcc::new(n),
            int_vals: vec![0; n],
            int_seen: StampSet::new(n),
            int_idx: Vec::new(),
        }
    }

    fn emit(&mut self, row_ids: &[usize], out_cuts: &mut Vec<Cut>) -> bool {
        self.int_seen.clear();
        self.int_idx.clear();
        let mut sum_rhs = 0i64;
        for &rid in row_ids {
            let row = &self.zh_rows[rid];
            let Some(next_rhs) = sum_rhs.checked_add(row.rhs) else {
                return false;
            };
            sum_rhs = next_rhs;
            for (&c, &a) in row.cols.iter().zip(row.coeffs.iter()) {
                if self.int_seen.insert(c) {
                    self.int_vals[c] = a;
                    self.int_idx.push(c);
                } else {
                    let Some(next_a) = self.int_vals[c].checked_add(a) else {
                        return false;
                    };
                    self.int_vals[c] = next_a;
                }
            }
        }
        if sum_rhs.abs() > 1_000_000_000 {
            return false;
        }

        let mut shifted_rhs = sum_rhs;
        for &c in &self.int_idx {
            let a = self.int_vals[c];
            if a == 0 {
                continue;
            }
            let Some((_, b_int, _)) = self.best_bound[c] else {
                return false;
            };
            let Some(prod) = a.checked_mul(b_int) else {
                return false;
            };
            let Some(next_s) = shifted_rhs.checked_sub(prod) else {
                return false;
            };
            shifted_rhs = next_s;
        }
        if shifted_rhs.rem_euclid(2) == 0 {
            return false;
        }

        let mut rhs_x = shifted_rhs.div_euclid(2) as f64;
        self.cut_acc.clear();
        for &c in &self.int_idx {
            let a = self.int_vals[c];
            if a == 0 {
                continue;
            }
            let Some((use_ub, b_int, _)) = self.best_bound[c] else {
                return false;
            };
            let coeff = if use_ub {
                -(-a).div_euclid(2)
            } else {
                a.div_euclid(2)
            };
            rhs_x += (coeff as f64) * (b_int as f64);
            if coeff != 0 {
                self.cut_acc.add(c, coeff as f64);
            }
        }

        if let Some(cut) = self.ctx.finalize_cut(&self.cut_acc, rhs_x) {
            out_cuts.push(cut);
            true
        } else {
            false
        }
    }
}

/// Separates Zero-Half (`{0, 1/2}`-CG) cuts from 1-row, 2-row, shortest odd-cycle,
/// and sparse GF(2) tight-row combinations.
pub(super) fn separate_zero_half_cuts(ctx: &CutContext<'_>, out: &mut Vec<Cut>) {
    let best_bound = compute_best_int_bounds(ctx);
    let zh_rows = collect_zh_rows(ctx, &best_bound);
    crate::work::add((ctx.lp.num_cols + ctx.orig_num_rows + zh_rows.len() * 8).max(1) as u64);
    if zh_rows.is_empty() {
        return;
    }

    let mut emitter = ZhEmitter::new(ctx, &zh_rows, &best_bound);

    for (rid, row) in zh_rows.iter().enumerate() {
        if row.shifted_rhs_odd {
            let odd_dist: f64 = row
                .odd_cols
                .iter()
                .filter_map(|&c| best_bound[c].map(|(_, _, d)| d))
                .sum();
            if row.slack + odd_dist < 0.98 {
                emitter.emit(&[rid], out);
            }
        }
    }

    separate_zh_pairs(ctx.lp.num_cols, &zh_rows, &best_bound, &mut emitter, out);
    separate_zh_odd_cycles(ctx, &zh_rows, &best_bound, &mut emitter, out);
    separate_zh_gf2(ctx, &zh_rows, &best_bound, &mut emitter, out);
}

#[inline]
fn int_bound_cand(b: f64, x: f64, is_ub: bool) -> Option<(bool, i64, f64)> {
    (b.is_finite() && (b - b.round()).abs() <= 1e-9 && b.abs() <= 1e9).then(|| {
        let d = if is_ub { b - x } else { x - b }.max(0.0);
        (is_ub, b.round() as i64, d)
    })
}

fn compute_best_int_bounds(ctx: &CutContext<'_>) -> Vec<Option<(bool, i64, f64)>> {
    let lp = ctx.lp;
    (0..lp.num_cols)
        .map(|j| {
            if !ctx.is_int[j] {
                return None;
            }
            let x = ctx.primal[j];
            match (
                int_bound_cand(lp.col_lb[j], x, false),
                int_bound_cand(lp.col_ub[j], x, true),
            ) {
                (Some(lo), Some(hi)) => Some(if lo.2 <= hi.2 { lo } else { hi }),
                (lo, hi) => lo.or(hi),
            }
        })
        .collect()
}

fn collect_zh_rows(ctx: &CutContext<'_>, best_bound: &[Option<(bool, i64, f64)>]) -> Vec<ZhRow> {
    let lp = ctx.lp;
    let mut zh_rows = Vec::new();
    let mut entries_scanned = 0usize;
    for r in 0..ctx.orig_num_rows {
        let (start, end) = (lp.row_starts[r], lp.row_starts[r + 1]);
        let len = end - start;
        if !ctx.row_is_int_slack[r] || len == 0 || len > MAX_ZH_ROW_LEN {
            continue;
        }
        entries_scanned = entries_scanned.saturating_add(len);
        if entries_scanned > MAX_ZH_SCAN_ENTRIES {
            break;
        }
        let mut act = 0.0_f64;
        if (start..end).any(|pos| {
            let (c, a) = (lp.row_cols[pos], lp.row_vals[pos]);
            act += a * ctx.primal[c];
            best_bound[c].is_none() || a.abs() > 1e7
        }) {
            continue;
        }

        for (dir, sign, raw_rhs) in row_sides(lp, r) {
            if !raw_rhs.is_finite() || raw_rhs.abs() > 1e9 {
                continue;
            }
            let slack = (raw_rhs - sign * act).max(0.0);
            if slack > 0.85 {
                continue;
            }
            let rhs_int = (raw_rhs + 1e-7).floor() as i64;
            let (mut cols, mut coeffs, mut odd_cols, mut frac_odd_cols) = (
                Vec::with_capacity(len),
                Vec::with_capacity(len),
                Vec::new(),
                Vec::new(),
            );
            let mut parity = rhs_int.rem_euclid(2) as u8;
            let mut at_bound_odd_dist = 0.0_f64;

            for pos in start..end {
                let c = lp.row_cols[pos];
                let a_i = (sign * lp.row_vals[pos]).round() as i64;
                if a_i == 0 {
                    continue;
                }
                cols.push(c);
                coeffs.push(a_i);
                if a_i.rem_euclid(2) == 1 {
                    odd_cols.push(c);
                    if let Some((_, b_int, d)) = best_bound[c] {
                        if b_int.rem_euclid(2) == 1 {
                            parity ^= 1;
                        }
                        if d > 1e-4 {
                            frac_odd_cols.push(c);
                        } else {
                            at_bound_odd_dist += d;
                        }
                    }
                }
            }
            let eff_weight = slack + at_bound_odd_dist;
            if cols.is_empty() || eff_weight >= 0.96 {
                continue;
            }
            zh_rows.push(ZhRow {
                orig_row: r,
                is_negated: dir == 1,
                cols,
                coeffs,
                rhs: rhs_int,
                slack,
                eff_weight,
                odd_cols,
                frac_odd_cols,
                shifted_rhs_odd: parity == 1,
            });
            if zh_rows.len() >= MAX_ZH_ROWS {
                return zh_rows;
            }
        }
    }
    zh_rows
}

fn separate_zh_pairs(
    num_cols: usize,
    zh_rows: &[ZhRow],
    best_bound: &[Option<(bool, i64, f64)>],
    emitter: &mut ZhEmitter<'_>,
    out: &mut Vec<Cut>,
) {
    let mut col_to_odd_rows: Vec<Vec<usize>> = vec![Vec::new(); num_cols];
    for (rid, row) in zh_rows.iter().enumerate() {
        for &c in &row.frac_odd_cols {
            if let Some((_, _, d)) = best_bound[c]
                && d > 1e-3
                && col_to_odd_rows[c].len() < 16
            {
                col_to_odd_rows[c].push(rid);
            }
        }
    }

    let mut pairs_checked = 0usize;
    for rows_for_col in &col_to_odd_rows {
        for i in 0..rows_for_col.len() {
            let r1 = rows_for_col[i];
            for &r2 in &rows_for_col[i + 1..] {
                if zh_rows[r1].shifted_rhs_odd == zh_rows[r2].shifted_rhs_odd
                    || zh_rows[r1].eff_weight + zh_rows[r2].eff_weight >= 0.95
                {
                    continue;
                }
                emitter.emit(&[r1, r2], out);
                pairs_checked += 1;
                if pairs_checked >= 1_200 {
                    return;
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct ParityEdge {
    to: usize,
    parity: u8,
    cost: u32,
    rid: usize,
}

fn build_odd_cycle_graph(
    ctx: &CutContext<'_>,
    zh_rows: &[ZhRow],
) -> (Vec<usize>, Vec<Vec<ParityEdge>>, Option<usize>) {
    let lp = ctx.lp;
    let n = lp.num_cols;
    let mut col_to_node = vec![usize::MAX; n];
    let mut node_to_col = Vec::new();
    let mut raw_edges: Vec<(usize, usize, u8, u32, usize)> = Vec::new();
    let mut has_terminal = false;

    for (rid, row) in zh_rows.iter().enumerate() {
        if row.eff_weight >= 0.95
            || (is_eq_row(lp, row.orig_row) && row.is_negated)
            || !(1..=2).contains(&row.frac_odd_cols.len())
        {
            continue;
        }
        let cost = (row.eff_weight.clamp(0.0, 1.0) * 1_000_000.0).round() as u32;
        if cost >= MAX_ODD_CYCLE_COST {
            continue;
        }
        let mut get_node = |c: usize| -> usize {
            if col_to_node[c] == usize::MAX {
                let id = node_to_col.len();
                col_to_node[c] = id;
                node_to_col.push(c);
                id
            } else {
                col_to_node[c]
            }
        };
        let par = u8::from(row.shifted_rhs_odd);
        if row.frac_odd_cols.len() == 2 {
            let u = get_node(row.frac_odd_cols[0]);
            let v = get_node(row.frac_odd_cols[1]);
            if u != v {
                raw_edges.push((u, v, par, cost, rid));
            }
        } else {
            let u = get_node(row.frac_odd_cols[0]);
            has_terminal = true;
            raw_edges.push((u, usize::MAX, par, cost, rid));
        }
    }

    if raw_edges.len() < 2 {
        return (Vec::new(), Vec::new(), None);
    }

    let term_node = has_terminal.then_some(node_to_col.len());
    let num_nodes = node_to_col.len() + usize::from(has_terminal);
    let mut adj: Vec<Vec<ParityEdge>> = vec![Vec::new(); num_nodes];
    for (u, raw_v, parity, cost, rid) in raw_edges {
        let v = if raw_v == usize::MAX {
            term_node.unwrap_or(0)
        } else {
            raw_v
        };
        adj[u].push(ParityEdge {
            to: v,
            parity,
            cost,
            rid,
        });
        adj[v].push(ParityEdge {
            to: u,
            parity,
            cost,
            rid,
        });
    }
    for edges in &mut adj {
        edges.sort_unstable_by(|a, b| {
            a.cost
                .cmp(&b.cost)
                .then_with(|| b.parity.cmp(&a.parity))
                .then_with(|| a.to.cmp(&b.to))
                .then_with(|| a.rid.cmp(&b.rid))
        });
        edges.truncate(MAX_ODD_CYCLE_ADJ);
    }
    (node_to_col, adj, term_node)
}

struct OddCycleSearch {
    dist: Vec<u32>,
    parent_state: Vec<usize>,
    parent_rid: Vec<usize>,
    stamp: Vec<u32>,
    cur_stamp: u32,
    heap: BinaryHeap<Reverse<(u32, u8, usize)>>,
}

impl OddCycleSearch {
    fn new(num_nodes: usize) -> Self {
        let num_states = num_nodes * 2;
        Self {
            dist: vec![u32::MAX; num_states],
            parent_state: vec![usize::MAX; num_states],
            parent_rid: vec![usize::MAX; num_states],
            stamp: vec![0u32; num_states],
            cur_stamp: 0,
            heap: BinaryHeap::new(),
        }
    }

    fn find_cycle(
        &mut self,
        adj: &[Vec<ParityEdge>],
        src: usize,
        total_pops: &mut usize,
    ) -> Option<Vec<usize>> {
        self.cur_stamp = self.cur_stamp.wrapping_add(1);
        if self.cur_stamp == 0 {
            self.stamp.fill(0);
            self.cur_stamp = 1;
        }
        let stamp_id = self.cur_stamp;
        self.heap.clear();
        let (start, target) = (src * 2, src * 2 + 1);
        self.stamp[start] = stamp_id;
        self.dist[start] = 0;
        self.parent_state[start] = usize::MAX;
        self.parent_rid[start] = usize::MAX;
        self.heap.push(Reverse((0, 0, start)));

        let mut src_pops = 0usize;
        let mut found = false;
        while let Some(Reverse((cost, hops, st))) = self.heap.pop() {
            if self.stamp[st] != stamp_id || cost != self.dist[st] {
                continue;
            }
            if st == target {
                found = true;
                break;
            }
            src_pops += 1;
            *total_pops += 1;
            if src_pops >= MAX_ODD_CYCLE_POPS_PER_SRC || *total_pops >= MAX_ODD_CYCLE_TOTAL_POPS {
                break;
            }
            if hops >= MAX_ODD_CYCLE_HOPS {
                continue;
            }
            let (u, par, prev_rid) = (st >> 1, (st & 1) as u8, self.parent_rid[st]);
            for &edge in &adj[u] {
                if edge.rid == prev_rid {
                    continue;
                }
                let next_cost = cost.saturating_add(edge.cost);
                if next_cost >= MAX_ODD_CYCLE_COST {
                    continue;
                }
                let nst = edge.to * 2 + usize::from(par ^ edge.parity);
                let prev_best = if self.stamp[nst] == stamp_id {
                    self.dist[nst]
                } else {
                    u32::MAX
                };
                if next_cost < prev_best {
                    self.stamp[nst] = stamp_id;
                    self.dist[nst] = next_cost;
                    self.parent_state[nst] = st;
                    self.parent_rid[nst] = edge.rid;
                    self.heap.push(Reverse((next_cost, hops + 1, nst)));
                }
            }
        }
        found.then(|| self.reconstruct_reduced_cycle(start, target))?
    }

    fn reconstruct_reduced_cycle(&self, start: usize, target: usize) -> Option<Vec<usize>> {
        let mut rids = Vec::new();
        let mut cur = target;
        while cur != start && cur != usize::MAX {
            let rid = self.parent_rid[cur];
            if rid == usize::MAX {
                return None;
            }
            rids.push(rid);
            cur = self.parent_state[cur];
        }
        rids.sort_unstable();
        let mut reduced = Vec::with_capacity(rids.len());
        let mut i = 0usize;
        while i < rids.len() {
            if i + 1 < rids.len() && rids[i] == rids[i + 1] {
                i += 2;
            } else {
                reduced.push(rids[i]);
                i += 1;
            }
        }
        (2..=usize::from(MAX_ODD_CYCLE_HOPS))
            .contains(&reduced.len())
            .then_some(reduced)
    }
}

fn separate_zh_odd_cycles(
    ctx: &CutContext<'_>,
    zh_rows: &[ZhRow],
    best_bound: &[Option<(bool, i64, f64)>],
    emitter: &mut ZhEmitter<'_>,
    out: &mut Vec<Cut>,
) {
    let (node_to_col, adj, term_node) = build_odd_cycle_graph(ctx, zh_rows);
    let num_nodes = adj.len();
    if num_nodes < 2 {
        return;
    }

    let mut sources: Vec<usize> = (0..num_nodes).filter(|&u| adj[u].len() >= 2).collect();
    sources.sort_by(|&a, &b| {
        (term_node == Some(b))
            .cmp(&(term_node == Some(a)))
            .then_with(|| adj[b].len().cmp(&adj[a].len()))
            .then_with(|| {
                let da = node_to_col
                    .get(a)
                    .and_then(|&c| best_bound[c].map(|(_, _, d)| d))
                    .unwrap_or(1.0);
                let db = node_to_col
                    .get(b)
                    .and_then(|&c| best_bound[c].map(|(_, _, d)| d))
                    .unwrap_or(1.0);
                db.total_cmp(&da)
            })
            .then_with(|| a.cmp(&b))
    });
    sources.truncate(MAX_ODD_CYCLE_SOURCES);

    let mut search = OddCycleSearch::new(num_nodes);
    let mut seen_cycles: BTreeSet<Vec<usize>> = BTreeSet::new();
    let (mut total_pops, mut cuts_emitted) = (0usize, 0usize);

    for &src in &sources {
        if total_pops >= MAX_ODD_CYCLE_TOTAL_POPS || cuts_emitted >= MAX_ODD_CYCLE_CUTS {
            break;
        }
        if let Some(reduced) = search.find_cycle(&adj, src, &mut total_pops)
            && seen_cycles.insert(reduced.clone())
            && emitter.emit(&reduced, out)
        {
            cuts_emitted += 1;
        }
    }
    crate::work::add((num_nodes + total_pops * 4).max(1) as u64);
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Bits256([u64; 4]);

impl Bits256 {
    #[inline]
    fn toggle(&mut self, bit: usize) {
        self.0[bit >> 6] ^= 1u64 << (bit & 63);
    }

    #[inline]
    fn get(&self, bit: usize) -> bool {
        (self.0[bit >> 6] & (1u64 << (bit & 63))) != 0
    }

    #[inline]
    fn xor_assign(&mut self, other: Self) {
        for (a, b) in self.0.iter_mut().zip(other.0.iter()) {
            *a ^= *b;
        }
    }

    #[inline]
    fn is_zero(&self) -> bool {
        self.0 == [0; 4]
    }
}

fn separate_zh_gf2(
    ctx: &CutContext<'_>,
    zh_rows: &[ZhRow],
    best_bound: &[Option<(bool, i64, f64)>],
    emitter: &mut ZhEmitter<'_>,
    out: &mut Vec<Cut>,
) {
    let (lp, n) = (ctx.lp, ctx.lp.num_cols);
    let mut tight_ids: Vec<usize> = zh_rows
        .iter()
        .enumerate()
        .filter(|(_, r)| {
            r.eff_weight <= 1e-3
                && !r.frac_odd_cols.is_empty()
                && r.frac_odd_cols.len() <= 16
                && !(is_eq_row(lp, r.orig_row) && r.is_negated)
        })
        .map(|(id, _)| id)
        .collect();
    if tight_ids.len() < 3 {
        return;
    }
    tight_ids.sort_by(|&a, &b| {
        zh_rows[a]
            .eff_weight
            .total_cmp(&zh_rows[b].eff_weight)
            .then_with(|| {
                zh_rows[a]
                    .frac_odd_cols
                    .len()
                    .cmp(&zh_rows[b].frac_odd_cols.len())
            })
            .then_with(|| zh_rows[a].orig_row.cmp(&zh_rows[b].orig_row))
    });
    tight_ids.truncate(GF2_MAX_ROWS);

    let mut frac_cols: Vec<(usize, f64)> = Vec::new();
    let mut col_seen = vec![false; n];
    for &rid in &tight_ids {
        for &c in &zh_rows[rid].frac_odd_cols {
            if !col_seen[c]
                && let Some((_, _, d)) = best_bound[c]
                && d > 1e-4
            {
                col_seen[c] = true;
                frac_cols.push((c, d));
            }
        }
    }
    frac_cols.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    frac_cols.truncate(GF2_MAX_COLS);
    if frac_cols.is_empty() {
        return;
    }

    let mut col_to_bit = vec![usize::MAX; n];
    for (bit, &(c, _)) in frac_cols.iter().enumerate() {
        col_to_bit[c] = bit;
    }

    let mut basis_rows: Vec<(Bits256, bool, Vec<usize>)> = tight_ids
        .iter()
        .filter(|&&rid| {
            zh_rows[rid]
                .frac_odd_cols
                .iter()
                .all(|&c| col_to_bit[c] < GF2_MAX_COLS)
        })
        .map(|&rid| {
            let mut bits = Bits256::default();
            for &c in &zh_rows[rid].frac_odd_cols {
                bits.toggle(col_to_bit[c]);
            }
            (bits, zh_rows[rid].shifted_rhs_odd, vec![rid])
        })
        .collect();
    if basis_rows.len() < 3 {
        return;
    }

    let mut pivot_row = 0usize;
    for bit in 0..frac_cols.len() {
        let Some(p) = (pivot_row..basis_rows.len()).find(|&r| basis_rows[r].0.get(bit)) else {
            continue;
        };
        basis_rows.swap(pivot_row, p);
        let (p_bits, p_par, p_src) = basis_rows[pivot_row].clone();

        for (r, row) in basis_rows.iter_mut().enumerate() {
            if r == pivot_row || !row.0.get(bit) || row.2.len() + p_src.len() > GF2_MAX_COMB {
                continue;
            }
            row.0.xor_assign(p_bits);
            row.1 ^= p_par;
            for &s in &p_src {
                if let Some(pos) = row.2.iter().position(|&x| x == s) {
                    row.2.swap_remove(pos);
                } else {
                    row.2.push(s);
                }
            }
        }
        pivot_row += 1;
    }

    for row in basis_rows
        .iter()
        .filter(|row| row.0.is_zero() && row.1 && (2..=GF2_MAX_COMB).contains(&row.2.len()))
        .take(GF2_MAX_CUTS)
    {
        emitter.emit(&row.2, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::lp::LpProblem;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    #[test]
    fn odd_cycle_zero_half_separates_large_crossing_triangle_and_preserves_all_vertices() {
        // 3 crossing vars c0,c1,c2 (at 0.0) + 3 ordering vars o0,o1,o2 (at 0.5)
        // embedded after 1,600 slack rows so legacy 1500-row cap would miss them.
        let mut vars = Vec::new();
        for k in 0..3 {
            vars.push(Variable {
                name: format!("c{k}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 1.0,
            });
        }
        for k in 0..3 {
            vars.push(Variable {
                name: format!("o{k}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 0.0,
            });
        }
        let mut rows = Vec::new();
        for k in 0..1_600 {
            rows.push(ConstraintRow {
                name: format!("pad{k}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            });
        }
        // Triangle of crossing inequalities:
        // c0 + o0 + o1 >= 1, c1 + o1 + o2 >= 1, c2 + o2 + o0 >= 1
        for (k, (a, b)) in [(3u32, 4u32), (4, 5), (5, 3)].into_iter().enumerate() {
            rows.push(ConstraintRow {
                name: format!("tri{k}"),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(k as u32), ColIdx(a), ColIdx(b)],
                vals: vec![1.0, 1.0, 1.0],
            });
        }
        let prob = MipProblem::new(
            "odd_cycle_crossing".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let primal = [0.0, 0.0, 0.0, 0.5, 0.5, 0.5];
        let is_int = [true; 6];
        let row_is_int_slack = vec![true; lp.num_rows];
        let ctx = CutContext {
            lp: &lp,
            primal: &primal,
            is_int: &is_int,
            is_bin: &is_int,
            row_is_int_slack: &row_is_int_slack,
            vubs: &[None; 6],
            vlbs: &[None; 6],
            orig_num_rows: lp.num_rows,
            max_cut_nnz: 6,
        };

        let mut cuts = Vec::new();
        separate_zero_half_cuts(&ctx, &mut cuts);
        assert!(
            !cuts.is_empty(),
            "expected violated odd-cycle 0-1/2 cut beyond row 1500"
        );

        for cut in &cuts {
            let lp_lhs: f64 = cut
                .cols
                .iter()
                .zip(&cut.vals)
                .map(|(&c, &v)| v * primal[c])
                .sum();
            assert!(lp_lhs > cut.rhs + 1e-4, "cut not violated at LP");
            for mask in 0u32..64 {
                let x: [f64; 6] = std::array::from_fn(|j| f64::from((mask >> j) & 1));
                let feas = x[0] + x[3] + x[4] >= 1.0 - 1e-9
                    && x[1] + x[4] + x[5] >= 1.0 - 1e-9
                    && x[2] + x[5] + x[3] >= 1.0 - 1e-9;
                if !feas {
                    continue;
                }
                let lhs: f64 = cut
                    .cols
                    .iter()
                    .zip(&cut.vals)
                    .map(|(&c, &v)| v * x[c])
                    .sum();
                assert!(
                    lhs <= cut.rhs + 1e-7,
                    "odd-cycle 0-1/2 cut violated feasible point {x:?}: lhs={lhs} rhs={}",
                    cut.rhs
                );
            }
        }
    }

    fn eval_cut(cut: &Cut, x: &[f64]) -> f64 {
        cut.cols
            .iter()
            .zip(&cut.vals)
            .map(|(&c, &v)| v * x[c])
            .sum()
    }

    #[test]
    fn gf2_256_zero_half_separates_three_odd_col_system_and_preserves_all_vertices() {
        let vars: Vec<Variable> = (0..6)
            .map(|k| Variable {
                name: format!("x{k}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -1.0,
            })
            .collect();
        let specs = [
            ([0u32, 1, 2], 2.0),
            ([0, 3, 4], 2.0),
            ([1, 3, 5], 2.0),
            ([2, 4, 5], 1.0),
        ];
        let rows: Vec<ConstraintRow> = specs
            .iter()
            .enumerate()
            .map(|(k, &(cs, rhs))| ConstraintRow {
                name: format!("r{k}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs,
                cols: cs.into_iter().map(ColIdx).collect(),
                vals: vec![1.0; 3],
            })
            .collect();
        let prob = MipProblem::new(
            "gf2_4row".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let primal = [
            5.0 / 6.0,
            5.0 / 6.0,
            1.0 / 3.0,
            5.0 / 6.0,
            1.0 / 3.0,
            1.0 / 3.0,
        ];
        let (is_int, row_is_int_slack) = ([true; 6], vec![true; 4]);
        let ctx = CutContext {
            lp: &lp,
            primal: &primal,
            is_int: &is_int,
            is_bin: &is_int,
            row_is_int_slack: &row_is_int_slack,
            vubs: &[None; 6],
            vlbs: &[None; 6],
            orig_num_rows: 4,
            max_cut_nnz: 6,
        };
        let mut cuts = Vec::new();
        separate_zero_half_cuts(&ctx, &mut cuts);
        assert!(!cuts.is_empty(), "expected 4-row GF(2) zero-half cut");
        for cut in &cuts {
            assert!(eval_cut(cut, &primal) > cut.rhs + 1e-4);
            for mask in 0u32..64 {
                let x: [f64; 6] = std::array::from_fn(|j| f64::from((mask >> j) & 1));
                let feas = specs.iter().all(|&(cs, rhs)| {
                    x[cs[0] as usize] + x[cs[1] as usize] + x[cs[2] as usize] <= rhs + 1e-9
                });
                if feas {
                    assert!(eval_cut(cut, &x) <= cut.rhs + 1e-7);
                }
            }
        }
    }

    #[test]
    fn odd_cycle_crossing_mip_solves_optimally_with_debug_solution_paranoia() {
        use crate::paranoia::DebugSolution;
        use crate::solve::{SolveConfig, solve_mip};
        use crate::stats::SolveStatus;

        let mut vars = Vec::new();
        for k in 0..3 {
            vars.push(Variable {
                name: format!("c{k}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 1.0,
            });
        }
        for k in 0..3 {
            vars.push(Variable {
                name: format!("o{k}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 0.0,
            });
        }
        let rows: Vec<ConstraintRow> = [(3u32, 4u32), (4, 5), (5, 3)]
            .into_iter()
            .enumerate()
            .flat_map(|(k, (a, b))| {
                [
                    ConstraintRow {
                        name: format!("ge{k}"),
                        sense: RowSense::Ge,
                        lhs: 1.0,
                        rhs: f64::INFINITY,
                        cols: vec![ColIdx(k as u32), ColIdx(a), ColIdx(b)],
                        vals: vec![1.0, 1.0, 1.0],
                    },
                    ConstraintRow {
                        name: format!("le{k}"),
                        sense: RowSense::Le,
                        lhs: f64::NEG_INFINITY,
                        rhs: 1.0,
                        cols: vec![ColIdx(k as u32), ColIdx(a), ColIdx(b)],
                        vals: vec![-1.0, 1.0, 1.0],
                    },
                ]
            })
            .collect();
        let prob = MipProblem::new(
            "odd_cycle_paranoia".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        // Any 0/1 assignment to (o0,o1,o2) has at least one equal pair -> optimal sum(c) = 1.
        // Witness: c=[1,0,0], o=[0,0,1] satisfies all 6 constraints with obj=1.
        let dbg = DebugSolution::new(vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0], 1e-6);
        let cfg = SolveConfig {
            debug_solution: Some(dbg),
            ..SolveConfig::default()
        };
        let out = solve_mip(&prob, &cfg);
        assert_eq!(out.stats.status, SolveStatus::Optimal);
        assert!(
            out.stats
                .primal_bound
                .is_some_and(|v| (v - 1.0).abs() <= 1e-6)
        );
    }
}
