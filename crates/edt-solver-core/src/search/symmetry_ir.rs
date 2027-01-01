use crate::search::symmetry_model::{SymmetryModel, VerifiedInvolution};
use crate::search::symmetry_verify::verify_permutation;
use std::collections::{BTreeSet, VecDeque};

const MAX_IR_NODES: usize = 30_000;
const MAX_IR_OPS: u64 = 10_000_000;
const MAX_IR_DEPTH: usize = 48;
const MAX_IR_GENS: usize = 48;
const MAX_BT_NODES_PER_CAND: usize = 64;

#[derive(Debug, Clone)]
pub(super) struct VerifiedPerm {
    col_moves: Vec<(u32, u32)>,
    row_moves: Vec<(u32, u32)>,
}

impl VerifiedPerm {
    fn try_new(
        model: &SymmetryModel,
        mut col_moves: Vec<(u32, u32)>,
        mut row_moves: Vec<(u32, u32)>,
    ) -> Option<Self> {
        col_moves.retain(|&(u, v)| u != v);
        row_moves.retain(|&(r1, r2)| r1 != r2);
        col_moves.sort_unstable();
        row_moves.sort_unstable();
        verify_permutation(model, &col_moves, &row_moves).then_some(Self {
            col_moves,
            row_moves,
        })
    }

    #[inline]
    pub(super) fn col_moves(&self) -> &[(u32, u32)] {
        &self.col_moves
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn row_moves(&self) -> &[(u32, u32)] {
        &self.row_moves
    }

    #[inline]
    fn lookup_move(moves: &[(u32, u32)], x: u32) -> u32 {
        moves
            .binary_search_by_key(&x, |&(k, _)| k)
            .map_or(x, |idx| moves[idx].1)
    }

    #[inline]
    pub(super) fn image_col(&self, c: u32) -> u32 {
        Self::lookup_move(&self.col_moves, c)
    }

    #[inline]
    fn image_row(&self, r: u32) -> u32 {
        Self::lookup_move(&self.row_moves, r)
    }

    pub(super) fn from_involution(inv: &VerifiedInvolution) -> Self {
        let expand = |pairs: &[(u32, u32)]| {
            let mut v = Vec::with_capacity(pairs.len() * 2);
            for &(a, b) in pairs {
                v.push((a, b));
                v.push((b, a));
            }
            v.sort_unstable();
            v
        };
        Self {
            col_moves: expand(&inv.col_pairs),
            row_moves: expand(&inv.row_pairs),
        }
    }

    pub(super) fn compose_cols(a: &[(u32, u32)], b: &[(u32, u32)]) -> Vec<(u32, u32)> {
        let mut dom: Vec<u32> = a.iter().chain(b.iter()).map(|&(u, _)| u).collect();
        dom.sort_unstable();
        dom.dedup();
        dom.into_iter()
            .filter_map(|x| {
                let y = Self::lookup_move(a, Self::lookup_move(b, x));
                (y != x).then_some((x, y))
            })
            .collect()
    }

    pub(super) fn invert_cols(a: &[(u32, u32)]) -> Vec<(u32, u32)> {
        let mut inv: Vec<(u32, u32)> = a.iter().map(|&(u, v)| (v, u)).collect();
        inv.sort_unstable();
        inv
    }
}

#[inline]
const fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RefineOutcome {
    Traced(u64),
    BudgetExhausted,
}

#[derive(Clone)]
struct Partition {
    num_cols: usize,
    order: Vec<u32>,
    pos: Vec<u32>,
    cell_id: Vec<u32>,
    cell_len: Vec<u32>,
    num_cells: usize,
}

struct RefineScratch {
    nbr_stamp: Vec<u32>,
    nbr_sig: Vec<(u32, u64, u64)>,
    cell_stamp: Vec<u32>,
    touched_cells: Vec<u32>,
    stamp: u32,
    worklist: VecDeque<u32>,
    in_worklist: Vec<bool>,
    sort_buf: Vec<((u32, u64, u64), u32)>,
}

impl RefineScratch {
    fn new(total_v: usize) -> Self {
        Self {
            nbr_stamp: vec![0; total_v],
            nbr_sig: vec![(0, 0, 0); total_v],
            cell_stamp: vec![0; total_v],
            touched_cells: Vec::new(),
            stamp: 0,
            worklist: VecDeque::new(),
            in_worklist: vec![false; total_v],
            sort_buf: Vec::new(),
        }
    }

    fn clear_worklist(&mut self) {
        while let Some(c) = self.worklist.pop_front() {
            self.in_worklist[c as usize] = false;
        }
    }

    #[inline]
    fn push_worklist(&mut self, cell: usize) {
        if !self.in_worklist[cell] {
            self.in_worklist[cell] = true;
            self.worklist.push_back(cell as u32);
        }
    }

    fn next_stamp(&mut self) -> u32 {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.nbr_stamp.fill(0);
            self.cell_stamp.fill(0);
            self.stamp = 1;
        }
        self.stamp
    }
}

impl Partition {
    fn from_wl_colors(model: &SymmetryModel, col_color: &[u32], row_color: &[u32]) -> Self {
        let (nc, total_v) = (model.num_cols, model.num_cols + model.num_rows);
        let mut keyed: Vec<(u8, u32, u32)> = Vec::with_capacity(total_v);
        for (c, &cc) in col_color.iter().enumerate() {
            keyed.push((0, cc, c as u32));
        }
        for (r, &rc) in row_color.iter().enumerate() {
            keyed.push((1, rc, (nc + r) as u32));
        }
        keyed.sort_unstable();

        let (mut order, mut pos) = (vec![0u32; total_v], vec![0u32; total_v]);
        let (mut cell_id, mut cell_len) = (vec![0u32; total_v], vec![0u32; total_v]);
        let (mut num_cells, mut i) = (0usize, 0usize);
        while i < total_v {
            let (key, start) = ((keyed[i].0, keyed[i].1), i);
            while i < total_v && (keyed[i].0, keyed[i].1) == key {
                let v = keyed[i].2 as usize;
                (order[i], pos[v], cell_id[v]) = (v as u32, i as u32, start as u32);
                i += 1;
            }
            cell_len[start] = (i - start) as u32;
            num_cells += 1;
        }
        Self {
            num_cols: nc,
            order,
            pos,
            cell_id,
            cell_len,
            num_cells,
        }
    }

    fn clone_charged(&self, ops: &mut u64) -> Self {
        *ops += (self.order.len() as u64 / 4).max(1);
        self.clone()
    }

    fn individualize_and_refine(
        &mut self,
        model: &SymmetryModel,
        v: u32,
        sc: &mut RefineScratch,
        ops: &mut u64,
        max_ops: u64,
    ) -> RefineOutcome {
        let s = self.cell_id[v as usize] as usize;
        let len = self.cell_len[s] as usize;
        if len <= 1 {
            return RefineOutcome::BudgetExhausted;
        }
        let vp = self.pos[v as usize] as usize;
        if vp != s {
            let first = self.order[s];
            (self.order[s], self.order[vp]) = (v, first);
            (self.pos[v as usize], self.pos[first as usize]) = (s as u32, vp as u32);
        }
        let rest_start = s + 1;
        (self.cell_len[s], self.cell_len[rest_start]) = (1, (len - 1) as u32);
        for &u in &self.order[rest_start..(s + len)] {
            self.cell_id[u as usize] = rest_start as u32;
        }
        self.num_cells += 1;
        sc.clear_worklist();
        sc.push_worklist(s);
        let mut trace_hash = mix64((s as u64) ^ ((len as u64) << 32));
        if self
            .refine_queue(model, sc, &mut trace_hash, ops, max_ops)
            .is_none()
        {
            return RefineOutcome::BudgetExhausted;
        }
        RefineOutcome::Traced(trace_hash ^ mix64(self.num_cells as u64))
    }

    fn refine_queue(
        &mut self,
        model: &SymmetryModel,
        sc: &mut RefineScratch,
        trace_hash: &mut u64,
        ops: &mut u64,
        max_ops: u64,
    ) -> Option<()> {
        while let Some(s_u32) = sc.worklist.pop_front() {
            let s = s_u32 as usize;
            sc.in_worklist[s] = false;
            if *ops >= max_ops {
                sc.clear_worklist();
                return None;
            }
            let len = self.cell_len[s] as usize;
            if len == 0 {
                continue;
            }
            let stamp = sc.next_stamp();
            sc.touched_cells.clear();
            self.accumulate_cell_hits(model, (s, len), sc, stamp, ops);
            if sc.touched_cells.is_empty() {
                continue;
            }
            sc.touched_cells.sort_unstable();
            self.split_touched_cells(sc, stamp, trace_hash, ops);
        }
        Some(())
    }

    #[inline]
    fn accumulate_cell_hits(
        &self,
        model: &SymmetryModel,
        cell: (usize, usize),
        sc: &mut RefineScratch,
        stamp: u32,
        ops: &mut u64,
    ) {
        let (s, len) = cell;
        let nc = self.num_cols;
        let is_col_cell = (self.order[s] as usize) < nc;
        for &u_u32 in &self.order[s..(s + len)] {
            let u = u_u32 as usize;
            if is_col_cell {
                let (rs, re) = (model.col_starts[u], model.col_starts[u + 1]);
                *ops += ((re - rs) as u64) + 1;
                for p in rs..re {
                    let nbr = nc + (model.col_rows[p] as usize);
                    record_nbr_hit(nbr, model.col_val_bits[p], self, sc, stamp);
                }
            } else {
                let r = u - nc;
                let (cs, ce) = (model.row_starts[r], model.row_starts[r + 1]);
                *ops += ((ce - cs) as u64) + 1;
                for p in cs..ce {
                    let nbr = model.row_cols[p] as usize;
                    record_nbr_hit(nbr, model.row_val_bits[p], self, sc, stamp);
                }
            }
        }
    }

    fn split_touched_cells(
        &mut self,
        sc: &mut RefineScratch,
        stamp: u32,
        trace_hash: &mut u64,
        ops: &mut u64,
    ) {
        for tc_idx in 0..sc.touched_cells.len() {
            let tc = sc.touched_cells[tc_idx] as usize;
            let clen = self.cell_len[tc] as usize;
            if clen <= 1 {
                continue;
            }
            sc.sort_buf.clear();
            let mut all_same = true;
            for &v_u32 in &self.order[tc..(tc + clen)] {
                let v = v_u32 as usize;
                let sig = if sc.nbr_stamp[v] == stamp {
                    sc.nbr_sig[v]
                } else {
                    (0, 0, 0)
                };
                if let Some(&(first, _)) = sc.sort_buf.first()
                    && sig != first
                {
                    all_same = false;
                }
                sc.sort_buf.push((sig, v_u32));
            }
            if all_same {
                continue;
            }
            *ops += clen as u64;
            sc.sort_buf.sort_unstable();

            let (mut sub_start, mut largest_sub) = (0usize, (0usize, 0usize));
            let mut new_subs: Vec<usize> = Vec::new();
            while sub_start < clen {
                let sig = sc.sort_buf[sub_start].0;
                let mut sub_end = sub_start + 1;
                while sub_end < clen && sc.sort_buf[sub_end].0 == sig {
                    sub_end += 1;
                }
                let (abs_start, sub_len) = (tc + sub_start, sub_end - sub_start);
                self.cell_len[abs_start] = sub_len as u32;
                for (k, &(_, v)) in sc.sort_buf.iter().enumerate().take(sub_end).skip(sub_start) {
                    let abs_k = tc + k;
                    self.order[abs_k] = v;
                    self.pos[v as usize] = abs_k as u32;
                    self.cell_id[v as usize] = abs_start as u32;
                }
                if sub_len > largest_sub.1 {
                    largest_sub = (abs_start, sub_len);
                }
                new_subs.push(abs_start);
                *trace_hash = mix64(
                    trace_hash.wrapping_mul(0x9e37_79b1_85eb_ca87)
                        ^ ((abs_start as u64) << 32)
                        ^ (sub_len as u64)
                        ^ sig.1,
                );
                sub_start = sub_end;
            }
            self.num_cells += new_subs.len() - 1;
            let tc_in_q = sc.in_worklist[tc];
            for abs_start in new_subs {
                if (tc_in_q && abs_start != tc) || (!tc_in_q && abs_start != largest_sub.0) {
                    sc.push_worklist(abs_start);
                }
            }
        }
    }

    fn pick_target_cell(&self, model: &SymmetryModel) -> Option<usize> {
        let total_v = self.order.len();
        let (mut best_bin, mut best_col, mut best_row) = (None, None, None);
        let upd = |slot: &mut Option<(usize, usize)>, len: usize, i: usize| {
            if slot.is_none_or(|(bl, _)| len < bl) {
                *slot = Some((len, i));
            }
        };
        let mut i = 0usize;
        while i < total_v {
            let len = self.cell_len[i] as usize;
            if len >= 2 {
                let rep = self.order[i] as usize;
                if rep < self.num_cols {
                    upd(
                        if model.is_free_binary(rep) {
                            &mut best_bin
                        } else {
                            &mut best_col
                        },
                        len,
                        i,
                    );
                } else {
                    upd(&mut best_row, len, i);
                }
            }
            i += len.max(1);
        }
        best_bin.or(best_col).or(best_row).map(|(_, start)| start)
    }
}

#[inline]
fn record_nbr_hit(nbr: usize, vb: u64, part: &Partition, sc: &mut RefineScratch, stamp: u32) {
    let tc = part.cell_id[nbr] as usize;
    if part.cell_len[tc] <= 1 {
        return;
    }
    let k1 = mix64(vb ^ 0x9e37_79b9_7f4a_7c15);
    let k2 = mix64(vb.rotate_left(19) ^ 0x517c_c1b7_2722_0a95);
    if sc.nbr_stamp[nbr] == stamp {
        let s = &mut sc.nbr_sig[nbr];
        s.0 += 1;
        s.1 = s.1.wrapping_add(k1);
        s.2 = s.2.wrapping_add(k2);
    } else {
        sc.nbr_stamp[nbr] = stamp;
        sc.nbr_sig[nbr] = (1, k1, k2);
    }
    if sc.cell_stamp[tc] != stamp {
        sc.cell_stamp[tc] = stamp;
        sc.touched_cells.push(tc as u32);
    }
}

struct RefLevel {
    cell_start: usize,
    members: Vec<u32>,
    snap: Partition,
    ref_trace: u64,
    ref_num_cells: usize,
}

struct LeafCtx<'a> {
    model: &'a SymmetryModel,
    levels: &'a [RefLevel],
    ref_order: &'a [u32],
    max_ops: u64,
}

struct LeafState<'a> {
    sc: &'a mut RefineScratch,
    ops: &'a mut u64,
    bt_left: usize,
}

pub(super) fn detect_ir_generators(
    model: &SymmetryModel,
    col_color: &[u32],
    row_color: &[u32],
    ops: &mut u64,
) -> Vec<VerifiedPerm> {
    detect_ir_generators_with_budget(model, col_color, row_color, ops, MAX_IR_OPS)
}

pub(super) fn detect_ir_generators_with_budget(
    model: &SymmetryModel,
    col_color: &[u32],
    row_color: &[u32],
    ops: &mut u64,
    op_budget: u64,
) -> Vec<VerifiedPerm> {
    let total_v = model.num_cols + model.num_rows;
    if !(2..=MAX_IR_NODES).contains(&total_v) || op_budget == 0 {
        return Vec::new();
    }
    let max_ops = (*ops).saturating_add(op_budget);
    let mut sc = RefineScratch::new(total_v);
    let mut cur = Partition::from_wl_colors(model, col_color, row_color);

    let mut levels: Vec<RefLevel> = Vec::new();
    while cur.num_cells < total_v && levels.len() < MAX_IR_DEPTH {
        if *ops >= max_ops {
            return Vec::new();
        }
        let Some(tc) = cur.pick_target_cell(model) else {
            break;
        };
        let len = cur.cell_len[tc] as usize;
        let members = cur.order[tc..(tc + len)].to_vec();
        let snap = cur.clone_charged(ops);
        let RefineOutcome::Traced(ref_trace) =
            cur.individualize_and_refine(model, members[0], &mut sc, ops, max_ops)
        else {
            return Vec::new();
        };
        let ref_num_cells = cur.num_cells;
        levels.push(RefLevel {
            cell_start: tc,
            members,
            snap,
            ref_trace,
            ref_num_cells,
        });
    }
    if cur.num_cells != total_v || levels.is_empty() {
        return Vec::new();
    }
    let ref_order = cur.order;
    let leaf_ctx = LeafCtx {
        model,
        levels: &levels,
        ref_order: &ref_order,
        max_ops,
    };

    let mut gens: Vec<VerifiedPerm> = Vec::new();
    let mut seen_moves: BTreeSet<Vec<(u32, u32)>> = BTreeSet::new();

    for d in (0..levels.len()).rev() {
        if *ops >= max_ops || gens.len() >= MAX_IR_GENS {
            break;
        }
        let u_d = levels[d].members[0];
        let mut orbit = compute_vertex_orbit(u_d, &gens, model.num_cols);

        for &v in &levels[d].members[1..] {
            if *ops >= max_ops || gens.len() >= MAX_IR_GENS {
                break;
            }
            if orbit.contains(&v) {
                continue;
            }
            let mut branch = levels[d].snap.clone_charged(ops);
            let RefineOutcome::Traced(tr) =
                branch.individualize_and_refine(model, v, &mut sc, ops, max_ops)
            else {
                continue;
            };
            if tr != levels[d].ref_trace || branch.num_cells != levels[d].ref_num_cells {
                continue;
            }
            let mut state = LeafState {
                sc: &mut sc,
                ops,
                bt_left: MAX_BT_NODES_PER_CAND,
            };
            if let Some(perm) = complete_to_leaf(&leaf_ctx, d + 1, &branch, &mut state)
                && seen_moves.insert(perm.col_moves().to_vec())
            {
                gens.push(perm);
                orbit = compute_vertex_orbit(u_d, &gens, model.num_cols);
            }
        }
    }
    gens
}

fn complete_to_leaf(
    ctx: &LeafCtx<'_>,
    depth: usize,
    part: &Partition,
    state: &mut LeafState<'_>,
) -> Option<VerifiedPerm> {
    if depth == ctx.levels.len() {
        return verify_leaf_automorphism(ctx.model, ctx.ref_order, part, state.ops);
    }
    if state.bt_left == 0 || *state.ops >= ctx.max_ops {
        return None;
    }
    let lvl = &ctx.levels[depth];
    let tc = lvl.cell_start;
    if part.cell_len[tc] as usize != lvl.members.len() {
        return None;
    }
    for &w in &part.order[tc..(tc + lvl.members.len())] {
        if state.bt_left == 0 || *state.ops >= ctx.max_ops {
            return None;
        }
        state.bt_left -= 1;
        let mut next = part.clone_charged(state.ops);
        let RefineOutcome::Traced(tr) =
            next.individualize_and_refine(ctx.model, w, state.sc, state.ops, ctx.max_ops)
        else {
            continue;
        };
        if tr == lvl.ref_trace
            && next.num_cells == lvl.ref_num_cells
            && let Some(perm) = complete_to_leaf(ctx, depth + 1, &next, state)
        {
            return Some(perm);
        }
    }
    None
}

fn verify_leaf_automorphism(
    model: &SymmetryModel,
    ref_order: &[u32],
    part: &Partition,
    ops: &mut u64,
) -> Option<VerifiedPerm> {
    if part.num_cells != ref_order.len() {
        return None;
    }
    let nc = model.num_cols;
    let (mut col_moves, mut row_moves) = (Vec::new(), Vec::new());
    for (&u_u32, &w_u32) in ref_order.iter().zip(part.order.iter()) {
        if u_u32 == w_u32 {
            continue;
        }
        let (u, w) = (u_u32 as usize, w_u32 as usize);
        if u < nc && w < nc {
            col_moves.push((u as u32, w as u32));
        } else if u >= nc && w >= nc {
            row_moves.push(((u - nc) as u32, (w - nc) as u32));
        } else {
            return None;
        }
    }
    *ops += (col_moves.len() + row_moves.len()) as u64;
    VerifiedPerm::try_new(model, col_moves, row_moves)
}

fn compute_vertex_orbit(start: u32, gens: &[VerifiedPerm], num_cols: usize) -> BTreeSet<u32> {
    let (mut orb, mut q) = (BTreeSet::from([start]), VecDeque::from([start]));
    let is_col = (start as usize) < num_cols;
    while let Some(u) = q.pop_front() {
        for g in gens {
            let w = if is_col {
                g.image_col(u)
            } else {
                g.image_row(u - num_cols as u32) + num_cols as u32
            };
            if orb.insert(w) {
                q.push_back(w);
            }
        }
    }
    orb
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::search::symmetry_model::{build_symmetry_model, run_wl_refinement};

    fn make_directed_cycle_mip(n: usize) -> MipProblem {
        let vars: Vec<Variable> = (0..n)
            .map(|i| Variable {
                name: format!("x{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -1.0,
            })
            .collect();
        let rows: Vec<ConstraintRow> = (0..n)
            .map(|i| {
                let next = (i + 1) % n;
                let mut pairs = [(ColIdx(i as u32), 2.0), (ColIdx(next as u32), 1.0)];
                pairs.sort_unstable_by_key(|p| p.0);
                ConstraintRow {
                    name: format!("arc_{i}"),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 2.0,
                    cols: pairs.iter().map(|p| p.0).collect(),
                    vals: pairs.iter().map(|p| p.1).collect(),
                }
            })
            .collect();
        MipProblem::new(
            format!("dir_cycle_{n}"),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    fn make_hamming_ball_packing(dim: usize) -> MipProblem {
        let n = 1usize << dim;
        let vars: Vec<Variable> = (0..n)
            .map(|v| Variable {
                name: format!("x{v}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -1.0,
            })
            .collect();
        let mut rows = Vec::with_capacity(n);
        for u in 0..n {
            let mut cols = Vec::with_capacity(dim + 1);
            cols.push(u as u32);
            for b in 0..dim {
                cols.push((u ^ (1 << b)) as u32);
            }
            cols.sort_unstable();
            rows.push(ConstraintRow {
                name: format!("ball_{u}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.0,
                cols: cols.into_iter().map(ColIdx).collect(),
                vals: vec![1.0; dim + 1],
            });
        }
        MipProblem::new(
            format!("hamming_f2_{dim}"),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn ir_detects_non_involution_cyclic_automorphism_and_verifies_rigorously() {
        let prob = make_directed_cycle_mip(5);
        let lb = vec![0.0; 5];
        let ub = vec![1.0; 5];
        let model = build_symmetry_model(&prob, &lb, &ub);
        assert!(model.is_some());
        let Some(model) = model else { return };
        let mut ops = 0u64;
        let wl = run_wl_refinement(&model, &mut ops, 100_000);
        assert!(wl.is_some());
        let Some((cc, rc)) = wl else { return };
        let gens = detect_ir_generators(&model, &cc, &rc, &mut ops);
        assert!(!gens.is_empty());
        for g in &gens {
            assert!(verify_permutation(&model, g.col_moves(), g.row_moves()));
        }
        let orbit = compute_vertex_orbit(0, &gens, model.num_cols);
        assert_eq!(orbit.len(), 5);

        let mut bad_prob = prob;
        bad_prob.vars[0].obj = -1.0001;
        let bad_model = build_symmetry_model(&bad_prob, &lb, &ub);
        assert!(bad_model.is_some());
        let Some(bad_model) = bad_model else { return };
        assert!(!verify_permutation(
            &bad_model,
            gens[0].col_moves(),
            gens[0].row_moves()
        ));
    }

    #[test]
    fn ir_lifts_256_class_cap_on_512_vertex_hamming_graph_and_is_deterministic() {
        let prob = make_hamming_ball_packing(9);
        let lb = vec![0.0; 512];
        let ub = vec![1.0; 512];
        let model = build_symmetry_model(&prob, &lb, &ub);
        assert!(model.is_some());
        let Some(model) = model else { return };
        let mut ops1 = 0u64;
        let wl = run_wl_refinement(&model, &mut ops1, 2_000_000);
        assert!(wl.is_some());
        let Some((cc, rc)) = wl else { return };
        let gens1 = detect_ir_generators(&model, &cc, &rc, &mut ops1);
        assert!(!gens1.is_empty());
        for g in &gens1 {
            assert!(verify_permutation(&model, g.col_moves(), g.row_moves()));
        }
        let orbit = compute_vertex_orbit(0, &gens1, model.num_cols);
        assert_eq!(orbit.len(), 512);

        let mut ops2 = 0u64;
        let wl2 = run_wl_refinement(&model, &mut ops2, 2_000_000);
        assert!(wl2.is_some());
        let Some((cc2, rc2)) = wl2 else { return };
        let gens2 = detect_ir_generators(&model, &cc2, &rc2, &mut ops2);
        assert_eq!(ops1, ops2);
        assert_eq!(gens1.len(), gens2.len());
        for (a, b) in gens1.iter().zip(gens2.iter()) {
            assert_eq!(a.col_moves(), b.col_moves());
            assert_eq!(a.row_moves(), b.row_moves());
        }

        let mut tiny_ops = 0u64;
        let bailed = detect_ir_generators_with_budget(&model, &cc, &rc, &mut tiny_ops, 50);
        assert!(bailed.is_empty());
        assert!(tiny_ops > 0);
    }
}
