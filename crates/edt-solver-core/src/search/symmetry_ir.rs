//! Individualization-Refinement (IR) automorphism group discovery and packing-stabilizer
//! Schreier orbit-clique fixing.

use crate::lp::LpProblem;
use crate::paranoia::DebugSolution;
use crate::presolve::PresolveMap;
use crate::search::symmetry::{LexConstraint, SymmetryModel, advance_stamp, mix64};
use crate::search::symmetry_detect::{VerifiedInvolution, verify_permutation};
use std::collections::{BTreeSet, VecDeque};

const MAX_IR_NODES: usize = 30_000;
const MAX_IR_OPS: u64 = 10_000_000;
const MAX_IR_DEPTH: usize = 48;
const MAX_IR_GENS: usize = 48;
const MAX_BT_NODES_PER_CAND: usize = 64;

const MAX_CHAIN_STEPS: usize = 16;
const MAX_STAB_GENS: usize = 24;
const MAX_SCHREIER_CHECKS: usize = 1_024;
const MAX_LEX_CONSTRAINTS: usize = 48;
const MAX_CONFLICT_ROW_LEN: usize = 256;
const MAX_MIXED_CONFLICT_ROW_LEN: usize = 64;
const MAX_ORBIT_IMPL_CLAUSES: usize = 256;

#[derive(Debug, Clone)]
pub(super) struct VerifiedPerm {
    col_moves: Vec<(u32, u32)>,
    row_moves: Vec<(u32, u32)>,
}

impl VerifiedPerm {
    fn try_new(
        model: &SymmetryModel,
        mut cm: Vec<(u32, u32)>,
        mut rm: Vec<(u32, u32)>,
    ) -> Option<Self> {
        cm.retain(|&(u, v)| u != v);
        rm.retain(|&(a, b)| a != b);
        cm.sort_unstable();
        rm.sort_unstable();
        verify_permutation(model, &cm, &rm).then_some(Self {
            col_moves: cm,
            row_moves: rm,
        })
    }

    #[inline]
    pub(super) fn col_moves(&self) -> &[(u32, u32)] {
        &self.col_moves
    }

    #[cfg(test)]
    #[inline]
    fn row_moves(&self) -> &[(u32, u32)] {
        &self.row_moves
    }

    #[inline]
    fn lookup(moves: &[(u32, u32)], x: u32) -> u32 {
        moves
            .binary_search_by_key(&x, |&(k, _)| k)
            .map_or(x, |i| moves[i].1)
    }

    fn from_inv_cols(inv: &VerifiedInvolution) -> Vec<(u32, u32)> {
        let mut v: Vec<_> = inv
            .col_pairs
            .iter()
            .flat_map(|&(a, b)| [(a, b), (b, a)])
            .collect();
        v.sort_unstable();
        v
    }

    fn compose_cols(a: &[(u32, u32)], b: &[(u32, u32)]) -> Vec<(u32, u32)> {
        let mut dom: Vec<u32> = a.iter().chain(b).map(|&(u, _)| u).collect();
        dom.sort_unstable();
        dom.dedup();
        dom.into_iter()
            .filter_map(|x| {
                let y = Self::lookup(a, Self::lookup(b, x));
                (y != x).then_some((x, y))
            })
            .collect()
    }

    fn invert_cols(a: &[(u32, u32)]) -> Vec<(u32, u32)> {
        let mut inv: Vec<_> = a.iter().map(|&(u, v)| (v, u)).collect();
        inv.sort_unstable();
        inv
    }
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
    touched: Vec<u32>,
    stamp: u32,
    wl: VecDeque<u32>,
    in_wl: Vec<bool>,
    sort_buf: Vec<((u32, u64, u64), u32)>,
}

impl RefineScratch {
    fn new(n: usize) -> Self {
        Self {
            nbr_stamp: vec![0; n],
            nbr_sig: vec![(0, 0, 0); n],
            cell_stamp: vec![0; n],
            touched: Vec::new(),
            stamp: 0,
            wl: VecDeque::new(),
            in_wl: vec![false; n],
            sort_buf: Vec::new(),
        }
    }

    fn clear_wl(&mut self) {
        while let Some(c) = self.wl.pop_front() {
            self.in_wl[c as usize] = false;
        }
    }

    #[inline]
    fn push_wl(&mut self, cell: usize) {
        if !self.in_wl[cell] {
            self.in_wl[cell] = true;
            self.wl.push_back(cell as u32);
        }
    }
}

impl Partition {
    fn from_wl(model: &SymmetryModel, cc: &[u32], rc: &[u32]) -> Self {
        let (nc, tv) = (model.num_cols(), model.num_cols() + model.num_rows());
        let mut keyed: Vec<(u8, u32, u32)> = Vec::with_capacity(tv);
        keyed.extend(cc.iter().enumerate().map(|(c, &k)| (0, k, c as u32)));
        keyed.extend(rc.iter().enumerate().map(|(r, &k)| (1, k, (nc + r) as u32)));
        keyed.sort_unstable();
        let (mut order, mut pos, mut cell_id, mut cell_len) = (
            vec![0u32; tv],
            vec![0u32; tv],
            vec![0u32; tv],
            vec![0u32; tv],
        );
        let (mut num_cells, mut i) = (0usize, 0usize);
        while i < tv {
            let (key, s) = ((keyed[i].0, keyed[i].1), i);
            while i < tv && (keyed[i].0, keyed[i].1) == key {
                let v = keyed[i].2 as usize;
                (order[i], pos[v], cell_id[v]) = (v as u32, i as u32, s as u32);
                i += 1;
            }
            cell_len[s] = (i - s) as u32;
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
    ) -> Option<u64> {
        let s = self.cell_id[v as usize] as usize;
        let len = self.cell_len[s] as usize;
        if len <= 1 {
            return None;
        }
        let vp = self.pos[v as usize] as usize;
        if vp != s {
            let first = self.order[s];
            (self.order[s], self.order[vp]) = (v, first);
            (self.pos[v as usize], self.pos[first as usize]) = (s as u32, vp as u32);
        }
        (self.cell_len[s], self.cell_len[s + 1]) = (1, (len - 1) as u32);
        for &u in &self.order[(s + 1)..(s + len)] {
            self.cell_id[u as usize] = (s + 1) as u32;
        }
        self.num_cells += 1;
        sc.clear_wl();
        sc.push_wl(s);
        let mut trace = mix64((s as u64) ^ ((len as u64) << 32));
        self.refine_queue(model, sc, &mut trace, ops, max_ops)?;
        Some(trace ^ mix64(self.num_cells as u64))
    }

    fn refine_queue(
        &mut self,
        model: &SymmetryModel,
        sc: &mut RefineScratch,
        trace: &mut u64,
        ops: &mut u64,
        max_ops: u64,
    ) -> Option<()> {
        while let Some(su) = sc.wl.pop_front() {
            let s = su as usize;
            sc.in_wl[s] = false;
            if *ops >= max_ops {
                sc.clear_wl();
                return None;
            }
            let len = self.cell_len[s] as usize;
            if len == 0 {
                continue;
            }
            let st = advance_stamp(&mut sc.stamp, &mut sc.nbr_stamp, &mut sc.cell_stamp);
            sc.touched.clear();
            let nc = self.num_cols;
            let (adj, soff, noff) = if (self.order[s] as usize) < nc {
                (&model.cols, 0, nc)
            } else {
                (&model.rows, nc, 0)
            };
            for &uu in &self.order[s..(s + len)] {
                let (ns, vs) = adj.slice(uu as usize - soff);
                *ops += (ns.len() as u64) + 1;
                for (&nid, &vb) in ns.iter().zip(vs) {
                    let nbr = noff + nid as usize;
                    let tc = self.cell_id[nbr] as usize;
                    if self.cell_len[tc] <= 1 {
                        continue;
                    }
                    let (k1, k2) = (
                        mix64(vb ^ 0x9e37_79b9_7f4a_7c15),
                        mix64(vb.rotate_left(19) ^ 0x517c_c1b7_2722_0a95),
                    );
                    let prev = if sc.nbr_stamp[nbr] == st {
                        sc.nbr_sig[nbr]
                    } else {
                        (0, 0, 0)
                    };
                    (sc.nbr_stamp[nbr], sc.nbr_sig[nbr]) = (
                        st,
                        (prev.0 + 1, prev.1.wrapping_add(k1), prev.2.wrapping_add(k2)),
                    );
                    if sc.cell_stamp[tc] != st {
                        sc.cell_stamp[tc] = st;
                        sc.touched.push(tc as u32);
                    }
                }
            }
            if !sc.touched.is_empty() {
                sc.touched.sort_unstable();
                self.split_touched(sc, st, trace, ops);
            }
        }
        Some(())
    }

    fn split_touched(&mut self, sc: &mut RefineScratch, st: u32, trace: &mut u64, ops: &mut u64) {
        for ti in 0..sc.touched.len() {
            let tc = sc.touched[ti] as usize;
            let clen = self.cell_len[tc] as usize;
            if clen <= 1 {
                continue;
            }
            sc.sort_buf.clear();
            sc.sort_buf
                .extend(self.order[tc..(tc + clen)].iter().map(|&v| {
                    (
                        if sc.nbr_stamp[v as usize] == st {
                            sc.nbr_sig[v as usize]
                        } else {
                            (0, 0, 0)
                        },
                        v,
                    )
                }));
            let first = sc.sort_buf[0].0;
            if sc.sort_buf.iter().all(|&(s, _)| s == first) {
                continue;
            }
            *ops += clen as u64;
            sc.sort_buf.sort_unstable();
            let (mut ss, mut largest, mut subs) = (0usize, (0usize, 0usize), Vec::new());
            while ss < clen {
                let sig = sc.sort_buf[ss].0;
                let se = (ss + 1..clen)
                    .find(|&k| sc.sort_buf[k].0 != sig)
                    .unwrap_or(clen);
                let (abs_s, slen) = (tc + ss, se - ss);
                self.cell_len[abs_s] = slen as u32;
                for (k, &(_, v)) in sc.sort_buf.iter().enumerate().take(se).skip(ss) {
                    (
                        self.order[tc + k],
                        self.pos[v as usize],
                        self.cell_id[v as usize],
                    ) = (v, (tc + k) as u32, abs_s as u32);
                }
                if slen > largest.1 {
                    largest = (abs_s, slen);
                }
                subs.push(abs_s);
                *trace = mix64(
                    trace.wrapping_mul(0x9e37_79b1_85eb_ca87)
                        ^ ((abs_s as u64) << 32)
                        ^ (slen as u64)
                        ^ sig.1,
                );
                ss = se;
            }
            self.num_cells += subs.len() - 1;
            let in_q = sc.in_wl[tc];
            for abs_s in subs {
                if (in_q && abs_s != tc) || (!in_q && abs_s != largest.0) {
                    sc.push_wl(abs_s);
                }
            }
        }
    }

    fn pick_target_cell(&self, model: &SymmetryModel) -> Option<usize> {
        let (mut best, mut i) = ([None::<(usize, usize)>; 3], 0usize);
        while i < self.order.len() {
            let len = self.cell_len[i] as usize;
            if len >= 2 {
                let rep = self.order[i] as usize;
                let b = if rep >= self.num_cols {
                    2
                } else {
                    usize::from(!model.is_free_binary(rep))
                };
                if best[b].is_none_or(|(bl, _)| len < bl) {
                    best[b] = Some((len, i));
                }
            }
            i += len.max(1);
        }
        best[0].or(best[1]).or(best[2]).map(|(_, s)| s)
    }
}

struct RefLevel {
    cell_start: usize,
    members: Vec<u32>,
    snap: Partition,
    ref_trace: u64,
    ref_num_cells: usize,
}

pub(super) fn detect_ir_generators(
    model: &SymmetryModel,
    cc: &[u32],
    rc: &[u32],
    ops: &mut u64,
) -> Vec<VerifiedPerm> {
    detect_ir_generators_with_budget(model, cc, rc, ops, MAX_IR_OPS)
}

fn detect_ir_generators_with_budget(
    model: &SymmetryModel,
    cc: &[u32],
    rc: &[u32],
    ops: &mut u64,
    budget: u64,
) -> Vec<VerifiedPerm> {
    let tv = model.num_cols() + model.num_rows();
    if !(2..=MAX_IR_NODES).contains(&tv) || budget == 0 {
        return Vec::new();
    }
    let (max_ops, mut sc) = ((*ops).saturating_add(budget), RefineScratch::new(tv));
    let (mut cur, mut levels) = (Partition::from_wl(model, cc, rc), Vec::new());
    while cur.num_cells < tv && levels.len() < MAX_IR_DEPTH {
        let Some(tc) = (*ops < max_ops)
            .then(|| cur.pick_target_cell(model))
            .flatten()
        else {
            break;
        };
        let members = cur.order[tc..(tc + cur.cell_len[tc] as usize)].to_vec();
        let snap = cur.clone_charged(ops);
        let Some(ref_trace) =
            cur.individualize_and_refine(model, members[0], &mut sc, ops, max_ops)
        else {
            return Vec::new();
        };
        levels.push(RefLevel {
            cell_start: tc,
            members,
            snap,
            ref_trace,
            ref_num_cells: cur.num_cells,
        });
    }
    if cur.num_cells != tv || levels.is_empty() {
        return Vec::new();
    }
    let (mut gens, mut seen) = (Vec::new(), BTreeSet::new());
    for d in (0..levels.len()).rev() {
        if *ops >= max_ops || gens.len() >= MAX_IR_GENS {
            break;
        }
        let u_d = levels[d].members[0];
        let mut orbit = compute_vertex_orbit(u_d, &gens, model.num_cols());
        for &v in &levels[d].members[1..] {
            if *ops >= max_ops || gens.len() >= MAX_IR_GENS {
                break;
            }
            if orbit.contains(&v) {
                continue;
            }
            let mut br = levels[d].snap.clone_charged(ops);
            let tr = br.individualize_and_refine(model, v, &mut sc, ops, max_ops);
            if tr != Some(levels[d].ref_trace) || br.num_cells != levels[d].ref_num_cells {
                continue;
            }
            let (mut bt, ctx) = (
                MAX_BT_NODES_PER_CAND,
                (model, levels.as_slice(), cur.order.as_slice(), max_ops),
            );
            if let Some(perm) = complete_to_leaf(ctx, d + 1, &br, (&mut sc, ops, &mut bt))
                && seen.insert(perm.col_moves().to_vec())
            {
                gens.push(perm);
                orbit = compute_vertex_orbit(u_d, &gens, model.num_cols());
            }
        }
    }
    gens
}

fn complete_to_leaf(
    ctx: (&SymmetryModel, &[RefLevel], &[u32], u64),
    depth: usize,
    part: &Partition,
    state: (&mut RefineScratch, &mut u64, &mut usize),
) -> Option<VerifiedPerm> {
    let ((model, levels, ref_order, max_ops), (sc, ops, bt)) = (ctx, state);
    if depth == levels.len() {
        return verify_leaf_automorphism(model, ref_order, part, ops);
    }
    let lvl = &levels[depth];
    let len = lvl.members.len();
    if *bt == 0 || *ops >= max_ops || part.cell_len[lvl.cell_start] as usize != len {
        return None;
    }
    for &w in &part.order[lvl.cell_start..(lvl.cell_start + len)] {
        if *bt == 0 || *ops >= max_ops {
            return None;
        }
        *bt -= 1;
        let mut next = part.clone_charged(ops);
        if next.individualize_and_refine(model, w, sc, ops, max_ops) == Some(lvl.ref_trace)
            && next.num_cells == lvl.ref_num_cells
            && let Some(p) = complete_to_leaf(ctx, depth + 1, &next, (sc, ops, bt))
        {
            return Some(p);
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
    let (nc, mut cm, mut rm) = (model.num_cols(), Vec::new(), Vec::new());
    for (&uu, &wu) in ref_order.iter().zip(&part.order) {
        if uu == wu {
            continue;
        }
        let (u, w) = (uu as usize, wu as usize);
        if u < nc && w < nc {
            cm.push((uu, wu));
        } else if u >= nc && w >= nc {
            rm.push(((u - nc) as u32, (w - nc) as u32));
        } else {
            return None;
        }
    }
    *ops += (cm.len() + rm.len()) as u64;
    VerifiedPerm::try_new(model, cm, rm)
}

fn compute_vertex_orbit(start: u32, gens: &[VerifiedPerm], nc: usize) -> BTreeSet<u32> {
    let (mut orb, mut q, is_col) = (
        BTreeSet::from([start]),
        VecDeque::from([start]),
        (start as usize) < nc,
    );
    while let Some(u) = q.pop_front() {
        for g in gens {
            let w = if is_col {
                VerifiedPerm::lookup(&g.col_moves, u)
            } else {
                VerifiedPerm::lookup(&g.row_moves, u - nc as u32) + nc as u32
            };
            if orb.insert(w) {
                q.push_back(w);
            }
        }
    }
    orb
}

// ---------------------------------------------------------------------------
// Packing-stabilizer Schreier orbit-clique fixing
// ---------------------------------------------------------------------------

pub(super) struct OrbitFixOutput {
    pub(super) fixed_count: usize,
    pub(super) lex_pairs: Vec<LexConstraint>,
}

struct ComponentPlan {
    comp_cols: Vec<u32>,
    zero_fixings: Vec<u32>,
    orbit_impls: Vec<(usize, usize)>,
    lex_pairs: Vec<LexConstraint>,
}

pub(super) fn apply_packing_stabilizer_orbit_fixing(
    model: &SymmetryModel,
    sources: (&[VerifiedPerm], &[VerifiedInvolution]),
    used_cols: &mut [bool],
    lp: &mut LpProblem,
    paranoia: (&PresolveMap, Option<&DebugSolution>),
    init_conflicts: &mut Vec<(usize, bool, usize, bool)>,
) -> Result<OrbitFixOutput, ()> {
    let ((ir_perms, invs), (map, debug_sol)) = (sources, paranoia);
    let active: Vec<Vec<(u32, u32)>> = ir_perms
        .iter()
        .map(|p| p.col_moves().to_vec())
        .chain(invs.iter().map(VerifiedPerm::from_inv_cols))
        .filter(|m| {
            !m.is_empty()
                && m.iter()
                    .all(|&(u, v)| !used_cols[u as usize] && !used_cols[v as usize])
                && m.iter().any(|&(u, v)| {
                    model.is_free_binary(u as usize) && model.is_free_binary(v as usize)
                })
        })
        .collect();
    if active.is_empty() {
        return Ok(OrbitFixOutput {
            fixed_count: 0,
            lex_pairs: Vec::new(),
        });
    }
    let moved: BTreeSet<u32> = active
        .iter()
        .flat_map(|g| g.iter().map(|&(u, _)| u))
        .collect();
    let mut ops = 0u64;
    let conflicts = PackingConflictTable::build(model, &moved, &mut ops);
    let (mut fixed, mut impls, mut all_lex) = (0usize, 0usize, Vec::new());

    for comp in split_disjoint_components(model.num_cols(), &active) {
        let comp_perms: Vec<_> = comp.into_iter().map(|i| active[i].clone()).collect();
        let Some(plan) = build_packing_component_plan(model, &comp_perms, &conflicts, &mut ops)
        else {
            continue;
        };
        let cuts_dbg = debug_sol.is_some_and(|d| {
            let val = |c: usize| d.values.get(map.reduced_to_orig[c]).copied().unwrap_or(0.0);
            plan.zero_fixings.iter().any(|&w| val(w as usize) > 0.5)
                || plan
                    .orbit_impls
                    .iter()
                    .any(|&(p, w)| val(p) < 0.5 && val(w) > 0.5)
                || plan.lex_pairs.iter().any(|p| p.cuts_debug_sol(map, d))
        });
        if cuts_dbg {
            continue;
        }
        for &c in &plan.comp_cols {
            used_cols[c as usize] = true;
        }
        for &w in &plan.zero_fixings {
            let ci = w as usize;
            if lp.col_lb[ci] > 0.5 {
                crate::work::add(ops.max(1));
                return Err(());
            }
            if lp.col_ub[ci] > 0.5 {
                lp.col_ub[ci] = 0.0;
                fixed += 1;
            }
        }
        for (piv, w) in plan.orbit_impls {
            if impls >= MAX_ORBIT_IMPL_CLAUSES {
                break;
            }
            if lp.col_ub[w] > 0.5 && lp.col_lb[piv] < 0.5 {
                init_conflicts.push((piv, false, w, true));
                impls += 1;
            }
        }
        all_lex.extend(
            plan.lex_pairs
                .into_iter()
                .take(MAX_LEX_CONSTRAINTS.saturating_sub(all_lex.len())),
        );
    }
    crate::work::add(ops.max(1));
    Ok(OrbitFixOutput {
        fixed_count: fixed,
        lex_pairs: all_lex,
    })
}

fn split_disjoint_components(n: usize, perms: &[Vec<(u32, u32)>]) -> Vec<Vec<usize>> {
    let (m, mut par, mut owner) = (
        perms.len(),
        (0..perms.len()).collect::<Vec<_>>(),
        vec![usize::MAX; n],
    );
    let find = |p: &mut [usize], mut x: usize| {
        while p[x] != x {
            (p[x], x) = (p[p[x]], p[p[x]]);
        }
        x
    };
    for (idx, g) in perms.iter().enumerate() {
        for &(u, _) in g {
            if owner[u as usize] == usize::MAX {
                owner[u as usize] = idx;
            } else {
                let (ra, rb) = (find(&mut par, owner[u as usize]), find(&mut par, idx));
                par[ra.max(rb)] = ra.min(rb);
            }
        }
    }
    let (mut groups, mut slot): (Vec<(u32, Vec<usize>)>, Vec<usize>) =
        (Vec::new(), vec![usize::MAX; m]);
    for (idx, perm) in perms.iter().enumerate() {
        let (r, min_c) = (find(&mut par, idx), perm[0].0);
        if slot[r] == usize::MAX {
            slot[r] = groups.len();
            groups.push((min_c, vec![idx]));
        } else {
            groups[slot[r]].0 = groups[slot[r]].0.min(min_c);
            groups[slot[r]].1.push(idx);
        }
    }
    groups.sort_unstable_by_key(|&(c, _)| c);
    groups.into_iter().map(|(_, v)| v).collect()
}

fn build_packing_component_plan(
    model: &SymmetryModel,
    comp_perms: &[Vec<(u32, u32)>],
    conflicts: &PackingConflictTable,
    ops: &mut u64,
) -> Option<ComponentPlan> {
    let comp_cols: Vec<u32> = comp_perms
        .iter()
        .flat_map(|g| g.iter().map(|&(u, _)| u))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let (n, mut cur_gens) = (model.num_cols(), comp_perms.to_vec());
    let (mut fixed_zero, mut is_pivot, mut in_pref) =
        (vec![false; n], vec![false; n], vec![false; n]);
    let (mut lex_pref, mut zero_fix, mut orbit_impls) = (Vec::new(), Vec::new(), Vec::new());
    let (mut chain_gens, mut seen_gen) = (Vec::new(), BTreeSet::new());
    let mut push_gens = |gs: &[Vec<(u32, u32)>]| {
        for g in gs {
            if chain_gens.len() < MAX_LEX_CONSTRAINTS && seen_gen.insert(g.clone()) {
                chain_gens.push(g.clone());
            }
        }
    };
    push_gens(&cur_gens);

    for _ in 0..MAX_CHAIN_STEPS {
        if cur_gens.is_empty() {
            break;
        }
        let Some((piv, orb, cosets)) =
            pick_best_conflict_pivot(model, &cur_gens, conflicts, &fixed_zero, &is_pivot, ops)
        else {
            break;
        };
        is_pivot[piv as usize] = true;
        if !in_pref[piv as usize] {
            in_pref[piv as usize] = true;
            lex_pref.push(piv);
        }
        let stab = compute_schreier_stabilizer(piv, &orb, &cosets, &cur_gens, ops);
        let pconf = conflicts.sorted_conflicts_of(piv, ops);
        let orb_set: BTreeSet<u32> = orb.iter().copied().collect();
        let seed_z = orb
            .iter()
            .copied()
            .filter(|&w| w != piv && !fixed_zero[w as usize] && pconf.binary_search(&w).is_ok());
        for w in close_under_gens(
            seed_z,
            &stab,
            |v| v != piv && !fixed_zero[v as usize] && orb_set.contains(&v),
            &mut 0,
        ) {
            fixed_zero[w as usize] = true;
            zero_fix.push(w);
            if !in_pref[w as usize] {
                in_pref[w as usize] = true;
                lex_pref.push(w);
            }
        }
        let rem = MAX_ORBIT_IMPL_CLAUSES.saturating_sub(orbit_impls.len());
        orbit_impls.extend(
            orb.iter()
                .copied()
                .filter(|&w| w != piv && !fixed_zero[w as usize])
                .take(rem)
                .map(|w| (piv as usize, w as usize)),
        );
        push_gens(&stab);
        cur_gens = stab;
    }
    if zero_fix.is_empty() {
        return None;
    }
    for &c in &comp_cols {
        if model.is_free_binary(c as usize) && !in_pref[c as usize] {
            in_pref[c as usize] = true;
            lex_pref.push(c);
        }
    }
    let (mut lex_pairs, mut seen_pairs) = (Vec::new(), BTreeSet::new());
    for cand in chain_gens
        .iter()
        .flat_map(|g| [g.clone(), VerifiedPerm::invert_cols(g)])
    {
        if lex_pairs.len() >= MAX_LEX_CONSTRAINTS {
            break;
        }
        let (l, f): (Vec<u32>, Vec<u32>) = lex_pref
            .iter()
            .filter_map(|&c| {
                let img = VerifiedPerm::lookup(&cand, c);
                (img != c && model.is_free_binary(img as usize)).then_some((c, img))
            })
            .unzip();
        if !l.is_empty() && seen_pairs.insert((l.clone(), f.clone())) {
            lex_pairs.push(LexConstraint::from_cols_pair(&l, &f));
        }
    }
    Some(ComponentPlan {
        comp_cols,
        zero_fixings: zero_fix,
        orbit_impls,
        lex_pairs,
    })
}

fn close_under_gens(
    seeds: impl Iterator<Item = u32>,
    gens: &[Vec<(u32, u32)>],
    allow: impl Fn(u32) -> bool,
    ops: &mut u64,
) -> BTreeSet<u32> {
    let mut set: BTreeSet<u32> = seeds.collect();
    let mut q: VecDeque<u32> = set.iter().copied().collect();
    while let Some(u) = q.pop_front() {
        for h in gens {
            *ops += 1;
            let v = VerifiedPerm::lookup(h, u);
            if allow(v) && set.insert(v) {
                q.push_back(v);
            }
        }
    }
    set
}

struct PackingConflictTable {
    cliques: Vec<Vec<u32>>,
    col_cliques: Vec<Vec<u32>>,
    col_pairs: Vec<Vec<u32>>,
}

impl PackingConflictTable {
    fn build(model: &SymmetryModel, moved: &BTreeSet<u32>, ops: &mut u64) -> Self {
        let n = model.num_cols();
        let mut tbl = Self {
            cliques: Vec::new(),
            col_cliques: vec![Vec::new(); n],
            col_pairs: vec![Vec::new(); n],
        };
        let mut pos_bins = Vec::new();
        for r in 0..model.num_rows() {
            let deg = model.rows.deg(r);
            if !(2..=MAX_CONFLICT_ROW_LEN).contains(&deg) {
                continue;
            }
            *ops += deg as u64;
            let (lhs, rhs) = (
                f64::from_bits(model.row_bounds[r].0),
                f64::from_bits(model.row_bounds[r].1),
            );
            for &(sign, bnd, active) in &[
                (1.0, rhs, rhs.is_finite()),
                (-1.0, -lhs, lhs.is_finite() && (lhs - rhs).abs() > 1e-9),
            ] {
                if active {
                    tbl.extract_row(model, r, (sign, bnd), moved, &mut pos_bins);
                }
            }
        }
        tbl
    }

    fn extract_row(
        &mut self,
        model: &SymmetryModel,
        row: usize,
        sign_rhs: (f64, f64),
        moved: &BTreeSet<u32>,
        pos_bins: &mut Vec<(f64, u32)>,
    ) {
        let ((sign, rhs), (mut min_act, mut min_p, mut max_p)) =
            (sign_rhs, (0.0, f64::INFINITY, 0.0_f64));
        pos_bins.clear();
        let (cols, vals) = model.rows.slice(row);
        for (&col, &vb) in cols.iter().zip(vals) {
            let (coeff, cm) = (sign * f64::from_bits(vb), model.col_meta[col as usize]);
            let t_min = coeff * f64::from_bits(if coeff >= 0.0 { cm.lb } else { cm.ub });
            if !t_min.is_finite() {
                return;
            }
            min_act += t_min;
            if coeff > 1e-12 && model.is_free_binary(col as usize) && moved.contains(&col) {
                pos_bins.push((coeff, col));
                (min_p, max_p) = (min_p.min(coeff), max_p.max(coeff));
            }
        }
        if pos_bins.len() < 2 {
            return;
        }
        let tol = 1e-6 * (1.0 + rhs.abs() + min_act.abs() + max_p.abs());
        if min_act + 2.0 * min_p > rhs + tol {
            let cid = self.cliques.len() as u32;
            let members: Vec<u32> = pos_bins.iter().map(|&(_, c)| c).collect();
            for &c in &members {
                self.col_cliques[c as usize].push(cid);
            }
            self.cliques.push(members);
        } else if pos_bins.len() <= MAX_MIXED_CONFLICT_ROW_LEN && min_act + 2.0 * max_p > rhs + tol
        {
            pos_bins.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            for i in 0..pos_bins.len() {
                let (au, u) = pos_bins[i];
                if min_act + 2.0 * au <= rhs + tol {
                    break;
                }
                for &(av, v) in &pos_bins[(i + 1)..] {
                    if min_act + au + av <= rhs + tol {
                        break;
                    }
                    self.col_pairs[u as usize].push(v);
                    self.col_pairs[v as usize].push(u);
                }
            }
        }
    }

    fn sorted_conflicts_of(&self, col: u32, ops: &mut u64) -> Vec<u32> {
        let mut out = self.col_pairs[col as usize].clone();
        for &cid in &self.col_cliques[col as usize] {
            let clq = &self.cliques[cid as usize];
            *ops += clq.len() as u64;
            out.extend(clq.iter().copied().filter(|&v| v != col));
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}

type PivotChoice = (u32, Vec<u32>, Vec<(u32, Vec<(u32, u32)>)>);

fn pick_best_conflict_pivot(
    model: &SymmetryModel,
    gens: &[Vec<(u32, u32)>],
    conflicts: &PackingConflictTable,
    fixed_zero: &[bool],
    is_pivot: &[bool],
    ops: &mut u64,
) -> Option<PivotChoice> {
    let (mut vis, mut best) = (vec![false; model.num_cols()], None::<(usize, usize, u32)>);
    let mut moved: Vec<u32> = gens
        .iter()
        .flat_map(|g| g.iter().map(|&(u, _)| u))
        .filter(|&u| {
            let i = u as usize;
            model.is_free_binary(i) && !fixed_zero[i] && !is_pivot[i]
        })
        .collect();
    moved.sort_unstable();
    moved.dedup();

    for start in moved {
        if vis[start as usize] {
            continue;
        }
        let orb: Vec<u32> = close_under_gens(
            std::iter::once(start),
            gens,
            |w| model.is_free_binary(w as usize) && !fixed_zero[w as usize],
            ops,
        )
        .into_iter()
        .collect();
        for &w in &orb {
            vis[w as usize] = true;
        }
        if orb.len() < 2 {
            continue;
        }
        let (rep, rc) = (orb[0], conflicts.sorted_conflicts_of(orb[0], ops));
        let gain = orb
            .iter()
            .filter(|&&w| w != rep && rc.binary_search(&w).is_ok())
            .count();
        if gain > 0 && best.is_none_or(|b| (gain, orb.len()) > (b.0, b.1)) {
            best = Some((gain, orb.len(), rep));
        }
    }

    let piv = best?.2;
    let mut cmap: Vec<Option<Vec<(u32, u32)>>> = vec![None; model.num_cols()];
    let (mut orbit, mut q) = (vec![piv], VecDeque::from([piv]));
    cmap[piv as usize] = Some(Vec::new());
    while let Some(u) = q.pop_front() {
        let up = cmap[u as usize].clone().unwrap_or_default();
        for g in gens {
            *ops += 1;
            let w = VerifiedPerm::lookup(g, u);
            if cmap[w as usize].is_none() {
                let wp = VerifiedPerm::compose_cols(g, &up);
                *ops += wp.len() as u64;
                cmap[w as usize] = Some(wp);
                orbit.push(w);
                q.push_back(w);
            }
        }
    }
    let cosets = orbit
        .iter()
        .filter_map(|&w| cmap[w as usize].take().map(|p| (w, p)))
        .collect();
    Some((piv, orbit, cosets))
}

fn compute_schreier_stabilizer(
    piv: u32,
    orb: &[u32],
    cosets: &[(u32, Vec<(u32, u32)>)],
    gens: &[Vec<(u32, u32)>],
    ops: &mut u64,
) -> Vec<Vec<(u32, u32)>> {
    let (mut out, mut seen) = (Vec::new(), BTreeSet::new());
    for g in gens {
        if !g.is_empty() && VerifiedPerm::lookup(g, piv) == piv && seen.insert(g.clone()) {
            out.push(g.clone());
            if out.len() >= MAX_STAB_GENS {
                return out;
            }
        }
    }
    let mut cs: Vec<_> = cosets.iter().map(|(w, p)| (*w, p.as_slice())).collect();
    cs.sort_unstable_by_key(|&(w, _)| w);
    let get = |w: u32| {
        cs.binary_search_by_key(&w, |&(k, _)| k)
            .ok()
            .map(|i| cs[i].1)
    };
    let mut checks = 0usize;
    for &w in orb {
        let Some(uw) = get(w) else { continue };
        for g in gens {
            checks += 1;
            if checks > MAX_SCHREIER_CHECKS || out.len() >= MAX_STAB_GENS {
                return out;
            }
            let Some(ugw) = get(VerifiedPerm::lookup(g, w)) else {
                continue;
            };
            let guw = VerifiedPerm::compose_cols(g, uw);
            let h = VerifiedPerm::compose_cols(&VerifiedPerm::invert_cols(ugw), &guw);
            *ops += (guw.len() + h.len()).max(1) as u64;
            if !h.is_empty() && VerifiedPerm::lookup(&h, piv) == piv && seen.insert(h.clone()) {
                out.push(h);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::search::symmetry::build_symmetry_model;
    use crate::search::symmetry_detect::{detect_structural_symmetries, run_wl_refinement};
    use crate::solve::{SolveConfig, solve_mip};
    use crate::stats::SolveStatus;
    use crate::toggles::{Component, SolverToggles};

    fn identity_map(n: usize) -> PresolveMap {
        PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: vec![None; n],
            postsolve_ops: Vec::new(),
        }
    }

    fn make_directed_cycle_mip(n: usize) -> MipProblem {
        let vars = (0..n)
            .map(|i| Variable {
                name: format!("x{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -1.0,
            })
            .collect();
        let rows = (0..n)
            .map(|i| {
                let mut pairs = [(ColIdx(i as u32), 2.0), (ColIdx(((i + 1) % n) as u32), 1.0)];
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

    fn make_hamming_packing(dim: usize, rhs: f64) -> MipProblem {
        let n = 1usize << dim;
        let vars = (0..n)
            .map(|v| Variable {
                name: format!("x{v}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -1.0,
            })
            .collect();
        let rows = (0..n)
            .map(|u| {
                let mut cols: Vec<u32> = std::iter::once(u as u32)
                    .chain((0..dim).map(|b| (u ^ (1 << b)) as u32))
                    .collect();
                cols.sort_unstable();
                ConstraintRow {
                    name: format!("ball_{u}"),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs,
                    cols: cols.into_iter().map(ColIdx).collect(),
                    vals: vec![1.0; dim + 1],
                }
            })
            .collect();
        MipProblem::new(
            format!("hamming_f2_{dim}"),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    fn make_directed_cyclic_packing(n: usize) -> MipProblem {
        let vars = (0..n)
            .map(|i| Variable {
                name: format!("x{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -1.0,
            })
            .collect();
        let rows = (0..n)
            .map(|i| {
                let mut pairs = [
                    (ColIdx(i as u32), 3.0),
                    (ColIdx(((i + 1) % n) as u32), 2.0),
                    (ColIdx(((i + 2) % n) as u32), 1.0),
                ];
                pairs.sort_unstable_by_key(|p| p.0);
                ConstraintRow {
                    name: format!("cyc_{i}"),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 4.0,
                    cols: pairs.iter().map(|p| p.0).collect(),
                    vals: pairs.iter().map(|p| p.1).collect(),
                }
            })
            .collect();
        MipProblem::new(
            format!("dir_cyc_pack_{n}"),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    fn assert_sym_and_paranoia_match_opt(
        prob: &MipProblem,
        canon: Vec<f64>,
        noncanon: Vec<f64>,
        expected: f64,
    ) {
        let cfg_sym = SolveConfig {
            time_limit_s: 10.0,
            seed: 42,
            ..SolveConfig::default()
        };
        let mut no_sym = SolverToggles::default();
        no_sym.disable(Component::Symmetry);
        let cfg_nosym = SolveConfig {
            time_limit_s: 10.0,
            seed: 42,
            toggles: no_sym,
            ..SolveConfig::default()
        };
        let (r_sym, r_no) = (solve_mip(prob, &cfg_sym), solve_mip(prob, &cfg_nosym));
        assert_eq!(
            (r_sym.stats.status, r_no.stats.status),
            (SolveStatus::Optimal, SolveStatus::Optimal)
        );
        let (os, on) = (
            r_sym.stats.primal_bound.unwrap_or(f64::NAN),
            r_no.stats.primal_bound.unwrap_or(f64::NAN),
        );
        assert!((os - on).abs() <= 1e-9 && (os - expected).abs() <= 1e-9);
        for dbg_vals in [canon, noncanon] {
            let res = solve_mip(
                prob,
                &SolveConfig {
                    debug_solution: Some(DebugSolution::new(dbg_vals, 1e-6)),
                    ..cfg_sym.clone()
                },
            );
            assert_eq!(res.stats.status, SolveStatus::Optimal);
            assert!((res.stats.primal_bound.unwrap_or(0.0) - expected).abs() <= 1e-9);
        }
    }

    #[test]
    fn ir_detects_non_involution_cyclic_automorphism_and_verifies_rigorously() {
        let prob = make_directed_cycle_mip(5);
        let (lb, ub) = (vec![0.0; 5], vec![1.0; 5]);
        let Some(model) = build_symmetry_model(&prob, &lb, &ub) else {
            return;
        };
        let mut ops = 0u64;
        let Some((cc, rc)) = run_wl_refinement(&model, &mut ops, 100_000) else {
            return;
        };
        let gens = detect_ir_generators(&model, &cc, &rc, &mut ops);
        assert!(!gens.is_empty());
        for g in &gens {
            assert!(verify_permutation(&model, g.col_moves(), g.row_moves()));
        }
        assert_eq!(compute_vertex_orbit(0, &gens, model.num_cols()).len(), 5);
        let mut bad_prob = prob;
        bad_prob.vars[0].obj = -1.0001;
        let Some(bad_model) = build_symmetry_model(&bad_prob, &lb, &ub) else {
            return;
        };
        assert!(!verify_permutation(
            &bad_model,
            gens[0].col_moves(),
            gens[0].row_moves()
        ));
    }

    #[test]
    fn ir_lifts_256_class_cap_on_512_vertex_hamming_graph_and_is_deterministic() {
        let prob = make_hamming_packing(9, 1.0);
        let (lb, ub) = (vec![0.0; 512], vec![1.0; 512]);
        let Some(model) = build_symmetry_model(&prob, &lb, &ub) else {
            return;
        };
        let mut ops1 = 0u64;
        let Some((cc, rc)) = run_wl_refinement(&model, &mut ops1, 2_000_000) else {
            return;
        };
        let gens1 = detect_ir_generators(&model, &cc, &rc, &mut ops1);
        assert!(!gens1.is_empty());
        for g in &gens1 {
            assert!(verify_permutation(&model, g.col_moves(), g.row_moves()));
        }
        assert_eq!(compute_vertex_orbit(0, &gens1, model.num_cols()).len(), 512);

        let mut ops2 = 0u64;
        let Some((cc2, rc2)) = run_wl_refinement(&model, &mut ops2, 2_000_000) else {
            return;
        };
        let gens2 = detect_ir_generators(&model, &cc2, &rc2, &mut ops2);
        assert_eq!((ops1, gens1.len()), (ops2, gens2.len()));
        for (a, b) in gens1.iter().zip(gens2.iter()) {
            assert_eq!(
                (a.col_moves(), a.row_moves()),
                (b.col_moves(), b.row_moves())
            );
        }
        let mut tiny = 0u64;
        assert!(detect_ir_generators_with_budget(&model, &cc, &rc, &mut tiny, 50).is_empty());
        assert!(tiny > 0);
    }

    #[test]
    fn orbit_clique_fixing_preserves_exact_optimum_and_passes_paranoia() {
        let prob = make_hamming_packing(4, 1.0);
        let mut lp = LpProblem::from_mip(&prob, None, None);
        let Some(model) = build_symmetry_model(&prob, &lp.col_lb, &lp.col_ub) else {
            return;
        };
        let mut ops = 0u64;
        let Some((cc, rc)) = run_wl_refinement(&model, &mut ops, 500_000) else {
            return;
        };
        let ir_perms = detect_ir_generators(&model, &cc, &rc, &mut ops);
        assert_ne!(ir_perms.len(), 0);
        let (map, mut used, mut cl) = (
            identity_map(prob.num_vars()),
            vec![false; model.num_cols()],
            Vec::new(),
        );
        let out = apply_packing_stabilizer_orbit_fixing(
            &model,
            (&ir_perms, &[]),
            &mut used,
            &mut lp,
            (&map, None),
            &mut cl,
        );
        assert!(out.is_ok());
        let Ok(out) = out else { return };
        assert!(out.fixed_count >= 10 && !out.lex_pairs.is_empty());
        assert_sym_and_paranoia_match_opt(
            &prob,
            vec![
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
            vec![
                0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
            ],
            -2.0,
        );
    }

    #[test]
    fn directed_cyclic_packing_uses_ir_orbit_fixing_and_passes_paranoia() {
        let cyc = make_directed_cyclic_packing(7);
        let mut lp = LpProblem::from_mip(&cyc, None, None);
        let Some(model) = build_symmetry_model(&cyc, &lp.col_lb, &lp.col_ub) else {
            return;
        };
        let sym = detect_structural_symmetries(&model, &[false; 7]);
        assert!(
            sym.block_families.is_empty() && sym.involutions.is_empty() && !sym.ir_perms.is_empty()
        );
        let (map, mut used, mut cl) = (identity_map(7), vec![false; 7], Vec::new());
        let out = apply_packing_stabilizer_orbit_fixing(
            &model,
            (&sym.ir_perms, &[]),
            &mut used,
            &mut lp,
            (&map, None),
            &mut cl,
        );
        assert_eq!(out.map(|o| o.fixed_count), Ok(2));
        assert_sym_and_paranoia_match_opt(
            &cyc,
            vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            -3.0,
        );
    }

    #[test]
    fn non_packing_symmetry_does_not_inject_static_lex() {
        let prob = make_hamming_packing(4, 3.0);
        let mut lp = LpProblem::from_mip(&prob, None, None);
        let Some(model) = build_symmetry_model(&prob, &lp.col_lb, &lp.col_ub) else {
            return;
        };
        let mut ops = 0u64;
        let Some((cc, rc)) = run_wl_refinement(&model, &mut ops, 500_000) else {
            return;
        };
        let ir_perms = detect_ir_generators(&model, &cc, &rc, &mut ops);
        assert_ne!(ir_perms.len(), 0);
        let (map, mut used, mut cl) = (
            identity_map(prob.num_vars()),
            vec![false; model.num_cols()],
            Vec::new(),
        );
        let out = apply_packing_stabilizer_orbit_fixing(
            &model,
            (&ir_perms, &[]),
            &mut used,
            &mut lp,
            (&map, None),
            &mut cl,
        );
        assert!(out.is_ok());
        let Ok(out) = out else { return };
        assert_eq!((out.fixed_count, out.lex_pairs.len(), cl.len()), (0, 0, 0));
        assert!(used.iter().all(|&u| !u));
    }

    #[test]
    fn orbit_clique_fixing_is_bit_exact_repeatable_on_512_vertex_hamming_graph() {
        let prob = make_hamming_packing(9, 1.0);
        let run_once = || {
            let mut lp = LpProblem::from_mip(&prob, None, None);
            let model = build_symmetry_model(&prob, &lp.col_lb, &lp.col_ub)?;
            let sym = detect_structural_symmetries(&model, &vec![false; model.num_cols()]);
            if sym.ir_perms.is_empty() {
                return None;
            }
            let (map, mut used, mut cl) = (
                identity_map(prob.num_vars()),
                vec![false; model.num_cols()],
                Vec::new(),
            );
            let out = apply_packing_stabilizer_orbit_fixing(
                &model,
                (&sym.ir_perms, &sym.involutions),
                &mut used,
                &mut lp,
                (&map, None),
                &mut cl,
            )
            .ok()?;
            Some((out.fixed_count, out.lex_pairs, lp.col_ub, cl))
        };
        let (r1, r2) = (run_once(), run_once());
        assert!(r1.is_some() && r2.is_some());
        let (Some(r1), Some(r2)) = (r1, r2) else {
            return;
        };
        assert!(r1.0 >= 45, "expected >= 45 fixings on F_2^9, got {}", r1.0);
        assert_eq!(r1, r2);
    }
}
