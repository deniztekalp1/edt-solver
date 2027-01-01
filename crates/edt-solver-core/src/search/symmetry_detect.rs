//! 1-WL color refinement, verified involution search, interchangeable orbits,
//! block-family assembly, and paranoia symmetry checks.

#[cfg(feature = "paranoia")]
use crate::paranoia::DebugSolution;
#[cfg(feature = "paranoia")]
use crate::presolve::PresolveMap;
#[cfg(feature = "paranoia")]
use crate::problem::MipProblem;
use crate::search::BOUND_TOL;
use crate::search::symmetry::{SparseAdj, SymmetryModel, advance_stamp, hash_pairs_128};
use crate::search::symmetry_ir::{VerifiedPerm, detect_ir_generators};
use crate::search::symmetry_orbitope::order_block_binary_rows;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

const MAX_WL_ROUNDS: usize = 12;
const MAX_SYM_OPS: u64 = 6_000_000;
const MAX_SEED_CLASSES: usize = 24;
const MAX_INV_ATTEMPTS: usize = 96;
const UNMAPPED: u32 = u32::MAX;

/// Exact verified order-2 automorphism (involution) swapping disjoint column & row pairs.
#[derive(Debug, Clone)]
pub(super) struct VerifiedInvolution {
    pub(super) col_pairs: Vec<(u32, u32)>,
    pub(super) row_pairs: Vec<(u32, u32)>,
}

impl VerifiedInvolution {
    pub(super) fn stabilizes_bounds(&self, lb: &[f64], ub: &[f64]) -> bool {
        self.col_pairs.iter().all(|&(u, v)| {
            let (iu, iv) = (u as usize, v as usize);
            (lb[iu] - lb[iv]).abs() <= BOUND_TOL && (ub[iu] - ub[iv]).abs() <= BOUND_TOL
        })
    }

    pub(super) fn image_col(&self, col: u32) -> Option<u32> {
        self.col_pairs
            .iter()
            .find_map(|&(u, v)| (u == col).then_some(v).or_else(|| (v == col).then_some(u)))
    }
}

/// Verified `S_m` family of `m >= 2` disjoint isomorphic variable blocks.
#[derive(Debug, Clone)]
pub(super) struct BlockFamily {
    pub(super) blocks: Vec<Vec<u32>>,
    pub(super) full_blocks: Vec<Vec<u32>>,
    pub(super) all_block_cols: Vec<u32>,
    pub(super) num_packing_rows: usize,
    #[cfg(feature = "paranoia")]
    pub(super) star_involutions: Vec<VerifiedInvolution>,
}

#[derive(Debug, Default)]
pub(super) struct StructuralSymmetries {
    pub(super) block_families: Vec<BlockFamily>,
    pub(super) involutions: Vec<VerifiedInvolution>,
    pub(super) ir_perms: Vec<VerifiedPerm>,
}

/// Detects all exact interchangeable free `[0, 1]` binary column orbits.
pub(super) fn detect_interchangeable_orbits(model: &SymmetryModel) -> Vec<Vec<u32>> {
    let mut groups: BTreeMap<_, Vec<u32>> = BTreeMap::new();
    for j in (0..model.num_cols()).filter(|&j| model.is_free_binary(j)) {
        let (rows, vals) = model.cols.slice(j);
        groups
            .entry((model.col_meta[j], rows, vals))
            .or_default()
            .push(j as u32);
    }
    let mut orbits: Vec<Vec<u32>> = groups.into_values().filter(|o| o.len() >= 2).collect();
    orbits.sort_unstable_by_key(|o| o[0]);
    orbits
}

fn build_bijection(
    moves: impl Iterator<Item = (u32, u32)>,
    limit: usize,
    valid: impl Fn(usize, usize) -> bool,
) -> Option<BTreeMap<u32, u32>> {
    let (mut map, mut imgs) = (BTreeMap::new(), BTreeSet::new());
    for (u, v) in moves {
        let (iu, iv) = (u as usize, v as usize);
        if u == v
            || iu >= limit
            || iv >= limit
            || !valid(iu, iv)
            || map.insert(u, v).is_some()
            || !imgs.insert(v)
        {
            return None;
        }
    }
    imgs.iter().all(|v| map.contains_key(v)).then_some(map)
}

fn verify_maps(
    model: &SymmetryModel,
    cm: impl Iterator<Item = (u32, u32)>,
    rm: impl Iterator<Item = (u32, u32)>,
) -> bool {
    let Some(cmap) = build_bijection(cm, model.num_cols(), |a, b| {
        model.col_meta[a] == model.col_meta[b]
    }) else {
        return false;
    };
    let Some(rmap) = build_bijection(rm, model.num_rows(), |_, _| true) else {
        return false;
    };
    if cmap.is_empty() {
        return false;
    }
    let mut affected: BTreeSet<u32> = rmap.keys().copied().collect();
    affected.extend(
        cmap.keys()
            .flat_map(|&c| model.cols.slice(c as usize).0.iter().copied()),
    );
    let mut perm = Vec::new();
    affected.into_iter().all(|ru| {
        let (r, r2) = (ru as usize, rmap.get(&ru).copied().unwrap_or(ru) as usize);
        let ((c1, v1), (c2, v2)) = (model.rows.slice(r), model.rows.slice(r2));
        if model.row_bounds[r] != model.row_bounds[r2] || c1.len() != c2.len() {
            return false;
        }
        perm.clear();
        perm.extend(
            c1.iter()
                .zip(v1)
                .map(|(&c, &vb)| (cmap.get(&c).copied().unwrap_or(c), vb)),
        );
        perm.sort_unstable();
        perm.iter()
            .zip(c2.iter().zip(v2))
            .all(|(&(pc, pv), (&k, &v))| pc == k && pv == v)
    })
}

/// Bit-exact MIP involution verifier.
#[must_use]
pub(super) fn verify_involution(
    model: &SymmetryModel,
    cp: &[(u32, u32)],
    rp: &[(u32, u32)],
) -> bool {
    verify_maps(
        model,
        cp.iter().flat_map(|&(u, v)| [(u, v), (v, u)]),
        rp.iter().flat_map(|&(a, b)| [(a, b), (b, a)]),
    )
}

/// Bit-exact MIP automorphism verifier.
#[must_use]
pub(super) fn verify_permutation(
    model: &SymmetryModel,
    cm: &[(u32, u32)],
    rm: &[(u32, u32)],
) -> bool {
    verify_maps(model, cm.iter().copied(), rm.iter().copied())
}

fn assign_dense_colors<K: Ord>(mut keys: Vec<(K, usize)>, out: &mut [u32]) -> usize {
    keys.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut c = 0u32;
    for i in 0..keys.len() {
        c += u32::from(i > 0 && keys[i].0 != keys[i - 1].0);
        out[keys[i].1] = c;
    }
    usize::from(!keys.is_empty()) * (c as usize + 1)
}

fn has_nontrivial_bin_class(
    model: &SymmetryModel,
    cc: &[u32],
    num_c: usize,
    excl: Option<(&[bool], &[bool])>,
) -> bool {
    let mut counts = vec![0u32; num_c];
    (0..model.num_cols()).any(|j| {
        model.is_free_binary(j) && !excl.is_some_and(|(a, b)| a[j] || b[j]) && {
            let s = &mut counts[cc[j] as usize];
            *s += 1;
            *s >= 2
        }
    })
}

fn wl_refine_side(
    adj: &SparseAdj,
    sc: &mut [u32],
    nc: &[u32],
    pairs: &mut Vec<(u32, u64)>,
    ops: &mut u64,
) -> usize {
    let keys: Vec<_> = (0..adj.len())
        .map(|i| {
            let (ns, vs) = adj.slice(i);
            pairs.clear();
            pairs.extend(ns.iter().zip(vs).map(|(&n, &vb)| (nc[n as usize], vb)));
            pairs.sort_unstable();
            *ops += (pairs.len() as u64) + 1;
            ((sc[i], hash_pairs_128(sc[i], pairs)), i)
        })
        .collect();
    assign_dense_colors(keys, sc)
}

/// Runs work-budgeted exact 1-WL color refinement on the bipartite variable-constraint graph.
pub(super) fn run_wl_refinement(
    model: &SymmetryModel,
    ops: &mut u64,
    max_ops: u64,
) -> Option<(Vec<u32>, Vec<u32>)> {
    let (n, m) = (model.num_cols(), model.num_rows());
    let (mut cc, mut rc) = (vec![0u32; n], vec![0u32; m]);
    let mut num_cc = assign_dense_colors(
        (0..n)
            .map(|j| ((model.col_meta[j], model.cols.deg(j)), j))
            .collect(),
        &mut cc,
    );
    *ops += (n + m) as u64;
    if !has_nontrivial_bin_class(model, &cc, num_cc, None) {
        return None;
    }
    let mut num_rc = assign_dense_colors(
        (0..m)
            .map(|r| ((model.row_bounds[r], model.rows.deg(r)), r))
            .collect(),
        &mut rc,
    );
    let mut pairs = Vec::new();
    for _ in 0..MAX_WL_ROUNDS {
        if *ops >= max_ops {
            break;
        }
        let nrc = wl_refine_side(&model.rows, &mut rc, &cc, &mut pairs, ops);
        let ncc = wl_refine_side(&model.cols, &mut cc, &rc, &mut pairs, ops);
        if !has_nontrivial_bin_class(model, &cc, ncc, None) {
            return None;
        }
        if nrc == num_rc && ncc == num_cc {
            break;
        }
        (num_rc, num_cc) = (nrc, ncc);
    }
    Some((cc, rc))
}

fn select_seed_classes(model: &SymmetryModel, cc: &[u32], inter: &[bool]) -> Vec<Vec<usize>> {
    let mut classes: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (j, &c) in cc.iter().enumerate() {
        classes.entry(c).or_default().push(j);
    }
    let mut ranked: Vec<_> = classes
        .into_values()
        .filter(|cs| {
            (2..=256).contains(&cs.len())
                && model.cols.deg(cs[0]) > 0
                && !cs.iter().all(|&j| inter[j])
        })
        .map(|cs| {
            (
                !cs.iter().any(|&j| model.is_free_binary(j)),
                cs.len(),
                usize::MAX - model.cols.deg(cs[0]),
                cs,
            )
        })
        .collect();
    ranked.sort_unstable_by(|a, b| (a.0, a.1, a.2, a.3[0]).cmp(&(b.0, b.1, b.2, b.3[0])));
    ranked.into_iter().map(|t| t.3).collect()
}

pub(super) fn detect_structural_symmetries(
    model: &SymmetryModel,
    inter: &[bool],
) -> StructuralSymmetries {
    let mut ops = 0u64;
    let Some((cc, rc)) = run_wl_refinement(model, &mut ops, MAX_SYM_OPS / 2) else {
        crate::work::add(ops.max(1));
        return StructuralSymmetries::default();
    };
    let mut ctx = SeedSearchCtx {
        ws: InvolutionWork::new(model.num_cols(), model.num_rows()),
        covered: vec![false; model.num_cols()],
        ops,
        attempts: 0,
        out: StructuralSymmetries::default(),
    };
    let mut explored = 0usize;
    for cls in select_seed_classes(model, &cc, inter) {
        if explored >= MAX_SEED_CLASSES
            || ctx.ops >= MAX_SYM_OPS
            || ctx.attempts >= MAX_INV_ATTEMPTS
        {
            break;
        }
        if !cls.iter().all(|&c| ctx.covered[c]) {
            explored += 1;
            explore_seed_class(model, (&cc, &rc), &cls, &mut ctx);
        }
    }
    let num_cc = cc.iter().copied().max().unwrap_or(0) as usize + 1;
    if has_nontrivial_bin_class(model, &cc, num_cc, Some((inter, &ctx.covered))) {
        ctx.out.ir_perms = detect_ir_generators(model, &cc, &rc, &mut ctx.ops);
    }
    crate::work::add(ctx.ops.max(1));
    ctx.out
}

struct SideMap {
    img: Vec<u32>,
    touched: Vec<usize>,
    q: Vec<usize>,
    head: usize,
}

impl SideMap {
    fn new(n: usize) -> Self {
        Self {
            img: vec![UNMAPPED; n],
            touched: Vec::new(),
            q: Vec::new(),
            head: 0,
        }
    }

    fn reset(&mut self) {
        for i in self.touched.drain(..) {
            self.img[i] = UNMAPPED;
        }
        self.q.clear();
        self.head = 0;
    }

    fn pop(&mut self) -> Option<(usize, usize)> {
        (self.head < self.q.len()).then(|| {
            let a = self.q[self.head];
            self.head += 1;
            (a, self.img[a] as usize)
        })
    }

    fn map(&mut self, a: usize, b: usize) -> bool {
        let (ma, mb) = (self.img[a], self.img[b]);
        if ma != UNMAPPED || mb != UNMAPPED {
            return ma == b as u32 && mb == a as u32;
        }
        self.img[a] = b as u32;
        self.touched.push(a);
        if a != b {
            self.img[b] = a as u32;
            self.touched.push(b);
            self.q.push(a);
        }
        true
    }

    fn extract_pairs(&self) -> Vec<(u32, u32)> {
        let mut p: Vec<_> = self
            .touched
            .iter()
            .filter_map(|&i| (i < self.img[i] as usize).then_some((i as u32, self.img[i])))
            .collect();
        p.sort_unstable();
        p
    }
}

struct InvolutionWork {
    cols: SideMap,
    rows: SideMap,
    row_mark: Vec<u32>,
    stamp: u32,
}

impl InvolutionWork {
    fn new(nc: usize, nr: usize) -> Self {
        Self {
            cols: SideMap::new(nc),
            rows: SideMap::new(nr),
            row_mark: vec![0; nr],
            stamp: 1,
        }
    }

    fn next_stamp(&mut self) -> u32 {
        advance_stamp(&mut self.stamp, &mut self.row_mark, &mut [])
    }
}

struct SeedSearchCtx {
    ws: InvolutionWork,
    covered: Vec<bool>,
    ops: u64,
    attempts: usize,
    out: StructuralSymmetries,
}

fn explore_seed_class(
    model: &SymmetryModel,
    colors: (&[u32], &[u32]),
    cls: &[usize],
    ctx: &mut SeedSearchCtx,
) {
    let (mut consumed, mut fails, mut found) = (vec![false; cls.len()], 0usize, 0usize);
    for i in 0..cls.len() {
        if consumed[i] || ctx.covered[cls[i]] {
            continue;
        }
        if ctx.ops >= MAX_SYM_OPS || ctx.attempts >= MAX_INV_ATTEMPTS || (found == 0 && fails >= 12)
        {
            break;
        }
        consumed[i] = true;
        let (s0, mut invs, mut streak) = (cls[i], Vec::new(), 0usize);
        for k in (i + 1)..cls.len() {
            if consumed[k] || ctx.ops >= MAX_SYM_OPS || ctx.attempts >= MAX_INV_ATTEMPTS {
                break;
            }
            ctx.attempts += 1;
            if let Some(inv) = find_involution(model, colors, s0, cls[k], &mut ctx.ws, &mut ctx.ops)
            {
                (consumed[k], streak, found) = (true, 0, found + 1);
                invs.push(inv);
            } else {
                (streak, fails) = (streak + 1, fails + 1);
                if (streak >= 8 && invs.is_empty()) || (found == 0 && fails >= 12) {
                    break;
                }
            }
        }
        let (fams, res) = assemble_block_families(model, invs);
        for fam in fams {
            for &c in &fam.all_block_cols {
                ctx.covered[c as usize] = true;
            }
            ctx.out.block_families.push(fam);
        }
        for inv in res {
            for &(u, v) in &inv.col_pairs {
                (ctx.covered[u as usize], ctx.covered[v as usize]) = (true, true);
            }
            ctx.out.involutions.push(inv);
        }
    }
}

fn find_involution(
    model: &SymmetryModel,
    colors: (&[u32], &[u32]),
    seed_a: usize,
    seed_b: usize,
    ws: &mut InvolutionWork,
    ops: &mut u64,
) -> Option<VerifiedInvolution> {
    let (cc, rc) = colors;
    if seed_a == seed_b || cc[seed_a] != cc[seed_b] {
        return None;
    }
    ws.cols.reset();
    ws.rows.reset();
    if !ws.cols.map(seed_a, seed_b) {
        return None;
    }
    let cap = (*ops).saturating_add(1_500_000).min(MAX_SYM_OPS);
    loop {
        if *ops >= cap {
            return None;
        }
        let ok = if let Some(pair) = ws.cols.pop() {
            collect_unmapped_diff(&model.cols, pair, rc, &mut ws.rows, ops).is_some_and(
                |(uu, vu)| {
                    match_buckets(uu, vu, |su, sv| {
                        if su.len() == 1 {
                            ws.rows.map(su[0].2, sv[0].2)
                        } else {
                            match_tied_rows(model, su, sv, ws, ops)
                        }
                    })
                },
            )
        } else if let Some(pair) = ws.rows.pop() {
            collect_unmapped_diff(&model.rows, pair, cc, &mut ws.cols, ops).is_some_and(
                |(uu, vu)| {
                    match_buckets(uu, vu, |su, sv| {
                        if su.len() == 1 {
                            ws.cols.map(su[0].2, sv[0].2)
                        } else {
                            match_tied_cols(model, su, sv, ws, ops)
                        }
                    })
                },
            )
        } else {
            break;
        };
        if !ok {
            return None;
        }
    }
    let (col_pairs, row_pairs) = (ws.cols.extract_pairs(), ws.rows.extract_pairs());
    *ops += (col_pairs.len() + row_pairs.len()) as u64;
    (!col_pairs.is_empty() && verify_involution(model, &col_pairs, &row_pairs)).then_some(
        VerifiedInvolution {
            col_pairs,
            row_pairs,
        },
    )
}

type BucketItem = (u32, u64, usize);

fn collect_side_unmapped(
    adj: &SparseAdj,
    src: usize,
    dst: usize,
    nbr_c: &[u32],
    side: &mut SideMap,
    fix_shared: bool,
) -> Option<Vec<BucketItem>> {
    let (ids, vals) = adj.slice(src);
    let mut unm = Vec::new();
    for (&id_u32, &vb) in ids.iter().zip(vals) {
        let id = id_u32 as usize;
        if adj.has_entry(dst, id_u32, vb) {
            if fix_shared && !side.map(id, id) {
                return None;
            }
        } else if side.img[id] == UNMAPPED {
            unm.push((nbr_c[id], vb, id));
        } else if !adj.has_entry(dst, side.img[id], vb) {
            return None;
        }
    }
    Some(unm)
}

fn collect_unmapped_diff(
    adj: &SparseAdj,
    pair: (usize, usize),
    nbr_c: &[u32],
    side: &mut SideMap,
    ops: &mut u64,
) -> Option<(Vec<BucketItem>, Vec<BucketItem>)> {
    let (a, b) = pair;
    *ops += (adj.deg(a) as u64) + 1;
    if adj.deg(a) != adj.deg(b) {
        return None;
    }
    let ua = collect_side_unmapped(adj, a, b, nbr_c, side, true)?;
    let ub = collect_side_unmapped(adj, b, a, nbr_c, side, false)?;
    Some((ua, ub))
}

fn match_buckets(
    mut left: Vec<BucketItem>,
    mut right: Vec<BucketItem>,
    mut match_group: impl FnMut(&[BucketItem], &[BucketItem]) -> bool,
) -> bool {
    if left.len() != right.len() {
        return false;
    }
    left.sort_unstable();
    right.sort_unstable();
    let mut idx = 0usize;
    while idx < left.len() {
        let key = (left[idx].0, left[idx].1);
        let end = (idx + 1..left.len())
            .find(|&t| (left[t].0, left[t].1) != key)
            .unwrap_or(left.len());
        if (idx..end).any(|t| (right[t].0, right[t].1) != key)
            || !match_group(&left[idx..end], &right[idx..end])
        {
            return false;
        }
        idx = end;
    }
    true
}

fn mapped_sig(
    adj: &SparseAdj,
    node: usize,
    use_img: bool,
    img: &[u32],
    buf: &mut Vec<(u32, u64)>,
) -> u64 {
    let (ids, vals) = adj.slice(node);
    buf.clear();
    buf.extend(ids.iter().zip(vals).filter_map(|(&n, &vb)| {
        let im = img[n as usize];
        (im != UNMAPPED).then_some((if use_img { im } else { n }, vb))
    }));
    buf.sort_unstable();
    hash_pairs_128(0, buf).0
}

fn pair_by_sig(
    u_slice: &[BucketItem],
    v_slice: &[BucketItem],
    side: &mut SideMap,
    mut sig_fn: impl FnMut(usize, bool) -> (u64, u64),
) -> bool {
    let mut uk: Vec<_> = u_slice
        .iter()
        .map(|&(_, _, id)| (sig_fn(id, true), id))
        .collect();
    let mut vk: Vec<_> = v_slice
        .iter()
        .map(|&(_, _, id)| (sig_fn(id, false), id))
        .collect();
    uk.sort_unstable();
    vk.sort_unstable();
    uk.iter()
        .zip(&vk)
        .all(|(&(ku, u), &(kv, v))| ku == kv && side.map(u, v))
}

fn for_row_two_hop(
    model: &SymmetryModel,
    r: usize,
    ci: &[u32],
    ops: &mut u64,
    mut f: impl FnMut(u32, u64, u64),
) {
    if model.rows.deg(r) > 128 {
        return;
    }
    let (rc, rv) = model.rows.slice(r);
    for (&cu, &vc) in rc.iter().zip(rv) {
        let (c, deg) = (cu as usize, model.cols.deg(cu as usize));
        if (ci[c] == UNMAPPED || ci[c] == cu) && deg <= 32 {
            let (cr, cv) = model.cols.slice(c);
            for (&r2, &v2) in cr.iter().zip(cv) {
                f(r2, vc, v2);
            }
            *ops += deg as u64;
        }
    }
}

fn match_tied_rows(
    model: &SymmetryModel,
    u_slice: &[BucketItem],
    v_slice: &[BucketItem],
    ws: &mut InvolutionWork,
    ops: &mut u64,
) -> bool {
    let two_hop = u_slice.len() <= 8_192 && *ops < MAX_SYM_OPS;
    let shared = if two_hop {
        let (s_ex, s_u, s_b) = (ws.next_stamp(), ws.next_stamp(), ws.next_stamp());
        for &(_, _, r) in u_slice.iter().chain(v_slice) {
            ws.row_mark[r] = s_ex;
        }
        let (ci, ri, rm) = (&ws.cols.img, &ws.rows.img, &mut ws.row_mark);
        for &(_, _, r) in u_slice {
            for_row_two_hop(model, r, ci, ops, |r2, _, _| {
                let i = r2 as usize;
                if rm[i] != s_ex && (ri[i] == UNMAPPED || ri[i] == r2) {
                    rm[i] = s_u;
                }
            });
        }
        for &(_, _, r) in v_slice {
            for_row_two_hop(model, r, ci, ops, |r2, _, _| {
                if rm[r2 as usize] == s_u {
                    rm[r2 as usize] = s_b;
                }
            });
        }
        s_b
    } else {
        0
    };
    let (mut buf, mut nbrs, ci, rm) = (Vec::new(), Vec::new(), &ws.cols.img, &ws.row_mark);
    pair_by_sig(u_slice, v_slice, &mut ws.rows, |r, use_img| {
        let h1 = mapped_sig(&model.rows, r, use_img, ci, &mut buf);
        let h2 = if two_hop {
            nbrs.clear();
            for_row_two_hop(model, r, ci, ops, |r2, vc, cv| {
                if r2 as usize != r && rm[r2 as usize] == shared {
                    nbrs.push((r2, vc ^ cv.rotate_left(11)));
                }
            });
            nbrs.sort_unstable();
            hash_pairs_128(1, &nbrs).0
        } else {
            0
        };
        (h1, h2)
    })
}

fn match_tied_cols(
    model: &SymmetryModel,
    u_slice: &[BucketItem],
    v_slice: &[BucketItem],
    ws: &mut InvolutionWork,
    ops: &mut u64,
) -> bool {
    let (s_u, s_b) = (ws.next_stamp(), ws.next_stamp());
    for &(_, _, c) in u_slice {
        for &r in model.cols.slice(c).0 {
            if ws.rows.img[r as usize] == UNMAPPED {
                ws.row_mark[r as usize] = s_u;
            }
        }
        *ops += model.cols.deg(c) as u64;
    }
    for &(_, _, c) in v_slice {
        for &r in model.cols.slice(c).0 {
            if ws.row_mark[r as usize] == s_u {
                ws.row_mark[r as usize] = s_b;
            }
        }
        *ops += model.cols.deg(c) as u64;
    }
    let (mut buf, ri, rm) = (Vec::new(), &ws.rows.img, &ws.row_mark);
    pair_by_sig(u_slice, v_slice, &mut ws.cols, |c, use_img| {
        let h1 = mapped_sig(&model.cols, c, use_img, ri, &mut buf);
        let (rows, vals) = model.cols.slice(c);
        buf.clear();
        buf.extend(
            rows.iter()
                .zip(vals)
                .filter(|&(&r, _)| rm[r as usize] == s_b)
                .map(|(&r, &v)| (r, v)),
        );
        buf.sort_unstable();
        (h1, hash_pairs_128(1, &buf).0)
    })
}

fn inv_pair_map(pairs: &[(u32, u32)]) -> BTreeMap<u32, u32> {
    pairs.iter().flat_map(|&(u, v)| [(u, v), (v, u)]).collect()
}

fn assemble_block_families(
    model: &SymmetryModel,
    invs: Vec<VerifiedInvolution>,
) -> (Vec<BlockFamily>, Vec<VerifiedInvolution>) {
    let mut by_len: BTreeMap<usize, Vec<VerifiedInvolution>> = BTreeMap::new();
    for inv in invs {
        by_len.entry(inv.col_pairs.len()).or_default().push(inv);
    }
    let (mut families, mut residuals) = (Vec::new(), Vec::new());
    for (blen, grp) in by_len {
        let (mut used, mut star) = (vec![false; grp.len()], Vec::new());
        for i in 0..grp.len() {
            if used[i] {
                continue;
            }
            let supp_i: BTreeSet<u32> =
                grp[i].col_pairs.iter().flat_map(|&(u, v)| [u, v]).collect();
            let (mut cidx, mut center) = (vec![i], None::<BTreeSet<u32>>);
            for (j, gj) in grp.iter().enumerate().skip(i + 1) {
                if used[j] {
                    continue;
                }
                let inter: BTreeSet<u32> = gj
                    .col_pairs
                    .iter()
                    .flat_map(|&(u, v)| [u, v])
                    .filter(|c| supp_i.contains(c))
                    .collect();
                if inter.len() == blen && center.as_ref().is_none_or(|c| *c == inter) {
                    center.get_or_insert(inter);
                    cidx.push(j);
                }
            }
            let cluster: Vec<_> = cidx.iter().map(|&k| grp[k].clone()).collect();
            if let Some(fam) = build_single_block_family(model, &cluster, center.as_ref())
                && (fam.blocks.len() >= 3 || fam.num_packing_rows > 0)
            {
                for &k in &cidx {
                    used[k] = true;
                }
                families.push(fam);
            } else {
                used[i] = true;
                let has_bin = grp[i].col_pairs.iter().any(|&(u, v)| {
                    model.is_free_binary(u as usize) && model.is_free_binary(v as usize)
                });
                if has_bin {
                    star.push(grp[i].clone());
                }
            }
        }
        expand_star_conjugates(model, &star, &mut residuals);
    }
    families.sort_unstable_by_key(|f| {
        Reverse((
            f.num_packing_rows.min(f.blocks.len().saturating_sub(1)),
            f.blocks.len(),
            f.all_block_cols.len(),
        ))
    });
    (families, residuals)
}

fn expand_star_conjugates(
    model: &SymmetryModel,
    star: &[VerifiedInvolution],
    out: &mut Vec<VerifiedInvolution>,
) {
    let mut seen: BTreeSet<Vec<(u32, u32)>> = BTreeSet::new();
    for inv in star {
        if seen.insert(inv.col_pairs.clone()) {
            out.push(inv.clone());
        }
    }
    let lim = star.len().min(12);
    for a in 0..lim {
        for b in (a + 1)..lim {
            if out.len() >= 96 {
                return;
            }
            let col_pairs = conjugate_pairs(&star[a].col_pairs, &star[b].col_pairs);
            let row_pairs = conjugate_pairs(&star[a].row_pairs, &star[b].row_pairs);
            if !col_pairs.is_empty()
                && verify_involution(model, &col_pairs, &row_pairs)
                && seen.insert(col_pairs.clone())
            {
                out.push(VerifiedInvolution {
                    col_pairs,
                    row_pairs,
                });
            }
        }
    }
}

fn conjugate_pairs(pa: &[(u32, u32)], pb: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let (ma, mb) = (inv_pair_map(pa), inv_pair_map(pb));
    let get = |m: &BTreeMap<u32, u32>, x: u32| m.get(&x).copied().unwrap_or(x);
    let dom: BTreeSet<u32> = ma.keys().chain(mb.keys()).copied().collect();
    dom.into_iter()
        .filter_map(|x| {
            let y = get(&ma, get(&mb, get(&ma, x)));
            (x < y).then_some((x, y))
        })
        .collect()
}

fn build_single_block_family(
    model: &SymmetryModel,
    invs: &[VerifiedInvolution],
    center: Option<&BTreeSet<u32>>,
) -> Option<BlockFamily> {
    let block0: Vec<u32> = center.map_or_else(
        || invs[0].col_pairs.iter().map(|&(u, _)| u).collect(),
        |s| s.iter().copied().collect(),
    );
    if block0.is_empty() {
        return None;
    }
    let (mut seen, mut full_blocks) = (
        block0.iter().copied().collect::<BTreeSet<_>>(),
        vec![block0],
    );
    for inv in invs {
        let map = inv_pair_map(&inv.col_pairs);
        let blk: Option<Vec<u32>> = full_blocks[0]
            .iter()
            .map(|c0| map.get(c0).copied().filter(|&ck| seen.insert(ck)))
            .collect();
        full_blocks.push(blk?);
    }
    let bin_pos: Vec<usize> = (0..full_blocks[0].len())
        .filter(|&t| {
            full_blocks
                .iter()
                .all(|b| model.is_free_binary(b[t] as usize))
        })
        .collect();
    if bin_pos.is_empty() {
        return None;
    }
    let (ordered, num_packing_rows) = order_block_binary_rows(model, &full_blocks, &bin_pos);
    let blocks = full_blocks
        .iter()
        .map(|fb| ordered.iter().map(|&t| fb[t]).collect())
        .collect();
    let all_block_cols = full_blocks.iter().flatten().copied().collect();
    Some(BlockFamily {
        blocks,
        full_blocks,
        all_block_cols,
        num_packing_rows,
        #[cfg(feature = "paranoia")]
        star_involutions: invs.to_vec(),
    })
}

#[cfg(feature = "paranoia")]
pub(super) struct ParanoiaSymCtx<'a> {
    pub(super) reduced: &'a MipProblem,
    pub(super) root_lb: &'a [f64],
    pub(super) root_ub: &'a [f64],
    pub(super) x_red: &'a [f64],
    pub(super) orig_obj: f64,
    pub(super) tol: f64,
}

#[cfg(feature = "paranoia")]
pub(super) fn verify_debug_sol_under_symmetries(
    reduced: &MipProblem,
    bounds: (&[f64], &[f64]),
    paranoia: (&PresolveMap, &DebugSolution),
    orbits: &[Vec<u32>],
    structural: &StructuralSymmetries,
) {
    let ((root_lb, root_ub), (map, dbg)) = (bounds, paranoia);
    let x_red = dbg.project(&map.reduced_to_orig).values;
    let ctx = ParanoiaSymCtx {
        reduced,
        root_lb,
        root_ub,
        x_red: &x_red,
        orig_obj: reduced.eval_obj(&x_red),
        tol: dbg.tol,
    };
    for w in orbits.iter().flat_map(|o| o.windows(2)) {
        verify_single_generator_on_debug_sol(&ctx, &[(w[0], w[1])], "interchangeable_orbit");
    }
    for inv in structural
        .block_families
        .iter()
        .flat_map(|f| &f.star_involutions)
    {
        verify_single_generator_on_debug_sol(&ctx, &inv.col_pairs, "block_family_star_involution");
    }
    for inv in &structural.involutions {
        verify_single_generator_on_debug_sol(&ctx, &inv.col_pairs, "general_involution");
    }
    for perm in &structural.ir_perms {
        let mut xp = ctx.x_red.to_vec();
        for &(u, v) in perm.col_moves() {
            xp[v as usize] = ctx.x_red[u as usize];
        }
        check_permuted_debug_sol(&ctx, &xp, "ir_automorphism");
    }
}

#[cfg(feature = "paranoia")]
pub(super) fn verify_single_generator_on_debug_sol(
    ctx: &ParanoiaSymCtx<'_>,
    pairs: &[(u32, u32)],
    label: &str,
) {
    let mut xp = ctx.x_red.to_vec();
    for &(u, v) in pairs {
        xp.swap(u as usize, v as usize);
    }
    check_permuted_debug_sol(ctx, &xp, label);
}

#[cfg(feature = "paranoia")]
fn check_permuted_debug_sol(ctx: &ParanoiaSymCtx<'_>, x_perm: &[f64], label: &str) {
    let perm_obj = ctx.reduced.eval_obj(x_perm);
    let obj_tol = (ctx.tol * 10.0).max(1e-5) * (1.0 + ctx.orig_obj.abs());
    assert!(
        (perm_obj - ctx.orig_obj).abs() <= obj_tol,
        "PARANOIA: symmetry {label} changed debug_sol objective: {} -> {perm_obj}",
        ctx.orig_obj
    );
    for j in 0..ctx.reduced.num_vars() {
        let (x, lo, hi) = (x_perm[j], ctx.root_lb[j], ctx.root_ub[j]);
        assert!(
            x + ctx.tol >= lo && x - ctx.tol <= hi,
            "PARANOIA: symmetry {label} violated bound on col={j}: x_perm={x} not in [{lo}, {hi}]"
        );
    }
    for (r_idx, row) in ctx.reduced.rows.iter().enumerate() {
        if row.sense == crate::problem::RowSense::Free {
            continue;
        }
        let act: f64 = row
            .cols
            .iter()
            .zip(&row.vals)
            .map(|(&c, &a)| a * x_perm[c.as_usize()])
            .sum();
        assert!(
            !row.lhs.is_finite() || act + ctx.tol * 1.0_f64.max(row.lhs.abs()) >= row.lhs,
            "PARANOIA: symmetry {label} violated row {r_idx} LHS: act={act} < {}",
            row.lhs
        );
        assert!(
            !row.rhs.is_finite() || act - ctx.tol * 1.0_f64.max(row.rhs.abs()) <= row.rhs,
            "PARANOIA: symmetry {label} violated row {r_idx} RHS: act={act} > {}",
            row.rhs
        );
    }
}
