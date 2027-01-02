//! Verified exact symmetry detection, unified lex/orbitope propagation, and orbital branching.

use crate::lp::LpProblem;
use crate::paranoia::DebugSolution;
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, RowSense, VarType};
use crate::row_activity::RowActBaseline;
use crate::search::BOUND_TOL;
use crate::search::conflict::ConflictPool;
use crate::search::fbbt::FbbtWork;
#[cfg(feature = "paranoia")]
use crate::search::symmetry_detect::verify_debug_sol_under_symmetries;
use crate::search::symmetry_detect::{
    BlockFamily, VerifiedInvolution, detect_interchangeable_orbits, detect_structural_symmetries,
};
use crate::search::symmetry_ir::apply_packing_stabilizer_orbit_fixing;
use crate::search::symmetry_orbitope::{apply_root_orbitope_fixings, run_root_orbitope_cascade};
use crate::search::types::BoundChange;
use std::collections::BTreeSet;

const MAX_SYM_INIT_CLAUSES: usize = 256;

#[inline]
#[must_use]
pub(super) fn canon_f64_bits(x: f64) -> u64 {
    if x == 0.0 {
        0.0_f64.to_bits()
    } else {
        x.to_bits()
    }
}

#[inline]
pub(super) const fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
pub(super) fn hash_pairs_128(base: u32, pairs: &[(u32, u64)]) -> (u64, u64) {
    let n = pairs.len() as u64;
    let mut h1 = mix64(u64::from(base) ^ (n << 32) ^ 0x9e37_79b9_7f4a_7c15);
    let mut h2 = mix64(u64::from(base).wrapping_mul(0x517c_c1b7_2722_0a95) ^ n);
    for &(c, vb) in pairs {
        h1 = mix64(h1.wrapping_mul(0x9e37_79b1_85eb_ca87) ^ mix64((u64::from(c) << 32) ^ vb));
        h2 = mix64(
            h2.wrapping_mul(0xc2b2_ae3d_27d4_eb4f) ^ mix64(vb.rotate_left(19) ^ u64::from(c)),
        );
    }
    (h1, h2)
}

#[inline]
pub(super) fn advance_stamp(stamp: &mut u32, a: &mut [u32], b: &mut [u32]) -> u32 {
    *stamp = stamp.wrapping_add(1);
    if *stamp == 0 {
        a.fill(0);
        b.fill(0);
        *stamp = 1;
    }
    *stamp
}

/// Bit-exact column metadata for automorphism invariance checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct ColMeta {
    pub(super) obj: u64,
    pub(super) lb: u64,
    pub(super) ub: u64,
    pub(super) ty: u8,
}

/// Compressed sparse adjacency list with canonical IEEE-754 value bit patterns.
#[derive(Debug)]
pub(super) struct SparseAdj {
    pub(super) starts: Vec<usize>,
    pub(super) ids: Vec<u32>,
    pub(super) val_bits: Vec<u64>,
}

impl SparseAdj {
    #[inline]
    pub(super) fn len(&self) -> usize {
        self.starts.len().saturating_sub(1)
    }

    #[inline]
    pub(super) fn deg(&self, i: usize) -> usize {
        self.starts[i + 1] - self.starts[i]
    }

    #[inline]
    pub(super) fn slice(&self, i: usize) -> (&[u32], &[u64]) {
        let (s, e) = (self.starts[i], self.starts[i + 1]);
        (&self.ids[s..e], &self.val_bits[s..e])
    }

    #[inline]
    pub(super) fn has_entry(&self, i: usize, target: u32, vb: u64) -> bool {
        let (ids, vals) = self.slice(i);
        ids.binary_search(&target).is_ok_and(|o| vals[o] == vb)
    }
}

/// Bit-exact canonical sparse bipartite model of `(reduced, root_lb, root_ub)`.
#[derive(Debug)]
pub(super) struct SymmetryModel {
    pub(super) col_meta: Vec<ColMeta>,
    pub(super) row_bounds: Vec<(u64, u64)>,
    pub(super) rows: SparseAdj,
    pub(super) cols: SparseAdj,
}

impl SymmetryModel {
    #[inline]
    pub(super) fn num_cols(&self) -> usize {
        self.col_meta.len()
    }

    #[inline]
    pub(super) fn num_rows(&self) -> usize {
        self.row_bounds.len()
    }

    #[inline]
    pub(super) fn is_free_binary(&self, j: usize) -> bool {
        let m = self.col_meta[j];
        m.ty == 1 && m.lb == canon_f64_bits(0.0) && m.ub == canon_f64_bits(1.0)
    }
}

/// Builds the canonical bit-exact bipartite model from `(reduced, root_lb, root_ub)`.
pub(super) fn build_symmetry_model(
    reduced: &MipProblem,
    root_lb: &[f64],
    root_ub: &[f64],
) -> Option<SymmetryModel> {
    let n = reduced.num_vars();
    if n < 2 || n + reduced.num_rows() > 100_000 {
        return None;
    }
    let mut col_meta = Vec::with_capacity(n);
    let mut free_bins = 0usize;
    for j in 0..n {
        let (v, lb, ub) = (&reduced.vars[j], root_lb[j], root_ub[j]);
        if v.obj.is_nan() || lb.is_nan() || ub.is_nan() {
            return None;
        }
        let ty = match v.var_type {
            VarType::Continuous => 0,
            VarType::Binary => 1,
            VarType::Integer => 2,
        };
        let m = ColMeta {
            obj: canon_f64_bits(v.obj),
            lb: canon_f64_bits(lb),
            ub: canon_f64_bits(ub),
            ty,
        };
        free_bins +=
            usize::from(ty == 1 && m.lb == canon_f64_bits(0.0) && m.ub == canon_f64_bits(1.0));
        col_meta.push(m);
    }
    if free_bins < 2 {
        return None;
    }
    let (row_bounds, rows, col_deg) = extract_canonical_rows(reduced, n)?;
    let mut starts = vec![0usize; n + 1];
    for j in 0..n {
        starts[j + 1] = starts[j] + col_deg[j];
    }
    let nnz = rows.ids.len();
    let (mut ids, mut val_bits, mut cur) = (vec![0u32; nnz], vec![0u64; nnz], starts[..n].to_vec());
    for r in 0..row_bounds.len() {
        let (rc, rv) = rows.slice(r);
        for (&c, &vb) in rc.iter().zip(rv) {
            let d = cur[c as usize];
            (ids[d], val_bits[d], cur[c as usize]) = (r as u32, vb, d + 1);
        }
    }
    let cols = SparseAdj {
        starts,
        ids,
        val_bits,
    };
    Some(SymmetryModel {
        col_meta,
        row_bounds,
        rows,
        cols,
    })
}

type CanonRowsTuple = (Vec<(u64, u64)>, SparseAdj, Vec<usize>);

fn extract_canonical_rows(reduced: &MipProblem, n: usize) -> Option<CanonRowsTuple> {
    let (mut bounds, mut starts) = (Vec::with_capacity(reduced.num_rows()), vec![0usize]);
    let (mut ids, mut val_bits, mut deg) = (Vec::new(), Vec::new(), vec![0usize; n]);
    let mut buf: Vec<(u32, f64)> = Vec::new();
    for row in &reduced.rows {
        if row.sense == RowSense::Free {
            continue;
        }
        if row.lhs.is_nan() || row.rhs.is_nan() || row.vals.iter().any(|v| v.is_nan()) {
            return None;
        }
        buf.clear();
        buf.extend(
            row.cols
                .iter()
                .zip(&row.vals)
                .filter(|&(_, &v)| v != 0.0)
                .map(|(&c, &v)| (c.0, v)),
        );
        buf.sort_unstable_by_key(|&(c, _)| c);
        let (start, mut i) = (ids.len(), 0usize);
        while i < buf.len() {
            let (c, mut sum) = buf[i];
            i += 1;
            while i < buf.len() && buf[i].0 == c {
                sum += buf[i].1;
                i += 1;
            }
            if sum != 0.0 {
                ids.push(c);
                val_bits.push(canon_f64_bits(sum));
                deg[c as usize] += 1;
            }
        }
        if ids.len() > start {
            if ids.len() > 250_000 {
                return None;
            }
            bounds.push((canon_f64_bits(row.lhs), canon_f64_bits(row.rhs)));
            starts.push(ids.len());
        }
    }
    Some((
        bounds,
        SparseAdj {
            starts,
            ids,
            val_bits,
        },
        deg,
    ))
}

/// Binary entry used uniformly across original and remapped lex constraints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SymEntry {
    ConstZero,
    ConstOne,
    Var(u32),
    NegVar(u32),
}

impl SymEntry {
    #[inline]
    pub(super) const fn negate(self) -> Self {
        match self {
            Self::ConstZero => Self::ConstOne,
            Self::ConstOne => Self::ConstZero,
            Self::Var(c) => Self::NegVar(c),
            Self::NegVar(c) => Self::Var(c),
        }
    }

    #[inline]
    pub(super) const fn var_col(self) -> Option<usize> {
        match self {
            Self::Var(c) => Some(c as usize),
            Self::ConstZero | Self::ConstOne | Self::NegVar(_) => None,
        }
    }

    #[inline]
    pub(super) const fn is_var(self) -> bool {
        matches!(self, Self::Var(_) | Self::NegVar(_))
    }

    #[inline]
    fn is_one(self, lb: &[f64], ub: &[f64]) -> bool {
        match self {
            Self::ConstOne => true,
            Self::ConstZero => false,
            Self::Var(c) => lb[c as usize] > 0.5,
            Self::NegVar(c) => ub[c as usize] < 0.5,
        }
    }

    #[inline]
    pub(super) fn is_zero(self, lb: &[f64], ub: &[f64]) -> bool {
        self.negate().is_one(lb, ub)
    }

    #[inline]
    pub(super) fn eval_dbg(self, map: &PresolveMap, dbg: &DebugSolution) -> bool {
        match self {
            Self::ConstZero => false,
            Self::ConstOne => true,
            Self::Var(c) => dbg
                .values
                .get(map.reduced_to_orig[c as usize])
                .is_some_and(|&v| v > 0.5),
            Self::NegVar(c) => !Self::Var(c).eval_dbg(map, dbg),
        }
    }

    #[inline]
    pub(super) fn remap(self, cmap: &[Option<Self>]) -> Option<Self> {
        match self {
            Self::ConstZero | Self::ConstOne => Some(self),
            Self::Var(c) => cmap.get(c as usize).copied().flatten(),
            Self::NegVar(c) => cmap.get(c as usize).copied().flatten().map(Self::negate),
        }
    }

    #[inline]
    pub(super) fn fix_zero(
        self,
        lb: &mut [f64],
        ub: &mut [f64],
        out: Option<&mut Vec<BoundChange>>,
        fixed_any: &mut bool,
    ) -> bool {
        let (col, is_lower, bound, conflict, tighten) = match self {
            Self::ConstZero => return true,
            Self::ConstOne => return false,
            Self::Var(c) => (c, false, 0.0, lb[c as usize] > 0.5, ub[c as usize] > 0.5),
            Self::NegVar(c) => (c, true, 1.0, ub[c as usize] < 0.5, lb[c as usize] < 0.5),
        };
        if conflict {
            return false;
        }
        if tighten {
            *(if is_lower {
                &mut lb[col as usize]
            } else {
                &mut ub[col as usize]
            }) = bound;
            *fixed_any = true;
            if let Some(buf) = out {
                buf.push(BoundChange {
                    col,
                    is_lower,
                    bound,
                    from_rc_fix: false,
                });
            }
        }
        true
    }

    #[inline]
    fn fix_one(self, lb: &mut [f64], ub: &mut [f64], out: &mut Vec<BoundChange>) -> bool {
        let mut dummy = false;
        self.negate().fix_zero(lb, ub, Some(out), &mut dummy)
    }
}

/// Unified static lexicographic / orbitopal symmetry constraint propagated at B&B nodes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum LexConstraint {
    Chain(Vec<u32>),
    Pair {
        leader: Vec<SymEntry>,
        follower: Vec<SymEntry>,
    },
    Orbitope {
        blocks: Vec<Vec<SymEntry>>,
        num_packing_rows: usize,
    },
}

impl LexConstraint {
    pub(super) fn from_cols_pair(leader: &[u32], follower: &[u32]) -> Self {
        let to_e = |s: &[u32]| s.iter().copied().map(SymEntry::Var).collect();
        Self::Pair {
            leader: to_e(leader),
            follower: to_e(follower),
        }
    }

    pub(super) fn from_block_family(fam: &BlockFamily) -> Self {
        let blocks = fam
            .blocks
            .iter()
            .map(|b| b.iter().copied().map(SymEntry::Var).collect())
            .collect();
        Self::Orbitope {
            blocks,
            num_packing_rows: fam.num_packing_rows,
        }
    }

    pub(super) fn propagate(
        &self,
        lb: &mut [f64],
        ub: &mut [f64],
        out: &mut Vec<BoundChange>,
    ) -> bool {
        let mut dummy = false;
        match self {
            Self::Chain(orb) => {
                let ok_hi = orb
                    .iter()
                    .position(|&c| ub[c as usize] < 0.5)
                    .is_none_or(|i| {
                        orb[i + 1..]
                            .iter()
                            .all(|&c| SymEntry::Var(c).fix_zero(lb, ub, Some(out), &mut dummy))
                    });
                ok_hi
                    && orb
                        .iter()
                        .rposition(|&c| lb[c as usize] > 0.5)
                        .is_none_or(|i| {
                            orb[..i]
                                .iter()
                                .rev()
                                .all(|&c| SymEntry::Var(c).fix_one(lb, ub, out))
                        })
            }
            Self::Pair { leader, follower } => propagate_lex_entries(leader, follower, lb, ub, out),
            Self::Orbitope {
                blocks,
                num_packing_rows,
            } => {
                propagate_orbitope_packing(blocks, *num_packing_rows, lb, ub, Some(out), &mut dummy)
                    && (0..blocks.len()).all(|p| {
                        ((p + 1)..blocks.len())
                            .all(|q| propagate_lex_entries(&blocks[p], &blocks[q], lb, ub, out))
                    })
            }
        }
    }

    pub(super) fn cuts_debug_sol(&self, map: &PresolveMap, dbg: &DebugSolution) -> bool {
        match self {
            Self::Chain(orb) => orb.windows(2).any(|w| {
                !SymEntry::Var(w[0]).eval_dbg(map, dbg) && SymEntry::Var(w[1]).eval_dbg(map, dbg)
            }),
            Self::Pair { leader, follower } => lex_cuts_dbg(leader, follower, map, dbg),
            Self::Orbitope { blocks, .. } => blocks
                .windows(2)
                .any(|w| lex_cuts_dbg(&w[0], &w[1], map, dbg)),
        }
    }
}

/// Kaibel-Pfetsch orbitopal fixing pass on `p` leading packing rows.
pub(super) fn propagate_orbitope_packing(
    blocks: &[Vec<SymEntry>],
    p: usize,
    lb: &mut [f64],
    ub: &mut [f64],
    mut out: Option<&mut Vec<BoundChange>>,
    fixed_any: &mut bool,
) -> bool {
    if blocks.len() < 2 || p == 0 {
        return true;
    }
    let mut min_row = 0usize;
    for blk in blocks {
        if !blk[..min_row.min(p)]
            .iter()
            .all(|&e| e.fix_zero(lb, ub, out.as_deref_mut(), fixed_any))
        {
            return false;
        }
        if min_row < p {
            min_row = blk[min_row..p]
                .iter()
                .position(|&e| !e.is_zero(lb, ub))
                .map_or(p, |off| min_row + off + 1);
        }
    }
    true
}

/// Propagates `vec_p >=_lex vec_q` (with GAC-Lex lookahead) on binary entries.
pub(super) fn propagate_lex_entries(
    vp: &[SymEntry],
    vq: &[SymEntry],
    lb: &mut [f64],
    ub: &mut [f64],
    out: &mut Vec<BoundChange>,
) -> bool {
    let (mut dummy, len) = (false, vp.len().min(vq.len()));
    for t in 0..len {
        let (ep, eq) = (vp[t], vq[t]);
        if ep.is_one(lb, ub) && eq.is_zero(lb, ub) {
            return true;
        }
        if ep.is_zero(lb, ub) {
            if !eq.fix_zero(lb, ub, Some(out), &mut dummy) {
                return false;
            }
            continue;
        }
        if eq.is_one(lb, ub) {
            if !ep.fix_one(lb, ub, out) {
                return false;
            }
            continue;
        }
        let next = ((t + 1)..len).find(|&k| {
            let (a, b) = (vp[k], vq[k]);
            !((a.is_one(lb, ub) && b.is_one(lb, ub)) || (a.is_zero(lb, ub) && b.is_zero(lb, ub)))
        });
        return next.is_none_or(|k| {
            !(vp[k].is_zero(lb, ub) && vq[k].is_one(lb, ub))
                || (ep.fix_one(lb, ub, out) && eq.fix_zero(lb, ub, Some(out), &mut dummy))
        });
    }
    true
}

fn lex_cuts_dbg(l: &[SymEntry], f: &[SymEntry], map: &PresolveMap, dbg: &DebugSolution) -> bool {
    l.iter()
        .zip(f)
        .find_map(|(&el, &ef)| {
            let (vl, vf) = (el.eval_dbg(map, dbg), ef.eval_dbg(map, dbg));
            (vl != vf).then_some(!vl && vf)
        })
        .unwrap_or(false)
}

/// Verified symmetry information carried from root into B&B search.
#[derive(Debug, Default)]
pub(super) struct SymmetryData {
    pub(super) lex_constraints: Vec<LexConstraint>,
    block_families: Vec<BlockFamily>,
    orbital_involutions: Vec<VerifiedInvolution>,
    active_orbital_col: Vec<bool>,
}

impl SymmetryData {
    #[must_use]
    pub(super) fn has_node_lex_symmetry(&self) -> bool {
        !self.lex_constraints.is_empty()
    }

    pub(super) fn propagate_node(
        &self,
        model: (&MipProblem, &LpProblem, &RowActBaseline),
        fbbt: &mut FbbtWork,
        conflicts: &mut ConflictPool,
        bounds: (&mut [f64], &mut [f64]),
        paranoia: (bool, Option<&DebugSolution>, &[usize]),
    ) -> bool {
        if self.lex_constraints.is_empty() {
            return true;
        }
        let ((reduced, lp, row_act_base), (lb, ub), (dbg_in, dbg, r2o)) = (model, bounds, paranoia);
        let snap = (dbg_in && dbg.is_some()).then(|| (lb.to_vec(), ub.to_vec()));
        let (mut fixed, work) = (Vec::new(), self.lex_constraints.len().max(1) as u64);
        for _ in 0..8 {
            crate::work::add(work);
            fixed.clear();
            let ok = self
                .lex_constraints
                .iter()
                .all(|c| c.propagate(lb, ub, &mut fixed));
            if !ok {
                return restore_if_paranoia(snap, lb, ub);
            }
            if fixed.is_empty() {
                break;
            }
            let cut = dbg_in && dbg.is_some_and(|d| !d.in_reduced_box(r2o, lb, ub));
            if cut
                || !fbbt.propagate_binary_changes_with_base(
                    (reduced, lp),
                    (lb, ub),
                    &fixed,
                    conflicts,
                    row_act_base,
                )
            {
                return restore_if_paranoia(snap, lb, ub);
            }
        }
        true
    }

    pub(super) fn orbital_fixings_for_zero_branch(
        &self,
        reduced: &MipProblem,
        bvar: usize,
        lb: &[f64],
        ub: &[f64],
        paranoia: (Option<&DebugSolution>, &[usize]),
    ) -> Vec<BoundChange> {
        let can_branch = self.active_orbital_col.get(bvar).copied().unwrap_or(false)
            && reduced.vars[bvar].var_type == VarType::Binary
            && lb[bvar] <= 0.5
            && ub[bvar] >= 0.5;
        if !can_branch {
            return Vec::new();
        }
        crate::work::add(self.orbital_involutions.len().max(1) as u64);
        let active_invs: Vec<usize> = self
            .orbital_involutions
            .iter()
            .enumerate()
            .filter_map(|(i, inv)| inv.stabilizes_bounds(lb, ub).then_some(i))
            .collect();
        let active_groups = self.active_stabilizer_block_groups(lb, ub);
        if active_invs.is_empty() && active_groups.is_empty() {
            return Vec::new();
        }
        let orbit = self.compute_stabilizer_orbit(bvar as u32, &active_invs, &active_groups);
        let (dbg, r2o) = paranoia;
        let val = |d: &DebugSolution, j: usize| d.values.get(r2o[j]).copied().unwrap_or(0.0);
        let in_zero = dbg.is_some_and(|d| val(d, bvar) < 0.5 && d.in_reduced_box(r2o, lb, ub));
        orbit
            .into_iter()
            .filter(|&col| {
                let c = col as usize;
                c != bvar
                    && reduced.vars[c].var_type == VarType::Binary
                    && ub[c] >= 0.5
                    && lb[c] <= 0.5
                    && !(in_zero && dbg.is_some_and(|d| val(d, c) > 0.5))
            })
            .map(|col| BoundChange {
                col,
                is_lower: false,
                bound: 0.0,
                from_rc_fix: false,
            })
            .collect()
    }

    fn compute_stabilizer_orbit(
        &self,
        start: u32,
        active_invs: &[usize],
        active_groups: &[(usize, Vec<usize>)],
    ) -> BTreeSet<u32> {
        let (mut orb, mut q, mut head) = (BTreeSet::from([start]), vec![start], 0usize);
        while head < q.len() && orb.len() < 2_048 {
            let cur = q[head];
            head += 1;
            for &idx in active_invs {
                if let Some(img) = self.orbital_involutions[idx].image_col(cur)
                    && orb.insert(img)
                {
                    q.push(img);
                }
            }
            for &(fi, ref grp) in active_groups {
                let fam = &self.block_families[fi];
                if let Some(p) = grp
                    .iter()
                    .find_map(|&bi| fam.blocks[bi].iter().position(|&c| c == cur))
                {
                    for &bi in grp {
                        if orb.insert(fam.blocks[bi][p]) {
                            q.push(fam.blocks[bi][p]);
                        }
                    }
                }
            }
        }
        orb
    }

    fn active_stabilizer_block_groups(&self, lb: &[f64], ub: &[f64]) -> Vec<(usize, Vec<usize>)> {
        let mut groups = Vec::new();
        for (fi, fam) in self.block_families.iter().enumerate() {
            let (m, mut vis) = (fam.full_blocks.len(), vec![false; fam.full_blocks.len()]);
            for i in 0..m {
                if vis[i] {
                    continue;
                }
                vis[i] = true;
                let mut grp = vec![i];
                for j in (i + 1)..m {
                    if !vis[j] && blocks_eq_bounds(&fam.full_blocks[i], &fam.full_blocks[j], lb, ub)
                    {
                        vis[j] = true;
                        grp.push(j);
                    }
                }
                if grp.len() >= 2 {
                    groups.push((fi, grp));
                }
            }
        }
        groups
    }
}

fn restore_if_paranoia(snap: Option<(Vec<f64>, Vec<f64>)>, lb: &mut [f64], ub: &mut [f64]) -> bool {
    if let Some((ol, ou)) = snap {
        lb.copy_from_slice(&ol);
        ub.copy_from_slice(&ou);
        true
    } else {
        false
    }
}

struct RootSymCtx<'a> {
    lp: &'a LpProblem,
    map: &'a PresolveMap,
    debug_sol: Option<&'a DebugSolution>,
    init_conflicts: &'a mut Vec<(usize, bool, usize, bool)>,
}

/// Detects exact verified symmetries on `(reduced, lp.col_lb, lp.col_ub)`, runs paranoia checks,
/// applies root orbitope & packing-stabilizer fixings, and seeds interchangeable clauses.
pub(super) fn detect_and_apply_root_symmetry(
    reduced: &MipProblem,
    lp: &mut LpProblem,
    map: &PresolveMap,
    debug_sol: Option<&DebugSolution>,
    init_conflicts: &mut Vec<(usize, bool, usize, bool)>,
) -> Result<(SymmetryData, usize), ()> {
    let Some(model) = build_symmetry_model(reduced, &lp.col_lb, &lp.col_ub) else {
        return Ok((SymmetryData::default(), 0));
    };
    crate::work::add((model.num_cols() + model.num_rows()).max(1) as u64);

    let raw_orbits = detect_interchangeable_orbits(&model);
    let mut inter_col = vec![false; model.num_cols()];
    for &c in raw_orbits.iter().flatten() {
        inter_col[c as usize] = true;
    }
    let structural = detect_structural_symmetries(&model, &inter_col);

    #[cfg(feature = "paranoia")]
    if let Some(dbg) = debug_sol {
        verify_debug_sol_under_symmetries(
            reduced,
            (&lp.col_lb, &lp.col_ub),
            (map, dbg),
            &raw_orbits,
            &structural,
        );
    }

    let count_fixed = |lp: &LpProblem| {
        (0..lp.num_cols)
            .filter(|&j| lp.col_ub[j] - lp.col_lb[j] <= BOUND_TOL)
            .count()
    };
    let fixed_before = count_fixed(lp);
    let (fixed_any, lex_fams) =
        apply_root_orbitope_fixings(&structural.block_families, lp, map, debug_sol)?;
    let mut used = vec![false; model.num_cols()];
    for &c in lex_fams
        .iter()
        .flat_map(|&i| &structural.block_families[i].all_block_cols)
    {
        used[c as usize] = true;
    }
    let orbit_out = apply_packing_stabilizer_orbit_fixing(
        &model,
        (&structural.ir_perms, &structural.involutions),
        &mut used,
        lp,
        (map, debug_sol),
        init_conflicts,
    )?;
    let newly_fixed = if fixed_any || orbit_out.fixed_count > 0 {
        let active_lex: Vec<_> = lex_fams
            .iter()
            .filter_map(|&i| {
                let fam = &structural.block_families[i];
                let orb = LexConstraint::from_block_family(fam);
                (fam.num_packing_rows > 0 && debug_sol.is_none_or(|d| !orb.cuts_debug_sol(map, d)))
                    .then_some(orb)
            })
            .collect();
        run_root_orbitope_cascade(reduced, lp, &active_lex)?;
        count_fixed(lp).saturating_sub(fixed_before)
    } else {
        0
    };

    let mut ctx = RootSymCtx {
        lp,
        map,
        debug_sol,
        init_conflicts,
    };
    let sym = finalize_symmetry_data(
        model.num_cols(),
        raw_orbits,
        (structural.block_families, structural.involutions),
        (&lex_fams, orbit_out.lex_pairs, &used),
        &mut ctx,
    );
    Ok((sym, newly_fixed))
}

fn finalize_symmetry_data(
    n: usize,
    raw_orbits: Vec<Vec<u32>>,
    groups: (Vec<BlockFamily>, Vec<VerifiedInvolution>),
    lex_state: (&BTreeSet<usize>, Vec<LexConstraint>, &[bool]),
    ctx: &mut RootSymCtx<'_>,
) -> SymmetryData {
    let ((fams, invs), (lex_fams, orbit_pairs, pre_used)) = (groups, lex_state);
    let (lb, ub) = (&ctx.lp.col_lb, &ctx.lp.col_ub);
    let (mut used, mut lex_orbs, mut active_fams) = (pre_used.to_vec(), Vec::new(), Vec::new());

    for (idx, fam) in fams.into_iter().enumerate() {
        if lex_fams.contains(&idx) {
            for &c in &fam.all_block_cols {
                used[c as usize] = true;
            }
            lex_orbs.push(LexConstraint::from_block_family(&fam));
        } else {
            let m = fam.full_blocks.len();
            let disj = !fam.all_block_cols.iter().any(|&c| used[c as usize]);
            let stab = (0..m).any(|i| {
                ((i + 1)..m)
                    .any(|j| blocks_eq_bounds(&fam.full_blocks[i], &fam.full_blocks[j], lb, ub))
            });
            if m >= 2 && disj && stab {
                active_fams.push(fam);
            }
        }
    }

    let mut orbital_invs: Vec<_> = invs
        .into_iter()
        .filter(|inv| {
            !inv.col_pairs
                .iter()
                .any(|&(u, v)| used[u as usize] || used[v as usize])
                && inv.stabilizes_bounds(lb, ub)
        })
        .collect();

    let mut chains = Vec::new();
    for orb in raw_orbits {
        let free: Vec<u32> = orb
            .into_iter()
            .filter(|&c| !used[c as usize] && lb[c as usize] < 0.5 && ub[c as usize] > 0.5)
            .collect();
        if free.len() < 2 {
            continue;
        }
        let touched = free.iter().any(|&c| {
            active_fams.iter().any(|f| f.all_block_cols.contains(&c))
                || orbital_invs.iter().any(|i| i.image_col(c).is_some())
        });
        if touched {
            for w in free.windows(2) {
                orbital_invs.push(VerifiedInvolution {
                    col_pairs: vec![(w[0], w[1])],
                    row_pairs: Vec::new(),
                });
            }
        } else {
            chains.push(free);
        }
    }

    let mut added = 0usize;
    for w in chains.iter().flat_map(|o| o.windows(2)) {
        if added >= MAX_SYM_INIT_CLAUSES {
            break;
        }
        let (u, v) = (w[0] as usize, w[1] as usize);
        let cuts = ctx.debug_sol.is_some_and(|d| {
            let get = |j: usize| {
                d.values
                    .get(ctx.map.reduced_to_orig[j])
                    .copied()
                    .unwrap_or(0.0)
            };
            get(u) + d.tol < get(v)
        });
        if !cuts {
            ctx.init_conflicts.push((u, false, v, true));
            added += 1;
        }
    }

    let mut lex_constraints: Vec<_> = chains.into_iter().map(LexConstraint::Chain).collect();
    lex_constraints.extend(lex_orbs);
    lex_constraints.extend(orbit_pairs);
    let mut active_orbital_col = vec![false; n];
    for &c in active_fams.iter().flat_map(|f| f.blocks.iter().flatten()) {
        active_orbital_col[c as usize] = true;
    }
    for &(u, v) in orbital_invs.iter().flat_map(|i| &i.col_pairs) {
        (
            active_orbital_col[u as usize],
            active_orbital_col[v as usize],
        ) = (true, true);
    }
    SymmetryData {
        lex_constraints,
        block_families: active_fams,
        orbital_involutions: orbital_invs,
        active_orbital_col,
    }
}

#[inline]
fn blocks_eq_bounds(b1: &[u32], b2: &[u32], lb: &[f64], ub: &[f64]) -> bool {
    b1.iter().zip(b2).all(|(&c1, &c2)| {
        let (i1, i2) = (c1 as usize, c2 as usize);
        (lb[i1] - lb[i2]).abs() <= BOUND_TOL && (ub[i1] - ub[i2]).abs() <= BOUND_TOL
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::Budget;
    use crate::index::ColIdx;
    use crate::presolve::{PresolveMap, PresolveStatus, presolve_mip_with_options};
    use crate::problem::{ConstraintRow, ObjSense, RowSense, Variable};
    use crate::search::symmetry_detect::verify_involution;
    #[cfg(feature = "paranoia")]
    use crate::search::symmetry_detect::{ParanoiaSymCtx, verify_single_generator_on_debug_sol};
    use crate::search::{SearchConfig, SearchProblem, run_branch_and_bound};
    use crate::stats::SolveStatus;
    use crate::toggles::SolverToggles;

    fn identity_map(n: usize) -> PresolveMap {
        PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: Vec::new(),
            postsolve_ops: Vec::new(),
        }
    }

    fn make_interchangeable_knapsack() -> MipProblem {
        let mut vars = Vec::new();
        for i in 0..4 {
            vars.push(Variable {
                name: format!("a{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -5.0,
            });
        }
        for i in 0..4 {
            vars.push(Variable {
                name: format!("b{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -3.0,
            });
        }
        let rows = vec![
            ConstraintRow {
                name: "cap".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 11.0,
                cols: (0..8).map(|i| ColIdx(i as u32)).collect(),
                vals: vec![4.0, 4.0, 4.0, 4.0, 3.0, 3.0, 3.0, 3.0],
            },
            ConstraintRow {
                name: "card".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 3.0,
                cols: (0..8).map(|i| ColIdx(i as u32)).collect(),
                vals: vec![1.0; 8],
            },
        ];
        MipProblem::new(
            "interchangeable_knap".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    fn make_symmetric_infeasible_binpack(
        num_items: usize,
        num_bins: usize,
        cap: f64,
        weights: &[f64],
    ) -> MipProblem {
        let mut vars = Vec::new();
        for b in 0..num_bins {
            for i in 0..num_items {
                vars.push(Variable {
                    name: format!("x_{i}_{b}"),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 0.0,
                });
            }
        }
        let mut rows = Vec::new();
        for i in 0..num_items {
            rows.push(ConstraintRow {
                name: format!("assign_{i}"),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: (0..num_bins)
                    .map(|b| ColIdx((b * num_items + i) as u32))
                    .collect(),
                vals: vec![1.0; num_bins],
            });
        }
        for b in 0..num_bins {
            rows.push(ConstraintRow {
                name: format!("cap_{b}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: cap,
                cols: (0..num_items)
                    .map(|i| ColIdx((b * num_items + i) as u32))
                    .collect(),
                vals: weights.to_vec(),
            });
        }
        MipProblem::new(
            "sym_binpack".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn interchangeable_orbit_detection_and_exhaustive_optimum_match() {
        let prob = make_interchangeable_knapsack();
        let lb: Vec<f64> = prob.vars.iter().map(|v| v.lb).collect();
        let ub: Vec<f64> = prob.vars.iter().map(|v| v.ub).collect();
        let Some(model) = build_symmetry_model(&prob, &lb, &ub) else {
            return;
        };
        assert_eq!(
            detect_interchangeable_orbits(&model),
            vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]
        );
        let mut brute_best = f64::INFINITY;
        for mask in 0u32..(1 << 8) {
            let x: Vec<f64> = (0..8).map(|j| f64::from((mask >> j) & 1)).collect();
            let cap: f64 =
                (0..4).map(|j| 4.0 * x[j]).sum::<f64>() + (4..8).map(|j| 3.0 * x[j]).sum::<f64>();
            if cap <= 11.0 + 1e-9 && x.iter().sum::<f64>() <= 3.0 + 1e-9 {
                brute_best = brute_best.min(prob.eval_obj(&x));
            }
        }
        let map = identity_map(8);
        let cfg = SearchConfig {
            time_limit_s: 10.0,
            seed: 42,
            threads: 1,
            verbosity: crate::search::SearchVerbosity::Quiet,
            enable_strong_branching: false,
            enable_heuristics: false,
            max_nodes: None,
            role: crate::search::SearchRole::SubMip,
            toggles: SolverToggles::default(),
            lp_method: crate::lp::LpMethod::Auto,
            initial_primal_cutoff: None,
            ..SearchConfig::default()
        };
        let sp = SearchProblem {
            orig: &prob,
            reduced: &prob,
            map: &map,
            initial_conflicts: &[],
            block_proj_cert: None,
        };
        let out = run_branch_and_bound(&sp, &cfg, None, Budget::unbounded(), Vec::new(), None);
        assert_eq!(out.status, SolveStatus::Optimal);
        assert!((out.primal_bound(&prob).unwrap_or(0.0) - brute_best).abs() < 1e-6);
    }

    #[test]
    fn symmetric_infeasible_binpack_detected_and_solved_fast() {
        let prob =
            make_symmetric_infeasible_binpack(7, 4, 10.0, &[6.0, 6.0, 6.0, 6.0, 5.0, 5.0, 5.0]);
        let lb: Vec<f64> = prob.vars.iter().map(|v| v.lb).collect();
        let ub: Vec<f64> = prob.vars.iter().map(|v| v.ub).collect();
        let Some(model) = build_symmetry_model(&prob, &lb, &ub) else {
            return;
        };
        let structural = detect_structural_symmetries(&model, &vec![false; model.num_cols()]);
        assert!(!structural.block_families.is_empty());
        assert_eq!(structural.block_families[0].blocks.len(), 4);
        assert!(structural.block_families[0].num_packing_rows >= 4);
        let map = identity_map(prob.num_vars());
        let cfg = SearchConfig {
            time_limit_s: 10.0,
            seed: 42,
            threads: 1,
            verbosity: crate::search::SearchVerbosity::Quiet,
            enable_strong_branching: false,
            enable_heuristics: false,
            max_nodes: None,
            role: crate::search::SearchRole::SubMip,
            toggles: SolverToggles::default(),
            lp_method: crate::lp::LpMethod::Auto,
            initial_primal_cutoff: None,
            ..SearchConfig::default()
        };
        let sp = SearchProblem {
            orig: &prob,
            reduced: &prob,
            map: &map,
            initial_conflicts: &[],
            block_proj_cert: None,
        };
        let out = run_branch_and_bound(&sp, &cfg, None, Budget::unbounded(), Vec::new(), None);
        assert_eq!(out.status, SolveStatus::Infeasible);
        assert!(
            out.nodes <= 25,
            "symmetric infeasible binpack should take <= 25 nodes, got {}",
            out.nodes
        );
    }

    #[test]
    fn tiny_perturbation_rejects_false_symmetries() {
        let mut prob = make_interchangeable_knapsack();
        prob.vars[0].obj += 1e-9;
        let lb: Vec<f64> = prob.vars.iter().map(|v| v.lb).collect();
        let ub: Vec<f64> = prob.vars.iter().map(|v| v.ub).collect();
        let Some(model) = build_symmetry_model(&prob, &lb, &ub) else {
            return;
        };
        assert!(!verify_involution(&model, &[(0, 1)], &[]));
        assert_eq!(
            detect_interchangeable_orbits(&model),
            vec![vec![1, 2, 3], vec![4, 5, 6, 7]]
        );
        let mut bp = make_symmetric_infeasible_binpack(4, 3, 10.0, &[6.0, 6.0, 5.0, 5.0]);
        bp.rows[4].vals[0] += 1e-9;
        let lb2: Vec<f64> = bp.vars.iter().map(|v| v.lb).collect();
        let ub2: Vec<f64> = bp.vars.iter().map(|v| v.ub).collect();
        let Some(model2) = build_symmetry_model(&bp, &lb2, &ub2) else {
            return;
        };
        assert!(!verify_involution(
            &model2,
            &(0..4).map(|i| (i, 4 + i)).collect::<Vec<_>>(),
            &[(4, 5)]
        ));
        assert!(verify_involution(
            &model2,
            &(0..4).map(|i| (4 + i, 8 + i)).collect::<Vec<_>>(),
            &[(5, 6)]
        ));
    }

    #[test]
    fn non_canonical_debug_sol_passes_paranoia_and_preserves_optimum() {
        let prob = make_interchangeable_knapsack();
        let dbg = DebugSolution::new(vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0], 1e-6);
        let pre = presolve_mip_with_options(
            &prob,
            Some(&dbg),
            Budget::unbounded(),
            &SolverToggles::default(),
        );
        assert_eq!(pre.status, PresolveStatus::Reduced);
        let cfg = SearchConfig {
            time_limit_s: 10.0,
            seed: 42,
            threads: 1,
            verbosity: crate::search::SearchVerbosity::Quiet,
            enable_strong_branching: true,
            enable_heuristics: false,
            max_nodes: None,
            role: crate::search::SearchRole::SubMip,
            toggles: SolverToggles::default(),
            lp_method: crate::lp::LpMethod::Auto,
            initial_primal_cutoff: None,
            ..SearchConfig::default()
        };
        let sp = SearchProblem {
            orig: &prob,
            reduced: &pre.reduced,
            map: &pre.map,
            initial_conflicts: &pre.binary_conflicts,
            block_proj_cert: None,
        };
        let out = run_branch_and_bound(
            &sp,
            &cfg,
            pre.debug_sol.as_ref().or(Some(&dbg)),
            Budget::unbounded(),
            Vec::new(),
            None,
        );
        assert_eq!(out.status, SolveStatus::Optimal);
        assert!((out.primal_bound(&prob).unwrap_or(0.0) - (-13.0)).abs() < 1e-6);
    }

    #[test]
    fn gac_lex_lookahead_and_conjugate_stabilizer_orbits_work() {
        let (mut lb, mut ub, mut fixed) = (
            vec![0.0, 0.0, 0.0, 1.0],
            vec![1.0, 1.0, 0.0, 1.0],
            Vec::new(),
        );
        let (vp, vq) = (
            [SymEntry::Var(0), SymEntry::Var(2)],
            [SymEntry::Var(1), SymEntry::Var(3)],
        );
        assert!(propagate_lex_entries(
            &vp, &vq, &mut lb, &mut ub, &mut fixed
        ));
        assert!((lb[0] - 1.0).abs() < 1e-9 && (ub[1] - 0.0).abs() < 1e-9 && fixed.len() == 2);
        let (mut lb2, mut ub2, mut fixed2) = (
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.0, 1.0, 1.0, 1.0],
            Vec::new(),
        );
        assert!(!propagate_lex_entries(
            &vp,
            &vq,
            &mut lb2,
            &mut ub2,
            &mut fixed2
        ));
    }

    #[cfg(feature = "paranoia")]
    #[test]
    #[should_panic(expected = "PARANOIA: symmetry")]
    fn corrupted_generator_triggers_paranoia_panic() {
        let mut prob = make_interchangeable_knapsack();
        prob.vars[0].obj = -10.0;
        let lb: Vec<f64> = prob.vars.iter().map(|v| v.lb).collect();
        let ub: Vec<f64> = prob.vars.iter().map(|v| v.ub).collect();
        let dbg = DebugSolution::new(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 1e-6);
        let ctx = ParanoiaSymCtx {
            reduced: &prob,
            root_lb: &lb,
            root_ub: &ub,
            x_red: &dbg.values,
            orig_obj: prob.eval_obj(&dbg.values),
            tol: dbg.tol,
        };
        verify_single_generator_on_debug_sol(&ctx, &[(0, 1)], "fake_bad_generator");
    }

    #[test]
    fn orbitopal_fixing_shifts_diagonal_and_propagates_all_zero_blocks() {
        let blocks: Vec<Vec<SymEntry>> = [vec![0, 1, 2, 3], vec![4, 5, 6, 7], vec![8, 9, 10, 11]]
            .into_iter()
            .map(|b| b.into_iter().map(SymEntry::Var).collect())
            .collect();
        let (mut lb, mut ub, mut fixed, mut fixed_any) =
            (vec![0.0; 12], vec![1.0; 12], Vec::new(), false);
        ub[0] = 0.0;
        assert!(propagate_orbitope_packing(
            &blocks,
            4,
            &mut lb,
            &mut ub,
            Some(&mut fixed),
            &mut fixed_any
        ));
        assert!(fixed_any);
        assert_eq!(
            (ub[4], ub[5], ub[6], ub[8], ub[9], ub[10], ub[11]),
            (0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        );
        (ub[6], ub[7]) = (0.0, 0.0);
        assert!(propagate_orbitope_packing(
            &blocks,
            4,
            &mut lb,
            &mut ub,
            None,
            &mut fixed_any
        ));
        assert_eq!(ub[11], 0.0);
        lb[11] = 1.0;
        assert!(!propagate_orbitope_packing(
            &blocks,
            4,
            &mut lb,
            &mut ub,
            None,
            &mut fixed_any
        ));
    }

    fn push_xor_cut_rows(rows: &mut Vec<ConstraintRow>, c: usize, edges: &[(usize, usize)]) {
        let u_col = |v: usize| ColIdx((c * 8 + v) as u32);
        let y_col = |e: usize| ColIdx((c * 8 + 4 + e) as u32);
        let mut bcols = vec![ColIdx((c * 8) as u32)];
        let mut bvals = vec![1.0];
        for e in 0..4 {
            bcols.push(y_col(e));
            bvals.push(-1.0);
        }
        rows.push(ConstraintRow {
            name: format!("used_{c}"),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 0.0,
            cols: bcols,
            vals: bvals,
        });
        for (e, &(a, b)) in edges.iter().enumerate() {
            if a == 0 || b == 0 {
                rows.push(ConstraintRow {
                    name: format!("eq_{c}_{e}"),
                    sense: RowSense::Eq,
                    lhs: 0.0,
                    rhs: 0.0,
                    cols: vec![y_col(e), u_col(if a == 0 { b } else { a })],
                    vals: vec![1.0, -1.0],
                });
            } else {
                for (tag, sense, lhs, rhs, vals) in [
                    ("x1", RowSense::Ge, 0.0, f64::INFINITY, [1.0, 1.0, -1.0]),
                    ("x2", RowSense::Ge, 0.0, f64::INFINITY, [1.0, -1.0, 1.0]),
                    (
                        "x3",
                        RowSense::Le,
                        f64::NEG_INFINITY,
                        0.0,
                        [1.0, -1.0, -1.0],
                    ),
                    ("x4", RowSense::Le, f64::NEG_INFINITY, 2.0, [1.0, 1.0, 1.0]),
                ] {
                    rows.push(ConstraintRow {
                        name: format!("{tag}_{c}_{e}"),
                        sense,
                        lhs,
                        rhs,
                        cols: vec![y_col(e), u_col(a), u_col(b)],
                        vals: vals.to_vec(),
                    });
                }
            }
        }
    }

    fn make_xor_cut_4cycle() -> (MipProblem, DebugSolution) {
        let (edges, m) = ([(0usize, 1usize), (1, 2), (2, 3), (3, 0)], 4usize);
        let bin = |name: String, obj: f64| Variable {
            name,
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj,
        };
        let mut vars = Vec::new();
        for c in 0..m {
            vars.push(bin(format!("x_{c}"), -1.0));
            for v in 1..4 {
                vars.push(bin(format!("u_{c}_{v}"), 0.0));
            }
            for e in 0..4 {
                vars.push(bin(format!("y_{c}_{e}"), 0.0));
            }
        }
        let mut rows = Vec::new();
        for e in 0..4 {
            rows.push(ConstraintRow {
                name: format!("part_{e}"),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: (0..m).map(|c| ColIdx((c * 8 + 4 + e) as u32)).collect(),
                vals: vec![1.0; m],
            });
        }
        for c in 0..m {
            push_xor_cut_rows(&mut rows, c, &edges);
        }
        let prob = MipProblem::new(
            "xor_cut_4cycle".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let mut sol = vec![0.0; 32];
        for idx in [16, 17, 18, 19, 20, 23, 24, 26, 29, 30] {
            sol[idx] = 1.0;
        }
        (prob, DebugSolution::new(sol, 1e-6))
    }

    #[test]
    fn root_orbitope_cascade_solves_xor_cut_partition_and_remaps_soundly() {
        let (prob, dbg) = make_xor_cut_4cycle();
        let pre = presolve_mip_with_options(
            &prob,
            Some(&dbg),
            Budget::unbounded(),
            &SolverToggles::default(),
        );
        let cfg = SearchConfig {
            time_limit_s: 10.0,
            seed: 42,
            threads: 1,
            verbosity: crate::search::SearchVerbosity::Quiet,
            enable_strong_branching: true,
            enable_heuristics: false,
            max_nodes: None,
            role: crate::search::SearchRole::SubMip,
            toggles: SolverToggles::default(),
            lp_method: crate::lp::LpMethod::Auto,
            initial_primal_cutoff: None,
            ..SearchConfig::default()
        };
        for maybe_dbg in [None, pre.debug_sol.as_ref().or(Some(&dbg))] {
            let sp = SearchProblem {
                orig: &prob,
                reduced: &pre.reduced,
                map: &pre.map,
                initial_conflicts: &pre.binary_conflicts,
                block_proj_cert: None,
            };
            let out =
                run_branch_and_bound(&sp, &cfg, maybe_dbg, Budget::unbounded(), Vec::new(), None);
            assert_eq!(out.status, SolveStatus::Optimal);
            assert!((out.primal_bound(&prob).unwrap_or(0.0) - (-2.0)).abs() < 1e-6);
        }
    }
}
