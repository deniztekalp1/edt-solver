#[path = "target_reform_search_multi.rs"]
mod multi;

use crate::budget::Budget;
use crate::search::target_reform_detect::{CrossLinearRow, PairImplication};
use crate::search::target_reform_enum::BlockPattern;
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BitSet {
    words: Vec<u64>,
    len: usize,
}

impl BitSet {
    #[must_use]
    pub(crate) fn new_empty(len: usize) -> Self {
        Self {
            words: vec![0; len.div_ceil(64)],
            len,
        }
    }

    #[must_use]
    pub(crate) fn new_all(len: usize) -> Self {
        let mut words = vec![u64::MAX; len.div_ceil(64)];
        let rem = len % 64;
        if rem != 0
            && let Some(last) = words.last_mut()
        {
            *last = (1_u64 << rem) - 1;
        }
        Self { words, len }
    }

    #[inline]
    pub(crate) fn set(&mut self, idx: usize) {
        self.words[idx / 64] |= 1_u64 << (idx % 64);
    }

    #[inline]
    pub(crate) fn clear(&mut self, idx: usize) {
        self.words[idx / 64] &= !(1_u64 << (idx % 64));
    }

    #[inline]
    #[must_use]
    pub(crate) fn test(&self, idx: usize) -> bool {
        ((self.words[idx / 64] >> (idx % 64)) & 1) != 0
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    #[inline]
    #[must_use]
    pub(crate) fn count_ones(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    #[inline]
    pub(crate) fn and_assign(&mut self, other: &Self) {
        for (a, &b) in self.words.iter_mut().zip(other.words.iter()) {
            *a &= b;
        }
    }

    #[inline]
    pub(crate) fn and_not_assign(&mut self, other: &Self) {
        for (a, &b) in self.words.iter_mut().zip(other.words.iter()) {
            *a &= !b;
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn and_count(&self, other: &Self) -> usize {
        self.words
            .iter()
            .zip(other.words.iter())
            .map(|(&a, &b)| (a & b).count_ones() as usize)
            .sum()
    }

    #[must_use]
    pub(crate) fn and_clone(&self, other: &Self) -> Self {
        let words = self
            .words
            .iter()
            .zip(other.words.iter())
            .map(|(&a, &b)| a & b)
            .collect();
        Self {
            words,
            len: self.len,
        }
    }

    pub(crate) fn for_each_one(&self, mut f: impl FnMut(usize)) {
        for (wi, &word) in self.words.iter().enumerate() {
            let mut w = word;
            let base = wi * 64;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                f(base + tz);
                w &= w - 1;
            }
        }
    }

    #[must_use]
    pub(crate) fn collect_ones(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.count_ones());
        self.for_each_one(|idx| out.push(idx));
        out
    }
}

#[derive(Debug, Clone)]
pub(super) struct Orbit {
    pub(super) block_ids: Vec<usize>,
    pub(super) num_patterns: usize,
    pub(super) orig_pat_indices: Vec<Vec<usize>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProjectedSearchResult {
    Feasible(Vec<usize>),
    Infeasible { visits: usize },
    LimitReached { visits: usize },
}

#[derive(Debug, Clone)]
pub(crate) struct MergedCross {
    pub(crate) lhs: Option<i128>,
    pub(crate) rhs: Option<i128>,
}

#[derive(Debug, Clone)]
pub struct ProjectedMaster {
    num_blocks: usize,
    trivially_infeasible: bool,
    pub(super) orbits: Vec<Orbit>,
    pub(super) cross_bounds: Vec<MergedCross>,
    pub(super) contrib: Vec<Vec<Vec<i128>>>,
    pub(super) pos_mask: Vec<Vec<BitSet>>,
    all_unit_01: bool,
    pub(super) nonneg_lb_rows: Vec<usize>,
    pub(super) max_nonneg_lb_sum: Vec<i128>,
    pub(super) intra_compat: Vec<Option<Vec<BitSet>>>,
    pub(super) inter_compat: Vec<Vec<Option<Vec<BitSet>>>>,
}

#[derive(Clone, Copy)]
pub(super) enum SearchStep {
    Feasible,
    Infeasible,
    LimitReached,
}

pub(crate) type CrossTermsKey = Vec<(usize, u8, i64)>;
type CrossBoundPair = (Option<i128>, Option<i128>);
type CompatMatrix = Option<Vec<BitSet>>;
type CompatTable = Vec<Vec<CompatMatrix>>;
type OrbitPartition = (Vec<Vec<usize>>, Vec<CompatMatrix>);

fn pattern_pair_compatible(
    pat_u: BlockPattern,
    pat_v: BlockPattern,
    imp: &PairImplication,
    u_is_first: bool,
) -> bool {
    for &(lu, lv) in &imp.allowed_pairs {
        let (bit_a, bit_b) = if u_is_first { (lu, lv) } else { (lv, lu) };
        if ((pat_u.mask >> u32::from(bit_a)) & 1) != 0
            && ((pat_v.mask >> u32::from(bit_b)) & 1) != 0
        {
            return true;
        }
    }
    false
}

fn is_symmetric_compat(mat: Option<&Vec<BitSet>>) -> bool {
    let Some(rows) = mat else {
        return true;
    };
    let n = rows.len();
    for (i, row_i) in rows.iter().enumerate() {
        if row_i.len != n {
            return false;
        }
        for (j, row_j) in rows.iter().enumerate().skip(i + 1) {
            if row_i.test(j) != row_j.test(i) {
                return false;
            }
        }
    }
    true
}

pub(crate) fn merge_cross_rows(
    cross_rows: &[CrossLinearRow],
) -> Option<(Vec<CrossTermsKey>, Vec<MergedCross>)> {
    let mut merged_map: BTreeMap<CrossTermsKey, CrossBoundPair> = BTreeMap::new();
    for cr in cross_rows {
        let entry = merged_map.entry(cr.terms.clone()).or_insert((None, None));
        if let Some(lb) = cr.lhs.map(i128::from) {
            entry.0 = Some(entry.0.map_or(lb, |prev| prev.max(lb)));
        }
        if let Some(ub) = cr.rhs.map(i128::from) {
            entry.1 = Some(entry.1.map_or(ub, |prev| prev.min(ub)));
        }
    }
    let mut merged_terms = Vec::with_capacity(merged_map.len());
    let mut cross_bounds = Vec::with_capacity(merged_map.len());
    for (terms, (lhs, rhs)) in merged_map {
        if let (Some(lb), Some(ub)) = (lhs, rhs)
            && lb > ub
        {
            return None;
        }
        merged_terms.push(terms);
        cross_bounds.push(MergedCross { lhs, rhs });
    }
    Some((merged_terms, cross_bounds))
}

struct CanonicalBlocks {
    pats: Vec<Vec<BlockPattern>>,
    orig_idx: Vec<Vec<usize>>,
    sigs: Vec<Vec<Vec<i128>>>,
}

fn canonicalize_block_patterns(
    block_patterns: &[Vec<BlockPattern>],
    merged_terms: &[CrossTermsKey],
) -> CanonicalBlocks {
    let num_blocks = block_patterns.len();
    let num_cross = merged_terms.len();
    let mut block_cross_terms: Vec<Vec<Vec<(u8, i64)>>> =
        vec![vec![Vec::new(); num_cross]; num_blocks];
    for (c_idx, terms) in merged_terms.iter().enumerate() {
        for &(b_id, loc, coeff) in terms {
            if b_id < num_blocks {
                block_cross_terms[b_id][c_idx].push((loc, coeff));
            }
        }
    }

    let mut pats = Vec::with_capacity(num_blocks);
    let mut orig_idx = Vec::with_capacity(num_blocks);
    let mut sigs = Vec::with_capacity(num_blocks);

    for (b_id, raw_pats) in block_patterns.iter().enumerate() {
        let mut items: Vec<(Vec<i128>, u64, usize)> = Vec::with_capacity(raw_pats.len());
        for (orig_i, &pat) in raw_pats.iter().enumerate() {
            let mut sig = vec![0_i128; num_cross];
            for (c_idx, terms) in block_cross_terms[b_id].iter().enumerate() {
                let mut acc = 0_i128;
                for &(loc, coeff) in terms {
                    if ((pat.mask >> u32::from(loc)) & 1) != 0 {
                        acc += i128::from(coeff);
                    }
                }
                sig[c_idx] = acc;
            }
            items.push((sig, pat.mask, orig_i));
        }
        items.sort_unstable();
        let mut b_pats = Vec::with_capacity(items.len());
        let mut b_orig = Vec::with_capacity(items.len());
        let mut b_sigs = Vec::with_capacity(items.len());
        for (sig, mask, orig_i) in items {
            b_sigs.push(sig);
            b_pats.push(BlockPattern { mask });
            b_orig.push(orig_i);
        }
        pats.push(b_pats);
        orig_idx.push(b_orig);
        sigs.push(b_sigs);
    }
    CanonicalBlocks {
        pats,
        orig_idx,
        sigs,
    }
}

fn build_raw_compat(
    canon_pats: &[Vec<BlockPattern>],
    pair_implications: &[PairImplication],
) -> CompatTable {
    let num_blocks = canon_pats.len();
    let mut pair_imps: BTreeMap<(usize, usize), Vec<&PairImplication>> = BTreeMap::new();
    for imp in pair_implications {
        if imp.block_u < num_blocks && imp.block_v < num_blocks && imp.block_u != imp.block_v {
            let key = (imp.block_u.min(imp.block_v), imp.block_u.max(imp.block_v));
            pair_imps.entry(key).or_default().push(imp);
        }
    }

    let mut raw_compat: CompatTable = vec![vec![None; num_blocks]; num_blocks];
    for (&(u, v), imps) in &pair_imps {
        let (nu, nv) = (canon_pats[u].len(), canon_pats[v].len());
        let mut mat_uv = vec![BitSet::new_empty(nv); nu];
        let mut mat_vu = vec![BitSet::new_empty(nu); nv];
        let mut all_ones = true;
        for (pu, &pat_u) in canon_pats[u].iter().enumerate() {
            for (pv, &pat_v) in canon_pats[v].iter().enumerate() {
                if imps
                    .iter()
                    .all(|imp| pattern_pair_compatible(pat_u, pat_v, imp, imp.block_u == u))
                {
                    mat_uv[pu].set(pv);
                    mat_vu[pv].set(pu);
                } else {
                    all_ones = false;
                }
            }
        }
        if !all_ones {
            raw_compat[u][v] = Some(mat_uv);
            raw_compat[v][u] = Some(mat_vu);
        }
    }
    raw_compat
}

fn partition_orbits(canon_sigs: &[Vec<Vec<i128>>], raw_compat: &CompatTable) -> OrbitPartition {
    let num_blocks = canon_sigs.len();
    let mut orbit_blocks: Vec<Vec<usize>> = Vec::new();
    let mut orbit_intra: Vec<CompatMatrix> = Vec::new();

    for w in 0..num_blocks {
        let mut placed = None;
        for o_idx in 0..orbit_blocks.len() {
            let rep = orbit_blocks[o_idx][0];
            if canon_sigs[w] != canon_sigs[rep] {
                continue;
            }
            let ext_ok = (0..num_blocks).all(|k| {
                k == w
                    || orbit_blocks[o_idx].contains(&k)
                    || (raw_compat[w][k] == raw_compat[rep][k]
                        && raw_compat[k][w] == raw_compat[k][rep])
            });
            if !ext_ok {
                continue;
            }
            let mut intra_ok = true;
            let mut cand_intra: Option<&CompatMatrix> = None;
            for &b in &orbit_blocks[o_idx] {
                let mat = &raw_compat[w][b];
                if !is_symmetric_compat(mat.as_ref()) {
                    intra_ok = false;
                    break;
                }
                if orbit_blocks[o_idx].len() >= 2 {
                    if mat != &orbit_intra[o_idx] {
                        intra_ok = false;
                        break;
                    }
                } else {
                    cand_intra = Some(mat);
                }
            }
            if intra_ok {
                if orbit_blocks[o_idx].len() == 1
                    && let Some(mat) = cand_intra
                {
                    orbit_intra[o_idx].clone_from(mat);
                }
                placed = Some(o_idx);
                break;
            }
        }
        if let Some(o_idx) = placed {
            orbit_blocks[o_idx].push(w);
        } else {
            orbit_blocks.push(vec![w]);
            orbit_intra.push(None);
        }
    }
    (orbit_blocks, orbit_intra)
}

impl ProjectedMaster {
    #[must_use]
    pub fn build(
        block_patterns: &[Vec<BlockPattern>],
        cross_rows: &[CrossLinearRow],
        pair_implications: &[PairImplication],
    ) -> Self {
        let num_blocks = block_patterns.len();
        if num_blocks == 0 || block_patterns.iter().any(Vec::is_empty) {
            return Self::trivially_infeasible(num_blocks);
        }
        let Some((merged_terms, cross_bounds)) = merge_cross_rows(cross_rows) else {
            return Self::trivially_infeasible(num_blocks);
        };
        let num_cross = merged_terms.len();
        let canon = canonicalize_block_patterns(block_patterns, &merged_terms);
        let raw_compat = build_raw_compat(&canon.pats, pair_implications);
        let (orbit_blocks, orbit_intra) = partition_orbits(&canon.sigs, &raw_compat);

        let num_orbits = orbit_blocks.len();
        let mut orbits = Vec::with_capacity(num_orbits);
        let mut contrib = Vec::with_capacity(num_orbits);
        let mut pos_mask = Vec::with_capacity(num_orbits);
        let mut all_unit_01 = true;

        for b_ids in &orbit_blocks {
            let rep = b_ids[0];
            let np = canon.pats[rep].len();
            let orig_pat_indices: Vec<Vec<usize>> =
                b_ids.iter().map(|&b| canon.orig_idx[b].clone()).collect();
            orbits.push(Orbit {
                block_ids: b_ids.clone(),
                num_patterns: np,
                orig_pat_indices,
            });
            let mut o_pos = vec![BitSet::new_empty(np); num_cross];
            for (p_idx, sig) in canon.sigs[rep].iter().enumerate() {
                for (c_idx, &v) in sig.iter().enumerate() {
                    if v != 0 && v != 1 {
                        all_unit_01 = false;
                    }
                    if v > 0 {
                        o_pos[c_idx].set(p_idx);
                    }
                }
            }
            contrib.push(canon.sigs[rep].clone());
            pos_mask.push(o_pos);
        }

        let mut inter_compat = vec![vec![None; num_orbits]; num_orbits];
        for o1 in 0..num_orbits {
            let r1 = orbits[o1].block_ids[0];
            for o2 in 0..num_orbits {
                if o1 != o2 {
                    let r2 = orbits[o2].block_ids[0];
                    inter_compat[o1][o2].clone_from(&raw_compat[r1][r2]);
                }
            }
        }

        let nonneg_lb_rows: Vec<usize> = cross_bounds
            .iter()
            .enumerate()
            .filter_map(|(c_idx, cb)| {
                (cb.lhs.is_some()
                    && contrib
                        .iter()
                        .all(|o_c| o_c.iter().all(|sig| sig[c_idx] >= 0)))
                .then_some(c_idx)
            })
            .collect();
        let max_nonneg_lb_sum: Vec<i128> = contrib
            .iter()
            .map(|o_c| {
                o_c.iter()
                    .map(|sig| {
                        nonneg_lb_rows
                            .iter()
                            .fold(0_i128, |acc, &c| acc.saturating_add(sig[c]))
                    })
                    .max()
                    .unwrap_or(0)
            })
            .collect();

        Self {
            num_blocks,
            trivially_infeasible: false,
            orbits,
            cross_bounds,
            contrib,
            pos_mask,
            all_unit_01,
            nonneg_lb_rows,
            max_nonneg_lb_sum,
            intra_compat: orbit_intra,
            inter_compat,
        }
    }

    fn trivially_infeasible(num_blocks: usize) -> Self {
        Self {
            num_blocks,
            trivially_infeasible: true,
            orbits: Vec::new(),
            cross_bounds: Vec::new(),
            contrib: Vec::new(),
            pos_mask: Vec::new(),
            all_unit_01: true,
            nonneg_lb_rows: Vec::new(),
            max_nonneg_lb_sum: Vec::new(),
            intra_compat: Vec::new(),
            inter_compat: Vec::new(),
        }
    }

    #[must_use]
    pub fn solve(&self, max_visits: usize, budget: Budget) -> ProjectedSearchResult {
        if self.trivially_infeasible {
            return ProjectedSearchResult::Infeasible { visits: 0 };
        }
        if self.orbits.len() == 1 && self.all_unit_01 {
            multi::solve_single_orbit_unit(self, max_visits, budget)
        } else {
            multi::solve_multi_orbit_general(self, max_visits, budget)
        }
    }

    pub(super) fn reconstruct_assignment(&self, chosen_per_orbit: &[Vec<usize>]) -> Vec<usize> {
        let mut assignment = vec![0_usize; self.num_blocks];
        for (o_idx, orbit) in self.orbits.iter().enumerate() {
            for (slot, &canon_p) in chosen_per_orbit[o_idx].iter().enumerate() {
                let b_id = orbit.block_ids[slot];
                assignment[b_id] = orbit.orig_pat_indices[slot][canon_p];
            }
        }
        assignment
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projected_master_handles_large_i64_cross_row_cancellation() {
        let big = 5_000_000_000_000_000_000_i64;
        let pats = vec![
            vec![BlockPattern { mask: 0b11 }],
            vec![BlockPattern { mask: 0b1 }],
        ];
        let cross_ok = vec![CrossLinearRow {
            orig_row: 0,
            terms: vec![(0, 0, big), (0, 1, big), (1, 0, -big)],
            lhs: Some(big),
            rhs: Some(big),
        }];
        let budget = Budget::deterministic(None, None).with_work_limit(Some(100_000));
        let master_ok = ProjectedMaster::build(&pats, &cross_ok, &[]);
        assert!(matches!(
            master_ok.solve(1_000, budget),
            ProjectedSearchResult::Feasible(_)
        ));

        let cross_infeas = vec![CrossLinearRow {
            orig_row: 0,
            terms: vec![(0, 0, big), (0, 1, big), (1, 0, big)],
            lhs: None,
            rhs: Some(big),
        }];
        let master_infeas = ProjectedMaster::build(&pats, &cross_infeas, &[]);
        assert!(matches!(
            master_infeas.solve(1_000, budget),
            ProjectedSearchResult::Infeasible { .. }
        ));
    }
}
