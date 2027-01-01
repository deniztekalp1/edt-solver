use crate::budget::Budget;
use crate::search::target_reform_detect::{CrossLinearRow, PairImplication};
use crate::search::target_reform_enum::BlockPattern;
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq)]
struct BitSet {
    words: Vec<u64>,
    len: usize,
}

impl BitSet {
    fn new_empty(len: usize) -> Self {
        Self {
            words: vec![0; len.div_ceil(64)],
            len,
        }
    }
    fn new_all(len: usize) -> Self {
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
    fn set(&mut self, i: usize) {
        self.words[i / 64] |= 1_u64 << (i % 64);
    }
    #[inline]
    fn clear(&mut self, i: usize) {
        self.words[i / 64] &= !(1_u64 << (i % 64));
    }
    #[inline]
    fn test(&self, i: usize) -> bool {
        ((self.words[i / 64] >> (i % 64)) & 1) != 0
    }
    #[inline]
    fn is_empty(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }
    #[inline]
    fn count_ones(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }
    #[inline]
    fn and_assign(&mut self, o: &Self) {
        for (a, &b) in self.words.iter_mut().zip(&o.words) {
            *a &= b;
        }
    }
    #[inline]
    fn and_not_assign(&mut self, o: &Self) {
        for (a, &b) in self.words.iter_mut().zip(&o.words) {
            *a &= !b;
        }
    }
    #[inline]
    fn and_count(&self, o: &Self) -> usize {
        self.words
            .iter()
            .zip(&o.words)
            .map(|(&a, &b)| (a & b).count_ones() as usize)
            .sum()
    }
    fn and_clone(&self, o: &Self) -> Self {
        Self {
            words: self
                .words
                .iter()
                .zip(&o.words)
                .map(|(&a, &b)| a & b)
                .collect(),
            len: self.len,
        }
    }
    fn for_each_one(&self, mut f: impl FnMut(usize)) {
        for (wi, &word) in self.words.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                f(wi * 64 + w.trailing_zeros() as usize);
                w &= w - 1;
            }
        }
    }
    fn collect_ones(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.count_ones());
        self.for_each_one(|idx| out.push(idx));
        out
    }
}

#[derive(Debug, Clone)]
struct Orbit {
    block_ids: Vec<usize>,
    num_patterns: usize,
    orig_pat_indices: Vec<Vec<usize>>,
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

#[derive(Debug, Clone, Default)]
pub struct ProjectedMaster {
    num_blocks: usize,
    trivially_infeasible: bool,
    orbits: Vec<Orbit>,
    cross_bounds: Vec<MergedCross>,
    contrib: Vec<Vec<Vec<i128>>>,
    unit_pos_mask: Vec<BitSet>,
    all_unit_01: bool,
    nonneg_lb_rows: Vec<usize>,
    max_nonneg_lb_sum: Vec<i128>,
    intra_compat: Vec<Option<Vec<BitSet>>>,
    inter_compat: Vec<Vec<Option<Vec<BitSet>>>>,
}

#[derive(Clone, Copy)]
enum SearchStep {
    Feasible,
    Infeasible,
    LimitReached,
}

pub(crate) type CrossTermsKey = Vec<(usize, u8, i64)>;
type CompatMatrix = Option<Vec<BitSet>>;
type CompatTable = Vec<Vec<CompatMatrix>>;

pub(crate) fn merge_cross_rows(
    cross_rows: &[CrossLinearRow],
) -> Option<(Vec<CrossTermsKey>, Vec<MergedCross>)> {
    let mut map: BTreeMap<CrossTermsKey, (Option<i128>, Option<i128>)> = BTreeMap::new();
    for cr in cross_rows {
        let e = map.entry(cr.terms.clone()).or_insert((None, None));
        if let Some(lb) = cr.lhs.map(i128::from) {
            e.0 = Some(e.0.map_or(lb, |p| p.max(lb)));
        }
        if let Some(ub) = cr.rhs.map(i128::from) {
            e.1 = Some(e.1.map_or(ub, |p| p.min(ub)));
        }
    }
    let (mut terms, mut bounds) = (Vec::with_capacity(map.len()), Vec::with_capacity(map.len()));
    for (t, (lhs, rhs)) in map {
        if let (Some(lb), Some(ub)) = (lhs, rhs)
            && lb > ub
        {
            return None;
        }
        terms.push(t);
        bounds.push(MergedCross { lhs, rhs });
    }
    Some((terms, bounds))
}

fn is_symmetric_compat(mat: Option<&Vec<BitSet>>) -> bool {
    mat.is_none_or(|rows| {
        rows.iter().enumerate().all(|(i, ri)| {
            ri.len == rows.len()
                && rows
                    .iter()
                    .enumerate()
                    .skip(i + 1)
                    .all(|(j, rj)| ri.test(j) == rj.test(i))
        })
    })
}

fn build_raw_compat(
    canon_pats: &[Vec<BlockPattern>],
    pair_implications: &[PairImplication],
) -> CompatTable {
    let num_blocks = canon_pats.len();
    let mut pair_imps: BTreeMap<(usize, usize), Vec<&PairImplication>> = BTreeMap::new();
    for imp in pair_implications
        .iter()
        .filter(|i| i.block_u < num_blocks && i.block_v < num_blocks && i.block_u != i.block_v)
    {
        pair_imps
            .entry((imp.block_u.min(imp.block_v), imp.block_u.max(imp.block_v)))
            .or_default()
            .push(imp);
    }
    let mut raw: CompatTable = vec![vec![None; num_blocks]; num_blocks];
    for (&(u, v), imps) in &pair_imps {
        let (nu, nv) = (canon_pats[u].len(), canon_pats[v].len());
        let (mut m_uv, mut m_vu, mut all_ones) = (
            vec![BitSet::new_empty(nv); nu],
            vec![BitSet::new_empty(nu); nv],
            true,
        );
        for (pu, &pat_u) in canon_pats[u].iter().enumerate() {
            for (pv, &pat_v) in canon_pats[v].iter().enumerate() {
                if imps.iter().all(|imp| {
                    let u_first = imp.block_u == u;
                    imp.allowed_pairs.iter().any(|&(lu, lv)| {
                        let (ba, bb) = if u_first { (lu, lv) } else { (lv, lu) };
                        ((pat_u.mask >> u32::from(ba)) & 1) != 0
                            && ((pat_v.mask >> u32::from(bb)) & 1) != 0
                    })
                }) {
                    m_uv[pu].set(pv);
                    m_vu[pv].set(pu);
                } else {
                    all_ones = false;
                }
            }
        }
        if !all_ones {
            raw[u][v] = Some(m_uv);
            raw[v][u] = Some(m_vu);
        }
    }
    raw
}

fn partition_orbits(
    canon_sigs: &[Vec<Vec<i128>>],
    raw_compat: &CompatTable,
) -> (Vec<Vec<usize>>, Vec<CompatMatrix>) {
    let num_blocks = canon_sigs.len();
    let (mut orbit_blocks, mut orbit_intra): (Vec<Vec<usize>>, Vec<CompatMatrix>) =
        (Vec::new(), Vec::new());
    for w in 0..num_blocks {
        let found = (0..orbit_blocks.len()).find(|&o| {
            let rep = orbit_blocks[o][0];
            canon_sigs[w] == canon_sigs[rep]
                && (0..num_blocks).all(|k| {
                    k == w
                        || orbit_blocks[o].contains(&k)
                        || (raw_compat[w][k] == raw_compat[rep][k]
                            && raw_compat[k][w] == raw_compat[k][rep])
                })
                && orbit_blocks[o].iter().all(|&b| {
                    is_symmetric_compat(raw_compat[w][b].as_ref())
                        && (orbit_blocks[o].len() < 2 || raw_compat[w][b] == orbit_intra[o])
                })
        });
        if let Some(o) = found {
            if orbit_blocks[o].len() == 1 {
                orbit_intra[o].clone_from(&raw_compat[w][orbit_blocks[o][0]]);
            }
            orbit_blocks[o].push(w);
        } else {
            orbit_blocks.push(vec![w]);
            orbit_intra.push(None);
        }
    }
    (orbit_blocks, orbit_intra)
}

struct CanonBlocks {
    pats: Vec<Vec<BlockPattern>>,
    orig: Vec<Vec<usize>>,
    sigs: Vec<Vec<Vec<i128>>>,
}

fn canonicalize_block_patterns(
    block_patterns: &[Vec<BlockPattern>],
    merged_terms: &[Vec<(usize, u8, i64)>],
) -> CanonBlocks {
    let (num_blocks, num_cross) = (block_patterns.len(), merged_terms.len());
    let mut block_cross_terms = vec![vec![Vec::new(); num_cross]; num_blocks];
    for (c_idx, terms) in merged_terms.iter().enumerate() {
        for &(b_id, loc, coeff) in terms.iter().filter(|&&(b, _, _)| b < num_blocks) {
            block_cross_terms[b_id][c_idx].push((loc, coeff));
        }
    }
    let (mut pats, mut orig, mut sigs) = (
        Vec::with_capacity(num_blocks),
        Vec::with_capacity(num_blocks),
        Vec::with_capacity(num_blocks),
    );
    for (b_id, raw_pats) in block_patterns.iter().enumerate() {
        let mut items: Vec<(Vec<i128>, u64, usize)> = raw_pats
            .iter()
            .enumerate()
            .map(|(oi, &pat)| {
                let sig = block_cross_terms[b_id]
                    .iter()
                    .map(|t| {
                        t.iter()
                            .filter(|&&(l, _)| ((pat.mask >> u32::from(l)) & 1) != 0)
                            .map(|&(_, c)| i128::from(c))
                            .sum()
                    })
                    .collect();
                (sig, pat.mask, oi)
            })
            .collect();
        items.sort_unstable();
        sigs.push(items.iter().map(|(s, _, _)| s.clone()).collect());
        pats.push(
            items
                .iter()
                .map(|&(_, m, _)| BlockPattern { mask: m })
                .collect(),
        );
        orig.push(items.into_iter().map(|(_, _, oi)| oi).collect());
    }
    CanonBlocks { pats, orig, sigs }
}

impl ProjectedMaster {
    #[must_use]
    pub fn build(
        block_patterns: &[Vec<BlockPattern>],
        cross_rows: &[CrossLinearRow],
        pair_implications: &[PairImplication],
    ) -> Self {
        let num_blocks = block_patterns.len();
        let triv = || Self {
            num_blocks,
            trivially_infeasible: true,
            ..Self::default()
        };
        if num_blocks == 0 || block_patterns.iter().any(Vec::is_empty) {
            return triv();
        }
        let Some((merged_terms, cross_bounds)) = merge_cross_rows(cross_rows) else {
            return triv();
        };
        let num_cross = merged_terms.len();
        let canon = canonicalize_block_patterns(block_patterns, &merged_terms);
        let raw_compat = build_raw_compat(&canon.pats, pair_implications);
        let (orbit_blocks, orbit_intra) = partition_orbits(&canon.sigs, &raw_compat);
        let num_orbits = orbit_blocks.len();
        let (mut orbits, mut contrib, mut all_unit_01) = (
            Vec::with_capacity(num_orbits),
            Vec::with_capacity(num_orbits),
            true,
        );
        for b_ids in &orbit_blocks {
            let rep = b_ids[0];
            orbits.push(Orbit {
                block_ids: b_ids.clone(),
                num_patterns: canon.pats[rep].len(),
                orig_pat_indices: b_ids.iter().map(|&b| canon.orig[b].clone()).collect(),
            });
            all_unit_01 &= canon.sigs[rep]
                .iter()
                .all(|sig| sig.iter().all(|&v| v == 0 || v == 1));
            contrib.push(canon.sigs[rep].clone());
        }
        let unit_pos_mask = if num_orbits == 1 && all_unit_01 {
            let mut masks = vec![BitSet::new_empty(orbits[0].num_patterns); num_cross];
            for (p_idx, sig) in contrib[0].iter().enumerate() {
                for (c_idx, &v) in sig.iter().enumerate() {
                    if v > 0 {
                        masks[c_idx].set(p_idx);
                    }
                }
            }
            masks
        } else {
            Vec::new()
        };
        let inter_compat: Vec<Vec<CompatMatrix>> = (0..num_orbits)
            .map(|o1| {
                (0..num_orbits)
                    .map(|o2| {
                        (o1 != o2)
                            .then(|| {
                                raw_compat[orbits[o1].block_ids[0]][orbits[o2].block_ids[0]].clone()
                            })
                            .flatten()
                    })
                    .collect()
            })
            .collect();
        let nonneg_lb_rows: Vec<usize> = cross_bounds
            .iter()
            .enumerate()
            .filter_map(|(c, cb)| {
                (cb.lhs.is_some() && contrib.iter().all(|oc| oc.iter().all(|s| s[c] >= 0)))
                    .then_some(c)
            })
            .collect();
        let max_nonneg_lb_sum = contrib
            .iter()
            .map(|oc| {
                oc.iter()
                    .map(|s| {
                        nonneg_lb_rows
                            .iter()
                            .fold(0_i128, |a, &c| a.saturating_add(s[c]))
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
            unit_pos_mask,
            all_unit_01,
            nonneg_lb_rows,
            max_nonneg_lb_sum,
            intra_compat: orbit_intra,
            inter_compat,
        }
    }

    fn finish_search(
        &self,
        step: SearchStep,
        chosen: &[Vec<usize>],
        meter: SearchMeter,
    ) -> ProjectedSearchResult {
        if meter.work_acc > 0 {
            crate::work::add(meter.work_acc);
        }
        match step {
            SearchStep::Feasible => {
                let mut assignment = vec![0_usize; self.num_blocks];
                for (o, orbit) in self.orbits.iter().enumerate() {
                    for (slot, &cp) in chosen[o].iter().enumerate() {
                        assignment[orbit.block_ids[slot]] = orbit.orig_pat_indices[slot][cp];
                    }
                }
                ProjectedSearchResult::Feasible(assignment)
            }
            SearchStep::Infeasible => ProjectedSearchResult::Infeasible {
                visits: meter.visits,
            },
            SearchStep::LimitReached => ProjectedSearchResult::LimitReached {
                visits: meter.visits,
            },
        }
    }

    fn cov_feasible(&self, cov: &[i128]) -> bool {
        self.cross_bounds.iter().enumerate().all(|(c, cb)| {
            cb.lhs.is_none_or(|lb| cov[c] >= lb) && cb.rhs.is_none_or(|ub| cov[c] <= ub)
        })
    }

    #[must_use]
    pub fn solve(&self, max_visits: usize, budget: Budget) -> ProjectedSearchResult {
        if self.trivially_infeasible {
            return ProjectedSearchResult::Infeasible { visits: 0 };
        }
        let meter = SearchMeter {
            visits: 0,
            work_acc: 0,
            max_visits,
            budget,
        };
        if self.orbits.len() == 1 && self.all_unit_01 {
            let mult = self.orbits[0].block_ids.len();
            let mut ctx = UnitSearchCtx {
                master: self,
                cov: vec![0; self.cross_bounds.len()],
                chosen: Vec::with_capacity(mult),
                meter,
            };
            let res = ctx.dfs(mult, BitSet::new_all(self.orbits[0].num_patterns));
            self.finish_search(res, &[ctx.chosen], ctx.meter)
        } else {
            let rem: Vec<usize> = self.orbits.iter().map(|o| o.block_ids.len()).collect();
            let total_rem = rem.iter().sum();
            let elig = self
                .orbits
                .iter()
                .map(|o| BitSet::new_all(o.num_patterns))
                .collect();
            let chosen = self
                .orbits
                .iter()
                .map(|o| Vec::with_capacity(o.block_ids.len()))
                .collect();
            let mut ctx = MultiSearchCtx {
                master: self,
                rem,
                cov: vec![0; self.cross_bounds.len()],
                chosen,
                meter,
            };
            let res = ctx.dfs(total_rem, elig);
            self.finish_search(res, &ctx.chosen, ctx.meter)
        }
    }
}

#[derive(Clone, Copy)]
struct SearchMeter {
    visits: usize,
    work_acc: u64,
    max_visits: usize,
    budget: Budget,
}

impl SearchMeter {
    fn step(&mut self) -> bool {
        self.visits += 1;
        self.work_acc += 1;
        if self.visits.is_multiple_of(64) {
            crate::work::add(self.work_acc);
            self.work_acc = 0;
            if self.budget.is_stopped() {
                return false;
            }
        }
        self.visits <= self.max_visits
    }
}

struct UnitSearchCtx<'a> {
    master: &'a ProjectedMaster,
    cov: Vec<i128>,
    chosen: Vec<usize>,
    meter: SearchMeter,
}

impl UnitSearchCtx<'_> {
    fn dfs(&mut self, rem: usize, mut elig: BitSet) -> SearchStep {
        if !self.meter.step() {
            return SearchStep::LimitReached;
        }
        if rem == 0 {
            return if self.master.cov_feasible(&self.cov) {
                SearchStep::Feasible
            } else {
                SearchStep::Infeasible
            };
        }
        for (c, cb) in self.master.cross_bounds.iter().enumerate() {
            if let Some(ub) = cb.rhs {
                if self.cov[c] > ub {
                    return SearchStep::Infeasible;
                }
                if self.cov[c] == ub {
                    elig.and_not_assign(&self.master.unit_pos_mask[c]);
                }
            }
        }
        if elig.is_empty() {
            return SearchStep::Infeasible;
        }
        let rem_i = i128::try_from(rem).unwrap_or(i128::MAX);
        let (mut best_c, mut best_cnt, mut need_sum) = (None, usize::MAX, 0_i128);
        for (c, cb) in self.master.cross_bounds.iter().enumerate() {
            if let Some(lb) = cb.lhs
                && self.cov[c] < lb
            {
                let need = lb - self.cov[c];
                let cnt = elig.and_count(&self.master.unit_pos_mask[c]);
                if need > rem_i || cnt == 0 {
                    return SearchStep::Infeasible;
                }
                need_sum = need_sum.saturating_add(need);
                if cnt < best_cnt {
                    (best_cnt, best_c) = (cnt, Some(c));
                }
            }
        }
        if need_sum > rem_i.saturating_mul(self.master.max_nonneg_lb_sum[0]) {
            return SearchStep::Infeasible;
        }
        let cands = best_c.map_or_else(
            || elig.collect_ones(),
            |c| elig.and_clone(&self.master.unit_pos_mask[c]).collect_ones(),
        );
        let mut cur_elig = elig;
        for p in cands {
            let p_sig = &self.master.contrib[0][p];
            for (cov, &d) in self.cov.iter_mut().zip(p_sig) {
                *cov += d;
            }
            let next_elig = self.master.intra_compat[0]
                .as_ref()
                .map_or_else(|| cur_elig.clone(), |ic| cur_elig.and_clone(&ic[p]));
            self.chosen.push(p);
            let step = self.dfs(rem - 1, next_elig);
            if !matches!(step, SearchStep::Infeasible) {
                return step;
            }
            self.chosen.pop();
            for (cov, &d) in self.cov.iter_mut().zip(p_sig) {
                *cov -= d;
            }
            cur_elig.clear(p);
            if cur_elig.is_empty() {
                break;
            }
        }
        SearchStep::Infeasible
    }
}

struct MultiSearchCtx<'a> {
    master: &'a ProjectedMaster,
    rem: Vec<usize>,
    cov: Vec<i128>,
    chosen: Vec<Vec<usize>>,
    meter: SearchMeter,
}

struct PropBounds {
    min_oc: Vec<Vec<i128>>,
    max_oc: Vec<Vec<i128>>,
    min_rem: Vec<i128>,
    max_rem: Vec<i128>,
}

impl MultiSearchCtx<'_> {
    fn propagate_bounds(&self, elig: &mut [BitSet]) -> Option<PropBounds> {
        let (num_o, num_c) = (self.master.orbits.len(), self.master.cross_bounds.len());
        let (mut min_oc, mut max_oc) = (vec![vec![0; num_c]; num_o], vec![vec![0; num_c]; num_o]);
        let (mut min_rem, mut max_rem) = (vec![0; num_c], vec![0; num_c]);

        for _ in 0..2 {
            let mut changed = false;
            for o in (0..num_o).filter(|&o| self.rem[o] > 0) {
                (!elig[o].is_empty()).then_some(())?;
                min_oc[o].fill(i128::MAX);
                max_oc[o].fill(i128::MIN);
                elig[o].for_each_one(|p| {
                    for (c, &v) in self.master.contrib[o][p].iter().enumerate() {
                        min_oc[o][c] = min_oc[o][c].min(v);
                        max_oc[o][c] = max_oc[o][c].max(v);
                    }
                });
            }
            for c in 0..num_c {
                let (mn, mx) = (0..num_o).filter(|&o| self.rem[o] > 0).fold(
                    (0_i128, 0_i128),
                    |(mn, mx), o| {
                        let r = i128::try_from(self.rem[o]).unwrap_or(i128::MAX);
                        (
                            mn.saturating_add(r.saturating_mul(min_oc[o][c])),
                            mx.saturating_add(r.saturating_mul(max_oc[o][c])),
                        )
                    },
                );
                min_rem[c] = mn;
                max_rem[c] = mx;
                if self.master.cross_bounds[c]
                    .lhs
                    .is_some_and(|lb| self.cov[c].saturating_add(mx) < lb)
                    || self.master.cross_bounds[c]
                        .rhs
                        .is_some_and(|ub| self.cov[c].saturating_add(mn) > ub)
                {
                    return None;
                }
            }
            for o in (0..num_o).filter(|&o| self.rem[o] > 0) {
                for c in 0..num_c {
                    let ub_lim = self.master.cross_bounds[c].rhs.map(|ub| {
                        ub.saturating_sub(self.cov[c])
                            .saturating_sub(min_rem[c].saturating_sub(min_oc[o][c]))
                    });
                    let lb_lim = self.master.cross_bounds[c].lhs.map(|lb| {
                        lb.saturating_sub(self.cov[c])
                            .saturating_sub(max_rem[c].saturating_sub(max_oc[o][c]))
                    });
                    if ub_lim.is_some_and(|l| max_oc[o][c] > l)
                        || lb_lim.is_some_and(|l| min_oc[o][c] < l)
                    {
                        for p in elig[o].collect_ones() {
                            let v = self.master.contrib[o][p][c];
                            if ub_lim.is_some_and(|l| v > l) || lb_lim.is_some_and(|l| v < l) {
                                elig[o].clear(p);
                                changed = true;
                            }
                        }
                        (!elig[o].is_empty()).then_some(())?;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        Some(PropBounds {
            min_oc,
            max_oc,
            min_rem,
            max_rem,
        })
    }

    fn pick_branch_cands(&self, elig: &[BitSet], pb: &PropBounds) -> Option<Vec<(usize, usize)>> {
        let (num_o, num_c) = (self.master.orbits.len(), self.master.cross_bounds.len());
        let mut best_cands: Option<Vec<(usize, usize)>> = None;
        for c in 0..num_c {
            for need_high in [true, false] {
                let viol = if need_high {
                    self.master.cross_bounds[c]
                        .lhs
                        .is_some_and(|lb| self.cov[c].saturating_add(pb.min_rem[c]) < lb)
                } else {
                    self.master.cross_bounds[c]
                        .rhs
                        .is_some_and(|ub| self.cov[c].saturating_add(pb.max_rem[c]) > ub)
                };
                if !viol {
                    continue;
                }
                let mut cands = Vec::new();
                for o in (0..num_o).filter(|&o| self.rem[o] > 0) {
                    let ref_v = if need_high {
                        pb.min_oc[o][c]
                    } else {
                        pb.max_oc[o][c]
                    };
                    elig[o].for_each_one(|p| {
                        let v = self.master.contrib[o][p][c];
                        if (need_high && v > ref_v) || (!need_high && v < ref_v) {
                            cands.push((o, p));
                        }
                    });
                }
                if cands.is_empty() {
                    return None;
                }
                if best_cands
                    .as_ref()
                    .is_none_or(|prev| cands.len() < prev.len())
                {
                    best_cands = Some(cands);
                }
            }
        }
        Some(best_cands.unwrap_or_else(|| {
            let best_o = (0..num_o)
                .filter(|&o| self.rem[o] > 0)
                .min_by_key(|&o| elig[o].count_ones())
                .unwrap_or(0);
            elig[best_o]
                .collect_ones()
                .into_iter()
                .map(|p| (best_o, p))
                .collect()
        }))
    }

    fn dfs(&mut self, total_rem: usize, mut elig: Vec<BitSet>) -> SearchStep {
        if !self.meter.step() {
            return SearchStep::LimitReached;
        }
        if total_rem == 0 {
            return if self.master.cov_feasible(&self.cov) {
                SearchStep::Feasible
            } else {
                SearchStep::Infeasible
            };
        }
        let Some(pb) = self.propagate_bounds(&mut elig) else {
            return SearchStep::Infeasible;
        };
        if !self.master.nonneg_lb_rows.is_empty() {
            let need = self.master.nonneg_lb_rows.iter().fold(0_i128, |acc, &c| {
                acc.saturating_add(
                    self.master.cross_bounds[c]
                        .lhs
                        .map_or(0, |lb| lb.saturating_sub(self.cov[c]).max(0)),
                )
            });
            let cap = self.rem.iter().enumerate().fold(0_i128, |acc, (o, &r)| {
                acc.saturating_add(
                    i128::try_from(r)
                        .unwrap_or(i128::MAX)
                        .saturating_mul(self.master.max_nonneg_lb_sum[o]),
                )
            });
            if need > cap {
                return SearchStep::Infeasible;
            }
        }
        let Some(branch_cands) = self.pick_branch_cands(&elig, &pb) else {
            return SearchStep::Infeasible;
        };

        let mut cur_elig = elig;
        for (o, p) in branch_cands {
            if !cur_elig[o].test(p) {
                continue;
            }
            let p_sig = &self.master.contrib[o][p];
            for (cov, &d) in self.cov.iter_mut().zip(p_sig) {
                *cov += d;
            }
            self.rem[o] -= 1;

            let mut next_elig = cur_elig.clone();
            let mut compat_ok = true;
            if self.rem[o] > 0
                && let Some(ic) = &self.master.intra_compat[o]
            {
                next_elig[o].and_assign(&ic[p]);
                compat_ok &= !next_elig[o].is_empty();
            }
            for (o2, next_set) in next_elig.iter_mut().enumerate() {
                if compat_ok
                    && o2 != o
                    && self.rem[o2] > 0
                    && let Some(mat) = &self.master.inter_compat[o][o2]
                {
                    next_set.and_assign(&mat[p]);
                    compat_ok &= !next_set.is_empty();
                }
            }
            let step = if compat_ok {
                self.chosen[o].push(p);
                let s = self.dfs(total_rem - 1, next_elig);
                if matches!(s, SearchStep::Infeasible) {
                    self.chosen[o].pop();
                }
                s
            } else {
                SearchStep::Infeasible
            };
            if !matches!(step, SearchStep::Infeasible) {
                return step;
            }
            self.rem[o] += 1;
            for (cov, &d) in self.cov.iter_mut().zip(p_sig) {
                *cov -= d;
            }
            cur_elig[o].clear(p);
            if cur_elig[o].is_empty() {
                break;
            }
        }
        SearchStep::Infeasible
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
        let budget = Budget::deterministic(None, None).with_work_limit(Some(100_000));
        assert!(matches!(
            ProjectedMaster::build(
                &pats,
                &[CrossLinearRow {
                    orig_row: 0,
                    terms: vec![(0, 0, big), (0, 1, big), (1, 0, -big)],
                    lhs: Some(big),
                    rhs: Some(big)
                }],
                &[]
            )
            .solve(1_000, budget),
            ProjectedSearchResult::Feasible(_)
        ));
        assert!(matches!(
            ProjectedMaster::build(
                &pats,
                &[CrossLinearRow {
                    orig_row: 0,
                    terms: vec![(0, 0, big), (0, 1, big), (1, 0, big)],
                    lhs: None,
                    rhs: Some(big)
                }],
                &[]
            )
            .solve(1_000, budget),
            ProjectedSearchResult::Infeasible { .. }
        ));
    }
}
