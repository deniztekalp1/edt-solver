//! Certified LP-row conflict extraction and greedy variable-disjoint clique covers
//! for [`BinaryConflictGraph`].

use crate::conflict_graph::{BinLit, BinaryConflictGraph, MAX_PAIRWISE_CLIQUE_LEN};
use crate::lp::LpProblem;
use crate::lp::safe_dual::{add_directed, term_bound_down};

const MAX_EXTRACT_ROW_LEN: usize = 1_500;
const MAX_OPEN_CLIQUE_CHECKS: usize = 64;
const MIN_BIN_COEFF: f64 = 1e-12;
const BIN_BOUND_TOL: f64 = 1e-9;

pub(crate) type WeightedLit = (BinLit, f64);
pub(crate) type CliqueCover = (Vec<Vec<WeightedLit>>, Vec<WeightedLit>);

impl BinaryConflictGraph {
    /// Extracts certified conflicts and cliques from a single `<=` row `sum a_k x_k <= raw_rhs`
    /// using outward-rounded activity bounds.
    pub(crate) fn extract_from_row_terms(
        &mut self,
        terms: &[(usize, f64)],
        raw_rhs: f64,
        is_unfixed_bin: impl Fn(usize) -> bool,
        lb: &[f64],
        ub: &[f64],
        work_rem: &mut usize,
    ) {
        if terms.is_empty()
            || terms.len() > MAX_EXTRACT_ROW_LEN
            || !raw_rhs.is_finite()
            || *work_rem == 0
            || has_duplicate_col(terms)
        {
            return;
        }
        *work_rem = work_rem.saturating_sub(terms.len());

        let mut b_eff_hi = raw_rhs;
        let mut err_scale = add_directed(1.0, raw_rhs.abs(), true);
        let mut bin_terms: Vec<(f64, BinLit)> = Vec::new();

        for &(col, a) in terms {
            if col >= self.num_cols || col >= lb.len() || col >= ub.len() || !a.is_finite() {
                return;
            }
            if a == 0.0 {
                continue;
            }
            if a.abs() > MIN_BIN_COEFF && is_unfixed_bin(col) {
                if a > 0.0 {
                    bin_terms.push((a, BinLit::pos(col)));
                    err_scale = add_directed(err_scale, a, true);
                } else {
                    let w = -a;
                    b_eff_hi = add_directed(b_eff_hi, w, true);
                    err_scale = add_directed(err_scale, w, true);
                    bin_terms.push((w, BinLit::neg(col)));
                }
            } else {
                let Some(lo) = term_bound_down(a, lb[col], ub[col]) else {
                    return;
                };
                b_eff_hi = add_directed(b_eff_hi, -lo, true);
                err_scale = add_directed(err_scale, lo.abs(), true);
            }
            if !b_eff_hi.is_finite() || !err_scale.is_finite() {
                return;
            }
        }
        if bin_terms.is_empty() {
            return;
        }
        let tol = 1e-7 * add_directed(err_scale, b_eff_hi.abs(), true);
        if !tol.is_finite() || b_eff_hi < -tol {
            return;
        }
        let rhs_thresh = add_directed(b_eff_hi, tol, true);
        if !rhs_thresh.is_finite() {
            return;
        }

        bin_terms.sort_by(|l, r| r.0.total_cmp(&l.0).then_with(|| l.1.cmp(&r.1)));
        let mut start = 0usize;
        while start < bin_terms.len() && bin_terms[start].0 > rhs_thresh {
            self.forced_zero.push(bin_terms[start].1);
            self.finalized = false;
            start += 1;
        }
        self.emit_row_cliques(&bin_terms[start..], rhs_thresh, work_rem);
    }

    fn emit_row_cliques(
        &mut self,
        active: &[(f64, BinLit)],
        rhs_thresh: f64,
        work_rem: &mut usize,
    ) {
        if active.len() < 2 || add_directed(active[0].0, active[1].0, false) <= rhs_thresh {
            return;
        }
        let mut prefix_len = 2usize;
        while prefix_len < active.len()
            && add_directed(active[prefix_len - 1].0, active[prefix_len].0, false) > rhs_thresh
        {
            prefix_len += 1;
        }
        let mut clique_lits: Vec<BinLit> = active[..prefix_len].iter().map(|&(_, l)| l).collect();
        let clique_work = if clique_lits.len() <= MAX_PAIRWISE_CLIQUE_LEN {
            clique_lits.len() * (clique_lits.len() - 1) / 2
        } else {
            clique_lits.len()
        };
        if *work_rem < clique_work {
            return;
        }
        *work_rem -= clique_work;
        self.add_clique(&mut clique_lits);

        for &(wi, li) in &active[..prefix_len] {
            if prefix_len >= active.len()
                || add_directed(wi, active[prefix_len].0, false) <= rhs_thresh
            {
                break;
            }
            for &(wj, lj) in &active[prefix_len..] {
                if add_directed(wi, wj, false) <= rhs_thresh {
                    break;
                }
                if *work_rem == 0 || !self.add_conflict(li, lj) {
                    return;
                }
                *work_rem -= 1;
            }
        }
    }

    /// Extracts certified conflicts from both `rhs` and `-lhs` of original rows `0..orig_num_rows`.
    pub(crate) fn extract_from_lp_rows(
        &mut self,
        lp: &LpProblem,
        is_int: &[bool],
        lb: &[f64],
        ub: &[f64],
        orig_num_rows: usize,
        work_budget: usize,
    ) {
        let mut work_rem = work_budget;
        let row_limit = orig_num_rows.min(lp.num_rows);
        let mut terms: Vec<(usize, f64)> = Vec::new();
        let is_unfixed_bin = |col: usize| -> bool {
            col < is_int.len()
                && col < lb.len()
                && col < ub.len()
                && is_int[col]
                && lb[col] >= -BIN_BOUND_TOL
                && lb[col] <= BIN_BOUND_TOL
                && ub[col] >= 1.0 - BIN_BOUND_TOL
                && ub[col] <= 1.0 + BIN_BOUND_TOL
        };

        for r in 0..row_limit {
            if work_rem == 0 {
                break;
            }
            if !lp.orig_row_map.is_empty() && lp.orig_row_map.get(r).is_none_or(Option::is_none) {
                continue;
            }
            let (s, e) = (lp.row_starts[r], lp.row_starts[r + 1]);
            let len = e - s;
            if len == 0 || len > MAX_EXTRACT_ROW_LEN {
                continue;
            }
            if lp.row_rhs[r].is_finite() {
                terms.clear();
                for p in s..e {
                    terms.push((lp.row_cols[p], lp.row_vals[p]));
                }
                self.extract_from_row_terms(
                    &terms,
                    lp.row_rhs[r],
                    is_unfixed_bin,
                    lb,
                    ub,
                    &mut work_rem,
                );
            }
            if work_rem > 0 && lp.row_lhs[r].is_finite() {
                terms.clear();
                for p in s..e {
                    terms.push((lp.row_cols[p], -lp.row_vals[p]));
                }
                self.extract_from_row_terms(
                    &terms,
                    -lp.row_lhs[r],
                    is_unfixed_bin,
                    lb,
                    ub,
                    &mut work_rem,
                );
            }
        }
        let used = work_budget.saturating_sub(work_rem);
        crate::work::add(used.max(1) as u64);
    }

    /// Partitions positive-weight `(BinLit, f64)` pairs into variable-disjoint cliques (`len >= 2`)
    /// and remaining singletons, with every clique sorted by weight descending.
    #[must_use]
    pub(crate) fn greedy_clique_cover(&self, weighted_lits: &[WeightedLit]) -> CliqueCover {
        let cands = self.prepare_cover_candidates(weighted_lits);
        if cands.len() < 2 {
            return (Vec::new(), cands);
        }
        let mut used = vec![false; cands.len()];
        let mut out_cliques = Vec::new();
        self.harvest_compact_cliques(&cands, &mut used, &mut out_cliques);

        let mut by_lit: Vec<(BinLit, u32)> = cands
            .iter()
            .enumerate()
            .map(|(i, &(l, _))| (l, i as u32))
            .collect();
        by_lit.sort_unstable_by_key(|&(l, _)| l);

        let mut open: Vec<Vec<(BinLit, f64)>> = Vec::new();
        let mut cand_open = vec![u32::MAX; cands.len()];
        let mut singletons = Vec::new();
        let mut nbr_qids: Vec<u32> = Vec::new();

        for (ci, &(u, w)) in cands.iter().enumerate() {
            if used[ci] {
                continue;
            }
            if self.degree_hint(u) == 0 {
                singletons.push((u, w));
                continue;
            }
            nbr_qids.clear();
            for &v in &self.adj[u.index()] {
                if let Ok(pos) = by_lit.binary_search_by_key(&v, |&(l, _)| l) {
                    let qid = cand_open[by_lit[pos].1 as usize];
                    if qid != u32::MAX {
                        nbr_qids.push(qid);
                    }
                }
            }
            nbr_qids.sort_unstable();
            nbr_qids.dedup();
            let chosen = nbr_qids
                .iter()
                .take(MAX_OPEN_CLIQUE_CHECKS)
                .copied()
                .find(|&qid| {
                    open[qid as usize]
                        .iter()
                        .all(|&(m, _)| self.conflicts(u, m))
                });
            if let Some(qid) = chosen {
                open[qid as usize].push((u, w));
                cand_open[ci] = qid;
            } else {
                let qid = open.len() as u32;
                open.push(vec![(u, w)]);
                cand_open[ci] = qid;
            }
        }
        for clq in open {
            if clq.len() >= 2 {
                out_cliques.push(clq);
            } else {
                singletons.extend(clq);
            }
        }
        singletons.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        (out_cliques, singletons)
    }

    fn prepare_cover_candidates(&self, weighted_lits: &[(BinLit, f64)]) -> Vec<(BinLit, f64)> {
        let mut cands: Vec<(BinLit, f64)> = weighted_lits
            .iter()
            .copied()
            .filter(|&(l, w)| l.index() < self.num_lits && w.is_finite() && w > 0.0)
            .collect();
        cands.sort_by(|a, b| {
            a.0.col()
                .cmp(&b.0.col())
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| a.0.cmp(&b.0))
        });
        cands.dedup_by_key(|entry| entry.0.col());
        cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        cands
    }

    fn harvest_compact_cliques(
        &self,
        cands: &[(BinLit, f64)],
        used: &mut [bool],
        out_cliques: &mut Vec<Vec<(BinLit, f64)>>,
    ) {
        if self.cliques.is_empty() {
            return;
        }
        let mut hits: Vec<(u32, u32)> = Vec::new();
        for (ci, &(lit, _)) in cands.iter().enumerate() {
            for &cid in &self.lit_to_cliques[lit.index()] {
                hits.push((cid, ci as u32));
            }
        }
        if hits.len() < 2 {
            return;
        }
        hits.sort_unstable();
        let mut groups: Vec<(f64, u32, usize, usize)> = Vec::new();
        let mut start = 0usize;
        while start < hits.len() {
            let cid = hits[start].0;
            let mut end = start + 1;
            while end < hits.len() && hits[end].0 == cid {
                end += 1;
            }
            if end - start >= 2 {
                let gain: f64 = hits[(start + 1)..end]
                    .iter()
                    .map(|&(_, ci)| cands[ci as usize].1)
                    .sum();
                groups.push((gain, cid, start, end));
            }
            start = end;
        }
        groups.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for (_, _, s, e) in groups {
            let mut sub: Vec<(BinLit, f64)> = Vec::new();
            for &(_, ci) in &hits[s..e] {
                if !used[ci as usize] {
                    sub.push(cands[ci as usize]);
                }
            }
            if sub.len() >= 2 {
                for &(_, ci) in &hits[s..e] {
                    used[ci as usize] = true;
                }
                out_cliques.push(sub);
            }
        }
    }

    /// Collects all distinct-column literals `v` conflicting with every literal in `lits`.
    #[allow(dead_code)]
    pub(crate) fn intersect_conflicts(
        &self,
        lits: &[BinLit],
        work_limit: usize,
        out: &mut Vec<BinLit>,
    ) {
        out.clear();
        if lits.is_empty() || lits.iter().any(|l| l.index() >= self.num_lits) {
            return;
        }
        let mut p_idx = 0usize;
        let mut best_deg = self.degree_hint(lits[0]);
        for (i, &lit) in lits.iter().enumerate().skip(1) {
            let deg = self.degree_hint(lit);
            if deg < best_deg {
                best_deg = deg;
                p_idx = i;
            }
        }
        let pivot = lits[p_idx];
        let mut work = 0usize;
        let mut check_cand = |v: BinLit| -> bool {
            if work >= work_limit {
                return false;
            }
            work += 1;
            if lits.iter().any(|u| u.col() == v.col()) {
                return true;
            }
            for (i, &u) in lits.iter().enumerate() {
                if i == p_idx {
                    continue;
                }
                work += 1;
                if !self.conflicts(u, v) {
                    return work < work_limit;
                }
            }
            out.push(v);
            work < work_limit
        };
        for &v in &self.adj[pivot.index()] {
            if !check_cand(v) {
                break;
            }
        }
        'clq: for &cid in &self.lit_to_cliques[pivot.index()] {
            for &v in &self.cliques[cid as usize] {
                if !check_cand(v) {
                    break 'clq;
                }
            }
        }
        out.sort_unstable();
        out.dedup();
    }
}

fn has_duplicate_col(terms: &[(usize, f64)]) -> bool {
    if terms.len() <= 1 || terms.windows(2).all(|w| w[0].0 < w[1].0) {
        return false;
    }
    let mut cols: Vec<usize> = terms.iter().map(|&(c, _)| c).collect();
    cols.sort_unstable();
    cols.windows(2).any(|w| w[0] == w[1])
}
