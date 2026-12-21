//! Reusable binary conflict graph over positive (`x_j`) and complemented (`1 - x_j`) literals.
//!
//! Stores direct pairwise conflicts (`u + v <= 1`), compact large cliques (`sum l_k <= 1`),
//! and forced-zero literals (`l == 0`), with bounded 1-step transitive closure, zero-allocation
//! implication propagation, and clique intersection queries. Row extraction and greedy clique
//! cover methods live in the sibling `conflict_graph_ops` module.

use std::collections::VecDeque;

pub(crate) const MAX_ADJ_EDGES: usize = 300_000;
const MAX_LIT_DEG: usize = 512;
pub(crate) const MAX_PAIRWISE_CLIQUE_LEN: usize = 32;
const MAX_CLIQUE_ENTRIES: usize = 300_000;
const MAX_CLOSURE_DEG: usize = 24;
const MAX_CLOSURE_EDGES: usize = 40_000;
const MAX_CLOSURE_WORK: usize = 400_000;

/// Compact binary literal encoding `x[col] == 1` (`pos`) or `x[col] == 0` (`neg`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct BinLit(u32);

impl BinLit {
    /// Positive literal representing `x[col] == 1`.
    #[inline]
    #[must_use]
    pub(crate) const fn pos(col: usize) -> Self {
        Self((col as u32) << 1)
    }

    /// Negated literal representing `x[col] == 0`.
    #[inline]
    #[must_use]
    pub(crate) const fn neg(col: usize) -> Self {
        Self(((col as u32) << 1) | 1)
    }

    /// Literal representing `x[col] == val`.
    #[inline]
    #[must_use]
    pub(crate) const fn from_val(col: usize, val: bool) -> Self {
        if val { Self::pos(col) } else { Self::neg(col) }
    }

    /// Variable column index.
    #[inline]
    #[must_use]
    pub(crate) const fn col(self) -> usize {
        (self.0 >> 1) as usize
    }

    /// Truth value assigned to `x[col]` when this literal holds (`true` for `pos`, `false` for `neg`).
    #[inline]
    #[must_use]
    pub(crate) const fn val(self) -> bool {
        (self.0 & 1) == 0
    }

    /// Returns `true` iff this literal represents `x[col] == 0`.
    #[inline]
    #[must_use]
    pub(crate) const fn is_neg(self) -> bool {
        (self.0 & 1) == 1
    }

    /// Returns the complementary literal on the same binary variable.
    #[inline]
    #[must_use]
    pub(crate) const fn negated(self) -> Self {
        Self(self.0 ^ 1)
    }

    /// Dense array index in `0..2 * num_cols`.
    #[inline]
    #[must_use]
    pub(crate) const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Validity scope of conflicts stored in a [`BinaryConflictGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ConflictScope {
    /// Valid for every feasible solution of the problem.
    Global,
    /// Valid only for solutions strictly better than an incumbent cutoff.
    #[allow(dead_code)]
    CutoffDependent,
}

/// Result of propagating implied-false literals from an assumed true root literal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ImpliedFalseResult {
    Consistent,
    Contradiction,
}

/// Reusable timestamped workspace for zero-allocation implication propagation probes.
#[derive(Debug, Default)]
pub(crate) struct ImplicationWork {
    false_stamp: Vec<u32>,
    stamp: u32,
    implied_false: Vec<BinLit>,
    queue: VecDeque<(BinLit, u8)>,
}

impl ImplicationWork {
    /// Allocates a workspace sized for `num_lits` literals.
    #[must_use]
    pub(crate) fn new(num_lits: usize) -> Self {
        Self {
            false_stamp: vec![0; num_lits],
            stamp: 0,
            implied_false: Vec::with_capacity(64),
            queue: VecDeque::with_capacity(64),
        }
    }

    fn prepare(&mut self, num_lits: usize) {
        if self.false_stamp.len() < num_lits {
            self.false_stamp.resize(num_lits, 0);
        }
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.false_stamp.fill(0);
            self.stamp = 1;
        }
        self.implied_false.clear();
        self.queue.clear();
    }

    #[inline]
    fn mark_false(&mut self, lit: BinLit) -> bool {
        let idx = lit.index();
        if self.false_stamp[idx] == self.stamp {
            false
        } else {
            self.false_stamp[idx] = self.stamp;
            self.implied_false.push(lit);
            true
        }
    }

    /// Returns `true` iff `lit` was proven false in the most recent propagation call.
    #[inline]
    #[must_use]
    pub(crate) fn is_false(&self, lit: BinLit) -> bool {
        self.stamp != 0
            && self
                .false_stamp
                .get(lit.index())
                .is_some_and(|&s| s == self.stamp)
    }

    /// Deduplicated slice of all literals proven false in the most recent propagation call.
    #[inline]
    #[must_use]
    pub(crate) fn implied_false(&self) -> &[BinLit] {
        &self.implied_false
    }
}

/// Binary conflict graph storing pairwise conflicts, compact large cliques, and forced-zero literals.
#[derive(Debug, Clone)]
pub(crate) struct BinaryConflictGraph {
    scope: ConflictScope,
    pub(crate) num_cols: usize,
    pub(crate) num_lits: usize,
    pub(crate) adj: Vec<Vec<BinLit>>,
    pub(crate) cliques: Vec<Vec<BinLit>>,
    pub(crate) lit_to_cliques: Vec<Vec<u32>>,
    pub(crate) forced_zero: Vec<BinLit>,
    edge_count: usize,
    clique_entries: usize,
    pub(crate) finalized: bool,
}

impl BinaryConflictGraph {
    /// Creates an empty conflict graph over `num_cols` variables with the given validity `scope`.
    #[must_use]
    pub(crate) fn new(num_cols: usize, scope: ConflictScope) -> Self {
        let num_lits = num_cols.saturating_mul(2);
        Self {
            scope,
            num_cols,
            num_lits,
            adj: vec![Vec::new(); num_lits],
            cliques: Vec::new(),
            lit_to_cliques: vec![Vec::new(); num_lits],
            forced_zero: Vec::new(),
            edge_count: 0,
            clique_entries: 0,
            finalized: true,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn scope(&self) -> ConflictScope {
        self.scope
    }

    #[inline]
    #[must_use]
    pub(crate) const fn num_cols(&self) -> usize {
        self.num_cols
    }

    #[inline]
    #[must_use]
    #[allow(dead_code)]
    pub(crate) const fn num_lits(&self) -> usize {
        self.num_lits
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.edge_count == 0 && self.cliques.is_empty() && self.forced_zero.is_empty()
    }

    #[inline]
    #[must_use]
    pub(crate) fn forced_zero(&self) -> &[BinLit] {
        &self.forced_zero
    }

    #[inline]
    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn cliques(&self) -> &[Vec<BinLit>] {
        &self.cliques
    }

    #[inline]
    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn adj(&self, lit: BinLit) -> &[BinLit] {
        self.adj.get(lit.index()).map_or(&[], Vec::as_slice)
    }

    /// Records a binary conflict `u + v <= 1` (`!(u && v)`).
    pub(crate) fn add_conflict(&mut self, u: BinLit, v: BinLit) -> bool {
        if u.index() >= self.num_lits || v.index() >= self.num_lits {
            return false;
        }
        if u == v {
            self.forced_zero.push(u);
            self.finalized = false;
            return true;
        }
        if u == v.negated()
            || self.edge_count >= MAX_ADJ_EDGES
            || self.adj[u.index()].len() >= MAX_LIT_DEG
            || self.adj[v.index()].len() >= MAX_LIT_DEG
        {
            return false;
        }
        self.adj[u.index()].push(v);
        self.adj[v.index()].push(u);
        self.edge_count += 1;
        self.finalized = false;
        true
    }

    /// Records the implication `from => to` (equivalently `from + ~to <= 1`).
    #[allow(dead_code)]
    pub(crate) fn add_implication(&mut self, from: BinLit, to: BinLit) -> bool {
        self.add_conflict(from, to.negated())
    }

    /// Records a clique `sum_{l in lits} l <= 1`.
    pub(crate) fn add_clique(&mut self, lits: &mut Vec<BinLit>) {
        let num_lits = self.num_lits;
        lits.retain(|l| l.index() < num_lits);
        lits.sort_unstable();
        lits.dedup();
        if lits.len() < 2 {
            return;
        }
        let mut comp_col: Option<usize> = None;
        let mut multiple_comp = false;
        for w in lits.windows(2) {
            if w[0].col() == w[1].col() {
                if comp_col.is_some() {
                    multiple_comp = true;
                } else {
                    comp_col = Some(w[0].col());
                }
            }
        }
        if let Some(cc) = comp_col {
            for &lit in lits.iter() {
                if multiple_comp || lit.col() != cc {
                    self.forced_zero.push(lit);
                }
            }
            self.finalized = false;
            return;
        }
        if lits.len() <= MAX_PAIRWISE_CLIQUE_LEN {
            for i in 0..lits.len() {
                for j in (i + 1)..lits.len() {
                    if self.edge_count >= MAX_ADJ_EDGES {
                        return;
                    }
                    let _ = self.add_conflict(lits[i], lits[j]);
                }
            }
            return;
        }
        if self.clique_entries + lits.len() > MAX_CLIQUE_ENTRIES {
            return;
        }
        let Ok(cid) = u32::try_from(self.cliques.len()) else {
            return;
        };
        for &u in lits.iter() {
            self.lit_to_cliques[u.index()].push(cid);
        }
        self.clique_entries += lits.len();
        self.cliques.push(std::mem::take(lits));
        self.finalized = false;
    }

    /// Ingests pairwise forbidden assignments `(c0, v0, c1, v1)` meaning `!(x[c0]==v0 && x[c1]==v1)`.
    pub(crate) fn ingest_binary_conflicts(
        &mut self,
        pairs: &[(usize, bool, usize, bool)],
        is_unfixed_bin: impl Fn(usize) -> bool,
    ) {
        for &(c0, v0, c1, v1) in pairs {
            if c0 < self.num_cols && c1 < self.num_cols && is_unfixed_bin(c0) && is_unfixed_bin(c1)
            {
                let _ = self.add_conflict(BinLit::from_val(c0, v0), BinLit::from_val(c1, v1));
            }
        }
    }

    /// Sorts and deduplicates adjacency/clique lists, optionally runs bounded 1-step closure.
    pub(crate) fn finalize(&mut self, run_closure: bool) {
        self.sort_and_dedup_lists();
        if run_closure {
            self.run_one_step_closure();
            self.sort_and_dedup_lists();
        }
        self.edge_count = self.adj.iter().map(Vec::len).sum::<usize>() / 2;
        self.finalized = true;
    }

    fn sort_and_dedup_lists(&mut self) {
        for list in &mut self.adj {
            list.sort_unstable();
            list.dedup();
        }
        for list in &mut self.lit_to_cliques {
            list.sort_unstable();
            list.dedup();
        }
        self.forced_zero.sort_unstable();
        self.forced_zero.dedup();
    }

    fn run_one_step_closure(&mut self) {
        let mut new_edges: Vec<(BinLit, BinLit)> = Vec::new();
        let mut new_forced: Vec<BinLit> = Vec::new();
        let mut work_rem = MAX_CLOSURE_WORK;

        'cols: for col in 0..self.num_cols {
            let (pos, neg) = (BinLit::pos(col), BinLit::neg(col));
            let (p_len, n_len) = (self.adj[pos.index()].len(), self.adj[neg.index()].len());
            if p_len == 0 || n_len == 0 || p_len > MAX_CLOSURE_DEG || n_len > MAX_CLOSURE_DEG {
                continue;
            }
            for &u in &self.adj[neg.index()] {
                for &v in &self.adj[pos.index()] {
                    if work_rem == 0 || new_edges.len() >= MAX_CLOSURE_EDGES {
                        break 'cols;
                    }
                    work_rem -= 1;
                    if u == v {
                        new_forced.push(u);
                    } else if u.col() != v.col() && self.adj[u.index()].binary_search(&v).is_err() {
                        new_edges.push((u, v));
                    }
                }
            }
        }
        let used = MAX_CLOSURE_WORK.saturating_sub(work_rem);
        if used > 0 {
            crate::work::add(used as u64);
        }
        self.forced_zero.extend(new_forced);
        for (u, v) in new_edges {
            let _ = self.add_conflict(u, v);
        }
    }

    /// Returns `true` iff distinct-column literals `u` and `v` satisfy `u + v <= 1` in this graph.
    #[must_use]
    pub(crate) fn conflicts(&self, u: BinLit, v: BinLit) -> bool {
        if u.index() >= self.num_lits || v.index() >= self.num_lits || u.col() == v.col() {
            return false;
        }
        let (a_u, a_v) = (&self.adj[u.index()], &self.adj[v.index()]);
        let in_adj = if a_u.len() <= a_v.len() {
            if self.finalized {
                a_u.binary_search(&v).is_ok()
            } else {
                a_u.contains(&v)
            }
        } else if self.finalized {
            a_v.binary_search(&u).is_ok()
        } else {
            a_v.contains(&u)
        };
        if in_adj {
            return true;
        }
        let (c_u, c_v) = (
            &self.lit_to_cliques[u.index()],
            &self.lit_to_cliques[v.index()],
        );
        if c_u.is_empty() || c_v.is_empty() {
            return false;
        }
        if self.finalized {
            sorted_slices_intersect(c_u, c_v)
        } else {
            c_u.iter().any(|cid| c_v.contains(cid))
        }
    }

    /// Fast upper-bound estimate of the number of conflict neighbors of `u`.
    #[inline]
    #[must_use]
    pub(crate) fn degree_hint(&self, u: BinLit) -> usize {
        if u.index() >= self.num_lits {
            return 0;
        }
        let clq_deg: usize = self.lit_to_cliques[u.index()]
            .iter()
            .map(|&cid| self.cliques[cid as usize].len().saturating_sub(1))
            .sum();
        self.adj[u.index()].len().saturating_add(clq_deg)
    }

    /// Invokes `f(v)` for every distinct-column literal `v` conflicting with `u`.
    #[allow(dead_code)]
    pub(crate) fn for_each_conflict(&self, u: BinLit, mut f: impl FnMut(BinLit)) {
        if u.index() >= self.num_lits {
            return;
        }
        let u_col = u.col();
        for &v in &self.adj[u.index()] {
            if v.col() != u_col {
                f(v);
            }
        }
        for &cid in &self.lit_to_cliques[u.index()] {
            for &v in &self.cliques[cid as usize] {
                if v.col() != u_col {
                    f(v);
                }
            }
        }
    }

    /// Propagates literals implied false when assuming `root == 1`, up to `max_hops` and `work_limit`.
    pub(crate) fn collect_implied_false(
        &self,
        root: BinLit,
        max_hops: u8,
        work_limit: usize,
        ws: &mut ImplicationWork,
    ) -> ImpliedFalseResult {
        ws.prepare(self.num_lits);
        if root.index() >= self.num_lits {
            return ImpliedFalseResult::Consistent;
        }
        if self.is_forced_zero(root) {
            return ImpliedFalseResult::Contradiction;
        }
        ws.mark_false(root.negated());
        ws.queue.push_back((root, 0));

        let mut work = 0usize;
        while let Some((cur, depth)) = ws.queue.pop_front() {
            if work >= work_limit {
                break;
            }
            let cur_col = cur.col();
            for &v in &self.adj[cur.index()] {
                work += 1;
                if v.col() != cur_col
                    && !self.process_implied_neighbor(root, v, depth, max_hops, ws)
                {
                    return ImpliedFalseResult::Contradiction;
                }
                if work >= work_limit {
                    return ImpliedFalseResult::Consistent;
                }
            }
            for &cid in &self.lit_to_cliques[cur.index()] {
                for &v in &self.cliques[cid as usize] {
                    work += 1;
                    if v.col() != cur_col
                        && !self.process_implied_neighbor(root, v, depth, max_hops, ws)
                    {
                        return ImpliedFalseResult::Contradiction;
                    }
                    if work >= work_limit {
                        return ImpliedFalseResult::Consistent;
                    }
                }
            }
        }
        ImpliedFalseResult::Consistent
    }

    #[inline]
    fn is_forced_zero(&self, lit: BinLit) -> bool {
        if self.forced_zero.is_empty() {
            false
        } else if self.finalized {
            self.forced_zero.binary_search(&lit).is_ok()
        } else {
            self.forced_zero.contains(&lit)
        }
    }

    #[inline]
    fn process_implied_neighbor(
        &self,
        root: BinLit,
        v: BinLit,
        depth: u8,
        max_hops: u8,
        ws: &mut ImplicationWork,
    ) -> bool {
        let v_neg = v.negated();
        if v == root || ws.is_false(v_neg) || self.is_forced_zero(v_neg) {
            return false;
        }
        if ws.mark_false(v) && depth + 1 < max_hops {
            ws.queue.push_back((v_neg, depth + 1));
        }
        true
    }
}

#[inline]
fn sorted_slices_intersect(a: &[u32], b: &[u32]) -> bool {
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Equal => return true,
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::lp::LpProblem;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    #[test]
    fn bin_lit_roundtrips_and_negation() {
        for col in [0usize, 1, 7, 42, 10_000] {
            let p = BinLit::pos(col);
            let n = BinLit::neg(col);
            assert_eq!(p.col(), col);
            assert_eq!(n.col(), col);
            assert!(p.val());
            assert!(!n.val());
            assert!(!p.is_neg());
            assert!(n.is_neg());
            assert_eq!(p.negated(), n);
            assert_eq!(n.negated(), p);
            assert_eq!(BinLit::from_val(col, true), p);
            assert_eq!(BinLit::from_val(col, false), n);
            assert_eq!(p.index(), 2 * col);
            assert_eq!(n.index(), 2 * col + 1);
        }
    }

    #[test]
    fn direct_conflicts_large_cliques_closure_and_queries() {
        let mut g = BinaryConflictGraph::new(50, ConflictScope::Global);
        assert!(g.is_empty());
        assert_eq!(g.scope(), ConflictScope::Global);
        assert_eq!(g.num_cols(), 50);
        assert_eq!(g.num_lits(), 100);

        assert!(g.add_conflict(BinLit::pos(0), BinLit::pos(0)));
        assert!(!g.add_conflict(BinLit::pos(1), BinLit::neg(1)));

        assert!(g.add_implication(BinLit::pos(1), BinLit::pos(2)));
        assert!(g.add_implication(BinLit::pos(2), BinLit::pos(3)));

        let mut big: Vec<BinLit> = (10..46).map(BinLit::pos).collect();
        g.add_clique(&mut big);

        let mut comp_clq = vec![BinLit::pos(4), BinLit::neg(4), BinLit::pos(5)];
        g.add_clique(&mut comp_clq);

        g.finalize(true);
        assert!(!g.is_empty());
        assert!(g.forced_zero().contains(&BinLit::pos(0)));
        assert!(g.forced_zero().contains(&BinLit::pos(5)));
        assert!(!g.forced_zero().contains(&BinLit::pos(4)));
        assert_eq!(g.cliques().len(), 1);
        assert_eq!(g.cliques()[0].len(), 36);

        assert!(g.conflicts(BinLit::pos(1), BinLit::neg(3)));
        assert!(!g.conflicts(BinLit::pos(1), BinLit::neg(1)));
        assert!(g.conflicts(BinLit::pos(10), BinLit::pos(45)));
        assert!(!g.conflicts(BinLit::pos(10), BinLit::neg(45)));

        let mut nbrs = Vec::new();
        g.for_each_conflict(BinLit::pos(10), |v| nbrs.push(v));
        assert_eq!(nbrs.len(), 35);
        assert!(nbrs.contains(&BinLit::pos(45)));

        let mut common = Vec::new();
        g.intersect_conflicts(&[BinLit::pos(10), BinLit::pos(11)], 10_000, &mut common);
        assert_eq!(common.len(), 34);
        assert!(common.contains(&BinLit::pos(45)));
        assert!(!common.contains(&BinLit::pos(10)));
        assert!(!common.contains(&BinLit::pos(11)));
    }

    #[test]
    fn implication_propagation_detects_multi_hop_and_contradiction() {
        let mut g = BinaryConflictGraph::new(6, ConflictScope::Global);
        g.add_implication(BinLit::pos(0), BinLit::pos(1));
        g.add_implication(BinLit::pos(1), BinLit::pos(2));
        g.add_implication(BinLit::pos(2), BinLit::neg(3));
        g.add_implication(BinLit::pos(4), BinLit::pos(5));
        g.add_implication(BinLit::pos(4), BinLit::neg(5));
        g.finalize(false);

        let mut ws = ImplicationWork::new(g.num_lits());
        let res = g.collect_implied_false(BinLit::pos(0), 3, 1_000, &mut ws);
        assert_eq!(res, ImpliedFalseResult::Consistent);
        assert!(ws.is_false(BinLit::neg(0)));
        assert!(ws.is_false(BinLit::neg(1)));
        assert!(ws.is_false(BinLit::neg(2)));
        assert!(ws.is_false(BinLit::pos(3)));
        assert!(!ws.is_false(BinLit::pos(1)));

        let contra = g.collect_implied_false(BinLit::pos(4), 2, 1_000, &mut ws);
        assert_eq!(contra, ImpliedFalseResult::Contradiction);
    }

    #[test]
    fn greedy_clique_cover_is_variable_disjoint_and_valid() {
        let mut g = BinaryConflictGraph::new(45, ConflictScope::Global);
        let mut small = vec![BinLit::pos(0), BinLit::pos(1), BinLit::pos(2)];
        g.add_clique(&mut small);
        let mut small2 = vec![BinLit::pos(2), BinLit::pos(3), BinLit::pos(4)];
        g.add_clique(&mut small2);
        let mut big: Vec<BinLit> = (10..45).map(BinLit::pos).collect();
        g.add_clique(&mut big);
        g.finalize(false);

        let mut weighted = vec![
            (BinLit::pos(0), 10.0),
            (BinLit::pos(1), 8.0),
            (BinLit::pos(2), 7.0),
            (BinLit::pos(3), 6.0),
            (BinLit::pos(4), 5.0),
            (BinLit::pos(5), 4.0),
        ];
        for c in 10..45 {
            weighted.push((BinLit::pos(c), 100.0 - c as f64));
        }
        let (cliques, singletons) = g.greedy_clique_cover(&weighted);

        let mut seen_cols = [false; 45];
        for clq in &cliques {
            assert!(clq.len() >= 2);
            for w in clq.windows(2) {
                assert!(w[0].1 >= w[1].1);
            }
            for i in 0..clq.len() {
                let col = clq[i].0.col();
                assert!(!seen_cols[col], "duplicate col {col} in clique cover");
                seen_cols[col] = true;
                for j in (i + 1)..clq.len() {
                    assert!(g.conflicts(clq[i].0, clq[j].0));
                }
            }
        }
        for &(lit, _) in &singletons {
            let col = lit.col();
            assert!(!seen_cols[col], "col {col} in both clique and singletons");
            seen_cols[col] = true;
        }
        assert!(singletons.iter().any(|&(l, _)| l == BinLit::pos(5)));
    }

    #[test]
    fn outward_rounded_extraction_prevents_cancellation_false_conflicts() {
        let vars = vec![
            Variable {
                name: "x0".into(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 0.0,
            },
            Variable {
                name: "x1".into(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 0.0,
            },
            Variable {
                name: "x2".into(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 0.0,
            },
        ];
        let rows = vec![ConstraintRow {
            name: "cancel".into(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 0.0,
            cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
            vals: vec![1e9, -1e9, 5e-4],
        }];
        let mip = MipProblem::new(
            "cancel_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        let is_int = vec![true; 3];
        let mut g = BinaryConflictGraph::new(3, ConflictScope::Global);
        g.extract_from_lp_rows(&lp, &is_int, &lp.col_lb, &lp.col_ub, lp.num_rows, 100_000);
        g.finalize(true);

        assert!(g.conflicts(BinLit::pos(0), BinLit::neg(1)));
        assert!(
            !g.conflicts(BinLit::pos(0), BinLit::pos(2)),
            "catastrophic cancellation row must not emit false conflict (x0, x2)"
        );
        assert_eq!(g.forced_zero(), []);
    }
}
