//! 2-watched binary & general-integer bound-disjunction conflict pool with subsumption filtering,
//! bounded aging/replacement, and VSIDS activity scores.

use crate::problem::MipProblem;
use crate::search::BOUND_TOL;
use crate::search::MAX_CONFLICT_CLAUSES;
use crate::search::conflict_trail::BoundDisjLit;

pub(super) use crate::search::conflict_farkas::{
    ConflictModel, ConflictWorkspace, FarkasLearnResult, learn_conflict_from_node,
    learn_farkas_conflict,
};

pub(super) const MAX_CONFLICT_CLAUSE_LEN: usize = 24;
pub(super) const MAX_GEN_CLAUSES: usize = 512;
pub(super) const MAX_GEN_CLAUSE_LEN: usize = 16;
const PROTECTED_CLAUSE_LEN: usize = 3;

/// Direct O(1) watch entry for length-2 binary conflict clauses.
#[derive(Debug, Clone, Copy)]
pub(super) struct BinWatch {
    pub(super) other_col: u32,
    pub(super) other_forbid: bool,
    pub(super) cid: u32,
}

/// 2-watched literal entry with blocker literal for length >= 3 binary conflict clauses.
#[derive(Debug, Clone, Copy)]
pub(super) struct WatchEntry {
    pub(super) cid: u32,
    pub(super) blocker: (u32, bool),
}

/// General-integer bound-disjunction nogood `\/_i (x[c_i] >= b_i  or  x[c_i] <= b_i)`.
#[derive(Debug, Clone)]
pub(super) struct GenClause {
    pub(super) lits: Vec<BoundDisjLit>,
    pub(super) activity: f64,
    pub(super) lbd: u16,
}

/// Per-propagator mutable 2-watched literal lists for length >= 3 binary clauses.
#[derive(Clone)]
pub(super) struct WatchState {
    epoch: u64,
    synced_len: usize,
    pub(super) watches: Vec<[Vec<WatchEntry>; 2]>,
    pub(super) watch_pos: Vec<(u8, u8)>,
}

impl WatchState {
    pub(super) fn new(num_cols: usize) -> Self {
        Self {
            epoch: 0,
            synced_len: 0,
            watches: vec![[Vec::new(), Vec::new()]; num_cols],
            watch_pos: Vec::new(),
        }
    }

    /// Incrementally syncs watch lists from `store`, picking non-root-falsified watches.
    pub(super) fn sync_from(&mut self, store: &ConflictStore, root_lb: &[f64], root_ub: &[f64]) {
        let n = store.num_cols();
        if self.epoch != store.epoch || self.watches.len() != n {
            if self.watches.len() == n {
                clear_lit_slots(&mut self.watches);
            } else {
                self.watches = vec![[Vec::new(), Vec::new()]; n];
            }
            self.watch_pos.clear();
            self.synced_len = 0;
            self.epoch = store.epoch;
        }
        let has_root = root_lb.len() >= n && root_ub.len() >= n;
        for (cid, cl) in store.clauses.iter().enumerate().skip(self.synced_len) {
            if cl.len() < 3 {
                self.watch_pos.push((0, 1));
                continue;
            }
            let (p0, p1) = if has_root {
                pick_initial_watches(cl, root_lb, root_ub)
            } else {
                (0, 1)
            };
            self.watch_pos.push((p0, p1));
            let l0 = cl[p0 as usize];
            let l1 = cl[p1 as usize];
            self.watches[l0.0 as usize][usize::from(l0.1)].push(WatchEntry {
                cid: cid as u32,
                blocker: l1,
            });
            self.watches[l1.0 as usize][usize::from(l1.1)].push(WatchEntry {
                cid: cid as u32,
                blocker: l0,
            });
        }
        self.synced_len = store.clauses.len();
    }

    fn push_clause_watch(&mut self, cid: usize, clause: &[(u32, bool)]) {
        self.watch_pos.push((0, 1));
        if clause.len() >= 3 {
            let l0 = clause[0];
            let l1 = clause[1];
            self.watches[l0.0 as usize][usize::from(l0.1)].push(WatchEntry {
                cid: cid as u32,
                blocker: l1,
            });
            self.watches[l1.0 as usize][usize::from(l1.1)].push(WatchEntry {
                cid: cid as u32,
                blocker: l0,
            });
        }
        self.synced_len = cid + 1;
    }
}

fn pick_initial_watches(clause: &[(u32, bool)], root_lb: &[f64], root_ub: &[f64]) -> (u8, u8) {
    let mut found = [0u8; 2];
    let mut cnt = 0usize;
    for (idx, &(c_u32, fv)) in clause.iter().enumerate() {
        let c = c_u32 as usize;
        let falsified = (fv && root_lb[c] > 0.5) || (!fv && root_ub[c] < 0.5);
        if !falsified {
            found[cnt] = idx as u8;
            cnt += 1;
            if cnt == 2 {
                return (found[0], found[1]);
            }
        }
    }
    if cnt == 1 {
        (found[0], u8::from(found[0] == 0))
    } else {
        (0, 1)
    }
}

/// Immutable-during-propagation clause store shared across serial and parallel propagators.
#[derive(Clone)]
pub(super) struct ConflictStore {
    clauses: Vec<Vec<(u32, bool)>>,
    clause_activity: Vec<f64>,
    by_first_lit: Vec<[Vec<usize>; 2]>,
    pub(super) bin_watches: Vec<[Vec<BinWatch>; 2]>,
    epoch: u64,
    gen_clauses: Vec<GenClause>,
    pub(super) gen_col_clauses: Vec<[Vec<usize>; 2]>,
}

impl ConflictStore {
    fn new(num_cols: usize) -> Self {
        Self {
            clauses: Vec::new(),
            clause_activity: Vec::new(),
            by_first_lit: vec![[Vec::new(), Vec::new()]; num_cols],
            bin_watches: vec![[Vec::new(), Vec::new()]; num_cols],
            epoch: 1,
            gen_clauses: Vec::new(),
            gen_col_clauses: vec![[Vec::new(), Vec::new()]; num_cols],
        }
    }

    #[inline]
    pub(super) fn num_cols(&self) -> usize {
        self.by_first_lit.len()
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.clauses.is_empty() && self.gen_clauses.is_empty()
    }

    #[inline]
    pub(super) fn has_gen_clauses(&self) -> bool {
        !self.gen_clauses.is_empty()
    }

    #[inline]
    pub(super) fn clause(&self, cid: usize) -> &[(u32, bool)] {
        &self.clauses[cid]
    }

    #[inline]
    pub(super) fn gen_clause(&self, gid: usize) -> &GenClause {
        &self.gen_clauses[gid]
    }

    #[inline]
    pub(super) fn bin_watches_for(&self, col: usize, fixed_val: bool) -> &[BinWatch] {
        self.bin_watches
            .get(col)
            .map_or(&[], |slots| &slots[usize::from(fixed_val)])
    }

    #[inline]
    pub(super) fn gen_clauses_for(&self, col: usize, lb_increased: bool) -> &[usize] {
        self.gen_col_clauses
            .get(col)
            .map_or(&[], |slots| &slots[usize::from(lb_increased)])
    }
}

/// Global pool of learned binary (2-watched) and general-integer bound-disjunction clauses
/// with subsumption filtering, bounded aging/replacement, and VSIDS activity scores.
pub(super) struct ConflictPool {
    store: ConflictStore,
    watches: WatchState,
    activity: Vec<f64>,
    pub(super) max_activity: f64,
    act_inc: f64,
    clause_act_inc: f64,
    gen_act_inc: f64,
    max_clauses: usize,
    max_gen_clauses: usize,
    total_learned: usize,
}

impl ConflictPool {
    pub(super) fn new(num_cols: usize) -> Self {
        Self::with_max_clauses(num_cols, MAX_CONFLICT_CLAUSES)
    }

    pub(super) fn with_max_clauses(num_cols: usize, max_clauses: usize) -> Self {
        let store = ConflictStore::new(num_cols);
        let mut watches = WatchState::new(num_cols);
        watches.epoch = store.epoch;
        Self {
            store,
            watches,
            activity: vec![0.0; num_cols],
            max_activity: 0.0,
            act_inc: 1.0,
            clause_act_inc: 1.0,
            gen_act_inc: 1.0,
            max_clauses,
            max_gen_clauses: MAX_GEN_CLAUSES,
            total_learned: 0,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.store.clauses.len()
    }
    pub(super) fn gen_len(&self) -> usize {
        self.store.gen_clauses.len()
    }
    pub(super) fn total_learned(&self) -> usize {
        self.total_learned
    }
    pub(super) fn max_clauses(&self) -> usize {
        self.max_clauses
    }
    pub(super) fn max_gen_clauses(&self) -> usize {
        self.max_gen_clauses
    }
    pub(super) fn epoch(&self) -> u64 {
        self.store.epoch
    }
    pub(super) fn activity_view(&self) -> (f64, &[f64]) {
        (self.max_activity, &self.activity)
    }
    pub(super) fn activity_snapshot(&self) -> (f64, Vec<f64>) {
        (self.max_activity, self.activity.clone())
    }

    #[cfg(test)]
    pub(super) fn clause(&self, cid: usize) -> &[(u32, bool)] {
        &self.store.clauses[cid]
    }

    pub(super) fn store(&self) -> &ConflictStore {
        &self.store
    }

    pub(super) fn split_mut(&mut self) -> (&ConflictStore, &mut WatchState) {
        (&self.store, &mut self.watches)
    }

    pub(super) fn normalized_activity(&self, col: usize) -> f64 {
        if self.max_activity > 0.0 && col < self.activity.len() {
            self.activity[col] / self.max_activity
        } else {
            0.0
        }
    }

    pub(super) fn bump_literals(&mut self, lits: &[(u32, bool)]) {
        for &(col, _) in lits {
            self.bump_col_raw(col as usize);
        }
        self.act_inc *= 1.05;
    }

    pub(super) fn bump_cols(&mut self, cols: &[u32]) {
        if cols.is_empty() {
            return;
        }
        for &col in cols {
            self.bump_col_raw(col as usize);
        }
        self.act_inc *= 1.05;
    }

    fn bump_col_raw(&mut self, c: usize) {
        if c < self.activity.len() {
            self.activity[c] += self.act_inc;
            self.max_activity = self.max_activity.max(self.activity[c]);
            if self.activity[c] > 1e100 {
                rescale_activities(&mut self.activity, &mut self.act_inc);
                self.max_activity *= 1e-100;
            }
        }
    }

    pub(super) fn bump_clause(&mut self, cid: usize) {
        if let Some(a) = self.store.clause_activity.get_mut(cid) {
            *a += self.clause_act_inc;
            if *a > 1e100 {
                rescale_activities(&mut self.store.clause_activity, &mut self.clause_act_inc);
            }
            self.clause_act_inc *= 1.05;
        }
    }

    pub(super) fn bump_gen_clause(&mut self, gid: usize) {
        if let Some(cl) = self.store.gen_clauses.get_mut(gid) {
            cl.activity += self.gen_act_inc;
            if cl.activity > 1e100 {
                for g in &mut self.store.gen_clauses {
                    g.activity *= 1e-100;
                }
                self.gen_act_inc *= 1e-100;
            }
            self.gen_act_inc *= 1.05;
        }
    }

    /// Re-syncs watch positions after global root bounds tighten so the Watch Invariant holds.
    pub(super) fn notify_root_fix(&mut self, _col: usize, root_lb: &[f64], root_ub: &[f64]) {
        if self.store.clauses.is_empty() {
            return;
        }
        self.store.epoch = self.store.epoch.wrapping_add(1);
        self.watches.sync_from(&self.store, root_lb, root_ub);
    }

    fn find_subsuming_clause(&self, lits: &[(u32, bool)]) -> Option<usize> {
        if lits.len() < 2 {
            return None;
        }
        for &(col_u32, val) in &lits[..lits.len() - 1] {
            for &cid in &self.store.by_first_lit[col_u32 as usize][usize::from(val)] {
                let existing = &self.store.clauses[cid];
                if existing.len() <= lits.len() && is_sorted_subset(existing, lits) {
                    return Some(cid);
                }
            }
        }
        None
    }

    fn push_indexed_clause(&mut self, lits: Vec<(u32, bool)>, act: f64) {
        let cid = self.store.clauses.len();
        let first = lits[0];
        self.store.by_first_lit[first.0 as usize][usize::from(first.1)].push(cid);
        if lits.len() == 2 {
            let ((c0, v0), (c1, v1)) = (lits[0], lits[1]);
            self.store.bin_watches[c0 as usize][usize::from(v0)].push(BinWatch {
                other_col: c1,
                other_forbid: v1,
                cid: cid as u32,
            });
            self.store.bin_watches[c1 as usize][usize::from(v1)].push(BinWatch {
                other_col: c0,
                other_forbid: v0,
                cid: cid as u32,
            });
        }
        self.watches.push_clause_watch(cid, &lits);
        self.store.clauses.push(lits);
        self.store.clause_activity.push(act);
    }

    fn compact_pool(&mut self, incoming_len: usize) {
        if self.max_clauses == 0 || self.store.clauses.len() < self.max_clauses {
            return;
        }
        self.store
            .clause_activity
            .iter_mut()
            .for_each(|a| *a *= 0.5);
        self.clause_act_inc *= 0.5;
        let all_short = self
            .store
            .clauses
            .iter()
            .all(|c| c.len() <= PROTECTED_CLAUSE_LEN);
        let protect_len = if incoming_len == 2 && all_short {
            2
        } else {
            PROTECTED_CLAUSE_LEN
        };
        let max_c_act = self
            .store
            .clause_activity
            .iter()
            .copied()
            .fold(1e-12, f64::max);

        let (mut kept, mut evictable) = (Vec::new(), Vec::new());
        for (cid, clause) in self.store.clauses.iter().enumerate() {
            if clause.len() <= protect_len {
                kept.push((clause.clone(), self.store.clause_activity[cid]));
            } else {
                let lf = clause.len() as f64;
                let avg: f64 = clause
                    .iter()
                    .map(|&(c, _)| self.normalized_activity(c as usize))
                    .sum::<f64>()
                    / lf;
                let score = (self.store.clause_activity[cid] / max_c_act + 0.25 * avg) / lf;
                evictable.push((cid, score, clause.len()));
            }
        }
        if evictable.is_empty() {
            return;
        }
        evictable.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| b.0.cmp(&a.0))
        });
        let max_slots = self
            .max_clauses
            .saturating_sub(1)
            .saturating_sub(kept.len());
        for &(cid, _, _) in evictable.iter().take((evictable.len() / 2).min(max_slots)) {
            kept.push((
                self.store.clauses[cid].clone(),
                self.store.clause_activity[cid],
            ));
        }
        kept.sort_by(|a, b| a.0.len().cmp(&b.0.len()).then_with(|| a.0.cmp(&b.0)));

        self.clear_binary_indices();
        for (clause, act) in kept {
            if self.find_subsuming_clause(&clause).is_none() {
                self.push_indexed_clause(clause, act);
            }
        }
    }

    fn clear_binary_indices(&mut self) {
        self.store.clauses.clear();
        self.store.clause_activity.clear();
        clear_lit_slots(&mut self.store.by_first_lit);
        clear_lit_slots(&mut self.store.bin_watches);
        self.store.epoch = self.store.epoch.wrapping_add(1);
        self.watches.epoch = self.store.epoch;
        self.watches.synced_len = 0;
        self.watches.watch_pos.clear();
        clear_lit_slots(&mut self.watches.watches);
    }

    pub(super) fn add_clause(&mut self, mut lits: Vec<(u32, bool)>) -> bool {
        if self.max_clauses == 0 || lits.len() < 2 || lits.len() > MAX_CONFLICT_CLAUSE_LEN {
            return false;
        }
        lits.sort_unstable();
        lits.dedup();
        if lits.len() < 2
            || lits.windows(2).any(|w| w[0].0 == w[1].0)
            || lits
                .iter()
                .any(|&(c, _)| (c as usize) >= self.store.num_cols())
        {
            return false;
        }
        if let Some(sub_cid) = self.find_subsuming_clause(&lits) {
            self.bump_literals(&lits);
            self.bump_clause(sub_cid);
            return false;
        }
        if self.store.clauses.len() >= self.max_clauses {
            self.compact_pool(lits.len());
            if self.store.clauses.len() >= self.max_clauses {
                return false;
            }
        }
        self.bump_literals(&lits);
        let act = self.clause_act_inc;
        self.clause_act_inc *= 1.05;
        self.push_indexed_clause(lits, act);
        self.total_learned = self.total_learned.saturating_add(1);
        true
    }

    pub(super) fn add_gen_clause(
        &mut self,
        reduced: &MipProblem,
        lits: Vec<BoundDisjLit>,
        lbd: u16,
    ) -> bool {
        if self.max_gen_clauses == 0 || lits.len() < 2 || lits.len() > MAX_GEN_CLAUSE_LEN {
            return false;
        }
        if lits
            .iter()
            .any(|l| (l.col as usize) >= self.store.num_cols() || !l.bound.is_finite())
        {
            return false;
        }
        if let Some(bin_lits) = lits
            .iter()
            .map(|l| l.to_bin_nogood(reduced))
            .collect::<Option<Vec<_>>>()
        {
            return self.add_clause(bin_lits);
        }
        if let Some(dup_gid) = self.find_duplicate_gen_clause(&lits) {
            self.bump_gen_clause(dup_gid);
            return false;
        }
        if self.store.gen_clauses.len() >= self.max_gen_clauses {
            self.compact_gen_pool();
            if self.store.gen_clauses.len() >= self.max_gen_clauses {
                return false;
            }
        }
        let act = self.gen_act_inc;
        self.gen_act_inc *= 1.05;
        let gid = self.store.gen_clauses.len();
        for lit in &lits {
            self.store.gen_col_clauses[lit.col as usize][usize::from(!lit.is_lower)].push(gid);
        }
        self.store.gen_clauses.push(GenClause {
            lits,
            activity: act,
            lbd: lbd.max(1),
        });
        self.total_learned = self.total_learned.saturating_add(1);
        true
    }

    fn find_duplicate_gen_clause(&self, lits: &[BoundDisjLit]) -> Option<usize> {
        let first = lits.first()?;
        let slot = usize::from(!first.is_lower);
        for &gid in &self.store.gen_col_clauses[first.col as usize][slot] {
            let ex = &self.store.gen_clauses[gid].lits;
            if ex.len() == lits.len()
                && ex.iter().zip(lits).all(|(a, b)| {
                    a.col == b.col
                        && a.is_lower == b.is_lower
                        && (a.bound - b.bound).abs() <= BOUND_TOL
                })
            {
                return Some(gid);
            }
        }
        None
    }

    fn compact_gen_pool(&mut self) {
        if self.store.gen_clauses.len() < self.max_gen_clauses {
            return;
        }
        for cl in &mut self.store.gen_clauses {
            cl.activity *= 0.5;
        }
        self.gen_act_inc *= 0.5;
        let max_act = self
            .store
            .gen_clauses
            .iter()
            .map(|c| c.activity)
            .fold(1e-12, f64::max);
        let mut order: Vec<(usize, f64, usize)> = self
            .store
            .gen_clauses
            .iter()
            .enumerate()
            .map(|(gid, cl)| {
                let score =
                    (cl.activity / max_act) / ((cl.lits.len() as f64) * f64::from(cl.lbd.max(1)));
                (gid, score, cl.lits.len())
            })
            .collect();
        order.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| b.0.cmp(&a.0))
        });
        let keep_n = (self.max_gen_clauses / 2).max(1);
        let mut kept: Vec<GenClause> = order
            .into_iter()
            .take(keep_n)
            .map(|(gid, _, _)| self.store.gen_clauses[gid].clone())
            .collect();
        kept.sort_by_key(|a| a.lits.len());

        self.store.gen_clauses.clear();
        clear_lit_slots(&mut self.store.gen_col_clauses);
        for cl in kept {
            let gid = self.store.gen_clauses.len();
            for lit in &cl.lits {
                self.store.gen_col_clauses[lit.col as usize][usize::from(!lit.is_lower)].push(gid);
            }
            self.store.gen_clauses.push(cl);
        }
    }
}

fn clear_lit_slots<T>(slots: &mut [[Vec<T>; 2]]) {
    for s in slots {
        s[0].clear();
        s[1].clear();
    }
}

fn rescale_activities(vals: &mut [f64], inc: &mut f64) {
    for a in vals {
        *a *= 1e-100;
    }
    *inc *= 1e-100;
}

fn is_sorted_subset(sub: &[(u32, bool)], sup: &[(u32, bool)]) -> bool {
    let (mut i, mut j) = (0usize, 0usize);
    while i < sub.len() && j < sup.len() {
        match sub[i].cmp(&sup[j]) {
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Less => return false,
        }
    }
    i == sub.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::lp::LpProblem;
    use crate::paranoia::DebugSolution;
    use crate::presolve::PresolveMap;
    use crate::problem::{ConstraintRow, ObjSense, RowSense, VarType, Variable};
    use crate::search::fbbt::FbbtWork;

    fn make_binary_row_mip(coeffs: &[f64], rhs: f64) -> (MipProblem, PresolveMap, LpProblem) {
        let n = coeffs.len();
        let vars: Vec<Variable> = (0..n)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -1.0,
            })
            .collect();
        let rows = vec![ConstraintRow {
            name: "r0".to_string(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs,
            cols: (0..n).map(|j| ColIdx(j as u32)).collect(),
            vals: coeffs.to_vec(),
        }];
        let reduced = MipProblem::new(
            "farkas_unit_test".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let map = PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: Vec::new(),
            postsolve_ops: Vec::new(),
        };
        let lp = LpProblem::from_mip(&reduced, None, None);
        (reduced, map, lp)
    }

    #[test]
    fn farkas_minimization_drops_redundant_literals_and_passes_paranoia() {
        let (reduced, map, lp) = make_binary_row_mip(&[10.0, 8.0, 3.0, 2.0, 1.0], 15.0);
        let dbg = DebugSolution::new(vec![1.0, 0.0, 1.0, 1.0, 0.0], 1e-6);
        let model = ConflictModel {
            reduced: &reduced,
            map: &map,
            lp: &lp,
            debug_sol: Some(&dbg),
        };
        let mut root_lb = vec![0.0; 5];
        let mut root_ub = vec![1.0; 5];
        let node_lb = vec![1.0; 5];
        let node_ub = vec![1.0; 5];
        let mut ws = ConflictWorkspace::new(&root_lb, &root_ub);
        let mut pool = ConflictPool::new(5);

        let res = learn_farkas_conflict(
            &model,
            &[(0, 1.0)],
            (&mut root_lb, &mut root_ub),
            (&node_lb, &node_ub),
            None,
            &mut ws,
            &mut pool,
        );
        assert_eq!(res, FarkasLearnResult::ClauseAdded);
        assert_eq!(pool.len(), 1);
        assert_eq!(pool.clause(0), &[(0, true), (1, true)]);
    }

    #[test]
    fn farkas_minimization_derives_unit_fixings_and_passes_paranoia() {
        let (reduced, map, lp) = make_binary_row_mip(&[10.0, 9.0, 2.0, 1.0], 7.0);
        let dbg = DebugSolution::new(vec![0.0, 0.0, 1.0, 1.0], 1e-6);
        let model = ConflictModel {
            reduced: &reduced,
            map: &map,
            lp: &lp,
            debug_sol: Some(&dbg),
        };
        let mut root_lb = vec![0.0; 4];
        let mut root_ub = vec![1.0; 4];
        let node_lb = vec![1.0; 4];
        let node_ub = vec![1.0; 4];
        let mut ws = ConflictWorkspace::new(&root_lb, &root_ub);
        let mut pool = ConflictPool::new(4);

        let res = learn_farkas_conflict(
            &model,
            &[(0, 1.0)],
            (&mut root_lb, &mut root_ub),
            (&node_lb, &node_ub),
            None,
            &mut ws,
            &mut pool,
        );
        assert_eq!(res, FarkasLearnResult::UnitFixed);
        assert_eq!(root_ub[0], 0.0);
        assert_eq!(root_ub[1], 0.0);
        assert_eq!(root_ub[2], 1.0);
        assert_eq!(root_ub[3], 1.0);
    }

    #[test]
    fn conflict_pool_subsumption_and_aging_retains_short_and_active_clauses() {
        let mut long_pool = ConflictPool::with_max_clauses(30, 8);
        let len24: Vec<(u32, bool)> = (0..24).map(|i| (i, true)).collect();
        let len25: Vec<(u32, bool)> = (0..25).map(|i| (i, true)).collect();
        assert!(long_pool.add_clause(len24));
        assert!(!long_pool.add_clause(len25));

        let mut pool = ConflictPool::with_max_clauses(20, 6);
        let c_bin = vec![(0, true), (1, true)];
        let c_tri = vec![(2, false), (3, true), (4, false)];
        assert!(pool.add_clause(c_bin.clone()));
        assert!(pool.add_clause(c_tri.clone()));

        assert!(!pool.add_clause(vec![(0, true), (1, true), (5, true), (6, false)]));
        assert_eq!(pool.len(), 2);

        let c_cold = vec![(5, true), (6, true), (7, true), (8, true), (9, true)];
        let c_mid1 = vec![(5, false), (6, true), (10, true), (11, true), (12, true)];
        let c_mid2 = vec![(6, false), (7, true), (13, true), (14, true), (15, true)];
        let c_hot = vec![
            (10, false),
            (11, false),
            (12, false),
            (13, false),
            (14, false),
        ];
        assert!(pool.add_clause(c_cold.clone()));
        assert!(pool.add_clause(c_mid1));
        assert!(pool.add_clause(c_mid2));
        assert!(pool.add_clause(c_hot.clone()));
        assert_eq!(pool.len(), 6);

        for _ in 0..8 {
            assert!(!pool.add_clause(vec![
                (10, false),
                (11, false),
                (12, false),
                (13, false),
                (14, false),
                (19, true),
            ]));
        }

        let c_new = vec![(15, false), (16, true), (17, true), (18, false)];
        assert!(pool.add_clause(c_new.clone()));
        assert!(pool.len() <= 6);

        let stored: Vec<&[(u32, bool)]> = (0..pool.len()).map(|i| pool.clause(i)).collect();
        assert!(stored.contains(&c_bin.as_slice()));
        assert!(stored.contains(&c_tri.as_slice()));
        assert!(stored.contains(&c_hot.as_slice()));
        assert!(stored.contains(&c_new.as_slice()));
        assert!(!stored.contains(&c_cold.as_slice()));

        let (reduced, _map, lp) = make_binary_row_mip(&[1.0; 20], 20.0);
        let mut fbbt = FbbtWork::new(lp.num_rows);
        let mut lb = vec![0.0; 20];
        let mut ub = vec![1.0; 20];
        assert!(fbbt.propagate_from_literals(
            &reduced,
            &lp,
            &mut lb,
            &mut ub,
            &[(0, true)],
            &mut pool
        ));
        assert_eq!(ub[1], 0.0, "c_bin must force x1 = 0 when x0 = 1");
    }

    #[test]
    fn total_learned_is_monotonic_across_compaction_and_counts_binary_and_gen_clauses() {
        let mut pool = ConflictPool::with_max_clauses(20, 4);
        assert_eq!(pool.total_learned(), 0);

        let bin_clauses = [
            vec![(0, true), (1, true), (2, true), (3, true)],
            vec![(0, false), (1, true), (4, true), (5, true)],
            vec![(2, false), (3, true), (6, true), (7, true)],
            vec![(4, false), (5, true), (8, true), (9, true)],
            vec![(6, false), (7, true), (10, true), (11, true)],
            vec![(8, false), (9, true), (12, true), (13, true)],
            vec![(10, false), (11, true), (14, true), (15, true)],
        ];
        for (i, cl) in bin_clauses.iter().enumerate() {
            assert!(pool.add_clause(cl.clone()));
            assert_eq!(pool.total_learned(), i + 1);
            assert!(pool.len() <= 4);
        }
        assert!(
            pool.len() < pool.total_learned(),
            "binary pool compaction must evict clauses without reducing total_learned"
        );
        let count_after_bin = pool.total_learned();
        assert!(!pool.add_clause(vec![(10, false), (11, true), (14, true), (15, true)]));
        assert_eq!(pool.total_learned(), count_after_bin);

        let vars: Vec<Variable> = (0..20)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: if j < 2 {
                    VarType::Binary
                } else {
                    VarType::Integer
                },
                lb: 0.0,
                ub: if j < 2 { 1.0 } else { 1000.0 },
                obj: 0.0,
            })
            .collect();
        let mip = MipProblem::new(
            "gen_total_learned_test".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            Vec::new(),
        );

        let bin_via_gen = vec![
            BoundDisjLit {
                col: 0,
                is_lower: false,
                bound: 0.0,
            },
            BoundDisjLit {
                col: 1,
                is_lower: true,
                bound: 1.0,
            },
        ];
        assert!(pool.add_gen_clause(&mip, bin_via_gen, 2));
        assert_eq!(pool.total_learned(), count_after_bin + 1);
        assert_eq!(pool.gen_len(), 0);

        let start_total = pool.total_learned();
        let n_gen = MAX_GEN_CLAUSES + 5;
        for k in 1..=n_gen {
            let lits = vec![
                BoundDisjLit {
                    col: 2,
                    is_lower: true,
                    bound: k as f64,
                },
                BoundDisjLit {
                    col: 3,
                    is_lower: false,
                    bound: (1000 - k) as f64,
                },
            ];
            assert!(pool.add_gen_clause(&mip, lits, 2));
            assert_eq!(pool.total_learned(), start_total + k);
        }
        assert!(
            pool.gen_len() < n_gen,
            "general pool compaction must evict clauses while total_learned stays monotonic"
        );
        let final_total = pool.total_learned();
        let dup_gen = vec![
            BoundDisjLit {
                col: 2,
                is_lower: true,
                bound: n_gen as f64,
            },
            BoundDisjLit {
                col: 3,
                is_lower: false,
                bound: (1000 - n_gen) as f64,
            },
        ];
        assert!(!pool.add_gen_clause(&mip, dup_gen, 2));
        assert_eq!(pool.total_learned(), final_total);
    }
}
