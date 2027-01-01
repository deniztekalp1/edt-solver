//! Shared 2-watched-literal clause storage, literal encoding/polarity, propagation/backtrack
//! primitives, and VSIDS activity helpers.
//!
//! Store-agnostic building blocks shared by:
//! - `search/cdsearch.rs` (isolated primal-only local search heuristic; never exports clauses)
//! - `search/conflict.rs` (global B&B dual-proof / conflict clause pool)

/// Literal that maps to a two-polarity per-column watch slot `(col, side)`.
pub(super) trait WatchedLit: Copy {
    fn watch_slot(self) -> (usize, usize);
}

impl WatchedLit for (u32, bool) {
    #[inline]
    fn watch_slot(self) -> (usize, usize) {
        (self.0 as usize, usize::from(self.1))
    }
}

/// Integer bound literal `x[col] >= bound` (`is_lower = true`) or `x[col] <= bound` (`false`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct BoundLit {
    pub(super) col: u32,
    pub(super) is_lower: bool,
    pub(super) bound: i64,
}

impl BoundLit {
    #[inline]
    pub(super) const fn new(col: u32, is_lower: bool, bound: i64) -> Self {
        Self {
            col,
            is_lower,
            bound,
        }
    }

    #[inline]
    pub(super) const fn negate(self) -> Self {
        let delta = if self.is_lower { -1 } else { 1 };
        Self::new(self.col, !self.is_lower, self.bound + delta)
    }

    #[inline]
    pub(super) fn from_bin_conflict(col: u32, forbid_val: bool) -> Self {
        Self::new(col, !forbid_val, i64::from(!forbid_val))
    }
}

impl WatchedLit for BoundLit {
    #[inline]
    fn watch_slot(self) -> (usize, usize) {
        (self.col as usize, usize::from(self.is_lower))
    }
}

/// Per-column, two-polarity watch or index table.
pub(super) type LitSlots<T> = Vec<[Vec<T>; 2]>;

pub(super) fn new_lit_slots<T: Clone>(num_cols: usize) -> LitSlots<T> {
    vec![[Vec::new(), Vec::new()]; num_cols]
}

pub(super) fn clear_lit_slots<T>(slots: &mut [[Vec<T>; 2]]) {
    for s in slots {
        s[0].clear();
        s[1].clear();
    }
}

#[inline]
pub(super) fn push_lit_slot<T, L: WatchedLit>(slots: &mut [[Vec<T>; 2]], lit: L, entry: T) {
    let (col, side) = lit.watch_slot();
    slots[col][side].push(entry);
}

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

/// Per-propagator mutable 2-watched literal lists for length >= 3 binary clauses.
#[derive(Clone)]
pub(super) struct WatchState {
    pub(super) epoch: u64,
    synced_len: usize,
    pub(super) watches: LitSlots<WatchEntry>,
    pub(super) watch_pos: Vec<(u8, u8)>,
}

impl WatchState {
    pub(super) fn new(num_cols: usize) -> Self {
        Self {
            epoch: 0,
            synced_len: 0,
            watches: new_lit_slots(num_cols),
            watch_pos: Vec::new(),
        }
    }

    pub(super) fn reset_for_epoch(&mut self, epoch: u64) {
        self.epoch = epoch;
        self.synced_len = 0;
        self.watch_pos.clear();
        clear_lit_slots(&mut self.watches);
    }

    /// Incrementally syncs watch lists from an immutable binary clause slice.
    pub(super) fn sync_clauses(
        &mut self,
        epoch: u64,
        num_cols: usize,
        clauses: &[Vec<(u32, bool)>],
        root_bounds: (&[f64], &[f64]),
    ) {
        if self.epoch != epoch || self.watches.len() != num_cols {
            self.watches.resize_with(num_cols, Default::default);
            self.reset_for_epoch(epoch);
        }
        let (root_lb, root_ub) = root_bounds;
        let has_root = root_lb.len() >= num_cols && root_ub.len() >= num_cols;
        for (cid, cl) in clauses.iter().enumerate().skip(self.synced_len) {
            let pair = if cl.len() >= 3 && has_root {
                pick_initial_watches(cl, root_lb, root_ub)
            } else {
                (0, 1)
            };
            self.watch_pos.push(pair);
            if cl.len() >= 3 {
                self.attach_pair(cid, cl[pair.0 as usize], cl[pair.1 as usize]);
            }
        }
        self.synced_len = clauses.len();
    }

    pub(super) fn push_clause_watch(&mut self, cid: usize, clause: &[(u32, bool)]) {
        self.watch_pos.push((0, 1));
        if clause.len() >= 3 {
            self.attach_pair(cid, clause[0], clause[1]);
        }
        self.synced_len = cid + 1;
    }

    fn attach_pair(&mut self, cid: usize, l0: (u32, bool), l1: (u32, bool)) {
        let cid = cid as u32;
        push_lit_slot(&mut self.watches, l0, WatchEntry { cid, blocker: l1 });
        push_lit_slot(&mut self.watches, l1, WatchEntry { cid, blocker: l0 });
    }
}

fn pick_initial_watches(clause: &[(u32, bool)], root_lb: &[f64], root_ub: &[f64]) -> (u8, u8) {
    let mut it = clause.iter().enumerate().filter_map(|(idx, &(c, fv))| {
        let falsified = (fv && root_lb[c as usize] > 0.5) || (!fv && root_ub[c as usize] < 0.5);
        (!falsified).then_some(idx as u8)
    });
    it.next().map_or((0, 1), |a| {
        (a, it.next().unwrap_or_else(|| u8::from(a == 0)))
    })
}

/// Binary nogood clause storage with subsumption index, length-2 watches, and aging compaction.
#[derive(Clone)]
pub(super) struct BinaryClauseIndex {
    pub(super) clauses: Vec<Vec<(u32, bool)>>,
    pub(super) clause_activity: Vec<f64>,
    by_first_lit: LitSlots<usize>,
    bin_watches: LitSlots<BinWatch>,
    pub(super) epoch: u64,
}

impl BinaryClauseIndex {
    pub(super) fn new(num_cols: usize) -> Self {
        Self {
            clauses: Vec::new(),
            clause_activity: Vec::new(),
            by_first_lit: new_lit_slots(num_cols),
            bin_watches: new_lit_slots(num_cols),
            epoch: 1,
        }
    }

    #[inline]
    pub(super) fn num_cols(&self) -> usize {
        self.by_first_lit.len()
    }

    #[inline]
    pub(super) fn bin_watches_for(&self, col: usize, fixed_val: bool) -> &[BinWatch] {
        self.bin_watches
            .get(col)
            .map_or(&[], |slots| &slots[usize::from(fixed_val)])
    }

    pub(super) fn normalize_clause(
        &self,
        mut lits: Vec<(u32, bool)>,
        max_len: usize,
    ) -> Option<Vec<(u32, bool)>> {
        if lits.len() < 2 || lits.len() > max_len {
            return None;
        }
        lits.sort_unstable();
        lits.dedup();
        let valid = lits.len() >= 2
            && !lits.windows(2).any(|w| w[0].0 == w[1].0)
            && lits.iter().all(|&(c, _)| (c as usize) < self.num_cols());
        valid.then_some(lits)
    }

    pub(super) fn find_subsuming(&self, lits: &[(u32, bool)]) -> Option<usize> {
        lits.split_last()?.1.iter().find_map(|&lit| {
            let (col, side) = lit.watch_slot();
            self.by_first_lit[col][side].iter().copied().find(|&cid| {
                let ex = &self.clauses[cid];
                ex.len() <= lits.len() && is_sorted_subset(ex, lits)
            })
        })
    }

    pub(super) fn push_clause(
        &mut self,
        lits: Vec<(u32, bool)>,
        act: f64,
        watches: &mut WatchState,
    ) {
        let cid = self.clauses.len();
        push_lit_slot(&mut self.by_first_lit, lits[0], cid);
        if lits.len() == 2 {
            let ((c0, v0), (c1, v1)) = (lits[0], lits[1]);
            for (lit, other_col, other_forbid) in [(lits[0], c1, v1), (lits[1], c0, v0)] {
                let bw = BinWatch {
                    other_col,
                    other_forbid,
                    cid: cid as u32,
                };
                push_lit_slot(&mut self.bin_watches, lit, bw);
            }
        }
        watches.push_clause_watch(cid, &lits);
        self.clauses.push(lits);
        self.clause_activity.push(act);
    }

    pub(super) fn clear(&mut self, watches: &mut WatchState) {
        self.clauses.clear();
        self.clause_activity.clear();
        clear_lit_slots(&mut self.by_first_lit);
        clear_lit_slots(&mut self.bin_watches);
        self.epoch = self.epoch.wrapping_add(1);
        watches.reset_for_epoch(self.epoch);
    }

    pub(super) fn compact(
        &mut self,
        limits: (usize, usize, usize),
        watches: &mut WatchState,
        clause_act_inc: &mut f64,
        col_norm_act: impl Fn(usize) -> f64,
    ) {
        let (incoming_len, max_clauses, protected_len) = limits;
        if max_clauses == 0 || self.clauses.len() < max_clauses {
            return;
        }
        for a in &mut self.clause_activity {
            *a *= 0.5;
        }
        *clause_act_inc *= 0.5;
        let all_short = self.clauses.iter().all(|c| c.len() <= protected_len);
        let protect_len = if incoming_len == 2 && all_short {
            2
        } else {
            protected_len
        };
        let max_c_act = self.clause_activity.iter().copied().fold(1e-12, f64::max);

        let (mut kept, mut evictable) = (Vec::new(), Vec::new());
        for (cid, clause) in self.clauses.iter().enumerate() {
            if clause.len() <= protect_len {
                kept.push((clause.clone(), self.clause_activity[cid]));
            } else {
                let lf = clause.len() as f64;
                let avg = clause
                    .iter()
                    .map(|&(c, _)| col_norm_act(c as usize))
                    .sum::<f64>()
                    / lf;
                let score = (self.clause_activity[cid] / max_c_act + 0.25 * avg) / lf;
                evictable.push((cid, score, clause.len()));
            }
        }
        if evictable.is_empty() {
            return;
        }
        sort_evictable(&mut evictable);
        let cap = max_clauses.saturating_sub(1).saturating_sub(kept.len());
        let extra = evictable.iter().take((evictable.len() / 2).min(cap));
        kept.extend(
            extra.map(|&(cid, _, _)| (self.clauses[cid].clone(), self.clause_activity[cid])),
        );
        kept.sort_by(|a, b| a.0.len().cmp(&b.0.len()).then_with(|| a.0.cmp(&b.0)));

        self.clear(watches);
        for (clause, act) in kept {
            if self.find_subsuming(&clause).is_none() {
                self.push_clause(clause, act, watches);
            }
        }
    }
}

/// Self-contained mutable 2-watched-literal clause database with in-place watch swapping.
pub(super) struct WatchedClauseDb<L> {
    pub(super) clauses: Vec<Vec<L>>,
    watches: LitSlots<u32>,
}

impl<L: WatchedLit> WatchedClauseDb<L> {
    pub(super) fn new(num_cols: usize) -> Self {
        Self {
            clauses: Vec::new(),
            watches: new_lit_slots(num_cols),
        }
    }

    pub(super) fn add_clause(&mut self, lits: Vec<L>) -> usize {
        let cid = self.clauses.len();
        if lits.len() >= 2 {
            push_lit_slot(&mut self.watches, lits[0], cid as u32);
            push_lit_slot(&mut self.watches, lits[1], cid as u32);
        }
        self.clauses.push(lits);
        cid
    }

    pub(super) fn propagate_watches<C>(
        &mut self,
        slot: (usize, usize),
        work_used: &mut u64,
        ctx: &mut C,
        lit_state: impl Fn(&C, L) -> (bool, bool),
        mut on_unit: impl FnMut(&mut C, L, usize) -> bool,
    ) -> Option<usize> {
        let (c, s) = slot;
        let mut idx = 0usize;
        while idx < self.watches[c][s].len() {
            let cid = self.watches[c][s][idx] as usize;
            *work_used = work_used.saturating_add(2);
            let cl = &mut self.clauses[cid];
            if cl.len() < 2 {
                idx += 1;
                continue;
            }
            if cl[0].watch_slot() == slot {
                cl.swap(0, 1);
            }
            let other = cl[0];
            let (other_true, other_false) = lit_state(ctx, other);
            if other_true || !lit_state(ctx, cl[1]).1 {
                idx += 1;
                continue;
            }
            if let Some(pos) = (2..cl.len()).find(|&p| !lit_state(ctx, cl[p]).1) {
                cl.swap(1, pos);
                let (nc, ns) = cl[1].watch_slot();
                self.watches[c][s].swap_remove(idx);
                self.watches[nc][ns].push(cid as u32);
                continue;
            }
            idx += 1;
            if other_false || !on_unit(ctx, other, cid) {
                return Some(cid);
            }
        }
        None
    }
}

/// Bumps `vals[idx]` by `*inc`, rescaling the slice on overflow. Returns `true` if rescaled.
#[inline]
pub(super) fn bump_activity(vals: &mut [f64], idx: usize, inc: &mut f64) -> bool {
    vals[idx] += *inc;
    let overflow = vals[idx] > 1e100;
    if overflow {
        for a in vals {
            *a *= 1e-100;
        }
        *inc *= 1e-100;
    }
    overflow
}

/// Deterministic eviction ordering: higher score first, shorter length next, higher id tie-break.
pub(super) fn sort_evictable(order: &mut [(usize, f64, usize)]) {
    order.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| b.0.cmp(&a.0))
    });
}

/// Returns `true` iff sorted literal slice `sub` is a subset of sorted literal slice `sup`.
pub(super) fn is_sorted_subset(sub: &[(u32, bool)], sup: &[(u32, bool)]) -> bool {
    let (mut i, mut j) = (0usize, 0usize);
    while i < sub.len() && j < sup.len() {
        match sub[i].cmp(&sup[j]) {
            std::cmp::Ordering::Equal => (i, j) = (i + 1, j + 1),
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Less => return false,
        }
    }
    i == sub.len()
}

/// Deterministic max-heap ordered by VSIDS activity (with smaller column index tie-break).
pub(super) struct VsidsHeap {
    activity: Vec<f64>,
    heap: Vec<usize>,
    heap_pos: Vec<usize>,
    pub(super) var_inc: f64,
}

impl VsidsHeap {
    pub(super) fn new(activity: Vec<f64>) -> Self {
        let n = activity.len();
        Self {
            activity,
            heap: Vec::with_capacity(n),
            heap_pos: vec![usize::MAX; n],
            var_inc: 1.0,
        }
    }

    #[inline]
    fn heap_gt(&self, a: usize, b: usize) -> bool {
        let ord = self.activity[a].total_cmp(&self.activity[b]);
        ord.is_gt() || (ord.is_eq() && a < b)
    }

    fn sift_up(&mut self, mut pos: usize) {
        let col = self.heap[pos];
        while pos > 0 {
            let parent = (pos - 1) >> 1;
            let pcol = self.heap[parent];
            if !self.heap_gt(col, pcol) {
                break;
            }
            (self.heap[pos], self.heap_pos[pcol]) = (pcol, pos);
            pos = parent;
        }
        (self.heap[pos], self.heap_pos[col]) = (col, pos);
    }

    fn sift_down(&mut self, mut pos: usize) {
        let (len, col) = (self.heap.len(), self.heap[pos]);
        while (pos << 1) + 1 < len {
            let left = (pos << 1) + 1;
            let right = left + 1;
            let best = if right < len && self.heap_gt(self.heap[right], self.heap[left]) {
                right
            } else {
                left
            };
            let bcol = self.heap[best];
            if !self.heap_gt(bcol, col) {
                break;
            }
            (self.heap[pos], self.heap_pos[bcol]) = (bcol, pos);
            pos = best;
        }
        (self.heap[pos], self.heap_pos[col]) = (col, pos);
    }

    pub(super) fn insert(&mut self, col: usize) {
        if self.heap_pos[col] != usize::MAX {
            return;
        }
        let pos = self.heap.len();
        self.heap.push(col);
        self.heap_pos[col] = pos;
        self.sift_up(pos);
    }

    pub(super) fn pop_max(&mut self) -> Option<usize> {
        let top = *self.heap.first()?;
        self.heap_pos[top] = usize::MAX;
        let last = self.heap.pop()?;
        if !self.heap.is_empty() {
            (self.heap[0], self.heap_pos[last]) = (last, 0);
            self.sift_down(0);
        }
        Some(top)
    }

    pub(super) fn bump_var(&mut self, col: usize) {
        let _ = bump_activity(&mut self.activity, col, &mut self.var_inc);
        if self.heap_pos[col] != usize::MAX {
            self.sift_up(self.heap_pos[col]);
        }
    }
}

/// Swaps the highest-decision-level non-UIP literal into position `1` and returns its level.
pub(super) fn select_second_watch_by_level<L: Copy>(
    lits: &mut [L],
    level_of: impl Fn(L) -> u32,
) -> u32 {
    let (mut best_pos, mut best_lvl) = (1usize, 0u32);
    for (idx, &lit) in lits.iter().enumerate().skip(1) {
        let lvl = level_of(lit);
        if lvl > best_lvl {
            (best_lvl, best_pos) = (lvl, idx);
        }
    }
    lits.swap(1, best_pos);
    best_lvl
}

/// Standard Luby restart sequence (0-indexed), capped at `2^20`.
pub(super) fn luby(mut idx: u32) -> u32 {
    let (mut size, mut seq) = (1u32, 0u32);
    while size < idx.saturating_add(1) {
        seq += 1;
        size = size.saturating_mul(2).saturating_add(1);
    }
    while size.saturating_sub(1) != idx {
        size = size.saturating_sub(1) >> 1;
        seq = seq.saturating_sub(1);
        idx %= size;
    }
    1u32 << seq.min(20)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bound_lit_negation_and_bin_conflict_round_trip() {
        let lo = BoundLit::new(3, true, 5);
        assert_eq!(lo.negate(), BoundLit::new(3, false, 4));
        assert_eq!(lo.negate().negate(), lo);

        assert_eq!(
            BoundLit::from_bin_conflict(2, true),
            BoundLit::new(2, false, 0)
        );
        assert_eq!(
            BoundLit::from_bin_conflict(2, false),
            BoundLit::new(2, true, 1)
        );
    }

    #[test]
    fn watched_clause_db_replaces_watch_propagates_unit_and_detects_conflict() {
        let mut db = WatchedClauseDb::new(3);
        let cid = db.add_clause(vec![
            BoundLit::new(0, true, 1),
            BoundLit::new(1, true, 1),
            BoundLit::new(2, true, 1),
        ]);
        let mut state = ([0i64; 3], [1i64; 3], Vec::new());
        state.1[0] = 0; // x0 <= 0 falsifies x0 >= 1
        let mut work = 0u64;
        let eval = |s: &([i64; 3], [i64; 3], Vec<BoundLit>), lit: BoundLit| {
            let c = lit.col as usize;
            let t = if lit.is_lower {
                s.0[c] >= lit.bound
            } else {
                s.1[c] <= lit.bound
            };
            let neg = lit.negate();
            let f = if neg.is_lower {
                s.0[c] >= neg.bound
            } else {
                s.1[c] <= neg.bound
            };
            (t, f)
        };
        let conf = db.propagate_watches((0, 1), &mut work, &mut state, eval, |s, lit, _| {
            s.2.push(lit);
            true
        });
        assert!(conf.is_none());
        assert!(state.2.is_empty(), "watch should move to x2 >= 1");

        state.1[2] = 0; // falsifies moved watch x2 >= 1 -> forces unit x1 >= 1
        let conf = db.propagate_watches((2, 1), &mut work, &mut state, eval, |s, lit, _| {
            s.2.push(lit);
            true
        });
        assert!(conf.is_none());
        assert_eq!(state.2, vec![BoundLit::new(1, true, 1)]);

        state.1[1] = 0; // now all literals falsified -> conflict on cid
        let conf = db.propagate_watches((2, 1), &mut work, &mut state, eval, |_, _, _| true);
        assert_eq!(conf, Some(cid));
    }

    #[test]
    fn vsids_heap_tie_breaks_and_rescales_cleanly() {
        let mut heap = VsidsHeap::new(vec![0.0, 0.0, 0.0]);
        for c in [2, 0, 1] {
            heap.insert(c);
        }
        assert_eq!(heap.pop_max(), Some(0));
        heap.var_inc = 1e100;
        heap.bump_var(2);
        heap.bump_var(2);
        assert_eq!(heap.pop_max(), Some(2));
        assert_eq!(heap.pop_max(), Some(1));
        assert!(heap.var_inc < 1e10);
    }

    #[test]
    fn select_second_watch_and_luby_sequence_match_spec() {
        let mut lits = [
            BoundLit::new(0, true, 1),
            BoundLit::new(1, true, 1),
            BoundLit::new(2, true, 1),
            BoundLit::new(3, true, 1),
        ];
        let lvls = [5u32, 1, 4, 4];
        let bt = select_second_watch_by_level(&mut lits, |l| lvls[l.col as usize]);
        assert_eq!(bt, 4);
        assert_eq!(lits[1].col, 2);
        assert_eq!(
            (0..7).map(luby).collect::<Vec<_>>(),
            vec![1, 1, 2, 1, 1, 2, 4]
        );
    }
}
