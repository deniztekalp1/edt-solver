use crate::budget::Budget;
use crate::reformulate::Rat128;
use crate::search::assign_pricing_detect::{AssignmentModel, JobSense};
use crate::search::assign_pricing_dp::PricedPattern;
use crate::search::assign_pricing_master::remaining_work_cap;
use std::ops::Range;

/// Maximum number of jobs supported by the stack-allocated [`BitSet256`] search.
pub const MAX_COMPRESSED_JOBS: usize = 256;

/// Default recursive node visit cap for compressed zero-loss search.
pub const DEFAULT_ZERO_LOSS_MAX_VISITS: usize = 50_000;

const WORK_FLUSH_BATCH: u64 = 32;

/// Fixed-width 256-bit stack-allocated bitset for zero-allocation cover search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BitSet256(pub [u64; 4]);

impl BitSet256 {
    pub const EMPTY: Self = Self([0; 4]);

    #[inline]
    #[must_use]
    pub fn all_below(n: usize) -> Self {
        Self(std::array::from_fn(|i| {
            let bits = n.saturating_sub(i * 64);
            if bits >= 64 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            }
        }))
    }

    #[inline]
    pub const fn set(&mut self, idx: usize) {
        self.0[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline]
    #[must_use]
    pub const fn test(self, idx: usize) -> bool {
        (self.0[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3]) == 0
    }

    #[inline]
    #[must_use]
    pub fn intersects(self, other: Self) -> bool {
        !self.intersection(other).is_empty()
    }

    #[inline]
    pub fn union_with(&mut self, other: Self) {
        for (a, b) in self.0.iter_mut().zip(other.0) {
            *a |= b;
        }
    }

    #[inline]
    pub fn difference_with(&mut self, other: Self) {
        for (a, b) in self.0.iter_mut().zip(other.0) {
            *a &= !b;
        }
    }

    #[inline]
    #[must_use]
    pub fn intersection(self, other: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] & other.0[i]))
    }

    #[inline]
    #[must_use]
    pub fn count_ones(self) -> usize {
        self.0.iter().map(|w| w.count_ones() as usize).sum()
    }

    #[inline]
    #[must_use]
    pub const fn iter_ones(self) -> BitSet256Iter {
        BitSet256Iter {
            words: self.0,
            word_idx: 0,
        }
    }
}

/// Ascending iterator over set bit indices in a [`BitSet256`].
#[derive(Debug, Clone)]
pub struct BitSet256Iter {
    words: [u64; 4],
    word_idx: usize,
}

impl Iterator for BitSet256Iter {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        while self.word_idx < 4 {
            let w = self.words[self.word_idx];
            if w != 0 {
                let tz = w.trailing_zeros() as usize;
                self.words[self.word_idx] = w & (w - 1);
                return Some((self.word_idx << 6) + tz);
            }
            self.word_idx += 1;
        }
        None
    }
}

/// Configuration caps for compressed zero-loss cover search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZeroLossSearchCfg {
    pub work_cap: u64,
    pub max_visits: usize,
}

impl Default for ZeroLossSearchCfg {
    fn default() -> Self {
        Self {
            work_cap: 6_000_000,
            max_visits: DEFAULT_ZERO_LOSS_MAX_VISITS,
        }
    }
}

/// Outcome of compressed zero-loss restricted master search.
#[derive(Debug, Clone, PartialEq)]
pub enum ZeroLossSearchResult {
    /// Master solution aligned 1-to-1 with `narrow_pools` columns.
    Found(Vec<f64>),
    /// Exhaustively proved no feasible cover exists in the full `assign_zero_loss_mip` domain.
    ProvenInfeasible,
    /// Stopped early or domain was strictly narrower than `assign_zero_loss_mip`; fall back safely.
    Inconclusive,
}

struct WorkMeter {
    spent: u64,
    limit: u64,
    pending: u64,
    budget: Budget,
}

impl WorkMeter {
    const fn new(limit: u64, budget: Budget) -> Self {
        Self {
            spent: 0,
            limit,
            pending: 0,
            budget,
        }
    }

    #[inline]
    fn flush(&mut self) {
        if self.pending > 0 {
            crate::work::add(self.pending);
            self.pending = 0;
        }
    }

    #[inline]
    fn exhausted(&self) -> bool {
        self.spent >= self.limit || self.budget.is_stopped()
    }

    #[inline]
    fn charge(&mut self, delta: u64) -> bool {
        if self.spent >= self.limit || (self.pending == 0 && self.budget.is_stopped()) {
            self.flush();
            return false;
        }
        let rem = self.limit - self.spent;
        let take = rem.min(delta);
        self.spent += take;
        self.pending += take;
        if self.pending >= WORK_FLUSH_BATCH || self.spent >= self.limit {
            self.flush();
        }
        rem >= delta
    }
}

impl Drop for WorkMeter {
    fn drop(&mut self) {
        self.flush();
    }
}

struct Pat {
    type_id: usize,
    pool_idx: usize,
    global_col: usize,
    mask: BitSet256,
    disjoint_mask: BitSet256,
    size: usize,
}

enum DfsOutcome {
    Found(Vec<f64>),
    NotFound,
    Inconclusive,
}

enum StepCheck<T> {
    Ok(T),
    Pruned,
    Exhausted,
}

struct SearchState {
    pats: Vec<Pat>,
    type_ranges: Vec<Range<usize>>,
    job_pats: Vec<Vec<usize>>,
    zero_disjoint_pats: Vec<Vec<usize>>,
    active: Vec<bool>,
    type_active_count: Vec<usize>,
    job_active_count: Vec<usize>,
    rem_mult: Vec<usize>,
    chosen: Vec<usize>,
    trail: Vec<usize>,
    cand_buf: Vec<usize>,
    all_jobs_disjoint: bool,
    max_visits: usize,
    visits: usize,
    meter: WorkMeter,
}

impl SearchState {
    fn build(
        model: &AssignmentModel,
        narrow_pools: &[Vec<&PricedPattern>],
        disjoint_mask: BitSet256,
        all_jobs_disjoint: bool,
        max_visits: usize,
        mut meter: WorkMeter,
    ) -> Option<Self> {
        let (n_jobs, n_types) = (model.jobs.len(), model.machine_types.len());
        let total_cols: usize = narrow_pools.iter().map(Vec::len).sum();
        let (mut pats, mut type_ranges) =
            (Vec::with_capacity(total_cols), Vec::with_capacity(n_types));
        let mut global_col = 0usize;

        for (tid, pool) in narrow_pools.iter().enumerate() {
            let start = pats.len();
            for (pool_idx, &pat) in pool.iter().enumerate() {
                if !meter.charge(1) {
                    return None;
                }
                let mut mask = BitSet256::EMPTY;
                for &j in &pat.jobs {
                    if !meter.charge(1) || j >= n_jobs || mask.test(j) {
                        return None;
                    }
                    mask.set(j);
                }
                pats.push(Pat {
                    type_id: tid,
                    pool_idx,
                    global_col,
                    mask,
                    disjoint_mask: mask.intersection(disjoint_mask),
                    size: pat.jobs.len(),
                });
                global_col += 1;
            }
            let end = pats.len();
            if end - start > 1 && !meter.charge((end - start) as u64) {
                return None;
            }
            pats[start..end].sort_unstable_by_key(|p| (p.size, p.pool_idx));
            type_ranges.push(start..end);
        }

        let (mut job_pats, mut zero_disjoint_pats) =
            (vec![Vec::new(); n_jobs], vec![Vec::new(); n_types]);
        let (mut active, mut type_active_count, mut job_active_count) = (
            vec![false; total_cols],
            vec![0usize; n_types],
            vec![0usize; n_jobs],
        );
        let rem_mult: Vec<usize> = model.machine_types.iter().map(|m| m.multiplicity).collect();

        for (p, pat) in pats.iter().enumerate() {
            if !meter.charge(1) {
                return None;
            }
            if pat.disjoint_mask.is_empty() {
                zero_disjoint_pats[pat.type_id].push(p);
            }
            let live = rem_mult[pat.type_id] > 0;
            active[p] = live;
            type_active_count[pat.type_id] += usize::from(live);
            for j in pat.mask.iter_ones() {
                if !meter.charge(1) {
                    return None;
                }
                job_pats[j].push(p);
                job_active_count[j] += usize::from(live);
            }
        }

        Some(Self {
            pats,
            type_ranges,
            job_pats,
            zero_disjoint_pats,
            active,
            type_active_count,
            job_active_count,
            rem_mult,
            chosen: vec![0usize; total_cols],
            trail: Vec::with_capacity(total_cols),
            cand_buf: Vec::with_capacity(total_cols.min(4_096)),
            all_jobs_disjoint,
            max_visits,
            visits: 0,
            meter,
        })
    }

    #[inline]
    fn toggle_active(&mut self, p: usize, activate: bool) -> bool {
        if !self.meter.charge(1) {
            return false;
        }
        self.active[p] = activate;
        let tid = self.pats[p].type_id;
        let step = if activate { 1usize } else { usize::MAX };
        self.type_active_count[tid] = self.type_active_count[tid].wrapping_add(step);
        for j in self.pats[p].mask.iter_ones() {
            self.job_active_count[j] = self.job_active_count[j].wrapping_add(step);
            if !self.meter.charge(1) {
                return false;
            }
        }
        true
    }

    #[inline]
    fn deactivate(&mut self, p: usize) -> bool {
        if !self.active[p] {
            return true;
        }
        let ok = self.toggle_active(p, false);
        self.trail.push(p);
        ok
    }

    #[inline]
    fn undo_to(&mut self, mark: usize) -> bool {
        while self.trail.len() > mark {
            if let Some(p) = self.trail.pop()
                && !self.toggle_active(p, true)
            {
                return false;
            }
        }
        true
    }

    fn try_fill_remaining(&mut self) -> DfsOutcome {
        for tid in 0..self.rem_mult.len() {
            if self.rem_mult[tid] == 0 {
                continue;
            }
            let mut ok = false;
            for k in 0..self.zero_disjoint_pats[tid].len() {
                if !self.meter.charge(1) {
                    return DfsOutcome::Inconclusive;
                }
                if self.active[self.zero_disjoint_pats[tid][k]] {
                    ok = true;
                    break;
                }
            }
            if !ok {
                return DfsOutcome::NotFound;
            }
        }
        let mut sol = vec![0.0; self.pats.len()];
        for (p, &cnt) in self.chosen.iter().enumerate().filter(|&(_, &c)| c > 0) {
            sol[self.pats[p].global_col] += cnt as f64;
        }
        for (tid, &mult) in self.rem_mult.iter().enumerate().filter(|&(_, &m)| m > 0) {
            if let Some(&p) = self.zero_disjoint_pats[tid]
                .iter()
                .find(|&&p| self.active[p])
            {
                sol[self.pats[p].global_col] += mult as f64;
            }
        }
        DfsOutcome::Found(sol)
    }

    fn first_active_size(&mut self, iter: impl Iterator<Item = usize>) -> Option<usize> {
        for p in iter {
            if !self.meter.charge(1) {
                return None;
            }
            if self.active[p] {
                return Some(self.pats[p].size);
            }
        }
        Some(0)
    }

    fn capacity_feasible(&mut self, rem_uncovered: usize) -> StepCheck<()> {
        let (mut max_total, mut min_total) = (0usize, 0usize);
        for tid in 0..self.rem_mult.len() {
            let mult = self.rem_mult[tid];
            if mult == 0 {
                continue;
            }
            if self.type_active_count[tid] == 0 {
                return StepCheck::Pruned;
            }
            let range = self.type_ranges[tid].clone();
            let Some(max_sz) = self.first_active_size(range.clone().rev()) else {
                return StepCheck::Exhausted;
            };
            max_total = max_total.saturating_add(mult.saturating_mul(max_sz));
            if self.all_jobs_disjoint {
                let Some(min_sz) = self.first_active_size(range) else {
                    return StepCheck::Exhausted;
                };
                min_total = min_total.saturating_add(mult.saturating_mul(min_sz));
            }
        }
        if max_total < rem_uncovered || (self.all_jobs_disjoint && min_total > rem_uncovered) {
            StepCheck::Pruned
        } else {
            StepCheck::Ok(())
        }
    }

    fn pick_mrv_job(&mut self, uncovered: BitSet256) -> StepCheck<usize> {
        let (mut best_job, mut best_cnt) = (usize::MAX, usize::MAX);
        for j in uncovered.iter_ones() {
            if !self.meter.charge(1) {
                return StepCheck::Exhausted;
            }
            let cnt = self.job_active_count[j];
            if cnt == 0 {
                return StepCheck::Pruned;
            }
            if cnt < best_cnt {
                best_cnt = cnt;
                best_job = j;
            }
        }
        match best_job {
            usize::MAX => StepCheck::Pruned,
            j => StepCheck::Ok(j),
        }
    }

    fn deactivate_for_pick(&mut self, p: usize) -> bool {
        let (tid, p_disjoint) = (self.pats[p].type_id, self.pats[p].disjoint_mask);
        for j in p_disjoint.iter_ones() {
            for k in 0..self.job_pats[j].len() {
                if !self.meter.charge(1) || !self.deactivate(self.job_pats[j][k]) {
                    return false;
                }
            }
        }
        if self.rem_mult[tid] == 0 {
            for q in self.type_ranges[tid].clone() {
                if !self.meter.charge(1) || !self.deactivate(q) {
                    return false;
                }
            }
        }
        true
    }

    fn collect_candidates(
        &mut self,
        best_job: usize,
        rem_machines: usize,
        rem_uncovered: usize,
    ) -> Option<Range<usize>> {
        let start = self.cand_buf.len();
        for k in 0..self.job_pats[best_job].len() {
            if !self.meter.charge(1) {
                return None;
            }
            let p = self.job_pats[best_job][k];
            if self.active[p] {
                self.cand_buf.push(p);
            }
        }
        let end = self.cand_buf.len();
        if end - start > 1 {
            if !self.meter.charge((end - start) as u64) {
                return None;
            }
            let pats = &self.pats;
            self.cand_buf[start..end].sort_unstable_by_key(|&p| {
                let pat = &pats[p];
                (
                    pat.size
                        .saturating_mul(rem_machines)
                        .abs_diff(rem_uncovered),
                    pat.type_id,
                    pat.pool_idx,
                )
            });
        }
        Some(start..end)
    }

    fn dfs(&mut self, uncovered: BitSet256, rem_machines: usize) -> DfsOutcome {
        if self.visits >= self.max_visits || self.meter.exhausted() || !self.meter.charge(1) {
            return DfsOutcome::Inconclusive;
        }
        self.visits += 1;
        if uncovered.is_empty() {
            return self.try_fill_remaining();
        }
        if rem_machines == 0 {
            return DfsOutcome::NotFound;
        }
        let rem_uncovered = uncovered.count_ones();
        match self.capacity_feasible(rem_uncovered) {
            StepCheck::Ok(()) => {}
            StepCheck::Pruned => return DfsOutcome::NotFound,
            StepCheck::Exhausted => return DfsOutcome::Inconclusive,
        }
        let best_job = match self.pick_mrv_job(uncovered) {
            StepCheck::Ok(j) => j,
            StepCheck::Pruned => return DfsOutcome::NotFound,
            StepCheck::Exhausted => return DfsOutcome::Inconclusive,
        };
        let Some(cand_range) = self.collect_candidates(best_job, rem_machines, rem_uncovered)
        else {
            return DfsOutcome::Inconclusive;
        };

        let branch_mark = self.trail.len();
        for idx in cand_range.clone() {
            let p = self.cand_buf[idx];
            if !self.active[p] {
                continue;
            }
            if self.meter.exhausted() {
                return DfsOutcome::Inconclusive;
            }
            let (step_mark, tid) = (self.trail.len(), self.pats[p].type_id);
            self.chosen[p] += 1;
            self.rem_mult[tid] -= 1;
            let mut next_uncovered = uncovered;
            next_uncovered.difference_with(self.pats[p].mask);
            if !self.deactivate_for_pick(p) {
                return DfsOutcome::Inconclusive;
            }
            let sub = self.dfs(next_uncovered, rem_machines - 1);
            if !matches!(sub, DfsOutcome::NotFound) {
                return sub;
            }
            self.rem_mult[tid] += 1;
            self.chosen[p] -= 1;
            if !self.undo_to(step_mark) || !self.deactivate(p) {
                return DfsOutcome::Inconclusive;
            }
        }
        if !self.undo_to(branch_mark) {
            return DfsOutcome::Inconclusive;
        }
        self.cand_buf.truncate(cand_range.start);
        DfsOutcome::NotFound
    }
}

/// Multiplicity-aware compressed bitset search over exact zero-loss patterns.
///
/// Finds a zero-loss-optimal integer cover (matching `narrow_pools` column order) without
/// expanding identical machines, with strict work-limit accounting and zero overshoot.
#[must_use]
pub fn search_zero_loss_compressed(
    model: &AssignmentModel,
    narrow_pools: &[Vec<&PricedPattern>],
    pi: &[Rat128],
    cfg: ZeroLossSearchCfg,
    budget: Budget,
) -> ZeroLossSearchResult {
    let n_jobs = model.jobs.len();
    if n_jobs > MAX_COMPRESSED_JOBS
        || pi.len() != n_jobs
        || narrow_pools.len() != model.machine_types.len()
        || cfg.work_cap == 0
        || cfg.max_visits == 0
        || budget.is_stopped()
    {
        return ZeroLossSearchResult::Inconclusive;
    }
    let Some(effective_limit) = remaining_work_cap(budget, cfg.work_cap) else {
        return ZeroLossSearchResult::Inconclusive;
    };

    let mut disjoint_mask = BitSet256::EMPTY;
    let mut has_pos_pi_ge = false;
    for (i, job) in model.jobs.iter().enumerate() {
        if job.job_idx != i {
            return ZeroLossSearchResult::Inconclusive;
        }
        match job.sense {
            JobSense::Eq => disjoint_mask.set(i),
            JobSense::Ge if pi[i].is_negative() => return ZeroLossSearchResult::Inconclusive,
            JobSense::Ge if !pi[i].is_zero() => {
                disjoint_mask.set(i);
                has_pos_pi_ge = true;
            }
            JobSense::Ge => {}
        }
    }

    let all_jobs = BitSet256::all_below(n_jobs);
    let meter = WorkMeter::new(effective_limit, budget);
    let Some(mut state) = SearchState::build(
        model,
        narrow_pools,
        disjoint_mask,
        disjoint_mask == all_jobs,
        cfg.max_visits,
        meter,
    ) else {
        return ZeroLossSearchResult::Inconclusive;
    };

    let total_machines: usize = state.rem_mult.iter().sum();
    match state.dfs(all_jobs, total_machines) {
        DfsOutcome::Found(sol) => ZeroLossSearchResult::Found(sol),
        DfsOutcome::Inconclusive => ZeroLossSearchResult::Inconclusive,
        DfsOutcome::NotFound if has_pos_pi_ge => ZeroLossSearchResult::Inconclusive,
        DfsOutcome::NotFound => ZeroLossSearchResult::ProvenInfeasible,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitset256_edge_bits_and_operations() {
        assert!(BitSet256::EMPTY.is_empty() && BitSet256::EMPTY.count_ones() == 0);
        assert_eq!(BitSet256::all_below(0), BitSet256::EMPTY);
        for n in [1, 63, 64, 65, 127, 128, 191, 192, 255, 256] {
            let bs = BitSet256::all_below(n);
            assert_eq!(bs.count_ones(), n);
            assert_eq!(
                bs.iter_ones().collect::<Vec<_>>(),
                (0..n).collect::<Vec<_>>()
            );
        }
        let edge = [0, 63, 64, 127, 128, 191, 192, 255];
        let (mut a, mut b) = (BitSet256::EMPTY, BitSet256::EMPTY);
        for (k, &bit) in edge.iter().enumerate() {
            if k % 2 == 0 {
                a.set(bit);
            } else {
                b.set(bit);
            }
        }
        assert!(!a.intersects(b));
        let mut u = a;
        u.union_with(b);
        assert_eq!(u.iter_ones().collect::<Vec<_>>(), edge);
        assert!(u.intersects(a) && u.intersects(b));
        u.difference_with(a);
        assert_eq!(u, b);
        for &bit in &edge {
            assert_eq!(b.test(bit), !a.test(bit));
        }
    }
}
