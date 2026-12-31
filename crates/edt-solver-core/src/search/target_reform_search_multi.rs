//! General multi-orbit exact projected feasibility search (helper submodule of `target_reform_search`).

use crate::budget::Budget;
use crate::search::target_reform_search::{
    BitSet, ProjectedMaster, ProjectedSearchResult, SearchStep,
};

struct MultiSearchCtx<'a> {
    master: &'a ProjectedMaster,
    rem: Vec<usize>,
    cov: Vec<i64>,
    chosen: Vec<Vec<usize>>,
    visits: usize,
    work_acc: u64,
    max_visits: usize,
    budget: Budget,
}

struct BoundsSummary {
    min_oc: Vec<Vec<i64>>,
    max_oc: Vec<Vec<i64>>,
    min_rem: Vec<i64>,
    max_rem: Vec<i64>,
}

impl MultiSearchCtx<'_> {
    fn propagate_bounds(&self, elig: &mut [BitSet]) -> Option<BoundsSummary> {
        let num_o = self.master.orbits.len();
        let num_c = self.master.cross_bounds.len();
        let mut min_oc = vec![vec![0_i64; num_c]; num_o];
        let mut max_oc = vec![vec![0_i64; num_c]; num_o];
        let mut min_rem = vec![0_i64; num_c];
        let mut max_rem = vec![0_i64; num_c];

        for _pass in 0..2 {
            let mut changed = false;
            for o in 0..num_o {
                if self.rem[o] == 0 {
                    continue;
                }
                if elig[o].is_empty() {
                    return None;
                }
                min_oc[o].fill(i64::MAX);
                max_oc[o].fill(i64::MIN);
                elig[o].for_each_one(|p| {
                    let sig = &self.master.contrib[o][p];
                    for c in 0..num_c {
                        min_oc[o][c] = min_oc[o][c].min(sig[c]);
                        max_oc[o][c] = max_oc[o][c].max(sig[c]);
                    }
                });
            }

            for c in 0..num_c {
                let (mut mn, mut mx) = (0_i64, 0_i64);
                for o in 0..num_o {
                    if self.rem[o] > 0 {
                        let r_i = i64::try_from(self.rem[o]).unwrap_or(i64::MAX);
                        mn = mn.saturating_add(r_i.saturating_mul(min_oc[o][c]));
                        mx = mx.saturating_add(r_i.saturating_mul(max_oc[o][c]));
                    }
                }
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

            for o in 0..num_o {
                if self.rem[o] == 0 {
                    continue;
                }
                for c in 0..num_c {
                    let ub_lim = self.master.cross_bounds[c].rhs.map(|ub| {
                        ub.saturating_sub(self.cov[c])
                            .saturating_sub(min_rem[c].saturating_sub(min_oc[o][c]))
                    });
                    let lb_lim = self.master.cross_bounds[c].lhs.map(|lb| {
                        lb.saturating_sub(self.cov[c])
                            .saturating_sub(max_rem[c].saturating_sub(max_oc[o][c]))
                    });
                    let need_ub = ub_lim.is_some_and(|lim| max_oc[o][c] > lim);
                    let need_lb = lb_lim.is_some_and(|lim| min_oc[o][c] < lim);
                    if !need_ub && !need_lb {
                        continue;
                    }
                    for p in elig[o].collect_ones() {
                        let v = self.master.contrib[o][p][c];
                        if ub_lim.is_some_and(|lim| v > lim) || lb_lim.is_some_and(|lim| v < lim) {
                            elig[o].clear(p);
                            changed = true;
                        }
                    }
                    if elig[o].is_empty() {
                        return None;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        Some(BoundsSummary {
            min_oc,
            max_oc,
            min_rem,
            max_rem,
        })
    }

    fn check_nonneg_lb_capacity(&self) -> bool {
        if self.master.nonneg_lb_rows.is_empty() {
            return true;
        }
        let mut need_sum = 0_i64;
        for &c in &self.master.nonneg_lb_rows {
            if let Some(lb) = self.master.cross_bounds[c].lhs
                && self.cov[c] < lb
            {
                need_sum = need_sum.saturating_add(lb - self.cov[c]);
            }
        }
        let mut cap_sum = 0_i64;
        for (o, &r) in self.rem.iter().enumerate() {
            if r > 0 {
                let r_i = i64::try_from(r).unwrap_or(i64::MAX);
                cap_sum =
                    cap_sum.saturating_add(r_i.saturating_mul(self.master.max_nonneg_lb_sum[o]));
            }
        }
        need_sum <= cap_sum
    }

    fn pick_branch_cands(
        &self,
        elig: &[BitSet],
        summary: &BoundsSummary,
    ) -> Option<Vec<(usize, usize)>> {
        let num_o = self.master.orbits.len();
        let num_c = self.master.cross_bounds.len();
        let mut best_cands: Option<Vec<(usize, usize)>> = None;

        for c in 0..num_c {
            if let Some(lb) = self.master.cross_bounds[c].lhs
                && self.cov[c].saturating_add(summary.min_rem[c]) < lb
            {
                let mut cands = Vec::new();
                for o in 0..num_o {
                    if self.rem[o] == 0 {
                        continue;
                    }
                    let floor_v = summary.min_oc[o][c];
                    elig[o].for_each_one(|p| {
                        if self.master.contrib[o][p][c] > floor_v {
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
            if let Some(ub) = self.master.cross_bounds[c].rhs
                && self.cov[c].saturating_add(summary.max_rem[c]) > ub
            {
                let mut cands = Vec::new();
                for o in 0..num_o {
                    if self.rem[o] == 0 {
                        continue;
                    }
                    let ceil_v = summary.max_oc[o][c];
                    elig[o].for_each_one(|p| {
                        if self.master.contrib[o][p][c] < ceil_v {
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

        if let Some(c) = best_cands {
            return Some(c);
        }
        let mut best_o = 0usize;
        let mut best_cnt = usize::MAX;
        for o in 0..num_o {
            if self.rem[o] > 0 {
                let cnt = elig[o].count_ones();
                if cnt < best_cnt {
                    best_cnt = cnt;
                    best_o = o;
                }
            }
        }
        Some(
            elig[best_o]
                .collect_ones()
                .into_iter()
                .map(|p| (best_o, p))
                .collect(),
        )
    }

    fn filter_next_elig(&self, cur_elig: &[BitSet], o: usize, p: usize) -> Option<Vec<BitSet>> {
        let mut next_elig = cur_elig.to_vec();
        if self.rem[o] > 0
            && let Some(ic) = &self.master.intra_compat[o]
        {
            next_elig[o].and_assign(&ic[p]);
            if next_elig[o].is_empty() {
                return None;
            }
        }
        for (o2, next_set) in next_elig.iter_mut().enumerate() {
            if o2 == o || self.rem[o2] == 0 {
                continue;
            }
            if let Some(mat) = &self.master.inter_compat[o][o2] {
                next_set.and_assign(&mat[p]);
                if next_set.is_empty() {
                    return None;
                }
            }
        }
        Some(next_elig)
    }

    fn dfs(&mut self, total_rem: usize, mut elig: Vec<BitSet>) -> SearchStep {
        self.visits += 1;
        self.work_acc += 1;
        if self.visits.is_multiple_of(64) {
            crate::work::add(self.work_acc);
            self.work_acc = 0;
            if self.budget.is_stopped() {
                return SearchStep::LimitReached;
            }
        }
        if self.visits > self.max_visits {
            return SearchStep::LimitReached;
        }

        if total_rem == 0 {
            let ok = self.master.cross_bounds.iter().enumerate().all(|(c, cb)| {
                cb.lhs.is_none_or(|lb| self.cov[c] >= lb)
                    && cb.rhs.is_none_or(|ub| self.cov[c] <= ub)
            });
            return if ok {
                SearchStep::Feasible
            } else {
                SearchStep::Infeasible
            };
        }

        let Some(summary) = self.propagate_bounds(&mut elig) else {
            return SearchStep::Infeasible;
        };
        if !self.check_nonneg_lb_capacity() {
            return SearchStep::Infeasible;
        }
        let Some(branch_cands) = self.pick_branch_cands(&elig, &summary) else {
            return SearchStep::Infeasible;
        };

        let mut cur_elig = elig;
        for (o, p) in branch_cands {
            if !cur_elig[o].test(p) {
                continue;
            }
            let p_sig = &self.master.contrib[o][p];
            for (c, &delta) in p_sig.iter().enumerate() {
                self.cov[c] += delta;
            }
            self.rem[o] -= 1;

            let step = if let Some(next_elig) = self.filter_next_elig(&cur_elig, o, p) {
                self.chosen[o].push(p);
                let s = self.dfs(total_rem - 1, next_elig);
                if matches!(s, SearchStep::Infeasible) {
                    self.chosen[o].pop();
                }
                s
            } else {
                SearchStep::Infeasible
            };
            if matches!(step, SearchStep::Feasible | SearchStep::LimitReached) {
                return step;
            }
            self.rem[o] += 1;
            for (c, &delta) in p_sig.iter().enumerate() {
                self.cov[c] -= delta;
            }
            cur_elig[o].clear(p);
            if cur_elig[o].is_empty() {
                break;
            }
        }
        SearchStep::Infeasible
    }
}

pub(super) fn solve_single_orbit_unit(
    master: &ProjectedMaster,
    max_visits: usize,
    budget: Budget,
) -> ProjectedSearchResult {
    let mult = master.orbits[0].multiplicity;
    let np = master.orbits[0].num_patterns;
    let mut ctx = UnitSearchCtx {
        master,
        cov: vec![0_i64; master.cross_bounds.len()],
        chosen: Vec::with_capacity(mult),
        visits: 0,
        work_acc: 0,
        max_visits,
        budget,
    };
    let res = ctx.dfs(mult, BitSet::new_all(np));
    if ctx.work_acc > 0 {
        crate::work::add(ctx.work_acc);
    }
    match res {
        SearchStep::Feasible => {
            ProjectedSearchResult::Feasible(master.reconstruct_assignment(&[ctx.chosen]))
        }
        SearchStep::Infeasible => ProjectedSearchResult::Infeasible { visits: ctx.visits },
        SearchStep::LimitReached => ProjectedSearchResult::LimitReached { visits: ctx.visits },
    }
}

struct UnitSearchCtx<'a> {
    master: &'a ProjectedMaster,
    cov: Vec<i64>,
    chosen: Vec<usize>,
    visits: usize,
    work_acc: u64,
    max_visits: usize,
    budget: Budget,
}

impl UnitSearchCtx<'_> {
    fn dfs(&mut self, rem: usize, mut elig: BitSet) -> SearchStep {
        self.visits += 1;
        self.work_acc += 1;
        if self.visits.is_multiple_of(64) {
            crate::work::add(self.work_acc);
            self.work_acc = 0;
            if self.budget.is_stopped() {
                return SearchStep::LimitReached;
            }
        }
        if self.visits > self.max_visits {
            return SearchStep::LimitReached;
        }

        if rem == 0 {
            let ok = self.master.cross_bounds.iter().enumerate().all(|(c, cb)| {
                cb.lhs.is_none_or(|lb| self.cov[c] >= lb)
                    && cb.rhs.is_none_or(|ub| self.cov[c] <= ub)
            });
            return if ok {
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
                    elig.and_not_assign(&self.master.pos_mask[0][c]);
                }
            }
        }
        if elig.is_empty() {
            return SearchStep::Infeasible;
        }

        let rem_i64 = i64::try_from(rem).unwrap_or(i64::MAX);
        let mut best_c = None;
        let mut best_cnt = usize::MAX;
        let mut need_sum = 0_i64;
        for (c, cb) in self.master.cross_bounds.iter().enumerate() {
            if let Some(lb) = cb.lhs
                && self.cov[c] < lb
            {
                let need = lb - self.cov[c];
                if need > rem_i64 {
                    return SearchStep::Infeasible;
                }
                need_sum = need_sum.saturating_add(need);
                let cnt = elig.and_count(&self.master.pos_mask[0][c]);
                if cnt == 0 {
                    return SearchStep::Infeasible;
                }
                if cnt < best_cnt {
                    best_cnt = cnt;
                    best_c = Some(c);
                }
            }
        }
        if need_sum > rem_i64.saturating_mul(self.master.max_nonneg_lb_sum[0]) {
            return SearchStep::Infeasible;
        }

        let cands = if let Some(c) = best_c {
            elig.and_clone(&self.master.pos_mask[0][c]).collect_ones()
        } else {
            elig.collect_ones()
        };

        let mut cur_elig = elig;
        for p in cands {
            let p_sig = &self.master.contrib[0][p];
            for (c, &delta) in p_sig.iter().enumerate() {
                self.cov[c] += delta;
            }
            let next_elig = match &self.master.intra_compat[0] {
                Some(ic) => cur_elig.and_clone(&ic[p]),
                None => cur_elig.clone(),
            };
            self.chosen.push(p);
            let step = self.dfs(rem - 1, next_elig);
            if matches!(step, SearchStep::Feasible | SearchStep::LimitReached) {
                return step;
            }
            self.chosen.pop();
            for (c, &delta) in p_sig.iter().enumerate() {
                self.cov[c] -= delta;
            }
            cur_elig.clear(p);
            if cur_elig.is_empty() {
                break;
            }
        }
        SearchStep::Infeasible
    }
}

pub(super) fn solve_multi_orbit_general(
    master: &ProjectedMaster,
    max_visits: usize,
    budget: Budget,
) -> ProjectedSearchResult {
    let rem: Vec<usize> = master.orbits.iter().map(|o| o.multiplicity).collect();
    let total_rem: usize = rem.iter().sum();
    let elig: Vec<BitSet> = master
        .orbits
        .iter()
        .map(|o| BitSet::new_all(o.num_patterns))
        .collect();
    let chosen: Vec<Vec<usize>> = master
        .orbits
        .iter()
        .map(|o| Vec::with_capacity(o.multiplicity))
        .collect();
    let mut ctx = MultiSearchCtx {
        master,
        rem,
        cov: vec![0_i64; master.cross_bounds.len()],
        chosen,
        visits: 0,
        work_acc: 0,
        max_visits,
        budget,
    };
    let res = ctx.dfs(total_rem, elig);
    if ctx.work_acc > 0 {
        crate::work::add(ctx.work_acc);
    }
    match res {
        SearchStep::Feasible => {
            ProjectedSearchResult::Feasible(master.reconstruct_assignment(&ctx.chosen))
        }
        SearchStep::Infeasible => ProjectedSearchResult::Infeasible { visits: ctx.visits },
        SearchStep::LimitReached => ProjectedSearchResult::LimitReached { visits: ctx.visits },
    }
}
