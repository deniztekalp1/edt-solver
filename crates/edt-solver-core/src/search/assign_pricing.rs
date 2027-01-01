use crate::budget::Budget;
use crate::index::NodeId;
use crate::problem::MipProblem;
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::reformulate::rational::Rat128;
use crate::search::assign_pricing_detect::{
    AssignmentModel, JobSense, ModelCoverage, detect_assignment_structure, passes_cheap_screen,
};
use crate::search::assign_pricing_dp::{PricedPattern, PricingLimits, enumerate_residual_patterns};
use crate::search::assign_pricing_master::{
    CertifiedSnapshot, CgConfig, MasterBudgetSpec, ZeroLossSelection, build_master_mip_refs,
    make_master_cfg, reconstruct_reduced_solution_refs, remaining_work_until,
    run_column_generation, seed_initial_columns, select_zero_loss_patterns, solve_master_mip,
};
use crate::search::root::{RootEnv, RootIterData, RootState};
use crate::search::types::{
    ObjLattice, SearchOutput, certified_lattice_optimal, round_min_dual_to_lattice,
};
use crate::stats::{HeurCallRecord, HeurOutcome, HeurPhase, LpTelemetry, SolveStatus, TraceEvent};
use crate::toggles::{Component, SolverToggles};
use std::ops::Range;

const WORK_FLUSH_BATCH: u64 = 32;
pub const MAX_COMPRESSED_JOBS: usize = 256;
pub const DEFAULT_ZERO_LOSS_MAX_VISITS: usize = 50_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AssignPricingConfig {
    pub max_cg_iters: usize,
    pub max_pool_cols: usize,
    pub max_residual_patterns: usize,
    pub cg_work_cap: u64,
    pub rmp_work_cap: u64,
    pub residual_work_cap: u64,
    pub pricing_limits: PricingLimits,
}

impl Default for AssignPricingConfig {
    fn default() -> Self {
        Self {
            max_cg_iters: 120,
            max_pool_cols: 4_000,
            max_residual_patterns: 50_000,
            cg_work_cap: 15_000_000,
            rmp_work_cap: 12_000_000,
            residual_work_cap: 30_000_000,
            pricing_limits: PricingLimits::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssignPricingStage {
    ClosedAtStep4,
    ClosedAtStep5,
    ClosedAtStep6 { residual_patterns: usize },
    ResidualIncomplete { residual_patterns: usize },
    HandedOffToSearch,
}

#[derive(Debug, Clone)]
pub struct AssignPricingReport {
    pub detected_coverage: ModelCoverage,
    pub cg_iters: usize,
    pub best_cert_lb_q: Option<Rat128>,
    pub best_cert_min_dual: Option<f64>,
    pub stage: AssignPricingStage,
    pub incumbent_min_obj: Option<f64>,
    pub incumbent_sol: Option<Vec<f64>>,
}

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

#[derive(Debug, Clone, PartialEq)]
pub enum ZeroLossSearchResult {
    Found(Vec<f64>),
    ProvenInfeasible,
    Inconclusive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct BitSet256([u64; 4]);

impl BitSet256 {
    const EMPTY: Self = Self([0; 4]);
    fn all_below(n: usize) -> Self {
        Self(std::array::from_fn(|i| {
            let b = n.saturating_sub(i * 64);
            if b >= 64 { u64::MAX } else { (1u64 << b) - 1 }
        }))
    }
    const fn set(&mut self, i: usize) {
        self.0[i >> 6] |= 1u64 << (i & 63);
    }
    const fn test(self, i: usize) -> bool {
        (self.0[i >> 6] & (1u64 << (i & 63))) != 0
    }
    const fn is_empty(self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3]) == 0
    }
    fn difference_with(&mut self, o: Self) {
        for i in 0..4 {
            self.0[i] &= !o.0[i];
        }
    }
    fn intersection(self, o: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] & o.0[i]))
    }
    fn count_ones(self) -> usize {
        self.0.iter().map(|w| w.count_ones() as usize).sum()
    }
    const fn iter_ones(self) -> BitSet256Iter {
        BitSet256Iter(self.0, 0)
    }
}

struct BitSet256Iter([u64; 4], usize);

impl Iterator for BitSet256Iter {
    type Item = usize;
    fn next(&mut self) -> Option<usize> {
        while self.1 < 4 {
            let w = self.0[self.1];
            if w != 0 {
                self.0[self.1] = w & (w - 1);
                return Some((self.1 << 6) + w.trailing_zeros() as usize);
            }
            self.1 += 1;
        }
        None
    }
}

struct WorkMeter {
    spent: u64,
    limit: u64,
    pending: u64,
    budget: Budget,
}

impl WorkMeter {
    fn flush(&mut self) {
        if self.pending > 0 {
            crate::work::add(self.pending);
            self.pending = 0;
        }
    }
    fn exhausted(&self) -> bool {
        self.spent >= self.limit || self.budget.is_stopped()
    }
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

struct SearchGraph {
    pats: Vec<Pat>,
    type_ranges: Vec<Range<usize>>,
    job_pats: Vec<Vec<usize>>,
    zero_disjoint_pats: Vec<Vec<usize>>,
    all_jobs_disjoint: bool,
    max_visits: usize,
}

struct SearchState {
    graph: SearchGraph,
    active: Vec<bool>,
    type_active_count: Vec<usize>,
    job_active_count: Vec<usize>,
    rem_mult: Vec<usize>,
    chosen: Vec<usize>,
    trail: Vec<usize>,
    cand_buf: Vec<usize>,
    visits: usize,
    meter: WorkMeter,
}

impl SearchState {
    fn toggle_active(&mut self, p: usize, activate: bool) -> bool {
        if !self.meter.charge(1) {
            return false;
        }
        self.active[p] = activate;
        let step = if activate { 1usize } else { usize::MAX };
        let pat = &self.graph.pats[p];
        self.type_active_count[pat.type_id] =
            self.type_active_count[pat.type_id].wrapping_add(step);
        for j in pat.mask.iter_ones() {
            self.job_active_count[j] = self.job_active_count[j].wrapping_add(step);
            if !self.meter.charge(1) {
                return false;
            }
        }
        true
    }
    fn deactivate(&mut self, p: usize) -> bool {
        if !self.active[p] {
            return true;
        }
        let ok = self.toggle_active(p, false);
        self.trail.push(p);
        ok
    }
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
    fn first_active_size(&mut self, iter: impl Iterator<Item = usize>) -> Option<usize> {
        for p in iter {
            self.meter.charge(1).then_some(())?;
            if self.active[p] {
                return Some(self.graph.pats[p].size);
            }
        }
        Some(0)
    }
    fn fill_remaining(&mut self) -> DfsOutcome {
        let mut sol = vec![0.0; self.graph.pats.len()];
        for (tid, &mult) in self.rem_mult.iter().enumerate() {
            if mult == 0 {
                continue;
            }
            let mut picked = None;
            for &p in &self.graph.zero_disjoint_pats[tid] {
                if !self.meter.charge(1) {
                    return DfsOutcome::Inconclusive;
                }
                if self.active[p] {
                    picked = Some(p);
                    break;
                }
            }
            let Some(p) = picked else {
                return DfsOutcome::NotFound;
            };
            sol[self.graph.pats[p].global_col] += mult as f64;
        }
        for (p, &cnt) in self.chosen.iter().enumerate().filter(|&(_, &c)| c > 0) {
            sol[self.graph.pats[p].global_col] += cnt as f64;
        }
        DfsOutcome::Found(sol)
    }
    fn check_bounds_and_pick_job(
        &mut self,
        uncovered: BitSet256,
        rem_uncovered: usize,
    ) -> Result<usize, DfsOutcome> {
        let (mut max_tot, mut min_tot) = (0usize, 0usize);
        for tid in 0..self.rem_mult.len() {
            let mult = self.rem_mult[tid];
            if mult == 0 {
                continue;
            }
            if self.type_active_count[tid] == 0 {
                return Err(DfsOutcome::NotFound);
            }
            let r = self.graph.type_ranges[tid].clone();
            let mx = self
                .first_active_size(r.clone().rev())
                .ok_or(DfsOutcome::Inconclusive)?;
            max_tot = max_tot.saturating_add(mult.saturating_mul(mx));
            if self.graph.all_jobs_disjoint {
                let mn = self.first_active_size(r).ok_or(DfsOutcome::Inconclusive)?;
                min_tot = min_tot.saturating_add(mult.saturating_mul(mn));
            }
        }
        if max_tot < rem_uncovered || (self.graph.all_jobs_disjoint && min_tot > rem_uncovered) {
            return Err(DfsOutcome::NotFound);
        }
        let (mut best_j, mut best_c) = (usize::MAX, usize::MAX);
        for j in uncovered.iter_ones() {
            if !self.meter.charge(1) {
                return Err(DfsOutcome::Inconclusive);
            }
            let c = self.job_active_count[j];
            if c == 0 {
                return Err(DfsOutcome::NotFound);
            }
            if c < best_c {
                (best_c, best_j) = (c, j);
            }
        }
        (best_j != usize::MAX)
            .then_some(best_j)
            .ok_or(DfsOutcome::NotFound)
    }
    fn dfs(&mut self, uncovered: BitSet256, rem_machines: usize) -> DfsOutcome {
        if self.visits >= self.graph.max_visits || self.meter.exhausted() || !self.meter.charge(1) {
            return DfsOutcome::Inconclusive;
        }
        self.visits += 1;
        if uncovered.is_empty() {
            return self.fill_remaining();
        }
        if rem_machines == 0 {
            return DfsOutcome::NotFound;
        }
        let rem_unc = uncovered.count_ones();
        let best_job = match self.check_bounds_and_pick_job(uncovered, rem_unc) {
            Ok(j) => j,
            Err(o) => return o,
        };
        let start = self.cand_buf.len();
        for k in 0..self.graph.job_pats[best_job].len() {
            if !self.meter.charge(1) {
                return DfsOutcome::Inconclusive;
            }
            let p = self.graph.job_pats[best_job][k];
            if self.active[p] {
                self.cand_buf.push(p);
            }
        }
        let end = self.cand_buf.len();
        if end - start > 1 {
            if !self.meter.charge((end - start) as u64) {
                return DfsOutcome::Inconclusive;
            }
            let pats = &self.graph.pats;
            self.cand_buf[start..end].sort_unstable_by_key(|&p| {
                let pat = &pats[p];
                (
                    pat.size.saturating_mul(rem_machines).abs_diff(rem_unc),
                    pat.type_id,
                    pat.pool_idx,
                )
            });
        }
        let branch_mark = self.trail.len();
        for idx in start..end {
            let p = self.cand_buf[idx];
            if self.meter.exhausted() {
                return DfsOutcome::Inconclusive;
            }
            let (step_mark, tid) = (self.trail.len(), self.graph.pats[p].type_id);
            self.chosen[p] += 1;
            self.rem_mult[tid] -= 1;
            let mut next_unc = uncovered;
            next_unc.difference_with(self.graph.pats[p].mask);
            for j in self.graph.pats[p].disjoint_mask.iter_ones() {
                for k in 0..self.graph.job_pats[j].len() {
                    if !self.meter.charge(1) || !self.deactivate(self.graph.job_pats[j][k]) {
                        return DfsOutcome::Inconclusive;
                    }
                }
            }
            if self.rem_mult[tid] == 0 {
                for q in self.graph.type_ranges[tid].clone() {
                    if !self.meter.charge(1) || !self.deactivate(q) {
                        return DfsOutcome::Inconclusive;
                    }
                }
            }
            let sub = self.dfs(next_unc, rem_machines - 1);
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
        self.cand_buf.truncate(start);
        DfsOutcome::NotFound
    }
}

fn build_zero_loss_state(
    model: &AssignmentModel,
    narrow_pools: &[Vec<&PricedPattern>],
    disjoint_mask: BitSet256,
    all_jobs: BitSet256,
    max_visits: usize,
    mut meter: WorkMeter,
) -> Option<SearchState> {
    let (n_jobs, n_types) = (model.jobs.len(), model.machine_types.len());
    let total_cols: usize = narrow_pools.iter().map(Vec::len).sum();
    let (mut pats, mut type_ranges, mut gcol) = (
        Vec::with_capacity(total_cols),
        Vec::with_capacity(n_types),
        0,
    );
    for (tid, pool) in narrow_pools.iter().enumerate() {
        let start = pats.len();
        for (pool_idx, &pat) in pool.iter().enumerate() {
            meter.charge(1).then_some(())?;
            let mut mask = BitSet256::EMPTY;
            for &j in &pat.jobs {
                (meter.charge(1) && j < n_jobs && !mask.test(j)).then_some(())?;
                mask.set(j);
            }
            pats.push(Pat {
                type_id: tid,
                pool_idx,
                global_col: gcol,
                mask,
                disjoint_mask: mask.intersection(disjoint_mask),
                size: pat.jobs.len(),
            });
            gcol += 1;
        }
        let end = pats.len();
        if end - start > 1 {
            meter.charge((end - start) as u64).then_some(())?;
        }
        pats[start..end].sort_unstable_by_key(|p| (p.size, p.pool_idx));
        type_ranges.push(start..end);
    }
    let (mut job_pats, mut zero_disj) = (vec![Vec::new(); n_jobs], vec![Vec::new(); n_types]);
    let (mut active, mut type_cnt, mut job_cnt) =
        (vec![false; total_cols], vec![0; n_types], vec![0; n_jobs]);
    let rem_mult: Vec<usize> = model.machine_types.iter().map(|m| m.multiplicity).collect();
    for (p, pat) in pats.iter().enumerate() {
        meter.charge(1).then_some(())?;
        if pat.disjoint_mask.is_empty() {
            zero_disj[pat.type_id].push(p);
        }
        let live = rem_mult[pat.type_id] > 0;
        active[p] = live;
        type_cnt[pat.type_id] += usize::from(live);
        for j in pat.mask.iter_ones() {
            meter.charge(1).then_some(())?;
            job_pats[j].push(p);
            job_cnt[j] += usize::from(live);
        }
    }
    Some(SearchState {
        graph: SearchGraph {
            pats,
            type_ranges,
            job_pats,
            zero_disjoint_pats: zero_disj,
            all_jobs_disjoint: disjoint_mask == all_jobs,
            max_visits,
        },
        active,
        type_active_count: type_cnt,
        job_active_count: job_cnt,
        rem_mult,
        chosen: vec![0; total_cols],
        trail: Vec::with_capacity(total_cols),
        cand_buf: Vec::with_capacity(total_cols.min(4_096)),
        visits: 0,
        meter,
    })
}

#[must_use]
pub fn search_zero_loss_compressed(
    model: &AssignmentModel,
    narrow_pools: &[Vec<&PricedPattern>],
    pi: &[Rat128],
    cfg: ZeroLossSearchCfg,
    budget: Budget,
) -> ZeroLossSearchResult {
    let n_jobs = model.jobs.len();
    let Some(limit) = (n_jobs <= MAX_COMPRESSED_JOBS
        && pi.len() == n_jobs
        && narrow_pools.len() == model.machine_types.len()
        && cfg.work_cap > 0
        && cfg.max_visits > 0)
        .then(|| remaining_work_until(budget, cfg.work_cap, None))
        .flatten()
    else {
        return ZeroLossSearchResult::Inconclusive;
    };
    let (mut disjoint_mask, mut has_pos_pi_ge) = (BitSet256::EMPTY, false);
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
    let meter = WorkMeter {
        spent: 0,
        limit,
        pending: 0,
        budget,
    };
    let Some(mut state) = build_zero_loss_state(
        model,
        narrow_pools,
        disjoint_mask,
        all_jobs,
        cfg.max_visits,
        meter,
    ) else {
        return ZeroLossSearchResult::Inconclusive;
    };
    let total_machines = state.rem_mult.iter().sum();
    match state.dfs(all_jobs, total_machines) {
        DfsOutcome::Found(sol) => ZeroLossSearchResult::Found(sol),
        DfsOutcome::Inconclusive => ZeroLossSearchResult::Inconclusive,
        DfsOutcome::NotFound if has_pos_pi_ge => ZeroLossSearchResult::Inconclusive,
        DfsOutcome::NotFound => ZeroLossSearchResult::ProvenInfeasible,
    }
}

fn lb_q_to_cert_min(lb_q: Rat128, lattice: Option<ObjLattice>) -> f64 {
    let raw_down = lb_q.to_f64_down();
    let Some(lat) = lattice else {
        return raw_down;
    };
    if let (Some(step), Some(off)) = (
        Rat128::from_f64_exact(lat.step),
        Rat128::from_f64_exact(lat.offset),
    ) && let Some(c) = lb_q.ceil_to_lattice(step, off)
    {
        return c.to_f64_down().max(raw_down);
    }
    round_min_dual_to_lattice(raw_down, Some(lat))
}

fn rat_upper_for_incumbent(inc_min: f64) -> Option<Rat128> {
    let den = 1_000_000i128;
    let scaled = (inc_min + 1e-6 * (1.0 + inc_min.abs())) * (den as f64);
    (inc_min.is_finite() && scaled.is_finite() && scaled.abs() <= (i128::MAX as f64) * 0.25)
        .then(|| Rat128::new(scaled.ceil() as i128, den))
        .flatten()
        .filter(|r| r.to_f64_down() >= inc_min)
}

enum Host<'a, 'b, 'c> {
    Root {
        env: &'a RootEnv<'a>,
        st: &'a mut RootState<'b, 'c>,
    },
    Standalone {
        prob: &'a MipProblem,
        lattice: Option<ObjLattice>,
        toggles: SolverToggles,
        lp_iters: u64,
        inc: Option<(f64, Vec<f64>)>,
        best_cert_min: f64,
    },
}

impl Host<'_, '_, '_> {
    fn meta(&self) -> (bool, &SolverToggles, Option<ObjLattice>, u64) {
        match self {
            Self::Root { env, st } => (
                true,
                &env.config.toggles,
                st.reduced_obj_lattice,
                st.metrics.lp_iters,
            ),
            Self::Standalone {
                toggles,
                lattice,
                lp_iters,
                ..
            } => (false, toggles, *lattice, *lp_iters),
        }
    }
    fn inc_min(&self, verified_only: bool) -> Option<f64> {
        match self {
            Self::Root { st, .. } if verified_only => st.inc.verified_min_obj(),
            Self::Root { st, .. } => st.inc.min_obj(),
            Self::Standalone { inc, .. } => inc.as_ref().map(|(v, _)| *v),
        }
    }
    fn is_closed(&self) -> bool {
        match self {
            Self::Root { st, .. } => st.is_certified_root_optimal(),
            Self::Standalone {
                inc,
                best_cert_min,
                lattice,
                ..
            } => {
                best_cert_min.is_finite()
                    && inc.as_ref().is_some_and(|(a, _)| {
                        certified_lattice_optimal(*a, *best_cert_min, *lattice)
                    })
            }
        }
    }
    fn add_lp(&mut self, iters: u64, tel: &LpTelemetry) {
        match self {
            Self::Root { st, .. } => {
                st.metrics.lp_iters += iters;
                st.metrics.telemetry.lp.merge(tel);
            }
            Self::Standalone { lp_iters, .. } => *lp_iters += iters,
        }
    }
    fn record_cert(&mut self, cert_min: f64, ctx: &str) {
        if !cert_min.is_finite() {
            return;
        }
        match self {
            Self::Root { env, st } => {
                st.root_min_dual = st.root_min_dual.max(cert_min);
                st.certified_root_min_dual = Some(
                    st.certified_root_min_dual
                        .map_or(cert_min, |p| p.max(cert_min)),
                );
                if let Some(dbg) = st.debug_sol.as_ref()
                    && st
                        .inc
                        .debug_sol_is_strictly_better(dbg.min_obj(env.orig_problem))
                {
                    dbg.check_min_dual(env.orig_problem, cert_min, ctx);
                }
            }
            Self::Standalone { best_cert_min, .. } => *best_cert_min = best_cert_min.max(cert_min),
        }
    }
    fn accept_sol(
        &mut self,
        model: &AssignmentModel,
        pools: &[Vec<&PricedPattern>],
        sol: &[f64],
        source: &str,
    ) -> bool {
        let Some(red) = reconstruct_reduced_solution_refs(model, pools, sol) else {
            return false;
        };
        match self {
            Self::Root { env, st } => st
                .map
                .try_unmap_solution(&red)
                .ok()
                .and_then(|o| {
                    st.inc.try_accept_obj(
                        env.orig_problem,
                        o,
                        NodeId(0),
                        source,
                        env.budget,
                        st.trace,
                    )
                })
                .is_some(),
            Self::Standalone { prob, inc, .. } => {
                let Some(obj) = crate::search::heuristics::verify_original_solution(prob, &red)
                else {
                    return false;
                };
                let cand = crate::reformulate::lattice::to_min_val(prob.obj_sense, obj);
                inc.as_ref()
                    .is_none_or(|(p, _)| cand < *p - 1e-9)
                    .then(|| {
                        *inc = Some((cand, red));
                    })
                    .is_some()
            }
        }
    }
    fn solve_master_child(
        &mut self,
        ctx: StepCtx<'_>,
        pools: &[Vec<&PricedPattern>],
        dl: Option<u64>,
        spec: MasterBudgetSpec,
        names: (&str, &str),
    ) -> Option<(crate::solve::SolveOutput, bool)> {
        let (_, toggles, _, lp) = self.meta();
        make_master_cfg(ctx.budget, lp, toggles, spec, dl)?;
        let mip = build_master_mip_refs(ctx.model, pools, names.0);
        let (_, toggles, _, lp) = self.meta();
        let cfg = make_master_cfg(ctx.budget, lp, toggles, spec, dl)?;
        let out = solve_master_mip(&mip, &cfg);
        self.add_lp(out.stats.lp_iters, &out.stats.telemetry.lp);
        let imp = out
            .solution
            .as_ref()
            .is_some_and(|s| self.accept_sol(ctx.model, pools, &s.values, names.1));
        Some((out, imp))
    }
}

#[derive(Clone, Copy)]
struct StepCtx<'a> {
    model: &'a AssignmentModel,
    cfg: &'a AssignPricingConfig,
    budget: Budget,
    seed: u64,
}

fn run_step5(
    host: &mut Host<'_, '_, '_>,
    ctx: StepCtx<'_>,
    pools: &[Vec<PricedPattern>],
    cert_snap: Option<CertifiedSnapshot<'_>>,
) -> bool {
    let Some(cap) = remaining_work_until(ctx.budget, ctx.cfg.rmp_work_cap, None) else {
        return false;
    };
    let dl = crate::work::current().saturating_add(cap);
    let (is_root, mut improved) = (host.meta().0, false);
    if ctx.model.coverage == ModelCoverage::Complete
        && let Some(snap) = cert_snap
        && let ZeroLossSelection::Ready { pools: narrow, .. } =
            select_zero_loss_patterns(ctx.model, pools, snap)
        && let Some(n_rem) = remaining_work_until(ctx.budget, cap, Some(dl))
    {
        let nw = n_rem.min((ctx.cfg.rmp_work_cap / 2).max(1));
        let ndl = crate::work::current().saturating_add(nw);
        let zcfg = ZeroLossSearchCfg {
            work_cap: nw,
            max_visits: DEFAULT_ZERO_LOSS_MAX_VISITS,
        };
        match search_zero_loss_compressed(ctx.model, &narrow, snap.pi, zcfg, ctx.budget) {
            ZeroLossSearchResult::Found(sol) => {
                improved |= host.accept_sol(
                    ctx.model,
                    &narrow,
                    &sol,
                    "root:assignment_pricing_zero_loss_search",
                );
            }
            ZeroLossSearchResult::ProvenInfeasible => {}
            ZeroLossSearchResult::Inconclusive => {
                let nm = if is_root {
                    "assign_zero_loss_mip"
                } else {
                    "standalone_zero_loss"
                };
                let spec = MasterBudgetSpec {
                    desired_work: nw,
                    time_frac: 0.15,
                    max_time_s: 2.5,
                    node_limit: Some(1_000),
                    cutoff: host.inc_min(false),
                    seed: ctx.seed.wrapping_add(0xA553),
                };
                improved |= host
                    .solve_master_child(
                        ctx,
                        &narrow,
                        Some(ndl),
                        spec,
                        (nm, "root:assignment_pricing_zero_loss"),
                    )
                    .is_some_and(|(_, i)| i);
            }
        }
    }
    if !host.is_closed() {
        let refs: Vec<Vec<&PricedPattern>> = pools.iter().map(|p| p.iter().collect()).collect();
        let (nm, off, tf) = if is_root {
            ("assign_rmp_mip", 0xA551, 0.25)
        } else {
            ("standalone_rmp", 1, 0.3)
        };
        let spec = MasterBudgetSpec {
            desired_work: cap,
            time_frac: tf,
            max_time_s: 5.0,
            node_limit: Some(2_000),
            cutoff: host.inc_min(false),
            seed: ctx.seed.wrapping_add(off),
        };
        improved |= host
            .solve_master_child(
                ctx,
                &refs,
                Some(dl),
                spec,
                (nm, "root:assignment_pricing_rmp"),
            )
            .is_some_and(|(_, i)| i);
    }
    improved
}

fn enumerate_residual_pools(
    ctx: StepCtx<'_>,
    cert: CertifiedSnapshot<'_>,
    gap: Rat128,
) -> (bool, Vec<Vec<PricedPattern>>, usize) {
    let (mut complete, mut pools, mut cnt) =
        (true, Vec::with_capacity(ctx.model.machine_types.len()), 0);
    for (tid, mt) in ctx.model.machine_types.iter().enumerate() {
        let rem = ctx.cfg.max_residual_patterns.saturating_sub(cnt);
        if let Some(wc) = (rem > 0)
            .then(|| remaining_work_until(ctx.budget, ctx.cfg.pricing_limits.work_cap, None))
            .flatten()
        {
            let lim = PricingLimits {
                work_cap: wc,
                ..ctx.cfg.pricing_limits
            };
            let res = enumerate_residual_patterns(mt, cert.pi, cert.rc_stars[tid], gap, rem, lim);
            complete &= res.is_complete();
            let pats = res.into_patterns();
            cnt += pats.len();
            pools.push(pats);
        } else {
            complete = false;
            pools.push(Vec::new());
        }
    }
    (complete, pools, cnt)
}

fn run_step6(
    host: &mut Host<'_, '_, '_>,
    ctx: StepCtx<'_>,
    cert: CertifiedSnapshot<'_>,
) -> (AssignPricingStage, bool, bool) {
    let Some(inc_min) = (!ctx.budget.is_stopped())
        .then(|| host.inc_min(true))
        .flatten()
    else {
        return (AssignPricingStage::HandedOffToSearch, false, false);
    };
    let Some(raw_gap) = rat_upper_for_incumbent(inc_min).and_then(|ub| ub.checked_sub(cert.lb_q))
    else {
        return (AssignPricingStage::HandedOffToSearch, false, false);
    };
    let gap = if raw_gap.is_negative() {
        Rat128::ZERO
    } else {
        raw_gap
    };
    let (complete, res_pools, cnt) = enumerate_residual_pools(ctx, cert, gap);
    if !complete || cnt > ctx.cfg.max_residual_patterns {
        return (
            AssignPricingStage::ResidualIncomplete {
                residual_patterns: cnt,
            },
            false,
            false,
        );
    }
    let (is_root, _, lattice, _) = host.meta();
    let (res_name, off) = if is_root {
        ("assign_residual_mip", 0xA552)
    } else {
        ("standalone_res", 2)
    };
    let spec = MasterBudgetSpec {
        desired_work: ctx.cfg.residual_work_cap,
        time_frac: 0.45,
        max_time_s: 15.0,
        node_limit: Some(10_000),
        cutoff: None,
        seed: ctx.seed.wrapping_add(off),
    };
    let refs: Vec<Vec<&PricedPattern>> = res_pools.iter().map(|p| p.iter().collect()).collect();
    let Some((out, improved)) = host.solve_master_child(
        ctx,
        &refs,
        None,
        spec,
        (res_name, "root:assignment_pricing_residual"),
    ) else {
        return (AssignPricingStage::HandedOffToSearch, false, false);
    };
    if out.stats.status == SolveStatus::Optimal
        && let (Some(v_inc), Some(res_dual)) = (host.inc_min(true), out.stats.dual_bound)
    {
        let rounded =
            round_min_dual_to_lattice(res_dual.min(inc_min).min(v_inc), lattice).min(v_inc);
        host.record_cert(rounded, "assignment_pricing_residual_opt");
        if host.is_closed() {
            return (
                AssignPricingStage::ClosedAtStep6 {
                    residual_patterns: cnt,
                },
                improved,
                true,
            );
        }
        if matches!(host, Host::Root { st, .. } if st.root_bound_fathoms()) {
            return (AssignPricingStage::HandedOffToSearch, improved, true);
        }
    }
    (AssignPricingStage::HandedOffToSearch, improved, false)
}

type PipeResult = (usize, Option<Rat128>, AssignPricingStage, bool, bool);

fn run_pipeline(
    host: &mut Host<'_, '_, '_>,
    ctx: StepCtx<'_>,
    inc_reduced: Option<&[f64]>,
) -> Option<PipeResult> {
    let cg_work = remaining_work_until(ctx.budget, ctx.cfg.cg_work_cap, None)?;
    let (is_root, _, lattice, lp0) = host.meta();
    let (mut cg_lp, mut cg_tel) = (lp0, LpTelemetry::default());
    let cg = run_column_generation(
        ctx.model,
        seed_initial_columns(ctx.model, inc_reduced),
        CgConfig {
            max_iters: ctx.cfg.max_cg_iters,
            max_pool_cols: ctx.cfg.max_pool_cols,
            top_k_per_type: 3,
            work_cap: cg_work,
            seed: ctx.seed.wrapping_add(if is_root { 0xA550 } else { 0 }),
            pricing_limits: ctx.cfg.pricing_limits,
        },
        ctx.budget,
        &mut cg_lp,
        &mut cg_tel,
        |lb_q| {
            host.record_cert(lb_q_to_cert_min(lb_q, lattice), "assignment_pricing_cg_lb");
            host.is_closed()
        },
    );
    host.add_lp(cg_lp.saturating_sub(host.meta().3), &cg_tel);
    if host.is_closed() {
        return Some((
            cg.iters,
            cg.best_lb_q,
            AssignPricingStage::ClosedAtStep4,
            false,
            false,
        ));
    }
    let cert_snap = if let (Some(lb_q), Some(pi), Some(rc_stars)) = (
        cg.best_lb_q,
        cg.best_pi.as_deref(),
        cg.best_rc_stars.as_deref(),
    ) && ctx.model.coverage == ModelCoverage::Complete
    {
        Some(CertifiedSnapshot { lb_q, pi, rc_stars })
    } else {
        None
    };
    let mut improved = run_step5(host, ctx, cg.pool.patterns_by_type(), cert_snap);
    if host.is_closed() {
        return Some((
            cg.iters,
            cg.best_lb_q,
            AssignPricingStage::ClosedAtStep5,
            improved,
            false,
        ));
    }
    let (stage, imp6, fathomed) = cert_snap
        .map_or((AssignPricingStage::HandedOffToSearch, false, false), |c| {
            run_step6(host, ctx, c)
        });
    improved |= imp6;
    Some((cg.iters, cg.best_lb_q, stage, improved, fathomed))
}

#[must_use]
pub fn run_assignment_pricing_standalone(
    prob: &MipProblem,
    initial_incumbent: Option<(f64, Vec<f64>)>,
    cfg: &AssignPricingConfig,
    budget: Budget,
    seed: u64,
) -> Option<AssignPricingReport> {
    let model = detect_assignment_structure(prob)?;
    let init_sol = initial_incumbent.as_ref().map(|(_, s)| s.clone());
    let mut host = Host::Standalone {
        prob,
        lattice: crate::reformulate::detect_exact_obj_lattice(prob),
        toggles: SolverToggles::default(),
        lp_iters: 0,
        inc: initial_incumbent,
        best_cert_min: f64::NEG_INFINITY,
    };
    let ctx = StepCtx {
        model: &model,
        cfg,
        budget,
        seed,
    };
    let res = run_pipeline(&mut host, ctx, init_sol.as_deref());
    let Host::Standalone {
        inc, best_cert_min, ..
    } = host
    else {
        return None;
    };
    let (incumbent_min_obj, incumbent_sol) = inc.map_or((None, None), |(v, s)| (Some(v), Some(s)));
    Some(AssignPricingReport {
        detected_coverage: model.coverage,
        cg_iters: res.map_or(0, |r| r.0),
        best_cert_lb_q: res.and_then(|r| r.1),
        best_cert_min_dual: best_cert_min.is_finite().then_some(best_cert_min),
        stage: res.map_or(AssignPricingStage::HandedOffToSearch, |r| r.2),
        incumbent_min_obj,
        incumbent_sol,
    })
}

fn finish_root_telemetry(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &RootIterData,
    snap: &(ProfileMark, u64, u64, Option<f64>),
    improved: bool,
    outcome: HeurOutcome,
    close_exact: Option<bool>,
) -> Option<Box<SearchOutput>> {
    let dual_bound = st
        .root_min_dual
        .is_finite()
        .then(|| iter.lp.to_orig_obj(st.root_min_dual));
    if close_exact.is_some()
        && let Some(d) = dual_bound
    {
        st.trace.push(TraceEvent::RootBound {
            dual_bound: d,
            elapsed_s: env.budget.elapsed_secs(),
            work_units: crate::work::current(),
        });
        st.trace.seed_dual_bound(st.root_min_dual);
    }
    let (dt, work_used) = snap.0.elapsed();
    st.metrics.heuristics_s += dt;
    st.metrics
        .profiler
        .record_raw(ProfileComponent::Heuristics, 1, dt, work_used);
    st.metrics.telemetry.record_heur_call(
        HeurCallRecord {
            phase: HeurPhase::RootPreCut,
            component: Component::AssignmentPricing.as_str().to_string(),
            work_before: snap.1,
            work_used,
            lp_iters_used: st.metrics.lp_iters.saturating_sub(snap.2),
            fixing_rate_pct: None,
            compact_vars: 0,
            compact_nnz: 0,
            termination: None,
            outcome: if improved {
                HeurOutcome::Improved
            } else {
                outcome
            },
            primal_before: snap.3,
            primal_after: st.inc.orig_obj(),
            dual_bound,
            pruned_tree_weight: 0.0,
        },
        improved,
        dt,
    );
    close_exact.map(|exact| st.finish_root_bound_closed(&iter.lp, env.budget, exact))
}

pub(super) fn run_root_assignment_pricing(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &RootIterData,
) -> Option<Box<SearchOutput>> {
    if !passes_cheap_screen(&st.reduced)
        || env.budget.is_stopped()
        || (!env.budget.is_deterministic() && env.budget.remaining_secs() <= 0.1)
    {
        return None;
    }
    let snap = (
        ProfileMark::start(),
        crate::work::current(),
        st.metrics.lp_iters,
        st.inc.orig_obj(),
    );
    let model = detect_assignment_structure(&st.reduced)?;
    if st.is_certified_root_optimal() {
        return finish_root_telemetry(
            env,
            st,
            iter,
            &snap,
            false,
            HeurOutcome::SubMipOptimalNoImprove,
            Some(true),
        );
    }
    let inc_reduced: Option<Vec<f64>> = st.inc.orig_sol().map(|orig| {
        st.map
            .reduced_to_orig
            .iter()
            .map(|&j| orig.get(j).copied().unwrap_or(0.0))
            .collect()
    });
    let cfg = AssignPricingConfig::default();
    let mut host = Host::Root { env, st };
    let ctx = StepCtx {
        model: &model,
        cfg: &cfg,
        budget: env.budget,
        seed: env.config.seed,
    };
    let (_, best_lb_q, _, improved, fathomed) =
        run_pipeline(&mut host, ctx, inc_reduced.as_deref())?;
    let (closed, outcome) = if st.is_certified_root_optimal() || fathomed {
        (
            Some(st.is_certified_root_optimal()),
            HeurOutcome::SubMipOptimalNoImprove,
        )
    } else if best_lb_q.is_some() {
        (None, HeurOutcome::FeasibleNoImprove)
    } else {
        (None, HeurOutcome::NoSolution)
    };
    finish_root_telemetry(env, st, iter, &snap, improved, outcome, closed)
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
        let (mut a, mut b, mut all) = (BitSet256::EMPTY, BitSet256::EMPTY, BitSet256::EMPTY);
        for (k, &bit) in edge.iter().enumerate() {
            all.set(bit);
            if k % 2 == 0 {
                a.set(bit);
            } else {
                b.set(bit);
            }
        }
        assert!(a.intersection(b).is_empty());
        assert_eq!(all.intersection(a), a);
        assert_eq!(all.iter_ones().collect::<Vec<_>>(), edge);
        let mut diff = all;
        diff.difference_with(a);
        assert_eq!(diff, b);
        for &bit in &edge {
            assert_eq!(b.test(bit), !a.test(bit));
        }
    }
}
