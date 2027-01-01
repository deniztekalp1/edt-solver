use crate::budget::Budget;
use crate::index::ColIdx;
use crate::lp::{LpConfig, LpProblem, LpStatus, solve_lp};
use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use crate::reformulate::rational::{Rat128, gcd_u128, lcm_u128};
use crate::search::assign_pricing_detect::{
    AssignmentJob, AssignmentModel, JobSense, ModelCoverage, ResourceKind,
};
use crate::search::assign_pricing_dp::{
    PricedPattern, PricingLimits, enumerate_residual_patterns, eval_pattern_exact,
    price_machine_type,
};
use crate::search::types::{ObjLattice, round_min_dual_to_lattice};
use crate::solve::{SolveConfig, SolveOutput, solve_mip};
use crate::stats::LpTelemetry;
use crate::toggles::{Component, SolverToggles};
use std::collections::BTreeSet;

const DUAL_CF_MAX_DEN: i128 = 10_000;
const DUAL_LCM_CAP: u128 = 1_000_000_000;
const DUAL_FIXED_DEN: i128 = 1_000_000;
const CG_NEG_RC_TOL: f64 = 1e-7;

#[derive(Debug, Clone)]
pub struct ColumnPool {
    by_type: Vec<Vec<PricedPattern>>,
    seen: Vec<BTreeSet<Vec<usize>>>,
    total_cols: usize,
}

impl ColumnPool {
    #[must_use]
    pub fn new(num_types: usize) -> Self {
        Self {
            by_type: vec![Vec::new(); num_types],
            seen: vec![BTreeSet::new(); num_types],
            total_cols: 0,
        }
    }

    pub fn insert(&mut self, type_id: usize, pat: PricedPattern) -> bool {
        if self.seen[type_id].insert(pat.jobs.clone()) {
            self.by_type[type_id].push(pat);
            self.total_cols += 1;
            true
        } else {
            false
        }
    }

    #[must_use]
    pub const fn total_cols(&self) -> usize {
        self.total_cols
    }

    #[must_use]
    pub fn patterns_by_type(&self) -> &[Vec<PricedPattern>] {
        &self.by_type
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CountCap {
    #[default]
    Unbounded,
    Max(u64),
}

impl CountCap {
    #[inline]
    #[must_use]
    pub const fn from_option(v: Option<u64>) -> Self {
        match v {
            Some(n) => Self::Max(n),
            None => Self::Unbounded,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_option(self) -> Option<u64> {
        match self {
            Self::Unbounded => None,
            Self::Max(n) => Some(n),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MasterLimits {
    pub time_limit_s: f64,
    pub work: CountCap,
    pub nodes: CountCap,
    pub lp_iters: CountCap,
}

#[derive(Debug, Clone)]
pub struct MasterSolveCfg {
    pub limits: MasterLimits,
    pub deterministic: bool,
    pub seed: u64,
    pub toggles: SolverToggles,
    pub initial_primal_cutoff: Option<f64>,
}

#[derive(Debug, Clone, Copy)]
pub struct CgConfig {
    pub max_iters: usize,
    pub max_pool_cols: usize,
    pub top_k_per_type: usize,
    pub work_cap: u64,
    pub seed: u64,
    pub pricing_limits: PricingLimits,
}

#[derive(Debug, Clone)]
pub struct CertifiedDualBound {
    pub lb_q: Rat128,
    pub pi: Vec<Rat128>,
    pub rc_stars: Vec<Rat128>,
}

impl CertifiedDualBound {
    #[must_use]
    pub fn as_snapshot(&self) -> CertifiedSnapshot<'_> {
        CertifiedSnapshot {
            lb_q: self.lb_q,
            pi: &self.pi,
            rc_stars: &self.rc_stars,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CgResult {
    pub pool: ColumnPool,
    pub iters: usize,
    pub best_cert: Option<CertifiedDualBound>,
    pub lp_optimal: bool,
    pub used_fast_path_calls: usize,
    pub used_general_path_calls: usize,
}

pub(crate) fn lb_q_to_cert_min(lb_q: Rat128, lattice: Option<ObjLattice>) -> f64 {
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

pub(crate) fn rat_upper_for_incumbent(inc_min: f64) -> Option<Rat128> {
    let den = 1_000_000i128;
    let scaled = (inc_min + 1e-6 * (1.0 + inc_min.abs())) * (den as f64);
    (inc_min.is_finite() && scaled.is_finite() && scaled.abs() <= (i128::MAX as f64) * 0.25)
        .then(|| Rat128::new(scaled.ceil() as i128, den))
        .flatten()
        .filter(|r| r.to_f64_down() >= inc_min)
}

pub(crate) fn enumerate_residual_pools(
    model: &AssignmentModel,
    cert: CertifiedSnapshot<'_>,
    gap: Rat128,
    max_patterns: usize,
    pricing_limits: PricingLimits,
    budget: Budget,
) -> (bool, Vec<Vec<PricedPattern>>, usize) {
    let (mut complete, mut pools, mut cnt) =
        (true, Vec::with_capacity(model.machine_types.len()), 0);
    for (tid, mt) in model.machine_types.iter().enumerate() {
        let rem = max_patterns.saturating_sub(cnt);
        let Some(wc) = (rem > 0)
            .then(|| remaining_work_until(budget, pricing_limits.work_cap, None))
            .flatten()
        else {
            complete = false;
            pools.push(Vec::new());
            continue;
        };
        let lim = PricingLimits {
            work_cap: wc,
            ..pricing_limits
        };
        let res = enumerate_residual_patterns(mt, cert.pi, cert.rc_stars[tid], gap, rem, lim);
        complete &= res.is_complete();
        let pats = res.into_patterns();
        cnt += pats.len();
        pools.push(pats);
    }
    (complete, pools, cnt)
}

pub(crate) fn disable_reformulation_components(toggles: &mut SolverToggles) {
    for c in [
        Component::AssignmentPricing,
        Component::BlockProjection,
        Component::SeparatorDecomp,
        Component::TargetReform,
    ] {
        toggles.disable(c);
    }
}

pub(crate) fn pool_refs(pools: &[Vec<PricedPattern>]) -> Vec<Vec<&PricedPattern>> {
    pools.iter().map(|p| p.iter().collect()).collect()
}

#[derive(Clone, Copy)]
pub(crate) struct MasterBudgetSpec {
    pub(crate) desired_work: u64,
    pub(crate) time_frac: f64,
    pub(crate) max_time_s: f64,
    pub(crate) node_limit: Option<u64>,
    pub(crate) cutoff: Option<f64>,
    pub(crate) seed: u64,
}

#[inline]
#[must_use]
pub fn rat_to_f64_approx(r: Rat128) -> f64 {
    (r.num() as f64) / (r.den() as f64)
}

#[inline]
#[must_use]
pub fn rat_to_f64_up(r: Rat128) -> f64 {
    if r.is_zero() {
        0.0
    } else {
        r.checked_neg()
            .map_or_else(|| rat_to_f64_approx(r).next_up(), |nr| -nr.to_f64_down())
    }
}

#[inline]
fn remaining_work_cap(budget: Budget, desired: u64) -> Option<u64> {
    let stop = crate::work::stop_at();
    let lim = match (budget.work_limit(), (stop < u64::MAX).then_some(stop)) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    lim.map_or(Some(desired), |c| {
        let rem = c.saturating_sub(crate::work::current());
        (rem > 0).then_some(desired.min(rem))
    })
}

pub(crate) fn remaining_work_until(
    budget: Budget,
    desired: u64,
    deadline: Option<u64>,
) -> Option<u64> {
    if budget.is_stopped() {
        return None;
    }
    let cap = match deadline {
        Some(dl) => desired.min(dl.saturating_sub(crate::work::current())),
        None => desired,
    };
    (cap > 0).then(|| remaining_work_cap(budget, cap)).flatten()
}

pub(crate) fn make_master_cfg(
    budget: Budget,
    lp_iters: u64,
    toggles: &SolverToggles,
    spec: MasterBudgetSpec,
    deadline: Option<u64>,
) -> Option<MasterSolveCfg> {
    let rem_s = budget.remaining_secs();
    let lp_iter_limit = budget
        .lp_iter_limit()
        .map(|lim| lim.saturating_sub(lp_iters));
    if budget.is_stopped()
        || budget.lp_iters_exceeded(lp_iters)
        || (!budget.is_deterministic() && rem_s <= 0.05)
        || lp_iter_limit == Some(0)
    {
        return None;
    }
    Some(MasterSolveCfg {
        limits: MasterLimits {
            time_limit_s: if budget.is_deterministic() {
                60.0
            } else {
                (rem_s * spec.time_frac).clamp(0.05, spec.max_time_s)
            },
            work: CountCap::Max(remaining_work_until(budget, spec.desired_work, deadline)?),
            nodes: CountCap::from_option(spec.node_limit),
            lp_iters: CountCap::from_option(lp_iter_limit),
        },
        deterministic: budget.is_deterministic(),
        seed: spec.seed,
        toggles: toggles.clone(),
        initial_primal_cutoff: spec.cutoff,
    })
}

#[must_use]
pub fn seed_initial_columns(model: &AssignmentModel, inc_reduced: Option<&[f64]>) -> ColumnPool {
    let zero_pi = vec![Rat128::ZERO; model.jobs.len()];
    let mut pool = ColumnPool::new(model.machine_types.len());
    let mut try_add = |tid: usize, local: &[usize]| {
        if let Some(pat) = eval_pattern_exact(&model.machine_types[tid], &zero_pi, local) {
            pool.insert(tid, pat);
        }
    };
    if let Some(red) = inc_reduced {
        for mt in &model.machine_types {
            for pm in &mt.physical_machines {
                let local: Vec<usize> = mt
                    .allowed_jobs
                    .iter()
                    .enumerate()
                    .filter(|(_, aj)| {
                        pm.job_cols[aj.job_idx]
                            .is_some_and(|c| red.get(c).is_some_and(|&v| v > 0.5))
                    })
                    .map(|(pos, _)| pos)
                    .collect();
                try_add(mt.type_id, &local);
            }
        }
    }
    for mt in &model.machine_types {
        if mt.min_card == 0 {
            try_add(mt.type_id, &[]);
        }
        if mt.min_card <= 1 && mt.max_card >= 1 {
            for pos in 0..mt.allowed_jobs.len().min(64) {
                try_add(mt.type_id, &[pos]);
            }
        }
    }
    let mut machine_jobs: Vec<(usize, Vec<usize>)> = model
        .machine_types
        .iter()
        .flat_map(|mt| (0..mt.multiplicity).map(move |_| (mt.type_id, Vec::new())))
        .collect();
    let mut job_assigned = vec![false; model.jobs.len()];
    for (tid, local) in &mut machine_jobs {
        let mt = &model.machine_types[*tid];
        for (pos, aj) in mt.allowed_jobs.iter().enumerate() {
            if local.len() >= mt.min_card {
                break;
            }
            if !job_assigned[aj.job_idx] {
                local.push(pos);
                job_assigned[aj.job_idx] = true;
            }
        }
    }
    let mut rr = 0usize;
    for job in model.jobs.iter().filter(|j| !job_assigned[j.job_idx]) {
        for step in 0..machine_jobs.len() {
            let idx = (rr + step) % machine_jobs.len();
            let (tid, ref mut local) = machine_jobs[idx];
            let mt = &model.machine_types[tid];
            if local.len() < mt.max_card
                && let Ok(pos) = mt
                    .allowed_jobs
                    .binary_search_by_key(&job.job_idx, |a| a.job_idx)
            {
                local.push(pos);
                rr = (idx + 1) % machine_jobs.len();
                break;
            }
        }
    }
    for (tid, mut local) in machine_jobs {
        local.sort_unstable();
        try_add(tid, &local);
    }
    pool
}

fn append_rmp_artificials(
    model: &AssignmentModel,
    big_m: f64,
    vars: &mut Vec<Variable>,
    rows: &mut [ConstraintRow],
) {
    let n_jobs = model.jobs.len();
    let mut push_art = |aname: String, r: usize, coeff: f64| {
        let col = ColIdx(vars.len() as u32);
        vars.push(Variable {
            name: aname,
            var_type: VarType::Continuous,
            lb: 0.0,
            ub: f64::INFINITY,
            obj: big_m,
        });
        rows[r].cols.push(col);
        rows[r].vals.push(coeff);
    };
    for job in &model.jobs {
        push_art(format!("aj_p_{}", job.job_idx), job.job_idx, 1.0);
        if job.sense == JobSense::Eq {
            push_art(format!("aj_n_{}", job.job_idx), job.job_idx, -1.0);
        }
    }
    for tid in 0..model.machine_types.len() {
        push_art(format!("at_p_{tid}"), n_jobs + tid, 1.0);
        push_art(format!("at_n_{tid}"), n_jobs + tid, -1.0);
    }
}

fn build_master_core(
    model: &AssignmentModel,
    pools: &[Vec<&PricedPattern>],
    name: &str,
    lp_big_m: Option<f64>,
) -> (MipProblem, usize) {
    let (n_jobs, n_types) = (model.jobs.len(), model.machine_types.len());
    let mut rows: Vec<ConstraintRow> = model
        .jobs
        .iter()
        .enumerate()
        .map(|(j, job)| ConstraintRow {
            name: format!("j_{j}"),
            sense: match job.sense {
                JobSense::Eq => RowSense::Eq,
                JobSense::Ge => RowSense::Ge,
            },
            lhs: 1.0,
            rhs: if job.sense == JobSense::Eq {
                1.0
            } else {
                f64::INFINITY
            },
            cols: Vec::new(),
            vals: Vec::new(),
        })
        .chain(
            model
                .machine_types
                .iter()
                .enumerate()
                .map(|(tid, mt)| ConstraintRow {
                    name: format!("t_{tid}"),
                    sense: RowSense::Eq,
                    lhs: mt.multiplicity as f64,
                    rhs: mt.multiplicity as f64,
                    cols: Vec::new(),
                    vals: Vec::new(),
                }),
        )
        .collect();
    let (mut vars, mut work) = (Vec::new(), (n_jobs + n_types) as u64);
    for (tid, mt) in model.machine_types.iter().enumerate() {
        let vt = if lp_big_m.is_some() {
            VarType::Continuous
        } else if mt.multiplicity == 1 {
            VarType::Binary
        } else {
            VarType::Integer
        };
        for &p in &pools[tid] {
            work += 1 + p.jobs.len() as u64;
            let col = ColIdx(vars.len() as u32);
            vars.push(Variable {
                name: format!("y_{tid}_{}", vars.len()),
                var_type: vt,
                lb: 0.0,
                ub: mt.multiplicity as f64,
                obj: if lp_big_m.is_some() {
                    rat_to_f64_approx(p.exact_cost)
                } else {
                    p.exact_cost.to_f64_down()
                },
            });
            for &j in &p.jobs {
                rows[j].cols.push(col);
                rows[j].vals.push(1.0);
            }
            rows[n_jobs + tid].cols.push(col);
            rows[n_jobs + tid].vals.push(1.0);
        }
    }
    if lp_big_m.is_none() {
        crate::work::add(work.max(1));
    }
    let art_start = vars.len();
    if let Some(big_m) = lp_big_m {
        append_rmp_artificials(model, big_m, &mut vars, &mut rows);
    }
    let offset = if lp_big_m.is_some() {
        rat_to_f64_approx(model.base_min_offset)
    } else {
        model.base_min_offset.to_f64_down()
    };
    (
        MipProblem::new(
            name.to_string(),
            "obj".into(),
            ObjSense::Minimize,
            offset,
            vars,
            rows,
        ),
        art_start,
    )
}

#[must_use]
pub fn build_master_mip_refs(
    model: &AssignmentModel,
    pools: &[Vec<&PricedPattern>],
    name: &str,
) -> MipProblem {
    build_master_core(model, pools, name, None).0
}

#[must_use]
pub fn build_master_mip(
    model: &AssignmentModel,
    pools: &[Vec<PricedPattern>],
    name: &str,
) -> MipProblem {
    build_master_core(model, &pool_refs(pools), name, None).0
}

#[must_use]
pub fn solve_master_mip(mip: &MipProblem, cfg: &MasterSolveCfg) -> SolveOutput {
    let mut toggles = cfg.toggles.clone();
    disable_reformulation_components(&mut toggles);
    let out = solve_mip(
        mip,
        &SolveConfig {
            time_limit_s: cfg.limits.time_limit_s,
            threads: 1,
            seed: cfg.seed,
            deterministic: cfg.deterministic,
            node_limit: cfg.limits.nodes.as_option(),
            lp_iter_limit: cfg.limits.lp_iters.as_option(),
            work_limit: cfg.limits.work.as_option(),
            toggles,
            initial_primal_cutoff: cfg.initial_primal_cutoff,
            ..SolveConfig::default()
        },
    );
    crate::work::add(out.stats.work_units);
    out
}

#[must_use]
pub fn reconstruct_reduced_solution_refs(
    model: &AssignmentModel,
    pools: &[Vec<&PricedPattern>],
    master_sol: &[f64],
) -> Option<Vec<f64>> {
    let mut work = 0u64;
    let res = (|| {
        let mut red = vec![0.0_f64; model.num_vars];
        for &(col, fv) in &model.fixed_vars {
            work += 1;
            red[col] = rat_to_f64_approx(fv);
        }
        let mut col_cursor = 0usize;
        for (tid, mt) in model.machine_types.iter().enumerate() {
            let mut chosen = Vec::with_capacity(mt.multiplicity);
            for &pat in &pools[tid] {
                work += 1;
                let v = *master_sol.get(col_cursor)?;
                col_cursor += 1;
                let cnt_f = v.round();
                ((v - cnt_f).abs() <= 1e-4 && cnt_f >= -0.5).then_some(())?;
                chosen.extend(std::iter::repeat_n(pat, cnt_f as usize));
            }
            (chosen.len() == mt.multiplicity).then_some(())?;
            for (pm, pat) in mt.physical_machines.iter().zip(chosen) {
                let local_positions: Vec<usize> = pat
                    .jobs
                    .iter()
                    .map(|&j| {
                        work += 1;
                        red[pm.job_cols[j]?] = 1.0;
                        mt.allowed_jobs.binary_search_by_key(&j, |a| a.job_idx).ok()
                    })
                    .collect::<Option<_>>()?;
                for pres in &pm.resources {
                    work += 1;
                    if pres.kind != ResourceKind::Overflow {
                        continue;
                    }
                    work += local_positions.len() as u64;
                    let load = local_positions.iter().try_fold(Rat128::ZERO, |acc, &pos| {
                        acc.checked_add(pres.orig_weights[pos])
                    })?;
                    red[pres.slack_col?] = if load > pres.orig_cap {
                        rat_to_f64_up(load.checked_sub(pres.orig_cap)?.checked_div(pres.alpha)?)
                            .max(0.0)
                    } else {
                        0.0
                    };
                }
            }
        }
        Some(red)
    })();
    crate::work::add(work.max(1));
    res
}

#[must_use]
pub fn reconstruct_reduced_solution(
    model: &AssignmentModel,
    pools: &[Vec<PricedPattern>],
    master_sol: &[f64],
) -> Option<Vec<f64>> {
    reconstruct_reduced_solution_refs(model, &pool_refs(pools), master_sol)
}

#[must_use]
pub fn rationalize_job_duals(jobs: &[AssignmentJob], raw_duals: &[f64]) -> Option<Vec<Rat128>> {
    (raw_duals.len() >= jobs.len()).then_some(())?;
    let clamped: Vec<f64> = jobs
        .iter()
        .map(|job| {
            let raw = raw_duals[job.job_idx];
            raw.is_finite().then_some(if job.sense == JobSense::Ge {
                raw.max(0.0)
            } else {
                raw
            })
        })
        .collect::<Option<_>>()?;
    let mut lcm_den = 1u128;
    let cf_out: Option<Vec<Rat128>> = clamped
        .iter()
        .map(|&v| {
            let r = Rat128::rationalize_f64(v, DUAL_CF_MAX_DEN)?;
            let next = lcm_u128(lcm_den, u128::try_from(r.den()).ok()?)?;
            (next <= DUAL_LCM_CAP).then(|| {
                lcm_den = next;
                r
            })
        })
        .collect();
    if let Some(out) = cf_out {
        return Some(out);
    }
    jobs.iter()
        .zip(clamped)
        .map(|(job, v)| {
            let scaled = v * (DUAL_FIXED_DEN as f64);
            (scaled.is_finite() && scaled.abs() <= (i128::MAX as f64) * 0.25).then_some(())?;
            let r = Rat128::new(scaled.round() as i128, DUAL_FIXED_DEN)?;
            Some(if job.sense == JobSense::Ge && r.is_negative() {
                Rat128::ZERO
            } else {
                r
            })
        })
        .collect()
}

#[must_use]
pub fn compute_certified_lb(
    model: &AssignmentModel,
    pi: &[Rat128],
    rc_stars: &[Rat128],
) -> Option<Rat128> {
    (model.coverage == ModelCoverage::Complete
        && pi.len() == model.jobs.len()
        && rc_stars.len() == model.machine_types.len())
    .then_some(())?;
    let lb = model
        .jobs
        .iter()
        .try_fold(model.base_min_offset, |acc, job| {
            let p = pi[job.job_idx];
            (job.sense != JobSense::Ge || !p.is_negative())
                .then(|| acc.checked_add(p))
                .flatten()
        })?;
    model
        .machine_types
        .iter()
        .zip(rc_stars)
        .try_fold(lb, |acc, (mt, &rc)| {
            acc.checked_add(rc.checked_mul_i64(i64::try_from(mt.multiplicity).ok()?)?)
        })
}

struct BestDual {
    cert: CertifiedDualBound,
    center: Vec<f64>,
}

struct CgAcc {
    pool: ColumnPool,
    best: Option<BestDual>,
    path_counts: (usize, usize),
    budget: Budget,
    work_deadline: u64,
}

impl CgAcc {
    fn eval_duals(
        &mut self,
        model: &AssignmentModel,
        duals: &[f64],
        sigmas: &[f64],
        cfg: &CgConfig,
        on_certified_lb: &mut impl FnMut(Rat128) -> bool,
    ) -> Option<(usize, bool)> {
        (!self.budget.is_stopped() && crate::work::current() < self.work_deadline).then_some(())?;
        let pi_q = rationalize_job_duals(&model.jobs, duals)?;
        let (mut rc_stars, mut added) = (Vec::with_capacity(model.machine_types.len()), 0usize);
        for (tid, mt) in model.machine_types.iter().enumerate() {
            let rem_deadline = self.work_deadline.saturating_sub(crate::work::current());
            (!self.budget.is_stopped() && rem_deadline > 0).then_some(())?;
            let work_cap =
                remaining_work_cap(self.budget, cfg.pricing_limits.work_cap)?.min(rem_deadline);
            let out = price_machine_type(
                mt,
                &pi_q,
                cfg.top_k_per_type,
                PricingLimits {
                    work_cap,
                    ..cfg.pricing_limits
                },
            )?;
            if out.used_fast_path {
                self.path_counts.0 += 1;
            } else {
                self.path_counts.1 += 1;
            }
            rc_stars.push(out.best_reduced_cost);
            for pat in out.patterns {
                if self.pool.total_cols() >= cfg.max_pool_cols {
                    break;
                }
                if rat_to_f64_approx(pat.reduced_cost) - sigmas[tid] < -CG_NEG_RC_TOL
                    && self.pool.insert(tid, pat)
                {
                    added += 1;
                }
            }
        }
        let mut stop_now = false;
        if let Some(lb_q) = compute_certified_lb(model, &pi_q, &rc_stars)
            && self.best.as_ref().is_none_or(|prev| lb_q > prev.cert.lb_q)
        {
            self.best = Some(BestDual {
                cert: CertifiedDualBound {
                    lb_q,
                    pi: pi_q,
                    rc_stars,
                },
                center: duals.to_vec(),
            });
            stop_now = on_certified_lb(lb_q);
        }
        Some((added, stop_now))
    }
}

fn solve_rmp_iter(
    model: &AssignmentModel,
    pool: &ColumnPool,
    budget: Budget,
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
    seed: u64,
) -> Option<(bool, Vec<f64>)> {
    let max_pat_cost = pool
        .patterns_by_type()
        .iter()
        .flat_map(|p| p.iter())
        .fold(100.0_f64, |m, p| {
            m.max(rat_to_f64_approx(p.exact_cost).abs())
        });
    let refs = pool_refs(pool.patterns_by_type());
    let (mip, art_start) = build_master_core(
        model,
        &refs,
        "assign_rmp_lp",
        Some((max_pat_cost * 1_000.0).clamp(1e5, 1e9)),
    );
    let sol = solve_lp(
        &LpProblem::from_mip(&mip, None, None),
        &LpConfig {
            max_iters: budget.remaining_lp_iters(*lp_iters, 5_000) as u64,
            time_limit_s: budget.lp_time_limit_s(1.0),
            seed,
            safe_dual_mode: crate::lp::SafeDualPolicy::Skip,
            ..LpConfig::default()
        },
    );
    *lp_iters += sol.iters;
    lp_tel.merge(&sol.telemetry);
    (sol.status == LpStatus::Optimal
        && sol.row_duals.len() >= model.jobs.len() + model.machine_types.len())
    .then(|| {
        let art_active = sol.primal[art_start..].iter().any(|&v| v > 1e-6);
        (art_active, sol.row_duals)
    })
}

pub fn run_column_generation<F: FnMut(Rat128) -> bool>(
    model: &AssignmentModel,
    pool: ColumnPool,
    cfg: CgConfig,
    budget: Budget,
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
    mut on_certified_lb: F,
) -> CgResult {
    let (n_jobs, n_types) = (model.jobs.len(), model.machine_types.len());
    let work_deadline = crate::work::current().saturating_add(cfg.work_cap);
    let mut acc = CgAcc {
        pool,
        best: None,
        path_counts: (0, 0),
        budget,
        work_deadline,
    };
    let (mut smooth_alpha, mut lp_optimal, mut iters) = (0.5_f64, false, 0usize);

    for cg_iter in 0..cfg.max_iters {
        if budget.is_stopped()
            || budget.lp_iters_exceeded(*lp_iters)
            || crate::work::current() >= work_deadline
            || acc.pool.total_cols() >= cfg.max_pool_cols
        {
            break;
        }
        iters = cg_iter + 1;
        let Some((art_active, row_duals)) = solve_rmp_iter(
            model,
            &acc.pool,
            budget,
            lp_iters,
            lp_tel,
            cfg.seed.wrapping_add(cg_iter as u64),
        ) else {
            break;
        };
        let (raw_pi, raw_sigma) = (&row_duals[..n_jobs], &row_duals[n_jobs..n_jobs + n_types]);
        let used_smooth = acc.best.is_some() && smooth_alpha > 0.05;
        let eval_raw = if used_smooth && let Some(best) = &acc.best {
            best.center
                .iter()
                .zip(raw_pi)
                .map(|(&ci, &ri)| smooth_alpha * ci + (1.0 - smooth_alpha) * ri)
                .collect()
        } else {
            raw_pi.to_vec()
        };
        let Some((mut added, mut stop_now)) =
            acc.eval_duals(model, &eval_raw, raw_sigma, &cfg, &mut on_certified_lb)
        else {
            break;
        };
        if !stop_now && added == 0 && used_smooth {
            smooth_alpha = 0.0;
            let Some((raw_added, stop2)) =
                acc.eval_duals(model, raw_pi, raw_sigma, &cfg, &mut on_certified_lb)
            else {
                break;
            };
            added = raw_added;
            stop_now = stop2;
        }
        if stop_now {
            break;
        }
        if added == 0 {
            lp_optimal = !art_active;
            break;
        }
    }

    CgResult {
        pool: acc.pool,
        iters,
        best_cert: acc.best.map(|b| b.cert),
        lp_optimal,
        used_fast_path_calls: acc.path_counts.0,
        used_general_path_calls: acc.path_counts.1,
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CertifiedSnapshot<'a> {
    pub lb_q: Rat128,
    pub pi: &'a [Rat128],
    pub rc_stars: &'a [Rat128],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZeroLossSkipReason {
    IncompleteCoverage,
    DimensionMismatch,
    InvalidDualSign,
    SnapshotInconsistent,
    ArithmeticFailure,
    NegativeLoss,
    EmptyMachineType,
    UncoveredJob,
    NoShrinkage,
    InfeasibleCostLattice,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ZeroLossSelection<'a> {
    Ready {
        pools: Vec<Vec<&'a PricedPattern>>,
        retained: usize,
        total: usize,
    },
    Skipped(ZeroLossSkipReason),
}

fn check_cost_lattice_infeasible(
    model: &AssignmentModel,
    narrow: &[Vec<&PricedPattern>],
    target_var: Rat128,
) -> Option<bool> {
    let (mut offset, mut common_den, mut diffs) = (Rat128::ZERO, 1u128, Vec::new());
    for (mt, pats) in model.machine_types.iter().zip(narrow) {
        let c0 = pats.first()?.exact_cost;
        offset = offset.checked_add(c0.checked_mul_i64(i64::try_from(mt.multiplicity).ok()?)?)?;
        for pat in pats.iter().skip(1) {
            let d = pat.exact_cost.checked_sub(c0)?;
            common_den = lcm_u128(common_den, u128::try_from(d.den()).ok()?)?;
            diffs.push(d);
        }
    }
    let delta = target_var.checked_sub(offset)?;
    common_den = lcm_u128(common_den, u128::try_from(delta.den()).ok()?)?;
    let scale = |r: Rat128| {
        r.num()
            .unsigned_abs()
            .checked_mul(common_den / u128::try_from(r.den()).ok()?)
    };
    let step = diffs
        .into_iter()
        .try_fold(0u128, |g, d| Some(gcd_u128(g, scale(d)?)))?;
    let rem = scale(delta)?;
    Some((step == 0 && rem != 0) || (step > 0 && !rem.is_multiple_of(step)))
}

#[must_use]
pub fn select_zero_loss_patterns<'a>(
    model: &AssignmentModel,
    full_pools: &'a [Vec<PricedPattern>],
    snap: CertifiedSnapshot<'_>,
) -> ZeroLossSelection<'a> {
    use ZeroLossSkipReason as R;
    let res: Result<(Vec<Vec<&'a PricedPattern>>, usize, usize), R> = (|| {
        if model.coverage != ModelCoverage::Complete {
            return Err(R::IncompleteCoverage);
        }
        if snap.pi.len() != model.jobs.len()
            || snap.rc_stars.len() != model.machine_types.len()
            || full_pools.len() != model.machine_types.len()
            || model.jobs.iter().any(|j| j.job_idx >= snap.pi.len())
        {
            return Err(R::DimensionMismatch);
        }
        if model
            .jobs
            .iter()
            .any(|j| j.sense == JobSense::Ge && snap.pi[j.job_idx].is_negative())
        {
            return Err(R::InvalidDualSign);
        }
        let cert =
            compute_certified_lb(model, snap.pi, snap.rc_stars).ok_or(R::ArithmeticFailure)?;
        if cert != snap.lb_q {
            return Err(R::SnapshotInconsistent);
        }
        let (mut narrow, mut covered, mut total, mut retained, mut all_int) = (
            Vec::with_capacity(full_pools.len()),
            vec![false; model.jobs.len()],
            0usize,
            0usize,
            true,
        );
        for (tid, pool) in full_pools.iter().enumerate() {
            let mut kept = Vec::new();
            total += pool.len();
            for pat in pool {
                crate::work::add(1 + pat.jobs.len() as u64);
                let rc = pat.jobs.iter().try_fold(pat.exact_cost, |acc, &j| {
                    acc.checked_sub(*snap.pi.get(j).ok_or(R::DimensionMismatch)?)
                        .ok_or(R::ArithmeticFailure)
                })?;
                let loss = rc
                    .checked_sub(snap.rc_stars[tid])
                    .ok_or(R::ArithmeticFailure)?;
                if loss.is_negative() {
                    return Err(R::NegativeLoss);
                }
                if loss.is_zero() {
                    kept.push(pat);
                    retained += 1;
                    all_int &= pat.exact_cost.den() == 1;
                    for &j in &pat.jobs {
                        covered[j] = true;
                    }
                }
            }
            narrow.push(kept);
        }
        if narrow.iter().any(Vec::is_empty) {
            return Err(R::EmptyMachineType);
        }
        if retained >= total {
            return Err(R::NoShrinkage);
        }
        if !covered.iter().all(|&c| c) {
            return Err(R::UncoveredJob);
        }
        if model.jobs.iter().all(|j| j.sense == JobSense::Eq) {
            let tv = snap
                .lb_q
                .checked_sub(model.base_min_offset)
                .ok_or(R::ArithmeticFailure)?;
            crate::work::add(retained as u64);
            if (all_int && tv.den() != 1)
                || check_cost_lattice_infeasible(model, &narrow, tv) == Some(true)
            {
                return Err(R::InfeasibleCostLattice);
            }
        }
        Ok((narrow, retained, total))
    })();
    match res {
        Ok((pools, retained, total)) => ZeroLossSelection::Ready {
            pools,
            retained,
            total,
        },
        Err(reason) => ZeroLossSelection::Skipped(reason),
    }
}
