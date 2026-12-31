#[path = "assign_pricing_cg.rs"]
mod cg;

pub use cg::{
    CgConfig, CgResult, compute_certified_lb, rationalize_job_duals, run_column_generation,
};

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use crate::reformulate::Rat128;
use crate::search::assign_pricing_detect::{AssignmentModel, JobSense, ResourceKind};
use crate::search::assign_pricing_dp::{PricedPattern, eval_pattern_exact};
use crate::solve::{SolveConfig, SolveOutput, solve_mip};
use crate::toggles::{Component, SolverToggles};
use std::collections::BTreeSet;

/// Deduplicated per-machine-type column pool for column generation and restricted masters.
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

#[derive(Clone, Copy)]
pub(crate) struct MasterBudgetSpec {
    pub(crate) desired_work: u64,
    pub(crate) time_frac: f64,
    pub(crate) max_time_s: f64,
    pub(crate) node_limit: Option<u64>,
    pub(crate) cutoff: Option<f64>,
    pub(crate) seed: u64,
}

#[derive(Clone, Copy)]
pub(crate) struct Step5ChildEnv<'a> {
    pub(crate) budget: Budget,
    pub(crate) lp_iters: u64,
    pub(crate) toggles: &'a SolverToggles,
    pub(crate) step5_deadline: u64,
}

pub(crate) fn remaining_work_cap(budget: Budget, desired: u64) -> Option<u64> {
    let stop = crate::work::stop_at();
    let ceiling = match (budget.work_limit(), (stop < u64::MAX).then_some(stop)) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    match ceiling {
        Some(lim) => {
            let rem = lim.saturating_sub(crate::work::current());
            (rem > 0).then_some(desired.min(rem))
        }
        None => Some(desired),
    }
}

pub(crate) fn step5_remaining_work(budget: Budget, step5_deadline: u64) -> Option<u64> {
    if budget.is_stopped() {
        return None;
    }
    let env_rem = step5_deadline.saturating_sub(crate::work::current());
    (env_rem > 0)
        .then(|| remaining_work_cap(budget, env_rem))
        .flatten()
}

pub(crate) fn make_master_cfg(
    budget: Budget,
    lp_iters: u64,
    toggles: &SolverToggles,
    spec: MasterBudgetSpec,
) -> Option<MasterSolveCfg> {
    if budget.is_stopped() || budget.lp_iters_exceeded(lp_iters) {
        return None;
    }
    let work_limit = remaining_work_cap(budget, spec.desired_work)?;
    let rem_s = budget.remaining_secs();
    if !budget.is_deterministic() && rem_s <= 0.05 {
        return None;
    }
    let lp_iter_limit = budget
        .lp_iter_limit()
        .map(|lim| lim.saturating_sub(lp_iters));
    if lp_iter_limit == Some(0) {
        return None;
    }
    Some(MasterSolveCfg {
        time_limit_s: if budget.is_deterministic() {
            60.0
        } else {
            (rem_s * spec.time_frac).clamp(0.05, spec.max_time_s)
        },
        work_limit: Some(work_limit),
        node_limit: spec.node_limit,
        lp_iter_limit,
        deterministic: budget.is_deterministic(),
        seed: spec.seed,
        toggles: toggles.clone(),
        initial_primal_cutoff: spec.cutoff,
    })
}

pub(crate) fn run_step5_master_child(
    child_env: Step5ChildEnv<'_>,
    model: &AssignmentModel,
    pools: &[Vec<&PricedPattern>],
    name: &str,
    spec: MasterBudgetSpec,
) -> Option<SolveOutput> {
    let pre_rem = step5_remaining_work(child_env.budget, child_env.step5_deadline)?;
    let pre_spec = MasterBudgetSpec {
        desired_work: spec.desired_work.min(pre_rem),
        ..spec
    };
    make_master_cfg(
        child_env.budget,
        child_env.lp_iters,
        child_env.toggles,
        pre_spec,
    )?;
    let mip = build_master_mip_refs(model, pools, name);
    let post_rem = step5_remaining_work(child_env.budget, child_env.step5_deadline)?;
    let post_spec = MasterBudgetSpec {
        desired_work: spec.desired_work.min(post_rem),
        ..spec
    };
    let m_cfg = make_master_cfg(
        child_env.budget,
        child_env.lp_iters,
        child_env.toggles,
        post_spec,
    )?;
    Some(solve_master_mip(&mip, &m_cfg))
}

#[derive(Debug, Clone)]
pub struct MasterSolveCfg {
    pub time_limit_s: f64,
    pub work_limit: Option<u64>,
    pub node_limit: Option<u64>,
    pub lp_iter_limit: Option<u64>,
    pub deterministic: bool,
    pub seed: u64,
    pub toggles: SolverToggles,
    pub initial_primal_cutoff: Option<f64>,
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
        return 0.0;
    }
    r.checked_neg()
        .map_or_else(|| rat_to_f64_approx(r).next_up(), |nr| -nr.to_f64_down())
}

#[must_use]
pub fn seed_initial_columns(model: &AssignmentModel, inc_reduced: Option<&[f64]>) -> ColumnPool {
    let zero_pi = vec![Rat128::ZERO; model.jobs.len()];
    let mut pool = ColumnPool::new(model.machine_types.len());

    if let Some(red) = inc_reduced {
        for mt in &model.machine_types {
            for pm in &mt.physical_machines {
                let mut local = Vec::new();
                for (pos, aj) in mt.allowed_jobs.iter().enumerate() {
                    if let Some(col) = pm.job_cols[aj.job_idx]
                        && red.get(col).is_some_and(|&v| v > 0.5)
                    {
                        local.push(pos);
                    }
                }
                if let Some(pat) = eval_pattern_exact(mt, &zero_pi, &local) {
                    pool.insert(mt.type_id, pat);
                }
            }
        }
    }

    for mt in &model.machine_types {
        if mt.min_card == 0
            && let Some(pat) = eval_pattern_exact(mt, &zero_pi, &[])
        {
            pool.insert(mt.type_id, pat);
        }
        if mt.min_card <= 1 && mt.max_card >= 1 {
            for pos in 0..mt.allowed_jobs.len().min(64) {
                if let Some(pat) = eval_pattern_exact(mt, &zero_pi, &[pos]) {
                    pool.insert(mt.type_id, pat);
                }
            }
        }
    }

    let mut machine_jobs: Vec<(usize, Vec<usize>)> =
        Vec::with_capacity(model.num_physical_machines);
    for mt in &model.machine_types {
        for _ in 0..mt.multiplicity {
            machine_jobs.push((mt.type_id, Vec::new()));
        }
    }
    let mut job_assigned = vec![false; model.jobs.len()];
    for (tid, local) in &mut machine_jobs {
        let mt = &model.machine_types[*tid];
        if mt.min_card > 0 {
            for (pos, aj) in mt.allowed_jobs.iter().enumerate() {
                if !job_assigned[aj.job_idx] {
                    local.push(pos);
                    job_assigned[aj.job_idx] = true;
                    if local.len() >= mt.min_card {
                        break;
                    }
                }
            }
        }
    }
    let mut rr = 0usize;
    for job in &model.jobs {
        if job_assigned[job.job_idx] {
            continue;
        }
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
                job_assigned[job.job_idx] = true;
                rr = (idx + 1) % machine_jobs.len();
                break;
            }
        }
    }
    for (tid, mut local) in machine_jobs {
        local.sort_unstable();
        if let Some(pat) = eval_pattern_exact(&model.machine_types[tid], &zero_pi, &local) {
            pool.insert(tid, pat);
        }
    }
    pool
}

#[must_use]
pub fn build_master_mip_refs(
    model: &AssignmentModel,
    pools: &[Vec<&PricedPattern>],
    name: &str,
) -> MipProblem {
    let n_jobs = model.jobs.len();
    let n_types = model.machine_types.len();
    let mut vars = Vec::new();
    let mut row_cols: Vec<Vec<ColIdx>> = vec![Vec::new(); n_jobs + n_types];
    let mut row_vals: Vec<Vec<f64>> = vec![Vec::new(); n_jobs + n_types];
    let mut work = (n_jobs + n_types) as u64;

    for (tid, mt) in model.machine_types.iter().enumerate() {
        let vt = if mt.multiplicity == 1 {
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
                obj: p.exact_cost.to_f64_down(),
            });
            for &j in &p.jobs {
                row_cols[j].push(col);
                row_vals[j].push(1.0);
            }
            row_cols[n_jobs + tid].push(col);
            row_vals[n_jobs + tid].push(1.0);
        }
    }
    crate::work::add(work.max(1));

    let mut rows = Vec::with_capacity(n_jobs + n_types);
    for (j, job) in model.jobs.iter().enumerate() {
        let (sense, rhs) = match job.sense {
            JobSense::Eq => (RowSense::Eq, 1.0),
            JobSense::Ge => (RowSense::Ge, f64::INFINITY),
        };
        rows.push(ConstraintRow {
            name: format!("j_{j}"),
            sense,
            lhs: 1.0,
            rhs,
            cols: std::mem::take(&mut row_cols[j]),
            vals: std::mem::take(&mut row_vals[j]),
        });
    }
    for (tid, mt) in model.machine_types.iter().enumerate() {
        let k_f = mt.multiplicity as f64;
        rows.push(ConstraintRow {
            name: format!("t_{tid}"),
            sense: RowSense::Eq,
            lhs: k_f,
            rhs: k_f,
            cols: std::mem::take(&mut row_cols[n_jobs + tid]),
            vals: std::mem::take(&mut row_vals[n_jobs + tid]),
        });
    }

    MipProblem::new(
        name.to_string(),
        "obj".into(),
        ObjSense::Minimize,
        model.base_min_offset.to_f64_down(),
        vars,
        rows,
    )
}

#[must_use]
pub fn build_master_mip(
    model: &AssignmentModel,
    pools: &[Vec<PricedPattern>],
    name: &str,
) -> MipProblem {
    let refs: Vec<Vec<&PricedPattern>> = pools.iter().map(|pats| pats.iter().collect()).collect();
    build_master_mip_refs(model, &refs, name)
}

/// Solves a compact master `MipProblem` with `AssignmentPricing` and `BlockProjection` disabled.
#[must_use]
pub fn solve_master_mip(mip: &MipProblem, cfg: &MasterSolveCfg) -> SolveOutput {
    let mut toggles = cfg.toggles.clone();
    toggles.disable(Component::AssignmentPricing);
    toggles.disable(Component::BlockProjection);
    toggles.disable(Component::SeparatorDecomp);
    toggles.disable(Component::TargetReform);
    let solve_cfg = SolveConfig {
        time_limit_s: cfg.time_limit_s,
        threads: 1,
        seed: cfg.seed,
        deterministic: cfg.deterministic,
        node_limit: cfg.node_limit,
        lp_iter_limit: cfg.lp_iter_limit,
        work_limit: cfg.work_limit,
        toggles,
        initial_primal_cutoff: cfg.initial_primal_cutoff,
        ..SolveConfig::default()
    };
    let out = solve_mip(mip, &solve_cfg);
    crate::work::add(out.stats.work_units);
    out
}

fn reconstruct_reduced_solution_inner(
    model: &AssignmentModel,
    pools: &[Vec<&PricedPattern>],
    master_sol: &[f64],
    work: &mut u64,
) -> Option<Vec<f64>> {
    let mut red = vec![0.0_f64; model.num_vars];
    for &(col, fv) in &model.fixed_vars {
        *work += 1;
        red[col] = rat_to_f64_approx(fv);
    }

    let mut col_cursor = 0usize;
    for (tid, mt) in model.machine_types.iter().enumerate() {
        let pats = &pools[tid];
        let mut chosen: Vec<&PricedPattern> = Vec::with_capacity(mt.multiplicity);
        for &pat in pats {
            *work += 1;
            let v = *master_sol.get(col_cursor)?;
            col_cursor += 1;
            let cnt_f = v.round();
            if (v - cnt_f).abs() > 1e-4 || cnt_f < -0.5 {
                return None;
            }
            for _ in 0..(cnt_f as usize) {
                chosen.push(pat);
            }
        }
        if chosen.len() != mt.multiplicity {
            return None;
        }
        for (pm, pat) in mt.physical_machines.iter().zip(chosen) {
            let mut local_positions = Vec::with_capacity(pat.jobs.len());
            for &j in &pat.jobs {
                *work += 1;
                let col = pm.job_cols[j]?;
                red[col] = 1.0;
                let pos = mt
                    .allowed_jobs
                    .binary_search_by_key(&j, |a| a.job_idx)
                    .ok()?;
                local_positions.push(pos);
            }
            for pres in &pm.resources {
                *work += 1;
                if pres.kind != ResourceKind::Overflow {
                    continue;
                }
                *work += local_positions.len() as u64;
                let slack_col = pres.slack_col?;
                let mut load = Rat128::ZERO;
                for &pos in &local_positions {
                    load = load.checked_add(pres.orig_weights[pos])?;
                }
                red[slack_col] = if load > pres.orig_cap {
                    let s_rat = load.checked_sub(pres.orig_cap)?.checked_div(pres.alpha)?;
                    rat_to_f64_up(s_rat).max(0.0)
                } else {
                    0.0
                };
            }
        }
    }
    Some(red)
}

/// Reconstructs a full reduced-space solution vector from borrowed pattern references,
/// setting exact optimal overflow slacks rounded safely upward.
#[must_use]
pub fn reconstruct_reduced_solution_refs(
    model: &AssignmentModel,
    pools: &[Vec<&PricedPattern>],
    master_sol: &[f64],
) -> Option<Vec<f64>> {
    let mut work = 0u64;
    let res = reconstruct_reduced_solution_inner(model, pools, master_sol, &mut work);
    crate::work::add(work.max(1));
    res
}

/// Reconstructs a full reduced-space solution vector from an integer master solution,
/// setting exact optimal overflow slacks rounded safely upward.
#[must_use]
pub fn reconstruct_reduced_solution(
    model: &AssignmentModel,
    pools: &[Vec<PricedPattern>],
    master_sol: &[f64],
) -> Option<Vec<f64>> {
    let refs: Vec<Vec<&PricedPattern>> = pools.iter().map(|pats| pats.iter().collect()).collect();
    reconstruct_reduced_solution_refs(model, &refs, master_sol)
}
