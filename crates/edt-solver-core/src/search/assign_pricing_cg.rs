use crate::budget::Budget;
use crate::index::ColIdx;
use crate::lp::{LpConfig, LpProblem, LpStatus, solve_lp};
use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use crate::reformulate::Rat128;
use crate::search::assign_pricing::remaining_work_cap;
use crate::search::assign_pricing_detect::{
    AssignmentJob, AssignmentModel, JobSense, ModelCoverage,
};
use crate::search::assign_pricing_dp::{PricingLimits, price_machine_type};
use crate::search::assign_pricing_master::{ColumnPool, rat_to_f64_approx};
use crate::stats::LpTelemetry;

const DUAL_CF_MAX_DEN: i128 = 10_000;
const DUAL_LCM_CAP: u128 = 1_000_000_000;
const DUAL_FIXED_DEN: i128 = 1_000_000;
const CG_NEG_RC_TOL: f64 = 1e-7;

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
pub struct CgResult {
    pub pool: ColumnPool,
    pub iters: usize,
    pub best_lb_q: Option<Rat128>,
    pub best_pi: Option<Vec<Rat128>>,
    pub best_rc_stars: Option<Vec<Rat128>>,
    pub lp_optimal: bool,
    pub used_fast_path_calls: usize,
    pub used_general_path_calls: usize,
}

const fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn lcm_u128(a: u128, b: u128) -> Option<u128> {
    if a == 0 || b == 0 {
        return Some(0);
    }
    (a / gcd_u128(a, b)).checked_mul(b)
}

/// Rationalizes LP job duals to exact `Rat128`, clamping `JobSense::Ge` duals to `>= 0`.
#[must_use]
pub fn rationalize_job_duals(jobs: &[AssignmentJob], raw_duals: &[f64]) -> Option<Vec<Rat128>> {
    if raw_duals.len() < jobs.len() {
        return None;
    }
    let mut cf_out = Vec::with_capacity(jobs.len());
    let mut lcm_den = 1u128;
    let mut cf_ok = true;
    for job in jobs {
        let raw = raw_duals[job.job_idx];
        if !raw.is_finite() {
            return None;
        }
        let clamped = if job.sense == JobSense::Ge {
            raw.max(0.0)
        } else {
            raw
        };
        if let Some(r) = Rat128::rationalize_f64(clamped, DUAL_CF_MAX_DEN)
            && let Ok(d) = u128::try_from(r.den())
            && let Some(next_lcm) = lcm_u128(lcm_den, d)
            && next_lcm <= DUAL_LCM_CAP
        {
            lcm_den = next_lcm;
            cf_out.push(r);
        } else {
            cf_ok = false;
            break;
        }
    }
    if cf_ok {
        return Some(cf_out);
    }

    let mut fixed = Vec::with_capacity(jobs.len());
    for job in jobs {
        let raw = raw_duals[job.job_idx];
        let clamped = if job.sense == JobSense::Ge {
            raw.max(0.0)
        } else {
            raw
        };
        let scaled = clamped * (DUAL_FIXED_DEN as f64);
        if !scaled.is_finite() || scaled.abs() > (i128::MAX as f64) * 0.25 {
            return None;
        }
        let r = Rat128::new(scaled.round() as i128, DUAL_FIXED_DEN)?;
        fixed.push(if job.sense == JobSense::Ge && r.is_negative() {
            Rat128::ZERO
        } else {
            r
        });
    }
    Some(fixed)
}

/// Computes the exact rational Lagrangian lower bound `LB_Q(pi)` for a complete assignment model.
///
/// Returns `None` if `model.coverage != ModelCoverage::Complete`, any `Ge` job dual is negative,
/// or 128-bit rational arithmetic overflows.
#[must_use]
pub fn compute_certified_lb(
    model: &AssignmentModel,
    pi: &[Rat128],
    rc_stars: &[Rat128],
) -> Option<Rat128> {
    if model.coverage != ModelCoverage::Complete
        || pi.len() != model.jobs.len()
        || rc_stars.len() != model.machine_types.len()
    {
        return None;
    }
    let mut lb = model.base_min_offset;
    for job in &model.jobs {
        let p = pi[job.job_idx];
        if job.sense == JobSense::Ge && p.is_negative() {
            return None;
        }
        lb = lb.checked_add(p)?;
    }
    for (mt, &rc) in model.machine_types.iter().zip(rc_stars.iter()) {
        let mult = i64::try_from(mt.multiplicity).ok()?;
        lb = lb.checked_add(rc.checked_mul_i64(mult)?)?;
    }
    Some(lb)
}

fn append_rmp_artificials(
    model: &AssignmentModel,
    big_m: f64,
    vars: &mut Vec<Variable>,
    row_cols: &mut [Vec<ColIdx>],
    row_vals: &mut [Vec<f64>],
) -> usize {
    let n_jobs = model.jobs.len();
    let art_start = vars.len();
    let mut push_art = |name: String, row: usize, coeff: f64| {
        let col = ColIdx(vars.len() as u32);
        vars.push(Variable {
            name,
            var_type: VarType::Continuous,
            lb: 0.0,
            ub: f64::INFINITY,
            obj: big_m,
        });
        row_cols[row].push(col);
        row_vals[row].push(coeff);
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
    art_start
}

fn build_rmp_lp(model: &AssignmentModel, pool: &ColumnPool) -> (LpProblem, usize) {
    let n_jobs = model.jobs.len();
    let n_types = model.machine_types.len();
    let mut max_pat_cost = 100.0_f64;
    for pats in pool.patterns_by_type() {
        for p in pats {
            max_pat_cost = max_pat_cost.max(rat_to_f64_approx(p.exact_cost).abs());
        }
    }
    let big_m = (max_pat_cost * 1_000.0).clamp(1e5, 1e9);

    let mut vars = Vec::new();
    let mut row_cols: Vec<Vec<ColIdx>> = vec![Vec::new(); n_jobs + n_types];
    let mut row_vals: Vec<Vec<f64>> = vec![Vec::new(); n_jobs + n_types];

    for (tid, mt) in model.machine_types.iter().enumerate() {
        for p in &pool.patterns_by_type()[tid] {
            let col = ColIdx(vars.len() as u32);
            vars.push(Variable {
                name: format!("y_{tid}_{}", vars.len()),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: mt.multiplicity as f64,
                obj: rat_to_f64_approx(p.exact_cost),
            });
            for &j in &p.jobs {
                row_cols[j].push(col);
                row_vals[j].push(1.0);
            }
            row_cols[n_jobs + tid].push(col);
            row_vals[n_jobs + tid].push(1.0);
        }
    }
    let art_start = append_rmp_artificials(model, big_m, &mut vars, &mut row_cols, &mut row_vals);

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

    let mip = MipProblem::new(
        "assign_rmp_lp".into(),
        "obj".into(),
        ObjSense::Minimize,
        rat_to_f64_approx(model.base_min_offset),
        vars,
        rows,
    );
    (LpProblem::from_mip(&mip, None, None), art_start)
}

fn price_all_types_step(
    model: &AssignmentModel,
    pi: &[Rat128],
    sigmas: &[f64],
    cfg: &CgConfig,
    limits_ctx: (Budget, u64),
    pool: &mut ColumnPool,
    counts: &mut (usize, usize),
) -> Option<(Vec<Rat128>, usize)> {
    let (budget, work_deadline) = limits_ctx;
    let mut rc_stars = Vec::with_capacity(model.machine_types.len());
    let mut added = 0usize;
    for (tid, mt) in model.machine_types.iter().enumerate() {
        if budget.is_stopped() {
            return None;
        }
        let rem_deadline = work_deadline.saturating_sub(crate::work::current());
        if rem_deadline == 0 {
            return None;
        }
        let budget_rem = remaining_work_cap(budget, cfg.pricing_limits.work_cap)?;
        let type_limits = PricingLimits {
            work_cap: budget_rem.min(rem_deadline),
            ..cfg.pricing_limits
        };
        let out = price_machine_type(mt, pi, cfg.top_k_per_type, type_limits)?;
        if out.used_fast_path {
            counts.0 += 1;
        } else {
            counts.1 += 1;
        }
        rc_stars.push(out.best_reduced_cost);
        let sigma = sigmas[tid];
        for pat in out.patterns {
            if pool.total_cols() >= cfg.max_pool_cols {
                break;
            }
            let rc_f = rat_to_f64_approx(pat.reduced_cost);
            if rc_f - sigma < -CG_NEG_RC_TOL && pool.insert(tid, pat) {
                added += 1;
            }
        }
    }
    Some((rc_stars, added))
}

struct CgAcc {
    pool: ColumnPool,
    best_lb_q: Option<Rat128>,
    best_pi: Option<Vec<Rat128>>,
    best_rc_stars: Option<Vec<Rat128>>,
    pi_center: Option<Vec<f64>>,
    path_counts: (usize, usize),
    budget: Budget,
    work_deadline: u64,
}

impl CgAcc {
    fn eval_duals<F>(
        &mut self,
        model: &AssignmentModel,
        duals: &[f64],
        sigmas: &[f64],
        cfg: &CgConfig,
        on_certified_lb: &mut F,
    ) -> Option<(usize, bool)>
    where
        F: FnMut(Rat128) -> bool,
    {
        if self.budget.is_stopped() || crate::work::current() >= self.work_deadline {
            return None;
        }
        let pi_q = rationalize_job_duals(&model.jobs, duals)?;
        let (rc_stars, added) = price_all_types_step(
            model,
            &pi_q,
            sigmas,
            cfg,
            (self.budget, self.work_deadline),
            &mut self.pool,
            &mut self.path_counts,
        )?;
        let mut stop_now = false;
        if let Some(lb_q) = compute_certified_lb(model, &pi_q, &rc_stars)
            && self.best_lb_q.is_none_or(|prev| lb_q > prev)
        {
            self.best_lb_q = Some(lb_q);
            self.best_pi = Some(pi_q);
            self.best_rc_stars = Some(rc_stars);
            self.pi_center = Some(duals.to_vec());
            stop_now = on_certified_lb(lb_q);
        }
        Some((added, stop_now))
    }
}

/// Runs budgeted column generation using `DualSimplexSolver` and exact pricing.
///
/// Calls `on_certified_lb(lb_q)` whenever a strictly improving certified rational lower bound
/// is proved; if the callback returns `true`, column generation terminates immediately.
pub fn run_column_generation<F>(
    model: &AssignmentModel,
    pool: ColumnPool,
    cfg: CgConfig,
    budget: Budget,
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
    mut on_certified_lb: F,
) -> CgResult
where
    F: FnMut(Rat128) -> bool,
{
    let (n_jobs, n_types) = (model.jobs.len(), model.machine_types.len());
    let work_deadline = crate::work::current().saturating_add(cfg.work_cap);
    let mut acc = CgAcc {
        pool,
        best_lb_q: None,
        best_pi: None,
        best_rc_stars: None,
        pi_center: None,
        path_counts: (0, 0),
        budget,
        work_deadline,
    };
    let mut smooth_alpha = 0.5_f64;
    let mut lp_optimal = false;
    let mut iters = 0usize;

    for cg_iter in 0..cfg.max_iters {
        if budget.is_stopped()
            || budget.lp_iters_exceeded(*lp_iters)
            || crate::work::current() >= work_deadline
            || acc.pool.total_cols() >= cfg.max_pool_cols
        {
            break;
        }
        iters = cg_iter + 1;
        let (rmp_lp, art_start) = build_rmp_lp(model, &acc.pool);
        let lp_cfg = LpConfig {
            max_iters: budget.remaining_lp_iters(*lp_iters, 5_000) as u64,
            time_limit_s: budget.lp_time_limit_s(1.0),
            seed: cfg.seed.wrapping_add(cg_iter as u64),
            skip_safe_dual: true,
            ..LpConfig::default()
        };
        let sol = solve_lp(&rmp_lp, &lp_cfg);
        *lp_iters += sol.iters;
        lp_tel.merge(&sol.telemetry);
        if sol.status != LpStatus::Optimal || sol.row_duals.len() < n_jobs + n_types {
            break;
        }
        let art_active = sol.primal[art_start..].iter().any(|&v| v > 1e-6);
        let raw_pi = &sol.row_duals[..n_jobs];
        let raw_sigma = &sol.row_duals[n_jobs..n_jobs + n_types];

        let used_smooth = acc.pi_center.is_some() && smooth_alpha > 0.05;
        let eval_raw: Vec<f64> = match &acc.pi_center {
            Some(c) if used_smooth => c
                .iter()
                .zip(raw_pi.iter())
                .map(|(&ci, &ri)| smooth_alpha * ci + (1.0 - smooth_alpha) * ri)
                .collect(),
            _ => raw_pi.to_vec(),
        };

        let Some((mut added, stop_now)) =
            acc.eval_duals(model, &eval_raw, raw_sigma, &cfg, &mut on_certified_lb)
        else {
            break;
        };
        if stop_now {
            break;
        }
        if added == 0 && used_smooth {
            smooth_alpha = 0.0;
            let Some((raw_added, stop2)) =
                acc.eval_duals(model, raw_pi, raw_sigma, &cfg, &mut on_certified_lb)
            else {
                break;
            };
            added = raw_added;
            if stop2 {
                break;
            }
        }
        if added == 0 {
            if !art_active {
                lp_optimal = true;
            }
            break;
        }
    }

    CgResult {
        pool: acc.pool,
        iters,
        best_lb_q: acc.best_lb_q,
        best_pi: acc.best_pi,
        best_rc_stars: acc.best_rc_stars,
        lp_optimal,
        used_fast_path_calls: acc.path_counts.0,
        used_general_path_calls: acc.path_counts.1,
    }
}
