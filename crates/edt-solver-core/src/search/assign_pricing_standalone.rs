use crate::budget::Budget;
use crate::problem::MipProblem;
use crate::reformulate::Rat128;
use crate::search::assign_pricing::{
    AssignPricingConfig, MasterBudgetSpec, enumerate_all_residual_types, lb_q_to_cert_min,
    make_master_cfg, rat_upper_for_incumbent, remaining_work_cap,
};
use crate::search::assign_pricing_detect::{
    AssignmentModel, ModelCoverage, detect_assignment_structure,
};
use crate::search::assign_pricing_dp::PricedPattern;
use crate::search::assign_pricing_master::{
    CgConfig, build_master_mip, reconstruct_reduced_solution, run_column_generation,
    seed_initial_columns, solve_master_mip,
};
use crate::search::types::{ObjLattice, certified_lattice_optimal, round_min_dual_to_lattice};
use crate::stats::{LpTelemetry, SolveStatus};
use crate::toggles::SolverToggles;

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

fn try_update_incumbent(
    prob: &MipProblem,
    model: &AssignmentModel,
    pools: &[Vec<PricedPattern>],
    out: &crate::solve::SolveOutput,
    best_inc_min: &mut Option<f64>,
    best_inc_sol: &mut Option<Vec<f64>>,
) {
    if let Some(sol) = &out.solution
        && let Some(red) = reconstruct_reduced_solution(model, pools, &sol.values)
        && let Some(orig_obj) = crate::search::heuristics::verify_original_solution(prob, &red)
    {
        let cand_min = crate::reformulate::lattice::to_min_val(prob.obj_sense, orig_obj);
        if best_inc_min.is_none_or(|prev| cand_min < prev - 1e-9) {
            *best_inc_min = Some(cand_min);
            *best_inc_sol = Some(red);
        }
    }
}

fn run_standalone_step6(
    prob: &MipProblem,
    model: &AssignmentModel,
    lattice: Option<ObjLattice>,
    cert: (Rat128, &[Rat128], &[Rat128]),
    cfg: &AssignPricingConfig,
    budget_seed: (Budget, u64, u64),
    state: (&mut Option<f64>, &mut Option<Vec<f64>>, &mut Option<f64>),
) -> AssignPricingStage {
    let (lb_q, pi, rc_stars) = cert;
    let (budget, lp_iters, seed) = budget_seed;
    let (best_inc_min, best_inc_sol, best_cert_min) = state;
    if budget.is_stopped() {
        return AssignPricingStage::HandedOffToSearch;
    }
    let Some(im) = *best_inc_min else {
        return AssignPricingStage::HandedOffToSearch;
    };
    let Some(ub_q) = rat_upper_for_incumbent(im) else {
        return AssignPricingStage::HandedOffToSearch;
    };
    let Some(raw_gap) = ub_q.checked_sub(lb_q) else {
        return AssignPricingStage::HandedOffToSearch;
    };
    let gap = if raw_gap.is_negative() {
        Rat128::ZERO
    } else {
        raw_gap
    };
    let (comp, pools, cnt) = enumerate_all_residual_types(model, pi, rc_stars, gap, cfg, budget);
    if !comp {
        return AssignPricingStage::ResidualIncomplete {
            residual_patterns: cnt,
        };
    }
    let toggles = SolverToggles::default();
    let Some(m_cfg) = make_master_cfg(
        budget,
        lp_iters,
        &toggles,
        MasterBudgetSpec {
            desired_work: cfg.residual_work_cap,
            time_frac: 0.45,
            max_time_s: 15.0,
            node_limit: Some(10_000),
            cutoff: None,
            seed: seed.wrapping_add(2),
        },
    ) else {
        return AssignPricingStage::HandedOffToSearch;
    };
    let res_mip = build_master_mip(model, &pools, "standalone_res");
    let out = solve_master_mip(&res_mip, &m_cfg);
    try_update_incumbent(prob, model, &pools, &out, best_inc_min, best_inc_sol);
    if out.stats.status == SolveStatus::Optimal
        && let (Some(vi), Some(rd)) = (*best_inc_min, out.stats.dual_bound)
    {
        let pd = round_min_dual_to_lattice(rd.min(im).min(vi), lattice).min(vi);
        *best_cert_min = Some(best_cert_min.map_or(pd, |p| p.max(pd)));
        if crate::reformulate::certified_lattice_optimal(vi, pd, lattice) {
            return AssignPricingStage::ClosedAtStep6 {
                residual_patterns: cnt,
            };
        }
    }
    AssignPricingStage::HandedOffToSearch
}

fn run_standalone_step5(
    prob: &MipProblem,
    model: &AssignmentModel,
    pools: &[Vec<PricedPattern>],
    cfg: &AssignPricingConfig,
    budget_seed: (Budget, &mut u64, u64),
    inc: (&mut Option<f64>, &mut Option<Vec<f64>>),
) {
    let (budget, lp_iters, seed) = budget_seed;
    let (best_inc_min, best_inc_sol) = inc;
    let toggles = SolverToggles::default();
    let Some(m_cfg) = make_master_cfg(
        budget,
        *lp_iters,
        &toggles,
        MasterBudgetSpec {
            desired_work: cfg.rmp_work_cap,
            time_frac: 0.3,
            max_time_s: 5.0,
            node_limit: Some(2_000),
            cutoff: *best_inc_min,
            seed: seed.wrapping_add(1),
        },
    ) else {
        return;
    };
    let rmp_mip = build_master_mip(model, pools, "standalone_rmp");
    let out = solve_master_mip(&rmp_mip, &m_cfg);
    *lp_iters += out.stats.lp_iters;
    try_update_incumbent(prob, model, pools, &out, best_inc_min, best_inc_sol);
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
    let lattice = crate::reformulate::detect_exact_obj_lattice(prob);
    let mut best_inc_min = initial_incumbent.as_ref().map(|(v, _)| *v);
    let mut best_inc_sol = initial_incumbent.map(|(_, s)| s);
    let mut best_cert_min: Option<f64> = None;
    let is_closed = |im: Option<f64>, cd: Option<f64>| matches!((im, cd), (Some(a), Some(b)) if certified_lattice_optimal(a, b, lattice));

    let Some(cg_work) = (!budget.is_stopped())
        .then(|| remaining_work_cap(budget, cfg.cg_work_cap))
        .flatten()
    else {
        return Some(AssignPricingReport {
            detected_coverage: model.coverage,
            cg_iters: 0,
            best_cert_lb_q: None,
            best_cert_min_dual: None,
            stage: AssignPricingStage::HandedOffToSearch,
            incumbent_min_obj: best_inc_min,
            incumbent_sol: best_inc_sol,
        });
    };

    let init_pool = seed_initial_columns(&model, best_inc_sol.as_deref());
    let (mut lp_iters, mut lp_tel) = (0u64, LpTelemetry::default());
    let cg = run_column_generation(
        &model,
        init_pool,
        CgConfig {
            max_iters: cfg.max_cg_iters,
            max_pool_cols: cfg.max_pool_cols,
            top_k_per_type: 3,
            work_cap: cg_work,
            seed,
            pricing_limits: cfg.pricing_limits,
        },
        budget,
        &mut lp_iters,
        &mut lp_tel,
        |lb_q| {
            let c = lb_q_to_cert_min(lb_q, lattice);
            best_cert_min = Some(best_cert_min.map_or(c, |p| p.max(c)));
            is_closed(best_inc_min, best_cert_min)
        },
    );

    let stage = if is_closed(best_inc_min, best_cert_min) {
        AssignPricingStage::ClosedAtStep4
    } else {
        run_standalone_step5(
            prob,
            &model,
            cg.pool.patterns_by_type(),
            cfg,
            (budget, &mut lp_iters, seed),
            (&mut best_inc_min, &mut best_inc_sol),
        );
        if is_closed(best_inc_min, best_cert_min) {
            AssignPricingStage::ClosedAtStep5
        } else if !budget.is_stopped()
            && model.coverage == ModelCoverage::Complete
            && let (Some(lb_q), Some(pi), Some(rc_stars)) = (
                cg.best_lb_q,
                cg.best_pi.as_deref(),
                cg.best_rc_stars.as_deref(),
            )
        {
            run_standalone_step6(
                prob,
                &model,
                lattice,
                (lb_q, pi, rc_stars),
                cfg,
                (budget, lp_iters, seed),
                (&mut best_inc_min, &mut best_inc_sol, &mut best_cert_min),
            )
        } else {
            AssignPricingStage::HandedOffToSearch
        }
    };

    Some(AssignPricingReport {
        detected_coverage: model.coverage,
        cg_iters: cg.iters,
        best_cert_lb_q: cg.best_lb_q,
        best_cert_min_dual: best_cert_min,
        stage,
        incumbent_min_obj: best_inc_min,
        incumbent_sol: best_inc_sol,
    })
}
