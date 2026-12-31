use crate::budget::Budget;
use crate::problem::MipProblem;
use crate::reformulate::Rat128;
use crate::search::assign_pricing::{
    AssignPricingConfig, enumerate_all_residual_types, lb_q_to_cert_min, rat_upper_for_incumbent,
};
use crate::search::assign_pricing_detect::{
    AssignmentModel, ModelCoverage, detect_assignment_structure,
};
use crate::search::assign_pricing_dp::PricedPattern;
use crate::search::assign_pricing_master::{
    CgConfig, MasterBudgetSpec, Step5ChildEnv, build_master_mip, make_master_cfg,
    reconstruct_reduced_solution, reconstruct_reduced_solution_refs, remaining_work_cap,
    run_column_generation, run_step5_master_child, seed_initial_columns, solve_master_mip,
    step5_remaining_work,
};
use crate::search::assign_pricing_zero_loss::{
    CertifiedSnapshot, ZeroLossSelection, select_zero_loss_patterns,
};
use crate::search::assign_pricing_zero_loss_search::{
    DEFAULT_ZERO_LOSS_MAX_VISITS, ZeroLossSearchCfg, ZeroLossSearchResult,
    search_zero_loss_compressed,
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

fn is_closed(inc_min: Option<f64>, cert_min: Option<f64>, lattice: Option<ObjLattice>) -> bool {
    matches!((inc_min, cert_min), (Some(a), Some(b)) if certified_lattice_optimal(a, b, lattice))
}

struct StandaloneState {
    lp_iters: u64,
    lp_tel: LpTelemetry,
    best_inc_min: Option<f64>,
    best_inc_sol: Option<Vec<f64>>,
    best_cert_min: Option<f64>,
}

impl StandaloneState {
    fn is_closed(&self, lattice: Option<ObjLattice>) -> bool {
        is_closed(self.best_inc_min, self.best_cert_min, lattice)
    }
}

struct StandaloneStep5Ctx<'a> {
    prob: &'a MipProblem,
    model: &'a AssignmentModel,
    lattice: Option<ObjLattice>,
    cert: Option<CertifiedSnapshot<'a>>,
    cfg: &'a AssignPricingConfig,
    budget: Budget,
    seed: u64,
}

fn try_update_incumbent_values_refs(
    prob: &MipProblem,
    model: &AssignmentModel,
    pools: &[Vec<&PricedPattern>],
    master_sol: &[f64],
    best_inc_min: &mut Option<f64>,
    best_inc_sol: &mut Option<Vec<f64>>,
) {
    if let Some(red) = reconstruct_reduced_solution_refs(model, pools, master_sol)
        && let Some(orig_obj) = crate::search::heuristics::verify_original_solution(prob, &red)
    {
        let cand_min = crate::reformulate::lattice::to_min_val(prob.obj_sense, orig_obj);
        if best_inc_min.is_none_or(|prev| cand_min < prev - 1e-9) {
            *best_inc_min = Some(cand_min);
            *best_inc_sol = Some(red);
        }
    }
}

fn try_update_incumbent_refs(
    prob: &MipProblem,
    model: &AssignmentModel,
    pools: &[Vec<&PricedPattern>],
    out: &crate::solve::SolveOutput,
    best_inc_min: &mut Option<f64>,
    best_inc_sol: &mut Option<Vec<f64>>,
) {
    if let Some(sol) = &out.solution {
        try_update_incumbent_values_refs(
            prob,
            model,
            pools,
            &sol.values,
            best_inc_min,
            best_inc_sol,
        );
    }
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

fn run_standalone_step5_attempt(
    ctx: &StandaloneStep5Ctx<'_>,
    pools: &[Vec<&PricedPattern>],
    step5_deadline: u64,
    spec: MasterBudgetSpec,
    name: &str,
    state: &mut StandaloneState,
) {
    let toggles = SolverToggles::default();
    let Some(out) = run_step5_master_child(
        Step5ChildEnv {
            budget: ctx.budget,
            lp_iters: state.lp_iters,
            toggles: &toggles,
            step5_deadline,
        },
        ctx.model,
        pools,
        name,
        spec,
    ) else {
        return;
    };
    state.lp_iters += out.stats.lp_iters;
    state.lp_tel.merge(&out.stats.telemetry.lp);
    try_update_incumbent_refs(
        ctx.prob,
        ctx.model,
        pools,
        &out,
        &mut state.best_inc_min,
        &mut state.best_inc_sol,
    );
}

fn run_standalone_step5(
    ctx: &StandaloneStep5Ctx<'_>,
    pools: &[Vec<PricedPattern>],
    state: &mut StandaloneState,
) {
    if ctx.budget.is_stopped() {
        return;
    }
    let Some(step5_cap) = remaining_work_cap(ctx.budget, ctx.cfg.rmp_work_cap) else {
        return;
    };
    let step5_deadline = crate::work::current().saturating_add(step5_cap);

    if ctx.model.coverage == ModelCoverage::Complete
        && let Some(snap) = ctx.cert
        && let ZeroLossSelection::Ready {
            pools: narrow_pools,
            ..
        } = select_zero_loss_patterns(ctx.model, pools, snap)
        && let Some(narrow_rem) = step5_remaining_work(ctx.budget, step5_deadline)
    {
        let narrow_work = narrow_rem.min((ctx.cfg.rmp_work_cap / 2).max(1));
        let narrow_deadline = crate::work::current().saturating_add(narrow_work);
        let search_cfg = ZeroLossSearchCfg {
            work_cap: narrow_work,
            max_visits: DEFAULT_ZERO_LOSS_MAX_VISITS,
        };
        match search_zero_loss_compressed(ctx.model, &narrow_pools, snap.pi, search_cfg, ctx.budget)
        {
            ZeroLossSearchResult::Found(master_sol) => {
                try_update_incumbent_values_refs(
                    ctx.prob,
                    ctx.model,
                    &narrow_pools,
                    &master_sol,
                    &mut state.best_inc_min,
                    &mut state.best_inc_sol,
                );
                if state.is_closed(ctx.lattice) {
                    return;
                }
            }
            ZeroLossSearchResult::ProvenInfeasible => {}
            ZeroLossSearchResult::Inconclusive => {
                let narrow_left = narrow_deadline.saturating_sub(crate::work::current());
                if narrow_left > 0
                    && let Some(mip_rem) = step5_remaining_work(ctx.budget, step5_deadline)
                {
                    run_standalone_step5_attempt(
                        ctx,
                        &narrow_pools,
                        step5_deadline,
                        MasterBudgetSpec {
                            desired_work: mip_rem.min(narrow_left),
                            time_frac: 0.15,
                            max_time_s: 2.5,
                            node_limit: Some(1_000),
                            cutoff: state.best_inc_min,
                            seed: ctx.seed.wrapping_add(0xA553),
                        },
                        "standalone_zero_loss",
                        state,
                    );
                    if state.is_closed(ctx.lattice) {
                        return;
                    }
                }
            }
        }
    }

    let Some(full_rem) = step5_remaining_work(ctx.budget, step5_deadline) else {
        return;
    };
    let full_refs: Vec<Vec<&PricedPattern>> =
        pools.iter().map(|pats| pats.iter().collect()).collect();
    run_standalone_step5_attempt(
        ctx,
        &full_refs,
        step5_deadline,
        MasterBudgetSpec {
            desired_work: full_rem,
            time_frac: 0.3,
            max_time_s: 5.0,
            node_limit: Some(2_000),
            cutoff: state.best_inc_min,
            seed: ctx.seed.wrapping_add(1),
        },
        "standalone_rmp",
        state,
    );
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
    let mut state = StandaloneState {
        lp_iters: 0,
        lp_tel: LpTelemetry::default(),
        best_inc_min: initial_incumbent.as_ref().map(|(v, _)| *v),
        best_inc_sol: initial_incumbent.map(|(_, s)| s),
        best_cert_min: None,
    };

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
            incumbent_min_obj: state.best_inc_min,
            incumbent_sol: state.best_inc_sol,
        });
    };

    let init_pool = seed_initial_columns(&model, state.best_inc_sol.as_deref());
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
        &mut state.lp_iters,
        &mut state.lp_tel,
        |lb_q| {
            let c = lb_q_to_cert_min(lb_q, lattice);
            state.best_cert_min = Some(state.best_cert_min.map_or(c, |p| p.max(c)));
            is_closed(state.best_inc_min, state.best_cert_min, lattice)
        },
    );

    let cert_snap = match (
        cg.best_lb_q,
        cg.best_pi.as_deref(),
        cg.best_rc_stars.as_deref(),
    ) {
        (Some(lb_q), Some(pi), Some(rc_stars)) if model.coverage == ModelCoverage::Complete => {
            Some(CertifiedSnapshot { lb_q, pi, rc_stars })
        }
        _ => None,
    };

    let stage = if state.is_closed(lattice) {
        AssignPricingStage::ClosedAtStep4
    } else {
        let ctx = StandaloneStep5Ctx {
            prob,
            model: &model,
            lattice,
            cert: cert_snap,
            cfg,
            budget,
            seed,
        };
        run_standalone_step5(&ctx, cg.pool.patterns_by_type(), &mut state);
        if state.is_closed(lattice) {
            AssignPricingStage::ClosedAtStep5
        } else if !budget.is_stopped()
            && let Some(cert) = cert_snap
        {
            run_standalone_step6(
                prob,
                &model,
                lattice,
                (cert.lb_q, cert.pi, cert.rc_stars),
                cfg,
                (budget, state.lp_iters, seed),
                (
                    &mut state.best_inc_min,
                    &mut state.best_inc_sol,
                    &mut state.best_cert_min,
                ),
            )
        } else {
            AssignPricingStage::HandedOffToSearch
        }
    };

    Some(AssignPricingReport {
        detected_coverage: model.coverage,
        cg_iters: cg.iters,
        best_cert_lb_q: cg.best_lb_q,
        best_cert_min_dual: state.best_cert_min,
        stage,
        incumbent_min_obj: state.best_inc_min,
        incumbent_sol: state.best_inc_sol,
    })
}
