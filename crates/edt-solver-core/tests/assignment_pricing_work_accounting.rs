use edt_solver_core::budget::{Budget, clear_interrupt, request_interrupt};
use edt_solver_core::index::ColIdx;
use edt_solver_core::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use edt_solver_core::reformulate::Rat128;
use edt_solver_core::search::assign_pricing::{
    AssignPricingConfig, AssignPricingStage, run_assignment_pricing_standalone,
};
use edt_solver_core::search::assign_pricing_detect::{
    AssignmentModel, ModelCoverage, detect_assignment_structure,
};
use edt_solver_core::search::assign_pricing_dp::enumerate_residual_patterns;
use edt_solver_core::search::assign_pricing_master::{
    CgConfig, CgResult, MasterSolveCfg, build_master_mip, reconstruct_reduced_solution,
    run_column_generation, seed_initial_columns, solve_master_mip,
};
use edt_solver_core::search::assign_pricing_zero_loss::{
    CertifiedSnapshot, ZeroLossSelection, select_zero_loss_patterns,
};
use edt_solver_core::search::assign_pricing_zero_loss_search::{
    DEFAULT_ZERO_LOSS_MAX_VISITS, ZeroLossSearchCfg, ZeroLossSearchResult,
    search_zero_loss_compressed,
};
use edt_solver_core::search::heuristics::verify_original_solution;
use edt_solver_core::solve::{SolveConfig, solve_mip};
use edt_solver_core::stats::{LpTelemetry, SolveStatus};
use edt_solver_core::toggles::{Component, SolverToggles};
use edt_solver_core::work::{self, WorkSession};
use std::sync::{RwLock, RwLockReadGuard};

static INTERRUPT_LOCK: RwLock<()> = RwLock::new(());

fn shared_interrupt_guard() -> RwLockReadGuard<'static, ()> {
    INTERRUPT_LOCK
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

struct InterruptGuard;

impl Drop for InterruptGuard {
    fn drop(&mut self) {
        clear_interrupt();
    }
}

fn master_cfg(
    work_limit: Option<u64>,
    node_limit: Option<u64>,
    seed: u64,
    cutoff: Option<f64>,
) -> MasterSolveCfg {
    MasterSolveCfg {
        time_limit_s: 30.0,
        work_limit,
        node_limit,
        lp_iter_limit: None,
        deterministic: true,
        seed,
        toggles: SolverToggles::default(),
        initial_primal_cutoff: cutoff,
    }
}

fn default_master_cfg() -> MasterSolveCfg {
    master_cfg(None, None, 42, None)
}

fn bin_var(name: String, obj: f64) -> Variable {
    let (var_type, lb, ub) = (VarType::Binary, 0.0, 1.0);
    Variable {
        name,
        var_type,
        lb,
        ub,
        obj,
    }
}

fn mk_row(
    name: String,
    sense: RowSense,
    lhs: f64,
    rhs: f64,
    cols: Vec<ColIdx>,
    vals: Vec<f64>,
) -> ConstraintRow {
    ConstraintRow {
        name,
        sense,
        lhs,
        rhs,
        cols,
        vals,
    }
}

fn build_fractional_gap_assignment_mip() -> MipProblem {
    let (n_jobs, n_mach) = (6usize, 3usize);
    let weights = [
        [5.0, 2.0, 5.0, 2.0, 4.0, 4.0],
        [3.0, 2.0, 2.0, 3.0, 4.0, 2.0],
        [3.0, 2.0, 5.0, 4.0, 5.0, 4.0],
    ];
    let direct = [
        [2.0, 5.0, 5.0, 3.0, 4.0, 1.0],
        [2.0, 8.0, 3.0, 2.0, 7.0, 6.0],
        [4.0, 8.0, 3.0, 5.0, 0.0, 3.0],
    ];
    let mut vars: Vec<Variable> = direct
        .iter()
        .enumerate()
        .flat_map(|(m, r)| {
            r.iter()
                .enumerate()
                .map(move |(j, &c)| bin_var(format!("x_{m}_{j}"), c))
        })
        .collect();
    for m in 0..n_mach {
        vars.push(Variable {
            name: format!("s_{m}"),
            var_type: VarType::Continuous,
            lb: 0.0,
            ub: f64::INFINITY,
            obj: 10.0,
        });
    }
    let mut rows = Vec::new();
    for j in 0..n_jobs {
        let cols: Vec<u32> = (0..n_mach).map(|m| (m * n_jobs + j) as u32).collect();
        rows.push(unit_row(&format!("job_{j}"), RowSense::Eq, 1.0, 1.0, &cols));
    }
    for (m, w_row) in weights.iter().enumerate() {
        let card: Vec<u32> = (0..n_jobs).map(|j| (m * n_jobs + j) as u32).collect();
        let mut cols: Vec<ColIdx> = card.iter().copied().map(ColIdx).collect();
        let mut vals = w_row.to_vec();
        cols.push(ColIdx((n_mach * n_jobs + m) as u32));
        vals.push(-1.0);
        rows.push(mk_row(
            format!("ov_{m}"),
            RowSense::Le,
            f64::NEG_INFINITY,
            5.5,
            cols,
            vals,
        ));
        rows.push(unit_row(
            &format!("card_{m}"),
            RowSense::Ge,
            1.0,
            f64::INFINITY,
            &card,
        ));
    }
    MipProblem::new(
        "gap_assign_6j_3m".into(),
        "obj".into(),
        ObjSense::Minimize,
        0.0,
        vars,
        rows,
    )
}

fn suboptimal_incumbent_for_gap_mip(prob: &MipProblem) -> (f64, Vec<f64>) {
    let mut sol = vec![0.0; prob.num_vars()];
    for idx in [0, 1, 2, 3, 10, 17] {
        sol[idx] = 1.0;
    }
    sol[18] = 8.5;
    let obj = verify_original_solution(prob, &sol).unwrap_or(f64::NAN);
    assert!((obj - 110.0).abs() < 1e-6, "unexpected subopt obj {obj}");
    (obj, sol)
}

fn measure_work<T>(f: impl FnOnce() -> T) -> (u64, T) {
    let _sess = WorkSession::new(None);
    let out = f();
    (work::current(), out)
}

fn run_case_a_cg(
    model: &AssignmentModel,
    subopt: &[f64],
    cfg: &AssignPricingConfig,
) -> (u64, CgResult) {
    measure_work(|| {
        let init_pool = seed_initial_columns(model, Some(subopt));
        let (mut lp_iters, mut lp_tel) = (0u64, LpTelemetry::default());
        run_column_generation(
            model,
            init_pool,
            CgConfig {
                max_iters: cfg.max_cg_iters,
                max_pool_cols: cfg.max_pool_cols,
                top_k_per_type: 3,
                work_cap: cfg.cg_work_cap,
                seed: 42,
                pricing_limits: cfg.pricing_limits,
            },
            Budget::unbounded(),
            &mut lp_iters,
            &mut lp_tel,
            |_| false,
        )
    })
}

fn build_case_a_rmp_mip() -> MipProblem {
    let prob = build_fractional_gap_assignment_mip();
    let model = detect_assignment_structure(&prob);
    assert!(model.is_some());
    let (_, subopt) = suboptimal_incumbent_for_gap_mip(&prob);
    model.map_or_else(build_infeasible_master_mip, |m| {
        let (_, cg) = run_case_a_cg(&m, &subopt, &AssignPricingConfig::default());
        build_master_mip(&m, cg.pool.patterns_by_type(), "case_a_rmp")
    })
}

fn build_nontrivial_knapsack_master() -> MipProblem {
    let n = 18usize;
    let vars = (0..n)
        .map(|i| bin_var(format!("y_{i}"), -(((i * 7) % 13 + 3) as f64)))
        .collect();
    let all: Vec<ColIdx> = (0..n).map(|i| ColIdx(i as u32)).collect();
    let rows = vec![
        mk_row(
            "cap0".into(),
            RowSense::Le,
            f64::NEG_INFINITY,
            23.0,
            all.clone(),
            (0..n).map(|i| ((i * 5) % 9 + 2) as f64).collect(),
        ),
        mk_row(
            "cap1".into(),
            RowSense::Le,
            f64::NEG_INFINITY,
            21.0,
            all.clone(),
            (0..n).map(|i| ((i * 3) % 8 + 2) as f64).collect(),
        ),
        mk_row("parity".into(), RowSense::Eq, 5.0, 5.0, all, vec![1.0; n]),
    ];
    MipProblem::new(
        "nontrivial_master".into(),
        "obj".into(),
        ObjSense::Minimize,
        0.0,
        vars,
        rows,
    )
}

fn unit_row(name: &str, sense: RowSense, lhs: f64, rhs: f64, cols: &[u32]) -> ConstraintRow {
    let cs = cols.iter().copied().map(ColIdx).collect();
    mk_row(name.into(), sense, lhs, rhs, cs, vec![1.0; cols.len()])
}

fn build_infeasible_master_mip() -> MipProblem {
    let vars = (0..4i32)
        .map(|i| bin_var(format!("z_{i}"), f64::from(i + 1)))
        .collect();
    let rows = vec![
        unit_row("r1", RowSense::Eq, 1.0, 1.0, &[0, 1, 2]),
        unit_row("r2", RowSense::Eq, 1.0, 1.0, &[1, 2, 3]),
        unit_row("r3", RowSense::Ge, 3.0, f64::INFINITY, &[0, 1, 2, 3]),
    ];
    MipProblem::new(
        "infeasible_master".into(),
        "obj".into(),
        ObjSense::Minimize,
        0.0,
        vars,
        rows,
    )
}

#[derive(Default)]
struct CaseAStageWork {
    detect: u64,
    cg: u64,
    rmp: u64,
    resid_enum: u64,
    resid_master: u64,
}

fn measure_case_a_stage_work(
    prob: &MipProblem,
    subopt_obj: f64,
    subopt: &[f64],
    cfg: &AssignPricingConfig,
) -> CaseAStageWork {
    let (detect, model_opt) = measure_work(|| detect_assignment_structure(prob));
    assert!(model_opt.is_some());
    let Some(model) = model_opt else {
        return CaseAStageWork::default();
    };
    assert_eq!(model.coverage, ModelCoverage::Complete);

    let (cg, cg_res) = run_case_a_cg(&model, subopt, cfg);
    let cert = (
        cg_res.best_lb_q,
        cg_res.best_pi.as_deref(),
        cg_res.best_rc_stars.as_deref(),
    );
    assert!(cert.0.is_some() && cert.1.is_some() && cert.2.is_some());
    let (Some(lb_q), Some(pi), Some(rc_stars)) = cert else {
        return CaseAStageWork::default();
    };
    let (rmp, rmp_out) = measure_work(|| {
        let sel = select_zero_loss_patterns(
            &model,
            cg_res.pool.patterns_by_type(),
            CertifiedSnapshot { lb_q, pi, rc_stars },
        );
        if let ZeroLossSelection::Ready { pools, .. } = sel {
            let zcfg = ZeroLossSearchCfg {
                work_cap: cfg.rmp_work_cap / 2,
                max_visits: DEFAULT_ZERO_LOSS_MAX_VISITS,
            };
            let zres = search_zero_loss_compressed(&model, &pools, pi, zcfg, Budget::unbounded());
            assert_eq!(zres, ZeroLossSearchResult::ProvenInfeasible);
        }
        let rmp_mip = build_master_mip(&model, cg_res.pool.patterns_by_type(), "standalone_rmp");
        let out = solve_master_mip(
            &rmp_mip,
            &master_cfg(Some(cfg.rmp_work_cap), Some(2_000), 43, Some(subopt_obj)),
        );
        if let Some(sol) = &out.solution {
            let _ =
                reconstruct_reduced_solution(&model, cg_res.pool.patterns_by_type(), &sol.values);
        }
        out
    });
    assert!(rmp_out.stats.work_units > 0);
    let rmp_inc = rmp_out.stats.primal_bound.unwrap_or(subopt_obj);
    let ub_num = ((rmp_inc + 1e-6 * (1.0 + rmp_inc.abs())) * 1e6).ceil() as i128;
    let gap = Rat128::new(ub_num, 1_000_000)
        .unwrap_or(Rat128::ZERO)
        .checked_sub(lb_q)
        .unwrap_or(Rat128::ZERO);
    let (resid_enum, res_pools) = measure_work(|| {
        let mut pools = Vec::with_capacity(model.machine_types.len());
        let mut total = 0usize;
        for (tid, mt) in model.machine_types.iter().enumerate() {
            let cap = cfg.max_residual_patterns.saturating_sub(total);
            let res =
                enumerate_residual_patterns(mt, pi, rc_stars[tid], gap, cap, cfg.pricing_limits);
            assert!(res.is_complete());
            let pats = res.into_patterns();
            total += pats.len();
            pools.push(pats);
        }
        pools
    });
    let (resid_master, res_out) = measure_work(|| {
        let res_mip = build_master_mip(&model, &res_pools, "standalone_res");
        let out = solve_master_mip(
            &res_mip,
            &master_cfg(Some(cfg.residual_work_cap), Some(10_000), 44, None),
        );
        if let Some(sol) = &out.solution {
            let _ = reconstruct_reduced_solution(&model, &res_pools, &sol.values);
        }
        out
    });
    assert!(res_out.stats.work_units > 0);
    CaseAStageWork {
        detect,
        cg,
        rmp,
        resid_enum,
        resid_master,
    }
}

#[test]
fn small_master_mip_charges_parent_counter_exactly_once() {
    let _no_interrupt = shared_interrupt_guard();
    let mip = build_case_a_rmp_mip();
    assert_child_work_charged(&mip, &default_master_cfg(), SolveStatus::Optimal);
}

#[test]
fn end_to_end_case_a_charges_both_masters_to_parent_and_heur_telemetry() {
    let _no_interrupt = shared_interrupt_guard();
    let prob = build_fractional_gap_assignment_mip();
    let cfg = AssignPricingConfig::default();
    let (subopt_obj, subopt) = suboptimal_incumbent_for_gap_mip(&prob);
    let w = measure_case_a_stage_work(&prob, subopt_obj, &subopt, &cfg);

    let (standalone_work, rep_opt) = measure_work(|| {
        run_assignment_pricing_standalone(
            &prob,
            Some((subopt_obj, subopt)),
            &cfg,
            Budget::unbounded(),
            42,
        )
    });
    assert!(rep_opt.is_some());
    if let Some(rep) = rep_opt {
        assert!(matches!(
            rep.stage,
            AssignPricingStage::ClosedAtStep6 { residual_patterns } if residual_patterns > 0
        ));
    }
    assert_eq!(
        standalone_work,
        w.detect + w.cg + w.rmp + w.resid_enum + w.resid_master,
        "standalone work ({standalone_work}) must equal detect ({}) + CG ({}) + RMP ({}) + enum ({}) + residual master ({})",
        w.detect,
        w.cg,
        w.rmp,
        w.resid_enum,
        w.resid_master
    );

    let full = solve_mip(
        &prob,
        &SolveConfig {
            deterministic: true,
            seed: 42,
            ..SolveConfig::default()
        },
    );
    assert_eq!(full.stats.status, SolveStatus::Optimal);
    assert!((full.stats.primal_bound.unwrap_or(99.0) - 33.0).abs() < 1e-6);
    let ap_rec = full
        .stats
        .telemetry
        .heur_calls
        .iter()
        .find(|r| r.component == Component::AssignmentPricing.as_str());
    assert!(ap_rec.is_some());
    if let Some(rec) = ap_rec {
        let non_master_work = w.detect + w.cg + w.resid_enum;
        assert!(
            rec.work_used > non_master_work + w.resid_master + 30_000,
            "assignment_pricing heur work_used ({}) must include child master solves well above non-master work ({non_master_work})",
            rec.work_used,
        );
        assert!(full.stats.work_units >= rec.work_before + rec.work_used);
    }
}

#[test]
fn sequential_nested_master_solves_accumulate_and_recompute_allowance() {
    let _no_interrupt = shared_interrupt_guard();
    let mip1 = build_case_a_rmp_mip();
    let mip2 = build_nontrivial_knapsack_master();
    let total_limit = 5_000_000u64;

    let _sess = WorkSession::new(Some(total_limit));
    let out1 = solve_master_mip(
        &mip1,
        &MasterSolveCfg {
            work_limit: Some(total_limit),
            ..default_master_cfg()
        },
    );
    let w1 = out1.stats.work_units;
    assert_eq!(out1.stats.status, SolveStatus::Optimal);
    assert!(w1 > 0);
    assert_eq!(work::current(), w1);

    let rem = total_limit.saturating_sub(work::current());
    assert!(rem > 0 && rem < total_limit);

    let out2 = solve_master_mip(
        &mip2,
        &MasterSolveCfg {
            work_limit: Some(rem),
            ..default_master_cfg()
        },
    );
    let w2 = out2.stats.work_units;
    assert!(w2 > 0);
    assert_eq!(work::current(), w1 + w2);
    assert_eq!(work::stop_at(), total_limit);
}

fn assert_child_work_charged(mip: &MipProblem, cfg: &MasterSolveCfg, expected: SolveStatus) {
    let _sess = WorkSession::new(None);
    let before = work::current();
    let out = solve_master_mip(mip, cfg);
    assert_eq!(out.stats.status, expected);
    assert!(out.stats.work_units > 0);
    assert_eq!(work::current() - before, out.stats.work_units);
}

#[test]
fn unsuccessful_master_children_still_charge_parent_counter() {
    let _no_interrupt = shared_interrupt_guard();
    let infeas_mip = build_infeasible_master_mip();
    let hard_mip = build_nontrivial_knapsack_master();
    assert_child_work_charged(&infeas_mip, &default_master_cfg(), SolveStatus::Infeasible);
    assert_child_work_charged(
        &hard_mip,
        &MasterSolveCfg {
            work_limit: Some(1),
            ..default_master_cfg()
        },
        SolveStatus::WorkLimit,
    );
    assert_child_work_charged(
        &hard_mip,
        &MasterSolveCfg {
            lp_iter_limit: Some(1),
            ..default_master_cfg()
        },
        SolveStatus::IterationLimit,
    );
}

#[test]
fn interrupted_master_child_charges_parent_counter() {
    let _lock = INTERRUPT_LOCK
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    clear_interrupt();
    let _guard = InterruptGuard;

    let mip = build_nontrivial_knapsack_master();
    let _sess = WorkSession::new(None);
    let before = work::current();
    request_interrupt();
    let out = solve_master_mip(&mip, &default_master_cfg());

    assert_eq!(out.stats.status, SolveStatus::Interrupted);
    assert!(out.stats.work_units > 0);
    assert_eq!(work::current() - before, out.stats.work_units);
}

#[test]
fn nonzero_parent_counter_and_global_work_session_semantics_preserved() {
    let _no_interrupt = shared_interrupt_guard();
    let mip = build_case_a_rmp_mip();
    let outer_limit = 2_000_000u64;
    let initial_work = 5_928u64;

    let outer = WorkSession::new(Some(outer_limit));
    work::add(initial_work);
    assert_eq!(work::current(), initial_work);
    assert_eq!(work::stop_at(), outer_limit);

    let out = solve_master_mip(&mip, &default_master_cfg());
    assert!(out.stats.work_units > 0);
    assert_eq!(work::current(), initial_work + out.stats.work_units);
    assert_eq!(work::stop_at(), outer_limit);

    let before_inner = work::current();
    {
        let inner = WorkSession::new(Some(123));
        assert_eq!(work::current(), 0);
        assert_eq!(work::stop_at(), 123);
        work::add(77);
        assert_eq!(inner.elapsed(), 77);
    }
    assert_eq!(work::current(), before_inner);
    assert_eq!(work::stop_at(), outer_limit);
    assert_eq!(outer.elapsed(), before_inner);
}

fn check_standalone_stops_before_step6(
    prob: &MipProblem,
    inc: (f64, Vec<f64>),
    cfg: &AssignPricingConfig,
    budget: Budget,
    tight_limit: u64,
) {
    let _sess = WorkSession::new(Some(tight_limit));
    let rep_opt = run_assignment_pricing_standalone(prob, Some(inc), cfg, budget, 42);
    assert!(rep_opt.is_some());
    assert!(
        budget.is_stopped(),
        "parent budget must be stopped after Step 5 exhausts work allowance (work={}, limit={tight_limit})",
        work::current()
    );
    if let Some(rep) = rep_opt {
        assert!(
            !matches!(rep.stage, AssignPricingStage::ClosedAtStep6 { .. }),
            "Step 6 must not execute after Step 5 exhausted work limit, got {:?}",
            rep.stage
        );
    }
    assert!(work::current() >= tight_limit);
}

#[test]
fn exhausted_budget_after_step5_skips_step6_and_reports_unclamped_work() {
    let _no_interrupt = shared_interrupt_guard();
    let prob = build_fractional_gap_assignment_mip();
    let model = detect_assignment_structure(&prob);
    assert!(model.is_some());
    let cfg = AssignPricingConfig::default();
    let (subopt_obj, subopt) = suboptimal_incumbent_for_gap_mip(&prob);
    let cg_work = model.map_or(0, |m| run_case_a_cg(&m, &subopt, &cfg).0);
    assert!(cg_work > 0);
    let tight_limit = cg_work + 5_000;

    let det_budget = Budget::deterministic(None, None).with_work_limit(Some(tight_limit));
    check_standalone_stops_before_step6(
        &prob,
        (subopt_obj, subopt.clone()),
        &cfg,
        det_budget,
        tight_limit,
    );
    check_standalone_stops_before_step6(
        &prob,
        (subopt_obj, subopt),
        &cfg,
        Budget::unbounded(),
        tight_limit,
    );

    let full_unbounded = solve_mip(
        &prob,
        &SolveConfig {
            deterministic: true,
            seed: 42,
            ..SolveConfig::default()
        },
    );
    let ap_rec = full_unbounded
        .stats
        .telemetry
        .heur_calls
        .iter()
        .find(|r| r.component == Component::AssignmentPricing.as_str());
    assert!(ap_rec.is_some());
    if let Some(rec) = ap_rec {
        let e2e_tight_limit = rec.work_before + cg_work + 5_000;
        let limited = solve_mip(
            &prob,
            &SolveConfig {
                deterministic: true,
                seed: 42,
                work_limit: Some(e2e_tight_limit),
                ..SolveConfig::default()
            },
        );
        assert_eq!(limited.stats.status, SolveStatus::WorkLimit);
        assert!(limited.stats.work_units >= e2e_tight_limit);
    }
}
