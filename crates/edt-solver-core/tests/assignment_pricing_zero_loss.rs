use edt_solver_core::budget::{Budget, clear_interrupt, request_interrupt};
use edt_solver_core::index::ColIdx;
use edt_solver_core::paranoia::DebugSolution;
use edt_solver_core::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use edt_solver_core::reformulate::Rat128;
use edt_solver_core::search::assign_pricing::{
    AssignPricingConfig, AssignPricingReport, AssignPricingStage, run_assignment_pricing_standalone,
};
use edt_solver_core::search::assign_pricing_detect::{
    AssignmentJob, AssignmentModel, JobSense, MachineType, ModelCoverage,
    detect_assignment_structure,
};
use edt_solver_core::search::assign_pricing_dp::PricedPattern;
use edt_solver_core::search::assign_pricing_master::{
    CgConfig, CgResult, build_master_mip_refs, compute_certified_lb,
    reconstruct_reduced_solution_refs, run_column_generation, seed_initial_columns,
};
use edt_solver_core::search::assign_pricing_zero_loss::{
    CertifiedSnapshot, ZeroLossSelection, ZeroLossSkipReason as Skip, select_zero_loss_patterns,
};
use edt_solver_core::search::heuristics::verify_original_solution;
use edt_solver_core::solve::{SolveConfig, solve_mip};
use edt_solver_core::stats::{LpTelemetry, SolveStatus};
use edt_solver_core::toggles::{Component, SolverToggles};
use edt_solver_core::work::{self, WorkSession};
use std::sync::RwLock;

static INT_LOCK: RwLock<()> = RwLock::new(());
struct IntReset;
impl Drop for IntReset {
    fn drop(&mut self) {
        clear_interrupt();
    }
}

type Q = (i128, i128);
fn r(n: i128, d: i128) -> Rat128 {
    Rat128::new(n, d).unwrap_or(Rat128::ZERO)
}
fn rats(xs: &[Q]) -> Vec<Rat128> {
    xs.iter().map(|&(n, d)| r(n, d)).collect()
}
fn p(jobs: &[usize], n: i128, d: i128) -> PricedPattern {
    ps(jobs, r(n, d), Rat128::ZERO)
}
fn ps(jobs: &[usize], exact_cost: Rat128, reduced_cost: Rat128) -> PricedPattern {
    PricedPattern {
        jobs: jobs.to_vec(),
        exact_cost,
        reduced_cost,
    }
}

struct Case(AssignmentModel);
impl Case {
    fn new(off: Rat128, js: &[JobSense], mults: &[usize]) -> Self {
        let jobs = js
            .iter()
            .enumerate()
            .map(|(i, &sense)| AssignmentJob {
                job_idx: i,
                row_idx: i,
                sense,
            })
            .collect();
        let machine_types = mults
            .iter()
            .enumerate()
            .map(|(type_id, &multiplicity)| MachineType {
                type_id,
                multiplicity,
                min_card: 0,
                max_card: js.len(),
                allowed_jobs: Vec::new(),
                resources: Vec::new(),
                physical_machines: Vec::new(),
            })
            .collect();
        Self(AssignmentModel {
            coverage: ModelCoverage::Complete,
            num_vars: 0,
            num_rows: 0,
            base_min_offset: off,
            fixed_vars: Vec::new(),
            jobs,
            machine_types,
            num_physical_machines: mults.iter().sum(),
        })
    }

    fn sk_raw(&self, pools: &[Vec<PricedPattern>], lb: Q, pi: &[Q], rc: &[Q], exp: Skip) {
        let (pi_q, rc_q) = (rats(pi), rats(rc));
        let snap = CertifiedSnapshot {
            lb_q: r(lb.0, lb.1),
            pi: &pi_q,
            rc_stars: &rc_q,
        };
        assert_eq!(
            select_zero_loss_patterns(&self.0, pools, snap),
            ZeroLossSelection::Skipped(exp)
        );
    }

    fn sk(&self, pools: &[Vec<PricedPattern>], pi: &[Q], rc: &[Q], exp: Skip) {
        let (pi_q, rc_q) = (rats(pi), rats(rc));
        let lb_q = compute_certified_lb(&self.0, &pi_q, &rc_q).unwrap_or(Rat128::ZERO);
        self.sk_raw(pools, (lb_q.num(), lb_q.den()), pi, rc, exp);
    }

    fn ok(&self, pools: &[Vec<PricedPattern>], pi: &[Q], rc: &[Q], exp: (usize, usize)) {
        let (pi_q, rc_q) = (rats(pi), rats(rc));
        let lb_q = compute_certified_lb(&self.0, &pi_q, &rc_q).unwrap_or(Rat128::ZERO);
        let snap = CertifiedSnapshot {
            lb_q,
            pi: &pi_q,
            rc_stars: &rc_q,
        };
        let s = select_zero_loss_patterns(&self.0, pools, snap);
        assert!(
            matches!(s, ZeroLossSelection::Ready { retained, total, .. } if (retained, total) == exp),
            "expected Ready{exp:?}, got {s:?}"
        );
    }
}

fn mk_mip(
    name: &str,
    d: &[&[f64]],
    w: &[&[f64]],
    cap: f64,
    pen: f64,
    js: RowSense,
    min_c: usize,
) -> MipProblem {
    let (nm, nj) = (d.len(), d[0].len());
    let mut vars = Vec::with_capacity(nm * nj + nm);
    for (m, row) in d.iter().enumerate() {
        for (j, &obj) in row.iter().enumerate() {
            vars.push(Variable {
                name: format!("x_{m}_{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj,
            });
        }
    }
    for m in 0..nm {
        vars.push(Variable {
            name: format!("s_{m}"),
            var_type: VarType::Continuous,
            lb: 0.0,
            ub: f64::INFINITY,
            obj: pen,
        });
    }
    let rhs = if js == RowSense::Ge {
        f64::INFINITY
    } else {
        1.0
    };
    let mut rows: Vec<ConstraintRow> = (0..nj)
        .map(|j| ConstraintRow {
            name: format!("job_{j}"),
            sense: js,
            lhs: 1.0,
            rhs,
            cols: (0..nm).map(|m| ColIdx((m * nj + j) as u32)).collect(),
            vals: vec![1.0; nm],
        })
        .collect();
    for (m, wm) in w.iter().enumerate().take(nm) {
        let card: Vec<ColIdx> = (0..nj).map(|j| ColIdx((m * nj + j) as u32)).collect();
        let (mut cols, mut vals) = (card.clone(), wm.to_vec());
        cols.push(ColIdx((nm * nj + m) as u32));
        vals.push(-1.0);
        rows.push(ConstraintRow {
            name: format!("ov_{m}"),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: cap,
            cols,
            vals,
        });
        if min_c > 0 {
            rows.push(ConstraintRow {
                name: format!("card_{m}"),
                sense: RowSense::Ge,
                lhs: min_c as f64,
                rhs: f64::INFINITY,
                cols: card,
                vals: vec![1.0; nj],
            });
        }
    }
    MipProblem::new(
        name.into(),
        "obj".into(),
        ObjSense::Minimize,
        0.0,
        vars,
        rows,
    )
}

fn run_cg(m: &AssignmentModel, inc: Option<&[f64]>, cfg: &AssignPricingConfig) -> CgResult {
    let (mut li, mut lt) = (0u64, LpTelemetry::default());
    let cc = CgConfig {
        max_iters: cfg.max_cg_iters,
        max_pool_cols: cfg.max_pool_cols,
        top_k_per_type: 3,
        work_cap: cfg.cg_work_cap,
        seed: 42,
        pricing_limits: cfg.pricing_limits,
    };
    run_column_generation(
        m,
        seed_initial_columns(m, inc),
        cc,
        Budget::unbounded(),
        &mut li,
        &mut lt,
        |_| false,
    )
}

fn run_sa(
    prob: &MipProblem,
    inc: Option<(f64, &[f64])>,
    cfg: &AssignPricingConfig,
    b: Budget,
    lim: Option<u64>,
) -> (u64, bool, Option<AssignPricingReport>) {
    let _s = WorkSession::new(lim);
    let owned = inc.map(|(v, s)| (v, s.to_vec()));
    let rep = run_assignment_pricing_standalone(prob, owned, cfg, b, 42);
    (work::current(), b.is_stopped(), rep)
}

fn check_paranoia(prob: &MipProblem, exp_opt: Option<f64>) {
    let mut off = SolverToggles::default();
    off.disable(Component::AssignmentPricing);
    let base = SolveConfig {
        deterministic: true,
        seed: 42,
        ..SolveConfig::default()
    };
    let r_out = solve_mip(
        prob,
        &SolveConfig {
            toggles: off,
            ..base.clone()
        },
    );
    assert_eq!(r_out.stats.status, SolveStatus::Optimal);
    let dbg = r_out
        .solution
        .as_ref()
        .map(|s| DebugSolution::new(s.values.clone(), 1e-6));
    let a_out = solve_mip(
        prob,
        &SolveConfig {
            debug_solution: dbg,
            ..base
        },
    );
    assert_eq!(a_out.stats.status, SolveStatus::Optimal);
    let (pr, pa) = (
        r_out.stats.primal_bound.unwrap_or(f64::NAN),
        a_out.stats.primal_bound.unwrap_or(f64::NAN),
    );
    assert!((pr - pa).abs() < 1e-6, "ref={pr} ap={pa}");
    if let Some(opt) = exp_opt {
        assert!((pa - opt).abs() < 1e-6, "got {pa}, expected {opt}");
    }
}

#[test]
fn validation_guards_cover_coverage_dims_duals_snapshot_and_overflow() {
    let eq2 = [JobSense::Eq; 2];
    let pools = vec![vec![p(&[0, 1], 3, 1), p(&[0], 5, 1)]];
    let (pi, rc) = ([(1, 1), (2, 1)], [(0, 1)]);

    let mut partial = Case::new(Rat128::ZERO, &eq2, &[1]);
    partial.0.coverage = ModelCoverage::Partial;
    partial.sk_raw(&pools, (3, 1), &pi, &rc, Skip::IncompleteCoverage);

    let c = Case::new(Rat128::ZERO, &eq2, &[1]);
    c.sk_raw(&pools, (3, 1), &pi[..1], &rc, Skip::DimensionMismatch);
    c.sk_raw(&pools, (3, 1), &pi, &[], Skip::DimensionMismatch);
    c.sk_raw(&pools, (4, 1), &pi, &rc, Skip::SnapshotInconsistent);
    c.sk(&[], &pi, &rc, Skip::DimensionMismatch);
    let oob = vec![vec![p(&[0, 9], 3, 1), p(&[0, 1], 3, 1)]];
    c.sk(&oob, &pi, &rc, Skip::DimensionMismatch);

    let c_ge = Case::new(Rat128::ZERO, &[JobSense::Ge, JobSense::Eq], &[1]);
    c_ge.sk_raw(
        &pools,
        (3, 2),
        &[(-1, 2), (2, 1)],
        &rc,
        Skip::InvalidDualSign,
    );

    let ov_lb = Case::new(Rat128::from_i128(i128::MAX), &eq2, &[1]);
    ov_lb.sk_raw(&pools, (3, 1), &pi, &rc, Skip::ArithmeticFailure);

    let ov_rc = vec![vec![p(&[0], i128::MAX, 1), p(&[0, 1], 0, 1)]];
    c.sk(
        &ov_rc,
        &[(-1, 1), (0, 1)],
        &[(0, 1)],
        Skip::ArithmeticFailure,
    );

    let ov_loss = vec![vec![p(&[], i128::MAX - 1, 1), p(&[0, 1], -10, 1)]];
    c.sk(
        &ov_loss,
        &[(0, 1), (0, 1)],
        &[(-10, 1)],
        Skip::ArithmeticFailure,
    );

    let big = i128::MAX - 10;
    let c_ov_t = Case::new(Rat128::from_i128(-big), &eq2, &[2]);
    let hi = vec![vec![p(&[0], big, 1), p(&[1], 20, 1), p(&[1], 25, 1)]];
    c_ov_t.sk(
        &hi,
        &[(big, 1), (20, 1)],
        &[(0, 1)],
        Skip::ArithmeticFailure,
    );
}

#[test]
fn stale_rc_ignored_and_loss_coverage_shrinkage_reasons_enforced() {
    let c = Case::new(Rat128::ZERO, &[JobSense::Eq; 2], &[1, 1]);
    let (pi, rc) = ([(2, 1), (3, 1)], [(1, 1), (0, 1)]);

    let stale = vec![
        vec![ps(&[0], r(3, 1), r(999, 1)), ps(&[0], r(4, 1), r(-999, 1))],
        vec![ps(&[1], r(3, 1), r(777, 1))],
    ];
    c.ok(&stale, &pi, &rc, (2, 3));

    let neg = vec![
        vec![ps(&[0], r(2, 1), r(50, 1)), p(&[0], 4, 1)],
        vec![p(&[1], 3, 1)],
    ];
    let empty = vec![vec![p(&[0], 4, 1)], vec![p(&[1], 3, 1)]];
    let same = vec![vec![p(&[0], 3, 1)], vec![p(&[1], 3, 1)]];
    let uncov = vec![vec![p(&[0], 3, 1), p(&[1], 9, 1)], vec![p(&[0], 2, 1)]];
    c.sk(&neg, &pi, &rc, Skip::NegativeLoss);
    c.sk(&empty, &pi, &rc, Skip::EmptyMachineType);
    c.sk(&same, &pi, &rc, Skip::NoShrinkage);
    c.sk(&uncov, &pi, &rc, Skip::UncoveredJob);
}

#[test]
fn shifted_offset_general_cost_lattice_ge_bypass_and_multiplicity() {
    let eq2 = [JobSense::Eq; 2];
    let shift = Case::new(r(1, 3), &eq2, &[1]);
    let p_ok = vec![vec![p(&[0, 1], 3, 1), p(&[0], 4, 1)]];
    shift.ok(&p_ok, &[(1, 1), (2, 1)], &[(0, 1)], (1, 2));

    let p_frac = vec![vec![p(&[0], 1, 1), p(&[1], 1, 1), p(&[0, 1], 4, 1)]];
    shift.sk(
        &p_frac,
        &[(3, 2), (3, 2)],
        &[(-1, 2)],
        Skip::InfeasibleCostLattice,
    );

    let half = Case::new(r(1, 2), &eq2, &[1]);
    assert_eq!(
        compute_certified_lb(&half.0, &rats(&[(1, 2), (1, 2)]), &rats(&[(1, 2)])),
        Some(r(2, 1))
    );
    half.sk(
        &p_frac,
        &[(1, 2), (1, 2)],
        &[(1, 2)],
        Skip::InfeasibleCostLattice,
    );

    let even = Case::new(Rat128::ZERO, &[JobSense::Eq; 3], &[1]);
    let p_even = vec![vec![
        p(&[0], 2, 1),
        p(&[1], 2, 1),
        p(&[0, 2], 4, 1),
        p(&[0, 1], 6, 1),
    ]];
    even.sk(
        &p_even,
        &[(1, 1), (1, 1), (2, 1)],
        &[(1, 1)],
        Skip::InfeasibleCostLattice,
    );
    even.ok(&p_even, &[(2, 1), (2, 1), (2, 1)], &[(0, 1)], (3, 4));

    let p_half = vec![vec![p(&[0], 1, 2), p(&[1], 3, 2), p(&[0, 1], 5, 1)]];
    let (m3, m2) = (
        Case::new(Rat128::ZERO, &eq2, &[3]),
        Case::new(Rat128::ZERO, &eq2, &[2]),
    );
    m3.sk(
        &p_half,
        &[(1, 4), (5, 4)],
        &[(1, 4)],
        Skip::InfeasibleCostLattice,
    );
    m2.ok(&p_half, &[(1, 4), (5, 4)], &[(1, 4)], (2, 3));

    let ge = Case::new(Rat128::ZERO, &[JobSense::Ge, JobSense::Eq], &[1]);
    let p_ge = vec![vec![p(&[0], 1, 1), p(&[1], 2, 1), p(&[0, 1], 9, 1)]];
    assert_eq!(
        compute_certified_lb(&ge.0, &rats(&[(1, 2), (3, 2)]), &rats(&[(1, 2)])),
        Some(r(5, 2))
    );
    ge.ok(&p_ge, &[(1, 2), (3, 2)], &[(1, 2)], (2, 3));

    let (a, b, c) = (
        1_000_000_000_000_037,
        1_000_000_000_000_091,
        1_000_000_000_000_159,
    );
    let lcm = Case::new(Rat128::ZERO, &[JobSense::Eq; 6], &[1]);
    let pi_lcm = [(1, a), (-1, a), (1, b), (-1, b), (1, c), (-1, c)];
    let mut p_lcm = vec![p(&[], 0, 1), p(&[0], 2, 1)];
    for (j, &(n, d)) in pi_lcm.iter().enumerate() {
        p_lcm.push(p(&[j], n, d));
    }
    lcm.ok(&[p_lcm], &pi_lcm, &[(0, 1)], (7, 8));
}

#[test]
fn positive_closure_via_zero_loss_master_root_standalone_and_ge() {
    let _g = INT_LOCK
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let wts = [4.0, 4.0, 4.0, 1.0, 1.0, 1.0];
    let prob = mk_mip(
        "zero_gap_shrink",
        &[&dir, &dir, &dir],
        &[&wts, &wts, &wts],
        5.0,
        10.0,
        RowSense::Eq,
        2,
    );
    let model_opt = detect_assignment_structure(&prob);
    assert!(model_opt.is_some());
    let cfg = AssignPricingConfig::default();
    if let Some(model) = model_opt {
        assert_eq!(
            (model.coverage, model.machine_types[0].multiplicity),
            (ModelCoverage::Complete, 3)
        );
        let cg = run_cg(&model, None, &cfg);
        assert!(cg.best_lb_q.is_some() && cg.best_pi.is_some() && cg.best_rc_stars.is_some());
        if let (Some(lb_q), Some(pi), Some(rc_stars)) = (
            cg.best_lb_q,
            cg.best_pi.as_deref(),
            cg.best_rc_stars.as_deref(),
        ) {
            let sel = select_zero_loss_patterns(
                &model,
                cg.pool.patterns_by_type(),
                CertifiedSnapshot { lb_q, pi, rc_stars },
            );
            assert!(
                matches!(sel, ZeroLossSelection::Ready { retained, total, .. } if retained > 0 && retained < total)
            );
            if let ZeroLossSelection::Ready { pools, .. } = &sel {
                let _sess = WorkSession::new(None);
                let mip = build_master_mip_refs(&model, pools, "test_narrow");
                assert!(work::current() > 0 && mip.num_vars() < cg.pool.total_cols());
                let w0 = work::current();
                assert!(
                    reconstruct_reduced_solution_refs(&model, pools, &[]).is_none()
                        && work::current() > w0
                );
            }
        }
    }

    let (_, _, rep) = run_sa(&prob, None, &cfg, Budget::unbounded(), None);
    assert_eq!(
        rep.as_ref().map(|x| x.stage),
        Some(AssignPricingStage::ClosedAtStep5)
    );
    if let Some(rep) = rep {
        assert!((rep.incumbent_min_obj.unwrap_or(0.0) - 21.0).abs() < 1e-6);
        assert!((rep.best_cert_min_dual.unwrap_or(0.0) - 21.0).abs() < 1e-6);
        let ver = rep
            .incumbent_sol
            .as_deref()
            .and_then(|sol| verify_original_solution(&prob, sol));
        assert!(ver.is_some_and(|obj| (obj - 21.0).abs() < 1e-6));
    }
    check_paranoia(&prob, Some(21.0));

    let gw = [4.0, 3.0, 3.0, 2.0, 2.0];
    let ge_prob = mk_mip(
        "ge_5j_2m",
        &[&[1.0, 2.0, 1.0, 3.0, 2.0], &[2.0, 3.0, 2.0, 4.0, 3.0]],
        &[&gw, &gw],
        6.0,
        2.0,
        RowSense::Ge,
        1,
    );
    check_paranoia(&ge_prob, None);
}

#[test]
fn infeasible_narrow_master_falls_back_and_budget_or_interrupt_blocks_second_child() {
    let _lock = INT_LOCK
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let prob = mk_mip(
        "infeas_narrow_6j_3m",
        &[
            &[2.0, 5.0, 5.0, 3.0, 4.0, 1.0],
            &[2.0, 8.0, 3.0, 2.0, 7.0, 6.0],
            &[4.0, 8.0, 3.0, 5.0, 0.0, 3.0],
        ],
        &[
            &[5.0, 2.0, 5.0, 2.0, 4.0, 4.0],
            &[3.0, 2.0, 2.0, 3.0, 4.0, 2.0],
            &[3.0, 2.0, 5.0, 4.0, 5.0, 4.0],
        ],
        5.5,
        10.0,
        RowSense::Eq,
        1,
    );
    let cfg = AssignPricingConfig::default();
    let mut subopt = vec![0.0; prob.num_vars()];
    for idx in [0, 1, 2, 3, 10, 17] {
        subopt[idx] = 1.0;
    }
    subopt[18] = 8.5;
    let sub_obj = verify_original_solution(&prob, &subopt).unwrap_or(f64::NAN);
    assert!((sub_obj - 110.0).abs() < 1e-6);
    let inc = Some((sub_obj, subopt.as_slice()));

    let (_, _, full) = run_sa(&prob, inc, &cfg, Budget::unbounded(), None);
    assert!(
        matches!(full.as_ref().map(|x| x.stage), Some(AssignPricingStage::ClosedAtStep6 { residual_patterns }) if residual_patterns > 0)
    );
    if let Some(rep) = full {
        assert!((rep.incumbent_min_obj.unwrap_or(0.0) - 33.0).abs() < 1e-6);
        assert!((rep.best_cert_min_dual.unwrap_or(0.0) - 33.0).abs() < 1e-6);
    }
    check_paranoia(&prob, Some(33.0));

    let tight_cfg = AssignPricingConfig {
        rmp_work_cap: 500,
        max_residual_patterns: 0,
        ..cfg
    };
    let (tight_w, _, tight_r) = run_sa(&prob, inc, &tight_cfg, Budget::unbounded(), None);
    assert!(
        matches!(
            tight_r.map(|x| x.stage),
            Some(AssignPricingStage::ResidualIncomplete { .. })
        ) && tight_w < 30_000
    );

    let cg_work = {
        let _s = WorkSession::new(None);
        if let Some(m) = detect_assignment_structure(&prob) {
            let _ = run_cg(&m, Some(&subopt), &cfg);
        }
        work::current()
    };
    let lim = cg_work + 500;
    let det_b = Budget::deterministic(None, None).with_work_limit(Some(lim));
    let (lim_w, lim_stopped, lim_r) = run_sa(&prob, inc, &cfg, det_b, Some(lim));
    assert!(lim_stopped && lim_w >= lim && lim_w < 30_000);
    assert_eq!(
        lim_r.map(|x| x.stage),
        Some(AssignPricingStage::HandedOffToSearch)
    );

    clear_interrupt();
    let _reset = IntReset;
    request_interrupt();
    let (int_w, int_stopped, int_r) = run_sa(&prob, inc, &cfg, Budget::unbounded(), None);
    assert!(int_stopped && int_w > 0 && int_w < 1_000);
    assert_eq!(
        int_r.map(|x| x.stage),
        Some(AssignPricingStage::HandedOffToSearch)
    );
}
