use edt_solver_core::budget::Budget;
use edt_solver_core::index::ColIdx;
use edt_solver_core::paranoia::DebugSolution;
use edt_solver_core::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use edt_solver_core::reformulate::Rat128;
use edt_solver_core::search::assign_pricing::{
    AssignPricingConfig, AssignPricingStage, run_assignment_pricing_standalone,
};
use edt_solver_core::search::assign_pricing_detect::{
    JobSense, ModelCoverage, detect_assignment_structure,
};
use edt_solver_core::search::assign_pricing_dp::{PricingLimits, price_machine_type};
use edt_solver_core::search::assign_pricing_master::{compute_certified_lb, rationalize_job_duals};
use edt_solver_core::search::heuristics::verify_original_solution;
use edt_solver_core::solve::{SolveConfig, solve_mip};
use edt_solver_core::stats::SolveStatus;
use edt_solver_core::toggles::{Component, SolverToggles};

fn build_configurable_assign_mip(
    sense: ObjSense,
    obj_scale: f64,
    obj_offset: f64,
    job_sense: RowSense,
    extra_side_row: bool,
) -> MipProblem {
    let sign = match sense {
        ObjSense::Minimize => 1.0,
        ObjSense::Maximize => -1.0,
    };
    let n_jobs = 5usize;
    let n_mach = 2usize;
    let weights = [4.0, 3.0, 3.0, 2.0, 2.0];
    let direct = [1.0, 2.0, 1.0, 3.0, 2.0];
    let mut vars = Vec::new();
    for m in 0..n_mach {
        for (j, &dj) in direct.iter().enumerate() {
            vars.push(Variable {
                name: format!("x_{m}_{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: sign * obj_scale * (dj + (m as f64)),
            });
        }
    }
    for m in 0..n_mach {
        vars.push(Variable {
            name: format!("s_{m}"),
            var_type: VarType::Integer,
            lb: 0.0,
            ub: f64::INFINITY,
            obj: sign * obj_scale * 2.0,
        });
    }
    let mut rows = Vec::new();
    for j in 0..n_jobs {
        let (lhs, rhs) = match job_sense {
            RowSense::Ge => (1.0, f64::INFINITY),
            RowSense::Eq | RowSense::Le | RowSense::Free => (1.0, 1.0),
        };
        rows.push(ConstraintRow {
            name: format!("job_{j}"),
            sense: job_sense,
            lhs,
            rhs,
            cols: vec![ColIdx(j as u32), ColIdx((n_jobs + j) as u32)],
            vals: vec![1.0, 1.0],
        });
    }
    for m in 0..n_mach {
        let mut cols: Vec<ColIdx> = (0..n_jobs)
            .map(|j| ColIdx((m * n_jobs + j) as u32))
            .collect();
        let mut vals = weights.to_vec();
        cols.push(ColIdx((n_mach * n_jobs + m) as u32));
        vals.push(-1.0);
        rows.push(ConstraintRow {
            name: format!("ov_{m}"),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 6.0,
            cols,
            vals,
        });
        rows.push(ConstraintRow {
            name: format!("card_{m}"),
            sense: RowSense::Ge,
            lhs: 1.0,
            rhs: f64::INFINITY,
            cols: (0..n_jobs)
                .map(|j| ColIdx((m * n_jobs + j) as u32))
                .collect(),
            vals: vec![1.0; n_jobs],
        });
    }
    if extra_side_row {
        rows.push(ConstraintRow {
            name: "side_cross_machine".into(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 1.0,
            cols: vec![ColIdx(0), ColIdx((n_jobs + 1) as u32)],
            vals: vec![1.0, 1.0],
        });
    }
    MipProblem::new(
        "adv_assign".into(),
        "obj".into(),
        sense,
        obj_offset,
        vars,
        rows,
    )
}

fn solve_with_toggle(
    prob: &MipProblem,
    enable_ap: bool,
    debug_sol: Option<DebugSolution>,
) -> edt_solver_core::SolveOutput {
    let mut toggles = SolverToggles::default();
    if !enable_ap {
        toggles.disable(Component::AssignmentPricing);
    }
    solve_mip(
        prob,
        &SolveConfig {
            time_limit_s: 15.0,
            toggles,
            debug_solution: debug_sol,
            ..SolveConfig::default()
        },
    )
}

#[test]
fn maximize_offset_and_non_unit_lattice_match_baseline_under_paranoia() {
    for (sense, scale, offset, js) in [
        (ObjSense::Minimize, 1.0, 0.0, RowSense::Eq),
        (ObjSense::Maximize, 1.0, 0.0, RowSense::Eq),
        (ObjSense::Maximize, 5.0, 0.25, RowSense::Eq),
        (ObjSense::Minimize, 5.0, -3.5, RowSense::Ge),
    ] {
        let prob = build_configurable_assign_mip(sense, scale, offset, js, false);
        let ref_out = solve_with_toggle(&prob, false, None);
        assert_eq!(ref_out.stats.status, SolveStatus::Optimal);
        let ref_sol = ref_out.solution.as_ref().map(|s| s.values.clone());
        assert!(ref_sol.is_some());
        let dbg = ref_sol.map(|v| DebugSolution::new(v, 1e-6));

        let ap_out = solve_with_toggle(&prob, true, dbg);
        assert_eq!(ap_out.stats.status, SolveStatus::Optimal);
        let p_ref = ref_out.stats.primal_bound.unwrap_or(f64::NAN);
        let p_ap = ap_out.stats.primal_bound.unwrap_or(f64::NAN);
        let d_ap = ap_out.stats.dual_bound.unwrap_or(f64::NAN);
        assert!(
            (p_ref - p_ap).abs() < 1e-6,
            "sense={sense:?} scale={scale} off={offset}: ref={p_ref} ap={p_ap}"
        );
        assert!(
            (p_ap - d_ap).abs() < 1e-5,
            "sense={sense:?}: primal={p_ap} dual={d_ap}"
        );
        if let Some(sol) = &ap_out.solution {
            let vobj = verify_original_solution(&prob, &sol.values);
            assert!(vobj.is_some());
            assert!((vobj.unwrap_or(f64::NAN) - p_ap).abs() < 1e-6);
        }
    }
}

#[test]
fn shuffled_vars_and_rows_preserve_detection_and_optimality() {
    let base = build_configurable_assign_mip(ObjSense::Minimize, 2.0, 1.5, RowSense::Eq, false);
    let n = base.num_vars();
    let m = base.num_rows();
    let var_perm: Vec<usize> = (0..n).map(|i| (i * 5 + 3) % n).collect();
    let mut inv_var = vec![0usize; n];
    for (new_i, &old_i) in var_perm.iter().enumerate() {
        inv_var[old_i] = new_i;
    }
    let vars: Vec<Variable> = var_perm.iter().map(|&old| base.vars[old].clone()).collect();
    let row_perm: Vec<usize> = (0..m).map(|i| (i * 7 + 2) % m).collect();
    let rows: Vec<ConstraintRow> = row_perm
        .iter()
        .map(|&old| {
            let mut r = base.rows[old].clone();
            r.cols = r
                .cols
                .into_iter()
                .map(|c| ColIdx(inv_var[c.as_usize()] as u32))
                .collect();
            r
        })
        .collect();
    let shuffled = MipProblem::new(
        "shuffled_assign".into(),
        "obj".into(),
        base.obj_sense,
        base.obj_offset,
        vars,
        rows,
    );

    let det = detect_assignment_structure(&shuffled);
    assert!(det.is_some());
    assert_eq!(
        det.as_ref().map(|d| d.coverage),
        Some(ModelCoverage::Complete)
    );

    let out_base = solve_with_toggle(&base, true, None);
    let out_shuf = solve_with_toggle(&shuffled, true, None);
    assert_eq!(out_base.stats.status, SolveStatus::Optimal);
    assert_eq!(out_shuf.stats.status, SolveStatus::Optimal);
    assert!(
        (out_base.stats.primal_bound.unwrap_or(0.0) - out_shuf.stats.primal_bound.unwrap_or(1.0))
            .abs()
            < 1e-6
    );
}

#[test]
fn partial_coverage_never_certifies_global_dual_bound_and_solves_soundly() {
    let prob = build_configurable_assign_mip(ObjSense::Minimize, 1.0, 0.0, RowSense::Eq, true);
    let model = detect_assignment_structure(&prob);
    assert!(model.is_some());
    if let Some(m) = &model {
        assert_eq!(m.coverage, ModelCoverage::Partial);
        let zero_pi = vec![Rat128::ZERO; m.jobs.len()];
        let zero_rc = vec![Rat128::ZERO; m.machine_types.len()];
        assert_eq!(compute_certified_lb(m, &zero_pi, &zero_rc), None);
    }

    let rep = run_assignment_pricing_standalone(
        &prob,
        None,
        &AssignPricingConfig::default(),
        Budget::unbounded(),
        42,
    );
    assert!(rep.is_some());
    if let Some(r) = rep {
        assert_eq!(r.detected_coverage, ModelCoverage::Partial);
        assert_eq!(r.best_cert_lb_q, None);
        assert_eq!(r.best_cert_min_dual, None);
        assert_eq!(r.stage, AssignPricingStage::HandedOffToSearch);
    }

    let ref_out = solve_with_toggle(&prob, false, None);
    assert_eq!(ref_out.stats.status, SolveStatus::Optimal);
    let dbg = ref_out
        .solution
        .as_ref()
        .map(|s| DebugSolution::new(s.values.clone(), 1e-6));
    let ap_out = solve_with_toggle(&prob, true, dbg);
    assert_eq!(ap_out.stats.status, SolveStatus::Optimal);
    assert!(
        (ref_out.stats.primal_bound.unwrap_or(0.0) - ap_out.stats.primal_bound.unwrap_or(1.0))
            .abs()
            < 1e-6
    );
}

#[test]
fn wrong_sign_ge_duals_rejected_and_loose_duals_stay_sound_under_budget_cutoff() {
    let prob = build_configurable_assign_mip(ObjSense::Minimize, 1.0, 0.0, RowSense::Ge, false);
    let ref_out = solve_with_toggle(&prob, false, None);
    assert_eq!(ref_out.stats.status, SolveStatus::Optimal);
    let true_opt = ref_out.stats.primal_bound.unwrap_or(0.0);

    let model = detect_assignment_structure(&prob);
    assert!(model.is_some());
    if let Some(m) = model {
        assert_eq!(m.coverage, ModelCoverage::Complete);
        assert!(m.jobs.iter().all(|j| j.sense == JobSense::Ge));

        let mut bad_pi = vec![Rat128::from_i64(2); m.jobs.len()];
        bad_pi[0] = Rat128::from_i64(-1);
        let dummy_rc = vec![Rat128::ZERO; m.machine_types.len()];
        assert_eq!(compute_certified_lb(&m, &bad_pi, &dummy_rc), None);

        let raw_bad = vec![-5.0, 1.25, -0.5, 3.0, 0.0];
        let clamped = rationalize_job_duals(&m.jobs, &raw_bad);
        assert!(clamped.is_some());
        if let Some(pi) = clamped {
            assert!(pi.iter().all(|p| !p.is_negative()));
            let rc_stars: Vec<Rat128> = m
                .machine_types
                .iter()
                .filter_map(|mt| {
                    price_machine_type(mt, &pi, 1, PricingLimits::default())
                        .map(|o| o.best_reduced_cost)
                })
                .collect();
            let lb = compute_certified_lb(&m, &pi, &rc_stars);
            assert!(lb.is_some());
            if let Some(lb_q) = lb {
                assert!(
                    lb_q.to_f64_down() <= true_opt + 1e-9,
                    "loose dual bound {} exceeded true opt {}",
                    lb_q.to_f64_down(),
                    true_opt
                );
            }
        }
    }

    let tight_cfg = SolveConfig {
        deterministic: true,
        work_limit: Some(5_000),
        ..SolveConfig::default()
    };
    let tight_out = solve_mip(&prob, &tight_cfg);
    if let Some(db) = tight_out.stats.dual_bound {
        assert!(
            db <= true_opt + 1e-6,
            "budget-cutoff dual bound {db} exceeded true opt {true_opt}"
        );
    }
}
