//! Regression tests for integer-feasible LP leaf verification, unscaled repair,
//! and live `--features paranoia` node-containment assertions.

use edt_solver_core::index::ColIdx;
use edt_solver_core::paranoia::DebugSolution;
use edt_solver_core::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use edt_solver_core::search::heuristics::verify_original_solution;
use edt_solver_core::solve::{SolveConfig, solve_mip};
use edt_solver_core::stats::SolveStatus;
use edt_solver_core::toggles::{Component, SolverToggles};

fn bin_var(name: &str, obj: f64) -> Variable {
    Variable {
        name: name.into(),
        var_type: VarType::Binary,
        lb: 0.0,
        ub: 1.0,
        obj,
    }
}

fn cont_var(name: &str, lb: f64, ub: f64, obj: f64) -> Variable {
    Variable {
        name: name.into(),
        var_type: VarType::Continuous,
        lb,
        ub,
        obj,
    }
}

fn le_row(name: &str, cols: &[u32], vals: &[f64], rhs: f64) -> ConstraintRow {
    ConstraintRow {
        name: name.into(),
        sense: RowSense::Le,
        lhs: f64::NEG_INFINITY,
        rhs,
        cols: cols.iter().copied().map(ColIdx).collect(),
        vals: vals.to_vec(),
    }
}

fn build_allint_scaled_residual_problem() -> (MipProblem, DebugSolution) {
    let c1 = [
        11.0, 13.0, 17.0, 19.0, 23.0, 29.0, 31.0, 37.0, 41.0, 43.0, 47.0, 53.0, 59.0, 61.0,
    ];
    let c2 = [
        7.0, 11.0, 5.0, 13.0, 3.0, 17.0, 19.0, 2.0, 23.0, 8.0, 14.0, 6.0, 21.0, 9.0,
    ];
    let opt_idx = [0usize, 1, 3, 5, 7, 9, 11];
    let rhs1: f64 = opt_idx.iter().map(|&i| c1[i]).sum();
    let rhs2: f64 = opt_idx.iter().map(|&i| c2[i]).sum();

    let mut vars = Vec::with_capacity(17);
    for i in 0..14 {
        let cost = if i == 8 {
            -150.0
        } else if opt_idx.contains(&i) {
            -4.0
        } else {
            -1.0
        };
        vars.push(bin_var(&format!("b{}", i + 1), cost));
    }
    vars.push(bin_var("x0", -99.0));
    vars.push(cont_var("y1", 0.0, 0.750_000_000_05, -100.0));
    vars.push(cont_var("y2", 0.0, 2.0, 500.0));

    let mut eq_cols: Vec<u32> = (0..14u32).collect();
    eq_cols.push(14);
    let mut eq1_vals: Vec<f64> = c1.to_vec();
    eq1_vals.push(rhs1);
    let mut eq2_vals: Vec<f64> = c2.to_vec();
    eq2_vals.push(rhs2);

    let mut rows = vec![
        ConstraintRow {
            name: "r_eq1".into(),
            sense: RowSense::Eq,
            lhs: rhs1,
            rhs: rhs1,
            cols: eq_cols.iter().copied().map(ColIdx).collect(),
            vals: eq1_vals,
        },
        ConstraintRow {
            name: "r_eq2".into(),
            sense: RowSense::Eq,
            lhs: rhs2,
            rhs: rhs2,
            cols: eq_cols.iter().copied().map(ColIdx).collect(),
            vals: eq2_vals,
        },
        le_row("r_scale", &[15, 16], &[1e6, -1e6], 750_000.0),
        le_row("r_y2up", &[14, 16], &[1.0, 1.0], 1.5),
    ];
    for &i in &opt_idx {
        rows.push(le_row(
            &format!("r_l{i}"),
            &[i as u32, 15],
            &[-1.0, 1.0],
            0.0,
        ));
    }
    let prob = MipProblem::new(
        "allint_scaled_residual_drop".into(),
        "obj".into(),
        ObjSense::Minimize,
        0.0,
        vars,
        rows,
    );

    let mut opt_sol = vec![0.0; 17];
    for &i in &opt_idx {
        opt_sol[i] = 1.0;
    }
    opt_sol[15] = 0.75;
    (prob, DebugSolution::new(opt_sol, 1e-6))
}

#[test]
fn allint_scaled_residual_leaf_is_repaired_and_not_dropped() {
    let (prob, dbg) = build_allint_scaled_residual_problem();

    for threads in [1usize, 4usize] {
        let out = solve_mip(
            &prob,
            &SolveConfig {
                time_limit_s: 5.0,
                seed: 42,
                threads,
                verbosity: edt_solver_core::search::SearchVerbosity::Quiet,
                debug_solution: Some(dbg.clone()),
                ..SolveConfig::default()
            },
        );
        assert_eq!(out.stats.status, SolveStatus::Optimal, "threads={threads}");
        assert!(
            out.stats
                .primal_bound
                .is_some_and(|p| (p - (-103.0)).abs() <= 1e-5),
            "threads={threads} primal={:?}",
            out.stats.primal_bound
        );
        assert!(
            out.stats
                .dual_bound
                .is_some_and(|d| (d - (-103.0)).abs() <= 1e-5),
            "threads={threads} dual={:?}",
            out.stats.dual_bound
        );
        assert!(
            out.solution
                .as_ref()
                .is_some_and(|s| verify_original_solution(&prob, &s.values).is_some()),
            "threads={threads} solution must pass original verifier"
        );
    }
}

fn int_var(name: &str, lb: f64, ub: f64, obj: f64) -> Variable {
    Variable {
        name: name.into(),
        var_type: VarType::Integer,
        lb,
        ub,
        obj,
    }
}

#[test]
fn sub_int_tol_fractional_leaf_branches_to_optimal_in_root_and_bnb() {
    let vars = vec![
        bin_var("b0", -5.0),
        bin_var("b1", -7.0),
        bin_var("b2", -6.0),
        bin_var("b3", -8.0),
        bin_var("b4", -4.0),
        bin_var("b5", -9.0),
        int_var("x", 0.0, 10.0, -1.0),
        int_var("y", 0.0, 10.0, 1.0),
        cont_var("s", 0.0, 100.0, 0.5),
    ];
    let rows = vec![
        le_row(
            "cap1",
            &[0, 1, 2, 3, 4, 5],
            &[3.0, 4.0, 5.0, 6.0, 2.0, 7.0],
            11.5,
        ),
        le_row(
            "cap2",
            &[0, 1, 2, 3, 4, 5],
            &[4.0, 3.0, 2.0, 5.0, 5.0, 6.0],
            11.5,
        ),
        le_row(
            "c1",
            &[6, 7, 8],
            &[1_000_000.0, -1_000_000.0, -1.0],
            999_999.5,
        ),
        le_row("c2", &[6, 7, 8], &[1.0, -1.0, 1.0], 5.0),
    ];
    let prob = MipProblem::new(
        "sub_int_tol_bnb_leaf".into(),
        "obj".into(),
        ObjSense::Minimize,
        0.0,
        vars,
        rows,
    );
    let mut no_cuts = SolverToggles::default();
    for c in [
        Component::Cmir,
        Component::FlowCover,
        Component::KnapsackCover,
        Component::CliqueCuts,
        Component::ImpliedBoundCuts,
        Component::ZeroHalf,
        Component::Gmi,
    ] {
        no_cuts.disable(c);
    }

    for (label, toggles, threads) in [
        ("default_1t", SolverToggles::default(), 1usize),
        ("default_4t", SolverToggles::default(), 4usize),
        ("no_cuts_1t", no_cuts.clone(), 1usize),
        ("no_cuts_4t", no_cuts, 4usize),
    ] {
        let out = solve_mip(
            &prob,
            &SolveConfig {
                time_limit_s: 5.0,
                seed: 42,
                threads,
                toggles,
                ..SolveConfig::default()
            },
        );
        assert_eq!(out.stats.status, SolveStatus::Optimal, "case={label}");
        assert!(
            out.stats
                .primal_bound
                .is_some_and(|p| (p - (-17.75)).abs() <= 1e-5),
            "case={label} primal={:?}",
            out.stats.primal_bound
        );
        assert!(
            out.stats
                .dual_bound
                .is_some_and(|d| (d - (-17.75)).abs() <= 1e-5),
            "case={label} dual={:?}",
            out.stats.dual_bound
        );
    }
}
