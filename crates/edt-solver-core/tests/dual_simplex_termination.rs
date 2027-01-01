//! Termination of the dual simplex on LPs whose reduced costs are close to the dual tolerance.
//!
//! A Harris ratio test may step past a breakpoint by up to the dual tolerance. Unless the cost of
//! the overshot variable is shifted, its reduced cost keeps the wrong sign, a later bound flip
//! lowers the dual objective, and the basis can repeat even in exact arithmetic.

use edt_solver_core::ObjSense;
use edt_solver_core::lp::{
    Basis, DualSimplexSolver, LpConfig, LpProblem, LpStatus, VarStatus, solve_lp,
};

/// Same LP as `tests/regressions/dual_simplex_harris_cycle.mps`.
fn harris_cycle_lp(cost_scale: f64) -> LpProblem {
    let (lo, up) = (f64::NEG_INFINITY, 2.0);
    let obj = [0.0, 0.0, -9.1e-8, -3.53e-8, -4.4e-7, -4.31e-7];
    let mut lp = LpProblem {
        orig_sense: ObjSense::Minimize,
        min_obj_offset: 0.0,
        num_cols: 6,
        num_rows: 0,
        obj: obj.iter().map(|c| c * cost_scale).collect(),
        col_lb: vec![0.0, 0.0, 0.0, 0.0, lo, lo],
        col_ub: vec![up, up, up, up, 1.5, 1.0],
        row_lhs: Vec::new(),
        row_rhs: Vec::new(),
        orig_row_map: Vec::new(),
        col_starts: vec![0; 7],
        col_rows: Vec::new(),
        col_vals: Vec::new(),
        row_starts: vec![0],
        row_cols: Vec::new(),
        row_vals: Vec::new(),
        trivially_infeasible: false,
    };
    lp.add_row(
        &[0, 2, 3, 4, 5],
        &[1.0, 0.461, -0.216, 3.2, -0.713],
        4.49,
        4.49,
    );
    lp.add_row(
        &[1, 2, 3, 4, 5],
        &[1.0, 0.418, 0.929, -0.384, 5.07],
        5.34,
        5.34,
    );
    lp
}

fn cycling_basis(dse_weights: Option<Vec<f64>>) -> Basis {
    let basic = |p| {
        let status = VarStatus::try_basic(p);
        assert!(status.is_some(), "two-row basis position {p}");
        status.unwrap_or(VarStatus::FIXED)
    };
    Basis {
        basic_vars: vec![4, 1],
        var_status: vec![
            VarStatus::AT_LOWER,
            basic(1),
            VarStatus::AT_UPPER,
            VarStatus::AT_UPPER,
            basic(0),
            VarStatus::AT_UPPER,
            VarStatus::FIXED,
            VarStatus::FIXED,
        ],
        dse_weights,
    }
}

#[test]
fn harris_overshoot_does_not_cycle() {
    // Pricing weights only change which row leaves; none of these choices may cycle.
    let weights = [
        None,
        Some(vec![1.0, 1.0]),
        Some(vec![1.0, 64.0]),
        Some(vec![64.0, 1.0]),
    ];
    let cfg = LpConfig {
        // 8 variables and 2 rows give at most C(8,2) * 2^6 = 1792 (basis, bound-status) states.
        max_iters: 1792,
        use_scaling: false,
        ..LpConfig::default()
    };
    for w in weights {
        let lp = harris_cycle_lp(1.0);
        let mut solver = DualSimplexSolver::new(&lp, false);
        let sol = solver.solve_with_bounds(
            &lp.col_lb,
            &lp.col_ub,
            Some(&cycling_basis(w.clone())),
            &cfg,
        );
        assert_eq!(
            sol.status,
            LpStatus::Optimal,
            "weights {w:?}: no optimum after {} iterations",
            sol.iters
        );
        // The same LP with costs scaled away from the dual tolerance gives the reference value.
        let reference = solve_lp(&harris_cycle_lp(1e7), &LpConfig::default());
        assert_eq!(reference.status, LpStatus::Optimal);
        let span: f64 = lp.obj.iter().map(|c| c.abs()).sum();
        assert!(
            (sol.obj_value - reference.obj_value / 1e7).abs() <= span,
            "objective {} vs {}",
            sol.obj_value,
            reference.obj_value / 1e7
        );
    }
}
