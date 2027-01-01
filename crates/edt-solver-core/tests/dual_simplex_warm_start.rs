//! A basis is the basic set *plus* the bound each nonbasic variable sits at.
//!
//! Where a reduced cost is zero, both bounds are dual feasible and only the stored position tells
//! which vertex the basis stands for. A warm start that picks the bound from the sign of a zero
//! (or of its rounding error) starts from a different, usually primal infeasible, vertex.

use edt_solver_core::ObjSense;
use edt_solver_core::lp::{
    Basis, DualSimplexSolver, LpConfig, LpProblem, LpSolution, LpStatus, VarStatus,
};

const INF: f64 = f64::INFINITY;

/// `min obj * x` over `lhs <= a x <= rhs` rows and column bounds.
fn lp(obj: &[f64], bounds: &[(f64, f64)], rows: &[(&[f64], f64, f64)]) -> LpProblem {
    let mut lp = LpProblem {
        orig_sense: ObjSense::Minimize,
        min_obj_offset: 0.0,
        num_cols: obj.len(),
        num_rows: 0,
        obj: obj.to_vec(),
        col_lb: bounds.iter().map(|b| b.0).collect(),
        col_ub: bounds.iter().map(|b| b.1).collect(),
        row_lhs: Vec::new(),
        row_rhs: Vec::new(),
        orig_row_map: Vec::new(),
        col_starts: vec![0; obj.len() + 1],
        col_rows: Vec::new(),
        col_vals: Vec::new(),
        row_starts: vec![0],
        row_cols: Vec::new(),
        row_vals: Vec::new(),
        trivially_infeasible: false,
    };
    let cols: Vec<usize> = (0..obj.len()).collect();
    for &(a, l, r) in rows {
        lp.add_row(&cols, a, l, r);
    }
    lp
}

fn solve_from(lp: &LpProblem, basis: Option<&Basis>) -> LpSolution {
    let cfg = LpConfig {
        use_scaling: false,
        ..LpConfig::default()
    };
    let sol =
        DualSimplexSolver::new(lp, false).solve_with_bounds(&lp.col_lb, &lp.col_ub, basis, &cfg);
    assert_eq!(sol.status, LpStatus::Optimal);
    sol
}

fn basis(basic_var: usize, statuses: [VarStatus; 2]) -> Basis {
    let mut var_status = vec![statuses[0], statuses[1], VarStatus::AT_LOWER];
    let basic = VarStatus::try_basic(0);
    assert!(basic.is_some(), "one-row basis position");
    var_status[basic_var] = basic.unwrap_or(VarStatus::FIXED);
    Basis {
        basic_vars: vec![basic_var],
        var_status,
        dse_weights: None,
    }
}

#[test]
fn zero_reduced_cost_keeps_the_upper_bound() {
    // x0 = 1 at its upper bound, x1 = 0.5 basic. Moving x0 to 0 would force x1 = 1.5 > 1.
    let lp = lp(&[0.0, 0.0], &[(0.0, 1.0); 2], &[(&[1.0, 1.0], 1.5, INF)]);
    let start = basis(1, [VarStatus::AT_UPPER; 2]);
    let sol = solve_from(&lp, Some(&start));
    assert_eq!(sol.iters, 0, "an optimal basis needs no pivots");
    assert_eq!(sol.primal, vec![1.0, 0.5]);
}

#[test]
fn rounding_error_in_a_zero_reduced_cost_keeps_the_lower_bound() {
    // d1 = 0.3 - 3 * 0.1 is zero, but rounds to -5.6e-17. Moving x1 to 1 would force x0 = -2.
    let lp = lp(&[0.1, 0.3], &[(0.0, 5.0); 2], &[(&[1.0, 3.0], 1.0, INF)]);
    let start = basis(0, [VarStatus::AT_LOWER; 2]);
    let sol = solve_from(&lp, Some(&start));
    assert_eq!(sol.iters, 0, "an optimal basis needs no pivots");
    assert_eq!(sol.primal, vec![1.0, 0.0]);
}

/// Feasibility LP with every reduced cost zero: `n` columns in `[0, 1]`, each row asks for 1.5
/// from three consecutive columns.
fn degenerate_lp(n: usize) -> LpProblem {
    let rows: Vec<Vec<f64>> = (0..n - 2)
        .map(|r| {
            (0..n)
                .map(|j| f64::from(u8::from(j >= r && j < r + 3)))
                .collect()
        })
        .collect();
    let rows: Vec<(&[f64], f64, f64)> = rows.iter().map(|a| (a.as_slice(), 1.5, INF)).collect();
    lp(&vec![0.0; n], &vec![(0.0, 1.0); n], &rows)
}

#[test]
fn resolving_from_the_optimal_basis_takes_no_pivots() {
    let lp = degenerate_lp(30);
    let first = solve_from(&lp, None);
    assert!(first.iters > 0);
    let again = solve_from(&lp, Some(&first.basis));
    assert_eq!(again.iters, 0);
    assert_eq!(again.primal, first.primal);
}

#[test]
fn satisfied_cut_row_takes_no_pivots() {
    let mut lp = degenerate_lp(30);
    let mut start = solve_from(&lp, None);
    let cols: Vec<usize> = (0..30).collect();
    lp.add_row(&cols, &[1.0; 30], 1.0, INF);
    start.basis.extend_for_new_rows(30, 1);
    let again = solve_from(&lp, Some(&start.basis));
    assert_eq!(again.iters, 0);
    assert_eq!(again.primal, start.primal);
}

#[test]
fn position_follows_a_tightened_bound() {
    // Branching lowers the bound x0 sits at: it stays at the (new) upper bound.
    let mut lp = lp(&[0.0, 0.0], &[(0.0, 1.0); 2], &[(&[1.0, 1.0], 1.0, INF)]);
    lp.col_ub[0] = 0.75;
    let start = basis(1, [VarStatus::AT_UPPER; 2]);
    let sol = solve_from(&lp, Some(&start));
    assert_eq!(sol.iters, 0);
    assert_eq!(sol.primal, vec![0.75, 0.25]);
}

#[test]
fn clearly_wrong_side_is_still_corrected() {
    // d1 = 1 - 0 > 0 at the upper bound is not dual feasible: x1 must move to its lower bound.
    let lp = lp(&[0.0, 1.0], &[(0.0, 5.0); 2], &[(&[1.0, 1.0], 1.0, INF)]);
    let start = basis(0, [VarStatus::AT_UPPER; 2]);
    let sol = solve_from(&lp, Some(&start));
    assert!(sol.obj_value.abs() <= 1e-12);
    assert_eq!(sol.primal[1], 0.0);
}

#[test]
fn cold_start_has_no_position_to_keep() {
    // Cost signs suggest x1 = 1 at the slack basis, but that is a first guess, not a stored vertex.
    // Phase I makes x0 basic and d1 = 0, where a cold start picks the bound by sign: x1 = 0.
    let lp = lp(
        &[-1.0, -1.0],
        &[(0.0, INF), (0.0, 1.0)],
        &[(&[1.0, 1.0], -INF, 4.0)],
    );
    let sol = solve_from(&lp, None);
    assert_eq!(sol.primal, vec![4.0, 0.0]);
}
