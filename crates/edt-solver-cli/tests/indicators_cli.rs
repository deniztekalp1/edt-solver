//! End-to-end MPS `INDICATORS` parse -> solve -> verify integration tests.

use edt_solver_core::paranoia::DebugSolution;
use edt_solver_core::solution::verify_original_solution;
use edt_solver_core::solve::{SolveConfig, solve_mip};
use edt_solver_core::stats::SolveStatus;
use edt_solver_mps::parse_mps;
use edt_solver_verify::{CheckTolerances, check_solution};
use std::io::Cursor;

#[test]
fn parses_solves_and_verifies_indicator_mps_with_paranoia() {
    let mps = "\
NAME          e2e_indicators
ROWS
 N  obj
 L  cap
 L  ind_le
 G  ind_ge
 E  ind_eq
COLUMNS
    x         obj       -1.0           cap       1.0
    x         ind_le     1.0           ind_ge    1.0
    x         ind_eq     1.0
    MARK0000  'MARKER'                 'INTORG'
    z1        obj        3.0
    z2        obj        2.0
    z3        obj        0.0
    MARK0001  'MARKER'                 'INTEND'
RHS
    rhs1      cap       10.0           ind_le    2.0
    rhs1      ind_ge     5.0           ind_eq    6.0
BOUNDS
 UP BND1      x         10.0
 FX BND1      z3         1.0
INDICATORS
 IF ind_le    z1         1
 IF ind_eq    z1         0
 IF ind_ge    z3         1
ENDATA
";
    let prob = parse_mps(Cursor::new(mps));
    assert!(prob.is_ok(), "MPS parse failed: {prob:?}");
    let Ok(prob) = prob else { return };
    assert_eq!(prob.num_rows(), 1);
    assert_eq!(prob.num_indicators(), 3);

    // Known optimal: x=6, z1=0, z2=0, z3=1 => obj = -6.0
    let cfg = SolveConfig {
        debug_solution: Some(DebugSolution::new(vec![6.0, 0.0, 0.0, 1.0], 1e-6)),
        ..SolveConfig::default()
    };
    let out = solve_mip(&prob, &cfg);
    assert_eq!(out.stats.status, SolveStatus::Optimal);
    assert!(out.solution.is_some());
    if let Some(sol) = out.solution.as_ref() {
        assert!((sol.obj_value - (-6.0)).abs() < 1e-6);
        assert!(verify_original_solution(&prob, &sol.values).is_some());
        let rep = check_solution(
            &prob,
            &sol.values,
            Some(sol.obj_value),
            CheckTolerances::default(),
        );
        assert!(rep.passed, "verifier failed: {:?}", rep.failures);
    }
}

#[test]
fn unbounded_indicator_mps_returns_unknown_without_unsound_big_m() {
    let mps = "\
NAME          unbounded_ind
ROWS
 N  obj
 L  ind_inf
COLUMNS
    x         obj       -1.0           ind_inf   1.0
    MARK0000  'MARKER'                 'INTORG'
    z         obj        1.0
    MARK0001  'MARKER'                 'INTEND'
RHS
    rhs1      ind_inf    5.0
INDICATORS
 IF ind_inf   z          1
ENDATA
";
    let prob = parse_mps(Cursor::new(mps));
    assert!(prob.is_ok(), "MPS parse failed: {prob:?}");
    let Ok(prob) = prob else { return };
    let out = solve_mip(&prob, &SolveConfig::default());
    assert_eq!(out.stats.status, SolveStatus::Unknown);
    assert!(out.solution.is_none());
}
