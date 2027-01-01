//! Parity and end-to-end paranoia tests proving `--debug-solution` never changes presolve
//! reductions and verifies every dual reduction via constructive witness transformation.

use edt_solver_core::index::ColIdx;
use edt_solver_core::paranoia::DebugSolution;
use edt_solver_core::presolve::{PresolveOutput, PresolveStatus, presolve_mip};
use edt_solver_core::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use edt_solver_core::solve::{SolveConfig, solve_mip};
use edt_solver_core::stats::SolveStatus;

fn var(name: &str, var_type: VarType, lb: f64, ub: f64, obj: f64) -> Variable {
    Variable {
        name: name.to_string(),
        var_type,
        lb,
        ub,
        obj,
    }
}

fn row(
    name: &str,
    sense: RowSense,
    lhs: f64,
    rhs: f64,
    cols: &[u32],
    vals: &[f64],
) -> ConstraintRow {
    ConstraintRow {
        name: name.to_string(),
        sense,
        lhs,
        rhs,
        cols: cols.iter().copied().map(ColIdx).collect(),
        vals: vals.to_vec(),
    }
}

fn assert_reduced_mip_parity(a: &MipProblem, b: &MipProblem, label: &str) {
    assert_eq!(
        a.obj_offset.to_bits(),
        b.obj_offset.to_bits(),
        "{label}: obj_offset"
    );
    assert_eq!(a.vars.len(), b.vars.len(), "{label}: var count");
    for (j, (va, vb)) in a.vars.iter().zip(&b.vars).enumerate() {
        assert_eq!(
            (
                &va.name,
                va.var_type,
                va.lb.to_bits(),
                va.ub.to_bits(),
                va.obj.to_bits()
            ),
            (
                &vb.name,
                vb.var_type,
                vb.lb.to_bits(),
                vb.ub.to_bits(),
                vb.obj.to_bits()
            ),
            "{label}: var {j}"
        );
    }
    assert_eq!(a.rows.len(), b.rows.len(), "{label}: row count");
    for (i, (ra, rb)) in a.rows.iter().zip(&b.rows).enumerate() {
        let va: Vec<u64> = ra.vals.iter().map(|v| v.to_bits()).collect();
        let vb: Vec<u64> = rb.vals.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            (
                &ra.name,
                ra.sense,
                ra.lhs.to_bits(),
                ra.rhs.to_bits(),
                &ra.cols,
                va
            ),
            (
                &rb.name,
                rb.sense,
                rb.lhs.to_bits(),
                rb.rhs.to_bits(),
                &rb.cols,
                vb
            ),
            "{label}: row {i}"
        );
    }
}

fn assert_presolve_exact_parity(a: &PresolveOutput, b: &PresolveOutput, label: &str) {
    assert_eq!(a.status, b.status, "{label}: status mismatch");
    assert_reduced_mip_parity(&a.reduced, &b.reduced, label);
    assert_eq!(
        a.map.reduced_to_orig, b.map.reduced_to_orig,
        "{label}: reduced_to_orig"
    );
    let fa: Vec<Option<u64>> = a
        .map
        .fixed_values
        .iter()
        .map(|x| x.map(f64::to_bits))
        .collect();
    let fb: Vec<Option<u64>> = b
        .map
        .fixed_values
        .iter()
        .map(|x| x.map(f64::to_bits))
        .collect();
    assert_eq!(fa, fb, "{label}: fixed_values");
    assert_eq!(
        (
            a.stats.bounds_tightened,
            a.stats.vars_fixed,
            a.stats.vars_substituted,
            a.stats.rows_removed,
        ),
        (
            b.stats.bounds_tightened,
            b.stats.vars_fixed,
            b.stats.vars_substituted,
            b.stats.rows_removed,
        ),
        "{label}: stats"
    );
}

fn verify_parity_and_solve(
    prob: &MipProblem,
    witness: Vec<f64>,
    expected_opt: f64,
    label: &str,
) -> PresolveOutput {
    let dbg = DebugSolution::new(witness, 1e-6);
    let pre_none = presolve_mip(prob, None);
    let pre_dbg = presolve_mip(prob, Some(&dbg));
    assert_presolve_exact_parity(&pre_none, &pre_dbg, label);
    assert!(
        pre_dbg.debug_sol.is_some(),
        "{label}: expected transformed witness"
    );

    let out_none = solve_mip(prob, &SolveConfig::default());
    let out_dbg = solve_mip(
        prob,
        &SolveConfig {
            debug_solution: Some(dbg),
            ..SolveConfig::default()
        },
    );
    assert_eq!(
        out_none.stats.status,
        SolveStatus::Optimal,
        "{label}: none status"
    );
    assert_eq!(
        out_dbg.stats.status,
        SolveStatus::Optimal,
        "{label}: dbg status"
    );
    let obj_dbg = out_dbg.stats.primal_bound.unwrap_or(f64::NAN);
    assert!(
        (obj_dbg - expected_opt).abs() <= 1e-5,
        "{label}: expected opt {expected_opt}, got {obj_dbg}"
    );
    pre_dbg
}

fn pass_changes(pre: &PresolveOutput, pass: &str) -> u64 {
    pre.stats.passes.get(pass).map_or(0, |p| {
        p.bounds_tightened + p.coeffs_tightened + p.vars_substituted + p.rows_removed
    })
}

#[test]
fn locks_zero_cost_and_single_lock_eq_parity_and_paranoia() {
    let zero_lock = MipProblem::new(
        "zero_lock".into(),
        "obj".into(),
        ObjSense::Minimize,
        0.0,
        vec![
            var("x0", VarType::Continuous, 0.0, 5.0, 0.0),
            var("x1", VarType::Binary, 0.0, 1.0, -3.0),
            var("x2", VarType::Binary, 0.0, 1.0, -2.0),
        ],
        vec![
            row(
                "r0",
                RowSense::Le,
                f64::NEG_INFINITY,
                6.0,
                &[0, 1, 2],
                &[1.0, 4.0, 3.0],
            ),
            row("r1", RowSense::Ge, 1.0, f64::INFINITY, &[1, 2], &[1.0, 1.0]),
        ],
    );
    let pre_zl = verify_parity_and_solve(&zero_lock, vec![2.0, 1.0, 0.0], -3.0, "zero_lock_min");
    assert!(pass_changes(&pre_zl, "dual_locking") >= 1);
    assert_eq!(pre_zl.map.fixed_values[0], Some(0.0));

    let single_lock = MipProblem::new(
        "single_lock_bin".into(),
        "obj".into(),
        ObjSense::Minimize,
        0.0,
        vec![
            var("x0", VarType::Binary, 0.0, 1.0, 0.0),
            var("x1", VarType::Binary, 0.0, 1.0, 3.0),
            var("y", VarType::Continuous, 0.0, 10.0, -1.0),
        ],
        vec![
            row(
                "up",
                RowSense::Le,
                f64::NEG_INFINITY,
                1.0,
                &[0, 1],
                &[1.0, 1.0],
            ),
            row(
                "down",
                RowSense::Le,
                f64::NEG_INFINITY,
                0.0,
                &[0, 2],
                &[-10.0, 1.0],
            ),
        ],
    );
    let pre_sl = verify_parity_and_solve(
        &single_lock,
        vec![0.0, 0.0, 0.0],
        -10.0,
        "single_lock_subopt",
    );
    assert!(
        pre_sl
            .stats
            .passes
            .get("single_lock_eq")
            .is_some_and(|p| p.calls >= 1)
    );
    assert!(pre_sl.stats.vars_substituted >= 1);
    let _ = verify_parity_and_solve(&single_lock, vec![1.0, 0.0, 10.0], -10.0, "single_lock_opt");
}

#[test]
fn dom_cols_binary_and_eq_sharing_parity_and_paranoia() {
    let setcov = MipProblem::new(
        "setcov_dom_paranoia".into(),
        "obj".into(),
        ObjSense::Minimize,
        0.0,
        vec![
            var("x0", VarType::Binary, 0.0, 1.0, 2.0),
            var("x1", VarType::Binary, 0.0, 1.0, 3.0),
            var("x2", VarType::Binary, 0.0, 1.0, 4.0),
        ],
        vec![
            row("r0", RowSense::Ge, 1.0, f64::INFINITY, &[0, 1], &[1.0, 1.0]),
            row("r1", RowSense::Ge, 1.0, f64::INFINITY, &[0, 2], &[1.0, 1.0]),
            row(
                "r2",
                RowSense::Le,
                f64::NEG_INFINITY,
                2.0,
                &[0, 1, 2],
                &[1.0, 1.0, 1.0],
            ),
        ],
    );
    let pre_dc = verify_parity_and_solve(&setcov, vec![0.0, 1.0, 1.0], 2.0, "dom_cols_bin_swap");
    assert!(pass_changes(&pre_dc, "dom_cols") >= 1);
    assert_eq!(pre_dc.map.fixed_values[1], Some(0.0));
    assert_eq!(pre_dc.map.fixed_values[2], Some(0.0));
    let _ = verify_parity_and_solve(&setcov, vec![1.0, 1.0, 0.0], 2.0, "dom_cols_bin_drop");

    let eq_dom = MipProblem::new(
        "eq_dom_paranoia".into(),
        "obj".into(),
        ObjSense::Minimize,
        0.0,
        vec![
            var("x0", VarType::Continuous, 0.0, 1.0, 10.0),
            var("x1", VarType::Continuous, 0.0, 1.0, -5.0),
            var("z", VarType::Continuous, 0.0, 1.0, 0.0),
            var("w", VarType::Binary, 0.0, 1.0, 1.0),
        ],
        vec![
            row("eq", RowSense::Eq, 0.0, 0.0, &[0, 1, 2], &[1.0, 1.0, -1.0]),
            row(
                "pack",
                RowSense::Le,
                f64::NEG_INFINITY,
                1.0,
                &[0, 1],
                &[1.0, 1.0],
            ),
            row(
                "extra_up",
                RowSense::Le,
                f64::NEG_INFINITY,
                2.0,
                &[0, 3],
                &[2.0, 1.0],
            ),
            row(
                "r_z",
                RowSense::Ge,
                1.0,
                f64::INFINITY,
                &[2, 3],
                &[1.0, 2.0],
            ),
        ],
    );
    let pre_eq = verify_parity_and_solve(
        &eq_dom,
        vec![0.4, 0.3, 0.7, 1.0],
        -5.0,
        "dom_cols_eq_transfer",
    );
    assert!(pass_changes(&pre_eq, "dom_cols") >= 1);
    assert_eq!(pre_eq.map.fixed_values[0], Some(0.0));
}

#[test]
fn singleton_and_doubleton_ineq_parity_and_paranoia() {
    let sing_ineq = MipProblem::new(
        "sing_ineq_paranoia".into(),
        "obj".into(),
        ObjSense::Minimize,
        0.0,
        vec![
            var("x0", VarType::Binary, 0.0, 1.0, 2.0),
            var("x1", VarType::Binary, 0.0, 1.0, 3.0),
            var("s", VarType::Continuous, 0.0, 10.0, -1.0),
        ],
        vec![
            row(
                "cap",
                RowSense::Le,
                f64::NEG_INFINITY,
                8.0,
                &[0, 1, 2],
                &[2.0, 3.0, 1.0],
            ),
            row(
                "cov",
                RowSense::Ge,
                1.0,
                f64::INFINITY,
                &[0, 1],
                &[1.0, 1.0],
            ),
        ],
    );
    let pre_si = verify_parity_and_solve(
        &sing_ineq,
        vec![1.0, 0.0, 1.0],
        -4.0,
        "singleton_ineq_slack",
    );
    assert!(pass_changes(&pre_si, "singleton_ineq") >= 1);

    let dbl_ineq = MipProblem::new(
        "dbl_ineq_nonzero_cost".into(),
        "obj".into(),
        ObjSense::Minimize,
        0.0,
        vec![
            var("x", VarType::Continuous, 0.0, 120.0, -1.0),
            var("y", VarType::Continuous, 0.0, 1.0, 2.0),
            var("u", VarType::Binary, 0.0, 1.0, 10.0),
        ],
        vec![
            row(
                "vub",
                RowSense::Le,
                f64::NEG_INFINITY,
                0.0,
                &[0, 1],
                &[1.0, -480.0],
            ),
            row(
                "link",
                RowSense::Le,
                f64::NEG_INFINITY,
                0.0,
                &[1, 2],
                &[1.0, -1.0],
            ),
        ],
    );
    let pre_di = verify_parity_and_solve(
        &dbl_ineq,
        vec![120.0, 0.8, 1.0],
        -109.5,
        "doubleton_ineq_nonzero",
    );
    assert!(pass_changes(&pre_di, "doubleton_ineq") >= 1);
}

#[test]
fn parallel_cols_dominance_and_empty_cols_parity_and_paranoia() {
    let par_dom = MipProblem::new(
        "par_dom_all".into(),
        "obj".into(),
        ObjSense::Minimize,
        0.0,
        vec![
            var("b0", VarType::Binary, 0.0, 1.0, 2.0),
            var("b1", VarType::Binary, 0.0, 1.0, 5.0),
            var("y0", VarType::Continuous, 0.0, f64::INFINITY, 1.0),
            var("y1", VarType::Continuous, 0.0, f64::INFINITY, 5.0),
            var("z0", VarType::Continuous, f64::NEG_INFINITY, 5.0, 5.0),
            var("z1", VarType::Continuous, f64::NEG_INFINITY, 5.0, 1.0),
            var("e0", VarType::Continuous, 2.0, 5.0, 0.0),
            var(
                "e1",
                VarType::Continuous,
                f64::NEG_INFINITY,
                f64::INFINITY,
                0.0,
            ),
        ],
        vec![
            row("clq", RowSense::Eq, 1.0, 1.0, &[0, 1], &[1.0, 1.0]),
            row(
                "cov",
                RowSense::Ge,
                3.0,
                f64::INFINITY,
                &[0, 1, 2, 3],
                &[1.0, 1.0, 1.0, 2.0],
            ),
            row(
                "cap_z",
                RowSense::Le,
                f64::NEG_INFINITY,
                6.0,
                &[4, 5],
                &[1.0, 2.0],
            ),
            row(
                "lb_z",
                RowSense::Ge,
                4.0,
                f64::INFINITY,
                &[4, 5],
                &[1.0, 2.0],
            ),
        ],
    );
    let pre_pd = verify_parity_and_solve(
        &par_dom,
        vec![0.0, 1.0, 0.0, 1.0, 1.0, 2.0, 4.0, 7.5],
        -21.0,
        "parallel_cols_dom_p1_p2_empty",
    );
    assert!(pass_changes(&pre_pd, "parallel_cols") >= 1);
    assert_eq!(pre_pd.map.fixed_values[1], Some(0.0));
    assert_eq!(pre_pd.map.fixed_values[3], Some(0.0));
    assert_eq!(pre_pd.map.fixed_values[5], Some(5.0));
    assert_eq!(pre_pd.map.fixed_values[6], Some(2.0));
    assert_eq!(pre_pd.map.fixed_values[7], Some(0.0));
}

#[test]
fn parallel_cols_merge_sub_and_scaled_lattice_parity_and_paranoia() {
    for sense in [ObjSense::Minimize, ObjSense::Maximize] {
        let s = match sense {
            ObjSense::Minimize => 1.0,
            ObjSense::Maximize => -1.0,
        };
        let prob = MipProblem::new(
            format!("sub_merge_lattice_{sense:?}"),
            "obj".into(),
            sense,
            2.5,
            vec![
                var("x0", VarType::Binary, 0.0, 1.0, s * 10.0),
                var("x1", VarType::Binary, 0.0, 1.0, 0.0),
                var("x2", VarType::Binary, 0.0, 1.0, s * 10.0),
                var("x3", VarType::Binary, 0.0, 1.0, s * 10.0),
                var("x4", VarType::Integer, 0.0, 2.0, s * 20.0),
                var("x5", VarType::Integer, 0.0, 2.0, s * 30.0),
                var("x6", VarType::Integer, 0.0, 2.0, s * 20.0),
                var("x7", VarType::Integer, 0.0, 2.0, s * 40.0),
            ],
            vec![
                row("eq01", RowSense::Eq, 0.0, 0.0, &[0, 1], &[1.0, -1.0]),
                row(
                    "knap1",
                    RowSense::Ge,
                    9.0,
                    f64::INFINITY,
                    &[1, 2, 3, 4, 5, 6, 7],
                    &[2.0, 2.0, 2.0, 3.0, 4.0, 2.0, 5.0],
                ),
                row(
                    "knap2",
                    RowSense::Ge,
                    7.0,
                    f64::INFINITY,
                    &[1, 2, 3, 4, 5, 6, 7],
                    &[1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 3.0],
                ),
                row(
                    "cap",
                    RowSense::Le,
                    f64::NEG_INFINITY,
                    4.0,
                    &[1, 2, 3, 4, 5, 6, 7],
                    &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                ),
                row(
                    "mix",
                    RowSense::Le,
                    f64::NEG_INFINITY,
                    5.0,
                    &[4, 5, 6, 7],
                    &[2.0, 3.0, 2.0, 4.0],
                ),
            ],
        );
        let expected = 2.5 + s * 60.0;
        let pre_sm = verify_parity_and_solve(
            &prob,
            vec![1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            expected,
            &format!("sub_merge_lattice_{sense:?}"),
        );
        assert!(pass_changes(&pre_sm, "two_var_sub") >= 1);
        assert!(pass_changes(&pre_sm, "parallel_cols") >= 1);
        assert_eq!(pre_sm.status, PresolveStatus::Reduced);
    }
}
