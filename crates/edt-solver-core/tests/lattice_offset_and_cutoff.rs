//! Behavioral regression tests for objective-offset invariance and cutoff-only pruning.
//!
//! Covers:
//! 1. Exact optimality under large objective offsets (both within and above `1e9` scaling caps),
//!    unit/non-unit lattices, `Minimize`/`Maximize`, and continuous-objective-variable formulations.
//! 2. Cutoff-only (`initial_primal_cutoff`) soundness across root, multi-node B&B, integral leaves,
//!    `ObjProp`, strong branching, and parallel B&B (`threads: 2`).

use edt_solver_core::budget::Budget;
use edt_solver_core::index::ColIdx;
use edt_solver_core::lp::LpMethod;
use edt_solver_core::presolve::PresolveMap;
use edt_solver_core::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use edt_solver_core::search::heuristics::verify_original_solution;
use edt_solver_core::search::{SearchConfig, SearchProblem, run_branch_and_bound};
use edt_solver_core::solve::{SolveConfig, SolveOutput, solve_mip};
use edt_solver_core::stats::SolveStatus;
use edt_solver_core::toggles::SolverToggles;

fn assert_optimal_exact(
    label: &str,
    prob: &MipProblem,
    out: &SolveOutput,
    expected_opt: f64,
    tol: f64,
) {
    assert_eq!(
        out.stats.status,
        SolveStatus::Optimal,
        "{label}: expected Optimal, got {:?} (primal={:?}, dual={:?})",
        out.stats.status,
        out.stats.primal_bound,
        out.stats.dual_bound,
    );
    let pb = out.stats.primal_bound.unwrap_or(f64::NAN);
    let db = out.stats.dual_bound.unwrap_or(f64::NAN);
    assert!(out.solution.is_some(), "{label}: missing solution");
    let Some(sol) = out.solution.as_ref() else {
        return;
    };
    let verified = verify_original_solution(prob, &sol.values);
    assert!(
        verified.is_some(),
        "{label}: returned solution failed verification"
    );
    let verified = verified.unwrap_or(f64::NAN);
    assert!(
        (verified - expected_opt).abs() <= tol,
        "{label}: verified obj={verified} != expected {expected_opt} (tol={tol})"
    );
    assert!(
        (pb - expected_opt).abs() <= tol,
        "{label}: primal={pb} != expected {expected_opt} (tol={tol})"
    );
    match prob.obj_sense {
        ObjSense::Minimize => assert!(
            db <= expected_opt + tol,
            "{label}: invalid min dual={db} > opt={expected_opt}"
        ),
        ObjSense::Maximize => assert!(
            db >= expected_opt - tol,
            "{label}: invalid max dual={db} < opt={expected_opt}"
        ),
    }
}

fn assert_infeasible_clean(label: &str, out: &SolveOutput) {
    assert_eq!(
        out.stats.status,
        SolveStatus::Infeasible,
        "{label}: expected Infeasible, got {:?} (primal={:?}, dual={:?})",
        out.stats.status,
        out.stats.primal_bound,
        out.stats.dual_bound,
    );
    assert!(out.solution.is_none(), "{label}: unexpected solution");
    assert!(
        out.stats.primal_bound.is_none(),
        "{label}: unexpected primal_bound"
    );
}

#[rustfmt::skip]
const COVERING_REPRO_ROWS: &[(f64, &[u32], &[f64])] = &[
    (9.0,  &[0, 1, 3, 9, 10, 22, 23, 24],                  &[2., 2., 5., 2., 1., 3., 5., 1.]),
    (11.0, &[3, 5, 6, 8, 9, 10, 15, 18, 21, 23],           &[2., 3., 2., 2., 5., 1., 1., 3., 4., 5.]),
    (14.0, &[1, 4, 5, 6, 7, 8, 12, 13, 16, 20, 22, 24],    &[4., 3., 4., 2., 1., 5., 4., 1., 3., 2., 4., 2.]),
    (8.0,  &[2, 3, 5, 9, 10, 13, 17, 21],                  &[5., 3., 5., 2., 5., 1., 2., 3.]),
    (6.0,  &[2, 3, 4, 5, 14, 18, 20, 23],                  &[1., 1., 3., 3., 5., 1., 2., 3.]),
    (12.0, &[0, 2, 5, 6, 10, 16, 18, 19],                  &[5., 4., 3., 1., 1., 3., 4., 3.]),
    (7.0,  &[0, 2, 3, 4, 6, 16, 17, 20],                   &[1., 1., 3., 4., 2., 4., 2., 2.]),
    (6.0,  &[5, 6, 8, 18, 23],                             &[4., 5., 1., 5., 1.]),
    (17.0, &[0, 2, 4, 5, 6, 8, 9, 14, 15, 16, 17, 19, 21, 24], &[5., 3., 4., 1., 3., 3., 5., 5., 2., 4., 2., 4., 2., 1.]),
    (11.0, &[6, 8, 12, 13, 14, 15, 23],                    &[1., 1., 3., 5., 4., 5., 3.]),
    (15.0, &[1, 7, 9, 10, 15, 16, 17, 18, 19],             &[3., 4., 3., 3., 2., 5., 5., 3., 3.]),
    (14.0, &[2, 4, 5, 6, 9, 11, 12, 18, 20, 22],           &[5., 3., 5., 2., 5., 5., 5., 3., 4., 4.]),
    (7.0,  &[5, 10, 11, 13, 18, 20, 22],                   &[3., 1., 5., 1., 4., 2., 2.]),
    (15.0, &[2, 5, 11, 18, 19, 20, 21, 23],                &[5., 2., 4., 5., 2., 5., 5., 3.]),
    (17.0, &[2, 7, 8, 11, 12, 13, 17, 19, 20, 21, 22, 23, 24], &[3., 3., 3., 2., 4., 3., 1., 4., 5., 4., 2., 3., 4.]),
    (6.0,  &[10, 12, 17, 18, 19, 24],                      &[2., 1., 4., 3., 5., 4.]),
    (9.0,  &[1, 5, 9, 10, 13, 17, 19, 20, 23, 24],         &[3., 5., 1., 4., 1., 1., 3., 4., 5., 4.]),
    (9.0,  &[2, 4, 5, 6, 13, 14, 17, 21],                  &[1., 1., 3., 5., 2., 4., 3., 2.]),
];

/// Exact matrix from `tests/regressions/large_offset_lattice_false_opt.mps`.
/// Base optimum (Minimize, step=1, offset=0) is `21.0`.
fn build_covering_repro_mip(sense: ObjSense, step: f64, offset: f64) -> MipProblem {
    let base_obj: [f64; 25] = [
        1.0, 3.0, 3.0, 1.0, 2.0, 3.0, 2.0, 3.0, 3.0, 1.0, 3.0, 1.0, 2.0, 2.0, 3.0, 1.0, 1.0, 3.0,
        2.0, 3.0, 3.0, 2.0, 2.0, 3.0, 1.0,
    ];
    let sign = if sense == ObjSense::Minimize {
        1.0
    } else {
        -1.0
    };
    let vars = base_obj
        .iter()
        .enumerate()
        .map(|(j, &c)| Variable {
            name: format!("X{j}"),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj: sign * c * step,
        })
        .collect();
    let rows = COVERING_REPRO_ROWS
        .iter()
        .enumerate()
        .map(|(i, &(lhs, cols, vals))| ConstraintRow {
            name: format!("R{i}"),
            sense: RowSense::Ge,
            lhs,
            rhs: f64::INFINITY,
            cols: cols.iter().map(|&c| ColIdx(c)).collect(),
            vals: vals.to_vec(),
        })
        .collect();
    MipProblem::new(
        "covering_repro".into(),
        "OBJ".into(),
        sense,
        offset,
        vars,
        rows,
    )
}

/// Converts `orig` into an equivalent MIP where the objective is carried by a continuous variable
/// `z = offset + sum c_i x_i` (preventing lattice detection and offset shifting).
fn to_continuous_obj_var_formulation(orig: &MipProblem) -> MipProblem {
    let n = orig.num_vars();
    let mut vars = orig.vars.clone();
    let mut cols = Vec::with_capacity(n + 1);
    let mut vals = Vec::with_capacity(n + 1);
    for (j, v) in vars.iter_mut().enumerate() {
        if v.obj != 0.0 {
            cols.push(ColIdx(j as u32));
            vals.push(-v.obj);
            v.obj = 0.0;
        }
    }
    cols.push(ColIdx(n as u32));
    vals.push(1.0);
    vars.push(Variable {
        name: "Z_OBJ".into(),
        var_type: VarType::Continuous,
        lb: -1e15,
        ub: 1e15,
        obj: 1.0,
    });
    let mut rows = orig.rows.clone();
    rows.push(ConstraintRow {
        name: "DEF_Z_OBJ".into(),
        sense: RowSense::Eq,
        lhs: orig.obj_offset,
        rhs: orig.obj_offset,
        cols,
        vals,
    });
    MipProblem::new(
        format!("{}_cont_z", orig.name),
        "OBJ".into(),
        orig.obj_sense,
        0.0,
        vars,
        rows,
    )
}

fn brute_force_opt(prob: &MipProblem) -> f64 {
    let n = prob.num_vars();
    assert!(n <= 12);
    let mut best: Option<f64> = None;
    let mut vals = vec![0.0; n];
    for mask in 0u32..(1u32 << n) {
        for (j, slot) in vals.iter_mut().enumerate() {
            *slot = f64::from((mask >> j) & 1);
        }
        let ok = prob.rows.iter().all(|r| {
            let act: f64 = r
                .cols
                .iter()
                .zip(r.vals.iter())
                .map(|(&c, &a)| a * vals[c.as_usize()])
                .sum();
            (!r.lhs.is_finite() || act >= r.lhs - 1e-9)
                && (!r.rhs.is_finite() || act <= r.rhs + 1e-9)
        });
        if !ok {
            continue;
        }
        let obj = prob.eval_obj(&vals);
        best = Some(match best {
            None => obj,
            Some(b) => match prob.obj_sense {
                ObjSense::Minimize => b.min(obj),
                ObjSense::Maximize => b.max(obj),
            },
        });
    }
    best.unwrap_or(f64::NAN)
}

fn build_multinode_branching_mip(sense: ObjSense, offset: f64) -> MipProblem {
    let profits = [
        13.0, 11.0, 9.0, 8.0, 7.0, 6.0, 12.0, 10.0, 8.0, 7.0, 5.0, 4.0,
    ];
    let sign = if sense == ObjSense::Minimize {
        -1.0
    } else {
        1.0
    };
    let vars = profits
        .iter()
        .enumerate()
        .map(|(i, &p)| Variable {
            name: format!("x{i}"),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj: sign * p,
        })
        .collect();
    let le = |name: &str, rhs: f64, cols: &[u32], vals: &[f64]| ConstraintRow {
        name: name.into(),
        sense: RowSense::Le,
        lhs: f64::NEG_INFINITY,
        rhs,
        cols: cols.iter().map(|&c| ColIdx(c)).collect(),
        vals: vals.to_vec(),
    };
    let rows = vec![
        le("k1", 11.0, &[0, 1, 2, 3, 4, 5], &[7., 6., 5., 4., 4., 3.]),
        le("k2", 11.0, &[6, 7, 8, 9, 10, 11], &[7., 6., 5., 4., 3., 2.]),
        le("l1", 9.0, &[0, 2, 4, 6, 8, 10], &[5., 4., 3., 5., 4., 2.]),
        le("l2", 9.0, &[1, 3, 5, 7, 9, 11], &[5., 4., 3., 5., 4., 2.]),
        le(
            "card",
            5.0,
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            &[1.; 12],
        ),
    ];
    MipProblem::new(
        "multinode_branch".into(),
        "OBJ".into(),
        sense,
        offset,
        vars,
        rows,
    )
}

fn build_objprop_and_tree_cutoff_mip(sense: ObjSense, target_opt: f64) -> MipProblem {
    let coeffs = [10.0, 10.0, 10.0, 10.0, 8.0, 12.0, 7.0, 9.0, 6.0, 11.0];
    let sign = if sense == ObjSense::Minimize {
        1.0
    } else {
        -1.0
    };
    let vars = coeffs
        .iter()
        .enumerate()
        .map(|(j, &c)| Variable {
            name: format!("y{j}"),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj: sign * c,
        })
        .collect();
    let ge = |name: &str, lhs: f64, cols: &[u32], vals: &[f64]| ConstraintRow {
        name: name.into(),
        sense: RowSense::Ge,
        lhs,
        rhs: f64::INFINITY,
        cols: cols.iter().map(|&c| ColIdx(c)).collect(),
        vals: vals.to_vec(),
    };
    let rows = vec![
        ge("c0", 3.0, &[0, 1, 2], &[2., 2., 2.]),
        ge("c1", 3.0, &[2, 3, 4], &[2., 2., 2.]),
        ge("c2", 3.0, &[4, 5, 6], &[2., 2., 2.]),
        ge("c3", 3.0, &[6, 7, 8], &[2., 2., 2.]),
        ge("c4", 3.0, &[7, 8, 9], &[2., 2., 2.]),
        ge("c5", 11.0, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], &[2.; 10]),
    ];
    let base = MipProblem::new("cutoff_base".into(), "OBJ".into(), sense, 0.0, vars, rows);
    let offset = target_opt - brute_force_opt(&base);
    MipProblem::new(
        "cutoff_target".into(),
        "OBJ".into(),
        sense,
        offset,
        base.vars,
        base.rows,
    )
}

fn build_integral_leaf_cutoff_mip(sense: ObjSense, target_opt: f64) -> MipProblem {
    let sign = if sense == ObjSense::Minimize {
        1.0
    } else {
        -1.0
    };
    let vars = vec![
        Variable {
            name: "x0".into(),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj: sign * 10.0,
        },
        Variable {
            name: "c0".into(),
            var_type: VarType::Continuous,
            lb: 0.0,
            ub: 100.0,
            obj: sign * 1.0,
        },
    ];
    let rows = vec![
        ConstraintRow {
            name: "r0".into(),
            sense: RowSense::Ge,
            lhs: 8.0,
            rhs: f64::INFINITY,
            cols: vec![ColIdx(0), ColIdx(1)],
            vals: vec![3.0, 1.0],
        },
        ConstraintRow {
            name: "r1".into(),
            sense: RowSense::Ge,
            lhs: 1.0,
            rhs: f64::INFINITY,
            cols: vec![ColIdx(0)],
            vals: vec![1.0],
        },
    ];
    let offset = target_opt - sign * 15.0;
    MipProblem::new(
        "integral_leaf_cutoff".into(),
        "OBJ".into(),
        sense,
        offset,
        vars,
        rows,
    )
}

fn identity_map(n: usize) -> PresolveMap {
    PresolveMap {
        orig_num_vars: n,
        reduced_to_orig: (0..n).collect(),
        fixed_values: vec![None; n],
        postsolve_ops: Vec::new(),
    }
}

#[test]
fn large_offset_lattice_invariance_matches_zero_offset_across_senses_and_steps() {
    let offsets = [0.0, 1_000_000.0, -1_000_000.0, 10_000_000.0, 1e10];
    let cfg = SolveConfig {
        time_limit_s: 15.0,
        seed: 42,
        threads: 1,
        ..SolveConfig::default()
    };
    for sense in [ObjSense::Minimize, ObjSense::Maximize] {
        let sign = if sense == ObjSense::Minimize {
            1.0
        } else {
            -1.0
        };
        for step in [1.0, 5.0, 0.5] {
            let base_opt = sign * 21.0 * step;
            for offset in offsets {
                let prob = build_covering_repro_mip(sense, step, offset);
                let out = solve_mip(&prob, &cfg);
                assert_optimal_exact(
                    &format!("direct sense={sense:?} step={step} offset={offset}"),
                    &prob,
                    &out,
                    offset + base_opt,
                    1e-4 * step.max(1.0),
                );
            }
        }
    }
}

#[test]
fn large_offset_continuous_obj_var_formulation_is_exact() {
    let cfg = SolveConfig {
        time_limit_s: 15.0,
        seed: 42,
        threads: 1,
        ..SolveConfig::default()
    };
    for sense in [ObjSense::Minimize, ObjSense::Maximize] {
        let sign = if sense == ObjSense::Minimize {
            1.0
        } else {
            -1.0
        };
        for offset in [0.0, 1_000_000.0, -1_000_000.0, 10_000_000.0] {
            let direct = build_covering_repro_mip(sense, 1.0, offset);
            let cont = to_continuous_obj_var_formulation(&direct);
            let out = solve_mip(&cont, &cfg);
            assert_optimal_exact(
                &format!("cont_z sense={sense:?} offset={offset}"),
                &cont,
                &out,
                offset + sign * 21.0,
                1e-4,
            );
        }
    }
}

#[test]
fn cutoff_only_within_rel_gap_tol_never_falsely_prunes_and_tight_cutoff_is_infeasible() {
    let cases: &[(ObjSense, f64, f64, f64)] = &[
        (ObjSense::Minimize, 138.0, 138.00013, 137.5),
        (ObjSense::Minimize, -238.0, -237.99999, -238.5),
        (ObjSense::Minimize, 1_000_000.0, 1_000_000.5, 999_999.5),
        (ObjSense::Maximize, 138.0, 137.99987, 138.5),
        (ObjSense::Maximize, -238.0, -238.00001, -237.5),
        (ObjSense::Maximize, 1_000_000.0, 999_999.5, 1_000_000.5),
    ];

    for &(sense, opt, loose_cutoff, tight_cutoff) in cases {
        let int_prob = build_objprop_and_tree_cutoff_mip(sense, opt);
        let cont_prob = to_continuous_obj_var_formulation(&int_prob);
        let leaf_prob = build_integral_leaf_cutoff_mip(sense, opt);

        for (tag, prob) in [
            ("int_tree_objprop", &int_prob),
            ("cont_tree", &cont_prob),
            ("integral_leaf", &leaf_prob),
        ] {
            for threads in [1usize, 2usize] {
                let loose_cfg = SolveConfig {
                    time_limit_s: 15.0,
                    seed: 42,
                    threads,
                    initial_primal_cutoff: Some(loose_cutoff),
                    ..SolveConfig::default()
                };
                let out_loose = solve_mip(prob, &loose_cfg);
                assert_optimal_exact(
                    &format!(
                        "{tag} loose sense={sense:?} opt={opt} cut={loose_cutoff} t={threads}"
                    ),
                    prob,
                    &out_loose,
                    opt,
                    1e-4,
                );

                let tight_cfg = SolveConfig {
                    initial_primal_cutoff: Some(tight_cutoff),
                    ..loose_cfg
                };
                let out_tight = solve_mip(prob, &tight_cfg);
                assert_infeasible_clean(
                    &format!(
                        "{tag} tight sense={sense:?} opt={opt} cut={tight_cutoff} t={threads}"
                    ),
                    &out_tight,
                );
            }
        }
    }
}

#[test]
fn cutoff_only_no_heuristics_exercises_bnb_objprop_strong_branch_and_parallel() {
    let base_min = build_multinode_branching_mip(ObjSense::Minimize, 0.0);
    let min_base_opt = brute_force_opt(&base_min);

    for (sense, target_opt, delta_loose, delta_tight) in [
        (ObjSense::Minimize, 138.0, 1.3e-4, -0.5),
        (ObjSense::Minimize, -238.0, 1e-5, -0.5),
        (ObjSense::Minimize, 1_000_000.0, 0.5, -0.5),
        (ObjSense::Maximize, 138.0, -1.3e-4, 0.5),
        (ObjSense::Maximize, -238.0, -1e-5, 0.5),
        (ObjSense::Maximize, 1_000_000.0, -0.5, 0.5),
    ] {
        let base_opt = if sense == ObjSense::Minimize {
            min_base_opt
        } else {
            -min_base_opt
        };
        let prob = build_multinode_branching_mip(sense, target_opt - base_opt);
        let cont_prob = to_continuous_obj_var_formulation(&prob);
        let objprop_prob = build_objprop_and_tree_cutoff_mip(sense, target_opt);

        for (tag, p) in [
            ("bnb_int", &prob),
            ("bnb_cont", &cont_prob),
            ("bnb_objprop", &objprop_prob),
        ] {
            let map = identity_map(p.num_vars());
            let sp = SearchProblem {
                orig: p,
                reduced: p,
                map: &map,
                initial_conflicts: &[],
            };
            for threads in [1usize, 2usize] {
                let loose_cfg = SearchConfig {
                    time_limit_s: 15.0,
                    seed: 42,
                    threads,
                    verbose: false,
                    enable_strong_branching: true,
                    enable_heuristics: false,
                    max_nodes: None,
                    allow_submip: false,
                    toggles: SolverToggles::default(),
                    lp_method: LpMethod::DualSimplex,
                    shadow_cut_pool: false,
                    initial_primal_cutoff: Some(target_opt + delta_loose),
                };
                let out = run_branch_and_bound(
                    &sp,
                    &loose_cfg,
                    None,
                    Budget::unbounded(),
                    Vec::new(),
                    None,
                );
                assert_eq!(
                    out.status,
                    SolveStatus::Optimal,
                    "{tag} loose sense={sense:?} opt={target_opt} t={threads}: got {:?}",
                    out.status
                );
                let sol = out.solution.as_deref().unwrap_or(&[]);
                let verified = verify_original_solution(p, sol).unwrap_or(f64::NAN);
                assert!(
                    (verified - target_opt).abs() <= 1e-4,
                    "{tag} loose sense={sense:?}: verified={verified} != {target_opt}"
                );

                let tight_cfg = SearchConfig {
                    initial_primal_cutoff: Some(target_opt + delta_tight),
                    ..loose_cfg
                };
                let out_tight = run_branch_and_bound(
                    &sp,
                    &tight_cfg,
                    None,
                    Budget::unbounded(),
                    Vec::new(),
                    None,
                );
                assert_eq!(
                    out_tight.status,
                    SolveStatus::Infeasible,
                    "{tag} tight sense={sense:?} opt={target_opt} t={threads}: got {:?}",
                    out_tight.status
                );
                assert!(out_tight.solution.is_none());
                assert!(out_tight.primal_bound.is_none());
            }
        }
    }
}
