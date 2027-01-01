//! Regression tests verifying `--debug-solution` parity and paranoia soundness on `.mps` fixtures.

use std::path::PathBuf;

use edt_solver_core::paranoia::DebugSolution;
use edt_solver_core::presolve::presolve_mip;
use edt_solver_core::search::heuristics::verify_original_solution;
use edt_solver_core::solve::{SolveConfig, solve_mip};
use edt_solver_core::stats::SolveStatus;
use edt_solver_core::toggles::{Component, SolverToggles};
use edt_solver_mps::read_mps_file;

#[test]
fn probe_lift_lost_term_mps_presolve_parity_and_paranoia_solve() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mps_path = manifest_dir
        .join("..")
        .join("..")
        .join("tests")
        .join("regressions")
        .join("probe_lift_lost_term.mps");
    let parsed = read_mps_file(&mps_path);
    assert!(
        parsed.is_ok(),
        "failed to parse {}: {:?}",
        mps_path.display(),
        parsed.err()
    );
    let Ok(prob) = parsed else {
        return;
    };

    let mut vals = vec![0.0_f64; prob.num_vars()];
    for (j, v) in prob.vars.iter().enumerate() {
        if matches!(v.name.as_str(), "v0" | "v1" | "v7") {
            vals[j] = 1.0;
        }
    }
    let dbg = DebugSolution::new(vals, 1e-6);

    let pre_none = presolve_mip(&prob, None);
    let pre_dbg = presolve_mip(&prob, Some(&dbg));
    assert_eq!(pre_none.status, pre_dbg.status);
    assert_eq!(pre_none.reduced.num_vars(), pre_dbg.reduced.num_vars());
    assert_eq!(pre_none.reduced.num_rows(), pre_dbg.reduced.num_rows());
    assert_eq!(
        pre_none.reduced.obj_offset.to_bits(),
        pre_dbg.reduced.obj_offset.to_bits()
    );
    assert_eq!(pre_none.stats.vars_fixed, pre_dbg.stats.vars_fixed);
    assert_eq!(
        pre_none.stats.vars_substituted,
        pre_dbg.stats.vars_substituted
    );
    assert_eq!(pre_none.stats.rows_removed, pre_dbg.stats.rows_removed);

    let out = solve_mip(
        &prob,
        &SolveConfig {
            debug_solution: Some(dbg),
            ..SolveConfig::default()
        },
    );
    assert_eq!(out.stats.status, SolveStatus::Optimal);
    let obj = out.stats.primal_bound.unwrap_or(f64::NAN);
    assert!((obj - 11.0).abs() <= 1e-6, "expected opt 11.0, got {obj}");
}

#[test]
fn mps_parser_regressions_solve_to_expected_outcomes() {
    let reg_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("regressions");

    let cases: &[(&str, SolveStatus, Option<f64>)] = &[
        ("mps_mi_unbounded_up.mps", SolveStatus::Optimal, Some(-5.0)),
        ("mps_nameless_bounds.mps", SolveStatus::Optimal, Some(-8.0)),
        ("mps_large_inf_bound.mps", SolveStatus::Unbounded, None),
        ("mps_neg_up_infeasible.mps", SolveStatus::Infeasible, None),
        (
            "sub_int_tol_leaf_unknown.mps",
            SolveStatus::Optimal,
            Some(-0.75),
        ),
        (
            "single_lock_tiny_unfavorable_cost.mps",
            SolveStatus::Optimal,
            Some(100.0),
        ),
        ("vub_dual_agg_pos.mps", SolveStatus::Optimal, Some(-1.0)),
        (
            "vub_dual_agg_neg_tiny_cost.mps",
            SolveStatus::Optimal,
            Some(0.0),
        ),
        (
            "vub_dual_agg_scaled_cancellation.mps",
            SolveStatus::Optimal,
            Some(-5.0),
        ),
        (
            "implications_scaled_cancellation.mps",
            SolveStatus::Optimal,
            Some(-4.5),
        ),
        (
            "coeff_lift_scaled_cancellation.mps",
            SolveStatus::Optimal,
            Some(-10.0),
        ),
    ];

    for &(file, expected_status, expected_obj) in cases {
        let path = reg_dir.join(file);
        let prob = read_mps_file(&path);
        assert!(prob.is_ok(), "failed to parse {file}: {:?}", prob.err());
        let Ok(prob) = prob else {
            continue;
        };
        let out = solve_mip(&prob, &SolveConfig::default());
        assert_eq!(
            out.stats.status, expected_status,
            "{file}: expected {expected_status:?}, got {:?}",
            out.stats.status
        );
        if let Some(exp) = expected_obj {
            let got = out.stats.primal_bound.unwrap_or(f64::NAN);
            assert!(
                (got - exp).abs() <= 1e-6,
                "{file}: expected obj {exp}, got {got}"
            );
        }
    }
}

#[test]
fn scaled_cancellation_presolve_regressions_preserve_paranoia_witnesses() {
    let reg_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("regressions");
    let cases: &[(&str, &[&str], f64)] = &[
        (
            "vub_dual_agg_scaled_cancellation.mps",
            &["X1", "X2", "X4", "X5"],
            -5.0,
        ),
        ("implications_scaled_cancellation.mps", &["Y", "Z"], -4.5),
    ];
    for &(file, ones, expected_obj) in cases {
        let parsed = read_mps_file(&reg_dir.join(file));
        assert!(parsed.is_ok(), "failed to parse {file}: {:?}", parsed.err());
        let Ok(prob) = parsed else {
            continue;
        };
        let vals: Vec<f64> = prob
            .vars
            .iter()
            .map(|v| f64::from(u8::from(ones.contains(&v.name.as_str()))))
            .collect();
        let dbg = DebugSolution::new(vals, 1e-6);
        let out = solve_mip(
            &prob,
            &SolveConfig {
                debug_solution: Some(dbg),
                ..SolveConfig::default()
            },
        );
        assert_eq!(out.stats.status, SolveStatus::Optimal, "{file}");
        let got = out.stats.primal_bound.unwrap_or(f64::NAN);
        assert!(
            (got - expected_obj).abs() <= 1e-6,
            "{file}: expected {expected_obj}, got {got}"
        );
    }
}

#[test]
fn deep_bnb_fixtures_pass_paranoia_and_repeatability_under_incremental_plunge() {
    let tier0_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("benchmarks")
        .join("tier0_fixtures");
    let cases: &[(&str, SolveStatus, Option<f64>)] = &[
        ("bnb_multi_knapsack.mps", SolveStatus::Optimal, Some(-361.0)),
        (
            "bnb_general_int_branch.mps",
            SolveStatus::Optimal,
            Some(-224.0),
        ),
        ("bnb_pigeonhole_infeas.mps", SolveStatus::Infeasible, None),
    ];
    for &(file, expected_status, expected_obj) in cases {
        let parsed = read_mps_file(&tier0_dir.join(file));
        assert!(parsed.is_ok(), "failed to parse {file}: {:?}", parsed.err());
        let Ok(prob) = parsed else {
            continue;
        };
        for disable_heur in [true, false] {
            let mut toggles = SolverToggles::default();
            if disable_heur {
                for c in [
                    Component::Rounding,
                    Component::Diving,
                    Component::FeasJump,
                    Component::LocalMip,
                    Component::Rens,
                    Component::RinsDive,
                    Component::RinsSubmip,
                ] {
                    toggles.disable(c);
                }
            }
            let cfg = SolveConfig {
                seed: 42,
                threads: 1,
                deterministic: true,
                toggles,
                ..SolveConfig::default()
            };
            let out_a = solve_mip(&prob, &cfg);
            let out_b = solve_mip(&prob, &cfg);
            assert_eq!(out_a.stats.status, expected_status, "{file}");
            assert_eq!(out_a.stats.nodes, out_b.stats.nodes, "{file}");
            assert_eq!(out_a.stats.lp_iters, out_b.stats.lp_iters, "{file}");
            assert_eq!(out_a.stats.primal_bound, out_b.stats.primal_bound, "{file}");
            assert_eq!(out_a.stats.dual_bound, out_b.stats.dual_bound, "{file}");
            if let Some(exp) = expected_obj {
                let got = out_a.stats.primal_bound.unwrap_or(f64::NAN);
                assert!(
                    (got - exp).abs() <= 1e-6,
                    "{file}: expected {exp}, got {got}"
                );
                assert!(out_a.solution.is_some(), "{file}: missing optimal solution");
                if let Some(sol) = out_a.solution {
                    let dbg = DebugSolution::new(sol.values, 1e-6);
                    let out_p = solve_mip(
                        &prob,
                        &SolveConfig {
                            debug_solution: Some(dbg),
                            ..cfg
                        },
                    );
                    assert_eq!(out_p.stats.status, SolveStatus::Optimal, "{file} paranoia");
                    let got_p = out_p.stats.primal_bound.unwrap_or(f64::NAN);
                    assert!((got_p - exp).abs() <= 1e-6, "{file} paranoia obj");
                }
            }
        }
    }
}

#[test]
fn bigm_pivot_leaf_is_not_reported_infeasible() {
    let mps_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/regressions/bigm_pivot_leaf_infeasible.mps");
    let parsed = read_mps_file(&mps_path);
    assert!(parsed.is_ok(), "failed to parse: {:?}", parsed.err());
    let Ok(prob) = parsed else {
        return;
    };
    let vals: Vec<f64> = prob
        .vars
        .iter()
        .map(|v| if v.name == "x5" { 6493.0 } else { 0.0 })
        .collect();
    assert!(verify_original_solution(&prob, &vals).is_some());
    for seed in 1..=3 {
        let out = solve_mip(
            &prob,
            &SolveConfig {
                seed,
                ..SolveConfig::default()
            },
        );
        assert_ne!(out.stats.status, SolveStatus::Infeasible, "seed {seed}");
        assert!(out.stats.primal_bound.is_some(), "seed {seed}: no solution");
    }
}

#[test]
fn bigm_false_infeasible_does_not_become_a_false_optimum() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/regressions");
    for (file, optimum) in [
        ("bigm_restart_false_optimum.mps", 768_655.4),
        ("bigm_tree_false_optimum.mps", 866_154.0),
    ] {
        let parsed = read_mps_file(&dir.join(file));
        assert!(parsed.is_ok(), "failed to parse {file}: {:?}", parsed.err());
        let Ok(prob) = parsed else {
            continue;
        };
        let config = SolveConfig {
            seed: 1,
            ..SolveConfig::default()
        };
        let out = solve_mip(&prob, &config);
        assert_eq!(out.stats.status, SolveStatus::Optimal, "{file}");
        let got = out.stats.primal_bound.unwrap_or(f64::NAN);
        assert!(
            (got - optimum).abs() <= 1e-6 * optimum,
            "{file}: expected {optimum}, got {got}"
        );
    }
}

#[test]
fn large_offset_lattice_false_opt_mps_finds_true_optimum() {
    let mps_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/regressions/large_offset_lattice_false_opt.mps");
    let parsed = read_mps_file(&mps_path);
    assert!(parsed.is_ok(), "failed to parse: {:?}", parsed.err());
    let Ok(prob) = parsed else {
        return;
    };
    let out = solve_mip(
        &prob,
        &SolveConfig {
            seed: 42,
            ..SolveConfig::default()
        },
    );
    assert_eq!(out.stats.status, SolveStatus::Optimal);
    let primal = out.stats.primal_bound.unwrap_or(f64::NAN);
    let dual = out.stats.dual_bound.unwrap_or(f64::NAN);
    assert!(
        (primal - 1_000_021.0).abs() <= 1e-6,
        "expected primal 1000021.0, got {primal} (dual={dual})"
    );
    assert!(
        dual <= 1_000_021.0 + 1e-6,
        "expected dual <= 1000021.0, got {dual}"
    );
}

#[test]
fn sp_probing_fixed_scale_tol_regression_finds_true_optimum() {
    let mps_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/regressions/sp_probing_fixed_scale_tol.mps");
    let parsed = read_mps_file(&mps_path);
    assert!(parsed.is_ok(), "failed to parse: {:?}", parsed.err());
    let Ok(prob) = parsed else {
        return;
    };

    let vals: Vec<f64> = prob
        .vars
        .iter()
        .map(|v| f64::from(u8::from(matches!(v.name.as_str(), "XFIX" | "Z1" | "Y"))))
        .collect();
    assert!(
        verify_original_solution(&prob, &vals).is_some(),
        "witness solution must be feasible"
    );
    let dbg = DebugSolution::new(vals, 1e-6);

    let out_paranoia = solve_mip(
        &prob,
        &SolveConfig {
            seed: 42,
            debug_solution: Some(dbg),
            ..SolveConfig::default()
        },
    );
    assert_eq!(out_paranoia.stats.status, SolveStatus::Optimal);
    let got_p = out_paranoia.stats.primal_bound.unwrap_or(f64::NAN);
    assert!(
        (got_p - (-10.0)).abs() <= 1e-6,
        "paranoia solve expected -10.0, got {got_p}"
    );

    let out = solve_mip(
        &prob,
        &SolveConfig {
            seed: 42,
            ..SolveConfig::default()
        },
    );
    assert_eq!(out.stats.status, SolveStatus::Optimal);
    let primal = out.stats.primal_bound.unwrap_or(f64::NAN);
    let dual = out.stats.dual_bound.unwrap_or(f64::NAN);
    assert!(
        (primal - (-10.0)).abs() <= 1e-6,
        "expected primal -10.0, got {primal} (dual={dual})"
    );
    assert!(dual <= -10.0 + 1e-6, "expected dual <= -10.0, got {dual}");
}

#[test]
fn vub_tiny_coeff_large_range_regression_preserves_true_optimum() {
    let mps_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/regressions/vub_tiny_coeff_large_range.mps");
    let parsed = read_mps_file(&mps_path);
    assert!(parsed.is_ok(), "failed to parse: {:?}", parsed.err());
    let Ok(prob) = parsed else {
        return;
    };

    let vals: Vec<f64> = prob
        .vars
        .iter()
        .map(|v| match v.name.as_str() {
            "Y0" => 2.0,
            "Y1" => 3.0,
            "S" => 2e12,
            "Z1" => 1.0,
            _ => 0.0,
        })
        .collect();
    let verified = verify_original_solution(&prob, &vals);
    assert!(
        verified.is_some_and(|obj| (obj - (-8.0)).abs() <= 1e-6),
        "witness solution must be feasible at -8.0, got {verified:?}"
    );

    let configs: &[(&str, &[Component])] = &[
        ("default", &[]),
        ("flow_cover_only", &[Component::Cmir]),
        ("cmir_only", &[Component::FlowCover]),
        ("neither", &[Component::Cmir, Component::FlowCover]),
    ];
    for &(label, disabled) in configs {
        let mut toggles = SolverToggles::default();
        for &c in disabled {
            toggles.disable(c);
        }
        let out = solve_mip(
            &prob,
            &SolveConfig {
                seed: 42,
                toggles,
                debug_solution: Some(DebugSolution::new(vals.clone(), 1e-6)),
                ..SolveConfig::default()
            },
        );
        assert_eq!(out.stats.status, SolveStatus::Optimal, "{label}");
        let primal = out.stats.primal_bound.unwrap_or(f64::NAN);
        let dual = out.stats.dual_bound.unwrap_or(f64::NAN);
        assert!(
            (primal - (-8.0)).abs() <= 1e-5,
            "{label}: expected primal -8.0, got {primal} (dual={dual})"
        );
        assert!(
            dual <= -8.0 + 1e-5,
            "{label}: invalid dual bound {dual} > -8.0"
        );
    }
}

#[test]
fn tiny_coeff_singleton_sub_mps_preserves_true_optimum() {
    let mps_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("regressions")
        .join("tiny_coeff_singleton_sub.mps");
    let parsed = read_mps_file(&mps_path);
    assert!(
        parsed.is_ok(),
        "failed to parse {}: {:?}",
        mps_path.display(),
        parsed.err()
    );
    let Ok(prob) = parsed else {
        return;
    };

    let vals: Vec<f64> = prob
        .vars
        .iter()
        .map(|v| match v.name.as_str() {
            "X0" => 1e10,
            "X1" => 1.0,
            _ => 0.0,
        })
        .collect();
    let verified = verify_original_solution(&prob, &vals);
    assert!(
        verified.is_some_and(|obj| (obj - (-3.0)).abs() <= 1e-6),
        "witness must be feasible at -3.0, got {verified:?}"
    );

    let out = solve_mip(
        &prob,
        &SolveConfig {
            seed: 42,
            debug_solution: Some(DebugSolution::new(vals, 1e-6)),
            ..SolveConfig::default()
        },
    );
    assert_eq!(out.stats.status, SolveStatus::Optimal);
    let primal = out.stats.primal_bound.unwrap_or(f64::NAN);
    let dual = out.stats.dual_bound.unwrap_or(f64::NAN);
    assert!(
        (primal - (-3.0)).abs() <= 1e-5,
        "expected primal -3.0, got {primal} (dual={dual})"
    );
    assert!(dual <= -3.0 + 1e-5, "invalid dual bound {dual} > -3.0");
}
