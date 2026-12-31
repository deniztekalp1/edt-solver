//! Comprehensive differential, permutation, adversarial certificate, and paranoia tests for `target_reform`.

mod target_reform_common;

use edt_solver_core::budget::Budget;
use edt_solver_core::paranoia::DebugSolution;
use edt_solver_core::problem::{ObjSense, RowSense};
use edt_solver_core::search::heuristics::verify_original_solution;
use edt_solver_core::search::target_reform::run_target_reform_standalone;
use edt_solver_core::search::target_reform_cert::{
    ExcludedTargetStep, VerifiedTargetBound, build_target_exclusion_cert,
    verify_target_exclusion_certificate,
};
use edt_solver_core::search::target_reform_detect::{
    TargetDir, detect_common_target_model, passes_cheap_screen,
};
use edt_solver_core::solve::{SolveConfig, solve_mip};
use edt_solver_core::stats::SolveStatus;
use edt_solver_core::toggles::{Component, SolverToggles};
use target_reform_common::{
    Rng, SmallSpec, brute_force_optimal_obj, build_cyclic_8x28_wachplan_like,
    build_small_common_target_mip, permute_and_anonymize_mip,
};

fn generate_random_small_spec(seed: u64) -> SmallSpec {
    let mut rng = Rng::new(seed);
    let num_blocks = 2 + rng.gen_usize(2); // 2 or 3 blocks
    let hetero = rng.gen_usize(3) == 0;
    let base_n = 5 + rng.gen_usize(2); // 5 or 6
    let block_sizes: Vec<usize> = (0..num_blocks)
        .map(|b| if hetero && b == 1 { base_n + 1 } else { base_n })
        .collect();
    let min_target_mode = rng.gen_usize(4) == 0;
    let obj_sense = if rng.gen_usize(3) == 0 {
        ObjSense::Maximize
    } else {
        ObjSense::Minimize
    };
    let target_obj = match (obj_sense, min_target_mode) {
        (ObjSense::Minimize, false) | (ObjSense::Maximize, true) => -1.0,
        (ObjSense::Minimize, true) | (ObjSense::Maximize, false) => 1.0,
    };
    let obj_offset = if rng.gen_usize(3) == 0 { 3.0 } else { 0.0 };

    let mut local_windows = Vec::with_capacity(num_blocks);
    for &n in &block_sizes {
        let mut wins = Vec::new();
        let win_len = if n >= 6 { 3 } else { 2 };
        let rhs = 1;
        for i in 0..n {
            let locs: Vec<usize> = (0..win_len).map(|k| (i + k) % n).collect();
            wins.push((locs, rhs));
        }
        local_windows.push(wins);
    }

    let mut fixed_ones = Vec::new();
    let mut fixed_zeros = Vec::new();
    if rng.gen_usize(2) == 0 {
        let f_pos = rng.gen_usize(block_sizes[0]);
        fixed_ones.push((0, f_pos));
    }
    if rng.gen_usize(3) == 0 {
        let f_pos = rng.gen_usize(block_sizes[1]);
        fixed_zeros.push((1, f_pos));
    }

    let min_n = *block_sizes.iter().min().unwrap_or(&5);
    let mut cross_bounds = Vec::new();
    for d in 0..min_n {
        let terms: Vec<(usize, usize)> = (0..num_blocks).map(|b| (b, d)).collect();
        let lb = if rng.gen_usize(2) == 0 { Some(1) } else { None };
        let ub = if rng.gen_usize(2) == 0 {
            Some(i64::try_from(num_blocks).unwrap_or(i64::MAX) - 1)
        } else {
            None
        };
        if lb.is_some() || ub.is_some() {
            cross_bounds.push((terms, lb, ub));
        }
    }

    let mut pair_meets = Vec::new();
    if rng.gen_usize(2) == 0 {
        for u in 0..num_blocks {
            for v in (u + 1)..num_blocks {
                let pairs: Vec<(usize, usize)> = (0..min_n).map(|d| (d, d)).collect();
                pair_meets.push((u, v, pairs));
            }
        }
    }

    let target_lb = if rng.gen_usize(5) == 0 { 2.0 } else { 0.0 };
    let target_ub = if min_target_mode {
        (min_n as f64) - 1.0
    } else {
        min_n as f64
    };

    SmallSpec {
        num_blocks,
        block_sizes,
        obj_sense,
        target_obj,
        obj_offset,
        target_lb,
        target_ub,
        local_windows,
        fixed_ones,
        fixed_zeros,
        cross_bounds,
        pair_meets,
        min_target_mode,
    }
}

#[test]
fn differential_exhaustive_64_generated_instances() {
    let mut feasible_count = 0usize;
    let mut infeasible_count = 0usize;
    let mut detected_count = 0usize;

    for i in 0..64_u64 {
        let spec = generate_random_small_spec(10_000 + i * 97);
        let prob = build_small_common_target_mip(&format!("diff_{i}"), &spec);
        let oracle = brute_force_optimal_obj(&spec);

        let budget = Budget::deterministic(None, None).with_work_limit(Some(10_000_000));
        let toggles = SolverToggles::default();
        let outcome = run_target_reform_standalone(&prob, &toggles, true, 42 + i, budget);
        if outcome.detected {
            detected_count += 1;
        }

        // Verify standalone certified dual bound NEVER cuts off the brute-force optimum!
        if let Some(vb) = outcome.verified_bound {
            match (vb, oracle) {
                (VerifiedTargetBound::Infeasible, Some(opt)) => {
                    assert!(
                        opt.is_nan(),
                        "instance {i}: target_reform falsely certified Infeasible when brute-force opt={opt}"
                    );
                }
                (
                    VerifiedTargetBound::LowerBound {
                        exact_min_bound, ..
                    },
                    Some(opt),
                ) => {
                    let opt_min = match spec.obj_sense {
                        ObjSense::Minimize => opt,
                        ObjSense::Maximize => -opt,
                    };
                    let dual_min = exact_min_bound.to_f64_down();
                    assert!(
                        dual_min <= opt_min + 1e-9,
                        "instance {i}: certified min dual {dual_min} > brute-force min opt {opt_min}"
                    );
                }
                _ => {}
            }
        }
        if let Some(sol) = &outcome.primal_solution {
            let v_obj = verify_original_solution(&prob, sol);
            assert!(
                v_obj.is_some(),
                "instance {i}: standalone primal failed verify_original_solution"
            );
        }

        // Run full `solve_mip` and check 100% exact agreement with brute-force oracle.
        let out = solve_mip(
            &prob,
            &SolveConfig {
                deterministic: true,
                work_limit: Some(20_000_000),
                seed: 42 + i,
                ..SolveConfig::default()
            },
        );
        match oracle {
            None => {
                infeasible_count += 1;
                assert_eq!(
                    out.stats.status,
                    SolveStatus::Infeasible,
                    "instance {i}: expected Infeasible, got {:?}",
                    out.stats.status
                );
            }
            Some(opt) => {
                feasible_count += 1;
                assert_eq!(
                    out.stats.status,
                    SolveStatus::Optimal,
                    "instance {i}: expected Optimal ({opt}), got {:?}",
                    out.stats.status
                );
                let pb = out.stats.primal_bound.unwrap_or(f64::NAN);
                let db = out.stats.dual_bound.unwrap_or(f64::NAN);
                assert!(
                    (pb - opt).abs() <= 1e-6 && (db - opt).abs() <= 1e-6,
                    "instance {i}: opt={opt}, got primal={pb}, dual={db}"
                );
                if let Some(sol) = &out.solution {
                    assert!(verify_original_solution(&prob, &sol.values).is_some());
                } else {
                    assert!(opt.is_nan(), "instance {i}: Optimal without solution");
                }
            }
        }
    }
    assert!(
        feasible_count >= 15 && infeasible_count >= 5 && detected_count == 64,
        "coverage check failed: feasible={feasible_count}, infeasible={infeasible_count}, detected={detected_count}"
    );
}

#[test]
fn permutation_and_anonymization_invariance_on_8x28_cyclic_mip() {
    let base = build_cyclic_8x28_wachplan_like();
    assert!(passes_cheap_screen(&base));
    let base_model = detect_common_target_model(&base);
    assert!(base_model.is_some());
    if let Some(m) = base_model {
        assert_eq!(m.dir, TargetDir::MaxTarget);
        assert_eq!(m.blocks.len(), 8);
        assert_eq!(m.initial_target_bound, 9);
        assert_eq!(m.pair_implications.len(), 28);
    }

    let cfg = SolveConfig {
        deterministic: true,
        work_limit: Some(50_000_000),
        seed: 7,
        ..SolveConfig::default()
    };
    let out_base = solve_mip(&base, &cfg);
    assert_eq!(out_base.stats.status, SolveStatus::Optimal);
    assert_eq!(out_base.stats.primal_bound, Some(-8.0));
    assert_eq!(out_base.stats.dual_bound, Some(-8.0));
    assert_eq!(out_base.stats.nodes, 1);

    // Repeat across 3 completely shuffled + renamed permutations.
    for p_seed in [101_u64, 202, 303] {
        let perm = permute_and_anonymize_mip(&base, p_seed);
        let out = solve_mip(&perm, &cfg);
        assert_eq!(out.stats.status, SolveStatus::Optimal);
        assert_eq!(out.stats.primal_bound, Some(-8.0));
        assert_eq!(out.stats.dual_bound, Some(-8.0));
        assert_eq!(out.stats.nodes, 1);
        assert!(
            out.solution
                .as_ref()
                .is_some_and(|s| verify_original_solution(&perm, &s.values).is_some())
        );
    }

    // Verify exact determinism across two identical runs.
    let out_base_2 = solve_mip(&base, &cfg);
    assert_eq!(out_base.stats.work_units, out_base_2.stats.work_units);
    assert_eq!(out_base.stats.primal_bound, out_base_2.stats.primal_bound);
    assert_eq!(out_base.stats.dual_bound, out_base_2.stats.dual_bound);
}

#[test]
fn adversarial_certificate_replay_rejects_all_tampering() {
    let prob = build_cyclic_8x28_wachplan_like();
    let Some(model) = detect_common_target_model(&prob) else {
        assert!(passes_cheap_screen(&prob), "expected detection on 8x28");
        return;
    };
    let valid_cert = build_target_exclusion_cert(
        &model,
        vec![ExcludedTargetStep {
            target: 9,
            relax_fixed_local: true,
        }],
        8,
    );
    let budget = Budget::deterministic(None, None).with_work_limit(Some(20_000_000));
    let ok = verify_target_exclusion_certificate(&prob, &valid_cert, 250_000, budget);
    assert!(
        matches!(
            ok,
            Some(VerifiedTargetBound::LowerBound {
                certified_target_bound: 8,
                ..
            })
        ),
        "valid cert must pass replay: {ok:?}"
    );

    // 1. Tamper: flip aggregate row sign -> must reject.
    let mut bad_sign = valid_cert.clone();
    bad_sign.blocks[0].agg_rows[0].1 = -bad_sign.blocks[0].agg_rows[0].1;
    assert_eq!(
        verify_target_exclusion_certificate(&prob, &bad_sign, 250_000, budget),
        None
    );

    // 2. Tamper: corrupt multiplier lambda to 0 / negative -> must reject.
    let mut bad_lam = valid_cert.clone();
    bad_lam.blocks[0].agg_rows[0].2 = 0;
    assert_eq!(
        verify_target_exclusion_certificate(&prob, &bad_lam, 250_000, budget),
        None
    );
    bad_lam.blocks[0].agg_rows[0].2 = -1;
    assert_eq!(
        verify_target_exclusion_certificate(&prob, &bad_lam, 250_000, budget),
        None
    );

    // 3. Tamper: remove all pair implications (now T=9 is feasible!) -> must reject.
    let mut no_pairs = valid_cert.clone();
    no_pairs.pair_implications.clear();
    assert_eq!(
        verify_target_exclusion_certificate(&prob, &no_pairs, 250_000, budget),
        None
    );

    // 4. Tamper: flip a variable bound on `prob` (make target continuous) -> must reject.
    let mut bad_prob_cont = prob.clone();
    bad_prob_cont.vars[model.target_col].var_type = edt_solver_core::problem::VarType::Continuous;
    assert_eq!(
        verify_target_exclusion_certificate(&bad_prob_cont, &valid_cert, 250_000, budget),
        None
    );

    // 5. Tamper: flip a block variable upper bound to 2.0 (non-binary) -> must reject.
    let mut bad_prob_ub = prob.clone();
    bad_prob_ub.vars[model.blocks[0].cols[0]].ub = 2.0;
    assert_eq!(
        verify_target_exclusion_certificate(&bad_prob_ub, &valid_cert, 250_000, budget),
        None
    );

    // 6. Tamper: relax a pair implication force row in `prob` -> must reject.
    let mut bad_prob_force = prob.clone();
    if let Some(fr) = valid_cert.pair_implications[0].force_row {
        bad_prob_force.rows[fr].lhs = 0.0;
        assert_eq!(
            verify_target_exclusion_certificate(&bad_prob_force, &valid_cert, 250_000, budget),
            None
        );
    }

    // 7. Tamper: corrupt target row sense in `prob` (`Eq` -> `Le` with wrong direction) -> must reject.
    let mut bad_prob_trow = prob.clone();
    bad_prob_trow.rows[model.blocks[0].target_row].sense = RowSense::Ge;
    assert_eq!(
        verify_target_exclusion_certificate(&bad_prob_trow, &valid_cert, 250_000, budget),
        None
    );

    // 8. Tamper: tight visit budget (`max_visits = 50`) -> must fail closed (None), NEVER claim Infeasible!
    assert_eq!(
        verify_target_exclusion_certificate(&prob, &valid_cert, 50, budget),
        None
    );

    // 9. Tamper: claim stronger target bound `7` without excluding `8` -> must reject.
    let mut fake_bound = valid_cert;
    fake_bound.certified_target_bound = 7;
    assert_eq!(
        verify_target_exclusion_certificate(&prob, &fake_bound, 250_000, budget),
        None
    );
}

#[test]
fn paranoia_mode_accepts_known_optimal_solution_without_cutoff() {
    let prob = build_cyclic_8x28_wachplan_like();
    let base_out = solve_mip(
        &prob,
        &SolveConfig {
            deterministic: true,
            work_limit: Some(50_000_000),
            seed: 17,
            ..SolveConfig::default()
        },
    );
    assert_eq!(base_out.stats.status, SolveStatus::Optimal);
    let Some(sol) = base_out.solution else {
        assert!(base_out.stats.primal_bound.is_none(), "expected solution");
        return;
    };
    assert!(verify_original_solution(&prob, &sol.values).is_some());

    // Re-solve with `DebugSolution` attached (checks dual bounds under `--features paranoia`).
    let dbg_sol = DebugSolution::new(sol.values.clone(), 1e-6).with_orig_values(sol.values);
    let paranoia_out = solve_mip(
        &prob,
        &SolveConfig {
            deterministic: true,
            work_limit: Some(50_000_000),
            seed: 17,
            debug_solution: Some(dbg_sol),
            ..SolveConfig::default()
        },
    );
    assert_eq!(paranoia_out.stats.status, SolveStatus::Optimal);
    assert_eq!(paranoia_out.stats.primal_bound, Some(-8.0));
    assert_eq!(paranoia_out.stats.dual_bound, Some(-8.0));

    // Also test disabling `target_reform` via toggles skips the heuristic record cleanly.
    let mut off_toggles = SolverToggles::default();
    off_toggles.disable(Component::TargetReform);
    let off_out = solve_mip(
        &prob,
        &SolveConfig {
            deterministic: true,
            work_limit: Some(500_000),
            seed: 17,
            toggles: off_toggles,
            ..SolveConfig::default()
        },
    );
    assert!(
        !off_out
            .stats
            .telemetry
            .heuristics
            .contains_key("target_reform")
    );
}
