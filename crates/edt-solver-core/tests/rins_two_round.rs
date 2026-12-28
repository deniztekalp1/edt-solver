//! Unit, determinism, postsolve-projection, and paranoia tests for `Component::RinsTwoRound`.

use edt_solver_core::index::ColIdx;
use edt_solver_core::paranoia::DebugSolution;
use edt_solver_core::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use edt_solver_core::search::heuristics::verify_original_solution;
use edt_solver_core::search::rins_two_round::{RinsTwoRoundConfig, RinsTwoRoundPolicy};
use edt_solver_core::solve::{SolveConfig, solve_mip};
use edt_solver_core::stats::SolveStatus;
use edt_solver_core::toggles::{Component, SolverToggles};

fn make_coupled_binary_mip(name: &str, sense: ObjSense, n: usize, m: usize) -> MipProblem {
    let mut s = 0xD1B5_4A32_D192_ED03u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let sign = match sense {
        ObjSense::Minimize => -1.0,
        ObjSense::Maximize => 1.0,
    };
    let vars: Vec<Variable> = (0..n)
        .map(|j| Variable {
            name: format!("x{j}"),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj: sign * (((next() % 17) + 3) as f64),
        })
        .collect();
    let mut rows = Vec::with_capacity(m);
    for i in 0..m {
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        let mut total_w = 0.0_f64;
        for j in 0..n {
            if (i + j) % 2 == 0 || (next() % 3 == 0) {
                let w = ((next() % 9) + 2) as f64;
                cols.push(ColIdx(j as u32));
                vals.push(w);
                total_w += w;
            }
        }
        rows.push(ConstraintRow {
            name: format!("cap_{i}"),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: (total_w * 0.40).floor(),
            cols,
            vals,
        });
    }
    MipProblem::new(name.to_string(), "obj".to_string(), sense, 0.0, vars, rows)
}

fn make_symmetric_assign_mip() -> MipProblem {
    // 6 interchangeable rows x 4 options (24 binaries) + 4 option capacity rows.
    let num_rows = 6usize;
    let num_opts = 4usize;
    let costs = [1.0, 2.0, 4.0, 7.0];
    let mut vars = Vec::with_capacity(num_rows * num_opts);
    for r in 0..num_rows {
        for (o, &c) in costs.iter().enumerate() {
            vars.push(Variable {
                name: format!("x_{r}_{o}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: c,
            });
        }
    }
    let mut rows = Vec::new();
    for r in 0..num_rows {
        let cols = (0..num_opts)
            .map(|o| ColIdx((r * num_opts + o) as u32))
            .collect();
        rows.push(ConstraintRow {
            name: format!("assign_{r}"),
            sense: RowSense::Eq,
            lhs: 1.0,
            rhs: 1.0,
            cols,
            vals: vec![1.0; num_opts],
        });
    }
    let caps = [2.0, 2.0, 1.0, 3.0];
    for (o, &cap) in caps.iter().enumerate() {
        let cols = (0..num_rows)
            .map(|r| ColIdx((r * num_opts + o) as u32))
            .collect();
        rows.push(ConstraintRow {
            name: format!("opt_cap_{o}"),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: cap,
            cols,
            vals: vec![1.0; num_rows],
        });
    }
    MipProblem::new(
        "sym_assign_rins2".to_string(),
        "obj".to_string(),
        ObjSense::Minimize,
        0.0,
        vars,
        rows,
    )
}

#[test]
fn rins_two_round_is_off_by_default_and_toggle_independent() {
    let def = SolverToggles::default();
    assert!(!def.is_enabled(Component::RinsTwoRound));
    assert!(def.is_enabled(Component::RinsSubmip));

    let isolated =
        SolverToggles::from_cli_csvs(Some("packing_heur,row_aggregation"), Some("rins_two_round"));
    assert!(isolated.is_ok());
    if let Ok(t) = isolated {
        assert!(t.is_enabled(Component::RinsTwoRound));
        assert!(t.is_enabled(Component::RinsSubmip));
        assert!(!t.is_enabled(Component::PackingHeur));
        assert!(!t.is_enabled(Component::RowAggregation));
    }

    let disable_wins = SolverToggles::from_cli_csvs(Some("rins_two_round"), Some("rins_two_round"));
    assert!(disable_wins.is_ok());
    if let Ok(t) = disable_wins {
        assert!(!t.is_enabled(Component::RinsTwoRound));
    }

    let prob = make_coupled_binary_mip("disabled_invariance", ObjSense::Minimize, 36, 8);
    let mut expl_off = SolverToggles::default();
    expl_off.disable(Component::RinsTwoRound);
    let out_off1 = solve_mip(
        &prob,
        &SolveConfig {
            deterministic: true,
            work_limit: Some(5_000_000),
            seed: 42,
            toggles: SolverToggles::default(),
            ..SolveConfig::default()
        },
    );
    let out_off2 = solve_mip(
        &prob,
        &SolveConfig {
            deterministic: true,
            work_limit: Some(5_000_000),
            seed: 42,
            toggles: expl_off,
            ..SolveConfig::default()
        },
    );
    assert!(out_off1.stats.telemetry.rins_two_round.is_empty());
    assert!(
        !out_off1
            .stats
            .telemetry
            .heuristics
            .contains_key("rins_two_round")
    );
    assert_eq!(out_off1.stats.status, out_off2.stats.status);
    assert_eq!(out_off1.stats.primal_bound, out_off2.stats.primal_bound);
    assert_eq!(out_off1.stats.dual_bound, out_off2.stats.dual_bound);
    assert_eq!(out_off1.stats.nodes, out_off2.stats.nodes);
    assert_eq!(out_off1.stats.lp_iters, out_off2.stats.lp_iters);
    assert_eq!(out_off1.stats.work_units, out_off2.stats.work_units);
}

#[test]
fn rins_two_round_is_deterministic_and_verified_across_policies() {
    let prob = make_coupled_binary_mip("rins2_det_50v10", ObjSense::Minimize, 50, 10);
    let policies = [
        RinsTwoRoundPolicy::DisagreementOnly,
        RinsTwoRoundPolicy::DisagreementSupport,
        RinsTwoRoundPolicy::DisagreementSupportSample { sample_pct: 5 },
    ];
    for policy in policies {
        let mut toggles = SolverToggles::default();
        toggles.enable(Component::RinsTwoRound);
        toggles.set_rins_two_round_config(RinsTwoRoundConfig {
            policy,
            round_work_cap: 2_000_000,
            max_nodes: 40,
            ..RinsTwoRoundConfig::default()
        });
        let cfg = SolveConfig {
            deterministic: true,
            work_limit: Some(15_000_000),
            seed: 42,
            toggles,
            ..SolveConfig::default()
        };
        let a = solve_mip(&prob, &cfg);
        let b = solve_mip(&prob, &cfg);
        assert_eq!(a.stats.status, b.stats.status);
        assert_eq!(a.stats.primal_bound, b.stats.primal_bound);
        assert_eq!(a.stats.dual_bound, b.stats.dual_bound);
        assert_eq!(a.stats.nodes, b.stats.nodes);
        assert_eq!(a.stats.lp_iters, b.stats.lp_iters);
        assert_eq!(a.stats.work_units, b.stats.work_units);
        assert_eq!(
            a.stats.telemetry.rins_two_round.len(),
            b.stats.telemetry.rins_two_round.len()
        );
        if let Some(sol) = a.solution.as_ref() {
            let v = verify_original_solution(&prob, &sol.values);
            assert!(v.is_some(), "solution failed original verification");
            assert!((v.unwrap_or(f64::NAN) - sol.obj_value).abs() <= 1e-6);
        }
    }
}

#[test]
fn rins_two_round_composes_cleanly_with_row_aggregation_and_preserves_optimum() {
    let prob = make_symmetric_assign_mip();
    // Known optimum: 2*1 + 2*2 + 1*4 + 1*7 = 17.0.
    let mut toggles = SolverToggles::default();
    toggles.enable(Component::RowAggregation);
    toggles.enable(Component::RinsTwoRound);
    toggles.set_rins_two_round_config(RinsTwoRoundConfig {
        policy: RinsTwoRoundPolicy::DisagreementSupportSample { sample_pct: 5 },
        ..RinsTwoRoundConfig::default()
    });
    let out = solve_mip(
        &prob,
        &SolveConfig {
            deterministic: true,
            seed: 42,
            toggles,
            ..SolveConfig::default()
        },
    );
    assert_eq!(out.stats.status, SolveStatus::Optimal);
    let primal = out.stats.primal_bound.unwrap_or(f64::NAN);
    let dual = out.stats.dual_bound.unwrap_or(f64::NAN);
    assert!((primal - 17.0).abs() <= 1e-6, "got primal {primal}");
    assert!((dual - 17.0).abs() <= 1e-6, "got dual {dual}");
    if let Some(sol) = out.solution.as_ref() {
        let verified = verify_original_solution(&prob, &sol.values);
        assert!(verified.is_some());
        assert!((verified.unwrap_or(f64::NAN) - 17.0).abs() <= 1e-6);
    }
}

#[test]
fn rins_two_round_respects_paranoia_debug_solution_and_never_corrupts_bounds() {
    for sense in [ObjSense::Minimize, ObjSense::Maximize] {
        let prob = make_coupled_binary_mip("rins2_paranoia", sense, 28, 6);
        let ref_out = solve_mip(
            &prob,
            &SolveConfig {
                deterministic: true,
                seed: 42,
                ..SolveConfig::default()
            },
        );
        assert_eq!(ref_out.stats.status, SolveStatus::Optimal);
        let Some(ref_sol) = ref_out.solution.as_ref() else {
            assert!(ref_out.solution.is_some());
            return;
        };
        let dbg = DebugSolution::new(ref_sol.values.clone(), 1e-6);

        for (policy, use_pre_cut_lp, retry_on_miss) in [
            (RinsTwoRoundPolicy::DisagreementOnly, false, false),
            (RinsTwoRoundPolicy::DisagreementOnly, true, false),
            (RinsTwoRoundPolicy::DisagreementSupport, false, false),
            (
                RinsTwoRoundPolicy::DisagreementSupportSample { sample_pct: 5 },
                false,
                true,
            ),
        ] {
            let mut toggles = SolverToggles::default();
            toggles.enable(Component::RinsTwoRound);
            toggles.set_rins_two_round_config(RinsTwoRoundConfig {
                policy,
                use_pre_cut_lp,
                retry_on_miss,
                round_work_cap: 5_000_000,
                max_nodes: 40,
                ..RinsTwoRoundConfig::default()
            });
            let out = solve_mip(
                &prob,
                &SolveConfig {
                    deterministic: true,
                    seed: 42,
                    debug_solution: Some(dbg.clone()),
                    toggles,
                    ..SolveConfig::default()
                },
            );
            assert_eq!(out.stats.status, SolveStatus::Optimal);
            let p = out.stats.primal_bound.unwrap_or(f64::NAN);
            let d = out.stats.dual_bound.unwrap_or(f64::NAN);
            assert!(
                (p - ref_sol.obj_value).abs() <= 1e-6,
                "primal mismatch: got {p}, expected {}",
                ref_sol.obj_value
            );
            assert!(
                (d - ref_sol.obj_value).abs() <= 1e-6,
                "dual mismatch: got {d}, expected {}",
                ref_sol.obj_value
            );
        }
    }
}
