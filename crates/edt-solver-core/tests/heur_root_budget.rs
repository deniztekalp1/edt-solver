//! Integration, determinism, and soundness tests for `Component::HeurRootBudget`.

use edt_solver_core::index::ColIdx;
use edt_solver_core::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use edt_solver_core::search::heuristics::verify_original_solution;
use edt_solver_core::solve::{SolveConfig, solve_mip};
use edt_solver_core::stats::SolveStatus;
use edt_solver_core::toggles::{Component, SolverToggles};

fn make_coupled_mixed_mip(name: &str, sense: ObjSense, n_bin: usize, m: usize) -> MipProblem {
    let mut s = 0x517C_C1B7_2722_0A95u64;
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
    let n_cont = 4usize;
    let mut vars: Vec<Variable> = (0..n_bin)
        .map(|j| Variable {
            name: format!("x{j}"),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj: sign * (((next() % 19) + 4) as f64),
        })
        .collect();
    for k in 0..n_cont {
        vars.push(Variable {
            name: format!("y{k}"),
            var_type: VarType::Continuous,
            lb: 0.0,
            ub: 5.0,
            obj: -sign * 0.5,
        });
    }
    let mut rows = Vec::with_capacity(m + n_cont);
    for i in 0..m {
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        let mut total_w = 0.0_f64;
        for j in 0..n_bin {
            if (i + j) % 2 == 0 || (next() % 3 == 0) {
                let w = ((next() % 11) + 2) as f64;
                cols.push(ColIdx(j as u32));
                vals.push(w);
                total_w += w;
            }
        }
        let y_col = n_bin + (i % n_cont);
        cols.push(ColIdx(y_col as u32));
        vals.push(-1.5);
        rows.push(ConstraintRow {
            name: format!("cap_{i}"),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: (total_w * 0.38).floor(),
            cols,
            vals,
        });
    }
    for k in 0..n_cont {
        rows.push(ConstraintRow {
            name: format!("link_{k}"),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 0.0,
            cols: vec![ColIdx((n_bin + k) as u32), ColIdx(k as u32)],
            vals: vec![1.0, -3.0],
        });
    }
    MipProblem::new(name.to_string(), "obj".to_string(), sense, 0.0, vars, rows)
}

#[test]
fn heur_root_budget_default_off_matches_explicit_disable() {
    let prob = make_coupled_mixed_mip("heur_root_budget_off", ObjSense::Minimize, 32, 8);
    let out_def = solve_mip(
        &prob,
        &SolveConfig {
            deterministic: true,
            work_limit: Some(5_000_000),
            seed: 42,
            ..SolveConfig::default()
        },
    );
    let mut expl_off = SolverToggles::default();
    expl_off.disable(Component::HeurRootBudget);
    let out_off = solve_mip(
        &prob,
        &SolveConfig {
            deterministic: true,
            work_limit: Some(5_000_000),
            seed: 42,
            toggles: expl_off,
            ..SolveConfig::default()
        },
    );
    assert_eq!(out_def.stats.status, out_off.stats.status);
    assert_eq!(out_def.stats.primal_bound, out_off.stats.primal_bound);
    assert_eq!(out_def.stats.dual_bound, out_off.stats.dual_bound);
    assert_eq!(out_def.stats.nodes, out_off.stats.nodes);
    assert_eq!(out_def.stats.lp_iters, out_off.stats.lp_iters);
    assert_eq!(out_def.stats.work_units, out_off.stats.work_units);
}

#[test]
fn heur_root_budget_solves_verified_and_deterministic_across_repeated_runs() {
    let toggles = SolverToggles::from_cli_csvs(None, Some("heur_root_budget"));
    assert!(toggles.is_ok());
    let Ok(toggles) = toggles else {
        return;
    };
    assert!(toggles.is_enabled(Component::HeurRootBudget));

    for (name, sense) in [
        ("heur_root_budget_min", ObjSense::Minimize),
        ("heur_root_budget_max", ObjSense::Maximize),
    ] {
        let prob = make_coupled_mixed_mip(name, sense, 28, 7);
        let base_out = solve_mip(
            &prob,
            &SolveConfig {
                deterministic: true,
                seed: 42,
                ..SolveConfig::default()
            },
        );
        assert_eq!(base_out.stats.status, SolveStatus::Optimal);

        let cfg = SolveConfig {
            deterministic: true,
            seed: 42,
            toggles: toggles.clone(),
            ..SolveConfig::default()
        };
        let out_a = solve_mip(&prob, &cfg);
        let out_b = solve_mip(&prob, &cfg);

        assert_eq!(out_a.stats.status, SolveStatus::Optimal);
        assert_eq!(out_a.stats.status, out_b.stats.status);
        assert_eq!(out_a.stats.nodes, out_b.stats.nodes);
        assert_eq!(out_a.stats.lp_iters, out_b.stats.lp_iters);
        assert_eq!(out_a.stats.work_units, out_b.stats.work_units);
        assert_eq!(out_a.stats.primal_bound, out_b.stats.primal_bound);
        assert_eq!(out_a.stats.dual_bound, out_b.stats.dual_bound);

        let sol = out_a.solution.as_ref();
        assert!(sol.is_some());
        if let Some(sol) = sol {
            let verified_obj = verify_original_solution(&prob, &sol.values);
            assert!(verified_obj.is_some());
            if let (Some(v_obj), Some(p_obj), Some(base_obj)) = (
                verified_obj,
                out_a.stats.primal_bound,
                base_out.stats.primal_bound,
            ) {
                assert!((v_obj - p_obj).abs() < 1e-6);
                assert!((p_obj - base_obj).abs() < 1e-6);
            }
        }
    }
}

#[test]
fn heur_root_budget_work_limited_repeatability_and_verified_primal() {
    let toggles = SolverToggles::from_cli_csvs(None, Some("heur_root_budget"));
    assert!(toggles.is_ok());
    let Ok(toggles) = toggles else {
        return;
    };
    let prob = make_coupled_mixed_mip("heur_root_budget_worklim", ObjSense::Minimize, 40, 10);
    let cfg = SolveConfig {
        deterministic: true,
        work_limit: Some(8_000_000),
        seed: 7,
        toggles,
        ..SolveConfig::default()
    };
    let out_a = solve_mip(&prob, &cfg);
    let out_b = solve_mip(&prob, &cfg);

    assert_eq!(out_a.stats.status, out_b.stats.status);
    assert_eq!(out_a.stats.nodes, out_b.stats.nodes);
    assert_eq!(out_a.stats.lp_iters, out_b.stats.lp_iters);
    assert_eq!(out_a.stats.work_units, out_b.stats.work_units);
    assert_eq!(out_a.stats.primal_bound, out_b.stats.primal_bound);
    assert_eq!(out_a.stats.dual_bound, out_b.stats.dual_bound);

    if let Some(sol) = out_a.solution.as_ref() {
        let verified_obj = verify_original_solution(&prob, &sol.values);
        assert!(verified_obj.is_some());
        if let (Some(v_obj), Some(p_obj)) = (verified_obj, out_a.stats.primal_bound) {
            assert!((v_obj - p_obj).abs() < 1e-6);
        }
    }
}
