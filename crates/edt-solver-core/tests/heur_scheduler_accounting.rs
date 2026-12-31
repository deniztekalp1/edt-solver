//! Behavioral regression tests for `#138`:
//! - Bug A: disabled heuristic components must never mutate scheduler state or trigger
//!   downstream heuristics via synthetic zero-yield failures.
//! - Bug B: in-tree LNS (`rins_submip` / crossover + `polish_2opt`) must strictly respect
//!   the remaining admissible LP-iteration share (`<= 15%` LNS, `<= 18%` global).

use edt_solver_core::index::ColIdx;
use edt_solver_core::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use edt_solver_core::solve::{SolveConfig, solve_mip};
use edt_solver_core::stats::HeurPhase;
use edt_solver_core::toggles::SolverToggles;

/// Builds a market-split MIP (`min sum(s_i^+ + s_i^-)` s.t. `A x - s^+ + s^- = b`) whose LP
/// relaxation has dual bound 0 and whose integer solutions have strictly positive slack (100%
/// open gap), reliably exercising in-tree LNS and post-incumbent heuristics.
fn make_market_split_mip(name: &str, n_bin: usize, m: usize, seed: u64) -> MipProblem {
    let mut s = seed;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut vars: Vec<Variable> = (0..n_bin)
        .map(|j| Variable {
            name: format!("x{j}"),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj: 0.0,
        })
        .collect();
    for i in 0..m {
        vars.push(Variable {
            name: format!("sp_{i}"),
            var_type: VarType::Continuous,
            lb: 0.0,
            ub: 1e6,
            obj: 1.0,
        });
        vars.push(Variable {
            name: format!("sm_{i}"),
            var_type: VarType::Continuous,
            lb: 0.0,
            ub: 1e6,
            obj: 1.0,
        });
    }
    let mut rows = Vec::with_capacity(m);
    for i in 0..m {
        let mut cols = Vec::with_capacity(n_bin + 2);
        let mut vals = Vec::with_capacity(n_bin + 2);
        let mut sum_a = 0u64;
        for j in 0..n_bin {
            let a = (next() % 99) + 1;
            cols.push(ColIdx(j as u32));
            vals.push(a as f64);
            sum_a += a;
        }
        let sp = n_bin + 2 * i;
        let sm = sp + 1;
        cols.push(ColIdx(sp as u32));
        vals.push(-1.0);
        cols.push(ColIdx(sm as u32));
        vals.push(1.0);
        let rhs = (sum_a / 2) as f64;
        rows.push(ConstraintRow {
            name: format!("ms_{i}"),
            sense: RowSense::Eq,
            lhs: rhs,
            rhs,
            cols,
            vals,
        });
    }
    MipProblem::new(
        name.to_string(),
        "obj".to_string(),
        ObjSense::Minimize,
        0.0,
        vars,
        rows,
    )
}

#[test]
fn disabling_rins_submip_never_triggers_synthetic_post_incumbent_diving() {
    let prob = make_market_split_mip("ms_bug_a", 34, 4, 0xCAFE_BABE_1234_5678);
    let toggles = SolverToggles::from_disable_csv("rins_submip");
    assert!(toggles.is_ok());
    let Ok(toggles) = toggles else {
        return;
    };
    let cfg = SolveConfig {
        deterministic: true,
        lp_iter_limit: Some(25_000),
        seed: 42,
        toggles,
        ..SolveConfig::default()
    };
    let out = solve_mip(&prob, &cfg);
    assert!(
        out.stats.primal_bound.is_some(),
        "test fixture must have an incumbent so tree LNS/post-incumbent paths are reachable"
    );
    assert!(
        out.stats.nodes >= 16 && out.stats.lp_iters >= 15_000,
        "test fixture must reach tree search past post-incumbent cooldown (nodes={}, lp_iters={})",
        out.stats.nodes,
        out.stats.lp_iters
    );
    assert!(
        !out.stats.telemetry.heuristics.contains_key("rins_submip"),
        "disabled rins_submip must have zero recorded calls"
    );
    let tree_diving_calls: usize = out
        .stats
        .telemetry
        .heur_calls
        .iter()
        .filter(|c| c.phase == HeurPhase::Tree && c.component == "diving")
        .count();
    assert_eq!(
        tree_diving_calls, 0,
        "disabling rins_submip must not fabricate zero_yield failures that trigger post-incumbent tree diving"
    );
}

#[test]
fn tree_lns_strictly_respects_remaining_lp_share_cap() {
    let prob = make_market_split_mip("ms_bug_b", 140, 35, 0xDEAD_BEEF_9876_5432);
    let cfg = SolveConfig {
        deterministic: true,
        node_limit: Some(260),
        seed: 42,
        ..SolveConfig::default()
    };
    let out = solve_mip(&prob, &cfg);
    let tree_rins_calls: Vec<_> = out
        .stats
        .telemetry
        .heur_calls
        .iter()
        .filter(|c| c.phase == HeurPhase::Tree && c.component == "rins_submip")
        .collect();
    assert!(
        !tree_rins_calls.is_empty(),
        "test fixture must actually invoke tree rins_submip (nodes={}, lp_iters={})",
        out.stats.nodes,
        out.stats.lp_iters
    );
    let lns_lp_iters: u64 = out
        .stats
        .telemetry
        .heur_calls
        .iter()
        .filter(|c| {
            c.phase == HeurPhase::Tree
                && (c.component == "rins_submip" || c.component == "polish_2opt")
        })
        .map(|c| c.lp_iters_used)
        .sum();
    let tree_heur_lp_iters: u64 = out
        .stats
        .telemetry
        .heur_calls
        .iter()
        .filter(|c| c.phase == HeurPhase::Tree)
        .map(|c| c.lp_iters_used)
        .sum();
    let total_lp = out.stats.lp_iters;
    assert!(
        u128::from(lns_lp_iters) * 100 <= u128::from(total_lp) * 15,
        "tree LNS LP iters ({lns_lp_iters}) exceeded strict 15% cap of total LP iters ({total_lp}, {:.2}%)",
        100.0 * (lns_lp_iters as f64) / (total_lp.max(1) as f64)
    );
    assert!(
        u128::from(tree_heur_lp_iters) * 100 <= u128::from(total_lp) * 18,
        "aggregate tree heuristic LP iters ({tree_heur_lp_iters}) exceeded strict 18% cap of total LP iters ({total_lp}, {:.2}%)",
        100.0 * (tree_heur_lp_iters as f64) / (total_lp.max(1) as f64)
    );
}

#[test]
fn disabling_tree_heuristics_records_zero_calls_and_is_invariant_to_adaptive_fix_rate() {
    let prob = make_market_split_mip("ms_disable_invariance", 34, 4, 0xCAFE_BABE_1234_5678);
    let toggles_no_rins = SolverToggles::from_disable_csv("rins_submip");
    let toggles_no_rins_or_adapt =
        SolverToggles::from_disable_csv("rins_submip,heur_adaptive_fix_rate");
    assert!(toggles_no_rins.is_ok() && toggles_no_rins_or_adapt.is_ok());
    let (Ok(toggles_no_rins), Ok(toggles_no_rins_or_adapt)) =
        (toggles_no_rins, toggles_no_rins_or_adapt)
    else {
        return;
    };

    let out_a = solve_mip(
        &prob,
        &SolveConfig {
            deterministic: true,
            lp_iter_limit: Some(18_000),
            seed: 42,
            toggles: toggles_no_rins,
            ..SolveConfig::default()
        },
    );
    let out_b = solve_mip(
        &prob,
        &SolveConfig {
            deterministic: true,
            lp_iter_limit: Some(18_000),
            seed: 42,
            toggles: toggles_no_rins_or_adapt,
            ..SolveConfig::default()
        },
    );
    assert_eq!(out_a.stats.status, out_b.stats.status);
    assert_eq!(out_a.stats.nodes, out_b.stats.nodes);
    assert_eq!(out_a.stats.lp_iters, out_b.stats.lp_iters);
    assert_eq!(out_a.stats.work_units, out_b.stats.work_units);
    assert_eq!(out_a.stats.primal_bound, out_b.stats.primal_bound);

    let all_off = SolverToggles::from_disable_csv(
        "rins_submip,rins_dive,diving,rounding,polish_2opt,rens,feas_jump",
    );
    assert!(all_off.is_ok());
    let Ok(all_off) = all_off else {
        return;
    };
    let out_off = solve_mip(
        &prob,
        &SolveConfig {
            deterministic: true,
            lp_iter_limit: Some(8_000),
            seed: 42,
            toggles: all_off,
            ..SolveConfig::default()
        },
    );
    for comp in [
        "rins_submip",
        "rins_dive",
        "diving",
        "rounding",
        "polish_2opt",
        "rens",
        "feas_jump",
    ] {
        assert!(
            !out_off.stats.telemetry.heuristics.contains_key(comp),
            "disabled component '{comp}' must have zero recorded calls"
        );
    }
}
