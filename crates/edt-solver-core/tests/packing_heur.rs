//! Comprehensive tests for the pre-LP constructive and repair packing incumbent heuristic (PR 2).

mod packing_heur_common;

use edt_solver_core::budget::Budget;
use edt_solver_core::index::ColIdx;
use edt_solver_core::paranoia::DebugSolution;
use edt_solver_core::presolve::{LinearSub, PostsolveOp};
use edt_solver_core::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType};
use edt_solver_core::search::heuristics::verify_original_solution;
use edt_solver_core::search::packing_heur::{
    PackingConfig, try_packing_incumbent, try_packing_incumbent_default,
};
use edt_solver_core::solve::{SolveConfig, solve_mip};
use edt_solver_core::stats::{SolveStatus, TraceEvent};
use edt_solver_core::toggles::{Component, SolverToggles};
use edt_solver_core::work::WorkSession;
use packing_heur_common::{
    Rng, bin_var, build_complete_packing, build_packing_problem, build_planted_sparse_instance,
    identity_map,
};

#[test]
fn hall_deficient_matching_falls_back_to_direct_physical_placement() {
    // 4 items [6, 6, 4, 4], cap 10, 3 bins.
    // BFD pairs {0, 2} and {1, 3}. Both packs have non-empty intersected domain {B0},
    // violating Hall's condition (|{p0, p1}| = 2 > |{B0}| = 1).
    // Direct physical placement places {0, 2} in B0, 1 in B2, 3 in B1 (3 bins, verified).
    let weights = [6.0, 6.0, 4.0, 4.0];
    let eligible = vec![vec![0, 1], vec![0, 2], vec![0, 2], vec![0, 1]];
    let prob = build_packing_problem("hall_3bin", 10.0, &weights, 3, &eligible, false);
    let map = identity_map(&prob);

    let res = try_packing_incumbent_default(&prob, &prob, &map, Budget::unbounded());
    assert!(res.is_some());
    if let Some((obj, sol)) = res {
        assert!(
            (obj - 3.0).abs() <= 1e-9,
            "expected fallback obj 3, got {obj}"
        );
        let verified = verify_original_solution(&prob, &sol);
        assert!(verified.is_some());
        assert!((verified.unwrap_or(0.0) - obj).abs() <= 1e-9);
    }

    // 2-bin sparse fixture where BFD pairs {0, 2} (domain {B0}) and {1, 3} (empty domain),
    // yet direct physical placement packs all 4 items optimally into 2 bins.
    let eligible_2 = vec![vec![0, 1], vec![0], vec![0], vec![1]];
    let prob2 = build_packing_problem("hall_2bin", 10.0, &weights, 2, &eligible_2, true);
    let map2 = identity_map(&prob2);

    let res2 = try_packing_incumbent_default(&prob2, &prob2, &map2, Budget::unbounded());
    assert!(res2.is_some());
    if let Some((obj, sol)) = res2 {
        assert!(
            (obj - 2.0).abs() <= 1e-9,
            "expected optimal obj 2, got {obj}"
        );
        assert!(verify_original_solution(&prob2, &sol).is_some());
    }
}

#[test]
fn absent_and_unsupported_multi_row_edges_stay_zero_and_verify() {
    let weights = [6.0, 4.0, 5.0];
    let eligible = vec![vec![0, 1], vec![0], vec![1]];
    let mut prob = build_packing_problem("supportcase_like", 10.0, &weights, 2, &eligible, true);

    // Unsupported col A: touches 2 item rows and 1 capacity row (obj 0.0).
    let col_multi_item = prob.vars.len();
    prob.vars.push(bin_var("u_multi_item".to_string(), 0.0));
    prob.rows[0].cols.push(ColIdx(col_multi_item as u32));
    prob.rows[0].vals.push(1.0);
    prob.rows[1].cols.push(ColIdx(col_multi_item as u32));
    prob.rows[1].vals.push(1.0);
    prob.rows[3].cols.push(ColIdx(col_multi_item as u32));
    prob.rows[3].vals.push(2.0);

    // Unsupported col B: touches 1 item row and 2 capacity rows (obj 0.0).
    let col_multi_bin = prob.vars.len();
    prob.vars.push(bin_var("u_multi_bin".to_string(), 0.0));
    prob.rows[2].cols.push(ColIdx(col_multi_bin as u32));
    prob.rows[2].vals.push(1.0);
    prob.rows[3].cols.push(ColIdx(col_multi_bin as u32));
    prob.rows[3].vals.push(3.0);
    prob.rows[4].cols.push(ColIdx(col_multi_bin as u32));
    prob.rows[4].vals.push(-3.0); // row 4 is Ge

    // Unsupported col C: nonzero cost edge (obj 0.5) in item 0 and bin 0.
    let col_costly = prob.vars.len();
    prob.vars.push(bin_var("u_costly".to_string(), 0.5));
    prob.rows[0].cols.push(ColIdx(col_costly as u32));
    prob.rows[0].vals.push(1.0);
    prob.rows[3].cols.push(ColIdx(col_costly as u32));
    prob.rows[3].vals.push(6.0);

    // Unsupported col D: single-row column in item 0 only (obj 0.0).
    let col_single_row = prob.vars.len();
    prob.vars.push(bin_var("u_single_row".to_string(), 0.0));
    prob.rows[0].cols.push(ColIdx(col_single_row as u32));
    prob.rows[0].vals.push(1.0);

    // Unsupported col E: isolated zero-degree column (obj 0.0).
    let col_isolated = prob.vars.len();
    prob.vars.push(bin_var("u_isolated".to_string(), 0.0));

    // Free row should be skipped cleanly.
    prob.rows.push(ConstraintRow {
        name: "free_row".to_string(),
        sense: RowSense::Free,
        lhs: f64::NEG_INFINITY,
        rhs: f64::INFINITY,
        cols: vec![ColIdx(0)],
        vals: vec![1.0],
    });

    let map = identity_map(&prob);
    let res = try_packing_incumbent_default(&prob, &prob, &map, Budget::unbounded());
    assert!(res.is_some());
    if let Some((obj, sol)) = res {
        assert!((obj - 2.0).abs() <= 1e-9);
        for c in [
            col_multi_item,
            col_multi_bin,
            col_costly,
            col_single_row,
            col_isolated,
        ] {
            assert_eq!(sol[c].to_bits(), 0.0_f64.to_bits(), "col {c} must remain 0");
        }
        assert!(verify_original_solution(&prob, &sol).is_some());
    }
}

#[test]
fn zero_and_exhausted_budgets_return_none_and_ordinary_search_still_proves_optimality() {
    let prob = build_complete_packing("budget_zero", 10.0, &[6.0, 4.0, 5.0, 5.0], 3);
    let map = identity_map(&prob);

    assert!(try_packing_incumbent_default(&prob, &prob, &map, Budget::wall_clock(0.0)).is_none());

    {
        let _sess = WorkSession::new(None);
        let zero_work = Budget::deterministic(None, None).with_work_limit(Some(0));
        assert!(try_packing_incumbent_default(&prob, &prob, &map, zero_work).is_none());

        let zero_cfg = PackingConfig {
            max_work_units: 0,
            ..PackingConfig::default()
        };
        assert!(try_packing_incumbent(&prob, &prob, &map, Budget::unbounded(), zero_cfg).is_none());
    }

    {
        let _sess = WorkSession::new(Some(10));
        edt_solver_core::work::add(10);
        assert!(try_packing_incumbent_default(&prob, &prob, &map, Budget::unbounded()).is_none());
    }

    // Ordinary solve with packing_heur enabled still proves optimality cleanly.
    let mut toggles = SolverToggles::default();
    toggles.enable(Component::PackingHeur);
    let out = solve_mip(
        &prob,
        &SolveConfig {
            toggles,
            ..SolveConfig::default()
        },
    );
    assert_eq!(out.stats.status, SolveStatus::Optimal);
    assert!((out.stats.primal_bound.unwrap_or(0.0) - 2.0).abs() <= 1e-6);
}

#[test]
fn rejected_original_verification_and_corrupted_map_fail_cleanly() {
    let reduced = build_complete_packing("reject_base", 10.0, &[6.0, 4.0], 2);
    let map = identity_map(&reduced);

    // Extra original constraint forbidding all bins from being opened to 1 -> infeasible
    // for the reduced packing candidate (forces bin 0 AND bin 1 open, sum y >= 2).
    let mut orig = reduced.clone();
    orig.rows.push(ConstraintRow {
        name: "force_both_bins".to_string(),
        sense: RowSense::Ge,
        lhs: 2.0,
        rhs: f64::INFINITY,
        cols: vec![ColIdx(0), ColIdx(1)],
        vals: vec![1.0, 1.0],
    });
    // Packing heuristic opens only 1 bin (obj 1.0), violating orig's extra constraint.
    assert!(try_packing_incumbent_default(&orig, &reduced, &map, Budget::unbounded()).is_none());

    // Ordinary search on `orig` still proves exact optimum (2.0).
    let mut toggles = SolverToggles::default();
    toggles.enable(Component::PackingHeur);
    let out = solve_mip(
        &orig,
        &SolveConfig {
            toggles,
            ..SolveConfig::default()
        },
    );
    assert_eq!(out.stats.status, SolveStatus::Optimal);
    assert!((out.stats.primal_bound.unwrap_or(0.0) - 2.0).abs() <= 1e-6);

    // Corrupted PresolveMap (wrong reduced_to_orig length) is rejected cleanly without panicking.
    let mut bad_len_map = identity_map(&reduced);
    bad_len_map.reduced_to_orig.pop();
    assert!(
        try_packing_incumbent_default(&reduced, &reduced, &bad_len_map, Budget::unbounded())
            .is_none()
    );

    // Corrupted PostsolveOp producing NaN/infeasible value is rejected cleanly.
    let mut bad_op_map = identity_map(&reduced);
    bad_op_map
        .postsolve_ops
        .push(PostsolveOp::Linear(LinearSub {
            elim_orig: 0,
            offset: f64::NAN,
            terms: Vec::new(),
        }));
    assert!(
        try_packing_incumbent_default(&reduced, &reduced, &bad_op_map, Budget::unbounded())
            .is_none()
    );
}

#[test]
fn malformed_and_unsupported_inputs_are_rejected_while_canonical_edge_cases_succeed() {
    let base = build_complete_packing("valid_base", 10.0, &[6.0, 4.0], 2);
    let base_map = identity_map(&base);
    assert!(try_packing_incumbent_default(&base, &base, &base_map, Budget::unbounded()).is_some());

    let assert_rejected = |label: &str, mut_fn: &dyn Fn(&mut MipProblem)| {
        let mut p = base.clone();
        mut_fn(&mut p);
        let map = identity_map(&p);
        assert!(
            try_packing_incumbent_default(&p, &p, &map, Budget::unbounded()).is_none(),
            "expected rejection for '{label}'"
        );
    };

    assert_rejected("Maximize sense", &|p| p.obj_sense = ObjSense::Maximize);
    assert_rejected("non-finite obj_offset", &|p| p.obj_offset = f64::INFINITY);
    assert_rejected("non-binary integer var", &|p| {
        p.vars[0].var_type = VarType::Integer;
    });
    assert_rejected("non-binary continuous var", &|p| {
        p.vars[2].var_type = VarType::Continuous;
    });
    assert_rejected("fixed binary var lb=1", &|p| p.vars[0].lb = 1.0);
    assert_rejected("fixed binary var ub=0", &|p| p.vars[0].ub = 0.0);
    assert_rejected("non-finite var obj", &|p| p.vars[0].obj = f64::NAN);
    assert_rejected("unsupported row family rhs=2", &|p| {
        p.rows.push(ConstraintRow {
            name: "extra".to_string(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 2.0,
            cols: vec![ColIdx(0), ColIdx(1)],
            vals: vec![1.0, 1.0],
        });
    });
    assert_rejected("ranged Le capacity row", &|p| p.rows[2].lhs = -100.0);
    assert_rejected("oversize item w > C", &|p| {
        // item 0 edges are cols 2 (bin 0) and 3 (bin 1)
        p.rows[2].vals[0] = 11.0;
        p.rows[3].vals[0] = 11.0;
    });
    assert_rejected("non-common capacity C", &|p| {
        p.rows[3].vals[2] = -11.0;
    });
    assert_rejected("non-unit open cost", &|p| p.vars[0].obj = 2.0);
    assert_rejected("open var in 2 rows", &|p| {
        p.rows[0].cols.push(ColIdx(0));
        p.rows[0].vals.push(1.0);
    });
    assert_rejected("inconsistent item weights across bins", &|p| {
        p.rows[3].vals[0] = 5.0;
    });
    assert_rejected("item with 0 eligible edges", &|p| {
        p.vars[2].obj = 0.5;
        p.vars[3].obj = 0.5;
    });
    assert_rejected("duplicate col in row", &|p| {
        p.rows[0].cols.push(ColIdx(2));
        p.rows[0].vals.push(1.0);
    });
    assert_rejected("cols/vals len mismatch", &|p| {
        p.rows[0].vals.pop();
    });
    assert_rejected("out of range col", &|p| {
        p.rows[0].cols[0] = ColIdx(999);
    });
    assert_rejected("NaN rhs", &|p| p.rows[2].rhs = f64::NAN);
    assert_rejected("zero coeff in capacity row", &|p| p.rows[2].vals[0] = 0.0);

    // Canonical signed -0.0 and duplicate (item, bin) eligible edges deterministically pick lowest col.
    let mut signed_and_dup = base.clone();
    signed_and_dup.vars[2].lb = -0.0;
    signed_and_dup.vars[2].obj = -0.0;
    signed_and_dup.rows[2].rhs = -0.0;
    let dup_col = signed_and_dup.vars.len();
    signed_and_dup
        .vars
        .push(bin_var("x_0_0_dup".to_string(), 0.0));
    signed_and_dup.rows[0].cols.push(ColIdx(dup_col as u32));
    signed_and_dup.rows[0].vals.push(1.0);
    signed_and_dup.rows[2].cols.push(ColIdx(dup_col as u32));
    signed_and_dup.rows[2].vals.push(6.0);
    let sd_map = identity_map(&signed_and_dup);
    let sd_res = try_packing_incumbent_default(
        &signed_and_dup,
        &signed_and_dup,
        &sd_map,
        Budget::unbounded(),
    );
    assert!(sd_res.is_some());
    if let Some((obj, sol)) = sd_res {
        assert!((obj - 1.0).abs() <= 1e-9);
        assert_eq!(
            sol[dup_col].to_bits(),
            0.0_f64.to_bits(),
            "duplicate (item, bin) must keep lowest reduced col index"
        );
    }
}

#[test]
fn dfs_repair_strictly_improves_over_bfd_on_classic_and_synthetic_distributions() {
    // Classic 6-item BFD-suboptimal instance: C=10, weights=[5, 4, 4, 3, 2, 2].
    // BFD packs [5,4], [4,3,2], [2] -> 3 bins. DFS repair repacks into [5,3,2], [4,4,2] -> 2 bins.
    let classic = build_complete_packing("classic_dfs", 10.0, &[5.0, 4.0, 4.0, 3.0, 2.0, 2.0], 3);
    let map = identity_map(&classic);

    let greedy_only = PackingConfig {
        max_dfs_visits: 0,
        ..PackingConfig::default()
    };
    let g_res = try_packing_incumbent(&classic, &classic, &map, Budget::unbounded(), greedy_only);
    let d_res = try_packing_incumbent_default(&classic, &classic, &map, Budget::unbounded());
    assert!(g_res.is_some() && d_res.is_some());
    if let (Some((g_obj, _)), Some((d_obj, d_sol))) = (g_res, d_res) {
        assert!(
            (g_obj - 3.0).abs() <= 1e-9,
            "BFD should use 3 bins, got {g_obj}"
        );
        assert!(
            (d_obj - 2.0).abs() <= 1e-9,
            "DFS repair should use 2 bins, got {d_obj}"
        );
        assert!(verify_original_solution(&classic, &d_sol).is_some());
    }

    // Synthetic medium-weight distribution: 30 seeded instances with planted exact-fill bins.
    let mut rng = Rng(0x2026_5137_BEEF_CAFE);
    let mut strictly_improved = 0usize;
    for id in 0..30 {
        let cap = 100.0;
        let num_planted = 4 + rng.next_range(4);
        let mut weights = Vec::new();
        for _ in 0..num_planted {
            // Split 100 into 3 medium weights in [20, 46] so total is exact multiple of 100
            // and BFD often leaves a small leftover bin that DFS repair closes.
            let a = 30 + rng.next_range(16);
            let b = 25 + rng.next_range(15);
            let c = 100 - a - b;
            weights.push(a as f64);
            weights.push(b as f64);
            weights.push(c as f64);
        }
        let prob =
            build_complete_packing(&format!("med_dist_{id}"), cap, &weights, num_planted + 3);
        let pmap = identity_map(&prob);
        let g = try_packing_incumbent(&prob, &prob, &pmap, Budget::unbounded(), greedy_only);
        let d = try_packing_incumbent_default(&prob, &prob, &pmap, Budget::unbounded());
        assert!(g.is_some() && d.is_some());
        if let (Some((g_obj, _)), Some((d_obj, d_sol))) = (g, d) {
            assert!(d_obj <= g_obj + 1e-9, "DFS repair must never worsen BFD");
            assert!(verify_original_solution(&prob, &d_sol).is_some());
            if d_obj < g_obj - 0.5 {
                strictly_improved += 1;
            }
        }
    }
    // Uniform-weight synthetic distribution: 20 seeded instances with weights in [15, 55].
    for id in 0..20 {
        let cap = 100.0;
        let n_items = 14 + rng.next_range(8);
        let weights: Vec<f64> = (0..n_items)
            .map(|_| (15 + rng.next_range(41)) as f64)
            .collect();
        let prob = build_complete_packing(&format!("unif_dist_{id}"), cap, &weights, n_items);
        let pmap = identity_map(&prob);
        let g = try_packing_incumbent(&prob, &prob, &pmap, Budget::unbounded(), greedy_only);
        let d = try_packing_incumbent_default(&prob, &prob, &pmap, Budget::unbounded());
        assert!(g.is_some() && d.is_some());
        if let (Some((g_obj, _)), Some((d_obj, d_sol))) = (g, d) {
            assert!(d_obj <= g_obj + 1e-9, "DFS repair must never worsen BFD");
            assert!(verify_original_solution(&prob, &d_sol).is_some());
            if d_obj < g_obj - 0.5 {
                strictly_improved += 1;
            }
        }
    }
    assert!(
        strictly_improved >= 5,
        "expected DFS repair to strictly improve >= 5 synthetic instances, got {strictly_improved}"
    );
}

#[test]
fn sparse_50_cases_heavy_items_and_undersupplied_cases() {
    // 50 deterministic sparse-eligibility cases: both full pipeline and direct-placement-only
    // fallback must succeed and verify original feasibility on all 50.
    let direct_only = PackingConfig {
        max_matching_edge_scans: 0,
        ..PackingConfig::default()
    };
    let mut rng = Rng(0xA11C_E501_57A2_9901);
    for id in 0..50 {
        let prob = build_planted_sparse_instance(&mut rng, id);
        let map = identity_map(&prob);
        for (label, cfg) in [
            ("default", PackingConfig::default()),
            ("direct_only", direct_only),
        ] {
            let res = try_packing_incumbent(&prob, &prob, &map, Budget::unbounded(), cfg);
            assert!(
                res.is_some(),
                "sparse instance {id} ({label}) should find a feasible packing"
            );
            if let Some((obj, sol)) = res {
                let verified = verify_original_solution(&prob, &sol);
                assert!(
                    verified.is_some(),
                    "sparse instance {id} ({label}) failed verification"
                );
                assert!((verified.unwrap_or(0.0) - obj).abs() <= 1e-9);
            }
        }
    }

    // Heavy items (all w > C/2): DFS is skipped cleanly, returns exact N-bin solution.
    let heavy_weights = [6.0, 7.0, 8.0, 9.0, 5.5, 6.5];
    let heavy = build_complete_packing("heavy_items", 10.0, &heavy_weights, 6);
    let hmap = identity_map(&heavy);
    let hres = try_packing_incumbent_default(&heavy, &heavy, &hmap, Budget::unbounded());
    assert!(hres.is_some());
    if let Some((obj, sol)) = hres {
        assert!((obj - 6.0).abs() <= 1e-9);
        assert!(verify_original_solution(&heavy, &sol).is_some());
    }

    // Undersupplied (3 heavy items, only 2 bins): returns None cleanly.
    let under = build_complete_packing("undersupplied", 10.0, &[6.0, 7.0, 8.0], 2);
    let umap = identity_map(&under);
    assert!(try_packing_incumbent_default(&under, &under, &umap, Budget::unbounded()).is_none());
}

fn e2e_packing_fixture() -> (MipProblem, DebugSolution) {
    let weights = [5.0, 4.0, 4.0, 3.0, 2.0, 2.0];
    let prob = build_complete_packing("e2e_packing", 10.0, &weights, 3);
    let mut opt_sol = vec![0.0_f64; prob.num_vars()];
    opt_sol[0] = 1.0;
    opt_sol[1] = 1.0;
    let edge = |i: usize, b: usize| 3 + i * 3 + b;
    for &(i, b) in &[(0, 0), (3, 0), (4, 0), (1, 1), (2, 1), (5, 1)] {
        opt_sol[edge(i, b)] = 1.0;
    }
    assert!(verify_original_solution(&prob, &opt_sol).is_some());
    let dbg = DebugSolution::new(opt_sol, 1e-6);
    (prob, dbg)
}

#[test]
fn end_to_end_solve_mip_default_off_and_enabled_pre_lp_paranoia() {
    let (prob, dbg) = e2e_packing_fixture();

    // 1) Default toggles: packing_heur must NOT run.
    let out_def_a = solve_mip(
        &prob,
        &SolveConfig {
            debug_solution: Some(dbg.clone()),
            ..SolveConfig::default()
        },
    );
    let out_def_b = solve_mip(&prob, &SolveConfig::default());
    assert_eq!(out_def_a.stats.status, SolveStatus::Optimal);
    assert!((out_def_a.stats.primal_bound.unwrap_or(0.0) - 2.0).abs() <= 1e-6);
    assert!(
        !out_def_a
            .stats
            .telemetry
            .heuristics
            .contains_key("packing_heur"),
        "packing_heur must be OFF by default"
    );
    assert_eq!(out_def_a.stats.nodes, out_def_b.stats.nodes);
    assert_eq!(out_def_a.stats.lp_iters, out_def_b.stats.lp_iters);

    // 2) PackingHeur enabled alone: runs once before root LP, finds optimal 2.0, proves optimality.
    let mut t_pack = SolverToggles::default();
    t_pack.enable(Component::PackingHeur);
    let out_pack = solve_mip(
        &prob,
        &SolveConfig {
            toggles: t_pack,
            debug_solution: Some(dbg),
            ..SolveConfig::default()
        },
    );
    assert_eq!(out_pack.stats.status, SolveStatus::Optimal);
    assert!((out_pack.stats.primal_bound.unwrap_or(0.0) - 2.0).abs() <= 1e-6);
    assert!((out_pack.stats.dual_bound.unwrap_or(0.0) - 2.0).abs() <= 1e-6);
    let stats = out_pack.stats.telemetry.heuristics.get("packing_heur");
    assert!(stats.is_some(), "packing_heur telemetry missing");
    if let Some(s) = stats {
        assert_eq!(s.calls, 1, "packing_heur must run once at restart_idx == 0");
        assert_eq!(s.feasible, 1);
        assert_eq!(s.improved, 1);
    }
    let inc_pos = out_pack.trace.iter().position(|ev| {
        matches!(ev, TraceEvent::Incumbent { source, .. } if source.as_deref() == Some("root_pre_lp:packing"))
    });
    let root_bound_pos = out_pack
        .trace
        .iter()
        .position(|ev| matches!(ev, TraceEvent::RootBound { .. }));
    assert!(
        inc_pos.is_some(),
        "expected root_pre_lp:packing incumbent in trace"
    );
    if let (Some(ip), Some(rp)) = (inc_pos, root_bound_pos) {
        assert!(ip < rp, "packing incumbent must arrive before RootBound");
    }
    assert!(
        !out_pack
            .stats
            .telemetry
            .presolve_passes
            .contains_key("row_aggregation"),
        "row_aggregation must remain OFF when only packing_heur is enabled"
    );
}

#[test]
fn end_to_end_packing_heur_independent_of_and_compatible_with_row_aggregation() {
    let (prob, dbg) = e2e_packing_fixture();

    // RowAggregation alone: packing_heur stays OFF.
    let mut t_agg = SolverToggles::default();
    t_agg.enable(Component::RowAggregation);
    let out_agg = solve_mip(
        &prob,
        &SolveConfig {
            toggles: t_agg,
            debug_solution: Some(dbg.clone()),
            ..SolveConfig::default()
        },
    );
    assert_eq!(out_agg.stats.status, SolveStatus::Optimal);
    assert!((out_agg.stats.primal_bound.unwrap_or(0.0) - 2.0).abs() <= 1e-6);
    assert!(
        !out_agg
            .stats
            .telemetry
            .heuristics
            .contains_key("packing_heur"),
        "packing_heur must remain OFF when only row_aggregation is enabled"
    );

    // RowAggregation + PackingHeur both enabled together: clean optimality under paranoia.
    let mut t_both = SolverToggles::default();
    t_both.enable(Component::PackingHeur);
    t_both.enable(Component::RowAggregation);
    let out_both = solve_mip(
        &prob,
        &SolveConfig {
            toggles: t_both,
            debug_solution: Some(dbg),
            ..SolveConfig::default()
        },
    );
    assert_eq!(out_both.stats.status, SolveStatus::Optimal);
    assert!((out_both.stats.primal_bound.unwrap_or(0.0) - 2.0).abs() <= 1e-6);
    assert!((out_both.stats.dual_bound.unwrap_or(0.0) - 2.0).abs() <= 1e-6);
}
