//! Behavioral, property, and adversarial tests for exact interchangeable row aggregation (PR 1).

mod row_aggregation_common;

use edt_solver_core::budget::Budget;
use edt_solver_core::index::ColIdx;
use edt_solver_core::lp::{LpConfig, LpProblem, LpStatus, solve_lp};
use edt_solver_core::paranoia::DebugSolution;
use edt_solver_core::presolve::{
    LinearSub, PostsolveError, PostsolveOp, PresolveMap, PresolveStatus, RowAggKind,
    RowAggregationOp, aggregate_interchangeable_rows_once,
    aggregate_interchangeable_rows_once_forced_collision, presolve_mip_with_options,
};
use edt_solver_core::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use edt_solver_core::search::heuristics::verify_original_solution;
use edt_solver_core::solve::{SolveConfig, solve_mip};
use edt_solver_core::stats::SolveStatus;
use edt_solver_core::toggles::{Component, SolverToggles};
use edt_solver_core::work::WorkSession;
use row_aggregation_common::{
    Rng, base_two_by_two_problem, bin_var, build_composed_end_to_end_problem,
    build_two_layer_transport_grid, check_lp_feasible, enumerate_integer_box, eq_one_row,
    gen_random_group_mip,
};
use std::collections::BTreeMap;

#[test]
fn property_1000_random_small_mips_exact_projection_and_lifting() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut feasible_models = 0usize;
    let mut infeasible_models = 0usize;
    let mut aggregated_models = 0usize;

    for id in 0..1_000 {
        let prob = gen_random_group_mip(&mut rng, id);
        let Some(step) = aggregate_interchangeable_rows_once(&prob, Budget::unbounded()) else {
            continue;
        };
        aggregated_models += 1;

        let mut red_to_grp_cols: Vec<Vec<usize>> = step
            .map
            .reduced_to_orig
            .iter()
            .map(|&orig_j| vec![orig_j])
            .collect();
        for op in &step.map.postsolve_ops {
            if let PostsolveOp::RowAggregation(agg) = op {
                for opt in 0..agg.num_options {
                    let rep = agg.col(0, opt);
                    if let Some(pos) = step.map.reduced_to_orig.iter().position(|&c| c == rep) {
                        red_to_grp_cols[pos] = (0..agg.num_rows).map(|r| agg.col(r, opt)).collect();
                    }
                }
            }
        }

        let mut orig_projected: BTreeMap<Vec<i64>, i64> = BTreeMap::new();
        enumerate_integer_box(&prob, |x, obj| {
            let proj: Vec<i64> = red_to_grp_cols
                .iter()
                .map(|cols| cols.iter().map(|&c| x[c]).sum())
                .collect();
            let obj_key = (obj * 1e4).round() as i64;
            if let Some(&prev) = orig_projected.get(&proj) {
                assert_eq!(prev, obj_key, "model {id}: inconsistent projected cost");
            } else {
                orig_projected.insert(proj, obj_key);
            }
        });

        let mut red_set: BTreeMap<Vec<i64>, i64> = BTreeMap::new();
        enumerate_integer_box(&step.reduced, |y, red_obj| {
            let y_f: Vec<f64> = y.iter().map(|&v| v as f64).collect();
            let lifted = step.map.try_unmap_solution(&y_f);
            assert!(lifted.is_ok(), "model {id}: lift failed {lifted:?}");
            if let Ok(orig_x) = lifted {
                let verified = verify_original_solution(&prob, &orig_x);
                assert!(verified.is_some(), "model {id}: lifted solution infeasible");
                if let Some(orig_obj) = verified {
                    assert!(
                        (orig_obj - red_obj).abs() <= 1e-9,
                        "model {id}: obj mismatch {orig_obj} vs {red_obj}"
                    );
                }
            }
            red_set.insert(y.to_vec(), (red_obj * 1e4).round() as i64);
        });

        assert_eq!(
            orig_projected, red_set,
            "model {id}: projected feasible set/cost mismatch"
        );
        if red_set.is_empty() {
            infeasible_models += 1;
        } else {
            feasible_models += 1;
        }
    }

    assert!(aggregated_models >= 900);
    assert!(feasible_models >= 100);
    assert!(infeasible_models >= 50);
}

#[test]
fn near_miss_rejection_suite_and_signed_zero_acceptance() {
    let base = base_two_by_two_problem();
    assert!(aggregate_interchangeable_rows_once(&base, Budget::unbounded()).is_some());

    let reject = |label: &str, mut_fn: &dyn Fn(&mut MipProblem)| {
        let mut p = base.clone();
        mut_fn(&mut p);
        assert!(
            aggregate_interchangeable_rows_once(&p, Budget::unbounded()).is_none(),
            "near-miss '{label}' must be rejected"
        );
    };

    reject("1-ulp row coeff", &|p| {
        p.rows[0].vals[0] = 1.0_f64.next_up();
    });
    reject("1-ulp row rhs", &|p| {
        p.rows[0].lhs = 1.0_f64.next_up();
        p.rows[0].rhs = 1.0_f64.next_up();
    });
    reject("1-ulp obj", &|p| p.vars[2].obj = p.vars[2].obj.next_up());
    reject("1-ulp ext coeff", &|p| {
        p.rows[2].vals[2] = p.rows[2].vals[2].next_up();
    });
    reject("lb=-1", &|p| p.vars[0].lb = -1.0);
    reject("lb=1", &|p| p.vars[0].lb = 1.0);
    reject("ub=0", &|p| p.vars[1].ub = 0.0);
    reject("ub=0.5", &|p| p.vars[1].ub = 0.5);
    reject("continuous col", &|p| {
        p.vars[0].var_type = VarType::Continuous;
    });
    reject("private constraint", &|p| {
        p.rows.push(ConstraintRow {
            name: "priv".to_string(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 1.0,
            cols: vec![ColIdx(0)],
            vals: vec![1.0],
        });
    });
    reject("dup option key within row", &|p| {
        p.vars[1].obj = p.vars[0].obj;
        p.vars[3].obj = p.vars[2].obj;
        p.rows[2].vals = vec![1.0, 1.0, 1.0, 1.0];
    });
    reject("dup col in cand row", &|p| {
        p.rows[0].cols.push(ColIdx(0));
        p.rows[0].vals.push(0.0);
    });
    reject("dup col in ext row", &|p| {
        p.rows[2].cols.push(ColIdx(0));
        p.rows[2].vals.push(0.5);
    });
    reject("nan ext coeff", &|p| p.rows[2].vals[0] = f64::NAN);
    reject("inf obj", &|p| p.vars[0].obj = f64::INFINITY);
    reject("nan obj_offset", &|p| p.obj_offset = f64::NAN);

    // Positive: signed zero (-0.0 vs +0.0) and general integer with ub >= 1 / +inf.
    let mut p_sz = base;
    p_sz.vars[0].obj = -0.0;
    p_sz.vars[2].obj = 0.0;
    p_sz.vars[0].lb = -0.0;
    p_sz.vars[2].lb = 0.0;
    p_sz.vars[1].var_type = VarType::Integer;
    p_sz.vars[1].ub = 5.0;
    p_sz.vars[3].var_type = VarType::Integer;
    p_sz.vars[3].ub = f64::INFINITY;
    let step = aggregate_interchangeable_rows_once(&p_sz, Budget::unbounded());
    assert!(step.is_some());
    if let Some(s) = step {
        let orig = s.map.try_unmap_solution(&[1.0, 1.0]);
        assert!(orig.is_ok());
        if let Ok(vals) = orig {
            assert!(verify_original_solution(&p_sz, &vals).is_some());
        }
    }
}

#[test]
fn nine_two_layer_transportation_grids_verified_by_enumeration() {
    let pairs = [(2, 2), (2, 3), (3, 2)];
    let mut feasible_grids = 0usize;
    let mut infeasible_grids = 0usize;

    for &(m0, m1) in &pairs {
        for &(n0, n1) in &pairs {
            let prob = build_two_layer_transport_grid(m0, m1, n0, n1);
            let (m_tot, n_tot) = (m0 + m1, n0 + n1);

            let s1 = aggregate_interchangeable_rows_once(&prob, Budget::unbounded());
            assert!(s1.is_some(), "pass 1 failed on {m0},{m1}x{n0},{n1}");
            let Some(s1) = s1 else { continue };
            let s2 = aggregate_interchangeable_rows_once(&s1.reduced, Budget::unbounded());
            assert!(s2.is_some(), "pass 2 failed on {m0},{m1}x{n0},{n1}");
            let Some(s2) = s2 else { continue };
            assert!(
                aggregate_interchangeable_rows_once(&s2.reduced, Budget::unbounded()).is_none()
            );
            assert_eq!(s2.reduced.num_vars(), 4);
            let composed = s1.map.compose(&s2.map);

            let mut orig_best: Option<f64> = None;
            let mut choice = vec![0usize; m_tot];
            let mut dem_cnt = vec![0usize; n_tot];
            loop {
                dem_cnt.fill(0);
                for &j in &choice {
                    dem_cnt[j] += 1;
                }
                if dem_cnt.iter().all(|&c| c == 1) {
                    let mut x = vec![0.0; m_tot * n_tot];
                    for (i, &j) in choice.iter().enumerate() {
                        x[i * n_tot + j] = 1.0;
                    }
                    let obj = prob.eval_obj(&x);
                    orig_best = Some(orig_best.map_or(obj, |b| b.min(obj)));
                }
                let mut pos = 0usize;
                while pos < m_tot {
                    if choice[pos] + 1 < n_tot {
                        choice[pos] += 1;
                        break;
                    }
                    choice[pos] = 0;
                    pos += 1;
                }
                if pos == m_tot {
                    break;
                }
            }

            let mut red_best: Option<f64> = None;
            enumerate_integer_box(&s2.reduced, |z, red_obj| {
                let z_f: Vec<f64> = z.iter().map(|&v| v as f64).collect();
                let lifted = composed.try_unmap_solution(&z_f);
                assert!(lifted.is_ok(), "2-layer lift failed: {lifted:?}");
                if let Ok(orig_x) = lifted {
                    let verified = verify_original_solution(&prob, &orig_x);
                    assert!(verified.is_some(), "2-layer lifted solution infeasible");
                    if let Some(o) = verified {
                        assert!((o - red_obj).abs() <= 1e-9);
                    }
                }
                red_best = Some(red_best.map_or(red_obj, |b| b.min(red_obj)));
            });

            assert_eq!(orig_best, red_best, "grid {m0},{m1}x{n0},{n1} mismatch");
            if orig_best.is_some() {
                feasible_grids += 1;
            } else {
                infeasible_grids += 1;
            }
        }
    }
    assert_eq!(feasible_grids, 5);
    assert_eq!(infeasible_grids, 4);
}

#[test]
fn forced_hash_collision_rejects_mismatched_keys_and_preserves_exact_groups() {
    let vars = vec![
        bin_var("a0", 1.0),
        bin_var("a1", 2.0),
        bin_var("a2", 3.0),
        bin_var("b0", 1.0),
        bin_var("b1", 2.0),
        bin_var("b2", 3.0),
        bin_var("c0", 1.0),
        bin_var("c1", 2.0_f64.next_up()),
        bin_var("c2", 3.0),
        bin_var("d0", 4.0),
        bin_var("d1", 4.0),
        bin_var("d2", 5.0),
    ];
    let rows = vec![
        eq_one_row("r0", &[0, 1, 2]),
        eq_one_row("r1", &[3, 4, 5]),
        eq_one_row("r2_ulp", &[6, 7, 8]),
        eq_one_row("r3_dup", &[9, 10, 11]),
        ConstraintRow {
            name: "ext".to_string(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 10.0,
            cols: (0..12).map(ColIdx).collect(),
            vals: vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 1.0, 2.0],
        },
    ];
    let prob = MipProblem::new(
        "hash_collision".to_string(),
        "obj".to_string(),
        ObjSense::Minimize,
        0.0,
        vars,
        rows,
    );

    let normal = aggregate_interchangeable_rows_once(&prob, Budget::unbounded());
    let collided = aggregate_interchangeable_rows_once_forced_collision(&prob, Budget::unbounded());
    assert!(normal.is_some() && collided.is_some());
    if let (Some(n), Some(c)) = (normal, collided) {
        assert_eq!(n.groups_merged, 1);
        assert_eq!(c.groups_merged, 1);
        assert_eq!(n.cols_removed, 3);
        assert_eq!(c.cols_removed, 3);
        assert_eq!(n.map.reduced_to_orig, c.map.reduced_to_orig);
    }

    let mut no_match = base_two_by_two_problem();
    no_match.vars[3].obj = no_match.vars[3].obj.next_up();
    assert!(
        aggregate_interchangeable_rows_once_forced_collision(&no_match, Budget::unbounded())
            .is_none()
    );
}

#[test]
fn zero_and_exhausted_budget_abort_without_partial_commit() {
    let prob = build_two_layer_transport_grid(2, 2, 2, 2);
    assert!(aggregate_interchangeable_rows_once(&prob, Budget::wall_clock(0.0)).is_none());

    let _ws = WorkSession::new(Some(1));
    let tiny = Budget::deterministic(None, None).with_work_limit(Some(1));
    assert!(aggregate_interchangeable_rows_once(&prob, tiny).is_none());
}

#[test]
fn fail_closed_postsolve_rejects_invalid_counts_without_clipping() {
    let vars = (0..6).map(|j| bin_var(&format!("x{j}"), 1.0)).collect();
    let rows = vec![
        eq_one_row("r0", &[0, 1]),
        eq_one_row("r1", &[2, 3]),
        eq_one_row("r2", &[4, 5]),
    ];
    let prob = MipProblem::new(
        "fail_closed".to_string(),
        "obj".to_string(),
        ObjSense::Minimize,
        0.0,
        vars,
        rows,
    );
    let map = PresolveMap {
        orig_num_vars: 6,
        reduced_to_orig: vec![0, 1],
        fixed_values: vec![None; 6],
        postsolve_ops: vec![PostsolveOp::RowAggregation(RowAggregationOp {
            kind: RowAggKind::ExactlyOne,
            num_rows: 3,
            num_options: 2,
            row_option_cols: vec![0, 1, 2, 3, 4, 5],
        })],
    };

    let cases: [(&[f64], PostsolveError); 7] = [
        (&[1.0], PostsolveError::LengthMismatch),
        (&[f64::NAN, 3.0], PostsolveError::NonFiniteCount),
        (&[f64::INFINITY, 0.0], PostsolveError::NonFiniteCount),
        (&[1.5, 1.5], PostsolveError::NonIntegralCount),
        (&[-1.0, 4.0], PostsolveError::CountOutOfRange),
        (&[4.0, 0.0], PostsolveError::CountOutOfRange),
        (&[1.0, 1.0], PostsolveError::TotalMismatch),
    ];
    for (bad, expected) in cases {
        assert_eq!(map.try_unmap_solution(bad), Err(expected));
        let unmapped = map.unmap_solution(bad);
        assert!(verify_original_solution(&prob, &unmapped).is_none());
    }

    assert_eq!(
        map.try_unmap_fractional(&[1.0]),
        Err(PostsolveError::LengthMismatch)
    );
    assert_eq!(
        map.try_unmap_fractional(&[f64::NAN, 3.0]),
        Err(PostsolveError::NonFiniteCount)
    );
    assert_eq!(
        map.try_unmap_fractional(&[-0.5, 3.5]),
        Err(PostsolveError::CountOutOfRange)
    );
    assert_eq!(
        map.try_unmap_fractional(&[1.0, 1.0]),
        Err(PostsolveError::TotalMismatch)
    );
}

#[test]
fn overlapping_candidate_groups_select_by_saved_cols_and_row_id_tiebreak() {
    let mut vars = Vec::new();
    for i in 0..3 {
        for j in 0..2 {
            vars.push(bin_var(&format!("x_{i}_{j}"), 1.0));
        }
    }
    let asym = MipProblem::new(
        "asym_overlap".to_string(),
        "obj".to_string(),
        ObjSense::Minimize,
        0.0,
        vars,
        vec![
            eq_one_row("dem_0", &[0, 2, 4]),
            eq_one_row("dem_1", &[1, 3, 5]),
            eq_one_row("sup_0", &[0, 1]),
            eq_one_row("sup_1", &[2, 3]),
            eq_one_row("sup_2", &[4, 5]),
        ],
    );
    let step = aggregate_interchangeable_rows_once(&asym, Budget::unbounded());
    assert!(step.is_some());
    if let Some(s) = step {
        assert_eq!(s.groups_merged, 1);
        assert_eq!(s.cols_removed, 4);
        assert_eq!(s.rows_removed, 2);
    }

    let v2: Vec<Variable> = (0..4).map(|i| bin_var(&format!("x{i}"), 1.0)).collect();
    let sup_first = MipProblem::new(
        "tie_sup".to_string(),
        "obj".to_string(),
        ObjSense::Minimize,
        0.0,
        v2.clone(),
        vec![
            eq_one_row("sup_0", &[0, 1]),
            eq_one_row("sup_1", &[2, 3]),
            eq_one_row("dem_0", &[0, 2]),
            eq_one_row("dem_1", &[1, 3]),
        ],
    );
    let dem_first = MipProblem::new(
        "tie_dem".to_string(),
        "obj".to_string(),
        ObjSense::Minimize,
        0.0,
        v2,
        vec![
            eq_one_row("dem_0", &[0, 2]),
            eq_one_row("dem_1", &[1, 3]),
            eq_one_row("sup_0", &[0, 1]),
            eq_one_row("sup_1", &[2, 3]),
        ],
    );
    let s_sup = aggregate_interchangeable_rows_once(&sup_first, Budget::unbounded());
    let s_dem = aggregate_interchangeable_rows_once(&dem_first, Budget::unbounded());
    assert!(s_sup.is_some() && s_dem.is_some());
    if let (Some(ss), Some(sd)) = (s_sup, s_dem) {
        assert_eq!(ss.map.reduced_to_orig, vec![0, 1]);
        assert_eq!(sd.map.reduced_to_orig, vec![0, 2]);
    }
}

#[test]
fn fractional_lifting_preserves_lp_feasibility_and_objective_across_layers_and_ops() {
    let grid = build_two_layer_transport_grid(2, 2, 2, 2);
    let s1 = aggregate_interchangeable_rows_once(&grid, Budget::unbounded());
    assert!(s1.is_some());
    let Some(s1) = s1 else { return };
    let s2 = aggregate_interchangeable_rows_once(&s1.reduced, Budget::unbounded());
    assert!(s2.is_some());
    let Some(s2) = s2 else { return };
    let map = s1.map.compose(&s2.map);

    let orig_lp = solve_lp(
        &LpProblem::from_mip(&grid, None, None),
        &LpConfig::default(),
    );
    let red_lp = solve_lp(
        &LpProblem::from_mip(&s2.reduced, None, None),
        &LpConfig::default(),
    );
    assert_eq!(orig_lp.status, LpStatus::Optimal);
    assert_eq!(red_lp.status, LpStatus::Optimal);
    assert!((orig_lp.obj_value - red_lp.obj_value).abs() <= 1e-6);

    let lifted_opt = map.try_unmap_fractional(&red_lp.primal);
    assert!(lifted_opt.is_ok());
    if let Ok(x) = lifted_opt {
        check_lp_feasible(&grid, &x);
        assert!((grid.eval_obj(&x) - red_lp.obj_value).abs() <= 1e-6);
    }

    let frac_z = vec![0.5, 1.5, 1.5, 0.5];
    let lifted_frac = map.try_unmap_fractional(&frac_z);
    assert!(lifted_frac.is_ok());
    if let Ok(x) = lifted_frac {
        check_lp_feasible(&grid, &x);
        assert!((grid.eval_obj(&x) - s2.reduced.eval_obj(&frac_z)).abs() <= 1e-9);
    }

    let comp_map = PresolveMap {
        orig_num_vars: 7,
        reduced_to_orig: vec![0, 1, 4],
        fixed_values: vec![None; 7],
        postsolve_ops: vec![
            PostsolveOp::Linear(LinearSub {
                elim_orig: 6,
                offset: 1.0,
                terms: vec![(4, -1.0)],
            }),
            PostsolveOp::ParallelColSplit {
                keep_orig: 4,
                drop_orig: 5,
                scale: 1.0,
                keep_lb: 0.0,
                keep_ub: 1.0,
                drop_lb: 0.0,
                drop_ub: 1.0,
                is_int: true,
            },
            PostsolveOp::RowAggregation(RowAggregationOp {
                kind: RowAggKind::ExactlyOne,
                num_rows: 2,
                num_options: 2,
                row_option_cols: vec![0, 1, 2, 3],
            }),
        ],
    };
    let lifted = comp_map.try_unmap_fractional(&[0.5, 1.5, 1.25]);
    assert!(lifted.is_ok());
    if let Ok(x) = lifted {
        assert!((x[0] - 0.25).abs() <= 1e-9 && (x[2] - 0.25).abs() <= 1e-9);
        assert!((x[1] - 0.75).abs() <= 1e-9 && (x[3] - 0.75).abs() <= 1e-9);
        assert!((x[4] + x[5] - 1.25).abs() <= 1e-9);
        assert!((x[4] + x[6] - 1.0).abs() <= 1e-9);
    }
}

#[test]
fn end_to_end_solve_paranoia_min_max_cleanup_toggle_and_composed_restart() {
    for sense in [ObjSense::Minimize, ObjSense::Maximize] {
        let (prob, witness) = build_composed_end_to_end_problem(sense);
        let dbg = DebugSolution::new(witness, 1e-6);

        let mut base_toggles = SolverToggles::default();
        base_toggles.disable(Component::RowAggregation);
        base_toggles.disable(Component::RowAggregationOptional);
        let base_out = solve_mip(
            &prob,
            &SolveConfig {
                toggles: base_toggles,
                debug_solution: Some(dbg.clone()),
                ..SolveConfig::default()
            },
        );
        assert_eq!(base_out.stats.status, SolveStatus::Optimal);
        assert!(
            !base_out
                .stats
                .telemetry
                .presolve_passes
                .contains_key("row_aggregation")
        );
        let base_obj = base_out.stats.primal_bound.unwrap_or(f64::NAN);

        for disable_cleanup in [false, true] {
            let mut toggles = SolverToggles::default();
            toggles.enable(Component::RowAggregation);
            if disable_cleanup {
                toggles.disable(Component::RowAggregationCleanup);
            }

            let pre1 = presolve_mip_with_options(&prob, Some(&dbg), Budget::unbounded(), &toggles);
            assert_ne!(pre1.status, PresolveStatus::Infeasible);
            assert!(
                pre1.stats
                    .passes
                    .get("row_aggregation")
                    .is_some_and(|p| p.vars_substituted > 0)
            );
            if pre1.status == PresolveStatus::Reduced {
                let sub_dbg = pre1
                    .debug_sol
                    .as_ref()
                    .map(|d| d.project(&pre1.map.reduced_to_orig));
                let pre2 = presolve_mip_with_options(
                    &pre1.reduced,
                    sub_dbg.as_ref(),
                    Budget::unbounded(),
                    &toggles,
                );
                let composed = pre1.map.compose(&pre2.map);
                if pre2.status == PresolveStatus::Solved {
                    let orig = composed.try_unmap_solution(&[]);
                    assert!(orig.is_ok());
                    if let Ok(vals) = orig {
                        assert!(verify_original_solution(&prob, &vals).is_some());
                    }
                }
            }

            let out = solve_mip(
                &prob,
                &SolveConfig {
                    toggles,
                    debug_solution: Some(dbg.clone()),
                    ..SolveConfig::default()
                },
            );
            assert_eq!(out.stats.status, SolveStatus::Optimal);
            let obj = out.stats.primal_bound.unwrap_or(f64::NAN);
            assert!((obj - base_obj).abs() <= 1e-6);
            assert!(
                out.solution
                    .as_ref()
                    .and_then(|s| verify_original_solution(&prob, &s.values))
                    .is_some()
            );
        }
    }

    // Also confirm infeasible 2-layer grid proves Infeasible with row_aggregation + cleanup.
    let inf_grid = build_two_layer_transport_grid(2, 2, 2, 3);
    let mut t_on = SolverToggles::default();
    t_on.enable(Component::RowAggregation);
    let inf_out = solve_mip(
        &inf_grid,
        &SolveConfig {
            toggles: t_on,
            ..SolveConfig::default()
        },
    );
    assert_eq!(inf_out.stats.status, SolveStatus::Infeasible);
}
