//! Behavioral, adversarial, and mathematical tests for at-most-one (optional) row aggregation.

mod row_aggregation_optional_common;

use edt_solver_core::budget::Budget;
use edt_solver_core::index::ColIdx;
use edt_solver_core::lp::{LpConfig, LpProblem, LpStatus, solve_lp};
use edt_solver_core::paranoia::DebugSolution;
use edt_solver_core::presolve::{
    PostsolveError, PostsolveOp, PresolveMap, RowAggKind, RowAggModes, RowAggregationOp,
    aggregate_interchangeable_rows_with_modes,
    aggregate_interchangeable_rows_with_modes_forced_collision,
};
use edt_solver_core::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType};
use edt_solver_core::search::heuristics::verify_original_solution;
use edt_solver_core::solve::{SolveConfig, solve_mip};
use edt_solver_core::stats::SolveStatus;
use edt_solver_core::toggles::{Component, SolverToggles};
use row_aggregation_optional_common::{
    Rng, base_optional_2x2, bin_var, build_composed_all_ops_map, build_e2e_optional_problem,
    build_forced_collision_mixed_problem, build_mixed_problem, build_two_layer_opt_eq_grid,
    build_two_triangles_and_quotient, check_lp_feasible, enumerate_integer_box, eq_one_row,
    gen_random_optional_mip, le_one_row,
};
use std::collections::BTreeMap;

#[test]
fn at_most_one_postsolve_counts_zero_to_m_overflow_and_mandatory_strictness() {
    let vars = (0..6).map(|j| bin_var(&format!("x{j}"), 1.0)).collect();
    let opt_prob = MipProblem::new(
        "opt_postsolve".to_string(),
        "obj".to_string(),
        ObjSense::Minimize,
        0.0,
        vars,
        vec![
            le_one_row("r0", &[0, 1]),
            le_one_row("r1", &[2, 3]),
            le_one_row("r2", &[4, 5]),
        ],
    );
    let opt_map = PresolveMap {
        orig_num_vars: 6,
        reduced_to_orig: vec![0, 1],
        fixed_values: vec![None; 6],
        postsolve_ops: vec![PostsolveOp::RowAggregation(RowAggregationOp {
            kind: RowAggKind::AtMostOne,
            num_rows: 3,
            num_options: 2,
            row_option_cols: vec![0, 1, 2, 3, 4, 5],
        })],
    };

    let valid_cases: [(&[f64], [f64; 6]); 4] = [
        (&[0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        (&[0.0, 1.0], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
        (&[1.0, 1.0], [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
        (&[2.0, 1.0], [1.0, 0.0, 1.0, 0.0, 0.0, 1.0]),
    ];
    for (counts, expected) in valid_cases {
        assert_eq!(opt_map.try_unmap_solution(counts), Ok(expected.to_vec()));
        assert!(verify_original_solution(&opt_prob, &expected).is_some());
    }

    let invalid_cases: [(&[f64], PostsolveError); 7] = [
        (&[1.0], PostsolveError::LengthMismatch),
        (&[f64::NAN, 1.0], PostsolveError::NonFiniteCount),
        (&[f64::INFINITY, 0.0], PostsolveError::NonFiniteCount),
        (&[0.5, 1.0], PostsolveError::NonIntegralCount),
        (&[-1.0, 2.0], PostsolveError::CountOutOfRange),
        (&[4.0, 0.0], PostsolveError::CountOutOfRange),
        (&[2.0, 2.0], PostsolveError::TotalMismatch),
    ];
    for (bad, err) in invalid_cases {
        assert_eq!(opt_map.try_unmap_solution(bad), Err(err));
        assert!(verify_original_solution(&opt_prob, &opt_map.unmap_solution(bad)).is_none());
    }

    // Mandatory ExactlyOne MUST still fail on total == m - 1 and total == 0.
    let mand_map = PresolveMap {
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
    assert_eq!(
        mand_map.try_unmap_solution(&[1.0, 1.0]),
        Err(PostsolveError::TotalMismatch)
    );
    assert_eq!(
        mand_map.try_unmap_solution(&[0.0, 0.0]),
        Err(PostsolveError::TotalMismatch)
    );
    assert!(mand_map.try_unmap_solution(&[2.0, 1.0]).is_ok());
}

#[test]
fn mixed_mandatory_and_optional_rows_never_merge_across_kinds() {
    let one_each = build_mixed_problem(1, 1);
    for modes in [
        RowAggModes::EXACT_ONE_ONLY,
        RowAggModes::AT_MOST_ONE_ONLY,
        RowAggModes::BOTH,
    ] {
        assert!(
            aggregate_interchangeable_rows_with_modes(&one_each, modes, Budget::unbounded())
                .is_none()
        );
    }

    let two_each = build_mixed_problem(2, 2);
    let both = aggregate_interchangeable_rows_with_modes(
        &two_each,
        RowAggModes::BOTH,
        Budget::unbounded(),
    );
    assert!(both.is_some());
    if let Some(step) = both {
        assert_eq!(step.groups_merged, 2);
        assert_eq!(step.rows_removed, 2);
        assert_eq!(step.cols_removed, 4);
        let kinds: Vec<RowAggKind> = step
            .map
            .postsolve_ops
            .iter()
            .filter_map(|op| {
                if let PostsolveOp::RowAggregation(a) = op {
                    Some(a.kind)
                } else {
                    None
                }
            })
            .collect();
        assert!(kinds.contains(&RowAggKind::ExactlyOne));
        assert!(kinds.contains(&RowAggKind::AtMostOne));
        assert_eq!(step.reduced.rows[0].sense, RowSense::Eq);
        assert_eq!(step.reduced.rows[0].lhs, 2.0);
        assert_eq!(step.reduced.rows[0].rhs, 2.0);
        assert_eq!(step.reduced.rows[1].sense, RowSense::Le);
        assert_eq!(step.reduced.rows[1].lhs, f64::NEG_INFINITY);
        assert_eq!(step.reduced.rows[1].rhs, 2.0);
    }

    for (modes, want_kind) in [
        (RowAggModes::EXACT_ONE_ONLY, RowAggKind::ExactlyOne),
        (RowAggModes::AT_MOST_ONE_ONLY, RowAggKind::AtMostOne),
    ] {
        let step = aggregate_interchangeable_rows_with_modes(&two_each, modes, Budget::unbounded());
        assert!(step.is_some());
        if let Some(s) = step {
            assert_eq!(s.groups_merged, 1);
            assert_eq!(s.rows_removed, 1);
            assert!(matches!(
                s.map.postsolve_ops.as_slice(),
                [PostsolveOp::RowAggregation(a)] if a.kind == want_kind
            ));
        }
    }
}

#[test]
fn optional_near_miss_rejections_and_positive_edge_cases() {
    let base = base_optional_2x2();
    let run = |p: &MipProblem, m: RowAggModes| {
        aggregate_interchangeable_rows_with_modes(p, m, Budget::unbounded())
    };
    assert!(run(&base, RowAggModes::EXACT_ONE_ONLY).is_none());
    assert!(run(&base, RowAggModes::AT_MOST_ONE_ONLY).is_some());

    let reject = |label: &str, mut_fn: &dyn Fn(&mut MipProblem)| {
        let mut p = base.clone();
        mut_fn(&mut p);
        assert!(
            run(&p, RowAggModes::BOTH).is_none(),
            "near-miss '{label}' must be rejected"
        );
    };

    reject("1-ulp rhs up", &|p| p.rows[0].rhs = 1.0_f64.next_up());
    reject("1-ulp rhs down", &|p| p.rows[0].rhs = 1.0_f64.next_down());
    reject("1-ulp coeff", &|p| p.rows[0].vals[0] = 1.0_f64.next_up());
    reject("1-ulp obj", &|p| p.vars[2].obj = p.vars[2].obj.next_up());
    reject("1-ulp ext coeff", &|p| {
        p.rows[2].vals[2] = p.rows[2].vals[2].next_up();
    });
    reject("finite lhs on Le", &|p| p.rows[0].lhs = 0.0);
    reject("ranged Ge row", &|p| {
        for row in p.rows.iter_mut().take(2) {
            row.sense = RowSense::Ge;
            row.lhs = 0.0;
        }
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
    reject("ub=2 one col", &|p| {
        p.vars[1].var_type = VarType::Integer;
        p.vars[1].ub = 2.0;
    });
    reject("ub=2 both rows", &|p| {
        for j in [1, 3] {
            p.vars[j].var_type = VarType::Integer;
            p.vars[j].ub = 2.0;
        }
    });
    reject("ub=+inf", &|p| {
        p.vars[1].var_type = VarType::Integer;
        p.vars[1].ub = f64::INFINITY;
    });
    reject("ub=1+ulp", &|p| {
        p.vars[1].var_type = VarType::Integer;
        p.vars[1].ub = 1.0_f64.next_up();
    });
    reject("continuous", &|p| p.vars[0].var_type = VarType::Continuous);
    reject("lb=-1", &|p| p.vars[0].lb = -1.0);
    reject("lb=1", &|p| p.vars[0].lb = 1.0);
    reject("dup option key", &|p| {
        p.vars[1].obj = p.vars[0].obj;
        p.vars[3].obj = p.vars[2].obj;
        p.rows[2].vals = vec![1.0, 1.0, 1.0, 1.0];
    });
    reject("dup col in cand", &|p| {
        p.rows[0].cols.push(ColIdx(0));
        p.rows[0].vals.push(0.0);
    });
    reject("dup col in ext", &|p| {
        p.rows[2].cols.push(ColIdx(0));
        p.rows[2].vals.push(0.5);
    });

    let mut pos = base;
    pos.vars[0].obj = -0.0;
    pos.vars[2].obj = 0.0;
    pos.vars[0].lb = -0.0;
    pos.vars[2].lb = 0.0;
    for j in [1, 3] {
        pos.vars[j].var_type = VarType::Integer;
        pos.vars[j].ub = 1.0;
    }
    let step = run(&pos, RowAggModes::AT_MOST_ONE_ONLY);
    assert!(step.is_some());
    if let Some(s) = step {
        let orig = s.map.try_unmap_solution(&[0.0, 1.0]);
        assert!(orig.is_ok());
        if let Ok(vals) = orig {
            assert!(verify_original_solution(&pos, &vals).is_some());
        }
    }
}

#[test]
fn forced_hash_collision_with_mixed_kinds_and_mismatched_keys() {
    let prob = build_forced_collision_mixed_problem();
    let normal =
        aggregate_interchangeable_rows_with_modes(&prob, RowAggModes::BOTH, Budget::unbounded());
    let collided = aggregate_interchangeable_rows_with_modes_forced_collision(
        &prob,
        RowAggModes::BOTH,
        Budget::unbounded(),
    );
    assert!(normal.is_some() && collided.is_some());
    if let (Some(n), Some(c)) = (normal, collided) {
        assert_eq!(n.groups_merged, 2);
        assert_eq!(c.groups_merged, 2);
        assert_eq!(n.cols_removed, 4);
        assert_eq!(c.cols_removed, 4);
        assert_eq!(n.map.reduced_to_orig, c.map.reduced_to_orig);
    }

    let one_each = MipProblem::new(
        "coll_one_each".to_string(),
        "obj".to_string(),
        ObjSense::Minimize,
        0.0,
        vec![
            bin_var("a0", 1.0),
            bin_var("a1", 2.0),
            bin_var("b0", 1.0),
            bin_var("b1", 2.0),
        ],
        vec![eq_one_row("eq", &[0, 1]), le_one_row("le", &[2, 3])],
    );
    assert!(
        aggregate_interchangeable_rows_with_modes_forced_collision(
            &one_each,
            RowAggModes::BOTH,
            Budget::unbounded()
        )
        .is_none()
    );
}

#[test]
fn fractional_lifting_at_most_one_and_lp_equivalence() {
    let map = PresolveMap {
        orig_num_vars: 6,
        reduced_to_orig: vec![0, 1],
        fixed_values: vec![None; 6],
        postsolve_ops: vec![PostsolveOp::RowAggregation(RowAggregationOp {
            kind: RowAggKind::AtMostOne,
            num_rows: 3,
            num_options: 2,
            row_option_cols: vec![0, 1, 2, 3, 4, 5],
        })],
    };

    for (vals, exp_r) in [
        ([0.0, 0.0], [0.0, 0.0]),
        ([0.6, 0.9], [0.2, 0.3]),
        ([1.2, 1.8], [0.4, 0.6]),
    ] {
        let lifted = map.try_unmap_fractional(&vals);
        assert!(lifted.is_ok(), "failed for {vals:?}: {lifted:?}");
        if let Ok(x) = lifted {
            for r in 0..3 {
                assert!((x[2 * r] - exp_r[0]).abs() <= 1e-12);
                assert!((x[2 * r + 1] - exp_r[1]).abs() <= 1e-12);
            }
        }
    }
    assert_eq!(
        map.try_unmap_fractional(&[1.6, 1.6]),
        Err(PostsolveError::TotalMismatch)
    );
    assert_eq!(
        map.try_unmap_fractional(&[-0.1, 1.0]),
        Err(PostsolveError::CountOutOfRange)
    );
    assert_eq!(
        map.try_unmap_fractional(&[3.1, 0.0]),
        Err(PostsolveError::CountOutOfRange)
    );
    assert_eq!(
        map.try_unmap_fractional(&[f64::NAN, 0.0]),
        Err(PostsolveError::NonFiniteCount)
    );

    let prob = base_optional_2x2();
    let step = aggregate_interchangeable_rows_with_modes(
        &prob,
        RowAggModes::AT_MOST_ONE_ONLY,
        Budget::unbounded(),
    );
    assert!(step.is_some());
    if let Some(s) = step {
        let orig_lp = solve_lp(
            &LpProblem::from_mip(&prob, None, None),
            &LpConfig::default(),
        );
        let red_lp = solve_lp(
            &LpProblem::from_mip(&s.reduced, None, None),
            &LpConfig::default(),
        );
        assert_eq!(orig_lp.status, LpStatus::Optimal);
        assert_eq!(red_lp.status, LpStatus::Optimal);
        assert!((orig_lp.obj_value - red_lp.obj_value).abs() <= 1e-6);
        let lifted = s.map.try_unmap_fractional(&red_lp.primal);
        assert!(lifted.is_ok());
        if let Ok(x) = lifted {
            check_lp_feasible(&prob, &x);
            assert!((prob.eval_obj(&x) - red_lp.obj_value).abs() <= 1e-6);
        }
    }
}

#[test]
fn property_reordered_options_exact_projection_and_lifting() {
    let mut rng = Rng(0x517c_c1b7_2722_0a95);
    let mut agg_count = 0usize;
    for id in 0..200 {
        let prob = gen_random_optional_mip(&mut rng, id);
        let Some(step) = aggregate_interchangeable_rows_with_modes(
            &prob,
            RowAggModes::AT_MOST_ONE_ONLY,
            Budget::unbounded(),
        ) else {
            continue;
        };
        agg_count += 1;
        let mut red_to_grp: Vec<Vec<usize>> =
            step.map.reduced_to_orig.iter().map(|&j| vec![j]).collect();
        for op in &step.map.postsolve_ops {
            if let PostsolveOp::RowAggregation(agg) = op {
                for opt in 0..agg.num_options {
                    let rep = agg.col(0, opt);
                    if let Some(pos) = step.map.reduced_to_orig.iter().position(|&c| c == rep) {
                        red_to_grp[pos] = (0..agg.num_rows).map(|r| agg.col(r, opt)).collect();
                    }
                }
            }
        }
        let mut orig_proj: BTreeMap<Vec<i64>, i64> = BTreeMap::new();
        enumerate_integer_box(&prob, |x, obj| {
            let proj: Vec<i64> = red_to_grp
                .iter()
                .map(|cols| cols.iter().map(|&c| x[c]).sum())
                .collect();
            orig_proj.insert(proj, (obj * 1e4).round() as i64);
        });
        let mut red_set: BTreeMap<Vec<i64>, i64> = BTreeMap::new();
        enumerate_integer_box(&step.reduced, |y, red_obj| {
            let y_f: Vec<f64> = y.iter().map(|&v| v as f64).collect();
            let lifted = step.map.try_unmap_solution(&y_f);
            assert!(lifted.is_ok(), "model {id}: lift failed {lifted:?}");
            if let Ok(orig_x) = lifted {
                let verified = verify_original_solution(&prob, &orig_x);
                assert!(verified.is_some(), "model {id}: infeasible lift");
                if let Some(o) = verified {
                    assert!((o - red_obj).abs() <= 1e-9);
                }
            }
            red_set.insert(y.to_vec(), (red_obj * 1e4).round() as i64);
        });
        assert_eq!(orig_proj, red_set, "model {id}: projection mismatch");
    }
    assert!(agg_count >= 180);
}

#[test]
fn multilayer_and_composed_postsolve_ops() {
    let grid = build_two_layer_opt_eq_grid();
    let s1 =
        aggregate_interchangeable_rows_with_modes(&grid, RowAggModes::BOTH, Budget::unbounded());
    assert!(s1.is_some());
    if let Some(s1) = s1 {
        let s2 = aggregate_interchangeable_rows_with_modes(
            &s1.reduced,
            RowAggModes::BOTH,
            Budget::unbounded(),
        );
        assert!(s2.is_some());
        if let Some(s2) = s2 {
            let composed = s1.map.compose(&s2.map);
            assert_eq!(s2.reduced.num_vars(), 4);
            enumerate_integer_box(&s2.reduced, |z, red_obj| {
                let z_f: Vec<f64> = z.iter().map(|&v| v as f64).collect();
                let lifted = composed.try_unmap_solution(&z_f);
                assert!(lifted.is_ok(), "2-layer lift failed: {lifted:?}");
                if let Ok(orig_x) = lifted {
                    let verified = verify_original_solution(&grid, &orig_x);
                    assert!(verified.is_some());
                    if let Some(o) = verified {
                        assert!((o - red_obj).abs() <= 1e-9);
                    }
                }
            });
        }
    }

    let composed = build_composed_all_ops_map();
    let int_sol = composed.try_unmap_solution(&[1.0, 1.0, 0.0, 1.0, 1.0]);
    assert!(int_sol.is_ok());
    if let Ok(x) = int_sol {
        assert!((x[0] + x[1] - 1.0).abs() <= 1e-9 && (x[2] + x[3] - 1.0).abs() <= 1e-9);
        assert!((x[4] + x[5] - 1.0).abs() <= 1e-9 && (x[6] + x[7]).abs() <= 1e-9);
        assert!((x[8] + x[9] - 1.0).abs() <= 1e-9 && (x[8] + x[10] - 1.0).abs() <= 1e-9);
    }
    let frac_sol = composed.try_unmap_fractional(&[0.5, 1.5, 0.25, 0.5, 1.25]);
    assert!(frac_sol.is_ok());
    if let Ok(x) = frac_sol {
        assert!((x[0] - 0.25).abs() <= 1e-9 && (x[1] - 0.75).abs() <= 1e-9);
        assert!((x[4] - 0.125).abs() <= 1e-9 && (x[7] - 0.25).abs() <= 1e-9);
        assert!((x[8] + x[9] - 1.25).abs() <= 1e-9 && (x[8] + x[10] - 1.0).abs() <= 1e-9);
    }
}

#[test]
fn end_to_end_solve_paranoia_zero_and_partial_occupancy_min_and_max() {
    for sense in [ObjSense::Minimize, ObjSense::Maximize] {
        for zero_occupied in [true, false] {
            let (prob, witness) = build_e2e_optional_problem(sense, zero_occupied);
            let dbg = DebugSolution::new(witness, 1e-6);

            let mut base_toggles = SolverToggles::default();
            base_toggles.disable(Component::RowAggregation);
            base_toggles.disable(Component::RowAggregationOptional);
            let base = solve_mip(
                &prob,
                &SolveConfig {
                    toggles: base_toggles,
                    debug_solution: Some(dbg.clone()),
                    ..SolveConfig::default()
                },
            );
            assert_eq!(base.stats.status, SolveStatus::Optimal);
            assert!(
                !base
                    .stats
                    .telemetry
                    .presolve_passes
                    .contains_key("row_aggregation")
            );
            let base_obj = base.stats.primal_bound.unwrap_or(f64::NAN);

            for (en_exact, en_opt, no_cleanup) in [
                (false, true, false),
                (true, false, false),
                (true, true, false),
                (true, true, true),
            ] {
                let mut toggles = SolverToggles::default();
                if !en_exact {
                    toggles.disable(Component::RowAggregation);
                }
                if !en_opt {
                    toggles.disable(Component::RowAggregationOptional);
                }
                if no_cleanup {
                    toggles.disable(Component::RowAggregationCleanup);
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
                let sub = out
                    .stats
                    .telemetry
                    .presolve_passes
                    .get("row_aggregation")
                    .map_or(0, |p| p.vars_substituted);
                if en_opt {
                    assert!(
                        sub >= 6,
                        "expected optional rows aggregated (sense={sense:?}, zero={zero_occupied}, en_exact={en_exact}, no_cleanup={no_cleanup}): sub={sub}"
                    );
                } else {
                    assert_eq!(
                        sub, 0,
                        "row_aggregation alone must not aggregate optional rows (sub={sub})"
                    );
                }
                let obj = out.stats.primal_bound.unwrap_or(f64::NAN);
                assert!((obj - base_obj).abs() <= 1e-6);
                let vals = out.solution.as_ref().map(|s| s.values.as_slice());
                assert!(vals.is_some());
                if let Some(v) = vals {
                    assert!(verify_original_solution(&prob, v).is_some());
                    let occ: f64 = v[0..9].iter().sum();
                    let expected_occ = if zero_occupied { 0.0 } else { 2.0 };
                    assert!((occ - expected_occ).abs() <= 1e-6);
                }
            }
        }
    }
}

#[test]
fn generalized_integral_block_theorem_cyclic_quotient_remainder_lift() {
    let mut rng = Rng(0x243f_6a88_85a3_08d3);
    for _case in 0..250 {
        let num_rows = 2 + rng.gen_range(5);
        let num_opts = 2 + rng.gen_range(4);
        let upper: Vec<usize> = (0..num_opts).map(|_| 1 + rng.gen_range(4)).collect();
        let u_sum: usize = upper.iter().sum();
        let lo = rng.gen_range(u_sum + 1);
        let hi = lo + rng.gen_range(u_sum - lo + 1);

        let target = num_rows * lo + rng.gen_range(num_rows * (hi - lo) + 1);
        let mut agg_y = vec![0usize; num_opts];
        let mut rem_need = target;
        let mut cap_left: usize = upper.iter().map(|&uj| num_rows * uj).sum();
        for opt in 0..num_opts {
            let cap_j = num_rows * upper[opt];
            cap_left -= cap_j;
            let min_j = rem_need.saturating_sub(cap_left);
            let max_j = rem_need.min(cap_j);
            let pick = min_j + rng.gen_range(max_j - min_j + 1);
            agg_y[opt] = pick;
            rem_need -= pick;
        }
        assert_eq!(rem_need, 0);

        let mut lift_x = vec![vec![0usize; num_opts]; num_rows];
        let mut cursor = 0usize;
        for opt in 0..num_opts {
            let (q_j, r_j) = (agg_y[opt] / num_rows, agg_y[opt] % num_rows);
            for row in &mut lift_x {
                row[opt] = q_j;
            }
            for step in 0..r_j {
                lift_x[(cursor + step) % num_rows][opt] += 1;
            }
            cursor = (cursor + r_j) % num_rows;
        }

        for (opt, &yj) in agg_y.iter().enumerate() {
            assert_eq!(lift_x.iter().map(|row| row[opt]).sum::<usize>(), yj);
            for row in &lift_x {
                assert!(row[opt] <= upper[opt]);
            }
        }
        for row in &lift_x {
            let row_sum: usize = row.iter().sum();
            assert!(row_sum >= lo && row_sum <= hi);
        }
    }
}

#[test]
fn counterexample_two_disjoint_triangles_lose_integrality_under_naive_quotient() {
    let (orig, quotient) = build_two_triangles_and_quotient();
    assert!(
        aggregate_interchangeable_rows_with_modes(&orig, RowAggModes::BOTH, Budget::unbounded())
            .is_none()
    );

    let mut orig_opt = 0.0_f64;
    let mut has_lift_for_111 = false;
    enumerate_integer_box(&orig, |x, obj| {
        orig_opt = orig_opt.max(obj);
        if x[0] + x[3] == 1 && x[1] + x[4] == 1 && x[2] + x[5] == 1 {
            has_lift_for_111 = true;
        }
    });
    assert_eq!(orig_opt, 2.0);
    assert!(!has_lift_for_111);

    let mut quotient_opt = 0.0_f64;
    let mut quotient_allows_111 = false;
    enumerate_integer_box(&quotient, |y, obj| {
        quotient_opt = quotient_opt.max(obj);
        if y == [1, 1, 1] {
            quotient_allows_111 = true;
        }
    });
    assert!(quotient_allows_111);
    assert_eq!(quotient_opt, 3.0);
    assert!(quotient_opt > orig_opt);
}
