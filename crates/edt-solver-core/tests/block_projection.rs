//! Integration, property, invariance, and paranoia tests for complete small-block projection
//! and independently checkable exact rational price bounds.

use edt_solver_core::budget::Budget;
use edt_solver_core::index::ColIdx;
use edt_solver_core::lp::{LpConfig, LpProblem, LpStatus, solve_lp};
use edt_solver_core::paranoia::DebugSolution;
use edt_solver_core::presolve::{
    BlockEnumResult, BlockProjOutcome, BlockProjectionConfig, compute_checked_price_bound,
    enumerate_block_complete, presolve_mip_with_options, project_small_blocks,
};
use edt_solver_core::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use edt_solver_core::reformulate::Rat128;
use edt_solver_core::search::heuristics::verify_original_solution;
use edt_solver_core::solve::{SolveConfig, solve_mip};
use edt_solver_core::stats::SolveStatus;
use edt_solver_core::toggles::{Component, SolverToggles};

fn mk_mip(
    name: &str,
    sense: ObjSense,
    offset: f64,
    vars: Vec<Variable>,
    rows: Vec<ConstraintRow>,
) -> MipProblem {
    MipProblem::new(name.into(), "obj".into(), sense, offset, vars, rows)
}

fn bin_v(name: &str, obj: f64) -> Variable {
    mk_var(name, VarType::Binary, 0.0, 1.0, obj)
}

fn le_row(name: &str, rhs: f64, cols: &[usize], vals: &[f64]) -> ConstraintRow {
    mk_row(name, RowSense::Le, f64::NEG_INFINITY, rhs, cols, vals)
}

fn ge_row(name: &str, lhs: f64, cols: &[usize], vals: &[f64]) -> ConstraintRow {
    mk_row(name, RowSense::Ge, lhs, f64::INFINITY, cols, vals)
}

fn mk_var(name: &str, var_type: VarType, lb: f64, ub: f64, obj: f64) -> Variable {
    Variable {
        name: name.to_string(),
        var_type,
        lb,
        ub,
        obj,
    }
}

fn mk_row(
    name: &str,
    sense: RowSense,
    lhs: f64,
    rhs: f64,
    cols: &[usize],
    vals: &[f64],
) -> ConstraintRow {
    ConstraintRow {
        name: name.to_string(),
        sense,
        lhs,
        rhs,
        cols: cols.iter().map(|&c| ColIdx(c as u32)).collect(),
        vals: vals.to_vec(),
    }
}

fn bp_toggles(cfg: BlockProjectionConfig) -> SolverToggles {
    let mut t = SolverToggles::default();
    t.set_block_projection_config(cfg);
    t
}

fn no_bp_toggles() -> SolverToggles {
    let mut t = SolverToggles::default();
    t.disable(Component::BlockProjection);
    t
}

type SolveSummary = (SolveStatus, Option<f64>, Option<f64>, Option<Vec<f64>>);

fn solve_with_bp(
    prob: &MipProblem,
    cfg: BlockProjectionConfig,
    dbg: Option<DebugSolution>,
) -> SolveSummary {
    let out = solve_mip(
        prob,
        &SolveConfig {
            time_limit_s: 10.0,
            seed: 42,
            debug_solution: dbg,
            toggles: bp_toggles(cfg),
            ..SolveConfig::default()
        },
    );
    (
        out.stats.status,
        out.stats.dual_bound,
        out.stats.primal_bound,
        out.solution.map(|s| s.values),
    )
}

fn repeated_overlapping_blocks_mip(
    m: usize,
    sense: ObjSense,
    obj_scale: f64,
    obj_offset: f64,
    rhs0: f64,
    rhs1: f64,
) -> MipProblem {
    let sign = match sense {
        ObjSense::Minimize => 1.0,
        ObjSense::Maximize => -1.0,
    };
    let mut vars = Vec::new();
    let mut rows = Vec::new();
    let mut link0_cols = Vec::new();
    let mut link1_cols = Vec::new();

    for b in 0..m {
        let base = b * 3;
        vars.push(bin_v(&format!("z_{b}"), sign * 3.0 * obj_scale));
        vars.push(mk_var(
            &format!("a_{b}"),
            VarType::Integer,
            0.0,
            2.0,
            sign * 1.0 * obj_scale,
        ));
        vars.push(mk_var(
            &format!("b_{b}"),
            VarType::Integer,
            0.0,
            2.0,
            sign * 2.0 * obj_scale,
        ));
        rows.push(le_row(
            &format!("loc_cap_{b}"),
            0.0,
            &[base, base + 1, base + 2],
            &[-5.0, 2.0, 3.0],
        ));
        rows.push(le_row(
            &format!("loc_sum_{b}"),
            2.0,
            &[base + 1, base + 2],
            &[1.0, 1.0],
        ));
        link0_cols.push(base + 1);
        link1_cols.push(base + 2);
    }

    rows.push(ge_row("link_a", rhs0, &link0_cols, &vec![1.0; m]));
    rows.push(ge_row("link_b", rhs1, &link1_cols, &vec![1.0; m]));

    mk_mip("rep_overlap", sense, obj_offset, vars, rows)
}

fn brute_force_opt(prob: &MipProblem) -> Option<f64> {
    fn rec(
        prob: &MipProblem,
        lbs: &[i64],
        ubs: &[i64],
        j: usize,
        cur: &mut [f64],
        best: &mut Option<f64>,
    ) {
        if j == cur.len() {
            if let Some(obj) = verify_original_solution(prob, cur) {
                let better = match (*best, prob.obj_sense) {
                    (None, _) => true,
                    (Some(b), ObjSense::Minimize) => obj < b,
                    (Some(b), ObjSense::Maximize) => obj > b,
                };
                if better {
                    *best = Some(obj);
                }
            }
            return;
        }
        for v in lbs[j]..=ubs[j] {
            cur[j] = v as f64;
            rec(prob, lbs, ubs, j + 1, cur, best);
        }
    }

    let lbs: Vec<i64> = prob.vars.iter().map(|v| v.lb as i64).collect();
    let ubs: Vec<i64> = prob.vars.iter().map(|v| v.ub as i64).collect();
    let mut cur = vec![0.0; prob.num_vars()];
    let mut best: Option<f64> = None;
    rec(prob, &lbs, &ubs, 0, &mut cur, &mut best);
    best
}

fn verify_bidirectional_projection(
    orig: &MipProblem,
    reduced: &MipProblem,
    map: &edt_solver_core::presolve::PresolveMap,
    lbs: &[i64],
    ubs: &[i64],
    j: usize,
    cur: &mut [f64],
) {
    if j == cur.len() {
        if let Some(orig_obj) = verify_original_solution(orig, cur) {
            let red = map.project_to_reduced(cur);
            assert!(red.is_some(), "every original feasible point must project");
            if let Some(y) = red {
                let red_obj = verify_original_solution(reduced, &y);
                assert!(red_obj.is_some(), "projected count vector must be feasible");
                if let Some(ro) = red_obj {
                    assert!(
                        ro <= orig_obj + 1e-9,
                        "projected cost {ro} > orig {orig_obj}"
                    );
                    let lifted = map.try_unmap_solution(&y);
                    assert!(lifted.is_ok(), "count vector must lift cleanly");
                    if let Ok(x_lift) = lifted {
                        let lift_obj = verify_original_solution(orig, &x_lift);
                        assert!(lift_obj.is_some(), "lifted solution must be feasible");
                        assert!((lift_obj.unwrap_or(f64::NAN) - ro).abs() <= 1e-9);
                    }
                }
            }
        }
        return;
    }
    for v in lbs[j]..=ubs[j] {
        cur[j] = v as f64;
        verify_bidirectional_projection(orig, reduced, map, lbs, ubs, j + 1, cur);
    }
}

fn permute_problem(prob: &MipProblem, col_perm: &[usize], row_perm: &[usize]) -> MipProblem {
    let mut inv_col = vec![0usize; col_perm.len()];
    for (new_j, &old_j) in col_perm.iter().enumerate() {
        inv_col[old_j] = new_j;
    }
    let vars = col_perm.iter().map(|&j| prob.vars[j].clone()).collect();
    let rows = row_perm
        .iter()
        .map(|&r| {
            let row = &prob.rows[r];
            let cols = row
                .cols
                .iter()
                .map(|c| ColIdx(inv_col[c.as_usize()] as u32))
                .collect();
            ConstraintRow {
                name: row.name.clone(),
                sense: row.sense,
                lhs: row.lhs,
                rhs: row.rhs,
                cols,
                vals: row.vals.clone(),
            }
        })
        .collect();
    MipProblem::new(
        format!("{}_perm", prob.name),
        prob.obj_name.clone(),
        prob.obj_sense,
        prob.obj_offset,
        vars,
        rows,
    )
}

#[test]
fn exhaustive_small_mip_property_and_permutation_invariance() {
    let cfg = BlockProjectionConfig::default();
    for &(rhs0, rhs1) in &[(2.0, 2.0), (3.0, 1.0), (1.0, 3.0), (5.0, 0.0)] {
        let prob = repeated_overlapping_blocks_mip(3, ObjSense::Minimize, 1.0, 0.0, rhs0, rhs1);
        let bf = brute_force_opt(&prob);
        let proj = project_small_blocks(&prob, &cfg, Budget::unbounded());
        assert!(matches!(proj, BlockProjOutcome::Projected(_)));
        // Verify BOTH directions of the optimal-value proof on every original feasible point
        // and lifted count point.
        if let BlockProjOutcome::Projected(step) = proj {
            let mut cur = vec![0.0; prob.num_vars()];
            let lbs: Vec<i64> = prob.vars.iter().map(|v| v.lb as i64).collect();
            let ubs: Vec<i64> = prob.vars.iter().map(|v| v.ub as i64).collect();
            verify_bidirectional_projection(
                &prob,
                &step.reduced,
                &step.map,
                &lbs,
                &ubs,
                0,
                &mut cur,
            );
        }
        let (st, dual, primal, sol) = solve_with_bp(&prob, cfg, None);
        assert_eq!(st, SolveStatus::Optimal);
        assert!(bf.is_some());
        if let (Some(bf_obj), Some(p_obj), Some(d_obj), Some(vals)) = (bf, primal, dual, sol) {
            assert!((p_obj - bf_obj).abs() <= 1e-9);
            assert!((d_obj - bf_obj).abs() <= 1e-9);
            assert_eq!(verify_original_solution(&prob, &vals), Some(p_obj));
        }
    }

    let base = repeated_overlapping_blocks_mip(4, ObjSense::Minimize, 1.0, 2.5, 4.0, 3.0);
    let col_perm = [11, 2, 7, 0, 9, 4, 1, 10, 6, 3, 8, 5];
    let row_perm = [9, 3, 0, 7, 2, 8, 5, 1, 6, 4];
    let perm = permute_problem(&base, &col_perm, &row_perm);

    let (st_a, _, p_a, _) = solve_with_bp(&base, cfg, None);
    let (st_b, _, p_b, sol_b) = solve_with_bp(&perm, cfg, None);
    assert_eq!(st_a, SolveStatus::Optimal);
    assert_eq!(st_b, SolveStatus::Optimal);
    assert!((p_a.unwrap_or(0.0) - p_b.unwrap_or(1.0)).abs() <= 1e-9);
    if let Some(vals) = sol_b {
        assert!(verify_original_solution(&perm, &vals).is_some());
    }
}

#[test]
fn heterogeneous_blocks_merge_and_lift_separate_witnesses() {
    let vars = vec![
        bin_v("x0", 1.0),
        bin_v("x1", 4.0),
        bin_v("w0", 1.0),
        bin_v("w1", 3.0),
        bin_v("u0", 0.0),
        bin_v("u1", 1.0),
        bin_v("u2", 4.0),
    ];
    let rows = vec![
        le_row("b0_loc", 1.0, &[0, 1], &[1.0, 1.0]),
        ge_row("b1_loc", 0.0, &[2, 3], &[1.0, -1.0]),
        mk_row("b2_loc", RowSense::Eq, 1.0, 1.0, &[4, 5, 6], &[1.0; 3]),
        ge_row(
            "link",
            4.0,
            &[0, 1, 2, 3, 5, 6],
            &[1.0, 2.0, 1.0, 1.0, 1.0, 2.0],
        ),
    ];
    let prob = mk_mip("hetero", ObjSense::Minimize, 0.0, vars, rows);
    let cfg = BlockProjectionConfig {
        max_block_vars: 4,
        ..BlockProjectionConfig::default()
    };
    let proj = project_small_blocks(&prob, &cfg, Budget::unbounded());
    assert!(
        matches!(proj, BlockProjOutcome::Projected(ref s) if s.metrics.families_merged == 1 && s.metrics.blocks_complete == 3),
        "heterogeneous blocks must merge into 1 family: {proj:?}"
    );
    let bf = brute_force_opt(&prob).unwrap_or(f64::NAN);
    assert!((bf - 6.0).abs() <= 1e-9);
    let (st, dual, primal, sol) = solve_with_bp(&prob, cfg, None);
    assert_eq!(st, SolveStatus::Optimal);
    assert!((primal.unwrap_or(0.0) - bf).abs() <= 1e-9);
    assert!((dual.unwrap_or(0.0) - bf).abs() <= 1e-9);
    assert_eq!(
        verify_original_solution(&prob, &sol.unwrap_or_default()),
        Some(bf)
    );
}

#[test]
fn maximize_non_unit_scale_offset_negative_costs_and_signed_integer_bounds() {
    let cfg = BlockProjectionConfig::default();
    for &(sense, scale, offset) in &[
        (ObjSense::Minimize, 5.0, 17.5),
        (ObjSense::Maximize, 5.0, 17.5),
        (ObjSense::Maximize, 0.5, -11.25),
    ] {
        let prob = repeated_overlapping_blocks_mip(5, sense, scale, offset, 5.0, 3.0);
        let (st_bp, dual_bp, primal_bp, sol_bp) = solve_with_bp(&prob, cfg, None);
        let out_ref = solve_mip(
            &prob,
            &SolveConfig {
                toggles: no_bp_toggles(),
                ..SolveConfig::default()
            },
        );
        assert_eq!(st_bp, SolveStatus::Optimal);
        assert_eq!(out_ref.stats.status, SolveStatus::Optimal);
        let ref_obj = out_ref.stats.primal_bound.unwrap_or(f64::NAN);
        assert!((primal_bp.unwrap_or(f64::NAN) - ref_obj).abs() <= 1e-7);
        assert!((dual_bp.unwrap_or(f64::NAN) - ref_obj).abs() <= 1e-7);
        assert!(verify_original_solution(&prob, &sol_bp.unwrap_or_default()).is_some());
    }

    let mut vars = Vec::new();
    let mut rows = Vec::new();
    let mut link_cols = Vec::new();
    let mut link_vals = Vec::new();
    for b in 0..5 {
        let base = b * 2;
        vars.push(mk_var(
            &format!("neg_{b}"),
            VarType::Integer,
            -2.0,
            1.0,
            -3.0,
        ));
        vars.push(mk_var(&format!("pos_{b}"), VarType::Integer, 1.0, 3.0, 2.0));
        rows.push(mk_row(
            &format!("loc_{b}"),
            RowSense::Le,
            f64::NEG_INFINITY,
            2.0,
            &[base, base + 1],
            &[1.0, 1.0],
        ));
        link_cols.extend_from_slice(&[base, base + 1]);
        link_vals.extend_from_slice(&[1.0, -1.0]);
    }
    rows.push(mk_row(
        "wide_link",
        RowSense::Le,
        f64::NEG_INFINITY,
        -3.0,
        &link_cols,
        &link_vals,
    ));
    let signed_prob = mk_mip("signed_bounds", ObjSense::Minimize, -4.0, vars, rows);
    assert!(matches!(
        project_small_blocks(&signed_prob, &cfg, Budget::unbounded()),
        BlockProjOutcome::Projected(_)
    ));
    let (st_bp, _, p_bp, sol_bp) = solve_with_bp(&signed_prob, cfg, None);
    let out_ref = solve_mip(
        &signed_prob,
        &SolveConfig {
            toggles: no_bp_toggles(),
            ..SolveConfig::default()
        },
    );
    assert_eq!(st_bp, SolveStatus::Optimal);
    assert_eq!(out_ref.stats.status, SolveStatus::Optimal);
    assert!((p_bp.unwrap_or(0.0) - out_ref.stats.primal_bound.unwrap_or(1.0)).abs() <= 1e-8);
    assert!(verify_original_solution(&signed_prob, &sol_bp.unwrap_or_default()).is_some());
}

#[test]
fn checked_price_bound_handles_unprojected_unbounded_loose_prices_and_infeasible_blocks() {
    let make_prob = |s_obj: f64, s_lb: f64, s_ub: f64| {
        let vars = vec![
            bin_v("x0", 2.0),
            bin_v("x1", 3.0),
            bin_v("x2", 2.0),
            bin_v("x3", 3.0),
            mk_var("s", VarType::Continuous, s_lb, s_ub, s_obj),
        ];
        let rows = vec![
            le_row("b0", 1.0, &[0, 1], &[1.0, 1.0]),
            le_row("b1", 1.0, &[2, 3], &[1.0, 1.0]),
            ge_row("link", 3.0, &[0, 1, 2, 3, 4], &[1.0, 2.0, 1.0, 2.0, 1.0]),
        ];
        mk_mip("unproj_test", ObjSense::Minimize, 0.0, vars, rows)
    };

    let cfg = BlockProjectionConfig::default();
    let p_rc_zero = make_prob(1.5, f64::NEG_INFINITY, f64::INFINITY);
    let b0_res = enumerate_block_complete(&p_rc_zero, &[0, 1], &cfg, Budget::unbounded());
    let b1_res = enumerate_block_complete(&p_rc_zero, &[2, 3], &cfg, Budget::unbounded());
    assert!(matches!(b0_res, BlockEnumResult::Complete(_)));
    assert!(matches!(b1_res, BlockEnumResult::Complete(_)));
    let (BlockEnumResult::Complete(b0), BlockEnumResult::Complete(b1)) = (b0_res, b1_res) else {
        return;
    };
    let blocks = [b0, b1];

    let ok_bound = compute_checked_price_bound(&p_rc_zero, &blocks, &[(2, 1.5)], 1_000);
    assert!(ok_bound.is_some());
    if let Some(cb) = ok_bound {
        assert_eq!(
            cb.exact_min_bound,
            Rat128::new(9, 2).unwrap_or(Rat128::ZERO)
        );
        assert!((cb.safe_min_f64 - 4.5).abs() <= 1e-12);
    }
    assert_eq!(
        compute_checked_price_bound(&p_rc_zero, &blocks, &[(2, 1.0)], 1_000),
        None
    );

    let p_int = make_prob(0.0, 0.0, 0.0);
    let loose = compute_checked_price_bound(&p_int, &blocks, &[(2, 0.0)], 1_000);
    assert!(loose.is_some());
    if let Some(cb) = loose {
        assert_eq!(cb.exact_min_bound, Rat128::ZERO);
        assert!((cb.lattice_min_f64 - 0.0).abs() <= 1e-12);
        assert_eq!(cb.prices_used.len(), 0);
    }
    let clamped = compute_checked_price_bound(&p_int, &blocks, &[(0, -10.0), (2, -5.0)], 1_000);
    assert!(clamped.is_some());
    if let Some(cb) = clamped {
        assert_eq!(cb.exact_min_bound, Rat128::ZERO);
        assert_eq!(cb.prices_used.len(), 0);
    }

    let inf_prob = mk_mip(
        "inf_blk",
        ObjSense::Minimize,
        0.0,
        vec![bin_v("x0", 1.0), bin_v("x1", 1.0)],
        vec![ge_row("bad", 3.0, &[0, 1], &[1.0, 1.0])],
    );
    assert!(matches!(
        project_small_blocks(&inf_prob, &cfg, Budget::unbounded()),
        BlockProjOutcome::Infeasible
    ));
    assert_eq!(
        solve_with_bp(&inf_prob, cfg, None).0,
        SolveStatus::Infeasible
    );
}

#[test]
fn incomplete_enumeration_and_unrelated_control_do_not_project() {
    let prob = repeated_overlapping_blocks_mip(4, ObjSense::Minimize, 1.0, 0.0, 3.0, 2.0);
    let tight_dom = BlockProjectionConfig {
        max_domain_size: 2,
        ..BlockProjectionConfig::default()
    };
    assert!(matches!(
        enumerate_block_complete(&prob, &[0, 1, 2], &tight_dom, Budget::unbounded()),
        BlockEnumResult::Incomplete(_)
    ));
    assert!(matches!(
        project_small_blocks(&prob, &tight_dom, Budget::unbounded()),
        BlockProjOutcome::NoChange(m) if m.blocks_incomplete >= 1 && m.families_merged == 0
    ));

    let tight_cfg = BlockProjectionConfig {
        max_configs_per_block: 1,
        ..BlockProjectionConfig::default()
    };
    assert!(matches!(
        enumerate_block_complete(&prob, &[0, 1, 2], &tight_cfg, Budget::unbounded()),
        BlockEnumResult::Incomplete(_)
    ));
    assert!(matches!(
        project_small_blocks(&prob, &tight_cfg, Budget::unbounded()),
        BlockProjOutcome::NoChange(m) if m.blocks_incomplete >= 1 && m.families_merged == 0
    ));

    let ctrl_vars: Vec<Variable> = (0..10u32)
        .map(|j| bin_v(&format!("k{j}"), -(f64::from(j) + 3.0)))
        .collect();
    let ctrl_rows = vec![le_row(
        "knap",
        17.0,
        &(0..10).collect::<Vec<_>>(),
        &[2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
    )];
    let ctrl = mk_mip("ctrl", ObjSense::Minimize, 0.0, ctrl_vars, ctrl_rows);
    let enabled = BlockProjectionConfig::default();
    assert!(matches!(
        project_small_blocks(&ctrl, &enabled, Budget::unbounded()),
        BlockProjOutcome::NoChange(m) if m.families_merged == 0
    ));
}

#[test]
fn paranoia_debug_solution_with_non_optimal_local_witness_passes() {
    // Each block has (z in {0,1}, a in {0,1,2}, c in {0,1,2}) with incomparable local rows:
    //   2a + 3c - 5z <= 0  and  3a + 2c - 5z <= 0
    // Neither `a` nor `c` dominates the other, and `c` is required for ext=2 (a=1,c=1).
    // For ext=1, (z=1,a=0,c=1) has cost 7 while optimal witness (z=1,a=1,c=0) has cost 4.
    let m = 5usize;
    let mut vars = Vec::new();
    let mut rows = Vec::new();
    let mut link_cols = Vec::new();
    for b in 0..m {
        let base = b * 3;
        vars.push(bin_v(&format!("z_{b}"), 3.0));
        vars.push(mk_var(&format!("a_{b}"), VarType::Integer, 0.0, 2.0, 1.0));
        vars.push(mk_var(&format!("c_{b}"), VarType::Integer, 0.0, 2.0, 4.0));
        rows.push(le_row(
            &format!("loc1_{b}"),
            0.0,
            &[base, base + 1, base + 2],
            &[-5.0, 2.0, 3.0],
        ));
        rows.push(le_row(
            &format!("loc2_{b}"),
            0.0,
            &[base, base + 1, base + 2],
            &[-5.0, 3.0, 2.0],
        ));
        link_cols.extend_from_slice(&[base + 1, base + 2]);
    }
    rows.push(ge_row("demand", 3.0, &link_cols, &vec![1.0; m * 2]));
    let prob = mk_mip("non_opt_wit", ObjSense::Minimize, 0.0, vars, rows);

    // Feasible debug witness using suboptimal local assignments (z=1,a=0,c=1) -> obj = 21, opt = 12.
    let mut dbg_vals = vec![0.0; m * 3];
    for b in 0..3 {
        dbg_vals[b * 3] = 1.0;
        dbg_vals[b * 3 + 2] = 1.0;
    }
    assert_eq!(verify_original_solution(&prob, &dbg_vals), Some(21.0));
    let dbg = DebugSolution::new(dbg_vals, 1e-6);

    let cfg = BlockProjectionConfig::default();
    let pre = presolve_mip_with_options(&prob, Some(&dbg), Budget::unbounded(), &bp_toggles(cfg));
    assert!(pre.stats.passes.contains_key("block_projection"));
    assert!(pre.block_proj_cert.is_some());

    if let Some(cert) = pre.block_proj_cert.as_deref() {
        let lp = LpProblem::from_mip(&pre.reduced, None, None);
        let lp_sol = solve_lp(&lp, &LpConfig::default());
        assert_eq!(lp_sol.status, LpStatus::Optimal);
        let mut proposed = Vec::new();
        for (lp_r, &y) in lp_sol.row_duals.iter().enumerate() {
            if let Some(red_r) = lp.orig_row_map[lp_r]
                && let Some(pre_r) = cert.reduced_to_pre_proj_row[red_r]
            {
                proposed.push((pre_r, y));
            }
        }
        let checked = compute_checked_price_bound(
            &cert.pre_proj_problem,
            &cert.complete_blocks,
            &proposed,
            1_000,
        );
        assert!(checked.is_some());
        if let Some(cb) = checked {
            assert_eq!(cb.exact_min_bound, Rat128::from_i64(12));
            assert!((cb.safe_orig_f64 - 12.0).abs() <= 1e-12);
        }
    }

    let (st, dual, primal, sol) = solve_with_bp(&prob, cfg, Some(dbg));
    assert_eq!(st, SolveStatus::Optimal);
    assert!((primal.unwrap_or(0.0) - 12.0).abs() <= 1e-9);
    assert!((dual.unwrap_or(0.0) - 12.0).abs() <= 1e-9);
    assert_eq!(
        verify_original_solution(&prob, &sol.unwrap_or_default()),
        Some(12.0)
    );
}
