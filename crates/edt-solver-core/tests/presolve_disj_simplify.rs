//! Integration and live `--features paranoia` tests for Pass A (`disj_simplify`):
//! dependency-ordered disjunction simplification and exact capacity-cover contradiction checks.

use edt_solver_core::budget::Budget;
use edt_solver_core::index::ColIdx;
use edt_solver_core::paranoia::DebugSolution;
use edt_solver_core::presolve::{PresolveStatus, presolve_mip, presolve_mip_with_options};
use edt_solver_core::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use edt_solver_core::solve::{SolveConfig, solve_mip};
use edt_solver_core::stats::SolveStatus;
use edt_solver_core::toggles::{Component, SolverToggles};

struct Lcg(u64);
impl Lcg {
    fn next_usize(&mut self, bound: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        ((self.0 >> 16) as usize) % bound
    }
}

fn bin_var(name: &str, obj: f64) -> Variable {
    Variable {
        name: name.to_string(),
        var_type: VarType::Binary,
        lb: 0.0,
        ub: 1.0,
        obj,
    }
}

fn row_ge(name: &str, cols: Vec<usize>, vals: Vec<f64>, lhs: f64) -> ConstraintRow {
    ConstraintRow {
        name: name.to_string(),
        sense: RowSense::Ge,
        lhs,
        rhs: f64::INFINITY,
        cols: cols.into_iter().map(|c| ColIdx(c as u32)).collect(),
        vals,
    }
}

fn row_le(name: &str, cols: Vec<usize>, vals: Vec<f64>, rhs: f64) -> ConstraintRow {
    ConstraintRow {
        name: name.to_string(),
        sense: RowSense::Le,
        lhs: f64::NEG_INFINITY,
        rhs,
        cols: cols.into_iter().map(|c| ColIdx(c as u32)).collect(),
        vals,
    }
}

fn row_eq(name: &str, cols: Vec<usize>, vals: Vec<f64>, rhs: f64) -> ConstraintRow {
    ConstraintRow {
        name: name.to_string(),
        sense: RowSense::Eq,
        lhs: rhs,
        rhs,
        cols: cols.into_iter().map(|c| ColIdx(c as u32)).collect(),
        vals,
    }
}

fn permute_problem(
    prob: &MipProblem,
    seed: u64,
    sol: Option<&[f64]>,
) -> (MipProblem, Option<Vec<f64>>) {
    let mut rng = Lcg(seed);
    let n = prob.num_vars();
    let m = prob.num_rows();
    let mut col_perm: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = rng.next_usize(i + 1);
        col_perm.swap(i, j);
    }
    let mut old_to_new = vec![0usize; n];
    for (new_c, &old_c) in col_perm.iter().enumerate() {
        old_to_new[old_c] = new_c;
    }
    let new_vars: Vec<Variable> = col_perm
        .iter()
        .map(|&old_c| prob.vars[old_c].clone())
        .collect();
    let new_sol = sol.map(|s| col_perm.iter().map(|&old_c| s[old_c]).collect());

    let mut row_perm: Vec<usize> = (0..m).collect();
    for i in (1..m).rev() {
        let j = rng.next_usize(i + 1);
        row_perm.swap(i, j);
    }
    let mut new_rows = Vec::with_capacity(m);
    for &old_r in &row_perm {
        let orig = &prob.rows[old_r];
        let mut pairs: Vec<(ColIdx, f64)> = orig
            .cols
            .iter()
            .zip(&orig.vals)
            .map(|(&c, &v)| (ColIdx(old_to_new[c.as_usize()] as u32), v))
            .collect();
        for i in (1..pairs.len()).rev() {
            let j = rng.next_usize(i + 1);
            pairs.swap(i, j);
        }
        let (cols, vals): (Vec<ColIdx>, Vec<f64>) = pairs.into_iter().unzip();
        new_rows.push(ConstraintRow {
            name: orig.name.clone(),
            sense: orig.sense,
            lhs: orig.lhs,
            rhs: orig.rhs,
            cols,
            vals,
        });
    }
    (
        MipProblem::new(
            format!("{}_perm_{seed}", prob.name),
            prob.obj_name.clone(),
            prob.obj_sense,
            prob.obj_offset,
            new_vars,
            new_rows,
        ),
        new_sol,
    )
}

fn build_temuka_like_model(
    num_items: usize,
    num_periods: usize,
    cap_x: usize,
    cap_xy: usize,
) -> (MipProblem, Vec<f64>) {
    let stride = num_periods;
    let x_idx = |i: usize, t: usize| i * stride + t;
    let y_idx = |i: usize, t: usize| num_items * stride + i * stride + t;
    let n = 2 * num_items * stride;

    let mut vars = Vec::with_capacity(n);
    for i in 0..num_items {
        for t in 0..num_periods {
            vars.push(bin_var(&format!("x_{i}_{t}"), 1.0));
        }
    }
    for i in 0..num_items {
        for t in 0..num_periods {
            vars.push(bin_var(&format!("y_{i}_{t}"), 2.0));
        }
    }

    let mut rows = Vec::new();
    for i in 0..num_items {
        let mut dcols = Vec::with_capacity(2 * num_periods);
        for t in 0..num_periods {
            dcols.push(x_idx(i, t));
            dcols.push(y_idx(i, t));
        }
        rows.push(row_ge(
            &format!("cover_{i}"),
            dcols,
            vec![1.0; 2 * num_periods],
            1.0,
        ));
        for t in 0..(num_periods - 1) {
            rows.push(row_ge(
                &format!("rule_{i}_{t}"),
                vec![x_idx(i, t + 1), y_idx(i, t + 1), y_idx(i, t)],
                vec![1.0, 1.0, -1.0],
                0.0,
            ));
        }
        for t in 0..num_periods {
            rows.push(row_le(
                &format!("excl_{i}_{t}"),
                vec![x_idx(i, t), y_idx(i, t)],
                vec![1.0, 1.0],
                1.0,
            ));
        }
    }
    for t in 0..num_periods {
        let xcols: Vec<usize> = (0..num_items).map(|i| x_idx(i, t)).collect();
        rows.push(row_le(
            &format!("cap_x_{t}"),
            xcols,
            vec![1.0; num_items],
            cap_x as f64,
        ));
        let mut xycols = Vec::with_capacity(2 * num_items);
        for i in 0..num_items {
            xycols.push(x_idx(i, t));
            xycols.push(y_idx(i, t));
        }
        rows.push(row_le(
            &format!("cap_xy_{t}"),
            xycols,
            vec![1.0; 2 * num_items],
            cap_xy as f64,
        ));
    }

    let mut sol = vec![0.0; n];
    let mut assigned = 0usize;
    for t in 0..(num_periods - 1) {
        for _ in 0..cap_x {
            if assigned < num_items {
                sol[x_idx(assigned, t)] = 1.0;
                assigned += 1;
            }
        }
    }
    let last_t = num_periods - 1;
    let mut x_last = 0usize;
    while assigned < num_items {
        if x_last < cap_x {
            sol[x_idx(assigned, last_t)] = 1.0;
            x_last += 1;
        } else {
            sol[y_idx(assigned, last_t)] = 1.0;
        }
        assigned += 1;
    }

    (
        MipProblem::new(
            format!("temuka_like_{num_items}_{num_periods}_{cap_x}_{cap_xy}"),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        ),
        sol,
    )
}

#[test]
fn disj_simplify_dag_chain_tightens_and_preserves_paranoia_witness() {
    let vars = vec![
        bin_var("u0", 5.0),
        bin_var("u1", 4.0),
        bin_var("u2", 3.0),
        bin_var("a0", 2.0),
        bin_var("a1", 2.0),
        bin_var("a2", 1.0),
        bin_var("a3", 6.0),
    ];
    let rows = vec![
        row_le("r0", vec![0, 1, 3], vec![1.0, -1.0, -1.0], 0.0),
        row_ge("r1", vec![1, 2, 4], vec![-1.0, 1.0, 1.0], 0.0),
        row_le("r2", vec![2, 5], vec![1.0, -1.0], 0.0),
        row_ge("cov_ge", vec![0, 1, 2, 3, 4, 5], vec![1.0; 6], 1.0),
        row_le("cov_le_neg", vec![0, 1, 2, 3, 4, 5, 6], vec![-1.0; 7], -1.0),
    ];
    let prob = MipProblem::new(
        "dag_chain".into(),
        "obj".into(),
        ObjSense::Minimize,
        0.0,
        vars,
        rows,
    );
    let dbg = DebugSolution::new(vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], 1e-6);

    let mut only_disj = SolverToggles::default();
    for &c in Component::ALL {
        if c != Component::DisjSimplify {
            only_disj.disable(c);
        }
    }
    let pre = presolve_mip_with_options(&prob, Some(&dbg), Budget::unbounded(), &only_disj);
    assert_ne!(pre.status, PresolveStatus::Infeasible);
    let pass_stats = pre.stats.passes.get("disj_simplify");
    assert!(
        pass_stats.is_some_and(|p| p.coeffs_tightened >= 6),
        "expected >=6 tightened coeffs across both covers, got {pass_stats:?}"
    );

    let res = solve_mip(&prob, &SolveConfig::default());
    assert_eq!(res.stats.status, SolveStatus::Optimal);
    assert!((res.stats.primal_bound.unwrap_or(f64::NAN) - 1.0).abs() < 1e-9);
}

#[test]
fn disj_simplify_infeasible_vs_weakened_by_1_control_and_permutations() {
    let (infeas_prob, _) = build_temuka_like_model(10, 4, 2, 3);
    assert_eq!(
        presolve_mip(&infeas_prob, None).status,
        PresolveStatus::Infeasible
    );

    let mut no_disj = SolverToggles::default();
    no_disj.disable(Component::DisjSimplify);
    no_disj.disable(Component::BlockProjection);
    let pre_off = presolve_mip_with_options(&infeas_prob, None, Budget::unbounded(), &no_disj);
    assert_eq!(pre_off.status, PresolveStatus::Reduced);

    let mut only_disj = SolverToggles::default();
    for &c in Component::ALL {
        if c != Component::DisjSimplify {
            only_disj.disable(c);
        }
    }
    assert_eq!(
        presolve_mip_with_options(&infeas_prob, None, Budget::unbounded(), &only_disj).status,
        PresolveStatus::Infeasible
    );

    for seed in [11u64, 29, 73, 191, 997] {
        let (perm, _) = permute_problem(&infeas_prob, seed, None);
        assert_eq!(
            presolve_mip(&perm, None).status,
            PresolveStatus::Infeasible,
            "permutation seed {seed} failed to certify infeasibility"
        );
    }

    let (feas_prob, feas_sol) = build_temuka_like_model(10, 4, 2, 4);
    let dbg = DebugSolution::new(feas_sol.clone(), 1e-6);
    let pre_feas = presolve_mip(&feas_prob, Some(&dbg));
    assert_ne!(pre_feas.status, PresolveStatus::Infeasible);
    let base_coeffs = pre_feas
        .stats
        .passes
        .get("disj_simplify")
        .map_or(0, |p| p.coeffs_tightened);
    assert!(base_coeffs >= 30);

    let solve_feas = solve_mip(&feas_prob, &SolveConfig::default());
    assert_eq!(solve_feas.stats.status, SolveStatus::Optimal);
    let ref_obj = solve_feas.stats.primal_bound.unwrap_or(f64::NAN);

    for seed in [17u64, 43, 101, 257, 613] {
        let (perm, perm_sol) = permute_problem(&feas_prob, seed, Some(&feas_sol));
        let p_dbg = DebugSolution::new(perm_sol.unwrap_or_default(), 1e-6);
        let p_pre = presolve_mip(&perm, Some(&p_dbg));
        assert_ne!(p_pre.status, PresolveStatus::Infeasible);
        let p_coeffs = p_pre
            .stats
            .passes
            .get("disj_simplify")
            .map_or(0, |p| p.coeffs_tightened);
        assert_eq!(p_coeffs, base_coeffs);
        let p_solve = solve_mip(&perm, &SolveConfig::default());
        assert_eq!(p_solve.stats.status, SolveStatus::Optimal);
        assert!((p_solve.stats.primal_bound.unwrap_or(f64::NAN) - ref_obj).abs() < 1e-6);
    }
}

#[test]
fn disj_simplify_guards_non_binary_eq_rows_rhs_gt_1_and_fractional_caps() {
    let p_rhs2 = MipProblem::new(
        "rhs2_guard".into(),
        "obj".into(),
        ObjSense::Minimize,
        0.0,
        vec![bin_var("x0", 0.0), bin_var("x1", 0.0), bin_var("x2", 10.0)],
        vec![
            row_le("imp", vec![0, 1], vec![1.0, -1.0], 0.0),
            row_ge("cov2", vec![0, 1, 2], vec![1.0, 1.0, 1.0], 2.0),
        ],
    );
    let dbg2 = DebugSolution::new(vec![1.0, 1.0, 0.0], 1e-6);
    let res2 = solve_mip(
        &p_rhs2,
        &SolveConfig {
            debug_solution: Some(dbg2),
            ..SolveConfig::default()
        },
    );
    assert_eq!(res2.stats.status, SolveStatus::Optimal);
    assert!(res2.stats.primal_bound.unwrap_or(f64::NAN).abs() < 1e-9);

    let p_eq = MipProblem::new(
        "eq_guard".into(),
        "obj".into(),
        ObjSense::Minimize,
        0.0,
        vec![bin_var("x0", -10.0), bin_var("x1", 1.0), bin_var("x2", 2.0)],
        vec![
            row_le("imp", vec![0, 1], vec![1.0, -1.0], 0.0),
            row_eq("eq1", vec![0, 1, 2], vec![1.0, 1.0, 1.0], 1.0),
        ],
    );
    let dbg_eq = DebugSolution::new(vec![0.0, 1.0, 0.0], 1e-6);
    let res_eq = solve_mip(
        &p_eq,
        &SolveConfig {
            debug_solution: Some(dbg_eq),
            ..SolveConfig::default()
        },
    );
    assert_eq!(res_eq.stats.status, SolveStatus::Optimal);
    assert!((res_eq.stats.primal_bound.unwrap_or(f64::NAN) - 1.0).abs() < 1e-9);

    let p_cont = MipProblem::new(
        "cont_guard".into(),
        "obj".into(),
        ObjSense::Minimize,
        0.0,
        (0..4)
            .map(|i| Variable {
                name: format!("z{i}"),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 1.0,
                obj: 1.0,
            })
            .collect(),
        vec![
            row_ge("c0", vec![0, 1], vec![1.0, 1.0], 1.0),
            row_ge("c1", vec![2, 3], vec![1.0, 1.0], 1.0),
            row_le("cap", vec![0, 1, 2, 3], vec![1.0; 4], 2.5),
        ],
    );
    let dbg_cont = DebugSolution::new(vec![1.0, 0.0, 1.0, 0.0], 1e-6);
    assert_ne!(
        presolve_mip(&p_cont, Some(&dbg_cont)).status,
        PresolveStatus::Infeasible
    );
}

#[test]
fn disj_simplify_subset_signature_heterogeneous_covers() {
    let make = |cap0: f64| {
        MipProblem::new(
            format!("subset_sig_{cap0}"),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            (0..6).map(|i| bin_var(&format!("x{i}"), 1.0)).collect(),
            vec![
                row_ge("d0", vec![0, 1], vec![1.0, 1.0], 1.0),
                row_ge("d1", vec![2, 3], vec![1.0, 1.0], 1.0),
                row_ge("d2", vec![4, 5], vec![1.0, 1.0], 1.0),
                row_le("c0", vec![0, 1, 2], vec![1.0, 1.0, 1.0], cap0),
                row_le("c1", vec![3, 4, 5], vec![1.0, 1.0, 1.0], 1.0),
            ],
        )
    };
    let mut only_disj = SolverToggles::default();
    for &c in Component::ALL {
        if c != Component::DisjSimplify {
            only_disj.disable(c);
        }
    }
    assert_eq!(
        presolve_mip_with_options(&make(1.0), None, Budget::unbounded(), &only_disj).status,
        PresolveStatus::Infeasible
    );
    let dbg = DebugSolution::new(vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0], 1e-6);
    assert_ne!(
        presolve_mip_with_options(&make(2.0), Some(&dbg), Budget::unbounded(), &only_disj).status,
        PresolveStatus::Infeasible
    );
}
