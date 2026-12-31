//! Integration and live `--features paranoia` tests for Pass B (`paired_probe`):
//! capacity-deficit ordered paired binary probing, conflict export, and exact sum certification.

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

fn permute_problem(prob: &MipProblem, seed: u64) -> MipProblem {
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
    MipProblem::new(
        format!("{}_perm_{seed}", prob.name),
        prob.obj_name.clone(),
        prob.obj_sense,
        prob.obj_offset,
        new_vars,
        new_rows,
    )
}

fn build_wolgan_like_model(
    n_part: usize,
    n_full: usize,
    periods: usize,
    d0: usize,
    d_mid: usize,
    d_last: usize,
) -> MipProblem {
    let n_workers = n_part + n_full;
    let x_idx = |w: usize, t: usize| w * periods + t;
    let s_idx = |w: usize, t: usize| n_workers * periods + w * periods + t;
    let y_idx = |w: usize, t: usize| 2 * n_workers * periods + w * periods + t;
    let u_idx = |w: usize| 3 * n_workers * periods + w;
    let total_vars = 3 * n_workers * periods + n_workers;

    let mut vars = Vec::with_capacity(total_vars);
    for w in 0..n_workers {
        for t in 0..periods {
            vars.push(bin_var(&format!("x_{w}_{t}"), 1.0));
        }
    }
    for w in 0..n_workers {
        for t in 0..periods {
            vars.push(bin_var(&format!("s_{w}_{t}"), 0.0));
        }
    }
    for w in 0..n_workers {
        for t in 0..periods {
            vars.push(bin_var(&format!("y_{w}_{t}"), 0.0));
        }
    }
    for w in 0..n_workers {
        vars.push(bin_var(&format!("u_{w}"), 0.0));
    }

    let mut rows = Vec::new();
    for w in 0..n_workers {
        let max_len = if w < n_part { periods - 1 } else { periods };
        rows.push(row_le(
            &format!("start0_{w}"),
            vec![x_idx(w, 0), s_idx(w, 0)],
            vec![1.0, -(max_len as f64)],
            0.0,
        ));
        let mut scols: Vec<usize> = (0..periods).map(|t| s_idx(w, t)).collect();
        let mut svals = vec![1.0; periods];
        scols.push(u_idx(w));
        svals.push(-1.0);
        rows.push(row_le(&format!("one_shift_{w}"), scols, svals, 0.0));

        for t in 1..periods {
            rows.push(row_ge(
                &format!("contig_{w}_{t}"),
                vec![x_idx(w, t - 1), x_idx(w, t), s_idx(w, t)],
                vec![1.0, -1.0, 1.0],
                0.0,
            ));
        }
        let mut lcols: Vec<usize> = (0..periods).map(|t| x_idx(w, t)).collect();
        let mut lvals = vec![1.0; periods];
        for t in 0..periods {
            lcols.push(s_idx(w, t));
            lvals.push(-(max_len as f64));
        }
        rows.push(row_le(&format!("maxlen_{w}"), lcols, lvals, 0.0));
        for t in 0..periods {
            rows.push(row_ge(
                &format!("surp_{w}_{t}"),
                vec![x_idx(w, t), y_idx(w, t)],
                vec![1.0, -1.0],
                0.0,
            ));
        }
    }

    let add_demand = |rows: &mut Vec<ConstraintRow>, t: usize, d: usize| {
        let mut cols: Vec<usize> = (0..n_workers).map(|w| x_idx(w, t)).collect();
        let mut vals = vec![1.0; n_workers];
        for w in 0..n_workers {
            cols.push(y_idx(w, t));
            vals.push(-1.0);
        }
        rows.push(row_eq(&format!("dem_{t}"), cols, vals, d as f64));
    };
    add_demand(&mut rows, 0, d0);
    add_demand(&mut rows, 1, d_mid);
    add_demand(&mut rows, 2, d_mid);
    add_demand(&mut rows, periods - 1, d_last);

    MipProblem::new(
        format!("wolgan_like_{n_part}_{n_full}_{d0}_{d_last}"),
        "obj".into(),
        ObjSense::Minimize,
        0.0,
        vars,
        rows,
    )
}

#[test]
fn paired_probe_infeasible_vs_weakened_by_1_and_permutations() {
    let infeas = build_wolgan_like_model(6, 0, 4, 4, 5, 3);
    assert_eq!(
        presolve_mip(&infeas, None).status,
        PresolveStatus::Infeasible
    );

    let mut no_pp = SolverToggles::default();
    no_pp.disable(Component::PairedProbe);
    let out_off = presolve_mip_with_options(&infeas, None, Budget::unbounded(), &no_pp);
    assert_eq!(out_off.status, PresolveStatus::Reduced);

    for seed in [7u64, 31, 89, 211, 509] {
        let perm = permute_problem(&infeas, seed);
        assert_eq!(
            presolve_mip(&perm, None).status,
            PresolveStatus::Infeasible,
            "paired_probe permutation seed {seed} failed to certify infeasibility"
        );
    }

    let feas = build_wolgan_like_model(6, 0, 4, 4, 5, 2);
    let periods = 4usize;
    let nw = 6usize;
    let mut sol = vec![0.0; feas.num_vars()];
    for w in 0..4 {
        sol[w * periods] = 1.0;
        sol[w * periods + 1] = 1.0;
        sol[w * periods + 2] = 1.0;
        sol[nw * periods + w * periods] = 1.0;
        sol[3 * nw * periods + w] = 1.0;
    }
    for w in 4..6 {
        sol[w * periods + 1] = 1.0;
        sol[w * periods + 2] = 1.0;
        sol[w * periods + 3] = 1.0;
        sol[nw * periods + w * periods + 1] = 1.0;
        sol[3 * nw * periods + w] = 1.0;
    }
    sol[2 * nw * periods + 1] = 1.0;
    sol[2 * nw * periods + 2] = 1.0;

    let dbg = DebugSolution::new(sol, 1e-6);
    assert_ne!(
        presolve_mip(&feas, Some(&dbg)).status,
        PresolveStatus::Infeasible
    );
    let solved = solve_mip(
        &feas,
        &SolveConfig {
            debug_solution: Some(dbg),
            ..SolveConfig::default()
        },
    );
    assert_eq!(solved.stats.status, SolveStatus::Optimal);
}

#[test]
fn paired_probe_exports_verified_conflicts_on_feasible_mixed_model() {
    let feas = build_wolgan_like_model(3, 3, 4, 5, 5, 4);
    let periods = 4usize;
    let nw = 6usize;
    let mut sol = vec![0.0; feas.num_vars()];
    for w in 0..2 {
        for t in 0..3 {
            sol[w * periods + t] = 1.0;
        }
        sol[nw * periods + w * periods] = 1.0;
        sol[3 * nw * periods + w] = 1.0;
    }
    for t in 1..4 {
        sol[2 * periods + t] = 1.0;
    }
    sol[nw * periods + 2 * periods + 1] = 1.0;
    sol[3 * nw * periods + 2] = 1.0;
    for w in 3..6 {
        for t in 0..4 {
            sol[w * periods + t] = 1.0;
        }
        sol[nw * periods + w * periods] = 1.0;
        sol[3 * nw * periods + w] = 1.0;
    }
    sol[2 * nw * periods + 1] = 1.0;
    sol[2 * nw * periods + 2] = 1.0;

    let dbg = DebugSolution::new(sol, 1e-6);
    let mut only_pp = SolverToggles::default();
    for &c in Component::ALL {
        if c != Component::PairedProbe {
            only_pp.disable(c);
        }
    }
    let pre = presolve_mip_with_options(&feas, Some(&dbg), Budget::unbounded(), &only_pp);
    assert_eq!(pre.status, PresolveStatus::Reduced);
    assert!(
        pre.binary_conflicts.len() >= 3,
        "expected >=3 exported pairwise conflicts on feasible mixed model, got {}",
        pre.binary_conflicts.len()
    );
}

#[test]
fn paired_probe_does_not_overestimate_slack_or_continuous_demand_rhs() {
    let mut prob_eps = build_wolgan_like_model(6, 0, 4, 4, 5, 2);
    if let Some(last_row) = prob_eps.rows.last_mut() {
        last_row.sense = RowSense::Ge;
        last_row.lhs = 2.0 + 1e-8;
        last_row.rhs = f64::INFINITY;
    }
    assert_ne!(
        presolve_mip(&prob_eps, None).status,
        PresolveStatus::Infeasible
    );

    let mut prob_cont = build_wolgan_like_model(6, 0, 4, 4, 5, 3);
    let z_idx = prob_cont.num_vars();
    prob_cont.vars.push(Variable {
        name: "z_cont".into(),
        var_type: VarType::Continuous,
        lb: 0.0,
        ub: 1.0,
        obj: 0.0,
    });
    if let Some(last_row) = prob_cont.rows.last_mut() {
        last_row.cols.push(ColIdx(z_idx as u32));
        last_row.vals.push(1.0);
    }
    assert_ne!(
        presolve_mip(&prob_cont, None).status,
        PresolveStatus::Infeasible
    );
}
