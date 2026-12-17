//! Exhaustive-enumeration and metamorphic invariance tests for `edt-solver-core`.
//!
//! Verifies end-to-end MIP solver soundness against:
//! 1. Exact `2^n` brute-force enumeration on deterministic random binary MIPs.
//! 2. Unbounded-LP relaxation paired with both infeasible and feasible integer domains.
//! 3. Metamorphic transformations (variable/row permutations, positive row scaling,
//!    redundant valid constraints, binary complementation, objective translation,
//!    minimization<->maximization flip, and multi-thread vs single-thread agreement),
//!    all checked live with `DebugSolution` under `--features paranoia`.

use edt_solver_core::index::ColIdx;
use edt_solver_core::paranoia::DebugSolution;
use edt_solver_core::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use edt_solver_core::solve::{SolveConfig, solve_mip};
use edt_solver_core::stats::SolveStatus;

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_i32_range(&mut self, lo: i32, hi: i32) -> i32 {
        let span = u64::from((hi - lo + 1).unsigned_abs());
        lo + (self.next_u64() % span) as i32
    }
}

fn check_solution_feasible(prob: &MipProblem, vals: &[f64]) -> f64 {
    assert_eq!(vals.len(), prob.num_vars());
    for (j, (v, &x)) in prob.vars.iter().zip(vals.iter()).enumerate() {
        assert!(x.is_finite(), "var {j} not finite");
        assert!(x >= v.lb - 1e-6, "var {j} below lb: {x} < {}", v.lb);
        assert!(x <= v.ub + 1e-6, "var {j} above ub: {x} > {}", v.ub);
        if matches!(v.var_type, VarType::Binary | VarType::Integer) {
            assert!(
                (x - x.round()).abs() <= 1e-6,
                "int var {j} not integral: {x}"
            );
        }
    }
    for row in &prob.rows {
        let act: f64 = row
            .cols
            .iter()
            .zip(row.vals.iter())
            .map(|(&c, &a)| a * vals[c.as_usize()])
            .sum();
        if row.lhs.is_finite() {
            assert!(
                act >= row.lhs - 1e-5 * (1.0 + row.lhs.abs()),
                "row {} violated lhs: {act} < {}",
                row.name,
                row.lhs
            );
        }
        if row.rhs.is_finite() {
            assert!(
                act <= row.rhs + 1e-5 * (1.0 + row.rhs.abs()),
                "row {} violated rhs: {act} > {}",
                row.name,
                row.rhs
            );
        }
    }
    prob.obj_offset
        + prob
            .vars
            .iter()
            .zip(vals.iter())
            .map(|(v, &x)| v.obj * x)
            .sum::<f64>()
}

/// Exact `2^n` brute-force oracle for pure binary MIPs.
fn brute_force_binary_mip(prob: &MipProblem) -> Option<(f64, Vec<f64>)> {
    let n = prob.num_vars();
    assert!(n <= 14);
    let mut best: Option<(f64, Vec<f64>)> = None;
    let mut vals = vec![0.0_f64; n];

    for mask in 0u32..(1u32 << n) {
        for (j, slot) in vals.iter_mut().enumerate() {
            *slot = f64::from((mask >> j) & 1);
        }
        let mut ok = true;
        for row in &prob.rows {
            let act: f64 = row
                .cols
                .iter()
                .zip(row.vals.iter())
                .map(|(&c, &a)| a * vals[c.as_usize()])
                .sum();
            if (row.lhs.is_finite() && act < row.lhs - 1e-9)
                || (row.rhs.is_finite() && act > row.rhs + 1e-9)
            {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let obj = prob.obj_offset
            + prob
                .vars
                .iter()
                .zip(vals.iter())
                .map(|(v, &x)| v.obj * x)
                .sum::<f64>();
        let better = match best {
            None => true,
            Some((bo, _)) => match prob.obj_sense {
                ObjSense::Minimize => obj < bo - 1e-9,
                ObjSense::Maximize => obj > bo + 1e-9,
            },
        };
        if better {
            best = Some((obj, vals.clone()));
        }
    }
    best
}

#[test]
#[allow(clippy::too_many_lines)]
fn exhaustive_enumeration_matches_solver_on_random_binary_mips() {
    let mut rng = XorShift64(0xCAFE_BABE_1234_5678);

    for case in 0..24usize {
        let n = 7 + (case % 3); // 7..=9 binaries -> 128..=512 states
        let m = 5 + (case % 5);
        let sense = if case % 4 == 0 {
            ObjSense::Maximize
        } else {
            ObjSense::Minimize
        };
        let vars: Vec<Variable> = (0..n)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: f64::from(rng.next_i32_range(-12, 12)),
            })
            .collect();

        let mut rows = Vec::with_capacity(m);
        for i in 0..m {
            let mut cols = Vec::new();
            let mut vals = Vec::new();
            let mut row_sum_pos = 0.0_f64;
            let mut row_sum_neg = 0.0_f64;
            for j in 0..n {
                let coeff = rng.next_i32_range(-5, 6);
                if coeff != 0 {
                    cols.push(ColIdx(j as u32));
                    let a = f64::from(coeff);
                    vals.push(a);
                    if a > 0.0 {
                        row_sum_pos += a;
                    } else {
                        row_sum_neg += a;
                    }
                }
            }
            if cols.is_empty() {
                cols.push(ColIdx(0));
                vals.push(1.0);
                row_sum_pos = 1.0;
            }
            let mid = f64::midpoint(row_sum_neg, row_sum_pos);
            let jitter = f64::from(rng.next_i32_range(-2, 3));
            let rhs_val = (mid + jitter).round();
            let (row_sense, lhs, rhs) = match i % 4 {
                0 => (RowSense::Le, f64::NEG_INFINITY, rhs_val),
                1 => (RowSense::Ge, rhs_val, f64::INFINITY),
                2 => (RowSense::Le, rhs_val - 2.0, rhs_val + 2.0),
                _ => (RowSense::Eq, rhs_val, rhs_val),
            };
            rows.push(ConstraintRow {
                name: format!("r{i}"),
                sense: row_sense,
                lhs,
                rhs,
                cols,
                vals,
            });
        }

        let prob = MipProblem::new(
            format!("rand_enum_{case}"),
            "obj".to_string(),
            sense,
            f64::from(rng.next_i32_range(-5, 5)),
            vars,
            rows,
        );

        let oracle = brute_force_binary_mip(&prob);
        let debug_sol = oracle
            .as_ref()
            .map(|(_, sol)| DebugSolution::new(sol.clone(), 1e-6));
        let out = solve_mip(
            &prob,
            &SolveConfig {
                time_limit_s: 5.0,
                threads: 1,
                seed: 42 + case as u64,
                debug_solution: debug_sol,
                verbose: false,
                ..SolveConfig::default()
            },
        );

        match oracle {
            None => {
                assert_eq!(
                    out.stats.status,
                    SolveStatus::Infeasible,
                    "case {case}: brute force proved INFEASIBLE, solver returned {:?}",
                    out.stats.status
                );
            }
            Some((opt_obj, _)) => {
                assert_eq!(
                    out.stats.status,
                    SolveStatus::Optimal,
                    "case {case}: expected Optimal({opt_obj}), got {:?}",
                    out.stats.status
                );
                let sol = out.solution.as_ref();
                assert!(sol.is_some(), "case {case}: Optimal missing solution");
                if let Some(s) = sol {
                    let verified_obj = check_solution_feasible(&prob, &s.values);
                    assert!(
                        (verified_obj - opt_obj).abs() <= 1e-5,
                        "case {case}: obj {verified_obj} != brute force {opt_obj}"
                    );
                }
                if let Some(db) = out.stats.dual_bound {
                    assert!(
                        (db - opt_obj).abs() <= 1e-5,
                        "case {case}: dual {db} != brute force {opt_obj}"
                    );
                }
            }
        }
    }
}

#[test]
fn unbounded_relaxation_distinguishes_infeasible_from_unbounded() {
    let build_triangle_mip = |demand_rhs: f64| {
        let mut vars: Vec<Variable> = (0..6)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 0.0,
            })
            .collect();
        vars.push(Variable {
            name: "z".to_string(),
            var_type: VarType::Continuous,
            lb: 0.0,
            ub: f64::INFINITY,
            obj: -1.0,
        });

        let pairs = [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)];
        let mut rows = vec![ConstraintRow {
            name: "demand".to_string(),
            sense: RowSense::Ge,
            lhs: demand_rhs,
            rhs: f64::INFINITY,
            cols: (0..6).map(|j| ColIdx(j as u32)).collect(),
            vals: vec![1.0; 6],
        }];
        for (idx, (a, b)) in pairs.iter().enumerate() {
            rows.push(ConstraintRow {
                name: format!("p{idx}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.0,
                cols: vec![ColIdx(*a), ColIdx(*b)],
                vals: vec![1.0, 1.0],
            });
        }
        MipProblem::new(
            format!("tri_demand_{demand_rhs}"),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    };

    // Demand >= 3: LP admits x_i = 0.5 (sum=3) with z -> +inf, but integer max is 2 => INFEASIBLE!
    let inf_prob = build_triangle_mip(3.0);
    let inf_out = solve_mip(
        &inf_prob,
        &SolveConfig {
            time_limit_s: 5.0,
            ..SolveConfig::default()
        },
    );
    assert_eq!(inf_out.stats.status, SolveStatus::Infeasible);

    // Demand >= 2: integer feasible (e.g., x0=1, x3=1) and z -> +inf => genuinely UNBOUNDED!
    let unbd_prob = build_triangle_mip(2.0);
    let unbd_out = solve_mip(
        &unbd_prob,
        &SolveConfig {
            time_limit_s: 5.0,
            ..SolveConfig::default()
        },
    );
    assert_eq!(unbd_out.stats.status, SolveStatus::Unbounded);
}

/// Builds a compact multi-node mixed-integer knapsack problem that requires real branching.
fn build_multi_node_base_mip() -> MipProblem {
    // 14 binary variables + 2 continuous slack/tradeoff variables, 4 knapsack/packing rows.
    let weights_a = [
        11.0, 13.0, 17.0, 19.0, 23.0, 29.0, 31.0, 37.0, 12.0, 14.0, 18.0, 22.0, 26.0, 30.0,
    ];
    let weights_b = [
        21.0, 19.0, 16.0, 15.0, 13.0, 11.0, 9.0, 7.0, 24.0, 20.0, 17.0, 14.0, 12.0, 10.0,
    ];
    let profits = [
        12.0, 14.0, 18.5, 20.5, 24.5, 31.0, 33.0, 39.5, 13.5, 15.5, 19.5, 23.5, 28.0, 32.5,
    ];

    let mut vars: Vec<Variable> = (0..14)
        .map(|j| Variable {
            name: format!("b{j}"),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj: -profits[j],
        })
        .collect();
    vars.push(Variable {
        name: "y0".to_string(),
        var_type: VarType::Continuous,
        lb: 0.0,
        ub: 4.0,
        obj: 2.25,
    });
    vars.push(Variable {
        name: "y1".to_string(),
        var_type: VarType::Continuous,
        lb: 0.0,
        ub: 4.0,
        obj: 1.75,
    });

    let all_bin: Vec<ColIdx> = (0..14).map(|j| ColIdx(j as u32)).collect();
    let mut r0_cols = all_bin.clone();
    r0_cols.push(ColIdx(14));
    let mut r0_vals = weights_a.to_vec();
    r0_vals.push(-2.0);

    let mut r1_cols = all_bin.clone();
    r1_cols.push(ColIdx(15));
    let mut r1_vals = weights_b.to_vec();
    r1_vals.push(-3.0);

    let rows = vec![
        ConstraintRow {
            name: "cap_a".to_string(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 105.0,
            cols: r0_cols,
            vals: r0_vals,
        },
        ConstraintRow {
            name: "cap_b".to_string(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 98.0,
            cols: r1_cols,
            vals: r1_vals,
        },
        ConstraintRow {
            name: "card_lo".to_string(),
            sense: RowSense::Ge,
            lhs: 4.0,
            rhs: f64::INFINITY,
            cols: all_bin.clone(),
            vals: vec![1.0; 14],
        },
        ConstraintRow {
            name: "conflict_grp".to_string(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 2.0,
            cols: vec![ColIdx(0), ColIdx(3), ColIdx(6), ColIdx(9), ColIdx(12)],
            vals: vec![1.0; 5],
        },
    ];

    MipProblem::new(
        "multi_node_base".to_string(),
        "obj".to_string(),
        ObjSense::Minimize,
        0.0,
        vars,
        rows,
    )
}

#[test]
#[allow(clippy::too_many_lines)]
fn metamorphic_invariance_on_multi_node_bnb_mip() {
    let base = build_multi_node_base_mip();
    let base_out = solve_mip(
        &base,
        &SolveConfig {
            time_limit_s: 10.0,
            threads: 1,
            seed: 42,
            debug_solution: None,
            verbose: false,
            ..SolveConfig::default()
        },
    );
    assert_eq!(base_out.stats.status, SolveStatus::Optimal);
    let base_sol = base_out.solution.as_ref();
    assert!(base_sol.is_some());
    let Some(base_sol) = base_sol else {
        return;
    };
    let base_obj = check_solution_feasible(&base, &base_sol.values);
    let base_vals = base_sol.values.clone();

    // 1. Variable permutation (reverse order of all variables).
    let n = base.num_vars();
    let perm: Vec<usize> = (0..n).rev().collect();
    let mut inv_perm = vec![0usize; n];
    for (new_j, &old_j) in perm.iter().enumerate() {
        inv_perm[old_j] = new_j;
    }
    let perm_vars: Vec<Variable> = perm.iter().map(|&old_j| base.vars[old_j].clone()).collect();
    let perm_rows: Vec<ConstraintRow> = base
        .rows
        .iter()
        .map(|r| ConstraintRow {
            name: r.name.clone(),
            sense: r.sense,
            lhs: r.lhs,
            rhs: r.rhs,
            cols: r
                .cols
                .iter()
                .map(|c| ColIdx(inv_perm[c.as_usize()] as u32))
                .collect(),
            vals: r.vals.clone(),
        })
        .collect();
    let perm_prob = MipProblem::new(
        "meta_var_perm".to_string(),
        "obj".to_string(),
        base.obj_sense,
        base.obj_offset,
        perm_vars,
        perm_rows,
    );
    let perm_dbg: Vec<f64> = perm.iter().map(|&old_j| base_vals[old_j]).collect();
    let perm_out = solve_mip(
        &perm_prob,
        &SolveConfig {
            time_limit_s: 10.0,
            debug_solution: Some(DebugSolution::new(perm_dbg, 1e-5)),
            ..SolveConfig::default()
        },
    );
    assert_eq!(perm_out.stats.status, SolveStatus::Optimal);
    if let Some(s) = perm_out.solution {
        let obj = check_solution_feasible(&perm_prob, &s.values);
        assert!(
            (obj - base_obj).abs() <= 1e-4,
            "var_perm: {obj} vs {base_obj}"
        );
    }

    // 2. Constraint permutation + positive row scaling + redundant valid row.
    let scales = [3.5_f64, 0.25, 7.0, 2.0];
    let mut scaled_rows: Vec<ConstraintRow> = base
        .rows
        .iter()
        .enumerate()
        .rev()
        .map(|(idx, r)| {
            let s = scales[idx % scales.len()];
            ConstraintRow {
                name: format!("s_{}", r.name),
                sense: r.sense,
                lhs: if r.lhs.is_finite() { r.lhs * s } else { r.lhs },
                rhs: if r.rhs.is_finite() { r.rhs * s } else { r.rhs },
                cols: r.cols.clone(),
                vals: r.vals.iter().map(|&v| v * s).collect(),
            }
        })
        .collect();
    // Add redundant valid constraint: cap_a + 0.5 * conflict_grp <= 106.0 (since cap_a <= 105, conflict <= 2).
    let mut red_coeffs = vec![0.0_f64; n];
    for (&c, &a) in base.rows[0].cols.iter().zip(base.rows[0].vals.iter()) {
        red_coeffs[c.as_usize()] += a;
    }
    for (&c, &a) in base.rows[3].cols.iter().zip(base.rows[3].vals.iter()) {
        red_coeffs[c.as_usize()] += 0.5 * a;
    }
    let (red_cols, red_vals): (Vec<ColIdx>, Vec<f64>) = red_coeffs
        .iter()
        .enumerate()
        .filter(|(_, a)| a.abs() > 1e-12)
        .map(|(j, &a)| (ColIdx(j as u32), a))
        .unzip();
    scaled_rows.push(ConstraintRow {
        name: "redundant_comb".to_string(),
        sense: RowSense::Le,
        lhs: f64::NEG_INFINITY,
        rhs: 106.0,
        cols: red_cols,
        vals: red_vals,
    });
    let scaled_prob = MipProblem::new(
        "meta_scaled_redundant".to_string(),
        "obj".to_string(),
        base.obj_sense,
        base.obj_offset,
        base.vars.clone(),
        scaled_rows,
    );
    let scaled_out = solve_mip(
        &scaled_prob,
        &SolveConfig {
            time_limit_s: 10.0,
            debug_solution: Some(DebugSolution::new(base_vals.clone(), 1e-5)),
            ..SolveConfig::default()
        },
    );
    assert_eq!(scaled_out.stats.status, SolveStatus::Optimal);
    if let Some(s) = scaled_out.solution {
        let obj = check_solution_feasible(&scaled_prob, &s.values);
        assert!(
            (obj - base_obj).abs() <= 1e-4,
            "scaled_redundant: {obj} vs {base_obj}"
        );
    }

    // 3. Binary variable complementation on even-indexed binaries (`x_j = 1 - y_j`).
    let mut comp_vars = base.vars.clone();
    let mut comp_offset = base.obj_offset;
    let mut comp_dbg = base_vals.clone();
    for j in (0..14).step_by(2) {
        comp_offset += comp_vars[j].obj;
        comp_vars[j].obj = -comp_vars[j].obj;
        comp_dbg[j] = 1.0 - comp_dbg[j];
    }
    let comp_rows: Vec<ConstraintRow> = base
        .rows
        .iter()
        .map(|r| {
            let mut shift = 0.0_f64;
            let mut new_vals = Vec::with_capacity(r.vals.len());
            for (&c, &a) in r.cols.iter().zip(r.vals.iter()) {
                let j = c.as_usize();
                if j < 14 && j % 2 == 0 {
                    shift += a;
                    new_vals.push(-a);
                } else {
                    new_vals.push(a);
                }
            }
            ConstraintRow {
                name: r.name.clone(),
                sense: r.sense,
                lhs: if r.lhs.is_finite() {
                    r.lhs - shift
                } else {
                    r.lhs
                },
                rhs: if r.rhs.is_finite() {
                    r.rhs - shift
                } else {
                    r.rhs
                },
                cols: r.cols.clone(),
                vals: new_vals,
            }
        })
        .collect();
    let comp_prob = MipProblem::new(
        "meta_complement".to_string(),
        "obj".to_string(),
        base.obj_sense,
        comp_offset,
        comp_vars,
        comp_rows,
    );
    let comp_out = solve_mip(
        &comp_prob,
        &SolveConfig {
            time_limit_s: 10.0,
            debug_solution: Some(DebugSolution::new(comp_dbg, 1e-5)),
            ..SolveConfig::default()
        },
    );
    assert_eq!(comp_out.stats.status, SolveStatus::Optimal);
    if let Some(s) = comp_out.solution {
        let obj = check_solution_feasible(&comp_prob, &s.values);
        assert!(
            (obj - base_obj).abs() <= 1e-4,
            "complement: {obj} vs {base_obj}"
        );
    }

    // 4. Objective translation (+42.5) + Minimization -> Maximization flip (`max -c^T x - 42.5`).
    let shift = 42.5_f64;
    let max_vars: Vec<Variable> = base
        .vars
        .iter()
        .map(|v| {
            let mut nv = v.clone();
            nv.obj = -nv.obj;
            nv
        })
        .collect();
    let max_prob = MipProblem::new(
        "meta_max_shift".to_string(),
        "obj".to_string(),
        ObjSense::Maximize,
        -(base.obj_offset + shift),
        max_vars,
        base.rows.clone(),
    );
    let max_out = solve_mip(
        &max_prob,
        &SolveConfig {
            time_limit_s: 10.0,
            debug_solution: Some(DebugSolution::new(base_vals.clone(), 1e-5)),
            ..SolveConfig::default()
        },
    );
    assert_eq!(max_out.stats.status, SolveStatus::Optimal);
    let expected_max = -(base_obj + shift);
    if let Some(s) = max_out.solution {
        let obj = check_solution_feasible(&max_prob, &s.values);
        assert!(
            (obj - expected_max).abs() <= 1e-4,
            "max_shift: {obj} vs {expected_max}"
        );
    }

    // 5. Parallel multi-thread (`threads = 2`) matches single-thread exact optimum.
    let par_out = solve_mip(
        &base,
        &SolveConfig {
            time_limit_s: 10.0,
            threads: 2,
            seed: 42,
            debug_solution: Some(DebugSolution::new(base_vals, 1e-5)),
            verbose: false,
            ..SolveConfig::default()
        },
    );
    assert_eq!(par_out.stats.status, SolveStatus::Optimal);
    if let Some(s) = par_out.solution {
        let obj = check_solution_feasible(&base, &s.values);
        assert!(
            (obj - base_obj).abs() <= 1e-4,
            "parallel_2t: {obj} vs {base_obj}"
        );
    }
}

#[test]
fn deterministic_work_budget_ignores_wall_clock_time_limit() {
    let prob = build_multi_node_base_mip();

    // Even with `time_limit_s = 0.0`, deterministic mode ignores wall-clock time and
    // stops cleanly at the exact same deterministic node/iteration trace as `time_limit_s = 60.0`.
    let run = |time_limit_s: f64, node_limit: Option<u64>, lp_iter_limit: Option<u64>| {
        solve_mip(
            &prob,
            &SolveConfig {
                time_limit_s,
                threads: 1,
                seed: 42,
                deterministic: true,
                node_limit,
                lp_iter_limit,
                debug_solution: None,
                verbose: false,
                ..SolveConfig::default()
            },
        )
    };

    let a = run(0.0, Some(3), None);
    let b = run(60.0, Some(3), None);
    assert_eq!(a.stats.status, b.stats.status);
    assert_eq!(a.stats.nodes, b.stats.nodes);
    assert_eq!(a.stats.lp_iters, b.stats.lp_iters);
    assert_eq!(a.stats.cuts_applied, b.stats.cuts_applied);
    assert_eq!(
        a.stats.dual_bound.map(f64::to_bits),
        b.stats.dual_bound.map(f64::to_bits)
    );
    assert_eq!(
        a.stats.primal_bound.map(f64::to_bits),
        b.stats.primal_bound.map(f64::to_bits)
    );

    let it_a = run(0.0, None, Some(25));
    let it_b = run(60.0, None, Some(25));
    assert_eq!(it_a.stats.status, it_b.stats.status);
    assert_eq!(it_a.stats.nodes, it_b.stats.nodes);
    assert_eq!(it_a.stats.lp_iters, it_b.stats.lp_iters);
    assert_eq!(
        it_a.stats.dual_bound.map(f64::to_bits),
        it_b.stats.dual_bound.map(f64::to_bits)
    );
}
