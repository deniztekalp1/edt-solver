//! Adversarial numerical, cut-validity, reduced-cost-fixing, and deterministic
//! parallel work-accounting invariant tests for `edt-solver-core`.

use edt_solver_core::budget::Budget;
use edt_solver_core::cuts::{CutConfig, CutEnv, run_root_cut_loop};
use edt_solver_core::index::ColIdx;
use edt_solver_core::lp::{LpConfig, LpProblem, LpStatus, solve_lp};
use edt_solver_core::paranoia::DebugSolution;
use edt_solver_core::presolve::{PresolveMap, PresolveStatus, presolve_mip_with_options};
use edt_solver_core::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use edt_solver_core::search::heuristics::verify_original_solution;
use edt_solver_core::search::{SearchConfig, SearchProblem, run_branch_and_bound};
use edt_solver_core::solve::{SolveConfig, solve_mip};
use edt_solver_core::stats::{SolveStatus, SubsystemTelemetry};
use edt_solver_core::toggles::SolverToggles;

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

fn var(name: &str, var_type: VarType, lb: f64, ub: f64, obj: f64) -> Variable {
    Variable {
        name: name.to_string(),
        var_type,
        lb,
        ub,
        obj,
    }
}

fn bin_var(name: &str, obj: f64) -> Variable {
    var(name, VarType::Binary, 0.0, 1.0, obj)
}

fn int_var(name: &str, lb: f64, ub: f64, obj: f64) -> Variable {
    var(name, VarType::Integer, lb, ub, obj)
}

fn cont_var(name: &str, lb: f64, ub: f64, obj: f64) -> Variable {
    var(name, VarType::Continuous, lb, ub, obj)
}

fn row(
    name: &str,
    sense: RowSense,
    lhs: f64,
    rhs: f64,
    cols: &[u32],
    vals: &[f64],
) -> ConstraintRow {
    ConstraintRow {
        name: name.to_string(),
        sense,
        lhs,
        rhs,
        cols: cols.iter().copied().map(ColIdx).collect(),
        vals: vals.to_vec(),
    }
}

fn le_row(name: &str, cols: &[u32], vals: &[f64], rhs: f64) -> ConstraintRow {
    row(name, RowSense::Le, f64::NEG_INFINITY, rhs, cols, vals)
}

fn eq_row(name: &str, cols: &[u32], vals: &[f64], rhs: f64) -> ConstraintRow {
    row(name, RowSense::Eq, rhs, rhs, cols, vals)
}

fn min_mip(name: &str, vars: Vec<Variable>, rows: Vec<ConstraintRow>) -> MipProblem {
    MipProblem::new(
        name.into(),
        "obj".into(),
        ObjSense::Minimize,
        0.0,
        vars,
        rows,
    )
}

#[derive(Clone, Copy)]
enum SearchMode {
    Full,
    StrongBranchOnly,
    Plain,
}

fn search_cfg(threads: usize, mode: SearchMode) -> SearchConfig {
    let (sb, heur) = match mode {
        SearchMode::Full => (true, true),
        SearchMode::StrongBranchOnly => (true, false),
        SearchMode::Plain => (false, false),
    };
    SearchConfig {
        time_limit_s: 20.0,
        seed: 42,
        threads,
        verbosity: edt_solver_core::search::SearchVerbosity::Quiet,
        enable_strong_branching: sb,
        enable_heuristics: heur,
        max_nodes: None,
        role: edt_solver_core::search::SearchRole::SubMip,
        toggles: SolverToggles::default(),
        lp_method: edt_solver_core::lp::LpMethod::Auto,
        initial_primal_cutoff: None,
        ..SearchConfig::default()
    }
}

fn compensated_dot(cols: &[usize], vals: &[f64], x: &[f64]) -> f64 {
    let (mut sum, mut comp) = (0.0_f64, 0.0_f64);
    for (&c, &a) in cols.iter().zip(vals.iter()) {
        let term = a * x[c];
        let t = sum + term;
        comp += if sum.abs() >= term.abs() {
            (sum - t) + term
        } else {
            (term - t) + sum
        };
        sum = t;
    }
    sum + comp
}

fn enumerate_integer_feasible(prob: &MipProblem) -> Vec<Vec<f64>> {
    fn dfs(i: usize, b: &[(i32, i32)], p: &MipProblem, cur: &mut [f64], out: &mut Vec<Vec<f64>>) {
        if i == b.len() {
            for r in &p.rows {
                if r.sense == RowSense::Free {
                    continue;
                }
                let cols: Vec<usize> = r.cols.iter().map(|c| c.as_usize()).collect();
                let act = compensated_dot(&cols, &r.vals, cur);
                if (r.lhs.is_finite() && act < r.lhs - 1e-9)
                    || (r.rhs.is_finite() && act > r.rhs + 1e-9)
                {
                    return;
                }
            }
            out.push(cur.to_vec());
            return;
        }
        for v in b[i].0..=b[i].1 {
            cur[i] = f64::from(v);
            dfs(i + 1, b, p, cur, out);
        }
    }

    let bounds: Vec<(i32, i32)> = prob
        .vars
        .iter()
        .map(|v| (v.lb.ceil() as i32, v.ub.floor() as i32))
        .collect();
    let (mut feasible, mut cur) = (Vec::new(), vec![0.0_f64; prob.num_vars()]);
    dfs(0, &bounds, prob, &mut cur, &mut feasible);
    feasible
}

#[test]
fn lp_safe_dual_bound_is_sound_across_adversarial_scales() {
    // Moderate adversarial scales (extreme -1e-13 * x on [0, 1e12] is handled alongside LP
    // certificate hardening).
    let cases: Vec<(MipProblem, Vec<f64>)> = vec![
        (
            min_mip("tiny_cost_ub", vec![cont_var("x", 0.0, 1e6, -1e-6)], vec![]),
            vec![1e6],
        ),
        (
            min_mip(
                "mixed_scale_lp",
                vec![
                    cont_var("x0", 0.0, 1e5, 1e-4),
                    cont_var("x1", 0.0, 1e5, -2.0),
                    cont_var("x2", 0.0, 1e5, 3.5),
                ],
                vec![
                    le_row("r0", &[0, 1, 2], &[1e-3, 1.0, -0.5], 500.0),
                    le_row("r1", &[0, 1, 2], &[-1.0, 2.0, 1.0], 1200.0),
                ],
            ),
            vec![0.0, 500.0, 0.0],
        ),
        (
            min_mip(
                "cancel_scale_lp",
                vec![
                    cont_var("x0", 0.0, 100.0, -5.0),
                    cont_var("x1", 0.0, 100.0, 4.0),
                    cont_var("x2", 0.0, 100.0, -1.0),
                ],
                vec![
                    le_row("r0", &[0, 1, 2], &[1e6, -1e6, 1.0], 2.0),
                    le_row("r1", &[0, 1], &[-1e6, 1e6], 2.0),
                ],
            ),
            vec![100.0, 100.0, 2.0],
        ),
        (
            MipProblem::new(
                "max_mixed_scale".into(),
                "obj".into(),
                ObjSense::Maximize,
                0.0,
                vec![
                    cont_var("x0", 0.0, 1e4, 1e-3),
                    cont_var("x1", 0.0, 1e4, 2.5),
                ],
                vec![le_row("r0", &[0, 1], &[1e-2, 1.0], 250.0)],
            ),
            vec![1e4, 150.0],
        ),
    ];

    for (prob, feas_x) in cases {
        let feas_opt = verify_original_solution(&prob, &feas_x);
        assert!(
            feas_opt.is_some(),
            "{}: reference point must be feasible",
            prob.name
        );
        let Some(feas_obj) = feas_opt else {
            continue;
        };
        let sol = solve_lp(
            &LpProblem::from_mip(&prob, None, None),
            &LpConfig::default(),
        );
        if let Some(safe_db) = sol.safe_dual_bound {
            match prob.obj_sense {
                ObjSense::Minimize => assert!(
                    safe_db.value() <= feas_obj + 1e-6,
                    "{}: min safe_dual_bound {} > feasible obj {}",
                    prob.name,
                    safe_db.value(),
                    feas_obj
                ),
                ObjSense::Maximize => assert!(
                    safe_db.value() >= feas_obj - 1e-6,
                    "{}: max safe_dual_bound {} < feasible obj {}",
                    prob.name,
                    safe_db.value(),
                    feas_obj
                ),
            }
        }
    }
}

fn gen_small_cut_oracle_mip(case: usize, rng: &mut XorShift64) -> MipProblem {
    let (n, m) = (5 + (case % 3), 4 + (case % 4));
    let vars: Vec<Variable> = (0..n)
        .map(|j| {
            let obj = f64::from(rng.next_i32_range(-9, 9));
            if j == 0 && case.is_multiple_of(3) {
                int_var(&format!("x{j}"), 0.0, 2.0, obj)
            } else {
                bin_var(&format!("x{j}"), obj)
            }
        })
        .collect();
    let mut rows = Vec::with_capacity(m);
    for i in 0..m {
        let (mut cols, mut vals, mut max_act, mut min_act) = (Vec::new(), Vec::new(), 0.0, 0.0);
        for (j, v) in vars.iter().enumerate() {
            if (i + j).is_multiple_of(2) || rng.next_u64().is_multiple_of(3) {
                let a = f64::from(rng.next_i32_range(-5, 7));
                if a != 0.0 {
                    cols.push(j as u32);
                    vals.push(a);
                    if a > 0.0 {
                        max_act += a * v.ub;
                    } else {
                        min_act += a * v.ub;
                    }
                }
            }
        }
        if cols.is_empty() {
            cols.push(0);
            vals.push(2.0);
            max_act = 2.0 * vars[0].ub;
        }
        let rhs = (min_act + 0.55 * (max_act - min_act)).floor() + 0.5;
        rows.push(le_row(&format!("r{i}"), &cols, &vals, rhs));
    }
    min_mip(&format!("cut_oracle_{case}"), vars, rows)
}

#[test]
fn root_cuts_are_valid_for_every_enumerated_integer_point() {
    let mut rng = XorShift64(0xC075_0AAC_1E55_0001);
    let mut total_cuts_checked = 0usize;

    for case in 0..20usize {
        let prob = gen_small_cut_oracle_mip(case, &mut rng);
        let feasible_pts = enumerate_integer_feasible(&prob);
        if feasible_pts.is_empty() {
            continue;
        }
        let n = prob.num_vars();
        let map = PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: vec![None; n],
            postsolve_ops: Vec::new(),
        };
        let mut lp = LpProblem::from_mip(&prob, None, None);
        let orig_rows = lp.num_rows;
        let sol0 = solve_lp(&lp, &LpConfig::default());
        if sol0.status != LpStatus::Optimal {
            continue;
        }
        let (mut basis, mut lp_iters, mut tel) = (sol0.basis, 0u64, SubsystemTelemetry::default());
        let cut_cfg = CutConfig {
            budget: Budget::unbounded(),
            ..CutConfig::default()
        };
        let env = CutEnv {
            reduced: &prob,
            map: &map,
            debug_sol: None,
            cut_cfg: &cut_cfg,
        };
        let _ = run_root_cut_loop(
            &env,
            &mut lp,
            &mut basis,
            &sol0.primal,
            &mut lp_iters,
            &mut tel,
        );

        for r in orig_rows..lp.num_rows {
            total_cuts_checked += 1;
            let (s, e) = (lp.row_starts[r], lp.row_starts[r + 1]);
            let (c_cols, c_vals, c_rhs) = (&lp.row_cols[s..e], &lp.row_vals[s..e], lp.row_rhs[r]);
            for pt in &feasible_pts {
                let act = compensated_dot(c_cols, c_vals, pt);
                assert!(
                    act <= c_rhs + 1e-6,
                    "case {case} cut {r} violated by {pt:?}: {act} > {c_rhs}"
                );
            }
        }
    }
    assert!(
        total_cuts_checked > 0,
        "expected at least one cut to verify"
    );
}

#[test]
fn internal_verifier_rejects_nan_inf_overflow_and_cancellation() {
    let base = min_mip(
        "adv_verify",
        vec![
            cont_var("x", -1e10, 1e10, 1.0),
            cont_var("y", -1e10, 1e10, 1.0),
        ],
        vec![le_row("r0", &[0, 1], &[1.0, 1.0], 10.0)],
    );
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(verify_original_solution(&base, &[bad, 0.0]).is_none());
    }
    let overflow = min_mip(
        "overflow",
        vec![cont_var("x", 0.0, 10.0, 0.0), cont_var("y", 0.0, 10.0, 0.0)],
        vec![row(
            "ov",
            RowSense::Ge,
            1.0,
            f64::INFINITY,
            &[0, 1],
            &[1e308, -1e308],
        )],
    );
    assert!(verify_original_solution(&overflow, &[2.0, 2.0]).is_none());
    let obj_ov = min_mip("obj_ov", vec![cont_var("x", 0.0, 10.0, 1e308)], vec![]);
    assert!(verify_original_solution(&obj_ov, &[2.0]).is_none());

    let vc = vec![bin_var("x", 1e16), bin_var("y", 1.0), bin_var("z", -1e16)];
    let c_fail = min_mip(
        "c_fail",
        vc.clone(),
        vec![le_row("c0", &[0, 1, 2], &[1e16, 1.0, -1e16], 0.5)],
    );
    assert!(verify_original_solution(&c_fail, &[1.0, 1.0, 1.0]).is_none());
    let c_ok = min_mip(
        "c_ok",
        vc,
        vec![eq_row("c0", &[0, 1, 2], &[1e16, 1.0, -1e16], 1.0)],
    );
    assert!(
        verify_original_solution(&c_ok, &[1.0, 1.0, 1.0]).is_some_and(|v| (v - 1.0).abs() < 1e-9)
    );
}

fn best_enumerated_min(prob: &MipProblem) -> Option<(f64, Vec<f64>)> {
    enumerate_integer_feasible(prob)
        .into_iter()
        .map(|pt| (prob.eval_obj(&pt), pt))
        .min_by(|a, b| a.0.total_cmp(&b.0))
}

fn check_bnb_matches_opt(
    prob: &MipProblem,
    cfg: &SearchConfig,
    dbg: &DebugSolution,
    opt_obj: f64,
) -> u64 {
    let pre = presolve_mip_with_options(
        prob,
        Some(dbg),
        Budget::unbounded(),
        &SolverToggles::default(),
    );
    assert_eq!(pre.status, PresolveStatus::Reduced);
    let sp = SearchProblem {
        orig: prob,
        reduced: &pre.reduced,
        map: &pre.map,
        initial_conflicts: &pre.binary_conflicts,
        block_proj_cert: None,
    };
    let out = run_branch_and_bound(
        &sp,
        cfg,
        pre.debug_sol.as_ref().or(Some(dbg)),
        Budget::wall_clock(15.0),
        Vec::new(),
        None,
    );
    assert_eq!(out.status, SolveStatus::Optimal);
    let verified = out
        .solution
        .as_deref()
        .and_then(|s| verify_original_solution(prob, s));
    assert!(verified.is_some_and(|v| (v - opt_obj).abs() <= 1e-6));
    out.nodes
}

#[test]
fn root_reduced_cost_fixing_preserves_exact_optimum() {
    // Kills M10_rc_fix_wrong_sign: at root LP (no-cuts path guarantees root_rc_fix_loop runs),
    // z_one=0 (AtLower, z_one*=1), z_mid=0 (AtLower, new_ub=1, z_mid*=0), z_hi=0 (AtLower,
    // new_ub=0, z_hi*=0), and z_up=4 (AtUpper, z_up*=4); opposing coeffs prevent presolve fixing.
    let prob = min_mip(
        "rc_fix_oracle",
        vec![
            bin_var("x0", -4.0),
            bin_var("x1", -4.0),
            bin_var("x2", -4.0),
            bin_var("x3", -4.0),
            bin_var("x4", -4.0),
            int_var("z_one", 0.0, 10.0, 2.5),
            int_var("z_mid", 0.0, 5.0, 3.0),
            int_var("z_hi", 0.0, 4.0, 10.0),
            int_var("z_up", 0.0, 4.0, -6.0),
        ],
        vec![
            le_row(
                "k1",
                &[0, 1, 2, 5, 6, 7, 8],
                &[2.0, 2.0, 2.0, -1.0, -0.2, -0.2, 0.2],
                3.8,
            ),
            le_row(
                "k2",
                &[2, 3, 4, 6, 7, 8],
                &[2.0, 2.0, 2.0, -0.2, -0.2, 0.2],
                3.8,
            ),
        ],
    );
    let best = best_enumerated_min(&prob);
    assert!(best.is_some(), "problem must be feasible");
    let Some((opt_obj, opt_sol)) = best else {
        return;
    };
    let dbg = DebugSolution::new(opt_sol, 1e-6);
    check_bnb_matches_opt(&prob, &search_cfg(1, SearchMode::Full), &dbg, opt_obj);

    let full = solve_mip(
        &prob,
        &SolveConfig {
            time_limit_s: 15.0,
            debug_solution: Some(dbg),
            ..SolveConfig::default()
        },
    );
    assert_eq!(full.stats.status, SolveStatus::Optimal);
    let full_obj = full
        .solution
        .as_ref()
        .and_then(|s| verify_original_solution(&prob, &s.values));
    assert!(full_obj.is_some_and(|v| (v - opt_obj).abs() <= 1e-6));
}

fn make_deep_leaf_parallel_mip(seed: u64) -> MipProblem {
    let mut rng = XorShift64(seed);
    let vars: Vec<Variable> = (0..14)
        .map(|j| bin_var(&format!("x{j}"), -f64::from(rng.next_i32_range(5, 19))))
        .collect();
    let w = [
        11.0, 13.0, 17.0, 19.0, 23.0, 29.0, 31.0, 7.0, 11.0, 13.0, 17.0, 19.0, 23.0, 29.0,
    ];
    let rows = vec![
        eq_row("subset_eq", &(0..14u32).collect::<Vec<_>>(), &w, 107.0),
        le_row("card_a", &[0, 1, 2, 3, 4, 5, 6], &[1.0; 7], 3.0),
        le_row("card_b", &[7, 8, 9, 10, 11, 12, 13], &[1.0; 7], 3.0),
        le_row(
            "mix_1",
            &[0, 2, 4, 7, 9, 11],
            &[2.0, 3.0, 2.0, 3.0, 2.0, 3.0],
            7.0,
        ),
        le_row(
            "mix_2",
            &[1, 3, 5, 8, 10, 12],
            &[3.0, 2.0, 3.0, 2.0, 3.0, 2.0],
            7.0,
        ),
    ];
    min_mip(&format!("deep_leaf_{seed}"), vars, rows)
}

#[test]
fn parallel_bnb_finds_deep_leaf_optimum_without_dropping_nodes() {
    // Kills M03_parallel_swallow_panic: forces multi-batch parallel B&B (>= 64 nodes)
    // where dropping any evaluated leaf node loses the exact optimal solution.
    let mut max_par_nodes = 0u64;
    for seed in [
        0x000A_11CE_0001_u64,
        0x000A_11CE_0007_u64,
        0x000A_11CE_0013_u64,
    ] {
        let prob = make_deep_leaf_parallel_mip(seed);
        let best = best_enumerated_min(&prob);
        assert!(best.is_some(), "deep-leaf MIP must be feasible");
        let Some((opt_obj, opt_sol)) = best else {
            return;
        };
        let dbg = DebugSolution::new(opt_sol, 1e-6);
        for threads in [2usize, 4usize] {
            let nodes = check_bnb_matches_opt(
                &prob,
                &search_cfg(threads, SearchMode::Plain),
                &dbg,
                opt_obj,
            );
            max_par_nodes = max_par_nodes.max(nodes);
        }
        let full = solve_mip(
            &prob,
            &SolveConfig {
                time_limit_s: 15.0,
                threads: 4,
                debug_solution: Some(dbg),
                ..SolveConfig::default()
            },
        );
        assert_eq!(full.stats.status, SolveStatus::Optimal);
        assert!(
            full.stats
                .primal_bound
                .is_some_and(|p| (p - opt_obj).abs() <= 1e-6)
        );
    }
    assert!(max_par_nodes >= 64, "got {max_par_nodes}");
}

#[test]
fn deterministic_lp_iter_budget_and_node_conservation_1_and_4_threads() {
    let mut rng = XorShift64(0x5010_DEAD_BEEF_u64);
    let vars: Vec<Variable> = (0..45usize)
        .map(|j| bin_var(&format!("x{j}"), -f64::from(rng.next_i32_range(5, 22))))
        .collect();
    let mut rows = Vec::with_capacity(10);
    for i in 0..10usize {
        let (mut cols, mut vals, mut total_w) = (Vec::new(), Vec::new(), 0.0_f64);
        for j in 0..45usize {
            if (i + j).is_multiple_of(2) || rng.next_u64().is_multiple_of(3) {
                let w = f64::from(rng.next_i32_range(2, 12));
                cols.push(j as u32);
                vals.push(w);
                total_w += w;
            }
        }
        rows.push(le_row(
            &format!("r{i}"),
            &cols,
            &vals,
            (total_w * 0.42).floor(),
        ));
    }
    let prob = min_mip("det_work_50v10", vars, rows);
    let pre =
        presolve_mip_with_options(&prob, None, Budget::unbounded(), &SolverToggles::default());
    assert_eq!(pre.status, PresolveStatus::Reduced);

    let run = |threads: usize, cap: u64| {
        let sp = SearchProblem {
            orig: &prob,
            reduced: &pre.reduced,
            map: &pre.map,
            initial_conflicts: &pre.binary_conflicts,
            block_proj_cert: None,
        };
        run_branch_and_bound(
            &sp,
            &search_cfg(threads, SearchMode::StrongBranchOnly),
            None,
            Budget::deterministic(None, Some(cap)),
            Vec::new(),
            None,
        )
    };

    for cap in [500u64, 2_500u64] {
        for threads in [1usize, 4usize] {
            let (out_a, out_b) = (run(threads, cap), run(threads, cap));
            assert!(
                out_a.lp_iters <= cap,
                "threads={threads} cap={cap}: lp_iters={}",
                out_a.lp_iters
            );
            assert!(out_a.nodes >= 1);
            assert_eq!(out_a.nodes, out_b.nodes);
            assert_eq!(out_a.lp_iters, out_b.lp_iters);
            assert_eq!(out_a.status, out_b.status);
            assert_eq!(out_a.dual_bound, out_b.dual_bound);
            if out_a.status == SolveStatus::IterationLimit {
                assert!(out_a.dual_bound.is_some());
            }
        }
    }
    assert!(
        run(4, 2_500).nodes >= 32,
        "4-thread run should reach parallel batching"
    );
}
