use edt_solver_core::budget::Budget;
use edt_solver_core::index::ColIdx;
use edt_solver_core::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use edt_solver_core::reformulate::Rat128;
use edt_solver_core::search::assign_pricing::{
    AssignPricingConfig, AssignPricingStage, run_assignment_pricing_standalone,
};
use edt_solver_core::search::assign_pricing_detect::{
    AllowedJob, MachineType, ModelCoverage, ResourceKind, ScaledResource,
    detect_assignment_structure,
};
use edt_solver_core::search::assign_pricing_dp::{
    PricedPattern, PricingLimits, ResidualEnumResult, enumerate_residual_patterns,
    eval_pattern_exact, price_fast_path, price_general_capped_dp, price_machine_type,
};
use edt_solver_core::search::heuristics::verify_original_solution;
use edt_solver_core::solve::{SolveConfig, solve_mip};
use edt_solver_core::stats::SolveStatus;
use edt_solver_core::toggles::{Component, SolverToggles};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi - lo + 1)
    }

    fn range_i64(&mut self, lo: i64, hi: i64) -> i64 {
        let span = (hi - lo + 1) as u64;
        lo + (self.next_u64() % span).cast_signed()
    }
}

fn brute_force_patterns(mt: &MachineType, pi: &[Rat128]) -> Vec<PricedPattern> {
    let n = mt.allowed_jobs.len();
    let mut out = Vec::new();
    for mask in 0usize..(1usize << n) {
        let sub: Vec<usize> = (0..n).filter(|&i| (mask & (1 << i)) != 0).collect();
        if let Some(pat) = eval_pattern_exact(mt, pi, &sub) {
            out.push(pat);
        }
    }
    out.sort_by(|a, b| {
        a.reduced_cost
            .cmp(&b.reduced_cost)
            .then_with(|| a.jobs.cmp(&b.jobs))
    });
    out
}

fn generate_random_pricing_case(rng: &mut SplitMix64, idx: usize) -> (MachineType, Vec<Rat128>) {
    let n = rng.range(4, 9);
    let r_cnt = 1 + (idx % 3);
    let min_card = usize::from((idx / 3) % 2 == 1);
    let max_card = if idx.is_multiple_of(7) {
        rng.range(min_card.max(2), n)
    } else {
        n
    };
    let dens = [1i128, 2, 3, 4, 5, 10];
    let allowed_jobs: Vec<AllowedJob> = (0..n)
        .map(|j| {
            let num = i128::from(rng.range_i64(-6, 12));
            let den = dens[rng.range(0, dens.len() - 1)];
            AllowedJob {
                job_idx: j,
                direct_cost: Rat128::new(num, den).unwrap_or(Rat128::ZERO),
            }
        })
        .collect();
    let pi: Vec<Rat128> = (0..n)
        .map(|_| {
            let num = i128::from(rng.range_i64(-10, 18));
            let den = dens[rng.range(0, dens.len() - 1)];
            Rat128::new(num, den).unwrap_or(Rat128::ZERO)
        })
        .collect();

    let force_sat_r0 = r_cnt >= 2 && idx.is_multiple_of(4);
    let mut resources = Vec::with_capacity(r_cnt);
    for r in 0..r_cnt {
        let is_hard = r > 0 && idx.is_multiple_of(11) && !force_sat_r0;
        let weights: Vec<u64> = (0..n)
            .map(|_| {
                if force_sat_r0 && r == 0 {
                    rng.range(4, 9) as u64
                } else {
                    rng.range(1, 8) as u64
                }
            })
            .collect();
        let cap = if force_sat_r0 && r == 0 {
            let mut ws = weights.clone();
            ws.sort_unstable();
            rng.range(ws[0] as usize, (ws[0] + ws[1]) as usize) as u64
        } else if is_hard {
            rng.range(8, 24) as u64
        } else {
            rng.range(3, 18) as u64
        };
        let pen_num = i128::from(rng.range_i64(1, 7));
        let pen_den = dens[rng.range(0, 3)];
        let scaled_penalty = if is_hard {
            Rat128::ZERO
        } else {
            Rat128::new(pen_num, pen_den).unwrap_or(Rat128::ONE)
        };
        resources.push(ScaledResource {
            kind: if is_hard {
                ResourceKind::Hard
            } else {
                ResourceKind::Overflow
            },
            cap,
            scaled_penalty,
            weights,
        });
    }
    let mt = MachineType {
        type_id: 0,
        multiplicity: 1,
        min_card,
        max_card,
        allowed_jobs,
        resources,
        physical_machines: Vec::new(),
    };
    (mt, pi)
}

#[test]
fn pricing_150_multi_resource_cases_match_exhaustive_top3_and_residual() {
    let mut rng = SplitMix64(0x5EED_0150_C0DE_BABE);
    let mut fast_hits = 0usize;
    let mut sat_collapse_hits = 0usize;
    let limits = PricingLimits::default();

    for idx in 0..150usize {
        let (mt, pi) = generate_random_pricing_case(&mut rng, idx);
        let brute = brute_force_patterns(&mt, &pi);
        if brute.is_empty() {
            continue;
        }
        let expected_top3: Vec<Rat128> = brute.iter().take(3).map(|p| p.reduced_cost).collect();

        let general = price_general_capped_dp(&mt, &pi, 3, limits);
        assert!(general.is_some(), "case {idx}: general DP returned None");
        if let Some(g) = general {
            assert_eq!(g.best_reduced_cost, brute[0].reduced_cost, "case {idx}");
            let rcs: Vec<Rat128> = g.patterns.iter().map(|p| p.reduced_cost).collect();
            assert_eq!(rcs, expected_top3, "case {idx}: general top-3 mismatch");
            let mut uniq: Vec<&Vec<usize>> = g.patterns.iter().map(|p| &p.jobs).collect();
            uniq.sort();
            uniq.dedup();
            assert_eq!(
                uniq.len(),
                g.patterns.len(),
                "case {idx}: duplicate pattern"
            );
        }

        if let Some(f) = price_fast_path(&mt, &pi, 3, limits) {
            fast_hits += 1;
            if mt.resources.len() >= 2 {
                sat_collapse_hits += 1;
            }
            assert!(f.used_fast_path);
            assert_eq!(f.best_reduced_cost, brute[0].reduced_cost, "case {idx}");
            let rcs: Vec<Rat128> = f.patterns.iter().map(|p| p.reduced_cost).collect();
            assert_eq!(rcs, expected_top3, "case {idx}: fast top-3 mismatch");
        }

        let unified = price_machine_type(&mt, &pi, 3, limits);
        assert!(unified.is_some(), "case {idx}: unified pricing None");
        if let Some(u) = unified {
            assert_eq!(u.best_reduced_cost, brute[0].reduced_cost, "case {idx}");
        }

        let gap = Rat128::new(i128::try_from(idx % 5).unwrap_or(0), 2).unwrap_or(Rat128::ZERO);
        let rc_star = brute[0].reduced_cost;
        let thresh = rc_star.checked_add(gap).unwrap_or(rc_star);
        let expected_res: Vec<PricedPattern> = brute
            .into_iter()
            .filter(|p| p.reduced_cost <= thresh)
            .collect();
        let res = enumerate_residual_patterns(&mt, &pi, rc_star, gap, 10_000, limits);
        assert_eq!(
            res,
            ResidualEnumResult::Complete(expected_res),
            "case {idx}: residual enumeration mismatch"
        );
    }
    assert!(
        fast_hits >= 50,
        "expected >=50 fast-path hits, got {fast_hits}"
    );
    assert!(
        sat_collapse_hits >= 15,
        "expected >=15 saturated-collapse hits, got {sat_collapse_hits}"
    );
}

fn build_fractional_gap_assignment_mip() -> MipProblem {
    let n_jobs = 6usize;
    let n_mach = 3usize;
    let weights = [
        [5.0, 2.0, 5.0, 2.0, 4.0, 4.0],
        [3.0, 2.0, 2.0, 3.0, 4.0, 2.0],
        [3.0, 2.0, 5.0, 4.0, 5.0, 4.0],
    ];
    let direct = [
        [2.0, 5.0, 5.0, 3.0, 4.0, 1.0],
        [2.0, 8.0, 3.0, 2.0, 7.0, 6.0],
        [4.0, 8.0, 3.0, 5.0, 0.0, 3.0],
    ];
    let mut vars = Vec::new();
    for (m, d_row) in direct.iter().enumerate() {
        for (j, &c) in d_row.iter().enumerate() {
            vars.push(Variable {
                name: format!("x_{m}_{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: c,
            });
        }
    }
    for m in 0..n_mach {
        vars.push(Variable {
            name: format!("s_{m}"),
            var_type: VarType::Continuous,
            lb: 0.0,
            ub: f64::INFINITY,
            obj: 10.0,
        });
    }
    let mut rows = Vec::new();
    for j in 0..n_jobs {
        let cols: Vec<ColIdx> = (0..n_mach)
            .map(|m| ColIdx((m * n_jobs + j) as u32))
            .collect();
        rows.push(ConstraintRow {
            name: format!("job_{j}"),
            sense: RowSense::Eq,
            lhs: 1.0,
            rhs: 1.0,
            cols,
            vals: vec![1.0; n_mach],
        });
    }
    for (m, w_row) in weights.iter().enumerate() {
        let mut cols: Vec<ColIdx> = (0..n_jobs)
            .map(|j| ColIdx((m * n_jobs + j) as u32))
            .collect();
        let mut vals = w_row.to_vec();
        cols.push(ColIdx((n_mach * n_jobs + m) as u32));
        vals.push(-1.0);
        rows.push(ConstraintRow {
            name: format!("ov_{m}"),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 5.5,
            cols,
            vals,
        });
        rows.push(ConstraintRow {
            name: format!("card_{m}"),
            sense: RowSense::Ge,
            lhs: 1.0,
            rhs: f64::INFINITY,
            cols: (0..n_jobs)
                .map(|j| ColIdx((m * n_jobs + j) as u32))
                .collect(),
            vals: vec![1.0; n_jobs],
        });
    }
    MipProblem::new(
        "gap_assign_6j_3m".into(),
        "obj".into(),
        ObjSense::Minimize,
        0.0,
        vars,
        rows,
    )
}

fn suboptimal_incumbent_for_gap_mip(prob: &MipProblem) -> (f64, Vec<f64>) {
    let mut sol = vec![0.0; prob.num_vars()];
    sol[0] = 1.0;
    sol[1] = 1.0;
    sol[2] = 1.0;
    sol[3] = 1.0;
    sol[6 + 4] = 1.0;
    sol[12 + 5] = 1.0;
    sol[18] = 8.5;
    let obj = verify_original_solution(prob, &sol).unwrap_or(f64::NAN);
    assert!((obj - 110.0).abs() < 1e-6, "unexpected subopt obj {obj}");
    (obj, sol)
}

fn build_zero_gap_assignment_mip() -> (MipProblem, Vec<f64>) {
    let n_jobs = 6usize;
    let n_mach = 3usize;
    let mut vars = Vec::new();
    for m in 0..n_mach {
        for j in 0..n_jobs {
            vars.push(Variable {
                name: format!("x_{m}_{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: (j + 1) as f64,
            });
        }
    }
    for m in 0..n_mach {
        vars.push(Variable {
            name: format!("s_{m}"),
            var_type: VarType::Continuous,
            lb: 0.0,
            ub: f64::INFINITY,
            obj: 10.0,
        });
    }
    let mut rows = Vec::new();
    for j in 0..n_jobs {
        rows.push(ConstraintRow {
            name: format!("job_{j}"),
            sense: RowSense::Eq,
            lhs: 1.0,
            rhs: 1.0,
            cols: (0..n_mach)
                .map(|m| ColIdx((m * n_jobs + j) as u32))
                .collect(),
            vals: vec![1.0; n_mach],
        });
    }
    for m in 0..n_mach {
        let mut cols: Vec<ColIdx> = (0..n_jobs)
            .map(|j| ColIdx((m * n_jobs + j) as u32))
            .collect();
        let mut vals = vec![2.0; n_jobs];
        cols.push(ColIdx((n_mach * n_jobs + m) as u32));
        vals.push(-1.0);
        rows.push(ConstraintRow {
            name: format!("ov_{m}"),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 4.0,
            cols,
            vals,
        });
    }
    let prob = MipProblem::new(
        "zero_gap_assign".into(),
        "obj".into(),
        ObjSense::Minimize,
        0.0,
        vars,
        rows,
    );
    let mut opt_sol = vec![0.0; prob.num_vars()];
    opt_sol[0] = 1.0;
    opt_sol[1] = 1.0;
    opt_sol[n_jobs + 2] = 1.0;
    opt_sol[n_jobs + 3] = 1.0;
    opt_sol[2 * n_jobs + 4] = 1.0;
    opt_sol[2 * n_jobs + 5] = 1.0;
    assert_eq!(verify_original_solution(&prob, &opt_sol), Some(21.0));
    (prob, opt_sol)
}

#[test]
fn case_a_gap_open_residual_enumeration_completes_and_proves_true_optimum() {
    let prob = build_fractional_gap_assignment_mip();
    let model = detect_assignment_structure(&prob);
    assert!(model.is_some());
    assert_eq!(
        model.as_ref().map(|m| m.coverage),
        Some(ModelCoverage::Complete)
    );

    let (subopt_obj, subopt) = suboptimal_incumbent_for_gap_mip(&prob);
    let cfg = AssignPricingConfig::default();
    let rep = run_assignment_pricing_standalone(
        &prob,
        Some((subopt_obj, subopt)),
        &cfg,
        Budget::unbounded(),
        42,
    );
    assert!(rep.is_some());
    if let Some(r) = rep {
        assert_eq!(r.detected_coverage, ModelCoverage::Complete);
        assert!(
            matches!(r.stage, AssignPricingStage::ClosedAtStep6 { residual_patterns } if residual_patterns > 0),
            "expected Case A to prove optimality via Step 6 residual master, got {:?}",
            r.stage
        );
        assert!((r.incumbent.as_ref().map_or(99.0, |i| i.min_obj) - 33.0).abs() < 1e-6);
        assert!((r.certified_dual.map_or(-1.0, |d| d.min_dual) - 33.0).abs() < 1e-6);
    }

    let full_on = solve_mip(&prob, &SolveConfig::default());
    let mut off_toggles = SolverToggles::default();
    off_toggles.disable(Component::AssignmentPricing);
    let full_off = solve_mip(
        &prob,
        &SolveConfig {
            toggles: off_toggles,
            ..SolveConfig::default()
        },
    );
    assert_eq!(full_on.stats.status, SolveStatus::Optimal);
    assert_eq!(full_off.stats.status, SolveStatus::Optimal);
    assert!((full_on.stats.primal_bound.unwrap_or(99.0) - 33.0).abs() < 1e-6);
    assert!((full_off.stats.primal_bound.unwrap_or(99.0) - 33.0).abs() < 1e-6);
}

#[test]
fn case_b_native_optimal_incumbent_short_circuits_at_step4_without_residual() {
    let (prob, opt_sol) = build_zero_gap_assignment_mip();
    let cfg = AssignPricingConfig {
        max_residual_patterns: 1,
        ..AssignPricingConfig::default()
    };
    let rep = run_assignment_pricing_standalone(
        &prob,
        Some((21.0, opt_sol)),
        &cfg,
        Budget::unbounded(),
        42,
    );
    assert!(rep.is_some());
    if let Some(r) = rep {
        assert_eq!(r.stage, AssignPricingStage::ClosedAtStep4);
        assert!((r.incumbent.as_ref().map_or(0.0, |i| i.min_obj) - 21.0).abs() < 1e-6);
        assert!((r.certified_dual.map_or(0.0, |d| d.min_dual) - 21.0).abs() < 1e-6);
    }
}

#[test]
fn incomplete_residual_enumeration_never_transfers_proof_and_bnb_finishes() {
    let prob = build_fractional_gap_assignment_mip();
    let (subopt_obj, subopt) = suboptimal_incumbent_for_gap_mip(&prob);
    let cfg = AssignPricingConfig {
        max_residual_patterns: 2,
        ..AssignPricingConfig::default()
    };
    let rep = run_assignment_pricing_standalone(
        &prob,
        Some((subopt_obj, subopt)),
        &cfg,
        Budget::unbounded(),
        42,
    );
    assert!(rep.is_some());
    if let Some(r) = rep {
        assert!(
            matches!(r.stage, AssignPricingStage::ResidualIncomplete { .. }),
            "expected ResidualIncomplete on tiny pattern cap, got {:?}",
            r.stage
        );
        assert!(r.incumbent.is_some());
        if let Some(inc) = &r.incumbent {
            assert!(verify_original_solution(&prob, &inc.sol).is_some());
        }
        assert!(
            r.certified_dual.map_or(f64::NEG_INFINITY, |d| d.min_dual) <= 33.0 + 1e-9,
            "certified bound must never exceed true optimum 33.0"
        );
    }
    let out = solve_mip(&prob, &SolveConfig::default());
    assert_eq!(out.stats.status, SolveStatus::Optimal);
    assert!((out.stats.primal_bound.unwrap_or(99.0) - 33.0).abs() < 1e-6);
}
