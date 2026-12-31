use edt_solver_core::reformulate::Rat128;
use edt_solver_core::search::assign_pricing_detect::{
    JobSense, ModelCoverage, ResourceKind, detect_assignment_structure,
};
use edt_solver_core::search::assign_pricing_dp::{
    PricingLimits, price_fast_path, price_general_capped_dp,
};
use edt_solver_core::search::heuristics::verify_original_solution;
use edt_solver_core::solve::{SolveConfig, solve_mip};
use edt_solver_core::stats::SolveStatus;
use edt_solver_core::toggles::{Component, SolverToggles};
use edt_solver_mps::read_mps_file;
use std::path::PathBuf;

fn find_neos_911970() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("EDT_BENCH_INSTANCES") {
        let p = PathBuf::from(dir).join("neos-911970.mps.gz");
        if p.exists() {
            return Some(p);
        }
    }
    let candidates = [
        PathBuf::from("benchmarks/cache/instances/neos-911970.mps.gz"),
        PathBuf::from("../../benchmarks/cache/instances/neos-911970.mps.gz"),
    ];
    candidates.into_iter().find(|p| p.exists())
}

#[test]
fn disable_assignment_pricing_toggle_roundtrips() {
    let t = SolverToggles::from_disable_csv("assignment_pricing");
    assert!(t.is_ok());
    if let Ok(toggles) = t {
        assert!(!toggles.is_enabled(Component::AssignmentPricing));
    }
}

#[test]
fn neos_911970_detection_and_fast_vs_general_pricing_parity() {
    let Some(path) = find_neos_911970() else {
        return;
    };
    let prob = read_mps_file(&path);
    assert!(prob.is_ok(), "failed to read neos-911970: {prob:?}");
    let Ok(prob) = prob else {
        return;
    };
    let model = detect_assignment_structure(&prob);
    assert!(model.is_some(), "neos-911970 should be detected");
    let Some(m) = model else {
        return;
    };
    assert_eq!(m.coverage, ModelCoverage::Complete);
    assert_eq!(m.jobs.len(), 35);
    assert!(m.jobs.iter().all(|j| j.sense == JobSense::Eq));
    assert_eq!(m.num_physical_machines, 24);
    assert_eq!(m.machine_types.len(), 7);
    let mut mults: Vec<usize> = m.machine_types.iter().map(|t| t.multiplicity).collect();
    mults.sort_unstable();
    assert_eq!(mults, vec![3, 3, 3, 3, 3, 3, 6]);
    for mt in &m.machine_types {
        assert_eq!(mt.min_card, 1);
        assert_eq!(mt.resources.len(), 2);
        assert!(
            mt.resources
                .iter()
                .all(|r| r.kind == ResourceKind::Overflow)
        );
    }

    let pi: Vec<Rat128> = (0..m.jobs.len())
        .map(|j| Rat128::new(i128::try_from(j % 7).unwrap_or(0) + 1, 2).unwrap_or(Rat128::ONE))
        .collect();
    let limits = PricingLimits::default();
    let mt0 = &m.machine_types[0];
    let fast = price_fast_path(mt0, &pi, 1, limits);
    let general = price_general_capped_dp(mt0, &pi, 1, limits);
    assert!(fast.is_some());
    assert!(general.is_some());
    if let (Some(f), Some(g)) = (fast, general) {
        assert!(f.used_fast_path);
        assert!(!g.used_fast_path);
        assert_eq!(f.best_reduced_cost, g.best_reduced_cost);
    }
}

#[test]
fn neos_911970_compressed_zero_loss_closes_deterministically_below_baseline() {
    let Some(path) = find_neos_911970() else {
        return;
    };
    let prob = read_mps_file(&path);
    assert!(prob.is_ok(), "failed to read neos-911970: {prob:?}");
    let Ok(prob) = prob else {
        return;
    };
    let cfg = SolveConfig {
        deterministic: true,
        seed: 42,
        work_limit: Some(10_000_000),
        ..SolveConfig::default()
    };
    let run1 = solve_mip(&prob, &cfg);
    let run2 = solve_mip(&prob, &cfg);

    assert_eq!(run1.stats.status, SolveStatus::Optimal);
    assert_eq!(run2.stats.status, SolveStatus::Optimal);
    assert!((run1.stats.primal_bound.unwrap_or(0.0) - 54.76).abs() < 1e-6);
    assert!((run1.stats.dual_bound.unwrap_or(0.0) - 54.76).abs() < 1e-6);
    assert_eq!(run1.stats.work_units, run2.stats.work_units);
    assert_eq!(run1.stats.lp_iters, run2.stats.lp_iters);
    assert_eq!(run1.stats.nodes, run2.stats.nodes);
    assert!(
        run1.stats.work_units < 5_487_626,
        "expected work_units < 5_487_626 baseline, got {}",
        run1.stats.work_units
    );
    assert!(run1.solution.is_some());
    if let Some(sol) = &run1.solution {
        let obj = verify_original_solution(&prob, &sol.values);
        assert!(obj.is_some_and(|v| (v - 54.76).abs() < 1e-6));
    }
}
