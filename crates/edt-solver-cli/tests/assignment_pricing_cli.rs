use edt_solver_core::reformulate::Rat128;
use edt_solver_core::search::assign_pricing_detect::{
    JobSense, ModelCoverage, ResourceKind, detect_assignment_structure,
};
use edt_solver_core::search::assign_pricing_dp::{
    PricingLimits, price_fast_path, price_general_capped_dp,
};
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
