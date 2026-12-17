//! Regression tests verifying `--debug-solution` parity and paranoia soundness on `.mps` fixtures.

use std::path::PathBuf;

use solver_core::paranoia::DebugSolution;
use solver_core::presolve::presolve_mip;
use solver_core::solve::{SolveConfig, solve_mip};
use solver_core::stats::SolveStatus;
use solver_mps::read_mps_file;

#[test]
fn probe_lift_lost_term_mps_presolve_parity_and_paranoia_solve() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mps_path = manifest_dir
        .join("..")
        .join("..")
        .join("tests")
        .join("regressions")
        .join("probe_lift_lost_term.mps");
    let parsed = read_mps_file(&mps_path);
    assert!(
        parsed.is_ok(),
        "failed to parse {}: {:?}",
        mps_path.display(),
        parsed.err()
    );
    let Ok(prob) = parsed else {
        return;
    };

    let mut vals = vec![0.0_f64; prob.num_vars()];
    for (j, v) in prob.vars.iter().enumerate() {
        if matches!(v.name.as_str(), "v0" | "v1" | "v7") {
            vals[j] = 1.0;
        }
    }
    let dbg = DebugSolution::new(vals, 1e-6);

    let pre_none = presolve_mip(&prob, None);
    let pre_dbg = presolve_mip(&prob, Some(&dbg));
    assert_eq!(pre_none.status, pre_dbg.status);
    assert_eq!(pre_none.reduced.num_vars(), pre_dbg.reduced.num_vars());
    assert_eq!(pre_none.reduced.num_rows(), pre_dbg.reduced.num_rows());
    assert_eq!(
        pre_none.reduced.obj_offset.to_bits(),
        pre_dbg.reduced.obj_offset.to_bits()
    );
    assert_eq!(pre_none.stats.vars_fixed, pre_dbg.stats.vars_fixed);
    assert_eq!(
        pre_none.stats.vars_substituted,
        pre_dbg.stats.vars_substituted
    );
    assert_eq!(pre_none.stats.rows_removed, pre_dbg.stats.rows_removed);

    let out = solve_mip(
        &prob,
        &SolveConfig {
            debug_solution: Some(dbg),
            ..SolveConfig::default()
        },
    );
    assert_eq!(out.stats.status, SolveStatus::Optimal);
    let obj = out.stats.primal_bound.unwrap_or(f64::NAN);
    assert!((obj - 11.0).abs() <= 1e-6, "expected opt 11.0, got {obj}");
}
