use edt_solver_core::index::ColIdx;
use edt_solver_core::problem::{ConstraintRow, MipProblem, Variable};
use edt_solver_core::search::heuristics::verify_original_solution;
use edt_solver_core::solve::{SolveConfig, solve_mip};
use edt_solver_core::stats::SolveStatus;
use edt_solver_mps::read_mps_file;
use std::path::PathBuf;

fn locate_wachplan_mps() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("EDT_BENCH_INSTANCES") {
        let p = PathBuf::from(dir).join("wachplan.mps.gz");
        if p.exists() {
            return Some(p);
        }
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        PathBuf::from("benchmarks/cache/instances/wachplan.mps.gz"),
        manifest.join("../../benchmarks/cache/instances/wachplan.mps.gz"),
    ];
    candidates.into_iter().find(|p| p.exists())
}

fn permute_and_rename(prob: &MipProblem, mut state: u64) -> MipProblem {
    let mut next_u64 = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let n = prob.num_vars();
    let m = prob.num_rows();
    let mut col_perm: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = (next_u64() as usize) % (i + 1);
        col_perm.swap(i, j);
    }
    let mut old_to_new = vec![0usize; n];
    for (new_i, &old_i) in col_perm.iter().enumerate() {
        old_to_new[old_i] = new_i;
    }
    let mut row_perm: Vec<usize> = (0..m).collect();
    for i in (1..m).rev() {
        let j = (next_u64() as usize) % (i + 1);
        row_perm.swap(i, j);
    }
    let vars: Vec<Variable> = col_perm
        .iter()
        .enumerate()
        .map(|(new_i, &old_i)| {
            let mut v = prob.vars[old_i].clone();
            v.name = format!("v_{new_i}");
            v
        })
        .collect();
    let rows: Vec<ConstraintRow> = row_perm
        .iter()
        .enumerate()
        .map(|(new_r, &old_r)| {
            let r = &prob.rows[old_r];
            let mut entries: Vec<(ColIdx, f64)> = r
                .cols
                .iter()
                .zip(r.vals.iter())
                .map(|(&c, &val)| (ColIdx(old_to_new[c.as_usize()] as u32), val))
                .collect();
            for i in (1..entries.len()).rev() {
                let j = (next_u64() as usize) % (i + 1);
                entries.swap(i, j);
            }
            let (cols, vals): (Vec<ColIdx>, Vec<f64>) = entries.into_iter().unzip();
            ConstraintRow {
                name: format!("r_{new_r}"),
                sense: r.sense,
                lhs: r.lhs,
                rhs: r.rhs,
                cols,
                vals,
            }
        })
        .collect();
    MipProblem::new(
        "anon_wachplan".to_string(),
        "anon_obj".to_string(),
        prob.obj_sense,
        prob.obj_offset,
        vars,
        rows,
    )
}

#[test]
fn wachplan_real_mps_solves_deterministically_and_under_permutation() {
    let Some(path) = locate_wachplan_mps() else {
        return;
    };
    let parsed = read_mps_file(&path);
    assert!(
        parsed.is_ok(),
        "failed to parse cached wachplan.mps.gz: {parsed:?}"
    );
    let Ok(prob) = parsed else {
        return;
    };

    let cfg = SolveConfig {
        deterministic: true,
        work_limit: Some(50_000_000),
        seed: 42,
        ..SolveConfig::default()
    };
    let out1 = solve_mip(&prob, &cfg);
    assert_eq!(out1.stats.status, SolveStatus::Optimal);
    assert_eq!(out1.stats.primal_bound, Some(-8.0));
    assert_eq!(out1.stats.dual_bound, Some(-8.0));
    assert!(
        out1.solution
            .as_ref()
            .is_some_and(|s| verify_original_solution(&prob, &s.values).is_some())
    );

    let out2 = solve_mip(&prob, &cfg);
    assert_eq!(out1.stats.work_units, out2.stats.work_units);
    assert_eq!(out1.stats.primal_bound, out2.stats.primal_bound);
    assert_eq!(out1.stats.dual_bound, out2.stats.dual_bound);

    let perm = permute_and_rename(&prob, 0xCAFE_BABE);
    let out_perm = solve_mip(&perm, &cfg);
    assert_eq!(out_perm.stats.status, SolveStatus::Optimal);
    assert_eq!(out_perm.stats.primal_bound, Some(-8.0));
    assert_eq!(out_perm.stats.dual_bound, Some(-8.0));
    assert!(
        out_perm
            .solution
            .as_ref()
            .is_some_and(|s| verify_original_solution(&perm, &s.values).is_some())
    );
}
