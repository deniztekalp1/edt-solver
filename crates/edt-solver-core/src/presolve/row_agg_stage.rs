//! Presolve pipeline stage for multi-layer exact row aggregation and bounded cleanup.

use crate::budget::{Budget, Timer};
use crate::paranoia::DebugSolution;
use crate::presolve::postsolve::{PostsolveOp, PresolveMap};
use crate::presolve::row_agg::{
    RowAggModes, RowAggStep, aggregate_interchangeable_rows_with_modes,
};
use crate::presolve::state::infeasible_output;
use crate::presolve::{
    MAX_EXPORTED_BINARY_CONFLICTS, PresolveOutput, PresolveStats, PresolveStatus,
    presolve_mip_with_options, remap_binary_conflicts,
};
use crate::problem::MipProblem;
use crate::search::heuristics::verify_original_solution;
use crate::toggles::{Component, SolverToggles};

fn update_debug_sol_after_row_agg(
    problem: &MipProblem,
    dbg: &mut DebugSolution,
    old_map: &PresolveMap,
    step: &RowAggStep,
    new_map: &PresolveMap,
) {
    for op in &step.map.postsolve_ops {
        let PostsolveOp::RowAggregation(agg) = op else {
            continue;
        };
        for opt in 0..agg.num_options {
            let mut sum = 0.0_f64;
            for r in 0..agg.num_rows {
                let orig_col = old_map.reduced_to_orig[agg.col(r, opt)];
                sum += dbg.values.get(orig_col).copied().unwrap_or(0.0);
            }
            if (sum - sum.round()).abs() <= 1e-6 {
                sum = sum.round();
            }
            let rep_orig = old_map.reduced_to_orig[agg.col(0, opt)];
            if let Some(slot) = dbg.values.get_mut(rep_orig) {
                *slot = sum;
            }
            for r in 1..agg.num_rows {
                let drop_orig = old_map.reduced_to_orig[agg.col(r, opt)];
                if let Some(slot) = dbg.values.get_mut(drop_orig) {
                    *slot = 0.0;
                }
            }
        }
    }

    let x_red: Vec<f64> = new_map
        .reduced_to_orig
        .iter()
        .map(|&orig_j| dbg.values.get(orig_j).copied().unwrap_or(0.0))
        .collect();
    let unmapped = new_map.try_unmap_solution(&x_red);
    #[cfg(feature = "paranoia")]
    {
        let prev_min_obj = dbg.min_obj(problem);
        let red_verified = verify_original_solution(&step.reduced, &x_red);
        assert!(
            red_verified.is_some(),
            "PARANOIA: row_aggregation witness violated reduced problem"
        );
        assert!(
            unmapped.is_ok(),
            "PARANOIA: row_aggregation try_unmap_solution failed: {unmapped:?}"
        );
        if let Ok(ref orig_vals) = unmapped {
            let orig_obj = verify_original_solution(problem, orig_vals);
            assert!(
                orig_obj.is_some(),
                "PARANOIA: row_aggregation unmapped witness infeasible on original problem"
            );
            if let (Some(o_obj), Some(r_obj)) = (orig_obj, red_verified) {
                let sc = 1.0_f64.max(o_obj.abs()).max(r_obj.abs());
                assert!(
                    (o_obj - r_obj).abs() <= dbg.tol * sc,
                    "PARANOIA: row_aggregation obj mismatch orig={o_obj} vs reduced={r_obj}"
                );
                let cur_min = match problem.obj_sense {
                    crate::problem::ObjSense::Minimize => o_obj,
                    crate::problem::ObjSense::Maximize => -o_obj,
                };
                let obj_sc = 1.0_f64.max(prev_min_obj.abs()).max(cur_min.abs());
                assert!(
                    cur_min <= prev_min_obj + dbg.tol * obj_sc,
                    "PARANOIA: row_aggregation worsened debug witness min_obj: {cur_min} > {prev_min_obj}"
                );
            }
        }
    }
    #[cfg(not(feature = "paranoia"))]
    let _ = problem;

    if let Ok(orig_vals) = unmapped {
        dbg.set_orig_values(orig_vals);
    }
}

fn record_row_agg_pass(stats: &mut PresolveStats, step: Option<&RowAggStep>, elapsed_s: f64) {
    let entry = stats
        .passes
        .entry("row_aggregation".to_string())
        .or_default();
    entry.calls += 1;
    entry.time_s += elapsed_s;
    if let Some(s) = step {
        entry.vars_substituted += s.cols_removed as u64;
        entry.rows_removed += s.rows_removed as u64;
        entry.nnz_delta += s.nnz_delta;
        stats.vars_substituted += s.cols_removed;
        stats.rows_removed += s.rows_removed;
    }
}

fn merge_presolve_stats(dst: &mut PresolveStats, src: &PresolveStats) {
    dst.rounds += src.rounds;
    dst.bounds_tightened += src.bounds_tightened;
    dst.coeffs_tightened += src.coeffs_tightened;
    dst.vars_fixed += src.vars_fixed;
    dst.vars_substituted += src.vars_substituted;
    dst.rows_removed += src.rows_removed;
    dst.probing_fixings += src.probing_fixings;
    for (name, p) in &src.passes {
        let e = dst.passes.entry(name.clone()).or_default();
        e.calls += p.calls;
        e.bounds_tightened += p.bounds_tightened;
        e.coeffs_tightened += p.coeffs_tightened;
        e.vars_substituted += p.vars_substituted;
        e.rows_removed += p.rows_removed;
        e.nnz_delta += p.nnz_delta;
        e.time_s += p.time_s;
    }
}

fn apply_step_to_output(
    problem: &MipProblem,
    out: &mut PresolveOutput,
    step: RowAggStep,
    elapsed_s: f64,
) {
    record_row_agg_pass(&mut out.stats, Some(&step), elapsed_s);
    let old_map = out.map.clone();
    let new_map = old_map.compose(&step.map);
    if let Some(dbg) = out.debug_sol.as_mut() {
        update_debug_sol_after_row_agg(problem, dbg, &old_map, &step, &new_map);
    }
    let mut old_to_new = vec![None; step.map.orig_num_vars];
    for (new_j, &old_j) in step.map.reduced_to_orig.iter().enumerate() {
        old_to_new[old_j] = Some(new_j);
    }
    out.binary_conflicts = remap_binary_conflicts(
        [out.binary_conflicts.as_slice(), &[], &[]],
        &old_to_new,
        &step.reduced.vars,
        &new_map.reduced_to_orig,
        out.debug_sol.as_ref(),
    );
    out.reduced = step.reduced;
    out.map = new_map;
}

/// Runs up to 2 passes of exact interchangeable row aggregation after ordinary presolve,
/// followed by optional bounded ordinary presolve cleanup.
pub(super) fn apply_row_aggregation_stage(
    problem: &MipProblem,
    mut out: PresolveOutput,
    budget: Budget,
    toggles: &SolverToggles,
) -> PresolveOutput {
    let modes = RowAggModes {
        exact_one: toggles.is_enabled(Component::RowAggregation),
        at_most_one: toggles.is_enabled(Component::RowAggregationOptional),
    };
    let t1 = Timer::start();
    let Some(step1) = aggregate_interchangeable_rows_with_modes(&out.reduced, modes, budget) else {
        record_row_agg_pass(&mut out.stats, None, t1.elapsed_s());
        return out;
    };
    let cleanup_enabled = toggles.is_enabled(Component::RowAggregationCleanup);
    let pre_fallback = cleanup_enabled.then(|| out.clone());
    apply_step_to_output(problem, &mut out, step1, t1.elapsed_s());

    if !budget.is_time_exceeded() {
        let t2 = Timer::start();
        let step2 = aggregate_interchangeable_rows_with_modes(&out.reduced, modes, budget);
        let dt2 = t2.elapsed_s();
        if let Some(s2) = step2 {
            apply_step_to_output(problem, &mut out, s2, dt2);
        } else {
            record_row_agg_pass(&mut out.stats, None, dt2);
        }
    }

    if !cleanup_enabled || budget.is_time_exceeded() {
        return out;
    }

    run_post_aggregation_cleanup(problem, out, pre_fallback, budget, toggles)
}

fn finish_cleanup_solved(
    problem: &MipProblem,
    mut out: PresolveOutput,
    cleanup: PresolveOutput,
    pre_fallback: Option<PresolveOutput>,
) -> PresolveOutput {
    let composed_map = out.map.compose(&cleanup.map);
    let expected_obj = cleanup.reduced.obj_offset;
    let verified_orig = composed_map.try_unmap_solution(&[]).ok().filter(|vals| {
        verify_original_solution(problem, vals).is_some_and(|orig_obj| {
            let sc = 1.0_f64.max(orig_obj.abs()).max(expected_obj.abs());
            expected_obj.is_finite() && (orig_obj - expected_obj).abs() <= 1e-6 * sc
        })
    });
    let Some(orig_vals) = verified_orig else {
        return pre_fallback.unwrap_or(out);
    };
    merge_presolve_stats(&mut out.stats, &cleanup.stats);
    #[cfg(feature = "paranoia")]
    if let Some(dbg) = out.debug_sol.as_ref() {
        let prev_min = dbg.min_obj(problem);
        let solved_obj = problem.eval_obj(&orig_vals);
        let cur_min = match problem.obj_sense {
            crate::problem::ObjSense::Minimize => solved_obj,
            crate::problem::ObjSense::Maximize => -solved_obj,
        };
        let sc = 1.0_f64.max(prev_min.abs()).max(cur_min.abs());
        assert!(
            cur_min <= prev_min + dbg.tol * sc,
            "PARANOIA: row_agg cleanup solved witness worse than debug_sol: {cur_min} > {prev_min}"
        );
    }
    let debug_sol = out.debug_sol.map(|d| d.with_orig_values(orig_vals.clone()));
    PresolveOutput {
        status: PresolveStatus::Solved,
        reduced: cleanup.reduced,
        map: composed_map,
        stats: out.stats,
        fixed_solution: Some(orig_vals),
        orig_lb: out.orig_lb,
        orig_ub: out.orig_ub,
        binary_conflicts: Vec::new(),
        debug_sol,
    }
}

fn finish_cleanup_reduced(
    problem: &MipProblem,
    mut out: PresolveOutput,
    cleanup: PresolveOutput,
) -> PresolveOutput {
    let composed_map = out.map.compose(&cleanup.map);
    merge_presolve_stats(&mut out.stats, &cleanup.stats);
    if let (Some(dbg), Some(clean_dbg)) = (out.debug_sol.as_mut(), cleanup.debug_sol.as_ref()) {
        for &mid_j in &cleanup.map.reduced_to_orig {
            let orig_j = out.map.reduced_to_orig[mid_j];
            if let Some(&v) = clean_dbg.values.get(mid_j)
                && let Some(slot) = dbg.values.get_mut(orig_j)
            {
                *slot = v;
            }
        }
        let x_red: Vec<f64> = composed_map
            .reduced_to_orig
            .iter()
            .map(|&orig_j| dbg.values.get(orig_j).copied().unwrap_or(0.0))
            .collect();
        let unmapped = composed_map.try_unmap_solution(&x_red);
        #[cfg(feature = "paranoia")]
        {
            assert!(
                unmapped.is_ok(),
                "PARANOIA: row_agg cleanup try_unmap_solution failed: {unmapped:?}"
            );
            if let Ok(ref orig_vals) = unmapped {
                assert!(
                    verify_original_solution(problem, orig_vals).is_some(),
                    "PARANOIA: row_agg cleanup unmapped witness infeasible"
                );
            }
        }
        #[cfg(not(feature = "paranoia"))]
        let _ = problem;
        if let Ok(orig_vals) = unmapped {
            dbg.set_orig_values(orig_vals);
        }
    }

    let mut mid_to_clean = vec![None; cleanup.map.orig_num_vars];
    for (clean_j, &mid_j) in cleanup.map.reduced_to_orig.iter().enumerate() {
        mid_to_clean[mid_j] = Some(clean_j);
    }
    let mut merged_conflicts = remap_binary_conflicts(
        [out.binary_conflicts.as_slice(), &[], &[]],
        &mid_to_clean,
        &cleanup.reduced.vars,
        &composed_map.reduced_to_orig,
        out.debug_sol.as_ref(),
    );
    merged_conflicts.extend(cleanup.binary_conflicts);
    merged_conflicts.sort_unstable();
    merged_conflicts.dedup();
    merged_conflicts.truncate(MAX_EXPORTED_BINARY_CONFLICTS);

    PresolveOutput {
        status: PresolveStatus::Reduced,
        reduced: cleanup.reduced,
        map: composed_map,
        stats: out.stats,
        fixed_solution: None,
        orig_lb: out.orig_lb,
        orig_ub: out.orig_ub,
        binary_conflicts: merged_conflicts,
        debug_sol: out.debug_sol,
    }
}

fn run_post_aggregation_cleanup(
    problem: &MipProblem,
    mut out: PresolveOutput,
    pre_fallback: Option<PresolveOutput>,
    budget: Budget,
    toggles: &SolverToggles,
) -> PresolveOutput {
    let mut cleanup_toggles = toggles.clone();
    cleanup_toggles.disable(Component::RowAggregation);
    cleanup_toggles.disable(Component::RowAggregationOptional);
    let cleanup_work = ((out.reduced.num_rows() + out.reduced.num_vars() + out.reduced.num_nnz())
        .max(1) as u64)
        .saturating_mul(64)
        .clamp(50_000, 5_000_000);
    let cleanup_budget = budget.sub_budget_with_work(f64::INFINITY, cleanup_work);
    let sub_dbg = out
        .debug_sol
        .as_ref()
        .map(|d| d.project(&out.map.reduced_to_orig));
    let cleanup = presolve_mip_with_options(
        &out.reduced,
        sub_dbg.as_ref(),
        cleanup_budget,
        &cleanup_toggles,
    );

    match cleanup.status {
        PresolveStatus::Infeasible => {
            merge_presolve_stats(&mut out.stats, &cleanup.stats);
            infeasible_output(problem, out.orig_lb, out.orig_ub, out.stats)
        }
        PresolveStatus::Solved => finish_cleanup_solved(problem, out, cleanup, pre_fallback),
        PresolveStatus::Reduced => finish_cleanup_reduced(problem, out, cleanup),
    }
}
