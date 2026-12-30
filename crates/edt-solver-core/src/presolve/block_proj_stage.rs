//! Presolve pipeline stage applying opt-in complete small-block projection and optional cleanup.

use crate::budget::{Budget, Timer};
use crate::paranoia::DebugSolution;
use crate::presolve::block_proj::{
    BlockProjOutcome, BlockProjStep, BlockProjectionCertData, project_small_blocks,
};
use crate::presolve::postsolve::PresolveMap;
use crate::presolve::row_agg_stage::{
    finish_cleanup_reduced, finish_cleanup_solved, merge_presolve_stats,
};
use crate::presolve::state::{infeasible_output, remap_binary_conflicts};
use crate::presolve::{PresolveOutput, PresolveStats, PresolveStatus, presolve_mip_with_options};
use crate::problem::MipProblem;
#[cfg(feature = "paranoia")]
use crate::search::heuristics::verify_original_solution;
use crate::toggles::{Component, SolverToggles};
use std::collections::BTreeMap;
use std::sync::Arc;

fn update_debug_sol_after_block_proj(
    problem: &MipProblem,
    dbg: &mut DebugSolution,
    old_map: &PresolveMap,
    step: &BlockProjStep,
    new_map: &PresolveMap,
) {
    let x_mid: Vec<f64> = old_map
        .reduced_to_orig
        .iter()
        .map(|&orig_j| dbg.values.get(orig_j).copied().unwrap_or(0.0))
        .collect();
    let x_red_opt = step.map.project_to_reduced(&x_mid);
    #[cfg(feature = "paranoia")]
    assert!(
        x_red_opt.is_some(),
        "PARANOIA: block_projection project_to_reduced failed on debug witness"
    );
    let Some(x_red) = x_red_opt else {
        return;
    };

    #[cfg(feature = "paranoia")]
    let prev_min_obj = dbg.min_obj(problem);

    for (red_j, &orig_j) in new_map.reduced_to_orig.iter().enumerate() {
        if let Some(slot) = dbg.values.get_mut(orig_j) {
            *slot = x_red[red_j];
        }
    }

    let unmapped = new_map.try_unmap_solution(&x_red);
    #[cfg(feature = "paranoia")]
    {
        let red_verified = verify_original_solution(&step.reduced, &x_red);
        assert!(
            red_verified.is_some(),
            "PARANOIA: block_projection witness violated reduced problem"
        );
        assert!(
            unmapped.is_ok(),
            "PARANOIA: block_projection try_unmap_solution failed: {unmapped:?}"
        );
        if let Ok(ref orig_vals) = unmapped {
            let orig_obj = verify_original_solution(problem, orig_vals);
            assert!(
                orig_obj.is_some(),
                "PARANOIA: block_projection unmapped witness infeasible on original problem"
            );
            if let (Some(o_obj), Some(r_obj)) = (orig_obj, red_verified) {
                let sc = 1.0_f64.max(o_obj.abs()).max(r_obj.abs());
                assert!(
                    (o_obj - r_obj).abs() <= dbg.tol * sc,
                    "PARANOIA: block_projection obj mismatch orig={o_obj} vs reduced={r_obj}"
                );
                let cur_min = match problem.obj_sense {
                    crate::problem::ObjSense::Minimize => o_obj,
                    crate::problem::ObjSense::Maximize => -o_obj,
                };
                let obj_sc = 1.0_f64.max(prev_min_obj.abs()).max(cur_min.abs());
                assert!(
                    cur_min <= prev_min_obj + dbg.tol * obj_sc,
                    "PARANOIA: block_projection worsened debug witness min_obj: {cur_min} > {prev_min_obj}"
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

fn record_block_proj_pass(stats: &mut PresolveStats, step: Option<&BlockProjStep>, elapsed_s: f64) {
    let entry = stats
        .passes
        .entry("block_projection".to_string())
        .or_default();
    entry.calls += 1;
    entry.time_s += elapsed_s;
    if let Some(s) = step {
        entry.vars_substituted += s.metrics.cols_removed as u64;
        entry.rows_removed += s.metrics.rows_removed as u64;
        entry.nnz_delta += s.metrics.nnz_delta;
        stats.vars_substituted += s.metrics.cols_removed;
        stats.rows_removed += s.metrics.rows_removed;
    }
}

fn remap_cert_after_cleanup(
    cert: &BlockProjectionCertData,
    pre_cleanup: &MipProblem,
    post_cleanup: &MipProblem,
) -> BlockProjectionCertData {
    let same_len_and_names = pre_cleanup.num_rows() == post_cleanup.num_rows()
        && pre_cleanup
            .rows
            .iter()
            .zip(post_cleanup.rows.iter())
            .all(|(a, b)| a.name == b.name);
    let reduced_to_pre_proj_row = if same_len_and_names {
        cert.reduced_to_pre_proj_row.clone()
    } else {
        let mut by_name: BTreeMap<&str, Option<usize>> = BTreeMap::new();
        for (red_r, row) in pre_cleanup.rows.iter().enumerate() {
            let target = cert.reduced_to_pre_proj_row.get(red_r).copied().flatten();
            by_name
                .entry(row.name.as_str())
                .and_modify(|slot| *slot = None)
                .or_insert(target);
        }
        post_cleanup
            .rows
            .iter()
            .map(|r| by_name.get(r.name.as_str()).copied().flatten())
            .collect()
    };
    BlockProjectionCertData {
        pre_proj_problem: cert.pre_proj_problem.clone(),
        complete_blocks: cert.complete_blocks.clone(),
        reduced_to_pre_proj_row,
        obj_scale: cert.obj_scale,
    }
}

pub(super) fn apply_block_projection_stage(
    problem: &MipProblem,
    mut out: PresolveOutput,
    budget: Budget,
    toggles: &SolverToggles,
) -> PresolveOutput {
    if !toggles.is_enabled(Component::BlockProjection)
        || out.status != PresolveStatus::Reduced
        || budget.is_time_exceeded()
    {
        return out;
    }
    let cfg = toggles.block_projection_config();
    let t0 = Timer::start();
    let outcome = project_small_blocks(&out.reduced, &cfg, budget);
    let elapsed_s = t0.elapsed_s();

    let step = match outcome {
        BlockProjOutcome::Infeasible => {
            record_block_proj_pass(&mut out.stats, None, elapsed_s);
            return infeasible_output(problem, out.orig_lb, out.orig_ub, out.stats);
        }
        BlockProjOutcome::NoChange(_) => {
            record_block_proj_pass(&mut out.stats, None, elapsed_s);
            return out;
        }
        BlockProjOutcome::Projected(s) => *s,
    };

    let cleanup_enabled = toggles.is_enabled(Component::RowAggregationCleanup);
    let pre_fallback = cleanup_enabled.then(|| out.clone());
    record_block_proj_pass(&mut out.stats, Some(&step), elapsed_s);

    let old_map = out.map.clone();
    let new_map = old_map.compose(&step.map);
    if let Some(dbg) = out.debug_sol.as_mut() {
        update_debug_sol_after_block_proj(problem, dbg, &old_map, &step, &new_map);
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
    out.block_proj_cert = Some(Arc::new(step.cert_data));

    if !cleanup_enabled || budget.is_time_exceeded() {
        return out;
    }

    let mut cleanup_toggles = toggles.clone();
    cleanup_toggles.disable(Component::RowAggregation);
    cleanup_toggles.disable(Component::RowAggregationOptional);
    cleanup_toggles.disable(Component::BlockProjection);
    let cleanup_work = ((out.reduced.num_rows() + out.reduced.num_vars() + out.reduced.num_nnz())
        .max(1) as u64)
        .saturating_mul(64)
        .clamp(50_000, 5_000_000);
    let cleanup_budget = budget.sub_budget_with_work(f64::INFINITY, cleanup_work);
    let sub_dbg = out
        .debug_sol
        .as_ref()
        .map(|d| d.project(&out.map.reduced_to_orig));
    let pre_cleanup_reduced = out.reduced.clone();
    let saved_cert = out.block_proj_cert.clone();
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
        PresolveStatus::Reduced => {
            let mut cleaned = finish_cleanup_reduced(problem, out, cleanup);
            cleaned.block_proj_cert = saved_cert.map(|cert| {
                Arc::new(remap_cert_after_cleanup(
                    &cert,
                    &pre_cleanup_reduced,
                    &cleaned.reduced,
                ))
            });
            cleaned
        }
    }
}
