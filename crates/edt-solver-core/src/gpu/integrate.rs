//! Deterministic pre-search GPU primal epoch and incumbent merge helpers for [`crate::solve`].

use crate::budget::{Budget, Timer};
use crate::gpu::{GpuBackend, GpuPrimalConfig, GpuPrimalReport, run_batched_primal_search};
use crate::index::NodeId;
use crate::lp::{LpProblem, ScaledLpModel};
use crate::presolve::{PresolveMap, PresolveOutput};
use crate::problem::{MipProblem, ObjSense};
use crate::profiler::{ComponentProfile, ProfileComponent, ProfileMark, merge_profile_maps};
use crate::reformulate::lattice::{detect_exact_obj_lattice, obj_gap_closed_for_model, to_min_val};
use crate::solve::Solution;
use crate::stats::{SolveStatus, SubsystemTelemetry, TraceEvent};
use crate::trace_log::TraceLog;
use crate::types::VerifiedOutcome;
use std::collections::BTreeMap;

/// Result returned by [`run_gpu_primal_epoch`] for pre-search solver integration.
#[derive(Debug, Clone)]
pub struct GpuPrimalResult {
    pub report: GpuPrimalReport,
    pub best_solution: Option<Solution>,
}

/// Runs a deterministic fixed-work pre-search batched primal epoch on the presolved model.
///
/// Uses `128` stratified trajectories for `128` steps on Metal GPU (or deterministic CPU fallback
/// when built without `--features gpu`) and verifies every returned incumbent strictly against
/// `orig_problem`.
#[must_use]
pub fn run_gpu_primal_epoch(
    orig_problem: &MipProblem,
    reduced: &MipProblem,
    map: &PresolveMap,
    seed: u64,
) -> GpuPrimalResult {
    let lp = LpProblem::from_mip(reduced, None, None);
    let scaled = ScaledLpModel::from_lp(&lp);
    let cfg = GpuPrimalConfig {
        trajectories: 128,
        steps: 128,
        seed,
        backend: GpuBackend::Auto,
    };
    let out = run_batched_primal_search(orig_problem, reduced, map, scaled, None, cfg);
    let best_solution = out
        .best_solution
        .map(|(obj_value, values)| Solution { obj_value, values });
    GpuPrimalResult {
        report: out.report,
        best_solution,
    }
}

/// Internal pre-search state passed across B&B when `--gpu` is enabled.
pub(crate) enum GpuPreSearch {
    EarlyOptimal {
        outcome: VerifiedOutcome,
        heuristics_s: f64,
        heuristics_work: u64,
    },
    Carry {
        sol: Option<Solution>,
        heuristics_s: f64,
        heuristics_work: u64,
        elapsed_s: f64,
    },
}

/// Runs the pre-search GPU primal epoch if enabled and within budget, checking whether the
/// verified incumbent already closes the gap against `fallback_dual`.
pub(crate) fn run_gpu_pre_search(
    problem: &MipProblem,
    pre: &PresolveOutput,
    seed: u64,
    budget: Budget,
    solve_timer: Timer,
    fallback_dual: Option<f64>,
    trace: &mut TraceLog<'_>,
) -> GpuPreSearch {
    if budget.is_time_exceeded() || pre.reduced.num_vars() == 0 {
        return GpuPreSearch::Carry {
            sol: None,
            heuristics_s: 0.0,
            heuristics_work: 0,
            elapsed_s: 0.0,
        };
    }
    let mark = ProfileMark::start();
    let res = run_gpu_primal_epoch(problem, &pre.reduced, &pre.map, seed);
    let (heuristics_s, heuristics_work) = mark.elapsed();
    let elapsed_s = solve_timer.elapsed_s();

    if let Some(ref sol) = res.best_solution
        && let Some(d) = fallback_dual
        && obj_gap_closed_for_model(
            to_min_val(problem.obj_sense, sol.obj_value),
            to_min_val(problem.obj_sense, d),
            detect_exact_obj_lattice(&pre.reduced),
            to_min_val(problem.obj_sense, pre.reduced.obj_offset),
        )
    {
        trace.push(TraceEvent::Incumbent {
            node: NodeId(0),
            primal_bound: sol.obj_value,
            elapsed_s,
            work_units: crate::work::current(),
            source: Some("gpu:pre_search".into()),
        });
        let outcome = VerifiedOutcome::new(
            problem.obj_sense,
            SolveStatus::Optimal,
            Some(sol.obj_value),
            Some(d),
            res.best_solution,
        );
        return GpuPreSearch::EarlyOptimal {
            outcome,
            heuristics_s,
            heuristics_work,
        };
    }

    GpuPreSearch::Carry {
        sol: res.best_solution,
        heuristics_s,
        heuristics_work,
        elapsed_s,
    }
}

/// Applies carried GPU timing, trace incumbent, and outcome merge after B&B finalization.
pub(crate) fn apply_gpu_post_search(
    problem: &MipProblem,
    outcome: VerifiedOutcome,
    carried: Option<GpuPreSearch>,
    heuristics_s: &mut f64,
    telemetry: &mut SubsystemTelemetry,
    trace: &mut Vec<TraceEvent>,
) -> VerifiedOutcome {
    let Some(GpuPreSearch::Carry {
        sol,
        heuristics_s: gpu_s,
        heuristics_work,
        elapsed_s,
    }) = carried
    else {
        return outcome;
    };
    *heuristics_s += gpu_s;
    if gpu_s > 0.0 || heuristics_work > 0 {
        let mut gpu_prof = BTreeMap::new();
        gpu_prof.insert(
            ProfileComponent::Heuristics.as_str().to_string(),
            ComponentProfile {
                calls: 1,
                time_s: gpu_s,
                work_units: heuristics_work,
            },
        );
        merge_profile_maps(&mut telemetry.profiler, &gpu_prof);
    }
    if let Some(ref s) = sol {
        trace.insert(
            1.min(trace.len()),
            TraceEvent::Incumbent {
                node: NodeId(0),
                primal_bound: s.obj_value,
                elapsed_s,
                work_units: crate::work::current(),
                source: Some("gpu:post_search".into()),
            },
        );
    }
    merge_gpu_incumbent(problem, outcome, sol)
}

/// Merges a pre-search verified GPU incumbent into a finalized [`VerifiedOutcome`],
/// substituting a strictly better verified primal solution and promoting limit-terminated
/// solves to [`SolveStatus::Optimal`] when the primal-dual gap is closed.
#[must_use]
pub fn merge_gpu_incumbent(
    problem: &MipProblem,
    outcome: VerifiedOutcome,
    gpu_sol: Option<Solution>,
) -> VerifiedOutcome {
    let Some(gpu_sol) = gpu_sol else {
        return outcome;
    };
    let mut status = outcome.status();
    if matches!(status, SolveStatus::Infeasible | SolveStatus::Unbounded) {
        return outcome;
    }
    let (dual, existing_primal, existing_sol) = (
        outcome.dual_bound(),
        outcome.primal_bound(),
        outcome.into_solution(),
    );
    let gpu_wins = existing_primal.is_none_or(|p| match problem.obj_sense {
        ObjSense::Minimize => gpu_sol.obj_value < p - 1e-9,
        ObjSense::Maximize => gpu_sol.obj_value > p + 1e-9,
    });
    if !gpu_wins {
        return VerifiedOutcome::new(
            problem.obj_sense,
            status,
            existing_primal,
            dual,
            existing_sol,
        );
    }
    let new_primal = gpu_sol.obj_value;
    if matches!(
        status,
        SolveStatus::TimeLimit
            | SolveStatus::NodeLimit
            | SolveStatus::IterationLimit
            | SolveStatus::WorkLimit
            | SolveStatus::Interrupted
            | SolveStatus::Unknown
    ) && dual.is_some_and(|d| {
        obj_gap_closed_for_model(
            to_min_val(problem.obj_sense, new_primal),
            to_min_val(problem.obj_sense, d),
            detect_exact_obj_lattice(problem),
            to_min_val(problem.obj_sense, problem.obj_offset),
        )
    }) {
        status = SolveStatus::Optimal;
    }
    VerifiedOutcome::new(
        problem.obj_sense,
        status,
        Some(new_primal),
        dual,
        Some(gpu_sol),
    )
}
