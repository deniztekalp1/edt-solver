//! Solve output assembly and telemetry aggregation helpers for `solve`.

use crate::budget::Timer;
use crate::presolve::PresolveOutput;
use crate::problem::{MipProblem, RowSense};
use crate::profiler::{ComponentProfiler, ProfileComponent, ProfileMark, merge_profile_maps};
use crate::replay_trace::ReplayTrace;
use crate::search::SearchOutput;
use crate::solve::{SolveConfig, SolveOutput};
use crate::stats::{
    MatrixDimensions, PhaseTimings, SolveStats, SubsystemTelemetry, TraceEvent,
    compute_primal_dual_integral, compute_primal_dual_work_integral,
};
use crate::trace_log::TraceLog;
use crate::types::VerifiedOutcome;

pub(super) struct FinishMetrics {
    pub(super) nodes: u64,
    pub(super) lp_iters: u64,
    pub(super) cuts_applied: u64,
    pub(super) phases: PhaseTimings,
    pub(super) telemetry: SubsystemTelemetry,
    pub(super) replay_trace: Option<ReplayTrace>,
}

impl FinishMetrics {
    pub(super) fn presolve_only(
        presolve_s: f64,
        heuristics_s: f64,
        telemetry: SubsystemTelemetry,
        replay_trace: Option<ReplayTrace>,
    ) -> Self {
        Self {
            nodes: 0,
            lp_iters: 0,
            cuts_applied: 0,
            phases: PhaseTimings {
                presolve_s,
                heuristics_s,
                ..PhaseTimings::default()
            },
            telemetry,
            replay_trace,
        }
    }
}

fn count_active_rows_nnz(problem: &MipProblem) -> (usize, usize) {
    problem
        .rows
        .iter()
        .filter(|r| r.sense != RowSense::Free)
        .fold((0, 0), |(rows, nnz), r| (rows + 1, nnz + r.cols.len()))
}

pub(super) fn build_pre_telemetry(
    problem: &MipProblem,
    pre: &PresolveOutput,
    presolve_mark: ProfileMark,
) -> (SubsystemTelemetry, f64) {
    let (presolve_s, presolve_work) = presolve_mark.elapsed();
    let mut prof = ComponentProfiler::default();
    prof.record_raw(ProfileComponent::Presolve, 1, presolve_s, presolve_work);
    let (orig_rows, orig_nnz) = count_active_rows_nnz(problem);
    let (presolved_rows, presolved_nnz) = count_active_rows_nnz(&pre.reduced);
    let tel = SubsystemTelemetry {
        matrix: MatrixDimensions {
            orig_rows,
            orig_cols: problem.num_vars(),
            orig_nnz,
            presolved_rows,
            presolved_cols: pre.reduced.num_vars(),
            presolved_nnz,
        },
        presolve_fixed_vars: pre.stats.vars_fixed as u64,
        presolve_removed_rows: pre.stats.rows_removed as u64,
        presolve_substitutions: pre.stats.vars_substituted as u64,
        presolve_passes: pre.stats.passes.clone(),
        profiler: prof.to_map(),
        ..SubsystemTelemetry::default()
    };
    (tel, presolve_s)
}

pub(super) fn build_search_finish_metrics(
    out: &SearchOutput,
    presolve_s: f64,
    pre_telemetry: &SubsystemTelemetry,
) -> FinishMetrics {
    let mut telemetry = out.telemetry.clone();
    telemetry.matrix = pre_telemetry.matrix.clone();
    telemetry.presolve_fixed_vars = pre_telemetry.presolve_fixed_vars;
    telemetry.presolve_removed_rows = pre_telemetry.presolve_removed_rows;
    telemetry.presolve_substitutions = pre_telemetry.presolve_substitutions;
    telemetry.presolve_passes = pre_telemetry.presolve_passes.clone();
    merge_profile_maps(&mut telemetry.profiler, &pre_telemetry.profiler);
    FinishMetrics {
        nodes: out.nodes,
        lp_iters: out.lp_iters,
        cuts_applied: out.cuts_applied,
        phases: PhaseTimings {
            parse_s: 0.0,
            presolve_s,
            root_lp_s: out.root_lp_s,
            cuts_s: out.cuts_s,
            heuristics_s: out.heuristics_s,
            search_s: out.search_s,
        },
        telemetry,
        replay_trace: out.replay_trace.clone(),
    }
}

pub(super) fn finish_output(
    problem: &MipProblem,
    config: &SolveConfig,
    outcome: VerifiedOutcome,
    metrics: FinishMetrics,
    work_units: u64,
    timer: Timer,
    mut trace: TraceLog<'_>,
) -> SolveOutput {
    let elapsed = timer.elapsed_s();
    let status = outcome.status();
    let primal_bound = outcome.primal_bound();
    let dual_bound = outcome.dual_bound();
    let solution = outcome.into_solution();
    let gap_pct = match (primal_bound, dual_bound) {
        (Some(p), Some(d)) => {
            let denom = p.abs().max(d.abs()).max(1e-10);
            Some(((p - d).abs() / denom) * 100.0)
        }
        _ => None,
    };

    trace.set_lattice_unscale(None);
    trace.push(TraceEvent::Finish {
        status,
        primal_bound,
        dual_bound,
        elapsed_s: elapsed,
        work_units,
    });
    let trace_events = trace.into_events();
    let primal_dual_integral = compute_primal_dual_integral(&trace_events);
    let primal_dual_work_integral = compute_primal_dual_work_integral(&trace_events);

    SolveOutput {
        stats: SolveStats {
            solver: "edt-solver".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            instance: problem.name.clone(),
            sense: problem.obj_sense,
            status,
            primal_bound,
            dual_bound,
            gap_pct,
            primal_dual_integral,
            primal_dual_work_integral,
            nodes: metrics.nodes,
            lp_iters: metrics.lp_iters,
            work_units,
            cuts_applied: metrics.cuts_applied,
            wall_time_s: elapsed,
            seed: config.seed,
            threads: config.threads,
            phases: metrics.phases,
            telemetry: metrics.telemetry,
        },
        solution,
        trace: trace_events,
        replay_trace: metrics.replay_trace,
    }
}
