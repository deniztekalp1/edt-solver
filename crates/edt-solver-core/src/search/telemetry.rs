//! Exclusive phase timing and heuristic telemetry tracking for B&B search.

use crate::budget::{Budget, Timer};
use crate::index::NodeId;
use crate::lp::DualSimplexSolver;
use crate::problem::MipProblem;
use crate::profiler::{ComponentProfiler, ProfileComponent, ProfileMark};
use crate::search::SearchOutput;
use crate::stats::{SolveStatus, SubsystemTelemetry, TraceEvent};
use crate::toggles::Component;

/// Accumulates exclusive per-phase timings and subsystem counters across B&B execution.
#[derive(Debug, Clone)]
pub(crate) struct SearchMetrics {
    pub(crate) total_timer: Timer,
    pub(crate) lp_iters: u64,
    pub(crate) cuts_applied: u64,
    pub(crate) root_lp_s: f64,
    pub(crate) cuts_s: f64,
    pub(crate) heuristics_s: f64,
    pub(crate) telemetry: SubsystemTelemetry,
    pub(crate) profiler: ComponentProfiler,
}

impl SearchMetrics {
    pub(crate) fn start() -> Self {
        Self {
            total_timer: Timer::start(),
            lp_iters: 0,
            cuts_applied: 0,
            root_lp_s: 0.0,
            cuts_s: 0.0,
            heuristics_s: 0.0,
            telemetry: SubsystemTelemetry::default(),
            profiler: ComponentProfiler::default(),
        }
    }

    /// Drains accumulated LP telemetry from `solver` into this search run's telemetry.
    pub(crate) fn drain_lp(&mut self, solver: &mut DualSimplexSolver) {
        self.telemetry.lp.merge(&solver.take_telemetry());
    }

    /// Computes exclusive search-loop time (total search wall time minus root LP, cuts, heuristics).
    pub(crate) fn exclusive_search_s(&self) -> f64 {
        (self.total_timer.elapsed_s() - self.root_lp_s - self.cuts_s - self.heuristics_s).max(0.0)
    }

    /// Builds a [`SearchOutput`] with strictly exclusive phase timings and populated profiler map.
    pub(crate) fn finish(
        mut self,
        status: SolveStatus,
        primal_bound: Option<f64>,
        dual_bound: Option<f64>,
        solution: Option<Vec<f64>>,
        nodes: u64,
        trace_events: &[TraceEvent],
    ) -> SearchOutput {
        let search_s = self.exclusive_search_s();
        self.telemetry.profiler = self.profiler.to_map();
        if self.telemetry.search.time_to_first_feasible_s.is_none() {
            self.telemetry.search.time_to_first_feasible_s =
                trace_events.iter().find_map(|ev| match *ev {
                    TraceEvent::Incumbent { elapsed_s, .. } => Some(elapsed_s),
                    _ => None,
                });
        }
        SearchOutput {
            status,
            primal_bound,
            dual_bound,
            solution,
            nodes,
            lp_iters: self.lp_iters,
            cuts_applied: self.cuts_applied,
            root_lp_s: self.root_lp_s,
            cuts_s: self.cuts_s,
            heuristics_s: self.heuristics_s,
            search_s,
            trace: Vec::new(),
            telemetry: self.telemetry,
            replay_trace: None,
        }
    }

    /// Records the outcome of a single timed heuristic invocation and admits any improving incumbent.
    pub(crate) fn record_heur<F>(
        &mut self,
        comp: Component,
        result: Option<(f64, Vec<f64>)>,
        dt: f64,
        accept: F,
    ) -> bool
    where
        F: FnOnce(Vec<f64>) -> bool,
    {
        self.heuristics_s += dt;
        let (found, improved) = match result {
            Some((_obj, sol)) => (true, accept(sol)),
            None => (false, false),
        };
        self.telemetry
            .record_heuristic(comp.as_str(), found, improved, dt);
        improved
    }
}

/// Runs a toggle-gated heuristic, recording its exclusive time and effectiveness counters.
pub(crate) fn run_timed_heuristic<R, A>(
    comp: Component,
    enabled: bool,
    metrics: &mut SearchMetrics,
    run: R,
    accept: A,
) -> bool
where
    R: FnOnce(&mut u64) -> Option<(f64, Vec<f64>)>,
    A: FnOnce(Vec<f64>) -> bool,
{
    if !enabled {
        return false;
    }
    let mark = ProfileMark::start();
    let res = run(&mut metrics.lp_iters);
    let (dt, dw) = mark.elapsed();
    metrics
        .profiler
        .record_raw(ProfileComponent::Heuristics, 1, dt, dw);
    metrics.record_heur(comp, res, dt, accept)
}

/// Convenience helper for admitting an incumbent inside a `run_timed_heuristic` callback.
#[allow(dead_code)]
pub(crate) fn accept_with_budget<F>(
    orig_problem: &MipProblem,
    node_id: NodeId,
    budget: Budget,
    sol: Vec<f64>,
    try_fn: F,
) -> bool
where
    F: FnOnce(&MipProblem, Vec<f64>, NodeId, Budget) -> bool,
{
    try_fn(orig_problem, sol, node_id, budget)
}
