//! Exclusive phase timing and heuristic telemetry tracking for B&B search.

use crate::budget::{Budget, Timer};
use crate::index::NodeId;
use crate::lp::DualSimplexSolver;
use crate::problem::{MipProblem, ObjSense};
use crate::profiler::{ComponentProfiler, ProfileComponent, ProfileMark};
use crate::search::SearchOutput;
use crate::search::heur_outcome::SubMipOutcome;
use crate::search::heuristics::verify_original_solution;
use crate::search::types::to_min_obj;
use crate::stats::{
    HeurCallRecord, HeurOutcome, HeurPhase, SolveStatus, SubsystemTelemetry, TraceEvent,
};
use crate::toggles::Component;
use crate::trace_log::TraceLog;

#[derive(Debug, Clone)]
pub(in crate::search) struct VerifiedIncumbent {
    pub(in crate::search) min_obj: f64,
    pub(in crate::search) orig_obj: f64,
    pub(in crate::search) orig_sol: Vec<f64>,
}

#[derive(Default)]
pub(in crate::search) struct IncumbentTracker {
    cutoff_min_obj: Option<f64>,
    verified: Option<VerifiedIncumbent>,
}

impl IncumbentTracker {
    pub(in crate::search) fn with_cutoff(sense: ObjSense, cutoff_orig: Option<f64>) -> Self {
        let cutoff_min_obj = cutoff_orig
            .filter(|v| v.is_finite())
            .map(|v| to_min_obj(sense, v));
        Self {
            cutoff_min_obj,
            verified: None,
        }
    }

    #[inline]
    pub(in crate::search) fn min_obj(&self) -> Option<f64> {
        self.verified
            .as_ref()
            .map(|v| v.min_obj)
            .or(self.cutoff_min_obj)
    }

    #[inline]
    pub(in crate::search) fn verified_min_obj(&self) -> Option<f64> {
        self.verified.as_ref().map(|v| v.min_obj)
    }

    #[inline]
    pub(in crate::search) fn orig_obj(&self) -> Option<f64> {
        self.verified.as_ref().map(|v| v.orig_obj)
    }

    #[inline]
    pub(in crate::search) fn orig_sol(&self) -> Option<&[f64]> {
        self.verified.as_ref().map(|v| v.orig_sol.as_slice())
    }

    #[inline]
    pub(in crate::search) fn clone_orig_sol(&self) -> Option<Vec<f64>> {
        self.orig_sol().map(<[f64]>::to_vec)
    }

    #[inline]
    pub(in crate::search) const fn has_verified_solution(&self) -> bool {
        self.verified.is_some()
    }

    #[inline]
    pub(in crate::search) const fn fathomed_status(&self) -> SolveStatus {
        if self.verified.is_some() {
            SolveStatus::Optimal
        } else {
            SolveStatus::Infeasible
        }
    }

    #[inline]
    pub(in crate::search) fn take_verified(&mut self) -> (Option<f64>, Option<Vec<f64>>) {
        match self.verified.take() {
            Some(v) => (Some(v.orig_obj), Some(v.orig_sol)),
            None => (None, None),
        }
    }

    pub(in crate::search) fn try_accept_obj(
        &mut self,
        orig_problem: &MipProblem,
        orig_vals: Vec<f64>,
        node_id: NodeId,
        source: &str,
        budget: Budget,
        trace: &mut TraceLog<'_>,
    ) -> Option<f64> {
        self.try_accept(orig_problem, orig_vals, node_id, source, budget, trace)
            .then(|| self.orig_obj())
            .flatten()
    }

    pub(in crate::search) fn try_accept(
        &mut self,
        orig_problem: &MipProblem,
        orig_vals: Vec<f64>,
        node_id: NodeId,
        source: &str,
        budget: Budget,
        trace: &mut TraceLog<'_>,
    ) -> bool {
        self.try_accept_opt_trace(
            orig_problem,
            orig_vals,
            node_id,
            source,
            budget,
            Some(trace),
        )
    }

    pub(in crate::search) fn try_accept_opt_trace(
        &mut self,
        orig_problem: &MipProblem,
        orig_vals: Vec<f64>,
        node_id: NodeId,
        source: &str,
        budget: Budget,
        trace: Option<&mut TraceLog<'_>>,
    ) -> bool {
        let Some(orig_obj) = verify_original_solution(orig_problem, &orig_vals) else {
            return false;
        };
        let min_obj = to_min_obj(orig_problem.obj_sense, orig_obj);
        let improved = self.min_obj().is_none_or(|best| min_obj < best - 1e-9);
        if improved {
            self.verified = Some(VerifiedIncumbent {
                min_obj,
                orig_obj,
                orig_sol: orig_vals,
            });
            if let Some(tr) = trace {
                tr.push(TraceEvent::Incumbent {
                    node: node_id,
                    primal_bound: orig_obj,
                    elapsed_s: budget.elapsed_secs(),
                    work_units: crate::work::current(),
                    source: Some(source.to_string()),
                });
            }
            return true;
        }
        false
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct HeurRecordCtx {
    pub(crate) phase: HeurPhase,
    pub(crate) primal_before: Option<f64>,
    pub(crate) dual_bound: Option<f64>,
    pub(crate) pruned_tree_weight: f64,
}

impl HeurRecordCtx {
    #[inline]
    pub(crate) const fn root(
        phase: HeurPhase,
        primal_before: Option<f64>,
        dual_bound: Option<f64>,
    ) -> Self {
        Self {
            phase,
            primal_before,
            dual_bound,
            pruned_tree_weight: 0.0,
        }
    }

    #[inline]
    pub(crate) const fn tree(
        primal_before: Option<f64>,
        dual_bound: Option<f64>,
        pruned_tree_weight: f64,
    ) -> Self {
        Self {
            phase: HeurPhase::Tree,
            primal_before,
            dual_bound,
            pruned_tree_weight,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RecordedHeurOutcome {
    pub(crate) improved: bool,
    pub(crate) outcome: HeurOutcome,
    pub(crate) fixing_rate_pct: Option<f64>,
}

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

    pub(crate) fn record_heur_outcome<F>(
        &mut self,
        comp: Component,
        ctx: HeurRecordCtx,
        cost: (u64, u64, u64, f64),
        sub: SubMipOutcome,
        accept: F,
    ) -> RecordedHeurOutcome
    where
        F: FnOnce(Vec<f64>) -> Option<f64>,
    {
        let (work_before, work_used, lp_iters_used, dt) = cost;
        self.heuristics_s += dt;
        let found_feasible = sub.solution.is_some();
        let (improved, primal_after) = match sub.solution {
            Some((_obj, sol)) => match accept(sol) {
                Some(new_orig) => (true, Some(new_orig)),
                None => (false, ctx.primal_before),
            },
            None => (false, ctx.primal_before),
        };
        let outcome = if improved {
            HeurOutcome::Improved
        } else {
            sub.outcome
        };
        let rec = HeurCallRecord {
            termination: sub.termination,
            phase: ctx.phase,
            component: comp.as_str().to_string(),
            work_before,
            work_used,
            lp_iters_used,
            fixing_rate_pct: sub.fixing_rate_pct,
            compact_vars: sub.compact_vars,
            compact_nnz: sub.compact_nnz,
            outcome,
            primal_before: ctx.primal_before,
            primal_after,
            dual_bound: ctx.dual_bound,
            pruned_tree_weight: ctx.pruned_tree_weight,
        };
        self.telemetry.record_heur_call(rec, found_feasible, dt);
        RecordedHeurOutcome {
            improved,
            outcome,
            fixing_rate_pct: sub.fixing_rate_pct,
        }
    }
}

pub(crate) fn run_recorded_heuristic<R, A>(
    comp: Component,
    enabled: bool,
    ctx: HeurRecordCtx,
    metrics: &mut SearchMetrics,
    run: R,
    accept: A,
) -> bool
where
    R: FnOnce(&mut u64) -> Option<(f64, Vec<f64>)>,
    A: FnOnce(Vec<f64>) -> Option<f64>,
{
    if !enabled {
        return false;
    }
    let work_before = crate::work::current();
    let lp_before = metrics.lp_iters;
    let mark = ProfileMark::start();
    let res = run(&mut metrics.lp_iters);
    let (dt, work_used) = mark.elapsed();
    let lp_iters_used = metrics.lp_iters.saturating_sub(lp_before);
    metrics
        .profiler
        .record_raw(ProfileComponent::Heuristics, 1, dt, work_used);
    let sub = match res {
        Some(sol) => SubMipOutcome::plain_feasible(sol),
        None => SubMipOutcome::skipped(HeurOutcome::NoSolution, None),
    };
    metrics
        .record_heur_outcome(
            comp,
            ctx,
            (work_before, work_used, lp_iters_used, dt),
            sub,
            accept,
        )
        .improved
}

pub(crate) fn run_recorded_submip_heuristic_outcome<R, A>(
    comp: Component,
    enabled: bool,
    ctx: HeurRecordCtx,
    metrics: &mut SearchMetrics,
    run: R,
    accept: A,
) -> RecordedHeurOutcome
where
    R: FnOnce(&mut u64) -> SubMipOutcome,
    A: FnOnce(Vec<f64>) -> Option<f64>,
{
    if !enabled {
        return RecordedHeurOutcome {
            improved: false,
            outcome: HeurOutcome::NoSolution,
            fixing_rate_pct: None,
        };
    }
    let work_before = crate::work::current();
    let lp_before = metrics.lp_iters;
    let mark = ProfileMark::start();
    let sub = run(&mut metrics.lp_iters);
    let (dt, work_used) = mark.elapsed();
    let lp_iters_used = metrics.lp_iters.saturating_sub(lp_before);
    metrics
        .profiler
        .record_raw(ProfileComponent::Heuristics, 1, dt, work_used);
    metrics.record_heur_outcome(
        comp,
        ctx,
        (work_before, work_used, lp_iters_used, dt),
        sub,
        accept,
    )
}

pub(crate) fn run_recorded_submip_heuristic<R, A>(
    comp: Component,
    enabled: bool,
    ctx: HeurRecordCtx,
    metrics: &mut SearchMetrics,
    run: R,
    accept: A,
) -> bool
where
    R: FnOnce(&mut u64) -> SubMipOutcome,
    A: FnOnce(Vec<f64>) -> Option<f64>,
{
    run_recorded_submip_heuristic_outcome(comp, enabled, ctx, metrics, run, accept).improved
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::{VarType, Variable};

    fn single_binary_problem(sense: ObjSense, obj: f64) -> MipProblem {
        MipProblem::new(
            "inc_tracker_test".into(),
            "obj".into(),
            sense,
            0.0,
            vec![Variable {
                name: "x0".into(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj,
            }],
            Vec::new(),
        )
    }

    #[test]
    fn cutoff_only_state_never_reports_verified_solution_or_optimal_status() {
        let mut tr = IncumbentTracker::with_cutoff(ObjSense::Maximize, Some(10.0));
        assert_eq!(tr.min_obj(), Some(-10.0));
        assert_eq!(tr.verified_min_obj(), None);
        assert_eq!(tr.orig_obj(), None);
        assert_eq!(tr.orig_sol(), None);
        assert_eq!(tr.clone_orig_sol(), None);
        assert!(!tr.has_verified_solution());
        assert_eq!(tr.fathomed_status(), SolveStatus::Infeasible);
        assert_eq!(tr.take_verified(), (None, None));
        assert_eq!(tr.min_obj(), Some(-10.0));
        assert_eq!(tr.verified_min_obj(), None);
    }

    #[test]
    fn verified_min_obj_ignores_unverified_cutoff() {
        let prob = single_binary_problem(ObjSense::Maximize, 15.0);
        let mut tr = IncumbentTracker::with_cutoff(ObjSense::Maximize, Some(10.0));
        let mut trace = TraceLog::default();
        let budget = Budget::unbounded();

        assert_eq!(tr.min_obj(), Some(-10.0));
        assert_eq!(tr.verified_min_obj(), None);

        assert!(tr.try_accept(
            &prob,
            vec![1.0],
            NodeId(0),
            "test:verified",
            budget,
            &mut trace,
        ));
        assert_eq!(tr.verified_min_obj(), Some(-15.0));
        assert_eq!(tr.min_obj(), Some(-15.0));

        let _ = tr.take_verified();
        assert_eq!(tr.verified_min_obj(), None);
        assert_eq!(tr.min_obj(), Some(-10.0));
    }

    #[test]
    fn verified_incumbent_requires_strictly_beating_cutoff_and_takes_atomically() {
        let prob = single_binary_problem(ObjSense::Minimize, -5.0);
        let mut tr = IncumbentTracker::with_cutoff(ObjSense::Minimize, Some(-2.0));
        let mut trace = TraceLog::default();
        let budget = Budget::unbounded();

        assert!(!tr.try_accept(
            &prob,
            vec![0.0],
            NodeId(0),
            "test:worse",
            budget,
            &mut trace
        ));
        assert!(!tr.has_verified_solution());
        assert_eq!(tr.fathomed_status(), SolveStatus::Infeasible);

        let accepted_obj = tr.try_accept_obj(
            &prob,
            vec![1.0],
            NodeId(0),
            "test:better",
            budget,
            &mut trace,
        );
        assert_eq!(accepted_obj, Some(-5.0));
        assert_eq!(tr.min_obj(), Some(-5.0));
        assert_eq!(tr.orig_obj(), Some(-5.0));
        assert_eq!(tr.orig_sol(), Some([1.0].as_slice()));
        assert_eq!(tr.clone_orig_sol(), Some(vec![1.0]));
        assert!(tr.has_verified_solution());
        assert_eq!(tr.fathomed_status(), SolveStatus::Optimal);

        let (pb, sol) = tr.take_verified();
        assert_eq!(pb, Some(-5.0));
        assert_eq!(sol, Some(vec![1.0]));
        assert!(!tr.has_verified_solution());
        assert_eq!(tr.orig_obj(), None);
        assert_eq!(tr.orig_sol(), None);
    }
}
