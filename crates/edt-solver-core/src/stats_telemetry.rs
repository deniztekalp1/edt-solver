//! Telemetry summary structs for search, heuristics, matrix dimensions, and presolve passes.

use crate::stats::{SolveStatus, TraceEvent};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Maximum number of individual [`HeurCallRecord`] entries retained in `SubsystemTelemetry::heur_calls`.
pub const MAX_HEUR_CALL_RECORDS: usize = 512;

/// Structured outcome of a single primal heuristic invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HeurOutcome {
    Improved,
    FeasibleNoImprove,
    SubMipOptimalNoImprove,
    Infeasible,
    WorkLimit,
    NodeLimit,
    LpIterLimit,
    TimeLimit,
    CompactCapExceeded,
    SkippedNoDisagreement,
    AlreadyExhausted,
    NoSolution,
}

/// Solver phase in which a primal heuristic call was invoked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HeurPhase {
    PreLp,
    RootPreCut,
    RootInterRound,
    RootPostCut,
    Tree,
}

/// Per-call diagnostic record for a single primal heuristic invocation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeurCallRecord {
    pub phase: HeurPhase,
    pub component: String,
    pub work_before: u64,
    pub work_used: u64,
    pub lp_iters_used: u64,
    #[serde(default)]
    pub fixing_rate_pct: Option<f64>,
    #[serde(default)]
    pub compact_vars: usize,
    #[serde(default)]
    pub compact_nnz: usize,
    /// Child status before parent verification and incumbent acceptance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub termination: Option<SolveStatus>,
    pub outcome: HeurOutcome,
    #[serde(default)]
    pub primal_before: Option<f64>,
    #[serde(default)]
    pub primal_after: Option<f64>,
    #[serde(default)]
    pub dual_bound: Option<f64>,
    #[serde(default)]
    pub pruned_tree_weight: f64,
}

/// Reason the root cutting-plane loop terminated on its last invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RootCutStopReason {
    Integral,
    GapClosed,
    Infeasible,
    DualCutoffUncertified,
    NoCuts,
    Tailoff,
    StallRounds,
    StallFracRounds,
    #[serde(alias = "stall_time_frac")]
    StallWorkFrac,
    StallDegenDisallowed,
    StallLpIters,
    MaxRounds,
    Budget,
    Capacity,
    LpRollback,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundPruneSite {
    Queue,
    LpCutoff,
    LpOpt,
    StrongBranch,
    Other,
}

/// Economic telemetry for strong-branching effort, yield, and child LP follow-through.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrongBranchEconomics {
    #[serde(default)]
    pub work_units: u64,
    #[serde(default)]
    pub candidates_probed: u64,
    #[serde(default)]
    pub certified_prunes: u64,
    #[serde(default)]
    pub bound_tightenings: u64,
    #[serde(default)]
    pub pseudocost_updates: u64,
    #[serde(default)]
    pub selection_flips: u64,
    #[serde(default)]
    pub inconclusive_probes: u64,
    #[serde(default)]
    pub child_lp_work: u64,
    #[serde(default)]
    pub child_lp_iters: u64,
}

/// Branch-and-Bound tree search telemetry counters and root-bound progression.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct SearchTelemetry {
    #[serde(default)]
    pub root_bound_before_cuts: Option<f64>,
    #[serde(default)]
    pub root_bound_after_cuts: Option<f64>,
    #[serde(default)]
    pub root_cut_rounds: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root_cut_stop_reason: Option<RootCutStopReason>,
    #[serde(default)]
    pub root_restarts: u32,
    #[serde(default)]
    pub root_restart_cols_removed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root_final_cols: Option<usize>,
    #[serde(default)]
    pub root_probe_fixings: u64,
    #[serde(default)]
    pub tree_restarts: u32,
    #[serde(default)]
    pub time_to_first_feasible_s: Option<f64>,
    #[serde(default)]
    pub strong_branch_calls: u64,
    #[serde(default)]
    pub strong_branch_lp_iters: u64,
    #[serde(default)]
    pub strong_branch_time_s: f64,
    #[serde(default)]
    pub sb_economics: StrongBranchEconomics,
    #[serde(default)]
    pub nodes_pruned_bound: u64,
    #[serde(default)]
    pub nodes_pruned_bound_queue: u64,
    #[serde(default)]
    pub nodes_pruned_bound_lp_cutoff: u64,
    #[serde(default)]
    pub nodes_pruned_bound_lp_opt: u64,
    #[serde(default)]
    pub nodes_pruned_bound_sb: u64,
    #[serde(default)]
    pub nodes_pruned_bound_other: u64,
    #[serde(default)]
    pub nodes_pruned_infeasible: u64,
    #[serde(default)]
    pub nodes_integral: u64,
    #[serde(default)]
    pub peak_open_nodes: usize,
    #[serde(default)]
    pub max_depth: usize,
    #[serde(default)]
    pub numerical_errors: u64,
    #[serde(default)]
    pub numerical_recoveries: u64,
    #[serde(default)]
    pub unresolved_nodes_fathomed: u64,
    #[serde(default)]
    pub unresolved_nodes_remaining: usize,
    #[serde(default)]
    pub obj_prop_calls: u64,
    #[serde(default)]
    pub obj_prop_tightenings: u64,
    #[serde(default)]
    pub obj_prop_pruned: u64,
    #[serde(default)]
    pub root_rc_fixings: u64,
    #[serde(default)]
    pub root_rc_multi_dual_fixings: u64,
    #[serde(default)]
    pub pruned_tree_weight: f64,
    #[serde(default)]
    pub dual_proof_attempts: u64,
    #[serde(default)]
    pub dual_proof_clauses: u64,
    #[serde(default)]
    pub dual_proof_units: u64,
    #[serde(default)]
    pub dual_proof_global_fathoms: u64,
    #[serde(default)]
    pub dual_proof_cert_failed: u64,
    #[serde(default)]
    pub dual_proof_uip_shrunk: u64,
    #[serde(default)]
    pub dual_proof_total_len: u64,
}

impl SearchTelemetry {
    #[inline]
    pub fn record_bound_prune(&mut self, site: BoundPruneSite, count: u64) {
        self.nodes_pruned_bound = self.nodes_pruned_bound.saturating_add(count);
        match site {
            BoundPruneSite::Queue => {
                self.nodes_pruned_bound_queue = self.nodes_pruned_bound_queue.saturating_add(count);
            }
            BoundPruneSite::LpCutoff => {
                self.nodes_pruned_bound_lp_cutoff =
                    self.nodes_pruned_bound_lp_cutoff.saturating_add(count);
            }
            BoundPruneSite::LpOpt => {
                self.nodes_pruned_bound_lp_opt =
                    self.nodes_pruned_bound_lp_opt.saturating_add(count);
            }
            BoundPruneSite::StrongBranch => {
                self.nodes_pruned_bound_sb = self.nodes_pruned_bound_sb.saturating_add(count);
            }
            BoundPruneSite::Other => {
                self.nodes_pruned_bound_other = self.nodes_pruned_bound_other.saturating_add(count);
            }
        }
    }

    #[inline]
    #[must_use]
    pub const fn nodes_pruned_bound_sites_sum(&self) -> u64 {
        self.nodes_pruned_bound_queue
            + self.nodes_pruned_bound_lp_cutoff
            + self.nodes_pruned_bound_lp_opt
            + self.nodes_pruned_bound_sb
            + self.nodes_pruned_bound_other
    }
}

/// Per-heuristic effectiveness counters.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HeuristicStats {
    pub calls: u64,
    pub feasible: u64,
    pub improved: u64,
    pub time_s: f64,
    #[serde(default)]
    pub work_units: u64,
    #[serde(default)]
    pub lp_iters: u64,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub outcomes: BTreeMap<HeurOutcome, u64>,
}

/// Original and presolved matrix dimensions for presolve diagnostics.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MatrixDimensions {
    pub orig_rows: usize,
    pub orig_cols: usize,
    pub orig_nnz: usize,
    pub presolved_rows: usize,
    pub presolved_cols: usize,
    pub presolved_nnz: usize,
}

/// Per-pass presolve effectiveness and timing counters.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PresolvePassStats {
    pub calls: u64,
    pub bounds_tightened: u64,
    pub coeffs_tightened: u64,
    pub vars_substituted: u64,
    pub rows_removed: u64,
    pub nnz_delta: i64,
    pub time_s: f64,
}

#[inline]
fn normalized_gap(p: Option<f64>, d: Option<f64>) -> f64 {
    match (p, d) {
        (Some(pv), Some(dv)) if pv.is_finite() && dv.is_finite() => {
            let denom = pv.abs().max(dv.abs());
            if denom <= 1e-10 {
                if (pv - dv).abs() <= 1e-10 { 0.0 } else { 1.0 }
            } else {
                ((pv - dv).abs() / denom).clamp(0.0, 1.0)
            }
        }
        _ => 1.0,
    }
}

fn integrate_trace<F>(trace: &[TraceEvent], x_of: F) -> f64
where
    F: Fn(&TraceEvent) -> Option<f64>,
{
    let mut cur_x = 0.0_f64;
    let mut cur_p: Option<f64> = None;
    let mut cur_d: Option<f64> = None;
    let mut integral = 0.0_f64;

    for ev in trace {
        let Some(x) = x_of(ev) else {
            continue;
        };
        let dx = (x - cur_x).max(0.0);
        match *ev {
            TraceEvent::Start { .. } => {}
            TraceEvent::RootBound { dual_bound, .. } | TraceEvent::DualBound { dual_bound, .. } => {
                integral += normalized_gap(cur_p, cur_d) * dx;
                cur_x = cur_x.max(x);
                if dual_bound.is_finite() {
                    cur_d = Some(dual_bound);
                }
            }
            TraceEvent::Incumbent { primal_bound, .. } => {
                integral += normalized_gap(cur_p, cur_d) * dx;
                cur_x = cur_x.max(x);
                if primal_bound.is_finite() {
                    cur_p = Some(primal_bound);
                }
            }
            TraceEvent::Heartbeat {
                primal_bound,
                dual_bound,
                ..
            } => {
                integral += normalized_gap(cur_p, cur_d) * dx;
                cur_x = cur_x.max(x);
                if let Some(p) = primal_bound.filter(|v| v.is_finite()) {
                    cur_p = Some(p);
                }
                if let Some(d) = dual_bound.filter(|v| v.is_finite()) {
                    cur_d = Some(d);
                }
            }
            TraceEvent::Finish {
                status,
                primal_bound,
                dual_bound,
                ..
            } => {
                let gap = if status == SolveStatus::Infeasible && cur_p.is_none() && cur_d.is_none()
                {
                    0.0
                } else {
                    normalized_gap(cur_p, cur_d)
                };
                integral += gap * dx;
                cur_x = cur_x.max(x);
                if let Some(p) = primal_bound.filter(|v| v.is_finite()) {
                    cur_p = Some(p);
                }
                if let Some(d) = dual_bound.filter(|v| v.is_finite()) {
                    cur_d = Some(d);
                }
            }
        }
    }

    integral
}

/// Computes the Berthold primal-dual gap integral `integral_0^T gamma(t) dt` from trace events.
///
/// The normalized gap `gamma(t)` in `[0, 1]` is `1.0` until both a finite primal and finite dual
/// bound are available, and `|p - d| / max(|p|, |d|, 1e-10)` clamped to `[0, 1]` thereafter.
/// Lower is better (`0.0` means closed immediately at `t = 0`).
#[must_use]
pub fn compute_primal_dual_integral(trace: &[TraceEvent]) -> f64 {
    integrate_trace(trace, |ev| match *ev {
        TraceEvent::Start { .. } => None,
        TraceEvent::RootBound { elapsed_s, .. }
        | TraceEvent::Incumbent { elapsed_s, .. }
        | TraceEvent::DualBound { elapsed_s, .. }
        | TraceEvent::Heartbeat { elapsed_s, .. }
        | TraceEvent::Finish { elapsed_s, .. } => Some(elapsed_s),
    })
}

/// Computes the deterministic work-indexed Berthold primal-dual gap integral
/// `integral_0^W gamma(w) dw` over `work_units` from trace events.
#[must_use]
pub fn compute_primal_dual_work_integral(trace: &[TraceEvent]) -> f64 {
    integrate_trace(trace, |ev| match *ev {
        TraceEvent::Start { .. } => None,
        TraceEvent::RootBound { work_units, .. }
        | TraceEvent::Incumbent { work_units, .. }
        | TraceEvent::DualBound { work_units, .. }
        | TraceEvent::Heartbeat { work_units, .. }
        | TraceEvent::Finish { work_units, .. } => Some(work_units as f64),
    })
}
