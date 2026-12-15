//! Structured solver telemetry, exclusive phase timings, primal-dual integral, and trace events.

use crate::index::NodeId;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Final solver termination status.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum SolveStatus {
    Optimal,
    Infeasible,
    Unbounded,
    TimeLimit,
    NodeLimit,
    IterationLimit,
    Unknown,
}

/// Exclusive per-stage wall-clock timing breakdown in seconds (plus inclusive total).
///
/// `parse_s + presolve_s + root_lp_s + cuts_s + heuristics_s + search_s` partitions
/// wall-clock execution without overlap.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PhaseTimings {
    pub parse_s: f64,
    pub presolve_s: f64,
    pub root_lp_s: f64,
    pub cuts_s: f64,
    #[serde(default)]
    pub heuristics_s: f64,
    pub search_s: f64,
}

/// Per-family cutting-plane effectiveness counters.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CutFamilyStats {
    pub generated: u64,
    pub applied: u64,
    pub time_s: f64,
}

/// Per-heuristic effectiveness counters.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HeuristicStats {
    pub calls: u64,
    pub feasible: u64,
    pub improved: u64,
    pub time_s: f64,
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

/// Fine-grained subsystem telemetry for evidence-based ablation and profiling.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SubsystemTelemetry {
    #[serde(default)]
    pub matrix: MatrixDimensions,
    #[serde(default)]
    pub root_lp_bound: Option<f64>,
    #[serde(default)]
    pub presolve_fixed_vars: u64,
    #[serde(default)]
    pub presolve_removed_rows: u64,
    #[serde(default)]
    pub presolve_substitutions: u64,
    #[serde(default)]
    pub presolve_passes: BTreeMap<String, PresolvePassStats>,
    #[serde(default)]
    pub cuts_by_family: BTreeMap<String, CutFamilyStats>,
    #[serde(default)]
    pub heuristics: BTreeMap<String, HeuristicStats>,
}

impl SubsystemTelemetry {
    /// Records one cut-family separation call's generated count and elapsed time.
    pub fn record_cut_generated(&mut self, family: &str, generated: u64, time_s: f64) {
        let entry = self.cuts_by_family.entry(family.to_string()).or_default();
        entry.generated += generated;
        entry.time_s += time_s;
    }

    /// Records one applied cut for `family`.
    pub fn record_cut_applied(&mut self, family: &str) {
        let entry = self.cuts_by_family.entry(family.to_string()).or_default();
        entry.applied += 1;
    }

    /// Records one primal heuristic invocation and whether it found/improved a solution.
    pub fn record_heuristic(
        &mut self,
        name: &str,
        found_feasible: bool,
        improved: bool,
        time_s: f64,
    ) {
        let entry = self.heuristics.entry(name.to_string()).or_default();
        entry.calls += 1;
        if found_feasible {
            entry.feasible += 1;
        }
        if improved {
            entry.improved += 1;
        }
        entry.time_s += time_s;
    }
}

/// Machine-readable summary written to `--json-out` after every solve.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolveStats {
    pub solver: String,
    pub version: String,
    pub instance: String,
    pub status: SolveStatus,
    pub primal_bound: Option<f64>,
    pub dual_bound: Option<f64>,
    pub gap_pct: Option<f64>,
    #[serde(default)]
    pub primal_dual_integral: f64,
    pub nodes: u64,
    pub lp_iters: u64,
    pub cuts_applied: u64,
    pub wall_time_s: f64,
    pub seed: u64,
    pub threads: usize,
    pub phases: PhaseTimings,
    #[serde(default)]
    pub telemetry: SubsystemTelemetry,
}

/// Structured trace event emitted to `--trace-jsonl` when debugging.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum TraceEvent {
    Start {
        instance: String,
        num_vars: usize,
        num_rows: usize,
        seed: u64,
    },
    RootBound {
        dual_bound: f64,
        elapsed_s: f64,
    },
    Incumbent {
        node: NodeId,
        primal_bound: f64,
        elapsed_s: f64,
    },
    Finish {
        status: SolveStatus,
        primal_bound: Option<f64>,
        dual_bound: Option<f64>,
        elapsed_s: f64,
    },
}

/// Computes the Berthold primal-dual gap integral `integral_0^T gamma(t) dt` from trace events.
///
/// The normalized gap `gamma(t)` in `[0, 1]` is `1.0` until both a finite primal and finite dual
/// bound are available, and `|p - d| / max(|p|, |d|, 1e-10)` clamped to `[0, 1]` thereafter.
/// Lower is better (`0.0` means closed immediately at `t = 0`).
#[must_use]
pub fn compute_primal_dual_integral(trace: &[TraceEvent]) -> f64 {
    let mut cur_t = 0.0_f64;
    let mut cur_p: Option<f64> = None;
    let mut cur_d: Option<f64> = None;
    let mut integral = 0.0_f64;

    let normalized_gap = |p: Option<f64>, d: Option<f64>| -> f64 {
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
    };

    for ev in trace {
        match *ev {
            TraceEvent::Start { .. } => {}
            TraceEvent::RootBound {
                dual_bound,
                elapsed_s,
            } => {
                let dt = (elapsed_s - cur_t).max(0.0);
                integral += normalized_gap(cur_p, cur_d) * dt;
                cur_t = cur_t.max(elapsed_s);
                if dual_bound.is_finite() {
                    cur_d = Some(dual_bound);
                }
            }
            TraceEvent::Incumbent {
                primal_bound,
                elapsed_s,
                ..
            } => {
                let dt = (elapsed_s - cur_t).max(0.0);
                integral += normalized_gap(cur_p, cur_d) * dt;
                cur_t = cur_t.max(elapsed_s);
                if primal_bound.is_finite() {
                    cur_p = Some(primal_bound);
                }
            }
            TraceEvent::Finish {
                status,
                primal_bound,
                dual_bound,
                elapsed_s,
            } => {
                let dt = (elapsed_s - cur_t).max(0.0);
                let gap = if status == SolveStatus::Infeasible && cur_p.is_none() && cur_d.is_none()
                {
                    0.0
                } else {
                    normalized_gap(cur_p, cur_d)
                };
                integral += gap * dt;
                cur_t = cur_t.max(elapsed_s);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primal_dual_integral_matches_step_function_area() {
        let trace = vec![
            TraceEvent::Start {
                instance: "t".into(),
                num_vars: 2,
                num_rows: 1,
                seed: 42,
            },
            // [0.0, 1.0): gap = 1.0 -> area 1.0
            TraceEvent::RootBound {
                dual_bound: 50.0,
                elapsed_s: 1.0,
            },
            // [1.0, 2.0): still no primal -> gap = 1.0 -> area 1.0
            TraceEvent::Incumbent {
                node: NodeId(0),
                primal_bound: 100.0,
                elapsed_s: 2.0,
            },
            // [2.0, 4.0): gap = |100 - 50| / 100 = 0.5 -> area 1.0
            TraceEvent::Incumbent {
                node: NodeId(5),
                primal_bound: 50.0,
                elapsed_s: 4.0,
            },
            // [4.0, 5.0): gap = 0.0 -> area 0.0
            TraceEvent::Finish {
                status: SolveStatus::Optimal,
                primal_bound: Some(50.0),
                dual_bound: Some(50.0),
                elapsed_s: 5.0,
            },
        ];
        let pdi = compute_primal_dual_integral(&trace);
        assert!((pdi - 3.0).abs() < 1e-12, "expected 3.0, got {pdi}");
    }
}
