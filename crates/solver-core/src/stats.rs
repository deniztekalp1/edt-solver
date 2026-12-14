//! Structured solver telemetry and trace events for machine-readable observability.

use crate::index::NodeId;
use serde::{Deserialize, Serialize};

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

/// Per-stage wall-clock timing breakdown in seconds.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PhaseTimings {
    pub parse_s: f64,
    pub presolve_s: f64,
    pub root_lp_s: f64,
    pub cuts_s: f64,
    pub search_s: f64,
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
    pub nodes: u64,
    pub lp_iters: u64,
    pub cuts_applied: u64,
    pub wall_time_s: f64,
    pub seed: u64,
    pub threads: usize,
    pub phases: PhaseTimings,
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
