//! Telemetry summary structs for search, heuristics, matrix dimensions, and presolve passes.

use serde::{Deserialize, Serialize};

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
    pub nodes_pruned_bound: u64,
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
