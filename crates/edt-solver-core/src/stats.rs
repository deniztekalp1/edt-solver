//! Structured solver telemetry, exclusive phase timings, primal-dual integral, and trace events.

use crate::index::NodeId;
use crate::problem::ObjSense;
use crate::profiler::ComponentProfile;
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
    WorkLimit,
    Interrupted,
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
    /// Cumulative root dual-bound improvement (in minimization canonical units)
    /// proportionally attributed to rounds where this family contributed cuts.
    #[serde(default)]
    pub bound_gain: f64,
}

/// Low-overhead LP engine counters and coarse timing breakdown.
///
/// `solves`, `warm_starts`, `refactorizations`, `refactor_*`, `singular_rebuilds`,
/// `degenerate_pivots`, `bound_flips`, `factor_time_s`, and `solve_time_s` are exact;
/// `ftran_time_s` (all FTRANs, including bound-flip FTRANs), `flip_ftran_time_s` (the
/// bound-flip FTRAN subset), `btran_time_s`, and `pricing_time_s` are 1-in-64 pivot
/// sampled estimates tracked across solves.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct LpTelemetry {
    #[serde(default)]
    pub solves: u64,
    #[serde(default)]
    pub warm_starts: u64,
    #[serde(default)]
    pub refactorizations: u64,
    #[serde(default)]
    pub refactor_basis_change: u64,
    #[serde(default)]
    pub refactor_update_limit: u64,
    #[serde(default)]
    pub refactor_numerical: u64,
    #[serde(default)]
    pub refactor_certificate: u64,
    #[serde(default)]
    pub singular_rebuilds: u64,
    #[serde(default)]
    pub degenerate_pivots: u64,
    #[serde(default)]
    pub bound_flips: u64,
    #[serde(default)]
    pub ftran_time_s: f64,
    #[serde(default)]
    pub flip_ftran_time_s: f64,
    #[serde(default)]
    pub btran_time_s: f64,
    #[serde(default)]
    pub pricing_time_s: f64,
    #[serde(default)]
    pub factor_time_s: f64,
    #[serde(default)]
    pub factor_basis_change_s: f64,
    #[serde(default)]
    pub factor_update_limit_s: f64,
    #[serde(default)]
    pub factor_numerical_s: f64,
    #[serde(default)]
    pub factor_certificate_s: f64,
    #[serde(default)]
    pub solve_time_s: f64,
    #[serde(default)]
    pub safe_dual_calls: u64,
    #[serde(default)]
    pub safe_dual_time_s: f64,
    #[serde(default)]
    pub safe_dual_work: u64,
}

impl LpTelemetry {
    /// Initializes a per-solve telemetry record for one LP solve invocation.
    #[must_use]
    pub const fn for_solve() -> Self {
        Self {
            solves: 1,
            warm_starts: 0,
            refactorizations: 0,
            refactor_basis_change: 0,
            refactor_update_limit: 0,
            refactor_numerical: 0,
            refactor_certificate: 0,
            singular_rebuilds: 0,
            degenerate_pivots: 0,
            bound_flips: 0,
            ftran_time_s: 0.0,
            flip_ftran_time_s: 0.0,
            btran_time_s: 0.0,
            pricing_time_s: 0.0,
            factor_time_s: 0.0,
            factor_basis_change_s: 0.0,
            factor_update_limit_s: 0.0,
            factor_numerical_s: 0.0,
            factor_certificate_s: 0.0,
            solve_time_s: 0.0,
            safe_dual_calls: 0,
            safe_dual_time_s: 0.0,
            safe_dual_work: 0,
        }
    }

    /// Records one LU refactorization event and its elapsed seconds by cause tag
    /// (`0 = basis_change`, `1 = update_limit`, `2 = numerical`, `3 = certificate`).
    pub fn record_refactor(&mut self, cause_tag: u8, elapsed_s: f64) {
        self.factor_time_s += elapsed_s;
        match cause_tag {
            0 => {
                self.refactor_basis_change += 1;
                self.factor_basis_change_s += elapsed_s;
            }
            1 => {
                self.refactor_update_limit += 1;
                self.factor_update_limit_s += elapsed_s;
            }
            2 => {
                self.refactor_numerical += 1;
                self.factor_numerical_s += elapsed_s;
            }
            _ => {
                self.refactor_certificate += 1;
                self.factor_certificate_s += elapsed_s;
            }
        }
    }

    /// Accumulates counters and timings from another [`LpTelemetry`] snapshot.
    pub fn merge(&mut self, other: &Self) {
        self.solves += other.solves;
        self.warm_starts += other.warm_starts;
        self.refactorizations += other.refactorizations;
        self.refactor_basis_change += other.refactor_basis_change;
        self.refactor_update_limit += other.refactor_update_limit;
        self.refactor_numerical += other.refactor_numerical;
        self.refactor_certificate += other.refactor_certificate;
        self.singular_rebuilds += other.singular_rebuilds;
        self.degenerate_pivots += other.degenerate_pivots;
        self.bound_flips += other.bound_flips;
        self.ftran_time_s += other.ftran_time_s;
        self.flip_ftran_time_s += other.flip_ftran_time_s;
        self.btran_time_s += other.btran_time_s;
        self.pricing_time_s += other.pricing_time_s;
        self.factor_time_s += other.factor_time_s;
        self.factor_basis_change_s += other.factor_basis_change_s;
        self.factor_update_limit_s += other.factor_update_limit_s;
        self.factor_numerical_s += other.factor_numerical_s;
        self.factor_certificate_s += other.factor_certificate_s;
        self.solve_time_s += other.solve_time_s;
        self.safe_dual_calls = self.safe_dual_calls.saturating_add(other.safe_dual_calls);
        self.safe_dual_time_s += other.safe_dual_time_s;
        self.safe_dual_work = self.safe_dual_work.saturating_add(other.safe_dual_work);
    }
}

/// Branch-and-Bound tree search telemetry counters and root-bound progression.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct SearchTelemetry {
    #[serde(default)]
    pub root_bound_before_cuts: Option<f64>,
    #[serde(default)]
    pub root_bound_after_cuts: Option<f64>,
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

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ShadowDepthStats {
    pub vertices_scanned: u64,
    pub vertices_with_viol: u64,
    pub total_viols: u64,
    pub mean_max_efficacy: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ShadowFamilyStats {
    pub stored: u64,
    pub reused_distinct: u64,
    pub total_viols: u64,
    pub mean_nnz: f64,
    pub mean_efficacy: f64,
}

/// Read-only shadow cut pool study summary (emitted only when `--shadow-cut-pool` is enabled).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ShadowCutReport {
    pub stored_unselected: u64,
    pub stored_retired: u64,
    pub dedup_dropped: u64,
    pub cap_dropped: u64,
    pub model_resets: u64,
    pub peak_cuts: usize,
    pub peak_nnz: usize,
    pub mean_density_nnz: f64,
    pub vertices_scanned: u64,
    pub scan_nnz_touched: u64,
    pub scan_time_s: f64,
    pub reused_distinct_total: u64,
    pub reused_distinct_retired: u64,
    pub reused_distinct_unselected: u64,
    pub cuts_for_80pct_viols: usize,
    pub cuts_for_95pct_viols: usize,
    pub reuse_dist_p50: Option<u64>,
    pub reuse_dist_p90: Option<u64>,
    pub reuse_dist_max: Option<u64>,
    pub by_depth: BTreeMap<String, ShadowDepthStats>,
    pub by_family: BTreeMap<String, ShadowFamilyStats>,
    pub simulated_epoch_changes: BTreeMap<String, u64>,
    pub isolated_probes: u64,
    pub isolated_probes_with_gain: u64,
    pub isolated_probes_infeasible: u64,
    pub isolated_mean_bound_gain: f64,
    pub isolated_max_bound_gain: f64,
    pub isolated_mean_probe_iters: f64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CutPoolTelemetry {
    #[serde(default)]
    pub pool_inserted: u64,
    #[serde(default)]
    pub pool_reentered: u64,
    #[serde(default)]
    pub pool_evicted: u64,
    #[serde(default)]
    pub pool_peak_nnz: usize,
    #[serde(default)]
    pub lp_retired_to_pool: u64,
}

impl CutPoolTelemetry {
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            pool_inserted: 0,
            pool_reentered: 0,
            pool_evicted: 0,
            pool_peak_nnz: 0,
            lp_retired_to_pool: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct LpEpochTelemetry {
    #[serde(default)]
    pub epoch_transitions: u64,
    #[serde(default)]
    pub basis_remap_success: u64,
    #[serde(default)]
    pub basis_remap_fallback: u64,
    #[serde(default)]
    pub post_remap_lp_iters: u64,
    #[serde(default)]
    pub post_remap_refactors: u64,
    #[serde(default)]
    pub lp_epoch_rebuild_s: f64,
    #[serde(default)]
    pub lp_epoch_rebuild_work: u64,
    #[serde(default)]
    pub peak_live_epoch_bytes: usize,
    #[serde(default)]
    pub tree_lp_cuts_purged: u64,
    #[serde(default)]
    pub tree_pool_scans: u64,
    #[serde(default)]
    pub tree_cuts_from_pool: u64,
    #[serde(default)]
    pub tree_sep_merge_s: f64,
    #[serde(default)]
    pub tree_sep_merge_work: u64,
}

impl LpEpochTelemetry {
    pub fn merge(&mut self, other: &Self) {
        self.epoch_transitions = self
            .epoch_transitions
            .saturating_add(other.epoch_transitions);
        self.basis_remap_success = self
            .basis_remap_success
            .saturating_add(other.basis_remap_success);
        self.basis_remap_fallback = self
            .basis_remap_fallback
            .saturating_add(other.basis_remap_fallback);
        self.post_remap_lp_iters = self
            .post_remap_lp_iters
            .saturating_add(other.post_remap_lp_iters);
        self.post_remap_refactors = self
            .post_remap_refactors
            .saturating_add(other.post_remap_refactors);
        self.lp_epoch_rebuild_s += other.lp_epoch_rebuild_s;
        self.lp_epoch_rebuild_work = self
            .lp_epoch_rebuild_work
            .saturating_add(other.lp_epoch_rebuild_work);
        self.peak_live_epoch_bytes = self.peak_live_epoch_bytes.max(other.peak_live_epoch_bytes);
        self.tree_lp_cuts_purged = self
            .tree_lp_cuts_purged
            .saturating_add(other.tree_lp_cuts_purged);
        self.tree_pool_scans = self.tree_pool_scans.saturating_add(other.tree_pool_scans);
        self.tree_cuts_from_pool = self
            .tree_cuts_from_pool
            .saturating_add(other.tree_cuts_from_pool);
        self.tree_sep_merge_s += other.tree_sep_merge_s;
        self.tree_sep_merge_work = self
            .tree_sep_merge_work
            .saturating_add(other.tree_sep_merge_work);
    }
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
    pub cut_pool: CutPoolTelemetry,
    #[serde(default)]
    pub lp_epochs: LpEpochTelemetry,
    #[serde(default)]
    pub heuristics: BTreeMap<String, HeuristicStats>,
    #[serde(default)]
    pub lp: LpTelemetry,
    #[serde(default)]
    pub search: SearchTelemetry,
    #[serde(default)]
    pub profiler: BTreeMap<String, ComponentProfile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shadow_cuts: Option<ShadowCutReport>,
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

    /// Records cumulative dual-bound improvement attributed to `family`.
    pub fn record_cut_bound_gain(&mut self, family: &str, gain: f64) {
        if gain > 0.0 {
            let entry = self.cuts_by_family.entry(family.to_string()).or_default();
            entry.bound_gain += gain;
        }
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
    #[serde(default)]
    pub sense: ObjSense,
    pub status: SolveStatus,
    pub primal_bound: Option<f64>,
    pub dual_bound: Option<f64>,
    pub gap_pct: Option<f64>,
    #[serde(default)]
    pub primal_dual_integral: f64,
    pub nodes: u64,
    pub lp_iters: u64,
    #[serde(default)]
    pub work_units: u64,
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
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source: Option<String>,
    },
    DualBound {
        node: u64,
        dual_bound: f64,
        elapsed_s: f64,
    },
    Heartbeat {
        elapsed_s: f64,
        nodes: u64,
        lp_iters: u64,
        work_units: u64,
        primal_bound: Option<f64>,
        dual_bound: Option<f64>,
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
            }
            | TraceEvent::DualBound {
                dual_bound,
                elapsed_s,
                ..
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
            TraceEvent::Heartbeat {
                elapsed_s,
                primal_bound,
                dual_bound,
                ..
            } => {
                let dt = (elapsed_s - cur_t).max(0.0);
                integral += normalized_gap(cur_p, cur_d) * dt;
                cur_t = cur_t.max(elapsed_s);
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
                source: Some("root:rounding".into()),
            },
            // [2.0, 4.0): gap = |100 - 50| / 100 = 0.5 -> area 1.0
            TraceEvent::Incumbent {
                node: NodeId(5),
                primal_bound: 50.0,
                elapsed_s: 4.0,
                source: Some("tree:lp_integral".into()),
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

    #[test]
    fn telemetry_populates_on_mip_solve() {
        use crate::index::ColIdx;
        use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
        use crate::solve::{SolveConfig, solve_mip};

        // Coupled multi-knapsack binary MIP whose presolved root LP has multiple fractional vars.
        let profits = [
            -13.0, -11.0, -9.0, -8.0, -7.0, -6.0, -12.0, -10.0, -8.0, -7.0, -5.0, -4.0,
        ];
        let vars: Vec<Variable> = profits
            .iter()
            .enumerate()
            .map(|(i, &profit)| Variable {
                name: format!("x{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: profit,
            })
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "k1".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 11.0,
                cols: vec![0, 1, 2, 3, 4, 5].into_iter().map(ColIdx).collect(),
                vals: vec![7.0, 6.0, 5.0, 4.0, 4.0, 3.0],
            },
            ConstraintRow {
                name: "k2".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 11.0,
                cols: vec![6, 7, 8, 9, 10, 11].into_iter().map(ColIdx).collect(),
                vals: vec![7.0, 6.0, 5.0, 4.0, 3.0, 2.0],
            },
            ConstraintRow {
                name: "link1".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 9.0,
                cols: vec![0, 2, 4, 6, 8, 10].into_iter().map(ColIdx).collect(),
                vals: vec![5.0, 4.0, 3.0, 5.0, 4.0, 2.0],
            },
            ConstraintRow {
                name: "link2".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 9.0,
                cols: vec![1, 3, 5, 7, 9, 11].into_iter().map(ColIdx).collect(),
                vals: vec![5.0, 4.0, 3.0, 5.0, 4.0, 2.0],
            },
        ];
        let prob = MipProblem::new(
            "telemetry_mip".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let cfg = SolveConfig {
            time_limit_s: 10.0,
            threads: 1,
            seed: 42,
            ..SolveConfig::default()
        };
        let out = solve_mip(&prob, &cfg);
        assert_eq!(out.stats.status, SolveStatus::Optimal);

        let tel = &out.stats.telemetry;
        assert!(tel.lp.solves >= 1, "expected >= 1 LP solve");
        assert!(
            tel.lp.refactorizations >= 1,
            "expected >= 1 refactorization"
        );
        assert!(tel.lp.solve_time_s >= 0.0 && tel.lp.solve_time_s.is_finite());
        assert!(tel.lp.factor_time_s >= 0.0 && tel.lp.factor_time_s.is_finite());
        assert!(tel.search.root_bound_before_cuts.is_some());
        assert!(tel.search.root_bound_after_cuts.is_some());
        assert!(tel.search.time_to_first_feasible_s.is_some());
        assert!(
            tel.search.nodes_pruned_bound
                + tel.search.nodes_pruned_infeasible
                + tel.search.nodes_integral
                >= 1
        );
    }

    #[test]
    fn cloned_lp_solver_does_not_double_count_telemetry() {
        use crate::index::ColIdx;
        use crate::lp::{DualSimplexSolver, LpConfig, LpProblem, LpStatus};
        use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

        let prob = MipProblem::new(
            "lp_tel".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: -5.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 2.0,
                    obj: -4.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "r0".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 24.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![6.0, 4.0],
                },
                ConstraintRow {
                    name: "r1".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 6.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 2.0],
                },
            ],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let mut solver = DualSimplexSolver::new(&lp, true);
        let s0 = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &LpConfig::default());
        assert_eq!(s0.status, LpStatus::Optimal);
        assert_eq!(s0.telemetry.solves, 1);
        assert_eq!(s0.telemetry.warm_starts, 0);
        assert!(s0.telemetry.refactorizations >= 1);

        let mut worker = solver.clone();
        let worker_empty = worker.take_telemetry();
        assert_eq!(worker_empty.solves, 0);

        let mut child_ub = lp.col_ub.clone();
        child_ub[1] = 1.0;
        let s1 =
            worker.solve_with_bounds(&lp.col_lb, &child_ub, Some(&s0.basis), &LpConfig::default());
        assert_eq!(s1.status, LpStatus::Optimal);
        assert_eq!(s1.telemetry.solves, 1);
        assert_eq!(s1.telemetry.warm_starts, 1);

        let mut total = solver.take_telemetry();
        total.merge(&worker.take_telemetry());
        assert_eq!(total.solves, 2);
        assert_eq!(total.warm_starts, 1);
    }

    #[test]
    fn bnb_search_telemetry_tracks_strong_branching_depth_and_pruning() {
        use crate::budget::Budget;
        use crate::index::ColIdx;
        use crate::presolve::{PresolveStatus, presolve_mip_with_options};
        use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
        use crate::search::{SearchConfig, SearchProblem, run_branch_and_bound};
        use crate::toggles::SolverToggles;

        let profits = [
            -13.0, -11.0, -9.0, -8.0, -7.0, -6.0, -12.0, -10.0, -8.0, -7.0, -5.0, -4.0,
        ];
        let vars: Vec<Variable> = profits
            .iter()
            .enumerate()
            .map(|(i, &profit)| Variable {
                name: format!("x{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: profit,
            })
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "k1".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 11.0,
                cols: vec![0, 1, 2, 3, 4, 5].into_iter().map(ColIdx).collect(),
                vals: vec![7.0, 6.0, 5.0, 4.0, 4.0, 3.0],
            },
            ConstraintRow {
                name: "k2".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 11.0,
                cols: vec![6, 7, 8, 9, 10, 11].into_iter().map(ColIdx).collect(),
                vals: vec![7.0, 6.0, 5.0, 4.0, 3.0, 2.0],
            },
            ConstraintRow {
                name: "link1".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 9.0,
                cols: vec![0, 2, 4, 6, 8, 10].into_iter().map(ColIdx).collect(),
                vals: vec![5.0, 4.0, 3.0, 5.0, 4.0, 2.0],
            },
            ConstraintRow {
                name: "link2".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 9.0,
                cols: vec![1, 3, 5, 7, 9, 11].into_iter().map(ColIdx).collect(),
                vals: vec![5.0, 4.0, 3.0, 5.0, 4.0, 2.0],
            },
        ];
        let prob = MipProblem::new(
            "bnb_tel".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let pre =
            presolve_mip_with_options(&prob, None, Budget::unbounded(), &SolverToggles::default());
        assert_eq!(pre.status, PresolveStatus::Reduced);

        let cfg = SearchConfig {
            time_limit_s: 10.0,
            seed: 42,
            threads: 1,
            verbose: false,
            enable_strong_branching: true,
            enable_heuristics: false,
            max_nodes: None,
            allow_submip: false,
            toggles: SolverToggles::default(),
            lp_method: crate::lp::LpMethod::Auto,
            shadow_cut_pool: false,
        };
        let sp = SearchProblem {
            orig: &prob,
            reduced: &pre.reduced,
            map: &pre.map,
            initial_conflicts: &pre.binary_conflicts,
        };
        let out = run_branch_and_bound(&sp, &cfg, None, Budget::wall_clock(10.0), Vec::new(), None);
        assert_eq!(out.status, SolveStatus::Optimal);
        assert!(out.nodes > 1);

        let (s, lp) = (&out.telemetry.search, &out.telemetry.lp);
        assert!(s.root_bound_before_cuts.is_some() && s.root_bound_after_cuts.is_some());
        assert!(s.time_to_first_feasible_s.is_some());
        assert!(s.strong_branch_calls >= 1 && s.strong_branch_lp_iters >= 1);
        assert!(s.strong_branch_time_s >= 0.0 && s.strong_branch_time_s.is_finite());
        assert!(s.peak_open_nodes >= 1 && s.max_depth >= 1 && s.nodes_integral >= 1);
        assert!(s.nodes_pruned_bound + s.nodes_pruned_infeasible >= 1);
        assert!(lp.solves >= 2 && lp.warm_starts >= 1);
    }

    #[test]
    fn lp_telemetry_legacy_serde_deserializes_and_merges_bound_flips() {
        use serde::Deserialize;
        use serde::de::value::{Error as DeError, MapDeserializer};

        // Legacy map omitting `bound_flips` and `flip_ftran_time_s` must deserialize with defaults.
        let legacy_fields: Vec<(&str, u64)> =
            vec![("solves", 3), ("warm_starts", 2), ("refactorizations", 4)];
        let de: MapDeserializer<'_, _, DeError> = MapDeserializer::new(legacy_fields.into_iter());
        let parsed_res = LpTelemetry::deserialize(de);
        assert!(
            parsed_res.is_ok(),
            "legacy LpTelemetry map should deserialize: {parsed_res:?}"
        );
        if let Ok(parsed) = parsed_res {
            assert_eq!(parsed.solves, 3);
            assert_eq!(parsed.warm_starts, 2);
            assert_eq!(parsed.refactorizations, 4);
            assert_eq!(parsed.bound_flips, 0);
            assert!((parsed.flip_ftran_time_s - 0.0).abs() < 1e-15);
        }

        let mut acc = LpTelemetry::for_solve();
        acc.bound_flips = 17;
        acc.flip_ftran_time_s = 0.015;
        acc.ftran_time_s = 0.040;

        let mut other = LpTelemetry::for_solve();
        other.bound_flips = 25;
        other.flip_ftran_time_s = 0.025;
        other.ftran_time_s = 0.060;

        acc.merge(&other);
        assert_eq!(acc.solves, 2);
        assert_eq!(acc.bound_flips, 42);
        assert!((acc.flip_ftran_time_s - 0.040).abs() < 1e-12);
        assert!((acc.ftran_time_s - 0.100).abs() < 1e-12);
    }
}
