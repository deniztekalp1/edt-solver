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

/// Count and accumulated wall-clock time for one refactorization purpose.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct CauseMetric {
    #[serde(default)]
    pub count: u64,
    #[serde(default)]
    pub time_s: f64,
}

impl CauseMetric {
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            count: 0,
            time_s: 0.0,
        }
    }

    pub fn record(&mut self, elapsed_s: f64) {
        self.count = self.count.saturating_add(1);
        self.time_s += elapsed_s;
    }

    pub fn merge(&mut self, other: &Self) {
        self.count = self.count.saturating_add(other.count);
        self.time_s += other.time_s;
    }
}

/// Purpose-specific breakdown of certificate/verification LU refactorizations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct CertRefactorTelemetry {
    #[serde(default)]
    pub simplex_verify: CauseMetric,
    #[serde(default)]
    pub unperturb: CauseMetric,
    #[serde(default)]
    pub dual_cutoff_verify: CauseMetric,
    #[serde(default)]
    pub farkas_verify: CauseMetric,
    #[serde(default)]
    pub phase_i_cleanup: CauseMetric,
    #[serde(default)]
    pub safe_dual_recover: CauseMetric,
    #[serde(default)]
    pub sift_verify: CauseMetric,
}

impl CertRefactorTelemetry {
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            simplex_verify: CauseMetric::zero(),
            unperturb: CauseMetric::zero(),
            dual_cutoff_verify: CauseMetric::zero(),
            farkas_verify: CauseMetric::zero(),
            phase_i_cleanup: CauseMetric::zero(),
            safe_dual_recover: CauseMetric::zero(),
            sift_verify: CauseMetric::zero(),
        }
    }

    pub fn merge(&mut self, other: &Self) {
        self.simplex_verify.merge(&other.simplex_verify);
        self.unperturb.merge(&other.unperturb);
        self.dual_cutoff_verify.merge(&other.dual_cutoff_verify);
        self.farkas_verify.merge(&other.farkas_verify);
        self.phase_i_cleanup.merge(&other.phase_i_cleanup);
        self.safe_dual_recover.merge(&other.safe_dual_recover);
        self.sift_verify.merge(&other.sift_verify);
    }

    #[must_use]
    pub const fn total_count(&self) -> u64 {
        self.simplex_verify.count
            + self.unperturb.count
            + self.dual_cutoff_verify.count
            + self.farkas_verify.count
            + self.phase_i_cleanup.count
            + self.safe_dual_recover.count
            + self.sift_verify.count
    }

    #[must_use]
    pub fn total_time_s(&self) -> f64 {
        self.simplex_verify.time_s
            + self.unperturb.time_s
            + self.dual_cutoff_verify.time_s
            + self.farkas_verify.time_s
            + self.phase_i_cleanup.time_s
            + self.safe_dual_recover.time_s
            + self.sift_verify.time_s
    }
}

/// Low-overhead LP engine counters and coarse timing breakdown.
///
/// `solves`, `warm_starts`, `refactorizations`, `refactor_*`, `singular_rebuilds`,
/// `degenerate_pivots`, `bound_flips`, `factor_time_s`, `recompute_time_s`,
/// `setup_teardown_time_s`, `safe_dual_time_s`, and `solve_time_s` are exact;
/// `ftran_time_s` (all FTRANs, including bound-flip FTRANs), `flip_ftran_time_s` (the
/// bound-flip FTRAN subset), `btran_time_s`, `pricing_time_s`, `ratio_test_time_s`,
/// `leaving_row_time_s`, and `pivot_update_time_s` are 1-in-64 pivot sampled estimates
/// tracked across solves.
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
    pub ratio_test_time_s: f64,
    #[serde(default)]
    pub leaving_row_time_s: f64,
    #[serde(default)]
    pub pivot_update_time_s: f64,
    #[serde(default)]
    pub setup_teardown_time_s: f64,
    #[serde(default)]
    pub recompute_time_s: f64,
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
    pub cert_refactors: CertRefactorTelemetry,
    #[serde(default)]
    pub solve_time_s: f64,
    #[serde(default)]
    pub safe_dual_calls: u64,
    #[serde(default)]
    pub safe_dual_time_s: f64,
    #[serde(default)]
    pub safe_dual_work: u64,
    #[serde(default)]
    pub safe_dual_fast_cols: u64,
    #[serde(default)]
    pub safe_dual_exact_cols: u64,
    #[serde(default)]
    pub safe_dual_recover_calls: u64,
    #[serde(default)]
    pub safe_dual_refactor_calls: u64,
    #[serde(default)]
    pub pricing_dense_pivots: u64,
    #[serde(default)]
    pub pricing_sparse_pivots: u64,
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
            ratio_test_time_s: 0.0,
            leaving_row_time_s: 0.0,
            pivot_update_time_s: 0.0,
            setup_teardown_time_s: 0.0,
            recompute_time_s: 0.0,
            factor_time_s: 0.0,
            factor_basis_change_s: 0.0,
            factor_update_limit_s: 0.0,
            factor_numerical_s: 0.0,
            factor_certificate_s: 0.0,
            cert_refactors: CertRefactorTelemetry::zero(),
            solve_time_s: 0.0,
            safe_dual_calls: 0,
            safe_dual_time_s: 0.0,
            safe_dual_work: 0,
            safe_dual_fast_cols: 0,
            safe_dual_exact_cols: 0,
            safe_dual_recover_calls: 0,
            safe_dual_refactor_calls: 0,
            pricing_dense_pivots: 0,
            pricing_sparse_pivots: 0,
        }
    }

    /// Records one LU refactorization event and its elapsed seconds by cause tag
    /// (`0 = basis_change`, `1 = update_limit`, `2 = numerical`,
    /// `3 = simplex_verify`, `4 = unperturb`, `5 = dual_cutoff_verify`,
    /// `6 = farkas_verify`, `7 = phase_i_cleanup`, `8 = safe_dual_recover`,
    /// `9 = sift_verify`).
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
            tag => {
                self.refactor_certificate += 1;
                self.factor_certificate_s += elapsed_s;
                match tag {
                    4 => self.cert_refactors.unperturb.record(elapsed_s),
                    5 => self.cert_refactors.dual_cutoff_verify.record(elapsed_s),
                    6 => self.cert_refactors.farkas_verify.record(elapsed_s),
                    7 => self.cert_refactors.phase_i_cleanup.record(elapsed_s),
                    8 => self.cert_refactors.safe_dual_recover.record(elapsed_s),
                    9 => self.cert_refactors.sift_verify.record(elapsed_s),
                    _ => self.cert_refactors.simplex_verify.record(elapsed_s),
                }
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
        self.ratio_test_time_s += other.ratio_test_time_s;
        self.leaving_row_time_s += other.leaving_row_time_s;
        self.pivot_update_time_s += other.pivot_update_time_s;
        self.setup_teardown_time_s += other.setup_teardown_time_s;
        self.recompute_time_s += other.recompute_time_s;
        self.factor_time_s += other.factor_time_s;
        self.factor_basis_change_s += other.factor_basis_change_s;
        self.factor_update_limit_s += other.factor_update_limit_s;
        self.factor_numerical_s += other.factor_numerical_s;
        self.factor_certificate_s += other.factor_certificate_s;
        self.cert_refactors.merge(&other.cert_refactors);
        self.solve_time_s += other.solve_time_s;
        self.safe_dual_calls = self.safe_dual_calls.saturating_add(other.safe_dual_calls);
        self.safe_dual_time_s += other.safe_dual_time_s;
        self.safe_dual_work = self.safe_dual_work.saturating_add(other.safe_dual_work);
        self.safe_dual_fast_cols = self
            .safe_dual_fast_cols
            .saturating_add(other.safe_dual_fast_cols);
        self.safe_dual_exact_cols = self
            .safe_dual_exact_cols
            .saturating_add(other.safe_dual_exact_cols);
        self.safe_dual_recover_calls = self
            .safe_dual_recover_calls
            .saturating_add(other.safe_dual_recover_calls);
        self.safe_dual_refactor_calls = self
            .safe_dual_refactor_calls
            .saturating_add(other.safe_dual_refactor_calls);
        self.pricing_dense_pivots = self
            .pricing_dense_pivots
            .saturating_add(other.pricing_dense_pivots);
        self.pricing_sparse_pivots = self
            .pricing_sparse_pivots
            .saturating_add(other.pricing_sparse_pivots);
    }
}

pub use crate::stats_telemetry::{
    BoundPruneSite, HeurCallRecord, HeurOutcome, HeurPhase, HeuristicStats, MAX_HEUR_CALL_RECORDS,
    MatrixDimensions, PresolvePassStats, RootCutStopReason, SearchTelemetry, StrongBranchEconomics,
    compute_primal_dual_integral, compute_primal_dual_work_integral,
};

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
    pub tree_fresh_scans: u64,
    #[serde(default)]
    pub tree_cuts_fresh: u64,
    #[serde(default)]
    pub tree_sep_merge_s: f64,
    #[serde(default)]
    pub tree_sep_merge_work: u64,
}

impl LpEpochTelemetry {
    pub fn merge(&mut self, other: &Self) {
        let add = |dst: &mut u64, src: u64| *dst = dst.saturating_add(src);
        add(&mut self.epoch_transitions, other.epoch_transitions);
        add(&mut self.basis_remap_success, other.basis_remap_success);
        add(&mut self.basis_remap_fallback, other.basis_remap_fallback);
        add(&mut self.post_remap_lp_iters, other.post_remap_lp_iters);
        add(&mut self.post_remap_refactors, other.post_remap_refactors);
        self.lp_epoch_rebuild_s += other.lp_epoch_rebuild_s;
        add(&mut self.lp_epoch_rebuild_work, other.lp_epoch_rebuild_work);
        self.peak_live_epoch_bytes = self.peak_live_epoch_bytes.max(other.peak_live_epoch_bytes);
        add(&mut self.tree_lp_cuts_purged, other.tree_lp_cuts_purged);
        add(&mut self.tree_pool_scans, other.tree_pool_scans);
        add(&mut self.tree_cuts_from_pool, other.tree_cuts_from_pool);
        add(&mut self.tree_fresh_scans, other.tree_fresh_scans);
        add(&mut self.tree_cuts_fresh, other.tree_cuts_fresh);
        self.tree_sep_merge_s += other.tree_sep_merge_s;
        add(&mut self.tree_sep_merge_work, other.tree_sep_merge_work);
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub heur_calls: Vec<HeurCallRecord>,
    #[serde(default)]
    pub lp: LpTelemetry,
    #[serde(default)]
    pub search: SearchTelemetry,
    #[serde(default)]
    pub profiler: BTreeMap<String, ComponentProfile>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rins_two_round: Vec<crate::search::rins_two_round::RinsRoundDiag>,
}

/// Result classification of a single primal heuristic invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeuristicRunResult {
    NoSolution,
    FeasibleNoImprove,
    Improved,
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
    pub fn record_heuristic(&mut self, name: &str, result: HeuristicRunResult, time_s: f64) {
        let entry = self.heuristics.entry(name.to_string()).or_default();
        entry.calls += 1;
        if matches!(
            result,
            HeuristicRunResult::FeasibleNoImprove | HeuristicRunResult::Improved
        ) {
            entry.feasible += 1;
        }
        if result == HeuristicRunResult::Improved {
            entry.improved += 1;
        }
        entry.time_s += time_s;
    }

    /// Records a structured primal heuristic invocation, updating per-component totals
    /// (work, LP iterations, outcome counts) and appending up to `MAX_HEUR_CALL_RECORDS`
    /// call records to `heur_calls`.
    pub fn record_heur_call(&mut self, rec: HeurCallRecord, found_feasible: bool, time_s: f64) {
        let entry = self.heuristics.entry(rec.component.clone()).or_default();
        entry.calls += 1;
        if found_feasible {
            entry.feasible += 1;
        }
        if rec.outcome == HeurOutcome::Improved {
            entry.improved += 1;
        }
        entry.time_s += time_s;
        entry.work_units = entry.work_units.saturating_add(rec.work_used);
        entry.lp_iters = entry.lp_iters.saturating_add(rec.lp_iters_used);
        *entry.outcomes.entry(rec.outcome).or_insert(0) += 1;
        if self.heur_calls.len() < MAX_HEUR_CALL_RECORDS {
            self.heur_calls.push(rec);
        }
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
    #[serde(default)]
    pub primal_dual_work_integral: f64,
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
        #[serde(default)]
        work_units: u64,
    },
    Incumbent {
        node: NodeId,
        primal_bound: f64,
        elapsed_s: f64,
        #[serde(default)]
        work_units: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source: Option<String>,
    },
    DualBound {
        node: u64,
        dual_bound: f64,
        elapsed_s: f64,
        #[serde(default)]
        work_units: u64,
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
        #[serde(default)]
        work_units: u64,
    },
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
                work_units: 100,
            },
            // [1.0, 2.0): still no primal -> gap = 1.0 -> area 1.0
            TraceEvent::Incumbent {
                node: NodeId(0),
                primal_bound: 100.0,
                elapsed_s: 2.0,
                work_units: 300,
                source: Some("root:rounding".into()),
            },
            // [2.0, 4.0): gap = |100 - 50| / 100 = 0.5 -> area 1.0
            TraceEvent::Incumbent {
                node: NodeId(5),
                primal_bound: 50.0,
                elapsed_s: 4.0,
                work_units: 700,
                source: Some("tree:lp_integral".into()),
            },
            // [4.0, 5.0): gap = 0.0 -> area 0.0
            TraceEvent::Finish {
                status: SolveStatus::Optimal,
                primal_bound: Some(50.0),
                dual_bound: Some(50.0),
                elapsed_s: 5.0,
                work_units: 1_000,
            },
        ];
        let pdi = compute_primal_dual_integral(&trace);
        assert!((pdi - 3.0).abs() < 1e-12, "expected 3.0, got {pdi}");
        let pdwi = compute_primal_dual_work_integral(&trace);
        assert!((pdwi - 500.0).abs() < 1e-9, "expected 500.0, got {pdwi}");
    }

    #[test]
    fn primal_dual_work_integral_matches_step_function_with_dual_updates_and_infeasible() {
        let trace = vec![
            TraceEvent::Start {
                instance: "w".into(),
                num_vars: 4,
                num_rows: 2,
                seed: 7,
            },
            TraceEvent::RootBound {
                dual_bound: 20.0,
                elapsed_s: 0.01,
                work_units: 50,
            },
            TraceEvent::Incumbent {
                node: NodeId(0),
                primal_bound: 100.0,
                elapsed_s: 0.02,
                work_units: 150,
                source: Some("root:diving".into()),
            },
            TraceEvent::DualBound {
                node: 10,
                dual_bound: 60.0,
                elapsed_s: 0.05,
                work_units: 350,
            },
            TraceEvent::Finish {
                status: SolveStatus::TimeLimit,
                primal_bound: Some(100.0),
                dual_bound: Some(60.0),
                elapsed_s: 0.1,
                work_units: 600,
            },
        ];
        let pdwi = compute_primal_dual_work_integral(&trace);
        assert!((pdwi - 410.0).abs() < 1e-9, "expected 410.0, got {pdwi}");

        let infeas_trace = vec![
            TraceEvent::Start {
                instance: "inf".into(),
                num_vars: 2,
                num_rows: 2,
                seed: 1,
            },
            TraceEvent::Finish {
                status: SolveStatus::Infeasible,
                primal_bound: None,
                dual_bound: None,
                elapsed_s: 0.05,
                work_units: 250,
            },
        ];
        assert_eq!(compute_primal_dual_work_integral(&infeas_trace), 0.0);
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
            verbosity: crate::search::SearchVerbosity::Quiet,
            enable_strong_branching: true,
            enable_heuristics: false,
            max_nodes: None,
            role: crate::search::SearchRole::SubMip,
            toggles: SolverToggles::default(),
            lp_method: crate::lp::LpMethod::Auto,
            initial_primal_cutoff: None,
            ..SearchConfig::default()
        };
        let sp = SearchProblem {
            orig: &prob,
            reduced: &pre.reduced,
            map: &pre.map,
            initial_conflicts: &pre.binary_conflicts,
            block_proj_cert: None,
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
        assert_eq!(s.nodes_pruned_bound, s.nodes_pruned_bound_sites_sum());
        assert!(lp.solves >= 2 && lp.warm_starts >= 1 && lp.setup_teardown_time_s > 0.0);
    }

    #[test]
    fn lp_telemetry_legacy_serde_deserializes_and_merges_split_timers() {
        use serde::Deserialize;
        use serde::de::value::{Error as DeError, MapDeserializer};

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
            assert!((parsed.ratio_test_time_s - 0.0).abs() < 1e-15);
            assert!((parsed.leaving_row_time_s - 0.0).abs() < 1e-15);
            assert!((parsed.pivot_update_time_s - 0.0).abs() < 1e-15);
            assert!((parsed.setup_teardown_time_s - 0.0).abs() < 1e-15);
            assert!((parsed.recompute_time_s - 0.0).abs() < 1e-15);
        }

        let mut acc = LpTelemetry::for_solve();
        acc.bound_flips = 17;
        acc.flip_ftran_time_s = 0.015;
        acc.ftran_time_s = 0.040;
        acc.pricing_time_s = 0.020;
        acc.ratio_test_time_s = 0.012;
        acc.leaving_row_time_s = 0.003;
        acc.pivot_update_time_s = 0.008;
        acc.setup_teardown_time_s = 0.005;
        acc.recompute_time_s = 0.004;

        let mut other = LpTelemetry::for_solve();
        other.bound_flips = 25;
        other.flip_ftran_time_s = 0.025;
        other.ftran_time_s = 0.060;
        other.pricing_time_s = 0.030;
        other.ratio_test_time_s = 0.018;
        other.leaving_row_time_s = 0.007;
        other.pivot_update_time_s = 0.012;
        other.setup_teardown_time_s = 0.009;
        other.recompute_time_s = 0.006;

        acc.merge(&other);
        assert_eq!(acc.solves, 2);
        assert_eq!(acc.bound_flips, 42);
        assert!((acc.flip_ftran_time_s - 0.040).abs() < 1e-12);
        assert!((acc.ftran_time_s - 0.100).abs() < 1e-12);
        assert!((acc.pricing_time_s - 0.050).abs() < 1e-12);
        assert!((acc.ratio_test_time_s - 0.030).abs() < 1e-12);
        assert!((acc.leaving_row_time_s - 0.010).abs() < 1e-12);
        assert!((acc.pivot_update_time_s - 0.020).abs() < 1e-12);
        assert!((acc.setup_teardown_time_s - 0.014).abs() < 1e-12);
        assert!((acc.recompute_time_s - 0.010).abs() < 1e-12);
    }

    #[test]
    fn search_telemetry_bound_prune_sites_deserialize_and_partition_total() {
        use serde::Deserialize;
        use serde::de::value::{Error as DeError, MapDeserializer};

        let legacy_fields: Vec<(&str, u64)> = vec![("nodes_pruned_bound", 7)];
        let de: MapDeserializer<'_, _, DeError> = MapDeserializer::new(legacy_fields.into_iter());
        let parsed_res = SearchTelemetry::deserialize(de);
        assert!(parsed_res.is_ok(), "legacy SearchTelemetry should parse");
        if let Ok(parsed) = parsed_res {
            assert_eq!(parsed.nodes_pruned_bound, 7);
            assert_eq!(parsed.nodes_pruned_bound_queue, 0);
            assert_eq!(parsed.nodes_pruned_bound_lp_cutoff, 0);
            assert_eq!(parsed.nodes_pruned_bound_lp_opt, 0);
            assert_eq!(parsed.nodes_pruned_bound_sb, 0);
            assert_eq!(parsed.nodes_pruned_bound_other, 0);
        }

        let full_fields: Vec<(&str, u64)> = vec![
            ("nodes_pruned_bound", 25),
            ("nodes_pruned_bound_queue", 5),
            ("nodes_pruned_bound_lp_cutoff", 11),
            ("nodes_pruned_bound_lp_opt", 3),
            ("nodes_pruned_bound_sb", 2),
            ("nodes_pruned_bound_other", 4),
        ];
        let full_de: MapDeserializer<'_, _, DeError> =
            MapDeserializer::new(full_fields.into_iter());
        let full_res = SearchTelemetry::deserialize(full_de);
        assert!(full_res.is_ok(), "full SearchTelemetry should parse");
        if let Ok(rt) = full_res {
            assert_eq!(rt.nodes_pruned_bound, 25);
            assert_eq!(rt.nodes_pruned_bound_queue, 5);
            assert_eq!(rt.nodes_pruned_bound_lp_cutoff, 11);
            assert_eq!(rt.nodes_pruned_bound_lp_opt, 3);
            assert_eq!(rt.nodes_pruned_bound_sb, 2);
            assert_eq!(rt.nodes_pruned_bound_other, 4);
        }

        let mut st = SearchTelemetry::default();
        st.record_bound_prune(BoundPruneSite::Queue, 5);
        st.record_bound_prune(BoundPruneSite::LpCutoff, 11);
        st.record_bound_prune(BoundPruneSite::LpOpt, 3);
        st.record_bound_prune(BoundPruneSite::StrongBranch, 2);
        st.record_bound_prune(BoundPruneSite::Other, 4);
        assert_eq!(st.nodes_pruned_bound, 25);
        assert_eq!(
            st.nodes_pruned_bound_queue
                + st.nodes_pruned_bound_lp_cutoff
                + st.nodes_pruned_bound_lp_opt
                + st.nodes_pruned_bound_sb
                + st.nodes_pruned_bound_other,
            st.nodes_pruned_bound
        );
    }

    #[test]
    fn cert_refactor_telemetry_splits_causes_merges_and_matches_aggregate() {
        let mut a = LpTelemetry::for_solve();
        a.record_refactor(0, 0.001);
        a.record_refactor(1, 0.002);
        a.record_refactor(2, 0.003);
        a.record_refactor(3, 0.010);
        a.record_refactor(4, 0.020);
        a.record_refactor(5, 0.030);
        a.record_refactor(6, 0.040);

        let mut b = LpTelemetry::for_solve();
        b.record_refactor(7, 0.050);
        b.record_refactor(8, 0.060);
        b.record_refactor(9, 0.070);
        b.record_refactor(3, 0.015);

        a.merge(&b);
        assert_eq!(a.refactor_basis_change, 1);
        assert_eq!(a.refactor_update_limit, 1);
        assert_eq!(a.refactor_numerical, 1);
        assert_eq!(a.refactor_certificate, 8);
        assert_eq!(a.cert_refactors.simplex_verify.count, 2);
        assert!((a.cert_refactors.simplex_verify.time_s - 0.025).abs() < 1e-12);
        assert_eq!(a.cert_refactors.unperturb.count, 1);
        assert!((a.cert_refactors.unperturb.time_s - 0.020).abs() < 1e-12);
        assert_eq!(a.cert_refactors.dual_cutoff_verify.count, 1);
        assert!((a.cert_refactors.dual_cutoff_verify.time_s - 0.030).abs() < 1e-12);
        assert_eq!(a.cert_refactors.farkas_verify.count, 1);
        assert!((a.cert_refactors.farkas_verify.time_s - 0.040).abs() < 1e-12);
        assert_eq!(a.cert_refactors.phase_i_cleanup.count, 1);
        assert!((a.cert_refactors.phase_i_cleanup.time_s - 0.050).abs() < 1e-12);
        assert_eq!(a.cert_refactors.safe_dual_recover.count, 1);
        assert!((a.cert_refactors.safe_dual_recover.time_s - 0.060).abs() < 1e-12);
        assert_eq!(a.cert_refactors.sift_verify.count, 1);
        assert!((a.cert_refactors.sift_verify.time_s - 0.070).abs() < 1e-12);

        assert_eq!(a.cert_refactors.total_count(), a.refactor_certificate);
        assert!((a.cert_refactors.total_time_s() - a.factor_certificate_s).abs() < 1e-12);
        assert!((a.factor_time_s - 0.301).abs() < 1e-12);
    }
}
