//! Zero-allocation scoped component profiler for solver telemetry.
//!
//! Uses [`crate::budget::Timer`] (never raw `std::time::Instant`) and [`crate::work::current`]
//! to record non-overlapping call counts, wall-clock seconds, and deterministic work units
//! across fixed solver components.

use crate::budget::Timer;
use crate::stats::LpTelemetry;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Fixed set of solver components tracked by [`ComponentProfiler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum ProfileComponent {
    Presolve = 0,
    RootSetup,
    RootLpSimplex,
    RootLpBarrier,
    RootLpCrossover,
    CutPrecomp,
    CutSeparation,
    CutLpResolve,
    RootRcFix,
    RootRestartPresolve,
    Heuristics,
    NodeLp,
    SafeDual,
    Propagation,
    SymmetryProp,
    ConflictAnalysis,
    StrongBranching,
    BranchAndQueue,
    ParallelMerge,
}

impl ProfileComponent {
    pub const COUNT: usize = 19;

    pub const ALL: [Self; Self::COUNT] = [
        Self::Presolve,
        Self::RootSetup,
        Self::RootLpSimplex,
        Self::RootLpBarrier,
        Self::RootLpCrossover,
        Self::CutPrecomp,
        Self::CutSeparation,
        Self::CutLpResolve,
        Self::RootRcFix,
        Self::RootRestartPresolve,
        Self::Heuristics,
        Self::NodeLp,
        Self::SafeDual,
        Self::Propagation,
        Self::SymmetryProp,
        Self::ConflictAnalysis,
        Self::StrongBranching,
        Self::BranchAndQueue,
        Self::ParallelMerge,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Presolve => "presolve",
            Self::RootSetup => "root_setup",
            Self::RootLpSimplex => "root_lp_simplex",
            Self::RootLpBarrier => "root_lp_barrier",
            Self::RootLpCrossover => "root_lp_crossover",
            Self::CutPrecomp => "cut_precomp",
            Self::CutSeparation => "cut_separation",
            Self::CutLpResolve => "cut_lp_resolve",
            Self::RootRcFix => "root_rc_fix",
            Self::RootRestartPresolve => "root_restart_presolve",
            Self::Heuristics => "heuristics",
            Self::NodeLp => "node_lp",
            Self::SafeDual => "safe_dual",
            Self::Propagation => "propagation",
            Self::SymmetryProp => "symmetry_prop",
            Self::ConflictAnalysis => "conflict_analysis",
            Self::StrongBranching => "strong_branching",
            Self::BranchAndQueue => "branch_and_queue",
            Self::ParallelMerge => "parallel_merge",
        }
    }
}

/// Aggregated profiling metrics for a single solver component.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ComponentProfile {
    #[serde(default)]
    pub calls: u64,
    #[serde(default)]
    pub time_s: f64,
    #[serde(default)]
    pub work_units: u64,
}

impl ComponentProfile {
    pub fn merge(&mut self, other: &Self) {
        self.calls = self.calls.saturating_add(other.calls);
        self.time_s += other.time_s;
        self.work_units = self.work_units.saturating_add(other.work_units);
    }
}

/// Lightweight stack mark capturing start time and work-unit counter without borrowing a profiler.
#[derive(Debug, Clone, Copy)]
pub struct ProfileMark {
    timer: Timer,
    work_start: u64,
}

impl ProfileMark {
    #[inline]
    #[must_use]
    pub fn start() -> Self {
        Self {
            timer: Timer::start(),
            work_start: crate::work::current(),
        }
    }

    #[inline]
    #[must_use]
    pub fn start_scaled(clock_scale: f64) -> Self {
        Self {
            timer: Timer::start_scaled(clock_scale),
            work_start: crate::work::current(),
        }
    }

    #[inline]
    #[must_use]
    pub fn elapsed(self) -> (f64, u64) {
        (
            self.timer.elapsed_s(),
            crate::work::current().saturating_sub(self.work_start),
        )
    }
}

/// Fixed-array profiler accumulating per-component calls, wall-clock seconds, and work units.
#[derive(Debug, Clone)]
pub struct ComponentProfiler {
    slots: [ComponentProfile; ProfileComponent::COUNT],
}

impl Default for ComponentProfiler {
    fn default() -> Self {
        Self {
            slots: [ComponentProfile::default(); ProfileComponent::COUNT],
        }
    }
}

impl ComponentProfiler {
    #[inline]
    pub fn record(&mut self, comp: ProfileComponent, mark: ProfileMark) {
        let (dt, dw) = mark.elapsed();
        self.record_raw(comp, 1, dt, dw);
    }

    #[inline]
    pub fn record_raw(&mut self, comp: ProfileComponent, calls: u64, time_s: f64, work_units: u64) {
        let slot = &mut self.slots[comp as usize];
        slot.calls = slot.calls.saturating_add(calls);
        slot.time_s += time_s.max(0.0);
        slot.work_units = slot.work_units.saturating_add(work_units);
    }

    /// Records an LP solve under `comp` while splitting out `SafeDual` time and work so
    /// component totals remain non-overlapping.
    #[inline]
    pub fn record_lp_split(
        &mut self,
        comp: ProfileComponent,
        mark: ProfileMark,
        lp_tel: &LpTelemetry,
    ) {
        let (dt, dw) = mark.elapsed();
        self.record_raw_split(comp, 1, dt, dw, lp_tel);
    }

    /// Records raw `(calls, time_s, work_units)` under `comp` while splitting out `SafeDual`
    /// counters recorded in `lp_tel`.
    #[inline]
    pub fn record_raw_split(
        &mut self,
        comp: ProfileComponent,
        calls: u64,
        time_s: f64,
        work_units: u64,
        lp_tel: &LpTelemetry,
    ) {
        let sd_t = lp_tel.safe_dual_time_s.max(0.0);
        let sd_w = lp_tel.safe_dual_work;
        self.record_raw(
            comp,
            calls,
            (time_s - sd_t).max(0.0),
            work_units.saturating_sub(sd_w),
        );
        if lp_tel.safe_dual_calls > 0 {
            self.record_raw(
                ProfileComponent::SafeDual,
                lp_tel.safe_dual_calls,
                sd_t,
                sd_w,
            );
        }
    }

    /// Merges another profiler (e.g., from a parallel worker) into `self`.
    pub fn merge(&mut self, other: &Self) {
        for (dst, src) in self.slots.iter_mut().zip(other.slots.iter()) {
            dst.merge(src);
        }
    }

    /// Returns a single component's accumulated profile.
    #[must_use]
    pub const fn get(&self, comp: ProfileComponent) -> ComponentProfile {
        self.slots[comp as usize]
    }

    /// Serializes all non-zero-call components into a deterministic sorted map.
    #[must_use]
    pub fn to_map(&self) -> BTreeMap<String, ComponentProfile> {
        let mut out = BTreeMap::new();
        for comp in ProfileComponent::ALL {
            let entry = self.slots[comp as usize];
            if entry.calls > 0 {
                out.insert(comp.as_str().to_string(), entry);
            }
        }
        out
    }
}

/// Merges a source profile map into a destination profile map in place.
pub fn merge_profile_maps(
    dst: &mut BTreeMap<String, ComponentProfile>,
    src: &BTreeMap<String, ComponentProfile>,
) {
    for (key, val) in src {
        if val.calls == 0 {
            continue;
        }
        dst.entry(key.clone()).or_default().merge(val);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiler_records_splits_merges_and_omits_zero_entries() {
        let _sess = crate::work::WorkSession::new(None);
        let mut p1 = ComponentProfiler::default();
        let m = ProfileMark::start();
        crate::work::add(120);
        let lp_tel = LpTelemetry {
            safe_dual_calls: 2,
            safe_dual_time_s: 0.0,
            safe_dual_work: 30,
            ..LpTelemetry::default()
        };
        p1.record_lp_split(ProfileComponent::NodeLp, m, &lp_tel);

        let mut p2 = ComponentProfiler::default();
        p2.record_raw(ProfileComponent::Propagation, 3, 0.015, 50);
        p1.merge(&p2);

        let map = p1.to_map();
        assert_eq!(map.len(), 3);
        assert_eq!(
            map.get("node_lp").map(|c| (c.calls, c.work_units)),
            Some((1, 90))
        );
        assert_eq!(
            map.get("safe_dual").map(|c| (c.calls, c.work_units)),
            Some((2, 30))
        );
        assert_eq!(
            map.get("propagation").map(|c| (c.calls, c.work_units)),
            Some((3, 50))
        );
        assert!(!map.contains_key("presolve"));
    }
}
