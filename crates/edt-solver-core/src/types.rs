//! Domain newtypes and invariant-enforcing solver outcome constructors.
//!
//! Encoding mathematical invariants in the Rust type system prevents entire classes of
//! soundness bugs at compile time:
//! - [`ExactLpDual`] cannot be confused with an integer-rounded or inherited [`MipDualBound`]
//!   when performing reduced-cost fixing.
//! - [`MinObj`] and [`OrigObj`] make minimization-space vs. original-space sign conversions
//!   explicit.
//! - [`VerifiedOutcome`] prevents returning `Optimal` without a consistent solution or
//!   `Infeasible` with a primal bound.

use crate::problem::ObjSense;
use crate::solve::Solution;
use crate::stats::SolveStatus;

/// Deterministic `SplitMix64` PRNG (explicitly seeded, zero hidden state).
#[derive(Debug, Clone, Copy)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn gen_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }
}

/// Exact unrounded dual bound from a solved LP relaxation in **original** objective space.
///
/// Only this type is valid for reduced-cost variable fixing alongside LP reduced costs.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct ExactLpDual(pub f64);

impl ExactLpDual {
    /// Returns the raw floating-point bound in original objective space.
    #[must_use]
    pub const fn value(self) -> f64 {
        self.0
    }

    /// Converts into minimization-space objective value.
    #[must_use]
    pub const fn to_min(self, sense: ObjSense) -> MinObj {
        OrigObj(self.0).to_min(sense)
    }

    /// Widens into a general MIP dual bound (one-way: cannot convert back to [`ExactLpDual`]).
    #[must_use]
    pub const fn into_mip_bound(self) -> MipDualBound {
        MipDualBound(self.0)
    }
}

/// Valid MIP dual bound in **original** objective space (may be integer-rounded or parent-inherited).
///
/// Deliberately distinct from [`ExactLpDual`] so rounded/inherited bounds cannot be passed
/// to reduced-cost fixing.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct MipDualBound(pub f64);

impl MipDualBound {
    /// Returns the raw floating-point bound in original objective space.
    #[must_use]
    pub const fn value(self) -> f64 {
        self.0
    }
}

/// Objective value in internal **minimization** space (`-orig` for `Maximize`).
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct MinObj(pub f64);

impl MinObj {
    /// Converts from minimization space back to original problem objective space.
    #[must_use]
    pub const fn to_orig(self, sense: ObjSense) -> OrigObj {
        match sense {
            ObjSense::Minimize => OrigObj(self.0),
            ObjSense::Maximize => OrigObj(-self.0),
        }
    }

    /// Returns the raw minimization-space value.
    #[must_use]
    pub const fn value(self) -> f64 {
        self.0
    }
}

/// Objective value in **original** problem space.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct OrigObj(pub f64);

pub(crate) const ABS_GAP_TOL: f64 = 1e-6;
pub(crate) const REL_GAP_TOL: f64 = 1e-6;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum PrimalBound {
    Verified(f64),
    CutoffOnly(f64),
}

impl PrimalBound {
    #[inline]
    #[must_use]
    pub(crate) const fn min_obj(self) -> f64 {
        match self {
            Self::Verified(v) | Self::CutoffOnly(v) => v,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn verified_min_obj(self) -> Option<f64> {
        match self {
            Self::Verified(v) => Some(v),
            Self::CutoffOnly(_) => None,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn fathoms_min_dual_with_offset(self, dual_min_bound: f64, min_offset: f64) -> bool {
        match self {
            Self::Verified(inc_min) => {
                min_obj_gap_closed_with_offset(inc_min, dual_min_bound, min_offset)
            }
            Self::CutoffOnly(c) => {
                c.is_finite() && dual_min_bound.is_finite() && dual_min_bound >= c - 1e-9
            }
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn cutoff_rejects_candidate(self, cand_min_obj: f64) -> bool {
        matches!(self, Self::CutoffOnly(c) if c.is_finite() && cand_min_obj >= c - 1e-9)
    }

    #[inline]
    #[must_use]
    pub(crate) fn lp_dual_cutoff(self, obj_is_integral: bool) -> f64 {
        match self {
            Self::Verified(b) => {
                if obj_is_integral {
                    b - 0.999
                } else {
                    b - ABS_GAP_TOL * 0.5
                }
            }
            Self::CutoffOnly(c) => c,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn cut_dual_cutoff(self) -> f64 {
        match self {
            Self::Verified(b) => b - 5e-7,
            Self::CutoffOnly(c) => c,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn debug_sol_is_strictly_better(self, dbg_min_obj: f64) -> bool {
        match self {
            Self::Verified(b) => dbg_min_obj < b - 1e-5,
            Self::CutoffOnly(c) => dbg_min_obj < c - 1e-9,
        }
    }
}

#[inline]
#[must_use]
pub(crate) fn min_obj_gap_closed_with_offset(
    inc_min_obj: f64,
    dual_min_bound: f64,
    min_offset: f64,
) -> bool {
    if !inc_min_obj.is_finite() || !dual_min_bound.is_finite() {
        return false;
    }
    let off = if min_offset.is_finite() {
        min_offset
    } else {
        0.0
    };
    let diff = inc_min_obj - dual_min_bound;
    let scale = (inc_min_obj - off).abs().max((dual_min_bound - off).abs());
    let tol = ABS_GAP_TOL.max(REL_GAP_TOL * scale);
    diff <= tol
}

#[inline]
#[must_use]
pub(crate) fn min_obj_gap_closed(inc_min_obj: f64, dual_min_bound: f64) -> bool {
    min_obj_gap_closed_with_offset(inc_min_obj, dual_min_bound, 0.0)
}

impl OrigObj {
    /// Converts from original space into internal minimization space.
    #[must_use]
    pub const fn to_min(self, sense: ObjSense) -> MinObj {
        match sense {
            ObjSense::Minimize => MinObj(self.0),
            ObjSense::Maximize => MinObj(-self.0),
        }
    }

    /// Returns the raw original-space value.
    #[must_use]
    pub const fn value(self) -> f64 {
        self.0
    }
}

/// Non-terminal stop reasons for an incomplete MIP solve.
///
/// Encoding only non-terminal stop reasons prevents representing `Optimal`, `Infeasible`, or
/// `Unbounded` inside a `Stopped` outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    TimeLimit,
    NodeLimit,
    IterationLimit,
    WorkLimit,
    Interrupted,
    Unknown,
}

impl StopReason {
    #[must_use]
    pub const fn into_solve_status(self) -> SolveStatus {
        match self {
            Self::TimeLimit => SolveStatus::TimeLimit,
            Self::NodeLimit => SolveStatus::NodeLimit,
            Self::IterationLimit => SolveStatus::IterationLimit,
            Self::WorkLimit => SolveStatus::WorkLimit,
            Self::Interrupted => SolveStatus::Interrupted,
            Self::Unknown => SolveStatus::Unknown,
        }
    }
}

#[derive(Debug, Clone)]
enum VerifiedOutcomeKind {
    Optimal {
        primal_bound: f64,
        dual_bound: f64,
        solution: Solution,
    },
    Infeasible,
    Unbounded {
        incumbent: Option<(f64, Solution)>,
    },
    Stopped {
        reason: StopReason,
        incumbent: Option<(f64, Solution)>,
        dual_bound: Option<f64>,
    },
}

/// Invariant-enforced terminal outcome of a MIP solve.
///
/// Wraps a private discriminated union so external callers cannot bypass validation or construct
/// contradictory states such as `Optimal` without a solution, `Infeasible` with a primal
/// solution, or `Stopped` carrying `SolveStatus::Optimal`.
#[derive(Debug, Clone)]
pub struct VerifiedOutcome(VerifiedOutcomeKind);

impl VerifiedOutcome {
    fn build_checked(
        sense: ObjSense,
        status: SolveStatus,
        primal_bound: Option<f64>,
        dual_bound: Option<f64>,
        solution: Option<Solution>,
    ) -> (Self, Option<&'static str>) {
        let paired_inc = match (primal_bound, solution) {
            (Some(p), Some(s)) if p.is_finite() => Some((p, s)),
            _ => None,
        };
        let finite_dual = dual_bound.filter(|v| v.is_finite());

        match status {
            SolveStatus::Optimal => {
                let valid = match (paired_inc.as_ref(), finite_dual) {
                    (Some((p, _)), Some(d)) => {
                        let tol = 1e-4 * (1.0 + p.abs().max(d.abs()));
                        match sense {
                            ObjSense::Minimize => d <= *p + tol && (*p - d).abs() <= tol.max(1e-4),
                            ObjSense::Maximize => d >= *p - tol && (d - *p).abs() <= tol.max(1e-4),
                        }
                    }
                    _ => false,
                };
                match (valid, paired_inc, finite_dual) {
                    (true, Some((p, s)), Some(d)) => (
                        Self(VerifiedOutcomeKind::Optimal {
                            primal_bound: p,
                            dual_bound: d,
                            solution: s,
                        }),
                        None,
                    ),
                    (_, incumbent, dual_bound) => (
                        Self(VerifiedOutcomeKind::Stopped {
                            reason: StopReason::Unknown,
                            incumbent,
                            dual_bound,
                        }),
                        Some("inconsistent Optimal outcome"),
                    ),
                }
            }
            SolveStatus::Infeasible => {
                let err = (primal_bound.is_some() || paired_inc.is_some())
                    .then_some("Infeasible outcome must not carry a primal solution");
                (Self(VerifiedOutcomeKind::Infeasible), err)
            }
            SolveStatus::Unbounded => (
                Self(VerifiedOutcomeKind::Unbounded {
                    incumbent: paired_inc,
                }),
                None,
            ),
            SolveStatus::TimeLimit => (
                Self(VerifiedOutcomeKind::Stopped {
                    reason: StopReason::TimeLimit,
                    incumbent: paired_inc,
                    dual_bound: finite_dual,
                }),
                None,
            ),
            SolveStatus::NodeLimit => (
                Self(VerifiedOutcomeKind::Stopped {
                    reason: StopReason::NodeLimit,
                    incumbent: paired_inc,
                    dual_bound: finite_dual,
                }),
                None,
            ),
            SolveStatus::IterationLimit => (
                Self(VerifiedOutcomeKind::Stopped {
                    reason: StopReason::IterationLimit,
                    incumbent: paired_inc,
                    dual_bound: finite_dual,
                }),
                None,
            ),
            SolveStatus::WorkLimit => (
                Self(VerifiedOutcomeKind::Stopped {
                    reason: StopReason::WorkLimit,
                    incumbent: paired_inc,
                    dual_bound: finite_dual,
                }),
                None,
            ),
            SolveStatus::Interrupted => (
                Self(VerifiedOutcomeKind::Stopped {
                    reason: StopReason::Interrupted,
                    incumbent: paired_inc,
                    dual_bound: finite_dual,
                }),
                None,
            ),
            SolveStatus::Unknown => (
                Self(VerifiedOutcomeKind::Stopped {
                    reason: StopReason::Unknown,
                    incumbent: paired_inc,
                    dual_bound: finite_dual,
                }),
                None,
            ),
        }
    }

    /// Validates and constructs a self-consistent terminal outcome.
    ///
    /// In debug / paranoia builds, an inconsistent terminal status panics immediately.
    /// In release builds, an invalid `Optimal` downgrades to `SolveStatus::Unknown` while
    /// preserving any valid verified incumbent so the solver never emits a self-contradictory
    /// optimality claim or discards a proven feasible solution.
    #[must_use]
    pub fn new(
        sense: ObjSense,
        status: SolveStatus,
        primal_bound: Option<f64>,
        dual_bound: Option<f64>,
        solution: Option<Solution>,
    ) -> Self {
        let (outcome, err) =
            Self::build_checked(sense, status, primal_bound, dual_bound, solution);
        debug_assert!(
            err.is_none(),
            "{}: primal={primal_bound:?} dual={dual_bound:?} has_sol={}",
            err.unwrap_or(""),
            outcome.primal_bound().is_some()
        );
        outcome
    }

    /// Validated termination status.
    #[must_use]
    pub const fn status(&self) -> SolveStatus {
        match &self.0 {
            VerifiedOutcomeKind::Optimal { .. } => SolveStatus::Optimal,
            VerifiedOutcomeKind::Infeasible => SolveStatus::Infeasible,
            VerifiedOutcomeKind::Unbounded { .. } => SolveStatus::Unbounded,
            VerifiedOutcomeKind::Stopped { reason, .. } => reason.into_solve_status(),
        }
    }

    /// Non-terminal stop reason when the solve stopped without proving optimality/infeasibility/unboundedness.
    #[must_use]
    pub const fn stop_reason(&self) -> Option<StopReason> {
        match &self.0 {
            VerifiedOutcomeKind::Stopped { reason, .. } => Some(*reason),
            VerifiedOutcomeKind::Optimal { .. }
            | VerifiedOutcomeKind::Infeasible
            | VerifiedOutcomeKind::Unbounded { .. } => None,
        }
    }

    /// Validated primal bound in original objective space.
    #[must_use]
    pub const fn primal_bound(&self) -> Option<f64> {
        match &self.0 {
            VerifiedOutcomeKind::Optimal { primal_bound, .. } => Some(*primal_bound),
            VerifiedOutcomeKind::Infeasible => None,
            VerifiedOutcomeKind::Unbounded { incumbent }
            | VerifiedOutcomeKind::Stopped { incumbent, .. } => match incumbent {
                Some((p, _)) => Some(*p),
                None => None,
            },
        }
    }

    /// Validated dual bound in original objective space.
    #[must_use]
    pub const fn dual_bound(&self) -> Option<f64> {
        match &self.0 {
            VerifiedOutcomeKind::Optimal { dual_bound, .. } => Some(*dual_bound),
            VerifiedOutcomeKind::Infeasible | VerifiedOutcomeKind::Unbounded { .. } => None,
            VerifiedOutcomeKind::Stopped { dual_bound, .. } => *dual_bound,
        }
    }

    /// Consumes the outcome and returns its optional primal solution.
    #[must_use]
    pub fn into_solution(self) -> Option<Solution> {
        match self.0 {
            VerifiedOutcomeKind::Optimal { solution, .. } => Some(solution),
            VerifiedOutcomeKind::Infeasible => None,
            VerifiedOutcomeKind::Unbounded { incumbent }
            | VerifiedOutcomeKind::Stopped { incumbent, .. } => incumbent.map(|(_, s)| s),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn objective_space_newtypes_round_trip() {
        let lp_dual = ExactLpDual(-42.5);
        assert_eq!(lp_dual.to_min(ObjSense::Minimize), MinObj(-42.5));
        assert_eq!(lp_dual.to_min(ObjSense::Maximize), MinObj(42.5));
        assert_eq!(
            lp_dual
                .to_min(ObjSense::Maximize)
                .to_orig(ObjSense::Maximize),
            OrigObj(-42.5)
        );
        assert_eq!(lp_dual.into_mip_bound(), MipDualBound(-42.5));
    }

    #[test]
    fn verified_outcome_accepts_consistent_optimal_and_pairs_solution() {
        let sol = Solution {
            obj_value: 10.0,
            values: vec![1.0],
        };
        let out = VerifiedOutcome::new(
            ObjSense::Minimize,
            SolveStatus::Optimal,
            Some(10.0),
            Some(10.0),
            Some(sol),
        );
        assert_eq!(out.status(), SolveStatus::Optimal);
        assert_eq!(out.primal_bound(), Some(10.0));
        assert_eq!(out.dual_bound(), Some(10.0));
        assert!(out.into_solution().is_some());

        // TimeLimit with primal_bound but missing solution strips orphan primal_bound.
        let tl = VerifiedOutcome::new(
            ObjSense::Minimize,
            SolveStatus::TimeLimit,
            Some(10.0),
            Some(8.0),
            None,
        );
        assert_eq!(tl.status(), SolveStatus::TimeLimit);
        assert_eq!(tl.primal_bound(), None);
        assert_eq!(tl.dual_bound(), Some(8.0));
    }

    #[test]
    #[should_panic(expected = "inconsistent Optimal outcome")]
    fn verified_outcome_rejects_optimal_without_solution_in_debug() {
        let _ = VerifiedOutcome::new(
            ObjSense::Minimize,
            SolveStatus::Optimal,
            Some(10.0),
            Some(10.0),
            None,
        );
    }

    #[test]
    #[should_panic(expected = "inconsistent Optimal outcome")]
    fn verified_outcome_rejects_optimal_with_gap_in_debug() {
        let sol = Solution {
            obj_value: 12.0,
            values: vec![1.0],
        };
        let _ = VerifiedOutcome::new(
            ObjSense::Minimize,
            SolveStatus::Optimal,
            Some(12.0),
            Some(8.0),
            Some(sol),
        );
    }

    #[test]
    fn inconsistent_optimal_downgrade_preserves_verified_incumbent() {
        let sol = Solution {
            obj_value: 12.0,
            values: vec![1.0],
        };
        let (out, err) = VerifiedOutcome::build_checked(
            ObjSense::Minimize,
            SolveStatus::Optimal,
            Some(12.0),
            Some(8.0),
            Some(sol),
        );
        assert!(err.is_some());
        assert_eq!(out.status(), SolveStatus::Unknown);
        assert_eq!(out.stop_reason(), Some(StopReason::Unknown));
        assert_eq!(out.primal_bound(), Some(12.0));
        assert_eq!(out.dual_bound(), Some(8.0));
        let preserved = out.into_solution();
        assert!(preserved.is_some_and(|s| s.values == vec![1.0]));
    }

    #[test]
    fn primal_bound_separates_verified_and_cutoff_only_fathoming_and_offsets() {
        let verified = PrimalBound::Verified(1_000_022.0);
        assert_eq!(verified.verified_min_obj(), Some(1_000_022.0));
        assert!(verified.fathoms_min_dual_with_offset(1_000_021.0, 0.0));
        assert!(!verified.fathoms_min_dual_with_offset(1_000_021.0, 1_000_000.0));
        assert!(verified.fathoms_min_dual_with_offset(1_000_022.0, 1_000_000.0));
        assert!(!verified.cutoff_rejects_candidate(1_000_022.0));
        assert!((verified.lp_dual_cutoff(true) - 1_000_021.001).abs() < 1e-9);
        assert!((verified.cut_dual_cutoff() - (1_000_022.0 - 5e-7)).abs() < 1e-9);

        let cutoff = PrimalBound::CutoffOnly(138.00013);
        assert_eq!(cutoff.verified_min_obj(), None);
        assert!(!cutoff.fathoms_min_dual_with_offset(138.0, 0.0));
        assert!(cutoff.fathoms_min_dual_with_offset(138.00013, 0.0));
        assert!(!cutoff.cutoff_rejects_candidate(138.0));
        assert!(cutoff.cutoff_rejects_candidate(138.00013));
        assert_eq!(cutoff.lp_dual_cutoff(true), 138.00013);
        assert_eq!(cutoff.lp_dual_cutoff(false), 138.00013);
        assert_eq!(cutoff.cut_dual_cutoff(), 138.00013);
        assert!(cutoff.debug_sol_is_strictly_better(138.0));
        assert!(!cutoff.debug_sol_is_strictly_better(138.00013));
    }
}
