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

#[inline]
#[must_use]
pub(crate) fn min_obj_gap_closed(inc_min_obj: f64, dual_min_bound: f64) -> bool {
    if !inc_min_obj.is_finite() || !dual_min_bound.is_finite() {
        return false;
    }
    let diff = inc_min_obj - dual_min_bound;
    let tol = ABS_GAP_TOL.max(REL_GAP_TOL * inc_min_obj.abs().max(dual_min_bound.abs()));
    diff <= tol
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

/// Invariant-enforced terminal outcome of a MIP solve.
///
/// Constructing this enum validates status/bound/solution self-consistency so contradictory
/// outputs (such as `Optimal` with no primal solution or crossed dual/primal bounds) are
/// caught before leaving `edt-solver-core`.
#[derive(Debug, Clone)]
pub struct VerifiedOutcome {
    status: SolveStatus,
    primal_bound: Option<f64>,
    dual_bound: Option<f64>,
    solution: Option<Solution>,
}

impl VerifiedOutcome {
    /// Validates and constructs a self-consistent terminal outcome.
    ///
    /// In debug / paranoia builds, an inconsistent terminal status panics immediately.
    /// In release builds, an invalid `Optimal` downgrades to `SolveStatus::Unknown` so
    /// the solver never emits a self-contradictory optimality claim.
    #[must_use]
    pub fn new(
        sense: ObjSense,
        status: SolveStatus,
        primal_bound: Option<f64>,
        dual_bound: Option<f64>,
        solution: Option<Solution>,
    ) -> Self {
        let (status, primal_bound, dual_bound, solution) = match status {
            SolveStatus::Optimal => {
                let valid = match (primal_bound, dual_bound, solution.as_ref()) {
                    (Some(p), Some(d), Some(_)) if p.is_finite() && d.is_finite() => {
                        let tol = 1e-4 * (1.0 + p.abs().max(d.abs()));
                        match sense {
                            ObjSense::Minimize => d <= p + tol && (p - d).abs() <= tol.max(1e-4),
                            ObjSense::Maximize => d >= p - tol && (d - p).abs() <= tol.max(1e-4),
                        }
                    }
                    _ => false,
                };
                debug_assert!(
                    valid,
                    "inconsistent Optimal outcome: primal={primal_bound:?} dual={dual_bound:?} has_sol={}",
                    solution.is_some()
                );
                if valid {
                    (SolveStatus::Optimal, primal_bound, dual_bound, solution)
                } else {
                    (SolveStatus::Unknown, primal_bound, dual_bound, solution)
                }
            }
            SolveStatus::Infeasible => {
                debug_assert!(
                    primal_bound.is_none() && solution.is_none(),
                    "Infeasible outcome must not carry a primal solution"
                );
                (SolveStatus::Infeasible, None, None, None)
            }
            SolveStatus::Unbounded => (SolveStatus::Unbounded, primal_bound, None, solution),
            SolveStatus::TimeLimit
            | SolveStatus::NodeLimit
            | SolveStatus::IterationLimit
            | SolveStatus::WorkLimit
            | SolveStatus::Interrupted
            | SolveStatus::Unknown => {
                // Keep primal_bound and solution strictly paired.
                let (p, s) = match (primal_bound, solution) {
                    (Some(pv), Some(sv)) if pv.is_finite() => (Some(pv), Some(sv)),
                    _ => (None, None),
                };
                let d = dual_bound.filter(|v| v.is_finite());
                (status, p, d, s)
            }
        };
        Self {
            status,
            primal_bound,
            dual_bound,
            solution,
        }
    }

    /// Validated termination status.
    #[must_use]
    pub const fn status(&self) -> SolveStatus {
        self.status
    }

    /// Validated primal bound in original objective space.
    #[must_use]
    pub const fn primal_bound(&self) -> Option<f64> {
        self.primal_bound
    }

    /// Validated dual bound in original objective space.
    #[must_use]
    pub const fn dual_bound(&self) -> Option<f64> {
        self.dual_bound
    }

    /// Consumes the outcome and returns its optional primal solution.
    #[must_use]
    pub fn into_solution(self) -> Option<Solution> {
        self.solution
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
}
