//! Dual-feasibility invariant and termination guard for Dual Simplex Phase II.
//!
//! **Invariant.** Between pivots every nonbasic reduced cost has the sign its bound requires, for
//! the current working costs. The Harris ratio test may step past a breakpoint by up to its
//! tolerance; the working cost of each overshot variable is then shifted so its reduced cost is
//! exactly zero. Under fixed working costs no pivot or bound flip can then lower the dual
//! objective. Without the shift, a later bound flip on a wrong-sign variable lowers it, and the
//! basis can cycle even in exact arithmetic. Shifts are removed before any `Optimal` is returned.
//!
//! **Termination.** There are finitely many (basis, nonbasic bound) states, so an endless run must
//! repeat one, and a repeat proves that the pivots in between gained nothing. On the first repeat
//! before cost perturbation has been tried (when perturbation is allowed), [`ProgressGuard`]
//! returns [`Progress::TriggerPerturb`] so the solver can break degeneracy with Koberstein cost
//! perturbation while keeping DSE pricing, Harris ratio testing, and BFRT active. If a state
//! repeats after perturbation was already tried (or when perturbation is disallowed),
//! [`ProgressGuard`] switches the solve to Bland's rule with an exact ratio test, no bound flips
//! and no new perturbation, which cannot cycle in exact arithmetic. A repeat in that mode can only
//! come from rounding and is reported as a numerical error.

use std::collections::BTreeSet;

use crate::lp::dual_simplex::{DualSimplexSolver, PhaseResult};
use crate::lp::{VarStatus, VarStatusKind, default_nonbasic_status};

/// What a newly reached state says about progress.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Progress {
    /// State not seen before, or its repeat was answered by switching to Bland's rule.
    Continue,
    /// First repeated state before perturbation has been tried; caller should perturb costs.
    TriggerPerturb,
    /// State repeated under Bland's rule: rounding errors dominate.
    Exhausted,
}

/// Detects repeated (basis, nonbasic bound) states within one Phase II run.
///
/// States are compared by a 64-bit Zobrist hash. A collision can at worst switch to Bland's rule
/// early or report a numerical error; it can never produce a wrong status or bound.
#[derive(Debug, Default)]
pub(super) struct ProgressGuard {
    seen: BTreeSet<u64>,
    hash: u64,
    /// Refactorization count at which `hash` was last rebuilt (repairs there may change the basis).
    synced_at: Option<u64>,
    bland: bool,
    perturbed_before: bool,
    cleaned_under_bland: bool,
}

impl ProgressGuard {
    /// Whether the solve must use Bland's rule from now on.
    pub(super) fn bland(&self) -> bool {
        self.bland
    }

    /// The first perturbation starts a new problem, whose path may revisit earlier states. Later
    /// ones keep the history, so the number of states recorded stays finite.
    pub(super) fn on_perturbation(&mut self) {
        if !self.perturbed_before {
            self.perturbed_before = true;
            self.seen.clear();
        }
    }

    /// Called when the true costs are restored at a candidate optimum. Under Bland's rule only
    /// rounding-level shifts can follow, so a second cleanup means rounding errors dominate.
    pub(super) fn on_cleanup(&mut self) -> Progress {
        if self.bland {
            if self.cleaned_under_bland {
                return Progress::Exhausted;
            }
            self.cleaned_under_bland = true;
            self.seen.clear();
        }
        Progress::Continue
    }

    /// Forces the next [`Self::record`] to rebuild the hash after an untracked status change.
    pub(super) fn invalidate(&mut self) {
        self.synced_at = None;
    }

    fn toggle(&mut self, var: usize, at_upper: bool) {
        self.hash ^= zobrist_key(var, at_upper);
    }

    /// Tracks the bound flips that are about to be applied.
    pub(super) fn on_flips(&mut self, flips: &[usize]) {
        for &j in flips {
            self.toggle(j, false);
            self.toggle(j, true);
        }
    }

    /// Tracks `entering` leaving its bound and `leaving` settling on one.
    pub(super) fn on_pivot(&mut self, entering: (usize, VarStatus), leaving: (usize, VarStatus)) {
        for (v, st) in [entering, leaving] {
            if let Some(at_upper) = bound_side(st) {
                self.toggle(v, at_upper);
            }
        }
    }

    /// Records the state reached by the last pivot.
    pub(super) fn record(
        &mut self,
        statuses: &[VarStatus],
        refactorizations: u64,
        allow_perturb: bool,
    ) -> Progress {
        if self.synced_at != Some(refactorizations) {
            self.synced_at = Some(refactorizations);
            self.hash = 0;
            for (v, &st) in statuses.iter().enumerate() {
                if let Some(at_upper) = bound_side(st) {
                    self.toggle(v, at_upper);
                }
            }
        }
        if self.seen.insert(self.hash) {
            return Progress::Continue;
        }
        if self.bland {
            return Progress::Exhausted;
        }
        if !self.perturbed_before && allow_perturb {
            return Progress::TriggerPerturb;
        }
        self.bland = true;
        self.seen.clear();
        Progress::Continue
    }
}

/// Bound a nonbasic variable sits at (`Some(true)` = upper); `None` for basic variables.
fn bound_side(st: VarStatus) -> Option<bool> {
    match st.kind() {
        VarStatusKind::Basic(_) => None,
        VarStatusKind::AtUpper => Some(true),
        VarStatusKind::AtLower | VarStatusKind::Fixed | VarStatusKind::Zero => Some(false),
    }
}

/// Pseudo-random key of one (variable, bound) pair: the standard `SplitMix64` finalizer.
fn zobrist_key(var: usize, at_upper: bool) -> u64 {
    let mut z = ((var as u64) << 1 | u64::from(at_upper)).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Status of a nonbasic variable whose bounds or reduced cost may have changed since `prev`.
///
/// `prev` is part of the basis, not a hint: where `|d| <= dual_tol` both bounds are dual feasible,
/// so only the stored position says which vertex the basis stands for. The position is given up
/// only if its bound no longer exists or `d` clearly requires the other one.
#[must_use]
pub(super) fn carried_nonbasic_status(
    l: f64,
    u: f64,
    d: f64,
    dual_tol: f64,
    prev: VarStatus,
) -> VarStatus {
    let st = default_nonbasic_status(l, u, d);
    let both_bounds =
        matches!(st, VarStatus::AT_LOWER | VarStatus::AT_UPPER) && l.is_finite() && u.is_finite();
    let has_position = matches!(prev, VarStatus::AT_LOWER | VarStatus::AT_UPPER);
    if both_bounds && has_position && d.abs() <= dual_tol {
        prev
    } else {
        st
    }
}

impl DualSimplexSolver {
    /// Runs Dual Simplex Phase II on the current `lb`, `ub`, `cost`.
    ///
    /// Exits that prove nothing about the working costs (cutoff, infeasibility, limits) may leave
    /// them shifted; the true costs are restored here and the stale duals marked for recomputation.
    pub(super) fn run_dual_phase_ii(
        &mut self,
        allow_perturb: bool,
        dual_cutoff: Option<f64>,
        obj_override: Option<&[f64]>,
        is_probe: bool,
    ) -> PhaseResult {
        let mut saved_cost = None;
        let res = self.dual_phase_ii_loop(
            allow_perturb,
            dual_cutoff,
            obj_override,
            is_probe,
            &mut saved_cost,
        );
        if let Some(true_cost) = saved_cost {
            self.cost = true_cost;
            self.cost_dirty = true;
        }
        res
    }

    /// Re-establishes the invariant for one variable, saving the true costs on the first shift.
    fn shift_wrong_sign(&mut self, v: usize, saved_cost: &mut Option<Vec<f64>>) {
        let d = self.reduced_costs[v];
        let wrong_sign = match self.var_status[v].kind() {
            VarStatusKind::AtLower => d < 0.0,
            VarStatusKind::AtUpper => d > 0.0,
            VarStatusKind::Zero => d != 0.0,
            VarStatusKind::Basic(_) | VarStatusKind::Fixed => false,
        };
        if wrong_sign {
            if saved_cost.is_none() {
                *saved_cost = Some(self.cost.clone());
            }
            self.cost[v] -= d;
            self.reduced_costs[v] = 0.0;
        }
    }

    /// Updates the reduced costs of the pivot row for a dual step of length `lambda`.
    ///
    /// The invariant held before the step, so it can only break where a reduced cost changes sign
    /// or where a bound was just flipped. `flips_buf` already lists the flipped variables; the
    /// sign changes are appended to it, which spares [`Self::shift_after_step`] a second pass.
    pub(super) fn step_reduced_costs(&mut self, lambda: f64) {
        for &j in &self.row_alpha_idx {
            let before = self.reduced_costs[j];
            let after = before - lambda * self.row_alpha_vals[j];
            self.reduced_costs[j] = after;
            if before * after <= 0.0 && after != 0.0 {
                self.flips_buf.push(j);
            }
        }
    }

    /// Re-establishes the invariant for the variables collected by the last step.
    pub(super) fn shift_after_step(&mut self, saved_cost: &mut Option<Vec<f64>>) {
        for i in 0..self.flips_buf.len() {
            self.shift_wrong_sign(self.flips_buf[i], saved_cost);
        }
    }

    /// Re-establishes the invariant after reduced costs were recomputed.
    ///
    /// Only violations that an `Optimal` exit would also accept are absorbed. A larger one is not
    /// a ratio-test overshoot but a basis that is not dual feasible, which must stay visible.
    pub(super) fn shift_all_signs(&mut self, saved_cost: &mut Option<Vec<f64>>) {
        let accepted = self.dual_tol() * 10.0;
        if self.sift.active {
            let n = self.model.num_cols();
            let total = self.model.num_total();
            for i in 0..self.sift.work_cols.len() {
                let v = self.sift.work_cols[i];
                if self.reduced_costs[v].abs() <= accepted {
                    self.shift_wrong_sign(v, saved_cost);
                }
            }
            for v in n..total {
                if self.reduced_costs[v].abs() <= accepted {
                    self.shift_wrong_sign(v, saved_cost);
                }
            }
            return;
        }
        for v in 0..self.model.num_total() {
            if self.reduced_costs[v].abs() <= accepted {
                self.shift_wrong_sign(v, saved_cost);
            }
        }
    }

    /// Repairs ONLY strictly dual-infeasible bounded nonbasic variables (`|d| > dual_tol`),
    /// leaving all dual-degenerate (`|d| <= dual_tol`) variables at their current bounds so
    /// primal feasibility of an unperturbed basis is preserved.
    pub(super) fn repair_dual_infeas_nonbasic(&mut self) {
        let d_tol = self.dual_tol();
        if self.sift.active {
            let n = self.model.num_cols();
            let total = self.model.num_total();
            for i in 0..self.sift.work_cols.len() {
                let v = self.sift.work_cols[i];
                self.repair_single_nonbasic(v, d_tol);
            }
            for v in n..total {
                self.repair_single_nonbasic(v, d_tol);
            }
            return;
        }
        for v in 0..self.model.num_total() {
            self.repair_single_nonbasic(v, d_tol);
        }
    }

    #[inline]
    fn repair_single_nonbasic(&mut self, v: usize, d_tol: f64) {
        match self.var_status[v] {
            VarStatus::AT_LOWER
                if self.ub[v].is_finite()
                    && (self.ub[v] - self.lb[v]).abs() > 1e-12
                    && self.reduced_costs[v] < -d_tol =>
            {
                self.set_var_status(v, VarStatus::AT_UPPER);
            }
            VarStatus::AT_UPPER
                if self.lb[v].is_finite()
                    && (self.ub[v] - self.lb[v]).abs() > 1e-12
                    && self.reduced_costs[v] > d_tol =>
            {
                self.set_var_status(v, VarStatus::AT_LOWER);
            }
            _ => {}
        }
    }

    pub(super) fn has_unbounded_dual_infeas(&self, d_tol: f64) -> bool {
        let check_var = |v: usize| -> bool {
            let d = self.reduced_costs[v];
            match self.var_status[v].kind() {
                VarStatusKind::AtLower => d < -d_tol && !self.ub[v].is_finite(),
                VarStatusKind::AtUpper => d > d_tol && !self.lb[v].is_finite(),
                VarStatusKind::Zero => d.abs() > d_tol,
                VarStatusKind::Basic(_) | VarStatusKind::Fixed => false,
            }
        };
        if self.sift.active {
            let n = self.model.num_cols();
            for &v in &self.sift.work_cols {
                if check_var(v) {
                    return true;
                }
            }
            for v in n..self.model.num_total() {
                if check_var(v) {
                    return true;
                }
            }
            return false;
        }
        for v in 0..self.model.num_total() {
            if check_var(v) {
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn carried_status_gives_up_the_position_only_when_it_must() {
        const INF: f64 = f64::INFINITY;
        const TOL: f64 = 1e-7;
        let (lo, up) = (VarStatus::AT_LOWER, VarStatus::AT_UPPER);
        let (fixed, zero) = (VarStatus::FIXED, VarStatus::ZERO);
        let cases = [
            // Zero within tolerance, either rounding sign: keep the position.
            ((0.0, 1.0), 0.0, up, up),
            ((0.0, 1.0), 1e-12, up, up),
            ((0.0, 1.0), -1e-12, lo, lo),
            ((0.0, 1.0), TOL, up, up),
            // Clearly wrong side: move.
            ((0.0, 1.0), 1.0, up, lo),
            ((0.0, 1.0), -1.0, lo, up),
            // The bound it sat at is gone, or both are.
            ((0.0, INF), 0.0, up, lo),
            ((-INF, 1.0), 0.0, lo, up),
            ((-INF, INF), 0.0, up, zero),
            // Fixed now: one point only.
            ((1.0, 1.0), 0.0, up, fixed),
            // No stored position (was fixed or free): choose by the sign of the reduced cost.
            ((0.0, 1.0), 0.0, fixed, lo),
            ((0.0, 1.0), -1.0, fixed, up),
            ((0.0, 1.0), 0.0, zero, lo),
        ];
        for ((l, u), d, prev, want) in cases {
            let got = carried_nonbasic_status(l, u, d, TOL, prev);
            assert_eq!(got, want, "[{l}, {u}] d={d} prev={prev:?}");
        }
    }

    #[test]
    fn guard_switches_to_bland_on_a_repeat_when_perturb_disallowed_and_gives_up_on_the_next() {
        let start = [
            VarStatus::AT_LOWER,
            VarStatus::AT_UPPER,
            VarStatus::basic(0),
        ];
        let after = [
            VarStatus::basic(0),
            VarStatus::AT_UPPER,
            VarStatus::AT_LOWER,
        ];
        let mut guard = ProgressGuard::default();
        for expected_bland in [false, true] {
            assert_eq!(guard.record(&start, 0, false), Progress::Continue);
            guard.on_pivot((0, start[0]), (2, after[2]));
            assert_eq!(guard.record(&after, 0, false), Progress::Continue);
            assert_eq!(guard.bland(), expected_bland);
            guard.on_pivot((2, after[2]), (0, start[0]));
            if !expected_bland {
                assert_eq!(guard.record(&start, 0, false), Progress::Continue);
                assert!(
                    guard.bland(),
                    "a repeated state with allow_perturb=false must switch to Bland's rule"
                );
            }
        }
        assert_eq!(guard.record(&start, 0, false), Progress::Exhausted);
    }

    #[test]
    fn guard_triggers_perturbation_before_bland_when_allowed() {
        let start = [
            VarStatus::AT_LOWER,
            VarStatus::AT_UPPER,
            VarStatus::basic(0),
        ];
        let after = [
            VarStatus::basic(0),
            VarStatus::AT_UPPER,
            VarStatus::AT_LOWER,
        ];
        let mut guard = ProgressGuard::default();

        // First cycle before perturbation: must request perturbation without locking into Bland.
        assert_eq!(guard.record(&start, 0, true), Progress::Continue);
        guard.on_pivot((0, start[0]), (2, after[2]));
        assert_eq!(guard.record(&after, 0, true), Progress::Continue);
        guard.on_pivot((2, after[2]), (0, start[0]));
        assert_eq!(guard.record(&start, 0, true), Progress::TriggerPerturb);
        assert!(
            !guard.bland(),
            "first repeat when !perturbed_before && allow_perturb must not lock into Bland's rule"
        );

        // Caller applies cost perturbation and notifies guard.
        guard.on_perturbation();
        assert_eq!(guard.record(&start, 0, false), Progress::Continue);
        assert!(!guard.bland());

        // Second cycle after perturbation: must now escalate to Bland's rule.
        guard.on_pivot((0, start[0]), (2, after[2]));
        assert_eq!(guard.record(&after, 0, true), Progress::Continue);
        guard.on_pivot((2, after[2]), (0, start[0]));
        assert_eq!(guard.record(&start, 0, true), Progress::Continue);
        assert!(
            guard.bland(),
            "a repeated state after perturbation must switch to Bland's rule"
        );

        // Third cycle under Bland's rule: must report Exhausted.
        assert_eq!(guard.record(&start, 0, true), Progress::Continue);
        guard.on_pivot((0, start[0]), (2, after[2]));
        assert_eq!(guard.record(&after, 0, true), Progress::Continue);
        guard.on_pivot((2, after[2]), (0, start[0]));
        assert_eq!(guard.record(&start, 0, true), Progress::Exhausted);
    }

    #[test]
    fn incremental_hash_equals_rebuilt_hash() {
        let before = [
            VarStatus::AT_LOWER,
            VarStatus::AT_UPPER,
            VarStatus::basic(0),
            VarStatus::AT_LOWER,
        ];
        let after = [
            VarStatus::basic(0),
            VarStatus::AT_LOWER,
            VarStatus::AT_UPPER,
            VarStatus::AT_UPPER,
        ];
        let mut tracked = ProgressGuard::default();
        assert_eq!(tracked.record(&before, 0, true), Progress::Continue);
        tracked.on_flips(&[1, 3]);
        tracked.on_pivot((0, before[0]), (2, after[2]));
        let mut rebuilt = ProgressGuard::default();
        assert_eq!(rebuilt.record(&after, 0, true), Progress::Continue);
        assert_eq!(tracked.hash, rebuilt.hash);
    }
}
