//! Live invariant checker (`--features paranoia`) against a known reference solution `x*`.
//!
//! When enabled during Tier 0 tests or bug bisection, every presolve bound change,
//! cut, or branching step can call into `DebugSolution` to detect immediately if a
//! valid reference solution is cut off.

use crate::index::ColIdx;
use crate::lp::LpProblem;
use crate::problem::{MipProblem, ObjSense};

/// Checks under `--features paranoia` that a node containing a strictly better `debug_sol`
/// is not pruned by FBBT, LP infeasibility, dual cutoff, or an invalid dual bound.
pub(crate) fn assert_node_not_pruned(dbg_in_node: bool, context: &str) {
    #[cfg(feature = "paranoia")]
    assert!(
        !dbg_in_node,
        "PARANOIA: {context} pruned a B&B node containing a strictly better debug_sol"
    );
    #[cfg(not(feature = "paranoia"))]
    let _ = (dbg_in_node, context);
}

/// Known reference solution `x*` passed via `--debug-solution` during bug hunting.
#[derive(Debug, Clone)]
pub struct DebugSolution {
    pub values: Vec<f64>,
    pub tol: f64,
    /// Optional original-space unmapped witness used by `min_obj` after presolve
    /// dual reductions or parallel-column merges transform reduced coordinates.
    orig_values: Option<Vec<f64>>,
}

impl DebugSolution {
    #[must_use]
    pub const fn new(values: Vec<f64>, tol: f64) -> Self {
        Self {
            values,
            tol,
            orig_values: None,
        }
    }

    /// Attaches an original-space witness vector used when evaluating `min_obj` on `orig`.
    #[must_use]
    pub fn with_orig_values(mut self, orig_values: Vec<f64>) -> Self {
        self.orig_values = Some(orig_values);
        self
    }

    /// Updates the original-space witness vector in place.
    pub(crate) fn set_orig_values(&mut self, orig_values: Vec<f64>) {
        self.orig_values = Some(orig_values);
    }

    /// Projects this original-space debug solution onto a reduced variable mapping.
    #[must_use]
    pub fn project(&self, reduced_to_orig: &[usize]) -> Self {
        let values = reduced_to_orig
            .iter()
            .map(|&j| self.values.get(j).copied().unwrap_or(0.0))
            .collect();
        Self {
            values,
            tol: self.tol,
            orig_values: None,
        }
    }

    /// Returns the objective of `x*` in canonical minimization form.
    #[must_use]
    pub fn min_obj(&self, orig: &MipProblem) -> f64 {
        let vals = self.orig_values.as_deref().unwrap_or(&self.values);
        let v = orig.eval_obj(vals);
        match orig.obj_sense {
            ObjSense::Minimize => v,
            ObjSense::Maximize => -v,
        }
    }

    /// Returns `true` iff `x*` (projected onto reduced variables) lies inside `[lb, ub]`.
    #[must_use]
    pub fn in_reduced_box(&self, reduced_to_orig: &[usize], lb: &[f64], ub: &[f64]) -> bool {
        for (j, &orig_j) in reduced_to_orig.iter().enumerate() {
            let Some(&val) = self.values.get(orig_j) else {
                continue;
            };
            if val + self.tol < lb[j] || val - self.tol > ub[j] {
                return false;
            }
        }
        true
    }

    /// Asserts (under `--features paranoia`) that `x*` satisfies every bound and row of `lp`.
    ///
    /// # Panics
    /// Panics under `--features paranoia` if `x*` violates any LP bound or row.
    pub fn check_lp_feasible(&self, reduced_to_orig: &[usize], lp: &LpProblem, context: &str) {
        #[cfg(feature = "paranoia")]
        {
            for (j, &orig_j) in reduced_to_orig.iter().enumerate() {
                if let Some(&val) = self.values.get(orig_j) {
                    assert!(
                        val + self.tol >= lp.col_lb[j] && val - self.tol <= lp.col_ub[j],
                        "PARANOIA: {context} bound violation on red_col={j} (orig={orig_j}): x*={val}, bounds=[{}, {}]",
                        lp.col_lb[j],
                        lp.col_ub[j]
                    );
                }
            }
            for r in 0..lp.num_rows {
                let s = lp.row_starts[r];
                let e = lp.row_starts[r + 1];
                let mut act = 0.0_f64;
                for k in s..e {
                    let c = lp.row_cols[k];
                    let orig_j = reduced_to_orig[c];
                    let x = self.values.get(orig_j).copied().unwrap_or(0.0);
                    act += lp.row_vals[k] * x;
                }
                let lhs = lp.row_lhs[r];
                let rhs = lp.row_rhs[r];
                if lhs.is_finite() {
                    let sc = 1.0_f64.max(lhs.abs());
                    assert!(
                        act + self.tol * sc >= lhs,
                        "PARANOIA: {context} row {r} violated LHS: act={act} < lhs={lhs}"
                    );
                }
                if rhs.is_finite() {
                    let sc = 1.0_f64.max(rhs.abs());
                    assert!(
                        act - self.tol * sc <= rhs,
                        "PARANOIA: {context} row {r} violated RHS: act={act} > rhs={rhs}"
                    );
                }
            }
        }
        #[cfg(not(feature = "paranoia"))]
        {
            let _ = (reduced_to_orig, lp, context);
        }
    }

    /// Asserts (under `--features paranoia`) that `x*` still satisfies reduced bounds `[lb, ub]`.
    ///
    /// # Panics
    /// Panics under `--features paranoia` if any reduced variable bound cuts off `x*`.
    pub fn check_reduced_bounds(
        &self,
        reduced_to_orig: &[usize],
        lb: &[f64],
        ub: &[f64],
        context: &str,
    ) {
        #[cfg(feature = "paranoia")]
        {
            for (j, &orig_j) in reduced_to_orig.iter().enumerate() {
                if let Some(&val) = self.values.get(orig_j) {
                    assert!(
                        val + self.tol >= lb[j] && val - self.tol <= ub[j],
                        "PARANOIA: {context} cut off x* on red_col={j} (orig={orig_j}): x*={val}, bounds=[{}, {}]",
                        lb[j],
                        ub[j]
                    );
                }
            }
        }
        #[cfg(not(feature = "paranoia"))]
        {
            let _ = (reduced_to_orig, lb, ub, context);
        }
    }

    /// Asserts (under `--features paranoia`) that a node/root dual bound does not exceed `c^T x*`.
    ///
    /// # Panics
    /// Panics under `--features paranoia` if `min_dual` exceeds `c^T x*` beyond tolerance.
    pub fn check_min_dual(&self, orig: &MipProblem, min_dual: f64, context: &str) {
        #[cfg(feature = "paranoia")]
        {
            let obj = self.min_obj(orig);
            let sc = 1.0_f64.max(obj.abs());
            assert!(
                min_dual <= obj + self.tol * sc,
                "PARANOIA: {context} invalid dual bound {min_dual} > debug_sol min_obj {obj}"
            );
        }
        #[cfg(not(feature = "paranoia"))]
        {
            let _ = (orig, min_dual, context);
        }
    }

    /// Asserts (under `--features paranoia`) that a tightened bound `[lb, ub]` does not cut off `x*`.
    ///
    /// # Panics
    /// Panics under `--features paranoia` if `[lb, ub]` cuts off `x*`.
    pub fn check_var_bound(&self, col: ColIdx, lb: f64, ub: f64, context: &str) {
        #[cfg(feature = "paranoia")]
        {
            if let Some(&val) = self.values.get(col.as_usize()) {
                assert!(
                    val + self.tol >= lb && val - self.tol <= ub,
                    "PARANOIA: {context} cut off debug solution on {col}: x*={val}, new bounds=[{lb}, {ub}]"
                );
            }
        }
        #[cfg(not(feature = "paranoia"))]
        {
            let _ = (col, lb, ub, context);
        }
    }

    /// Asserts (under `--features paranoia`) that a linear cut `sum a_j x_j <= rhs` is satisfied by `x*`.
    ///
    /// # Panics
    /// Panics under `--features paranoia` if the linear cut cuts off `x*`.
    pub fn check_le_cut(&self, cols: &[ColIdx], vals: &[f64], rhs: f64, context: &str) {
        #[cfg(feature = "paranoia")]
        {
            let lhs: f64 = cols
                .iter()
                .zip(vals.iter())
                .filter_map(|(&c, &a)| self.values.get(c.as_usize()).map(|&x| a * x))
                .sum();
            let scale = 1.0_f64.max(rhs.abs());
            assert!(
                lhs <= rhs + self.tol * scale,
                "PARANOIA: {context} cut off debug solution: lhs={lhs} > rhs={rhs}"
            );
        }
        #[cfg(not(feature = "paranoia"))]
        {
            let _ = (cols, vals, rhs, context);
        }
    }

    /// Asserts (under `--features paranoia`) that a linear constraint row is satisfied by `x*`.
    ///
    /// # Panics
    /// Panics under `--features paranoia` if the row cuts off `x*`.
    pub fn check_row(&self, row: &crate::problem::ConstraintRow, context: &str) {
        #[cfg(feature = "paranoia")]
        {
            let act: f64 = row
                .cols
                .iter()
                .zip(row.vals.iter())
                .filter_map(|(&c, &a)| self.values.get(c.as_usize()).map(|&x| a * x))
                .sum();
            if row.lhs.is_finite() {
                let scale = 1.0_f64.max(row.lhs.abs());
                assert!(
                    act + self.tol * scale >= row.lhs,
                    "PARANOIA: {context} row '{}' violated LHS: act={act} < lhs={}",
                    row.name,
                    row.lhs
                );
            }
            if row.rhs.is_finite() {
                let scale = 1.0_f64.max(row.rhs.abs());
                assert!(
                    act - self.tol * scale <= row.rhs,
                    "PARANOIA: {context} row '{}' violated RHS: act={act} > rhs={}",
                    row.name,
                    row.rhs
                );
            }
        }
        #[cfg(not(feature = "paranoia"))]
        {
            let _ = (row, context);
        }
    }

    /// Asserts (under `--features paranoia`) that a bound-disjunction clause
    /// `\/_i (x[c_i] >= b_i  if is_lower else  x[c_i] <= b_i)` is satisfied by `x*`.
    ///
    /// # Panics
    /// Panics under `--features paranoia` if every literal in the disjunction is violated by `x*`.
    pub fn check_bound_disjunction(
        &self,
        reduced_to_orig: &[usize],
        lits: &[(u32, bool, f64)],
        context: &str,
    ) {
        #[cfg(feature = "paranoia")]
        {
            let satisfied = lits.iter().any(|&(c, is_lower, bound)| {
                let Some(&orig_j) = reduced_to_orig.get(c as usize) else {
                    return true;
                };
                let Some(&val) = self.values.get(orig_j) else {
                    return true;
                };
                let sc = 1.0_f64.max(bound.abs());
                if is_lower {
                    val + self.tol * sc >= bound
                } else {
                    val - self.tol * sc <= bound
                }
            });
            assert!(
                satisfied,
                "PARANOIA: {context} bound-disjunction clause cut off debug solution: lits={lits:?}"
            );
        }
        #[cfg(not(feature = "paranoia"))]
        {
            let _ = (reduced_to_orig, lits, context);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_bound_and_cut_pass_paranoia() {
        let dbg = DebugSolution::new(vec![1.0, 2.0], 1e-6);
        dbg.check_var_bound(ColIdx(0), 0.0, 1.0, "test_bound");
        dbg.check_le_cut(&[ColIdx(0), ColIdx(1)], &[2.0, 3.0], 8.0, "test_cut");
    }

    #[cfg(feature = "paranoia")]
    #[test]
    #[should_panic(expected = "PARANOIA: bad_cut cut off debug solution")]
    fn invalid_cut_triggers_paranoia_panic() {
        let dbg = DebugSolution::new(vec![1.0, 2.0], 1e-6);
        dbg.check_le_cut(&[ColIdx(0), ColIdx(1)], &[2.0, 3.0], 7.0, "bad_cut");
    }
}
