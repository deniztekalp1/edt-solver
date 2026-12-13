//! Live invariant checker (`--features paranoia`) against a known reference solution `x*`.
//!
//! When enabled during Tier 0 tests or bug bisection, every presolve bound change,
//! cut, or branching step can call into `DebugSolution` to detect immediately if a
//! valid reference solution is cut off.

use crate::index::ColIdx;

/// Known reference solution `x*` passed via `--debug-solution` during bug hunting.
#[derive(Debug, Clone)]
pub struct DebugSolution {
    pub values: Vec<f64>,
    pub tol: f64,
}

impl DebugSolution {
    #[must_use]
    pub const fn new(values: Vec<f64>, tol: f64) -> Self {
        Self { values, tol }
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
        }
    }

    /// Asserts (under `--features paranoia`) that a tightened bound `[lb, ub]` does not cut off `x*`.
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
