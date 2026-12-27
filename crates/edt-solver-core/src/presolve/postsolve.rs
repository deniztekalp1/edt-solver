//! Exact reverse-order postsolve map reconstructing original-space solutions from reduced space.

use std::fmt;

/// Error returned when exact postsolve reconstruction fails (fail-closed).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PostsolveError {
    LengthMismatch,
    NonFiniteCount,
    NonIntegralCount,
    CountOutOfRange,
    TotalMismatch,
}

impl fmt::Display for PostsolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch => f.write_str("reduced solution length mismatch"),
            Self::NonFiniteCount => f.write_str("non-finite aggregated option count"),
            Self::NonIntegralCount => f.write_str("non-integral aggregated option count"),
            Self::CountOutOfRange => f.write_str("aggregated option count out of range"),
            Self::TotalMismatch => f.write_str("aggregated option counts do not sum to row count"),
        }
    }
}

impl std::error::Error for PostsolveError {}

/// Linear variable substitution `x[elim_orig] = offset + sum_k (coeff_k * x[col_k])`
/// recorded during presolve for exact reverse-order postsolve reconstruction.
#[derive(Debug, Clone)]
pub struct LinearSub {
    pub elim_orig: usize,
    pub offset: f64,
    pub terms: Vec<(usize, f64)>,
}

/// Kind of interchangeable row aggregation represented by [`RowAggregationOp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum RowAggKind {
    ExactlyOne,
    AtMostOne,
}

/// Reverses aggregation of `num_rows` interchangeable rows over `num_options` matched options.
///
/// `row_option_cols[r * num_options + opt]` is the original-space column index for row
/// `r in 0..num_rows` and option `opt in 0..num_options`. Row `0` holds the representative
/// count columns `y[opt]`.
#[derive(Debug, Clone)]
pub struct RowAggregationOp {
    pub kind: RowAggKind,
    pub num_rows: usize,
    pub num_options: usize,
    pub row_option_cols: Vec<usize>,
}

impl RowAggregationOp {
    #[inline]
    #[must_use]
    pub fn col(&self, row: usize, opt: usize) -> usize {
        self.row_option_cols[row * self.num_options + opt]
    }
}

/// Single reversible postsolve operation replayed in reverse chronological order.
#[derive(Debug, Clone)]
pub enum PostsolveOp {
    /// Linear variable substitution `x[elim_orig] = offset + sum_k (coeff_k * x[col_k])`.
    Linear(LinearSub),
    /// Reverses a parallel-column merge `z = x[keep_orig] + scale * x[drop_orig]` (`scale > 0`).
    ParallelColSplit {
        keep_orig: usize,
        drop_orig: usize,
        scale: f64,
        keep_lb: f64,
        keep_ub: f64,
        drop_lb: f64,
        drop_ub: f64,
        is_int: bool,
    },
    /// Reverses an exact interchangeable row aggregation.
    RowAggregation(RowAggregationOp),
}

/// Exact mapping from presolved variable indices back to original `MipProblem` variable space.
#[derive(Debug, Clone)]
pub struct PresolveMap {
    pub orig_num_vars: usize,
    /// For each variable in the reduced problem, its original column index.
    pub reduced_to_orig: Vec<usize>,
    /// For each original variable, `Some(val)` if fixed during presolve, else `None`.
    pub fixed_values: Vec<Option<f64>>,
    /// Ordered postsolve operations replayed in reverse during solution reconstruction.
    pub postsolve_ops: Vec<PostsolveOp>,
}

const POSTSOLVE_INT_TOL: f64 = 1e-6;

fn split_parallel_value(
    z: f64,
    scale: f64,
    keep_b: (f64, f64),
    drop_b: (f64, f64),
    is_int: bool,
) -> (f64, f64) {
    let (kl, ku) = keep_b;
    let (dl, du) = drop_b;
    let x1 = if kl.is_finite() && ku.is_finite() && dl.is_finite() && du.is_finite() {
        kl.max(z - scale * du).clamp(kl, ku)
    } else if ku.is_infinite() && dl.is_finite() {
        (z - scale * dl).max(kl)
    } else if kl.is_infinite() && du.is_finite() {
        (z - scale * du).min(ku)
    } else if kl.is_finite() && ku.is_finite() {
        kl
    } else if dl.is_finite() {
        z - scale * dl
    } else if du.is_finite() {
        z - scale * du
    } else {
        z
    };
    let x1 = if is_int {
        x1.round().clamp(kl, ku)
    } else {
        x1.clamp(kl, ku)
    };
    let mut x2 = (z - x1) / scale;
    if is_int {
        x2 = x2.round();
    }
    x2 = x2.clamp(dl, du);
    (x1, x2)
}

fn unmap_row_aggregation_integral(
    op: &RowAggregationOp,
    orig: &mut [f64],
) -> Result<(), PostsolveError> {
    let expected_len = op.num_rows.saturating_mul(op.num_options);
    if op.num_rows == 0 || op.row_option_cols.len() != expected_len {
        return Err(PostsolveError::LengthMismatch);
    }
    let m_f = op.num_rows as f64;
    let mut counts = Vec::with_capacity(op.num_options);
    let mut total = 0usize;
    for opt in 0..op.num_options {
        let c = orig[op.col(0, opt)];
        if !c.is_finite() {
            return Err(PostsolveError::NonFiniteCount);
        }
        let rounded = c.round();
        if (c - rounded).abs() > POSTSOLVE_INT_TOL {
            return Err(PostsolveError::NonIntegralCount);
        }
        if rounded < 0.0 || rounded > m_f {
            return Err(PostsolveError::CountOutOfRange);
        }
        let k = rounded as usize;
        if k > op.num_rows {
            return Err(PostsolveError::CountOutOfRange);
        }
        total = total.checked_add(k).ok_or(PostsolveError::TotalMismatch)?;
        counts.push(k);
    }
    let total_ok = match op.kind {
        RowAggKind::ExactlyOne => total == op.num_rows,
        RowAggKind::AtMostOne => total <= op.num_rows,
    };
    if !total_ok {
        return Err(PostsolveError::TotalMismatch);
    }
    for &col in &op.row_option_cols {
        orig[col] = 0.0;
    }
    let mut row_cursor = 0usize;
    for (opt, &k) in counts.iter().enumerate() {
        for _ in 0..k {
            orig[op.col(row_cursor, opt)] = 1.0;
            row_cursor += 1;
        }
    }
    Ok(())
}

fn unmap_row_aggregation_fractional(
    op: &RowAggregationOp,
    orig: &mut [f64],
) -> Result<(), PostsolveError> {
    let expected_len = op.num_rows.saturating_mul(op.num_options);
    if op.num_rows == 0 || op.row_option_cols.len() != expected_len {
        return Err(PostsolveError::LengthMismatch);
    }
    let m_f = op.num_rows as f64;
    let mut counts = Vec::with_capacity(op.num_options);
    let mut sum = 0.0_f64;
    for opt in 0..op.num_options {
        let c = orig[op.col(0, opt)];
        if !c.is_finite() {
            return Err(PostsolveError::NonFiniteCount);
        }
        if c < -POSTSOLVE_INT_TOL || c > m_f + POSTSOLVE_INT_TOL {
            return Err(PostsolveError::CountOutOfRange);
        }
        sum += c;
        counts.push(c);
    }
    if !sum.is_finite() {
        return Err(PostsolveError::NonFiniteCount);
    }
    let sum_tol = POSTSOLVE_INT_TOL * m_f.max(1.0);
    let sum_ok = match op.kind {
        RowAggKind::ExactlyOne => (sum - m_f).abs() <= sum_tol,
        RowAggKind::AtMostOne => sum >= -sum_tol && sum <= m_f + sum_tol,
    };
    if !sum_ok {
        return Err(PostsolveError::TotalMismatch);
    }
    for r in 0..op.num_rows {
        for (opt, &c) in counts.iter().enumerate() {
            orig[op.col(r, opt)] = c / m_f;
        }
    }
    Ok(())
}

impl PresolveMap {
    fn seed_orig(&self, reduced_vals: &[f64]) -> Result<Vec<f64>, PostsolveError> {
        if reduced_vals.len() != self.reduced_to_orig.len() {
            return Err(PostsolveError::LengthMismatch);
        }
        let mut orig = vec![0.0_f64; self.orig_num_vars];
        for (j, fixed) in self.fixed_values.iter().enumerate() {
            if let Some(val) = fixed {
                orig[j] = *val;
            }
        }
        for (&orig_j, &val) in self.reduced_to_orig.iter().zip(reduced_vals.iter()) {
            orig[orig_j] = val;
        }
        Ok(orig)
    }

    /// Reconstructs a full original-space MIP solution vector, failing closed on any invalid
    /// aggregated count instead of silently repairing it.
    ///
    /// # Errors
    /// Returns [`PostsolveError`] if `reduced_vals.len()` mismatches or any `RowAggregation`
    /// count is non-finite, non-integral, out of range, or fails to sum to `num_rows`.
    pub fn try_unmap_solution(&self, reduced_vals: &[f64]) -> Result<Vec<f64>, PostsolveError> {
        let mut orig = self.seed_orig(reduced_vals)?;
        for op in self.postsolve_ops.iter().rev() {
            match op {
                PostsolveOp::Linear(sub) => {
                    let mut val = sub.offset;
                    for &(col, coeff) in &sub.terms {
                        val += coeff * orig[col];
                    }
                    orig[sub.elim_orig] = val;
                }
                &PostsolveOp::ParallelColSplit {
                    keep_orig,
                    drop_orig,
                    scale,
                    keep_lb,
                    keep_ub,
                    drop_lb,
                    drop_ub,
                    is_int,
                } => {
                    let (x1, x2) = split_parallel_value(
                        orig[keep_orig],
                        scale,
                        (keep_lb, keep_ub),
                        (drop_lb, drop_ub),
                        is_int,
                    );
                    orig[keep_orig] = x1;
                    orig[drop_orig] = x2;
                }
                PostsolveOp::RowAggregation(agg) => {
                    unmap_row_aggregation_integral(agg, &mut orig)?;
                }
            }
        }
        Ok(orig)
    }

    /// Reconstructs a full original-space fractional LP solution vector from reduced space.
    ///
    /// # Errors
    /// Returns [`PostsolveError`] if `reduced_vals.len()` mismatches or any `RowAggregation`
    /// fractional count is non-finite, outside `[-1e-6, num_rows + 1e-6]`, or fails to sum to
    /// `num_rows` within tolerance.
    pub fn try_unmap_fractional(&self, reduced_vals: &[f64]) -> Result<Vec<f64>, PostsolveError> {
        let mut orig = self.seed_orig(reduced_vals)?;
        for op in self.postsolve_ops.iter().rev() {
            match op {
                PostsolveOp::Linear(sub) => {
                    let mut val = sub.offset;
                    for &(col, coeff) in &sub.terms {
                        val += coeff * orig[col];
                    }
                    orig[sub.elim_orig] = val;
                }
                &PostsolveOp::ParallelColSplit {
                    keep_orig,
                    drop_orig,
                    scale,
                    keep_lb,
                    keep_ub,
                    drop_lb,
                    drop_ub,
                    ..
                } => {
                    let (x1, x2) = split_parallel_value(
                        orig[keep_orig],
                        scale,
                        (keep_lb, keep_ub),
                        (drop_lb, drop_ub),
                        false,
                    );
                    orig[keep_orig] = x1;
                    orig[drop_orig] = x2;
                }
                PostsolveOp::RowAggregation(agg) => {
                    unmap_row_aggregation_fractional(agg, &mut orig)?;
                }
            }
        }
        Ok(orig)
    }

    /// Reconstructs a full original-space solution vector from a reduced-space vector.
    ///
    /// Fails closed by returning all `f64::NAN` on any postsolve error so downstream
    /// `verify_original_solution` always rejects invalid reconstructions.
    #[must_use]
    pub fn unmap_solution(&self, reduced_vals: &[f64]) -> Vec<f64> {
        self.try_unmap_solution(reduced_vals)
            .unwrap_or_else(|_| vec![f64::NAN; self.orig_num_vars])
    }

    /// Projects a full original-space solution vector forward into reduced variable space by
    /// replaying `postsolve_ops` in forward chronological order.
    #[must_use]
    pub fn project_to_reduced(&self, orig_vals: &[f64]) -> Option<Vec<f64>> {
        if orig_vals.len() != self.orig_num_vars {
            return None;
        }
        let mut vals = orig_vals.to_vec();
        for op in &self.postsolve_ops {
            match op {
                PostsolveOp::Linear(_) => {}
                &PostsolveOp::ParallelColSplit {
                    keep_orig,
                    drop_orig,
                    scale,
                    ..
                } => {
                    if keep_orig >= vals.len() || drop_orig >= vals.len() {
                        return None;
                    }
                    vals[keep_orig] += scale * vals[drop_orig];
                }
                PostsolveOp::RowAggregation(agg) => {
                    let expected_len = agg.num_rows.checked_mul(agg.num_options)?;
                    if agg.num_rows == 0 || agg.row_option_cols.len() != expected_len {
                        return None;
                    }
                    for opt in 0..agg.num_options {
                        let mut sum = 0.0_f64;
                        for r in 0..agg.num_rows {
                            let c = agg.col(r, opt);
                            sum += *vals.get(c)?;
                        }
                        vals[agg.col(0, opt)] = sum;
                    }
                }
            }
        }
        let mut reduced = Vec::with_capacity(self.reduced_to_orig.len());
        for &orig_j in &self.reduced_to_orig {
            reduced.push(*vals.get(orig_j)?);
        }
        Some(reduced)
    }

    /// Composes `self` (outer `orig -> mid`) with `inner` (`mid -> reduced`) into `orig -> reduced`.
    #[must_use]
    pub fn compose(&self, inner: &Self) -> Self {
        let reduced_to_orig: Vec<usize> = inner
            .reduced_to_orig
            .iter()
            .map(|&mid_j| self.reduced_to_orig[mid_j])
            .collect();
        let mut fixed_values = self.fixed_values.clone();
        for (mid_j, fixed) in inner.fixed_values.iter().enumerate() {
            if let Some(val) = fixed {
                fixed_values[self.reduced_to_orig[mid_j]] = Some(*val);
            }
        }
        let mut postsolve_ops = self.postsolve_ops.clone();
        for op in &inner.postsolve_ops {
            let mapped = match op {
                PostsolveOp::Linear(sub) => PostsolveOp::Linear(LinearSub {
                    elim_orig: self.reduced_to_orig[sub.elim_orig],
                    offset: sub.offset,
                    terms: sub
                        .terms
                        .iter()
                        .map(|&(c, w)| (self.reduced_to_orig[c], w))
                        .collect(),
                }),
                &PostsolveOp::ParallelColSplit {
                    keep_orig,
                    drop_orig,
                    scale,
                    keep_lb,
                    keep_ub,
                    drop_lb,
                    drop_ub,
                    is_int,
                } => PostsolveOp::ParallelColSplit {
                    keep_orig: self.reduced_to_orig[keep_orig],
                    drop_orig: self.reduced_to_orig[drop_orig],
                    scale,
                    keep_lb,
                    keep_ub,
                    drop_lb,
                    drop_ub,
                    is_int,
                },
                PostsolveOp::RowAggregation(agg) => PostsolveOp::RowAggregation(RowAggregationOp {
                    kind: agg.kind,
                    num_rows: agg.num_rows,
                    num_options: agg.num_options,
                    row_option_cols: agg
                        .row_option_cols
                        .iter()
                        .map(|&c| self.reduced_to_orig[c])
                        .collect(),
                }),
            };
            postsolve_ops.push(mapped);
        }
        Self {
            orig_num_vars: self.orig_num_vars,
            reduced_to_orig,
            fixed_values,
            postsolve_ops,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_to_reduced_roundtrips_row_agg_parallel_split_and_linear() {
        // 8 original variables:
        // - x0..x3: 2x2 interchangeable RowAggregation (rows 0,1 x opts 0,1)
        //   row 0: (x0, x1), row 1: (x2, x3) -> aggregated counts stored in x0, x1
        // - x4, x5: ParallelColSplit z = x4 + 2.0 * x5 (keep=4, drop=5)
        // - x6: Linear substitution x6 = 3.0 + 1.0 * x4 (eliminated)
        // - x7: untouched reduced variable
        // Reduced variables correspond to original columns [0, 1, 4, 7].
        let map = PresolveMap {
            orig_num_vars: 8,
            reduced_to_orig: vec![0, 1, 4, 7],
            fixed_values: vec![None; 8],
            postsolve_ops: vec![
                PostsolveOp::Linear(LinearSub {
                    elim_orig: 6,
                    offset: 3.0,
                    terms: vec![(4, 1.0)],
                }),
                PostsolveOp::ParallelColSplit {
                    keep_orig: 4,
                    drop_orig: 5,
                    scale: 2.0,
                    keep_lb: 0.0,
                    keep_ub: 3.0,
                    drop_lb: 0.0,
                    drop_ub: 2.0,
                    is_int: true,
                },
                PostsolveOp::RowAggregation(RowAggregationOp {
                    kind: RowAggKind::ExactlyOne,
                    num_rows: 2,
                    num_options: 2,
                    row_option_cols: vec![0, 1, 2, 3],
                }),
            ],
        };

        // Original feasible assignment:
        // row 0 chooses opt 1 (x0=0, x1=1), row 1 chooses opt 0 (x2=1, x3=0) -> counts [1, 1]
        // x4 = 2.0, x5 = 1.0 -> z = 2.0 + 2.0 * 1.0 = 4.0
        // x6 = 3.0 + x4 = 5.0 (linear op after parallel split? Note forward order: Linear ran
        // BEFORE ParallelColSplit in postsolve_ops, so x6 depended on pre-merge x4, and Linear
        // is a no-op during forward projection.)
        // x7 = 7.0
        let orig = vec![0.0, 1.0, 1.0, 0.0, 2.0, 1.0, 5.0, 7.0];
        let projected = map.project_to_reduced(&orig);
        assert_eq!(projected, Some(vec![1.0, 1.0, 4.0, 7.0]));

        // Unmapping the projected vector back to original space must succeed and preserve
        // aggregated option counts, merged parallel sum, linear relation, and untouched var.
        let Some(red) = projected else {
            return;
        };
        let unmapped = map.try_unmap_solution(&red);
        assert!(unmapped.is_ok(), "unmap failed: {unmapped:?}");
        if let Ok(rec) = unmapped {
            assert!((rec[0] + rec[2] - 1.0).abs() <= 1e-9);
            assert!((rec[1] + rec[3] - 1.0).abs() <= 1e-9);
            assert!((rec[0] + rec[1] - 1.0).abs() <= 1e-9);
            assert!((rec[2] + rec[3] - 1.0).abs() <= 1e-9);
            assert!((rec[4] + 2.0 * rec[5] - 4.0).abs() <= 1e-9);
            assert!((rec[6] - (3.0 + rec[4])).abs() <= 1e-9);
            assert!((rec[7] - 7.0).abs() <= 1e-9);
            // Re-projecting the reconstructed vector yields the exact same reduced vector.
            assert_eq!(map.project_to_reduced(&rec), Some(red));
        }

        // Wrong input length fails closed with None.
        assert_eq!(map.project_to_reduced(&[0.0; 7]), None);
        assert_eq!(map.project_to_reduced(&[0.0; 9]), None);
    }
}
