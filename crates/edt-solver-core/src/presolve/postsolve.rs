//! Exact reverse-order postsolve map reconstructing original-space solutions from reduced space.

use crate::reformulate::Rat128;
use std::fmt;

const POSTSOLVE_INT_TOL: f64 = 1e-6;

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

#[derive(Debug, Clone)]
pub struct BlockWitnessTable {
    pub orig_cols: Vec<usize>,
    /// Flattened `[config_idx * orig_cols.len() + local_col]` feasible integer witnesses.
    pub witnesses: Vec<i64>,
    /// Sparse external-row coefficients `(ext_row_id, [(local_col, coeff)])` for exact forward projection.
    pub ext_row_coeffs: Vec<(usize, Vec<(usize, Rat128)>)>,
}

/// Reverses projection of a family of `blocks.len()` economically equivalent complete blocks
/// represented by `count_slots.len()` integer configuration count variables.
#[derive(Debug, Clone)]
pub struct BlockProjectionOp {
    /// Original-space slots holding configuration counts `y_0, ..., y_{K-1}`.
    pub count_slots: Vec<usize>,
    pub blocks: Vec<BlockWitnessTable>,
    /// Canonical sparse external contribution vector for each configuration `0..K`.
    pub config_ext_contribs: Vec<Vec<(usize, Rat128)>>,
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
    BlockProjection(BlockProjectionOp),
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

fn split_parallel_value(
    z: f64,
    scale: f64,
    keep_b: (f64, f64),
    drop_b: (f64, f64),
    is_int: bool,
) -> (f64, f64) {
    let (kl, ku) = keep_b;
    let (dl, du) = drop_b;
    let raw_x1 = match (
        kl.is_finite(),
        ku.is_finite(),
        dl.is_finite(),
        du.is_finite(),
    ) {
        (true, true, true, true) => kl.max(z - scale * du),
        (_, false, true, _) => (z - scale * dl).max(kl),
        (false, _, _, true) => (z - scale * du).min(ku),
        (true, true, _, _) => kl,
        (_, _, true, _) => z - scale * dl,
        (_, _, _, true) => z - scale * du,
        _ => z,
    };
    let x1 = if is_int { raw_x1.round() } else { raw_x1 }.clamp(kl, ku);
    let raw_x2 = (z - x1) / scale;
    let x2 = if is_int { raw_x2.round() } else { raw_x2 }.clamp(dl, du);
    (x1, x2)
}

fn parse_integral_counts(
    slots: &[usize],
    orig: &[f64],
    num_items: usize,
    kind: RowAggKind,
) -> Result<Vec<usize>, PostsolveError> {
    let m_f = num_items as f64;
    let mut counts = Vec::with_capacity(slots.len());
    let mut total = 0usize;
    for &slot in slots {
        let &c = orig.get(slot).ok_or(PostsolveError::LengthMismatch)?;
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
        if k > num_items {
            return Err(PostsolveError::CountOutOfRange);
        }
        total = total.checked_add(k).ok_or(PostsolveError::TotalMismatch)?;
        counts.push(k);
    }
    let ok = match kind {
        RowAggKind::ExactlyOne => total == num_items,
        RowAggKind::AtMostOne => total <= num_items,
    };
    if !ok {
        return Err(PostsolveError::TotalMismatch);
    }
    Ok(counts)
}

fn parse_fractional_counts(
    slots: &[usize],
    orig: &[f64],
    num_items: usize,
    kind: RowAggKind,
) -> Result<Vec<f64>, PostsolveError> {
    let m_f = num_items as f64;
    let mut counts = Vec::with_capacity(slots.len());
    let mut sum = 0.0_f64;
    for &slot in slots {
        let &c = orig.get(slot).ok_or(PostsolveError::LengthMismatch)?;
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
    let tol = POSTSOLVE_INT_TOL * m_f.max(1.0);
    let ok = match kind {
        RowAggKind::ExactlyOne => (sum - m_f).abs() <= tol,
        RowAggKind::AtMostOne => sum >= -tol && sum <= m_f + tol,
    };
    if !ok {
        return Err(PostsolveError::TotalMismatch);
    }
    Ok(counts)
}

fn unmap_row_aggregation(
    op: &RowAggregationOp,
    orig: &mut [f64],
    integral: bool,
) -> Result<(), PostsolveError> {
    if op.num_rows == 0 || op.row_option_cols.len() != op.num_rows.saturating_mul(op.num_options) {
        return Err(PostsolveError::LengthMismatch);
    }
    let slots = &op.row_option_cols[..op.num_options];
    if integral {
        let counts = parse_integral_counts(slots, orig, op.num_rows, op.kind)?;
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
    } else {
        let counts = parse_fractional_counts(slots, orig, op.num_rows, op.kind)?;
        let inv_m = 1.0 / (op.num_rows as f64);
        for r in 0..op.num_rows {
            for (opt, &c) in counts.iter().enumerate() {
                orig[op.col(r, opt)] = c * inv_m;
            }
        }
    }
    Ok(())
}

fn unmap_block_projection(
    op: &BlockProjectionOp,
    orig: &mut [f64],
    integral: bool,
) -> Result<(), PostsolveError> {
    let m = op.blocks.len();
    let k_len = op.count_slots.len();
    if m == 0 || k_len == 0 {
        return Err(PostsolveError::LengthMismatch);
    }
    crate::work::add((m + k_len).max(1) as u64);
    for blk in &op.blocks {
        if blk.witnesses.len() != k_len.saturating_mul(blk.orig_cols.len()) {
            return Err(PostsolveError::LengthMismatch);
        }
    }
    if integral {
        let counts = parse_integral_counts(&op.count_slots, orig, m, RowAggKind::ExactlyOne)?;
        let mut blk_idx = 0usize;
        crate::work::add((m + k_len).max(1) as u64);
        for (cfg_idx, &cnt) in counts.iter().enumerate() {
            for _ in 0..cnt {
                let blk = &op.blocks[blk_idx];
                let base = cfg_idx * blk.orig_cols.len();
                for (local_j, &orig_col) in blk.orig_cols.iter().enumerate() {
                    *orig
                        .get_mut(orig_col)
                        .ok_or(PostsolveError::LengthMismatch)? =
                        blk.witnesses[base + local_j] as f64;
                }
                blk_idx += 1;
            }
        }
    } else {
        let counts = parse_fractional_counts(&op.count_slots, orig, m, RowAggKind::ExactlyOne)?;
        let m_f = m as f64;
        crate::work::add((m + k_len).max(1) as u64);
        for blk in &op.blocks {
            let d = blk.orig_cols.len();
            for (local_j, &orig_col) in blk.orig_cols.iter().enumerate() {
                let acc: f64 = counts
                    .iter()
                    .enumerate()
                    .map(|(cfg_idx, &c)| (c / m_f) * (blk.witnesses[cfg_idx * d + local_j] as f64))
                    .sum();
                *orig
                    .get_mut(orig_col)
                    .ok_or(PostsolveError::LengthMismatch)? = acc;
            }
        }
    }
    Ok(())
}

fn project_block_projection_forward(op: &BlockProjectionOp, vals: &mut [f64]) -> Option<()> {
    let k_len = op.count_slots.len();
    if op.blocks.is_empty() || k_len == 0 {
        return None;
    }
    let mut counts = vec![0usize; k_len];
    let mut local_vals = Vec::new();
    let mut contrib = Vec::new();
    for blk in &op.blocks {
        let d = blk.orig_cols.len();
        if blk.witnesses.len() != k_len.checked_mul(d)? {
            return None;
        }
        local_vals.clear();
        for &c in &blk.orig_cols {
            let &raw = vals.get(c)?;
            let rounded = raw.round();
            if !raw.is_finite() || (raw - rounded).abs() > POSTSOLVE_INT_TOL {
                return None;
            }
            local_vals.push(rounded as i64);
        }
        let matched = if op.config_ext_contribs.len() == k_len {
            contrib.clear();
            for (ext_row, terms) in &blk.ext_row_coeffs {
                let mut acc = Rat128::ZERO;
                for &(local_j, coeff) in terms {
                    acc = acc.checked_add(coeff.checked_mul_i64(*local_vals.get(local_j)?)?)?;
                }
                if !acc.is_zero() {
                    contrib.push((*ext_row, acc));
                }
            }
            op.config_ext_contribs
                .iter()
                .position(|c| c.as_slice() == contrib.as_slice())
        } else {
            None
        }
        .or_else(|| {
            (0..k_len).find(|&cfg_idx| {
                &blk.witnesses[cfg_idx * d..(cfg_idx + 1) * d] == local_vals.as_slice()
            })
        })?;
        counts[matched] += 1;
    }
    crate::work::add((op.blocks.len() + k_len).max(1) as u64);
    for (&slot, &cnt) in op.count_slots.iter().zip(counts.iter()) {
        *vals.get_mut(slot)? = cnt as f64;
    }
    Some(())
}

impl PresolveMap {
    fn unmap_inner(
        &self,
        reduced_vals: &[f64],
        integral: bool,
    ) -> Result<Vec<f64>, PostsolveError> {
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
        for op in self.postsolve_ops.iter().rev() {
            match op {
                PostsolveOp::Linear(sub) => {
                    let val: f64 = sub.offset
                        + sub
                            .terms
                            .iter()
                            .map(|&(col, coeff)| coeff * orig[col])
                            .sum::<f64>();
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
                        integral && is_int,
                    );
                    orig[keep_orig] = x1;
                    orig[drop_orig] = x2;
                }
                PostsolveOp::RowAggregation(agg) => {
                    unmap_row_aggregation(agg, &mut orig, integral)?;
                }
                PostsolveOp::BlockProjection(bp) => {
                    unmap_block_projection(bp, &mut orig, integral)?;
                }
            }
        }
        Ok(orig)
    }

    /// Reconstructs a full original-space MIP solution vector, failing closed on any invalid
    /// aggregated count instead of silently repairing it.
    ///
    /// # Errors
    /// Returns [`PostsolveError`] if `reduced_vals.len()` mismatches or any aggregated count is invalid.
    pub fn try_unmap_solution(&self, reduced_vals: &[f64]) -> Result<Vec<f64>, PostsolveError> {
        self.unmap_inner(reduced_vals, true)
    }

    /// Reconstructs a full original-space fractional LP solution vector from reduced space.
    ///
    /// # Errors
    /// Returns [`PostsolveError`] if `reduced_vals.len()` mismatches or any fractional count is invalid.
    pub fn try_unmap_fractional(&self, reduced_vals: &[f64]) -> Result<Vec<f64>, PostsolveError> {
        self.unmap_inner(reduced_vals, false)
    }

    /// Reconstructs a full original-space solution vector from a reduced-space vector.
    /// Fails closed by returning all `f64::NAN` on any postsolve error.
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
                    let drop_v = *vals.get(drop_orig)?;
                    *vals.get_mut(keep_orig)? += scale * drop_v;
                }
                PostsolveOp::RowAggregation(agg) => {
                    let expected_len = agg.num_rows.checked_mul(agg.num_options)?;
                    if agg.num_rows == 0 || agg.row_option_cols.len() != expected_len {
                        return None;
                    }
                    for opt in 0..agg.num_options {
                        let mut sum = 0.0_f64;
                        for r in 0..agg.num_rows {
                            sum += *vals.get(agg.col(r, opt))?;
                        }
                        vals[agg.col(0, opt)] = sum;
                    }
                }
                PostsolveOp::BlockProjection(bp) => {
                    project_block_projection_forward(bp, &mut vals)?;
                }
            }
        }
        self.reduced_to_orig
            .iter()
            .map(|&orig_j| vals.get(orig_j).copied())
            .collect()
    }

    /// Composes `self` (outer `orig -> mid`) with `inner` (`mid -> reduced`) into `orig -> reduced`.
    #[must_use]
    pub fn compose(&self, inner: &Self) -> Self {
        let map_col = |mid_j: usize| self.reduced_to_orig[mid_j];
        let reduced_to_orig: Vec<usize> =
            inner.reduced_to_orig.iter().copied().map(map_col).collect();
        let mut fixed_values = self.fixed_values.clone();
        for (mid_j, fixed) in inner.fixed_values.iter().enumerate() {
            if let Some(val) = fixed {
                fixed_values[map_col(mid_j)] = Some(*val);
            }
        }
        let mut postsolve_ops = self.postsolve_ops.clone();
        for op in &inner.postsolve_ops {
            let mapped = match op {
                PostsolveOp::Linear(sub) => PostsolveOp::Linear(LinearSub {
                    elim_orig: map_col(sub.elim_orig),
                    offset: sub.offset,
                    terms: sub.terms.iter().map(|&(c, w)| (map_col(c), w)).collect(),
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
                    keep_orig: map_col(keep_orig),
                    drop_orig: map_col(drop_orig),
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
                    row_option_cols: agg.row_option_cols.iter().copied().map(map_col).collect(),
                }),
                PostsolveOp::BlockProjection(bp) => {
                    PostsolveOp::BlockProjection(BlockProjectionOp {
                        count_slots: bp.count_slots.iter().copied().map(map_col).collect(),
                        blocks: bp
                            .blocks
                            .iter()
                            .map(|blk| BlockWitnessTable {
                                orig_cols: blk.orig_cols.iter().copied().map(map_col).collect(),
                                witnesses: blk.witnesses.clone(),
                                ext_row_coeffs: blk.ext_row_coeffs.clone(),
                            })
                            .collect(),
                        config_ext_contribs: bp.config_ext_contribs.clone(),
                    })
                }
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

        let orig = vec![0.0, 1.0, 1.0, 0.0, 2.0, 1.0, 5.0, 7.0];
        let projected = map.project_to_reduced(&orig);
        assert_eq!(projected, Some(vec![1.0, 1.0, 4.0, 7.0]));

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
            assert_eq!(map.project_to_reduced(&rec), Some(red));
        }

        assert_eq!(map.project_to_reduced(&[0.0; 7]), None);
        assert_eq!(map.project_to_reduced(&[0.0; 9]), None);
    }

    #[test]
    fn block_projection_unmap_fractional_project_and_fail_closed() {
        let bp = BlockProjectionOp {
            count_slots: vec![0, 1],
            blocks: vec![
                BlockWitnessTable {
                    orig_cols: vec![0, 1],
                    witnesses: vec![0, 0, 1, 0],
                    ext_row_coeffs: vec![(0, vec![(0, Rat128::ONE), (1, Rat128::from_i64(2))])],
                },
                BlockWitnessTable {
                    orig_cols: vec![2],
                    witnesses: vec![0, 1],
                    ext_row_coeffs: vec![(0, vec![(0, Rat128::ONE)])],
                },
            ],
            config_ext_contribs: vec![vec![], vec![(0, Rat128::ONE)]],
        };
        let map = PresolveMap {
            orig_num_vars: 4,
            reduced_to_orig: vec![0, 1, 3],
            fixed_values: vec![None; 4],
            postsolve_ops: vec![PostsolveOp::BlockProjection(bp)],
        };
        let orig = vec![0.0, 0.0, 1.0, 5.0];
        assert_eq!(map.project_to_reduced(&orig), Some(vec![1.0, 1.0, 5.0]));
        assert_eq!(
            map.try_unmap_solution(&[1.0, 1.0, 5.0]),
            Ok(vec![0.0, 0.0, 1.0, 5.0])
        );
        assert_eq!(
            map.try_unmap_fractional(&[0.5, 1.5, 5.0]),
            Ok(vec![0.75, 0.0, 0.75, 5.0])
        );
        assert_eq!(
            map.try_unmap_solution(&[f64::NAN, 1.0, 5.0]),
            Err(PostsolveError::NonFiniteCount)
        );
        assert_eq!(
            map.try_unmap_solution(&[0.5, 1.5, 5.0]),
            Err(PostsolveError::NonIntegralCount)
        );
        assert_eq!(
            map.try_unmap_solution(&[-1.0, 3.0, 5.0]),
            Err(PostsolveError::CountOutOfRange)
        );
        assert_eq!(
            map.try_unmap_solution(&[1.0, 0.0, 5.0]),
            Err(PostsolveError::TotalMismatch)
        );
    }
}
