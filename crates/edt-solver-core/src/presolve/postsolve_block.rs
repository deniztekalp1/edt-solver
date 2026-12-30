//! Reversible postsolve operations for complete small-block projections.

use crate::presolve::postsolve::{POSTSOLVE_INT_TOL, PostsolveError};
use crate::reformulate::Rat128;

/// Per-block witness table for reversing a complete small-block projection.
#[derive(Debug, Clone)]
pub struct BlockWitnessTable {
    /// Original-space column indices belonging to this block.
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
    /// Per-block witness tables (supports heterogeneous internal block representations).
    pub blocks: Vec<BlockWitnessTable>,
    /// Canonical sparse external contribution vector for each configuration `0..K`.
    pub config_ext_contribs: Vec<Vec<(usize, Rat128)>>,
}

pub(super) fn unmap_block_projection_integral(
    op: &BlockProjectionOp,
    orig: &mut [f64],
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
    let m_f = m as f64;
    let mut counts = Vec::with_capacity(k_len);
    let mut total = 0usize;
    for &slot in &op.count_slots {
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
        let cnt = rounded as usize;
        if cnt > m {
            return Err(PostsolveError::CountOutOfRange);
        }
        total = total
            .checked_add(cnt)
            .ok_or(PostsolveError::TotalMismatch)?;
        counts.push(cnt);
    }
    if total != m {
        return Err(PostsolveError::TotalMismatch);
    }
    let mut blk_idx = 0usize;
    crate::work::add((m + k_len).max(1) as u64);
    for (cfg_idx, &cnt) in counts.iter().enumerate() {
        for _ in 0..cnt {
            let blk = &op.blocks[blk_idx];
            let d = blk.orig_cols.len();
            let base = cfg_idx * d;
            for (local_j, &orig_col) in blk.orig_cols.iter().enumerate() {
                let dst = orig
                    .get_mut(orig_col)
                    .ok_or(PostsolveError::LengthMismatch)?;
                *dst = blk.witnesses[base + local_j] as f64;
            }
            blk_idx += 1;
        }
    }
    Ok(())
}

pub(super) fn unmap_block_projection_fractional(
    op: &BlockProjectionOp,
    orig: &mut [f64],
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
    let m_f = m as f64;
    let mut counts = Vec::with_capacity(k_len);
    let mut sum = 0.0_f64;
    for &slot in &op.count_slots {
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
    if (sum - m_f).abs() > POSTSOLVE_INT_TOL * m_f.max(1.0) {
        return Err(PostsolveError::TotalMismatch);
    }
    crate::work::add((m + k_len).max(1) as u64);
    for blk in &op.blocks {
        let d = blk.orig_cols.len();
        for (local_j, &orig_col) in blk.orig_cols.iter().enumerate() {
            let mut acc = 0.0_f64;
            for (cfg_idx, &c) in counts.iter().enumerate() {
                acc += (c / m_f) * (blk.witnesses[cfg_idx * d + local_j] as f64);
            }
            let dst = orig
                .get_mut(orig_col)
                .ok_or(PostsolveError::LengthMismatch)?;
            *dst = acc;
        }
    }
    Ok(())
}

pub(super) fn project_block_projection_forward(
    op: &BlockProjectionOp,
    vals: &mut [f64],
) -> Option<()> {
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
            if !raw.is_finite() {
                return None;
            }
            let rounded = raw.round();
            if (raw - rounded).abs() > POSTSOLVE_INT_TOL {
                return None;
            }
            local_vals.push(rounded as i64);
        }
        let matched = if op.config_ext_contribs.len() == k_len {
            contrib.clear();
            for (ext_row, terms) in &blk.ext_row_coeffs {
                let mut acc = Rat128::ZERO;
                for &(local_j, coeff) in terms {
                    let term = coeff.checked_mul_i64(*local_vals.get(local_j)?)?;
                    acc = acc.checked_add(term)?;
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

pub(super) fn compose_block_projection(
    bp: &BlockProjectionOp,
    outer_reduced_to_orig: &[usize],
) -> BlockProjectionOp {
    BlockProjectionOp {
        count_slots: bp
            .count_slots
            .iter()
            .map(|&c| outer_reduced_to_orig[c])
            .collect(),
        blocks: bp
            .blocks
            .iter()
            .map(|blk| BlockWitnessTable {
                orig_cols: blk
                    .orig_cols
                    .iter()
                    .map(|&c| outer_reduced_to_orig[c])
                    .collect(),
                witnesses: blk.witnesses.clone(),
                ext_row_coeffs: blk.ext_row_coeffs.clone(),
            })
            .collect(),
        config_ext_contribs: bp.config_ext_contribs.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::presolve::postsolve::{PostsolveOp, PresolveMap};

    fn hetero_map() -> PresolveMap {
        // Block 0: 2 cols (0, 1) with ext row 0 coeff [1, 2]; witnesses for cfg 0->[0,0], cfg 1->[1,0]
        // Block 1: 1 col (2) with ext row 0 coeff [1]; witnesses for cfg 0->[0], cfg 1->[1]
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
        PresolveMap {
            orig_num_vars: 4,
            reduced_to_orig: vec![0, 1, 3],
            fixed_values: vec![None; 4],
            postsolve_ops: vec![PostsolveOp::BlockProjection(bp)],
        }
    }

    #[test]
    fn block_projection_unmap_fractional_project_and_fail_closed() {
        let map = hetero_map();
        let orig = vec![0.0, 0.0, 1.0, 5.0];
        let red = map.project_to_reduced(&orig);
        assert_eq!(red, Some(vec![1.0, 1.0, 5.0]));

        let unmapped = map.try_unmap_solution(&[1.0, 1.0, 5.0]);
        assert_eq!(unmapped, Ok(vec![0.0, 0.0, 1.0, 5.0]));

        let frac = map.try_unmap_fractional(&[0.5, 1.5, 5.0]);
        assert_eq!(frac, Ok(vec![0.75, 0.0, 0.75, 5.0]));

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
