use crate::cuts::{Cut, CutScope};
use crate::lp::LpProblem;

pub(super) type CutBucketKey = (usize, u64);

pub(super) fn cut_norm(cut: &Cut) -> f64 {
    if cut.norm > 1e-12 {
        cut.norm
    } else {
        cut.vals.iter().map(|v| v * v).sum::<f64>().sqrt()
    }
}

pub(super) fn bucket_key(cols: &[usize], vals: &[f64], norm: f64) -> CutBucketKey {
    let inv = 1.0 / norm.max(1e-12);
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for (&c, &v) in cols.iter().zip(vals.iter()) {
        let q = (v * inv * 1e4).round() as i64;
        h ^= c as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
        h ^= q as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    (cols.len(), h)
}

pub(super) fn approx_coeffs_match(
    cols_a: &[usize],
    vals_a: &[f64],
    norm_a: f64,
    cols_b: &[usize],
    vals_b: &[f64],
    norm_b: f64,
) -> bool {
    if cols_a != cols_b {
        return false;
    }
    let inv_a = 1.0 / norm_a.max(1e-12);
    let inv_b = 1.0 / norm_b.max(1e-12);
    vals_a
        .iter()
        .zip(vals_b.iter())
        .all(|(&a, &b)| (a * inv_a - b * inv_b).abs() <= 1e-9)
}

pub(super) fn exact_implies(
    target_cols: &[usize],
    target_vals: &[f64],
    target_rhs: f64,
    src_cols: &[usize],
    src_vals: &[f64],
    src_rhs: f64,
) -> bool {
    target_cols == src_cols && target_vals == src_vals && src_rhs <= target_rhs
}

pub(super) fn exact_identical(
    cols_a: &[usize],
    vals_a: &[f64],
    rhs_a: f64,
    cols_b: &[usize],
    vals_b: &[f64],
    rhs_b: f64,
) -> bool {
    exact_implies(cols_a, vals_a, rhs_a, cols_b, vals_b, rhs_b)
        && exact_implies(cols_b, vals_b, rhs_b, cols_a, vals_a, rhs_a)
}

pub(super) fn merge_more_general_scope(a: CutScope, b: CutScope) -> CutScope {
    match (a, b) {
        (CutScope::Global, _) | (_, CutScope::Global) => CutScope::Global,
        (
            CutScope::CutoffDependent { cutoff_min_obj: ca },
            CutScope::CutoffDependent { cutoff_min_obj: cb },
        ) => CutScope::CutoffDependent {
            cutoff_min_obj: ca.max(cb),
        },
        (s, _) => s,
    }
}

pub(super) fn row_le_slack(lp: &LpProblem, row: usize, primal: &[f64]) -> f64 {
    let start = lp.row_starts[row];
    let end = lp.row_starts[row + 1];
    let mut act = 0.0;
    for k in start..end {
        act += lp.row_vals[k] * primal.get(lp.row_cols[k]).copied().unwrap_or(0.0);
    }
    lp.row_rhs[row] - act
}
