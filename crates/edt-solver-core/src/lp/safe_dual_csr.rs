//! Sparse CSR and dense CSC evaluation helpers for Neumaier-Shcherbina safe dual certification.

use crate::lp::safe_dual::{
    SafeDualColStats, SafeDualInput, compute_reduced_cost_interval_fast, finalize_col_safe_term,
};

pub(super) fn compute_plain_unscaled_rc(
    input: &SafeDualInput<'_>,
    row_duals: &[f64],
    use_sparse_csr: bool,
    active_nnz: usize,
) -> Vec<f64> {
    let n = input.obj.len();
    let mut rc = input.obj.to_vec();
    if use_sparse_csr {
        for (r, &y) in row_duals.iter().enumerate() {
            if y == 0.0 {
                continue;
            }
            for pos in input.row_starts[r]..input.row_starts[r + 1] {
                rc[input.row_cols[pos] as usize] -= input.row_vals[pos] * y;
            }
        }
        crate::work::add((n + row_duals.len() + active_nnz).max(1) as u64);
    } else {
        for (j, slot) in rc.iter_mut().enumerate().take(n) {
            let (s, e) = (input.col_starts[j], input.col_starts[j + 1]);
            let mut sum = *slot;
            for p in s..e {
                let y = row_duals[input.col_rows[p]];
                if y != 0.0 {
                    sum -= input.col_vals[p] * y;
                }
            }
            *slot = sum;
        }
        crate::work::add((n + row_duals.len() + input.col_vals.len()).max(1) as u64);
    }
    rc
}

pub(super) fn eval_safe_dual_sparse_csr(
    input: &SafeDualInput<'_>,
    row_duals: &[f64],
    reduced_costs: &mut [f64],
    bound: &mut Option<f64>,
    col_stats: &mut SafeDualColStats,
    work: &mut u64,
) {
    const MAX_FAST_TERMS: usize = 10_000_000;
    let num_cols = input.obj.len();
    let mut sum = input.obj.to_vec();
    let mut abs_sum: Vec<f64> = input.obj.iter().map(|v| v.abs()).collect();
    let mut counts = vec![0usize; num_cols];
    for (row, &dual) in row_duals.iter().enumerate() {
        if dual == 0.0 {
            continue;
        }
        for pos in input.row_starts[row]..input.row_starts[row + 1] {
            let col = input.row_cols[pos] as usize;
            let coeff = input.row_vals[pos];
            if !coeff.is_finite() {
                counts[col] = usize::MAX;
                continue;
            }
            if coeff == 0.0 {
                continue;
            }
            let prod = (-coeff) * dual;
            sum[col] += prod;
            abs_sum[col] += prod.abs();
            counts[col] = counts[col].saturating_add(1);
        }
    }
    for (col, rc_slot) in reduced_costs.iter_mut().enumerate().take(num_cols) {
        let count = counts[col];
        let fast = if !input.obj[col].is_finite()
            || count > MAX_FAST_TERMS
            || !sum[col].is_finite()
            || !abs_sum[col].is_finite()
        {
            None
        } else if count == 0 {
            Some((sum[col], sum[col], sum[col]))
        } else {
            let err = ((count + 2) as f64) * 1.15e-16 * abs_sum[col]
                + ((count + 1) as f64) * f64::MIN_POSITIVE;
            let d_lo = (sum[col] - err).next_down();
            let d_hi = (sum[col] + err).next_up();
            (d_lo.is_finite() && d_hi.is_finite()).then_some((sum[col], d_lo, d_hi))
        };
        *rc_slot = finalize_col_safe_term(input, row_duals, col, fast, bound, col_stats, work);
    }
}

pub(super) fn eval_safe_dual_dense(
    input: &SafeDualInput<'_>,
    row_duals: &[f64],
    all_duals_finite: bool,
    reduced_costs: &mut [f64],
    bound: &mut Option<f64>,
    col_stats: &mut SafeDualColStats,
    work: &mut u64,
) {
    let num_cols = input.obj.len();
    for (col, rc_slot) in reduced_costs.iter_mut().enumerate().take(num_cols) {
        let (start, end) = (input.col_starts[col], input.col_starts[col + 1]);
        let fast = if all_duals_finite {
            compute_reduced_cost_interval_fast(
                input.obj[col],
                &input.col_rows[start..end],
                &input.col_vals[start..end],
                row_duals,
            )
        } else {
            None
        };
        *rc_slot = finalize_col_safe_term(input, row_duals, col, fast, bound, col_stats, work);
    }
}

#[cfg(feature = "paranoia")]
pub(super) fn paranoia_crosscheck_sparse_vs_dense(
    input: &SafeDualInput<'_>,
    row_duals: &[f64],
    sparse_rc: &[f64],
    sparse_bound: Option<f64>,
) {
    let mut dense_rc = vec![0.0_f64; input.obj.len()];
    let mut dense_bound = Some(input.min_obj_offset).filter(|v| v.is_finite());
    let mut dense_stats = SafeDualColStats::default();
    let mut dummy_work = 0u64;
    eval_safe_dual_dense(
        input,
        row_duals,
        true,
        &mut dense_rc,
        &mut dense_bound,
        &mut dense_stats,
        &mut dummy_work,
    );
    match (sparse_bound, dense_bound) {
        (Some(sb), Some(db)) => {
            let tol = 1e-8 * (1.0 + db.abs().max(sb.abs()));
            assert!(
                (sb - db).abs() <= tol,
                "PARANOIA safe_dual sparse/dense bound mismatch: sparse={sb}, dense={db}"
            );
        }
        (None, None) => {}
        (sb, db) => {
            assert_eq!(
                sb.is_some(),
                db.is_some(),
                "PARANOIA safe_dual sparse/dense presence mismatch: sparse={sb:?}, dense={db:?}"
            );
        }
    }
    for (col, (&sr, &dr)) in sparse_rc.iter().zip(dense_rc.iter()).enumerate() {
        let tol = 1e-8 * (1.0 + dr.abs().max(sr.abs()));
        assert!(
            (sr - dr).abs() <= tol,
            "PARANOIA safe_dual sparse/dense rc mismatch on col {col}: sparse={sr}, dense={dr}"
        );
    }
}
