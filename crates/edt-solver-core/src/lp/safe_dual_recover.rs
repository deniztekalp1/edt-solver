//! Dual-certificate recovery helpers (BTRAN shift + radial scaling) with O(#unbounded) pre-filtering.

use crate::lp::safe_dual::{
    SafeDualInput, SafeDualScratch, clamp_row_dual, compute_reduced_cost_interval,
    compute_reduced_cost_interval_fast, eval_unscaled_rc_and_safe_dual_into, term_bound_down,
};

#[cfg(test)]
use crate::lp::safe_dual::SafeDualCertificate;

/// Basis and scaling context for dual-certificate recovery.
pub(crate) struct RecoverBasis<'a> {
    pub(crate) base_duals: &'a [f64],
    pub(crate) base_rc: Option<&'a [f64]>,
    pub(crate) basic_vars: &'a [usize],
    pub(crate) col_scale: &'a [f64],
    pub(crate) row_scale: &'a [f64],
}

#[inline]
fn col_base_rc(
    input: &SafeDualInput<'_>,
    base_duals: &[f64],
    base_rc: Option<&[f64]>,
    j: usize,
) -> f64 {
    if let Some(rc) = base_rc {
        return rc[j];
    }
    let (s, e) = (input.col_starts[j], input.col_starts[j + 1]);
    let mut sum = input.obj[j];
    for p in s..e {
        let y = base_duals[input.col_rows[p]];
        if y != 0.0 {
            sum -= input.col_vals[p] * y;
        }
    }
    sum
}

/// O(#unbounded + m) pre-filter rejecting candidate dual vectors before paying for an O(nnz)
/// full evaluation. Checks every row dual and every unbounded column (with exact interval fallback
/// when the fast enclosure straddles zero).
fn precheck_unbounded_candidate(
    input: &SafeDualInput<'_>,
    shifted_duals: &[f64],
    unbounded_cols: &[usize],
) -> bool {
    let mut work = shifted_duals.len() as u64;
    for (r, &y) in shifted_duals.iter().enumerate() {
        if !y.is_finite() {
            crate::work::add(work.max(1));
            return false;
        }
        if y != 0.0 && term_bound_down(y, input.row_lhs[r], input.row_rhs[r]).is_none() {
            crate::work::add(work.max(1));
            return false;
        }
    }
    for &j in unbounded_cols {
        let (s, e) = (input.col_starts[j], input.col_starts[j + 1]);
        work = work.saturating_add((e - s) as u64 + 1);
        let lb = input.col_lb[j];
        let ub = input.col_ub[j];
        let fast = compute_reduced_cost_interval_fast(
            input.obj[j],
            &input.col_rows[s..e],
            &input.col_vals[s..e],
            shifted_duals,
        );
        let fast_ok = fast.is_some_and(|(_, d_lo, d_hi)| {
            term_bound_down(d_lo, lb, ub).is_some() && term_bound_down(d_hi, lb, ub).is_some()
        });
        if fast_ok {
            continue;
        }
        let needs_exact = fast.is_none_or(|(_, d_lo, d_hi)| d_lo <= 0.0 && d_hi >= 0.0);
        if !needs_exact {
            crate::work::add(work.max(1));
            return false;
        }
        work = work.saturating_add((e - s) as u64 + 1);
        let exact = compute_reduced_cost_interval(
            input.obj[j],
            &input.col_rows[s..e],
            &input.col_vals[s..e],
            shifted_duals,
        );
        let exact_ok = exact.is_some_and(|(_, d_lo, d_hi)| {
            term_bound_down(d_lo, lb, ub).is_some() && term_bound_down(d_hi, lb, ub).is_some()
        });
        if !exact_ok {
            crate::work::add(work.max(1));
            return false;
        }
    }
    crate::work::add(work.max(1));
    true
}

fn try_radial_safe_dual_into(
    input: &SafeDualInput<'_>,
    basis: &RecoverBasis<'_>,
    unbounded_cols: &[usize],
    shifted_duals: &mut Vec<f64>,
    need_rc: bool,
    scratch: &mut SafeDualScratch,
) -> Option<f64> {
    const MAX_ALPHA: f64 = 1e-3;
    let base_duals = basis.base_duals;
    let base_rc = basis.base_rc;
    let mut req = 0.0_f64;
    let mut max_alpha = MAX_ALPHA;

    // Check unbounded columns first so impossible dual cones reject in O(#unbounded).
    for &j in unbounded_cols {
        let lb = input.col_lb[j];
        let ub = input.col_ub[j];
        let rc = col_base_rc(input, base_duals, base_rc, j);
        let obj = input.obj[j];
        if !rc.is_finite() || !obj.is_finite() {
            return None;
        }
        if term_bound_down(rc, lb, ub).is_none() {
            let need = if lb.is_finite() && !ub.is_finite() && rc < 0.0 && obj > 0.0 {
                (-rc) / obj
            } else if !lb.is_finite() && ub.is_finite() && rc > 0.0 && obj < 0.0 {
                rc / (-obj)
            } else {
                return None;
            };
            if !need.is_finite() {
                return None;
            }
            req = req.max(need);
        } else if lb.is_finite() && !ub.is_finite() && obj < 0.0 {
            max_alpha = max_alpha.min(rc / (rc - obj));
        } else if !lb.is_finite() && ub.is_finite() && obj > 0.0 {
            max_alpha = max_alpha.min((-rc) / (obj - rc));
        } else if !lb.is_finite() && !ub.is_finite() && obj != 0.0 {
            return None;
        }
    }
    if req > max_alpha || max_alpha <= 0.0 {
        return None;
    }

    if let Some(rc_slice) = base_rc {
        for j in 0..input.obj.len() {
            if !rc_slice[j].is_finite() || !input.obj[j].is_finite() {
                return None;
            }
        }
    } else if !base_duals.iter().all(|y| y.is_finite()) || !input.obj.iter().all(|c| c.is_finite())
    {
        return None;
    }

    let candidates = if req > 0.0 {
        let base = req.max(1e-12);
        [base * 2.0, base * 8.0]
    } else {
        [1e-12, 1e-9]
    };
    shifted_duals.resize(base_duals.len(), 0.0);
    for alpha in candidates {
        if alpha > max_alpha {
            continue;
        }
        let scale = 1.0 - alpha;
        for i in 0..base_duals.len() {
            shifted_duals[i] =
                clamp_row_dual(scale * base_duals[i], input.row_lhs[i], input.row_rhs[i]);
        }
        if !precheck_unbounded_candidate(input, shifted_duals, unbounded_cols) {
            continue;
        }
        let (bound, _) =
            eval_unscaled_rc_and_safe_dual_into(input, shifted_duals, true, need_rc, scratch);
        if let Some(b) = bound {
            scratch.row_duals.resize(shifted_duals.len(), 0.0);
            scratch.row_duals.copy_from_slice(shifted_duals);
            return Some(b);
        }
    }
    None
}

/// Populates the BTRAN right-hand side `dy` for one-sided basic unbounded variables.
/// Returns `(any_rhs, all_pure_scale)` where `all_pure_scale` indicates that the `eps = 1e-7`
/// RHS is identically `1000.0 * dy`, allowing the second BTRAN solve to be reused by scaling.
fn build_btran_shift_rhs(
    input: &SafeDualInput<'_>,
    basis: &RecoverBasis<'_>,
    eps: f64,
    check_pure_scale: bool,
    dy: &mut [f64],
) -> (bool, bool) {
    let n = input.obj.len();
    dy.fill(0.0);
    let mut any_rhs = false;
    let mut all_pure_scale = check_pure_scale;
    for (p, &v) in basis.basic_vars.iter().enumerate() {
        if v >= n {
            continue;
        }
        let lb_fin = input.col_lb[v].is_finite();
        let ub_fin = input.col_ub[v].is_finite();
        if !(lb_fin ^ ub_fin) {
            continue;
        }
        let rc_v = col_base_rc(input, basis.base_duals, basis.base_rc, v);
        let abs_c = 1.0 + input.obj[v].abs();
        let scale_mag = eps * abs_c;
        let max_shift = 1e-4 * abs_c;
        if lb_fin && !ub_fin {
            if rc_v <= scale_mag {
                let neg_rc_4 = (-rc_v).max(0.0) * 4.0;
                let shift = scale_mag.max(neg_rc_4);
                if shift <= max_shift {
                    dy[p] = -shift * basis.col_scale[v];
                    any_rhs = true;
                    if neg_rc_4 > scale_mag || 1e-7 * abs_c > max_shift {
                        all_pure_scale = false;
                    }
                } else {
                    all_pure_scale = false;
                }
            } else if rc_v <= 1e-7 * abs_c {
                all_pure_scale = false;
            }
        } else if rc_v >= -scale_mag {
            let pos_rc_4 = rc_v.max(0.0) * 4.0;
            let shift = scale_mag.max(pos_rc_4);
            if shift <= max_shift {
                dy[p] = shift * basis.col_scale[v];
                any_rhs = true;
                if pos_rc_4 > scale_mag || 1e-7 * abs_c > max_shift {
                    all_pure_scale = false;
                }
            } else {
                all_pure_scale = false;
            }
        } else if rc_v >= -1e-7 * abs_c {
            all_pure_scale = false;
        }
    }
    (any_rhs, all_pure_scale)
}

fn col_compensated_rc(input: &SafeDualInput<'_>, duals: &[f64], col: usize) -> f64 {
    let (start, end) = (input.col_starts[col], input.col_starts[col + 1]);
    let mut sum = input.obj[col];
    let mut comp = 0.0_f64;
    for pos in start..end {
        let neg_a = -input.col_vals[pos];
        let y_row = duals[input.col_rows[pos]];
        if y_row == 0.0 {
            continue;
        }
        let prod = neg_a * y_row;
        let prod_err = neg_a.mul_add(y_row, -prod);
        let next = sum + prod;
        let delta = next - sum;
        let sum_err = (sum - (next - delta)) + (prod - delta);
        sum = next;
        comp += prod_err + sum_err;
    }
    sum + comp
}

fn try_free_var_refinement_into(
    input: &SafeDualInput<'_>,
    basis: &RecoverBasis<'_>,
    unbounded_cols: &[usize],
    bufs: (&mut Vec<f64>, &mut Vec<f64>),
    need_rc: bool,
    scratch: &mut SafeDualScratch,
    btran_dense: &mut impl FnMut(&mut [f64]),
) -> Option<f64> {
    let (dy, shifted_duals) = bufs;
    let m = basis.base_duals.len();
    let n = input.obj.len();
    let has_basic_free = basis
        .basic_vars
        .iter()
        .any(|&v| v < n && !input.col_lb[v].is_finite() && !input.col_ub[v].is_finite());
    if !has_basic_free {
        return None;
    }
    dy.resize(m, 0.0);
    let mut any_rhs = false;
    for (p, &v) in basis.basic_vars.iter().enumerate() {
        let r_p = if v < n {
            col_compensated_rc(input, basis.base_duals, v) * basis.col_scale[v]
        } else {
            let row = v - n;
            basis.base_duals[row] / basis.row_scale[row]
        };
        if r_p != 0.0 && r_p.is_finite() {
            dy[p] = r_p;
            any_rhs = true;
        } else {
            dy[p] = 0.0;
        }
    }
    if !any_rhs {
        return None;
    }
    btran_dense(dy);
    shifted_duals.resize(m, 0.0);
    for i in 0..m {
        shifted_duals[i] = clamp_row_dual(
            basis.base_duals[i] + dy[i] * basis.row_scale[i],
            input.row_lhs[i],
            input.row_rhs[i],
        );
    }
    if !precheck_unbounded_candidate(input, shifted_duals, unbounded_cols) {
        return None;
    }
    let (bound, _) =
        eval_unscaled_rc_and_safe_dual_into(input, shifted_duals, true, need_rc, scratch);
    if let Some(b) = bound {
        scratch.row_duals.resize(m, 0.0);
        scratch.row_duals.copy_from_slice(shifted_duals);
        return Some(b);
    }
    None
}

/// Zero-allocation dual-certificate recovery writing recovered duals/RCs into `scratch`
/// on success and returning the certified safe dual lower bound.
pub(crate) fn try_recover_safe_dual_into(
    input: &SafeDualInput<'_>,
    basis: &RecoverBasis<'_>,
    need_rc: bool,
    scratch: &mut SafeDualScratch,
    mut btran_dense: impl FnMut(&mut [f64]),
) -> Option<f64> {
    let m = basis.base_duals.len();
    let n = input.obj.len();
    if m == 0 {
        return None;
    }
    crate::work::add((n + m).max(1) as u64);

    let mut unbounded_cols = std::mem::take(&mut scratch.unbounded_cols);
    let mut dy = std::mem::take(&mut scratch.dy);
    let mut shifted_duals = std::mem::take(&mut scratch.shifted_duals);

    unbounded_cols.clear();
    for j in 0..n {
        if !input.col_lb[j].is_finite() || !input.col_ub[j].is_finite() {
            unbounded_cols.push(j);
        }
    }

    let result = (|| {
        if !unbounded_cols.is_empty()
            && let Some(b) = try_free_var_refinement_into(
                input,
                basis,
                &unbounded_cols,
                (&mut dy, &mut shifted_duals),
                need_rc,
                scratch,
                &mut btran_dense,
            )
        {
            return Some(b);
        }
        if !unbounded_cols.is_empty()
            && basis
                .basic_vars
                .iter()
                .any(|&v| v < n && (input.col_lb[v].is_finite() ^ input.col_ub[v].is_finite()))
        {
            dy.resize(m, 0.0);
            shifted_duals.resize(m, 0.0);
            let mut reusable_btran_scale: Option<f64> = None;
            for (idx, eps) in [1e-10_f64, 1e-7_f64].into_iter().enumerate() {
                if idx == 1
                    && let Some(factor) = reusable_btran_scale
                {
                    for v in &mut dy {
                        *v *= factor;
                    }
                } else {
                    let (any_rhs, all_pure_scale) =
                        build_btran_shift_rhs(input, basis, eps, idx == 0, &mut dy);
                    if !any_rhs {
                        break;
                    }
                    btran_dense(&mut dy);
                    if idx == 0 && all_pure_scale {
                        reusable_btran_scale = Some(1e-7 / 1e-10);
                    }
                }
                for i in 0..m {
                    shifted_duals[i] = clamp_row_dual(
                        basis.base_duals[i] + dy[i] * basis.row_scale[i],
                        input.row_lhs[i],
                        input.row_rhs[i],
                    );
                }
                if !precheck_unbounded_candidate(input, &shifted_duals, &unbounded_cols) {
                    continue;
                }
                let (bound, _) = eval_unscaled_rc_and_safe_dual_into(
                    input,
                    &shifted_duals,
                    true,
                    need_rc,
                    scratch,
                );
                if let Some(b) = bound {
                    scratch.row_duals.resize(m, 0.0);
                    scratch.row_duals.copy_from_slice(&shifted_duals);
                    return Some(b);
                }
            }
        }
        try_radial_safe_dual_into(
            input,
            basis,
            &unbounded_cols,
            &mut shifted_duals,
            need_rc,
            scratch,
        )
    })();

    scratch.unbounded_cols = unbounded_cols;
    scratch.dy = dy;
    scratch.shifted_duals = shifted_duals;
    result
}

#[cfg(test)]
pub(crate) fn try_recover_safe_dual(
    input: &SafeDualInput<'_>,
    base_duals: &[f64],
    base_rc: &[f64],
    basic_vars: &[usize],
    scales: (&[f64], &[f64]),
    btran_dense: impl FnMut(&mut [f64]),
) -> Option<SafeDualCertificate> {
    let mut scratch = SafeDualScratch::default();
    let basis = RecoverBasis {
        base_duals,
        base_rc: Some(base_rc),
        basic_vars,
        col_scale: scales.0,
        row_scale: scales.1,
    };
    let bound = try_recover_safe_dual_into(input, &basis, true, &mut scratch, btran_dense)?;
    Some(SafeDualCertificate {
        bound,
        row_duals: scratch.row_duals,
        reduced_costs: scratch.rc,
    })
}
