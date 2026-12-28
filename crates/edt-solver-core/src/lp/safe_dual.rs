//! Exact outward-rounded Neumaier-Shcherbina safe dual bounding on unscaled LP data.

use crate::lp::ScaledLpModel;

/// Mutually consistent certified dual bound, row duals, and reduced costs from one dual vector.
pub(crate) struct SafeDualCertificate {
    pub(crate) bound: f64,
    pub(crate) row_duals: Vec<f64>,
    pub(crate) reduced_costs: Vec<f64>,
}

/// Inputs for exact Neumaier-Shcherbina safe dual bounding on an unscaled LP matrix.
pub(crate) struct SafeDualInput<'a> {
    pub(crate) min_obj_offset: f64,
    pub(crate) obj: &'a [f64],
    pub(crate) col_lb: &'a [f64],
    pub(crate) col_ub: &'a [f64],
    pub(crate) row_lhs: &'a [f64],
    pub(crate) row_rhs: &'a [f64],
    pub(crate) col_starts: &'a [usize],
    pub(crate) col_rows: &'a [usize],
    pub(crate) col_vals: &'a [f64],
    pub(crate) row_starts: &'a [usize],
    pub(crate) row_cols: &'a [u32],
    pub(crate) row_vals: &'a [f64],
}

impl<'a> SafeDualInput<'a> {
    pub(crate) fn from_model(
        model: &'a ScaledLpModel,
        col_lb: &'a [f64],
        col_ub: &'a [f64],
        obj_override: Option<&'a [f64]>,
    ) -> Self {
        Self {
            min_obj_offset: model.min_obj_offset(),
            obj: obj_override.unwrap_or_else(|| model.orig_obj()),
            col_lb,
            col_ub,
            row_lhs: model.orig_row_lhs(),
            row_rhs: model.orig_row_rhs(),
            col_starts: model.col_starts(),
            col_rows: model.col_rows(),
            col_vals: model.orig_col_vals(),
            row_starts: model.row_starts(),
            row_cols: model.row_cols(),
            row_vals: model.orig_row_vals(),
        }
    }
}

#[inline]
pub(crate) fn add_directed(a: f64, b: f64, up: bool) -> f64 {
    let sum = a + b;
    if !sum.is_finite() {
        return sum;
    }
    let diff = sum - a;
    let err = (a - (sum - diff)) + (b - diff);
    if up {
        if !err.is_finite() || err > 0.0 {
            sum.next_up()
        } else {
            sum
        }
    } else if !err.is_finite() || err < 0.0 {
        sum.next_down()
    } else {
        sum
    }
}

#[inline]
pub(crate) fn term_bound_down(coeff: f64, lb: f64, ub: f64) -> Option<f64> {
    const NORM_THRESHOLD: f64 = f64::MIN_POSITIVE * ((1u64 << 53) as f64);
    if !coeff.is_finite() {
        return None;
    }
    let b = if coeff > 0.0 {
        lb
    } else if coeff < 0.0 {
        ub
    } else {
        return Some(0.0);
    };
    if !b.is_finite() {
        return None;
    }
    if b == 0.0 {
        return Some(0.0);
    }
    let p = coeff * b;
    if !p.is_finite() {
        return None;
    }
    let e = coeff.mul_add(b, -p);
    let out = if p.abs() >= NORM_THRESHOLD && e >= 0.0 {
        p
    } else {
        p.next_down()
    };
    out.is_finite().then_some(out)
}

/// Clamps an unscaled row dual to exact dual feasibility on one-sided/free rows.
/// Non-finite inputs are preserved verbatim so safe dual bounding rejects them.
#[inline]
pub(crate) fn clamp_row_dual(y: f64, lhs: f64, rhs: f64) -> f64 {
    if !y.is_finite() {
        return y;
    }
    match (lhs.is_finite(), rhs.is_finite()) {
        (false, false) => 0.0,
        (false, true) => y.min(0.0),
        (true, false) => y.max(0.0),
        (true, true) => y,
    }
}

/// Computes `c_j - sum_k a_{i_k, j} * y_{i_k}` via error-free `TwoProd` + `TwoSum` accumulation,
/// returning `(point_estimate, d_lo, d_hi)` where `d_lo <= exact_rc <= d_hi`.
fn compute_reduced_cost_interval(
    obj_j: f64,
    col_rows: &[usize],
    col_vals: &[f64],
    row_duals: &[f64],
) -> Option<(f64, f64, f64)> {
    const NORM_THRESHOLD: f64 = f64::MIN_POSITIVE * ((1u64 << 53) as f64);
    let (mut sum, mut comp_lo, mut comp_hi) = (obj_j.is_finite().then_some(obj_j)?, 0.0, 0.0);
    for (&r, &a) in col_rows.iter().zip(col_vals.iter()) {
        let y = row_duals[r];
        if !a.is_finite() || !y.is_finite() {
            return None;
        }
        if a == 0.0 || y == 0.0 {
            continue;
        }
        let p = (-a) * y;
        let e_p = (-a).mul_add(y, -p);
        let s = sum + p;
        let v = s - sum;
        let e_s = (sum - (s - v)) + (p - v);
        if !p.is_finite() || !e_p.is_finite() || !s.is_finite() || !e_s.is_finite() {
            return None;
        }
        let (ep_lo, ep_hi) = if p.abs() >= NORM_THRESHOLD {
            (e_p, e_p)
        } else {
            (e_p.next_down(), e_p.next_up())
        };
        sum = s;
        comp_lo = add_directed(add_directed(comp_lo, ep_lo, false), e_s, false);
        comp_hi = add_directed(add_directed(comp_hi, ep_hi, true), e_s, true);
        if !comp_lo.is_finite() || !comp_hi.is_finite() {
            return None;
        }
    }
    let (d_lo, d_hi) = (
        add_directed(sum, comp_lo, false),
        add_directed(sum, comp_hi, true),
    );
    (d_lo.is_finite() && d_hi.is_finite()).then_some((
        sum + f64::midpoint(comp_lo, comp_hi),
        d_lo,
        d_hi,
    ))
}

#[cfg(feature = "paranoia")]
use crate::lp::safe_dual_csr::paranoia_crosscheck_sparse_vs_dense;
/// Fast rigorous Higham error-bound enclosure for `c_j - sum_k a_{i_k, j} * y_{i_k}`.
///
/// Uses a single IEEE-754 accumulation pass plus an outward-rounded Higham `(k + 2) * 1.15e-16`
/// bound on `|obj_j| + sum |a_k * y_k|` and subnormal floor `(k + 1) * f64::MIN_POSITIVE`.
use crate::lp::safe_dual_csr::{
    compute_plain_unscaled_rc, eval_safe_dual_dense, eval_safe_dual_sparse_csr,
};

/// Callers fall back to [`compute_reduced_cost_interval`] whenever cancellation, giant variable
/// bounds, or an unbounded sign ambiguity makes the fast enclosure wider than `1e-10`.
#[inline]
pub(super) fn compute_reduced_cost_interval_fast(
    obj_j: f64,
    col_rows: &[usize],
    col_vals: &[f64],
    row_duals: &[f64],
) -> Option<(f64, f64, f64)> {
    const MAX_FAST_TERMS: usize = 10_000_000;
    if !obj_j.is_finite() || col_rows.len() > MAX_FAST_TERMS {
        return None;
    }
    let mut sum = obj_j;
    let mut abs_sum = obj_j.abs();
    let mut k = 0usize;
    for (&r, &a) in col_rows.iter().zip(col_vals.iter()) {
        let y = row_duals[r];
        if !a.is_finite() || !y.is_finite() {
            return None;
        }
        if a == 0.0 || y == 0.0 {
            continue;
        }
        let p = (-a) * y;
        sum += p;
        abs_sum += p.abs();
        k += 1;
    }
    if !sum.is_finite() || !abs_sum.is_finite() {
        return None;
    }
    if k == 0 {
        return Some((sum, sum, sum));
    }
    let err = ((k + 2) as f64) * 1.15e-16 * abs_sum + ((k + 1) as f64) * f64::MIN_POSITIVE;
    let d_lo = (sum - err).next_down();
    let d_hi = (sum + err).next_up();
    (d_lo.is_finite() && d_hi.is_finite()).then_some((sum, d_lo, d_hi))
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SafeDualColStats {
    pub(crate) fast_cols: u64,
    pub(crate) exact_cols: u64,
}

/// Computes exact unscaled reduced costs and a Neumaier-Shcherbina safe dual lower bound
/// (in minimization canonical form) from already-clamped `row_duals`.
pub(crate) fn compute_unscaled_rc_and_safe_dual(
    input: &SafeDualInput<'_>,
    row_duals: &[f64],
    want_safe_bound: bool,
) -> (Vec<f64>, Option<f64>) {
    let (rc, bound, _) = compute_unscaled_rc_and_safe_dual_stats(input, row_duals, want_safe_bound);
    (rc, bound)
}

pub(super) fn finalize_col_safe_term(
    input: &SafeDualInput<'_>,
    row_duals: &[f64],
    j: usize,
    fast: Option<(f64, f64, f64)>,
    bound: &mut Option<f64>,
    col_stats: &mut SafeDualColStats,
    work: &mut u64,
) -> f64 {
    let (s, e) = (input.col_starts[j], input.col_starts[j + 1]);
    let lb = input.col_lb[j];
    let ub = input.col_ub[j];
    let needs_exact = match fast {
        None => true,
        Some((mid, d_lo, d_hi)) => {
            let width = d_hi - d_lo;
            let inf_ambiguous = (d_lo < 0.0 && d_hi > 0.0) && (!lb.is_finite() || !ub.is_finite());
            let scale = if lb.is_finite() && ub.is_finite() {
                lb.abs().max(ub.abs())
            } else {
                1.0
            };
            inf_ambiguous || width * scale > 1e-10 || width > 1e-10 * (1.0 + mid.abs())
        }
    };
    let interval = if needs_exact {
        col_stats.exact_cols += 1;
        *work = work.saturating_add((e - s) as u64 + 1);
        compute_reduced_cost_interval(
            input.obj[j],
            &input.col_rows[s..e],
            &input.col_vals[s..e],
            row_duals,
        )
    } else {
        col_stats.fast_cols += 1;
        fast
    };
    if let Some((mid, d_lo, d_hi)) = interval {
        *bound = bound.and_then(|b| {
            let lo = term_bound_down(d_lo, lb, ub)?;
            let hi = term_bound_down(d_hi, lb, ub)?;
            let next = add_directed(b, lo.min(hi), false);
            next.is_finite().then_some(next)
        });
        mid
    } else {
        let dot: f64 = (s..e)
            .map(|p| input.col_vals[p] * row_duals[input.col_rows[p]])
            .sum();
        *bound = None;
        input.obj[j] - dot
    }
}

pub(crate) fn compute_unscaled_rc_and_safe_dual_stats(
    input: &SafeDualInput<'_>,
    row_duals: &[f64],
    want_safe_bound: bool,
) -> (Vec<f64>, Option<f64>, SafeDualColStats) {
    let num_rows = input.row_lhs.len();
    let num_cols = input.obj.len();
    let nnz = input.col_vals.len();
    let has_csr = input.row_starts.len() == num_rows + 1
        && input.row_starts.first() == Some(&0)
        && input.row_starts.last() == Some(&nnz)
        && input.row_cols.len() == nnz
        && input.row_vals.len() == nnz;
    let mut all_duals_finite = true;
    let mut active_nnz = 0usize;
    if has_csr {
        for (row, &dual) in row_duals.iter().enumerate() {
            if !dual.is_finite() {
                all_duals_finite = false;
                break;
            }
            if dual != 0.0 {
                active_nnz += input.row_starts[row + 1] - input.row_starts[row];
            }
        }
    } else {
        all_duals_finite = row_duals.iter().all(|dual| dual.is_finite());
    }
    let use_sparse_csr = has_csr && all_duals_finite && active_nnz.saturating_mul(2) < nnz;

    // `want_safe_bound == false` is strictly for primal-heuristic LP solves (`skip_safe_dual`)
    // that never perform reduced-cost fixing, dual pruning, or bound certification.
    if !want_safe_bound {
        let rc = compute_plain_unscaled_rc(input, row_duals, use_sparse_csr, active_nnz);
        return (rc, None, SafeDualColStats::default());
    }

    let mut reduced_costs = vec![0.0_f64; num_cols];
    let mut col_stats = SafeDualColStats::default();
    let mut bound = all_duals_finite
        .then_some(input.min_obj_offset)
        .filter(|v| v.is_finite());
    let mut work = (num_cols + num_rows + if use_sparse_csr { active_nnz } else { nnz }) as u64;

    if use_sparse_csr {
        eval_safe_dual_sparse_csr(
            input,
            row_duals,
            &mut reduced_costs,
            &mut bound,
            &mut col_stats,
            &mut work,
        );
        #[cfg(feature = "paranoia")]
        paranoia_crosscheck_sparse_vs_dense(input, row_duals, &reduced_costs, bound);
    } else {
        eval_safe_dual_dense(
            input,
            row_duals,
            all_duals_finite,
            &mut reduced_costs,
            &mut bound,
            &mut col_stats,
            &mut work,
        );
    }
    for (row, &dual) in row_duals.iter().enumerate().take(num_rows) {
        if dual == 0.0 {
            continue;
        }
        bound = bound.and_then(|acc| {
            let term = term_bound_down(dual, input.row_lhs[row], input.row_rhs[row])?;
            let next = add_directed(acc, term, false);
            next.is_finite().then_some(next)
        });
    }
    crate::work::add(work.max(1));
    (reduced_costs, bound.filter(|v| v.is_finite()), col_stats)
}

/// Computes an exact Neumaier-Shcherbina safe dual lower bound (in minimization canonical form).
pub(crate) fn compute_safe_dual_bound(
    min_obj_offset: f64,
    col_bounds: (&[f64], &[f64]),
    row_bounds: (&[f64], &[f64]),
    row_duals: &[f64],
    reduced_costs: &[f64],
) -> Option<f64> {
    crate::work::add((reduced_costs.len() + row_duals.len()).max(1) as u64);
    let mut b = min_obj_offset.is_finite().then_some(min_obj_offset)?;
    for ((&c, &l), &u) in reduced_costs.iter().zip(col_bounds.0).zip(col_bounds.1) {
        b = add_directed(b, term_bound_down(c, l, u)?, false);
    }
    for ((&y, &l), &u) in row_duals.iter().zip(row_bounds.0).zip(row_bounds.1) {
        b = add_directed(b, term_bound_down(y, l, u)?, false);
    }
    b.is_finite().then_some(b)
}

fn try_radial_safe_dual(
    input: &SafeDualInput<'_>,
    base_duals: &[f64],
    base_rc: &[f64],
) -> Option<SafeDualCertificate> {
    const MAX_ALPHA: f64 = 1e-3;
    let mut req = 0.0_f64;
    let mut max_alpha = MAX_ALPHA;
    for j in 0..input.obj.len() {
        let lb = input.col_lb[j];
        let ub = input.col_ub[j];
        let rc = base_rc[j];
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

    let candidates = if req > 0.0 {
        let base = req.max(1e-12);
        [base * 2.0, base * 8.0]
    } else {
        [1e-12, 1e-9]
    };
    let mut shifted_duals = vec![0.0_f64; base_duals.len()];
    for alpha in candidates {
        if alpha > max_alpha {
            continue;
        }
        let scale = 1.0 - alpha;
        for i in 0..base_duals.len() {
            shifted_duals[i] =
                clamp_row_dual(scale * base_duals[i], input.row_lhs[i], input.row_rhs[i]);
        }
        if let (shifted_rc, Some(bound)) =
            compute_unscaled_rc_and_safe_dual(input, &shifted_duals, true)
        {
            return Some(SafeDualCertificate {
                bound,
                row_duals: shifted_duals,
                reduced_costs: shifted_rc,
            });
        }
    }
    None
}

pub(crate) fn try_recover_safe_dual(
    input: &SafeDualInput<'_>,
    base_duals: &[f64],
    base_rc: &[f64],
    basic_vars: &[usize],
    scales: (&[f64], &[f64]),
    mut btran_dense: impl FnMut(&mut [f64]),
) -> Option<SafeDualCertificate> {
    let m = base_duals.len();
    let n = input.obj.len();
    let (col_scale, row_scale) = scales;
    if m == 0 {
        return None;
    }
    crate::work::add((n + m).max(1) as u64);

    if basic_vars
        .iter()
        .any(|&v| v < n && (input.col_lb[v].is_finite() ^ input.col_ub[v].is_finite()))
    {
        let mut dy = vec![0.0_f64; m];
        let mut shifted_duals = vec![0.0_f64; m];
        for eps in [1e-10_f64, 1e-7_f64] {
            dy.fill(0.0);
            let mut any_rhs = false;
            for (p, &v) in basic_vars.iter().enumerate() {
                if v >= n {
                    continue;
                }
                let scale_mag = eps * (1.0 + input.obj[v].abs());
                let max_shift = 1e-4 * (1.0 + input.obj[v].abs());
                if input.col_lb[v].is_finite()
                    && !input.col_ub[v].is_finite()
                    && base_rc[v] <= scale_mag
                {
                    let shift = scale_mag.max((-base_rc[v]).max(0.0) * 4.0);
                    if shift <= max_shift {
                        dy[p] = -shift * col_scale[v];
                        any_rhs = true;
                    }
                } else if !input.col_lb[v].is_finite()
                    && input.col_ub[v].is_finite()
                    && base_rc[v] >= -scale_mag
                {
                    let shift = scale_mag.max(base_rc[v].max(0.0) * 4.0);
                    if shift <= max_shift {
                        dy[p] = shift * col_scale[v];
                        any_rhs = true;
                    }
                }
            }
            if !any_rhs {
                break;
            }
            btran_dense(&mut dy);
            for i in 0..m {
                shifted_duals[i] = clamp_row_dual(
                    base_duals[i] + dy[i] * row_scale[i],
                    input.row_lhs[i],
                    input.row_rhs[i],
                );
            }
            if let (shifted_rc, Some(bound)) =
                compute_unscaled_rc_and_safe_dual(input, &shifted_duals, true)
            {
                return Some(SafeDualCertificate {
                    bound,
                    row_duals: shifted_duals,
                    reduced_costs: shifted_rc,
                });
            }
        }
    }
    try_radial_safe_dual(input, base_duals, base_rc)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((*state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }

    #[test]
    fn fast_interval_strictly_encloses_exact_interval_across_random_and_cancelling_columns() {
        let mut seed = 0x5A17_CAFE_1234_5678u64;
        let row_duals: Vec<f64> = (0i32..64)
            .map(|i| {
                let scale = 10.0_f64.powi((i % 13) - 6);
                lcg(&mut seed) * scale
            })
            .collect();

        for trial in 0..2_000usize {
            let k = (trial % 24) + 1;
            let mut rows = Vec::with_capacity(k);
            let mut vals = Vec::with_capacity(k);
            let mut approx_dot = 0.0_f64;
            for j in 0..k {
                let r = (trial * 7 + j * 3) % row_duals.len();
                let exp = i32::try_from((trial + j) % 9).unwrap_or(0) - 4;
                let scale = 10.0_f64.powi(exp);
                let a = lcg(&mut seed) * scale;
                rows.push(r);
                vals.push(a);
                approx_dot += a * row_duals[r];
            }
            // Half the trials test heavy cancellation where obj ≈ a^T y.
            let obj = if trial % 2 == 0 {
                approx_dot + lcg(&mut seed) * 1e-12
            } else {
                lcg(&mut seed) * 100.0
            };
            let fast = compute_reduced_cost_interval_fast(obj, &rows, &vals, &row_duals);
            let exact = compute_reduced_cost_interval(obj, &rows, &vals, &row_duals);
            if let (Some((_, flo, fhi)), Some((_, elo, ehi))) = (fast, exact) {
                assert!(
                    flo <= elo && ehi <= fhi,
                    "trial {trial}: fast [{flo:e}, {fhi:e}] failed to enclose exact [{elo:e}, {ehi:e}]"
                );
            }
        }
    }

    #[test]
    fn giant_bound_and_cancellation_falls_back_to_exact_and_stays_sound() {
        let input = SafeDualInput {
            min_obj_offset: 0.0,
            obj: &[1.0 - 1e-13],
            col_lb: &[0.0],
            col_ub: &[1e12],
            row_lhs: &[0.0],
            row_rhs: &[0.0],
            col_starts: &[0, 1],
            col_rows: &[0],
            col_vals: &[1.0],
            row_starts: &[],
            row_cols: &[],
            row_vals: &[],
        };
        let row_duals = [1.0];
        let (rc, safe) = compute_unscaled_rc_and_safe_dual(&input, &row_duals, true);
        assert!(rc[0] < 0.0);
        assert!(safe.is_some());
        if let Some(bound) = safe {
            assert!(
                bound <= -0.1 + 1e-9,
                "bound {bound} must not exceed true optimum -0.1"
            );
        }
    }

    #[test]
    fn radial_fallback_recovers_nonbasic_one_sided_tiny_negative_rc() {
        let input = SafeDualInput {
            min_obj_offset: 0.0,
            obj: &[2.0, 2.0],
            col_lb: &[0.0, 0.0],
            col_ub: &[10.0, f64::INFINITY],
            row_lhs: &[1.0],
            row_rhs: &[f64::INFINITY],
            col_starts: &[0, 1, 2],
            col_rows: &[0, 0],
            col_vals: &[1.0, 1.0],
            row_starts: &[],
            row_cols: &[],
            row_vals: &[],
        };
        let base_duals = [2.0 + 1.4e-6];
        let (base_rc, direct) = compute_unscaled_rc_and_safe_dual(&input, &base_duals, true);
        assert!(base_rc[1] < -1e-6);
        assert!(direct.is_none());

        let mut btran_called = false;
        let recovered = try_recover_safe_dual(
            &input,
            &base_duals,
            &base_rc,
            &[0],
            (&[1.0, 1.0], &[1.0]),
            |_| btran_called = true,
        );
        assert!(!btran_called);
        assert!(recovered.is_some());
        if let Some(cert) = recovered {
            assert!(
                cert.bound <= 2.0 && cert.bound > 1.999,
                "expected certified bound near 2.0 and <= 2.0, got {}",
                cert.bound
            );
            assert_ne!(cert.row_duals, base_duals);
            assert!(
                cert.reduced_costs[1] >= 0.0,
                "recovered reduced cost for unbounded col must be non-negative, got {}",
                cert.reduced_costs[1]
            );
            let recomputed = compute_safe_dual_bound(
                input.min_obj_offset,
                (input.col_lb, input.col_ub),
                (input.row_lhs, input.row_rhs),
                &cert.row_duals,
                &cert.reduced_costs,
            );
            assert!(recomputed.is_some());
            if let Some(rb) = recomputed {
                assert!((rb - cert.bound).abs() <= 1e-10);
            }
        }
    }

    #[test]
    fn radial_fallback_recovers_degenerate_ge_row_where_btran_clamps_to_zero() {
        let input = SafeDualInput {
            min_obj_offset: 0.0,
            obj: &[2.0, 2.0],
            col_lb: &[0.0, 0.0],
            col_ub: &[f64::INFINITY, 1.0],
            row_lhs: &[200.0, 1.0],
            row_rhs: &[f64::INFINITY, f64::INFINITY],
            col_starts: &[0, 2, 3],
            col_rows: &[0, 1, 0],
            col_vals: &[200.0, 1.0, 200.0],
            row_starts: &[],
            row_cols: &[],
            row_vals: &[],
        };
        let base_duals = [0.01_f64, 0.0];
        let (base_rc, direct) = compute_unscaled_rc_and_safe_dual(&input, &base_duals, true);
        assert!(direct.is_none());

        let recovered = try_recover_safe_dual(
            &input,
            &base_duals,
            &base_rc,
            &[1, 0],
            (&[1.0, 1.0], &[1.0, 1.0]),
            |dy| {
                let z0 = dy[0] / 200.0;
                let z1 = dy[1] - 200.0 * z0;
                dy[0] = z0;
                dy[1] = z1;
            },
        );
        assert!(recovered.is_some());
        if let Some(cert) = recovered {
            assert!(
                cert.bound <= 2.0 && cert.bound > 1.999,
                "expected certified bound near 2.0 and <= 2.0, got {}",
                cert.bound
            );
            for j in 0..input.obj.len() {
                let (s, e) = (input.col_starts[j], input.col_starts[j + 1]);
                let dot: f64 = (s..e)
                    .map(|p| input.col_vals[p] * cert.row_duals[input.col_rows[p]])
                    .sum();
                let expected_rc = input.obj[j] - dot;
                assert!(
                    (cert.reduced_costs[j] - expected_rc).abs() <= 1e-12,
                    "col {j}: cert rc {} != c - A^T y' ({expected_rc})",
                    cert.reduced_costs[j]
                );
            }
        }
    }

    #[test]
    fn radial_fallback_rejects_unbounded_col_with_nonpositive_obj_and_negative_rc() {
        for (obj, dual) in [(-1.0_f64, 0.0_f64), (0.0_f64, 1e-6_f64)] {
            let input = SafeDualInput {
                min_obj_offset: 0.0,
                obj: &[obj],
                col_lb: &[0.0],
                col_ub: &[f64::INFINITY],
                row_lhs: &[1.0],
                row_rhs: &[f64::INFINITY],
                col_starts: &[0, 1],
                col_rows: &[0],
                col_vals: &[1.0],
                row_starts: &[],
                row_cols: &[],
                row_vals: &[],
            };
            let base_duals = [dual];
            let (base_rc, direct) = compute_unscaled_rc_and_safe_dual(&input, &base_duals, true);
            assert!(base_rc[0] < 0.0);
            assert!(direct.is_none());
            assert!(
                try_recover_safe_dual(
                    &input,
                    &base_duals,
                    &base_rc,
                    &[1],
                    (&[1.0], &[1.0]),
                    |_| {}
                )
                .is_none()
            );
        }
    }

    #[test]
    fn sparse_csr_safe_dual_matches_dense_and_rejects_nan() {
        let col_starts = [0, 2, 4, 6, 8];
        let col_rows = [0, 1, 0, 2, 1, 2, 0, 2];
        let col_vals = [1.5, -2.0, 0.5, 3.0, -1.0, 4.0, 2.0, -0.25];
        let row_starts = [0, 3, 5, 8];
        let row_cols = [0u32, 1, 3, 0, 2, 1, 2, 3];
        let row_vals = [1.5, 0.5, 2.0, -2.0, -1.0, 3.0, 4.0, -0.25];
        let obj = [1.0, -2.0, 3.0, 0.5];
        let col_lb = [0.0, -1.0, 0.0, 0.0];
        let col_ub = [5.0, 4.0, 2.0, 10.0];
        let row_lhs = [1.0, -5.0, 0.0];
        let row_rhs = [10.0, 5.0, 8.0];
        let dense = SafeDualInput {
            min_obj_offset: 1.25,
            obj: &obj,
            col_lb: &col_lb,
            col_ub: &col_ub,
            row_lhs: &row_lhs,
            row_rhs: &row_rhs,
            col_starts: &col_starts,
            col_rows: &col_rows,
            col_vals: &col_vals,
            row_starts: &[],
            row_cols: &[],
            row_vals: &[],
        };
        let sparse = SafeDualInput {
            row_starts: &row_starts,
            row_cols: &row_cols,
            row_vals: &row_vals,
            ..dense
        };
        // Only row 1 has a nonzero dual (active_nnz=2, 2*2 < 8 -> sparse CSR path).
        let row_duals = [0.0, -0.75, 0.0];
        let (rc_d, bound_d) = compute_unscaled_rc_and_safe_dual(&dense, &row_duals, true);
        let (rc_s, bound_s) = compute_unscaled_rc_and_safe_dual(&sparse, &row_duals, true);
        assert_eq!(rc_d, rc_s);
        assert_eq!(bound_d, bound_s);
        assert!(bound_s.is_some());

        // Non-finite dual must be rejected explicitly (no valid bound).
        let (_, bound_nan) =
            compute_unscaled_rc_and_safe_dual(&sparse, &[0.0, f64::NAN, 0.0], true);
        assert!(bound_nan.is_none());

        // Skip-safe-dual mode computes reduced costs without certifying a bound.
        let (rc_skip, bound_skip) = compute_unscaled_rc_and_safe_dual(&sparse, &row_duals, false);
        assert_eq!(rc_skip, rc_d);
        assert!(bound_skip.is_none());
    }
}
