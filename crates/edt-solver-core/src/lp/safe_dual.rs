//! Exact outward-rounded Neumaier-Shcherbina safe dual bounding on unscaled LP data.

#[path = "safe_dual_recover.rs"]
mod recover;

use crate::lp::ScaledLpModel;
pub(crate) use crate::lp::safe_dual_csr::SafeDualScratch;
use crate::lp::safe_dual_csr::{
    FastBoundAcc, FastBoundResult, FastEvalState, compute_plain_unscaled_rc_into,
    eval_safe_dual_dense_fast, eval_safe_dual_sparse_csr_fast,
};
#[cfg(test)]
pub(crate) use recover::try_recover_safe_dual;
pub(crate) use recover::{RecoverBasis, try_recover_safe_dual_into};

pub(super) const MAX_FAST_TERMS: usize = 10_000_000;
pub(super) const FAST_ERR_COEFF: f64 = 1.15e-16;

/// Mutually consistent certified dual bound, row duals, and reduced costs from one dual vector.
#[cfg(test)]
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
    pub(crate) all_vals_finite_nz: bool,
    pub(crate) nonzero_obj_cols: Option<&'a [u32]>,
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
            all_vals_finite_nz: model.all_orig_vals_finite_nz(),
            nonzero_obj_cols: obj_override.is_none().then(|| model.nonzero_obj_cols()),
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
#[cold]
#[inline(never)]
pub(super) fn compute_reduced_cost_interval(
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

/// Fast rigorous Higham error-bound enclosure for `c_j - sum_k a_{i_k, j} * y_{i_k}`.
///
/// Uses a single IEEE-754 accumulation pass plus an outward-rounded Higham `(k + 3) * 1.15e-16`
/// bound on `|obj_j| + sum |a_k * y_k|` and subnormal floor `(k + 2) * f64::MIN_POSITIVE`,
/// strictly absorbing the rounding of `sum +/- err` without per-column `next_down`/`next_up`.
/// Callers fall back to [`compute_reduced_cost_interval`] whenever cancellation, giant variable
/// bounds, or an unbounded sign ambiguity makes the fast enclosure wider than `1e-10`.
#[inline]
pub(super) fn compute_reduced_cost_interval_fast(
    obj_j: f64,
    col_rows: &[usize],
    col_vals: &[f64],
    row_duals: &[f64],
) -> Option<(f64, f64, f64)> {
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
    let err = ((k + 3) as f64) * FAST_ERR_COEFF * abs_sum + ((k + 2) as f64) * f64::MIN_POSITIVE;
    let d_lo = sum - err;
    let d_hi = sum + err;
    (d_lo.is_finite() && d_hi.is_finite()).then_some((sum, d_lo, d_hi))
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SafeDualColStats {
    pub(crate) fast_cols: u64,
    pub(crate) exact_cols: u64,
}

/// Computes exact unscaled reduced costs and a Neumaier-Shcherbina safe dual lower bound
/// (in minimization canonical form) from already-clamped `row_duals`.
#[cfg(test)]
pub(crate) fn compute_unscaled_rc_and_safe_dual(
    input: &SafeDualInput<'_>,
    row_duals: &[f64],
    want_safe_bound: bool,
) -> (Vec<f64>, Option<f64>) {
    let (rc, bound, _) = compute_unscaled_rc_and_safe_dual_stats(input, row_duals, want_safe_bound);
    (rc, bound)
}

#[inline]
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
            if bound.is_some() {
                if (d_lo >= 0.0 && lb == 0.0) || (d_hi <= 0.0 && ub == 0.0) {
                    width > 1e-10 * (1.0 + mid.abs())
                } else {
                    let inf_ambiguous =
                        (d_lo < 0.0 && d_hi > 0.0) && (!lb.is_finite() || !ub.is_finite());
                    let scale = if lb.is_finite() && ub.is_finite() {
                        lb.abs().max(ub.abs())
                    } else {
                        1.0
                    };
                    inf_ambiguous || width * scale > 1e-10 || width > 1e-10 * (1.0 + mid.abs())
                }
            } else {
                width > 1e-10 * (1.0 + mid.abs())
            }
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
        if let Some(b) = *bound {
            if (d_lo >= 0.0 && lb == 0.0) || (d_hi <= 0.0 && ub == 0.0) {
                return mid;
            }
            let next = (|| {
                let lo = term_bound_down(d_lo, lb, ub)?;
                let hi = term_bound_down(d_hi, lb, ub)?;
                let sum = add_directed(b, lo.min(hi), false);
                sum.is_finite().then_some(sum)
            })();
            *bound = next;
        }
        mid
    } else {
        let dot: f64 = (s..e)
            .map(|p| input.col_vals[p] * row_duals[input.col_rows[p]])
            .sum();
        *bound = None;
        input.obj[j] - dot
    }
}

/// Scans `row_duals[..num_rows]` once to check finiteness, collect nonzero `(row, dual)` pairs,
/// and accumulate `active_nnz` when CSR data is available.
fn collect_active_rows(
    input: &SafeDualInput<'_>,
    row_duals: &[f64],
    has_csr: bool,
    active_rows: &mut Vec<(usize, f64)>,
) -> (bool, usize) {
    let num_rows = input.row_lhs.len();
    active_rows.clear();
    let mut active_nnz = 0usize;
    for (row, &dual) in row_duals.iter().enumerate().take(num_rows) {
        if !dual.is_finite() {
            return (false, 0);
        }
        if dual != 0.0 {
            if has_csr {
                active_nnz += input.row_starts[row + 1] - input.row_starts[row];
            }
            active_rows.push((row, dual));
        }
    }
    (true, active_nnz)
}

/// Zero-allocation Neumaier-Shcherbina safe dual evaluation writing reduced costs into
/// `scratch.rc` (only when `need_rc == true`).
pub(crate) fn eval_unscaled_rc_and_safe_dual_into(
    input: &SafeDualInput<'_>,
    row_duals: &[f64],
    want_safe_bound: bool,
    need_rc: bool,
    scratch: &mut SafeDualScratch,
) -> (Option<f64>, SafeDualColStats) {
    let num_rows = input.row_lhs.len();
    let num_cols = input.obj.len();
    let nnz = input.col_vals.len();
    let has_csr = input.row_starts.len() == num_rows + 1
        && input.row_starts.first() == Some(&0)
        && input.row_starts.last() == Some(&nnz)
        && input.row_cols.len() == nnz
        && input.row_vals.len() == nnz;
    let mut active_rows = std::mem::take(&mut scratch.active_rows);
    let (all_duals_finite, active_nnz) =
        collect_active_rows(input, row_duals, has_csr, &mut active_rows);
    let use_sparse_csr = has_csr && all_duals_finite && active_nnz.saturating_mul(3) < nnz;

    // `want_safe_bound == false` is strictly for primal-heuristic LP solves (`skip_safe_dual`)
    // that never perform reduced-cost fixing, dual pruning, or bound certification.
    if !want_safe_bound {
        if need_rc {
            compute_plain_unscaled_rc_into(
                input,
                row_duals,
                &active_rows,
                use_sparse_csr,
                active_nnz,
                &mut scratch.rc,
            );
        }
        scratch.active_rows = active_rows;
        return (None, SafeDualColStats::default());
    }

    let mut col_stats = SafeDualColStats::default();
    let mut acc = FastBoundAcc::new(input.min_obj_offset, all_duals_finite);
    let mut work = (num_cols + num_rows + if use_sparse_csr { active_nnz } else { nnz }) as u64;

    {
        let mut state = FastEvalState {
            acc: &mut acc,
            col_stats: &mut col_stats,
            work: &mut work,
            need_rc,
        };
        if use_sparse_csr {
            eval_safe_dual_sparse_csr_fast(input, row_duals, &active_rows, scratch, &mut state);
        } else {
            eval_safe_dual_dense_fast(
                input,
                row_duals,
                all_duals_finite,
                &mut scratch.rc,
                &mut state,
            );
        }
    }

    if acc.valid {
        for &(row, dual) in &active_rows {
            acc.add_point_term(dual, input.row_lhs[row], input.row_rhs[row]);
            if !acc.valid {
                break;
            }
        }
    }
    scratch.active_rows = active_rows;

    let bound = match acc.finalize_fast() {
        FastBoundResult::Bound(b) => Some(b),
        FastBoundResult::Invalid => None,
        FastBoundResult::NeedsExactFallback => {
            if need_rc {
                scratch.rc.resize(num_cols, 0.0);
            }
            eval_safe_dual_dense_exact_acc(
                input,
                row_duals,
                all_duals_finite,
                need_rc.then_some(scratch.rc.as_mut_slice()),
                &mut col_stats,
                &mut work,
            )
        }
    };

    #[cfg(feature = "paranoia")]
    if all_duals_finite {
        paranoia_crosscheck_sparse_vs_dense(
            input,
            row_duals,
            need_rc.then_some(scratch.rc.as_slice()),
            bound,
        );
    }

    crate::work::add(work.max(1));
    (bound.filter(|v| v.is_finite()), col_stats)
}

#[cfg(test)]
pub(crate) fn compute_unscaled_rc_and_safe_dual_stats(
    input: &SafeDualInput<'_>,
    row_duals: &[f64],
    want_safe_bound: bool,
) -> (Vec<f64>, Option<f64>, SafeDualColStats) {
    let mut scratch = SafeDualScratch::default();
    let (bound, stats) =
        eval_unscaled_rc_and_safe_dual_into(input, row_duals, want_safe_bound, true, &mut scratch);
    (scratch.rc, bound, stats)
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

/// Exact `term_bound_down` + `add_directed` dense fallback used ONLY when `FastBoundAcc`
/// encounters catastrophic cancellation or overflow (and for `--features paranoia` crosschecks).
fn eval_safe_dual_dense_exact_acc(
    input: &SafeDualInput<'_>,
    row_duals: &[f64],
    all_duals_finite: bool,
    reduced_costs: Option<&mut [f64]>,
    col_stats: &mut SafeDualColStats,
    work: &mut u64,
) -> Option<f64> {
    let num_cols = input.obj.len();
    let num_rows = input.row_lhs.len();
    let mut bound = all_duals_finite
        .then_some(input.min_obj_offset)
        .filter(|v| v.is_finite());
    let mut rc_opt = reduced_costs;
    for col in 0..num_cols {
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
        let mid = finalize_col_safe_term(input, row_duals, col, fast, &mut bound, col_stats, work);
        if let Some(rc) = rc_opt.as_deref_mut() {
            rc[col] = mid;
        }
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
    bound.filter(|v| v.is_finite())
}

#[cfg(feature = "paranoia")]
fn paranoia_crosscheck_sparse_vs_dense(
    input: &SafeDualInput<'_>,
    row_duals: &[f64],
    sparse_rc: Option<&[f64]>,
    sparse_bound: Option<f64>,
) {
    let mut dense_rc = vec![0.0_f64; input.obj.len()];
    let mut dense_stats = SafeDualColStats::default();
    let mut dummy_work = 0u64;
    let dense_bound = eval_safe_dual_dense_exact_acc(
        input,
        row_duals,
        true,
        Some(&mut dense_rc),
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
    if let Some(src) = sparse_rc {
        for (col, (&sr, &dr)) in src.iter().zip(dense_rc.iter()).enumerate() {
            let tol = 1e-8 * (1.0 + dr.abs().max(sr.abs()));
            assert!(
                (sr - dr).abs() <= tol,
                "PARANOIA safe_dual sparse/dense rc mismatch on col {col}: sparse={sr}, dense={dr}"
            );
        }
    }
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
            all_vals_finite_nz: true,
            nonzero_obj_cols: None,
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
            all_vals_finite_nz: true,
            nonzero_obj_cols: None,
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
            all_vals_finite_nz: true,
            nonzero_obj_cols: None,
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
                all_vals_finite_nz: true,
                nonzero_obj_cols: None,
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
            all_vals_finite_nz: true,
            nonzero_obj_cols: None,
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
        assert!(bound_d.is_some() && bound_s.is_some());
        if let (Some(bd), Some(bs)) = (bound_d, bound_s) {
            assert!((bd - bs).abs() <= 1e-14, "dense={bd}, sparse={bs}");
        }

        // Non-finite dual must be rejected explicitly (no valid bound).
        let (_, bound_nan) =
            compute_unscaled_rc_and_safe_dual(&sparse, &[0.0, f64::NAN, 0.0], true);
        assert!(bound_nan.is_none());

        // Skip-safe-dual mode computes reduced costs without certifying a bound.
        let (rc_skip, bound_skip) = compute_unscaled_rc_and_safe_dual(&sparse, &row_duals, false);
        assert_eq!(rc_skip, rc_d);
        assert!(bound_skip.is_none());
    }

    #[test]
    fn fast_path_zero_term_bypass_matches_exact_accumulator() {
        // Columns covering lb==0 with rc>0, ub==0 with rc<0, negative/positive finite bounds,
        // untouched zero-cost and nonzero-cost cols, and heavy bound cancellation fallback.
        let col_starts = [0, 2, 3, 4, 5, 6, 7];
        let col_rows = [0, 1, 0, 1, 0, 1, 0];
        let col_vals = [1.0, -0.5, 2.0, -3.0, 0.25, 1.5, 4.0];
        let row_starts = [0, 4, 7];
        let row_cols = [0u32, 1, 3, 5, 0, 2, 4];
        let row_vals = [1.0, 2.0, 0.25, 4.0, -0.5, -3.0, 1.5];
        let obj = [5.0, -4.0, 0.0, 10.0, 0.0, 2.0];
        let nz_obj = [0u32, 1, 3, 5];
        let col_lb = [0.0, -3.0, -2.0, 0.0, 0.0, 1.5];
        let col_ub = [10.0, 0.0, 0.0, 1e12, 5.0, 8.0];
        let row_lhs = [1.0, -4.0];
        let row_rhs = [6.0, 3.0];

        let dense_in = SafeDualInput {
            min_obj_offset: 0.75,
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
            all_vals_finite_nz: true,
            nonzero_obj_cols: Some(&nz_obj),
        };
        let sparse_in = SafeDualInput {
            row_starts: &row_starts,
            row_cols: &row_cols,
            row_vals: &row_vals,
            ..dense_in
        };

        let mut scratch = SafeDualScratch::default();
        for row_duals in [
            [0.0, 0.5],    // sparse CSR path (active_nnz=3, 3*2 < 7)
            [0.5, 0.0],    // dense path (active_nnz=4, 4*2 >= 7)
            [0.25, -0.75], // dense path (all active)
            [0.0, 0.0],    // all untouched
        ] {
            let mut exact_rc = vec![0.0; obj.len()];
            let mut exact_stats = SafeDualColStats::default();
            let mut exact_work = 0u64;
            let exact_bound = eval_safe_dual_dense_exact_acc(
                &dense_in,
                &row_duals,
                true,
                Some(&mut exact_rc),
                &mut exact_stats,
                &mut exact_work,
            );

            let (b_dense, _) = eval_unscaled_rc_and_safe_dual_into(
                &dense_in,
                &row_duals,
                true,
                true,
                &mut scratch,
            );
            let rc_dense = scratch.rc.clone();
            let (b_sparse, _) = eval_unscaled_rc_and_safe_dual_into(
                &sparse_in,
                &row_duals,
                true,
                true,
                &mut scratch,
            );
            let rc_sparse = scratch.rc.clone();
            let (b_scalar, _) = eval_unscaled_rc_and_safe_dual_into(
                &sparse_in,
                &row_duals,
                true,
                false,
                &mut scratch,
            );

            assert_eq!(rc_dense, exact_rc);
            assert_eq!(rc_sparse, exact_rc);
            assert!(exact_bound.is_some());
            if let Some(eb) = exact_bound {
                for (label, b) in [
                    ("dense", b_dense),
                    ("sparse", b_sparse),
                    ("scalar", b_scalar),
                ] {
                    assert!(b.is_some(), "{label} bound must exist");
                    if let Some(got) = b {
                        assert!(
                            got <= eb + 1e-14 && (got - eb).abs() <= 1e-12 * (1.0 + eb.abs()),
                            "{label} bound mismatch for duals {row_duals:?}: got={got}, exact={eb}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn scratch_buffer_reuse_across_varying_problem_sizes() {
        let mut scratch = SafeDualScratch::default();

        // First call: larger problem (6 cols, 3 rows).
        let col_starts_big = [0, 1, 2, 3, 4, 5, 6];
        let col_rows_big = [0, 1, 2, 0, 1, 2];
        let col_vals_big = [1.0; 6];
        let row_starts_big = [0, 2, 4, 6];
        let row_cols_big = [0u32, 3, 1, 4, 2, 5];
        let row_vals_big = [1.0; 6];
        let obj_big = [1.0, 0.0, 2.0, 0.0, 3.0, 0.0];
        let nz_big = [0u32, 2, 4];
        let lb_big = [0.0; 6];
        let ub_big = [10.0; 6];
        let lhs_big = [1.0, 2.0, 3.0];
        let rhs_big = [5.0, 6.0, 7.0];
        let in_big = SafeDualInput {
            min_obj_offset: 0.0,
            obj: &obj_big,
            col_lb: &lb_big,
            col_ub: &ub_big,
            row_lhs: &lhs_big,
            row_rhs: &rhs_big,
            col_starts: &col_starts_big,
            col_rows: &col_rows_big,
            col_vals: &col_vals_big,
            row_starts: &row_starts_big,
            row_cols: &row_cols_big,
            row_vals: &row_vals_big,
            all_vals_finite_nz: true,
            nonzero_obj_cols: Some(&nz_big),
        };
        let (b1, _) = eval_unscaled_rc_and_safe_dual_into(
            &in_big,
            &[0.5, 0.0, 0.0],
            true,
            true,
            &mut scratch,
        );
        assert!(b1.is_some());
        assert_eq!(scratch.rc.len(), 6);

        // Second call: smaller problem (2 cols, 1 row) reusing the same scratch.
        let in_small = SafeDualInput {
            min_obj_offset: 2.0,
            obj: &[3.0, -1.0],
            col_lb: &[1.0, 0.0],
            col_ub: &[4.0, 5.0],
            row_lhs: &[2.0],
            row_rhs: &[8.0],
            col_starts: &[0, 1, 2],
            col_rows: &[0, 0],
            col_vals: &[1.0, 1.0],
            row_starts: &[0, 2],
            row_cols: &[0u32, 1],
            row_vals: &[1.0, 1.0],
            all_vals_finite_nz: true,
            nonzero_obj_cols: None,
        };
        let (b2, _) =
            eval_unscaled_rc_and_safe_dual_into(&in_small, &[0.5], true, true, &mut scratch);
        assert_eq!(scratch.rc.len(), 2);
        // Exact bound: 2.0 + (3-0.5)*1 + (-1-0.5)*5 + 0.5*2 = 2.0 + 2.5 - 7.5 + 1.0 = -2.0
        assert!(b2.is_some(), "small bound must exist");
        if let Some(b2_val) = b2 {
            assert!(
                b2_val <= -2.0 && (b2_val - (-2.0)).abs() <= 1e-12,
                "got {b2_val}"
            );
        }

        // Third call: larger again (8 cols) -> grows scratch cleanly.
        let obj_8 = [1.0; 8];
        let lb_8 = [0.0; 8];
        let ub_8 = [2.0; 8];
        let cs_8 = [0, 1, 2, 3, 4, 5, 6, 7, 8];
        let cr_8 = [0; 8];
        let cv_8 = [1.0; 8];
        let in_8 = SafeDualInput {
            min_obj_offset: 0.0,
            obj: &obj_8,
            col_lb: &lb_8,
            col_ub: &ub_8,
            row_lhs: &[3.0],
            row_rhs: &[10.0],
            col_starts: &cs_8,
            col_rows: &cr_8,
            col_vals: &cv_8,
            row_starts: &[],
            row_cols: &[],
            row_vals: &[],
            all_vals_finite_nz: true,
            nonzero_obj_cols: None,
        };
        let (b3, _) = eval_unscaled_rc_and_safe_dual_into(&in_8, &[0.5], true, true, &mut scratch);
        assert_eq!(scratch.rc.len(), 8);
        assert!(b3.is_some(), "8-col bound must exist");
        if let Some(b3_val) = b3 {
            assert!(
                b3_val <= 1.5 && (b3_val - 1.5).abs() <= 1e-12,
                "got {b3_val}"
            );
        }
    }

    #[test]
    fn early_unbounded_rejection_in_recover_skips_full_eval_on_cone_conflict() {
        // Mimics swath1's zero-cost unbounded cone:
        // x0 (basic, lb=0, ub=+inf, c=0) and x1 (nonbasic, lb=0, ub=+inf, c=0) appear with
        // opposite signs in row 0 (`x0 - x1 = 0`). Shifting y_0 to make rc(x0) > 0 forces
        // rc(x1) < 0, so precheck rejects immediately in O(#unbounded) with scalar-only mode too.
        let input = SafeDualInput {
            min_obj_offset: 0.0,
            obj: &[0.0, 0.0, 1.0, 2.0],
            col_lb: &[0.0, 0.0, 0.0, 0.0],
            col_ub: &[f64::INFINITY, f64::INFINITY, 10.0, 10.0],
            row_lhs: &[0.0],
            row_rhs: &[0.0],
            col_starts: &[0, 1, 2, 3, 4],
            col_rows: &[0, 0, 0, 0],
            col_vals: &[1.0, -1.0, 1.0, 1.0],
            row_starts: &[0, 4],
            row_cols: &[0u32, 1, 2, 3],
            row_vals: &[1.0, -1.0, 1.0, 1.0],
            all_vals_finite_nz: true,
            nonzero_obj_cols: None,
        };
        let base_duals = [1e-16_f64];
        let mut scratch = SafeDualScratch::default();
        let (direct, _) =
            eval_unscaled_rc_and_safe_dual_into(&input, &base_duals, true, false, &mut scratch);
        assert!(direct.is_none());

        let mut btran_calls = 0usize;
        let basis = RecoverBasis {
            base_duals: &base_duals,
            base_rc: None,
            basic_vars: &[0],
            col_scale: &[1.0; 4],
            row_scale: &[1.0],
        };
        let recovered = try_recover_safe_dual_into(&input, &basis, false, &mut scratch, |dy| {
            btran_calls += 1;
            // B = [1.0], so B^{-T} dy = dy.
            let _ = dy;
        });
        assert!(recovered.is_none());
        // Pure-scale reuse avoids a redundant second BTRAN call when eps=1e-7 is 1000x eps=1e-10!
        assert_eq!(btran_calls, 1);
    }

    #[test]
    fn heavy_cancellation_in_bound_triggers_exact_fallback_without_precision_loss() {
        // Two finite columns with huge cancelling terms (+1e12 and -1e12) plus +1.0 offset.
        // FastBoundAcc's Higham margin exceeds 1e-11*(1 + |sum|), triggering exact add_directed!
        let input = SafeDualInput {
            min_obj_offset: 1.0,
            obj: &[1.0, -1.0],
            col_lb: &[1e12, 0.0],
            col_ub: &[1e12, 1e12],
            row_lhs: &[],
            row_rhs: &[],
            col_starts: &[0, 0, 0],
            col_rows: &[],
            col_vals: &[],
            row_starts: &[],
            row_cols: &[],
            row_vals: &[],
            all_vals_finite_nz: true,
            nonzero_obj_cols: None,
        };
        let mut scratch = SafeDualScratch::default();
        let (bound, _) = eval_unscaled_rc_and_safe_dual_into(&input, &[], true, true, &mut scratch);
        assert!(
            bound.is_some(),
            "exact fallback must certify cancelling bound"
        );
        if let Some(b) = bound {
            assert!(b <= 1.0 && (b - 1.0).abs() <= 1e-9, "got {b}");
        }
    }
}
