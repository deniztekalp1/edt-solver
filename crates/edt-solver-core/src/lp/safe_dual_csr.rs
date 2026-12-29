//! Sparse CSR and dense CSC evaluation helpers for Neumaier-Shcherbina safe dual certification.

use crate::lp::safe_dual::{
    FAST_ERR_COEFF, MAX_FAST_TERMS, SafeDualColStats, SafeDualInput, compute_reduced_cost_interval,
};

/// Single-cache-line per-column accumulator for sparse CSR scatter.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
struct ColAcc {
    sum: f64,
    abs_sum: f64,
    count: u32,
    mark: u32,
}

/// Reusable zero-allocation scratch buffers for Neumaier-Shcherbina safe dual bounding.
///
/// Resets to empty on [`Clone`] so cloned worker solvers pay no unnecessary memory overhead.
#[derive(Debug, Default)]
pub(crate) struct SafeDualScratch {
    pub(crate) row_duals: Vec<f64>,
    pub(crate) rc: Vec<f64>,
    pub(crate) active_rows: Vec<(usize, f64)>,
    col_acc: Vec<ColAcc>,
    stamp: u32,
    touched: Vec<usize>,
    pub(crate) dy: Vec<f64>,
    pub(crate) shifted_duals: Vec<f64>,
    pub(crate) unbounded_cols: Vec<usize>,
}

impl Clone for SafeDualScratch {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl SafeDualScratch {
    fn reset_csr_marks(&mut self, n: usize) -> u32 {
        if self.col_acc.len() < n {
            self.col_acc.resize(n, ColAcc::default());
        }
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            for acc in &mut self.col_acc {
                acc.mark = 0;
            }
            self.stamp = 1;
        }
        self.touched.clear();
        self.stamp
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum FastBoundResult {
    Bound(f64),
    Invalid,
    NeedsExactFallback,
}

/// Fast single-pass Higham-bounded accumulator for safe dual lower bounds.
///
/// Accumulates plain IEEE products `coeff * bound` and tracks `abs_sum` and `k`, replacing
/// per-column `term_bound_down` + `add_directed` `TwoSum` branches with a single rigorous
/// outward-rounded Higham error margin at finalization. Heavy cancellation or overflow triggers
/// [`FastBoundResult::NeedsExactFallback`] for exact `add_directed` summation.
#[derive(Debug, Clone, Copy)]
pub(super) struct FastBoundAcc {
    sum: f64,
    abs_sum: f64,
    k: usize,
    pub(super) valid: bool,
}

impl FastBoundAcc {
    #[inline]
    pub(super) fn new(min_obj_offset: f64, all_duals_finite: bool) -> Self {
        Self {
            sum: min_obj_offset,
            abs_sum: min_obj_offset.abs(),
            k: 0,
            valid: all_duals_finite && min_obj_offset.is_finite(),
        }
    }

    #[inline]
    pub(super) fn add_interval_term(&mut self, d_lo: f64, d_hi: f64, lb: f64, ub: f64) {
        if d_lo >= 0.0 {
            if lb == 0.0 || d_hi == 0.0 {
                return;
            }
            if !lb.is_finite() {
                self.valid = false;
                return;
            }
            let coeff = if lb > 0.0 { d_lo } else { d_hi };
            if coeff == 0.0 {
                return;
            }
            let p = coeff * lb;
            self.sum += p;
            self.abs_sum += p.abs();
            self.k += 1;
        } else if d_hi <= 0.0 {
            if ub == 0.0 || d_lo == 0.0 {
                return;
            }
            if !ub.is_finite() {
                self.valid = false;
                return;
            }
            let coeff = if ub > 0.0 { d_lo } else { d_hi };
            if coeff == 0.0 {
                return;
            }
            let p = coeff * ub;
            self.sum += p;
            self.abs_sum += p.abs();
            self.k += 1;
        } else {
            if !lb.is_finite() || !ub.is_finite() {
                self.valid = false;
                return;
            }
            let p = (d_lo * ub).min(d_hi * lb);
            self.sum += p;
            self.abs_sum += p.abs();
            self.k += 1;
        }
    }

    #[inline]
    pub(super) fn add_point_term(&mut self, coeff: f64, lb: f64, ub: f64) {
        if !coeff.is_finite() {
            self.valid = false;
            return;
        }
        if coeff == 0.0 {
            return;
        }
        let b = if coeff > 0.0 { lb } else { ub };
        if b == 0.0 {
            return;
        }
        if !b.is_finite() {
            self.valid = false;
            return;
        }
        let p = coeff * b;
        self.sum += p;
        self.abs_sum += p.abs();
        self.k += 1;
    }

    #[inline]
    pub(super) fn finalize_fast(&self) -> FastBoundResult {
        if !self.valid {
            return FastBoundResult::Invalid;
        }
        if self.k == 0 {
            return if self.sum.is_finite() {
                FastBoundResult::Bound(self.sum)
            } else {
                FastBoundResult::Invalid
            };
        }
        if !self.sum.is_finite() || !self.abs_sum.is_finite() || self.k > MAX_FAST_TERMS {
            return FastBoundResult::NeedsExactFallback;
        }
        let err = ((self.k + 3) as f64) * FAST_ERR_COEFF * self.abs_sum
            + ((self.k + 2) as f64) * f64::MIN_POSITIVE;
        if !err.is_finite() || err > 1e-11 * (1.0 + self.sum.abs()) {
            return FastBoundResult::NeedsExactFallback;
        }
        let out = (self.sum - err).next_down();
        if out.is_finite() {
            FastBoundResult::Bound(out)
        } else {
            FastBoundResult::NeedsExactFallback
        }
    }
}

pub(super) struct FastEvalState<'a> {
    pub(super) acc: &'a mut FastBoundAcc,
    pub(super) col_stats: &'a mut SafeDualColStats,
    pub(super) work: &'a mut u64,
    pub(super) need_rc: bool,
}

#[cold]
#[inline(never)]
fn finalize_col_slow(
    input: &SafeDualInput<'_>,
    row_duals: &[f64],
    col: usize,
    acc: &mut FastBoundAcc,
    state: &mut FastEvalState<'_>,
) -> f64 {
    let (s, e) = (input.col_starts[col], input.col_starts[col + 1]);
    let obj_j = input.obj[col];
    state.col_stats.exact_cols += 1;
    *state.work = state.work.saturating_add((e - s) as u64 + 1);
    let interval = compute_reduced_cost_interval(
        obj_j,
        &input.col_rows[s..e],
        &input.col_vals[s..e],
        row_duals,
    );
    if let Some((mid, d_lo, d_hi)) = interval {
        if acc.valid {
            acc.add_interval_term(d_lo, d_hi, input.col_lb[col], input.col_ub[col]);
        }
        mid
    } else {
        acc.valid = false;
        if state.need_rc {
            let dot: f64 = (s..e)
                .map(|p| input.col_vals[p] * row_duals[input.col_rows[p]])
                .sum();
            obj_j - dot
        } else {
            0.0
        }
    }
}

/// Register-resident single-branch column finalizer. Returns `Some(mid)` on the fast path
/// (updating `acc` and `fast_cols` in local registers) or `None` when the cold exact fallback
/// is required.
#[inline]
fn try_finalize_fast_inline(
    sum: f64,
    abs_sum: f64,
    count: usize,
    lb: f64,
    ub: f64,
    acc: &mut FastBoundAcc,
    fast_cols: &mut u64,
) -> Option<f64> {
    if count == 0 {
        if !sum.is_finite() {
            return None;
        }
        *fast_cols += 1;
        if acc.valid && sum != 0.0 {
            acc.add_point_term(sum, lb, ub);
        }
        return Some(sum);
    }
    let err =
        ((count + 3) as f64) * FAST_ERR_COEFF * abs_sum + ((count + 2) as f64) * f64::MIN_POSITIVE;
    let d_lo = sum - err;
    let d_hi = sum + err;
    let width = d_hi - d_lo;
    if !width.is_finite() || count > MAX_FAST_TERMS {
        return None;
    }
    if !acc.valid {
        return (width <= 1e-10 * (1.0 + sum.abs())).then(|| {
            *fast_cols += 1;
            sum
        });
    }
    if d_lo >= 0.0 {
        if width > 1e-10 * (1.0 + sum) {
            return None;
        }
        if lb == 0.0 {
            *fast_cols += 1;
            return Some(sum);
        }
        if lb.is_finite() {
            if width * lb.abs() > 1e-10 {
                return None;
            }
            let coeff = if lb > 0.0 { d_lo } else { d_hi };
            if coeff != 0.0 {
                let p = coeff * lb;
                acc.sum += p;
                acc.abs_sum += p.abs();
                acc.k += 1;
            }
            *fast_cols += 1;
            return Some(sum);
        }
        if d_lo > 0.0 {
            acc.valid = false;
            *fast_cols += 1;
            return Some(sum);
        }
        return None;
    }
    if d_hi <= 0.0 {
        if width > 1e-10 * (1.0 - sum) {
            return None;
        }
        if ub == 0.0 {
            *fast_cols += 1;
            return Some(sum);
        }
        if ub.is_finite() {
            if width * ub.abs() > 1e-10 {
                return None;
            }
            let coeff = if ub > 0.0 { d_lo } else { d_hi };
            if coeff != 0.0 {
                let p = coeff * ub;
                acc.sum += p;
                acc.abs_sum += p.abs();
                acc.k += 1;
            }
            *fast_cols += 1;
            return Some(sum);
        }
        if d_hi < 0.0 {
            acc.valid = false;
            *fast_cols += 1;
            return Some(sum);
        }
        return None;
    }
    // Straddles zero: d_lo < 0.0 < d_hi.
    if lb.is_finite()
        && ub.is_finite()
        && width <= 1e-10 * (1.0 + sum.abs())
        && width * lb.abs().max(ub.abs()) <= 1e-10
    {
        let p = (d_lo * ub).min(d_hi * lb);
        acc.sum += p;
        acc.abs_sum += p.abs();
        acc.k += 1;
        *fast_cols += 1;
        Some(sum)
    } else {
        None
    }
}

pub(super) fn compute_plain_unscaled_rc_into(
    input: &SafeDualInput<'_>,
    row_duals: &[f64],
    active_rows: &[(usize, f64)],
    use_sparse_csr: bool,
    active_nnz: usize,
    rc_out: &mut Vec<f64>,
) {
    let n = input.obj.len();
    rc_out.resize(n, 0.0);
    rc_out.copy_from_slice(input.obj);
    if use_sparse_csr {
        for &(r, y) in active_rows {
            for pos in input.row_starts[r]..input.row_starts[r + 1] {
                rc_out[input.row_cols[pos] as usize] -= input.row_vals[pos] * y;
            }
        }
        crate::work::add((n + row_duals.len() + active_nnz).max(1) as u64);
    } else {
        for (j, slot) in rc_out.iter_mut().enumerate().take(n) {
            let (s, e) = (input.col_starts[j], input.col_starts[j + 1]);
            let mut sum = *slot;
            for (&r, &a) in input.col_rows[s..e].iter().zip(&input.col_vals[s..e]) {
                let y = row_duals[r];
                if y != 0.0 {
                    sum -= a * y;
                }
            }
            *slot = sum;
        }
        crate::work::add((n + row_duals.len() + input.col_vals.len()).max(1) as u64);
    }
}

pub(super) fn eval_safe_dual_sparse_csr_fast(
    input: &SafeDualInput<'_>,
    row_duals: &[f64],
    active_rows: &[(usize, f64)],
    scratch: &mut SafeDualScratch,
    state: &mut FastEvalState<'_>,
) {
    let num_cols = input.obj.len();
    let stamp = scratch.reset_csr_marks(num_cols);
    let all_vals_finite = input.all_vals_finite_nz;

    for &(row, dual) in active_rows {
        let start = input.row_starts[row];
        let end = input.row_starts[row + 1];
        for (&col_u32, &coeff) in input.row_cols[start..end]
            .iter()
            .zip(&input.row_vals[start..end])
        {
            let col = col_u32 as usize;
            if !all_vals_finite {
                if !coeff.is_finite() {
                    let entry = &mut scratch.col_acc[col];
                    if entry.mark != stamp {
                        entry.mark = stamp;
                        scratch.touched.push(col);
                        entry.sum = input.obj[col];
                        entry.abs_sum = input.obj[col].abs();
                    }
                    entry.count = u32::MAX;
                    continue;
                }
                if coeff == 0.0 {
                    continue;
                }
            }
            let prod = (-coeff) * dual;
            let entry = &mut scratch.col_acc[col];
            if entry.mark == stamp {
                entry.sum += prod;
                entry.abs_sum += prod.abs();
                entry.count = entry.count.saturating_add(1);
            } else {
                entry.mark = stamp;
                scratch.touched.push(col);
                let c = input.obj[col];
                entry.sum = c + prod;
                entry.abs_sum = c.abs() + prod.abs();
                entry.count = 1;
            }
        }
    }

    if state.need_rc {
        scratch.rc.resize(num_cols, 0.0);
        scratch.rc.copy_from_slice(input.obj);
    }

    let mut acc = *state.acc;
    let mut fast_cols = 0u64;
    for &col in &scratch.touched {
        let entry = scratch.col_acc[col];
        let mid = if entry.count != u32::MAX
            && let Some(m) = try_finalize_fast_inline(
                entry.sum,
                entry.abs_sum,
                entry.count as usize,
                input.col_lb[col],
                input.col_ub[col],
                &mut acc,
                &mut fast_cols,
            ) {
            m
        } else {
            finalize_col_slow(input, row_duals, col, &mut acc, state)
        };
        if state.need_rc {
            scratch.rc[col] = mid;
        } else if !acc.valid {
            *state.acc = acc;
            state.col_stats.fast_cols += fast_cols;
            return;
        }
    }

    let untouched = num_cols.saturating_sub(scratch.touched.len());
    state.col_stats.fast_cols += fast_cols + untouched as u64;
    if acc.valid {
        add_untouched_sparse_cols(input, &scratch.col_acc, stamp, &mut acc);
    }
    *state.acc = acc;
}

#[inline]
fn add_untouched_sparse_cols(
    input: &SafeDualInput<'_>,
    col_acc: &[ColAcc],
    stamp: u32,
    acc: &mut FastBoundAcc,
) {
    if let Some(nz_cols) = input.nonzero_obj_cols {
        for &col_u32 in nz_cols {
            let col = col_u32 as usize;
            if col_acc[col].mark != stamp {
                acc.add_point_term(input.obj[col], input.col_lb[col], input.col_ub[col]);
                if !acc.valid {
                    return;
                }
            }
        }
    } else {
        for col in 0..input.obj.len() {
            if col_acc[col].mark != stamp {
                let c = input.obj[col];
                if c != 0.0 {
                    acc.add_point_term(c, input.col_lb[col], input.col_ub[col]);
                    if !acc.valid {
                        return;
                    }
                }
            }
        }
    }
}

fn eval_dense_fast_inner<const NEED_RC: bool>(
    input: &SafeDualInput<'_>,
    row_duals: &[f64],
    rc_out: &mut [f64],
    state: &mut FastEvalState<'_>,
) {
    let num_cols = input.obj.len();
    let col_starts = input.col_starts;
    let col_rows = input.col_rows;
    let col_vals = input.col_vals;
    let obj = input.obj;
    let col_lb = input.col_lb;
    let col_ub = input.col_ub;

    let mut acc = *state.acc;
    let mut fast_cols = 0u64;
    let mut start = col_starts[0];
    for col in 0..num_cols {
        let end = col_starts[col + 1];
        let obj_j = obj[col];
        let mut sum = obj_j;
        let mut abs_sum = obj_j.abs();
        let mut k = 0usize;
        for (&r, &a) in col_rows[start..end].iter().zip(&col_vals[start..end]) {
            let y = row_duals[r];
            let prod = (-a) * y;
            sum += prod;
            abs_sum += prod.abs();
            k += usize::from(y != 0.0);
        }
        start = end;

        let mid = if let Some(m) = try_finalize_fast_inline(
            sum,
            abs_sum,
            k,
            col_lb[col],
            col_ub[col],
            &mut acc,
            &mut fast_cols,
        ) {
            m
        } else {
            finalize_col_slow(input, row_duals, col, &mut acc, state)
        };
        if NEED_RC {
            rc_out[col] = mid;
        } else if !acc.valid {
            break;
        }
    }
    *state.acc = acc;
    state.col_stats.fast_cols += fast_cols;
}

pub(super) fn eval_safe_dual_dense_fast(
    input: &SafeDualInput<'_>,
    row_duals: &[f64],
    all_duals_finite: bool,
    rc_out: &mut Vec<f64>,
    state: &mut FastEvalState<'_>,
) {
    let num_cols = input.obj.len();
    if state.need_rc {
        rc_out.resize(num_cols, 0.0);
    }
    if all_duals_finite && input.all_vals_finite_nz && num_cols > 0 {
        if state.need_rc {
            eval_dense_fast_inner::<true>(input, row_duals, rc_out, state);
        } else {
            eval_dense_fast_inner::<false>(input, row_duals, &mut [], state);
        }
        return;
    }

    let col_starts = input.col_starts;
    let col_rows = input.col_rows;
    let col_vals = input.col_vals;
    let mut acc = *state.acc;
    let mut fast_cols = 0u64;
    for col in 0..num_cols {
        let start = col_starts[col];
        let end = col_starts[col + 1];
        let obj_j = input.obj[col];
        let fast_m = if all_duals_finite {
            let mut sum = obj_j;
            let mut abs_sum = obj_j.abs();
            let mut k = 0usize;
            let mut ok = true;
            for (&r, &a) in col_rows[start..end].iter().zip(&col_vals[start..end]) {
                let y = row_duals[r];
                if !a.is_finite() {
                    ok = false;
                    break;
                }
                if a == 0.0 || y == 0.0 {
                    continue;
                }
                let prod = (-a) * y;
                sum += prod;
                abs_sum += prod.abs();
                k += 1;
            }
            if ok {
                try_finalize_fast_inline(
                    sum,
                    abs_sum,
                    k,
                    input.col_lb[col],
                    input.col_ub[col],
                    &mut acc,
                    &mut fast_cols,
                )
            } else {
                None
            }
        } else {
            None
        };
        let mid =
            fast_m.unwrap_or_else(|| finalize_col_slow(input, row_duals, col, &mut acc, state));
        if state.need_rc {
            rc_out[col] = mid;
        } else if !acc.valid {
            break;
        }
    }
    *state.acc = acc;
    state.col_stats.fast_cols += fast_cols;
}
