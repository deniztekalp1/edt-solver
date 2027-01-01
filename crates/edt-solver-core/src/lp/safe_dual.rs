//! Exact outward-rounded Neumaier-Shcherbina safe dual bounding, sparse CSR evaluation,
//! and dual-certificate recovery on unscaled LP data.

use crate::lp::ScaledLpModel;

const MAX_FAST_TERMS: usize = 10_000_000;
const FAST_ERR_COEFF: f64 = 1.15e-16;

#[derive(Clone, Copy)]
pub(crate) struct CscView<'a> {
    pub(crate) starts: &'a [usize],
    pub(crate) rows: &'a [usize],
    pub(crate) vals: &'a [f64],
}

#[derive(Clone, Copy)]
pub(crate) struct CsrView<'a> {
    pub(crate) starts: &'a [usize],
    pub(crate) cols: &'a [u32],
    pub(crate) vals: &'a [f64],
}

#[cfg(test)]
impl CsrView<'_> {
    pub(crate) const EMPTY: Self = Self {
        starts: &[],
        cols: &[],
        vals: &[],
    };
}

/// Inputs for exact Neumaier-Shcherbina safe dual bounding on an unscaled LP matrix.
#[derive(Clone, Copy)]
pub(crate) struct SafeDualInput<'a> {
    pub(crate) min_obj_offset: f64,
    pub(crate) obj: &'a [f64],
    pub(crate) col_lb: &'a [f64],
    pub(crate) col_ub: &'a [f64],
    pub(crate) row_lhs: &'a [f64],
    pub(crate) row_rhs: &'a [f64],
    pub(crate) csc: CscView<'a>,
    pub(crate) csr: CsrView<'a>,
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
            csc: CscView {
                starts: model.col_starts(),
                rows: model.col_rows(),
                vals: model.orig_col_vals(),
            },
            csr: CsrView {
                starts: model.row_starts(),
                cols: model.row_cols(),
                vals: model.orig_row_vals(),
            },
            all_vals_finite_nz: model.all_orig_vals_finite_nz(),
            nonzero_obj_cols: obj_override.is_none().then(|| model.nonzero_obj_cols()),
        }
    }
}

/// Basis and scaling context for dual-certificate recovery.
pub(crate) struct RecoverBasis<'a> {
    pub(crate) base_duals: &'a [f64],
    pub(crate) base_rc: Option<&'a [f64]>,
    pub(crate) basic_vars: &'a [usize],
    pub(crate) col_scale: &'a [f64],
    pub(crate) row_scale: &'a [f64],
}

#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
struct ColAcc {
    sum: f64,
    abs_sum: f64,
    count: u32,
    mark: u32,
}

/// Reusable zero-allocation scratch buffers for Neumaier-Shcherbina safe dual bounding.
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
            self.col_acc.iter_mut().for_each(|a| a.mark = 0);
            self.stamp = 1;
        }
        self.touched.clear();
        self.stamp
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SafeDualColStats {
    pub(crate) fast_cols: u64,
    pub(crate) exact_cols: u64,
}

#[inline]
pub(crate) fn add_directed(a: f64, b: f64, up: bool) -> f64 {
    let sum = a + b;
    if !sum.is_finite() {
        return sum;
    }
    let diff = sum - a;
    let err = (a - (sum - diff)) + (b - diff);
    match (
        up,
        !err.is_finite() || (if up { err > 0.0 } else { err < 0.0 }),
    ) {
        (true, true) => sum.next_up(),
        (false, true) => sum.next_down(),
        (_, false) => sum,
    }
}

#[inline]
pub(crate) fn term_bound_down(coeff: f64, lb: f64, ub: f64) -> Option<f64> {
    const NORM_THRESHOLD: f64 = f64::MIN_POSITIVE * ((1u64 << 53) as f64);
    if !coeff.is_finite() {
        return None;
    }
    if coeff == 0.0 {
        return Some(0.0);
    }
    let b = if coeff > 0.0 { lb } else { ub };
    if !b.is_finite() {
        return None;
    }
    if b == 0.0 {
        return Some(0.0);
    }
    let p = coeff * b;
    let out = if p.is_finite() && p.abs() >= NORM_THRESHOLD && coeff.mul_add(b, -p) >= 0.0 {
        p
    } else {
        p.next_down()
    };
    (p.is_finite() && out.is_finite()).then_some(out)
}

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

/// Error-free `TwoProd` + `TwoSum` enclosure `(mid, d_lo, d_hi)` for `c_j - sum a_{ij} y_i`.
#[cold]
#[inline(never)]
pub(crate) fn compute_reduced_cost_interval(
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

#[inline]
fn higham_err(k: usize, abs_sum: f64) -> f64 {
    ((k + 3) as f64) * FAST_ERR_COEFF * abs_sum + ((k + 2) as f64) * f64::MIN_POSITIVE
}

#[inline]
pub(crate) fn compute_reduced_cost_interval_fast(
    obj_j: f64,
    col_rows: &[usize],
    col_vals: &[f64],
    row_duals: &[f64],
) -> Option<(f64, f64, f64)> {
    if !obj_j.is_finite() || col_rows.len() > MAX_FAST_TERMS {
        return None;
    }
    let (mut sum, mut abs_sum, mut k) = (obj_j, obj_j.abs(), 0usize);
    for (&r, &a) in col_rows.iter().zip(col_vals.iter()) {
        let y = row_duals[r];
        if !a.is_finite() || !y.is_finite() {
            return None;
        }
        if a != 0.0 && y != 0.0 {
            let p = (-a) * y;
            sum += p;
            abs_sum += p.abs();
            k += 1;
        }
    }
    if !sum.is_finite() || !abs_sum.is_finite() {
        return None;
    }
    if k == 0 {
        return Some((sum, sum, sum));
    }
    let err = higham_err(k, abs_sum);
    let (d_lo, d_hi) = (sum - err, sum + err);
    (d_lo.is_finite() && d_hi.is_finite()).then_some((sum, d_lo, d_hi))
}

#[derive(Debug, Clone, Copy)]
enum FastBoundResult {
    Bound(f64),
    Invalid,
    NeedsExactFallback,
}

#[derive(Debug, Clone, Copy)]
struct FastBoundAcc {
    sum: f64,
    abs_sum: f64,
    k: usize,
    valid: bool,
}

impl FastBoundAcc {
    #[inline]
    fn new(min_obj_offset: f64) -> Self {
        Self {
            sum: min_obj_offset,
            abs_sum: min_obj_offset.abs(),
            k: 0,
            valid: min_obj_offset.is_finite(),
        }
    }

    #[inline]
    fn push_prod(&mut self, p: f64) {
        self.sum += p;
        self.abs_sum += p.abs();
        self.k += 1;
    }

    #[inline]
    fn add_interval_term(&mut self, d_lo: f64, d_hi: f64, lb: f64, ub: f64) {
        let bound = if d_lo >= 0.0 {
            lb
        } else if d_hi <= 0.0 {
            ub
        } else {
            if !lb.is_finite() || !ub.is_finite() {
                self.valid = false;
            } else {
                self.push_prod((d_lo * ub).min(d_hi * lb));
            }
            return;
        };
        if bound == 0.0 || (d_lo == 0.0 && d_hi == 0.0) {
            return;
        }
        if !bound.is_finite() {
            self.valid = false;
            return;
        }
        let coeff = if bound > 0.0 { d_lo } else { d_hi };
        if coeff != 0.0 {
            self.push_prod(coeff * bound);
        }
    }

    #[inline]
    fn add_point_term(&mut self, coeff: f64, lb: f64, ub: f64) {
        if !coeff.is_finite() {
            self.valid = false;
        } else if coeff != 0.0 {
            let b = if coeff > 0.0 { lb } else { ub };
            if !b.is_finite() {
                self.valid = false;
            } else if b != 0.0 {
                self.push_prod(coeff * b);
            }
        }
    }

    #[inline]
    fn finalize_fast(&self) -> FastBoundResult {
        if !self.valid || (self.k == 0 && !self.sum.is_finite()) {
            return FastBoundResult::Invalid;
        }
        if self.k == 0 {
            return FastBoundResult::Bound(self.sum);
        }
        if !self.sum.is_finite() || !self.abs_sum.is_finite() || self.k > MAX_FAST_TERMS {
            return FastBoundResult::NeedsExactFallback;
        }
        let err = higham_err(self.k, self.abs_sum);
        let out = (self.sum - err).next_down();
        if err.is_finite() && err <= 1e-11 * (1.0 + self.sum.abs()) && out.is_finite() {
            FastBoundResult::Bound(out)
        } else {
            FastBoundResult::NeedsExactFallback
        }
    }
}

struct FastEvalState<'a> {
    acc: &'a mut FastBoundAcc,
    col_stats: &'a mut SafeDualColStats,
    work: &'a mut u64,
    need_rc: bool,
}

#[inline]
fn try_finalize_fast_inline(
    sum: f64,
    abs_sum: f64,
    count: usize,
    bounds: (f64, f64),
    acc: &mut FastBoundAcc,
    fast_cols: &mut u64,
) -> Option<f64> {
    let (lb, ub) = bounds;
    if count == 0 {
        return sum.is_finite().then(|| {
            *fast_cols += 1;
            if acc.valid && sum != 0.0 {
                acc.add_point_term(sum, lb, ub);
            }
            sum
        });
    }
    let err = higham_err(count, abs_sum);
    let (d_lo, d_hi) = (sum - err, sum + err);
    let width = d_hi - d_lo;
    if !width.is_finite() || count > MAX_FAST_TERMS || width > 1e-10 * (1.0 + sum.abs()) {
        return None;
    }
    if !acc.valid {
        *fast_cols += 1;
        return Some(sum);
    }
    if d_lo >= 0.0 || d_hi <= 0.0 {
        let (bound, strict_nz) = if d_lo >= 0.0 {
            (lb, d_lo > 0.0)
        } else {
            (ub, d_hi < 0.0)
        };
        if bound == 0.0 {
            *fast_cols += 1;
            return Some(sum);
        }
        if bound.is_finite() {
            if width * bound.abs() > 1e-10 {
                return None;
            }
            let coeff = if bound > 0.0 { d_lo } else { d_hi };
            if coeff != 0.0 {
                acc.push_prod(coeff * bound);
            }
            *fast_cols += 1;
            return Some(sum);
        }
        return strict_nz.then(|| {
            acc.valid = false;
            *fast_cols += 1;
            sum
        });
    }
    (lb.is_finite() && ub.is_finite() && width * lb.abs().max(ub.abs()) <= 1e-10).then(|| {
        acc.push_prod((d_lo * ub).min(d_hi * lb));
        *fast_cols += 1;
        sum
    })
}

fn compute_plain_unscaled_rc_into(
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
            for pos in input.csr.starts[r]..input.csr.starts[r + 1] {
                rc_out[input.csr.cols[pos] as usize] -= input.csr.vals[pos] * y;
            }
        }
        crate::work::add((n + row_duals.len() + active_nnz).max(1) as u64);
        return;
    }
    for (j, slot) in rc_out.iter_mut().enumerate().take(n) {
        let (s, e) = (input.csc.starts[j], input.csc.starts[j + 1]);
        for (&r, &a) in input.csc.rows[s..e].iter().zip(&input.csc.vals[s..e]) {
            if row_duals[r] != 0.0 {
                *slot -= a * row_duals[r];
            }
        }
    }
    crate::work::add((n + row_duals.len() + input.csc.vals.len()).max(1) as u64);
}

#[inline]
fn finalize_col_fast_or_slow(
    input: &SafeDualInput<'_>,
    row_duals: &[f64],
    col: usize,
    fast_args: Option<(f64, f64, usize)>,
    acc: &mut FastBoundAcc,
    fast_cols: &mut u64,
    state: &mut FastEvalState<'_>,
) -> f64 {
    if let Some((sum, abs_sum, k)) = fast_args
        && let Some(mid) = try_finalize_fast_inline(
            sum,
            abs_sum,
            k,
            (input.col_lb[col], input.col_ub[col]),
            acc,
            fast_cols,
        )
    {
        return mid;
    }
    let (s, e) = (input.csc.starts[col], input.csc.starts[col + 1]);
    let obj_j = input.obj[col];
    state.col_stats.exact_cols += 1;
    *state.work = state.work.saturating_add((e - s) as u64 + 1);
    if let Some((mid, d_lo, d_hi)) = compute_reduced_cost_interval(
        obj_j,
        &input.csc.rows[s..e],
        &input.csc.vals[s..e],
        row_duals,
    ) {
        if acc.valid {
            acc.add_interval_term(d_lo, d_hi, input.col_lb[col], input.col_ub[col]);
        }
        mid
    } else {
        acc.valid = false;
        if state.need_rc {
            obj_j
                - (s..e)
                    .map(|p| input.csc.vals[p] * row_duals[input.csc.rows[p]])
                    .sum::<f64>()
        } else {
            0.0
        }
    }
}

fn eval_safe_dual_sparse_csr_fast(
    input: &SafeDualInput<'_>,
    row_duals: &[f64],
    active_rows: &[(usize, f64)],
    scratch: &mut SafeDualScratch,
    state: &mut FastEvalState<'_>,
) {
    let num_cols = input.obj.len();
    let stamp = scratch.reset_csr_marks(num_cols);
    for &(row, dual) in active_rows {
        let (start, end) = (input.csr.starts[row], input.csr.starts[row + 1]);
        for (&col_u32, &coeff) in input.csr.cols[start..end]
            .iter()
            .zip(&input.csr.vals[start..end])
        {
            let col = col_u32 as usize;
            let entry = &mut scratch.col_acc[col];
            if !input.all_vals_finite_nz && (!coeff.is_finite() || coeff == 0.0) {
                if !coeff.is_finite() {
                    if entry.mark != stamp {
                        entry.mark = stamp;
                        scratch.touched.push(col);
                    }
                    entry.count = u32::MAX;
                }
                continue;
            }
            let prod = (-coeff) * dual;
            if entry.mark == stamp {
                entry.sum += prod;
                entry.abs_sum += prod.abs();
                entry.count = entry.count.saturating_add(1);
            } else {
                entry.mark = stamp;
                scratch.touched.push(col);
                let c = input.obj[col];
                (entry.sum, entry.abs_sum, entry.count) = (c + prod, c.abs() + prod.abs(), 1);
            }
        }
    }
    if state.need_rc {
        scratch.rc.resize(num_cols, 0.0);
        scratch.rc.copy_from_slice(input.obj);
    }
    let (mut acc, mut fast_cols) = (*state.acc, 0u64);
    for &col in &scratch.touched {
        let e = scratch.col_acc[col];
        let mid = finalize_col_fast_or_slow(
            input,
            row_duals,
            col,
            (e.count != u32::MAX).then_some((e.sum, e.abs_sum, e.count as usize)),
            &mut acc,
            &mut fast_cols,
            state,
        );
        if state.need_rc {
            scratch.rc[col] = mid;
        } else if !acc.valid {
            *state.acc = acc;
            state.col_stats.fast_cols += fast_cols;
            return;
        }
    }
    state.col_stats.fast_cols += fast_cols + num_cols.saturating_sub(scratch.touched.len()) as u64;
    if acc.valid {
        let step_col = |col: usize, acc: &mut FastBoundAcc| -> bool {
            if scratch.col_acc[col].mark != stamp && input.obj[col] != 0.0 {
                acc.add_point_term(input.obj[col], input.col_lb[col], input.col_ub[col]);
            }
            acc.valid
        };
        if let Some(nz) = input.nonzero_obj_cols {
            let _ = nz.iter().all(|&c| step_col(c as usize, &mut acc));
        } else {
            let _ = (0..num_cols).all(|col| step_col(col, &mut acc));
        }
    }
    *state.acc = acc;
}

fn eval_dense_fast_inner<const ALL_FINITE_NZ: bool>(
    input: &SafeDualInput<'_>,
    row_duals: &[f64],
    rc_out: &mut [f64],
    state: &mut FastEvalState<'_>,
) {
    let (col_starts, col_rows, col_vals) = (input.csc.starts, input.csc.rows, input.csc.vals);
    let (mut acc, mut fast_cols, mut start) = (*state.acc, 0u64, col_starts[0]);
    let need_rc = state.need_rc;
    for col in 0..input.obj.len() {
        let end = col_starts[col + 1];
        let obj_j = input.obj[col];
        let (mut sum, mut abs_sum, mut k, mut ok) = (obj_j, obj_j.abs(), 0usize, true);
        for (&r, &a) in col_rows[start..end].iter().zip(&col_vals[start..end]) {
            let y = row_duals[r];
            if ALL_FINITE_NZ {
                let prod = (-a) * y;
                sum += prod;
                abs_sum += prod.abs();
                k += usize::from(y != 0.0);
            } else if !a.is_finite() {
                ok = false;
                break;
            } else if a != 0.0 && y != 0.0 {
                let prod = (-a) * y;
                sum += prod;
                abs_sum += prod.abs();
                k += 1;
            }
        }
        start = end;
        let mid = finalize_col_fast_or_slow(
            input,
            row_duals,
            col,
            ok.then_some((sum, abs_sum, k)),
            &mut acc,
            &mut fast_cols,
            state,
        );
        if need_rc {
            rc_out[col] = mid;
        } else if !acc.valid {
            break;
        }
    }
    *state.acc = acc;
    state.col_stats.fast_cols += fast_cols;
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
    let (num_rows, num_cols, nnz) = (input.row_lhs.len(), input.obj.len(), input.csc.vals.len());
    let has_csr = input.csr.starts.len() == num_rows + 1
        && input.csr.starts.first() == Some(&0)
        && input.csr.starts.last() == Some(&nnz)
        && input.csr.cols.len() == nnz
        && input.csr.vals.len() == nnz;
    let mut active_rows = std::mem::take(&mut scratch.active_rows);
    active_rows.clear();
    let (mut all_duals_finite, mut active_nnz) = (true, 0usize);
    for (r, &dual) in row_duals.iter().enumerate().take(num_rows) {
        if !dual.is_finite() {
            all_duals_finite = false;
            break;
        }
        if dual != 0.0 {
            active_nnz += usize::from(has_csr)
                * (input.csr.starts.get(r + 1).copied().unwrap_or(0)
                    - input.csr.starts.get(r).copied().unwrap_or(0));
            active_rows.push((r, dual));
        }
    }
    let use_sparse_csr = has_csr && all_duals_finite && active_nnz.saturating_mul(3) < nnz;

    if !want_safe_bound || !all_duals_finite {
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
    let mut acc = FastBoundAcc::new(input.min_obj_offset);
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
        } else if num_cols > 0 {
            if need_rc {
                scratch.rc.resize(num_cols, 0.0);
            }
            let rc_buf = if need_rc {
                scratch.rc.as_mut_slice()
            } else {
                &mut []
            };
            if input.all_vals_finite_nz {
                eval_dense_fast_inner::<true>(input, row_duals, rc_buf, &mut state);
            } else {
                eval_dense_fast_inner::<false>(input, row_duals, rc_buf, &mut state);
            }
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
                need_rc.then_some(scratch.rc.as_mut_slice()),
                &mut col_stats,
                &mut work,
            )
        }
    };

    #[cfg(feature = "paranoia")]
    paranoia_crosscheck_sparse_vs_dense(
        input,
        row_duals,
        need_rc.then_some(scratch.rc.as_slice()),
        bound,
    );

    crate::work::add(work.max(1));
    (bound.filter(|v| v.is_finite()), col_stats)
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

fn eval_safe_dual_dense_exact_acc(
    input: &SafeDualInput<'_>,
    row_duals: &[f64],
    mut reduced_costs: Option<&mut [f64]>,
    col_stats: &mut SafeDualColStats,
    work: &mut u64,
) -> Option<f64> {
    let mut bound = input
        .min_obj_offset
        .is_finite()
        .then_some(input.min_obj_offset);
    for col in 0..input.obj.len() {
        let (s, e) = (input.csc.starts[col], input.csc.starts[col + 1]);
        let (lb, ub) = (input.col_lb[col], input.col_ub[col]);
        col_stats.exact_cols += 1;
        *work = work.saturating_add((e - s) as u64 + 1);
        let interval = compute_reduced_cost_interval(
            input.obj[col],
            &input.csc.rows[s..e],
            &input.csc.vals[s..e],
            row_duals,
        );
        let mid = if let Some((mid, lo, hi)) = interval {
            if let Some(b) = bound
                && !((lo >= 0.0 && lb == 0.0) || (hi <= 0.0 && ub == 0.0))
            {
                bound = term_bound_down(lo, lb, ub)
                    .zip(term_bound_down(hi, lb, ub))
                    .map(|(a, c)| add_directed(b, a.min(c), false))
                    .filter(|v| v.is_finite());
            }
            mid
        } else {
            bound = None;
            input.obj[col]
                - (s..e)
                    .map(|p| input.csc.vals[p] * row_duals[input.csc.rows[p]])
                    .sum::<f64>()
        };
        if let Some(rc) = reduced_costs.as_deref_mut() {
            rc[col] = mid;
        }
    }
    for (row, &dual) in row_duals.iter().enumerate().take(input.row_lhs.len()) {
        if dual != 0.0 {
            bound = bound.and_then(|b| {
                let t = term_bound_down(dual, input.row_lhs[row], input.row_rhs[row])?;
                let next = add_directed(b, t, false);
                next.is_finite().then_some(next)
            });
        }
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
    let (mut dense_stats, mut dummy_work) = (SafeDualColStats::default(), 0u64);
    let dense_bound = eval_safe_dual_dense_exact_acc(
        input,
        row_duals,
        Some(&mut dense_rc),
        &mut dense_stats,
        &mut dummy_work,
    );
    match (sparse_bound, dense_bound) {
        (Some(sb), Some(db)) => assert!(
            (sb - db).abs() <= 1e-8 * (1.0 + db.abs().max(sb.abs())),
            "PARANOIA safe_dual sparse/dense bound mismatch: sparse={sb}, dense={db}"
        ),
        (None, None) => {}
        (sb, db) => assert_eq!(
            sb.is_some(),
            db.is_some(),
            "PARANOIA safe_dual presence mismatch"
        ),
    }
    if let Some(src) = sparse_rc {
        for (col, (&sr, &dr)) in src.iter().zip(dense_rc.iter()).enumerate() {
            assert!(
                (sr - dr).abs() <= 1e-8 * (1.0 + dr.abs().max(sr.abs())),
                "PARANOIA safe_dual rc mismatch col {col}: sparse={sr}, dense={dr}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Dual-certificate recovery (free-var refinement + BTRAN shift + radial scale)
// ---------------------------------------------------------------------------

struct RecoverCtx<'a> {
    input: &'a SafeDualInput<'a>,
    basis: &'a RecoverBasis<'a>,
    unbounded: &'a [usize],
    need_rc: bool,
}

impl RecoverCtx<'_> {
    #[inline]
    fn col_base_rc(&self, j: usize) -> f64 {
        if let Some(rc) = self.basis.base_rc {
            return rc[j];
        }
        let (s, e) = (self.input.csc.starts[j], self.input.csc.starts[j + 1]);
        let mut sum = self.input.obj[j];
        for p in s..e {
            let y = self.basis.base_duals[self.input.csc.rows[p]];
            if y != 0.0 {
                sum -= self.input.csc.vals[p] * y;
            }
        }
        sum
    }

    fn precheck(&self, shifted_duals: &[f64]) -> bool {
        let mut work = shifted_duals.len() as u64;
        let rows_ok = shifted_duals.iter().enumerate().all(|(r, &y)| {
            y.is_finite()
                && (y == 0.0
                    || term_bound_down(y, self.input.row_lhs[r], self.input.row_rhs[r]).is_some())
        });
        if !rows_ok {
            crate::work::add(work.max(1));
            return false;
        }
        for &j in self.unbounded {
            let (s, e) = (self.input.csc.starts[j], self.input.csc.starts[j + 1]);
            work = work.saturating_add((e - s) as u64 + 1);
            let (lb, ub) = (self.input.col_lb[j], self.input.col_ub[j]);
            let ok = |iv: Option<(f64, f64, f64)>| {
                iv.is_some_and(|(_, lo, hi)| {
                    term_bound_down(lo, lb, ub).is_some() && term_bound_down(hi, lb, ub).is_some()
                })
            };
            let (rows, vals) = (&self.input.csc.rows[s..e], &self.input.csc.vals[s..e]);
            let fast =
                compute_reduced_cost_interval_fast(self.input.obj[j], rows, vals, shifted_duals);
            if ok(fast) {
                continue;
            }
            let straddles = fast.is_none_or(|(_, lo, hi)| lo <= 0.0 && hi >= 0.0);
            if !straddles {
                crate::work::add(work.max(1));
                return false;
            }
            work = work.saturating_add((e - s) as u64 + 1);
            if !ok(compute_reduced_cost_interval(
                self.input.obj[j],
                rows,
                vals,
                shifted_duals,
            )) {
                crate::work::add(work.max(1));
                return false;
            }
        }
        crate::work::add(work.max(1));
        true
    }

    fn eval_candidate(&self, shifted: &[f64], scratch: &mut SafeDualScratch) -> Option<f64> {
        if !self.precheck(shifted) {
            return None;
        }
        let b =
            eval_unscaled_rc_and_safe_dual_into(self.input, shifted, true, self.need_rc, scratch)
                .0?;
        scratch.row_duals.resize(shifted.len(), 0.0);
        scratch.row_duals.copy_from_slice(shifted);
        Some(b)
    }

    fn apply_shift_and_eval(
        &self,
        dy: &[f64],
        shifted: &mut Vec<f64>,
        scratch: &mut SafeDualScratch,
    ) -> Option<f64> {
        shifted.resize(self.basis.base_duals.len(), 0.0);
        for (i, slot) in shifted.iter_mut().enumerate() {
            *slot = clamp_row_dual(
                self.basis.base_duals[i] + dy[i] * self.basis.row_scale[i],
                self.input.row_lhs[i],
                self.input.row_rhs[i],
            );
        }
        self.eval_candidate(shifted, scratch)
    }

    fn try_radial(&self, shifted: &mut Vec<f64>, scratch: &mut SafeDualScratch) -> Option<f64> {
        let (mut req, mut max_alpha) = (0.0_f64, 1e-3_f64);
        for &j in self.unbounded {
            let (lb, ub) = (self.input.col_lb[j], self.input.col_ub[j]);
            let (rc, obj) = (self.col_base_rc(j), self.input.obj[j]);
            if !rc.is_finite() || !obj.is_finite() {
                return None;
            }
            let (lb_fin, ub_fin) = (lb.is_finite(), ub.is_finite());
            if !(lb_fin ^ ub_fin) {
                if term_bound_down(rc, lb, ub).is_none() || obj != 0.0 {
                    return None;
                }
                continue;
            }
            let sign = if lb_fin { 1.0 } else { -1.0 };
            let (s_rc, s_obj) = (sign * rc, sign * obj);
            if term_bound_down(rc, lb, ub).is_none() {
                let need = (s_rc < 0.0 && s_obj > 0.0)
                    .then_some((-s_rc) / s_obj)
                    .filter(|v| v.is_finite())?;
                req = req.max(need);
            } else if s_obj < 0.0 {
                max_alpha = max_alpha.min(s_rc / (s_rc - s_obj));
            }
        }
        let ok_all = |s: &[f64]| s.iter().all(|v| v.is_finite());
        let finite_base = ok_all(self.input.obj)
            && self
                .basis
                .base_rc
                .map_or_else(|| ok_all(self.basis.base_duals), ok_all);
        if req > max_alpha || max_alpha <= 0.0 || !finite_base {
            return None;
        }
        let cands = if req > 0.0 {
            let b = req.max(1e-12);
            [b * 2.0, b * 8.0]
        } else {
            [1e-12, 1e-9]
        };
        shifted.resize(self.basis.base_duals.len(), 0.0);
        for alpha in cands.into_iter().filter(|&a| a <= max_alpha) {
            for (i, slot) in shifted.iter_mut().enumerate() {
                *slot = clamp_row_dual(
                    (1.0 - alpha) * self.basis.base_duals[i],
                    self.input.row_lhs[i],
                    self.input.row_rhs[i],
                );
            }
            if let Some(b) = self.eval_candidate(shifted, scratch) {
                return Some(b);
            }
        }
        None
    }

    fn build_btran_rhs(&self, eps: f64, check_pure: bool, dy: &mut [f64]) -> (bool, bool) {
        let n = self.input.obj.len();
        dy.fill(0.0);
        let (mut any_rhs, mut pure) = (false, check_pure);
        for (p, &v) in self.basis.basic_vars.iter().enumerate() {
            if v >= n || !(self.input.col_lb[v].is_finite() ^ self.input.col_ub[v].is_finite()) {
                continue;
            }
            let sign = if self.input.col_lb[v].is_finite() {
                1.0
            } else {
                -1.0
            };
            let signed_rc = sign * self.col_base_rc(v);
            let abs_c = 1.0 + self.input.obj[v].abs();
            let (scale_mag, max_shift) = (eps * abs_c, 1e-4 * abs_c);
            if signed_rc <= scale_mag {
                let viol_4 = (-signed_rc).max(0.0) * 4.0;
                let shift = scale_mag.max(viol_4);
                if shift <= max_shift {
                    dy[p] = -sign * shift * self.basis.col_scale[v];
                    any_rhs = true;
                    if viol_4 > scale_mag || 1e-7 * abs_c > max_shift {
                        pure = false;
                    }
                } else {
                    pure = false;
                }
            } else if signed_rc <= 1e-7 * abs_c {
                pure = false;
            }
        }
        (any_rhs, pure)
    }

    fn try_free_var(
        &self,
        dy: &mut Vec<f64>,
        shifted: &mut Vec<f64>,
        scratch: &mut SafeDualScratch,
        btran_dense: &mut impl FnMut(&mut [f64]),
    ) -> Option<f64> {
        let (m, n) = (self.basis.base_duals.len(), self.input.obj.len());
        if !self.basis.basic_vars.iter().any(|&v| {
            v < n && !self.input.col_lb[v].is_finite() && !self.input.col_ub[v].is_finite()
        }) {
            return None;
        }
        dy.resize(m, 0.0);
        let mut any_rhs = false;
        for (p, &v) in self.basis.basic_vars.iter().enumerate() {
            let r_p = if v < n {
                let (s, e) = (self.input.csc.starts[v], self.input.csc.starts[v + 1]);
                compute_reduced_cost_interval(
                    self.input.obj[v],
                    &self.input.csc.rows[s..e],
                    &self.input.csc.vals[s..e],
                    self.basis.base_duals,
                )
                .map_or(0.0, |(mid, _, _)| mid * self.basis.col_scale[v])
            } else {
                self.basis.base_duals[v - n] / self.basis.row_scale[v - n]
            };
            let ok = r_p != 0.0 && r_p.is_finite();
            dy[p] = if ok { r_p } else { 0.0 };
            any_rhs |= ok;
        }
        if !any_rhs {
            return None;
        }
        btran_dense(dy);
        self.apply_shift_and_eval(dy, shifted, scratch)
    }

    fn try_btran_shift(
        &self,
        dy: &mut Vec<f64>,
        shifted: &mut Vec<f64>,
        scratch: &mut SafeDualScratch,
        btran_dense: &mut impl FnMut(&mut [f64]),
    ) -> Option<f64> {
        let n = self.input.obj.len();
        if !self.basis.basic_vars.iter().any(|&v| {
            v < n && (self.input.col_lb[v].is_finite() ^ self.input.col_ub[v].is_finite())
        }) {
            return None;
        }
        dy.resize(self.basis.base_duals.len(), 0.0);
        let mut reusable_scale: Option<f64> = None;
        for (idx, eps) in [1e-10_f64, 1e-7_f64].into_iter().enumerate() {
            if idx == 1
                && let Some(factor) = reusable_scale
            {
                for v in dy.iter_mut() {
                    *v *= factor;
                }
            } else {
                let (any_rhs, pure_scale) = self.build_btran_rhs(eps, idx == 0, dy);
                if !any_rhs {
                    break;
                }
                btran_dense(dy);
                if idx == 0 && pure_scale {
                    reusable_scale = Some(1e-7 / 1e-10);
                }
            }
            if let Some(b) = self.apply_shift_and_eval(dy, shifted, scratch) {
                return Some(b);
            }
        }
        None
    }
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
    let (m, n) = (basis.base_duals.len(), input.obj.len());
    if m == 0 {
        return None;
    }
    crate::work::add((n + m).max(1) as u64);

    let (mut unbounded, mut dy, mut shifted) = (
        std::mem::take(&mut scratch.unbounded_cols),
        std::mem::take(&mut scratch.dy),
        std::mem::take(&mut scratch.shifted_duals),
    );
    unbounded.clear();
    unbounded
        .extend((0..n).filter(|&j| !input.col_lb[j].is_finite() || !input.col_ub[j].is_finite()));

    let ctx = RecoverCtx {
        input,
        basis,
        unbounded: &unbounded,
        need_rc,
    };
    let result = if unbounded.is_empty() {
        ctx.try_radial(&mut shifted, scratch)
    } else {
        ctx.try_free_var(&mut dy, &mut shifted, scratch, &mut btran_dense)
            .or_else(|| ctx.try_btran_shift(&mut dy, &mut shifted, scratch, &mut btran_dense))
            .or_else(|| ctx.try_radial(&mut shifted, scratch))
    };

    (scratch.unbounded_cols, scratch.dy, scratch.shifted_duals) = (unbounded, dy, shifted);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    struct SafeDualCertificate {
        bound: f64,
        row_duals: Vec<f64>,
        reduced_costs: Vec<f64>,
    }

    fn compute_unscaled_rc_and_safe_dual(
        input: &SafeDualInput<'_>,
        row_duals: &[f64],
        want_safe_bound: bool,
    ) -> (Vec<f64>, Option<f64>) {
        let mut scratch = SafeDualScratch::default();
        let (bound, _) = eval_unscaled_rc_and_safe_dual_into(
            input,
            row_duals,
            want_safe_bound,
            true,
            &mut scratch,
        );
        (scratch.rc, bound)
    }

    fn try_recover_safe_dual(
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
            csc: CscView {
                starts: &[0, 1],
                rows: &[0],
                vals: &[1.0],
            },
            csr: CsrView::EMPTY,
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
            csc: CscView {
                starts: &[0, 1, 2],
                rows: &[0, 0],
                vals: &[1.0, 1.0],
            },
            csr: CsrView::EMPTY,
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
            csc: CscView {
                starts: &[0, 2, 3],
                rows: &[0, 1, 0],
                vals: &[200.0, 1.0, 200.0],
            },
            csr: CsrView::EMPTY,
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
                let (s, e) = (input.csc.starts[j], input.csc.starts[j + 1]);
                let dot: f64 = (s..e)
                    .map(|p| input.csc.vals[p] * cert.row_duals[input.csc.rows[p]])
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
                csc: CscView {
                    starts: &[0, 1],
                    rows: &[0],
                    vals: &[1.0],
                },
                csr: CsrView::EMPTY,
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
            csc: CscView {
                starts: &col_starts,
                rows: &col_rows,
                vals: &col_vals,
            },
            csr: CsrView::EMPTY,
            all_vals_finite_nz: true,
            nonzero_obj_cols: None,
        };
        let sparse = SafeDualInput {
            csr: CsrView {
                starts: &row_starts,
                cols: &row_cols,
                vals: &row_vals,
            },
            ..dense
        };
        let row_duals = [0.0, -0.75, 0.0];
        let (rc_d, bound_d) = compute_unscaled_rc_and_safe_dual(&dense, &row_duals, true);
        let (rc_s, bound_s) = compute_unscaled_rc_and_safe_dual(&sparse, &row_duals, true);
        assert_eq!(rc_d, rc_s);
        assert!(bound_d.is_some() && bound_s.is_some());
        if let (Some(bd), Some(bs)) = (bound_d, bound_s) {
            assert!((bd - bs).abs() <= 1e-14, "dense={bd}, sparse={bs}");
        }

        let (_, bound_nan) =
            compute_unscaled_rc_and_safe_dual(&sparse, &[0.0, f64::NAN, 0.0], true);
        assert!(bound_nan.is_none());

        let (rc_skip, bound_skip) = compute_unscaled_rc_and_safe_dual(&sparse, &row_duals, false);
        assert_eq!(rc_skip, rc_d);
        assert!(bound_skip.is_none());
    }

    #[test]
    fn fast_path_zero_term_bypass_matches_exact_accumulator() {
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
            csc: CscView {
                starts: &col_starts,
                rows: &col_rows,
                vals: &col_vals,
            },
            csr: CsrView::EMPTY,
            all_vals_finite_nz: true,
            nonzero_obj_cols: Some(&nz_obj),
        };
        let sparse_in = SafeDualInput {
            csr: CsrView {
                starts: &row_starts,
                cols: &row_cols,
                vals: &row_vals,
            },
            ..dense_in
        };

        let mut scratch = SafeDualScratch::default();
        for row_duals in [[0.0, 0.5], [0.5, 0.0], [0.25, -0.75], [0.0, 0.0]] {
            let mut exact_rc = vec![0.0; obj.len()];
            let mut exact_stats = SafeDualColStats::default();
            let mut exact_work = 0u64;
            let exact_bound = eval_safe_dual_dense_exact_acc(
                &dense_in,
                &row_duals,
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
        let in_big = SafeDualInput {
            min_obj_offset: 0.0,
            obj: &[1.0, 0.0, 2.0, 0.0, 3.0, 0.0],
            col_lb: &[0.0; 6],
            col_ub: &[10.0; 6],
            row_lhs: &[1.0, 2.0, 3.0],
            row_rhs: &[5.0, 6.0, 7.0],
            csc: CscView {
                starts: &[0, 1, 2, 3, 4, 5, 6],
                rows: &[0, 1, 2, 0, 1, 2],
                vals: &[1.0; 6],
            },
            csr: CsrView {
                starts: &[0, 2, 4, 6],
                cols: &[0u32, 3, 1, 4, 2, 5],
                vals: &[1.0; 6],
            },
            all_vals_finite_nz: true,
            nonzero_obj_cols: Some(&[0u32, 2, 4]),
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

        let in_small = SafeDualInput {
            min_obj_offset: 2.0,
            obj: &[3.0, -1.0],
            col_lb: &[1.0, 0.0],
            col_ub: &[4.0, 5.0],
            row_lhs: &[2.0],
            row_rhs: &[8.0],
            csc: CscView {
                starts: &[0, 1, 2],
                rows: &[0, 0],
                vals: &[1.0, 1.0],
            },
            csr: CsrView {
                starts: &[0, 2],
                cols: &[0u32, 1],
                vals: &[1.0, 1.0],
            },
            all_vals_finite_nz: true,
            nonzero_obj_cols: None,
        };
        let (b2, _) =
            eval_unscaled_rc_and_safe_dual_into(&in_small, &[0.5], true, true, &mut scratch);
        assert_eq!(scratch.rc.len(), 2);
        assert!(b2.is_some_and(|v| v <= -2.0 && (v - (-2.0)).abs() <= 1e-12));

        let in_8 = SafeDualInput {
            min_obj_offset: 0.0,
            obj: &[1.0; 8],
            col_lb: &[0.0; 8],
            col_ub: &[2.0; 8],
            row_lhs: &[3.0],
            row_rhs: &[10.0],
            csc: CscView {
                starts: &[0, 1, 2, 3, 4, 5, 6, 7, 8],
                rows: &[0; 8],
                vals: &[1.0; 8],
            },
            csr: CsrView::EMPTY,
            all_vals_finite_nz: true,
            nonzero_obj_cols: None,
        };
        let (b3, _) = eval_unscaled_rc_and_safe_dual_into(&in_8, &[0.5], true, true, &mut scratch);
        assert_eq!(scratch.rc.len(), 8);
        assert!(b3.is_some_and(|v| v <= 1.5 && (v - 1.5).abs() <= 1e-12));
    }

    #[test]
    fn early_unbounded_rejection_in_recover_skips_full_eval_on_cone_conflict() {
        let input = SafeDualInput {
            min_obj_offset: 0.0,
            obj: &[0.0, 0.0, 1.0, 2.0],
            col_lb: &[0.0, 0.0, 0.0, 0.0],
            col_ub: &[f64::INFINITY, f64::INFINITY, 10.0, 10.0],
            row_lhs: &[0.0],
            row_rhs: &[0.0],
            csc: CscView {
                starts: &[0, 1, 2, 3, 4],
                rows: &[0, 0, 0, 0],
                vals: &[1.0, -1.0, 1.0, 1.0],
            },
            csr: CsrView {
                starts: &[0, 4],
                cols: &[0u32, 1, 2, 3],
                vals: &[1.0, -1.0, 1.0, 1.0],
            },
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
            let _ = dy;
        });
        assert!(recovered.is_none());
        assert_eq!(btran_calls, 1);
    }

    #[test]
    fn heavy_cancellation_in_bound_triggers_exact_fallback_without_precision_loss() {
        let input = SafeDualInput {
            min_obj_offset: 1.0,
            obj: &[1.0, -1.0],
            col_lb: &[1e12, 0.0],
            col_ub: &[1e12, 1e12],
            row_lhs: &[],
            row_rhs: &[],
            csc: CscView {
                starts: &[0, 0, 0],
                rows: &[],
                vals: &[],
            },
            csr: CsrView::EMPTY,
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
