//! Shared row activity arithmetic and sign-aware implied variable bounds.

use crate::arith::add_directed;
use crate::problem::VarType;
use std::collections::VecDeque;

pub(crate) const BOUND_TOL: f64 = 1e-9;
pub(crate) const INT_ROUND_TOL: f64 = 1e-7;
pub(crate) const MAX_FINITE_BOUND: f64 = 1e14;

const NORM_THRESHOLD: f64 = f64::MIN_POSITIVE * ((1u64 << 53) as f64);

/// Advances a wrapping `u32` stamp counter, clearing `marks` to `zero` on wraparound.
#[inline]
pub fn bump_stamp<T: Copy>(cur: &mut u32, marks: &mut [T], zero: T) -> u32 {
    *cur = cur.wrapping_add(1);
    if *cur == 0 {
        marks.fill(zero);
        *cur = 1;
    }
    *cur
}

#[inline]
#[must_use]
pub const fn is_integral_var(var_type: VarType) -> bool {
    matches!(var_type, VarType::Binary | VarType::Integer)
}

#[inline]
#[must_use]
pub fn is_binary_fixed(var_type: VarType, lb: f64, ub: f64) -> bool {
    var_type == VarType::Binary && (ub - lb).abs() <= BOUND_TOL
}

#[inline]
#[must_use]
pub fn round_int_bound(val: f64, is_lower: bool) -> f64 {
    if is_lower {
        (val - INT_ROUND_TOL).ceil()
    } else {
        (val + INT_ROUND_TOL).floor()
    }
}

#[inline]
#[must_use]
pub fn bound_improves(new_b: f64, cur_b: f64, is_lower: bool) -> bool {
    if !new_b.is_finite() {
        return false;
    }
    if !cur_b.is_finite() {
        return true;
    }
    let tol = INT_ROUND_TOL * (1.0 + cur_b.abs());
    if is_lower {
        new_b > cur_b + tol
    } else {
        new_b < cur_b - tol
    }
}

#[inline]
fn step_directed(val: f64, up: bool) -> f64 {
    if up { val.next_up() } else { val.next_down() }
}

/// Computes exact outward-rounded IEEE-754 interval `[lo, hi]` with `lo <= a * b <= hi`.
/// Returns `None` if either operand is non-finite or either bound overflows to non-finite.
#[inline]
#[must_use]
pub fn term_bounds(a: f64, b: f64) -> Option<(f64, f64)> {
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    if a == 0.0 || b == 0.0 {
        return Some((0.0, 0.0));
    }
    if a.to_bits() == 1.0_f64.to_bits() {
        return Some((b, b));
    }
    if a.to_bits() == (-1.0_f64).to_bits() {
        return Some((-b, -b));
    }
    let p = a * b;
    if !p.is_finite() {
        return None;
    }
    let e = a.mul_add(b, -p);
    let (lo, hi) = if p.abs() >= NORM_THRESHOLD && e.is_finite() {
        (
            if e < 0.0 { p.next_down() } else { p },
            if e > 0.0 { p.next_up() } else { p },
        )
    } else {
        (p.next_down(), p.next_up())
    };
    (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
}

/// Computes a conservative upper bound `>= |a| * (u - l)` (or `+inf` if unbounded/overflow).
#[inline]
#[must_use]
pub fn row_term_span_up(a: f64, l: f64, u: f64) -> f64 {
    if a == 0.0 {
        return 0.0;
    }
    if !l.is_finite() || !u.is_finite() {
        return f64::INFINITY;
    }
    let d = u - l;
    if d <= 0.0 {
        return 0.0;
    }
    if !d.is_finite() {
        return f64::INFINITY;
    }
    (a.abs() * d).mul_add(1.0 + 4.0 * f64::EPSILON, f64::MIN_POSITIVE)
}

/// Multiplies `a * b` with IEEE-754 directed rounding (`up = true` toward `+inf`, `false` toward `-inf`).
#[inline]
#[must_use]
pub fn mul_directed(a: f64, b: f64, up: bool) -> Option<f64> {
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    if a == 0.0 || b == 0.0 {
        return Some(0.0);
    }
    let p = a * b;
    if !p.is_finite() {
        return None;
    }
    let e = a.mul_add(b, -p);
    let step = !(p.abs() >= NORM_THRESHOLD && e.is_finite()) || if up { e > 0.0 } else { e < 0.0 };
    let out = if step { step_directed(p, up) } else { p };
    out.is_finite().then_some(out)
}

/// Divides `num / den` with IEEE-754 directed rounding (`up = true` toward `+inf`, `false` toward `-inf`).
#[inline]
#[must_use]
pub fn div_directed(num: f64, den: f64, up: bool) -> Option<f64> {
    if !num.is_finite() || !den.is_finite() || den == 0.0 {
        return None;
    }
    if num == 0.0 {
        return Some(0.0);
    }
    if den.to_bits() == 1.0_f64.to_bits() {
        return Some(num);
    }
    if den.to_bits() == (-1.0_f64).to_bits() {
        return Some(-num);
    }
    let q = num / den;
    if !q.is_finite() {
        return None;
    }
    let r = (-q).mul_add(den, num);
    let step = !r.is_finite()
        || (r == 0.0 && num.abs() < 2.0 * NORM_THRESHOLD)
        || if (den > 0.0) == up { r > 0.0 } else { r < 0.0 };
    let out = if step { step_directed(q, up) } else { q };
    out.is_finite().then_some(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TightenMode {
    Clamped,
    Direct,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BoundTighten {
    Infeasible,
    Tightened { new_bound: f64, prev_bound: f64 },
    Unchanged,
}

/// Tests and applies a single-sided candidate bound against `[lb, ub]`.
#[inline]
#[must_use]
pub fn tighten_var_bound(
    var_type: VarType,
    is_lower: bool,
    mut candidate: f64,
    bounds: (&mut f64, &mut f64),
    mode: TightenMode,
) -> BoundTighten {
    let clamped = matches!(mode, TightenMode::Clamped);
    if clamped && (!candidate.is_finite() || candidate.abs() > MAX_FINITE_BOUND) {
        return BoundTighten::Unchanged;
    }
    let (lb, ub) = bounds;
    let (cur_same, cur_opp) = if is_lower { (*lb, *ub) } else { (*ub, *lb) };
    let sign = if is_lower { 1.0 } else { -1.0 };
    if is_integral_var(var_type)
        && (!clamped || !cur_same.is_finite() || sign * candidate > sign * cur_same + BOUND_TOL)
    {
        candidate = round_int_bound(candidate, is_lower);
    }
    let infeasible = if is_lower {
        candidate > cur_opp + BOUND_TOL
    } else {
        cur_opp > candidate + BOUND_TOL
    };
    if infeasible {
        return BoundTighten::Infeasible;
    }
    if !bound_improves(candidate, cur_same, is_lower) {
        return BoundTighten::Unchanged;
    }
    let target = if is_lower { lb } else { ub };
    let prev_bound = *target;
    *target = candidate;
    BoundTighten::Tightened {
        new_bound: candidate,
        prev_bound,
    }
}

#[inline]
fn activity_without(fin_sum: f64, inf_cnt: u32, term: f64) -> Option<f64> {
    if term.is_finite() {
        (inf_cnt == 0).then_some(fin_sum - term)
    } else {
        (inf_cnt == 1).then_some(fin_sum)
    }
}

/// Implied tightened variable bounds after optional integer rounding and relative-improvement filter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DerivedBounds {
    pub eff_l: f64,
    pub eff_u: f64,
    pub imp_l: bool,
    pub imp_u: bool,
}

/// Finite partial sums and infinite-term counts for a two-sided linear row.
#[derive(Debug, Clone, Copy, Default)]
pub struct RowActivity {
    pub fin_min: f64,
    pub fin_max: f64,
    pub inf_min: u32,
    pub inf_max: u32,
}

impl RowActivity {
    #[inline]
    pub fn add_term(&mut self, a: f64, l: f64, u: f64) {
        let (tmin, tmax) = if a > 0.0 {
            (a * l, a * u)
        } else {
            (a * u, a * l)
        };
        for (t, fin, inf) in [
            (tmin, &mut self.fin_min, &mut self.inf_min),
            (tmax, &mut self.fin_max, &mut self.inf_max),
        ] {
            if t.is_finite() {
                *fin += t;
            } else {
                *inf += 1;
            }
        }
    }

    #[inline]
    fn without_side(self, from_rhs: bool, a: f64, l: f64, u: f64) -> Option<f64> {
        let (fin, inf) = if from_rhs {
            (self.fin_min, self.inf_min)
        } else {
            (self.fin_max, self.inf_max)
        };
        let b = if (a > 0.0) == from_rhs { l } else { u };
        activity_without(fin, inf, a * b)
    }

    #[inline]
    #[must_use]
    pub fn min_without(self, a: f64, l: f64, u: f64) -> Option<f64> {
        self.without_side(true, a, l, u)
    }

    #[inline]
    #[must_use]
    pub fn max_without(self, a: f64, l: f64, u: f64) -> Option<f64> {
        self.without_side(false, a, l, u)
    }

    /// Returns `Some(true)` if `rhs` is violated, `Some(false)` if `lhs` is violated, else `None`.
    #[inline]
    #[must_use]
    pub fn violated_side(self, lhs: f64, rhs: f64, feas_tol: f64) -> Option<bool> {
        if self.inf_min == 0 && self.fin_min > rhs + feas_tol {
            Some(true)
        } else if self.inf_max == 0 && self.fin_max < lhs - feas_tol {
            Some(false)
        } else {
            None
        }
    }

    /// Returns `(lhs_redundant, rhs_redundant)` under activity tolerance `tol`.
    #[inline]
    #[must_use]
    pub fn side_redundancy(self, lhs: f64, rhs: f64, tol: f64) -> (bool, bool) {
        let lb_red = !lhs.is_finite() || (self.inf_min == 0 && self.fin_min >= lhs - tol);
        let ub_red = !rhs.is_finite() || (self.inf_max == 0 && self.fin_max <= rhs + tol);
        (lb_red, ub_red)
    }

    /// Returns `(check_rhs, check_lhs)` indicating which row sides can tighten any variable bound.
    #[inline]
    #[must_use]
    pub fn sides_can_tighten(self, lhs: f64, rhs: f64) -> (bool, bool) {
        let check_rhs = rhs.is_finite()
            && (self.inf_min == 1
                || (self.inf_min == 0
                    && (self.inf_max > 0
                        || self.fin_max > rhs - INT_ROUND_TOL * (1.0 + rhs.abs()))));
        let check_lhs = lhs.is_finite()
            && (self.inf_max == 1
                || (self.inf_max == 0
                    && (self.inf_min > 0
                        || self.fin_min < lhs + INT_ROUND_TOL * (1.0 + lhs.abs()))));
        (check_rhs, check_lhs)
    }

    #[inline]
    fn derive_side(
        self,
        from_rhs: bool,
        side: Option<f64>,
        a: f64,
        cur: (f64, f64),
        out: &mut (f64, f64),
    ) {
        let Some(rhs_or_lhs) = side else { return };
        let Some(mwo) = self.without_side(from_rhs, a, cur.0, cur.1) else {
            return;
        };
        let b = (rhs_or_lhs - mwo) / a;
        if b.is_finite() && b.abs() <= MAX_FINITE_BOUND {
            if (a > 0.0) == from_rhs {
                out.1 = out.1.min(b);
            } else {
                out.0 = out.0.max(b);
            }
        }
    }

    #[inline]
    #[must_use]
    pub fn derive(
        self,
        lhs: Option<f64>,
        rhs: Option<f64>,
        a: f64,
        cur_l: f64,
        cur_u: f64,
    ) -> (f64, f64) {
        let mut out = (cur_l, cur_u);
        self.derive_side(true, rhs, a, (cur_l, cur_u), &mut out);
        self.derive_side(false, lhs, a, (cur_l, cur_u), &mut out);
        out
    }

    #[inline]
    fn without_side_directed(self, from_rhs: bool, a: f64, l: f64, u: f64) -> Option<f64> {
        let (fin, inf) = if from_rhs {
            (self.fin_min, self.inf_min)
        } else {
            (self.fin_max, self.inf_max)
        };
        if !fin.is_finite() {
            return None;
        }
        let b = if (a > 0.0) == from_rhs { l } else { u };
        match term_bounds(a, b) {
            Some((t_lo, t_hi)) => {
                if inf != 0 {
                    return None;
                }
                let sub = if from_rhs { t_hi } else { t_lo };
                let out = add_directed(fin, -sub, !from_rhs);
                out.is_finite().then_some(out)
            }
            None => (inf == 1).then_some(fin),
        }
    }

    #[inline]
    fn derive_side_directed(
        self,
        from_rhs: bool,
        side: Option<f64>,
        a: f64,
        cur: (f64, f64),
        out: &mut (f64, f64),
    ) {
        let Some(rhs_or_lhs) = side else { return };
        let Some(mwo) = self.without_side_directed(from_rhs, a, cur.0, cur.1) else {
            return;
        };
        let num = add_directed(rhs_or_lhs, -mwo, from_rhs);
        let deriving_ub = (a > 0.0) == from_rhs;
        let Some(b) = div_directed(num, a, deriving_ub) else {
            return;
        };
        if b.is_finite() && b.abs() <= MAX_FINITE_BOUND {
            if deriving_ub {
                out.1 = out.1.min(b);
            } else {
                out.0 = out.0.max(b);
            }
        }
    }

    #[inline]
    fn finish_derived_bounds(
        var_type: VarType,
        (cur_l, cur_u): (f64, f64),
        (mut nl, mut nu): (f64, f64),
    ) -> Option<DerivedBounds> {
        if is_integral_var(var_type) {
            if nl.is_finite() && (!cur_l.is_finite() || nl > cur_l + BOUND_TOL) {
                nl = round_int_bound(nl, true);
            }
            if nu.is_finite() && (!cur_u.is_finite() || nu < cur_u - BOUND_TOL) {
                nu = round_int_bound(nu, false);
            }
        }
        let imp_l = bound_improves(nl, cur_l, true);
        let imp_u = bound_improves(nu, cur_u, false);
        (imp_l || imp_u).then_some(DerivedBounds {
            eff_l: if imp_l { nl } else { cur_l },
            eff_u: if imp_u { nu } else { cur_u },
            imp_l,
            imp_u,
        })
    }

    #[inline]
    #[must_use]
    pub fn derive_tightened(
        self,
        var_type: VarType,
        sides: (Option<f64>, Option<f64>),
        a: f64,
        cur: (f64, f64),
    ) -> Option<DerivedBounds> {
        let derived = self.derive(sides.0, sides.1, a, cur.0, cur.1);
        Self::finish_derived_bounds(var_type, cur, derived)
    }

    /// Outward-directed-rounding version of [`Self::derive_tightened`].
    /// Requires `self.fin_min <= exact_min` and `self.fin_max >= exact_max`.
    #[inline]
    #[must_use]
    pub fn derive_tightened_directed(
        self,
        var_type: VarType,
        sides: (Option<f64>, Option<f64>),
        a: f64,
        cur: (f64, f64),
    ) -> Option<DerivedBounds> {
        let mut out = cur;
        self.derive_side_directed(true, sides.1, a, cur, &mut out);
        self.derive_side_directed(false, sides.0, a, cur, &mut out);
        Self::finish_derived_bounds(var_type, cur, out)
    }
}

#[inline]
fn scan_terms<const SKIP_ZERO: bool>(
    terms: impl Iterator<Item = (usize, f64)>,
    lb: &[f64],
    ub: &[f64],
) -> RowActivity {
    let mut act = RowActivity::default();
    for (j, a) in terms {
        if !SKIP_ZERO || a != 0.0 {
            act.add_term(a, lb[j], ub[j]);
        }
    }
    act
}

#[inline]
#[must_use]
pub fn scan<const SKIP_ZERO: bool>(
    cols: &[usize],
    vals: &[f64],
    lb: &[f64],
    ub: &[f64],
) -> RowActivity {
    scan_terms::<SKIP_ZERO>(cols.iter().copied().zip(vals.iter().copied()), lb, ub)
}

#[inline]
#[must_use]
pub fn compute_row_activity(cols: &[usize], vals: &[f64], lb: &[f64], ub: &[f64]) -> RowActivity {
    scan::<true>(cols, vals, lb, ub)
}

#[inline]
#[must_use]
pub fn scan_col_idx(
    cols: &[crate::index::ColIdx],
    vals: &[f64],
    lb: &[f64],
    ub: &[f64],
) -> RowActivity {
    scan_terms::<true>(
        cols.iter().map(|c| c.as_usize()).zip(vals.iter().copied()),
        lb,
        ub,
    )
}

/// Computes implied tightened `(new_lb, new_ub)` from a single row coefficient `a`.
#[inline]
#[must_use]
pub fn implied_var_bounds(
    var_type: VarType,
    act: RowActivity,
    lhs: f64,
    rhs: f64,
    a: f64,
    cur_l: f64,
    cur_u: f64,
) -> Option<(f64, f64)> {
    act.derive_tightened(
        var_type,
        (
            lhs.is_finite().then_some(lhs),
            rhs.is_finite().then_some(rhs),
        ),
        a,
        (cur_l, cur_u),
    )
    .map(|d| (d.eff_l, d.eff_u))
}

const CONSERVATIVE_SCREEN_TOL: f64 = 1e-5;

#[inline]
fn outward_sum(
    mut acc: f64,
    terms: impl Iterator<Item = (usize, f64)>,
    lb: &[f64],
    ub: &[f64],
    is_max: bool,
) -> Option<f64> {
    for (j, a) in terms {
        if a == 0.0 {
            continue;
        }
        let b = if (a > 0.0) == is_max { ub[j] } else { lb[j] };
        if !b.is_finite() {
            return None;
        }
        let prod = a * b;
        if !prod.is_finite() {
            return None;
        }
        let p = if b == 0.0 {
            0.0
        } else {
            step_directed(prod, is_max)
        };
        acc = step_directed(acc + p, is_max);
        if !acc.is_finite() {
            return None;
        }
    }
    Some(acc)
}

/// Reusable FIFO dirty-row work queue with O(1) membership deduplication.
#[derive(Debug, Clone)]
pub struct RowDirtyQueue {
    queue: VecDeque<usize>,
    in_queue: Vec<bool>,
}

impl RowDirtyQueue {
    #[must_use]
    pub fn new(num_rows: usize) -> Self {
        Self {
            queue: VecDeque::with_capacity(num_rows.min(256)),
            in_queue: vec![false; num_rows],
        }
    }

    pub fn reset(&mut self, num_rows: usize) {
        self.queue.clear();
        self.in_queue.resize(num_rows, false);
        self.in_queue.fill(false);
    }

    pub fn clear(&mut self) {
        while let Some(r) = self.queue.pop_front() {
            self.in_queue[r] = false;
        }
    }

    #[inline]
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.queue.len() == self.in_queue.len()
    }

    #[inline]
    #[must_use]
    pub fn is_queued(&self, r: usize) -> bool {
        self.in_queue[r]
    }

    #[inline]
    pub fn push(&mut self, r: usize) {
        if !self.in_queue[r] {
            self.in_queue[r] = true;
            self.queue.push_back(r);
        }
    }

    #[inline]
    pub fn push_if(&mut self, r: usize, active: bool) {
        if active {
            self.push(r);
        }
    }

    #[inline]
    pub fn pop(&mut self) -> Option<usize> {
        let r = self.queue.pop_front()?;
        self.in_queue[r] = false;
        Some(r)
    }
}

#[inline]
fn finite_integer_bounds(var_type: VarType, l: f64, u: f64) -> Option<(f64, f64)> {
    if !is_integral_var(var_type) || !l.is_finite() || !u.is_finite() || u - l < 0.5 {
        return None;
    }
    let (lr, ur) = (l.round(), u.round());
    ((l - lr).abs() <= BOUND_TOL && (u - ur).abs() <= BOUND_TOL && ur - lr >= 0.5)
        .then_some((lr, ur))
}

/// Tightens coefficients of binary and finite-bounded general integer variables in a one-sided
/// `<=` (`is_le = true`) or `>=` (`is_le = false`) row. Returns the number of tightened entries.
#[must_use]
pub fn tighten_one_sided_coeffs(
    row: (&[usize], &mut [f64]),
    vars: (&[VarType], &[f64], &[f64]),
    side: &mut f64,
    act: RowActivity,
    is_le: bool,
) -> usize {
    let (cols, vals) = row;
    let (var_types, lb, ub) = vars;
    let (mut cur_act, inf_cnt) = if is_le {
        (act.fin_max, act.inf_max)
    } else {
        (act.fin_min, act.inf_min)
    };
    if inf_cnt != 0 {
        return 0;
    }
    let row_len = cols.len();
    let min_nz = vals
        .iter()
        .map(|v| v.abs())
        .filter(|&av| av > 0.0)
        .fold(1.0_f64, f64::min);
    let err_cap = 1e-9 * min_nz;
    if !err_cap.is_finite() || err_cap <= 0.0 {
        return 0;
    }

    let (mut cur_side, mut abs_act, mut err_accum, mut tightened) = (*side, None, 0.0_f64, 0usize);
    for idx in 0..row_len {
        let j = cols[idx];
        let a = vals[idx];
        let abs_a = a.abs();
        if abs_a <= 1e-7 {
            continue;
        }
        let Some((lj, uj)) = finite_integer_bounds(var_types[j], lb[j], ub[j]) else {
            continue;
        };
        let pos = a > 0.0;
        let slack = if is_le {
            cur_side - (cur_act - abs_a)
        } else {
            (cur_act + abs_a) - cur_side
        };
        if slack <= 1e-6 * (1.0 + cur_side.abs()) || slack >= abs_a - 1e-9 {
            continue;
        }
        let bound = if pos == is_le { uj } else { lj };
        let dir = if pos { -1.0 } else { 1.0 };
        let delta = dir * slack * bound;
        let new_side = cur_side + delta;
        let bound_mag = lj.abs().max(uj.abs());
        if bound_mag > 1e6
            || !new_side.is_finite()
            || new_side.abs() > 1e12
            || slack <= 1e-6 * (1.0 + new_side.abs())
        {
            continue;
        }
        let aa = *abs_act.get_or_insert_with(|| {
            cols.iter()
                .zip(vals.iter())
                .filter(|&(_, &v)| v != 0.0)
                .map(|(&c, &v)| (v * if (v > 0.0) == is_le { ub[c] } else { lb[c] }).abs())
                .sum()
        });
        let scale_mag = [cur_side, cur_act, new_side, abs_a * bound_mag, aa]
            .into_iter()
            .fold(0.0_f64, |m, x| m.max(x.abs()));
        let next_err = err_accum + (row_len as f64 + 8.0) * f64::EPSILON * scale_mag;
        if !next_err.is_finite() || next_err > 1e-9 || next_err > err_cap {
            continue;
        }
        err_accum = next_err;
        vals[idx] = a + dir * slack;
        cur_side = new_side;
        cur_act += delta;
        tightened += 1;
    }
    if tightened > 0 {
        *side = cur_side;
    }
    tightened
}

/// Conservatively screens whether `lhs <= sum_k vals[k] * x[cols[k]] <= rhs` is impossible
/// under `[lb, ub]`.
///
/// Uses a fast floating-point activity scan followed by an outward-rounded (`next_down` /
/// `next_up`) confirmation whenever a violation is suspected. Any non-finite bound, overflow,
/// or numerical uncertainty conservatively returns `false`.
#[inline]
#[must_use]
pub fn row_activity_contradicts(
    cols: &[usize],
    vals: &[f64],
    lb: &[f64],
    ub: &[f64],
    lhs: f64,
    rhs: f64,
) -> bool {
    let act = compute_row_activity(cols, vals, lb, ub);
    let hit = |is_max: bool, side: f64, act_val: f64, inf_cnt: u32| {
        if inf_cnt != 0 || !side.is_finite() || !act_val.is_finite() {
            return false;
        }
        let tol = CONSERVATIVE_SCREEN_TOL * (1.0 + side.abs());
        let lim = if is_max { side - tol } else { side + tol };
        let flagged = if is_max { act_val < lim } else { act_val > lim };
        flagged
            && outward_sum(
                0.0,
                cols.iter().copied().zip(vals.iter().copied()),
                lb,
                ub,
                is_max,
            )
            .is_some_and(|v| {
                if is_max {
                    v < lim.next_down()
                } else {
                    v > lim.next_up()
                }
            })
    };
    hit(false, rhs, act.fin_min, act.inf_min) || hit(true, lhs, act.fin_max, act.inf_max)
}

/// Conservatively screens whether `offset + sum_j obj[j] * x[j] > cutoff` for every `x` in
/// `[lb, ub]`, using fast screening followed by outward-rounded lower-bound confirmation.
#[must_use]
pub fn obj_lower_bound_exceeds_cutoff(
    offset: f64,
    obj: &[f64],
    lb: &[f64],
    ub: &[f64],
    cutoff: f64,
) -> bool {
    if !offset.is_finite() || !cutoff.is_finite() {
        return false;
    }
    let mut fast_min = offset;
    for (j, &c) in obj.iter().enumerate() {
        if c == 0.0 {
            continue;
        }
        let b = if c > 0.0 { lb[j] } else { ub[j] };
        if !b.is_finite() {
            return false;
        }
        fast_min += c * b;
        if !fast_min.is_finite() {
            return false;
        }
    }
    let lim = cutoff + CONSERVATIVE_SCREEN_TOL * (1.0 + cutoff.abs());
    fast_min > lim
        && outward_sum(offset, obj.iter().copied().enumerate(), lb, ub, false)
            .is_some_and(|min_lo| min_lo > lim.next_up())
}

pub use crate::row_activity_inc::{
    ColBoundDelta, INC_ACT_REFRESH_UPDATES, IncRowAct, RowActBaseline, RowActSlot, RowActState,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_and_infinite_residuals_derive_exact_sides() {
        let cols = [0usize, 1, 2];
        let vals = [2.0, -3.0, 4.0];
        let lb = [f64::NEG_INFINITY, 0.0, 1.0];
        let ub = [5.0, f64::INFINITY, 3.0];

        let act = scan::<false>(&cols, &vals, &lb, &ub);
        assert_eq!(act.inf_min, 2);
        assert_eq!(act.inf_max, 0);
        assert!((act.fin_min - 4.0).abs() < 1e-12);
        assert!((act.fin_max - 22.0).abs() < 1e-12);

        assert_eq!(act.min_without(2.0, lb[0], ub[0]), None);
        assert!((act.max_without(2.0, lb[0], ub[0]).unwrap_or(f64::NAN) - 12.0).abs() < 1e-12);

        let ub_finite = [5.0, 2.0, 3.0];
        let act1 = scan::<false>(&cols, &vals, &lb, &ub_finite);
        assert_eq!(act1.inf_min, 1);
        assert!((act1.fin_min - (-2.0)).abs() < 1e-12);
        assert!(
            (act1
                .min_without(2.0, lb[0], ub_finite[0])
                .unwrap_or(f64::NAN)
                - (-2.0))
                .abs()
                < 1e-12
        );
        assert_eq!(act1.min_without(-3.0, lb[1], ub_finite[1]), None);

        let (nl0, nu0) = act1.derive(Some(0.0), Some(10.0), 2.0, lb[0], ub_finite[0]);
        assert!((nl0 - (-6.0)).abs() < 1e-12);
        assert!((nu0 - 5.0).abs() < 1e-12);
    }

    #[test]
    fn skip_zero_differs_from_lp_scan_on_infinite_bound() {
        let cols = [0usize, 1];
        let vals = [0.0, 1.0];
        let lb = [f64::NEG_INFINITY, 2.0];
        let ub = [f64::INFINITY, 4.0];

        let presolve_act = scan::<true>(&cols, &vals, &lb, &ub);
        assert_eq!(presolve_act.inf_min, 0);
        assert_eq!(presolve_act.inf_max, 0);
        assert!((presolve_act.fin_min - 2.0).abs() < 1e-12);

        let lp_act = scan::<false>(&cols, &vals, &lb, &ub);
        assert_eq!(lp_act.inf_min, 1);
        assert_eq!(lp_act.inf_max, 1);
    }

    #[test]
    fn implied_var_bounds_rounds_integers_and_respects_clamp() {
        let cols = [0usize, 1];
        let vals = [2.0, -3.0];
        let lb = [0.0, 0.0];
        let ub = [10.0, 10.0];
        let act = compute_row_activity(&cols, &vals, &lb, &ub);

        let tightened_pos = implied_var_bounds(VarType::Integer, act, 0.0, 5.0, 2.0, lb[0], ub[0]);
        assert_eq!(tightened_pos, None);

        let lb2 = [0.0, 0.0];
        let ub2 = [10.0, 1.0];
        let act2 = compute_row_activity(&cols, &vals, &lb2, &ub2);
        let tightened = implied_var_bounds(
            VarType::Integer,
            act2,
            f64::NEG_INFINITY,
            5.0,
            2.0,
            lb2[0],
            ub2[0],
        );
        assert_eq!(tightened, Some((0.0, 4.0)));

        let tiny_cols = [0usize, 1];
        let tiny_vals = [1e-16, 1.0];
        let act_tiny = compute_row_activity(&tiny_cols, &tiny_vals, &[0.0, 0.0], &[1e20, 1.0]);
        assert_eq!(
            implied_var_bounds(
                VarType::Continuous,
                act_tiny,
                f64::NEG_INFINITY,
                1.0,
                1e-16,
                0.0,
                1e20
            ),
            None
        );
    }

    #[test]
    fn conservative_row_screen_rejects_impossible_and_preserves_boundary_and_uncertain() {
        // 3*x0 + 4*x1 + 2*y <= 6 with x0=1, x1=1, y>=0 -> min activity 7 > 6.
        let cols = [0usize, 1, 2];
        let vals = [3.0, 4.0, 2.0];
        assert!(row_activity_contradicts(
            &cols,
            &vals,
            &[1.0, 1.0, 0.0],
            &[1.0, 1.0, f64::INFINITY],
            f64::NEG_INFINITY,
            6.0
        ));
        // Exact boundary 3*1 + 4*0.75 + 2*0 = 6 must never be rejected.
        assert!(!row_activity_contradicts(
            &cols,
            &vals,
            &[1.0, 0.75, 0.0],
            &[1.0, 0.75, f64::INFINITY],
            f64::NEG_INFINITY,
            6.0
        ));
        // Lower-bound contradiction: max activity 5 < lhs 6.
        assert!(row_activity_contradicts(
            &cols,
            &vals,
            &[0.0, 0.0, 0.0],
            &[1.0, 0.5, 0.0],
            6.0,
            f64::INFINITY
        ));
        // Unbounded helpful continuous variable (y in [-inf, +inf]) cannot certify contradiction.
        assert!(!row_activity_contradicts(
            &cols,
            &vals,
            &[1.0, 1.0, f64::NEG_INFINITY],
            &[1.0, 1.0, f64::INFINITY],
            f64::NEG_INFINITY,
            6.0
        ));
        // Cancellation/overflow safety: giant cancelling terms hitting exact boundary must not reject.
        assert!(!row_activity_contradicts(
            &[0, 1, 2],
            &[1.0, -1.0, 1.0],
            &[1e15, 1e15, 6.0],
            &[1e15, 1e15, 6.0],
            f64::NEG_INFINITY,
            6.0
        ));
        // Overflowing product conservatively returns false.
        assert!(!row_activity_contradicts(
            &[0],
            &[1e200],
            &[1e200],
            &[1e200],
            f64::NEG_INFINITY,
            0.0
        ));
    }

    #[test]
    fn conservative_obj_cutoff_screen_matches_exact_bounds() {
        let obj = [2.0, -3.0, 5.0];
        let lb = [1.0, 0.0, 2.0];
        let ub = [1.0, 1.0, 4.0];
        // Min obj = 1.0 + (2*1 - 3*1 + 5*2) = 10.0.
        assert!(obj_lower_bound_exceeds_cutoff(1.0, &obj, &lb, &ub, 9.9));
        assert!(!obj_lower_bound_exceeds_cutoff(1.0, &obj, &lb, &ub, 10.0));
        // Unbounded helpful variable conservatively returns false.
        assert!(!obj_lower_bound_exceeds_cutoff(
            1.0,
            &obj,
            &[1.0, 0.0, f64::NEG_INFINITY],
            &ub,
            9.9
        ));
    }

    #[test]
    fn shared_tighten_var_bound_and_dirty_queue_behave_consistently() {
        let (mut l, mut u) = (0.0, 5.0);
        assert_eq!(
            tighten_var_bound(
                VarType::Integer,
                true,
                2.2,
                (&mut l, &mut u),
                TightenMode::Clamped
            ),
            BoundTighten::Tightened {
                new_bound: 3.0,
                prev_bound: 0.0
            }
        );
        assert_eq!(l, 3.0);
        assert_eq!(
            tighten_var_bound(
                VarType::Integer,
                false,
                2.4,
                (&mut l, &mut u),
                TightenMode::Direct
            ),
            BoundTighten::Infeasible
        );
        assert_eq!(u, 5.0);
        assert_eq!(
            tighten_var_bound(
                VarType::Continuous,
                false,
                1e20,
                (&mut l, &mut u),
                TightenMode::Clamped
            ),
            BoundTighten::Unchanged
        );

        let act = RowActivity {
            fin_min: 10.0,
            fin_max: 20.0,
            inf_min: 0,
            inf_max: 0,
        };
        assert_eq!(act.violated_side(0.0, 9.0, 1e-6), Some(true));
        assert_eq!(act.violated_side(21.0, 30.0, 1e-6), Some(false));
        assert_eq!(act.violated_side(5.0, 25.0, 1e-6), None);
        assert_eq!(act.side_redundancy(5.0, 25.0, 1e-7), (true, true));
        assert_eq!(act.sides_can_tighten(12.0, 18.0), (true, true));

        let mut q = RowDirtyQueue::new(4);
        q.push(1);
        q.push(1);
        q.push_if(2, false);
        q.push_if(3, true);
        assert_eq!(q.pop(), Some(1));
        assert_eq!(q.pop(), Some(3));
        assert_eq!(q.pop(), None);
    }
}
