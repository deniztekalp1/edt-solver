//! Zero-cost lower/upper bound side abstraction and shared presolve row/bound helpers.

use crate::index::ColIdx;
use crate::presolve::fbbt::{quantize_ratio_bits, splitmix64};
use crate::presolve::state::{PassResult, PresolveState, RowActivity};
use crate::presolve::{BOUND_TOL, INT_ROUND_TOL};
use crate::problem::VarType;

/// Symmetric bound direction (`Lower` = `lb`/`lhs`/`>=`/down-lock, `Upper` = `ub`/`rhs`/`<=`/up-lock).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum BoundSide {
    Lower = 0,
    Upper = 1,
}

impl BoundSide {
    pub(super) const BOTH: [Self; 2] = [Self::Lower, Self::Upper];

    #[inline]
    pub(super) fn from_is_ub(is_ub: bool) -> Self {
        Self::BOTH[usize::from(is_ub)]
    }

    #[inline]
    pub(super) const fn idx(self) -> usize {
        self as usize
    }

    #[inline]
    pub(super) const fn flip(self) -> Self {
        Self::BOTH[1 - self as usize]
    }

    #[inline]
    pub(super) fn flip_if(self, cond: bool) -> Self {
        Self::BOTH[(self as usize) ^ usize::from(cond)]
    }

    #[inline]
    pub(super) const fn sign(self) -> f64 {
        [-1.0, 1.0][self as usize]
    }

    #[inline]
    pub(super) const fn inf(self) -> f64 {
        [f64::NEG_INFINITY, f64::INFINITY][self as usize]
    }

    #[inline]
    pub(super) fn var_bound(self, st: &PresolveState<'_>, col: usize) -> f64 {
        [st.lb[col], st.ub[col]][self as usize]
    }

    #[inline]
    pub(super) fn var_bound_mut<'a>(
        self,
        st: &'a mut PresolveState<'_>,
        col: usize,
    ) -> &'a mut f64 {
        match self {
            Self::Lower => &mut st.lb[col],
            Self::Upper => &mut st.ub[col],
        }
    }

    #[inline]
    pub(super) fn row_bound(self, st: &PresolveState<'_>, row: usize) -> f64 {
        [st.row_lhs[row], st.row_rhs[row]][self as usize]
    }

    #[inline]
    pub(super) fn row_bound_mut<'a>(
        self,
        st: &'a mut PresolveState<'_>,
        row: usize,
    ) -> &'a mut f64 {
        match self {
            Self::Lower => &mut st.row_lhs[row],
            Self::Upper => &mut st.row_rhs[row],
        }
    }

    /// `Lower`: `cand > cur + tol`; `Upper`: `cand < cur - tol`.
    #[inline]
    pub(super) fn is_tighter(self, cand: f64, cur: f64, tol: f64) -> bool {
        let s = self.sign();
        s * cand < s * cur - tol
    }

    /// `Lower`: `imp >= bound - tol`; `Upper`: `imp <= bound + tol`.
    #[inline]
    pub(super) fn is_implied_by(self, imp: f64, bound: f64, tol: f64) -> bool {
        let s = self.sign();
        s * imp <= s * bound + tol
    }

    /// `Lower`: `cur.max(cand)`; `Upper`: `cur.min(cand)`.
    #[inline]
    pub(super) fn tighten(self, cur: f64, cand: f64) -> f64 {
        let s = self.sign();
        s * (s * cur).min(s * cand) + 0.0
    }

    /// `Lower`: `(val - tol).ceil()`; `Upper`: `(val + tol).floor()`.
    #[inline]
    pub(super) fn round_int(self, val: f64, tol: f64) -> f64 {
        let s = self.sign();
        s * (s * val + tol).floor() + 0.0
    }

    /// `Lower`: `(act.fin_min, act.inf_min)`; `Upper`: `(act.fin_max, act.inf_max)`.
    #[inline]
    pub(super) const fn activity_side(self, act: RowActivity) -> (f64, u32) {
        [(act.fin_min, act.inf_min), (act.fin_max, act.inf_max)][self as usize]
    }

    #[inline]
    pub(super) fn activity_without(
        self,
        act: RowActivity,
        a: f64,
        lb: f64,
        ub: f64,
    ) -> Option<f64> {
        match self {
            Self::Lower => act.min_without(a, lb, ub),
            Self::Upper => act.max_without(a, lb, ub),
        }
    }

    #[inline]
    pub(super) fn implied_var_bound(
        self,
        st: &PresolveState<'_>,
        row: usize,
        act: RowActivity,
        col: usize,
        a: f64,
    ) -> Option<f64> {
        let limit = self.row_bound(st, row);
        limit
            .is_finite()
            .then(|| self.flip().activity_without(act, a, st.lb[col], st.ub[col]))
            .flatten()
            .map(|mwo| (limit - mwo) / a)
    }
}

#[inline]
pub(super) fn order_pair<T: Copy>(keep_order: bool, a: T, b: T) -> (T, T) {
    [(b, a), (a, b)][usize::from(keep_order)]
}

#[inline]
pub(super) fn term_min_max(a: f64, lb: f64, ub: f64) -> (f64, f64) {
    let (lo, hi) = order_pair(a > 0.0, lb, ub);
    (a * lo, a * hi)
}

#[inline]
pub(super) fn term_min(a: f64, lb: f64, ub: f64) -> f64 {
    a * [ub, lb][usize::from(a > 0.0)]
}

#[inline]
pub(super) fn one_sided_lock_side(has_rhs: bool, a: f64) -> BoundSide {
    BoundSide::from_is_ub(has_rhs).flip_if(a < 0.0)
}

#[inline]
pub(super) fn lit_for_val(col: usize, is_pos: bool) -> usize {
    (col << 1) | usize::from(!is_pos)
}

#[inline]
pub(super) fn push_unique_entry<T>(list: &mut Vec<(usize, T)>, row: usize, val: T, dup: &mut bool) {
    if list.last().is_some_and(|&(r, _)| r == row) {
        *dup = true;
    } else {
        list.push((row, val));
    }
}

#[inline]
pub(super) fn col_entries_hash(entries: &[(usize, f64)], divisor: f64) -> u64 {
    entries.iter().fold(0u64, |acc, &(r, a)| {
        acc.wrapping_add(splitmix64(
            (r as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ splitmix64(quantize_ratio_bits(a / divisor)),
        ))
    })
}

pub(super) fn collect_unfixed_row_terms(
    st: &PresolveState<'_>,
    row: usize,
    max_len: usize,
    out: &mut Vec<(usize, f64)>,
) -> Option<f64> {
    out.clear();
    let mut shift = 0.0_f64;
    for (&j, &a) in st.row_cols[row].iter().zip(&st.row_vals[row]) {
        if a.abs() <= 1e-13 || st.substituted[j] {
            continue;
        }
        if st.is_fixed(j) {
            shift += a * st.fixed_val(j);
        } else if out.len() >= max_len {
            return None;
        } else {
            out.push((j, a));
        }
    }
    Some(shift)
}

#[inline]
pub(super) fn commit_var_bounds(
    st: &mut PresolveState<'_>,
    col: usize,
    bounds: [f64; 2],
    label: &str,
) {
    if let Some(dbg) = st.debug_sol.as_ref() {
        dbg.check_var_bound(ColIdx(col as u32), bounds[0], bounds[1], label);
    }
    st.lb[col] = bounds[0];
    st.ub[col] = bounds[1];
    st.stats.bounds_tightened += 1;
}

pub(super) fn tighten_var_bounds(
    st: &mut PresolveState<'_>,
    col: usize,
    cands: [f64; 2],
    rel_tol: Option<f64>,
    label: &str,
) -> PassResult {
    if st.substituted[col] {
        return PassResult::Unchanged;
    }
    let is_int = matches!(st.var_types[col], VarType::Binary | VarType::Integer);
    let mut eff = [st.lb[col], st.ub[col]];
    let mut improved = false;
    for side in BoundSide::BOTH {
        let mut cand = cands[side.idx()];
        let cur = eff[side.idx()];
        if !cand.is_finite() {
            continue;
        }
        if is_int && (!cur.is_finite() || side.is_tighter(cand, cur, BOUND_TOL)) {
            cand = side.round_int(cand, INT_ROUND_TOL);
        }
        let tol = rel_tol.map_or(BOUND_TOL, |rt| rt * (1.0 + cur.abs()));
        if !cur.is_finite() || side.is_tighter(cand, cur, tol) {
            eff[side.idx()] = cand;
            improved = true;
        }
    }
    if eff[0] > eff[1] + BOUND_TOL {
        return PassResult::Infeasible;
    }
    if !improved {
        return PassResult::Unchanged;
    }
    commit_var_bounds(st, col, eff, label);
    PassResult::Changed
}
