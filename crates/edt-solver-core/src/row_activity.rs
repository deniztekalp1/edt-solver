//! Shared row activity arithmetic and sign-aware implied variable bounds.

use crate::problem::VarType;

pub(crate) const BOUND_TOL: f64 = 1e-9;
pub(crate) const INT_ROUND_TOL: f64 = 1e-7;
pub(crate) const MAX_FINITE_BOUND: f64 = 1e14;

#[inline]
fn activity_without(fin_sum: f64, inf_cnt: u32, term: f64) -> Option<f64> {
    if term.is_finite() {
        (inf_cnt == 0).then_some(fin_sum - term)
    } else {
        (inf_cnt == 1).then_some(fin_sum)
    }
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
    #[must_use]
    pub fn min_without(self, a: f64, l: f64, u: f64) -> Option<f64> {
        let term = if a > 0.0 { a * l } else { a * u };
        activity_without(self.fin_min, self.inf_min, term)
    }

    #[inline]
    #[must_use]
    pub fn max_without(self, a: f64, l: f64, u: f64) -> Option<f64> {
        let term = if a > 0.0 { a * u } else { a * l };
        activity_without(self.fin_max, self.inf_max, term)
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
        let (mut nl, mut nu) = (cur_l, cur_u);
        if let Some(r) = rhs
            && let Some(mwo) = self.min_without(a, cur_l, cur_u)
        {
            let b = (r - mwo) / a;
            if b.is_finite() && b.abs() <= MAX_FINITE_BOUND {
                if a > 0.0 {
                    nu = nu.min(b);
                } else {
                    nl = nl.max(b);
                }
            }
        }
        if let Some(l) = lhs
            && let Some(mwo) = self.max_without(a, cur_l, cur_u)
        {
            let b = (l - mwo) / a;
            if b.is_finite() && b.abs() <= MAX_FINITE_BOUND {
                if a > 0.0 {
                    nl = nl.max(b);
                } else {
                    nu = nu.min(b);
                }
            }
        }
        (nl, nu)
    }
}

#[inline]
#[must_use]
pub fn scan<const SKIP_ZERO: bool>(
    cols: &[usize],
    vals: &[f64],
    lb: &[f64],
    ub: &[f64],
) -> RowActivity {
    let mut fin_min = 0.0_f64;
    let mut fin_max = 0.0_f64;
    let mut inf_min = 0u32;
    let mut inf_max = 0u32;

    for (&j, &a) in cols.iter().zip(vals.iter()) {
        if SKIP_ZERO && a == 0.0 {
            continue;
        }
        let (tmin, tmax) = if a > 0.0 {
            (a * lb[j], a * ub[j])
        } else {
            (a * ub[j], a * lb[j])
        };
        if tmin.is_finite() {
            fin_min += tmin;
        } else {
            inf_min += 1;
        }
        if tmax.is_finite() {
            fin_max += tmax;
        } else {
            inf_max += 1;
        }
    }

    RowActivity {
        fin_min,
        fin_max,
        inf_min,
        inf_max,
    }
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
    let (mut fin_min, mut fin_max, mut inf_min, mut inf_max) = (0.0_f64, 0.0_f64, 0u32, 0u32);
    for (&col, &a) in cols.iter().zip(vals.iter()) {
        if a.abs() <= 1e-12 {
            continue;
        }
        let j = col.as_usize();
        let (tmin, tmax) = if a > 0.0 {
            (a * lb[j], a * ub[j])
        } else {
            (a * ub[j], a * lb[j])
        };
        if tmin.is_finite() {
            fin_min += tmin;
        } else {
            inf_min += 1;
        }
        if tmax.is_finite() {
            fin_max += tmax;
        } else {
            inf_max += 1;
        }
    }
    RowActivity {
        fin_min,
        fin_max,
        inf_min,
        inf_max,
    }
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
    let (mut nl, mut nu) = act.derive(
        lhs.is_finite().then_some(lhs),
        rhs.is_finite().then_some(rhs),
        a,
        cur_l,
        cur_u,
    );
    if matches!(var_type, VarType::Binary | VarType::Integer) {
        if nl.is_finite() && (!cur_l.is_finite() || nl > cur_l + BOUND_TOL) {
            nl = (nl - INT_ROUND_TOL).ceil();
        }
        if nu.is_finite() && (!cur_u.is_finite() || nu < cur_u - BOUND_TOL) {
            nu = (nu + INT_ROUND_TOL).floor();
        }
    }
    let imp_l = nl.is_finite() && (!cur_l.is_finite() || nl > cur_l + 1e-7 * (1.0 + cur_l.abs()));
    let imp_u = nu.is_finite() && (!cur_u.is_finite() || nu < cur_u - 1e-7 * (1.0 + cur_u.abs()));
    if imp_l || imp_u {
        Some((
            if imp_l { nl } else { cur_l },
            if imp_u { nu } else { cur_u },
        ))
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ImpliedBound {
    Lower(f64),
    Upper(f64),
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MinRowActivity {
    pub fin_min: f64,
    pub inf_min: u32,
}

impl MinRowActivity {
    #[inline]
    pub fn add_term(&mut self, a: f64, l: f64, u: f64) {
        if a == 0.0 {
            return;
        }
        let term = if a > 0.0 { a * l } else { a * u };
        if term.is_finite() {
            self.fin_min += term;
        } else {
            self.inf_min += 1;
        }
    }

    #[inline]
    #[must_use]
    pub fn scan_u32(cols: &[u32], vals: &[f64], lb: &[f64], ub: &[f64]) -> Self {
        let mut act = Self::default();
        for (&j, &a) in cols.iter().zip(vals.iter()) {
            let col = j as usize;
            act.add_term(a, lb[col], ub[col]);
        }
        act
    }

    #[inline]
    #[must_use]
    pub fn min_without(self, a: f64, l: f64, u: f64) -> Option<f64> {
        let term = if a > 0.0 { a * l } else { a * u };
        activity_without(self.fin_min, self.inf_min, term)
    }

    #[inline]
    #[must_use]
    pub fn implied_from_rhs(self, rhs: f64, a: f64, l: f64, u: f64) -> Option<ImpliedBound> {
        let rest = self.min_without(a, l, u)?;
        let raw = (rhs - rest) / a;
        raw.is_finite().then_some(if a < 0.0 {
            ImpliedBound::Lower(raw)
        } else {
            ImpliedBound::Upper(raw)
        })
    }
}

const CONSERVATIVE_SCREEN_TOL: f64 = 1e-5;

#[inline]
fn outward_min_sum(cols: &[usize], vals: &[f64], lb: &[f64], ub: &[f64]) -> Option<f64> {
    let mut min_lo = 0.0_f64;
    for (&j, &a) in cols.iter().zip(vals.iter()) {
        if a == 0.0 {
            continue;
        }
        let b = if a > 0.0 { lb[j] } else { ub[j] };
        if !b.is_finite() {
            return None;
        }
        let prod = a * b;
        if !prod.is_finite() {
            return None;
        }
        let p_lo = if b == 0.0 { 0.0 } else { prod.next_down() };
        min_lo = (min_lo + p_lo).next_down();
        if !min_lo.is_finite() {
            return None;
        }
    }
    Some(min_lo)
}

#[inline]
fn outward_max_sum(cols: &[usize], vals: &[f64], lb: &[f64], ub: &[f64]) -> Option<f64> {
    let mut max_hi = 0.0_f64;
    for (&j, &a) in cols.iter().zip(vals.iter()) {
        if a == 0.0 {
            continue;
        }
        let b = if a > 0.0 { ub[j] } else { lb[j] };
        if !b.is_finite() {
            return None;
        }
        let prod = a * b;
        if !prod.is_finite() {
            return None;
        }
        let p_hi = if b == 0.0 { 0.0 } else { prod.next_up() };
        max_hi = (max_hi + p_hi).next_up();
        if !max_hi.is_finite() {
            return None;
        }
    }
    Some(max_hi)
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
    let hit_u = act.inf_min == 0
        && rhs.is_finite()
        && act.fin_min.is_finite()
        && act.fin_min > rhs + CONSERVATIVE_SCREEN_TOL * (1.0 + rhs.abs());
    let hit_l = act.inf_max == 0
        && lhs.is_finite()
        && act.fin_max.is_finite()
        && act.fin_max < lhs - CONSERVATIVE_SCREEN_TOL * (1.0 + lhs.abs());
    if hit_u
        && let Some(min_lo) = outward_min_sum(cols, vals, lb, ub)
        && min_lo > (rhs + CONSERVATIVE_SCREEN_TOL * (1.0 + rhs.abs())).next_up()
    {
        return true;
    }
    if hit_l
        && let Some(max_hi) = outward_max_sum(cols, vals, lb, ub)
        && max_hi < (lhs - CONSERVATIVE_SCREEN_TOL * (1.0 + lhs.abs())).next_down()
    {
        return true;
    }
    false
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
    if fast_min <= cutoff + CONSERVATIVE_SCREEN_TOL * (1.0 + cutoff.abs()) {
        return false;
    }
    let mut min_lo = offset;
    for (j, &c) in obj.iter().enumerate() {
        if c == 0.0 {
            continue;
        }
        let b = if c > 0.0 { lb[j] } else { ub[j] };
        if !b.is_finite() {
            return false;
        }
        let prod = c * b;
        if !prod.is_finite() {
            return false;
        }
        let p_lo = if b == 0.0 { 0.0 } else { prod.next_down() };
        min_lo = (min_lo + p_lo).next_down();
        if !min_lo.is_finite() {
            return false;
        }
    }
    min_lo > (cutoff + CONSERVATIVE_SCREEN_TOL * (1.0 + cutoff.abs())).next_up()
}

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
    fn one_sided_min_activity_matches_two_sided_rhs_derivation() {
        let cols_u32 = [0u32, 1, 2, 3];
        let cols_usize = [0usize, 1, 2, 3];
        let vals = [3.0, -2.0, 5.0, 0.0];
        let lb = [0.0, 1.0, f64::NEG_INFINITY, f64::NEG_INFINITY];
        let ub = [4.0, 6.0, 2.0, f64::INFINITY];
        let rhs = 7.0;

        let min_act = MinRowActivity::scan_u32(&cols_u32, &vals, &lb, &ub);
        let full_act = scan::<true>(&cols_usize, &vals, &lb, &ub);
        assert_eq!(min_act.inf_min, full_act.inf_min);
        assert!((min_act.fin_min - full_act.fin_min).abs() < 1e-12);

        for (&j, &a) in cols_usize[..3].iter().zip(vals[..3].iter()) {
            assert_eq!(
                min_act.min_without(a, lb[j], ub[j]),
                full_act.min_without(a, lb[j], ub[j])
            );
            let derived = full_act.derive(None, Some(rhs), a, lb[j], ub[j]);
            match min_act.implied_from_rhs(rhs, a, lb[j], ub[j]) {
                Some(ImpliedBound::Lower(raw)) => {
                    assert!((derived.0 - lb[j].max(raw)).abs() < 1e-12);
                }
                Some(ImpliedBound::Upper(raw)) => {
                    assert!((derived.1 - ub[j].min(raw)).abs() < 1e-12);
                }
                None => assert_eq!(derived, (lb[j], ub[j])),
            }
        }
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
}
