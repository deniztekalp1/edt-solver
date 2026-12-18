//! Exact `i128` rational sparse RREF and finite-domain modular divisibility deductions.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::integer_div::{
    IntEqSubsystem, MAX_F64_EXACT_INT, apply_single_var_congruences, canonicalize_eq, exact_i128,
    gcd_i128, mod_inv_i128, mul_mod_i128, tighten_int_var_range, tighten_var_congruence,
};
use crate::presolve::state::{PassResult, PresolveState};
use std::cmp::Ordering;
use std::collections::BTreeSet;

const MAX_RAT_WORK: usize = 3_000_000;
const MAX_NEW_EQ_ROWS: usize = 256;

#[inline]
fn lcm_i128(a: i128, b: i128) -> Option<i128> {
    if a == 0 || b == 0 {
        return Some(0);
    }
    let g = gcd_i128(a, b);
    (a / g).checked_mul(b)?.checked_abs()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Rat128 {
    num: i128,
    den: i128,
}

impl Rat128 {
    const ZERO: Self = Self { num: 0, den: 1 };

    const fn from_int(v: i128) -> Self {
        Self { num: v, den: 1 }
    }

    fn reduce(mut num: i128, mut den: i128) -> Option<Self> {
        if den == 0 {
            return None;
        }
        if num == 0 {
            return Some(Self::ZERO);
        }
        if den < 0 {
            num = num.checked_neg()?;
            den = den.checked_neg()?;
        }
        let g = gcd_i128(num, den);
        Some(Self {
            num: num / g,
            den: den / g,
        })
    }

    fn checked_sub(self, rhs: Self) -> Option<Self> {
        if rhs.num == 0 {
            return Some(self);
        }
        if self.num == 0 {
            return Some(Self {
                num: rhs.num.checked_neg()?,
                den: rhs.den,
            });
        }
        let g = gcd_i128(self.den, rhs.den);
        let d1 = self.den / g;
        let d2 = rhs.den / g;
        let num = self
            .num
            .checked_mul(d2)?
            .checked_sub(rhs.num.checked_mul(d1)?)?;
        let den = d1.checked_mul(rhs.den)?;
        Self::reduce(num, den)
    }

    fn checked_mul(self, rhs: Self) -> Option<Self> {
        if self.num == 0 || rhs.num == 0 {
            return Some(Self::ZERO);
        }
        let g1 = gcd_i128(self.num, rhs.den);
        let g2 = gcd_i128(rhs.num, self.den);
        let num = (self.num / g1).checked_mul(rhs.num / g2)?;
        let den = (self.den / g2).checked_mul(rhs.den / g1)?;
        Some(Self { num, den })
    }

    fn checked_div(self, rhs: Self) -> Option<Self> {
        if rhs.num == 0 {
            return None;
        }
        let inv = Self::reduce(rhs.den, rhs.num)?;
        self.checked_mul(inv)
    }
}

type SparseRatRow = Vec<(usize, Rat128)>;

fn sparse_elim_row(
    target: &SparseRatRow,
    piv: &SparseRatRow,
    factor: Rat128,
) -> Option<SparseRatRow> {
    let mut out = Vec::with_capacity(target.len() + piv.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < target.len() && j < piv.len() {
        let (ct, vt) = target[i];
        let (cp, vp) = piv[j];
        match ct.cmp(&cp) {
            Ordering::Less => {
                out.push((ct, vt));
                i += 1;
            }
            Ordering::Greater => {
                let scaled = factor.checked_mul(vp)?;
                let neg = Rat128::ZERO.checked_sub(scaled)?;
                if neg.num != 0 {
                    out.push((cp, neg));
                }
                j += 1;
            }
            Ordering::Equal => {
                let scaled = factor.checked_mul(vp)?;
                let val = vt.checked_sub(scaled)?;
                if val.num != 0 {
                    out.push((ct, val));
                }
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&target[i..]);
    for &(cp, vp) in &piv[j..] {
        let scaled = factor.checked_mul(vp)?;
        let neg = Rat128::ZERO.checked_sub(scaled)?;
        if neg.num != 0 {
            out.push((cp, neg));
        }
    }
    Some(out)
}

fn compute_sparse_rational_rref(
    sys: &IntEqSubsystem,
    budget: Budget,
) -> Option<(Vec<SparseRatRow>, Vec<Rat128>)> {
    let nrows = sys.rows.len();
    let ncols = sys.local_to_col.len();
    let mut rows: Vec<SparseRatRow> = Vec::with_capacity(nrows);
    let mut rhs: Vec<Rat128> = Vec::with_capacity(nrows);

    for eq in &sys.rows {
        let mut r: SparseRatRow = eq
            .terms
            .iter()
            .filter_map(|&(c, a)| sys.col_to_local[c].map(|lc| (lc, Rat128::from_int(a))))
            .collect();
        r.sort_unstable_by_key(|&(lc, _)| lc);
        rows.push(r);
        rhs.push(Rat128::from_int(eq.rhs));
    }

    let mut work = 0usize;
    let mut piv_row = 0usize;
    for col in 0..ncols {
        if piv_row >= nrows {
            break;
        }
        if work > MAX_RAT_WORK || budget.is_time_exceeded() {
            return None;
        }
        let mut best: Option<(usize, usize, Rat128)> = None;
        for (r, row) in rows.iter().enumerate().skip(piv_row) {
            if let Ok(pos) = row.binary_search_by_key(&col, |&(c, _)| c) {
                let len = row.len();
                if best.is_none_or(|(_, bl, _)| len < bl) {
                    best = Some((r, len, row[pos].1));
                }
            }
        }
        let Some((found, _, piv_val)) = best else {
            continue;
        };
        if found != piv_row {
            rows.swap(found, piv_row);
            rhs.swap(found, piv_row);
        }
        if piv_val.num != 1 || piv_val.den != 1 {
            for &mut (_, ref mut v) in &mut rows[piv_row] {
                *v = v.checked_div(piv_val)?;
            }
            rhs[piv_row] = rhs[piv_row].checked_div(piv_val)?;
        }
        let piv_vec = rows[piv_row].clone();
        let piv_rhs = rhs[piv_row];
        for r in 0..nrows {
            if r == piv_row {
                continue;
            }
            let Ok(pos) = rows[r].binary_search_by_key(&col, |&(c, _)| c) else {
                continue;
            };
            let fac = rows[r][pos].1;
            work += rows[r].len() + piv_vec.len();
            if work > MAX_RAT_WORK {
                return None;
            }
            rows[r] = sparse_elim_row(&rows[r], &piv_vec, fac)?;
            rhs[r] = rhs[r].checked_sub(fac.checked_mul(piv_rhs)?)?;
        }
        piv_row += 1;
    }

    Some((rows, rhs))
}

/// Runs exact `i128` sparse rational RREF over `sys` and applies sound Diophantine deductions.
pub(super) fn run_rational_subsys(
    st: &mut PresolveState<'_>,
    sys: &mut IntEqSubsystem,
    budget: Budget,
) -> PassResult {
    let Some((rows, rhs)) = compute_sparse_rational_rref(sys, budget) else {
        return PassResult::Unchanged;
    };

    let mut changed = false;
    let mut added_eqs = 0usize;

    for (row, &b) in rows.iter().zip(rhs.iter()) {
        if row.is_empty() {
            if b.num != 0 {
                return PassResult::Infeasible;
            }
            continue;
        }
        if row.len() == 1 {
            let (lc, v) = row[0];
            let Some(val) = b.checked_div(v) else {
                continue;
            };
            if val.den != 1 {
                return PassResult::Infeasible;
            }
            let col = sys.local_to_col[lc];
            match tighten_int_var_range(
                st,
                col,
                Some(val.num),
                Some(val.num),
                "presolve_int_div_rref_fix",
            ) {
                PassResult::Infeasible => return PassResult::Infeasible,
                PassResult::Changed => changed = true,
                PassResult::Unchanged => {}
            }
            continue;
        }

        match analyze_rational_rref_row(
            st,
            row,
            b,
            &sys.local_to_col,
            &mut sys.existing_short,
            &mut added_eqs,
        ) {
            PassResult::Infeasible => return PassResult::Infeasible,
            PassResult::Changed => changed = true,
            PassResult::Unchanged => {}
        }
    }

    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

fn analyze_rational_rref_row(
    st: &mut PresolveState<'_>,
    row: &SparseRatRow,
    b: Rat128,
    local_to_col: &[usize],
    existing_short: &mut BTreeSet<(Vec<(usize, i128)>, i128)>,
    added_eqs: &mut usize,
) -> PassResult {
    let mut d = b.den;
    for &(_, v) in row {
        let Some(next_d) = lcm_i128(d, v.den) else {
            return PassResult::Unchanged;
        };
        d = next_d;
    }

    let mut cleared: Vec<(usize, i128)> = Vec::with_capacity(row.len());
    for &(lc, v) in row {
        let Some(c) = (d / v.den).checked_mul(v.num) else {
            return PassResult::Unchanged;
        };
        cleared.push((local_to_col[lc], c));
    }
    let Some(rhs_i) = (d / b.den).checked_mul(b.num) else {
        return PassResult::Unchanged;
    };

    let mut changed = false;
    if d > 1 {
        match apply_fractional_mod_deduction(st, &cleared, rhs_i, d, existing_short, added_eqs) {
            PassResult::Infeasible => return PassResult::Infeasible,
            PassResult::Changed => changed = true,
            PassResult::Unchanged => {}
        }
    } else if cleared.len() == 2 && *added_eqs < MAX_NEW_EQ_ROWS {
        match try_add_exact_eq_row(st, &cleared, rhs_i, existing_short, added_eqs) {
            PassResult::Infeasible => return PassResult::Infeasible,
            PassResult::Changed => changed = true,
            PassResult::Unchanged => {}
        }
    }

    if cleared.len() <= 32 {
        match apply_single_var_congruences(st, &cleared, rhs_i) {
            PassResult::Infeasible => return PassResult::Infeasible,
            PassResult::Changed => changed = true,
            PassResult::Unchanged => {}
        }
    }

    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

/// Exploits the exact congruence `sum_{k: c_k % d != 0} c_k x_k ≡ rhs_i (mod d)`
/// derived from clearing denominators `d > 1` in an exact rational RREF row.
fn apply_fractional_mod_deduction(
    st: &mut PresolveState<'_>,
    cleared: &[(usize, i128)],
    rhs_i: i128,
    denom: i128,
    existing_short: &mut BTreeSet<(Vec<(usize, i128)>, i128)>,
    added_eqs: &mut usize,
) -> PassResult {
    let frac: Vec<(usize, i128)> = cleared
        .iter()
        .copied()
        .filter(|&(_, coeff)| coeff % denom != 0)
        .collect();
    if frac.is_empty() {
        return if rhs_i % denom != 0 {
            PassResult::Infeasible
        } else {
            PassResult::Unchanged
        };
    }

    let mut frac_gcd = 0_i128;
    for &(_, coeff) in &frac {
        frac_gcd = if frac_gcd == 0 {
            coeff.abs()
        } else {
            gcd_i128(frac_gcd, coeff)
        };
    }
    let common = gcd_i128(frac_gcd, denom);
    if rhs_i % common != 0 {
        return PassResult::Infeasible;
    }
    let modulus = denom / common;
    if modulus <= 1 {
        return PassResult::Unchanged;
    }
    let Some(inv) = mod_inv_i128(frac_gcd / common, modulus) else {
        return PassResult::Unchanged;
    };
    let rem = mul_mod_i128(rhs_i / common, inv, modulus);

    let reduced_terms: Vec<(usize, i128)> = frac
        .iter()
        .map(|&(col, coeff)| (col, coeff / frac_gcd))
        .collect();
    if reduced_terms.len() == 1 {
        let (col, weight) = reduced_terms[0];
        return tighten_var_congruence(st, col, weight, rem, modulus, "presolve_int_div_rref_cong");
    }

    let Some((e_min, e_max)) = exact_expr_bounds(st, &reduced_terms) else {
        return PassResult::Unchanged;
    };
    let step_lo = (rem - e_min.rem_euclid(modulus)).rem_euclid(modulus);
    let step_hi = (e_max.rem_euclid(modulus) - rem).rem_euclid(modulus);
    let (Some(lo), Some(hi)) = (e_min.checked_add(step_lo), e_max.checked_sub(step_hi)) else {
        return PassResult::Unchanged;
    };
    if lo > hi {
        return PassResult::Infeasible;
    }
    if lo == hi && reduced_terms.len() <= 4 && *added_eqs < MAX_NEW_EQ_ROWS {
        return try_add_exact_eq_row(st, &reduced_terms, lo, existing_short, added_eqs);
    }
    PassResult::Unchanged
}

fn exact_expr_bounds(st: &PresolveState<'_>, terms: &[(usize, i128)]) -> Option<(i128, i128)> {
    let mut e_min = 0_i128;
    let mut e_max = 0_i128;
    for &(col, w) in terms {
        let l = exact_i128(st.lb[col])?;
        let u = exact_i128(st.ub[col])?;
        let (t_min, t_max) = if w > 0 {
            (w.checked_mul(l)?, w.checked_mul(u)?)
        } else {
            (w.checked_mul(u)?, w.checked_mul(l)?)
        };
        e_min = e_min.checked_add(t_min)?;
        e_max = e_max.checked_add(t_max)?;
    }
    Some((e_min, e_max))
}

fn try_add_exact_eq_row(
    st: &mut PresolveState<'_>,
    terms: &[(usize, i128)],
    rhs: i128,
    existing_short: &mut BTreeSet<(Vec<(usize, i128)>, i128)>,
    added_eqs: &mut usize,
) -> PassResult {
    let Some((canon_terms, canon_rhs)) = canonicalize_eq(terms.to_vec(), rhs) else {
        return PassResult::Unchanged;
    };
    if canon_rhs.abs() > MAX_F64_EXACT_INT
        || canon_terms
            .iter()
            .any(|&(_, a)| a.abs() > MAX_F64_EXACT_INT)
    {
        return PassResult::Unchanged;
    }
    if !existing_short.insert((canon_terms.clone(), canon_rhs)) {
        return PassResult::Unchanged;
    }

    let cols: Vec<usize> = canon_terms.iter().map(|&(c, _)| c).collect();
    let vals: Vec<f64> = canon_terms.iter().map(|&(_, a)| a as f64).collect();
    let rhs_f = canon_rhs as f64;
    if let Some(dbg) = st.debug_sol.as_ref() {
        let c_idxs: Vec<ColIdx> = cols.iter().map(|&c| ColIdx(c as u32)).collect();
        dbg.check_le_cut(&c_idxs, &vals, rhs_f, "presolve_int_div_eq_le");
        let neg_vals: Vec<f64> = vals.iter().map(|&v| -v).collect();
        dbg.check_le_cut(&c_idxs, &neg_vals, -rhs_f, "presolve_int_div_eq_ge");
    }
    st.active_rows.push(true);
    st.row_lhs.push(rhs_f);
    st.row_rhs.push(rhs_f);
    st.row_cols.push(cols);
    st.row_vals.push(vals);
    *added_eqs += 1;
    PassResult::Changed
}
