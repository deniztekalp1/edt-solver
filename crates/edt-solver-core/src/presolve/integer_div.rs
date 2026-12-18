//! Exact integer GCD, small-prime modular elimination, and bounded `i128` rational RREF.
//!
//! Every deduction requires exact integer coefficients (`(v - v.round()).abs() == 0.0`,
//! `|v| <= 1e12`, no unfixed continuous variables) and exact `i128` arithmetic with strict
//! overflow fallback to `Unchanged`. All bound tightenings and added equality rows are
//! checked live against `st.debug_sol` under `--features paranoia`.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::BOUND_TOL;
use crate::presolve::integer_div_rref::run_rational_subsys;
use crate::presolve::state::{PassResult, PresolveState};
use crate::problem::VarType;
use std::collections::BTreeSet;

const MAX_EXACT_INT: f64 = 1e12;
pub(super) const MAX_F64_EXACT_INT: i128 = 1_i128 << 52;
const MAX_SUBSYS_ROWS: usize = 512;
const MAX_SUBSYS_COLS: usize = 512;
const MOD_PRIMES: [i64; 4] = [3, 5, 7, 11];

#[inline]
pub(super) fn exact_i128(v: f64) -> Option<i128> {
    if !v.is_finite() || v.abs() > MAX_EXACT_INT {
        return None;
    }
    let r = v.round();
    if (v - r).abs() != 0.0 {
        return None;
    }
    Some(r as i128)
}

#[inline]
fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[inline]
pub(super) fn gcd_i128(a: i128, b: i128) -> i128 {
    gcd_u128(a.unsigned_abs(), b.unsigned_abs()).cast_signed()
}

/// Overflow-free `(lhs mod modulus) * (rhs mod modulus) mod modulus` for `modulus > 0`.
pub(super) fn mul_mod_i128(lhs: i128, rhs: i128, modulus: i128) -> i128 {
    let mut base = lhs.rem_euclid(modulus).cast_unsigned();
    let mut mult = rhs.rem_euclid(modulus).cast_unsigned();
    let mod_u = modulus.cast_unsigned();
    let mut acc = 0_u128;
    while mult > 0 {
        if (mult & 1) != 0 {
            acc = add_mod_u128(acc, base, mod_u);
        }
        base = add_mod_u128(base, base, mod_u);
        mult >>= 1;
    }
    acc.cast_signed()
}

#[inline]
fn add_mod_u128(lhs: u128, rhs: u128, modulus: u128) -> u128 {
    let rem = modulus - lhs;
    if rhs >= rem { rhs - rem } else { lhs + rhs }
}

/// Extended Euclidean modular inverse of `val` modulo `modulus > 1` (requires `gcd(val, modulus) == 1`).
pub(super) fn mod_inv_i128(val: i128, modulus: i128) -> Option<i128> {
    if modulus <= 1 {
        return None;
    }
    let mut coeff = 0_i128;
    let mut new_coeff = 1_i128;
    let mut rem = modulus;
    let mut new_rem = val.rem_euclid(modulus);
    while new_rem != 0 {
        let quot = rem / new_rem;
        let next_coeff = coeff.checked_sub(quot.checked_mul(new_coeff)?)?;
        coeff = new_coeff;
        new_coeff = next_coeff;
        let next_rem = rem - quot * new_rem;
        rem = new_rem;
        new_rem = next_rem;
    }
    if rem != 1 {
        return None;
    }
    Some(coeff.rem_euclid(modulus))
}

pub(super) struct ExactIntEq {
    pub(super) row_idx: usize,
    pub(super) terms: Vec<(usize, i128)>,
    pub(super) rhs: i128,
}

pub(super) struct IntEqSubsystem {
    pub(super) rows: Vec<ExactIntEq>,
    pub(super) col_to_local: Vec<Option<usize>>,
    pub(super) local_to_col: Vec<usize>,
    pub(super) existing_short: BTreeSet<(Vec<(usize, i128)>, i128)>,
}

/// Runs exact integer equality GCD reduction, small-prime modular RREF (`p in {3, 5, 7, 11}`),
/// and bounded exact `i128` rational RREF divisibility deductions.
pub(super) fn run_integer_div_presolve(
    st: &mut PresolveState<'_>,
    budget: Budget,
    run_subsys: bool,
) -> PassResult {
    if st.num_vars() == 0 || st.active_rows.is_empty() {
        return PassResult::Unchanged;
    }

    let mut changed = match reduce_single_row_exact_gcd(st, budget) {
        PassResult::Infeasible => return PassResult::Infeasible,
        PassResult::Changed => true,
        PassResult::Unchanged => false,
    };

    if !run_subsys || budget.is_time_exceeded() {
        return if changed {
            PassResult::Changed
        } else {
            PassResult::Unchanged
        };
    }

    let Some(mut subsys) = extract_int_eq_subsystem(st, budget) else {
        return if changed {
            PassResult::Changed
        } else {
            PassResult::Unchanged
        };
    };

    match run_mod_p_subsys(st, &subsys, budget) {
        PassResult::Infeasible => return PassResult::Infeasible,
        PassResult::Changed => changed = true,
        PassResult::Unchanged => {}
    }

    if !budget.is_time_exceeded() {
        match run_rational_subsys(st, &mut subsys, budget) {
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

fn extract_exact_int_eq(st: &PresolveState<'_>, i: usize) -> Option<ExactIntEq> {
    if !st.active_rows[i]
        || !st.row_lhs[i].is_finite()
        || !st.row_rhs[i].is_finite()
        || st.row_lhs[i] != st.row_rhs[i]
    {
        return None;
    }
    let mut rhs = exact_i128(st.row_rhs[i])?;
    let mut raw: Vec<(usize, i128)> = Vec::new();

    for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
        if a == 0.0 {
            continue;
        }
        if st.substituted[j] {
            return None;
        }
        let ai = exact_i128(a)?;
        if st.is_fixed(j) {
            if !st.lb[j].is_finite() || !st.ub[j].is_finite() || st.lb[j] != st.ub[j] {
                return None;
            }
            let fv = exact_i128(st.lb[j])?;
            rhs = rhs.checked_sub(ai.checked_mul(fv)?)?;
            continue;
        }
        if !matches!(st.var_types[j], VarType::Binary | VarType::Integer) {
            return None;
        }
        raw.push((j, ai));
    }

    raw.sort_unstable_by_key(|&(c, _)| c);
    let mut terms: Vec<(usize, i128)> = Vec::with_capacity(raw.len());
    for (c, v) in raw {
        if let Some(last) = terms.last_mut()
            && last.0 == c
        {
            last.1 = last.1.checked_add(v)?;
            if last.1 == 0 {
                terms.pop();
            }
            continue;
        }
        if v != 0 {
            terms.push((c, v));
        }
    }

    Some(ExactIntEq {
        row_idx: i,
        terms,
        rhs,
    })
}

fn reduce_single_row_exact_gcd(st: &mut PresolveState<'_>, budget: Budget) -> PassResult {
    let m = st.active_rows.len();
    let mut changed = false;

    for i in 0..m {
        if i.is_multiple_of(4096) && budget.is_time_exceeded() {
            break;
        }
        let Some(eq) = extract_exact_int_eq(st, i) else {
            continue;
        };
        if eq.terms.is_empty() {
            if eq.rhs != 0 {
                return PassResult::Infeasible;
            }
            continue;
        }
        let mut g = 0_i128;
        for &(_, a) in &eq.terms {
            g = if g == 0 { a.abs() } else { gcd_i128(g, a) };
            if g == 1 {
                break;
            }
        }
        let mut cur_terms = eq.terms;
        let mut cur_rhs = eq.rhs;
        if g > 1 {
            if cur_rhs % g != 0 {
                return PassResult::Infeasible;
            }
            for &mut (_, ref mut a) in &mut cur_terms {
                *a /= g;
            }
            cur_rhs /= g;
            if cur_rhs.abs() <= MAX_F64_EXACT_INT
                && cur_terms.iter().all(|&(_, a)| a.abs() <= MAX_F64_EXACT_INT)
            {
                st.row_cols[i] = cur_terms.iter().map(|&(c, _)| c).collect();
                st.row_vals[i] = cur_terms.iter().map(|&(_, a)| a as f64).collect();
                st.row_lhs[i] = cur_rhs as f64;
                st.row_rhs[i] = cur_rhs as f64;
                st.check_row_paranoia(i, "presolve_int_div_gcd_le", "presolve_int_div_gcd_ge");
                st.stats.coeffs_tightened += 1;
                changed = true;
            }
        }
        if cur_terms.len() == 1 {
            let (col, coeff) = cur_terms[0];
            if cur_rhs % coeff != 0 {
                return PassResult::Infeasible;
            }
            let val = cur_rhs / coeff;
            match tighten_int_var_range(st, col, Some(val), Some(val), "presolve_int_div_fix") {
                PassResult::Infeasible => return PassResult::Infeasible,
                PassResult::Changed => changed = true,
                PassResult::Unchanged => {}
            }
        } else if cur_terms.len() <= 32 {
            match apply_single_var_congruences(st, &cur_terms, cur_rhs) {
                PassResult::Infeasible => return PassResult::Infeasible,
                PassResult::Changed => changed = true,
                PassResult::Unchanged => {}
            }
        }
    }

    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

/// For `sum_k a_k x_k = rhs` (len <= 32), checks prefix/suffix GCD excluding each term `k`:
/// if `m = gcd_{j != k} |a_j| > 1`, deduces `a_k * x_k ≡ rhs (mod m)`.
pub(super) fn apply_single_var_congruences(
    st: &mut PresolveState<'_>,
    terms: &[(usize, i128)],
    rhs: i128,
) -> PassResult {
    let len = terms.len();
    if len < 2 {
        return PassResult::Unchanged;
    }
    let mut pref = vec![0_i128; len];
    let mut suff = vec![0_i128; len];
    for k in 1..len {
        pref[k] = gcd_i128(pref[k - 1], terms[k - 1].1);
    }
    for k in (0..(len - 1)).rev() {
        suff[k] = gcd_i128(suff[k + 1], terms[k + 1].1);
    }

    let mut changed = false;
    for k in 0..len {
        let m = gcd_i128(pref[k], suff[k]);
        if m <= 1 {
            continue;
        }
        let (col, coeff) = terms[k];
        match tighten_var_congruence(st, col, coeff, rhs, m, "presolve_int_div_cong") {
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

pub(super) fn tighten_var_congruence(
    st: &mut PresolveState<'_>,
    col: usize,
    coeff: i128,
    rhs: i128,
    modulus: i128,
    label: &str,
) -> PassResult {
    let g = gcd_i128(coeff, modulus);
    if rhs % g != 0 {
        return PassResult::Infeasible;
    }
    let m = modulus / g;
    if m <= 1 {
        return PassResult::Unchanged;
    }
    let Some(inv) = mod_inv_i128(coeff / g, m) else {
        return PassResult::Unchanged;
    };
    let rem = mul_mod_i128(rhs / g, inv, m);

    let new_l = if st.lb[col].is_finite() {
        let Some(l) = exact_i128(st.lb[col]) else {
            return PassResult::Unchanged;
        };
        let step = (rem - l.rem_euclid(m)).rem_euclid(m);
        l.checked_add(step)
    } else {
        None
    };
    let new_u = if st.ub[col].is_finite() {
        let Some(u) = exact_i128(st.ub[col]) else {
            return PassResult::Unchanged;
        };
        let step = (u.rem_euclid(m) - rem).rem_euclid(m);
        u.checked_sub(step)
    } else {
        None
    };
    tighten_int_var_range(st, col, new_l, new_u, label)
}

pub(super) fn tighten_int_var_range(
    st: &mut PresolveState<'_>,
    col: usize,
    lo: Option<i128>,
    hi: Option<i128>,
    label: &str,
) -> PassResult {
    if let (Some(l), Some(u)) = (lo, hi)
        && l > u
    {
        return PassResult::Infeasible;
    }
    let nl = match lo {
        Some(l) if l.abs() <= MAX_F64_EXACT_INT => st.lb[col].max(l as f64),
        _ => st.lb[col],
    };
    let nu = match hi {
        Some(u) if u.abs() <= MAX_F64_EXACT_INT => st.ub[col].min(u as f64),
        _ => st.ub[col],
    };
    if nl > nu + BOUND_TOL {
        return PassResult::Infeasible;
    }
    if nl > st.lb[col] + 1e-7 || nu < st.ub[col] - 1e-7 {
        if let Some(dbg) = st.debug_sol.as_ref() {
            dbg.check_var_bound(ColIdx(col as u32), nl, nu, label);
        }
        st.lb[col] = nl;
        st.ub[col] = nu;
        st.stats.bounds_tightened += 1;
        return PassResult::Changed;
    }
    PassResult::Unchanged
}

pub(super) fn canonicalize_eq(
    mut terms: Vec<(usize, i128)>,
    mut rhs: i128,
) -> Option<(Vec<(usize, i128)>, i128)> {
    terms.sort_unstable_by_key(|&(c, _)| c);
    if terms.is_empty() {
        return None;
    }
    let mut g = 0_i128;
    for &(_, a) in &terms {
        g = if g == 0 { a.abs() } else { gcd_i128(g, a) };
    }
    if g <= 0 || rhs % g != 0 {
        return None;
    }
    if g > 1 {
        for &mut (_, ref mut a) in &mut terms {
            *a /= g;
        }
        rhs /= g;
    }
    if terms[0].1 < 0 {
        for &mut (_, ref mut a) in &mut terms {
            *a = a.checked_neg()?;
        }
        rhs = rhs.checked_neg()?;
    }
    Some((terms, rhs))
}

fn extract_int_eq_subsystem(st: &PresolveState<'_>, budget: Budget) -> Option<IntEqSubsystem> {
    let m = st.active_rows.len();
    let mut all_eqs: Vec<ExactIntEq> = Vec::new();
    let mut existing_short: BTreeSet<(Vec<(usize, i128)>, i128)> = BTreeSet::new();

    for i in 0..m {
        if i.is_multiple_of(4096) && budget.is_time_exceeded() {
            return None;
        }
        let Some(eq) = extract_exact_int_eq(st, i) else {
            continue;
        };
        if eq.terms.is_empty() {
            continue;
        }
        if eq.terms.len() <= 4
            && let Some(canon) = canonicalize_eq(eq.terms.clone(), eq.rhs)
        {
            existing_short.insert(canon);
        }
        all_eqs.push(eq);
    }
    if all_eqs.len() < 2 {
        return None;
    }
    all_eqs.sort_by_key(|e| (e.terms.len(), e.row_idx));

    let mut col_to_local: Vec<Option<usize>> = vec![None; st.num_vars()];
    let mut local_to_col: Vec<usize> = Vec::new();
    let mut rows: Vec<ExactIntEq> = Vec::new();

    for eq in all_eqs {
        if rows.len() >= MAX_SUBSYS_ROWS {
            break;
        }
        let new_cols = eq
            .terms
            .iter()
            .filter(|&&(c, _)| col_to_local[c].is_none())
            .count();
        if local_to_col.len() + new_cols > MAX_SUBSYS_COLS {
            continue;
        }
        for &(c, _) in &eq.terms {
            if col_to_local[c].is_none() {
                col_to_local[c] = Some(local_to_col.len());
                local_to_col.push(c);
            }
        }
        rows.push(eq);
    }

    if rows.len() < 2 || local_to_col.is_empty() {
        return None;
    }
    Some(IntEqSubsystem {
        rows,
        col_to_local,
        local_to_col,
        existing_short,
    })
}

fn run_mod_p_subsys(
    st: &mut PresolveState<'_>,
    sys: &IntEqSubsystem,
    budget: Budget,
) -> PassResult {
    let mut changed = false;
    for &p in &MOD_PRIMES {
        if budget.is_time_exceeded() {
            break;
        }
        match solve_mod_p_rref(st, sys, p) {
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

fn solve_mod_p_rref(st: &mut PresolveState<'_>, sys: &IntEqSubsystem, p: i64) -> PassResult {
    let nrows = sys.rows.len();
    let ncols = sys.local_to_col.len();
    let mut mat = vec![vec![0_i64; ncols + 1]; nrows];
    let pi = i128::from(p);

    for (r, eq) in sys.rows.iter().enumerate() {
        for &(c, a) in &eq.terms {
            if let Some(lc) = sys.col_to_local[c] {
                mat[r][lc] = a.rem_euclid(pi) as i64;
            }
        }
        mat[r][ncols] = eq.rhs.rem_euclid(pi) as i64;
    }

    let mut piv_row = 0usize;
    for col in 0..ncols {
        if piv_row >= nrows {
            break;
        }
        let Some(found) = (piv_row..nrows).find(|&r| mat[r][col] != 0) else {
            continue;
        };
        if found != piv_row {
            mat.swap(found, piv_row);
        }
        let inv = mod_inv_small(mat[piv_row][col], p);
        for v in &mut mat[piv_row][col..=ncols] {
            *v = (*v * inv) % p;
        }
        let piv_vals = mat[piv_row][col..=ncols].to_vec();
        for (r, row) in mat.iter_mut().enumerate() {
            if r != piv_row && row[col] != 0 {
                let fac = row[col];
                for (dst, &src) in row[col..=ncols].iter_mut().zip(piv_vals.iter()) {
                    let mut v = *dst - (fac * src) % p;
                    if v < 0 {
                        v += p;
                    }
                    *dst = v;
                }
            }
        }
        piv_row += 1;
    }

    let mut changed = false;
    for row in &mat {
        let mut first_nz: Option<usize> = None;
        let mut nz_cnt = 0usize;
        for (c, &v) in row[..ncols].iter().enumerate() {
            if v != 0 {
                nz_cnt += 1;
                if nz_cnt == 1 {
                    first_nz = Some(c);
                } else {
                    break;
                }
            }
        }
        if nz_cnt == 0 {
            if row[ncols] != 0 {
                return PassResult::Infeasible;
            }
        } else if nz_cnt == 1
            && let Some(lc) = first_nz
        {
            let col = sys.local_to_col[lc];
            match tighten_var_congruence(
                st,
                col,
                i128::from(row[lc]),
                i128::from(row[ncols]),
                pi,
                "presolve_int_div_modp",
            ) {
                PassResult::Infeasible => return PassResult::Infeasible,
                PassResult::Changed => changed = true,
                PassResult::Unchanged => {}
            }
        }
    }
    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

#[inline]
fn mod_inv_small(a: i64, p: i64) -> i64 {
    let a = a.rem_euclid(p);
    for x in 1..p {
        if (a * x) % p == 1 {
            return x;
        }
    }
    1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paranoia::DebugSolution;
    use crate::presolve::{PresolveStatus, presolve_mip};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, Variable};

    fn int_var(name: &str, lb: f64, ub: f64, obj: f64) -> Variable {
        Variable {
            name: name.into(),
            var_type: VarType::Integer,
            lb,
            ub,
            obj,
        }
    }

    fn eq_row(name: &str, cols: Vec<u32>, vals: Vec<f64>, rhs: f64) -> ConstraintRow {
        ConstraintRow {
            name: name.into(),
            sense: RowSense::Eq,
            lhs: rhs,
            rhs,
            cols: cols.into_iter().map(ColIdx).collect(),
            vals,
        }
    }

    #[test]
    fn single_row_exact_gcd_proves_infeasible_and_reduces_divisible_row() {
        let inf_prob = MipProblem::new(
            "gcd_inf".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![int_var("x0", 0.0, 10.0, 1.0), int_var("x1", 0.0, 10.0, 1.0)],
            vec![eq_row("e0", vec![0, 1], vec![6.0, 9.0], 4.0)],
        );
        let pre = presolve_mip(&inf_prob, None);
        assert_eq!(pre.status, PresolveStatus::Infeasible);

        let ok_prob = MipProblem::new(
            "gcd_div".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![int_var("x0", 0.0, 10.0, 1.0), int_var("x1", 0.0, 10.0, 1.0)],
            vec![eq_row("e0", vec![0, 1], vec![6.0, 9.0], 12.0)],
        );
        let dbg = DebugSolution::new(vec![2.0, 0.0], 1e-6);
        let init = PresolveState::init(&ok_prob, Some(&dbg));
        assert!(init.is_ok());
        if let Ok(mut st) = init {
            let res = run_integer_div_presolve(&mut st, Budget::unbounded(), false);
            assert_eq!(res, PassResult::Changed);
            assert_eq!(st.row_vals[0], vec![2.0, 3.0]);
            assert!((st.row_rhs[0] - 4.0).abs() < 1e-9);
        }
    }

    #[test]
    fn multi_row_diophantine_mod_p_and_rational_contradiction() {
        let mod3_prob = MipProblem::new(
            "dioph_mod3".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                int_var("x0", -10.0, 10.0, 0.0),
                int_var("x1", -10.0, 10.0, 0.0),
                int_var("x2", -10.0, 10.0, 0.0),
            ],
            vec![
                eq_row("r0", vec![0, 1, 2], vec![1.0, 1.0, 3.0], 1.0),
                eq_row("r1", vec![0, 1], vec![1.0, 1.0], 2.0),
            ],
        );
        let init = PresolveState::init(&mod3_prob, None);
        assert!(init.is_ok());
        if let Ok(mut st) = init {
            assert_eq!(
                run_integer_div_presolve(&mut st, Budget::unbounded(), true),
                PassResult::Infeasible
            );
        }

        let rat_prob = MipProblem::new(
            "dioph_rat13".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                int_var("x0", -50.0, 50.0, 0.0),
                int_var("x1", -50.0, 50.0, 0.0),
            ],
            vec![
                eq_row("r0", vec![0, 1], vec![2.0, 1.0], 1.0),
                eq_row("r1", vec![0, 1], vec![1.0, 7.0], 1.0),
            ],
        );
        let init2 = PresolveState::init(&rat_prob, None);
        assert!(init2.is_ok());
        if let Ok(mut st2) = init2 {
            assert_eq!(
                run_integer_div_presolve(&mut st2, Budget::unbounded(), true),
                PassResult::Infeasible
            );
        }
    }

    #[test]
    fn near_integer_float_is_never_falsely_declared_infeasible() {
        let near_prob = MipProblem::new(
            "near_int_ok".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![int_var("x0", 0.0, 2e7, 0.0), int_var("x1", -2e7, 0.0, 0.0)],
            vec![eq_row("e0", vec![0, 1], vec![2.000_000_1, 2.0], 1.0)],
        );
        let dbg = DebugSolution::new(vec![1e7, -1e7], 1e-6);
        let pre = presolve_mip(&near_prob, Some(&dbg));
        assert_ne!(pre.status, PresolveStatus::Infeasible);

        let tiny_pert = MipProblem::new(
            "tiny_pert_ok".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                int_var("x0", 0.0, 1e13, 0.0),
                int_var("x1", -1e13, 0.0, 0.0),
            ],
            vec![eq_row("e0", vec![0, 1], vec![2.0 + 1e-12, 2.0], 1.0)],
        );
        let init = PresolveState::init(&tiny_pert, None);
        assert!(init.is_ok());
        if let Ok(mut st) = init {
            assert_eq!(
                run_integer_div_presolve(&mut st, Budget::unbounded(), true),
                PassResult::Unchanged
            );
        }
    }

    #[test]
    fn finite_domain_rational_congruence_derives_exact_two_var_equality() {
        let prob = MipProblem::new(
            "neos_pattern".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                int_var("x0", 0.0, 10.0, 1.0),
                int_var("x1", 0.0, 10.0, 1.0),
                int_var("x2", 0.0, 10.0, 1.0),
                int_var("x3", 0.0, 10.0, 1.0),
            ],
            vec![
                eq_row(
                    "r0",
                    vec![0, 1, 2, 3],
                    vec![101.0, -101.0, -103.0, 103.0],
                    0.0,
                ),
                eq_row("r1", vec![0, 1, 2, 3], vec![1.0, -1.0, 1.0, -1.0], 0.0),
            ],
        );
        let dbg = DebugSolution::new(vec![3.0, 3.0, 5.0, 5.0], 1e-6);
        let init = PresolveState::init(&prob, Some(&dbg));
        assert!(init.is_ok());
        if let Ok(mut st) = init {
            let res = run_integer_div_presolve(&mut st, Budget::unbounded(), true);
            assert_eq!(res, PassResult::Changed);
            assert!(
                st.active_rows.len() > 2,
                "expected derived exact 2-var equality row"
            );
        }
    }
}
