//! Exact integer GCD, small-prime modular elimination, and bounded `i128` rational RREF.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::BOUND_TOL;
use crate::presolve::state::{PassResult, PresolveState};
use crate::problem::VarType;
use crate::reformulate::Rat128;
use std::cmp::Ordering;
use std::collections::BTreeSet;

const MAX_EXACT_INT: f64 = 1e12;
const MAX_F64_EXACT_INT: i128 = 1_i128 << 52;
const MAX_SUBSYS_ROWS: usize = 512;
const MAX_SUBSYS_COLS: usize = 512;
const MAX_RAT_WORK: usize = 3_000_000;
const MAX_NEW_EQ_ROWS: usize = 256;
const MOD_PRIMES: [i64; 4] = [3, 5, 7, 11];

#[inline]
fn exact_i128(v: f64) -> Option<i128> {
    if !v.is_finite() || v.abs() > MAX_EXACT_INT {
        return None;
    }
    let r = v.round();
    ((v - r).abs() == 0.0).then_some(r as i128)
}

#[inline]
fn gcd_i128(lhs: i128, rhs: i128) -> i128 {
    let (mut cur, mut rem) = (lhs.unsigned_abs(), rhs.unsigned_abs());
    while rem != 0 {
        (cur, rem) = (rem, cur % rem);
    }
    cur.cast_signed()
}

#[inline]
fn lcm_i128(a: i128, b: i128) -> Option<i128> {
    if a == 0 || b == 0 {
        return Some(0);
    }
    (a / gcd_i128(a, b)).checked_mul(b)?.checked_abs()
}

/// Overflow-free `(lhs mod modulus) * (rhs mod modulus) mod modulus` for `modulus > 0`.
fn mul_mod_i128(lhs: i128, rhs: i128, modulus: i128) -> i128 {
    let (mut base, mut mult, mod_u) = (
        lhs.rem_euclid(modulus).cast_unsigned(),
        rhs.rem_euclid(modulus).cast_unsigned(),
        modulus.cast_unsigned(),
    );
    let add_mod = |a: u128, b: u128| {
        let rem = mod_u - a;
        if b >= rem { b - rem } else { a + b }
    };
    let mut acc = 0_u128;
    while mult > 0 {
        if (mult & 1) != 0 {
            acc = add_mod(acc, base);
        }
        base = add_mod(base, base);
        mult >>= 1;
    }
    acc.cast_signed()
}

/// Extended Euclidean modular inverse of `val` modulo `modulus > 1`.
fn mod_inv_i128(val: i128, modulus: i128) -> Option<i128> {
    if modulus <= 1 {
        return None;
    }
    let (mut coeff, mut new_coeff) = (0_i128, 1_i128);
    let (mut rem, mut new_rem) = (modulus, val.rem_euclid(modulus));
    while new_rem != 0 {
        let quot = rem / new_rem;
        let next_coeff = coeff.checked_sub(quot.checked_mul(new_coeff)?)?;
        coeff = new_coeff;
        new_coeff = next_coeff;
        let next_rem = rem - quot * new_rem;
        rem = new_rem;
        new_rem = next_rem;
    }
    (rem == 1).then_some(coeff.rem_euclid(modulus))
}

struct ExactIntEq {
    row_idx: usize,
    terms: Vec<(usize, i128)>,
    rhs: i128,
}

struct IntEqSubsystem {
    rows: Vec<ExactIntEq>,
    col_to_local: Vec<Option<usize>>,
    local_to_col: Vec<usize>,
    existing_short: BTreeSet<(Vec<(usize, i128)>, i128)>,
}

/// Runs exact integer equality GCD reduction, small-prime modular RREF, and bounded `i128` RREF.
pub(super) fn run_integer_div_presolve(
    st: &mut PresolveState<'_>,
    budget: Budget,
    run_subsys: bool,
) -> PassResult {
    if st.num_vars() == 0 || st.active_rows.is_empty() {
        return PassResult::Unchanged;
    }
    let mut changed = false;
    if !reduce_single_row_exact_gcd(st, budget).fold(&mut changed) {
        return PassResult::Infeasible;
    }
    if !run_subsys || budget.is_time_exceeded() {
        return PassResult::from_bool(changed);
    }
    let Some(mut subsys) = extract_int_eq_subsystem(st, budget) else {
        return PassResult::from_bool(changed);
    };
    if !run_mod_p_subsys(st, &subsys, budget).fold(&mut changed) {
        return PassResult::Infeasible;
    }
    if !budget.is_time_exceeded()
        && !run_rational_subsys(st, &mut subsys, budget).fold(&mut changed)
    {
        return PassResult::Infeasible;
    }
    PassResult::from_bool(changed)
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
    let mut raw = Vec::new();
    for (&j, &a) in st.row_cols[i].iter().zip(&st.row_vals[i]) {
        if a == 0.0 {
            continue;
        }
        if st.substituted[j] {
            return None;
        }
        let ai = exact_i128(a)?;
        if st.is_fixed(j) {
            if !st.lb[j].is_finite() || st.lb[j] != st.ub[j] {
                return None;
            }
            rhs = rhs.checked_sub(ai.checked_mul(exact_i128(st.lb[j])?)?)?;
        } else if !matches!(st.var_types[j], VarType::Binary | VarType::Integer) {
            return None;
        } else {
            raw.push((j, ai));
        }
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
        } else if v != 0 {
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
    let mut changed = false;
    for i in 0..st.active_rows.len() {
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
        let g = eq
            .terms
            .iter()
            .fold(0_i128, |acc, &(_, a)| gcd_i128(acc, a));
        let (mut cur_terms, mut cur_rhs) = (eq.terms, eq.rhs);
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
        let step = if cur_terms.len() == 1 {
            let (col, coeff) = cur_terms[0];
            if cur_rhs % coeff != 0 {
                return PassResult::Infeasible;
            }
            let val = cur_rhs / coeff;
            tighten_int_var_range(st, col, Some(val), Some(val), "presolve_int_div_fix")
        } else if cur_terms.len() <= 32 {
            apply_single_var_congruences(st, &cur_terms, cur_rhs)
        } else {
            PassResult::Unchanged
        };
        if !step.fold(&mut changed) {
            return PassResult::Infeasible;
        }
    }
    PassResult::from_bool(changed)
}

fn apply_single_var_congruences(
    st: &mut PresolveState<'_>,
    terms: &[(usize, i128)],
    rhs: i128,
) -> PassResult {
    let len = terms.len();
    if len < 2 {
        return PassResult::Unchanged;
    }
    let (mut pref, mut suff) = (vec![0_i128; len], vec![0_i128; len]);
    for k in 1..len {
        pref[k] = gcd_i128(pref[k - 1], terms[k - 1].1);
    }
    for k in (0..(len - 1)).rev() {
        suff[k] = gcd_i128(suff[k + 1], terms[k + 1].1);
    }
    let mut changed = false;
    for k in 0..len {
        let m = gcd_i128(pref[k], suff[k]);
        if m > 1
            && !tighten_var_congruence(st, terms[k].0, terms[k].1, rhs, m, "presolve_int_div_cong")
                .fold(&mut changed)
        {
            return PassResult::Infeasible;
        }
    }
    PassResult::from_bool(changed)
}

fn tighten_var_congruence(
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
    let Some(inv) = mod_inv_i128(coeff / g, m) else {
        return PassResult::Unchanged;
    };
    let rem = mul_mod_i128(rhs / g, inv, m);
    let new_l = if st.lb[col].is_finite() {
        let Some(l) = exact_i128(st.lb[col]) else {
            return PassResult::Unchanged;
        };
        l.checked_add((rem - l.rem_euclid(m)).rem_euclid(m))
    } else {
        None
    };
    let new_u = if st.ub[col].is_finite() {
        let Some(u) = exact_i128(st.ub[col]) else {
            return PassResult::Unchanged;
        };
        u.checked_sub((u.rem_euclid(m) - rem).rem_euclid(m))
    } else {
        None
    };
    tighten_int_var_range(st, col, new_l, new_u, label)
}

fn tighten_int_var_range(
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
    let nl = lo
        .filter(|&l| l.abs() <= MAX_F64_EXACT_INT)
        .map_or(st.lb[col], |l| st.lb[col].max(l as f64));
    let nu = hi
        .filter(|&u| u.abs() <= MAX_F64_EXACT_INT)
        .map_or(st.ub[col], |u| st.ub[col].min(u as f64));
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

fn canonicalize_eq(
    mut terms: Vec<(usize, i128)>,
    mut rhs: i128,
) -> Option<(Vec<(usize, i128)>, i128)> {
    terms.sort_unstable_by_key(|&(c, _)| c);
    let g = terms.iter().fold(0_i128, |acc, &(_, a)| gcd_i128(acc, a));
    if terms.is_empty() || g <= 0 || rhs % g != 0 {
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
    let mut all_eqs = Vec::new();
    let mut existing_short = BTreeSet::new();
    for i in 0..st.active_rows.len() {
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

    let mut col_to_local = vec![None; st.num_vars()];
    let (mut local_to_col, mut rows) = (Vec::new(), Vec::new());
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
    (rows.len() >= 2 && !local_to_col.is_empty()).then_some(IntEqSubsystem {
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
        if !solve_mod_p_rref(st, sys, p).fold(&mut changed) {
            return PassResult::Infeasible;
        }
    }
    PassResult::from_bool(changed)
}

fn solve_mod_p_rref(st: &mut PresolveState<'_>, sys: &IntEqSubsystem, p: i64) -> PassResult {
    let (nrows, ncols, pi) = (sys.rows.len(), sys.local_to_col.len(), i128::from(p));
    let mut mat = vec![vec![0_i64; ncols + 1]; nrows];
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
        mat.swap(found, piv_row);
        let a = mat[piv_row][col].rem_euclid(p);
        let inv = (1..p).find(|&x| (a * x) % p == 1).unwrap_or(1);
        for v in &mut mat[piv_row][col..=ncols] {
            *v = (*v * inv) % p;
        }
        let piv_vals = mat[piv_row][col..=ncols].to_vec();
        for (r, row) in mat.iter_mut().enumerate() {
            if r != piv_row && row[col] != 0 {
                let fac = row[col];
                for (dst, &src) in row[col..=ncols].iter_mut().zip(&piv_vals) {
                    *dst = (*dst - (fac * src) % p).rem_euclid(p);
                }
            }
        }
        piv_row += 1;
    }

    let mut changed = false;
    for row in &mat {
        let mut nz = row[..ncols].iter().enumerate().filter(|&(_, &v)| v != 0);
        match (nz.next(), nz.next()) {
            (None, _) if row[ncols] != 0 => return PassResult::Infeasible,
            (Some((lc, &coeff)), None)
                if !tighten_var_congruence(
                    st,
                    sys.local_to_col[lc],
                    i128::from(coeff),
                    i128::from(row[ncols]),
                    pi,
                    "presolve_int_div_modp",
                )
                .fold(&mut changed) =>
            {
                return PassResult::Infeasible;
            }
            _ => {}
        }
    }
    PassResult::from_bool(changed)
}

// ---------- Exact i128 sparse rational RREF ----------

type SparseRatRow = Vec<(usize, Rat128)>;

fn sparse_elim_row(
    target: &SparseRatRow,
    piv: &SparseRatRow,
    factor: Rat128,
) -> Option<SparseRatRow> {
    let mut out = Vec::with_capacity(target.len() + piv.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < target.len() && j < piv.len() {
        let ((ct, vt), (cp, vp)) = (target[i], piv[j]);
        match ct.cmp(&cp) {
            Ordering::Less => {
                out.push((ct, vt));
                i += 1;
            }
            Ordering::Greater => {
                let neg = factor.checked_mul(vp)?.checked_neg()?;
                if !neg.is_zero() {
                    out.push((cp, neg));
                }
                j += 1;
            }
            Ordering::Equal => {
                let val = vt.checked_sub(factor.checked_mul(vp)?)?;
                if !val.is_zero() {
                    out.push((ct, val));
                }
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&target[i..]);
    for &(cp, vp) in &piv[j..] {
        let neg = factor.checked_mul(vp)?.checked_neg()?;
        if !neg.is_zero() {
            out.push((cp, neg));
        }
    }
    Some(out)
}

fn compute_sparse_rational_rref(
    sys: &IntEqSubsystem,
    budget: Budget,
) -> Option<(Vec<SparseRatRow>, Vec<Rat128>)> {
    let (nrows, ncols) = (sys.rows.len(), sys.local_to_col.len());
    let mut rows: Vec<SparseRatRow> = Vec::with_capacity(nrows);
    let mut rhs: Vec<Rat128> = Vec::with_capacity(nrows);
    for eq in &sys.rows {
        let mut r: SparseRatRow = eq
            .terms
            .iter()
            .filter_map(|&(c, a)| sys.col_to_local[c].map(|lc| (lc, Rat128::from_i128(a))))
            .collect();
        r.sort_unstable_by_key(|&(lc, _)| lc);
        rows.push(r);
        rhs.push(Rat128::from_i128(eq.rhs));
    }

    let (mut work, mut piv_row) = (0usize, 0usize);
    for col in 0..ncols {
        if piv_row >= nrows {
            break;
        }
        if work > MAX_RAT_WORK || budget.is_time_exceeded() {
            return None;
        }
        let best = rows
            .iter()
            .enumerate()
            .skip(piv_row)
            .filter_map(|(r, row)| {
                row.binary_search_by_key(&col, |&(c, _)| c)
                    .ok()
                    .map(|pos| (r, row.len(), row[pos].1))
            })
            .min_by_key(|&(_, len, _)| len);
        let Some((found, _, piv_val)) = best else {
            continue;
        };
        rows.swap(found, piv_row);
        rhs.swap(found, piv_row);
        if piv_val != Rat128::ONE {
            for &mut (_, ref mut v) in &mut rows[piv_row] {
                *v = v.checked_div(piv_val)?;
            }
            rhs[piv_row] = rhs[piv_row].checked_div(piv_val)?;
        }
        let (piv_vec, piv_rhs) = (rows[piv_row].clone(), rhs[piv_row]);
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

fn run_rational_subsys(
    st: &mut PresolveState<'_>,
    sys: &mut IntEqSubsystem,
    budget: Budget,
) -> PassResult {
    let Some((rows, rhs)) = compute_sparse_rational_rref(sys, budget) else {
        return PassResult::Unchanged;
    };
    let (mut changed, mut added_eqs) = (false, 0usize);
    for (row, &b) in rows.iter().zip(&rhs) {
        let step = if row.is_empty() {
            if b.is_zero() {
                PassResult::Unchanged
            } else {
                PassResult::Infeasible
            }
        } else if row.len() == 1 {
            let Some(val) = b.checked_div(row[0].1) else {
                continue;
            };
            if val.den() != 1 {
                return PassResult::Infeasible;
            }
            tighten_int_var_range(
                st,
                sys.local_to_col[row[0].0],
                Some(val.num()),
                Some(val.num()),
                "presolve_int_div_rref_fix",
            )
        } else {
            analyze_rational_rref_row(
                st,
                row,
                b,
                &sys.local_to_col,
                &mut sys.existing_short,
                &mut added_eqs,
            )
        };
        if !step.fold(&mut changed) {
            return PassResult::Infeasible;
        }
    }
    PassResult::from_bool(changed)
}

fn analyze_rational_rref_row(
    st: &mut PresolveState<'_>,
    row: &SparseRatRow,
    b: Rat128,
    local_to_col: &[usize],
    existing_short: &mut BTreeSet<(Vec<(usize, i128)>, i128)>,
    added_eqs: &mut usize,
) -> PassResult {
    let mut d = b.den();
    for &(_, v) in row {
        let Some(next_d) = lcm_i128(d, v.den()) else {
            return PassResult::Unchanged;
        };
        d = next_d;
    }
    let mut cleared = Vec::with_capacity(row.len());
    for &(lc, v) in row {
        let Some(c) = (d / v.den()).checked_mul(v.num()) else {
            return PassResult::Unchanged;
        };
        cleared.push((local_to_col[lc], c));
    }
    let Some(rhs_i) = (d / b.den()).checked_mul(b.num()) else {
        return PassResult::Unchanged;
    };

    let mut changed = false;
    let first_step = if d > 1 {
        apply_fractional_mod_deduction(st, &cleared, rhs_i, d, existing_short, added_eqs)
    } else if cleared.len() == 2 && *added_eqs < MAX_NEW_EQ_ROWS {
        try_add_exact_eq_row(st, &cleared, rhs_i, existing_short, added_eqs)
    } else {
        PassResult::Unchanged
    };
    if !first_step.fold(&mut changed) {
        return PassResult::Infeasible;
    }
    if cleared.len() <= 32 && !apply_single_var_congruences(st, &cleared, rhs_i).fold(&mut changed)
    {
        return PassResult::Infeasible;
    }
    PassResult::from_bool(changed)
}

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
        .filter(|&(_, c)| c % denom != 0)
        .collect();
    if frac.is_empty() {
        return if rhs_i % denom != 0 {
            PassResult::Infeasible
        } else {
            PassResult::Unchanged
        };
    }
    let frac_gcd = frac.iter().fold(0_i128, |acc, &(_, c)| gcd_i128(acc, c));
    let common = gcd_i128(frac_gcd, denom);
    if rhs_i % common != 0 {
        return PassResult::Infeasible;
    }
    let modulus = denom / common;
    let Some(inv) = mod_inv_i128(frac_gcd / common, modulus) else {
        return PassResult::Unchanged;
    };
    let rem = mul_mod_i128(rhs_i / common, inv, modulus);
    let reduced_terms: Vec<(usize, i128)> =
        frac.iter().map(|&(col, c)| (col, c / frac_gcd)).collect();
    if reduced_terms.len() == 1 {
        return tighten_var_congruence(
            st,
            reduced_terms[0].0,
            reduced_terms[0].1,
            rem,
            modulus,
            "presolve_int_div_rref_cong",
        );
    }

    let (mut e_min, mut e_max) = (0_i128, 0_i128);
    for &(col, w) in &reduced_terms {
        let (Some(l), Some(u)) = (exact_i128(st.lb[col]), exact_i128(st.ub[col])) else {
            return PassResult::Unchanged;
        };
        let (Some(a), Some(b)) = (w.checked_mul(l), w.checked_mul(u)) else {
            return PassResult::Unchanged;
        };
        let (Some(mn), Some(mx)) = (e_min.checked_add(a.min(b)), e_max.checked_add(a.max(b)))
        else {
            return PassResult::Unchanged;
        };
        e_min = mn;
        e_max = mx;
    }
    let (Some(lo), Some(hi)) = (
        e_min.checked_add((rem - e_min.rem_euclid(modulus)).rem_euclid(modulus)),
        e_max.checked_sub((e_max.rem_euclid(modulus) - rem).rem_euclid(modulus)),
    ) else {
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
        || !existing_short.insert((canon_terms.clone(), canon_rhs))
    {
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
        assert_eq!(
            presolve_mip(&inf_prob, None).status,
            PresolveStatus::Infeasible
        );

        let ok_prob = MipProblem::new(
            "gcd_div".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![int_var("x0", 0.0, 10.0, 1.0), int_var("x1", 0.0, 10.0, 1.0)],
            vec![eq_row("e0", vec![0, 1], vec![6.0, 9.0], 12.0)],
        );
        let dbg = DebugSolution::new(vec![2.0, 0.0], 1e-6);
        if let Ok(mut st) = PresolveState::init(&ok_prob, Some(&dbg)) {
            assert_eq!(
                run_integer_div_presolve(&mut st, Budget::unbounded(), false),
                PassResult::Changed
            );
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
        if let Ok(mut st) = PresolveState::init(&mod3_prob, None) {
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
        if let Ok(mut st) = PresolveState::init(&rat_prob, None) {
            assert_eq!(
                run_integer_div_presolve(&mut st, Budget::unbounded(), true),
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
        assert_ne!(
            presolve_mip(&near_prob, Some(&dbg)).status,
            PresolveStatus::Infeasible
        );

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
        if let Ok(mut st) = PresolveState::init(&tiny_pert, None) {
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
        if let Ok(mut st) = PresolveState::init(&prob, Some(&dbg)) {
            assert_eq!(
                run_integer_div_presolve(&mut st, Budget::unbounded(), true),
                PassResult::Changed
            );
            assert!(
                st.active_rows.len() > 2,
                "expected derived exact 2-var equality row"
            );
        }
    }
}
