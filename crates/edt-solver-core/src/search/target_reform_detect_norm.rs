//! Exact rational normalization, target-row matching, and aggregate certificate selection.

use crate::problem::{ConstraintRow, MipProblem, RowSense, VarType, Variable};
use crate::reformulate::lattice::to_min_val;
use crate::reformulate::rational::Rat128;
use crate::search::target_reform_detect::{
    AggregateCert, AggregateCertRow, LocalLeRow, MAX_BLOCK_VARS, TargetDir,
};
use std::collections::{BTreeMap, BTreeSet};

const MAX_NORM_DEN: i128 = 1_000_000;

pub type NormalizedRangedRow = (Vec<(usize, i64)>, Option<i64>, Option<i64>);

#[inline]
#[must_use]
pub fn is_exact_one(v: f64) -> bool {
    v.is_finite() && (v - 1.0).abs() == 0.0
}

#[inline]
#[must_use]
pub fn is_binary_domain_01(var: &Variable) -> bool {
    matches!(var.var_type, VarType::Binary | VarType::Integer)
        && (var.lb == 0.0 || is_exact_one(var.lb))
        && (var.ub == 0.0 || is_exact_one(var.ub))
        && var.lb <= var.ub
}

#[inline]
#[must_use]
pub fn is_integer_col(var: &Variable) -> bool {
    matches!(var.var_type, VarType::Binary | VarType::Integer)
}

#[must_use]
pub fn row_has_no_dup_cols(row: &ConstraintRow, num_vars: usize) -> bool {
    if row.cols.len() != row.vals.len() || row.cols.is_empty() {
        return false;
    }
    let mut seen = BTreeSet::new();
    for (&col, &val) in row.cols.iter().zip(row.vals.iter()) {
        let idx = col.as_usize();
        if idx >= num_vars || !val.is_finite() || !seen.insert(idx) {
            return false;
        }
    }
    true
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn lcm_u128(a: u128, b: u128) -> Option<u128> {
    if a == 0 || b == 0 {
        return Some(0);
    }
    let g = gcd_u128(a, b);
    (a / g).checked_mul(b)
}

fn checked_binom(n: u128, k: u128) -> Option<u128> {
    if k > n {
        return Some(0);
    }
    let k = k.min(n - k);
    let mut res = 1_u128;
    for i in 1..=k {
        res = res.checked_mul(n - k + i)? / i;
    }
    Some(res)
}

fn div_floor_i64(num: i64, den: i64) -> Option<i64> {
    if den <= 0 {
        return None;
    }
    let (n, d) = (i128::from(num), i128::from(den));
    let q = if n >= 0 { n / d } else { (n - d + 1) / d };
    i64::try_from(q).ok()
}

fn div_ceil_i64(num: i64, den: i64) -> Option<i64> {
    if den <= 0 {
        return None;
    }
    let (n, d) = (i128::from(num), i128::from(den));
    let q = if n >= 0 { (n + d - 1) / d } else { n / d };
    i64::try_from(q).ok()
}

fn update_lcm(lcm_den: &mut u128, r: Rat128) -> Option<()> {
    let den = u128::try_from(r.den()).ok()?;
    let next = lcm_u128(*lcm_den, den)?;
    if next > u128::try_from(MAX_NORM_DEN).ok()? {
        return None;
    }
    *lcm_den = next;
    Some(())
}

/// Normalizes `sign * (sum_j vals[j] * x_{cols[j]}) <= sign * bound` to exact integer `i64` form.
#[must_use]
pub fn normalize_row_side_to_int_le(
    row: &ConstraintRow,
    num_vars: usize,
    bound: f64,
    sign: i8,
) -> Option<(Vec<(usize, i64)>, i64)> {
    if !bound.is_finite() || (sign != 1 && sign != -1) || !row_has_no_dup_cols(row, num_vars) {
        return None;
    }
    let sign_r = Rat128::from_i64(i64::from(sign));
    let mut rats: Vec<(usize, Rat128)> = Vec::with_capacity(row.cols.len());
    let mut lcm_den = 1_u128;

    for (&col, &val) in row.cols.iter().zip(row.vals.iter()) {
        if val == 0.0 {
            continue;
        }
        let r = Rat128::from_f64_exact(val)?.checked_mul(sign_r)?;
        update_lcm(&mut lcm_den, r)?;
        rats.push((col.as_usize(), r));
    }
    if rats.is_empty() {
        return None;
    }
    let rhs_r = Rat128::from_f64_exact(bound)?.checked_mul(sign_r)?;
    update_lcm(&mut lcm_den, rhs_r)?;
    let lcm_i = i128::try_from(lcm_den).ok()?;

    let mut scaled_terms: Vec<(usize, i128)> = Vec::with_capacity(rats.len());
    let mut g = 0_u128;
    for (col, r) in rats {
        let v = r.num().checked_mul(lcm_i / r.den())?;
        g = gcd_u128(g, v.unsigned_abs());
        scaled_terms.push((col, v));
    }
    let scaled_rhs = rhs_r.num().checked_mul(lcm_i / rhs_r.den())?;
    g = gcd_u128(g, scaled_rhs.unsigned_abs());
    let g_i = i128::try_from(g.max(1)).ok()?;

    let mut out = Vec::with_capacity(scaled_terms.len());
    for (col, v) in scaled_terms {
        out.push((col, i64::try_from(v / g_i).ok()?));
    }
    out.sort_unstable_by_key(|&(col, _)| col);
    Some((out, i64::try_from(scaled_rhs / g_i).ok()?))
}

/// Normalizes a `ConstraintRow` to exact integer `lhs <= sum a_j x_j <= rhs`.
#[must_use]
pub fn normalize_row_to_int_ranged(
    row: &ConstraintRow,
    num_vars: usize,
) -> Option<NormalizedRangedRow> {
    if row.sense == RowSense::Free || !row_has_no_dup_cols(row, num_vars) {
        return None;
    }
    let has_lhs = matches!(row.sense, RowSense::Ge | RowSense::Eq)
        || (row.sense == RowSense::Le && row.lhs.is_finite());
    let has_rhs = matches!(row.sense, RowSense::Le | RowSense::Eq)
        || (row.sense == RowSense::Ge && row.rhs.is_finite());
    if !has_lhs && !has_rhs {
        return None;
    }
    let mut rats: Vec<(usize, Rat128)> = Vec::with_capacity(row.cols.len());
    let mut lcm_den = 1_u128;
    for (&col, &val) in row.cols.iter().zip(row.vals.iter()) {
        if val == 0.0 {
            continue;
        }
        let r = Rat128::from_f64_exact(val)?;
        update_lcm(&mut lcm_den, r)?;
        rats.push((col.as_usize(), r));
    }
    if rats.is_empty() {
        return None;
    }
    let lhs_r = if has_lhs {
        let r = Rat128::from_f64_exact(row.lhs)?;
        update_lcm(&mut lcm_den, r)?;
        Some(r)
    } else {
        None
    };
    let rhs_r = if has_rhs {
        let r = Rat128::from_f64_exact(row.rhs)?;
        update_lcm(&mut lcm_den, r)?;
        Some(r)
    } else {
        None
    };
    let lcm_i = i128::try_from(lcm_den).ok()?;
    let mut scaled: Vec<(usize, i128)> = Vec::with_capacity(rats.len());
    let mut g = 0_u128;
    for (col, r) in rats {
        let v = r.num().checked_mul(lcm_i / r.den())?;
        g = gcd_u128(g, v.unsigned_abs());
        scaled.push((col, v));
    }
    let scale_opt = |opt: Option<Rat128>, g_ref: &mut u128| -> Option<Option<i128>> {
        match opt {
            Some(r) => {
                let v = r.num().checked_mul(lcm_i / r.den())?;
                *g_ref = gcd_u128(*g_ref, v.unsigned_abs());
                Some(Some(v))
            }
            None => Some(None),
        }
    };
    let s_lhs = scale_opt(lhs_r, &mut g)?;
    let s_rhs = scale_opt(rhs_r, &mut g)?;
    let g_i = i128::try_from(g.max(1)).ok()?;
    let mut out = Vec::with_capacity(scaled.len());
    for (col, v) in scaled {
        out.push((col, i64::try_from(v / g_i).ok()?));
    }
    out.sort_unstable_by_key(|&(col, _)| col);
    let out_lhs = s_lhs.map(|v| i64::try_from(v / g_i)).transpose().ok()?;
    let out_rhs = s_rhs.map(|v| i64::try_from(v / g_i)).transpose().ok()?;
    Some((out, out_lhs, out_rhs))
}

/// Checks if `row` proves a common-target link between `target_col` and a binary block.
#[must_use]
pub fn match_target_row(
    prob: &MipProblem,
    row: &ConstraintRow,
    target_col: usize,
    dir: TargetDir,
) -> Option<(Vec<usize>, bool)> {
    if row.sense == RowSense::Free
        || row.cols.len() < 3
        || row.cols.len() > MAX_BLOCK_VARS + 1
        || !row_has_no_dup_cols(row, prob.num_vars())
    {
        return None;
    }
    let t_coeff = row
        .cols
        .iter()
        .zip(row.vals.iter())
        .find(|&(c, _)| c.as_usize() == target_col)
        .and_then(|(_, &v)| (v != 0.0).then(|| Rat128::from_f64_exact(v)).flatten())?;
    let neg_t_coeff = t_coeff.checked_neg()?;

    let mut block_cols = Vec::with_capacity(row.cols.len() - 1);
    for (&col, &val) in row.cols.iter().zip(row.vals.iter()) {
        let idx = col.as_usize();
        if idx == target_col {
            continue;
        }
        if Rat128::from_f64_exact(val)? != neg_t_coeff || !is_binary_domain_01(&prob.vars[idx]) {
            return None;
        }
        block_cols.push(idx);
    }
    if !(2..=MAX_BLOCK_VARS).contains(&block_cols.len()) {
        return None;
    }

    let is_eq = row.sense == RowSense::Eq && row.lhs == 0.0 && row.rhs == 0.0;
    let valid_dir = match dir {
        TargetDir::MaxTarget => {
            is_eq
                || (t_coeff.is_positive() && row.sense == RowSense::Le && row.rhs == 0.0)
                || (t_coeff.is_negative() && row.sense == RowSense::Ge && row.lhs == 0.0)
        }
        TargetDir::MinTarget => {
            is_eq
                || (t_coeff.is_positive() && row.sense == RowSense::Ge && row.lhs == 0.0)
                || (t_coeff.is_negative() && row.sense == RowSense::Le && row.rhs == 0.0)
        }
    };
    if !valid_dir {
        return None;
    }
    block_cols.sort_unstable();
    Some((block_cols, is_eq))
}

/// Computes exact canonical minimization lower bound over all columns other than `target_col`.
#[must_use]
pub fn compute_exact_other_box_min(prob: &MipProblem, target_col: usize) -> Option<Rat128> {
    let mut sum = Rat128::ZERO;
    for (col_idx, var) in prob.vars.iter().enumerate() {
        if col_idx == target_col {
            continue;
        }
        let c_min = to_min_val(prob.obj_sense, var.obj);
        if c_min == 0.0 {
            continue;
        }
        let bound = if c_min > 0.0 { var.lb } else { var.ub };
        if !bound.is_finite() {
            return None;
        }
        let c_r = Rat128::from_f64_exact(c_min)?;
        let b_r = Rat128::from_f64_exact(bound)?;
        sum = sum.checked_add(c_r.checked_mul(b_r)?)?;
    }
    Some(sum)
}

#[must_use]
pub fn exact_int_lb(lb: f64) -> Option<i64> {
    if !lb.is_finite() {
        return None;
    }
    let r = Rat128::from_f64_exact(lb)?;
    let q = if r.num() >= 0 {
        r.num().checked_add(r.den() - 1)? / r.den()
    } else {
        r.num() / r.den()
    };
    i64::try_from(q).ok()
}

#[must_use]
pub fn exact_int_ub(ub: f64) -> Option<i64> {
    if !ub.is_finite() {
        return None;
    }
    let r = Rat128::from_f64_exact(ub)?;
    let q = if r.num() >= 0 {
        r.num() / r.den()
    } else {
        r.num().checked_sub(r.den() - 1)? / r.den()
    };
    i64::try_from(q).ok()
}

pub(super) fn row_le_sides(row: &ConstraintRow) -> Vec<(f64, i8)> {
    let mut sides = Vec::with_capacity(2);
    match row.sense {
        RowSense::Le | RowSense::Eq => {
            if row.rhs.is_finite() {
                sides.push((row.rhs, 1));
            }
            if row.lhs.is_finite() {
                sides.push((row.lhs, -1));
            }
        }
        RowSense::Ge => {
            if row.lhs.is_finite() {
                sides.push((row.lhs, -1));
            }
            if row.rhs.is_finite() {
                sides.push((row.rhs, 1));
            }
        }
        RowSense::Free => {}
    }
    sides
}

/// Evaluates whether a singleton constraint row forces binary variable `col` to `0` or `1`.
#[must_use]
pub fn singleton_row_fixes_binary(row: &ConstraintRow, col: usize, num_vars: usize) -> Option<u8> {
    if row.sense == RowSense::Free
        || row.cols.len() != 1
        || row.cols[0].as_usize() != col
        || !row_has_no_dup_cols(row, num_vars)
    {
        return None;
    }
    let mut forced_0 = false;
    let mut forced_1 = false;
    for (bound, sign) in row_le_sides(row) {
        let Some((terms, rhs)) = normalize_row_side_to_int_le(row, num_vars, bound, sign) else {
            continue;
        };
        if terms.len() != 1 {
            continue;
        }
        let a = terms[0].1;
        let ok0 = 0 <= rhs;
        let ok1 = a <= rhs;
        if ok0 && !ok1 {
            forced_0 = true;
        } else if !ok0 && ok1 {
            forced_1 = true;
        }
    }
    match (forced_0, forced_1) {
        (true, false) => Some(0),
        (false, true) => Some(1),
        _ => None,
    }
}

fn build_cert_from_rows(
    n_w: usize,
    dir: TargetDir,
    rows: Vec<AggregateCertRow>,
) -> Option<AggregateCert> {
    if rows.is_empty() || n_w == 0 {
        return None;
    }
    let mut col_sum = vec![0_i64; n_w];
    let mut rhs_sum = 0_i64;
    for row in &rows {
        if row.lambda <= 0 {
            return None;
        }
        rhs_sum = rhs_sum.checked_add(row.lambda.checked_mul(row.rhs)?)?;
        for &(local_idx, coeff) in &row.terms {
            if usize::from(local_idx) >= n_w || coeff <= 0 {
                return None;
            }
            let slot = &mut col_sum[usize::from(local_idx)];
            *slot = slot.checked_add(row.lambda.checked_mul(coeff)?)?;
        }
    }
    match dir {
        TargetDir::MaxTarget => {
            let alpha = *col_sum.iter().min()?;
            if alpha <= 0 {
                return None;
            }
            let exact_col_sum = col_sum.iter().all(|&s| s == alpha);
            let bound = div_floor_i64(rhs_sum, alpha)?;
            let slack = rhs_sum.checked_sub(alpha.checked_mul(bound)?)?;
            Some(AggregateCert {
                dir,
                rows,
                alpha,
                rhs_sum,
                exact_col_sum,
                bound,
                slack_at_bound: slack,
            })
        }
        TargetDir::MinTarget => {
            let alpha = *col_sum.iter().max()?;
            if alpha <= 0 || col_sum.iter().any(|&s| s < 0) {
                return None;
            }
            let exact_col_sum = col_sum.iter().all(|&s| s == alpha);
            let bound = div_ceil_i64(rhs_sum, alpha)?;
            let slack = alpha.checked_mul(bound)?.checked_sub(rhs_sum)?;
            Some(AggregateCert {
                dir,
                rows,
                alpha,
                rhs_sum,
                exact_col_sum,
                bound,
                slack_at_bound: slack,
            })
        }
    }
}

fn cert_rank_key(cert: &AggregateCert) -> (i64, i64, u8, u128, usize) {
    let bound_key = match cert.dir {
        TargetDir::MaxTarget => cert.bound,
        TargetDir::MinTarget => cert.bound.saturating_neg(),
    };
    let m = cert.rows.len() as u128;
    let s = u128::try_from(cert.slack_at_bound.max(0)).unwrap_or(u128::MAX);
    let slack_space = if cert.exact_col_sum {
        checked_binom(s.saturating_add(m.saturating_sub(1)), s).unwrap_or(u128::MAX)
    } else {
        checked_binom(s.saturating_add(m), s).unwrap_or(u128::MAX)
    };
    (
        bound_key,
        cert.slack_at_bound,
        u8::from(!cert.exact_col_sum),
        slack_space,
        cert.rows.len(),
    )
}

pub(super) fn select_aggregate_cert(
    n_w: usize,
    dir: TargetDir,
    local_le_rows: &[LocalLeRow],
) -> Option<AggregateCert> {
    let mut cand_rows: Vec<AggregateCertRow> = Vec::new();
    for r in local_le_rows {
        match dir {
            TargetDir::MaxTarget if r.terms.iter().all(|&(_, a)| a > 0) => {
                cand_rows.push(AggregateCertRow {
                    orig_row: r.orig_row,
                    le_sign: r.sign,
                    lambda: 1,
                    terms: r.terms.clone(),
                    rhs: r.rhs,
                });
            }
            TargetDir::MinTarget if r.terms.iter().all(|&(_, a)| a < 0) => {
                let pos_terms: Option<Vec<(u8, i64)>> = r
                    .terms
                    .iter()
                    .map(|&(k, a)| a.checked_neg().map(|pa| (k, pa)))
                    .collect();
                if let (Some(terms), Some(rhs)) = (pos_terms, r.rhs.checked_neg()) {
                    cand_rows.push(AggregateCertRow {
                        orig_row: r.orig_row,
                        le_sign: r.sign,
                        lambda: 1,
                        terms,
                        rhs,
                    });
                }
            }
            _ => {}
        }
    }
    if cand_rows.is_empty() {
        return None;
    }

    let mut groups: BTreeMap<(usize, i64, Vec<i64>), Vec<usize>> = BTreeMap::new();
    for (idx, cr) in cand_rows.iter().enumerate() {
        let mut coeffs: Vec<i64> = cr.terms.iter().map(|&(_, a)| a).collect();
        coeffs.sort_unstable();
        groups
            .entry((cr.terms.len(), cr.rhs, coeffs))
            .or_default()
            .push(idx);
    }

    let mut best: Option<AggregateCert> = None;
    let mut try_candidate = |indices: &[usize]| {
        let subset: Vec<AggregateCertRow> = indices.iter().map(|&i| cand_rows[i].clone()).collect();
        if let Some(cert) = build_cert_from_rows(n_w, dir, subset)
            && best
                .as_ref()
                .is_none_or(|prev| cert_rank_key(&cert) < cert_rank_key(prev))
        {
            best = Some(cert);
        }
    };

    let group_lists: Vec<Vec<usize>> = groups.into_values().collect();
    for list in &group_lists {
        try_candidate(list);
    }
    if group_lists.len() > 1 {
        let all_idx: Vec<usize> = (0..cand_rows.len()).collect();
        try_candidate(&all_idx);
        if group_lists.len() <= 8 {
            for i in 0..group_lists.len() {
                for j in (i + 1)..group_lists.len() {
                    let mut pair = Vec::with_capacity(group_lists[i].len() + group_lists[j].len());
                    pair.extend_from_slice(&group_lists[i]);
                    pair.extend_from_slice(&group_lists[j]);
                    try_candidate(&pair);
                }
            }
        }
    }
    best
}
