//! Exact equality-row substitutions: 2-var equalities and singleton equality/inequality columns.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::exact_sum::ExactExpansion;
use crate::presolve::state::{PassResult, PresolveState};
use crate::presolve::{BOUND_TOL, INT_ROUND_TOL, LinearSub, MAX_FINITE_BOUND, PostsolveOp};
use crate::problem::VarType;
use std::collections::BTreeSet;

/// Pass E1: Substitutes variables out of 2-unfixed-variable equality rows `a_1 x_1 + a_2 x_2 = b`
/// when integrality and numerical conditioning are preserved exactly.
pub(super) fn substitute_two_var_equalities(
    st: &mut PresolveState<'_>,
    budget: Budget,
) -> PassResult {
    let m = st.active_rows.len();
    let mut first_row = None;
    for i in 0..m {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return PassResult::Unchanged;
        }
        if !st.is_eq_row(i, 1e-11) || st.row_cols[i].len() < 2 {
            continue;
        }
        let mut unfixed = 0usize;
        for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
            if a.abs() > 1e-13 && !st.substituted[j] && !st.is_fixed(j) {
                unfixed += 1;
                if unfixed > 2 {
                    break;
                }
            }
        }
        if unfixed == 2 {
            first_row = Some(i);
            break;
        }
    }
    let Some(start_row) = first_row else {
        return PassResult::Unchanged;
    };

    let Some(mut col_rows) = st.build_col_incidence_budgeted(usize::MAX, 1e-13, budget) else {
        return PassResult::Unchanged;
    };
    let mut changed = false;

    for i in start_row..m {
        if i.is_multiple_of(2048) && budget.is_time_exceeded() {
            break;
        }
        if !st.is_eq_row(i, 1e-11) {
            continue;
        }
        let Some((elim, target, alpha, beta)) = select_two_var_sub(st, i, &col_rows) else {
            continue;
        };
        if !transfer_two_var_bounds(st, elim, target, alpha, beta) {
            return PassResult::Infeasible;
        }
        apply_two_var_substitution(st, i, (elim, target, alpha, beta), &mut col_rows);
        changed = true;
    }

    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

fn select_two_var_sub(
    st: &PresolveState<'_>,
    i: usize,
    col_rows: &[Vec<usize>],
) -> Option<(usize, usize, f64, f64)> {
    let mut unfixed: [(usize, f64); 2] = [(0, 0.0); 2];
    let mut unfixed_cnt = 0usize;
    let mut shift = 0.0_f64;

    for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
        if a.abs() <= 1e-13 || st.substituted[j] {
            continue;
        }
        if st.is_fixed(j) {
            shift += a * f64::midpoint(st.lb[j], st.ub[j]);
        } else if unfixed_cnt < 2 {
            unfixed[unfixed_cnt] = (j, a);
            unfixed_cnt += 1;
        } else {
            return None;
        }
    }
    if unfixed_cnt != 2 {
        return None;
    }

    let (v0, a0) = unfixed[0];
    let (v1, a1) = unfixed[1];
    if v0 == v1 || a0.abs() < 1e-6 || a1.abs() < 1e-6 {
        return None;
    }
    let b_eff = f64::midpoint(st.row_lhs[i], st.row_rhs[i]) - shift;
    let is_int0 = matches!(st.var_types[v0], VarType::Binary | VarType::Integer);
    let is_int1 = matches!(st.var_types[v1], VarType::Binary | VarType::Integer);

    let first_is_v0 =
        (!is_int0 && is_int1) || (is_int0 == is_int1 && col_rows[v0].len() <= col_rows[v1].len());
    let candidates = if first_is_v0 {
        [
            (v0, a0, v1, a1, is_int0, is_int1),
            (v1, a1, v0, a0, is_int1, is_int0),
        ]
    } else {
        [
            (v1, a1, v0, a0, is_int1, is_int0),
            (v0, a0, v1, a1, is_int0, is_int1),
        ]
    };

    for (elim, a_e, target, a_t, elim_int, target_int) in candidates {
        if col_rows[elim].len() > 1_024 {
            continue;
        }
        let raw_alpha = -a_t / a_e;
        let raw_beta = b_eff / a_e;
        if !raw_alpha.is_finite()
            || !raw_beta.is_finite()
            || raw_alpha.abs() < 1e-4
            || raw_alpha.abs() > 1e4
            || raw_beta.abs() > 1e12
        {
            continue;
        }
        if elim_int {
            if !target_int {
                continue;
            }
            let ra = raw_alpha.round();
            let rb = raw_beta.round();
            if (raw_alpha - ra).abs() > 1e-9 || (raw_beta - rb).abs() > 1e-9 {
                continue;
            }
            return Some((elim, target, ra, rb));
        }
        return Some((elim, target, raw_alpha, raw_beta));
    }
    None
}

fn transfer_two_var_bounds(
    st: &mut PresolveState<'_>,
    elim: usize,
    target: usize,
    alpha: f64,
    beta: f64,
) -> bool {
    let (mut new_l, mut new_u) = (st.lb[target], st.ub[target]);
    if alpha > 0.0 {
        if st.lb[elim].is_finite() {
            new_l = new_l.max((st.lb[elim] - beta) / alpha);
        }
        if st.ub[elim].is_finite() {
            new_u = new_u.min((st.ub[elim] - beta) / alpha);
        }
    } else {
        if st.ub[elim].is_finite() {
            new_l = new_l.max((st.ub[elim] - beta) / alpha);
        }
        if st.lb[elim].is_finite() {
            new_u = new_u.min((st.lb[elim] - beta) / alpha);
        }
    }
    if matches!(st.var_types[target], VarType::Binary | VarType::Integer) {
        if new_l.is_finite() && new_l > st.lb[target] + BOUND_TOL {
            new_l = (new_l - INT_ROUND_TOL).ceil();
        }
        if new_u.is_finite() && new_u < st.ub[target] - BOUND_TOL {
            new_u = (new_u + INT_ROUND_TOL).floor();
        }
    }
    if new_l > new_u + BOUND_TOL {
        return false;
    }
    if new_l > st.lb[target] + BOUND_TOL || new_u < st.ub[target] - BOUND_TOL {
        if let Some(dbg) = st.debug_sol.as_ref() {
            dbg.check_var_bound(ColIdx(target as u32), new_l, new_u, "presolve_two_var_sub");
        }
        st.lb[target] = new_l;
        st.ub[target] = new_u;
        st.stats.bounds_tightened += 1;
    }
    true
}

fn apply_two_var_substitution(
    st: &mut PresolveState<'_>,
    row_idx: usize,
    sub: (usize, usize, f64, f64),
    col_rows: &mut [Vec<usize>],
) {
    let (elim, target, alpha, beta) = sub;
    st.obj_offset += st.work_obj[elim] * beta;
    st.work_obj[target] += st.work_obj[elim] * alpha;
    st.work_obj[elim] = 0.0;

    st.active_rows[row_idx] = false;
    st.substituted[elim] = true;
    st.postsolve_ops.push(PostsolveOp::Linear(LinearSub {
        elim_orig: elim,
        offset: beta,
        terms: vec![(target, alpha)],
    }));
    st.stats.rows_removed += 1;
    st.stats.vars_substituted += 1;

    st.substitute_col_in_rows(row_idx, elim, beta, &[(target, alpha)], col_rows, None);
}

/// Pass E2: Folds singleton continuous (or exact-integer) slack columns in equality rows into row bounds.
pub(super) fn eliminate_singleton_eq_cols(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    let m = st.active_rows.len();
    let has_eq = (0..m).any(|i| st.is_eq_row(i, 1e-11) && st.row_cols[i].len() >= 2);
    if !has_eq {
        return false;
    }

    let mut col_deg = vec![0u8; st.num_vars()];
    for i in 0..m {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return false;
        }
        if !st.active_rows[i] {
            continue;
        }
        for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
            if a.abs() > 1e-13 && !st.substituted[j] {
                col_deg[j] = col_deg[j].saturating_add(1).min(2);
            }
        }
    }

    let mut changed = false;
    for i in 0..m {
        if i.is_multiple_of(2048) && budget.is_time_exceeded() {
            break;
        }
        if !st.is_eq_row(i, 1e-11) || st.row_cols[i].len() < 2 {
            continue;
        }
        let rhs_b = f64::midpoint(st.row_lhs[i], st.row_rhs[i]);
        let Some(piv_pos) = select_singleton_pivot(st, i, rhs_b, &col_deg) else {
            continue;
        };
        if fold_singleton_pivot(st, i, piv_pos, rhs_b) {
            changed = true;
        }
    }
    changed
}

fn select_singleton_pivot(
    st: &PresolveState<'_>,
    i: usize,
    rhs_b: f64,
    col_deg: &[u8],
) -> Option<usize> {
    let mut row_max_abs = 0.0_f64;
    let mut row_min_abs = f64::INFINITY;
    let mut row_has_non_int = false;
    for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
        if !st.substituted[j] {
            let abs_a = a.abs();
            row_max_abs = row_max_abs.max(abs_a);
            if abs_a > 1e-13 {
                row_min_abs = row_min_abs.min(abs_a);
                if !matches!(st.var_types[j], VarType::Binary | VarType::Integer) {
                    row_has_non_int = true;
                }
            }
        }
    }
    if row_max_abs <= 1e-12 {
        return None;
    }

    let mut best_pos: Option<(u8, f64, usize)> = None;
    let mut failed_int_abs: BTreeSet<u64> = BTreeSet::new();
    for (pos, (&j, &a_j)) in st.row_cols[i].iter().zip(st.row_vals[i].iter()).enumerate() {
        if st.substituted[j] || col_deg[j] != 1 || st.is_fixed(j) {
            continue;
        }
        let abs_j = a_j.abs();
        if abs_j < 1e-6 || abs_j < 1e-6 * row_max_abs {
            continue;
        }
        let obj_scale = st.work_obj[j] / a_j;
        if !obj_scale.is_finite() || obj_scale.abs() > 1e6 {
            continue;
        }
        let is_cont = st.var_types[j] == VarType::Continuous;
        let is_free = !st.lb[j].is_finite() && !st.ub[j].is_finite();
        let priority = if is_cont && is_free {
            0
        } else if is_cont {
            1
        } else {
            2
        };
        let better =
            best_pos.is_none_or(|(bp, ba, _)| priority < bp || (priority == bp && abs_j > ba));
        if !better {
            continue;
        }
        if !is_cont
            && !is_exact_int_singleton_pivot(
                st,
                i,
                pos,
                a_j,
                rhs_b,
                (row_has_non_int, row_min_abs),
                &mut failed_int_abs,
            )
        {
            continue;
        }
        best_pos = Some((priority, abs_j, pos));
    }
    best_pos.map(|(_, _, pos)| pos)
}

fn is_exact_int_singleton_pivot(
    st: &PresolveState<'_>,
    i: usize,
    pos: usize,
    a_j: f64,
    rhs_b: f64,
    row_info: (bool, f64),
    failed_int_abs: &mut BTreeSet<u64>,
) -> bool {
    let (row_has_non_int, row_min_abs) = row_info;
    let abs_j = a_j.abs();
    if row_has_non_int {
        return false;
    }
    let abs_bits = abs_j.to_bits();
    if failed_int_abs.contains(&abs_bits) {
        return false;
    }
    if row_min_abs < abs_j {
        let min_ratio = row_min_abs / abs_j;
        if (min_ratio - min_ratio.round()).abs() > 1e-9 {
            failed_int_abs.insert(abs_bits);
            return false;
        }
    }
    let b_div = rhs_b / a_j;
    if (b_div - b_div.round()).abs() > 1e-9 {
        failed_int_abs.insert(abs_bits);
        return false;
    }
    for (p2, (&k, &a_k)) in st.row_cols[i].iter().zip(st.row_vals[i].iter()).enumerate() {
        if p2 == pos || a_k.abs() <= 1e-13 || st.substituted[k] {
            continue;
        }
        let k_is_int = matches!(st.var_types[k], VarType::Binary | VarType::Integer);
        let ratio = a_k / a_j;
        if !k_is_int || (ratio - ratio.round()).abs() > 1e-9 {
            failed_int_abs.insert(abs_bits);
            return false;
        }
    }
    true
}

fn fold_singleton_pivot(st: &mut PresolveState<'_>, i: usize, piv_pos: usize, rhs_b: f64) -> bool {
    let elim = st.row_cols[i][piv_pos];
    let a_j = st.row_vals[i][piv_pos];
    let bound_shift = |b: f64, inf_val: f64| {
        if b.is_finite() {
            rhs_b - a_j * b
        } else {
            inf_val
        }
    };
    let (new_lhs, new_rhs) = if a_j > 0.0 {
        (
            bound_shift(st.ub[elim], f64::NEG_INFINITY),
            bound_shift(st.lb[elim], f64::INFINITY),
        )
    } else {
        (
            bound_shift(st.lb[elim], f64::NEG_INFINITY),
            bound_shift(st.ub[elim], f64::INFINITY),
        )
    };
    if (new_lhs.is_finite() && new_lhs.abs() > MAX_FINITE_BOUND)
        || (new_rhs.is_finite() && new_rhs.abs() > MAX_FINITE_BOUND)
    {
        return false;
    }

    st.row_cols[i].swap_remove(piv_pos);
    st.row_vals[i].swap_remove(piv_pos);

    let obj_scale = st.work_obj[elim] / a_j;
    if obj_scale != 0.0 {
        st.obj_offset += obj_scale * rhs_b;
    }
    let mut sub_terms = Vec::with_capacity(st.row_cols[i].len());
    for (&k, &a_k) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
        if a_k.abs() <= 1e-13 || st.substituted[k] {
            continue;
        }
        if obj_scale != 0.0 {
            st.work_obj[k] -= obj_scale * a_k;
        }
        sub_terms.push((k, -a_k / a_j));
    }
    st.work_obj[elim] = 0.0;
    st.substituted[elim] = true;
    st.postsolve_ops.push(PostsolveOp::Linear(LinearSub {
        elim_orig: elim,
        offset: rhs_b / a_j,
        terms: sub_terms,
    }));
    st.stats.vars_substituted += 1;

    st.row_lhs[i] = new_lhs;
    st.row_rhs[i] = new_rhs;
    if !new_lhs.is_finite() && !new_rhs.is_finite() {
        st.active_rows[i] = false;
        st.stats.rows_removed += 1;
    } else {
        st.check_row_paranoia(i, "presolve_singleton_col_le", "presolve_singleton_col_ge");
    }
    true
}

pub(super) fn is_exact_int_row_pivot(
    st: &PresolveState<'_>,
    i: usize,
    piv_pos: usize,
    a_j: f64,
    rhs_b: f64,
) -> bool {
    if !a_j.is_finite() || a_j == 0.0 || !rhs_b.is_finite() {
        return false;
    }
    let mut rhs_exp = ExactExpansion::new();
    rhs_exp.add(rhs_b);
    let mut rhs_scale = rhs_b.abs().max(a_j.abs());
    for (p, (&k, &a_k)) in st.row_cols[i].iter().zip(st.row_vals[i].iter()).enumerate() {
        if p == piv_pos || a_k == 0.0 || st.substituted[k] {
            continue;
        }
        if st.is_fixed(k) {
            let fv = st.fixed_val(k);
            rhs_exp.add_prod(-a_k, fv);
            rhs_scale = rhs_scale.max((a_k * fv).abs());
            continue;
        }
        if !matches!(st.var_types[k], VarType::Binary | VarType::Integer) {
            return false;
        }
        let ratio = a_k / a_j;
        let q = ratio.round();
        if !q.is_finite() || q == 0.0 || q.abs() > 1e12 {
            return false;
        }
        let res = q.mul_add(-a_j, a_k).abs();
        if res > 4.0 * f64::EPSILON * a_k.abs() || res > 1e-12 {
            return false;
        }
        if res > 0.0 {
            let max_x = st.lb[k].abs().max(st.ub[k].abs());
            if !max_x.is_finite() || res * max_x > 1e-12 * a_j.abs() {
                return false;
            }
        }
    }
    let Some(rhs_eff) = rhs_exp.approx_f64() else {
        return false;
    };
    let q_b = (rhs_eff / a_j).round();
    if !q_b.is_finite() || q_b.abs() > 1e12 {
        return false;
    }
    rhs_exp.add_prod(-q_b, a_j);
    let Some(rem) = rhs_exp.approx_f64() else {
        return false;
    };
    rem.abs() <= 4.0 * f64::EPSILON * rhs_scale && rem.abs() <= 1e-12
}
