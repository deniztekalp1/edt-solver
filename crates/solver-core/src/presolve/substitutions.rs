//! Exact equality-row substitutions: 2-var equalities, singleton slack columns, and implied-free columns.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::state::{PassResult, PresolveState, compute_row_activity};
use crate::presolve::{BOUND_TOL, INT_ROUND_TOL, LinearSub, MAX_FINITE_BOUND};
use crate::problem::VarType;
use std::collections::BTreeSet;

/// Pass E1: Substitutes variables out of 2-unfixed-variable equality rows `a_1 x_1 + a_2 x_2 = b`
/// when integrality and numerical conditioning are preserved exactly.
pub(super) fn substitute_two_var_equalities(st: &mut PresolveState<'_>) -> PassResult {
    let m = st.active_rows.len();
    let has_eq = (0..m).any(|i| st.is_eq_row(i, 1e-11) && st.row_cols[i].len() >= 2);
    if !has_eq {
        return PassResult::Unchanged;
    }

    let mut col_rows = st.build_col_incidence(usize::MAX, 1e-13);
    let mut changed = false;

    for i in 0..m {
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
    let is_int0 = matches!(
        st.problem.vars[v0].var_type,
        VarType::Binary | VarType::Integer
    );
    let is_int1 = matches!(
        st.problem.vars[v1].var_type,
        VarType::Binary | VarType::Integer
    );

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
        if col_rows[elim].len() > 32 {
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
    if matches!(
        st.problem.vars[target].var_type,
        VarType::Binary | VarType::Integer
    ) {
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
        if let Some(dbg) = st.debug_sol {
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
    st.substitutions.push(LinearSub {
        elim_orig: elim,
        offset: beta,
        terms: vec![(target, alpha)],
    });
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
                if !matches!(
                    st.problem.vars[j].var_type,
                    VarType::Binary | VarType::Integer
                ) {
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
        let is_cont = st.problem.vars[j].var_type == VarType::Continuous;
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
        let k_is_int = matches!(
            st.problem.vars[k].var_type,
            VarType::Binary | VarType::Integer
        );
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
    st.substitutions.push(LinearSub {
        elim_orig: elim,
        offset: rhs_b / a_j,
        terms: sub_terms,
    });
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

const MAX_AGG_ROW_LEN: usize = 10;
const MAX_AGG_COL_DEG: usize = 6;

/// Pass E3: Aggregates implied-free continuous columns in small equality rows with bounded fill-in.
pub(super) fn substitute_implied_free_cols(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    let m = st.active_rows.len();
    let has_candidate_row = (0..m).any(|i| {
        st.is_eq_row(i, 1e-11)
            && (2..=MAX_AGG_ROW_LEN).contains(&st.row_cols[i].len())
            && st.row_cols[i].iter().any(|&j| {
                !st.substituted[j]
                    && st.problem.vars[j].var_type == VarType::Continuous
                    && !st.is_fixed(j)
            })
    });
    if !has_candidate_row {
        return false;
    }

    let mut col_rows = st.build_col_incidence(usize::MAX, 1e-13);
    let mut changed = false;

    for i in 0..m {
        if i.is_multiple_of(2048) && budget.is_time_exceeded() {
            break;
        }
        if !st.is_eq_row(i, 1e-11) || !(2..=MAX_AGG_ROW_LEN).contains(&st.row_cols[i].len()) {
            continue;
        }
        let rhs_b = f64::midpoint(st.row_lhs[i], st.row_rhs[i]);
        let Some(piv_pos) = select_implied_free_pivot(st, i, rhs_b, &col_rows) else {
            continue;
        };
        apply_implied_free_sub(st, i, piv_pos, rhs_b, &mut col_rows);
        changed = true;
    }
    changed
}

fn select_implied_free_pivot(
    st: &PresolveState<'_>,
    i: usize,
    rhs_b: f64,
    col_rows: &[Vec<usize>],
) -> Option<usize> {
    let row_len = st.row_cols[i].len();
    let mut row_max_abs = 0.0_f64;
    for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
        if st.substituted[j] {
            return None;
        }
        row_max_abs = row_max_abs.max(a.abs());
    }
    if row_max_abs <= 1e-12 {
        return None;
    }

    let act = compute_row_activity(&st.row_cols[i], &st.row_vals[i], &st.lb, &st.ub);
    let mut best_cand: Option<(usize, f64, usize)> = None;

    for (pos, (&j, &a_j)) in st.row_cols[i].iter().zip(st.row_vals[i].iter()).enumerate() {
        if st.problem.vars[j].var_type != VarType::Continuous
            || st.substituted[j]
            || st.is_fixed(j)
            || a_j.abs() < 1e-6
            || a_j.abs() < 1e-4 * row_max_abs
            || (st.work_obj[j] / a_j).abs() > 1e6
        {
            continue;
        }

        let col_deg = col_rows[j]
            .iter()
            .filter(|&&r| st.active_rows[r])
            .take(MAX_AGG_COL_DEG + 1)
            .count();
        if !(2..=MAX_AGG_COL_DEG).contains(&col_deg) {
            continue;
        }
        let fill_est = (row_len - 1) * (col_deg - 1);
        if fill_est > row_len + col_deg + 4 {
            continue;
        }

        let min_wo = act.min_without(a_j, st.lb[j], st.ub[j]);
        let max_wo = act.max_without(a_j, st.lb[j], st.ub[j]);
        let (imp_lb, imp_ub) = if a_j > 0.0 {
            (
                max_wo.map_or(f64::NEG_INFINITY, |mx| (rhs_b - mx) / a_j),
                min_wo.map_or(f64::INFINITY, |mn| (rhs_b - mn) / a_j),
            )
        } else {
            (
                min_wo.map_or(f64::NEG_INFINITY, |mn| (rhs_b - mn) / a_j),
                max_wo.map_or(f64::INFINITY, |mx| (rhs_b - mx) / a_j),
            )
        };
        let lb_ok = !st.lb[j].is_finite() || (imp_lb.is_finite() && imp_lb >= st.lb[j] - 1e-9);
        let ub_ok = !st.ub[j].is_finite() || (imp_ub.is_finite() && imp_ub <= st.ub[j] + 1e-9);
        if !lb_ok || !ub_ok {
            continue;
        }

        let cond_ok = col_rows[j].iter().all(|&r2| {
            if r2 == i || !st.active_rows[r2] {
                return true;
            }
            st.row_cols[r2]
                .iter()
                .position(|&c| c == j)
                .is_none_or(|p2| {
                    let mult = st.row_vals[r2][p2] / a_j;
                    mult.is_finite() && mult.abs() <= 1e4
                })
        });
        if !cond_ok {
            continue;
        }

        let better =
            best_cand.is_none_or(|(bf, ba, _)| fill_est < bf || (fill_est == bf && a_j.abs() > ba));
        if better {
            best_cand = Some((fill_est, a_j.abs(), pos));
        }
    }
    best_cand.map(|(_, _, pos)| pos)
}

fn apply_implied_free_sub(
    st: &mut PresolveState<'_>,
    i: usize,
    piv_pos: usize,
    rhs_b: f64,
    col_rows: &mut [Vec<usize>],
) {
    let elim = st.row_cols[i][piv_pos];
    let a_j = st.row_vals[i][piv_pos];
    let const_offset = rhs_b / a_j;

    let mut sub_terms = Vec::with_capacity(st.row_cols[i].len() - 1);
    for (p, (&k, &a_k)) in st.row_cols[i].iter().zip(st.row_vals[i].iter()).enumerate() {
        if p != piv_pos && a_k.abs() > 1e-13 {
            sub_terms.push((k, -a_k / a_j));
        }
    }

    let obj_e = st.work_obj[elim];
    if obj_e != 0.0 {
        st.obj_offset += obj_e * const_offset;
        for &(k, w_k) in &sub_terms {
            st.work_obj[k] += obj_e * w_k;
        }
        st.work_obj[elim] = 0.0;
    }

    st.active_rows[i] = false;
    st.substituted[elim] = true;
    st.stats.rows_removed += 1;
    st.stats.vars_substituted += 1;

    st.substitute_col_in_rows(
        i,
        elim,
        const_offset,
        &sub_terms,
        col_rows,
        Some(("presolve_implied_free_le", "presolve_implied_free_ge")),
    );

    st.substitutions.push(LinearSub {
        elim_orig: elim,
        offset: const_offset,
        terms: sub_terms,
    });
}
