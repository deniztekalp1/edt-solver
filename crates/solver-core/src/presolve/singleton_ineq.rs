//! Dual-valid singleton inequality column elimination (`HiGHS` Rules 7 & 18).

use crate::budget::Budget;
use crate::presolve::state::{PresolveState, RowActivity, compute_row_activity};
use crate::presolve::substitutions::is_exact_int_row_pivot;
use crate::presolve::{LinearSub, MAX_FINITE_BOUND, PostsolveOp};
use crate::problem::{ObjSense, VarType};

/// Pass E2b (dual-valid): Eliminates singleton columns in inequality/ranged rows when the
/// objective pushes them tightly against an implied-binding row side (`HiGHS` Rules 7 & 18).
pub(super) fn eliminate_singleton_ineq_cols(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    if st.debug_sol.is_some() {
        return false;
    }
    let m = st.active_rows.len();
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

    let obj_sign = match st.problem.obj_sense {
        ObjSense::Minimize => 1.0,
        ObjSense::Maximize => -1.0,
    };

    let mut changed = false;
    for i in 0..m {
        if i.is_multiple_of(2048) && budget.is_time_exceeded() {
            break;
        }
        if !st.active_rows[i] || st.is_eq_row(i, 1e-11) || st.row_cols[i].len() < 2 {
            continue;
        }
        if !st.row_lhs[i].is_finite() && !st.row_rhs[i].is_finite() {
            continue;
        }
        if try_eliminate_singleton_ineq_in_row(st, i, &col_deg, obj_sign) {
            changed = true;
        }
    }
    changed
}

fn try_eliminate_singleton_ineq_in_row(
    st: &mut PresolveState<'_>,
    i: usize,
    col_deg: &[u8],
    obj_sign: f64,
) -> bool {
    let mut row_max_abs = 0.0_f64;
    let mut has_singleton = false;
    for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
        if !st.substituted[j] {
            row_max_abs = row_max_abs.max(a.abs());
            if col_deg[j] == 1 && !st.is_fixed(j) && a.abs() >= 1e-6 {
                has_singleton = true;
            }
        }
    }
    if !has_singleton || row_max_abs <= 1e-12 {
        return false;
    }

    let act = compute_row_activity(&st.row_cols[i], &st.row_vals[i], &st.lb, &st.ub);
    for pos in 0..st.row_cols[i].len() {
        let j = st.row_cols[i][pos];
        let a_j = st.row_vals[i][pos];
        if st.substituted[j]
            || col_deg[j] != 1
            || st.is_fixed(j)
            || a_j.abs() < 1e-6
            || a_j.abs() < 1e-6 * row_max_abs
            || (st.work_obj[j] / a_j).abs() > 1e6
        {
            continue;
        }
        let c_min = obj_sign * st.work_obj[j];
        let chosen = if c_min <= 0.0 {
            check_ineq_direction(st, i, pos, act, true).or_else(|| {
                (c_min >= 0.0)
                    .then(|| check_ineq_direction(st, i, pos, act, false))
                    .flatten()
            })
        } else {
            check_ineq_direction(st, i, pos, act, false)
        };
        let Some((limit_rhs, new_lhs, new_rhs)) = chosen else {
            continue;
        };
        if (new_lhs.is_finite() && new_lhs.abs() > MAX_FINITE_BOUND)
            || (new_rhs.is_finite() && new_rhs.abs() > MAX_FINITE_BOUND)
        {
            continue;
        }
        if st.var_types[j] != VarType::Continuous
            && !is_exact_int_row_pivot(st, i, pos, a_j, limit_rhs)
        {
            continue;
        }

        apply_singleton_ineq_elim(st, i, pos, limit_rhs, (new_lhs, new_rhs));
        return true;
    }
    false
}

fn check_ineq_direction(
    st: &PresolveState<'_>,
    i: usize,
    pos: usize,
    act: RowActivity,
    push_up: bool,
) -> Option<(f64, f64, f64)> {
    let j = st.row_cols[i][pos];
    let a_j = st.row_vals[i][pos];
    if push_up {
        let (limit_rhs, imp_ub) = if a_j > 0.0 {
            let rhs = st.row_rhs[i];
            if !rhs.is_finite() {
                return None;
            }
            let mwo = act.min_without(a_j, st.lb[j], st.ub[j]);
            (rhs, mwo.map_or(f64::INFINITY, |mn| (rhs - mn) / a_j))
        } else {
            let lhs = st.row_lhs[i];
            if !lhs.is_finite() {
                return None;
            }
            let mwo = act.max_without(a_j, st.lb[j], st.ub[j]);
            (lhs, mwo.map_or(f64::INFINITY, |mx| (lhs - mx) / a_j))
        };
        if st.ub[j].is_finite() && (!imp_ub.is_finite() || imp_ub > st.ub[j] + 1e-9) {
            return None;
        }
        let (new_l, new_r) = if !st.lb[j].is_finite() {
            (f64::NEG_INFINITY, f64::INFINITY)
        } else if a_j > 0.0 {
            (f64::NEG_INFINITY, limit_rhs - a_j * st.lb[j])
        } else {
            (limit_rhs - a_j * st.lb[j], f64::INFINITY)
        };
        Some((limit_rhs, new_l, new_r))
    } else {
        let (limit_lhs, imp_lb) = if a_j > 0.0 {
            let lhs = st.row_lhs[i];
            if !lhs.is_finite() {
                return None;
            }
            let mwo = act.max_without(a_j, st.lb[j], st.ub[j]);
            (lhs, mwo.map_or(f64::NEG_INFINITY, |mx| (lhs - mx) / a_j))
        } else {
            let rhs = st.row_rhs[i];
            if !rhs.is_finite() {
                return None;
            }
            let mwo = act.min_without(a_j, st.lb[j], st.ub[j]);
            (rhs, mwo.map_or(f64::NEG_INFINITY, |mn| (rhs - mn) / a_j))
        };
        if st.lb[j].is_finite() && (!imp_lb.is_finite() || imp_lb < st.lb[j] - 1e-9) {
            return None;
        }
        let (new_l, new_r) = if !st.ub[j].is_finite() {
            (f64::NEG_INFINITY, f64::INFINITY)
        } else if a_j > 0.0 {
            (limit_lhs - a_j * st.ub[j], f64::INFINITY)
        } else {
            (f64::NEG_INFINITY, limit_lhs - a_j * st.ub[j])
        };
        Some((limit_lhs, new_l, new_r))
    }
}

fn apply_singleton_ineq_elim(
    st: &mut PresolveState<'_>,
    i: usize,
    piv_pos: usize,
    limit_rhs: f64,
    new_bounds: (f64, f64),
) {
    let elim = st.row_cols[i][piv_pos];
    let a_j = st.row_vals[i][piv_pos];
    st.row_cols[i].swap_remove(piv_pos);
    st.row_vals[i].swap_remove(piv_pos);

    let obj_scale = st.work_obj[elim] / a_j;
    if obj_scale != 0.0 {
        st.obj_offset += obj_scale * limit_rhs;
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
        offset: limit_rhs / a_j,
        terms: sub_terms,
    }));
    st.stats.vars_substituted += 1;

    let (new_lhs, new_rhs) = new_bounds;
    st.row_lhs[i] = new_lhs;
    st.row_rhs[i] = new_rhs;
    if !new_lhs.is_finite() && !new_rhs.is_finite() {
        st.active_rows[i] = false;
        st.stats.rows_removed += 1;
    }
}
