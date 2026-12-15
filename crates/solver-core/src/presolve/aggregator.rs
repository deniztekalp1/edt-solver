//! Equality aggregation, binary-forcing equality substitution, and singleton inequality elimination.
//!
//! Includes:
//! - Primal-exact binary-forcing equality substitution (e.g. `sum x_k - M * x_b == 0` where
//!   `x_b in {0, 1}` forces every `x_k` to its bounds in both branches, zero fill-in).
//! - Dual-valid singleton inequality column elimination (`HiGHS` Rules 7 & 18).
//! - Implied-free equality column aggregation for continuous and exact-integral pivots.

use crate::budget::Budget;
use crate::presolve::state::{PresolveState, compute_row_activity};
use crate::presolve::{BOUND_TOL, LinearSub, MAX_FINITE_BOUND, PostsolveOp};
use crate::problem::{ObjSense, VarType};

const MAX_AGG_ROW_LEN: usize = 24;
const MAX_AGG_COL_DEG: usize = 16;

struct BinaryForcePlan {
    bin_col: usize,
    subs: Vec<(usize, f64, f64)>,
}

/// Pass E0 (primal-exact): Detects equality rows `a_b * x_b + sum_{k!=b} a_k * x_k == rhs`
/// where a 2-value integer/binary variable `x_b in {L, L+1}` forces every other unfixed
/// variable `x_k` to its min/max bound at `x_b = L` and to the opposite bound at `x_b = L+1`.
/// Eliminates all other unfixed variables in the row with zero fill-in.
pub(super) fn substitute_binary_forcing_eqs(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    let m = st.active_rows.len();
    let has_cand = (0..m).any(|i| {
        st.is_eq_row(i, 1e-11)
            && st.row_cols[i].len() >= 3
            && st.row_cols[i].iter().any(|&j| is_two_val_int(st, j))
    });
    if !has_cand {
        return false;
    }

    let Some(mut col_rows) = st.build_col_incidence_budgeted(usize::MAX, 1e-13, budget) else {
        return false;
    };

    let mut changed = false;
    for i in 0..m {
        if i.is_multiple_of(2048) && budget.is_time_exceeded() {
            break;
        }
        if !st.is_eq_row(i, 1e-11) || st.row_cols[i].len() < 3 {
            continue;
        }
        let Some(plan) = detect_binary_forcing_eq(st, i) else {
            continue;
        };
        apply_binary_forcing_eq(st, i, &plan, &mut col_rows);
        changed = true;
    }
    changed
}

#[inline]
fn is_two_val_int(st: &PresolveState<'_>, j: usize) -> bool {
    !st.substituted[j]
        && matches!(st.var_types[j], VarType::Binary | VarType::Integer)
        && st.lb[j].is_finite()
        && st.ub[j].is_finite()
        && (st.ub[j] - st.lb[j] - 1.0).abs() <= BOUND_TOL
}

fn detect_binary_forcing_eq(st: &PresolveState<'_>, i: usize) -> Option<BinaryForcePlan> {
    let rhs_b = f64::midpoint(st.row_lhs[i], st.row_rhs[i]);
    let mut fixed_shift = 0.0_f64;
    let mut active: Vec<(usize, f64)> = Vec::new();
    let mut min_all = 0.0_f64;
    let mut max_all = 0.0_f64;

    for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
        if a.abs() <= 1e-13 || st.substituted[j] {
            continue;
        }
        if st.is_fixed(j) {
            fixed_shift += a * st.fixed_val(j);
            continue;
        }
        if !st.lb[j].is_finite() || !st.ub[j].is_finite() || a.abs() < 1e-5 {
            return None;
        }
        let (tmin, tmax) = if a > 0.0 {
            (a * st.lb[j], a * st.ub[j])
        } else {
            (a * st.ub[j], a * st.lb[j])
        };
        min_all += tmin;
        max_all += tmax;
        active.push((j, a));
    }
    if active.len() < 3 {
        return None;
    }

    let mut min1_a = f64::INFINITY;
    let mut min1_idx = usize::MAX;
    let mut min2_a = f64::INFINITY;
    for (p, &(_, a)) in active.iter().enumerate() {
        let aa = a.abs();
        if aa < min1_a {
            min2_a = min1_a;
            min1_a = aa;
            min1_idx = p;
        } else if aa < min2_a {
            min2_a = aa;
        }
    }
    let half_span = 0.5 * (max_all - min_all);
    let rhs_eff = rhs_b - fixed_shift;
    for (idx, &(b, a_b)) in active.iter().enumerate() {
        if !is_two_val_int(st, b)
            || a_b.abs() < 1e-6
            || (a_b.abs() - half_span).abs() > 1e-6 * (1.0 + half_span)
        {
            continue;
        }
        let lb_b = st.lb[b].round();
        let ub_b = st.ub[b].round();
        let (min_b, max_b) = if a_b > 0.0 {
            (a_b * lb_b, a_b * ub_b)
        } else {
            (a_b * ub_b, a_b * lb_b)
        };
        let min_rest = min_all - min_b;
        let max_rest = max_all - max_b;
        let r0 = rhs_eff - a_b * lb_b;
        let r1 = rhs_eff - a_b * ub_b;

        let min_other_a = if idx == min1_idx { min2_a } else { min1_a };
        let tol = 1e-10_f64.min(1e-7 * min_other_a);

        let direct = (r0 - min_rest).abs() <= tol && (r1 - max_rest).abs() <= tol;
        let flipped = !direct && (r0 - max_rest).abs() <= tol && (r1 - min_rest).abs() <= tol;
        if !direct && !flipped {
            continue;
        }

        let mut subs = Vec::with_capacity(active.len() - 1);
        let mut ok = true;
        for (p, &(k, a_k)) in active.iter().enumerate() {
            if p == idx {
                continue;
            }
            let (lo_v, hi_v) = if a_k > 0.0 {
                (st.lb[k], st.ub[k])
            } else {
                (st.ub[k], st.lb[k])
            };
            let (v0, v1) = if direct { (lo_v, hi_v) } else { (hi_v, lo_v) };
            let slope = v1 - v0;
            let offset = v0 - slope * lb_b;
            if !slope.is_finite() || !offset.is_finite() || slope.abs() > 1e6 || offset.abs() > 1e6
            {
                ok = false;
                break;
            }
            subs.push((k, offset, slope));
        }
        if ok {
            return Some(BinaryForcePlan { bin_col: b, subs });
        }
    }
    None
}

fn apply_binary_forcing_eq(
    st: &mut PresolveState<'_>,
    row_idx: usize,
    plan: &BinaryForcePlan,
    col_rows: &mut [Vec<usize>],
) {
    let bin_col = plan.bin_col;
    st.active_rows[row_idx] = false;
    st.stats.rows_removed += 1;

    for &(k, offset, slope) in &plan.subs {
        if st.substituted[k] || st.is_fixed(k) {
            continue;
        }
        let obj_k = st.work_obj[k];
        if obj_k != 0.0 {
            st.obj_offset += obj_k * offset;
            st.work_obj[bin_col] += obj_k * slope;
            st.work_obj[k] = 0.0;
        }
        st.substituted[k] = true;
        st.stats.vars_substituted += 1;
        let terms = if slope.abs() > 1e-13 {
            vec![(bin_col, slope)]
        } else {
            Vec::new()
        };
        st.substitute_col_in_rows(
            row_idx,
            k,
            offset,
            &terms,
            col_rows,
            Some(("presolve_bin_force_le", "presolve_bin_force_ge")),
        );
        st.postsolve_ops.push(PostsolveOp::Linear(LinearSub {
            elim_orig: k,
            offset,
            terms,
        }));
    }
}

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
        let push_up = c_min <= 0.0;
        let push_dn = c_min >= 0.0;

        let chosen = if push_up {
            check_ineq_direction(st, i, pos, act, true).or_else(|| {
                push_dn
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

/// Checks whether pushing singleton `x_j` UP (`push_up=true`) or DOWN (`push_up=false`)
/// hits a finite side of row `i` before hitting `x_j`'s own bound in that direction.
/// Returns `(limit_rhs, new_row_lhs, new_row_rhs)`.
fn check_ineq_direction(
    st: &PresolveState<'_>,
    i: usize,
    pos: usize,
    act: crate::presolve::state::RowActivity,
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

fn is_exact_int_row_pivot(
    st: &PresolveState<'_>,
    i: usize,
    piv_pos: usize,
    a_j: f64,
    rhs_b: f64,
) -> bool {
    let mut fixed_shift = 0.0_f64;
    for (p, (&k, &a_k)) in st.row_cols[i].iter().zip(st.row_vals[i].iter()).enumerate() {
        if p == piv_pos || a_k.abs() <= 1e-13 || st.substituted[k] {
            continue;
        }
        if st.is_fixed(k) {
            fixed_shift += a_k * st.fixed_val(k);
            continue;
        }
        if !matches!(st.var_types[k], VarType::Binary | VarType::Integer) {
            return false;
        }
        let ratio = a_k / a_j;
        if !ratio.is_finite() || (ratio - ratio.round()).abs() > 1e-9 {
            return false;
        }
    }
    let b_div = (rhs_b - fixed_shift) / a_j;
    b_div.is_finite() && (b_div - b_div.round()).abs() <= 1e-9
}

/// Pass E3: Aggregates implied-free continuous and exact-integral columns in small equality rows.
pub(super) fn substitute_implied_free_cols(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    let m = st.active_rows.len();
    let has_cand = (0..m).any(|i| st.is_eq_row(i, 1e-11) && st.row_cols[i].len() >= 2);
    if !has_cand {
        return false;
    }

    let Some(mut col_rows) = st.build_col_incidence_budgeted(usize::MAX, 1e-13, budget) else {
        return false;
    };
    let mut changed = false;

    for i in 0..m {
        if i.is_multiple_of(2048) && budget.is_time_exceeded() {
            break;
        }
        if !st.is_eq_row(i, 1e-11) {
            continue;
        }
        let rhs_b = f64::midpoint(st.row_lhs[i], st.row_rhs[i]);
        let Some((piv_pos, fixed_shift)) = select_implied_free_pivot(st, i, rhs_b, &col_rows)
        else {
            continue;
        };
        apply_implied_free_sub(st, i, piv_pos, rhs_b - fixed_shift, &mut col_rows);
        changed = true;
    }
    changed
}

fn select_implied_free_pivot(
    st: &PresolveState<'_>,
    i: usize,
    rhs_b: f64,
    col_rows: &[Vec<usize>],
) -> Option<(usize, f64)> {
    let mut unfixed_len = 0usize;
    let mut row_max_abs = 0.0_f64;
    let mut fixed_shift = 0.0_f64;
    for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
        if a.abs() <= 1e-13 || st.substituted[j] {
            continue;
        }
        if st.is_fixed(j) {
            fixed_shift += a * st.fixed_val(j);
            continue;
        }
        unfixed_len += 1;
        if unfixed_len > MAX_AGG_ROW_LEN {
            return None;
        }
        row_max_abs = row_max_abs.max(a.abs());
    }
    if unfixed_len < 2 || row_max_abs <= 1e-12 {
        return None;
    }

    let act = compute_row_activity(&st.row_cols[i], &st.row_vals[i], &st.lb, &st.ub);
    let mut best_cand: Option<(usize, f64, usize)> = None;

    for (pos, (&j, &a_j)) in st.row_cols[i].iter().zip(st.row_vals[i].iter()).enumerate() {
        if st.substituted[j]
            || st.is_fixed(j)
            || a_j.abs() < 1e-6
            || a_j.abs() < 1e-4 * row_max_abs
            || (st.work_obj[j] / a_j).abs() > 1e6
            || ((rhs_b - fixed_shift) / a_j).abs() > 1e12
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
        let fill_est = (unfixed_len - 1) * (col_deg - 1);
        if fill_est > unfixed_len + col_deg + 1 {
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

        if st.var_types[j] != VarType::Continuous && !is_exact_int_row_pivot(st, i, pos, a_j, rhs_b)
        {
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
    best_cand.map(|(_, _, pos)| (pos, fixed_shift))
}

fn apply_implied_free_sub(
    st: &mut PresolveState<'_>,
    i: usize,
    piv_pos: usize,
    rhs_eff: f64,
    col_rows: &mut [Vec<usize>],
) {
    let elim = st.row_cols[i][piv_pos];
    let a_j = st.row_vals[i][piv_pos];
    let const_offset = rhs_eff / a_j;

    let mut sub_terms = Vec::with_capacity(st.row_cols[i].len() - 1);
    for (p, (&k, &a_k)) in st.row_cols[i].iter().zip(st.row_vals[i].iter()).enumerate() {
        if p != piv_pos && a_k.abs() > 1e-13 && !st.substituted[k] && !st.is_fixed(k) {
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

    st.postsolve_ops.push(PostsolveOp::Linear(LinearSub {
        elim_orig: elim,
        offset: const_offset,
        terms: sub_terms,
    }));
}

#[cfg(test)]
mod tests {
    use crate::index::ColIdx;
    use crate::paranoia::DebugSolution;
    use crate::presolve::{PresolveStatus, presolve_mip};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::solve::{SolveConfig, solve_mip};

    #[test]
    fn binary_forcing_eq_eliminates_all_forced_vars() {
        // x0 + x1 + x2 - 3*b == 0, x_i in [0, 1] cont, b binary; plus b >= 1 via obj.
        let prob = MipProblem::new(
            "bin_force".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -2.0,
                },
                Variable {
                    name: "x1".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -3.0,
                },
                Variable {
                    name: "x2".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 1.0,
                },
                Variable {
                    name: "b".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 1.0,
                },
            ],
            vec![ConstraintRow {
                name: "r0".into(),
                sense: RowSense::Eq,
                lhs: 0.0,
                rhs: 0.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(3)],
                vals: vec![1.0, 1.0, 1.0, -3.0],
            }],
        );
        let dbg = DebugSolution::new(vec![1.0, 1.0, 1.0, 1.0], 1e-6);
        let pre = presolve_mip(&prob, Some(&dbg));
        assert_eq!(pre.status, PresolveStatus::Solved);
        let out = solve_mip(&prob, &SolveConfig::default());
        assert!((out.stats.primal_bound.unwrap_or(f64::NAN) - (-3.0)).abs() < 1e-9);
    }

    #[test]
    fn singleton_ineq_and_zero_cost_dual_lock_preserve_optimum() {
        // Minimize 5*y + 0*z - 2*x0 - 3*x1
        // s.t. y - x0 - x1 >= 0  (y singleton ineq, lb=0 implied, ub=+inf -> y = x0 + x1!)
        //      x0 + x1 <= 1
        //      z + x0 <= 2       (z has c=0, down_locks=0 -> fixed to lb=0!)
        let prob = MipProblem::new(
            "sing_ineq".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "y".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: f64::INFINITY,
                    obj: 5.0,
                },
                Variable {
                    name: "z".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: 0.0,
                },
                Variable {
                    name: "x0".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -2.0,
                },
                Variable {
                    name: "x1".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -3.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "epigraph".into(),
                    sense: RowSense::Ge,
                    lhs: 0.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(2), ColIdx(3)],
                    vals: vec![1.0, -1.0, -1.0],
                },
                ConstraintRow {
                    name: "pack".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0,
                    cols: vec![ColIdx(2), ColIdx(3)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "zero_lock".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 2.0,
                    cols: vec![ColIdx(1), ColIdx(2)],
                    vals: vec![1.0, 1.0],
                },
            ],
        );
        // After y = x0 + x1: obj = 3*x0 + 2*x1 >= 0 -> optimal is (0, 0, 0, 0) with obj 0.
        let pre = presolve_mip(&prob, None);
        assert_eq!(pre.status, PresolveStatus::Solved);
        let out = solve_mip(&prob, &SolveConfig::default());
        assert!((out.stats.primal_bound.unwrap_or(f64::NAN) - 0.0).abs() < 1e-9);
    }
}
