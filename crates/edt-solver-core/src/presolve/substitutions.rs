//! Exact equality substitutions, singleton equality/inequality columns, and doubleton inequality elimination.

use crate::budget::Budget;
use crate::presolve::bound_side::{BoundSide, one_sided_lock_side, order_pair, tighten_var_bounds};
use crate::presolve::locks::ExactExpansion;
use crate::presolve::state::{
    PassResult, PresolveState, RowActivity, compute_row_activity, count_unfixed_nz, get_row_act,
};
use crate::presolve::{LinearSub, MAX_FINITE_BOUND, PostsolveOp};
use crate::problem::VarType;
use std::collections::BTreeSet;

/// Pass E1: Substitutes variables out of 2-unfixed-variable equality rows `a_1 x_1 + a_2 x_2 = b`.
pub(super) fn substitute_two_var_equalities(
    st: &mut PresolveState<'_>,
    budget: Budget,
) -> PassResult {
    let m = st.active_rows.len();
    let mut start_row = None;
    for i in 0..m {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return PassResult::Unchanged;
        }
        if st.is_eq_row(i, 1e-11) && st.row_cols[i].len() >= 2 && count_unfixed_nz(st, i) == 2 {
            start_row = Some(i);
            break;
        }
    }
    let Some(start_row) = start_row else {
        return PassResult::Unchanged;
    };
    let Some(mut col_rows) = st.build_col_incidence_budgeted(usize::MAX, budget) else {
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
        st.active_rows[i] = false;
        st.stats.rows_removed += 1;
        st.commit_linear_sub(i, elim, beta, vec![(target, alpha)], &mut col_rows, None);
        changed = true;
    }
    PassResult::from_bool(changed)
}

fn select_two_var_sub(
    st: &PresolveState<'_>,
    i: usize,
    col_rows: &[Vec<usize>],
) -> Option<(usize, usize, f64, f64)> {
    let (mut unfixed, mut unfixed_cnt, mut shift) = ([(0usize, 0.0_f64); 2], 0usize, 0.0_f64);
    for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
        if a == 0.0 || st.substituted[j] {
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
    let ((v0, a0), (v1, a1)) = (unfixed[0], unfixed[1]);
    if v0 == v1 || a0.abs() < 1e-6 || a1.abs() < 1e-6 {
        return None;
    }
    let b_eff = f64::midpoint(st.row_lhs[i], st.row_rhs[i]) - shift;
    let is_int0 = matches!(st.var_types[v0], VarType::Binary | VarType::Integer);
    let is_int1 = matches!(st.var_types[v1], VarType::Binary | VarType::Integer);
    let first_v0 =
        (!is_int0 && is_int1) || (is_int0 == is_int1 && col_rows[v0].len() <= col_rows[v1].len());
    let mut order = [
        (v0, a0, v1, a1, is_int0, is_int1),
        (v1, a1, v0, a0, is_int1, is_int0),
    ];
    if !first_v0 {
        order.swap(0, 1);
    }
    for (elim, a_e, target, a_t, elim_int, target_int) in order {
        if col_rows[elim].len() > 1_024 {
            continue;
        }
        let (raw_alpha, raw_beta) = (-a_t / a_e, b_eff / a_e);
        if !raw_alpha.is_finite()
            || !raw_beta.is_finite()
            || !(1e-4..=1e4).contains(&raw_alpha.abs())
            || raw_beta.abs() > 1e12
        {
            continue;
        }
        if !elim_int {
            return Some((elim, target, raw_alpha, raw_beta));
        }
        let (ra, rb) = (raw_alpha.round(), raw_beta.round());
        if target_int && (raw_alpha - ra).abs() <= 1e-9 && (raw_beta - rb).abs() <= 1e-9 {
            return Some((elim, target, ra, rb));
        }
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
    let (el_l, el_u) = order_pair(alpha > 0.0, st.lb[elim], st.ub[elim]);
    let map_b = |b: f64, side: BoundSide| {
        let cur = side.var_bound(st, target);
        if b.is_finite() {
            side.tighten(cur, (b - beta) / alpha)
        } else {
            cur
        }
    };
    tighten_var_bounds(
        st,
        target,
        [map_b(el_l, BoundSide::Lower), map_b(el_u, BoundSide::Upper)],
        None,
        "presolve_two_var_sub",
    ) != PassResult::Infeasible
}

fn compute_col_deg_capped(st: &PresolveState<'_>, budget: Budget) -> Option<Vec<u8>> {
    let mut col_deg = vec![0u8; st.num_vars()];
    for i in 0..st.active_rows.len() {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return None;
        }
        if !st.active_rows[i] {
            continue;
        }
        for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
            if a != 0.0 && !st.substituted[j] {
                col_deg[j] = col_deg[j].saturating_add(1).min(2);
            }
        }
    }
    Some(col_deg)
}

/// Pass E2: Folds singleton continuous (or exact-integer) slack columns in equality rows into row bounds.
pub(super) fn eliminate_singleton_eq_cols(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    let m = st.active_rows.len();
    if !(0..m).any(|i| st.is_eq_row(i, 1e-11) && st.row_cols[i].len() >= 2) {
        return false;
    }
    let Some(col_deg) = compute_col_deg_capped(st, budget) else {
        return false;
    };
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
        let (elim, a_j) = (st.row_cols[i][piv_pos], st.row_vals[i][piv_pos]);
        let (b_l, b_u) = order_pair(a_j < 0.0, st.lb[elim], st.ub[elim]);
        let bshift = |b: f64, side: BoundSide| {
            if b.is_finite() {
                rhs_b - a_j * b
            } else {
                side.inf()
            }
        };
        let new_bounds = (bshift(b_l, BoundSide::Lower), bshift(b_u, BoundSide::Upper));
        if (new_bounds.0.is_finite() && new_bounds.0.abs() > MAX_FINITE_BOUND)
            || (new_bounds.1.is_finite() && new_bounds.1.abs() > MAX_FINITE_BOUND)
        {
            continue;
        }
        fold_singleton_row_pivot(
            st,
            i,
            piv_pos,
            rhs_b,
            new_bounds,
            None,
            ("presolve_singleton_col_le", "presolve_singleton_col_ge"),
        );
        changed = true;
    }
    changed
}

fn select_singleton_pivot(
    st: &PresolveState<'_>,
    i: usize,
    rhs_b: f64,
    col_deg: &[u8],
) -> Option<usize> {
    let (mut row_max_abs, mut row_min_abs, mut row_has_non_int) = (0.0_f64, f64::INFINITY, false);
    for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
        if !st.substituted[j] {
            let abs_a = a.abs();
            row_max_abs = row_max_abs.max(abs_a);
            if a != 0.0 {
                row_min_abs = row_min_abs.min(abs_a);
                row_has_non_int |= !matches!(st.var_types[j], VarType::Binary | VarType::Integer);
            }
        }
    }
    if row_max_abs <= 1e-12 {
        return None;
    }
    let mut best_pos: Option<(u8, f64, usize)> = None;
    let mut failed_int_abs: BTreeSet<u64> = BTreeSet::new();
    for (pos, (&j, &a_j)) in st.row_cols[i].iter().zip(st.row_vals[i].iter()).enumerate() {
        let abs_j = a_j.abs();
        let obj_scale = st.work_obj[j] / a_j;
        if st.substituted[j]
            || col_deg[j] != 1
            || st.is_fixed(j)
            || abs_j < 1e-6
            || abs_j < 1e-6 * row_max_abs
            || !obj_scale.is_finite()
            || obj_scale.abs() > 1e6
        {
            continue;
        }
        let is_cont = st.var_types[j] == VarType::Continuous;
        let prio = if is_cont {
            u8::from(st.lb[j].is_finite() || st.ub[j].is_finite())
        } else {
            2
        };
        if !best_pos.is_none_or(|(bp, ba, _)| prio < bp || (prio == bp && abs_j > ba)) {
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
        best_pos = Some((prio, abs_j, pos));
    }
    best_pos.map(|(_, _, pos)| pos)
}

fn is_exact_int_singleton_pivot(
    st: &PresolveState<'_>,
    i: usize,
    pos: usize,
    a_j: f64,
    rhs_b: f64,
    (row_has_non_int, row_min_abs): (bool, f64),
    failed_int_abs: &mut BTreeSet<u64>,
) -> bool {
    let abs_j = a_j.abs();
    let abs_bits = abs_j.to_bits();
    if row_has_non_int || failed_int_abs.contains(&abs_bits) {
        return false;
    }
    let bad_min = row_min_abs < abs_j && {
        let r = row_min_abs / abs_j;
        (r - r.round()).abs() > 1e-9
    };
    let b_div = rhs_b / a_j;
    if bad_min || (b_div - b_div.round()).abs() > 1e-9 {
        failed_int_abs.insert(abs_bits);
        return false;
    }
    for (p2, (&k, &a_k)) in st.row_cols[i].iter().zip(st.row_vals[i].iter()).enumerate() {
        if p2 == pos || a_k == 0.0 || st.substituted[k] {
            continue;
        }
        let ratio = a_k / a_j;
        if !matches!(st.var_types[k], VarType::Binary | VarType::Integer)
            || (ratio - ratio.round()).abs() > 1e-9
        {
            failed_int_abs.insert(abs_bits);
            return false;
        }
    }
    true
}

fn fold_singleton_row_pivot(
    st: &mut PresolveState<'_>,
    i: usize,
    piv_pos: usize,
    limit_rhs: f64,
    (new_lhs, new_rhs): (f64, f64),
    witness_lbl: Option<&str>,
    (le_lbl, ge_lbl): (&str, &str),
) {
    let (elim, a_j) = (st.row_cols[i][piv_pos], st.row_vals[i][piv_pos]);
    st.row_cols[i].swap_remove(piv_pos);
    st.row_vals[i].swap_remove(piv_pos);

    let obj_scale = st.work_obj[elim] / a_j;
    if obj_scale != 0.0 {
        st.obj_offset += obj_scale * limit_rhs;
    }
    let mut sub_terms = Vec::with_capacity(st.row_cols[i].len());
    for (&k, &a_k) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
        if a_k == 0.0 || st.substituted[k] {
            continue;
        }
        if obj_scale != 0.0 {
            st.work_obj[k] -= obj_scale * a_k;
        }
        sub_terms.push((k, -a_k / a_j));
    }
    let offset = limit_rhs / a_j;
    if let Some(w_lbl) = witness_lbl {
        st.witness_linear_sub(elim, offset, &sub_terms, w_lbl);
    }
    st.work_obj[elim] = 0.0;
    st.substituted[elim] = true;
    st.postsolve_ops.push(PostsolveOp::Linear(LinearSub {
        elim_orig: elim,
        offset,
        terms: sub_terms,
    }));
    st.stats.vars_substituted += 1;

    st.row_lhs[i] = new_lhs;
    st.row_rhs[i] = new_rhs;
    if !new_lhs.is_finite() && !new_rhs.is_finite() {
        st.active_rows[i] = false;
        st.stats.rows_removed += 1;
    } else {
        st.check_row_paranoia(i, le_lbl, ge_lbl);
    }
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
        let q = (a_k / a_j).round();
        let res = q.mul_add(-a_j, a_k).abs();
        if !matches!(st.var_types[k], VarType::Binary | VarType::Integer)
            || !q.is_finite()
            || q == 0.0
            || q.abs() > 1e12
            || res > 4.0 * f64::EPSILON * a_k.abs()
            || res > 1e-12
        {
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
    rhs_exp
        .approx_f64()
        .is_some_and(|rem| rem.abs() <= 4.0 * f64::EPSILON * rhs_scale && rem.abs() <= 1e-12)
}

/// Pass E2b (dual-valid): Eliminates singleton columns in inequality/ranged rows when the
/// objective pushes them tightly against an implied-binding row side (`HiGHS` Rules 7 & 18).
pub(super) fn eliminate_singleton_ineq_cols(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    let Some(col_deg) = compute_col_deg_capped(st, budget) else {
        return false;
    };
    let (m, obj_sign) = (st.active_rows.len(), st.obj_sign());
    let mut changed = false;
    for i in 0..m {
        if i.is_multiple_of(2048) && budget.is_time_exceeded() {
            break;
        }
        if !st.active_rows[i]
            || st.is_eq_row(i, 1e-11)
            || st.row_cols[i].len() < 2
            || (!st.row_lhs[i].is_finite() && !st.row_rhs[i].is_finite())
        {
            continue;
        }
        if try_eliminate_singleton_ineq_in_row(st, i, &col_deg, obj_sign) {
            changed = true;
        }
    }
    if changed {
        st.verify_debug_witness("presolve_singleton_ineq");
    }
    changed
}

fn try_eliminate_singleton_ineq_in_row(
    st: &mut PresolveState<'_>,
    i: usize,
    col_deg: &[u8],
    obj_sign: f64,
) -> bool {
    let (mut row_max_abs, mut has_singleton) = (0.0_f64, false);
    for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
        if !st.substituted[j] {
            row_max_abs = row_max_abs.max(a.abs());
            has_singleton |= col_deg[j] == 1 && !st.is_fixed(j) && a.abs() >= 1e-6;
        }
    }
    if !has_singleton || row_max_abs <= 1e-12 {
        return false;
    }
    let act = compute_row_activity(&st.row_cols[i], &st.row_vals[i], &st.lb, &st.ub);
    for pos in 0..st.row_cols[i].len() {
        let (j, a_j) = (st.row_cols[i][pos], st.row_vals[i][pos]);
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
        let chosen = [
            (c_min <= 0.0, BoundSide::Upper),
            (c_min >= 0.0, BoundSide::Lower),
        ]
        .into_iter()
        .find_map(|(ok, side)| {
            ok.then(|| check_ineq_direction(st, i, pos, act, side))
                .flatten()
        });
        let Some((limit_rhs, new_lhs, new_rhs)) = chosen else {
            continue;
        };
        if (new_lhs.is_finite() && new_lhs.abs() > MAX_FINITE_BOUND)
            || (new_rhs.is_finite() && new_rhs.abs() > MAX_FINITE_BOUND)
            || (st.var_types[j] != VarType::Continuous
                && !is_exact_int_row_pivot(st, i, pos, a_j, limit_rhs))
        {
            continue;
        }
        fold_singleton_row_pivot(
            st,
            i,
            pos,
            limit_rhs,
            (new_lhs, new_rhs),
            Some("presolve_singleton_ineq"),
            ("presolve_sing_ineq_le", "presolve_sing_ineq_ge"),
        );
        return true;
    }
    false
}

fn check_ineq_direction(
    st: &PresolveState<'_>,
    i: usize,
    pos: usize,
    act: RowActivity,
    push_side: BoundSide,
) -> Option<(f64, f64, f64)> {
    let (j, a_j) = (st.row_cols[i][pos], st.row_vals[i][pos]);
    let row_side = push_side.flip_if(a_j < 0.0);
    let limit = row_side.row_bound(st, i);
    if !limit.is_finite() {
        return None;
    }
    let fav_b = push_side.var_bound(st, j);
    if fav_b.is_finite() {
        let imp = row_side.implied_var_bound(st, i, act, j, a_j)?;
        if !imp.is_finite() || !push_side.is_implied_by(imp, fav_b, 1e-9) {
            return None;
        }
    }
    let opp_b = push_side.flip().var_bound(st, j);
    let mut bounds = [f64::NEG_INFINITY, f64::INFINITY];
    if opp_b.is_finite() {
        bounds[row_side.idx()] = limit - a_j * opp_b;
    }
    Some((limit, bounds[0], bounds[1]))
}

struct DoubletonLocks {
    cands: Vec<usize>,
    off: [Vec<usize>; 2],
    data: [Vec<(usize, f64)>; 2],
    cand_invalid: Vec<bool>,
}

impl DoubletonLocks {
    #[inline]
    fn slice(&self, side: BoundSide, ci: usize) -> &[(usize, f64)] {
        let s = side.idx();
        &self.data[s][self.off[s][ci]..self.off[s][ci + 1]]
    }
}

fn collect_doubleton_locks(st: &PresolveState<'_>, budget: Budget) -> Option<DoubletonLocks> {
    let n = st.num_vars();
    let mut cnt = [vec![0u8; n], vec![0u8; n]];
    for i in 0..st.active_rows.len() {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return None;
        }
        if !st.active_rows[i] {
            continue;
        }
        let (has_lhs, has_rhs) = (st.row_lhs[i].is_finite(), st.row_rhs[i].is_finite());
        for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
            if a == 0.0 || st.substituted[j] || st.is_fixed(j) || cnt[0][j] == u8::MAX {
                continue;
            }
            if st.var_types[j] != VarType::Continuous || (has_lhs && has_rhs) {
                cnt[0][j] = u8::MAX;
                continue;
            }
            let side = one_sided_lock_side(has_rhs, a);
            let (s, o) = (side.idx(), side.flip().idx());
            if cnt[s][j] >= 64 || (cnt[s][j] >= 1 && cnt[o][j] > 1) {
                cnt[0][j] = u8::MAX;
            } else {
                cnt[s][j] += 1;
            }
        }
    }

    let (mut cands, mut col_to_cand) = (Vec::new(), vec![u32::MAX; n]);
    let mut off = [vec![0usize], vec![0usize]];
    for j in 0..n {
        if cnt[0][j] == u8::MAX {
            continue;
        }
        let (d, u) = (cnt[0][j] as usize, cnt[1][j] as usize);
        if (d == 1 && u >= 1) || (u == 1 && d >= 1) {
            col_to_cand[j] = cands.len() as u32;
            cands.push(j);
            off[0].push(off[0].last().copied().unwrap_or(0) + d);
            off[1].push(off[1].last().copied().unwrap_or(0) + u);
        }
    }
    if cands.is_empty() {
        return None;
    }

    let mut data = [
        vec![(0usize, 0.0_f64); off[0].last().copied().unwrap_or(0)],
        vec![(0usize, 0.0_f64); off[1].last().copied().unwrap_or(0)],
    ];
    let mut cur = [
        off[0][..cands.len()].to_vec(),
        off[1][..cands.len()].to_vec(),
    ];
    let mut cand_invalid = vec![false; cands.len()];

    for i in 0..st.active_rows.len() {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return None;
        }
        let (has_lhs, has_rhs) = (st.row_lhs[i].is_finite(), st.row_rhs[i].is_finite());
        if !st.active_rows[i] || has_lhs == has_rhs {
            continue;
        }
        for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
            let ci_u32 = col_to_cand[j];
            if ci_u32 == u32::MAX || a == 0.0 || st.substituted[j] || st.is_fixed(j) {
                continue;
            }
            let ci = ci_u32 as usize;
            let s = one_sided_lock_side(has_rhs, a).idx();
            let pos = cur[s][ci];
            if pos > off[s][ci] && data[s][pos - 1].0 == i {
                cand_invalid[ci] = true;
            }
            data[s][pos] = (i, a);
            cur[s][ci] += 1;
        }
    }
    Some(DoubletonLocks {
        cands,
        off,
        data,
        cand_invalid,
    })
}

/// Pass E2c: Eliminates continuous variables with 1 down-lock and `1..=3` up-locks (or vice versa)
/// whose box bounds are implied by their locking rows (`HiGHS` Rule 8 / Fourier-Motzkin).
pub(super) fn eliminate_doubleton_ineq_cols(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    let n = st.num_vars();
    if n == 0 || st.active_rows.is_empty() {
        return false;
    }
    let obj_sign = st.obj_sign();
    let mut col_dirty = vec![false; n];
    let mut row_acts: Vec<Option<RowActivity>> = vec![None; st.active_rows.len()];
    let mut changed = false;

    for _ in 0..16 {
        let Some(locks) = collect_doubleton_locks(st, budget) else {
            break;
        };
        col_dirty.fill(false);
        let mut sweep_changed = false;
        for (ci, &j) in locks.cands.iter().enumerate() {
            if ci.is_multiple_of(4096) && budget.is_time_exceeded() {
                break;
            }
            if locks.cand_invalid[ci] || col_dirty[j] || st.substituted[j] || st.is_fixed(j) {
                continue;
            }
            if try_eliminate_doubleton_col(
                st,
                (ci, j),
                &locks,
                obj_sign,
                &mut col_dirty,
                &mut row_acts,
            ) {
                sweep_changed = true;
                changed = true;
            }
        }
        if !sweep_changed || budget.is_time_exceeded() {
            break;
        }
    }
    if changed {
        st.verify_debug_witness("presolve_doubleton_ineq");
    }
    changed
}

fn try_eliminate_doubleton_col(
    st: &mut PresolveState<'_>,
    (ci, j): (usize, usize),
    locks: &DoubletonLocks,
    obj_sign: f64,
    col_dirty: &mut [bool],
    row_acts: &mut [Option<RowActivity>],
) -> bool {
    let c_min = obj_sign * st.work_obj[j];
    let (d_rows, u_rows) = (
        locks.slice(BoundSide::Lower, ci),
        locks.slice(BoundSide::Upper, ci),
    );
    let sub_side = match (
        d_rows.len() == 1 && c_min >= 0.0,
        u_rows.len() == 1 && c_min <= 0.0,
    ) {
        (true, true) => {
            BoundSide::from_is_ub(st.row_cols[d_rows[0].0].len() > st.row_cols[u_rows[0].0].len())
        }
        (true, false) => BoundSide::Lower,
        (false, true) => BoundSide::Upper,
        (false, false) => return false,
    };
    let ((r_sub, a_sub), targets) = (
        locks.slice(sub_side, ci)[0],
        locks.slice(sub_side.flip(), ci),
    );
    if !st.active_rows[r_sub]
        || targets
            .iter()
            .any(|&(r, _)| !st.active_rows[r] || r == r_sub)
    {
        return false;
    }
    let sub_unfixed = count_unfixed_nz(st, r_sub);
    let len_ok = if targets.len() == 1 {
        st.row_cols[r_sub].len() + st.row_cols[targets[0].0].len() <= 128 && sub_unfixed >= 2
    } else {
        let max_sub = match targets.len() {
            2 => 5,
            3 => 3,
            _ => 2,
        };
        targets.iter().all(|&(r, _)| st.row_cols[r].len() <= 64)
            && (2..=max_sub).contains(&sub_unfixed)
    };
    if !len_ok
        || BoundSide::BOTH.into_iter().any(|side| {
            let b = side.var_bound(st, j);
            b.is_finite()
                && !locks
                    .slice(side, ci)
                    .iter()
                    .any(|&ra| row_implies_bound(st, row_acts, ra, j, side, b))
        })
    {
        return false;
    }

    let limit_rhs = sub_side.flip_if(a_sub < 0.0).row_bound(st, r_sub);
    let max_sub_ratio = if (a_sub.abs() - 1.0).abs() <= 1e-9 {
        1e9
    } else {
        1e6
    };
    if !limit_rhs.is_finite()
        || a_sub.abs() < 1e-6
        || (st.work_obj[j] / a_sub).abs() > 1e6
        || (limit_rhs / a_sub).abs() > 1e12
        || st.row_vals[r_sub]
            .iter()
            .any(|&a_k| (a_k / a_sub).abs() > max_sub_ratio)
        || targets
            .iter()
            .any(|&(_, a_t)| a_t.abs() < 1e-6 || (a_t / a_sub).abs() > 1e4)
    {
        return false;
    }

    apply_doubleton_sub(
        st,
        j,
        (r_sub, a_sub, limit_rhs),
        targets,
        col_dirty,
        row_acts,
    );
    true
}

fn row_implies_bound(
    st: &PresolveState<'_>,
    row_acts: &mut [Option<RowActivity>],
    (r, a): (usize, f64),
    j: usize,
    side: BoundSide,
    bound: f64,
) -> bool {
    if a.abs() < 1e-9 {
        return false;
    }
    let act = get_row_act(st, r, row_acts);
    side.flip_if(a < 0.0)
        .implied_var_bound(st, r, act, j, a)
        .is_some_and(|v| v.is_finite() && side.is_implied_by(v, bound, 1e-9))
}

fn apply_doubleton_sub(
    st: &mut PresolveState<'_>,
    elim: usize,
    (r_sub, a_sub, limit_rhs): (usize, f64, f64),
    targets: &[(usize, f64)],
    col_dirty: &mut [bool],
    row_acts: &mut [Option<RowActivity>],
) {
    row_acts[r_sub] = None;
    for &c in &st.row_cols[r_sub] {
        col_dirty[c] = true;
    }
    for &(r_t, _) in targets {
        row_acts[r_t] = None;
        for &c in &st.row_cols[r_t] {
            col_dirty[c] = true;
        }
    }

    let offset = limit_rhs / a_sub;
    let sub_terms: Vec<(usize, f64)> = st.row_cols[r_sub]
        .iter()
        .zip(st.row_vals[r_sub].iter())
        .filter_map(|(&k, &a_k)| {
            (k != elim && a_k != 0.0 && !st.substituted[k]).then_some((k, -a_k / a_sub))
        })
        .collect();
    st.witness_linear_sub(elim, offset, &sub_terms, "presolve_doubleton_ineq");

    let obj_e = st.work_obj[elim];
    if obj_e != 0.0 {
        st.obj_offset += obj_e * offset;
        for &(k, w_k) in &sub_terms {
            st.work_obj[k] += obj_e * w_k;
        }
        st.work_obj[elim] = 0.0;
    }
    st.active_rows[r_sub] = false;
    st.substituted[elim] = true;
    st.stats.rows_removed += 1;
    st.stats.vars_substituted += 1;

    for &(r_t, _) in targets {
        let Some(pos_e) = st.row_cols[r_t].iter().position(|&c| c == elim) else {
            continue;
        };
        let coeff_e = st.row_vals[r_t][pos_e];
        st.row_cols[r_t].swap_remove(pos_e);
        st.row_vals[r_t].swap_remove(pos_e);
        if st.row_lhs[r_t].is_finite() {
            st.row_lhs[r_t] -= coeff_e * offset;
        }
        if st.row_rhs[r_t].is_finite() {
            st.row_rhs[r_t] -= coeff_e * offset;
        }
        for &(k, w_k) in &sub_terms {
            let add_k = coeff_e * w_k;
            if add_k == 0.0 {
                continue;
            }
            if let Some(pos_k) = st.row_cols[r_t].iter().position(|&c| c == k) {
                let old_v = st.row_vals[r_t][pos_k];
                let merged = old_v + add_k;
                if merged == 0.0
                    || (old_v != 0.0
                        && st.is_safe_merged_zero(k, merged, old_v.abs().max(add_k.abs())))
                {
                    st.row_cols[r_t].swap_remove(pos_k);
                    st.row_vals[r_t].swap_remove(pos_k);
                } else {
                    st.row_vals[r_t][pos_k] = merged;
                }
            } else {
                st.row_cols[r_t].push(k);
                st.row_vals[r_t].push(add_k);
            }
        }
        st.check_row_paranoia(r_t, "presolve_dbl_ineq_le", "presolve_dbl_ineq_ge");
    }

    st.postsolve_ops.push(PostsolveOp::Linear(LinearSub {
        elim_orig: elim,
        offset,
        terms: sub_terms,
    }));
}

#[cfg(test)]
mod tests {
    use crate::index::ColIdx;
    use crate::paranoia::DebugSolution;
    use crate::presolve::presolve_mip;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::solve::{SolveConfig, solve_mip};

    #[test]
    fn doubleton_ineq_eliminates_proxy_and_unlocks_binary_vub_tightening() {
        let prob = MipProblem::new(
            "dbl_ineq_vub".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 120.0,
                    obj: -1.0,
                },
                Variable {
                    name: "y".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 0.0,
                },
                Variable {
                    name: "u".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 10.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "vub".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, -480.0],
                },
                ConstraintRow {
                    name: "link".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(1), ColIdx(2)],
                    vals: vec![1.0, -1.0],
                },
            ],
        );
        let dbg = DebugSolution::new(vec![120.0, 0.25, 1.0], 1e-6);
        let pre = presolve_mip(&prob, Some(&dbg));
        assert!(pre.stats.vars_substituted >= 1);
        assert!(pre.stats.coeffs_tightened >= 1);
        let out = solve_mip(&prob, &SolveConfig::default());
        assert!((out.stats.primal_bound.unwrap_or(f64::NAN) - (-110.0)).abs() < 1e-6);
    }

    fn assert_tiny_coeff_opt(prob: &MipProblem, witness: Vec<f64>, expected_obj: f64, label: &str) {
        let out = solve_mip(
            prob,
            &SolveConfig {
                debug_solution: Some(DebugSolution::new(witness, 1e-6)),
                ..SolveConfig::default()
            },
        );
        assert_eq!(
            out.stats.status,
            crate::stats::SolveStatus::Optimal,
            "{label}"
        );
        assert!(
            (out.stats.primal_bound.unwrap_or(f64::NAN) - expected_obj).abs() <= 1e-5,
            "{label}: expected {expected_obj}, got {:?}",
            out.stats.primal_bound
        );
    }

    #[test]
    fn tiny_coeff_large_range_is_preserved_across_presolve_passes() {
        let mk_cont = |name: &str, ub: f64, obj: f64| Variable {
            name: name.into(),
            var_type: VarType::Continuous,
            lb: 0.0,
            ub,
            obj,
        };
        let mk_bin = |name: &str, obj: f64| Variable {
            name: name.into(),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj,
        };

        let clique_prob = MipProblem::new(
            "tiny_coeff_clique".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                mk_cont("x0", 1e13, 0.0),
                mk_bin("z1", -2.0),
                mk_bin("z2", -3.0),
            ],
            vec![ConstraintRow {
                name: "r0".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![-1e-13, 1.0, 1.0],
            }],
        );
        assert_tiny_coeff_opt(&clique_prob, vec![1e13, 1.0, 1.0], -5.0, "clique");

        let gf2_prob = MipProblem::new(
            "tiny_coeff_gf2".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                mk_cont("x0", 1e13, 0.0),
                mk_bin("z1", -1.0),
                mk_bin("z2", 1.0),
            ],
            vec![
                ConstraintRow {
                    name: "e0".into(),
                    sense: RowSense::Eq,
                    lhs: 1.0,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                    vals: vec![1e-13, 2.0, 2.0],
                },
                ConstraintRow {
                    name: "e1".into(),
                    sense: RowSense::Eq,
                    lhs: 1.0,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1e-13, 2.0],
                },
            ],
        );
        assert_tiny_coeff_opt(&gf2_prob, vec![1e13, 0.0, 0.0], 0.0, "gf2");

        let fbbt_prob = MipProblem::new(
            "tiny_coeff_fbbt".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                mk_cont("x0", 1e10, 0.0),
                mk_cont("x1", 20.0, -3.0),
                mk_bin("z", 1.0),
            ],
            vec![
                ConstraintRow {
                    name: "r0".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![-1e-13, 0.001],
                },
                ConstraintRow {
                    name: "r1".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 2.0,
                    cols: vec![ColIdx(1), ColIdx(2)],
                    vals: vec![1.0, 1.0],
                },
            ],
        );
        assert_tiny_coeff_opt(&fbbt_prob, vec![1e10, 1.0, 0.0], -3.0, "fbbt");
    }
}
