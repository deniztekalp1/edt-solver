//! Equality aggregation and primal-exact binary-forcing equality substitution.
//!
//! Includes:
//! - Primal-exact binary-forcing equality substitution (`sum x_k - M * x_b == 0`, zero fill-in).
//! - Implied-free equality column aggregation checking implied bounds across BOTH the pivot row
//!   and all other incident rows, with exact net fill-in scoring.

use crate::budget::Budget;
use crate::presolve::state::{PresolveState, RowActivity, compute_row_activity};
use crate::presolve::substitutions::is_exact_int_row_pivot;
use crate::presolve::{BOUND_TOL, LinearSub, PostsolveOp};
use crate::problem::VarType;

const MAX_AGG_ROW_LEN: usize = 24;
const MAX_DEG2_AGG_ROW_LEN: usize = 4_096;
const MAX_DEG2_MERGED_LEN: usize = 250_000;
const MAX_DEG2_OTHER_IMPLIED_LEN: usize = 100_000;
const MAX_AGG_COL_DEG: usize = 16;
const MAX_OTHER_ROW_LEN: usize = 256;

struct BinaryForcePlan {
    bin_col: usize,
    subs: Vec<(usize, f64, f64)>,
}

/// Pass E0 (primal-exact): Detects equality rows `a_b * x_b + sum_{k!=b} a_k * x_k == rhs`
/// where a 2-value integer/binary variable `x_b in {L, L+1}` forces every other unfixed
/// variable `x_k` to its min/max bound at `x_b = L` and to the opposite bound at `x_b = L+1`.
pub(super) fn substitute_binary_forcing_eqs(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    let m = st.active_rows.len();
    let mut first_plan: Option<(usize, BinaryForcePlan)> = None;
    for i in 0..m {
        if i.is_multiple_of(4096) && budget.is_time_exceeded() {
            return false;
        }
        if !st.is_eq_row(i, 1e-11) || st.row_cols[i].len() < 3 {
            continue;
        }
        if let Some(plan) = detect_binary_forcing_eq(st, i) {
            first_plan = Some((i, plan));
            break;
        }
    }
    let Some((first_i, plan0)) = first_plan else {
        return false;
    };

    let Some(mut col_rows) = st.build_col_incidence_budgeted(usize::MAX, 1e-13, budget) else {
        return false;
    };
    apply_binary_forcing_eq(st, first_i, &plan0, &mut col_rows);

    for i in (first_i + 1)..m {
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
    }
    true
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
    if !st.row_cols[i].iter().any(|&j| is_two_val_int(st, j)) {
        return None;
    }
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

/// Pass E3: Aggregates implied-free continuous and exact-integral columns in small equality rows,
/// checking implied bounds across both the pivot row and all other incident rows.
pub(super) fn substitute_implied_free_cols(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    let m = st.active_rows.len();
    let mut start_row = None;
    for i in 0..m {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return false;
        }
        if !st.is_eq_row(i, 1e-11) || st.row_cols[i].len() < 2 {
            continue;
        }
        let mut unfixed = 0usize;
        for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
            if a.abs() > 1e-13 && !st.substituted[j] && !st.is_fixed(j) {
                unfixed += 1;
                if unfixed > MAX_DEG2_AGG_ROW_LEN {
                    break;
                }
            }
        }
        if (2..=MAX_DEG2_AGG_ROW_LEN).contains(&unfixed) {
            start_row = Some(i);
            break;
        }
    }
    let Some(first_i) = start_row else {
        return false;
    };

    let Some(mut col_rows) = st.build_col_incidence_budgeted(usize::MAX, 1e-13, budget) else {
        return false;
    };
    let mut row_acts: Vec<Option<RowActivity>> = vec![None; m];
    let mut changed = false;
    let mut pos_fill_budget: isize = (m / 2).clamp(2_000, 12_000).cast_signed();

    for i in first_i..m {
        if i.is_multiple_of(2048) && budget.is_time_exceeded() {
            break;
        }
        if !st.is_eq_row(i, 1e-11) {
            continue;
        }
        let rhs_b = f64::midpoint(st.row_lhs[i], st.row_rhs[i]);
        let Some((piv_pos, fixed_shift, net_fill)) =
            select_implied_free_pivot(st, i, rhs_b, &col_rows, pos_fill_budget, &mut row_acts)
        else {
            continue;
        };
        if net_fill > 0 {
            pos_fill_budget = (pos_fill_budget - net_fill).max(0);
        }
        apply_implied_free_sub(
            st,
            i,
            piv_pos,
            rhs_b - fixed_shift,
            &mut col_rows,
            &mut row_acts,
        );
        changed = true;
    }
    changed
}

#[inline]
fn get_row_act(
    st: &PresolveState<'_>,
    row_acts: &mut [Option<RowActivity>],
    r: usize,
) -> RowActivity {
    if let Some(act) = row_acts[r] {
        act
    } else {
        let act = compute_row_activity(&st.row_cols[r], &st.row_vals[r], &st.lb, &st.ub);
        row_acts[r] = Some(act);
        act
    }
}

fn select_implied_free_pivot(
    st: &PresolveState<'_>,
    i: usize,
    rhs_b: f64,
    col_rows: &[Vec<usize>],
    pos_fill_budget: isize,
    row_acts: &mut [Option<RowActivity>],
) -> Option<(usize, f64, isize)> {
    let mut unfixed_cols: Vec<usize> = Vec::with_capacity(MAX_AGG_ROW_LEN);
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
        if unfixed_cols.len() >= MAX_DEG2_AGG_ROW_LEN {
            return None;
        }
        unfixed_cols.push(j);
        row_max_abs = row_max_abs.max(a.abs());
    }
    let unfixed_len = unfixed_cols.len();
    if unfixed_len < 2 || row_max_abs <= 1e-12 {
        return None;
    }
    let wide_deg2_only = unfixed_len > MAX_AGG_ROW_LEN;
    if wide_deg2_only
        && !unfixed_cols.iter().any(|&c| {
            col_rows[c]
                .iter()
                .filter(|&&r| st.active_rows[r])
                .take(3)
                .count()
                == 2
        })
    {
        return None;
    }

    let act = get_row_act(st, row_acts, i);
    let mut best_cand: Option<(isize, f64, usize)> = None;

    for (pos, (&j, &a_j)) in st.row_cols[i].iter().zip(st.row_vals[i].iter()).enumerate() {
        let Some(net_fill) = eval_implied_free_cand(
            st,
            (i, pos, j),
            (a_j, rhs_b, rhs_b - fixed_shift, row_max_abs),
            (
                &unfixed_cols,
                wide_deg2_only,
                pos_fill_budget,
                act,
                col_rows,
            ),
            row_acts,
        ) else {
            continue;
        };
        let better =
            best_cand.is_none_or(|(bf, ba, _)| net_fill < bf || (net_fill == bf && a_j.abs() > ba));
        if better {
            best_cand = Some((net_fill, a_j.abs(), pos));
        }
    }
    best_cand.map(|(nf, _, pos)| (pos, fixed_shift, nf))
}

fn eval_implied_free_cand(
    st: &PresolveState<'_>,
    idx: (usize, usize, usize),
    vals: (f64, f64, f64, f64),
    ctx: (&[usize], bool, isize, RowActivity, &[Vec<usize>]),
    row_acts: &mut [Option<RowActivity>],
) -> Option<isize> {
    let (i, pos, j) = idx;
    let (a_j, rhs_b, rhs_eff, row_max_abs) = vals;
    let (unfixed_cols, wide_deg2_only, pos_fill_budget, act, col_rows) = ctx;
    if st.substituted[j]
        || st.is_fixed(j)
        || a_j.abs() < 1e-6
        || ((a_j.abs() - 1.0).abs() > 1e-9 && a_j.abs() < 1e-4 * row_max_abs)
        || (st.work_obj[j] / a_j).abs() > 1e6
        || (rhs_eff / a_j).abs() > 1e12
    {
        return None;
    }

    let max_deg = if wide_deg2_only { 2 } else { MAX_AGG_COL_DEG };
    let col_deg = col_rows[j]
        .iter()
        .filter(|&&r| st.active_rows[r])
        .take(max_deg + 1)
        .count();
    if !(2..=max_deg).contains(&col_deg) {
        return None;
    }

    let net_fill = if col_deg == 2 && wide_deg2_only {
        let &other_r = col_rows[j].iter().find(|&&r| r != i && st.active_rows[r])?;
        if st.row_cols[other_r].len() + unfixed_cols.len() > MAX_DEG2_MERGED_LEN {
            return None;
        }
        -2
    } else {
        let nf = exact_net_fill(st, i, j, unfixed_cols, col_rows, col_deg)?;
        let base_limit = if st.var_types[j] == VarType::Continuous {
            if col_deg <= 6 {
                8
            } else if col_deg <= 10 {
                4
            } else {
                1
            }
        } else if col_deg <= 4 {
            3
        } else {
            1
        };
        let fill_limit = base_limit.min(pos_fill_budget);
        if nf > fill_limit {
            return None;
        }
        nf
    };

    let mut bounds_ok = implied_bounds_from_eq(st, j, a_j, rhs_b, act);
    if !bounds_ok.0 || !bounds_ok.1 {
        let max_other = if col_deg == 2 {
            MAX_DEG2_OTHER_IMPLIED_LEN
        } else {
            MAX_OTHER_ROW_LEN
        };
        check_other_rows_implied(
            st,
            (i, j, max_other),
            &col_rows[j],
            row_acts,
            &mut bounds_ok,
        );
    }
    if !bounds_ok.0 || !bounds_ok.1 {
        return None;
    }
    if st.var_types[j] != VarType::Continuous && !is_exact_int_row_pivot(st, i, pos, a_j, rhs_b) {
        return None;
    }
    let max_mult = if col_deg == 2 && (a_j.abs() - 1.0).abs() <= 1e-9 {
        1e6
    } else {
        1e4
    };
    let cond_ok = col_rows[j].iter().all(|&r2| {
        if r2 == i || !st.active_rows[r2] {
            return true;
        }
        st.row_cols[r2]
            .iter()
            .position(|&c| c == j)
            .is_none_or(|p2| {
                let mult = st.row_vals[r2][p2] / a_j;
                mult.is_finite() && mult.abs() <= max_mult
            })
    });
    cond_ok.then_some(net_fill)
}

fn exact_net_fill(
    st: &PresolveState<'_>,
    piv_row: usize,
    j: usize,
    unfixed_cols: &[usize],
    col_rows: &[Vec<usize>],
    col_deg: usize,
) -> Option<isize> {
    let mut added = 0usize;
    for &r2 in &col_rows[j] {
        if r2 == piv_row || !st.active_rows[r2] {
            continue;
        }
        let r2_cols = &st.row_cols[r2];
        if r2_cols.len() > MAX_OTHER_ROW_LEN {
            added += unfixed_cols.len() - 1;
        } else {
            for &k in unfixed_cols {
                if k != j && !r2_cols.contains(&k) {
                    added += 1;
                }
            }
        }
        if added > 64 {
            return None;
        }
    }
    let deleted = unfixed_cols.len() + col_deg - 1;
    Some(added.cast_signed() - deleted.cast_signed())
}

fn implied_bounds_from_eq(
    st: &PresolveState<'_>,
    j: usize,
    a_j: f64,
    rhs_b: f64,
    act: crate::presolve::state::RowActivity,
) -> (bool, bool) {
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
    (lb_ok, ub_ok)
}

fn check_other_rows_implied(
    st: &PresolveState<'_>,
    spec: (usize, usize, usize),
    inc_rows: &[usize],
    row_acts: &mut [Option<RowActivity>],
    bounds_ok: &mut (bool, bool),
) {
    let (piv_row, j, max_other_len) = spec;
    let (lb_ok, ub_ok) = bounds_ok;
    for &r in inc_rows {
        if *lb_ok && *ub_ok {
            break;
        }
        if r == piv_row || !st.active_rows[r] || st.row_cols[r].len() > max_other_len {
            continue;
        }
        let rhs = st.row_rhs[r];
        let lhs = st.row_lhs[r];
        if !rhs.is_finite() && !lhs.is_finite() {
            continue;
        }
        let act = get_row_act(st, row_acts, r);
        let can_rhs = rhs.is_finite() && act.inf_min <= 1;
        let can_lhs = lhs.is_finite() && act.inf_max <= 1;
        if !can_rhs && !can_lhs {
            continue;
        }
        let Some(p) = st.row_cols[r].iter().position(|&c| c == j) else {
            continue;
        };
        let c_j = st.row_vals[r][p];
        if c_j.abs() < 1e-9 {
            continue;
        }
        if can_rhs && let Some(mwo) = act.min_without(c_j, st.lb[j], st.ub[j]) {
            let b = (rhs - mwo) / c_j;
            if b.is_finite() {
                if c_j > 0.0 && b <= st.ub[j] + 1e-9 {
                    *ub_ok = true;
                } else if c_j < 0.0 && b >= st.lb[j] - 1e-9 {
                    *lb_ok = true;
                }
            }
        }
        if can_lhs && let Some(mwo) = act.max_without(c_j, st.lb[j], st.ub[j]) {
            let b = (lhs - mwo) / c_j;
            if b.is_finite() {
                if c_j > 0.0 && b >= st.lb[j] - 1e-9 {
                    *lb_ok = true;
                } else if c_j < 0.0 && b <= st.ub[j] + 1e-9 {
                    *ub_ok = true;
                }
            }
        }
    }
}

fn apply_implied_free_sub(
    st: &mut PresolveState<'_>,
    i: usize,
    piv_pos: usize,
    rhs_eff: f64,
    col_rows: &mut [Vec<usize>],
    row_acts: &mut [Option<RowActivity>],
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

    row_acts[i] = None;
    for &r in &col_rows[elim] {
        row_acts[r] = None;
    }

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
        let pre = presolve_mip(&prob, None);
        assert_eq!(pre.status, PresolveStatus::Solved);
        let out = solve_mip(&prob, &SolveConfig::default());
        assert!((out.stats.primal_bound.unwrap_or(f64::NAN) - 0.0).abs() < 1e-9);
    }

    #[test]
    fn other_row_implied_free_eliminates_equality_and_preserves_optimum() {
        // Minimize -x + 2*b + y - z
        // s.t. eq: x + y - z == 0   (alone does NOT imply x >= 0 or x <= 10!)
        //      lb: x - 2*b >= 0     (implies x >= 0!)
        //      ub: x - 5*b <= 0     (implies x <= 5 <= 10!)
        // x in [0, 10], y in [0, 4], z in [0, 6], b in {0, 1}
        let prob = MipProblem::new(
            "other_row_imp".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: -1.0,
                },
                Variable {
                    name: "y".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 4.0,
                    obj: 1.0,
                },
                Variable {
                    name: "z".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 6.0,
                    obj: -1.0,
                },
                Variable {
                    name: "b".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 2.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "eq".into(),
                    sense: RowSense::Eq,
                    lhs: 0.0,
                    rhs: 0.0,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                    vals: vec![1.0, 1.0, -1.0],
                },
                ConstraintRow {
                    name: "r_lb".into(),
                    sense: RowSense::Ge,
                    lhs: 0.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(3)],
                    vals: vec![1.0, -2.0],
                },
                ConstraintRow {
                    name: "r_ub".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(0), ColIdx(3)],
                    vals: vec![1.0, -5.0],
                },
            ],
        );
        // Optimal: b=1, x=5, y=0, z=5 => obj = -5 + 2 + 0 - 5 = -8.
        let dbg = DebugSolution::new(vec![5.0, 0.0, 5.0, 1.0], 1e-6);
        let pre = presolve_mip(&prob, Some(&dbg));
        assert!(pre.stats.vars_substituted >= 1);
        let out = solve_mip(&prob, &SolveConfig::default());
        assert!((out.stats.primal_bound.unwrap_or(f64::NAN) - (-8.0)).abs() < 1e-6);
    }

    #[test]
    fn wide_degree_two_implied_free_equality_aggregates_soundly() {
        // y == sum_{k=0..30} x_k (32-term equality > MAX_AGG_ROW_LEN=24!),
        // y in [0, 100] (implied free since 0 <= sum x_k <= 30), and y <= 10.
        let mut vars = vec![Variable {
            name: "y".into(),
            var_type: VarType::Continuous,
            lb: 0.0,
            ub: 100.0,
            obj: -1.0,
        }];
        let mut eq_cols = vec![ColIdx(0)];
        let mut eq_vals = vec![-1.0];
        for k in 0..30u32 {
            vars.push(Variable {
                name: format!("x{k}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -0.5,
            });
            eq_cols.push(ColIdx(k + 1));
            eq_vals.push(1.0);
        }
        let prob = MipProblem::new(
            "wide_deg2".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            vec![
                ConstraintRow {
                    name: "def_y".into(),
                    sense: RowSense::Eq,
                    lhs: 0.0,
                    rhs: 0.0,
                    cols: eq_cols,
                    vals: eq_vals,
                },
                ConstraintRow {
                    name: "cap_y".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 10.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
            ],
        );
        let mut dbg_sol = vec![0.0; 31];
        dbg_sol[0] = 10.0;
        for v in dbg_sol.iter_mut().skip(2).take(10) {
            *v = 1.0;
        }
        let dbg = DebugSolution::new(dbg_sol, 1e-6);
        let pre = presolve_mip(&prob, Some(&dbg));
        assert!(
            pre.stats.vars_substituted >= 1,
            "wide degree-2 implied-free y must be substituted"
        );
        let out = solve_mip(&prob, &SolveConfig::default());
        assert!((out.stats.primal_bound.unwrap_or(f64::NAN) - (-15.0)).abs() < 1e-6);
    }
}
