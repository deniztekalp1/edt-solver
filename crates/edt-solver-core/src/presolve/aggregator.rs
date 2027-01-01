//! Equality aggregation, binary-forcing equality substitution, and parallel-column reduction.

use crate::budget::Budget;
use crate::presolve::fbbt::{quantize_ratio_bits, splitmix64};
use crate::presolve::state::{PresolveState, RowActivity, count_unfixed_nz, get_row_act};
use crate::presolve::substitutions::is_exact_int_row_pivot;
use crate::presolve::{BOUND_TOL, PostsolveOp};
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

/// Pass E0 (primal-exact): Detects equality rows where a 2-value integer/binary variable
/// forces every other unfixed variable to its bounds at the two values.
pub(super) fn substitute_binary_forcing_eqs(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    let m = st.active_rows.len();
    let mut first_plan: Option<(usize, BinaryForcePlan)> = None;
    for i in 0..m {
        if i.is_multiple_of(4096) && budget.is_time_exceeded() {
            return false;
        }
        if st.is_eq_row(i, 1e-11)
            && st.row_cols[i].len() >= 3
            && let Some(plan) = detect_binary_forcing_eq(st, i)
        {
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
        if st.is_eq_row(i, 1e-11)
            && st.row_cols[i].len() >= 3
            && let Some(plan) = detect_binary_forcing_eq(st, i)
        {
            apply_binary_forcing_eq(st, i, &plan, &mut col_rows);
        }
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
    let (mut fixed_shift, mut min_all, mut max_all) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut active: Vec<(usize, f64)> = Vec::new();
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
    let (mut min1_a, mut min1_idx, mut min2_a) = (f64::INFINITY, usize::MAX, f64::INFINITY);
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
    let (half_span, rhs_eff) = (0.5 * (max_all - min_all), rhs_b - fixed_shift);
    for (idx, &(b, a_b)) in active.iter().enumerate() {
        if !is_two_val_int(st, b)
            || a_b.abs() < 1e-6
            || (a_b.abs() - half_span).abs() > 1e-6 * (1.0 + half_span)
        {
            continue;
        }
        let (lb_b, ub_b) = (st.lb[b].round(), st.ub[b].round());
        let (min_b, max_b) = if a_b > 0.0 {
            (a_b * lb_b, a_b * ub_b)
        } else {
            (a_b * ub_b, a_b * lb_b)
        };
        let (min_rest, max_rest) = (min_all - min_b, max_all - max_b);
        let (r0, r1) = (rhs_eff - a_b * lb_b, rhs_eff - a_b * ub_b);
        let tol = 1e-10_f64.min(1e-7 * if idx == min1_idx { min2_a } else { min1_a });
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
            let (slope, offset) = (v1 - v0, v0 - (v1 - v0) * lb_b);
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
    st.active_rows[row_idx] = false;
    st.stats.rows_removed += 1;
    for &(k, offset, slope) in &plan.subs {
        if st.substituted[k] || st.is_fixed(k) {
            continue;
        }
        let terms = if slope.abs() > 1e-13 {
            vec![(plan.bin_col, slope)]
        } else {
            Vec::new()
        };
        st.commit_linear_sub(
            row_idx,
            k,
            offset,
            terms,
            col_rows,
            Some(("presolve_bin_force_le", "presolve_bin_force_ge")),
        );
    }
}

/// Pass E3: Aggregates implied-free continuous and exact-integral columns in equality rows.
pub(super) fn substitute_implied_free_cols(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    let m = st.active_rows.len();
    let mut start_row = None;
    for i in 0..m {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return false;
        }
        if st.is_eq_row(i, 1e-11)
            && st.row_cols[i].len() >= 2
            && (2..=MAX_DEG2_AGG_ROW_LEN).contains(&count_unfixed_nz(st, i))
        {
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

fn select_implied_free_pivot(
    st: &PresolveState<'_>,
    i: usize,
    rhs_b: f64,
    col_rows: &[Vec<usize>],
    pos_fill_budget: isize,
    row_acts: &mut [Option<RowActivity>],
) -> Option<(usize, f64, isize)> {
    let mut unfixed_cols = Vec::with_capacity(MAX_AGG_ROW_LEN);
    let (mut row_max_abs, mut fixed_shift) = (0.0_f64, 0.0_f64);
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
    if unfixed_cols.len() < 2 || row_max_abs <= 1e-12 {
        return None;
    }
    let wide_deg2 = unfixed_cols.len() > MAX_AGG_ROW_LEN;
    if wide_deg2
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
    let act = get_row_act(st, i, row_acts);
    let mut best_cand: Option<(isize, f64, usize)> = None;
    for (pos, (&j, &a_j)) in st.row_cols[i].iter().zip(st.row_vals[i].iter()).enumerate() {
        let Some(net_fill) = eval_implied_free_cand(
            st,
            (i, pos, j),
            (a_j, rhs_b, rhs_b - fixed_shift, row_max_abs),
            (&unfixed_cols, wide_deg2, pos_fill_budget, act, col_rows),
            row_acts,
        ) else {
            continue;
        };
        if best_cand.is_none_or(|(bf, ba, _)| net_fill < bf || (net_fill == bf && a_j.abs() > ba)) {
            best_cand = Some((net_fill, a_j.abs(), pos));
        }
    }
    best_cand.map(|(nf, _, pos)| (pos, fixed_shift, nf))
}

fn eval_implied_free_cand(
    st: &PresolveState<'_>,
    (i, pos, j): (usize, usize, usize),
    (a_j, rhs_b, rhs_eff, row_max_abs): (f64, f64, f64, f64),
    (unfixed_cols, wide_deg2_only, pos_fill_budget, act, col_rows): (
        &[usize],
        bool,
        isize,
        RowActivity,
        &[Vec<usize>],
    ),
    row_acts: &mut [Option<RowActivity>],
) -> Option<isize> {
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
        let base_limit = match (st.var_types[j] == VarType::Continuous, col_deg) {
            (true, ..=6) => 8,
            (true, ..=10) => 4,
            (false, ..=4) => 3,
            _ => 1,
        };
        if nf > base_limit.min(pos_fill_budget) {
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
    if !bounds_ok.0
        || !bounds_ok.1
        || (st.var_types[j] != VarType::Continuous
            && !is_exact_int_row_pivot(st, i, pos, a_j, rhs_b))
    {
        return None;
    }
    let max_mult = if col_deg == 2 && (a_j.abs() - 1.0).abs() <= 1e-9 {
        1e6
    } else {
        1e4
    };
    let cond_ok = col_rows[j].iter().all(|&r2| {
        r2 == i
            || !st.active_rows[r2]
            || st.row_cols[r2]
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
            added += unfixed_cols
                .iter()
                .filter(|&&k| k != j && !r2_cols.contains(&k))
                .count();
        }
        if added > 64 {
            return None;
        }
    }
    Some(added.cast_signed() - (unfixed_cols.len() + col_deg - 1).cast_signed())
}

fn implied_bounds_from_eq(
    st: &PresolveState<'_>,
    j: usize,
    a_j: f64,
    rhs_b: f64,
    act: RowActivity,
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
    (
        !st.lb[j].is_finite() || (imp_lb.is_finite() && imp_lb >= st.lb[j] - 1e-9),
        !st.ub[j].is_finite() || (imp_ub.is_finite() && imp_ub <= st.ub[j] + 1e-9),
    )
}

fn check_other_rows_implied(
    st: &PresolveState<'_>,
    (piv_row, j, max_other_len): (usize, usize, usize),
    inc_rows: &[usize],
    row_acts: &mut [Option<RowActivity>],
    (lb_ok, ub_ok): &mut (bool, bool),
) {
    for &r in inc_rows {
        if *lb_ok && *ub_ok {
            break;
        }
        let (rhs, lhs) = (st.row_rhs[r], st.row_lhs[r]);
        if r == piv_row
            || !st.active_rows[r]
            || st.row_cols[r].len() > max_other_len
            || (!rhs.is_finite() && !lhs.is_finite())
        {
            continue;
        }
        let act = get_row_act(st, r, row_acts);
        let (can_rhs, can_lhs) = (
            rhs.is_finite() && act.inf_min <= 1,
            lhs.is_finite() && act.inf_max <= 1,
        );
        let Some(p) = (can_rhs || can_lhs)
            .then(|| st.row_cols[r].iter().position(|&c| c == j))
            .flatten()
        else {
            continue;
        };
        let c_j = st.row_vals[r][p];
        if c_j.abs() < 1e-9 {
            continue;
        }
        let mut mark = |b: f64, is_ub: bool| {
            if b.is_finite() {
                if is_ub && b <= st.ub[j] + 1e-9 {
                    *ub_ok = true;
                } else if !is_ub && b >= st.lb[j] - 1e-9 {
                    *lb_ok = true;
                }
            }
        };
        if can_rhs && let Some(mwo) = act.min_without(c_j, st.lb[j], st.ub[j]) {
            mark((rhs - mwo) / c_j, c_j > 0.0);
        }
        if can_lhs && let Some(mwo) = act.max_without(c_j, st.lb[j], st.ub[j]) {
            mark((lhs - mwo) / c_j, c_j < 0.0);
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
    let (elim, a_j) = (st.row_cols[i][piv_pos], st.row_vals[i][piv_pos]);
    let sub_terms: Vec<(usize, f64)> = st.row_cols[i]
        .iter()
        .zip(st.row_vals[i].iter())
        .enumerate()
        .filter_map(|(p, (&k, &a_k))| {
            (p != piv_pos && a_k.abs() > 1e-13 && !st.substituted[k] && !st.is_fixed(k))
                .then_some((k, -a_k / a_j))
        })
        .collect();
    st.active_rows[i] = false;
    st.stats.rows_removed += 1;
    row_acts[i] = None;
    for &r in &col_rows[elim] {
        row_acts[r] = None;
    }
    st.commit_linear_sub(
        i,
        elim,
        rhs_eff / a_j,
        sub_terms,
        col_rows,
        Some(("presolve_implied_free_le", "presolve_implied_free_ge")),
    );
}

/// Pass P: Eliminates zero-incidence empty columns and parallel/dominated columns.
pub(super) fn eliminate_parallel_cols(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    let (n, m) = (st.num_vars(), st.active_rows.len());
    if n < 2 || m == 0 {
        return false;
    }
    let obj_sign = st.obj_sign();
    let (mut col_entries, mut col_dup): (Vec<Vec<(usize, f64)>>, Vec<bool>) =
        (vec![Vec::new(); n], vec![false; n]);
    for i in 0..m {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return false;
        }
        if !st.active_rows[i] {
            continue;
        }
        for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
            if a.abs() <= 1e-13 || st.substituted[j] || st.is_fixed(j) {
                continue;
            }
            if col_entries[j].last().is_some_and(|&(r, _)| r == i) {
                col_dup[j] = true;
            } else {
                col_entries[j].push((i, a));
            }
        }
    }

    let mut changed = fix_empty_cols(st, &col_entries, obj_sign);
    if !budget.is_time_exceeded() {
        let mut buckets: Vec<(usize, u64, usize)> = Vec::new();
        for j in 0..n {
            if st.substituted[j] || st.is_fixed(j) || col_dup[j] || col_entries[j].is_empty() {
                continue;
            }
            let first_a = col_entries[j][0].1;
            if first_a.abs() <= 1e-12 {
                continue;
            }
            let mut h = 0u64;
            for &(r, a) in &col_entries[j] {
                let q = quantize_ratio_bits(a / first_a);
                h = h.wrapping_add(splitmix64(
                    (r as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ splitmix64(q),
                ));
            }
            buckets.push((col_entries[j].len(), h, j));
        }
        if buckets.len() >= 2 {
            buckets.sort_unstable();
            let mut row_acts: Vec<Option<RowActivity>> = vec![None; m];
            let (mut start, mut processed) = (0usize, 0usize);
            while start < buckets.len() {
                if processed.is_multiple_of(256) && budget.is_time_exceeded() {
                    break;
                }
                let (len, h, _) = buckets[start];
                let mut end = start + 1;
                while end < buckets.len() && buckets[end].0 == len && buckets[end].1 == h {
                    end += 1;
                }
                if end - start >= 2 {
                    processed += end - start;
                    changed |= reduce_parallel_col_bucket(
                        st,
                        &col_entries,
                        &mut row_acts,
                        &buckets[start..end],
                        obj_sign,
                    );
                }
                start = end;
            }
        }
    }
    if changed {
        st.verify_debug_witness("presolve_parallel_cols");
    }
    changed
}

fn fix_empty_cols(
    st: &mut PresolveState<'_>,
    col_entries: &[Vec<(usize, f64)>],
    obj_sign: f64,
) -> bool {
    let mut changed = false;
    for (j, entries) in col_entries.iter().enumerate() {
        if !entries.is_empty() || st.substituted[j] || st.is_fixed(j) {
            continue;
        }
        let c_min = obj_sign * st.work_obj[j];
        let target = if c_min > 1e-9 {
            st.lb[j].is_finite().then_some(st.lb[j])
        } else if c_min < -1e-9 {
            st.ub[j].is_finite().then_some(st.ub[j])
        } else if st.lb[j].is_finite() {
            Some(st.lb[j])
        } else if st.ub[j].is_finite() {
            Some(st.ub[j])
        } else {
            Some(0.0)
        };
        if let Some(v) = target {
            st.witness_fix_var(j, v, "presolve_empty_col");
            st.lb[j] = v;
            st.ub[j] = v;
            st.stats.bounds_tightened += 1;
            changed = true;
        }
    }
    changed
}

fn reduce_parallel_col_bucket(
    st: &mut PresolveState<'_>,
    col_entries: &[Vec<(usize, f64)>],
    row_acts: &mut [Option<RowActivity>],
    bucket: &[(usize, u64, usize)],
    obj_sign: f64,
) -> bool {
    let mut groups: Vec<Vec<(usize, f64)>> = Vec::new();
    for &(_, _, j) in bucket {
        if st.substituted[j] || st.is_fixed(j) {
            continue;
        }
        let ej = &col_entries[j];
        let placed = groups.iter_mut().any(|grp| {
            let er = &col_entries[grp[0].0];
            let scale = ej[0].1 / er[0].1;
            let exact = scale.is_finite()
                && scale > 1e-4
                && scale < 1e4
                && er.iter().zip(ej.iter()).all(|(&(r1, a1), &(r2, a2))| {
                    r1 == r2 && (a2 - scale * a1).abs() <= 1e-10 * (1.0 + a2.abs())
                });
            if exact {
                grp.push((j, scale));
            }
            exact
        });
        if !placed {
            groups.push(vec![(j, 1.0)]);
        }
    }
    let mut changed = false;
    for grp in groups {
        if grp.len() < 2 {
            continue;
        }
        let (mut cont_cols, mut int_cols): (Vec<_>, Vec<_>) = grp
            .into_iter()
            .partition(|&(j, _)| st.var_types[j] == VarType::Continuous);
        if cont_cols.len() >= 2 {
            changed |= reduce_continuous_group(st, col_entries, &mut cont_cols, obj_sign);
        }
        if int_cols.len() >= 2 {
            changed |= reduce_integer_group(st, col_entries, row_acts, &mut int_cols, obj_sign);
        }
    }
    changed
}

fn reduce_continuous_group(
    st: &mut PresolveState<'_>,
    col_entries: &[Vec<(usize, f64)>],
    cols: &mut [(usize, f64)],
    obj_sign: f64,
) -> bool {
    cols.sort_by(|&(j1, s1), &(j2, s2)| {
        (obj_sign * st.work_obj[j1] / s1)
            .total_cmp(&(obj_sign * st.work_obj[j2] / s2))
            .then_with(|| j1.cmp(&j2))
    });
    let mut changed = false;
    for (fix_to_lb, dom_opt) in [
        (
            true,
            cols.iter().find(|&&(j, _)| !st.ub[j].is_finite()).copied(),
        ),
        (
            false,
            cols.iter()
                .rev()
                .find(|&&(j, _)| !st.lb[j].is_finite())
                .copied(),
        ),
    ] {
        let Some((dom, s_dom)) = dom_opt else {
            continue;
        };
        let c_dom = obj_sign * st.work_obj[dom] / s_dom;
        for &(other, s_other) in cols.iter() {
            if other == dom || st.substituted[other] || st.is_fixed(other) {
                continue;
            }
            let c_other = obj_sign * st.work_obj[other] / s_other;
            let (bnd, ok, lbl) = if fix_to_lb {
                (
                    st.lb[other],
                    c_dom <= c_other + 1e-11,
                    "presolve_par_cont_p2a",
                )
            } else {
                (
                    st.ub[other],
                    c_dom >= c_other - 1e-11,
                    "presolve_par_cont_p2b",
                )
            };
            if ok && bnd.is_finite() {
                st.witness_transfer_to_dom(dom, other, bnd, s_other / s_dom, lbl);
                if fix_to_lb {
                    st.ub[other] = bnd;
                } else {
                    st.lb[other] = bnd;
                }
                st.stats.bounds_tightened += 1;
                changed = true;
            }
        }
    }
    let mut keep_opt: Option<(usize, f64, f64)> = None;
    for &(j, s) in cols.iter() {
        if st.substituted[j] || st.is_fixed(j) {
            continue;
        }
        let cj = obj_sign * st.work_obj[j] / s;
        if let Some((keep, s_keep, c_keep)) = keep_opt {
            let rel_scale = s / s_keep;
            if (cj - c_keep).abs() <= 1e-10 * (1.0 + c_keep.abs())
                && (1e-4..=1e4).contains(&rel_scale)
                && can_merge_bounds(st.lb[keep], st.ub[keep], st.lb[j], st.ub[j], false)
            {
                apply_parallel_col_merge(st, col_entries, keep, j, rel_scale, false);
                changed = true;
                continue;
            }
        }
        keep_opt = Some((j, s, cj));
    }
    changed
}

fn reduce_integer_group(
    st: &mut PresolveState<'_>,
    col_entries: &[Vec<(usize, f64)>],
    row_acts: &mut [Option<RowActivity>],
    cols: &mut [(usize, f64)],
    obj_sign: f64,
) -> bool {
    cols.sort_by(|&(j1, s1), &(j2, s2)| {
        s1.total_cmp(&s2).then_with(|| {
            (obj_sign * st.work_obj[j1])
                .total_cmp(&(obj_sign * st.work_obj[j2]))
                .then_with(|| j1.cmp(&j2))
        })
    });
    let (mut changed, mut i) = (false, 0usize);
    while i < cols.len() {
        let base_s = cols[i].1;
        let mut end = i + 1;
        while end < cols.len() && (cols[end].1 - base_s).abs() <= 1e-10 * (1.0 + base_s.abs()) {
            end += 1;
        }
        if end - i >= 2 {
            changed |= reduce_unit_integer_subgroup(
                st,
                col_entries,
                row_acts,
                &mut cols[i..end],
                obj_sign,
            );
        }
        i = end;
    }
    changed
}

fn reduce_unit_integer_subgroup(
    st: &mut PresolveState<'_>,
    col_entries: &[Vec<(usize, f64)>],
    row_acts: &mut [Option<RowActivity>],
    sub: &mut [(usize, f64)],
    obj_sign: f64,
) -> bool {
    sub.sort_by(|&(j1, _), &(j2, _)| {
        (obj_sign * st.work_obj[j1])
            .total_cmp(&(obj_sign * st.work_obj[j2]))
            .then_with(|| j1.cmp(&j2))
    });
    let is_bin01 = |st: &PresolveState<'_>, j: usize| {
        st.var_types[j] == VarType::Binary
            && st.lb[j].abs() <= 1e-9
            && (st.ub[j] - 1.0).abs() <= 1e-9
    };
    let (mut changed, best) = (false, sub[0].0);
    if is_bin01(st, best) {
        let c_best = obj_sign * st.work_obj[best];
        let has_clique = has_binary_clique_witness(st, &col_entries[best], row_acts);
        let is_unit_cover = !has_clique && all_rows_unit_covering(st, &col_entries[best], row_acts);
        if has_clique || is_unit_cover {
            for &(other, _) in &sub[1..] {
                if st.substituted[other] || st.is_fixed(other) || !is_bin01(st, other) {
                    continue;
                }
                let c_other = obj_sign * st.work_obj[other];
                if c_best <= c_other + 1e-11 && (has_clique || c_other >= -1e-11) {
                    st.witness_dom_binary_zero(best, other);
                    st.ub[other] = 0.0;
                    st.stats.bounds_tightened += 1;
                    changed = true;
                }
            }
        }
    }
    let mut keep_opt: Option<(usize, f64)> = None;
    for &(j, _) in sub.iter() {
        if st.substituted[j] || st.is_fixed(j) {
            continue;
        }
        let cj = obj_sign * st.work_obj[j];
        if let Some((keep, c_keep)) = keep_opt
            && (cj - c_keep).abs() <= 1e-10 * (1.0 + c_keep.abs())
            && can_merge_bounds(st.lb[keep], st.ub[keep], st.lb[j], st.ub[j], true)
        {
            apply_parallel_col_merge(st, col_entries, keep, j, 1.0, true);
            changed = true;
            continue;
        }
        keep_opt = Some((j, cj));
    }
    changed
}

fn has_binary_clique_witness(
    st: &PresolveState<'_>,
    entries: &[(usize, f64)],
    row_acts: &mut [Option<RowActivity>],
) -> bool {
    entries.iter().any(|&(r, a)| {
        let act = get_row_act(st, r, row_acts);
        (a > 0.0
            && st.row_rhs[r].is_finite()
            && act.inf_min == 0
            && act.fin_min + 2.0 * a > st.row_rhs[r] + 1e-7)
            || (a < 0.0
                && st.row_lhs[r].is_finite()
                && act.inf_max == 0
                && act.fin_max + 2.0 * a < st.row_lhs[r] - 1e-7)
    })
}

fn all_rows_unit_covering(
    st: &PresolveState<'_>,
    entries: &[(usize, f64)],
    row_acts: &mut [Option<RowActivity>],
) -> bool {
    !entries.is_empty()
        && entries.iter().all(|&(r, a)| {
            let act = get_row_act(st, r, row_acts);
            if a > 0.0 {
                !st.row_rhs[r].is_finite()
                    && st.row_lhs[r].is_finite()
                    && act.inf_min == 0
                    && act.fin_min + a >= st.row_lhs[r] - 1e-7
            } else {
                !st.row_lhs[r].is_finite()
                    && st.row_rhs[r].is_finite()
                    && act.inf_max == 0
                    && act.fin_max + a <= st.row_rhs[r] + 1e-7
            }
        })
}

fn can_merge_bounds(kl: f64, ku: f64, dl: f64, du: f64, is_int: bool) -> bool {
    let both_fin = kl.is_finite() && ku.is_finite() && dl.is_finite() && du.is_finite();
    both_fin
        || (!is_int && ((!ku.is_finite() && dl.is_finite()) || (!kl.is_finite() && du.is_finite())))
}

fn apply_parallel_col_merge(
    st: &mut PresolveState<'_>,
    col_entries: &[Vec<(usize, f64)>],
    keep: usize,
    drop: usize,
    scale: f64,
    is_int: bool,
) {
    let (keep_lb, keep_ub, drop_lb, drop_ub) = (st.lb[keep], st.ub[keep], st.lb[drop], st.ub[drop]);
    st.lb[keep] = keep_lb + scale * drop_lb;
    st.ub[keep] = keep_ub + scale * drop_ub;
    if is_int
        && st.var_types[keep] == VarType::Binary
        && (st.lb[keep] < -1e-9 || st.ub[keep] > 1.0 + 1e-9)
    {
        st.var_types[keep] = VarType::Integer;
    }
    st.witness_merge_parallel_cols(keep, drop, scale, is_int, "presolve_par_col_merge");
    for &(r, _) in &col_entries[drop] {
        if !st.active_rows[r] {
            continue;
        }
        let mut p = 0;
        while p < st.row_cols[r].len() {
            if st.row_cols[r][p] == drop {
                st.row_cols[r].swap_remove(p);
                st.row_vals[r].swap_remove(p);
            } else {
                p += 1;
            }
        }
    }
    st.work_obj[drop] = 0.0;
    st.substituted[drop] = true;
    st.postsolve_ops.push(PostsolveOp::ParallelColSplit {
        keep_orig: keep,
        drop_orig: drop,
        scale,
        keep_lb,
        keep_ub,
        drop_lb,
        drop_ub,
        is_int,
    });
    st.stats.vars_substituted += 1;
}

#[cfg(test)]
mod tests {
    use crate::index::ColIdx;
    use crate::paranoia::DebugSolution;
    use crate::presolve::{PresolveStatus, presolve_mip};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::search::heuristics::verify_original_solution;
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
        assert_eq!(
            presolve_mip(&prob, Some(&dbg)).status,
            PresolveStatus::Solved
        );
        assert!(
            (solve_mip(&prob, &SolveConfig::default())
                .stats
                .primal_bound
                .unwrap_or(f64::NAN)
                - (-3.0))
                .abs()
                < 1e-9
        );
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
        assert_eq!(presolve_mip(&prob, None).status, PresolveStatus::Solved);
        assert!(
            (solve_mip(&prob, &SolveConfig::default())
                .stats
                .primal_bound
                .unwrap_or(f64::NAN)
                - 0.0)
                .abs()
                < 1e-9
        );
    }

    #[test]
    fn other_row_implied_free_eliminates_equality_and_preserves_optimum() {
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
        let dbg = DebugSolution::new(vec![5.0, 0.0, 5.0, 1.0], 1e-6);
        assert!(presolve_mip(&prob, Some(&dbg)).stats.vars_substituted >= 1);
        assert!(
            (solve_mip(&prob, &SolveConfig::default())
                .stats
                .primal_bound
                .unwrap_or(f64::NAN)
                - (-8.0))
                .abs()
                < 1e-6
        );
    }

    #[test]
    fn wide_degree_two_implied_free_equality_aggregates_soundly() {
        let mut vars = vec![Variable {
            name: "y".into(),
            var_type: VarType::Continuous,
            lb: 0.0,
            ub: 100.0,
            obj: -1.0,
        }];
        let (mut eq_cols, mut eq_vals) = (vec![ColIdx(0)], vec![-1.0]);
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
        assert!(presolve_mip(&prob, Some(&dbg)).stats.vars_substituted >= 1);
        assert!(
            (solve_mip(&prob, &SolveConfig::default())
                .stats
                .primal_bound
                .unwrap_or(f64::NAN)
                - (-15.0))
                .abs()
                < 1e-6
        );
    }

    #[test]
    fn parallel_cols_dominates_clique_covering_and_merges_equal_cost() {
        let vars = (0..3)
            .map(|i| Variable {
                name: format!("x{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 1.0,
            })
            .collect();
        let p_merge = MipProblem::new(
            "pmerge".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            vec![ConstraintRow {
                name: "r0".into(),
                sense: RowSense::Ge,
                lhs: 2.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![1.0, 1.0, 1.0],
            }],
        );
        assert!(presolve_mip(&p_merge, None).reduced.num_vars() <= 1);
        let sol_out = solve_mip(&p_merge, &SolveConfig::default());
        assert_eq!(sol_out.stats.primal_bound, Some(2.0));
        if let Some(ref sol) = sol_out.solution {
            assert!(verify_original_solution(&p_merge, &sol.values).is_some());
        }

        let p_dom = MipProblem::new(
            "pdom".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "b0".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 2.0,
                },
                Variable {
                    name: "b1".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 5.0,
                },
                Variable {
                    name: "y0".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: f64::INFINITY,
                    obj: 1.0,
                },
                Variable {
                    name: "y1".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: f64::INFINITY,
                    obj: 5.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "clq".into(),
                    sense: RowSense::Eq,
                    lhs: 1.0,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "cov".into(),
                    sense: RowSense::Ge,
                    lhs: 3.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(3)],
                    vals: vec![1.0, 1.0, 1.0, 2.0],
                },
            ],
        );
        let pre2 = presolve_mip(&p_dom, None);
        assert_ne!(pre2.status, PresolveStatus::Infeasible);
        assert_eq!(pre2.map.fixed_values[1], Some(0.0));
        assert_eq!(pre2.map.fixed_values[3], Some(0.0));
        assert!(
            (solve_mip(&p_dom, &SolveConfig::default())
                .stats
                .primal_bound
                .unwrap_or(99.0)
                - 4.0)
                .abs()
                <= 1e-6
        );
    }
}
