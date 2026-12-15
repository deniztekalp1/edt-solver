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

struct DoubletonLocks {
    cands: Vec<usize>,
    down_off: Vec<usize>,
    down_data: Vec<(usize, f64)>,
    up_off: Vec<usize>,
    up_data: Vec<(usize, f64)>,
    cand_invalid: Vec<bool>,
}

impl DoubletonLocks {
    #[inline]
    fn down_slice(&self, ci: usize) -> &[(usize, f64)] {
        &self.down_data[self.down_off[ci]..self.down_off[ci + 1]]
    }

    #[inline]
    fn up_slice(&self, ci: usize) -> &[(usize, f64)] {
        &self.up_data[self.up_off[ci]..self.up_off[ci + 1]]
    }
}

fn count_doubleton_locks(st: &PresolveState<'_>, budget: Budget) -> Option<(Vec<u8>, Vec<u8>)> {
    let n = st.num_vars();
    let mut d_cnt = vec![0u8; n];
    let mut u_cnt = vec![0u8; n];
    for i in 0..st.active_rows.len() {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return None;
        }
        if !st.active_rows[i] {
            continue;
        }
        let has_lhs = st.row_lhs[i].is_finite();
        let has_rhs = st.row_rhs[i].is_finite();
        let two_sided = has_lhs && has_rhs;
        for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
            if a.abs() <= 1e-13 || st.substituted[j] || st.is_fixed(j) || d_cnt[j] == u8::MAX {
                continue;
            }
            if st.var_types[j] != VarType::Continuous || two_sided {
                d_cnt[j] = u8::MAX;
                continue;
            }
            let (cur, other) = if (has_lhs && a > 0.0) || (has_rhs && a < 0.0) {
                (&mut d_cnt[j], u_cnt[j])
            } else {
                (&mut u_cnt[j], d_cnt[j])
            };
            if *cur >= 64 || (*cur >= 1 && other > 1) {
                d_cnt[j] = u8::MAX;
            } else {
                *cur += 1;
            }
        }
    }
    Some((d_cnt, u_cnt))
}

fn collect_doubleton_locks(st: &PresolveState<'_>, budget: Budget) -> Option<DoubletonLocks> {
    let n = st.num_vars();
    let (d_cnt, u_cnt) = count_doubleton_locks(st, budget)?;
    let mut cands = Vec::new();
    let mut col_to_cand = vec![u32::MAX; n];
    let mut down_off = vec![0usize];
    let mut up_off = vec![0usize];
    for j in 0..n {
        if d_cnt[j] == u8::MAX {
            continue;
        }
        let (d, u) = (d_cnt[j] as usize, u_cnt[j] as usize);
        if (d == 1 && u >= 1) || (u == 1 && d >= 1) {
            col_to_cand[j] = cands.len() as u32;
            cands.push(j);
            down_off.push(down_off.last().copied().unwrap_or(0) + d);
            up_off.push(up_off.last().copied().unwrap_or(0) + u);
        }
    }
    if cands.is_empty() {
        return None;
    }

    let mut down_data = vec![(0usize, 0.0_f64); down_off.last().copied().unwrap_or(0)];
    let mut up_data = vec![(0usize, 0.0_f64); up_off.last().copied().unwrap_or(0)];
    let mut d_cur = down_off[..cands.len()].to_vec();
    let mut u_cur = up_off[..cands.len()].to_vec();
    let mut cand_invalid = vec![false; cands.len()];

    for i in 0..st.active_rows.len() {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return None;
        }
        if !st.active_rows[i] {
            continue;
        }
        let (has_lhs, has_rhs) = (st.row_lhs[i].is_finite(), st.row_rhs[i].is_finite());
        if has_lhs == has_rhs {
            continue;
        }
        for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
            let ci_u32 = col_to_cand[j];
            if ci_u32 == u32::MAX || a.abs() <= 1e-13 || st.substituted[j] || st.is_fixed(j) {
                continue;
            }
            let ci = ci_u32 as usize;
            let (data, cur, start) = if (has_lhs && a > 0.0) || (has_rhs && a < 0.0) {
                (&mut down_data, &mut d_cur[ci], down_off[ci])
            } else {
                (&mut up_data, &mut u_cur[ci], up_off[ci])
            };
            if *cur > start && data[*cur - 1].0 == i {
                cand_invalid[ci] = true;
            }
            data[*cur] = (i, a);
            *cur += 1;
        }
    }
    Some(DoubletonLocks {
        cands,
        down_off,
        down_data,
        up_off,
        up_data,
        cand_invalid,
    })
}

/// Pass E2c: Eliminates continuous variables with 1 down-lock and `1..=3` up-locks (or vice versa)
/// whose box bounds are implied by their locking rows (`HiGHS` Rule 8 / Fourier-Motzkin).
/// Always removes 1 variable, 1 row, and has non-positive or tiny fill-in.
pub(super) fn eliminate_doubleton_ineq_cols(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    let n = st.num_vars();
    if n == 0 || st.active_rows.is_empty() {
        return false;
    }
    let obj_sign = match st.problem.obj_sense {
        ObjSense::Minimize => 1.0,
        ObjSense::Maximize => -1.0,
    };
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
    changed
}

fn try_eliminate_doubleton_col(
    st: &mut PresolveState<'_>,
    cand: (usize, usize),
    locks: &DoubletonLocks,
    obj_sign: f64,
    col_dirty: &mut [bool],
    row_acts: &mut [Option<RowActivity>],
) -> bool {
    let (ci, j) = cand;
    let c_min = obj_sign * st.work_obj[j];
    if st.debug_sol.is_some() && c_min.abs() > 1e-12 {
        return false;
    }
    let d_rows = locks.down_slice(ci);
    let u_rows = locks.up_slice(ci);
    let can_sub_lo = d_rows.len() == 1 && c_min >= 0.0;
    let can_sub_hi = u_rows.len() == 1 && c_min <= 0.0;
    if !can_sub_lo && !can_sub_hi {
        return false;
    }
    let sub_from_lo = if can_sub_lo && can_sub_hi {
        st.row_cols[d_rows[0].0].len() <= st.row_cols[u_rows[0].0].len()
    } else {
        can_sub_lo
    };

    let ((r_sub, a_sub), targets) = if sub_from_lo {
        (d_rows[0], u_rows)
    } else {
        (u_rows[0], d_rows)
    };
    if !st.active_rows[r_sub]
        || targets
            .iter()
            .any(|&(r, _)| !st.active_rows[r] || r == r_sub)
    {
        return false;
    }

    if targets.len() == 1 {
        if st.row_cols[r_sub].len() + st.row_cols[targets[0].0].len() > 128 {
            return false;
        }
        if count_unfixed_nz(st, r_sub) < 2 {
            return false;
        }
    } else {
        if targets.iter().any(|&(r, _)| st.row_cols[r].len() > 64) {
            return false;
        }
        let max_sub = match targets.len() {
            2 => 5,
            3 => 3,
            _ => 2,
        };
        let sub_unfixed = count_unfixed_nz(st, r_sub);
        if sub_unfixed < 2 || sub_unfixed > max_sub {
            return false;
        }
    }

    let lb_ok = !st.lb[j].is_finite()
        || d_rows
            .iter()
            .any(|&ra| row_implies_bound(st, row_acts, ra, j, true, st.lb[j]));
    let ub_ok = !st.ub[j].is_finite()
        || u_rows
            .iter()
            .any(|&ra| row_implies_bound(st, row_acts, ra, j, false, st.ub[j]));
    if !lb_ok || !ub_ok {
        return false;
    }

    let limit_rhs = if st.row_rhs[r_sub].is_finite() {
        st.row_rhs[r_sub]
    } else {
        st.row_lhs[r_sub]
    };
    if !limit_rhs.is_finite()
        || a_sub.abs() < 1e-6
        || (st.work_obj[j] / a_sub).abs() > 1e6
        || (limit_rhs / a_sub).abs() > 1e12
    {
        return false;
    }
    let max_sub_ratio = if (a_sub.abs() - 1.0).abs() <= 1e-9 {
        1e9
    } else {
        1e6
    };
    if st.row_vals[r_sub]
        .iter()
        .any(|&a_k| (a_k / a_sub).abs() > max_sub_ratio)
    {
        return false;
    }
    for &(_, a_t) in targets {
        if a_t.abs() < 1e-6 || (a_t / a_sub).abs() > 1e4 {
            return false;
        }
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

fn count_unfixed_nz(st: &PresolveState<'_>, r: usize) -> usize {
    st.row_cols[r]
        .iter()
        .zip(st.row_vals[r].iter())
        .filter(|&(&c, &a)| a.abs() > 1e-13 && !st.substituted[c] && !st.is_fixed(c))
        .count()
}

fn row_implies_bound(
    st: &PresolveState<'_>,
    row_acts: &mut [Option<RowActivity>],
    row_coeff: (usize, f64),
    j: usize,
    check_lb: bool,
    bound: f64,
) -> bool {
    let (r, a) = row_coeff;
    if a.abs() < 1e-9 {
        return false;
    }
    let act = if let Some(cached) = row_acts[r] {
        cached
    } else {
        let computed = compute_row_activity(&st.row_cols[r], &st.row_vals[r], &st.lb, &st.ub);
        row_acts[r] = Some(computed);
        computed
    };
    if check_lb {
        let imp = if a > 0.0 && st.row_lhs[r].is_finite() {
            act.max_without(a, st.lb[j], st.ub[j])
                .map(|mx| (st.row_lhs[r] - mx) / a)
        } else if a < 0.0 && st.row_rhs[r].is_finite() {
            act.min_without(a, st.lb[j], st.ub[j])
                .map(|mn| (st.row_rhs[r] - mn) / a)
        } else {
            None
        };
        imp.is_some_and(|v| v.is_finite() && v >= bound - 1e-9)
    } else {
        let imp = if a > 0.0 && st.row_rhs[r].is_finite() {
            act.min_without(a, st.lb[j], st.ub[j])
                .map(|mn| (st.row_rhs[r] - mn) / a)
        } else if a < 0.0 && st.row_lhs[r].is_finite() {
            act.max_without(a, st.lb[j], st.ub[j])
                .map(|mx| (st.row_lhs[r] - mx) / a)
        } else {
            None
        };
        imp.is_some_and(|v| v.is_finite() && v <= bound + 1e-9)
    }
}

fn apply_doubleton_sub(
    st: &mut PresolveState<'_>,
    elim: usize,
    sub_spec: (usize, f64, f64),
    targets: &[(usize, f64)],
    col_dirty: &mut [bool],
    row_acts: &mut [Option<RowActivity>],
) {
    let (r_sub, a_sub, limit_rhs) = sub_spec;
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
    let mut sub_terms = Vec::with_capacity(st.row_cols[r_sub].len());
    for (&k, &a_k) in st.row_cols[r_sub].iter().zip(st.row_vals[r_sub].iter()) {
        if k != elim && a_k.abs() > 1e-13 && !st.substituted[k] {
            sub_terms.push((k, -a_k / a_sub));
        }
    }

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
            if add_k.abs() <= 1e-13 {
                continue;
            }
            if let Some(pos_k) = st.row_cols[r_t].iter().position(|&c| c == k) {
                let merged = st.row_vals[r_t][pos_k] + add_k;
                if merged.abs() <= 1e-13 {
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
        // Classic b1c1s1 pattern:
        // x <= 120 (box), x - 480*y <= 0 (y cont in [0,1]), y - u <= 0 (u bin in {0,1}),
        // min 10*u - x -> y is eliminated (x/480 <= u), then binary coeff tightening
        // tightens x - 480*u <= 0 to x - 120*u <= 0! Optimal: u=1, y=0.25, x=120, obj=-110.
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
        assert!(
            pre.stats.vars_substituted >= 1,
            "proxy y must be substituted"
        );
        assert!(
            pre.stats.coeffs_tightened >= 1,
            "u coeff must tighten from -480 to -120"
        );
        let out = solve_mip(&prob, &SolveConfig::default());
        assert!((out.stats.primal_bound.unwrap_or(f64::NAN) - (-110.0)).abs() < 1e-6);
    }
}
