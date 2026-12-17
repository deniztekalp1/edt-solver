//! Parallel column detection, clique/covering/unbounded column dominance, and equal-cost merging.
//!
//! Uses zero-allocation deterministic `u64` column hashing (`splitmix64`) and sorted bucket scans
//! so large set-covering, set-partitioning, and network instances reduce in milliseconds without
//! hash-map nondeterminism.

use crate::budget::Budget;
use crate::presolve::PostsolveOp;
use crate::presolve::fbbt::{quantize_ratio_bits, splitmix64};
use crate::presolve::state::{PresolveState, RowActivity, compute_row_activity};
use crate::problem::{ObjSense, VarType};

/// Pass P: Eliminates zero-incidence empty columns and parallel/dominated columns.
pub(super) fn eliminate_parallel_cols(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    let n = st.num_vars();
    let m = st.active_rows.len();
    if n < 2 || m == 0 {
        return false;
    }

    let obj_sign = match st.problem.obj_sense {
        ObjSense::Minimize => 1.0,
        ObjSense::Maximize => -1.0,
    };

    // Build column incidence (row, coeff) in ascending row order.
    let mut col_entries: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut col_dup = vec![false; n];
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
    if budget.is_time_exceeded() {
        if changed {
            st.verify_debug_witness("presolve_parallel_cols");
        }
        return changed;
    }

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
            let term = splitmix64((r as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ splitmix64(q));
            h = h.wrapping_add(term);
        }
        buckets.push((col_entries[j].len(), h, j));
    }
    if buckets.len() < 2 {
        if changed {
            st.verify_debug_witness("presolve_parallel_cols");
        }
        return changed;
    }
    buckets.sort_unstable();

    let mut row_acts: Vec<Option<RowActivity>> = vec![None; m];
    let mut start = 0usize;
    let mut processed = 0usize;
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
            if reduce_parallel_col_bucket(
                st,
                &col_entries,
                &mut row_acts,
                &buckets[start..end],
                obj_sign,
            ) {
                changed = true;
            }
        }
        start = end;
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
        let target = if c_min > 1e-9 && st.lb[j].is_finite() {
            Some(st.lb[j])
        } else if c_min < -1e-9 && st.ub[j].is_finite() {
            Some(st.ub[j])
        } else if c_min.abs() <= 1e-9 {
            if st.lb[j].is_finite() {
                Some(st.lb[j])
            } else if st.ub[j].is_finite() {
                Some(st.ub[j])
            } else {
                Some(0.0)
            }
        } else {
            None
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
    // Partition bucket into exact positively proportional groups: a[:, j] = scale * a[:, rep].
    let mut groups: Vec<Vec<(usize, f64)>> = Vec::new();
    for &(_, _, j) in bucket {
        if st.substituted[j] || st.is_fixed(j) {
            continue;
        }
        let ej = &col_entries[j];
        let mut placed = false;
        for grp in &mut groups {
            let rep = grp[0].0;
            let er = &col_entries[rep];
            let scale = ej[0].1 / er[0].1;
            if scale <= 1e-4 || scale >= 1e4 || !scale.is_finite() {
                continue;
            }
            let exact = er.iter().zip(ej.iter()).all(|(&(r1, a1), &(r2, a2))| {
                r1 == r2 && (a2 - scale * a1).abs() <= 1e-10 * (1.0 + a2.abs())
            });
            if exact {
                grp.push((j, scale));
                placed = true;
                break;
            }
        }
        if !placed {
            groups.push(vec![(j, 1.0)]);
        }
    }

    let mut changed = false;
    for grp in groups {
        if grp.len() < 2 {
            continue;
        }
        let mut cont_cols: Vec<(usize, f64)> = Vec::new();
        let mut int_cols: Vec<(usize, f64)> = Vec::new();
        for (j, s) in grp {
            if st.var_types[j] == VarType::Continuous {
                cont_cols.push((j, s));
            } else {
                int_cols.push((j, s));
            }
        }
        if cont_cols.len() >= 2
            && reduce_continuous_group(st, col_entries, &mut cont_cols, obj_sign)
        {
            changed = true;
        }
        if int_cols.len() >= 2
            && reduce_integer_group(st, col_entries, row_acts, &mut int_cols, obj_sign)
        {
            changed = true;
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
        let c1 = obj_sign * st.work_obj[j1] / s1;
        let c2 = obj_sign * st.work_obj[j2] / s2;
        c1.total_cmp(&c2).then_with(|| j1.cmp(&j2))
    });

    let mut changed = false;
    // Rule P2a: cheapest unbounded-above continuous column dominates any column with finite lb.
    if let Some(&(dom, s_dom)) = cols.iter().find(|&&(j, _)| !st.ub[j].is_finite()) {
        let c_dom = obj_sign * st.work_obj[dom] / s_dom;
        for &(other, s_other) in cols.iter() {
            if other == dom || st.substituted[other] || st.is_fixed(other) {
                continue;
            }
            let c_other = obj_sign * st.work_obj[other] / s_other;
            if c_dom <= c_other + 1e-11 && st.lb[other].is_finite() {
                st.witness_transfer_to_dom(
                    dom,
                    other,
                    st.lb[other],
                    s_other / s_dom,
                    "presolve_par_cont_p2a",
                );
                st.ub[other] = st.lb[other];
                st.stats.bounds_tightened += 1;
                changed = true;
            }
        }
    }
    // Rule P2b: most-expensive unbounded-below continuous column dominates any column with finite ub.
    if let Some(&(dom, s_dom)) = cols.iter().rev().find(|&&(j, _)| !st.lb[j].is_finite()) {
        let c_dom = obj_sign * st.work_obj[dom] / s_dom;
        for &(other, s_other) in cols.iter() {
            if other == dom || st.substituted[other] || st.is_fixed(other) {
                continue;
            }
            let c_other = obj_sign * st.work_obj[other] / s_other;
            if c_dom >= c_other - 1e-11 && st.ub[other].is_finite() {
                st.witness_transfer_to_dom(
                    dom,
                    other,
                    st.ub[other],
                    s_other / s_dom,
                    "presolve_par_cont_p2b",
                );
                st.lb[other] = st.ub[other];
                st.stats.bounds_tightened += 1;
                changed = true;
            }
        }
    }

    // Rule P3: merge remaining equal-cost continuous parallel columns.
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
    // Sub-group by exact unit scale so integer merges and binary dominance always use scale = 1.
    cols.sort_by(|&(j1, s1), &(j2, s2)| {
        s1.total_cmp(&s2).then_with(|| {
            let c1 = obj_sign * st.work_obj[j1];
            let c2 = obj_sign * st.work_obj[j2];
            c1.total_cmp(&c2).then_with(|| j1.cmp(&j2))
        })
    });

    let mut changed = false;
    let mut i = 0usize;
    while i < cols.len() {
        let base_s = cols[i].1;
        let mut end = i + 1;
        while end < cols.len() && (cols[end].1 - base_s).abs() <= 1e-10 * (1.0 + base_s.abs()) {
            end += 1;
        }
        if end - i >= 2
            && reduce_unit_integer_subgroup(st, col_entries, row_acts, &mut cols[i..end], obj_sign)
        {
            changed = true;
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
        let c1 = obj_sign * st.work_obj[j1];
        let c2 = obj_sign * st.work_obj[j2];
        c1.total_cmp(&c2).then_with(|| j1.cmp(&j2))
    });

    let mut changed = false;
    let best = sub[0].0;
    let best_is_bin01 = st.var_types[best] == VarType::Binary
        && st.lb[best].abs() <= 1e-9
        && (st.ub[best] - 1.0).abs() <= 1e-9;

    // Rule P1a & P1b: strict binary dominance on cliques or unit set-covering rows.
    if best_is_bin01 {
        let c_best = obj_sign * st.work_obj[best];
        let has_clique = has_binary_clique_witness(st, &col_entries[best], row_acts);
        let is_unit_cover = !has_clique && all_rows_unit_covering(st, &col_entries[best], row_acts);
        if has_clique || is_unit_cover {
            for &(other, _) in &sub[1..] {
                if st.substituted[other] || st.is_fixed(other) {
                    continue;
                }
                let other_bin01 = st.var_types[other] == VarType::Binary
                    && st.lb[other].abs() <= 1e-9
                    && (st.ub[other] - 1.0).abs() <= 1e-9;
                if !other_bin01 {
                    continue;
                }
                let c_other = obj_sign * st.work_obj[other];
                let dominated = if has_clique {
                    c_best <= c_other + 1e-11
                } else {
                    c_other >= -1e-11 && c_best <= c_other + 1e-11
                };
                if dominated {
                    st.witness_dom_binary_zero(best, other);
                    st.ub[other] = 0.0;
                    st.stats.bounds_tightened += 1;
                    changed = true;
                }
            }
        }
    }

    // Rule P3: merge remaining equal-cost unit-scale integer/binary parallel columns.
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

fn get_row_act(
    st: &PresolveState<'_>,
    row_acts: &mut [Option<RowActivity>],
    r: usize,
) -> RowActivity {
    if let Some(a) = row_acts[r] {
        return a;
    }
    let a = compute_row_activity(&st.row_cols[r], &st.row_vals[r], &st.lb, &st.ub);
    row_acts[r] = Some(a);
    a
}

/// Returns `true` if any active row containing `entries` forces `x_1 + x_2 <= 1` for any pair of
/// `[0, 1]` binary columns having coefficients `entries`.
fn has_binary_clique_witness(
    st: &PresolveState<'_>,
    entries: &[(usize, f64)],
    row_acts: &mut [Option<RowActivity>],
) -> bool {
    for &(r, a) in entries {
        let act = get_row_act(st, row_acts, r);
        if a > 0.0 && st.row_rhs[r].is_finite() && act.inf_min == 0 {
            // Since a > 0 and lb == 0 for both vars, their contribution to fin_min is 0.
            if act.fin_min + 2.0 * a > st.row_rhs[r] + 1e-7 {
                return true;
            }
        } else if a < 0.0 && st.row_lhs[r].is_finite() && act.inf_max == 0 {
            // Since a < 0 and lb == 0 for both vars, their contribution to fin_max is 0.
            if act.fin_max + 2.0 * a < st.row_lhs[r] - 1e-7 {
                return true;
            }
        }
    }
    false
}

/// Returns `true` if every active row containing `entries` is one-sided and already satisfied
/// whenever a single `[0, 1]` binary column with coefficients `entries` is set to `1`.
fn all_rows_unit_covering(
    st: &PresolveState<'_>,
    entries: &[(usize, f64)],
    row_acts: &mut [Option<RowActivity>],
) -> bool {
    for &(r, a) in entries {
        let act = get_row_act(st, row_acts, r);
        let ok = if a > 0.0 {
            !st.row_rhs[r].is_finite()
                && st.row_lhs[r].is_finite()
                && act.inf_min == 0
                && act.fin_min + a >= st.row_lhs[r] - 1e-7
        } else {
            !st.row_lhs[r].is_finite()
                && st.row_rhs[r].is_finite()
                && act.inf_max == 0
                && act.fin_max + a <= st.row_rhs[r] + 1e-7
        };
        if !ok {
            return false;
        }
    }
    !entries.is_empty()
}

fn can_merge_bounds(kl: f64, ku: f64, dl: f64, du: f64, is_int: bool) -> bool {
    if is_int {
        return kl.is_finite() && ku.is_finite() && dl.is_finite() && du.is_finite();
    }
    let both_fin = kl.is_finite() && ku.is_finite() && dl.is_finite() && du.is_finite();
    let keep_unb_up = !ku.is_finite() && dl.is_finite();
    let keep_unb_dn = !kl.is_finite() && du.is_finite();
    both_fin || keep_unb_up || keep_unb_dn
}

fn apply_parallel_col_merge(
    st: &mut PresolveState<'_>,
    col_entries: &[Vec<(usize, f64)>],
    keep: usize,
    drop: usize,
    scale: f64,
    is_int: bool,
) {
    let keep_lb = st.lb[keep];
    let keep_ub = st.ub[keep];
    let drop_lb = st.lb[drop];
    let drop_ub = st.ub[drop];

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
    use crate::presolve::{PresolveStatus, presolve_mip};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::search::heuristics::verify_original_solution;
    use crate::solve::{SolveConfig, solve_mip};

    #[test]
    fn parallel_cols_dominates_clique_covering_and_merges_equal_cost() {
        // Problem 1: equal-cost binary merge (3 identical binaries, sum >= 2 -> merged into 1 int [0,3])
        let vars = (0..3)
            .map(|i| Variable {
                name: format!("x{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 1.0,
            })
            .collect();
        let rows = vec![ConstraintRow {
            name: "r0".into(),
            sense: RowSense::Ge,
            lhs: 2.0,
            rhs: f64::INFINITY,
            cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
            vals: vec![1.0, 1.0, 1.0],
        }];
        let p_merge = MipProblem::new(
            "pmerge".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let pre = presolve_mip(&p_merge, None);
        assert!(
            pre.reduced.num_vars() <= 1,
            "expected 3 equal parallel bins merged to <=1, got {}",
            pre.reduced.num_vars()
        );
        let sol_out = solve_mip(&p_merge, &SolveConfig::default());
        assert_eq!(sol_out.stats.primal_bound, Some(2.0));
        if let Some(ref sol) = sol_out.solution {
            let v = verify_original_solution(&p_merge, &sol.values);
            assert!(v.is_some());
        }

        // Problem 2: clique dominance + unbounded continuous dominance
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
        assert_eq!(pre2.map.fixed_values[1], Some(0.0), "b1 dominated by b0");
        assert_eq!(pre2.map.fixed_values[3], Some(0.0), "y1 dominated by y0");
        let out2 = solve_mip(&p_dom, &SolveConfig::default());
        assert!((out2.stats.primal_bound.unwrap_or(99.0) - 4.0).abs() <= 1e-6);
    }
}
