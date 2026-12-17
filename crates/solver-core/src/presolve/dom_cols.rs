//! 64-bit Bloom-filtered subset column dominance, paired with primal-exact row dominance.
//!
//! Targets set-covering (`rail507`, `fast0507`), set-partitioning (`air05`), and mixed
//! models (`app1-1`, `app1-2`) under a strict deterministic work budget.

use crate::budget::Budget;
use crate::presolve::dom_rows::run_dominated_rows;
use crate::presolve::fbbt::{quantize_ratio_bits, splitmix64};
use crate::presolve::state::{PassResult, PresolveState, RowActivity, compute_row_activity};
use crate::problem::{ObjSense, VarType};

const MAX_DOM_WORK: usize = 5_000_000;
const MAX_EQ_DOM_BUCKET: usize = 256;

/// Pass D2: Eliminates redundant/subset-partitioning rows (primal-exact) and
/// subset-dominated binary/equality-sharing columns (dual-valid, witness-verified under paranoia).
pub(super) fn run_dominated_rows_and_cols(
    st: &mut PresolveState<'_>,
    budget: Budget,
) -> PassResult {
    let mut changed = match run_dominated_rows(st, budget) {
        PassResult::Infeasible => return PassResult::Infeasible,
        PassResult::Changed => true,
        PassResult::Unchanged => false,
    };
    if !budget.is_time_exceeded() && eliminate_dominated_cols(st, budget) {
        changed = true;
    }
    if !budget.is_time_exceeded() && eliminate_eq_dominated_cols(st, budget) {
        changed = true;
    }
    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

struct CoverColGraph {
    down_entries: Vec<Vec<(usize, f64)>>,
    up_entries: Vec<Vec<(usize, f64)>>,
    down_row_cols: Vec<Vec<usize>>,
    down_sig: Vec<u64>,
    up_sig: Vec<u64>,
    is_cover_bin: Vec<bool>,
    cover_bins: Vec<usize>,
}

fn build_cover_col_graph(
    st: &PresolveState<'_>,
    obj_sign: f64,
    budget: Budget,
) -> Option<CoverColGraph> {
    let n = st.num_vars();
    let m = st.active_rows.len();
    let mut down_entries: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut up_entries: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut col_invalid = vec![false; n];
    let mut down_row_cols: Vec<Vec<usize>> = vec![Vec::new(); m];

    for i in 0..m {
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
            if a.abs() <= 1e-13 || st.substituted[j] || st.is_fixed(j) {
                continue;
            }
            if two_sided {
                col_invalid[j] = true;
                continue;
            }
            let is_down = (has_lhs && a > 0.0) || (has_rhs && a < 0.0);
            let target = if is_down {
                &mut down_entries[j]
            } else {
                &mut up_entries[j]
            };
            if target.last().is_some_and(|&(r, _)| r == i) {
                col_invalid[j] = true;
            } else {
                target.push((i, a.abs()));
                if is_down {
                    down_row_cols[i].push(j);
                }
            }
        }
    }

    let mut down_sig = vec![0u64; n];
    let mut up_sig = vec![0u64; n];
    let mut is_cover_bin = vec![false; n];
    let mut cover_bins = Vec::new();
    for j in 0..n {
        if st.substituted[j] || st.is_fixed(j) || col_invalid[j] || down_entries[j].is_empty() {
            continue;
        }
        let bin01 = st.var_types[j] == VarType::Binary
            && st.lb[j].abs() <= 1e-9
            && (st.ub[j] - 1.0).abs() <= 1e-9;
        if !bin01 {
            continue;
        }
        let mut ds = 0u64;
        for &(r, _) in &down_entries[j] {
            ds |= 1u64 << (r & 63);
        }
        let mut us = 0u64;
        for &(r, _) in &up_entries[j] {
            us |= 1u64 << (r & 63);
        }
        down_sig[j] = ds;
        up_sig[j] = us;
        is_cover_bin[j] = true;
        cover_bins.push(j);
    }

    cover_bins.sort_by(|&a, &b| {
        down_entries[a]
            .len()
            .cmp(&down_entries[b].len())
            .then_with(|| up_entries[b].len().cmp(&up_entries[a].len()))
            .then_with(|| (obj_sign * st.work_obj[b]).total_cmp(&(obj_sign * st.work_obj[a])))
            .then_with(|| a.cmp(&b))
    });

    Some(CoverColGraph {
        down_entries,
        up_entries,
        down_row_cols,
        down_sig,
        up_sig,
        is_cover_bin,
        cover_bins,
    })
}

/// Dual-valid: eliminates binary subset-dominated columns (`down(j1) supseteq down(j2)`,
/// `up(j1) subseteq up(j2)`, `c(j1) <= c(j2)`, `c(j2) >= 0`).
fn eliminate_dominated_cols(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    let n = st.num_vars();
    let m = st.active_rows.len();
    if n < 2 || m == 0 {
        return false;
    }
    let obj_sign = match st.problem.obj_sense {
        ObjSense::Minimize => 1.0,
        ObjSense::Maximize => -1.0,
    };
    let Some(graph) = build_cover_col_graph(st, obj_sign, budget) else {
        return false;
    };
    if graph.cover_bins.len() < 2 {
        return false;
    }

    let mut row_acts: Vec<Option<RowActivity>> = vec![None; m];
    let mut work = 0usize;
    let mut changed = false;
    for j2 in graph.cover_bins {
        if work >= MAX_DOM_WORK || budget.is_time_exceeded() {
            break;
        }
        if st.is_fixed(j2) {
            continue;
        }
        let c2 = obj_sign * st.work_obj[j2];
        if c2 < -1e-11 {
            continue;
        }
        let d2 = &graph.down_entries[j2];
        let u2 = &graph.up_entries[j2];
        let Some(&(pivot_r, _)) = d2
            .iter()
            .min_by_key(|&&(r, _)| graph.down_row_cols[r].len())
        else {
            continue;
        };
        let dsig2 = graph.down_sig[j2];
        let usig2 = graph.up_sig[j2];
        let mut dom_col: Option<usize> = None;
        for &j1 in &graph.down_row_cols[pivot_r] {
            if j1 == j2 || !graph.is_cover_bin[j1] || st.is_fixed(j1) {
                continue;
            }
            let d1 = &graph.down_entries[j1];
            let u1 = &graph.up_entries[j1];
            if d1.len() < d2.len() || u1.len() > u2.len() {
                continue;
            }
            let c1 = obj_sign * st.work_obj[j1];
            if c1 > c2 + 1e-11
                || (d1.len() == d2.len()
                    && u1.len() == u2.len()
                    && (c1 - c2).abs() <= 1e-11
                    && j1 > j2)
            {
                continue;
            }
            work += 1;
            if work >= MAX_DOM_WORK {
                break;
            }
            if (graph.down_sig[j1] & dsig2) != dsig2
                || (usig2 & graph.up_sig[j1]) != graph.up_sig[j1]
            {
                continue;
            }
            work += d2.len() + u1.len();
            if is_up_dominated(u1, u2) && is_down_dominated(st, d1, d2, &mut row_acts) {
                dom_col = Some(j1);
                break;
            }
        }
        if let Some(j1) = dom_col {
            st.witness_dom_binary_zero(j1, j2);
            st.ub[j2] = 0.0;
            st.stats.bounds_tightened += 1;
            changed = true;
        }
    }

    if changed {
        st.verify_debug_witness("presolve_dom_cols");
    }
    changed
}

fn is_up_dominated(u1: &[(usize, f64)], u2: &[(usize, f64)]) -> bool {
    let mut p2 = 0usize;
    for &(r1, b1) in u1 {
        while p2 < u2.len() && u2[p2].0 < r1 {
            p2 += 1;
        }
        if p2 >= u2.len() || u2[p2].0 != r1 || u2[p2].1 < b1 - 1e-9 {
            return false;
        }
        p2 += 1;
    }
    true
}

fn is_down_dominated(
    st: &PresolveState<'_>,
    d1: &[(usize, f64)],
    d2: &[(usize, f64)],
    row_acts: &mut [Option<RowActivity>],
) -> bool {
    let mut p1 = 0usize;
    for &(r2, a2) in d2 {
        while p1 < d1.len() && d1[p1].0 < r2 {
            p1 += 1;
        }
        if p1 >= d1.len() || d1[p1].0 != r2 {
            return false;
        }
        let a1 = d1[p1].1;
        if a1 < a2 - 1e-9 {
            return false;
        }
        let act = if let Some(a) = row_acts[r2] {
            a
        } else {
            let a = compute_row_activity(&st.row_cols[r2], &st.row_vals[r2], &st.lb, &st.ub);
            row_acts[r2] = Some(a);
            a
        };
        let satisfied_alone = if st.row_lhs[r2].is_finite() {
            act.inf_min == 0 && act.fin_min + a1 >= st.row_lhs[r2] - 1e-7
        } else {
            act.inf_max == 0 && act.fin_max - a1 <= st.row_rhs[r2] + 1e-7
        };
        if !satisfied_alone {
            return false;
        }
        p1 += 1;
    }
    true
}

struct EqColTables {
    eq_entries: Vec<Vec<(usize, f64)>>,
    ineq_entries: Vec<Vec<(usize, f64, bool)>>,
    buckets: Vec<(usize, u64, usize)>,
}

fn build_eq_col_tables(st: &PresolveState<'_>, budget: Budget) -> Option<EqColTables> {
    let n = st.num_vars();
    let m = st.active_rows.len();
    let mut eq_entries: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut ineq_entries: Vec<Vec<(usize, f64, bool)>> = vec![Vec::new(); n];
    let mut col_dup = vec![false; n];

    for i in 0..m {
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
            if a.abs() <= 1e-13 || st.substituted[j] || st.is_fixed(j) {
                continue;
            }
            if two_sided {
                if eq_entries[j].last().is_some_and(|&(r, _)| r == i) {
                    col_dup[j] = true;
                } else {
                    eq_entries[j].push((i, a));
                }
            } else if has_lhs || has_rhs {
                if ineq_entries[j].last().is_some_and(|&(r, _, _)| r == i) {
                    col_dup[j] = true;
                } else {
                    ineq_entries[j].push((i, a, has_rhs));
                }
            }
        }
    }

    let mut buckets: Vec<(usize, u64, usize)> = Vec::new();
    for j in 0..n {
        if st.substituted[j] || st.is_fixed(j) || col_dup[j] || eq_entries[j].is_empty() {
            continue;
        }
        let mut h = 0u64;
        for &(r, a) in &eq_entries[j] {
            let term = splitmix64(
                (r as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ splitmix64(quantize_ratio_bits(a)),
            );
            h = h.wrapping_add(term);
        }
        buckets.push((eq_entries[j].len(), h, j));
    }
    buckets.sort_unstable();
    Some(EqColTables {
        eq_entries,
        ineq_entries,
        buckets,
    })
}

/// Dual-valid general column dominance (Achterberg Sec. 7.2) for columns sharing identical
/// equality/ranged rows: if `j1` and `j2` match on all two-sided rows, `j1` dominates `j2` on
/// all one-sided rows (`a1 <= a2` for `<=`, `a1 >= a2` for `>=`), `c1 <= c2`, types are
/// compatible, and `x_{j1} + (x_{j2} - lb_{j2}) <= ub_{j1}` is guaranteed, fix `x_{j2} = lb_{j2}`.
fn eliminate_eq_dominated_cols(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    let n = st.num_vars();
    let m = st.active_rows.len();
    if n < 2 || m == 0 {
        return false;
    }
    let Some(tables) = build_eq_col_tables(st, budget) else {
        return false;
    };
    if tables.buckets.len() < 2 {
        return false;
    }
    let obj_sign = match st.problem.obj_sense {
        ObjSense::Minimize => 1.0,
        ObjSense::Maximize => -1.0,
    };

    let mut row_acts: Vec<Option<RowActivity>> = vec![None; m];
    let mut used_as_dom = vec![false; n];
    let mut work = 0usize;
    let mut changed = false;
    let mut start = 0usize;

    while start < tables.buckets.len() && work < MAX_DOM_WORK && !budget.is_time_exceeded() {
        let (len, h, _) = tables.buckets[start];
        let mut end = start + 1;
        while end < tables.buckets.len()
            && tables.buckets[end].0 == len
            && tables.buckets[end].1 == h
        {
            end += 1;
        }
        let bsize = end - start;
        if (2..=MAX_EQ_DOM_BUCKET).contains(&bsize) {
            let mut cols: Vec<usize> = tables.buckets[start..end]
                .iter()
                .map(|&(_, _, c)| c)
                .collect();
            cols.sort_by(|&a, &b| {
                (obj_sign * st.work_obj[a])
                    .total_cmp(&(obj_sign * st.work_obj[b]))
                    .then_with(|| {
                        tables.ineq_entries[a]
                            .len()
                            .cmp(&tables.ineq_entries[b].len())
                    })
                    .then_with(|| a.cmp(&b))
            });
            for &j2 in &cols {
                if work >= MAX_DOM_WORK {
                    break;
                }
                if st.is_fixed(j2) || !st.lb[j2].is_finite() || used_as_dom[j2] {
                    continue;
                }
                let c2 = obj_sign * st.work_obj[j2];
                for &j1 in &cols {
                    if j1 == j2 || st.is_fixed(j1) {
                        continue;
                    }
                    let c1 = obj_sign * st.work_obj[j1];
                    if c1 > c2 + 1e-11 {
                        break;
                    }
                    if st.var_types[j1] != VarType::Continuous
                        && st.var_types[j2] == VarType::Continuous
                    {
                        continue;
                    }
                    work += 1 + len;
                    if !eq_entries_match(&tables.eq_entries[j1], &tables.eq_entries[j2]) {
                        continue;
                    }
                    let (dom_ok, ineq_equal) =
                        ineq_entries_dominate(&tables.ineq_entries[j1], &tables.ineq_entries[j2]);
                    work += tables.ineq_entries[j1].len() + tables.ineq_entries[j2].len();
                    if !dom_ok || ((c1 - c2).abs() <= 1e-11 && ineq_equal && j1 > j2) {
                        continue;
                    }
                    if !pair_sum_fits_ub(st, j1, j2, &tables, &mut row_acts) {
                        continue;
                    }
                    st.witness_transfer_to_dom(j1, j2, st.lb[j2], 1.0, "presolve_eq_dom_cols");
                    st.ub[j2] = st.lb[j2];
                    st.stats.bounds_tightened += 1;
                    used_as_dom[j1] = true;
                    changed = true;
                    break;
                }
            }
        }
        start = end;
    }
    if changed {
        st.verify_debug_witness("presolve_eq_dom_cols");
    }
    changed
}

fn eq_entries_match(e1: &[(usize, f64)], e2: &[(usize, f64)]) -> bool {
    e1.len() == e2.len()
        && e1.iter().zip(e2.iter()).all(|(&(r1, a1), &(r2, a2))| {
            r1 == r2 && (a1 - a2).abs() <= 1e-10 * (1.0 + a1.abs().max(a2.abs()))
        })
}

fn ineq_entries_dominate(e1: &[(usize, f64, bool)], e2: &[(usize, f64, bool)]) -> (bool, bool) {
    let (mut p1, mut p2) = (0usize, 0usize);
    let mut all_equal = true;
    while p1 < e1.len() || p2 < e2.len() {
        let (a1, a2, is_le) = if p1 < e1.len() && (p2 == e2.len() || e1[p1].0 < e2[p2].0) {
            let (_, a, le) = e1[p1];
            p1 += 1;
            (a, 0.0, le)
        } else if p2 < e2.len() && (p1 == e1.len() || e2[p2].0 < e1[p1].0) {
            let (_, a, le) = e2[p2];
            p2 += 1;
            (0.0, a, le)
        } else {
            let (_, a1, le) = e1[p1];
            let (_, a2, _) = e2[p2];
            p1 += 1;
            p2 += 1;
            (a1, a2, le)
        };
        let tol = 1e-10 * (1.0 + a1.abs().max(a2.abs()));
        if (a1 - a2).abs() > tol {
            all_equal = false;
        }
        if is_le {
            if a1 > a2 + tol {
                return (false, false);
            }
        } else if a1 < a2 - tol {
            return (false, false);
        }
    }
    (true, all_equal)
}

fn pair_sum_fits_ub(
    st: &PresolveState<'_>,
    j1: usize,
    j2: usize,
    tables: &EqColTables,
    row_acts: &mut [Option<RowActivity>],
) -> bool {
    if !st.ub[j1].is_finite() {
        return true;
    }
    for &(r, a) in &tables.eq_entries[j1] {
        if row_certifies_sum_ub(st, r, (j1, a), (j2, a), row_acts) {
            return true;
        }
    }
    let e1 = &tables.ineq_entries[j1];
    let e2 = &tables.ineq_entries[j2];
    let (mut p1, mut p2) = (0usize, 0usize);
    while p1 < e1.len() && p2 < e2.len() {
        match e1[p1].0.cmp(&e2[p2].0) {
            std::cmp::Ordering::Less => p1 += 1,
            std::cmp::Ordering::Greater => p2 += 1,
            std::cmp::Ordering::Equal => {
                let (r, a1, _) = e1[p1];
                let a2 = e2[p2].1;
                if row_certifies_sum_ub(st, r, (j1, a1), (j2, a2), row_acts) {
                    return true;
                }
                p1 += 1;
                p2 += 1;
            }
        }
    }
    false
}

fn row_certifies_sum_ub(
    st: &PresolveState<'_>,
    r: usize,
    t1: (usize, f64),
    t2: (usize, f64),
    row_acts: &mut [Option<RowActivity>],
) -> bool {
    let (j1, a1) = t1;
    let (j2, a2) = t2;
    let check_rhs = st.row_rhs[r].is_finite() && a1 > 1e-9 && a2 >= a1 - 1e-9;
    let check_lhs = st.row_lhs[r].is_finite() && a1 < -1e-9 && a2 <= a1 + 1e-9;
    if !check_rhs && !check_lhs {
        return false;
    }
    let act = if let Some(a) = row_acts[r] {
        a
    } else {
        let a = compute_row_activity(&st.row_cols[r], &st.row_vals[r], &st.lb, &st.ub);
        row_acts[r] = Some(a);
        a
    };
    let target = st.ub[j1] + st.lb[j2] + 1e-9;
    if check_rhs {
        let mut fin = act.fin_min;
        let mut inf = act.inf_min;
        for (j, a) in [(j1, a1), (j2, a2)] {
            let term = a * st.lb[j];
            if term.is_finite() {
                fin -= term;
            } else {
                inf = inf.saturating_sub(1);
            }
        }
        if inf == 0 {
            let ub_sum = (st.row_rhs[r] - fin - (a2 - a1) * st.lb[j2]) / a1;
            if ub_sum.is_finite() && ub_sum <= target {
                return true;
            }
        }
    }
    if check_lhs {
        let mut fin = act.fin_max;
        let mut inf = act.inf_max;
        for (j, a) in [(j1, a1), (j2, a2)] {
            let term = a * st.lb[j];
            if term.is_finite() {
                fin -= term;
            } else {
                inf = inf.saturating_sub(1);
            }
        }
        if inf == 0 {
            let ub_sum = (fin - st.row_lhs[r] - (a1 - a2) * st.lb[j2]) / (-a1);
            if ub_sum.is_finite() && ub_sum <= target {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use crate::index::ColIdx;
    use crate::presolve::presolve_mip;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::solve::{SolveConfig, solve_mip};

    #[test]
    fn dominated_covering_row_and_subset_column_eliminate_cleanly() {
        // Set covering:
        // r0: x0 + x1 >= 1
        // r1: x0 + x1 + x2 >= 1   (redundant superset of r0!)
        // r2: x0 + x2 >= 1
        // Costs: c0=2, c1=3, c2=4 -> after r1 removed, x0 covers {r0, r2} at cost 2,
        // dominating both x1 ({r0}, cost 3) and x2 ({r2}, cost 4)!
        let prob = MipProblem::new(
            "setcov_dom".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 2.0,
                },
                Variable {
                    name: "x1".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 3.0,
                },
                Variable {
                    name: "x2".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 4.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "r0".into(),
                    sense: RowSense::Ge,
                    lhs: 1.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "r1".into(),
                    sense: RowSense::Ge,
                    lhs: 1.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                    vals: vec![1.0, 1.0, 1.0],
                },
                ConstraintRow {
                    name: "r2".into(),
                    sense: RowSense::Ge,
                    lhs: 1.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(2)],
                    vals: vec![1.0, 1.0],
                },
            ],
        );
        let pre = presolve_mip(&prob, None);
        assert_eq!(pre.map.fixed_values[1], Some(0.0), "x1 dominated by x0");
        assert_eq!(pre.map.fixed_values[2], Some(0.0), "x2 dominated by x0");
        let out = solve_mip(&prob, &SolveConfig::default());
        assert_eq!(out.stats.primal_bound, Some(2.0));
    }

    #[test]
    fn binary_dominance_respects_budget_upper_lock_rows() {
        // Set covering with a <= budget row:
        // r0: x0 + x1 >= 1
        // r1: x0 + x2 >= 1
        // r2: x0 + x1 + x2 <= 2  (same +1 cost for x0, x1, x2)
        // c0=2, c1=3, c2=4 -> x0 dominates x1 and x2 even with r2!
        let prob = MipProblem::new(
            "setcov_budget".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 2.0,
                },
                Variable {
                    name: "x1".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 3.0,
                },
                Variable {
                    name: "x2".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 4.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "r0".into(),
                    sense: RowSense::Ge,
                    lhs: 1.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "r1".into(),
                    sense: RowSense::Ge,
                    lhs: 1.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(2)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "r2".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 2.0,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                    vals: vec![1.0, 1.0, 1.0],
                },
            ],
        );
        let pre = presolve_mip(&prob, None);
        assert_eq!(pre.map.fixed_values[1], Some(0.0));
        assert_eq!(pre.map.fixed_values[2], Some(0.0));
        let out = solve_mip(&prob, &SolveConfig::default());
        assert_eq!(out.stats.primal_bound, Some(2.0));
    }

    #[test]
    fn eq_sharing_dominated_continuous_col_eliminates_cleanly() {
        // neos-2987310-joes pattern:
        // x0, x1 in [0, 1] continuous, z in [0, 1] continuous.
        // eq: x0 + x1 - z == 0
        // pack: x0 + x1 <= 1
        // extra_up: 100 * x0 <= 50  (only an extra up-lock on x0!)
        // obj: 10*x0 - 5*x1 + 0*z  -> x1 dominates x0 => fix x0 = 0, then x1 == z!
        let prob = MipProblem::new(
            "eq_dom_col".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 10.0,
                },
                Variable {
                    name: "x1".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -5.0,
                },
                Variable {
                    name: "z".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 0.0,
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
                    name: "pack".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "extra_up".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 50.0,
                    cols: vec![ColIdx(0)],
                    vals: vec![100.0],
                },
            ],
        );
        let pre = presolve_mip(&prob, None);
        assert_eq!(pre.map.fixed_values[0], Some(0.0), "x0 dominated by x1");
        let out = solve_mip(&prob, &SolveConfig::default());
        assert!((out.stats.primal_bound.unwrap_or(f64::NAN) - (-5.0)).abs() < 1e-6);
    }
}
