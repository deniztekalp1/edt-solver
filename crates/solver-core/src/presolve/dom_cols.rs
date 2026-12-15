//! Dominated set-covering row removal and 64-bit Bloom-filtered subset column dominance.
//!
//! Targets set-covering (`rail507`, `fast0507`), set-partitioning (`air05`), and mixed
//! unbounded-continuous models (`supportcase7`) under a strict deterministic work budget.

use crate::budget::Budget;
use crate::presolve::state::{PassResult, PresolveState, RowActivity, compute_row_activity};
use crate::problem::{ObjSense, VarType};

const MAX_DOM_WORK: usize = 5_000_000;
const MAX_ROW_DOM_LEN: usize = 64;

/// Pass D2: Eliminates redundant superset set-covering rows (primal-exact) and
/// subset-dominated binary/unbounded-continuous columns (dual-valid, skipped with `--debug-solution`).
pub(super) fn run_dominated_rows_and_cols(
    st: &mut PresolveState<'_>,
    budget: Budget,
) -> PassResult {
    let mut changed = eliminate_dominated_covering_rows(st, budget);
    if !budget.is_time_exceeded() && eliminate_dominated_general_rows(st, budget) {
        changed = true;
    }
    if st.debug_sol.is_none() && !budget.is_time_exceeded() && eliminate_dominated_cols(st, budget)
    {
        changed = true;
    }
    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

/// Primal-exact: if `sum_{j in S1} x_j >= 1` and `sum_{j in S2} x_j >= 1` with `S1 subseteq S2`
/// (all unit positive coefficients and non-negative lower bounds), row `S2` is redundant.
fn eliminate_dominated_covering_rows(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    let m = st.active_rows.len();
    let n = st.num_vars();
    if m < 2 || n == 0 {
        return false;
    }

    let mut cover_rows: Vec<(usize, u64, Vec<usize>)> = Vec::new();
    let mut col_cover_rows: Vec<Vec<usize>> = vec![Vec::new(); n];

    for i in 0..m {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return false;
        }
        if !st.active_rows[i] || st.row_rhs[i].is_finite() || !st.row_lhs[i].is_finite() {
            continue;
        }
        let mut cols = Vec::new();
        let mut shift = 0.0_f64;
        let mut ok = true;
        for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
            if a.abs() <= 1e-13 || st.substituted[j] {
                continue;
            }
            if st.is_fixed(j) {
                shift += a * f64::midpoint(st.lb[j], st.ub[j]);
                continue;
            }
            if (a - 1.0).abs() > 1e-9 || st.lb[j] < -1e-9 {
                ok = false;
                break;
            }
            cols.push(j);
        }
        let eff_lhs = st.row_lhs[i] - shift;
        if !ok || cols.is_empty() || (eff_lhs - 1.0).abs() > 1e-9 {
            continue;
        }
        cols.sort_unstable();
        cols.dedup();
        let mut sig = 0u64;
        for &c in &cols {
            sig |= 1u64 << (c & 63);
        }
        let entry_idx = cover_rows.len();
        for &c in &cols {
            col_cover_rows[c].push(entry_idx);
        }
        cover_rows.push((i, sig, cols));
    }

    if cover_rows.len() < 2 {
        return false;
    }

    let mut order: Vec<usize> = (0..cover_rows.len())
        .filter(|&idx| cover_rows[idx].2.len() <= MAX_ROW_DOM_LEN)
        .collect();
    order.sort_by_key(|&idx| (cover_rows[idx].2.len(), cover_rows[idx].0));

    let mut work = 0usize;
    let mut changed = false;
    for idx1 in order {
        if work >= MAX_DOM_WORK / 2 || budget.is_time_exceeded() {
            break;
        }
        let r1 = cover_rows[idx1].0;
        if !st.active_rows[r1] {
            continue;
        }
        let sig1 = cover_rows[idx1].1;
        let s1 = &cover_rows[idx1].2;
        let Some(&pivot_c) = s1.iter().min_by_key(|&&c| col_cover_rows[c].len()) else {
            continue;
        };
        for &idx2 in &col_cover_rows[pivot_c] {
            if idx2 == idx1 {
                continue;
            }
            let r2 = cover_rows[idx2].0;
            if !st.active_rows[r2] {
                continue;
            }
            let s2 = &cover_rows[idx2].2;
            if s2.len() < s1.len() || (s2.len() == s1.len() && r2 < r1) {
                continue;
            }
            work += 1;
            if (cover_rows[idx2].1 & sig1) != sig1 {
                continue;
            }
            work += s1.len();
            if is_sorted_subset(s1, s2) {
                st.active_rows[r2] = false;
                st.stats.rows_removed += 1;
                changed = true;
            }
        }
    }
    changed
}

struct GenRowSide {
    row: usize,
    is_one_sided: bool,
    sig: u64,
    rhs: f64,
    terms: Vec<(usize, f64)>,
}

const MAX_GEN_DOM_SUPER_LEN: usize = 16;
const MAX_GEN_DOM_SUB_LEN: usize = 8;
const MAX_GEN_DOM_COL_DEG: usize = 256;

fn push_gen_side(sides: &mut Vec<GenRowSide>, col_sides: &mut [Vec<usize>], side: GenRowSide) {
    let idx = sides.len();
    for &(c, _) in &side.terms {
        if col_sides[c].len() < MAX_GEN_DOM_COL_DEG {
            col_sides[c].push(idx);
        }
    }
    sides.push(side);
}

fn collect_general_row_sides(
    st: &PresolveState<'_>,
    budget: Budget,
) -> Option<(Vec<GenRowSide>, Vec<Vec<usize>>)> {
    let m = st.active_rows.len();
    let n = st.num_vars();
    let mut sides: Vec<GenRowSide> = Vec::new();
    let mut col_sides: Vec<Vec<usize>> = vec![Vec::new(); n];

    for i in 0..m {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return None;
        }
        if !st.active_rows[i] {
            continue;
        }
        let has_lhs = st.row_lhs[i].is_finite();
        let has_rhs = st.row_rhs[i].is_finite();
        let is_eq = st.is_eq_row(i, 1e-11);
        let one_sided = has_lhs != has_rhs;
        if !one_sided && !is_eq {
            continue;
        }
        let mut terms: Vec<(usize, f64)> = Vec::new();
        let mut shift = 0.0_f64;
        let mut too_wide = false;
        for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
            if a.abs() <= 1e-13 || st.substituted[j] {
                continue;
            }
            if st.is_fixed(j) {
                shift += a * st.fixed_val(j);
                continue;
            }
            if terms.len() >= MAX_GEN_DOM_SUPER_LEN {
                too_wide = true;
                break;
            }
            terms.push((j, a));
        }
        if too_wide || terms.len() < 2 {
            continue;
        }
        terms.sort_unstable_by_key(|&(c, _)| c);
        if terms.windows(2).any(|w| w[0].0 == w[1].0) {
            continue;
        }
        let mut sig = 0u64;
        for &(c, _) in &terms {
            sig |= 1u64 << (c & 63);
        }

        if has_rhs {
            let neg_terms = has_lhs.then(|| terms.iter().map(|&(c, a)| (c, -a)).collect());
            push_gen_side(
                &mut sides,
                &mut col_sides,
                GenRowSide {
                    row: i,
                    is_one_sided: one_sided,
                    sig,
                    rhs: st.row_rhs[i] - shift,
                    terms,
                },
            );
            if let Some(nt) = neg_terms {
                push_gen_side(
                    &mut sides,
                    &mut col_sides,
                    GenRowSide {
                        row: i,
                        is_one_sided: false,
                        sig,
                        rhs: -(st.row_lhs[i] - shift),
                        terms: nt,
                    },
                );
            }
        } else if has_lhs {
            let neg_terms: Vec<(usize, f64)> = terms.into_iter().map(|(c, a)| (c, -a)).collect();
            push_gen_side(
                &mut sides,
                &mut col_sides,
                GenRowSide {
                    row: i,
                    is_one_sided: true,
                    sig,
                    rhs: -(st.row_lhs[i] - shift),
                    terms: neg_terms,
                },
            );
        }
    }
    Some((sides, col_sides))
}

/// Primal-exact: eliminates a one-sided inequality row `r2` (`sum_{S2} b_k x_k <= rhs_2`)
/// whenever a strictly wider active row `r1` (`s * sum_{S2} b_k x_k + sum_{S1\S2} a_k x_k <= rhs_1`,
/// `s > 0`) implies `r2` via the minimum box activity of `S1 \ S2`.
fn eliminate_dominated_general_rows(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    if st.active_rows.len() < 2 || st.num_vars() == 0 {
        return false;
    }
    let Some((sides, col_sides)) = collect_general_row_sides(st, budget) else {
        return false;
    };
    if sides.len() < 2 {
        return false;
    }

    let mut work = 0usize;
    let mut changed = false;
    for (idx2, s2) in sides.iter().enumerate() {
        if work >= MAX_DOM_WORK / 2 || budget.is_time_exceeded() {
            break;
        }
        if !s2.is_one_sided || s2.terms.len() > MAX_GEN_DOM_SUB_LEN || !st.active_rows[s2.row] {
            continue;
        }
        let Some(&(piv_c, _)) = s2.terms.iter().min_by_key(|&&(c, _)| col_sides[c].len()) else {
            continue;
        };
        if col_sides[piv_c].len() >= MAX_GEN_DOM_COL_DEG {
            continue;
        }
        for &idx1 in &col_sides[piv_c] {
            if idx1 == idx2 {
                continue;
            }
            let s1 = &sides[idx1];
            if s1.row == s2.row || !st.active_rows[s1.row] || s1.terms.len() <= s2.terms.len() {
                continue;
            }
            work += 1;
            if (s1.sig & s2.sig) != s2.sig {
                continue;
            }
            work += s1.terms.len();
            if general_row_implies(st, s1, s2) {
                st.active_rows[s2.row] = false;
                st.stats.rows_removed += 1;
                changed = true;
                break;
            }
        }
    }
    changed
}

fn general_row_implies(st: &PresolveState<'_>, s1: &GenRowSide, s2: &GenRowSide) -> bool {
    let mut scale: Option<f64> = None;
    let mut min_extra = 0.0_f64;
    let mut p2 = 0usize;

    for &(c1, a1) in &s1.terms {
        if p2 < s2.terms.len() && s2.terms[p2].0 == c1 {
            let b2 = s2.terms[p2].1;
            if let Some(sc) = scale {
                if (a1 - sc * b2).abs() > 1e-9 * (1.0 + a1.abs()) {
                    return false;
                }
            } else {
                let sc = a1 / b2;
                if !sc.is_finite() || sc <= 1e-9 || sc > 1e9 {
                    return false;
                }
                scale = Some(sc);
            }
            p2 += 1;
        } else {
            let term = if a1 > 0.0 {
                a1 * st.lb[c1]
            } else {
                a1 * st.ub[c1]
            };
            if !term.is_finite() {
                return false;
            }
            min_extra += term;
        }
    }
    if p2 != s2.terms.len() {
        return false;
    }
    let Some(sc) = scale else {
        return false;
    };
    let implied_rhs = (s1.rhs - min_extra) / sc;
    implied_rhs.is_finite() && implied_rhs <= s2.rhs + 1e-9 * (1.0 + s2.rhs.abs())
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
        let mut dominated = false;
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
                dominated = true;
                break;
            }
        }
        if dominated {
            st.ub[j2] = 0.0;
            st.stats.bounds_tightened += 1;
            changed = true;
        }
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

#[inline]
fn is_sorted_subset(sub: &[usize], sup: &[usize]) -> bool {
    let mut i = 0usize;
    for &x in sub {
        while i < sup.len() && sup[i] < x {
            i += 1;
        }
        if i >= sup.len() || sup[i] != x {
            return false;
        }
        i += 1;
    }
    true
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
    fn general_subset_row_dominance_eliminates_implied_row() {
        // app1-1 pattern:
        // r1: 0.0001*b - x + y >= 0.0001  (b in {0,1} => x - y <= -0.0001*(1 - b) <= 0!)
        // r2: x - y <= 0                  (strictly implied by r1!)
        let prob = MipProblem::new(
            "gen_row_dom".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "b".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 1.0,
                },
                Variable {
                    name: "x".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 5.0,
                    obj: -2.0,
                },
                Variable {
                    name: "y".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 5.0,
                    obj: 1.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "r1".into(),
                    sense: RowSense::Ge,
                    lhs: 0.0001,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                    vals: vec![0.0001, -1.0, 1.0],
                },
                ConstraintRow {
                    name: "r2".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(1), ColIdx(2)],
                    vals: vec![1.0, -1.0],
                },
            ],
        );
        let dbg = crate::paranoia::DebugSolution::new(vec![1.0, 5.0, 5.0], 1e-6);
        let pre = presolve_mip(&prob, Some(&dbg));
        assert!(
            pre.stats.rows_removed >= 1,
            "r2 must be removed as dominated by r1"
        );
        let out = solve_mip(&prob, &SolveConfig::default());
        assert!((out.stats.primal_bound.unwrap_or(f64::NAN) - (-4.9999)).abs() < 1e-3);
    }
}
