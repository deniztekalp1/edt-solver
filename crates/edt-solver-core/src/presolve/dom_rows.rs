//! Primal-exact row dominance and subset set-partitioning reductions.
//!
//! Includes:
//! - Dominated set-covering row removal (`S1 subseteq S2`, both `>= 1`).
//! - Subset set-partitioning / packing forcing (`sum_{S1} x_j >= L1` and `sum_{S2} x_j <= U2`,
//!   `S1 subset S2`, `U2 - L1 == sum_{S2 \ S1} lb_j` => fix `S2 \ S1` to `lb` and drop `S2`).
//! - General subset-support inequality row dominance (`sum_{S1} a_j x_j <= rhs_1` implies
//!   `sum_{S2} b_j x_j <= rhs_2` via box activity of `S1 \ S2`).

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::BOUND_TOL;
use crate::presolve::state::{PassResult, PresolveState};

const MAX_ROW_DOM_WORK: usize = 2_500_000;
const MAX_COVER_ROW_LEN: usize = 64;
const MAX_PART_SUB_LEN: usize = 256;
const MAX_PART_SUPER_LEN: usize = 2_048;
const MAX_GEN_DOM_SUPER_LEN: usize = 32;
const MAX_GEN_DOM_SUB_LEN: usize = 16;
const MAX_GEN_DOM_COL_DEG: usize = 256;

/// Runs all primal-exact row dominance passes.
pub(super) fn run_dominated_rows(st: &mut PresolveState<'_>, budget: Budget) -> PassResult {
    let mut changed = eliminate_dominated_covering_rows(st, budget);
    if !budget.is_time_exceeded() {
        match eliminate_subset_partition_rows(st, budget) {
            PassResult::Infeasible => return PassResult::Infeasible,
            PassResult::Changed => changed = true,
            PassResult::Unchanged => {}
        }
    }
    if !budget.is_time_exceeded() && eliminate_dominated_general_rows(st, budget) {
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
                shift += a * st.fixed_val(j);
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
        .filter(|&idx| cover_rows[idx].2.len() <= MAX_COVER_ROW_LEN)
        .collect();
    order.sort_by_key(|&idx| (cover_rows[idx].2.len(), cover_rows[idx].0));

    let mut work = 0usize;
    let mut changed = false;
    for idx1 in order {
        if work >= MAX_ROW_DOM_WORK || budget.is_time_exceeded() {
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

struct UnitBoundRow {
    row: usize,
    negated: bool,
    bound: f64,
    sig: u64,
    cols: Vec<usize>,
}

struct UnitBoundTables {
    lb: Vec<UnitBoundRow>,
    ub: Vec<UnitBoundRow>,
    col_ub: Vec<Vec<usize>>,
}

fn parse_unit_bound_row(st: &PresolveState<'_>, i: usize) -> Option<(bool, f64, u64, Vec<usize>)> {
    let mut sign = 0.0_f64;
    let mut shift = 0.0_f64;
    let mut cols = Vec::new();
    for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
        if a.abs() <= 1e-13 || st.substituted[j] {
            continue;
        }
        if st.is_fixed(j) {
            shift += a * st.fixed_val(j);
            continue;
        }
        if !st.lb[j].is_finite() || cols.len() >= MAX_PART_SUPER_LEN {
            return None;
        }
        if sign == 0.0 {
            if (a - 1.0).abs() <= 1e-11 {
                sign = 1.0;
            } else if (a + 1.0).abs() <= 1e-11 {
                sign = -1.0;
            } else {
                return None;
            }
        } else if (a - sign).abs() > 1e-11 {
            return None;
        }
        cols.push(j);
    }
    if cols.is_empty() {
        return None;
    }
    cols.sort_unstable();
    if cols.windows(2).any(|w| w[0] == w[1]) {
        return None;
    }
    let mut sig = 0u64;
    for &c in &cols {
        sig |= 1u64 << (c & 63);
    }
    Some((sign < 0.0, shift, sig, cols))
}

fn collect_unit_bound_rows(st: &PresolveState<'_>, budget: Budget) -> Option<UnitBoundTables> {
    let m = st.active_rows.len();
    let n = st.num_vars();
    let mut lb_rows: Vec<UnitBoundRow> = Vec::new();
    let mut ub_rows: Vec<UnitBoundRow> = Vec::new();
    let mut col_ub_rows: Vec<Vec<usize>> = vec![Vec::new(); n];

    for i in 0..m {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return None;
        }
        if !st.active_rows[i] {
            continue;
        }
        let has_lhs = st.row_lhs[i].is_finite();
        let has_rhs = st.row_rhs[i].is_finite();
        if !has_lhs && !has_rhs {
            continue;
        }
        let Some((negated, shift, sig, cols)) = parse_unit_bound_row(st, i) else {
            continue;
        };
        let lb_val = if !negated && has_lhs {
            Some(st.row_lhs[i] - shift)
        } else if negated && has_rhs {
            Some(-(st.row_rhs[i] - shift))
        } else {
            None
        };
        let ub_val = if !negated && has_rhs {
            Some(st.row_rhs[i] - shift)
        } else if negated && has_lhs {
            Some(-(st.row_lhs[i] - shift))
        } else {
            None
        };

        if let Some(bound) = ub_val
            && cols.len() >= 2
        {
            let ub_idx = ub_rows.len();
            for &c in &cols {
                col_ub_rows[c].push(ub_idx);
            }
            let also_lb = lb_val.filter(|_| cols.len() <= MAX_PART_SUB_LEN);
            let lb_cols = also_lb.map(|_| cols.clone());
            ub_rows.push(UnitBoundRow {
                row: i,
                negated,
                bound,
                sig,
                cols,
            });
            if let (Some(lb_b), Some(lcols)) = (also_lb, lb_cols) {
                lb_rows.push(UnitBoundRow {
                    row: i,
                    negated,
                    bound: lb_b,
                    sig,
                    cols: lcols,
                });
            }
        } else if let Some(lb_b) = lb_val
            && cols.len() <= MAX_PART_SUB_LEN
        {
            lb_rows.push(UnitBoundRow {
                row: i,
                negated,
                bound: lb_b,
                sig,
                cols,
            });
        }
    }

    lb_rows.sort_by_key(|r| (r.cols.len(), r.row));
    Some(UnitBoundTables {
        lb: lb_rows,
        ub: ub_rows,
        col_ub: col_ub_rows,
    })
}

fn apply_subset_partition_pair(
    st: &mut PresolveState<'_>,
    r1: &UnitBoundRow,
    r2: &UnitBoundRow,
) -> bool {
    let mut p1 = 0usize;
    for &c2 in &r2.cols {
        if p1 < r1.cols.len() && r1.cols[p1] == c2 {
            p1 += 1;
            continue;
        }
        let lb = st.lb[c2];
        if lb > st.ub[c2] + BOUND_TOL {
            return false;
        }
        if st.ub[c2] > lb + BOUND_TOL {
            if let Some(dbg) = st.debug_sol.as_ref() {
                dbg.check_var_bound(ColIdx(c2 as u32), lb, lb, "presolve_subset_partition");
            }
            st.ub[c2] = lb;
            st.stats.bounds_tightened += 1;
        }
    }

    if !r1.negated {
        if !st.row_rhs[r1.row].is_finite() || st.row_rhs[r1.row] > st.row_lhs[r1.row] {
            st.row_rhs[r1.row] = st.row_lhs[r1.row];
            st.check_row_paranoia(r1.row, "presolve_subset_part_le", "presolve_subset_part_ge");
        }
    } else if !st.row_lhs[r1.row].is_finite() || st.row_lhs[r1.row] < st.row_rhs[r1.row] {
        st.row_lhs[r1.row] = st.row_rhs[r1.row];
        st.check_row_paranoia(r1.row, "presolve_subset_part_le", "presolve_subset_part_ge");
    }
    st.active_rows[r2.row] = false;
    st.stats.rows_removed += 1;
    true
}

/// Primal-exact: if `r1` enforces `sum_{S1} x_j >= L1` and `r2` enforces `sum_{S2} x_j <= U2`
/// with `S1` a strict subset of `S2` (unit `+1` or negated `-1` coeffs, finite lower bounds),
/// then `sum_{S2 \ S1} x_j <= U2 - L1`. Whenever `U2 - L1 == sum_{S2 \ S1} lb_j`, every variable
/// in `S2 \ S1` is fixed to its lower bound, `r1` becomes an equality, and `r2` is redundant.
fn eliminate_subset_partition_rows(st: &mut PresolveState<'_>, budget: Budget) -> PassResult {
    if st.active_rows.len() < 2 || st.num_vars() == 0 {
        return PassResult::Unchanged;
    }
    let Some(tables) = collect_unit_bound_rows(st, budget) else {
        return PassResult::Unchanged;
    };
    if tables.lb.is_empty() || tables.ub.is_empty() {
        return PassResult::Unchanged;
    }

    let mut work = 0usize;
    let mut changed = false;
    for r1 in &tables.lb {
        if work >= MAX_ROW_DOM_WORK || budget.is_time_exceeded() {
            break;
        }
        if !st.active_rows[r1.row] {
            continue;
        }
        let Some(&pivot_c) = r1.cols.iter().min_by_key(|&&c| tables.col_ub[c].len()) else {
            continue;
        };
        for &ub_idx in &tables.col_ub[pivot_c] {
            let r2 = &tables.ub[ub_idx];
            if r2.row == r1.row || !st.active_rows[r2.row] || r2.cols.len() <= r1.cols.len() {
                continue;
            }
            work += 1;
            if (r2.sig & r1.sig) != r1.sig {
                continue;
            }
            work += r2.cols.len();
            let Some(diff_lb) = strict_subset_diff_lb_sum(st, &r1.cols, &r2.cols) else {
                continue;
            };
            let slack = (r2.bound - r1.bound) - diff_lb;
            let scale = 1.0 + r2.bound.abs() + r1.bound.abs() + diff_lb.abs();
            if slack < -1e-5 * scale {
                return PassResult::Infeasible;
            }
            if slack > 1e-10 * scale {
                continue;
            }
            if !apply_subset_partition_pair(st, r1, r2) {
                return PassResult::Infeasible;
            }
            changed = true;
        }
    }

    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

/// If sorted `sub` is a strict subset of sorted `sup`, returns `Some(sum_{j in sup \ sub} lb[j])`.
fn strict_subset_diff_lb_sum(st: &PresolveState<'_>, sub: &[usize], sup: &[usize]) -> Option<f64> {
    if sup.len() <= sub.len() {
        return None;
    }
    let mut p1 = 0usize;
    let mut diff_lb = 0.0_f64;
    for &c2 in sup {
        if p1 < sub.len() && sub[p1] == c2 {
            p1 += 1;
        } else {
            let lb = st.lb[c2];
            if !lb.is_finite() {
                return None;
            }
            diff_lb += lb;
        }
    }
    (p1 == sub.len()).then_some(diff_lb)
}

struct GenRowSide {
    row: usize,
    is_one_sided: bool,
    sig: u64,
    rhs: f64,
    terms: Vec<(usize, f64)>,
}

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
        if work >= MAX_ROW_DOM_WORK || budget.is_time_exceeded() {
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
    use crate::paranoia::DebugSolution;
    use crate::presolve::presolve_mip;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::solve::{SolveConfig, solve_mip};

    #[test]
    fn subset_partition_row_fixes_extra_vars_and_removes_superset() {
        // r1: x0 + x1 + x2 >= 1
        // r2: x0 + x1 + x2 + x3 + x4 <= 1  -> forces x3 = 0, x4 = 0, tightens r1 to == 1, drops r2!
        let prob = MipProblem::new(
            "subset_part".into(),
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
                    obj: 5.0,
                },
                Variable {
                    name: "x2".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 7.0,
                },
                Variable {
                    name: "x3".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -10.0,
                },
                Variable {
                    name: "x4".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -20.0,
                },
            ],
            vec![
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
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(3), ColIdx(4)],
                    vals: vec![1.0, 1.0, 1.0, 1.0, 1.0],
                },
            ],
        );
        let dbg = DebugSolution::new(vec![1.0, 0.0, 0.0, 0.0, 0.0], 1e-6);
        let mut toggles = crate::toggles::SolverToggles::default();
        toggles.disable(crate::toggles::Component::SingletonCol);
        toggles.disable(crate::toggles::Component::ParallelCols);
        let pre = crate::presolve::presolve_mip_with_options(
            &prob,
            Some(&dbg),
            crate::budget::Budget::unbounded(),
            &toggles,
        );
        assert_eq!(pre.map.fixed_values[3], Some(0.0));
        assert_eq!(pre.map.fixed_values[4], Some(0.0));
        let out = solve_mip(
            &prob,
            &SolveConfig {
                debug_solution: Some(dbg),
                ..SolveConfig::default()
            },
        );
        assert_eq!(out.stats.primal_bound, Some(2.0));
    }

    #[test]
    fn general_subset_row_dominance_eliminates_implied_row() {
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
        let dbg = DebugSolution::new(vec![1.0, 5.0, 5.0], 1e-6);
        let pre = presolve_mip(&prob, Some(&dbg));
        assert!(
            pre.stats.rows_removed >= 1,
            "r2 must be removed as dominated by r1"
        );
        let out = solve_mip(&prob, &SolveConfig::default());
        assert!((out.stats.primal_bound.unwrap_or(f64::NAN) - (-4.9999)).abs() < 1e-3);
    }
}
