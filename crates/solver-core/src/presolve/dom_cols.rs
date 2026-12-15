//! 64-bit Bloom-filtered subset column dominance, paired with primal-exact row dominance.
//!
//! Targets set-covering (`rail507`, `fast0507`), set-partitioning (`air05`), and mixed
//! models (`app1-1`, `app1-2`) under a strict deterministic work budget.

use crate::budget::Budget;
use crate::presolve::dom_rows::run_dominated_rows;
use crate::presolve::state::{PassResult, PresolveState, RowActivity, compute_row_activity};
use crate::problem::{ObjSense, VarType};

const MAX_DOM_WORK: usize = 5_000_000;

/// Pass D2: Eliminates redundant/subset-partitioning rows (primal-exact) and
/// subset-dominated binary columns (dual-valid, skipped with `--debug-solution`).
pub(super) fn run_dominated_rows_and_cols(
    st: &mut PresolveState<'_>,
    budget: Budget,
) -> PassResult {
    let mut changed = match run_dominated_rows(st, budget) {
        PassResult::Infeasible => return PassResult::Infeasible,
        PassResult::Changed => true,
        PassResult::Unchanged => false,
    };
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
}
