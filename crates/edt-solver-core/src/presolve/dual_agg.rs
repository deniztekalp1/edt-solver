//! VUB binary dual aggregation (`x_j = y` or `x_j = 1 - y`) for single-lock binaries.
//!
//! Sound optimality-preserving reduction:
//! If true binary `x_j` (`lb = 0, ub = 1`) has a single up-lock (resp. down-lock) in a
//! strictly one-sided inequality row `r` with finite activity and exact favorable/zero cost
//! `c_min <= 0.0` (resp. `c_min >= 0.0`), and there is a true binary `y != x_j` in `r` such that:
//!   1. Pushing `y` to its relaxing bound makes row `r` redundant for ALL feasible values of
//!      other variables (certified exact `max_act(y = y_relax) <= rhs_norm` with zero tolerance), and
//!   2. Pushing `y` to its tightening bound makes pushing `x_j` to its favorable bound
//!      strictly infeasible in row `r` (`min_act_lo + |d_y| + |d_j| > rhs_norm + FEAS_TOL * scale`).
//!
//! Then there exists an optimal solution with `x_j = y` (when `d_j * d_y < 0`) or
//! `x_j = 1 - y` (when `d_j * d_y > 0`).
//!
//! Applied sequentially with target protection (`is_target[y] = true`) so no chains, cycles,
//! or stale-cost eliminations can occur within a single pass.

use crate::budget::Budget;
use crate::lp::add_directed;
use crate::presolve::exact_sum::ExactExpansion;
use crate::presolve::locks::compute_var_locks;
use crate::presolve::state::PresolveState;
use crate::presolve::{FEAS_TOL, LinearSub, PostsolveOp};
use crate::problem::{ObjSense, VarType};

const MAX_DUAL_AGG_ROW_LEN: usize = 4_096;

#[derive(Debug, Clone, Copy)]
struct RowAggSummary {
    rhs_norm: f64,
    sign: f64,
    max_act_up: f64,
    min_act_lo: f64,
    top1: Option<(usize, f64)>,
    top2: Option<(usize, f64)>,
}

#[inline]
fn is_true_binary(st: &PresolveState<'_>, col: usize) -> bool {
    !st.substituted[col]
        && st.var_types[col] == VarType::Binary
        && st.lb[col] == 0.0
        && st.ub[col].to_bits() == 1.0_f64.to_bits()
}

fn directed_term_bounds(coeff: f64, lb: f64, ub: f64) -> Option<(f64, f64)> {
    if !coeff.is_finite() || !lb.is_finite() || !ub.is_finite() {
        return None;
    }
    let p_lo = coeff * lb;
    let p_hi = coeff * ub;
    if !p_lo.is_finite() || !p_hi.is_finite() {
        return None;
    }
    let (mn, mx) = if p_lo <= p_hi {
        (p_lo, p_hi)
    } else {
        (p_hi, p_lo)
    };
    let lo = if mn == 0.0 { 0.0 } else { mn.next_down() };
    let hi = if mx == 0.0 { 0.0 } else { mx.next_up() };
    (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
}

fn summarize_one_sided_row(st: &PresolveState<'_>, row: usize) -> Option<RowAggSummary> {
    if !st.active_rows[row]
        || st.row_cols[row].len() < 2
        || st.row_cols[row].len() > MAX_DUAL_AGG_ROW_LEN
    {
        return None;
    }
    let has_lhs = st.row_lhs[row].is_finite();
    let has_rhs = st.row_rhs[row].is_finite();
    if has_lhs == has_rhs {
        return None;
    }
    let (sign, rhs_norm) = if has_rhs {
        (1.0_f64, st.row_rhs[row])
    } else {
        (-1.0_f64, -st.row_lhs[row])
    };
    if !rhs_norm.is_finite() {
        return None;
    }

    let mut max_act_up = 0.0_f64;
    let mut min_act_lo = 0.0_f64;
    let mut top1: Option<(usize, f64)> = None;
    let mut top2: Option<(usize, f64)> = None;

    for (&col, &raw_a) in st.row_cols[row].iter().zip(st.row_vals[row].iter()) {
        if raw_a == 0.0 {
            continue;
        }
        if st.substituted[col] {
            return None;
        }
        let coeff = sign * raw_a;
        let (t_lo, t_hi) = directed_term_bounds(coeff, st.lb[col], st.ub[col])?;
        min_act_lo = add_directed(min_act_lo, t_lo, false);
        max_act_up = add_directed(max_act_up, t_hi, true);
        if !min_act_lo.is_finite() || !max_act_up.is_finite() {
            return None;
        }
        if coeff.abs() > 1e-12 && is_true_binary(st, col) {
            let abs_c = coeff.abs();
            if top1.is_none_or(|(_, v)| abs_c > v.abs()) {
                top2 = top1;
                top1 = Some((col, coeff));
            } else if top2.is_none_or(|(_, v)| abs_c > v.abs()) {
                top2 = Some((col, coeff));
            }
        }
    }

    top1?;
    Some(RowAggSummary {
        rhs_norm,
        sign,
        max_act_up,
        min_act_lo,
        top1,
        top2,
    })
}

fn find_col_coeff_unique(st: &PresolveState<'_>, row: usize, col: usize, sign: f64) -> Option<f64> {
    let mut found = None;
    for (&c, &a) in st.row_cols[row].iter().zip(st.row_vals[row].iter()) {
        if c == col && a != 0.0 {
            if found.is_some() {
                return None;
            }
            found = Some(sign * a);
        }
    }
    found
}

fn row_max_act_if_y_relaxes_le_rhs_exact(
    st: &PresolveState<'_>,
    row: usize,
    sign: f64,
    rhs_norm: f64,
    y_col: usize,
    d_y: f64,
) -> bool {
    let mut exp = ExactExpansion::new();
    exp.add(-rhs_norm);
    for (&col, &raw_a) in st.row_cols[row].iter().zip(st.row_vals[row].iter()) {
        if raw_a == 0.0 {
            continue;
        }
        if st.substituted[col] {
            return false;
        }
        let coeff = sign * raw_a;
        if col == y_col {
            // Relaxing value of true binary `y` in `<=`: `0` when `d_y > 0`, `1` when `d_y < 0`.
            if d_y < 0.0 {
                exp.add(coeff);
            }
            continue;
        }
        let bnd = if coeff > 0.0 { st.ub[col] } else { st.lb[col] };
        if !bnd.is_finite() {
            return false;
        }
        exp.add_prod(coeff, bnd);
    }
    matches!(exp.exact_sign(), Some(-1 | 0))
}

fn check_vub_candidate(
    st: &PresolveState<'_>,
    row: usize,
    summary: RowAggSummary,
    col_j: usize,
    push_up: bool,
) -> Option<(usize, f64, f64)> {
    let d_j = find_col_coeff_unique(st, row, col_j, summary.sign)?;
    if push_up && d_j <= 0.0 {
        return None;
    }
    if !push_up && d_j >= 0.0 {
        return None;
    }
    let (y_col, d_y) = match (summary.top1, summary.top2) {
        (Some((c, d)), _) if c != col_j => (c, d),
        (_, Some((c, d))) if c != col_j => (c, d),
        _ => return None,
    };
    if !is_true_binary(st, y_col) {
        return None;
    }
    // Verify `y_col` appears uniquely in `row`.
    let d_y_unique = find_col_coeff_unique(st, row, y_col, summary.sign)?;
    if d_y_unique.to_bits() != d_y.to_bits() {
        return None;
    }

    let abs_dj = d_j.abs();
    let abs_dy = d_y.abs();
    let scale = 1.0_f64.max(summary.rhs_norm.abs()).max(abs_dy);
    let max_if_relax = add_directed(summary.max_act_up, -abs_dy, true);
    if max_if_relax > summary.rhs_norm {
        if max_if_relax > summary.rhs_norm + 1e-10 * scale {
            return None;
        }
        if !row_max_act_if_y_relaxes_le_rhs_exact(
            st,
            row,
            summary.sign,
            summary.rhs_norm,
            y_col,
            d_y,
        ) {
            return None;
        }
    }
    let min_if_conflict = add_directed(
        add_directed(summary.min_act_lo, abs_dy, false),
        abs_dj,
        false,
    );
    if min_if_conflict <= summary.rhs_norm + FEAS_TOL * scale {
        return None;
    }

    // Defer 2-variable binary complement cliques (`x + y <= 1`) to implication/clique passes.
    if d_j * d_y > 0.0 && st.row_cols[row].len() <= 2 {
        return None;
    }
    let (offset, slope) = if d_j * d_y < 0.0 {
        (0.0_f64, 1.0_f64)
    } else {
        (1.0_f64, -1.0_f64)
    };
    Some((y_col, offset, slope))
}

/// Applies sound VUB binary dual aggregation (`x_j = y` or `x_j = 1 - y`) for single-lock
/// binaries with exact favorable/zero cost.
pub(super) fn apply_vub_dual_aggregation(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    let Some(locks) = compute_var_locks(st, budget) else {
        return false;
    };
    let Some(mut col_rows) = st.build_col_incidence_budgeted(usize::MAX, 0.0, budget) else {
        return false;
    };
    let n = st.num_vars();
    let m = st.active_rows.len();
    let obj_sign = match st.problem.obj_sense {
        ObjSense::Minimize => 1.0,
        ObjSense::Maximize => -1.0,
    };

    let mut is_target = vec![false; n];
    let mut row_cache: Vec<Option<Option<RowAggSummary>>> = vec![None; m];
    let mut changed = false;

    for col_j in 0..n {
        if col_j.is_multiple_of(4_096) && budget.is_time_exceeded() {
            break;
        }
        if is_target[col_j] || !is_true_binary(st, col_j) {
            continue;
        }
        let c_min = obj_sign * st.work_obj[col_j];
        let up_cand =
            (locks.up[col_j] == 1 && c_min <= 0.0).then_some((locks.up_row[col_j] as usize, true));
        let down_cand = (locks.down[col_j] == 1 && c_min >= 0.0)
            .then_some((locks.down_row[col_j] as usize, false));

        let mut matched = None;
        for (row, push_up) in [up_cand, down_cand].into_iter().flatten() {
            let summary_opt =
                *row_cache[row].get_or_insert_with(|| summarize_one_sided_row(st, row));
            let Some(summary) = summary_opt else {
                continue;
            };
            if let Some((y_col, offset, slope)) =
                check_vub_candidate(st, row, summary, col_j, push_up)
            {
                matched = Some((y_col, offset, slope));
                break;
            }
        }
        let Some((y_col, offset, slope)) = matched else {
            continue;
        };

        if let Some(y_val) = st
            .debug_sol
            .as_ref()
            .and_then(|d| d.values.get(y_col).copied())
        {
            st.witness_fix_var(col_j, offset + slope * y_val, "presolve_vub_dual_agg");
        }
        let obj_j = st.work_obj[col_j];
        if obj_j != 0.0 {
            st.obj_offset += obj_j * offset;
            st.work_obj[y_col] += obj_j * slope;
            st.work_obj[col_j] = 0.0;
        }
        st.substituted[col_j] = true;
        st.stats.vars_substituted += 1;
        is_target[y_col] = true;

        // Invalidate cached summaries for every row touched by substituting `col_j`.
        for &r in &col_rows[col_j] {
            if r < row_cache.len() {
                row_cache[r] = None;
            }
        }
        let terms = vec![(y_col, slope)];
        st.substitute_col_in_rows(
            usize::MAX,
            col_j,
            offset,
            &terms,
            &mut col_rows,
            Some(("presolve_vub_dual_agg_le", "presolve_vub_dual_agg_ge")),
        );
        st.postsolve_ops.push(PostsolveOp::Linear(LinearSub {
            elim_orig: col_j,
            offset,
            terms,
        }));
        changed = true;
    }

    if changed {
        st.verify_debug_witness("presolve_vub_dual_agg");
    }
    changed
}

#[cfg(test)]
mod tests {
    use crate::index::ColIdx;
    use crate::paranoia::DebugSolution;
    use crate::presolve::presolve_mip;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::solve::{SolveConfig, solve_mip};
    use crate::stats::SolveStatus;

    fn bin(name: &str, obj: f64) -> Variable {
        Variable {
            name: name.into(),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj,
        }
    }

    fn le_row(name: &str, cols: &[u32], vals: &[f64], rhs: f64) -> ConstraintRow {
        ConstraintRow {
            name: name.into(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs,
            cols: cols.iter().map(|&c| ColIdx(c)).collect(),
            vals: vals.to_vec(),
        }
    }

    #[test]
    fn vub_dual_agg_eliminates_multi_var_vub_and_preserves_paranoia_witness() {
        // min -3 x0 - 2 x1 + 4 y + z
        // s.t. x0 + x1 - 2 y <= 0   (single up-lock for both x0, x1; y=1 makes row redundant!)
        //      -x0 - x1 + z <= 0    (down-lock for x0, x1)
        //      y + z >= 1
        // Optimal: y=1, x0=1, x1=1, z=0 => obj = -3 - 2 + 4 = -1.
        // Non-optimal-for-x0 feasible witness: y=1, x0=0, x1=1, z=0 (obj = 2) ->
        // witness transforms x0 -> 1 (improving obj to -1) and passes paranoia!
        let prob = MipProblem::new(
            "vub_pos".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin("x0", -3.0),
                bin("x1", -2.0),
                bin("y", 4.0),
                bin("z", 1.0),
            ],
            vec![
                le_row("r_vub", &[0, 1, 2], &[1.0, 1.0, -2.0], 0.0),
                le_row("r_dn", &[0, 1, 3], &[-1.0, -1.0, 1.0], 0.0),
                ConstraintRow {
                    name: "r_ge".into(),
                    sense: RowSense::Ge,
                    lhs: 1.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(2), ColIdx(3)],
                    vals: vec![1.0, 1.0],
                },
            ],
        );
        let dbg = DebugSolution::new(vec![0.0, 1.0, 1.0, 0.0], 1e-6);
        let pre = presolve_mip(&prob, Some(&dbg));
        assert!(
            pre.stats.vars_substituted >= 2,
            "expected x0 and x1 substituted via VUB dual agg, got {}",
            pre.stats.vars_substituted
        );
        let out = solve_mip(
            &prob,
            &SolveConfig {
                debug_solution: Some(dbg),
                ..SolveConfig::default()
            },
        );
        assert_eq!(out.stats.status, SolveStatus::Optimal);
        assert!((out.stats.primal_bound.unwrap_or(f64::NAN) - (-1.0)).abs() <= 1e-6);
    }

    #[test]
    fn vub_dual_agg_rejects_tiny_unfavorable_cost_and_sum_conflict() {
        // Negative case 1: x0 has tiny UNFAVORABLE cost +1e-13 > 0 with single up-lock x0 - y <= 0.
        // Must NOT substitute x0 := y!
        let prob_cost = MipProblem::new(
            "vub_neg_cost".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin("x0", 1e-13), bin("y", 0.0), bin("z", 0.0)],
            vec![
                le_row("r_vub", &[0, 1], &[1.0, -1.0], 0.0),
                le_row("r_dn", &[0, 2], &[-1.0, 1.0], 0.0),
                le_row("r_y", &[1, 2], &[-1.0, -1.0], -1.0),
            ],
        );
        let pre = presolve_mip(&prob_cost, None);
        let entry = pre.stats.passes.get("vub_dual_agg");
        assert_eq!(
            entry.map_or(0, |e| e.vars_substituted),
            0,
            "vub_dual_agg must never fire on tiny unfavorable cost +1e-13"
        );

        // Negative case 2: x0 + x1 - y <= 0 (y=1 does NOT make row redundant since x0+x1 can be 2!).
        // Optimal is y=1, x0=1, x1=0 (obj = -3 + 1 = -2), NOT x0=x1=y=1 (infeasible!).
        let prob_sum = MipProblem::new(
            "vub_neg_sum".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin("x0", -3.0), bin("x1", -2.0), bin("y", 1.0)],
            vec![le_row("r_pack", &[0, 1, 2], &[1.0, 1.0, -1.0], 0.0)],
        );
        let out = solve_mip(&prob_sum, &SolveConfig::default());
        assert_eq!(out.stats.status, SolveStatus::Optimal);
        assert!((out.stats.primal_bound.unwrap_or(f64::NAN) - (-2.0)).abs() <= 1e-6);
    }

    fn exact_i128_opt(
        n: usize,
        objs: &[i128],
        rows_i: &[(Vec<(usize, i128)>, i128)],
    ) -> Option<(i128, usize)> {
        let mut best: Option<(i128, usize)> = None;
        for mask in 0..(1usize << n) {
            let feas = rows_i.iter().all(|(terms, rhs)| {
                let act: i128 = terms
                    .iter()
                    .map(|&(j, c)| if (mask >> j) & 1 != 0 { c } else { 0 })
                    .sum();
                act <= *rhs
            });
            if feas {
                let obj: i128 = (0..n)
                    .map(|j| if (mask >> j) & 1 != 0 { objs[j] } else { 0 })
                    .sum();
                if best.is_none_or(|(b, _)| obj < b) {
                    best = Some((obj, mask));
                }
            }
        }
        best
    }

    fn build_scaled_case(
        case: usize,
        scale_i: i128,
        next_u64: &mut impl FnMut() -> u64,
    ) -> (MipProblem, Option<(i128, usize)>) {
        let big_i: i128 = 1_000_000_000 * scale_i;
        let tiny_choices: [i128; 5] = [5, 10, 50, 100, -5];
        let obj_choices: [i128; 6] = [-50_000, -10_000, -5_000, 5_000, 10_000, 20_000];
        let n = 4 + (next_u64() as usize % 3);
        let m = 3 + (next_u64() as usize % 3);
        let objs: Vec<i128> = (0..n)
            .map(|_| obj_choices[next_u64() as usize % obj_choices.len()])
            .collect();

        let mut rows_i: Vec<(Vec<(usize, i128)>, i128)> = Vec::with_capacity(m);
        let t2 = tiny_choices[next_u64() as usize % tiny_choices.len()];
        let rhs0 = if case.is_multiple_of(2) {
            0
        } else {
            tiny_choices[next_u64() as usize % tiny_choices.len()]
        };
        rows_i.push((vec![(0, big_i), (1, -big_i), (2, t2)], rhs0));
        for _ in 1..m {
            let mut terms = Vec::new();
            for j in 0..n {
                if (next_u64() % 10) < 7 {
                    let raw = i128::from(next_u64() % 7) - 3;
                    let c = if raw == 0 {
                        -1
                    } else if j == 0 && raw > 0 {
                        -raw
                    } else {
                        raw
                    };
                    terms.push((j, c * scale_i));
                }
            }
            if terms.is_empty() {
                terms.push((0, -scale_i));
            }
            let rhs = (i128::from(next_u64() % 6) - 2) * scale_i;
            rows_i.push((terms, rhs));
        }
        let best = exact_i128_opt(n, &objs, &rows_i);
        let vars: Vec<Variable> = (0..n)
            .map(|j| bin(&format!("x{j}"), objs[j] as f64 / scale_i as f64))
            .collect();
        let rows: Vec<ConstraintRow> = rows_i
            .iter()
            .enumerate()
            .map(|(r, (terms, rhs))| {
                let cols: Vec<u32> = terms.iter().map(|&(j, _)| j as u32).collect();
                let vals: Vec<f64> = terms
                    .iter()
                    .map(|&(_, c)| c as f64 / scale_i as f64)
                    .collect();
                le_row(&format!("r{r}"), &cols, &vals, *rhs as f64 / scale_i as f64)
            })
            .collect();
        let prob = MipProblem::new(
            format!("adv_{case}"),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        (prob, best)
    }

    #[test]
    fn scaled_cancellation_differential_matches_exact_i128_enumeration() {
        let scale_i: i128 = 10_000;
        let mut seed: u64 = 0x5EED_CA11_D0A1;
        let mut next_u64 = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            seed
        };

        let mut solved_exact = 0usize;
        for case in 0..40usize {
            let (prob, best) = build_scaled_case(case, scale_i, &mut next_u64);
            let n = prob.num_vars();
            match best {
                None => {
                    let out = solve_mip(&prob, &SolveConfig::default());
                    assert!(
                        matches!(
                            out.stats.status,
                            SolveStatus::Infeasible | SolveStatus::Unknown
                        ),
                        "case {case}: expected Infeasible/Unknown, got {:?}",
                        out.stats.status
                    );
                    if out.stats.status == SolveStatus::Infeasible {
                        solved_exact += 1;
                    }
                }
                Some((opt_i, mask)) => {
                    let vals: Vec<f64> = (0..n)
                        .map(|j| f64::from(u8::from(((mask >> j) & 1) != 0)))
                        .collect();
                    let out = solve_mip(
                        &prob,
                        &SolveConfig {
                            debug_solution: Some(DebugSolution::new(vals, 1e-6)),
                            ..SolveConfig::default()
                        },
                    );
                    let opt_f = opt_i as f64 / scale_i as f64;
                    match out.stats.status {
                        SolveStatus::Optimal => {
                            let got = out.stats.primal_bound.unwrap_or(f64::NAN);
                            assert!(
                                (got - opt_f).abs() <= 1e-6,
                                "case {case}: expected {opt_f}, got {got}"
                            );
                            solved_exact += 1;
                        }
                        SolveStatus::Unknown => {
                            if let Some(db) = out.stats.dual_bound {
                                assert!(
                                    db <= opt_f + 1e-6 * (1.0 + opt_f.abs()),
                                    "case {case}: unsound dual bound {db} > opt {opt_f}"
                                );
                            }
                            if let Some(pb) = out.stats.primal_bound {
                                assert!(
                                    pb >= opt_f - 1e-6 * (1.0 + opt_f.abs()),
                                    "case {case}: unsound primal bound {pb} < opt {opt_f}"
                                );
                            }
                        }
                        other => {
                            assert_eq!(
                                other,
                                SolveStatus::Optimal,
                                "case {case}: unsound status {other:?} for opt {opt_f}"
                            );
                        }
                    }
                }
            }
        }
        assert!(
            solved_exact >= 35,
            "expected at least 35/40 exact solves, got {solved_exact}"
        );
    }
}
