use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::probing_sp_engine::{
    LongCliqueCommon, MAX_PROBE_COVER_LEN, MAX_PROBE_SP_LEN, SpProbeEngine, lit_col, lit_is_neg,
    lit_neg, lit_pos,
};
use crate::presolve::state::{PassResult, PresolveState};
use crate::presolve::{BOUND_TOL, FEAS_TOL};
use crate::problem::VarType;

const BASE_SP_WORK: usize = 15_000_000;
const BASE_COVER_WORK: usize = 2_000_000;
const WORK_BONUS_PER_FIXING: usize = 100_000;
const MAX_SP_WORK: usize = 250_000_000;
const MAX_SP_ROUNDS: usize = 24;
const MAX_EMPTY_SP_STREAK: usize = 16;
const MAX_EMPTY_COVER_STREAK: usize = 8;
const MAX_ROW_COEFF_MAG: f64 = 1e12;

pub(super) fn run_set_partitioning_probing(
    st: &mut PresolveState<'_>,
    budget: Budget,
) -> PassResult {
    if st.num_vars() < 2 || st.active_rows.is_empty() {
        return PassResult::Unchanged;
    }
    let Some(mut eng) = SpProbeEngine::build(st, budget) else {
        return PassResult::Unchanged;
    };

    let mut total_fixed = 0usize;
    let mut order: Vec<(u8, usize, usize)> = Vec::with_capacity(eng.disj_clauses.len());
    let mut cands: Vec<u32> = Vec::with_capacity(MAX_PROBE_SP_LEN);
    let mut failed: Vec<u32> = Vec::new();
    let mut to_commit: Vec<u32> = Vec::new();

    for _round in 0..MAX_SP_ROUNDS {
        let sp_limit = work_limit(BASE_SP_WORK, total_fixed);
        if eng.work >= sp_limit || budget.is_time_exceeded() {
            break;
        }
        collect_active_disjunctions(&eng, &mut order);
        if order.is_empty() {
            break;
        }

        let mut round_fixed = 0usize;
        let mut sp_empty_streak = 0usize;
        let mut cover_empty_streak = 0usize;
        let cover_round_limit = eng.work.saturating_add(BASE_COVER_WORK).min(sp_limit);

        for &(tier, _, disj_idx) in &order {
            let is_sp = tier == 0;
            if !is_sp && round_fixed > 0 {
                break;
            }
            let limit = if is_sp {
                work_limit(BASE_SP_WORK, total_fixed)
            } else {
                cover_round_limit
            };
            if eng.work >= limit || budget.is_time_exceeded() {
                if is_sp {
                    break;
                }
                continue;
            }
            if (is_sp && sp_empty_streak >= MAX_EMPTY_SP_STREAK)
                || (!is_sp && cover_empty_streak >= MAX_EMPTY_COVER_STREAK)
            {
                continue;
            }

            let res = probe_one_disjunction(
                st,
                &mut eng,
                disj_idx,
                limit,
                (&mut cands, &mut failed, &mut to_commit),
            );
            match res {
                DisjOutcome::Infeasible => return PassResult::Infeasible,
                DisjOutcome::Fixed(cnt) => {
                    round_fixed += cnt;
                    total_fixed += cnt;
                    if is_sp {
                        sp_empty_streak = 0;
                    } else {
                        cover_empty_streak = 0;
                    }
                }
                DisjOutcome::Empty => {
                    if is_sp {
                        sp_empty_streak += 1;
                    } else {
                        cover_empty_streak += 1;
                    }
                }
                DisjOutcome::Skipped => {}
            }
        }
        if round_fixed == 0 {
            break;
        }
    }

    crate::work::add(eng.build_work.saturating_add(eng.work).max(1) as u64);
    if total_fixed > 0 {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

#[inline]
fn work_limit(base: usize, total_fixed: usize) -> usize {
    base.saturating_add(total_fixed.saturating_mul(WORK_BONUS_PER_FIXING))
        .min(MAX_SP_WORK)
}

fn collect_active_disjunctions(eng: &SpProbeEngine, order: &mut Vec<(u8, usize, usize)>) {
    order.clear();
    for (idx, cl) in eng.disj_clauses.iter().enumerate() {
        let mut has_one = false;
        let mut unfixed_cnt = 0usize;
        for &l in &cl.lits {
            match eng.lit_state(l) {
                1 => {
                    has_one = true;
                    break;
                }
                0 => unfixed_cnt += 1,
                _ => {}
            }
        }
        let max_len = if cl.is_sp {
            MAX_PROBE_SP_LEN
        } else {
            MAX_PROBE_COVER_LEN
        };
        if !has_one && (1..=max_len).contains(&unfixed_cnt) {
            let tier = u8::from(!cl.is_sp);
            order.push((tier, unfixed_cnt, idx));
        }
    }
    order.sort_unstable();
}

enum DisjOutcome {
    Infeasible,
    Fixed(usize),
    Empty,
    Skipped,
}

fn probe_one_disjunction(
    st: &mut PresolveState<'_>,
    eng: &mut SpProbeEngine,
    disj_idx: usize,
    cur_work_limit: usize,
    scratch: (&mut Vec<u32>, &mut Vec<u32>, &mut Vec<u32>),
) -> DisjOutcome {
    let (cands, failed, to_commit) = scratch;
    cands.clear();
    let is_sp = eng.disj_clauses[disj_idx].is_sp;
    for &l in &eng.disj_clauses[disj_idx].lits {
        match eng.lit_state(l) {
            1 => return DisjOutcome::Skipped,
            0 => cands.push(l),
            _ => {}
        }
    }
    if cands.is_empty() {
        return DisjOutcome::Infeasible;
    }
    if cands.len() == 1 {
        let only = cands[0];
        let Ok(committed) = eng.commit_lits(&[only]) else {
            return DisjOutcome::Infeasible;
        };
        return if apply_committed_fixings(st, &committed) {
            DisjOutcome::Fixed(committed.len())
        } else {
            DisjOutcome::Infeasible
        };
    }
    let max_len = if is_sp {
        MAX_PROBE_SP_LEN
    } else {
        MAX_PROBE_COVER_LEN
    };
    if cands.len() > max_len {
        return DisjOutcome::Skipped;
    }

    failed.clear();
    let mut common_lits: Option<Vec<u32>> = None;
    let mut common_long: Option<Vec<LongCliqueCommon>> = None;
    let mut clique_aborted = false;
    let clq_work_cap = (eng.work + 16_000_000).min(cur_work_limit);

    for &lit in cands.iter() {
        let branch_cap = (eng.work + 4_000_000).min(clq_work_cap);
        let had_common = common_lits.is_some();
        let feas =
            eng.probe_branch_and_intersect(lit, branch_cap, &mut common_lits, &mut common_long);
        if !had_common && let Some(ref mut cur) = common_lits {
            cur.retain(|&u| !cands.iter().any(|&c| lit_col(c) == lit_col(u)));
        }
        if !feas {
            failed.push(lit ^ 1);
        }
        if eng.work >= clq_work_cap {
            clique_aborted = true;
            break;
        }
        if failed.is_empty()
            && common_lits.as_ref().is_some_and(Vec::is_empty)
            && common_long.as_ref().is_some_and(Vec::is_empty)
            && cands.len() > 16
        {
            clique_aborted = true;
            break;
        }
    }

    if !clique_aborted && common_lits.is_none() {
        return DisjOutcome::Infeasible;
    }

    to_commit.clear();
    to_commit.extend_from_slice(failed);
    if !clique_aborted {
        if let Some(ref cur_common) = common_lits {
            for &u in cur_common {
                if eng.lit_state(u) == 0 {
                    to_commit.push(u);
                }
            }
        }
        if let Some(ref cur_long) = common_long {
            for entry in cur_long {
                for &w in &eng.card_cons[entry.cid as usize].lits {
                    if eng.lit_state(w) == 0 && !entry.activated.contains(&w) {
                        to_commit.push(w ^ 1);
                    }
                }
            }
        }
    }

    if to_commit.is_empty() {
        return DisjOutcome::Empty;
    }
    let Ok(committed) = eng.commit_lits(to_commit) else {
        return DisjOutcome::Infeasible;
    };
    if !apply_committed_fixings(st, &committed) {
        return DisjOutcome::Infeasible;
    }
    DisjOutcome::Fixed(committed.len())
}

fn apply_committed_fixings(st: &mut PresolveState<'_>, lits: &[u32]) -> bool {
    for &lit in lits {
        let col = lit_col(lit);
        if col >= st.num_vars() || st.substituted[col] {
            continue;
        }
        let (nl, nu) = if lit_is_neg(lit) {
            (st.lb[col], st.ub[col].min(0.0))
        } else {
            (st.lb[col].max(1.0), st.ub[col])
        };
        if nl > nu + BOUND_TOL {
            return false;
        }
        if (nl - st.lb[col]).abs() > BOUND_TOL || (nu - st.ub[col]).abs() > BOUND_TOL {
            if let Some(dbg) = st.debug_sol.as_ref() {
                dbg.check_var_bound(ColIdx(col as u32), nl, nu, "presolve_sp_probe");
            }
            st.lb[col] = nl;
            st.ub[col] = nu;
            st.stats.bounds_tightened += 1;
            st.stats.probing_fixings += 1;
        }
    }
    true
}

#[inline]
pub(super) fn is_unfixed_bin01_int(st: &PresolveState<'_>, j: usize) -> bool {
    !st.substituted[j]
        && !st.is_fixed(j)
        && matches!(st.var_types[j], VarType::Binary | VarType::Integer)
        && st.lb[j].abs() <= BOUND_TOL
        && (st.ub[j] - 1.0).abs() <= BOUND_TOL
}

pub(super) fn normalized_le_stats(
    unfixed: &[(usize, f64)],
    sign: f64,
    raw_rhs: f64,
    fixed_scale: f64,
) -> Option<(f64, f64, f64, f64)> {
    let mut rhs = raw_rhs;
    let mut sum_w = 0.0_f64;
    let mut min_w = f64::INFINITY;
    let mut max_w = 0.0_f64;
    for &(_, a_raw) in unfixed {
        let a = sign * a_raw;
        let w = a.abs();
        sum_w += w;
        min_w = min_w.min(w);
        max_w = max_w.max(w);
        if a < 0.0 {
            rhs += w;
        }
    }
    if !rhs.is_finite() || min_w <= 1e-12 || max_w > MAX_ROW_COEFF_MAG {
        return None;
    }
    let tol = FEAS_TOL * (1.0 + fixed_scale + sum_w + rhs.abs());
    (sum_w > rhs + tol).then_some((rhs, tol, min_w, max_w))
}

pub(super) fn merge_row_terms(
    st: &PresolveState<'_>,
    row: usize,
    out: &mut Vec<(usize, f64)>,
) -> bool {
    out.clear();
    let mut prev_c = 0usize;
    let mut strictly_sorted = true;
    for (&c, &a) in st.row_cols[row].iter().zip(st.row_vals[row].iter()) {
        if a == 0.0 {
            continue;
        }
        if st.substituted[c] || !a.is_finite() {
            return false;
        }
        if !out.is_empty() && c <= prev_c {
            strictly_sorted = false;
        }
        prev_c = c;
        out.push((c, a));
    }
    if out.len() < 2 {
        return false;
    }
    if strictly_sorted {
        return true;
    }
    out.sort_unstable_by_key(|&(c, _)| c);
    let mut w = 0usize;
    for idx in 0..out.len() {
        let (c, a) = out[idx];
        if w > 0 && out[w - 1].0 == c {
            out[w - 1].1 += a;
            if out[w - 1].1 == 0.0 {
                w -= 1;
            }
        } else {
            out[w] = (c, a);
            w += 1;
        }
    }
    out.truncate(w);
    out.len() >= 2
}

pub(super) fn relax_row_to_bins(
    st: &PresolveState<'_>,
    row_terms: &[(usize, f64)],
    sign: f64,
    bin_out: &mut Vec<(usize, f64)>,
) -> Option<(f64, f64)> {
    bin_out.clear();
    let mut shift = 0.0_f64;
    let mut scale = 0.0_f64;
    for &(c, a) in row_terms {
        if is_unfixed_bin01_int(st, c) {
            bin_out.push((c, a));
            continue;
        }
        if st.lb[c].is_nan() || st.ub[c].is_nan() {
            return None;
        }
        let bnd = if sign * a > 0.0 {
            st.lb[c].min(st.ub[c])
        } else {
            st.lb[c].max(st.ub[c])
        };
        if !bnd.is_finite() {
            return None;
        }
        let t = a * bnd;
        if !t.is_finite() || t.abs() > MAX_ROW_COEFF_MAG || a.abs() > MAX_ROW_COEFF_MAG {
            return None;
        }
        shift += t;
        scale += t.abs() + a.abs();
    }
    (bin_out.len() >= 2).then_some((shift, scale))
}

fn is_cover_side(bin_buf: &[(usize, f64)], sign: f64, raw_rhs: f64, scale: f64) -> bool {
    if !(2..=MAX_PROBE_COVER_LEN).contains(&bin_buf.len()) {
        return false;
    }
    let Some((rhs, tol, min_w, max_w)) = normalized_le_stats(bin_buf, sign, raw_rhs, scale) else {
        return false;
    };
    let cap_f = ((rhs + tol) / min_w).floor();
    (max_w - min_w) <= 1e-8 * max_w && cap_f >= 1.0 && (cap_f as usize) == bin_buf.len() - 1
}

pub(super) fn has_small_cover_row(
    st: &PresolveState<'_>,
    row: usize,
    row_buf: &mut Vec<(usize, f64)>,
    bin_buf: &mut Vec<(usize, f64)>,
) -> bool {
    let has_rhs = st.row_rhs[row].is_finite();
    let has_lhs = st.row_lhs[row].is_finite();
    if (!has_rhs && !has_lhs) || !merge_row_terms(st, row, row_buf) {
        return false;
    }
    if has_rhs
        && let Some((shift, scale)) = relax_row_to_bins(st, row_buf, 1.0, bin_buf)
        && is_cover_side(bin_buf, 1.0, st.row_rhs[row] - shift, scale)
    {
        return true;
    }
    if has_lhs
        && let Some((shift, scale)) = relax_row_to_bins(st, row_buf, -1.0, bin_buf)
        && is_cover_side(bin_buf, -1.0, -(st.row_lhs[row] - shift), scale)
    {
        return true;
    }
    false
}

pub(super) fn extract_sp_eq_lits(
    st: &PresolveState<'_>,
    row: usize,
    row_buf: &mut Vec<(usize, f64)>,
    bin_buf: &mut Vec<(usize, f64)>,
) -> Option<Vec<u32>> {
    if !merge_row_terms(st, row, row_buf) {
        return None;
    }
    bin_buf.clear();
    let mut shift = 0.0_f64;
    let mut fixed_scale = 0.0_f64;
    let mut fixed_unc = 0.0_f64;
    for &(c, a) in row_buf.iter() {
        if st.is_fixed(c) {
            let fv = st.fixed_val(c);
            let t = a * fv;
            if !t.is_finite() {
                return None;
            }
            let half_span = (st.ub[c] - fv).abs().max((st.lb[c] - fv).abs());
            shift += t;
            fixed_scale += t.abs() + a.abs();
            fixed_unc += a.abs() * half_span;
            continue;
        }
        if !is_unfixed_bin01_int(st, c) {
            return None;
        }
        bin_buf.push((c, a));
    }
    if bin_buf.len() < 2 {
        return None;
    }
    let eff_rhs = st.row_rhs[row] - shift;
    let row_span = (st.row_rhs[row] - st.row_lhs[row]).abs();
    let scale = bin_buf[0].1.abs();
    if !eff_rhs.is_finite()
        || !row_span.is_finite()
        || !fixed_unc.is_finite()
        || scale < 1e-9
        || !scale.is_finite()
        || scale > MAX_ROW_COEFF_MAG
    {
        return None;
    }
    let coeff_tol = 1e-8 * scale;
    let mut lits = Vec::with_capacity(bin_buf.len());
    let mut norm_rhs = eff_rhs;
    for &(c, a) in bin_buf.iter() {
        if (a.abs() - scale).abs() > coeff_tol {
            return None;
        }
        if a > 0.0 {
            lits.push(lit_pos(c));
        } else {
            norm_rhs += a.abs();
            lits.push(lit_neg(c));
        }
    }
    let fp_tol = 1e-8 * (scale + fixed_scale + eff_rhs.abs().max(norm_rhs.abs()));
    let coeff_unc = (bin_buf.len() as f64) * coeff_tol;
    let rhs_tol = fp_tol + fixed_unc + row_span + coeff_unc;
    if !rhs_tol.is_finite() || rhs_tol >= 1e-4 * scale {
        return None;
    }
    if (norm_rhs - scale).abs() <= rhs_tol {
        Some(lits)
    } else if (norm_rhs - (lits.len() as f64 - 1.0) * scale).abs() <= rhs_tol {
        for l in &mut lits {
            *l ^= 1;
        }
        Some(lits)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paranoia::DebugSolution;
    use crate::presolve::{PresolveStatus, presolve_mip};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, Variable};
    use crate::solve::{SolveConfig, solve_mip};
    use crate::stats::SolveStatus;

    fn bin_var(name: &str, obj: f64) -> Variable {
        Variable {
            name: name.into(),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj,
        }
    }

    fn row(name: &str, sense: RowSense, lhs: f64, rhs: f64, terms: &[(u32, f64)]) -> ConstraintRow {
        ConstraintRow {
            name: name.into(),
            sense,
            lhs,
            rhs,
            cols: terms.iter().map(|&(c, _)| ColIdx(c)).collect(),
            vals: terms.iter().map(|&(_, v)| v).collect(),
        }
    }

    #[test]
    fn sp_disjunctive_probing_fixes_global_intersection_and_failed_branch() {
        let vars = vec![
            bin_var("x0", 1.0),
            bin_var("x1", 2.0),
            bin_var("x2", 3.0),
            bin_var("y0", 0.0),
            bin_var("y1", 0.0),
            bin_var("z", -10.0),
        ];
        let rows = vec![
            row(
                "sp",
                RowSense::Eq,
                1.0,
                1.0,
                &[(0, 1.0), (1, 1.0), (2, 1.0)],
            ),
            row(
                "x0_y0",
                RowSense::Le,
                f64::NEG_INFINITY,
                0.0,
                &[(0, 1.0), (3, -1.0)],
            ),
            row(
                "x0_y1",
                RowSense::Le,
                f64::NEG_INFINITY,
                0.0,
                &[(0, 1.0), (4, -1.0)],
            ),
            row(
                "y_clq",
                RowSense::Le,
                f64::NEG_INFINITY,
                1.0,
                &[(3, 1.0), (4, 1.0)],
            ),
            row(
                "x1_z",
                RowSense::Le,
                f64::NEG_INFINITY,
                1.0,
                &[(1, 1.0), (5, 1.0)],
            ),
            row(
                "x2_z",
                RowSense::Le,
                f64::NEG_INFINITY,
                1.0,
                &[(2, 1.0), (5, 1.0)],
            ),
        ];
        let prob = MipProblem::new(
            "sp_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let dbg = DebugSolution::new(vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0], 1e-6);

        let Ok(mut st) = PresolveState::init(&prob, Some(&dbg)) else {
            return;
        };
        let res = run_set_partitioning_probing(&mut st, Budget::unbounded());
        assert_eq!(res, PassResult::Changed);
        assert!(st.ub[0] <= BOUND_TOL, "x0 should be fixed to 0");
        assert!(st.ub[5] <= BOUND_TOL, "z should be fixed to 0");

        let out = solve_mip(&prob, &SolveConfig::default());
        assert_eq!(out.stats.status, SolveStatus::Optimal);
        assert!(
            out.stats
                .primal_bound
                .is_some_and(|v| (v - 2.0).abs() <= 1e-6)
        );
    }

    #[test]
    fn implicit_long_clique_above_512_proves_intersection_without_pairwise_expansion() {
        let n = 600usize;
        let vars: Vec<Variable> = (0..n)
            .map(|i| bin_var(&format!("c{i}"), if i < 3 { (i + 1) as f64 } else { -1.0 }))
            .collect();
        let long_terms: Vec<(u32, f64)> = (0..n).map(|i| (i as u32, 1.0)).collect();
        let rows = vec![
            row(
                "sp",
                RowSense::Eq,
                1.0,
                1.0,
                &[(0, 1.0), (1, 1.0), (2, 1.0)],
            ),
            row(
                "long_clq",
                RowSense::Le,
                f64::NEG_INFINITY,
                1.0,
                &long_terms,
            ),
        ];
        let prob = MipProblem::new(
            "long_clq_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let mut sol = vec![0.0; n];
        sol[0] = 1.0;
        let dbg = DebugSolution::new(sol, 1e-6);

        let Ok(mut st) = PresolveState::init(&prob, Some(&dbg)) else {
            return;
        };
        let res = run_set_partitioning_probing(&mut st, Budget::unbounded());
        assert_eq!(res, PassResult::Changed);
        for (j, &ub) in st.ub.iter().enumerate().take(n).skip(3) {
            assert!(
                ub <= BOUND_TOL,
                "long-clique member c{j} should be fixed to 0"
            );
        }
        let pre = presolve_mip(&prob, Some(&dbg));
        assert_eq!(pre.status, PresolveStatus::Solved);
        assert!(
            pre.fixed_solution
                .as_ref()
                .is_some_and(|s| (s[0] - 1.0).abs() <= 1e-9)
        );
    }

    #[test]
    fn mixed_row_relaxation_and_covering_disjunction_proves_fixings_soundly() {
        let vars = vec![
            bin_var("x0", 1.0),
            bin_var("x1", 2.0),
            bin_var("x2", 3.0),
            bin_var("z", -10.0),
            Variable {
                name: "s".into(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 10.0,
                obj: 0.0,
            },
        ];
        let rows = vec![
            row(
                "cov",
                RowSense::Ge,
                1.0,
                f64::INFINITY,
                &[(0, 1.0), (1, 1.0), (2, 1.0), (4, -1.0)],
            ),
            row(
                "p0",
                RowSense::Le,
                f64::NEG_INFINITY,
                1.0,
                &[(0, 1.0), (3, 1.0), (4, 1.0)],
            ),
            row(
                "p1",
                RowSense::Le,
                f64::NEG_INFINITY,
                1.0,
                &[(1, 1.0), (3, 1.0), (4, 1.0)],
            ),
            row(
                "p2",
                RowSense::Le,
                f64::NEG_INFINITY,
                1.0,
                &[(2, 1.0), (3, 1.0), (4, 1.0)],
            ),
        ];
        let prob = MipProblem::new(
            "mixed_cov".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let dbg = DebugSolution::new(vec![1.0, 0.0, 0.0, 0.0, 0.0], 1e-6);
        let Ok(mut st) = PresolveState::init(&prob, Some(&dbg)) else {
            return;
        };
        let res = run_set_partitioning_probing(&mut st, Budget::unbounded());
        assert_eq!(res, PassResult::Changed);
        assert!(st.ub[3] <= BOUND_TOL, "z should be fixed to 0");
        let out = solve_mip(&prob, &SolveConfig::default());
        assert_eq!(out.stats.status, SolveStatus::Optimal);
        assert!(
            out.stats
                .primal_bound
                .is_some_and(|v| (v - 1.0).abs() <= 1e-6)
        );
    }

    #[test]
    fn sp_probing_is_bit_exact_deterministic_and_respects_budget_bailout() {
        let vars: Vec<Variable> = (0..8)
            .map(|i| bin_var(&format!("x{i}"), f64::from(i + 1)))
            .collect();
        let rows = vec![
            row(
                "sp0",
                RowSense::Eq,
                1.0,
                1.0,
                &[(0, 1.0), (1, 1.0), (2, 1.0)],
            ),
            row(
                "sp1",
                RowSense::Eq,
                1.0,
                1.0,
                &[(3, 1.0), (4, 1.0), (5, 1.0)],
            ),
            row(
                "imp0",
                RowSense::Le,
                f64::NEG_INFINITY,
                1.0,
                &[(0, 1.0), (6, 1.0)],
            ),
            row(
                "imp1",
                RowSense::Le,
                f64::NEG_INFINITY,
                1.0,
                &[(1, 1.0), (6, 1.0)],
            ),
            row(
                "imp2",
                RowSense::Le,
                f64::NEG_INFINITY,
                1.0,
                &[(2, 1.0), (6, 1.0)],
            ),
            row(
                "w",
                RowSense::Le,
                f64::NEG_INFINITY,
                3.0,
                &[(3, 2.0), (4, 2.0), (7, 2.0)],
            ),
        ];
        let prob = MipProblem::new(
            "det".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );

        let Ok(mut st1) = PresolveState::init(&prob, None) else {
            return;
        };
        let Ok(mut st2) = PresolveState::init(&prob, None) else {
            return;
        };
        let r1 = run_set_partitioning_probing(&mut st1, Budget::unbounded());
        let r2 = run_set_partitioning_probing(&mut st2, Budget::unbounded());
        assert_eq!(r1, PassResult::Changed);
        assert_eq!(r1, r2);
        assert_eq!(st1.lb, st2.lb);
        assert_eq!(st1.ub, st2.ub);
        assert_eq!(st1.stats.probing_fixings, st2.stats.probing_fixings);

        let Ok(mut st3) = PresolveState::init(&prob, None) else {
            return;
        };
        let expired = Budget::wall_clock(0.0);
        let r3 = run_set_partitioning_probing(&mut st3, expired);
        assert_eq!(r3, PassResult::Unchanged);
        assert_eq!(st3.stats.probing_fixings, 0);
    }

    #[test]
    fn extract_sp_eq_lits_rejects_large_fixed_scale_and_interval_uncertainty() {
        let vars = vec![
            Variable {
                name: "x_near_fix".into(),
                var_type: VarType::Continuous,
                lb: 1.0 - 4e-10,
                ub: 1.0 + 4e-10,
                obj: 0.0,
            },
            Variable {
                name: "x_exact_fix".into(),
                var_type: VarType::Continuous,
                lb: 1.0,
                ub: 1.0,
                obj: 0.0,
            },
            bin_var("b0", 0.0),
            bin_var("b1", 0.0),
            bin_var("b2", 0.0),
        ];
        let rows = vec![
            row(
                "near_fix_big_coeff",
                RowSense::Eq,
                4e9,
                4e9,
                &[(0, 4e9), (2, 1.0), (3, 1.0), (4, 1.0)],
            ),
            row(
                "exact_fix_big_coeff_mismatch_rhs",
                RowSense::Eq,
                4e9,
                4e9,
                &[(1, 4e9), (2, 1.0), (3, 1.0), (4, 1.0)],
            ),
            row(
                "exact_fix_big_coeff_mismatched_bin_coeffs",
                RowSense::Eq,
                4e9 + 1.0,
                4e9 + 1.0,
                &[(1, 4e9), (2, 1.0), (3, 2.0), (4, 1.0)],
            ),
            row(
                "near_fix_moderate_coeff_interval_unc",
                RowSense::Eq,
                2e5 + 1.0,
                2e5 + 1.0,
                &[(0, 2e5), (2, 1.0), (3, 1.0), (4, 1.0)],
            ),
            row(
                "clean_fixed_sp",
                RowSense::Eq,
                2.0,
                2.0,
                &[(1, 1.0), (2, 1.0), (3, 1.0), (4, 1.0)],
            ),
        ];
        let prob = MipProblem::new(
            "sp_tol_guard".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let Ok(st) = PresolveState::init(&prob, None) else {
            return;
        };
        let mut row_buf = Vec::new();
        let mut bin_buf = Vec::new();
        for r in 0..4 {
            assert!(
                extract_sp_eq_lits(&st, r, &mut row_buf, &mut bin_buf).is_none(),
                "row {r} must be rejected due to large fixed scale or interval uncertainty"
            );
        }
        let clean = extract_sp_eq_lits(&st, 4, &mut row_buf, &mut bin_buf);
        assert_eq!(clean, Some(vec![lit_pos(2), lit_pos(3), lit_pos(4)]));

        assert!(merge_row_terms(&st, 0, &mut row_buf));
        let relaxed_le = relax_row_to_bins(&st, &row_buf, 1.0, &mut bin_buf);
        assert!(relaxed_le.is_some());
        if let Some((shift, _)) = relaxed_le {
            let expected = 4e9 * (1.0 - 4e-10);
            assert!(
                (shift - expected).abs() <= 1e-6,
                "relax_row_to_bins must use lower bound {expected}, got {shift}"
            );
        }
    }
}
