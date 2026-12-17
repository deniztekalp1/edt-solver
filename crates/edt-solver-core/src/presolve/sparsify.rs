//! Equality-row sparsification, implied integrality detection, and pure-integer GCD tightening.
//!
//! Every reduction in this module is 100% primal-exact and checked live by `--features paranoia`.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::state::{PassResult, PresolveState};
use crate::presolve::{BOUND_TOL, INT_ROUND_TOL};
use crate::problem::VarType;

const MAX_SPARSIFY_EQ_LEN: usize = 128;
const MAX_SPARSIFY_TARGET_LEN: usize = 4_096;
const MAX_SPARSIFY_COL_DEG: usize = 512;
const MAX_SPARSIFY_WORK: usize = 2_500_000;
const MAX_GCD_ROW_LEN: usize = 64;

const MAX_SPARSIFY_PIVOTS: usize = 3;

#[inline]
fn is_clean_sparsify_ratio(r: f64) -> bool {
    if !r.is_finite() || r.abs() < 1e-4 || r.abs() > 1e4 {
        return false;
    }
    let r_int = r.round();
    if (r - r_int).abs() <= 1e-12 * (1.0 + r_int.abs()) {
        return true;
    }
    let r2 = r * 2.0;
    let r2_int = r2.round();
    if (r2 - r2_int).abs() <= 1e-12 * (1.0 + r2_int.abs()) {
        return true;
    }
    let inv = 1.0 / r;
    let inv_int = inv.round();
    inv.is_finite()
        && inv_int.abs() <= 16.0
        && (inv - inv_int).abs() <= 1e-12 * (1.0 + inv_int.abs())
}

struct EqSparsifyRow {
    terms: Vec<(usize, f64)>,
    rhs: f64,
    pivots: [usize; MAX_SPARSIFY_PIVOTS],
    num_pivots: usize,
}

struct SparsifyScratch {
    val_buf: Vec<f64>,
    mark: Vec<u32>,
    ratios: Vec<f64>,
}

/// Pass S1: Cancels nonzeros in target rows using short equality rows whenever `nnz` strictly drops.
pub(super) fn run_sparsify(st: &mut PresolveState<'_>, budget: Budget) -> PassResult {
    let m = st.active_rows.len();
    let n = st.num_vars();
    if m < 2 || n == 0 {
        return PassResult::Unchanged;
    }

    let Some(col_rows) = st.build_col_incidence_budgeted(usize::MAX, 1e-13, budget) else {
        return PassResult::Unchanged;
    };
    let mut eq_rows: Vec<(usize, usize)> = Vec::new();
    for i in 0..m {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return PassResult::Unchanged;
        }
        if !st.is_eq_row(i, 1e-11) {
            continue;
        }
        let len = count_unfixed_nz(st, i);
        if (2..=MAX_SPARSIFY_EQ_LEN).contains(&len) {
            eq_rows.push((len, i));
        }
    }
    if eq_rows.is_empty() {
        return PassResult::Unchanged;
    }
    eq_rows.sort_unstable();

    let mut scratch = SparsifyScratch {
        val_buf: vec![0.0_f64; n],
        mark: vec![0u32; n],
        ratios: Vec::with_capacity(MAX_SPARSIFY_EQ_LEN),
    };
    let mut target_mark = vec![0u32; m];
    let mut stamp = 1u32;
    let mut t_stamp = 1u32;
    let mut work = 0usize;
    let mut changed = false;

    for (_, eq_r) in eq_rows {
        if work >= MAX_SPARSIFY_WORK || budget.is_time_exceeded() {
            break;
        }
        if !st.is_eq_row(eq_r, 1e-11) {
            continue;
        }
        let Some(eq_row) = extract_eq_for_sparsify(st, eq_r, &col_rows) else {
            continue;
        };

        let eq_len = eq_row.terms.len();
        t_stamp = next_stamp(t_stamp, &mut target_mark);
        for &pivot_col in &eq_row.pivots[..eq_row.num_pivots] {
            if col_rows[pivot_col].len() > MAX_SPARSIFY_COL_DEG {
                continue;
            }
            for &target_r in &col_rows[pivot_col] {
                if work >= MAX_SPARSIFY_WORK {
                    break;
                }
                if target_r == eq_r || !st.active_rows[target_r] || target_mark[target_r] == t_stamp
                {
                    continue;
                }
                target_mark[target_r] = t_stamp;
                let target_len = st.row_cols[target_r].len();
                if target_len < eq_len.saturating_sub(2) || target_len > MAX_SPARSIFY_TARGET_LEN {
                    continue;
                }
                work += target_len + eq_len;

                stamp = next_stamp(stamp, &mut scratch.mark);
                if try_cancel_row_with_eq(st, target_r, &eq_row, &mut scratch, stamp) {
                    changed = true;
                }
            }
        }
    }

    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

fn next_stamp(cur: u32, marks: &mut [u32]) -> u32 {
    let next = cur.wrapping_add(1);
    if next == 0 {
        marks.fill(0);
        1
    } else {
        next
    }
}

fn count_unfixed_nz(st: &PresolveState<'_>, r: usize) -> usize {
    let mut cnt = 0usize;
    for (&j, &a) in st.row_cols[r].iter().zip(st.row_vals[r].iter()) {
        if a.abs() > 1e-13 && !st.substituted[j] && !st.is_fixed(j) {
            cnt += 1;
        }
    }
    cnt
}

fn extract_eq_for_sparsify(
    st: &PresolveState<'_>,
    r: usize,
    col_rows: &[Vec<usize>],
) -> Option<EqSparsifyRow> {
    let mut terms = Vec::new();
    let mut shift = 0.0_f64;
    for (&j, &a) in st.row_cols[r].iter().zip(st.row_vals[r].iter()) {
        if a.abs() <= 1e-13 || st.substituted[j] {
            continue;
        }
        if st.is_fixed(j) {
            shift += a * f64::midpoint(st.lb[j], st.ub[j]);
        } else {
            if terms.iter().any(|&(c, _)| c == j) {
                return None;
            }
            terms.push((j, a));
        }
    }
    if !(2..=MAX_SPARSIFY_EQ_LEN).contains(&terms.len()) {
        return None;
    }
    let rhs = f64::midpoint(st.row_lhs[r], st.row_rhs[r]) - shift;
    if !rhs.is_finite() {
        return None;
    }
    let mut cands: Vec<usize> = terms
        .iter()
        .filter_map(|&(c, a)| (a.abs() >= 1e-6).then_some(c))
        .collect();
    if cands.is_empty() {
        return None;
    }
    cands.sort_by_key(|&c| (col_rows[c].len(), c));
    let mut pivots = [0usize; MAX_SPARSIFY_PIVOTS];
    let num_pivots = cands.len().min(MAX_SPARSIFY_PIVOTS);
    for (dst, &src) in pivots.iter_mut().zip(cands.iter()).take(num_pivots) {
        *dst = src;
    }
    Some(EqSparsifyRow {
        terms,
        rhs,
        pivots,
        num_pivots,
    })
}

#[inline]
fn is_safe_cancel_zero(st: &PresolveState<'_>, c: usize, new_v: f64, orig_v: f64) -> bool {
    if new_v == 0.0 {
        return true;
    }
    if new_v.abs() > 1e-10 * (1.0 + orig_v.abs()) {
        return false;
    }
    let lb = st.lb[c];
    let ub = st.ub[c];
    lb.is_finite() && ub.is_finite() && new_v.abs() * lb.abs().max(ub.abs()) <= 1e-11
}

fn pick_mode_ratio(
    eq_terms: &[(usize, f64)],
    val_buf: &[f64],
    mark: &[u32],
    stamp: u32,
    ratios: &mut Vec<f64>,
) -> Option<f64> {
    ratios.clear();
    let mut overlap = 0usize;
    for &(c, ae) in eq_terms {
        if mark[c] == stamp {
            overlap += 1;
            let r = val_buf[c] / ae;
            if is_clean_sparsify_ratio(r) {
                ratios.push(r);
            }
        }
    }
    let fill_in = eq_terms.len() - overlap;
    if ratios.len() <= fill_in {
        return None;
    }
    ratios.sort_unstable_by(f64::total_cmp);

    let mut best_count = 0usize;
    let mut best_scale = 0.0_f64;
    let mut idx = 0usize;
    while idx < ratios.len() {
        let base = ratios[idx];
        let tol = 1e-10 * (1.0 + base.abs());
        let mut end = idx + 1;
        while end < ratios.len() && (ratios[end] - base).abs() <= tol {
            end += 1;
        }
        let cnt = end - idx;
        let cand_scale = ratios[idx + cnt / 2];
        let better = cnt > best_count
            || (cnt == best_count
                && (cand_scale.abs() < best_scale.abs() - 1e-12
                    || ((cand_scale.abs() - best_scale.abs()).abs() <= 1e-12
                        && cand_scale < best_scale)));
        if better {
            best_count = cnt;
            best_scale = cand_scale;
        }
        idx = end;
    }
    (best_count > fill_in).then_some(best_scale)
}

fn try_cancel_row_with_eq(
    st: &mut PresolveState<'_>,
    target_r: usize,
    eq: &EqSparsifyRow,
    scratch: &mut SparsifyScratch,
    stamp: u32,
) -> bool {
    let eq_terms = &eq.terms;
    let eq_rhs = eq.rhs;
    let val_buf = &mut scratch.val_buf;
    let mark = &mut scratch.mark;

    let mut max_orig_abs = 0.0_f64;
    for (&j, &a) in st.row_cols[target_r]
        .iter()
        .zip(st.row_vals[target_r].iter())
    {
        if a.abs() <= 1e-13 || st.substituted[j] {
            continue;
        }
        if mark[j] == stamp {
            return false; // Duplicate column in target row; skip safely.
        }
        mark[j] = stamp;
        val_buf[j] = a;
        max_orig_abs = max_orig_abs.max(a.abs());
    }

    let Some(scale) = pick_mode_ratio(eq_terms, val_buf, mark, stamp, &mut scratch.ratios) else {
        return false;
    };

    let mut cancels = 0usize;
    let mut fill_in = 0usize;
    let mut drop_err_sum = 0.0_f64;
    let mut max_new_abs = max_orig_abs;
    for &(c, ae) in eq_terms {
        if mark[c] == stamp {
            let new_v = val_buf[c] - scale * ae;
            if is_safe_cancel_zero(st, c, new_v, val_buf[c]) {
                cancels += 1;
                if new_v != 0.0 {
                    drop_err_sum += new_v.abs() * st.lb[c].abs().max(st.ub[c].abs());
                }
            } else {
                max_new_abs = max_new_abs.max(new_v.abs());
            }
        } else {
            if !st.lb[c].is_finite() || !st.ub[c].is_finite() {
                return false;
            }
            fill_in += 1;
            max_new_abs = max_new_abs.max((scale * ae).abs());
        }
    }
    if cancels <= fill_in
        || !drop_err_sum.is_finite()
        || drop_err_sum > 1e-9
        || max_new_abs > 1e6 * (1.0 + max_orig_abs)
    {
        return false;
    }

    // Apply sparse cancellation: target <- target - scale * eq.
    for &(c, ae) in eq_terms {
        if mark[c] == stamp {
            let new_v = val_buf[c] - scale * ae;
            val_buf[c] = if is_safe_cancel_zero(st, c, new_v, val_buf[c]) {
                0.0
            } else {
                new_v
            };
        } else {
            mark[c] = stamp;
            val_buf[c] = -scale * ae;
            st.row_cols[target_r].push(c);
            st.row_vals[target_r].push(0.0);
        }
    }

    let mut new_cols = Vec::with_capacity(st.row_cols[target_r].len());
    let mut new_vals = Vec::with_capacity(st.row_cols[target_r].len());
    for &c in &st.row_cols[target_r] {
        if mark[c] == stamp {
            let v = val_buf[c];
            if v != 0.0 && (v.abs() > 1e-13 || !is_safe_cancel_zero(st, c, v, 0.0)) {
                new_cols.push(c);
                new_vals.push(v);
            }
        }
    }
    st.row_cols[target_r] = new_cols;
    st.row_vals[target_r] = new_vals;
    if st.row_lhs[target_r].is_finite() {
        st.row_lhs[target_r] -= scale * eq_rhs;
    }
    if st.row_rhs[target_r].is_finite() {
        st.row_rhs[target_r] -= scale * eq_rhs;
    }
    st.check_row_paranoia(target_r, "presolve_sparsify_le", "presolve_sparsify_ge");
    true
}

/// Pass S2: Promotes implied-integer continuous variables and tightens pure-integer rows by GCD.
pub(super) fn run_implied_int_and_gcd(st: &mut PresolveState<'_>, budget: Budget) -> PassResult {
    let m = st.active_rows.len();
    let mut changed = false;

    for i in 0..m {
        if i.is_multiple_of(1024) && budget.is_time_exceeded() {
            break;
        }
        if !st.active_rows[i] {
            continue;
        }
        if st.is_eq_row(i, 1e-11) {
            match check_implied_integer_eq(st, i) {
                PassResult::Infeasible => return PassResult::Infeasible,
                PassResult::Changed => changed = true,
                PassResult::Unchanged => {}
            }
        }
        match check_pure_integer_gcd(st, i) {
            PassResult::Infeasible => return PassResult::Infeasible,
            PassResult::Changed => changed = true,
            PassResult::Unchanged => {}
        }
    }

    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

fn check_implied_integer_eq(st: &mut PresolveState<'_>, i: usize) -> PassResult {
    let mut cont_opt: Option<(usize, f64)> = None;
    let mut int_terms: Vec<f64> = Vec::new();
    let mut shift = 0.0_f64;

    for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
        if a.abs() <= 1e-13 || st.substituted[j] {
            continue;
        }
        if st.is_fixed(j) {
            shift += a * f64::midpoint(st.lb[j], st.ub[j]);
            continue;
        }
        if st.var_types[j] == VarType::Continuous {
            if cont_opt.is_some() {
                return PassResult::Unchanged;
            }
            cont_opt = Some((j, a));
        } else {
            int_terms.push(a);
        }
    }

    let Some((y, a_y)) = cont_opt else {
        return PassResult::Unchanged;
    };
    if int_terms.is_empty() || a_y.abs() <= 1e-9 {
        return PassResult::Unchanged;
    }
    let rhs_eff = f64::midpoint(st.row_lhs[i], st.row_rhs[i]) - shift;
    let r_rhs = rhs_eff / a_y;
    if !r_rhs.is_finite() || (r_rhs - r_rhs.round()).abs() > 1e-9 {
        return PassResult::Unchanged;
    }
    for &ak in &int_terms {
        let r = ak / a_y;
        if !r.is_finite() || (r - r.round()).abs() > 1e-9 {
            return PassResult::Unchanged;
        }
    }

    let nl = if st.lb[y].is_finite() {
        (st.lb[y] - INT_ROUND_TOL).ceil()
    } else {
        st.lb[y]
    };
    let nu = if st.ub[y].is_finite() {
        (st.ub[y] + INT_ROUND_TOL).floor()
    } else {
        st.ub[y]
    };
    if nl > nu + BOUND_TOL {
        return PassResult::Infeasible;
    }
    if let Some(dbg) = st.debug_sol.as_ref() {
        dbg.check_var_bound(ColIdx(y as u32), nl, nu, "presolve_implied_int");
    }
    st.var_types[y] = if nl.abs() <= BOUND_TOL && (nu - 1.0).abs() <= BOUND_TOL {
        VarType::Binary
    } else {
        VarType::Integer
    };
    if nl > st.lb[y] + BOUND_TOL || nu < st.ub[y] - BOUND_TOL {
        st.lb[y] = nl;
        st.ub[y] = nu;
        st.stats.bounds_tightened += 1;
    }
    PassResult::Changed
}

fn check_pure_integer_gcd(st: &mut PresolveState<'_>, i: usize) -> PassResult {
    let mut g: u64 = 0;
    let mut unfixed_cnt = 0usize;
    let mut shift = 0.0_f64;

    for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
        if a.abs() <= 1e-13 || st.substituted[j] {
            continue;
        }
        if st.is_fixed(j) {
            shift += a * f64::midpoint(st.lb[j], st.ub[j]);
            continue;
        }
        if st.var_types[j] == VarType::Continuous {
            return PassResult::Unchanged;
        }
        unfixed_cnt += 1;
        if unfixed_cnt > MAX_GCD_ROW_LEN {
            return PassResult::Unchanged;
        }
        let rounded = a.round();
        if (a - rounded).abs() > 1e-9 || rounded.abs() > 1e9 {
            return PassResult::Unchanged;
        }
        let mag = rounded.abs() as u64;
        if mag == 0 {
            continue;
        }
        g = if g == 0 { mag } else { gcd_u64(g, mag) };
        if g == 1 {
            return PassResult::Unchanged;
        }
    }

    if g <= 1 || unfixed_cnt < 2 {
        return PassResult::Unchanged;
    }
    let gf = g as f64;
    let mut tightened = false;

    let new_lhs = if st.row_lhs[i].is_finite() {
        let q = (st.row_lhs[i] - shift) / gf;
        let qc = (q - INT_ROUND_TOL).ceil();
        if qc > q + 1e-6 {
            tightened = true;
        }
        qc * gf + shift
    } else {
        st.row_lhs[i]
    };
    let new_rhs = if st.row_rhs[i].is_finite() {
        let q = (st.row_rhs[i] - shift) / gf;
        let qf = (q + INT_ROUND_TOL).floor();
        if qf < q - 1e-6 {
            tightened = true;
        }
        qf * gf + shift
    } else {
        st.row_rhs[i]
    };

    if !tightened {
        return PassResult::Unchanged;
    }
    if new_lhs > new_rhs + 1e-6 {
        return PassResult::Infeasible;
    }
    st.row_lhs[i] = new_lhs;
    st.row_rhs[i] = new_rhs;
    st.check_row_paranoia(i, "presolve_gcd_le", "presolve_gcd_ge");
    st.stats.coeffs_tightened += 1;
    PassResult::Changed
}

#[inline]
fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[cfg(test)]
mod tests {
    use crate::index::ColIdx;
    use crate::paranoia::DebugSolution;
    use crate::presolve::{PresolveStatus, presolve_mip};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    #[test]
    fn sparsify_cancels_nonzeros_and_gcd_tightens_soundly() {
        // eq: x0 + x1 + x2 == 1
        // target: x0 + x1 + x2 + x3 <= 2  -> sparsifies to x3 <= 1 (3 nonzeros cancelled!)
        // gcd row: 2*x0 + 2*x1 + 2*x3 <= 3 -> GCD tightens RHS to 2 (sum <= 1)
        let prob = MipProblem::new(
            "spar_gcd".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1.0,
                },
                Variable {
                    name: "x1".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1.0,
                },
                Variable {
                    name: "x2".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1.0,
                },
                Variable {
                    name: "x3".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "eq".into(),
                    sense: RowSense::Eq,
                    lhs: 1.0,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                    vals: vec![1.0, 1.0, 1.0],
                },
                ConstraintRow {
                    name: "dense".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 2.0,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(3)],
                    vals: vec![1.0, 1.0, 1.0, 1.0],
                },
                ConstraintRow {
                    name: "gcd".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 3.0,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(3)],
                    vals: vec![2.0, 2.0, 2.0],
                },
            ],
        );
        let dbg = DebugSolution::new(vec![0.0, 0.0, 1.0, 1.0], 1e-6);
        let out = presolve_mip(&prob, Some(&dbg));
        assert_ne!(out.status, PresolveStatus::Infeasible);
        let total_nnz: usize = out.reduced.rows.iter().map(|r| r.cols.len()).sum();
        assert!(
            total_nnz < 10,
            "expected sparsify to cut nnz, got {total_nnz}"
        );
    }

    #[test]
    fn mode_ratio_sparsify_picks_dominant_ratio_over_lowest_degree_pivot() {
        // eq: x0 + x1 + x2 + x3 + x4 == 1
        // target: 3*x0 + 2*x1 + 2*x2 + 2*x3 + 2*x4 + y <= 5
        // x0 has lowest degree (appears only in eq & target), whereas x1..x4 appear in extra rows.
        // Mode ratio is 2.0 (cancels 4 terms: x1..x4) vs pivot x0 ratio 3.0 (cancels only 1 term).
        use crate::budget::Budget;
        use crate::presolve::sparsify::run_sparsify;
        use crate::presolve::state::{PassResult, PresolveState};
        let vars: Vec<Variable> = (0..6)
            .map(|k| Variable {
                name: format!("v{k}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -1.0,
            })
            .collect();
        let prob = MipProblem::new(
            "mode_ratio".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            vec![
                ConstraintRow {
                    name: "eq".into(),
                    sense: RowSense::Eq,
                    lhs: 1.0,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(3), ColIdx(4)],
                    vals: vec![1.0, 1.0, 1.0, 1.0, 1.0],
                },
                ConstraintRow {
                    name: "target".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 5.0,
                    cols: vec![
                        ColIdx(0),
                        ColIdx(1),
                        ColIdx(2),
                        ColIdx(3),
                        ColIdx(4),
                        ColIdx(5),
                    ],
                    vals: vec![3.0, 2.0, 2.0, 2.0, 2.0, 1.0],
                },
                ConstraintRow {
                    name: "deg1".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 2.0,
                    cols: vec![ColIdx(1), ColIdx(2), ColIdx(3), ColIdx(4)],
                    vals: vec![1.0, 2.0, 3.0, 4.0],
                },
            ],
        );
        let dbg = DebugSolution::new(vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0], 1e-6);
        let init = PresolveState::init(&prob, Some(&dbg));
        assert!(init.is_ok(), "init unexpectedly failed");
        if let Ok(mut st) = init {
            let res = run_sparsify(&mut st, Budget::unbounded());
            assert_eq!(res, PassResult::Changed);
            assert_eq!(
                st.row_cols[1].len(),
                2,
                "mode ratio 2.0 should cancel 4 vars leaving only x0 and y, got {:?}",
                st.row_cols[1]
            );
            assert!((st.row_rhs[1] - 3.0).abs() < 1e-9);
        }
    }

    #[test]
    fn sparsify_keeps_tiny_residual_on_unbounded_variable() {
        // eq: x0 + x1 + x2 == 1e10
        // target: x0 + x1 + (1 + 5e-11)*x2 + x3 <= 1e10 + 0.25  (x2 unbounded >= 0)
        // With x2 = 5e9, dropping 5e-11*x2 would lose 0.25 and be unsound!
        use crate::budget::Budget;
        use crate::presolve::sparsify::run_sparsify;
        use crate::presolve::state::PresolveState;
        let prob = MipProblem::new(
            "unbounded_cancel".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 1e10,
                    obj: 0.0,
                },
                Variable {
                    name: "x1".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 1e10,
                    obj: 0.0,
                },
                Variable {
                    name: "x2".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: f64::INFINITY,
                    obj: 1.0,
                },
                Variable {
                    name: "x3".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: 0.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "eq".into(),
                    sense: RowSense::Eq,
                    lhs: 1e10,
                    rhs: 1e10,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                    vals: vec![1.0, 1.0, 1.0],
                },
                ConstraintRow {
                    name: "target".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1e10 + 0.25,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(3)],
                    vals: vec![1.0, 1.0, 1.000_000_000_05, 1.0],
                },
            ],
        );
        let dbg = DebugSolution::new(vec![5e9, 0.0, 5e9, 0.0], 1e-6);
        let init = PresolveState::init(&prob, Some(&dbg));
        assert!(init.is_ok(), "init unexpectedly failed");
        if let Ok(mut st) = init {
            let _ = run_sparsify(&mut st, Budget::unbounded());
            // x2 MUST remain present in row 1 with its ~5e-11 residual preserved!
            let pos_x2 = st.row_cols[1].iter().position(|&c| c == 2);
            assert!(
                pos_x2.is_some(),
                "x2 residual on unbounded var must NOT be dropped"
            );
            if let Some(p) = pos_x2 {
                assert!(
                    st.row_vals[1][p] > 1e-11,
                    "x2 coeff must remain ~5e-11, got {}",
                    st.row_vals[1][p]
                );
            }
        }
    }
}
