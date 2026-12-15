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

struct EqSparsifyRow {
    terms: Vec<(usize, f64)>,
    rhs: f64,
    pivots: [(usize, f64); 3],
    num_pivots: usize,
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

    let mut row_val_buf = vec![0.0_f64; n];
    let mut row_mark = vec![0u32; n];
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
        for &(pivot_col, pivot_a) in &eq_row.pivots[..eq_row.num_pivots] {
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

                stamp = next_stamp(stamp, &mut row_mark);
                if try_cancel_row_with_eq(
                    st,
                    target_r,
                    (&eq_row, pivot_col, pivot_a),
                    (&mut row_val_buf, &mut row_mark, stamp),
                ) {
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
    let mut cands: Vec<(usize, f64)> = terms
        .iter()
        .copied()
        .filter(|&(_, a)| a.abs() >= 1e-6)
        .collect();
    if cands.is_empty() {
        return None;
    }
    cands.sort_by_key(|&(c, _)| (col_rows[c].len(), c));
    let mut pivots = [(0usize, 0.0_f64); 3];
    let num_pivots = cands.len().min(3);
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

fn try_cancel_row_with_eq(
    st: &mut PresolveState<'_>,
    target_r: usize,
    eq_piv: (&EqSparsifyRow, usize, f64),
    scratch: (&mut [f64], &mut [u32], u32),
) -> bool {
    let (eq, pivot_col, pivot_a) = eq_piv;
    let eq_terms = &eq.terms;
    let eq_rhs = eq.rhs;
    let (val_buf, mark, stamp) = scratch;

    let mut target_pivot_a = 0.0_f64;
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
        if j == pivot_col {
            target_pivot_a = a;
        }
    }
    if target_pivot_a.abs() <= 1e-12 {
        return false;
    }

    let scale = target_pivot_a / pivot_a;
    if !scale.is_finite() || scale.abs() < 1e-4 || scale.abs() > 1e4 {
        return false;
    }

    let mut cancels = 0usize;
    let mut fill_in = 0usize;
    let mut max_new_abs = max_orig_abs;
    for &(c, ae) in eq_terms {
        if mark[c] == stamp {
            let new_v = val_buf[c] - scale * ae;
            if new_v.abs() <= 1e-10 * (1.0 + val_buf[c].abs()) {
                cancels += 1;
            } else {
                max_new_abs = max_new_abs.max(new_v.abs());
            }
        } else {
            fill_in += 1;
            max_new_abs = max_new_abs.max((scale * ae).abs());
        }
    }
    if cancels <= fill_in || max_new_abs > 1e6 * (1.0 + max_orig_abs) {
        return false;
    }

    // Apply sparse cancellation: target <- target - scale * eq.
    for &(c, ae) in eq_terms {
        if mark[c] == stamp {
            let new_v = val_buf[c] - scale * ae;
            val_buf[c] = if new_v.abs() <= 1e-10 * (1.0 + val_buf[c].abs()) {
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
            if v.abs() > 1e-13 {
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
    if let Some(dbg) = st.debug_sol {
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
}
