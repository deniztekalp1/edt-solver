//! Unbounded GF(2) XOR/Parity Gauss-Jordan RREF presolve over integer equality rows.

use crate::index::ColIdx;
use crate::presolve::BOUND_TOL;
use crate::presolve::state::{PassResult, PresolveState};
use crate::problem::VarType;

const MAX_GF2_COLS: usize = 4_096;
const MAX_GF2_ROWS: usize = 4_096;
const MAX_NEW_EQ_ROWS: usize = 256;

struct Gf2System {
    parsed_rows: Vec<(Vec<usize>, bool)>,
    col_to_gf2: Vec<Option<usize>>,
    gf2_to_col: Vec<usize>,
}

/// Unbounded GF(2) XOR/Parity presolve over pure-integer equality rows `sum a_j x_j = b`.
pub(super) fn run_gf2_parity_presolve(st: &mut PresolveState<'_>) -> PassResult {
    if st.num_vars() == 0 || st.active_rows.is_empty() {
        return PassResult::Unchanged;
    }

    let system = match extract_gf2_system(st) {
        Ok(Some(sys)) => sys,
        Ok(None) => return PassResult::Unchanged,
        Err(()) => return PassResult::Infeasible,
    };

    let (mat, rhs_bits) = solve_gf2_rref(&system);
    apply_gf2_deductions(st, &system.gf2_to_col, &mat, &rhs_bits)
}

fn extract_gf2_system(st: &PresolveState<'_>) -> Result<Option<Gf2System>, ()> {
    let mut parsed_rows: Vec<(Vec<usize>, bool)> = Vec::new();
    let mut col_to_gf2: Vec<Option<usize>> = vec![None; st.num_vars()];
    let mut gf2_to_col: Vec<usize> = Vec::new();

    for i in 0..st.active_rows.len() {
        if !st.is_eq_row(i, 1e-9) {
            continue;
        }
        let b = st.row_rhs[i];
        if b.abs() > 1e12 || (b - b.round()).abs() > 1e-9 {
            continue;
        }
        let Some((dedup_odd, rhs_odd)) = extract_row_parity(st, i, b) else {
            continue;
        };
        if dedup_odd.is_empty() {
            if rhs_odd {
                return Err(());
            }
            continue;
        }

        for &c in &dedup_odd {
            if col_to_gf2[c].is_none() {
                if gf2_to_col.len() >= MAX_GF2_COLS {
                    return Ok(None);
                }
                col_to_gf2[c] = Some(gf2_to_col.len());
                gf2_to_col.push(c);
            }
        }
        parsed_rows.push((dedup_odd, rhs_odd));
        if parsed_rows.len() >= MAX_GF2_ROWS {
            break;
        }
    }

    if parsed_rows.len() < 2 || gf2_to_col.is_empty() {
        return Ok(None);
    }
    Ok(Some(Gf2System {
        parsed_rows,
        col_to_gf2,
        gf2_to_col,
    }))
}

fn extract_row_parity(st: &PresolveState<'_>, i: usize, b: f64) -> Option<(Vec<usize>, bool)> {
    let mut rhs_odd = ((b.round() as i64) & 1) != 0;
    let mut odd_cols = Vec::new();

    for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
        if a.abs() <= 1e-12 {
            continue;
        }
        if st.substituted[j] || a.abs() > 1e12 || (a - a.round()).abs() > 1e-9 {
            return None;
        }
        let is_fixed = st.is_fixed(j);
        let is_int_var = matches!(
            st.problem.vars[j].var_type,
            VarType::Binary | VarType::Integer
        );
        if !is_int_var && !is_fixed {
            return None;
        }
        let ai = a.round() as i64;
        if (ai & 1) == 0 {
            if !is_int_var {
                let fv = f64::midpoint(st.lb[j], st.ub[j]);
                if (fv - fv.round()).abs() > 1e-9 {
                    return None;
                }
            }
            continue;
        }
        if is_fixed {
            let fv = f64::midpoint(st.lb[j], st.ub[j]);
            if fv.abs() > 1e12 || (fv - fv.round()).abs() > 1e-9 {
                return None;
            }
            if ((fv.round() as i64) & 1) != 0 {
                rhs_odd = !rhs_odd;
            }
            continue;
        }
        odd_cols.push(j);
    }

    odd_cols.sort_unstable();
    let mut dedup_odd = Vec::with_capacity(odd_cols.len());
    let mut k = 0usize;
    while k < odd_cols.len() {
        let mut cnt = 1usize;
        while k + cnt < odd_cols.len() && odd_cols[k + cnt] == odd_cols[k] {
            cnt += 1;
        }
        if (cnt & 1) == 1 {
            dedup_odd.push(odd_cols[k]);
        }
        k += cnt;
    }
    Some((dedup_odd, rhs_odd))
}

fn solve_gf2_rref(sys: &Gf2System) -> (Vec<Vec<u64>>, Vec<bool>) {
    let num_rows = sys.parsed_rows.len();
    let num_cols = sys.gf2_to_col.len();
    let words = num_cols.div_ceil(64);
    let mut mat = vec![vec![0u64; words]; num_rows];
    let mut rhs_bits = Vec::with_capacity(num_rows);

    for (r, (cols, rhs_odd)) in sys.parsed_rows.iter().enumerate() {
        for &c in cols {
            if let Some(gc) = sys.col_to_gf2[c] {
                mat[r][gc >> 6] ^= 1u64 << (gc & 63);
            }
        }
        rhs_bits.push(*rhs_odd);
    }

    let mut pivot_row = 0usize;
    for col in 0..num_cols {
        if pivot_row >= num_rows {
            break;
        }
        let w = col >> 6;
        let mask = 1u64 << (col & 63);
        let Some(found) = (pivot_row..num_rows).find(|&r| (mat[r][w] & mask) != 0) else {
            continue;
        };
        if found != pivot_row {
            mat.swap(found, pivot_row);
            rhs_bits.swap(found, pivot_row);
        }
        let piv_rhs = rhs_bits[pivot_row];
        let piv_vec = mat[pivot_row].clone();
        for r in 0..num_rows {
            if r != pivot_row && (mat[r][w] & mask) != 0 {
                for (dst, &src) in mat[r].iter_mut().zip(piv_vec.iter()) {
                    *dst ^= src;
                }
                rhs_bits[r] ^= piv_rhs;
            }
        }
        pivot_row += 1;
    }

    (mat, rhs_bits)
}

fn row_first_three_bits(row: &[u64]) -> (usize, [usize; 3]) {
    let mut set_bits = [0usize; 3];
    let mut cnt = 0usize;
    for (w_idx, &word) in row.iter().enumerate() {
        let mut rem = word;
        while rem != 0 {
            let tz = rem.trailing_zeros() as usize;
            if cnt < 3 {
                set_bits[cnt] = (w_idx << 6) + tz;
            }
            cnt += 1;
            rem &= rem - 1;
            if cnt > 2 {
                return (cnt, set_bits);
            }
        }
    }
    (cnt, set_bits)
}

fn apply_gf2_deductions(
    st: &mut PresolveState<'_>,
    gf2_to_col: &[usize],
    mat: &[Vec<u64>],
    rhs_bits: &[bool],
) -> PassResult {
    let mut changed = false;
    let mut added_eqs = 0usize;

    for (r, row) in mat.iter().enumerate() {
        let (cnt, set_bits) = row_first_three_bits(row);
        if cnt == 0 {
            if rhs_bits[r] {
                return PassResult::Infeasible;
            }
            continue;
        }
        if cnt == 1 {
            match apply_weight1_parity(st, gf2_to_col[set_bits[0]], rhs_bits[r]) {
                PassResult::Infeasible => return PassResult::Infeasible,
                PassResult::Changed => changed = true,
                PassResult::Unchanged => {}
            }
            continue;
        }
        if cnt == 2 && added_eqs < MAX_NEW_EQ_ROWS {
            let c0 = gf2_to_col[set_bits[0]];
            let c1 = gf2_to_col[set_bits[1]];
            if add_weight2_binary_eq(st, c0, c1, rhs_bits[r]) {
                added_eqs += 1;
                changed = true;
            }
        }
    }

    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

fn apply_weight1_parity(st: &mut PresolveState<'_>, c: usize, need_odd: bool) -> PassResult {
    let is_bin = st.problem.vars[c].var_type == VarType::Binary
        && st.lb[c] >= -1e-9
        && st.ub[c] <= 1.0 + 1e-9;
    let (nl, nu, label) = if is_bin {
        let val = if need_odd { 1.0 } else { 0.0 };
        (st.lb[c].max(val), st.ub[c].min(val), "presolve_gf2_fix")
    } else {
        let mut nl = st.lb[c];
        let mut nu = st.ub[c];
        if nl.is_finite() && (((nl.round() as i64) & 1) != 0) != need_odd {
            nl += 1.0;
        }
        if nu.is_finite() && (((nu.round() as i64) & 1) != 0) != need_odd {
            nu -= 1.0;
        }
        (nl, nu, "presolve_gf2_parity_bound")
    };
    if nl > nu + BOUND_TOL {
        return PassResult::Infeasible;
    }
    if nl > st.lb[c] + 1e-7 || nu < st.ub[c] - 1e-7 {
        if let Some(dbg) = st.debug_sol {
            dbg.check_var_bound(ColIdx(c as u32), nl, nu, label);
        }
        st.lb[c] = nl;
        st.ub[c] = nu;
        st.stats.bounds_tightened += 1;
        return PassResult::Changed;
    }
    PassResult::Unchanged
}

fn add_weight2_binary_eq(st: &mut PresolveState<'_>, c0: usize, c1: usize, rhs_odd: bool) -> bool {
    let both_bin = st.problem.vars[c0].var_type == VarType::Binary
        && st.problem.vars[c1].var_type == VarType::Binary
        && st.lb[c0] >= -1e-9
        && st.ub[c0] <= 1.0 + 1e-9
        && st.lb[c1] >= -1e-9
        && st.ub[c1] <= 1.0 + 1e-9
        && (st.ub[c0] - st.lb[c0]) > 0.5
        && (st.ub[c1] - st.lb[c1]) > 0.5;
    if !both_bin {
        return false;
    }
    let (v1, rhs) = if rhs_odd { (1.0, 1.0) } else { (-1.0, 0.0) };
    if let Some(dbg) = st.debug_sol {
        dbg.check_le_cut(
            &[ColIdx(c0 as u32), ColIdx(c1 as u32)],
            &[1.0, v1],
            rhs,
            "presolve_gf2_eq_le",
        );
        dbg.check_le_cut(
            &[ColIdx(c0 as u32), ColIdx(c1 as u32)],
            &[-1.0, -v1],
            -rhs,
            "presolve_gf2_eq_ge",
        );
    }
    st.active_rows.push(true);
    st.row_lhs.push(rhs);
    st.row_rhs.push(rhs);
    st.row_cols.push(vec![c0, c1]);
    st.row_vals.push(vec![1.0, v1]);
    true
}
