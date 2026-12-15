//! Active-cut aging, inactive-cut purging, and interrupted-round rollback helpers.

use crate::lp::{Basis, LpProblem, VarStatus, csr_to_csc};

/// Number of consecutive optimal cut rounds a cut may remain basic (inactive) before removal.
pub(super) const MAX_CUT_INACTIVE_AGE: u16 = 2;

/// Updates per-cut inactivity ages after an `Optimal` LP reoptimization.
///
/// Active (nonbasic) cuts reset their age to `0`; inactive (`Basic`) cuts increment their age.
pub(super) fn update_cut_ages(
    lp: &LpProblem,
    basis: &Basis,
    orig_num_rows: usize,
    cut_age: &mut Vec<u16>,
) {
    let n = lp.num_cols;
    let m = lp.num_rows;
    let num_cuts = m.saturating_sub(orig_num_rows);
    cut_age.resize(num_cuts, 0);
    if basis.var_status.len() != n + m {
        return;
    }
    for (idx, age) in cut_age.iter_mut().enumerate() {
        let r = orig_num_rows + idx;
        if matches!(basis.var_status[n + r], VarStatus::Basic(_)) {
            *age = age.saturating_add(1);
        } else {
            *age = 0;
        }
    }
}

/// Removes added cut rows (`r >= orig_num_rows`) whose logical slack is `Basic` in `basis`
/// and whose recorded inactivity age is at least `min_age`.
///
/// Passing `min_age == 0` purges every currently inactive cut (used at loop start/end).
pub(super) fn purge_aged_cuts(
    lp: &mut LpProblem,
    basis: &mut Basis,
    orig_num_rows: usize,
    cut_age: Option<&mut Vec<u16>>,
    min_age: u16,
) -> usize {
    let n = lp.num_cols;
    let m = lp.num_rows;
    if m <= orig_num_rows || basis.basic_vars.len() != m || basis.var_status.len() != n + m {
        return 0;
    }

    let mut keep_row = vec![true; m];
    let mut dropped = 0usize;
    for r in orig_num_rows..m {
        if !matches!(basis.var_status[n + r], VarStatus::Basic(_)) {
            continue;
        }
        let age = cut_age
            .as_deref()
            .and_then(|ages| ages.get(r - orig_num_rows).copied())
            .unwrap_or(u16::MAX);
        if age >= min_age {
            keep_row[r] = false;
            dropped += 1;
        }
    }
    if dropped == 0 {
        return 0;
    }

    compact_lp_and_basis(lp, basis, &keep_row);
    if let Some(ages) = cut_age {
        let mut new_ages = Vec::with_capacity(lp.num_rows.saturating_sub(orig_num_rows));
        for (idx, &keep) in keep_row[orig_num_rows..].iter().enumerate() {
            if keep {
                new_ages.push(ages.get(idx).copied().unwrap_or(0));
            }
        }
        *ages = new_ages;
    }
    dropped
}

/// Reverts the trailing cut rows appended during an interrupted cut round (`IterationLimit`,
/// `TimeLimit`, etc.), restoring `lp` and `basis` to the last certified optimal state.
pub(super) fn revert_appended_rows(
    lp: &mut LpProblem,
    basis: &mut Basis,
    prev_num_rows: usize,
    prev_trivially_infeasible: bool,
) {
    if lp.num_rows <= prev_num_rows {
        return;
    }
    let n = lp.num_cols;
    lp.row_lhs.truncate(prev_num_rows);
    lp.row_rhs.truncate(prev_num_rows);
    lp.orig_row_map.truncate(prev_num_rows);
    lp.row_starts.truncate(prev_num_rows + 1);
    let prev_nnz = lp.row_starts[prev_num_rows];
    lp.row_cols.truncate(prev_nnz);
    lp.row_vals.truncate(prev_nnz);
    lp.num_rows = prev_num_rows;
    lp.trivially_infeasible = prev_trivially_infeasible;

    let (col_starts, col_rows, col_vals) =
        csr_to_csc(lp.num_rows, n, &lp.row_starts, &lp.row_cols, &lp.row_vals);
    lp.col_starts = col_starts;
    lp.col_rows = col_rows;
    lp.col_vals = col_vals;

    basis.basic_vars.truncate(prev_num_rows);
    basis.var_status.truncate(n + prev_num_rows);
    if let Some(ref mut dse) = basis.dse_weights {
        dse.truncate(prev_num_rows);
    }
}

fn compact_lp_and_basis(lp: &mut LpProblem, basis: &mut Basis, keep_row: &[bool]) {
    let n = lp.num_cols;
    let m = lp.num_rows;
    let mut old_to_new: Vec<Option<usize>> = vec![None; m];
    let mut new_m = 0usize;
    for r in 0..m {
        if keep_row[r] {
            old_to_new[r] = Some(new_m);
            new_m += 1;
        }
    }

    let mut new_lhs = Vec::with_capacity(new_m);
    let mut new_rhs = Vec::with_capacity(new_m);
    let mut new_orig_map = Vec::with_capacity(new_m);
    let mut new_row_starts = Vec::with_capacity(new_m + 1);
    let mut new_row_cols = Vec::with_capacity(lp.row_cols.len());
    let mut new_row_vals = Vec::with_capacity(lp.row_vals.len());
    new_row_starts.push(0);

    for r in 0..m {
        if !keep_row[r] {
            continue;
        }
        new_lhs.push(lp.row_lhs[r]);
        new_rhs.push(lp.row_rhs[r]);
        new_orig_map.push(lp.orig_row_map[r]);
        let start = lp.row_starts[r];
        let end = lp.row_starts[r + 1];
        new_row_cols.extend_from_slice(&lp.row_cols[start..end]);
        new_row_vals.extend_from_slice(&lp.row_vals[start..end]);
        new_row_starts.push(new_row_cols.len());
    }

    let (col_starts, col_rows, col_vals) =
        csr_to_csc(new_m, n, &new_row_starts, &new_row_cols, &new_row_vals);

    lp.num_rows = new_m;
    lp.row_lhs = new_lhs;
    lp.row_rhs = new_rhs;
    lp.orig_row_map = new_orig_map;
    lp.row_starts = new_row_starts;
    lp.row_cols = new_row_cols;
    lp.row_vals = new_row_vals;
    lp.col_starts = col_starts;
    lp.col_rows = col_rows;
    lp.col_vals = col_vals;

    let mut new_basic_vars = Vec::with_capacity(new_m);
    let mut new_var_status = vec![VarStatus::AtLower; n + new_m];
    new_var_status[..n].copy_from_slice(&basis.var_status[..n]);
    for r in 0..m {
        if let Some(nr) = old_to_new[r] {
            new_var_status[n + nr] = basis.var_status[n + r];
        }
    }

    let mut new_dse = Vec::with_capacity(new_m);
    let old_dse = basis.dse_weights.as_deref();
    for (pos, &v) in basis.basic_vars.iter().enumerate() {
        let remapped = if v < n {
            Some(v)
        } else {
            old_to_new[v - n].map(|nr| n + nr)
        };
        if let Some(new_v) = remapped {
            let new_pos = new_basic_vars.len();
            new_basic_vars.push(new_v);
            new_var_status[new_v] = VarStatus::Basic(new_pos);
            new_dse.push(old_dse.and_then(|d| d.get(pos).copied()).unwrap_or(1.0));
        }
    }

    basis.basic_vars = new_basic_vars;
    basis.var_status = new_var_status;
    basis.dse_weights = Some(new_dse);
}
