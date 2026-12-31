//! Name-free sparse-matrix extraction of pairwise block implications via auxiliary variables.

use crate::problem::{ConstraintRow, MipProblem, RowSense};
use crate::reformulate::rational::Rat128;
use crate::search::target_reform_detect::{AuxPairWitness, PairImplication, row_has_no_dup_cols};
use std::collections::BTreeMap;

type PairImpDedupKey = (usize, usize, Vec<(u8, u8)>);
type AuxParentMap = BTreeMap<usize, (u8, usize)>;

/// Checks if `row` proves `a_x * x - sum_i alpha_i * y_i >= rhs >= 0` for a single block variable `x`
/// and nonnegative non-block variables `y_i`.
#[must_use]
pub fn match_aux_parent_row(
    prob: &MipProblem,
    row: &ConstraintRow,
    col_block: &[Option<(usize, u8)>],
) -> Option<(usize, u8, Vec<usize>)> {
    if row.sense == RowSense::Free
        || row.cols.len() < 2
        || !row_has_no_dup_cols(row, prob.num_vars())
    {
        return None;
    }
    let mut sides: Vec<f64> = Vec::with_capacity(2);
    match row.sense {
        RowSense::Ge if row.lhs.is_finite() && row.lhs >= 0.0 => sides.push(1.0),
        RowSense::Le if row.rhs.is_finite() && row.rhs <= 0.0 => sides.push(-1.0),
        RowSense::Eq => {
            if row.lhs.is_finite() && row.lhs >= 0.0 {
                sides.push(1.0);
            }
            if row.rhs.is_finite() && row.rhs <= 0.0 {
                sides.push(-1.0);
            }
        }
        _ => return None,
    }
    for sign in sides {
        let mut parent: Option<(usize, u8)> = None;
        let mut ys = Vec::new();
        let mut ok = true;
        for (&col, &raw_v) in row.cols.iter().zip(row.vals.iter()) {
            let idx = col.as_usize();
            let v = sign * raw_v;
            if v == 0.0 {
                continue;
            }
            let Some(r) = Rat128::from_f64_exact(v) else {
                ok = false;
                break;
            };
            if r.is_positive() {
                if parent.is_some() {
                    ok = false;
                    break;
                }
                let Some(b_loc) = col_block[idx] else {
                    ok = false;
                    break;
                };
                parent = Some(b_loc);
            } else {
                if col_block[idx].is_some() || prob.vars[idx].lb < 0.0 {
                    ok = false;
                    break;
                }
                ys.push(idx);
            }
        }
        if ok
            && let Some((b_id, loc)) = parent
            && !ys.is_empty()
        {
            return Some((b_id, loc, ys));
        }
    }
    None
}

/// Checks if a singleton row proves `z_col > 0`.
#[must_use]
pub fn singleton_row_forces_strictly_positive(
    row: &ConstraintRow,
    z_col: usize,
    num_vars: usize,
) -> bool {
    if row.sense == RowSense::Free
        || row.cols.len() != 1
        || row.cols[0].as_usize() != z_col
        || !row_has_no_dup_cols(row, num_vars)
    {
        return false;
    }
    let Some(a) = Rat128::from_f64_exact(row.vals[0]) else {
        return false;
    };
    if a.is_zero() {
        return false;
    }
    let ge_ok = matches!(row.sense, RowSense::Ge | RowSense::Eq)
        && row.lhs.is_finite()
        && a.is_positive()
        && Rat128::from_f64_exact(row.lhs).is_some_and(Rat128::is_positive);
    let le_ok = matches!(row.sense, RowSense::Le | RowSense::Eq)
        && row.rhs.is_finite()
        && a.is_negative()
        && Rat128::from_f64_exact(row.rhs).is_some_and(Rat128::is_negative);
    ge_ok || le_ok
}

/// Checks if `row` proves `a_z * z_col + sum a_w * w - sum_{y in S} a_y * y <= rhs <= 0`
/// with `a_z > 0`, `a_w > 0, lb[w] >= 0`, `a_y > 0, lb[y] >= 0`, returning `S`.
#[must_use]
pub fn match_forced_sum_row(
    prob: &MipProblem,
    row: &ConstraintRow,
    z_col: usize,
    col_block: &[Option<(usize, u8)>],
) -> Option<Vec<usize>> {
    if row.sense == RowSense::Free
        || row.cols.len() < 2
        || !row_has_no_dup_cols(row, prob.num_vars())
    {
        return None;
    }
    let mut sides: Vec<f64> = Vec::with_capacity(2);
    match row.sense {
        RowSense::Le if row.rhs.is_finite() && row.rhs <= 0.0 => sides.push(1.0),
        RowSense::Ge if row.lhs.is_finite() && row.lhs >= 0.0 => sides.push(-1.0),
        RowSense::Eq => {
            if row.rhs.is_finite() && row.rhs <= 0.0 {
                sides.push(1.0);
            }
            if row.lhs.is_finite() && row.lhs >= 0.0 {
                sides.push(-1.0);
            }
        }
        _ => return None,
    }
    for sign in sides {
        let mut saw_z = false;
        let mut ys = Vec::new();
        let mut ok = true;
        for (&col, &raw_v) in row.cols.iter().zip(row.vals.iter()) {
            let idx = col.as_usize();
            let v = sign * raw_v;
            if v == 0.0 {
                continue;
            }
            let Some(r) = Rat128::from_f64_exact(v) else {
                ok = false;
                break;
            };
            if idx == z_col {
                if !r.is_positive() {
                    ok = false;
                    break;
                }
                saw_z = true;
            } else if r.is_positive() {
                if prob.vars[idx].lb < 0.0 {
                    ok = false;
                    break;
                }
            } else {
                if col_block[idx].is_some() || prob.vars[idx].lb < 0.0 {
                    ok = false;
                    break;
                }
                ys.push(idx);
            }
        }
        if ok && saw_z && !ys.is_empty() {
            ys.sort_unstable();
            return Some(ys);
        }
    }
    None
}

fn find_forced_positive_aux(
    prob: &MipProblem,
    target_col: usize,
    col_block: &[Option<(usize, u8)>],
) -> BTreeMap<usize, Option<usize>> {
    let n = prob.num_vars();
    let mut forced_pos: BTreeMap<usize, Option<usize>> = BTreeMap::new();
    for (col_idx, var) in prob.vars.iter().enumerate() {
        if col_idx != target_col
            && col_block[col_idx].is_none()
            && var.lb.is_finite()
            && var.lb > 0.0
        {
            forced_pos.insert(col_idx, None);
        }
    }
    for (r_idx, row) in prob.rows.iter().enumerate() {
        if row.cols.len() == 1 {
            let z = row.cols[0].as_usize();
            if z != target_col
                && col_block[z].is_none()
                && !forced_pos.contains_key(&z)
                && singleton_row_forces_strictly_positive(row, z, n)
            {
                forced_pos.insert(z, Some(r_idx));
            }
        }
    }
    forced_pos
}

fn record_pair_implications_from_row(
    ys: &[usize],
    aux_parents: &[AuxParentMap],
    num_blocks: usize,
    meta: (usize, Option<usize>, usize),
    dedup: &mut BTreeMap<PairImpDedupKey, PairImplication>,
) {
    let (z_col, force_row, sum_row) = meta;
    let mut common: Vec<usize> = aux_parents[ys[0]].keys().copied().collect();
    for &y in &ys[1..] {
        common.retain(|b| aux_parents[y].contains_key(b));
        if common.len() < 2 {
            return;
        }
    }
    for i in 0..common.len() {
        for j in (i + 1)..common.len() {
            let (u, v) = (common[i], common[j]);
            if u >= num_blocks || v >= num_blocks {
                continue;
            }
            let mut pairs = Vec::with_capacity(ys.len());
            let mut witnesses = Vec::with_capacity(ys.len());
            for &y in ys {
                let (Some(&(lu, ru)), Some(&(lv, rv))) =
                    (aux_parents[y].get(&u), aux_parents[y].get(&v))
                else {
                    continue;
                };
                pairs.push((lu, lv));
                witnesses.push(AuxPairWitness {
                    y_col: y,
                    local_u: lu,
                    parent_row_u: ru,
                    local_v: lv,
                    parent_row_v: rv,
                });
            }
            if witnesses.len() != ys.len() {
                continue;
            }
            pairs.sort_unstable();
            pairs.dedup();
            dedup
                .entry((u, v, pairs.clone()))
                .or_insert(PairImplication {
                    block_u: u,
                    block_v: v,
                    allowed_pairs: pairs,
                    z_col,
                    force_row,
                    sum_row,
                    witnesses,
                });
        }
    }
}

pub(super) fn extract_pair_implications(
    prob: &MipProblem,
    target_col: usize,
    num_blocks: usize,
    col_block: &[Option<(usize, u8)>],
) -> Vec<PairImplication> {
    let mut aux_parents: Vec<AuxParentMap> = vec![BTreeMap::new(); prob.num_vars()];
    for (r_idx, row) in prob.rows.iter().enumerate() {
        if let Some((b_id, loc, ys)) = match_aux_parent_row(prob, row, col_block) {
            for y in ys {
                aux_parents[y].entry(b_id).or_insert((loc, r_idx));
            }
        }
    }

    let forced_pos = find_forced_positive_aux(prob, target_col, col_block);
    if forced_pos.is_empty() {
        return Vec::new();
    }

    let mut z_rows: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (r_idx, row) in prob.rows.iter().enumerate() {
        if row.cols.len() < 2 || row.sense == RowSense::Free {
            continue;
        }
        for &col in &row.cols {
            let idx = col.as_usize();
            if forced_pos.contains_key(&idx) {
                z_rows.entry(idx).or_default().push(r_idx);
            }
        }
    }

    let mut dedup: BTreeMap<PairImpDedupKey, PairImplication> = BTreeMap::new();
    for (&z_col, &force_row) in &forced_pos {
        let Some(rows_for_z) = z_rows.get(&z_col) else {
            continue;
        };
        for &r_idx in rows_for_z {
            if let Some(ys) = match_forced_sum_row(prob, &prob.rows[r_idx], z_col, col_block) {
                record_pair_implications_from_row(
                    &ys,
                    &aux_parents,
                    num_blocks,
                    (z_col, force_row, r_idx),
                    &mut dedup,
                );
            }
        }
    }
    dedup.into_values().collect()
}
