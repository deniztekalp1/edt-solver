#[path = "target_reform_detect_aux.rs"]
mod aux;
#[path = "target_reform_detect_norm.rs"]
mod norm;

pub(crate) use aux::{
    match_aux_parent_row, match_forced_sum_row, singleton_row_forces_strictly_positive,
};
pub(crate) use norm::{
    build_cert_from_rows, checked_binom_u128, compute_exact_other_box_min,
    compute_initial_target_bound, fixed_binary_val, is_binary_domain_01, is_integer_col,
    match_target_row, normalize_row_side_to_int_le, normalize_row_to_int_ranged,
    row_has_no_dup_cols, singleton_row_fixes_binary, target_violates_opposite_bound,
};

use crate::problem::{MipProblem, RowSense};
use crate::reformulate::lattice::to_min_val;
use crate::reformulate::rational::Rat128;
use std::collections::BTreeSet;

pub const MAX_BLOCK_VARS: usize = 64;
const MAX_TARGET_CANDIDATES: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum TargetDir {
    MaxTarget,
    MinTarget,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalLeRow {
    pub orig_row: usize,
    pub sign: i8,
    pub terms: Vec<(u8, i64)>,
    pub rhs: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixedLocalVar {
    pub local_idx: u8,
    pub val: u8,
    pub witness_row: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AggregateCertRow {
    pub orig_row: usize,
    pub le_sign: i8,
    pub lambda: i64,
    pub terms: Vec<(u8, i64)>,
    pub rhs: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AggregateCert {
    pub dir: TargetDir,
    pub rows: Vec<AggregateCertRow>,
    pub alpha: i64,
    pub rhs_sum: i64,
    pub exact_col_sum: bool,
    pub bound: i64,
    pub slack_at_bound: i64,
}

#[derive(Debug, Clone)]
pub struct TargetBlock {
    pub cols: Vec<usize>,
    pub target_row: usize,
    pub target_row_is_eq: bool,
    pub local_le_rows: Vec<LocalLeRow>,
    pub fixed_local: Vec<FixedLocalVar>,
    pub agg_cert: AggregateCert,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrossLinearRow {
    pub orig_row: usize,
    pub terms: Vec<(usize, u8, i64)>,
    pub lhs: Option<i64>,
    pub rhs: Option<i64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AuxPairWitness {
    pub y_col: usize,
    pub local_u: u8,
    pub parent_row_u: usize,
    pub local_v: u8,
    pub parent_row_v: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PairImplication {
    pub block_u: usize,
    pub block_v: usize,
    pub allowed_pairs: Vec<(u8, u8)>,
    pub z_col: usize,
    pub force_row: Option<usize>,
    pub sum_row: usize,
    pub witnesses: Vec<AuxPairWitness>,
}

#[derive(Debug, Clone)]
pub struct CommonTargetModel {
    pub target_col: usize,
    pub dir: TargetDir,
    pub target_lb_int: Option<i64>,
    pub target_ub_int: Option<i64>,
    pub blocks: Vec<TargetBlock>,
    pub cross_rows: Vec<CrossLinearRow>,
    pub pair_implications: Vec<PairImplication>,
    pub initial_target_bound: i64,
}

fn find_target_candidates(prob: &MipProblem) -> Vec<(usize, TargetDir)> {
    let mut out = Vec::new();
    let mut unbounded_other_count = 0usize;
    let mut unbounded_col = None;

    for (idx, var) in prob.vars.iter().enumerate() {
        let c_min = to_min_val(prob.obj_sense, var.obj);
        if c_min == 0.0 {
            continue;
        }
        let bound = if c_min > 0.0 { var.lb } else { var.ub };
        if !bound.is_finite() {
            unbounded_other_count += 1;
            unbounded_col = Some(idx);
        }
    }
    if unbounded_other_count > 1 {
        return out;
    }

    for (idx, var) in prob.vars.iter().enumerate() {
        if unbounded_col.is_some_and(|u| idx != u) || !is_integer_col(var) {
            continue;
        }
        let c_min = to_min_val(prob.obj_sense, var.obj);
        if c_min == 0.0 || !c_min.is_finite() {
            continue;
        }
        let Some(c_r) = Rat128::from_f64_exact(c_min) else {
            continue;
        };
        let dir = if c_r.is_negative() {
            TargetDir::MaxTarget
        } else {
            TargetDir::MinTarget
        };
        out.push((idx, dir));
        if out.len() >= MAX_TARGET_CANDIDATES {
            break;
        }
    }
    out
}

#[must_use]
pub fn passes_cheap_screen(prob: &MipProblem) -> bool {
    if prob.num_vars() < 5 || prob.num_rows() < 3 {
        return false;
    }
    for (t_col, dir) in find_target_candidates(prob) {
        let mut used = vec![false; prob.num_vars()];
        let mut block_count = 0usize;
        let mut block_of_col = vec![usize::MAX; prob.num_vars()];
        for row in &prob.rows {
            if let Some((bcols, _)) = match_target_row(prob, row, t_col, dir) {
                if bcols.iter().any(|&c| used[c]) {
                    continue;
                }
                for &c in &bcols {
                    used[c] = true;
                    block_of_col[c] = block_count;
                }
                block_count += 1;
            }
        }
        if block_count < 2 {
            continue;
        }
        let has_local = prob.rows.iter().any(|row| {
            if row.sense == RowSense::Free || row.cols.len() < 2 {
                return false;
            }
            let first = block_of_col[row.cols[0].as_usize()];
            first != usize::MAX && row.cols.iter().all(|c| block_of_col[c.as_usize()] == first)
        });
        if has_local {
            return true;
        }
    }
    false
}

struct ClassifiedRows {
    local_le: Vec<Vec<LocalLeRow>>,
    fixed_local: Vec<Vec<FixedLocalVar>>,
    cross_rows: Vec<CrossLinearRow>,
}

fn classify_block_and_cross_rows(
    prob: &MipProblem,
    raw_blocks: &[(usize, Vec<usize>, bool)],
    col_block: &[Option<(usize, u8)>],
) -> Option<ClassifiedRows> {
    let num_vars = prob.num_vars();
    let num_blocks = raw_blocks.len();
    let mut local_le: Vec<Vec<LocalLeRow>> = vec![Vec::new(); num_blocks];
    let mut fixed_local: Vec<Vec<FixedLocalVar>> = vec![Vec::new(); num_blocks];
    let mut cross_rows: Vec<CrossLinearRow> = Vec::new();

    for (b_id, (_, bcols, _)) in raw_blocks.iter().enumerate() {
        for (loc, &c) in bcols.iter().enumerate() {
            if let Some(val) = fixed_binary_val(&prob.vars[c]) {
                fixed_local[b_id].push(FixedLocalVar {
                    local_idx: u8::try_from(loc).ok()?,
                    val,
                    witness_row: None,
                });
            }
        }
    }

    let target_row_set: BTreeSet<usize> = raw_blocks.iter().map(|&(r, _, _)| r).collect();
    for (r_idx, row) in prob.rows.iter().enumerate() {
        if target_row_set.contains(&r_idx)
            || row.sense == RowSense::Free
            || !row_has_no_dup_cols(row, num_vars)
        {
            continue;
        }
        let mut first_block: Option<usize> = None;
        let mut multi_block = false;
        let mut all_in_blocks = true;
        for &col in &row.cols {
            let Some((b_id, _)) = col_block[col.as_usize()] else {
                all_in_blocks = false;
                break;
            };
            match first_block {
                None => first_block = Some(b_id),
                Some(prev) if prev != b_id => multi_block = true,
                _ => {}
            }
        }
        let (true, Some(b0)) = (all_in_blocks, first_block) else {
            continue;
        };
        if !multi_block {
            if row.cols.len() == 1 {
                let c = row.cols[0].as_usize();
                if let Some((_, loc)) = col_block[c]
                    && let Some(val) = singleton_row_fixes_binary(row, c, num_vars)
                {
                    fixed_local[b0].push(FixedLocalVar {
                        local_idx: loc,
                        val,
                        witness_row: Some(r_idx),
                    });
                }
                continue;
            }
            for (bound, sign) in norm::row_le_sides(row) {
                if let Some((orig_terms, rhs)) =
                    normalize_row_side_to_int_le(row, num_vars, bound, sign)
                {
                    let mut terms: Vec<(u8, i64)> = orig_terms
                        .into_iter()
                        .filter_map(|(c, a)| col_block[c].map(|(_, loc)| (loc, a)))
                        .collect();
                    terms.sort_unstable_by_key(|&(loc, _)| loc);
                    local_le[b0].push(LocalLeRow {
                        orig_row: r_idx,
                        sign,
                        terms,
                        rhs,
                    });
                }
            }
        } else if let Some((orig_terms, lhs, rhs)) = normalize_row_to_int_ranged(row, num_vars) {
            let mut terms: Vec<(usize, u8, i64)> = orig_terms
                .into_iter()
                .filter_map(|(c, a)| col_block[c].map(|(b_id, loc)| (b_id, loc, a)))
                .collect();
            terms.sort_unstable_by_key(|&(b_id, loc, _)| (b_id, loc));
            cross_rows.push(CrossLinearRow {
                orig_row: r_idx,
                terms,
                lhs,
                rhs,
            });
        }
    }

    Some(ClassifiedRows {
        local_le,
        fixed_local,
        cross_rows,
    })
}

fn try_extract_for_target(
    prob: &MipProblem,
    target_col: usize,
    dir: TargetDir,
) -> Option<CommonTargetModel> {
    Rat128::from_f64_exact(to_min_val(prob.obj_sense, prob.obj_offset))?;
    compute_exact_other_box_min(prob, target_col)?;

    let mut raw_blocks: Vec<(usize, Vec<usize>, bool)> = Vec::new();
    let mut col_block: Vec<Option<(usize, u8)>> = vec![None; prob.num_vars()];
    for (r_idx, row) in prob.rows.iter().enumerate() {
        if let Some((bcols, is_eq)) = match_target_row(prob, row, target_col, dir) {
            if bcols.iter().any(|&c| col_block[c].is_some()) {
                return None;
            }
            let b_id = raw_blocks.len();
            for (loc, &c) in bcols.iter().enumerate() {
                col_block[c] = Some((b_id, u8::try_from(loc).ok()?));
            }
            raw_blocks.push((r_idx, bcols, is_eq));
        }
    }
    let num_blocks = raw_blocks.len();
    if num_blocks < 2 {
        return None;
    }

    let mut classified = classify_block_and_cross_rows(prob, &raw_blocks, &col_block)?;
    let mut blocks = Vec::with_capacity(num_blocks);
    for (b_id, (t_row, bcols, is_eq)) in raw_blocks.into_iter().enumerate() {
        let agg_cert = norm::select_aggregate_cert(bcols.len(), dir, &classified.local_le[b_id])?;
        blocks.push(TargetBlock {
            cols: bcols,
            target_row: t_row,
            target_row_is_eq: is_eq,
            local_le_rows: std::mem::take(&mut classified.local_le[b_id]),
            fixed_local: std::mem::take(&mut classified.fixed_local[b_id]),
            agg_cert,
        });
    }

    let target_var = &prob.vars[target_col];
    let target_lb_int = Rat128::from_f64_exact(target_var.lb).and_then(Rat128::ceil_i64);
    let target_ub_int = Rat128::from_f64_exact(target_var.ub).and_then(Rat128::floor_i64);
    let initial_target_bound = compute_initial_target_bound(
        dir,
        blocks.iter().map(|blk| blk.agg_cert.bound),
        target_lb_int,
        target_ub_int,
    )?;

    let pair_implications = aux::extract_pair_implications(prob, target_col, &col_block);

    Some(CommonTargetModel {
        target_col,
        dir,
        target_lb_int,
        target_ub_int,
        blocks,
        cross_rows: classified.cross_rows,
        pair_implications,
        initial_target_bound,
    })
}

pub(crate) fn detect_common_target_model_screened(prob: &MipProblem) -> Option<CommonTargetModel> {
    for (t_col, dir) in find_target_candidates(prob) {
        if let Some(model) = try_extract_for_target(prob, t_col, dir) {
            return Some(model);
        }
    }
    None
}

/// Detects a name-free common-target block model from `prob`, if one exists.
#[must_use]
pub fn detect_common_target_model(prob: &MipProblem) -> Option<CommonTargetModel> {
    if !passes_cheap_screen(prob) {
        return None;
    }
    detect_common_target_model_screened(prob)
}
