//! Independent replayable proof certificate and verifier for common-target reformulation.

use crate::budget::Budget;
use crate::problem::{MipProblem, RowSense};
use crate::reformulate::lattice::to_min_val;
use crate::reformulate::rational::Rat128;
use crate::search::target_reform_detect::{
    AggregateCert, AggregateCertRow, AuxPairWitness, CommonTargetModel, CrossLinearRow,
    FixedLocalVar, LocalLeRow, MAX_BLOCK_VARS, PairImplication, TargetDir,
    compute_exact_other_box_min, exact_int_lb, exact_int_ub, is_binary_domain_01, is_exact_one,
    is_integer_col, match_aux_parent_row, match_forced_sum_row, match_target_row,
    normalize_row_side_to_int_le, normalize_row_to_int_ranged, row_has_no_dup_cols,
    singleton_row_fixes_binary, singleton_row_forces_strictly_positive,
};
use crate::search::target_reform_enum::{
    BlockEnumInput, EnumLimits, PatternEnumResult, enumerate_block_patterns,
};
use crate::search::target_reform_search::{ProjectedMaster, ProjectedSearchResult};
use std::collections::{BTreeMap, BTreeSet};

/// One block's raw MIP witnesses carried inside a [`TargetExclusionCert`].
#[derive(Debug, Clone)]
pub struct CertBlock {
    pub cols: Vec<usize>,
    pub target_row: usize,
    pub agg_rows: Vec<(usize, i8, i64)>,
    pub extra_local_rows: Vec<(usize, i8)>,
    pub fixed_local: Vec<FixedLocalVar>,
}

/// One excluded target value `T` and whether `fixed_local` constraints were dropped during exclusion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExcludedTargetStep {
    pub target: i64,
    pub relax_fixed_local: bool,
}

/// Self-contained certificate proving a bound on `target_col` directly from `MipProblem` rows/cols.
#[derive(Debug, Clone)]
pub struct TargetExclusionCert {
    pub target_col: usize,
    pub dir: TargetDir,
    pub blocks: Vec<CertBlock>,
    pub cross_row_indices: Vec<usize>,
    pub pair_implications: Vec<PairImplication>,
    pub excluded_steps: Vec<ExcludedTargetStep>,
    pub certified_target_bound: i64,
}

/// Verified outcome returned ONLY after full independent certificate replay succeeds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifiedTargetBound {
    Infeasible,
    LowerBound {
        certified_target_bound: i64,
        exact_min_bound: Rat128,
    },
}

/// Builds a [`TargetExclusionCert`] from a detected [`CommonTargetModel`] and excluded steps.
#[must_use]
pub fn build_target_exclusion_cert(
    model: &CommonTargetModel,
    excluded_steps: Vec<ExcludedTargetStep>,
    certified_target_bound: i64,
) -> TargetExclusionCert {
    let blocks = model
        .blocks
        .iter()
        .map(|blk| CertBlock {
            cols: blk.cols.clone(),
            target_row: blk.target_row,
            agg_rows: blk
                .agg_cert
                .rows
                .iter()
                .map(|r| (r.orig_row, r.le_sign, r.lambda))
                .collect(),
            extra_local_rows: blk
                .local_le_rows
                .iter()
                .map(|r| (r.orig_row, r.sign))
                .collect(),
            fixed_local: blk.fixed_local.clone(),
        })
        .collect();
    let cross_row_indices = model.cross_rows.iter().map(|cr| cr.orig_row).collect();
    TargetExclusionCert {
        target_col: model.target_col,
        dir: model.dir,
        blocks,
        cross_row_indices,
        pair_implications: model.pair_implications.clone(),
        excluded_steps,
        certified_target_bound,
    }
}

fn row_side_bound(row: &crate::problem::ConstraintRow, sign: i8) -> Option<f64> {
    match (row.sense, sign) {
        (RowSense::Le | RowSense::Eq | RowSense::Ge, 1) if row.rhs.is_finite() => Some(row.rhs),
        (RowSense::Ge | RowSense::Eq | RowSense::Le, -1) if row.lhs.is_finite() => Some(row.lhs),
        _ => None,
    }
}

fn verify_local_le_row(
    prob: &MipProblem,
    orig_row: usize,
    sign: i8,
    col_to_local: &BTreeMap<usize, u8>,
) -> Option<LocalLeRow> {
    let row = prob.rows.get(orig_row)?;
    let bound = row_side_bound(row, sign)?;
    let (orig_terms, rhs) = normalize_row_side_to_int_le(row, prob.num_vars(), bound, sign)?;
    let mut terms = Vec::with_capacity(orig_terms.len());
    for (col, coeff) in orig_terms {
        let &loc = col_to_local.get(&col)?;
        terms.push((loc, coeff));
    }
    terms.sort_unstable_by_key(|&(loc, _)| loc);
    Some(LocalLeRow {
        orig_row,
        sign,
        terms,
        rhs,
    })
}

fn verify_block_aggregate_cert(
    prob: &MipProblem,
    n_w: usize,
    dir: TargetDir,
    agg_rows: &[(usize, i8, i64)],
    col_to_local: &BTreeMap<usize, u8>,
) -> Option<AggregateCert> {
    if agg_rows.is_empty() || n_w == 0 {
        return None;
    }
    let mut cert_rows = Vec::with_capacity(agg_rows.len());
    let mut col_sum = vec![0_i64; n_w];
    let mut rhs_sum = 0_i64;

    for &(orig_row, le_sign, lambda) in agg_rows {
        if lambda <= 0 {
            return None;
        }
        let local_le = verify_local_le_row(prob, orig_row, le_sign, col_to_local)?;
        let (pos_terms, pos_rhs) = match dir {
            TargetDir::MaxTarget => {
                if !local_le.terms.iter().all(|&(_, a)| a > 0) {
                    return None;
                }
                (local_le.terms, local_le.rhs)
            }
            TargetDir::MinTarget => {
                if !local_le.terms.iter().all(|&(_, a)| a < 0) {
                    return None;
                }
                let pt: Option<Vec<(u8, i64)>> = local_le
                    .terms
                    .into_iter()
                    .map(|(loc, a)| a.checked_neg().map(|pa| (loc, pa)))
                    .collect();
                (pt?, local_le.rhs.checked_neg()?)
            }
        };
        rhs_sum = rhs_sum.checked_add(lambda.checked_mul(pos_rhs)?)?;
        for &(loc, coeff) in &pos_terms {
            let slot = &mut col_sum[usize::from(loc)];
            *slot = slot.checked_add(lambda.checked_mul(coeff)?)?;
        }
        cert_rows.push(AggregateCertRow {
            orig_row,
            le_sign,
            lambda,
            terms: pos_terms,
            rhs: pos_rhs,
        });
    }

    match dir {
        TargetDir::MaxTarget => {
            let alpha = *col_sum.iter().min()?;
            if alpha <= 0 {
                return None;
            }
            let exact_col_sum = col_sum.iter().all(|&s| s == alpha);
            let (n, d) = (i128::from(rhs_sum), i128::from(alpha));
            let q = if n >= 0 { n / d } else { (n - d + 1) / d };
            let bound = i64::try_from(q).ok()?;
            let slack = rhs_sum.checked_sub(alpha.checked_mul(bound)?)?;
            Some(AggregateCert {
                dir,
                rows: cert_rows,
                alpha,
                rhs_sum,
                exact_col_sum,
                bound,
                slack_at_bound: slack,
            })
        }
        TargetDir::MinTarget => {
            let alpha = *col_sum.iter().max()?;
            if alpha <= 0 || col_sum.iter().any(|&s| s < 0) {
                return None;
            }
            let exact_col_sum = col_sum.iter().all(|&s| s == alpha);
            let (n, d) = (i128::from(rhs_sum), i128::from(alpha));
            let q = if n >= 0 { (n + d - 1) / d } else { n / d };
            let bound = i64::try_from(q).ok()?;
            let slack = alpha.checked_mul(bound)?.checked_sub(rhs_sum)?;
            Some(AggregateCert {
                dir,
                rows: cert_rows,
                alpha,
                rhs_sum,
                exact_col_sum,
                bound,
                slack_at_bound: slack,
            })
        }
    }
}

fn verify_fixed_locals(prob: &MipProblem, cols: &[usize], fixed: &[FixedLocalVar]) -> bool {
    let num_vars = prob.num_vars();
    for fv in fixed {
        if fv.val > 1 {
            return false;
        }
        let Some(&col) = cols.get(usize::from(fv.local_idx)) else {
            return false;
        };
        match fv.witness_row {
            None => {
                let var = &prob.vars[col];
                if (var.lb - var.ub).abs() != 0.0 {
                    return false;
                }
                let expected = if fv.val == 1 {
                    is_exact_one(var.lb)
                } else {
                    var.lb == 0.0
                };
                if !expected {
                    return false;
                }
            }
            Some(r_idx) => {
                let Some(row) = prob.rows.get(r_idx) else {
                    return false;
                };
                if singleton_row_fixes_binary(row, col, num_vars) != Some(fv.val) {
                    return false;
                }
            }
        }
    }
    true
}

fn verify_cross_rows(
    prob: &MipProblem,
    indices: &[usize],
    col_block: &[Option<(usize, u8)>],
) -> Option<Vec<CrossLinearRow>> {
    let num_vars = prob.num_vars();
    let mut out = Vec::with_capacity(indices.len());
    for &r_idx in indices {
        let row = prob.rows.get(r_idx)?;
        let (orig_terms, lhs, rhs) = normalize_row_to_int_ranged(row, num_vars)?;
        let mut terms = Vec::with_capacity(orig_terms.len());
        let mut touched = BTreeSet::new();
        for (col, coeff) in orig_terms {
            let (b_id, loc) = col_block[col]?;
            touched.insert(b_id);
            terms.push((b_id, loc, coeff));
        }
        if touched.len() < 2 {
            return None;
        }
        terms.sort_unstable_by_key(|&(b_id, loc, _)| (b_id, loc));
        out.push(CrossLinearRow {
            orig_row: r_idx,
            terms,
            lhs,
            rhs,
        });
    }
    Some(out)
}

fn verify_pair_implications(
    prob: &MipProblem,
    num_blocks: usize,
    col_block: &[Option<(usize, u8)>],
    claimed: &[PairImplication],
) -> Option<Vec<PairImplication>> {
    let num_vars = prob.num_vars();
    let mut verified = Vec::with_capacity(claimed.len());

    for imp in claimed {
        if imp.block_u >= imp.block_v
            || imp.block_v >= num_blocks
            || imp.z_col >= num_vars
            || col_block[imp.z_col].is_some()
        {
            return None;
        }
        match imp.force_row {
            None => {
                let lb = prob.vars[imp.z_col].lb;
                if !lb.is_finite() || lb <= 0.0 {
                    return None;
                }
            }
            Some(r_idx) => {
                let row = prob.rows.get(r_idx)?;
                if !singleton_row_forces_strictly_positive(row, imp.z_col, num_vars) {
                    return None;
                }
            }
        }
        let sum_row = prob.rows.get(imp.sum_row)?;
        let required_ys = match_forced_sum_row(prob, sum_row, imp.z_col, col_block)?;

        let mut witness_by_y: BTreeMap<usize, AuxPairWitness> = BTreeMap::new();
        for &w in &imp.witnesses {
            if w.y_col >= num_vars || col_block[w.y_col].is_some() {
                return None;
            }
            witness_by_y.insert(w.y_col, w);
        }

        let mut recomputed_pairs = Vec::with_capacity(required_ys.len());
        let mut checked_witnesses = Vec::with_capacity(required_ys.len());
        for y in required_ys {
            let &w = witness_by_y.get(&y)?;
            let row_u = prob.rows.get(w.parent_row_u)?;
            let (bu, lu, ys_u) = match_aux_parent_row(prob, row_u, col_block)?;
            if bu != imp.block_u || lu != w.local_u || !ys_u.contains(&y) {
                return None;
            }
            let row_v = prob.rows.get(w.parent_row_v)?;
            let (bv, lv, ys_v) = match_aux_parent_row(prob, row_v, col_block)?;
            if bv != imp.block_v || lv != w.local_v || !ys_v.contains(&y) {
                return None;
            }
            recomputed_pairs.push((lu, lv));
            checked_witnesses.push(w);
        }
        recomputed_pairs.sort_unstable();
        recomputed_pairs.dedup();
        verified.push(PairImplication {
            block_u: imp.block_u,
            block_v: imp.block_v,
            allowed_pairs: recomputed_pairs,
            z_col: imp.z_col,
            force_row: imp.force_row,
            sum_row: imp.sum_row,
            witnesses: checked_witnesses,
        });
    }
    Some(verified)
}

struct VerifiedBlockData {
    n_w: usize,
    target_row_is_eq: bool,
    agg_cert: AggregateCert,
    all_local_le: Vec<LocalLeRow>,
    fixed_local: Vec<FixedLocalVar>,
}

type VerifiedBlocksResult = (Vec<Option<(usize, u8)>>, Vec<VerifiedBlockData>);

fn verify_cert_blocks(
    prob: &MipProblem,
    cert: &TargetExclusionCert,
) -> Option<VerifiedBlocksResult> {
    let num_vars = prob.num_vars();
    let mut col_block: Vec<Option<(usize, u8)>> = vec![None; num_vars];
    let mut verified_blocks = Vec::with_capacity(cert.blocks.len());

    for (b_id, cb) in cert.blocks.iter().enumerate() {
        let n_w = cb.cols.len();
        if !(2..=MAX_BLOCK_VARS).contains(&n_w) {
            return None;
        }
        let mut col_to_local = BTreeMap::new();
        for (loc, &col) in cb.cols.iter().enumerate() {
            if col >= num_vars
                || col == cert.target_col
                || col_block[col].is_some()
                || !is_binary_domain_01(&prob.vars[col])
            {
                return None;
            }
            let loc_u8 = u8::try_from(loc).ok()?;
            col_block[col] = Some((b_id, loc_u8));
            col_to_local.insert(col, loc_u8);
        }

        let t_row = prob.rows.get(cb.target_row)?;
        if !row_has_no_dup_cols(t_row, num_vars) {
            return None;
        }
        let (matched_cols, is_eq) = match_target_row(prob, t_row, cert.target_col, cert.dir)?;
        let mut expected_cols = cb.cols.clone();
        expected_cols.sort_unstable();
        if matched_cols != expected_cols {
            return None;
        }

        let agg_cert =
            verify_block_aggregate_cert(prob, n_w, cert.dir, &cb.agg_rows, &col_to_local)?;
        let mut all_local_le = Vec::with_capacity(cb.extra_local_rows.len());
        for &(orig_row, sign) in &cb.extra_local_rows {
            all_local_le.push(verify_local_le_row(prob, orig_row, sign, &col_to_local)?);
        }
        verified_blocks.push(VerifiedBlockData {
            n_w,
            target_row_is_eq: is_eq,
            agg_cert,
            all_local_le,
            fixed_local: cb.fixed_local.clone(),
        });
    }
    Some((col_block, verified_blocks))
}

fn replay_excluded_steps(
    prob: &MipProblem,
    cert: &TargetExclusionCert,
    col_block: &[Option<(usize, u8)>],
    verified_blocks: &[VerifiedBlockData],
    mut proven_bound: i64,
    max_visits: usize,
    budget: Budget,
) -> Option<i64> {
    let verified_cross = verify_cross_rows(prob, &cert.cross_row_indices, col_block)?;
    let verified_pairs = verify_pair_implications(
        prob,
        verified_blocks.len(),
        col_block,
        &cert.pair_implications,
    )?;
    let limits = EnumLimits::default();

    for step in &cert.excluded_steps {
        if step.target != proven_bound {
            return None;
        }
        if !step.relax_fixed_local {
            for (cb, vb) in cert.blocks.iter().zip(verified_blocks.iter()) {
                if !verify_fixed_locals(prob, &cb.cols, &vb.fixed_local) {
                    return None;
                }
            }
        }
        for vb in verified_blocks {
            if !vb.target_row_is_eq && vb.agg_cert.bound != step.target {
                return None;
            }
        }

        let mut block_patterns = Vec::with_capacity(verified_blocks.len());
        let mut any_empty = false;
        for vb in verified_blocks {
            let input = BlockEnumInput {
                n_w: vb.n_w,
                cert: &vb.agg_cert,
                all_local_le: &vb.all_local_le,
                fixed_local: &vb.fixed_local,
            };
            let PatternEnumResult::Complete(pats) = enumerate_block_patterns(
                input,
                step.target,
                !step.relax_fixed_local,
                limits,
                budget,
            ) else {
                return None;
            };
            if pats.is_empty() {
                any_empty = true;
            }
            block_patterns.push(pats);
        }

        if !any_empty {
            let master = ProjectedMaster::build(&block_patterns, &verified_cross, &verified_pairs);
            match master.solve(max_visits, budget) {
                ProjectedSearchResult::Infeasible { .. } => {}
                ProjectedSearchResult::Feasible(_) | ProjectedSearchResult::LimitReached { .. } => {
                    return None;
                }
            }
        }

        proven_bound = match cert.dir {
            TargetDir::MaxTarget => proven_bound.checked_sub(1)?,
            TargetDir::MinTarget => proven_bound.checked_add(1)?,
        };
    }
    Some(proven_bound)
}

/// Independently verifies a [`TargetExclusionCert`] directly against `prob` and replays all proofs.
#[must_use]
pub fn verify_target_exclusion_certificate(
    prob: &MipProblem,
    cert: &TargetExclusionCert,
    max_visits: usize,
    budget: Budget,
) -> Option<VerifiedTargetBound> {
    if cert.target_col >= prob.num_vars() || cert.blocks.len() < 2 {
        return None;
    }
    let target_var = &prob.vars[cert.target_col];
    if !is_integer_col(target_var) {
        return None;
    }
    let target_obj_min = Rat128::from_f64_exact(to_min_val(prob.obj_sense, target_var.obj))?;
    match cert.dir {
        TargetDir::MaxTarget if !target_obj_min.is_negative() => return None,
        TargetDir::MinTarget if !target_obj_min.is_positive() => return None,
        _ => {}
    }
    let obj_offset_min = Rat128::from_f64_exact(to_min_val(prob.obj_sense, prob.obj_offset))?;
    let other_box_min = compute_exact_other_box_min(prob, cert.target_col)?;

    let (col_block, verified_blocks) = verify_cert_blocks(prob, cert)?;
    let target_lb_int = exact_int_lb(target_var.lb);
    let target_ub_int = exact_int_ub(target_var.ub);

    let init_bound = match cert.dir {
        TargetDir::MaxTarget => {
            let mut b = verified_blocks.iter().map(|vb| vb.agg_cert.bound).min()?;
            if let Some(ub) = target_ub_int {
                b = b.min(ub);
            }
            b
        }
        TargetDir::MinTarget => {
            let mut b = verified_blocks.iter().map(|vb| vb.agg_cert.bound).max()?;
            if let Some(lb) = target_lb_int {
                b = b.max(lb);
            }
            b
        }
    };

    let proven_bound = if cert.excluded_steps.is_empty() {
        init_bound
    } else {
        replay_excluded_steps(
            prob,
            cert,
            &col_block,
            &verified_blocks,
            init_bound,
            max_visits,
            budget,
        )?
    };
    if proven_bound != cert.certified_target_bound {
        return None;
    }

    let contradicts = match cert.dir {
        TargetDir::MaxTarget => target_lb_int.is_some_and(|lb| proven_bound < lb),
        TargetDir::MinTarget => target_ub_int.is_some_and(|ub| proven_bound > ub),
    };
    if contradicts {
        return Some(VerifiedTargetBound::Infeasible);
    }

    let target_term = target_obj_min.checked_mul_i64(proven_bound)?;
    let exact_min_bound = obj_offset_min
        .checked_add(target_term)?
        .checked_add(other_box_min)?;
    Some(VerifiedTargetBound::LowerBound {
        certified_target_bound: proven_bound,
        exact_min_bound,
    })
}
