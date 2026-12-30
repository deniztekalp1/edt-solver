//! Rebuilds the reduced `MipProblem`, reversible `PresolveMap`, and `BlockProjectionCertData`
//! from complete economically equivalent block families.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::block_proj::{
    BlockProjMetrics, BlockProjStep, BlockProjectionCertData, BlockProjectionConfig,
    CompleteBlockTable,
};
use crate::presolve::postsolve::{BlockProjectionOp, BlockWitnessTable, PostsolveOp, PresolveMap};
use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use crate::reformulate::Rat128;
use std::collections::BTreeMap;

fn rat_to_f64_checked(r: Rat128) -> Option<f64> {
    let f = (r.num() as f64) / (r.den() as f64);
    if !f.is_finite() {
        return None;
    }
    // Verify high precision representation (rejects huge-denominator drift).
    if let Some(back) = Rat128::from_f64_exact(f) {
        if back == r {
            return Some(f);
        }
        let diff = back.checked_sub(r)?;
        let diff_f = (diff.num() as f64).abs() / (diff.den() as f64);
        if diff_f <= 1e-12 * (1.0 + f.abs()) {
            return Some(f);
        }
        return None;
    }
    let scale = 1.0 + f.abs();
    let low = r.to_f64_down();
    if (f - low).abs() <= 1e-12 * scale {
        Some(f)
    } else {
        None
    }
}

struct FamilyPlan {
    blocks: Vec<CompleteBlockTable>,
    count_slots: Vec<usize>,
    count_objs: Vec<f64>,
    ext_row_terms: BTreeMap<usize, Vec<(usize, f64)>>,
}

fn prepare_family_plan(sense: ObjSense, blocks: Vec<CompleteBlockTable>) -> Option<FamilyPlan> {
    let k_len = blocks[0].configs.len();
    let mut all_cols: Vec<usize> = blocks
        .iter()
        .flat_map(|b| b.block_cols.iter().copied())
        .collect();
    all_cols.sort_unstable();
    all_cols.dedup();
    if all_cols.len() <= k_len {
        return None;
    }
    let count_slots = all_cols[..k_len].to_vec();

    let mut count_objs = Vec::with_capacity(k_len);
    let mut ext_row_terms: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();
    for (cfg_idx, cfg) in blocks[0].configs.iter().enumerate() {
        let orig_cost_rat = match sense {
            ObjSense::Minimize => cfg.min_cost,
            ObjSense::Maximize => cfg.min_cost.checked_neg()?,
        };
        let obj_f = rat_to_f64_checked(orig_cost_rat)?;
        count_objs.push(obj_f);
        let slot = count_slots[cfg_idx];
        for &(ext_row, coeff_rat) in &cfg.ext_contrib {
            let coeff_f = rat_to_f64_checked(coeff_rat)?;
            if coeff_f != 0.0 {
                ext_row_terms
                    .entry(ext_row)
                    .or_default()
                    .push((slot, coeff_f));
            }
        }
    }
    Some(FamilyPlan {
        blocks,
        count_slots,
        count_objs,
        ext_row_terms,
    })
}

fn usize_to_i64(v: usize) -> i64 {
    i64::try_from(v).unwrap_or(i64::MAX)
}

fn family_nnz_delta(problem: &MipProblem, plan: &FamilyPlan) -> i64 {
    let mut old_nnz: usize = 0;
    for blk in &plan.blocks {
        for &r in &blk.local_rows {
            old_nnz += problem.rows[r].vals.iter().filter(|&&v| v != 0.0).count();
        }
        for (_, terms) in &blk.ext_row_coeffs {
            old_nnz += terms.len();
        }
    }
    let mut new_nnz = plan.count_slots.len();
    for terms in plan.ext_row_terms.values() {
        new_nnz += terms.len();
    }
    usize_to_i64(new_nnz).saturating_sub(usize_to_i64(old_nnz))
}

struct ReducedModelLayout {
    reduced_vars: Vec<Variable>,
    reduced_to_orig: Vec<usize>,
    orig_to_reduced: Vec<Option<usize>>,
    reduced_rows: Vec<ConstraintRow>,
    reduced_to_pre_proj_row: Vec<Option<usize>>,
    rows_removed: usize,
    cols_removed: usize,
}

fn build_reduced_linking_rows(
    problem: &MipProblem,
    col_projected: &[bool],
    row_removed: &[bool],
    orig_to_reduced: &[Option<usize>],
    ext_additions: &BTreeMap<usize, Vec<(usize, f64)>>,
    rows_removed: &mut usize,
    extra_cap: usize,
) -> Option<(Vec<ConstraintRow>, Vec<Option<usize>>)> {
    let cap = problem.num_rows().saturating_sub(*rows_removed) + extra_cap;
    let mut reduced_rows = Vec::with_capacity(cap);
    let mut reduced_to_pre_proj_row = Vec::with_capacity(cap);
    for (r, row) in problem.rows.iter().enumerate() {
        if row_removed[r] {
            continue;
        }
        let mut r_cols = Vec::new();
        let mut r_vals = Vec::new();
        for (&c, &a) in row.cols.iter().zip(row.vals.iter()) {
            let j = c.as_usize();
            if a == 0.0 || col_projected[j] {
                continue;
            }
            r_cols.push(ColIdx(orig_to_reduced[j]? as u32));
            r_vals.push(a);
        }
        if let Some(adds) = ext_additions.get(&r) {
            for &(slot, coeff) in adds {
                r_cols.push(ColIdx(orig_to_reduced[slot]? as u32));
                r_vals.push(coeff);
            }
        }
        if r_cols.is_empty() && row.sense != RowSense::Free {
            if 0.0 < row.lhs - 1e-6 || 0.0 > row.rhs + 1e-6 {
                return None;
            }
            *rows_removed += 1;
            continue;
        }
        reduced_rows.push(ConstraintRow {
            name: row.name.clone(),
            sense: row.sense,
            lhs: row.lhs,
            rhs: row.rhs,
            cols: r_cols,
            vals: r_vals,
        });
        reduced_to_pre_proj_row.push(Some(r));
    }
    Some((reduced_rows, reduced_to_pre_proj_row))
}

fn build_base_reduced_layout(
    problem: &MipProblem,
    selected: &[FamilyPlan],
) -> Option<ReducedModelLayout> {
    let n = problem.num_vars();
    let m = problem.num_rows();
    let mut col_projected = vec![false; n];
    let mut slot_spec: Vec<Option<(usize, f64)>> = vec![None; n];
    let mut row_removed = vec![false; m];
    let mut rows_removed = 0usize;
    let mut ext_additions: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();

    for plan in selected {
        let fam_m = plan.blocks.len();
        for blk in &plan.blocks {
            for &c in &blk.block_cols {
                if col_projected[c] {
                    return None;
                }
                col_projected[c] = true;
            }
            for &r in &blk.local_rows {
                if !row_removed[r] {
                    row_removed[r] = true;
                    rows_removed += 1;
                }
            }
        }
        for (&slot, &obj) in plan.count_slots.iter().zip(plan.count_objs.iter()) {
            slot_spec[slot] = Some((fam_m, obj));
        }
        for (&r, terms) in &plan.ext_row_terms {
            ext_additions.entry(r).or_default().extend_from_slice(terms);
        }
    }

    let mut orig_to_reduced: Vec<Option<usize>> = vec![None; n];
    let mut reduced_to_orig: Vec<usize> = Vec::new();
    let mut reduced_vars: Vec<Variable> = Vec::new();
    for (j, var) in problem.vars.iter().enumerate() {
        if col_projected[j] && slot_spec[j].is_none() {
            continue;
        }
        let red_j = reduced_vars.len();
        orig_to_reduced[j] = Some(red_j);
        reduced_to_orig.push(j);
        if let Some((fam_m, obj)) = slot_spec[j] {
            reduced_vars.push(Variable {
                name: var.name.clone(),
                var_type: VarType::Integer,
                lb: 0.0,
                ub: fam_m as f64,
                obj,
            });
        } else {
            reduced_vars.push(var.clone());
        }
    }
    let cols_removed = n.saturating_sub(reduced_vars.len());
    let (reduced_rows, reduced_to_pre_proj_row) = build_reduced_linking_rows(
        problem,
        &col_projected,
        &row_removed,
        &orig_to_reduced,
        &ext_additions,
        &mut rows_removed,
        selected.len(),
    )?;

    Some(ReducedModelLayout {
        reduced_vars,
        reduced_to_orig,
        orig_to_reduced,
        reduced_rows,
        reduced_to_pre_proj_row,
        rows_removed,
        cols_removed,
    })
}

fn append_family_card_and_ops(
    selected: Vec<FamilyPlan>,
    layout: &mut ReducedModelLayout,
) -> Option<(Vec<PostsolveOp>, Vec<CompleteBlockTable>)> {
    let mut postsolve_ops = Vec::with_capacity(selected.len());
    let mut complete_blocks = Vec::new();
    for (fam_idx, plan) in selected.into_iter().enumerate() {
        let fam_m = plan.blocks.len() as f64;
        let card_cols: Vec<ColIdx> = plan
            .count_slots
            .iter()
            .map(|&s| layout.orig_to_reduced[s].map(|rj| ColIdx(rj as u32)))
            .collect::<Option<Vec<_>>>()?;
        let card_vals = vec![1.0_f64; card_cols.len()];
        layout.reduced_rows.push(ConstraintRow {
            name: format!("__bp_card_{fam_idx}"),
            sense: RowSense::Eq,
            lhs: fam_m,
            rhs: fam_m,
            cols: card_cols,
            vals: card_vals,
        });
        layout.reduced_to_pre_proj_row.push(None);

        let config_ext_contribs: Vec<Vec<(usize, Rat128)>> = plan.blocks[0]
            .configs
            .iter()
            .map(|c| c.ext_contrib.clone())
            .collect();
        let mut witness_tables = Vec::with_capacity(plan.blocks.len());
        for blk in plan.blocks {
            let mut flat = Vec::with_capacity(blk.witnesses.len() * blk.block_cols.len());
            for wit in &blk.witnesses {
                flat.extend_from_slice(wit);
            }
            witness_tables.push(BlockWitnessTable {
                orig_cols: blk.block_cols.clone(),
                witnesses: flat,
                ext_row_coeffs: blk.ext_row_coeffs.clone(),
            });
            complete_blocks.push(blk);
        }
        postsolve_ops.push(PostsolveOp::BlockProjection(BlockProjectionOp {
            count_slots: plan.count_slots,
            blocks: witness_tables,
            config_ext_contribs,
        }));
    }
    Some((postsolve_ops, complete_blocks))
}

pub(super) fn rebuild_projected_problem(
    problem: &MipProblem,
    families: Vec<Vec<CompleteBlockTable>>,
    cfg: &BlockProjectionConfig,
    base_metrics: &BlockProjMetrics,
    budget: Budget,
) -> Option<BlockProjStep> {
    let mut metrics = base_metrics.clone();
    let orig_nnz = problem.num_nnz();
    let max_allowed_nnz = ((orig_nnz as f64) * cfg.max_nnz_growth_ratio).floor() as i64;
    let mut plans: Vec<(i64, FamilyPlan)> = families
        .into_iter()
        .filter_map(|fam| {
            let plan = prepare_family_plan(problem.obj_sense, fam)?;
            let delta = family_nnz_delta(problem, &plan);
            Some((delta, plan))
        })
        .collect();
    if plans.is_empty() {
        return None;
    }
    plans.sort_unstable_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.count_slots.cmp(&b.1.count_slots))
    });

    let mut cur_nnz = usize_to_i64(orig_nnz);
    let mut selected = Vec::new();
    for (delta, plan) in plans {
        if cur_nnz.saturating_add(delta) <= max_allowed_nnz {
            cur_nnz = cur_nnz.saturating_add(delta);
            selected.push(plan);
        }
    }
    if selected.is_empty() || budget.is_time_exceeded() {
        return None;
    }

    let mut layout = build_base_reduced_layout(problem, &selected)?;
    let (postsolve_ops, complete_blocks) = append_family_card_and_ops(selected, &mut layout)?;

    let reduced = MipProblem::new(
        problem.name.clone(),
        problem.obj_name.clone(),
        problem.obj_sense,
        problem.obj_offset,
        layout.reduced_vars,
        layout.reduced_rows,
    );
    let red_nnz = reduced.num_nnz();
    if usize_to_i64(red_nnz) > max_allowed_nnz {
        return None;
    }

    metrics.families_merged = postsolve_ops.len();
    metrics.rows_removed = layout.rows_removed;
    metrics.cols_removed = layout.cols_removed;
    metrics.nnz_delta = usize_to_i64(red_nnz).saturating_sub(usize_to_i64(orig_nnz));

    let map = PresolveMap {
        orig_num_vars: problem.num_vars(),
        reduced_to_orig: layout.reduced_to_orig,
        fixed_values: vec![None; problem.num_vars()],
        postsolve_ops,
    };
    let cert_data = BlockProjectionCertData {
        pre_proj_problem: problem.clone(),
        complete_blocks,
        reduced_to_pre_proj_row: layout.reduced_to_pre_proj_row,
        obj_scale: None,
    };

    Some(BlockProjStep {
        reduced,
        map,
        metrics,
        cert_data,
    })
}
