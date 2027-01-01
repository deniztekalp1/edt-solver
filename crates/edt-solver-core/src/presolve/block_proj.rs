//! Exact small-block projection, checked rational Lagrangian pricing bounds, and stage driver.

use crate::budget::{Budget, Timer};
use crate::index::ColIdx;
use crate::presolve::block_proj_enum::{
    DiscoveryContext, discover_candidate_blocks, enumerate_candidate_block, passes_cheap_screen,
};
use crate::presolve::postsolve::{BlockProjectionOp, BlockWitnessTable, PostsolveOp, PresolveMap};
use crate::presolve::row_agg::{
    commit_stage_step, finish_cleanup_reduced, finish_cleanup_solved, merge_presolve_stats,
    record_stage_pass, run_stage_cleanup_presolve,
};
use crate::presolve::state::infeasible_output;
use crate::presolve::{PresolveOutput, PresolveStatus};
use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use crate::reformulate::Rat128;
use crate::reformulate::lattice::{detect_exact_obj_lattice, from_min_val, to_min_val};
use crate::toggles::{Component, SolverToggles};
use std::collections::BTreeMap;
use std::sync::Arc;

pub use crate::presolve::block_proj_enum::enumerate_block_complete;

#[derive(Debug, Clone, Copy)]
pub struct BlockProjectionConfig {
    pub max_block_vars: usize,
    pub max_var_domain: usize,
    pub max_domain_size: usize,
    pub max_configs_per_block: usize,
    pub max_work_units: u64,
    pub max_nnz_growth_ratio: f64,
}

impl Default for BlockProjectionConfig {
    fn default() -> Self {
        Self {
            max_block_vars: 8,
            max_var_domain: 32,
            max_domain_size: 4_096,
            max_configs_per_block: 512,
            max_work_units: 1_000_000,
            max_nnz_growth_ratio: 1.0,
        }
    }
}

impl PartialEq for BlockProjectionConfig {
    fn eq(&self, other: &Self) -> bool {
        self.max_block_vars == other.max_block_vars
            && self.max_var_domain == other.max_var_domain
            && self.max_domain_size == other.max_domain_size
            && self.max_configs_per_block == other.max_configs_per_block
            && self.max_work_units == other.max_work_units
            && self.max_nnz_growth_ratio.to_bits() == other.max_nnz_growth_ratio.to_bits()
    }
}

impl Eq for BlockProjectionConfig {}

/// Canonical projected configuration: sparse external row contributions and exact minimum cost
/// in canonical minimization space.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ProjectedConfig {
    pub ext_contrib: Vec<(usize, Rat128)>,
    pub min_cost: Rat128,
}

/// Complete exact projection table for a single integer block.
#[derive(Debug, Clone)]
pub struct CompleteBlockTable {
    pub block_cols: Vec<usize>,
    pub ext_rows: Vec<usize>,
    pub configs: Vec<ProjectedConfig>,
    pub witnesses: Vec<Vec<i64>>,
    pub(super) local_rows: Vec<usize>,
    pub(super) ext_row_coeffs: Vec<(usize, Vec<(usize, Rat128)>)>,
}

/// Partial pool produced when block enumeration hits a budget or size cap.
#[derive(Debug, Clone)]
pub struct IncompleteConfigPool {
    pub block_cols: Vec<usize>,
    pub partial_configs: Vec<ProjectedConfig>,
}

#[derive(Debug, Clone)]
pub enum BlockEnumResult {
    Complete(CompleteBlockTable),
    InfeasibleBlock,
    Incomplete(IncompleteConfigPool),
    Unsupported,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BlockProjMetrics {
    pub blocks_discovered: usize,
    pub blocks_complete: usize,
    pub blocks_incomplete: usize,
    pub families_merged: usize,
    pub rows_removed: usize,
    pub cols_removed: usize,
    pub nnz_delta: i64,
}

#[derive(Debug, Clone)]
pub struct BlockProjectionCertData {
    pub pre_proj_problem: MipProblem,
    pub complete_blocks: Vec<CompleteBlockTable>,
    pub reduced_to_pre_proj_row: Vec<Option<usize>>,
    pub obj_scale: Option<(f64, f64)>,
}

impl BlockProjectionCertData {
    #[must_use]
    pub fn with_obj_scale(&self, step: f64, orig_offset: f64) -> Self {
        let mut copy = self.clone();
        copy.obj_scale = Some((step, orig_offset));
        copy
    }
}

#[derive(Debug, Clone)]
pub struct BlockProjStep {
    pub reduced: MipProblem,
    pub map: PresolveMap,
    pub metrics: BlockProjMetrics,
    pub cert_data: BlockProjectionCertData,
}

#[derive(Debug, Clone)]
pub enum BlockProjOutcome {
    NoChange(BlockProjMetrics),
    Projected(Box<BlockProjStep>),
    Infeasible,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CheckedPriceBound {
    pub exact_min_bound: Rat128,
    pub safe_min_f64: f64,
    pub lattice_min_f64: f64,
    pub safe_orig_f64: f64,
    pub prices_used: Vec<(usize, Rat128)>,
}

#[must_use]
pub fn project_small_blocks(
    problem: &MipProblem,
    cfg: &BlockProjectionConfig,
    budget: Budget,
) -> BlockProjOutcome {
    let mut metrics = BlockProjMetrics::default();
    if !problem.obj_offset.is_finite()
        || cfg.max_block_vars == 0
        || budget.is_time_exceeded()
        || !passes_cheap_screen(problem, cfg, budget)
    {
        return BlockProjOutcome::NoChange(metrics);
    }
    let Some(ctx) = DiscoveryContext::build(problem, cfg, budget) else {
        return BlockProjOutcome::NoChange(metrics);
    };
    let candidates = discover_candidate_blocks(problem, &ctx, cfg, budget);
    metrics.blocks_discovered = candidates.len();
    if candidates.is_empty() {
        return BlockProjOutcome::NoChange(metrics);
    }

    let mut work_used = 0u64;
    let mut complete_tables = Vec::new();
    for cand in &candidates {
        if budget.is_time_exceeded() || work_used > cfg.max_work_units {
            metrics.blocks_incomplete += 1;
            continue;
        }
        match enumerate_candidate_block(problem, cand, &ctx.eligible, cfg, budget, &mut work_used) {
            BlockEnumResult::Complete(tbl) => {
                metrics.blocks_complete += 1;
                complete_tables.push(tbl);
            }
            BlockEnumResult::InfeasibleBlock => return BlockProjOutcome::Infeasible,
            BlockEnumResult::Incomplete(_) => metrics.blocks_incomplete += 1,
            BlockEnumResult::Unsupported => {}
        }
    }
    if complete_tables.len() < 2 || budget.is_time_exceeded() {
        return BlockProjOutcome::NoChange(metrics);
    }

    let mut grouped: BTreeMap<Vec<ProjectedConfig>, Vec<CompleteBlockTable>> = BTreeMap::new();
    for tbl in complete_tables {
        grouped.entry(tbl.configs.clone()).or_default().push(tbl);
    }
    let mut families: Vec<Vec<CompleteBlockTable>> = grouped
        .into_values()
        .filter(|fam| {
            let k_len = fam.first().map_or(0, |b| b.configs.len());
            let total_vars: usize = fam.iter().map(|b| b.block_cols.len()).sum();
            fam.len() >= 2 && k_len >= 1 && k_len < total_vars
        })
        .collect();
    if families.is_empty() {
        return BlockProjOutcome::NoChange(metrics);
    }
    for fam in &mut families {
        fam.sort_unstable_by(|a, b| a.block_cols.cmp(&b.block_cols));
    }
    families.sort_unstable_by(|a, b| a[0].block_cols.cmp(&b[0].block_cols));

    match rebuild_projected_problem(problem, families, cfg, &metrics, budget) {
        Some(step) => BlockProjOutcome::Projected(Box::new(step)),
        None => BlockProjOutcome::NoChange(metrics),
    }
}

// ---------- Exact checked Lagrangian price bound ----------

fn clamp_price_for_row(y: Rat128, sense: RowSense, lhs: f64, rhs: f64) -> Rat128 {
    if sense == RowSense::Free {
        return Rat128::ZERO;
    }
    match (lhs.is_finite(), rhs.is_finite()) {
        (false, false) => Rat128::ZERO,
        (false, true) => {
            if y.is_positive() {
                Rat128::ZERO
            } else {
                y
            }
        }
        (true, false) => {
            if y.is_negative() {
                Rat128::ZERO
            } else {
                y
            }
        }
        (true, true) => y,
    }
}

fn validate_blocks_and_owners(
    num_vars: usize,
    complete_blocks: &[CompleteBlockTable],
) -> Option<Vec<Option<usize>>> {
    let mut col_owner = vec![None; num_vars];
    for (b_idx, blk) in complete_blocks.iter().enumerate() {
        if blk.block_cols.is_empty() || blk.configs.is_empty() {
            return None;
        }
        for &c in &blk.block_cols {
            if c >= num_vars || col_owner[c].is_some() {
                return None;
            }
            col_owner[c] = Some(b_idx);
        }
    }
    Some(col_owner)
}

fn build_valid_prices(
    problem: &MipProblem,
    complete_blocks: &[CompleteBlockTable],
    col_owner: &[Option<usize>],
    proposed_row_prices: &[(usize, f64)],
    max_den: i128,
) -> Option<Vec<(usize, Rat128)>> {
    if max_den <= 0 {
        return None;
    }
    let mut summed: BTreeMap<usize, f64> = BTreeMap::new();
    for &(r, y) in proposed_row_prices {
        if !y.is_finite() || r >= problem.num_rows() {
            return None;
        }
        *summed.entry(r).or_insert(0.0) += y;
    }
    let mut prices_used = Vec::new();
    for (r, raw_y) in summed {
        if !raw_y.is_finite() {
            return None;
        }
        let row = &problem.rows[r];
        let allowed = row.cols.len() == row.vals.len()
            && row.cols.iter().zip(&row.vals).all(|(&c, &a)| {
                a == 0.0 || {
                    let j = c.as_usize();
                    j < col_owner.len()
                        && col_owner[j]
                            .is_none_or(|b| complete_blocks[b].ext_rows.binary_search(&r).is_ok())
                }
            });
        if raw_y == 0.0 || !allowed {
            continue;
        }
        let rat_y = Rat128::rationalize_f64(raw_y, max_den)?;
        let valid_y = clamp_price_for_row(rat_y, row.sense, row.lhs, row.rhs);
        if !valid_y.is_zero() {
            prices_used.push((r, valid_y));
        }
    }
    Some(prices_used)
}

fn accumulate_priced_rows(
    problem: &MipProblem,
    col_owner: &[Option<usize>],
    prices_used: &[(usize, Rat128)],
    bound: &mut Rat128,
) -> Option<(BTreeMap<usize, Rat128>, BTreeMap<usize, Rat128>)> {
    let mut price_map = BTreeMap::new();
    let mut unproj_row_dot = BTreeMap::new();
    for &(r, y) in prices_used {
        price_map.insert(r, y);
        let row = &problem.rows[r];
        let active_rhs = if y.is_positive() { row.lhs } else { row.rhs };
        if !active_rhs.is_finite() {
            return None;
        }
        *bound = bound.checked_add(y.checked_mul(Rat128::from_f64_exact(active_rhs)?)?)?;
        for (&c, &a) in row.cols.iter().zip(row.vals.iter()) {
            let j = c.as_usize();
            if a != 0.0 && col_owner[j].is_none() {
                let term = Rat128::from_f64_exact(a)?.checked_mul(y)?;
                let entry = unproj_row_dot.entry(j).or_insert(Rat128::ZERO);
                *entry = entry.checked_add(term)?;
            }
        }
    }
    Some((price_map, unproj_row_dot))
}

fn min_block_reduced_cost(
    blk: &CompleteBlockTable,
    price_map: &BTreeMap<usize, Rat128>,
) -> Option<Rat128> {
    let mut best: Option<Rat128> = None;
    for cfg in &blk.configs {
        let mut val = cfg.min_cost;
        for &(ext_r, coeff) in &cfg.ext_contrib {
            if let Some(&y) = price_map.get(&ext_r) {
                val = val.checked_sub(y.checked_mul(coeff)?)?;
            }
        }
        best = Some(best.map_or(val, |prev| prev.min(val)));
    }
    best
}

fn unprojected_rc_term(problem: &MipProblem, var: &Variable, dot: Rat128) -> Option<Rat128> {
    let rc = Rat128::from_f64_exact(to_min_val(problem.obj_sense, var.obj))?.checked_sub(dot)?;
    let bnd = if rc.is_positive() {
        var.lb
    } else if rc.is_negative() {
        var.ub
    } else {
        return Some(Rat128::ZERO);
    };
    if !bnd.is_finite() {
        return None;
    }
    rc.checked_mul(Rat128::from_f64_exact(bnd)?)
}

/// Evaluates an independently checkable exact rational Lagrangian lower bound on `problem`.
#[must_use]
pub fn compute_checked_price_bound(
    problem: &MipProblem,
    complete_blocks: &[CompleteBlockTable],
    proposed_row_prices: &[(usize, f64)],
    max_den: i128,
) -> Option<CheckedPriceBound> {
    let n = problem.num_vars();
    let cfg_work: usize = complete_blocks.iter().map(|b| b.configs.len()).sum();
    crate::work::add((n + proposed_row_prices.len() + cfg_work).max(1) as u64);
    let col_owner = validate_blocks_and_owners(n, complete_blocks)?;
    let prices_used = build_valid_prices(
        problem,
        complete_blocks,
        &col_owner,
        proposed_row_prices,
        max_den,
    )?;

    let mut bound = Rat128::from_f64_exact(to_min_val(problem.obj_sense, problem.obj_offset))?;
    let (price_map, unproj_row_dot) =
        accumulate_priced_rows(problem, &col_owner, &prices_used, &mut bound)?;

    for blk in complete_blocks {
        bound = bound.checked_add(min_block_reduced_cost(blk, &price_map)?)?;
    }
    for (j, var) in problem.vars.iter().enumerate() {
        if col_owner[j].is_none() {
            let dot = unproj_row_dot.get(&j).copied().unwrap_or(Rat128::ZERO);
            bound = bound.checked_add(unprojected_rc_term(problem, var, dot)?)?;
        }
    }

    let safe_min_f64 = bound.to_f64_down();
    let lattice_min_f64 = detect_exact_obj_lattice(problem)
        .and_then(|lat| {
            let step = Rat128::from_f64_exact(lat.step)?;
            let offset = Rat128::from_f64_exact(lat.offset)?;
            Some(
                bound
                    .ceil_to_lattice(step, offset)?
                    .to_f64_down()
                    .max(safe_min_f64),
            )
        })
        .unwrap_or(safe_min_f64);
    Some(CheckedPriceBound {
        exact_min_bound: bound,
        safe_min_f64,
        lattice_min_f64,
        safe_orig_f64: from_min_val(problem.obj_sense, lattice_min_f64),
        prices_used,
    })
}

// ---------- Projected model builder ----------

fn rat_to_f64_checked(r: Rat128) -> Option<f64> {
    let f = (r.num() as f64) / (r.den() as f64);
    if !f.is_finite() {
        return None;
    }
    let scale = 1.0 + f.abs();
    if let Some(back) = Rat128::from_f64_exact(f) {
        if back == r {
            return Some(f);
        }
        let diff = back.checked_sub(r)?;
        let diff_f = (diff.num() as f64).abs() / (diff.den() as f64);
        (diff_f <= 1e-12 * scale).then_some(f)
    } else {
        ((f - r.to_f64_down()).abs() <= 1e-12 * scale).then_some(f)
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
        let orig_cost = match sense {
            ObjSense::Minimize => cfg.min_cost,
            ObjSense::Maximize => cfg.min_cost.checked_neg()?,
        };
        count_objs.push(rat_to_f64_checked(orig_cost)?);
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
    let old_nnz: usize = plan
        .blocks
        .iter()
        .map(|blk| {
            let loc: usize = blk
                .local_rows
                .iter()
                .map(|&r| problem.rows[r].vals.iter().filter(|&&v| v != 0.0).count())
                .sum();
            let ext: usize = blk.ext_row_coeffs.iter().map(|(_, t)| t.len()).sum();
            loc + ext
        })
        .sum();
    let new_nnz = plan.count_slots.len() + plan.ext_row_terms.values().map(Vec::len).sum::<usize>();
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

fn build_base_reduced_layout(
    problem: &MipProblem,
    selected: &[FamilyPlan],
) -> Option<ReducedModelLayout> {
    let (n, m) = (problem.num_vars(), problem.num_rows());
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

    let mut orig_to_reduced = vec![None; n];
    let mut reduced_to_orig = Vec::new();
    let mut reduced_vars = Vec::new();
    for (j, var) in problem.vars.iter().enumerate() {
        if col_projected[j] && slot_spec[j].is_none() {
            continue;
        }
        orig_to_reduced[j] = Some(reduced_vars.len());
        reduced_to_orig.push(j);
        reduced_vars.push(match slot_spec[j] {
            Some((fam_m, obj)) => Variable {
                name: var.name.clone(),
                var_type: VarType::Integer,
                lb: 0.0,
                ub: fam_m as f64,
                obj,
            },
            None => var.clone(),
        });
    }
    let cols_removed = n.saturating_sub(reduced_vars.len());

    let cap = m.saturating_sub(rows_removed) + selected.len();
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
            if a != 0.0 && !col_projected[j] {
                r_cols.push(ColIdx(orig_to_reduced[j]? as u32));
                r_vals.push(a);
            }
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
            rows_removed += 1;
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

fn append_family_projection(
    fam_idx: usize,
    plan: FamilyPlan,
    layout: &mut ReducedModelLayout,
    postsolve_ops: &mut Vec<PostsolveOp>,
    complete_blocks: &mut Vec<CompleteBlockTable>,
) -> Option<()> {
    let fam_m = plan.blocks.len() as f64;
    let card_cols: Vec<ColIdx> = plan
        .count_slots
        .iter()
        .map(|&s| layout.orig_to_reduced[s].map(|rj| ColIdx(rj as u32)))
        .collect::<Option<Vec<_>>>()?;
    layout.reduced_rows.push(ConstraintRow {
        name: format!("__bp_card_{fam_idx}"),
        sense: RowSense::Eq,
        lhs: fam_m,
        rhs: fam_m,
        vals: vec![1.0_f64; card_cols.len()],
        cols: card_cols,
    });
    layout.reduced_to_pre_proj_row.push(None);
    let config_ext_contribs = plan.blocks[0]
        .configs
        .iter()
        .map(|c| c.ext_contrib.clone())
        .collect();
    let mut witness_tables = Vec::with_capacity(plan.blocks.len());
    for blk in plan.blocks {
        witness_tables.push(BlockWitnessTable {
            orig_cols: blk.block_cols.clone(),
            witnesses: blk
                .witnesses
                .iter()
                .flat_map(|w| w.iter().copied())
                .collect(),
            ext_row_coeffs: blk.ext_row_coeffs.clone(),
        });
        complete_blocks.push(blk);
    }
    postsolve_ops.push(PostsolveOp::BlockProjection(BlockProjectionOp {
        count_slots: plan.count_slots,
        blocks: witness_tables,
        config_ext_contribs,
    }));
    Some(())
}

fn rebuild_projected_problem(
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
            Some((family_nnz_delta(problem, &plan), plan))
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
    let (mut postsolve_ops, mut complete_blocks) = (Vec::with_capacity(selected.len()), Vec::new());
    for (fam_idx, plan) in selected.into_iter().enumerate() {
        append_family_projection(
            fam_idx,
            plan,
            &mut layout,
            &mut postsolve_ops,
            &mut complete_blocks,
        )?;
    }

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
    Some(BlockProjStep {
        reduced,
        map: PresolveMap {
            orig_num_vars: problem.num_vars(),
            reduced_to_orig: layout.reduced_to_orig,
            fixed_values: vec![None; problem.num_vars()],
            postsolve_ops,
        },
        metrics,
        cert_data: BlockProjectionCertData {
            pre_proj_problem: problem.clone(),
            complete_blocks,
            reduced_to_pre_proj_row: layout.reduced_to_pre_proj_row,
            obj_scale: None,
        },
    })
}

// ---------- Presolve stage integration ----------

fn remap_cert_after_cleanup(
    cert: &BlockProjectionCertData,
    pre_cleanup: &MipProblem,
    post_cleanup: &MipProblem,
) -> BlockProjectionCertData {
    let same = pre_cleanup.num_rows() == post_cleanup.num_rows()
        && pre_cleanup
            .rows
            .iter()
            .zip(&post_cleanup.rows)
            .all(|(a, b)| a.name == b.name);
    let reduced_to_pre_proj_row = if same {
        cert.reduced_to_pre_proj_row.clone()
    } else {
        let mut by_name: BTreeMap<&str, Option<usize>> = BTreeMap::new();
        for (red_r, row) in pre_cleanup.rows.iter().enumerate() {
            let target = cert.reduced_to_pre_proj_row.get(red_r).copied().flatten();
            by_name
                .entry(row.name.as_str())
                .and_modify(|s| *s = None)
                .or_insert(target);
        }
        post_cleanup
            .rows
            .iter()
            .map(|r| by_name.get(r.name.as_str()).copied().flatten())
            .collect()
    };
    BlockProjectionCertData {
        pre_proj_problem: cert.pre_proj_problem.clone(),
        complete_blocks: cert.complete_blocks.clone(),
        reduced_to_pre_proj_row,
        obj_scale: cert.obj_scale,
    }
}

pub(super) fn apply_block_projection_stage(
    problem: &MipProblem,
    mut out: PresolveOutput,
    budget: Budget,
    toggles: &SolverToggles,
) -> PresolveOutput {
    if !toggles.is_enabled(Component::BlockProjection)
        || out.status != PresolveStatus::Reduced
        || budget.is_time_exceeded()
    {
        return out;
    }
    let t0 = Timer::start();
    let outcome = project_small_blocks(&out.reduced, &toggles.block_projection_config(), budget);
    let elapsed_s = t0.elapsed_s();

    let step = match outcome {
        BlockProjOutcome::Infeasible => {
            record_stage_pass(&mut out.stats, "block_projection", None, elapsed_s);
            return infeasible_output(problem, out.orig_lb, out.orig_ub, out.stats);
        }
        BlockProjOutcome::NoChange(_) => {
            record_stage_pass(&mut out.stats, "block_projection", None, elapsed_s);
            return out;
        }
        BlockProjOutcome::Projected(s) => *s,
    };

    let cleanup_enabled = toggles.is_enabled(Component::RowAggregationCleanup);
    let pre_fallback = cleanup_enabled.then(|| out.clone());
    commit_stage_step(
        problem,
        &mut out,
        "block_projection",
        &step.map,
        step.reduced,
        (
            step.metrics.cols_removed,
            step.metrics.rows_removed,
            step.metrics.nnz_delta,
        ),
        elapsed_s,
    );
    out.block_proj_cert = Some(Arc::new(step.cert_data));

    if !cleanup_enabled || budget.is_time_exceeded() {
        return out;
    }

    let pre_cleanup_reduced = out.reduced.clone();
    let saved_cert = out.block_proj_cert.clone();
    let cleanup = run_stage_cleanup_presolve(&out, budget, toggles);

    match cleanup.status {
        PresolveStatus::Infeasible => {
            merge_presolve_stats(&mut out.stats, &cleanup.stats);
            infeasible_output(problem, out.orig_lb, out.orig_ub, out.stats)
        }
        PresolveStatus::Solved => finish_cleanup_solved(problem, out, cleanup, pre_fallback),
        PresolveStatus::Reduced => {
            let mut cleaned = finish_cleanup_reduced(problem, out, cleanup);
            cleaned.block_proj_cert = saved_cert.map(|cert| {
                Arc::new(remap_cert_after_cleanup(
                    &cert,
                    &pre_cleanup_reduced,
                    &cleaned.reduced,
                ))
            });
            cleaned
        }
    }
}
