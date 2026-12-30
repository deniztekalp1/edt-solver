//! Complete small-block projection into integer configuration counts.
//!
//! Only blocks whose local feasible set is completely enumerated in exact `Rat128` arithmetic
//! produce a [`CompleteBlockTable`]. Incomplete enumerations produce [`IncompleteConfigPool`]
//! and are statically prevented from entering exact projection or rational price certification.

#[path = "block_proj_build.rs"]
mod build;
#[path = "block_proj_discover.rs"]
mod discover;
#[path = "block_proj_enum.rs"]
mod enum_block;

pub use enum_block::enumerate_block_complete;

use crate::budget::Budget;
use crate::presolve::postsolve::PresolveMap;
use crate::problem::MipProblem;
use crate::reformulate::Rat128;
use build::rebuild_projected_problem;
use discover::{DiscoveryContext, discover_candidate_blocks};
use enum_block::enumerate_candidate_block;
use std::collections::BTreeMap;

/// Resource and acceptance thresholds for complete small-block projection.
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
///
/// Can ONLY be constructed when full enumeration finishes without hitting any domain, config,
/// work, time, or numerical-ambiguity limit.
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
/// Intentionally distinct from [`CompleteBlockTable`] so incomplete pools cannot certify bounds.
#[derive(Debug, Clone)]
pub struct IncompleteConfigPool {
    pub block_cols: Vec<usize>,
    pub partial_configs: Vec<ProjectedConfig>,
}

/// Outcome of enumerating a single candidate block.
#[derive(Debug, Clone)]
pub enum BlockEnumResult {
    Complete(CompleteBlockTable),
    InfeasibleBlock,
    Incomplete(IncompleteConfigPool),
    Unsupported,
}

/// Counters reported by a block-projection pass.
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

/// Pre-projection certificate snapshot carried to root LP pricing for exact rational bound checks.
#[derive(Debug, Clone)]
pub struct BlockProjectionCertData {
    pub pre_proj_problem: MipProblem,
    pub complete_blocks: Vec<CompleteBlockTable>,
    /// For each row of the projected reduced problem, `Some(pre_proj_row)` if it corresponds to
    /// an original linking row, or `None` for synthesized family-cardinality rows.
    pub reduced_to_pre_proj_row: Vec<Option<usize>>,
    /// Active objective rescaling `(step, orig_offset)` when search runs on `ScaledSearchModels`.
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

/// Result of a successful block-projection transformation.
#[derive(Debug, Clone)]
pub struct BlockProjStep {
    pub reduced: MipProblem,
    pub map: PresolveMap,
    pub metrics: BlockProjMetrics,
    pub cert_data: BlockProjectionCertData,
}

/// Top-level outcome of running complete small-block projection on a `MipProblem`.
#[derive(Debug, Clone)]
pub enum BlockProjOutcome {
    NoChange(BlockProjMetrics),
    Projected(Box<BlockProjStep>),
    Infeasible,
}

/// Runs complete small-block projection on `problem` subject to deterministic work and nnz gates.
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
        || !discover::passes_cheap_screen(problem, cfg, budget)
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
            if fam.len() < 2 {
                return false;
            }
            let k_len = fam[0].configs.len();
            let total_orig_vars: usize = fam.iter().map(|b| b.block_cols.len()).sum();
            k_len >= 1 && k_len < total_orig_vars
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
