//! Pre-LP constructive and repair packing incumbent heuristic.
//!
//! Recognizes exact unit-cost binary bin-packing submodels on the presolved problem,
//! delegates anonymous BFD, bounded lightest-`k`-into-`(k-1)` iterative DFS repair,
//! bounded augmenting-path matching, and direct physical-bin placement to
//! `packing_heur_solve`, and verifies every candidate against the unmodified original
//! `MipProblem` after exact postsolve unmapping.
//!
//! Pure incumbent generator: never prunes, strengthens bounds, or declares infeasibility.

use crate::budget::Budget;
use crate::presolve::PresolveMap;
use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType};
use crate::search::heuristics::verify_original_solution;
use crate::search::packing_heur_solve::{
    anonymous_bfd, direct_physical_placement, match_packs_to_bins, repair_lightest_k,
};

pub(super) const ZERO_BITS: u64 = 0.0_f64.to_bits();
const ONE_BITS: u64 = 1.0_f64.to_bits();

/// Independent deterministic bounds for the pre-LP packing incumbent heuristic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackingConfig {
    pub max_repack_k: usize,
    pub max_dfs_visits: usize,
    pub max_dfs_depth: usize,
    pub max_matching_edge_scans: usize,
    pub max_work_units: u64,
    pub max_items: usize,
    pub max_bins: usize,
}

impl Default for PackingConfig {
    fn default() -> Self {
        Self {
            max_repack_k: 18,
            max_dfs_visits: 2_000,
            max_dfs_depth: 256,
            max_matching_edge_scans: 200_000,
            max_work_units: 2_000_000,
            max_items: 50_000,
            max_bins: 50_000,
        }
    }
}

pub(super) struct PackingModel {
    pub(super) num_items: usize,
    pub(super) num_bins: usize,
    pub(super) capacity: f64,
    pub(super) bin_open_col: Vec<usize>,
    pub(super) item_weight: Vec<f64>,
    pub(super) eligible_bins: Vec<Vec<(usize, usize)>>,
}

struct ColMeta {
    total_deg: Vec<u32>,
    item_count: Vec<u32>,
    bin_count: Vec<u32>,
    item_idx: Vec<usize>,
    bin_idx: Vec<usize>,
    weight: Vec<f64>,
    is_open: Vec<bool>,
}

enum RowKind {
    Item,
    Capacity {
        open_col: usize,
        capacity: f64,
        sign: f64,
    },
}

#[inline]
pub(super) fn canonical_f64_bits(v: f64) -> u64 {
    if v == 0.0 { ZERO_BITS } else { v.to_bits() }
}

fn validate_reduced_header_and_vars(
    reduced: &MipProblem,
    budget: Budget,
    cfg: PackingConfig,
) -> bool {
    if reduced.obj_sense != ObjSense::Minimize
        || !reduced.obj_offset.is_finite()
        || reduced.num_vars() < 2
        || reduced.num_rows() < 2
        || cfg.max_items == 0
        || cfg.max_bins == 0
    {
        return false;
    }
    for (idx, var) in reduced.vars.iter().enumerate() {
        if idx.is_multiple_of(256) {
            crate::work::add(256.min((reduced.vars.len() - idx) as u64));
            if budget.is_time_exceeded() {
                return false;
            }
        }
        if var.var_type != VarType::Binary
            || !var.lb.is_finite()
            || canonical_f64_bits(var.lb) != ZERO_BITS
            || var.ub.to_bits() != ONE_BITS
            || !var.obj.is_finite()
        {
            return false;
        }
    }
    true
}

fn classify_row(
    row: &ConstraintRow,
    num_vars: usize,
    seen_row: &mut [usize],
    row_id: usize,
) -> Option<RowKind> {
    if row.cols.len() != row.vals.len()
        || row.lhs.is_nan()
        || row.rhs.is_nan()
        || row.cols.is_empty()
    {
        return None;
    }
    for (&col, &val) in row.cols.iter().zip(row.vals.iter()) {
        let c = col.as_usize();
        if c >= num_vars || !val.is_finite() || seen_row[c] == row_id {
            return None;
        }
        seen_row[c] = row_id;
    }

    if row.sense == RowSense::Eq
        && row.lhs.to_bits() == ONE_BITS
        && row.rhs.to_bits() == ONE_BITS
        && row.vals.iter().all(|&a| a.to_bits() == ONE_BITS)
    {
        return Some(RowKind::Item);
    }

    let sign = if row.sense == RowSense::Le
        && row.lhs == f64::NEG_INFINITY
        && canonical_f64_bits(row.rhs) == ZERO_BITS
    {
        1.0
    } else if row.sense == RowSense::Ge
        && canonical_f64_bits(row.lhs) == ZERO_BITS
        && row.rhs == f64::INFINITY
    {
        -1.0
    } else {
        return None;
    };

    let mut open_entry: Option<(usize, f64)> = None;
    let mut weight_count = 0usize;
    for (&col, &raw_val) in row.cols.iter().zip(row.vals.iter()) {
        let v = sign * raw_val;
        if v < 0.0 {
            if open_entry.is_some() {
                return None;
            }
            let cap = -v;
            if !cap.is_finite() || cap <= 0.0 {
                return None;
            }
            open_entry = Some((col.as_usize(), cap));
        } else if v > 0.0 {
            weight_count += 1;
        } else {
            return None;
        }
    }
    let (open_col, capacity) = open_entry?;
    (weight_count >= 1).then_some(RowKind::Capacity {
        open_col,
        capacity,
        sign,
    })
}

fn recognize_packing_model(
    reduced: &MipProblem,
    budget: Budget,
    cfg: PackingConfig,
) -> Option<PackingModel> {
    if !validate_reduced_header_and_vars(reduced, budget, cfg) {
        return None;
    }
    let n = reduced.num_vars();
    let mut seen_row = vec![usize::MAX; n];
    let mut meta = ColMeta {
        total_deg: vec![0u32; n],
        item_count: vec![0u32; n],
        bin_count: vec![0u32; n],
        item_idx: vec![0usize; n],
        bin_idx: vec![0usize; n],
        weight: vec![0.0_f64; n],
        is_open: vec![false; n],
    };
    let mut num_items = 0usize;
    let mut bin_open_col = Vec::new();
    let mut common_cap: Option<(f64, u64)> = None;

    for (row_id, row) in reduced.rows.iter().enumerate() {
        crate::work::add(row.cols.len().max(1) as u64);
        if row_id.is_multiple_of(64) && budget.is_time_exceeded() {
            return None;
        }
        if row.sense == RowSense::Free {
            continue;
        }
        match classify_row(row, n, &mut seen_row, row_id)? {
            RowKind::Item => {
                if num_items >= cfg.max_items {
                    return None;
                }
                let item = num_items;
                num_items += 1;
                for &col in &row.cols {
                    let c = col.as_usize();
                    meta.total_deg[c] = meta.total_deg[c].saturating_add(1);
                    meta.item_count[c] = meta.item_count[c].saturating_add(1);
                    meta.item_idx[c] = item;
                }
            }
            RowKind::Capacity {
                open_col,
                capacity,
                sign,
            } => {
                if bin_open_col.len() >= cfg.max_bins || meta.is_open[open_col] {
                    return None;
                }
                let cap_bits = canonical_f64_bits(capacity);
                match common_cap {
                    None => common_cap = Some((capacity, cap_bits)),
                    Some((_, prev_bits)) if prev_bits == cap_bits => {}
                    Some(_) => return None,
                }
                let bin = bin_open_col.len();
                bin_open_col.push(open_col);
                meta.is_open[open_col] = true;
                for (&col, &raw_val) in row.cols.iter().zip(row.vals.iter()) {
                    let c = col.as_usize();
                    meta.total_deg[c] = meta.total_deg[c].saturating_add(1);
                    if c != open_col {
                        meta.bin_count[c] = meta.bin_count[c].saturating_add(1);
                        meta.bin_idx[c] = bin;
                        meta.weight[c] = sign * raw_val;
                    }
                }
            }
        }
    }

    let (capacity, _) = common_cap?;
    let num_bins = bin_open_col.len();
    if num_items == 0 || num_bins == 0 {
        return None;
    }
    for &open_col in &bin_open_col {
        if meta.total_deg[open_col] != 1 || reduced.vars[open_col].obj.to_bits() != ONE_BITS {
            return None;
        }
    }

    collect_eligible_edges(reduced, &meta, num_items, bin_open_col, capacity, budget)
}

fn collect_eligible_edges(
    reduced: &MipProblem,
    meta: &ColMeta,
    num_items: usize,
    bin_open_col: Vec<usize>,
    capacity: f64,
    budget: Budget,
) -> Option<PackingModel> {
    let mut item_weight = vec![0.0_f64; num_items];
    let mut item_weight_bits: Vec<Option<u64>> = vec![None; num_items];
    let mut eligible_bins: Vec<Vec<(usize, usize)>> = vec![Vec::new(); num_items];

    for (c, var) in reduced.vars.iter().enumerate() {
        if c.is_multiple_of(256) {
            crate::work::add(256.min((reduced.vars.len() - c) as u64));
            if budget.is_time_exceeded() {
                return None;
            }
        }
        if meta.is_open[c]
            || canonical_f64_bits(var.obj) != ZERO_BITS
            || meta.total_deg[c] != 2
            || meta.item_count[c] != 1
            || meta.bin_count[c] != 1
        {
            continue;
        }
        let item = meta.item_idx[c];
        let bin = meta.bin_idx[c];
        let w = meta.weight[c];
        if !w.is_finite() || w <= 0.0 || w > capacity {
            return None;
        }
        let w_bits = canonical_f64_bits(w);
        match item_weight_bits[item] {
            None => {
                item_weight_bits[item] = Some(w_bits);
                item_weight[item] = w;
            }
            Some(prev) if prev == w_bits => {}
            Some(_) => return None,
        }
        eligible_bins[item].push((bin, c));
    }

    for (item, edges) in eligible_bins.iter_mut().enumerate() {
        if item.is_multiple_of(64) && budget.is_time_exceeded() {
            return None;
        }
        if edges.is_empty() {
            return None;
        }
        crate::work::add(edges.len() as u64);
        edges.sort_unstable();
        edges.dedup_by_key(|entry| entry.0);
    }

    Some(PackingModel {
        num_items,
        num_bins: bin_open_col.len(),
        capacity,
        bin_open_col,
        item_weight,
        eligible_bins,
    })
}

fn build_and_verify_candidate(
    orig_problem: &MipProblem,
    reduced: &MipProblem,
    map: &PresolveMap,
    model: &PackingModel,
    item_bin: &[usize],
) -> Option<(f64, Vec<f64>)> {
    let mut x_red = vec![0.0_f64; reduced.num_vars()];
    for (item, &bin) in item_bin.iter().enumerate() {
        let idx = model.eligible_bins[item]
            .binary_search_by_key(&bin, |&(b, _)| b)
            .ok()?;
        let edge_col = model.eligible_bins[item][idx].1;
        x_red[edge_col] = 1.0;
        x_red[model.bin_open_col[bin]] = 1.0;
    }
    let orig_vals = map.try_unmap_solution(&x_red).ok()?;
    let orig_obj = verify_original_solution(orig_problem, &orig_vals)?;
    orig_obj.is_finite().then_some((orig_obj, orig_vals))
}

/// Attempts to construct and verify a feasible packing incumbent on `reduced`, returning
/// `(orig_obj, orig_solution)` verified against `orig_problem`.
#[must_use]
pub fn try_packing_incumbent(
    orig_problem: &MipProblem,
    reduced: &MipProblem,
    map: &PresolveMap,
    budget: Budget,
    cfg: PackingConfig,
) -> Option<(f64, Vec<f64>)> {
    let local_budget = budget.sub_budget_with_work(budget.remaining_secs(), cfg.max_work_units);
    if local_budget.is_time_exceeded() {
        return None;
    }
    let model = recognize_packing_model(reduced, local_budget, cfg)?;
    let greedy_packs = anonymous_bfd(&model, local_budget)?;
    let improved_packs = repair_lightest_k(&model, &greedy_packs, local_budget, cfg);

    let mut edge_scans = 0usize;
    let item_bin = improved_packs
        .as_deref()
        .and_then(|packs| match_packs_to_bins(&model, packs, &mut edge_scans, local_budget, cfg))
        .or_else(|| match_packs_to_bins(&model, &greedy_packs, &mut edge_scans, local_budget, cfg))
        .or_else(|| direct_physical_placement(&model, local_budget))?;

    build_and_verify_candidate(orig_problem, reduced, map, &model, &item_bin)
}

/// Convenience wrapper calling [`try_packing_incumbent`] with [`PackingConfig::default()`].
#[must_use]
pub fn try_packing_incumbent_default(
    orig_problem: &MipProblem,
    reduced: &MipProblem,
    map: &PresolveMap,
    budget: Budget,
) -> Option<(f64, Vec<f64>)> {
    try_packing_incumbent(orig_problem, reduced, map, budget, PackingConfig::default())
}
