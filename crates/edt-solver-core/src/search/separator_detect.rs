//! Cheap screening and verified graph-coloring model extraction for separator decomposition.

use crate::budget::Budget;
use crate::problem::{ConstraintRow, MipProblem, RowSense, VarType, Variable};
use crate::reformulate::lattice::to_min_val;
use crate::reformulate::rational::Rat128;
use crate::search::separator_detect_fixed::{
    build_rest_defaults, build_verified_graph, extract_fixed_k_coloring_model,
};
use std::collections::BTreeMap;

pub(super) const MAX_COLORS: usize = 64;
pub(super) const MAX_CLIQUE_ROW_LEN: usize = 64;
pub(super) const MAX_DETECT_VERTS: usize = 100_000;
pub(super) const MAX_DETECT_EDGES: usize = 1_000_000;

/// Verified symmetric coloring submodel extracted from a presolved `MipProblem`.
#[derive(Debug, Clone)]
pub struct ColoringModel {
    pub num_colors: usize,
    pub color_cols: Vec<usize>,
    pub color_cost: Rat128,
    pub num_verts: usize,
    pub x_cols: Vec<Vec<usize>>,
    pub choice_rows: Vec<usize>,
    pub act_rows: Vec<Vec<usize>>,
    pub adj: Vec<Vec<usize>>,
    pub edge_witnesses: Vec<((u32, u32), Vec<usize>)>,
    pub max_raw_clique: usize,
    pub rest_default_vals: Vec<(usize, f64)>,
}

impl ColoringModel {
    /// Looks up the `K` raw MIP conflict witness row indices for verified edge `(u, v)`.
    #[must_use]
    pub fn find_edge_witnesses(&self, u: usize, v: usize) -> Option<&[usize]> {
        let key = if u < v {
            (u as u32, v as u32)
        } else {
            (v as u32, u as u32)
        };
        self.edge_witnesses
            .binary_search_by_key(&key, |&(edge, _)| edge)
            .ok()
            .map(|idx| self.edge_witnesses[idx].1.as_slice())
    }
}

const ONE_BITS: u64 = 1.0_f64.to_bits();
const NEG_ONE_BITS: u64 = (-1.0_f64).to_bits();

#[inline]
pub(super) fn is_exact_one(val: f64) -> bool {
    val.to_bits() == ONE_BITS
}

#[inline]
pub(super) fn is_exact_neg_one(val: f64) -> bool {
    val.to_bits() == NEG_ONE_BITS
}

#[inline]
pub(super) fn is_bin_01(var: &Variable) -> bool {
    var.var_type == VarType::Binary && var.lb == 0.0 && is_exact_one(var.ub)
}

#[inline]
pub(super) fn normalized_le_bound(row: &ConstraintRow) -> Option<(f64, f64)> {
    match row.sense {
        RowSense::Le if row.rhs.is_finite() => Some((1.0, row.rhs)),
        RowSense::Ge if row.lhs.is_finite() => Some((-1.0, -row.lhs)),
        _ => None,
    }
}

fn is_screen_choice_row(row: &ConstraintRow, vars: &[Variable]) -> bool {
    let len = row.cols.len();
    if !(2..=MAX_COLORS).contains(&len) || len != row.vals.len() {
        return false;
    }
    let sign = match row.sense {
        RowSense::Eq if is_exact_one(row.lhs) && is_exact_one(row.rhs) => 1.0,
        RowSense::Ge if is_exact_one(row.lhs) => 1.0,
        RowSense::Le if is_exact_neg_one(row.rhs) => -1.0,
        _ => return false,
    };
    row.cols.iter().zip(row.vals.iter()).all(|(&col, &val)| {
        let idx = col.as_usize();
        idx < vars.len()
            && is_exact_one(sign * val)
            && is_bin_01(&vars[idx])
            && vars[idx].obj == 0.0
    })
}

fn is_screen_conflict_row(row: &ConstraintRow, vars: &[Variable]) -> bool {
    let len = row.cols.len();
    if !(2..=MAX_CLIQUE_ROW_LEN + 1).contains(&len) || len != row.vals.len() {
        return false;
    }
    let Some((sign, rhs)) = normalized_le_bound(row) else {
        return false;
    };
    let is_zero = rhs == 0.0;
    let is_one = is_exact_one(rhs);
    if (!is_zero && !is_one) || (is_zero && len < 3) || (is_one && len > MAX_CLIQUE_ROW_LEN) {
        return false;
    }
    let mut neg_ones = 0usize;
    let mut pos_ones = 0usize;
    for (&col, &raw_v) in row.cols.iter().zip(row.vals.iter()) {
        let idx = col.as_usize();
        if idx >= vars.len() {
            return false;
        }
        let val = sign * raw_v;
        if is_zero && is_exact_neg_one(val) && is_bin_01(&vars[idx]) {
            neg_ones += 1;
        } else if is_exact_one(val) && is_bin_01(&vars[idx]) {
            pos_ones += 1;
        } else if !(val > 0.0 && vars[idx].lb >= 0.0) {
            return false;
        }
    }
    pos_ones >= 2 && (!is_zero || neg_ones == 1)
}

/// Fast O(m) pre-screen that rejects non-coloring models in microseconds.
#[must_use]
pub fn passes_cheap_screen(reduced: &MipProblem, budget: Budget) -> bool {
    let n = reduced.num_vars();
    let m = reduced.num_rows();
    if n < 6 || m < 4 || !reduced.obj_offset.is_finite() {
        return false;
    }
    let mut pos_bin = 0usize;
    let mut any_nonzero_obj = false;
    for (idx, var) in reduced.vars.iter().enumerate() {
        if idx.is_multiple_of(256) {
            crate::work::add(256.min((n - idx) as u64));
            if budget.is_stopped() {
                return false;
            }
        }
        if var.obj != 0.0 {
            any_nonzero_obj = true;
        }
        if is_bin_01(var) && to_min_val(reduced.obj_sense, var.obj) > 0.0 {
            pos_bin += 1;
            if pos_bin >= 2 {
                break;
            }
        }
    }
    if pos_bin < 2 && any_nonzero_obj {
        return false;
    }

    let mut cat_rows = 0usize;
    let mut conflict_rows = 0usize;
    for (r_idx, row) in reduced.rows.iter().enumerate() {
        if r_idx.is_multiple_of(128) {
            crate::work::add(128.min((m - r_idx) as u64));
            if budget.is_stopped() {
                return false;
            }
        }
        if cat_rows < 3 && is_screen_choice_row(row, &reduced.vars) {
            cat_rows += 1;
        } else if conflict_rows < 1 && is_screen_conflict_row(row, &reduced.vars) {
            conflict_rows += 1;
        }
        if cat_rows >= 3 && conflict_rows >= 1 {
            return true;
        }
    }
    false
}

struct ActRowRecord {
    row_idx: usize,
    act_col: usize,
    pos_cols: Vec<usize>,
}

fn parse_activation_row(
    row: &ConstraintRow,
    vars: &[Variable],
    seen: &mut [usize],
    stamp: usize,
) -> Option<(usize, Vec<usize>)> {
    let len = row.cols.len();
    if !(2..=MAX_CLIQUE_ROW_LEN + 1).contains(&len) || len != row.vals.len() {
        return None;
    }
    let (sign, rhs) = normalized_le_bound(row)?;
    if rhs != 0.0 {
        return None;
    }
    let mut act_col: Option<usize> = None;
    let mut pos_cols = Vec::with_capacity(len - 1);
    for (&col, &raw_v) in row.cols.iter().zip(row.vals.iter()) {
        let idx = col.as_usize();
        if idx >= vars.len() || seen[idx] == stamp {
            return None;
        }
        seen[idx] = stamp;
        let val = sign * raw_v;
        if is_exact_neg_one(val) {
            if act_col.is_some() || !is_bin_01(&vars[idx]) {
                return None;
            }
            act_col = Some(idx);
        } else if is_exact_one(val) && is_bin_01(&vars[idx]) {
            pos_cols.push(idx);
        } else if !(val > 0.0 && vars[idx].lb >= 0.0) {
            return None;
        }
    }
    let act = act_col?;
    (!pos_cols.is_empty()).then_some((act, pos_cols))
}

fn select_color_group(
    reduced: &MipProblem,
    act_rows: &[ActRowRecord],
) -> Option<(Rat128, Vec<usize>)> {
    let mut col_hits: BTreeMap<usize, usize> = BTreeMap::new();
    for rec in act_rows {
        *col_hits.entry(rec.act_col).or_insert(0) += 1;
    }
    let mut by_cost: BTreeMap<Rat128, (usize, Vec<usize>)> = BTreeMap::new();
    for (col, hits) in col_hits {
        let min_c = to_min_val(reduced.obj_sense, reduced.vars[col].obj);
        if let Some(r_cost) = Rat128::from_f64_exact(min_c)
            && r_cost.is_positive()
        {
            let entry = by_cost.entry(r_cost).or_insert_with(|| (0, Vec::new()));
            entry.0 += hits;
            entry.1.push(col);
        }
    }
    let mut best: Option<(usize, usize, Rat128, Vec<usize>)> = None;
    for (cost, (hits, mut cols)) in by_cost {
        if !(2..=MAX_COLORS).contains(&cols.len()) {
            continue;
        }
        cols.sort_unstable();
        let better = match &best {
            None => true,
            Some((b_hits, b_len, _, b_cols)) => {
                (hits, cols.len(), std::cmp::Reverse(cols[0]))
                    > (*b_hits, *b_len, std::cmp::Reverse(b_cols[0]))
            }
        };
        if better {
            best = Some((hits, cols.len(), cost, cols));
        }
    }
    best.map(|(_, _, cost, cols)| (cost, cols))
}

fn try_parse_choice_row(
    row: &ConstraintRow,
    k_colors: usize,
    eq_only: bool,
    vars: &[Variable],
    blocked: &[bool],
    seen: &mut [usize],
    stamp: usize,
) -> Option<Vec<usize>> {
    if row.cols.len() != k_colors || row.vals.len() != k_colors {
        return None;
    }
    let sign = match row.sense {
        RowSense::Eq if is_exact_one(row.lhs) && is_exact_one(row.rhs) => 1.0,
        RowSense::Ge if !eq_only && is_exact_one(row.lhs) => 1.0,
        RowSense::Le if !eq_only && is_exact_neg_one(row.rhs) => -1.0,
        _ => return None,
    };
    let mut cols = Vec::with_capacity(k_colors);
    for (&col, &raw_v) in row.cols.iter().zip(row.vals.iter()) {
        let idx = col.as_usize();
        if idx >= vars.len()
            || seen[idx] == stamp
            || blocked[idx]
            || !is_exact_one(sign * raw_v)
            || !is_bin_01(&vars[idx])
            || vars[idx].obj != 0.0
        {
            return None;
        }
        seen[idx] = stamp;
        cols.push(idx);
    }
    Some(cols)
}

struct VerifiedVertices {
    x_cols: Vec<Vec<usize>>,
    choice_rows: Vec<usize>,
    act_rows: Vec<Vec<usize>>,
    col_to_vk: Vec<Option<(u32, u16)>>,
}

fn extract_vertices(
    reduced: &MipProblem,
    color_cols: &[usize],
    act_recs: &[ActRowRecord],
    seen: &mut [usize],
    stamp: &mut usize,
) -> Option<VerifiedVertices> {
    let n = reduced.num_vars();
    let k_colors = color_cols.len();
    let mut blocked = vec![false; n];
    let mut col_to_cslot = vec![None; n];
    for (slot, &col) in color_cols.iter().enumerate() {
        blocked[col] = true;
        col_to_cslot[col] = Some(slot as u16);
    }

    let mut claimed = vec![false; n];
    let mut cand_choices: Vec<(usize, Vec<usize>)> = Vec::new();
    for eq_only in [true, false] {
        for (r_idx, row) in reduced.rows.iter().enumerate() {
            *stamp += 1;
            if let Some(cols) = try_parse_choice_row(
                row,
                k_colors,
                eq_only,
                &reduced.vars,
                &blocked,
                seen,
                *stamp,
            ) {
                for &col in &cols {
                    blocked[col] = true;
                    claimed[col] = true;
                }
                cand_choices.push((r_idx, cols));
            }
        }
    }
    cand_choices.sort_unstable_by_key(|&(r_idx, _)| r_idx);

    let mut col_slot = vec![u16::MAX; n];
    let mut col_act_row = vec![usize::MAX; n];
    let conflict_sentinel = u16::MAX - 1;
    for rec in act_recs {
        let Some(slot) = col_to_cslot[rec.act_col] else {
            continue;
        };
        for &col in &rec.pos_cols {
            if !claimed[col] {
                continue;
            }
            if col_slot[col] == u16::MAX {
                col_slot[col] = slot;
                col_act_row[col] = rec.row_idx;
            } else if col_slot[col] != slot {
                col_slot[col] = conflict_sentinel;
            }
        }
    }

    let mut x_cols = Vec::new();
    let mut choice_rows = Vec::new();
    let mut act_rows = Vec::new();
    let mut col_to_vk = vec![None; n];
    for (r_idx, cols) in cand_choices {
        let mut slot_cols = vec![usize::MAX; k_colors];
        let mut slot_acts = vec![usize::MAX; k_colors];
        let mut ok = true;
        for &col in &cols {
            let slot = col_slot[col];
            if slot >= k_colors as u16 || slot_cols[usize::from(slot)] != usize::MAX {
                ok = false;
                break;
            }
            slot_cols[usize::from(slot)] = col;
            slot_acts[usize::from(slot)] = col_act_row[col];
        }
        if !ok || x_cols.len() >= MAX_DETECT_VERTS {
            continue;
        }
        let v_id = x_cols.len() as u32;
        for (slot, &col) in slot_cols.iter().enumerate() {
            col_to_vk[col] = Some((v_id, slot as u16));
        }
        x_cols.push(slot_cols);
        choice_rows.push(r_idx);
        act_rows.push(slot_acts);
    }

    (x_cols.len() >= 3).then_some(VerifiedVertices {
        x_cols,
        choice_rows,
        act_rows,
        col_to_vk,
    })
}

fn collect_row_cliques(
    row: &ConstraintRow,
    vars: &[Variable],
    col_to_cslot: &[Option<u16>],
    col_to_vk: &[Option<(u32, u16)>],
    seen: &mut [usize],
    stamp: usize,
    out_cliques: &mut Vec<(u16, Vec<u32>)>,
) {
    let len = row.cols.len();
    if !(2..=MAX_CLIQUE_ROW_LEN + 1).contains(&len) || len != row.vals.len() {
        return;
    }
    let Some((sign, rhs)) = normalized_le_bound(row) else {
        return;
    };
    let need_act = rhs == 0.0;
    if !need_act && !is_exact_one(rhs) {
        return;
    }
    let mut act_slot: Option<u16> = None;
    let mut by_slot: BTreeMap<u16, Vec<u32>> = BTreeMap::new();
    for (&col, &raw_v) in row.cols.iter().zip(row.vals.iter()) {
        let idx = col.as_usize();
        if idx >= vars.len() || seen[idx] == stamp {
            return;
        }
        seen[idx] = stamp;
        let val = sign * raw_v;
        if need_act && is_exact_neg_one(val) {
            if act_slot.is_some() || col_to_cslot[idx].is_none() {
                return;
            }
            act_slot = col_to_cslot[idx];
        } else if is_exact_one(val) {
            if let Some((vert, slot)) = col_to_vk[idx] {
                by_slot.entry(slot).or_default().push(vert);
            } else if vars[idx].lb < 0.0 {
                return;
            }
        } else if !(val > 0.0 && vars[idx].lb >= 0.0) {
            return;
        }
    }
    let mut push_clique = |slot: u16, mut clique: Vec<u32>| {
        clique.sort_unstable();
        clique.dedup();
        if (2..=MAX_CLIQUE_ROW_LEN).contains(&clique.len()) {
            out_cliques.push((slot, clique));
        }
    };
    if need_act {
        if let Some(k_slot) = act_slot
            && let Some(clique) = by_slot.remove(&k_slot)
        {
            push_clique(k_slot, clique);
        }
    } else {
        for (slot, clique) in by_slot {
            push_clique(slot, clique);
        }
    }
}

/// Extracts a verified symmetric coloring submodel from `reduced`, or returns `None`.
#[must_use]
pub fn extract_coloring_model(reduced: &MipProblem, budget: Budget) -> Option<ColoringModel> {
    let num_vars = reduced.num_vars();
    let num_rows = reduced.num_rows();
    if num_vars < 6 || num_rows < 4 || !reduced.obj_offset.is_finite() {
        return None;
    }
    let mut seen = vec![0usize; num_vars];
    let mut stamp = 0usize;
    let mut act_recs = Vec::new();

    for (r_idx, row) in reduced.rows.iter().enumerate() {
        crate::work::add(row.cols.len().max(1) as u64);
        if r_idx.is_multiple_of(128) && budget.is_stopped() {
            return None;
        }
        stamp += 1;
        if let Some((act_col, pos_cols)) =
            parse_activation_row(row, &reduced.vars, &mut seen, stamp)
        {
            act_recs.push(ActRowRecord {
                row_idx: r_idx,
                act_col,
                pos_cols,
            });
        }
    }
    if act_recs.is_empty() {
        return extract_fixed_k_coloring_model(reduced, budget);
    }
    let Some((color_cost, color_cols)) = select_color_group(reduced, &act_recs) else {
        return extract_fixed_k_coloring_model(reduced, budget);
    };
    let k_colors = color_cols.len();
    let verts = extract_vertices(reduced, &color_cols, &act_recs, &mut seen, &mut stamp)?;
    let num_verts = verts.x_cols.len();

    let mut col_to_cslot = vec![None; num_vars];
    for (slot, &col) in color_cols.iter().enumerate() {
        col_to_cslot[col] = Some(slot as u16);
    }

    let mut raw_edges: Vec<(u32, u32, u16, usize)> = Vec::new();
    let mut cand_cliques: Vec<Vec<u32>> = Vec::new();
    let mut row_cliques = Vec::new();
    for (r_idx, row) in reduced.rows.iter().enumerate() {
        crate::work::add(row.cols.len().max(1) as u64);
        if r_idx.is_multiple_of(128) && budget.is_stopped() {
            return None;
        }
        stamp += 1;
        row_cliques.clear();
        collect_row_cliques(
            row,
            &reduced.vars,
            &col_to_cslot,
            &verts.col_to_vk,
            &mut seen,
            stamp,
            &mut row_cliques,
        );
        for (slot, clique) in row_cliques.drain(..) {
            let pairs = clique.len() * (clique.len() - 1) / 2;
            if raw_edges.len().saturating_add(pairs) > MAX_DETECT_EDGES.saturating_mul(k_colors) {
                return None;
            }
            for idx_a in 0..clique.len() {
                for idx_b in (idx_a + 1)..clique.len() {
                    raw_edges.push((clique[idx_a], clique[idx_b], slot, r_idx));
                }
            }
            if clique.len() >= 3 && slot == 0 {
                cand_cliques.push(clique);
            }
        }
    }

    crate::work::add(raw_edges.len() as u64);
    if budget.is_stopped() {
        return None;
    }
    let graph = build_verified_graph(num_verts, k_colors, raw_edges, &cand_cliques)?;
    let rest_default_vals = build_rest_defaults(reduced, &color_cols, &verts.col_to_vk);

    Some(ColoringModel {
        num_colors: k_colors,
        color_cols,
        color_cost,
        num_verts,
        x_cols: verts.x_cols,
        choice_rows: verts.choice_rows,
        act_rows: verts.act_rows,
        adj: graph.adj,
        edge_witnesses: graph.edge_witnesses,
        max_raw_clique: graph.max_raw_clique,
        rest_default_vals,
    })
}
