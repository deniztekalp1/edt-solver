//! Fixed-color (`Le 1` conflict layer) coloring extraction when presolve eliminates color activation vars.

use crate::budget::Budget;
use crate::problem::{ConstraintRow, MipProblem, RowSense};
use crate::reformulate::lattice::to_min_val;
use crate::reformulate::rational::Rat128;
use crate::search::separator_detect::{
    ColoringModel, MAX_CLIQUE_ROW_LEN, MAX_COLORS, MAX_DETECT_EDGES, MAX_DETECT_VERTS, is_bin_01,
    is_exact_neg_one, is_exact_one, normalized_le_bound,
};
use std::collections::{BTreeMap, VecDeque};

pub(super) struct VerifiedGraph {
    pub(super) adj: Vec<Vec<usize>>,
    pub(super) edge_witnesses: Vec<((u32, u32), Vec<usize>)>,
    pub(super) max_raw_clique: usize,
}

pub(super) fn build_verified_graph(
    num_verts: usize,
    num_colors: usize,
    mut raw_edges: Vec<(u32, u32, u16, usize)>,
    cand_cliques: &[Vec<u32>],
) -> Option<VerifiedGraph> {
    raw_edges.sort_unstable();
    let mut adj = vec![Vec::new(); num_verts];
    let mut edge_witnesses = Vec::new();
    let mut run_start = 0usize;
    while run_start < raw_edges.len() {
        let (vert_u, vert_v, _, _) = raw_edges[run_start];
        let mut run_end = run_start;
        let mut per_color = vec![usize::MAX; num_colors];
        let mut covered = 0usize;
        while run_end < raw_edges.len()
            && raw_edges[run_end].0 == vert_u
            && raw_edges[run_end].1 == vert_v
        {
            let slot = usize::from(raw_edges[run_end].2);
            if per_color[slot] == usize::MAX {
                per_color[slot] = raw_edges[run_end].3;
                covered += 1;
            }
            run_end += 1;
        }
        if covered == num_colors {
            adj[vert_u as usize].push(vert_v as usize);
            adj[vert_v as usize].push(vert_u as usize);
            edge_witnesses.push(((vert_u, vert_v), per_color));
        }
        run_start = run_end;
    }
    if edge_witnesses.is_empty() {
        return None;
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
    }
    let mut max_raw_clique = 2usize;
    for clique in cand_cliques {
        if clique.len() <= max_raw_clique {
            continue;
        }
        let all_present = (0..clique.len()).all(|idx_a| {
            ((idx_a + 1)..clique.len()).all(|idx_b| {
                edge_witnesses
                    .binary_search_by_key(&(clique[idx_a], clique[idx_b]), |&(edge, _)| edge)
                    .is_ok()
            })
        });
        if all_present {
            max_raw_clique = clique.len();
        }
    }
    Some(VerifiedGraph {
        adj,
        edge_witnesses,
        max_raw_clique,
    })
}

pub(super) fn build_rest_defaults(
    reduced: &MipProblem,
    color_cols: &[usize],
    col_to_vk: &[Option<(u32, u16)>],
) -> Vec<(usize, f64)> {
    let mut is_color = vec![false; reduced.num_vars()];
    for &col in color_cols {
        is_color[col] = true;
    }
    reduced
        .vars
        .iter()
        .enumerate()
        .filter(|&(idx, _)| !is_color[idx] && col_to_vk[idx].is_none())
        .map(|(idx, var)| {
            let min_c = to_min_val(reduced.obj_sense, var.obj);
            let val = if min_c >= 0.0 && var.lb.is_finite() {
                var.lb
            } else if min_c < 0.0 && var.ub.is_finite() {
                var.ub
            } else {
                0.0_f64.clamp(var.lb, var.ub)
            };
            (idx, val)
        })
        .collect()
}

fn parse_any_choice_row(
    row: &ConstraintRow,
    eq_only: bool,
    reduced: &MipProblem,
    claimed: &[bool],
    seen: &mut [usize],
    stamp: usize,
) -> Option<Vec<usize>> {
    let len = row.cols.len();
    if !(2..=MAX_COLORS).contains(&len) || len != row.vals.len() {
        return None;
    }
    let sign = match row.sense {
        RowSense::Eq if is_exact_one(row.lhs) && is_exact_one(row.rhs) => 1.0,
        RowSense::Ge if !eq_only && is_exact_one(row.lhs) => 1.0,
        RowSense::Le if !eq_only && is_exact_neg_one(row.rhs) => -1.0,
        _ => return None,
    };
    let mut cols = Vec::with_capacity(len);
    for (&col, &raw_v) in row.cols.iter().zip(row.vals.iter()) {
        let idx = col.as_usize();
        if idx >= reduced.num_vars()
            || seen[idx] == stamp
            || claimed[idx]
            || !is_exact_one(sign * raw_v)
            || !is_bin_01(&reduced.vars[idx])
        {
            return None;
        }
        seen[idx] = stamp;
        cols.push(idx);
    }
    Some(cols)
}

fn parse_le1_row_cols(
    row: &ConstraintRow,
    reduced: &MipProblem,
    var_to_cand: &[Option<usize>],
    seen: &mut [usize],
    stamp: usize,
) -> Option<Vec<usize>> {
    let len = row.cols.len();
    if !(2..=MAX_CLIQUE_ROW_LEN).contains(&len) || len != row.vals.len() {
        return None;
    }
    let (sign, rhs) = normalized_le_bound(row)?;
    if !is_exact_one(rhs) {
        return None;
    }
    let mut claimed_cols = Vec::new();
    for (&col, &raw_v) in row.cols.iter().zip(row.vals.iter()) {
        let idx = col.as_usize();
        if idx >= reduced.num_vars() || seen[idx] == stamp {
            return None;
        }
        seen[idx] = stamp;
        let val = sign * raw_v;
        if is_exact_one(val) {
            if var_to_cand[idx].is_some() {
                claimed_cols.push(idx);
            } else if reduced.vars[idx].lb < 0.0 {
                return None;
            }
        } else if !(val > 0.0 && reduced.vars[idx].lb >= 0.0) {
            return None;
        }
    }
    (claimed_cols.len() >= 2).then_some(claimed_cols)
}

fn assign_fixed_color_slots(
    num_vars: usize,
    k_colors: usize,
    cand_choices: &[(usize, Vec<usize>)],
    var_to_cand: &[Option<usize>],
    le1_rows: &[(usize, Vec<usize>)],
    col_to_le1: &[Vec<usize>],
) -> Vec<u16> {
    let mut col_slot = vec![u16::MAX; num_vars];
    let conflict_sentinel = u16::MAX - 1;
    let mut queue = VecDeque::new();
    for (_, cols) in cand_choices {
        if cols.iter().any(|&col| col_slot[col] != u16::MAX) {
            continue;
        }
        for (slot, &col) in cols.iter().enumerate() {
            col_slot[col] = slot as u16;
            queue.push_back(col);
        }
        while let Some(col) = queue.pop_front() {
            let slot = col_slot[col];
            if slot >= k_colors as u16 {
                continue;
            }
            let src_cand = var_to_cand[col];
            for &le_idx in &col_to_le1[col] {
                for &other in &le1_rows[le_idx].1 {
                    if other == col || var_to_cand[other] == src_cand {
                        continue;
                    }
                    if col_slot[other] == u16::MAX {
                        col_slot[other] = slot;
                        queue.push_back(other);
                    } else if col_slot[other] != slot {
                        col_slot[other] = conflict_sentinel;
                    }
                }
            }
        }
    }
    col_slot
}

struct FixedRawEdges {
    raw_edges: Vec<(u32, u32, u16, usize)>,
    cand_cliques: Vec<Vec<u32>>,
}

fn collect_fixed_raw_edges(
    k_colors: usize,
    le1_rows: Vec<(usize, Vec<usize>)>,
    col_to_vk: &[Option<(u32, u16)>],
) -> Option<FixedRawEdges> {
    let mut raw_edges: Vec<(u32, u32, u16, usize)> = Vec::new();
    let mut cand_cliques: Vec<Vec<u32>> = Vec::new();
    for (r_idx, cols) in le1_rows {
        let mut by_slot: BTreeMap<u16, Vec<u32>> = BTreeMap::new();
        for col in cols {
            if let Some((vert, slot)) = col_to_vk[col] {
                by_slot.entry(slot).or_default().push(vert);
            }
        }
        for (slot, mut clique) in by_slot {
            clique.sort_unstable();
            clique.dedup();
            if !(2..=MAX_CLIQUE_ROW_LEN).contains(&clique.len()) {
                continue;
            }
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
    Some(FixedRawEdges {
        raw_edges,
        cand_cliques,
    })
}

struct FixedVertices {
    x_cols: Vec<Vec<usize>>,
    choice_rows: Vec<usize>,
    col_to_vk: Vec<Option<(u32, u16)>>,
}

fn build_fixed_vertices(
    num_vars: usize,
    k_colors: usize,
    cand_choices: Vec<(usize, Vec<usize>)>,
    col_slot: &[u16],
) -> Option<FixedVertices> {
    let mut x_cols = Vec::new();
    let mut choice_rows = Vec::new();
    let mut col_to_vk = vec![None; num_vars];
    for (r_idx, cols) in cand_choices {
        let mut slot_cols = vec![usize::MAX; k_colors];
        let mut ok = true;
        for &col in &cols {
            let slot = col_slot[col];
            if slot >= k_colors as u16 || slot_cols[usize::from(slot)] != usize::MAX {
                ok = false;
                break;
            }
            slot_cols[usize::from(slot)] = col;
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
    }
    (x_cols.len() >= 3).then_some(FixedVertices {
        x_cols,
        choice_rows,
        col_to_vk,
    })
}

/// Extracts a fixed-`K` feasibility coloring model (no activation variables `c_k`) from `reduced`.
#[must_use]
pub(super) fn extract_fixed_k_coloring_model(
    reduced: &MipProblem,
    budget: Budget,
) -> Option<ColoringModel> {
    let num_vars = reduced.num_vars();
    let mut seen = vec![0usize; num_vars];
    let mut stamp = 0usize;
    let mut claimed = vec![false; num_vars];
    let mut by_len: BTreeMap<usize, Vec<(usize, Vec<usize>)>> = BTreeMap::new();

    for eq_only in [true, false] {
        for (r_idx, row) in reduced.rows.iter().enumerate() {
            if r_idx.is_multiple_of(128) && budget.is_stopped() {
                return None;
            }
            stamp += 1;
            if let Some(cols) =
                parse_any_choice_row(row, eq_only, reduced, &claimed, &mut seen, stamp)
            {
                for &col in &cols {
                    claimed[col] = true;
                }
                by_len.entry(cols.len()).or_default().push((r_idx, cols));
            }
        }
    }
    let (k_colors, mut cand_choices) = by_len
        .into_iter()
        .filter(|(_, rows)| rows.len() >= 3)
        .max_by_key(|&(k_len, ref rows)| (rows.len(), std::cmp::Reverse(k_len)))?;
    cand_choices.sort_unstable_by_key(|&(r_idx, _)| r_idx);

    let mut var_to_cand = vec![None; num_vars];
    for (ci, (_, cols)) in cand_choices.iter().enumerate() {
        for &col in cols {
            var_to_cand[col] = Some(ci);
        }
    }

    let mut le1_rows: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut col_to_le1: Vec<Vec<usize>> = vec![Vec::new(); num_vars];
    for (r_idx, row) in reduced.rows.iter().enumerate() {
        if r_idx.is_multiple_of(128) && budget.is_stopped() {
            return None;
        }
        stamp += 1;
        if let Some(cols) = parse_le1_row_cols(row, reduced, &var_to_cand, &mut seen, stamp) {
            let entry_idx = le1_rows.len();
            for &col in &cols {
                col_to_le1[col].push(entry_idx);
            }
            le1_rows.push((r_idx, cols));
        }
    }
    if le1_rows.is_empty() {
        return None;
    }

    let col_slot = assign_fixed_color_slots(
        num_vars,
        k_colors,
        &cand_choices,
        &var_to_cand,
        &le1_rows,
        &col_to_le1,
    );
    let verts = build_fixed_vertices(num_vars, k_colors, cand_choices, &col_slot)?;
    let raw = collect_fixed_raw_edges(k_colors, le1_rows, &verts.col_to_vk)?;
    let num_verts = verts.x_cols.len();
    let graph = build_verified_graph(num_verts, k_colors, raw.raw_edges, &raw.cand_cliques)?;
    let rest_default_vals = build_rest_defaults(reduced, &[], &verts.col_to_vk);
    Some(ColoringModel {
        num_colors: k_colors,
        color_cols: Vec::new(),
        color_cost: Rat128::ONE,
        num_verts,
        x_cols: verts.x_cols,
        choice_rows: verts.choice_rows,
        act_rows: Vec::new(),
        adj: graph.adj,
        edge_witnesses: graph.edge_witnesses,
        max_raw_clique: graph.max_raw_clique,
        rest_default_vals,
    })
}
