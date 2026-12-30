//! Independent certificate verification and exact rational bound replay for separator decomposition.

use crate::budget::Budget;
use crate::problem::{ConstraintRow, MipProblem, RowSense};
use crate::reformulate::lattice::to_min_val;
use crate::reformulate::rational::Rat128;
use crate::search::separator_detect::{is_bin_01, is_exact_neg_one, is_exact_one};
use std::collections::BTreeSet;

/// Raw MIP witness for one vertex in a non-`k`-colorable obstruction certificate.
#[derive(Debug, Clone)]
pub struct CertVertex {
    pub x_cols: Vec<usize>,
    pub choice_row: usize,
    pub act_rows: Vec<usize>,
}

/// Raw MIP witness for one undirected edge `(u, v)` (`u < v`) in an obstruction certificate.
#[derive(Debug, Clone)]
pub struct CertEdge {
    pub u: usize,
    pub v: usize,
    pub conflict_rows: Vec<usize>,
}

/// Self-contained certificate proving that any feasible solution needs at least `k + 1` colors.
#[derive(Debug, Clone)]
pub struct NonKColorableCert {
    pub num_colors: usize,
    pub color_cols: Vec<usize>,
    pub color_cost: Rat128,
    pub k: usize,
    pub sub_verts: Vec<CertVertex>,
    pub sub_edges: Vec<CertEdge>,
}

/// Independently verified outcome returned by [`verify_non_k_colorable_certificate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifiedColorBound {
    Infeasible,
    LowerBound {
        min_colors: usize,
        exact_min_bound: Rat128,
    },
}

fn row_no_duplicate_cols(row: &ConstraintRow, num_vars: usize) -> bool {
    if row.cols.len() != row.vals.len() {
        return false;
    }
    let mut seen = BTreeSet::new();
    for (&col, &val) in row.cols.iter().zip(row.vals.iter()) {
        let idx = col.as_usize();
        if idx >= num_vars || !val.is_finite() || !seen.insert(idx) {
            return false;
        }
    }
    true
}

fn row_proves_choice_ge_one(row: &ConstraintRow, x_cols: &[usize], num_vars: usize) -> bool {
    if row.cols.len() != x_cols.len() || !row_no_duplicate_cols(row, num_vars) {
        return false;
    }
    let sign = match row.sense {
        RowSense::Eq if is_exact_one(row.lhs) && is_exact_one(row.rhs) => 1.0,
        RowSense::Ge if is_exact_one(row.lhs) => 1.0,
        RowSense::Le if is_exact_neg_one(row.rhs) => -1.0,
        _ => return false,
    };
    let expected: BTreeSet<usize> = x_cols.iter().copied().collect();
    if expected.len() != x_cols.len() {
        return false;
    }
    row.cols
        .iter()
        .zip(row.vals.iter())
        .all(|(&col, &val)| expected.contains(&col.as_usize()) && is_exact_one(sign * val))
}

fn row_proves_le_zero_activation(
    row: &ConstraintRow,
    reduced: &MipProblem,
    c_col: usize,
    x_col: usize,
) -> bool {
    if !row_no_duplicate_cols(row, reduced.num_vars()) {
        return false;
    }
    let candidates: [(f64, f64); 2] = match row.sense {
        RowSense::Le => [(1.0, row.rhs), (0.0, f64::NAN)],
        RowSense::Ge => [(-1.0, -row.lhs), (0.0, f64::NAN)],
        RowSense::Eq => [(1.0, row.rhs), (-1.0, -row.lhs)],
        RowSense::Free => return false,
    };
    for (sign, rhs) in candidates {
        if sign == 0.0 || rhs != 0.0 {
            continue;
        }
        let mut saw_c = false;
        let mut saw_x = false;
        let mut ok = true;
        for (&col, &raw_v) in row.cols.iter().zip(row.vals.iter()) {
            let idx = col.as_usize();
            let val = sign * raw_v;
            if idx == c_col && is_exact_neg_one(val) {
                saw_c = true;
            } else if idx == x_col && is_exact_one(val) {
                saw_x = true;
            } else if !(val > 0.0 && reduced.vars[idx].lb >= 0.0) {
                ok = false;
                break;
            }
        }
        if ok && saw_c && saw_x {
            return true;
        }
    }
    false
}

fn row_proves_edge_conflict(
    row: &ConstraintRow,
    reduced: &MipProblem,
    c_col: Option<usize>,
    xu_col: usize,
    xv_col: usize,
) -> bool {
    if xu_col == xv_col || !row_no_duplicate_cols(row, reduced.num_vars()) {
        return false;
    }
    let candidates: [(f64, f64); 2] = match row.sense {
        RowSense::Le => [(1.0, row.rhs), (0.0, f64::NAN)],
        RowSense::Ge => [(-1.0, -row.lhs), (0.0, f64::NAN)],
        RowSense::Eq => [(1.0, row.rhs), (-1.0, -row.lhs)],
        RowSense::Free => return false,
    };
    for (sign, rhs) in candidates {
        let need_c = rhs == 0.0;
        if sign == 0.0 || (!need_c && !is_exact_one(rhs)) || (need_c && c_col.is_none()) {
            continue;
        }
        let (mut saw_c, mut saw_u, mut saw_v, mut ok) = (!need_c, false, false, true);
        for (&col, &raw_v) in row.cols.iter().zip(row.vals.iter()) {
            let idx = col.as_usize();
            let val = sign * raw_v;
            if need_c && Some(idx) == c_col && is_exact_neg_one(val) {
                saw_c = true;
            } else if idx == xu_col && is_exact_one(val) {
                saw_u = true;
            } else if idx == xv_col && is_exact_one(val) {
                saw_v = true;
            } else if !(val > 0.0 && reduced.vars[idx].lb >= 0.0) {
                ok = false;
                break;
            }
        }
        if ok && saw_c && saw_u && saw_v {
            return true;
        }
    }
    false
}

fn replay_is_non_k_colorable(
    adj: &[Vec<usize>],
    k_colors: usize,
    max_visits: usize,
    budget: Budget,
) -> bool {
    let n = adj.len();
    if n == 0 || k_colors == 0 || k_colors > 64 {
        return false;
    }
    let mut color = vec![usize::MAX; n];
    let mut stack: Vec<(usize, usize, usize)> = Vec::new();
    let pick_next = |col: &[usize]| -> Option<usize> {
        let mut best: Option<(u32, usize, std::cmp::Reverse<usize>, usize)> = None;
        for vert in 0..n {
            if col[vert] != usize::MAX {
                continue;
            }
            let mut mask = 0u64;
            for &nbr in &adj[vert] {
                if col[nbr] < 64 {
                    mask |= 1u64 << col[nbr];
                }
            }
            let key = (
                mask.count_ones(),
                adj[vert].len(),
                std::cmp::Reverse(vert),
                vert,
            );
            if best.is_none_or(|b| key > b) {
                best = Some(key);
            }
        }
        best.map(|(_, _, _, vert)| vert)
    };

    let Some(first) = pick_next(&color) else {
        return false;
    };
    stack.push((first, 0, 0));
    let mut visits = 0usize;

    while let Some((vert, next_c, used)) = stack.pop() {
        color[vert] = usize::MAX;
        let limit = (used + 1).min(k_colors);
        let mut cur_c = next_c;
        while cur_c < limit {
            let conflict = adj[vert].iter().any(|&nbr| color[nbr] == cur_c);
            cur_c += 1;
            if conflict {
                continue;
            }
            visits += 1;
            if visits.is_multiple_of(64) {
                crate::work::add(64);
                if budget.is_stopped() {
                    return false;
                }
            }
            if visits > max_visits {
                return false;
            }
            let chosen = cur_c - 1;
            color[vert] = chosen;
            let Some(next_v) = pick_next(&color) else {
                return false;
            };
            stack.push((vert, cur_c, used));
            stack.push((next_v, 0, used.max(chosen + 1)));
            break;
        }
    }
    true
}

fn compute_exact_other_box_min(
    reduced: &MipProblem,
    color_set: &BTreeSet<usize>,
) -> Option<Rat128> {
    let mut sum = Rat128::ZERO;
    for (col_idx, var) in reduced.vars.iter().enumerate() {
        if color_set.contains(&col_idx) {
            continue;
        }
        let c_min = to_min_val(reduced.obj_sense, var.obj);
        if c_min == 0.0 {
            continue;
        }
        let bound = if c_min > 0.0 { var.lb } else { var.ub };
        if !bound.is_finite() {
            return None;
        }
        let c_r = Rat128::from_f64_exact(c_min)?;
        let b_r = Rat128::from_f64_exact(bound)?;
        sum = sum.checked_add(c_r.checked_mul(b_r)?)?;
    }
    Some(sum)
}

fn verify_cert_vertices(
    reduced: &MipProblem,
    cert: &NonKColorableCert,
    color_set: &BTreeSet<usize>,
    fixed_feas: bool,
) -> bool {
    let num_vars = reduced.num_vars();
    let num_rows = reduced.num_rows();
    let k_colors = cert.num_colors;
    let mut used_x = BTreeSet::new();
    for vert in &cert.sub_verts {
        if vert.x_cols.len() != k_colors
            || (!fixed_feas && vert.act_rows.len() != k_colors)
            || vert.choice_row >= num_rows
        {
            return false;
        }
        for (slot, &x_col) in vert.x_cols.iter().enumerate() {
            if x_col >= num_vars
                || color_set.contains(&x_col)
                || !used_x.insert(x_col)
                || !is_bin_01(&reduced.vars[x_col])
            {
                return false;
            }
            if !fixed_feas {
                let act_r = vert.act_rows[slot];
                if act_r >= num_rows
                    || !row_proves_le_zero_activation(
                        &reduced.rows[act_r],
                        reduced,
                        cert.color_cols[slot],
                        x_col,
                    )
                {
                    return false;
                }
            }
        }
        if !row_proves_choice_ge_one(&reduced.rows[vert.choice_row], &vert.x_cols, num_vars) {
            return false;
        }
    }
    true
}

fn verify_cert_edges(reduced: &MipProblem, cert: &NonKColorableCert) -> Option<Vec<Vec<usize>>> {
    let num_rows = reduced.num_rows();
    let k_colors = cert.num_colors;
    let mut h_adj = vec![Vec::new(); cert.sub_verts.len()];
    for edge in &cert.sub_edges {
        if edge.u >= edge.v
            || edge.v >= cert.sub_verts.len()
            || edge.conflict_rows.len() != k_colors
        {
            return None;
        }
        for (slot, &row_idx) in edge.conflict_rows.iter().enumerate() {
            let c_col = cert.color_cols.get(slot).copied();
            if row_idx >= num_rows
                || !row_proves_edge_conflict(
                    &reduced.rows[row_idx],
                    reduced,
                    c_col,
                    cert.sub_verts[edge.u].x_cols[slot],
                    cert.sub_verts[edge.v].x_cols[slot],
                )
            {
                return None;
            }
        }
        h_adj[edge.u].push(edge.v);
        h_adj[edge.v].push(edge.u);
    }
    for nbrs in &mut h_adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }
    Some(h_adj)
}

/// Independently verifies a [`NonKColorableCert`] directly against `reduced` and replays exact non-`k`-colorability.
#[must_use]
pub fn verify_non_k_colorable_certificate(
    reduced: &MipProblem,
    cert: &NonKColorableCert,
    max_replay_visits: usize,
    budget: Budget,
) -> Option<VerifiedColorBound> {
    let num_vars = reduced.num_vars();
    let k_colors = cert.num_colors;
    let fixed_feas = cert.color_cols.is_empty();
    if k_colors < 2
        || cert.k == 0
        || cert.k > k_colors
        || cert.sub_verts.len() <= cert.k
        || (fixed_feas && cert.k != k_colors)
        || (!fixed_feas && (cert.color_cols.len() != k_colors || !cert.color_cost.is_positive()))
    {
        return None;
    }

    let mut color_set = BTreeSet::new();
    for &c_col in &cert.color_cols {
        if c_col >= num_vars || !color_set.insert(c_col) {
            return None;
        }
        let var = &reduced.vars[c_col];
        if !is_bin_01(var) {
            return None;
        }
        let c_min = Rat128::from_f64_exact(to_min_val(reduced.obj_sense, var.obj))?;
        if c_min < cert.color_cost {
            return None;
        }
    }

    if !verify_cert_vertices(reduced, cert, &color_set, fixed_feas) {
        return None;
    }
    let h_adj = verify_cert_edges(reduced, cert)?;
    if !replay_is_non_k_colorable(&h_adj, cert.k, max_replay_visits, budget) {
        return None;
    }

    let min_colors = cert.k + 1;
    if min_colors > k_colors {
        return Some(VerifiedColorBound::Infeasible);
    }
    let off_min = Rat128::from_f64_exact(to_min_val(reduced.obj_sense, reduced.obj_offset))?;
    let other_min = compute_exact_other_box_min(reduced, &color_set)?;
    let color_term = cert
        .color_cost
        .checked_mul_i64(i64::try_from(min_colors).ok()?)?;
    let exact_min_bound = off_min.checked_add(color_term)?.checked_add(other_min)?;
    Some(VerifiedColorBound::LowerBound {
        min_colors,
        exact_min_bound,
    })
}
