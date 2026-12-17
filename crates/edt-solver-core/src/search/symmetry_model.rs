//! Bit-exact canonical bipartite MIP model and core symmetry types.

use crate::problem::{MipProblem, RowSense, VarType};
use crate::search::BOUND_TOL;
use crate::search::types::BoundChange;
use std::collections::BTreeMap;

/// Canonical IEEE-754 bit pattern normalizing `-0.0` to `+0.0`.
#[inline]
#[must_use]
pub(super) fn canon_f64_bits(x: f64) -> u64 {
    if x == 0.0 {
        0.0_f64.to_bits()
    } else {
        x.to_bits()
    }
}

/// Bit-exact canonical sparse bipartite model of `(reduced, root_lb, root_ub)`.
#[derive(Debug)]
pub(super) struct SymmetryModel {
    pub(super) num_cols: usize,
    pub(super) num_rows: usize,
    pub(super) col_obj_bits: Vec<u64>,
    pub(super) col_lb_bits: Vec<u64>,
    pub(super) col_ub_bits: Vec<u64>,
    pub(super) col_type: Vec<u8>,
    pub(super) row_lhs_bits: Vec<u64>,
    pub(super) row_rhs_bits: Vec<u64>,
    pub(super) row_lhs: Vec<f64>,
    pub(super) row_rhs: Vec<f64>,
    pub(super) row_starts: Vec<usize>,
    pub(super) row_cols: Vec<u32>,
    pub(super) row_val_bits: Vec<u64>,
    pub(super) row_vals: Vec<f64>,
    pub(super) col_starts: Vec<usize>,
    pub(super) col_rows: Vec<u32>,
    pub(super) col_val_bits: Vec<u64>,
}

impl SymmetryModel {
    #[inline]
    pub(super) fn is_free_binary(&self, j: usize) -> bool {
        self.col_type[j] == 1
            && self.col_lb_bits[j] == canon_f64_bits(0.0)
            && self.col_ub_bits[j] == canon_f64_bits(1.0)
    }

    #[inline]
    pub(super) fn row_has_col_val(&self, row: usize, col: usize, val_bits: u64) -> bool {
        let slice = &self.row_cols[self.row_starts[row]..self.row_starts[row + 1]];
        slice
            .binary_search(&(col as u32))
            .is_ok_and(|off| self.row_val_bits[self.row_starts[row] + off] == val_bits)
    }

    #[inline]
    pub(super) fn col_has_row_val(&self, col: usize, row: usize, val_bits: u64) -> bool {
        let slice = &self.col_rows[self.col_starts[col]..self.col_starts[col + 1]];
        slice
            .binary_search(&(row as u32))
            .is_ok_and(|off| self.col_val_bits[self.col_starts[col] + off] == val_bits)
    }
}

/// Exact verified order-2 automorphism (involution) swapping disjoint column & row pairs.
#[derive(Debug, Clone)]
pub(super) struct VerifiedInvolution {
    pub(super) col_pairs: Vec<(u32, u32)>,
    pub(super) row_pairs: Vec<(u32, u32)>,
}

impl VerifiedInvolution {
    pub(super) fn has_moved_free_binary(&self, model: &SymmetryModel) -> bool {
        self.col_pairs
            .iter()
            .any(|&(u, v)| model.is_free_binary(u as usize) && model.is_free_binary(v as usize))
    }

    pub(super) fn stabilizes_bounds(&self, lb: &[f64], ub: &[f64]) -> bool {
        self.col_pairs.iter().all(|&(u, v)| {
            let (iu, iv) = (u as usize, v as usize);
            (lb[iu] - lb[iv]).abs() <= BOUND_TOL && (ub[iu] - ub[iv]).abs() <= BOUND_TOL
        })
    }
}

/// Verified `S_m` family of `m >= 2` disjoint isomorphic variable blocks.
#[derive(Debug, Clone)]
pub(super) struct BlockFamily {
    /// Aligned free binary columns per block (`blocks[k][t]` = block `k`, row `t`).
    pub(super) blocks: Vec<Vec<u32>>,
    /// Aligned full columns per block (including continuous/integer variables for stabilizer checks).
    pub(super) full_blocks: Vec<Vec<u32>>,
    /// Flat union of all columns appearing in `full_blocks`.
    pub(super) all_block_cols: Vec<u32>,
    /// Number of leading rows in `blocks` that satisfy `sum_k x_{blocks[k][t]} <= 1`.
    pub(super) num_packing_rows: usize,
    /// Underlying verified star involutions `(B_0 <-> B_k)` for paranoia checking.
    #[cfg(feature = "paranoia")]
    pub(super) star_involutions: Vec<VerifiedInvolution>,
}

type CanonicalRows = (
    Vec<u64>,
    Vec<u64>,
    Vec<f64>,
    Vec<f64>,
    Vec<usize>,
    Vec<u32>,
    Vec<u64>,
    Vec<f64>,
    Vec<usize>,
);

/// Builds the canonical bit-exact bipartite model from `(reduced, root_lb, root_ub)`.
pub(super) fn build_symmetry_model(
    reduced: &MipProblem,
    root_lb: &[f64],
    root_ub: &[f64],
) -> Option<SymmetryModel> {
    let num_cols = reduced.num_vars();
    if num_cols < 2 || num_cols + reduced.num_rows() > 100_000 {
        return None;
    }
    let mut col_obj_bits = Vec::with_capacity(num_cols);
    let mut col_lb_bits = Vec::with_capacity(num_cols);
    let mut col_ub_bits = Vec::with_capacity(num_cols);
    let mut col_type = Vec::with_capacity(num_cols);
    let mut free_bin_count = 0usize;

    for j in 0..num_cols {
        let v = &reduced.vars[j];
        let (lb, ub) = (root_lb[j], root_ub[j]);
        if v.obj.is_nan() || lb.is_nan() || ub.is_nan() {
            return None;
        }
        col_obj_bits.push(canon_f64_bits(v.obj));
        col_lb_bits.push(canon_f64_bits(lb));
        col_ub_bits.push(canon_f64_bits(ub));
        col_type.push(match v.var_type {
            VarType::Continuous => 0u8,
            VarType::Binary => 1u8,
            VarType::Integer => 2u8,
        });
        if v.var_type == VarType::Binary
            && canon_f64_bits(lb) == canon_f64_bits(0.0)
            && canon_f64_bits(ub) == canon_f64_bits(1.0)
        {
            free_bin_count += 1;
        }
    }
    if free_bin_count < 2 {
        return None;
    }

    let (
        row_lhs_bits,
        row_rhs_bits,
        row_lhs,
        row_rhs,
        row_starts,
        row_cols,
        row_val_bits,
        row_vals,
        col_deg,
    ) = extract_canonical_rows(reduced, num_cols)?;

    let num_rows = row_lhs_bits.len();
    let nnz = row_cols.len();
    let mut col_starts = vec![0usize; num_cols + 1];
    for j in 0..num_cols {
        col_starts[j + 1] = col_starts[j] + col_deg[j];
    }
    let mut col_rows = vec![0u32; nnz];
    let mut col_val_bits = vec![0u64; nnz];
    let mut cursor = col_starts[..num_cols].to_vec();
    for r in 0..num_rows {
        for pos in row_starts[r]..row_starts[r + 1] {
            let c = row_cols[pos] as usize;
            let dst = cursor[c];
            col_rows[dst] = r as u32;
            col_val_bits[dst] = row_val_bits[pos];
            cursor[c] = dst + 1;
        }
    }

    Some(SymmetryModel {
        num_cols,
        num_rows,
        col_obj_bits,
        col_lb_bits,
        col_ub_bits,
        col_type,
        row_lhs_bits,
        row_rhs_bits,
        row_lhs,
        row_rhs,
        row_starts,
        row_cols,
        row_val_bits,
        row_vals,
        col_starts,
        col_rows,
        col_val_bits,
    })
}

fn extract_canonical_rows(reduced: &MipProblem, num_cols: usize) -> Option<CanonicalRows> {
    let cap = reduced.num_rows();
    let mut row_lhs_bits = Vec::with_capacity(cap);
    let mut row_rhs_bits = Vec::with_capacity(cap);
    let mut row_lhs = Vec::with_capacity(cap);
    let mut row_rhs = Vec::with_capacity(cap);
    let mut row_starts = Vec::with_capacity(cap + 1);
    let mut row_cols = Vec::new();
    let mut row_val_bits = Vec::new();
    let mut row_vals = Vec::new();
    let mut col_deg = vec![0usize; num_cols];
    let mut scratch: Vec<(u32, f64)> = Vec::new();
    row_starts.push(0);

    for row in &reduced.rows {
        if row.sense == RowSense::Free {
            continue;
        }
        if row.lhs.is_nan() || row.rhs.is_nan() {
            return None;
        }
        scratch.clear();
        for (&c, &val) in row.cols.iter().zip(row.vals.iter()) {
            if val.is_nan() {
                return None;
            }
            if val != 0.0 {
                scratch.push((c.0, val));
            }
        }
        if scratch.is_empty() {
            continue;
        }
        scratch.sort_unstable_by_key(|&(c, _)| c);
        let mut write = 0usize;
        for i in 0..scratch.len() {
            let (c, val) = scratch[i];
            if write > 0 && scratch[write - 1].0 == c {
                scratch[write - 1].1 += val;
            } else {
                scratch[write] = (c, val);
                write += 1;
            }
        }
        scratch.truncate(write);
        let start = row_cols.len();
        for &(c, val) in &scratch {
            if val != 0.0 {
                row_cols.push(c);
                row_val_bits.push(canon_f64_bits(val));
                row_vals.push(val);
                col_deg[c as usize] += 1;
            }
        }
        if row_cols.len() == start {
            continue;
        }
        if row_cols.len() > 250_000 {
            return None;
        }
        row_lhs_bits.push(canon_f64_bits(row.lhs));
        row_rhs_bits.push(canon_f64_bits(row.rhs));
        row_lhs.push(row.lhs);
        row_rhs.push(row.rhs);
        row_starts.push(row_cols.len());
    }
    Some((
        row_lhs_bits,
        row_rhs_bits,
        row_lhs,
        row_rhs,
        row_starts,
        row_cols,
        row_val_bits,
        row_vals,
        col_deg,
    ))
}

const MAX_WL_ROUNDS: usize = 12;

#[inline]
const fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
pub(super) fn hash_pairs_128(base_color: u32, pairs: &[(u32, u64)]) -> (u64, u64) {
    let mut h1 =
        mix64(u64::from(base_color) ^ ((pairs.len() as u64) << 32) ^ 0x9e37_79b9_7f4a_7c15);
    let mut h2 =
        mix64(u64::from(base_color).wrapping_mul(0x517c_c1b7_2722_0a95) ^ pairs.len() as u64);
    for &(nbr_color, val_bits) in pairs {
        let k1 = mix64((u64::from(nbr_color) << 32) ^ val_bits);
        let k2 = mix64(val_bits.rotate_left(19) ^ u64::from(nbr_color));
        h1 = mix64(h1.wrapping_mul(0x9e37_79b1_85eb_ca87) ^ k1);
        h2 = mix64(h2.wrapping_mul(0xc2b2_ae3d_27d4_eb4f) ^ k2);
    }
    (h1, h2)
}

fn assign_dense_colors<K: Ord>(mut keys: Vec<(K, usize)>, out: &mut [u32]) -> usize {
    keys.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut next_color = 0u32;
    for i in 0..keys.len() {
        if i > 0 && keys[i].0 != keys[i - 1].0 {
            next_color += 1;
        }
        out[keys[i].1] = next_color;
    }
    if keys.is_empty() {
        0
    } else {
        (next_color as usize) + 1
    }
}

fn has_nontrivial_binary_class(
    model: &SymmetryModel,
    col_color: &[u32],
    num_colors: usize,
) -> bool {
    let mut counts = vec![0u32; num_colors];
    for (j, &c_u32) in col_color.iter().enumerate().take(model.num_cols) {
        if model.is_free_binary(j) {
            let c = c_u32 as usize;
            counts[c] += 1;
            if counts[c] >= 2 {
                return true;
            }
        }
    }
    false
}

/// Runs work-budgeted exact 1-WL color refinement on the bipartite variable-constraint graph.
pub(super) fn run_wl_refinement(
    model: &SymmetryModel,
    ops: &mut u64,
    max_ops: u64,
) -> Option<(Vec<u32>, Vec<u32>)> {
    let (n, m) = (model.num_cols, model.num_rows);
    let mut col_color = vec![0u32; n];
    let mut row_color = vec![0u32; m];

    let col_init: Vec<_> = (0..n)
        .map(|j| {
            let deg = model.col_starts[j + 1] - model.col_starts[j];
            (
                (
                    model.col_type[j],
                    model.col_obj_bits[j],
                    model.col_lb_bits[j],
                    model.col_ub_bits[j],
                    deg,
                ),
                j,
            )
        })
        .collect();
    let mut num_cc = assign_dense_colors(col_init, &mut col_color);
    *ops += n as u64;
    if !has_nontrivial_binary_class(model, &col_color, num_cc) {
        return None;
    }

    let row_init: Vec<_> = (0..m)
        .map(|r| {
            let deg = model.row_starts[r + 1] - model.row_starts[r];
            ((model.row_lhs_bits[r], model.row_rhs_bits[r], deg), r)
        })
        .collect();
    let mut num_rc = assign_dense_colors(row_init, &mut row_color);
    *ops += m as u64;

    let mut pairs: Vec<(u32, u64)> = Vec::new();
    for _ in 0..MAX_WL_ROUNDS {
        if *ops >= max_ops {
            break;
        }
        let mut row_keys = Vec::with_capacity(m);
        for r in 0..m {
            pairs.clear();
            for pos in model.row_starts[r]..model.row_starts[r + 1] {
                pairs.push((
                    col_color[model.row_cols[pos] as usize],
                    model.row_val_bits[pos],
                ));
            }
            pairs.sort_unstable();
            row_keys.push(((row_color[r], hash_pairs_128(row_color[r], &pairs)), r));
            *ops += (pairs.len() as u64) + 1;
        }
        let new_rc = assign_dense_colors(row_keys, &mut row_color);

        let mut col_keys = Vec::with_capacity(n);
        for j in 0..n {
            pairs.clear();
            for pos in model.col_starts[j]..model.col_starts[j + 1] {
                pairs.push((
                    row_color[model.col_rows[pos] as usize],
                    model.col_val_bits[pos],
                ));
            }
            pairs.sort_unstable();
            col_keys.push(((col_color[j], hash_pairs_128(col_color[j], &pairs)), j));
            *ops += (pairs.len() as u64) + 1;
        }
        let new_cc = assign_dense_colors(col_keys, &mut col_color);

        if !has_nontrivial_binary_class(model, &col_color, new_cc) {
            return None;
        }
        if new_rc == num_rc && new_cc == num_cc {
            break;
        }
        (num_rc, num_cc) = (new_rc, new_cc);
    }
    Some((col_color, row_color))
}

/// Selects and ranks nontrivial 1-WL column color classes to seed involution search.
pub(super) fn select_seed_classes(
    model: &SymmetryModel,
    col_color: &[u32],
    interchangeable_col: &[bool],
) -> Vec<Vec<usize>> {
    let mut classes: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (j, &c) in col_color.iter().enumerate() {
        classes.entry(c).or_default().push(j);
    }
    let mut ranked: Vec<(bool, usize, usize, Vec<usize>)> = Vec::new();
    for cols in classes.into_values() {
        if cols.len() < 2 || cols.len() > 256 {
            continue;
        }
        let deg = model.col_starts[cols[0] + 1] - model.col_starts[cols[0]];
        if deg == 0 || cols.iter().all(|&j| interchangeable_col[j]) {
            continue;
        }
        let has_free_bin = cols.iter().any(|&j| model.is_free_binary(j));
        ranked.push((!has_free_bin, cols.len(), usize::MAX - deg, cols));
    }
    ranked.sort_unstable_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3[0].cmp(&b.3[0]))
    });
    ranked.into_iter().map(|t| t.3).collect()
}

pub(super) type BucketItem = (u32, u64, usize);

/// Two-pointer diff of two sorted incidence slices: fixes identical entries in place and
/// returns differing `(color, val_bits, id)` triples for both sides.
pub(super) fn diff_sorted_incidence(
    ids_a: &[u32],
    vals_a: &[u64],
    ids_b: &[u32],
    vals_b: &[u64],
    nbr_color: &[u32],
    mut fix_same: impl FnMut(usize) -> bool,
) -> Option<(Vec<BucketItem>, Vec<BucketItem>)> {
    if ids_a.len() != ids_b.len() {
        return None;
    }
    let (mut rem_a, mut rem_b) = (Vec::new(), Vec::new());
    let (mut pa, mut pb) = (0usize, 0usize);
    while pa < ids_a.len() || pb < ids_b.len() {
        if pa < ids_a.len() && pb < ids_b.len() && ids_a[pa] == ids_b[pb] {
            let id = ids_a[pa] as usize;
            if vals_a[pa] == vals_b[pb] {
                if !fix_same(id) {
                    return None;
                }
            } else {
                rem_a.push((nbr_color[id], vals_a[pa], id));
                rem_b.push((nbr_color[id], vals_b[pb], id));
            }
            (pa, pb) = (pa + 1, pb + 1);
        } else if pb >= ids_b.len() || (pa < ids_a.len() && ids_a[pa] < ids_b[pb]) {
            let id = ids_a[pa] as usize;
            rem_a.push((nbr_color[id], vals_a[pa], id));
            pa += 1;
        } else {
            let id = ids_b[pb] as usize;
            rem_b.push((nbr_color[id], vals_b[pb], id));
            pb += 1;
        }
    }
    Some((rem_a, rem_b))
}

/// Groups `(color, val_bits, id)` triples into equal-key buckets and invokes `match_group`.
pub(super) fn match_buckets(
    mut a: Vec<(u32, u64, usize)>,
    mut b: Vec<(u32, u64, usize)>,
    mut match_group: impl FnMut(&[(u32, u64, usize)], &[(u32, u64, usize)]) -> bool,
) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.sort_unstable();
    b.sort_unstable();
    let mut idx = 0usize;
    while idx < a.len() {
        let key = (a[idx].0, a[idx].1);
        let mut end = idx + 1;
        while end < a.len() && (a[end].0, a[end].1) == key {
            end += 1;
        }
        if (idx..end).any(|t| (b[t].0, b[t].1) != key) || !match_group(&a[idx..end], &b[idx..end]) {
            return false;
        }
        idx = end;
    }
    true
}

/// Propagates `vec_p >=_lex vec_q` (with GAC-Lex lookahead) on binary column vectors.
pub(super) fn propagate_lex_pair(
    vec_p: &[u32],
    vec_q: &[u32],
    node_lb: &mut [f64],
    node_ub: &mut [f64],
    newly_fixed: &mut Vec<BoundChange>,
) -> bool {
    let len = vec_p.len().min(vec_q.len());
    for t in 0..len {
        let (cp, cq) = (vec_p[t] as usize, vec_q[t] as usize);
        let (p_one, p_zero) = (node_lb[cp] > 0.5, node_ub[cp] < 0.5);
        let (q_one, q_zero) = (node_lb[cq] > 0.5, node_ub[cq] < 0.5);
        if p_one && q_zero {
            return true;
        }
        if p_zero && q_one {
            return false;
        }
        if p_zero && !q_zero {
            node_ub[cq] = 0.0;
            newly_fixed.push(BoundChange {
                col: vec_q[t],
                is_lower: false,
                bound: 0.0,
                from_rc_fix: false,
            });
            continue;
        }
        if !p_one && q_one {
            node_lb[cp] = 1.0;
            newly_fixed.push(BoundChange {
                col: vec_p[t],
                is_lower: true,
                bound: 1.0,
                from_rc_fix: false,
            });
            continue;
        }
        if (p_one && q_one) || (p_zero && q_zero) {
            continue;
        }
        for t2 in (t + 1)..len {
            let (cp2, cq2) = (vec_p[t2] as usize, vec_q[t2] as usize);
            let (p2_one, p2_zero) = (node_lb[cp2] > 0.5, node_ub[cp2] < 0.5);
            let (q2_one, q2_zero) = (node_lb[cq2] > 0.5, node_ub[cq2] < 0.5);
            if (p2_one && q2_one) || (p2_zero && q2_zero) {
                continue;
            }
            if p2_zero && q2_one {
                node_lb[cp] = 1.0;
                node_ub[cq] = 0.0;
                newly_fixed.push(BoundChange {
                    col: vec_p[t],
                    is_lower: true,
                    bound: 1.0,
                    from_rc_fix: false,
                });
                newly_fixed.push(BoundChange {
                    col: vec_q[t],
                    is_lower: false,
                    bound: 0.0,
                    from_rc_fix: false,
                });
            }
            break;
        }
        return true;
    }
    true
}
