//! Sparse Markowitz LU factorization with threshold partial pivoting and Forrest-Tomlin updates.
//!
//! Represents a basis matrix `B` (dimension `m x m`) as `P B Q = L R_1 R_2 ... R_t U`,
//! where `L` is static unit lower triangular (CSC + CSR), `R_1 .. R_t` are sparse
//! Forrest-Tomlin elementary row-eta updates stored in a flat arena, and `U` is
//! dynamically maintained upper triangular in topological order `(u_head .. u_tail)`.
//! FTRAN (`B x = b`) and BTRAN (`B^T y = c`) use Gilbert-Peierls DFS reachability
//! on hyper-sparse right-hand sides with zero per-pivot heap allocations.

use super::lu_adaptive::AdaptiveState;
use super::lu_arena::{SparseLists, build_u_pair_flat};

const PIVOT_ZERO_TOL: f64 = 1e-12;
pub(super) const DROP_TOL: f64 = 1e-15;
const THRESHOLD_U: f64 = 0.1;
const MARKOWITZ_SEARCH_LIMIT: usize = 6;

/// Result of factorizing an `m x m` basis matrix.
#[derive(Debug, Clone)]
pub struct FactorResult {
    /// Positions `k` in `0..m` where no numerically acceptable pivot existed.
    pub singular_cols: Vec<usize>,
    /// Original row indices that were left unmatched due to singularity.
    pub singular_rows: Vec<usize>,
    /// Total nonzeros in `L` and `U`.
    pub lu_nnz: usize,
}

/// Sparse LU factorization of a basis matrix with Forrest-Tomlin row-eta updates.
#[derive(Debug, Clone)]
pub struct BasisFactor {
    pub(super) dim: usize,
    /// Row permutation: permuted row `k` corresponds to original row `row_perm[k]`.
    pub(super) row_perm: Vec<usize>,
    /// Inverse row permutation: original row `r` is at permuted position `row_inv[r]`.
    pub(super) row_inv: Vec<usize>,
    /// Column permutation: permuted col `k` corresponds to basis col `col_perm[k]`.
    pub(super) col_perm: Vec<usize>,
    /// Inverse column permutation: basis col `c` is at permuted position `col_inv[c]`.
    pub(super) col_inv: Vec<usize>,

    /// Unit lower triangular `L` (strictly lower entries) stored by columns (for FTRAN).
    pub(super) l_col_starts: Vec<usize>,
    pub(super) l_col_rows: Vec<usize>,
    pub(super) l_col_vals: Vec<f64>,

    /// Strictly lower `L` stored by rows (for push-based BTRAN `L^T`).
    pub(super) l_row_starts: Vec<usize>,
    pub(super) l_row_cols: Vec<usize>,
    pub(super) l_row_vals: Vec<f64>,

    /// Diagonal entries of `U` indexed by permuted ID `0..dim`.
    pub(super) u_diag: Vec<f64>,
    /// Strictly upper `U` stored by column ID (entries `(row_id, val)` with `row_id` before `col_id`).
    pub(super) u_cols: SparseLists,
    /// Strictly upper `U` stored by row ID (entries `(col_id, val)` with `col_id` after `row_id`).
    pub(super) u_rows: SparseLists,

    pub(super) lu_nnz: usize,
    pub(super) initial_u_nnz: usize,
    pub(super) u_nnz: usize,
    pub(super) update_count: usize,
    pub(super) factor_epoch: u64,

    // Flat arena for Forrest-Tomlin row-etas `R_s = I + e_{row_s} r_s^T`.
    pub(super) ft_eta_rows: Vec<usize>,
    pub(super) ft_eta_starts: Vec<usize>,
    pub(super) ft_eta_cols: Vec<usize>,
    pub(super) ft_eta_vals: Vec<f64>,
    pub(super) ft_eta_sigs: Vec<u128>,

    // Saved spike `v = R_t^{-1} ... R_1^{-1} L^{-1} P a_q` from `ftran_sparse_save_spike`.
    pub(super) last_spike: Vec<(usize, f64)>,

    // Reusable scratch buffers for sparse solves and FT updates (zero per-pivot heap allocations).
    pub(super) work: Vec<f64>,
    mark: Vec<u32>,
    stamp: u32,
    dfs_stack: Vec<(usize, usize)>,
    order: Vec<usize>,
    seeds_buf: Vec<(usize, f64)>,
    ft_r_buf: Vec<(usize, f64)>,
    fac_ws: workspace::FactorWorkspace,
    pub(super) adaptive: AdaptiveState,
}

/// Sparse vector represented as parallel `(indices, values)` or dense-backed index list.
#[derive(Debug, Clone, Default)]
pub struct SparseVec {
    pub indices: Vec<usize>,
    pub values: Vec<f64>,
}

impl SparseVec {
    pub fn clear(&mut self) {
        self.indices.clear();
        self.values.clear();
    }

    pub fn push(&mut self, idx: usize, val: f64) {
        self.indices.push(idx);
        self.values.push(val);
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.indices.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }
}

mod snapshot;
mod workspace;
pub(in crate::lp) use snapshot::FactorSnapshot;

impl BasisFactor {
    /// Creates an empty factorization for dimension `dim` (representing the identity matrix).
    #[must_use]
    pub fn new(dim: usize) -> Self {
        let perm: Vec<usize> = (0..dim).collect();
        Self {
            dim,
            row_perm: perm.clone(),
            row_inv: perm.clone(),
            col_perm: perm.clone(),
            col_inv: perm,
            l_col_starts: vec![0; dim + 1],
            l_col_rows: Vec::new(),
            l_col_vals: Vec::new(),
            l_row_starts: vec![0; dim + 1],
            l_row_cols: Vec::new(),
            l_row_vals: Vec::new(),
            u_diag: vec![1.0; dim],
            u_cols: SparseLists::new(dim),
            u_rows: SparseLists::new(dim),
            lu_nnz: dim,
            initial_u_nnz: 0,
            u_nnz: 0,
            update_count: 0,
            factor_epoch: 0,
            ft_eta_rows: Vec::new(),
            ft_eta_starts: vec![0],
            ft_eta_cols: Vec::new(),
            ft_eta_vals: Vec::new(),
            ft_eta_sigs: Vec::new(),
            last_spike: Vec::new(),
            work: vec![0.0; dim],
            mark: vec![0; dim],
            stamp: 1,
            dfs_stack: Vec::new(),
            order: Vec::new(),
            seeds_buf: Vec::new(),
            ft_r_buf: Vec::new(),
            fac_ws: workspace::FactorWorkspace::default(),
            adaptive: AdaptiveState::new(dim),
        }
    }

    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    #[must_use]
    pub const fn num_etas(&self) -> usize {
        self.update_count
    }

    #[must_use]
    pub fn eta_nnz(&self) -> usize {
        self.ft_eta_vals.len()
    }

    #[must_use]
    pub const fn lu_nnz(&self) -> usize {
        self.lu_nnz
    }

    /// Returns true if FT updates or `U` fill-in have grown enough to warrant refactorization.
    #[must_use]
    pub fn needs_refactor(&self, max_updates: usize) -> bool {
        self.update_count >= max_updates
            || self.ft_eta_vals.len() > self.lu_nnz.max(4 * self.dim).max(128)
            || self.u_nnz
                > self
                    .initial_u_nnz
                    .saturating_mul(3)
                    .max(4 * self.dim)
                    .max(128)
    }

    /// Factorizes an `m x m` basis matrix provided via `fill_col(basis_pos, &mut out_entries)`.
    ///
    /// Uses singleton peeling followed by Markowitz pivot selection with threshold pivoting.
    /// If the basis is numerically singular, singular columns and rows are reported in
    /// `FactorResult` while still completing a valid nonsingular fallback on the remaining space.
    pub fn factorize<F>(&mut self, dim: usize, fill_col: F) -> FactorResult
    where
        F: FnMut(usize, &mut Vec<(usize, f64)>),
    {
        self.factorize_inner::<false, F>(dim, fill_col)
    }

    /// Factorizes an `m x m` basis matrix without dropping small nonzero entries (`drop_tol = 0.0`),
    /// preserving tiny multipliers required by numerically certified cutting-plane extraction.
    pub fn factorize_exact<F>(&mut self, dim: usize, fill_col: F) -> FactorResult
    where
        F: FnMut(usize, &mut Vec<(usize, f64)>),
    {
        self.factorize_inner::<true, F>(dim, fill_col)
    }

    #[allow(clippy::too_many_lines)]
    fn factorize_inner<const EXACT: bool, F>(&mut self, dim: usize, mut fill_col: F) -> FactorResult
    where
        F: FnMut(usize, &mut Vec<(usize, f64)>),
    {
        let drop_tol = if EXACT { 0.0 } else { DROP_TOL };
        self.dim = dim;
        self.update_count = 0;
        self.ft_eta_rows.clear();
        self.ft_eta_starts.clear();
        self.ft_eta_starts.push(0);
        self.ft_eta_cols.clear();
        self.ft_eta_vals.clear();
        self.ft_eta_sigs.clear();
        self.last_spike.clear();
        self.adaptive.reset_for_dim(dim);

        if self.work.len() != dim {
            self.work.resize(dim, 0.0);
            self.mark.resize(dim, 0);
        }

        if dim == 0 {
            self.row_perm.clear();
            self.row_inv.clear();
            self.col_perm.clear();
            self.col_inv.clear();
            self.l_col_starts = vec![0];
            self.l_col_rows.clear();
            self.l_col_vals.clear();
            self.l_row_starts = vec![0];
            self.l_row_cols.clear();
            self.l_row_vals.clear();
            self.u_diag.clear();
            self.u_cols.clear_and_resize(0);
            self.u_rows.clear_and_resize(0);
            self.lu_nnz = 0;
            self.initial_u_nnz = 0;
            self.u_nnz = 0;
            return FactorResult {
                singular_cols: Vec::new(),
                singular_rows: Vec::new(),
                lu_nnz: 0,
            };
        }

        debug_assert!(u32::try_from(dim).is_ok());
        let ws = &mut self.fac_ws;
        ws.prepare(dim);

        for c in 0..dim {
            ws.col_buf.clear();
            fill_col(c, &mut ws.col_buf);
            for idx in 0..ws.col_buf.len() {
                let (r, v) = ws.col_buf[idx];
                if v.abs() > drop_tol {
                    ws.insert_entry(r, c, v);
                }
            }
        }

        for r in 0..dim {
            push_row_bucket(&mut ws.row_buckets, ws.active_rows[r].len(), r);
        }
        for c in 0..dim {
            if ws.active_cols[c].len() == 1 {
                ws.col_singletons.push(c);
            }
        }
        let mut min_row_deg = 1usize;

        self.row_perm.clear();
        self.row_perm.reserve(dim);
        self.col_perm.clear();
        self.col_perm.reserve(dim);
        self.u_diag.clear();
        self.u_diag.reserve(dim);

        let mut singular_cols = Vec::new();
        let mut singular_rows = Vec::new();

        for _step in 0..dim {
            let pivot_choice = select_pivot(
                dim,
                &ws.active_rows,
                &ws.active_cols,
                &ws.row_eliminated,
                &ws.col_eliminated,
                &mut ws.row_buckets,
                &mut ws.col_singletons,
                &mut ws.kept_buf,
                &mut min_row_deg,
            );

            let Some((piv_r, piv_c, piv_val)) = pivot_choice else {
                for (r, &elim) in ws.row_eliminated.iter().enumerate().take(dim) {
                    if !elim {
                        singular_rows.push(r);
                    }
                }
                for (c, &elim) in ws.col_eliminated.iter().enumerate().take(dim) {
                    if !elim {
                        singular_cols.push(c);
                    }
                }
                for (&r, &c) in singular_rows.iter().zip(singular_cols.iter()) {
                    ws.row_eliminated[r] = true;
                    ws.col_eliminated[c] = true;
                    self.row_perm.push(r);
                    self.col_perm.push(c);
                    self.u_diag.push(1.0);
                    ws.l_raw_starts.push(ws.l_raw_rows.len());
                    ws.u_raw_starts.push(ws.u_raw_cols.len());
                }
                break;
            };

            ws.row_eliminated[piv_r] = true;
            ws.col_eliminated[piv_c] = true;
            self.row_perm.push(piv_r);
            self.col_perm.push(piv_c);
            self.u_diag.push(piv_val);

            let u_start = ws.u_raw_cols.len();
            for rp in 0..ws.active_rows[piv_r].len() {
                let entry = ws.active_rows[piv_r][rp];
                let c = entry.col as usize;
                if c != piv_c {
                    debug_assert!(!ws.col_eliminated[c]);
                    ws.u_raw_cols.push(c);
                    ws.u_raw_vals.push(entry.val);
                    ws.swap_remove_from_col(c, entry.col_pos as usize);
                    if ws.active_cols[c].len() == 1 {
                        ws.col_singletons.push(c);
                    }
                }
            }
            ws.active_rows[piv_r].clear();
            let u_end = ws.u_raw_cols.len();
            ws.u_raw_starts.push(u_end);

            ws.piv_col_buf.clear();
            ws.piv_col_buf.extend_from_slice(&ws.active_cols[piv_c]);
            ws.active_cols[piv_c].clear();

            if u_start == u_end {
                for idx in 0..ws.piv_col_buf.len() {
                    let entry = ws.piv_col_buf[idx];
                    let r = entry.row as usize;
                    if r == piv_r {
                        continue;
                    }
                    debug_assert!(!ws.row_eliminated[r]);
                    let row_pos = entry.row_pos as usize;
                    debug_assert_eq!(ws.active_rows[r][row_pos].col as usize, piv_c);
                    let a_rc = ws.swap_remove_from_row(r, row_pos);
                    let mult = a_rc / piv_val;
                    if mult.abs() > drop_tol {
                        ws.l_raw_rows.push(r);
                        ws.l_raw_vals.push(mult);
                    }
                    let new_deg = ws.active_rows[r].len();
                    push_row_bucket(&mut ws.row_buckets, new_deg, r);
                    if new_deg > 0 && new_deg < min_row_deg {
                        min_row_deg = new_deg;
                    }
                }
            } else {
                for idx in 0..ws.piv_col_buf.len() {
                    let entry = ws.piv_col_buf[idx];
                    let r = entry.row as usize;
                    if r == piv_r {
                        continue;
                    }
                    debug_assert!(!ws.row_eliminated[r]);
                    let row_pos = entry.row_pos as usize;
                    debug_assert_eq!(ws.active_rows[r][row_pos].col as usize, piv_c);
                    let a_rc = ws.swap_remove_from_row(r, row_pos);
                    let mult = a_rc / piv_val;
                    if mult.abs() <= drop_tol {
                        let new_deg = ws.active_rows[r].len();
                        push_row_bucket(&mut ws.row_buckets, new_deg, r);
                        if new_deg > 0 && new_deg < min_row_deg {
                            min_row_deg = new_deg;
                        }
                        continue;
                    }
                    ws.l_raw_rows.push(r);
                    ws.l_raw_vals.push(mult);

                    ws.elim_stamp = ws.elim_stamp.wrapping_add(1);
                    if ws.elim_stamp == 0 {
                        ws.elim_mark[..dim].fill(0);
                        ws.elim_stamp = 1;
                    }
                    let stamp = ws.elim_stamp;

                    for (rp, re) in ws.active_rows[r].iter().enumerate() {
                        let c = re.col as usize;
                        debug_assert!(!ws.col_eliminated[c]);
                        ws.elim_mark[c] = stamp;
                        ws.elim_pos[c] = rp;
                    }

                    for pos in u_start..u_end {
                        let c = ws.u_raw_cols[pos];
                        let delta = -mult * ws.u_raw_vals[pos];
                        if ws.elim_mark[c] == stamp {
                            let rp = ws.elim_pos[c];
                            debug_assert_eq!(ws.active_rows[r][rp].col as usize, c);
                            let new_val = ws.active_rows[r][rp].val + delta;
                            if new_val.abs() > drop_tol {
                                ws.active_rows[r][rp].val = new_val;
                            } else {
                                let last_rp = ws.active_rows[r].len() - 1;
                                if rp < last_rp {
                                    let moved_col = ws.active_rows[r][last_rp].col as usize;
                                    ws.elim_pos[moved_col] = rp;
                                }
                                ws.remove_entry(r, rp);
                                ws.elim_mark[c] = 0;
                                if ws.active_cols[c].len() == 1 {
                                    ws.col_singletons.push(c);
                                }
                            }
                        } else if delta.abs() > drop_tol {
                            let new_rp = ws.active_rows[r].len();
                            ws.insert_entry(r, c, delta);
                            ws.elim_mark[c] = stamp;
                            ws.elim_pos[c] = new_rp;
                        }
                    }

                    let new_deg = ws.active_rows[r].len();
                    push_row_bucket(&mut ws.row_buckets, new_deg, r);
                    if new_deg > 0 && new_deg < min_row_deg {
                        min_row_deg = new_deg;
                    }
                }
            }
            ws.l_raw_starts.push(ws.l_raw_rows.len());
        }

        // Build inverse permutations in place.
        self.row_inv.resize(dim, 0);
        self.col_inv.resize(dim, 0);
        for k in 0..dim {
            self.row_inv[self.row_perm[k]] = k;
            self.col_inv[self.col_perm[k]] = k;
        }

        // Convert L columns to permuted row indices (CSC) and transpose to CSR in place.
        self.l_col_starts.clear();
        self.l_col_starts.extend_from_slice(&ws.l_raw_starts);
        self.l_col_rows.clear();
        self.l_col_rows.reserve(ws.l_raw_rows.len());
        for &orig_r in &ws.l_raw_rows {
            self.l_col_rows.push(self.row_inv[orig_r]);
        }
        self.l_col_vals.clear();
        self.l_col_vals.extend_from_slice(&ws.l_raw_vals);
        workspace::transpose_sparse_into(
            dim,
            (&self.l_col_starts, &self.l_col_rows, &self.l_col_vals),
            (&mut ws.counts_a, &mut ws.counts_b),
            (
                &mut self.l_row_starts,
                &mut self.l_row_cols,
                &mut self.l_row_vals,
            ),
        );

        // Pack permuted U rows and columns into contiguous flat arenas.
        let u_nnz = build_u_pair_flat(
            &mut self.u_rows,
            &mut self.u_cols,
            (&ws.u_raw_starts, &ws.u_raw_cols, &ws.u_raw_vals),
            &self.col_inv,
            (&mut ws.counts_a, &mut ws.counts_b),
        );

        let lu_nnz = self.l_col_vals.len() + u_nnz + dim;
        self.lu_nnz = lu_nnz;
        self.initial_u_nnz = u_nnz;
        self.u_nnz = u_nnz;
        let mut tag = self
            .factor_epoch
            .wrapping_add(1)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for (&r, &d) in self.row_perm.iter().zip(self.u_diag.iter()).take(32) {
            tag ^= (r as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ d.to_bits();
            tag = tag.rotate_left(13);
        }
        self.factor_epoch = if tag == 0 { 1 } else { tag };

        FactorResult {
            singular_cols,
            singular_rows,
            lu_nnz,
        }
    }

    /// Performs a Forrest-Tomlin column replacement update on basis position `pivot_pos`
    /// using the spike vector saved by the preceding `ftran_sparse_save_spike` call.
    ///
    /// `expected_pivot_alpha` is `(B^{-1} a_q)[pivot_pos]` used as a numerical consistency check.
    /// Returns `false` (leaving the factorization untouched) if the updated diagonal is unstable.
    #[allow(clippy::too_many_lines)]
    pub fn update_forrest_tomlin(&mut self, pivot_pos: usize, expected_pivot_alpha: f64) -> bool {
        let m = self.dim;
        if m == 0 {
            return false;
        }
        let k = self.col_inv[pivot_pos];

        // 1. Compute row-eta `r` solving `U^T r = u_rows[k]` (restricted to columns after `k`).
        self.ft_r_buf.clear();
        if !self.u_rows.is_list_empty(k) {
            self.seeds_buf.clear();
            self.seeds_buf.extend_from_slice(self.u_rows.slice(k));

            let stamp_r = self.next_stamp();
            self.order.clear();
            for idx in 0..self.seeds_buf.len() {
                let (j, v) = self.seeds_buf[idx];
                if self.mark[j] == stamp_r {
                    self.work[j] += v;
                } else {
                    self.work[j] = v;
                    dfs_reach_pairs(
                        j,
                        &self.u_rows,
                        &mut self.mark,
                        stamp_r,
                        &mut self.dfs_stack,
                        &mut self.order,
                        &mut self.work,
                    );
                }
            }

            for idx_pos in (0..self.order.len()).rev() {
                let j = self.order[idx_pos];
                let wj = self.work[j];
                if wj == 0.0 {
                    continue;
                }
                let rj = wj / self.u_diag[j];
                self.work[j] = rj;
                for &(c, val) in self.u_rows.slice(j) {
                    self.work[c] -= val * rj;
                }
            }

            for &j in &self.order {
                let val = self.work[j];
                self.work[j] = 0.0;
                if val.abs() > DROP_TOL {
                    self.ft_r_buf.push((j, val));
                }
            }
        }

        // 2. Compute new diagonal `new_diag = v[k] - r^T v` using `self.last_spike`.
        let stamp_v = self.next_stamp();
        for idx in 0..self.last_spike.len() {
            let (i, val) = self.last_spike[idx];
            self.mark[i] = stamp_v;
            self.work[i] = val;
        }
        let mut new_diag = if self.mark[k] == stamp_v {
            self.work[k]
        } else {
            0.0
        };
        for &(j, rj) in &self.ft_r_buf {
            if self.mark[j] == stamp_v {
                new_diag -= rj * self.work[j];
            }
        }
        for idx in 0..self.last_spike.len() {
            self.work[self.last_spike[idx].0] = 0.0;
        }

        // Verify numerical stability against expected diagonal `u_diag[k] * alpha_q[p]`.
        let expected_diag = self.u_diag[k] * expected_pivot_alpha;
        let scale = 1.0_f64.max(new_diag.abs()).max(expected_diag.abs());
        if new_diag.abs() <= PIVOT_ZERO_TOL || (new_diag - expected_diag).abs() > 1e-4 * scale {
            return false;
        }

        // 3. Remove old off-diagonal entries of row `k` and column `k` from `U`.
        let old_row_slice = self.u_rows.slice(k);
        self.u_nnz = self.u_nnz.saturating_sub(old_row_slice.len());
        for &(j, _) in old_row_slice {
            self.u_cols.remove_first(j, k);
        }
        self.u_rows.clear_list(k);

        let old_col_slice = self.u_cols.slice(k);
        self.u_nnz = self.u_nnz.saturating_sub(old_col_slice.len());
        for &(i, _) in old_col_slice {
            self.u_rows.remove_first(i, k);
        }
        self.u_cols.clear_list(k);

        // 4. Insert new column `k` (all entries `i != k` come before `k` once `k` moves to tail).
        self.u_diag[k] = new_diag;
        self.seeds_buf.clear();
        for idx in 0..self.last_spike.len() {
            let (i, val) = self.last_spike[idx];
            if i != k && val.abs() > DROP_TOL {
                self.seeds_buf.push((i, val));
                self.u_rows.push(i, (k, val));
                self.u_nnz += 1;
            }
        }
        self.u_cols.replace_list(k, &self.seeds_buf);

        // 5. Move `k` to the topological tail of `U`.
        self.adaptive.mark_u_moved(k);

        // 6. Append non-empty row-eta to flat arena.
        self.update_count += 1;
        if !self.ft_r_buf.is_empty() {
            self.ft_eta_rows.push(k);
            let mut sig = 0u128;
            for &(j, val) in &self.ft_r_buf {
                sig |= 1u128 << (j & 127);
                self.ft_eta_cols.push(j);
                self.ft_eta_vals.push(val);
            }
            self.ft_eta_sigs.push(sig);
            self.ft_eta_starts.push(self.ft_eta_cols.len());
        }

        true
    }

    /// Solves `B x = b` for dense right-hand side `b` (overwriting `rhs` in place with `x`).
    pub fn ftran_dense(&mut self, rhs: &mut [f64]) {
        self.ftran_dense_inner(rhs, false);
    }

    fn ftran_dense_inner(&mut self, rhs: &mut [f64], save_spike: bool) {
        let m = self.dim;
        if m == 0 {
            return;
        }

        // 1. Permute: work[k] = rhs[row_perm[k]]
        for k in 0..m {
            self.work[k] = rhs[self.row_perm[k]];
        }

        // 2. Forward solve L y = work (column-wise push)
        for k in 0..m {
            let wk = self.work[k];
            if wk == 0.0 {
                continue;
            }
            let start = self.l_col_starts[k];
            let end = self.l_col_starts[k + 1];
            for idx in start..end {
                self.work[self.l_col_rows[idx]] -= self.l_col_vals[idx] * wk;
            }
        }

        // 3. Apply Forrest-Tomlin row-etas R_1^{-1}, ..., R_t^{-1} in forward order.
        for s in 0..self.ft_eta_rows.len() {
            let mut dot = 0.0_f64;
            for pos in self.ft_eta_starts[s]..self.ft_eta_starts[s + 1] {
                dot += self.ft_eta_vals[pos] * self.work[self.ft_eta_cols[pos]];
            }
            self.work[self.ft_eta_rows[s]] -= dot;
        }

        if save_spike {
            self.last_spike.clear();
            for k in 0..m {
                let v = self.work[k];
                if v.abs() > DROP_TOL {
                    self.last_spike.push((k, v));
                }
            }
        }

        // 4. Backward solve U z = y walking reverse topological order sequentially.
        self.solve_u_dense_backward();

        // 5. Unpermute: rhs[col_perm[k]] = work[k]
        for k in 0..m {
            rhs[self.col_perm[k]] = self.work[k];
            self.work[k] = 0.0;
        }
    }

    /// Sequential reverse-topological `U z = y` solve without linked-list pointer chasing.
    #[inline]
    pub(super) fn solve_u_dense_backward(&mut self) {
        let m = self.dim;
        for idx in (0..self.adaptive.u_moved_order.len()).rev() {
            let cur = self.adaptive.u_moved_order[idx];
            let wk = self.work[cur];
            if wk != 0.0 {
                let zk = wk / self.u_diag[cur];
                self.work[cur] = zk;
                for &(r, val) in self.u_cols.slice(cur) {
                    self.work[r] -= val * zk;
                }
            }
        }
        let moved_stamp = self.adaptive.u_moved_stamp;
        let moved_mark = &self.adaptive.u_moved_mark;
        for cur in (0..m).rev() {
            let wk = self.work[cur];
            if wk != 0.0 && moved_mark[cur] != moved_stamp {
                let zk = wk / self.u_diag[cur];
                self.work[cur] = zk;
                for &(r, val) in self.u_cols.slice(cur) {
                    self.work[r] -= val * zk;
                }
            }
        }
    }

    /// Sequential forward-topological `U^T z = work` solve without linked-list pointer chasing.
    #[inline]
    pub(super) fn solve_ut_dense_forward(&mut self) {
        let m = self.dim;
        let moved_stamp = self.adaptive.u_moved_stamp;
        let moved_mark = &self.adaptive.u_moved_mark;
        for cur in 0..m {
            let wk = self.work[cur];
            if wk != 0.0 && moved_mark[cur] != moved_stamp {
                let zk = wk / self.u_diag[cur];
                self.work[cur] = zk;
                for &(c, val) in self.u_rows.slice(cur) {
                    self.work[c] -= val * zk;
                }
            }
        }
        for idx in 0..self.adaptive.u_moved_order.len() {
            let cur = self.adaptive.u_moved_order[idx];
            let wk = self.work[cur];
            if wk != 0.0 {
                let zk = wk / self.u_diag[cur];
                self.work[cur] = zk;
                for &(c, val) in self.u_rows.slice(cur) {
                    self.work[c] -= val * zk;
                }
            }
        }
    }

    /// Solves `B x = b` for a sparse right-hand side `rhs_entries` and writes sparse result into `out`.
    pub fn ftran_sparse(&mut self, rhs_entries: &[(usize, f64)], out: &mut SparseVec) {
        self.ftran_sparse_inner(rhs_entries, out, false);
    }

    /// Solves `B x = b` for an entering column and saves the intermediate spike vector
    /// for a subsequent `update_forrest_tomlin` call.
    pub fn ftran_sparse_save_spike(&mut self, rhs_entries: &[(usize, f64)], out: &mut SparseVec) {
        self.ftran_sparse_inner(rhs_entries, out, true);
    }

    #[allow(clippy::too_many_lines)]
    fn ftran_sparse_inner(
        &mut self,
        rhs_entries: &[(usize, f64)],
        out: &mut SparseVec,
        save_spike: bool,
    ) {
        out.clear();
        let m = self.dim;
        if m == 0 || rhs_entries.is_empty() {
            if save_spike {
                self.last_spike.clear();
            }
            return;
        }

        // Adaptive Hall-McKinnon dispatch: fall back to direct zero-copy dense solve
        // for small bases, dense RHS, or high observed output density EMA.
        if !self.should_use_sparse_ftran(rhs_entries.len(), save_spike) {
            self.ftran_sparse_via_dense(rhs_entries, out, save_spike);
            self.record_ftran_density(rhs_entries.len(), out.len(), save_spike, false);
            return;
        }

        // Phase 1: L solve via Gilbert-Peierls reachability on L (CSC).
        let stamp_l = self.next_stamp();
        self.order.clear();
        for &(r, v) in rhs_entries {
            let k = self.row_inv[r];
            if self.mark[k] == stamp_l {
                self.work[k] += v;
            } else {
                self.work[k] = v;
                dfs_reach(
                    k,
                    &self.l_col_starts,
                    &self.l_col_rows,
                    &mut self.mark,
                    stamp_l,
                    &mut self.dfs_stack,
                    &mut self.order,
                    &mut self.work,
                );
            }
        }

        // Process L in topological order (reverse of postorder in self.order).
        let mut active_sig = 0u128;
        for idx_pos in (0..self.order.len()).rev() {
            let k = self.order[idx_pos];
            let wk = self.work[k];
            if wk == 0.0 {
                continue;
            }
            active_sig |= 1u128 << (k & 127);
            let start = self.l_col_starts[k];
            let end = self.l_col_starts[k + 1];
            for idx in start..end {
                self.work[self.l_col_rows[idx]] -= self.l_col_vals[idx] * wk;
            }
        }

        // Phase 1b: Apply Forrest-Tomlin row-etas R_1^{-1}, ..., R_t^{-1} sparsely.
        for s in 0..self.ft_eta_rows.len() {
            if (active_sig & self.ft_eta_sigs[s]) == 0 {
                continue;
            }
            let mut dot = 0.0_f64;
            for pos in self.ft_eta_starts[s]..self.ft_eta_starts[s + 1] {
                let j = self.ft_eta_cols[pos];
                if self.mark[j] == stamp_l {
                    dot += self.ft_eta_vals[pos] * self.work[j];
                }
            }
            if dot != 0.0 {
                let k = self.ft_eta_rows[s];
                active_sig |= 1u128 << (k & 127);
                if self.mark[k] == stamp_l {
                    self.work[k] -= dot;
                } else {
                    self.mark[k] = stamp_l;
                    self.work[k] = -dot;
                    self.order.push(k);
                }
            }
        }

        // Extract spike nonzeros as seeds for U solve (and save for FT update if requested).
        self.seeds_buf.clear();
        for &k in &self.order {
            let v = self.work[k];
            self.work[k] = 0.0;
            if v.abs() > DROP_TOL {
                self.seeds_buf.push((k, v));
            }
        }
        if save_spike {
            self.last_spike.clear();
            self.last_spike.extend_from_slice(&self.seeds_buf);
        }

        // Phase 2: U solve via Gilbert-Peierls reachability on dynamic `u_cols`.
        let stamp_u = self.next_stamp();
        self.order.clear();
        for idx in 0..self.seeds_buf.len() {
            let (k, v) = self.seeds_buf[idx];
            if self.mark[k] == stamp_u {
                self.work[k] += v;
            } else {
                self.work[k] = v;
                dfs_reach_pairs(
                    k,
                    &self.u_cols,
                    &mut self.mark,
                    stamp_u,
                    &mut self.dfs_stack,
                    &mut self.order,
                    &mut self.work,
                );
            }
        }

        for idx_pos in (0..self.order.len()).rev() {
            let k = self.order[idx_pos];
            let wk = self.work[k];
            if wk == 0.0 {
                continue;
            }
            let zk = wk / self.u_diag[k];
            self.work[k] = zk;
            for &(r, val) in self.u_cols.slice(k) {
                self.work[r] -= val * zk;
            }
        }

        // Unpermute back to basis-position space.
        for &k in &self.order {
            let v = self.work[k];
            self.work[k] = 0.0;
            if v.abs() > DROP_TOL {
                out.push(self.col_perm[k], v);
            }
        }
        self.record_ftran_density(rhs_entries.len(), out.len(), save_spike, true);
    }

    /// Solves `B^T y = c` for dense right-hand side `c` (overwriting `rhs` in place with `y`).
    pub fn btran_dense(&mut self, rhs: &mut [f64]) {
        let m = self.dim;
        if m == 0 {
            return;
        }

        // 1. Permute: work[k] = rhs[col_perm[k]]
        for k in 0..m {
            self.work[k] = rhs[self.col_perm[k]];
        }

        // 2. Forward solve U^T z = work walking forward topological order sequentially.
        self.solve_ut_dense_forward();

        // 3. Apply Forrest-Tomlin row-etas R_t^{-T}, ..., R_1^{-T} in reverse order.
        for s in (0..self.ft_eta_rows.len()).rev() {
            let wk = self.work[self.ft_eta_rows[s]];
            if wk == 0.0 {
                continue;
            }
            for pos in self.ft_eta_starts[s]..self.ft_eta_starts[s + 1] {
                self.work[self.ft_eta_cols[pos]] -= self.ft_eta_vals[pos] * wk;
            }
        }

        // 4. Backward solve L^T v = z (using L rows)
        for k in (0..m).rev() {
            let wk = self.work[k];
            if wk == 0.0 {
                continue;
            }
            let start = self.l_row_starts[k];
            let end = self.l_row_starts[k + 1];
            for idx in start..end {
                self.work[self.l_row_cols[idx]] -= self.l_row_vals[idx] * wk;
            }
        }

        // 5. Unpermute: rhs[row_perm[k]] = work[k]
        for k in 0..m {
            rhs[self.row_perm[k]] = self.work[k];
            self.work[k] = 0.0;
        }
    }

    /// Solves `B^T y = e_{basis_pos}` (single unit vector — the hot path of Dual Simplex)
    /// into sparse vector `out`.
    pub fn btran_unit(&mut self, basis_pos: usize, out: &mut SparseVec) {
        self.btran_unit_inner::<false>(basis_pos, out);
    }

    /// Solves `B^T y = e_{basis_pos}` into sparse vector `out` without `DROP_TOL` truncation,
    /// retaining every nonzero multiplier for certified GMI tableau extraction.
    pub fn btran_unit_exact(&mut self, basis_pos: usize, out: &mut SparseVec) {
        self.btran_unit_inner::<true>(basis_pos, out);
    }

    #[allow(clippy::too_many_lines)]
    fn btran_unit_inner<const EXACT: bool>(&mut self, basis_pos: usize, out: &mut SparseVec) {
        out.clear();
        let m = self.dim;
        if m == 0 {
            return;
        }

        if !self.should_use_sparse_btran() {
            self.btran_unit_via_dense_inner::<EXACT>(basis_pos, out);
            self.record_btran_density(out.len(), false);
            return;
        }

        // Phase 1: U^T solve via Gilbert-Peierls reachability on dynamic `u_rows`.
        let k0 = self.col_inv[basis_pos];
        let stamp_u = self.next_stamp();
        self.order.clear();
        self.work[k0] = 1.0;
        dfs_reach_pairs(
            k0,
            &self.u_rows,
            &mut self.mark,
            stamp_u,
            &mut self.dfs_stack,
            &mut self.order,
            &mut self.work,
        );

        for idx_pos in (0..self.order.len()).rev() {
            let k = self.order[idx_pos];
            let wk = self.work[k];
            if wk == 0.0 {
                continue;
            }
            let zk = wk / self.u_diag[k];
            self.work[k] = zk;
            for &(c, val) in self.u_rows.slice(k) {
                self.work[c] -= val * zk;
            }
        }

        // Phase 1b: Apply Forrest-Tomlin row-etas R_t^{-T}, ..., R_1^{-T} with O(1) zero skip!
        for s in (0..self.ft_eta_rows.len()).rev() {
            let k = self.ft_eta_rows[s];
            if self.mark[k] != stamp_u {
                continue;
            }
            let wk = self.work[k];
            if wk == 0.0 {
                continue;
            }
            for pos in self.ft_eta_starts[s]..self.ft_eta_starts[s + 1] {
                let j = self.ft_eta_cols[pos];
                let val = self.ft_eta_vals[pos];
                if self.mark[j] == stamp_u {
                    self.work[j] -= val * wk;
                } else {
                    self.mark[j] = stamp_u;
                    self.work[j] = -val * wk;
                    self.order.push(j);
                }
            }
        }

        // Extract nonzeros as seeds for L^T solve using reusable buffer.
        self.seeds_buf.clear();
        for &k in &self.order {
            let v = self.work[k];
            self.work[k] = 0.0;
            if (EXACT && v != 0.0) || v.abs() > DROP_TOL {
                self.seeds_buf.push((k, v));
            }
        }

        // Phase 2: L^T solve via Gilbert-Peierls reachability on L rows.
        let stamp_l = self.next_stamp();
        self.order.clear();
        for idx in 0..self.seeds_buf.len() {
            let (k, v) = self.seeds_buf[idx];
            if self.mark[k] == stamp_l {
                self.work[k] += v;
            } else {
                self.work[k] = v;
                dfs_reach(
                    k,
                    &self.l_row_starts,
                    &self.l_row_cols,
                    &mut self.mark,
                    stamp_l,
                    &mut self.dfs_stack,
                    &mut self.order,
                    &mut self.work,
                );
            }
        }

        for idx_pos in (0..self.order.len()).rev() {
            let k = self.order[idx_pos];
            let wk = self.work[k];
            if wk == 0.0 {
                continue;
            }
            let start = self.l_row_starts[k];
            let end = self.l_row_starts[k + 1];
            for idx in start..end {
                self.work[self.l_row_cols[idx]] -= self.l_row_vals[idx] * wk;
            }
        }

        // Unpermute back to original row indices.
        for &k in &self.order {
            let v = self.work[k];
            self.work[k] = 0.0;
            if (EXACT && v != 0.0) || v.abs() > DROP_TOL {
                out.push(self.row_perm[k], v);
            }
        }
        self.record_btran_density(out.len(), true);
    }

    fn next_stamp(&mut self) -> u32 {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.mark.fill(0);
            self.stamp = 1;
        }
        self.stamp
    }
}

/// Iterative Gilbert-Peierls DFS on CSR/CSC arrays marking reachable vertices in postorder.
#[allow(clippy::too_many_arguments)]
fn dfs_reach(
    start_node: usize,
    starts: &[usize],
    targets: &[usize],
    mark: &mut [u32],
    stamp: u32,
    stack: &mut Vec<(usize, usize)>,
    order: &mut Vec<usize>,
    work: &mut [f64],
) {
    mark[start_node] = stamp;
    stack.clear();
    stack.push((start_node, starts[start_node]));

    while let Some((node, edge_pos)) = stack.last_mut() {
        let cur = *node;
        let end = starts[cur + 1];
        if *edge_pos < end {
            let next = targets[*edge_pos];
            *edge_pos += 1;
            if mark[next] != stamp {
                mark[next] = stamp;
                work[next] = 0.0;
                stack.push((next, starts[next]));
            }
        } else {
            order.push(cur);
            stack.pop();
        }
    }
}

/// Iterative Gilbert-Peierls DFS on per-node `(target, val)` flat-arena adjacency lists.
fn dfs_reach_pairs(
    start_node: usize,
    adj: &SparseLists,
    mark: &mut [u32],
    stamp: u32,
    stack: &mut Vec<(usize, usize)>,
    order: &mut Vec<usize>,
    work: &mut [f64],
) {
    mark[start_node] = stamp;
    stack.clear();
    stack.push((start_node, 0));

    while let Some((node, edge_pos)) = stack.last_mut() {
        let cur = *node;
        let list = adj.slice(cur);
        if *edge_pos < list.len() {
            let next = list[*edge_pos].0;
            *edge_pos += 1;
            if mark[next] != stamp {
                mark[next] = stamp;
                work[next] = 0.0;
                stack.push((next, 0));
            }
        } else {
            order.push(cur);
            stack.pop();
        }
    }
}

#[inline]
fn push_row_bucket(row_buckets: &mut Vec<Vec<usize>>, deg: usize, r: usize) {
    if deg == 0 {
        return;
    }
    if deg >= row_buckets.len() {
        row_buckets.resize_with(deg + 1, Vec::new);
    }
    row_buckets[deg].push(r);
}

/// Selects the next pivot `(row, col, val)` using singleton peeling and Markowitz scoring.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn select_pivot(
    dim: usize,
    active_rows: &[Vec<workspace::RowEntry>],
    active_cols: &[Vec<workspace::ColEntry>],
    row_eliminated: &[bool],
    col_eliminated: &[bool],
    row_buckets: &mut [Vec<usize>],
    col_singletons: &mut Vec<usize>,
    kept: &mut Vec<usize>,
    min_row_deg: &mut usize,
) -> Option<(usize, usize, f64)> {
    while let Some(r) = row_buckets[1].pop() {
        if row_eliminated[r] || active_rows[r].len() != 1 {
            continue;
        }
        let entry = active_rows[r][0];
        let c = entry.col as usize;
        debug_assert!(!col_eliminated[c]);
        if entry.val.abs() > PIVOT_ZERO_TOL {
            return Some((r, c, entry.val));
        }
    }

    while let Some(c) = col_singletons.pop() {
        if col_eliminated[c] || active_cols[c].len() != 1 {
            continue;
        }
        let ce = active_cols[c][0];
        let r = ce.row as usize;
        let rp = ce.row_pos as usize;
        debug_assert!(!row_eliminated[r]);
        let re = active_rows[r][rp];
        debug_assert_eq!(re.col as usize, c);
        if re.val.abs() > PIVOT_ZERO_TOL {
            return Some((r, c, re.val));
        }
    }

    let mut best: Option<(usize, usize, f64, usize, f64)> = None;
    let mut inspected = 0usize;

    let mut deg = (*min_row_deg).max(2);
    while deg < row_buckets.len() && inspected < MARKOWITZ_SEARCH_LIMIT {
        while let Some(r) = row_buckets[deg].pop() {
            if row_eliminated[r] || active_rows[r].len() != deg {
                continue;
            }
            row_buckets[deg].push(r);
            break;
        }
        if row_buckets[deg].is_empty() {
            deg += 1;
            if inspected == 0 && deg > *min_row_deg {
                *min_row_deg = deg;
            }
            continue;
        }

        kept.clear();
        while let Some(r) = row_buckets[deg].pop() {
            if row_eliminated[r] || active_rows[r].len() != deg {
                continue;
            }
            kept.push(r);
            inspected += 1;

            let mut row_max = 0.0_f64;
            for entry in &active_rows[r] {
                row_max = row_max.max(entry.val.abs());
            }
            if row_max <= PIVOT_ZERO_TOL {
                continue;
            }
            let thresh = (THRESHOLD_U * row_max).max(PIVOT_ZERO_TOL);

            for entry in &active_rows[r] {
                let c = entry.col as usize;
                debug_assert!(!col_eliminated[c]);
                if entry.val.abs() < thresh {
                    continue;
                }
                let c_deg = active_cols[c].len();
                let score = (deg - 1).saturating_mul(c_deg.saturating_sub(1));
                let better = match best {
                    None => true,
                    Some((_, _, _, best_score, best_abs)) => {
                        score < best_score || (score == best_score && entry.val.abs() > best_abs)
                    }
                };
                if better {
                    best = Some((r, c, entry.val, score, entry.val.abs()));
                }
            }

            if inspected >= MARKOWITZ_SEARCH_LIMIT {
                break;
            }
        }
        for &r in kept.iter() {
            row_buckets[deg].push(r);
        }

        if let Some((_, _, _, best_score, _)) = best
            && best_score <= (deg.saturating_sub(1)).saturating_mul(deg.saturating_sub(1))
        {
            break;
        }
        deg += 1;
    }

    if let Some((r, c, v, _, _)) = best {
        return Some((r, c, v));
    }

    let mut fallback: Option<(usize, usize, f64, usize, f64)> = None;
    for r in 0..dim {
        if row_eliminated[r] || active_rows[r].is_empty() {
            continue;
        }
        let mut row_max = 0.0_f64;
        for entry in &active_rows[r] {
            row_max = row_max.max(entry.val.abs());
        }
        if row_max <= PIVOT_ZERO_TOL {
            continue;
        }
        let thresh = (THRESHOLD_U * row_max).max(PIVOT_ZERO_TOL);
        let r_deg = active_rows[r].len();
        for entry in &active_rows[r] {
            let c = entry.col as usize;
            debug_assert!(!col_eliminated[c]);
            if entry.val.abs() < thresh {
                continue;
            }
            let c_deg = active_cols[c].len();
            let score = r_deg
                .saturating_sub(1)
                .saturating_mul(c_deg.saturating_sub(1));
            let better = match fallback {
                None => true,
                Some((_, _, _, best_score, best_abs)) => {
                    score < best_score || (score == best_score && entry.val.abs() > best_abs)
                }
            };
            if better {
                fallback = Some((r, c, entry.val, score, entry.val.abs()));
            }
        }
    }

    fallback.map(|(r, c, v, _, _)| (r, c, v))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mat_vec(cols: &[Vec<(usize, f64)>], x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; cols.len()];
        for (c, col) in cols.iter().enumerate() {
            for &(r, v) in col {
                y[r] += v * x[c];
            }
        }
        y
    }

    fn mat_t_vec(cols: &[Vec<(usize, f64)>], y: &[f64]) -> Vec<f64> {
        let mut x = vec![0.0; cols.len()];
        for (c, col) in cols.iter().enumerate() {
            let mut s = 0.0;
            for &(r, v) in col {
                s += v * y[r];
            }
            x[c] = s;
        }
        x
    }

    #[test]
    fn factorize_ftran_btran_and_eta_updates() {
        // Construct a sparse non-symmetric 6x6 matrix with nontrivial fill-in.
        let mut cols: Vec<Vec<(usize, f64)>> = vec![
            vec![(0, 2.0), (2, -1.0), (5, 0.5)],
            vec![(0, 1.0), (1, 3.0), (3, -2.0)],
            vec![(1, -1.0), (2, 4.0), (4, 1.5)],
            vec![(2, 2.0), (3, 5.0), (5, -1.0)],
            vec![(0, -0.5), (3, 1.0), (4, 3.0)],
            vec![(1, 0.5), (4, -2.0), (5, 6.0)],
        ];

        let mut factor = BasisFactor::new(6);
        let res = factor.factorize(6, |c, out| out.extend_from_slice(&cols[c]));
        assert_eq!(res.singular_cols, [] as [usize; 0]);

        // Check dense FTRAN.
        let rhs = vec![1.0, -2.0, 3.0, 0.5, -1.5, 4.0];
        let mut x = rhs.clone();
        factor.ftran_dense(&mut x);
        let bx = mat_vec(&cols, &x);
        for (a, b) in bx.iter().zip(rhs.iter()) {
            assert!((a - b).abs() < 1e-11, "ftran mismatch: {a} vs {b}");
        }

        // Check dense BTRAN.
        let mut y = rhs.clone();
        factor.btran_dense(&mut y);
        let bty = mat_t_vec(&cols, &y);
        for (a, b) in bty.iter().zip(rhs.iter()) {
            assert!((a - b).abs() < 1e-11, "btran mismatch: {a} vs {b}");
        }

        // Check sparse FTRAN & unit BTRAN before and after 25 sequential Forrest-Tomlin column updates.
        let mut sp = SparseVec::default();
        let mut rng = 0x1234_5678_9ABC_DEF0_u64;
        for step in 0..25usize {
            let pos = step % 6;
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let mut new_col = vec![
                (pos, 3.0 + ((rng & 7) as f64) * 0.5),
                ((pos + 2) % 6, -0.75 + (((rng >> 8) & 3) as f64) * 0.5),
                ((pos + 4) % 6, 0.5 - (((rng >> 16) & 3) as f64) * 0.25),
            ];
            new_col.sort_by_key(|&(r, _)| r);

            factor.ftran_sparse_save_spike(&new_col, &mut sp);
            let alpha_p = sp
                .indices
                .iter()
                .zip(sp.values.iter())
                .find(|&(&i, _)| i == pos)
                .map_or(0.0, |(_, &v)| v);
            assert!(
                factor.update_forrest_tomlin(pos, alpha_p),
                "FT update failed at step {step}"
            );
            cols[pos] = new_col;

            // Verify dense FTRAN against updated matrix.
            let mut x2 = rhs.clone();
            factor.ftran_dense(&mut x2);
            let bx2 = mat_vec(&cols, &x2);
            for (a, b) in bx2.iter().zip(rhs.iter()) {
                assert!(
                    (a - b).abs() < 1e-10,
                    "FT ftran mismatch at step {step}: {a} vs {b}"
                );
            }

            // Verify sparse FTRAN matches dense FTRAN.
            let sparse_rhs = vec![(1, 2.5), (4, -1.25)];
            let mut dense_rhs = vec![0.0; 6];
            dense_rhs[1] = 2.5;
            dense_rhs[4] = -1.25;
            factor.ftran_dense(&mut dense_rhs);
            factor.ftran_sparse(&sparse_rhs, &mut sp);
            let mut reconstructed = [0.0; 6];
            for (&i, &v) in sp.indices.iter().zip(sp.values.iter()) {
                reconstructed[i] = v;
            }
            for (a, b) in reconstructed.iter().zip(dense_rhs.iter()) {
                assert!(
                    (a - b).abs() < 1e-10,
                    "sparse vs dense FT ftran mismatch at step {step}: {a} vs {b}"
                );
            }

            // Verify btran_unit and btran_dense for every basis position.
            let mut y2 = rhs.clone();
            factor.btran_dense(&mut y2);
            let bty2 = mat_t_vec(&cols, &y2);
            for (a, b) in bty2.iter().zip(rhs.iter()) {
                assert!(
                    (a - b).abs() < 1e-10,
                    "FT btran_dense mismatch at step {step}: {a} vs {b}"
                );
            }
            for p in 0..6 {
                factor.btran_unit(p, &mut sp);
                let mut v_dense = vec![0.0; 6];
                for (&i, &v) in sp.indices.iter().zip(sp.values.iter()) {
                    v_dense[i] = v;
                }
                let btv = mat_t_vec(&cols, &v_dense);
                for (j, &val) in btv.iter().enumerate() {
                    let expected = if j == p { 1.0 } else { 0.0 };
                    assert!(
                        (val - expected).abs() < 1e-10,
                        "FT btran_unit({p}) mismatch at step {step}, col {j}: {val} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn detects_singular_basis_cleanly() {
        let cols: Vec<Vec<(usize, f64)>> = vec![
            vec![(0, 1.0), (1, 2.0)],
            vec![(0, 2.0), (1, 4.0)], // linearly dependent on col 0
            vec![(2, 5.0)],
        ];
        let mut factor = BasisFactor::new(3);
        let res = factor.factorize(3, |c, out| out.extend_from_slice(&cols[c]));
        assert_eq!(res.singular_cols.len(), 1);
        assert_eq!(res.singular_rows.len(), 1);
    }

    fn xorshift64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    /// Builds a nonsingular synthetic `dim x dim` basis with independent blocks of size `block_sz`
    /// plus `coupled_rows` global linking rows to control output reachability density.
    fn build_synthetic_basis(
        dim: usize,
        block_sz: usize,
        coupled_rows: usize,
        seed: u64,
    ) -> Vec<Vec<(usize, f64)>> {
        let mut rng = seed | 1;
        let mut cols = vec![Vec::new(); dim];
        for (c, col) in cols.iter_mut().enumerate() {
            let block_start = (c / block_sz) * block_sz;
            let block_end = (block_start + block_sz).min(dim);
            // Strongly diagonally dominant diagonal entry ensures nonsingularity.
            col.push((c, 5.0 + ((xorshift64(&mut rng) & 7) as f64) * 0.25));
            if block_end - block_start > 1 {
                let r1 = block_start + ((c - block_start + 1) % (block_end - block_start));
                let v1 = -0.6 - ((xorshift64(&mut rng) & 3) as f64) * 0.15;
                col.push((r1, v1));
                if block_end - block_start > 2 {
                    let r2 = block_start + ((c - block_start + 2) % (block_end - block_start));
                    let v2 = 0.4 + ((xorshift64(&mut rng) & 3) as f64) * 0.1;
                    col.push((r2, v2));
                }
            }
            // Add coupling links to first `coupled_rows` rows (and back from coupled columns).
            if coupled_rows > 0 && c < coupled_rows {
                for step in 0..4usize {
                    let target = (c * 37 + step * (dim / 4).max(1) + 5) % dim;
                    if !col.iter().any(|&(r, _)| r == target) {
                        col.push((target, 0.25));
                    }
                }
            } else if coupled_rows > 0 && xorshift64(&mut rng).is_multiple_of(4) {
                let target = (xorshift64(&mut rng) as usize) % coupled_rows;
                if !col.iter().any(|&(r, _)| r == target) {
                    col.push((target, -0.2));
                }
            }
            col.sort_by_key(|&(r, _)| r);
        }
        cols
    }

    #[test]
    fn ordered_flip_ftran_is_bit_identical_to_dense_across_sparse_block_and_ft_bases() {
        // Test across multiple dimensions: tiny (12), multi-word (160), and multi-summary (>4096? 4200!).
        for &(dim, block_sz, coupled) in &[(12, 4, 2), (160, 8, 6), (4200, 6, 0)] {
            let mut cols = build_synthetic_basis(dim, block_sz, coupled, 0xCAFE_0000 + dim as u64);
            let mut factor = BasisFactor::new(dim);
            let res = factor.factorize(dim, |c, out| out.extend_from_slice(&cols[c]));
            assert!(
                res.singular_cols.is_empty(),
                "dim={dim} should be nonsingular"
            );

            let mut rng = 0xDEAD_BEEF_u64 ^ (dim as u64);
            let mut sp = SparseVec::default();
            let mut flip_out = SparseVec::default();

            // Perform FT updates including repeated moves of the SAME column and tail column.
            let ft_positions = if dim >= 160 {
                vec![0, 5, dim - 1, 5, 70, 5, 130, 70, dim - 1, 12]
            } else {
                vec![0, 3, dim - 1, 3, 7, 3, dim - 1, 2]
            };

            for (step, &pos) in ft_positions.iter().enumerate() {
                // Verify ordered flip-FTRAN vs dense BEFORE and AFTER each FT update.
                let mut rhs_entries: Vec<(usize, f64)> = Vec::new();
                let mut dense_rhs = vec![0.0_f64; dim];
                for k in 0..5usize {
                    let r = if k == 2 {
                        // Intentionally test duplicate row accumulation!
                        rhs_entries[0].0
                    } else {
                        (xorshift64(&mut rng) as usize) % dim
                    };
                    let val = if k == 4 {
                        // Sub-DROP_TOL tiny value must NOT be dropped by ordered flip-FTRAN!
                        1e-18
                    } else {
                        let s = if xorshift64(&mut rng) & 1 == 0 {
                            1.0
                        } else {
                            -1.0
                        };
                        s * (0.5 + ((xorshift64(&mut rng) & 15) as f64) * 0.125)
                    };
                    rhs_entries.push((r, val));
                    dense_rhs[r] += val;
                }

                factor.ftran_dense(&mut dense_rhs);
                factor.ftran_flip_ordered_sparse(&rhs_entries, &mut flip_out);

                let mut reconstructed = vec![0.0_f64; dim];
                for (&i, &v) in flip_out.indices.iter().zip(flip_out.values.iter()) {
                    reconstructed[i] = v;
                }
                for i in 0..dim {
                    assert_eq!(
                        reconstructed[i].to_bits(),
                        dense_rhs[i].to_bits(),
                        "dim={dim} step={step} idx={i}: ordered={} vs dense={}",
                        reconstructed[i],
                        dense_rhs[i]
                    );
                }

                // Apply an FT update replacing column `pos`.
                let mut new_col = vec![
                    (pos, 5.5 + ((step % 5) as f64) * 0.25),
                    ((pos + 1) % dim, -0.35),
                    ((pos + 3) % dim, 0.2),
                ];
                new_col.sort_by_key(|&(r, _)| r);
                new_col.dedup_by_key(|e| e.0);
                factor.ftran_sparse_save_spike(&new_col, &mut sp);
                let alpha_p = sp
                    .indices
                    .iter()
                    .zip(sp.values.iter())
                    .find(|&(&i, _)| i == pos)
                    .map_or(0.0, |(_, &v)| v);
                assert!(
                    factor.update_forrest_tomlin(pos, alpha_p),
                    "FT update failed at dim={dim} step={step} pos={pos}"
                );
                cols[pos] = new_col;
            }
        }
    }

    #[test]
    fn flip_ftran_preserves_saved_spike_for_forrest_tomlin() {
        let dim = 320;
        let mut cols = build_synthetic_basis(dim, 8, 4, 0x51A9);
        let mut factor = BasisFactor::new(dim);
        let res = factor.factorize(dim, |c, out| out.extend_from_slice(&cols[c]));
        assert_eq!(res.singular_cols, [] as [usize; 0]);

        let pos = 17usize;
        let mut entering_col = vec![(pos, 6.25), (pos + 2, -0.75), (pos + 5, 0.5)];
        entering_col.sort_by_key(|&(r, _)| r);

        let mut alpha_q = SparseVec::default();
        factor.ftran_sparse_save_spike(&entering_col, &mut alpha_q);
        let saved_before = factor.last_spike.clone();
        assert_ne!(saved_before, [] as [(usize, f64); 0]);

        // Interleave both ordered sparse flip-FTRAN and dense flip-FTRAN before FT update.
        let mut flip_out = SparseVec::default();
        factor.ftran_flip_ordered_sparse(&[(3, 2.5), (100, -1.25), (300, 0.75)], &mut flip_out);
        assert_eq!(
            factor.last_spike, saved_before,
            "ftran_flip_ordered_sparse must never clobber last_spike"
        );
        let mut dense_flip = vec![0.0_f64; dim];
        dense_flip[11] = -3.0;
        dense_flip[210] = 1.5;
        factor.ftran_dense(&mut dense_flip);
        assert_eq!(
            factor.last_spike, saved_before,
            "ftran_dense must never clobber last_spike"
        );

        let alpha_p = alpha_q
            .indices
            .iter()
            .zip(alpha_q.values.iter())
            .find(|&(&i, _)| i == pos)
            .map_or(0.0, |(_, &v)| v);
        assert!(factor.update_forrest_tomlin(pos, alpha_p));
        cols[pos] = entering_col;

        // Verify updated factorization solves B x = b accurately.
        let rhs: Vec<f64> = (0..dim).map(|i| ((i % 7) as f64) - 3.0).collect();
        let mut x = rhs.clone();
        factor.ftran_dense(&mut x);
        let bx = mat_vec(&cols, &x);
        for (a, b) in bx.iter().zip(rhs.iter()) {
            assert!((a - b).abs() < 1e-10, "post-FT residual {a} vs {b}");
        }
    }

    #[test]
    fn ft_eta_bloom_filter_matches_dense_bit_for_bit_across_48_updates() {
        use super::super::lu_adaptive::AdaptiveMode;

        // Use dim = 420 (> 128 bloom bits and >= MIN_HYPERSPARSE_DIM) with sparse blocks
        // so both bloom skips and multi-eta chain hits are heavily exercised.
        let dim = 420usize;
        let mut cols = build_synthetic_basis(dim, 6, 4, 0xB100_1234);
        let mut factor = BasisFactor::new(dim);
        let res = factor.factorize(dim, |c, out| out.extend_from_slice(&cols[c]));
        assert_eq!(res.singular_cols, [] as [usize; 0]);
        factor.set_adaptive_mode(AdaptiveMode::SparseOnly);

        let mut rng = 0x5EED_B100_u64;
        let mut sp = SparseVec::default();
        let mut sp_bloom = SparseVec::default();
        let mut sp_unfiltered = SparseVec::default();
        let mut flip_out = SparseVec::default();

        for step in 0..48usize {
            let pos = (step * 17 + 3) % dim;
            let mut new_col = vec![
                (pos, 5.5 + ((step % 7) as f64) * 0.25),
                ((pos + 1) % dim, -0.4),
                ((pos + 131) % dim, 0.25),
            ];
            new_col.sort_by_key(|&(r, _)| r);
            new_col.dedup_by_key(|e| e.0);

            factor.ftran_sparse_save_spike(&new_col, &mut sp);
            let alpha_p = sp
                .indices
                .iter()
                .zip(sp.values.iter())
                .find(|&(&i, _)| i == pos)
                .map_or(0.0, |(_, &v)| v);
            assert!(
                factor.update_forrest_tomlin(pos, alpha_p),
                "FT update failed at step {step}"
            );
            cols[pos] = new_col;
            assert_eq!(factor.ft_eta_sigs.len(), factor.ft_eta_rows.len());

            // Build a sparse RHS touching 3 rows across distinct 128-bit bloom buckets.
            let r0 = (xorshift64(&mut rng) as usize) % dim;
            let r1 = (r0 + 137) % dim;
            let r2 = (r0 + 271) % dim;
            let rhs_entries = [(r0, 1.5), (r1, -0.75), (r2, 0.25)];
            let mut dense_rhs = vec![0.0_f64; dim];
            for &(r, v) in &rhs_entries {
                dense_rhs[r] += v;
            }

            // 1. Ordered sparse FTRAN (bloom-filtered) must match ftran_dense bit-for-bit.
            factor.ftran_dense(&mut dense_rhs);
            factor.ftran_flip_ordered_sparse(&rhs_entries, &mut flip_out);
            let mut flip_dense = vec![0.0_f64; dim];
            for (&i, &v) in flip_out.indices.iter().zip(flip_out.values.iter()) {
                flip_dense[i] = v;
            }
            for i in 0..dim {
                assert_eq!(
                    flip_dense[i].to_bits(),
                    dense_rhs[i].to_bits(),
                    "ordered flip-FTRAN bloom mismatch at step {step}, idx {i}"
                );
            }

            // 2. Bloom-filtered ftran_sparse must match unfiltered ftran_sparse bit-for-bit
            //    and match ftran_dense within numerical tolerance.
            let mut unfiltered = factor.clone();
            unfiltered.ft_eta_sigs.fill(u128::MAX);
            factor.ftran_sparse(&rhs_entries, &mut sp_bloom);
            unfiltered.ftran_sparse(&rhs_entries, &mut sp_unfiltered);
            assert_eq!(sp_bloom.indices, sp_unfiltered.indices);
            for (&a, &b) in sp_bloom.values.iter().zip(sp_unfiltered.values.iter()) {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "ftran_sparse bloom vs unfiltered mismatch at step {step}"
                );
            }

            let mut sparse_dense = vec![0.0_f64; dim];
            for (&i, &v) in sp_bloom.indices.iter().zip(sp_bloom.values.iter()) {
                sparse_dense[i] = v;
            }
            for i in 0..dim {
                assert!(
                    (sparse_dense[i] - dense_rhs[i]).abs() < 1e-11,
                    "ftran_sparse vs dense mismatch at step {step}, idx {i}: {} vs {}",
                    sparse_dense[i],
                    dense_rhs[i]
                );
            }

            // 3. Also verify bloom-filtered ftran_sparse_via_dense matches unfiltered bit-for-bit.
            factor.set_adaptive_mode(AdaptiveMode::DenseOnly);
            unfiltered.set_adaptive_mode(AdaptiveMode::DenseOnly);
            factor.ftran_sparse(&rhs_entries, &mut sp_bloom);
            unfiltered.ftran_sparse(&rhs_entries, &mut sp_unfiltered);
            assert_eq!(sp_bloom.indices, sp_unfiltered.indices);
            for (&a, &b) in sp_bloom.values.iter().zip(sp_unfiltered.values.iter()) {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "ftran_sparse_via_dense bloom vs unfiltered mismatch at step {step}"
                );
            }
            factor.set_adaptive_mode(AdaptiveMode::SparseOnly);
        }

        assert!(
            factor.ft_eta_rows.len() >= 20,
            "expected substantial non-empty FT etas across 48 updates, got {}",
            factor.ft_eta_rows.len()
        );
    }

    #[test]
    fn adaptive_dispatch_switches_between_dense_and_hypersparse_deterministically() {
        use super::super::lu_adaptive::{FTRAN_OUTPUT_DENSITY_THRESHOLD, MIN_HYPERSPARSE_DIM};

        // 1. Small basis (< MIN_HYPERSPARSE_DIM): always prefers dense.
        let small_dim = MIN_HYPERSPARSE_DIM.saturating_sub(32).max(16);
        let small_cols = build_synthetic_basis(small_dim, 4, 0, 11);
        let mut small_f = BasisFactor::new(small_dim);
        small_f.factorize(small_dim, |c, out| out.extend_from_slice(&small_cols[c]));
        assert!(!small_f.prefer_hypersparse_flip(2));
        assert!(!small_f.should_use_sparse_btran());

        // 2. Large block-diagonal basis: stays hyper-sparse.
        let big_dim = MIN_HYPERSPARSE_DIM.max(384);
        let sparse_cols = build_synthetic_basis(big_dim, 6, 0, 22);
        let mut factor = BasisFactor::new(big_dim);
        factor.factorize(big_dim, |c, out| out.extend_from_slice(&sparse_cols[c]));
        let mut out = SparseVec::default();
        for i in 0..32 {
            factor.btran_unit(i, &mut out);
            factor.ftran_sparse(&[(i, 1.0)], &mut out);
            factor.ftran_flip_ordered_sparse(&[(i, 1.0)], &mut out);
        }
        let (_col_ema, tau_ema, flip_ema, btran_ema) = factor.adaptive_emas();
        assert!(tau_ema < FTRAN_OUTPUT_DENSITY_THRESHOLD);
        assert!(flip_ema < FTRAN_OUTPUT_DENSITY_THRESHOLD);
        assert!(btran_ema < FTRAN_OUTPUT_DENSITY_THRESHOLD);
        assert!(factor.prefer_hypersparse_flip(2));
        assert!(factor.should_use_sparse_btran());

        // 3. Dense-coupled basis: EMA rises above threshold and switches to dense.
        let dense_cols = build_synthetic_basis(big_dim, big_dim / 2, 16, 33);
        // Make a dense lower-triangular coupling chain so single-entry RHS fills >50% of rows.
        let mut linked_cols = dense_cols;
        for (c, col) in linked_cols.iter_mut().enumerate().take(big_dim - 1) {
            if !col.iter().any(|&(r, _)| r == c + 1) {
                col.push((c + 1, 0.25));
                col.sort_by_key(|&(r, _)| r);
            }
        }
        factor.factorize(big_dim, |c, out| out.extend_from_slice(&linked_cols[c]));
        assert_eq!(factor.adaptive_emas(), (0.0, 0.0, 0.0, 0.0));
        for _ in 0..16 {
            factor.ftran_sparse(&[(0, 1.0)], &mut out);
            factor.btran_unit(big_dim - 1, &mut out);
        }
        assert!(
            !factor.should_use_sparse_ftran(1, false),
            "dense-fill FTRAN should switch to dense mode"
        );
        assert!(
            !factor.should_use_sparse_btran(),
            "dense-fill BTRAN should switch to dense mode"
        );

        // 4. Periodic probe recovery: feeding sparse outputs in dense mode returns to hyper-sparse.
        for _ in 0..64 {
            factor.record_flip_dense_density(1, big_dim);
        }
        assert!(!factor.prefer_hypersparse_flip(1));
        for _ in 0..64 {
            factor.record_flip_dense_density(1, 2);
        }
        assert!(
            factor.prefer_hypersparse_flip(1),
            "periodic density probe should re-enable hyper-sparse when basis becomes sparse"
        );
    }

    fn bench_crossover_row(dim: usize, blk: usize, cpl: usize, reps: usize) {
        use super::super::lu_adaptive::AdaptiveMode;
        use crate::budget::Timer;

        let cols = build_synthetic_basis(dim, blk, cpl, 0x9001 + (dim * 31 + blk) as u64);
        let mut f = BasisFactor::new(dim);
        let res = f.factorize(dim, |c, out| out.extend_from_slice(&cols[c]));
        assert_eq!(res.singular_cols, [] as [usize; 0]);

        let mut out = SparseVec::default();
        let mut sum_nnz = 0usize;
        for i in 0..32usize {
            f.ftran_sparse(&[((i * 19) % dim, 1.0)], &mut out);
            sum_nnz += out.len();
        }
        let avg_density_pct = 100.0 * (sum_nnz as f64) / ((32 * dim) as f64);

        let bench_ftran = |fac: &mut BasisFactor, mode: AdaptiveMode| -> f64 {
            fac.set_adaptive_mode(mode);
            let mut sp = SparseVec::default();
            let t = Timer::start();
            for i in 0..reps {
                fac.ftran_sparse(
                    &[((i * 17) % dim, 1.0), ((i * 31 + 3) % dim, -0.5)],
                    &mut sp,
                );
            }
            (t.elapsed_s() * 1e6) / (reps as f64)
        };
        let bench_btran = |fac: &mut BasisFactor, mode: AdaptiveMode| -> f64 {
            fac.set_adaptive_mode(mode);
            let mut sp = SparseVec::default();
            let t = Timer::start();
            for i in 0..reps {
                fac.btran_unit((i * 23) % dim, &mut sp);
            }
            (t.elapsed_s() * 1e6) / (reps as f64)
        };

        let fd = bench_ftran(&mut f, AdaptiveMode::DenseOnly);
        let fs = bench_ftran(&mut f, AdaptiveMode::SparseOnly);
        f.factorize(dim, |c, o| o.extend_from_slice(&cols[c]));
        let fa = bench_ftran(&mut f, AdaptiveMode::Auto);

        let bd = bench_btran(&mut f, AdaptiveMode::DenseOnly);
        let bs = bench_btran(&mut f, AdaptiveMode::SparseOnly);
        f.factorize(dim, |c, o| o.extend_from_slice(&cols[c]));
        let ba = bench_btran(&mut f, AdaptiveMode::Auto);

        let mut dense_rhs = vec![0.0_f64; dim];
        let t_fd = Timer::start();
        for i in 0..reps {
            dense_rhs.fill(0.0);
            dense_rhs[(i * 17) % dim] = 1.0;
            dense_rhs[(i * 31 + 3) % dim] = -0.5;
            f.ftran_dense(&mut dense_rhs);
        }
        let flip_d = (t_fd.elapsed_s() * 1e6) / (reps as f64);

        let mut sp = SparseVec::default();
        let t_fo = Timer::start();
        for i in 0..reps {
            f.ftran_flip_ordered_sparse(
                &[((i * 17) % dim, 1.0), ((i * 31 + 3) % dim, -0.5)],
                &mut sp,
            );
        }
        let flip_o = (t_fo.elapsed_s() * 1e6) / (reps as f64);

        println!(
            "{dim:>5} {blk:>6} {cpl:>6} {avg_density_pct:>6.2}% | {fd:>10.2} {fs:>10.2} {fa:>10.2} | {bd:>10.2} {bs:>10.2} {ba:>10.2} | {flip_d:>10.2} {flip_o:>10.2}"
        );
    }

    #[test]
    #[ignore = "synthetic dense vs adaptive hyper-sparse crossover benchmark (run with --profile dev-opt -- --ignored --nocapture)"]
    fn synthetic_dense_vs_hypersparse_crossover_curve() {
        println!(
            "\n{:>5} {:>6} {:>6} {:>7} | {:>10} {:>10} {:>10} | {:>10} {:>10} {:>10} | {:>10} {:>10}",
            "dim",
            "blk",
            "cpl",
            "out_d%",
            "ftran_d(us)",
            "ftran_s(us)",
            "ftran_a(us)",
            "btran_d(us)",
            "btran_s(us)",
            "btran_a(us)",
            "flip_d(us)",
            "flip_o(us)"
        );

        let configs: &[(usize, usize, usize, usize)] = &[
            (128, 6, 0, 1000),
            (192, 6, 0, 1000),
            (256, 6, 0, 800),
            (384, 6, 0, 800),
            (512, 6, 0, 600),
            (1024, 6, 0, 400),
            (2048, 6, 0, 300),
            (4096, 6, 0, 200),
            (512, 16, 0, 600),
            (512, 32, 0, 600),
            (512, 64, 0, 500),
            (512, 128, 0, 400),
            (512, 256, 8, 300),
            (1024, 32, 0, 400),
            (1024, 64, 0, 400),
            (1024, 128, 0, 300),
            (1024, 256, 12, 200),
            (2048, 32, 0, 300),
            (2048, 128, 0, 200),
            (2048, 256, 16, 150),
        ];

        for &(dim, blk, cpl, reps) in configs {
            bench_crossover_row(dim, blk, cpl, reps);
        }
    }

    #[test]
    fn workspace_reuse_matches_fresh_factor_across_dims_and_singular_matrices() {
        let mut reused = BasisFactor::new(4);
        // 1) Non-singular 4x4 with fill-in
        let cols4 = [
            vec![(0, 2.0), (1, 1.0), (3, -0.5)],
            vec![(0, -1.0), (1, 3.0), (2, 2.0)],
            vec![(1, 0.5), (2, 4.0), (3, 1.0)],
            vec![(0, 1.5), (2, -1.0), (3, 5.0)],
        ];
        let res_r1 = reused.factorize(4, |c, out| out.extend_from_slice(&cols4[c]));
        assert_eq!(res_r1.singular_cols, []);

        // 2) Singular 3x3 (smaller dim after larger dim)
        let cols3_sing = [
            vec![(0, 1.0), (1, 2.0)],
            vec![(0, 2.0), (1, 4.0)],
            vec![(2, 3.0)],
        ];
        let res_sing = reused.factorize(3, |c, out| out.extend_from_slice(&cols3_sing[c]));
        assert_eq!(res_sing.singular_cols.len(), 1);

        // 3) Back to 4x4: must match a brand-new BasisFactor bit-for-bit on FTRAN and BTRAN.
        let res_r2 = reused.factorize(4, |c, out| out.extend_from_slice(&cols4[c]));
        let mut fresh = BasisFactor::new(4);
        let res_f = fresh.factorize(4, |c, out| out.extend_from_slice(&cols4[c]));
        assert_eq!(res_r2.lu_nnz, res_f.lu_nnz);
        assert_eq!(reused.row_perm, fresh.row_perm);
        assert_eq!(reused.col_perm, fresh.col_perm);
        assert_eq!(reused.u_diag, fresh.u_diag);

        let mut x_r = vec![1.0, -2.0, 3.5, 0.25];
        let mut x_f = x_r.clone();
        reused.ftran_dense(&mut x_r);
        fresh.ftran_dense(&mut x_f);
        assert_eq!(x_r, x_f);

        let mut y_r = vec![-0.5, 4.0, 1.25, -3.0];
        let mut y_f = y_r.clone();
        reused.btran_dense(&mut y_r);
        fresh.btran_dense(&mut y_f);
        assert_eq!(y_r, y_f);
    }

    #[test]
    fn btran_unit_exact_and_factorize_exact_preserve_sub_drop_tol_multipliers() {
        let mut fac_dense = BasisFactor::new(2);
        let res = fac_dense.factorize_exact(2, |c, out| {
            if c == 0 {
                out.push((0, 1_048_576.0));
            } else {
                out.push((0, 2.0_f64.powi(-20)));
                out.push((1, 2.0_f64.powi(35)));
            }
        });
        assert_eq!(res.singular_cols, []);
        let mut rho = SparseVec::default();
        fac_dense.btran_unit_exact(0, &mut rho);
        let r1 = rho
            .indices
            .iter()
            .zip(rho.values.iter())
            .find_map(|(&i, &v)| (i == 1).then_some(v));
        let expected = -2.0_f64.powi(-75);
        assert!(
            r1.is_some_and(|v| (v - expected).abs() <= 1e-12 * expected.abs()),
            "dense exact BTRAN/LU lost sub-DROP_TOL multiplier: got {r1:?}, expected {expected:e}"
        );

        let dim = 400;
        let mut fac_sparse = BasisFactor::new(dim);
        let res_s = fac_sparse.factorize_exact(dim, |c, out| match c {
            0 => out.push((0, 1_048_576.0)),
            1 => {
                out.push((0, 0.000_976_562_5));
                out.push((1, 2_097_152.0));
            }
            _ => out.push((c, 1.0)),
        });
        assert_eq!(res_s.singular_cols, []);
        fac_sparse.adaptive.mode = crate::lp::lu_adaptive::AdaptiveMode::SparseOnly;
        fac_sparse.btran_unit_exact(0, &mut rho);
        let r1_s = rho
            .indices
            .iter()
            .zip(rho.values.iter())
            .find_map(|(&i, &v)| (i == 1).then_some(v));
        let expected_s = -2.0_f64.powi(-51);
        assert!(
            r1_s.is_some_and(|v| (v - expected_s).abs() <= 1e-12 * expected_s.abs()),
            "hypersparse exact BTRAN lost sub-DROP_TOL multiplier: got {r1_s:?}, expected {expected_s:e}"
        );

        let mut fac_seed = BasisFactor::new(dim);
        let res_seed = fac_seed.factorize_exact(dim, |c, out| match c {
            0 => out.push((0, 1.0)),
            1 => {
                out.push((1, 1.0));
                out.push((2, 2.0_f64.powi(30)));
            }
            2 => {
                out.push((0, 2.0_f64.powi(-51)));
                out.push((2, 1.0));
            }
            _ => out.push((c, 1.0)),
        });
        assert_eq!(res_seed.singular_cols, []);
        fac_seed.adaptive.mode = crate::lp::lu_adaptive::AdaptiveMode::SparseOnly;
        fac_seed.btran_unit_exact(0, &mut rho);
        let r1_seed = rho
            .indices
            .iter()
            .zip(rho.values.iter())
            .find_map(|(&i, &v)| (i == 1).then_some(v));
        let expected_seed = 2.0_f64.powi(-21);
        assert!(
            r1_seed.is_some_and(|v| (v - expected_seed).abs() <= 1e-12 * expected_seed),
            "hypersparse exact BTRAN lost sub-DROP_TOL U^T->L^T seed: got {r1_seed:?}, expected {expected_seed:e}"
        );
    }

    #[test]
    fn dense_rows_with_many_row_singleton_pivots_factorize_and_solve_accurately() {
        let dim = 400usize;
        let singletons = 200usize;
        let mut cols = vec![Vec::new(); dim];

        for (c, col) in cols.iter_mut().enumerate().take(singletons) {
            col.push((c, 2.0 + ((c % 7) as f64) * 0.25));
            for r in singletons..dim {
                let sign = if (r + c).is_multiple_of(2) { 1.0 } else { -1.0 };
                let val = sign * (0.05 + (((r * 13 + c * 7) % 11) as f64) * 0.01);
                col.push((r, val));
            }
        }

        for (offset, col) in cols[singletons..dim].iter_mut().enumerate() {
            let c = singletons + offset;
            col.push((c, 25.0 + ((offset % 5) as f64) * 0.5));
            let r1 = singletons + (offset + 1) % (dim - singletons);
            let r2 = singletons + (offset + 7) % (dim - singletons);
            col.push((r1, -0.75));
            col.push((r2, 0.35));
            col.sort_by_key(|&(r, _)| r);
        }

        let mut factor = BasisFactor::new(dim);
        let res = factor.factorize(dim, |c, out| out.extend_from_slice(&cols[c]));
        assert_eq!(res.singular_cols, [] as [usize; 0]);
        assert_eq!(res.singular_rows, [] as [usize; 0]);

        let rhs: Vec<f64> = (0..dim)
            .map(|i| (((i * 17 + 3) % 19) as f64 - 9.0) * 0.5)
            .collect();

        let mut x = rhs.clone();
        factor.ftran_dense(&mut x);
        let bx = mat_vec(&cols, &x);
        for (i, (&a, &b)) in bx.iter().zip(rhs.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-10,
                "dense-row singleton FTRAN mismatch at row {i}: {a} vs {b}"
            );
        }

        let mut y = rhs.clone();
        factor.btran_dense(&mut y);
        let bty = mat_t_vec(&cols, &y);
        for (i, (&a, &b)) in bty.iter().zip(rhs.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-10,
                "dense-row singleton BTRAN mismatch at col {i}: {a} vs {b}"
            );
        }
    }

    #[test]
    fn branch_b_cancellation_updates_moved_entry_and_creates_column_singleton() {
        let cols: Vec<Vec<(usize, f64)>> = vec![
            vec![(0, 2.0), (1, 2.0)],
            vec![(0, 1.0), (1, 1.0), (2, 6.0)],
            vec![(1, 1.0), (2, 0.5), (3, 7.0), (4, -0.5), (5, 0.25)],
            vec![(0, 2.0), (1, 5.0), (3, 0.5), (4, 8.0), (5, -0.5)],
            vec![(1, 1.0), (2, -0.5), (3, 1.0), (4, 1.0), (5, 9.0)],
            vec![(2, 0.25), (3, -0.5), (4, 0.5), (5, 10.0)],
        ];

        let mut factor = BasisFactor::new(6);
        let res = factor.factorize(6, |c, out| out.extend_from_slice(&cols[c]));
        assert_eq!(res.singular_cols, [] as [usize; 0]);
        assert_eq!(res.singular_rows, [] as [usize; 0]);

        let rhs = vec![1.5, -2.25, 3.0, -0.75, 4.5, -1.0];
        let mut x = rhs.clone();
        factor.ftran_dense(&mut x);
        let bx = mat_vec(&cols, &x);
        for (i, (&a, &b)) in bx.iter().zip(rhs.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-11,
                "Branch B cancellation FTRAN mismatch at row {i}: {a} vs {b}"
            );
        }

        let mut y = rhs.clone();
        factor.btran_dense(&mut y);
        let bty = mat_t_vec(&cols, &y);
        for (i, (&a, &b)) in bty.iter().zip(rhs.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-11,
                "Branch B cancellation BTRAN mismatch at col {i}: {a} vs {b}"
            );
        }

        let mut sp = SparseVec::default();
        for p in 0..6 {
            factor.btran_unit(p, &mut sp);
            let mut v = vec![0.0; 6];
            for (&i, &val) in sp.indices.iter().zip(sp.values.iter()) {
                v[i] = val;
            }
            let btv = mat_t_vec(&cols, &v);
            for (j, &val) in btv.iter().enumerate() {
                let expected = if j == p { 1.0 } else { 0.0 };
                assert!(
                    (val - expected).abs() < 1e-11,
                    "Branch B cancellation btran_unit({p}) mismatch at col {j}: {val} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn factorize_exact_handles_cancellations_sub_drop_tol_and_workspace_reuse() {
        let tiny = 2.0_f64.powi(-60);
        let cols_exact: Vec<Vec<(usize, f64)>> = vec![
            vec![(0, 2.0), (1, 2.0), (2, 2.0 * tiny)],
            vec![(0, 1.0), (1, 1.0), (2, 4.0)],
            vec![(0, 3.0), (1, 7.0), (2, 1.0), (3, 5.0)],
            vec![(1, 2.0), (2, -1.0), (3, 6.0)],
        ];

        let mut reused = BasisFactor::new(4);
        let res_exact = reused.factorize_exact(4, |c, out| out.extend_from_slice(&cols_exact[c]));
        assert_eq!(res_exact.singular_cols, [] as [usize; 0]);

        let mut fresh = BasisFactor::new(4);
        fresh.factorize_exact(4, |c, out| out.extend_from_slice(&cols_exact[c]));

        let mut rho_reused = SparseVec::default();
        let mut rho_fresh = SparseVec::default();
        for p in 0..4 {
            reused.btran_unit_exact(p, &mut rho_reused);
            fresh.btran_unit_exact(p, &mut rho_fresh);
            assert_eq!(rho_reused.indices, rho_fresh.indices);
            for (&a, &b) in rho_reused.values.iter().zip(rho_fresh.values.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            let mut y = vec![0.0; 4];
            for (&i, &v) in rho_reused.indices.iter().zip(rho_reused.values.iter()) {
                y[i] = v;
            }
            let bty = mat_t_vec(&cols_exact, &y);
            for (j, &val) in bty.iter().enumerate() {
                let expected = if j == p { 1.0 } else { 0.0 };
                assert!(
                    (val - expected).abs() < 1e-11,
                    "factorize_exact btran_unit_exact({p}) mismatch at col {j}: {val} vs {expected}"
                );
            }
        }

        let big_cols = build_synthetic_basis(16, 4, 2, 0x7777);
        let res_big = reused.factorize(16, |c, out| out.extend_from_slice(&big_cols[c]));
        assert_eq!(res_big.singular_cols, [] as [usize; 0]);

        let res_zero = reused.factorize_exact(0, |_, _| {});
        assert_eq!(res_zero.singular_cols, [] as [usize; 0]);
        assert_eq!(res_zero.lu_nnz, 0);

        let small_cols = [vec![(0, 3.0), (1, 1.0)], vec![(0, -2.0), (1, 5.0)]];
        let res_small = reused.factorize_exact(2, |c, out| out.extend_from_slice(&small_cols[c]));
        assert_eq!(res_small.singular_cols, [] as [usize; 0]);

        let res_back = reused.factorize_exact(4, |c, out| out.extend_from_slice(&cols_exact[c]));
        assert_eq!(res_back.singular_cols, [] as [usize; 0]);
        let rhs = vec![1.0, -3.0, 2.5, -0.5];
        let mut x_reused = rhs.clone();
        let mut x_fresh = rhs.clone();
        reused.ftran_dense(&mut x_reused);
        fresh.ftran_dense(&mut x_fresh);
        for (i, (&a, &b)) in x_reused.iter().zip(x_fresh.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "workspace reuse mismatch vs fresh factorize_exact at {i}: {a} vs {b}"
            );
        }
    }
}
