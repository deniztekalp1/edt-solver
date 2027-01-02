//! Sparse Markowitz LU factorization with threshold partial pivoting and Forrest-Tomlin updates.
//!
//! Represents a basis matrix `B` (dimension `m x m`) as `P B Q = L R_1 R_2 ... R_t U`,
//! where `L` is static unit lower triangular (CSC + CSR), `R_1 .. R_t` are sparse
//! Forrest-Tomlin elementary row-eta updates stored in a flat arena, and `U` is
//! dynamically maintained upper triangular in topological order.

mod solve;

use std::mem::size_of_val;

use self::solve::{CachedFtRowEta, SparseLists, build_u_pair_flat};
use super::lu_adaptive::{AdaptiveSnapshot, AdaptiveState};

const PIVOT_ZERO_TOL: f64 = 1e-12;
pub(super) const DROP_TOL: f64 = 1e-15;
const THRESHOLD_U: f64 = 0.1;
const MARKOWITZ_SEARCH_LIMIT: usize = 6;

/// Result of factorizing an `m x m` basis matrix.
#[derive(Debug, Clone)]
pub struct FactorResult {
    pub singular_cols: Vec<usize>,
    pub singular_rows: Vec<usize>,
    pub lu_nnz: usize,
}

/// Sparse vector represented as parallel `(indices, values)`.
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

// ---------------------------------------------------------------------------
// Cohesive LU persistent core + snapshot + solve scratch + factor workspace
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(super) struct LuPerm {
    pub(super) row_perm: Vec<usize>,
    pub(super) row_inv: Vec<usize>,
    pub(super) col_perm: Vec<usize>,
    pub(super) col_inv: Vec<usize>,
}

#[derive(Debug, Clone)]
pub(super) struct LowerFactor {
    pub(super) col_starts: Vec<usize>,
    pub(super) col_rows: Vec<u32>,
    pub(super) col_vals: Vec<f64>,
    pub(super) row_starts: Vec<usize>,
    pub(super) row_cols: Vec<u32>,
    pub(super) row_vals: Vec<f64>,
}

#[derive(Debug, Clone)]
pub(super) struct UpperFactor {
    pub(super) diag: Vec<f64>,
    pub(super) cols: SparseLists,
    pub(super) rows: SparseLists,
    pub(super) initial_nnz: usize,
    pub(super) nnz: usize,
}

#[derive(Debug, Clone, Default)]
pub(super) struct ActiveLists {
    pub(super) l_cols: Vec<u32>,
    pub(super) l_rows: Vec<u32>,
    pub(super) u_cols: Vec<u32>,
    pub(super) u_div_cols: Vec<u32>,
    pub(super) u_rows: Vec<u32>,
    pub(super) u_div_rows: Vec<u32>,
}

impl ActiveLists {
    pub(super) fn clear(&mut self) {
        self.l_cols.clear();
        self.l_rows.clear();
        self.u_cols.clear();
        self.u_div_cols.clear();
        self.u_rows.clear();
        self.u_div_rows.clear();
    }

    fn payload_bytes(&self) -> usize {
        size_of_val(self.l_cols.as_slice())
            + size_of_val(self.l_rows.as_slice())
            + size_of_val(self.u_cols.as_slice())
            + size_of_val(self.u_div_cols.as_slice())
            + size_of_val(self.u_rows.as_slice())
            + size_of_val(self.u_div_rows.as_slice())
    }
}

#[derive(Debug, Clone)]
pub(super) struct FtEtas {
    pub(super) rows: Vec<usize>,
    pub(super) starts: Vec<usize>,
    pub(super) cols: Vec<u32>,
    pub(super) vals: Vec<f64>,
    pub(super) sigs: Vec<u128>,
    pub(super) update_count: usize,
}

impl FtEtas {
    fn new() -> Self {
        Self {
            rows: Vec::new(),
            starts: vec![0],
            cols: Vec::new(),
            vals: Vec::new(),
            sigs: Vec::new(),
            update_count: 0,
        }
    }

    fn clear(&mut self) {
        self.rows.clear();
        self.starts.clear();
        self.starts.push(0);
        self.cols.clear();
        self.vals.clear();
        self.sigs.clear();
        self.update_count = 0;
    }

    fn payload_bytes(&self) -> usize {
        size_of_val(self.rows.as_slice())
            + size_of_val(self.starts.as_slice())
            + size_of_val(self.cols.as_slice())
            + size_of_val(self.vals.as_slice())
            + size_of_val(self.sigs.as_slice())
    }
}

#[derive(Debug, Clone)]
pub(super) struct LuCore {
    pub(super) dim: usize,
    pub(super) perm: LuPerm,
    pub(super) l: LowerFactor,
    pub(super) u: UpperFactor,
    pub(super) active: ActiveLists,
    pub(super) etas: FtEtas,
    pub(super) lu_nnz: usize,
    pub(super) factor_epoch: u64,
}

impl LuCore {
    fn new(dim: usize) -> Self {
        let perm: Vec<usize> = (0..dim).collect();
        Self {
            dim,
            perm: LuPerm {
                row_perm: perm.clone(),
                row_inv: perm.clone(),
                col_perm: perm.clone(),
                col_inv: perm,
            },
            l: LowerFactor {
                col_starts: vec![0; dim + 1],
                col_rows: Vec::new(),
                col_vals: Vec::new(),
                row_starts: vec![0; dim + 1],
                row_cols: Vec::new(),
                row_vals: Vec::new(),
            },
            u: UpperFactor {
                diag: vec![1.0; dim],
                cols: SparseLists::new(dim),
                rows: SparseLists::new(dim),
                initial_nnz: 0,
                nnz: 0,
            },
            active: ActiveLists::default(),
            etas: FtEtas::new(),
            lu_nnz: dim,
            factor_epoch: 0,
        }
    }

    fn payload_bytes(&self) -> usize {
        self.u.cols.clone_bytes()
            + self.u.rows.clone_bytes()
            + size_of_val(self.perm.row_perm.as_slice())
            + size_of_val(self.perm.row_inv.as_slice())
            + size_of_val(self.perm.col_perm.as_slice())
            + size_of_val(self.perm.col_inv.as_slice())
            + size_of_val(self.l.col_starts.as_slice())
            + size_of_val(self.l.col_rows.as_slice())
            + size_of_val(self.l.col_vals.as_slice())
            + size_of_val(self.l.row_starts.as_slice())
            + size_of_val(self.l.row_cols.as_slice())
            + size_of_val(self.l.row_vals.as_slice())
            + size_of_val(self.u.diag.as_slice())
            + self.active.payload_bytes()
            + self.etas.payload_bytes()
    }
}

#[derive(Debug, Clone)]
pub(super) struct SolveScratch {
    pub(super) last_spike: Vec<(usize, f64)>,
    pub(super) work: Vec<f64>,
    pub(super) work2: Vec<f64>,
    pub(super) mark: Vec<u32>,
    pub(super) stamp: u32,
    pub(super) dfs_stack: Vec<(usize, usize, usize)>,
    pub(super) order: Vec<usize>,
    pub(super) sinks_buf: Vec<usize>,
    pub(super) seeds_buf: Vec<(usize, f64)>,
    ft_row_eta: CachedFtRowEta,
}

impl SolveScratch {
    fn new(dim: usize) -> Self {
        Self {
            last_spike: Vec::new(),
            work: vec![0.0; dim],
            work2: vec![0.0; dim],
            mark: vec![0; dim],
            stamp: 1,
            dfs_stack: Vec::new(),
            order: Vec::new(),
            sinks_buf: Vec::new(),
            seeds_buf: Vec::new(),
            ft_row_eta: CachedFtRowEta::default(),
        }
    }
}

/// Compact snapshot of mathematical LU factorization state without solve scratch buffers.
#[derive(Debug, Clone)]
pub(in crate::lp) struct FactorSnapshot {
    core: LuCore,
    adaptive: AdaptiveSnapshot,
}

impl FactorSnapshot {
    #[inline]
    #[must_use]
    pub(in crate::lp) const fn lu_nnz(&self) -> usize {
        self.core.lu_nnz
    }

    pub(in crate::lp) fn payload_bytes(&self) -> usize {
        self.core.payload_bytes() + self.adaptive.payload_bytes()
    }
}

#[derive(Debug, Clone, Copy)]
struct RowEntry {
    col: u32,
    col_pos: u32,
    val: f64,
}

#[derive(Debug, Clone, Copy)]
struct ColEntry {
    row: u32,
    row_pos: u32,
}

#[derive(Debug, Default)]
struct ActiveGraph {
    rows: Vec<Vec<RowEntry>>,
    cols: Vec<Vec<ColEntry>>,
    row_elim: Vec<bool>,
    col_elim: Vec<bool>,
    row_buckets: Vec<Vec<usize>>,
    col_singletons: Vec<usize>,
    kept_buf: Vec<usize>,
}

#[derive(Debug, Default)]
struct ElimScratch {
    col_buf: Vec<(usize, f64)>,
    piv_col_buf: Vec<ColEntry>,
    elim_pos: Vec<usize>,
    elim_mark: Vec<u32>,
    elim_stamp: u32,
    counts_a: Vec<usize>,
    counts_b: Vec<usize>,
}

#[derive(Debug, Default)]
struct RawFactors {
    l_starts: Vec<usize>,
    l_rows: Vec<usize>,
    l_vals: Vec<f64>,
    u_starts: Vec<usize>,
    u_cols: Vec<usize>,
    u_vals: Vec<f64>,
}

#[derive(Debug, Default)]
struct FactorWorkspace {
    graph: ActiveGraph,
    elim: ElimScratch,
    raw: RawFactors,
}

impl Clone for FactorWorkspace {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl FactorWorkspace {
    fn prepare(&mut self, dim: usize) {
        if self.graph.rows.len() < dim {
            self.graph.rows.resize_with(dim, Vec::new);
        }
        for row in &mut self.graph.rows[..dim] {
            row.clear();
        }
        if self.graph.cols.len() < dim {
            self.graph.cols.resize_with(dim, Vec::new);
        }
        for col in &mut self.graph.cols[..dim] {
            col.clear();
        }
        self.elim.col_buf.clear();
        self.elim.piv_col_buf.clear();
        self.graph.row_elim.clear();
        self.graph.row_elim.resize(dim, false);
        self.graph.col_elim.clear();
        self.graph.col_elim.resize(dim, false);
        if self.graph.row_buckets.len() < 2 {
            self.graph.row_buckets.resize_with(2, Vec::new);
        }
        for b in &mut self.graph.row_buckets {
            b.clear();
        }
        self.graph.col_singletons.clear();
        self.graph.kept_buf.clear();
        if self.elim.elim_pos.len() < dim {
            self.elim.elim_pos.resize(dim, 0);
        }
        if self.elim.elim_mark.len() < dim {
            self.elim.elim_mark.resize(dim, 0);
        }
        self.elim.elim_stamp = self.elim.elim_stamp.wrapping_add(1);
        if self.elim.elim_stamp == 0 {
            self.elim.elim_mark[..dim].fill(0);
            self.elim.elim_stamp = 1;
        }
        self.raw.l_starts.clear();
        self.raw.l_starts.reserve(dim + 1);
        self.raw.l_starts.push(0);
        self.raw.l_rows.clear();
        self.raw.l_vals.clear();
        self.raw.u_starts.clear();
        self.raw.u_starts.reserve(dim + 1);
        self.raw.u_starts.push(0);
        self.raw.u_cols.clear();
        self.raw.u_vals.clear();
    }

    #[inline]
    fn insert_entry(&mut self, r: usize, c: usize, val: f64) {
        let (row_pos, col_pos) = (self.graph.rows[r].len(), self.graph.cols[c].len());
        self.graph.rows[r].push(RowEntry {
            col: c as u32,
            col_pos: col_pos as u32,
            val,
        });
        self.graph.cols[c].push(ColEntry {
            row: r as u32,
            row_pos: row_pos as u32,
        });
    }

    #[inline]
    fn swap_remove_from_row(&mut self, r: usize, row_pos: usize) -> f64 {
        let removed = self.graph.rows[r].swap_remove(row_pos);
        if row_pos < self.graph.rows[r].len() {
            let moved = self.graph.rows[r][row_pos];
            self.graph.cols[moved.col as usize][moved.col_pos as usize].row_pos = row_pos as u32;
        }
        removed.val
    }

    #[inline]
    fn swap_remove_from_col(&mut self, c: usize, col_pos: usize) {
        self.graph.cols[c].swap_remove(col_pos);
        if col_pos < self.graph.cols[c].len() {
            let moved = self.graph.cols[c][col_pos];
            self.graph.rows[moved.row as usize][moved.row_pos as usize].col_pos = col_pos as u32;
        }
    }

    #[inline]
    fn remove_entry(&mut self, r: usize, row_pos: usize) {
        let removed = self.graph.rows[r].swap_remove(row_pos);
        if row_pos < self.graph.rows[r].len() {
            let moved = self.graph.rows[r][row_pos];
            self.graph.cols[moved.col as usize][moved.col_pos as usize].row_pos = row_pos as u32;
        }
        self.swap_remove_from_col(removed.col as usize, removed.col_pos as usize);
    }

    fn update_fill_row(
        &mut self,
        dim: usize,
        r: usize,
        mult: f64,
        u_range: (usize, usize),
        drop_tol: f64,
    ) {
        self.elim.elim_stamp = self.elim.elim_stamp.wrapping_add(1);
        if self.elim.elim_stamp == 0 {
            self.elim.elim_mark[..dim].fill(0);
            self.elim.elim_stamp = 1;
        }
        let stamp = self.elim.elim_stamp;
        for (rp, re) in self.graph.rows[r].iter().enumerate() {
            let c = re.col as usize;
            self.elim.elim_mark[c] = stamp;
            self.elim.elim_pos[c] = rp;
        }
        for pos in u_range.0..u_range.1 {
            let c = self.raw.u_cols[pos];
            let delta = -mult * self.raw.u_vals[pos];
            if self.elim.elim_mark[c] == stamp {
                let rp = self.elim.elim_pos[c];
                let new_val = self.graph.rows[r][rp].val + delta;
                if new_val.abs() > drop_tol {
                    self.graph.rows[r][rp].val = new_val;
                } else {
                    let last_rp = self.graph.rows[r].len() - 1;
                    if rp < last_rp {
                        let moved_col = self.graph.rows[r][last_rp].col as usize;
                        self.elim.elim_pos[moved_col] = rp;
                    }
                    self.remove_entry(r, rp);
                    self.elim.elim_mark[c] = 0;
                    if self.graph.cols[c].len() == 1 {
                        self.graph.col_singletons.push(c);
                    }
                }
            } else if delta.abs() > drop_tol {
                let new_rp = self.graph.rows[r].len();
                self.insert_entry(r, c, delta);
                self.elim.elim_mark[c] = stamp;
                self.elim.elim_pos[c] = new_rp;
            }
        }
    }
}

/// Sparse LU factorization of a basis matrix with Forrest-Tomlin row-eta updates.
#[derive(Debug, Clone)]
pub struct BasisFactor {
    pub(super) core: LuCore,
    pub(super) scratch: SolveScratch,
    fac_ws: FactorWorkspace,
    pub(super) adaptive: AdaptiveState,
}

impl BasisFactor {
    #[must_use]
    pub fn new(dim: usize) -> Self {
        Self {
            core: LuCore::new(dim),
            scratch: SolveScratch::new(dim),
            fac_ws: FactorWorkspace::default(),
            adaptive: AdaptiveState::new(dim),
        }
    }

    #[must_use]
    pub const fn dim(&self) -> usize {
        self.core.dim
    }

    #[must_use]
    pub const fn num_etas(&self) -> usize {
        self.core.etas.update_count
    }

    #[must_use]
    pub fn eta_nnz(&self) -> usize {
        self.core.etas.vals.len()
    }

    #[must_use]
    pub const fn lu_nnz(&self) -> usize {
        self.core.lu_nnz
    }

    #[cfg(test)]
    pub(in crate::lp) fn scratch_work_mut(&mut self) -> &mut [f64] {
        &mut self.scratch.work
    }

    #[cfg(test)]
    pub(in crate::lp) fn push_last_spike(&mut self, entry: (usize, f64)) {
        self.scratch.last_spike.push(entry);
    }

    #[must_use]
    pub fn needs_refactor(&self, max_updates: usize) -> bool {
        self.core.etas.update_count >= max_updates
            || self.core.etas.vals.len() > self.core.lu_nnz.max(4 * self.core.dim).max(128)
            || self.core.u.nnz
                > self
                    .core
                    .u
                    .initial_nnz
                    .saturating_mul(3)
                    .max(4 * self.core.dim)
                    .max(128)
    }

    pub(in crate::lp) fn snapshot_bytes(&self) -> usize {
        self.core.payload_bytes() + self.adaptive.snapshot_bytes()
    }

    pub(in crate::lp) fn capture_snapshot(&self) -> FactorSnapshot {
        FactorSnapshot {
            core: self.core.clone(),
            adaptive: self.adaptive.capture_snapshot(),
        }
    }

    pub(in crate::lp) fn restore_snapshot(&mut self, snap: &FactorSnapshot) {
        let same_dim = self.core.dim == snap.core.dim;
        if !same_dim {
            self.core.dim = snap.core.dim;
            self.scratch.work.resize(snap.core.dim, 0.0);
            self.scratch.work.fill(0.0);
            self.scratch.work2.resize(snap.core.dim, 0.0);
            self.scratch.work2.fill(0.0);
            self.scratch.mark.resize(snap.core.dim, 0);
            self.scratch.mark.fill(0);
            self.scratch.stamp = 1;
        }
        let same_l = same_dim
            && snap.core.factor_epoch != 0
            && self.core.factor_epoch == snap.core.factor_epoch;
        if same_l && self.core.etas.update_count == snap.core.etas.update_count {
            self.adaptive
                .restore_snapshot(&snap.adaptive, snap.core.dim);
            self.scratch.last_spike.clear();
            self.scratch.ft_row_eta.invalidate();
            return;
        }
        if !same_l {
            self.core.perm.clone_from(&snap.core.perm);
            self.core.l.clone_from(&snap.core.l);
            self.core.active.clone_from(&snap.core.active);
            self.core.lu_nnz = snap.core.lu_nnz;
            self.core.u.initial_nnz = snap.core.u.initial_nnz;
            self.core.factor_epoch = snap.core.factor_epoch;
        }
        self.core.u.diag.clone_from(&snap.core.u.diag);
        self.core.u.cols.clone_from(&snap.core.u.cols);
        self.core.u.rows.clone_from(&snap.core.u.rows);
        self.core.u.nnz = snap.core.u.nnz;
        self.core.etas.clone_from(&snap.core.etas);
        self.scratch.last_spike.clear();
        self.scratch.ft_row_eta.invalidate();
        self.adaptive
            .restore_snapshot(&snap.adaptive, snap.core.dim);
    }

    pub fn factorize<F>(&mut self, dim: usize, fill_col: F) -> FactorResult
    where
        F: FnMut(usize, &mut Vec<(usize, f64)>),
    {
        self.factorize_inner::<false, F>(dim, fill_col)
    }

    pub fn factorize_exact<F>(&mut self, dim: usize, fill_col: F) -> FactorResult
    where
        F: FnMut(usize, &mut Vec<(usize, f64)>),
    {
        self.factorize_inner::<true, F>(dim, fill_col)
    }

    fn reset_for_factorize(&mut self, dim: usize) {
        self.core.dim = dim;
        self.core.etas.clear();
        self.scratch.last_spike.clear();
        self.scratch.ft_row_eta.invalidate();
        self.adaptive.reset_for_dim(dim);
        if self.scratch.work.len() != dim {
            self.scratch.work.resize(dim, 0.0);
            self.scratch.work2.resize(dim, 0.0);
            self.scratch.mark.resize(dim, 0);
        }
    }

    fn clear_zero_dim(&mut self) -> FactorResult {
        self.core.perm.row_perm.clear();
        self.core.perm.row_inv.clear();
        self.core.perm.col_perm.clear();
        self.core.perm.col_inv.clear();
        self.core.l.col_starts = vec![0];
        self.core.l.col_rows.clear();
        self.core.l.col_vals.clear();
        self.core.l.row_starts = vec![0];
        self.core.l.row_cols.clear();
        self.core.l.row_vals.clear();
        self.core.u.diag.clear();
        self.core.u.cols.clear_and_resize(0);
        self.core.u.rows.clear_and_resize(0);
        self.core.active.clear();
        self.core.lu_nnz = 0;
        self.core.u.initial_nnz = 0;
        self.core.u.nnz = 0;
        FactorResult {
            singular_cols: Vec::new(),
            singular_rows: Vec::new(),
            lu_nnz: 0,
        }
    }

    fn eliminate_pivot(
        &mut self,
        dim: usize,
        piv: (usize, usize, f64),
        drop_tol: f64,
        min_row_deg: &mut usize,
    ) {
        let (piv_r, piv_c, piv_val) = piv;
        let ws = &mut self.fac_ws;
        ws.graph.row_elim[piv_r] = true;
        ws.graph.col_elim[piv_c] = true;
        self.core.perm.row_perm.push(piv_r);
        self.core.perm.col_perm.push(piv_c);
        self.core.u.diag.push(piv_val);

        let u_start = ws.raw.u_cols.len();
        for rp in 0..ws.graph.rows[piv_r].len() {
            let entry = ws.graph.rows[piv_r][rp];
            let c = entry.col as usize;
            if c != piv_c {
                ws.raw.u_cols.push(c);
                ws.raw.u_vals.push(entry.val);
                ws.swap_remove_from_col(c, entry.col_pos as usize);
                if ws.graph.cols[c].len() == 1 {
                    ws.graph.col_singletons.push(c);
                }
            }
        }
        ws.graph.rows[piv_r].clear();
        let u_end = ws.raw.u_cols.len();
        ws.raw.u_starts.push(u_end);

        ws.elim.piv_col_buf.clear();
        ws.elim.piv_col_buf.extend_from_slice(&ws.graph.cols[piv_c]);
        ws.graph.cols[piv_c].clear();

        for idx in 0..ws.elim.piv_col_buf.len() {
            let entry = ws.elim.piv_col_buf[idx];
            let r = entry.row as usize;
            if r == piv_r {
                continue;
            }
            let a_rc = ws.swap_remove_from_row(r, entry.row_pos as usize);
            let mult = a_rc / piv_val;
            if mult.abs() > drop_tol {
                ws.raw.l_rows.push(r);
                ws.raw.l_vals.push(mult);
                if u_start < u_end {
                    ws.update_fill_row(dim, r, mult, (u_start, u_end), drop_tol);
                }
            }
            let new_deg = ws.graph.rows[r].len();
            push_row_bucket(&mut ws.graph.row_buckets, new_deg, r);
            if new_deg > 0 && new_deg < *min_row_deg {
                *min_row_deg = new_deg;
            }
        }
        ws.raw.l_starts.push(ws.raw.l_rows.len());
    }

    fn finalize_factorized_lu(&mut self, dim: usize) -> usize {
        self.core.perm.row_inv.resize(dim, 0);
        self.core.perm.col_inv.resize(dim, 0);
        for k in 0..dim {
            self.core.perm.row_inv[self.core.perm.row_perm[k]] = k;
            self.core.perm.col_inv[self.core.perm.col_perm[k]] = k;
        }
        let ws = &mut self.fac_ws;
        self.core.l.col_starts.clear();
        self.core.l.col_starts.extend_from_slice(&ws.raw.l_starts);
        self.core.l.col_rows.clear();
        self.core.l.col_rows.reserve(ws.raw.l_rows.len());
        for &orig_r in &ws.raw.l_rows {
            self.core
                .l
                .col_rows
                .push(self.core.perm.row_inv[orig_r] as u32);
        }
        self.core.l.col_vals.clear();
        self.core.l.col_vals.extend_from_slice(&ws.raw.l_vals);
        transpose_sparse_into(
            dim,
            (
                &self.core.l.col_starts,
                &self.core.l.col_rows,
                &self.core.l.col_vals,
            ),
            (&mut ws.elim.counts_a, &mut ws.elim.counts_b),
            (
                &mut self.core.l.row_starts,
                &mut self.core.l.row_cols,
                &mut self.core.l.row_vals,
            ),
        );
        let u_nnz = build_u_pair_flat(
            &mut self.core.u.rows,
            &mut self.core.u.cols,
            (&ws.raw.u_starts, &ws.raw.u_cols, &ws.raw.u_vals),
            &self.core.perm.col_inv,
            (&mut ws.elim.counts_a, &mut ws.elim.counts_b),
        );
        let lu_nnz = self.core.l.col_vals.len() + u_nnz + dim;
        self.core.lu_nnz = lu_nnz;
        self.core.u.initial_nnz = u_nnz;
        self.core.u.nnz = u_nnz;
        self.rebuild_active_lists();
        let mut tag = self
            .core
            .factor_epoch
            .wrapping_add(1)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for (&r, &d) in self
            .core
            .perm
            .row_perm
            .iter()
            .zip(self.core.u.diag.iter())
            .take(32)
        {
            tag ^= (r as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ d.to_bits();
            tag = tag.rotate_left(13);
        }
        self.core.factor_epoch = if tag == 0 { 1 } else { tag };
        lu_nnz
    }

    fn factorize_inner<const EXACT: bool, F>(&mut self, dim: usize, mut fill_col: F) -> FactorResult
    where
        F: FnMut(usize, &mut Vec<(usize, f64)>),
    {
        let drop_tol = if EXACT { 0.0 } else { DROP_TOL };
        self.reset_for_factorize(dim);
        if dim == 0 {
            return self.clear_zero_dim();
        }
        debug_assert!(u32::try_from(dim).is_ok());
        self.fac_ws.prepare(dim);
        for c in 0..dim {
            self.fac_ws.elim.col_buf.clear();
            fill_col(c, &mut self.fac_ws.elim.col_buf);
            for idx in 0..self.fac_ws.elim.col_buf.len() {
                let (r, v) = self.fac_ws.elim.col_buf[idx];
                if v.abs() > drop_tol {
                    self.fac_ws.insert_entry(r, c, v);
                }
            }
        }
        for r in 0..dim {
            let deg = self.fac_ws.graph.rows[r].len();
            push_row_bucket(&mut self.fac_ws.graph.row_buckets, deg, r);
        }
        for c in 0..dim {
            if self.fac_ws.graph.cols[c].len() == 1 {
                self.fac_ws.graph.col_singletons.push(c);
            }
        }

        self.core.perm.row_perm.clear();
        self.core.perm.row_perm.reserve(dim);
        self.core.perm.col_perm.clear();
        self.core.perm.col_perm.reserve(dim);
        self.core.u.diag.clear();
        self.core.u.diag.reserve(dim);
        let (mut min_row_deg, mut singular_cols, mut singular_rows) =
            (1usize, Vec::new(), Vec::new());

        for _step in 0..dim {
            if let Some(piv) = select_pivot(dim, &mut self.fac_ws.graph, &mut min_row_deg) {
                self.eliminate_pivot(dim, piv, drop_tol, &mut min_row_deg);
            } else {
                let ws = &mut self.fac_ws;
                singular_rows.extend((0..dim).filter(|&r| !ws.graph.row_elim[r]));
                singular_cols.extend((0..dim).filter(|&c| !ws.graph.col_elim[c]));
                for (&r, &c) in singular_rows.iter().zip(&singular_cols) {
                    ws.graph.row_elim[r] = true;
                    ws.graph.col_elim[c] = true;
                    self.core.perm.row_perm.push(r);
                    self.core.perm.col_perm.push(c);
                    self.core.u.diag.push(1.0);
                    ws.raw.l_starts.push(ws.raw.l_rows.len());
                    ws.raw.u_starts.push(ws.raw.u_cols.len());
                }
                break;
            }
        }
        let lu_nnz = self.finalize_factorized_lu(dim);
        FactorResult {
            singular_cols,
            singular_rows,
            lu_nnz,
        }
    }

    fn compute_ft_row_eta(&mut self, k: usize) {
        if self
            .scratch
            .ft_row_eta
            .consume_if_matching(k, self.core.etas.update_count)
        {
            return;
        }
        self.scratch.ft_row_eta.entries.clear();
        if self.core.u.rows.is_list_empty(k) {
            return;
        }
        self.scratch.seeds_buf.clear();
        let (rc, rv) = self.core.u.rows.slices(k);
        for (&j, &v) in rc.iter().zip(rv.iter()) {
            self.scratch.seeds_buf.push((j as usize, v));
        }
        let stamp_r = self.next_stamp();
        self.scratch.order.clear();
        for idx in 0..self.scratch.seeds_buf.len() {
            let (j, v) = self.scratch.seeds_buf[idx];
            if self.scratch.mark[j] == stamp_r {
                self.scratch.work[j] += v;
            } else {
                self.scratch.work[j] = v;
                dfs_reach_lists(
                    j,
                    &self.core.u.rows,
                    &mut self.scratch.mark,
                    stamp_r,
                    &mut self.scratch.dfs_stack,
                    &mut self.scratch.order,
                    &mut self.scratch.work,
                );
            }
        }
        for idx_pos in (0..self.scratch.order.len()).rev() {
            let j = self.scratch.order[idx_pos];
            let wj = self.scratch.work[j];
            if wj == 0.0 {
                continue;
            }
            let rj = wj / self.core.u.diag[j];
            self.scratch.work[j] = rj;
            let (cols, vals) = self.core.u.rows.slices(j);
            for (&c, &val) in cols.iter().zip(vals.iter()) {
                self.scratch.work[c as usize] -= val * rj;
            }
        }
        for &j in &self.scratch.order {
            let val = self.scratch.work[j];
            self.scratch.work[j] = 0.0;
            if val.abs() > DROP_TOL {
                self.scratch.ft_row_eta.entries.push((j, val));
            }
        }
    }

    pub fn update_forrest_tomlin(&mut self, pivot_pos: usize, expected_pivot_alpha: f64) -> bool {
        if self.core.dim == 0 {
            return false;
        }
        let k = self.core.perm.col_inv[pivot_pos];
        self.compute_ft_row_eta(k);

        let stamp_v = self.next_stamp();
        for &(i, val) in &self.scratch.last_spike {
            self.scratch.mark[i] = stamp_v;
            self.scratch.work[i] = val;
        }
        let mut new_diag = if self.scratch.mark[k] == stamp_v {
            self.scratch.work[k]
        } else {
            0.0
        };
        for &(j, rj) in &self.scratch.ft_row_eta.entries {
            if self.scratch.mark[j] == stamp_v {
                new_diag -= rj * self.scratch.work[j];
            }
        }
        for &(i, _) in &self.scratch.last_spike {
            self.scratch.work[i] = 0.0;
        }

        let expected_diag = self.core.u.diag[k] * expected_pivot_alpha;
        let scale = 1.0_f64.max(new_diag.abs()).max(expected_diag.abs());
        if new_diag.abs() <= PIVOT_ZERO_TOL || (new_diag - expected_diag).abs() > 1e-4 * scale {
            return false;
        }

        self.core.u.nnz = self
            .core
            .u
            .nnz
            .saturating_sub(self.core.u.rows.list_len(k) + self.core.u.cols.list_len(k));
        for &j in self.core.u.rows.indices_slice(k) {
            self.core.u.cols.remove_first(j as usize, k);
        }
        self.core.u.rows.clear_list(k);
        for &i in self.core.u.cols.indices_slice(k) {
            self.core.u.rows.remove_first(i as usize, k);
        }
        self.core.u.cols.clear_list(k);

        self.core.u.diag[k] = new_diag;
        self.scratch.seeds_buf.clear();
        for idx in 0..self.scratch.last_spike.len() {
            let (i, val) = self.scratch.last_spike[idx];
            if i != k && val.abs() > DROP_TOL {
                self.scratch.seeds_buf.push((i, val));
                self.core.u.rows.push(i, (k, val));
                self.core.u.nnz += 1;
            }
        }
        self.core.u.cols.replace_list(k, &self.scratch.seeds_buf);
        self.adaptive.mark_u_moved(k);

        self.core.etas.update_count += 1;
        if !self.scratch.ft_row_eta.entries.is_empty() {
            self.core.etas.rows.push(k);
            let mut sig = 0u128;
            for &(j, val) in &self.scratch.ft_row_eta.entries {
                sig |= 1u128 << (j & 127);
                self.core.etas.cols.push(j as u32);
                self.core.etas.vals.push(val);
            }
            self.core.etas.sigs.push(sig);
            self.core.etas.starts.push(self.core.etas.cols.len());
        }
        true
    }
}

fn dfs_reach_lists(
    start_node: usize,
    adj: &SparseLists,
    mark: &mut [u32],
    stamp: u32,
    stack: &mut Vec<(usize, usize, usize)>,
    order: &mut Vec<usize>,
    work: &mut [f64],
) {
    mark[start_node] = stamp;
    let indices = adj.raw_indices();
    let (mut pos, mut end) = adj.list_range(start_node);
    let mut cur = start_node;
    stack.clear();
    loop {
        let mut descended = false;
        while pos < end {
            let next = indices[pos] as usize;
            pos += 1;
            if mark[next] != stamp {
                mark[next] = stamp;
                work[next] = 0.0;
                let (ns, ne) = adj.list_range(next);
                if ns == ne {
                    order.push(next);
                } else {
                    stack.push((cur, pos, end));
                    cur = next;
                    pos = ns;
                    end = ne;
                    descended = true;
                    break;
                }
            }
        }
        if !descended {
            order.push(cur);
            if let Some((p_cur, p_pos, p_end)) = stack.pop() {
                cur = p_cur;
                pos = p_pos;
                end = p_end;
            } else {
                break;
            }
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

fn transpose_sparse_into(
    dim: usize,
    src: (&[usize], &[u32], &[f64]),
    scratch: (&mut Vec<usize>, &mut Vec<usize>),
    dst: (&mut Vec<usize>, &mut Vec<u32>, &mut Vec<f64>),
) {
    let ((starts, indices, vals), (counts, cursor), (out_starts, out_indices, out_vals)) =
        (src, scratch, dst);
    counts.clear();
    counts.resize(dim, 0);
    for &idx in indices {
        counts[idx as usize] += 1;
    }
    out_starts.clear();
    out_starts.resize(dim + 1, 0);
    for i in 0..dim {
        out_starts[i + 1] = out_starts[i] + counts[i];
    }
    out_indices.resize(vals.len(), 0);
    out_vals.resize(vals.len(), 0.0);
    cursor.clear();
    cursor.extend_from_slice(&out_starts[..dim]);
    for major in 0..dim {
        let major_u32 = major as u32;
        for pos in starts[major]..starts[major + 1] {
            let minor = indices[pos] as usize;
            let d = cursor[minor];
            out_indices[d] = major_u32;
            out_vals[d] = vals[pos];
            cursor[minor] += 1;
        }
    }
}

fn pop_singleton_pivot(g: &mut ActiveGraph) -> Option<(usize, usize, f64)> {
    while let Some(r) = g.row_buckets[1].pop() {
        if !g.row_elim[r] && g.rows[r].len() == 1 {
            let entry = g.rows[r][0];
            if entry.val.abs() > PIVOT_ZERO_TOL {
                return Some((r, entry.col as usize, entry.val));
            }
        }
    }
    while let Some(c) = g.col_singletons.pop() {
        if !g.col_elim[c] && g.cols[c].len() == 1 {
            let ce = g.cols[c][0];
            let (r, rp) = (ce.row as usize, ce.row_pos as usize);
            let re = g.rows[r][rp];
            if re.val.abs() > PIVOT_ZERO_TOL {
                return Some((r, c, re.val));
            }
        }
    }
    None
}

fn scan_row_for_pivot(
    g: &ActiveGraph,
    r: usize,
    best: &mut Option<(usize, usize, f64, usize, f64)>,
) {
    let row = &g.rows[r];
    let row_max = row.iter().fold(0.0_f64, |acc, e| acc.max(e.val.abs()));
    if row_max <= PIVOT_ZERO_TOL {
        return;
    }
    let thresh = (THRESHOLD_U * row_max).max(PIVOT_ZERO_TOL);
    let r_deg_m1 = row.len().saturating_sub(1);
    for entry in row {
        let abs_v = entry.val.abs();
        if abs_v < thresh {
            continue;
        }
        let c = entry.col as usize;
        let score = r_deg_m1.saturating_mul(g.cols[c].len().saturating_sub(1));
        if best.is_none_or(|(_, _, _, bs, ba)| score < bs || (score == bs && abs_v > ba)) {
            *best = Some((r, c, entry.val, score, abs_v));
        }
    }
}

fn select_pivot(
    dim: usize,
    g: &mut ActiveGraph,
    min_row_deg: &mut usize,
) -> Option<(usize, usize, f64)> {
    if let Some(piv) = pop_singleton_pivot(g) {
        return Some(piv);
    }
    let (mut best, mut inspected, mut deg) = (None, 0usize, (*min_row_deg).max(2));
    while deg < g.row_buckets.len() && inspected < MARKOWITZ_SEARCH_LIMIT {
        g.kept_buf.clear();
        while let Some(r) = g.row_buckets[deg].pop() {
            if g.row_elim[r] || g.rows[r].len() != deg {
                continue;
            }
            g.kept_buf.push(r);
            inspected += 1;
            scan_row_for_pivot(g, r, &mut best);
            if inspected >= MARKOWITZ_SEARCH_LIMIT {
                break;
            }
        }
        if g.kept_buf.is_empty() {
            deg += 1;
            if inspected == 0 && deg > *min_row_deg {
                *min_row_deg = deg;
            }
            continue;
        }
        for &r in &g.kept_buf {
            g.row_buckets[deg].push(r);
        }
        if let Some((_, _, _, bs, _)) = best
            && bs <= (deg - 1).saturating_mul(deg - 1)
        {
            break;
        }
        deg += 1;
    }
    if let Some((r, c, v, _, _)) = best {
        return Some((r, c, v));
    }
    let mut fallback = None;
    for r in 0..dim {
        if !g.row_elim[r] && !g.rows[r].is_empty() {
            scan_row_for_pivot(g, r, &mut fallback);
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
        cols.iter()
            .map(|col| col.iter().map(|&(r, v)| v * y[r]).sum())
            .collect()
    }

    #[test]
    fn sparse_lists_build_slice_push_relocate_remove_replace_and_clone_from() {
        let mut lists = SparseLists::new(4);
        assert!(lists.is_list_empty(0));
        assert_eq!(lists.slices(2), (&[][..], &[][..]));

        lists.reset_with_counts(&[0, 2, 0, 1]);
        lists.push(1, (10, 1.5));
        lists.push(1, (20, -2.5));
        lists.push(3, (30, 3.0));
        assert_eq!(lists.slices(0), (&[][..], &[][..]));
        assert_eq!(lists.slices(1), (&[10u32, 20][..], &[1.5, -2.5][..]));
        assert_eq!(lists.slices(2), (&[][..], &[][..]));
        assert_eq!(lists.slices(3), (&[30u32][..], &[3.0][..]));

        lists.push(1, (40, 4.0));
        lists.push(1, (50, 5.0));
        lists.push(1, (60, 6.0));
        lists.push(0, (7, -0.5));
        assert_eq!(lists.slices(0), (&[7u32][..], &[-0.5][..]));
        assert_eq!(
            lists.slices(1),
            (
                &[10u32, 20, 40, 50, 60][..],
                &[1.5, -2.5, 4.0, 5.0, 6.0][..]
            )
        );

        assert!(!lists.remove_first(1, 999));
        assert!(lists.remove_first(1, 20));
        assert!(!lists.remove_first(1, 20));
        assert_eq!(
            lists.slices(1),
            (&[10u32, 60, 40, 50][..], &[1.5, 6.0, 4.0, 5.0][..])
        );
        assert!(lists.remove_first(1, 50));
        assert_eq!(
            lists.slices(1),
            (&[10u32, 60, 40][..], &[1.5, 6.0, 4.0][..])
        );

        lists.replace_list(1, &[(1, 1.0), (2, 2.0)]);
        assert_eq!(lists.slices(1), (&[1u32, 2][..], &[1.0, 2.0][..]));
        lists.replace_list(2, &[(11, 0.1), (12, 0.2), (13, 0.3), (14, 0.4), (15, 0.5)]);
        assert_eq!(
            lists.slices(2),
            (&[11u32, 12, 13, 14, 15][..], &[0.1, 0.2, 0.3, 0.4, 0.5][..])
        );

        let snapshot = lists.clone();
        lists.clear_list(1);
        lists.push(3, (99, -9.0));
        assert!(lists.is_list_empty(1));
        lists.clone_from(&snapshot);
        for k in 0..4 {
            assert_eq!(lists.slices(k), snapshot.slices(k));
        }
        lists.clear_and_resize(2);
        assert!(lists.is_list_empty(0) && lists.is_list_empty(1));
    }

    #[test]
    fn build_u_pair_packs_rows_and_cols_in_exact_order() {
        let mut u_rows = SparseLists::new(0);
        let mut u_cols = SparseLists::new(0);
        let (mut ca, mut cb) = (Vec::new(), Vec::new());
        let nnz = build_u_pair_flat(
            &mut u_rows,
            &mut u_cols,
            (&[0, 2, 3, 3], &[2, 1, 2], &[1.0, -2.0, 3.5]),
            &[0, 2, 1],
            (&mut ca, &mut cb),
        );
        assert_eq!(nnz, 3);
        assert_eq!(u_rows.slices(0), (&[1u32, 2][..], &[1.0, -2.0][..]));
        assert_eq!(u_rows.slices(1), (&[1u32][..], &[3.5][..]));
        assert_eq!(u_rows.slices(2), (&[][..], &[][..]));
        assert_eq!(u_cols.slices(0), (&[][..], &[][..]));
        assert_eq!(u_cols.slices(1), (&[0u32, 1][..], &[1.0, 3.5][..]));
        assert_eq!(u_cols.slices(2), (&[0u32][..], &[-2.0][..]));
    }

    #[test]
    fn factorize_ftran_btran_and_eta_updates() {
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

        let rhs = vec![1.0, -2.0, 3.0, 0.5, -1.5, 4.0];
        let mut x = rhs.clone();
        factor.ftran_dense(&mut x);
        for (a, b) in mat_vec(&cols, &x).iter().zip(&rhs) {
            assert!((a - b).abs() < 1e-11, "ftran mismatch: {a} vs {b}");
        }
        let mut y = rhs.clone();
        factor.btran_dense(&mut y);
        for (a, b) in mat_t_vec(&cols, &y).iter().zip(&rhs) {
            assert!((a - b).abs() < 1e-11, "btran mismatch: {a} vs {b}");
        }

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
                .zip(&sp.values)
                .find(|&(&i, _)| i == pos)
                .map_or(0.0, |(_, &v)| v);
            assert!(
                factor.update_forrest_tomlin(pos, alpha_p),
                "FT update failed at step {step}"
            );
            cols[pos] = new_col;

            let mut x2 = rhs.clone();
            factor.ftran_dense(&mut x2);
            for (a, b) in mat_vec(&cols, &x2).iter().zip(&rhs) {
                assert!(
                    (a - b).abs() < 1e-10,
                    "FT ftran mismatch at step {step}: {a} vs {b}"
                );
            }

            let mut dense_rhs = vec![0.0; 6];
            dense_rhs[1] = 2.5;
            dense_rhs[4] = -1.25;
            factor.ftran_dense(&mut dense_rhs);
            factor.ftran_sparse(&[(1, 2.5), (4, -1.25)], &mut sp);
            let mut reconstructed = [0.0; 6];
            for (&i, &v) in sp.indices.iter().zip(&sp.values) {
                reconstructed[i] = v;
            }
            for (a, b) in reconstructed.iter().zip(&dense_rhs) {
                assert!(
                    (a - b).abs() < 1e-10,
                    "sparse vs dense FT ftran mismatch at step {step}"
                );
            }

            let mut y2 = rhs.clone();
            factor.btran_dense(&mut y2);
            for (a, b) in mat_t_vec(&cols, &y2).iter().zip(&rhs) {
                assert!(
                    (a - b).abs() < 1e-10,
                    "FT btran_dense mismatch at step {step}"
                );
            }
            for p in 0..6 {
                factor.btran_unit(p, &mut sp);
                let mut v_dense = vec![0.0; 6];
                for (&i, &v) in sp.indices.iter().zip(&sp.values) {
                    v_dense[i] = v;
                }
                for (j, &val) in mat_t_vec(&cols, &v_dense).iter().enumerate() {
                    let expected = if j == p { 1.0 } else { 0.0 };
                    assert!(
                        (val - expected).abs() < 1e-10,
                        "FT btran_unit({p}) step {step}"
                    );
                }
            }
        }
    }

    #[test]
    fn detects_singular_basis_cleanly() {
        let cols: Vec<Vec<(usize, f64)>> = vec![
            vec![(0, 1.0), (1, 2.0)],
            vec![(0, 2.0), (1, 4.0)],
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
            col.push((c, 5.0 + ((xorshift64(&mut rng) & 7) as f64) * 0.25));
            if block_end - block_start > 1 {
                let r1 = block_start + ((c - block_start + 1) % (block_end - block_start));
                col.push((r1, -0.6 - ((xorshift64(&mut rng) & 3) as f64) * 0.15));
                if block_end - block_start > 2 {
                    let r2 = block_start + ((c - block_start + 2) % (block_end - block_start));
                    col.push((r2, 0.4 + ((xorshift64(&mut rng) & 3) as f64) * 0.1));
                }
            }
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
        for &(dim, block_sz, coupled) in &[(12, 4, 2), (160, 8, 6), (4200, 6, 0)] {
            let mut cols = build_synthetic_basis(dim, block_sz, coupled, 0xCAFE_0000 + dim as u64);
            let mut factor = BasisFactor::new(dim);
            let res = factor.factorize(dim, |c, out| out.extend_from_slice(&cols[c]));
            assert_eq!(res.singular_cols, [] as [usize; 0]);

            let mut rng = 0xDEAD_BEEF_u64 ^ (dim as u64);
            let (mut sp, mut flip_out) = (SparseVec::default(), SparseVec::default());
            let ft_positions = if dim >= 160 {
                vec![0, 5, dim - 1, 5, 70, 5, 130, 70, dim - 1, 12]
            } else {
                vec![0, 3, dim - 1, 3, 7, 3, dim - 1, 2]
            };

            for (step, &pos) in ft_positions.iter().enumerate() {
                let mut rhs_entries: Vec<(usize, f64)> = Vec::new();
                let mut dense_rhs = vec![0.0_f64; dim];
                for k in 0..5usize {
                    let r = if k == 2 {
                        rhs_entries[0].0
                    } else {
                        (xorshift64(&mut rng) as usize) % dim
                    };
                    let val = if k == 4 {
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
                for (&i, &v) in flip_out.indices.iter().zip(&flip_out.values) {
                    reconstructed[i] = v;
                }
                for i in 0..dim {
                    assert_eq!(reconstructed[i].to_bits(), dense_rhs[i].to_bits());
                }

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
                    .zip(&sp.values)
                    .find(|&(&i, _)| i == pos)
                    .map_or(0.0, |(_, &v)| v);
                assert!(factor.update_forrest_tomlin(pos, alpha_p));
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
        let saved_before = factor.scratch.last_spike.clone();
        assert_ne!(saved_before, [] as [(usize, f64); 0]);

        let mut flip_out = SparseVec::default();
        factor.ftran_flip_ordered_sparse(&[(3, 2.5), (100, -1.25), (300, 0.75)], &mut flip_out);
        assert_eq!(factor.scratch.last_spike, saved_before);
        let mut dense_flip = vec![0.0_f64; dim];
        dense_flip[11] = -3.0;
        dense_flip[210] = 1.5;
        factor.ftran_dense(&mut dense_flip);
        assert_eq!(factor.scratch.last_spike, saved_before);

        let alpha_p = alpha_q
            .indices
            .iter()
            .zip(&alpha_q.values)
            .find(|&(&i, _)| i == pos)
            .map_or(0.0, |(_, &v)| v);
        assert!(factor.update_forrest_tomlin(pos, alpha_p));
        cols[pos] = entering_col;

        let rhs: Vec<f64> = (0..dim).map(|i| ((i % 7) as f64) - 3.0).collect();
        let mut x = rhs.clone();
        factor.ftran_dense(&mut x);
        for (a, b) in mat_vec(&cols, &x).iter().zip(&rhs) {
            assert!((a - b).abs() < 1e-10);
        }
    }

    #[test]
    fn ft_eta_bloom_filter_matches_dense_bit_for_bit_across_48_updates() {
        use super::super::lu_adaptive::AdaptiveMode;

        let dim = 420usize;
        let mut cols = build_synthetic_basis(dim, 6, 4, 0xB100_1234);
        let mut factor = BasisFactor::new(dim);
        let res = factor.factorize(dim, |c, out| out.extend_from_slice(&cols[c]));
        assert_eq!(res.singular_cols, [] as [usize; 0]);
        factor.set_adaptive_mode(AdaptiveMode::SparseOnly);

        let mut rng = 0x5EED_B100_u64;
        let (mut sp, mut sp_bloom, mut sp_unfiltered, mut flip_out) = (
            SparseVec::default(),
            SparseVec::default(),
            SparseVec::default(),
            SparseVec::default(),
        );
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
                .zip(&sp.values)
                .find(|&(&i, _)| i == pos)
                .map_or(0.0, |(_, &v)| v);
            assert!(factor.update_forrest_tomlin(pos, alpha_p));
            cols[pos] = new_col;
            assert_eq!(factor.core.etas.sigs.len(), factor.core.etas.rows.len());

            let r0 = (xorshift64(&mut rng) as usize) % dim;
            let rhs_entries = [
                (r0, 1.5),
                ((r0 + 137) % dim, -0.75),
                ((r0 + 271) % dim, 0.25),
            ];
            let mut dense_rhs = vec![0.0_f64; dim];
            for &(r, v) in &rhs_entries {
                dense_rhs[r] += v;
            }
            factor.ftran_dense(&mut dense_rhs);
            factor.ftran_flip_ordered_sparse(&rhs_entries, &mut flip_out);
            let mut flip_dense = vec![0.0_f64; dim];
            for (&i, &v) in flip_out.indices.iter().zip(&flip_out.values) {
                flip_dense[i] = v;
            }
            for i in 0..dim {
                assert_eq!(flip_dense[i].to_bits(), dense_rhs[i].to_bits());
            }

            let mut unfiltered = factor.clone();
            unfiltered.core.etas.sigs.fill(u128::MAX);
            factor.ftran_sparse(&rhs_entries, &mut sp_bloom);
            unfiltered.ftran_sparse(&rhs_entries, &mut sp_unfiltered);
            assert_eq!(sp_bloom.indices, sp_unfiltered.indices);
            for (&a, &b) in sp_bloom.values.iter().zip(&sp_unfiltered.values) {
                assert_eq!(a.to_bits(), b.to_bits());
            }

            let mut sparse_dense = vec![0.0_f64; dim];
            for (&i, &v) in sp_bloom.indices.iter().zip(&sp_bloom.values) {
                sparse_dense[i] = v;
            }
            for i in 0..dim {
                assert!((sparse_dense[i] - dense_rhs[i]).abs() < 1e-11);
            }

            factor.set_adaptive_mode(AdaptiveMode::DenseOnly);
            unfiltered.set_adaptive_mode(AdaptiveMode::DenseOnly);
            factor.ftran_sparse(&rhs_entries, &mut sp_bloom);
            unfiltered.ftran_sparse(&rhs_entries, &mut sp_unfiltered);
            assert_eq!(sp_bloom.indices, sp_unfiltered.indices);
            for (&a, &b) in sp_bloom.values.iter().zip(&sp_unfiltered.values) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            factor.set_adaptive_mode(AdaptiveMode::SparseOnly);
        }
        assert!(factor.core.etas.rows.len() >= 20);
    }

    #[test]
    fn adaptive_dispatch_switches_between_dense_and_hypersparse_deterministically() {
        use super::super::lu_adaptive::{FTRAN_OUTPUT_DENSITY_THRESHOLD, MIN_HYPERSPARSE_DIM};

        let small_dim = MIN_HYPERSPARSE_DIM.saturating_sub(32).max(16);
        let small_cols = build_synthetic_basis(small_dim, 4, 0, 11);
        let mut small_f = BasisFactor::new(small_dim);
        small_f.factorize(small_dim, |c, out| out.extend_from_slice(&small_cols[c]));
        assert!(!small_f.prefer_hypersparse_flip(2));
        assert!(!small_f.should_use_sparse_btran());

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

        let mut linked_cols = build_synthetic_basis(big_dim, big_dim / 2, 16, 33);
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
        assert!(!factor.should_use_sparse_ftran(1, false));
        assert!(!factor.should_use_sparse_btran());

        for _ in 0..64 {
            factor.record_flip_dense_density(1, big_dim);
        }
        assert!(!factor.prefer_hypersparse_flip(1));
        for _ in 0..64 {
            factor.record_flip_dense_density(1, 2);
        }
        assert!(factor.prefer_hypersparse_flip(1));
    }

    #[test]
    fn workspace_reuse_matches_fresh_factor_across_dims_and_singular_matrices() {
        let mut reused = BasisFactor::new(4);
        let cols4 = [
            vec![(0, 2.0), (1, 1.0), (3, -0.5)],
            vec![(0, -1.0), (1, 3.0), (2, 2.0)],
            vec![(1, 0.5), (2, 4.0), (3, 1.0)],
            vec![(0, 1.5), (2, -1.0), (3, 5.0)],
        ];
        assert_eq!(
            reused
                .factorize(4, |c, out| out.extend_from_slice(&cols4[c]))
                .singular_cols,
            [] as [usize; 0]
        );
        let cols3_sing = [
            vec![(0, 1.0), (1, 2.0)],
            vec![(0, 2.0), (1, 4.0)],
            vec![(2, 3.0)],
        ];
        assert_eq!(
            reused
                .factorize(3, |c, out| out.extend_from_slice(&cols3_sing[c]))
                .singular_cols
                .len(),
            1
        );
        let res_r2 = reused.factorize(4, |c, out| out.extend_from_slice(&cols4[c]));
        let mut fresh = BasisFactor::new(4);
        let res_f = fresh.factorize(4, |c, out| out.extend_from_slice(&cols4[c]));
        assert_eq!(res_r2.lu_nnz, res_f.lu_nnz);
        assert_eq!(reused.core.perm.row_perm, fresh.core.perm.row_perm);
        assert_eq!(reused.core.perm.col_perm, fresh.core.perm.col_perm);
        assert_eq!(reused.core.u.diag, fresh.core.u.diag);

        let (mut x_r, mut x_f) = (vec![1.0, -2.0, 3.5, 0.25], vec![1.0, -2.0, 3.5, 0.25]);
        reused.ftran_dense(&mut x_r);
        fresh.ftran_dense(&mut x_f);
        assert_eq!(x_r, x_f);

        let (mut y_r, mut y_f) = (vec![-0.5, 4.0, 1.25, -3.0], vec![-0.5, 4.0, 1.25, -3.0]);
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
        assert_eq!(res.singular_cols, [] as [usize; 0]);
        let mut rho = SparseVec::default();
        fac_dense.btran_unit_exact(0, &mut rho);
        let r1 = rho
            .indices
            .iter()
            .zip(&rho.values)
            .find_map(|(&i, &v)| (i == 1).then_some(v));
        let expected = -2.0_f64.powi(-75);
        assert!(r1.is_some_and(|v| (v - expected).abs() <= 1e-12 * expected.abs()));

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
        assert_eq!(res_s.singular_cols, [] as [usize; 0]);
        fac_sparse.set_adaptive_mode(crate::lp::lu_adaptive::AdaptiveMode::SparseOnly);
        fac_sparse.btran_unit_exact(0, &mut rho);
        let r1_s = rho
            .indices
            .iter()
            .zip(&rho.values)
            .find_map(|(&i, &v)| (i == 1).then_some(v));
        let expected_s = -2.0_f64.powi(-51);
        assert!(r1_s.is_some_and(|v| (v - expected_s).abs() <= 1e-12 * expected_s.abs()));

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
        assert_eq!(res_seed.singular_cols, [] as [usize; 0]);
        fac_seed.set_adaptive_mode(crate::lp::lu_adaptive::AdaptiveMode::SparseOnly);
        fac_seed.btran_unit_exact(0, &mut rho);
        let r1_seed = rho
            .indices
            .iter()
            .zip(&rho.values)
            .find_map(|(&i, &v)| (i == 1).then_some(v));
        let expected_seed = 2.0_f64.powi(-21);
        assert!(r1_seed.is_some_and(|v| (v - expected_seed).abs() <= 1e-12 * expected_seed));
    }

    #[test]
    fn dense_rows_with_many_row_singleton_pivots_factorize_and_solve_accurately() {
        let (dim, singletons) = (400usize, 200usize);
        let mut cols = vec![Vec::new(); dim];
        for (c, col) in cols.iter_mut().enumerate().take(singletons) {
            col.push((c, 2.0 + ((c % 7) as f64) * 0.25));
            for r in singletons..dim {
                let sign = if (r + c).is_multiple_of(2) { 1.0 } else { -1.0 };
                col.push((r, sign * (0.05 + (((r * 13 + c * 7) % 11) as f64) * 0.01)));
            }
        }
        for (offset, col) in cols[singletons..dim].iter_mut().enumerate() {
            col.push((singletons + offset, 25.0 + ((offset % 5) as f64) * 0.5));
            col.push((singletons + (offset + 1) % (dim - singletons), -0.75));
            col.push((singletons + (offset + 7) % (dim - singletons), 0.35));
            col.sort_by_key(|&(r, _)| r);
        }
        let mut factor = BasisFactor::new(dim);
        let res = factor.factorize(dim, |c, out| out.extend_from_slice(&cols[c]));
        assert_eq!(res.singular_cols, [] as [usize; 0]);

        let rhs: Vec<f64> = (0..dim)
            .map(|i| (((i * 17 + 3) % 19) as f64 - 9.0) * 0.5)
            .collect();
        let (mut x, mut y) = (rhs.clone(), rhs.clone());
        factor.ftran_dense(&mut x);
        factor.btran_dense(&mut y);
        for (&a, &b) in mat_vec(&cols, &x).iter().zip(&rhs) {
            assert!((a - b).abs() < 1e-10);
        }
        for (&a, &b) in mat_t_vec(&cols, &y).iter().zip(&rhs) {
            assert!((a - b).abs() < 1e-10);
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

        let rhs = vec![1.5, -2.25, 3.0, -0.75, 4.5, -1.0];
        let (mut x, mut y) = (rhs.clone(), rhs.clone());
        factor.ftran_dense(&mut x);
        factor.btran_dense(&mut y);
        for (&a, &b) in mat_vec(&cols, &x).iter().zip(&rhs) {
            assert!((a - b).abs() < 1e-11);
        }
        for (&a, &b) in mat_t_vec(&cols, &y).iter().zip(&rhs) {
            assert!((a - b).abs() < 1e-11);
        }
        let mut sp = SparseVec::default();
        for p in 0..6 {
            factor.btran_unit(p, &mut sp);
            let mut v = vec![0.0; 6];
            for (&i, &val) in sp.indices.iter().zip(&sp.values) {
                v[i] = val;
            }
            for (j, &val) in mat_t_vec(&cols, &v).iter().enumerate() {
                assert!((val - if j == p { 1.0 } else { 0.0 }).abs() < 1e-11);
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
        let (mut reused, mut fresh) = (BasisFactor::new(4), BasisFactor::new(4));
        assert_eq!(
            reused
                .factorize_exact(4, |c, out| out.extend_from_slice(&cols_exact[c]))
                .singular_cols,
            [] as [usize; 0]
        );
        fresh.factorize_exact(4, |c, out| out.extend_from_slice(&cols_exact[c]));

        let (mut rho_reused, mut rho_fresh) = (SparseVec::default(), SparseVec::default());
        for p in 0..4 {
            reused.btran_unit_exact(p, &mut rho_reused);
            fresh.btran_unit_exact(p, &mut rho_fresh);
            assert_eq!(rho_reused.indices, rho_fresh.indices);
            for (&a, &b) in rho_reused.values.iter().zip(&rho_fresh.values) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }

        let big_cols = build_synthetic_basis(16, 4, 2, 0x7777);
        assert_eq!(
            reused
                .factorize(16, |c, out| out.extend_from_slice(&big_cols[c]))
                .singular_cols,
            [] as [usize; 0]
        );
        assert_eq!(reused.factorize_exact(0, |_, _| {}).lu_nnz, 0);
        let small_cols = [vec![(0, 3.0), (1, 1.0)], vec![(0, -2.0), (1, 5.0)]];
        assert_eq!(
            reused
                .factorize_exact(2, |c, out| out.extend_from_slice(&small_cols[c]))
                .singular_cols,
            [] as [usize; 0]
        );
        assert_eq!(
            reused
                .factorize_exact(4, |c, out| out.extend_from_slice(&cols_exact[c]))
                .singular_cols,
            [] as [usize; 0]
        );
        let (mut x_reused, mut x_fresh) = (vec![1.0, -3.0, 2.5, -0.5], vec![1.0, -3.0, 2.5, -0.5]);
        reused.ftran_dense(&mut x_reused);
        fresh.ftran_dense(&mut x_fresh);
        for (&a, &b) in x_reused.iter().zip(&x_fresh) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn joint_ftran_matches_separate_dense_with_ft_updates() {
        let dim = 24;
        let mut cols = build_synthetic_basis(dim, 4, 3, 0xA11CE);
        let mut lu = BasisFactor::new(dim);
        assert_eq!(
            lu.factorize(dim, |c, out| out.extend_from_slice(&cols[c]))
                .singular_cols,
            [] as [usize; 0]
        );
        for step in 0..4 {
            let enter = vec![
                (step, 1.5),
                ((step * 5 + 3) % dim, -0.75),
                ((step * 7 + 11) % dim, 2.25),
            ];
            let mut rho = SparseVec::default();
            lu.btran_unit(step, &mut rho);
            let (mut alpha_joint, mut tau_at_alpha) = (SparseVec::default(), Vec::new());
            lu.ftran_col_and_tau_dense_save_spike(
                &enter,
                &rho.indices,
                &rho.values,
                &mut alpha_joint,
                &mut tau_at_alpha,
            );
            assert_eq!(alpha_joint.len(), tau_at_alpha.len());

            let (mut col_dense, mut rho_dense) = (vec![0.0; dim], vec![0.0; dim]);
            for &(r, v) in &enter {
                col_dense[r] += v;
            }
            for (&r, &v) in rho.indices.iter().zip(&rho.values) {
                rho_dense[r] = v;
            }
            lu.ftran_dense(&mut col_dense);
            lu.ftran_dense(&mut rho_dense);
            for (pos, (&idx, &val)) in alpha_joint
                .indices
                .iter()
                .zip(&alpha_joint.values)
                .enumerate()
            {
                assert!((val - col_dense[idx]).abs() < 1e-11);
                assert!((tau_at_alpha[pos] - rho_dense[idx]).abs() < 1e-11);
            }
            if col_dense[step].abs() > 1e-6 {
                assert!(lu.update_forrest_tomlin(step, col_dense[step]));
                cols[step] = enter;
            }
        }
    }

    #[test]
    fn bounded_sparse_ftran_and_btran_match_dense_across_fill_regimes() {
        for &(dim, band, extra, seed) in &[(40, 2, 1, 0x5151_u64), (160, 12, 8, 0x9090_u64)] {
            let cols = build_synthetic_basis(dim, band, extra, seed);
            let mut lu = BasisFactor::new(dim);
            assert_eq!(
                lu.factorize(dim, |c, out| out.extend_from_slice(&cols[c]))
                    .singular_cols,
                [] as [usize; 0]
            );
            let rhs = vec![(0, 1.25), (dim / 3, -0.5), (dim - 1, 2.0)];
            let mut sparse_out = SparseVec::default();
            lu.ftran_sparse_save_spike(&rhs, &mut sparse_out);
            let mut dense_x = vec![0.0; dim];
            for &(r, v) in &rhs {
                dense_x[r] += v;
            }
            lu.ftran_dense(&mut dense_x);
            let mut sparse_full = vec![0.0; dim];
            for (&i, &v) in sparse_out.indices.iter().zip(&sparse_out.values) {
                sparse_full[i] = v;
            }
            for i in 0..dim {
                assert!((sparse_full[i] - dense_x[i]).abs() < 1e-10);
            }
            for &p in &[0, dim / 2, dim - 1] {
                let mut rho_sp = SparseVec::default();
                lu.btran_unit(p, &mut rho_sp);
                let mut rho_dn = vec![0.0; dim];
                rho_dn[p] = 1.0;
                lu.btran_dense(&mut rho_dn);
                let mut sp_full = vec![0.0; dim];
                for (&i, &v) in rho_sp.indices.iter().zip(&rho_sp.values) {
                    sp_full[i] = v;
                }
                for i in 0..dim {
                    assert!((sp_full[i] - rho_dn[i]).abs() < 1e-10);
                }
            }
        }
    }

    #[test]
    fn ft_eta_reused_from_btran_matches_direct_ut_solve() {
        let dim = 24;
        let mut cols = build_synthetic_basis(dim, 4, 3, 0xF7E7A);
        let (mut lu_cached, mut lu_direct) = (BasisFactor::new(dim), BasisFactor::new(dim));
        assert_eq!(
            lu_cached
                .factorize(dim, |c, out| out.extend_from_slice(&cols[c]))
                .singular_cols,
            [] as [usize; 0]
        );
        assert_eq!(
            lu_direct
                .factorize(dim, |c, out| out.extend_from_slice(&cols[c]))
                .singular_cols,
            [] as [usize; 0]
        );
        for step in 0..6 {
            let p = (step * 3) % dim;
            let enter = vec![(p, 2.0), ((p + 5) % dim, -0.75), ((p + 11) % dim, 1.25)];
            let (mut rho1, mut rho2) = (SparseVec::default(), SparseVec::default());
            lu_cached.btran_unit(p, &mut rho1);
            lu_direct.btran_unit(p, &mut rho2);
            lu_direct.scratch.ft_row_eta.invalidate();
            let (mut a1, mut a2) = (SparseVec::default(), SparseVec::default());
            lu_cached.ftran_sparse_save_spike(&enter, &mut a1);
            lu_direct.ftran_sparse_save_spike(&enter, &mut a2);
            let piv = a1
                .indices
                .iter()
                .zip(&a1.values)
                .find_map(|(&i, &v)| (i == p).then_some(v))
                .unwrap_or(0.0);
            if piv.abs() > 1e-6 {
                assert!(lu_cached.update_forrest_tomlin(p, piv));
                assert!(lu_direct.update_forrest_tomlin(p, piv));
                cols[p] = enter;
                let mut rhs1: Vec<f64> =
                    (0..dim).map(|i| ((i + step) as f64) * 0.25 - 1.5).collect();
                let mut rhs2 = rhs1.clone();
                lu_cached.ftran_dense(&mut rhs1);
                lu_direct.ftran_dense(&mut rhs2);
                for i in 0..dim {
                    assert!((rhs1[i] - rhs2[i]).abs() < 1e-11);
                }
            }
        }
    }

    #[test]
    fn dense_simd_ftran_btran_and_u32_factors_match_exact_and_repeat() {
        let dim = 403;
        let mut cols = build_synthetic_basis(dim, 4, 3, 0x51A0_2B42);
        let (mut lu_a, mut lu_b) = (BasisFactor::new(dim), BasisFactor::new(dim));
        lu_a.set_adaptive_mode(crate::lp::lu_adaptive::AdaptiveMode::DenseOnly);
        lu_b.set_adaptive_mode(crate::lp::lu_adaptive::AdaptiveMode::DenseOnly);
        assert_eq!(
            lu_a.factorize(dim, |c, out| out.extend_from_slice(&cols[c]))
                .singular_cols,
            [] as [usize; 0]
        );
        assert_eq!(
            lu_b.factorize(dim, |c, out| out.extend_from_slice(&cols[c]))
                .singular_cols,
            [] as [usize; 0]
        );

        for step in 0..8 {
            let p = (step * 47 + 13) % dim;
            let enter = vec![
                (p, 2.5),
                ((p + 19) % dim, -0.625),
                ((p + 101) % dim, 0.375),
                ((p + 211) % dim, -0.25),
            ];
            let (mut rho_a, mut rho_b) = (SparseVec::default(), SparseVec::default());
            lu_a.btran_unit(p, &mut rho_a);
            lu_b.btran_unit(p, &mut rho_b);
            assert_eq!(rho_a.indices, rho_b.indices);
            assert_eq!(
                rho_a.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                rho_b.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );

            let (mut alpha_a, mut alpha_b) = (SparseVec::default(), SparseVec::default());
            let (mut tau_a, mut tau_b) = (Vec::new(), Vec::new());
            let nnz_a = lu_a.ftran_col_and_tau_dense_save_spike(
                &enter,
                &rho_a.indices,
                &rho_a.values,
                &mut alpha_a,
                &mut tau_a,
            );
            let nnz_b = lu_b.ftran_col_and_tau_dense_save_spike(
                &enter,
                &rho_b.indices,
                &rho_b.values,
                &mut alpha_b,
                &mut tau_b,
            );
            assert_eq!(nnz_a, nnz_b);
            assert_eq!(alpha_a.indices, alpha_b.indices);
            assert_eq!(
                alpha_a
                    .values
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                alpha_b
                    .values
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );

            let mut x_dense = vec![0.0; dim];
            for (&i, &v) in alpha_a.indices.iter().zip(&alpha_a.values) {
                x_dense[i] = v;
            }
            let bx = mat_vec(&cols, &x_dense);
            let mut rhs = vec![0.0; dim];
            for &(r, v) in &enter {
                rhs[r] += v;
            }
            let max_err = bx
                .iter()
                .zip(&rhs)
                .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
            assert!(
                max_err < 1e-10,
                "step {step} joint FTRAN residual {max_err}"
            );

            let piv = x_dense[p];
            if piv.abs() > 1e-6 {
                assert!(lu_a.update_forrest_tomlin(p, piv));
                assert!(lu_b.update_forrest_tomlin(p, piv));
                cols[p] = enter;
            }
        }
    }

    #[test]
    fn dfs_reach_lists_post_order_and_zero_init() {
        let mut adj = SparseLists::new(6);
        adj.reset_with_counts(&[2, 2, 1, 1, 0, 0]);
        adj.push(0, (1, 1.0));
        adj.push(0, (2, 1.0));
        adj.push(1, (3, 1.0));
        adj.push(1, (4, 1.0));
        adj.push(2, (3, 1.0));
        adj.push(3, (5, 1.0));

        let mut mark = vec![0u32; 6];
        let mut stack = Vec::new();
        let mut order = Vec::new();
        let mut work = vec![99.0_f64; 6];
        dfs_reach_lists(0, &adj, &mut mark, 1, &mut stack, &mut order, &mut work);
        assert_eq!(order.len(), 6);
        assert_eq!(work[0], 99.0);
        for &w in &work[1..] {
            assert_eq!(w, 0.0);
        }
        let mut pos = [usize::MAX; 6];
        for (idx, &node) in order.iter().enumerate() {
            pos[node] = idx;
        }
        for &(u, v) in &[(0, 1), (0, 2), (1, 3), (1, 4), (2, 3), (3, 5)] {
            assert!(
                pos[v] < pos[u],
                "expected child {v} before parent {u} in {order:?}"
            );
        }
    }

    #[test]
    fn hypersparse_ftran_btran_and_dense_fallback_repeat() {
        let dim = 1024;
        let mut cols: Vec<Vec<(usize, f64)>> = (0..dim)
            .map(|c| {
                let mut col = vec![(c, 5.0)];
                if c + 1 < dim {
                    col.push((c + 1, -0.4));
                }
                if c + 17 < dim && c % 8 == 0 {
                    col.push((c + 17, 0.25));
                }
                if c >= 5 && c % 11 == 0 {
                    col.push((c - 5, 0.3));
                }
                col
            })
            .collect();

        let (mut lu_a, mut lu_b) = (BasisFactor::new(dim), BasisFactor::new(dim));
        assert_eq!(
            lu_a.factorize(dim, |c, out| out.extend_from_slice(&cols[c]))
                .singular_cols,
            [] as [usize; 0]
        );
        assert_eq!(
            lu_b.factorize(dim, |c, out| out.extend_from_slice(&cols[c]))
                .singular_cols,
            [] as [usize; 0]
        );

        for step in 0..6 {
            let p = (step * 137 + 19) % dim;
            let enter = vec![(p, 3.0), ((p + 3) % dim, -0.5)];
            let (mut rho_a, mut rho_b) = (SparseVec::default(), SparseVec::default());
            lu_a.btran_unit(p, &mut rho_a);
            lu_b.btran_unit(p, &mut rho_b);
            assert_eq!(rho_a.indices, rho_b.indices);
            assert_eq!(
                rho_a.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                rho_b.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );

            let mut y_dense = vec![0.0; dim];
            for (&i, &v) in rho_a.indices.iter().zip(&rho_a.values) {
                y_dense[i] = v;
            }
            let max_bt_err = mat_t_vec(&cols, &y_dense)
                .iter()
                .enumerate()
                .fold(0.0_f64, |acc, (i, &v)| {
                    acc.max((v - if i == p { 1.0 } else { 0.0 }).abs())
                });
            assert!(max_bt_err < 1e-10, "step {step} BTRAN err {max_bt_err}");

            let (mut x_a, mut x_b) = (SparseVec::default(), SparseVec::default());
            lu_a.ftran_sparse_save_spike(&enter, &mut x_a);
            lu_b.ftran_sparse_save_spike(&enter, &mut x_b);
            assert_eq!(x_a.indices, x_b.indices);
            assert_eq!(
                x_a.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                x_b.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );

            let mut x_dense = vec![0.0; dim];
            for (&i, &v) in x_a.indices.iter().zip(&x_a.values) {
                x_dense[i] = v;
            }
            let mut rhs = vec![0.0; dim];
            for &(r, v) in &enter {
                rhs[r] += v;
            }
            let max_f_err = mat_vec(&cols, &x_dense)
                .iter()
                .zip(&rhs)
                .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
            assert!(max_f_err < 1e-10, "step {step} FTRAN err {max_f_err}");

            assert!(lu_a.update_forrest_tomlin(p, x_dense[p]));
            assert!(lu_b.update_forrest_tomlin(p, x_dense[p]));
            cols[p] = enter;
        }

        let broad_rhs: Vec<(usize, f64)> = (0..dim).step_by(3).map(|r| (r, 0.5)).collect();
        let mut x_broad = SparseVec::default();
        lu_a.ftran_sparse(&broad_rhs, &mut x_broad);
        let mut x_dense = vec![0.0; dim];
        for (&i, &v) in x_broad.indices.iter().zip(&x_broad.values) {
            x_dense[i] = v;
        }
        let mut rhs_dense = vec![0.0; dim];
        for &(r, v) in &broad_rhs {
            rhs_dense[r] += v;
        }
        let broad_err = mat_vec(&cols, &x_dense)
            .iter()
            .zip(&rhs_dense)
            .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
        assert!(broad_err < 1e-10, "broad FTRAN fallback err {broad_err}");
    }
}
