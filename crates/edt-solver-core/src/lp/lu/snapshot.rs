//! Compact snapshot of mathematical LU factorization state without solve scratch buffers.

use super::BasisFactor;
use crate::lp::lu_adaptive::AdaptiveSnapshot;
use crate::lp::lu_arena::SparseLists;
use std::mem::size_of_val;

/// Persistent LU factorization state captured across strong-branching probes.
///
/// Excludes reusable solve/update scratch (`last_spike`, `work`, `mark`, `stamp`,
/// `dfs_stack`, `order`, `seeds_buf`, `ft_r_buf`, and adaptive bitsets).
#[derive(Debug, Clone)]
pub(in crate::lp) struct FactorSnapshot {
    dim: usize,
    row_perm: Vec<usize>,
    row_inv: Vec<usize>,
    col_perm: Vec<usize>,
    col_inv: Vec<usize>,
    l_col_starts: Vec<usize>,
    l_col_rows: Vec<usize>,
    l_col_vals: Vec<f64>,
    l_row_starts: Vec<usize>,
    l_row_cols: Vec<usize>,
    l_row_vals: Vec<f64>,
    u_diag: Vec<f64>,
    u_cols: SparseLists,
    u_rows: SparseLists,
    l_active_cols: Vec<usize>,
    l_active_rows: Vec<usize>,
    u_active_cols: Vec<usize>,
    u_div_only_cols: Vec<usize>,
    u_active_rows: Vec<usize>,
    u_div_only_rows: Vec<usize>,
    lu_nnz: usize,
    initial_u_nnz: usize,
    u_nnz: usize,
    update_count: usize,
    factor_epoch: u64,
    ft_eta_rows: Vec<usize>,
    ft_eta_starts: Vec<usize>,
    ft_eta_cols: Vec<usize>,
    ft_eta_vals: Vec<f64>,
    ft_eta_sigs: Vec<u128>,
    adaptive: AdaptiveSnapshot,
}

impl FactorSnapshot {
    /// LU nonzeros recorded in this factor snapshot.
    #[inline]
    #[must_use]
    pub(in crate::lp) const fn lu_nnz(&self) -> usize {
        self.lu_nnz
    }

    /// Heap payload bytes owned by this snapshot (excludes inline `size_of::<Self>()`).
    pub(in crate::lp) fn payload_bytes(&self) -> usize {
        let Self {
            dim: _,
            row_perm,
            row_inv,
            col_perm,
            col_inv,
            l_col_starts,
            l_col_rows,
            l_col_vals,
            l_row_starts,
            l_row_cols,
            l_row_vals,
            u_diag,
            u_cols,
            u_rows,
            l_active_cols,
            l_active_rows,
            u_active_cols,
            u_div_only_cols,
            u_active_rows,
            u_div_only_rows,
            lu_nnz: _,
            initial_u_nnz: _,
            u_nnz: _,
            update_count: _,
            factor_epoch: _,
            ft_eta_rows,
            ft_eta_starts,
            ft_eta_cols,
            ft_eta_vals,
            ft_eta_sigs,
            adaptive,
        } = self;
        u_cols.clone_bytes()
            + u_rows.clone_bytes()
            + size_of_val(row_perm.as_slice())
            + size_of_val(row_inv.as_slice())
            + size_of_val(col_perm.as_slice())
            + size_of_val(col_inv.as_slice())
            + size_of_val(l_col_starts.as_slice())
            + size_of_val(l_col_rows.as_slice())
            + size_of_val(l_col_vals.as_slice())
            + size_of_val(l_row_starts.as_slice())
            + size_of_val(l_row_cols.as_slice())
            + size_of_val(l_row_vals.as_slice())
            + size_of_val(u_diag.as_slice())
            + size_of_val(l_active_cols.as_slice())
            + size_of_val(l_active_rows.as_slice())
            + size_of_val(u_active_cols.as_slice())
            + size_of_val(u_div_only_cols.as_slice())
            + size_of_val(u_active_rows.as_slice())
            + size_of_val(u_div_only_rows.as_slice())
            + size_of_val(ft_eta_rows.as_slice())
            + size_of_val(ft_eta_starts.as_slice())
            + size_of_val(ft_eta_cols.as_slice())
            + size_of_val(ft_eta_vals.as_slice())
            + size_of_val(ft_eta_sigs.as_slice())
            + adaptive.payload_bytes()
    }
}

impl BasisFactor {
    /// Heap payload bytes that [`Self::capture_snapshot`] will copy.
    pub(in crate::lp) fn snapshot_bytes(&self) -> usize {
        let Self {
            dim: _,
            row_perm,
            row_inv,
            col_perm,
            col_inv,
            l_col_starts,
            l_col_rows,
            l_col_vals,
            l_row_starts,
            l_row_cols,
            l_row_vals,
            u_diag,
            u_cols,
            u_rows,
            l_active_cols,
            l_active_rows,
            u_active_cols,
            u_div_only_cols,
            u_active_rows,
            u_div_only_rows,
            lu_nnz: _,
            initial_u_nnz: _,
            u_nnz: _,
            update_count: _,
            factor_epoch: _,
            ft_eta_rows,
            ft_eta_starts,
            ft_eta_cols,
            ft_eta_vals,
            ft_eta_sigs,
            last_spike: _,
            work: _,
            work2: _,
            mark: _,
            stamp: _,
            dfs_stack: _,
            order: _,
            sinks_buf: _,
            seeds_buf: _,
            ft_r_buf: _,
            last_ut_k: _,
            last_ut_update_count: _,
            fac_ws: _,
            adaptive,
        } = self;
        u_cols.clone_bytes()
            + u_rows.clone_bytes()
            + size_of_val(row_perm.as_slice())
            + size_of_val(row_inv.as_slice())
            + size_of_val(col_perm.as_slice())
            + size_of_val(col_inv.as_slice())
            + size_of_val(l_col_starts.as_slice())
            + size_of_val(l_col_rows.as_slice())
            + size_of_val(l_col_vals.as_slice())
            + size_of_val(l_row_starts.as_slice())
            + size_of_val(l_row_cols.as_slice())
            + size_of_val(l_row_vals.as_slice())
            + size_of_val(u_diag.as_slice())
            + size_of_val(l_active_cols.as_slice())
            + size_of_val(l_active_rows.as_slice())
            + size_of_val(u_active_cols.as_slice())
            + size_of_val(u_div_only_cols.as_slice())
            + size_of_val(u_active_rows.as_slice())
            + size_of_val(u_div_only_rows.as_slice())
            + size_of_val(ft_eta_rows.as_slice())
            + size_of_val(ft_eta_starts.as_slice())
            + size_of_val(ft_eta_cols.as_slice())
            + size_of_val(ft_eta_vals.as_slice())
            + size_of_val(ft_eta_sigs.as_slice())
            + adaptive.snapshot_bytes()
    }

    /// Captures persistent LU factorization state without cloning transient scratch buffers.
    pub(in crate::lp) fn capture_snapshot(&self) -> FactorSnapshot {
        let Self {
            dim,
            row_perm,
            row_inv,
            col_perm,
            col_inv,
            l_col_starts,
            l_col_rows,
            l_col_vals,
            l_row_starts,
            l_row_cols,
            l_row_vals,
            u_diag,
            u_cols,
            u_rows,
            l_active_cols,
            l_active_rows,
            u_active_cols,
            u_div_only_cols,
            u_active_rows,
            u_div_only_rows,
            lu_nnz,
            initial_u_nnz,
            u_nnz,
            update_count,
            factor_epoch,
            ft_eta_rows,
            ft_eta_starts,
            ft_eta_cols,
            ft_eta_vals,
            ft_eta_sigs,
            last_spike: _,
            work: _,
            work2: _,
            mark: _,
            stamp: _,
            dfs_stack: _,
            order: _,
            sinks_buf: _,
            seeds_buf: _,
            ft_r_buf: _,
            last_ut_k: _,
            last_ut_update_count: _,
            fac_ws: _,
            adaptive,
        } = self;
        FactorSnapshot {
            dim: *dim,
            row_perm: row_perm.clone(),
            row_inv: row_inv.clone(),
            col_perm: col_perm.clone(),
            col_inv: col_inv.clone(),
            l_col_starts: l_col_starts.clone(),
            l_col_rows: l_col_rows.clone(),
            l_col_vals: l_col_vals.clone(),
            l_row_starts: l_row_starts.clone(),
            l_row_cols: l_row_cols.clone(),
            l_row_vals: l_row_vals.clone(),
            u_diag: u_diag.clone(),
            u_cols: u_cols.clone(),
            u_rows: u_rows.clone(),
            l_active_cols: l_active_cols.clone(),
            l_active_rows: l_active_rows.clone(),
            u_active_cols: u_active_cols.clone(),
            u_div_only_cols: u_div_only_cols.clone(),
            u_active_rows: u_active_rows.clone(),
            u_div_only_rows: u_div_only_rows.clone(),
            lu_nnz: *lu_nnz,
            initial_u_nnz: *initial_u_nnz,
            u_nnz: *u_nnz,
            update_count: *update_count,
            factor_epoch: *factor_epoch,
            ft_eta_rows: ft_eta_rows.clone(),
            ft_eta_starts: ft_eta_starts.clone(),
            ft_eta_cols: ft_eta_cols.clone(),
            ft_eta_vals: ft_eta_vals.clone(),
            ft_eta_sigs: ft_eta_sigs.clone(),
            adaptive: adaptive.capture_snapshot(),
        }
    }

    /// Restores `self` from `snap` in place, reusing allocated `Vec` capacities and skipping `L`
    /// (and `U` if untouched) whenever `factor_epoch` proves they are already identical.
    pub(in crate::lp) fn restore_snapshot(&mut self, snap: &FactorSnapshot) {
        let same_dim = self.dim == snap.dim;
        if !same_dim {
            self.dim = snap.dim;
            self.work.resize(snap.dim, 0.0);
            self.work.fill(0.0);
            self.work2.resize(snap.dim, 0.0);
            self.work2.fill(0.0);
            self.mark.resize(snap.dim, 0);
            self.mark.fill(0);
            self.stamp = 1;
        }

        let same_l = same_dim && snap.factor_epoch != 0 && self.factor_epoch == snap.factor_epoch;
        if same_l && self.update_count == snap.update_count {
            self.adaptive.restore_snapshot(&snap.adaptive, snap.dim);
            self.last_spike.clear();
            self.last_ut_k = None;
            return;
        }

        if !same_l {
            self.row_perm.clone_from(&snap.row_perm);
            self.row_inv.clone_from(&snap.row_inv);
            self.col_perm.clone_from(&snap.col_perm);
            self.col_inv.clone_from(&snap.col_inv);
            self.l_col_starts.clone_from(&snap.l_col_starts);
            self.l_col_rows.clone_from(&snap.l_col_rows);
            self.l_col_vals.clone_from(&snap.l_col_vals);
            self.l_row_starts.clone_from(&snap.l_row_starts);
            self.l_row_cols.clone_from(&snap.l_row_cols);
            self.l_row_vals.clone_from(&snap.l_row_vals);
            self.l_active_cols.clone_from(&snap.l_active_cols);
            self.l_active_rows.clone_from(&snap.l_active_rows);
            self.u_active_cols.clone_from(&snap.u_active_cols);
            self.u_div_only_cols.clone_from(&snap.u_div_only_cols);
            self.u_active_rows.clone_from(&snap.u_active_rows);
            self.u_div_only_rows.clone_from(&snap.u_div_only_rows);
            self.lu_nnz = snap.lu_nnz;
            self.initial_u_nnz = snap.initial_u_nnz;
            self.factor_epoch = snap.factor_epoch;
        }

        self.u_diag.clone_from(&snap.u_diag);
        self.u_cols.clone_from(&snap.u_cols);
        self.u_rows.clone_from(&snap.u_rows);
        self.u_nnz = snap.u_nnz;
        self.update_count = snap.update_count;

        self.ft_eta_rows.clone_from(&snap.ft_eta_rows);
        self.ft_eta_starts.clone_from(&snap.ft_eta_starts);
        self.ft_eta_cols.clone_from(&snap.ft_eta_cols);
        self.ft_eta_vals.clone_from(&snap.ft_eta_vals);
        self.ft_eta_sigs.clone_from(&snap.ft_eta_sigs);
        self.last_spike.clear();
        self.last_ut_k = None;
        self.adaptive.restore_snapshot(&snap.adaptive, snap.dim);
    }
}
