//! Flat sparse-list arena (`SparseLists`) plus dense and bounded-DFS hyper-sparse
//! FTRAN/BTRAN kernels for [`BasisFactor`].

#[path = "sparse_lists.rs"]
mod sparse_lists;

pub(crate) use sparse_lists::SparseLists;
pub(super) use sparse_lists::build_u_pair_flat;

use super::{BasisFactor, DROP_TOL, SparseVec};
use crate::lp::lu_adaptive::FtranChannel;

#[derive(Clone, Copy, PartialEq, Eq)]
enum SeedFilter {
    DropBelowTol,
    ExactNonZero,
}

const DENSE_FALLBACK_REACH_DIVISOR: usize = 5;
const MIN_SPARSE_REACH_LIMIT: usize = 64;

#[inline]
const fn dense_fallback_reach_limit(dim: usize) -> usize {
    let lim = dim / DENSE_FALLBACK_REACH_DIVISOR;
    if lim < MIN_SPARSE_REACH_LIMIT {
        MIN_SPARSE_REACH_LIMIT
    } else {
        lim
    }
}

// ---------------------------------------------------------------------------
// Cached FT row-eta & dense active-list FTRAN/BTRAN kernels
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
pub(super) struct CachedFtRowEta {
    ut_k: Option<usize>,
    ut_update_count: usize,
    pub(super) entries: Vec<(usize, f64)>,
}

impl CachedFtRowEta {
    #[inline]
    pub(super) fn invalidate(&mut self) {
        self.ut_k = None;
    }

    #[inline]
    pub(super) fn begin_btran_ut(&mut self, k0: usize, update_count: usize) {
        self.entries.clear();
        self.ut_k = Some(k0);
        self.ut_update_count = update_count;
    }

    #[inline]
    pub(super) fn record_entry(&mut self, cur: usize, k0: usize, d_k0: f64, zk: f64) {
        if cur != k0 {
            let r_val = -d_k0 * zk;
            if r_val.abs() > DROP_TOL {
                self.entries.push((cur, r_val));
            }
        }
    }

    #[inline]
    pub(super) fn consume_if_matching(&mut self, k: usize, update_count: usize) -> bool {
        let matched = self.ut_k == Some(k) && self.ut_update_count == update_count;
        self.ut_k = None;
        matched
    }
}

impl BasisFactor {
    pub(super) fn rebuild_active_lists(&mut self) {
        let m = self.core.dim;
        self.core.active.clear();
        for k in 0..m {
            let k_u32 = k as u32;
            if self.core.l.col_starts[k] < self.core.l.col_starts[k + 1] {
                self.core.active.l_cols.push(k_u32);
            }
            if self.core.l.row_starts[k] < self.core.l.row_starts[k + 1] {
                self.core.active.l_rows.push(k_u32);
            }
            let unit_diag = self.core.u.diag[k].to_bits() == 1.0_f64.to_bits();
            if !self.core.u.cols.is_list_empty(k) {
                self.core.active.u_cols.push(k_u32);
            } else if !unit_diag {
                self.core.active.u_div_cols.push(k_u32);
            }
            if !self.core.u.rows.is_list_empty(k) {
                self.core.active.u_rows.push(k_u32);
            } else if !unit_diag {
                self.core.active.u_div_rows.push(k_u32);
            }
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn prefer_joint_dense_ftran(&self, col_len: usize, rho_len: usize) -> bool {
        !self.should_use_sparse_ftran(col_len, true)
            && !self.should_use_sparse_ftran(rho_len, false)
    }

    #[inline]
    pub(super) fn solve_l_dense_active(&mut self, min_k: usize, mut active_sig: u128) -> u128 {
        let start_idx = self
            .core
            .active
            .l_cols
            .partition_point(|&k| (k as usize) < min_k);
        let track_sig = !self.core.etas.rows.is_empty();
        for &k_u32 in &self.core.active.l_cols[start_idx..] {
            let k = k_u32 as usize;
            let wk = self.scratch.work[k];
            if wk == 0.0 {
                continue;
            }
            let (st, en) = (self.core.l.col_starts[k], self.core.l.col_starts[k + 1]);
            let rows = &self.core.l.col_rows[st..en];
            let vals = &self.core.l.col_vals[st..en];
            if track_sig && active_sig != u128::MAX {
                active_sig |= 1u128 << (k & 127);
                for (&r_u32, &lv) in rows.iter().zip(vals.iter()) {
                    let r = r_u32 as usize;
                    self.scratch.work[r] -= lv * wk;
                    active_sig |= 1u128 << (r & 127);
                }
            } else {
                for (&r_u32, &lv) in rows.iter().zip(vals.iter()) {
                    self.scratch.work[r_u32 as usize] -= lv * wk;
                }
            }
        }
        active_sig
    }

    #[inline]
    fn extract_last_spike_from_work(&mut self) {
        let m = self.core.dim;
        self.scratch.last_spike.clear();
        let mut k = 0usize;
        while k + 8 <= m {
            let w = &self.scratch.work[k..k + 8];
            if w.iter().any(|&v| v != 0.0) {
                for (off, &v) in w.iter().enumerate() {
                    if v.abs() > DROP_TOL {
                        self.scratch.last_spike.push((k + off, v));
                    }
                }
            }
            k += 8;
        }
        for (idx, &v) in self.scratch.work[k..m].iter().enumerate() {
            if v.abs() > DROP_TOL {
                self.scratch.last_spike.push((k + idx, v));
            }
        }
    }

    #[inline]
    fn apply_u_col_dense(&mut self, cur: usize) {
        let wk = self.scratch.work[cur];
        if wk != 0.0 {
            let zk = wk / self.core.u.diag[cur];
            self.scratch.work[cur] = zk;
            let (rows, vals) = self.core.u.cols.slices(cur);
            for (&r, &val) in rows.iter().zip(vals.iter()) {
                self.scratch.work[r as usize] -= val * zk;
            }
        }
    }

    #[inline]
    fn apply_ut_row_dense(&mut self, cur: usize) {
        let wk = self.scratch.work[cur];
        if wk != 0.0 {
            let zk = wk / self.core.u.diag[cur];
            self.scratch.work[cur] = zk;
            if !self.core.u.rows.is_list_empty(cur) {
                let (cols, vals) = self.core.u.rows.slices(cur);
                for (&c, &val) in cols.iter().zip(vals.iter()) {
                    self.scratch.work[c as usize] -= val * zk;
                }
            }
        }
    }

    #[inline]
    pub(super) fn solve_u_dense_backward_active(&mut self) {
        for idx in (0..self.adaptive.core.u_moved_order.len()).rev() {
            let cur = self.adaptive.core.u_moved_order[idx];
            self.apply_u_col_dense(cur);
        }
        let moved_stamp = self.adaptive.core.u_moved_stamp;
        for idx in (0..self.core.active.u_cols.len()).rev() {
            let cur = self.core.active.u_cols[idx] as usize;
            let wk = self.scratch.work[cur];
            if wk != 0.0 && self.adaptive.core.u_moved_mark[cur] != moved_stamp {
                let zk = wk / self.core.u.diag[cur];
                self.scratch.work[cur] = zk;
                let (rows, vals) = self.core.u.cols.slices(cur);
                for (&r, &val) in rows.iter().zip(vals.iter()) {
                    self.scratch.work[r as usize] -= val * zk;
                }
            }
        }
        for &cur_u32 in &self.core.active.u_div_cols {
            let cur = cur_u32 as usize;
            let wk = self.scratch.work[cur];
            if wk != 0.0 && self.adaptive.core.u_moved_mark[cur] != moved_stamp {
                self.scratch.work[cur] = wk / self.core.u.diag[cur];
            }
        }
    }

    #[inline]
    pub(super) fn solve_ut_dense_forward_active(&mut self) {
        if self.core.etas.update_count > 0 {
            let moved_stamp = self.adaptive.core.u_moved_stamp;
            for cur in 0..self.core.dim {
                if self.scratch.work[cur] != 0.0
                    && self.adaptive.core.u_moved_mark[cur] != moved_stamp
                {
                    self.apply_ut_row_dense(cur);
                }
            }
            for idx in 0..self.adaptive.core.u_moved_order.len() {
                let cur = self.adaptive.core.u_moved_order[idx];
                self.apply_ut_row_dense(cur);
            }
            return;
        }
        for idx in 0..self.core.active.u_rows.len() {
            let cur = self.core.active.u_rows[idx] as usize;
            self.apply_ut_row_dense(cur);
        }
        for &cur_u32 in &self.core.active.u_div_rows {
            let cur = cur_u32 as usize;
            let wk = self.scratch.work[cur];
            if wk != 0.0 {
                self.scratch.work[cur] = wk / self.core.u.diag[cur];
            }
        }
    }

    pub(crate) fn ftran_col_and_tau_dense_save_spike(
        &mut self,
        col_entries: &[(usize, f64)],
        rho_indices: &[usize],
        rho_vals: &[f64],
        alpha_out: &mut SparseVec,
        tau_at_alpha: &mut Vec<f64>,
    ) -> usize {
        alpha_out.clear();
        tau_at_alpha.clear();
        let m = self.core.dim;
        if m == 0 {
            self.scratch.last_spike.clear();
            return 0;
        }
        if self.scratch.work2.len() != m {
            self.scratch.work2.resize(m, 0.0);
        }

        let (mut min_k, mut rhs_sig) = (m, 0u128);
        for &(r, v) in col_entries {
            if v != 0.0 {
                let k = self.core.perm.row_inv[r];
                self.scratch.work[k] += v;
                min_k = min_k.min(k);
                rhs_sig |= 1u128 << (k & 127);
            }
        }
        for (&r, &v) in rho_indices.iter().zip(rho_vals.iter()) {
            if v != 0.0 {
                let k = self.core.perm.row_inv[r];
                self.scratch.work2[k] += v;
                min_k = min_k.min(k);
                rhs_sig |= 1u128 << (k & 127);
            }
        }
        if min_k == m {
            self.scratch.last_spike.clear();
            self.record_ftran_density(col_entries.len(), 0, FtranChannel::Col, false);
            self.record_ftran_density(rho_indices.len(), 0, FtranChannel::Tau, false);
            return 0;
        }

        self.solve_l_and_ft_joint(min_k, rhs_sig);
        self.extract_last_spike_from_work();
        self.solve_u_joint_backward();

        let mut tau_nnz = 0usize;
        let mut k = 0usize;
        while k + 8 <= m {
            let any1 = self.scratch.work[k..k + 8].iter().any(|&v| v != 0.0);
            let any2 = self.scratch.work2[k..k + 8].iter().any(|&v| v != 0.0);
            if any1 || any2 {
                for cur in k..k + 8 {
                    let (v1, v2) = (self.scratch.work[cur], self.scratch.work2[cur]);
                    if v1 != 0.0 {
                        self.scratch.work[cur] = 0.0;
                        if v1.abs() > DROP_TOL {
                            alpha_out.push(self.core.perm.col_perm[cur], v1);
                            tau_at_alpha.push(if v2.abs() > DROP_TOL { v2 } else { 0.0 });
                        }
                    }
                    if v2 != 0.0 {
                        self.scratch.work2[cur] = 0.0;
                        if v2.abs() > DROP_TOL {
                            tau_nnz += 1;
                        }
                    }
                }
            }
            k += 8;
        }
        for cur in k..m {
            let (v1, v2) = (self.scratch.work[cur], self.scratch.work2[cur]);
            if v1 != 0.0 {
                self.scratch.work[cur] = 0.0;
                if v1.abs() > DROP_TOL {
                    alpha_out.push(self.core.perm.col_perm[cur], v1);
                    tau_at_alpha.push(if v2.abs() > DROP_TOL { v2 } else { 0.0 });
                }
            }
            if v2 != 0.0 {
                self.scratch.work2[cur] = 0.0;
                if v2.abs() > DROP_TOL {
                    tau_nnz += 1;
                }
            }
        }

        self.record_ftran_density(col_entries.len(), alpha_out.len(), FtranChannel::Col, false);
        self.record_ftran_density(rho_indices.len(), tau_nnz, FtranChannel::Tau, false);
        tau_nnz
    }

    fn solve_l_and_ft_joint(&mut self, min_k: usize, mut sig_any: u128) {
        let l_start = self
            .core
            .active
            .l_cols
            .partition_point(|&k| (k as usize) < min_k);
        let track_sig = !self.core.etas.rows.is_empty();
        for &k_u32 in &self.core.active.l_cols[l_start..] {
            let k = k_u32 as usize;
            let (w1, w2) = (self.scratch.work[k], self.scratch.work2[k]);
            if w1 == 0.0 && w2 == 0.0 {
                continue;
            }
            let (st, en) = (self.core.l.col_starts[k], self.core.l.col_starts[k + 1]);
            let rows = &self.core.l.col_rows[st..en];
            let vals = &self.core.l.col_vals[st..en];
            let need_sig = track_sig && sig_any != u128::MAX;
            if need_sig {
                sig_any |= 1u128 << (k & 127);
            }
            if w1 != 0.0 && w2 != 0.0 {
                for (&r_u32, &lv) in rows.iter().zip(vals.iter()) {
                    let r = r_u32 as usize;
                    self.scratch.work[r] -= lv * w1;
                    self.scratch.work2[r] -= lv * w2;
                }
            } else if w1 != 0.0 {
                for (&r_u32, &lv) in rows.iter().zip(vals.iter()) {
                    self.scratch.work[r_u32 as usize] -= lv * w1;
                }
            } else {
                for (&r_u32, &lv) in rows.iter().zip(vals.iter()) {
                    self.scratch.work2[r_u32 as usize] -= lv * w2;
                }
            }
            if need_sig {
                for &r_u32 in rows {
                    sig_any |= 1u128 << (r_u32 & 127);
                }
            }
        }
        for s in 0..self.core.etas.rows.len() {
            if (sig_any & self.core.etas.sigs[s]) == 0 {
                continue;
            }
            let (mut d1, mut d2) = (0.0_f64, 0.0_f64);
            for pos in self.core.etas.starts[s]..self.core.etas.starts[s + 1] {
                let (c, ev) = (self.core.etas.cols[pos] as usize, self.core.etas.vals[pos]);
                d1 += ev * self.scratch.work[c];
                d2 += ev * self.scratch.work2[c];
            }
            let row_s = self.core.etas.rows[s];
            if d1 != 0.0 {
                self.scratch.work[row_s] -= d1;
                sig_any |= 1u128 << (row_s & 127);
            }
            if d2 != 0.0 {
                self.scratch.work2[row_s] -= d2;
                sig_any |= 1u128 << (row_s & 127);
            }
        }
    }

    fn apply_u_col_joint(&mut self, cur: usize) {
        let (w1, w2) = (self.scratch.work[cur], self.scratch.work2[cur]);
        if w1 == 0.0 && w2 == 0.0 {
            return;
        }
        let d = self.core.u.diag[cur];
        let (rows, vals) = self.core.u.cols.slices(cur);
        if w1 != 0.0 && w2 != 0.0 {
            let (z1, z2) = (w1 / d, w2 / d);
            (self.scratch.work[cur], self.scratch.work2[cur]) = (z1, z2);
            for (&r, &val) in rows.iter().zip(vals.iter()) {
                let ru = r as usize;
                self.scratch.work[ru] -= val * z1;
                self.scratch.work2[ru] -= val * z2;
            }
        } else if w1 != 0.0 {
            let z1 = w1 / d;
            self.scratch.work[cur] = z1;
            for (&r, &val) in rows.iter().zip(vals.iter()) {
                self.scratch.work[r as usize] -= val * z1;
            }
        } else {
            let z2 = w2 / d;
            self.scratch.work2[cur] = z2;
            for (&r, &val) in rows.iter().zip(vals.iter()) {
                self.scratch.work2[r as usize] -= val * z2;
            }
        }
    }

    fn solve_u_joint_backward(&mut self) {
        for idx in (0..self.adaptive.core.u_moved_order.len()).rev() {
            let cur = self.adaptive.core.u_moved_order[idx];
            self.apply_u_col_joint(cur);
        }
        let moved_stamp = self.adaptive.core.u_moved_stamp;
        for idx in (0..self.core.active.u_cols.len()).rev() {
            let cur = self.core.active.u_cols[idx] as usize;
            if (self.scratch.work[cur] != 0.0 || self.scratch.work2[cur] != 0.0)
                && self.adaptive.core.u_moved_mark[cur] != moved_stamp
            {
                self.apply_u_col_joint(cur);
            }
        }
        for &cur_u32 in &self.core.active.u_div_cols {
            let cur = cur_u32 as usize;
            let (w1, w2) = (self.scratch.work[cur], self.scratch.work2[cur]);
            if (w1 != 0.0 || w2 != 0.0) && self.adaptive.core.u_moved_mark[cur] != moved_stamp {
                let d = self.core.u.diag[cur];
                if w1 != 0.0 {
                    self.scratch.work[cur] = w1 / d;
                }
                if w2 != 0.0 {
                    self.scratch.work2[cur] = w2 / d;
                }
            }
        }
    }

    #[inline]
    pub(super) fn gather_clear_col_perm_dense(&mut self, len: usize, out: &mut SparseVec) {
        let mut k = 0usize;
        while k + 8 <= len {
            if self.scratch.work[k..k + 8].iter().any(|&v| v != 0.0) {
                for cur in k..k + 8 {
                    let v = self.scratch.work[cur];
                    if v != 0.0 {
                        self.scratch.work[cur] = 0.0;
                        if v.abs() > DROP_TOL {
                            out.push(self.core.perm.col_perm[cur], v);
                        }
                    }
                }
            }
            k += 8;
        }
        for cur in k..len {
            let v = self.scratch.work[cur];
            if v != 0.0 {
                self.scratch.work[cur] = 0.0;
                if v.abs() > DROP_TOL {
                    out.push(self.core.perm.col_perm[cur], v);
                }
            }
        }
    }

    #[inline]
    pub(in crate::lp) fn gather_clear_row_perm_dense<const EXACT: bool>(
        &mut self,
        len: usize,
        out: &mut SparseVec,
    ) {
        let mut k = 0usize;
        while k + 8 <= len {
            if self.scratch.work[k..k + 8].iter().any(|&v| v != 0.0) {
                for cur in k..k + 8 {
                    let v = self.scratch.work[cur];
                    if v != 0.0 {
                        self.scratch.work[cur] = 0.0;
                        if EXACT || v.abs() > DROP_TOL {
                            out.push(self.core.perm.row_perm[cur], v);
                        }
                    }
                }
            }
            k += 8;
        }
        for cur in k..len {
            let v = self.scratch.work[cur];
            if v != 0.0 {
                self.scratch.work[cur] = 0.0;
                if EXACT || v.abs() > DROP_TOL {
                    out.push(self.core.perm.row_perm[cur], v);
                }
            }
        }
    }

    pub(in crate::lp) fn finish_ftran_dense_from_work(
        &mut self,
        min_k: usize,
        rhs_sig: u128,
        out: &mut SparseVec,
        save_spike: bool,
    ) {
        let mut active_sig = self.solve_l_dense_active(min_k, rhs_sig);
        for s in 0..self.core.etas.rows.len() {
            if (active_sig & self.core.etas.sigs[s]) == 0 {
                continue;
            }
            let dot: f64 = (self.core.etas.starts[s]..self.core.etas.starts[s + 1])
                .map(|p| {
                    self.core.etas.vals[p] * self.scratch.work[self.core.etas.cols[p] as usize]
                })
                .sum();
            if dot != 0.0 {
                let row_s = self.core.etas.rows[s];
                self.scratch.work[row_s] -= dot;
                active_sig |= 1u128 << (row_s & 127);
            }
        }
        if save_spike {
            self.extract_last_spike_from_work();
        }
        self.solve_u_dense_backward_active();
        let dim = self.core.dim;
        self.gather_clear_col_perm_dense(dim, out);
    }

    // -----------------------------------------------------------------------
    // Bounded-DFS hyper-sparse FTRAN / BTRAN kernels
    // -----------------------------------------------------------------------

    pub(super) fn ftran_sparse_fast(
        &mut self,
        rhs_entries: &[(usize, f64)],
        out: &mut SparseVec,
        save_spike: bool,
    ) {
        let limit = dense_fallback_reach_limit(self.core.dim);
        let channel = FtranChannel::from_save_spike(save_spike);
        if !self.ftran_sparse_l_and_ft(rhs_entries, limit, out, save_spike) {
            self.record_ftran_density(rhs_entries.len(), out.len(), channel, false);
            return;
        }
        let u_sparse = self.ftran_sparse_u_stage(limit, out);
        self.record_ftran_density(rhs_entries.len(), out.len(), channel, u_sparse);
    }

    fn ftran_sparse_l_and_ft(
        &mut self,
        rhs_entries: &[(usize, f64)],
        limit: usize,
        out: &mut SparseVec,
        save_spike: bool,
    ) -> bool {
        let stamp_l = self.next_stamp();
        self.scratch.order.clear();
        self.scratch.sinks_buf.clear();
        let (mut l_sparse_ok, mut min_k, mut rhs_sig) = (true, self.core.dim, 0u128);
        for &(r, v) in rhs_entries {
            if v == 0.0 {
                continue;
            }
            let k = self.core.perm.row_inv[r];
            min_k = min_k.min(k);
            rhs_sig |= 1u128 << (k & 127);
            if !l_sparse_ok || self.scratch.mark[k] == stamp_l {
                self.scratch.work[k] += v;
            } else {
                self.scratch.work[k] = v;
                let mut dfs = BoundedDfs::new(&mut self.scratch, stamp_l, limit);
                if !dfs.reach_csr(k, &self.core.l.col_starts, &self.core.l.col_rows) {
                    l_sparse_ok = false;
                }
            }
        }
        if !l_sparse_ok {
            self.finish_ftran_dense_from_work(min_k, rhs_sig, out, save_spike);
            return false;
        }
        let mut active_sig = 0u128;
        for idx_pos in (0..self.scratch.order.len()).rev() {
            let k = self.scratch.order[idx_pos];
            let wk = self.scratch.work[k];
            if wk != 0.0 {
                active_sig |= 1u128 << (k & 127);
                for idx in self.core.l.col_starts[k]..self.core.l.col_starts[k + 1] {
                    self.scratch.work[self.core.l.col_rows[idx] as usize] -=
                        self.core.l.col_vals[idx] * wk;
                }
            }
        }
        for &k in &self.scratch.sinks_buf {
            if self.scratch.work[k] != 0.0 {
                active_sig |= 1u128 << (k & 127);
            }
        }
        self.apply_ft_etas_sparse_ftran(stamp_l, active_sig);
        self.collect_seeds_from_order_and_sinks(SeedFilter::DropBelowTol, save_spike);
        true
    }

    fn apply_ft_etas_sparse_ftran(&mut self, stamp_l: u32, mut active_sig: u128) {
        for s in 0..self.core.etas.rows.len() {
            if (active_sig & self.core.etas.sigs[s]) == 0 {
                continue;
            }
            let mut dot = 0.0_f64;
            for pos in self.core.etas.starts[s]..self.core.etas.starts[s + 1] {
                let j = self.core.etas.cols[pos] as usize;
                if self.scratch.mark[j] == stamp_l {
                    dot += self.core.etas.vals[pos] * self.scratch.work[j];
                }
            }
            if dot != 0.0 {
                let k = self.core.etas.rows[s];
                active_sig |= 1u128 << (k & 127);
                if self.scratch.mark[k] == stamp_l {
                    self.scratch.work[k] -= dot;
                } else {
                    self.scratch.mark[k] = stamp_l;
                    self.scratch.work[k] = -dot;
                    self.scratch.sinks_buf.push(k);
                }
            }
        }
    }

    fn collect_seeds_from_order_and_sinks(&mut self, filter: SeedFilter, save_spike: bool) {
        self.scratch.seeds_buf.clear();
        let exact = filter == SeedFilter::ExactNonZero;
        for &k in self
            .scratch
            .order
            .iter()
            .chain(self.scratch.sinks_buf.iter())
        {
            let v = self.scratch.work[k];
            self.scratch.work[k] = 0.0;
            if (exact && v != 0.0) || v.abs() > DROP_TOL {
                self.scratch.seeds_buf.push((k, v));
            }
        }
        if save_spike {
            self.scratch.last_spike.clear();
            self.scratch
                .last_spike
                .extend_from_slice(&self.scratch.seeds_buf);
        }
    }

    fn ftran_sparse_u_stage(&mut self, limit: usize, out: &mut SparseVec) -> bool {
        let stamp_u = self.next_stamp();
        self.scratch.order.clear();
        self.scratch.sinks_buf.clear();
        let mut u_sparse_ok = true;
        for idx in 0..self.scratch.seeds_buf.len() {
            let (k, v) = self.scratch.seeds_buf[idx];
            if !u_sparse_ok || self.scratch.mark[k] == stamp_u {
                self.scratch.work[k] += v;
            } else {
                self.scratch.work[k] = v;
                let mut dfs = BoundedDfs::new(&mut self.scratch, stamp_u, limit);
                if !dfs.reach_arena(k, &self.core.u.cols) {
                    u_sparse_ok = false;
                }
            }
        }
        if !u_sparse_ok {
            self.solve_u_dense_backward_active();
            let dim = self.core.dim;
            self.gather_clear_col_perm_dense(dim, out);
            return false;
        }
        for idx_pos in (0..self.scratch.order.len()).rev() {
            let k = self.scratch.order[idx_pos];
            self.apply_u_col_dense(k);
        }
        for &k in &self.scratch.sinks_buf {
            let wk = self.scratch.work[k];
            if wk != 0.0 && self.core.u.diag[k].to_bits() != 1.0_f64.to_bits() {
                self.scratch.work[k] = wk / self.core.u.diag[k];
            }
        }
        for &k in self
            .scratch
            .order
            .iter()
            .chain(self.scratch.sinks_buf.iter())
        {
            let v = self.scratch.work[k];
            self.scratch.work[k] = 0.0;
            if v.abs() > DROP_TOL {
                out.push(self.core.perm.col_perm[k], v);
            }
        }
        true
    }

    pub(super) fn btran_unit_sparse_fast<const EXACT: bool>(
        &mut self,
        basis_pos: usize,
        out: &mut SparseVec,
    ) {
        let limit = dense_fallback_reach_limit(self.core.dim);
        let k0 = self.core.perm.col_inv[basis_pos];
        let stamp_u = self.next_stamp();
        self.scratch.order.clear();
        self.scratch.sinks_buf.clear();
        self.scratch.work[k0] = 1.0;
        let u_ok =
            BoundedDfs::new(&mut self.scratch, stamp_u, limit).reach_arena(k0, &self.core.u.rows);
        if !u_ok {
            self.scratch.work[k0] = 0.0;
            self.btran_unit_via_dense_inner::<EXACT>(basis_pos, out);
            self.record_btran_density(out.len(), false);
            return;
        }
        let d_k0 = self.begin_btran_ut_cache(k0);
        for idx_pos in (0..self.scratch.order.len()).rev() {
            let k = self.scratch.order[idx_pos];
            let wk = self.scratch.work[k];
            if wk == 0.0 {
                continue;
            }
            let zk = wk / self.core.u.diag[k];
            self.scratch.work[k] = zk;
            self.record_ft_eta_entry(k, k0, d_k0, zk);
            let (cols, vals) = self.core.u.rows.slices(k);
            for (&c, &val) in cols.iter().zip(vals.iter()) {
                self.scratch.work[c as usize] -= val * zk;
            }
        }
        for idx_pos in 0..self.scratch.sinks_buf.len() {
            let k = self.scratch.sinks_buf[idx_pos];
            let wk = self.scratch.work[k];
            if wk != 0.0 {
                let zk = if self.core.u.diag[k].to_bits() == 1.0_f64.to_bits() {
                    wk
                } else {
                    let z = wk / self.core.u.diag[k];
                    self.scratch.work[k] = z;
                    z
                };
                self.record_ft_eta_entry(k, k0, d_k0, zk);
            }
        }
        self.apply_ft_etas_sparse_btran(stamp_u);
        let filter = if EXACT {
            SeedFilter::ExactNonZero
        } else {
            SeedFilter::DropBelowTol
        };
        self.collect_seeds_from_order_and_sinks(filter, false);
        let l_sparse = self.btran_sparse_l_stage::<EXACT>(limit, out);
        self.record_btran_density(out.len(), l_sparse);
    }

    fn apply_ft_etas_sparse_btran(&mut self, stamp_u: u32) {
        for s in (0..self.core.etas.rows.len()).rev() {
            let k = self.core.etas.rows[s];
            if self.scratch.mark[k] != stamp_u {
                continue;
            }
            let wk = self.scratch.work[k];
            if wk == 0.0 {
                continue;
            }
            for pos in self.core.etas.starts[s]..self.core.etas.starts[s + 1] {
                let (j, val) = (self.core.etas.cols[pos] as usize, self.core.etas.vals[pos]);
                if self.scratch.mark[j] == stamp_u {
                    self.scratch.work[j] -= val * wk;
                } else {
                    self.scratch.mark[j] = stamp_u;
                    self.scratch.work[j] = -val * wk;
                    self.scratch.sinks_buf.push(j);
                }
            }
        }
    }

    fn btran_sparse_l_stage<const EXACT: bool>(
        &mut self,
        limit: usize,
        out: &mut SparseVec,
    ) -> bool {
        let stamp_l = self.next_stamp();
        self.scratch.order.clear();
        self.scratch.sinks_buf.clear();
        let (mut l_sparse_ok, mut max_k) = (true, 0usize);
        for idx in 0..self.scratch.seeds_buf.len() {
            let (k, v) = self.scratch.seeds_buf[idx];
            max_k = max_k.max(k);
            if !l_sparse_ok || self.scratch.mark[k] == stamp_l {
                self.scratch.work[k] += v;
            } else {
                self.scratch.work[k] = v;
                let mut dfs = BoundedDfs::new(&mut self.scratch, stamp_l, limit);
                if !dfs.reach_csr(k, &self.core.l.row_starts, &self.core.l.row_cols) {
                    l_sparse_ok = false;
                }
            }
        }
        if !l_sparse_ok {
            let end_idx = self
                .core
                .active
                .l_rows
                .partition_point(|&k| (k as usize) <= max_k);
            for &k_u32 in self.core.active.l_rows[..end_idx].iter().rev() {
                let k = k_u32 as usize;
                let wk = self.scratch.work[k];
                if wk != 0.0 {
                    for idx in self.core.l.row_starts[k]..self.core.l.row_starts[k + 1] {
                        self.scratch.work[self.core.l.row_cols[idx] as usize] -=
                            self.core.l.row_vals[idx] * wk;
                    }
                }
            }
            self.gather_clear_row_perm_dense::<EXACT>(max_k + 1, out);
            return false;
        }
        for idx_pos in (0..self.scratch.order.len()).rev() {
            let k = self.scratch.order[idx_pos];
            let wk = self.scratch.work[k];
            if wk != 0.0 {
                for idx in self.core.l.row_starts[k]..self.core.l.row_starts[k + 1] {
                    self.scratch.work[self.core.l.row_cols[idx] as usize] -=
                        self.core.l.row_vals[idx] * wk;
                }
            }
        }
        for &k in self
            .scratch
            .order
            .iter()
            .chain(self.scratch.sinks_buf.iter())
        {
            let v = self.scratch.work[k];
            self.scratch.work[k] = 0.0;
            if EXACT || v.abs() > DROP_TOL {
                out.push(self.core.perm.row_perm[k], v);
            }
        }
        true
    }
}

struct BoundedDfs<'a> {
    mark: &'a mut [u32],
    stamp: u32,
    limit: usize,
    stack: &'a mut Vec<(usize, usize, usize)>,
    order: &'a mut Vec<usize>,
    sinks: &'a mut Vec<usize>,
    work: &'a mut [f64],
}

impl<'a> BoundedDfs<'a> {
    fn new(scratch: &'a mut super::SolveScratch, stamp: u32, limit: usize) -> Self {
        Self {
            mark: &mut scratch.mark,
            stamp,
            limit,
            stack: &mut scratch.dfs_stack,
            order: &mut scratch.order,
            sinks: &mut scratch.sinks_buf,
            work: &mut scratch.work,
        }
    }

    fn reach_csr(&mut self, start_node: usize, starts: &[usize], targets: &[u32]) -> bool {
        self.mark[start_node] = self.stamp;
        let (s0, e0) = (starts[start_node], starts[start_node + 1]);
        let mut visited = self.order.len() + self.sinks.len() + 1;
        if s0 == e0 {
            self.sinks.push(start_node);
            return visited <= self.limit;
        }
        if visited > self.limit {
            return false;
        }
        self.stack.clear();
        let (mut cur, mut pos, mut end) = (start_node, s0, e0);
        loop {
            let mut descended = false;
            while pos < end {
                let next = targets[pos] as usize;
                pos += 1;
                if self.mark[next] != self.stamp {
                    self.mark[next] = self.stamp;
                    self.work[next] = 0.0;
                    visited += 1;
                    let (ns, ne) = (starts[next], starts[next + 1]);
                    if ns == ne {
                        self.sinks.push(next);
                        if visited > self.limit {
                            self.stack.clear();
                            return false;
                        }
                    } else {
                        if visited > self.limit {
                            self.stack.clear();
                            return false;
                        }
                        self.stack.push((cur, pos, end));
                        cur = next;
                        pos = ns;
                        end = ne;
                        descended = true;
                        break;
                    }
                }
            }
            if !descended {
                self.order.push(cur);
                if let Some((p_cur, p_pos, p_end)) = self.stack.pop() {
                    cur = p_cur;
                    pos = p_pos;
                    end = p_end;
                } else {
                    return true;
                }
            }
        }
    }

    fn reach_arena(&mut self, start_node: usize, adj: &SparseLists) -> bool {
        self.mark[start_node] = self.stamp;
        let (s0, e0) = adj.list_range(start_node);
        let mut visited = self.order.len() + self.sinks.len() + 1;
        if s0 == e0 {
            self.sinks.push(start_node);
            return visited <= self.limit;
        }
        if visited > self.limit {
            return false;
        }
        let indices = adj.raw_indices();
        self.stack.clear();
        let (mut cur, mut pos, mut end) = (start_node, s0, e0);
        loop {
            let mut descended = false;
            while pos < end {
                let next = indices[pos] as usize;
                pos += 1;
                if self.mark[next] != self.stamp {
                    self.mark[next] = self.stamp;
                    self.work[next] = 0.0;
                    visited += 1;
                    let (ns, ne) = adj.list_range(next);
                    if ns == ne {
                        self.sinks.push(next);
                        if visited > self.limit {
                            self.stack.clear();
                            return false;
                        }
                    } else {
                        if visited > self.limit {
                            self.stack.clear();
                            return false;
                        }
                        self.stack.push((cur, pos, end));
                        cur = next;
                        pos = ns;
                        end = ne;
                        descended = true;
                        break;
                    }
                }
            }
            if !descended {
                self.order.push(cur);
                if let Some((p_cur, p_pos, p_end)) = self.stack.pop() {
                    cur = p_cur;
                    pos = p_pos;
                    end = p_end;
                } else {
                    return true;
                }
            }
        }
    }
}

impl BasisFactor {
    pub fn ftran_dense(&mut self, rhs: &mut [f64]) {
        let m = self.core.dim;
        if m == 0 {
            return;
        }
        for k in 0..m {
            self.scratch.work[k] = rhs[self.core.perm.row_perm[k]];
        }
        let _ = self.solve_l_dense_active(0, 0);
        for s in 0..self.core.etas.rows.len() {
            let dot: f64 = (self.core.etas.starts[s]..self.core.etas.starts[s + 1])
                .map(|p| {
                    self.core.etas.vals[p] * self.scratch.work[self.core.etas.cols[p] as usize]
                })
                .sum();
            self.scratch.work[self.core.etas.rows[s]] -= dot;
        }
        self.solve_u_dense_backward_active();
        for k in 0..m {
            rhs[self.core.perm.col_perm[k]] = self.scratch.work[k];
            self.scratch.work[k] = 0.0;
        }
    }

    pub fn ftran_sparse(&mut self, rhs_entries: &[(usize, f64)], out: &mut SparseVec) {
        self.ftran_sparse_inner(rhs_entries, out, false);
    }

    pub fn ftran_sparse_save_spike(&mut self, rhs_entries: &[(usize, f64)], out: &mut SparseVec) {
        self.ftran_sparse_inner(rhs_entries, out, true);
    }

    fn ftran_sparse_inner(
        &mut self,
        rhs_entries: &[(usize, f64)],
        out: &mut SparseVec,
        save_spike: bool,
    ) {
        out.clear();
        if self.core.dim == 0 || rhs_entries.is_empty() {
            if save_spike {
                self.scratch.last_spike.clear();
            }
            return;
        }
        if !self.should_use_sparse_ftran(rhs_entries.len(), save_spike) {
            self.ftran_sparse_via_dense(rhs_entries, out, save_spike);
            self.record_ftran_density(
                rhs_entries.len(),
                out.len(),
                FtranChannel::from_save_spike(save_spike),
                false,
            );
            return;
        }
        self.ftran_sparse_fast(rhs_entries, out, save_spike);
    }

    pub fn btran_dense(&mut self, rhs: &mut [f64]) {
        let m = self.core.dim;
        if m == 0 {
            return;
        }
        for k in 0..m {
            self.scratch.work[k] = rhs[self.core.perm.col_perm[k]];
        }
        self.solve_ut_dense_forward_active();
        for s in (0..self.core.etas.rows.len()).rev() {
            let wk = self.scratch.work[self.core.etas.rows[s]];
            if wk != 0.0 {
                for pos in self.core.etas.starts[s]..self.core.etas.starts[s + 1] {
                    self.scratch.work[self.core.etas.cols[pos] as usize] -=
                        self.core.etas.vals[pos] * wk;
                }
            }
        }
        for &k_u32 in self.core.active.l_rows.iter().rev() {
            let k = k_u32 as usize;
            let wk = self.scratch.work[k];
            if wk != 0.0 {
                for idx in self.core.l.row_starts[k]..self.core.l.row_starts[k + 1] {
                    self.scratch.work[self.core.l.row_cols[idx] as usize] -=
                        self.core.l.row_vals[idx] * wk;
                }
            }
        }
        for k in 0..m {
            rhs[self.core.perm.row_perm[k]] = self.scratch.work[k];
            self.scratch.work[k] = 0.0;
        }
    }

    pub fn btran_unit(&mut self, basis_pos: usize, out: &mut SparseVec) {
        self.btran_unit_inner::<false>(basis_pos, out);
    }

    pub fn btran_unit_exact(&mut self, basis_pos: usize, out: &mut SparseVec) {
        self.btran_unit_inner::<true>(basis_pos, out);
    }

    fn btran_unit_inner<const EXACT: bool>(&mut self, basis_pos: usize, out: &mut SparseVec) {
        out.clear();
        if self.core.dim == 0 {
            return;
        }
        if !self.should_use_sparse_btran() {
            self.btran_unit_via_dense_inner::<EXACT>(basis_pos, out);
            self.record_btran_density(out.len(), false);
            return;
        }
        self.btran_unit_sparse_fast::<EXACT>(basis_pos, out);
    }

    #[inline]
    pub(in crate::lp) fn begin_btran_ut_cache(&mut self, k0: usize) -> f64 {
        self.scratch
            .ft_row_eta
            .begin_btran_ut(k0, self.core.etas.update_count);
        self.core.u.diag[k0]
    }

    #[inline]
    pub(in crate::lp) fn record_ft_eta_entry(&mut self, cur: usize, k0: usize, d_k0: f64, zk: f64) {
        self.scratch.ft_row_eta.record_entry(cur, k0, d_k0, zk);
    }

    pub(super) fn next_stamp(&mut self) -> u32 {
        self.scratch.stamp = self.scratch.stamp.wrapping_add(1);
        if self.scratch.stamp == 0 {
            self.scratch.mark.fill(0);
            self.scratch.stamp = 1;
        }
        self.scratch.stamp
    }
}
