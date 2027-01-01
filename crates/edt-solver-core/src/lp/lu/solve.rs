//! Flat sparse-list arena (`SparseLists`) plus dense and bounded-DFS hyper-sparse
//! FTRAN/BTRAN kernels for [`BasisFactor`].

use std::mem::size_of_val;

use super::{BasisFactor, DROP_TOL, SparseVec};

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
// Flat dynamic sparse-list arena for U rows and columns
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub(crate) struct SparseLists {
    offsets: Vec<usize>,
    lens: Vec<usize>,
    caps: Vec<usize>,
    indices: Vec<u32>,
    values: Vec<f64>,
}

impl Clone for SparseLists {
    fn clone(&self) -> Self {
        Self {
            offsets: self.offsets.clone(),
            lens: self.lens.clone(),
            caps: self.caps.clone(),
            indices: self.indices.clone(),
            values: self.values.clone(),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.offsets.clone_from(&source.offsets);
        self.lens.clone_from(&source.lens);
        self.caps.clone_from(&source.caps);
        self.indices.clone_from(&source.indices);
        self.values.clone_from(&source.values);
    }
}

impl SparseLists {
    pub(super) fn clone_bytes(&self) -> usize {
        size_of_val(self.offsets.as_slice())
            + size_of_val(self.lens.as_slice())
            + size_of_val(self.caps.as_slice())
            + size_of_val(self.indices.as_slice())
            + size_of_val(self.values.as_slice())
    }

    #[must_use]
    pub(super) fn new(dim: usize) -> Self {
        Self {
            offsets: vec![0; dim],
            lens: vec![0; dim],
            caps: vec![0; dim],
            indices: Vec::new(),
            values: Vec::new(),
        }
    }

    pub(super) fn clear_and_resize(&mut self, dim: usize) {
        self.offsets.clear();
        self.offsets.resize(dim, 0);
        self.lens.clear();
        self.lens.resize(dim, 0);
        self.caps.clear();
        self.caps.resize(dim, 0);
        self.indices.clear();
        self.values.clear();
    }

    pub(super) fn reset_with_counts(&mut self, counts: &[usize]) {
        self.offsets.clear();
        self.offsets.reserve(counts.len());
        self.lens.clear();
        self.lens.resize(counts.len(), 0);
        self.caps.clear();
        self.caps.extend_from_slice(counts);
        let mut total = 0usize;
        for &c in counts {
            self.offsets.push(total);
            total += c;
        }
        self.indices.resize(total, 0);
        self.values.resize(total, 0.0);
    }

    #[inline]
    #[must_use]
    pub(super) fn indices_slice(&self, k: usize) -> &[u32] {
        let start = self.offsets[k];
        &self.indices[start..start + self.lens[k]]
    }

    #[inline]
    #[must_use]
    pub(in crate::lp) fn slices(&self, k: usize) -> (&[u32], &[f64]) {
        let start = self.offsets[k];
        let end = start + self.lens[k];
        (&self.indices[start..end], &self.values[start..end])
    }

    #[inline]
    #[must_use]
    pub(super) fn list_len(&self, k: usize) -> usize {
        self.lens[k]
    }

    #[inline]
    #[must_use]
    pub(super) fn is_list_empty(&self, k: usize) -> bool {
        self.lens[k] == 0
    }

    #[inline]
    pub(super) fn clear_list(&mut self, k: usize) {
        self.lens[k] = 0;
    }

    #[inline]
    pub(super) fn remove_first(&mut self, k: usize, target: usize) -> bool {
        let (target32, start, len) = (target as u32, self.offsets[k], self.lens[k]);
        let idx_slice = &mut self.indices[start..start + len];
        if let Some(pos) = idx_slice.iter().position(|&idx| idx == target32) {
            let last = len - 1;
            idx_slice[pos] = idx_slice[last];
            self.values[start + pos] = self.values[start + last];
            self.lens[k] = last;
            true
        } else {
            false
        }
    }

    #[inline]
    pub(super) fn push(&mut self, k: usize, item: (usize, f64)) {
        let len = self.lens[k];
        if len < self.caps[k] {
            let pos = self.offsets[k] + len;
            self.indices[pos] = item.0 as u32;
            self.values[pos] = item.1;
            self.lens[k] = len + 1;
        } else {
            self.push_relocate(k, item);
        }
    }

    fn push_relocate(&mut self, k: usize, item: (usize, f64)) {
        let (old_start, old_len) = (self.offsets[k], self.lens[k]);
        let new_cap = (old_len + 1).next_power_of_two().max(4);
        let new_start = self.indices.len();
        self.indices.reserve(new_cap);
        self.indices.resize(new_start + new_cap, 0);
        self.indices
            .copy_within(old_start..old_start + old_len, new_start);
        self.indices[new_start + old_len] = item.0 as u32;

        self.values.reserve(new_cap);
        self.values.resize(new_start + new_cap, 0.0);
        self.values
            .copy_within(old_start..old_start + old_len, new_start);
        self.values[new_start + old_len] = item.1;

        self.offsets[k] = new_start;
        self.lens[k] = old_len + 1;
        self.caps[k] = new_cap;
    }

    pub(super) fn replace_list(&mut self, k: usize, items: &[(usize, f64)]) {
        let new_len = items.len();
        if new_len <= self.caps[k] {
            let start = self.offsets[k];
            for (offset, &(idx, val)) in items.iter().enumerate() {
                self.indices[start + offset] = idx as u32;
                self.values[start + offset] = val;
            }
            self.lens[k] = new_len;
        } else {
            let new_cap = new_len.next_power_of_two().max(4);
            let new_start = self.indices.len();
            self.indices.reserve(new_cap);
            self.values.reserve(new_cap);
            for &(idx, val) in items {
                self.indices.push(idx as u32);
                self.values.push(val);
            }
            self.indices.resize(new_start + new_cap, 0);
            self.values.resize(new_start + new_cap, 0.0);
            self.offsets[k] = new_start;
            self.lens[k] = new_len;
            self.caps[k] = new_cap;
        }
    }
}

pub(super) fn build_u_pair_flat(
    u_rows: &mut SparseLists,
    u_cols: &mut SparseLists,
    u_raw: (&[usize], &[usize], &[f64]),
    col_inv: &[usize],
    scratch: (&mut Vec<usize>, &mut Vec<usize>),
) -> usize {
    let (u_raw_starts, u_raw_cols, u_raw_vals) = u_raw;
    let (row_counts, col_counts) = scratch;
    let dim = u_raw_starts.len().saturating_sub(1);
    row_counts.clear();
    row_counts.resize(dim, 0);
    col_counts.clear();
    col_counts.resize(dim, 0);
    let mut u_nnz = 0usize;
    for r_id in 0..dim {
        let (s, e) = (u_raw_starts[r_id], u_raw_starts[r_id + 1]);
        row_counts[r_id] = e - s;
        u_nnz += e - s;
        for &orig_c in &u_raw_cols[s..e] {
            col_counts[col_inv[orig_c]] += 1;
        }
    }
    u_rows.reset_with_counts(row_counts);
    u_cols.reset_with_counts(col_counts);
    for r_id in 0..dim {
        for pos in u_raw_starts[r_id]..u_raw_starts[r_id + 1] {
            let (c_id, val) = (col_inv[u_raw_cols[pos]], u_raw_vals[pos]);
            u_rows.push(r_id, (c_id, val));
            u_cols.push(c_id, (r_id, val));
        }
    }
    u_nnz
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
        for &k_u32 in &self.core.active.l_cols[start_idx..] {
            let k = k_u32 as usize;
            let wk = self.scratch.work[k];
            if wk == 0.0 {
                continue;
            }
            active_sig |= 1u128 << (k & 127);
            for idx in self.core.l.col_starts[k]..self.core.l.col_starts[k + 1] {
                let r = self.core.l.col_rows[idx];
                self.scratch.work[r] -= self.core.l.col_vals[idx] * wk;
                active_sig |= 1u128 << (r & 127);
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
            let (cols, vals) = self.core.u.rows.slices(cur);
            for (&c, &val) in cols.iter().zip(vals.iter()) {
                self.scratch.work[c as usize] -= val * zk;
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
            if self.adaptive.core.u_moved_mark[cur] != moved_stamp {
                self.apply_u_col_dense(cur);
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
                if self.adaptive.core.u_moved_mark[cur] != moved_stamp {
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
            self.record_ftran_density(col_entries.len(), 0, true, false);
            self.record_ftran_density(rho_indices.len(), 0, false, false);
            return 0;
        }

        self.solve_l_and_ft_joint(min_k, rhs_sig);
        self.extract_last_spike_from_work();
        self.solve_u_joint_backward();

        let mut tau_nnz = 0usize;
        for k in 0..m {
            let (v1, v2) = (self.scratch.work[k], self.scratch.work2[k]);
            if v1 != 0.0 {
                self.scratch.work[k] = 0.0;
                if v1.abs() > DROP_TOL {
                    alpha_out.push(self.core.perm.col_perm[k], v1);
                    tau_at_alpha.push(if v2.abs() > DROP_TOL { v2 } else { 0.0 });
                }
            }
            if v2 != 0.0 {
                self.scratch.work2[k] = 0.0;
                if v2.abs() > DROP_TOL {
                    tau_nnz += 1;
                }
            }
        }

        self.record_ftran_density(col_entries.len(), alpha_out.len(), true, false);
        self.record_ftran_density(rho_indices.len(), tau_nnz, false, false);
        tau_nnz
    }

    fn solve_l_and_ft_joint(&mut self, min_k: usize, mut sig_any: u128) {
        let l_start = self
            .core
            .active
            .l_cols
            .partition_point(|&k| (k as usize) < min_k);
        for &k_u32 in &self.core.active.l_cols[l_start..] {
            let k = k_u32 as usize;
            let (w1, w2) = (self.scratch.work[k], self.scratch.work2[k]);
            if w1 == 0.0 && w2 == 0.0 {
                continue;
            }
            sig_any |= 1u128 << (k & 127);
            let (st, en) = (self.core.l.col_starts[k], self.core.l.col_starts[k + 1]);
            for idx in st..en {
                let (r, lv) = (self.core.l.col_rows[idx], self.core.l.col_vals[idx]);
                if w1 != 0.0 {
                    self.scratch.work[r] -= lv * w1;
                }
                if w2 != 0.0 {
                    self.scratch.work2[r] -= lv * w2;
                }
                sig_any |= 1u128 << (r & 127);
            }
        }
        for s in 0..self.core.etas.rows.len() {
            if (sig_any & self.core.etas.sigs[s]) == 0 {
                continue;
            }
            let (mut d1, mut d2) = (0.0_f64, 0.0_f64);
            for pos in self.core.etas.starts[s]..self.core.etas.starts[s + 1] {
                let (c, ev) = (self.core.etas.cols[pos], self.core.etas.vals[pos]);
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
            if self.adaptive.core.u_moved_mark[cur] != moved_stamp {
                self.apply_u_col_joint(cur);
            }
        }
        for &cur_u32 in &self.core.active.u_div_cols {
            let cur = cur_u32 as usize;
            if self.adaptive.core.u_moved_mark[cur] != moved_stamp {
                let d = self.core.u.diag[cur];
                if self.scratch.work[cur] != 0.0 {
                    self.scratch.work[cur] /= d;
                }
                if self.scratch.work2[cur] != 0.0 {
                    self.scratch.work2[cur] /= d;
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
                .map(|p| self.core.etas.vals[p] * self.scratch.work[self.core.etas.cols[p]])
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
        for k in 0..self.core.dim {
            let v = self.scratch.work[k];
            if v != 0.0 {
                self.scratch.work[k] = 0.0;
                if v.abs() > DROP_TOL {
                    out.push(self.core.perm.col_perm[k], v);
                }
            }
        }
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
        if !self.ftran_sparse_l_and_ft(rhs_entries, limit, out, save_spike) {
            self.record_ftran_density(rhs_entries.len(), out.len(), save_spike, false);
            return;
        }
        let u_sparse = self.ftran_sparse_u_stage(limit, out);
        self.record_ftran_density(rhs_entries.len(), out.len(), save_spike, u_sparse);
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
                    self.scratch.work[self.core.l.col_rows[idx]] -= self.core.l.col_vals[idx] * wk;
                }
            }
        }
        for &k in &self.scratch.sinks_buf {
            if self.scratch.work[k] != 0.0 {
                active_sig |= 1u128 << (k & 127);
            }
        }
        self.apply_ft_etas_sparse_ftran(stamp_l, active_sig);
        self.collect_seeds_from_order_and_sinks(false, save_spike);
        true
    }

    fn apply_ft_etas_sparse_ftran(&mut self, stamp_l: u32, mut active_sig: u128) {
        for s in 0..self.core.etas.rows.len() {
            if (active_sig & self.core.etas.sigs[s]) == 0 {
                continue;
            }
            let mut dot = 0.0_f64;
            for pos in self.core.etas.starts[s]..self.core.etas.starts[s + 1] {
                let j = self.core.etas.cols[pos];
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

    fn collect_seeds_from_order_and_sinks(&mut self, exact: bool, save_spike: bool) {
        self.scratch.seeds_buf.clear();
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
            for k in 0..self.core.dim {
                let v = self.scratch.work[k];
                if v != 0.0 {
                    self.scratch.work[k] = 0.0;
                    if v.abs() > DROP_TOL {
                        out.push(self.core.perm.col_perm[k], v);
                    }
                }
            }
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
        self.collect_seeds_from_order_and_sinks(EXACT, false);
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
                let (j, val) = (self.core.etas.cols[pos], self.core.etas.vals[pos]);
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
                        self.scratch.work[self.core.l.row_cols[idx]] -=
                            self.core.l.row_vals[idx] * wk;
                    }
                }
            }
            for k in 0..=max_k {
                let v = self.scratch.work[k];
                if v != 0.0 {
                    self.scratch.work[k] = 0.0;
                    if EXACT || v.abs() > DROP_TOL {
                        out.push(self.core.perm.row_perm[k], v);
                    }
                }
            }
            return false;
        }
        for idx_pos in (0..self.scratch.order.len()).rev() {
            let k = self.scratch.order[idx_pos];
            let wk = self.scratch.work[k];
            if wk != 0.0 {
                for idx in self.core.l.row_starts[k]..self.core.l.row_starts[k + 1] {
                    self.scratch.work[self.core.l.row_cols[idx]] -= self.core.l.row_vals[idx] * wk;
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
    stack: &'a mut Vec<(usize, usize)>,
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

    fn reach_csr(&mut self, start_node: usize, starts: &[usize], targets: &[usize]) -> bool {
        self.mark[start_node] = self.stamp;
        let s0 = starts[start_node];
        if s0 == starts[start_node + 1] {
            self.sinks.push(start_node);
            return self.order.len() + self.sinks.len() <= self.limit;
        }
        self.stack.clear();
        self.stack.push((start_node, s0));
        while let Some((node, edge_pos)) = self.stack.last_mut() {
            let cur = *node;
            if *edge_pos < starts[cur + 1] {
                let next = targets[*edge_pos];
                *edge_pos += 1;
                if self.mark[next] != self.stamp {
                    self.mark[next] = self.stamp;
                    self.work[next] = 0.0;
                    let ns = starts[next];
                    if ns == starts[next + 1] {
                        self.sinks.push(next);
                    } else {
                        self.stack.push((next, ns));
                    }
                    if self.order.len() + self.sinks.len() + self.stack.len() > self.limit {
                        self.stack.clear();
                        return false;
                    }
                }
            } else {
                self.order.push(cur);
                self.stack.pop();
            }
        }
        true
    }

    fn reach_arena(&mut self, start_node: usize, adj: &SparseLists) -> bool {
        self.mark[start_node] = self.stamp;
        if adj.is_list_empty(start_node) {
            self.sinks.push(start_node);
            return self.order.len() + self.sinks.len() <= self.limit;
        }
        self.stack.clear();
        self.stack.push((start_node, 0));
        while let Some((node, edge_pos)) = self.stack.last_mut() {
            let cur = *node;
            let indices = adj.indices_slice(cur);
            if *edge_pos < indices.len() {
                let next = indices[*edge_pos] as usize;
                *edge_pos += 1;
                if self.mark[next] != self.stamp {
                    self.mark[next] = self.stamp;
                    self.work[next] = 0.0;
                    if adj.is_list_empty(next) {
                        self.sinks.push(next);
                    } else {
                        self.stack.push((next, 0));
                    }
                    if self.order.len() + self.sinks.len() + self.stack.len() > self.limit {
                        self.stack.clear();
                        return false;
                    }
                }
            } else {
                self.order.push(cur);
                self.stack.pop();
            }
        }
        true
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
                .map(|p| self.core.etas.vals[p] * self.scratch.work[self.core.etas.cols[p]])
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
            self.record_ftran_density(rhs_entries.len(), out.len(), save_spike, false);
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
                    self.scratch.work[self.core.etas.cols[pos]] -= self.core.etas.vals[pos] * wk;
                }
            }
        }
        for &k_u32 in self.core.active.l_rows.iter().rev() {
            let k = k_u32 as usize;
            let wk = self.scratch.work[k];
            if wk != 0.0 {
                for idx in self.core.l.row_starts[k]..self.core.l.row_starts[k + 1] {
                    self.scratch.work[self.core.l.row_cols[idx]] -= self.core.l.row_vals[idx] * wk;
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
