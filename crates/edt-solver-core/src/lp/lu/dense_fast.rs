use super::{BasisFactor, DROP_TOL, SparseVec};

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
        let m = self.dim;
        self.l_active_cols.clear();
        self.l_active_rows.clear();
        self.u_active_cols.clear();
        self.u_div_only_cols.clear();
        self.u_active_rows.clear();
        self.u_div_only_rows.clear();

        for k in 0..m {
            let k_u32 = k as u32;
            if self.l_col_starts[k] < self.l_col_starts[k + 1] {
                self.l_active_cols.push(k_u32);
            }
            if self.l_row_starts[k] < self.l_row_starts[k + 1] {
                self.l_active_rows.push(k_u32);
            }
            let unit_diag = self.u_diag[k].to_bits() == 1.0_f64.to_bits();
            if !self.u_cols.is_list_empty(k) {
                self.u_active_cols.push(k_u32);
            } else if !unit_diag {
                self.u_div_only_cols.push(k_u32);
            }
            if !self.u_rows.is_list_empty(k) {
                self.u_active_rows.push(k_u32);
            } else if !unit_diag {
                self.u_div_only_rows.push(k_u32);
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
            .l_active_cols
            .partition_point(|&k| (k as usize) < min_k);
        for &k_u32 in &self.l_active_cols[start_idx..] {
            let k = k_u32 as usize;
            let wk = self.work[k];
            if wk == 0.0 {
                continue;
            }
            active_sig |= 1u128 << (k & 127);
            for idx in self.l_col_starts[k]..self.l_col_starts[k + 1] {
                let r = self.l_col_rows[idx];
                self.work[r] -= self.l_col_vals[idx] * wk;
                active_sig |= 1u128 << (r & 127);
            }
        }
        active_sig
    }

    #[inline]
    pub(super) fn extract_last_spike_from_work(&mut self) {
        let m = self.dim;
        self.last_spike.clear();
        let mut k = 0usize;
        while k + 8 <= m {
            let w = &self.work[k..k + 8];
            if w[0] != 0.0
                || w[1] != 0.0
                || w[2] != 0.0
                || w[3] != 0.0
                || w[4] != 0.0
                || w[5] != 0.0
                || w[6] != 0.0
                || w[7] != 0.0
            {
                for (off, &v) in w.iter().enumerate() {
                    if v.abs() > DROP_TOL {
                        self.last_spike.push((k + off, v));
                    }
                }
            }
            k += 8;
        }
        for (idx, &v) in self.work[k..m].iter().enumerate() {
            if v.abs() > DROP_TOL {
                self.last_spike.push((k + idx, v));
            }
        }
    }

    #[inline]
    pub(super) fn solve_u_dense_backward_active(&mut self) {
        for idx in (0..self.adaptive.u_moved_order.len()).rev() {
            let cur = self.adaptive.u_moved_order[idx];
            let wk = self.work[cur];
            if wk != 0.0 {
                let zk = wk / self.u_diag[cur];
                self.work[cur] = zk;
                let (rows, vals) = self.u_cols.slices(cur);
                for (&r, &val) in rows.iter().zip(vals.iter()) {
                    self.work[r as usize] -= val * zk;
                }
            }
        }
        let moved_stamp = self.adaptive.u_moved_stamp;
        let moved_mark = &self.adaptive.u_moved_mark;
        for &cur_u32 in self.u_active_cols.iter().rev() {
            let cur = cur_u32 as usize;
            let wk = self.work[cur];
            if wk != 0.0 && moved_mark[cur] != moved_stamp {
                let zk = wk / self.u_diag[cur];
                self.work[cur] = zk;
                let (rows, vals) = self.u_cols.slices(cur);
                for (&r, &val) in rows.iter().zip(vals.iter()) {
                    self.work[r as usize] -= val * zk;
                }
            }
        }
        for &cur_u32 in &self.u_div_only_cols {
            let cur = cur_u32 as usize;
            let wk = self.work[cur];
            if wk != 0.0 && moved_mark[cur] != moved_stamp {
                self.work[cur] = wk / self.u_diag[cur];
            }
        }
    }

    #[inline]
    pub(super) fn solve_ut_dense_forward_active(&mut self) {
        if self.update_count > 0 {
            let m = self.dim;
            let moved_stamp = self.adaptive.u_moved_stamp;
            let moved_mark = &self.adaptive.u_moved_mark;
            for cur in 0..m {
                let wk = self.work[cur];
                if wk != 0.0 && moved_mark[cur] != moved_stamp {
                    let zk = wk / self.u_diag[cur];
                    self.work[cur] = zk;
                    let (cols, vals) = self.u_rows.slices(cur);
                    for (&c, &val) in cols.iter().zip(vals.iter()) {
                        self.work[c as usize] -= val * zk;
                    }
                }
            }
            for idx in 0..self.adaptive.u_moved_order.len() {
                let cur = self.adaptive.u_moved_order[idx];
                let wk = self.work[cur];
                if wk != 0.0 {
                    let zk = wk / self.u_diag[cur];
                    self.work[cur] = zk;
                    let (cols, vals) = self.u_rows.slices(cur);
                    for (&c, &val) in cols.iter().zip(vals.iter()) {
                        self.work[c as usize] -= val * zk;
                    }
                }
            }
            return;
        }
        for &cur_u32 in &self.u_active_rows {
            let cur = cur_u32 as usize;
            let wk = self.work[cur];
            if wk != 0.0 {
                let zk = wk / self.u_diag[cur];
                self.work[cur] = zk;
                let (cols, vals) = self.u_rows.slices(cur);
                for (&c, &val) in cols.iter().zip(vals.iter()) {
                    self.work[c as usize] -= val * zk;
                }
            }
        }
        for &cur_u32 in &self.u_div_only_rows {
            let cur = cur_u32 as usize;
            let wk = self.work[cur];
            if wk != 0.0 {
                self.work[cur] = wk / self.u_diag[cur];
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
        let m = self.dim;
        if m == 0 {
            self.last_spike.clear();
            return 0;
        }
        if self.work2.len() != m {
            self.work2.resize(m, 0.0);
        }

        let mut min_k = m;
        let mut rhs_sig = 0u128;
        for &(r, v) in col_entries {
            if v != 0.0 {
                let k = self.row_inv[r];
                self.work[k] += v;
                min_k = min_k.min(k);
                rhs_sig |= 1u128 << (k & 127);
            }
        }
        for (&r, &v) in rho_indices.iter().zip(rho_vals.iter()) {
            if v != 0.0 {
                let k = self.row_inv[r];
                self.work2[k] += v;
                min_k = min_k.min(k);
                rhs_sig |= 1u128 << (k & 127);
            }
        }
        if min_k == m {
            self.last_spike.clear();
            self.record_ftran_density(col_entries.len(), 0, true, false);
            self.record_ftran_density(rho_indices.len(), 0, false, false);
            return 0;
        }

        self.solve_l_and_ft_joint(min_k, rhs_sig);
        self.extract_last_spike_from_work();
        self.solve_u_joint_backward();

        let mut tau_nnz = 0usize;
        for k in 0..m {
            let v1 = self.work[k];
            let v2 = self.work2[k];
            if v1 != 0.0 {
                self.work[k] = 0.0;
                if v1.abs() > DROP_TOL {
                    alpha_out.push(self.col_perm[k], v1);
                    tau_at_alpha.push(if v2.abs() > DROP_TOL { v2 } else { 0.0 });
                }
            }
            if v2 != 0.0 {
                self.work2[k] = 0.0;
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
            .l_active_cols
            .partition_point(|&k| (k as usize) < min_k);
        for &k_u32 in &self.l_active_cols[l_start..] {
            let k = k_u32 as usize;
            let w1 = self.work[k];
            let w2 = self.work2[k];
            if w1 == 0.0 && w2 == 0.0 {
                continue;
            }
            sig_any |= 1u128 << (k & 127);
            let st = self.l_col_starts[k];
            let en = self.l_col_starts[k + 1];
            if w1 != 0.0 && w2 != 0.0 {
                for idx in st..en {
                    let r = self.l_col_rows[idx];
                    let lv = self.l_col_vals[idx];
                    self.work[r] -= lv * w1;
                    self.work2[r] -= lv * w2;
                    sig_any |= 1u128 << (r & 127);
                }
            } else if w1 != 0.0 {
                for idx in st..en {
                    let r = self.l_col_rows[idx];
                    self.work[r] -= self.l_col_vals[idx] * w1;
                    sig_any |= 1u128 << (r & 127);
                }
            } else {
                for idx in st..en {
                    let r = self.l_col_rows[idx];
                    self.work2[r] -= self.l_col_vals[idx] * w2;
                    sig_any |= 1u128 << (r & 127);
                }
            }
        }
        for s in 0..self.ft_eta_rows.len() {
            if (sig_any & self.ft_eta_sigs[s]) == 0 {
                continue;
            }
            let mut d1 = 0.0_f64;
            let mut d2 = 0.0_f64;
            for pos in self.ft_eta_starts[s]..self.ft_eta_starts[s + 1] {
                let c = self.ft_eta_cols[pos];
                let ev = self.ft_eta_vals[pos];
                d1 += ev * self.work[c];
                d2 += ev * self.work2[c];
            }
            let row_s = self.ft_eta_rows[s];
            if d1 != 0.0 {
                self.work[row_s] -= d1;
                sig_any |= 1u128 << (row_s & 127);
            }
            if d2 != 0.0 {
                self.work2[row_s] -= d2;
                sig_any |= 1u128 << (row_s & 127);
            }
        }
    }

    fn apply_u_col_joint(&mut self, cur: usize) {
        let w1 = self.work[cur];
        let w2 = self.work2[cur];
        if w1 == 0.0 && w2 == 0.0 {
            return;
        }
        let d = self.u_diag[cur];
        let (rows, vals) = self.u_cols.slices(cur);
        if w1 != 0.0 && w2 != 0.0 {
            let z1 = w1 / d;
            let z2 = w2 / d;
            self.work[cur] = z1;
            self.work2[cur] = z2;
            for (&r, &val) in rows.iter().zip(vals.iter()) {
                let ru = r as usize;
                self.work[ru] -= val * z1;
                self.work2[ru] -= val * z2;
            }
        } else if w1 != 0.0 {
            let z1 = w1 / d;
            self.work[cur] = z1;
            for (&r, &val) in rows.iter().zip(vals.iter()) {
                self.work[r as usize] -= val * z1;
            }
        } else {
            let z2 = w2 / d;
            self.work2[cur] = z2;
            for (&r, &val) in rows.iter().zip(vals.iter()) {
                self.work2[r as usize] -= val * z2;
            }
        }
    }

    fn solve_u_joint_backward(&mut self) {
        for idx in (0..self.adaptive.u_moved_order.len()).rev() {
            let cur = self.adaptive.u_moved_order[idx];
            self.apply_u_col_joint(cur);
        }
        let moved_stamp = self.adaptive.u_moved_stamp;
        for idx in (0..self.u_active_cols.len()).rev() {
            let cur = self.u_active_cols[idx] as usize;
            if self.adaptive.u_moved_mark[cur] != moved_stamp {
                self.apply_u_col_joint(cur);
            }
        }
        let moved_mark = &self.adaptive.u_moved_mark;
        for &cur_u32 in &self.u_div_only_cols {
            let cur = cur_u32 as usize;
            if moved_mark[cur] != moved_stamp {
                let w1 = self.work[cur];
                let w2 = self.work2[cur];
                if w1 != 0.0 || w2 != 0.0 {
                    let d = self.u_diag[cur];
                    if w1 != 0.0 {
                        self.work[cur] = w1 / d;
                    }
                    if w2 != 0.0 {
                        self.work2[cur] = w2 / d;
                    }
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
        for s in 0..self.ft_eta_rows.len() {
            if (active_sig & self.ft_eta_sigs[s]) == 0 {
                continue;
            }
            let mut dot = 0.0_f64;
            for pos in self.ft_eta_starts[s]..self.ft_eta_starts[s + 1] {
                dot += self.ft_eta_vals[pos] * self.work[self.ft_eta_cols[pos]];
            }
            if dot != 0.0 {
                let row_s = self.ft_eta_rows[s];
                self.work[row_s] -= dot;
                active_sig |= 1u128 << (row_s & 127);
            }
        }
        if save_spike {
            self.extract_last_spike_from_work();
        }
        self.solve_u_dense_backward_active();
        for k in 0..self.dim {
            let v = self.work[k];
            if v != 0.0 {
                self.work[k] = 0.0;
                if v.abs() > DROP_TOL {
                    out.push(self.col_perm[k], v);
                }
            }
        }
    }
}
