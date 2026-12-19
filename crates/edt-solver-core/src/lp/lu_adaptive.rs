//! Hall-McKinnon adaptive hyper-sparse linear algebra and bitset-ordered exact sparse FTRAN.
//!
//! Tracks deterministic output-density exponential moving averages (EMAs) per solve channel
//! (`ftran_col`, `ftran_tau`, `ftran_flip`, `btran`) inside [`BasisFactor`] to switch cleanly
//! between sequential dense solves and hyper-sparse traversals without wall-clock branching.

use super::lu::{BasisFactor, DROP_TOL, SparseVec};

mod snapshot;
pub(in crate::lp) use snapshot::AdaptiveSnapshot;

/// Minimum basis dimension `m` before enabling hyper-sparse traversal.
pub(crate) const MIN_HYPERSPARSE_DIM: usize = 384;

/// Input sparsity threshold for FTRAN: require `rhs_len * FTRAN_INPUT_RATIO < m`.
pub(crate) const FTRAN_INPUT_RATIO: usize = 8;

/// Hall-McKinnon output density threshold (`nnz(out) / m`) for FTRAN channels.
pub(crate) const FTRAN_OUTPUT_DENSITY_THRESHOLD: f64 = 0.12;

/// Hall-McKinnon output density threshold (`nnz(out) / m`) for `btran_unit`.
pub(crate) const BTRAN_OUTPUT_DENSITY_THRESHOLD: f64 = 0.10;

const EMA_DECAY: f64 = 0.875;
const EMA_ALPHA: f64 = 0.125;
const DENSE_PROBE_INTERVAL: u32 = 64;

/// Dispatch override used by synthetic calibration and unit tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum AdaptiveMode {
    #[default]
    Auto,
    #[cfg(test)]
    DenseOnly,
    #[cfg(test)]
    SparseOnly,
}

#[derive(Debug, Clone, Copy)]
struct ChannelSpec {
    input_ratio: usize,
    output_thresh: f64,
}

const FTRAN_SPEC: ChannelSpec = ChannelSpec {
    input_ratio: FTRAN_INPUT_RATIO,
    output_thresh: FTRAN_OUTPUT_DENSITY_THRESHOLD,
};

const BTRAN_SPEC: ChannelSpec = ChannelSpec {
    input_ratio: 1,
    output_thresh: BTRAN_OUTPUT_DENSITY_THRESHOLD,
};

/// Per-channel deterministic output-density EMA tracker.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct DensityChannel {
    ema: f64,
    dense_streak: u32,
}

impl DensityChannel {
    #[inline]
    pub(super) fn reset(&mut self) {
        self.ema = 0.0;
        self.dense_streak = 0;
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn ema(&self) -> f64 {
        self.ema
    }

    #[inline]
    fn prefer_hypersparse(
        &self,
        dim: usize,
        rhs_len: usize,
        spec: ChannelSpec,
        mode: AdaptiveMode,
    ) -> bool {
        if dim == 0 {
            return false;
        }
        match mode {
            AdaptiveMode::Auto => {
                dim >= MIN_HYPERSPARSE_DIM
                    && rhs_len.saturating_mul(spec.input_ratio) < dim
                    && self.ema < spec.output_thresh
            }
            #[cfg(test)]
            AdaptiveMode::DenseOnly => false,
            #[cfg(test)]
            AdaptiveMode::SparseOnly => true,
        }
    }

    #[inline]
    fn record_observation(
        &mut self,
        dim: usize,
        rhs_len: usize,
        out_nnz: usize,
        spec: ChannelSpec,
        used_sparse: bool,
    ) {
        if dim < MIN_HYPERSPARSE_DIM || rhs_len.saturating_mul(spec.input_ratio) >= dim {
            return;
        }
        let density = (out_nnz as f64) / (dim as f64);
        self.ema = EMA_DECAY * self.ema + EMA_ALPHA * density;
        if used_sparse {
            self.dense_streak = 0;
        } else {
            self.dense_streak = self.dense_streak.saturating_add(1);
            if self.dense_streak >= DENSE_PROBE_INTERVAL {
                self.dense_streak = 0;
                if density < spec.output_thresh {
                    self.ema = self.ema.min(density);
                }
            }
        }
    }
}

/// Adaptive hyper-sparse state and 2-level bitset scratch buffers owned by [`BasisFactor`].
#[derive(Debug, Clone)]
pub(super) struct AdaptiveState {
    pub(super) ftran_col: DensityChannel,
    pub(super) ftran_tau: DensityChannel,
    pub(super) ftran_flip: DensityChannel,
    pub(super) btran: DensityChannel,
    pub(super) mode: AdaptiveMode,

    // 2-level active bitset for ordered exact sparse FTRAN (kept all-zero between solves).
    pub(super) active_bits: Vec<u64>,
    pub(super) summary_bits: Vec<u64>,

    // Tracks columns moved to the topological tail of `U` by Forrest-Tomlin updates.
    pub(super) u_moved_mark: Vec<u32>,
    pub(super) u_moved_stamp: u32,
    pub(super) u_moved_order: Vec<usize>,
}

impl AdaptiveState {
    pub(super) fn new(dim: usize) -> Self {
        let num_words = dim.div_ceil(64);
        let num_summary = num_words.div_ceil(64);
        Self {
            ftran_col: DensityChannel::default(),
            ftran_tau: DensityChannel::default(),
            ftran_flip: DensityChannel::default(),
            btran: DensityChannel::default(),
            mode: AdaptiveMode::Auto,
            active_bits: vec![0; num_words],
            summary_bits: vec![0; num_summary],
            u_moved_mark: vec![0; dim],
            u_moved_stamp: 1,
            u_moved_order: Vec::with_capacity(64),
        }
    }

    pub(super) fn reset_for_dim(&mut self, dim: usize) {
        self.ftran_col.reset();
        self.ftran_tau.reset();
        self.ftran_flip.reset();
        self.btran.reset();

        let num_words = dim.div_ceil(64);
        let num_summary = num_words.div_ceil(64);
        if self.active_bits.len() != num_words {
            self.active_bits.resize(num_words, 0);
        }
        if self.summary_bits.len() != num_summary {
            self.summary_bits.resize(num_summary, 0);
        }

        if self.u_moved_mark.len() == dim {
            self.u_moved_stamp = self.u_moved_stamp.wrapping_add(1);
            if self.u_moved_stamp == 0 {
                self.u_moved_mark.fill(0);
                self.u_moved_stamp = 1;
            }
        } else {
            self.u_moved_mark.resize(dim, 0);
            self.u_moved_mark.fill(0);
            self.u_moved_stamp = 1;
        }
        self.u_moved_order.clear();
    }

    #[inline]
    pub(super) fn mark_u_moved(&mut self, k: usize) {
        if self.u_moved_mark[k] == self.u_moved_stamp {
            if let Some(pos) = self.u_moved_order.iter().position(|&x| x == k) {
                self.u_moved_order.remove(pos);
            }
        } else {
            self.u_moved_mark[k] = self.u_moved_stamp;
        }
        self.u_moved_order.push(k);
    }

    #[inline]
    fn set_active(&mut self, k: usize) {
        let w = k >> 6;
        self.active_bits[w] |= 1u64 << (k & 63);
        self.summary_bits[w >> 6] |= 1u64 << (w & 63);
    }
}

impl BasisFactor {
    /// Returns whether bound-flip FTRAN should use ordered hyper-sparse traversal
    /// instead of direct dense `ftran_dense`.
    #[inline]
    #[must_use]
    pub(crate) fn prefer_hypersparse_flip(&self, rhs_len: usize) -> bool {
        self.adaptive.ftran_flip.prefer_hypersparse(
            self.dim,
            rhs_len,
            FTRAN_SPEC,
            self.adaptive.mode,
        )
    }

    /// Updates the bound-flip output density EMA after a direct dense `ftran_dense` solve.
    #[inline]
    pub(crate) fn record_flip_dense_density(&mut self, rhs_len: usize, out_nnz: usize) {
        self.adaptive
            .ftran_flip
            .record_observation(self.dim, rhs_len, out_nnz, FTRAN_SPEC, false);
    }

    #[inline]
    pub(super) fn should_use_sparse_ftran(&self, rhs_len: usize, save_spike: bool) -> bool {
        let ch = if save_spike {
            &self.adaptive.ftran_col
        } else {
            &self.adaptive.ftran_tau
        };
        ch.prefer_hypersparse(self.dim, rhs_len, FTRAN_SPEC, self.adaptive.mode)
    }

    #[inline]
    pub(super) fn record_ftran_density(
        &mut self,
        rhs_len: usize,
        out_nnz: usize,
        save_spike: bool,
        used_sparse: bool,
    ) {
        let ch = if save_spike {
            &mut self.adaptive.ftran_col
        } else {
            &mut self.adaptive.ftran_tau
        };
        ch.record_observation(self.dim, rhs_len, out_nnz, FTRAN_SPEC, used_sparse);
    }

    #[inline]
    pub(super) fn should_use_sparse_btran(&self) -> bool {
        self.adaptive
            .btran
            .prefer_hypersparse(self.dim, 1, BTRAN_SPEC, self.adaptive.mode)
    }

    #[inline]
    pub(super) fn record_btran_density(&mut self, out_nnz: usize, used_sparse: bool) {
        self.adaptive
            .btran
            .record_observation(self.dim, 1, out_nnz, BTRAN_SPEC, used_sparse);
    }

    /// Direct zero-copy dense FTRAN for sparse RHS, scattering directly into `self.work`,
    /// starting `L` at `min_k`, and unpermuting directly into `out`.
    pub(super) fn ftran_sparse_via_dense(
        &mut self,
        rhs_entries: &[(usize, f64)],
        out: &mut SparseVec,
        save_spike: bool,
    ) {
        let m = self.dim;
        let mut min_k = m;
        for &(r, v) in rhs_entries {
            if v != 0.0 {
                let k = self.row_inv[r];
                self.work[k] += v;
                if k < min_k {
                    min_k = k;
                }
            }
        }
        if min_k == m {
            if save_spike {
                self.last_spike.clear();
            }
            return;
        }

        let mut active_sig = 0u128;
        for k in min_k..m {
            let wk = self.work[k];
            if wk == 0.0 {
                continue;
            }
            active_sig |= 1u128 << (k & 127);
            for idx in self.l_col_starts[k]..self.l_col_starts[k + 1] {
                self.work[self.l_col_rows[idx]] -= self.l_col_vals[idx] * wk;
            }
        }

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
            self.last_spike.clear();
            for k in 0..m {
                let v = self.work[k];
                if v.abs() > DROP_TOL {
                    self.last_spike.push((k, v));
                }
            }
        }

        self.solve_u_dense_backward();

        for k in 0..m {
            let v = self.work[k];
            if v != 0.0 {
                self.work[k] = 0.0;
                if v.abs() > DROP_TOL {
                    out.push(self.col_perm[k], v);
                }
            }
        }
    }

    /// Direct zero-copy dense BTRAN for unit vector `e_{basis_pos}`, starting `U^T`
    /// at `col_inv[basis_pos]` and sweeping `L^T` downward from `max_k`.
    pub(super) fn btran_unit_via_dense_inner<const EXACT: bool>(
        &mut self,
        basis_pos: usize,
        out: &mut SparseVec,
    ) {
        let m = self.dim;
        if m == 0 {
            return;
        }

        let k0 = self.col_inv[basis_pos];
        self.work[k0] = 1.0;
        let mut max_k = k0;

        let moved_stamp = self.adaptive.u_moved_stamp;
        let tail_start = if self.adaptive.u_moved_mark[k0] == moved_stamp {
            self.adaptive
                .u_moved_order
                .iter()
                .position(|&x| x == k0)
                .unwrap_or(0)
        } else {
            let moved_mark = &self.adaptive.u_moved_mark;
            for cur in k0..m {
                let wk = self.work[cur];
                if wk != 0.0 && moved_mark[cur] != moved_stamp {
                    max_k = max_k.max(cur);
                    let zk = wk / self.u_diag[cur];
                    self.work[cur] = zk;
                    for &(c, val) in self.u_rows.slice(cur) {
                        self.work[c] -= val * zk;
                        max_k = max_k.max(c);
                    }
                }
            }
            0
        };
        for idx in tail_start..self.adaptive.u_moved_order.len() {
            let cur = self.adaptive.u_moved_order[idx];
            let wk = self.work[cur];
            if wk != 0.0 {
                max_k = max_k.max(cur);
                let zk = wk / self.u_diag[cur];
                self.work[cur] = zk;
                for &(c, val) in self.u_rows.slice(cur) {
                    self.work[c] -= val * zk;
                    max_k = max_k.max(c);
                }
            }
        }

        for s in (0..self.ft_eta_rows.len()).rev() {
            let wk = self.work[self.ft_eta_rows[s]];
            if wk == 0.0 {
                continue;
            }
            for pos in self.ft_eta_starts[s]..self.ft_eta_starts[s + 1] {
                let j = self.ft_eta_cols[pos];
                self.work[j] -= self.ft_eta_vals[pos] * wk;
                max_k = max_k.max(j);
            }
        }

        for k in (0..=max_k).rev() {
            let wk = self.work[k];
            if wk == 0.0 {
                continue;
            }
            for idx in self.l_row_starts[k]..self.l_row_starts[k + 1] {
                self.work[self.l_row_cols[idx]] -= self.l_row_vals[idx] * wk;
            }
        }

        for k in 0..=max_k {
            let v = self.work[k];
            if v != 0.0 {
                self.work[k] = 0.0;
                if EXACT || v.abs() > DROP_TOL {
                    out.push(self.row_perm[k], v);
                }
            }
        }
    }

    /// Exact bitset-ordered hyper-sparse FTRAN for bound-flip RHS vectors.
    ///
    /// Executes every floating-point operation in the exact same order as `ftran_dense`
    /// with zero `DROP_TOL` truncation (matching `ftran_dense` bit-for-bit) while touching
    /// only active words and NEVER clobbering `self.last_spike`.
    pub fn ftran_flip_ordered_sparse(&mut self, rhs_entries: &[(usize, f64)], out: &mut SparseVec) {
        out.clear();
        let m = self.dim;
        if m == 0 || rhs_entries.is_empty() {
            return;
        }

        let mut any_nz = false;
        for &(r, v) in rhs_entries {
            if v != 0.0 {
                let k = self.row_inv[r];
                self.work[k] += v;
                self.adaptive.set_active(k);
                any_nz = true;
            }
        }
        if !any_nz {
            return;
        }

        let active_sig = self.ordered_l_solve();
        self.ordered_ft_etas(active_sig);
        self.ordered_u_solve();
        self.ordered_gather_and_clear(out);

        self.adaptive.ftran_flip.record_observation(
            m,
            rhs_entries.len(),
            out.len(),
            FTRAN_SPEC,
            true,
        );
    }

    fn ordered_l_solve(&mut self) -> u128 {
        let mut active_sig = 0u128;
        let num_summary = self.adaptive.summary_bits.len();
        for sw in 0..num_summary {
            let mut cur_sb = 0u32;
            loop {
                let s_rem = self.adaptive.summary_bits[sw] & (u64::MAX << cur_sb);
                if s_rem == 0 {
                    break;
                }
                let sb = s_rem.trailing_zeros();
                let w = (sw << 6) | (sb as usize);

                let mut cur_b = 0u32;
                loop {
                    let b_rem = self.adaptive.active_bits[w] & (u64::MAX << cur_b);
                    if b_rem == 0 {
                        break;
                    }
                    let b = b_rem.trailing_zeros();
                    let k = (w << 6) | (b as usize);
                    let wk = self.work[k];
                    if wk != 0.0 {
                        active_sig |= 1u128 << (k & 127);
                        for idx in self.l_col_starts[k]..self.l_col_starts[k + 1] {
                            let r = self.l_col_rows[idx];
                            self.work[r] -= self.l_col_vals[idx] * wk;
                            self.adaptive.set_active(r);
                        }
                    }
                    cur_b = b + 1;
                    if cur_b >= 64 {
                        break;
                    }
                }

                cur_sb = sb + 1;
                if cur_sb >= 64 {
                    break;
                }
            }
        }
        active_sig
    }

    fn ordered_ft_etas(&mut self, mut active_sig: u128) {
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
                self.adaptive.set_active(row_s);
                active_sig |= 1u128 << (row_s & 127);
            }
        }
    }

    fn ordered_u_solve(&mut self) {
        // 4a. Moved topological tail in reverse order (`u_moved_order`).
        let moved_stamp = self.adaptive.u_moved_stamp;
        for idx in (0..self.adaptive.u_moved_order.len()).rev() {
            let cur = self.adaptive.u_moved_order[idx];
            let wk = self.work[cur];
            if wk != 0.0 {
                let zk = wk / self.u_diag[cur];
                self.work[cur] = zk;
                for &(r, val) in self.u_cols.slice(cur) {
                    self.work[r] -= val * zk;
                    self.adaptive.set_active(r);
                }
            }
        }

        // 4b. Unmoved topological prefix in strictly descending index order.
        let num_summary = self.adaptive.summary_bits.len();
        for sw in (0..num_summary).rev() {
            let mut cur_sb = 64u32;
            while cur_sb > 0 {
                let s_mask = if cur_sb == 64 {
                    u64::MAX
                } else {
                    (1u64 << cur_sb) - 1
                };
                let s_rem = self.adaptive.summary_bits[sw] & s_mask;
                if s_rem == 0 {
                    break;
                }
                let sb = s_rem.ilog2();
                let w = (sw << 6) | (sb as usize);

                let mut cur_b = 64u32;
                while cur_b > 0 {
                    let b_mask = if cur_b == 64 {
                        u64::MAX
                    } else {
                        (1u64 << cur_b) - 1
                    };
                    let b_rem = self.adaptive.active_bits[w] & b_mask;
                    if b_rem == 0 {
                        break;
                    }
                    let b = b_rem.ilog2();
                    let k = (w << 6) | (b as usize);
                    if self.adaptive.u_moved_mark[k] != moved_stamp {
                        let wk = self.work[k];
                        if wk != 0.0 {
                            let zk = wk / self.u_diag[k];
                            self.work[k] = zk;
                            for &(r, val) in self.u_cols.slice(k) {
                                self.work[r] -= val * zk;
                                self.adaptive.set_active(r);
                            }
                        }
                    }
                    cur_b = b;
                }

                cur_sb = sb;
            }
        }
    }

    fn ordered_gather_and_clear(&mut self, out: &mut SparseVec) {
        let num_summary = self.adaptive.summary_bits.len();
        for sw in 0..num_summary {
            let mut s_word = self.adaptive.summary_bits[sw];
            if s_word == 0 {
                continue;
            }
            self.adaptive.summary_bits[sw] = 0;
            while s_word != 0 {
                let sb = s_word.trailing_zeros();
                s_word &= s_word - 1;
                let w = (sw << 6) | (sb as usize);
                let mut word = self.adaptive.active_bits[w];
                self.adaptive.active_bits[w] = 0;
                while word != 0 {
                    let b = word.trailing_zeros();
                    word &= word - 1;
                    let k = (w << 6) | (b as usize);
                    let v = self.work[k];
                    self.work[k] = 0.0;
                    if v != 0.0 {
                        out.push(self.col_perm[k], v);
                    }
                }
            }
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn adaptive_emas(&self) -> (f64, f64, f64, f64) {
        (
            self.adaptive.ftran_col.ema(),
            self.adaptive.ftran_tau.ema(),
            self.adaptive.ftran_flip.ema(),
            self.adaptive.btran.ema(),
        )
    }

    #[cfg(test)]
    pub(crate) fn set_adaptive_mode(&mut self, mode: AdaptiveMode) {
        self.adaptive.mode = mode;
    }
}
