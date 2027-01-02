//! Hall-McKinnon adaptive hyper-sparse linear algebra, compact probe snapshots,
//! and bitset-ordered exact sparse FTRAN.

use std::mem::size_of_val;

use super::lu::{BasisFactor, SparseVec};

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FtranChannel {
    Col,
    Tau,
}

impl FtranChannel {
    #[inline]
    pub(super) const fn from_save_spike(save_spike: bool) -> Self {
        if save_spike { Self::Col } else { Self::Tau }
    }
}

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

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct DensityChannel {
    ema: f64,
    dense_streak: u32,
}

impl DensityChannel {
    #[inline]
    fn reset(&mut self) {
        self.ema = 0.0;
        self.dense_streak = 0;
    }

    #[cfg(test)]
    #[inline]
    fn ema(&self) -> f64 {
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

/// Persistent portion of [`AdaptiveState`] shared verbatim with [`AdaptiveSnapshot`].
#[derive(Debug, Clone)]
pub(super) struct AdaptiveCore {
    pub(super) ftran_col: DensityChannel,
    pub(super) ftran_tau: DensityChannel,
    pub(super) ftran_flip: DensityChannel,
    pub(super) btran: DensityChannel,
    pub(super) mode: AdaptiveMode,
    pub(super) u_moved_mark: Vec<u32>,
    pub(super) u_moved_stamp: u32,
    pub(super) u_moved_order: Vec<usize>,
}

impl AdaptiveCore {
    #[inline]
    pub(super) fn payload_bytes(&self) -> usize {
        size_of_val(self.u_moved_mark.as_slice()) + size_of_val(self.u_moved_order.as_slice())
    }
}

/// Compact snapshot of persistent adaptive state (excludes transient zeroed bitset scratch).
#[derive(Debug, Clone)]
pub(in crate::lp) struct AdaptiveSnapshot(AdaptiveCore);

impl AdaptiveSnapshot {
    #[inline]
    pub(in crate::lp) fn payload_bytes(&self) -> usize {
        self.0.payload_bytes()
    }
}

/// Adaptive hyper-sparse state and 2-level bitset scratch buffers owned by [`BasisFactor`].
#[derive(Debug, Clone)]
pub(super) struct AdaptiveState {
    pub(super) core: AdaptiveCore,
    pub(super) active_bits: Vec<u64>,
    pub(super) summary_bits: Vec<u64>,
}

impl AdaptiveState {
    pub(super) fn new(dim: usize) -> Self {
        let num_words = dim.div_ceil(64);
        Self {
            core: AdaptiveCore {
                ftran_col: DensityChannel::default(),
                ftran_tau: DensityChannel::default(),
                ftran_flip: DensityChannel::default(),
                btran: DensityChannel::default(),
                mode: AdaptiveMode::Auto,
                u_moved_mark: vec![0; dim],
                u_moved_stamp: 1,
                u_moved_order: Vec::with_capacity(64),
            },
            active_bits: vec![0; num_words],
            summary_bits: vec![0; num_words.div_ceil(64)],
        }
    }

    pub(super) fn reset_for_dim(&mut self, dim: usize) {
        self.core.ftran_col.reset();
        self.core.ftran_tau.reset();
        self.core.ftran_flip.reset();
        self.core.btran.reset();
        self.resize_bitsets(dim, false);

        if self.core.u_moved_mark.len() == dim {
            self.core.u_moved_stamp = self.core.u_moved_stamp.wrapping_add(1);
            if self.core.u_moved_stamp == 0 {
                self.core.u_moved_mark.fill(0);
                self.core.u_moved_stamp = 1;
            }
        } else {
            self.core.u_moved_mark.resize(dim, 0);
            self.core.u_moved_mark.fill(0);
            self.core.u_moved_stamp = 1;
        }
        self.core.u_moved_order.clear();
    }

    fn resize_bitsets(&mut self, dim: usize, zero_on_resize: bool) {
        let num_words = dim.div_ceil(64);
        let num_summary = num_words.div_ceil(64);
        if self.active_bits.len() != num_words {
            self.active_bits.resize(num_words, 0);
            if zero_on_resize {
                self.active_bits.fill(0);
            }
        }
        if self.summary_bits.len() != num_summary {
            self.summary_bits.resize(num_summary, 0);
            if zero_on_resize {
                self.summary_bits.fill(0);
            }
        }
    }

    #[inline]
    pub(super) fn mark_u_moved(&mut self, k: usize) {
        if self.core.u_moved_mark[k] == self.core.u_moved_stamp {
            if let Some(pos) = self.core.u_moved_order.iter().position(|&x| x == k) {
                self.core.u_moved_order.remove(pos);
            }
        } else {
            self.core.u_moved_mark[k] = self.core.u_moved_stamp;
        }
        self.core.u_moved_order.push(k);
    }

    #[inline]
    fn set_active(&mut self, k: usize) {
        let w = k >> 6;
        self.active_bits[w] |= 1u64 << (k & 63);
        self.summary_bits[w >> 6] |= 1u64 << (w & 63);
    }

    #[inline]
    pub(in crate::lp) fn snapshot_bytes(&self) -> usize {
        self.core.payload_bytes()
    }

    #[inline]
    pub(in crate::lp) fn capture_snapshot(&self) -> AdaptiveSnapshot {
        AdaptiveSnapshot(self.core.clone())
    }

    pub(in crate::lp) fn restore_snapshot(&mut self, snap: &AdaptiveSnapshot, dim: usize) {
        self.core.ftran_col = snap.0.ftran_col;
        self.core.ftran_tau = snap.0.ftran_tau;
        self.core.ftran_flip = snap.0.ftran_flip;
        self.core.btran = snap.0.btran;
        self.core.mode = snap.0.mode;
        self.resize_bitsets(dim, true);
        self.core.u_moved_mark.clone_from(&snap.0.u_moved_mark);
        self.core.u_moved_stamp = snap.0.u_moved_stamp;
        self.core.u_moved_order.clone_from(&snap.0.u_moved_order);
    }
}

impl BasisFactor {
    #[inline]
    #[must_use]
    pub(crate) fn prefer_hypersparse_flip(&self, rhs_len: usize) -> bool {
        self.adaptive.core.ftran_flip.prefer_hypersparse(
            self.core.dim,
            rhs_len,
            FTRAN_SPEC,
            self.adaptive.core.mode,
        )
    }

    #[inline]
    pub(crate) fn record_flip_dense_density(&mut self, rhs_len: usize, out_nnz: usize) {
        self.adaptive.core.ftran_flip.record_observation(
            self.core.dim,
            rhs_len,
            out_nnz,
            FTRAN_SPEC,
            false,
        );
    }

    #[inline]
    pub(super) fn should_use_sparse_ftran(&self, rhs_len: usize, save_spike: bool) -> bool {
        let ch = if save_spike {
            &self.adaptive.core.ftran_col
        } else {
            &self.adaptive.core.ftran_tau
        };
        ch.prefer_hypersparse(self.core.dim, rhs_len, FTRAN_SPEC, self.adaptive.core.mode)
    }

    #[inline]
    pub(super) fn record_ftran_density(
        &mut self,
        rhs_len: usize,
        out_nnz: usize,
        channel: FtranChannel,
        used_sparse: bool,
    ) {
        let ch = match channel {
            FtranChannel::Col => &mut self.adaptive.core.ftran_col,
            FtranChannel::Tau => &mut self.adaptive.core.ftran_tau,
        };
        ch.record_observation(self.core.dim, rhs_len, out_nnz, FTRAN_SPEC, used_sparse);
    }

    #[inline]
    pub(super) fn should_use_sparse_btran(&self) -> bool {
        self.adaptive.core.btran.prefer_hypersparse(
            self.core.dim,
            1,
            BTRAN_SPEC,
            self.adaptive.core.mode,
        )
    }

    #[inline]
    pub(super) fn record_btran_density(&mut self, out_nnz: usize, used_sparse: bool) {
        self.adaptive.core.btran.record_observation(
            self.core.dim,
            1,
            out_nnz,
            BTRAN_SPEC,
            used_sparse,
        );
    }

    pub(super) fn ftran_sparse_via_dense(
        &mut self,
        rhs_entries: &[(usize, f64)],
        out: &mut SparseVec,
        save_spike: bool,
    ) {
        let m = self.core.dim;
        let (mut min_k, mut rhs_sig) = (m, 0u128);
        for &(r, v) in rhs_entries {
            if v != 0.0 {
                let k = self.core.perm.row_inv[r];
                self.scratch.work[k] += v;
                rhs_sig |= 1u128 << (k & 127);
                min_k = min_k.min(k);
            }
        }
        if min_k == m {
            if save_spike {
                self.scratch.last_spike.clear();
            }
            return;
        }
        self.finish_ftran_dense_from_work(min_k, rhs_sig, out, save_spike);
    }

    #[inline]
    fn apply_ut_row_btran(&mut self, cur: usize, k0: usize, d_k0: f64, max_k: &mut usize) {
        let wk = self.scratch.work[cur];
        if wk == 0.0 {
            return;
        }
        *max_k = (*max_k).max(cur);
        let zk = wk / self.core.u.diag[cur];
        self.scratch.work[cur] = zk;
        self.record_ft_eta_entry(cur, k0, d_k0, zk);
        if !self.core.u.rows.is_list_empty(cur) {
            let (cols, vals) = self.core.u.rows.slices(cur);
            for (&c, &val) in cols.iter().zip(vals.iter()) {
                let cu = c as usize;
                self.scratch.work[cu] -= val * zk;
                *max_k = (*max_k).max(cu);
            }
        }
    }

    pub(super) fn btran_unit_via_dense_inner<const EXACT: bool>(
        &mut self,
        basis_pos: usize,
        out: &mut SparseVec,
    ) {
        let m = self.core.dim;
        if m == 0 {
            return;
        }
        let k0 = self.core.perm.col_inv[basis_pos];
        let d_k0 = self.begin_btran_ut_cache(k0);
        self.scratch.work[k0] = 1.0;
        let mut max_k = k0;

        let moved_stamp = self.adaptive.core.u_moved_stamp;
        let tail_start = if self.adaptive.core.u_moved_mark[k0] == moved_stamp {
            self.adaptive
                .core
                .u_moved_order
                .iter()
                .position(|&x| x == k0)
                .unwrap_or(0)
        } else {
            let mut cur = k0;
            while cur + 8 <= m {
                if self.scratch.work[cur..cur + 8].iter().any(|&v| v != 0.0) {
                    for c in cur..cur + 8 {
                        if self.scratch.work[c] != 0.0
                            && self.adaptive.core.u_moved_mark[c] != moved_stamp
                        {
                            self.apply_ut_row_btran(c, k0, d_k0, &mut max_k);
                        }
                    }
                }
                cur += 8;
            }
            for c in cur..m {
                if self.scratch.work[c] != 0.0 && self.adaptive.core.u_moved_mark[c] != moved_stamp
                {
                    self.apply_ut_row_btran(c, k0, d_k0, &mut max_k);
                }
            }
            0
        };
        for idx in tail_start..self.adaptive.core.u_moved_order.len() {
            let cur = self.adaptive.core.u_moved_order[idx];
            self.apply_ut_row_btran(cur, k0, d_k0, &mut max_k);
        }

        for s in (0..self.core.etas.rows.len()).rev() {
            let wk = self.scratch.work[self.core.etas.rows[s]];
            if wk != 0.0 {
                for pos in self.core.etas.starts[s]..self.core.etas.starts[s + 1] {
                    let j = self.core.etas.cols[pos] as usize;
                    self.scratch.work[j] -= self.core.etas.vals[pos] * wk;
                    max_k = max_k.max(j);
                }
            }
        }

        let l_end = self
            .core
            .active
            .l_rows
            .partition_point(|&k| (k as usize) <= max_k);
        for &k_u32 in self.core.active.l_rows[..l_end].iter().rev() {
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
    }

    /// Exact bitset-ordered hyper-sparse FTRAN for bound-flip RHS vectors (bit-identical to `ftran_dense`).
    pub fn ftran_flip_ordered_sparse(&mut self, rhs_entries: &[(usize, f64)], out: &mut SparseVec) {
        out.clear();
        let m = self.core.dim;
        if m == 0 || rhs_entries.is_empty() {
            return;
        }
        let mut any_nz = false;
        for &(r, v) in rhs_entries {
            if v != 0.0 {
                let k = self.core.perm.row_inv[r];
                self.scratch.work[k] += v;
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
        self.adaptive.core.ftran_flip.record_observation(
            m,
            rhs_entries.len(),
            out.len(),
            FTRAN_SPEC,
            true,
        );
    }

    fn ordered_l_solve(&mut self) -> u128 {
        let mut active_sig = 0u128;
        for sw in 0..self.adaptive.summary_bits.len() {
            let mut cur_sb = 0u32;
            while cur_sb < 64 {
                let s_rem = self.adaptive.summary_bits[sw] & (u64::MAX << cur_sb);
                if s_rem == 0 {
                    break;
                }
                let sb = s_rem.trailing_zeros();
                let w = (sw << 6) | (sb as usize);
                let mut cur_b = 0u32;
                while cur_b < 64 {
                    let b_rem = self.adaptive.active_bits[w] & (u64::MAX << cur_b);
                    if b_rem == 0 {
                        break;
                    }
                    let b = b_rem.trailing_zeros();
                    let k = (w << 6) | (b as usize);
                    let wk = self.scratch.work[k];
                    if wk != 0.0 {
                        active_sig |= 1u128 << (k & 127);
                        for idx in self.core.l.col_starts[k]..self.core.l.col_starts[k + 1] {
                            let r = self.core.l.col_rows[idx] as usize;
                            self.scratch.work[r] -= self.core.l.col_vals[idx] * wk;
                            self.adaptive.set_active(r);
                        }
                    }
                    cur_b = b + 1;
                }
                cur_sb = sb + 1;
            }
        }
        active_sig
    }

    fn ordered_ft_etas(&mut self, mut active_sig: u128) {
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
                self.adaptive.set_active(row_s);
                active_sig |= 1u128 << (row_s & 127);
            }
        }
    }

    #[inline]
    fn ordered_u_col(&mut self, k: usize) {
        let wk = self.scratch.work[k];
        if wk != 0.0 {
            let zk = wk / self.core.u.diag[k];
            self.scratch.work[k] = zk;
            let (rows, vals) = self.core.u.cols.slices(k);
            for (&r, &val) in rows.iter().zip(vals.iter()) {
                let ru = r as usize;
                self.scratch.work[ru] -= val * zk;
                self.adaptive.set_active(ru);
            }
        }
    }

    fn ordered_u_solve(&mut self) {
        let moved_stamp = self.adaptive.core.u_moved_stamp;
        for idx in (0..self.adaptive.core.u_moved_order.len()).rev() {
            let cur = self.adaptive.core.u_moved_order[idx];
            self.ordered_u_col(cur);
        }
        for sw in (0..self.adaptive.summary_bits.len()).rev() {
            let mut cur_sb = 64u32;
            while cur_sb > 0 {
                let s_mask = u64::MAX >> (64 - cur_sb);
                let s_rem = self.adaptive.summary_bits[sw] & s_mask;
                if s_rem == 0 {
                    break;
                }
                let sb = s_rem.ilog2();
                let w = (sw << 6) | (sb as usize);
                let mut cur_b = 64u32;
                while cur_b > 0 {
                    let b_mask = u64::MAX >> (64 - cur_b);
                    let b_rem = self.adaptive.active_bits[w] & b_mask;
                    if b_rem == 0 {
                        break;
                    }
                    let b = b_rem.ilog2();
                    let k = (w << 6) | (b as usize);
                    if self.adaptive.core.u_moved_mark[k] != moved_stamp {
                        self.ordered_u_col(k);
                    }
                    cur_b = b;
                }
                cur_sb = sb;
            }
        }
    }

    fn ordered_gather_and_clear(&mut self, out: &mut SparseVec) {
        for sw in 0..self.adaptive.summary_bits.len() {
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
                    let v = self.scratch.work[k];
                    self.scratch.work[k] = 0.0;
                    if v != 0.0 {
                        out.push(self.core.perm.col_perm[k], v);
                    }
                }
            }
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn adaptive_emas(&self) -> (f64, f64, f64, f64) {
        (
            self.adaptive.core.ftran_col.ema(),
            self.adaptive.core.ftran_tau.ema(),
            self.adaptive.core.ftran_flip.ema(),
            self.adaptive.core.btran.ema(),
        )
    }

    #[cfg(test)]
    pub(crate) fn set_adaptive_mode(&mut self, mode: AdaptiveMode) {
        self.adaptive.core.mode = mode;
    }
}
