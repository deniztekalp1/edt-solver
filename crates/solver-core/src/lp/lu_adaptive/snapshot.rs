//! Compact snapshot of persistent [`AdaptiveState`] fields for rollback probing.

use super::{AdaptiveMode, AdaptiveState, DensityChannel};
use std::mem::size_of_val;

/// Persistent adaptive hyper-sparse state captured across strong-branching probes.
///
/// Excludes transient zeroed bitset scratch (`active_bits`, `summary_bits`).
#[derive(Debug, Clone)]
pub(in crate::lp) struct AdaptiveSnapshot {
    ftran_col: DensityChannel,
    ftran_tau: DensityChannel,
    ftran_flip: DensityChannel,
    btran: DensityChannel,
    mode: AdaptiveMode,
    u_moved_mark: Vec<u32>,
    u_moved_stamp: u32,
    u_moved_order: Vec<usize>,
}

impl AdaptiveSnapshot {
    /// Heap payload bytes owned by this snapshot (excludes inline `size_of::<Self>()`).
    pub(in crate::lp) fn payload_bytes(&self) -> usize {
        let Self {
            ftran_col: _,
            ftran_tau: _,
            ftran_flip: _,
            btran: _,
            mode: _,
            u_moved_mark,
            u_moved_stamp: _,
            u_moved_order,
        } = self;
        size_of_val(u_moved_mark.as_slice()) + size_of_val(u_moved_order.as_slice())
    }
}

impl AdaptiveState {
    /// Captures persistent adaptive state without cloning transient bitset scratch.
    pub(in crate::lp) fn capture_snapshot(&self) -> AdaptiveSnapshot {
        let Self {
            ftran_col,
            ftran_tau,
            ftran_flip,
            btran,
            mode,
            active_bits: _,
            summary_bits: _,
            u_moved_mark,
            u_moved_stamp,
            u_moved_order,
        } = self;
        AdaptiveSnapshot {
            ftran_col: *ftran_col,
            ftran_tau: *ftran_tau,
            ftran_flip: *ftran_flip,
            btran: *btran,
            mode: *mode,
            u_moved_mark: u_moved_mark.clone(),
            u_moved_stamp: *u_moved_stamp,
            u_moved_order: u_moved_order.clone(),
        }
    }

    /// Restores persistent adaptive state from `snap`, resizing and zeroing bitset scratch if `dim` changed.
    pub(in crate::lp) fn restore_snapshot(&mut self, snap: &AdaptiveSnapshot, dim: usize) {
        self.ftran_col = snap.ftran_col;
        self.ftran_tau = snap.ftran_tau;
        self.ftran_flip = snap.ftran_flip;
        self.btran = snap.btran;
        self.mode = snap.mode;

        let num_words = dim.div_ceil(64);
        let num_summary = num_words.div_ceil(64);
        if self.active_bits.len() != num_words {
            self.active_bits.resize(num_words, 0);
            self.active_bits.fill(0);
        }
        if self.summary_bits.len() != num_summary {
            self.summary_bits.resize(num_summary, 0);
            self.summary_bits.fill(0);
        }

        self.u_moved_mark.clone_from(&snap.u_moved_mark);
        self.u_moved_stamp = snap.u_moved_stamp;
        self.u_moved_order.clone_from(&snap.u_moved_order);
    }

    /// Heap payload bytes that [`Self::capture_snapshot`] will copy.
    pub(in crate::lp) fn snapshot_bytes(&self) -> usize {
        let Self {
            ftran_col: _,
            ftran_tau: _,
            ftran_flip: _,
            btran: _,
            mode: _,
            active_bits: _,
            summary_bits: _,
            u_moved_mark,
            u_moved_stamp: _,
            u_moved_order,
        } = self;
        size_of_val(u_moved_mark.as_slice()) + size_of_val(u_moved_order.as_slice())
    }
}
