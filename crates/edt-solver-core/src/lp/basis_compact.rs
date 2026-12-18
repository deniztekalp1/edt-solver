//! Compact 2-bit-per-variable basis storage for queued Branch-and-Bound nodes.

use crate::lp::{Basis, VarStatus, VarStatusKind};
use std::sync::Arc;

/// 2-bit-per-variable packed simplex basis (`~6x-37x` smaller than [`Basis`]).
#[derive(Debug, Clone)]
pub struct PackedBasis {
    num_rows: u32,
    num_total: u32,
    packed: Box<[u8]>,
    zero_vars: Box<[u32]>,
    dse_weights_f32: Option<Box<[f32]>>,
}

impl PackedBasis {
    /// Packs a [`Basis`] into 2 bits per variable (`0=Basic, 1=AtLower, 2=AtUpper, 3=Fixed/Zero`),
    /// optionally retaining parent DSE weights in `f32` order-aligned with sorted basic variables.
    #[must_use]
    pub fn from_basis(basis: &Basis, keep_dse: bool) -> Self {
        let num_total = basis.var_status.len();
        let num_rows = basis.basic_vars.len();
        let mut packed = vec![0u8; num_total.div_ceil(4)];
        let mut zero_vars = Vec::new();
        let src_dse = if keep_dse {
            basis.dse_weights.as_deref().filter(|w| w.len() == num_rows)
        } else {
            None
        };
        let mut dse_f32 = src_dse.map(|_| Vec::with_capacity(num_rows));
        for (v, &st) in basis.var_status.iter().enumerate() {
            let code: u8 = match st.kind() {
                VarStatusKind::Basic(orig_pos) => {
                    if let (Some(src), Some(dst)) = (src_dse, dse_f32.as_mut()) {
                        let w = src[orig_pos];
                        let clamped = if w.is_finite() {
                            w.clamp(1e-4, 1e30) as f32
                        } else {
                            1.0_f32
                        };
                        dst.push(clamped);
                    }
                    0
                }
                VarStatusKind::AtLower => 1,
                VarStatusKind::AtUpper => 2,
                VarStatusKind::Fixed => 3,
                VarStatusKind::Zero => {
                    zero_vars.push(v as u32);
                    3
                }
            };
            packed[v >> 2] |= code << ((v & 3) * 2);
        }
        Self {
            num_rows: num_rows as u32,
            num_total: num_total as u32,
            packed: packed.into_boxed_slice(),
            zero_vars: zero_vars.into_boxed_slice(),
            dse_weights_f32: dse_f32.map(Vec::into_boxed_slice),
        }
    }

    /// Reconstructs an algebraically equivalent [`Basis`].
    #[must_use]
    pub fn unpack(&self) -> Basis {
        let total = self.num_total as usize;
        let m = self.num_rows as usize;
        let mut basic_vars = Vec::with_capacity(m);
        let mut var_status = Vec::with_capacity(total);
        for v in 0..total {
            let code = (self.packed[v >> 2] >> ((v & 3) * 2)) & 0b11;
            let st = match code {
                0 => {
                    let pos = basic_vars.len();
                    basic_vars.push(v);
                    VarStatus::basic(pos)
                }
                1 => VarStatus::AT_LOWER,
                2 => VarStatus::AT_UPPER,
                _ => VarStatus::FIXED,
            };
            var_status.push(st);
        }
        for &v in &self.zero_vars {
            if let Some(slot) = var_status.get_mut(v as usize) {
                *slot = VarStatus::ZERO;
            }
        }
        let dse_weights = self.dse_weights_f32.as_ref().and_then(|w| {
            (w.len() == basic_vars.len()).then(|| w.iter().map(|&v| f64::from(v)).collect())
        });
        Basis {
            basic_vars,
            var_status,
            dse_weights,
        }
    }

    /// Approximate heap footprint in bytes for deterministic queue memory budgeting.
    #[inline]
    #[must_use]
    pub fn approx_bytes(&self) -> usize {
        self.packed.len()
            + self.zero_vars.len() * std::mem::size_of::<u32>()
            + self
                .dse_weights_f32
                .as_ref()
                .map_or(0, |w| w.len() * std::mem::size_of::<f32>())
            + 40
    }
}

/// Basis representation held by a Branch-and-Bound [`crate::search::types::SearchNode`].
impl Basis {
    /// Returns `true` if `self` has dimensions `(basic_vars.len(), total)` and the exact same
    /// set of basic variables as `basic_vars` (even if `self.basic_vars` is permuted, e.g.
    /// after unpacking a [`PackedBasis`]).
    #[must_use]
    pub fn matches_basic_set(&self, basic_vars: &[usize], total: usize) -> bool {
        let m = basic_vars.len();
        if self.basic_vars.len() != m || self.var_status.len() != total {
            return false;
        }
        if self.basic_vars == basic_vars {
            return true;
        }
        basic_vars.iter().all(|&v| {
            v < total
                && self.var_status[v]
                    .basic_pos()
                    .is_some_and(|p| p < m && self.basic_vars[p] == v)
        }) && self.var_status.iter().filter(|s| s.is_basic()).count() == m
    }

    /// Copies nonbasic statuses and order-aligned DSE weights from `self` into a solver that is
    /// reusing its existing LU factorization over `basic_vars` (which must satisfy
    /// [`Self::matches_basic_set`]).
    pub fn apply_reused_status_and_weights(
        &self,
        basic_vars: &[usize],
        dst_status: &mut [VarStatus],
        dst_weights: &mut [f64],
    ) {
        dst_status.copy_from_slice(&self.var_status);
        let same_order = self.basic_vars == basic_vars;
        if !same_order {
            for (p, &v) in basic_vars.iter().enumerate() {
                dst_status[v] = VarStatus::basic(p);
            }
        }
        if let Some(ref w) = self.dse_weights
            && w.len() == basic_vars.len()
        {
            if same_order {
                dst_weights.copy_from_slice(w);
            } else {
                for (p, &v) in basic_vars.iter().enumerate() {
                    if let Some(src_p) = self.var_status[v].basic_pos() {
                        dst_weights[p] = w[src_p];
                    }
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub enum NodeBasis {
    /// Full basis with DSE weights (retained on active plunge nodes for zero-cost factor reuse).
    Full(Arc<Basis>),
    /// Compact 2-bit basis (used for queued open nodes to prevent multi-GB RSS growth).
    Compact(Arc<PackedBasis>),
}

impl NodeBasis {
    /// Returns a compact representation suitable for long-lived queued nodes.
    #[must_use]
    pub fn into_compact(self, keep_dse: bool) -> Self {
        match self {
            Self::Full(b) => Self::Compact(Arc::new(PackedBasis::from_basis(&b, keep_dse))),
            Self::Compact(p) => Self::Compact(p),
        }
    }

    /// Estimated compact byte footprint `(without_dse, with_dse)` for deterministic queue budgeting.
    #[must_use]
    pub fn compact_byte_estimates(&self) -> (usize, usize) {
        match self {
            Self::Full(b) => {
                let base = b.var_status.len().div_ceil(4) + 40;
                let dse = b.basic_vars.len() * std::mem::size_of::<f32>();
                (base, base + dse)
            }
            Self::Compact(p) => {
                let bytes = p.approx_bytes();
                (bytes, bytes)
            }
        }
    }

    /// Resolves to a `&Basis`, unpacking into `scratch` only when compact.
    pub fn resolve<'a>(&'a self, scratch: &'a mut Option<Basis>) -> &'a Basis {
        match self {
            Self::Full(b) => b.as_ref(),
            Self::Compact(p) => scratch.insert(p.unpack()),
        }
    }

    /// Approximate heap bytes occupied by the underlying basis object.
    #[must_use]
    pub fn approx_bytes(&self) -> usize {
        match self {
            Self::Full(b) => {
                b.basic_vars.len() * std::mem::size_of::<usize>()
                    + b.var_status.len() * std::mem::size_of::<VarStatus>()
                    + b.dse_weights
                        .as_ref()
                        .map_or(0, |w| w.len() * std::mem::size_of::<f64>())
            }
            Self::Compact(p) => p.approx_bytes(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_basis_roundtrips_all_var_status_kinds_losslessly() {
        let basis = Basis {
            basic_vars: vec![2, 0, 5],
            var_status: vec![
                VarStatus::basic(1),
                VarStatus::AT_LOWER,
                VarStatus::basic(0),
                VarStatus::AT_UPPER,
                VarStatus::FIXED,
                VarStatus::basic(2),
                VarStatus::ZERO,
            ],
            dse_weights: Some(vec![1.5, 2.5, 3.5]),
        };
        let packed = PackedBasis::from_basis(&basis, true);
        assert_eq!(packed.packed.len(), 2);
        let unpacked = packed.unpack();
        assert_eq!(unpacked.basic_vars, vec![0, 2, 5]);
        assert_eq!(unpacked.dse_weights, Some(vec![2.5, 1.5, 3.5]));
        assert_eq!(unpacked.var_status.len(), basis.var_status.len());
        assert_eq!(unpacked.var_status[0], VarStatus::basic(0));
        assert_eq!(unpacked.var_status[1], VarStatus::AT_LOWER);
        assert_eq!(unpacked.var_status[2], VarStatus::basic(1));
        assert_eq!(unpacked.var_status[3], VarStatus::AT_UPPER);
        assert_eq!(unpacked.var_status[4], VarStatus::FIXED);
        assert_eq!(unpacked.var_status[5], VarStatus::basic(2));
        assert_eq!(unpacked.var_status[6], VarStatus::ZERO);

        let no_dse = PackedBasis::from_basis(&basis, false).unpack();
        assert!(no_dse.dse_weights.is_none());

        let huge_dse = Basis {
            basic_vars: vec![0],
            var_status: vec![VarStatus::basic(0)],
            dse_weights: Some(vec![1e100]),
        };
        let huge_unpacked = PackedBasis::from_basis(&huge_dse, true).unpack();
        let w = huge_unpacked.dse_weights.as_ref().map(|v| v[0]);
        assert!(w.is_some_and(f64::is_finite));
    }
}
