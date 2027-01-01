//! Compact 2-bit-per-variable basis storage for queued Branch-and-Bound nodes.

use crate::index::CutId;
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
enum NodeBasisRepr {
    Full(Arc<Basis>),
    Compact(Arc<PackedBasis>),
}

#[derive(Debug, Clone)]
pub struct NodeBasis {
    repr: NodeBasisRepr,
    active_cuts: Arc<[CutId]>,
}

impl NodeBasis {
    #[must_use]
    pub fn full(basis: Arc<Basis>, active_cuts: Arc<[CutId]>) -> Self {
        Self {
            repr: NodeBasisRepr::Full(basis),
            active_cuts,
        }
    }

    #[inline]
    #[must_use]
    pub fn active_cuts(&self) -> &Arc<[CutId]> {
        &self.active_cuts
    }

    #[inline]
    #[must_use]
    pub fn matches_epoch(&self, cur_cuts: &Arc<[CutId]>) -> bool {
        Arc::ptr_eq(&self.active_cuts, cur_cuts) || self.active_cuts.as_ref() == cur_cuts.as_ref()
    }

    #[must_use]
    pub fn into_compact(self, keep_dse: bool) -> Self {
        let repr = match self.repr {
            NodeBasisRepr::Full(b) => {
                NodeBasisRepr::Compact(Arc::new(PackedBasis::from_basis(&b, keep_dse)))
            }
            NodeBasisRepr::Compact(p) => NodeBasisRepr::Compact(p),
        };
        Self {
            repr,
            active_cuts: self.active_cuts,
        }
    }

    #[must_use]
    pub fn compact_byte_estimates(&self) -> (usize, usize) {
        match &self.repr {
            NodeBasisRepr::Full(b) => {
                let base = b.var_status.len().div_ceil(4) + 40;
                let dse = b.basic_vars.len() * std::mem::size_of::<f32>();
                (base, base + dse)
            }
            NodeBasisRepr::Compact(p) => {
                let bytes = p.approx_bytes();
                (bytes, bytes)
            }
        }
    }

    pub fn resolve<'a>(&'a self, scratch: &'a mut Option<Basis>) -> &'a Basis {
        match &self.repr {
            NodeBasisRepr::Full(b) => b.as_ref(),
            NodeBasisRepr::Compact(p) => scratch.insert(p.unpack()),
        }
    }
}

/// Remaps a simplex basis from `old_cuts` to `cur_cuts` in `O(n + m + k log k)` time.
///
/// Returns `None` if any removed cut had a nonbasic logical slack in `old_basis` (in which case
/// the caller should fall back to the current epoch's root basis). When every removed cut was
/// basic, the retained basis submatrix is nonsingular and retained rows keep exact DSE weights.
#[must_use]
pub fn remap_basis_to_epoch(
    old_basis: &Basis,
    old_cuts: &[CutId],
    cur_cuts: &[CutId],
    orig_num_rows: usize,
    num_cols: usize,
) -> Option<Basis> {
    let base_vars = num_cols.checked_add(orig_num_rows)?;
    let old_m = orig_num_rows.checked_add(old_cuts.len())?;
    let old_total = num_cols.checked_add(old_m)?;
    let new_m = orig_num_rows.checked_add(cur_cuts.len())?;
    let new_total = num_cols.checked_add(new_m)?;
    if old_basis.basic_vars.len() != old_m
        || old_basis.var_status.len() != old_total
        || new_m > VarStatus::MAX_BASIS_ROWS
    {
        return None;
    }
    if old_cuts == cur_cuts {
        return Some(old_basis.clone());
    }

    let mut cur_sorted: Vec<(CutId, usize)> = cur_cuts
        .iter()
        .enumerate()
        .map(|(idx, &id)| (id, idx))
        .collect();
    cur_sorted.sort_unstable_by_key(|&(id, _)| id);
    if cur_sorted.windows(2).any(|w| w[0].0 == w[1].0) {
        return None;
    }

    let mut old_to_new: Vec<Option<usize>> = vec![None; old_cuts.len()];
    let mut new_present: Vec<bool> = vec![false; cur_cuts.len()];
    for (old_pos, &old_id) in old_cuts.iter().enumerate() {
        let old_var = base_vars + old_pos;
        match cur_sorted.binary_search_by_key(&old_id, |&(id, _)| id) {
            Ok(idx) => {
                let new_pos = cur_sorted[idx].1;
                if new_present[new_pos] {
                    return None;
                }
                old_to_new[old_pos] = Some(new_pos);
                new_present[new_pos] = true;
            }
            Err(_) => {
                if !old_basis.var_status[old_var].is_basic() {
                    return None;
                }
            }
        }
    }

    let mut var_status = vec![VarStatus::AT_LOWER; new_total];
    var_status[..base_vars].copy_from_slice(&old_basis.var_status[..base_vars]);
    for (old_pos, new_pos_opt) in old_to_new.iter().enumerate() {
        if let Some(new_pos) = *new_pos_opt {
            var_status[base_vars + new_pos] = old_basis.var_status[base_vars + old_pos];
        }
    }

    let src_dse = old_basis
        .dse_weights
        .as_deref()
        .filter(|w| w.len() == old_m);
    let mut dse_weights = src_dse.map(|_| Vec::with_capacity(new_m));
    let mut basic_vars = Vec::with_capacity(new_m);

    for (old_bpos, &old_v) in old_basis.basic_vars.iter().enumerate() {
        let new_v_opt = if old_v < base_vars {
            Some(old_v)
        } else {
            let old_cpos = old_v - base_vars;
            old_to_new
                .get(old_cpos)
                .copied()
                .flatten()
                .map(|new_cpos| base_vars + new_cpos)
        };
        let Some(new_v) = new_v_opt else {
            continue;
        };
        let new_bpos = basic_vars.len();
        basic_vars.push(new_v);
        var_status[new_v] = VarStatus::basic(new_bpos);
        if let (Some(src), Some(dst)) = (src_dse, dse_weights.as_mut()) {
            dst.push(src[old_bpos]);
        }
    }

    for (new_cpos, &present) in new_present.iter().enumerate() {
        if !present {
            let new_v = base_vars + new_cpos;
            let new_bpos = basic_vars.len();
            basic_vars.push(new_v);
            var_status[new_v] = VarStatus::basic(new_bpos);
            if let Some(dst) = dse_weights.as_mut() {
                dst.push(1.0);
            }
        }
    }

    if basic_vars.len() != new_m {
        return None;
    }
    Some(Basis {
        basic_vars,
        var_status,
        dse_weights,
    })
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

    #[test]
    fn remap_basis_handles_add_remove_basic_and_mixed_epochs() {
        let old_basis = Basis {
            basic_vars: vec![0, 3, 4],
            var_status: vec![
                VarStatus::basic(0),
                VarStatus::AT_UPPER,
                VarStatus::AT_LOWER,
                VarStatus::basic(1),
                VarStatus::basic(2),
            ],
            dse_weights: Some(vec![2.25, 1.75, 3.5]),
        };
        let old_cuts = [CutId(10), CutId(20)];

        let add_only = remap_basis_to_epoch(
            &old_basis,
            &old_cuts,
            &[CutId(10), CutId(20), CutId(30)],
            1,
            2,
        );
        let b_add = add_only.as_ref();
        assert!(b_add.is_some());
        if let Some(b) = b_add {
            assert_eq!(b.basic_vars, vec![0, 3, 4, 5]);
            assert_eq!(b.var_status[1], VarStatus::AT_UPPER);
            assert_eq!(b.var_status[5], VarStatus::basic(3));
            assert_eq!(b.dse_weights, Some(vec![2.25, 1.75, 3.5, 1.0]));
        }

        let rem_only = remap_basis_to_epoch(&old_basis, &old_cuts, &[CutId(20)], 1, 2);
        assert!(rem_only.is_some());
        if let Some(b) = rem_only {
            assert_eq!(b.basic_vars, vec![0, 3]);
            assert_eq!(b.var_status[3], VarStatus::basic(1));
            assert_eq!(b.dse_weights, Some(vec![2.25, 3.5]));
        }

        let mixed = remap_basis_to_epoch(&old_basis, &old_cuts, &[CutId(20), CutId(30)], 1, 2);
        assert!(mixed.is_some());
        if let Some(b) = mixed {
            assert_eq!(b.basic_vars, vec![0, 3, 4]);
            assert_eq!(b.var_status[1], VarStatus::AT_UPPER);
            assert_eq!(b.var_status[2], VarStatus::AT_LOWER);
            assert_eq!(b.var_status[3], VarStatus::basic(1));
            assert_eq!(b.var_status[4], VarStatus::basic(2));
            assert_eq!(b.dse_weights, Some(vec![2.25, 3.5, 1.0]));
        }
    }

    #[test]
    fn remap_basis_returns_none_when_removed_cut_was_nonbasic() {
        let old_basis = Basis {
            basic_vars: vec![0, 1, 4],
            var_status: vec![
                VarStatus::basic(0),
                VarStatus::basic(1),
                VarStatus::AT_LOWER,
                VarStatus::AT_LOWER,
                VarStatus::basic(2),
            ],
            dse_weights: Some(vec![1.5, 2.0, 1.0]),
        };
        let remapped =
            remap_basis_to_epoch(&old_basis, &[CutId(10), CutId(20)], &[CutId(20)], 1, 2);
        assert!(
            remapped.is_none(),
            "removing a nonbasic (binding) cut must return None for clean root fallback"
        );
    }

    #[test]
    fn remap_basis_preserves_exact_dse_weights_after_basic_cut_deletion() {
        use crate::index::ColIdx;
        use crate::lp::{DualSimplexSolver, LpConfig, LpProblem, LpStatus};
        use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

        // Solve an unscaled LP with 2 original constraints + 1 slack (basic) cut row.
        let mip = MipProblem::new(
            "dse_inv".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: -3.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: -2.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "r0".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 4.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "r1".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 6.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![2.0, 1.0],
                },
            ],
        );
        let lp_base = LpProblem::from_mip(&mip, None, None);
        let mut lp_with_cut = lp_base.clone();
        let added =
            lp_with_cut.add_rows_batch(&[(vec![0, 1], vec![1.0, 2.0], f64::NEG_INFINITY, 10.0)]);
        assert_eq!(added, 1);

        let cfg = LpConfig {
            use_scaling: false,
            ..LpConfig::default()
        };
        let mut solver_cut = DualSimplexSolver::new(&lp_with_cut, false);
        let sol_cut =
            solver_cut.solve_with_bounds(&lp_with_cut.col_lb, &lp_with_cut.col_ub, None, &cfg);
        assert_eq!(sol_cut.status, LpStatus::Optimal);
        assert!(
            sol_cut.basis.var_status[2 + 2].is_basic(),
            "slack cut row must be basic at (2, 2)"
        );

        let remapped = remap_basis_to_epoch(&sol_cut.basis, &[CutId(1)], &[], 2, 2);
        assert!(remapped.is_some());
        let Some(remapped_basis) = remapped else {
            return;
        };

        // Solve lp_base from scratch (unscaled) to obtain exact ground-truth DSE weights.
        let mut solver_fresh = DualSimplexSolver::new(&lp_base, false);
        let sol_fresh =
            solver_fresh.solve_with_bounds(&lp_base.col_lb, &lp_base.col_ub, None, &cfg);
        assert_eq!(sol_fresh.status, LpStatus::Optimal);

        // Compare DSE weights matched by basic variable index (invariant to basic_vars ordering).
        assert!(remapped_basis.dse_weights.is_some());
        assert!(sol_fresh.basis.dse_weights.is_some());
        let (Some(w_remapped), Some(w_fresh)) = (
            remapped_basis.dse_weights.as_ref(),
            sol_fresh.basis.dse_weights.as_ref(),
        ) else {
            return;
        };
        assert_eq!(w_remapped.len(), w_fresh.len());
        for (pos, &v) in remapped_basis.basic_vars.iter().enumerate() {
            let fresh_pos = sol_fresh.basis.var_status[v].basic_pos();
            assert!(fresh_pos.is_some());
            if let Some(fp) = fresh_pos {
                assert!(
                    (w_remapped[pos] - w_fresh[fp]).abs() < 1e-10,
                    "DSE weight for basic var {v} drifted: remapped={} fresh={}",
                    w_remapped[pos],
                    w_fresh[fp]
                );
            }
        }

        let mut solver_warm = DualSimplexSolver::new(&lp_base, false);
        let sol_warm = solver_warm.solve_with_bounds(
            &lp_base.col_lb,
            &lp_base.col_ub,
            Some(&remapped_basis),
            &cfg,
        );
        assert_eq!(sol_warm.status, LpStatus::Optimal);
        assert_eq!(sol_warm.iters, 0);
    }
}
