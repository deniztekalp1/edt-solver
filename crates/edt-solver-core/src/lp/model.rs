//! Immutable Ruiz-scaled LP model shared via [`Arc`] across simplex solvers and heuristics.
//!
//! Separating immutable problem metadata, exact power-of-two Ruiz equilibration factors,
//! and sparse CSC/CSR matrices from mutable basis/LU/scratch workspaces makes cloning
//! [`crate::lp::DualSimplexSolver`] across parallel B&B workers and strong-branching probes
//! `O(1)` on matrix storage, while letting downstream solvers or GPU primal heuristics share
//! the exact same immutable sparse representation with zero copying.

use std::sync::Arc;

use crate::lp::LpProblem;
use crate::problem::ObjSense;

#[derive(Debug, Clone)]
struct OrigModel {
    sense: ObjSense,
    min_obj_offset: f64,
    trivially_infeasible: bool,
    obj: Vec<f64>,
    col_lb: Vec<f64>,
    col_ub: Vec<f64>,
    row_lhs: Vec<f64>,
    row_rhs: Vec<f64>,
    all_vals_finite_nz: bool,
    nonzero_obj_cols: Vec<u32>,
}

#[derive(Debug, Clone)]
struct ScaledCsc {
    starts: Vec<usize>,
    rows: Vec<usize>,
    orig_vals: Vec<f64>,
    vals: Vec<f64>,
}

#[derive(Debug, Clone)]
struct ScaledCsr {
    starts: Vec<usize>,
    cols: Vec<u32>,
    orig_vals: Vec<f64>,
    vals: Vec<f64>,
}

#[derive(Debug, Clone)]
struct ScaledBase {
    row_scale: Vec<f64>,
    col_scale: Vec<f64>,
    use_scaling: bool,
    cost: Vec<f64>,
    max_abs_cost: f64,
    lb: Vec<f64>,
    ub: Vec<f64>,
}

/// Immutable LP problem data and Ruiz-scaled sparse CSC/CSR matrices (`A_hat = R A C`).
#[derive(Debug, Clone)]
pub struct ScaledLpModel {
    num_rows: usize,
    num_cols: usize,
    num_total: usize,
    orig: OrigModel,
    csc: ScaledCsc,
    csr: ScaledCsr,
    scaled: ScaledBase,
}

impl LpProblem {
    #[must_use]
    pub fn approx_bytes(&self) -> usize {
        let f64_sz = std::mem::size_of::<f64>();
        let usize_sz = std::mem::size_of::<usize>();
        let f64s = self.obj.len()
            + self.col_lb.len()
            + self.col_ub.len()
            + self.row_lhs.len()
            + self.row_rhs.len()
            + self.col_vals.len()
            + self.row_vals.len();
        let usizes = self.col_starts.len()
            + self.col_rows.len()
            + self.row_starts.len()
            + self.row_cols.len();
        let row_map = self.orig_row_map.len() * std::mem::size_of::<Option<usize>>();
        std::mem::size_of::<Self>() + f64s * f64_sz + usizes * usize_sz + row_map
    }

    pub fn retain_rows(&mut self, keep_row: &[bool]) {
        let n = self.num_cols;
        let m = self.num_rows;
        let new_m = keep_row.iter().take(m).filter(|&&k| k).count();
        if new_m == m {
            return;
        }
        let mut new_lhs = Vec::with_capacity(new_m);
        let mut new_rhs = Vec::with_capacity(new_m);
        let mut new_orig_map = Vec::with_capacity(new_m);
        let mut new_row_starts = Vec::with_capacity(new_m + 1);
        let mut new_row_cols = Vec::with_capacity(self.row_cols.len());
        let mut new_row_vals = Vec::with_capacity(self.row_vals.len());
        new_row_starts.push(0);

        for r in 0..m {
            if !keep_row.get(r).copied().unwrap_or(false) {
                continue;
            }
            new_lhs.push(self.row_lhs[r]);
            new_rhs.push(self.row_rhs[r]);
            new_orig_map.push(self.orig_row_map[r]);
            let start = self.row_starts[r];
            let end = self.row_starts[r + 1];
            new_row_cols.extend_from_slice(&self.row_cols[start..end]);
            new_row_vals.extend_from_slice(&self.row_vals[start..end]);
            new_row_starts.push(new_row_cols.len());
        }

        let (col_starts, col_rows, col_vals) =
            crate::lp::csr_to_csc(new_m, n, &new_row_starts, &new_row_cols, &new_row_vals);
        self.num_rows = new_m;
        self.row_lhs = new_lhs;
        self.row_rhs = new_rhs;
        self.orig_row_map = new_orig_map;
        self.row_starts = new_row_starts;
        self.row_cols = new_row_cols;
        self.row_vals = new_row_vals;
        self.col_starts = col_starts;
        self.col_rows = col_rows;
        self.col_vals = col_vals;
    }
}

impl ScaledLpModel {
    /// Constructs a shared immutable [`ScaledLpModel`] with power-of-two Ruiz equilibration enabled.
    #[must_use]
    pub fn from_lp(lp: &LpProblem) -> Arc<Self> {
        Self::from_lp_with_scaling(lp, true)
    }

    #[must_use]
    pub fn approx_bytes(&self) -> usize {
        let f64_sz = std::mem::size_of::<f64>();
        let usize_sz = std::mem::size_of::<usize>();
        let vec_f64 = self.orig.obj.len()
            + self.orig.col_lb.len()
            + self.orig.col_ub.len()
            + self.orig.row_lhs.len()
            + self.orig.row_rhs.len()
            + self.scaled.row_scale.len()
            + self.scaled.col_scale.len()
            + self.csc.orig_vals.len()
            + self.csc.vals.len()
            + self.csr.vals.len()
            + self.scaled.cost.len()
            + self.scaled.lb.len()
            + self.scaled.ub.len();
        let vec_usize = self.csc.starts.len() + self.csc.rows.len() + self.csr.starts.len();
        std::mem::size_of::<Self>()
            + vec_f64 * f64_sz
            + vec_usize * usize_sz
            + (self.csr.cols.len() + self.orig.nonzero_obj_cols.len()) * std::mem::size_of::<u32>()
    }

    /// Constructs a shared immutable [`ScaledLpModel`] with optional power-of-two Ruiz scaling.
    #[must_use]
    pub fn from_lp_with_scaling(lp: &LpProblem, use_scaling: bool) -> Arc<Self> {
        let num_cols = lp.num_cols;
        let num_rows = lp.num_rows;
        let num_total = num_cols + num_rows;

        let (row_scale, col_scale) = if use_scaling && num_rows > 0 {
            compute_ruiz_scaling(lp)
        } else {
            (vec![1.0; num_rows], vec![1.0; num_cols])
        };

        let col_vals = build_scaled_csc_vals(lp, &row_scale, &col_scale);
        let row_vals = build_scaled_csr_vals(lp, &row_scale, &col_scale);
        let (base_lb, base_ub, base_cost, base_max_abs_cost) =
            build_base_bounds_and_costs(lp, &row_scale, &col_scale);
        let all_vals_finite_nz = lp.col_vals.iter().all(|v| v.is_finite() && *v != 0.0)
            && lp.row_vals.iter().all(|v| v.is_finite() && *v != 0.0);
        let nonzero_obj_cols: Vec<u32> = lp
            .obj
            .iter()
            .enumerate()
            .filter_map(|(j, &c)| (c != 0.0 || !c.is_finite()).then_some(j as u32))
            .collect();

        Arc::new(Self {
            num_rows,
            num_cols,
            num_total,
            orig: OrigModel {
                sense: lp.orig_sense,
                min_obj_offset: lp.min_obj_offset,
                trivially_infeasible: lp.trivially_infeasible,
                obj: lp.obj.clone(),
                col_lb: lp.col_lb.clone(),
                col_ub: lp.col_ub.clone(),
                row_lhs: lp.row_lhs.clone(),
                row_rhs: lp.row_rhs.clone(),
                all_vals_finite_nz,
                nonzero_obj_cols,
            },
            csc: ScaledCsc {
                starts: lp.col_starts.clone(),
                rows: lp.col_rows.clone(),
                orig_vals: lp.col_vals.clone(),
                vals: col_vals,
            },
            csr: ScaledCsr {
                starts: lp.row_starts.clone(),
                cols: lp.row_cols.iter().map(|&c| c as u32).collect(),
                orig_vals: lp.row_vals.clone(),
                vals: row_vals,
            },
            scaled: ScaledBase {
                row_scale,
                col_scale,
                use_scaling,
                cost: base_cost,
                max_abs_cost: base_max_abs_cost,
                lb: base_lb,
                ub: base_ub,
            },
        })
    }

    #[inline]
    #[must_use]
    pub const fn orig_sense(&self) -> ObjSense {
        self.orig.sense
    }

    #[inline]
    #[must_use]
    pub const fn min_obj_offset(&self) -> f64 {
        self.orig.min_obj_offset
    }

    #[inline]
    #[must_use]
    pub const fn trivially_infeasible(&self) -> bool {
        self.orig.trivially_infeasible
    }

    #[inline]
    #[must_use]
    pub const fn use_scaling(&self) -> bool {
        self.scaled.use_scaling
    }

    #[inline]
    #[must_use]
    pub const fn num_rows(&self) -> usize {
        self.num_rows
    }

    #[inline]
    #[must_use]
    pub const fn num_cols(&self) -> usize {
        self.num_cols
    }

    #[inline]
    #[must_use]
    pub const fn num_total(&self) -> usize {
        self.num_total
    }

    #[inline]
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.csr.vals.len()
    }

    #[inline]
    #[must_use]
    pub fn orig_obj(&self) -> &[f64] {
        &self.orig.obj
    }

    #[inline]
    #[must_use]
    pub fn orig_col_lb(&self) -> &[f64] {
        &self.orig.col_lb
    }

    #[inline]
    #[must_use]
    pub fn orig_col_ub(&self) -> &[f64] {
        &self.orig.col_ub
    }

    #[inline]
    #[must_use]
    pub fn orig_row_lhs(&self) -> &[f64] {
        &self.orig.row_lhs
    }

    #[inline]
    #[must_use]
    pub fn orig_row_rhs(&self) -> &[f64] {
        &self.orig.row_rhs
    }

    #[inline]
    #[must_use]
    pub fn orig_col_vals(&self) -> &[f64] {
        &self.csc.orig_vals
    }

    #[inline]
    #[must_use]
    pub fn orig_row_vals(&self) -> &[f64] {
        &self.csr.orig_vals
    }

    #[inline]
    #[must_use]
    pub fn row_scale(&self) -> &[f64] {
        &self.scaled.row_scale
    }

    #[inline]
    #[must_use]
    pub fn col_scale(&self) -> &[f64] {
        &self.scaled.col_scale
    }

    #[inline]
    #[must_use]
    pub fn col_starts(&self) -> &[usize] {
        &self.csc.starts
    }

    #[inline]
    #[must_use]
    pub fn col_rows(&self) -> &[usize] {
        &self.csc.rows
    }

    #[inline]
    #[must_use]
    pub fn col_vals(&self) -> &[f64] {
        &self.csc.vals
    }

    #[inline]
    #[must_use]
    pub fn row_starts(&self) -> &[usize] {
        &self.csr.starts
    }

    #[inline]
    #[must_use]
    pub fn row_cols(&self) -> &[u32] {
        &self.csr.cols
    }

    #[inline]
    #[must_use]
    pub fn row_vals(&self) -> &[f64] {
        &self.csr.vals
    }

    #[inline]
    #[must_use]
    pub fn base_cost(&self) -> &[f64] {
        &self.scaled.cost
    }

    #[inline]
    #[must_use]
    pub fn scaled_obj(&self) -> &[f64] {
        &self.scaled.cost[..self.num_cols]
    }

    #[inline]
    #[must_use]
    pub const fn base_max_abs_cost(&self) -> f64 {
        self.scaled.max_abs_cost
    }

    #[inline]
    #[must_use]
    pub fn base_lb(&self) -> &[f64] {
        &self.scaled.lb
    }

    #[inline]
    #[must_use]
    pub fn base_ub(&self) -> &[f64] {
        &self.scaled.ub
    }

    #[inline]
    #[must_use]
    pub const fn all_orig_vals_finite_nz(&self) -> bool {
        self.orig.all_vals_finite_nz
    }

    #[inline]
    #[must_use]
    pub fn nonzero_obj_cols(&self) -> &[u32] {
        &self.orig.nonzero_obj_cols
    }

    #[inline]
    #[must_use]
    pub fn scaled_col_lb(&self) -> &[f64] {
        &self.scaled.lb[..self.num_cols]
    }

    #[inline]
    #[must_use]
    pub fn scaled_col_ub(&self) -> &[f64] {
        &self.scaled.ub[..self.num_cols]
    }

    #[inline]
    #[must_use]
    pub fn scaled_row_lhs(&self) -> &[f64] {
        &self.scaled.lb[self.num_cols..]
    }

    #[inline]
    #[must_use]
    pub fn scaled_row_rhs(&self) -> &[f64] {
        &self.scaled.ub[self.num_cols..]
    }
}

/// Computes exact power-of-two Ruiz row and column equilibration factors `(R, C)`.
fn compute_ruiz_scaling(lp: &LpProblem) -> (Vec<f64>, Vec<f64>) {
    let m = lp.num_rows;
    let n = lp.num_cols;
    if m == 0 || n == 0 {
        return (vec![1.0; m], vec![1.0; n]);
    }

    // Check dynamic range before scaling: skip if already well-conditioned.
    let mut min_a = f64::INFINITY;
    let mut max_a = 0.0_f64;
    for &v in &lp.row_vals {
        let a = v.abs();
        if a > 0.0 {
            min_a = min_a.min(a);
            max_a = max_a.max(a);
        }
    }
    if max_a <= 0.0 || (max_a / min_a <= 16.0 && (0.125..=16.0).contains(&max_a)) {
        return (vec![1.0; m], vec![1.0; n]);
    }

    let mut row_scale = vec![1.0_f64; m];
    let mut col_scale = vec![1.0_f64; n];

    for _pass in 0..8 {
        let mut max_change = 1.0_f64;

        // Row scaling: equilibrate row infinity norms.
        for r in 0..m {
            let mut r_max = 0.0_f64;
            for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
                let c = lp.row_cols[pos];
                let v = (lp.row_vals[pos] * row_scale[r] * col_scale[c]).abs();
                r_max = r_max.max(v);
            }
            if r_max > 1e-15 {
                let s = round_pow2(1.0 / r_max.sqrt());
                let next = clamp_pow2(row_scale[r] * s);
                let ratio = (next / row_scale[r]).max(row_scale[r] / next);
                max_change = max_change.max(ratio);
                row_scale[r] = next;
            }
        }

        // Column scaling: equilibrate column infinity norms.
        for c in 0..n {
            let mut c_max = 0.0_f64;
            for pos in lp.col_starts[c]..lp.col_starts[c + 1] {
                let r = lp.col_rows[pos];
                let v = (lp.col_vals[pos] * row_scale[r] * col_scale[c]).abs();
                c_max = c_max.max(v);
            }
            if c_max > 1e-15 {
                let s = round_pow2(1.0 / c_max.sqrt());
                let next = clamp_pow2(col_scale[c] * s);
                let ratio = (next / col_scale[c]).max(col_scale[c] / next);
                max_change = max_change.max(ratio);
                col_scale[c] = next;
            }
        }

        if max_change <= 1.01 {
            break;
        }
    }

    (row_scale, col_scale)
}

fn build_scaled_csc_vals(lp: &LpProblem, row_scale: &[f64], col_scale: &[f64]) -> Vec<f64> {
    let mut col_vals = Vec::with_capacity(lp.col_vals.len());
    for (c, &cs) in col_scale.iter().enumerate() {
        for pos in lp.col_starts[c]..lp.col_starts[c + 1] {
            let r = lp.col_rows[pos];
            col_vals.push(lp.col_vals[pos] * row_scale[r] * cs);
        }
    }
    col_vals
}

fn build_scaled_csr_vals(lp: &LpProblem, row_scale: &[f64], col_scale: &[f64]) -> Vec<f64> {
    let mut row_vals = Vec::with_capacity(lp.row_vals.len());
    for (r, &rs) in row_scale.iter().enumerate() {
        for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
            let c = lp.row_cols[pos];
            row_vals.push(lp.row_vals[pos] * rs * col_scale[c]);
        }
    }
    row_vals
}

fn build_base_bounds_and_costs(
    lp: &LpProblem,
    row_scale: &[f64],
    col_scale: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64) {
    let n = lp.num_cols;
    let m = lp.num_rows;
    let total = n + m;

    let mut lb = Vec::with_capacity(total);
    let mut ub = Vec::with_capacity(total);
    let mut base_cost = Vec::with_capacity(total);
    let mut base_max_abs_cost = 1.0_f64;

    for (j, &cs) in col_scale.iter().enumerate() {
        lb.push(scale_bound(lp.col_lb[j], 1.0 / cs));
        ub.push(scale_bound(lp.col_ub[j], 1.0 / cs));
        let c = lp.obj[j] * cs;
        base_max_abs_cost = base_max_abs_cost.max(c.abs());
        base_cost.push(c);
    }
    for (i, &rs) in row_scale.iter().enumerate() {
        lb.push(scale_bound(lp.row_lhs[i], rs));
        ub.push(scale_bound(lp.row_rhs[i], rs));
        base_cost.push(0.0);
    }

    (lb, ub, base_cost, base_max_abs_cost)
}

fn round_pow2(x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return 1.0;
    }
    let exp = x.log2().round().clamp(-24.0, 24.0) as i32;
    2.0_f64.powi(exp)
}

fn clamp_pow2(x: f64) -> f64 {
    let exp = x.log2().round().clamp(-20.0, 20.0) as i32;
    2.0_f64.powi(exp)
}

#[inline]
pub(crate) fn scale_bound(b: f64, factor: f64) -> f64 {
    if b.is_finite() { b * factor } else { b }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ColIdx;
    use crate::problem::{ConstraintRow, MipProblem, RowSense, VarType, Variable};

    fn sample_ill_conditioned_lp() -> LpProblem {
        let prob = MipProblem::new(
            "scaled_model_test".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            2.5,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 100.0,
                    obj: -3.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Continuous,
                    lb: -5.0,
                    ub: f64::INFINITY,
                    obj: 1.5,
                },
            ],
            vec![
                ConstraintRow {
                    name: "r0".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1e4,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1e4, 1e-2],
                },
                ConstraintRow {
                    name: "r1".to_string(),
                    sense: RowSense::Ge,
                    lhs: 2.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 4.0],
                },
            ],
        );
        LpProblem::from_mip(&prob, None, None)
    }

    fn assert_scaled_matrices_match_ruiz(lp: &LpProblem, model: &ScaledLpModel) {
        for &s in model.row_scale().iter().chain(model.col_scale().iter()) {
            assert!(s.is_finite() && s > 0.0);
            let exp = s.log2();
            assert!((exp - exp.round()).abs() < 1e-15, "non-pow2 scale {s}");
        }
        for c in 0..model.num_cols() {
            let cs = model.col_scale()[c];
            for pos in model.col_starts()[c]..model.col_starts()[c + 1] {
                let r = model.col_rows()[pos];
                let expected = model.orig_col_vals()[pos] * model.row_scale()[r] * cs;
                assert_eq!(model.col_vals()[pos].to_bits(), expected.to_bits());
            }
        }
        for r in 0..model.num_rows() {
            let rs = model.row_scale()[r];
            let range = model.row_starts()[r]..model.row_starts()[r + 1];
            for ((&c, &orig_v), &scaled_v) in model.row_cols()[range.clone()]
                .iter()
                .zip(&lp.row_vals[range.clone()])
                .zip(&model.row_vals()[range])
            {
                let expected = orig_v * rs * model.col_scale()[c as usize];
                assert_eq!(scaled_v.to_bits(), expected.to_bits());
            }
        }
    }

    #[test]
    fn from_lp_builds_consistent_power_of_two_scaled_csc_and_csr() {
        let lp = sample_ill_conditioned_lp();
        let model = ScaledLpModel::from_lp(&lp);

        assert_eq!(model.orig_sense(), ObjSense::Minimize);
        assert!((model.min_obj_offset() - 2.5).abs() < 1e-15);
        assert!(!model.trivially_infeasible());
        assert!(model.use_scaling());
        assert_eq!(model.num_rows(), 2);
        assert_eq!(model.num_cols(), 2);
        assert_eq!(model.num_total(), 4);
        assert_eq!(model.nnz(), 4);
        assert_scaled_matrices_match_ruiz(&lp, &model);

        assert_eq!(model.scaled_obj().len(), 2);
        assert_eq!(model.scaled_col_lb().len(), 2);
        assert_eq!(model.scaled_col_ub().len(), 2);
        assert_eq!(model.scaled_row_lhs().len(), 2);
        assert_eq!(model.scaled_row_rhs().len(), 2);
        assert!(model.scaled_col_ub()[1].is_infinite());
        assert!(model.scaled_row_lhs()[0].is_infinite());
        assert!(model.scaled_row_rhs()[1].is_infinite());
    }

    #[test]
    fn from_lp_with_scaling_false_uses_unit_scales() {
        let lp = sample_ill_conditioned_lp();
        let unscaled = ScaledLpModel::from_lp_with_scaling(&lp, false);

        assert!(!unscaled.use_scaling());
        assert_eq!(unscaled.row_scale(), &[1.0, 1.0]);
        assert_eq!(unscaled.col_scale(), &[1.0, 1.0]);
        assert_eq!(unscaled.col_vals(), unscaled.orig_col_vals());
        assert_eq!(unscaled.scaled_obj(), unscaled.orig_obj());
        assert_eq!(unscaled.scaled_col_lb(), unscaled.orig_col_lb());
        assert_eq!(unscaled.scaled_col_ub(), unscaled.orig_col_ub());
        assert_eq!(unscaled.scaled_row_lhs(), unscaled.orig_row_lhs());
        assert_eq!(unscaled.scaled_row_rhs(), unscaled.orig_row_rhs());
    }
}
