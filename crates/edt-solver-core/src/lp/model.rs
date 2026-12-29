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

/// Immutable LP problem data and Ruiz-scaled sparse CSC/CSR matrices (`A_hat = R A C`).
#[derive(Debug, Clone)]
pub struct ScaledLpModel {
    orig_sense: ObjSense,
    min_obj_offset: f64,
    trivially_infeasible: bool,

    orig_obj: Vec<f64>,
    orig_col_lb: Vec<f64>,
    orig_col_ub: Vec<f64>,
    orig_row_lhs: Vec<f64>,
    orig_row_rhs: Vec<f64>,

    row_scale: Vec<f64>,
    col_scale: Vec<f64>,
    use_scaling: bool,

    num_rows: usize,
    num_cols: usize,
    num_total: usize,

    // Sparse CSC structure (shared by unscaled `orig_col_vals` and scaled `col_vals`).
    col_starts: Vec<usize>,
    col_rows: Vec<usize>,
    orig_col_vals: Vec<f64>,
    col_vals: Vec<f64>,

    // Sparse CSR matrix (unscaled `orig_row_vals` and Ruiz-scaled `row_vals`).
    row_starts: Vec<usize>,
    row_cols: Vec<u32>,
    orig_row_vals: Vec<f64>,
    row_vals: Vec<f64>,

    // Unperturbed base scaled costs and initial scaled bounds for `num_total = n + m`.
    base_cost: Vec<f64>,
    base_max_abs_cost: f64,
    base_lb: Vec<f64>,
    base_ub: Vec<f64>,

    // Immutable metadata for zero-branch safe dual evaluation.
    all_orig_vals_finite_nz: bool,
    nonzero_obj_cols: Vec<u32>,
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
        let vec_f64 = self.orig_obj.len()
            + self.orig_col_lb.len()
            + self.orig_col_ub.len()
            + self.orig_row_lhs.len()
            + self.orig_row_rhs.len()
            + self.row_scale.len()
            + self.col_scale.len()
            + self.orig_col_vals.len()
            + self.col_vals.len()
            + self.row_vals.len()
            + self.base_cost.len()
            + self.base_lb.len()
            + self.base_ub.len();
        let vec_usize = self.col_starts.len() + self.col_rows.len() + self.row_starts.len();
        std::mem::size_of::<Self>()
            + vec_f64 * f64_sz
            + vec_usize * usize_sz
            + (self.row_cols.len() + self.nonzero_obj_cols.len()) * std::mem::size_of::<u32>()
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
        let all_orig_vals_finite_nz = lp.col_vals.iter().all(|v| v.is_finite() && *v != 0.0)
            && lp.row_vals.iter().all(|v| v.is_finite() && *v != 0.0);
        let nonzero_obj_cols: Vec<u32> = lp
            .obj
            .iter()
            .enumerate()
            .filter_map(|(j, &c)| (c != 0.0 || !c.is_finite()).then_some(j as u32))
            .collect();

        Arc::new(Self {
            orig_sense: lp.orig_sense,
            min_obj_offset: lp.min_obj_offset,
            trivially_infeasible: lp.trivially_infeasible,
            orig_obj: lp.obj.clone(),
            orig_col_lb: lp.col_lb.clone(),
            orig_col_ub: lp.col_ub.clone(),
            orig_row_lhs: lp.row_lhs.clone(),
            orig_row_rhs: lp.row_rhs.clone(),
            row_scale,
            col_scale,
            use_scaling,
            num_rows,
            num_cols,
            num_total,
            col_starts: lp.col_starts.clone(),
            col_rows: lp.col_rows.clone(),
            orig_col_vals: lp.col_vals.clone(),
            col_vals,
            row_starts: lp.row_starts.clone(),
            row_cols: lp.row_cols.iter().map(|&c| c as u32).collect(),
            orig_row_vals: lp.row_vals.clone(),
            row_vals,
            base_cost,
            base_max_abs_cost,
            base_lb,
            base_ub,
            all_orig_vals_finite_nz,
            nonzero_obj_cols,
        })
    }

    /// Original problem objective sense (`Minimize` or `Maximize`).
    #[inline]
    #[must_use]
    pub const fn orig_sense(&self) -> ObjSense {
        self.orig_sense
    }

    /// Objective offset in minimization canonical form.
    #[inline]
    #[must_use]
    pub const fn min_obj_offset(&self) -> f64 {
        self.min_obj_offset
    }

    /// Whether an empty row was already infeasible during LP construction.
    #[inline]
    #[must_use]
    pub const fn trivially_infeasible(&self) -> bool {
        self.trivially_infeasible
    }

    /// Whether Ruiz equilibration scaling was requested when building this model.
    #[inline]
    #[must_use]
    pub const fn use_scaling(&self) -> bool {
        self.use_scaling
    }

    /// Number of linear constraint rows `m`.
    #[inline]
    #[must_use]
    pub const fn num_rows(&self) -> usize {
        self.num_rows
    }

    /// Number of structural columns `n`.
    #[inline]
    #[must_use]
    pub const fn num_cols(&self) -> usize {
        self.num_cols
    }

    /// Total simplex variables `n + m` (structural columns plus logical row slacks).
    #[inline]
    #[must_use]
    pub const fn num_total(&self) -> usize {
        self.num_total
    }

    /// Number of stored matrix nonzeros.
    #[inline]
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.row_vals.len()
    }

    /// Unscaled minimization-canonical objective coefficients (`len == num_cols`).
    #[inline]
    #[must_use]
    pub fn orig_obj(&self) -> &[f64] {
        &self.orig_obj
    }

    /// Initial unscaled structural lower bounds (`len == num_cols`).
    #[inline]
    #[must_use]
    pub fn orig_col_lb(&self) -> &[f64] {
        &self.orig_col_lb
    }

    /// Initial unscaled structural upper bounds (`len == num_cols`).
    #[inline]
    #[must_use]
    pub fn orig_col_ub(&self) -> &[f64] {
        &self.orig_col_ub
    }

    /// Unscaled constraint lower bounds `row_lhs` (`len == num_rows`).
    #[inline]
    #[must_use]
    pub fn orig_row_lhs(&self) -> &[f64] {
        &self.orig_row_lhs
    }

    /// Unscaled constraint upper bounds `row_rhs` (`len == num_rows`).
    #[inline]
    #[must_use]
    pub fn orig_row_rhs(&self) -> &[f64] {
        &self.orig_row_rhs
    }

    /// Unscaled CSC nonzero values (aligned with [`Self::col_starts`] and [`Self::col_rows`]).
    #[inline]
    #[must_use]
    pub fn orig_col_vals(&self) -> &[f64] {
        &self.orig_col_vals
    }

    /// Unscaled CSR nonzero values (aligned with [`Self::row_starts`] and [`Self::row_cols`]).
    #[inline]
    #[must_use]
    pub fn orig_row_vals(&self) -> &[f64] {
        &self.orig_row_vals
    }

    /// Power-of-two Ruiz row scaling factors `R` (`len == num_rows`).
    #[inline]
    #[must_use]
    pub fn row_scale(&self) -> &[f64] {
        &self.row_scale
    }

    /// Power-of-two Ruiz column scaling factors `C` (`len == num_cols`).
    #[inline]
    #[must_use]
    pub fn col_scale(&self) -> &[f64] {
        &self.col_scale
    }

    /// CSC column pointer array (`len == num_cols + 1`).
    #[inline]
    #[must_use]
    pub fn col_starts(&self) -> &[usize] {
        &self.col_starts
    }

    /// CSC row index array (`len == nnz`).
    #[inline]
    #[must_use]
    pub fn col_rows(&self) -> &[usize] {
        &self.col_rows
    }

    /// Ruiz-scaled CSC nonzero values `A_hat = R A C` (`len == nnz`).
    #[inline]
    #[must_use]
    pub fn col_vals(&self) -> &[f64] {
        &self.col_vals
    }

    /// CSR row pointer array (`len == num_rows + 1`).
    #[inline]
    #[must_use]
    pub fn row_starts(&self) -> &[usize] {
        &self.row_starts
    }

    /// CSR column index array (`len == nnz`, 32-bit indices for half memory traffic).
    #[inline]
    #[must_use]
    pub fn row_cols(&self) -> &[u32] {
        &self.row_cols
    }

    /// Ruiz-scaled CSR nonzero values `A_hat = R A C` (`len == nnz`).
    #[inline]
    #[must_use]
    pub fn row_vals(&self) -> &[f64] {
        &self.row_vals
    }

    /// Unperturbed scaled simplex costs for all `num_total = n + m` variables.
    #[inline]
    #[must_use]
    pub fn base_cost(&self) -> &[f64] {
        &self.base_cost
    }

    /// Unperturbed scaled structural objective coefficients (`len == num_cols`).
    #[inline]
    #[must_use]
    pub fn scaled_obj(&self) -> &[f64] {
        &self.base_cost[..self.num_cols]
    }

    /// `max(1.0, ||scaled_obj||_inf)` used for scaling dual tolerances and perturbations.
    #[inline]
    #[must_use]
    pub const fn base_max_abs_cost(&self) -> f64 {
        self.base_max_abs_cost
    }

    /// Initial scaled lower bounds for all `num_total = n + m` variables.
    #[inline]
    #[must_use]
    pub fn base_lb(&self) -> &[f64] {
        &self.base_lb
    }

    /// Initial scaled upper bounds for all `num_total = n + m` variables.
    #[inline]
    #[must_use]
    pub fn base_ub(&self) -> &[f64] {
        &self.base_ub
    }

    /// Whether every unscaled matrix entry in CSC/CSR is finite and nonzero.
    #[inline]
    #[must_use]
    pub const fn all_orig_vals_finite_nz(&self) -> bool {
        self.all_orig_vals_finite_nz
    }

    /// Structural column indices whose unscaled objective coefficient is nonzero or non-finite.
    #[inline]
    #[must_use]
    pub fn nonzero_obj_cols(&self) -> &[u32] {
        &self.nonzero_obj_cols
    }

    /// Initial scaled structural lower bounds (`len == num_cols`).
    #[inline]
    #[must_use]
    pub fn scaled_col_lb(&self) -> &[f64] {
        &self.base_lb[..self.num_cols]
    }

    /// Initial scaled structural upper bounds (`len == num_cols`).
    #[inline]
    #[must_use]
    pub fn scaled_col_ub(&self) -> &[f64] {
        &self.base_ub[..self.num_cols]
    }

    /// Scaled constraint lower bounds `R * row_lhs` (`len == num_rows`).
    #[inline]
    #[must_use]
    pub fn scaled_row_lhs(&self) -> &[f64] {
        &self.base_lb[self.num_cols..]
    }

    /// Scaled constraint upper bounds `R * row_rhs` (`len == num_rows`).
    #[inline]
    #[must_use]
    pub fn scaled_row_rhs(&self) -> &[f64] {
        &self.base_ub[self.num_cols..]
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

        // Every Ruiz factor must be an exact power of two.
        for &s in model.row_scale().iter().chain(model.col_scale().iter()) {
            assert!(s.is_finite() && s > 0.0);
            let exp = s.log2();
            assert!((exp - exp.round()).abs() < 1e-15, "non-pow2 scale {s}");
        }

        // Verify CSC and CSR scaled values agree with R * A * C.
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

        // Verify scaled objective & bounds slices.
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
