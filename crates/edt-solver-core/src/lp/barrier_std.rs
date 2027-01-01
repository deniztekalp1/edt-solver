//! Standard-form LP conversion (`min c^T x s.t. A x = b, 0 <= x <= u`) and
//! unscaled primal/dual recovery for the interior-point barrier solver.

use super::{BarrierPoint, FIXED_TOL};
use crate::lp::model::ScaledLpModel;
use crate::lp::{LpProblem, clamp_row_dual};

#[derive(Debug, Clone, Copy)]
enum ColTransform {
    Fixed(f64),
    Shifted { idx: usize, lb: f64 },
    Flipped { idx: usize, ub: f64 },
    Boxed { idx: usize, lb: f64 },
    Free { pos: usize, neg: usize },
}

#[derive(Debug, Clone)]
pub(super) struct StdCsc {
    pub(super) starts: Vec<usize>,
    pub(super) rows: Vec<usize>,
    pub(super) vals: Vec<f64>,
}

#[derive(Debug, Clone)]
pub(super) struct StdFormLp {
    pub(super) m: usize,
    pub(super) n: usize,
    pub(super) mat: StdCsc,
    pub(super) cost: Vec<f64>,
    pub(super) rhs: Vec<f64>,
    pub(super) upper: Vec<f64>,
    pub(super) n_boxed: usize,
    pub(super) scales: (f64, f64),
    col_map: Vec<ColTransform>,
    orig_row_to_std: Vec<Option<usize>>,
}

struct StdBuilder {
    mat: StdCsc,
    cost: Vec<f64>,
    upper: Vec<f64>,
    n_boxed: usize,
}

impl StdBuilder {
    fn with_capacity(est_cols: usize, est_nnz: usize) -> Self {
        let mut starts = Vec::with_capacity(est_cols + 1);
        starts.push(0);
        Self {
            mat: StdCsc {
                starts,
                rows: Vec::with_capacity(est_nnz),
                vals: Vec::with_capacity(est_nnz),
            },
            cost: Vec::with_capacity(est_cols),
            upper: Vec::with_capacity(est_cols),
            n_boxed: 0,
        }
    }

    fn finish_col(&mut self, c_val: f64, u_val: f64) -> usize {
        let idx = self.cost.len();
        self.mat.starts.push(self.mat.rows.len());
        self.cost.push(c_val);
        self.upper.push(u_val);
        if u_val.is_finite() {
            self.n_boxed += 1;
        }
        idx
    }

    fn push_scaled_col(
        &mut self,
        orig_row_to_std: &[Option<usize>],
        rows: &[usize],
        vals: &[f64],
        sign: f64,
        c_val: f64,
        u_val: f64,
    ) -> usize {
        for (&r, &v) in rows.iter().zip(vals) {
            if let Some(sr) = orig_row_to_std[r] {
                self.mat.rows.push(sr);
                self.mat.vals.push(sign * v);
            }
        }
        self.finish_col(c_val, u_val)
    }

    fn push_singleton(&mut self, row: usize, val: f64, u_val: f64) {
        self.mat.rows.push(row);
        self.mat.vals.push(val);
        self.finish_col(0.0, u_val);
    }
}

impl StdFormLp {
    #[inline]
    pub(super) fn is_boxed(&self, j: usize) -> bool {
        self.upper[j].is_finite()
    }

    pub(super) fn from_scaled(model: &ScaledLpModel) -> Option<Self> {
        if model.num_rows() == 0 || model.trivially_infeasible() {
            return None;
        }
        let (orig_row_to_std, std_to_orig_row) = build_row_map(model)?;
        let m = std_to_orig_row.len();
        let mut b = StdBuilder::with_capacity(model.num_cols() + m, model.nnz() + m);
        let mut row_shift = vec![0.0_f64; m];
        let col_map = convert_structural_cols(model, &orig_row_to_std, &mut b, &mut row_shift)?;
        let mut rhs = append_row_slacks(model, &std_to_orig_row, &row_shift, &mut b);
        let n = b.cost.len();
        if n == 0 {
            return None;
        }
        let scales = normalize_rhs_and_cost(&mut rhs, &mut b.upper, &mut b.cost);
        Some(Self {
            m,
            n,
            mat: b.mat,
            cost: b.cost,
            rhs,
            upper: b.upper,
            n_boxed: b.n_boxed,
            scales,
            col_map,
            orig_row_to_std,
        })
    }

    pub(super) fn matvec_a(&self, x: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for (j, &xj) in x.iter().enumerate() {
            if xj != 0.0 {
                for pos in self.mat.starts[j]..self.mat.starts[j + 1] {
                    out[self.mat.rows[pos]] += self.mat.vals[pos] * xj;
                }
            }
        }
    }

    pub(super) fn matvec_at(&self, y: &[f64], out: &mut [f64]) {
        for (j, slot) in out.iter_mut().enumerate() {
            let mut sum = 0.0_f64;
            for pos in self.mat.starts[j]..self.mat.starts[j + 1] {
                sum += self.mat.vals[pos] * y[self.mat.rows[pos]];
            }
            *slot = sum;
        }
    }

    pub(super) fn recover_point(
        &self,
        lp: &LpProblem,
        model: &ScaledLpModel,
        x_norm: &[f64],
        y_norm: &[f64],
    ) -> BarrierPoint {
        let (b_scale, c_scale) = self.scales;
        let primal: Vec<f64> = self
            .col_map
            .iter()
            .enumerate()
            .map(|(j, &t)| {
                let x_hat = match t {
                    ColTransform::Fixed(lb) => lb,
                    ColTransform::Shifted { idx, lb } | ColTransform::Boxed { idx, lb } => {
                        lb + x_norm[idx] * b_scale
                    }
                    ColTransform::Flipped { idx, ub } => ub - x_norm[idx] * b_scale,
                    ColTransform::Free { pos, neg } => (x_norm[pos] - x_norm[neg]) * b_scale,
                };
                (x_hat * model.col_scale()[j]).clamp(lp.col_lb[j], lp.col_ub[j])
            })
            .collect();

        let row_duals: Vec<f64> = (0..lp.num_rows)
            .map(|r| {
                self.orig_row_to_std[r].map_or(0.0, |sr| {
                    clamp_row_dual(
                        y_norm[sr] * c_scale * model.row_scale()[r],
                        lp.row_lhs[r],
                        lp.row_rhs[r],
                    )
                })
            })
            .collect();

        let reduced_costs: Vec<f64> = (0..lp.num_cols)
            .map(|j| {
                let dot: f64 = (lp.col_starts[j]..lp.col_starts[j + 1])
                    .map(|p| lp.col_vals[p] * row_duals[lp.col_rows[p]])
                    .sum();
                lp.obj[j] - dot
            })
            .collect();

        BarrierPoint {
            primal,
            row_duals,
            reduced_costs,
        }
    }
}

fn build_row_map(model: &ScaledLpModel) -> Option<(Vec<Option<usize>>, Vec<usize>)> {
    let orig_m = model.num_rows();
    let mut orig_row_to_std = vec![None; orig_m];
    let mut std_to_orig = Vec::with_capacity(orig_m);
    for (r, (&lhs, &rhs)) in model
        .scaled_row_lhs()
        .iter()
        .zip(model.scaled_row_rhs())
        .enumerate()
    {
        if lhs > rhs + 1e-9 {
            return None;
        }
        if lhs.is_finite() || rhs.is_finite() {
            orig_row_to_std[r] = Some(std_to_orig.len());
            std_to_orig.push(r);
        }
    }
    (!std_to_orig.is_empty()).then_some((orig_row_to_std, std_to_orig))
}

fn convert_structural_cols(
    model: &ScaledLpModel,
    orig_row_to_std: &[Option<usize>],
    b: &mut StdBuilder,
    row_shift: &mut [f64],
) -> Option<Vec<ColTransform>> {
    let mut col_map = Vec::with_capacity(model.num_cols());
    for j in 0..model.num_cols() {
        let (lb, ub) = (model.scaled_col_lb()[j], model.scaled_col_ub()[j]);
        if lb > ub + 1e-9 {
            return None;
        }
        let c_j = model.scaled_obj()[j];
        let (s, e) = (model.col_starts()[j], model.col_starts()[j + 1]);
        let (rows_j, vals_j) = (&model.col_rows()[s..e], &model.col_vals()[s..e]);

        let transform = match (lb.is_finite(), ub.is_finite()) {
            (true, true) if (ub - lb).abs() <= FIXED_TOL => {
                accumulate_shift(orig_row_to_std, rows_j, vals_j, lb, row_shift);
                ColTransform::Fixed(lb)
            }
            (true, true) => {
                accumulate_shift(orig_row_to_std, rows_j, vals_j, lb, row_shift);
                let idx = b.push_scaled_col(orig_row_to_std, rows_j, vals_j, 1.0, c_j, ub - lb);
                ColTransform::Boxed { idx, lb }
            }
            (true, false) => {
                accumulate_shift(orig_row_to_std, rows_j, vals_j, lb, row_shift);
                let idx =
                    b.push_scaled_col(orig_row_to_std, rows_j, vals_j, 1.0, c_j, f64::INFINITY);
                ColTransform::Shifted { idx, lb }
            }
            (false, true) => {
                accumulate_shift(orig_row_to_std, rows_j, vals_j, ub, row_shift);
                let idx =
                    b.push_scaled_col(orig_row_to_std, rows_j, vals_j, -1.0, -c_j, f64::INFINITY);
                ColTransform::Flipped { idx, ub }
            }
            (false, false) => {
                let pos =
                    b.push_scaled_col(orig_row_to_std, rows_j, vals_j, 1.0, c_j, f64::INFINITY);
                let neg =
                    b.push_scaled_col(orig_row_to_std, rows_j, vals_j, -1.0, -c_j, f64::INFINITY);
                ColTransform::Free { pos, neg }
            }
        };
        col_map.push(transform);
    }
    Some(col_map)
}

fn append_row_slacks(
    model: &ScaledLpModel,
    std_to_orig: &[usize],
    row_shift: &[f64],
    b: &mut StdBuilder,
) -> Vec<f64> {
    let mut rhs = vec![0.0_f64; std_to_orig.len()];
    for (sr, &orig_r) in std_to_orig.iter().enumerate() {
        let (r_lhs, r_rhs) = (
            model.scaled_row_lhs()[orig_r],
            model.scaled_row_rhs()[orig_r],
        );
        match (r_lhs.is_finite(), r_rhs.is_finite()) {
            (true, true) if (r_rhs - r_lhs).abs() <= FIXED_TOL => {
                rhs[sr] = r_lhs - row_shift[sr];
            }
            (false, true) => {
                rhs[sr] = r_rhs - row_shift[sr];
                b.push_singleton(sr, 1.0, f64::INFINITY);
            }
            (true, false) => {
                rhs[sr] = r_lhs - row_shift[sr];
                b.push_singleton(sr, -1.0, f64::INFINITY);
            }
            (true, true) => {
                rhs[sr] = r_lhs - row_shift[sr];
                b.push_singleton(sr, -1.0, r_rhs - r_lhs);
            }
            (false, false) => {}
        }
    }
    rhs
}

fn normalize_rhs_and_cost(rhs: &mut [f64], upper: &mut [f64], cost: &mut [f64]) -> (f64, f64) {
    let b_scale = rhs
        .iter()
        .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
        .clamp(1.0, 1e12);
    let c_scale = cost
        .iter()
        .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
        .clamp(1.0, 1e12);
    if b_scale > 1.0 {
        let inv_b = 1.0 / b_scale;
        for v in rhs.iter_mut() {
            *v *= inv_b;
        }
        for u in upper.iter_mut() {
            if u.is_finite() {
                *u *= inv_b;
            }
        }
    }
    if c_scale > 1.0 {
        let inv_c = 1.0 / c_scale;
        for c in cost.iter_mut() {
            *c *= inv_c;
        }
    }
    (b_scale, c_scale)
}

fn accumulate_shift(
    orig_row_to_std: &[Option<usize>],
    rows: &[usize],
    vals: &[f64],
    shift: f64,
    row_shift: &mut [f64],
) {
    if shift == 0.0 {
        return;
    }
    for (&r, &v) in rows.iter().zip(vals) {
        if let Some(sr) = orig_row_to_std[r] {
            row_shift[sr] += v * shift;
        }
    }
}
