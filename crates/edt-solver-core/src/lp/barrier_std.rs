use crate::lp::model::ScaledLpModel;
use crate::lp::{LpProblem, clamp_row_dual};

const FIXED_TOL: f64 = 1e-12;

#[derive(Debug, Clone, Copy)]
pub(crate) enum ColTransform {
    Fixed(f64),
    Shifted { idx: usize, lb: f64 },
    Flipped { idx: usize, ub: f64 },
    Boxed { idx: usize, lb: f64 },
    Free { pos: usize, neg: usize },
}

#[derive(Debug, Clone)]
pub struct BarrierPoint {
    pub primal: Vec<f64>,
    pub row_duals: Vec<f64>,
    pub reduced_costs: Vec<f64>,
}

#[derive(Debug, Clone)]
pub(crate) struct StdFormLp {
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) col_starts: Vec<usize>,
    pub(crate) col_rows: Vec<usize>,
    pub(crate) col_vals: Vec<f64>,
    pub(crate) cost: Vec<f64>,
    pub(crate) rhs: Vec<f64>,
    pub(crate) upper: Vec<f64>,
    pub(crate) has_upper: Vec<bool>,
    pub(crate) n_boxed: usize,
    pub(crate) b_scale: f64,
    pub(crate) c_scale: f64,
    pub(crate) col_map: Vec<ColTransform>,
    pub(crate) orig_row_to_std: Vec<Option<usize>>,
}

struct StdBuilder {
    col_starts: Vec<usize>,
    col_rows: Vec<usize>,
    col_vals: Vec<f64>,
    cost: Vec<f64>,
    upper: Vec<f64>,
    has_upper: Vec<bool>,
    n_boxed: usize,
}

impl StdBuilder {
    fn with_capacity(est_cols: usize, est_nnz: usize) -> Self {
        Self {
            col_starts: Vec::with_capacity(est_cols + 1),
            col_rows: Vec::with_capacity(est_nnz),
            col_vals: Vec::with_capacity(est_nnz),
            cost: Vec::with_capacity(est_cols),
            upper: Vec::with_capacity(est_cols),
            has_upper: Vec::with_capacity(est_cols),
            n_boxed: 0,
        }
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
        let idx = self.cost.len();
        for (&r, &v) in rows.iter().zip(vals) {
            if let Some(sr) = orig_row_to_std[r] {
                self.col_rows.push(sr);
                self.col_vals.push(sign * v);
            }
        }
        self.col_starts.push(self.col_rows.len());
        self.cost.push(c_val);
        self.upper.push(u_val);
        let boxed = u_val.is_finite();
        self.has_upper.push(boxed);
        if boxed {
            self.n_boxed += 1;
        }
        idx
    }

    fn push_singleton(&mut self, row: usize, val: f64, u_val: f64) {
        self.col_rows.push(row);
        self.col_vals.push(val);
        self.col_starts.push(self.col_rows.len());
        self.cost.push(0.0);
        self.upper.push(u_val);
        let boxed = u_val.is_finite();
        self.has_upper.push(boxed);
        if boxed {
            self.n_boxed += 1;
        }
    }
}

impl StdFormLp {
    pub(crate) fn from_scaled(model: &ScaledLpModel) -> Option<Self> {
        if model.num_rows() == 0 || model.trivially_infeasible() {
            return None;
        }
        let (orig_row_to_std, std_to_orig_row) = build_row_map(model)?;
        let m = std_to_orig_row.len();
        let mut b = StdBuilder::with_capacity(model.num_cols() + m, model.nnz() + m);
        b.col_starts.push(0);
        let mut row_shift = vec![0.0_f64; m];
        let col_map = convert_structural_cols(model, &orig_row_to_std, &mut b, &mut row_shift)?;
        let mut rhs = append_row_slacks(model, &std_to_orig_row, &row_shift, &mut b);
        let n = b.cost.len();
        if n == 0 {
            return None;
        }
        let (b_scale, c_scale) =
            normalize_rhs_and_cost(&mut rhs, &mut b.upper, &b.has_upper, &mut b.cost);

        Some(Self {
            m,
            n,
            col_starts: b.col_starts,
            col_rows: b.col_rows,
            col_vals: b.col_vals,
            cost: b.cost,
            rhs,
            upper: b.upper,
            has_upper: b.has_upper,
            n_boxed: b.n_boxed,
            b_scale,
            c_scale,
            col_map,
            orig_row_to_std,
        })
    }

    pub(crate) fn matvec_a(&self, x: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for (j, &xj) in x.iter().enumerate() {
            if xj != 0.0 {
                for pos in self.col_starts[j]..self.col_starts[j + 1] {
                    out[self.col_rows[pos]] += self.col_vals[pos] * xj;
                }
            }
        }
    }

    pub(crate) fn matvec_at(&self, y: &[f64], out: &mut [f64]) {
        for (j, slot) in out.iter_mut().enumerate() {
            let mut sum = 0.0_f64;
            for pos in self.col_starts[j]..self.col_starts[j + 1] {
                sum += self.col_vals[pos] * y[self.col_rows[pos]];
            }
            *slot = sum;
        }
    }

    pub(crate) fn recover_point(
        &self,
        lp: &LpProblem,
        model: &ScaledLpModel,
        x_norm: &[f64],
        y_norm: &[f64],
    ) -> BarrierPoint {
        let orig_n = lp.num_cols;
        let orig_m = lp.num_rows;
        let mut primal = vec![0.0_f64; orig_n];
        for (j, &t) in self.col_map.iter().enumerate() {
            let x_hat = match t {
                ColTransform::Fixed(lb) => lb,
                ColTransform::Shifted { idx, lb } | ColTransform::Boxed { idx, lb } => {
                    lb + x_norm[idx] * self.b_scale
                }
                ColTransform::Flipped { idx, ub } => ub - x_norm[idx] * self.b_scale,
                ColTransform::Free { pos, neg } => (x_norm[pos] - x_norm[neg]) * self.b_scale,
            };
            let raw = x_hat * model.col_scale()[j];
            primal[j] = raw.clamp(lp.col_lb[j], lp.col_ub[j]);
        }

        let mut row_duals = vec![0.0_f64; orig_m];
        for r in 0..orig_m {
            if let Some(sr) = self.orig_row_to_std[r] {
                let raw_y = y_norm[sr] * self.c_scale * model.row_scale()[r];
                row_duals[r] = clamp_row_dual(raw_y, lp.row_lhs[r], lp.row_rhs[r]);
            }
        }

        let mut reduced_costs = vec![0.0_f64; orig_n];
        for j in 0..orig_n {
            let mut dot = 0.0_f64;
            for pos in lp.col_starts[j]..lp.col_starts[j + 1] {
                dot += lp.col_vals[pos] * row_duals[lp.col_rows[pos]];
            }
            reduced_costs[j] = lp.obj[j] - dot;
        }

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
        if !lhs.is_finite() && !rhs.is_finite() {
            continue;
        }
        orig_row_to_std[r] = Some(std_to_orig.len());
        std_to_orig.push(r);
    }
    (!std_to_orig.is_empty()).then_some((orig_row_to_std, std_to_orig))
}

fn convert_structural_cols(
    model: &ScaledLpModel,
    orig_row_to_std: &[Option<usize>],
    b: &mut StdBuilder,
    row_shift: &mut [f64],
) -> Option<Vec<ColTransform>> {
    let orig_n = model.num_cols();
    let mut col_map = Vec::with_capacity(orig_n);
    for j in 0..orig_n {
        let lb = model.scaled_col_lb()[j];
        let ub = model.scaled_col_ub()[j];
        if lb > ub + 1e-9 {
            return None;
        }
        let c_j = model.scaled_obj()[j];
        let s = model.col_starts()[j];
        let e = model.col_starts()[j + 1];
        let rows_j = &model.col_rows()[s..e];
        let vals_j = &model.col_vals()[s..e];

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
        let r_lhs = model.scaled_row_lhs()[orig_r];
        let r_rhs = model.scaled_row_rhs()[orig_r];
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

fn normalize_rhs_and_cost(
    rhs: &mut [f64],
    upper: &mut [f64],
    has_upper: &[bool],
    cost: &mut [f64],
) -> (f64, f64) {
    let b_norm = rhs.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let b_scale = if b_norm > 1.0 {
        b_norm.clamp(1.0, 1e12)
    } else {
        1.0
    };
    let c_norm = cost.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let c_scale = if c_norm > 1.0 {
        c_norm.clamp(1.0, 1e12)
    } else {
        1.0
    };
    if b_scale > 1.0 {
        let inv_b = 1.0 / b_scale;
        for v in rhs.iter_mut() {
            *v *= inv_b;
        }
        for (u, &boxed) in upper.iter_mut().zip(has_upper) {
            if boxed {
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
