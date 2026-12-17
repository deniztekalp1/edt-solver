use crate::lp::cholesky_sym::{
    MIN_DIAG_FLOOR, NONE, build_normal_adj, build_permuted_csc, csc_to_csr, dense_ldl_factor,
    dense_ldl_solve, extract_dense_csc, split_dense_columns, symbolic_etree_and_l,
};

pub use crate::lp::cholesky_sym::order_mmd;

pub const DEFAULT_MAX_FACTOR_NNZ: usize = 1_500_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CholeskyError {
    FactorTooLarge,
    NumericalFailure,
    InvalidDimensions,
}

#[derive(Debug, Clone, Copy)]
pub struct NormalEqView<'a> {
    pub col_starts: &'a [usize],
    pub col_rows: &'a [usize],
    pub col_vals: &'a [f64],
    pub theta: &'a [f64],
    pub diag_extra: &'a [f64],
    pub reg_d: f64,
}

#[derive(Debug, Clone)]
pub struct SparseCholesky {
    m: usize,
    n_cols: usize,
    perm: Vec<usize>,
    inv_perm: Vec<usize>,
    parent: Vec<usize>,
    l_col_starts: Vec<usize>,
    l_col_rows: Vec<usize>,
    l_col_vals: Vec<f64>,
    d: Vec<f64>,

    sparse_cols: Vec<usize>,
    pa_col_starts: Vec<usize>,
    pa_col_rows: Vec<usize>,
    pa_col_vals: Vec<f64>,
    pa_row_starts: Vec<usize>,
    pa_row_cols: Vec<usize>,
    pa_row_vals: Vec<f64>,

    dense_cols: Vec<usize>,
    d_col_starts: Vec<usize>,
    d_col_rows: Vec<usize>,
    d_col_vals: Vec<f64>,
    woodbury_u: Vec<f64>,
    woodbury_w: Vec<f64>,
    cap_l: Vec<f64>,
    cap_d: Vec<f64>,
    woodbury_valid: bool,

    y_work: Vec<f64>,
    pattern: Vec<usize>,
    branch: Vec<usize>,
    flag: Vec<usize>,
    l_next: Vec<usize>,
    solve_buf: Vec<f64>,
    ref_res: Vec<f64>,
    ref_dx: Vec<f64>,
    ref_atx: Vec<f64>,
    regularized_pivots: usize,
}

impl SparseCholesky {
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.m
    }

    #[must_use]
    pub fn factor_nnz(&self) -> usize {
        self.l_col_rows.len() + self.m
    }

    #[must_use]
    pub fn dense_col_count(&self) -> usize {
        self.dense_cols.len()
    }

    #[must_use]
    pub const fn regularized_pivots(&self) -> usize {
        self.regularized_pivots
    }

    /// Builds symbolic `L D L^T` structure for normal equations `M = A D A^T + reg * I`.
    ///
    /// # Errors
    /// Returns [`CholeskyError::InvalidDimensions`] for malformed CSC input or
    /// [`CholeskyError::FactorTooLarge`] if adjacency or factor fill exceeds `max_factor_nnz`.
    pub fn symbolic_normal_eq(
        m: usize,
        col_starts: &[usize],
        col_rows: &[usize],
        col_vals: &[f64],
        max_factor_nnz: usize,
    ) -> Result<Self, CholeskyError> {
        if col_starts.is_empty() || col_rows.len() != col_vals.len() {
            return Err(CholeskyError::InvalidDimensions);
        }
        let n_cols = col_starts.len() - 1;
        if col_starts[n_cols] != col_rows.len() {
            return Err(CholeskyError::InvalidDimensions);
        }

        let (sparse_cols, dense_cols) = split_dense_columns(m, n_cols, col_starts);
        let adj = build_normal_adj(m, &sparse_cols, col_starts, col_rows, max_factor_nnz)?;
        let perm = order_mmd(m, &adj);
        let mut inv_perm = vec![0usize; m];
        for (pos, &orig) in perm.iter().enumerate() {
            inv_perm[orig] = pos;
        }
        let sym = symbolic_etree_and_l(m, &perm, &inv_perm, &adj, max_factor_nnz)?;
        let (parent, l_col_starts, l_col_rows) = (sym.parent, sym.l_col_starts, sym.l_col_rows);

        let (pa_col_starts, pa_col_rows, pa_col_vals) =
            build_permuted_csc(&sparse_cols, &inv_perm, col_starts, col_rows, col_vals);
        let (pa_row_starts, pa_row_cols, pa_row_vals) =
            csc_to_csr(m, &pa_col_starts, &pa_col_rows, &pa_col_vals);
        let (d_col_starts, d_col_rows, d_col_vals) =
            extract_dense_csc(&dense_cols, col_starts, col_rows, col_vals);

        let l_nnz = l_col_rows.len();
        let k = dense_cols.len();
        crate::work::add((m + l_nnz) as u64);

        Ok(Self {
            m,
            n_cols,
            perm,
            inv_perm,
            parent,
            l_col_starts,
            l_col_rows,
            l_col_vals: vec![0.0; l_nnz],
            d: vec![1.0; m],
            sparse_cols,
            pa_col_starts,
            pa_col_rows,
            pa_col_vals,
            pa_row_starts,
            pa_row_cols,
            pa_row_vals,
            dense_cols,
            d_col_starts,
            d_col_rows,
            d_col_vals,
            woodbury_u: vec![0.0; k * m],
            woodbury_w: vec![0.0; k * m],
            cap_l: vec![0.0; k * k],
            cap_d: vec![1.0; k],
            woodbury_valid: false,
            y_work: vec![0.0; m],
            pattern: vec![0usize; m],
            branch: Vec::with_capacity(m),
            flag: vec![NONE; m],
            l_next: vec![0usize; m],
            solve_buf: vec![0.0; m],
            ref_res: vec![0.0; m],
            ref_dx: vec![0.0; m],
            ref_atx: vec![0.0; n_cols],
            regularized_pivots: 0,
        })
    }

    /// Builds symbolic `L D L^T` structure directly from a symmetric adjacency graph.
    ///
    /// # Errors
    /// Returns [`CholeskyError::FactorTooLarge`] if factor fill exceeds `max_factor_nnz`.
    pub fn symbolic_from_adj(
        m: usize,
        adj: &[Vec<usize>],
        max_factor_nnz: usize,
    ) -> Result<Self, CholeskyError> {
        if adj.len() != m {
            return Err(CholeskyError::InvalidDimensions);
        }
        let perm = order_mmd(m, adj);
        let mut inv_perm = vec![0usize; m];
        for (pos, &orig) in perm.iter().enumerate() {
            inv_perm[orig] = pos;
        }
        let sym = symbolic_etree_and_l(m, &perm, &inv_perm, adj, max_factor_nnz)?;
        let (parent, l_col_starts, l_col_rows) = (sym.parent, sym.l_col_starts, sym.l_col_rows);
        let l_nnz = l_col_rows.len();
        crate::work::add((m + l_nnz) as u64);

        Ok(Self {
            m,
            n_cols: 0,
            perm,
            inv_perm,
            parent,
            l_col_starts,
            l_col_rows,
            l_col_vals: vec![0.0; l_nnz],
            d: vec![1.0; m],
            sparse_cols: Vec::new(),
            pa_col_starts: vec![0],
            pa_col_rows: Vec::new(),
            pa_col_vals: Vec::new(),
            pa_row_starts: vec![0; m + 1],
            pa_row_cols: Vec::new(),
            pa_row_vals: Vec::new(),
            dense_cols: Vec::new(),
            d_col_starts: vec![0],
            d_col_rows: Vec::new(),
            d_col_vals: Vec::new(),
            woodbury_u: Vec::new(),
            woodbury_w: Vec::new(),
            cap_l: Vec::new(),
            cap_d: Vec::new(),
            woodbury_valid: false,
            y_work: vec![0.0; m],
            pattern: vec![0usize; m],
            branch: Vec::with_capacity(m),
            flag: vec![NONE; m],
            l_next: vec![0usize; m],
            solve_buf: vec![0.0; m],
            ref_res: vec![0.0; m],
            ref_dx: vec![0.0; m],
            ref_atx: Vec::new(),
            regularized_pivots: 0,
        })
    }

    /// Factorizes `M = A diag(theta) A^T + diag(diag_extra) + reg_d * I`.
    ///
    /// # Errors
    /// Returns [`CholeskyError::InvalidDimensions`] or [`CholeskyError::NumericalFailure`].
    pub fn factor_normal_eq(
        &mut self,
        theta: &[f64],
        diag_extra: &[f64],
        reg_d: f64,
    ) -> Result<(), CholeskyError> {
        if theta.len() != self.n_cols || diag_extra.len() != self.m {
            return Err(CholeskyError::InvalidDimensions);
        }
        self.regularized_pivots = 0;
        self.woodbury_valid = false;
        self.y_work.fill(0.0);
        self.flag.fill(NONE);
        self.l_next.copy_from_slice(&self.l_col_starts[..self.m]);

        let mut flops = 0u64;
        for k in 0..self.m {
            let orig_r = self.perm[k];
            let mut top = self.m;
            self.flag[k] = k;
            self.y_work[k] = diag_extra[orig_r] + reg_d;

            for pos in self.pa_row_starts[k]..self.pa_row_starts[k + 1] {
                let s_col = self.pa_row_cols[pos];
                let orig_col = self.sparse_cols[s_col];
                let scale = theta[orig_col] * self.pa_row_vals[pos];
                for p in self.pa_col_starts[s_col]..self.pa_col_starts[s_col + 1] {
                    let i = self.pa_col_rows[p];
                    if i > k {
                        break;
                    }
                    self.y_work[i] += scale * self.pa_col_vals[p];
                    if i < k && self.flag[i] != k {
                        top = self.push_etree_branch(i, k, top);
                    }
                }
            }

            flops += self.eliminate_row_k(k, top, reg_d)?;
        }

        crate::work::add(flops.max(self.m as u64));
        if !self.dense_cols.is_empty() {
            self.factor_woodbury(theta)?;
        }
        Ok(())
    }

    /// Factorizes an explicit symmetric matrix given as upper-triangle `(i <= j)` CSC entries.
    ///
    /// # Errors
    /// Returns [`CholeskyError::InvalidDimensions`] or [`CholeskyError::NumericalFailure`].
    pub fn factor_spd_upper(
        &mut self,
        col_starts: &[usize],
        col_rows: &[usize],
        col_vals: &[f64],
        reg_d: f64,
    ) -> Result<(), CholeskyError> {
        if col_starts.len() != self.m + 1 || col_rows.len() != col_vals.len() {
            return Err(CholeskyError::InvalidDimensions);
        }
        let mut p_cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); self.m];
        for j in 0..self.m {
            let pj = self.inv_perm[j];
            for pos in col_starts[j]..col_starts[j + 1] {
                let pi = self.inv_perm[col_rows[pos]];
                let (lo, hi) = if pi <= pj { (pi, pj) } else { (pj, pi) };
                p_cols[hi].push((lo, col_vals[pos]));
            }
        }

        self.regularized_pivots = 0;
        self.woodbury_valid = false;
        self.y_work.fill(0.0);
        self.flag.fill(NONE);
        self.l_next.copy_from_slice(&self.l_col_starts[..self.m]);

        let mut flops = 0u64;
        for (k, entries) in p_cols.iter().enumerate() {
            let mut top = self.m;
            self.flag[k] = k;
            self.y_work[k] = reg_d;
            for &(i, val) in entries {
                self.y_work[i] += val;
                if i < k && self.flag[i] != k {
                    top = self.push_etree_branch(i, k, top);
                }
            }
            flops += self.eliminate_row_k(k, top, reg_d)?;
        }
        crate::work::add(flops.max(self.m as u64));
        Ok(())
    }

    /// Solves `M x = rhs` for the last factorized sparse `L D L^T` matrix (without Woodbury).
    pub fn solve_raw(&mut self, rhs: &[f64], out: &mut [f64]) {
        for (k, &orig) in self.perm.iter().enumerate() {
            self.solve_buf[k] = rhs[orig];
        }
        for j in 0..self.m {
            let wj = self.solve_buf[j];
            if wj != 0.0 {
                for p in self.l_col_starts[j]..self.l_col_starts[j + 1] {
                    self.solve_buf[self.l_col_rows[p]] -= self.l_col_vals[p] * wj;
                }
            }
        }
        for j in 0..self.m {
            self.solve_buf[j] /= self.d[j];
        }
        for j in (0..self.m).rev() {
            let mut sum = self.solve_buf[j];
            for p in self.l_col_starts[j]..self.l_col_starts[j + 1] {
                sum -= self.l_col_vals[p] * self.solve_buf[self.l_col_rows[p]];
            }
            self.solve_buf[j] = sum;
        }
        for (k, &orig) in self.perm.iter().enumerate() {
            out[orig] = self.solve_buf[k];
        }
        crate::work::add((self.m + self.l_col_rows.len()) as u64);
    }

    /// Solves `M x = rhs` including any Woodbury dense-column update.
    pub fn solve_woodbury(&mut self, rhs: &[f64], out: &mut [f64]) {
        self.solve_raw(rhs, out);
        if !self.woodbury_valid || self.dense_cols.is_empty() {
            return;
        }
        let k = self.dense_cols.len();
        let mut z = vec![0.0_f64; k];
        for c in 0..k {
            let col_u = &self.woodbury_u[c * self.m..(c + 1) * self.m];
            let mut dot = 0.0_f64;
            for r in 0..self.m {
                dot += col_u[r] * out[r];
            }
            z[c] = dot;
        }
        dense_ldl_solve(k, &self.cap_l, &self.cap_d, &mut z);
        for (c, &zc) in z.iter().enumerate() {
            if zc != 0.0 {
                let col_w = &self.woodbury_w[c * self.m..(c + 1) * self.m];
                for r in 0..self.m {
                    out[r] -= col_w[r] * zc;
                }
            }
        }
    }

    /// Solves normal equations `M x = rhs` with conditional iterative refinement.
    pub fn solve_normal_eq(&mut self, view: &NormalEqView<'_>, rhs: &[f64], out: &mut [f64]) {
        self.solve_woodbury(rhs, out);
        let rhs_norm = inf_norm(rhs).max(1.0);
        let mut res_norm = self.compute_normal_residual(view, rhs, out);
        if res_norm <= 1e-10 * rhs_norm {
            return;
        }
        for _ in 0..2 {
            let mut dx = std::mem::take(&mut self.ref_dx);
            let res = std::mem::take(&mut self.ref_res);
            self.solve_woodbury(&res, &mut dx);
            self.ref_res = res;
            for (o, &d) in out.iter_mut().zip(&dx) {
                *o += d;
            }
            let next_norm = self.compute_normal_residual(view, rhs, out);
            if next_norm >= res_norm {
                for (o, &d) in out.iter_mut().zip(&dx) {
                    *o -= d;
                }
                self.ref_dx = dx;
                break;
            }
            self.ref_dx = dx;
            res_norm = next_norm;
            if res_norm <= 1e-11 * rhs_norm {
                break;
            }
        }
    }

    fn compute_normal_residual(&mut self, view: &NormalEqView<'_>, rhs: &[f64], x: &[f64]) -> f64 {
        for j in 0..self.n_cols {
            let mut dot = 0.0_f64;
            for pos in view.col_starts[j]..view.col_starts[j + 1] {
                dot += view.col_vals[pos] * x[view.col_rows[pos]];
            }
            self.ref_atx[j] = view.theta[j] * dot;
        }
        for r in 0..self.m {
            self.ref_res[r] = rhs[r] - (view.diag_extra[r] + view.reg_d) * x[r];
        }
        for j in 0..self.n_cols {
            let v = self.ref_atx[j];
            if v != 0.0 {
                for pos in view.col_starts[j]..view.col_starts[j + 1] {
                    self.ref_res[view.col_rows[pos]] -= view.col_vals[pos] * v;
                }
            }
        }
        inf_norm(&self.ref_res)
    }

    fn push_etree_branch(&mut self, start: usize, k: usize, mut top: usize) -> usize {
        self.branch.clear();
        let mut node = start;
        while node != NONE && self.flag[node] != k {
            self.flag[node] = k;
            self.branch.push(node);
            node = self.parent[node];
        }
        while let Some(v) = self.branch.pop() {
            top -= 1;
            self.pattern[top] = v;
        }
        top
    }

    fn eliminate_row_k(&mut self, k: usize, top: usize, reg_d: f64) -> Result<u64, CholeskyError> {
        let raw_diag = self.y_work[k];
        let mut dk = raw_diag;
        self.y_work[k] = 0.0;
        let mut flops = 1u64;

        let y_work = &mut self.y_work;
        let l_rows = &self.l_col_rows;
        let l_vals = &mut self.l_col_vals;

        for idx in top..self.m {
            let i = self.pattern[idx];
            let yi = y_work[i];
            y_work[i] = 0.0;
            let p_start = self.l_col_starts[i];
            let p_end = self.l_next[i];
            for (&row, &val) in l_rows[p_start..p_end].iter().zip(&l_vals[p_start..p_end]) {
                y_work[row] -= val * yi;
            }
            flops += (p_end - p_start + 1) as u64;
            let l_ki = yi / self.d[i];
            dk -= l_ki * yi;
            debug_assert_eq!(l_rows[p_end], k);
            l_vals[p_end] = l_ki;
            self.l_next[i] = p_end + 1;
        }

        if !dk.is_finite() || dk < -1e-2 * (1.0 + raw_diag.abs()) {
            return Err(CholeskyError::NumericalFailure);
        }
        let floor = MIN_DIAG_FLOOR.max(reg_d).max(1e-14 * raw_diag.abs());
        if dk < floor {
            dk = floor;
            self.regularized_pivots += 1;
        }
        self.d[k] = dk;
        Ok(flops)
    }

    fn factor_woodbury(&mut self, theta: &[f64]) -> Result<(), CholeskyError> {
        let k = self.dense_cols.len();
        self.woodbury_u.fill(0.0);
        for c in 0..k {
            let orig_col = self.dense_cols[c];
            let s = theta[orig_col].max(0.0).sqrt();
            let base = c * self.m;
            for pos in self.d_col_starts[c]..self.d_col_starts[c + 1] {
                self.woodbury_u[base + self.d_col_rows[pos]] = s * self.d_col_vals[pos];
            }
            let rhs = self.woodbury_u[base..base + self.m].to_vec();
            let mut w_col = vec![0.0_f64; self.m];
            self.solve_raw(&rhs, &mut w_col);
            self.woodbury_w[base..base + self.m].copy_from_slice(&w_col);
        }

        self.cap_l.fill(0.0);
        for i in 0..k {
            let ui = &self.woodbury_u[i * self.m..(i + 1) * self.m];
            for j in 0..=i {
                let wj = &self.woodbury_w[j * self.m..(j + 1) * self.m];
                let mut dot = if i == j { 1.0 } else { 0.0 };
                for r in 0..self.m {
                    dot += ui[r] * wj[r];
                }
                self.cap_l[i * k + j] = dot;
            }
        }
        dense_ldl_factor(k, &mut self.cap_l, &mut self.cap_d)?;
        self.woodbury_valid = true;
        Ok(())
    }
}

fn inf_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matvec_normal(rows: usize, view: &NormalEqView<'_>, vec_x: &[f64]) -> Vec<f64> {
        let cols = view.col_starts.len() - 1;
        let mut out: Vec<f64> = (0..rows)
            .map(|r| (view.diag_extra[r] + view.reg_d) * vec_x[r])
            .collect();
        for j in 0..cols {
            let mut dot = 0.0;
            for pos in view.col_starts[j]..view.col_starts[j + 1] {
                dot += view.col_vals[pos] * vec_x[view.col_rows[pos]];
            }
            let scaled = view.theta[j] * dot;
            for pos in view.col_starts[j]..view.col_starts[j + 1] {
                out[view.col_rows[pos]] += view.col_vals[pos] * scaled;
            }
        }
        out
    }

    #[test]
    fn sparse_ldl_solves_spd_normal_equations_to_high_accuracy() {
        let m = 24usize;
        let n = 48usize;
        let mut col_starts = vec![0usize];
        let mut col_rows = Vec::new();
        let mut col_vals = Vec::new();
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next_f = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((seed >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
        };
        for j in 0..n {
            let r0 = j % m;
            let r1 = (j * 5 + 3) % m;
            let r2 = (j * 11 + 7) % m;
            let mut rows = vec![r0, r1, r2];
            rows.sort_unstable();
            rows.dedup();
            for r in rows {
                col_rows.push(r);
                col_vals.push(next_f() + 1.5);
            }
            col_starts.push(col_rows.len());
        }
        let theta: Vec<f64> = (0..n).map(|j| 0.5 + (j as f64) * 0.1).collect();
        let diag_extra = vec![0.25; m];
        let reg_d = 1e-12;

        let mut chol = SparseCholesky::symbolic_normal_eq(
            m,
            &col_starts,
            &col_rows,
            &col_vals,
            DEFAULT_MAX_FACTOR_NNZ,
        )
        .ok();
        assert!(chol.is_some());
        if let Some(ref mut c) = chol {
            let view = NormalEqView {
                col_starts: &col_starts,
                col_rows: &col_rows,
                col_vals: &col_vals,
                theta: &theta,
                diag_extra: &diag_extra,
                reg_d,
            };
            assert!(c.factor_normal_eq(&theta, &diag_extra, reg_d).is_ok());
            let rhs: Vec<f64> = (0..m).map(|i| (i as f64) * 0.3 - 2.0).collect();
            let mut x = vec![0.0; m];
            c.solve_normal_eq(&view, &rhs, &mut x);
            let mx = matvec_normal(m, &view, &x);
            let err = mx
                .iter()
                .zip(&rhs)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(err < 1e-10, "residual too large: {err:e}");
        }
    }

    #[test]
    fn sparse_ldl_handles_rank_deficient_matrix_with_regularization() {
        let m = 6usize;
        let col_starts = vec![0, 2, 4, 6];
        let col_rows = vec![0, 1, 0, 1, 2, 3];
        let col_vals = vec![1.0, 2.0, 2.0, 4.0, 1.0, -1.0];
        let theta = vec![1.0, 1.0, 1.0];
        let diag_extra = vec![0.0; m];
        let reg_d = 1e-10;

        let mut chol = SparseCholesky::symbolic_normal_eq(
            m,
            &col_starts,
            &col_rows,
            &col_vals,
            DEFAULT_MAX_FACTOR_NNZ,
        )
        .ok();
        assert!(chol.is_some());
        if let Some(ref mut c) = chol {
            let view = NormalEqView {
                col_starts: &col_starts,
                col_rows: &col_rows,
                col_vals: &col_vals,
                theta: &theta,
                diag_extra: &diag_extra,
                reg_d,
            };
            assert!(c.factor_normal_eq(&theta, &diag_extra, reg_d).is_ok());
            let rhs = vec![1.0, 2.0, 3.0, -3.0, 0.0, 0.0];
            let mut x = vec![0.0; m];
            c.solve_normal_eq(&view, &rhs, &mut x);
            assert!(x.iter().all(|v| v.is_finite()));
            let mx = matvec_normal(m, &view, &x);
            let err = mx
                .iter()
                .zip(&rhs)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(err < 1e-9, "rank-deficient regularized residual: {err:e}");
        }
    }

    #[test]
    fn sparse_ldl_woodbury_handles_dense_columns_accurately() {
        let m = 80usize;
        let mut col_starts = vec![0usize];
        let mut col_rows = Vec::new();
        let mut col_vals = Vec::new();
        for i in 0..m {
            col_rows.push(i);
            col_vals.push(2.0);
            if i + 1 < m {
                col_rows.push(i + 1);
                col_vals.push(-0.5);
            }
            col_starts.push(col_rows.len());
        }
        for d_idx in 0..2 {
            for r in 0..m {
                col_rows.push(r);
                col_vals.push(if d_idx == 0 {
                    0.3
                } else if r % 2 == 0 {
                    0.4
                } else {
                    -0.2
                });
            }
            col_starts.push(col_rows.len());
        }
        let n = col_starts.len() - 1;
        let theta = vec![1.5; n];
        let diag_extra = vec![0.5; m];
        let reg_d = 1e-12;

        let mut chol = SparseCholesky::symbolic_normal_eq(
            m,
            &col_starts,
            &col_rows,
            &col_vals,
            DEFAULT_MAX_FACTOR_NNZ,
        )
        .ok();
        assert!(chol.is_some());
        if let Some(ref mut c) = chol {
            let view = NormalEqView {
                col_starts: &col_starts,
                col_rows: &col_rows,
                col_vals: &col_vals,
                theta: &theta,
                diag_extra: &diag_extra,
                reg_d,
            };
            assert_eq!(c.dense_col_count(), 2);
            assert!(c.factor_normal_eq(&theta, &diag_extra, reg_d).is_ok());
            let rhs: Vec<f64> = (0..m).map(|i| ((i as f64) * 0.25).sin()).collect();
            let mut x = vec![0.0; m];
            c.solve_normal_eq(&view, &rhs, &mut x);
            let mx = matvec_normal(m, &view, &x);
            let err = mx
                .iter()
                .zip(&rhs)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(err < 1e-10, "woodbury residual: {err:e}");
        }
    }

    #[test]
    fn factor_too_large_guard_triggers_cleanly() {
        let m = 40usize;
        let mut col_starts = vec![0usize];
        let mut col_rows = Vec::new();
        let mut col_vals = Vec::new();
        for r in 0..m {
            col_rows.push(r);
            col_vals.push(1.0);
        }
        col_starts.push(col_rows.len());
        let res = SparseCholesky::symbolic_normal_eq(m, &col_starts, &col_rows, &col_vals, 50);
        assert_eq!(res.err(), Some(CholeskyError::FactorTooLarge));
    }
}
