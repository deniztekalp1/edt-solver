use crate::lp::cholesky_dense::{
    DENSE_TAIL_MIN, DenseTail, WoodburyData, axpy_l_col, dense_block_flops, dot_l_col,
};
use crate::lp::cholesky_sym::{
    MIN_DIAG_FLOOR, NONE, PermutedNormal, SymbolicPattern, build_normal_adj, extract_dense_csc,
    mmd_work_cap, split_dense_columns, symbolic_etree_and_counts, symbolic_etree_and_l,
};

pub use crate::lp::cholesky_sym::{order_mmd, order_mmd_bounded};

pub const DEFAULT_MAX_FACTOR_NNZ: usize = 4_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CholeskyError {
    FactorTooLarge,
    NumericalFailure,
    InvalidDimensions,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SymbolicCost {
    pub dim: usize,
    pub l_nnz: usize,
    pub est_flops: u64,
    pub dense_tail: usize,
    pub dense_cols: usize,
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
    l_contig_from: Vec<usize>,
    d: Vec<f64>,
    total_l_nnz: usize,
    est_flops: u64,
    dense_tail_size: usize,
    tail_start: usize,
    dense_tail: DenseTail,
    normal: PermutedNormal,
    woodbury: WoodburyData,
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
    pub const fn factor_nnz(&self) -> usize {
        self.total_l_nnz + self.m
    }

    /// Estimated multiply-add operations (`sum_j c_j * (c_j + 1) / 2`) per numeric factorization.
    #[must_use]
    pub const fn est_factor_flops(&self) -> u64 {
        self.est_flops
    }

    /// Dimension of the contiguous trailing full-dense Schur block in `L`.
    #[must_use]
    pub const fn dense_tail_dim(&self) -> usize {
        self.dense_tail_size
    }

    #[must_use]
    pub fn dense_col_count(&self) -> usize {
        self.woodbury.dense_cols.len()
    }

    #[must_use]
    pub fn symbolic_cost(&self) -> SymbolicCost {
        SymbolicCost {
            dim: self.m,
            l_nnz: self.factor_nnz(),
            est_flops: self.est_flops,
            dense_tail: self.dense_tail_size,
            dense_cols: self.woodbury.dense_cols.len(),
        }
    }

    #[must_use]
    pub const fn regularized_pivots(&self) -> usize {
        self.regularized_pivots
    }

    /// Estimates symbolic normal-equation Cholesky cost without allocating factor buffers.
    ///
    /// # Errors
    /// Returns [`CholeskyError::InvalidDimensions`] for malformed CSC input or
    /// [`CholeskyError::FactorTooLarge`] if adjacency, ordering work, or fill exceeds limits.
    pub fn estimate_normal_eq_cost(
        m: usize,
        col_starts: &[usize],
        col_rows: &[usize],
        max_factor_nnz: usize,
    ) -> Result<SymbolicCost, CholeskyError> {
        if col_starts.is_empty() {
            return Err(CholeskyError::InvalidDimensions);
        }
        let n_cols = col_starts.len() - 1;
        if col_starts[n_cols] != col_rows.len() {
            return Err(CholeskyError::InvalidDimensions);
        }
        let (sparse_cols, dense_cols) = split_dense_columns(m, n_cols, col_starts);
        let adj = build_normal_adj(m, &sparse_cols, col_starts, col_rows, max_factor_nnz)?;
        let perm = order_mmd_bounded(m, &adj, mmd_work_cap(max_factor_nnz))?;
        let mut inv_perm = vec![0usize; m];
        for (pos, &orig) in perm.iter().enumerate() {
            inv_perm[orig] = pos;
        }
        let counts = symbolic_etree_and_counts(m, &perm, &inv_perm, &adj, max_factor_nnz)?;
        Ok(SymbolicCost {
            dim: m,
            l_nnz: counts.total_l_nnz + m,
            est_flops: counts.est_flops,
            dense_tail: counts.dense_tail,
            dense_cols: dense_cols.len(),
        })
    }

    /// Builds symbolic `L D L^T` structure for normal equations `M = A D A^T + reg * I`.
    ///
    /// # Errors
    /// Returns [`CholeskyError::InvalidDimensions`] for malformed CSC input or
    /// [`CholeskyError::FactorTooLarge`] if adjacency, ordering work, or factor fill exceeds limits.
    pub fn symbolic_normal_eq(
        m: usize,
        col_starts: &[usize],
        col_rows: &[usize],
        col_vals: &[f64],
        max_factor_nnz: usize,
    ) -> Result<Self, CholeskyError> {
        Self::symbolic_normal_eq_with_tail_min(
            m,
            col_starts,
            col_rows,
            col_vals,
            max_factor_nnz,
            DENSE_TAIL_MIN,
        )
    }

    fn from_symbolic_parts(
        m: usize,
        n_cols: usize,
        perm: Vec<usize>,
        inv_perm: Vec<usize>,
        sym: SymbolicPattern,
        normal: PermutedNormal,
        woodbury: WoodburyData,
    ) -> Self {
        let sparse_l_nnz = sym.l_col_rows.len();
        let tail_start = m - sym.tail_dim;
        Self {
            m,
            n_cols,
            perm,
            inv_perm,
            parent: sym.parent,
            l_col_starts: sym.l_col_starts,
            l_col_rows: sym.l_col_rows,
            l_col_vals: vec![0.0; sparse_l_nnz],
            l_contig_from: sym.l_contig_from,
            d: vec![1.0; m],
            total_l_nnz: sym.total_l_nnz,
            est_flops: sym.est_flops,
            dense_tail_size: sym.dense_tail,
            tail_start,
            dense_tail: DenseTail::new(sym.tail_dim),
            normal,
            woodbury,
            y_work: vec![0.0; m],
            pattern: vec![0usize; m],
            branch: Vec::with_capacity(m),
            flag: vec![NONE; m],
            l_next: vec![0usize; tail_start],
            solve_buf: vec![0.0; m],
            ref_res: vec![0.0; m],
            ref_dx: vec![0.0; m],
            ref_atx: vec![0.0; n_cols],
            regularized_pivots: 0,
        }
    }

    fn symbolic_normal_eq_with_tail_min(
        m: usize,
        col_starts: &[usize],
        col_rows: &[usize],
        col_vals: &[f64],
        max_factor_nnz: usize,
        dense_tail_min: usize,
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
        let perm = order_mmd_bounded(m, &adj, mmd_work_cap(max_factor_nnz))?;
        let mut inv_perm = vec![0usize; m];
        for (pos, &orig) in perm.iter().enumerate() {
            inv_perm[orig] = pos;
        }
        let sym = symbolic_etree_and_l(m, &perm, &inv_perm, &adj, max_factor_nnz, dense_tail_min)?;

        let normal =
            PermutedNormal::build(m, sparse_cols, &inv_perm, col_starts, col_rows, col_vals);
        let (d_col_starts, d_col_rows, d_col_vals) =
            extract_dense_csc(&dense_cols, col_starts, col_rows, col_vals);
        let woodbury = WoodburyData::new(m, dense_cols, d_col_starts, d_col_rows, d_col_vals);
        Ok(Self::from_symbolic_parts(
            m, n_cols, perm, inv_perm, sym, normal, woodbury,
        ))
    }

    /// Builds symbolic `L D L^T` structure directly from a symmetric adjacency graph.
    ///
    /// # Errors
    /// Returns [`CholeskyError::FactorTooLarge`] if ordering work or factor fill exceeds limits.
    pub fn symbolic_from_adj(
        m: usize,
        adj: &[Vec<usize>],
        max_factor_nnz: usize,
    ) -> Result<Self, CholeskyError> {
        Self::symbolic_from_adj_with_tail_min(m, adj, max_factor_nnz, DENSE_TAIL_MIN)
    }

    fn symbolic_from_adj_with_tail_min(
        m: usize,
        adj: &[Vec<usize>],
        max_factor_nnz: usize,
        dense_tail_min: usize,
    ) -> Result<Self, CholeskyError> {
        if adj.len() != m {
            return Err(CholeskyError::InvalidDimensions);
        }
        let perm = order_mmd_bounded(m, adj, mmd_work_cap(max_factor_nnz))?;
        let mut inv_perm = vec![0usize; m];
        for (pos, &orig) in perm.iter().enumerate() {
            inv_perm[orig] = pos;
        }
        let sym = symbolic_etree_and_l(m, &perm, &inv_perm, adj, max_factor_nnz, dense_tail_min)?;
        Ok(Self::from_symbolic_parts(
            m,
            0,
            perm,
            inv_perm,
            sym,
            PermutedNormal::empty(m),
            WoodburyData::default(),
        ))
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
        let tail_start = self.tail_start;
        self.regularized_pivots = 0;
        self.woodbury.valid = false;
        self.y_work.fill(0.0);
        self.flag.fill(NONE);
        self.l_next
            .copy_from_slice(&self.l_col_starts[..tail_start]);

        let mut flops = 0u64;
        for k in 0..tail_start {
            let top = self.scatter_normal_row(k, tail_start, theta, diag_extra, reg_d);
            flops += self.eliminate_row_k(k, top, reg_d)?;
        }

        if self.dense_tail.dim > 0 {
            self.dense_tail.clear_lower();
            for k in tail_start..self.m {
                let top = self.scatter_normal_row(k, tail_start, theta, diag_extra, reg_d);
                flops += self.eliminate_tail_row_k(k, top);
            }
            let d = self.dense_tail.dim;
            self.dense_tail.factor(
                &mut self.d[tail_start..self.m],
                reg_d,
                &mut self.regularized_pivots,
            )?;
            flops = flops.saturating_add(dense_block_flops(d));
        }

        crate::work::add(flops.max(self.m as u64));
        if !self.woodbury.dense_cols.is_empty() {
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

        let tail_start = self.tail_start;
        self.regularized_pivots = 0;
        self.woodbury.valid = false;
        self.y_work.fill(0.0);
        self.flag.fill(NONE);
        self.l_next
            .copy_from_slice(&self.l_col_starts[..tail_start]);

        let mut flops = 0u64;
        for (k, entries) in p_cols.iter().enumerate().take(tail_start) {
            let mut top = self.m;
            self.flag[k] = k;
            self.y_work[k] = reg_d;
            for &(i, val) in entries {
                self.y_work[i] += val;
                if i < k && self.flag[i] != k {
                    top = self.push_etree_branch(i, k, top, tail_start);
                }
            }
            flops += self.eliminate_row_k(k, top, reg_d)?;
        }

        if self.dense_tail.dim > 0 {
            self.dense_tail.clear_lower();
            for (k, entries) in p_cols.iter().enumerate().skip(tail_start) {
                let mut top = self.m;
                self.flag[k] = k;
                self.y_work[k] = reg_d;
                for &(i, val) in entries {
                    self.y_work[i] += val;
                    if i < tail_start && self.flag[i] != k {
                        top = self.push_etree_branch(i, k, top, tail_start);
                    }
                }
                flops += self.eliminate_tail_row_k(k, top);
            }
            let d = self.dense_tail.dim;
            self.dense_tail.factor(
                &mut self.d[tail_start..self.m],
                reg_d,
                &mut self.regularized_pivots,
            )?;
            flops = flops.saturating_add(dense_block_flops(d));
        }

        crate::work::add(flops.max(self.m as u64));
        Ok(())
    }

    /// Solves `M x = rhs` for the last factorized sparse `L D L^T` matrix (without Woodbury).
    pub fn solve_raw(&mut self, rhs: &[f64], out: &mut [f64]) {
        for (k, &orig) in self.perm.iter().enumerate() {
            self.solve_buf[k] = rhs[orig];
        }
        let tail_start = self.tail_start;
        for j in 0..tail_start {
            let wj = self.solve_buf[j];
            if wj != 0.0 {
                axpy_l_col(
                    &self.l_col_rows,
                    &self.l_col_vals,
                    self.l_col_starts[j],
                    self.l_col_starts[j + 1],
                    self.l_contig_from[j],
                    wj,
                    &mut self.solve_buf,
                );
            }
        }
        if self.dense_tail.dim > 0 {
            self.dense_tail
                .solve_l_forward(&mut self.solve_buf[tail_start..self.m]);
        }
        for j in 0..self.m {
            self.solve_buf[j] /= self.d[j];
        }
        if self.dense_tail.dim > 0 {
            self.dense_tail
                .solve_lt_backward(&mut self.solve_buf[tail_start..self.m]);
        }
        for j in (0..tail_start).rev() {
            let sum = dot_l_col(
                &self.l_col_rows,
                &self.l_col_vals,
                self.l_col_starts[j],
                self.l_col_starts[j + 1],
                self.l_contig_from[j],
                &self.solve_buf,
            );
            self.solve_buf[j] -= sum;
        }
        for (k, &orig) in self.perm.iter().enumerate() {
            out[orig] = self.solve_buf[k];
        }
        crate::work::add((self.m + self.total_l_nnz) as u64);
    }

    /// Solves `M x = rhs` including any Woodbury dense-column update.
    pub fn solve_woodbury(&mut self, rhs: &[f64], out: &mut [f64]) {
        self.solve_raw(rhs, out);
        self.woodbury.apply(self.m, out);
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

    fn scatter_normal_row(
        &mut self,
        k: usize,
        limit: usize,
        theta: &[f64],
        diag_extra: &[f64],
        reg_d: f64,
    ) -> usize {
        let orig_r = self.perm[k];
        let mut top = self.m;
        self.flag[k] = k;
        self.y_work[k] = diag_extra[orig_r] + reg_d;

        for pos in self.normal.pa_row_starts[k]..self.normal.pa_row_starts[k + 1] {
            let s_col = self.normal.pa_row_cols[pos];
            let orig_col = self.normal.sparse_cols[s_col];
            let scale = theta[orig_col] * self.normal.pa_row_vals[pos];
            for p in self.normal.pa_col_starts[s_col]..self.normal.pa_col_starts[s_col + 1] {
                let i = self.normal.pa_col_rows[p];
                if i > k {
                    break;
                }
                self.y_work[i] += scale * self.normal.pa_col_vals[p];
                if i < k && i < limit && self.flag[i] != k {
                    top = self.push_etree_branch(i, k, top, limit);
                }
            }
        }
        top
    }

    fn push_etree_branch(&mut self, start: usize, k: usize, mut top: usize, limit: usize) -> usize {
        self.branch.clear();
        let mut node = start;
        while node < limit && self.flag[node] != k {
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

    fn eliminate_sparse_pattern(&mut self, k: usize, top: usize) -> (f64, u64) {
        let mut dk = self.y_work[k];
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
            axpy_l_col(
                l_rows,
                l_vals,
                p_start,
                p_end,
                self.l_contig_from[i],
                yi,
                y_work,
            );
            flops += (p_end - p_start + 1) as u64;
            let l_ki = yi / self.d[i];
            dk -= l_ki * yi;
            debug_assert_eq!(l_rows[p_end], k);
            l_vals[p_end] = l_ki;
            self.l_next[i] = p_end + 1;
        }
        (dk, flops)
    }

    fn eliminate_row_k(&mut self, k: usize, top: usize, reg_d: f64) -> Result<u64, CholeskyError> {
        let raw_diag = self.y_work[k];
        let (mut dk, flops) = self.eliminate_sparse_pattern(k, top);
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

    fn eliminate_tail_row_k(&mut self, k: usize, top: usize) -> u64 {
        let tail_start = self.tail_start;
        let r = k - tail_start;
        self.dense_tail.raw_diag[r] = self.y_work[k];
        let (dk, flops) = self.eliminate_sparse_pattern(k, top);
        let ld = self.dense_tail.ld;
        let dst = &mut self.dense_tail.l[r * ld..r * ld + r];
        let src = &mut self.y_work[tail_start..k];
        dst.copy_from_slice(src);
        src.fill(0.0);
        self.dense_tail.l[r * ld + r] = dk;
        flops
    }

    fn factor_woodbury(&mut self, theta: &[f64]) -> Result<(), CholeskyError> {
        let k = self.woodbury.dense_cols.len();
        self.woodbury.u.fill(0.0);
        for c in 0..k {
            let orig_col = self.woodbury.dense_cols[c];
            let s = theta[orig_col].max(0.0).sqrt();
            let base = c * self.m;
            for pos in self.woodbury.d_col_starts[c]..self.woodbury.d_col_starts[c + 1] {
                self.woodbury.u[base + self.woodbury.d_col_rows[pos]] =
                    s * self.woodbury.d_col_vals[pos];
            }
            let rhs = self.woodbury.u[base..base + self.m].to_vec();
            let mut w_col = vec![0.0_f64; self.m];
            self.solve_raw(&rhs, &mut w_col);
            self.woodbury.w[base..base + self.m].copy_from_slice(&w_col);
        }
        self.woodbury.build_capacitance(self.m)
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

    fn reconstruct_dense_ldl(chol: &SparseCholesky) -> Vec<f64> {
        let m = chol.m;
        let mut l_mat = vec![0.0_f64; m * m];
        for i in 0..m {
            l_mat[i * m + i] = 1.0;
        }
        for j in 0..chol.tail_start {
            for p in chol.l_col_starts[j]..chol.l_col_starts[j + 1] {
                l_mat[chol.l_col_rows[p] * m + j] = chol.l_col_vals[p];
            }
        }
        let d = chol.dense_tail.dim;
        let ld = chol.dense_tail.ld;
        for r in 0..d {
            for c in 0..r {
                l_mat[(chol.tail_start + r) * m + (chol.tail_start + c)] =
                    chol.dense_tail.l[r * ld + c];
            }
        }

        let mut prod = vec![0.0_f64; m * m];
        for i in 0..m {
            for j in 0..=i {
                let mut sum = 0.0_f64;
                for k in 0..=j {
                    sum += l_mat[i * m + k] * chol.d[k] * l_mat[j * m + k];
                }
                let oi = chol.perm[i];
                let oj = chol.perm[j];
                prod[oi * m + oj] = sum;
                prod[oj * m + oi] = sum;
            }
        }
        prod
    }

    struct SpdFixture {
        m: usize,
        adj: Vec<Vec<usize>>,
        col_starts: Vec<usize>,
        col_rows: Vec<usize>,
        col_vals: Vec<f64>,
        dense_a: Vec<f64>,
    }

    fn make_sparse_plus_dense_tail_spd(sparse_n: usize, dense_n: usize) -> SpdFixture {
        let m = sparse_n + dense_n;
        let mut dense_a = vec![0.0_f64; m * m];
        let mut seed = 0x51A7_E10D_CAFE_BABEu64;
        let mut next_f = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((seed >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
        };

        for i in 0..sparse_n {
            dense_a[i * m + i] = 8.0 + (i as f64) * 0.05;
            if i + 1 < sparse_n {
                let v = 0.4 * next_f();
                dense_a[i * m + (i + 1)] = v;
                dense_a[(i + 1) * m + i] = v;
            }
            for step in 0..3 {
                let t = sparse_n + ((i * 7 + step * 13) % dense_n);
                let v = 0.25 * next_f();
                dense_a[i * m + t] = v;
                dense_a[t * m + i] = v;
            }
        }
        for r in 0..dense_n {
            let gi = sparse_n + r;
            dense_a[gi * m + gi] = (dense_n as f64) + 10.0 + (r as f64) * 0.1;
            for c in 0..r {
                let gj = sparse_n + c;
                let v = 0.3 * next_f();
                dense_a[gi * m + gj] = v;
                dense_a[gj * m + gi] = v;
            }
        }

        let mut adj = vec![Vec::new(); m];
        let mut col_starts = vec![0usize];
        let mut col_rows = Vec::new();
        let mut col_vals = Vec::new();
        for j in 0..m {
            for i in 0..=j {
                let v = dense_a[i * m + j];
                if v != 0.0 {
                    col_rows.push(i);
                    col_vals.push(v);
                    if i < j {
                        adj[i].push(j);
                        adj[j].push(i);
                    }
                }
            }
            col_starts.push(col_rows.len());
        }
        SpdFixture {
            m,
            adj,
            col_starts,
            col_rows,
            col_vals,
            dense_a,
        }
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

    #[test]
    fn dense_tail_blocked_matches_sparse_ldl_on_spd() {
        let fx = make_sparse_plus_dense_tail_spd(36, 75);
        let m = fx.m;
        let reg_d = 1e-12;

        let blocked = SparseCholesky::symbolic_from_adj_with_tail_min(
            m,
            &fx.adj,
            DEFAULT_MAX_FACTOR_NNZ,
            DENSE_TAIL_MIN,
        );
        let sparse = SparseCholesky::symbolic_from_adj_with_tail_min(
            m,
            &fx.adj,
            DEFAULT_MAX_FACTOR_NNZ,
            usize::MAX,
        );
        assert!(blocked.is_ok() && sparse.is_ok());
        if let (Ok(mut cb), Ok(mut cs)) = (blocked, sparse) {
            assert!(cb.dense_tail_dim() >= 75);
            assert_eq!(cb.dense_tail_dim(), cs.dense_tail_dim());
            assert_eq!(cb.factor_nnz(), cs.factor_nnz());
            assert_eq!(cb.est_factor_flops(), cs.est_factor_flops());
            assert!(cb.dense_tail.dim >= 75);
            assert_eq!(cs.dense_tail.dim, 0);

            assert!(
                cb.factor_spd_upper(&fx.col_starts, &fx.col_rows, &fx.col_vals, reg_d)
                    .is_ok()
            );
            assert!(
                cs.factor_spd_upper(&fx.col_starts, &fx.col_rows, &fx.col_vals, reg_d)
                    .is_ok()
            );

            let recon = reconstruct_dense_ldl(&cb);
            let mut max_fac_err = 0.0_f64;
            for i in 0..m {
                for j in 0..m {
                    let target = fx.dense_a[i * m + j] + if i == j { reg_d } else { 0.0 };
                    max_fac_err = max_fac_err.max((recon[i * m + j] - target).abs());
                }
            }
            assert!(
                max_fac_err <= 1e-11,
                "||L D L^T - A||_inf too large: {max_fac_err:e}"
            );

            let rhs: Vec<f64> = (0..m).map(|i| ((i as f64) * 0.37).cos() + 0.5).collect();
            let mut xb = vec![0.0; m];
            let mut xs = vec![0.0; m];
            cb.solve_raw(&rhs, &mut xb);
            cs.solve_raw(&rhs, &mut xs);

            let diff = xb
                .iter()
                .zip(&xs)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(diff <= 1e-11, "blocked vs sparse solve diff: {diff:e}");

            let mut max_res = 0.0_f64;
            for i in 0..m {
                let mut ax = reg_d * xb[i];
                for j in 0..m {
                    ax += fx.dense_a[i * m + j] * xb[j];
                }
                max_res = max_res.max((ax - rhs[i]).abs());
            }
            assert!(
                max_res <= 1e-11,
                "blocked solve residual too large: {max_res:e}"
            );
        }
    }

    #[test]
    fn dense_tail_blocked_matches_sparse_ldl_on_normal_eq() {
        let reg_d = 1e-12;
        let sparse_m = 25usize;
        let dense_m = 135usize;
        let m2 = sparse_m + dense_m;
        let mut c_starts = vec![0usize];
        let mut c_rows = Vec::new();
        let mut c_vals = Vec::new();
        let mut seed = 0xCAFE_1234_5678_9ABCu64;
        let mut next_f = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((seed >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
        };
        for i in 0..sparse_m {
            c_rows.push(i);
            c_vals.push(1.5);
            if i + 1 < sparse_m {
                c_rows.push(i + 1);
                c_vals.push(0.5);
            }
            c_rows.push(sparse_m + (i % dense_m));
            c_vals.push(0.35);
            c_starts.push(c_rows.len());
        }
        for a in 0..dense_m {
            for b in (a + 1)..dense_m {
                c_rows.push(sparse_m + a);
                c_vals.push(0.6 + 0.2 * next_f());
                c_rows.push(sparse_m + b);
                c_vals.push(-0.4 + 0.2 * next_f());
                c_starts.push(c_rows.len());
            }
        }
        let n2 = c_starts.len() - 1;
        let theta2: Vec<f64> = (0..n2).map(|j| 0.4 + 0.01 * ((j % 17) as f64)).collect();
        let diag_extra2 = vec![0.5; m2];

        let cost =
            SparseCholesky::estimate_normal_eq_cost(m2, &c_starts, &c_rows, DEFAULT_MAX_FACTOR_NNZ);
        let cb2 = SparseCholesky::symbolic_normal_eq_with_tail_min(
            m2,
            &c_starts,
            &c_rows,
            &c_vals,
            DEFAULT_MAX_FACTOR_NNZ,
            DENSE_TAIL_MIN,
        );
        let cs2 = SparseCholesky::symbolic_normal_eq_with_tail_min(
            m2,
            &c_starts,
            &c_rows,
            &c_vals,
            DEFAULT_MAX_FACTOR_NNZ,
            usize::MAX,
        );
        assert!(cost.is_ok() && cb2.is_ok() && cs2.is_ok());
        if let (Ok(est), Ok(mut cb), Ok(mut cs)) = (cost, cb2, cs2) {
            assert_eq!(est, cb.symbolic_cost());
            assert!(cb.dense_tail_dim() >= dense_m);
            assert!(cb.dense_tail.dim >= dense_m);
            assert_eq!(cs.dense_tail.dim, 0);

            assert!(cb.factor_normal_eq(&theta2, &diag_extra2, reg_d).is_ok());
            assert!(cs.factor_normal_eq(&theta2, &diag_extra2, reg_d).is_ok());

            let rhs: Vec<f64> = (0..m2).map(|i| ((i as f64) * 0.19).sin()).collect();
            let mut xb = vec![0.0; m2];
            let mut xs = vec![0.0; m2];
            cb.solve_raw(&rhs, &mut xb);
            cs.solve_raw(&rhs, &mut xs);

            let diff = xb
                .iter()
                .zip(&xs)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(diff <= 1e-11, "normal_eq blocked vs sparse diff: {diff:e}");

            let view = NormalEqView {
                col_starts: &c_starts,
                col_rows: &c_rows,
                col_vals: &c_vals,
                theta: &theta2,
                diag_extra: &diag_extra2,
                reg_d,
            };
            let mx = matvec_normal(m2, &view, &xb);
            let res = mx
                .iter()
                .zip(&rhs)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(res <= 1e-11, "normal_eq blocked solve residual: {res:e}");
        }
    }

    #[test]
    fn order_mmd_bounded_bails_deterministically_under_work_cap_and_work_session() {
        let m = 48usize;
        let mut adj = vec![Vec::new(); m];
        for (i, row) in adj.iter_mut().enumerate() {
            for j in 0..m {
                if i != j {
                    row.push(j);
                }
            }
        }
        let session1 = crate::work::WorkSession::new(None);
        let res1 = order_mmd_bounded(m, &adj, 3_000);
        let w1 = session1.elapsed();
        drop(session1);

        let session2 = crate::work::WorkSession::new(None);
        let res2 = order_mmd_bounded(m, &adj, 3_000);
        let w2 = session2.elapsed();
        drop(session2);

        assert_eq!(res1, Err(CholeskyError::FactorTooLarge));
        assert_eq!(res2, Err(CholeskyError::FactorTooLarge));
        assert_eq!(w1, w2);
        assert!(w1 > 0);

        let session_stop = crate::work::WorkSession::new(Some(1_500));
        let res_stop = order_mmd_bounded(m, &adj, u64::MAX);
        drop(session_stop);
        assert_eq!(res_stop, Err(CholeskyError::FactorTooLarge));
    }

    #[test]
    fn symbolic_est_flops_and_dense_tail_match_exact_analytical_values() {
        let d = 72usize;
        let mut adj = vec![Vec::new(); d];
        for (i, row) in adj.iter_mut().enumerate() {
            for j in 0..d {
                if i != j {
                    row.push(j);
                }
            }
        }
        let chol = SparseCholesky::symbolic_from_adj(d, &adj, DEFAULT_MAX_FACTOR_NNZ);
        assert!(chol.is_ok());
        if let Ok(c) = chol {
            let expected_nnz = d * (d + 1) / 2;
            let expected_flops = ((d - 1) * d * (d + 1) / 6) as u64;
            assert_eq!(c.dense_tail_dim(), d);
            assert_eq!(c.factor_nnz(), expected_nnz);
            assert_eq!(c.est_factor_flops(), expected_flops);
            assert_eq!(
                c.symbolic_cost(),
                SymbolicCost {
                    dim: d,
                    l_nnz: expected_nnz,
                    est_flops: expected_flops,
                    dense_tail: d,
                    dense_cols: 0,
                }
            );
        }
    }
}
