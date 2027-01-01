//! Sparse `L D L^T` Cholesky factorization for normal equations with MMD ordering,
//! blocked dense-tail Schur complement, and Woodbury dense-column updates.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::lp::cholesky_dense::{
    DENSE_TAIL_MIN, DenseTail, WoodburyData, axpy_l_col, dense_block_flops, dot_l_col,
};
use crate::lp::csr_to_csc;

pub const DEFAULT_MAX_FACTOR_NNZ: usize = 4_000_000;
const MAX_DENSE_COLS: usize = 64;
pub(crate) const MIN_DIAG_FLOOR: f64 = 1e-12;
const NONE: usize = usize::MAX;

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
struct FactorL {
    parent: Vec<usize>,
    col_starts: Vec<usize>,
    col_rows: Vec<usize>,
    col_vals: Vec<f64>,
    contig_from: Vec<usize>,
    d: Vec<f64>,
    total_nnz: usize,
    est_flops: u64,
    dense_tail_size: usize,
    tail_start: usize,
}

#[derive(Debug, Clone)]
struct FactorWork {
    y_work: Vec<f64>,
    pattern: Vec<usize>,
    branch: Vec<usize>,
    flag: Vec<usize>,
    l_next: Vec<usize>,
    solve_buf: Vec<f64>,
    ref_res: Vec<f64>,
    ref_dx: Vec<f64>,
    ref_atx: Vec<f64>,
}

#[derive(Debug, Clone)]
struct PermutedNormal {
    sparse_cols: Vec<usize>,
    pa_col_starts: Vec<usize>,
    pa_col_rows: Vec<usize>,
    pa_col_vals: Vec<f64>,
    pa_row_starts: Vec<usize>,
    pa_row_cols: Vec<usize>,
    pa_row_vals: Vec<f64>,
}

impl PermutedNormal {
    fn empty(m: usize) -> Self {
        Self {
            sparse_cols: Vec::new(),
            pa_col_starts: vec![0],
            pa_col_rows: Vec::new(),
            pa_col_vals: Vec::new(),
            pa_row_starts: vec![0; m + 1],
            pa_row_cols: Vec::new(),
            pa_row_vals: Vec::new(),
        }
    }

    fn build(
        m: usize,
        sparse_cols: Vec<usize>,
        inv_perm: &[usize],
        col_starts: &[usize],
        col_rows: &[usize],
        col_vals: &[f64],
    ) -> Self {
        let mut pa_starts = Vec::with_capacity(sparse_cols.len() + 1);
        pa_starts.push(0);
        let (mut pa_rows, mut pa_vals, mut tmp) = (Vec::new(), Vec::new(), Vec::new());
        for &orig_c in &sparse_cols {
            tmp.clear();
            for pos in col_starts[orig_c]..col_starts[orig_c + 1] {
                tmp.push((inv_perm[col_rows[pos]], col_vals[pos]));
            }
            tmp.sort_unstable_by_key(|&(r, _)| r);
            for &(r, v) in &tmp {
                pa_rows.push(r);
                pa_vals.push(v);
            }
            pa_starts.push(pa_rows.len());
        }
        let n_s = pa_starts.len().saturating_sub(1);
        let (pa_row_starts, pa_row_cols, pa_row_vals) =
            csr_to_csc(n_s, m, &pa_starts, &pa_rows, &pa_vals);
        Self {
            sparse_cols,
            pa_col_starts: pa_starts,
            pa_col_rows: pa_rows,
            pa_col_vals: pa_vals,
            pa_row_starts,
            pa_row_cols,
            pa_row_vals,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SparseCholesky {
    m: usize,
    n_cols: usize,
    perm: Vec<usize>,
    inv_perm: Vec<usize>,
    l: FactorL,
    dense_tail: DenseTail,
    normal: PermutedNormal,
    woodbury: WoodburyData,
    work: FactorWork,
    regularized_pivots: usize,
}

impl SparseCholesky {
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.m
    }

    #[must_use]
    pub const fn factor_nnz(&self) -> usize {
        self.l.total_nnz + self.m
    }

    #[must_use]
    pub const fn est_factor_flops(&self) -> u64 {
        self.l.est_flops
    }

    #[must_use]
    pub const fn dense_tail_dim(&self) -> usize {
        self.l.dense_tail_size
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
            est_flops: self.l.est_flops,
            dense_tail: self.l.dense_tail_size,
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
        let n_cols = validate_csc_len(col_starts, col_rows.len())?;
        let (sparse_cols, dense_cols) = split_dense_columns(m, n_cols, col_starts);
        let adj = build_normal_adj(m, &sparse_cols, col_starts, col_rows, max_factor_nnz)?;
        let perm = order_mmd_bounded(m, &adj, mmd_work_cap(max_factor_nnz))?;
        let inv_perm = invert_perm(&perm);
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
            l: FactorL {
                parent: sym.parent,
                col_starts: sym.l_col_starts,
                col_rows: sym.l_col_rows,
                col_vals: vec![0.0; sparse_l_nnz],
                contig_from: sym.l_contig_from,
                d: vec![1.0; m],
                total_nnz: sym.total_l_nnz,
                est_flops: sym.est_flops,
                dense_tail_size: sym.dense_tail,
                tail_start,
            },
            dense_tail: DenseTail::new(sym.tail_dim),
            normal,
            woodbury,
            work: FactorWork {
                y_work: vec![0.0; m],
                pattern: vec![0usize; m],
                branch: Vec::with_capacity(m),
                flag: vec![NONE; m],
                l_next: vec![0usize; tail_start],
                solve_buf: vec![0.0; m],
                ref_res: vec![0.0; m],
                ref_dx: vec![0.0; m],
                ref_atx: vec![0.0; n_cols],
            },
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
        if col_rows.len() != col_vals.len() {
            return Err(CholeskyError::InvalidDimensions);
        }
        let n_cols = validate_csc_len(col_starts, col_rows.len())?;
        let (sparse_cols, dense_cols) = split_dense_columns(m, n_cols, col_starts);
        let adj = build_normal_adj(m, &sparse_cols, col_starts, col_rows, max_factor_nnz)?;
        let perm = order_mmd_bounded(m, &adj, mmd_work_cap(max_factor_nnz))?;
        let inv_perm = invert_perm(&perm);
        let sym = symbolic_etree_and_l(m, &perm, &inv_perm, &adj, max_factor_nnz, dense_tail_min)?;

        let normal =
            PermutedNormal::build(m, sparse_cols, &inv_perm, col_starts, col_rows, col_vals);
        let (d_starts, d_rows, d_vals) =
            extract_dense_csc(&dense_cols, col_starts, col_rows, col_vals);
        let woodbury = WoodburyData::new(m, dense_cols, d_starts, d_rows, d_vals);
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
        let inv_perm = invert_perm(&perm);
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

    fn reset_factor_state(&mut self) {
        self.regularized_pivots = 0;
        self.woodbury.valid = false;
        self.work.y_work.fill(0.0);
        self.work.flag.fill(NONE);
        self.work
            .l_next
            .copy_from_slice(&self.l.col_starts[..self.l.tail_start]);
    }

    fn finish_dense_tail(&mut self, reg_d: f64, flops: &mut u64) -> Result<(), CholeskyError> {
        let d = self.dense_tail.dim;
        self.dense_tail.factor(
            &mut self.l.d[self.l.tail_start..self.m],
            reg_d,
            &mut self.regularized_pivots,
        )?;
        *flops = flops.saturating_add(dense_block_flops(d));
        Ok(())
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
        let tail_start = self.l.tail_start;
        self.reset_factor_state();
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
            self.finish_dense_tail(reg_d, &mut flops)?;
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
        let tail_start = self.l.tail_start;
        self.reset_factor_state();
        let mut flops = 0u64;
        for (k, entries) in p_cols.iter().enumerate().take(tail_start) {
            let top = self.scatter_explicit_row(k, entries, k, tail_start, reg_d);
            flops += self.eliminate_row_k(k, top, reg_d)?;
        }
        if self.dense_tail.dim > 0 {
            self.dense_tail.clear_lower();
            for (k, entries) in p_cols.iter().enumerate().skip(tail_start) {
                let top = self.scatter_explicit_row(k, entries, tail_start, tail_start, reg_d);
                flops += self.eliminate_tail_row_k(k, top);
            }
            self.finish_dense_tail(reg_d, &mut flops)?;
        }
        crate::work::add(flops.max(self.m as u64));
        Ok(())
    }

    fn scatter_explicit_row(
        &mut self,
        k: usize,
        entries: &[(usize, f64)],
        i_bound: usize,
        limit: usize,
        reg_d: f64,
    ) -> usize {
        let mut top = self.m;
        self.work.flag[k] = k;
        self.work.y_work[k] = reg_d;
        for &(i, val) in entries {
            self.work.y_work[i] += val;
            if i < i_bound && self.work.flag[i] != k {
                top = self.push_etree_branch(i, k, top, limit);
            }
        }
        top
    }

    /// Solves `M x = rhs` for the last factorized sparse `L D L^T` matrix (without Woodbury).
    pub fn solve_raw(&mut self, rhs: &[f64], out: &mut [f64]) {
        for (k, &orig) in self.perm.iter().enumerate() {
            self.work.solve_buf[k] = rhs[orig];
        }
        let tail_start = self.l.tail_start;
        for j in 0..tail_start {
            let wj = self.work.solve_buf[j];
            if wj != 0.0 {
                axpy_l_col(
                    &self.l.col_rows,
                    &self.l.col_vals,
                    self.l.col_starts[j],
                    self.l.col_starts[j + 1],
                    self.l.contig_from[j],
                    wj,
                    &mut self.work.solve_buf,
                );
            }
        }
        if self.dense_tail.dim > 0 {
            self.dense_tail
                .solve_l_forward(&mut self.work.solve_buf[tail_start..self.m]);
        }
        for j in 0..self.m {
            self.work.solve_buf[j] /= self.l.d[j];
        }
        if self.dense_tail.dim > 0 {
            self.dense_tail
                .solve_lt_backward(&mut self.work.solve_buf[tail_start..self.m]);
        }
        for j in (0..tail_start).rev() {
            let sum = dot_l_col(
                &self.l.col_rows,
                &self.l.col_vals,
                self.l.col_starts[j],
                self.l.col_starts[j + 1],
                self.l.contig_from[j],
                &self.work.solve_buf,
            );
            self.work.solve_buf[j] -= sum;
        }
        for (k, &orig) in self.perm.iter().enumerate() {
            out[orig] = self.work.solve_buf[k];
        }
        crate::work::add((self.m + self.l.total_nnz) as u64);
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
            let mut dx = std::mem::take(&mut self.work.ref_dx);
            let res = std::mem::take(&mut self.work.ref_res);
            self.solve_woodbury(&res, &mut dx);
            self.work.ref_res = res;
            for (o, &d) in out.iter_mut().zip(&dx) {
                *o += d;
            }
            let next_norm = self.compute_normal_residual(view, rhs, out);
            if next_norm >= res_norm {
                for (o, &d) in out.iter_mut().zip(&dx) {
                    *o -= d;
                }
                self.work.ref_dx = dx;
                break;
            }
            self.work.ref_dx = dx;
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
            self.work.ref_atx[j] = view.theta[j] * dot;
        }
        for r in 0..self.m {
            self.work.ref_res[r] = rhs[r] - (view.diag_extra[r] + view.reg_d) * x[r];
        }
        for j in 0..self.n_cols {
            let v = self.work.ref_atx[j];
            if v != 0.0 {
                for pos in view.col_starts[j]..view.col_starts[j + 1] {
                    self.work.ref_res[view.col_rows[pos]] -= view.col_vals[pos] * v;
                }
            }
        }
        inf_norm(&self.work.ref_res)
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
        self.work.flag[k] = k;
        self.work.y_work[k] = diag_extra[orig_r] + reg_d;

        for pos in self.normal.pa_row_starts[k]..self.normal.pa_row_starts[k + 1] {
            let s_col = self.normal.pa_row_cols[pos];
            let orig_col = self.normal.sparse_cols[s_col];
            let scale = theta[orig_col] * self.normal.pa_row_vals[pos];
            for p in self.normal.pa_col_starts[s_col]..self.normal.pa_col_starts[s_col + 1] {
                let i = self.normal.pa_col_rows[p];
                if i > k {
                    break;
                }
                self.work.y_work[i] += scale * self.normal.pa_col_vals[p];
                if i < k && i < limit && self.work.flag[i] != k {
                    top = self.push_etree_branch(i, k, top, limit);
                }
            }
        }
        top
    }

    fn push_etree_branch(&mut self, start: usize, k: usize, mut top: usize, limit: usize) -> usize {
        self.work.branch.clear();
        let mut node = start;
        while node < limit && self.work.flag[node] != k {
            self.work.flag[node] = k;
            self.work.branch.push(node);
            node = self.l.parent[node];
        }
        while let Some(v) = self.work.branch.pop() {
            top -= 1;
            self.work.pattern[top] = v;
        }
        top
    }

    fn eliminate_sparse_pattern(&mut self, k: usize, top: usize) -> (f64, u64) {
        let mut dk = self.work.y_work[k];
        self.work.y_work[k] = 0.0;
        let mut flops = 1u64;
        let y_work = &mut self.work.y_work;
        let l_rows = &self.l.col_rows;
        let l_vals = &mut self.l.col_vals;

        for idx in top..self.m {
            let i = self.work.pattern[idx];
            let yi = y_work[i];
            y_work[i] = 0.0;
            let p_start = self.l.col_starts[i];
            let p_end = self.work.l_next[i];
            axpy_l_col(
                l_rows,
                l_vals,
                p_start,
                p_end,
                self.l.contig_from[i],
                yi,
                y_work,
            );
            flops += (p_end - p_start + 1) as u64;
            let l_ki = yi / self.l.d[i];
            dk -= l_ki * yi;
            debug_assert_eq!(l_rows[p_end], k);
            l_vals[p_end] = l_ki;
            self.work.l_next[i] = p_end + 1;
        }
        (dk, flops)
    }

    fn eliminate_row_k(&mut self, k: usize, top: usize, reg_d: f64) -> Result<u64, CholeskyError> {
        let raw_diag = self.work.y_work[k];
        let (mut dk, flops) = self.eliminate_sparse_pattern(k, top);
        if !dk.is_finite() || dk < -1e-2 * (1.0 + raw_diag.abs()) {
            return Err(CholeskyError::NumericalFailure);
        }
        let floor = MIN_DIAG_FLOOR.max(reg_d).max(1e-14 * raw_diag.abs());
        if dk < floor {
            dk = floor;
            self.regularized_pivots += 1;
        }
        self.l.d[k] = dk;
        Ok(flops)
    }

    fn eliminate_tail_row_k(&mut self, k: usize, top: usize) -> u64 {
        let tail_start = self.l.tail_start;
        let r = k - tail_start;
        self.dense_tail.raw_diag[r] = self.work.y_work[k];
        let (dk, flops) = self.eliminate_sparse_pattern(k, top);
        let ld = self.dense_tail.ld;
        let dst = &mut self.dense_tail.l[r * ld..r * ld + r];
        let src = &mut self.work.y_work[tail_start..k];
        dst.copy_from_slice(src);
        src.fill(0.0);
        self.dense_tail.l[r * ld + r] = dk;
        flops
    }

    fn factor_woodbury(&mut self, theta: &[f64]) -> Result<(), CholeskyError> {
        let k = self.woodbury.dense_cols.len();
        self.woodbury.u.fill(0.0);
        let mut w_col = vec![0.0_f64; self.m];
        for c in 0..k {
            let s = theta[self.woodbury.dense_cols[c]].max(0.0).sqrt();
            let base = c * self.m;
            for pos in self.woodbury.d_col_starts[c]..self.woodbury.d_col_starts[c + 1] {
                self.woodbury.u[base + self.woodbury.d_col_rows[pos]] =
                    s * self.woodbury.d_col_vals[pos];
            }
            let rhs = self.woodbury.u[base..base + self.m].to_vec();
            self.solve_raw(&rhs, &mut w_col);
            self.woodbury.w[base..base + self.m].copy_from_slice(&w_col);
        }
        self.woodbury.build_capacitance(self.m)
    }
}

// ---------------------------------------------------------------------------
// Symbolic analysis & Minimum-Degree ordering
// ---------------------------------------------------------------------------

fn validate_csc_len(col_starts: &[usize], nnz: usize) -> Result<usize, CholeskyError> {
    if col_starts.is_empty() {
        return Err(CholeskyError::InvalidDimensions);
    }
    let n_cols = col_starts.len() - 1;
    if col_starts[n_cols] != nnz {
        return Err(CholeskyError::InvalidDimensions);
    }
    Ok(n_cols)
}

fn invert_perm(perm: &[usize]) -> Vec<usize> {
    let mut inv = vec![0usize; perm.len()];
    for (pos, &orig) in perm.iter().enumerate() {
        inv[orig] = pos;
    }
    inv
}

fn mmd_work_cap(max_factor_nnz: usize) -> u64 {
    (max_factor_nnz as u64)
        .saturating_mul(25)
        .clamp(20_000_000, 120_000_000)
}

fn inf_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()))
}

/// Computes a deterministic fill-reducing Minimum-Degree permutation via quotient-graph absorption.
#[must_use]
pub fn order_mmd(m: usize, adj: &[Vec<usize>]) -> Vec<usize> {
    order_mmd_bounded(m, adj, u64::MAX).unwrap_or_else(|_| (0..m).collect())
}

/// Computes a deterministic Minimum-Degree permutation bounded by `work_cap` work units.
///
/// # Errors
/// Returns [`CholeskyError::FactorTooLarge`] when ordering work exceeds `work_cap`
/// or the active work stop.
pub fn order_mmd_bounded(
    m: usize,
    adj: &[Vec<usize>],
    work_cap: u64,
) -> Result<Vec<usize>, CholeskyError> {
    if m == 0 {
        return Ok(Vec::new());
    }
    let mut work = (m as u64).saturating_add(adj.iter().map(|v| v.len() as u64).sum::<u64>());
    crate::work::add(work);
    if work > work_cap || crate::work::stop_reached() {
        return Err(CholeskyError::FactorTooLarge);
    }

    let mut eliminated = vec![false; m];
    let mut var_adj: Vec<Vec<usize>> = adj.to_vec();
    let mut var_elems: Vec<Vec<usize>> = vec![Vec::new(); m];
    let mut elem_vars: Vec<Vec<usize>> = Vec::new();
    let mut elem_absorbed: Vec<bool> = Vec::new();
    let mut deg: Vec<usize> = adj.iter().map(Vec::len).collect();
    let mut heap: BinaryHeap<Reverse<(usize, usize)>> = deg
        .iter()
        .enumerate()
        .map(|(v, &d)| Reverse((d, v)))
        .collect();
    let (mut mark, mut stamp) = (vec![0u32; m], 0u32);
    let (mut perm, mut pending_work) = (Vec::with_capacity(m), 0u64);

    while perm.len() < m {
        let Some(Reverse((d, u))) = heap.pop() else {
            break;
        };
        if eliminated[u] || d != deg[u] {
            continue;
        }
        eliminated[u] = true;
        perm.push(u);
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            mark.fill(0);
            stamp = 1;
        }
        mark[u] = stamp;

        let mut reach = Vec::new();
        for &w in &var_adj[u] {
            if !eliminated[w] && mark[w] != stamp {
                mark[w] = stamp;
                reach.push(w);
            }
        }
        pending_work = pending_work.saturating_add(var_adj[u].len() as u64 + 1);
        var_adj[u].clear();
        for &e in &var_elems[u] {
            if elem_absorbed[e] {
                continue;
            }
            elem_absorbed[e] = true;
            pending_work = pending_work.saturating_add(elem_vars[e].len() as u64 + 1);
            for &w in &elem_vars[e] {
                if !eliminated[w] && mark[w] != stamp {
                    mark[w] = stamp;
                    reach.push(w);
                }
            }
            elem_vars[e].clear();
        }
        var_elems[u].clear();
        flush_mmd_work(&mut work, &mut pending_work, work_cap, false)?;

        if reach.is_empty() {
            continue;
        }
        let (e_new, r_len) = (elem_vars.len(), reach.len());
        elem_vars.push(reach);
        elem_absorbed.push(false);
        let rem_nodes = m.saturating_sub(perm.len() + 1);

        for idx in 0..r_len {
            let w = elem_vars[e_new][idx];
            pending_work =
                pending_work.saturating_add((var_adj[w].len() + var_elems[w].len() + 2) as u64);
            var_adj[w].retain(|&x| !eliminated[x] && mark[x] != stamp);
            var_elems[w].retain(|&e| !elem_absorbed[e]);
            var_elems[w].push(e_new);

            let mut d_w = var_adj[w].len() + r_len.saturating_sub(1);
            for &e in &var_elems[w] {
                if e != e_new {
                    d_w += elem_vars[e].len().saturating_sub(1);
                }
            }
            pending_work = pending_work.saturating_add(var_elems[w].len() as u64);
            d_w = d_w.min(rem_nodes);
            if d_w != deg[w] {
                deg[w] = d_w;
                heap.push(Reverse((d_w, w)));
            }
            flush_mmd_work(&mut work, &mut pending_work, work_cap, false)?;
        }
    }
    let _ = flush_mmd_work(&mut work, &mut pending_work, work_cap, true);
    Ok(perm)
}

#[inline]
fn flush_mmd_work(
    work: &mut u64,
    pending: &mut u64,
    work_cap: u64,
    force: bool,
) -> Result<(), CholeskyError> {
    if work.saturating_add(*pending) > work_cap {
        crate::work::add(*pending);
        *work = work.saturating_add(*pending);
        *pending = 0;
        return Err(CholeskyError::FactorTooLarge);
    }
    if force || *pending >= 4096 {
        crate::work::add(*pending);
        *work = work.saturating_add(*pending);
        *pending = 0;
        if crate::work::stop_reached() {
            return Err(CholeskyError::FactorTooLarge);
        }
    }
    Ok(())
}

fn split_dense_columns(m: usize, n_cols: usize, col_starts: &[usize]) -> (Vec<usize>, Vec<usize>) {
    if m < 64 {
        return ((0..n_cols).collect(), Vec::new());
    }
    let thresh = (m / 8).clamp(32, 256);
    let mut dense_cands: Vec<(usize, usize)> = (0..n_cols)
        .filter_map(|j| {
            let len = col_starts[j + 1] - col_starts[j];
            (len > thresh).then_some((len, j))
        })
        .collect();
    dense_cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    dense_cands.truncate(MAX_DENSE_COLS);

    let mut is_dense = vec![false; n_cols];
    let mut dense_cols: Vec<usize> = dense_cands
        .into_iter()
        .map(|(_, j)| {
            is_dense[j] = true;
            j
        })
        .collect();
    dense_cols.sort_unstable();
    let sparse_cols: Vec<usize> = (0..n_cols).filter(|&j| !is_dense[j]).collect();
    (sparse_cols, dense_cols)
}

fn build_normal_adj(
    m: usize,
    sparse_cols: &[usize],
    col_starts: &[usize],
    col_rows: &[usize],
    max_factor_nnz: usize,
) -> Result<Vec<Vec<usize>>, CholeskyError> {
    let mut row_cols: Vec<Vec<usize>> = vec![Vec::new(); m];
    for (s_idx, &orig_c) in sparse_cols.iter().enumerate() {
        let slice = &col_rows[col_starts[orig_c]..col_starts[orig_c + 1]];
        if slice.len() <= 1 {
            continue;
        }
        for &r in slice {
            if r >= m {
                return Err(CholeskyError::InvalidDimensions);
            }
            row_cols[r].push(s_idx);
        }
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); m];
    let mut mark = vec![NONE; m];
    let (mut total_edges, edge_cap) = (0usize, max_factor_nnz.saturating_mul(2));
    let (mut work, work_cap) = (
        0u64,
        (max_factor_nnz as u64).saturating_mul(40).max(40_000_000),
    );
    for r in 0..m {
        mark[r] = r;
        for &s_idx in &row_cols[r] {
            let orig_c = sparse_cols[s_idx];
            let slice = &col_rows[col_starts[orig_c]..col_starts[orig_c + 1]];
            work = work.saturating_add(slice.len() as u64);
            for &r2 in slice {
                if mark[r2] != r {
                    mark[r2] = r;
                    adj[r].push(r2);
                }
            }
            if work > work_cap {
                crate::work::add(work);
                return Err(CholeskyError::FactorTooLarge);
            }
        }
        total_edges = total_edges.saturating_add(adj[r].len());
        if total_edges > edge_cap {
            crate::work::add(work);
            return Err(CholeskyError::FactorTooLarge);
        }
    }
    crate::work::add(work);
    Ok(adj)
}

struct SymbolicCounts {
    parent: Vec<usize>,
    col_counts: Vec<usize>,
    upper: Vec<Vec<usize>>,
    total_l_nnz: usize,
    est_flops: u64,
    dense_tail: usize,
}

struct SymbolicPattern {
    parent: Vec<usize>,
    l_col_starts: Vec<usize>,
    l_col_rows: Vec<usize>,
    l_contig_from: Vec<usize>,
    total_l_nnz: usize,
    est_flops: u64,
    dense_tail: usize,
    tail_dim: usize,
}

fn symbolic_etree_and_counts(
    m: usize,
    perm: &[usize],
    inv_perm: &[usize],
    adj: &[Vec<usize>],
    max_factor_nnz: usize,
) -> Result<SymbolicCounts, CholeskyError> {
    let mut upper: Vec<Vec<usize>> = vec![Vec::new(); m];
    for (k, &orig) in perm.iter().enumerate().take(m) {
        for &nb in &adj[orig] {
            let p_nb = inv_perm[nb];
            if p_nb < k {
                upper[k].push(p_nb);
            }
        }
    }

    let (mut parent, mut ancestor) = (vec![NONE; m], vec![NONE; m]);
    for (k, cols) in upper.iter().enumerate() {
        for &i in cols {
            let mut r = i;
            while r != NONE && r != k {
                let next = ancestor[r];
                ancestor[r] = k;
                if next == NONE {
                    parent[r] = k;
                }
                r = next;
            }
        }
    }

    let (mut col_counts, mut flag, mut total_l_nnz) = (vec![0usize; m], vec![NONE; m], 0usize);
    for (k, cols) in upper.iter().enumerate() {
        flag[k] = k;
        for &i in cols {
            let mut j = i;
            while j != NONE && flag[j] != k {
                flag[j] = k;
                col_counts[j] += 1;
                total_l_nnz += 1;
                if total_l_nnz > max_factor_nnz {
                    crate::work::add((m + total_l_nnz) as u64);
                    return Err(CholeskyError::FactorTooLarge);
                }
                j = parent[j];
            }
        }
    }

    let est_flops = col_counts.iter().fold(0u64, |acc, &len| {
        let l = len as u64;
        acc.saturating_add(l.saturating_mul(l + 1) / 2)
    });
    let dense_tail = (0..m)
        .rev()
        .take_while(|&j| col_counts[j] == m - 1 - j)
        .count();
    crate::work::add((m + total_l_nnz) as u64);
    Ok(SymbolicCounts {
        parent,
        col_counts,
        upper,
        total_l_nnz,
        est_flops,
        dense_tail,
    })
}

fn symbolic_etree_and_l(
    m: usize,
    perm: &[usize],
    inv_perm: &[usize],
    adj: &[Vec<usize>],
    max_factor_nnz: usize,
    dense_tail_min: usize,
) -> Result<SymbolicPattern, CholeskyError> {
    let counts = symbolic_etree_and_counts(m, perm, inv_perm, adj, max_factor_nnz)?;
    let tail_dim = if counts.dense_tail >= dense_tail_min {
        counts.dense_tail
    } else {
        0
    };
    let tail_start = m - tail_dim;

    let mut l_col_starts = vec![0usize; m + 1];
    for j in 0..tail_start {
        l_col_starts[j + 1] = l_col_starts[j] + counts.col_counts[j];
    }
    let sparse_l_nnz = l_col_starts[tail_start];
    l_col_starts[tail_start + 1..=m].fill(sparse_l_nnz);

    let mut l_col_rows = vec![0usize; sparse_l_nnz];
    let mut cursor = l_col_starts[..tail_start].to_vec();
    let mut flag = vec![NONE; m];
    for (k, cols) in counts.upper.iter().enumerate() {
        flag[k] = k;
        for &i in cols {
            let mut j = i;
            while j < tail_start && flag[j] != k {
                flag[j] = k;
                l_col_rows[cursor[j]] = k;
                cursor[j] += 1;
                j = counts.parent[j];
            }
        }
    }

    let mut l_contig_from = vec![0usize; tail_start];
    for j in 0..tail_start {
        let (start, end) = (l_col_starts[j], l_col_starts[j + 1]);
        let mut c = end;
        if start < end {
            c = end - 1;
            while c > start && l_col_rows[c - 1] + 1 == l_col_rows[c] {
                c -= 1;
            }
        }
        l_contig_from[j] = c;
    }

    Ok(SymbolicPattern {
        parent: counts.parent,
        l_col_starts,
        l_col_rows,
        l_contig_from,
        total_l_nnz: counts.total_l_nnz,
        est_flops: counts.est_flops,
        dense_tail: counts.dense_tail,
        tail_dim,
    })
}

fn extract_dense_csc(
    dense_cols: &[usize],
    col_starts: &[usize],
    col_rows: &[usize],
    col_vals: &[f64],
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let mut starts = Vec::with_capacity(dense_cols.len() + 1);
    starts.push(0);
    let (mut rows, mut vals) = (Vec::new(), Vec::new());
    for &orig_c in dense_cols {
        rows.extend_from_slice(&col_rows[col_starts[orig_c]..col_starts[orig_c + 1]]);
        vals.extend_from_slice(&col_vals[col_starts[orig_c]..col_starts[orig_c + 1]]);
        starts.push(rows.len());
    }
    (starts, rows, vals)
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
        for j in 0..chol.l.tail_start {
            for p in chol.l.col_starts[j]..chol.l.col_starts[j + 1] {
                l_mat[chol.l.col_rows[p] * m + j] = chol.l.col_vals[p];
            }
        }
        let (d, ld) = (chol.dense_tail.dim, chol.dense_tail.ld);
        for r in 0..d {
            for c in 0..r {
                l_mat[(chol.l.tail_start + r) * m + (chol.l.tail_start + c)] =
                    chol.dense_tail.l[r * ld + c];
            }
        }

        let mut prod = vec![0.0_f64; m * m];
        for i in 0..m {
            for j in 0..=i {
                let mut sum = 0.0;
                for k in 0..=j {
                    sum += l_mat[i * m + k] * chol.l.d[k] * l_mat[j * m + k];
                }
                let (oi, oj) = (chol.perm[i], chol.perm[j]);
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
        let (mut col_rows, mut col_vals) = (Vec::new(), Vec::new());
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
        let (m, n) = (24usize, 48usize);
        let (mut col_starts, mut col_rows, mut col_vals) = (vec![0usize], Vec::new(), Vec::new());
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next_f = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((seed >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
        };
        for j in 0..n {
            let mut rows = vec![j % m, (j * 5 + 3) % m, (j * 11 + 7) % m];
            rows.sort_unstable();
            rows.dedup();
            for r in rows {
                col_rows.push(r);
                col_vals.push(next_f() + 1.5);
            }
            col_starts.push(col_rows.len());
        }
        let theta: Vec<f64> = (0..n).map(|j| 0.5 + (j as f64) * 0.1).collect();
        let (diag_extra, reg_d) = (vec![0.25; m], 1e-12);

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
            let err = matvec_normal(m, &view, &x)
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
        let (theta, diag_extra, reg_d) = (vec![1.0, 1.0, 1.0], vec![0.0; m], 1e-10);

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
            let err = matvec_normal(m, &view, &x)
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
        let (mut col_starts, mut col_rows, mut col_vals) = (vec![0usize], Vec::new(), Vec::new());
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
        let (theta, diag_extra, reg_d) = (vec![1.5; n], vec![0.5; m], 1e-12);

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
            let err = matvec_normal(m, &view, &x)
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
        let col_starts = vec![0, m];
        let col_rows: Vec<usize> = (0..m).collect();
        let col_vals = vec![1.0; m];
        let res = SparseCholesky::symbolic_normal_eq(m, &col_starts, &col_rows, &col_vals, 50);
        assert_eq!(res.err(), Some(CholeskyError::FactorTooLarge));
    }

    #[test]
    fn dense_tail_blocked_matches_sparse_ldl_on_spd() {
        let fx = make_sparse_plus_dense_tail_spd(36, 75);
        let (m, reg_d) = (fx.m, 1e-12);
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
            let (mut xb, mut xs) = (vec![0.0; m], vec![0.0; m]);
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
        let (reg_d, sparse_m, dense_m) = (1e-12, 25usize, 135usize);
        let m2 = sparse_m + dense_m;
        let (mut c_starts, mut c_rows, mut c_vals) = (vec![0usize], Vec::new(), Vec::new());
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
            let (mut xb, mut xs) = (vec![0.0; m2], vec![0.0; m2]);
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
            let res = matvec_normal(m2, &view, &xb)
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
        let adj: Vec<Vec<usize>> = (0..m)
            .map(|i| (0..m).filter(|&j| j != i).collect())
            .collect();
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
        let adj: Vec<Vec<usize>> = (0..d)
            .map(|i| (0..d).filter(|&j| j != i).collect())
            .collect();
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
