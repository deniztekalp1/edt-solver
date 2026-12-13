//! Sparse Markowitz LU factorization with threshold partial pivoting and eta-file updates.
//!
//! Represents a basis matrix `B` (dimension `m x m`) as `P B_0 Q = L U` followed by a
//! product of elementary eta matrices `B = B_0 E_1 E_2 ... E_k`.
//! Both `L` and `U` are stored in CSC and CSR formats so that FTRAN (`B x = b`) and
//! BTRAN (`B^T y = c`) can skip zero entries and use sparse reachability (Gilbert-Peierls DFS)
//! on hyper-sparse right-hand sides.

const PIVOT_ZERO_TOL: f64 = 1e-12;
const DROP_TOL: f64 = 1e-15;
const THRESHOLD_U: f64 = 0.1;
const MARKOWITZ_SEARCH_LIMIT: usize = 6;

/// Result of factorizing an `m x m` basis matrix.
#[derive(Debug, Clone)]
pub struct FactorResult {
    /// Positions `k` in `0..m` where no numerically acceptable pivot existed.
    pub singular_cols: Vec<usize>,
    /// Original row indices that were left unmatched due to singularity.
    pub singular_rows: Vec<usize>,
    /// Total nonzeros in `L` and `U`.
    pub lu_nnz: usize,
}

/// Elementary column replacement matrix `E` differing from `I` only in column `pivot_pos`.
#[derive(Debug, Clone)]
struct EtaVector {
    pivot_pos: usize,
    pivot_val: f64,
    /// Off-diagonal entries `(row, val)` with `row != pivot_pos`.
    entries: Vec<(usize, f64)>,
}

/// Sparse LU factorization of a basis matrix `B_0` plus eta-file updates.
#[derive(Debug, Clone)]
pub struct BasisFactor {
    dim: usize,
    /// Row permutation: permuted row `k` corresponds to original row `row_perm[k]`.
    row_perm: Vec<usize>,
    /// Inverse row permutation: original row `r` is at permuted position `row_inv[r]`.
    row_inv: Vec<usize>,
    /// Column permutation: permuted col `k` corresponds to basis col `col_perm[k]`.
    col_perm: Vec<usize>,
    /// Inverse column permutation: basis col `c` is at permuted position `col_inv[c]`.
    col_inv: Vec<usize>,

    /// Unit lower triangular `L` (strictly lower entries) stored by columns (for FTRAN).
    l_col_starts: Vec<usize>,
    l_col_rows: Vec<usize>,
    l_col_vals: Vec<f64>,

    /// Strictly lower `L` stored by rows (for push-based BTRAN `L^T`).
    l_row_starts: Vec<usize>,
    l_row_cols: Vec<usize>,
    l_row_vals: Vec<f64>,

    /// Diagonal entries of `U` in permuted order.
    u_diag: Vec<f64>,

    /// Strictly upper `U` stored by rows (for push-based BTRAN `U^T`).
    u_row_starts: Vec<usize>,
    u_row_cols: Vec<usize>,
    u_row_vals: Vec<f64>,

    /// Strictly upper `U` stored by columns (for push-based FTRAN `U`).
    u_col_starts: Vec<usize>,
    u_col_rows: Vec<usize>,
    u_col_vals: Vec<f64>,

    lu_nnz: usize,
    etas: Vec<EtaVector>,
    eta_nnz: usize,

    // Reusable scratch buffers for sparse solves (zero per-pivot heap allocations).
    work: Vec<f64>,
    mark: Vec<u32>,
    stamp: u32,
    dfs_stack: Vec<(usize, usize)>,
    order: Vec<usize>,
    seeds_buf: Vec<(usize, f64)>,
    dense_buf: Vec<f64>,
}

/// Sparse vector represented as parallel `(indices, values)` or dense-backed index list.
#[derive(Debug, Clone, Default)]
pub struct SparseVec {
    pub indices: Vec<usize>,
    pub values: Vec<f64>,
}

impl SparseVec {
    pub fn clear(&mut self) {
        self.indices.clear();
        self.values.clear();
    }

    pub fn push(&mut self, idx: usize, val: f64) {
        self.indices.push(idx);
        self.values.push(val);
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.indices.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }
}

impl BasisFactor {
    /// Creates an empty factorization for dimension `dim` (representing the identity matrix).
    #[must_use]
    pub fn new(dim: usize) -> Self {
        let perm: Vec<usize> = (0..dim).collect();
        Self {
            dim,
            row_perm: perm.clone(),
            row_inv: perm.clone(),
            col_perm: perm.clone(),
            col_inv: perm,
            l_col_starts: vec![0; dim + 1],
            l_col_rows: Vec::new(),
            l_col_vals: Vec::new(),
            l_row_starts: vec![0; dim + 1],
            l_row_cols: Vec::new(),
            l_row_vals: Vec::new(),
            u_diag: vec![1.0; dim],
            u_row_starts: vec![0; dim + 1],
            u_row_cols: Vec::new(),
            u_row_vals: Vec::new(),
            u_col_starts: vec![0; dim + 1],
            u_col_rows: Vec::new(),
            u_col_vals: Vec::new(),
            lu_nnz: dim,
            etas: Vec::new(),
            eta_nnz: 0,
            work: vec![0.0; dim],
            mark: vec![0; dim],
            stamp: 1,
            dfs_stack: Vec::new(),
            order: Vec::new(),
            seeds_buf: Vec::new(),
            dense_buf: vec![0.0; dim],
        }
    }

    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    #[must_use]
    pub fn num_etas(&self) -> usize {
        self.etas.len()
    }

    #[must_use]
    pub const fn eta_nnz(&self) -> usize {
        self.eta_nnz
    }

    #[must_use]
    pub const fn lu_nnz(&self) -> usize {
        self.lu_nnz
    }

    /// Returns true if the eta file is long or dense enough to warrant refactorization.
    #[must_use]
    pub fn needs_refactor(&self, max_etas: usize) -> bool {
        self.etas.len() >= max_etas || self.eta_nnz > self.lu_nnz.max(4 * self.dim).max(64)
    }

    /// Factorizes an `m x m` basis matrix provided via `fill_col(basis_pos, &mut out_entries)`.
    ///
    /// Uses singleton peeling followed by Markowitz pivot selection with threshold pivoting.
    /// If the basis is numerically singular, singular columns and rows are reported in
    /// `FactorResult` while still completing a valid nonsingular fallback on the remaining space.
    #[allow(clippy::too_many_lines)]
    pub fn factorize<F>(&mut self, dim: usize, mut fill_col: F) -> FactorResult
    where
        F: FnMut(usize, &mut Vec<(usize, f64)>),
    {
        self.dim = dim;
        self.etas.clear();
        self.eta_nnz = 0;

        if self.work.len() != dim {
            self.work.resize(dim, 0.0);
            self.mark.resize(dim, 0);
            self.dense_buf.resize(dim, 0.0);
        }

        if dim == 0 {
            self.row_perm.clear();
            self.row_inv.clear();
            self.col_perm.clear();
            self.col_inv.clear();
            self.l_col_starts = vec![0];
            self.l_col_rows.clear();
            self.l_col_vals.clear();
            self.l_row_starts = vec![0];
            self.l_row_cols.clear();
            self.l_row_vals.clear();
            self.u_diag.clear();
            self.u_row_starts = vec![0];
            self.u_row_cols.clear();
            self.u_row_vals.clear();
            self.u_col_starts = vec![0];
            self.u_col_rows.clear();
            self.u_col_vals.clear();
            self.lu_nnz = 0;
            return FactorResult {
                singular_cols: Vec::new(),
                singular_rows: Vec::new(),
                lu_nnz: 0,
            };
        }

        // Build dynamic active row and column adjacency lists.
        let mut active_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); dim];
        let mut active_cols: Vec<Vec<usize>> = vec![Vec::new(); dim];
        let mut col_buf: Vec<(usize, f64)> = Vec::new();

        for (c, col_vec) in active_cols.iter_mut().enumerate().take(dim) {
            col_buf.clear();
            fill_col(c, &mut col_buf);
            for &(r, v) in &col_buf {
                if v.abs() > DROP_TOL {
                    active_rows[r].push((c, v));
                    col_vec.push(r);
                }
            }
        }

        let mut row_eliminated = vec![false; dim];
        let mut col_eliminated = vec![false; dim];

        // Degree buckets for O(1) lowest-degree lookup (entries are lazily validated).
        let mut row_buckets: Vec<Vec<usize>> = vec![Vec::new(); dim + 1];
        let mut col_buckets: Vec<Vec<usize>> = vec![Vec::new(); dim + 1];
        for r in 0..dim {
            row_buckets[active_rows[r].len()].push(r);
        }
        for c in 0..dim {
            col_buckets[active_cols[c].len()].push(c);
        }
        let mut min_row_deg = 1usize;
        let mut min_col_deg = 1usize;

        let mut row_perm = Vec::with_capacity(dim);
        let mut col_perm = Vec::with_capacity(dim);
        let mut u_diag = Vec::with_capacity(dim);

        // Temporarily store L columns in original row indices and U rows in original col indices.
        let mut l_raw_cols: Vec<Vec<(usize, f64)>> = Vec::with_capacity(dim);
        let mut u_raw_rows: Vec<Vec<(usize, f64)>> = Vec::with_capacity(dim);

        let mut singular_cols = Vec::new();
        let mut singular_rows = Vec::new();

        // Dense workspace for row elimination (reused every step).
        let mut elim_vals = vec![0.0_f64; dim];
        let mut elim_mark = vec![0u32; dim];
        let mut elim_stamp = 1u32;
        let mut touched_cols: Vec<usize> = Vec::new();

        for _step in 0..dim {
            let pivot_choice = select_pivot(
                dim,
                &active_rows,
                &active_cols,
                &row_eliminated,
                &col_eliminated,
                &mut row_buckets,
                &mut col_buckets,
                &mut min_row_deg,
                &mut min_col_deg,
            );

            let Some((piv_r, piv_c, piv_val)) = pivot_choice else {
                // Remaining active rows/columns are numerically singular.
                for (r, &elim) in row_eliminated.iter().enumerate().take(dim) {
                    if !elim {
                        singular_rows.push(r);
                    }
                }
                for (c, &elim) in col_eliminated.iter().enumerate().take(dim) {
                    if !elim {
                        singular_cols.push(c);
                    }
                }
                for (&r, &c) in singular_rows.iter().zip(singular_cols.iter()) {
                    row_eliminated[r] = true;
                    col_eliminated[c] = true;
                    row_perm.push(r);
                    col_perm.push(c);
                    u_diag.push(1.0);
                    l_raw_cols.push(Vec::new());
                    u_raw_rows.push(Vec::new());
                }
                break;
            };

            row_eliminated[piv_r] = true;
            col_eliminated[piv_c] = true;
            row_perm.push(piv_r);
            col_perm.push(piv_c);
            u_diag.push(piv_val);

            // Extract pivot row entries (excluding piv_c) into U.
            let piv_row_entries = std::mem::take(&mut active_rows[piv_r]);
            let mut u_row = Vec::with_capacity(piv_row_entries.len().saturating_sub(1));
            for (c, v) in piv_row_entries {
                if c != piv_c && !col_eliminated[c] {
                    u_row.push((c, v));
                }
            }

            // Collect active rows containing piv_c (excluding piv_r).
            let piv_col_rows = std::mem::take(&mut active_cols[piv_c]);
            let mut l_col = Vec::new();

            if u_row.is_empty() {
                // Row singleton: no fill-in! Just record L multipliers and remove piv_c from those rows.
                for r in piv_col_rows {
                    if r == piv_r || row_eliminated[r] {
                        continue;
                    }
                    if let Some(pos) = active_rows[r].iter().position(|&(c, _)| c == piv_c) {
                        let a_rc = active_rows[r][pos].1;
                        active_rows[r].swap_remove(pos);
                        let mult = a_rc / piv_val;
                        if mult.abs() > DROP_TOL {
                            l_col.push((r, mult));
                        }
                        let new_deg = active_rows[r].len();
                        row_buckets[new_deg].push(r);
                        if new_deg > 0 && new_deg < min_row_deg {
                            min_row_deg = new_deg;
                        }
                    }
                }
            } else {
                // Remove piv_r from column lists of columns in u_row.
                for &(c, _) in &u_row {
                    if let Some(pos) = active_cols[c].iter().position(|&rr| rr == piv_r) {
                        active_cols[c].swap_remove(pos);
                        let new_deg = active_cols[c].len();
                        col_buckets[new_deg].push(c);
                        if new_deg > 0 && new_deg < min_col_deg {
                            min_col_deg = new_deg;
                        }
                    }
                }

                // Perform Gaussian elimination on each remaining row containing piv_c.
                for r in piv_col_rows {
                    if r == piv_r || row_eliminated[r] {
                        continue;
                    }
                    let Some(pos) = active_rows[r].iter().position(|&(c, _)| c == piv_c) else {
                        continue;
                    };
                    let a_rc = active_rows[r][pos].1;
                    active_rows[r].swap_remove(pos);
                    let mult = a_rc / piv_val;
                    if mult.abs() <= DROP_TOL {
                        let new_deg = active_rows[r].len();
                        row_buckets[new_deg].push(r);
                        if new_deg > 0 && new_deg < min_row_deg {
                            min_row_deg = new_deg;
                        }
                        continue;
                    }
                    l_col.push((r, mult));

                    // Scatter active_rows[r] into elim_vals.
                    elim_stamp = elim_stamp.wrapping_add(1);
                    if elim_stamp == 0 {
                        elim_mark.fill(0);
                        elim_stamp = 1;
                    }
                    touched_cols.clear();

                    for &(c, v) in &active_rows[r] {
                        if !col_eliminated[c] {
                            elim_mark[c] = elim_stamp;
                            elim_vals[c] = v;
                            touched_cols.push(c);
                        }
                    }

                    // Subtract mult * u_row.
                    for &(c, u_val) in &u_row {
                        let delta = -mult * u_val;
                        if elim_mark[c] == elim_stamp {
                            elim_vals[c] += delta;
                        } else {
                            elim_mark[c] = elim_stamp;
                            elim_vals[c] = delta;
                            touched_cols.push(c);
                            // New fill-in in column c.
                            active_cols[c].push(r);
                            let new_deg = active_cols[c].len();
                            col_buckets[new_deg].push(c);
                            if new_deg > 0 && new_deg < min_col_deg {
                                min_col_deg = new_deg;
                            }
                        }
                    }

                    // Gather back into active_rows[r], dropping numerical zeros.
                    active_rows[r].clear();
                    for &c in &touched_cols {
                        let v = elim_vals[c];
                        if v.abs() > DROP_TOL {
                            active_rows[r].push((c, v));
                        } else if let Some(p) = active_cols[c].iter().position(|&rr| rr == r) {
                            active_cols[c].swap_remove(p);
                            let new_deg = active_cols[c].len();
                            col_buckets[new_deg].push(c);
                            if new_deg > 0 && new_deg < min_col_deg {
                                min_col_deg = new_deg;
                            }
                        }
                    }

                    let new_deg = active_rows[r].len();
                    row_buckets[new_deg].push(r);
                    if new_deg > 0 && new_deg < min_row_deg {
                        min_row_deg = new_deg;
                    }
                }
            }

            l_raw_cols.push(l_col);
            u_raw_rows.push(u_row);
        }

        // Build inverse permutations.
        let mut row_inv = vec![0usize; dim];
        let mut col_inv = vec![0usize; dim];
        for k in 0..dim {
            row_inv[row_perm[k]] = k;
            col_inv[col_perm[k]] = k;
        }

        // Convert L columns to permuted row indices (CSC) and transpose to CSR.
        let mut l_col_starts = Vec::with_capacity(dim + 1);
        let mut l_col_rows = Vec::new();
        let mut l_col_vals = Vec::new();
        l_col_starts.push(0);
        for col in &l_raw_cols {
            for &(orig_r, val) in col {
                l_col_rows.push(row_inv[orig_r]);
                l_col_vals.push(val);
            }
            l_col_starts.push(l_col_rows.len());
        }
        let (l_row_starts, l_row_cols, l_row_vals) =
            transpose_sparse(dim, &l_col_starts, &l_col_rows, &l_col_vals);

        // Convert U rows to permuted col indices (CSR) and transpose to CSC.
        let mut u_row_starts = Vec::with_capacity(dim + 1);
        let mut u_row_cols = Vec::new();
        let mut u_row_vals = Vec::new();
        u_row_starts.push(0);
        for row in &u_raw_rows {
            for &(orig_c, val) in row {
                u_row_cols.push(col_inv[orig_c]);
                u_row_vals.push(val);
            }
            u_row_starts.push(u_row_cols.len());
        }
        let (u_col_starts, u_col_rows, u_col_vals) =
            transpose_sparse(dim, &u_row_starts, &u_row_cols, &u_row_vals);

        let lu_nnz = l_col_vals.len() + u_row_vals.len() + dim;

        self.row_perm = row_perm;
        self.row_inv = row_inv;
        self.col_perm = col_perm;
        self.col_inv = col_inv;
        self.l_col_starts = l_col_starts;
        self.l_col_rows = l_col_rows;
        self.l_col_vals = l_col_vals;
        self.l_row_starts = l_row_starts;
        self.l_row_cols = l_row_cols;
        self.l_row_vals = l_row_vals;
        self.u_diag = u_diag;
        self.u_row_starts = u_row_starts;
        self.u_row_cols = u_row_cols;
        self.u_row_vals = u_row_vals;
        self.u_col_starts = u_col_starts;
        self.u_col_rows = u_col_rows;
        self.u_col_vals = u_col_vals;
        self.lu_nnz = lu_nnz;

        FactorResult {
            singular_cols,
            singular_rows,
            lu_nnz,
        }
    }

    /// Appends an eta update for replacing basis column `pivot_pos` with `alpha = B^{-1} a_q`.
    ///
    /// Returns `false` if the pivot value is too small.
    pub fn push_eta(&mut self, pivot_pos: usize, alpha: &SparseVec) -> bool {
        let mut pivot_val = 0.0_f64;
        let mut entries = Vec::with_capacity(alpha.len());
        for (&idx, &val) in alpha.indices.iter().zip(alpha.values.iter()) {
            if idx == pivot_pos {
                pivot_val = val;
            } else if val.abs() > DROP_TOL {
                entries.push((idx, val));
            }
        }
        if pivot_val.abs() <= PIVOT_ZERO_TOL {
            return false;
        }
        self.eta_nnz += entries.len() + 1;
        self.etas.push(EtaVector {
            pivot_pos,
            pivot_val,
            entries,
        });
        true
    }

    /// Solves `B x = b` for dense right-hand side `b` (overwriting `rhs` in place with `x`).
    pub fn ftran_dense(&mut self, rhs: &mut [f64]) {
        let m = self.dim;
        if m == 0 {
            return;
        }

        // 1. Permute: work[k] = rhs[row_perm[k]]
        for k in 0..m {
            self.work[k] = rhs[self.row_perm[k]];
        }

        // 2. Forward solve L y = work (column-wise push)
        for k in 0..m {
            let wk = self.work[k];
            if wk == 0.0 {
                continue;
            }
            let start = self.l_col_starts[k];
            let end = self.l_col_starts[k + 1];
            for idx in start..end {
                self.work[self.l_col_rows[idx]] -= self.l_col_vals[idx] * wk;
            }
        }

        // 3. Backward solve U z = y (column-wise push)
        for k in (0..m).rev() {
            let wk = self.work[k];
            if wk == 0.0 {
                continue;
            }
            let zk = wk / self.u_diag[k];
            self.work[k] = zk;
            let start = self.u_col_starts[k];
            let end = self.u_col_starts[k + 1];
            for idx in start..end {
                self.work[self.u_col_rows[idx]] -= self.u_col_vals[idx] * zk;
            }
        }

        // 4. Unpermute: rhs[col_perm[k]] = work[k]
        for k in 0..m {
            rhs[self.col_perm[k]] = self.work[k];
        }

        // 5. Apply eta matrices E_1^{-1}, ..., E_t^{-1} in forward order
        for eta in &self.etas {
            let wp = rhs[eta.pivot_pos];
            if wp == 0.0 {
                continue;
            }
            let t = wp / eta.pivot_val;
            rhs[eta.pivot_pos] = t;
            for &(row, val) in &eta.entries {
                rhs[row] -= val * t;
            }
        }
    }

    /// Solves `B x = b` for a sparse right-hand side `rhs_entries` and writes sparse result into `out`.
    #[allow(clippy::too_many_lines)]
    pub fn ftran_sparse(&mut self, rhs_entries: &[(usize, f64)], out: &mut SparseVec) {
        out.clear();
        let m = self.dim;
        if m == 0 || rhs_entries.is_empty() {
            return;
        }

        // Hyper-sparse threshold: if RHS is dense or etas are numerous, use dense solve.
        if rhs_entries.len() * 8 >= m || self.etas.len() > 80 {
            let mut buf = std::mem::take(&mut self.dense_buf);
            buf.fill(0.0);
            for &(r, v) in rhs_entries {
                buf[r] += v;
            }
            self.ftran_dense(&mut buf);
            for (i, &v) in buf.iter().enumerate() {
                if v.abs() > DROP_TOL {
                    out.push(i, v);
                }
            }
            self.dense_buf = buf;
            return;
        }

        // Phase 1: L solve via Gilbert-Peierls reachability on L (CSC).
        let stamp_l = self.next_stamp();
        self.order.clear();
        for &(r, v) in rhs_entries {
            let k = self.row_inv[r];
            if self.mark[k] == stamp_l {
                self.work[k] += v;
            } else {
                self.work[k] = v;
                dfs_reach(
                    k,
                    &self.l_col_starts,
                    &self.l_col_rows,
                    &mut self.mark,
                    stamp_l,
                    &mut self.dfs_stack,
                    &mut self.order,
                    &mut self.work,
                );
            }
        }

        // Process L in topological order (reverse of postorder in self.order).
        for idx_pos in (0..self.order.len()).rev() {
            let k = self.order[idx_pos];
            let wk = self.work[k];
            if wk == 0.0 {
                continue;
            }
            let start = self.l_col_starts[k];
            let end = self.l_col_starts[k + 1];
            for idx in start..end {
                self.work[self.l_col_rows[idx]] -= self.l_col_vals[idx] * wk;
            }
        }

        // Phase 2: U solve via Gilbert-Peierls reachability on U (CSC).
        // Copy L nonzeros as seeds for U solve using reusable buffer.
        self.seeds_buf.clear();
        for &k in &self.order {
            let v = self.work[k];
            self.work[k] = 0.0;
            if v.abs() > DROP_TOL {
                self.seeds_buf.push((k, v));
            }
        }

        let stamp_u = self.next_stamp();
        self.order.clear();
        for idx in 0..self.seeds_buf.len() {
            let (k, v) = self.seeds_buf[idx];
            if self.mark[k] == stamp_u {
                self.work[k] += v;
            } else {
                self.work[k] = v;
                dfs_reach(
                    k,
                    &self.u_col_starts,
                    &self.u_col_rows,
                    &mut self.mark,
                    stamp_u,
                    &mut self.dfs_stack,
                    &mut self.order,
                    &mut self.work,
                );
            }
        }

        for idx_pos in (0..self.order.len()).rev() {
            let k = self.order[idx_pos];
            let wk = self.work[k];
            if wk == 0.0 {
                continue;
            }
            let zk = wk / self.u_diag[k];
            self.work[k] = zk;
            let start = self.u_col_starts[k];
            let end = self.u_col_starts[k + 1];
            for idx in start..end {
                self.work[self.u_col_rows[idx]] -= self.u_col_vals[idx] * zk;
            }
        }

        // Unpermute into basis-position space and apply eta updates.
        if self.etas.is_empty() {
            for &k in &self.order {
                let v = self.work[k];
                self.work[k] = 0.0;
                if v.abs() > DROP_TOL {
                    out.push(self.col_perm[k], v);
                }
            }
            return;
        }

        // Scatter unpermuted values into `work` using a fresh stamp so eta updates are sparse.
        self.seeds_buf.clear();
        for &k in &self.order {
            let v = self.work[k];
            self.work[k] = 0.0;
            if v.abs() > DROP_TOL {
                self.seeds_buf.push((self.col_perm[k], v));
            }
        }

        let stamp_e = self.next_stamp();
        self.order.clear();
        for idx in 0..self.seeds_buf.len() {
            let (pos, v) = self.seeds_buf[idx];
            self.work[pos] = v;
            self.mark[pos] = stamp_e;
            self.order.push(pos);
        }

        for eta in &self.etas {
            let p = eta.pivot_pos;
            if self.mark[p] != stamp_e || self.work[p] == 0.0 {
                continue;
            }
            let t = self.work[p] / eta.pivot_val;
            self.work[p] = t;
            for &(row, val) in &eta.entries {
                if self.mark[row] == stamp_e {
                    self.work[row] -= val * t;
                } else {
                    self.mark[row] = stamp_e;
                    self.work[row] = -val * t;
                    self.order.push(row);
                }
            }
        }

        for &pos in &self.order {
            let v = self.work[pos];
            self.work[pos] = 0.0;
            if v.abs() > DROP_TOL {
                out.push(pos, v);
            }
        }
    }

    /// Solves `B^T y = c` for dense right-hand side `c` (overwriting `rhs` in place with `y`).
    pub fn btran_dense(&mut self, rhs: &mut [f64]) {
        let m = self.dim;
        if m == 0 {
            return;
        }

        // 1. Apply eta matrices E_t^{-T}, ..., E_1^{-T} in reverse order.
        for eta in self.etas.iter().rev() {
            let mut sum = rhs[eta.pivot_pos];
            for &(row, val) in &eta.entries {
                sum -= val * rhs[row];
            }
            rhs[eta.pivot_pos] = sum / eta.pivot_val;
        }

        // 2. Permute: work[k] = rhs[col_perm[k]]
        for k in 0..m {
            self.work[k] = rhs[self.col_perm[k]];
        }

        // 3. Forward solve U^T z = work (using U rows)
        for k in 0..m {
            let wk = self.work[k];
            if wk == 0.0 {
                continue;
            }
            let zk = wk / self.u_diag[k];
            self.work[k] = zk;
            let start = self.u_row_starts[k];
            let end = self.u_row_starts[k + 1];
            for idx in start..end {
                self.work[self.u_row_cols[idx]] -= self.u_row_vals[idx] * zk;
            }
        }

        // 4. Backward solve L^T v = z (using L rows)
        for k in (0..m).rev() {
            let wk = self.work[k];
            if wk == 0.0 {
                continue;
            }
            let start = self.l_row_starts[k];
            let end = self.l_row_starts[k + 1];
            for idx in start..end {
                self.work[self.l_row_cols[idx]] -= self.l_row_vals[idx] * wk;
            }
        }

        // 5. Unpermute: rhs[row_perm[k]] = work[k]
        for k in 0..m {
            rhs[self.row_perm[k]] = self.work[k];
        }
    }

    /// Solves `B^T y = e_{basis_pos}` (single unit vector — the hot path of Dual Simplex)
    /// into sparse vector `out`.
    #[allow(clippy::too_many_lines)]
    pub fn btran_unit(&mut self, basis_pos: usize, out: &mut SparseVec) {
        out.clear();
        let m = self.dim;
        if m == 0 {
            return;
        }

        // Fast path when no etas exist: start directly with e_{col_inv[basis_pos]} in U^T space.
        self.seeds_buf.clear();
        if self.etas.is_empty() {
            self.seeds_buf.push((self.col_inv[basis_pos], 1.0));
        } else {
            // Start with sparse vector e_{basis_pos} and apply eta^{-T} in reverse order.
            let stamp_e = self.next_stamp();
            self.order.clear();
            self.work[basis_pos] = 1.0;
            self.mark[basis_pos] = stamp_e;
            self.order.push(basis_pos);

            for eta in self.etas.iter().rev() {
                let p = eta.pivot_pos;
                let mut sum = if self.mark[p] == stamp_e {
                    self.work[p]
                } else {
                    0.0
                };
                for &(row, val) in &eta.entries {
                    if self.mark[row] == stamp_e {
                        sum -= val * self.work[row];
                    }
                }
                if sum != 0.0 {
                    let new_val = sum / eta.pivot_val;
                    if self.mark[p] != stamp_e {
                        self.mark[p] = stamp_e;
                        self.order.push(p);
                    }
                    self.work[p] = new_val;
                } else if self.mark[p] == stamp_e {
                    self.work[p] = 0.0;
                }
            }

            // Permute nonzeros into U^T space.
            for &pos in &self.order {
                let v = self.work[pos];
                self.work[pos] = 0.0;
                if v.abs() > DROP_TOL {
                    self.seeds_buf.push((self.col_inv[pos], v));
                }
            }
        }

        // Phase 1: U^T solve via Gilbert-Peierls reachability on U rows.
        let stamp_u = self.next_stamp();
        self.order.clear();
        for idx in 0..self.seeds_buf.len() {
            let (k, v) = self.seeds_buf[idx];
            if self.mark[k] == stamp_u {
                self.work[k] += v;
            } else {
                self.work[k] = v;
                dfs_reach(
                    k,
                    &self.u_row_starts,
                    &self.u_row_cols,
                    &mut self.mark,
                    stamp_u,
                    &mut self.dfs_stack,
                    &mut self.order,
                    &mut self.work,
                );
            }
        }

        for idx_pos in (0..self.order.len()).rev() {
            let k = self.order[idx_pos];
            let wk = self.work[k];
            if wk == 0.0 {
                continue;
            }
            let zk = wk / self.u_diag[k];
            self.work[k] = zk;
            let start = self.u_row_starts[k];
            let end = self.u_row_starts[k + 1];
            for idx in start..end {
                self.work[self.u_row_cols[idx]] -= self.u_row_vals[idx] * zk;
            }
        }

        // Extract nonzeros as seeds for L^T solve using reusable buffer.
        self.seeds_buf.clear();
        for &k in &self.order {
            let v = self.work[k];
            self.work[k] = 0.0;
            if v.abs() > DROP_TOL {
                self.seeds_buf.push((k, v));
            }
        }

        // Phase 2: L^T solve via Gilbert-Peierls reachability on L rows.
        let stamp_l = self.next_stamp();
        self.order.clear();
        for idx in 0..self.seeds_buf.len() {
            let (k, v) = self.seeds_buf[idx];
            if self.mark[k] == stamp_l {
                self.work[k] += v;
            } else {
                self.work[k] = v;
                dfs_reach(
                    k,
                    &self.l_row_starts,
                    &self.l_row_cols,
                    &mut self.mark,
                    stamp_l,
                    &mut self.dfs_stack,
                    &mut self.order,
                    &mut self.work,
                );
            }
        }

        for idx_pos in (0..self.order.len()).rev() {
            let k = self.order[idx_pos];
            let wk = self.work[k];
            if wk == 0.0 {
                continue;
            }
            let start = self.l_row_starts[k];
            let end = self.l_row_starts[k + 1];
            for idx in start..end {
                self.work[self.l_row_cols[idx]] -= self.l_row_vals[idx] * wk;
            }
        }

        // Unpermute back to original row indices.
        for &k in &self.order {
            let v = self.work[k];
            self.work[k] = 0.0;
            if v.abs() > DROP_TOL {
                out.push(self.row_perm[k], v);
            }
        }
    }

    fn next_stamp(&mut self) -> u32 {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.mark.fill(0);
            self.stamp = 1;
        }
        self.stamp
    }
}

/// Iterative Gilbert-Peierls DFS marking reachable vertices and appending them in postorder.
#[allow(clippy::too_many_arguments)]
fn dfs_reach(
    start_node: usize,
    starts: &[usize],
    targets: &[usize],
    mark: &mut [u32],
    stamp: u32,
    stack: &mut Vec<(usize, usize)>,
    order: &mut Vec<usize>,
    work: &mut [f64],
) {
    mark[start_node] = stamp;
    stack.clear();
    stack.push((start_node, starts[start_node]));

    while let Some((node, edge_pos)) = stack.last_mut() {
        let cur = *node;
        let end = starts[cur + 1];
        if *edge_pos < end {
            let next = targets[*edge_pos];
            *edge_pos += 1;
            if mark[next] != stamp {
                mark[next] = stamp;
                work[next] = 0.0;
                stack.push((next, starts[next]));
            }
        } else {
            order.push(cur);
            stack.pop();
        }
    }
}

/// Selects the next pivot `(row, col, val)` using singleton peeling and Markowitz scoring.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn select_pivot(
    dim: usize,
    active_rows: &[Vec<(usize, f64)>],
    active_cols: &[Vec<usize>],
    row_eliminated: &[bool],
    col_eliminated: &[bool],
    row_buckets: &mut [Vec<usize>],
    col_buckets: &mut [Vec<usize>],
    min_row_deg: &mut usize,
    min_col_deg: &mut usize,
) -> Option<(usize, usize, f64)> {
    // 1. Row singletons (Markowitz count 0).
    while let Some(r) = row_buckets[1].pop() {
        if row_eliminated[r] || active_rows[r].len() != 1 {
            continue;
        }
        let (c, v) = active_rows[r][0];
        if !col_eliminated[c] && v.abs() > PIVOT_ZERO_TOL {
            return Some((r, c, v));
        }
    }

    // 2. Column singletons (Markowitz count 0).
    while let Some(c) = col_buckets[1].pop() {
        if col_eliminated[c] || active_cols[c].len() != 1 {
            continue;
        }
        let r = active_cols[c][0];
        if !row_eliminated[r]
            && let Some(&(_, v)) = active_rows[r].iter().find(|&&(cc, _)| cc == c)
            && v.abs() > PIVOT_ZERO_TOL
        {
            return Some((r, c, v));
        }
    }

    // 3. Zlatev Markowitz search across lowest-degree active rows.
    let mut best: Option<(usize, usize, f64, usize, f64)> = None; // (r, c, v, markowitz, abs_v)
    let mut inspected = 0usize;

    let mut deg = (*min_row_deg).max(2);
    while deg <= dim && inspected < MARKOWITZ_SEARCH_LIMIT {
        while let Some(r) = row_buckets[deg].pop() {
            if row_eliminated[r] || active_rows[r].len() != deg {
                continue;
            }
            // Push back onto bucket in case it isn't picked this step.
            row_buckets[deg].push(r);
            break;
        }
        if row_buckets[deg].is_empty() {
            deg += 1;
            if deg > *min_row_deg {
                *min_row_deg = deg;
            }
            continue;
        }

        // Inspect entries from the back of this bucket without losing them.
        let mut kept = Vec::new();
        while let Some(r) = row_buckets[deg].pop() {
            if row_eliminated[r] || active_rows[r].len() != deg {
                continue;
            }
            kept.push(r);
            inspected += 1;

            let mut row_max = 0.0_f64;
            for &(_, v) in &active_rows[r] {
                row_max = row_max.max(v.abs());
            }
            if row_max <= PIVOT_ZERO_TOL {
                continue;
            }
            let thresh = (THRESHOLD_U * row_max).max(PIVOT_ZERO_TOL);

            for &(c, v) in &active_rows[r] {
                if col_eliminated[c] || v.abs() < thresh {
                    continue;
                }
                let c_deg = active_cols[c].len();
                let score = (deg - 1).saturating_mul(c_deg.saturating_sub(1));
                let better = match best {
                    None => true,
                    Some((_, _, _, best_score, best_abs)) => {
                        score < best_score || (score == best_score && v.abs() > best_abs)
                    }
                };
                if better {
                    best = Some((r, c, v, score, v.abs()));
                }
            }

            if inspected >= MARKOWITZ_SEARCH_LIMIT {
                break;
            }
        }
        // Reinsert inspected rows.
        for r in kept {
            row_buckets[deg].push(r);
        }

        if let Some((_, _, _, best_score, _)) = best
            && best_score <= (deg.saturating_sub(1)).saturating_mul(deg.saturating_sub(1))
        {
            break;
        }
        deg += 1;
    }

    // Advance min_col_deg past empty buckets.
    while *min_col_deg <= dim && col_buckets[*min_col_deg].is_empty() {
        *min_col_deg += 1;
    }

    if let Some((r, c, v, _, _)) = best {
        return Some((r, c, v));
    }

    // 4. Fallback full scan over all active rows (handles unusual bucket drift or very small pivots).
    let mut fallback: Option<(usize, usize, f64, usize, f64)> = None;
    for r in 0..dim {
        if row_eliminated[r] || active_rows[r].is_empty() {
            continue;
        }
        let mut row_max = 0.0_f64;
        for &(_, v) in &active_rows[r] {
            row_max = row_max.max(v.abs());
        }
        if row_max <= PIVOT_ZERO_TOL {
            continue;
        }
        let thresh = (THRESHOLD_U * row_max).max(PIVOT_ZERO_TOL);
        let r_deg = active_rows[r].len();
        for &(c, v) in &active_rows[r] {
            if col_eliminated[c] || v.abs() < thresh {
                continue;
            }
            let c_deg = active_cols[c].len();
            let score = r_deg
                .saturating_sub(1)
                .saturating_mul(c_deg.saturating_sub(1));
            let better = match fallback {
                None => true,
                Some((_, _, _, best_score, best_abs)) => {
                    score < best_score || (score == best_score && v.abs() > best_abs)
                }
            };
            if better {
                fallback = Some((r, c, v, score, v.abs()));
            }
        }
    }

    fallback.map(|(r, c, v, _, _)| (r, c, v))
}

/// Transposes a `dim x dim` sparse matrix from compressed major-axis format to minor-axis format.
fn transpose_sparse(
    dim: usize,
    starts: &[usize],
    indices: &[usize],
    vals: &[f64],
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let nnz = vals.len();
    let mut counts = vec![0usize; dim];
    for &idx in indices {
        counts[idx] += 1;
    }

    let mut out_starts = vec![0usize; dim + 1];
    for i in 0..dim {
        out_starts[i + 1] = out_starts[i] + counts[i];
    }

    let mut out_indices = vec![0usize; nnz];
    let mut out_vals = vec![0.0_f64; nnz];
    let mut cursor = out_starts[..dim].to_vec();

    for major in 0..dim {
        for pos in starts[major]..starts[major + 1] {
            let minor = indices[pos];
            let dst = cursor[minor];
            out_indices[dst] = major;
            out_vals[dst] = vals[pos];
            cursor[minor] += 1;
        }
    }

    (out_starts, out_indices, out_vals)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mat_vec(cols: &[Vec<(usize, f64)>], x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; cols.len()];
        for (c, col) in cols.iter().enumerate() {
            for &(r, v) in col {
                y[r] += v * x[c];
            }
        }
        y
    }

    fn mat_t_vec(cols: &[Vec<(usize, f64)>], y: &[f64]) -> Vec<f64> {
        let mut x = vec![0.0; cols.len()];
        for (c, col) in cols.iter().enumerate() {
            let mut s = 0.0;
            for &(r, v) in col {
                s += v * y[r];
            }
            x[c] = s;
        }
        x
    }

    #[test]
    fn factorize_ftran_btran_and_eta_updates() {
        // Construct a sparse non-symmetric 6x6 matrix with nontrivial fill-in.
        let mut cols: Vec<Vec<(usize, f64)>> = vec![
            vec![(0, 2.0), (2, -1.0), (5, 0.5)],
            vec![(0, 1.0), (1, 3.0), (3, -2.0)],
            vec![(1, -1.0), (2, 4.0), (4, 1.5)],
            vec![(2, 2.0), (3, 5.0), (5, -1.0)],
            vec![(0, -0.5), (3, 1.0), (4, 3.0)],
            vec![(1, 0.5), (4, -2.0), (5, 6.0)],
        ];

        let mut factor = BasisFactor::new(6);
        let res = factor.factorize(6, |c, out| out.extend_from_slice(&cols[c]));
        assert_eq!(res.singular_cols, [] as [usize; 0]);

        // Check dense FTRAN.
        let rhs = vec![1.0, -2.0, 3.0, 0.5, -1.5, 4.0];
        let mut x = rhs.clone();
        factor.ftran_dense(&mut x);
        let bx = mat_vec(&cols, &x);
        for (a, b) in bx.iter().zip(rhs.iter()) {
            assert!((a - b).abs() < 1e-11, "ftran mismatch: {a} vs {b}");
        }

        // Check dense BTRAN.
        let mut y = rhs.clone();
        factor.btran_dense(&mut y);
        let bty = mat_t_vec(&cols, &y);
        for (a, b) in bty.iter().zip(rhs.iter()) {
            assert!((a - b).abs() < 1e-11, "btran mismatch: {a} vs {b}");
        }

        // Check sparse FTRAN & unit BTRAN before and after 3 column replacements (eta updates).
        let new_cols = [
            (2usize, vec![(0, 1.5), (2, -2.0), (4, 3.0)]),
            (5usize, vec![(1, -1.0), (3, 2.0), (5, 4.0)]),
            (0usize, vec![(0, 3.0), (1, 1.0), (5, -2.0)]),
        ];

        let mut sp = SparseVec::default();
        for (pos, new_col) in new_cols {
            factor.ftran_sparse(&new_col, &mut sp);
            assert!(factor.push_eta(pos, &sp));
            cols[pos] = new_col;

            // Verify dense FTRAN against updated matrix.
            let mut x2 = rhs.clone();
            factor.ftran_dense(&mut x2);
            let bx2 = mat_vec(&cols, &x2);
            for (a, b) in bx2.iter().zip(rhs.iter()) {
                assert!((a - b).abs() < 1e-10, "eta ftran mismatch: {a} vs {b}");
            }

            // Verify sparse FTRAN matches dense FTRAN.
            let sparse_rhs = vec![(1, 2.5), (4, -1.25)];
            let mut dense_rhs = vec![0.0; 6];
            dense_rhs[1] = 2.5;
            dense_rhs[4] = -1.25;
            factor.ftran_dense(&mut dense_rhs);
            factor.ftran_sparse(&sparse_rhs, &mut sp);
            let mut reconstructed = [0.0; 6];
            for (&i, &v) in sp.indices.iter().zip(sp.values.iter()) {
                reconstructed[i] = v;
            }
            for (a, b) in reconstructed.iter().zip(dense_rhs.iter()) {
                assert!(
                    (a - b).abs() < 1e-10,
                    "sparse vs dense ftran mismatch: {a} vs {b}"
                );
            }

            // Verify btran_unit for every basis position.
            for p in 0..6 {
                factor.btran_unit(p, &mut sp);
                let mut v_dense = vec![0.0; 6];
                for (&i, &v) in sp.indices.iter().zip(sp.values.iter()) {
                    v_dense[i] = v;
                }
                let btv = mat_t_vec(&cols, &v_dense);
                for (j, &val) in btv.iter().enumerate() {
                    let expected = if j == p { 1.0 } else { 0.0 };
                    assert!(
                        (val - expected).abs() < 1e-10,
                        "btran_unit({p}) mismatch at {j}: {val} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn detects_singular_basis_cleanly() {
        let cols: Vec<Vec<(usize, f64)>> = vec![
            vec![(0, 1.0), (1, 2.0)],
            vec![(0, 2.0), (1, 4.0)], // linearly dependent on col 0
            vec![(2, 5.0)],
        ];
        let mut factor = BasisFactor::new(3);
        let res = factor.factorize(3, |c, out| out.extend_from_slice(&cols[c]));
        assert_eq!(res.singular_cols.len(), 1);
        assert_eq!(res.singular_rows.len(), 1);
    }
}
