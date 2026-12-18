//! Reusable scratch workspace for [`super::BasisFactor::factorize`].
//!
//! Eliminates per-factorization heap allocations (`~4 * dim + 30` `Vec`s per call plus
//! inner-loop Markowitz scratch) while preserving bit-for-bit identical pivot selection
//! and LU factors.

#[derive(Debug, Default)]
pub(super) struct FactorWorkspace {
    pub(super) active_rows: Vec<Vec<(usize, f64)>>,
    pub(super) active_cols: Vec<Vec<usize>>,
    pub(super) col_buf: Vec<(usize, f64)>,
    pub(super) piv_col_buf: Vec<usize>,
    pub(super) row_eliminated: Vec<bool>,
    pub(super) col_eliminated: Vec<bool>,
    pub(super) row_buckets: Vec<Vec<usize>>,
    pub(super) col_deg: Vec<usize>,
    pub(super) col_singletons: Vec<usize>,
    pub(super) kept_buf: Vec<usize>,
    pub(super) elim_vals: Vec<f64>,
    pub(super) elim_mark: Vec<u32>,
    pub(super) elim_stamp: u32,
    pub(super) touched_cols: Vec<usize>,
    pub(super) l_raw_starts: Vec<usize>,
    pub(super) l_raw_rows: Vec<usize>,
    pub(super) l_raw_vals: Vec<f64>,
    pub(super) u_raw_starts: Vec<usize>,
    pub(super) u_raw_cols: Vec<usize>,
    pub(super) u_raw_vals: Vec<f64>,
    pub(super) counts_a: Vec<usize>,
    pub(super) counts_b: Vec<usize>,
}

impl Clone for FactorWorkspace {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl FactorWorkspace {
    /// Resizes and clears all scratch buffers for a `dim x dim` factorization,
    /// retaining existing backing capacities across calls.
    pub(super) fn prepare(&mut self, dim: usize) {
        if self.active_rows.len() < dim {
            self.active_rows.resize_with(dim, Vec::new);
        }
        for row in &mut self.active_rows[..dim] {
            row.clear();
        }
        if self.active_cols.len() < dim {
            self.active_cols.resize_with(dim, Vec::new);
        }
        for col in &mut self.active_cols[..dim] {
            col.clear();
        }
        self.col_buf.clear();
        self.piv_col_buf.clear();

        self.row_eliminated.clear();
        self.row_eliminated.resize(dim, false);
        self.col_eliminated.clear();
        self.col_eliminated.resize(dim, false);

        if self.row_buckets.len() < 2 {
            self.row_buckets.resize_with(2, Vec::new);
        }
        for b in &mut self.row_buckets {
            b.clear();
        }

        self.col_deg.clear();
        self.col_deg.resize(dim, 0);
        self.col_singletons.clear();
        self.kept_buf.clear();

        if self.elim_vals.len() < dim {
            self.elim_vals.resize(dim, 0.0);
        }
        if self.elim_mark.len() < dim {
            self.elim_mark.resize(dim, 0);
        }
        self.elim_stamp = self.elim_stamp.wrapping_add(1);
        if self.elim_stamp == 0 {
            self.elim_mark[..dim].fill(0);
            self.elim_stamp = 1;
        }
        self.touched_cols.clear();

        self.l_raw_starts.clear();
        self.l_raw_starts.reserve(dim + 1);
        self.l_raw_starts.push(0);
        self.l_raw_rows.clear();
        self.l_raw_vals.clear();

        self.u_raw_starts.clear();
        self.u_raw_starts.reserve(dim + 1);
        self.u_raw_starts.push(0);
        self.u_raw_cols.clear();
        self.u_raw_vals.clear();
    }
}

/// Transposes a `dim x dim` sparse matrix in-place into reusable destination buffers.
pub(super) fn transpose_sparse_into(
    dim: usize,
    src: (&[usize], &[usize], &[f64]),
    scratch: (&mut Vec<usize>, &mut Vec<usize>),
    dst: (&mut Vec<usize>, &mut Vec<usize>, &mut Vec<f64>),
) {
    let (starts, indices, vals) = src;
    let (counts, cursor) = scratch;
    let (out_starts, out_indices, out_vals) = dst;
    let nnz = vals.len();
    counts.clear();
    counts.resize(dim, 0);
    for &idx in indices {
        counts[idx] += 1;
    }

    out_starts.clear();
    out_starts.resize(dim + 1, 0);
    for i in 0..dim {
        out_starts[i + 1] = out_starts[i] + counts[i];
    }

    out_indices.resize(nnz, 0);
    out_vals.resize(nnz, 0.0);
    cursor.clear();
    cursor.extend_from_slice(&out_starts[..dim]);

    for major in 0..dim {
        for pos in starts[major]..starts[major + 1] {
            let minor = indices[pos];
            let d = cursor[minor];
            out_indices[d] = major;
            out_vals[d] = vals[pos];
            cursor[minor] += 1;
        }
    }
}
