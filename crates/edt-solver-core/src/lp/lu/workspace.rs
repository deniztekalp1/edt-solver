//! Reusable scratch workspace for [`super::BasisFactor::factorize`].
//!
//! Eliminates per-factorization heap allocations (`~4 * dim + 30` `Vec`s per call plus
//! inner-loop Markowitz scratch) while preserving bit-for-bit identical pivot selection
//! and LU factors.

#[derive(Debug, Clone, Copy)]
pub(super) struct RowEntry {
    pub(super) col: u32,
    pub(super) col_pos: u32,
    pub(super) val: f64,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ColEntry {
    pub(super) row: u32,
    pub(super) row_pos: u32,
}

#[derive(Debug, Default)]
pub(super) struct FactorWorkspace {
    pub(super) active_rows: Vec<Vec<RowEntry>>,
    pub(super) active_cols: Vec<Vec<ColEntry>>,
    pub(super) col_buf: Vec<(usize, f64)>,
    pub(super) piv_col_buf: Vec<ColEntry>,
    pub(super) row_eliminated: Vec<bool>,
    pub(super) col_eliminated: Vec<bool>,
    pub(super) row_buckets: Vec<Vec<usize>>,
    pub(super) col_singletons: Vec<usize>,
    pub(super) kept_buf: Vec<usize>,
    pub(super) elim_pos: Vec<usize>,
    pub(super) elim_mark: Vec<u32>,
    pub(super) elim_stamp: u32,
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

        self.col_singletons.clear();
        self.kept_buf.clear();

        if self.elim_pos.len() < dim {
            self.elim_pos.resize(dim, 0);
        }
        if self.elim_mark.len() < dim {
            self.elim_mark.resize(dim, 0);
        }
        self.elim_stamp = self.elim_stamp.wrapping_add(1);
        if self.elim_stamp == 0 {
            self.elim_mark[..dim].fill(0);
            self.elim_stamp = 1;
        }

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

    #[inline]
    pub(super) fn insert_entry(&mut self, r: usize, c: usize, val: f64) {
        debug_assert!(u32::try_from(r).is_ok() && u32::try_from(c).is_ok());
        let row_pos = self.active_rows[r].len();
        let col_pos = self.active_cols[c].len();
        debug_assert!(u32::try_from(row_pos).is_ok() && u32::try_from(col_pos).is_ok());
        self.active_rows[r].push(RowEntry {
            col: c as u32,
            col_pos: col_pos as u32,
            val,
        });
        self.active_cols[c].push(ColEntry {
            row: r as u32,
            row_pos: row_pos as u32,
        });
    }

    #[inline]
    pub(super) fn swap_remove_from_row(&mut self, r: usize, row_pos: usize) -> f64 {
        let removed = self.active_rows[r].swap_remove(row_pos);
        if row_pos < self.active_rows[r].len() {
            let moved = self.active_rows[r][row_pos];
            let ce = &mut self.active_cols[moved.col as usize][moved.col_pos as usize];
            debug_assert_eq!(ce.row as usize, r);
            debug_assert_eq!(ce.row_pos as usize, self.active_rows[r].len());
            ce.row_pos = row_pos as u32;
        }
        removed.val
    }

    #[inline]
    pub(super) fn swap_remove_from_col(&mut self, c: usize, col_pos: usize) {
        self.active_cols[c].swap_remove(col_pos);
        if col_pos < self.active_cols[c].len() {
            let moved = self.active_cols[c][col_pos];
            let re = &mut self.active_rows[moved.row as usize][moved.row_pos as usize];
            debug_assert_eq!(re.col as usize, c);
            debug_assert_eq!(re.col_pos as usize, self.active_cols[c].len());
            re.col_pos = col_pos as u32;
        }
    }

    #[inline]
    pub(super) fn remove_entry(&mut self, r: usize, row_pos: usize) {
        let removed = self.active_rows[r].swap_remove(row_pos);
        let c = removed.col as usize;
        let col_pos = removed.col_pos as usize;
        if row_pos < self.active_rows[r].len() {
            let moved = self.active_rows[r][row_pos];
            let ce = &mut self.active_cols[moved.col as usize][moved.col_pos as usize];
            debug_assert_eq!(ce.row as usize, r);
            debug_assert_eq!(ce.row_pos as usize, self.active_rows[r].len());
            ce.row_pos = row_pos as u32;
        }
        let removed_ce = self.active_cols[c].swap_remove(col_pos);
        debug_assert_eq!(removed_ce.row as usize, r);
        debug_assert_eq!(removed_ce.row_pos as usize, row_pos);
        if col_pos < self.active_cols[c].len() {
            let moved = self.active_cols[c][col_pos];
            let re = &mut self.active_rows[moved.row as usize][moved.row_pos as usize];
            debug_assert_eq!(re.col as usize, c);
            debug_assert_eq!(re.col_pos as usize, self.active_cols[c].len());
            re.col_pos = col_pos as u32;
        }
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
