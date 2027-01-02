//! Flat dynamic sparse-list arena (`SparseLists`) for LU upper-triangular rows and columns.

use std::mem::size_of_val;

#[derive(Debug)]
pub(crate) struct SparseLists {
    offsets: Vec<usize>,
    lens: Vec<usize>,
    caps: Vec<usize>,
    indices: Vec<u32>,
    values: Vec<f64>,
}

impl Clone for SparseLists {
    fn clone(&self) -> Self {
        Self {
            offsets: self.offsets.clone(),
            lens: self.lens.clone(),
            caps: self.caps.clone(),
            indices: self.indices.clone(),
            values: self.values.clone(),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.offsets.clone_from(&source.offsets);
        self.lens.clone_from(&source.lens);
        self.caps.clone_from(&source.caps);
        self.indices.clone_from(&source.indices);
        self.values.clone_from(&source.values);
    }
}

impl SparseLists {
    pub(in crate::lp::lu) fn clone_bytes(&self) -> usize {
        size_of_val(self.offsets.as_slice())
            + size_of_val(self.lens.as_slice())
            + size_of_val(self.caps.as_slice())
            + size_of_val(self.indices.as_slice())
            + size_of_val(self.values.as_slice())
    }

    #[must_use]
    pub(in crate::lp::lu) fn new(dim: usize) -> Self {
        Self {
            offsets: vec![0; dim],
            lens: vec![0; dim],
            caps: vec![0; dim],
            indices: Vec::new(),
            values: Vec::new(),
        }
    }

    pub(in crate::lp::lu) fn clear_and_resize(&mut self, dim: usize) {
        self.offsets.clear();
        self.offsets.resize(dim, 0);
        self.lens.clear();
        self.lens.resize(dim, 0);
        self.caps.clear();
        self.caps.resize(dim, 0);
        self.indices.clear();
        self.values.clear();
    }

    pub(in crate::lp::lu) fn reset_with_counts(&mut self, counts: &[usize]) {
        self.offsets.clear();
        self.offsets.reserve(counts.len());
        self.lens.clear();
        self.lens.resize(counts.len(), 0);
        self.caps.clear();
        self.caps.extend_from_slice(counts);
        let mut total = 0usize;
        for &c in counts {
            self.offsets.push(total);
            total += c;
        }
        self.indices.resize(total, 0);
        self.values.resize(total, 0.0);
    }

    #[inline]
    #[must_use]
    pub(in crate::lp::lu) fn indices_slice(&self, k: usize) -> &[u32] {
        let start = self.offsets[k];
        &self.indices[start..start + self.lens[k]]
    }

    #[inline]
    #[must_use]
    pub(in crate::lp::lu) fn raw_indices(&self) -> &[u32] {
        &self.indices
    }

    #[inline]
    #[must_use]
    pub(in crate::lp::lu) fn list_range(&self, k: usize) -> (usize, usize) {
        let start = self.offsets[k];
        (start, start + self.lens[k])
    }

    #[inline]
    #[must_use]
    pub(in crate::lp) fn slices(&self, k: usize) -> (&[u32], &[f64]) {
        let start = self.offsets[k];
        let end = start + self.lens[k];
        (&self.indices[start..end], &self.values[start..end])
    }

    #[inline]
    #[must_use]
    pub(in crate::lp::lu) fn list_len(&self, k: usize) -> usize {
        self.lens[k]
    }

    #[inline]
    #[must_use]
    pub(in crate::lp) fn is_list_empty(&self, k: usize) -> bool {
        self.lens[k] == 0
    }

    #[inline]
    pub(in crate::lp::lu) fn clear_list(&mut self, k: usize) {
        self.lens[k] = 0;
    }

    #[inline]
    pub(in crate::lp::lu) fn remove_first(&mut self, k: usize, target: usize) -> bool {
        let (target32, start, len) = (target as u32, self.offsets[k], self.lens[k]);
        let idx_slice = &mut self.indices[start..start + len];
        if let Some(pos) = idx_slice.iter().position(|&idx| idx == target32) {
            let last = len - 1;
            idx_slice[pos] = idx_slice[last];
            self.values[start + pos] = self.values[start + last];
            self.lens[k] = last;
            true
        } else {
            false
        }
    }

    #[inline]
    pub(in crate::lp::lu) fn push(&mut self, k: usize, item: (usize, f64)) {
        let len = self.lens[k];
        if len < self.caps[k] {
            let pos = self.offsets[k] + len;
            self.indices[pos] = item.0 as u32;
            self.values[pos] = item.1;
            self.lens[k] = len + 1;
        } else {
            self.push_relocate(k, item);
        }
    }

    fn push_relocate(&mut self, k: usize, item: (usize, f64)) {
        let (old_start, old_len) = (self.offsets[k], self.lens[k]);
        let new_cap = (old_len + 1).next_power_of_two().max(4);
        let new_start = self.indices.len();
        self.indices.reserve(new_cap);
        self.indices.resize(new_start + new_cap, 0);
        self.indices
            .copy_within(old_start..old_start + old_len, new_start);
        self.indices[new_start + old_len] = item.0 as u32;

        self.values.reserve(new_cap);
        self.values.resize(new_start + new_cap, 0.0);
        self.values
            .copy_within(old_start..old_start + old_len, new_start);
        self.values[new_start + old_len] = item.1;

        self.offsets[k] = new_start;
        self.lens[k] = old_len + 1;
        self.caps[k] = new_cap;
    }

    pub(in crate::lp::lu) fn replace_list(&mut self, k: usize, items: &[(usize, f64)]) {
        let new_len = items.len();
        if new_len <= self.caps[k] {
            let start = self.offsets[k];
            for (offset, &(idx, val)) in items.iter().enumerate() {
                self.indices[start + offset] = idx as u32;
                self.values[start + offset] = val;
            }
            self.lens[k] = new_len;
        } else {
            let new_cap = new_len.next_power_of_two().max(4);
            let new_start = self.indices.len();
            self.indices.reserve(new_cap);
            self.values.reserve(new_cap);
            for &(idx, val) in items {
                self.indices.push(idx as u32);
                self.values.push(val);
            }
            self.indices.resize(new_start + new_cap, 0);
            self.values.resize(new_start + new_cap, 0.0);
            self.offsets[k] = new_start;
            self.lens[k] = new_len;
            self.caps[k] = new_cap;
        }
    }
}

pub(in crate::lp::lu) fn build_u_pair_flat(
    u_rows: &mut SparseLists,
    u_cols: &mut SparseLists,
    u_raw: (&[usize], &[usize], &[f64]),
    col_inv: &[usize],
    scratch: (&mut Vec<usize>, &mut Vec<usize>),
) -> usize {
    let (u_raw_starts, u_raw_cols, u_raw_vals) = u_raw;
    let (row_counts, col_counts) = scratch;
    let dim = u_raw_starts.len().saturating_sub(1);
    row_counts.clear();
    row_counts.resize(dim, 0);
    col_counts.clear();
    col_counts.resize(dim, 0);
    let mut u_nnz = 0usize;
    for r_id in 0..dim {
        let (s, e) = (u_raw_starts[r_id], u_raw_starts[r_id + 1]);
        row_counts[r_id] = e - s;
        u_nnz += e - s;
        for &orig_c in &u_raw_cols[s..e] {
            col_counts[col_inv[orig_c]] += 1;
        }
    }
    u_rows.reset_with_counts(row_counts);
    u_cols.reset_with_counts(col_counts);
    for r_id in 0..dim {
        for pos in u_raw_starts[r_id]..u_raw_starts[r_id + 1] {
            let (c_id, val) = (col_inv[u_raw_cols[pos]], u_raw_vals[pos]);
            u_rows.push(r_id, (c_id, val));
            u_cols.push(c_id, (r_id, val));
        }
    }
    u_nnz
}
