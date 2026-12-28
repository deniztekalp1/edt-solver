//! Contiguous `SoA` flat-arena storage for dynamic sparse adjacency lists (`U` columns and rows).
//!
//! Splits indices (`Vec<u32>`, 4 bytes/entry) from values (`Vec<f64>`, 8 bytes/entry) so
//! symbolic Gilbert-Peierls DFS touches only 4-byte index arrays (4x less cache traffic than
//! `AoS` `(usize, f64)` pairs) while keeping snapshot rollbacks compact and cache-resident.

use std::mem::size_of_val;

/// Flat contiguous `SoA` arena storing `dim` dynamic sparse `(u32 index, f64 value)` lists.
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
    /// `Vec::clone` copies initialized elements, including unused arena slots.
    pub(super) fn clone_bytes(&self) -> usize {
        let Self {
            offsets,
            lens,
            caps,
            indices,
            values,
        } = self;
        size_of_val(offsets.as_slice())
            + size_of_val(lens.as_slice())
            + size_of_val(caps.as_slice())
            + size_of_val(indices.as_slice())
            + size_of_val(values.as_slice())
    }

    /// Creates an arena with `dim` empty lists and zero entry allocations.
    #[must_use]
    pub(crate) fn new(dim: usize) -> Self {
        Self {
            offsets: vec![0; dim],
            lens: vec![0; dim],
            caps: vec![0; dim],
            indices: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Resets the arena to `dim` empty lists while retaining existing backing capacities.
    pub(crate) fn clear_and_resize(&mut self, dim: usize) {
        self.offsets.clear();
        self.offsets.resize(dim, 0);
        self.lens.clear();
        self.lens.resize(dim, 0);
        self.caps.clear();
        self.caps.resize(dim, 0);
        self.indices.clear();
        self.values.clear();
    }

    /// Packs `counts.len()` empty lists contiguously with exact reserved capacities `counts[k]`.
    pub(crate) fn reset_with_counts(&mut self, counts: &[usize]) {
        let dim = counts.len();
        self.offsets.clear();
        self.offsets.reserve(dim);
        self.lens.clear();
        self.lens.resize(dim, 0);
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

    /// Returns the contiguous `u32` index slice for list `k`.
    #[inline]
    #[must_use]
    pub(crate) fn indices_slice(&self, k: usize) -> &[u32] {
        let start = self.offsets[k];
        &self.indices[start..start + self.lens[k]]
    }

    /// Returns contiguous `(indices, values)` slices of equal length for list `k`.
    #[inline]
    #[must_use]
    pub(crate) fn slices(&self, k: usize) -> (&[u32], &[f64]) {
        let start = self.offsets[k];
        let end = start + self.lens[k];
        (&self.indices[start..end], &self.values[start..end])
    }

    /// Returns the length of list `k`.
    #[inline]
    #[must_use]
    pub(crate) fn list_len(&self, k: usize) -> usize {
        self.lens[k]
    }

    /// Returns `true` if list `k` currently has no entries.
    #[inline]
    #[must_use]
    pub(crate) fn is_list_empty(&self, k: usize) -> bool {
        self.lens[k] == 0
    }

    /// Clears list `k` in `O(1)` while keeping its reserved slot capacity in place.
    #[inline]
    pub(crate) fn clear_list(&mut self, k: usize) {
        self.lens[k] = 0;
    }

    /// Removes the first entry matching `target` from list `k` via in-place swap-remove.
    #[inline]
    pub(crate) fn remove_first(&mut self, k: usize, target: usize) -> bool {
        let target32 = target as u32;
        let start = self.offsets[k];
        let len = self.lens[k];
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

    /// Appends `(idx, val)` to list `k`, relocating list `k` to the tail of the arena if full.
    #[inline]
    pub(crate) fn push(&mut self, k: usize, item: (usize, f64)) {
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
        let old_start = self.offsets[k];
        let old_len = self.lens[k];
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

    /// Replaces the entire contents of list `k` with `items` in place or at the arena tail.
    pub(crate) fn replace_list(&mut self, k: usize, items: &[(usize, f64)]) {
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

/// Packs permuted strictly-upper `U` rows and columns contiguously into two flat arenas,
/// preserving exact insertion order and returning total off-diagonal nonzeros `u_nnz`.
#[cfg(test)]
pub(crate) fn build_u_pair(
    u_rows: &mut SparseLists,
    u_cols: &mut SparseLists,
    u_raw_rows: &[Vec<(usize, f64)>],
    col_inv: &[usize],
) -> usize {
    let dim = u_raw_rows.len();
    let mut row_counts = vec![0usize; dim];
    let mut col_counts = vec![0usize; dim];
    let mut u_nnz = 0usize;
    for (r_id, row) in u_raw_rows.iter().enumerate() {
        row_counts[r_id] = row.len();
        u_nnz += row.len();
        for &(orig_c, _) in row {
            col_counts[col_inv[orig_c]] += 1;
        }
    }
    u_rows.reset_with_counts(&row_counts);
    u_cols.reset_with_counts(&col_counts);
    for (r_id, row) in u_raw_rows.iter().enumerate() {
        for &(orig_c, val) in row {
            let c_id = col_inv[orig_c];
            u_rows.push(r_id, (c_id, val));
            u_cols.push(c_id, (r_id, val));
        }
    }
    u_nnz
}

/// Packs permuted `U` rows and columns directly from flat CSR arrays using reusable count
/// scratch buffers, returning total off-diagonal nonzeros `u_nnz`.
pub(crate) fn build_u_pair_flat(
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
        let s = u_raw_starts[r_id];
        let e = u_raw_starts[r_id + 1];
        row_counts[r_id] = e - s;
        u_nnz += e - s;
        for &orig_c in &u_raw_cols[s..e] {
            col_counts[col_inv[orig_c]] += 1;
        }
    }
    u_rows.reset_with_counts(row_counts);
    u_cols.reset_with_counts(col_counts);
    for r_id in 0..dim {
        let s = u_raw_starts[r_id];
        let e = u_raw_starts[r_id + 1];
        for pos in s..e {
            let c_id = col_inv[u_raw_cols[pos]];
            let val = u_raw_vals[pos];
            u_rows.push(r_id, (c_id, val));
            u_cols.push(c_id, (r_id, val));
        }
    }
    u_nnz
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_lists_push_relocate_remove_and_replace() {
        let mut lists = SparseLists::new(4);
        lists.reset_with_counts(&[1, 0, 2, 1]);

        lists.push(0, (10, 1.0));
        lists.push(0, (20, 2.0));
        lists.push(0, (30, 3.0));
        assert_eq!(
            lists.slices(0),
            (&[10u32, 20, 30][..], &[1.0, 2.0, 3.0][..])
        );

        assert!(lists.remove_first(0, 20));
        assert!(!lists.remove_first(0, 20));
        assert_eq!(lists.slices(0), (&[10u32, 30][..], &[1.0, 3.0][..]));

        lists.push(2, (5, -1.0));
        lists.push(2, (6, -2.0));
        lists.replace_list(2, &[(7, 4.0)]);
        assert_eq!(lists.slices(2), (&[7u32][..], &[4.0][..]));

        lists.replace_list(1, &[(1, 1.0), (2, 2.0), (3, 3.0), (4, 4.0), (5, 5.0)]);
        assert_eq!(
            lists.slices(1),
            (&[1u32, 2, 3, 4, 5][..], &[1.0, 2.0, 3.0, 4.0, 5.0][..])
        );

        lists.clear_list(1);
        assert!(lists.is_list_empty(1));
        assert_eq!(lists.slices(1), (&[][..], &[][..]));
    }

    #[test]
    fn build_u_pair_matches_permuted_rows_and_columns() {
        let u_raw_rows = vec![vec![(2, 1.0), (0, -2.0)], vec![(2, 3.5)], vec![]];
        let col_inv = vec![2, 0, 1];
        let mut u_rows = SparseLists::new(0);
        let mut u_cols = SparseLists::new(0);
        let nnz = build_u_pair(&mut u_rows, &mut u_cols, &u_raw_rows, &col_inv);
        assert_eq!(nnz, 3);
        assert_eq!(u_rows.slices(0), (&[1u32, 2][..], &[1.0, -2.0][..]));
        assert_eq!(u_rows.slices(1), (&[1u32][..], &[3.5][..]));
        assert_eq!(u_rows.slices(2), (&[][..], &[][..]));
        assert_eq!(u_cols.slices(0), (&[][..], &[][..]));
        assert_eq!(u_cols.slices(1), (&[0u32, 1][..], &[1.0, 3.5][..]));
        assert_eq!(u_cols.slices(2), (&[0u32][..], &[-2.0][..]));
    }
}
