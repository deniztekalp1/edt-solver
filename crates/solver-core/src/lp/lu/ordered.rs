//! Ordered sparse FTRAN for bound flips. Ordinary sparse FTRAN drops tiny
//! entries and follows DFS order. Both can change subsequent ratio tests.
//! Here we skip zero work but preserve dense accumulation and output order.

use super::BasisFactor;

#[derive(Clone, Debug, Default)]
pub(in crate::lp) struct OrderedRows {
    // Original row IDs on input, basis positions on output.
    rows: Vec<u64>,
    // Permuted factor IDs, shared between the L and U passes.
    pending: Vec<u64>,
    last_support: usize,
}

fn mark(bits: &mut [u64], i: usize) {
    bits[i / 64] |= 1 << (i % 64);
}

impl OrderedRows {
    /// The RHS alone cannot predict fill. A broad result switches the next
    /// flip to dense, where we still observe support and can switch back.
    pub(in crate::lp) fn prefer_sparse(
        &self,
        dim: usize,
        flips: &[usize],
        starts: &[usize],
    ) -> bool {
        if dim < 4096 || self.last_support >= dim / 4 || flips.len() >= dim / 8 {
            return false;
        }
        // Same conservative input cutoff as sparse FTRAN. Count contributions
        // before cancellation, charging one per logical column.
        let mut terms = 0;
        for &j in flips {
            terms += if j + 1 < starts.len() {
                starts[j + 1] - starts[j]
            } else {
                1
            };
            if terms >= dim / 8 {
                return false;
            }
        }
        true
    }

    pub(in crate::lp) fn observe(&mut self, support: usize) {
        self.last_support = support;
    }

    pub(in crate::lp) fn begin(&mut self, dim: usize) {
        self.rows.resize(dim.div_ceil(64), 0);
        self.rows.fill(0);
    }

    pub(in crate::lp) fn add(&mut self, rhs: &mut [f64], i: usize, delta: f64) {
        // The RHS buffer also serves as residual scratch between solves.
        if self.rows[i / 64] & (1 << (i % 64)) == 0 {
            rhs[i] = 0.0;
            mark(&mut self.rows, i);
        }
        rhs[i] += delta;
    }

    pub(in crate::lp) fn words(&self) -> &[u64] {
        &self.rows
    }
}

impl BasisFactor {
    pub(in crate::lp) fn ftran_ordered(&mut self, rhs: &mut [f64], rows: &mut OrderedRows) {
        let bits = &mut rows.pending;
        bits.resize(rows.rows.len(), 0);
        // Like the other solves, enter and leave with zeroed factor scratch.
        for (word, mask) in rows.rows.iter_mut().enumerate() {
            while *mask != 0 {
                let i = word * 64 + mask.trailing_zeros() as usize;
                *mask &= *mask - 1;
                let k = self.row_inv[i];
                self.work[k] = rhs[i];
                mark(bits, k);
            }
        }

        // L only writes higher indices, including within the current word.
        // Keep every reached bit for U, including entries that cancel.
        for word in 0..bits.len() {
            let mut remaining = bits[word];
            while remaining != 0 {
                let bit = remaining.trailing_zeros();
                let k = word * 64 + bit as usize;
                let x = self.work[k];
                if x != 0.0 {
                    for p in self.l_col_starts[k]..self.l_col_starts[k + 1] {
                        let r = self.l_col_rows[p];
                        self.work[r] -= self.l_col_vals[p] * x;
                        mark(bits, r);
                    }
                }
                remaining = bits[word] & ((u64::MAX << bit) << 1);
            }
        }
        self.apply_forward_etas();
        for &k in &self.ft_eta_rows {
            mark(bits, k);
        }

        // Each successful FT update moves at most one ID to the tail.
        // After walking that many tail positions, the rest are in original
        // order, even if a column moved repeatedly or had no row-eta.
        let mut k = self.u_tail;
        for _ in 0..self.update_count.min(self.dim) {
            self.solve_ordered_column(k, rhs, rows);
            k = self.u_prev[k];
        }
        for word in (0..rows.pending.len()).rev() {
            while rows.pending[word] != 0 {
                let k = word * 64 + 63 - rows.pending[word].leading_zeros() as usize;
                self.solve_ordered_column(k, rhs, rows);
            }
        }
    }

    fn solve_ordered_column(&mut self, k: usize, rhs: &mut [f64], rows: &mut OrderedRows) {
        rows.pending[k / 64] &= !(1 << (k % 64));
        let x = std::mem::take(&mut self.work[k]);
        if x != 0.0 {
            let z = x / self.u_diag[k];
            for &(r, val) in &self.u_cols[k] {
                self.work[r] -= val * z;
                mark(&mut rows.pending, r);
            }
            let i = self.col_perm[k];
            rhs[i] = z;
            mark(&mut rows.rows, i);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::lu::SparseVec;

    fn compare(factor: &mut BasisFactor, rows: &mut OrderedRows, input: &[(usize, f64)]) {
        let n = factor.dim();
        let mut dense = vec![0.0; n];
        let mut sparse = vec![f64::NAN; n];
        rows.begin(n);
        for &(i, v) in input {
            dense[i] += v;
            rows.add(&mut sparse, i, v);
        }
        let spike = factor.last_spike.clone();
        factor.ftran_dense(&mut dense);
        factor.ftran_ordered(&mut sparse, rows);
        for (i, &expected) in dense.iter().enumerate() {
            let present = rows.words()[i / 64] & (1 << (i % 64)) != 0;
            let actual = if present { sparse[i] } else { 0.0 };
            assert_eq!(actual.to_bits(), expected.to_bits(), "row {i}");
        }
        assert_eq!(factor.last_spike, spike);
        assert!(factor.work.iter().all(|&x| x == 0.0));
        assert!(rows.pending.iter().all(|&word| word == 0));
    }

    #[test]
    fn dispatch_observes_fill_and_recovers() {
        let mut rows = OrderedRows::default();
        let starts = [0, 1, 513];
        assert!(!rows.prefer_sparse(32, &[0], &starts));
        assert!(!rows.prefer_sparse(4096, &[1], &starts));
        assert!(rows.prefer_sparse(4096, &[0, 2], &starts));
        rows.observe(4096);
        assert!(!rows.prefer_sparse(4096, &[0], &starts));
        rows.observe(1);
        assert!(rows.prefer_sparse(4096, &[0], &starts));
    }

    #[test]
    fn ordered_matches_dense_across_updates_and_refactors() {
        let mut factor = BasisFactor::new(0);
        let mut rows = OrderedRows::default();
        let mut col = SparseVec::default();
        for n in [65, 129, 63, 4097, 64, 7] {
            // Connected, strictly diagonally dominant basis. The wrap-around
            // forces contributions across word boundaries in both directions.
            factor.factorize(n, |j, out| {
                out.extend([(j, 4.0), ((j + 1) % n, 0.31), ((j + n - 1) % n, -0.7)]);
            });
            for step in 0..80 {
                let p = (step * 17) % n;
                let replacement = [(p, 3.1), ((p + 3) % n, -0.9), ((p + 1) % n, 0.1)];
                factor.ftran_sparse_save_spike(&replacement, &mut col);
                let pivot = col
                    .indices
                    .iter()
                    .position(|&i| i == p)
                    .map_or(0.0, |i| col.values[i]);
                compare(
                    &mut factor,
                    &mut rows,
                    &[(p, 1.0), (p, -1.0), (n - 1, 1e-18), (0, -2.3)],
                );
                assert!(factor.update_forrest_tomlin(p, pivot));
                compare(&mut factor, &mut rows, &[(p, 1e-20), ((p + 2) % n, 1e-19)]);
                compare(&mut factor, &mut rows, &[]);
            }
        }
    }

    #[test]
    fn tail_moves_without_etas() {
        let mut factor = BasisFactor::new(130);
        let mut rows = OrderedRows::default();
        let mut col = SparseVec::default();
        for p in [63, 64, 1, 63, 0, 129, 64] {
            factor.ftran_sparse_save_spike(&[(p, 2.0)], &mut col);
            assert!(factor.update_forrest_tomlin(p, 2.0 / factor.u_diag[p]));
            compare(&mut factor, &mut rows, &[(p, 3.0), (0, 1e-22), (129, -1.0)]);
        }
        assert_eq!(factor.ft_eta_rows, [] as [usize; 0]);
    }

    // One nonzero per block of the RHS. With the same input density we can
    // reach either one row per block or the entire basis through L.
    #[test]
    #[ignore = "manual deterministic workload, timings are diagnostic only"]
    fn ordered_crossover() {
        use crate::budget::Timer;
        for n in [256_usize, 4096, 65536] {
            for block in [8, 256] {
                for connected in [false, true] {
                    let mut factor = BasisFactor::new(n);
                    if connected {
                        for i in 0..n {
                            if (i + 1) % block != 0 {
                                factor.l_col_rows.push(i + 1);
                                factor.l_col_vals.push(-0.99);
                            }
                            factor.l_col_starts[i + 1] = factor.l_col_rows.len();
                        }
                    }
                    let input: Vec<_> = (0..n).step_by(block).map(|i| (i, 1.0)).collect();
                    let mut rows = OrderedRows::default();
                    compare(&mut factor, &mut rows, &input);
                    let mut rhs = vec![0.0; n];
                    let mut times = [0.0; 2];
                    for sparse in [false, true, true, false] {
                        let timer = Timer::start();
                        for _ in 0..(1_048_576 / n) {
                            if sparse {
                                rows.begin(n);
                                for &(i, v) in &input {
                                    rows.add(&mut rhs, i, v);
                                }
                                factor.ftran_ordered(&mut rhs, &mut rows);
                            } else {
                                rhs.fill(0.0);
                                for &(i, v) in &input {
                                    rhs[i] += v;
                                }
                                factor.ftran_dense(&mut rhs);
                            }
                            std::hint::black_box(&rhs);
                        }
                        times[usize::from(sparse)] += timer.elapsed_s();
                    }
                    eprintln!(
                        "n={n} stride={block} connected={connected} dense/ordered={:.2}",
                        times[0] / times[1]
                    );
                }
            }
        }
    }
}
