//! Bounded-reach sink-skipping sparse DFS for FTRAN and unit BTRAN on [`BasisFactor`].

use super::{BasisFactor, DROP_TOL, SparseVec};
use crate::lp::lu_arena::SparseLists;

/// Reachability abort limit for sparse DFS (`m / 5`, floored at 64).
///
/// Sparse DFS visits each reachable edge twice (symbolic + numeric) with random index loads,
/// whereas active-step dense solves visit active entries once sequentially; past ~20% reach
/// the dense active pass wins strictly.
#[inline]
const fn reach_limit(dim: usize) -> usize {
    let lim = dim / 5;
    if lim < 64 { 64 } else { lim }
}

struct BoundedDfs<'a> {
    mark: &'a mut [u32],
    stamp: u32,
    limit: usize,
    stack: &'a mut Vec<(usize, usize)>,
    order: &'a mut Vec<usize>,
    sinks: &'a mut Vec<usize>,
    work: &'a mut [f64],
}

impl BoundedDfs<'_> {
    fn reach_csr(&mut self, start_node: usize, starts: &[usize], targets: &[usize]) -> bool {
        self.mark[start_node] = self.stamp;
        let s0 = starts[start_node];
        if s0 == starts[start_node + 1] {
            self.sinks.push(start_node);
            return self.order.len() + self.sinks.len() <= self.limit;
        }
        self.stack.clear();
        self.stack.push((start_node, s0));
        while let Some((node, edge_pos)) = self.stack.last_mut() {
            let cur = *node;
            if *edge_pos < starts[cur + 1] {
                let next = targets[*edge_pos];
                *edge_pos += 1;
                if self.mark[next] != self.stamp {
                    self.mark[next] = self.stamp;
                    self.work[next] = 0.0;
                    let ns = starts[next];
                    if ns == starts[next + 1] {
                        self.sinks.push(next);
                    } else {
                        self.stack.push((next, ns));
                    }
                    if self.order.len() + self.sinks.len() + self.stack.len() > self.limit {
                        self.stack.clear();
                        return false;
                    }
                }
            } else {
                self.order.push(cur);
                self.stack.pop();
            }
        }
        true
    }

    fn reach_arena(&mut self, start_node: usize, adj: &SparseLists) -> bool {
        self.mark[start_node] = self.stamp;
        if adj.is_list_empty(start_node) {
            self.sinks.push(start_node);
            return self.order.len() + self.sinks.len() <= self.limit;
        }
        self.stack.clear();
        self.stack.push((start_node, 0));
        while let Some((node, edge_pos)) = self.stack.last_mut() {
            let cur = *node;
            let indices = adj.indices_slice(cur);
            if *edge_pos < indices.len() {
                let next = indices[*edge_pos] as usize;
                *edge_pos += 1;
                if self.mark[next] != self.stamp {
                    self.mark[next] = self.stamp;
                    self.work[next] = 0.0;
                    if adj.is_list_empty(next) {
                        self.sinks.push(next);
                    } else {
                        self.stack.push((next, 0));
                    }
                    if self.order.len() + self.sinks.len() + self.stack.len() > self.limit {
                        self.stack.clear();
                        return false;
                    }
                }
            } else {
                self.order.push(cur);
                self.stack.pop();
            }
        }
        true
    }
}

impl BasisFactor {
    /// Bounded-reach sink-skipping sparse FTRAN with zero-copy fallback to active-list dense.
    pub(super) fn ftran_sparse_fast(
        &mut self,
        rhs_entries: &[(usize, f64)],
        out: &mut SparseVec,
        save_spike: bool,
    ) {
        let limit = reach_limit(self.dim);
        if !self.ftran_sparse_l_and_ft(rhs_entries, limit, out, save_spike) {
            self.record_ftran_density(rhs_entries.len(), out.len(), save_spike, false);
            return;
        }
        let u_sparse = self.ftran_sparse_u_stage(limit, out);
        self.record_ftran_density(rhs_entries.len(), out.len(), save_spike, u_sparse);
    }

    fn ftran_sparse_l_and_ft(
        &mut self,
        rhs_entries: &[(usize, f64)],
        limit: usize,
        out: &mut SparseVec,
        save_spike: bool,
    ) -> bool {
        let stamp_l = self.next_stamp();
        self.order.clear();
        self.sinks_buf.clear();
        let mut l_sparse_ok = true;
        let mut min_k = self.dim;
        let mut rhs_sig = 0u128;
        for &(r, v) in rhs_entries {
            if v == 0.0 {
                continue;
            }
            let k = self.row_inv[r];
            min_k = min_k.min(k);
            rhs_sig |= 1u128 << (k & 127);
            if !l_sparse_ok || self.mark[k] == stamp_l {
                self.work[k] += v;
            } else {
                self.work[k] = v;
                let mut dfs = BoundedDfs {
                    mark: &mut self.mark,
                    stamp: stamp_l,
                    limit,
                    stack: &mut self.dfs_stack,
                    order: &mut self.order,
                    sinks: &mut self.sinks_buf,
                    work: &mut self.work,
                };
                if !dfs.reach_csr(k, &self.l_col_starts, &self.l_col_rows) {
                    l_sparse_ok = false;
                }
            }
        }
        if !l_sparse_ok {
            self.finish_ftran_dense_from_work(min_k, rhs_sig, out, save_spike);
            return false;
        }

        let mut active_sig = 0u128;
        for idx_pos in (0..self.order.len()).rev() {
            let k = self.order[idx_pos];
            let wk = self.work[k];
            if wk == 0.0 {
                continue;
            }
            active_sig |= 1u128 << (k & 127);
            for idx in self.l_col_starts[k]..self.l_col_starts[k + 1] {
                self.work[self.l_col_rows[idx]] -= self.l_col_vals[idx] * wk;
            }
        }
        for &k in &self.sinks_buf {
            if self.work[k] != 0.0 {
                active_sig |= 1u128 << (k & 127);
            }
        }
        self.apply_ft_etas_sparse_ftran(stamp_l, active_sig);
        self.collect_seeds_from_order_and_sinks(false, save_spike);
        true
    }

    fn apply_ft_etas_sparse_ftran(&mut self, stamp_l: u32, mut active_sig: u128) {
        for s in 0..self.ft_eta_rows.len() {
            if (active_sig & self.ft_eta_sigs[s]) == 0 {
                continue;
            }
            let mut dot = 0.0_f64;
            for pos in self.ft_eta_starts[s]..self.ft_eta_starts[s + 1] {
                let j = self.ft_eta_cols[pos];
                if self.mark[j] == stamp_l {
                    dot += self.ft_eta_vals[pos] * self.work[j];
                }
            }
            if dot != 0.0 {
                let k = self.ft_eta_rows[s];
                active_sig |= 1u128 << (k & 127);
                if self.mark[k] == stamp_l {
                    self.work[k] -= dot;
                } else {
                    self.mark[k] = stamp_l;
                    self.work[k] = -dot;
                    self.sinks_buf.push(k);
                }
            }
        }
    }

    fn collect_seeds_from_order_and_sinks(&mut self, exact: bool, save_spike: bool) {
        self.seeds_buf.clear();
        for &k in self.order.iter().chain(self.sinks_buf.iter()) {
            let v = self.work[k];
            self.work[k] = 0.0;
            if (exact && v != 0.0) || v.abs() > DROP_TOL {
                self.seeds_buf.push((k, v));
            }
        }
        if save_spike {
            self.last_spike.clear();
            self.last_spike.extend_from_slice(&self.seeds_buf);
        }
    }

    fn ftran_sparse_u_stage(&mut self, limit: usize, out: &mut SparseVec) -> bool {
        let stamp_u = self.next_stamp();
        self.order.clear();
        self.sinks_buf.clear();
        let mut u_sparse_ok = true;
        for idx in 0..self.seeds_buf.len() {
            let (k, v) = self.seeds_buf[idx];
            if !u_sparse_ok || self.mark[k] == stamp_u {
                self.work[k] += v;
            } else {
                self.work[k] = v;
                let mut dfs = BoundedDfs {
                    mark: &mut self.mark,
                    stamp: stamp_u,
                    limit,
                    stack: &mut self.dfs_stack,
                    order: &mut self.order,
                    sinks: &mut self.sinks_buf,
                    work: &mut self.work,
                };
                if !dfs.reach_arena(k, &self.u_cols) {
                    u_sparse_ok = false;
                }
            }
        }
        if !u_sparse_ok {
            self.solve_u_dense_backward_active();
            for k in 0..self.dim {
                let v = self.work[k];
                if v != 0.0 {
                    self.work[k] = 0.0;
                    if v.abs() > DROP_TOL {
                        out.push(self.col_perm[k], v);
                    }
                }
            }
            return false;
        }
        for idx_pos in (0..self.order.len()).rev() {
            let k = self.order[idx_pos];
            let wk = self.work[k];
            if wk == 0.0 {
                continue;
            }
            let zk = wk / self.u_diag[k];
            self.work[k] = zk;
            let (rows, vals) = self.u_cols.slices(k);
            for (&r, &val) in rows.iter().zip(vals.iter()) {
                self.work[r as usize] -= val * zk;
            }
        }
        for &k in &self.sinks_buf {
            let wk = self.work[k];
            if wk != 0.0 && self.u_diag[k].to_bits() != 1.0_f64.to_bits() {
                self.work[k] = wk / self.u_diag[k];
            }
        }
        for &k in self.order.iter().chain(self.sinks_buf.iter()) {
            let v = self.work[k];
            self.work[k] = 0.0;
            if v.abs() > DROP_TOL {
                out.push(self.col_perm[k], v);
            }
        }
        true
    }

    /// Bounded-reach sink-skipping sparse `btran_unit` with zero-copy dense fallback.
    pub(super) fn btran_unit_sparse_fast<const EXACT: bool>(
        &mut self,
        basis_pos: usize,
        out: &mut SparseVec,
    ) {
        let limit = reach_limit(self.dim);
        let k0 = self.col_inv[basis_pos];
        let stamp_u = self.next_stamp();
        self.order.clear();
        self.sinks_buf.clear();
        self.work[k0] = 1.0;
        let u_ok = {
            let mut dfs = BoundedDfs {
                mark: &mut self.mark,
                stamp: stamp_u,
                limit,
                stack: &mut self.dfs_stack,
                order: &mut self.order,
                sinks: &mut self.sinks_buf,
                work: &mut self.work,
            };
            dfs.reach_arena(k0, &self.u_rows)
        };
        if !u_ok {
            self.work[k0] = 0.0;
            self.btran_unit_via_dense_inner::<EXACT>(basis_pos, out);
            self.record_btran_density(out.len(), false);
            return;
        }
        let d_k0 = self.begin_btran_ut_cache(k0);
        for idx_pos in (0..self.order.len()).rev() {
            let k = self.order[idx_pos];
            let wk = self.work[k];
            if wk == 0.0 {
                continue;
            }
            let zk = wk / self.u_diag[k];
            self.work[k] = zk;
            self.record_ft_eta_entry(k, k0, d_k0, zk);
            let (cols, vals) = self.u_rows.slices(k);
            for (&c, &val) in cols.iter().zip(vals.iter()) {
                self.work[c as usize] -= val * zk;
            }
        }
        for idx_pos in 0..self.sinks_buf.len() {
            let k = self.sinks_buf[idx_pos];
            let wk = self.work[k];
            if wk != 0.0 {
                let zk = if self.u_diag[k].to_bits() == 1.0_f64.to_bits() {
                    wk
                } else {
                    let z = wk / self.u_diag[k];
                    self.work[k] = z;
                    z
                };
                self.record_ft_eta_entry(k, k0, d_k0, zk);
            }
        }
        self.apply_ft_etas_sparse_btran(stamp_u);
        self.collect_seeds_from_order_and_sinks(EXACT, false);
        let l_sparse = self.btran_sparse_l_stage::<EXACT>(limit, out);
        self.record_btran_density(out.len(), l_sparse);
    }

    fn apply_ft_etas_sparse_btran(&mut self, stamp_u: u32) {
        for s in (0..self.ft_eta_rows.len()).rev() {
            let k = self.ft_eta_rows[s];
            if self.mark[k] != stamp_u {
                continue;
            }
            let wk = self.work[k];
            if wk == 0.0 {
                continue;
            }
            for pos in self.ft_eta_starts[s]..self.ft_eta_starts[s + 1] {
                let j = self.ft_eta_cols[pos];
                let val = self.ft_eta_vals[pos];
                if self.mark[j] == stamp_u {
                    self.work[j] -= val * wk;
                } else {
                    self.mark[j] = stamp_u;
                    self.work[j] = -val * wk;
                    self.sinks_buf.push(j);
                }
            }
        }
    }

    fn btran_sparse_l_stage<const EXACT: bool>(
        &mut self,
        limit: usize,
        out: &mut SparseVec,
    ) -> bool {
        let stamp_l = self.next_stamp();
        self.order.clear();
        self.sinks_buf.clear();
        let mut l_sparse_ok = true;
        let mut max_k = 0usize;
        for idx in 0..self.seeds_buf.len() {
            let (k, v) = self.seeds_buf[idx];
            max_k = max_k.max(k);
            if !l_sparse_ok || self.mark[k] == stamp_l {
                self.work[k] += v;
            } else {
                self.work[k] = v;
                let mut dfs = BoundedDfs {
                    mark: &mut self.mark,
                    stamp: stamp_l,
                    limit,
                    stack: &mut self.dfs_stack,
                    order: &mut self.order,
                    sinks: &mut self.sinks_buf,
                    work: &mut self.work,
                };
                if !dfs.reach_csr(k, &self.l_row_starts, &self.l_row_cols) {
                    l_sparse_ok = false;
                }
            }
        }
        if !l_sparse_ok {
            let end_idx = self.l_active_rows.partition_point(|&k| k <= max_k);
            for &k in self.l_active_rows[..end_idx].iter().rev() {
                let wk = self.work[k];
                if wk == 0.0 {
                    continue;
                }
                for idx in self.l_row_starts[k]..self.l_row_starts[k + 1] {
                    self.work[self.l_row_cols[idx]] -= self.l_row_vals[idx] * wk;
                }
            }
            for k in 0..=max_k {
                let v = self.work[k];
                if v != 0.0 {
                    self.work[k] = 0.0;
                    if (EXACT && v != 0.0) || v.abs() > DROP_TOL {
                        out.push(self.row_perm[k], v);
                    }
                }
            }
            return false;
        }
        for idx_pos in (0..self.order.len()).rev() {
            let k = self.order[idx_pos];
            let wk = self.work[k];
            if wk == 0.0 {
                continue;
            }
            for idx in self.l_row_starts[k]..self.l_row_starts[k + 1] {
                self.work[self.l_row_cols[idx]] -= self.l_row_vals[idx] * wk;
            }
        }
        for &k in self.order.iter().chain(self.sinks_buf.iter()) {
            let v = self.work[k];
            self.work[k] = 0.0;
            if (EXACT && v != 0.0) || v.abs() > DROP_TOL {
                out.push(self.row_perm[k], v);
            }
        }
        true
    }
}
