use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::budget::Budget;
use crate::lp::barrier_std::BarrierPoint;
use crate::lp::crossover::basis_init::{
    dual_consistent_nonbasic_status, is_fixed_bounds, match_initial_basis_rows,
};
use crate::lp::lu::{BasisFactor, SparseVec};
use crate::lp::model::ScaledLpModel;
use crate::lp::{Basis, VarStatus};

pub(super) const PIVOT_TOL: f64 = 1e-9;
pub(super) const MIN_PIVOT_ABS: f64 = 1e-6;
pub(super) const MIN_PIVOT_REL: f64 = 1e-5;
pub(super) const PRIMAL_TOL: f64 = 1e-7;
const SUPERBASIC_TOL: f64 = 1e-7;
const MAX_REFACTOR_FREQ: usize = 200;

#[derive(Debug, Clone)]
pub(in crate::lp::crossover) struct CrossoverPushOutcome {
    pub(in crate::lp::crossover) basis: Basis,
    #[cfg(test)]
    pub(in crate::lp::crossover) primal_pushes: usize,
    #[cfg(test)]
    pub(in crate::lp::crossover) primal_pivots: usize,
    #[cfg(test)]
    pub(in crate::lp::crossover) stopped_early: bool,
}

#[must_use]
pub(in crate::lp::crossover) fn crossover_push_work_cap(model: &ScaledLpModel) -> u64 {
    let base = (model.nnz() as u64)
        .saturating_add(model.num_total() as u64)
        .max(1_000);
    base.saturating_mul(512).max(20_000_000)
}

#[must_use]
pub(in crate::lp::crossover) fn push_crossover_basis(
    model: &ScaledLpModel,
    point: &BarrierPoint,
    budget: Budget,
    cancel_flag: Option<&Arc<AtomicBool>>,
) -> CrossoverPushOutcome {
    let m = model.num_rows();
    let n = model.num_cols();
    if m == 0 {
        return CrossoverPushOutcome {
            basis: Basis::all_logical(
                n,
                0,
                model.orig_col_lb(),
                model.orig_col_ub(),
                model.orig_obj(),
            ),
            #[cfg(test)]
            primal_pushes: 0,
            #[cfg(test)]
            primal_pivots: 0,
            #[cfg(test)]
            stopped_early: false,
        };
    }

    let mut st = PushState::new(model, point, budget, cancel_flag);
    st.init_basis_and_factor();
    if !st.check_stopped() {
        st.run_primal_push();
    }
    if !st.check_stopped() {
        st.run_dual_push();
    }
    st.finish()
}

pub(super) struct PushState<'a> {
    pub(super) model: &'a ScaledLpModel,
    pub(super) n: usize,
    pub(super) m: usize,
    pub(super) total: usize,
    pub(super) basic_vars: Vec<usize>,
    pub(super) var_status: Vec<VarStatus>,
    pub(super) x: Vec<f64>,
    pub(super) y: Vec<f64>,
    pub(super) rc: Vec<f64>,
    pub(super) factor: BasisFactor,
    pub(super) col_buf: Vec<(usize, f64)>,
    pub(super) alpha_q: SparseVec,
    pub(super) rho: SparseVec,
    pub(super) row_alpha_vals: Vec<f64>,
    pub(super) row_alpha_idx: Vec<usize>,
    row_alpha_mark: Vec<u32>,
    row_alpha_stamp: u32,
    pub(super) dual_tol: f64,
    pub(super) refactor_freq: usize,
    work_used: u64,
    work_cap: u64,
    budget: Budget,
    cancel_flag: Option<&'a Arc<AtomicBool>>,
    #[cfg(test)]
    pub(super) primal_pushes: usize,
    #[cfg(test)]
    pub(super) primal_pivots: usize,
    stopped_early: bool,
}

impl<'a> PushState<'a> {
    fn new(
        model: &'a ScaledLpModel,
        point: &BarrierPoint,
        budget: Budget,
        cancel_flag: Option<&'a Arc<AtomicBool>>,
    ) -> Self {
        let n = model.num_cols();
        let m = model.num_rows();
        let total = model.num_total();
        let (x, y, rc) = init_scaled_point(model, point);

        Self {
            model,
            n,
            m,
            total,
            basic_vars: Vec::with_capacity(m),
            var_status: vec![VarStatus::ZERO; total],
            x,
            y,
            rc,
            factor: BasisFactor::new(m),
            col_buf: Vec::new(),
            alpha_q: SparseVec::default(),
            rho: SparseVec::default(),
            row_alpha_vals: vec![0.0; total],
            row_alpha_idx: Vec::new(),
            row_alpha_mark: vec![0; total],
            row_alpha_stamp: 1,
            dual_tol: 1e-7 * model.base_max_abs_cost(),
            refactor_freq: (m / 3).clamp(48, MAX_REFACTOR_FREQ),
            work_used: 0,
            work_cap: crossover_push_work_cap(model),
            budget,
            cancel_flag,
            #[cfg(test)]
            primal_pushes: 0,
            #[cfg(test)]
            primal_pivots: 0,
            stopped_early: false,
        }
    }

    #[inline]
    pub(super) fn charge_work(&mut self, units: u64) {
        self.work_used = self.work_used.saturating_add(units);
        crate::work::add(units);
    }

    #[inline]
    pub(super) fn check_stopped(&mut self) -> bool {
        let cancelled = self
            .cancel_flag
            .is_some_and(|flag| flag.load(Ordering::Relaxed));
        if self.work_used >= self.work_cap || self.budget.is_stopped() || cancelled {
            self.stopped_early = true;
            true
        } else {
            false
        }
    }

    #[inline]
    pub(super) fn is_fixed(&self, v: usize) -> bool {
        is_fixed_bounds(self.model.base_lb()[v], self.model.base_ub()[v])
    }

    #[inline]
    pub(super) fn sb_tol_for(&self, v: usize) -> f64 {
        SUPERBASIC_TOL * (1.0 + self.x[v].abs().min(1e4))
    }

    #[inline]
    pub(super) fn is_primal_superbasic(&self, v: usize) -> bool {
        let lb = self.model.base_lb()[v];
        let ub = self.model.base_ub()[v];
        if is_fixed_bounds(lb, ub) {
            return false;
        }
        let tol = self.sb_tol_for(v);
        (!lb.is_finite() || self.x[v] > lb + tol) && (!ub.is_finite() || self.x[v] < ub - tol)
    }

    fn init_basis_and_factor(&mut self) {
        let row_owner = match_initial_basis_rows(self.model, &self.x, &self.rc);
        self.basic_vars.clear();
        self.var_status.fill(VarStatus::ZERO);
        for (r, slot) in row_owner.iter().enumerate() {
            let bv = slot.unwrap_or(self.n + r);
            self.basic_vars.push(bv);
            self.var_status[bv] = VarStatus::basic(r);
        }

        self.factorize_and_repair_singular();
        let lb = self.model.base_lb();
        let ub = self.model.base_ub();
        for v in 0..self.total {
            if !self.var_status[v].is_basic() {
                self.var_status[v] = dual_consistent_nonbasic_status(
                    self.x[v],
                    lb[v],
                    ub[v],
                    self.rc[v],
                    self.dual_tol,
                );
            }
        }
    }

    pub(super) fn factorize_and_repair_singular(&mut self) {
        for _pass in 0..3 {
            let basic_vars = &self.basic_vars;
            let n = self.n;
            let col_starts = self.model.col_starts();
            let col_rows = self.model.col_rows();
            let col_vals = self.model.col_vals();

            let res = self.factor.factorize(self.m, |pos, out| {
                let v = basic_vars[pos];
                if v < n {
                    for idx in col_starts[v]..col_starts[v + 1] {
                        out.push((col_rows[idx], col_vals[idx]));
                    }
                } else {
                    out.push((v - n, -1.0));
                }
            });
            self.charge_work((res.lu_nnz + self.m) as u64);
            if res.singular_cols.is_empty() {
                return;
            }
            let lb = self.model.base_lb();
            let ub = self.model.base_ub();
            for (&pos, &srow) in res.singular_cols.iter().zip(res.singular_rows.iter()) {
                let old_v = self.basic_vars[pos];
                self.var_status[old_v] = dual_consistent_nonbasic_status(
                    self.x[old_v],
                    lb[old_v],
                    ub[old_v],
                    self.rc[old_v],
                    self.dual_tol,
                );
                let logical = self.n + srow;
                self.basic_vars[pos] = logical;
                self.var_status[logical] = VarStatus::basic(pos);
            }
        }
    }

    pub(super) fn fill_col_entries(&mut self, v: usize) {
        self.col_buf.clear();
        if v < self.n {
            let col_starts = self.model.col_starts();
            let col_rows = self.model.col_rows();
            let col_vals = self.model.col_vals();
            for pos in col_starts[v]..col_starts[v + 1] {
                self.col_buf.push((col_rows[pos], col_vals[pos]));
            }
        } else {
            self.col_buf.push((v - self.n, -1.0));
        }
    }

    pub(super) fn compute_pivot_row(&mut self) {
        self.row_alpha_idx.clear();
        self.row_alpha_stamp = self.row_alpha_stamp.wrapping_add(1);
        if self.row_alpha_stamp == 0 {
            self.row_alpha_mark.fill(0);
            self.row_alpha_stamp = 1;
        }
        let stamp = self.row_alpha_stamp;
        let row_starts = self.model.row_starts();
        let row_cols = self.model.row_cols();
        let row_vals = self.model.row_vals();

        for (&r, &rho_r) in self.rho.indices.iter().zip(self.rho.values.iter()) {
            let start = row_starts[r];
            let end = row_starts[r + 1];
            for (&c_u32, &val) in row_cols[start..end].iter().zip(&row_vals[start..end]) {
                let c = c_u32 as usize;
                if !self.var_status[c].is_nb_active() {
                    continue;
                }
                let contrib = rho_r * val;
                if self.row_alpha_mark[c] == stamp {
                    self.row_alpha_vals[c] += contrib;
                } else {
                    self.row_alpha_mark[c] = stamp;
                    self.row_alpha_vals[c] = contrib;
                    self.row_alpha_idx.push(c);
                }
            }

            let logical = self.n + r;
            if self.var_status[logical].is_nb_active() {
                self.row_alpha_mark[logical] = stamp;
                self.row_alpha_vals[logical] = -rho_r;
                self.row_alpha_idx.push(logical);
            }
        }
    }

    pub(super) fn recompute_primal(&mut self) {
        let col_starts = self.model.col_starts();
        let col_rows = self.model.col_rows();
        let col_vals = self.model.col_vals();
        let mut rhs = vec![0.0_f64; self.m];
        for j in 0..self.n {
            if self.var_status[j].is_basic() {
                continue;
            }
            let xj = self.x[j];
            if xj == 0.0 {
                continue;
            }
            for pos in col_starts[j]..col_starts[j + 1] {
                rhs[col_rows[pos]] -= col_vals[pos] * xj;
            }
        }
        for (r, slot) in rhs.iter_mut().enumerate() {
            let v = self.n + r;
            if !self.var_status[v].is_basic() && self.x[v] != 0.0 {
                *slot += self.x[v];
            }
        }
        self.factor.ftran_dense(&mut rhs);
        for (p, &val) in rhs.iter().enumerate() {
            self.x[self.basic_vars[p]] = val;
        }
        self.charge_work((self.model.nnz() + self.factor.lu_nnz() + self.m) as u64);
    }

    fn finish(self) -> CrossoverPushOutcome {
        CrossoverPushOutcome {
            basis: Basis {
                basic_vars: self.basic_vars,
                var_status: self.var_status,
                dse_weights: None,
            },
            #[cfg(test)]
            primal_pushes: self.primal_pushes,
            #[cfg(test)]
            primal_pivots: self.primal_pivots,
            #[cfg(test)]
            stopped_early: self.stopped_early,
        }
    }
}

#[inline]
pub(super) fn sparse_lookup(vec: &SparseVec, target: usize) -> f64 {
    for (&idx, &val) in vec.indices.iter().zip(vec.values.iter()) {
        if idx == target {
            return val;
        }
    }
    0.0
}

fn init_scaled_point(
    model: &ScaledLpModel,
    point: &BarrierPoint,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = model.num_cols();
    let m = model.num_rows();
    let total = model.num_total();
    let lb = model.base_lb();
    let ub = model.base_ub();
    let cost = model.base_cost();

    let mut x = vec![0.0_f64; total];
    let col_scale = model.col_scale();
    for j in 0..n {
        x[j] = (point.primal[j] / col_scale[j]).clamp(lb[j], ub[j]);
    }
    let row_starts = model.row_starts();
    let row_cols = model.row_cols();
    let row_vals = model.row_vals();
    for r in 0..m {
        let mut sum = 0.0_f64;
        for pos in row_starts[r]..row_starts[r + 1] {
            sum += row_vals[pos] * x[row_cols[pos] as usize];
        }
        x[n + r] = sum;
    }

    let mut y = vec![0.0_f64; m];
    let row_scale = model.row_scale();
    for r in 0..m {
        y[r] = point.row_duals[r] / row_scale[r];
    }

    let mut rc = vec![0.0_f64; total];
    let col_starts = model.col_starts();
    let col_rows = model.col_rows();
    let col_vals = model.col_vals();
    for j in 0..n {
        let mut dot = 0.0_f64;
        for pos in col_starts[j]..col_starts[j + 1] {
            dot += col_vals[pos] * y[col_rows[pos]];
        }
        rc[j] = cost[j] - dot;
    }
    rc[n..(n + m)].copy_from_slice(&y);
    (x, y, rc)
}
