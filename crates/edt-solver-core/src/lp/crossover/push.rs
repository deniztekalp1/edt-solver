//! Primal and dual superbasic push stages for barrier-to-simplex crossover.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::budget::Budget;
use crate::lp::barrier::BarrierPoint;
use crate::lp::crossover::{
    dual_consistent_nonbasic_status, is_fixed_bounds, match_initial_basis_rows,
};
use crate::lp::lu::{BasisFactor, SparseVec};
use crate::lp::model::ScaledLpModel;
use crate::lp::{Basis, VarStatus, VarStatusKind};

const PIVOT_TOL: f64 = 1e-9;
const MIN_PIVOT_ABS: f64 = 1e-6;
const MIN_PIVOT_REL: f64 = 1e-5;
const PRIMAL_TOL: f64 = 1e-7;
const SUPERBASIC_TOL: f64 = 1e-7;
const MAX_REFACTOR_FREQ: usize = 200;

#[derive(Debug, Clone)]
pub(super) struct CrossoverPushOutcome {
    pub(super) basis: Basis,
    #[cfg(test)]
    pub(super) primal_pushes: usize,
    #[cfg(test)]
    pub(super) primal_pivots: usize,
    #[cfg(test)]
    pub(super) stopped_early: bool,
}

#[must_use]
pub(super) fn crossover_push_work_cap(model: &ScaledLpModel) -> u64 {
    (model.nnz() as u64)
        .saturating_add(model.num_total() as u64)
        .max(1_000)
        .saturating_mul(512)
        .max(20_000_000)
}

#[must_use]
pub(super) fn push_crossover_basis(
    model: &ScaledLpModel,
    point: &BarrierPoint,
    budget: Budget,
    cancel_flag: Option<&Arc<AtomicBool>>,
) -> CrossoverPushOutcome {
    let (m, n) = (model.num_rows(), model.num_cols());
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

struct PushWork {
    col_buf: Vec<(usize, f64)>,
    alpha_q: SparseVec,
    rho: SparseVec,
    row_alpha_vals: Vec<f64>,
    row_alpha_idx: Vec<usize>,
    row_alpha_mark: Vec<u32>,
    row_alpha_stamp: u32,
}

struct PushLimits<'a> {
    dual_tol: f64,
    refactor_freq: usize,
    work_used: u64,
    work_cap: u64,
    budget: Budget,
    cancel_flag: Option<&'a Arc<AtomicBool>>,
    #[cfg(test)]
    primal_pushes: usize,
    #[cfg(test)]
    primal_pivots: usize,
    stopped_early: bool,
}

struct PushState<'a> {
    model: &'a ScaledLpModel,
    n: usize,
    m: usize,
    total: usize,
    basic_vars: Vec<usize>,
    var_status: Vec<VarStatus>,
    x: Vec<f64>,
    y: Vec<f64>,
    rc: Vec<f64>,
    factor: BasisFactor,
    work: PushWork,
    lim: PushLimits<'a>,
}

#[derive(Clone, Copy)]
enum PrimalDirOutcome {
    BoundHit {
        theta: f64,
        target_status: VarStatus,
        target_val: f64,
    },
    BasisPivot {
        theta: f64,
        leave_pos: usize,
        leave_status: VarStatus,
        leave_val: f64,
        pivot_alpha: f64,
        leave_is_fixed: bool,
    },
    Unbounded,
    Unstable,
}

#[derive(Clone, Copy)]
enum DualDirDecision {
    ShiftOnly,
    Pivot {
        entering: usize,
        step: f64,
        alpha_pq: f64,
    },
    Skip,
}

#[derive(Clone, Copy)]
struct DualPivotStep {
    pos: usize,
    leaving: usize,
    entering: usize,
    sigma: f64,
    step: f64,
    alpha_pq: f64,
    leaving_status: VarStatus,
}

impl<'a> PushState<'a> {
    fn new(
        model: &'a ScaledLpModel,
        point: &BarrierPoint,
        budget: Budget,
        cancel_flag: Option<&'a Arc<AtomicBool>>,
    ) -> Self {
        let (n, m, total) = (model.num_cols(), model.num_rows(), model.num_total());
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
            work: PushWork {
                col_buf: Vec::new(),
                alpha_q: SparseVec::default(),
                rho: SparseVec::default(),
                row_alpha_vals: vec![0.0; total],
                row_alpha_idx: Vec::new(),
                row_alpha_mark: vec![0; total],
                row_alpha_stamp: 1,
            },
            lim: PushLimits {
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
            },
        }
    }

    #[inline]
    fn charge_work(&mut self, units: u64) {
        self.lim.work_used = self.lim.work_used.saturating_add(units);
        crate::work::add(units);
    }

    #[inline]
    fn check_stopped(&mut self) -> bool {
        let cancelled = self
            .lim
            .cancel_flag
            .is_some_and(|flag| flag.load(Ordering::Relaxed));
        if self.lim.work_used >= self.lim.work_cap || self.lim.budget.is_stopped() || cancelled {
            self.lim.stopped_early = true;
            true
        } else {
            false
        }
    }

    #[inline]
    fn is_fixed(&self, v: usize) -> bool {
        is_fixed_bounds(self.model.base_lb()[v], self.model.base_ub()[v])
    }

    #[inline]
    fn sb_tol_for(&self, v: usize) -> f64 {
        SUPERBASIC_TOL * (1.0 + self.x[v].abs().min(1e4))
    }

    #[inline]
    fn is_primal_superbasic(&self, v: usize) -> bool {
        let (lb, ub) = (self.model.base_lb()[v], self.model.base_ub()[v]);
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
        let (lb, ub) = (self.model.base_lb(), self.model.base_ub());
        for v in 0..self.total {
            if !self.var_status[v].is_basic() {
                self.var_status[v] = dual_consistent_nonbasic_status(
                    self.x[v],
                    lb[v],
                    ub[v],
                    self.rc[v],
                    self.lim.dual_tol,
                );
            }
        }
    }

    fn factorize_and_repair_singular(&mut self) {
        for _pass in 0..3 {
            let (basic_vars, n) = (&self.basic_vars, self.n);
            let (col_starts, col_rows, col_vals) = (
                self.model.col_starts(),
                self.model.col_rows(),
                self.model.col_vals(),
            );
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
            let (lb, ub) = (self.model.base_lb(), self.model.base_ub());
            for (&pos, &srow) in res.singular_cols.iter().zip(res.singular_rows.iter()) {
                let old_v = self.basic_vars[pos];
                self.var_status[old_v] = dual_consistent_nonbasic_status(
                    self.x[old_v],
                    lb[old_v],
                    ub[old_v],
                    self.rc[old_v],
                    self.lim.dual_tol,
                );
                let logical = self.n + srow;
                self.basic_vars[pos] = logical;
                self.var_status[logical] = VarStatus::basic(pos);
            }
        }
    }

    fn fill_col_entries(&mut self, v: usize) {
        self.work.col_buf.clear();
        if v < self.n {
            let (cs, cr, cv) = (
                self.model.col_starts(),
                self.model.col_rows(),
                self.model.col_vals(),
            );
            for pos in cs[v]..cs[v + 1] {
                self.work.col_buf.push((cr[pos], cv[pos]));
            }
        } else {
            self.work.col_buf.push((v - self.n, -1.0));
        }
    }

    fn compute_pivot_row(&mut self) {
        self.work.row_alpha_idx.clear();
        self.work.row_alpha_stamp = self.work.row_alpha_stamp.wrapping_add(1);
        if self.work.row_alpha_stamp == 0 {
            self.work.row_alpha_mark.fill(0);
            self.work.row_alpha_stamp = 1;
        }
        let stamp = self.work.row_alpha_stamp;
        let (rs, rc, rv) = (
            self.model.row_starts(),
            self.model.row_cols(),
            self.model.row_vals(),
        );
        for (&r, &rho_r) in self.work.rho.indices.iter().zip(&self.work.rho.values) {
            for (&c_u32, &val) in rc[rs[r]..rs[r + 1]].iter().zip(&rv[rs[r]..rs[r + 1]]) {
                let c = c_u32 as usize;
                if !self.var_status[c].is_nb_active() {
                    continue;
                }
                let contrib = rho_r * val;
                if self.work.row_alpha_mark[c] == stamp {
                    self.work.row_alpha_vals[c] += contrib;
                } else {
                    self.work.row_alpha_mark[c] = stamp;
                    self.work.row_alpha_vals[c] = contrib;
                    self.work.row_alpha_idx.push(c);
                }
            }
            let logical = self.n + r;
            if self.var_status[logical].is_nb_active() {
                self.work.row_alpha_mark[logical] = stamp;
                self.work.row_alpha_vals[logical] = -rho_r;
                self.work.row_alpha_idx.push(logical);
            }
        }
    }

    fn recompute_primal(&mut self) {
        let (cs, cr, cv) = (
            self.model.col_starts(),
            self.model.col_rows(),
            self.model.col_vals(),
        );
        let mut rhs = vec![0.0_f64; self.m];
        for j in 0..self.n {
            let xj = self.x[j];
            if !self.var_status[j].is_basic() && xj != 0.0 {
                for pos in cs[j]..cs[j + 1] {
                    rhs[cr[pos]] -= cv[pos] * xj;
                }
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
            primal_pushes: self.lim.primal_pushes,
            #[cfg(test)]
            primal_pivots: self.lim.primal_pivots,
            #[cfg(test)]
            stopped_early: self.lim.stopped_early,
        }
    }

    // -----------------------------------------------------------------------
    // Primal superbasic push
    // -----------------------------------------------------------------------

    fn run_primal_push(&mut self) {
        let mut superbasics = self.collect_primal_superbasics();
        self.recompute_primal();
        superbasics.sort_unstable_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| {
                    if a.1 {
                        b.2.total_cmp(&a.2)
                    } else {
                        a.2.total_cmp(&b.2)
                    }
                })
                .then_with(|| a.0.cmp(&b.0))
        });

        for (step_idx, &(q, _, _)) in superbasics.iter().enumerate() {
            if step_idx % 32 == 0 && self.check_stopped() {
                return;
            }
            if !self.var_status[q].is_basic() {
                self.push_single_primal_superbasic(q);
            }
        }
    }

    fn collect_primal_superbasics(&mut self) -> Vec<(usize, bool, f64)> {
        let (lb, ub) = (self.model.base_lb(), self.model.base_ub());
        let mut superbasics = Vec::new();
        for v in 0..self.total {
            if self.var_status[v].is_basic() {
                continue;
            }
            if is_fixed_bounds(lb[v], ub[v]) {
                self.x[v] = lb[v];
                self.var_status[v] = VarStatus::FIXED;
            } else if !lb[v].is_finite() && !ub[v].is_finite() {
                self.var_status[v] = VarStatus::ZERO;
                if self.x[v].abs() > self.sb_tol_for(v) {
                    superbasics.push((v, true, f64::INFINITY));
                } else {
                    self.x[v] = 0.0;
                }
            } else {
                self.classify_bounded_nonbasic(v, lb[v], ub[v], &mut superbasics);
            }
        }
        superbasics
    }

    fn classify_bounded_nonbasic(
        &mut self,
        v: usize,
        lb_v: f64,
        ub_v: f64,
        superbasics: &mut Vec<(usize, bool, f64)>,
    ) {
        let (tol, snap_tol, rc_v) = (self.sb_tol_for(v), 1e-9, self.rc[v]);
        if rc_v > self.lim.dual_tol && lb_v.is_finite() {
            if self.x[v] > lb_v + tol {
                superbasics.push((v, true, rc_v));
            } else {
                if (self.x[v] - lb_v).abs() <= snap_tol {
                    self.x[v] = lb_v;
                }
                self.var_status[v] = VarStatus::AT_LOWER;
            }
            return;
        }
        if rc_v < -self.lim.dual_tol && ub_v.is_finite() {
            if self.x[v] < ub_v - tol {
                superbasics.push((v, true, -rc_v));
            } else {
                if (ub_v - self.x[v]).abs() <= snap_tol {
                    self.x[v] = ub_v;
                }
                self.var_status[v] = VarStatus::AT_UPPER;
            }
            return;
        }
        let d_lo = if lb_v.is_finite() {
            (self.x[v] - lb_v).max(0.0)
        } else {
            f64::INFINITY
        };
        let d_hi = if ub_v.is_finite() {
            (ub_v - self.x[v]).max(0.0)
        } else {
            f64::INFINITY
        };
        let d_min = d_lo.min(d_hi);
        if d_min <= tol {
            if d_lo <= d_hi && lb_v.is_finite() {
                if d_lo <= snap_tol {
                    self.x[v] = lb_v;
                }
                self.var_status[v] = VarStatus::AT_LOWER;
            } else if ub_v.is_finite() {
                if d_hi <= snap_tol {
                    self.x[v] = ub_v;
                }
                self.var_status[v] = VarStatus::AT_UPPER;
            }
        } else {
            superbasics.push((v, false, d_min));
        }
    }

    fn push_single_primal_superbasic(&mut self, q: usize) {
        let (rc_q, lb_q, ub_q, tol) = (
            self.rc[q],
            self.model.base_lb()[q],
            self.model.base_ub()[q],
            self.sb_tol_for(q),
        );
        if rc_q.abs() <= self.lim.dual_tol
            && ((lb_q.is_finite() && (self.x[q] - lb_q).abs() <= tol)
                || (ub_q.is_finite() && (ub_q - self.x[q]).abs() <= tol))
        {
            return;
        }
        let (allow_down, allow_up) = (rc_q >= -self.lim.dual_tol, rc_q <= self.lim.dual_tol);
        for attempt in 0..2 {
            self.fill_col_entries(q);
            self.factor
                .ftran_sparse_save_spike(&self.work.col_buf, &mut self.work.alpha_q);
            self.charge_work((self.work.col_buf.len() + self.work.alpha_q.len() + 16) as u64);

            let down = if allow_down {
                self.eval_primal_dir(q, -1.0)
            } else {
                PrimalDirOutcome::Unbounded
            };
            let up = if allow_up {
                self.eval_primal_dir(q, 1.0)
            } else {
                PrimalDirOutcome::Unbounded
            };
            match pick_primal_direction(down, up) {
                Some((sigma, outcome)) => {
                    self.apply_primal_outcome(q, sigma, outcome);
                    return;
                }
                None if attempt == 0 && self.factor.num_etas() > 0 => {
                    self.factorize_and_repair_singular();
                    self.recompute_primal();
                }
                None => return,
            }
        }
    }

    fn eval_primal_dir(&self, q: usize, sigma: f64) -> PrimalDirOutcome {
        let (lb, ub) = (self.model.base_lb(), self.model.base_ub());
        let (theta_q, target_status, target_val) = if sigma < 0.0 && lb[q].is_finite() {
            ((self.x[q] - lb[q]).max(0.0), VarStatus::AT_LOWER, lb[q])
        } else if sigma > 0.0 && ub[q].is_finite() {
            ((ub[q] - self.x[q]).max(0.0), VarStatus::AT_UPPER, ub[q])
        } else {
            (f64::INFINITY, VarStatus::ZERO, 0.0)
        };
        let (theta_max, any_blocker) = self.primal_ratio_pass1(sigma);
        if theta_q.is_finite() && theta_q <= theta_max && self.primal_step_safe(sigma, theta_q) {
            return PrimalDirOutcome::BoundHit {
                theta: theta_q,
                target_status,
                target_val,
            };
        }
        if !any_blocker {
            return PrimalDirOutcome::Unbounded;
        }
        self.primal_ratio_pass2(sigma, theta_q, theta_max)
    }

    #[inline]
    fn primal_blocking_ratio(
        &self,
        bv: usize,
        g_p: f64,
        tol: f64,
    ) -> Option<(f64, VarStatus, f64)> {
        let (lb_v, ub_v) = (self.model.base_lb()[bv], self.model.base_ub()[bv]);
        let fixed = is_fixed_bounds(lb_v, ub_v);
        if g_p > PIVOT_TOL && ub_v.is_finite() {
            let st = if fixed {
                VarStatus::FIXED
            } else {
                VarStatus::AT_UPPER
            };
            Some((((ub_v - self.x[bv]).max(0.0) + tol) / g_p, st, ub_v))
        } else if g_p < -PIVOT_TOL && lb_v.is_finite() {
            let st = if fixed {
                VarStatus::FIXED
            } else {
                VarStatus::AT_LOWER
            };
            Some((((self.x[bv] - lb_v).max(0.0) + tol) / (-g_p), st, lb_v))
        } else {
            None
        }
    }

    fn primal_ratio_pass1(&self, sigma: f64) -> (f64, bool) {
        let (mut theta_max, mut any_blocker) = (f64::INFINITY, false);
        for (&p, &alpha_p) in self
            .work
            .alpha_q
            .indices
            .iter()
            .zip(&self.work.alpha_q.values)
        {
            if alpha_p.abs() <= PIVOT_TOL {
                continue;
            }
            let bv = self.basic_vars[p];
            let tol = if self.is_fixed(bv) { 0.0 } else { PRIMAL_TOL };
            if let Some((harris, _, _)) = self.primal_blocking_ratio(bv, -sigma * alpha_p, tol) {
                any_blocker = true;
                theta_max = theta_max.min(harris);
            }
        }
        (theta_max, any_blocker)
    }

    fn primal_ratio_pass2(&self, sigma: f64, theta_q: f64, theta_max: f64) -> PrimalDirOutcome {
        let ratio_cap = theta_max.min(theta_q);
        let col_max_alpha = self
            .work
            .alpha_q
            .values
            .iter()
            .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let piv_floor = (MIN_PIVOT_REL * col_max_alpha).max(MIN_PIVOT_ABS);
        let mut max_alpha = 0.0_f64;
        for (&p, &alpha_p) in self
            .work
            .alpha_q
            .indices
            .iter()
            .zip(&self.work.alpha_q.values)
        {
            if alpha_p.abs() >= piv_floor
                && let Some((ratio, _, _)) =
                    self.primal_blocking_ratio(self.basic_vars[p], -sigma * alpha_p, 0.0)
                && ratio <= ratio_cap
            {
                max_alpha = max_alpha.max(alpha_p.abs());
            }
        }
        if max_alpha < piv_floor {
            return PrimalDirOutcome::Unstable;
        }

        let prefer_floor = (1e-2 * max_alpha).max(piv_floor);
        let mut best: Option<(usize, u8, f64, f64, VarStatus, f64, f64)> = None;
        for (&p, &alpha_p) in self
            .work
            .alpha_q
            .indices
            .iter()
            .zip(&self.work.alpha_q.values)
        {
            if alpha_p.abs() < piv_floor {
                continue;
            }
            let bv = self.basic_vars[p];
            let Some((ratio, lstat, lval)) = self.primal_blocking_ratio(bv, -sigma * alpha_p, 0.0)
            else {
                continue;
            };
            if ratio > ratio_cap {
                continue;
            }
            let tier = if alpha_p.abs() >= prefer_floor {
                if self.is_fixed(bv) {
                    2u8
                } else {
                    u8::from(self.rc[bv].abs() > self.lim.dual_tol)
                }
            } else {
                0u8
            };
            if best.is_none_or(|(bp, bt, _, ba, _, _, _)| {
                tier > bt
                    || (tier == bt
                        && (alpha_p.abs() > ba
                            || (alpha_p.abs().to_bits() == ba.to_bits() && p < bp)))
            }) {
                best = Some((p, tier, ratio, alpha_p.abs(), lstat, lval, alpha_p));
            }
        }
        match best {
            Some((leave_pos, tier, ratio, _, leave_status, leave_val, pivot_alpha)) => {
                PrimalDirOutcome::BasisPivot {
                    theta: ratio.clamp(0.0, theta_q),
                    leave_pos,
                    leave_status,
                    leave_val,
                    pivot_alpha,
                    leave_is_fixed: tier > 0,
                }
            }
            None => PrimalDirOutcome::Unstable,
        }
    }

    fn primal_step_safe(&self, sigma: f64, theta: f64) -> bool {
        let (lb, ub, tol) = (self.model.base_lb(), self.model.base_ub(), 2.0 * PRIMAL_TOL);
        for (&p, &alpha_p) in self
            .work
            .alpha_q
            .indices
            .iter()
            .zip(&self.work.alpha_q.values)
        {
            if alpha_p.abs() <= PIVOT_TOL {
                continue;
            }
            let bv = self.basic_vars[p];
            let (cur_x, next_x) = (self.x[bv], self.x[bv] - sigma * theta * alpha_p);
            let cur_viol = (lb[bv] - cur_x).max(cur_x - ub[bv]).max(0.0);
            let next_viol = (lb[bv] - next_x).max(next_x - ub[bv]).max(0.0);
            if next_viol > cur_viol + tol {
                return false;
            }
        }
        true
    }

    fn apply_primal_outcome(&mut self, q: usize, sigma: f64, outcome: PrimalDirOutcome) {
        match outcome {
            PrimalDirOutcome::BoundHit {
                theta,
                target_status,
                target_val,
            } => {
                for (&p, &alpha_p) in self
                    .work
                    .alpha_q
                    .indices
                    .iter()
                    .zip(&self.work.alpha_q.values)
                {
                    self.x[self.basic_vars[p]] -= sigma * theta * alpha_p;
                }
                self.x[q] = target_val;
                self.var_status[q] = target_status;
                #[cfg(test)]
                {
                    self.lim.primal_pushes += 1;
                }
            }
            PrimalDirOutcome::BasisPivot {
                theta,
                leave_pos,
                leave_status,
                leave_val,
                pivot_alpha,
                ..
            } => {
                let leaving = self.basic_vars[leave_pos];
                for (&p, &alpha_p) in self
                    .work
                    .alpha_q
                    .indices
                    .iter()
                    .zip(&self.work.alpha_q.values)
                {
                    self.x[self.basic_vars[p]] -= sigma * theta * alpha_p;
                }
                self.x[q] += sigma * theta;
                if (self.x[leaving] - leave_val).abs() <= 1e-4 * (1.0 + leave_val.abs()) {
                    self.x[leaving] = leave_val;
                }
                self.basic_vars[leave_pos] = q;
                self.var_status[q] = VarStatus::basic(leave_pos);
                self.var_status[leaving] = leave_status;

                let ok = self.factor.update_forrest_tomlin(leave_pos, pivot_alpha);
                if !ok || self.factor.needs_refactor(self.lim.refactor_freq) {
                    self.factorize_and_repair_singular();
                    self.recompute_primal();
                }
                #[cfg(test)]
                {
                    self.lim.primal_pivots += 1;
                }
            }
            PrimalDirOutcome::Unbounded | PrimalDirOutcome::Unstable => {}
        }
    }

    // -----------------------------------------------------------------------
    // Dual superbasic push
    // -----------------------------------------------------------------------

    fn run_dual_push(&mut self) {
        let mut queue: Vec<(usize, bool, f64)> = (0..self.m)
            .filter_map(|p| {
                let v = self.basic_vars[p];
                let r = self.rc[v].abs();
                (r > self.lim.dual_tol)
                    .then(|| (p, self.is_fixed(v) || !self.is_primal_superbasic(v), r))
            })
            .collect();
        queue.sort_unstable_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.2.total_cmp(&a.2))
                .then_with(|| a.0.cmp(&b.0))
        });

        for (step_idx, &(pos, _, _)) in queue.iter().enumerate() {
            if step_idx % 32 == 0 && self.check_stopped() {
                return;
            }
            self.push_single_dual_superbasic(pos);
        }
    }

    fn push_single_dual_superbasic(&mut self, pos: usize) {
        for attempt in 0..2 {
            let v = self.basic_vars[pos];
            let rc_v = self.rc[v];
            if rc_v.abs() <= self.lim.dual_tol {
                return;
            }
            let sigma = if rc_v > 0.0 { 1.0 } else { -1.0 };
            let target_lambda = rc_v.abs();
            let leave_status =
                dual_leaving_status(self.model.base_lb()[v], self.model.base_ub()[v], sigma);

            self.factor.btran_unit(pos, &mut self.work.rho);
            self.compute_pivot_row();
            self.charge_work((self.work.rho.len() + self.work.row_alpha_idx.len() + 16) as u64);

            match self.eval_dual_push(sigma, target_lambda, leave_status.is_some()) {
                DualDirDecision::ShiftOnly => {
                    for (&r, &rho_r) in self.work.rho.indices.iter().zip(&self.work.rho.values) {
                        self.y[r] += sigma * target_lambda * rho_r;
                    }
                    for &j in &self.work.row_alpha_idx {
                        self.rc[j] -= sigma * target_lambda * self.work.row_alpha_vals[j];
                    }
                    self.rc[v] = 0.0;
                    return;
                }
                DualDirDecision::Pivot {
                    entering,
                    step,
                    alpha_pq,
                } => {
                    let Some(lstat) = leave_status else {
                        return;
                    };
                    let ok = self.execute_dual_pivot(DualPivotStep {
                        pos,
                        leaving: v,
                        entering,
                        sigma,
                        step,
                        alpha_pq,
                        leaving_status: lstat,
                    });
                    if ok || attempt == 1 {
                        return;
                    }
                }
                DualDirDecision::Skip => return,
            }
        }
    }

    fn eval_dual_push(&self, sigma: f64, target_lambda: f64, can_leave: bool) -> DualDirDecision {
        let (best_sb, lambda_max, any_blocker) = self.dual_ratio_pass1(sigma, can_leave);
        if let Some((entering, alpha_pq)) = best_sb {
            return DualDirDecision::Pivot {
                entering,
                step: 0.0,
                alpha_pq,
            };
        }
        if target_lambda <= lambda_max && self.dual_shift_safe(sigma, target_lambda) {
            return DualDirDecision::ShiftOnly;
        }
        if !can_leave || !any_blocker {
            return DualDirDecision::Skip;
        }
        self.dual_ratio_pass2(sigma, target_lambda, lambda_max)
    }

    #[inline]
    fn dual_blocking_ratio(st: VarStatus, rc_j: f64, g: f64, tol: f64) -> Option<f64> {
        match st.kind() {
            VarStatusKind::AtLower if g < -PIVOT_TOL => Some((rc_j.max(0.0) + tol) / (-g)),
            VarStatusKind::AtUpper if g > PIVOT_TOL => Some(((-rc_j).max(0.0) + tol) / g),
            VarStatusKind::Basic(_)
            | VarStatusKind::AtLower
            | VarStatusKind::AtUpper
            | VarStatusKind::Fixed
            | VarStatusKind::Zero => None,
        }
    }

    fn dual_ratio_pass1(&self, sigma: f64, can_leave: bool) -> (Option<(usize, f64)>, f64, bool) {
        let mut best_sb: Option<(usize, u8, f64, f64)> = None;
        let (mut lambda_max, mut any_blocker) = (f64::INFINITY, false);

        for &j in &self.work.row_alpha_idx {
            let alpha = self.work.row_alpha_vals[j];
            if alpha.abs() <= PIVOT_TOL {
                continue;
            }
            let (st, rc_j) = (self.var_status[j], self.rc[j]);
            let sb_tier = if st == VarStatus::ZERO {
                2u8
            } else {
                u8::from(rc_j.abs() <= self.lim.dual_tol && self.is_primal_superbasic(j))
            };
            if sb_tier > 0 && can_leave && alpha.abs() >= MIN_PIVOT_ABS {
                if best_sb.is_none_or(|(bj, bt, ba, _)| {
                    sb_tier > bt
                        || (sb_tier == bt
                            && (alpha.abs() > ba
                                || (alpha.abs().to_bits() == ba.to_bits() && j < bj)))
                }) {
                    best_sb = Some((j, sb_tier, alpha.abs(), alpha));
                }
                continue;
            }
            if let Some(harris) =
                Self::dual_blocking_ratio(st, rc_j, -sigma * alpha, self.lim.dual_tol)
            {
                any_blocker = true;
                lambda_max = lambda_max.min(harris);
            }
        }
        (best_sb.map(|(j, _, _, a)| (j, a)), lambda_max, any_blocker)
    }

    fn dual_ratio_pass2(&self, sigma: f64, target_lambda: f64, lambda_max: f64) -> DualDirDecision {
        let row_max_alpha = self.work.row_alpha_idx.iter().fold(0.0_f64, |acc, &j| {
            acc.max(self.work.row_alpha_vals[j].abs())
        });
        let piv_floor = (MIN_PIVOT_REL * row_max_alpha).max(MIN_PIVOT_ABS);
        let mut best_q: Option<(usize, f64, f64, f64)> = None;
        for &j in &self.work.row_alpha_idx {
            let alpha = self.work.row_alpha_vals[j];
            if alpha.abs() < piv_floor {
                continue;
            }
            let Some(ratio) =
                Self::dual_blocking_ratio(self.var_status[j], self.rc[j], -sigma * alpha, 0.0)
            else {
                continue;
            };
            if ratio <= lambda_max
                && best_q.is_none_or(|(bj, _, ba, _)| {
                    alpha.abs() > ba || (alpha.abs().to_bits() == ba.to_bits() && j < bj)
                })
            {
                best_q = Some((j, ratio, alpha.abs(), alpha));
            }
        }
        match best_q {
            Some((entering, ratio, _, alpha_pq)) => DualDirDecision::Pivot {
                entering,
                step: ratio.clamp(0.0, target_lambda),
                alpha_pq,
            },
            None => DualDirDecision::Skip,
        }
    }

    fn dual_shift_safe(&self, sigma: f64, step: f64) -> bool {
        let tol = 2.0 * self.lim.dual_tol;
        for &j in &self.work.row_alpha_idx {
            let alpha = self.work.row_alpha_vals[j];
            if alpha.abs() <= PIVOT_TOL {
                continue;
            }
            let next_rc = self.rc[j] - sigma * step * alpha;
            let ok = match self.var_status[j].kind() {
                VarStatusKind::AtLower => next_rc >= -tol,
                VarStatusKind::AtUpper => next_rc <= tol,
                VarStatusKind::Zero => next_rc.abs() <= tol,
                VarStatusKind::Basic(_) | VarStatusKind::Fixed => true,
            };
            if !ok {
                return false;
            }
        }
        true
    }

    fn execute_dual_pivot(&mut self, pv: DualPivotStep) -> bool {
        self.fill_col_entries(pv.entering);
        self.factor
            .ftran_sparse_save_spike(&self.work.col_buf, &mut self.work.alpha_q);
        self.charge_work((self.work.col_buf.len() + self.work.alpha_q.len() + 16) as u64);

        let pivot_alpha = sparse_lookup(&self.work.alpha_q, pv.pos);
        let scale = 1.0_f64.max(pivot_alpha.abs()).max(pv.alpha_pq.abs());
        if pivot_alpha.abs() < MIN_PIVOT_ABS || (pivot_alpha - pv.alpha_pq).abs() > 1e-3 * scale {
            if self.factor.num_etas() > 0 {
                self.factorize_and_repair_singular();
                return false;
            }
            return true;
        }
        if pv.step > 0.0 {
            for (&r, &rho_r) in self.work.rho.indices.iter().zip(&self.work.rho.values) {
                self.y[r] += pv.sigma * pv.step * rho_r;
            }
            for &j in &self.work.row_alpha_idx {
                self.rc[j] -= pv.sigma * pv.step * self.work.row_alpha_vals[j];
            }
            self.rc[pv.leaving] -= pv.sigma * pv.step;
        }
        self.rc[pv.entering] = 0.0;
        self.basic_vars[pv.pos] = pv.entering;
        self.var_status[pv.entering] = VarStatus::basic(pv.pos);
        self.var_status[pv.leaving] = pv.leaving_status;

        let ok = self.factor.update_forrest_tomlin(pv.pos, pivot_alpha);
        if !ok || self.factor.needs_refactor(self.lim.refactor_freq) {
            self.factorize_and_repair_singular();
        }
        true
    }
}

fn pick_primal_direction(
    down: PrimalDirOutcome,
    up: PrimalDirOutcome,
) -> Option<(f64, PrimalDirOutcome)> {
    match (down, up) {
        (
            d @ PrimalDirOutcome::BoundHit { theta: td, .. },
            u @ PrimalDirOutcome::BoundHit { theta: tu, .. },
        ) => Some(if td <= tu { (-1.0, d) } else { (1.0, u) }),
        (d @ PrimalDirOutcome::BoundHit { .. }, _) => Some((-1.0, d)),
        (_, u @ PrimalDirOutcome::BoundHit { .. }) => Some((1.0, u)),
        (
            d @ PrimalDirOutcome::BasisPivot {
                pivot_alpha: ad,
                leave_is_fixed: fd,
                ..
            },
            u @ PrimalDirOutcome::BasisPivot {
                pivot_alpha: au,
                leave_is_fixed: fu,
                ..
            },
        ) => Some(if (fd && !fu) || (fd == fu && ad.abs() >= au.abs()) {
            (-1.0, d)
        } else {
            (1.0, u)
        }),
        (d @ PrimalDirOutcome::BasisPivot { .. }, _) => Some((-1.0, d)),
        (_, u @ PrimalDirOutcome::BasisPivot { .. }) => Some((1.0, u)),
        (
            PrimalDirOutcome::Unbounded | PrimalDirOutcome::Unstable,
            PrimalDirOutcome::Unbounded | PrimalDirOutcome::Unstable,
        ) => None,
    }
}

fn dual_leaving_status(lb: f64, ub: f64, sigma: f64) -> Option<VarStatus> {
    if is_fixed_bounds(lb, ub) {
        Some(VarStatus::FIXED)
    } else if sigma > 0.0 {
        lb.is_finite().then_some(VarStatus::AT_LOWER)
    } else {
        ub.is_finite().then_some(VarStatus::AT_UPPER)
    }
}

#[inline]
fn sparse_lookup(vec: &SparseVec, target: usize) -> f64 {
    vec.indices
        .iter()
        .zip(&vec.values)
        .find_map(|(&idx, &val)| (idx == target).then_some(val))
        .unwrap_or(0.0)
}

fn init_scaled_point(
    model: &ScaledLpModel,
    point: &BarrierPoint,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (n, m, total) = (model.num_cols(), model.num_rows(), model.num_total());
    let (lb, ub, cost) = (model.base_lb(), model.base_ub(), model.base_cost());
    let mut x = vec![0.0_f64; total];
    for j in 0..n {
        x[j] = (point.primal[j] / model.col_scale()[j]).clamp(lb[j], ub[j]);
    }
    let (rs, rc_idx, rv) = (model.row_starts(), model.row_cols(), model.row_vals());
    for r in 0..m {
        x[n + r] = (rs[r]..rs[r + 1])
            .map(|p| rv[p] * x[rc_idx[p] as usize])
            .sum();
    }
    let y: Vec<f64> = (0..m)
        .map(|r| point.row_duals[r] / model.row_scale()[r])
        .collect();
    let (cs, cr, cv) = (model.col_starts(), model.col_rows(), model.col_vals());
    let mut rc = vec![0.0_f64; total];
    for j in 0..n {
        let dot: f64 = (cs[j]..cs[j + 1]).map(|p| cv[p] * y[cr[p]]).sum();
        rc[j] = cost[j] - dot;
    }
    rc[n..(n + m)].copy_from_slice(&y);
    (x, y, rc)
}
