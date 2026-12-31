use crate::budget::Timer;
use crate::lp::dual_simplex::{
    DualSimplexSolver, MAX_CLEAN_PRIMAL_RESIDUAL, PIVOT_TOL, RefactorCause,
};
use crate::lp::{VarStatus, VarStatusKind};

use super::{DEVEX_MAX_WEIGHT, DEVEX_MIN_WEIGHT, FIXED_BOUND_TOL};

const PRIMAL_STALL_PERTURB_THRESHOLD: u64 = 32;
const PRIMAL_PERTURB_BASE: f64 = 1e-6;

enum PrimalRatioOutcome {
    BoundFlip {
        max_theta: f64,
    },
    Pivot {
        row_p: usize,
        pivot_ftran: f64,
        theta: f64,
        leaving_sign: f64,
    },
    Unbounded,
}

#[derive(Clone, Copy)]
struct PrimalPivotStep {
    entering_q: usize,
    enter_dir: f64,
    row_p: usize,
    pivot_ftran: f64,
    theta: f64,
    leaving_sign: f64,
    exact_gamma_q: f64,
    refactor_freq: usize,
}

struct PrimalBoundsBackup {
    orig_lb: Vec<f64>,
    orig_ub: Vec<f64>,
    perturbed: bool,
}

impl PrimalBoundsBackup {
    fn new() -> Self {
        Self {
            orig_lb: Vec::new(),
            orig_ub: Vec::new(),
            perturbed: false,
        }
    }

    fn activate(&mut self, solver: &mut DualSimplexSolver) {
        if self.perturbed {
            return;
        }
        self.orig_lb.clone_from(&solver.lb);
        self.orig_ub.clone_from(&solver.ub);
        let m = solver.model.num_rows();
        for p in 0..m {
            let v = solver.basic_vars[p];
            if solver.lb[v].is_finite() {
                solver.lb[v] -= PRIMAL_PERTURB_BASE * (0.25 + solver.next_rand_unit());
                solver.basic_lb[p] = solver.lb[v];
            }
            if solver.ub[v].is_finite() {
                solver.ub[v] += PRIMAL_PERTURB_BASE * (0.25 + solver.next_rand_unit());
                solver.basic_ub[p] = solver.ub[v];
            }
        }
        self.perturbed = true;
    }

    fn widen_basic_row(&self, solver: &mut DualSimplexSolver, p: usize) {
        if !self.perturbed {
            return;
        }
        let v = solver.basic_vars[p];
        if solver.lb[v].is_finite() && (solver.x_basic[p] - solver.lb[v]).abs() <= 1e-9 {
            solver.lb[v] -= PRIMAL_PERTURB_BASE * (0.25 + solver.next_rand_unit());
            solver.basic_lb[p] = solver.lb[v];
        }
        if solver.ub[v].is_finite() && (solver.ub[v] - solver.x_basic[p]).abs() <= 1e-9 {
            solver.ub[v] += PRIMAL_PERTURB_BASE * (0.25 + solver.next_rand_unit());
            solver.basic_ub[p] = solver.ub[v];
        }
    }

    fn restore(&mut self, solver: &mut DualSimplexSolver) {
        if !self.perturbed {
            return;
        }
        solver.lb = std::mem::take(&mut self.orig_lb);
        solver.ub = std::mem::take(&mut self.orig_ub);
        let n = solver.model.num_cols();
        let total = solver.model.num_total();
        if solver.sift.active {
            for i in 0..solver.sift.work_cols.len() {
                restore_fixed_if_equal(solver, solver.sift.work_cols[i]);
            }
            for v in n..total {
                restore_fixed_if_equal(solver, v);
            }
        } else {
            for v in 0..total {
                restore_fixed_if_equal(solver, v);
            }
        }
        solver.sync_basic_bounds();
        self.perturbed = false;
    }
}

#[inline]
fn restore_fixed_if_equal(solver: &mut DualSimplexSolver, v: usize) {
    if !solver.var_status[v].is_basic()
        && solver.lb[v].is_finite()
        && solver.ub[v].is_finite()
        && (solver.ub[v] - solver.lb[v]).abs() <= FIXED_BOUND_TOL
    {
        solver.set_var_status(v, VarStatus::FIXED);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::lp) enum PrimalDevexOutcome {
    Optimal,
    NeedDualCleanup,
    IterationLimit,
    TimeLimit,
    Fallback,
}

impl DualSimplexSolver {
    pub(in crate::lp) fn run_primal_devex_phase_ii(
        &mut self,
        max_primal_iters: u64,
        allow_perturb: bool,
    ) -> PrimalDevexOutcome {
        let n = self.model.num_cols();
        let total = self.model.num_total();
        let refactor_freq = self.refactor_freq();
        let work_opt = self.sift.active.then_some(self.sift.work_cols.as_slice());
        self.sift
            .devex
            .ensure_initialized(total, &self.var_status, work_opt, n);

        let mut backup = PrimalBoundsBackup::new();
        let mut primal_iters = 0u64;
        let mut primal_stall = 0u64;

        let outcome = loop {
            if self.iters >= self.config.max_iters {
                break PrimalDevexOutcome::IterationLimit;
            }
            if primal_iters >= max_primal_iters {
                break PrimalDevexOutcome::Fallback;
            }
            if (primal_iters.is_multiple_of(128)
                && (self.budget.is_time_exceeded() || self.is_cancelled()))
                || crate::work::stop_reached()
            {
                break PrimalDevexOutcome::TimeLimit;
            }

            if let Some(done) = self.primal_devex_iter(
                allow_perturb,
                refactor_freq,
                &mut backup,
                &mut primal_iters,
                &mut primal_stall,
            ) {
                break done;
            }
        };

        if backup.perturbed {
            backup.restore(self);
            self.recompute_primal();
        }
        outcome
    }

    fn primal_devex_iter(
        &mut self,
        allow_perturb: bool,
        refactor_freq: usize,
        backup: &mut PrimalBoundsBackup,
        primal_iters: &mut u64,
        primal_stall: &mut u64,
    ) -> Option<PrimalDevexOutcome> {
        self.sample_counter = self.sample_counter.wrapping_add(1);
        let mut t_ppiv = self.sample_counter.is_multiple_of(64).then(Timer::start);
        let entering = self.primal_devex_select_entering();
        if let Some(ref mut t) = t_ppiv {
            self.solve_telemetry.pricing_time_s += t.lap_s() * 64.0;
        }

        let Some((q, enter_dir)) = entering else {
            return self.primal_verify_optimal(backup, refactor_freq);
        };

        self.ftran_var_col(q);
        if let Some(ref mut t) = t_ppiv {
            self.solve_telemetry.ftran_time_s += t.lap_s() * 64.0;
        }

        let exact_gamma_q = self.sift.devex.exact_col_weight(
            q,
            &self.basic_vars,
            &self.alpha_q.indices,
            &self.alpha_q.values,
        );
        self.sift.devex.record_drift(q, exact_gamma_q);

        let mut ratio = self.primal_harris_ratio_test(q, enter_dir);
        if let PrimalRatioOutcome::Pivot { theta, .. } = ratio
            && theta <= 1e-12
            && allow_perturb
            && !backup.perturbed
            && *primal_stall + 1 >= PRIMAL_STALL_PERTURB_THRESHOLD
        {
            backup.activate(self);
            *primal_stall = 0;
            ratio = self.primal_harris_ratio_test(q, enter_dir);
        }
        if let Some(ref mut t) = t_ppiv {
            self.solve_telemetry.ratio_test_time_s += t.lap_s() * 64.0;
        }

        match ratio {
            PrimalRatioOutcome::Unbounded => Some(PrimalDevexOutcome::Fallback),
            PrimalRatioOutcome::BoundFlip { max_theta } => {
                self.primal_apply_bound_flip(q, enter_dir, max_theta);
                if let Some(ref mut t) = t_ppiv {
                    self.solve_telemetry.pivot_update_time_s += t.lap_s() * 64.0;
                }
                self.iters += 1;
                *primal_iters += 1;
                *primal_stall = 0;
                crate::work::add((self.alpha_q.len() + 1) as u64);
                None
            }
            PrimalRatioOutcome::Pivot {
                row_p,
                pivot_ftran,
                theta,
                leaving_sign,
            } => {
                let step = PrimalPivotStep {
                    entering_q: q,
                    enter_dir,
                    row_p,
                    pivot_ftran,
                    theta,
                    leaving_sign,
                    exact_gamma_q,
                    refactor_freq,
                };
                self.primal_handle_pivot(step, backup, primal_iters, primal_stall, &mut t_ppiv)
            }
        }
    }

    fn primal_handle_pivot(
        &mut self,
        step: PrimalPivotStep,
        backup: &PrimalBoundsBackup,
        primal_iters: &mut u64,
        primal_stall: &mut u64,
        t_ppiv: &mut Option<Timer>,
    ) -> Option<PrimalDevexOutcome> {
        let m = self.model.num_rows();
        let n = self.model.num_cols();
        let total = self.model.num_total();
        if step.theta <= 1e-12 {
            self.solve_telemetry.degenerate_pivots += 1;
            *primal_stall += 1;
            let max_stall = if backup.perturbed {
                m.clamp(256, 1_024) as u64
            } else {
                128
            };
            if *primal_stall >= max_stall {
                return Some(PrimalDevexOutcome::Fallback);
            }
        } else {
            *primal_stall = 0;
        }
        if step.pivot_ftran.abs() <= PIVOT_TOL {
            if self.factor.num_etas() > 0 {
                self.refactorize_and_recompute(false, RefactorCause::Numerical);
                return None;
            }
            return Some(PrimalDevexOutcome::Fallback);
        }
        if !self.primal_execute_pivot(step, backup, t_ppiv) {
            if self.factor.num_etas() > 0 {
                self.refactorize_and_recompute(false, RefactorCause::Numerical);
                return None;
            }
            return Some(PrimalDevexOutcome::Fallback);
        }
        self.iters += 1;
        *primal_iters += 1;
        self.sift.devex.pivots_since_reset = self.sift.devex.pivots_since_reset.saturating_add(1);
        if self.sift.devex.needs_reset(m) {
            let w_opt = self.sift.active.then_some(self.sift.work_cols.as_slice());
            self.sift.devex.reset(total, &self.var_status, w_opt, n);
        }
        None
    }

    fn primal_devex_select_entering(&self) -> Option<(usize, f64)> {
        let d_tol = self.dual_tol();
        let n = self.model.num_cols();
        let total = self.model.num_total();
        let weights = &self.sift.devex.weights;
        let rc = &self.reduced_costs;
        let st = &self.var_status;

        let mut best: Option<(usize, f64, f64)> = None;
        let mut consider = |v: usize| {
            let d = rc[v];
            let (dir, viol) = match st[v].kind() {
                VarStatusKind::AtLower if d < -d_tol => (1.0, -d),
                VarStatusKind::AtUpper if d > d_tol => (-1.0, d),
                VarStatusKind::Zero if d.abs() > d_tol => {
                    if d < 0.0 {
                        (1.0, -d)
                    } else {
                        (-1.0, d)
                    }
                }
                _ => return,
            };
            let w = weights[v].max(DEVEX_MIN_WEIGHT);
            let score = (viol * viol) / w;
            if best.is_none_or(|(bv, _, bs)| score > bs || (score.total_cmp(&bs).is_eq() && v < bv))
            {
                best = Some((v, dir, score));
            }
        };

        if self.sift.active {
            for &v in &self.sift.work_cols {
                consider(v);
            }
            for v in n..total {
                consider(v);
            }
        } else {
            for v in 0..total {
                consider(v);
            }
        }
        best.map(|(v, dir, _)| (v, dir))
    }

    fn primal_verify_optimal(
        &mut self,
        backup: &mut PrimalBoundsBackup,
        refactor_freq: usize,
    ) -> Option<PrimalDevexOutcome> {
        let d_tol = self.dual_tol();
        if self.factor.num_etas() > 0 {
            let clean_ok = !self.factor.needs_refactor(refactor_freq)
                && self.max_primal_row_residual() <= MAX_CLEAN_PRIMAL_RESIDUAL;
            if !clean_ok {
                self.refactorize_and_recompute(false, RefactorCause::Certificate);
                if self.max_dual_infeas() > d_tol * 10.0 {
                    return None;
                }
            }
        }
        if backup.perturbed {
            backup.restore(self);
            self.recompute_primal();
            if self.max_dual_infeas() > d_tol * 10.0 {
                return Some(PrimalDevexOutcome::Fallback);
            }
            return if self.select_leaving_row(false).is_none() {
                Some(PrimalDevexOutcome::Optimal)
            } else {
                Some(PrimalDevexOutcome::NeedDualCleanup)
            };
        }
        self.rebuild_infeas_rows();
        if self.select_leaving_row(false).is_none() {
            Some(PrimalDevexOutcome::Optimal)
        } else {
            Some(PrimalDevexOutcome::NeedDualCleanup)
        }
    }

    fn primal_harris_ratio_test(&self, q: usize, enter_dir: f64) -> PrimalRatioOutcome {
        let p_tol = self.config.primal_tol;
        let max_theta = if self.lb[q].is_finite() && self.ub[q].is_finite() {
            (self.ub[q] - self.lb[q]).max(0.0)
        } else {
            f64::INFINITY
        };

        let mut harris_theta = f64::INFINITY;
        for (&i, &a_i) in self.alpha_q.indices.iter().zip(self.alpha_q.values.iter()) {
            let move_coeff = enter_dir * a_i;
            if move_coeff.abs() <= PIVOT_TOL {
                continue;
            }
            if move_coeff > 0.0 && self.basic_lb[i].is_finite() {
                let r = ((self.x_basic[i] - self.basic_lb[i]).max(0.0) + p_tol) / move_coeff;
                harris_theta = harris_theta.min(r);
            } else if move_coeff < 0.0 && self.basic_ub[i].is_finite() {
                let r = ((self.basic_ub[i] - self.x_basic[i]).max(0.0) + p_tol) / (-move_coeff);
                harris_theta = harris_theta.min(r);
            }
        }

        if max_theta.is_finite() && max_theta <= harris_theta {
            return PrimalRatioOutcome::BoundFlip { max_theta };
        }
        if !harris_theta.is_finite() {
            return PrimalRatioOutcome::Unbounded;
        }

        let mut best: Option<(usize, f64, f64, f64)> = None;
        for (&i, &a_i) in self.alpha_q.indices.iter().zip(self.alpha_q.values.iter()) {
            let move_coeff = enter_dir * a_i;
            if move_coeff.abs() <= PIVOT_TOL {
                continue;
            }
            let (theta, l_sign) = if move_coeff > 0.0 && self.basic_lb[i].is_finite() {
                (
                    ((self.x_basic[i] - self.basic_lb[i]).max(0.0)) / move_coeff,
                    -1.0,
                )
            } else if move_coeff < 0.0 && self.basic_ub[i].is_finite() {
                (
                    ((self.basic_ub[i] - self.x_basic[i]).max(0.0)) / (-move_coeff),
                    1.0,
                )
            } else {
                continue;
            };
            if theta <= harris_theta + 1e-12
                && best.is_none_or(|(bp, ba, _, _)| {
                    a_i.abs() > ba.abs() || (a_i.abs().total_cmp(&ba.abs()).is_eq() && i < bp)
                })
            {
                best = Some((i, a_i, theta, l_sign));
            }
        }

        match best {
            Some((row_p, pivot_ftran, theta, leaving_sign)) => PrimalRatioOutcome::Pivot {
                row_p,
                pivot_ftran,
                theta,
                leaving_sign,
            },
            None if max_theta.is_finite() => PrimalRatioOutcome::BoundFlip { max_theta },
            None => PrimalRatioOutcome::Unbounded,
        }
    }

    fn primal_apply_bound_flip(&mut self, q: usize, enter_dir: f64, max_theta: f64) {
        let delta_q = enter_dir * max_theta;
        for (&i, &a_i) in self.alpha_q.indices.iter().zip(self.alpha_q.values.iter()) {
            self.x_basic[i] -= a_i * delta_q;
        }
        self.set_var_status(
            q,
            if enter_dir > 0.0 {
                VarStatus::AT_UPPER
            } else {
                VarStatus::AT_LOWER
            },
        );
    }

    fn primal_execute_pivot(
        &mut self,
        step: PrimalPivotStep,
        backup: &PrimalBoundsBackup,
        t_ppiv: &mut Option<Timer>,
    ) -> bool {
        let PrimalPivotStep {
            entering_q: q,
            enter_dir,
            row_p: p,
            pivot_ftran,
            theta,
            leaving_sign,
            exact_gamma_q,
            refactor_freq,
        } = step;
        let m = self.model.num_rows();
        self.factor.btran_unit(p, &mut self.rho);
        if let Some(t) = t_ppiv.as_mut() {
            self.solve_telemetry.btran_time_s += t.lap_s() * 64.0;
        }
        self.compute_pivot_row();
        if let Some(t) = t_ppiv.as_mut() {
            self.solve_telemetry.pricing_time_s += t.lap_s() * 64.0;
        }

        let alpha_pq = self.row_alpha_vals[q];
        let piv_mag = pivot_ftran.abs().max(alpha_pq.abs());
        let piv_tol = (1e-4 * 1.0_f64.max(piv_mag)).min(1e-2 * piv_mag);
        if (pivot_ftran - alpha_pq).abs() > piv_tol {
            return false;
        }

        let xq_old = self.nonbasic_val(q);
        let delta_xq = enter_dir * theta;
        for (&i, &a_i) in self.alpha_q.indices.iter().zip(self.alpha_q.values.iter()) {
            if i != p {
                self.x_basic[i] -= a_i * delta_xq;
            }
        }
        self.x_basic[p] = xq_old + delta_xq;

        let v_p = self.basic_vars[p];
        let inv_piv = 1.0 / pivot_ftran;
        let lambda = self.reduced_costs[q] * inv_piv;
        let devex_scale = exact_gamma_q * inv_piv * inv_piv;

        let weights = &mut self.sift.devex.weights;
        for &j in &self.row_alpha_idx {
            let a_pj = self.row_alpha_vals[j];
            self.reduced_costs[j] -= lambda * a_pj;
            let cand_w = (a_pj * a_pj) * devex_scale;
            if cand_w > weights[j] {
                weights[j] = cand_w.min(DEVEX_MAX_WEIGHT);
            }
        }
        if lambda != 0.0 {
            for (&r, &v) in self.rho.indices.iter().zip(self.rho.values.iter()) {
                self.dual_y[r] += lambda * v;
            }
        }
        self.reduced_costs[q] = 0.0;
        self.reduced_costs[v_p] = -lambda;
        weights[v_p] = devex_scale.clamp(DEVEX_MIN_WEIGHT, DEVEX_MAX_WEIGHT);

        self.basic_vars[p] = q;
        self.basic_lb[p] = self.lb[q];
        self.basic_ub[p] = self.ub[q];
        self.set_var_status(q, VarStatus::basic(p));
        let vp_status = if (self.ub[v_p] - self.lb[v_p]).abs() <= FIXED_BOUND_TOL {
            VarStatus::FIXED
        } else if leaving_sign < 0.0 {
            VarStatus::AT_LOWER
        } else {
            VarStatus::AT_UPPER
        };
        self.set_var_status(v_p, vp_status);
        if theta <= 1e-12 {
            backup.widen_basic_row(self, p);
        }

        crate::work::add(
            ((m / 4) + self.rho.len() + self.row_alpha_idx.len() + self.alpha_q.len() + 1) as u64,
        );

        let ft_ok = self.factor.update_forrest_tomlin(p, pivot_ftran);
        if let Some(t) = t_ppiv.as_mut() {
            self.solve_telemetry.pivot_update_time_s += t.lap_s() * 64.0;
        }
        if !ft_ok || self.factor.needs_refactor(refactor_freq) {
            self.refactorize_and_recompute(
                false,
                if ft_ok {
                    RefactorCause::UpdateLimit
                } else {
                    RefactorCause::Numerical
                },
            );
        }
        true
    }
}
