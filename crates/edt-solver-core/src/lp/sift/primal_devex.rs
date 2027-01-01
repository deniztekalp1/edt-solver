use crate::budget::Timer;
use crate::lp::dual_simplex::{
    DualSimplexSolver, MAX_CLEAN_PRIMAL_RESIDUAL, PIVOT_TOL, PhaseResult, RefactorCause,
};
use crate::lp::{VarStatus, VarStatusKind};

use super::{DEVEX_MAX_WEIGHT, DEVEX_MIN_WEIGHT, FIXED_BOUND_TOL};

const PRIMAL_STALL_PERTURB_THRESHOLD: u64 = 32;
const PRIMAL_PERTURB_BASE: f64 = 1e-6;

pub(in crate::lp) enum PrimalRatioOutcome {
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
        self.orig_lb.clone_from(&solver.bc.lb);
        self.orig_ub.clone_from(&solver.bc.ub);
        let m = solver.model.num_rows();
        for p in 0..m {
            let v = solver.basis.basic_vars[p];
            if solver.bc.lb[v].is_finite() {
                solver.bc.lb[v] -= PRIMAL_PERTURB_BASE * (0.25 + solver.next_rand_unit());
                solver.basis.basic_lb[p] = solver.bc.lb[v];
            }
            if solver.bc.ub[v].is_finite() {
                solver.bc.ub[v] += PRIMAL_PERTURB_BASE * (0.25 + solver.next_rand_unit());
                solver.basis.basic_ub[p] = solver.bc.ub[v];
            }
        }
        self.perturbed = true;
    }

    fn widen_basic_row(&self, solver: &mut DualSimplexSolver, p: usize) {
        if !self.perturbed {
            return;
        }
        let v = solver.basis.basic_vars[p];
        if solver.bc.lb[v].is_finite() && (solver.basis.x_basic[p] - solver.bc.lb[v]).abs() <= 1e-9
        {
            solver.bc.lb[v] -= PRIMAL_PERTURB_BASE * (0.25 + solver.next_rand_unit());
            solver.basis.basic_lb[p] = solver.bc.lb[v];
        }
        if solver.bc.ub[v].is_finite() && (solver.bc.ub[v] - solver.basis.x_basic[p]).abs() <= 1e-9
        {
            solver.bc.ub[v] += PRIMAL_PERTURB_BASE * (0.25 + solver.next_rand_unit());
            solver.basis.basic_ub[p] = solver.bc.ub[v];
        }
    }

    fn restore(&mut self, solver: &mut DualSimplexSolver) {
        if !self.perturbed {
            return;
        }
        solver.bc.lb = std::mem::take(&mut self.orig_lb);
        solver.bc.ub = std::mem::take(&mut self.orig_ub);
        for idx in 0..solver.active_var_count() {
            let v = solver.active_var_at(idx);
            restore_fixed_if_equal(solver, v);
        }
        solver.sync_basic_bounds();
        self.perturbed = false;
    }
}

#[inline]
fn restore_fixed_if_equal(solver: &mut DualSimplexSolver, v: usize) {
    if !solver.basis.var_status[v].is_basic()
        && solver.bc.lb[v].is_finite()
        && solver.bc.ub[v].is_finite()
        && (solver.bc.ub[v] - solver.bc.lb[v]).abs() <= FIXED_BOUND_TOL
    {
        solver.set_var_status(v, VarStatus::FIXED);
    }
}

#[inline]
fn primal_entering_viol(st: VarStatus, d: f64, d_tol: f64) -> Option<(f64, f64)> {
    match st.kind() {
        VarStatusKind::AtLower if d < -d_tol => Some((1.0, -d)),
        VarStatusKind::AtUpper if d > d_tol => Some((-1.0, d)),
        VarStatusKind::Zero if d.abs() > d_tol => Some((if d < 0.0 { 1.0 } else { -1.0 }, d.abs())),
        VarStatusKind::Basic(_)
        | VarStatusKind::AtLower
        | VarStatusKind::AtUpper
        | VarStatusKind::Fixed
        | VarStatusKind::Zero => None,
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
            .ensure_initialized(total, &self.basis.var_status, work_opt, n);

        let mut backup = PrimalBoundsBackup::new();
        let mut primal_iters = 0u64;
        let mut primal_stall = 0u64;

        let outcome = loop {
            if self.meta.iters >= self.meta.config.max_iters {
                break PrimalDevexOutcome::IterationLimit;
            }
            if primal_iters >= max_primal_iters {
                break PrimalDevexOutcome::Fallback;
            }
            if (primal_iters.is_multiple_of(128)
                && (self.meta.budget.is_time_exceeded() || self.is_cancelled()))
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
        self.meta.sample_counter = self.meta.sample_counter.wrapping_add(1);
        let mut t_ppiv = self
            .meta
            .sample_counter
            .is_multiple_of(64)
            .then(Timer::start);
        let entering = self.primal_devex_select_entering();
        if let Some(ref mut t) = t_ppiv {
            self.meta.solve_telemetry.pricing_time_s += t.lap_s() * 64.0;
        }

        let Some((q, enter_dir)) = entering else {
            return self.primal_verify_optimal(backup, refactor_freq);
        };

        self.ftran_var_col(q);
        if let Some(ref mut t) = t_ppiv {
            self.meta.solve_telemetry.ftran_time_s += t.lap_s() * 64.0;
        }

        let exact_gamma_q = self.sift.devex.exact_col_weight(
            q,
            &self.basis.basic_vars,
            &self.ftran.alpha_q.indices,
            &self.ftran.alpha_q.values,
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
            self.meta.solve_telemetry.ratio_test_time_s += t.lap_s() * 64.0;
        }

        match ratio {
            PrimalRatioOutcome::Unbounded => Some(PrimalDevexOutcome::Fallback),
            PrimalRatioOutcome::BoundFlip { max_theta } => {
                self.primal_apply_bound_flip(q, enter_dir, max_theta);
                if let Some(ref mut t) = t_ppiv {
                    self.meta.solve_telemetry.pivot_update_time_s += t.lap_s() * 64.0;
                }
                self.meta.iters += 1;
                *primal_iters += 1;
                *primal_stall = 0;
                crate::work::add((self.ftran.alpha_q.len() + 1) as u64);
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
            self.meta.solve_telemetry.degenerate_pivots += 1;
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
        self.meta.iters += 1;
        *primal_iters += 1;
        self.sift.devex.pivots_since_reset = self.sift.devex.pivots_since_reset.saturating_add(1);
        if self.sift.devex.needs_reset(m) {
            let w_opt = self.sift.active.then_some(self.sift.work_cols.as_slice());
            self.sift
                .devex
                .reset(total, &self.basis.var_status, w_opt, n);
        }
        None
    }

    fn primal_devex_select_entering(&self) -> Option<(usize, f64)> {
        let d_tol = self.dual_tol();
        let weights = &self.sift.devex.weights;
        let rc = &self.basis.reduced_costs;
        let st = &self.basis.var_status;

        let mut best: Option<(usize, f64, f64)> = None;
        for idx in 0..self.active_var_count() {
            let v = self.active_var_at(idx);
            let Some((dir, viol)) = primal_entering_viol(st[v], rc[v], d_tol) else {
                continue;
            };
            let score = (viol * viol) / weights[v].max(DEVEX_MIN_WEIGHT);
            if best.is_none_or(|(bv, _, bs)| score > bs || (score.total_cmp(&bs).is_eq() && v < bv))
            {
                best = Some((v, dir, score));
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

    pub(in crate::lp) fn primal_harris_ratio_test(
        &self,
        q: usize,
        enter_dir: f64,
    ) -> PrimalRatioOutcome {
        let p_tol = self.meta.config.primal_tol;
        let max_theta = if self.bc.lb[q].is_finite() && self.bc.ub[q].is_finite() {
            (self.bc.ub[q] - self.bc.lb[q]).max(0.0)
        } else {
            f64::INFINITY
        };

        let mut harris_theta = f64::INFINITY;
        for (&i, &a_i) in self
            .ftran
            .alpha_q
            .indices
            .iter()
            .zip(self.ftran.alpha_q.values.iter())
        {
            let move_coeff = enter_dir * a_i;
            if move_coeff.abs() <= PIVOT_TOL {
                continue;
            }
            if move_coeff > 0.0 && self.basis.basic_lb[i].is_finite() {
                let r = ((self.basis.x_basic[i] - self.basis.basic_lb[i]).max(0.0) + p_tol)
                    / move_coeff;
                harris_theta = harris_theta.min(r);
            } else if move_coeff < 0.0 && self.basis.basic_ub[i].is_finite() {
                let r = ((self.basis.basic_ub[i] - self.basis.x_basic[i]).max(0.0) + p_tol)
                    / (-move_coeff);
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
        for (&i, &a_i) in self
            .ftran
            .alpha_q
            .indices
            .iter()
            .zip(self.ftran.alpha_q.values.iter())
        {
            let move_coeff = enter_dir * a_i;
            if move_coeff.abs() <= PIVOT_TOL {
                continue;
            }
            let (theta, l_sign) = if move_coeff > 0.0 && self.basis.basic_lb[i].is_finite() {
                (
                    ((self.basis.x_basic[i] - self.basis.basic_lb[i]).max(0.0)) / move_coeff,
                    -1.0,
                )
            } else if move_coeff < 0.0 && self.basis.basic_ub[i].is_finite() {
                (
                    ((self.basis.basic_ub[i] - self.basis.x_basic[i]).max(0.0)) / (-move_coeff),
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

    pub(in crate::lp) fn primal_apply_bound_flip(
        &mut self,
        q: usize,
        enter_dir: f64,
        max_theta: f64,
    ) {
        let delta_q = enter_dir * max_theta;
        for (&i, &a_i) in self
            .ftran
            .alpha_q
            .indices
            .iter()
            .zip(self.ftran.alpha_q.values.iter())
        {
            self.basis.x_basic[i] -= a_i * delta_q;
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

    fn commit_primal_basis_and_ft(
        &mut self,
        step: PrimalPivotStep,
        v_p: usize,
        backup: Option<&PrimalBoundsBackup>,
        t_ppiv: &mut Option<Timer>,
    ) {
        let (p, q) = (step.row_p, step.entering_q);
        self.basis.basic_vars[p] = q;
        self.basis.basic_lb[p] = self.bc.lb[q];
        self.basis.basic_ub[p] = self.bc.ub[q];
        self.set_var_status(q, VarStatus::basic(p));
        let vp_status = if (self.bc.ub[v_p] - self.bc.lb[v_p]).abs() <= FIXED_BOUND_TOL {
            VarStatus::FIXED
        } else if step.leaving_sign < 0.0 {
            VarStatus::AT_LOWER
        } else {
            VarStatus::AT_UPPER
        };
        self.set_var_status(v_p, vp_status);
        if step.theta <= 1e-12
            && let Some(b) = backup
        {
            b.widen_basic_row(self, p);
        }
        crate::work::add(
            ((self.model.num_rows() / 4)
                + self.ftran.rho.len()
                + self.pricing.row_alpha_idx.len()
                + self.ftran.alpha_q.len()
                + 1) as u64,
        );
        let ft_ok = self.factor.update_forrest_tomlin(p, step.pivot_ftran);
        if let Some(t) = t_ppiv.as_mut() {
            self.meta.solve_telemetry.pivot_update_time_s += t.lap_s() * 64.0;
        }
        if !ft_ok || self.factor.needs_refactor(step.refactor_freq) {
            let cause = if ft_ok {
                RefactorCause::UpdateLimit
            } else {
                RefactorCause::Numerical
            };
            self.refactorize_and_recompute(false, cause);
        }
    }

    fn primal_btran_and_update_x(
        &mut self,
        p: usize,
        q: usize,
        enter_dir: f64,
        theta: f64,
        check_piv: Option<f64>,
        t_ppiv: &mut Option<Timer>,
    ) -> bool {
        self.factor.btran_unit(p, &mut self.ftran.rho);
        if let Some(t) = t_ppiv.as_mut() {
            self.meta.solve_telemetry.btran_time_s += t.lap_s() * 64.0;
        }
        self.compute_pivot_row();
        if let Some(t) = t_ppiv.as_mut() {
            self.meta.solve_telemetry.pricing_time_s += t.lap_s() * 64.0;
        }
        if let Some(pivot_ftran) = check_piv {
            let alpha_pq = self.pricing.row_alpha_vals[q];
            let piv_mag = pivot_ftran.abs().max(alpha_pq.abs());
            let piv_tol = (1e-4 * 1.0_f64.max(piv_mag)).min(1e-2 * piv_mag);
            if (pivot_ftran - alpha_pq).abs() > piv_tol {
                return false;
            }
        }
        let xq_old = self.nonbasic_val(q);
        let delta_xq = enter_dir * theta;
        for (&i, &a_i) in self
            .ftran
            .alpha_q
            .indices
            .iter()
            .zip(self.ftran.alpha_q.values.iter())
        {
            if i != p {
                self.basis.x_basic[i] -= a_i * delta_xq;
            }
        }
        self.basis.x_basic[p] = xq_old + delta_xq;
        true
    }

    fn primal_execute_pivot(
        &mut self,
        step: PrimalPivotStep,
        backup: &PrimalBoundsBackup,
        t_ppiv: &mut Option<Timer>,
    ) -> bool {
        let (q, enter_dir, p, pivot_ftran, theta, exact_gamma_q) = (
            step.entering_q,
            step.enter_dir,
            step.row_p,
            step.pivot_ftran,
            step.theta,
            step.exact_gamma_q,
        );
        if !self.primal_btran_and_update_x(p, q, enter_dir, theta, Some(pivot_ftran), t_ppiv) {
            return false;
        }
        let v_p = self.basis.basic_vars[p];
        let inv_piv = 1.0 / pivot_ftran;
        let lambda = self.basis.reduced_costs[q] * inv_piv;
        let devex_scale = exact_gamma_q * inv_piv * inv_piv;
        let weights = &mut self.sift.devex.weights;
        for &j in &self.pricing.row_alpha_idx {
            let a_pj = self.pricing.row_alpha_vals[j];
            self.basis.reduced_costs[j] -= lambda * a_pj;
            let cand_w = (a_pj * a_pj) * devex_scale;
            if cand_w > weights[j] {
                weights[j] = cand_w.min(DEVEX_MAX_WEIGHT);
            }
        }
        if lambda != 0.0 {
            for (&r, &v) in self.ftran.rho.indices.iter().zip(&self.ftran.rho.values) {
                self.basis.dual_y[r] += lambda * v;
            }
        }
        self.basis.reduced_costs[q] = 0.0;
        self.basis.reduced_costs[v_p] = -lambda;
        weights[v_p] = devex_scale.clamp(DEVEX_MIN_WEIGHT, DEVEX_MAX_WEIGHT);

        self.commit_primal_basis_and_ft(step, v_p, Some(backup), t_ppiv);
        true
    }

    fn select_primal_cleanup_entering(&self, d_tol: f64) -> Option<(usize, f64)> {
        let mut best_q: Option<(usize, f64, f64)> = None;
        for v in 0..self.model.num_total() {
            if let Some((dir, viol)) =
                primal_entering_viol(self.basis.var_status[v], self.basis.reduced_costs[v], d_tol)
                && best_q.is_none_or(|(_, _, bv)| viol > bv)
            {
                best_q = Some((v, dir, viol));
            }
        }
        best_q.map(|(v, dir, _)| (v, dir))
    }

    fn verify_primal_cleanup_opt(
        &mut self,
        d_tol: f64,
        refactor_freq: usize,
    ) -> Option<PhaseResult> {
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
        self.rebuild_infeas_rows();
        if self.select_leaving_row(false).is_some() {
            Some(PhaseResult::NumericalError)
        } else {
            Some(PhaseResult::Optimal)
        }
    }

    fn execute_primal_cleanup_pivot(&mut self, piv: PrimalPivotStep, t_ppiv: &mut Option<Timer>) {
        let (q, p) = (piv.entering_q, piv.row_p);
        let _ = self.primal_btran_and_update_x(p, q, piv.enter_dir, piv.theta, None, t_ppiv);
        let v_p = self.basis.basic_vars[p];
        let lambda = self.basis.reduced_costs[q] / piv.pivot_ftran;
        if lambda != 0.0 {
            for &j in &self.pricing.row_alpha_idx {
                self.basis.reduced_costs[j] -= lambda * self.pricing.row_alpha_vals[j];
            }
            for (&r, &v) in self.ftran.rho.indices.iter().zip(&self.ftran.rho.values) {
                self.basis.dual_y[r] += lambda * v;
            }
        }
        self.basis.reduced_costs[q] = 0.0;
        self.basis.reduced_costs[v_p] = -lambda;
        self.commit_primal_basis_and_ft(piv, v_p, None, t_ppiv);
    }

    /// Revised Primal Simplex Phase II cleanup starting from a primal-feasible basis
    /// right after unperturbing Dual Simplex.
    pub(in crate::lp) fn run_primal_phase_ii_cleanup(&mut self) -> PhaseResult {
        const MAX_PRIMAL_ITERS: u64 = 512;
        const MAX_PRIMAL_STALL: u64 = 48;
        let refactor_freq = self.refactor_freq();
        let (mut primal_iters, mut primal_stall) = (0u64, 0u64);

        loop {
            if self.meta.iters >= self.meta.config.max_iters || primal_iters >= MAX_PRIMAL_ITERS {
                return PhaseResult::NumericalError;
            }
            if (primal_iters.is_multiple_of(128)
                && (self.meta.budget.is_time_exceeded() || self.is_cancelled()))
                || crate::work::stop_reached()
            {
                return PhaseResult::TimeLimit;
            }

            self.meta.sample_counter = self.meta.sample_counter.wrapping_add(1);
            let mut t_ppiv = self
                .meta
                .sample_counter
                .is_multiple_of(64)
                .then(Timer::start);
            let d_tol = self.dual_tol();
            let entering = self.select_primal_cleanup_entering(d_tol);
            if let Some(t) = t_ppiv.as_mut() {
                self.meta.solve_telemetry.pricing_time_s += t.lap_s() * 64.0;
            }
            let Some((q, enter_dir)) = entering else {
                if let Some(done) = self.verify_primal_cleanup_opt(d_tol, refactor_freq) {
                    return done;
                }
                continue;
            };

            self.ftran_var_col(q);
            if let Some(t) = t_ppiv.as_mut() {
                self.meta.solve_telemetry.ftran_time_s += t.lap_s() * 64.0;
            }
            let ratio = self.primal_harris_ratio_test(q, enter_dir);
            if let Some(t) = t_ppiv.as_mut() {
                self.meta.solve_telemetry.ratio_test_time_s += t.lap_s() * 64.0;
            }

            match ratio {
                PrimalRatioOutcome::Unbounded => return PhaseResult::NumericalError,
                PrimalRatioOutcome::BoundFlip { max_theta } => {
                    self.primal_apply_bound_flip(q, enter_dir, max_theta);
                    if let Some(t) = t_ppiv.as_mut() {
                        self.meta.solve_telemetry.pivot_update_time_s += t.lap_s() * 64.0;
                    }
                    self.meta.iters += 1;
                    primal_iters += 1;
                    primal_stall = 0;
                }
                PrimalRatioOutcome::Pivot {
                    row_p,
                    pivot_ftran,
                    theta,
                    leaving_sign,
                } => {
                    if theta <= 1e-12 {
                        self.meta.solve_telemetry.degenerate_pivots += 1;
                        primal_stall += 1;
                        if primal_stall >= MAX_PRIMAL_STALL {
                            return PhaseResult::NumericalError;
                        }
                    } else {
                        primal_stall = 0;
                    }
                    if pivot_ftran.abs() <= PIVOT_TOL {
                        if self.factor.num_etas() > 0 {
                            self.refactorize_and_recompute(false, RefactorCause::Numerical);
                            continue;
                        }
                        return PhaseResult::NumericalError;
                    }
                    self.execute_primal_cleanup_pivot(
                        PrimalPivotStep {
                            entering_q: q,
                            enter_dir,
                            row_p,
                            pivot_ftran,
                            theta,
                            leaving_sign,
                            exact_gamma_q: 0.0,
                            refactor_freq,
                        },
                        &mut t_ppiv,
                    );
                    self.meta.iters += 1;
                    primal_iters += 1;
                }
            }
        }
    }
}
