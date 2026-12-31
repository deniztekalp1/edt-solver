use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::budget::Budget;
use crate::lp::LpProblem;
use crate::lp::barrier_std::{BarrierPoint, StdFormLp};
use crate::lp::barrier_step::{
    BarrierIterates, BarrierStep, max_step_lengths, max_step_lengths_sum, mehrotra_starting_point,
    project_comp_delta, trial_mu,
};
use crate::lp::cholesky::{
    CholeskyError, DEFAULT_MAX_FACTOR_NNZ, NormalEqView, SparseCholesky, SymbolicCost,
};
use crate::lp::model::ScaledLpModel;

const STEP_FRAC: f64 = 0.9995;
const MIN_VAR_FLOOR: f64 = 1e-16;
const THETA_MIN: f64 = 1e-13;
const THETA_MAX: f64 = 1e12;
const DIVERGE_LIMIT: f64 = 1e15;

/// Estimates symbolic normal-equation Cholesky fill, flop count, and dense-tail size
/// deterministically before allocating numeric factor buffers.
#[must_use]
pub fn estimate_normal_eq_cost(
    lp: &LpProblem,
    use_scaling: bool,
    max_factor_nnz: usize,
) -> Option<SymbolicCost> {
    let model = ScaledLpModel::from_lp_with_scaling(lp, use_scaling);
    let std_lp = StdFormLp::from_scaled(&model)?;
    SparseCholesky::estimate_normal_eq_cost(
        std_lp.m,
        &std_lp.col_starts,
        &std_lp.col_rows,
        max_factor_nnz,
    )
    .ok()
}

#[derive(Debug, Clone)]
pub struct BarrierConfig {
    pub max_iters: u32,
    pub tol: f64,
    pub max_factor_nnz: usize,
    pub use_scaling: bool,
    pub budget: Budget,
    pub cancel_flag: Option<Arc<AtomicBool>>,
}

impl Default for BarrierConfig {
    fn default() -> Self {
        Self {
            max_iters: 80,
            tol: 1e-8,
            max_factor_nnz: DEFAULT_MAX_FACTOR_NNZ,
            use_scaling: true,
            budget: Budget::unbounded(),
            cancel_flag: None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CentralBarrierConfig {
    pub max_iters: u32,
    pub tol: f64,
    pub max_factor_nnz: usize,
    pub max_factor_flops: u64,
    pub max_dense_cols: usize,
    pub max_gondzio: usize,
    pub use_scaling: bool,
    pub budget: Budget,
}

impl Default for CentralBarrierConfig {
    fn default() -> Self {
        Self {
            max_iters: 20,
            tol: 1e-3,
            max_factor_nnz: 2_500_000,
            max_factor_flops: 250_000_000,
            max_dense_cols: 64,
            max_gondzio: 1,
            use_scaling: true,
            budget: Budget::unbounded(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BarrierStatus {
    Optimal,
    IterationLimit,
    TimeLimit,
    FactorTooLarge,
    NumericalError,
}

#[derive(Debug, Clone)]
pub struct BarrierOutput {
    pub status: BarrierStatus,
    pub point: Option<BarrierPoint>,
    pub iters: u32,
    pub primal_rel_err: f64,
    pub dual_rel_err: f64,
    pub gap_rel_err: f64,
}

struct Residuals {
    r_p: Vec<f64>,
    r_u: Vec<f64>,
    r_d: Vec<f64>,
    p_rel: f64,
    d_rel: f64,
    gap_rel: f64,
    mu: f64,
}

#[derive(Clone, Copy)]
enum KktTarget {
    Affine,
    Combined,
    Gondzio,
}

struct BarrierEngine<'a> {
    std_lp: &'a StdFormLp,
    chol: SparseCholesky,
    st: BarrierIterates,
    res: Residuals,
    theta: Vec<f64>,
    zero_m: Vec<f64>,
    zero_n: Vec<f64>,
    q_buf: Vec<f64>,
    rhs_m: Vec<f64>,
    at_dy: Vec<f64>,
    r_xz: Vec<f64>,
    r_sw: Vec<f64>,
    aff: BarrierStep,
    dir: BarrierStep,
    corr: BarrierStep,
    reg_d: f64,
}

impl<'a> BarrierEngine<'a> {
    fn init(std_lp: &'a StdFormLp, max_factor_nnz: usize) -> Result<Self, BarrierStatus> {
        let mut chol = match SparseCholesky::symbolic_normal_eq(
            std_lp.m,
            &std_lp.col_starts,
            &std_lp.col_rows,
            &std_lp.col_vals,
            max_factor_nnz,
        ) {
            Ok(c) => c,
            Err(CholeskyError::FactorTooLarge) => return Err(BarrierStatus::FactorTooLarge),
            Err(_) => return Err(BarrierStatus::NumericalError),
        };
        let Some(st) = mehrotra_starting_point(std_lp, &mut chol) else {
            return Err(BarrierStatus::NumericalError);
        };
        let (m, n) = (std_lp.m, std_lp.n);
        Ok(Self {
            std_lp,
            chol,
            st,
            res: Residuals {
                r_p: vec![0.0; m],
                r_u: vec![0.0; n],
                r_d: vec![0.0; n],
                p_rel: f64::INFINITY,
                d_rel: f64::INFINITY,
                gap_rel: f64::INFINITY,
                mu: f64::INFINITY,
            },
            theta: vec![1.0; n],
            zero_m: vec![0.0; m],
            zero_n: vec![0.0; n],
            q_buf: vec![0.0; n],
            rhs_m: vec![0.0; m],
            at_dy: vec![0.0; n],
            r_xz: vec![0.0; n],
            r_sw: vec![0.0; n],
            aff: BarrierStep::zeros(m, n),
            dir: BarrierStep::zeros(m, n),
            corr: BarrierStep::zeros(m, n),
            reg_d: 1e-12,
        })
    }

    fn compute_residuals(&mut self) {
        self.std_lp.matvec_a(&self.st.x, &mut self.res.r_p);
        let mut p_inf = 0.0_f64;
        let mut b_inf = 0.0_f64;
        for i in 0..self.std_lp.m {
            self.res.r_p[i] = self.std_lp.rhs[i] - self.res.r_p[i];
            p_inf = p_inf.max(self.res.r_p[i].abs());
            b_inf = b_inf.max(self.std_lp.rhs[i].abs());
        }

        let mut u_inf = 0.0_f64;
        for j in 0..self.std_lp.n {
            if self.std_lp.has_upper[j] {
                let ru = self.std_lp.upper[j] - self.st.x[j] - self.st.s[j];
                self.res.r_u[j] = ru;
                p_inf = p_inf.max(ru.abs());
                u_inf = u_inf.max(self.std_lp.upper[j].abs());
            } else {
                self.res.r_u[j] = 0.0;
            }
        }

        self.std_lp.matvec_at(&self.st.y, &mut self.res.r_d);
        let mut d_inf = 0.0_f64;
        let mut c_inf = 0.0_f64;
        let mut p_obj = 0.0_f64;
        let mut d_obj = 0.0_f64;
        let mut comp = 0.0_f64;
        for j in 0..self.std_lp.n {
            let rd = self.std_lp.cost[j] - self.res.r_d[j] - self.st.z[j] + self.st.w[j];
            self.res.r_d[j] = rd;
            d_inf = d_inf.max(rd.abs());
            c_inf = c_inf.max(self.std_lp.cost[j].abs());
            p_obj += self.std_lp.cost[j] * self.st.x[j];
            comp += self.st.x[j] * self.st.z[j];
            if self.std_lp.has_upper[j] {
                d_obj -= self.std_lp.upper[j] * self.st.w[j];
                comp += self.st.s[j] * self.st.w[j];
            }
        }
        for i in 0..self.std_lp.m {
            d_obj += self.std_lp.rhs[i] * self.st.y[i];
        }

        let n_comp = (self.std_lp.n + self.std_lp.n_boxed).max(1) as f64;
        self.res.p_rel = p_inf / (1.0 + b_inf.max(u_inf));
        self.res.d_rel = d_inf / (1.0 + c_inf);
        self.res.gap_rel = (p_obj - d_obj).abs() / (1.0 + p_obj.abs() + d_obj.abs());
        self.res.mu = comp / n_comp;
    }

    fn factor_system(&mut self) -> bool {
        let reg_p = (self.res.mu * 1e-5).clamp(1e-13, 1e-10);
        for j in 0..self.std_lp.n {
            let mut inv_th = self.st.z[j] / self.st.x[j].max(MIN_VAR_FLOOR) + reg_p;
            if self.std_lp.has_upper[j] {
                inv_th += self.st.w[j] / self.st.s[j].max(MIN_VAR_FLOOR);
            }
            self.theta[j] = (1.0 / inv_th).clamp(THETA_MIN, THETA_MAX);
        }

        if self
            .chol
            .factor_normal_eq(&self.theta, &self.zero_m, self.reg_d)
            .is_ok()
        {
            if self.chol.regularized_pivots() > self.std_lp.m / 10 {
                self.reg_d = (self.reg_d * 4.0).min(1e-8);
            } else if self.chol.regularized_pivots() == 0 && self.reg_d > 1e-12 {
                self.reg_d = (self.reg_d * 0.5).max(1e-12);
            }
            return true;
        }
        self.reg_d = (self.reg_d * 100.0).clamp(1e-9, 1e-6);
        self.chol
            .factor_normal_eq(&self.theta, &self.zero_m, self.reg_d)
            .is_ok()
    }

    fn solve_kkt(&mut self, zero_pd: bool, target: KktTarget) {
        let (rp, ru, rd): (&[f64], &[f64], &[f64]) = if zero_pd {
            (&self.zero_m, &self.zero_n, &self.zero_n)
        } else {
            (&self.res.r_p, &self.res.r_u, &self.res.r_d)
        };

        for j in 0..self.std_lp.n {
            let mut qj = -rd[j] + self.r_xz[j] / self.st.x[j].max(MIN_VAR_FLOOR);
            if self.std_lp.has_upper[j] {
                qj -= (self.r_sw[j] - self.st.w[j] * ru[j]) / self.st.s[j].max(MIN_VAR_FLOOR);
            }
            self.q_buf[j] = self.theta[j] * qj;
        }
        self.std_lp.matvec_a(&self.q_buf, &mut self.rhs_m);
        for i in 0..self.std_lp.m {
            self.rhs_m[i] = rp[i] - self.rhs_m[i];
        }

        let view = NormalEqView {
            col_starts: &self.std_lp.col_starts,
            col_rows: &self.std_lp.col_rows,
            col_vals: &self.std_lp.col_vals,
            theta: &self.theta,
            diag_extra: &self.zero_m,
            reg_d: self.reg_d,
        };
        let out = match target {
            KktTarget::Affine => &mut self.aff,
            KktTarget::Combined => &mut self.dir,
            KktTarget::Gondzio => &mut self.corr,
        };
        self.chol.solve_normal_eq(&view, &self.rhs_m, &mut out.dy);
        self.std_lp.matvec_at(&out.dy, &mut self.at_dy);

        for j in 0..self.std_lp.n {
            let dxj = self.theta[j] * self.at_dy[j] + self.q_buf[j];
            out.dx[j] = dxj;
            out.dz[j] = (self.r_xz[j] - self.st.z[j] * dxj) / self.st.x[j].max(MIN_VAR_FLOOR);
            if self.std_lp.has_upper[j] {
                let dsj = ru[j] - dxj;
                out.ds[j] = dsj;
                out.dw[j] = (self.r_sw[j] - self.st.w[j] * dsj) / self.st.s[j].max(MIN_VAR_FLOOR);
            } else {
                out.ds[j] = 0.0;
                out.dw[j] = 0.0;
            }
        }
    }

    fn compute_mehrotra_step(&mut self, max_gondzio: usize) -> (f64, f64) {
        for j in 0..self.std_lp.n {
            self.r_xz[j] = -self.st.x[j] * self.st.z[j];
            self.r_sw[j] = if self.std_lp.has_upper[j] {
                -self.st.s[j] * self.st.w[j]
            } else {
                0.0
            };
        }
        self.solve_kkt(false, KktTarget::Affine);

        let (ap_aff, ad_aff) = max_step_lengths(self.std_lp, &self.st, &self.aff);
        let mu_aff = trial_mu(self.std_lp, &self.st, &self.aff, ap_aff, ad_aff);
        let sigma = if self.res.mu > 0.0 && mu_aff.is_finite() && mu_aff < self.res.mu {
            (mu_aff / self.res.mu).powi(3).clamp(1e-4, 0.999)
        } else {
            0.5
        };
        let target_mu = sigma * self.res.mu;

        for j in 0..self.std_lp.n {
            self.r_xz[j] =
                -self.st.x[j] * self.st.z[j] + target_mu - self.aff.dx[j] * self.aff.dz[j];
            self.r_sw[j] = if self.std_lp.has_upper[j] {
                -self.st.s[j] * self.st.w[j] + target_mu - self.aff.ds[j] * self.aff.dw[j]
            } else {
                0.0
            };
        }
        self.solve_kkt(false, KktTarget::Combined);

        let (mut ap_max, mut ad_max) = max_step_lengths(self.std_lp, &self.st, &self.dir);
        let max_corr = (if self.chol.factor_nnz() >= 50_000 {
            2
        } else {
            1
        })
        .min(max_gondzio);
        for _ in 0..max_corr {
            if ap_max.min(ad_max) >= 0.92 {
                break;
            }
            let Some((ap_new, ad_new)) = self.try_gondzio_corrector(target_mu, (ap_max, ad_max))
            else {
                break;
            };
            ap_max = ap_new;
            ad_max = ad_new;
        }

        ((STEP_FRAC * ap_max).min(1.0), (STEP_FRAC * ad_max).min(1.0))
    }

    fn try_gondzio_corrector(
        &mut self,
        target_mu: f64,
        cur_alpha: (f64, f64),
    ) -> Option<(f64, f64)> {
        let ap_try = (cur_alpha.0 + 0.08).min(1.0);
        let ad_try = (cur_alpha.1 + 0.08).min(1.0);
        let beta_min = 0.1 * target_mu;
        let beta_max = 10.0 * target_mu;

        for j in 0..self.std_lp.n {
            let tx = self.st.x[j] + ap_try * self.dir.dx[j];
            let tz = self.st.z[j] + ad_try * self.dir.dz[j];
            let v = if tx > 0.0 && tz > 0.0 { tx * tz } else { 0.0 };
            self.r_xz[j] = project_comp_delta(v, beta_min, beta_max);
            if self.std_lp.has_upper[j] {
                let ts = self.st.s[j] + ap_try * self.dir.ds[j];
                let tw = self.st.w[j] + ad_try * self.dir.dw[j];
                let vs = if ts > 0.0 && tw > 0.0 { ts * tw } else { 0.0 };
                self.r_sw[j] = project_comp_delta(vs, beta_min, beta_max);
            } else {
                self.r_sw[j] = 0.0;
            }
        }

        self.solve_kkt(true, KktTarget::Gondzio);
        let (ap_new, ad_new) = max_step_lengths_sum(self.std_lp, &self.st, &self.dir, &self.corr);
        if ap_new.min(ad_new) > cur_alpha.0.min(cur_alpha.1) + 0.01 {
            for j in 0..self.std_lp.n {
                self.dir.dx[j] += self.corr.dx[j];
                self.dir.ds[j] += self.corr.ds[j];
                self.dir.dz[j] += self.corr.dz[j];
                self.dir.dw[j] += self.corr.dw[j];
            }
            for i in 0..self.std_lp.m {
                self.dir.dy[i] += self.corr.dy[i];
            }
            Some((ap_new, ad_new))
        } else {
            None
        }
    }

    fn apply_step(&mut self, ap: f64, ad: f64) {
        for j in 0..self.std_lp.n {
            self.st.x[j] = (self.st.x[j] + ap * self.dir.dx[j]).max(MIN_VAR_FLOOR);
            self.st.z[j] = (self.st.z[j] + ad * self.dir.dz[j]).max(MIN_VAR_FLOOR);
            if self.std_lp.has_upper[j] {
                self.st.s[j] = (self.st.s[j] + ap * self.dir.ds[j]).max(MIN_VAR_FLOOR);
                self.st.w[j] = (self.st.w[j] + ad * self.dir.dw[j]).max(MIN_VAR_FLOOR);
            }
        }
        for i in 0..self.std_lp.m {
            self.st.y[i] += ad * self.dir.dy[i];
        }
    }
}

/// Runs Mehrotra predictor-corrector interior-point barrier with optional Gondzio centrality steps.
#[must_use]
pub fn solve_barrier(lp: &LpProblem, config: &BarrierConfig) -> BarrierOutput {
    let model = ScaledLpModel::from_lp_with_scaling(lp, config.use_scaling);
    let Some(std_lp) = StdFormLp::from_scaled(&model) else {
        return fail_output(BarrierStatus::NumericalError, 0);
    };
    run_barrier_loop(
        lp,
        &model,
        &std_lp,
        BarrierLoopParams {
            max_iters: config.max_iters,
            tol: config.tol,
            max_factor_nnz: config.max_factor_nnz,
            max_gondzio: 2,
            budget: config.budget,
            cancel_flag: config.cancel_flag.as_ref(),
        },
    )
}

/// Runs a deterministic, crossover-free, loose-tolerance, early-stopped Barrier pass gated
/// up-front by symbolic normal-equation fill, flop count, and `max_dense_cols` before allocating
/// any numeric Cholesky buffers.
#[must_use]
pub fn solve_barrier_central_point(lp: &LpProblem, config: &CentralBarrierConfig) -> BarrierOutput {
    if lp.num_rows == 0 || lp.num_cols == 0 || lp.trivially_infeasible {
        return fail_output(BarrierStatus::NumericalError, 0);
    }
    if config.budget.is_stopped() {
        return fail_output(BarrierStatus::TimeLimit, 0);
    }
    let model = ScaledLpModel::from_lp_with_scaling(lp, config.use_scaling);
    let Some(std_lp) = StdFormLp::from_scaled(&model) else {
        return fail_output(BarrierStatus::NumericalError, 0);
    };
    let cost = match SparseCholesky::estimate_normal_eq_cost(
        std_lp.m,
        &std_lp.col_starts,
        &std_lp.col_rows,
        config.max_factor_nnz,
    ) {
        Ok(c) => c,
        Err(CholeskyError::FactorTooLarge) => return fail_output(BarrierStatus::FactorTooLarge, 0),
        Err(_) => return fail_output(BarrierStatus::NumericalError, 0),
    };
    if cost.l_nnz > config.max_factor_nnz
        || cost.est_flops > config.max_factor_flops
        || cost.dense_cols > config.max_dense_cols
    {
        return fail_output(BarrierStatus::FactorTooLarge, 0);
    }
    if config.budget.is_stopped() {
        return fail_output(BarrierStatus::TimeLimit, 0);
    }
    run_barrier_loop(
        lp,
        &model,
        &std_lp,
        BarrierLoopParams {
            max_iters: config.max_iters,
            tol: config.tol,
            max_factor_nnz: config.max_factor_nnz,
            max_gondzio: config.max_gondzio,
            budget: config.budget,
            cancel_flag: None,
        },
    )
}

#[derive(Clone, Copy)]
struct BarrierLoopParams<'a> {
    max_iters: u32,
    tol: f64,
    max_factor_nnz: usize,
    max_gondzio: usize,
    budget: Budget,
    cancel_flag: Option<&'a Arc<AtomicBool>>,
}

fn run_barrier_loop(
    lp: &LpProblem,
    model: &ScaledLpModel,
    std_lp: &StdFormLp,
    params: BarrierLoopParams<'_>,
) -> BarrierOutput {
    let mut eng = match BarrierEngine::init(std_lp, params.max_factor_nnz) {
        Ok(e) => e,
        Err(status) => return fail_output(status, 0),
    };

    let mut best_err = f64::INFINITY;
    let mut best_xy: Option<(Vec<f64>, Vec<f64>, [f64; 3])> = None;
    let mut stall_iters = 0u32;

    for iter in 0..params.max_iters {
        if is_stopped(params.budget, params.cancel_flag) {
            return finish_from_best(lp, model, std_lp, BarrierStatus::TimeLimit, iter, best_xy);
        }
        eng.compute_residuals();
        let max_err = eng.res.p_rel.max(eng.res.d_rel).max(eng.res.gap_rel);
        if !max_err.is_finite() || !eng.res.mu.is_finite() || eng.res.mu > DIVERGE_LIMIT {
            return finish_from_best(
                lp,
                model,
                std_lp,
                BarrierStatus::NumericalError,
                iter,
                best_xy,
            );
        }
        if max_err < best_err {
            best_err = max_err;
            best_xy = Some((
                eng.st.x.clone(),
                eng.st.y.clone(),
                [eng.res.p_rel, eng.res.d_rel, eng.res.gap_rel],
            ));
            stall_iters = 0;
        } else {
            stall_iters += 1;
        }

        if max_err < params.tol || (iter >= 20 && max_err < params.tol * 10.0 && stall_iters >= 4) {
            let point = std_lp.recover_point(lp, model, &eng.st.x, &eng.st.y);
            return BarrierOutput {
                status: BarrierStatus::Optimal,
                point: Some(point),
                iters: iter,
                primal_rel_err: eng.res.p_rel,
                dual_rel_err: eng.res.d_rel,
                gap_rel_err: eng.res.gap_rel,
            };
        }
        if (stall_iters >= 12 && max_err > 1e-4) || !eng.factor_system() {
            return finish_from_best(
                lp,
                model,
                std_lp,
                BarrierStatus::NumericalError,
                iter,
                best_xy,
            );
        }

        let (alpha_p, alpha_d) = eng.compute_mehrotra_step(params.max_gondzio);
        if !alpha_p.is_finite() || !alpha_d.is_finite() || (alpha_p <= 1e-12 && alpha_d <= 1e-12) {
            stall_iters += 2;
            eng.reg_d = (eng.reg_d * 10.0).min(1e-6);
            continue;
        }
        eng.apply_step(alpha_p, alpha_d);
        crate::work::add((std_lp.n + std_lp.m) as u64);
    }

    finish_from_best(
        lp,
        model,
        std_lp,
        BarrierStatus::IterationLimit,
        params.max_iters,
        best_xy,
    )
}

fn is_stopped(budget: Budget, cancel_flag: Option<&Arc<AtomicBool>>) -> bool {
    budget.is_time_exceeded()
        || crate::work::stop_reached()
        || cancel_flag.is_some_and(|flag| flag.load(Ordering::Relaxed))
}

fn fail_output(status: BarrierStatus, iters: u32) -> BarrierOutput {
    BarrierOutput {
        status,
        point: None,
        iters,
        primal_rel_err: f64::INFINITY,
        dual_rel_err: f64::INFINITY,
        gap_rel_err: f64::INFINITY,
    }
}

fn finish_from_best(
    lp: &LpProblem,
    model: &ScaledLpModel,
    std_lp: &StdFormLp,
    status: BarrierStatus,
    iters: u32,
    best_xy: Option<(Vec<f64>, Vec<f64>, [f64; 3])>,
) -> BarrierOutput {
    match best_xy {
        Some((bx, by, errs)) => BarrierOutput {
            status,
            point: Some(std_lp.recover_point(lp, model, &bx, &by)),
            iters,
            primal_rel_err: errs[0],
            dual_rel_err: errs[1],
            gap_rel_err: errs[2],
        },
        None => fail_output(status, iters),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::lp::{LpConfig, LpStatus, solve_lp};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    fn make_mixed_lp(sense: ObjSense) -> LpProblem {
        let vars = vec![
            Variable {
                name: "x0".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 5.0,
                obj: -3.0,
            },
            Variable {
                name: "x1".to_string(),
                var_type: VarType::Continuous,
                lb: -2.0,
                ub: 4.0,
                obj: -2.0,
            },
            Variable {
                name: "x2".to_string(),
                var_type: VarType::Continuous,
                lb: f64::NEG_INFINITY,
                ub: f64::INFINITY,
                obj: 1.5,
            },
            Variable {
                name: "x3".to_string(),
                var_type: VarType::Continuous,
                lb: 1.0,
                ub: 1.0,
                obj: 4.0,
            },
        ];
        let rows = vec![
            ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 8.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![1.0, 2.0, 1.0],
            },
            ConstraintRow {
                name: "r1".to_string(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(2), ColIdx(3)],
                vals: vec![1.0, -1.0, 1.0],
            },
            ConstraintRow {
                name: "r2".to_string(),
                sense: RowSense::Le,
                lhs: 2.0,
                rhs: 6.0,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            },
            ConstraintRow {
                name: "r3".to_string(),
                sense: RowSense::Eq,
                lhs: 3.0,
                rhs: 3.0,
                cols: vec![ColIdx(1), ColIdx(2), ColIdx(3)],
                vals: vec![1.0, 1.0, 1.0],
            },
        ];
        let prob = MipProblem::new(
            "barrier_mixed".to_string(),
            "obj".to_string(),
            sense,
            1.25,
            vars,
            rows,
        );
        LpProblem::from_mip(&prob, None, None)
    }

    #[test]
    fn barrier_converges_on_mixed_min_and_max_lps() {
        for sense in [ObjSense::Minimize, ObjSense::Maximize] {
            let lp = make_mixed_lp(sense);
            let ref_sol = solve_lp(&lp, &LpConfig::default());
            assert_eq!(ref_sol.status, LpStatus::Optimal);

            let out = solve_barrier(&lp, &BarrierConfig::default());
            assert_eq!(out.status, BarrierStatus::Optimal, "sense={sense:?}");
            let pt = out.point.as_ref();
            assert!(pt.is_some());
            if let Some(p) = pt {
                let min_obj: f64 = lp.min_obj_offset
                    + lp.obj
                        .iter()
                        .zip(&p.primal)
                        .map(|(c, x)| c * x)
                        .sum::<f64>();
                let orig_obj = lp.to_orig_obj(min_obj);
                assert!(
                    (orig_obj - ref_sol.obj_value).abs() < 1e-6,
                    "sense={sense:?}: barrier={orig_obj} vs simplex={}",
                    ref_sol.obj_value
                );
            }
        }
    }

    #[test]
    fn central_barrier_respects_cost_gate_and_converges() {
        let lp = make_mixed_lp(ObjSense::Minimize);
        let cost = estimate_normal_eq_cost(&lp, true, 100_000);
        assert!(cost.is_some());
        let Some(cost) = cost else {
            return;
        };

        let blocked = solve_barrier_central_point(
            &lp,
            &CentralBarrierConfig {
                max_factor_flops: cost.est_flops.saturating_sub(1),
                ..CentralBarrierConfig::default()
            },
        );
        assert_eq!(blocked.status, BarrierStatus::FactorTooLarge);
        assert_eq!(blocked.iters, 0);
        assert!(blocked.point.is_none());

        let ok = solve_barrier_central_point(&lp, &CentralBarrierConfig::default());
        assert_eq!(ok.status, BarrierStatus::Optimal);
        assert!(ok.point.is_some());
        assert!(ok.primal_rel_err < 1e-3);
    }
}
