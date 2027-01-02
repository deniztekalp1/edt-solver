//! Mehrotra predictor-corrector interior-point barrier solver with standard-form
//! conversion and optional Gondzio centrality correctors.

#[path = "barrier_std.rs"]
mod std_form;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::budget::Budget;
use crate::lp::LpProblem;
use crate::lp::cholesky::{
    CholeskyError, DEFAULT_MAX_FACTOR_NNZ, NormalEqView, SparseCholesky, SymbolicCost,
};
use crate::lp::model::ScaledLpModel;
use std_form::StdFormLp;

const STEP_FRAC: f64 = 0.9995;
const MIN_VAR_FLOOR: f64 = 1e-16;
const MIN_DENOM_FLOOR: f64 = 1e-300;
const DIVERGE_LIMIT: f64 = 1e15;
const FIXED_TOL: f64 = 1e-12;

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
        &std_lp.mat.starts,
        &std_lp.mat.rows,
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
pub struct BarrierPoint {
    pub primal: Vec<f64>,
    pub row_duals: Vec<f64>,
    pub reduced_costs: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct BarrierOutput {
    pub status: BarrierStatus,
    pub point: Option<BarrierPoint>,
    pub iters: u32,
    pub factor_nnz: usize,
    pub primal_rel_err: f64,
    pub dual_rel_err: f64,
    pub gap_rel_err: f64,
}

// ---------------------------------------------------------------------------
// Iterates, starting point, and step-length helpers
// ---------------------------------------------------------------------------

struct BarrierVecs {
    x: Vec<f64>,
    s: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    w: Vec<f64>,
}

impl BarrierVecs {
    fn zeros(m: usize, n: usize) -> Self {
        Self {
            x: vec![0.0; n],
            s: vec![0.0; n],
            y: vec![0.0; m],
            z: vec![0.0; n],
            w: vec![0.0; n],
        }
    }
}

fn mehrotra_starting_point(std_lp: &StdFormLp, chol: &mut SparseCholesky) -> Option<BarrierVecs> {
    let (rows, cols) = (std_lp.m, std_lp.n);
    let (ones, zeros, reg) = (vec![1.0_f64; cols], vec![0.0_f64; rows], 1e-6_f64);
    chol.factor_normal_eq(&ones, &zeros, reg).ok()?;

    let view = NormalEqView {
        col_starts: &std_lp.mat.starts,
        col_rows: &std_lp.mat.rows,
        col_vals: &std_lp.mat.vals,
        theta: &ones,
        diag_extra: &zeros,
        reg_d: reg,
    };

    let (mut y_tmp, mut x_vec) = (vec![0.0_f64; rows], vec![0.0_f64; cols]);
    chol.solve_normal_eq(&view, &std_lp.rhs, &mut y_tmp);
    std_lp.matvec_at(&y_tmp, &mut x_vec);

    let (mut ac, mut y_vec, mut aty) = (
        vec![0.0_f64; rows],
        vec![0.0_f64; rows],
        vec![0.0_f64; cols],
    );
    std_lp.matvec_a(&std_lp.cost, &mut ac);
    chol.solve_normal_eq(&view, &ac, &mut y_vec);
    std_lp.matvec_at(&y_vec, &mut aty);

    let (mut s_vec, mut z_vec, mut w_vec) = (
        vec![0.0_f64; cols],
        vec![0.0_f64; cols],
        vec![0.0_f64; cols],
    );
    let (mut min_x, mut min_z) = (0.0_f64, 0.0_f64);

    for j in 0..cols {
        let rc = std_lp.cost[j] - aty[j];
        if std_lp.is_boxed(j) {
            let ub = std_lp.upper[j];
            let (lo, hi) = ((0.1 * ub).min(1.0), (0.9 * ub).max(ub - 1.0));
            let xj = if lo <= hi {
                x_vec[j].clamp(lo, hi)
            } else {
                0.5 * ub
            };
            x_vec[j] = xj.max(1e-6);
            s_vec[j] = (ub - x_vec[j]).max(1e-6);
            let base = rc.abs().max(1.0);
            if rc >= 0.0 {
                z_vec[j] = rc + base;
                w_vec[j] = base;
            } else {
                z_vec[j] = base;
                w_vec[j] = -rc + base;
            }
        } else {
            min_x = min_x.min(x_vec[j]);
            z_vec[j] = rc;
            min_z = min_z.min(rc);
        }
    }

    shift_unboxed_start(std_lp, &mut x_vec, &mut z_vec, min_x, min_z);
    Some(BarrierVecs {
        x: x_vec,
        s: s_vec,
        y: y_vec,
        z: z_vec,
        w: w_vec,
    })
}

fn shift_unboxed_start(std_lp: &StdFormLp, x: &mut [f64], z: &mut [f64], min_x: f64, min_z: f64) {
    let (dx0, dz0) = ((-1.5 * min_x).max(0.0), (-1.5 * min_z).max(0.0));
    let (mut sum_x, mut sum_z, mut dot_xz) = (0.0_f64, 0.0_f64, 0.0_f64);
    for j in 0..std_lp.n {
        if !std_lp.is_boxed(j) {
            x[j] = (x[j] + dx0).max(1e-3);
            z[j] = (z[j] + dz0).max(1e-3);
            sum_x += x[j];
            sum_z += z[j];
            dot_xz += x[j] * z[j];
        }
    }
    let dx1 = if sum_z > 0.0 {
        (0.5 * dot_xz / sum_z).clamp(0.0, 1e4)
    } else {
        1.0
    };
    let dz1 = if sum_x > 0.0 {
        (0.5 * dot_xz / sum_x).clamp(0.0, 1e4)
    } else {
        1.0
    };
    for j in 0..std_lp.n {
        if !std_lp.is_boxed(j) {
            x[j] = (x[j] + dx1).max(1.0);
            z[j] = (z[j] + dz1).max(1.0);
        }
    }
}

#[inline]
fn project_comp_delta(v: f64, beta_min: f64, beta_max: f64) -> f64 {
    if v < beta_min {
        (beta_min - v).min(beta_max)
    } else if v > beta_max {
        (beta_max - v).max(-beta_max)
    } else {
        0.0
    }
}

fn max_step_lengths(
    std_lp: &StdFormLp,
    st: &BarrierVecs,
    a: &BarrierVecs,
    b: Option<&BarrierVecs>,
) -> (f64, f64) {
    let (mut ap, mut ad) = (1.0_f64, 1.0_f64);
    for j in 0..std_lp.n {
        let (dx, dz) = match b {
            Some(b) => (a.x[j] + b.x[j], a.z[j] + b.z[j]),
            None => (a.x[j], a.z[j]),
        };
        if dx < 0.0 {
            ap = ap.min(-st.x[j] / dx);
        }
        if dz < 0.0 {
            ad = ad.min(-st.z[j] / dz);
        }
        if std_lp.is_boxed(j) {
            let (ds, dw) = match b {
                Some(b) => (a.s[j] + b.s[j], a.w[j] + b.w[j]),
                None => (a.s[j], a.w[j]),
            };
            if ds < 0.0 {
                ap = ap.min(-st.s[j] / ds);
            }
            if dw < 0.0 {
                ad = ad.min(-st.w[j] / dw);
            }
        }
    }
    (ap.max(0.0), ad.max(0.0))
}

fn trial_mu(std_lp: &StdFormLp, st: &BarrierVecs, step: &BarrierVecs, ap: f64, ad: f64) -> f64 {
    let mut sum = 0.0_f64;
    for j in 0..std_lp.n {
        sum += (st.x[j] + ap * step.x[j]).max(0.0) * (st.z[j] + ad * step.z[j]).max(0.0);
        if std_lp.is_boxed(j) {
            sum += (st.s[j] + ap * step.s[j]).max(0.0) * (st.w[j] + ad * step.w[j]).max(0.0);
        }
    }
    sum / (std_lp.n + std_lp.n_boxed).max(1) as f64
}

// ---------------------------------------------------------------------------
// Barrier engine & Mehrotra predictor-corrector loop
// ---------------------------------------------------------------------------

struct Residuals {
    r_p: Vec<f64>,
    r_u: Vec<f64>,
    r_d: Vec<f64>,
    p_rel: f64,
    d_rel: f64,
    gap_rel: f64,
    mu: f64,
}

struct BarrierWork {
    theta: Vec<f64>,
    zero_m: Vec<f64>,
    zero_n: Vec<f64>,
    q_buf: Vec<f64>,
    rhs_m: Vec<f64>,
    at_dy: Vec<f64>,
    r_xz: Vec<f64>,
    r_sw: Vec<f64>,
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
    st: BarrierVecs,
    res: Residuals,
    work: BarrierWork,
    aff: BarrierVecs,
    dir: BarrierVecs,
    corr: BarrierVecs,
    reg_p: f64,
    reg_p_floor: f64,
    reg_d: f64,
    last_kkt_res: f64,
}

impl<'a> BarrierEngine<'a> {
    fn init(std_lp: &'a StdFormLp, max_factor_nnz: usize) -> Result<Self, BarrierStatus> {
        let mut chol = match SparseCholesky::symbolic_normal_eq(
            std_lp.m,
            &std_lp.mat.starts,
            &std_lp.mat.rows,
            &std_lp.mat.vals,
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
            work: BarrierWork {
                theta: vec![1.0; n],
                zero_m: vec![0.0; m],
                zero_n: vec![0.0; n],
                q_buf: vec![0.0; n],
                rhs_m: vec![0.0; m],
                at_dy: vec![0.0; n],
                r_xz: vec![0.0; n],
                r_sw: vec![0.0; n],
            },
            aff: BarrierVecs::zeros(m, n),
            dir: BarrierVecs::zeros(m, n),
            corr: BarrierVecs::zeros(m, n),
            reg_p: 1e-11,
            reg_p_floor: 1e-11,
            reg_d: 1e-12,
            last_kkt_res: 0.0,
        })
    }

    fn compute_residuals(&mut self) {
        self.std_lp.matvec_a(&self.st.x, &mut self.res.r_p);
        let (mut p_inf, mut b_inf, mut u_inf) = (0.0_f64, 0.0_f64, 0.0_f64);
        for i in 0..self.std_lp.m {
            self.res.r_p[i] = self.std_lp.rhs[i] - self.res.r_p[i];
            p_inf = p_inf.max(self.res.r_p[i].abs());
            b_inf = b_inf.max(self.std_lp.rhs[i].abs());
        }
        for j in 0..self.std_lp.n {
            if self.std_lp.is_boxed(j) {
                let ru = self.std_lp.upper[j] - self.st.x[j] - self.st.s[j];
                self.res.r_u[j] = ru;
                p_inf = p_inf.max(ru.abs());
                u_inf = u_inf.max(self.std_lp.upper[j].abs());
            } else {
                self.res.r_u[j] = 0.0;
            }
        }

        self.std_lp.matvec_at(&self.st.y, &mut self.res.r_d);
        let (mut d_inf, mut c_inf, mut p_obj, mut d_obj, mut comp) =
            (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for j in 0..self.std_lp.n {
            let rd = self.std_lp.cost[j] - self.res.r_d[j] - self.st.z[j] + self.st.w[j];
            self.res.r_d[j] = rd;
            d_inf = d_inf.max(rd.abs());
            c_inf = c_inf.max(self.std_lp.cost[j].abs());
            p_obj += self.std_lp.cost[j] * self.st.x[j];
            comp += self.st.x[j] * self.st.z[j];
            if self.std_lp.is_boxed(j) {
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

    fn fill_theta(&mut self) {
        let reg_p = self.reg_p;
        for j in 0..self.std_lp.n {
            let xj = self.st.x[j].max(MIN_VAR_FLOOR);
            let zj = self.st.z[j];
            self.work.theta[j] = if self.std_lp.is_boxed(j) {
                let sj = self.st.s[j].max(MIN_VAR_FLOOR);
                let wj = self.st.w[j];
                let xs = xj * sj;
                let denom = (zj * sj + wj * xj + reg_p * xs).max(MIN_DENOM_FLOOR);
                xs / denom
            } else {
                let denom = (zj + reg_p * xj).max(MIN_DENOM_FLOOR);
                xj / denom
            };
        }
    }

    fn factor_system(&mut self) -> bool {
        self.reg_p = (self.res.mu * 1e-5).clamp(self.reg_p_floor, 1e-8_f64.max(self.reg_p_floor));
        self.fill_theta();

        if self
            .chol
            .factor_normal_eq(&self.work.theta, &self.work.zero_m, self.reg_d)
            .is_ok()
        {
            if self.chol.regularized_pivots() > self.std_lp.m / 10 {
                self.reg_d = (self.reg_d * 4.0).min(1e-8);
            } else if self.chol.regularized_pivots() == 0
                && self.last_kkt_res < 1e-8
                && self.reg_d > 1e-12
            {
                self.reg_d = (self.reg_d * 0.5).max(1e-12);
            }
            return true;
        }
        self.refactor_with_escalation()
    }

    fn refactor_with_escalation(&mut self) -> bool {
        for _ in 0..3 {
            self.reg_d = (self.reg_d * 100.0).clamp(1e-9, 1e-5);
            self.reg_p = (self.reg_p * 100.0).clamp(1e-10, 1e-7);
            self.reg_p_floor = self.reg_p_floor.max(self.reg_p).min(1e-8);
            self.fill_theta();
            if self
                .chol
                .factor_normal_eq(&self.work.theta, &self.work.zero_m, self.reg_d)
                .is_ok()
            {
                return true;
            }
        }
        false
    }

    fn solve_kkt(&mut self, zero_pd: bool, target: KktTarget) {
        let (rp, ru, rd): (&[f64], &[f64], &[f64]) = if zero_pd {
            (&self.work.zero_m, &self.work.zero_n, &self.work.zero_n)
        } else {
            (&self.res.r_p, &self.res.r_u, &self.res.r_d)
        };

        let reg_p = self.reg_p;
        for j in 0..self.std_lp.n {
            let xj = self.st.x[j].max(MIN_VAR_FLOOR);
            let zj = self.st.z[j];
            self.work.q_buf[j] = if self.std_lp.is_boxed(j) {
                let sj = self.st.s[j].max(MIN_VAR_FLOOR);
                let wj = self.st.w[j];
                let xs = xj * sj;
                let denom = (zj * sj + wj * xj + reg_p * xs).max(MIN_DENOM_FLOOR);
                let num =
                    -xs * rd[j] + sj * self.work.r_xz[j] - xj * (self.work.r_sw[j] - wj * ru[j]);
                num / denom
            } else {
                let denom = (zj + reg_p * xj).max(MIN_DENOM_FLOOR);
                (-xj * rd[j] + self.work.r_xz[j]) / denom
            };
        }
        self.std_lp.matvec_a(&self.work.q_buf, &mut self.work.rhs_m);
        for i in 0..self.std_lp.m {
            self.work.rhs_m[i] = rp[i] - self.work.rhs_m[i];
        }

        let view = NormalEqView {
            col_starts: &self.std_lp.mat.starts,
            col_rows: &self.std_lp.mat.rows,
            col_vals: &self.std_lp.mat.vals,
            theta: &self.work.theta,
            diag_extra: &self.work.zero_m,
            reg_d: self.reg_d,
        };
        let out = match target {
            KktTarget::Affine => &mut self.aff,
            KktTarget::Combined => &mut self.dir,
            KktTarget::Gondzio => &mut self.corr,
        };
        let kkt_res = self
            .chol
            .solve_normal_eq(&view, &self.work.rhs_m, &mut out.y);
        self.last_kkt_res = self.last_kkt_res.max(kkt_res);
        self.std_lp.matvec_at(&out.y, &mut self.work.at_dy);

        for j in 0..self.std_lp.n {
            let dxj = self.work.theta[j] * self.work.at_dy[j] + self.work.q_buf[j];
            let dual_diff = rd[j] - self.work.at_dy[j] + reg_p * dxj;
            out.x[j] = dxj;
            if self.std_lp.is_boxed(j) {
                let dsj = ru[j] - dxj;
                out.s[j] = dsj;
                let xj = self.st.x[j].max(MIN_VAR_FLOOR);
                let sj = self.st.s[j].max(MIN_VAR_FLOOR);
                if xj >= sj {
                    let dzj = (self.work.r_xz[j] - self.st.z[j] * dxj) / xj;
                    out.z[j] = dzj;
                    out.w[j] = dzj - dual_diff;
                } else {
                    let dwj = (self.work.r_sw[j] - self.st.w[j] * dsj) / sj;
                    out.w[j] = dwj;
                    out.z[j] = dwj + dual_diff;
                }
            } else {
                out.z[j] = dual_diff;
                out.s[j] = 0.0;
                out.w[j] = 0.0;
            }
        }
    }

    fn compute_mehrotra_step(&mut self, max_gondzio: usize) -> (f64, f64) {
        self.last_kkt_res = 0.0;
        for j in 0..self.std_lp.n {
            self.work.r_xz[j] = -self.st.x[j] * self.st.z[j];
            self.work.r_sw[j] = if self.std_lp.is_boxed(j) {
                -self.st.s[j] * self.st.w[j]
            } else {
                0.0
            };
        }
        self.solve_kkt(false, KktTarget::Affine);

        let (ap_aff, ad_aff) = max_step_lengths(self.std_lp, &self.st, &self.aff, None);
        let mu_aff = trial_mu(self.std_lp, &self.st, &self.aff, ap_aff, ad_aff);
        let sigma = if self.res.mu > 0.0 && mu_aff.is_finite() && mu_aff < self.res.mu {
            (mu_aff / self.res.mu).powi(3).clamp(1e-4, 0.999)
        } else {
            0.5
        };
        let target_mu = sigma * self.res.mu;

        for j in 0..self.std_lp.n {
            self.work.r_xz[j] =
                -self.st.x[j] * self.st.z[j] + target_mu - self.aff.x[j] * self.aff.z[j];
            self.work.r_sw[j] = if self.std_lp.is_boxed(j) {
                -self.st.s[j] * self.st.w[j] + target_mu - self.aff.s[j] * self.aff.w[j]
            } else {
                0.0
            };
        }
        self.solve_kkt(false, KktTarget::Combined);

        let (mut ap_max, mut ad_max) = max_step_lengths(self.std_lp, &self.st, &self.dir, None);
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
            (ap_max, ad_max) = (ap_new, ad_new);
        }

        ((STEP_FRAC * ap_max).min(1.0), (STEP_FRAC * ad_max).min(1.0))
    }

    fn try_gondzio_corrector(
        &mut self,
        target_mu: f64,
        cur_alpha: (f64, f64),
    ) -> Option<(f64, f64)> {
        let (ap_try, ad_try) = ((cur_alpha.0 + 0.08).min(1.0), (cur_alpha.1 + 0.08).min(1.0));
        let (beta_min, beta_max) = (0.1 * target_mu, 10.0 * target_mu);

        for j in 0..self.std_lp.n {
            let (tx, tz) = (
                self.st.x[j] + ap_try * self.dir.x[j],
                self.st.z[j] + ad_try * self.dir.z[j],
            );
            let v = if tx > 0.0 && tz > 0.0 { tx * tz } else { 0.0 };
            self.work.r_xz[j] = project_comp_delta(v, beta_min, beta_max);
            if self.std_lp.is_boxed(j) {
                let (ts, tw) = (
                    self.st.s[j] + ap_try * self.dir.s[j],
                    self.st.w[j] + ad_try * self.dir.w[j],
                );
                let vs = if ts > 0.0 && tw > 0.0 { ts * tw } else { 0.0 };
                self.work.r_sw[j] = project_comp_delta(vs, beta_min, beta_max);
            } else {
                self.work.r_sw[j] = 0.0;
            }
        }

        self.solve_kkt(true, KktTarget::Gondzio);
        let (ap_new, ad_new) = max_step_lengths(self.std_lp, &self.st, &self.dir, Some(&self.corr));
        if ap_new.min(ad_new) > cur_alpha.0.min(cur_alpha.1) + 0.01 {
            for j in 0..self.std_lp.n {
                self.dir.x[j] += self.corr.x[j];
                self.dir.s[j] += self.corr.s[j];
                self.dir.z[j] += self.corr.z[j];
                self.dir.w[j] += self.corr.w[j];
            }
            for i in 0..self.std_lp.m {
                self.dir.y[i] += self.corr.y[i];
            }
            Some((ap_new, ad_new))
        } else {
            None
        }
    }

    fn apply_step(&mut self, ap: f64, ad: f64) {
        for j in 0..self.std_lp.n {
            self.st.x[j] = (self.st.x[j] + ap * self.dir.x[j]).max(MIN_VAR_FLOOR);
            self.st.z[j] = (self.st.z[j] + ad * self.dir.z[j]).max(MIN_VAR_FLOOR);
            if self.std_lp.is_boxed(j) {
                self.st.s[j] = (self.st.s[j] + ap * self.dir.s[j]).max(MIN_VAR_FLOOR);
                self.st.w[j] = (self.st.w[j] + ad * self.dir.w[j]).max(MIN_VAR_FLOOR);
            }
        }
        for i in 0..self.std_lp.m {
            self.st.y[i] += ad * self.dir.y[i];
        }
    }
}

/// Runs Mehrotra predictor-corrector interior-point barrier with optional Gondzio centrality steps.
#[must_use]
pub fn solve_barrier(lp: &LpProblem, config: &BarrierConfig) -> BarrierOutput {
    let model = ScaledLpModel::from_lp_with_scaling(lp, config.use_scaling);
    let Some(std_lp) = StdFormLp::from_scaled(&model) else {
        return fail_output(BarrierStatus::NumericalError, 0, 0);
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
        return fail_output(BarrierStatus::NumericalError, 0, 0);
    }
    if config.budget.is_stopped() {
        return fail_output(BarrierStatus::TimeLimit, 0, 0);
    }
    let model = ScaledLpModel::from_lp_with_scaling(lp, config.use_scaling);
    let Some(std_lp) = StdFormLp::from_scaled(&model) else {
        return fail_output(BarrierStatus::NumericalError, 0, 0);
    };
    let cost = match SparseCholesky::estimate_normal_eq_cost(
        std_lp.m,
        &std_lp.mat.starts,
        &std_lp.mat.rows,
        config.max_factor_nnz,
    ) {
        Ok(c) => c,
        Err(CholeskyError::FactorTooLarge) => {
            return fail_output(BarrierStatus::FactorTooLarge, 0, 0);
        }
        Err(_) => return fail_output(BarrierStatus::NumericalError, 0, 0),
    };
    if cost.l_nnz > config.max_factor_nnz
        || cost.est_flops > config.max_factor_flops
        || cost.dense_cols > config.max_dense_cols
    {
        return fail_output(BarrierStatus::FactorTooLarge, 0, cost.l_nnz);
    }
    if config.budget.is_stopped() {
        return fail_output(BarrierStatus::TimeLimit, 0, cost.l_nnz);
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
        Err(status) => return fail_output(status, 0, 0),
    };
    let factor_nnz = eng.chol.factor_nnz();
    let mut best_err = f64::INFINITY;
    let mut best_xy: Option<(Vec<f64>, Vec<f64>, [f64; 3])> = None;
    let mut stall_iters = 0u32;

    for iter in 0..params.max_iters {
        if is_stopped(params.budget, params.cancel_flag) {
            return finish_from_best(
                lp,
                model,
                std_lp,
                BarrierStatus::TimeLimit,
                iter,
                factor_nnz,
                best_xy,
            );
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
                factor_nnz,
                best_xy,
            );
        }
        update_best_iterate(&eng, max_err, &mut best_err, &mut best_xy, &mut stall_iters);

        if max_err < params.tol {
            return current_optimal_output(lp, model, std_lp, &eng, iter, factor_nnz);
        }
        if iter >= 20 && best_err < params.tol * 10.0 && stall_iters >= 2 {
            return finish_from_best(
                lp,
                model,
                std_lp,
                BarrierStatus::Optimal,
                iter,
                factor_nnz,
                best_xy,
            );
        }
        let diverged_from_near_opt =
            best_err < 1e-4 && stall_iters >= 3 && max_err > best_err * 20.0;
        let stalled_abort = diverged_from_near_opt || (stall_iters >= 12 && max_err > 1e-4);
        if stalled_abort || !eng.factor_system() {
            return finish_from_best(
                lp,
                model,
                std_lp,
                BarrierStatus::NumericalError,
                iter,
                factor_nnz,
                best_xy,
            );
        }

        let (alpha_p, alpha_d) = eng.compute_mehrotra_step(params.max_gondzio);
        if eng.last_kkt_res > 1e-5 {
            eng.reg_d = (eng.reg_d * 100.0).clamp(1e-10, 1e-5);
            eng.reg_p_floor = (eng.reg_p_floor * 10.0).clamp(1e-10, 1e-8);
        }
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
        factor_nnz,
        best_xy,
    )
}

fn update_best_iterate(
    eng: &BarrierEngine<'_>,
    max_err: f64,
    best_err: &mut f64,
    best_xy: &mut Option<(Vec<f64>, Vec<f64>, [f64; 3])>,
    stall_iters: &mut u32,
) {
    if max_err < *best_err {
        *best_err = max_err;
        *best_xy = Some((
            eng.st.x.clone(),
            eng.st.y.clone(),
            [eng.res.p_rel, eng.res.d_rel, eng.res.gap_rel],
        ));
        *stall_iters = 0;
    } else {
        *stall_iters += 1;
    }
}

fn current_optimal_output(
    lp: &LpProblem,
    model: &ScaledLpModel,
    std_lp: &StdFormLp,
    eng: &BarrierEngine<'_>,
    iters: u32,
    factor_nnz: usize,
) -> BarrierOutput {
    BarrierOutput {
        status: BarrierStatus::Optimal,
        point: Some(std_lp.recover_point(lp, model, &eng.st.x, &eng.st.y)),
        iters,
        factor_nnz,
        primal_rel_err: eng.res.p_rel,
        dual_rel_err: eng.res.d_rel,
        gap_rel_err: eng.res.gap_rel,
    }
}

fn is_stopped(budget: Budget, cancel_flag: Option<&Arc<AtomicBool>>) -> bool {
    budget.is_stopped() || cancel_flag.is_some_and(|flag| flag.load(Ordering::Relaxed))
}

fn fail_output(status: BarrierStatus, iters: u32, factor_nnz: usize) -> BarrierOutput {
    BarrierOutput {
        status,
        point: None,
        iters,
        factor_nnz,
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
    factor_nnz: usize,
    best_xy: Option<(Vec<f64>, Vec<f64>, [f64; 3])>,
) -> BarrierOutput {
    match best_xy {
        Some((bx, by, errs)) => BarrierOutput {
            status,
            point: Some(std_lp.recover_point(lp, model, &bx, &by)),
            iters,
            factor_nnz,
            primal_rel_err: errs[0],
            dual_rel_err: errs[1],
            gap_rel_err: errs[2],
        },
        None => fail_output(status, iters, factor_nnz),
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

    #[test]
    fn barrier_endgame_converges_cleanly_on_ill_conditioned_boxed_lp() {
        let vars = vec![
            Variable {
                name: "x0".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 1e-3,
                obj: -1e5,
            },
            Variable {
                name: "x1".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 1e4,
                obj: 1e4,
            },
            Variable {
                name: "x2".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 1e3,
                obj: -1e-2,
            },
            Variable {
                name: "x3".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: f64::INFINITY,
                obj: 1e5,
            },
            Variable {
                name: "x4".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 5.0,
                obj: -3.0,
            },
        ];
        let rows = vec![
            ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 10.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(4)],
                vals: vec![1e3, 1.0, 1e-2, 2.0],
            },
            ConstraintRow {
                name: "r1".to_string(),
                sense: RowSense::Ge,
                lhs: 2.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(2), ColIdx(3), ColIdx(4)],
                vals: vec![1e-1, 1.0, 1.0],
            },
            ConstraintRow {
                name: "r2".to_string(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(4)],
                vals: vec![500.0, 1e-2, 0.2],
            },
        ];
        let prob = MipProblem::new(
            "barrier_ill_cond".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let ref_sol = solve_lp(&lp, &LpConfig::default());
        assert_eq!(ref_sol.status, LpStatus::Optimal);

        let out = solve_barrier(&lp, &BarrierConfig::default());
        assert_eq!(out.status, BarrierStatus::Optimal);
        assert!(out.primal_rel_err < 1e-7, "p={}", out.primal_rel_err);
        assert!(out.dual_rel_err < 1e-7, "d={}", out.dual_rel_err);
        assert!(out.gap_rel_err < 1e-7, "g={}", out.gap_rel_err);
        assert!(out.point.is_some());
        if let Some(p) = out.point.as_ref() {
            let min_obj: f64 = lp.min_obj_offset
                + lp.obj
                    .iter()
                    .zip(&p.primal)
                    .map(|(c, x)| c * x)
                    .sum::<f64>();
            let tol = 1e-6 * (1.0 + ref_sol.obj_value.abs());
            assert!(
                (lp.to_orig_obj(min_obj) - ref_sol.obj_value).abs() <= tol,
                "barrier={} vs simplex={}",
                lp.to_orig_obj(min_obj),
                ref_sol.obj_value
            );
        }
    }
}
