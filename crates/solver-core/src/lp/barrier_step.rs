use crate::lp::barrier_std::StdFormLp;
use crate::lp::cholesky::{NormalEqView, SparseCholesky};

pub(crate) struct BarrierIterates {
    pub(crate) x: Vec<f64>,
    pub(crate) s: Vec<f64>,
    pub(crate) y: Vec<f64>,
    pub(crate) z: Vec<f64>,
    pub(crate) w: Vec<f64>,
}

pub(crate) struct BarrierStep {
    pub(crate) dx: Vec<f64>,
    pub(crate) ds: Vec<f64>,
    pub(crate) dy: Vec<f64>,
    pub(crate) dz: Vec<f64>,
    pub(crate) dw: Vec<f64>,
}

impl BarrierStep {
    pub(crate) fn zeros(m: usize, n: usize) -> Self {
        Self {
            dx: vec![0.0; n],
            ds: vec![0.0; n],
            dy: vec![0.0; m],
            dz: vec![0.0; n],
            dw: vec![0.0; n],
        }
    }
}

pub(crate) fn mehrotra_starting_point(
    std_lp: &StdFormLp,
    chol: &mut SparseCholesky,
) -> Option<BarrierIterates> {
    let (rows, cols) = (std_lp.m, std_lp.n);
    let ones = vec![1.0_f64; cols];
    let zeros = vec![0.0_f64; rows];
    let reg = 1e-6_f64;
    chol.factor_normal_eq(&ones, &zeros, reg).ok()?;

    let view = NormalEqView {
        col_starts: &std_lp.col_starts,
        col_rows: &std_lp.col_rows,
        col_vals: &std_lp.col_vals,
        theta: &ones,
        diag_extra: &zeros,
        reg_d: reg,
    };

    let mut y_tmp = vec![0.0_f64; rows];
    chol.solve_normal_eq(&view, &std_lp.rhs, &mut y_tmp);
    let mut x_vec = vec![0.0_f64; cols];
    std_lp.matvec_at(&y_tmp, &mut x_vec);

    let mut ac = vec![0.0_f64; rows];
    std_lp.matvec_a(&std_lp.cost, &mut ac);
    let mut y_vec = vec![0.0_f64; rows];
    chol.solve_normal_eq(&view, &ac, &mut y_vec);
    let mut aty = vec![0.0_f64; cols];
    std_lp.matvec_at(&y_vec, &mut aty);

    let mut s_vec = vec![0.0_f64; cols];
    let mut z_vec = vec![0.0_f64; cols];
    let mut w_vec = vec![0.0_f64; cols];
    let mut min_x = 0.0_f64;
    let mut min_z = 0.0_f64;

    for j in 0..cols {
        let rc = std_lp.cost[j] - aty[j];
        if std_lp.has_upper[j] {
            let ub = std_lp.upper[j];
            let lo = (0.1 * ub).min(1.0);
            let hi = (0.9 * ub).max(ub - 1.0);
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
    Some(BarrierIterates {
        x: x_vec,
        s: s_vec,
        y: y_vec,
        z: z_vec,
        w: w_vec,
    })
}

fn shift_unboxed_start(std_lp: &StdFormLp, x: &mut [f64], z: &mut [f64], min_x: f64, min_z: f64) {
    let dx0 = (-1.5 * min_x).max(0.0);
    let dz0 = (-1.5 * min_z).max(0.0);
    let mut sum_x = 0.0_f64;
    let mut sum_z = 0.0_f64;
    let mut dot_xz = 0.0_f64;
    for j in 0..std_lp.n {
        if !std_lp.has_upper[j] {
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
        if !std_lp.has_upper[j] {
            x[j] = (x[j] + dx1).max(1.0);
            z[j] = (z[j] + dz1).max(1.0);
        }
    }
}

#[inline]
pub(crate) fn project_comp_delta(v: f64, beta_min: f64, beta_max: f64) -> f64 {
    if v < beta_min {
        (beta_min - v).min(beta_max)
    } else if v > beta_max {
        (beta_max - v).max(-beta_max)
    } else {
        0.0
    }
}

pub(crate) fn max_step_lengths(
    std_lp: &StdFormLp,
    st: &BarrierIterates,
    step: &BarrierStep,
) -> (f64, f64) {
    let mut ap = 1.0_f64;
    let mut ad = 1.0_f64;
    for j in 0..std_lp.n {
        if step.dx[j] < 0.0 {
            ap = ap.min(-st.x[j] / step.dx[j]);
        }
        if step.dz[j] < 0.0 {
            ad = ad.min(-st.z[j] / step.dz[j]);
        }
        if std_lp.has_upper[j] {
            if step.ds[j] < 0.0 {
                ap = ap.min(-st.s[j] / step.ds[j]);
            }
            if step.dw[j] < 0.0 {
                ad = ad.min(-st.w[j] / step.dw[j]);
            }
        }
    }
    (ap.max(0.0), ad.max(0.0))
}

pub(crate) fn max_step_lengths_sum(
    std_lp: &StdFormLp,
    st: &BarrierIterates,
    a: &BarrierStep,
    b: &BarrierStep,
) -> (f64, f64) {
    let mut ap = 1.0_f64;
    let mut ad = 1.0_f64;
    for j in 0..std_lp.n {
        let dx = a.dx[j] + b.dx[j];
        let dz = a.dz[j] + b.dz[j];
        if dx < 0.0 {
            ap = ap.min(-st.x[j] / dx);
        }
        if dz < 0.0 {
            ad = ad.min(-st.z[j] / dz);
        }
        if std_lp.has_upper[j] {
            let ds = a.ds[j] + b.ds[j];
            let dw = a.dw[j] + b.dw[j];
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

pub(crate) fn trial_mu(
    std_lp: &StdFormLp,
    st: &BarrierIterates,
    step: &BarrierStep,
    ap: f64,
    ad: f64,
) -> f64 {
    let mut sum = 0.0_f64;
    for j in 0..std_lp.n {
        let xn = (st.x[j] + ap * step.dx[j]).max(0.0);
        let zn = (st.z[j] + ad * step.dz[j]).max(0.0);
        sum += xn * zn;
        if std_lp.has_upper[j] {
            let sn = (st.s[j] + ap * step.ds[j]).max(0.0);
            let wn = (st.w[j] + ad * step.dw[j]).max(0.0);
            sum += sn * wn;
        }
    }
    sum / (std_lp.n + std_lp.n_boxed).max(1) as f64
}
