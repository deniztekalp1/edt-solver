//! Exact outward-rounded Farkas infeasibility certification on unscaled LP data.
//!
//! When Dual Simplex Phase II encounters a candidate primal infeasibility (`dual_ratio_test`
//! returns `None`) with accumulated Forrest-Tomlin etas, verifying the candidate Farkas dual ray
//! directly on the unscaled constraints via outward-rounded interval arithmetic proves
//! infeasibility mathematically without a full LU refactorization. If floating-point rounding or
//! eta drift prevents an exact proof, this fast path returns `None` and the solver falls back to
//! exact refactorization.

use crate::lp::lu::SparseVec;
use crate::lp::{ScaledLpModel, add_directed, term_bound_down};

const NORM_THRESHOLD: f64 = f64::MIN_POSITIVE * ((1u64 << 53) as f64);
const RAY_DROP_TOL: f64 = 1e-12;
const CERT_REL_MARGIN: f64 = 1e-9;

/// Reusable sparse interval-accumulation scratch buffers (zero `HashMap`, zero per-call allocs).
///
/// Resets to empty on [`Clone`] so cloned solvers pay no unnecessary memory overhead.
#[derive(Debug, Default)]
pub(in crate::lp) struct FarkasScratch {
    a_lo: Vec<f64>,
    a_hi: Vec<f64>,
    mark: Vec<u32>,
    stamp: u32,
    touched: Vec<usize>,
}

impl Clone for FarkasScratch {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl FarkasScratch {
    fn reset_for_cols(&mut self, n: usize) -> u32 {
        if self.a_lo.len() < n {
            self.a_lo.resize(n, 0.0);
            self.a_hi.resize(n, 0.0);
            self.mark.resize(n, 0);
        }
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.mark.fill(0);
            self.stamp = 1;
        }
        self.touched.clear();
        self.stamp
    }
}

/// Computes an outward-rounded bound on `a * b` (`up == true` -> `>= a * b`, `up == false` -> `<= a * b`).
///
/// Uses Dekker/FMA error extraction above `NORM_THRESHOLD` and steps by 1 ULP in the subnormal
/// regime so the returned finite `f64` is guaranteed valid in exact real arithmetic.
#[inline]
fn mul_directed(a: f64, b: f64, up: bool) -> Option<f64> {
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    if a == 0.0 || b == 0.0 {
        return Some(0.0);
    }
    let p = a * b;
    if !p.is_finite() {
        return None;
    }
    let e = a.mul_add(b, -p);
    if !e.is_finite() {
        return None;
    }
    let out = if p.abs() >= NORM_THRESHOLD {
        if up {
            if e > 0.0 { p.next_up() } else { p }
        } else if e < 0.0 {
            p.next_down()
        } else {
            p
        }
    } else if up {
        p.next_up()
    } else {
        p.next_down()
    };
    out.is_finite().then_some(out)
}

/// Accumulates sparse outward-rounded column intervals `[a_lo[j], a_hi[j]]` for `y^T A`.
fn accumulate_ray_cols(
    model: &ScaledLpModel,
    ray: &[(usize, f64)],
    scratch: &mut FarkasScratch,
) -> Option<usize> {
    let n = model.num_cols();
    let row_starts = model.row_starts();
    let row_cols = model.row_cols();
    let orig_row_vals = model.orig_row_vals();
    let stamp = scratch.reset_for_cols(n);
    let mut touched_nnz = 0usize;

    for &(r, yr) in ray {
        let start = row_starts[r];
        let end = row_starts[r + 1];
        touched_nnz = touched_nnz.saturating_add(end - start);
        for pos in start..end {
            let j = row_cols[pos] as usize;
            let coeff = orig_row_vals[pos];
            if j >= n || !coeff.is_finite() {
                return None;
            }
            if coeff == 0.0 {
                continue;
            }
            let p_lo = mul_directed(yr, coeff, false)?;
            let p_hi = mul_directed(yr, coeff, true)?;
            if scratch.mark[j] == stamp {
                let next_lo = add_directed(scratch.a_lo[j], p_lo, false);
                let next_hi = add_directed(scratch.a_hi[j], p_hi, true);
                if !next_lo.is_finite() || !next_hi.is_finite() {
                    return None;
                }
                scratch.a_lo[j] = next_lo;
                scratch.a_hi[j] = next_hi;
            } else {
                scratch.mark[j] = stamp;
                scratch.touched.push(j);
                scratch.a_lo[j] = p_lo;
                scratch.a_hi[j] = p_hi;
            }
        }
    }
    Some(touched_nnz)
}

/// Attempts to certify LP primal infeasibility directly from candidate BTRAN row `rho` on the
/// exact unscaled constraints `row_lhs <= A x <= row_rhs`, `col_lb <= x <= col_ub`.
///
/// Returns `Some(ray)` (sparse unscaled `(row_idx, y_r)`) ONLY when outward-rounded interval
/// arithmetic proves:
/// `min_{x in [col_lb, col_ub]} y^T A x >= min_act_down > b_up >= max_{s in [lhs, rhs]} y^T s`
/// with strict relative margin `1e-9 * (1 + max(|b_up|, |min_act_down|))`.
/// Any non-finite value, unbounded direction, or insufficient margin returns `None`.
pub(in crate::lp) fn try_certify_farkas_infeasible(
    model: &ScaledLpModel,
    col_lb: &[f64],
    col_ub: &[f64],
    rho: &SparseVec,
    leaving_sign: f64,
    scratch: &mut FarkasScratch,
) -> Option<Vec<(usize, f64)>> {
    let n = model.num_cols();
    let m = model.num_rows();
    if col_lb.len() != n
        || col_ub.len() != n
        || !leaving_sign.is_finite()
        || leaving_sign == 0.0
        || rho.indices.is_empty()
    {
        return None;
    }

    let row_scale = model.row_scale();
    let row_lhs = model.orig_row_lhs();
    let row_rhs = model.orig_row_rhs();

    let ray_sign = -leaving_sign;
    let mut ray: Vec<(usize, f64)> = Vec::with_capacity(rho.indices.len());
    let mut b_up = 0.0_f64;

    for (&r, &val) in rho.indices.iter().zip(rho.values.iter()) {
        if r >= m || !val.is_finite() {
            return None;
        }
        let yr = ray_sign * val * row_scale[r];
        if !yr.is_finite() {
            return None;
        }
        if yr.abs() <= RAY_DROP_TOL {
            continue;
        }
        let side = if yr > 0.0 { row_rhs[r] } else { row_lhs[r] };
        if !side.is_finite() {
            return None;
        }
        let term_up = mul_directed(yr, side, true)?;
        b_up = add_directed(b_up, term_up, true);
        if !b_up.is_finite() {
            return None;
        }
        ray.push((r, yr));
    }
    if ray.is_empty() {
        return None;
    }

    let touched_nnz = accumulate_ray_cols(model, &ray, scratch)?;

    let mut min_act_down = 0.0_f64;
    for &j in &scratch.touched {
        let raw_lb = col_lb[j];
        let raw_ub = col_ub[j];
        if raw_lb.is_nan() || raw_ub.is_nan() {
            return None;
        }
        // Conservative hull if bounds cross within numerical tolerance (lb > ub by <= 1e-9).
        let lb = raw_lb.min(raw_ub);
        let ub = raw_lb.max(raw_ub);
        let a_lo = scratch.a_lo[j];
        let a_hi = scratch.a_hi[j];
        // Since min_{x in [lb, ub]} (a * x) is concave in `a`, its minimum over [a_lo, a_hi]
        // is attained at an endpoint. Both endpoints must be finite (rejects unbounded ambiguity).
        let lo_term = term_bound_down(a_lo, lb, ub)?;
        let hi_term = term_bound_down(a_hi, lb, ub)?;
        let term_lo = lo_term.min(hi_term);
        min_act_down = add_directed(min_act_down, term_lo, false);
        if !min_act_down.is_finite() {
            return None;
        }
    }

    crate::work::add((ray.len() + touched_nnz + scratch.touched.len()).max(1) as u64);

    let scale = 1.0 + b_up.abs().max(min_act_down.abs());
    let margin = CERT_REL_MARGIN * scale;
    let thresh = add_directed(b_up, margin, true);
    if min_act_down.is_finite() && thresh.is_finite() && min_act_down > thresh {
        Some(ray)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ColIdx;
    use crate::lp::{DualSimplexSolver, LpConfig, LpProblem, LpStatus};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    fn sparse_rho(entries: &[(usize, f64)]) -> SparseVec {
        let mut s = SparseVec::default();
        for &(i, v) in entries {
            s.push(i, v);
        }
        s
    }

    #[test]
    fn certifies_infeasible_lp_with_etas_without_certificate_refactorization() {
        // Build an LP where parent node solves with multiple pivots (leaving active FT etas),
        // then a warm-started child branch turns infeasible on the first pivot so the Farkas
        // certifier fires while `factor.num_etas() > 0` and avoids `RefactorCause::Certificate`.
        let vars = vec![
            Variable {
                name: "x0".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 10.0,
                obj: -3.0,
            },
            Variable {
                name: "x1".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 10.0,
                obj: -2.0,
            },
            Variable {
                name: "x2".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 10.0,
                obj: -1.0,
            },
        ];
        let rows = vec![
            ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 6.0,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            },
            ConstraintRow {
                name: "r1".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 8.0,
                cols: vec![ColIdx(1), ColIdx(2)],
                vals: vec![1.0, 2.0],
            },
            ConstraintRow {
                name: "r2".to_string(),
                sense: RowSense::Ge,
                lhs: 4.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(2)],
                vals: vec![1.0, 1.0],
            },
        ];
        let mip = MipProblem::new(
            "farkas_eta_fastpath".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        let cfg = LpConfig::default();

        let mut solver = DualSimplexSolver::new(&lp, true);
        let root = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &cfg);
        assert_eq!(root.status, LpStatus::Optimal);
        let _ = solver.take_telemetry();

        // Warm-start child 1 that pivots (accumulating live FT etas) into a tighter feasible basis.
        let mut child1_ub = lp.col_ub.clone();
        child1_ub[0] = 2.0;
        let sol1 = solver.solve_with_bounds(&lp.col_lb, &child1_ub, Some(&root.basis), &cfg);
        assert_eq!(sol1.status, LpStatus::Optimal);
        assert!(
            solver.factor.num_etas() > 0,
            "solver must carry active FT etas into the infeasible child solve"
        );
        let _ = solver.take_telemetry();

        // Child 2: x0 <= 2, x2 <= 1.5 violates r2 (x0 + x2 >= 4.0) -> infeasible!
        let mut child2_ub = child1_ub;
        child2_ub[2] = 1.5;
        let sol2 = solver.solve_with_bounds(&lp.col_lb, &child2_ub, Some(&sol1.basis), &cfg);
        assert_eq!(sol2.status, LpStatus::Infeasible);
        assert!(sol2.farkas_ray.is_some());
        let tel2 = solver.take_telemetry();
        assert_eq!(
            tel2.refactor_certificate, 0,
            "exact outward-rounded Farkas certifier must avoid RefactorCause::Certificate"
        );
        assert_eq!(tel2.refactor_basis_change, 0);
    }

    #[test]
    fn never_falsely_certifies_feasible_nearly_feasible_or_unbounded_lps() {
        // Feasible LP with tight zero-slack point x = (1, 1):
        //   r0: x0 + x1 <= 2.0
        //   r1: x0 + x1 >= 2.0
        //   0 <= x0 <= 1, 0 <= x1 <= 1
        let mip = MipProblem::new(
            "tight_feasible".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 0.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 0.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "r0".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 2.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "r1".to_string(),
                    sense: RowSense::Ge,
                    lhs: 2.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
            ],
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        let model = ScaledLpModel::from_lp_with_scaling(&lp, false);
        let mut scratch = FarkasScratch::default();

        // Exact zero-slack ray y = (+1, -1) gives min_act == b == 0 -> MUST reject.
        let rho_exact = sparse_rho(&[(0, -1.0), (1, 1.0)]);
        assert!(
            try_certify_farkas_infeasible(
                &model,
                &lp.col_lb,
                &lp.col_ub,
                &rho_exact,
                1.0,
                &mut scratch
            )
            .is_none()
        );

        // Perturbed ray mimicking eta rounding error on a feasible LP -> MUST reject.
        let rho_noisy = sparse_rho(&[(0, -1.0 - 1e-10), (1, 1.0)]);
        assert!(
            try_certify_farkas_infeasible(
                &model,
                &lp.col_lb,
                &lp.col_ub,
                &rho_noisy,
                1.0,
                &mut scratch
            )
            .is_none()
        );

        // Nearly-infeasible by 1e-12 (below 1e-9 margin) -> MUST reject so solver refactors.
        let near_lb = [1.0 + 1e-12, 1.0];
        let near_ub = [2.0, 2.0];
        let rho_r0 = sparse_rho(&[(0, -1.0)]);
        assert!(
            try_certify_farkas_infeasible(&model, &near_lb, &near_ub, &rho_r0, 1.0, &mut scratch)
                .is_none()
        );

        // Unbounded column with non-zero interval width from rounding error -> MUST reject!
        let lb_unbd = [0.0, f64::NEG_INFINITY];
        let ub_unbd = [1.0, f64::INFINITY];
        let rho_cancel = sparse_rho(&[(0, -1.0 / 3.0), (1, 1.0 / 3.0)]);
        assert!(
            try_certify_farkas_infeasible(
                &model,
                &lb_unbd,
                &ub_unbd,
                &rho_cancel,
                1.0,
                &mut scratch
            )
            .is_none()
        );

        // Wrong row sign (y_0 < 0 on `<=` row with lhs = -inf) -> MUST reject!
        let rho_wrong_side = sparse_rho(&[(0, 1.0)]);
        assert!(
            try_certify_farkas_infeasible(
                &model,
                &lp.col_lb,
                &lp.col_ub,
                &rho_wrong_side,
                1.0,
                &mut scratch
            )
            .is_none()
        );
    }

    #[test]
    fn handles_extreme_scaling_and_ranged_negative_rows_soundly() {
        // Extreme 1e8 / 1e-8 matrix scaling + ranged row + negative coefficients.
        //   r0 (ranged): -2e8 <= 1e8 * x0 - 1e-8 * x1 <= 1e8
        //   r1 (ranged):  2e8 <= 1e8 * x0 - 1e-8 * x1 <= 3e8
        // Bounds: -10 <= x0 <= 10, 0 <= x1 <= 1e6.
        // Clearly infeasible: r0 <= 1e8 while r1 >= 2e8!
        let mip = MipProblem::new(
            "extreme_scale_ranged".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Continuous,
                    lb: -10.0,
                    ub: 10.0,
                    obj: 1.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 1e6,
                    obj: -1.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "r0".to_string(),
                    sense: RowSense::Le,
                    lhs: -2e8,
                    rhs: 1e8,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1e8, -1e-8],
                },
                ConstraintRow {
                    name: "r1".to_string(),
                    sense: RowSense::Ge,
                    lhs: 2e8,
                    rhs: 3e8,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1e8, -1e-8],
                },
            ],
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        let model = ScaledLpModel::from_lp_with_scaling(&lp, true);
        let mut scratch = FarkasScratch::default();

        // Construct scaled rho such that unscaled y = (+1.0, -1.0):
        // y_r = (-leaving_sign) * rho[r] * row_scale[r] => with leaving_sign = -1.0,
        // rho[r] = y_r / row_scale[r].
        let rs = model.row_scale();
        let rho_valid = sparse_rho(&[(0, 1.0 / rs[0]), (1, -1.0 / rs[1])]);
        let cert = try_certify_farkas_infeasible(
            &model,
            &lp.col_lb,
            &lp.col_ub,
            &rho_valid,
            -1.0,
            &mut scratch,
        );
        assert!(
            cert.is_some(),
            "must certify infeasible extreme-scaled ranged LP"
        );

        // Now make r0 and r1 overlap (r0 rhs = 2.5e8 >= r1 lhs = 2e8) -> feasible at x0=2.2, x1=0!
        let mut lp_feas = lp;
        lp_feas.row_rhs[0] = 2.5e8;
        let model_feas = ScaledLpModel::from_lp_with_scaling(&lp_feas, true);
        let rs_f = model_feas.row_scale();
        let rho_same = sparse_rho(&[(0, 1.0 / rs_f[0]), (1, -1.0 / rs_f[1])]);
        assert!(
            try_certify_farkas_infeasible(
                &model_feas,
                &lp_feas.col_lb,
                &lp_feas.col_ub,
                &rho_same,
                -1.0,
                &mut scratch,
            )
            .is_none(),
            "must NEVER certify feasible extreme-scaled ranged LP"
        );
    }

    #[test]
    fn uses_tightened_node_bounds_not_root_model_bounds() {
        // Root LP is feasible (x0 in [0, 10], x0 >= 5), but node bounds tighten x0 <= 4 -> infeasible!
        let mip = MipProblem::new(
            "node_bounds_check".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![Variable {
                name: "x0".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 10.0,
                obj: 1.0,
            }],
            vec![ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Ge,
                lhs: 5.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0)],
                vals: vec![1.0],
            }],
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        let model = ScaledLpModel::from_lp_with_scaling(&lp, true);
        let mut scratch = FarkasScratch::default();
        let rs = model.row_scale();
        // Unscaled y_0 = -1.0 -> y_0 * x0 <= -5.0; with x0 <= 4, min_act = -4.0 > -5.0!
        let rho = sparse_rho(&[(0, -1.0 / rs[0])]);
        assert!(
            try_certify_farkas_infeasible(&model, &[0.0], &[10.0], &rho, -1.0, &mut scratch)
                .is_none()
        );
        assert!(
            try_certify_farkas_infeasible(&model, &[0.0], &[4.0], &rho, -1.0, &mut scratch)
                .is_some()
        );
    }
}
