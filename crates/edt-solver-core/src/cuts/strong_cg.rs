//! Letchford-Lodi (2002) Strong Chvátal-Gomory (`strong_cg`) cuts on certified tableau rows.
//!
//! Runs directly on the already-extracted simplex tableau rows from `gmi_tableau`, costing zero
//! extra LU factorizations or BTRAN solves. Applies strict outward rounding on both `f0` and
//! breakpoint indices so every generated inequality is valid for all feasible integer points.

use crate::cuts::gmi::{GlobalGmiGuard, GlobalNonbasicShift, resolve_global_nonbasic_shift};
use crate::cuts::gmi_tableau::{TableauRowCert, TableauScratch, gmi_gamma};
use crate::cuts::pool::{
    CutContext, DenseAcc, finalize_and_filter_cut_with_bounds, var_lb, var_ub,
};
use crate::cuts::{Cut, DROP_COEFF_TOL, GMI_FRAC_MIN};
use crate::lp::{Basis, VarStatus};

const MAX_STRONG_CG_K: usize = 20;
const STRONG_CG_BREAK_EPS: f64 = 1e-9;

#[derive(Clone, Copy)]
struct StrongCgParams {
    dir: f64,
    f0_dir: f64,
    f0_hi: f64,
    k: usize,
}

fn select_strong_cg_params(cert: TableauRowCert) -> Option<StrongCgParams> {
    let (dir, f0_dir) = if cert.f0 < 0.5 {
        (1.0, cert.f0)
    } else if cert.f0 > 0.5 {
        (-1.0, 1.0 - cert.f0)
    } else {
        return None;
    };
    if f0_dir < GMI_FRAC_MIN {
        return None;
    }
    let scg_resid = cert.row_err / f0_dir;
    if !scg_resid.is_finite() || scg_resid > 1e-4 {
        return None;
    }
    let f0_hi = f0_dir + cert.row_err;
    if !f0_hi.is_finite() || f0_hi > 0.5 - 1e-4 || f0_hi <= STRONG_CG_BREAK_EPS * 10.0 {
        return None;
    }
    let k_raw = (1.0 / (f0_hi - STRONG_CG_BREAK_EPS)).ceil();
    if !k_raw.is_finite() || k_raw < 3.0 {
        return None;
    }
    let k = (k_raw as usize).saturating_sub(1);
    if !(2..=MAX_STRONG_CG_K).contains(&k) {
        return None;
    }
    if ((k + 1) as f64) * f0_hi < 1.0 + STRONG_CG_BREAK_EPS {
        return None;
    }
    Some(StrongCgParams {
        dir,
        f0_dir,
        f0_hi,
        k,
    })
}

/// Computes the exact outward-rounded Strong CG coefficient `gamma >= 0` for a shifted
/// nonbasic term `a_bar * y_j` (`y_j >= 0`) in direction `params.dir`.
/// Returns `None` if a continuous variable has negative coefficient (breaking Strong CG validity)
/// or an unbounded integer variable sits within `unbdd_err` of an integer wrap boundary.
fn strong_cg_gamma(
    a_bar: f64,
    params: StrongCgParams,
    y_is_int: bool,
    unbdd_err: f64,
) -> Option<(f64, bool)> {
    let a_dir = params.dir * a_bar;
    if !a_dir.is_finite() {
        return None;
    }
    if !y_is_int {
        if a_dir - unbdd_err < 0.0 {
            return None;
        }
        let gamma = (a_dir.max(0.0) + unbdd_err * (1.0 + 1e-6)) / params.f0_dir;
        return gamma.is_finite().then_some((gamma, false));
    }

    let fj = a_dir - a_dir.floor();
    if unbdd_err > 0.0 && fj <= unbdd_err + STRONG_CG_BREAK_EPS {
        return None;
    }
    let (mut gamma, tightened) = if fj <= params.f0_hi + STRONG_CG_BREAK_EPS {
        (fj / params.f0_dir, false)
    } else {
        let fj_safe = fj - unbdd_err - STRONG_CG_BREAK_EPS;
        if fj_safe <= params.f0_hi {
            (fj / params.f0_dir, false)
        } else {
            let k_f = params.k as f64;
            let kp1 = (params.k + 1) as f64;
            let p_raw = ((k_f * (fj_safe - params.f0_hi)) / (1.0 - params.f0_hi)).floor();
            if !p_raw.is_finite() || p_raw < 0.0 {
                return None;
            }
            let p = ((p_raw as usize) + 1).min(params.k);
            let num = kp1 * fj - (p as f64);
            if num < 0.0 {
                return None;
            }
            let g = num / (kp1 * params.f0_dir);
            let g_gmi = gmi_gamma(
                a_bar,
                if params.dir > 0.0 {
                    params.f0_dir
                } else {
                    1.0 - params.f0_dir
                },
                true,
            );
            (g, g + 1e-9 < g_gmi)
        }
    };
    if unbdd_err > 0.0 {
        gamma += (unbdd_err / params.f0_dir) * (1.0 + 1e-6);
    }
    if !gamma.is_finite() || gamma < 0.0 {
        return None;
    }
    Some((gamma, tightened))
}

struct StrongCgAccum<'a> {
    col_lb: &'a [f64],
    col_ub: &'a [f64],
    params: StrongCgParams,
    cut_acc: &'a mut DenseAcc,
    cut_rhs: f64,
    total_relax: f64,
    any_tightened: bool,
}

fn accumulate_strong_cg_term(
    ctx: &CutContext<'_>,
    j: usize,
    a_bar: f64,
    bound_val: f64,
    is_lower: bool,
    unbdd_err: f64,
    acc: &mut StrongCgAccum<'_>,
) -> bool {
    if !bound_val.is_finite() {
        return false;
    }
    let lp = ctx.lp;
    let n = lp.num_cols;
    let y_is_int = if j < n {
        ctx.is_int[j] && (bound_val - bound_val.round()).abs() <= 1e-9
    } else {
        let r = j - n;
        r < ctx.orig_num_rows
            && ctx.row_is_int_slack[r]
            && (bound_val - bound_val.round()).abs() <= 1e-9
    };

    let Some((mut gamma, tightened)) = strong_cg_gamma(a_bar, acc.params, y_is_int, unbdd_err)
    else {
        return false;
    };
    let (lo, hi) = if j < n {
        (acc.col_lb[j], acc.col_ub[j])
    } else {
        let r = j - n;
        (lp.row_lhs[r], lp.row_rhs[r])
    };
    if gamma > 0.0 && (!lo.is_finite() || !hi.is_finite()) {
        gamma *= 1.0 + 16.0 * f64::EPSILON;
    }
    if !gamma.is_finite() || gamma < 0.0 {
        return false;
    }
    if tightened {
        acc.any_tightened = true;
    }
    if gamma == 0.0 {
        return true;
    }
    if gamma <= DROP_COEFF_TOL && lo.is_finite() && hi.is_finite() {
        let y_max = hi - lo;
        if !y_max.is_finite() || y_max < -1e-9 {
            return false;
        }
        let relax = gamma * y_max.max(0.0);
        let cushion = 4.0 * f64::EPSILON * (acc.cut_rhs.abs() + relax);
        acc.cut_rhs += relax + cushion;
        acc.total_relax += relax + cushion;
        return acc.total_relax < 1.0 - 1e-6;
    }

    let sign = if is_lower { -gamma } else { gamma };
    acc.cut_rhs += sign * bound_val;
    if j < n {
        acc.cut_acc.add(j, sign);
    } else {
        let r = j - n;
        for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
            acc.cut_acc.add(lp.row_cols[pos], sign * lp.row_vals[pos]);
        }
    }
    acc.cut_acc.idx.len() <= ctx.max_cut_nnz * 2
}

pub(super) fn build_strong_cg_cut_from_row(
    ctx: &CutContext<'_>,
    basis: &Basis,
    cert: TableauRowCert,
    scratch: &TableauScratch,
    cut_acc: &mut DenseAcc,
) -> Option<Cut> {
    let params = select_strong_cg_params(cert)?;
    let scg_resid = cert.row_err / params.f0_dir;
    cut_acc.clear();
    let mut acc = StrongCgAccum {
        col_lb: &ctx.lp.col_lb,
        col_ub: &ctx.lp.col_ub,
        params,
        cut_acc,
        cut_rhs: -1.0_f64 + scg_resid,
        total_relax: scg_resid,
        any_tightened: false,
    };

    for &j in &scratch.alpha.idx {
        let alpha = scratch.alpha.vals[j];
        if alpha == 0.0 {
            continue;
        }
        let (a_bar, bound_val, is_lower) = match basis.var_status[j] {
            VarStatus::AT_LOWER => (alpha, var_lb(ctx.lp, j), true),
            VarStatus::AT_UPPER => (-alpha, var_ub(ctx.lp, j), false),
            _ => return None,
        };
        let unbdd_err = scratch.unbounded_nb_err(ctx.lp, &ctx.lp.col_lb, &ctx.lp.col_ub, j);
        if !accumulate_strong_cg_term(ctx, j, a_bar, bound_val, is_lower, unbdd_err, &mut acc) {
            return None;
        }
    }

    if !acc.any_tightened || acc.cut_acc.idx.is_empty() || !acc.cut_rhs.is_finite() {
        return None;
    }
    ctx.finalize_cut(acc.cut_acc, acc.cut_rhs)
}

pub(super) fn build_global_strong_cg_cut_from_row(
    ctx: &CutContext<'_>,
    basis: &Basis,
    guard: &GlobalGmiGuard<'_>,
    cert: TableauRowCert,
    scratch: &TableauScratch,
    cut_acc: &mut DenseAcc,
) -> Option<Cut> {
    let params = select_strong_cg_params(cert)?;
    let inv_f = 1.0 / params.f0_dir;
    let scg_resid = cert.row_err * inv_f;
    cut_acc.clear();
    let mut acc = StrongCgAccum {
        col_lb: guard.global_lb,
        col_ub: guard.global_ub,
        params,
        cut_acc,
        cut_rhs: -1.0_f64 + scg_resid,
        total_relax: scg_resid,
        any_tightened: false,
    };

    for &j in &scratch.alpha.idx {
        let alpha = scratch.alpha.vals[j];
        if alpha == 0.0 {
            continue;
        }
        let (a_bar, bound_val, is_lower) =
            match resolve_global_nonbasic_shift(ctx, basis, guard, j, alpha) {
                GlobalNonbasicShift::Reject => return None,
                GlobalNonbasicShift::SkipGlobalFixed(fix_err) => {
                    let relax = fix_err * inv_f;
                    acc.cut_rhs += relax;
                    acc.total_relax += relax;
                    if acc.total_relax >= 1.0 - 1e-6 {
                        return None;
                    }
                    continue;
                }
                GlobalNonbasicShift::Shift {
                    a_bar,
                    bound_val,
                    is_lower,
                } => (a_bar, bound_val, is_lower),
            };
        let unbdd_err = scratch.unbounded_nb_err(ctx.lp, guard.global_lb, guard.global_ub, j);
        if !accumulate_strong_cg_term(ctx, j, a_bar, bound_val, is_lower, unbdd_err, &mut acc) {
            return None;
        }
    }

    if !acc.any_tightened || acc.cut_acc.idx.is_empty() || !acc.cut_rhs.is_finite() {
        return None;
    }
    finalize_and_filter_cut_with_bounds(
        guard.global_lb,
        guard.global_ub,
        ctx.primal,
        &acc.cut_acc.idx,
        &acc.cut_acc.vals,
        acc.cut_rhs,
        ctx.max_cut_nnz,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuts::gmi::separate_gmi_and_strong_cg_cuts;
    use crate::index::ColIdx;
    use crate::lp::{LpConfig, LpProblem, LpStatus, solve_lp};
    use crate::paranoia::DebugSolution;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    #[test]
    fn strong_cg_gamma_strictly_tightens_gmi_and_is_valid_exhaustively() {
        for &f0 in &[0.12, 0.21, 0.25, 0.334, 0.4, 0.49, 0.51, 0.6, 0.75, 0.88] {
            let cert = TableauRowCert { f0, row_err: 1e-9 };
            let params_opt = select_strong_cg_params(cert);
            assert!(
                params_opt.is_some(),
                "expected Strong CG params for f0={f0}"
            );
            let Some(params) = params_opt else {
                return;
            };
            let coeffs = [-1.59, -0.59, -0.29, 0.15, 0.41, 0.71, 0.85, 1.42];
            let mut gammas = Vec::with_capacity(coeffs.len());
            for &a in &coeffs {
                let res = strong_cg_gamma(a, params, true, 0.0);
                assert!(res.is_some(), "expected valid int gamma for a={a}, f0={f0}");
                if let Some((g, _)) = res {
                    gammas.push(g);
                }
            }

            if (f0 - 0.4).abs() < 1e-9 {
                let g_gmi = gmi_gamma(0.41, f0, true);
                let g_scg_opt = strong_cg_gamma(0.41, params, true, 0.0);
                assert!(g_scg_opt.is_some());
                if let Some((g_scg, tightened)) = g_scg_opt {
                    assert!(tightened);
                    assert!(
                        g_scg < g_gmi * 0.5,
                        "expected Strong CG ({g_scg}) << GMI ({g_gmi}) at f0=0.4, a=0.41"
                    );
                }
            }

            let b_bar = 2.0 + f0;
            let rhs_min = 1.0 - cert.row_err / params.f0_dir;
            for i0 in 0..coeffs.len() {
                for i1 in i0..coeffs.len() {
                    for y0 in 0..=4 {
                        for y1 in 0..=4 {
                            let rem =
                                b_bar - coeffs[i0] * f64::from(y0) - coeffs[i1] * f64::from(y1);
                            if (rem - rem.round()).abs() <= 1e-9 {
                                let lhs = gammas[i0] * f64::from(y0) + gammas[i1] * f64::from(y1);
                                assert!(
                                    lhs >= rhs_min - 1e-7,
                                    "Strong CG cut off integer point! f0={f0} k={} y=({y0},{y1}) a=({},{}) lhs={lhs} rhs={rhs_min}",
                                    params.k,
                                    coeffs[i0],
                                    coeffs[i1]
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn strong_cg_rejects_negative_continuous_and_handles_positive_continuous() {
        let cert = TableauRowCert {
            f0: 0.4,
            row_err: 0.0,
        };
        let params_opt = select_strong_cg_params(cert);
        assert!(params_opt.is_some());
        let Some(params) = params_opt else {
            return;
        };
        assert!(strong_cg_gamma(-0.1, params, false, 0.0).is_none());
        let pos_opt = strong_cg_gamma(0.5, params, false, 0.0);
        assert!(pos_opt.is_some());
        if let Some((g_pos, tight)) = pos_opt {
            assert!(!tight);
            assert!((g_pos - 0.5 / 0.4).abs() < 1e-12);
        }

        let cert_hi = TableauRowCert {
            f0: 0.6,
            row_err: 0.0,
        };
        let params_hi_opt = select_strong_cg_params(cert_hi);
        assert!(params_hi_opt.is_some());
        let Some(params_hi) = params_hi_opt else {
            return;
        };
        assert!(strong_cg_gamma(0.1, params_hi, false, 0.0).is_none());
        let neg_opt = strong_cg_gamma(-0.5, params_hi, false, 0.0);
        assert!(neg_opt.is_some());
        if let Some((g_neg, _)) = neg_opt {
            assert!((g_neg - 0.5 / 0.4).abs() < 1e-12);
        }
    }

    #[test]
    fn strong_cg_handles_edge_breakpoints_and_unbounded_error_safely() {
        let cert = TableauRowCert {
            f0: 1.0 / 3.0,
            row_err: 0.0,
        };
        let params_opt = select_strong_cg_params(cert);
        assert!(params_opt.is_some());
        let Some(params) = params_opt else {
            return;
        };
        assert!(
            params.k >= 3,
            "expected safe k >= 3 at f0=1/3, got {}",
            params.k
        );

        assert!(strong_cg_gamma(2.0 + 1e-10, params, true, 1e-9).is_none());
        let exact_opt = strong_cg_gamma(0.75, params, true, 0.0);
        let unbdd_opt = strong_cg_gamma(0.75, params, true, 1e-6);
        assert!(exact_opt.is_some() && unbdd_opt.is_some());
        if let (Some((g_exact, _)), Some((g_unbdd, _))) = (exact_opt, unbdd_opt) {
            assert!(g_unbdd > g_exact);
        }
    }

    #[test]
    fn strong_cg_on_general_bounds_mip_separates_valid_cuts_without_cutting_feasible_solutions() {
        // General-bound pure-integer MIP with fractional LP optimum and negative coefficients:
        // min -x0 + 2 x1 + 2 x2 + 2 x3
        // s.t. 5 x0 + 2 x1 + 4 x2 - 3 x3 = 12,  x0 in [0, 5], x1 in [1, 4], x2 in [0, 3], x3 in [-1, 2]
        // At LP opt: x1=1, x2=0, x3=-1 => 5 x0 = 12 - 2 - 3 = 7 => x0 = 1.4 (f0 = 0.4, k = 2).
        // Nonbasic shifts: y1 = x1 - 1 (a=0.4), y2 = x2 (a=0.8), y3 = x3 + 1 (a=-0.6, f=0.4) -> also test a=0.41/0.71.
        let prob = MipProblem::new(
            "scg_gen_bounds".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".into(),
                    obj: -10.0,
                    lb: 0.0,
                    ub: 5.0,
                    var_type: VarType::Integer,
                },
                Variable {
                    name: "x1".into(),
                    obj: 5.0,
                    lb: 1.0,
                    ub: 4.0,
                    var_type: VarType::Integer,
                },
                Variable {
                    name: "x2".into(),
                    obj: 5.0,
                    lb: 0.0,
                    ub: 3.0,
                    var_type: VarType::Integer,
                },
                Variable {
                    name: "x3".into(),
                    obj: 5.0,
                    lb: -1.0,
                    ub: 2.0,
                    var_type: VarType::Integer,
                },
            ],
            vec![ConstraintRow {
                name: "r0".into(),
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(3)],
                vals: vec![100.0, 45.0, 74.0, -27.0],
                sense: RowSense::Eq,
                lhs: 136.0,
                rhs: 136.0,
            }],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let sol = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol.status, LpStatus::Optimal);
        let is_int = vec![true; 4];
        let is_bin = vec![false; 4];
        let row_is_int_slack = vec![true];
        let vubs = vec![None; 4];
        let ctx = CutContext {
            lp: &lp,
            primal: &sol.primal,
            is_int: &is_int,
            is_bin: &is_bin,
            row_is_int_slack: &row_is_int_slack,
            vubs: &vubs,
            orig_num_rows: 1,
            max_cut_nnz: 10,
        };
        let mut cuts = Vec::new();
        separate_gmi_and_strong_cg_cuts(&ctx, &sol.basis, true, &mut cuts);
        let scg_cuts: Vec<&Cut> = cuts
            .iter()
            .filter(|c| c.family == crate::toggles::Component::StrongCg.as_str())
            .collect();
        assert!(!scg_cuts.is_empty(), "expected at least one strong_cg cut");

        // Enumerate EVERY feasible integer solution in the box and verify via DebugSolution!
        let mut checked = 0usize;
        for x0 in 0..=5 {
            for x1 in 1..=4 {
                for x2 in 0..=3 {
                    for x3 in -1..=2 {
                        if 100 * x0 + 45 * x1 + 74 * x2 - 27 * x3 == 136 {
                            checked += 1;
                            let pt =
                                vec![f64::from(x0), f64::from(x1), f64::from(x2), f64::from(x3)];
                            let dbg = DebugSolution::new(pt, 1e-6);
                            for cut in &scg_cuts {
                                let cols: Vec<ColIdx> =
                                    cut.cols.iter().map(|&c| ColIdx(c as u32)).collect();
                                dbg.check_le_cut(&cols, &cut.vals, cut.rhs, "strong_cg_unit");
                            }
                        }
                    }
                }
            }
        }
        assert!(checked >= 1, "expected feasible integer solutions in box");
    }
}
