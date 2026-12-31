//! Gomory Mixed-Integer (GMI) tableau cutting-plane separator.

use crate::cuts::gmi_tableau::{
    TableauExtractSpec, TableauRowCert, TableauScratch, extract_tableau_row, gmi_gamma,
};
use crate::cuts::pool::{
    CutContext, DenseAcc, finalize_and_filter_cut_with_bounds, var_lb, var_ub,
};
use crate::cuts::strong_cg::{build_global_strong_cg_cut_from_row, build_strong_cg_cut_from_row};
use crate::cuts::{Cut, CutScope, GMI_FRAC_MAX, GMI_FRAC_MIN, GlobalCut};
use crate::lp::lu::{BasisFactor, SparseVec};
use crate::lp::{Basis, LpProblem, VarStatus};
use crate::toggles::Component;

pub(super) struct GlobalGmiGuard<'a> {
    pub(super) global_lb: &'a [f64],
    pub(super) global_ub: &'a [f64],
    pub(super) node_lb: &'a [f64],
    pub(super) node_ub: &'a [f64],
    pub(super) row_scopes: &'a [CutScope],
    pub(super) base_scope: CutScope,
    pub(super) cur_inc_min_obj: Option<f64>,
    pub(super) max_frac_rows: usize,
}

type FracRow = (usize, usize, f64);

fn collect_frac_rows_and_factorize(
    ctx: &CutContext<'_>,
    basis: &Basis,
    max_frac_rows: usize,
) -> Option<(Vec<FracRow>, BasisFactor)> {
    let n = ctx.lp.num_cols;
    let m = ctx.lp.num_rows;
    let mut frac_rows: Vec<FracRow> = Vec::new();
    for (p, &v) in basis.basic_vars.iter().enumerate() {
        if v < n && ctx.is_int[v] {
            let x = ctx.primal[v];
            let f0 = x - x.floor();
            if (GMI_FRAC_MIN..=GMI_FRAC_MAX).contains(&f0) {
                frac_rows.push((p, v, f0.min(1.0 - f0)));
            }
        }
    }
    crate::work::add((m + frac_rows.len()).max(1) as u64);
    if frac_rows.is_empty() {
        return None;
    }

    frac_rows.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.1.cmp(&b.1)));
    frac_rows.truncate(max_frac_rows);

    let mut factor = BasisFactor::new(m);
    let fac_res = factor.factorize_exact(m, |pos, col_out| {
        let v = basis.basic_vars[pos];
        if v < n {
            for idx in ctx.lp.col_starts[v]..ctx.lp.col_starts[v + 1] {
                col_out.push((ctx.lp.col_rows[idx], ctx.lp.col_vals[idx]));
            }
        } else {
            col_out.push((v - n, -1.0));
        }
    });
    if !fac_res.singular_cols.is_empty() {
        crate::work::add((m + ctx.lp.row_vals.len() / 2).max(1) as u64);
        return None;
    }
    Some((frac_rows, factor))
}

#[derive(Clone, Copy)]
struct GmiTerm {
    j: usize,
    a_bar: f64,
    bound_val: f64,
    is_lower: bool,
    unbdd_err: f64,
}

struct GmiAccum<'a> {
    col_lb: &'a [f64],
    col_ub: &'a [f64],
    f0: f64,
    cut_acc: &'a mut DenseAcc,
    cut_rhs: f64,
    total_relax: f64,
}

fn try_relax_tiny_gmi_term(
    lp: &LpProblem,
    j: usize,
    gamma: f64,
    acc: &mut GmiAccum<'_>,
) -> Option<bool> {
    if gamma > crate::cuts::DROP_COEFF_TOL {
        return None;
    }
    let (lo, hi) = if j < lp.num_cols {
        (acc.col_lb[j], acc.col_ub[j])
    } else {
        let r = j - lp.num_cols;
        (lp.row_lhs[r], lp.row_rhs[r])
    };
    if !lo.is_finite() || !hi.is_finite() {
        return None;
    }
    let y_max = hi - lo;
    if !y_max.is_finite() || y_max < -1e-9 {
        return Some(false);
    }
    let relax = gamma * y_max.max(0.0);
    if !relax.is_finite() {
        return Some(false);
    }
    let cushion = 4.0 * f64::EPSILON * (acc.cut_rhs.abs() + relax);
    acc.cut_rhs += relax + cushion;
    acc.total_relax += relax + cushion;
    Some(acc.total_relax < 1.0 - 1e-6)
}

fn accumulate_gmi_term(ctx: &CutContext<'_>, term: GmiTerm, acc: &mut GmiAccum<'_>) -> bool {
    let GmiTerm {
        j,
        a_bar,
        bound_val,
        is_lower,
        unbdd_err,
    } = term;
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

    let mut gamma = gmi_gamma(a_bar, acc.f0, y_is_int);
    if unbdd_err > 0.0 {
        gamma += (unbdd_err / acc.f0.min(1.0 - acc.f0)) * (1.0 + 1e-6);
    }
    if gamma > 0.0 {
        let (lo, hi) = if j < n {
            (acc.col_lb[j], acc.col_ub[j])
        } else {
            let r = j - n;
            (lp.row_lhs[r], lp.row_rhs[r])
        };
        if !lo.is_finite() || !hi.is_finite() {
            gamma *= 1.0 + 16.0 * f64::EPSILON;
        }
    }
    if !gamma.is_finite() || gamma < 0.0 {
        return false;
    }
    if gamma == 0.0 {
        return true;
    }
    if let Some(keep_going) = try_relax_tiny_gmi_term(lp, j, gamma, acc) {
        return keep_going;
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

#[cfg(test)]
pub(super) fn separate_gmi_cuts(ctx: &CutContext<'_>, basis: &Basis, out: &mut Vec<Cut>) {
    separate_gmi_and_strong_cg_cuts(ctx, basis, false, out);
}

pub(super) fn separate_gmi_and_strong_cg_cuts(
    ctx: &CutContext<'_>,
    basis: &Basis,
    enable_strong_cg: bool,
    out: &mut Vec<Cut>,
) {
    let n = ctx.lp.num_cols;
    let m = ctx.lp.num_rows;
    if basis.basic_vars.len() != m || basis.var_status.len() != n + m {
        return;
    }
    let Some((frac_rows, mut factor)) = collect_frac_rows_and_factorize(ctx, basis, 60) else {
        return;
    };

    let mut rho = SparseVec::default();
    let mut scratch = TableauScratch::new(n, m);
    let mut cut_acc = DenseAcc::new(n);
    let mut work = (m + ctx.lp.row_vals.len() / 2).max(1) as u64;

    for (p, v_p, _) in frac_rows {
        let x_p = ctx.primal[v_p];
        factor.btran_unit_exact(p, &mut rho);
        work = work.saturating_add(rho.indices.len() as u64 + 1);
        if rho.is_empty() {
            continue;
        }
        let spec = TableauExtractSpec {
            lp: ctx.lp,
            basis,
            col_lb: &ctx.lp.col_lb,
            col_ub: &ctx.lp.col_ub,
            node_lb: &ctx.lp.col_lb,
            node_ub: &ctx.lp.col_ub,
            target_pos: p,
            target_primal: x_p,
            include_fixed_structural: false,
        };
        let Some(cert) = extract_tableau_row(&spec, &rho, &mut scratch) else {
            continue;
        };
        work = work.saturating_add(scratch.alpha.idx.len() as u64 + 1);
        if let Some(mut cut) = build_gmi_cut_from_row(ctx, basis, cert, &scratch, &mut cut_acc) {
            cut.family = Component::Gmi.as_str();
            work = work.saturating_add(cut.cols.len() as u64 + 1);
            out.push(cut);
        }
        if enable_strong_cg
            && let Some(mut cut) =
                build_strong_cg_cut_from_row(ctx, basis, cert, &scratch, &mut cut_acc)
        {
            cut.family = Component::StrongCg.as_str();
            work = work.saturating_add(cut.cols.len() as u64 + 1);
            out.push(cut);
        }
    }
    crate::work::add(work);
}

fn build_gmi_cut_from_row(
    ctx: &CutContext<'_>,
    basis: &Basis,
    cert: TableauRowCert,
    scratch: &TableauScratch,
    cut_acc: &mut DenseAcc,
) -> Option<Cut> {
    let f0 = cert.f0;
    let gmi_resid = cert.row_err / f0.min(1.0 - f0);
    if !gmi_resid.is_finite() || gmi_resid > 1e-4 {
        return None;
    }
    cut_acc.clear();
    let mut acc = GmiAccum {
        col_lb: &ctx.lp.col_lb,
        col_ub: &ctx.lp.col_ub,
        f0,
        cut_acc,
        cut_rhs: -1.0_f64 + gmi_resid,
        total_relax: gmi_resid,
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
        if !accumulate_gmi_term(
            ctx,
            GmiTerm {
                j,
                a_bar,
                bound_val,
                is_lower,
                unbdd_err,
            },
            &mut acc,
        ) {
            return None;
        }
    }

    let cut_rhs = acc.cut_rhs;
    if acc.cut_acc.idx.is_empty() || !cut_rhs.is_finite() {
        return None;
    }
    ctx.finalize_cut(acc.cut_acc, cut_rhs)
}

#[cfg(test)]
pub(super) fn separate_gmi_cuts_global_certified(
    ctx: &CutContext<'_>,
    basis: &Basis,
    guard: &GlobalGmiGuard<'_>,
    out: &mut Vec<GlobalCut>,
) {
    separate_gmi_and_strong_cg_global_certified(ctx, basis, guard, false, out);
}

pub(super) fn separate_gmi_and_strong_cg_global_certified(
    ctx: &CutContext<'_>,
    basis: &Basis,
    guard: &GlobalGmiGuard<'_>,
    enable_strong_cg: bool,
    out: &mut Vec<GlobalCut>,
) {
    let n = ctx.lp.num_cols;
    let m = ctx.lp.num_rows;
    if basis.basic_vars.len() != m
        || basis.var_status.len() != n + m
        || guard.global_lb.len() != n
        || guard.global_ub.len() != n
        || guard.node_lb.len() != n
        || guard.node_ub.len() != n
        || guard.row_scopes.len() != m
        || !guard.base_scope.is_global_repository_eligible()
        || !guard.base_scope.is_valid_for_cutoff(guard.cur_inc_min_obj)
        || guard.max_frac_rows == 0
    {
        return;
    }

    let Some((frac_rows, mut factor)) =
        collect_frac_rows_and_factorize(ctx, basis, guard.max_frac_rows)
    else {
        return;
    };

    let mut rho = SparseVec::default();
    let mut scratch = TableauScratch::new(n, m);
    let mut cut_acc = DenseAcc::new(n);
    let mut work = (m + ctx.lp.row_vals.len() / 2).max(1) as u64;

    for (p, v_p, _) in frac_rows {
        let x_p = ctx.primal[v_p];
        factor.btran_unit_exact(p, &mut rho);
        work = work.saturating_add(rho.indices.len() as u64 + 1);
        let Some(row_scope) = certify_tableau_row_scopes(ctx.lp, basis, &rho, guard) else {
            continue;
        };
        let spec = TableauExtractSpec {
            lp: ctx.lp,
            basis,
            col_lb: guard.global_lb,
            col_ub: guard.global_ub,
            node_lb: guard.node_lb,
            node_ub: guard.node_ub,
            target_pos: p,
            target_primal: x_p,
            include_fixed_structural: true,
        };
        let Some(cert) = extract_tableau_row(&spec, &rho, &mut scratch) else {
            continue;
        };
        work = work.saturating_add(scratch.alpha.idx.len() as u64 + 1);
        if let Some(mut cut) =
            build_global_gmi_cut_from_row(ctx, basis, guard, cert, &scratch, &mut cut_acc)
        {
            cut.family = Component::Gmi.as_str();
            work = work.saturating_add(cut.cols.len() as u64 + 1);
            if let Some(gc) = GlobalCut::try_certify(cut, row_scope) {
                out.push(gc);
            }
        }
        if enable_strong_cg
            && let Some(mut cut) =
                build_global_strong_cg_cut_from_row(ctx, basis, guard, cert, &scratch, &mut cut_acc)
        {
            cut.family = Component::StrongCg.as_str();
            work = work.saturating_add(cut.cols.len() as u64 + 1);
            if let Some(gc) = GlobalCut::try_certify(cut, row_scope) {
                out.push(gc);
            }
        }
    }
    crate::work::add(work);
}

fn certify_tableau_row_scopes(
    lp: &LpProblem,
    basis: &Basis,
    rho: &SparseVec,
    guard: &GlobalGmiGuard<'_>,
) -> Option<CutScope> {
    if rho.is_empty() {
        return None;
    }
    let n = lp.num_cols;
    let mut scope = guard.base_scope;
    for (&r, &rho_r) in rho.indices.iter().zip(rho.values.iter()) {
        if rho_r == 0.0 {
            continue;
        }
        if basis.var_status[n + r] == VarStatus::FIXED {
            let lhs = lp.row_lhs[r];
            let rhs = lp.row_rhs[r];
            if !lhs.is_finite()
                || !rhs.is_finite()
                || (rhs - lhs).abs() > 1e-9
                || rho_r.abs() * (rhs - lhs).abs() > 1e-12
            {
                return None;
            }
        }
        scope = scope.intersect(guard.row_scopes[r])?;
    }
    if !scope.is_valid_for_cutoff(guard.cur_inc_min_obj) {
        return None;
    }
    Some(scope)
}

pub(super) enum GlobalNonbasicShift {
    Reject,
    SkipGlobalFixed(f64),
    Shift {
        a_bar: f64,
        bound_val: f64,
        is_lower: bool,
    },
}

fn bound_match_ok(alpha: f64, node_b: f64, global_b: f64, x: f64) -> bool {
    let b_diff = (node_b - global_b).abs();
    let x_diff = (x - global_b).abs();
    global_b.is_finite()
        && b_diff <= 1e-9
        && alpha.abs() * b_diff <= 1e-12
        && x_diff <= 1e-6
        && alpha.abs() * x_diff <= 1e-6
}

pub(super) fn resolve_global_nonbasic_shift(
    ctx: &CutContext<'_>,
    basis: &Basis,
    guard: &GlobalGmiGuard<'_>,
    j: usize,
    alpha: f64,
) -> GlobalNonbasicShift {
    let n = ctx.lp.num_cols;
    if j >= n {
        return match basis.var_status[j] {
            VarStatus::AT_LOWER => GlobalNonbasicShift::Shift {
                a_bar: alpha,
                bound_val: var_lb(ctx.lp, j),
                is_lower: true,
            },
            VarStatus::AT_UPPER => GlobalNonbasicShift::Shift {
                a_bar: -alpha,
                bound_val: var_ub(ctx.lp, j),
                is_lower: false,
            },
            _ => GlobalNonbasicShift::Reject,
        };
    }
    let g_lb = guard.global_lb[j];
    let g_ub = guard.global_ub[j];
    let n_lb = guard.node_lb[j];
    let n_ub = guard.node_ub[j];
    let x = ctx.primal[j];
    match basis.var_status[j] {
        VarStatus::AT_LOWER => {
            if bound_match_ok(alpha, n_lb, g_lb, x) {
                GlobalNonbasicShift::Shift {
                    a_bar: alpha,
                    bound_val: g_lb,
                    is_lower: true,
                }
            } else {
                GlobalNonbasicShift::Reject
            }
        }
        VarStatus::AT_UPPER => {
            if bound_match_ok(alpha, n_ub, g_ub, x) {
                GlobalNonbasicShift::Shift {
                    a_bar: -alpha,
                    bound_val: g_ub,
                    is_lower: false,
                }
            } else {
                GlobalNonbasicShift::Reject
            }
        }
        VarStatus::FIXED => {
            if (n_ub - n_lb).abs() > 1e-9 {
                return GlobalNonbasicShift::Reject;
            }
            let fix_err = alpha.abs() * (g_ub - g_lb).abs();
            if g_lb.is_finite()
                && g_ub.is_finite()
                && (g_ub - g_lb).abs() <= 1e-9
                && fix_err <= 1e-12
                && bound_match_ok(alpha, n_lb, g_lb, x)
            {
                GlobalNonbasicShift::SkipGlobalFixed(fix_err)
            } else if bound_match_ok(alpha, n_lb, g_lb, x) {
                GlobalNonbasicShift::Shift {
                    a_bar: alpha,
                    bound_val: g_lb,
                    is_lower: true,
                }
            } else if bound_match_ok(alpha, n_ub, g_ub, x) {
                GlobalNonbasicShift::Shift {
                    a_bar: -alpha,
                    bound_val: g_ub,
                    is_lower: false,
                }
            } else {
                GlobalNonbasicShift::Reject
            }
        }
        _ => GlobalNonbasicShift::Reject,
    }
}

fn build_global_gmi_cut_from_row(
    ctx: &CutContext<'_>,
    basis: &Basis,
    guard: &GlobalGmiGuard<'_>,
    cert: TableauRowCert,
    scratch: &TableauScratch,
    cut_acc: &mut DenseAcc,
) -> Option<Cut> {
    let f0 = cert.f0;
    let inv_f = 1.0 / f0.min(1.0 - f0);
    let gmi_resid = cert.row_err * inv_f;
    if !gmi_resid.is_finite() || gmi_resid > 1e-4 {
        return None;
    }
    cut_acc.clear();
    let mut acc = GmiAccum {
        col_lb: guard.global_lb,
        col_ub: guard.global_ub,
        f0,
        cut_acc,
        cut_rhs: -1.0_f64 + gmi_resid,
        total_relax: gmi_resid,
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
        if !accumulate_gmi_term(
            ctx,
            GmiTerm {
                j,
                a_bar,
                bound_val,
                is_lower,
                unbdd_err,
            },
            &mut acc,
        ) {
            return None;
        }
    }

    let cut_rhs = acc.cut_rhs;
    if acc.cut_acc.idx.is_empty() || !cut_rhs.is_finite() {
        return None;
    }
    finalize_and_filter_cut_with_bounds(
        guard.global_lb,
        guard.global_ub,
        ctx.primal,
        &acc.cut_acc.idx,
        &acc.cut_acc.vals,
        cut_rhs,
        ctx.max_cut_nnz,
    )
}
