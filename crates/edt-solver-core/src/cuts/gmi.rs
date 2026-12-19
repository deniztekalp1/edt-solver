//! Gomory Mixed-Integer (GMI) tableau cutting-plane separator.

use crate::cuts::pool::{
    CutContext, DenseAcc, finalize_and_filter_cut_with_bounds, var_lb, var_ub,
};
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
    let mut frac_rows: Vec<(usize, usize, f64)> = Vec::new();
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
    let fac_res = factor.factorize(m, |pos, col_out| {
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

fn extract_tableau_row(
    lp: &LpProblem,
    basis: &Basis,
    rho: &SparseVec,
    include_fixed_structural: bool,
    alpha_acc: &mut DenseAcc,
) -> bool {
    let n = lp.num_cols;
    alpha_acc.clear();

    for (&r, &rho_r) in rho.indices.iter().zip(rho.values.iter()) {
        if !rho_r.is_finite() || rho_r.abs() > 1e8 {
            return false;
        }
        for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
            let c = lp.row_cols[pos];
            let status = basis.var_status[c];
            if status.is_basic() {
                continue;
            }
            let contrib = rho_r * lp.row_vals[pos];
            if include_fixed_structural || status.is_nb_active() {
                alpha_acc.add(c, contrib);
            } else if status == VarStatus::FIXED {
                let width = (lp.col_ub[c] - lp.col_lb[c]).abs();
                if !lp.col_lb[c].is_finite()
                    || !lp.col_ub[c].is_finite()
                    || contrib.abs() * width > 1e-12
                {
                    return false;
                }
            }
        }
        let logical = n + r;
        let lstatus = basis.var_status[logical];
        if lstatus.is_nb_active() {
            alpha_acc.add(logical, -rho_r);
        } else if lstatus == VarStatus::FIXED {
            let width = (lp.row_rhs[r] - lp.row_lhs[r]).abs();
            if !lp.row_lhs[r].is_finite()
                || !lp.row_rhs[r].is_finite()
                || rho_r.abs() * width > 1e-12
            {
                return false;
            }
        }
    }

    for &j in &alpha_acc.idx {
        let a = alpha_acc.vals[j];
        if !a.is_finite() || a.abs() > 1e7 || (basis.var_status[j] == VarStatus::ZERO && a != 0.0) {
            return false;
        }
    }
    true
}

#[derive(Clone, Copy)]
struct GmiTerm {
    j: usize,
    a_bar: f64,
    bound_val: f64,
    is_lower: bool,
}

fn gmi_gamma(a_bar: f64, f0: f64, y_is_int: bool) -> f64 {
    if y_is_int {
        let dist_to_int = a_bar - a_bar.round();
        if dist_to_int == 0.0 {
            0.0
        } else if dist_to_int > 0.0 {
            if dist_to_int <= f0 {
                dist_to_int / f0
            } else {
                (1.0 - dist_to_int) / (1.0 - f0)
            }
        } else {
            let one_minus_fj = -dist_to_int;
            let fj = 1.0 - one_minus_fj;
            if fj <= f0 {
                fj / f0
            } else {
                one_minus_fj / (1.0 - f0)
            }
        }
    } else if a_bar >= 0.0 {
        a_bar / f0
    } else {
        -a_bar / (1.0 - f0)
    }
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

    let gamma = gmi_gamma(a_bar, acc.f0, y_is_int);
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
    gamma <= crate::cuts::DROP_COEFF_TOL || acc.cut_acc.idx.len() <= ctx.max_cut_nnz * 2
}

pub(super) fn separate_gmi_cuts(ctx: &CutContext<'_>, basis: &Basis, out: &mut Vec<Cut>) {
    let n = ctx.lp.num_cols;
    let m = ctx.lp.num_rows;
    if basis.basic_vars.len() != m || basis.var_status.len() != n + m {
        return;
    }
    let Some((frac_rows, mut factor)) = collect_frac_rows_and_factorize(ctx, basis, 60) else {
        return;
    };

    let mut rho = SparseVec::default();
    let mut alpha_acc = DenseAcc::new(n + m);
    let mut cut_acc = DenseAcc::new(n);
    let mut work = (m + ctx.lp.row_vals.len() / 2).max(1) as u64;

    for (p, v_p, _) in frac_rows {
        let x_p = ctx.primal[v_p];
        let f0 = x_p - x_p.floor();
        if !(GMI_FRAC_MIN..=GMI_FRAC_MAX).contains(&f0) {
            continue;
        }
        factor.btran_unit(p, &mut rho);
        work = work.saturating_add(rho.indices.len() as u64 + 1);
        if rho.is_empty() || !extract_tableau_row(ctx.lp, basis, &rho, false, &mut alpha_acc) {
            continue;
        }
        work = work.saturating_add(alpha_acc.idx.len() as u64 + 1);
        if let Some(cut) = build_gmi_cut_from_row(ctx, basis, f0, &alpha_acc, &mut cut_acc) {
            work = work.saturating_add(cut.cols.len() as u64 + 1);
            out.push(cut);
        }
    }
    crate::work::add(work);
}

fn build_gmi_cut_from_row(
    ctx: &CutContext<'_>,
    basis: &Basis,
    f0: f64,
    alpha_acc: &DenseAcc,
    cut_acc: &mut DenseAcc,
) -> Option<Cut> {
    cut_acc.clear();
    let mut acc = GmiAccum {
        col_lb: &ctx.lp.col_lb,
        col_ub: &ctx.lp.col_ub,
        f0,
        cut_acc,
        cut_rhs: -1.0_f64,
        total_relax: 0.0_f64,
    };

    for &j in &alpha_acc.idx {
        let alpha = alpha_acc.vals[j];
        if alpha == 0.0 {
            continue;
        }
        let (a_bar, bound_val, is_lower) = match basis.var_status[j] {
            VarStatus::AT_LOWER => (alpha, var_lb(ctx.lp, j), true),
            VarStatus::AT_UPPER => (-alpha, var_ub(ctx.lp, j), false),
            _ => return None,
        };
        if !accumulate_gmi_term(
            ctx,
            GmiTerm {
                j,
                a_bar,
                bound_val,
                is_lower,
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

pub(super) fn separate_gmi_cuts_global_certified(
    ctx: &CutContext<'_>,
    basis: &Basis,
    guard: &GlobalGmiGuard<'_>,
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
    let mut alpha_acc = DenseAcc::new(n + m);
    let mut cut_acc = DenseAcc::new(n);
    let mut work = (m + ctx.lp.row_vals.len() / 2).max(1) as u64;

    for (p, v_p, _) in frac_rows {
        let x_p = ctx.primal[v_p];
        let f0 = x_p - x_p.floor();
        if !(GMI_FRAC_MIN..=GMI_FRAC_MAX).contains(&f0) {
            continue;
        }
        factor.btran_unit(p, &mut rho);
        work = work.saturating_add(rho.indices.len() as u64 + 1);
        let Some(row_scope) = certify_tableau_row_scopes(ctx.lp, basis, &rho, guard) else {
            continue;
        };
        if !extract_tableau_row(ctx.lp, basis, &rho, true, &mut alpha_acc) {
            continue;
        }
        work = work.saturating_add(alpha_acc.idx.len() as u64 + 1);
        if let Some(mut cut) =
            build_global_gmi_cut_from_row(ctx, basis, guard, f0, &alpha_acc, &mut cut_acc)
        {
            cut.family = Component::Gmi.as_str();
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

enum GlobalNonbasicShift {
    Reject,
    SkipGlobalFixed,
    Shift {
        a_bar: f64,
        bound_val: f64,
        is_lower: bool,
    },
}

fn resolve_global_nonbasic_shift(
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
            if g_lb.is_finite() && (n_lb - g_lb).abs() <= 1e-9 && (x - g_lb).abs() <= 1e-6 {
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
            if g_ub.is_finite() && (n_ub - g_ub).abs() <= 1e-9 && (x - g_ub).abs() <= 1e-6 {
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
            if g_lb.is_finite()
                && g_ub.is_finite()
                && (g_ub - g_lb).abs() <= 1e-9
                && alpha.abs() * (g_ub - g_lb).abs() <= 1e-12
                && (n_lb - g_lb).abs() <= 1e-9
                && (x - g_lb).abs() <= 1e-6
            {
                GlobalNonbasicShift::SkipGlobalFixed
            } else if g_lb.is_finite() && (n_lb - g_lb).abs() <= 1e-9 && (x - g_lb).abs() <= 1e-6 {
                GlobalNonbasicShift::Shift {
                    a_bar: alpha,
                    bound_val: g_lb,
                    is_lower: true,
                }
            } else if g_ub.is_finite() && (n_ub - g_ub).abs() <= 1e-9 && (x - g_ub).abs() <= 1e-6 {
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
    f0: f64,
    alpha_acc: &DenseAcc,
    cut_acc: &mut DenseAcc,
) -> Option<Cut> {
    cut_acc.clear();
    let mut acc = GmiAccum {
        col_lb: guard.global_lb,
        col_ub: guard.global_ub,
        f0,
        cut_acc,
        cut_rhs: -1.0_f64,
        total_relax: 0.0_f64,
    };

    for &j in &alpha_acc.idx {
        let alpha = alpha_acc.vals[j];
        if alpha == 0.0 {
            continue;
        }
        let (a_bar, bound_val, is_lower) =
            match resolve_global_nonbasic_shift(ctx, basis, guard, j, alpha) {
                GlobalNonbasicShift::Reject => return None,
                GlobalNonbasicShift::SkipGlobalFixed => continue,
                GlobalNonbasicShift::Shift {
                    a_bar,
                    bound_val,
                    is_lower,
                } => (a_bar, bound_val, is_lower),
            };
        if !accumulate_gmi_term(
            ctx,
            GmiTerm {
                j,
                a_bar,
                bound_val,
                is_lower,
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
