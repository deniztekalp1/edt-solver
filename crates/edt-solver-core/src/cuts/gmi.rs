//! Gomory Mixed-Integer (GMI) tableau cutting-plane separator.

use crate::cuts::pool::{CutContext, DenseAcc, var_lb, var_ub};
use crate::cuts::{Cut, GMI_FRAC_MAX, GMI_FRAC_MIN};
use crate::lp::lu::{BasisFactor, SparseVec};
use crate::lp::{Basis, LpProblem, VarStatus};

/// Separates Gomory Mixed-Integer (GMI) cuts from the exact unscaled simplex tableau.
pub(super) fn separate_gmi_cuts(ctx: &CutContext<'_>, basis: &Basis, out: &mut Vec<Cut>) {
    let n = ctx.lp.num_cols;
    let m = ctx.lp.num_rows;
    if basis.basic_vars.len() != m || basis.var_status.len() != n + m {
        return;
    }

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
        return;
    }

    frac_rows.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.1.cmp(&b.1)));
    frac_rows.truncate(60);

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
        return;
    }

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
        if rho.is_empty() || !extract_tableau_row(ctx.lp, basis, &rho, &mut alpha_acc) {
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

fn extract_tableau_row(
    lp: &LpProblem,
    basis: &Basis,
    rho: &SparseVec,
    alpha_acc: &mut DenseAcc,
) -> bool {
    let n = lp.num_cols;
    alpha_acc.clear();

    for (&r, &rho_r) in rho.indices.iter().zip(rho.values.iter()) {
        if rho_r.abs() > 1e8 {
            return false;
        }
        for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
            let c = lp.row_cols[pos];
            if !basis.var_status[c].is_nb_active() {
                continue;
            }
            alpha_acc.add(c, rho_r * lp.row_vals[pos]);
        }
        let logical = n + r;
        if basis.var_status[logical].is_nb_active() {
            alpha_acc.add(logical, -rho_r);
        }
    }

    for &j in &alpha_acc.idx {
        let a = alpha_acc.vals[j];
        if a.abs() > 1e7 || (basis.var_status[j] == VarStatus::ZERO && a.abs() > 1e-10) {
            return false;
        }
    }
    true
}

fn build_gmi_cut_from_row(
    ctx: &CutContext<'_>,
    basis: &Basis,
    f0: f64,
    alpha_acc: &DenseAcc,
    cut_acc: &mut DenseAcc,
) -> Option<Cut> {
    let lp = ctx.lp;
    let n = lp.num_cols;
    cut_acc.clear();
    let mut cut_rhs = -1.0_f64;

    for &j in &alpha_acc.idx {
        let alpha = alpha_acc.vals[j];
        if alpha.abs() <= 1e-12 {
            continue;
        }
        let (a_bar, bound_val, is_lower) = match basis.var_status[j] {
            VarStatus::AT_LOWER => (alpha, var_lb(lp, j), true),
            VarStatus::AT_UPPER => (-alpha, var_ub(lp, j), false),
            _ => continue,
        };
        if !bound_val.is_finite() {
            return None;
        }

        let y_is_int = if j < n {
            ctx.is_int[j] && (bound_val - bound_val.round()).abs() <= 1e-9
        } else {
            let r = j - n;
            r < ctx.orig_num_rows
                && ctx.row_is_int_slack[r]
                && (bound_val - bound_val.round()).abs() <= 1e-9
        };

        let gamma = if y_is_int {
            let fj = a_bar - a_bar.floor();
            if fj <= f0 {
                fj / f0
            } else {
                (1.0 - fj) / (1.0 - f0)
            }
        } else if a_bar >= 0.0 {
            a_bar / f0
        } else {
            -a_bar / (1.0 - f0)
        };

        if gamma <= 1e-12 || !gamma.is_finite() {
            continue;
        }

        let sign = if is_lower { -gamma } else { gamma };
        cut_rhs += sign * bound_val;
        if j < n {
            cut_acc.add(j, sign);
        } else {
            let r = j - n;
            for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
                cut_acc.add(lp.row_cols[pos], sign * lp.row_vals[pos]);
            }
        }
        if cut_acc.idx.len() > ctx.max_cut_nnz * 2 {
            return None;
        }
    }

    if cut_acc.idx.is_empty() || !cut_rhs.is_finite() {
        return None;
    }
    ctx.finalize_cut(cut_acc, cut_rhs)
}
