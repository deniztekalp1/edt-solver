use crate::cuts::pool::{
    CutContext, DenseAcc, finalize_and_filter_cut_with_bounds, var_lb, var_ub,
};
use crate::cuts::sep_kernel::add_scaled_row;
use crate::cuts::{Cut, CutScope, GMI_FRAC_MAX, GMI_FRAC_MIN, GlobalCut};
use crate::lp::lu::{BasisFactor, SparseVec};
use crate::lp::{Basis, LpProblem, VarStatus};
use crate::toggles::Component;

const MAX_UNBDD_BASIC_DELTA: f64 = 1e-12;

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
    let (n, m) = (ctx.lp.num_cols, ctx.lp.num_rows);
    let mut frac_rows: Vec<FracRow> = basis
        .basic_vars
        .iter()
        .enumerate()
        .filter_map(|(p, &v)| {
            if v >= n || !ctx.is_int[v] {
                return None;
            }
            let f0 = ctx.primal[v] - ctx.primal[v].floor();
            (GMI_FRAC_MIN..=GMI_FRAC_MAX)
                .contains(&f0)
                .then_some((p, v, f0.min(1.0 - f0)))
        })
        .collect();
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

fn gmi_gamma(a_bar: f64, f0: f64, y_is_int: bool) -> f64 {
    if !y_is_int {
        return if a_bar >= 0.0 {
            a_bar / f0
        } else {
            -a_bar / (1.0 - f0)
        };
    }
    let d = a_bar - a_bar.round();
    if d == 0.0 {
        return 0.0;
    }
    let (fj, one_minus_fj) = if d > 0.0 { (d, 1.0 - d) } else { (1.0 + d, -d) };
    if fj <= f0 {
        fj / f0
    } else {
        one_minus_fj / (1.0 - f0)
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

fn accumulate_gmi_term(
    ctx: &CutContext<'_>,
    j: usize,
    shift: (f64, f64, bool),
    unbdd_err: f64,
    acc: &mut GmiAccum<'_>,
) -> bool {
    let (a_bar, bound_val, is_lower) = shift;
    if !bound_val.is_finite() {
        return false;
    }
    let (lp, n) = (ctx.lp, ctx.lp.num_cols);
    let y_is_int = (bound_val - bound_val.round()).abs() <= 1e-9
        && if j < n {
            ctx.is_int[j]
        } else {
            j - n < ctx.orig_num_rows && ctx.row_is_int_slack[j - n]
        };

    let mut gamma = gmi_gamma(a_bar, acc.f0, y_is_int);
    if unbdd_err > 0.0 {
        gamma += (unbdd_err / acc.f0.min(1.0 - acc.f0)) * (1.0 + 1e-6);
    }
    let (lo, hi) = var_bounds(lp, acc.col_lb, acc.col_ub, j);
    let both_fin = lo.is_finite() && hi.is_finite();
    if gamma > 0.0 && !both_fin {
        gamma *= 1.0 + 16.0 * f64::EPSILON;
    }
    if !gamma.is_finite() || gamma < 0.0 {
        return false;
    }
    if gamma == 0.0 {
        return true;
    }
    if gamma <= crate::cuts::DROP_COEFF_TOL && both_fin {
        let y_max = hi - lo;
        let relax = gamma * y_max.max(0.0);
        if !y_max.is_finite() || y_max < -1e-9 || !relax.is_finite() {
            return false;
        }
        let delta = relax + 4.0 * f64::EPSILON * (acc.cut_rhs.abs() + relax);
        acc.cut_rhs += delta;
        acc.total_relax += delta;
        return acc.total_relax < 1.0 - 1e-6;
    }

    let sign = if is_lower { -gamma } else { gamma };
    acc.cut_rhs += sign * bound_val;
    if j < n {
        acc.cut_acc.add(j, sign);
    } else {
        add_scaled_row(lp, acc.cut_acc, j - n, sign);
    }
    acc.cut_acc.idx.len() <= ctx.max_cut_nnz * 2
}

pub(super) fn separate_gmi_cuts(ctx: &CutContext<'_>, basis: &Basis, out: &mut Vec<Cut>) {
    separate_gmi_core(ctx, basis, 60, None, |cut, _| out.push(cut));
}

pub(super) fn separate_gmi_cuts_global_certified(
    ctx: &CutContext<'_>,
    basis: &Basis,
    guard: &GlobalGmiGuard<'_>,
    out: &mut Vec<GlobalCut>,
) {
    let (n, m) = (ctx.lp.num_cols, ctx.lp.num_rows);
    if [
        guard.global_lb.len(),
        guard.global_ub.len(),
        guard.node_lb.len(),
        guard.node_ub.len(),
    ]
    .iter()
    .any(|&l| l != n)
        || guard.row_scopes.len() != m
        || !guard.base_scope.is_global_repository_eligible()
        || !guard.base_scope.is_valid_for_cutoff(guard.cur_inc_min_obj)
        || guard.max_frac_rows == 0
    {
        return;
    }
    separate_gmi_core(
        ctx,
        basis,
        guard.max_frac_rows,
        Some(guard),
        |mut cut, scope| {
            cut.family = Component::Gmi.as_str();
            if let Some(gc) = GlobalCut::try_certify(cut, scope) {
                out.push(gc);
            }
        },
    );
}

fn separate_gmi_core(
    ctx: &CutContext<'_>,
    basis: &Basis,
    max_frac_rows: usize,
    guard: Option<&GlobalGmiGuard<'_>>,
    mut on_cut: impl FnMut(Cut, CutScope),
) {
    let (n, m) = (ctx.lp.num_cols, ctx.lp.num_rows);
    if basis.basic_vars.len() != m || basis.var_status.len() != n + m {
        return;
    }
    let Some((frac_rows, mut factor)) = collect_frac_rows_and_factorize(ctx, basis, max_frac_rows)
    else {
        return;
    };
    let (col_lb, col_ub, node_lb, node_ub) = match guard {
        Some(g) => (g.global_lb, g.global_ub, g.node_lb, g.node_ub),
        None => (
            ctx.lp.col_lb.as_slice(),
            ctx.lp.col_ub.as_slice(),
            ctx.lp.col_lb.as_slice(),
            ctx.lp.col_ub.as_slice(),
        ),
    };
    let (mut rho, mut scratch, mut cut_acc) = (
        SparseVec::default(),
        TableauScratch::new(n, m),
        DenseAcc::new(n),
    );
    let mut work = (m + ctx.lp.row_vals.len() / 2).max(1) as u64;

    for (p, v_p, _) in frac_rows {
        factor.btran_unit_exact(p, &mut rho);
        work = work.saturating_add(rho.indices.len() as u64 + 1);
        let row_scope = if let Some(g) = guard {
            let Some(s) = certify_tableau_row_scopes(ctx.lp, basis, &rho, g) else {
                continue;
            };
            s
        } else if rho.is_empty() {
            continue;
        } else {
            CutScope::Global
        };
        let spec = TableauExtractSpec {
            lp: ctx.lp,
            basis,
            col_lb,
            col_ub,
            node_lb,
            node_ub,
            target_pos: p,
            target_primal: ctx.primal[v_p],
            include_fixed_structural: guard.is_some(),
        };
        let Some(cert) = extract_tableau_row(&spec, &rho, &mut scratch) else {
            continue;
        };
        work = work.saturating_add(scratch.nb.val.idx.len() as u64 + 1);
        if let Some(cut) = build_gmi_cut_from_row(ctx, basis, guard, cert, &scratch, &mut cut_acc) {
            work = work.saturating_add(cut.cols.len() as u64 + 1);
            on_cut(cut, row_scope);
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
    let mut scope = guard.base_scope;
    for (&r, &rho_r) in rho.indices.iter().zip(rho.values.iter()) {
        if rho_r == 0.0 {
            continue;
        }
        if basis.var_status[lp.num_cols + r] == VarStatus::FIXED {
            let (lhs, rhs) = (lp.row_lhs[r], lp.row_rhs[r]);
            let width = (rhs - lhs).abs();
            if !lhs.is_finite() || !rhs.is_finite() || width > 1e-9 || rho_r.abs() * width > 1e-12 {
                return None;
            }
        }
        scope = scope.intersect(guard.row_scopes[r])?;
    }
    scope
        .is_valid_for_cutoff(guard.cur_inc_min_obj)
        .then_some(scope)
}

enum NonbasicShift {
    Reject,
    SkipGlobalFixed(f64),
    Shift(f64, f64, bool),
}

fn bound_match_ok(alpha: f64, node_b: f64, global_b: f64, x: f64) -> bool {
    let (b_diff, x_diff) = ((node_b - global_b).abs(), (x - global_b).abs());
    global_b.is_finite()
        && b_diff <= 1e-9
        && alpha.abs() * b_diff <= 1e-12
        && x_diff <= 1e-6
        && alpha.abs() * x_diff <= 1e-6
}

fn resolve_nonbasic_shift(
    ctx: &CutContext<'_>,
    basis: &Basis,
    guard: Option<&GlobalGmiGuard<'_>>,
    j: usize,
    alpha: f64,
) -> NonbasicShift {
    let lp = ctx.lp;
    if guard.is_none() || j >= lp.num_cols {
        return match basis.var_status[j] {
            VarStatus::AT_LOWER => NonbasicShift::Shift(alpha, var_lb(lp, j), true),
            VarStatus::AT_UPPER => NonbasicShift::Shift(-alpha, var_ub(lp, j), false),
            _ => NonbasicShift::Reject,
        };
    }
    let Some(g) = guard else {
        return NonbasicShift::Reject;
    };
    let (g_lb, g_ub, n_lb, n_ub, x) = (
        g.global_lb[j],
        g.global_ub[j],
        g.node_lb[j],
        g.node_ub[j],
        ctx.primal[j],
    );
    let try_side = |is_lower: bool| {
        let (nb, gb) = if is_lower { (n_lb, g_lb) } else { (n_ub, g_ub) };
        bound_match_ok(alpha, nb, gb, x).then_some(NonbasicShift::Shift(
            if is_lower { alpha } else { -alpha },
            gb,
            is_lower,
        ))
    };
    match basis.var_status[j] {
        VarStatus::AT_LOWER => try_side(true).unwrap_or(NonbasicShift::Reject),
        VarStatus::AT_UPPER => try_side(false).unwrap_or(NonbasicShift::Reject),
        VarStatus::FIXED => {
            if (n_ub - n_lb).abs() > 1e-9 {
                return NonbasicShift::Reject;
            }
            let fix_err = alpha.abs() * (g_ub - g_lb).abs();
            if g_lb.is_finite()
                && g_ub.is_finite()
                && (g_ub - g_lb).abs() <= 1e-9
                && fix_err <= 1e-12
                && bound_match_ok(alpha, n_lb, g_lb, x)
            {
                NonbasicShift::SkipGlobalFixed(fix_err)
            } else {
                try_side(true)
                    .or_else(|| try_side(false))
                    .unwrap_or(NonbasicShift::Reject)
            }
        }
        _ => NonbasicShift::Reject,
    }
}

fn build_gmi_cut_from_row(
    ctx: &CutContext<'_>,
    basis: &Basis,
    guard: Option<&GlobalGmiGuard<'_>>,
    cert: TableauRowCert,
    scratch: &TableauScratch,
    cut_acc: &mut DenseAcc,
) -> Option<Cut> {
    let inv_f = 1.0 / cert.f0.min(1.0 - cert.f0);
    let gmi_resid = cert.row_err * inv_f;
    if !gmi_resid.is_finite() || gmi_resid > 1e-4 {
        return None;
    }
    let (col_lb, col_ub) = match guard {
        Some(g) => (g.global_lb, g.global_ub),
        None => (ctx.lp.col_lb.as_slice(), ctx.lp.col_ub.as_slice()),
    };
    cut_acc.clear();
    let mut acc = GmiAccum {
        col_lb,
        col_ub,
        f0: cert.f0,
        cut_acc,
        cut_rhs: -1.0_f64 + gmi_resid,
        total_relax: gmi_resid,
    };

    for &j in &scratch.nb.val.idx {
        let alpha = scratch.nb.val.vals[j];
        if alpha == 0.0 {
            continue;
        }
        let shift = match resolve_nonbasic_shift(ctx, basis, guard, j, alpha) {
            NonbasicShift::Reject => return None,
            NonbasicShift::SkipGlobalFixed(fix_err) => {
                let relax = fix_err * inv_f;
                acc.cut_rhs += relax;
                acc.total_relax += relax;
                if acc.total_relax >= 1.0 - 1e-6 {
                    return None;
                }
                continue;
            }
            NonbasicShift::Shift(a, b, is_l) => (a, b, is_l),
        };
        let unbdd_err = scratch.unbounded_nb_err(ctx.lp, col_lb, col_ub, j, cert.target_scale_rel);
        if !accumulate_gmi_term(ctx, j, shift, unbdd_err, &mut acc) {
            return None;
        }
    }

    if !apply_unbdd_basic_terms(
        scratch,
        acc.f0,
        ctx.max_cut_nnz,
        acc.cut_acc,
        &mut acc.cut_rhs,
    ) || acc.cut_acc.idx.is_empty()
        || !acc.cut_rhs.is_finite()
    {
        return None;
    }
    finalize_and_filter_cut_with_bounds(
        col_lb,
        col_ub,
        ctx.primal,
        &acc.cut_acc.idx,
        &acc.cut_acc.vals,
        acc.cut_rhs,
        ctx.max_cut_nnz,
    )
}

#[derive(Clone, Copy, Debug)]
struct UnbddBasicTerm {
    col: usize,
    is_lower: bool,
    bound: f64,
    delta: f64,
}

struct TrackedAcc {
    val: DenseAcc,
    abs: DenseAcc,
    err: DenseAcc,
}

impl TrackedAcc {
    fn new(len: usize) -> Self {
        Self {
            val: DenseAcc::new(len),
            abs: DenseAcc::new(len),
            err: DenseAcc::new(len),
        }
    }

    fn clear(&mut self) {
        self.val.clear();
        self.abs.clear();
        self.err.clear();
    }

    fn add_term(&mut self, j: usize, contrib: f64, prod_err: f64) -> bool {
        let Some((_, sum_err)) = exact_sum(self.val.get(j), contrib) else {
            return false;
        };
        self.val.add(j, contrib);
        self.abs.add(j, contrib.abs());
        if prod_err + sum_err != 0.0 {
            self.err.add(j, prod_err + sum_err);
        }
        true
    }
}

struct TableauScratch {
    nb: TrackedAcc,
    basic: TrackedAcc,
    unbdd_basic: Vec<UnbddBasicTerm>,
}

impl TableauScratch {
    fn new(n: usize, m: usize) -> Self {
        Self {
            nb: TrackedAcc::new(n + m),
            basic: TrackedAcc::new(m),
            unbdd_basic: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.nb.clear();
        self.basic.clear();
        self.unbdd_basic.clear();
    }

    fn unbounded_nb_err(
        &self,
        lp: &LpProblem,
        col_lb: &[f64],
        col_ub: &[f64],
        j: usize,
        target_scale_rel: f64,
    ) -> f64 {
        let (lo, hi) = var_bounds(lp, col_lb, col_ub, j);
        if lo.is_finite() && hi.is_finite() {
            0.0
        } else {
            (2.0 * self.nb.err.get(j) + self.nb.val.vals[j].abs() * target_scale_rel)
                * (1.0 + 2.0 * target_scale_rel)
        }
    }
}

struct TableauExtractSpec<'a> {
    lp: &'a LpProblem,
    basis: &'a Basis,
    col_lb: &'a [f64],
    col_ub: &'a [f64],
    node_lb: &'a [f64],
    node_ub: &'a [f64],
    target_pos: usize,
    target_primal: f64,
    include_fixed_structural: bool,
}

#[derive(Clone, Copy, Debug)]
struct TableauRowCert {
    f0: f64,
    row_err: f64,
    target_scale_rel: f64,
}

#[derive(Default)]
struct RhsAcc {
    val: f64,
    err: f64,
    fixed_err: f64,
}

impl RhsAcc {
    fn add_prod(&mut self, a: f64, b: f64) -> bool {
        let Some((prod, prod_err)) = exact_prod(a, b) else {
            return false;
        };
        let Some((sum, sum_err)) = exact_sum(self.val, prod) else {
            return false;
        };
        self.val = sum;
        self.err += prod_err + sum_err;
        self.err.is_finite()
    }
}

#[inline]
fn exact_prod(a: f64, b: f64) -> Option<(f64, f64)> {
    let prod = a * b;
    if !prod.is_finite() || (a != 0.0 && b != 0.0 && prod.abs() < 1e-290) {
        return None;
    }
    let prod_err = a.mul_add(b, -prod).abs();
    prod_err.is_finite().then_some((prod, prod_err))
}

#[inline]
fn exact_sum(prev: f64, term: f64) -> Option<(f64, f64)> {
    let sum = prev + term;
    if !sum.is_finite() {
        return None;
    }
    let v = sum - prev;
    let sum_err = ((prev - (sum - v)) + (term - v)).abs();
    sum_err.is_finite().then_some((sum, sum_err))
}

fn var_bounds(lp: &LpProblem, col_lb: &[f64], col_ub: &[f64], j: usize) -> (f64, f64) {
    if j < lp.num_cols {
        (col_lb[j], col_ub[j])
    } else {
        let r = j - lp.num_cols;
        (lp.row_lhs[r], lp.row_rhs[r])
    }
}

fn bounded_basic_var_err(
    spec: &TableauExtractSpec<'_>,
    v: usize,
    err: f64,
    basic_err: f64,
    abs_sum: f64,
) -> Option<f64> {
    let delta = err + 2.0 * basic_err;
    if !delta.is_finite() || !abs_sum.is_finite() || delta > 1e-9 {
        return None;
    }
    let (lo, hi) = var_bounds(spec.lp, spec.col_lb, spec.col_ub, v);
    if lo.is_finite() && hi.is_finite() {
        let tot = delta * lo.abs().max(hi.abs());
        tot.is_finite().then_some(tot)
    } else if delta == 0.0 && abs_sum <= 1e4 {
        Some(0.0)
    } else {
        None
    }
}

fn dispatch_tableau_var(
    status: VarStatus,
    var_term: (usize, f64, f64),
    include_fixed: bool,
    bounds: (f64, f64, f64),
    scratch: &mut TableauScratch,
    b_bar: &mut RhsAcc,
) -> bool {
    let ((var_idx, contrib, prod_err), (lo, hi, fix_val)) = (var_term, bounds);
    if let Some(q) = status.basic_pos() {
        return scratch.basic.add_term(q, contrib, prod_err);
    }
    if include_fixed || status.is_nb_active() {
        return scratch.nb.add_term(var_idx, contrib, prod_err);
    }
    if status == VarStatus::FIXED {
        let err = contrib.abs() * (hi - lo).abs() + 2.0 * prod_err * lo.abs().max(hi.abs());
        if !lo.is_finite() || !hi.is_finite() || err > 1e-12 || !b_bar.add_prod(-contrib, fix_val) {
            return false;
        }
        b_bar.fixed_err += err;
    }
    true
}

fn accumulate_rho_into_tableau(
    spec: &TableauExtractSpec<'_>,
    rho: &SparseVec,
    scratch: &mut TableauScratch,
) -> Option<RhsAcc> {
    let (lp, basis, n) = (spec.lp, spec.basis, spec.lp.num_cols);
    let mut b_bar = RhsAcc::default();
    for (&r, &rho_r) in rho.indices.iter().zip(rho.values.iter()) {
        if rho_r == 0.0 {
            continue;
        }
        if !rho_r.is_finite() || rho_r.abs() > 1e8 {
            return None;
        }
        let logical = n + r;
        let lstatus = basis.var_status[logical];
        if lstatus.basic_pos().is_some_and(|q| q != spec.target_pos) {
            if rho_r.abs() > 1e-9 {
                return None;
            }
            continue;
        }
        let tiny_rho = rho_r.abs() < 1e-8;
        for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
            let (c, a_rc) = (lp.row_cols[pos], lp.row_vals[pos]);
            if a_rc == 0.0 {
                continue;
            }
            let (contrib, prod_err) = exact_prod(rho_r, a_rc)?;
            let (lb, ub) = (spec.col_lb[c], spec.col_ub[c]);
            if (!lb.is_finite() || !ub.is_finite()) && (a_rc.abs() > 1e8 || tiny_rho) {
                return None;
            }
            if !dispatch_tableau_var(
                basis.var_status[c],
                (c, contrib, prod_err),
                spec.include_fixed_structural,
                (lb, ub, lb),
                scratch,
                &mut b_bar,
            ) {
                return None;
            }
        }
        let (lhs, rhs) = (lp.row_lhs[r], lp.row_rhs[r]);
        if !dispatch_tableau_var(
            lstatus,
            (logical, -rho_r, 0.0),
            false,
            (lhs, rhs, rhs),
            scratch,
            &mut b_bar,
        ) {
            return None;
        }
    }
    b_bar.fixed_err.is_finite().then_some(b_bar)
}

fn nonbasic_active_bound(spec: &TableauExtractSpec<'_>, j: usize) -> Option<f64> {
    let (lo, hi) = var_bounds(spec.lp, spec.node_lb, spec.node_ub, j);
    match spec.basis.var_status[j] {
        VarStatus::AT_LOWER | VarStatus::FIXED => lo.is_finite().then_some(lo),
        VarStatus::AT_UPPER => hi.is_finite().then_some(hi),
        VarStatus::ZERO => Some(0.0),
        _ => None,
    }
}

fn extract_tableau_row(
    spec: &TableauExtractSpec<'_>,
    rho: &SparseVec,
    scratch: &mut TableauScratch,
) -> Option<TableauRowCert> {
    scratch.clear();
    let mut b_bar = accumulate_rho_into_tableau(spec, rho, scratch)?;
    let (basis, p) = (spec.basis, spec.target_pos);
    let (mut row_err, err_p, basic_err_p, abs_p) = (
        b_bar.fixed_err,
        (scratch.basic.val.get(p) - 1.0).abs(),
        scratch.basic.err.get(p),
        scratch.basic.abs.get(p).max(1.0),
    );
    let target_scale_rel = if let Some(e_p) =
        bounded_basic_var_err(spec, basis.basic_vars[p], err_p, basic_err_p, abs_p)
    {
        row_err += e_p;
        0.0
    } else {
        let delta_p = err_p + 2.0 * basic_err_p;
        if !delta_p.is_finite() || delta_p > MAX_UNBDD_BASIC_DELTA || abs_p > 1e4 {
            return None;
        }
        delta_p / (1.0 - delta_p)
    };
    let scale_mult = 1.0 + 2.0 * target_scale_rel;
    row_err *= scale_mult;
    certify_non_target_basics(spec, scratch, scale_mult, &mut row_err)?;

    for &j in &scratch.nb.val.idx {
        let (a, abs_j) = (scratch.nb.val.vals[j], scratch.nb.abs.vals[j]);
        if !a.is_finite() || a.abs() > 1e7 || (basis.var_status[j] == VarStatus::ZERO && a != 0.0) {
            return None;
        }
        let nb_err_j = (2.0 * scratch.nb.err.get(j) + a.abs() * target_scale_rel) * scale_mult;
        let b_j = nonbasic_active_bound(spec, j)?;
        let (lo, hi) = var_bounds(spec.lp, spec.col_lb, spec.col_ub, j);
        if lo.is_finite() && hi.is_finite() {
            let max_span = (hi - b_j).abs().max((b_j - lo).abs());
            row_err += nb_err_j * lo.abs().max(hi.abs()).max(b_j.abs()).max(max_span);
        } else {
            if (a == 0.0 && abs_j > 0.0) || abs_j > 1e4 * a.abs().max(1e-9) {
                return None;
            }
            row_err += nb_err_j * b_j.abs();
        }
        if !b_bar.add_prod(-a, b_j) {
            return None;
        }
    }

    if !b_bar.val.is_finite()
        || !b_bar.err.is_finite()
        || (b_bar.val - spec.target_primal).abs() > 1e-6
    {
        return None;
    }
    let f0 = b_bar.val - b_bar.val.floor();
    if !(GMI_FRAC_MIN..=GMI_FRAC_MAX).contains(&f0) {
        return None;
    }
    row_err = (row_err + 2.0 * b_bar.err + (b_bar.val.abs() + b_bar.err) * target_scale_rel)
        * (1.0 + 1e-6);
    row_err.is_finite().then_some(TableauRowCert {
        f0,
        row_err,
        target_scale_rel,
    })
}

fn certify_non_target_basics(
    spec: &TableauExtractSpec<'_>,
    scratch: &mut TableauScratch,
    scale_mult: f64,
    row_err: &mut f64,
) -> Option<()> {
    for &q in &scratch.basic.val.idx {
        if q == spec.target_pos {
            continue;
        }
        let v_q = spec.basis.basic_vars[q];
        let (err_q, basic_err_q, abs_q) = (
            scratch.basic.val.vals[q].abs() * scale_mult,
            scratch.basic.err.get(q) * scale_mult,
            scratch.basic.abs.vals[q],
        );
        if let Some(e_q) = bounded_basic_var_err(spec, v_q, err_q, basic_err_q, abs_q) {
            *row_err += e_q;
            continue;
        }
        let delta_q = err_q + 2.0 * basic_err_q;
        let (lo, hi) = var_bounds(spec.lp, spec.col_lb, spec.col_ub, v_q);
        if v_q >= spec.lp.num_cols
            || (!lo.is_finite() && !hi.is_finite())
            || !delta_q.is_finite()
            || delta_q > MAX_UNBDD_BASIC_DELTA
            || abs_q > 1e4
        {
            return None;
        }
        let (is_lower, bound) = if lo.is_finite() {
            (true, lo)
        } else {
            (false, hi)
        };
        *row_err += delta_q * bound.abs();
        scratch.unbdd_basic.push(UnbddBasicTerm {
            col: v_q,
            is_lower,
            bound,
            delta: delta_q,
        });
    }
    Some(())
}

fn apply_unbdd_basic_terms(
    scratch: &TableauScratch,
    f0: f64,
    max_cut_nnz: usize,
    cut_acc: &mut DenseAcc,
    cut_rhs: &mut f64,
) -> bool {
    if scratch.unbdd_basic.is_empty() {
        return true;
    }
    let max_abs = cut_acc
        .idx
        .iter()
        .map(|&c| cut_acc.vals[c].abs())
        .fold(0.0_f64, f64::max);
    if max_abs <= 1e-12 || !max_abs.is_finite() {
        return false;
    }
    let safe_floor =
        (4.0 * max_abs / crate::cuts::MAX_DYN_RANGE).max(2.0 * crate::cuts::DROP_COEFF_TOL);
    let inv_f = 1.0 / f0.min(1.0 - f0);
    for &term in &scratch.unbdd_basic {
        let min_gamma = (term.delta * inv_f) * (1.0 + 1e-6);
        if !min_gamma.is_finite() || min_gamma >= 1e-4 {
            return false;
        }
        let cur = cut_acc.get(term.col);
        let padded_gamma = min_gamma + 16.0 * f64::EPSILON * cur.abs();
        let (sign, target) = if term.is_lower {
            (-1.0, (cur - padded_gamma).next_down())
        } else {
            (1.0, (cur + padded_gamma).next_up())
        };
        let clamped = if target.abs() < safe_floor {
            sign * safe_floor
        } else {
            target
        };
        let gamma = sign * (clamped - cur);
        let delta_coeff = sign * gamma;
        let rhs_delta = delta_coeff * term.bound;
        if !gamma.is_finite() || gamma < padded_gamma || !rhs_delta.is_finite() {
            return false;
        }
        cut_acc.add(term.col, delta_coeff);
        *cut_rhs += rhs_delta + 4.0 * f64::EPSILON * (cut_rhs.abs() + rhs_delta.abs());
        if cut_acc.idx.len() > max_cut_nnz * 2 {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::index::ColIdx;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    fn build_two_row_lp(w_ub: f64, z_ub: f64) -> LpProblem {
        let prob = MipProblem::new(
            "resid_cert".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x".into(),
                    obj: -1.0,
                    lb: 0.0,
                    ub: 2.0,
                    var_type: VarType::Integer,
                },
                Variable {
                    name: "y".into(),
                    obj: 1.0,
                    lb: 0.0,
                    ub: 2.0,
                    var_type: VarType::Integer,
                },
                Variable {
                    name: "w".into(),
                    obj: 0.0,
                    lb: 0.0,
                    ub: w_ub,
                    var_type: VarType::Integer,
                },
                Variable {
                    name: "z".into(),
                    obj: 0.0,
                    lb: 0.0,
                    ub: z_ub,
                    var_type: VarType::Integer,
                },
            ],
            vec![
                ConstraintRow {
                    name: "bal".into(),
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                    vals: vec![1_048_576.0, 524_288.0, 0.000_976_562_5],
                    sense: RowSense::Eq,
                    lhs: 524_288.000_976_562_5,
                    rhs: 524_288.000_976_562_5,
                },
                ConstraintRow {
                    name: "link".into(),
                    cols: vec![ColIdx(2), ColIdx(3)],
                    vals: vec![2_097_152.0, -2_097_152.0],
                    sense: RowSense::Eq,
                    lhs: 2_097_152.0,
                    rhs: 2_097_152.0,
                },
            ],
        );
        LpProblem::from_mip(&prob, None, None)
    }

    #[test]
    fn corrupted_rho_with_basic_residual_caught_for_bounded_and_unbounded() {
        let basis = Basis {
            basic_vars: vec![0, 2],
            var_status: vec![
                VarStatus::basic(0),
                VarStatus::AT_LOWER,
                VarStatus::basic(1),
                VarStatus::AT_LOWER,
                VarStatus::FIXED,
                VarStatus::FIXED,
            ],
            dse_weights: None,
        };
        let mut bad_rho = SparseVec::default();
        bad_rho.push(0, 1.0 / 1_048_576.0);

        let lp_bdd = build_two_row_lp(536_870_914.0, 536_870_912.0);
        let mut scratch = TableauScratch::new(lp_bdd.num_cols, lp_bdd.num_rows);
        let spec_bdd = TableauExtractSpec {
            lp: &lp_bdd,
            basis: &basis,
            col_lb: &lp_bdd.col_lb,
            col_ub: &lp_bdd.col_ub,
            node_lb: &lp_bdd.col_lb,
            node_ub: &lp_bdd.col_ub,
            target_pos: 0,
            target_primal: 0.5,
            include_fixed_structural: true,
        };
        let cert_bdd = extract_tableau_row(&spec_bdd, &bad_rho, &mut scratch);
        assert!(
            cert_bdd.is_none_or(|c| c.row_err / c.f0.min(1.0 - c.f0) > 1e-4),
            "bounded basic residual must exceed GMI threshold, got {cert_bdd:?}"
        );

        let lp_unbdd = build_two_row_lp(f64::INFINITY, f64::INFINITY);
        let spec_unbdd = TableauExtractSpec {
            lp: &lp_unbdd,
            basis: &basis,
            col_lb: &lp_unbdd.col_lb,
            col_ub: &lp_unbdd.col_ub,
            node_lb: &lp_unbdd.col_lb,
            node_ub: &lp_unbdd.col_ub,
            target_pos: 0,
            target_primal: 0.5,
            include_fixed_structural: true,
        };
        assert!(
            extract_tableau_row(&spec_unbdd, &bad_rho, &mut scratch).is_none(),
            "unbounded basic residual must be rejected"
        );
    }

    #[test]
    fn nonbasic_catastrophic_cancellation_flagged_or_rejected() {
        let prob = MipProblem::new(
            "cancel_nb".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x".into(),
                    obj: -1.0,
                    lb: 0.0,
                    ub: 2.0,
                    var_type: VarType::Integer,
                },
                Variable {
                    name: "w".into(),
                    obj: 0.0,
                    lb: 0.0,
                    ub: 2.0,
                    var_type: VarType::Integer,
                },
                Variable {
                    name: "z".into(),
                    obj: 0.0,
                    lb: 0.0,
                    ub: 1e12,
                    var_type: VarType::Integer,
                },
            ],
            vec![
                ConstraintRow {
                    name: "r0".into(),
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                    vals: vec![3.0, 3.0, 3e6],
                    sense: RowSense::Eq,
                    lhs: 4.5,
                    rhs: 4.5,
                },
                ConstraintRow {
                    name: "r1".into(),
                    cols: vec![ColIdx(1), ColIdx(2)],
                    vals: vec![3.0, 3e6],
                    sense: RowSense::Eq,
                    lhs: 3.0,
                    rhs: 3.0,
                },
            ],
        );
        let mut lp = LpProblem::from_mip(&prob, None, None);
        let basis = Basis {
            basic_vars: vec![0, 1],
            var_status: vec![
                VarStatus::basic(0),
                VarStatus::basic(1),
                VarStatus::AT_LOWER,
                VarStatus::FIXED,
                VarStatus::FIXED,
            ],
            dse_weights: None,
        };
        let mut rho = SparseVec::default();
        rho.push(0, 1.0 / 3.0);
        rho.push(1, -1.0 / 3.0);
        let mut scratch = TableauScratch::new(lp.num_cols, lp.num_rows);
        let spec_bdd = TableauExtractSpec {
            lp: &lp,
            basis: &basis,
            col_lb: &lp.col_lb,
            col_ub: &lp.col_ub,
            node_lb: &lp.col_lb,
            node_ub: &lp.col_ub,
            target_pos: 0,
            target_primal: 0.5,
            include_fixed_structural: true,
        };
        let cert = extract_tableau_row(&spec_bdd, &rho, &mut scratch);
        assert!(
            cert.is_none_or(|c| c.row_err / c.f0.min(1.0 - c.f0) > 1e-4),
            "bounded nonbasic cancellation on 1e6 * 1e12 must exceed GMI threshold, got {cert:?}"
        );

        lp.col_ub[2] = f64::INFINITY;
        let spec_unbdd = TableauExtractSpec {
            lp: &lp,
            basis: &basis,
            col_lb: &lp.col_lb,
            col_ub: &lp.col_ub,
            node_lb: &lp.col_lb,
            node_ub: &lp.col_ub,
            target_pos: 0,
            target_primal: 0.5,
            include_fixed_structural: true,
        };
        assert!(
            extract_tableau_row(&spec_unbdd, &rho, &mut scratch).is_none(),
            "unbounded nonbasic catastrophic cancellation must be rejected"
        );
    }

    fn half_bdd_gmi_lp() -> LpProblem {
        let mk_var = |name: &str, obj: f64, ub: f64, vt: VarType| Variable {
            name: name.into(),
            obj,
            lb: 0.0,
            ub,
            var_type: vt,
        };
        let prob = MipProblem::new(
            "half_bdd_gmi".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                mk_var("x0", 1.0, f64::INFINITY, VarType::Integer),
                mk_var("x1", 0.0, f64::INFINITY, VarType::Integer),
                mk_var("y", 10.0, 1.0, VarType::Binary),
                mk_var("z", 0.1, f64::INFINITY, VarType::Continuous),
            ],
            vec![
                ConstraintRow {
                    name: "r0".into(),
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(3)],
                    vals: vec![3.0, -3.0, 1.0, -1.0],
                    sense: RowSense::Eq,
                    lhs: 1.0,
                    rhs: 1.0,
                },
                ConstraintRow {
                    name: "r1".into(),
                    cols: vec![ColIdx(1), ColIdx(3)],
                    vals: vec![6.0, -1.0],
                    sense: RowSense::Eq,
                    lhs: 6.0,
                    rhs: 6.0,
                },
            ],
        );
        LpProblem::from_mip(&prob, None, None)
    }

    #[test]
    fn half_bounded_basic_rounding_emits_sound_gmi_cut_valid_at_large_values() {
        use crate::cuts::gmi::separate_gmi_cuts;
        use crate::cuts::pool::CutContext;
        use crate::lp::{LpConfig, LpStatus, solve_lp};

        let lp = half_bdd_gmi_lp();
        let sol = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!((sol.primal[0] - 4.0 / 3.0).abs() < 1e-9);
        assert!((sol.primal[1] - 1.0).abs() < 1e-9);

        let is_int = [true, true, true, false];
        let is_bin = [false, false, true, false];
        let row_int = [false, false];
        let vubs = [None; 4];
        let ctx = CutContext {
            lp: &lp,
            primal: &sol.primal,
            is_int: &is_int,
            is_bin: &is_bin,
            row_is_int_slack: &row_int,
            vubs: &vubs,
            vlbs: &[],
            orig_num_rows: lp.num_rows,
            max_cut_nnz: 60,
        };
        let mut cuts = Vec::new();
        separate_gmi_cuts(&ctx, &sol.basis, &mut cuts);
        assert!(
            !cuts.is_empty(),
            "expected valid GMI cut from half-bounded basic integer x0 with 1/3, 1/6 multipliers"
        );

        let eval = |cut: &crate::cuts::Cut, pt: &[f64]| -> f64 {
            cut.cols
                .iter()
                .zip(cut.vals.iter())
                .map(|(&c, &v)| v * pt[c])
                .sum()
        };
        let feas_pts = [
            [1.0_f64, 1.0, 1.0, 0.0],
            [4.0, 2.0, 1.0, 6.0],
            [2_999_999_998.0, 1_000_000_000.0, 1.0, 5_999_999_994.0],
        ];
        for cut in &cuts {
            assert!(
                eval(cut, &sol.primal) > cut.rhs + 1e-4,
                "GMI cut not violated at LP opt"
            );
            for pt in &feas_pts {
                assert!(
                    eval(cut, pt) <= cut.rhs + 1e-6 * (1.0 + cut.rhs.abs()),
                    "GMI cut cut off feasible point {pt:?}: lhs={} rhs={}",
                    eval(cut, pt),
                    cut.rhs
                );
            }
        }
    }

    #[test]
    fn opposite_sign_bounded_nonbasic_uses_full_span_under_target_scale_rel() {
        let bound = 1_000_000.0_f64;
        let prob = MipProblem::new(
            "opp_sign_nb".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".into(),
                    obj: 1.0,
                    lb: 0.0,
                    ub: f64::INFINITY,
                    var_type: VarType::Integer,
                },
                Variable {
                    name: "y".into(),
                    obj: 0.0,
                    lb: -bound,
                    ub: bound,
                    var_type: VarType::Continuous,
                },
            ],
            vec![ConstraintRow {
                name: "r0".into(),
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![3.0, 3.0],
                sense: RowSense::Eq,
                lhs: 1.5 - 3.0 * bound,
                rhs: 1.5 - 3.0 * bound,
            }],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let basis = Basis {
            basic_vars: vec![0],
            var_status: vec![VarStatus::basic(0), VarStatus::AT_LOWER, VarStatus::FIXED],
            dse_weights: None,
        };
        let mut rho = SparseVec::default();
        rho.push(0, 1.0 / 3.0);
        let mut scratch = TableauScratch::new(lp.num_cols, lp.num_rows);
        let spec = TableauExtractSpec {
            lp: &lp,
            basis: &basis,
            col_lb: &lp.col_lb,
            col_ub: &lp.col_ub,
            node_lb: &lp.col_lb,
            node_ub: &lp.col_ub,
            target_pos: 0,
            target_primal: 0.5,
            include_fixed_structural: true,
        };
        let cert_opt = extract_tableau_row(&spec, &rho, &mut scratch);
        assert!(cert_opt.is_some(), "expected certified tableau row");
        if let Some(cert) = cert_opt {
            assert!(cert.target_scale_rel > 0.0);
            let span_err = cert.target_scale_rel * (2.0 * bound);
            assert!(
                cert.row_err >= span_err,
                "row_err ({:.3e}) must cover full 2*bound span ({:.3e})",
                cert.row_err,
                span_err
            );
        }
    }
}
