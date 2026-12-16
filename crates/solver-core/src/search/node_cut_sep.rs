//! Fast, self-contained local cutting-plane context, finalization, orthogonality selection,
//! and local Gomory Mixed-Integer (GMI) tableau separation on `[node_lb, node_ub]`.

use crate::lp::lu::{BasisFactor, SparseVec};
use crate::lp::{Basis, LpProblem, VarStatus};
use crate::problem::{MipProblem, VarType};
use crate::search::node_cut_rows::{
    LocalVub, detect_local_vubs, separate_local_cmir, separate_local_cover,
};
use crate::toggles::{Component, SolverToggles};

const GMI_FRAC_MIN: f64 = 2e-3;
const GMI_FRAC_MAX: f64 = 1.0 - 2e-3;
const MIN_EFFICACY: f64 = 5e-4;
const MAX_DYN_RANGE: f64 = 1e5;
const MAX_COSINE_SIM: f64 = 0.88;
const DROP_COEFF_TOL: f64 = 1e-10;
const RHS_SAFETY_EPS: f64 = 2e-8;

/// A locally valid linear cut `sum_k vals[k] * x[cols[k]] <= rhs` on `[node_lb, node_ub]`.
#[derive(Debug, Clone)]
pub(super) struct LocalCut {
    pub(super) cols: Vec<usize>,
    pub(super) vals: Vec<f64>,
    pub(super) rhs: f64,
    pub(super) efficacy: f64,
    pub(super) norm: f64,
    pub(super) family: &'static str,
}

/// Reusable O(1)-clear sparse-over-dense accumulator.
pub(super) struct LocalAcc {
    pub(super) vals: Vec<f64>,
    mark: Vec<u32>,
    pub(super) idx: Vec<usize>,
    stamp: u32,
}

impl LocalAcc {
    pub(super) fn new(len: usize) -> Self {
        Self {
            vals: vec![0.0; len],
            mark: vec![0; len],
            idx: Vec::new(),
            stamp: 1,
        }
    }

    pub(super) fn clear(&mut self) {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.mark.fill(0);
            self.stamp = 1;
        }
        self.idx.clear();
    }

    #[inline]
    pub(super) fn add(&mut self, col: usize, val: f64) {
        if self.mark[col] == self.stamp {
            self.vals[col] += val;
        } else {
            self.mark[col] = self.stamp;
            self.vals[col] = val;
            self.idx.push(col);
        }
    }
}

/// Read-only context for separating local cuts on a single shallow B&B node.
pub(super) struct LocalSepCtx<'a> {
    pub(super) lp: &'a LpProblem,
    pub(super) primal: &'a [f64],
    pub(super) node_lb: &'a [f64],
    pub(super) node_ub: &'a [f64],
    pub(super) is_int: &'a [bool],
    pub(super) is_bin: &'a [bool],
    pub(super) tightened: &'a [bool],
    pub(super) row_is_int_slack: &'a [bool],
    pub(super) orig_num_rows: usize,
    pub(super) max_cut_nnz: usize,
    pub(super) vubs: Vec<Option<LocalVub>>,
}

impl<'a> LocalSepCtx<'a> {
    pub(super) fn build(
        reduced: &MipProblem,
        lp: &'a LpProblem,
        primal: &'a [f64],
        bounds: (&'a [f64], &'a [f64]),
        flags: (&'a [bool], &'a [bool], &'a [bool], &'a [bool]),
        orig_num_rows: usize,
    ) -> Self {
        let (node_lb, node_ub) = bounds;
        let (is_int, is_bin, tightened, row_is_int_slack) = flags;
        let max_cut_nnz = if lp.num_rows <= 64 {
            lp.num_cols.min(200)
        } else {
            (lp.num_cols / 3).clamp(60, 160)
        };
        let vubs = detect_local_vubs(reduced, lp, node_lb, node_ub, orig_num_rows);
        Self {
            lp,
            primal,
            node_lb,
            node_ub,
            is_int,
            is_bin,
            tightened,
            row_is_int_slack,
            orig_num_rows,
            max_cut_nnz,
            vubs,
        }
    }
}

/// Precomputed per-node variable and row integrality metadata for local cut separation.
pub(super) struct LocalNodeMeta {
    pub(super) orig_num_rows: usize,
    is_int: Vec<bool>,
    is_bin: Vec<bool>,
    tightened: Vec<bool>,
    row_is_int_slack: Vec<bool>,
}

impl LocalNodeMeta {
    pub(super) fn build(
        reduced: &MipProblem,
        lp: &LpProblem,
        root_bounds: (&[f64], &[f64]),
        node_bounds: (&[f64], &[f64]),
    ) -> Self {
        let (root_lb, root_ub) = root_bounds;
        let (node_lb, node_ub) = node_bounds;
        let orig_num_rows = lp
            .orig_row_map
            .iter()
            .position(Option::is_none)
            .unwrap_or(lp.num_rows);
        let is_int: Vec<bool> = reduced
            .vars
            .iter()
            .map(|v| matches!(v.var_type, VarType::Binary | VarType::Integer))
            .collect();
        let is_bin: Vec<bool> = reduced
            .vars
            .iter()
            .enumerate()
            .map(|(j, v)| {
                v.var_type == VarType::Binary && node_lb[j] >= -1e-9 && node_ub[j] <= 1.0 + 1e-9
            })
            .collect();
        let tightened: Vec<bool> = (0..lp.num_cols)
            .map(|j| node_lb[j] > root_lb[j] + 1e-9 || node_ub[j] < root_ub[j] - 1e-9)
            .collect();
        let row_is_int_slack =
            detect_local_int_slack_rows(lp, &is_int, node_lb, node_ub, orig_num_rows);
        Self {
            orig_num_rows,
            is_int,
            is_bin,
            tightened,
            row_is_int_slack,
        }
    }

    pub(super) fn flags(&self) -> (&[bool], &[bool], &[bool], &[bool]) {
        (
            &self.is_int,
            &self.is_bin,
            &self.tightened,
            &self.row_is_int_slack,
        )
    }
}

/// Detects rows `0..orig_num_rows` whose activity `A_r x` is guaranteed integer-valued on `[node_lb, node_ub]`.
fn detect_local_int_slack_rows(
    lp: &LpProblem,
    is_int: &[bool],
    node_lb: &[f64],
    node_ub: &[f64],
    orig_num_rows: usize,
) -> Vec<bool> {
    let mut res = vec![false; orig_num_rows];
    for (r, flag) in res.iter_mut().enumerate() {
        let mut all_int = true;
        let mut err_bound = 0.0_f64;
        for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
            let c = lp.row_cols[pos];
            let a = lp.row_vals[pos];
            if a == 0.0 {
                continue;
            }
            if !a.is_finite() || !is_int[c] {
                all_int = false;
                break;
            }
            let diff = (a - a.round()).abs();
            if diff == 0.0 {
                continue;
            }
            let lb = node_lb[c];
            let ub = node_ub[c];
            if !lb.is_finite() || !ub.is_finite() {
                all_int = false;
                break;
            }
            err_bound += diff * lb.abs().max(ub.abs());
            if !err_bound.is_finite() || err_bound > 1e-9 {
                all_int = false;
                break;
            }
        }
        *flag = all_int;
    }
    res
}

/// Runs all enabled local cut separators for one shallow-node round.
pub(super) fn separate_all_local_cuts(
    ctx: &LocalSepCtx<'_>,
    basis: &Basis,
    toggles: &SolverToggles,
    depth: u32,
) -> Vec<LocalCut> {
    let mut pool = Vec::new();
    if toggles.is_enabled(Component::Gmi) && ctx.lp.num_rows <= 2_000 {
        let max_rows = if depth <= 2 { 36 } else { 20 };
        separate_local_gmi(ctx, basis, max_rows, &mut pool);
    }
    if toggles.is_enabled(Component::Cmir) {
        separate_local_cmir(ctx, &mut pool);
    }
    if toggles.is_enabled(Component::KnapsackCover) {
        separate_local_cover(ctx, &mut pool);
    }
    pool
}

/// Selects up to `limit` mutually orthogonal high-scoring local cuts.
pub(super) fn select_orthogonal_cuts(
    pool: &[LocalCut],
    obj: &[f64],
    max_cut_nnz: usize,
    limit: usize,
    num_rows: usize,
) -> Vec<LocalCut> {
    if limit == 0 || pool.is_empty() {
        return Vec::new();
    }
    let max_cos = if num_rows <= 64 { 0.96 } else { MAX_COSINE_SIM };
    let obj_norm = obj.iter().map(|c| c * c).sum::<f64>().sqrt();
    let denom_nnz = max_cut_nnz.max(1) as f64;
    let scores: Vec<f64> = pool
        .iter()
        .map(|cut| {
            let density = (cut.cols.len() as f64 / denom_nnz).clamp(0.0, 1.0);
            let sparsity_mult = 1.0 - 0.15 * density;
            let obj_par = if obj_norm > 1e-12 && cut.norm > 1e-12 {
                let dot: f64 = cut
                    .cols
                    .iter()
                    .zip(cut.vals.iter())
                    .map(|(&c, &v)| obj[c] * v)
                    .sum();
                (dot.abs() / (obj_norm * cut.norm)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            cut.efficacy * sparsity_mult * (1.0 + 0.25 * obj_par)
        })
        .collect();

    let mut order: Vec<usize> = (0..pool.len()).collect();
    order.sort_by(|&i, &j| {
        scores[j]
            .total_cmp(&scores[i])
            .then_with(|| pool[j].efficacy.total_cmp(&pool[i].efficacy))
            .then_with(|| pool[i].cols.len().cmp(&pool[j].cols.len()))
            .then_with(|| pool[i].rhs.total_cmp(&pool[j].rhs))
            .then_with(|| pool[i].family.cmp(pool[j].family))
    });

    let mut cos_work = vec![0.0_f64; obj.len()];
    let mut selected: Vec<LocalCut> = Vec::with_capacity(limit.min(pool.len()));
    for idx in order {
        if selected.len() >= limit {
            break;
        }
        let cand = &pool[idx];
        for (&c, &v) in cand.cols.iter().zip(cand.vals.iter()) {
            cos_work[c] = v;
        }
        let mut parallel = false;
        for prev in &selected {
            let mut dot = 0.0_f64;
            for (&c, &v) in prev.cols.iter().zip(prev.vals.iter()) {
                dot += cos_work[c] * v;
            }
            if (dot / (cand.norm * prev.norm).max(1e-15)).abs() > max_cos {
                parallel = true;
                break;
            }
        }
        for &c in &cand.cols {
            cos_work[c] = 0.0;
        }
        if !parallel {
            selected.push(cand.clone());
        }
    }
    selected
}

pub(super) fn finalize_local_cut(
    ctx: &LocalSepCtx<'_>,
    acc: &LocalAcc,
    raw_rhs: f64,
    family: &'static str,
) -> Option<LocalCut> {
    if !raw_rhs.is_finite() {
        return None;
    }
    let mut cols = Vec::with_capacity(acc.idx.len());
    let mut vals = Vec::with_capacity(acc.idx.len());
    let mut rhs = raw_rhs;
    let mut max_abs = 0.0_f64;

    for &c in &acc.idx {
        let v = acc.vals[c];
        if !v.is_finite() {
            return None;
        }
        if v.abs() <= DROP_COEFF_TOL {
            if v > 0.0 {
                if ctx.node_lb[c].is_finite() {
                    rhs -= v * ctx.node_lb[c];
                    continue;
                }
            } else if v < 0.0 && ctx.node_ub[c].is_finite() {
                rhs -= v * ctx.node_ub[c];
                continue;
            }
            if v == 0.0 {
                continue;
            }
        }
        cols.push(c);
        vals.push(v);
        max_abs = max_abs.max(v.abs());
    }

    if cols.is_empty() || cols.len() > ctx.max_cut_nnz || max_abs <= 1e-12 || !rhs.is_finite() {
        return None;
    }

    let inv_scale = 1.0 / max_abs;
    rhs *= inv_scale;
    let mut min_abs = f64::INFINITY;
    let mut norm_sq = 0.0_f64;
    let mut lhs_lp = 0.0_f64;
    for (k, v) in vals.iter_mut().enumerate() {
        *v *= inv_scale;
        min_abs = min_abs.min(v.abs());
        norm_sq += *v * *v;
        lhs_lp += *v * ctx.primal[cols[k]];
    }
    if min_abs <= 0.0 || (1.0 / min_abs) > MAX_DYN_RANGE || rhs.abs() > 1e8 {
        return None;
    }
    rhs += RHS_SAFETY_EPS * (1.0 + rhs.abs());

    let norm = norm_sq.sqrt();
    if norm <= 1e-12 {
        return None;
    }
    let efficacy = (lhs_lp - rhs) / norm;
    if efficacy < MIN_EFFICACY {
        return None;
    }
    Some(LocalCut {
        cols,
        vals,
        rhs,
        efficacy,
        norm,
        family,
    })
}

fn separate_local_gmi(
    ctx: &LocalSepCtx<'_>,
    basis: &Basis,
    max_rows: usize,
    out: &mut Vec<LocalCut>,
) {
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
    if frac_rows.is_empty() {
        return;
    }
    frac_rows.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.1.cmp(&b.1)));
    frac_rows.truncate(max_rows);

    let mut factor = BasisFactor::new(m);
    let fac = factor.factorize(m, |pos, col_out| {
        let v = basis.basic_vars[pos];
        if v < n {
            for idx in ctx.lp.col_starts[v]..ctx.lp.col_starts[v + 1] {
                col_out.push((ctx.lp.col_rows[idx], ctx.lp.col_vals[idx]));
            }
        } else {
            col_out.push((v - n, -1.0));
        }
    });
    if !fac.singular_cols.is_empty() {
        return;
    }

    let mut rho = SparseVec::default();
    let mut alpha_acc = LocalAcc::new(n + m);
    let mut cut_acc = LocalAcc::new(n);

    for (p, v_p, _) in frac_rows {
        factor.btran_unit(p, &mut rho);
        if rho.is_empty() {
            continue;
        }
        if let Some(cut) = build_local_gmi_row(ctx, basis, v_p, &rho, &mut alpha_acc, &mut cut_acc)
        {
            out.push(cut);
        }
    }
}

struct GmiTableauRow {
    f0: f64,
    terms: Vec<(usize, f64, f64, bool)>,
}

fn extract_gmi_tableau_terms(
    ctx: &LocalSepCtx<'_>,
    basis: &Basis,
    v_p: usize,
    rho: &SparseVec,
    alpha_acc: &mut LocalAcc,
) -> Option<GmiTableauRow> {
    let lp = ctx.lp;
    let n = lp.num_cols;
    alpha_acc.clear();

    for (&r, &rho_r) in rho.indices.iter().zip(rho.values.iter()) {
        if rho_r.abs() > 1e8 {
            return None;
        }
        for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
            let c = lp.row_cols[pos];
            if !matches!(basis.var_status[c], VarStatus::Basic(_)) {
                alpha_acc.add(c, rho_r * lp.row_vals[pos]);
            }
        }
        let logical = n + r;
        if !matches!(basis.var_status[logical], VarStatus::Basic(_)) {
            alpha_acc.add(logical, -rho_r);
        }
    }

    let mut rhs_exact = 0.0_f64;
    let mut terms: Vec<(usize, f64, f64, bool)> = Vec::with_capacity(alpha_acc.idx.len());

    for &j in &alpha_acc.idx {
        let alpha = alpha_acc.vals[j];
        if alpha.abs() > 1e7 {
            return None;
        }
        if alpha.abs() <= 1e-12 {
            continue;
        }
        let (lb, ub) = if j < n {
            (ctx.node_lb[j], ctx.node_ub[j])
        } else {
            let r = j - n;
            (lp.row_lhs[r], lp.row_rhs[r])
        };
        match basis.var_status[j] {
            VarStatus::Fixed => {
                if !lb.is_finite() || !ub.is_finite() || (ub - lb).abs() * alpha.abs() > 1e-11 {
                    return None;
                }
                rhs_exact -= alpha * lb;
            }
            VarStatus::AtLower => {
                if !lb.is_finite() {
                    return None;
                }
                rhs_exact -= alpha * lb;
                terms.push((j, alpha, lb, true));
            }
            VarStatus::AtUpper => {
                if !ub.is_finite() {
                    return None;
                }
                rhs_exact -= alpha * ub;
                terms.push((j, -alpha, ub, false));
            }
            VarStatus::Zero => return None,
            VarStatus::Basic(_) => {}
        }
    }

    let x_p = ctx.primal[v_p];
    if !rhs_exact.is_finite() || (rhs_exact - x_p).abs() > 1e-3 * (1.0 + x_p.abs()) {
        return None;
    }
    let f0 = rhs_exact - rhs_exact.floor();
    if !(GMI_FRAC_MIN..=GMI_FRAC_MAX).contains(&f0) {
        return None;
    }
    Some(GmiTableauRow { f0, terms })
}

fn build_local_gmi_row(
    ctx: &LocalSepCtx<'_>,
    basis: &Basis,
    v_p: usize,
    rho: &SparseVec,
    alpha_acc: &mut LocalAcc,
    cut_acc: &mut LocalAcc,
) -> Option<LocalCut> {
    let tab = extract_gmi_tableau_terms(ctx, basis, v_p, rho, alpha_acc)?;
    let lp = ctx.lp;
    let n = lp.num_cols;
    cut_acc.clear();
    let mut cut_rhs = -1.0_f64;
    for &(j, a_bar, bound_val, is_lower) in &tab.terms {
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
            if fj <= tab.f0 {
                fj / tab.f0
            } else {
                (1.0 - fj) / (1.0 - tab.f0)
            }
        } else if a_bar >= 0.0 {
            a_bar / tab.f0
        } else {
            -a_bar / (1.0 - tab.f0)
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
    finalize_local_cut(ctx, cut_acc, cut_rhs, "node_gmi")
}
