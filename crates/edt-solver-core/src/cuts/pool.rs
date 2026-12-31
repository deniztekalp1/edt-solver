//! Cut finalization, orthogonality filtering, VUB detection, and dense-accumulator helpers.

use crate::cuts::clique::CliqueGraph;
use crate::cuts::implied_bound::ImpliedBoundTable;
use crate::cuts::mcf_graph::McfGraph;
use crate::cuts::{
    Cut, DROP_COEFF_TOL, MAX_COSINE_SIM, MAX_DYN_RANGE, MIN_EFFICACY, RHS_SAFETY_EPS, VubInfo,
};
use crate::lp::LpProblem;
use crate::problem::{MipProblem, VarType};
use crate::toggles::{Component, SolverToggles};

pub(super) struct RootCutPrecomp {
    pub(super) orig_num_rows: usize,
    pub(super) max_cut_nnz: usize,
    pub(super) obj_norm: f64,
    pub(super) is_int: Vec<bool>,
    pub(super) is_bin: Vec<bool>,
    pub(super) row_is_int_slack: Vec<bool>,
    pub(super) vubs: Vec<Option<VubInfo>>,
    pub(super) clique_graph: CliqueGraph,
    pub(super) implied_bounds: ImpliedBoundTable,
    pub(super) mcf_graph: McfGraph,
    pub(super) cos_work: Vec<f64>,
}

impl RootCutPrecomp {
    pub(super) fn build(
        reduced: &MipProblem,
        lp: &LpProblem,
        orig_num_rows: usize,
        toggles: &SolverToggles,
    ) -> Option<Self> {
        let is_int: Vec<bool> = reduced
            .vars
            .iter()
            .map(|v| matches!(v.var_type, VarType::Binary | VarType::Integer))
            .collect();
        if !is_int.iter().any(|&b| b) {
            return None;
        }
        let is_bin: Vec<bool> = reduced
            .vars
            .iter()
            .enumerate()
            .map(|(j, v)| {
                v.var_type == VarType::Binary && lp.col_lb[j] >= -1e-9 && lp.col_ub[j] <= 1.0 + 1e-9
            })
            .collect();
        let obj_norm = lp.obj.iter().map(|c| c * c).sum::<f64>().sqrt();
        let clique_graph = if toggles.is_enabled(Component::CliqueCuts) {
            CliqueGraph::build(lp, &is_int, orig_num_rows)
        } else {
            CliqueGraph::default()
        };
        let implied_bounds = if toggles.is_enabled(Component::ImpliedBoundCuts) {
            ImpliedBoundTable::build(lp, &is_int, orig_num_rows)
        } else {
            ImpliedBoundTable::default()
        };
        let vubs = detect_vubs_in_prefix(reduced, lp, orig_num_rows);
        let mcf_graph = if toggles.is_enabled(Component::McfCuts) {
            McfGraph::build(lp, &is_int, &vubs, orig_num_rows)
        } else {
            McfGraph::default()
        };
        crate::work::add((lp.num_rows + lp.num_cols + lp.row_vals.len()).max(1) as u64);
        Some(Self {
            orig_num_rows,
            max_cut_nnz: lp.num_cols.max(60),
            obj_norm,
            row_is_int_slack: detect_integer_slack_rows_in_prefix(lp, &is_int, orig_num_rows),
            vubs,
            clique_graph,
            implied_bounds,
            mcf_graph,
            is_int,
            is_bin,
            cos_work: vec![0.0_f64; lp.num_cols],
        })
    }
}

const CUT_FAMILIES: [&str; 9] = [
    Component::Cmir.as_str(),
    Component::FlowCover.as_str(),
    Component::KnapsackCover.as_str(),
    "clique",
    "implied_bound",
    Component::ZeroHalf.as_str(),
    Component::McfCuts.as_str(),
    Component::Gmi.as_str(),
    Component::StrongCg.as_str(),
];

/// Reusable O(1)-clear sparse-over-dense `f64` accumulator for cut separators.
pub(super) struct DenseAcc {
    pub(super) vals: Vec<f64>,
    mark: Vec<u32>,
    pub(super) idx: Vec<usize>,
    stamp: u32,
}

impl DenseAcc {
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
    pub(super) fn get(&self, col: usize) -> f64 {
        if self.mark[col] == self.stamp {
            self.vals[col]
        } else {
            0.0
        }
    }

    pub(super) fn copy_from(&mut self, other: &DenseAcc) {
        self.clear();
        for &c in &other.idx {
            self.add(c, other.vals[c]);
        }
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

    pub(super) fn retain_nonzero(&mut self, tol: f64) {
        let vals = &mut self.vals;
        let mark = &mut self.mark;
        self.idx.retain(|&c| {
            if vals[c].abs() > tol {
                true
            } else {
                mark[c] = 0;
                vals[c] = 0.0;
                false
            }
        });
    }
}

/// Shared read-only context passed to every root cut-family separator.
pub(super) struct CutContext<'a> {
    pub(super) lp: &'a LpProblem,
    pub(super) primal: &'a [f64],
    pub(super) is_int: &'a [bool],
    pub(super) is_bin: &'a [bool],
    pub(super) row_is_int_slack: &'a [bool],
    pub(super) vubs: &'a [Option<VubInfo>],
    pub(super) orig_num_rows: usize,
    pub(super) max_cut_nnz: usize,
}

impl CutContext<'_> {
    pub(super) fn finalize_cut(&self, acc: &DenseAcc, raw_rhs: f64) -> Option<Cut> {
        finalize_and_filter_cut(
            self.lp,
            self.primal,
            &acc.idx,
            &acc.vals,
            raw_rhs,
            self.max_cut_nnz,
        )
    }
}

/// Safely drops tiny coefficients (relaxing RHS using variable bounds), normalizes the cut,
/// checks conditioning, sparsity, and efficacy, and returns `Some(Cut)` if valid and useful.
pub(super) fn finalize_and_filter_cut(
    lp: &LpProblem,
    primal: &[f64],
    indices: &[usize],
    dense_vals: &[f64],
    raw_rhs: f64,
    max_cut_nnz: usize,
) -> Option<Cut> {
    finalize_and_filter_cut_with_bounds(
        &lp.col_lb,
        &lp.col_ub,
        primal,
        indices,
        dense_vals,
        raw_rhs,
        max_cut_nnz,
    )
}

pub(super) fn finalize_and_filter_cut_with_bounds(
    col_lb: &[f64],
    col_ub: &[f64],
    primal: &[f64],
    indices: &[usize],
    dense_vals: &[f64],
    raw_rhs: f64,
    max_cut_nnz: usize,
) -> Option<Cut> {
    if !raw_rhs.is_finite() {
        return None;
    }

    let mut cols = Vec::with_capacity(indices.len());
    let mut vals = Vec::with_capacity(indices.len());
    let mut rhs = raw_rhs;
    let mut max_abs = 0.0_f64;

    for &c in indices {
        let v = dense_vals[c];
        if !v.is_finite() {
            return None;
        }
        if v.abs() <= DROP_COEFF_TOL {
            if v > 0.0 {
                if col_lb[c].is_finite() {
                    let delta = v * col_lb[c];
                    rhs = rhs - delta + 4.0 * f64::EPSILON * (rhs.abs() + delta.abs());
                } else {
                    cols.push(c);
                    vals.push(v);
                    max_abs = max_abs.max(v.abs());
                }
            } else if v < 0.0 {
                if col_ub[c].is_finite() {
                    let delta = v * col_ub[c];
                    rhs = rhs - delta + 4.0 * f64::EPSILON * (rhs.abs() + delta.abs());
                } else {
                    cols.push(c);
                    vals.push(v);
                    max_abs = max_abs.max(v.abs());
                }
            }
            continue;
        }
        cols.push(c);
        vals.push(v);
        max_abs = max_abs.max(v.abs());
    }

    if cols.is_empty() || cols.len() > max_cut_nnz || max_abs <= 1e-12 || !rhs.is_finite() {
        return None;
    }

    let inv_scale = 1.0 / max_abs;
    rhs *= inv_scale;
    let mut min_abs = f64::INFINITY;
    let mut norm_sq = 0.0_f64;
    let mut lhs_lp = 0.0_f64;

    for (k, v) in vals.iter_mut().enumerate() {
        *v *= inv_scale;
        let a = v.abs();
        min_abs = min_abs.min(a);
        norm_sq += *v * *v;
        lhs_lp += *v * primal[cols[k]];
    }

    if min_abs <= 0.0 || (1.0 / min_abs) > MAX_DYN_RANGE || rhs.abs() > 1e8 {
        return None;
    }

    rhs += RHS_SAFETY_EPS * (1.0 + rhs.abs());

    let norm = norm_sq.sqrt();
    if norm <= 1e-12 {
        return None;
    }
    let viol = lhs_lp - rhs;
    let efficacy = viol / norm;
    if efficacy < MIN_EFFICACY {
        return None;
    }

    Some(Cut {
        cols,
        vals,
        rhs,
        efficacy,
        norm,
        family: "",
    })
}

pub(super) fn is_orthogonal(cand: &Cut, selected: &[Cut], cos_work: &mut [f64]) -> bool {
    for (&c, &v) in cand.cols.iter().zip(cand.vals.iter()) {
        cos_work[c] = v;
    }
    let mut parallel = false;
    for prev in selected {
        let mut dot = 0.0_f64;
        for (&c, &v) in prev.cols.iter().zip(prev.vals.iter()) {
            dot += cos_work[c] * v;
        }
        let cos = (dot / (cand.norm * prev.norm).max(1e-15)).abs();
        if cos > MAX_COSINE_SIM {
            parallel = true;
            break;
        }
    }
    for &c in &cand.cols {
        cos_work[c] = 0.0;
    }
    !parallel
}

#[cfg(test)]
pub(super) fn select_fair_orthogonal_cuts(
    pool: &[Cut],
    scores: &[f64],
    limit: usize,
    cos_work: &mut [f64],
) -> Vec<Cut> {
    let (indices, _) = select_fair_orthogonal_indices(pool, scores, limit, cos_work);
    indices.into_iter().map(|i| pool[i].clone()).collect()
}

pub(super) fn select_fair_orthogonal_indices(
    pool: &[Cut],
    scores: &[f64],
    limit: usize,
    cos_work: &mut [f64],
) -> (Vec<usize>, Vec<bool>) {
    if limit == 0 || pool.is_empty() {
        return (Vec::new(), vec![false; pool.len()]);
    }

    let mut order: Vec<usize> = (0..pool.len()).collect();
    order.sort_by(|&i, &j| {
        scores[j]
            .total_cmp(&scores[i])
            .then_with(|| pool[j].efficacy.total_cmp(&pool[i].efficacy))
            .then_with(|| pool[i].cols.len().cmp(&pool[j].cols.len()))
            .then_with(|| pool[i].rhs.total_cmp(&pool[j].rhs))
            .then_with(|| pool[i].family.cmp(pool[j].family))
    });

    let mut fam_buckets: Vec<(f64, usize, Vec<usize>)> = Vec::with_capacity(CUT_FAMILIES.len());
    for (fam_rank, &fam) in CUT_FAMILIES.iter().enumerate() {
        let bucket: Vec<usize> = order
            .iter()
            .copied()
            .filter(|&idx| pool[idx].family == fam)
            .collect();
        if let Some(&top) = bucket.first() {
            fam_buckets.push((scores[top], fam_rank, bucket));
        }
    }
    fam_buckets.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut selected_idx: Vec<usize> = Vec::with_capacity(limit.min(pool.len()));
    let mut selected_cuts: Vec<Cut> = Vec::with_capacity(limit.min(pool.len()));
    let mut used = vec![false; pool.len()];

    if fam_buckets.len() > 1 {
        let quota = ((limit * 3) / (4 * fam_buckets.len())).clamp(1, 20);
        let mut cursors = vec![0usize; fam_buckets.len()];
        for _ in 0..quota {
            if selected_idx.len() >= limit {
                break;
            }
            let mut any_picked = false;
            for (f_idx, (_, _, bucket)) in fam_buckets.iter().enumerate() {
                if selected_idx.len() >= limit {
                    break;
                }
                while cursors[f_idx] < bucket.len() {
                    let cand_idx = bucket[cursors[f_idx]];
                    cursors[f_idx] += 1;
                    if used[cand_idx] {
                        continue;
                    }
                    if is_orthogonal(&pool[cand_idx], &selected_cuts, cos_work) {
                        used[cand_idx] = true;
                        selected_idx.push(cand_idx);
                        selected_cuts.push(pool[cand_idx].clone());
                        any_picked = true;
                        break;
                    }
                }
            }
            if !any_picked {
                break;
            }
        }
    }

    for &cand_idx in &order {
        if selected_idx.len() >= limit {
            break;
        }
        if used[cand_idx] {
            continue;
        }
        if is_orthogonal(&pool[cand_idx], &selected_cuts, cos_work) {
            used[cand_idx] = true;
            selected_idx.push(cand_idx);
            selected_cuts.push(pool[cand_idx].clone());
        }
    }
    (selected_idx, used)
}

/// Detects rows whose slack `s_i = sum_j a_ij x_j` is guaranteed to be integer-valued.
#[cfg(test)]
pub(super) fn detect_integer_slack_rows(lp: &LpProblem, is_int: &[bool]) -> Vec<bool> {
    detect_integer_slack_rows_in_prefix(lp, is_int, lp.num_rows)
}

pub(super) fn detect_integer_slack_rows_in_prefix(
    lp: &LpProblem,
    is_int: &[bool],
    orig_num_rows: usize,
) -> Vec<bool> {
    let limit = orig_num_rows.min(lp.num_rows);
    let mut res = vec![false; limit];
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
            let lb = lp.col_lb[c];
            let ub = lp.col_ub[c];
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

/// Detects simple Variable Upper Bounds `y <= coeff * z + const_ub` (`coeff > 0`, `z` binary)
/// from 2-variable `<=` or `>=` rows in `lp`.
#[cfg(test)]
pub(super) fn detect_vubs(reduced: &MipProblem, lp: &LpProblem) -> Vec<Option<VubInfo>> {
    detect_vubs_in_prefix(reduced, lp, lp.num_rows)
}

pub(super) fn detect_vubs_in_prefix(
    reduced: &MipProblem,
    lp: &LpProblem,
    orig_num_rows: usize,
) -> Vec<Option<VubInfo>> {
    let mut vubs: Vec<Option<VubInfo>> = vec![None; lp.num_cols];

    for r in 0..orig_num_rows.min(lp.num_rows) {
        let start = lp.row_starts[r];
        let end = lp.row_starts[r + 1];
        if end - start != 2 {
            continue;
        }
        let c0 = lp.row_cols[start];
        let a0 = lp.row_vals[start];
        let c1 = lp.row_cols[start + 1];
        let a1 = lp.row_vals[start + 1];

        let mut try_pair = |cont: usize, a_cont: f64, bin: usize, a_bin: f64, rhs: f64| {
            let bin_is_01 = matches!(
                reduced.vars[bin].var_type,
                VarType::Binary | VarType::Integer
            ) && lp.col_lb[bin] >= -1e-9
                && lp.col_ub[bin] <= 1.0 + 1e-9;
            if reduced.vars[cont].var_type != VarType::Continuous || !bin_is_01 {
                return;
            }
            if a_cont > 1e-9 && a_bin < -1e-9 {
                let coeff = -a_bin / a_cont;
                let const_ub = rhs / a_cont;
                if coeff.is_finite() && coeff > 1e-9 && const_ub.abs() <= 1e9 {
                    let replace = vubs[cont].is_none_or(|prev| coeff < prev.coeff);
                    if replace {
                        vubs[cont] = Some(VubInfo {
                            bin_col: bin,
                            coeff,
                            const_ub,
                        });
                    }
                }
            }
        };

        if lp.row_rhs[r].is_finite() {
            try_pair(c0, a0, c1, a1, lp.row_rhs[r]);
            try_pair(c1, a1, c0, a0, lp.row_rhs[r]);
        }
        if lp.row_lhs[r].is_finite() {
            try_pair(c0, -a0, c1, -a1, -lp.row_lhs[r]);
            try_pair(c1, -a1, c0, -a0, -lp.row_lhs[r]);
        }
    }

    vubs
}

pub(super) fn var_lb(lp: &LpProblem, v: usize) -> f64 {
    if v < lp.num_cols {
        lp.col_lb[v]
    } else {
        lp.row_lhs[v - lp.num_cols]
    }
}

pub(super) fn var_ub(lp: &LpProblem, v: usize) -> f64 {
    if v < lp.num_cols {
        lp.col_ub[v]
    } else {
        lp.row_rhs[v - lp.num_cols]
    }
}

pub(super) fn eval_min_obj(lp: &LpProblem, primal: &[f64]) -> f64 {
    let mut sum = lp.min_obj_offset;
    for (&c, &x) in lp.obj.iter().zip(primal.iter()) {
        sum += c * x;
    }
    sum
}

/// Extracts `sign * row[r]` into `out` with duplicate columns merged and exact zeros dropped.
pub(super) fn collect_merged_row(lp: &LpProblem, r: usize, sign: f64, out: &mut Vec<(usize, f64)>) {
    out.clear();
    for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
        let v = sign * lp.row_vals[pos];
        if v != 0.0 {
            out.push((lp.row_cols[pos], v));
        }
    }
    if out.len() <= 1 || out.windows(2).all(|w| w[0].0 < w[1].0) {
        return;
    }
    out.sort_unstable_by_key(|&(c, _)| c);
    let mut write = 0usize;
    for read in 1..out.len() {
        if out[read].0 == out[write].0 {
            out[write].1 += out[read].1;
        } else {
            write += 1;
            out[write] = out[read];
        }
    }
    out.truncate(write + 1);
    out.retain(|&(_, v)| v != 0.0);
}

#[inline]
pub(super) const fn lit_pos(col: usize) -> usize {
    col << 1
}

#[inline]
pub(super) const fn lit_neg(col: usize) -> usize {
    (col << 1) | 1
}

#[inline]
pub(super) const fn lit_var(lit: usize) -> usize {
    lit >> 1
}

#[inline]
pub(super) const fn lit_is_neg(lit: usize) -> bool {
    (lit & 1) == 1
}

#[inline]
pub(super) fn is_unfixed_bin01(lp: &LpProblem, is_int: &[bool], col: usize) -> bool {
    is_int[col]
        && lp.col_lb[col] >= -1e-9
        && lp.col_lb[col] <= 1e-9
        && lp.col_ub[col] >= 1.0 - 1e-9
        && lp.col_ub[col] <= 1.0 + 1e-9
}

#[inline]
pub(super) fn lit_lp_val(primal: &[f64], lit: usize) -> f64 {
    let x = primal[lit_var(lit)].clamp(0.0, 1.0);
    if lit_is_neg(lit) { 1.0 - x } else { x }
}

pub(super) fn emit_forced_zero_cuts(
    ctx: &CutContext<'_>,
    forced_zero: &[usize],
    limit: usize,
    cut_acc: &mut DenseAcc,
    out: &mut Vec<Cut>,
) -> usize {
    let mut emitted = 0usize;
    for &lit in forced_zero {
        if emitted >= limit {
            break;
        }
        if lit_lp_val(ctx.primal, lit) > 1e-3 {
            cut_acc.clear();
            let col = lit_var(lit);
            let rhs = if lit_is_neg(lit) {
                cut_acc.add(col, -1.0);
                -1.0
            } else {
                cut_acc.add(col, 1.0);
                0.0
            };
            if let Some(cut) = ctx.finalize_cut(cut_acc, rhs) {
                out.push(cut);
                emitted += 1;
            }
        }
    }
    emitted
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::problem::{ConstraintRow, ObjSense, RowSense, Variable};

    #[test]
    fn integer_slack_detection_rejects_near_integer_on_large_or_unbounded_domain() {
        let prob = MipProblem::new(
            "int_slack_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x_big".into(),
                    var_type: VarType::Integer,
                    lb: 0.0,
                    ub: 1e9,
                    obj: 0.0,
                },
                Variable {
                    name: "x_unb".into(),
                    var_type: VarType::Integer,
                    lb: 0.0,
                    ub: f64::INFINITY,
                    obj: 0.0,
                },
                Variable {
                    name: "x_bin".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 0.0,
                },
            ],
            vec![
                // Near-integer coeff on [0, 1e9]: diff * 1e9 = 0.5 -> NOT integral.
                ConstraintRow {
                    name: "r_big".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 10.0,
                    cols: vec![ColIdx(0)],
                    vals: vec![1.000_000_000_5],
                },
                // Near-integer coeff on unbounded int -> NOT integral.
                ConstraintRow {
                    name: "r_unb_near".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 10.0,
                    cols: vec![ColIdx(1)],
                    vals: vec![1.000_000_000_5],
                },
                // Exact integer coeff on unbounded int -> integral.
                ConstraintRow {
                    name: "r_unb_exact".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 10.0,
                    cols: vec![ColIdx(1)],
                    vals: vec![3.0],
                },
                // Tiny drift on binary var -> domain error 1e-12 <= 1e-9 -> integral.
                ConstraintRow {
                    name: "r_bin_tiny".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0,
                    cols: vec![ColIdx(2)],
                    vals: vec![1.0 + 1e-12],
                },
            ],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let flags = detect_integer_slack_rows(&lp, &[true, true, true]);
        assert_eq!(flags, vec![false, false, true, true]);
    }
}
