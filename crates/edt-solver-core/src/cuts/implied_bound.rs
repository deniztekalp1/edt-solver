//! Exact Implied-Bound (VUB / VLB) cut separator and 1-row implied-bound strengthening.
//!
//! Extracts exact binary-to-variable implied upper and lower bounds
//! (`lit = 1 => x_k <= b1` or `lit = 1 => x_k >= lb1`) from 2-variable and bounded
//! multi-variable rows of `LpProblem` for both continuous and integer variables and
//! both positive (`x_j`) and complemented (`1 - x_j`) binary literals.

use crate::cuts::Cut;
use crate::cuts::pool::{
    CutContext, DenseAcc, collect_merged_row, emit_forced_zero_cuts, is_unfixed_bin01, lit_is_neg,
    lit_lp_val, lit_neg, lit_pos, lit_var,
};
use crate::cuts::sep_kernel::{
    StampSet, add_lit_term, for_each_finite_row_side, max_bound_for_le, min_bound_for_le,
    sort_dedup_vec, update_best_cut,
};
use crate::lp::LpProblem;

const MAX_EXTRACT_ROW_LEN: usize = 128;
const MAX_PAIR_PRODUCT: usize = 512;
const MAX_TOTAL_IMPLS: usize = 250_000;
const MAX_EXTRACT_WORK: usize = 1_500_000;
const MAX_IMPLS_PER_COL: usize = 32;

const MAX_STRENGTHEN_ROW_LEN: usize = 128;
const MAX_CAND_LITS_PER_ROW: usize = 24;
const MAX_DIRECT_CUTS_PER_ROUND: usize = 45;
const MAX_STRENGTHEN_CUTS_PER_ROUND: usize = 45;
const MAX_SEP_WORK: usize = 600_000;
const MIN_LIT_LP: f64 = 1e-4;
const MIN_STRENGTHEN_LIT_LP: f64 = 1e-3;
const MIN_COEFF_ABS: f64 = 1e-7;
const MAX_BOUND_ABS: f64 = 1e9;

#[derive(Clone, Copy)]
struct ImplBound {
    col: usize,
    is_ub: bool,
    bound: f64,
}

/// Precomputed exact binary-to-variable implied bounds over `2 * num_cols` literals.
#[derive(Default)]
pub(super) struct ImpliedBoundTable {
    lit_impls: Vec<Vec<ImplBound>>,
    col_impls: Vec<Vec<(usize, bool)>>,
    forced_zero: Vec<usize>,
    has_impls: bool,
}

struct TableBuilder<'a> {
    lp: &'a LpProblem,
    is_int: &'a [bool],
    lit_impls: Vec<Vec<ImplBound>>,
    forced_zero: Vec<usize>,
    total_impls: usize,
    work_rem: usize,
}

impl TableBuilder<'_> {
    fn record_target_bound(
        &mut self,
        lit: usize,
        col_k: usize,
        a_k: f64,
        rhs_lit1: f64,
        err_pair: f64,
    ) {
        let (is_ub, lb_k, ub_k) = (a_k > 0.0, self.lp.col_lb[col_k], self.lp.col_ub[col_k]);
        let (sign, opp_b, cur_b) = if is_ub {
            (1.0, lb_k, ub_k)
        } else {
            (-1.0, -ub_k, -lb_k)
        };
        let raw = (rhs_lit1 + err_pair) / a_k.abs();
        let mut s_bnd = raw + 1e-9 * (1.0 + raw.abs());
        if self.is_int[col_k] && s_bnd.abs() <= 1e12 {
            s_bnd = s_bnd.floor();
        }
        if opp_b.is_finite() && s_bnd < opp_b - 1e-5 * (1.0 + opp_b.abs()) {
            self.forced_zero.push(lit);
        } else if !cur_b.is_finite() || s_bnd < cur_b - 1e-6 * (1.0 + cur_b.abs()) {
            let bound = sign
                * if opp_b.is_finite() {
                    s_bnd.max(opp_b)
                } else {
                    s_bnd
                };
            if self.total_impls < MAX_TOTAL_IMPLS
                && bound.is_finite()
                && bound.abs() <= MAX_BOUND_ABS
            {
                self.lit_impls[lit].push(ImplBound {
                    col: col_k,
                    is_ub,
                    bound,
                });
                self.total_impls += 1;
            }
        }
    }

    fn extract_row_dir(&mut self, terms: &[(usize, f64)], raw_rhs: f64) {
        if terms.len() < 2 || !raw_rhs.is_finite() {
            return;
        }
        let (mut inf_count, mut inf_pos, mut finite_min_sum, mut finite_abs_sum) =
            (0usize, 0usize, 0.0_f64, 0.0_f64);
        let (mut min_acts, mut bin_positions) = (Vec::with_capacity(terms.len()), Vec::new());

        for (pos, &(col, a)) in terms.iter().enumerate() {
            if !a.is_finite() {
                return;
            }
            let bnd = min_bound_for_le(self.lp, col, a);
            let ma = if bnd.is_finite() {
                a * bnd
            } else {
                f64::NEG_INFINITY
            };
            min_acts.push(ma);
            if ma.is_finite() {
                finite_min_sum += ma;
                finite_abs_sum += ma.abs();
            } else {
                inf_count += 1;
                inf_pos = pos;
                if inf_count > 1 {
                    return;
                }
            }
            if a.abs() >= MIN_COEFF_ABS && is_unfixed_bin01(self.lp, self.is_int, col) {
                bin_positions.push(pos);
            }
        }

        let target_count = if inf_count == 1 { 1 } else { terms.len() };
        if bin_positions.is_empty() || bin_positions.len() * target_count > MAX_PAIR_PRODUCT {
            return;
        }
        let err_pair = 1e-8 * (1.0 + raw_rhs.abs() + finite_abs_sum);
        let k_range = if inf_count == 1 {
            inf_pos..(inf_pos + 1)
        } else {
            0..terms.len()
        };

        for &pos_j in &bin_positions {
            let (col_j, a_j) = terms[pos_j];
            let (lit, w_j) = if a_j > 0.0 {
                (lit_pos(col_j), a_j)
            } else {
                (lit_neg(col_j), -a_j)
            };
            for pos_k in k_range.clone() {
                if pos_k == pos_j {
                    continue;
                }
                if self.work_rem == 0 || self.total_impls >= MAX_TOTAL_IMPLS {
                    return;
                }
                self.work_rem -= 1;
                let (col_k, a_k) = terms[pos_k];
                if a_k.abs() < MIN_COEFF_ABS {
                    continue;
                }
                let min_k = if min_acts[pos_k].is_finite() {
                    min_acts[pos_k]
                } else {
                    0.0
                };
                let b_pair = raw_rhs - (finite_min_sum - min_k - min_acts[pos_j]);
                if b_pair.is_finite() {
                    let rhs_lit1 = if a_j > 0.0 { b_pair - w_j } else { b_pair };
                    self.record_target_bound(lit, col_k, a_k, rhs_lit1, err_pair);
                }
            }
        }
    }

    fn finalize(mut self) -> ImpliedBoundTable {
        let mut col_refs: Vec<Vec<(usize, bool, f64)>> = vec![Vec::new(); self.lp.num_cols];
        for (lit, list) in self.lit_impls.iter_mut().enumerate() {
            if list.is_empty() {
                continue;
            }
            list.sort_by(|a, b| a.col.cmp(&b.col).then_with(|| a.is_ub.cmp(&b.is_ub)));
            list.dedup_by(|later, kept| {
                let same = later.col == kept.col && later.is_ub == kept.is_ub;
                if same {
                    kept.bound = if kept.is_ub {
                        kept.bound.min(later.bound)
                    } else {
                        kept.bound.max(later.bound)
                    };
                }
                same
            });
            for &ib in list.iter() {
                col_refs[ib.col].push((lit, ib.is_ub, ib.bound));
            }
        }

        let col_impls = col_refs
            .into_iter()
            .enumerate()
            .map(|(col, mut refs)| {
                if refs.len() > MAX_IMPLS_PER_COL {
                    let (lb, ub) = (self.lp.col_lb[col], self.lp.col_ub[col]);
                    refs.sort_by(|a, b| {
                        bound_improvement(b.1, b.2, lb, ub)
                            .total_cmp(&bound_improvement(a.1, a.2, lb, ub))
                            .then_with(|| a.0.cmp(&b.0))
                    });
                    refs.truncate(MAX_IMPLS_PER_COL);
                }
                refs.into_iter()
                    .map(|(lit, is_ub, _)| (lit, is_ub))
                    .collect()
            })
            .collect();

        sort_dedup_vec(&mut self.forced_zero);
        let has_impls =
            !self.forced_zero.is_empty() || self.lit_impls.iter().any(|list| !list.is_empty());
        ImpliedBoundTable {
            lit_impls: self.lit_impls,
            col_impls,
            forced_zero: self.forced_zero,
            has_impls,
        }
    }
}

fn bound_improvement(is_ub: bool, bound: f64, lb: f64, ub: f64) -> f64 {
    let (cur, diff) = if is_ub {
        (ub, ub - bound)
    } else {
        (lb, bound - lb)
    };
    if cur.is_finite() { diff.max(0.0) } else { 1e12 }
}

impl ImpliedBoundTable {
    /// Builds exact implied upper and lower bounds from original rows `0..orig_num_rows`.
    pub(super) fn build(lp: &LpProblem, is_int: &[bool], orig_num_rows: usize) -> Self {
        if !(0..lp.num_cols).any(|c| is_unfixed_bin01(lp, is_int, c)) {
            return Self::default();
        }
        let mut builder = TableBuilder {
            lp,
            is_int,
            lit_impls: vec![Vec::new(); lp.num_cols * 2],
            forced_zero: Vec::new(),
            total_impls: 0,
            work_rem: MAX_EXTRACT_WORK,
        };
        let init_work_rem = builder.work_rem;
        let mut terms: Vec<(usize, f64)> = Vec::new();

        for r in 0..orig_num_rows {
            if builder.work_rem == 0 || builder.total_impls >= MAX_TOTAL_IMPLS {
                break;
            }
            if !(2..=MAX_EXTRACT_ROW_LEN).contains(&(lp.row_starts[r + 1] - lp.row_starts[r])) {
                continue;
            }
            for_each_finite_row_side(lp, r, |_, sign, rhs| {
                if builder.work_rem > 0 && builder.total_impls < MAX_TOTAL_IMPLS {
                    collect_merged_row(lp, r, sign, &mut terms);
                    builder.extract_row_dir(&terms, rhs);
                }
            });
        }
        crate::work::add(
            (init_work_rem.saturating_sub(builder.work_rem) as u64)
                .saturating_add(orig_num_rows as u64)
                .max(1),
        );
        builder.finalize()
    }

    fn lookup_bound(&self, lit: usize, col: usize, is_ub: bool) -> Option<f64> {
        let list = &self.lit_impls[lit];
        list.binary_search_by(|ib| ib.col.cmp(&col).then_with(|| ib.is_ub.cmp(&is_ub)))
            .ok()
            .map(|idx| list[idx].bound)
    }
}

fn eval_direct_ib_cut(
    ctx: &CutContext<'_>,
    lit: usize,
    lv: f64,
    ib: ImplBound,
    cut_acc: &mut DenseAcc,
) -> Option<Cut> {
    let (x_coeff, base_b, delta) = if ib.is_ub {
        (1.0, ctx.lp.col_ub[ib.col], ctx.lp.col_ub[ib.col] - ib.bound)
    } else {
        (
            -1.0,
            -ctx.lp.col_lb[ib.col],
            ib.bound - ctx.lp.col_lb[ib.col],
        )
    };
    if !base_b.is_finite()
        || delta <= 1e-6 * (1.0 + base_b.abs())
        || x_coeff * ctx.primal[ib.col] + delta * lv - base_b <= 1e-4 * (1.0 + delta)
    {
        return None;
    }
    cut_acc.clear();
    cut_acc.add(ib.col, x_coeff);
    let mut rhs = base_b;
    add_lit_term(cut_acc, lit, delta, &mut rhs);
    ctx.finalize_cut(cut_acc, rhs)
}

fn separate_direct_ib_cuts(
    ctx: &CutContext<'_>,
    table: &ImpliedBoundTable,
    cut_acc: &mut DenseAcc,
    out: &mut Vec<Cut>,
) {
    let mut emitted = emit_forced_zero_cuts(
        ctx,
        &table.forced_zero,
        MAX_DIRECT_CUTS_PER_ROUND,
        cut_acc,
        out,
    );
    let mut work_rem = MAX_SEP_WORK / 2;

    'lits: for (lit, list) in table.lit_impls.iter().enumerate() {
        let lv = lit_lp_val(ctx.primal, lit);
        if list.is_empty() || lv <= MIN_LIT_LP {
            continue;
        }
        for &ib in list {
            if emitted >= MAX_DIRECT_CUTS_PER_ROUND || work_rem == 0 {
                break 'lits;
            }
            work_rem -= 1;
            if let Some(cut) = eval_direct_ib_cut(ctx, lit, lv, ib, cut_acc) {
                out.push(cut);
                emitted += 1;
            }
        }
    }
}

fn eval_strengthen_row_with_lit(
    ctx: &CutContext<'_>,
    table: &ImpliedBoundTable,
    terms: &[(usize, f64)],
    rhs_act: (f64, f64),
    lit: usize,
    cut_acc: &mut DenseAcc,
) -> Option<Cut> {
    let ((rhs, act_lp), j, lv) = (rhs_act, lit_var(lit), lit_lp_val(ctx.primal, lit));
    let (mut a_j, mut m1, mut abs_sum) = (0.0_f64, 0.0_f64, 0.0_f64);

    for &(col, a) in terms {
        if col == j {
            a_j = a;
            continue;
        }
        let bnd = if a > 0.0 {
            table
                .lookup_bound(lit, col, true)
                .map_or(ctx.lp.col_ub[col], |ib| ctx.lp.col_ub[col].min(ib))
        } else {
            table
                .lookup_bound(lit, col, false)
                .map_or(ctx.lp.col_lb[col], |ib| ctx.lp.col_lb[col].max(ib))
        };
        if !bnd.is_finite() {
            return None;
        }
        let contrib = a * bnd;
        m1 += contrib;
        abs_sum += contrib.abs();
    }

    let delta =
        (if lit_is_neg(lit) { rhs } else { rhs - a_j }) - (m1 + 1e-8 * (1.0 + rhs.abs() + abs_sum));
    if !delta.is_finite()
        || delta <= 1e-5 * (1.0 + rhs.abs())
        || (act_lp - rhs) + delta * lv <= 1e-4
    {
        return None;
    }

    cut_acc.clear();
    for &(col, a) in terms {
        cut_acc.add(col, a);
    }
    let mut new_rhs = rhs;
    add_lit_term(cut_acc, lit, delta, &mut new_rhs);
    ctx.finalize_cut(cut_acc, new_rhs)
}

fn collect_row_cand_lits(
    ctx: &CutContext<'_>,
    table: &ImpliedBoundTable,
    terms: &[(usize, f64)],
    seen: &mut StampSet,
    cand_lits: &mut Vec<(usize, f64)>,
) {
    cand_lits.clear();
    let mut push_lit = |lit: usize| {
        if !seen.contains(lit) {
            let lv = lit_lp_val(ctx.primal, lit);
            if lv > MIN_STRENGTHEN_LIT_LP {
                seen.mark(lit);
                cand_lits.push((lit, lv));
            }
        }
    };
    for &(col, a) in terms {
        let need_ub = a > 0.0;
        for &(lit, is_ub) in &table.col_impls[col] {
            if is_ub == need_ub {
                push_lit(lit);
            }
        }
        if is_unfixed_bin01(ctx.lp, ctx.is_int, col) {
            push_lit(lit_pos(col));
            push_lit(lit_neg(col));
        }
    }
    cand_lits.sort_by(|lhs, rhs| rhs.1.total_cmp(&lhs.1).then_with(|| lhs.0.cmp(&rhs.0)));
    cand_lits.truncate(MAX_CAND_LITS_PER_ROW);
}

fn separate_row_strengthening(
    ctx: &CutContext<'_>,
    table: &ImpliedBoundTable,
    cut_acc: &mut DenseAcc,
    out: &mut Vec<Cut>,
) {
    let lp = ctx.lp;
    let mut lit_seen = StampSet::new(lp.num_cols * 2);
    let (mut terms, mut cand_lits) = (Vec::new(), Vec::new());
    let (mut emitted, mut work_rem) = (0usize, MAX_SEP_WORK);

    for r in 0..ctx.orig_num_rows {
        if emitted >= MAX_STRENGTHEN_CUTS_PER_ROUND || work_rem == 0 {
            break;
        }
        if !(2..=MAX_STRENGTHEN_ROW_LEN).contains(&(lp.row_starts[r + 1] - lp.row_starts[r])) {
            continue;
        }
        for_each_finite_row_side(lp, r, |_, sign, rhs| {
            if emitted >= MAX_STRENGTHEN_CUTS_PER_ROUND || work_rem == 0 {
                return;
            }
            collect_merged_row(lp, r, sign, &mut terms);
            if terms.len() < 2 {
                return;
            }
            let (mut act_lp, mut inf_max) = (0.0_f64, 0usize);
            for &(col, a) in &terms {
                act_lp += a * ctx.primal[col];
                inf_max += usize::from(!max_bound_for_le(lp, col, a).is_finite());
            }
            if inf_max > 16 {
                return;
            }
            lit_seen.clear();
            collect_row_cand_lits(ctx, table, &terms, &mut lit_seen, &mut cand_lits);
            let mut best_cut = None;
            for &(lit, _) in &cand_lits {
                if work_rem < terms.len() {
                    work_rem = 0;
                    break;
                }
                work_rem -= terms.len();
                update_best_cut(
                    &mut best_cut,
                    eval_strengthen_row_with_lit(ctx, table, &terms, (rhs, act_lp), lit, cut_acc),
                );
            }
            if let Some(cut) = best_cut {
                out.push(cut);
                emitted += 1;
            }
        });
    }
}

/// Separates direct implied-bound cuts and 1-row implied-bound strengthened cuts from `table`.
pub(super) fn separate_implied_bound_cuts(
    ctx: &CutContext<'_>,
    table: &ImpliedBoundTable,
    out: &mut Vec<Cut>,
) {
    if !table.has_impls {
        return;
    }
    let mut cut_acc = DenseAcc::new(ctx.lp.num_cols);
    let impl_count: usize = table.lit_impls.iter().map(Vec::len).sum();
    crate::work::add((ctx.orig_num_rows + ctx.lp.num_cols + impl_count).max(1) as u64);
    separate_direct_ib_cuts(ctx, table, &mut cut_acc, out);
    separate_row_strengthening(ctx, table, &mut cut_acc, out);
}
