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

#[derive(Clone, Copy)]
struct ColImplRef {
    lit: usize,
    is_ub: bool,
    bound: f64,
}

struct RowDir<'a> {
    terms: &'a [(usize, f64)],
    rhs: f64,
    act_lp: f64,
}

/// Precomputed exact binary-to-variable implied bounds over `2 * num_cols` literals.
#[derive(Default)]
pub(super) struct ImpliedBoundTable {
    lit_impls: Vec<Vec<ImplBound>>,
    col_impls: Vec<Vec<ColImplRef>>,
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

impl<'a> TableBuilder<'a> {
    fn new(lp: &'a LpProblem, is_int: &'a [bool]) -> Self {
        Self {
            lp,
            is_int,
            lit_impls: vec![Vec::new(); lp.num_cols * 2],
            forced_zero: Vec::new(),
            total_impls: 0,
            work_rem: MAX_EXTRACT_WORK,
        }
    }

    fn push_impl(&mut self, lit: usize, col: usize, is_ub: bool, bound: f64) {
        if self.total_impls < MAX_TOTAL_IMPLS && bound.is_finite() && bound.abs() <= MAX_BOUND_ABS {
            self.lit_impls[lit].push(ImplBound { col, is_ub, bound });
            self.total_impls += 1;
        }
    }

    fn record_target_bound(
        &mut self,
        lit: usize,
        col_k: usize,
        a_k: f64,
        rhs_lit1: f64,
        err_pair: f64,
    ) {
        let (is_ub, lb_k, ub_k) = (a_k > 0.0, self.lp.col_lb[col_k], self.lp.col_ub[col_k]);
        // Normalize both `a_k > 0` (UB on `x_k`) and `a_k < 0` (LB on `x_k` == UB on `-x_k`).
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
            let clamped = if opp_b.is_finite() {
                s_bnd.max(opp_b)
            } else {
                s_bnd
            };
            self.push_impl(lit, col_k, is_ub, sign * clamped);
        }
    }

    fn extract_row_dir(&mut self, terms: &[(usize, f64)], raw_rhs: f64) {
        if terms.len() < 2 || !raw_rhs.is_finite() {
            return;
        }
        let (mut inf_count, mut inf_pos) = (0usize, 0usize);
        let (mut finite_min_sum, mut finite_abs_sum) = (0.0_f64, 0.0_f64);
        let mut min_acts = Vec::with_capacity(terms.len());
        let mut bin_positions = Vec::new();

        for (pos, &(col, a)) in terms.iter().enumerate() {
            if !a.is_finite() {
                return;
            }
            let bnd = if a > 0.0 {
                self.lp.col_lb[col]
            } else {
                self.lp.col_ub[col]
            };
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

        for &pos_j in &bin_positions {
            let (col_j, a_j) = terms[pos_j];
            let (lit, w_j) = if a_j > 0.0 {
                (lit_pos(col_j), a_j)
            } else {
                (lit_neg(col_j), -a_j)
            };
            let k_range = if inf_count == 1 {
                inf_pos..(inf_pos + 1)
            } else {
                0..terms.len()
            };
            for pos_k in k_range {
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
                if !b_pair.is_finite() {
                    continue;
                }
                let rhs_lit1 = if a_j > 0.0 { b_pair - w_j } else { b_pair };
                self.record_target_bound(lit, col_k, a_k, rhs_lit1, err_pair);
            }
        }
    }

    fn finalize(mut self) -> ImpliedBoundTable {
        let mut col_impls: Vec<Vec<ColImplRef>> = vec![Vec::new(); self.lp.num_cols];
        for (lit, list) in self.lit_impls.iter_mut().enumerate() {
            if list.is_empty() {
                continue;
            }
            list.sort_by(|a, b| a.col.cmp(&b.col).then_with(|| a.is_ub.cmp(&b.is_ub)));
            list.dedup_by(|later, kept| {
                if later.col == kept.col && later.is_ub == kept.is_ub {
                    kept.bound = if kept.is_ub {
                        kept.bound.min(later.bound)
                    } else {
                        kept.bound.max(later.bound)
                    };
                    true
                } else {
                    false
                }
            });
            for &ib in list.iter() {
                col_impls[ib.col].push(ColImplRef {
                    lit,
                    is_ub: ib.is_ub,
                    bound: ib.bound,
                });
            }
        }

        for (col, refs) in col_impls.iter_mut().enumerate() {
            if refs.len() <= MAX_IMPLS_PER_COL {
                continue;
            }
            let (lb, ub) = (self.lp.col_lb[col], self.lp.col_ub[col]);
            refs.sort_by(|a, b| {
                bound_improvement(b.is_ub, b.bound, lb, ub)
                    .total_cmp(&bound_improvement(a.is_ub, a.bound, lb, ub))
                    .then_with(|| a.lit.cmp(&b.lit))
            });
            refs.truncate(MAX_IMPLS_PER_COL);
        }

        self.forced_zero.sort_unstable();
        self.forced_zero.dedup();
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

#[inline]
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
        let mut builder = TableBuilder::new(lp, is_int);
        let init_work_rem = builder.work_rem;
        let mut terms: Vec<(usize, f64)> = Vec::new();

        for r in 0..orig_num_rows {
            if builder.work_rem == 0 || builder.total_impls >= MAX_TOTAL_IMPLS {
                break;
            }
            if !(2..=MAX_EXTRACT_ROW_LEN).contains(&(lp.row_starts[r + 1] - lp.row_starts[r])) {
                continue;
            }
            for (sign, rhs) in [(1.0, lp.row_rhs[r]), (-1.0, -lp.row_lhs[r])] {
                if rhs.is_finite() && builder.work_rem > 0 && builder.total_impls < MAX_TOTAL_IMPLS
                {
                    collect_merged_row(lp, r, sign, &mut terms);
                    builder.extract_row_dir(&terms, rhs);
                }
            }
        }
        let used = init_work_rem.saturating_sub(builder.work_rem) as u64;
        crate::work::add(used.saturating_add(orig_num_rows as u64).max(1));
        builder.finalize()
    }

    #[inline]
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
    let (j, is_neg) = (lit_var(lit), lit_is_neg(lit));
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
    let rhs = if is_neg {
        cut_acc.add(j, -delta);
        base_b - delta
    } else {
        cut_acc.add(j, delta);
        base_b
    };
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
    row: &RowDir<'_>,
    lit: usize,
    cut_acc: &mut DenseAcc,
) -> Option<Cut> {
    let (j, is_neg) = (lit_var(lit), lit_is_neg(lit));
    let lv = lit_lp_val(ctx.primal, lit);
    let (mut a_j, mut m1, mut abs_sum) = (0.0_f64, 0.0_f64, 0.0_f64);

    for &(col, a) in row.terms {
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

    let m1_safe = m1 + 1e-8 * (1.0 + row.rhs.abs() + abs_sum);
    let delta = (if is_neg { row.rhs } else { row.rhs - a_j }) - m1_safe;
    if !delta.is_finite()
        || delta <= 1e-5 * (1.0 + row.rhs.abs())
        || (row.act_lp - row.rhs) + delta * lv <= 1e-4
    {
        return None;
    }

    cut_acc.clear();
    for &(col, a) in row.terms {
        cut_acc.add(col, a);
    }
    let new_rhs = if is_neg {
        cut_acc.add(j, -delta);
        row.rhs - delta
    } else {
        cut_acc.add(j, delta);
        row.rhs
    };
    ctx.finalize_cut(cut_acc, new_rhs)
}

fn collect_row_cand_lits(
    ctx: &CutContext<'_>,
    table: &ImpliedBoundTable,
    terms: &[(usize, f64)],
    lit_mark: &mut [u32],
    stamp: u32,
    cand_lits: &mut Vec<(usize, f64)>,
) {
    cand_lits.clear();
    let push_lit = |lit: usize, lit_mark: &mut [u32], cand_lits: &mut Vec<(usize, f64)>| {
        if lit_mark[lit] == stamp {
            return;
        }
        let lv = lit_lp_val(ctx.primal, lit);
        if lv > MIN_STRENGTHEN_LIT_LP {
            lit_mark[lit] = stamp;
            cand_lits.push((lit, lv));
        }
    };
    for &(col, a) in terms {
        let need_ub = a > 0.0;
        for cref in &table.col_impls[col] {
            if cref.is_ub == need_ub {
                push_lit(cref.lit, lit_mark, cand_lits);
            }
        }
        if is_unfixed_bin01(ctx.lp, ctx.is_int, col) {
            push_lit(lit_pos(col), lit_mark, cand_lits);
            push_lit(lit_neg(col), lit_mark, cand_lits);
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
    let (mut lit_mark, mut stamp) = (vec![0u32; lp.num_cols * 2], 0u32);
    let (mut terms, mut cand_lits) = (Vec::new(), Vec::new());
    let (mut emitted, mut work_rem) = (0usize, MAX_SEP_WORK);

    for r in 0..ctx.orig_num_rows {
        if emitted >= MAX_STRENGTHEN_CUTS_PER_ROUND || work_rem == 0 {
            break;
        }
        if !(2..=MAX_STRENGTHEN_ROW_LEN).contains(&(lp.row_starts[r + 1] - lp.row_starts[r])) {
            continue;
        }
        for (sign, rhs) in [(1.0, lp.row_rhs[r]), (-1.0, -lp.row_lhs[r])] {
            if !rhs.is_finite() || emitted >= MAX_STRENGTHEN_CUTS_PER_ROUND || work_rem == 0 {
                continue;
            }
            collect_merged_row(lp, r, sign, &mut terms);
            if terms.len() < 2 {
                continue;
            }
            let (mut act_lp, mut inf_max) = (0.0_f64, 0usize);
            for &(col, a) in &terms {
                act_lp += a * ctx.primal[col];
                inf_max += usize::from(
                    !(if a > 0.0 {
                        lp.col_ub[col]
                    } else {
                        lp.col_lb[col]
                    })
                    .is_finite(),
                );
            }
            if inf_max > 16 {
                continue;
            }
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                lit_mark.fill(0);
                stamp = 1;
            }
            collect_row_cand_lits(ctx, table, &terms, &mut lit_mark, stamp, &mut cand_lits);
            let row_dir = RowDir {
                terms: &terms,
                rhs,
                act_lp,
            };
            let mut best_cut: Option<Cut> = None;
            for &(lit, _) in &cand_lits {
                if work_rem < terms.len() {
                    work_rem = 0;
                    break;
                }
                work_rem -= terms.len();
                if let Some(cut) = eval_strengthen_row_with_lit(ctx, table, &row_dir, lit, cut_acc)
                    && best_cut.as_ref().is_none_or(|p| cut.efficacy > p.efficacy)
                {
                    best_cut = Some(cut);
                }
            }
            if let Some(cut) = best_cut {
                out.push(cut);
                emitted += 1;
            }
        }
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
