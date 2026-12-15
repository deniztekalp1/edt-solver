//! VUB-substituted c-MIR and Marchand-Wolsey multi-row aggregation cut separator.

use crate::cuts::pool::{CutContext, DenseAcc};
use crate::cuts::{CMIR_FRAC_MAX, CMIR_FRAC_MIN, Cut};
use crate::lp::LpProblem;

/// Nonnegative VUB slack substitution `s_vub = coeff * x[bin_col] + const_ub - x[cont_col] >= 0`
/// carrying negative coefficient `s_coeff < 0` in the aggregated inequality before c-MIR rounding.
#[derive(Debug, Clone, Copy)]
struct VubSlackTerm {
    cont_col: usize,
    bin_col: usize,
    coeff: f64,
    const_ub: f64,
    s_coeff: f64,
}

/// Precomputed LP row activities and per-column aggregation priority lower bounds.
pub(super) struct AggPrecomp {
    pub(super) row_act: Vec<f64>,
    pub(super) min_eq_len: Vec<usize>,
    pub(super) min_ineq_priority: Vec<usize>,
}

impl AggPrecomp {
    fn build(lp: &LpProblem, primal: &[f64], orig_num_rows: usize) -> Self {
        let mut row_act = vec![0.0_f64; orig_num_rows];
        let mut min_eq_len = vec![usize::MAX; lp.num_cols];
        let mut min_ineq_priority = vec![usize::MAX; lp.num_cols];
        for (r, act_slot) in row_act.iter_mut().enumerate() {
            let mut s = 0.0_f64;
            let len = lp.row_starts[r + 1] - lp.row_starts[r];
            let is_eq = is_eq_row(lp, r);
            for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
                let c = lp.row_cols[pos];
                let v = lp.row_vals[pos];
                s += v * primal[c];
                if len <= 60 && v.abs() > 1e-9 {
                    if is_eq {
                        min_eq_len[c] = min_eq_len[c].min(len);
                    } else {
                        min_ineq_priority[c] = min_ineq_priority[c].min(len + 16);
                    }
                }
            }
            *act_slot = s;
        }
        Self {
            row_act,
            min_eq_len,
            min_ineq_priority,
        }
    }
}

struct CmirWorkspace {
    base: DenseAcc,
    agg: DenseAcc,
    cut: DenseAcc,
    vub_slacks: Vec<VubSlackTerm>,
    used_rows: Vec<u32>,
    used_stamp: u32,
}

impl CmirWorkspace {
    fn new(num_cols: usize, orig_num_rows: usize) -> Self {
        Self {
            base: DenseAcc::new(num_cols),
            agg: DenseAcc::new(num_cols),
            cut: DenseAcc::new(num_cols),
            vub_slacks: Vec::new(),
            used_rows: vec![0; orig_num_rows],
            used_stamp: 1,
        }
    }

    fn reset_used(&mut self, seed_row: usize) {
        self.used_stamp = self.used_stamp.wrapping_add(1);
        if self.used_stamp == 0 {
            self.used_rows.fill(0);
            self.used_stamp = 1;
        }
        self.used_rows[seed_row] = self.used_stamp;
    }
}

#[inline]
fn is_eq_row(lp: &LpProblem, r: usize) -> bool {
    lp.row_lhs[r].is_finite()
        && lp.row_rhs[r].is_finite()
        && (lp.row_rhs[r] - lp.row_lhs[r]).abs() <= 1e-9
}

/// Separates VUB-substituted c-MIR cuts from original constraint rows and
/// Marchand-Wolsey multi-row aggregations.
pub(super) fn separate_cmir_cuts(ctx: &CutContext<'_>, out: &mut Vec<Cut>) {
    let lp = ctx.lp;
    let pre = AggPrecomp::build(lp, ctx.primal, ctx.orig_num_rows);
    let mut ws = CmirWorkspace::new(lp.num_cols, ctx.orig_num_rows);

    for r in 0..ctx.orig_num_rows {
        let start = lp.row_starts[r];
        let end = lp.row_starts[r + 1];
        let row_len = end - start;
        if row_len == 0 || row_len > 250 {
            continue;
        }
        let is_eq = is_eq_row(lp, r);

        let mut sides: [(f64, f64); 2] = [(0.0, 0.0); 2];
        let mut num_sides = 0usize;
        if lp.row_rhs[r].is_finite() {
            sides[num_sides] = (1.0, lp.row_rhs[r]);
            num_sides += 1;
        }
        if lp.row_lhs[r].is_finite() {
            sides[num_sides] = (-1.0, -lp.row_lhs[r]);
            num_sides += 1;
        }

        for &(row_sign, init_rhs) in &sides[..num_sides] {
            let act = row_sign * pre.row_act[r];
            if init_rhs - act > 1e-2 * (1.0 + init_rhs.abs()) {
                continue;
            }
            ws.base.clear();
            for pos in start..end {
                ws.base.add(lp.row_cols[pos], row_sign * lp.row_vals[pos]);
            }
            ws.reset_used(r);
            run_row_agg_chain(ctx, &pre, &mut ws, init_rhs, is_eq, out);
        }
    }
}

fn run_row_agg_chain(
    ctx: &CutContext<'_>,
    pre: &AggPrecomp,
    ws: &mut CmirWorkspace,
    mut cur_rhs: f64,
    is_eq: bool,
    out: &mut Vec<Cut>,
) {
    let lp = ctx.lp;
    let max_agg_steps = if is_eq { 12 } else { 5 };

    for agg_step in 0..max_agg_steps {
        let mut best_step_cut: Option<Cut> = None;
        for vub_mode in 0..3u8 {
            let (agg_rhs, any_vub_diff, any_pos_vub) = apply_vub_mode(ctx, ws, cur_rhs, vub_mode);
            if let Some(cut) =
                generate_cmir_from_row(ctx, &ws.agg, agg_rhs, &ws.vub_slacks, &mut ws.cut)
                && best_step_cut
                    .as_ref()
                    .is_none_or(|prev| cut.efficacy > prev.efficacy)
            {
                best_step_cut = Some(cut);
            }
            if vub_mode == 0 && !any_vub_diff && !any_pos_vub {
                break;
            }
            if vub_mode == 1 && (!any_pos_vub || best_step_cut.is_some()) {
                break;
            }
        }

        if let Some(cut) = best_step_cut {
            out.push(cut);
        }
        if agg_step + 1 >= max_agg_steps || ws.base.idx.len() > 100 {
            break;
        }
        let Some((r2, mult, row2_rhs)) =
            find_next_aggregation_row(ctx, pre, &ws.base, &ws.used_rows, ws.used_stamp, !is_eq)
        else {
            break;
        };
        ws.used_rows[r2] = ws.used_stamp;
        cur_rhs += mult * row2_rhs;
        for pos in lp.row_starts[r2]..lp.row_starts[r2 + 1] {
            ws.base.add(lp.row_cols[pos], mult * lp.row_vals[pos]);
        }
        ws.base.retain_nonzero(1e-11);
        if ws.base.idx.is_empty() || !cur_rhs.is_finite() {
            break;
        }
    }
}

fn apply_vub_mode(
    ctx: &CutContext<'_>,
    ws: &mut CmirWorkspace,
    cur_rhs: f64,
    vub_mode: u8,
) -> (f64, bool, bool) {
    let lp = ctx.lp;
    ws.agg.clear();
    ws.vub_slacks.clear();
    let mut agg_rhs = cur_rhs;
    let mut any_vub_diff = false;
    let mut any_pos_vub = false;

    for &c in &ws.base.idx {
        let a = ws.base.vals[c];
        if a.abs() <= 1e-12 {
            continue;
        }
        if !ctx.is_int[c]
            && let Some(vub) = ctx.vubs[c]
        {
            let vub_slack = vub.coeff * ctx.primal[vub.bin_col] + vub.const_ub - ctx.primal[c];
            let lb_slack = if lp.col_lb[c].is_finite() {
                ctx.primal[c] - lp.col_lb[c]
            } else {
                f64::INFINITY
            };
            if a > 1e-9 && vub_slack + 1e-6 < lb_slack {
                any_pos_vub = true;
            }
            let should_sub = if a < -1e-9 {
                if vub_mode == 0 {
                    let sub = vub_slack <= lb_slack + 1e-6;
                    if !sub {
                        any_vub_diff = true;
                    }
                    sub
                } else {
                    true
                }
            } else if a > 1e-9 && vub_mode == 2 {
                vub_slack + 1e-6 < lb_slack
            } else {
                false
            };
            if should_sub {
                agg_rhs -= a * vub.const_ub;
                ws.agg.add(vub.bin_col, a * vub.coeff);
                if a > 1e-9 {
                    ws.vub_slacks.push(VubSlackTerm {
                        cont_col: c,
                        bin_col: vub.bin_col,
                        coeff: vub.coeff,
                        const_ub: vub.const_ub,
                        s_coeff: -a,
                    });
                }
                continue;
            }
        }
        ws.agg.add(c, a);
    }

    (agg_rhs, any_vub_diff, any_pos_vub)
}

/// Finds an unused original equality or tight inequality row `r2` and multiplier `mult`
/// that cancels a positive continuous variable in the current aggregated `<=` inequality.
pub(super) fn find_next_aggregation_row(
    ctx: &CutContext<'_>,
    pre: &AggPrecomp,
    base: &DenseAcc,
    used_rows: &[u32],
    used_stamp: u32,
    allow_tight_ineq: bool,
) -> Option<(usize, f64, f64)> {
    let (c, a_base) = pick_best_agg_col(ctx, pre, base, used_rows, used_stamp, allow_tight_ineq)?;
    pick_best_agg_row(
        ctx,
        pre,
        (c, a_base),
        used_rows,
        used_stamp,
        allow_tight_ineq,
    )
}

fn pick_best_agg_col(
    ctx: &CutContext<'_>,
    pre: &AggPrecomp,
    base: &DenseAcc,
    used_rows: &[u32],
    used_stamp: u32,
    allow_tight_ineq: bool,
) -> Option<(usize, f64)> {
    let lp = ctx.lp;
    let mut best_cand: Option<(usize, f64, f64)> = None;

    for &c in &base.idx {
        if ctx.is_int[c] {
            continue;
        }
        let a = base.vals[c];
        if a.abs() <= 1e-9 {
            continue;
        }
        let x = ctx.primal[c];
        let dist_l = if lp.col_lb[c].is_finite() {
            (x - lp.col_lb[c]).max(0.0)
        } else {
            x.abs() + 1.0
        };
        if dist_l <= 1e-5 {
            continue;
        }
        let dist_u = if lp.col_ub[c].is_finite() {
            (lp.col_ub[c] - x).max(0.0)
        } else {
            dist_l
        };
        let flow_score = if dist_u > 1e-5 { dist_l * 2.0 } else { dist_l };
        let col_has_eq = pre.min_eq_len[c] != usize::MAX;
        if !allow_tight_ineq && !col_has_eq {
            continue;
        }
        let (has_eq_row, has_tight_ineq) = scan_col_agg_eligibility(
            ctx,
            pre,
            (c, a, col_has_eq),
            used_rows,
            used_stamp,
            allow_tight_ineq,
        );
        if !has_eq_row && !has_tight_ineq {
            continue;
        }
        let eq_boost = if has_eq_row { 4.0 } else { 1.0 };
        let score = flow_score * a.abs() * eq_boost;
        if best_cand.is_none_or(|(_, _, bs)| score > bs) {
            best_cand = Some((c, a, score));
        }
    }

    best_cand.map(|(c, a, _)| (c, a))
}

fn scan_col_agg_eligibility(
    ctx: &CutContext<'_>,
    pre: &AggPrecomp,
    col_info: (usize, f64, bool),
    used_rows: &[u32],
    used_stamp: u32,
    allow_tight_ineq: bool,
) -> (bool, bool) {
    let (c, a, col_has_eq) = col_info;
    let lp = ctx.lp;
    let mut has_eq_row = false;
    let mut has_tight_ineq = false;

    for pos in lp.col_starts[c]..lp.col_starts[c + 1] {
        let r2 = lp.col_rows[pos];
        if r2 >= ctx.orig_num_rows || used_rows[r2] == used_stamp {
            continue;
        }
        if lp.row_starts[r2 + 1] - lp.row_starts[r2] > 60 {
            continue;
        }
        let a_r2 = lp.col_vals[pos];
        if a_r2.abs() <= 1e-9 {
            continue;
        }
        let mult = -a / a_r2;
        if !mult.is_finite() || mult.abs() < 1e-4 || mult.abs() > 1e4 {
            continue;
        }
        if is_eq_row(lp, r2) {
            has_eq_row = true;
            break;
        }
        if !allow_tight_ineq {
            continue;
        }
        let tight = if mult > 0.0 {
            lp.row_rhs[r2].is_finite()
                && (lp.row_rhs[r2] - pre.row_act[r2]) <= 1e-3 * (1.0 + lp.row_rhs[r2].abs())
        } else {
            lp.row_lhs[r2].is_finite()
                && (pre.row_act[r2] - lp.row_lhs[r2]) <= 1e-3 * (1.0 + lp.row_lhs[r2].abs())
        };
        if tight {
            has_tight_ineq = true;
            if !col_has_eq {
                break;
            }
        }
    }
    (has_eq_row, has_tight_ineq)
}

fn pick_best_agg_row(
    ctx: &CutContext<'_>,
    pre: &AggPrecomp,
    col_info: (usize, f64),
    used_rows: &[u32],
    used_stamp: u32,
    allow_tight_ineq: bool,
) -> Option<(usize, f64, f64)> {
    let (c, a_base) = col_info;
    let lp = ctx.lp;
    let min_priority = if allow_tight_ineq {
        pre.min_eq_len[c].min(pre.min_ineq_priority[c])
    } else {
        pre.min_eq_len[c]
    };

    let mut best_row: Option<(usize, f64, f64, usize)> = None;
    for pos in lp.col_starts[c]..lp.col_starts[c + 1] {
        let r2 = lp.col_rows[pos];
        if r2 >= ctx.orig_num_rows || used_rows[r2] == used_stamp {
            continue;
        }
        let a_r2 = lp.col_vals[pos];
        if a_r2.abs() <= 1e-9 {
            continue;
        }
        let mult = -a_base / a_r2;
        if !mult.is_finite() || mult.abs() < 1e-4 || mult.abs() > 1e4 {
            continue;
        }
        let r_len = lp.row_starts[r2 + 1] - lp.row_starts[r2];
        if r_len > 60 {
            continue;
        }
        let is_eq = is_eq_row(lp, r2);
        if !is_eq && !allow_tight_ineq {
            continue;
        }
        let side_rhs = if mult > 0.0 {
            if !lp.row_rhs[r2].is_finite()
                || (!is_eq
                    && lp.row_rhs[r2] - pre.row_act[r2] > 1e-3 * (1.0 + lp.row_rhs[r2].abs()))
            {
                continue;
            }
            lp.row_rhs[r2]
        } else {
            if !lp.row_lhs[r2].is_finite()
                || (!is_eq
                    && pre.row_act[r2] - lp.row_lhs[r2] > 1e-3 * (1.0 + lp.row_lhs[r2].abs()))
            {
                continue;
            }
            lp.row_lhs[r2]
        };

        let priority_len = if is_eq { r_len } else { r_len + 16 };
        if best_row.is_none_or(|(_, _, _, bl)| priority_len < bl) {
            best_row = Some((r2, mult, side_rhs, priority_len));
            if priority_len == min_priority {
                break;
            }
        }
    }
    best_row.map(|(r2, mult, side_rhs, _)| (r2, mult, side_rhs))
}

fn collect_cmir_divisors(ctx: &CutContext<'_>, agg: &DenseAcc) -> Vec<f64> {
    let mut deltas = Vec::with_capacity(8);
    deltas.push(1.0);
    let mut max_int_a = 0.0_f64;
    for &c in &agg.idx {
        if ctx.is_int[c] {
            let a = agg.vals[c].abs();
            if a > 1e-6 && a < 1e7 {
                max_int_a = max_int_a.max(a);
                let x = ctx.primal[c];
                let dist = (x - x.floor()).min(x.ceil() - x);
                if dist > 1e-5
                    && deltas.len() < 7
                    && !deltas.iter().any(|&d| (d - a).abs() <= 1e-6 * a)
                {
                    deltas.push(a);
                }
            }
        }
    }
    if max_int_a > 1e-6
        && !deltas
            .iter()
            .any(|&d| (d - max_int_a).abs() <= 1e-6 * max_int_a)
    {
        deltas.push(max_int_a);
    }
    deltas
}

/// Applies the exact c-MIR procedure across candidate divisors on a single aggregated row.
fn generate_cmir_from_row(
    ctx: &CutContext<'_>,
    agg: &DenseAcc,
    agg_rhs: f64,
    vub_slacks: &[VubSlackTerm],
    cut_acc: &mut DenseAcc,
) -> Option<Cut> {
    let deltas = collect_cmir_divisors(ctx, agg);
    let mut best_row_cut: Option<Cut> = None;

    for &delta in &deltas {
        if delta <= 1e-9 {
            continue;
        }
        if let Some(cut) = eval_cmir_divisor(ctx, agg, agg_rhs, vub_slacks, delta, cut_acc)
            && best_row_cut
                .as_ref()
                .is_none_or(|prev| cut.efficacy > prev.efficacy)
        {
            best_row_cut = Some(cut);
        }
    }
    best_row_cut
}

fn eval_cmir_divisor(
    ctx: &CutContext<'_>,
    agg: &DenseAcc,
    agg_rhs: f64,
    vub_slacks: &[VubSlackTerm],
    delta: f64,
    cut_acc: &mut DenseAcc,
) -> Option<Cut> {
    let lp = ctx.lp;
    let inv_d = 1.0 / delta;
    let mut b_hat = agg_rhs * inv_d;
    let mut shifted: Vec<(usize, f64, bool, f64)> = Vec::with_capacity(agg.idx.len());

    for &c in &agg.idx {
        let a_tilde = agg.vals[c] * inv_d;
        if a_tilde.abs() <= 1e-12 {
            continue;
        }
        let l = lp.col_lb[c];
        let u = lp.col_ub[c];
        let x = ctx.primal[c];

        if ctx.is_int[c] {
            let use_ub = if l.is_finite() && u.is_finite() {
                (u - x) < (x - l)
            } else {
                u.is_finite() && !l.is_finite()
            };
            if use_ub {
                if !u.is_finite() || (u - u.round()).abs() > 1e-9 {
                    return None;
                }
                b_hat -= a_tilde * u;
                shifted.push((c, -a_tilde, false, u));
            } else {
                if !l.is_finite() || (l - l.round()).abs() > 1e-9 {
                    return None;
                }
                b_hat -= a_tilde * l;
                shifted.push((c, a_tilde, true, l));
            }
        } else if a_tilde < 0.0 && u.is_finite() {
            b_hat -= a_tilde * u;
            shifted.push((c, -a_tilde, false, u));
        } else if l.is_finite() {
            b_hat -= a_tilde * l;
            shifted.push((c, a_tilde, true, l));
        } else if u.is_finite() {
            b_hat -= a_tilde * u;
            shifted.push((c, -a_tilde, false, u));
        } else {
            return None;
        }
    }

    if !b_hat.is_finite() {
        return None;
    }
    let f = b_hat - b_hat.floor();
    if !(CMIR_FRAC_MIN..=CMIR_FRAC_MAX).contains(&f) {
        return None;
    }
    let inv_1mf = 1.0 / (1.0 - f);

    cut_acc.clear();
    let mut rhs_x = b_hat.floor();
    for &(c, a_hat, is_lower, bound_val) in &shifted {
        let mir_coeff = if ctx.is_int[c] {
            let fj = a_hat - a_hat.floor();
            if fj > f + 1e-12 {
                a_hat.floor() + (fj - f) * inv_1mf
            } else {
                a_hat.floor()
            }
        } else if a_hat < -1e-12 {
            a_hat * inv_1mf
        } else {
            0.0
        };
        if mir_coeff.abs() <= 1e-12 {
            continue;
        }
        if is_lower {
            rhs_x += mir_coeff * bound_val;
            cut_acc.add(c, mir_coeff);
        } else {
            rhs_x -= mir_coeff * bound_val;
            cut_acc.add(c, -mir_coeff);
        }
    }

    for term in vub_slacks {
        let mir_s = (term.s_coeff * inv_d) * inv_1mf;
        if mir_s.abs() <= 1e-12 {
            continue;
        }
        cut_acc.add(term.cont_col, -mir_s);
        cut_acc.add(term.bin_col, mir_s * term.coeff);
        rhs_x -= mir_s * term.const_ub;
    }

    ctx.finalize_cut(cut_acc, rhs_x)
}
