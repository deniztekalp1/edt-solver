//! VUB-substituted c-MIR and Marchand-Wolsey multi-row continuous-elimination cut separator.

use std::collections::BTreeSet;

pub(super) use crate::cuts::cmir_agg::{AggPrecomp, find_next_aggregation_row};
use crate::cuts::cmir_agg::{
    MAX_AGG_WORK_BUDGET, apply_row_aggregation, find_scored_agg_candidates, is_eq_row,
};
use crate::cuts::pool::{CutContext, DenseAcc};
use crate::cuts::{CMIR_FRAC_MAX, CMIR_FRAC_MIN, Cut};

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

struct CmirWorkspace {
    base: DenseAcc,
    branch: DenseAcc,
    agg: DenseAcc,
    cut: DenseAcc,
    vub_slacks: Vec<VubSlackTerm>,
    used_rows: Vec<u32>,
    used_stamp: u32,
    seen_pairs: BTreeSet<(usize, bool, usize, bool)>,
    work_rem: usize,
}

impl CmirWorkspace {
    fn new(num_cols: usize, orig_num_rows: usize) -> Self {
        Self {
            base: DenseAcc::new(num_cols),
            branch: DenseAcc::new(num_cols),
            agg: DenseAcc::new(num_cols),
            cut: DenseAcc::new(num_cols),
            vub_slacks: Vec::new(),
            used_rows: vec![0; orig_num_rows],
            used_stamp: 1,
            seen_pairs: BTreeSet::new(),
            work_rem: MAX_AGG_WORK_BUDGET,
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

    fn mark_pair_seen(&mut self, r1: usize, s1: bool, r2: usize, s2: bool) -> bool {
        let key = if r1 <= r2 {
            (r1, s1, r2, s2)
        } else {
            (r2, s2, r1, s1)
        };
        self.seen_pairs.insert(key)
    }
}

/// Separates VUB-substituted c-MIR cuts from original constraint rows and
/// Marchand-Wolsey multi-row continuous-elimination aggregations.
pub(super) fn separate_cmir_cuts(ctx: &CutContext<'_>, out: &mut Vec<Cut>) {
    let lp = ctx.lp;
    let pre = AggPrecomp::build(ctx);
    let mut ws = CmirWorkspace::new(lp.num_cols, ctx.orig_num_rows);
    let init_work_rem = ws.work_rem;
    let mut scan_work = ctx.orig_num_rows as u64;

    for r in 0..ctx.orig_num_rows {
        let start = lp.row_starts[r];
        let end = lp.row_starts[r + 1];
        let row_len = end - start;
        if row_len == 0 || row_len > 250 {
            continue;
        }
        scan_work = scan_work.saturating_add(row_len as u64);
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
            let is_tight = init_rhs - act <= 1e-2 * (1.0 + init_rhs.abs());
            if !is_tight && (!pre.row_has_frac_int[r] || row_len > 120) {
                continue;
            }

            ws.base.clear();
            for pos in start..end {
                ws.base.add(lp.row_cols[pos], row_sign * lp.row_vals[pos]);
            }

            // Always evaluate single-row c-MIR on the original row.
            if let Some(cut) = eval_vub_modes_cmir(
                ctx,
                &ws.base,
                init_rhs,
                &mut ws.agg,
                &mut ws.vub_slacks,
                &mut ws.cut,
            ) {
                out.push(cut);
            }

            if !is_tight || row_len > 100 {
                continue;
            }

            let mut seed_agg_cuts: Vec<Cut> = Vec::new();

            // Pass 1: Equality-preferred greedy chain (allows tight inequalities when needed).
            ws.branch.copy_from(&ws.base);
            ws.reset_used(r);
            run_greedy_agg_chain(ctx, &pre, &mut ws, init_rhs, is_eq, &mut seed_agg_cuts);

            // Pass 2: Marchand-Wolsey scored 2-row / 3-row+ continuous-elimination aggregation.
            if ws.work_rem > 0 && (pre.row_active_cont[r] > 0 || (is_eq && row_len <= 20)) {
                run_scored_multirow_agg(
                    ctx,
                    &pre,
                    &mut ws,
                    (r, row_sign > 0.0, init_rhs),
                    &mut seed_agg_cuts,
                );
            }

            retain_top_seed_cuts(seed_agg_cuts, 3, out);
        }
    }
    let agg_work = init_work_rem.saturating_sub(ws.work_rem) as u64;
    crate::work::add(scan_work.saturating_add(agg_work).max(1));
}

/// Retains up to `max_keep` highest-efficacy distinct aggregated cuts for one seed row-side,
/// avoiding redundant parallel cuts along a single aggregation chain.
fn retain_top_seed_cuts(mut cands: Vec<Cut>, max_keep: usize, out: &mut Vec<Cut>) {
    if cands.len() <= max_keep {
        out.extend(cands);
        return;
    }
    cands.sort_by(|a, b| {
        b.efficacy
            .total_cmp(&a.efficacy)
            .then_with(|| a.cols.len().cmp(&b.cols.len()))
            .then_with(|| a.rhs.total_cmp(&b.rhs))
    });
    let mut kept = 0usize;
    let mut prev_sig: Option<(usize, i64)> = None;
    for cut in cands {
        let sig = (cut.cols.len(), (cut.efficacy * 1e4).round() as i64);
        if prev_sig == Some(sig) {
            continue;
        }
        prev_sig = Some(sig);
        out.push(cut);
        kept += 1;
        if kept >= max_keep {
            break;
        }
    }
}

fn run_greedy_agg_chain(
    ctx: &CutContext<'_>,
    pre: &AggPrecomp,
    ws: &mut CmirWorkspace,
    mut cur_rhs: f64,
    is_eq: bool,
    out: &mut Vec<Cut>,
) {
    let lp = ctx.lp;
    let max_agg_steps = if is_eq { 12 } else { 6 };

    for _agg_step in 1..max_agg_steps {
        if ws.branch.idx.len() > 100 {
            break;
        }
        let Some((r2, mult, row2_rhs)) =
            find_next_aggregation_row(ctx, pre, &ws.branch, &ws.used_rows, ws.used_stamp, true)
        else {
            break;
        };
        ws.used_rows[r2] = ws.used_stamp;
        if !apply_row_aggregation(lp, &mut ws.branch, &mut cur_rhs, r2, mult, row2_rhs) {
            break;
        }
        if let Some(cut) = eval_vub_modes_cmir(
            ctx,
            &ws.branch,
            cur_rhs,
            &mut ws.agg,
            &mut ws.vub_slacks,
            &mut ws.cut,
        ) {
            out.push(cut);
        }
    }
}

fn run_scored_multirow_agg(
    ctx: &CutContext<'_>,
    pre: &AggPrecomp,
    ws: &mut CmirWorkspace,
    seed: (usize, bool, f64),
    out: &mut Vec<Cut>,
) {
    let (r0, r0_pos, init_rhs) = seed;
    let lp = ctx.lp;

    ws.reset_used(r0);
    let first_steps = find_scored_agg_candidates(
        ctx,
        pre,
        &ws.base,
        &ws.used_rows,
        ws.used_stamp,
        2,
        &mut ws.work_rem,
    );

    for (r2, mult2, rhs2) in first_steps {
        if !ws.mark_pair_seen(r0, r0_pos, r2, mult2 > 0.0) {
            continue;
        }
        ws.branch.copy_from(&ws.base);
        let mut cur_rhs = init_rhs;
        if !apply_row_aggregation(lp, &mut ws.branch, &mut cur_rhs, r2, mult2, rhs2) {
            continue;
        }

        // 2-row c-MIR cut evaluation.
        if let Some(cut) = eval_vub_modes_cmir(
            ctx,
            &ws.branch,
            cur_rhs,
            &mut ws.agg,
            &mut ws.vub_slacks,
            &mut ws.cut,
        ) {
            out.push(cut);
        }

        // Continue to 3-row (and up to 12-row when eliminating active continuous terms).
        ws.reset_used(r0);
        ws.used_rows[r2] = ws.used_stamp;
        for _step in 2..12 {
            if ws.work_rem == 0 || ws.branch.idx.len() > 110 {
                break;
            }
            let next_cands = find_scored_agg_candidates(
                ctx,
                pre,
                &ws.branch,
                &ws.used_rows,
                ws.used_stamp,
                1,
                &mut ws.work_rem,
            );
            let Some(&(r_next, mult_next, rhs_next)) = next_cands.first() else {
                break;
            };
            ws.used_rows[r_next] = ws.used_stamp;
            if !apply_row_aggregation(
                lp,
                &mut ws.branch,
                &mut cur_rhs,
                r_next,
                mult_next,
                rhs_next,
            ) {
                break;
            }
            if let Some(cut) = eval_vub_modes_cmir(
                ctx,
                &ws.branch,
                cur_rhs,
                &mut ws.agg,
                &mut ws.vub_slacks,
                &mut ws.cut,
            ) {
                out.push(cut);
            }
        }
    }
}

fn eval_vub_modes_cmir(
    ctx: &CutContext<'_>,
    row: &DenseAcc,
    cur_rhs: f64,
    agg: &mut DenseAcc,
    vub_slacks: &mut Vec<VubSlackTerm>,
    cut_acc: &mut DenseAcc,
) -> Option<Cut> {
    let mut best_step_cut: Option<Cut> = None;
    for vub_mode in 0..3u8 {
        let (agg_rhs, any_vub_diff, any_pos_vub) =
            apply_vub_mode(ctx, row, cur_rhs, vub_mode, agg, vub_slacks);
        if let Some(cut) = generate_cmir_from_row(ctx, agg, agg_rhs, vub_slacks, cut_acc)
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
    best_step_cut
}

fn apply_vub_mode(
    ctx: &CutContext<'_>,
    row: &DenseAcc,
    cur_rhs: f64,
    vub_mode: u8,
    agg: &mut DenseAcc,
    vub_slacks: &mut Vec<VubSlackTerm>,
) -> (f64, bool, bool) {
    let lp = ctx.lp;
    agg.clear();
    vub_slacks.clear();
    let mut agg_rhs = cur_rhs;
    let mut any_vub_diff = false;
    let mut any_pos_vub = false;

    for &c in &row.idx {
        let a = row.vals[c];
        if a == 0.0 {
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
                agg.add(vub.bin_col, a * vub.coeff);
                if a > 1e-9 {
                    vub_slacks.push(VubSlackTerm {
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
        agg.add(c, a);
    }

    (agg_rhs, any_vub_diff, any_pos_vub)
}

fn collect_cmir_divisors(ctx: &CutContext<'_>, agg: &DenseAcc) -> Vec<f64> {
    let mut deltas = Vec::with_capacity(14);
    deltas.push(1.0);

    let mut frac_cands: Vec<(f64, f64)> = Vec::new();
    let mut other_int_a: Vec<f64> = Vec::new();

    for &c in &agg.idx {
        if !ctx.is_int[c] {
            continue;
        }
        let a = agg.vals[c].abs();
        if a > 1e-6 && a < 1e7 {
            let x = ctx.primal[c];
            let dist = (x - x.floor()).min(x.ceil() - x);
            if dist > 1e-5 {
                frac_cands.push((a, a * dist));
            } else {
                other_int_a.push(a);
            }
        }
    }

    frac_cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.0.total_cmp(&a.0)));
    for (a, _) in frac_cands {
        if deltas.len() >= 11 {
            break;
        }
        if !deltas.iter().any(|&d| (d - a).abs() <= 1e-6 * a) {
            deltas.push(a);
        }
    }

    other_int_a.sort_by(|a, b| b.total_cmp(a));
    for a in other_int_a {
        if deltas.len() >= 13 {
            break;
        }
        if !deltas.iter().any(|&d| (d - a).abs() <= 1e-6 * a) {
            deltas.push(a);
        }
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
        if a_tilde == 0.0 {
            continue;
        }
        let l = lp.col_lb[c];
        let u = lp.col_ub[c];
        if a_tilde.abs() <= 1e-12 {
            if a_tilde > 0.0 && l.is_finite() {
                b_hat -= a_tilde * l;
                continue;
            }
            if a_tilde < 0.0 && u.is_finite() {
                b_hat -= a_tilde * u;
                continue;
            }
            return None;
        }
        let x = ctx.primal[c];
        let use_ub = if l.is_finite() && u.is_finite() {
            (u - x) < (x - l)
        } else {
            u.is_finite() && !l.is_finite()
        };

        if ctx.is_int[c] {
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
        } else if use_ub {
            b_hat -= a_tilde * u;
            shifted.push((c, -a_tilde, false, u));
        } else if l.is_finite() {
            b_hat -= a_tilde * l;
            shifted.push((c, a_tilde, true, l));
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
        if mir_coeff == 0.0 {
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
        if mir_s == 0.0 {
            continue;
        }
        cut_acc.add(term.cont_col, -mir_s);
        cut_acc.add(term.bin_col, mir_s * term.coeff);
        rhs_x -= mir_s * term.const_ub;
    }

    ctx.finalize_cut(cut_acc, rhs_x)
}
