//! Single-row VUB-substituted c-MIR divisor selection and MIR rounding evaluation.

use crate::cuts::pool::{CutContext, DenseAcc};
use crate::cuts::{CMIR_FRAC_MAX, CMIR_FRAC_MIN, Cut};

/// Nonnegative VUB slack substitution `s_vub = coeff * x[bin_col] + const_ub - x[cont_col] >= 0`
/// carrying negative coefficient `s_coeff < 0` in the aggregated inequality before c-MIR rounding.
#[derive(Debug, Clone, Copy)]
pub(super) struct VubSlackTerm {
    pub(super) cont_col: usize,
    pub(super) bin_col: usize,
    pub(super) coeff: f64,
    pub(super) const_ub: f64,
    pub(super) s_coeff: f64,
}

pub(super) struct CmirEvalScratch {
    pub(super) agg: DenseAcc,
    pub(super) cut: DenseAcc,
    pub(super) vub_slacks: Vec<VubSlackTerm>,
    pub(super) shifted: Vec<(usize, f64, bool, f64)>,
}

impl CmirEvalScratch {
    pub(super) fn new(num_cols: usize) -> Self {
        Self {
            agg: DenseAcc::new(num_cols),
            cut: DenseAcc::new(num_cols),
            vub_slacks: Vec::new(),
            shifted: Vec::new(),
        }
    }
}

pub(super) fn eval_vub_modes_cmir(
    ctx: &CutContext<'_>,
    row: &DenseAcc,
    cur_rhs: f64,
    try_half_divisors: bool,
    eval: &mut CmirEvalScratch,
) -> Option<Cut> {
    let (agg_rhs, any_vub_diff, any_pos_vub) =
        apply_vub_mode(ctx, row, cur_rhs, 0, &mut eval.agg, &mut eval.vub_slacks);
    let mut best_step_cut = generate_cmir_from_row(ctx, agg_rhs, try_half_divisors, eval);

    if any_vub_diff {
        let (agg_rhs, _, _) =
            apply_vub_mode(ctx, row, cur_rhs, 1, &mut eval.agg, &mut eval.vub_slacks);
        if let Some(cut) = generate_cmir_from_row(ctx, agg_rhs, try_half_divisors, eval)
            && best_step_cut
                .as_ref()
                .is_none_or(|prev| cut.efficacy > prev.efficacy)
        {
            best_step_cut = Some(cut);
        }
    }

    if any_pos_vub && best_step_cut.is_none() {
        let (agg_rhs, _, _) =
            apply_vub_mode(ctx, row, cur_rhs, 2, &mut eval.agg, &mut eval.vub_slacks);
        best_step_cut = generate_cmir_from_row(ctx, agg_rhs, try_half_divisors, eval);
    }

    best_step_cut
}

pub(super) fn apply_vub_mode(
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

pub(super) fn collect_cmir_divisors(
    ctx: &CutContext<'_>,
    agg: &DenseAcc,
    try_half_divisors: bool,
) -> Vec<f64> {
    let mut deltas = Vec::with_capacity(if try_half_divisors { 18 } else { 14 });
    deltas.push(1.0);
    let push_unique = |deltas: &mut Vec<f64>, val: f64, cap: usize| {
        if deltas.len() < cap
            && val > 1e-6
            && val < 1e7
            && !deltas.iter().any(|&d| (d - val).abs() <= 1e-6 * val)
        {
            deltas.push(val);
        }
    };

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
    for &(a, _) in &frac_cands {
        push_unique(&mut deltas, a, 11);
    }
    if try_half_divisors {
        for &(a, _) in frac_cands.iter().take(2) {
            push_unique(&mut deltas, 0.5 * a, 13);
        }
    }

    let final_cap = if try_half_divisors { 15 } else { 13 };
    other_int_a.sort_by(|a, b| b.total_cmp(a));
    for a in other_int_a {
        push_unique(&mut deltas, a, final_cap);
    }
    deltas
}

/// Applies the exact c-MIR procedure across candidate divisors on a single aggregated row.
pub(super) fn generate_cmir_from_row(
    ctx: &CutContext<'_>,
    agg_rhs: f64,
    try_half_divisors: bool,
    eval: &mut CmirEvalScratch,
) -> Option<Cut> {
    let deltas = collect_cmir_divisors(ctx, &eval.agg, try_half_divisors);
    eval.shifted.clear();
    eval.shifted.reserve(eval.agg.idx.len());
    let mut best_row_cut: Option<Cut> = None;

    for &delta in &deltas {
        if delta <= 1e-9 {
            continue;
        }
        if let Some(cut) = eval_cmir_divisor(ctx, agg_rhs, delta, eval)
            && best_row_cut
                .as_ref()
                .is_none_or(|prev| cut.efficacy > prev.efficacy)
        {
            best_row_cut = Some(cut);
        }
    }
    best_row_cut
}

pub(super) fn eval_cmir_divisor(
    ctx: &CutContext<'_>,
    agg_rhs: f64,
    delta: f64,
    eval: &mut CmirEvalScratch,
) -> Option<Cut> {
    let lp = ctx.lp;
    let inv_d = 1.0 / delta;
    let mut b_hat = agg_rhs * inv_d;
    let agg = &eval.agg;
    let shifted = &mut eval.shifted;
    shifted.clear();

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

    let cut_acc = &mut eval.cut;
    cut_acc.clear();
    let mut rhs_x = b_hat.floor();
    for &(c, a_hat, is_lower, bound_val) in shifted.iter() {
        let mir_coeff = if ctx.is_int[c] {
            let fj = a_hat - a_hat.floor();
            if fj > f + 1e-12 {
                a_hat.floor() + (fj - f) * inv_1mf
            } else {
                a_hat.floor()
            }
        } else if a_hat < 0.0 {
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

    for term in &eval.vub_slacks {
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
