use std::collections::BTreeSet;

pub(super) use crate::cuts::cmir_agg::{AggPrecomp, find_next_aggregation_row};
use crate::cuts::cmir_agg::{
    agg_seed_work_cap, agg_work_budget, apply_row_aggregation, find_scored_agg_candidates,
};
use crate::cuts::pool::{CutContext, DenseAcc};
use crate::cuts::sep_kernel::{
    RowSideCand, StampSet, add_scaled_row, collect_row_side_cands, is_eq_row, push_unique_divisor,
    relax_term_to_bound, sort_cuts_best_first, update_best_cut,
};
use crate::cuts::{CMIR_FRAC_MAX, CMIR_FRAC_MIN, Cut, VubInfo};

const MAX_CMIR_SINGLE_ENTRIES: usize = 250_000;
const MAX_CMIR_AGG_ROW_LEN: usize = 200;

struct CmirEvalScratch {
    agg: DenseAcc,
    cut: DenseAcc,
    vub_slacks: Vec<VubSlackTerm>,
    shifted: Vec<(usize, f64, bool, f64)>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum RowSign {
    Neg,
    Pos,
}

impl RowSign {
    #[inline]
    const fn from_positive(positive: bool) -> Self {
        if positive { Self::Pos } else { Self::Neg }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct SignedRow {
    row: usize,
    sign: RowSign,
}

struct CmirWorkspace {
    base: DenseAcc,
    branch: DenseAcc,
    eval: CmirEvalScratch,
    used_rows: StampSet,
    seen_pairs: BTreeSet<(SignedRow, SignedRow)>,
}

impl CmirWorkspace {
    fn new(num_cols: usize, orig_num_rows: usize) -> Self {
        Self {
            base: DenseAcc::new(num_cols),
            branch: DenseAcc::new(num_cols),
            eval: CmirEvalScratch {
                agg: DenseAcc::new(num_cols),
                cut: DenseAcc::new(num_cols),
                vub_slacks: Vec::new(),
                shifted: Vec::new(),
            },
            used_rows: StampSet::new(orig_num_rows),
            seen_pairs: BTreeSet::new(),
        }
    }

    fn reset_used(&mut self, seed_row: usize) {
        self.used_rows.clear();
        self.used_rows.mark(seed_row);
    }

    fn mark_pair_seen(&mut self, first: SignedRow, second: SignedRow) -> bool {
        let key = if first.row <= second.row {
            (first, second)
        } else {
            (second, first)
        };
        self.seen_pairs.insert(key)
    }
}

fn collect_cmir_candidates(
    ctx: &CutContext<'_>,
    pre: &AggPrecomp,
) -> (Vec<RowSideCand>, Vec<RowSideCand>) {
    let lp = ctx.lp;
    let single_cands = collect_row_side_cands(
        ctx,
        1,
        true,
        |r, _, _| {
            Some((
                pre.row_act[r],
                pre.row_has_frac_int[r] || pre.row_active_cont[r] > 0,
            ))
        },
        |c| c.is_tight || (pre.row_has_frac_int[c.row] && c.len <= 120),
    );
    let mut agg_cands: Vec<RowSideCand> = single_cands
        .iter()
        .copied()
        .filter(|c| c.is_tight && c.len <= MAX_CMIR_AGG_ROW_LEN)
        .collect();
    let agg_tier = |r: usize, len: usize| -> u8 {
        let (ac, eq) = (pre.row_active_cont[r] > 0, is_eq_row(lp, r));
        if ac && pre.row_has_frac_int[r] {
            4
        } else if ac && eq {
            3
        } else if ac {
            2
        } else {
            u8::from(eq && len <= 20)
        }
    };
    agg_cands.sort_by(|a, b| {
        agg_tier(b.row, b.len)
            .cmp(&agg_tier(a.row, a.len))
            .then_with(|| (b.rel_slack <= 1e-5).cmp(&(a.rel_slack <= 1e-5)))
            .then_with(|| pre.row_has_int[b.row].cmp(&pre.row_has_int[a.row]))
            .then_with(|| a.len.cmp(&b.len))
            .then_with(|| pre.row_active_cont[b.row].cmp(&pre.row_active_cont[a.row]))
            .then_with(|| a.rel_slack.total_cmp(&b.rel_slack))
            .then_with(|| a.row.cmp(&b.row))
            .then_with(|| a.dir.cmp(&b.dir))
    });
    (single_cands, agg_cands)
}

pub(super) fn separate_cmir_cuts(ctx: &CutContext<'_>, out: &mut Vec<Cut>) {
    let lp = ctx.lp;
    let pre = AggPrecomp::build(ctx);
    let init_work_rem = agg_work_budget(lp.row_starts[ctx.orig_num_rows]);
    let seed_work_cap = agg_seed_work_cap(init_work_rem);
    let mut agg_work_rem = init_work_rem;
    let mut ws = CmirWorkspace::new(lp.num_cols, ctx.orig_num_rows);
    let mut scan_work = ctx.orig_num_rows as u64;
    let (single_cands, agg_cands) = collect_cmir_candidates(ctx, &pre);

    let mut single_entries = 0usize;
    for cand in single_cands {
        if single_entries >= MAX_CMIR_SINGLE_ENTRIES {
            break;
        }
        single_entries = single_entries.saturating_add(cand.len);
        scan_work = scan_work.saturating_add(cand.len as u64);
        ws.base.clear();
        add_scaled_row(lp, &mut ws.base, cand.row, cand.sign);
        if let Some(cut) = eval_vub_modes_cmir(ctx, &ws.base, cand.raw_rhs, &mut ws.eval) {
            out.push(cut);
        }
    }

    for cand in agg_cands {
        let (r, is_eq) = (cand.row, is_eq_row(lp, cand.row));
        scan_work = scan_work.saturating_add(cand.len as u64);
        ws.base.clear();
        add_scaled_row(lp, &mut ws.base, r, cand.sign);

        let mut seed_agg_cuts: Vec<Cut> = Vec::new();
        ws.branch.copy_from(&ws.base);
        ws.reset_used(r);
        run_greedy_agg_chain(ctx, &pre, &mut ws, cand.raw_rhs, is_eq, &mut seed_agg_cuts);

        if agg_work_rem > 0 && (pre.row_active_cont[r] > 0 || (is_eq && cand.len <= 40)) {
            let seed_cap = agg_work_rem.min(seed_work_cap);
            let mut seed_rem = seed_cap;
            run_scored_multirow_agg(
                ctx,
                &pre,
                &mut ws,
                (r, cand.sign > 0.0, cand.raw_rhs),
                &mut seed_rem,
                &mut seed_agg_cuts,
            );
            agg_work_rem -= seed_cap - seed_rem;
        }
        retain_top_seed_cuts(seed_agg_cuts, 3, out);
    }
    let agg_work = init_work_rem.saturating_sub(agg_work_rem) as u64;
    crate::work::add(scan_work.saturating_add(agg_work).max(1));
}

fn retain_top_seed_cuts(mut cands: Vec<Cut>, max_keep: usize, out: &mut Vec<Cut>) {
    if cands.len() <= max_keep {
        out.extend(cands);
        return;
    }
    sort_cuts_best_first(&mut cands);
    let (mut kept, mut prev_sig) = (0usize, None);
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

fn step_agg_and_eval(
    ctx: &CutContext<'_>,
    ws: &mut CmirWorkspace,
    cur_rhs: &mut f64,
    step: (usize, f64, f64),
    out: &mut Vec<Cut>,
) -> bool {
    let (r_next, mult, rhs_next) = step;
    ws.used_rows.mark(r_next);
    if !apply_row_aggregation(ctx.lp, &mut ws.branch, cur_rhs, r_next, mult, rhs_next) {
        return false;
    }
    if let Some(cut) = eval_vub_modes_cmir(ctx, &ws.branch, *cur_rhs, &mut ws.eval) {
        out.push(cut);
    }
    true
}

fn run_greedy_agg_chain(
    ctx: &CutContext<'_>,
    pre: &AggPrecomp,
    ws: &mut CmirWorkspace,
    mut cur_rhs: f64,
    is_eq: bool,
    out: &mut Vec<Cut>,
) {
    let max_agg_steps = if is_eq { 12 } else { 6 };
    for _ in 1..max_agg_steps {
        if ws.branch.idx.len() > MAX_CMIR_AGG_ROW_LEN {
            break;
        }
        let (used, stamp) = ws.used_rows.raw();
        let Some(step) = find_next_aggregation_row(ctx, pre, &ws.branch, used, stamp, true) else {
            break;
        };
        if !step_agg_and_eval(ctx, ws, &mut cur_rhs, step, out) {
            break;
        }
    }
}

fn run_scored_multirow_agg(
    ctx: &CutContext<'_>,
    pre: &AggPrecomp,
    ws: &mut CmirWorkspace,
    seed: (usize, bool, f64),
    work_rem: &mut usize,
    out: &mut Vec<Cut>,
) {
    let (r0, r0_pos, init_rhs) = seed;
    ws.reset_used(r0);
    let (used, stamp) = ws.used_rows.raw();
    let first_steps = find_scored_agg_candidates(ctx, pre, &ws.base, used, stamp, 2, work_rem);

    for step1 in first_steps {
        let (r2, mult2, _) = step1;
        let first = SignedRow {
            row: r0,
            sign: RowSign::from_positive(r0_pos),
        };
        let second = SignedRow {
            row: r2,
            sign: RowSign::from_positive(mult2 > 0.0),
        };
        if !ws.mark_pair_seen(first, second) {
            continue;
        }
        ws.branch.copy_from(&ws.base);
        ws.reset_used(r0);
        let mut cur_rhs = init_rhs;
        if !step_agg_and_eval(ctx, ws, &mut cur_rhs, step1, out) {
            continue;
        }

        for _ in 2..12 {
            if *work_rem == 0 || ws.branch.idx.len() > MAX_CMIR_AGG_ROW_LEN {
                break;
            }
            let (used, stamp) = ws.used_rows.raw();
            let next_cands =
                find_scored_agg_candidates(ctx, pre, &ws.branch, used, stamp, 1, work_rem);
            let Some(&next_step) = next_cands.first() else {
                break;
            };
            if !step_agg_and_eval(ctx, ws, &mut cur_rhs, next_step, out) {
                break;
            }
        }
    }
}

fn eval_vub_modes_cmir(
    ctx: &CutContext<'_>,
    row: &DenseAcc,
    cur_rhs: f64,
    eval: &mut CmirEvalScratch,
) -> Option<Cut> {
    let run_mode = |eval: &mut CmirEvalScratch, mode| {
        let sub =
            apply_bound_sub_mode(ctx, row, cur_rhs, mode, &mut eval.agg, &mut eval.vub_slacks);
        (sub, generate_cmir_from_row(ctx, sub.agg_rhs, eval))
    };
    let (sub0, mut best) = run_mode(eval, BoundSubMode::TighterSlack);
    if sub0.has_unsub_tight_side {
        update_best_cut(&mut best, run_mode(eval, BoundSubMode::ForceAll).1);
    }
    if sub0.has_tight_pos_vub && best.is_none() {
        best = run_mode(eval, BoundSubMode::PositiveVubSlack).1;
    }
    best
}

fn collect_cmir_divisors(ctx: &CutContext<'_>, agg: &DenseAcc) -> Vec<f64> {
    let (mut deltas, mut frac_cands, mut other_int_a) = (vec![1.0], Vec::new(), Vec::new());
    for &c in &agg.idx {
        let a = agg.vals[c].abs();
        if ctx.is_int[c] && (1e-6..1e7).contains(&a) {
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
    other_int_a.sort_by(|a, b| b.total_cmp(a));
    for (a, _) in frac_cands {
        if !push_unique_divisor(&mut deltas, a, 11) {
            break;
        }
    }
    for a in other_int_a {
        if !push_unique_divisor(&mut deltas, a, 13) {
            break;
        }
    }
    deltas
}

fn generate_cmir_from_row(
    ctx: &CutContext<'_>,
    agg_rhs: f64,
    eval: &mut CmirEvalScratch,
) -> Option<Cut> {
    let deltas = collect_cmir_divisors(ctx, &eval.agg);
    eval.shifted.clear();
    eval.shifted.reserve(eval.agg.idx.len());
    let mut best_row_cut = None;
    for &delta in &deltas {
        if delta > 1e-9 {
            update_best_cut(
                &mut best_row_cut,
                eval_cmir_divisor(ctx, agg_rhs, delta, eval),
            );
        }
    }
    best_row_cut
}

fn eval_cmir_divisor(
    ctx: &CutContext<'_>,
    agg_rhs: f64,
    delta: f64,
    eval: &mut CmirEvalScratch,
) -> Option<Cut> {
    let lp = ctx.lp;
    let inv_d = 1.0 / delta;
    let mut b_hat = agg_rhs * inv_d;
    eval.shifted.clear();

    for &c in &eval.agg.idx {
        let a_tilde = eval.agg.vals[c] * inv_d;
        if a_tilde == 0.0 {
            continue;
        }
        if a_tilde.abs() <= 1e-12 {
            if relax_term_to_bound(lp, c, a_tilde, &mut b_hat) {
                continue;
            }
            return None;
        }
        let (l, u, x) = (lp.col_lb[c], lp.col_ub[c], ctx.primal[c]);
        let use_ub = if l.is_finite() && u.is_finite() {
            (u - x) < (x - l)
        } else {
            u.is_finite() && !l.is_finite()
        };
        let (bnd, is_lower) = if use_ub { (u, false) } else { (l, true) };
        if !bnd.is_finite() || (ctx.is_int[c] && (bnd - bnd.round()).abs() > 1e-9) {
            return None;
        }
        b_hat -= a_tilde * bnd;
        eval.shifted
            .push((c, if is_lower { a_tilde } else { -a_tilde }, is_lower, bnd));
    }

    if !b_hat.is_finite() {
        return None;
    }
    let f = b_hat - b_hat.floor();
    if !(CMIR_FRAC_MIN..=CMIR_FRAC_MAX).contains(&f) {
        return None;
    }
    let inv_1mf = 1.0 / (1.0 - f);

    eval.cut.clear();
    let mut rhs_x = b_hat.floor();
    for &(c, a_hat, is_lower, bound_val) in &eval.shifted {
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
        let signed = if is_lower { mir_coeff } else { -mir_coeff };
        rhs_x += signed * bound_val;
        eval.cut.add(c, signed);
    }

    for term in &eval.vub_slacks {
        let mir_s = (term.neg_slack_coeff * inv_d) * inv_1mf;
        if mir_s != 0.0 {
            eval.cut.add(term.cont_col, -mir_s);
            eval.cut.add(term.vub.bin_col, mir_s * term.vub.coeff);
            rhs_x -= mir_s * term.vub.const_ub;
        }
    }
    ctx.finalize_cut(&eval.cut, rhs_x)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BoundSubMode {
    TighterSlack,
    ForceAll,
    PositiveVubSlack,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct BoundSubResult {
    pub(super) agg_rhs: f64,
    pub(super) has_unsub_tight_side: bool,
    pub(super) has_tight_pos_vub: bool,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct VubSlackTerm {
    pub(super) cont_col: usize,
    pub(super) vub: VubInfo,
    pub(super) neg_slack_coeff: f64,
}

#[inline]
fn should_sub_tight_side(
    mode: BoundSubMode,
    bound_slack: f64,
    lb_slack: f64,
    allow_pos_vub_mode: bool,
    has_unsub_tight_side: &mut bool,
) -> bool {
    match mode {
        BoundSubMode::TighterSlack => {
            let sub = bound_slack <= lb_slack + 1e-6;
            if !sub {
                *has_unsub_tight_side = true;
            }
            sub
        }
        BoundSubMode::ForceAll => true,
        BoundSubMode::PositiveVubSlack => allow_pos_vub_mode,
    }
}

pub(super) fn apply_bound_sub_mode(
    ctx: &CutContext<'_>,
    row: &DenseAcc,
    cur_rhs: f64,
    mode: BoundSubMode,
    agg: &mut DenseAcc,
    vub_slacks: &mut Vec<VubSlackTerm>,
) -> BoundSubResult {
    let lp = ctx.lp;
    agg.clear();
    vub_slacks.clear();
    let (mut agg_rhs, mut has_unsub_tight_side, mut has_tight_pos_vub) = (cur_rhs, false, false);

    for &c in &row.idx {
        let a = row.vals[c];
        if a == 0.0 {
            continue;
        }
        if !ctx.is_int[c] {
            let lb_slack = if lp.col_lb[c].is_finite() {
                ctx.primal[c] - lp.col_lb[c]
            } else {
                f64::INFINITY
            };
            if a > 1e-9
                && let Some(vlb) = ctx.vlbs.get(c).copied().flatten()
            {
                let vlb_slack =
                    ctx.primal[c] - (vlb.coeff * ctx.primal[vlb.bin_col] + vlb.const_lb);
                if should_sub_tight_side(
                    mode,
                    vlb_slack,
                    lb_slack,
                    false,
                    &mut has_unsub_tight_side,
                ) {
                    let (shift, bin_coeff) = (a * vlb.const_lb, a * vlb.coeff);
                    agg_rhs -= shift;
                    agg_rhs += 2.0 * f64::EPSILON * (agg_rhs.abs() + shift.abs() + bin_coeff.abs());
                    agg.add(vlb.bin_col, bin_coeff);
                    continue;
                }
            }
            if let Some(vub) = ctx.vubs[c] {
                let vub_slack = vub.coeff * ctx.primal[vub.bin_col] + vub.const_ub - ctx.primal[c];
                if a > 1e-9 && vub_slack + 1e-6 < lb_slack {
                    has_tight_pos_vub = true;
                }
                let should_sub = if a < -1e-9 {
                    should_sub_tight_side(
                        mode,
                        vub_slack,
                        lb_slack,
                        true,
                        &mut has_unsub_tight_side,
                    )
                } else {
                    a > 1e-9
                        && mode == BoundSubMode::PositiveVubSlack
                        && vub_slack + 1e-6 < lb_slack
                };
                if should_sub {
                    agg_rhs -= a * vub.const_ub;
                    agg.add(vub.bin_col, a * vub.coeff);
                    if a > 1e-9 {
                        vub_slacks.push(VubSlackTerm {
                            cont_col: c,
                            vub,
                            neg_slack_coeff: -a,
                        });
                    }
                    continue;
                }
            }
        }
        agg.add(c, a);
    }

    BoundSubResult {
        agg_rhs,
        has_unsub_tight_side,
        has_tight_pos_vub,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuts::VubInfo;
    use crate::index::ColIdx;
    use crate::lp::LpProblem;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    fn assert_cuts_bitwise_eq(a: Option<&Cut>, b: Option<&Cut>, label: &str) {
        match (a, b) {
            (None, None) => {}
            (Some(ca), Some(cb)) => {
                assert_eq!(ca.cols, cb.cols, "{label}: cols mismatch");
                let a_bits: Vec<u64> = ca.vals.iter().map(|v| v.to_bits()).collect();
                let b_bits: Vec<u64> = cb.vals.iter().map(|v| v.to_bits()).collect();
                assert_eq!(a_bits, b_bits, "{label}: vals mismatch");
                assert_eq!(ca.rhs.to_bits(), cb.rhs.to_bits(), "{label}: rhs mismatch");
                assert_eq!(
                    ca.efficacy.to_bits(),
                    cb.efficacy.to_bits(),
                    "{label}: efficacy mismatch"
                );
                assert_eq!(
                    ca.norm.to_bits(),
                    cb.norm.to_bits(),
                    "{label}: norm mismatch"
                );
            }
            _ => assert_eq!(a.is_some(), b.is_some(), "{label}: Some vs None mismatch"),
        }
    }

    fn eval_vub_modes_cmir_reference(
        ctx: &CutContext<'_>,
        row: &DenseAcc,
        cur_rhs: f64,
    ) -> (Option<Cut>, bool, bool, bool) {
        let mut agg = DenseAcc::new(ctx.lp.num_cols);
        let mut vub_slacks = Vec::new();
        let mut best: Option<Cut> = None;
        let mut m0_diff = false;
        let mut m0_pos = false;
        let mut m0_hit = false;

        for mode in [
            BoundSubMode::TighterSlack,
            BoundSubMode::ForceAll,
            BoundSubMode::PositiveVubSlack,
        ] {
            let sub = apply_bound_sub_mode(ctx, row, cur_rhs, mode, &mut agg, &mut vub_slacks);
            let deltas = collect_cmir_divisors(ctx, &agg);
            let mut mode_best: Option<Cut> = None;
            for &delta in &deltas {
                if delta <= 1e-9 {
                    continue;
                }
                let mut fresh = CmirEvalScratch {
                    agg: DenseAcc::new(ctx.lp.num_cols),
                    cut: DenseAcc::new(ctx.lp.num_cols),
                    vub_slacks: vub_slacks.clone(),
                    shifted: Vec::with_capacity(agg.idx.len()),
                };
                fresh.agg.copy_from(&agg);
                if let Some(cut) = eval_cmir_divisor(ctx, sub.agg_rhs, delta, &mut fresh)
                    && mode_best
                        .as_ref()
                        .is_none_or(|prev| cut.efficacy > prev.efficacy)
                {
                    mode_best = Some(cut);
                }
            }
            if mode == BoundSubMode::TighterSlack {
                m0_diff = sub.has_unsub_tight_side;
                m0_pos = sub.has_tight_pos_vub;
                m0_hit = mode_best.is_some();
            }
            if let Some(cut) = mode_best
                && best
                    .as_ref()
                    .is_none_or(|prev| cut.efficacy > prev.efficacy)
            {
                best = Some(cut);
            }
            if mode == BoundSubMode::TighterSlack
                && !sub.has_unsub_tight_side
                && !sub.has_tight_pos_vub
            {
                break;
            }
            if mode == BoundSubMode::ForceAll && (!sub.has_tight_pos_vub || best.is_some()) {
                break;
            }
        }
        (best, m0_diff, m0_pos, m0_hit)
    }

    fn build_vub_test_lp() -> (LpProblem, Vec<bool>, Vec<bool>, Vec<Option<VubInfo>>) {
        let vars = vec![
            Variable {
                name: "y0".into(),
                obj: 0.0,
                lb: 0.0,
                ub: 1.0,
                var_type: VarType::Binary,
            },
            Variable {
                name: "y1".into(),
                obj: 0.0,
                lb: 0.0,
                ub: 1.0,
                var_type: VarType::Binary,
            },
            Variable {
                name: "y2".into(),
                obj: 0.0,
                lb: 0.0,
                ub: 1.0,
                var_type: VarType::Binary,
            },
            Variable {
                name: "x0".into(),
                obj: 0.0,
                lb: 0.0,
                ub: 10.0,
                var_type: VarType::Continuous,
            },
            Variable {
                name: "x1".into(),
                obj: 0.0,
                lb: 0.0,
                ub: 10.0,
                var_type: VarType::Continuous,
            },
        ];
        let rows = vec![ConstraintRow {
            name: "r0".into(),
            cols: vec![ColIdx(0)],
            vals: vec![1.0],
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 1.0,
        }];
        let prob = MipProblem::new(
            "cmir_vub_equiv".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let is_int = vec![true, true, true, false, false];
        let is_bin = vec![true, true, true, false, false];
        let vubs = vec![
            None,
            None,
            None,
            Some(VubInfo {
                bin_col: 0,
                coeff: 4.0,
                const_ub: 0.0,
            }),
            Some(VubInfo {
                bin_col: 1,
                coeff: 4.0,
                const_ub: 0.0,
            }),
        ];
        (lp, is_int, is_bin, vubs)
    }

    type PrimalRowGrid<'a> = ([f64; 5], &'a [(&'a [(usize, f64)], f64)]);

    fn vub_mode_test_grid() -> &'static [PrimalRowGrid<'static>] {
        &[
            (
                [0.4, 0.4, 0.5, 1.5, 1.5],
                &[
                    (&[(2, 2.0)], 1.5),
                    (&[(2, 2.0)], 2.0),
                    (&[(3, 1.0), (2, 1.0)], 2.0),
                    (&[(3, 1.0), (4, -1.0)], 1.5),
                    (&[(3, 1.0), (4, 1.0)], 3.0),
                    (&[(2, 2.0), (3, 0.1)], 1.2),
                ],
            ),
            (
                [0.9, 0.4, 0.5, 1.0, 1.5],
                &[
                    (&[(3, -1.0), (2, 2.0)], 1.5),
                    (&[(3, -1.0), (2, 2.0)], 2.0),
                    (&[(3, -1.0), (4, 1.0)], 0.5),
                    (&[(3, -1.0), (4, 1.0), (2, 2.0)], 1.5),
                    (&[(3, -1.0), (4, 1.0), (2, 1.0)], 0.5),
                    (&[(3, -1.0), (4, -1.0), (2, 2.0)], -0.5),
                    (&[(2, 2.0), (3, -0.1)], 1.2),
                    (&[(2, 2.0), (3, -0.1), (4, 0.1)], 1.2),
                    (&[(0, 1.0), (1, 1.0), (2, 2.0), (3, -0.1), (4, 0.1)], 1.7),
                ],
            ),
            (
                [0.9, 0.4, 0.0, 1.0, 1.5],
                &[
                    (&[(3, -1.0), (4, 1.0)], 1.5),
                    (&[(3, -1.0), (4, 1.0)], 2.5),
                    (&[(3, -1.0)], -0.5),
                    (&[(4, 1.0)], 1.5),
                    (&[(4, 1.0), (2, 2.0)], 1.5),
                ],
            ),
            (
                [0.4, 0.4, 0.0, 1.5, 1.5],
                &[
                    (&[(3, 1.0), (4, 1.0)], 3.5),
                    (&[(3, 1.0)], 1.5),
                    (&[(3, -1.0), (4, 1.0)], 0.5),
                    (&[(3, -1.0), (0, 2.0)], 0.5),
                ],
            ),
        ]
    }

    #[test]
    fn eval_vub_modes_cmir_matches_reference_across_all_mode_combinations() {
        let (lp, is_int, is_bin, vubs) = build_vub_test_lp();
        let row_is_int_slack = vec![false];
        let mut eval = CmirEvalScratch {
            agg: DenseAcc::new(lp.num_cols),
            cut: DenseAcc::new(lp.num_cols),
            vub_slacks: Vec::new(),
            shifted: Vec::new(),
        };
        let mut row = DenseAcc::new(lp.num_cols);
        let mut seen = [[false; 4]; 2];
        let mut mode2_fallback_hit = false;
        let mut mode1_improved_over_mode0 = false;

        for (p_idx, &(primal, row_cases)) in vub_mode_test_grid().iter().enumerate() {
            let ctx = CutContext {
                lp: &lp,
                primal: &primal,
                is_int: &is_int,
                is_bin: &is_bin,
                row_is_int_slack: &row_is_int_slack,
                vubs: &vubs,
                vlbs: &[],
                orig_num_rows: 1,
                max_cut_nnz: 10,
            };
            for (r_idx, &(terms, rhs)) in row_cases.iter().enumerate() {
                row.clear();
                for &(c, v) in terms {
                    row.add(c, v);
                }
                let got = eval_vub_modes_cmir(&ctx, &row, rhs, &mut eval);
                let (expected, m0_diff, m0_pos, m0_hit) =
                    eval_vub_modes_cmir_reference(&ctx, &row, rhs);
                assert_cuts_bitwise_eq(
                    got.as_ref(),
                    expected.as_ref(),
                    &format!("p{p_idx}_r{r_idx}"),
                );
                let combo = (usize::from(m0_diff) << 1) | usize::from(m0_pos);
                seen[usize::from(m0_hit)][combo] = true;
                if !m0_diff && m0_pos && !m0_hit && got.is_some() {
                    mode2_fallback_hit = true;
                }
                if m0_diff && !m0_pos && got.is_some() {
                    let sub0 = apply_bound_sub_mode(
                        &ctx,
                        &row,
                        rhs,
                        BoundSubMode::TighterSlack,
                        &mut eval.agg,
                        &mut eval.vub_slacks,
                    );
                    let m0_cut = generate_cmir_from_row(&ctx, sub0.agg_rhs, &mut eval);
                    if m0_cut.is_none()
                        || got
                            .as_ref()
                            .zip(m0_cut.as_ref())
                            .is_some_and(|(g, m0)| g.efficacy > m0.efficacy)
                    {
                        mode1_improved_over_mode0 = true;
                    }
                }
            }
        }

        for (m0_hit, row_seen) in seen.iter().enumerate() {
            for (combo, &hit) in row_seen.iter().enumerate() {
                assert!(
                    hit,
                    "uncovered VUB mode combination: mode0_hit={m0_hit} diff={} pos={}",
                    (combo >> 1) & 1,
                    combo & 1
                );
            }
        }
        assert!(
            mode2_fallback_hit,
            "must cover mode-0 empty + any_vub_diff=false + any_pos_vub=true -> mode-2 cut"
        );
        assert!(
            mode1_improved_over_mode0,
            "must cover mode-1 producing a better cut than mode-0 when any_vub_diff=true"
        );
    }

    #[test]
    fn long_tight_capacity_row_separates_valid_cmir_cut() {
        let n = 320usize;
        let vars: Vec<Variable> = (0..n)
            .map(|j| Variable {
                name: format!("x{j}"),
                obj: -1.0,
                lb: 0.0,
                ub: 1.0,
                var_type: VarType::Binary,
            })
            .collect();
        let rows = vec![ConstraintRow {
            name: "cap".into(),
            cols: (0..n).map(|j| ColIdx(j as u32)).collect(),
            vals: vec![2.0; n],
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 3.0,
        }];
        let prob = MipProblem::new(
            "long_cmir".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let mut primal = vec![0.0; n];
        primal[0] = 0.75;
        primal[1] = 0.75;
        let is_int = vec![true; n];
        let is_bin = vec![true; n];
        let row_is_int_slack = vec![true];
        let vubs = vec![None; n];
        let ctx = CutContext {
            lp: &lp,
            primal: &primal,
            is_int: &is_int,
            is_bin: &is_bin,
            row_is_int_slack: &row_is_int_slack,
            vubs: &vubs,
            vlbs: &[],
            orig_num_rows: 1,
            max_cut_nnz: n,
        };

        let mut cuts = Vec::new();
        separate_cmir_cuts(&ctx, &mut cuts);
        assert!(
            !cuts.is_empty(),
            "expected c-MIR cut from 320-column tight capacity row"
        );
        for cut in &cuts {
            let lhs_lp: f64 = cut
                .cols
                .iter()
                .zip(cut.vals.iter())
                .map(|(&c, &v)| v * primal[c])
                .sum();
            assert!(
                lhs_lp > cut.rhs + 1e-4,
                "cut not violated: lhs={lhs_lp} rhs={}",
                cut.rhs
            );
            assert!(0.0 <= cut.rhs + 1e-7, "cut cuts off zero vector");
            for j in 0..n {
                let lhs_ej: f64 = cut
                    .cols
                    .iter()
                    .zip(cut.vals.iter())
                    .filter(|&(&c, _)| c == j)
                    .map(|(_, &v)| v)
                    .sum();
                assert!(
                    lhs_ej <= cut.rhs + 1e-7,
                    "cut cuts off feasible unit vector e_{j}: lhs={lhs_ej} rhs={}",
                    cut.rhs
                );
            }
        }
    }

    fn build_agg_starvation_mip() -> (LpProblem, [usize; 5]) {
        let mut vars = Vec::new();
        for k in 0..8usize {
            vars.push(Variable {
                name: format!("s{k}"),
                obj: 0.0,
                lb: 0.0,
                ub: 10.0,
                var_type: VarType::Continuous,
            });
        }
        let col_f1 = vars.len();
        vars.push(Variable {
            name: "f1".into(),
            obj: 0.0,
            lb: 0.0,
            ub: 10.0,
            var_type: VarType::Continuous,
        });
        let col_dead = vars.len();
        vars.push(Variable {
            name: "d_dead".into(),
            obj: 0.0,
            lb: 0.0,
            ub: 10.0,
            var_type: VarType::Continuous,
        });
        let col_y0 = vars.len();
        let col_y1 = col_y0 + 1;
        let col_y2 = col_y0 + 2;
        for j in 0..3 {
            vars.push(Variable {
                name: format!("y{j}"),
                obj: 0.0,
                lb: 0.0,
                ub: 1.0,
                var_type: VarType::Binary,
            });
        }

        let mut rows = Vec::new();
        for r in 0..200usize {
            rows.push(ConstraintRow {
                name: format!("noise_{r}"),
                cols: [r % 8, (r + 1) % 8, (r + 2) % 8, (r + 3) % 8]
                    .into_iter()
                    .map(|c| ColIdx(c as u32))
                    .collect(),
                vals: vec![1.0, 1.0, -1.0, 1.0],
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 10.0,
            });
        }
        rows.push(ConstraintRow {
            name: "decoy_eq".into(),
            cols: vec![ColIdx(col_f1 as u32), ColIdx(col_dead as u32)],
            vals: vec![1.0, 1.0],
            sense: RowSense::Eq,
            lhs: 3.5,
            rhs: 3.5,
        });
        rows.push(ConstraintRow {
            name: "seed_eq".into(),
            cols: vec![ColIdx(col_f1 as u32), ColIdx(col_y0 as u32)],
            vals: vec![1.0, -2.0],
            sense: RowSense::Eq,
            lhs: 0.0,
            rhs: 0.0,
        });
        rows.push(ConstraintRow {
            name: "partner_le".into(),
            cols: vec![
                ColIdx(col_f1 as u32),
                ColIdx(col_y1 as u32),
                ColIdx(col_y2 as u32),
            ],
            vals: vec![-1.0, 2.0, 2.0],
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: -0.5,
        });

        let prob = MipProblem::new(
            "agg_starvation".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        (
            LpProblem::from_mip(&prob, None, None),
            [col_f1, col_dead, col_y0, col_y1, col_y2],
        )
    }

    #[test]
    fn high_index_promising_agg_pair_is_not_starved_by_early_scans() {
        let (lp, [col_f1, col_dead, col_y0, col_y1, col_y2]) = build_agg_starvation_mip();
        let num_cols = lp.num_cols;
        let num_rows = lp.num_rows;
        let mut primal = vec![5.0; num_cols];
        primal[col_f1] = 1.5;
        primal[col_dead] = 2.0;
        primal[col_y0] = 0.75;
        primal[col_y1] = 0.5;
        primal[col_y2] = 0.0;
        let mut is_int = vec![false; num_cols];
        is_int[col_y0] = true;
        is_int[col_y1] = true;
        is_int[col_y2] = true;
        let row_is_int_slack = vec![false; num_rows];
        let vubs = vec![None; num_cols];
        let ctx = CutContext {
            lp: &lp,
            primal: &primal,
            is_int: &is_int,
            is_bin: &is_int,
            row_is_int_slack: &row_is_int_slack,
            vubs: &vubs,
            vlbs: &[],
            orig_num_rows: num_rows,
            max_cut_nnz: num_cols,
        };

        let mut cuts = Vec::new();
        separate_cmir_cuts(&ctx, &mut cuts);
        assert!(
            !cuts.is_empty(),
            "expected multi-row c-MIR cut from high-index tight pair despite 200 early noise rows"
        );
        let mut feasible_mip = vec![5.0; num_cols];
        feasible_mip[col_f1] = 2.0;
        feasible_mip[col_dead] = 1.5;
        feasible_mip[col_y0] = 1.0;
        feasible_mip[col_y1] = 0.0;
        feasible_mip[col_y2] = 0.0;
        for cut in &cuts {
            let lhs_lp: f64 = cut
                .cols
                .iter()
                .zip(cut.vals.iter())
                .map(|(&c, &v)| v * primal[c])
                .sum();
            let lhs_mip: f64 = cut
                .cols
                .iter()
                .zip(cut.vals.iter())
                .map(|(&c, &v)| v * feasible_mip[c])
                .sum();
            assert!(
                lhs_lp > cut.rhs + 1e-4,
                "aggregated cut not violated at LP primal"
            );
            assert!(
                lhs_mip <= cut.rhs + 1e-7,
                "aggregated cut cuts off feasible MIP point: lhs={lhs_mip} rhs={}",
                cut.rhs
            );
        }
    }

    fn build_vlb_cmir_soundness_mip() -> MipProblem {
        let mk_var = |name: &str, var_type, lb, ub, obj| Variable {
            name: name.into(),
            var_type,
            lb,
            ub,
            obj,
        };
        let mk_row = |name: &str, sense, lhs, rhs, cols: &[u32], vals: &[f64]| ConstraintRow {
            name: name.into(),
            sense,
            lhs,
            rhs,
            cols: cols.iter().copied().map(ColIdx).collect(),
            vals: vals.to_vec(),
        };
        MipProblem::new(
            "vlb_cmir_soundness".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                mk_var("z0", VarType::Binary, 0.0, 1.0, 1.0),
                mk_var("z1", VarType::Binary, 0.0, 1.0, 1.0),
                mk_var("phi0", VarType::Continuous, -4.0, 4.0, 0.0),
                mk_var("phi1", VarType::Continuous, -4.0, 4.0, 0.0),
                mk_var(
                    "q",
                    VarType::Continuous,
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                    0.0,
                ),
            ],
            vec![
                mk_row(
                    "link_eq",
                    RowSense::Eq,
                    0.0,
                    0.0,
                    &[4, 2, 3],
                    &[1.0, 1.0, 1.0],
                ),
                mk_row("load", RowSense::Ge, 5.5, f64::INFINITY, &[4], &[1.0]),
                mk_row(
                    "vlb0",
                    RowSense::Ge,
                    0.0,
                    f64::INFINITY,
                    &[2, 0],
                    &[1.0, 4.0],
                ),
                mk_row(
                    "vlb1",
                    RowSense::Ge,
                    0.0,
                    f64::INFINITY,
                    &[3, 1],
                    &[1.0, 4.0],
                ),
                mk_row(
                    "vub0",
                    RowSense::Le,
                    f64::NEG_INFINITY,
                    0.0,
                    &[2, 0],
                    &[1.0, -4.0],
                ),
                mk_row(
                    "vub1",
                    RowSense::Le,
                    f64::NEG_INFINITY,
                    0.0,
                    &[3, 1],
                    &[1.0, -4.0],
                ),
            ],
        )
    }

    #[test]
    fn vlb_substituted_cmir_cuts_separate_lp_and_preserve_all_integer_points() {
        let prob = build_vlb_cmir_soundness_mip();
        let lp = LpProblem::from_mip(&prob, None, None);
        let (vubs, vlbs) =
            crate::cuts::pool::detect_vubs_and_vlbs_in_prefix(&prob, &lp, lp.num_rows);
        assert!(vlbs[2].is_some() && vlbs[3].is_some());

        let primal = [1.0, 0.375, -4.0, -1.5, 5.5];
        let is_int = [true, true, false, false, false];
        let row_is_int_slack = vec![false; lp.num_rows];
        let ctx_no_vlb = CutContext {
            lp: &lp,
            primal: &primal,
            is_int: &is_int,
            is_bin: &is_int,
            row_is_int_slack: &row_is_int_slack,
            vubs: &vubs,
            vlbs: &[],
            orig_num_rows: lp.num_rows,
            max_cut_nnz: lp.num_cols,
        };
        let ctx_with_vlb = CutContext {
            vlbs: &vlbs,
            ..ctx_no_vlb
        };

        let mut row = DenseAcc::new(lp.num_cols);
        row.add(2, 1.0);
        row.add(3, 1.0);
        let mut eval = CmirEvalScratch {
            agg: DenseAcc::new(lp.num_cols),
            cut: DenseAcc::new(lp.num_cols),
            vub_slacks: Vec::new(),
            shifted: Vec::new(),
        };
        assert!(eval_vub_modes_cmir(&ctx_no_vlb, &row, -5.5, &mut eval).is_none());
        let direct_cut = eval_vub_modes_cmir(&ctx_with_vlb, &row, -5.5, &mut eval);
        assert!(direct_cut.is_some());

        let mut cuts_with_vlb = Vec::new();
        separate_cmir_cuts(&ctx_with_vlb, &mut cuts_with_vlb);
        assert!(!cuts_with_vlb.is_empty());
        if let Some(c) = direct_cut {
            cuts_with_vlb.push(c);
        }

        let feasible_points = [
            [1.0, 1.0, -4.0, -1.5, 5.5],
            [1.0, 1.0, -1.5, -4.0, 5.5],
            [1.0, 1.0, -4.0, -4.0, 8.0],
            [1.0, 1.0, -2.75, -2.75, 5.5],
        ];
        for cut in &cuts_with_vlb {
            let eval = |pt: &[f64]| -> f64 {
                cut.cols
                    .iter()
                    .zip(cut.vals.iter())
                    .map(|(&c, &v)| v * pt[c])
                    .sum()
            };
            assert!(eval(&primal) > cut.rhs + 1e-4);
            for (idx, pt) in feasible_points.iter().enumerate() {
                assert!(
                    eval(pt) <= cut.rhs + 1e-7,
                    "VLB c-MIR cut cuts off feasible point {idx}: lhs={} rhs={}",
                    eval(pt),
                    cut.rhs
                );
            }
        }
    }
}
