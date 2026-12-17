use super::{
    LpStatus, ProbePairOut, ProbeParentSnapshot, STRONG_BRANCH_ITER_LIMIT, SoundBranchCtx,
    SoundBranchMut, probe_lp_cfg, to_min_obj,
};

/// A partial objective can prioritize further work, never certify a prune.
/// Retry only unfinished directions. Charge all pivots even on a restart.
pub(super) fn refine_promising(
    ctx: &SoundBranchCtx<'_>,
    state: &mut SoundBranchMut<'_>,
    snap: Option<&ProbeParentSnapshot>,
    pair: &mut ProbePairOut,
    threshold: f64,
) {
    let (Some(d), Some(u)) = (pair.sol_d, pair.sol_u) else {
        return;
    };
    if ![d, u]
        .iter()
        .all(|s| matches!(s.status, LpStatus::Optimal | LpStatus::IterationLimit))
    {
        return;
    }
    let gain = |v| (to_min_obj(ctx.base.reduced.obj_sense, v) - ctx.base.parent_min_obj).max(1e-6);
    if gain(d.obj_value) * gain(u.obj_value) < threshold {
        return;
    }
    let sc = &state.sb_scratch;
    for (slot, lb, ub) in [
        (&mut pair.sol_d, &sc.down_lb, &sc.down_ub),
        (&mut pair.sol_u, &sc.up_lb, &sc.up_ub),
    ] {
        if !slot.is_some_and(|s| s.status == LpStatus::IterationLimit) {
            continue;
        }
        let cap = ctx.base.budget.remaining_lp_iters(
            *state.lp_iters + pair.iters,
            STRONG_BRANCH_ITER_LIMIT as usize,
        );
        if cap < STRONG_BRANCH_ITER_LIMIT as usize {
            return;
        }
        let result = state.lp_solver.probe_with_snapshot(
            lb,
            ub,
            snap,
            ctx.base.basis,
            &probe_lp_cfg(ctx, cap as u64),
        );
        pair.iters += result.iters;
        *slot = Some(result);
    }
}

use super::{BestSb, BranchDecision, apply_sb_eval, best_sb_to_decision, probe_candidate_pair};

pub(super) fn run_serial_strong_branching(
    ctx: &SoundBranchCtx<'_>,
    state: &mut SoundBranchMut<'_>,
    sb_cands: &[(usize, f64)],
) -> Option<BranchDecision> {
    let node_cap = if ctx.base.depth == 0 { 800u64 } else { 360u64 };
    let snap = state.lp_solver.capture_probe_snapshot(ctx.base.basis);
    let (mut node_iters, mut streak) = (0u64, 0u32);
    let (mut extra, mut best, mut early) = (Vec::new(), BestSb::None, None);
    for &(j, fd) in sb_cands {
        if node_iters >= node_cap || streak >= 4 {
            break;
        }
        let base_iters = *state.lp_iters;
        // Screen challengers only when we already have a meaningful score.
        let full = STRONG_BRANCH_ITER_LIMIT as usize;
        let threshold = best.map_or(0.0, |(_, score, _, _)| score);
        let lim = if threshold > 1e-9 { full / 4 } else { full };
        let mut pair = probe_candidate_pair(
            state.lp_solver,
            state.sb_scratch,
            (ctx, snap.as_ref()),
            j,
            |spent| ctx.base.budget.remaining_lp_iters(base_iters + spent, lim) as u64,
            &mut extra,
        );
        if lim < full && !pair.exhausted {
            refine_promising(ctx, state, snap.as_ref(), &mut pair, threshold);
        }
        *state.lp_iters += pair.iters;
        *state.sb_lp_iters += pair.iters;
        node_iters += pair.iters;
        if pair.exhausted {
            break;
        }
        match apply_sb_eval(ctx, state, (j, fd), &pair, &mut extra, &mut best) {
            Err(dec) => {
                early = Some(dec);
                break;
            }
            Ok(true) => streak = 0,
            Ok(false) => streak += 1,
        }
    }
    if let Some(ref s) = snap {
        state.lp_solver.restore_probe_snapshot(s);
    }
    early.or_else(|| best_sb_to_decision(best, extra))
}
