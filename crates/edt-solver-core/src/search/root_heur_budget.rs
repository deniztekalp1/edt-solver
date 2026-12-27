//! Deterministic work-capped root heuristic budgets (`Component::HeurRootBudget`).

use crate::search::diving::{DIVE_MODE_COEFF_LOCK, try_diving_heuristic};
use crate::search::feas_jump::{FeasJumpConfig, try_feasibility_jump};
use crate::search::heuristics::{HeurCtx, try_rounding_heuristic};
use crate::search::rins_two_round::run_root_rins_two_round;
use crate::search::root::{RootEnv, RootIterData, RootState};
use crate::search::root_heuristics::{
    ROOT_POLISH_MIN_GAP, accept_root, heur_time_scale, root_heur_ctx, run_root_feas_pump,
    run_root_lp_heur, run_root_rins_dive, sanitize_heur_time_limit_s,
};
use crate::search::root_local_mip::{
    run_root_1opt_polish, run_root_2opt_swap_polish, run_root_local_mip_capped, run_root_submip,
};
use crate::search::submip::{relative_gap, try_rens_submip, try_rins_submip};
use crate::search::telemetry::run_recorded_heuristic;
use crate::search::types::{gap_closed, to_min_obj};
use crate::stats::HeurPhase;
use crate::toggles::Component;

const BUDGETED_LOCAL_MIP_MIN_GAP: f64 = 0.05;
const BUDGETED_RINS_SECOND_PASS_MIN_GAP: f64 = 0.001;

#[allow(clippy::struct_field_names)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RootHeurWorkBudget {
    pub(super) pre_cut_round_cap: u64,
    pub(super) pre_cut_dive_cap: u64,
    pub(super) post_cut_round_cap: u64,
    pub(super) post_cut_dive_cap: u64,
    pub(super) submip_call_cap: u64,
    pub(super) feas_pump_cap: u64,
    pub(super) polish_cap: u64,
}

impl RootHeurWorkBudget {
    #[must_use]
    pub(super) fn new(root_lp_work: u64, restart_idx: u32, has_incumbent: bool) -> Self {
        let pre_cut_round_cap = root_lp_work.clamp(1_000_000, 4_000_000);
        let pre_cut_dive_cap = root_lp_work.clamp(1_000_000, 4_000_000);
        let post_cut_round_cap = root_lp_work.clamp(1_000_000, 4_000_000);
        let post_cut_dive_cap = match (restart_idx == 0, has_incumbent) {
            (true, true) => root_lp_work.saturating_mul(2).clamp(2_000_000, 8_000_000),
            (true, false) => root_lp_work.saturating_mul(3).clamp(4_000_000, 12_000_000),
            (false, _) => root_lp_work.clamp(1_500_000, 4_000_000),
        };
        let submip_call_cap = if restart_idx == 0 {
            root_lp_work.saturating_mul(4).clamp(12_000_000, 20_000_000)
        } else {
            root_lp_work.saturating_mul(2).clamp(6_000_000, 12_000_000)
        };
        let feas_pump_cap = root_lp_work.saturating_mul(3).clamp(5_000_000, 12_000_000);
        let polish_cap = root_lp_work.saturating_mul(2).clamp(3_000_000, 8_000_000);
        Self {
            pre_cut_round_cap,
            pre_cut_dive_cap,
            post_cut_round_cap,
            post_cut_dive_cap,
            submip_call_cap,
            feas_pump_cap,
            polish_cap,
        }
    }

    #[inline]
    #[must_use]
    pub(super) fn remaining(deadline: u64) -> u64 {
        deadline.saturating_sub(crate::work::current())
    }
}

#[inline]
fn root_gap_closed(st: &RootState<'_, '_>) -> bool {
    st.inc
        .min_obj
        .is_some_and(|bm| gap_closed(bm, st.root_min_dual))
}

const fn budgeted_dive_modes(restart_idx: u32, started_with_inc: bool) -> &'static [u8] {
    match (started_with_inc, restart_idx == 0) {
        (true, false) => &[0, 2],
        _ => &[DIVE_MODE_COEFF_LOCK, 0, 1, 2],
    }
}

fn run_capped_lp_heur<F>(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    comp_src: (Component, HeurPhase, &str),
    opts: (bool, f64, u64, Option<f64>, u64),
    f: F,
) -> bool
where
    F: FnOnce(&HeurCtx<'_>, &mut crate::lp::DualSimplexSolver, &mut u64) -> Option<(f64, Vec<f64>)>,
{
    let (use_lean, cap_s, seed, best_min_obj, work_cap) = opts;
    if work_cap == 0 || env.budget.is_stopped() || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        return false;
    }
    let _work_guard = crate::work::WorkStopGuard::new(work_cap);
    run_root_lp_heur(
        env,
        st,
        iter,
        comp_src,
        (use_lean, cap_s, seed, best_min_obj, Some(work_cap)),
        f,
    )
}

pub(super) fn run_budgeted_pre_cut_heuristics(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
) {
    let scale = heur_time_scale(env);
    let caps = RootHeurWorkBudget::new(iter.root_lp_work, restart_idx, st.inc.min_obj.is_some());
    let best_min_snap = st.inc.min_obj;
    let has_cont = iter.has_continuous;
    run_capped_lp_heur(
        env,
        st,
        iter,
        (
            Component::Rounding,
            HeurPhase::RootPreCut,
            "root_pre_cut:rounding",
        ),
        (
            true,
            0.12 * scale,
            env.config.seed.wrapping_add(u64::from(restart_idx) * 31),
            best_min_snap,
            caps.pre_cut_round_cap,
        ),
        |ctx, solver, iters| try_rounding_heuristic(ctx, solver, has_cont, iters),
    );

    if st.inc.min_obj.is_none() {
        run_capped_lp_heur(
            env,
            st,
            iter,
            (
                Component::Diving,
                HeurPhase::RootPreCut,
                "root_pre_cut:diving",
            ),
            (
                true,
                0.14 * scale,
                env.config.seed.wrapping_add(11),
                None,
                caps.pre_cut_dive_cap,
            ),
            |ctx, solver, iters| {
                try_diving_heuristic(ctx, solver, DIVE_MODE_COEFF_LOCK, 200, iters)
            },
        );
    }

    let cur_min_dual = iter.root_sol.safe_dual_bound.map_or_else(
        || to_min_obj(env.orig_problem.obj_sense, iter.root_sol.obj_value) - 1e-6,
        |orig_db| orig_db.to_min(env.orig_problem.obj_sense).value(),
    );
    if let Some(best_min) = st.inc.min_obj
        && relative_gap(best_min, cur_min_dual) > ROOT_POLISH_MIN_GAP
    {
        run_root_2opt_swap_polish(
            env,
            st,
            iter,
            (restart_idx, HeurPhase::RootPreCut),
            0.10 * scale,
            20,
            Some(caps.pre_cut_round_cap),
        );
    }
    st.metrics
        .telemetry
        .lp
        .merge(&iter.lean_solver.take_telemetry());
}

pub(super) fn run_budgeted_root_heuristics_phase(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
) {
    let scale = heur_time_scale(env);
    let inc_before_phase = st.inc.min_obj;
    let init_caps =
        RootHeurWorkBudget::new(iter.root_lp_work, restart_idx, inc_before_phase.is_some());
    let has_cont = iter.has_continuous;
    run_capped_lp_heur(
        env,
        st,
        iter,
        (Component::Rounding, HeurPhase::RootPostCut, "root:rounding"),
        (
            false,
            0.4 * scale,
            env.config.seed.wrapping_add(u64::from(restart_idx) * 13),
            inc_before_phase,
            init_caps.post_cut_round_cap,
        ),
        |ctx, solver, iters| try_rounding_heuristic(ctx, solver, has_cont, iters),
    );

    run_root_rins_two_round(env, st, iter, restart_idx);

    let caps = RootHeurWorkBudget::new(iter.root_lp_work, restart_idx, st.inc.min_obj.is_some());
    if !root_gap_closed(st) {
        run_budgeted_root_diving_phase(env, st, iter, restart_idx, caps);
    }

    if env.config.allow_submip && !root_gap_closed(st) {
        run_budgeted_heavy_heuristics(env, st, iter, restart_idx, inc_before_phase, caps);
    }

    st.metrics
        .telemetry
        .lp
        .merge(&iter.lean_solver.take_telemetry());
    st.metrics
        .telemetry
        .lp
        .merge(&iter.lp_solver.take_telemetry());
}

fn run_budgeted_root_diving_phase(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
    caps: RootHeurWorkBudget,
) {
    if caps.post_cut_dive_cap == 0 {
        return;
    }
    let scale = heur_time_scale(env);
    let time_limit_s = sanitize_heur_time_limit_s(env.config.time_limit_s);
    let max_dive_budget = if restart_idx == 0 {
        (time_limit_s * 0.16).clamp(0.05, 0.8 * scale)
    } else {
        (time_limit_s * 0.06).clamp(0.03, 0.25 * scale)
    };
    let started_with_inc = st.inc.min_obj.is_some();
    let stop_on_first_inc = !started_with_inc;
    let modes = budgeted_dive_modes(restart_idx, started_with_inc);
    let dive_deadline = crate::work::current().saturating_add(caps.post_cut_dive_cap);
    let mut zero_yield_dives = 0u8;
    for &mode in modes {
        let rem_total = env.budget.remaining_secs();
        let rem_work = RootHeurWorkBudget::remaining(dive_deadline);
        if rem_total <= 0.05
            || rem_work == 0
            || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
            || zero_yield_dives >= 2
            || root_gap_closed(st)
        {
            break;
        }
        if stop_on_first_inc && st.inc.min_obj.is_some() {
            break;
        }
        let cur_tight_inc = st
            .inc
            .min_obj
            .is_some_and(|bm| relative_gap(bm, st.root_min_dual) <= 0.05);
        let slice_s = (max_dive_budget / (modes.len() as f64)).min(rem_total * 0.5);
        let dive_steps = if mode == DIVE_MODE_COEFF_LOCK && !cur_tight_inc {
            320
        } else {
            160
        };
        let seed = env
            .config
            .seed
            .wrapping_add(u64::from(mode) + u64::from(restart_idx) * 17);
        let improved = run_capped_lp_heur(
            env,
            st,
            iter,
            (Component::Diving, HeurPhase::RootPostCut, "root:diving"),
            (false, slice_s, seed, None, rem_work),
            |ctx, solver, iters| try_diving_heuristic(ctx, solver, mode, dive_steps, iters),
        );
        if improved {
            zero_yield_dives = 0;
        } else {
            zero_yield_dives += 1;
        }
        if stop_on_first_inc && st.inc.min_obj.is_some() {
            break;
        }
    }
}

fn run_budgeted_heavy_heuristics(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
    inc_before_phase: Option<f64>,
    caps: RootHeurWorkBudget,
) {
    let scale = heur_time_scale(env);
    if restart_idx == 0 {
        run_budgeted_feas_jump(env, st, iter, scale);
        run_root_feas_pump(env, st, iter, scale, Some(caps.feas_pump_cap));
        run_budgeted_rens(env, st, iter, scale, caps.submip_call_cap);
        run_root_local_mip_capped(
            env,
            st,
            iter,
            scale,
            BUDGETED_LOCAL_MIP_MIN_GAP,
            Some(caps.polish_cap),
        );
    }

    run_budgeted_incumbent_polish(env, st, iter, restart_idx, inc_before_phase, caps);
}

fn run_budgeted_feas_jump(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    scale: f64,
) {
    let need_fj = st.inc.min_obj.is_none_or(|best_min| {
        !gap_closed(best_min, st.root_min_dual)
            && (best_min - st.root_min_dual) > 0.05 * (1.0 + best_min.abs())
    });
    let rem_fj = env.budget.remaining_secs();
    if !need_fj || rem_fj <= 0.25 || env.budget.lp_iters_exceeded(st.metrics.lp_iters) {
        return;
    }
    let (cap_s, work_budget) = if st.inc.min_obj.is_none() {
        ((rem_fj * 0.10).min(0.35 * scale), 2_500_000)
    } else {
        ((rem_fj * 0.04).min(0.12 * scale), 1_000_000)
    };
    let best_min_snap = st.inc.min_obj;
    let hctx = root_heur_ctx(HeurPhase::RootPostCut, st, iter);
    run_recorded_heuristic(
        Component::FeasJump,
        env.config.toggles.is_enabled(Component::FeasJump),
        hctx,
        &mut st.metrics,
        |iters| {
            try_feasibility_jump(
                env.orig_problem,
                &st.reduced,
                &st.map,
                &iter.lean_lp,
                Some(&iter.root_sol.primal),
                Some(&mut iter.lean_solver),
                FeasJumpConfig {
                    max_work_ops: work_budget,
                    budget: env.budget.sub_budget(cap_s),
                    seed: env.config.seed.wrapping_add(733),
                    best_min_obj: best_min_snap,
                },
                iters,
            )
        },
        |sol| accept_root(env, &mut st.inc, st.trace, sol, "root:feas_jump"),
    );
}

fn run_budgeted_rens(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &RootIterData,
    scale: f64,
    call_cap: u64,
) {
    let rem_rens = env.budget.remaining_secs();
    let need_rens = st
        .inc
        .min_obj
        .is_none_or(|best_min| !gap_closed(best_min, st.root_min_dual));
    if !need_rens
        || call_cap == 0
        || rem_rens <= 0.25
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        return;
    }
    let rens_cap = if st.inc.min_obj.is_none() {
        (rem_rens * 0.14).min(0.45 * scale)
    } else {
        (rem_rens * 0.08).min(0.25 * scale)
    };
    run_root_submip(
        env,
        st,
        iter,
        Component::Rens,
        (100, rens_cap, env.config.seed.wrapping_add(503)),
        Some(call_cap),
        try_rens_submip,
    );
}

fn run_budgeted_incumbent_polish(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
    inc_before_phase: Option<f64>,
    caps: RootHeurWorkBudget,
) {
    run_root_rins_two_round(env, st, iter, restart_idx);
    let scale = heur_time_scale(env);
    run_root_rins_dive(env, st, iter, restart_idx, Some(caps.polish_cap));

    let inc_changed = match (inc_before_phase, st.inc.min_obj) {
        (None, Some(_)) => true,
        (Some(old), Some(cur)) => cur < old - 1e-9,
        _ => false,
    };
    run_root_1opt_polish(
        env,
        st,
        iter,
        restart_idx,
        inc_changed,
        Some(caps.polish_cap),
    );
    if (restart_idx == 0 || inc_changed) && st.inc.min_obj.is_some() && !root_gap_closed(st) {
        run_root_2opt_swap_polish(
            env,
            st,
            iter,
            (restart_idx, HeurPhase::RootPostCut),
            0.15 * scale,
            35,
            Some(caps.polish_cap),
        );
    }
    run_budgeted_rins_submip(env, st, iter, restart_idx, caps.submip_call_cap);
}

fn run_budgeted_rins_submip(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &RootIterData,
    restart_idx: u32,
    call_cap: u64,
) {
    let scale = heur_time_scale(env);
    for pass in 0..3u64 {
        let (Some(best_min), Some(inc_sol)) = (st.inc.min_obj, st.inc.orig_sol.clone()) else {
            return;
        };
        let rem_total = env.budget.remaining_secs();
        let min_gap = if pass == 0 {
            0.0
        } else {
            BUDGETED_RINS_SECOND_PASS_MIN_GAP
        };
        if call_cap == 0
            || rem_total <= 0.2
            || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
            || gap_closed(best_min, st.root_min_dual)
            || (pass > 0 && relative_gap(best_min, st.root_min_dual) <= min_gap)
        {
            return;
        }
        let seed = env
            .config
            .seed
            .wrapping_add(401 + u64::from(restart_idx) * 43 + pass * 107);
        let improved = run_root_submip(
            env,
            st,
            iter,
            Component::RinsSubmip,
            (80, (rem_total * 0.10).min(0.30 * scale), seed),
            Some(call_cap),
            |req, iters, sub_lp| try_rins_submip(req, &inc_sol, iters, sub_lp),
        );
        if !improved {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_scaling_and_caps_stay_strictly_bounded_for_small_mid_and_huge_root_lp() {
        let tiny_no_inc = RootHeurWorkBudget::new(0, 0, false);
        assert_eq!(tiny_no_inc.pre_cut_round_cap, 1_000_000);
        assert_eq!(tiny_no_inc.pre_cut_dive_cap, 1_000_000);
        assert_eq!(tiny_no_inc.post_cut_round_cap, 1_000_000);
        assert_eq!(tiny_no_inc.post_cut_dive_cap, 4_000_000);
        assert_eq!(tiny_no_inc.submip_call_cap, 12_000_000);
        assert_eq!(tiny_no_inc.feas_pump_cap, 5_000_000);
        assert_eq!(tiny_no_inc.polish_cap, 3_000_000);

        let tiny_with_inc = RootHeurWorkBudget::new(100, 0, true);
        assert_eq!(tiny_with_inc.post_cut_dive_cap, 2_000_000);
        assert_eq!(tiny_with_inc.submip_call_cap, 12_000_000);
        assert_eq!(tiny_with_inc.feas_pump_cap, 5_000_000);
        assert_eq!(tiny_with_inc.polish_cap, 3_000_000);

        let mid_no_inc = RootHeurWorkBudget::new(3_000_000, 0, false);
        assert_eq!(mid_no_inc.pre_cut_round_cap, 3_000_000);
        assert_eq!(mid_no_inc.pre_cut_dive_cap, 3_000_000);
        assert_eq!(mid_no_inc.post_cut_round_cap, 3_000_000);
        assert_eq!(mid_no_inc.post_cut_dive_cap, 9_000_000);
        assert_eq!(mid_no_inc.submip_call_cap, 12_000_000);
        assert_eq!(mid_no_inc.feas_pump_cap, 9_000_000);
        assert_eq!(mid_no_inc.polish_cap, 6_000_000);

        let mid_with_inc = RootHeurWorkBudget::new(4_000_000, 0, true);
        assert_eq!(mid_with_inc.post_cut_dive_cap, 8_000_000);
        assert_eq!(mid_with_inc.submip_call_cap, 16_000_000);
        assert_eq!(mid_with_inc.feas_pump_cap, 12_000_000);
        assert_eq!(mid_with_inc.polish_cap, 8_000_000);

        let huge_no_inc = RootHeurWorkBudget::new(u64::MAX, 0, false);
        assert_eq!(huge_no_inc.pre_cut_round_cap, 4_000_000);
        assert_eq!(huge_no_inc.pre_cut_dive_cap, 4_000_000);
        assert_eq!(huge_no_inc.post_cut_round_cap, 4_000_000);
        assert_eq!(huge_no_inc.post_cut_dive_cap, 12_000_000);
        assert_eq!(huge_no_inc.submip_call_cap, 20_000_000);
        assert_eq!(huge_no_inc.feas_pump_cap, 12_000_000);
        assert_eq!(huge_no_inc.polish_cap, 8_000_000);

        let huge_with_inc = RootHeurWorkBudget::new(u64::MAX, 0, true);
        assert_eq!(huge_with_inc.post_cut_dive_cap, 8_000_000);
        assert_eq!(huge_with_inc.submip_call_cap, 20_000_000);

        let restart_tiny = RootHeurWorkBudget::new(0, 1, true);
        assert_eq!(restart_tiny.post_cut_dive_cap, 1_500_000);
        assert_eq!(restart_tiny.submip_call_cap, 6_000_000);
        assert_eq!(restart_tiny.feas_pump_cap, 5_000_000);
        assert_eq!(restart_tiny.polish_cap, 3_000_000);

        let restart_mid = RootHeurWorkBudget::new(3_500_000, 1, false);
        assert_eq!(restart_mid.post_cut_dive_cap, 3_500_000);
        assert_eq!(restart_mid.submip_call_cap, 7_000_000);

        let restart_huge = RootHeurWorkBudget::new(u64::MAX, 2, false);
        assert_eq!(restart_huge.post_cut_dive_cap, 4_000_000);
        assert_eq!(restart_huge.submip_call_cap, 12_000_000);
    }

    #[test]
    fn dive_modes_and_remaining_deadline_match_restart_and_incumbent_state() {
        assert_eq!(
            budgeted_dive_modes(0, true),
            &[DIVE_MODE_COEFF_LOCK, 0, 1, 2]
        );
        assert_eq!(
            budgeted_dive_modes(0, false),
            &[DIVE_MODE_COEFF_LOCK, 0, 1, 2]
        );
        assert_eq!(budgeted_dive_modes(1, true), &[0, 2]);
        assert_eq!(
            budgeted_dive_modes(1, false),
            &[DIVE_MODE_COEFF_LOCK, 0, 1, 2]
        );

        let _session = crate::work::WorkSession::new(None);
        crate::work::add(200);
        let deadline = crate::work::current().saturating_add(300);
        assert_eq!(RootHeurWorkBudget::remaining(deadline), 300);

        crate::work::add(120);
        assert_eq!(RootHeurWorkBudget::remaining(deadline), 180);

        crate::work::add(250);
        assert_eq!(RootHeurWorkBudget::remaining(deadline), 0);
    }
}
