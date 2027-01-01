//! Root-node and periodic B&B node primal heuristic orchestration.

use super::rins_two_round::run_root_rins_two_round;
use crate::index::NodeId;
use crate::search::diving::{DiveMode, try_diving_heuristic, try_rins_dive};
use crate::search::heuristics::{HeurCtx, RoundingMode, try_rounding_heuristic};
use crate::search::root::{RootEnv, RootIterData, RootState};
use crate::search::root_local_mip::{
    dispatch_feas_jump, run_root_1opt_polish, run_root_2opt_swap_polish, run_root_local_mip_capped,
};
use crate::search::submip::{
    FixRateAdapter, SubMipBudgetMode, SubMipOutcome, SubMipReq, relative_gap, try_rens_submip,
    try_rins_submip_with_target,
};
use crate::search::telemetry::IncumbentTracker;
use crate::search::telemetry::{
    HeurRecordCtx, RecordedHeurOutcome, run_recorded_heuristic,
    run_recorded_submip_heuristic_outcome,
};
use crate::search::types::to_min_obj;
use crate::stats::{HeurPhase, LpTelemetry};
use crate::toggles::Component;
use crate::trace_log::TraceLog;
use crate::work::{WorkStopGuard, current};

pub(super) const ROOT_POLISH_MIN_GAP: f64 = 0.005;
const ROOT_DIVE_WORK_MULT: u64 = 5;
const ROOT_DIVE_WORK_FLOOR: u64 = 5_000_000;
const BUDGETED_LOCAL_MIP_MIN_GAP: f64 = 0.05;
const BUDGETED_RINS_SECOND_PASS_MIN_GAP: f64 = 0.001;
const ROOT_RENS_MAX_NODES: u64 = 150;
const ROOT_RINS_MAX_PASSES: u64 = 5;
const ROOT_RINS_BASE_MAX_NODES: u64 = 120;
const ROOT_RINS_IMPROVE_BONUS_NODES: u64 = 50;

pub(super) use crate::search::in_tree_heur::run_serial_node_heuristics;

#[inline]
pub(super) fn root_budget_allows(env: &RootEnv<'_>, st: &RootState<'_, '_>) -> bool {
    !env.budget.is_stopped() && !env.budget.lp_iters_exceeded(st.metrics.lp_iters)
}

pub(super) fn root_heur_work_cap(root_lp_work: u64, mult: u64) -> u64 {
    let floor = ROOT_DIVE_WORK_FLOOR
        .saturating_mul(mult)
        .div_ceil(ROOT_DIVE_WORK_MULT);
    root_lp_work.saturating_mul(mult).max(floor)
}

pub(super) fn accept_root(
    env: &RootEnv<'_>,
    inc: &mut IncumbentTracker,
    trace: &mut TraceLog<'_>,
    sol: Vec<f64>,
    src: &str,
) -> Option<f64> {
    inc.try_accept_obj(env.orig_problem, sol, NodeId(0), src, env.budget, trace)
}

pub(super) fn root_heur_dual(st: &RootState<'_, '_>, iter: &RootIterData) -> Option<f64> {
    if st.dual.min_dual.is_finite() {
        Some(iter.lp.to_orig_obj(st.dual.min_dual))
    } else {
        iter.root_sol
            .safe_dual_bound
            .map(crate::types::ExactLpDual::value)
            .or_else(|| {
                iter.root_sol
                    .obj_value
                    .is_finite()
                    .then_some(iter.root_sol.obj_value)
            })
    }
}

pub(super) fn root_heur_ctx(
    phase: HeurPhase,
    st: &RootState<'_, '_>,
    iter: &RootIterData,
) -> HeurRecordCtx {
    HeurRecordCtx::root(phase, st.inc.orig_obj(), root_heur_dual(st, iter))
}

pub(super) fn run_root_recorded<F>(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    meta: (Component, HeurPhase, &str),
    dual: Option<f64>,
    work_guard: Option<u64>,
    f: F,
) -> bool
where
    F: FnOnce(
        &crate::problem::MipProblem,
        &crate::presolve::PresolveMap,
        &mut u64,
    ) -> Option<(f64, Vec<f64>)>,
{
    let (comp, phase, src) = meta;
    let hctx = HeurRecordCtx::root(phase, st.inc.orig_obj(), dual);
    let (reduced, map) = (&st.reduced, &st.map);
    run_recorded_heuristic(
        comp,
        env.config.toggles.is_enabled(comp),
        hctx,
        &mut st.metrics,
        |iters| {
            let _guard = work_guard.filter(|&w| w > 0).map(WorkStopGuard::new);
            f(reduced, map, iters)
        },
        |sol| accept_root(env, &mut st.inc, st.trace, sol, src),
    )
}

pub(super) fn run_root_lp_heur<F>(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    comp_src: (Component, HeurPhase, &str),
    opts: (bool, bool, u64, Option<f64>, u64),
    f: F,
) -> bool
where
    F: FnOnce(&HeurCtx<'_>, &mut crate::lp::DualSimplexSolver, &mut u64) -> Option<(f64, Vec<f64>)>,
{
    let (use_lean, guarded, seed, best_min_obj, work_cap) = opts;
    if work_cap == 0 || !root_budget_allows(env, st) {
        return false;
    }
    let dual = root_heur_dual(st, iter);
    run_root_recorded(
        env,
        st,
        comp_src,
        dual,
        guarded.then_some(work_cap),
        |reduced, map, iters| {
            let (lp, solver) = if use_lean {
                (&iter.lean_lp, &mut iter.lean_solver)
            } else {
                (&iter.lp, &mut iter.aux.lp_solver)
            };
            let ctx = HeurCtx {
                orig_problem: env.orig_problem,
                reduced,
                map,
                lp,
                cur_lb: &lp.col_lb,
                cur_ub: &lp.col_ub,
                lp_primal: &iter.root_sol.primal,
                basis: &iter.root_sol.basis,
                down_locks: &iter.down_locks,
                up_locks: &iter.up_locks,
                budget: env.budget.sub_budget_with_work(f64::INFINITY, work_cap),
                seed,
                best_min_obj,
                max_repair_iters: (iter.root_lp_iters / 2).clamp(800, 4_000),
            };
            f(&ctx, solver, iters)
        },
    )
}

pub(super) fn run_pre_cut_heuristics(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
) {
    if !env.config.enable_heuristics || env.budget.is_stopped() {
        return;
    }
    let budgeted = env.config.allows_submip();
    let (round_cap, dive_cap) = if budgeted {
        let caps =
            RootHeurWorkBudget::new(iter.root_lp_work, restart_idx, st.inc.min_obj().is_some());
        (caps.pre_cut_round, caps.pre_cut_dive)
    } else {
        let cap = root_heur_work_cap(iter.root_lp_work, 1);
        (cap, cap)
    };
    let (best_min_snap, has_cont) = (st.inc.min_obj(), iter.has_continuous);
    run_root_lp_heur(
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
            budgeted,
            env.config.seed.wrapping_add(u64::from(restart_idx) * 31),
            best_min_snap,
            round_cap,
        ),
        |ctx, solver, iters| {
            try_rounding_heuristic(ctx, solver, has_cont, RoundingMode::WithShifted, iters)
        },
    );
    let cur_min_dual = iter.root_sol.safe_dual_bound.map_or_else(
        || to_min_obj(env.orig_problem.obj_sense, iter.root_sol.obj_value) - 1e-6,
        |orig_db| orig_db.to_min(env.orig_problem.obj_sense).value(),
    );
    let dives: &[(DiveMode, usize, u64)] = if budgeted {
        &[(DiveMode::CoeffLock, 200, 11)]
    } else {
        &[
            (DiveMode::Fractional, 200, 0),
            (DiveMode::CoeffLock, 260, 11),
        ]
    };
    for &(mode, steps, seed_off) in dives {
        if let Some(best_min) = st.inc.min_obj() {
            if budgeted || relative_gap(best_min, cur_min_dual) <= 0.05 {
                break;
            }
            if mode == DiveMode::Fractional {
                continue;
            }
        }
        run_root_lp_heur(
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
                budgeted,
                env.config.seed.wrapping_add(seed_off),
                None,
                dive_cap,
            ),
            |ctx, solver, iters| try_diving_heuristic(ctx, solver, mode, steps, iters),
        );
    }
    if let Some(best_min) = st.inc.min_obj()
        && relative_gap(best_min, cur_min_dual) > ROOT_POLISH_MIN_GAP
    {
        run_root_2opt_swap_polish(
            env,
            st,
            iter,
            (restart_idx, HeurPhase::RootPreCut),
            20,
            round_cap,
        );
    }
    st.metrics.drain_lp(&mut iter.lean_solver);
}

#[derive(Clone, Copy)]
enum DiveStopPolicy {
    StopOnFirstIncAndTwoMisses,
    StopAfterTwoTightIncMisses,
}

fn run_root_dive_loop(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
    modes: &[DiveMode],
    work_budget: u64,
    policy: DiveStopPolicy,
) {
    if work_budget == 0 {
        return;
    }
    let stop_on_first_inc =
        matches!(policy, DiveStopPolicy::StopOnFirstIncAndTwoMisses) && st.inc.min_obj().is_none();
    let deadline = current().saturating_add(work_budget);
    let mut zero_yield = 0u8;
    for &mode in modes {
        let rem_work = RootHeurWorkBudget::remaining(deadline);
        if rem_work == 0 || !root_budget_allows(env, st) || st.root_bound_fathoms() {
            break;
        }
        let cur_tight_inc = st
            .inc
            .min_obj()
            .is_some_and(|bm| relative_gap(bm, st.dual.min_dual) <= 0.05);
        let should_stop = match policy {
            DiveStopPolicy::StopOnFirstIncAndTwoMisses => {
                zero_yield >= 2 || (stop_on_first_inc && st.inc.min_obj().is_some())
            }
            DiveStopPolicy::StopAfterTwoTightIncMisses => cur_tight_inc && zero_yield >= 2,
        };
        if should_stop {
            break;
        }
        let dive_steps = if mode == DiveMode::CoeffLock && !cur_tight_inc {
            320
        } else {
            160
        };
        let seed = env
            .config
            .seed
            .wrapping_add(mode.seed_offset() + u64::from(restart_idx) * 17);
        let guarded = matches!(policy, DiveStopPolicy::StopOnFirstIncAndTwoMisses);
        let improved = run_root_lp_heur(
            env,
            st,
            iter,
            (Component::Diving, HeurPhase::RootPostCut, "root:diving"),
            (false, guarded, seed, None, rem_work),
            |ctx, solver, iters| try_diving_heuristic(ctx, solver, mode, dive_steps, iters),
        );
        if improved {
            zero_yield = 0;
        } else if guarded || cur_tight_inc {
            zero_yield += 1;
        }
    }
}

pub(super) fn run_root_heuristics_phase(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
) {
    let inc_before_phase = st.inc.min_obj();
    if env.config.allows_submip() {
        let initial =
            RootHeurWorkBudget::new(iter.root_lp_work, restart_idx, inc_before_phase.is_some());
        let available = dispatch(
            env,
            st,
            iter,
            restart_idx,
            (initial.post_cut_round, initial.post_cut_dive),
        );
        let mut caps =
            RootHeurWorkBudget::new(iter.root_lp_work, restart_idx, st.inc.min_obj().is_some());
        caps.post_cut_dive = caps.post_cut_dive.min(available);
        if !st.root_bound_fathoms() {
            let modes = budgeted_dive_modes(restart_idx, st.inc.min_obj().is_some());
            run_root_dive_loop(
                env,
                st,
                iter,
                restart_idx,
                modes,
                caps.post_cut_dive,
                DiveStopPolicy::StopOnFirstIncAndTwoMisses,
            );
        }
        if !st.root_bound_fathoms() {
            run_budgeted_heavy_heuristics(env, st, iter, restart_idx, inc_before_phase, caps);
        }
    } else {
        let dive_mult = if restart_idx == 0 {
            ROOT_DIVE_WORK_MULT
        } else {
            ROOT_DIVE_WORK_MULT / 2
        };
        let available = dispatch(
            env,
            st,
            iter,
            restart_idx,
            (
                root_heur_work_cap(iter.root_lp_work, 2),
                root_heur_work_cap(iter.root_lp_work, dive_mult),
            ),
        );
        if available > 0 {
            let _guard = WorkStopGuard::new(available);
            let has_tight_inc = st
                .inc
                .min_obj()
                .is_some_and(|bm| relative_gap(bm, st.dual.min_dual) <= 0.05);
            let modes: &[DiveMode] = match (restart_idx == 0, has_tight_inc) {
                (true, true) => &[
                    DiveMode::Fractional,
                    DiveMode::ObjGuided,
                    DiveMode::LockWeighted,
                ],
                (true, false) => &[
                    DiveMode::CoeffLock,
                    DiveMode::Fractional,
                    DiveMode::LockWeighted,
                    DiveMode::ObjGuided,
                    DiveMode::UpBias,
                ],
                (false, true) => &[DiveMode::Fractional, DiveMode::ObjGuided],
                (false, false) => &[DiveMode::CoeffLock, DiveMode::Fractional],
            };
            run_root_dive_loop(
                env,
                st,
                iter,
                restart_idx,
                modes,
                available,
                DiveStopPolicy::StopAfterTwoTightIncMisses,
            );
        }
    }
    st.metrics.drain_lp(&mut iter.lean_solver);
    st.metrics.drain_lp(&mut iter.aux.lp_solver);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RootHeurWorkBudget {
    pub(super) pre_cut_round: u64,
    pub(super) pre_cut_dive: u64,
    pub(super) post_cut_round: u64,
    pub(super) post_cut_dive: u64,
    pub(super) feas_jump: u64,
    pub(super) submip_call: u64,
    pub(super) polish: u64,
}

impl RootHeurWorkBudget {
    #[must_use]
    pub(super) fn new(root_lp_work: u64, restart_idx: u32, has_incumbent: bool) -> Self {
        let round_cap = |max_hi| {
            if root_lp_work > 8_000_000 {
                (root_lp_work / 2).clamp(4_000_000, max_hi)
            } else {
                root_lp_work.clamp(1_000_000, 4_000_000)
            }
        };
        let post_cut_dive = match (restart_idx == 0, has_incumbent) {
            (true, true) => root_lp_work.saturating_mul(2).clamp(2_000_000, 8_000_000),
            (true, false) => root_lp_work.saturating_mul(3).clamp(4_000_000, 12_000_000),
            (false, _) => root_lp_work.clamp(1_500_000, 4_000_000),
        };
        let submip_call = if restart_idx == 0 {
            root_lp_work.saturating_mul(4).clamp(12_000_000, 80_000_000)
        } else {
            root_lp_work.saturating_mul(2).clamp(6_000_000, 40_000_000)
        };
        Self {
            pre_cut_round: round_cap(12_000_000),
            pre_cut_dive: root_lp_work.clamp(1_000_000, 4_000_000),
            post_cut_round: round_cap(16_000_000),
            post_cut_dive,
            feas_jump: Self::feas_jump_work_cap(has_incumbent),
            submip_call,
            polish: root_lp_work.saturating_mul(2).clamp(3_000_000, 8_000_000),
        }
    }

    #[inline]
    #[must_use]
    pub(super) const fn feas_jump_work_cap(has_incumbent: bool) -> u64 {
        if has_incumbent { 1_000_000 } else { 2_500_000 }
    }

    #[inline]
    #[must_use]
    pub(super) const fn rens_submip_params() -> (u64, SubMipBudgetMode) {
        (ROOT_RENS_MAX_NODES, SubMipBudgetMode::Expanded)
    }

    #[inline]
    #[must_use]
    pub(super) fn remaining(deadline: u64) -> u64 {
        deadline.saturating_sub(current())
    }
}

const fn budgeted_dive_modes(restart_idx: u32, started_with_inc: bool) -> &'static [DiveMode] {
    match (started_with_inc, restart_idx == 0) {
        (true, false) => &[DiveMode::Fractional, DiveMode::ObjGuided],
        _ => &[
            DiveMode::CoeffLock,
            DiveMode::Fractional,
            DiveMode::LockWeighted,
            DiveMode::ObjGuided,
        ],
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
    if restart_idx == 0 {
        let need_fj = !st.root_bound_fathoms()
            && st.inc.min_obj().is_none_or(|best_min| {
                (best_min - st.dual.min_dual) > 0.05 * (1.0 + best_min.abs())
            });
        if need_fj && root_budget_allows(env, st) {
            let work_budget = RootHeurWorkBudget::feas_jump_work_cap(st.inc.min_obj().is_some());
            let dual = root_heur_dual(st, iter);
            dispatch_feas_jump(
                env,
                st,
                &iter.lean_lp,
                Some(&iter.root_sol.primal),
                Some(&mut iter.lean_solver),
                (HeurPhase::RootPostCut, "root:feas_jump", dual),
                (work_budget, env.config.seed.wrapping_add(733), true),
            );
        }
        if !st.root_bound_fathoms() && caps.submip_call > 0 && root_budget_allows(env, st) {
            let (max_nodes, mode) = RootHeurWorkBudget::rens_submip_params();
            run_root_submip(
                env,
                st,
                iter,
                Component::Rens,
                (max_nodes, env.config.seed.wrapping_add(503), mode),
                caps.submip_call,
                try_rens_submip,
            );
        }
        run_root_local_mip_capped(env, st, iter, BUDGETED_LOCAL_MIP_MIN_GAP, caps.polish);
    }

    if caps.polish > 0
        && let Some(inc_sol) = st.inc.clone_orig_sol()
        && !st.root_bound_fathoms()
    {
        let (best_min_snap, seed) = (
            st.inc.min_obj(),
            env.config
                .seed
                .wrapping_add(99 + u64::from(restart_idx) * 29),
        );
        run_root_lp_heur(
            env,
            st,
            iter,
            (
                Component::RinsDive,
                HeurPhase::RootPostCut,
                "root:rins_dive",
            ),
            (false, true, seed, best_min_snap, caps.polish),
            |ctx, solver, iters| try_rins_dive(ctx, solver, &inc_sol, iters),
        );
    }

    let inc_changed = match (inc_before_phase, st.inc.min_obj()) {
        (None, Some(_)) => true,
        (Some(old), Some(cur)) => cur < old - 1e-9,
        _ => false,
    };
    run_root_1opt_polish(env, st, iter, restart_idx, inc_changed, caps.polish);
    if (restart_idx == 0 || inc_changed) && st.inc.min_obj().is_some() && !st.root_bound_fathoms() {
        run_root_2opt_swap_polish(
            env,
            st,
            iter,
            (restart_idx, HeurPhase::RootPostCut),
            35,
            caps.polish,
        );
    }
    if restart_idx > 0 && inc_changed {
        st.cut.rins_fix_adapter.on_new_incumbent();
    }
    run_root_rins_submip_loop(
        env,
        st,
        iter,
        restart_idx,
        BUDGETED_RINS_SECOND_PASS_MIN_GAP,
        caps.submip_call,
    );
}

/// Keep the old rounding + diving envelope. Leave one observed LP's worth
/// of headroom for the parent when approaching a finite global limit.
fn allowance(round: u64, dive: u64, left: u64, lp: u64) -> u64 {
    round.saturating_add(dive).min(left.saturating_sub(lp))
}

/// Only spend the early slot on a verified incumbent that has survived
/// pre-cut heuristics, separation and post-cut rounding without improvement.
fn stalled(start: Option<f64>, now: Option<f64>) -> bool {
    matches!((start,now), (Some(a),Some(b)) if a.is_finite() && a.to_bits()==b.to_bits())
}

pub(super) fn dispatch(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart: u32,
    caps: (u64, u64),
) -> u64 {
    let (round, dive) = caps;
    let start = current();
    let left = env
        .budget
        .work_limit()
        .unwrap_or(u64::MAX)
        .saturating_sub(start);
    let total = allowance(round, dive, left, iter.root_lp_work);
    if total == 0 || !root_budget_allows(env, st) {
        return 0;
    }
    let deadline = start.saturating_add(total);
    let _stop = WorkStopGuard::new(total);
    let (cont, before) = (iter.has_continuous, st.inc.min_obj());
    run_root_lp_heur(
        env,
        st,
        iter,
        (Component::Rounding, HeurPhase::RootPostCut, "root:rounding"),
        (
            false,
            true,
            env.config.seed.wrapping_add(u64::from(restart) * 13),
            before,
            round.min(total),
        ),
        |ctx, solver, iters| {
            try_rounding_heuristic(ctx, solver, cont, RoundingMode::WithShifted, iters)
        },
    );
    if stalled(iter.aux.initial_incumbent, st.inc.verified_min_obj()) {
        run_root_rins_two_round(env, st, iter, restart, deadline);
    }
    if st.root_bound_fathoms() {
        return 0;
    }
    deadline.saturating_sub(current()).min(dive)
}

#[derive(Clone, Copy)]
pub(super) struct RootSubMipSpec<'a> {
    pub(super) comp: Component,
    pub(super) src: &'a str,
    pub(super) dual: Option<f64>,
    pub(super) lp_primal: &'a [f64],
    pub(super) lp_reduced_costs: Option<&'a [f64]>,
    pub(super) max_nodes: u64,
    pub(super) budget_mode: SubMipBudgetMode,
    pub(super) seed: u64,
    pub(super) work_cap: u64,
    pub(super) use_primal_cutoff: bool,
}

pub(super) fn run_root_submip_spec<F>(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &RootIterData,
    spec: RootSubMipSpec<'_>,
    f: F,
) -> RecordedHeurOutcome
where
    F: FnOnce(&SubMipReq<'_>, &mut u64, &mut LpTelemetry) -> SubMipOutcome,
{
    let mut sub_lp = LpTelemetry::default();
    let hctx = HeurRecordCtx::root(HeurPhase::RootPostCut, st.inc.orig_obj(), spec.dual);
    let primal_cutoff = spec.use_primal_cutoff.then(|| st.inc.orig_obj()).flatten();
    let recorded = run_recorded_submip_heuristic_outcome(
        spec.comp,
        env.config.toggles.is_enabled(spec.comp),
        hctx,
        &mut st.metrics,
        |iters| {
            let _work_guard = WorkStopGuard::new(spec.work_cap);
            let req = SubMipReq {
                orig_problem: env.orig_problem,
                reduced: &st.reduced,
                map: &st.map,
                cur_lb: &iter.lp.col_lb,
                cur_ub: &iter.lp.col_ub,
                lp_primal: spec.lp_primal,
                lp_reduced_costs: spec.lp_reduced_costs,
                max_nodes: spec.max_nodes,
                max_lp_iters: None,
                budget_mode: spec.budget_mode,
                budget: env
                    .budget
                    .sub_budget_with_work(f64::INFINITY, spec.work_cap),
                seed: spec.seed,
                toggles: &env.config.toggles,
                root_lp_iters: iter.root_lp_iters,
                primal_cutoff,
            };
            f(&req, iters, &mut sub_lp)
        },
        |sol| accept_root(env, &mut st.inc, st.trace, sol, spec.src),
    );
    st.metrics.telemetry.lp.merge(&sub_lp);
    recorded
}

fn run_root_submip<F>(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &RootIterData,
    comp: Component,
    opts: (u64, u64, SubMipBudgetMode),
    work_cap: u64,
    f: F,
) -> RecordedHeurOutcome
where
    F: FnOnce(&SubMipReq<'_>, &mut u64, &mut LpTelemetry) -> SubMipOutcome,
{
    let (max_nodes, seed, budget_mode) = opts;
    let src = format!("root:{}", comp.as_str());
    let spec = RootSubMipSpec {
        comp,
        src: &src,
        dual: root_heur_dual(st, iter),
        lp_primal: &iter.root_sol.primal,
        lp_reduced_costs: Some(&iter.root_sol.reduced_costs),
        max_nodes,
        budget_mode,
        seed,
        work_cap,
        use_primal_cutoff: comp != Component::Rens,
    };
    run_root_submip_spec(env, st, iter, spec, f)
}

fn run_root_rins_submip_loop(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
    second_pass_min_gap: f64,
    work_cap: u64,
) {
    if !env.config.toggles.is_enabled(Component::RinsSubmip) || work_cap == 0 {
        return;
    }
    let adaptive = env.config.allows_submip()
        && env
            .config
            .toggles
            .is_enabled(Component::HeurAdaptiveFixRate);
    let (mut retries_used, mut had_improvement) = (0u8, false);
    for pass in 0..ROOT_RINS_MAX_PASSES {
        let (Some(best_min), Some(inc_sol)) = (st.inc.min_obj(), st.inc.clone_orig_sol()) else {
            return;
        };
        let allowance = iter.aux.rins.remaining.min(work_cap);
        if allowance == 0
            || !root_budget_allows(env, st)
            || st.root_bound_fathoms()
            || (had_improvement && relative_gap(best_min, st.dual.min_dual) <= second_pass_min_gap)
        {
            return;
        }
        let seed = env
            .config
            .seed
            .wrapping_add(401 + u64::from(restart_idx) * 43 + pass * 107);
        let (target, allow_wider, diversify_streak) = st.cut.rins_fix_adapter.rins_params(adaptive);
        let max_nodes =
            ROOT_RINS_BASE_MAX_NODES + u64::from(had_improvement) * ROOT_RINS_IMPROVE_BONUS_NODES;
        let before = current();
        let res = run_root_submip(
            env,
            st,
            iter,
            Component::RinsSubmip,
            (max_nodes, seed, SubMipBudgetMode::Expanded),
            allowance,
            |req, iters, sub_lp| {
                try_rins_submip_with_target(
                    req,
                    &inc_sol,
                    target,
                    allow_wider,
                    diversify_streak,
                    iters,
                    sub_lp,
                )
            },
        );
        iter.aux.rins.charge(current().saturating_sub(before));
        if adaptive {
            st.cut
                .rins_fix_adapter
                .record_outcome(res.outcome, res.fixing_rate_pct);
        }
        if res.improved {
            had_improvement = true;
        } else if adaptive
            && retries_used < 1
            && FixRateAdapter::should_immediate_retry(res.outcome)
        {
            retries_used += 1;
        } else {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_scaling_and_caps_stay_strictly_bounded_for_small_mid_and_huge_root_lp() {
        let no_inc_cases = [
            (
                0, 1_000_000, 1_000_000, 1_000_000, 4_000_000, 2_500_000, 12_000_000, 3_000_000,
            ),
            (
                3_000_000, 3_000_000, 3_000_000, 3_000_000, 9_000_000, 2_500_000, 12_000_000,
                6_000_000,
            ),
            (
                u64::MAX,
                12_000_000,
                4_000_000,
                16_000_000,
                12_000_000,
                4_000_000,
                80_000_000,
                8_000_000,
            ),
        ];
        for (lp_w, pre_r, pre_d, post_r, post_d, fj, submip, polish) in no_inc_cases {
            let b = RootHeurWorkBudget::new(lp_w, 0, false);
            assert_eq!(
                (
                    b.pre_cut_round,
                    b.pre_cut_dive,
                    b.post_cut_round,
                    b.post_cut_dive,
                    b.submip_call,
                    b.polish
                ),
                (pre_r, pre_d, post_r, post_d, submip, polish)
            );
            if lp_w == 0 {
                assert_eq!(b.feas_jump, fj);
            }
        }

        let with_inc_cases = [
            (
                100,
                0,
                true,
                2_000_000,
                Some(1_000_000),
                12_000_000,
                Some(3_000_000),
            ),
            (
                4_000_000,
                0,
                true,
                8_000_000,
                None,
                16_000_000,
                Some(8_000_000),
            ),
            (u64::MAX, 0, true, 8_000_000, None, 80_000_000, None),
            (0, 1, true, 1_500_000, None, 6_000_000, Some(3_000_000)),
            (3_500_000, 1, false, 3_500_000, None, 7_000_000, None),
            (u64::MAX, 2, false, 4_000_000, None, 40_000_000, None),
        ];
        for (lp_w, restarts, has_inc, post_d, fj, submip, polish) in with_inc_cases {
            let b = RootHeurWorkBudget::new(lp_w, restarts, has_inc);
            assert_eq!((b.post_cut_dive, b.submip_call), (post_d, submip));
            if let Some(exp_fj) = fj {
                assert_eq!(b.feas_jump, exp_fj);
            }
            if let Some(exp_p) = polish {
                assert_eq!(b.polish, exp_p);
            }
        }
    }

    #[test]
    fn dive_modes_and_remaining_deadline_match_restart_and_incumbent_state() {
        assert_eq!(
            budgeted_dive_modes(0, true),
            &[
                DiveMode::CoeffLock,
                DiveMode::Fractional,
                DiveMode::LockWeighted,
                DiveMode::ObjGuided,
            ]
        );
        assert_eq!(
            budgeted_dive_modes(0, false),
            &[
                DiveMode::CoeffLock,
                DiveMode::Fractional,
                DiveMode::LockWeighted,
                DiveMode::ObjGuided,
            ]
        );
        assert_eq!(
            budgeted_dive_modes(1, true),
            &[DiveMode::Fractional, DiveMode::ObjGuided]
        );
        assert_eq!(
            budgeted_dive_modes(1, false),
            &[
                DiveMode::CoeffLock,
                DiveMode::Fractional,
                DiveMode::LockWeighted,
                DiveMode::ObjGuided,
            ]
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

    #[test]
    fn root_heuristic_budgets_and_solve_trace_are_invariant_to_time_limit() {
        use crate::index::ColIdx;
        use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
        use crate::solve::{SolveConfig, solve_mip};

        assert_eq!(
            RootHeurWorkBudget::rens_submip_params(),
            (ROOT_RENS_MAX_NODES, SubMipBudgetMode::Expanded)
        );
        assert_eq!(RootHeurWorkBudget::feas_jump_work_cap(false), 2_500_000);
        assert_eq!(RootHeurWorkBudget::feas_jump_work_cap(true), 1_000_000);

        let num_bins = 24usize;
        let mut vars: Vec<Variable> = (0..num_bins)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -((j % 7) as f64 + 1.5),
            })
            .collect();
        vars.push(Variable {
            name: "s".to_string(),
            var_type: VarType::Continuous,
            lb: 0.0,
            ub: 5.0,
            obj: 0.25,
        });
        let mut rows = Vec::new();
        for g in 0..8usize {
            let mut cols = Vec::new();
            let mut vals = Vec::new();
            for k in 0..6usize {
                let j = (g * 3 + k) % num_bins;
                cols.push(ColIdx(j as u32));
                vals.push(((k + g) % 4 + 2) as f64);
            }
            cols.push(ColIdx(num_bins as u32));
            vals.push(-1.0);
            rows.push(ConstraintRow {
                name: format!("c{g}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 7.5,
                cols,
                vals,
            });
        }
        let prob = MipProblem::new(
            "root_heur_tl_invariance".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );

        let run = |time_limit_s: f64, deterministic: bool, clock_scale: f64| {
            let out = solve_mip(
                &prob,
                &SolveConfig {
                    time_limit_s,
                    deterministic,
                    clock_scale,
                    node_limit: Some(5),
                    seed: 42,
                    ..SolveConfig::default()
                },
            );
            let heur_work: Vec<(String, u64, u64, u64)> = out
                .stats
                .telemetry
                .heuristics
                .iter()
                .map(|(k, v)| (k.clone(), v.calls, v.work_units, v.lp_iters))
                .collect();
            (
                out.stats.status,
                out.stats.work_units,
                out.stats.lp_iters,
                out.stats.primal_bound.map(f64::to_bits),
                out.stats.dual_bound.map(f64::to_bits),
                heur_work,
            )
        };

        let r_10s = run(10.0, false, 1.0);
        let r_120s = run(120.0, false, 1.0);
        let r_inf = run(f64::INFINITY, false, 1.0);
        let r_det = run(10.0, true, 1.0);
        let r_scaled = run(120.0, false, 25.0);

        assert!(!r_10s.5.is_empty(), "expected root heuristics to execute");
        assert_eq!(r_10s, r_120s, "10s vs 120s timed runs diverged");
        assert_eq!(r_10s, r_inf, "10s vs infinite time limit diverged");
        assert_eq!(r_10s, r_det, "timed vs deterministic runs diverged");
        assert_eq!(r_10s, r_scaled, "1x vs 25x clock-scaled runs diverged");
    }

    #[test]
    fn only_unchanged_verified_objectives_are_stalled() {
        assert!(!stalled(None, None));
        assert!(!stalled(None, Some(4.)));
        assert!(!stalled(Some(5.), Some(4.)));
        assert!(!stalled(Some(f64::INFINITY), Some(f64::INFINITY)));
        assert!(stalled(Some(-5.), Some(-5.)));
    }
    #[test]
    fn no_new_budget_and_parent_reserve_survives() {
        assert_eq!(allowance(4, 8, 100, 20), 12);
        assert_eq!(allowance(4, 8, 25, 20), 5);
        assert_eq!(allowance(4, 8, 10, 20), 0);
        assert_eq!(allowance(u64::MAX, 8, 10, 1), 9);
    }
}
