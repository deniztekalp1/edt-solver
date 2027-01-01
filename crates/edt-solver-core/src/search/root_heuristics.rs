//! Root-node and periodic B&B node primal heuristic orchestration.

use super::rins_two_round::run_root_rins_two_round;
use crate::index::NodeId;
use crate::lp::LpSolution;
use crate::search::diving::{DiveMode, try_diving_heuristic, try_rins_dive};
use crate::search::feas_jump::{FeasJumpConfig, FeasJumpInput, try_feasibility_jump_with_bounds};
use crate::search::heuristics::{HeurCtx, try_rounding_heuristic};
use crate::search::in_tree_heur::try_feasibility_pump;
use crate::search::root::{RootEnv, RootIterData, RootState};
use crate::search::root_local_mip::run_root_2opt_swap_polish;
use crate::search::root_local_mip::{
    run_root_1opt_polish, run_root_local_mip_capped, run_root_rins_submip_loop, run_root_submip,
};
use crate::search::submip::relative_gap;
use crate::search::submip::{SubMipBudgetMode, try_rens_submip};
use crate::search::telemetry::run_recorded_heuristic;
use crate::search::telemetry::{HeurRecordCtx, run_recorded_named_heuristic};
use crate::search::types::{IncumbentTracker, to_min_obj};
use crate::stats::HeurPhase;
use crate::toggles::Component;
use crate::trace_log::TraceLog;
use crate::work::{WorkStopGuard, current};

pub(super) const ROOT_POLISH_MIN_GAP: f64 = 0.005;
const ROOT_DIVE_WORK_MULT: u64 = 5;
const ROOT_DIVE_WORK_FLOOR: u64 = 5_000_000;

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

pub(super) fn root_heur_ctx(
    phase: HeurPhase,
    st: &RootState<'_, '_>,
    iter: &RootIterData,
) -> HeurRecordCtx {
    let dual = if st.root_min_dual.is_finite() {
        Some(iter.lp.to_orig_obj(st.root_min_dual))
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
    };
    HeurRecordCtx::root(phase, st.inc.orig_obj(), dual)
}

pub(super) fn run_root_lp_heur<F>(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    comp_src: (Component, HeurPhase, &str),
    opts: (bool, u64, Option<f64>, u64),
    f: F,
) -> bool
where
    F: FnOnce(&HeurCtx<'_>, &mut crate::lp::DualSimplexSolver, &mut u64) -> Option<(f64, Vec<f64>)>,
{
    let (comp, phase, src) = comp_src;
    run_root_lp_heur_named(env, st, iter, (comp, comp.as_str(), phase, src), opts, f)
}

fn run_root_lp_heur_named<F>(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    comp_src: (Component, &str, HeurPhase, &str),
    opts: (bool, u64, Option<f64>, u64),
    f: F,
) -> bool
where
    F: FnOnce(&HeurCtx<'_>, &mut crate::lp::DualSimplexSolver, &mut u64) -> Option<(f64, Vec<f64>)>,
{
    let (comp, tel_name, phase, src) = comp_src;
    let (use_lean, seed, best_min_obj, work_cap) = opts;
    if work_cap == 0 || env.budget.is_stopped() || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        return false;
    }
    let hctx = root_heur_ctx(phase, st, iter);
    run_recorded_named_heuristic(
        tel_name,
        env.config.toggles.is_enabled(comp),
        hctx,
        &mut st.metrics,
        |iters| {
            let (lp, solver) = if use_lean {
                (&iter.lean_lp, &mut iter.lean_solver)
            } else {
                (&iter.lp, &mut iter.lp_solver)
            };
            let budget = env.budget.sub_budget_with_work(f64::INFINITY, work_cap);
            let ctx = HeurCtx {
                orig_problem: env.orig_problem,
                reduced: &st.reduced,
                map: &st.map,
                lp,
                cur_lb: &lp.col_lb,
                cur_ub: &lp.col_ub,
                lp_primal: &iter.root_sol.primal,
                basis: &iter.root_sol.basis,
                down_locks: &iter.down_locks,
                up_locks: &iter.up_locks,
                budget,
                seed,
                best_min_obj,
                max_repair_iters: (iter.root_lp_iters / 2).clamp(800, 4_000),
            };
            f(&ctx, solver, iters)
        },
        |sol| accept_root(env, &mut st.inc, st.trace, sol, src),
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
    if env.config.allow_submip {
        run_budgeted_pre_cut_heuristics(env, st, iter, restart_idx);
        return;
    }
    let pre_cut_work = root_heur_work_cap(iter.root_lp_work, 1);
    let best_min_snap = st.inc.min_obj();
    let has_cont = iter.has_continuous;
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
            env.config.seed.wrapping_add(u64::from(restart_idx) * 31),
            best_min_snap,
            pre_cut_work,
        ),
        |ctx, solver, iters| try_rounding_heuristic(ctx, solver, has_cont, true, iters),
    );
    let cur_min_dual = iter.root_sol.safe_dual_bound.map_or_else(
        || to_min_obj(env.orig_problem.obj_sense, iter.root_sol.obj_value) - 1e-6,
        |orig_db| orig_db.to_min(env.orig_problem.obj_sense).value(),
    );
    for (mode, steps, seed_off) in [
        (DiveMode::Fractional, 200usize, 0u64),
        (DiveMode::CoeffLock, 260, 11),
    ] {
        if let Some(best_min) = st.inc.min_obj() {
            if relative_gap(best_min, cur_min_dual) <= 0.05 {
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
                env.config.seed.wrapping_add(seed_off),
                None,
                pre_cut_work,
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
            pre_cut_work,
        );
    }
    st.metrics
        .telemetry
        .lp
        .merge(&iter.lean_solver.take_telemetry());
}

pub(super) fn run_root_heuristics_phase(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
) {
    if env.config.allow_submip {
        run_budgeted_root_heuristics_phase(env, st, iter, restart_idx);
        return;
    }
    let dive_mult = if restart_idx == 0 {
        ROOT_DIVE_WORK_MULT
    } else {
        ROOT_DIVE_WORK_MULT / 2
    };
    let caps = (
        root_heur_work_cap(iter.root_lp_work, 2),
        root_heur_work_cap(iter.root_lp_work, dive_mult),
    );
    let available = dispatch(env, st, iter, restart_idx, caps);
    if available > 0 {
        let _guard = crate::work::WorkStopGuard::new(available);
        run_root_diving_phase(env, st, iter, restart_idx, available);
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
    let deadline = crate::work::current().saturating_add(work_budget);
    let mut zero_yield = 0u8;
    for &mode in modes {
        let rem_work = RootHeurWorkBudget::remaining(deadline);
        if rem_work == 0
            || env.budget.is_stopped()
            || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
            || st.root_bound_fathoms()
        {
            break;
        }
        let cur_tight_inc = st
            .inc
            .min_obj()
            .is_some_and(|bm| relative_gap(bm, st.root_min_dual) <= 0.05);
        match policy {
            DiveStopPolicy::StopOnFirstIncAndTwoMisses => {
                if zero_yield >= 2 || (stop_on_first_inc && st.inc.min_obj().is_some()) {
                    break;
                }
            }
            DiveStopPolicy::StopAfterTwoTightIncMisses => {
                if cur_tight_inc && zero_yield >= 2 {
                    break;
                }
            }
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
        let improved = match policy {
            DiveStopPolicy::StopOnFirstIncAndTwoMisses => run_capped_lp_heur(
                env,
                st,
                iter,
                (Component::Diving, HeurPhase::RootPostCut, "root:diving"),
                (false, seed, None, rem_work),
                |ctx, solver, iters| try_diving_heuristic(ctx, solver, mode, dive_steps, iters),
            ),
            DiveStopPolicy::StopAfterTwoTightIncMisses => run_root_lp_heur(
                env,
                st,
                iter,
                (Component::Diving, HeurPhase::RootPostCut, "root:diving"),
                (false, seed, None, rem_work),
                |ctx, solver, iters| try_diving_heuristic(ctx, solver, mode, dive_steps, iters),
            ),
        };
        if improved {
            zero_yield = 0;
        } else if matches!(policy, DiveStopPolicy::StopOnFirstIncAndTwoMisses) || cur_tight_inc {
            zero_yield += 1;
        }
    }
}

fn run_root_diving_phase(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
    available: u64,
) {
    let has_tight_inc = st
        .inc
        .min_obj()
        .is_some_and(|bm| relative_gap(bm, st.root_min_dual) <= 0.05);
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

pub(super) fn run_root_feas_pump(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    work_cap: u64,
) {
    if st.inc.min_obj().is_some()
        || work_cap == 0
        || env.budget.is_stopped()
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        return;
    }
    let _work_guard = crate::work::WorkStopGuard::new(work_cap);
    run_root_lp_heur_named(
        env,
        st,
        iter,
        (
            Component::Diving,
            "feas_pump",
            HeurPhase::RootPostCut,
            "root:feas_pump",
        ),
        (false, env.config.seed.wrapping_add(919), None, work_cap),
        |ctx, solver, iters| try_feasibility_pump(ctx, solver, 40, iters),
    );
}

pub(super) fn run_root_rins_dive(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
    work_cap: u64,
) {
    if work_cap == 0 {
        return;
    }
    let Some(inc_sol) = st.inc.clone_orig_sol() else {
        return;
    };
    if env.budget.is_stopped()
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
        || st.root_bound_fathoms()
    {
        return;
    }
    let best_min_snap = st.inc.min_obj();
    let seed = env
        .config
        .seed
        .wrapping_add(99 + u64::from(restart_idx) * 29);
    let _work_guard = crate::work::WorkStopGuard::new(work_cap);
    run_root_lp_heur(
        env,
        st,
        iter,
        (
            Component::RinsDive,
            HeurPhase::RootPostCut,
            "root:rins_dive",
        ),
        (false, seed, best_min_snap, work_cap),
        |ctx, solver, iters| try_rins_dive(ctx, solver, &inc_sol, iters),
    );
}

/// Runs periodic node-level heuristics in serial B&B. Returns `true` if node is now pruned by bound.
pub(super) fn run_serial_node_heuristics(
    env: &crate::search::TreeEnv<'_>,
    st: &mut crate::search::TreeState<'_, '_>,
    node_id: NodeId,
    node_safe_min_dual: f64,
    lp_sol: &LpSolution,
) -> bool {
    crate::search::in_tree_heur::run_serial_node_heuristics(
        env,
        st,
        node_id,
        node_safe_min_dual,
        lp_sol,
    )
}

const BUDGETED_LOCAL_MIP_MIN_GAP: f64 = 0.05;
const BUDGETED_RINS_SECOND_PASS_MIN_GAP: f64 = 0.001;
const ROOT_RENS_MAX_NODES: u64 = 150;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RootHeurWorkBudget {
    pub(super) pre_cut_round: u64,
    pub(super) pre_cut_dive: u64,
    pub(super) post_cut_round: u64,
    pub(super) post_cut_dive: u64,
    pub(super) feas_jump: u64,
    pub(super) submip_call: u64,
    pub(super) feas_pump: u64,
    pub(super) polish: u64,
}

impl RootHeurWorkBudget {
    #[must_use]
    pub(super) fn new(root_lp_work: u64, restart_idx: u32, has_incumbent: bool) -> Self {
        let pre_cut_round = if root_lp_work > 8_000_000 {
            (root_lp_work / 2).clamp(4_000_000, 12_000_000)
        } else {
            root_lp_work.clamp(1_000_000, 4_000_000)
        };
        let pre_cut_dive = root_lp_work.clamp(1_000_000, 4_000_000);
        let post_cut_round = if root_lp_work > 8_000_000 {
            (root_lp_work / 2).clamp(4_000_000, 16_000_000)
        } else {
            root_lp_work.clamp(1_000_000, 4_000_000)
        };
        let post_cut_dive = match (restart_idx == 0, has_incumbent) {
            (true, true) => root_lp_work.saturating_mul(2).clamp(2_000_000, 8_000_000),
            (true, false) => root_lp_work.saturating_mul(3).clamp(4_000_000, 12_000_000),
            (false, _) => root_lp_work.clamp(1_500_000, 4_000_000),
        };
        let feas_jump = Self::feas_jump_work_cap(has_incumbent);
        let submip_call = if restart_idx == 0 {
            root_lp_work.saturating_mul(4).clamp(12_000_000, 80_000_000)
        } else {
            root_lp_work.saturating_mul(2).clamp(6_000_000, 40_000_000)
        };
        let feas_pump = root_lp_work.saturating_mul(3).clamp(5_000_000, 12_000_000);
        let polish = root_lp_work.saturating_mul(2).clamp(3_000_000, 8_000_000);
        Self {
            pre_cut_round,
            pre_cut_dive,
            post_cut_round,
            post_cut_dive,
            feas_jump,
            submip_call,
            feas_pump,
            polish,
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
        deadline.saturating_sub(crate::work::current())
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

fn run_capped_lp_heur<F>(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    comp_src: (Component, HeurPhase, &str),
    opts: (bool, u64, Option<f64>, u64),
    f: F,
) -> bool
where
    F: FnOnce(&HeurCtx<'_>, &mut crate::lp::DualSimplexSolver, &mut u64) -> Option<(f64, Vec<f64>)>,
{
    let (use_lean, seed, best_min_obj, work_cap) = opts;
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
        (use_lean, seed, best_min_obj, work_cap),
        f,
    )
}

pub(super) fn run_budgeted_pre_cut_heuristics(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
) {
    let caps = RootHeurWorkBudget::new(iter.root_lp_work, restart_idx, st.inc.min_obj().is_some());
    let best_min_snap = st.inc.min_obj();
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
            env.config.seed.wrapping_add(u64::from(restart_idx) * 31),
            best_min_snap,
            caps.pre_cut_round,
        ),
        |ctx, solver, iters| try_rounding_heuristic(ctx, solver, has_cont, true, iters),
    );

    if st.inc.min_obj().is_none() {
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
                env.config.seed.wrapping_add(11),
                None,
                caps.pre_cut_dive,
            ),
            |ctx, solver, iters| try_diving_heuristic(ctx, solver, DiveMode::CoeffLock, 200, iters),
        );
    }

    let cur_min_dual = iter.root_sol.safe_dual_bound.map_or_else(
        || to_min_obj(env.orig_problem.obj_sense, iter.root_sol.obj_value) - 1e-6,
        |orig_db| orig_db.to_min(env.orig_problem.obj_sense).value(),
    );
    if let Some(best_min) = st.inc.min_obj()
        && relative_gap(best_min, cur_min_dual) > ROOT_POLISH_MIN_GAP
    {
        run_root_2opt_swap_polish(
            env,
            st,
            iter,
            (restart_idx, HeurPhase::RootPreCut),
            20,
            caps.pre_cut_round,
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
    let inc_before_phase = st.inc.min_obj();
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
    if caps.post_cut_dive > 0 && !st.root_bound_fathoms() {
        run_budgeted_root_diving_phase(env, st, iter, restart_idx, caps);
    }

    if env.config.allow_submip && !st.root_bound_fathoms() {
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

fn run_budgeted_heavy_heuristics(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
    inc_before_phase: Option<f64>,
    caps: RootHeurWorkBudget,
) {
    if restart_idx == 0 {
        run_budgeted_feas_jump(env, st, iter);
        run_root_feas_pump(env, st, iter, caps.feas_pump);
        run_budgeted_rens(env, st, iter, caps.submip_call);
        run_root_local_mip_capped(env, st, iter, BUDGETED_LOCAL_MIP_MIN_GAP, caps.polish);
    }

    run_budgeted_incumbent_polish(env, st, iter, restart_idx, inc_before_phase, caps);
}

fn run_budgeted_feas_jump(env: &RootEnv<'_>, st: &mut RootState<'_, '_>, iter: &mut RootIterData) {
    let need_fj = !st.root_bound_fathoms()
        && st
            .inc
            .min_obj()
            .is_none_or(|best_min| (best_min - st.root_min_dual) > 0.05 * (1.0 + best_min.abs()));
    if !need_fj || env.budget.is_stopped() || env.budget.lp_iters_exceeded(st.metrics.lp_iters) {
        return;
    }
    let work_budget = RootHeurWorkBudget::feas_jump_work_cap(st.inc.min_obj().is_some());
    let best_min_snap = st.inc.min_obj();
    let hctx = root_heur_ctx(HeurPhase::RootPostCut, st, iter);
    let _work_guard = crate::work::WorkStopGuard::new(work_budget);
    run_recorded_heuristic(
        Component::FeasJump,
        env.config.toggles.is_enabled(Component::FeasJump),
        hctx,
        &mut st.metrics,
        |iters| {
            let input = FeasJumpInput::root(
                env.orig_problem,
                &st.reduced,
                &st.map,
                &iter.lean_lp,
                Some(&iter.root_sol.primal),
                FeasJumpConfig {
                    max_work_ops: work_budget,
                    budget: env.budget.sub_budget_with_work(f64::INFINITY, work_budget),
                    seed: env.config.seed.wrapping_add(733),
                    best_min_obj: best_min_snap,
                },
            );
            try_feasibility_jump_with_bounds(&input, Some(&mut iter.lean_solver), iters)
        },
        |sol| accept_root(env, &mut st.inc, st.trace, sol, "root:feas_jump"),
    );
}

fn run_budgeted_rens(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &RootIterData,
    call_cap: u64,
) {
    let need_rens = !st.root_bound_fathoms();
    if !need_rens
        || call_cap == 0
        || env.budget.is_stopped()
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        return;
    }
    let (max_nodes, mode) = RootHeurWorkBudget::rens_submip_params();
    run_root_submip(
        env,
        st,
        iter,
        Component::Rens,
        (max_nodes, env.config.seed.wrapping_add(503), mode),
        call_cap,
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
    run_root_rins_dive(env, st, iter, restart_idx, caps.polish);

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
        st.rins_fix_adapter.on_new_incumbent();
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
    if total == 0 || env.budget.is_stopped() || env.budget.lp_iters_exceeded(st.metrics.lp_iters) {
        return 0;
    }
    let deadline = start.saturating_add(total);
    let _stop = WorkStopGuard::new(total);
    let cont = iter.has_continuous;
    let before = st.inc.min_obj();
    {
        let cap = round.min(total);
        let _round_stop = WorkStopGuard::new(cap);
        run_root_lp_heur(
            env,
            st,
            iter,
            (Component::Rounding, HeurPhase::RootPostCut, "root:rounding"),
            (
                false,
                env.config.seed.wrapping_add(u64::from(restart) * 13),
                before,
                cap,
            ),
            |ctx, solver, iters| try_rounding_heuristic(ctx, solver, cont, true, iters),
        );
    }
    if stalled(iter.initial_incumbent, st.inc.verified_min_obj()) {
        run_root_rins_two_round(env, st, iter, restart, deadline);
    }
    if st.root_bound_fathoms() {
        return 0;
    }
    deadline.saturating_sub(current()).min(dive)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_scaling_and_caps_stay_strictly_bounded_for_small_mid_and_huge_root_lp() {
        let tiny_no_inc = RootHeurWorkBudget::new(0, 0, false);
        assert_eq!(tiny_no_inc.pre_cut_round, 1_000_000);
        assert_eq!(tiny_no_inc.pre_cut_dive, 1_000_000);
        assert_eq!(tiny_no_inc.post_cut_round, 1_000_000);
        assert_eq!(tiny_no_inc.post_cut_dive, 4_000_000);
        assert_eq!(tiny_no_inc.feas_jump, 2_500_000);
        assert_eq!(tiny_no_inc.submip_call, 12_000_000);
        assert_eq!(tiny_no_inc.feas_pump, 5_000_000);
        assert_eq!(tiny_no_inc.polish, 3_000_000);

        let tiny_with_inc = RootHeurWorkBudget::new(100, 0, true);
        assert_eq!(tiny_with_inc.post_cut_dive, 2_000_000);
        assert_eq!(tiny_with_inc.feas_jump, 1_000_000);
        assert_eq!(tiny_with_inc.submip_call, 12_000_000);
        assert_eq!(tiny_with_inc.feas_pump, 5_000_000);
        assert_eq!(tiny_with_inc.polish, 3_000_000);

        let mid_no_inc = RootHeurWorkBudget::new(3_000_000, 0, false);
        assert_eq!(mid_no_inc.pre_cut_round, 3_000_000);
        assert_eq!(mid_no_inc.pre_cut_dive, 3_000_000);
        assert_eq!(mid_no_inc.post_cut_round, 3_000_000);
        assert_eq!(mid_no_inc.post_cut_dive, 9_000_000);
        assert_eq!(mid_no_inc.submip_call, 12_000_000);
        assert_eq!(mid_no_inc.feas_pump, 9_000_000);
        assert_eq!(mid_no_inc.polish, 6_000_000);

        let mid_with_inc = RootHeurWorkBudget::new(4_000_000, 0, true);
        assert_eq!(mid_with_inc.post_cut_dive, 8_000_000);
        assert_eq!(mid_with_inc.submip_call, 16_000_000);
        assert_eq!(mid_with_inc.feas_pump, 12_000_000);
        assert_eq!(mid_with_inc.polish, 8_000_000);

        let huge_no_inc = RootHeurWorkBudget::new(u64::MAX, 0, false);
        assert_eq!(huge_no_inc.pre_cut_round, 12_000_000);
        assert_eq!(huge_no_inc.pre_cut_dive, 4_000_000);
        assert_eq!(huge_no_inc.post_cut_round, 16_000_000);
        assert_eq!(huge_no_inc.post_cut_dive, 12_000_000);
        assert_eq!(huge_no_inc.submip_call, 80_000_000);
        assert_eq!(huge_no_inc.feas_pump, 12_000_000);
        assert_eq!(huge_no_inc.polish, 8_000_000);

        let huge_with_inc = RootHeurWorkBudget::new(u64::MAX, 0, true);
        assert_eq!(huge_with_inc.post_cut_dive, 8_000_000);
        assert_eq!(huge_with_inc.submip_call, 80_000_000);

        let restart_tiny = RootHeurWorkBudget::new(0, 1, true);
        assert_eq!(restart_tiny.post_cut_dive, 1_500_000);
        assert_eq!(restart_tiny.submip_call, 6_000_000);
        assert_eq!(restart_tiny.feas_pump, 5_000_000);
        assert_eq!(restart_tiny.polish, 3_000_000);

        let restart_mid = RootHeurWorkBudget::new(3_500_000, 1, false);
        assert_eq!(restart_mid.post_cut_dive, 3_500_000);
        assert_eq!(restart_mid.submip_call, 7_000_000);

        let restart_huge = RootHeurWorkBudget::new(u64::MAX, 2, false);
        assert_eq!(restart_huge.post_cut_dive, 4_000_000);
        assert_eq!(restart_huge.submip_call, 40_000_000);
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
