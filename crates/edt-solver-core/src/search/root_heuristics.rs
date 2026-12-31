//! Root-node and periodic B&B node primal heuristic orchestration.

use super::root_dispatch::dispatch;
use crate::index::NodeId;
use crate::lp::LpSolution;
use crate::search::diving::{DIVE_MODE_COEFF_LOCK, try_diving_heuristic, try_rins_dive};
use crate::search::heuristics::{HeurCtx, try_rounding_heuristic};
use crate::search::in_tree_heur::try_feasibility_pump;
use crate::search::root::{RootEnv, RootIterData, RootState};
use crate::search::root_local_mip::run_root_2opt_swap_polish;
use crate::search::submip::relative_gap;
use crate::search::telemetry::{HeurRecordCtx, run_recorded_named_heuristic};
use crate::search::types::{IncumbentTracker, to_min_obj};
use crate::stats::HeurPhase;
use crate::toggles::Component;
use crate::trace_log::TraceLog;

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
        crate::search::root_heur_budget::run_budgeted_pre_cut_heuristics(
            env,
            st,
            iter,
            restart_idx,
        );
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
    for (mode, steps, seed_off) in [(0u8, 200usize, 0u64), (DIVE_MODE_COEFF_LOCK, 260, 11)] {
        if let Some(best_min) = st.inc.min_obj() {
            if relative_gap(best_min, cur_min_dual) <= 0.05 {
                break;
            }
            if mode == 0 {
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
        crate::search::root_heur_budget::run_budgeted_root_heuristics_phase(
            env,
            st,
            iter,
            restart_idx,
        );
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
    let modes: &[u8] = match (restart_idx == 0, has_tight_inc) {
        (true, true) => &[0, 2, 1],
        (true, false) => &[DIVE_MODE_COEFF_LOCK, 0, 1, 2, 3],
        (false, true) => &[0, 2],
        (false, false) => &[DIVE_MODE_COEFF_LOCK, 0],
    };
    let phase_work_deadline = crate::work::current().saturating_add(available);
    let mut zero_yield_post_inc_dives = 0u8;
    for &mode in modes {
        let rem_work = phase_work_deadline.saturating_sub(crate::work::current());
        if rem_work == 0
            || env.budget.is_stopped()
            || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
        {
            break;
        }
        let cur_tight_inc = st
            .inc
            .min_obj()
            .is_some_and(|bm| relative_gap(bm, st.root_min_dual) <= 0.05);
        if cur_tight_inc && zero_yield_post_inc_dives >= 2 {
            break;
        }
        if st.root_bound_fathoms() {
            break;
        }
        let dive_steps = if mode == DIVE_MODE_COEFF_LOCK && !cur_tight_inc {
            320
        } else {
            160
        };
        let seed = env
            .config
            .seed
            .wrapping_add(u64::from(mode) + u64::from(restart_idx) * 17);
        let improved = run_root_lp_heur(
            env,
            st,
            iter,
            (Component::Diving, HeurPhase::RootPostCut, "root:diving"),
            (false, seed, None, rem_work),
            |ctx, solver, iters| try_diving_heuristic(ctx, solver, mode, dive_steps, iters),
        );
        if improved {
            zero_yield_post_inc_dives = 0;
        } else if cur_tight_inc {
            zero_yield_post_inc_dives += 1;
        }
    }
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
