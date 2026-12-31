use crate::budget::Budget;
use crate::cuts::apply::{prepare_root_cut_precomp, separate_and_apply_round};
use crate::cuts::manage::{
    AppliedRound, CutLoopState, PurgeParams, RoundDecision, RoundOutcome, compute_loop_cut_limits,
    extended_max_rounds, max_primal_diff, prepare_round_capacity, publish_reusable_lp,
    purge_pool_cuts_with_duals, record_accepted_families_dual_weighted, revert_appended_rows,
};
use crate::cuts::pool::{RootCutPrecomp, eval_min_obj};
use crate::cuts::shadow::ShadowCutPool;
use crate::cuts::{
    CutEnv, RootCutCache, RoundHeurHook, RoundHeurRequest, cut_dual_cutoff, cut_gap_closed,
    work_fraction,
};
use crate::lp::{Basis, DualSimplexSolver, LpConfig, LpProblem, LpSolution, LpStatus, ReusableLp};
use crate::profiler::{ComponentProfiler, ProfileComponent, ProfileMark};
use crate::search::root_dual_archive::RootDualArchive;
use crate::stats::{RootCutStopReason, SubsystemTelemetry};
use crate::toggles::Component;
use crate::trace_log::TraceLog;

pub(crate) struct CutLoopProfileCtx<'a, 'b, 'c> {
    pub(crate) lp_iters: &'a mut u64,
    pub(crate) telemetry: &'a mut SubsystemTelemetry,
    pub(crate) profiler: &'a mut ComponentProfiler,
    pub(crate) best_root_cut_obj: &'a mut f64,
    pub(crate) trace: Option<&'a mut TraceLog<'b>>,
    pub(crate) primal_orig: Option<f64>,
    pub(crate) shadow: Option<&'a mut ShadowCutPool>,
    pub(crate) final_lp: Option<&'a mut Option<ReusableLp>>,
    pub(crate) dual_archive: Option<&'a mut RootDualArchive>,
    pub(crate) model_generation: u64,
    pub(crate) cur_primal_bound: Option<crate::types::PrimalBound>,
    pub(crate) min_obj_offset: f64,
    pub(crate) use_cutoff_scope: bool,
    pub(crate) round_heur: Option<RoundHeurHook<'c>>,
}

pub(super) struct OptimalRoundCtx<'a> {
    pub(super) orig_num_rows: usize,
    pub(super) base_max_rounds: usize,
    pub(super) round: usize,
    pub(super) pool_enabled: bool,
    pub(super) cutoff_enabled: bool,
    pub(super) obj_sense: crate::problem::ObjSense,
    pub(super) cut_work_start: u64,
    pub(super) work_budget: Option<u64>,
    pub(super) is_int: &'a [bool],
}

pub(super) struct RoundTarget<'a> {
    pub(super) lp: &'a mut LpProblem,
    pub(super) basis: &'a mut Basis,
    pub(super) cache: &'a mut RootCutCache,
}

#[derive(Clone, Copy)]
pub(super) struct RoundCutLimits {
    pub(super) max_active: usize,
    pub(super) max_per_round: usize,
}

#[derive(Clone, Copy)]
struct RoundMeta {
    round: usize,
    base_max_rounds: usize,
    limits: RoundCutLimits,
    cut_work_start: u64,
}

#[derive(Debug, PartialEq, Eq)]
enum CutRoundFlow {
    Continue,
    Break(RootCutStopReason),
    ReturnEarly(RootCutStopReason),
}

pub(super) fn finish_optimal_round(
    ctx: &OptimalRoundCtx<'_>,
    lp_basis: (&mut LpProblem, &mut Basis),
    cache: &mut RootCutCache,
    state: &mut CutLoopState,
    solved: ReusableLp,
    applied: &AppliedRound,
    pctx: &mut CutLoopProfileCtx<'_, '_, '_>,
) -> Option<RootCutStopReason> {
    let (lp, basis) = lp_basis;
    let ReusableLp {
        solver: solver_opt,
        solution: mut sol,
    } = solved;
    let primal_move = max_primal_diff(&state.cur_primal, &sol.primal);
    let round_iters = sol.iters;
    basis.clone_from(&sol.basis);
    state.cur_primal.clone_from(&sol.primal);
    state.total_applied += applied.added;
    state.cut_families.extend_from_slice(&applied.row_families);
    let new_obj = eval_min_obj(lp, &state.cur_primal);
    let gain = if new_obj.is_finite() {
        (new_obj - state.best_obj).max(0.0)
    } else {
        0.0
    };
    if new_obj.is_finite() && new_obj > state.best_obj {
        state.best_obj = new_obj;
    }
    record_accepted_families_dual_weighted(pctx.telemetry, applied, &sol.row_duals, gain);
    if let Some(shadow) = pctx.shadow.as_deref_mut() {
        shadow.observe_root_vertex(lp, basis, &state.cur_primal, new_obj);
    }

    cache.pool.update_lp_activity(
        lp,
        basis,
        &sol.primal,
        &sol.row_duals,
        &cache.active,
        ctx.pool_enabled,
    );
    let sf = pctx
        .shadow
        .as_deref_mut()
        .map(|s| (s, &mut state.cut_families));
    let purge = purge_pool_cuts_with_duals(
        lp,
        basis,
        cache,
        PurgeParams {
            orig_num_rows: ctx.orig_num_rows,
            min_lp_age: cache.pool.policy().root_lp_age_limit,
            protect_degenerate: ctx.pool_enabled,
            retain_in_pool: ctx.pool_enabled,
        },
        sf,
        Some(&mut sol.row_duals),
    );
    let safe_dual = sol.safe_dual_bound;
    state.last_solved = if purge.dropped == 0 {
        Some(ReusableLp::new(solver_opt, sol))
    } else if purge.duals_compacted {
        sol.basis.clone_from(basis);
        Some(ReusableLp::new(None, sol))
    } else {
        None
    };

    if ctx.cutoff_enabled
        && pctx
            .cur_primal_bound
            .is_some_and(|pb| cut_gap_closed(pb, safe_dual, ctx.obj_sense, pctx.min_obj_offset))
    {
        return Some(RootCutStopReason::GapClosed);
    }
    if run_inter_round_heur(ctx, lp, &state.cur_primal, state.best_obj, pctx) {
        return Some(RootCutStopReason::GapClosed);
    }

    let work_frac = work_fraction(ctx.cut_work_start, ctx.work_budget);
    let decision = state.should_continue_after_optimal(
        RoundOutcome {
            new_obj,
            primal_move,
            round_iters,
            added: applied.added,
            mean_efficacy: applied.mean_efficacy,
        },
        ctx.is_int,
        work_frac,
    );
    match decision {
        RoundDecision::Stop(reason) => Some(reason),
        RoundDecision::Continue => {
            if ctx.round + 1 < ctx.base_max_rounds {
                None
            } else {
                Some(RootCutStopReason::MaxRounds)
            }
        }
        RoundDecision::ContinueProductive => None,
    }
}

fn run_inter_round_heur(
    ctx: &OptimalRoundCtx<'_>,
    lp: &LpProblem,
    cur_primal: &[f64],
    best_obj: f64,
    pctx: &mut CutLoopProfileCtx<'_, '_, '_>,
) -> bool {
    let Some(cb) = pctx.round_heur.as_deref_mut() else {
        return false;
    };
    let mut req = RoundHeurRequest {
        round: ctx.round,
        primal: cur_primal,
        cur_min_dual: best_obj,
        cut_work_so_far: crate::work::current().saturating_sub(ctx.cut_work_start),
        lp_iters: pctx.lp_iters,
        telemetry: pctx.telemetry,
        profiler: pctx.profiler,
        trace: pctx.trace.as_deref_mut(),
    };
    let fb = cb(&mut req);
    pctx.cur_primal_bound = fb.primal_bound;
    if let Some(inc_min) = fb
        .primal_bound
        .and_then(crate::types::PrimalBound::verified_min_obj)
    {
        pctx.primal_orig = Some(lp.to_orig_obj(inc_min));
    }
    fb.gap_closed && ctx.cutoff_enabled
}

fn emit_cut_round_heartbeat(
    env: &CutEnv<'_>,
    lp: &LpProblem,
    best_obj: f64,
    pctx: &mut CutLoopProfileCtx<'_, '_, '_>,
) {
    if let Some(trace) = pctx.trace.as_deref_mut() {
        let dual_orig = best_obj.is_finite().then(|| lp.to_orig_obj(best_obj));
        trace.maybe_heartbeat(
            env.cut_cfg.budget.elapsed_secs(),
            1,
            *pctx.lp_iters,
            crate::work::current(),
            pctx.primal_orig,
            dual_orig,
        );
    }
}

fn solve_cut_round_lp(
    env: &CutEnv<'_>,
    lp: &LpProblem,
    basis: &Basis,
    round: usize,
    max_lp_iters: u64,
    round_budget: &Budget,
    pctx: &mut CutLoopProfileCtx<'_, '_, '_>,
) -> (DualSimplexSolver, LpSolution) {
    let dual_obj_cutoff = if env
        .cut_cfg
        .toggles
        .is_enabled(Component::CutIncumbentCutoff)
    {
        cut_dual_cutoff(pctx.cur_primal_bound)
    } else {
        None
    };
    let lp_cfg = LpConfig {
        max_iters: max_lp_iters,
        time_limit_s: round_budget.lp_time_limit_s(f64::INFINITY),
        seed: env.cut_cfg.seed.wrapping_add(round as u64),
        dual_obj_cutoff,
        ..LpConfig::default()
    };
    let work_guard = round_budget
        .work_limit()
        .map(|lim| crate::work::WorkStopGuard::new(lim.saturating_sub(crate::work::current())));
    let lp_mark = ProfileMark::start();
    let mut solver = DualSimplexSolver::new(lp, lp_cfg.use_scaling);
    let sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, Some(basis), &lp_cfg);
    drop(work_guard);
    pctx.profiler
        .record_lp_split(ProfileComponent::CutLpResolve, lp_mark, &sol.telemetry);
    *pctx.lp_iters += sol.iters;
    pctx.telemetry.lp.merge(&solver.take_telemetry());
    (solver, sol)
}

fn handle_cut_round_outcome(
    env: &CutEnv<'_>,
    opt_ctx: &OptimalRoundCtx<'_>,
    target: &mut RoundTarget<'_>,
    state: &mut CutLoopState,
    round_res: (DualSimplexSolver, LpSolution, &AppliedRound),
    rollback_meta: (usize, bool),
    pctx: &mut CutLoopProfileCtx<'_, '_, '_>,
) -> CutRoundFlow {
    let (solver, sol, applied) = round_res;
    match sol.status {
        LpStatus::Optimal => {
            if let Some(archive) = pctx.dual_archive.as_deref_mut() {
                archive.try_record(pctx.model_generation, env.reduced, target.lp, &sol);
            }
            let stop_reason = finish_optimal_round(
                opt_ctx,
                (target.lp, target.basis),
                target.cache,
                state,
                ReusableLp::new(Some(solver), sol),
                applied,
                pctx,
            );
            emit_cut_round_heartbeat(env, target.lp, state.best_obj, pctx);
            match stop_reason {
                None => CutRoundFlow::Continue,
                Some(r) => CutRoundFlow::Break(r),
            }
        }
        LpStatus::Infeasible => {
            state.total_applied += applied.added;
            state.cut_families.extend_from_slice(&applied.row_families);
            record_accepted_families_dual_weighted(pctx.telemetry, applied, &sol.row_duals, 0.0);
            *pctx.best_root_cut_obj = (*pctx.best_root_cut_obj).max(state.best_obj);
            state.last_solved = Some(ReusableLp::new(Some(solver), sol));
            CutRoundFlow::ReturnEarly(RootCutStopReason::Infeasible)
        }
        LpStatus::DualCutoff => {
            let certified = pctx.cur_primal_bound.is_some_and(|pb| {
                cut_gap_closed(
                    pb,
                    sol.safe_dual_bound,
                    opt_ctx.obj_sense,
                    pctx.min_obj_offset,
                )
            });
            state.total_applied += applied.added;
            state.cut_families.extend_from_slice(&applied.row_families);
            record_accepted_families_dual_weighted(pctx.telemetry, applied, &sol.row_duals, 0.0);
            *pctx.best_root_cut_obj = (*pctx.best_root_cut_obj).max(state.best_obj);
            if certified {
                state.last_solved = Some(ReusableLp::new(Some(solver), sol));
                CutRoundFlow::ReturnEarly(RootCutStopReason::GapClosed)
            } else {
                state.last_solved = None;
                CutRoundFlow::Break(RootCutStopReason::DualCutoffUncertified)
            }
        }
        status @ (LpStatus::TimeLimit
        | LpStatus::IterationLimit
        | LpStatus::Unbounded
        | LpStatus::NumericalError) => {
            revert_appended_rows(target.lp, target.basis, rollback_meta.0, rollback_meta.1);
            for id in target.cache.active.truncate_to_lp_rows(rollback_meta.0) {
                target.cache.pool.retire_from_lp(id, opt_ctx.pool_enabled);
            }
            let keep = rollback_meta.0.saturating_sub(opt_ctx.orig_num_rows);
            state.cut_families.truncate(keep);
            let reason = if matches!(status, LpStatus::TimeLimit | LpStatus::IterationLimit) {
                RootCutStopReason::Budget
            } else {
                RootCutStopReason::LpRollback
            };
            CutRoundFlow::Break(reason)
        }
    }
}

fn purge_before_extended_round(
    target: &mut RoundTarget<'_>,
    state: &mut CutLoopState,
    orig_num_rows: usize,
    pool_enabled: bool,
    pctx: &mut CutLoopProfileCtx<'_, '_, '_>,
) {
    let sf = pctx
        .shadow
        .as_deref_mut()
        .map(|s| (s, &mut state.cut_families));
    let dropped = purge_pool_cuts_with_duals(
        target.lp,
        target.basis,
        target.cache,
        PurgeParams {
            orig_num_rows,
            min_lp_age: 0,
            protect_degenerate: false,
            retain_in_pool: pool_enabled,
        },
        sf,
        None,
    )
    .dropped;
    if dropped > 0 {
        state.last_solved = None;
    }
}

fn run_single_cut_round(
    env: &CutEnv<'_>,
    pre: &mut RootCutPrecomp,
    target: &mut RoundTarget<'_>,
    state: &mut CutLoopState,
    meta: RoundMeta,
    round_budget: &Budget,
    pctx: &mut CutLoopProfileCtx<'_, '_, '_>,
) -> CutRoundFlow {
    let orig_num_rows = pre.orig_num_rows;
    let pool_enabled = env.cut_cfg.toggles.is_enabled(Component::CutPool);
    if round_budget.is_time_exceeded() || round_budget.lp_iters_exceeded(*pctx.lp_iters) {
        return CutRoundFlow::Break(RootCutStopReason::Budget);
    }
    if meta.round >= meta.base_max_rounds {
        purge_before_extended_round(target, state, orig_num_rows, pool_enabled, pctx);
    }
    let max_lp_iters = round_budget.remaining_lp_iters(*pctx.lp_iters, 15_000) as u64;
    let sf = pctx
        .shadow
        .as_deref_mut()
        .map(|s| (s, &mut state.cut_families));
    let cap = prepare_round_capacity(
        target.lp,
        target.basis,
        target.cache,
        orig_num_rows,
        pool_enabled,
        sf,
        (meta.limits.max_active, meta.limits.max_per_round),
    );
    if cap.rows_dropped > 0 {
        state.last_solved = None;
    }
    if max_lp_iters == 0 {
        return CutRoundFlow::Break(RootCutStopReason::Budget);
    }
    if !cap.has_capacity {
        return CutRoundFlow::Break(RootCutStopReason::Capacity);
    }

    let rollback = (target.lp.num_rows, target.lp.trivially_infeasible);
    let work_frac = work_fraction(meta.cut_work_start, env.cut_cfg.work_budget);
    let sep_mark = ProfileMark::start();
    let applied = separate_and_apply_round(
        env,
        pre,
        target,
        &state.cur_primal,
        meta.limits,
        work_frac,
        pctx,
    );
    pctx.profiler
        .record(ProfileComponent::CutSeparation, sep_mark);
    if applied.added == 0 {
        return CutRoundFlow::Break(RootCutStopReason::NoCuts);
    }
    pctx.telemetry.search.root_cut_rounds = pctx.telemetry.search.root_cut_rounds.saturating_add(1);

    let (solver, sol) = solve_cut_round_lp(
        env,
        target.lp,
        target.basis,
        meta.round,
        max_lp_iters,
        round_budget,
        pctx,
    );
    let opt_ctx = OptimalRoundCtx {
        orig_num_rows,
        base_max_rounds: meta.base_max_rounds,
        round: meta.round,
        pool_enabled,
        cutoff_enabled: env
            .cut_cfg
            .toggles
            .is_enabled(Component::CutIncumbentCutoff),
        obj_sense: env.reduced.obj_sense,
        cut_work_start: meta.cut_work_start,
        work_budget: env.cut_cfg.work_budget,
        is_int: &pre.is_int,
    };
    handle_cut_round_outcome(
        env,
        &opt_ctx,
        target,
        state,
        (solver, sol, &applied),
        rollback,
        pctx,
    )
}

fn finish_root_cut_cleanup(
    target: &mut RoundTarget<'_>,
    state: &mut CutLoopState,
    orig_num_rows: usize,
    pool_enabled: bool,
    pctx: &mut CutLoopProfileCtx<'_, '_, '_>,
) {
    if target.lp.num_rows <= orig_num_rows {
        return;
    }
    let sf = pctx
        .shadow
        .as_deref_mut()
        .map(|s| (s, &mut state.cut_families));
    let duals_opt = state
        .last_solved
        .as_mut()
        .filter(|r| r.solution.status == LpStatus::Optimal)
        .map(|r| &mut r.solution.row_duals);
    let purge = purge_pool_cuts_with_duals(
        target.lp,
        target.basis,
        target.cache,
        PurgeParams {
            orig_num_rows,
            min_lp_age: 0,
            protect_degenerate: false,
            retain_in_pool: pool_enabled,
        },
        sf,
        duals_opt,
    );
    if purge.dropped > 0 {
        if purge.duals_compacted
            && let Some(r) = state.last_solved.as_mut()
        {
            r.solver = None;
            r.solution.basis.clone_from(target.basis);
        } else {
            state.last_solved = None;
        }
    }
}

fn finalize_root_cut_loop(
    pre: RootCutPrecomp,
    target: &mut RoundTarget<'_>,
    state: &mut CutLoopState,
    orig_num_rows: usize,
    pool_enabled: bool,
    returned_early: bool,
    pctx: &mut CutLoopProfileCtx<'_, '_, '_>,
) -> usize {
    if !returned_early {
        *pctx.best_root_cut_obj = (*pctx.best_root_cut_obj).max(state.best_obj);
        finish_root_cut_cleanup(target, state, orig_num_rows, pool_enabled, pctx);
    }
    target.cache.store_precomp(pctx.model_generation, pre);
    pctx.telemetry.cut_pool = target.cache.pool.stats();
    publish_reusable_lp(
        target.lp,
        state.last_solved.take(),
        pctx.final_lp.as_deref_mut(),
    );
    state.total_applied
}

pub(crate) fn run_root_cut_loop_profiled(
    env: &CutEnv<'_>,
    lp: &mut LpProblem,
    basis: &mut Basis,
    cache: &mut RootCutCache,
    initial_primal: &[f64],
    pctx: &mut CutLoopProfileCtx<'_, '_, '_>,
) -> usize {
    let orig_num_rows = lp
        .orig_row_map
        .iter()
        .position(Option::is_none)
        .unwrap_or(lp.num_rows);
    if lp.num_cols == 0 || orig_num_rows == 0 {
        return 0;
    }
    let pool_enabled = env.cut_cfg.toggles.is_enabled(Component::CutPool);
    let mut target = RoundTarget { lp, basis, cache };
    let Some(mut pre) =
        prepare_root_cut_precomp(env, &mut target, orig_num_rows, pool_enabled, pctx)
    else {
        return 0;
    };

    let base_max_rounds = env.cut_cfg.max_rounds;
    let ext_max_rounds = extended_max_rounds(base_max_rounds);
    let (eff_max_active, eff_max_per_round, max_stall_cuts) = compute_loop_cut_limits(
        env.cut_cfg,
        orig_num_rows,
        pre.obj_norm,
        eval_min_obj(target.lp, initial_primal),
    );
    let mut state = CutLoopState::with_tailoff(
        target.lp,
        initial_primal,
        &pre.is_int,
        orig_num_rows,
        *pctx.best_root_cut_obj,
        (
            env.cut_cfg.tailoff_window,
            env.cut_cfg.tailoff_min_frac,
            max_stall_cuts,
        ),
    );
    let cut_work_start = crate::work::current();
    let round_budget = env.cut_cfg.work_budget.map_or(env.cut_cfg.budget, |w| {
        env.cut_cfg.budget.sub_budget_with_work(f64::INFINITY, w)
    });
    let mut limits = RoundCutLimits {
        max_active: eff_max_active,
        max_per_round: eff_max_per_round,
    };
    let mut stop_reason = RootCutStopReason::MaxRounds;
    let mut returned_early = false;
    for round in 0..ext_max_rounds {
        let lp_iters_before = *pctx.lp_iters;
        let meta = RoundMeta {
            round,
            base_max_rounds,
            limits,
            cut_work_start,
        };
        let flow = run_single_cut_round(
            env,
            &mut pre,
            &mut target,
            &mut state,
            meta,
            &round_budget,
            pctx,
        );
        let round_lp_iters = pctx.lp_iters.saturating_sub(lp_iters_before);
        if round_lp_iters > 2_500 && limits.max_per_round > 24 {
            limits.max_per_round = (limits.max_per_round / 2).max(24);
        }
        match flow {
            CutRoundFlow::Continue => {}
            CutRoundFlow::Break(r) => {
                stop_reason = r;
                break;
            }
            CutRoundFlow::ReturnEarly(r) => {
                stop_reason = r;
                returned_early = true;
                break;
            }
        }
    }
    pctx.telemetry.search.root_cut_stop_reason = Some(stop_reason);
    finalize_root_cut_loop(
        pre,
        &mut target,
        &mut state,
        orig_num_rows,
        pool_enabled,
        returned_early,
        pctx,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuts::{CutConfig, CutLocation, CutScope};
    use crate::index::ColIdx;
    use crate::lp::solve_lp;
    use crate::presolve::PresolveMap;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    fn fixed_charge_fixture() -> (MipProblem, PresolveMap) {
        let prob = MipProblem::new(
            "budget_stop_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "z0".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 10.0,
                },
                Variable {
                    name: "z1".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 10.0,
                },
                Variable {
                    name: "z2".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 10.0,
                },
                Variable {
                    name: "y0".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 4.0,
                    obj: 1.0,
                },
                Variable {
                    name: "y1".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 4.0,
                    obj: 1.0,
                },
                Variable {
                    name: "y2".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 4.0,
                    obj: 1.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "demand".into(),
                    sense: RowSense::Ge,
                    lhs: 5.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(3), ColIdx(4), ColIdx(5)],
                    vals: vec![1.0, 1.0, 1.0],
                },
                ConstraintRow {
                    name: "vub0".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(3), ColIdx(0)],
                    vals: vec![1.0, -4.0],
                },
                ConstraintRow {
                    name: "vub1".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(4), ColIdx(1)],
                    vals: vec![1.0, -4.0],
                },
                ConstraintRow {
                    name: "vub2".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(5), ColIdx(2)],
                    vals: vec![1.0, -4.0],
                },
            ],
        );
        let map = PresolveMap {
            orig_num_vars: prob.num_vars(),
            reduced_to_orig: (0..prob.num_vars()).collect(),
            fixed_values: vec![None; prob.num_vars()],
            postsolve_ops: Vec::new(),
        };
        (prob, map)
    }

    fn assert_interrupted_status_outcome(status: LpStatus, expected_reason: RootCutStopReason) {
        let (prob, map) = fixed_charge_fixture();
        let mut lp = LpProblem::from_mip(&prob, None, None);
        let base_sol = solve_lp(&lp, &LpConfig::default());
        assert_eq!(base_sol.status, LpStatus::Optimal);
        let orig_rows = lp.num_rows;
        let orig_infeas = lp.trivially_infeasible;

        let mut basis = base_sol.basis.clone();
        let mut cache = RootCutCache::default();
        cache.ensure_generation(0, orig_rows);

        lp.add_row(&[0, 1, 2], &[-1.0, -1.0, -1.0], f64::NEG_INFINITY, -2.0);
        basis.extend_for_new_rows(lp.num_cols, 1);
        let cut_id = cache
            .pool
            .insert_lp_row(&lp, orig_rows, "cmir", CutScope::Global, true);
        assert!(cut_id.is_some());
        let Some(cut_id) = cut_id else {
            return;
        };
        cache.active.push(cut_id);

        let is_int = vec![true, true, true, false, false, false];
        let mut state =
            CutLoopState::new(&lp, &base_sol.primal, &is_int, orig_rows, f64::NEG_INFINITY);
        let cfg = CutConfig {
            budget: Budget::deterministic(None, Some(10)),
            ..CutConfig::default()
        };
        let env = CutEnv {
            reduced: &prob,
            map: &map,
            debug_sol: None,
            cut_cfg: &cfg,
        };
        let opt_ctx = OptimalRoundCtx {
            orig_num_rows: orig_rows,
            base_max_rounds: cfg.max_rounds,
            round: 0,
            pool_enabled: true,
            cutoff_enabled: false,
            obj_sense: prob.obj_sense,
            cut_work_start: 0,
            work_budget: cfg.work_budget,
            is_int: &is_int,
        };
        let solver = DualSimplexSolver::new(&lp, true);
        let mut interrupted_sol = base_sol;
        interrupted_sol.status = status;
        let applied = AppliedRound {
            added: 1,
            first_new_row: orig_rows,
            mean_efficacy: 0.5,
            row_efficacies: vec![0.5],
            families: vec![("cmir", 1)],
            row_families: vec!["cmir"],
        };
        let mut lp_iters = 0u64;
        let mut telemetry = SubsystemTelemetry::default();
        let mut profiler = ComponentProfiler::default();
        let mut best_root_cut_obj = f64::NEG_INFINITY;
        let mut pctx = CutLoopProfileCtx {
            lp_iters: &mut lp_iters,
            telemetry: &mut telemetry,
            profiler: &mut profiler,
            best_root_cut_obj: &mut best_root_cut_obj,
            trace: None,
            primal_orig: None,
            shadow: None,
            final_lp: None,
            dual_archive: None,
            model_generation: 0,
            cur_primal_bound: None,
            min_obj_offset: 0.0,
            use_cutoff_scope: false,
            round_heur: None,
        };
        let mut target = RoundTarget {
            lp: &mut lp,
            basis: &mut basis,
            cache: &mut cache,
        };
        let flow = handle_cut_round_outcome(
            &env,
            &opt_ctx,
            &mut target,
            &mut state,
            (solver, interrupted_sol, &applied),
            (orig_rows, orig_infeas),
            &mut pctx,
        );
        assert_eq!(flow, CutRoundFlow::Break(expected_reason));
        assert_eq!(lp.num_rows, orig_rows);
        assert_eq!(basis.basic_vars.len(), orig_rows);
        assert_eq!(basis.var_status.len(), lp.num_cols + orig_rows);
        assert_eq!(cache.active.row_cuts, []);
        assert_eq!(state.cut_families, Vec::<&str>::new());
        assert!(matches!(
            cache.pool.get(cut_id).map(|c| c.location),
            Some(CutLocation::Pooled { .. })
        ));
    }

    #[test]
    fn lp_budget_limits_revert_rows_and_report_budget_while_errors_report_lp_rollback() {
        assert_interrupted_status_outcome(LpStatus::IterationLimit, RootCutStopReason::Budget);
        assert_interrupted_status_outcome(LpStatus::TimeLimit, RootCutStopReason::Budget);
        assert_interrupted_status_outcome(LpStatus::NumericalError, RootCutStopReason::LpRollback);
        assert_interrupted_status_outcome(LpStatus::Unbounded, RootCutStopReason::LpRollback);
    }

    #[test]
    fn root_cut_loop_iteration_limit_reverts_rows_and_records_budget_stop_reason() {
        let (prob, map) = fixed_charge_fixture();
        let mut lp = LpProblem::from_mip(&prob, None, None);
        let sol0 = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol0.status, LpStatus::Optimal);
        let orig_rows = lp.num_rows;

        let mut basis = sol0.basis;
        let mut cache = RootCutCache::default();
        let mut lp_iters = 0u64;
        let mut telemetry = SubsystemTelemetry::default();
        let mut profiler = ComponentProfiler::default();
        let mut best_root_cut_obj = f64::NEG_INFINITY;
        let cfg = CutConfig {
            budget: Budget::deterministic(None, Some(1)),
            ..CutConfig::default()
        };
        let env = CutEnv {
            reduced: &prob,
            map: &map,
            debug_sol: None,
            cut_cfg: &cfg,
        };
        let mut pctx = CutLoopProfileCtx {
            lp_iters: &mut lp_iters,
            telemetry: &mut telemetry,
            profiler: &mut profiler,
            best_root_cut_obj: &mut best_root_cut_obj,
            trace: None,
            primal_orig: None,
            shadow: None,
            final_lp: None,
            dual_archive: None,
            model_generation: 0,
            cur_primal_bound: None,
            min_obj_offset: 0.0,
            use_cutoff_scope: false,
            round_heur: None,
        };
        let added = run_root_cut_loop_profiled(
            &env,
            &mut lp,
            &mut basis,
            &mut cache,
            &sol0.primal,
            &mut pctx,
        );
        assert_eq!(added, 0);
        assert_eq!(lp.num_rows, orig_rows);
        assert_eq!(cache.active.row_cuts, []);
        assert_eq!(telemetry.search.root_cut_rounds, 1);
        assert_eq!(
            telemetry.search.root_cut_stop_reason,
            Some(RootCutStopReason::Budget)
        );
    }

    #[test]
    fn root_cut_loop_is_invariant_to_wall_clock_time_limit_and_clock_scale() {
        let (prob, map) = fixed_charge_fixture();
        let base_lp = LpProblem::from_mip(&prob, None, None);
        let sol0 = solve_lp(&base_lp, &LpConfig::default());
        assert_eq!(sol0.status, LpStatus::Optimal);

        let run_with_budget = |budget: Budget| {
            let _session = crate::work::WorkSession::new(None);
            let mut lp = base_lp.clone();
            let mut basis = sol0.basis.clone();
            let mut cache = RootCutCache::default();
            let mut lp_iters = 0u64;
            let mut telemetry = SubsystemTelemetry::default();
            let mut profiler = ComponentProfiler::default();
            let mut best_root_cut_obj = f64::NEG_INFINITY;
            let cfg = CutConfig {
                max_rounds: 16,
                work_budget: Some(500_000),
                budget,
                ..CutConfig::default()
            };
            let env = CutEnv {
                reduced: &prob,
                map: &map,
                debug_sol: None,
                cut_cfg: &cfg,
            };
            let mut pctx = CutLoopProfileCtx {
                lp_iters: &mut lp_iters,
                telemetry: &mut telemetry,
                profiler: &mut profiler,
                best_root_cut_obj: &mut best_root_cut_obj,
                trace: None,
                primal_orig: None,
                shadow: None,
                final_lp: None,
                dual_archive: None,
                model_generation: 0,
                cur_primal_bound: None,
                min_obj_offset: 0.0,
                use_cutoff_scope: false,
                round_heur: None,
            };
            let applied = run_root_cut_loop_profiled(
                &env,
                &mut lp,
                &mut basis,
                &mut cache,
                &sol0.primal,
                &mut pctx,
            );
            (
                applied,
                telemetry.search.root_cut_rounds,
                telemetry.search.root_cut_stop_reason,
                lp_iters,
                best_root_cut_obj.to_bits(),
                lp.row_rhs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            )
        };

        let r_10s = run_with_budget(Budget::wall_clock(10.0));
        let r_300s = run_with_budget(Budget::wall_clock(300.0));
        let r_scaled = run_with_budget(Budget::wall_clock(300.0).with_clock_scale(50.0));

        assert!(r_10s.0 > 0, "expected cuts to be applied");
        assert!(r_10s.1 >= 1, "expected at least one cut round");
        assert!(
            f64::from_bits(r_10s.4) > sol0.obj_value + 1e-6,
            "expected cuts to improve root dual bound"
        );
        assert_eq!(r_10s, r_300s, "10s vs 300s wall-clock cut loop diverged");
        assert_eq!(r_10s, r_scaled, "1x vs 50x clock-scaled cut loop diverged");
    }

    #[test]
    fn stall_work_fraction_triggers_stall_work_frac_deterministically() {
        use crate::cuts::root_cut_work_budget;

        assert_eq!(root_cut_work_budget(0, 0), 64_000_000);
        assert_eq!(root_cut_work_budget(7_000_000, 10_000), 112_000_000);
        assert_eq!(root_cut_work_budget(1_000_000, 150_000), 150_000_000);
        assert_eq!(root_cut_work_budget(50_000_000, 500_000), 200_000_000);

        let _session = crate::work::WorkSession::new(None);
        assert_eq!(work_fraction(0, None).to_bits(), 0.0_f64.to_bits());
        assert_eq!(work_fraction(0, Some(0)).to_bits(), 1.0_f64.to_bits());
        crate::work::add(650);
        assert!((work_fraction(0, Some(1_000)) - 0.65).abs() < 1e-12);
        crate::work::add(1_000);
        assert_eq!(work_fraction(0, Some(1_000)).to_bits(), 1.0_f64.to_bits());

        let (prob, _) = fixed_charge_fixture();
        let mut lp = LpProblem::from_mip(&prob, None, None);
        let sol0 = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol0.status, LpStatus::Optimal);
        let is_int = vec![true, true, true, false, false, false];
        let mut st = CutLoopState::new(&lp, &sol0.primal, &is_int, lp.num_rows, f64::NEG_INFINITY);
        let stall_out = RoundOutcome {
            new_obj: st.prev_obj,
            primal_move: 0.1,
            round_iters: 10,
            added: 2,
            mean_efficacy: 0.05,
        };
        assert_eq!(
            st.should_continue_after_optimal(stall_out, &is_int, 0.65),
            RoundDecision::Continue
        );
        assert_eq!(
            st.should_continue_after_optimal(stall_out, &is_int, 0.651),
            RoundDecision::Stop(RootCutStopReason::StallWorkFrac)
        );

        let _session2 = crate::work::WorkSession::new(None);
        let mut basis = sol0.basis.clone();
        let mut cache = RootCutCache::default();
        let mut st2 = CutLoopState::new(&lp, &sol0.primal, &is_int, lp.num_rows, f64::NEG_INFINITY);
        let applied = AppliedRound {
            added: 0,
            first_new_row: lp.num_rows,
            mean_efficacy: 0.05,
            row_efficacies: Vec::new(),
            families: Vec::new(),
            row_families: Vec::new(),
        };
        let mut lp_iters = 0u64;
        let mut telemetry = SubsystemTelemetry::default();
        let mut profiler = ComponentProfiler::default();
        let mut best_root_cut_obj = f64::NEG_INFINITY;
        let mut pctx = CutLoopProfileCtx {
            lp_iters: &mut lp_iters,
            telemetry: &mut telemetry,
            profiler: &mut profiler,
            best_root_cut_obj: &mut best_root_cut_obj,
            trace: None,
            primal_orig: None,
            shadow: None,
            final_lp: None,
            dual_archive: None,
            model_generation: 0,
            cur_primal_bound: None,
            min_obj_offset: 0.0,
            use_cutoff_scope: false,
            round_heur: None,
        };
        let opt_ctx = OptimalRoundCtx {
            orig_num_rows: lp.num_rows,
            base_max_rounds: 16,
            round: 0,
            pool_enabled: true,
            cutoff_enabled: false,
            obj_sense: prob.obj_sense,
            cut_work_start: 0,
            work_budget: Some(1_000),
            is_int: &is_int,
        };
        crate::work::add(650);
        let r1 = finish_optimal_round(
            &opt_ctx,
            (&mut lp, &mut basis),
            &mut cache,
            &mut st2,
            ReusableLp::new(None, sol0.clone()),
            &applied,
            &mut pctx,
        );
        assert_eq!(r1, None);
        crate::work::add(1);
        let r2 = finish_optimal_round(
            &opt_ctx,
            (&mut lp, &mut basis),
            &mut cache,
            &mut st2,
            ReusableLp::new(None, sol0),
            &applied,
            &mut pctx,
        );
        assert_eq!(r2, Some(RootCutStopReason::StallWorkFrac));
    }
}
