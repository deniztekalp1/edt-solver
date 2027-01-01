use crate::budget::Budget;
use crate::budget::Timer;
use crate::cuts::clique::{CliqueGraph, separate_clique_cuts};
use crate::cuts::cmir::separate_cmir_cuts;
use crate::cuts::cover::separate_knapsack_cover_cuts;
use crate::cuts::dual_archive::RootDualArchive;
use crate::cuts::flow_cover::separate_flow_cover_cuts;
use crate::cuts::gmi::separate_gmi_cuts;
use crate::cuts::implied_bound::{ImpliedBoundTable, separate_implied_bound_cuts};
use crate::cuts::manage::clique_cap_reached;
use crate::cuts::manage::{
    AppliedRound, CutLoopState, PurgeParams, RoundDecision, RoundOutcome, compute_loop_cut_limits,
    extended_max_rounds, max_primal_diff, prepare_round_capacity, publish_reusable_lp,
    purge_pool_cuts_with_duals, record_accepted_families_dual_weighted, revert_appended_rows,
};
use crate::cuts::manage::{prepare_root_cut_precomp, separate_and_apply_round};
use crate::cuts::mcf::{McfGraph, separate_mcf_cuts};
use crate::cuts::pool::CutContext;
use crate::cuts::pool::{RootCutPrecomp, eval_min_obj};
use crate::cuts::zero_half::separate_zero_half_cuts;
use crate::cuts::{Cut, verify_cuts_paranoia};
use crate::cuts::{
    CutEnv, RootCutCache, RoundHeurHook, RoundHeurRequest, cut_dual_cutoff, cut_gap_closed,
    work_fraction,
};
use crate::lp::{Basis, DualSimplexSolver, LpConfig, LpProblem, LpSolution, LpStatus, ReusableLp};
use crate::profiler::{ComponentProfiler, ProfileComponent, ProfileMark};
use crate::stats::{RootCutStopReason, SubsystemTelemetry};
use crate::toggles::Component;
use crate::trace_log::TraceLog;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CutLoopScope {
    pub(crate) model_generation: u64,
    pub(crate) cur_primal_bound: Option<crate::types::PrimalBound>,
    pub(crate) min_obj_offset: f64,
    pub(crate) use_cutoff_scope: bool,
}

#[derive(Default)]
pub(crate) struct CutLoopOutputs<'a, 'b> {
    pub(crate) trace: Option<&'a mut TraceLog<'b>>,
    pub(crate) final_lp: Option<&'a mut Option<ReusableLp>>,
}

#[derive(Default)]
pub(crate) struct CutLoopHooks<'a, 'c> {
    pub(crate) dual_archive: Option<&'a mut RootDualArchive>,
    pub(crate) round_heur: Option<RoundHeurHook<'c>>,
}

pub(crate) struct CutLoopProfileCtx<'a, 'b, 'c> {
    pub(crate) lp_iters: &'a mut u64,
    pub(crate) telemetry: &'a mut SubsystemTelemetry,
    pub(crate) profiler: &'a mut ComponentProfiler,
    pub(crate) best_root_cut_obj: &'a mut f64,
    pub(crate) primal_orig: Option<f64>,
    pub(crate) scope: CutLoopScope,
    pub(crate) outputs: CutLoopOutputs<'a, 'b>,
    pub(crate) hooks: CutLoopHooks<'a, 'c>,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CutLoopExit {
    Completed,
    ReturnedEarly,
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

    cache.pool.update_lp_activity(
        lp,
        basis,
        &sol.primal,
        &sol.row_duals,
        &cache.active,
        ctx.pool_enabled,
    );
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
        && pctx.scope.cur_primal_bound.is_some_and(|pb| {
            cut_gap_closed(pb, safe_dual, ctx.obj_sense, pctx.scope.min_obj_offset)
        })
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
    let Some(cb) = pctx.hooks.round_heur.as_deref_mut() else {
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
        trace: pctx.outputs.trace.as_deref_mut(),
    };
    let fb = cb(&mut req);
    pctx.scope.cur_primal_bound = fb.primal_bound;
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
    if let Some(trace) = pctx.outputs.trace.as_deref_mut() {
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
        cut_dual_cutoff(pctx.scope.cur_primal_bound)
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
            if let Some(archive) = pctx.hooks.dual_archive.as_deref_mut() {
                archive.try_record(pctx.scope.model_generation, env.reduced, target.lp, &sol);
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
            let certified = pctx.scope.cur_primal_bound.is_some_and(|pb| {
                cut_gap_closed(
                    pb,
                    sol.safe_dual_bound,
                    opt_ctx.obj_sense,
                    pctx.scope.min_obj_offset,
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
) {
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
        purge_before_extended_round(target, state, orig_num_rows, pool_enabled);
    }
    let max_lp_iters = round_budget.remaining_lp_iters(*pctx.lp_iters, 15_000) as u64;
    let cap = prepare_round_capacity(
        target.lp,
        target.basis,
        target.cache,
        orig_num_rows,
        pool_enabled,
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
) {
    if target.lp.num_rows <= orig_num_rows {
        return;
    }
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
    exit: CutLoopExit,
    pctx: &mut CutLoopProfileCtx<'_, '_, '_>,
) -> usize {
    if exit == CutLoopExit::Completed {
        *pctx.best_root_cut_obj = (*pctx.best_root_cut_obj).max(state.best_obj);
        finish_root_cut_cleanup(target, state, orig_num_rows, pool_enabled);
    }
    target.cache.store_precomp(pctx.scope.model_generation, pre);
    pctx.telemetry.cut_pool = target.cache.pool.stats();
    publish_reusable_lp(
        target.lp,
        state.last_solved.take(),
        pctx.outputs.final_lp.as_deref_mut(),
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
    let limits = RoundCutLimits {
        max_active: eff_max_active,
        max_per_round: eff_max_per_round,
    };
    let mut stop_reason = RootCutStopReason::MaxRounds;
    let mut exit = CutLoopExit::Completed;
    for round in 0..ext_max_rounds {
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
        match flow {
            CutRoundFlow::Continue => {}
            CutRoundFlow::Break(r) => {
                stop_reason = r;
                break;
            }
            CutRoundFlow::ReturnEarly(r) => {
                stop_reason = r;
                exit = CutLoopExit::ReturnedEarly;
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
        exit,
        pctx,
    )
}

const NUM_FAMILIES: usize = 8;
pub(super) const MAX_GMI_WORK_FRAC: f64 = 0.85;

#[derive(Clone, Copy)]
enum SepFamily {
    Cmir = 0,
    FlowCover = 1,
    KnapsackCover = 2,
    Clique = 3,
    ImpliedBound = 4,
    ZeroHalf = 5,
    Mcf = 6,
    Gmi = 7,
}

impl SepFamily {
    const fn canonical_idx(self) -> usize {
        self as usize
    }

    const fn name(self) -> &'static str {
        match self {
            Self::Cmir => Component::Cmir.as_str(),
            Self::FlowCover => Component::FlowCover.as_str(),
            Self::KnapsackCover => Component::KnapsackCover.as_str(),
            Self::Clique => "clique",
            Self::ImpliedBound => "implied_bound",
            Self::ZeroHalf => Component::ZeroHalf.as_str(),
            Self::Mcf => Component::McfCuts.as_str(),
            Self::Gmi => Component::Gmi.as_str(),
        }
    }

    const fn paranoia_label(self) -> &'static str {
        match self {
            Self::Cmir => "root_cut_cmir",
            Self::FlowCover => "root_cut_flow_cover",
            Self::KnapsackCover => "root_cut_knapsack_cover",
            Self::Clique => "root_cut_clique",
            Self::ImpliedBound => "root_cut_implied_bound",
            Self::ZeroHalf => "root_cut_zero_half",
            Self::Mcf => "root_cut_mcf",
            Self::Gmi => "root_cut_gmi",
        }
    }
}

struct SepOutcome {
    family: &'static str,
    label: &'static str,
    cuts: Vec<Cut>,
    work: u64,
    elapsed_s: f64,
}

#[derive(Clone, Copy)]
struct SepInputs<'a> {
    ctx: &'a CutContext<'a>,
    clique_graph: &'a CliqueGraph,
    implied_bounds: &'a ImpliedBoundTable,
    mcf_graph: &'a McfGraph,
    basis: &'a Basis,
}

fn run_single_family(fam: SepFamily, inputs: SepInputs<'_>) -> SepOutcome {
    let t = Timer::start();
    let mut cuts = Vec::new();
    let mut work = 0u64;
    {
        let _collect = crate::work::WorkCollect::new(&mut work);
        match fam {
            SepFamily::Cmir => separate_cmir_cuts(inputs.ctx, &mut cuts),
            SepFamily::FlowCover => separate_flow_cover_cuts(inputs.ctx, &mut cuts),
            SepFamily::KnapsackCover => separate_knapsack_cover_cuts(inputs.ctx, &mut cuts),
            SepFamily::Clique => separate_clique_cuts(inputs.ctx, inputs.clique_graph, &mut cuts),
            SepFamily::ImpliedBound => {
                separate_implied_bound_cuts(inputs.ctx, inputs.implied_bounds, &mut cuts);
            }
            SepFamily::ZeroHalf => separate_zero_half_cuts(inputs.ctx, &mut cuts),
            SepFamily::Mcf => separate_mcf_cuts(inputs.ctx, inputs.mcf_graph, &mut cuts),
            SepFamily::Gmi => separate_gmi_cuts(inputs.ctx, inputs.basis, &mut cuts),
        }
    }
    let name = fam.name();
    for cut in &mut cuts {
        cut.family = name;
    }
    SepOutcome {
        family: name,
        label: fam.paranoia_label(),
        cuts,
        work,
        elapsed_s: t.elapsed_s(),
    }
}

fn merge_family_outcome(
    env: &CutEnv<'_>,
    outcome: SepOutcome,
    pool: &mut Vec<Cut>,
    telemetry: &mut SubsystemTelemetry,
) {
    verify_cuts_paranoia(env, &outcome.cuts, outcome.label);
    let generated = outcome.cuts.len();
    crate::work::add(outcome.work.max(1));
    telemetry.record_cut_generated(outcome.family, generated as u64, outcome.elapsed_s);
    pool.extend(outcome.cuts);
}

fn run_serial_cut_pool(
    env: &CutEnv<'_>,
    pre: &RootCutPrecomp,
    inputs: SepInputs<'_>,
    work_frac: f64,
    telemetry: &mut SubsystemTelemetry,
) -> Vec<Cut> {
    let toggles = &env.cut_cfg.toggles;
    let active_cuts = inputs.ctx.lp.num_rows.saturating_sub(pre.orig_num_rows);
    let non_gmi = [
        (SepFamily::Cmir, toggles.is_enabled(Component::Cmir)),
        (
            SepFamily::FlowCover,
            toggles.is_enabled(Component::FlowCover),
        ),
        (
            SepFamily::KnapsackCover,
            toggles.is_enabled(Component::KnapsackCover),
        ),
        (
            SepFamily::Clique,
            toggles.is_enabled(Component::CliqueCuts)
                && !clique_cap_reached(pre.orig_num_rows, active_cuts),
        ),
        (
            SepFamily::ImpliedBound,
            toggles.is_enabled(Component::ImpliedBoundCuts),
        ),
        (SepFamily::ZeroHalf, toggles.is_enabled(Component::ZeroHalf)),
        (
            SepFamily::Mcf,
            toggles.is_enabled(Component::McfCuts) && !pre.mcf_graph.is_empty(),
        ),
    ];
    let mut pool = Vec::new();
    for (fam, enabled) in non_gmi {
        if enabled {
            let outcome = run_single_family(fam, inputs);
            merge_family_outcome(env, outcome, &mut pool, telemetry);
        }
    }
    if work_frac < MAX_GMI_WORK_FRAC && toggles.is_enabled(Component::Gmi) {
        let outcome = run_single_family(SepFamily::Gmi, inputs);
        merge_family_outcome(env, outcome, &mut pool, telemetry);
    }
    pool
}

fn build_parallel_schedule(
    env: &CutEnv<'_>,
    pre: &RootCutPrecomp,
    lp: &LpProblem,
    work_frac: f64,
) -> Vec<SepFamily> {
    let toggles = &env.cut_cfg.toggles;
    let active_cuts = lp.num_rows.saturating_sub(pre.orig_num_rows);
    let candidates = [
        (SepFamily::Cmir, toggles.is_enabled(Component::Cmir)),
        (
            SepFamily::Gmi,
            toggles.is_enabled(Component::Gmi) && work_frac < MAX_GMI_WORK_FRAC,
        ),
        (
            SepFamily::Mcf,
            toggles.is_enabled(Component::McfCuts) && !pre.mcf_graph.is_empty(),
        ),
        (SepFamily::ZeroHalf, toggles.is_enabled(Component::ZeroHalf)),
        (
            SepFamily::FlowCover,
            toggles.is_enabled(Component::FlowCover),
        ),
        (
            SepFamily::KnapsackCover,
            toggles.is_enabled(Component::KnapsackCover),
        ),
        (
            SepFamily::Clique,
            toggles.is_enabled(Component::CliqueCuts)
                && !clique_cap_reached(pre.orig_num_rows, active_cuts),
        ),
        (
            SepFamily::ImpliedBound,
            toggles.is_enabled(Component::ImpliedBoundCuts),
        ),
    ];
    candidates
        .into_iter()
        .filter_map(|(fam, enabled)| enabled.then_some(fam))
        .collect()
}

pub(super) fn separate_cut_pool_dispatch(
    env: &CutEnv<'_>,
    pre: &RootCutPrecomp,
    lp: &LpProblem,
    basis: &Basis,
    cur_primal: &[f64],
    work_frac: f64,
    telemetry: &mut SubsystemTelemetry,
) -> Vec<Cut> {
    let ctx = CutContext {
        lp,
        primal: cur_primal,
        is_int: &pre.is_int,
        is_bin: &pre.is_bin,
        row_is_int_slack: &pre.row_is_int_slack,
        vubs: &pre.vubs,
        vlbs: &pre.vlbs,
        orig_num_rows: pre.orig_num_rows,
        max_cut_nnz: pre.max_cut_nnz,
    };
    let inputs = SepInputs {
        ctx: &ctx,
        clique_graph: &pre.clique_graph,
        implied_bounds: &pre.implied_bounds,
        mcf_graph: &pre.mcf_graph,
        basis,
    };
    let threads = env.cut_cfg.threads.max(1);
    if threads <= 1 {
        return run_serial_cut_pool(env, pre, inputs, work_frac, telemetry);
    }

    let schedule = build_parallel_schedule(env, pre, lp, work_frac);
    if schedule.len() <= 1 {
        return run_serial_cut_pool(env, pre, inputs, work_frac, telemetry);
    }

    let slots: Vec<Mutex<Option<SepOutcome>>> =
        (0..NUM_FAMILIES).map(|_| Mutex::new(None)).collect();
    let next_task = AtomicUsize::new(0);
    let worker_count = threads.min(schedule.len());
    let run_worker = || loop {
        let idx = next_task.fetch_add(1, Ordering::Relaxed);
        let Some(&fam) = schedule.get(idx) else {
            break;
        };
        let outcome = run_single_family(fam, inputs);
        if let Ok(mut slot) = slots[fam.canonical_idx()].lock() {
            *slot = Some(outcome);
        }
    };

    std::thread::scope(|scope| {
        for _ in 1..worker_count {
            scope.spawn(run_worker);
        }
        run_worker();
    });

    let mut pool = Vec::new();
    for slot in slots {
        if let Ok(mut guard) = slot.into_inner()
            && let Some(outcome) = guard.take()
        {
            merge_family_outcome(env, outcome, &mut pool, telemetry);
        }
    }
    pool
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
            primal_orig: None,
            scope: CutLoopScope::default(),
            outputs: CutLoopOutputs::default(),
            hooks: CutLoopHooks::default(),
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
            primal_orig: None,
            scope: CutLoopScope::default(),
            outputs: CutLoopOutputs::default(),
            hooks: CutLoopHooks::default(),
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
                primal_orig: None,
                scope: CutLoopScope::default(),
                outputs: CutLoopOutputs::default(),
                hooks: CutLoopHooks::default(),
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
            primal_orig: None,
            scope: CutLoopScope::default(),
            outputs: CutLoopOutputs::default(),
            hooks: CutLoopHooks::default(),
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

    use crate::budget::Budget;
    use crate::cuts::run_root_cut_loop;
    use crate::work::WorkSession;

    fn le_row(name: &str, cols: &[u32], vals: &[f64], rhs: f64) -> ConstraintRow {
        ConstraintRow {
            name: name.into(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs,
            cols: cols.iter().copied().map(ColIdx).collect(),
            vals: vals.to_vec(),
        }
    }

    fn make_multi_family_cut_mip() -> MipProblem {
        let mut vars = Vec::new();
        for j in 0..8u32 {
            vars.push(Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -f64::from(10 - j),
            });
        }
        for k in 0..4u32 {
            vars.push(Variable {
                name: format!("y{k}"),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 10.0,
                obj: -1.5,
            });
        }
        let rows = vec![
            le_row(
                "knap1",
                &[0, 1, 2, 3, 4, 5],
                &[7.0, 6.0, 5.0, 4.0, 4.0, 3.0],
                11.0,
            ),
            le_row(
                "knap2",
                &[2, 3, 4, 5, 6, 7],
                &[5.0, 5.0, 4.0, 4.0, 3.0, 3.0],
                9.0,
            ),
            le_row("clq1", &[0, 1], &[1.0, 1.0], 1.0),
            le_row("clq2", &[1, 2], &[1.0, 1.0], 1.0),
            le_row("clq3", &[0, 2], &[1.0, 1.0], 1.0),
            le_row("vub0", &[8, 0], &[1.0, -4.0], 0.0),
            le_row("vub1", &[9, 1], &[1.0, -4.0], 0.0),
            le_row("vub2", &[10, 2], &[1.0, -4.0], 0.0),
            le_row("vub3", &[11, 3], &[1.0, -4.0], 0.0),
            le_row("flow", &[8, 9, 10, 11], &[1.0, 1.0, 1.0, 1.0], 7.5),
            le_row("zh1", &[4, 5, 6, 7], &[2.0, 2.0, 2.0, 2.0], 3.0),
        ];
        MipProblem::new(
            "par_sep_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    fn assert_cuts_bit_identical(a: &[Cut], b: &[Cut], label: &str) {
        assert_eq!(a.len(), b.len(), "{label}: cut count mismatch");
        for (idx, (ca, cb)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(ca.family, cb.family, "{label}[{idx}]: family mismatch");
            assert_eq!(ca.cols, cb.cols, "{label}[{idx}]: cols mismatch");
            assert_eq!(
                ca.vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                cb.vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{label}[{idx}]: vals mismatch"
            );
            assert_eq!(
                ca.rhs.to_bits(),
                cb.rhs.to_bits(),
                "{label}[{idx}]: rhs mismatch"
            );
            assert_eq!(
                ca.efficacy.to_bits(),
                cb.efficacy.to_bits(),
                "{label}[{idx}]: efficacy mismatch"
            );
            assert_eq!(
                ca.norm.to_bits(),
                cb.norm.to_bits(),
                "{label}[{idx}]: norm mismatch"
            );
        }
    }

    #[test]
    fn parallel_root_cut_separation_is_bit_identical_to_serial() {
        let prob = make_multi_family_cut_mip();
        let map = PresolveMap {
            orig_num_vars: prob.num_vars(),
            reduced_to_orig: (0..prob.num_vars()).collect(),
            fixed_values: Vec::new(),
            postsolve_ops: Vec::new(),
        };
        let base_lp = LpProblem::from_mip(&prob, None, None);
        let root_sol = solve_lp(&base_lp, &crate::lp::LpConfig::default());
        assert_eq!(root_sol.status, crate::lp::LpStatus::Optimal);

        let run_pool = |threads: usize| {
            let cut_cfg = CutConfig {
                threads,
                budget: Budget::deterministic(None, None),
                ..CutConfig::default()
            };
            let env = CutEnv {
                reduced: &prob,
                map: &map,
                debug_sol: None,
                cut_cfg: &cut_cfg,
            };
            let pre = RootCutPrecomp::build(&prob, &base_lp, base_lp.num_rows, &cut_cfg.toggles);
            assert!(pre.is_some(), "expected integer precomp");
            let Some(pre) = pre else {
                return (Vec::new(), 0);
            };
            let mut tel = SubsystemTelemetry::default();
            let session = WorkSession::new(None);
            let cuts = separate_cut_pool_dispatch(
                &env,
                &pre,
                &base_lp,
                &root_sol.basis,
                &root_sol.primal,
                0.0,
                &mut tel,
            );
            (cuts, session.elapsed())
        };

        let (cuts1, work1) = run_pool(1);
        assert!(
            cuts1.len() >= 3,
            "expected multi-family cuts, got {}",
            cuts1.len()
        );
        for threads in [2usize, 4usize] {
            let (cuts_t, work_t) = run_pool(threads);
            assert_cuts_bit_identical(&cuts1, &cuts_t, &format!("pool_t{threads}"));
            assert_eq!(work1, work_t, "work mismatch on threads={threads}");
        }

        let run_loop = |threads: usize| {
            let mut lp = base_lp.clone();
            let mut basis = root_sol.basis.clone();
            let mut iters = 0u64;
            let mut tel = SubsystemTelemetry::default();
            let cut_cfg = CutConfig {
                threads,
                budget: Budget::deterministic(None, None),
                ..CutConfig::default()
            };
            let env = CutEnv {
                reduced: &prob,
                map: &map,
                debug_sol: None,
                cut_cfg: &cut_cfg,
            };
            let session = WorkSession::new(None);
            let applied = run_root_cut_loop(
                &env,
                &mut lp,
                &mut basis,
                &root_sol.primal,
                &mut iters,
                &mut tel,
            );
            (applied, iters, session.elapsed(), lp)
        };

        let (app1, it1, w1, lp1) = run_loop(1);
        assert!(app1 > 0, "expected root cut loop to apply cuts");
        for threads in [2usize, 4usize] {
            let (app_t, it_t, w_t, lp_t) = run_loop(threads);
            assert_eq!(app1, app_t);
            assert_eq!(it1, it_t);
            assert_eq!(w1, w_t);
            assert_eq!(lp1.num_rows, lp_t.num_rows);
            assert_eq!(lp1.row_cols, lp_t.row_cols);
            assert_eq!(
                lp1.row_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                lp_t.row_vals
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                lp1.row_rhs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                lp_t.row_rhs.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
    }

    fn make_mcf_cut_mip() -> MipProblem {
        let eq_row = |name: &str, cols: &[u32], vals: &[f64], rhs: f64| ConstraintRow {
            name: name.into(),
            sense: RowSense::Eq,
            lhs: rhs,
            rhs,
            cols: cols.iter().copied().map(ColIdx).collect(),
            vals: vals.to_vec(),
        };
        let cont = |name: &str| Variable {
            name: name.into(),
            var_type: VarType::Continuous,
            lb: 0.0,
            ub: 5.0,
            obj: 0.0,
        };
        let bin = |name: &str, obj: f64| Variable {
            name: name.into(),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj,
        };
        let vars = vec![
            cont("f1a"),
            cont("f1b"),
            cont("f2a"),
            cont("f2b"),
            bin("ya", 10.0),
            bin("yb", 15.0),
        ];
        let rows = vec![
            eq_row("c1_s", &[0, 1], &[1.0, 1.0], 3.0),
            eq_row("c1_t", &[0, 1], &[-1.0, -1.0], -3.0),
            eq_row("c2_s", &[2, 3], &[1.0, 1.0], 4.0),
            eq_row("c2_t", &[2, 3], &[-1.0, -1.0], -4.0),
            le_row("cap_a", &[0, 2, 4], &[1.0, 1.0, -5.0], 0.0),
            le_row("cap_b", &[1, 3, 5], &[1.0, 1.0, -5.0], 0.0),
        ];
        MipProblem::new(
            "par_sep_mcf".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn parallel_root_cut_separation_includes_mcf_bit_identically() {
        let prob = make_mcf_cut_mip();
        let map = PresolveMap {
            orig_num_vars: prob.num_vars(),
            reduced_to_orig: (0..prob.num_vars()).collect(),
            fixed_values: Vec::new(),
            postsolve_ops: Vec::new(),
        };
        let base_lp = LpProblem::from_mip(&prob, None, None);
        let root_sol = solve_lp(&base_lp, &crate::lp::LpConfig::default());
        assert_eq!(root_sol.status, crate::lp::LpStatus::Optimal);

        let run_pool = |threads: usize| {
            let cut_cfg = CutConfig {
                threads,
                budget: Budget::deterministic(None, None),
                ..CutConfig::default()
            };
            let env = CutEnv {
                reduced: &prob,
                map: &map,
                debug_sol: None,
                cut_cfg: &cut_cfg,
            };
            let pre = RootCutPrecomp::build(&prob, &base_lp, base_lp.num_rows, &cut_cfg.toggles);
            assert!(pre.is_some());
            let Some(pre) = pre else {
                return (Vec::new(), 0);
            };
            assert!(
                !pre.mcf_graph.is_empty(),
                "expected MCF graph on multi-commodity instance"
            );
            let mut tel = SubsystemTelemetry::default();
            let session = WorkSession::new(None);
            let cuts = separate_cut_pool_dispatch(
                &env,
                &pre,
                &base_lp,
                &root_sol.basis,
                &root_sol.primal,
                0.0,
                &mut tel,
            );
            (cuts, session.elapsed())
        };

        let (cuts1, work1) = run_pool(1);
        assert!(
            cuts1
                .iter()
                .any(|c| c.family == Component::McfCuts.as_str()),
            "expected MCF cuts in pool"
        );
        for threads in [2usize, 4usize] {
            let (cuts_t, work_t) = run_pool(threads);
            assert_cuts_bit_identical(&cuts1, &cuts_t, &format!("mcf_pool_t{threads}"));
            assert_eq!(work1, work_t, "mcf work mismatch on threads={threads}");
        }
    }

    #[test]
    fn gmi_separation_skips_deterministically_at_work_fraction_threshold() {
        let prob = make_multi_family_cut_mip();
        let map = PresolveMap {
            orig_num_vars: prob.num_vars(),
            reduced_to_orig: (0..prob.num_vars()).collect(),
            fixed_values: Vec::new(),
            postsolve_ops: Vec::new(),
        };
        let base_lp = LpProblem::from_mip(&prob, None, None);
        let root_sol = solve_lp(&base_lp, &crate::lp::LpConfig::default());
        assert_eq!(root_sol.status, crate::lp::LpStatus::Optimal);

        let run_at_frac = |threads: usize, work_frac: f64| {
            let cut_cfg = CutConfig {
                threads,
                budget: Budget::deterministic(None, None),
                ..CutConfig::default()
            };
            let env = CutEnv {
                reduced: &prob,
                map: &map,
                debug_sol: None,
                cut_cfg: &cut_cfg,
            };
            let pre = RootCutPrecomp::build(&prob, &base_lp, base_lp.num_rows, &cut_cfg.toggles);
            assert!(pre.is_some());
            let Some(pre) = pre else {
                return Vec::new();
            };
            let mut tel = SubsystemTelemetry::default();
            let _session = WorkSession::new(None);
            separate_cut_pool_dispatch(
                &env,
                &pre,
                &base_lp,
                &root_sol.basis,
                &root_sol.primal,
                work_frac,
                &mut tel,
            )
        };

        let below_t1 = run_at_frac(1, 0.84);
        let below_t2 = run_at_frac(2, 0.84);
        assert!(
            below_t1.iter().any(|c| c.family == Component::Gmi.as_str()),
            "expected GMI cuts below MAX_GMI_WORK_FRAC"
        );
        assert_cuts_bit_identical(&below_t1, &below_t2, "gmi_below_085");

        let at_t1 = run_at_frac(1, 0.85);
        let at_t2 = run_at_frac(2, 0.85);
        assert!(
            !at_t1.iter().any(|c| c.family == Component::Gmi.as_str()),
            "expected GMI cuts to be skipped at work_frac == 0.85"
        );
        assert!(
            !at_t1.is_empty(),
            "expected non-GMI cuts to still be generated when GMI is skipped"
        );
        assert_cuts_bit_identical(&at_t1, &at_t2, "gmi_at_085");
    }
}
