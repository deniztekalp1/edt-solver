use crate::budget::Budget;
use crate::cuts::manage::{
    AppliedRound, CutLoopState, PurgeParams, RoundDecision, RoundOutcome, compute_loop_cut_limits,
    extended_max_rounds, max_primal_diff, prepare_round_capacity, publish_reusable_lp,
    purge_pool_cuts_with_duals, record_accepted_families_dual_weighted, revert_appended_rows,
};
use crate::cuts::parallel_sep::separate_cut_pool_dispatch;
use crate::cuts::pool::{
    RootCutPrecomp, compute_cut_score, eval_min_obj, select_fair_orthogonal_indices,
};
use crate::cuts::shadow::ShadowCutPool;
use crate::cuts::store::{CutId, GlobalCut};
use crate::cuts::{
    Cut, CutEnv, RootCutCache, active_cut_scope, apply_selected_cuts, sync_existing_lp_cuts,
};
use crate::lp::{Basis, DualSimplexSolver, LpConfig, LpProblem, LpSolution, LpStatus, ReusableLp};
use crate::profiler::{ComponentProfiler, ProfileComponent, ProfileMark};
use crate::stats::SubsystemTelemetry;
use crate::toggles::Component;
use crate::trace_log::TraceLog;

pub(crate) struct CutLoopProfileCtx<'a, 'b> {
    pub(crate) lp_iters: &'a mut u64,
    pub(crate) telemetry: &'a mut SubsystemTelemetry,
    pub(crate) profiler: &'a mut ComponentProfiler,
    pub(crate) best_root_cut_obj: &'a mut f64,
    pub(crate) trace: Option<&'a mut TraceLog<'b>>,
    pub(crate) primal_orig: Option<f64>,
    pub(crate) shadow: Option<&'a mut ShadowCutPool>,
    pub(crate) final_lp: Option<&'a mut Option<ReusableLp>>,
    pub(crate) model_generation: u64,
    pub(crate) cur_inc_min_obj: Option<f64>,
    pub(crate) use_cutoff_scope: bool,
}

pub(super) struct OptimalRoundCtx<'a> {
    pub(super) orig_num_rows: usize,
    pub(super) base_max_rounds: usize,
    pub(super) round: usize,
    pub(super) pool_enabled: bool,
    pub(super) is_int: &'a [bool],
    pub(super) round_budget: &'a Budget,
    pub(super) time_budget_s: f64,
}

struct RoundTarget<'a> {
    lp: &'a mut LpProblem,
    basis: &'a mut Basis,
    cache: &'a mut RootCutCache,
}

enum CutRoundFlow {
    Continue,
    Break,
    ReturnEarly,
}

pub(super) fn finish_optimal_round(
    ctx: &OptimalRoundCtx<'_>,
    lp_basis: (&mut LpProblem, &mut Basis),
    cache: &mut RootCutCache,
    state: &mut CutLoopState,
    solved: ReusableLp,
    applied: &AppliedRound,
    pctx: &mut CutLoopProfileCtx<'_, '_>,
) -> bool {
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
    state.last_solved = if purge.dropped == 0 {
        Some(ReusableLp::new(solver_opt, sol))
    } else if purge.duals_compacted {
        sol.basis.clone_from(basis);
        Some(ReusableLp::new(None, sol))
    } else {
        None
    };

    let decision = state.should_continue_after_optimal(
        RoundOutcome {
            new_obj,
            primal_move,
            round_iters,
            added: applied.added,
            mean_efficacy: applied.mean_efficacy,
        },
        ctx.is_int,
        ctx.round_budget,
        ctx.time_budget_s,
    );
    match decision {
        RoundDecision::Stop => false,
        RoundDecision::Continue => ctx.round + 1 < ctx.base_max_rounds,
        RoundDecision::ContinueProductive => true,
    }
}

fn emit_cut_round_heartbeat(
    env: &CutEnv<'_>,
    lp: &LpProblem,
    best_obj: f64,
    pctx: &mut CutLoopProfileCtx<'_, '_>,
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
    pctx: &mut CutLoopProfileCtx<'_, '_>,
) -> (DualSimplexSolver, LpSolution) {
    let lp_cfg = LpConfig {
        max_iters: max_lp_iters,
        time_limit_s: round_budget.lp_time_limit_s(env.cut_cfg.time_budget_s),
        seed: env.cut_cfg.seed.wrapping_add(round as u64),
        ..LpConfig::default()
    };
    let lp_mark = ProfileMark::start();
    let mut solver = DualSimplexSolver::new(lp, lp_cfg.use_scaling);
    let sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, Some(basis), &lp_cfg);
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
    pctx: &mut CutLoopProfileCtx<'_, '_>,
) -> CutRoundFlow {
    let (solver, sol, applied) = round_res;
    match sol.status {
        LpStatus::Optimal => {
            let keep_going = finish_optimal_round(
                opt_ctx,
                (target.lp, target.basis),
                target.cache,
                state,
                ReusableLp::new(Some(solver), sol),
                applied,
                pctx,
            );
            emit_cut_round_heartbeat(env, target.lp, state.best_obj, pctx);
            if keep_going {
                CutRoundFlow::Continue
            } else {
                CutRoundFlow::Break
            }
        }
        LpStatus::Infeasible | LpStatus::DualCutoff => {
            state.total_applied += applied.added;
            state.cut_families.extend_from_slice(&applied.row_families);
            record_accepted_families_dual_weighted(pctx.telemetry, applied, &sol.row_duals, 0.0);
            *pctx.best_root_cut_obj = (*pctx.best_root_cut_obj).max(state.best_obj);
            state.last_solved = Some(ReusableLp::new(Some(solver), sol));
            CutRoundFlow::ReturnEarly
        }
        _ => {
            revert_appended_rows(target.lp, target.basis, rollback_meta.0, rollback_meta.1);
            for id in target.cache.active.truncate_to_lp_rows(rollback_meta.0) {
                target.cache.pool.retire_from_lp(id, opt_ctx.pool_enabled);
            }
            let keep = rollback_meta.0.saturating_sub(opt_ctx.orig_num_rows);
            state.cut_families.truncate(keep);
            CutRoundFlow::Break
        }
    }
}

fn run_single_cut_round(
    env: &CutEnv<'_>,
    pre: &mut RootCutPrecomp,
    target: &mut RoundTarget<'_>,
    state: &mut CutLoopState,
    round_meta: (usize, usize, usize, usize),
    round_budget: &Budget,
    pctx: &mut CutLoopProfileCtx<'_, '_>,
) -> CutRoundFlow {
    let (round, base_max_rounds, eff_max_active, eff_max_per_round) = round_meta;
    let orig_num_rows = pre.orig_num_rows;
    let pool_enabled = env.cut_cfg.toggles.is_enabled(Component::CutPool);
    if round_budget.is_time_exceeded() || round_budget.lp_iters_exceeded(*pctx.lp_iters) {
        return CutRoundFlow::Break;
    }
    if round >= base_max_rounds {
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
        (eff_max_active, eff_max_per_round),
    );
    if cap.rows_dropped > 0 {
        state.last_solved = None;
    }
    if max_lp_iters == 0 || !cap.has_capacity {
        return CutRoundFlow::Break;
    }

    let prev_num_rows = target.lp.num_rows;
    let prev_trivially_infeasible = target.lp.trivially_infeasible;
    let sep_mark = ProfileMark::start();
    let applied = separate_and_apply_round(
        env,
        pre,
        target,
        &state.cur_primal,
        (eff_max_active, eff_max_per_round),
        round_budget,
        pctx,
    );
    pctx.profiler
        .record(ProfileComponent::CutSeparation, sep_mark);
    if applied.added == 0 {
        return CutRoundFlow::Break;
    }

    let (solver, sol) = solve_cut_round_lp(
        env,
        target.lp,
        target.basis,
        round,
        max_lp_iters,
        round_budget,
        pctx,
    );
    let opt_ctx = OptimalRoundCtx {
        orig_num_rows,
        base_max_rounds,
        round,
        pool_enabled,
        is_int: &pre.is_int,
        round_budget,
        time_budget_s: env.cut_cfg.time_budget_s,
    };
    handle_cut_round_outcome(
        env,
        &opt_ctx,
        target,
        state,
        (solver, sol, &applied),
        (prev_num_rows, prev_trivially_infeasible),
        pctx,
    )
}

fn finish_root_cut_cleanup(
    target: &mut RoundTarget<'_>,
    state: &mut CutLoopState,
    orig_num_rows: usize,
    pool_enabled: bool,
    pctx: &mut CutLoopProfileCtx<'_, '_>,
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

fn purge_prior_lp_cuts(
    lp: &mut LpProblem,
    basis: &mut Basis,
    cache: &mut RootCutCache,
    orig_num_rows: usize,
    pool_enabled: bool,
    shadow: Option<&mut ShadowCutPool>,
) {
    if lp.num_rows <= orig_num_rows {
        return;
    }
    let mut prior_fams: Vec<&'static str> = (orig_num_rows..lp.num_rows)
        .map(|r| {
            cache
                .active
                .row_cuts
                .get(r - orig_num_rows)
                .and_then(|&id| cache.pool.get(id))
                .map_or("prior", |c| c.family)
        })
        .collect();
    let sf = shadow.map(|s| (s, &mut prior_fams));
    purge_pool_cuts_with_duals(
        lp,
        basis,
        cache,
        PurgeParams {
            orig_num_rows,
            min_lp_age: 0,
            protect_degenerate: false,
            retain_in_pool: pool_enabled,
        },
        sf,
        None,
    );
}

pub(crate) fn run_root_cut_loop_profiled(
    env: &CutEnv<'_>,
    lp: &mut LpProblem,
    basis: &mut Basis,
    cache: &mut RootCutCache,
    initial_primal: &[f64],
    pctx: &mut CutLoopProfileCtx<'_, '_>,
) -> usize {
    let round_budget = env.cut_cfg.budget.sub_budget(env.cut_cfg.time_budget_s);
    let orig_num_rows = lp
        .orig_row_map
        .iter()
        .position(Option::is_none)
        .unwrap_or(lp.num_rows);
    if lp.num_cols == 0 || orig_num_rows == 0 {
        return 0;
    }
    let pool_enabled = env.cut_cfg.toggles.is_enabled(Component::CutPool);
    let scope = active_cut_scope(pctx.use_cutoff_scope, pctx.cur_inc_min_obj);
    cache.ensure_generation(pctx.model_generation, orig_num_rows);
    sync_existing_lp_cuts(lp, cache, orig_num_rows, scope, pool_enabled);
    purge_prior_lp_cuts(
        lp,
        basis,
        cache,
        orig_num_rows,
        pool_enabled,
        pctx.shadow.as_deref_mut(),
    );

    let pre_mark = ProfileMark::start();
    let pre_opt = cache.take_or_build_precomp(
        pctx.model_generation,
        env.reduced,
        lp,
        orig_num_rows,
        &env.cut_cfg.toggles,
    );
    pctx.profiler.record(ProfileComponent::CutPrecomp, pre_mark);
    let Some(mut pre) = pre_opt else {
        pctx.telemetry.cut_pool = cache.pool.stats();
        return 0;
    };

    let base_max_rounds = env.cut_cfg.max_rounds;
    let ext_max_rounds = extended_max_rounds(base_max_rounds);
    let (eff_max_active, eff_max_per_round, max_stall_cuts) = compute_loop_cut_limits(
        env.cut_cfg,
        orig_num_rows,
        pre.obj_norm,
        eval_min_obj(lp, initial_primal),
    );
    let mut state = CutLoopState::with_tailoff(
        lp,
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
    let mut target = RoundTarget { lp, basis, cache };

    for round in 0..ext_max_rounds {
        match run_single_cut_round(
            env,
            &mut pre,
            &mut target,
            &mut state,
            (round, base_max_rounds, eff_max_active, eff_max_per_round),
            &round_budget,
            pctx,
        ) {
            CutRoundFlow::Continue => {}
            CutRoundFlow::Break => break,
            CutRoundFlow::ReturnEarly => {
                target.cache.store_precomp(pctx.model_generation, pre);
                pctx.telemetry.cut_pool = target.cache.pool.stats();
                publish_reusable_lp(
                    target.lp,
                    state.last_solved.take(),
                    pctx.final_lp.as_deref_mut(),
                );
                return state.total_applied;
            }
        }
    }

    *pctx.best_root_cut_obj = (*pctx.best_root_cut_obj).max(state.best_obj);
    finish_root_cut_cleanup(&mut target, &mut state, orig_num_rows, pool_enabled, pctx);
    target.cache.store_precomp(pctx.model_generation, pre);
    pctx.telemetry.cut_pool = target.cache.pool.stats();
    publish_reusable_lp(
        target.lp,
        state.last_solved.take(),
        pctx.final_lp.as_deref_mut(),
    );
    state.total_applied
}

fn separate_and_apply_round(
    env: &CutEnv<'_>,
    pre: &mut RootCutPrecomp,
    target: &mut RoundTarget<'_>,
    cur_primal: &[f64],
    limits: (usize, usize),
    round_budget: &Budget,
    pctx: &mut CutLoopProfileCtx<'_, '_>,
) -> AppliedRound {
    let empty = AppliedRound {
        added: 0,
        first_new_row: target.lp.num_rows,
        mean_efficacy: 0.0,
        row_efficacies: Vec::new(),
        families: Vec::new(),
        row_families: Vec::new(),
    };
    let (eff_max_active, eff_max_per_round) = limits;
    let pool_enabled = env.cut_cfg.toggles.is_enabled(Component::CutPool);
    let scope = active_cut_scope(pctx.use_cutoff_scope, pctx.cur_inc_min_obj);

    let mut candidates = separate_cut_pool_dispatch(
        env,
        pre,
        target.lp,
        target.basis,
        cur_primal,
        round_budget,
        pctx.telemetry,
    );
    let mut cand_pool_id: Vec<Option<CutId>> = vec![None; candidates.len()];
    if pool_enabled {
        let pooled =
            target
                .cache
                .pool
                .separate(cur_primal, pctx.cur_inc_min_obj, eff_max_per_round * 2);
        for (id, cut) in pooled {
            candidates.push(cut);
            cand_pool_id.push(Some(id));
        }
    }
    if candidates.is_empty() {
        return empty;
    }

    let scores: Vec<f64> = candidates
        .iter()
        .map(|cut| compute_cut_score(cut, &target.lp.obj, pre.obj_norm, pre.max_cut_nnz))
        .collect();
    let remaining_slots = (pre.orig_num_rows + eff_max_active).saturating_sub(target.lp.num_rows);
    let budget = eff_max_per_round.min(remaining_slots);
    if budget == 0 {
        return empty;
    }

    let (selected_idx, selected_mask) =
        select_fair_orthogonal_indices(&candidates, &scores, budget, &mut pre.cos_work);
    if let Some(shadow) = pctx.shadow.as_deref_mut() {
        shadow.record_unselected(&candidates, &selected_mask);
    }
    if pool_enabled {
        for (i, cut) in candidates.iter().enumerate() {
            if !selected_mask[i]
                && cand_pool_id[i].is_none()
                && let Some(gcut) = GlobalCut::try_certify(cut.clone(), scope)
            {
                let _ = target.cache.pool.insert(gcut);
            }
        }
    }
    crate::work::add((candidates.len() * 8 + selected_idx.len() * 16) as u64);
    if selected_idx.is_empty() {
        return empty;
    }
    let selected: Vec<(Option<CutId>, Cut)> = selected_idx
        .iter()
        .map(|&i| (cand_pool_id[i], candidates[i].clone()))
        .collect();
    apply_selected_cuts(
        env,
        target.lp,
        target.basis,
        target.cache,
        selected,
        scope,
        pool_enabled,
    )
}
