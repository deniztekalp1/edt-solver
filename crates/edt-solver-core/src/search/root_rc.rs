//! Root reduced-cost fixing loop, post-fixing re-cuts, and true root restarts with re-presolve.

use crate::budget::Timer;
use crate::index::NodeId;
use crate::lp::{DualSimplexSolver, LpConfig, LpProblem, LpStatus};
use crate::presolve::{PresolveStatus, presolve_mip_with_options};
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::search::BOUND_TOL;
use crate::search::MAX_ROOT_RESTARTS;
use crate::search::diving::try_rins_dive;
use crate::search::fbbt::FbbtWork;
use crate::search::fbbt_obj::ObjPropStatus;
use crate::search::heuristics::{HeurCtx, polish_reduced_solution};
use crate::search::leaf::paranoia_assert_node_not_pruned;
use crate::search::obj_prop::{ObjCutoff, ObjPropModel};
use crate::search::obj_prop_clique::{
    ROOT_CLIQUE_MAX_PROBES, ROOT_CLIQUE_WORK_BUDGET, build_global_conflict_graph,
    run_root_obj_and_clique_rounds,
};
use crate::search::root::{RootEnv, RootIterData, RootState};
use crate::search::submip::{RcFixInput, apply_root_reduced_cost_fixing};
use crate::search::telemetry::run_timed_heuristic;
use crate::search::types::{
    CutHook, CutHookArgs, SearchOutput, gap_closed, is_integer_feasible, round_min_dual,
};
use crate::stats::SolveStatus;
use crate::toggles::Component;

pub(super) enum RestartAction {
    Restart,
    Proceed,
    Finished(Box<SearchOutput>),
}

pub(super) fn run_root_rc_fix_loop(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    fbbt: &mut FbbtWork,
    restart_idx: u32,
    cut_hook: &mut Option<CutHook<'_>>,
) -> Result<usize, Box<SearchOutput>> {
    let mut total_rc_fixed = 0usize;
    for rc_pass in 0..5u32 {
        let Some(best_min) = st.inc.min_obj else {
            break;
        };
        let rem_total = env.budget.remaining_secs();
        if gap_closed(best_min, st.root_min_dual)
            || rem_total <= 0.25
            || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
            || iter.root_sol.status != LpStatus::Optimal
        {
            break;
        }
        let rc_mark = ProfileMark::start();
        let dbg_better = st
            .debug_sol
            .as_ref()
            .filter(|dbg| dbg.min_obj(env.orig_problem) < best_min - 1e-5);
        let rc_fixed = if let Some(exact_dual) = iter.root_sol.safe_dual_bound {
            let rc_in = RcFixInput {
                reduced: &st.reduced,
                reduced_costs: &iter.root_sol.reduced_costs,
                basis: &iter.root_sol.basis,
                exact_dual,
                orig_sense: env.orig_problem.obj_sense,
                inc_min_obj: best_min,
            };
            apply_root_reduced_cost_fixing(&rc_in, &st.map, &mut iter.lp, dbg_better)
        } else {
            0
        };

        let mut prop_lb = iter.lp.col_lb.clone();
        let mut prop_ub = iter.lp.col_ub.clone();
        if rc_fixed > 0 && !fbbt.propagate_all(&st.reduced, &iter.lp, &mut prop_lb, &mut prop_ub) {
            paranoia_assert_node_not_pruned(dbg_better.is_some(), "root_rc_fbbt_pruned");
            st.metrics
                .profiler
                .record(ProfileComponent::RootRcFix, rc_mark);
            return Err(finish_root_rc_optimal(st));
        }

        let obj_fixed = run_root_obj_prop_step(
            env,
            st,
            iter,
            fbbt,
            (&mut prop_lb, &mut prop_ub),
            (best_min, rc_mark),
        )?;

        let fixed = rc_fixed + obj_fixed;
        if fixed == 0 {
            st.metrics
                .profiler
                .record(ProfileComponent::RootRcFix, rc_mark);
            break;
        }
        total_rc_fixed += fixed;
        st.root_rc_fixed_any = true;
        iter.lp.col_lb = prop_lb;
        iter.lp.col_ub = prop_ub;

        let rc_ok = resolve_rc_lp_step(env, st, iter, rc_pass, best_min, rem_total, rc_mark)?;
        if !rc_ok {
            break;
        }

        if restart_idx < MAX_ROOT_RESTARTS
            && total_rc_fixed >= 16
            && total_rc_fixed * 10 >= st.reduced.num_vars()
        {
            break;
        }
        if fixed >= 8
            && let Some(early) =
                run_rc_recut_and_rins(env, st, iter, fbbt, (rc_pass, best_min), cut_hook)
        {
            return Err(early);
        }
        if st
            .inc
            .min_obj
            .is_some_and(|bm| gap_closed(bm, st.root_min_dual))
        {
            return Err(finish_root_rc_optimal(st));
        }
    }
    ensure_root_conflict_graph(env, st, iter);
    Ok(total_rc_fixed)
}

fn finish_root_rc_optimal(st: &mut RootState<'_, '_>) -> Box<SearchOutput> {
    st.metrics.telemetry.search.nodes_pruned_bound += 1;
    Box::new(st.metrics.clone().finish(
        SolveStatus::Optimal,
        st.inc.orig_obj,
        st.inc.orig_obj,
        st.inc.orig_sol.take(),
        1,
        st.trace.events(),
    ))
}

fn ensure_root_conflict_graph(env: &RootEnv<'_>, st: &mut RootState<'_, '_>, iter: &RootIterData) {
    if st.conflict_graph.is_none() && env.config.toggles.is_enabled(Component::ObjProp) {
        st.conflict_graph = Some(build_global_conflict_graph(
            &st.reduced,
            &iter.lp,
            &st.init_conflicts,
        ));
    }
}

fn run_root_obj_prop_step(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &RootIterData,
    fbbt: &mut FbbtWork,
    prop_bounds: (&mut [f64], &mut [f64]),
    pass_ctx: (f64, ProfileMark),
) -> Result<usize, Box<SearchOutput>> {
    let (best_min, rc_mark) = pass_ctx;
    if !env.config.toggles.is_enabled(Component::ObjProp) {
        return Ok(0);
    }
    let Some(cutoff) = ObjCutoff::from_incumbent(best_min, env.obj_lattice, env.obj_is_integral)
    else {
        return Ok(0);
    };
    let (prop_lb, prop_ub) = prop_bounds;
    let graph = st
        .conflict_graph
        .get_or_insert_with(|| {
            build_global_conflict_graph(&st.reduced, &iter.lp, &st.init_conflicts)
        })
        .clone();
    let obj_prop = ObjPropModel::build(&iter.lp, prop_lb, prop_ub);
    let out = run_root_obj_and_clique_rounds(
        (&st.reduced, &iter.lp),
        &obj_prop,
        Some(graph.as_ref()),
        cutoff,
        (prop_lb, prop_ub),
        (fbbt, None),
        (ROOT_CLIQUE_MAX_PROBES, ROOT_CLIQUE_WORK_BUDGET),
    );
    st.metrics.telemetry.search.obj_prop_calls += out.calls;
    st.metrics.telemetry.search.obj_prop_tightenings += out.tightenings;
    let dbg_better = st
        .debug_sol
        .as_ref()
        .filter(|dbg| dbg.min_obj(env.orig_problem) < best_min - 1e-5);
    match out.status {
        ObjPropStatus::CutoffPruned => {
            paranoia_assert_node_not_pruned(dbg_better.is_some(), "root_obj_prop_cutoff_pruned");
            st.metrics
                .profiler
                .record(ProfileComponent::RootRcFix, rc_mark);
            st.metrics.telemetry.search.obj_prop_pruned += 1;
            st.metrics.telemetry.search.nodes_pruned_bound += 1;
            Err(Box::new(st.metrics.clone().finish(
                SolveStatus::Optimal,
                st.inc.orig_obj,
                st.inc.orig_obj,
                st.inc.orig_sol.take(),
                1,
                st.trace.events(),
            )))
        }
        ObjPropStatus::Feasible { cutoff_tightened } if cutoff_tightened => {
            if let Some(dbg) = dbg_better {
                dbg.check_reduced_bounds(
                    &st.map.reduced_to_orig,
                    prop_lb,
                    prop_ub,
                    "root_obj_prop_bounds",
                );
            }
            let count = (0..prop_lb.len())
                .filter(|&j| {
                    (prop_lb[j] - iter.lp.col_lb[j]).abs() > BOUND_TOL
                        || (prop_ub[j] - iter.lp.col_ub[j]).abs() > BOUND_TOL
                })
                .count();
            Ok(count)
        }
        ObjPropStatus::Feasible { .. } => Ok(0),
    }
}

fn resolve_rc_lp_step(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    rc_pass: u32,
    best_min: f64,
    rem_total: f64,
    rc_mark: ProfileMark,
) -> Result<bool, Box<SearchOutput>> {
    let lp_cfg = LpConfig {
        max_iters: env.budget.remaining_lp_iters(st.metrics.lp_iters, 20_000) as u64,
        time_limit_s: env.budget.lp_time_limit_s((rem_total * 0.2).min(0.4)),
        seed: env.config.seed.wrapping_add(u64::from(rc_pass) + 10),
        ..LpConfig::default()
    };
    let next_sol = iter.lp_solver.solve_with_bounds(
        &iter.lp.col_lb,
        &iter.lp.col_ub,
        Some(&iter.root_sol.basis),
        &lp_cfg,
    );
    st.metrics
        .profiler
        .record_lp_split(ProfileComponent::RootRcFix, rc_mark, &next_sol.telemetry);
    st.metrics.lp_iters += next_sol.iters;
    st.metrics
        .telemetry
        .lp
        .merge(&iter.lp_solver.take_telemetry());
    match next_sol.status {
        LpStatus::Infeasible => {
            st.metrics.telemetry.search.nodes_pruned_bound += 1;
            Err(Box::new(st.metrics.clone().finish(
                SolveStatus::Optimal,
                st.inc.orig_obj,
                st.inc.orig_obj,
                st.inc.orig_sol.take(),
                1,
                st.trace.events(),
            )))
        }
        LpStatus::Optimal => {
            iter.root_sol = next_sol;
            if is_integer_feasible(&iter.root_sol.primal, &iter.int_vars) {
                let mut polished = iter.root_sol.primal.clone();
                polish_reduced_solution(&st.reduced, &mut polished);
                let orig_vals = st.map.unmap_solution(&polished);
                st.inc.try_accept(
                    env.orig_problem,
                    orig_vals,
                    NodeId(0),
                    "root_rc:lp_integral",
                    env.budget,
                    st.trace,
                );
            }
            if let Some(db) = iter.root_sol.safe_dual_bound {
                let clamped = round_min_dual(
                    db.to_min(env.orig_problem.obj_sense).value(),
                    env.obj_is_integral,
                )
                .min(best_min);
                st.root_min_dual = st.root_min_dual.max(clamped);
                st.trace.record_dual_bound(
                    0,
                    st.root_min_dual,
                    iter.lp.to_orig_obj(st.root_min_dual),
                    env.budget.elapsed_secs(),
                );
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn run_rc_recut_and_rins(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    fbbt: &mut FbbtWork,
    pass_info: (u32, f64),
    cut_hook: &mut Option<CutHook<'_>>,
) -> Option<Box<SearchOutput>> {
    let (rc_pass, best_min) = pass_info;
    if let Some(early) = run_rc_recut(env, st, iter, fbbt, (rc_pass, best_min), cut_hook) {
        return Some(early);
    }
    run_rc_rins_dive(env, st, iter, rc_pass);
    None
}

fn run_rc_recut(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    fbbt: &mut FbbtWork,
    pass_info: (u32, f64),
    cut_hook: &mut Option<CutHook<'_>>,
) -> Option<Box<SearchOutput>> {
    let (rc_pass, best_min) = pass_info;
    let hook = cut_hook.as_mut()?;
    let c_t0 = Timer::start();
    let mut final_lp = None;
    let added = hook(&mut CutHookArgs {
        reduced: &st.reduced,
        map: &st.map,
        lp: &mut iter.lp,
        basis: &mut iter.root_sol.basis,
        primal: &iter.root_sol.primal,
        debug_sol: st.debug_sol.as_ref(),
        lp_iters: &mut st.metrics.lp_iters,
        telemetry: &mut st.metrics.telemetry,
        profiler: &mut st.metrics.profiler,
        best_root_cut_obj: &mut st.best_root_cut_obj,
        trace: st.trace,
        primal_orig: st.inc.orig_obj,
        is_secondary_pass: true,
        shadow: st.shadow.as_mut(),
        final_lp: &mut final_lp,
        cut_cache: &mut st.cut_cache,
        model_generation: st.model_generation,
        cur_inc_min_obj: st.inc.min_obj,
        use_cutoff_scope: true,
        root_lp_work: iter.root_lp_work,
        round_heur: None,
    });
    st.metrics.cuts_s += c_t0.elapsed_s();
    st.metrics.cuts_applied += added as u64;
    if added == 0 {
        if iter.lp_solver.shared_model().num_rows() != iter.lp.num_rows {
            fbbt.resize(iter.lp.num_rows);
            iter.lp_solver = DualSimplexSolver::new(&iter.lp, true);
        }
        return None;
    }
    fbbt.resize(iter.lp.num_rows);
    let after_c = if let Some(reused) = final_lp {
        iter.lp_solver = reused
            .solver
            .unwrap_or_else(|| DualSimplexSolver::new(&iter.lp, true));
        reused.solution
    } else {
        let lp_mark = ProfileMark::start();
        iter.lp_solver = DualSimplexSolver::new(&iter.lp, true);
        let rem2 = env.budget.remaining_secs();
        let cfg2 = LpConfig {
            max_iters: env.budget.remaining_lp_iters(st.metrics.lp_iters, 20_000) as u64,
            time_limit_s: env.budget.lp_time_limit_s((rem2 * 0.2).min(0.4)),
            seed: env.config.seed.wrapping_add(u64::from(rc_pass) + 50),
            ..LpConfig::default()
        };
        let sol = iter.lp_solver.solve_with_bounds(
            &iter.lp.col_lb,
            &iter.lp.col_ub,
            Some(&iter.root_sol.basis),
            &cfg2,
        );
        st.metrics.profiler.record_lp_split(
            ProfileComponent::CutLpResolve,
            lp_mark,
            &sol.telemetry,
        );
        st.metrics.lp_iters += sol.iters;
        st.metrics.drain_lp(&mut iter.lp_solver);
        sol
    };
    if matches!(after_c.status, LpStatus::Infeasible | LpStatus::DualCutoff) {
        st.metrics.telemetry.search.nodes_pruned_bound += 1;
        return Some(Box::new(st.metrics.clone().finish(
            SolveStatus::Optimal,
            st.inc.orig_obj,
            st.inc.orig_obj,
            st.inc.orig_sol.take(),
            1,
            st.trace.events(),
        )));
    }
    if after_c.status == LpStatus::Optimal {
        iter.root_sol = after_c;
        if let Some(db) = iter.root_sol.safe_dual_bound {
            let clamped = round_min_dual(
                db.to_min(env.orig_problem.obj_sense).value(),
                env.obj_is_integral,
            )
            .min(best_min);
            st.root_min_dual = st.root_min_dual.max(clamped);
            st.trace.record_dual_bound(
                0,
                st.root_min_dual,
                iter.lp.to_orig_obj(st.root_min_dual),
                env.budget.elapsed_secs(),
            );
        }
    }
    None
}

fn run_rc_rins_dive(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    rc_pass: u32,
) {
    if !env.config.enable_heuristics {
        return;
    }
    let Some(inc_sol) = st.inc.orig_sol.clone() else {
        return;
    };
    let rem3 = env.budget.remaining_secs();
    if rem3 <= 0.15 || env.budget.lp_iters_exceeded(st.metrics.lp_iters) {
        return;
    }
    let best_min_snap = st.inc.min_obj;
    run_timed_heuristic(
        Component::RinsDive,
        env.config.toggles.is_enabled(Component::RinsDive),
        &mut st.metrics,
        |iters| {
            let rctx = HeurCtx {
                orig_problem: env.orig_problem,
                reduced: &st.reduced,
                map: &st.map,
                lp: &iter.lp,
                cur_lb: &iter.lp.col_lb,
                cur_ub: &iter.lp.col_ub,
                lp_primal: &iter.root_sol.primal,
                basis: &iter.root_sol.basis,
                down_locks: &iter.down_locks,
                up_locks: &iter.up_locks,
                budget: env.budget.sub_budget((rem3 * 0.08).min(0.2)),
                seed: env.config.seed.wrapping_add(u64::from(rc_pass) + 200),
                best_min_obj: best_min_snap,
                max_repair_iters: 800,
            };
            try_rins_dive(&rctx, &mut iter.lp_solver, &inc_sol, iters)
        },
        |sol| {
            st.inc.try_accept(
                env.orig_problem,
                sol,
                NodeId(0),
                "root_rc:rins_dive",
                env.budget,
                st.trace,
            )
        },
    );
    st.metrics.drain_lp(&mut iter.lp_solver);
}

pub(super) fn try_root_restart(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lp: &LpProblem,
    total_rc_fixed: usize,
    restart_idx: u32,
) -> RestartAction {
    if !env.config.allow_submip
        || restart_idx >= MAX_ROOT_RESTARTS
        || total_rc_fixed < 16
        || total_rc_fixed * 10 < st.reduced.num_vars()
        || env.budget.remaining_secs() <= 0.25
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        return RestartAction::Proceed;
    }
    let Some(best_min) = st.inc.min_obj else {
        return RestartAction::Proceed;
    };
    if gap_closed(best_min, st.root_min_dual) {
        return RestartAction::Proceed;
    }

    let rp_mark = ProfileMark::start();
    let mut tightened = st.reduced.clone();
    for j in 0..tightened.num_vars() {
        tightened.vars[j].lb = lp.col_lb[j];
        tightened.vars[j].ub = lp.col_ub[j];
    }
    let sub_dbg = st
        .debug_sol
        .as_ref()
        .filter(|d| d.min_obj(env.orig_problem) < best_min - 1e-5)
        .map(|d| d.project(&st.map.reduced_to_orig));
    let re_pre = presolve_mip_with_options(
        &tightened,
        sub_dbg.as_ref(),
        env.budget,
        &env.config.toggles,
    );
    st.metrics
        .profiler
        .record(ProfileComponent::RootRestartPresolve, rp_mark);
    match re_pre.status {
        PresolveStatus::Infeasible => RestartAction::Finished(Box::new(st.metrics.clone().finish(
            SolveStatus::Optimal,
            st.inc.orig_obj,
            st.inc.orig_obj,
            st.inc.orig_sol.take(),
            1,
            st.trace.events(),
        ))),
        PresolveStatus::Solved => {
            if let Some(sub_sol) = re_pre.fixed_solution {
                let orig_vals = st.map.unmap_solution(&sub_sol);
                st.inc.try_accept(
                    env.orig_problem,
                    orig_vals,
                    NodeId(0),
                    "root_restart:presolve_fixed",
                    env.budget,
                    st.trace,
                );
            }
            RestartAction::Finished(Box::new(st.metrics.clone().finish(
                SolveStatus::Optimal,
                st.inc.orig_obj,
                st.inc.orig_obj,
                st.inc.orig_sol.take(),
                1,
                st.trace.events(),
            )))
        }
        PresolveStatus::Reduced => {
            if re_pre.reduced.num_vars() < st.reduced.num_vars() {
                apply_root_restart_model(st, re_pre);
                RestartAction::Restart
            } else {
                RestartAction::Proceed
            }
        }
    }
}

fn apply_root_restart_model(st: &mut RootState<'_, '_>, re_pre: crate::presolve::PresolveOutput) {
    let old_map = &st.map;
    let new_map = old_map.compose(&re_pre.map);
    if let (Some(cur_dbg), Some(re_dbg)) = (st.debug_sol.as_mut(), re_pre.debug_sol.as_ref()) {
        for &mid_j in &re_pre.map.reduced_to_orig {
            let orig_j = old_map.reduced_to_orig[mid_j];
            if let Some(&v) = re_dbg.values.get(mid_j)
                && let Some(slot) = cur_dbg.values.get_mut(orig_j)
            {
                *slot = v;
            }
        }
        let x_red: Vec<f64> = new_map
            .reduced_to_orig
            .iter()
            .map(|&orig_j| cur_dbg.values.get(orig_j).copied().unwrap_or(0.0))
            .collect();
        cur_dbg.set_orig_values(new_map.unmap_solution(&x_red));
    }
    st.map = new_map;
    st.reduced = re_pre.reduced;
    st.init_conflicts = re_pre.binary_conflicts;
    st.conflict_graph = None;
    st.model_generation = st.model_generation.wrapping_add(1);
    st.cut_cache.ensure_generation(st.model_generation, 0);
    if let Some(shadow) = st.shadow.as_mut() {
        shadow.reset_for_new_model();
    }
}
