//! Root reduced-cost fixing loop, post-fixing re-cuts, and true root restarts with re-presolve.

use crate::budget::Timer;
use crate::cuts::CutConfig;
use crate::cuts::dual_archive::{
    MultiDualRcFixInput, MultiDualRcOutcome, apply_multi_dual_root_rc_fixing,
};
use crate::index::NodeId;
use crate::lp::{DualSimplexSolver, LpConfig, LpStatus};
use crate::profiler::{ProfileComponent, ProfileMark};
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
use crate::search::root::{RootEnv, RootIterData, RootState, strictly_better_debug_sol};
use crate::search::root_local_mip::run_root_cuts_direct;
use crate::search::root_lp::fallback_post_cut_lp_solve;
use crate::search::root_reduction::{
    RootFixCounts, count_tightened_bounds, count_unfixed_all, count_unfixed_int,
    remap_restart_debug_sol, run_root_lp_probing, should_trigger_root_restart,
};
use crate::search::telemetry::{HeurRecordCtx, run_recorded_heuristic};
use crate::search::types::{SearchOutput, is_integer_feasible, round_min_dual, to_min_obj};
use crate::stats::HeurPhase;
use crate::toggles::Component;

pub(super) enum RestartAction {
    Restart,
    Proceed,
    Finished(Box<SearchOutput>),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OneShotGate {
    Pending,
    Done,
}

impl OneShotGate {
    #[inline]
    fn try_consume(&mut self) -> bool {
        if *self == Self::Pending {
            *self = Self::Done;
            true
        } else {
            false
        }
    }
}

enum RcLpStep {
    Continue,
    StopLoop,
    Finished(Box<SearchOutput>),
}

fn run_rc_multi_dual_step(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    best_min: f64,
    rc_mark: ProfileMark,
) -> Result<usize, Box<SearchOutput>> {
    let dbg_better = strictly_better_debug_sol(st.debug_sol.as_ref(), &st.inc, env.orig_problem);
    let rc_in = MultiDualRcFixInput {
        model_generation: st.cut.model_generation,
        reduced: &st.reduced,
        map: &st.map,
        orig_sense: env.orig_problem.obj_sense,
        min_obj_offset: st.inc.min_obj_offset(),
        inc_min_obj: best_min,
        current_sol: &iter.root_sol,
    };
    match apply_multi_dual_root_rc_fixing(
        &mut st.cut.dual_archive,
        &rc_in,
        &mut iter.lp,
        dbg_better,
    ) {
        MultiDualRcOutcome::Fathomed => {
            st.metrics
                .profiler
                .record(ProfileComponent::RootRcFix, rc_mark);
            Err(st.finish_root_bound_closed(&iter.lp, env.budget, true))
        }
        MultiDualRcOutcome::Fixed {
            current_fixed,
            extra_archived_fixed,
        } => {
            let total = current_fixed + extra_archived_fixed;
            st.metrics.telemetry.search.root_rc_fixings += total as u64;
            st.metrics.telemetry.search.root_rc_multi_dual_fixings += extra_archived_fixed as u64;
            Ok(total)
        }
    }
}

fn run_rc_pass_propagation(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    fbbt: &mut FbbtWork,
    pass_meta: (u32, u32, f64),
    probe_gate: &mut OneShotGate,
    rc_mark: ProfileMark,
) -> Result<(Vec<f64>, Vec<f64>, usize), Box<SearchOutput>> {
    let (restart_idx, rc_pass, best_min) = pass_meta;
    let pass_start_lb = iter.lp.col_lb.clone();
    let pass_start_ub = iter.lp.col_ub.clone();
    let rc_fixed = run_rc_multi_dual_step(env, st, iter, best_min, rc_mark)?;

    let mut prop_lb = iter.lp.col_lb.clone();
    let mut prop_ub = iter.lp.col_ub.clone();
    if rc_fixed > 0 && !fbbt.propagate_all(&st.reduced, &iter.lp, &mut prop_lb, &mut prop_ub) {
        paranoia_assert_node_not_pruned(
            st.strictly_better_debug_sol(env).is_some(),
            "root_rc_fbbt_pruned",
        );
        st.metrics
            .profiler
            .record(ProfileComponent::RootRcFix, rc_mark);
        return Err(st.finish_root_bound_closed(&iter.lp, env.budget, true));
    }

    run_root_obj_prop_step(env, st, iter, fbbt, (&mut prop_lb, &mut prop_ub), rc_mark)?;
    let mut pass_tightened =
        count_tightened_bounds(&pass_start_lb, &pass_start_ub, &prop_lb, &prop_ub);

    if pass_tightened == 0 {
        st.metrics
            .profiler
            .record(ProfileComponent::RootRcFix, rc_mark);
        if env.config.allows_submip() && restart_idx < MAX_ROOT_RESTARTS && probe_gate.try_consume()
        {
            let probe_fixed =
                run_root_lp_probing(env, st, iter, fbbt, (&mut prop_lb, &mut prop_ub), rc_pass)?;
            if probe_fixed > 0 {
                pass_tightened =
                    count_tightened_bounds(&pass_start_lb, &pass_start_ub, &prop_lb, &prop_ub);
            }
        }
    }
    Ok((prop_lb, prop_ub, pass_tightened))
}

pub(super) fn run_root_rc_fix_loop(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    fbbt: &mut FbbtWork,
    restart_idx: u32,
    cut_cfg: Option<&CutConfig>,
) -> Result<RootFixCounts, Box<SearchOutput>> {
    let initial_unfixed_vars = count_unfixed_all(&iter.lp.col_lb, &iter.lp.col_ub);
    let initial_unfixed_ints =
        count_unfixed_int(&iter.aux.int_vars, &iter.lp.col_lb, &iter.lp.col_ub);
    let mut counts = RootFixCounts {
        initial_unfixed_vars,
        initial_unfixed_ints,
        all_fixed: 0,
        int_fixed: 0,
        bounds_tightened: 0,
    };
    let mut probe_gate = OneShotGate::Pending;
    let mut recut_gate = OneShotGate::Pending;

    for rc_pass in 0..5u32 {
        let Some(best_min) = st.inc.min_obj() else {
            break;
        };
        if st.root_bound_fathoms()
            || env.budget.is_stopped()
            || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
            || iter.root_sol.status != LpStatus::Optimal
        {
            break;
        }
        let prev_int_fixed = counts.int_fixed;
        let rc_mark = ProfileMark::start();
        let (prop_lb, prop_ub, pass_tightened) = run_rc_pass_propagation(
            env,
            st,
            iter,
            fbbt,
            (restart_idx, rc_pass, best_min),
            &mut probe_gate,
            rc_mark,
        )?;
        if pass_tightened == 0 {
            break;
        }

        st.cut.root_rc_fixed_any = true;
        iter.lp.col_lb = prop_lb;
        iter.lp.col_ub = prop_ub;
        counts.bounds_tightened += pass_tightened;
        counts.all_fixed = initial_unfixed_vars
            .saturating_sub(count_unfixed_all(&iter.lp.col_lb, &iter.lp.col_ub));
        counts.int_fixed = initial_unfixed_ints.saturating_sub(count_unfixed_int(
            &iter.aux.int_vars,
            &iter.lp.col_lb,
            &iter.lp.col_ub,
        ));
        let pass_int_fixed = counts.int_fixed.saturating_sub(prev_int_fixed);

        match resolve_rc_lp_step(env, st, iter, rc_pass, best_min, rc_mark) {
            RcLpStep::Continue => {}
            RcLpStep::StopLoop => break,
            RcLpStep::Finished(out) => return Err(out),
        }
        if st.root_bound_fathoms() {
            return Err(st.finish_root_bound_closed(&iter.lp, env.budget, false));
        }
        if restart_idx < MAX_ROOT_RESTARTS
            && should_trigger_root_restart(counts, restart_idx, iter.root_lp_work)
        {
            break;
        }
        if (pass_int_fixed >= 8 || pass_tightened >= 16)
            && recut_gate.try_consume()
            && let Some(early) =
                run_rc_recut_and_rins(env, st, iter, fbbt, (rc_pass, best_min), cut_cfg)
        {
            return Err(early);
        }
        if st.root_bound_fathoms() {
            return Err(st.finish_root_bound_closed(&iter.lp, env.budget, false));
        }
    }
    if st.cut.conflict_graph.is_none() && env.config.toggles.is_enabled(Component::ObjProp) {
        st.cut.conflict_graph = Some(build_global_conflict_graph(
            &st.reduced,
            &iter.lp,
            &st.init_conflicts,
        ));
    }
    Ok(counts)
}

fn run_root_obj_prop_step(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &RootIterData,
    fbbt: &mut FbbtWork,
    prop_bounds: (&mut [f64], &mut [f64]),
    rc_mark: ProfileMark,
) -> Result<(), Box<SearchOutput>> {
    if !env.config.toggles.is_enabled(Component::ObjProp) {
        return Ok(());
    }
    let Some(cutoff) = st
        .inc
        .primal_bound()
        .and_then(|pb| ObjCutoff::from_primal_bound(pb, env.obj_lattice, env.obj_is_integral))
    else {
        return Ok(());
    };
    let (prop_lb, prop_ub) = prop_bounds;
    let graph = st
        .cut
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
    let dbg_better = st.strictly_better_debug_sol(env);
    match out.status {
        ObjPropStatus::CutoffPruned => {
            paranoia_assert_node_not_pruned(dbg_better.is_some(), "root_obj_prop_cutoff_pruned");
            st.metrics
                .profiler
                .record(ProfileComponent::RootRcFix, rc_mark);
            st.metrics.telemetry.search.obj_prop_pruned += 1;
            Err(st.finish_root_bound_closed(&iter.lp, env.budget, true))
        }
        ObjPropStatus::Feasible { cutoff_tightened } => {
            if cutoff_tightened && let Some(dbg) = dbg_better {
                dbg.check_reduced_bounds(
                    &st.map.reduced_to_orig,
                    prop_lb,
                    prop_ub,
                    "root_obj_prop_bounds",
                );
            }
            Ok(())
        }
    }
}

fn resolve_rc_lp_step(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    rc_pass: u32,
    best_min: f64,
    rc_mark: ProfileMark,
) -> RcLpStep {
    let lp_cfg = LpConfig {
        max_iters: env.budget.remaining_lp_iters(st.metrics.lp_iters, 20_000) as u64,
        time_limit_s: env.budget.lp_time_limit_s(f64::INFINITY),
        seed: env.config.seed.wrapping_add(u64::from(rc_pass) + 10),
        ..LpConfig::default()
    };
    let next_sol = iter.aux.lp_solver.solve_with_bounds(
        &iter.lp.col_lb,
        &iter.lp.col_ub,
        Some(&iter.root_sol.basis),
        &lp_cfg,
    );
    st.metrics
        .profiler
        .record_lp_split(ProfileComponent::RootRcFix, rc_mark, &next_sol.telemetry);
    st.metrics.lp_iters += next_sol.iters;
    st.metrics.drain_lp(&mut iter.aux.lp_solver);
    match next_sol.status {
        LpStatus::Infeasible => {
            RcLpStep::Finished(st.finish_root_bound_closed(&iter.lp, env.budget, true))
        }
        LpStatus::Optimal => {
            st.accept_root_lp_sol(iter, next_sol);
            if is_integer_feasible(&iter.root_sol.primal, &iter.aux.int_vars) {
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
            st.record_cutoff_safe_dual(env, &iter.lp, iter.root_sol.safe_dual_bound, best_min);
            RcLpStep::Continue
        }
        LpStatus::NumericalError
        | LpStatus::Unbounded
        | LpStatus::TimeLimit
        | LpStatus::IterationLimit
        | LpStatus::DualCutoff => RcLpStep::StopLoop,
    }
}

fn run_rc_recut_and_rins(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    fbbt: &mut FbbtWork,
    pass_info: (u32, f64),
    cut_cfg: Option<&CutConfig>,
) -> Option<Box<SearchOutput>> {
    let (rc_pass, best_min) = pass_info;
    if let Some(early) = run_rc_recut(env, st, iter, fbbt, (rc_pass, best_min), cut_cfg) {
        return Some(early);
    }
    if st.root_bound_fathoms() {
        return Some(st.finish_root_bound_closed(&iter.lp, env.budget, false));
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
    cut_cfg: Option<&CutConfig>,
) -> Option<Box<SearchOutput>> {
    let (rc_pass, best_min) = pass_info;
    let cut_cfg = cut_cfg?;
    let c_t0 = Timer::start();
    let mut final_lp = None;
    let cut_dbg = st.strictly_better_debug_sol(env).cloned();
    let added = run_root_cuts_direct(
        cut_cfg,
        st,
        iter,
        cut_dbg.as_ref(),
        (true, None, true),
        &mut final_lp,
        None,
    );
    st.metrics.cuts_s += c_t0.elapsed_s();
    st.metrics.cuts_applied += added as u64;
    if added == 0 {
        if iter.aux.lp_solver.shared_model().num_rows() != iter.lp.num_rows {
            fbbt.resize(iter.lp.num_rows);
            iter.aux.lp_solver = DualSimplexSolver::new(&iter.lp, true);
        }
        return None;
    }
    fbbt.resize(iter.lp.num_rows);
    let after_c = if let Some(reused) = final_lp {
        iter.aux.lp_solver = reused
            .solver
            .unwrap_or_else(|| DualSimplexSolver::new(&iter.lp, true));
        reused.solution
    } else {
        let seed = env.config.seed.wrapping_add(u64::from(rc_pass) + 50);
        let (solver, sol) = fallback_post_cut_lp_solve(env, st, iter, seed, Some(20_000));
        iter.aux.lp_solver = solver;
        sol
    };
    handle_rc_recut_lp_result(env, st, iter, after_c, best_min)
}

fn handle_rc_recut_lp_result(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    after_c: crate::lp::LpSolution,
    best_min: f64,
) -> Option<Box<SearchOutput>> {
    match after_c.status {
        LpStatus::Infeasible => Some(st.finish_root_bound_closed(&iter.lp, env.budget, true)),
        LpStatus::DualCutoff => {
            if let Some(db_min) = st.safe_dual_fathoms(env, after_c.safe_dual_bound) {
                let clamped = round_min_dual(db_min, env.obj_is_integral).min(best_min);
                st.dual.min_dual = st.dual.min_dual.max(clamped);
                st.record_certified_root_dual(env, after_c.safe_dual_bound, true);
                return Some(st.finish_root_bound_closed(&iter.lp, env.budget, false));
            }
            None
        }
        LpStatus::Optimal => {
            st.accept_root_lp_sol(iter, after_c);
            st.record_cutoff_safe_dual(env, &iter.lp, iter.root_sol.safe_dual_bound, best_min);
            None
        }
        LpStatus::NumericalError
        | LpStatus::Unbounded
        | LpStatus::TimeLimit
        | LpStatus::IterationLimit => None,
    }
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
    let Some(inc_sol) = st.inc.clone_orig_sol() else {
        return;
    };
    if env.budget.is_stopped() || env.budget.lp_iters_exceeded(st.metrics.lp_iters) {
        return;
    }
    let work_cap = crate::search::root_heuristics::root_heur_work_cap(iter.root_lp_work, 2);
    let best_min_snap = st.inc.min_obj();
    let dual = st
        .dual
        .min_dual
        .is_finite()
        .then(|| iter.lp.to_orig_obj(st.dual.min_dual));
    let hctx = HeurRecordCtx::root(HeurPhase::RootPostCut, st.inc.orig_obj(), dual);
    let _work_guard = crate::work::WorkStopGuard::new(work_cap);
    run_recorded_heuristic(
        Component::RinsDive,
        env.config.toggles.is_enabled(Component::RinsDive),
        hctx,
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
                budget: env.budget.sub_budget_with_work(f64::INFINITY, work_cap),
                seed: env.config.seed.wrapping_add(u64::from(rc_pass) + 200),
                best_min_obj: best_min_snap,
                max_repair_iters: 800,
            };
            try_rins_dive(&rctx, &mut iter.aux.lp_solver, &inc_sol, iters)
        },
        |sol| {
            st.inc.try_accept_obj(
                env.orig_problem,
                sol,
                NodeId(0),
                "root_rc:rins_dive",
                env.budget,
                st.trace,
            )
        },
    );
    st.metrics.drain_lp(&mut iter.aux.lp_solver);
}

pub(super) fn apply_root_restart_model(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    re_pre: crate::presolve::PresolveOutput,
) {
    let new_map = st.map.compose(&re_pre.map);
    st.debug_sol = remap_restart_debug_sol(st.debug_sol.as_ref(), &st.map, &new_map, &re_pre);
    st.map = new_map;
    st.reduced = re_pre.reduced;
    st.cut.block_proj_cert = None;
    st.inc.set_min_obj_offset(to_min_obj(
        env.orig_problem.obj_sense,
        st.reduced.obj_offset,
    ));
    st.refresh_reduced_obj_lattice(env);
    st.init_conflicts = re_pre.binary_conflicts;
    let cut = &mut st.cut;
    cut.conflict_graph = None;
    cut.model_generation = cut.model_generation.wrapping_add(1);
    cut.cut_cache.ensure_generation(cut.model_generation, 0);
    cut.dual_archive
        .ensure_generation(cut.model_generation, st.reduced.num_vars());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::Budget;
    use crate::lp::{LpMethod, LpProblem};
    use crate::presolve::{PresolveMap, PresolveOutput, PresolveStats, PresolveStatus};
    use crate::problem::{MipProblem, ObjSense, VarType, Variable};
    use crate::search::telemetry::{IncumbentTracker, SearchMetrics};
    use crate::search::types::SearchConfig;
    use crate::toggles::SolverToggles;
    use crate::trace_log::TraceLog;

    fn dummy_restart_output(kept: Variable) -> PresolveOutput {
        PresolveOutput {
            status: PresolveStatus::Reduced,
            reduced: MipProblem::new(
                "restart_after".to_string(),
                "obj".to_string(),
                ObjSense::Minimize,
                0.0,
                vec![kept],
                Vec::new(),
            ),
            map: PresolveMap {
                orig_num_vars: 2,
                reduced_to_orig: vec![1],
                fixed_values: vec![Some(0.0), None],
                postsolve_ops: Vec::new(),
            },
            fixed_solution: None,
            orig_lb: vec![0.0, 0.0],
            orig_ub: vec![0.0, 1.0],
            stats: PresolveStats::default(),
            debug_sol: None,
            binary_conflicts: Vec::new(),
            block_proj_cert: None,
        }
    }

    #[test]
    fn root_restart_bumps_model_generation_and_clears_dual_archive() {
        let bin = |name: &str, obj: f64| Variable {
            name: name.to_string(),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj,
        };
        let orig = MipProblem::new(
            "restart_invalidation".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![bin("x0", 5.0), bin("x1", 3.0)],
            Vec::new(),
        );
        let cfg = SearchConfig {
            time_limit_s: 5.0,
            seed: 42,
            threads: 1,
            verbosity: crate::search::SearchVerbosity::Quiet,
            enable_strong_branching: false,
            enable_heuristics: false,
            max_nodes: None,
            role: crate::search::SearchRole::SubMip,
            toggles: SolverToggles::default(),
            lp_method: LpMethod::DualSimplex,
            initial_primal_cutoff: None,
            ..SearchConfig::default()
        };
        let env = RootEnv {
            orig_problem: &orig,
            config: &cfg,
            debug_sol: None,
            budget: Budget::unbounded(),
            obj_is_integral: true,
            obj_lattice: None,
        };
        let lp = LpProblem::from_mip(&orig, None, None);
        let sol = DualSimplexSolver::new(&lp, true).solve_with_bounds(
            &lp.col_lb,
            &lp.col_ub,
            None,
            &LpConfig::default(),
        );
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!(sol.safe_dual_bound.is_some());

        let mut trace = TraceLog::default();
        let mut st = RootState {
            reduced: orig.clone(),
            map: PresolveMap {
                orig_num_vars: 2,
                reduced_to_orig: vec![0, 1],
                fixed_values: vec![None; 2],
                postsolve_ops: Vec::new(),
            },
            init_conflicts: Vec::new(),
            inc: IncumbentTracker::default(),
            metrics: SearchMetrics::start(),
            trace: &mut trace,
            dual: crate::search::root::RootDualState {
                min_dual: f64::NEG_INFINITY,
                obj_lattice: None,
                certified_min_dual: None,
            },
            debug_sol: None,
            cut: crate::search::root::RootCutDualState::new(true, None),
        };
        assert!(matches!(
            st.cut
                .dual_archive
                .try_record(st.cut.model_generation, &st.reduced, &lp, &sol),
            crate::cuts::dual_archive::RecordOutcome::Stored(_)
        ));
        assert_eq!(st.cut.dual_archive.len(), 1);

        apply_root_restart_model(&env, &mut st, dummy_restart_output(orig.vars[1].clone()));
        assert_eq!(st.cut.model_generation, 1);
        assert!(st.cut.dual_archive.is_empty());
    }

    #[test]
    fn root_restart_trigger_handles_mixed_integer_and_pure_integer_thresholds() {
        let mk = |initial_unfixed_vars, initial_unfixed_ints, all_fixed, int_fixed| RootFixCounts {
            initial_unfixed_vars,
            initial_unfixed_ints,
            all_fixed,
            int_fixed,
            bounds_tightened: all_fixed,
        };
        assert!(!should_trigger_root_restart(mk(100, 100, 15, 15), 0, 1_000));
        assert!(should_trigger_root_restart(mk(160, 160, 16, 16), 0, 1_000));
        assert!(should_trigger_root_restart(
            mk(2_000, 300, 40, 40),
            0,
            1_000
        ));
        assert!(should_trigger_root_restart(
            mk(12_414, 6_173, 1_235, 1_235),
            0,
            1_000
        ));
        assert!(!should_trigger_root_restart(
            mk(2_500, 1_250, 88, 88),
            0,
            1_000
        ));
        assert!(should_trigger_root_restart(
            mk(2_500, 1_250, 160, 160),
            0,
            1_000
        ));
    }
}
