//! Root-node solve pipeline: pre-LP Feasibility Jump, root LP, cuts, and handoff to B&B.

use crate::budget::{Budget, Timer};
use crate::conflict_graph::BinaryConflictGraph;
use crate::cuts::{RootCutCache, ShadowCutPool};
use crate::index::NodeId;
use crate::lp::{DualSimplexSolver, LpConfig, LpProblem, LpSolution, LpStatus};
use crate::paranoia::DebugSolution;
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, VarType};
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::search::fbbt::FbbtWork;
use crate::search::feas_jump::{FeasJumpConfig, try_feasibility_jump};
use crate::search::leaf::try_finish_integral_root;
use crate::search::root_heuristics::{run_pre_cut_heuristics, run_root_heuristics_phase};
use crate::search::root_local_mip::{
    run_pre_lp_cdsearch, run_pre_lp_local_mip, run_pre_lp_packing_heur,
    try_finish_pre_lp_trivial_optimal,
};
use crate::search::root_lp::{
    finish_root_dual_cutoff, finish_root_infeasible, finish_root_lp_stopped,
    resolve_unbounded_root_lp, solve_root_lp_dispatch,
};
use crate::search::root_rc::{RestartAction, run_root_rc_fix_loop, try_root_restart};
use crate::search::root_round_heur::{InterRoundHeurParams, InterRoundHeurView};
use crate::search::symmetry::{SymmetryData, detect_and_apply_root_symmetry};
use crate::search::telemetry::{SearchMetrics, run_timed_heuristic};
use crate::search::types::{
    CutHook, CutHookArgs, IncumbentTracker, ObjLattice, SearchConfig, SearchOutput, SearchProblem,
    compute_var_locks, gap_closed, round_min_dual, to_min_obj,
};
use crate::stats::{SolveStatus, TraceEvent};
use crate::toggles::Component;
use crate::trace_log::TraceLog;
use std::sync::Arc;

/// Prepared root state handed off to the main B&B tree when root processing doesn't terminate early.
pub(super) struct RootReady {
    pub(super) reduced: MipProblem,
    pub(super) map: PresolveMap,
    pub(super) init_conflicts: Vec<(usize, bool, usize, bool)>,
    pub(super) lp: LpProblem,
    pub(super) lp_solver: DualSimplexSolver,
    pub(super) root_sol: LpSolution,
    pub(super) int_vars: Vec<usize>,
    pub(super) down_locks: Vec<u32>,
    pub(super) up_locks: Vec<u32>,
    pub(super) has_continuous: bool,
    pub(super) fbbt: FbbtWork,
    pub(super) symmetry: SymmetryData,
    pub(super) root_min_dual: f64,
    pub(super) inc: IncumbentTracker,
    pub(super) metrics: SearchMetrics,
    pub(super) debug_sol: Option<DebugSolution>,
    pub(super) root_rc_fixed_any: bool,
    pub(super) shadow: Option<ShadowCutPool>,
    pub(super) cut_cache: RootCutCache,
    pub(super) conflict_graph: Option<Arc<BinaryConflictGraph>>,
}

impl RootReady {
    fn from_state(st: RootState<'_, '_>, iter: RootIterData, fbbt: FbbtWork) -> Self {
        Self {
            reduced: st.reduced,
            map: st.map,
            init_conflicts: st.init_conflicts,
            lp: iter.lp,
            lp_solver: iter.lp_solver,
            root_sol: iter.root_sol,
            int_vars: iter.int_vars,
            down_locks: iter.down_locks,
            up_locks: iter.up_locks,
            has_continuous: iter.has_continuous,
            fbbt,
            symmetry: iter.symmetry,
            root_min_dual: st.root_min_dual,
            inc: st.inc,
            metrics: st.metrics,
            debug_sol: st.debug_sol,
            root_rc_fixed_any: st.root_rc_fixed_any,
            shadow: st.shadow,
            cut_cache: st.cut_cache,
            conflict_graph: st.conflict_graph,
        }
    }
}

pub(super) enum RootOutcome {
    Finished(Box<SearchOutput>),
    Ready(Box<RootReady>),
}

/// Shared read-only configuration for root processing.
pub(super) struct RootEnv<'a> {
    pub(super) orig_problem: &'a MipProblem,
    pub(super) config: &'a SearchConfig,
    pub(super) debug_sol: Option<&'a DebugSolution>,
    pub(super) budget: Budget,
    pub(super) obj_is_integral: bool,
    pub(super) obj_lattice: Option<ObjLattice>,
}

pub(super) struct RootState<'a, 'b> {
    pub(super) reduced: MipProblem,
    pub(super) map: PresolveMap,
    pub(super) init_conflicts: Vec<(usize, bool, usize, bool)>,
    pub(super) inc: IncumbentTracker,
    pub(super) metrics: SearchMetrics,
    pub(super) trace: &'a mut TraceLog<'b>,
    pub(super) root_min_dual: f64,
    pub(super) best_root_cut_obj: f64,
    pub(super) debug_sol: Option<DebugSolution>,
    pub(super) root_rc_fixed_any: bool,
    pub(super) shadow: Option<ShadowCutPool>,
    pub(super) model_generation: u64,
    pub(super) cut_cache: RootCutCache,
    pub(super) conflict_graph: Option<Arc<BinaryConflictGraph>>,
}

pub(super) struct RootIterData {
    pub(super) lp: LpProblem,
    pub(super) lean_lp: LpProblem,
    pub(super) lean_solver: DualSimplexSolver,
    pub(super) lp_solver: DualSimplexSolver,
    pub(super) root_sol: LpSolution,
    pub(super) int_vars: Vec<usize>,
    pub(super) down_locks: Vec<u32>,
    pub(super) up_locks: Vec<u32>,
    pub(super) has_continuous: bool,
    pub(super) symmetry: SymmetryData,
    pub(super) root_lp_work: u64,
    pub(super) pre_cut_primal: Option<Vec<f64>>,
    pub(super) rins_two_round_ran: bool,
}

fn paranoia_check_root_state(
    env: &RootEnv<'_>,
    st: &RootState<'_, '_>,
    lp: &LpProblem,
    check_dual: bool,
    context: &str,
) {
    if let Some(dbg) = st.debug_sol.as_ref()
        && st
            .inc
            .min_obj
            .is_none_or(|bm| dbg.min_obj(env.orig_problem) < bm - 1e-5)
    {
        dbg.check_lp_feasible(&st.map.reduced_to_orig, lp, context);
        if check_dual {
            dbg.check_min_dual(env.orig_problem, st.root_min_dual, "root_min_dual");
        }
    }
}

fn init_root_state<'a, 'b>(
    env: &RootEnv<'_>,
    prob: SearchProblem<'_>,
    trace: &'a mut TraceLog<'b>,
) -> RootState<'a, 'b> {
    RootState {
        reduced: prob.reduced.clone(),
        map: prob.map.clone(),
        init_conflicts: prob.initial_conflicts.to_vec(),
        inc: IncumbentTracker::default(),
        metrics: SearchMetrics::start(),
        trace,
        root_min_dual: f64::NEG_INFINITY,
        best_root_cut_obj: f64::NEG_INFINITY,
        debug_sol: env.debug_sol.cloned(),
        root_rc_fixed_any: false,
        shadow: env.config.shadow_cut_pool.then(ShadowCutPool::new),
        model_generation: 0,
        cut_cache: RootCutCache::default(),
        conflict_graph: None,
    }
}

/// Runs the root-node loop (including up to `MAX_ROOT_RESTARTS` re-presolve restarts).
pub(super) fn solve_root_with_restarts(
    env: &RootEnv<'_>,
    prob: SearchProblem<'_>,
    trace: &mut TraceLog<'_>,
    mut cut_hook: Option<CutHook<'_>>,
) -> RootOutcome {
    let mut st = init_root_state(env, prob, trace);

    let finish_root = |shadow: Option<ShadowCutPool>, mut out: Box<SearchOutput>| {
        out.telemetry.shadow_cuts = shadow.map(ShadowCutPool::into_report);
        RootOutcome::Finished(out)
    };

    let mut restart_idx = 0u32;
    loop {
        let mut iter = match solve_root_lp_phase(env, &mut st, restart_idx) {
            Ok(d) => d,
            Err(out) => return finish_root(st.shadow, out),
        };

        run_pre_cut_heuristics(env, &mut st, &mut iter, restart_idx);

        if let Some(early) =
            apply_root_cuts_phase(env, &mut st, &mut iter, restart_idx, &mut cut_hook)
        {
            return finish_root(st.shadow, early);
        }

        let this_min_dual = round_min_dual(
            iter.root_sol.safe_dual_bound.map_or_else(
                || to_min_obj(env.orig_problem.obj_sense, iter.root_sol.obj_value) - 1e-6,
                |orig_db| orig_db.to_min(env.orig_problem.obj_sense).value(),
            ),
            env.obj_is_integral,
        );
        let valid_min_dual = match (restart_idx > 0, st.inc.min_obj) {
            (true, Some(bm)) => this_min_dual.min(bm),
            _ => this_min_dual,
        };
        st.root_min_dual = st.root_min_dual.max(valid_min_dual);
        paranoia_check_root_state(env, &st, &iter.lp, true, "root_after_cuts");

        let orig_dual = iter.lp.to_orig_obj(st.root_min_dual);
        if restart_idx == 0 {
            st.trace.push(TraceEvent::RootBound {
                dual_bound: orig_dual,
                elapsed_s: env.budget.elapsed_secs(),
            });
            st.trace.seed_dual_bound(st.root_min_dual);
        } else {
            st.trace
                .record_dual_bound(0, st.root_min_dual, orig_dual, env.budget.elapsed_secs());
        }

        if env.config.enable_heuristics {
            run_root_heuristics_phase(env, &mut st, &mut iter, restart_idx);
        }

        if let Some(best_min) = st.inc.min_obj
            && gap_closed(best_min, st.root_min_dual)
        {
            st.metrics.telemetry.search.nodes_pruned_bound += 1;
            return finish_root(
                st.shadow,
                Box::new(st.metrics.finish(
                    SolveStatus::Optimal,
                    st.inc.orig_obj,
                    st.inc.orig_obj,
                    st.inc.orig_sol,
                    1,
                    st.trace.events(),
                )),
            );
        }

        let mut fbbt = FbbtWork::new(iter.lp.num_rows);
        let total_rc_fixed = match run_root_rc_fix_loop(
            env,
            &mut st,
            &mut iter,
            &mut fbbt,
            restart_idx,
            &mut cut_hook,
        ) {
            Ok(fixed) => fixed,
            Err(out) => return finish_root(st.shadow, out),
        };
        st.root_rc_fixed_any |= total_rc_fixed > 0;
        match try_root_restart(env, &mut st, &iter.lp, total_rc_fixed, restart_idx) {
            RestartAction::Restart => {
                restart_idx += 1;
                st.metrics.telemetry.search.root_restarts += 1;
            }
            RestartAction::Finished(out) => return finish_root(st.shadow, out),
            RestartAction::Proceed => {
                paranoia_check_root_state(env, &st, &iter.lp, false, "root_handoff_to_bnb");
                return RootOutcome::Ready(Box::new(RootReady::from_state(st, iter, fbbt)));
            }
        }
    }
}

fn solve_root_lp_phase(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    restart_idx: u32,
) -> Result<RootIterData, Box<SearchOutput>> {
    let setup_mark = ProfileMark::start();
    let n = st.reduced.num_vars();
    let mut lp = LpProblem::from_mip(&st.reduced, None, None);
    crate::work::add((lp.num_rows + lp.num_cols + lp.row_vals.len()).max(1) as u64);
    st.metrics
        .profiler
        .record(ProfileComponent::RootSetup, setup_mark);
    let symmetry = if env.config.toggles.is_enabled(Component::Symmetry) {
        let sym_mark = ProfileMark::start();
        let sym_res = detect_and_apply_root_symmetry(
            &st.reduced,
            &mut lp,
            &st.map,
            st.debug_sol.as_ref(),
            &mut st.init_conflicts,
        );
        st.metrics
            .profiler
            .record(ProfileComponent::SymmetryProp, sym_mark);
        let Ok(sym) = sym_res else {
            return Err(finish_root_infeasible(st, restart_idx));
        };
        sym
    } else {
        SymmetryData::default()
    };
    let setup2_mark = ProfileMark::start();
    let lean_lp = lp.clone();
    let int_vars: Vec<usize> = (0..n)
        .filter(|&j| {
            matches!(
                st.reduced.vars[j].var_type,
                VarType::Binary | VarType::Integer
            )
        })
        .collect();
    let has_continuous = int_vars.len() < n;
    let (down_locks, up_locks) = compute_var_locks(&lp);
    st.metrics
        .profiler
        .record(ProfileComponent::RootSetup, setup2_mark);

    if restart_idx == 0 {
        run_pre_lp_packing_heur(env, st);
        run_pre_lp_feas_jump(env, st, &lean_lp, &int_vars);
        run_pre_lp_local_mip(env, st, &lean_lp, &int_vars);
        run_pre_lp_cdsearch(env, st, &lean_lp, &int_vars);
        if let Some(early) = try_finish_pre_lp_trivial_optimal(env, st, &lean_lp) {
            return Err(early);
        }
    }

    let root_work0 = crate::work::current();
    let root_t0 = Timer::start();
    let seed = env.config.seed.wrapping_add(u64::from(restart_idx) * 1009);
    let (lean_solver, mut root_sol) = solve_root_lp_dispatch(env, st, &lean_lp, seed);
    st.metrics.root_lp_s += root_t0.elapsed_s();
    let root_lp_work = crate::work::current().saturating_sub(root_work0);

    match root_sol.status {
        LpStatus::Infeasible => return Err(finish_root_infeasible(st, restart_idx)),
        LpStatus::Unbounded => {
            return Err(Box::new(resolve_unbounded_root_lp(env, st, &lp, &int_vars)));
        }
        LpStatus::TimeLimit | LpStatus::IterationLimit | LpStatus::NumericalError => {
            return Err(finish_root_lp_stopped(env, st, &lp, &root_sol));
        }
        LpStatus::DualCutoff => return Err(finish_root_dual_cutoff(st, &lp, &root_sol)),
        LpStatus::Optimal => {
            if restart_idx == 0 {
                st.metrics.telemetry.root_lp_bound = Some(root_sol.obj_value);
                st.metrics.telemetry.search.root_bound_before_cuts = Some(root_sol.obj_value);
            }
        }
    }

    if let Some(early) =
        try_finish_integral_root(env, st, &lp, &mut root_sol, &int_vars, (restart_idx, 0.0))
    {
        return Err(early);
    }

    let lp_solver = lean_solver.clone();
    let t = &env.config.toggles;
    let pre_cut_primal = (t.is_enabled(Component::RinsTwoRound)
        && t.rins_two_round_config().use_pre_cut_lp)
        .then(|| root_sol.primal.clone());
    Ok(RootIterData {
        lp,
        lean_lp,
        lean_solver,
        lp_solver,
        root_sol,
        int_vars,
        down_locks,
        up_locks,
        has_continuous,
        symmetry,
        root_lp_work,
        pre_cut_primal,
        rins_two_round_ran: false,
    })
}

/// Structural gate for running LP-free Feasibility Jump before the root LP solve.
///
/// Targets presolved MILPs whose basis factorization or matrix density can make the root LP
/// expensive while keeping zero overhead on small/fast instances and pure LPs.
const fn should_run_pre_lp_feas_jump(
    num_rows: usize,
    num_cols: usize,
    nnz: usize,
    num_int_vars: usize,
) -> bool {
    if num_int_vars == 0 {
        return false;
    }
    num_rows >= 4_000
        || (num_rows >= 1_500 && (nnz >= 15_000 || num_cols >= 8_000))
        || (num_rows >= 1_000 && nnz >= 40_000)
}

/// Deterministic two-start `(seed_offset, max_work_ops)` schedule for pre-LP Feasibility Jump.
///
/// Start 0 runs a compact nnz-scaled budget so both internal restarts (cost-directed and neutral)
/// finish well inside the pre-LP wall cap even on 50k–100k row models. If no verified incumbent
/// is found and time remains, Start 1 runs a deeper trajectory with an independent seed.
fn pre_lp_feas_jump_schedule(nnz: usize) -> [(u64, u64); 2] {
    let n = nnz as u64;
    [
        (701, n.saturating_mul(100).clamp(750_000, 10_000_000)),
        (1409, n.saturating_mul(250).clamp(1_500_000, 28_000_000)),
    ]
}

fn run_pre_lp_feas_jump(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lean_lp: &LpProblem,
    int_vars: &[usize],
) {
    if !env.config.enable_heuristics
        || !env.config.allow_submip
        || !env.config.toggles.is_enabled(Component::FeasJump)
        || st.inc.min_obj.is_some()
        || !should_run_pre_lp_feas_jump(
            lean_lp.num_rows,
            lean_lp.num_cols,
            lean_lp.row_vals.len(),
            int_vars.len(),
        )
    {
        return;
    }
    let rem = env.budget.remaining_secs();
    if rem <= 0.5 {
        return;
    }
    let cap_s = (rem * 0.06).min(0.30);
    let pre_lp_budget = env.budget.sub_budget(cap_s);
    for (seed_offset, max_work_ops) in pre_lp_feas_jump_schedule(lean_lp.row_vals.len()) {
        if st.inc.min_obj.is_some() || pre_lp_budget.is_time_exceeded() {
            break;
        }
        let best_min_snap = st.inc.min_obj;
        run_timed_heuristic(
            Component::FeasJump,
            true,
            &mut st.metrics,
            |iters| {
                try_feasibility_jump(
                    env.orig_problem,
                    &st.reduced,
                    &st.map,
                    lean_lp,
                    None,
                    None,
                    FeasJumpConfig {
                        max_work_ops,
                        budget: pre_lp_budget,
                        seed: env.config.seed.wrapping_add(seed_offset),
                        best_min_obj: best_min_snap,
                    },
                    iters,
                )
            },
            |sol| {
                st.inc.try_accept(
                    env.orig_problem,
                    sol,
                    NodeId(0),
                    "root_pre_lp:feas_jump",
                    env.budget,
                    st.trace,
                )
            },
        );
    }
}

fn apply_root_cuts_phase(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
    cut_hook: &mut Option<CutHook<'_>>,
) -> Option<Box<SearchOutput>> {
    let cuts_t0 = Timer::start();
    let Some(hook) = cut_hook.as_mut() else {
        if restart_idx == 0 {
            st.metrics.telemetry.search.root_bound_after_cuts = Some(iter.root_sol.obj_value);
        }
        st.metrics.cuts_s += cuts_t0.elapsed_s();
        return None;
    };

    let mut final_lp = None;
    let added = invoke_root_cuts_with_inter_heur(env, st, iter, restart_idx, hook, &mut final_lp);
    st.metrics.cuts_applied += added as u64;
    if added == 0 {
        if restart_idx == 0 {
            st.metrics.telemetry.search.root_bound_after_cuts = Some(iter.root_sol.obj_value);
        }
        if iter.lp_solver.shared_model().num_rows() != iter.lp.num_rows {
            iter.lp_solver = DualSimplexSolver::new(&iter.lp, true);
        }
        st.metrics.cuts_s += cuts_t0.elapsed_s();
        return None;
    }

    let (cut_solver, after_cuts) = match final_lp {
        Some(r) => (
            r.solver
                .unwrap_or_else(|| DualSimplexSolver::new(&iter.lp, true)),
            r.solution,
        ),
        None => fallback_post_cut_lp_solve(env, st, iter),
    };

    match after_cuts.status {
        LpStatus::Infeasible => {
            st.metrics.cuts_s += cuts_t0.elapsed_s();
            return Some(finish_root_infeasible(st, restart_idx));
        }
        LpStatus::DualCutoff => {
            st.metrics.cuts_s += cuts_t0.elapsed_s();
            if st.inc.orig_obj.is_some() {
                return Some(finish_root_dual_cutoff(st, &iter.lp, &after_cuts));
            }
            st.metrics.telemetry.search.nodes_pruned_bound += 1;
        }
        LpStatus::Optimal => {
            if restart_idx == 0 {
                st.metrics.telemetry.search.root_bound_after_cuts = Some(after_cuts.obj_value);
            }
            iter.root_sol = after_cuts;
            if let Some(early) = try_finish_integral_root(
                env,
                st,
                &iter.lp,
                &mut iter.root_sol,
                &iter.int_vars,
                (restart_idx, cuts_t0.elapsed_s()),
            ) {
                return Some(early);
            }
        }
        _ => {}
    }

    iter.lp_solver = cut_solver;
    st.metrics.cuts_s += cuts_t0.elapsed_s();
    None
}

fn invoke_root_cuts_with_inter_heur(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
    hook: &mut CutHook<'_>,
    final_lp: &mut Option<crate::lp::ReusableLp>,
) -> usize {
    let cur_inc_min_obj = st.inc.min_obj;
    let primal_orig = st.inc.orig_obj;
    let use_inter_heur =
        env.config.enable_heuristics && env.config.toggles.is_enabled(Component::InterRoundHeur);
    let mut inter_heur = use_inter_heur.then(|| {
        InterRoundHeurView::new(InterRoundHeurParams {
            env,
            reduced: &st.reduced,
            map: &st.map,
            lean_lp: &iter.lean_lp,
            lean_solver: &mut iter.lean_solver,
            lean_basis: iter.root_sol.basis.clone(),
            down_locks: &iter.down_locks,
            up_locks: &iter.up_locks,
            has_continuous: iter.has_continuous,
            inc: &mut st.inc,
            heuristics_s: &mut st.metrics.heuristics_s,
            restart_idx,
        })
    });
    let mut round_heur_cb = |req: &mut crate::cuts::RoundHeurRequest<'_, '_>| {
        inter_heur
            .as_mut()
            .map_or_else(Default::default, |v| v.run_round(req))
    };
    let round_heur: Option<crate::cuts::RoundHeurHook<'_>> =
        use_inter_heur.then_some(&mut round_heur_cb);
    hook(&mut CutHookArgs {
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
        primal_orig,
        is_secondary_pass: restart_idx > 0,
        shadow: st.shadow.as_mut(),
        final_lp,
        cut_cache: &mut st.cut_cache,
        model_generation: st.model_generation,
        cur_inc_min_obj,
        use_cutoff_scope: restart_idx > 0 || st.root_rc_fixed_any,
        root_lp_work: iter.root_lp_work,
        round_heur,
    })
}

fn fallback_post_cut_lp_solve(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &RootIterData,
) -> (DualSimplexSolver, LpSolution) {
    let lp_mark = ProfileMark::start();
    let mut solver = DualSimplexSolver::new(&iter.lp, true);
    let cfg = LpConfig {
        max_iters: env.budget.global_remaining_lp_iters(st.metrics.lp_iters),
        time_limit_s: env.budget.lp_time_limit_s(f64::INFINITY),
        seed: env.config.seed,
        ..LpConfig::default()
    };
    let sol = solver.solve_with_bounds(
        &iter.lp.col_lb,
        &iter.lp.col_ub,
        Some(&iter.root_sol.basis),
        &cfg,
    );
    st.metrics
        .profiler
        .record_lp_split(ProfileComponent::CutLpResolve, lp_mark, &sol.telemetry);
    st.metrics.lp_iters += sol.iters;
    st.metrics.telemetry.lp.merge(&solver.take_telemetry());
    (solver, sol)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pre_lp_gate_skips_pure_lps_and_small_fast_models() {
        // Pure LP is never eligible regardless of matrix dimensions.
        assert!(!should_run_pre_lp_feas_jump(50_000, 50_000, 300_000, 0));
        // Small / fast Tier 0 and Tier 1 profiles (50v-10, binkar10_1, air05, eil33-2, p200x1188c).
        assert!(!should_run_pre_lp_feas_jump(233, 2_013, 2_745, 2_013));
        assert!(!should_run_pre_lp_feas_jump(811, 1_276, 3_106, 170));
        assert!(!should_run_pre_lp_feas_jump(326, 6_080, 30_975, 6_080));
        assert!(!should_run_pre_lp_feas_jump(32, 4_484, 44_211, 4_484));
        assert!(!should_run_pre_lp_feas_jump(1_388, 2_376, 4_752, 2_376));
        assert!(!should_run_pre_lp_feas_jump(1_153, 1_704, 3_408, 1_704));
    }

    #[test]
    fn pre_lp_gate_triggers_on_medium_dense_and_large_milps() {
        // qap10, tbfp-network, nursesched-sprint02, physiciansched6-2, sing326, netdiversion.
        assert!(should_run_pre_lp_feas_jump(1_820, 4_150, 18_200, 4_150));
        assert!(should_run_pre_lp_feas_jump(2_421, 72_732, 215_720, 72_732));
        assert!(should_run_pre_lp_feas_jump(3_132, 10_210, 175_784, 10_210));
        assert!(should_run_pre_lp_feas_jump(5_828, 4_618, 28_049, 4_618));
        assert!(should_run_pre_lp_feas_jump(43_305, 47_426, 262_251, 47_426));
        assert!(should_run_pre_lp_feas_jump(
            99_583, 128_968, 495_882, 128_968
        ));
        // Dense 1k-row matrix triggers the density clause.
        assert!(should_run_pre_lp_feas_jump(1_000, 2_000, 40_000, 500));
        assert!(!should_run_pre_lp_feas_jump(999, 2_000, 40_000, 500));
    }

    #[test]
    fn pre_lp_schedule_is_deterministic_bounded_and_escalating() {
        let small = pre_lp_feas_jump_schedule(1_000);
        assert_eq!(small, [(701, 750_000), (1409, 1_500_000)]);

        let mid = pre_lp_feas_jump_schedule(20_000);
        assert_eq!(mid, [(701, 2_000_000), (1409, 5_000_000)]);

        let huge = pre_lp_feas_jump_schedule(500_000);
        assert_eq!(huge, [(701, 10_000_000), (1409, 28_000_000)]);
        assert!(huge[0].1 < huge[1].1);
        assert_ne!(huge[0].0, huge[1].0);
    }
}
