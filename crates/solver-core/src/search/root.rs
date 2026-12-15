//! Root-node solve pipeline: pre-LP Feasibility Jump, root LP, cuts, and handoff to B&B.

use crate::budget::{Budget, Timer};
use crate::index::NodeId;
use crate::lp::{DualSimplexSolver, LpConfig, LpProblem, LpSolution, LpStatus};
use crate::paranoia::DebugSolution;
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, VarType};
use crate::search::fbbt::FbbtWork;
use crate::search::feas_jump::{FeasJumpConfig, try_feasibility_jump};
use crate::search::heuristics::{polish_reduced_solution, verify_original_solution};
use crate::search::root_heuristics::{run_pre_cut_heuristics, run_root_heuristics_phase};
use crate::search::root_rc::{RestartAction, run_root_rc_fix_loop, try_root_restart};
use crate::search::run_branch_and_bound;
use crate::search::telemetry::{SearchMetrics, run_timed_heuristic};
use crate::search::types::{
    CutHook, IncumbentTracker, SearchConfig, SearchOutput, SearchProblem, compute_var_locks,
    gap_closed, is_integer_feasible, round_min_dual, to_min_obj,
};
use crate::stats::{SolveStatus, TraceEvent};
use crate::toggles::Component;
use crate::types::ExactLpDual;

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
    pub(super) root_min_dual: f64,
    pub(super) inc: IncumbentTracker,
    pub(super) metrics: SearchMetrics,
    pub(super) trace: Vec<TraceEvent>,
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
}

pub(super) struct RootState {
    pub(super) reduced: MipProblem,
    pub(super) map: PresolveMap,
    pub(super) init_conflicts: Vec<(usize, bool, usize, bool)>,
    pub(super) inc: IncumbentTracker,
    pub(super) metrics: SearchMetrics,
    pub(super) trace: Vec<TraceEvent>,
    pub(super) root_min_dual: f64,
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
}

/// Runs the root-node loop (including up to `MAX_ROOT_RESTARTS` re-presolve restarts).
pub(super) fn solve_root_with_restarts(
    env: &RootEnv<'_>,
    prob: SearchProblem<'_>,
    trace: Vec<TraceEvent>,
    mut cut_hook: Option<CutHook<'_>>,
) -> RootOutcome {
    let mut st = RootState {
        reduced: prob.reduced.clone(),
        map: prob.map.clone(),
        init_conflicts: prob.initial_conflicts.to_vec(),
        inc: IncumbentTracker::default(),
        metrics: SearchMetrics::start(),
        trace,
        root_min_dual: f64::NEG_INFINITY,
    };

    let mut restart_idx = 0u32;
    loop {
        let mut iter = match solve_root_lp_phase(env, &mut st, restart_idx) {
            Ok(d) => d,
            Err(out) => return RootOutcome::Finished(out),
        };

        run_pre_cut_heuristics(env, &mut st, &mut iter, restart_idx);

        if let Some(early) =
            apply_root_cuts_phase(env, &mut st, &mut iter, restart_idx, &mut cut_hook)
        {
            return RootOutcome::Finished(early);
        }

        let this_min_dual = round_min_dual(
            iter.root_sol.safe_dual_bound.map_or_else(
                || to_min_obj(env.orig_problem.obj_sense, iter.root_sol.obj_value) - 1e-6,
                |orig_db| orig_db.to_min(env.orig_problem.obj_sense).value(),
            ),
            env.obj_is_integral,
        );
        let valid_min_dual = if restart_idx > 0
            && let Some(best_min) = st.inc.min_obj
        {
            this_min_dual.min(best_min)
        } else {
            this_min_dual
        };
        st.root_min_dual = st.root_min_dual.max(valid_min_dual);

        if restart_idx == 0 {
            st.trace.push(TraceEvent::RootBound {
                dual_bound: iter.lp.to_orig_obj(st.root_min_dual),
                elapsed_s: env.budget.elapsed_secs(),
            });
        }

        if env.config.enable_heuristics {
            run_root_heuristics_phase(env, &mut st, &mut iter, restart_idx);
        }

        if let Some(best_min) = st.inc.min_obj
            && gap_closed(best_min, st.root_min_dual)
        {
            st.metrics.telemetry.search.nodes_pruned_bound += 1;
            return RootOutcome::Finished(Box::new(st.metrics.finish(
                SolveStatus::Optimal,
                st.inc.orig_obj,
                st.inc.orig_obj,
                st.inc.orig_sol,
                1,
                st.trace,
            )));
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
            Err(out) => return RootOutcome::Finished(out),
        };

        match try_root_restart(env, &mut st, &iter.lp, total_rc_fixed, restart_idx) {
            RestartAction::Restart => {
                restart_idx += 1;
            }
            RestartAction::Finished(out) => return RootOutcome::Finished(out),
            RestartAction::Proceed => {
                return RootOutcome::Ready(Box::new(RootReady {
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
                    root_min_dual: st.root_min_dual,
                    inc: st.inc,
                    metrics: st.metrics,
                    trace: st.trace,
                }));
            }
        }
    }
}

fn solve_root_lp_phase(
    env: &RootEnv<'_>,
    st: &mut RootState,
    restart_idx: u32,
) -> Result<RootIterData, Box<SearchOutput>> {
    let n = st.reduced.num_vars();
    let lp = LpProblem::from_mip(&st.reduced, None, None);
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

    if restart_idx == 0 {
        run_pre_lp_feas_jump(env, st, &lean_lp);
    }

    let root_t0 = Timer::start();
    let mut lean_solver = DualSimplexSolver::new(&lean_lp, true);
    let root_lp_cfg = LpConfig {
        max_iters: env.budget.remaining_lp_iters(st.metrics.lp_iters, 200_000) as u64,
        time_limit_s: env.budget.lp_time_limit_s(f64::INFINITY),
        seed: env.config.seed.wrapping_add(u64::from(restart_idx) * 1009),
        ..LpConfig::default()
    };
    let root_sol = lean_solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &root_lp_cfg);
    st.metrics.lp_iters += root_sol.iters;
    st.metrics.root_lp_s += root_t0.elapsed_s();
    st.metrics.telemetry.lp.merge(&lean_solver.take_telemetry());

    match root_sol.status {
        LpStatus::Infeasible => {
            st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
            if restart_idx > 0 && st.inc.orig_obj.is_some() {
                return Err(Box::new(st.metrics.clone().finish(
                    SolveStatus::Optimal,
                    st.inc.orig_obj,
                    st.inc.orig_obj,
                    st.inc.orig_sol.take(),
                    1,
                    std::mem::take(&mut st.trace),
                )));
            }
            return Err(Box::new(st.metrics.clone().finish(
                SolveStatus::Infeasible,
                None,
                None,
                None,
                1,
                std::mem::take(&mut st.trace),
            )));
        }
        LpStatus::Unbounded => {
            return Err(Box::new(resolve_unbounded_root_lp(env, st, &lp, &int_vars)));
        }
        LpStatus::TimeLimit | LpStatus::IterationLimit | LpStatus::NumericalError => {
            let db = if st.root_min_dual.is_finite() {
                Some(lp.to_orig_obj(st.root_min_dual))
            } else {
                root_sol.safe_dual_bound.map(ExactLpDual::value)
            };
            let status = if env.budget.lp_iters_exceeded(st.metrics.lp_iters)
                || root_sol.status == LpStatus::IterationLimit
            {
                SolveStatus::IterationLimit
            } else {
                SolveStatus::TimeLimit
            };
            return Err(Box::new(st.metrics.clone().finish(
                status,
                st.inc.orig_obj,
                db,
                st.inc.orig_sol.take(),
                1,
                std::mem::take(&mut st.trace),
            )));
        }
        LpStatus::DualCutoff => return Err(finish_root_dual_cutoff(st, &lp, &root_sol)),
        LpStatus::Optimal => {
            if restart_idx == 0 {
                st.metrics.telemetry.root_lp_bound = Some(root_sol.obj_value);
                st.metrics.telemetry.search.root_bound_before_cuts = Some(root_sol.obj_value);
            }
        }
    }

    if let Some(early) = try_finish_integral_root(env, st, &root_sol, &int_vars, restart_idx, 0.0) {
        return Err(early);
    }

    let lp_solver = lean_solver.clone();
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
    })
}

fn try_finish_integral_root(
    env: &RootEnv<'_>,
    st: &mut RootState,
    sol: &LpSolution,
    int_vars: &[usize],
    restart_idx: u32,
    extra_cuts_s: f64,
) -> Option<Box<SearchOutput>> {
    if !is_integer_feasible(&sol.primal, int_vars) {
        return None;
    }
    let mut polished = sol.primal.clone();
    polish_reduced_solution(&st.reduced, &mut polished);
    let orig_vals = st.map.unmap_solution(&polished);
    let accepted = st.inc.try_accept(
        env.orig_problem,
        orig_vals,
        NodeId(0),
        env.budget,
        &mut st.trace,
    );
    if !(accepted || (restart_idx > 0 && st.inc.orig_obj.is_some())) {
        return None;
    }
    let obj = st.inc.orig_obj.unwrap_or(sol.obj_value);
    st.metrics.cuts_s += extra_cuts_s;
    st.metrics.telemetry.search.nodes_integral += 1;
    if restart_idx == 0 {
        st.trace.push(TraceEvent::RootBound {
            dual_bound: obj,
            elapsed_s: env.budget.elapsed_secs(),
        });
    }
    Some(Box::new(st.metrics.clone().finish(
        SolveStatus::Optimal,
        Some(obj),
        Some(obj),
        st.inc.orig_sol.take(),
        1,
        std::mem::take(&mut st.trace),
    )))
}

fn run_pre_lp_feas_jump(env: &RootEnv<'_>, st: &mut RootState, lean_lp: &LpProblem) {
    if !env.config.enable_heuristics
        || !env.config.allow_submip
        || st.inc.min_obj.is_some()
        || lean_lp.num_rows < 15_000
    {
        return;
    }
    let rem = env.budget.remaining_secs();
    if rem <= 0.5 {
        return;
    }
    let cap_s = (rem * 0.06).min(0.25);
    let best_min_snap = st.inc.min_obj;
    run_timed_heuristic(
        Component::FeasJump,
        env.config.toggles.is_enabled(Component::FeasJump),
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
                    max_work_ops: 1_500_000,
                    budget: env.budget.sub_budget(cap_s),
                    seed: env.config.seed.wrapping_add(701),
                    best_min_obj: best_min_snap,
                },
                iters,
            )
        },
        |sol| {
            st.inc
                .try_accept(env.orig_problem, sol, NodeId(0), env.budget, &mut st.trace)
        },
    );
}

fn resolve_unbounded_root_lp(
    env: &RootEnv<'_>,
    st: &mut RootState,
    lp: &LpProblem,
    int_vars: &[usize],
) -> SearchOutput {
    if int_vars.is_empty() || st.inc.orig_sol.is_some() {
        return st.metrics.clone().finish(
            SolveStatus::Unbounded,
            None,
            None,
            None,
            1,
            std::mem::take(&mut st.trace),
        );
    }
    let mut feas_orig = env.orig_problem.clone();
    feas_orig.obj_offset = 0.0;
    for v in &mut feas_orig.vars {
        v.obj = 0.0;
    }
    let mut feas_reduced = st.reduced.clone();
    feas_reduced.obj_offset = 0.0;
    for (j, v) in feas_reduced.vars.iter_mut().enumerate() {
        v.obj = 0.0;
        v.lb = lp.col_lb[j];
        v.ub = lp.col_ub[j];
    }
    let feas_cfg = SearchConfig {
        time_limit_s: env.budget.remaining_secs(),
        seed: env.config.seed.wrapping_add(0x5A5A),
        threads: 1,
        verbose: false,
        enable_strong_branching: env.config.enable_strong_branching,
        enable_heuristics: true,
        max_nodes: env.config.max_nodes,
        allow_submip: false,
        toggles: env.config.toggles.clone(),
    };
    let feas_prob = SearchProblem {
        orig: &feas_orig,
        reduced: &feas_reduced,
        map: &st.map,
        initial_conflicts: &st.init_conflicts,
    };
    let feas_out = run_branch_and_bound(&feas_prob, &feas_cfg, None, env.budget, Vec::new(), None);
    st.metrics.lp_iters += feas_out.lp_iters;
    st.metrics.telemetry.lp.merge(&feas_out.telemetry.lp);
    let total_nodes = 1 + feas_out.nodes;
    let resolved_status = match feas_out.status {
        SolveStatus::Infeasible => SolveStatus::Infeasible,
        SolveStatus::Optimal
            if feas_out
                .solution
                .as_deref()
                .is_some_and(|s| verify_original_solution(env.orig_problem, s).is_some()) =>
        {
            SolveStatus::Unbounded
        }
        SolveStatus::NodeLimit => SolveStatus::NodeLimit,
        SolveStatus::IterationLimit => SolveStatus::IterationLimit,
        _ => SolveStatus::TimeLimit,
    };
    st.metrics.clone().finish(
        resolved_status,
        None,
        None,
        None,
        total_nodes,
        std::mem::take(&mut st.trace),
    )
}

fn apply_root_cuts_phase(
    env: &RootEnv<'_>,
    st: &mut RootState,
    iter: &mut RootIterData,
    restart_idx: u32,
    cut_hook: &mut Option<CutHook<'_>>,
) -> Option<Box<SearchOutput>> {
    let cuts_t0 = Timer::start();
    let Some(hook) = cut_hook.as_mut() else {
        if restart_idx == 0 {
            st.metrics.telemetry.search.root_bound_after_cuts = Some(iter.root_sol.obj_value);
        }
        iter.lp_solver = DualSimplexSolver::new(&iter.lp, true);
        st.metrics.cuts_s += cuts_t0.elapsed_s();
        return None;
    };

    let added = hook(
        &st.reduced,
        &st.map,
        &mut iter.lp,
        &mut iter.root_sol.basis,
        &iter.root_sol.primal,
        env.debug_sol,
        &mut st.metrics.lp_iters,
        &mut st.metrics.telemetry,
    );
    st.metrics.cuts_applied += added as u64;
    if added == 0 {
        if restart_idx == 0 {
            st.metrics.telemetry.search.root_bound_after_cuts = Some(iter.root_sol.obj_value);
        }
        iter.lp_solver = DualSimplexSolver::new(&iter.lp, true);
        st.metrics.cuts_s += cuts_t0.elapsed_s();
        return None;
    }

    let mut cut_solver = DualSimplexSolver::new(&iter.lp, true);
    let cfg = LpConfig {
        max_iters: env.budget.remaining_lp_iters(st.metrics.lp_iters, 100_000) as u64,
        time_limit_s: env.budget.lp_time_limit_s(f64::INFINITY),
        seed: env.config.seed,
        ..LpConfig::default()
    };
    let after_cuts = cut_solver.solve_with_bounds(
        &iter.lp.col_lb,
        &iter.lp.col_ub,
        Some(&iter.root_sol.basis),
        &cfg,
    );
    st.metrics.lp_iters += after_cuts.iters;
    st.metrics.telemetry.lp.merge(&cut_solver.take_telemetry());

    match after_cuts.status {
        LpStatus::Infeasible => {
            st.metrics.cuts_s += cuts_t0.elapsed_s();
            st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
            let (status, pb, db, sol) = if restart_idx > 0 && st.inc.orig_obj.is_some() {
                (
                    SolveStatus::Optimal,
                    st.inc.orig_obj,
                    st.inc.orig_obj,
                    st.inc.orig_sol.take(),
                )
            } else {
                (SolveStatus::Infeasible, None, None, None)
            };
            return Some(Box::new(st.metrics.clone().finish(
                status,
                pb,
                db,
                sol,
                1,
                std::mem::take(&mut st.trace),
            )));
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
                &iter.root_sol,
                &iter.int_vars,
                restart_idx,
                cuts_t0.elapsed_s(),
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

fn finish_root_dual_cutoff(
    st: &mut RootState,
    lp: &LpProblem,
    sol: &LpSolution,
) -> Box<SearchOutput> {
    st.metrics.telemetry.search.nodes_pruned_bound += 1;
    if let Some(inc_obj) = st.inc.orig_obj {
        return Box::new(st.metrics.clone().finish(
            SolveStatus::Optimal,
            Some(inc_obj),
            Some(inc_obj),
            st.inc.orig_sol.take(),
            1,
            std::mem::take(&mut st.trace),
        ));
    }
    let db = if st.root_min_dual.is_finite() {
        Some(lp.to_orig_obj(st.root_min_dual))
    } else {
        sol.safe_dual_bound.map(ExactLpDual::value)
    };
    Box::new(st.metrics.clone().finish(
        SolveStatus::TimeLimit,
        None,
        db,
        None,
        1,
        std::mem::take(&mut st.trace),
    ))
}
