use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use crate::budget::{Budget, is_interrupted};
use crate::lp::crossover::solve_lp_barrier_with_crossover_and_point;
use crate::lp::{
    DualSimplexSolver, LpConfig, LpMethod, LpProblem, LpSolution, LpStatus, should_dualize,
    solve_lp_barrier_with_crossover_profiled,
};
use crate::presolve::{BlockProjectionCertData, compute_checked_price_bound};
use crate::profiler::{ComponentProfiler, ProfileComponent, ProfileMark};
use crate::reformulate::lattice::{detect_exact_obj_lattice, to_min_val};
use crate::reformulate::rational::Rat128;
use crate::search::heuristics::verify_original_solution;
use crate::search::node_lp::{solve_root_lp_with_recovery, solve_unscaled_fallback};
use crate::search::root::{RootEnv, RootIterData, RootState};
use crate::search::run_branch_and_bound;
use crate::search::telemetry::SearchMetrics;
use crate::search::types::{SearchConfig, SearchOutput, SearchProblem};
use crate::stats::{LpTelemetry, SolveStatus};
use crate::toggles::Component;
use crate::work::WorkCollect;

const CONCURRENT_RACE_MIN_NNZ: usize = 100_000;
const CONCURRENT_BARRIER_DELAY: Duration = Duration::from_millis(1500);

pub(super) fn should_run_concurrent_root_race(
    lp_method: LpMethod,
    threads: usize,
    is_deterministic: bool,
    barrier_enabled: bool,
    nnz: usize,
) -> bool {
    lp_method == LpMethod::Auto
        && threads >= 2
        && !is_deterministic
        && barrier_enabled
        && nnz >= CONCURRENT_RACE_MIN_NNZ
}

pub(super) fn solve_root_lp_dispatch(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lean_lp: &LpProblem,
    seed: u64,
) -> (DualSimplexSolver, LpSolution, Option<Vec<f64>>) {
    let barrier_enabled = env.config.toggles.is_enabled(Component::Barrier);
    if env.config.lp_method == LpMethod::Barrier && barrier_enabled {
        let cfg = root_lp_config(env.budget, st.metrics.lp_iters, seed, None);
        let (mut solver, sol, central_pt) =
            solve_lp_barrier_with_crossover_and_point(lean_lp, &cfg, &mut st.metrics.profiler);
        st.metrics.lp_iters += sol.iters;
        st.metrics.telemetry.lp.merge(&solver.take_telemetry());
        return (solver, sol, central_pt);
    }

    if should_run_concurrent_root_race(
        env.config.lp_method,
        env.config.threads,
        env.budget.is_deterministic(),
        barrier_enabled,
        lean_lp.row_vals.len(),
    ) && !should_dualize(lean_lp, &LpConfig::default())
    {
        let (solver, sol) =
            solve_root_lp_concurrent_race(lean_lp, env.budget, seed, &mut st.metrics);
        return (solver, sol, None);
    }

    let (solver, sol) = solve_root_lp_with_recovery(lean_lp, env.budget, seed, &mut st.metrics);
    (solver, sol, None)
}

fn root_lp_config(
    budget: Budget,
    used_iters: u64,
    seed: u64,
    cancel_flag: Option<Arc<AtomicBool>>,
) -> LpConfig {
    LpConfig {
        max_iters: budget.global_remaining_lp_iters(used_iters),
        time_limit_s: budget.lp_time_limit_s(f64::INFINITY),
        seed,
        cancel_flag,
        ..LpConfig::default()
    }
}

fn is_conclusive(status: LpStatus) -> bool {
    matches!(
        status,
        LpStatus::Optimal | LpStatus::Infeasible | LpStatus::Unbounded | LpStatus::DualCutoff
    )
}

struct RaceResult {
    solver: DualSimplexSolver,
    sol: LpSolution,
    iters: u64,
    telemetry: LpTelemetry,
    profiler: ComponentProfiler,
    recoveries: u64,
    work_units: u64,
}

fn run_cancellable_dual(
    lp: &LpProblem,
    budget: Budget,
    used_iters: u64,
    seed: u64,
    cancel: &Arc<AtomicBool>,
) -> RaceResult {
    let mut work_units = 0u64;
    let mut recoveries = 0u64;
    let mut total_iters = 0u64;
    let mut telemetry = LpTelemetry::default();
    let mut profiler = ComponentProfiler::default();
    let (mut solver, mut sol) = {
        let _collect = WorkCollect::new(&mut work_units);
        let mark = ProfileMark::start();
        let mut s = DualSimplexSolver::new(lp, true);
        let base_cfg = root_lp_config(budget, used_iters, seed, Some(Arc::clone(cancel)));
        let sol0 = s.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &base_cfg);
        total_iters += sol0.iters;
        let t0 = s.take_telemetry();
        profiler.record_lp_split(ProfileComponent::RootLpSimplex, mark, &t0);
        telemetry.merge(&t0);

        let mut res = (s, sol0);
        if res.1.status == LpStatus::NumericalError
            && !cancel.load(Ordering::Relaxed)
            && !budget.is_time_exceeded()
        {
            let retry_iters = budget.global_remaining_lp_iters(used_iters + total_iters);
            if retry_iters > 0 {
                let rmark = ProfileMark::start();
                let (mut unscaled, retry_sol) = solve_unscaled_fallback(
                    lp,
                    (&lp.col_lb, &lp.col_ub),
                    &base_cfg,
                    retry_iters,
                    budget,
                );
                total_iters += retry_sol.iters;
                let rt = unscaled.take_telemetry();
                profiler.record_lp_split(ProfileComponent::RootLpSimplex, rmark, &rt);
                telemetry.merge(&rt);
                if matches!(
                    retry_sol.status,
                    LpStatus::NumericalError | LpStatus::TimeLimit | LpStatus::IterationLimit
                ) {
                    res.1 = retry_sol;
                } else {
                    recoveries += 1;
                    res = (unscaled, retry_sol);
                }
            }
        }
        res
    };
    telemetry.merge(&solver.take_telemetry());
    if is_conclusive(sol.status) {
        cancel.store(true, Ordering::Release);
    }
    let _ = &mut sol;
    RaceResult {
        solver,
        sol,
        iters: total_iters,
        telemetry,
        profiler,
        recoveries,
        work_units,
    }
}

fn solve_root_lp_concurrent_race(
    lp: &LpProblem,
    budget: Budget,
    seed: u64,
    metrics: &mut SearchMetrics,
) -> (DualSimplexSolver, LpSolution) {
    let cancel = Arc::new(AtomicBool::new(false));
    let done_pair = Arc::new((Mutex::new(false), Condvar::new()));
    let used_iters = metrics.lp_iters;

    let (dual_res, bar_res) = std::thread::scope(|scope| {
        let cancel_dual = Arc::clone(&cancel);
        let done_dual = Arc::clone(&done_pair);
        let dual_handle = scope.spawn(move || {
            let res = run_cancellable_dual(lp, budget, used_iters, seed, &cancel_dual);
            if let Ok(mut done) = done_dual.0.lock() {
                *done = true;
                done_dual.1.notify_all();
            }
            res
        });

        let cancel_bar = Arc::clone(&cancel);
        let done_bar = Arc::clone(&done_pair);
        let bar_handle = scope.spawn(move || -> Option<RaceResult> {
            let Ok(guard) = done_bar.0.lock() else {
                return None;
            };
            let Ok((done_guard, _)) =
                done_bar
                    .1
                    .wait_timeout_while(guard, CONCURRENT_BARRIER_DELAY, |done| !*done)
            else {
                return None;
            };
            if *done_guard || cancel_bar.load(Ordering::Relaxed) || budget.is_time_exceeded() {
                return None;
            }
            drop(done_guard);

            let mut work_units = 0u64;
            let mut profiler = ComponentProfiler::default();
            let (mut solver, sol) = {
                let _collect = WorkCollect::new(&mut work_units);
                let cfg = root_lp_config(budget, used_iters, seed, Some(Arc::clone(&cancel_bar)));
                solve_lp_barrier_with_crossover_profiled(lp, &cfg, &mut profiler)
            };
            let telemetry = solver.take_telemetry();
            let iters = sol.iters;
            if is_conclusive(sol.status) {
                cancel_bar.store(true, Ordering::Release);
            }
            Some(RaceResult {
                solver,
                sol,
                iters,
                telemetry,
                profiler,
                recoveries: 0,
                work_units,
            })
        });

        let d = dual_handle.join();
        let b = bar_handle.join();
        (d, b)
    });

    let Ok(dual) = dual_res else {
        return solve_root_lp_with_recovery(lp, budget, seed, metrics);
    };
    let winner = match bar_res {
        Ok(Some(bar)) if is_conclusive(bar.sol.status) && !is_conclusive(dual.sol.status) => bar,
        _ => dual,
    };

    crate::work::add(winner.work_units);
    metrics.lp_iters += winner.iters;
    metrics.telemetry.lp.merge(&winner.telemetry);
    metrics.profiler.merge(&winner.profiler);
    metrics.telemetry.search.numerical_recoveries += winner.recoveries;
    (winner.solver, winner.sol)
}

pub(super) fn resolve_unbounded_root_lp(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lp: &LpProblem,
    int_vars: &[usize],
) -> SearchOutput {
    if int_vars.is_empty() || st.inc.has_verified_solution() {
        return st.metrics.clone().finish(
            SolveStatus::Unbounded,
            None,
            None,
            None,
            1,
            st.trace.events(),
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
        role: crate::search::SearchRole::SubMip,
        toggles: env.config.toggles.clone(),
        lp_method: LpMethod::DualSimplex,
        initial_primal_cutoff: None,
    };
    let feas_prob = SearchProblem {
        orig: &feas_orig,
        reduced: &feas_reduced,
        map: &st.map,
        initial_conflicts: &st.init_conflicts,
        block_proj_cert: None,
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
        SolveStatus::Interrupted => SolveStatus::Interrupted,
        SolveStatus::NodeLimit => SolveStatus::NodeLimit,
        SolveStatus::IterationLimit => SolveStatus::IterationLimit,
        SolveStatus::WorkLimit => SolveStatus::WorkLimit,
        SolveStatus::Optimal
        | SolveStatus::Unbounded
        | SolveStatus::TimeLimit
        | SolveStatus::Unknown => {
            if is_interrupted() {
                SolveStatus::Interrupted
            } else if env.budget.is_work_exceeded() {
                SolveStatus::WorkLimit
            } else {
                SolveStatus::TimeLimit
            }
        }
    };
    st.metrics.clone().finish(
        resolved_status,
        None,
        None,
        None,
        total_nodes,
        st.trace.events(),
    )
}

pub(super) fn finish_root_lp_stopped(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lp: &LpProblem,
    root_sol: &LpSolution,
) -> Box<SearchOutput> {
    let db = if st.root_min_dual.is_finite() {
        Some(lp.to_orig_obj(st.root_min_dual))
    } else {
        root_sol
            .safe_dual_bound
            .map(crate::types::ExactLpDual::value)
    };
    let status = if crate::budget::is_interrupted() {
        SolveStatus::Interrupted
    } else if root_sol.status == LpStatus::NumericalError {
        st.metrics.telemetry.search.numerical_errors += 1;
        SolveStatus::Unknown
    } else if env.budget.is_work_exceeded() {
        SolveStatus::WorkLimit
    } else if env.budget.lp_iters_exceeded(st.metrics.lp_iters)
        || root_sol.status == LpStatus::IterationLimit
    {
        SolveStatus::IterationLimit
    } else {
        SolveStatus::TimeLimit
    };
    let (pb, sol) = st.inc.take_verified();
    Box::new(
        st.metrics
            .clone()
            .finish(status, pb, db, sol, 1, st.trace.events()),
    )
}

pub(super) fn finish_root_infeasible(
    st: &mut RootState<'_, '_>,
    restart_idx: u32,
) -> Box<SearchOutput> {
    st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
    st.metrics.telemetry.search.pruned_tree_weight = 1.0;
    let (status, pb, db, sol) =
        if (restart_idx > 0 || st.root_rc_fixed_any) && st.inc.has_verified_solution() {
            let (pb, sol) = st.inc.take_verified();
            (SolveStatus::Optimal, pb, pb, sol)
        } else {
            (SolveStatus::Infeasible, None, None, None)
        };
    Box::new(
        st.metrics
            .clone()
            .finish(status, pb, db, sol, 1, st.trace.events()),
    )
}

pub(super) fn finish_root_bound_closed_impl(
    st: &mut RootState<'_, '_>,
    lp: &LpProblem,
    budget: Budget,
    proved_exact: bool,
) -> Box<SearchOutput> {
    let cert_opt = st.is_certified_root_optimal();
    if cert_opt
        && let (Some(inc_min), Some(cert_dual)) =
            (st.inc.verified_min_obj(), st.certified_root_min_dual)
    {
        let rec_dual = cert_dual.min(inc_min);
        if rec_dual > st.root_min_dual {
            st.trace.record_dual_bound(
                0,
                rec_dual,
                lp.to_orig_obj(rec_dual),
                budget.elapsed_secs(),
            );
        }
    }
    st.metrics
        .telemetry
        .search
        .record_bound_prune(crate::stats::BoundPruneSite::LpOpt, 1);
    st.metrics.telemetry.search.pruned_tree_weight = 1.0;
    let status = st.inc.fathomed_status();
    let proven_min = st.inc.verified_min_obj().map(|inc_min| {
        st.root_min_dual
            .max(st.certified_root_min_dual.unwrap_or(f64::NEG_INFINITY))
            .min(inc_min)
    });
    let (pb, sol) = st.inc.take_verified();
    let db = if proved_exact || cert_opt {
        pb
    } else {
        proven_min
            .filter(|v| v.is_finite())
            .map_or(pb, |v| Some(lp.to_orig_obj(v)))
    };
    Box::new(
        st.metrics
            .clone()
            .finish(status, pb, db, sol, 1, st.trace.events()),
    )
}

pub(super) fn finish_root_dual_cutoff(
    st: &mut RootState<'_, '_>,
    lp: &LpProblem,
    sol: &LpSolution,
) -> Box<SearchOutput> {
    st.metrics
        .telemetry
        .search
        .record_bound_prune(crate::stats::BoundPruneSite::LpCutoff, 1);
    if st.inc.primal_bound().is_some() {
        st.metrics.telemetry.search.pruned_tree_weight = 1.0;
        let status = st.inc.fathomed_status();
        let sol_min_db = sol
            .safe_dual_bound
            .map_or(f64::NEG_INFINITY, |d| d.to_min(lp.orig_sense).value());
        let proven_min = st.inc.verified_min_obj().map(|inc_min| {
            st.root_min_dual
                .max(st.certified_root_min_dual.unwrap_or(f64::NEG_INFINITY))
                .max(sol_min_db)
                .min(inc_min)
        });
        let (pb, sol_vec) = st.inc.take_verified();
        let db = proven_min
            .filter(|v| v.is_finite())
            .map_or(pb, |v| Some(lp.to_orig_obj(v)));
        return Box::new(
            st.metrics
                .clone()
                .finish(status, pb, db, sol_vec, 1, st.trace.events()),
        );
    }
    let db = if st.root_min_dual.is_finite() {
        Some(lp.to_orig_obj(st.root_min_dual))
    } else {
        sol.safe_dual_bound.map(crate::types::ExactLpDual::value)
    };
    let status = if crate::budget::is_interrupted() {
        SolveStatus::Interrupted
    } else {
        SolveStatus::TimeLimit
    };
    Box::new(
        st.metrics
            .clone()
            .finish(status, None, db, None, 1, st.trace.events()),
    )
}

const BLOCK_PROJ_PRICE_MAX_DEN: i128 = 1_000_000;

fn scale_checked_bound_to_search_min(
    cert: &BlockProjectionCertData,
    checked: &crate::presolve::CheckedPriceBound,
    lattice_enabled: bool,
) -> f64 {
    let Some((step, orig_offset)) = cert.obj_scale else {
        return if lattice_enabled {
            checked.lattice_min_f64
        } else {
            checked.safe_min_f64
        };
    };
    let target_rat = if lattice_enabled {
        detect_exact_obj_lattice(&cert.pre_proj_problem)
            .and_then(|lat| {
                let s = Rat128::from_f64_exact(lat.step)?;
                let o = Rat128::from_f64_exact(lat.offset)?;
                checked.exact_min_bound.ceil_to_lattice(s, o)
            })
            .unwrap_or(checked.exact_min_bound)
    } else {
        checked.exact_min_bound
    };
    let min_orig_off = to_min_val(cert.pre_proj_problem.obj_sense, orig_offset);
    if let (Some(step_r), Some(off_r)) = (
        Rat128::from_f64_exact(step),
        Rat128::from_f64_exact(min_orig_off),
    ) && let Some(scaled_r) = target_rat
        .checked_sub(off_r)
        .and_then(|d| d.checked_div(step_r))
    {
        return scaled_r.to_f64_down();
    }
    let unscaled = if lattice_enabled {
        checked.lattice_min_f64
    } else {
        checked.safe_min_f64
    };
    let raw = (unscaled - min_orig_off) / step;
    if raw.is_finite() {
        raw.next_down()
    } else {
        f64::NEG_INFINITY
    }
}

pub(super) fn handle_root_lp_status(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lp: &LpProblem,
    root_sol: &LpSolution,
    int_vars: &[usize],
    restart_idx: u32,
) -> Option<Box<SearchOutput>> {
    match root_sol.status {
        LpStatus::Infeasible => Some(finish_root_infeasible(st, restart_idx)),
        LpStatus::Unbounded => Some(Box::new(resolve_unbounded_root_lp(env, st, lp, int_vars))),
        LpStatus::TimeLimit | LpStatus::IterationLimit | LpStatus::NumericalError => {
            Some(finish_root_lp_stopped(env, st, lp, root_sol))
        }
        LpStatus::DualCutoff => Some(finish_root_dual_cutoff(st, lp, root_sol)),
        LpStatus::Optimal => {
            if restart_idx == 0 {
                st.metrics.telemetry.root_lp_bound = Some(root_sol.obj_value);
                st.metrics.telemetry.search.root_bound_before_cuts = Some(root_sol.obj_value);
                return apply_block_proj_checked_bound(env, st, lp, root_sol);
            }
            None
        }
    }
}

pub(super) fn apply_block_proj_checked_bound(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lp: &LpProblem,
    root_sol: &LpSolution,
) -> Option<Box<SearchOutput>> {
    let cert = st.block_proj_cert.as_deref()?;
    let scale_step = cert.obj_scale.map_or(1.0, |(s, _)| s);
    let mut proposed = Vec::new();
    for (lp_r, &y_scaled) in root_sol.row_duals.iter().enumerate() {
        if y_scaled == 0.0 || !y_scaled.is_finite() {
            continue;
        }
        if let Some(red_r) = lp.orig_row_map.get(lp_r).copied().flatten()
            && let Some(pre_r) = cert.reduced_to_pre_proj_row.get(red_r).copied().flatten()
        {
            let y_unscaled = y_scaled * scale_step;
            if y_unscaled.is_finite() {
                proposed.push((pre_r, y_unscaled));
            }
        }
    }
    let checked = compute_checked_price_bound(
        &cert.pre_proj_problem,
        &cert.complete_blocks,
        &proposed,
        BLOCK_PROJ_PRICE_MAX_DEN,
    )?;
    let lattice_enabled = env.config.toggles.is_enabled(Component::Lattice);
    let cert_min = scale_checked_bound_to_search_min(cert, &checked, lattice_enabled);
    if !cert_min.is_finite() {
        return None;
    }
    st.root_min_dual = st.root_min_dual.max(cert_min);
    st.certified_root_min_dual = Some(
        st.certified_root_min_dual
            .map_or(cert_min, |prev| prev.max(cert_min)),
    );
    if let Some(dbg) = st.debug_sol.as_ref()
        && st
            .inc
            .debug_sol_is_strictly_better(dbg.min_obj(env.orig_problem))
    {
        dbg.check_min_dual(env.orig_problem, cert_min, "block_proj_checked_price_bound");
    }
    st.is_certified_root_optimal()
        .then(|| st.finish_root_bound_closed(lp, env.budget, true))
}

pub(super) fn fallback_post_cut_lp_solve(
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
    fn concurrent_race_gate_respects_method_threads_determinism_toggle_and_nnz() {
        assert!(should_run_concurrent_root_race(
            LpMethod::Auto,
            2,
            false,
            true,
            100_000
        ));
        assert!(!should_run_concurrent_root_race(
            LpMethod::Auto,
            1,
            false,
            true,
            100_000
        ));
        assert!(!should_run_concurrent_root_race(
            LpMethod::Auto,
            4,
            true,
            true,
            250_000
        ));
        assert!(!should_run_concurrent_root_race(
            LpMethod::Auto,
            4,
            false,
            false,
            250_000
        ));
        assert!(!should_run_concurrent_root_race(
            LpMethod::Auto,
            4,
            false,
            true,
            99_999
        ));
        assert!(!should_run_concurrent_root_race(
            LpMethod::DualSimplex,
            4,
            false,
            true,
            250_000
        ));
        assert!(!should_run_concurrent_root_race(
            LpMethod::Barrier,
            4,
            false,
            true,
            250_000
        ));
    }
}
