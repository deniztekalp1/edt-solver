use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use crate::budget::Budget;
use crate::lp::{
    DualSimplexSolver, LpConfig, LpMethod, LpProblem, LpSolution, LpStatus,
    solve_lp_barrier_with_crossover,
};
use crate::search::root::{RootEnv, RootState};
use crate::search::telemetry::SearchMetrics;
use crate::search::worker::{solve_root_lp_with_recovery, solve_unscaled_fallback};
use crate::stats::LpTelemetry;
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
    st: &mut RootState,
    lean_lp: &LpProblem,
    seed: u64,
) -> (DualSimplexSolver, LpSolution) {
    let barrier_enabled = env.config.toggles.is_enabled(Component::Barrier);
    if env.config.lp_method == LpMethod::Barrier && barrier_enabled {
        let cfg = root_lp_config(env.budget, st.metrics.lp_iters, seed, None);
        let (mut solver, sol) = solve_lp_barrier_with_crossover(lean_lp, &cfg);
        st.metrics.lp_iters += sol.iters;
        st.metrics.telemetry.lp.merge(&solver.take_telemetry());
        return (solver, sol);
    }

    if should_run_concurrent_root_race(
        env.config.lp_method,
        env.config.threads,
        env.budget.is_deterministic(),
        barrier_enabled,
        lean_lp.row_vals.len(),
    ) {
        return solve_root_lp_concurrent_race(lean_lp, env.budget, seed, &mut st.metrics);
    }

    solve_root_lp_with_recovery(lean_lp, env.budget, seed, &mut st.metrics)
}

fn root_lp_config(
    budget: Budget,
    used_iters: u64,
    seed: u64,
    cancel_flag: Option<Arc<AtomicBool>>,
) -> LpConfig {
    LpConfig {
        max_iters: budget.remaining_lp_iters(used_iters, 200_000) as u64,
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
    let (mut solver, mut sol) = {
        let _collect = WorkCollect::new(&mut work_units);
        let mut s = DualSimplexSolver::new(lp, true);
        let base_cfg = root_lp_config(budget, used_iters, seed, Some(Arc::clone(cancel)));
        let sol0 = s.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &base_cfg);
        total_iters += sol0.iters;
        telemetry.merge(&s.take_telemetry());

        let mut res = (s, sol0);
        if res.1.status == LpStatus::NumericalError
            && !cancel.load(Ordering::Relaxed)
            && !budget.is_time_exceeded()
        {
            let retry_iters = budget.remaining_lp_iters(used_iters + total_iters, 200_000) as u64;
            if retry_iters > 0 {
                let (mut unscaled, retry_sol) = solve_unscaled_fallback(
                    lp,
                    (&lp.col_lb, &lp.col_ub),
                    &base_cfg,
                    retry_iters,
                    budget,
                );
                total_iters += retry_sol.iters;
                telemetry.merge(&unscaled.take_telemetry());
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
            let (mut solver, sol) = {
                let _collect = WorkCollect::new(&mut work_units);
                let cfg = root_lp_config(budget, used_iters, seed, Some(Arc::clone(&cancel_bar)));
                solve_lp_barrier_with_crossover(lp, &cfg)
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
    metrics.telemetry.search.numerical_recoveries += winner.recoveries;
    (winner.solver, winner.sol)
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
