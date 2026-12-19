use crate::budget::{Budget, is_interrupted};
use crate::lp::{Basis, DualSimplexSolver, LpConfig, LpProblem, LpSolution, LpStatus};
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::search::ABS_GAP_TOL;
use crate::search::telemetry::SearchMetrics;
use crate::search::tree_cuts::{record_basis_migration_tel, resolve_node_basis_for_epoch};
use crate::search::types::SearchNode;
use crate::search::{TreeEnv, TreeState};
use crate::stats::{LpTelemetry, SolveStatus};

pub(super) struct NodeLpOut {
    pub(super) sol: LpSolution,
    pub(super) iters: u64,
    pub(super) recovered: bool,
    pub(super) extra_tel: Option<LpTelemetry>,
    pub(super) safe_dual_tel: LpTelemetry,
}

pub(super) fn build_node_lp_config(
    budget: Budget,
    lp_iters: u64,
    seed: u64,
    inc_min_obj: Option<f64>,
    obj_is_integral: bool,
) -> LpConfig {
    LpConfig {
        max_iters: budget.global_remaining_lp_iters(lp_iters),
        time_limit_s: budget.lp_time_limit_s(f64::INFINITY),
        seed,
        dual_obj_cutoff: inc_min_obj.map(|b| {
            if obj_is_integral {
                b - 0.999
            } else {
                b - ABS_GAP_TOL * 0.5
            }
        }),
        recover_safe_dual_before_refactor: true,
        ..LpConfig::default()
    }
}

pub(super) fn solve_unscaled_fallback(
    lp: &LpProblem,
    bounds: (&[f64], &[f64]),
    base_cfg: &LpConfig,
    rem_iters: u64,
    budget: Budget,
) -> (DualSimplexSolver, LpSolution) {
    let mut unscaled = DualSimplexSolver::new(lp, false);
    let cfg = LpConfig {
        max_iters: rem_iters,
        time_limit_s: budget.lp_time_limit_s(base_cfg.time_limit_s),
        seed: base_cfg.seed.wrapping_add(0x9e37_79b9),
        use_scaling: false,
        ..base_cfg.clone()
    };
    let mut sol = unscaled.solve_with_bounds(bounds.0, bounds.1, None, &cfg);
    sol.basis.dse_weights = None;
    (unscaled, sol)
}

pub(super) fn solve_node_lp_with_retry(
    lp_solver: &mut DualSimplexSolver,
    lp: &LpProblem,
    bounds: (&[f64], &[f64]),
    basis: Option<&Basis>,
    lp_cfg: &LpConfig,
    budget: Budget,
) -> NodeLpOut {
    let mut lp_sol = lp_solver.solve_with_bounds(bounds.0, bounds.1, basis, lp_cfg);
    let mut iters = lp_sol.iters;
    let mut safe_dual_tel = lp_sol.telemetry;
    let mut extra_tel = None;
    if lp_sol.status != LpStatus::NumericalError {
        return NodeLpOut {
            sol: lp_sol,
            iters,
            recovered: false,
            extra_tel,
            safe_dual_tel,
        };
    }
    if basis.is_some() && !budget.is_time_exceeded() {
        let rem = lp_cfg.max_iters.saturating_sub(iters);
        if rem > 0 {
            let retry_cfg = LpConfig {
                max_iters: rem,
                time_limit_s: budget.lp_time_limit_s(lp_cfg.time_limit_s),
                use_scaling: true,
                ..lp_cfg.clone()
            };
            lp_sol = lp_solver.solve_with_bounds(bounds.0, bounds.1, None, &retry_cfg);
            iters += lp_sol.iters;
            safe_dual_tel.merge(&lp_sol.telemetry);
        }
    }
    if lp_sol.status == LpStatus::NumericalError && !budget.is_time_exceeded() {
        let rem = lp_cfg.max_iters.saturating_sub(iters);
        if rem > 0 {
            let (mut unscaled, sol) = solve_unscaled_fallback(lp, bounds, lp_cfg, rem, budget);
            iters += sol.iters;
            safe_dual_tel.merge(&sol.telemetry);
            extra_tel = Some(unscaled.take_telemetry());
            lp_sol = sol;
        }
    }
    let recovered = matches!(
        lp_sol.status,
        LpStatus::Optimal | LpStatus::DualCutoff | LpStatus::Infeasible
    );
    NodeLpOut {
        sol: lp_sol,
        iters,
        recovered,
        extra_tel,
        safe_dual_tel,
    }
}

pub(super) fn solve_root_lp_with_recovery(
    lp: &LpProblem,
    budget: Budget,
    seed: u64,
    metrics: &mut SearchMetrics,
) -> (DualSimplexSolver, LpSolution) {
    let mark = ProfileMark::start();
    let mut solver = DualSimplexSolver::new(lp, true);
    let base_cfg = LpConfig {
        max_iters: budget.global_remaining_lp_iters(metrics.lp_iters),
        time_limit_s: budget.lp_time_limit_s(f64::INFINITY),
        seed,
        ..LpConfig::default()
    };
    let mut sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &base_cfg);
    metrics
        .profiler
        .record_lp_split(ProfileComponent::RootLpSimplex, mark, &sol.telemetry);
    metrics.lp_iters += sol.iters;
    metrics.telemetry.lp.merge(&solver.take_telemetry());
    if sol.status != LpStatus::NumericalError {
        return (solver, sol);
    }
    let retry_iters = budget.global_remaining_lp_iters(metrics.lp_iters);
    if budget.is_time_exceeded() || retry_iters == 0 {
        return (solver, sol);
    }
    let rmark = ProfileMark::start();
    let (mut unscaled, retry_sol) =
        solve_unscaled_fallback(lp, (&lp.col_lb, &lp.col_ub), &base_cfg, retry_iters, budget);
    metrics
        .profiler
        .record_lp_split(ProfileComponent::RootLpSimplex, rmark, &retry_sol.telemetry);
    metrics.lp_iters += retry_sol.iters;
    metrics.telemetry.lp.merge(&unscaled.take_telemetry());
    if !matches!(
        retry_sol.status,
        LpStatus::NumericalError | LpStatus::TimeLimit | LpStatus::IterationLimit
    ) {
        metrics.telemetry.search.numerical_recoveries += 1;
        solver = unscaled;
    }
    sol = retry_sol;
    (solver, sol)
}

pub(super) fn solve_serial_node_lp(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    node: &SearchNode,
    lp_cfg: &LpConfig,
) -> NodeLpOut {
    let lp_mark = ProfileMark::start();
    let (warm_basis, resolve_kind) = resolve_node_basis_for_epoch(
        node.basis.as_ref(),
        st.root_basis.as_deref(),
        true,
        &st.lp_epoch,
        &mut st.basis_unpack_buf,
    );
    let lp_out = solve_node_lp_with_retry(
        &mut st.lp_solver,
        &st.lp_epoch.lp,
        (&st.node_lb, &st.node_ub),
        warm_basis,
        lp_cfg,
        env.budget,
    );
    record_basis_migration_tel(
        &mut st.metrics.telemetry.lp_epochs,
        resolve_kind,
        lp_out.iters,
        lp_out.safe_dual_tel.refactorizations,
    );
    st.metrics
        .profiler
        .record_lp_split(ProfileComponent::NodeLp, lp_mark, &lp_out.safe_dual_tel);
    st.metrics.lp_iters += lp_out.iters;
    if let Some(tel) = lp_out.extra_tel {
        st.metrics.telemetry.lp.merge(&tel);
    }
    if lp_out.recovered {
        st.metrics.telemetry.search.numerical_recoveries += 1;
    }
    lp_out
}

pub(super) fn serial_lp_stop_reason(
    budget: Budget,
    lp_iters: u64,
    status: LpStatus,
) -> SolveStatus {
    if is_interrupted() {
        SolveStatus::Interrupted
    } else if budget.is_work_exceeded() {
        SolveStatus::WorkLimit
    } else if budget.lp_iters_exceeded(lp_iters) || status == LpStatus::IterationLimit {
        SolveStatus::IterationLimit
    } else {
        SolveStatus::TimeLimit
    }
}
