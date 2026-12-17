//! Thread-private parallel B&B worker evaluation using the shared node core helpers.

use crate::budget::Budget;
use crate::lp::{Basis, DualSimplexSolver, LpConfig, LpProblem, LpSolution, LpStatus};
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, ObjSense};
use crate::search::conflict::{ConflictPool, WatchState};
use crate::search::fbbt::FbbtWork;
use crate::search::leaf::{IntegralLeafOutcome, LeafBounds, LeafVerifyCtx, resolve_integral_leaf};
use crate::search::node::{apply_node_bounds, node_safe_dual, solve_node_lp_with_retry};
use crate::search::submip::{RcFixInput, apply_local_reduced_cost_fixing};
use crate::search::telemetry::SearchMetrics;
use crate::search::types::{BoundChange, SearchNode, gap_closed, is_integer_feasible, to_min_obj};
use crate::stats::LpTelemetry;

/// Persistent worker state owned by each thread in deterministic batch-parallel B&B.
pub(super) struct ParallelWorker {
    pub(super) lp_solver: DualSimplexSolver,
    pub(super) fbbt: FbbtWork,
    pub(super) watches: WatchState,
    pub(super) node_lb: Vec<f64>,
    pub(super) node_ub: Vec<f64>,
}

/// Shared immutable context passed to every parallel worker during a batch.
#[derive(Clone, Copy)]
pub(super) struct WorkerEvalEnv<'a> {
    pub(super) orig_problem: &'a MipProblem,
    pub(super) reduced: &'a MipProblem,
    pub(super) map: &'a PresolveMap,
    pub(super) lp: &'a LpProblem,
    pub(super) root_lb: &'a [f64],
    pub(super) root_ub: &'a [f64],
    pub(super) conflicts: &'a ConflictPool,
    pub(super) int_vars: &'a [usize],
    pub(super) orig_sense: ObjSense,
    pub(super) obj_is_integral: bool,
    pub(super) inc_min_snap: Option<f64>,
    pub(super) budget: Budget,
    pub(super) seed: u64,
    pub(super) lp_cfg: &'a LpConfig,
}

/// Output of a node LP solve including retry/fallback metadata.
pub(super) struct NodeLpOut {
    pub(super) sol: LpSolution,
    pub(super) iters: u64,
    pub(super) recovered: bool,
    pub(super) extra_tel: Option<LpTelemetry>,
}

/// Runs one deterministic unscaled LP fallback solve using remaining budget.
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

/// Solves a root LP with scaling and retries once unscaled on `LpStatus::NumericalError`.
pub(super) fn solve_root_lp_with_recovery(
    lp: &LpProblem,
    budget: Budget,
    seed: u64,
    metrics: &mut SearchMetrics,
) -> (DualSimplexSolver, LpSolution) {
    let mut solver = DualSimplexSolver::new(lp, true);
    let base_cfg = LpConfig {
        max_iters: budget.remaining_lp_iters(metrics.lp_iters, 200_000) as u64,
        time_limit_s: budget.lp_time_limit_s(f64::INFINITY),
        seed,
        ..LpConfig::default()
    };
    let mut sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &base_cfg);
    metrics.lp_iters += sol.iters;
    metrics.telemetry.lp.merge(&solver.take_telemetry());
    if sol.status != LpStatus::NumericalError {
        return (solver, sol);
    }
    let retry_iters = budget.remaining_lp_iters(metrics.lp_iters, 200_000) as u64;
    if budget.is_time_exceeded() || retry_iters == 0 {
        return (solver, sol);
    }
    let (mut unscaled, retry_sol) =
        solve_unscaled_fallback(lp, (&lp.col_lb, &lp.col_ub), &base_cfg, retry_iters, budget);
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

pub(super) struct BatchNodeOutcome {
    pub(super) batch_idx: usize,
    pub(super) node: SearchNode,
    pub(super) recovered: bool,
    pub(super) extra_lp_tel: Option<LpTelemetry>,
    pub(super) result: WorkerNodeResult,
}

pub(super) struct OptimalNodeResult {
    pub(super) iters: u64,
    pub(super) node_lp_min_obj: f64,
    pub(super) node_safe_min_dual: f64,
    pub(super) rc_infeasible: bool,
    pub(super) primal: Vec<f64>,
    pub(super) basis: Basis,
    pub(super) extra_changes: Vec<BoundChange>,
    pub(super) int_orig_sol: Option<Vec<f64>>,
    pub(super) leaf_unresolved: bool,
}

pub(super) enum WorkerNodeResult {
    FbbtInfeasible,
    LpInfeasible {
        iters: u64,
        farkas_ray: Option<Vec<(usize, f64)>>,
        node_lb: Vec<f64>,
        node_ub: Vec<f64>,
    },
    Incomplete {
        iters: u64,
    },
    UnresolvedNumerical {
        iters: u64,
    },
    Optimal(Box<OptimalNodeResult>),
}

fn finish_worker_lp(
    mut iters: u64,
    mut lp_sol: LpSolution,
    node: &SearchNode,
    worker: &mut ParallelWorker,
    env: &WorkerEvalEnv<'_>,
) -> WorkerNodeResult {
    let mut node_lp_min_obj = to_min_obj(env.orig_sense, lp_sol.obj_value);
    let mut node_safe_min_dual = node_safe_dual(
        &lp_sol,
        node.dual_bound,
        env.orig_sense,
        env.obj_is_integral,
    );
    let is_cutoff = lp_sol.status == LpStatus::DualCutoff;
    let mut int_orig_sol = None;
    let mut leaf_unresolved = false;
    if !is_cutoff && is_integer_feasible(&lp_sol.primal, env.int_vars) {
        let leaf_ctx = LeafVerifyCtx {
            orig_problem: env.orig_problem,
            reduced: env.reduced,
            map: env.map,
            lp: env.lp,
            int_vars: env.int_vars,
            budget: env.budget,
            seed: env.seed,
        };
        let bounds = LeafBounds {
            lb: &worker.node_lb,
            ub: &worker.node_ub,
            safe_min_dual: node_safe_min_dual,
        };
        let mut dummy_tel = LpTelemetry::default();
        match resolve_integral_leaf(&leaf_ctx, bounds, &lp_sol, &mut iters, &mut dummy_tel) {
            IntegralLeafOutcome::Verified(vals) => int_orig_sol = Some(vals),
            IntegralLeafOutcome::Infeasible => {
                return WorkerNodeResult::LpInfeasible {
                    iters,
                    farkas_ray: None,
                    node_lb: worker.node_lb.clone(),
                    node_ub: worker.node_ub.clone(),
                };
            }
            IntegralLeafOutcome::Fractional(tight_sol) => {
                lp_sol = *tight_sol;
                node_lp_min_obj = to_min_obj(env.orig_sense, lp_sol.obj_value);
                node_safe_min_dual = node_safe_dual(
                    &lp_sol,
                    node_safe_min_dual,
                    env.orig_sense,
                    env.obj_is_integral,
                );
            }
            IntegralLeafOutcome::Unresolved { incumbent } => {
                int_orig_sol = incumbent;
                leaf_unresolved = true;
            }
        }
    }
    let mut extra_changes = if is_cutoff {
        Vec::new()
    } else {
        node.bound_changes.clone()
    };
    let mut rc_infeasible = is_cutoff;
    if !is_cutoff
        && !leaf_unresolved
        && int_orig_sol.is_none()
        && let Some(best_min) = env.inc_min_snap
        && !gap_closed(best_min, node_safe_min_dual)
        && let Some(exact_dual) = lp_sol.safe_dual_bound
    {
        let rc_in = RcFixInput {
            reduced: env.reduced,
            reduced_costs: &lp_sol.reduced_costs,
            basis: &lp_sol.basis,
            exact_dual,
            orig_sense: env.orig_sense,
            inc_min_obj: best_min,
        };
        rc_infeasible = !apply_local_reduced_cost_fixing(
            &rc_in,
            &mut worker.node_lb,
            &mut worker.node_ub,
            &mut extra_changes,
        );
    }
    WorkerNodeResult::Optimal(Box::new(OptimalNodeResult {
        iters,
        node_lp_min_obj,
        node_safe_min_dual,
        primal: if is_cutoff { Vec::new() } else { lp_sol.primal },
        basis: lp_sol.basis,
        extra_changes,
        rc_infeasible,
        int_orig_sol,
        leaf_unresolved,
    }))
}

/// Evaluates a single B&B node on a thread-private `ParallelWorker` using the shared core helpers.
pub(super) fn eval_node_on_worker(
    batch_idx: usize,
    node: SearchNode,
    worker: &mut ParallelWorker,
    env: &WorkerEvalEnv<'_>,
) -> BatchNodeOutcome {
    crate::work::add((env.lp.num_rows + env.lp.num_cols + 64) as u64);
    let bounds_ok = apply_node_bounds(
        env.root_lb,
        env.root_ub,
        &node.bound_changes,
        &mut worker.node_lb,
        &mut worker.node_ub,
    );
    worker
        .watches
        .sync_from(env.conflicts.store(), env.root_lb, env.root_ub);
    if !bounds_ok
        || !worker.fbbt.propagate_from_changes_readonly(
            env.reduced,
            env.lp,
            (&mut worker.node_lb, &mut worker.node_ub),
            &node.bound_changes,
            (env.conflicts.store(), &mut worker.watches),
        )
    {
        return BatchNodeOutcome {
            batch_idx,
            node,
            recovered: false,
            extra_lp_tel: None,
            result: WorkerNodeResult::FbbtInfeasible,
        };
    }

    let lp_out = solve_node_lp_with_retry(
        &mut worker.lp_solver,
        env.lp,
        (&worker.node_lb, &worker.node_ub),
        node.basis.as_deref(),
        env.lp_cfg,
        env.budget,
    );
    let iters = lp_out.iters;
    let lp_sol = lp_out.sol;

    let result = match lp_sol.status {
        LpStatus::Infeasible => WorkerNodeResult::LpInfeasible {
            iters,
            farkas_ray: lp_sol.farkas_ray,
            node_lb: worker.node_lb.clone(),
            node_ub: worker.node_ub.clone(),
        },
        LpStatus::TimeLimit | LpStatus::IterationLimit => WorkerNodeResult::Incomplete { iters },
        LpStatus::NumericalError | LpStatus::Unbounded => {
            WorkerNodeResult::UnresolvedNumerical { iters }
        }
        LpStatus::DualCutoff | LpStatus::Optimal => {
            finish_worker_lp(iters, lp_sol, &node, worker, env)
        }
    };

    BatchNodeOutcome {
        batch_idx,
        node,
        recovered: lp_out.recovered,
        extra_lp_tel: lp_out.extra_tel,
        result,
    }
}
