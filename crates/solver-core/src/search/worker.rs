//! Thread-private parallel B&B worker evaluation using the shared node core helpers.

use crate::budget::Budget;
use crate::lp::{Basis, DualSimplexSolver, LpConfig, LpProblem, LpSolution, LpStatus};
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, ObjSense};
use crate::search::conflict::ConflictPool;
use crate::search::fbbt::FbbtWork;
use crate::search::leaf::{IntegralLeafOutcome, LeafBounds, LeafVerifyCtx, resolve_integral_leaf};
use crate::search::node::{apply_node_bounds, node_safe_dual, solve_node_lp_with_retry};
use crate::search::submip::{RcFixInput, apply_local_reduced_cost_fixing};
use crate::search::types::{BoundChange, SearchNode, gap_closed, is_integer_feasible, to_min_obj};
use crate::stats::LpTelemetry;

/// Persistent worker state owned by each thread in deterministic batch-parallel B&B.
pub(super) struct ParallelWorker {
    pub(super) lp_solver: DualSimplexSolver,
    pub(super) fbbt: FbbtWork,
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

pub(super) struct BatchNodeOutcome {
    pub(super) batch_idx: usize,
    pub(super) node: SearchNode,
    pub(super) result: WorkerNodeResult,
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
    Optimal {
        iters: u64,
        node_lp_min_obj: f64,
        node_safe_min_dual: f64,
        primal: Vec<f64>,
        basis: Basis,
        extra_changes: Vec<BoundChange>,
        rc_infeasible: bool,
        int_orig_sol: Option<Vec<f64>>,
        leaf_unresolved: bool,
    },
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
    WorkerNodeResult::Optimal {
        iters,
        node_lp_min_obj,
        node_safe_min_dual,
        primal: if is_cutoff { Vec::new() } else { lp_sol.primal },
        basis: lp_sol.basis,
        extra_changes,
        rc_infeasible,
        int_orig_sol,
        leaf_unresolved,
    }
}

/// Evaluates a single B&B node on a thread-private `ParallelWorker` using the shared core helpers.
pub(super) fn eval_node_on_worker(
    batch_idx: usize,
    node: SearchNode,
    worker: &mut ParallelWorker,
    env: &WorkerEvalEnv<'_>,
) -> BatchNodeOutcome {
    let bounds_ok = apply_node_bounds(
        env.root_lb,
        env.root_ub,
        &node.bound_changes,
        &mut worker.node_lb,
        &mut worker.node_ub,
    );
    if !bounds_ok
        || !worker.fbbt.propagate_from_changes(
            env.reduced,
            env.lp,
            &mut worker.node_lb,
            &mut worker.node_ub,
            &node.bound_changes,
            env.conflicts,
        )
    {
        return BatchNodeOutcome {
            batch_idx,
            node,
            result: WorkerNodeResult::FbbtInfeasible,
        };
    }

    let (lp_sol, iters) = solve_node_lp_with_retry(
        &mut worker.lp_solver,
        &worker.node_lb,
        &worker.node_ub,
        node.basis.as_deref(),
        env.lp_cfg,
    );

    let result = match lp_sol.status {
        LpStatus::Infeasible => WorkerNodeResult::LpInfeasible {
            iters,
            farkas_ray: lp_sol.farkas_ray,
            node_lb: worker.node_lb.clone(),
            node_ub: worker.node_ub.clone(),
        },
        LpStatus::TimeLimit
        | LpStatus::IterationLimit
        | LpStatus::NumericalError
        | LpStatus::Unbounded => WorkerNodeResult::Incomplete { iters },
        LpStatus::DualCutoff | LpStatus::Optimal => {
            finish_worker_lp(iters, lp_sol, &node, worker, env)
        }
    };

    BatchNodeOutcome {
        batch_idx,
        node,
        result,
    }
}
