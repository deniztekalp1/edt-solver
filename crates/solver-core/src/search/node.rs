//! Unified B&B node evaluation (bound reconstruction, FBBT, LP solve + retry, and worker execution)
//! shared by both the 1-thread serial loop and the deterministic batch-parallel workers.

use crate::budget::Budget;
use crate::index::NodeId;
use crate::lp::{Basis, DualSimplexSolver, LpConfig, LpProblem, LpSolution, LpStatus};
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, ObjSense};
use crate::search::branching::{BranchChoice, BranchCtx, BranchMut, select_branching_var};
use crate::search::conflict::{ConflictModel, ConflictPool, learn_conflict_from_node};
use crate::search::fbbt::FbbtWork;
use crate::search::heuristics::{polish_reduced_solution, verify_original_solution};
use crate::search::root_heuristics::run_serial_node_heuristics;
use crate::search::submip::{RcFixInput, apply_local_reduced_cost_fixing};
use crate::search::types::{
    BoundChange, BranchDir, BranchParentMeta, SearchNode, gap_closed, is_integer_feasible,
    make_branch_children, round_min_dual, to_min_obj,
};
use crate::search::{
    ABS_GAP_TOL, BOUND_TOL, LoopControl, MAX_CONFLICT_CLAUSES, MAX_PLUNGE_DEPTH, TreeEnv,
    TreeState, check_stop_limits,
};
use crate::stats::SolveStatus;
use std::sync::Arc;

/// Builds the node LP configuration with optional objective cutoff.
pub(super) fn build_node_lp_config(
    budget: Budget,
    lp_iters: u64,
    seed: u64,
    inc_min_obj: Option<f64>,
    obj_is_integral: bool,
) -> LpConfig {
    LpConfig {
        max_iters: budget.remaining_lp_iters(lp_iters, 25_000) as u64,
        time_limit_s: budget.lp_time_limit_s(f64::INFINITY),
        seed,
        dual_obj_cutoff: inc_min_obj.map(|b| {
            if obj_is_integral {
                b - 0.999
            } else {
                b - ABS_GAP_TOL * 0.5
            }
        }),
        ..LpConfig::default()
    }
}

/// Reconstructs `[node_lb, node_ub]` from `[root_lb, root_ub]` + `changes`. Returns `false` if domain is empty.
pub(super) fn apply_node_bounds(
    root_lb: &[f64],
    root_ub: &[f64],
    changes: &[BoundChange],
    node_lb: &mut [f64],
    node_ub: &mut [f64],
) -> bool {
    node_lb.copy_from_slice(root_lb);
    node_ub.copy_from_slice(root_ub);
    for bc in changes {
        let c = bc.col as usize;
        if bc.is_lower {
            node_lb[c] = node_lb[c].max(bc.bound);
        } else {
            node_ub[c] = node_ub[c].min(bc.bound);
        }
        if node_lb[c] > node_ub[c] + BOUND_TOL {
            return false;
        }
    }
    true
}

/// Solves a node LP with warm-start and retries from scratch with scaling on `NumericalError`.
pub(super) fn solve_node_lp_with_retry(
    lp_solver: &mut DualSimplexSolver,
    node_lb: &[f64],
    node_ub: &[f64],
    basis: Option<&Basis>,
    lp_cfg: &LpConfig,
) -> (LpSolution, u64) {
    let mut lp_sol = lp_solver.solve_with_bounds(node_lb, node_ub, basis, lp_cfg);
    let mut iters = lp_sol.iters;
    if lp_sol.status == LpStatus::NumericalError {
        let retry_cfg = LpConfig {
            use_scaling: true,
            ..lp_cfg.clone()
        };
        lp_sol = lp_solver.solve_with_bounds(node_lb, node_ub, None, &retry_cfg);
        iters += lp_sol.iters;
    }
    (lp_sol, iters)
}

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
    },
}

fn node_safe_dual(sol: &LpSolution, dual: f64, sense: ObjSense, integral: bool) -> f64 {
    let db = sol
        .safe_dual_bound
        .map_or(dual, |d| d.to_min(sense).value());
    round_min_dual(db.max(dual), integral)
}

fn finish_worker_lp(
    iters: u64,
    lp_sol: LpSolution,
    node: &SearchNode,
    worker: &mut ParallelWorker,
    env: &WorkerEvalEnv<'_>,
) -> WorkerNodeResult {
    let node_lp_min_obj = to_min_obj(env.orig_sense, lp_sol.obj_value);
    let node_safe_min_dual = node_safe_dual(
        &lp_sol,
        node.dual_bound,
        env.orig_sense,
        env.obj_is_integral,
    );
    let is_cutoff = lp_sol.status == LpStatus::DualCutoff;
    let int_orig_sol =
        (!is_cutoff && is_integer_feasible(&lp_sol.primal, env.int_vars)).then(|| {
            let mut polished = lp_sol.primal.clone();
            polish_reduced_solution(env.reduced, &mut polished);
            env.map.unmap_solution(&polished)
        });
    let mut extra_changes = if is_cutoff {
        Vec::new()
    } else {
        node.bound_changes.clone()
    };
    let mut rc_infeasible = is_cutoff;
    if !is_cutoff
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

enum SerialPop {
    Node(SearchNode),
    Continue,
    Break,
}

fn pop_next_serial_node(env: &TreeEnv<'_>, st: &mut TreeState) -> SerialPop {
    let node = if let Some(p_node) = st.active_plunge.take() {
        p_node
    } else if let Some(top) = st.open_nodes.pop() {
        st.plunge_steps = 0;
        top
    } else {
        return SerialPop::Break;
    };

    if let Some(best_min) = st.inc.min_obj
        && gap_closed(best_min, node.dual_bound)
    {
        if st.plunge_steps == 0
            && st
                .open_nodes
                .peek()
                .is_none_or(|n2| gap_closed(best_min, n2.dual_bound))
        {
            st.metrics.telemetry.search.nodes_pruned_bound += 1 + st.open_nodes.len() as u64;
            st.open_nodes.clear();
            return SerialPop::Break;
        }
        st.metrics.telemetry.search.nodes_pruned_bound += 1;
        st.plunge_steps = 0;
        return SerialPop::Continue;
    }

    if check_stop_limits(env, st) {
        st.open_nodes.push(node);
        return SerialPop::Break;
    }

    st.nodes_processed += 1;
    let d = node.depth as usize;
    if d > st.metrics.telemetry.search.max_depth {
        st.metrics.telemetry.search.max_depth = d;
    }
    if env.config.verbose && st.nodes_processed - st.last_log_nodes >= 500 {
        st.last_log_nodes = st.nodes_processed;
        let cur_min_db = st
            .open_nodes
            .peek()
            .map_or(node.dual_bound, |t| t.dual_bound.min(node.dual_bound));
        eprintln!(
            "nodes={} open={} dual={:.6} primal={:?} iters={} t={:.2}s",
            st.nodes_processed,
            st.open_nodes.len(),
            st.lp.to_orig_obj(cur_min_db),
            st.inc.orig_obj,
            st.metrics.lp_iters,
            env.budget.elapsed_secs()
        );
    }
    SerialPop::Node(node)
}

pub(super) fn run_serial_node_step(env: &TreeEnv<'_>, st: &mut TreeState) -> LoopControl {
    let node = match pop_next_serial_node(env, st) {
        SerialPop::Node(n) => n,
        SerialPop::Continue => return LoopControl::Continue,
        SerialPop::Break => return LoopControl::Break,
    };

    if !apply_node_bounds(
        &st.root_lb,
        &st.root_ub,
        &node.bound_changes,
        &mut st.node_lb,
        &mut st.node_ub,
    ) {
        st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
        st.plunge_steps = 0;
        return LoopControl::Continue;
    }

    if !st.fbbt.propagate_from_changes(
        &st.reduced,
        &st.lp,
        &mut st.node_lb,
        &mut st.node_ub,
        &node.bound_changes,
        &st.conflicts,
    ) {
        st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
        if node.depth <= 20 && st.conflicts.len() < MAX_CONFLICT_CLAUSES {
            let model = ConflictModel {
                reduced: &st.reduced,
                map: &st.map,
                lp: &st.lp,
                debug_sol: env.debug_sol,
            };
            learn_conflict_from_node(
                &model,
                &mut st.root_lb,
                &mut st.root_ub,
                &node.bound_changes,
                true,
                &mut st.conflict_ws,
                (&mut st.fbbt, &mut st.conflicts),
            );
        }
        st.plunge_steps = 0;
        return LoopControl::Continue;
    }

    let lp_cfg = build_node_lp_config(
        env.budget,
        st.metrics.lp_iters,
        env.config.seed,
        st.inc.min_obj,
        env.obj_is_integral,
    );
    let (lp_sol, iters) = solve_node_lp_with_retry(
        &mut st.lp_solver,
        &st.node_lb,
        &st.node_ub,
        node.basis.as_deref(),
        &lp_cfg,
    );
    st.metrics.lp_iters += iters;

    match lp_sol.status {
        LpStatus::Infeasible => {
            st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
            let w_lb = st.node_lb.clone();
            let w_ub = st.node_ub.clone();
            if st.handle_lp_infeasible(env, &node, lp_sol.farkas_ray.as_deref(), (&w_lb, &w_ub)) {
                st.open_nodes.clear();
                st.active_plunge = None;
                return LoopControl::Break;
            }
            st.plunge_steps = 0;
            return LoopControl::Continue;
        }
        LpStatus::TimeLimit
        | LpStatus::IterationLimit
        | LpStatus::NumericalError
        | LpStatus::Unbounded => {
            st.open_nodes.push(node);
            st.incomplete = true;
            st.stop_reason = if env.budget.lp_iters_exceeded(st.metrics.lp_iters)
                || lp_sol.status == LpStatus::IterationLimit
            {
                SolveStatus::IterationLimit
            } else {
                SolveStatus::TimeLimit
            };
            return LoopControl::Break;
        }
        LpStatus::DualCutoff | LpStatus::Optimal => {}
    }

    process_optimal_serial_node(env, st, node, lp_sol)
}

fn process_optimal_serial_node(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    node: SearchNode,
    lp_sol: LpSolution,
) -> LoopControl {
    let node_lp_min_obj = to_min_obj(env.orig_problem.obj_sense, lp_sol.obj_value);
    let node_safe_min_dual = node_safe_dual(
        &lp_sol,
        node.dual_bound,
        env.orig_problem.obj_sense,
        env.obj_is_integral,
    );

    if let Some(bvar) = node.branched_var {
        let gain = (node_lp_min_obj - node.parent_lp_obj).max(0.0);
        st.pseudocosts
            .record(bvar, node.branch_dir, gain, node.parent_frac);
    }

    if lp_sol.status == LpStatus::DualCutoff
        || st
            .inc
            .min_obj
            .is_some_and(|bm| gap_closed(bm, node_safe_min_dual))
    {
        st.metrics.telemetry.search.nodes_pruned_bound += 1;
        st.plunge_steps = 0;
        return LoopControl::Continue;
    }

    if is_integer_feasible(&lp_sol.primal, &st.int_vars) {
        let mut polished = lp_sol.primal.clone();
        polish_reduced_solution(&st.reduced, &mut polished);
        let orig_vals = st.map.unmap_solution(&polished);
        let accepted = st.inc.try_accept(
            env.orig_problem,
            orig_vals.clone(),
            node.id,
            env.budget,
            &mut st.trace,
        );
        if accepted || verify_original_solution(env.orig_problem, &orig_vals).is_some() {
            st.metrics.telemetry.search.nodes_integral += 1;
            if !st.maybe_propagate_global_units() {
                st.open_nodes.clear();
                st.active_plunge = None;
                return LoopControl::Break;
            }
            st.plunge_steps = 0;
            return LoopControl::Continue;
        }
    }

    if env.config.enable_heuristics
        && run_serial_node_heuristics(env, st, node.id, node_safe_min_dual, &lp_sol)
    {
        st.metrics.telemetry.search.nodes_pruned_bound += 1;
        st.plunge_steps = 0;
        return LoopControl::Continue;
    }

    let mut extra_changes = node.bound_changes;
    if let Some(best_min) = st.inc.min_obj
        && let Some(exact_dual) = lp_sol.safe_dual_bound
    {
        let rc_in = RcFixInput {
            reduced: &st.reduced,
            reduced_costs: &lp_sol.reduced_costs,
            basis: &lp_sol.basis,
            exact_dual,
            orig_sense: env.orig_problem.obj_sense,
            inc_min_obj: best_min,
        };
        if !apply_local_reduced_cost_fixing(
            &rc_in,
            &mut st.node_lb,
            &mut st.node_ub,
            &mut extra_changes,
        ) {
            st.metrics.telemetry.search.nodes_pruned_bound += 1;
            if !st.maybe_propagate_global_units() {
                st.open_nodes.clear();
                st.active_plunge = None;
                return LoopControl::Break;
            }
            st.plunge_steps = 0;
            return LoopControl::Continue;
        }
    }

    branch_serial_node(
        env,
        st,
        node.depth,
        (node_lp_min_obj, node_safe_min_dual),
        &lp_sol.primal,
        Arc::new(lp_sol.basis),
        extra_changes,
    );
    LoopControl::Continue
}

fn branch_serial_node(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    depth: u32,
    node_bounds: (f64, f64),
    primal: &[f64],
    child_basis: Arc<Basis>,
    mut extra_changes: Vec<BoundChange>,
) {
    let (node_lp_min_obj, node_safe_min_dual) = node_bounds;
    let use_sb = env.config.enable_strong_branching
        && depth <= 12
        && st.sb_lp_iters <= (st.metrics.lp_iters / 4) + 6_000;
    let choice = select_branching_var(
        &BranchCtx {
            reduced: &st.reduced,
            node_lb: &st.node_lb,
            node_ub: &st.node_ub,
            primal,
            basis: &child_basis,
            int_vars: &st.int_vars,
            conflicts: &st.conflicts,
            parent_min_obj: node_lp_min_obj,
            inc_min_obj: st.inc.min_obj,
            enable_strong_branching: use_sb,
            depth,
            seed: env.config.seed,
            threads: env.num_workers,
            budget: env.budget,
        },
        &mut BranchMut {
            lp_solver: &mut st.lp_solver,
            sb_lb: &mut st.sb_lb,
            sb_ub: &mut st.sb_ub,
            pseudocosts: &mut st.pseudocosts,
            lp_iters: &mut st.metrics.lp_iters,
            sb_lp_iters: &mut st.sb_lp_iters,
            telemetry: &mut st.metrics.telemetry,
        },
    );

    match choice {
        BranchChoice::Infeasible => {
            st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
            st.plunge_steps = 0;
        }
        BranchChoice::AllIntegral => {
            st.metrics.telemetry.search.nodes_integral += 1;
            st.plunge_steps = 0;
        }
        BranchChoice::DomainFixed {
            var,
            is_lower,
            bound,
        } => {
            extra_changes.push(BoundChange {
                col: var as u32,
                is_lower,
                bound,
                from_rc_fix: false,
            });
            let child = SearchNode {
                id: NodeId(st.next_node_id),
                depth: depth + 1,
                dual_bound: node_safe_min_dual,
                bound_changes: extra_changes,
                basis: Some(child_basis),
                branched_var: None,
                branch_dir: BranchDir::Down,
                parent_lp_obj: node_lp_min_obj,
                parent_frac: 0.5,
            };
            st.next_node_id += 1;
            push_single_child(st, child);
        }
        BranchChoice::Branch(bvar) => {
            let meta = BranchParentMeta {
                bvar,
                x_val: primal[bvar],
                depth,
                dual_bound: node_safe_min_dual,
                parent_lp_obj: node_lp_min_obj,
                basis: &child_basis,
            };
            let (left, right) = make_branch_children(&meta, extra_changes, &mut st.next_node_id);
            let est_down = st.pseudocosts.avg_down(bvar) * left.parent_frac;
            let est_up = st.pseudocosts.avg_up(bvar) * right.parent_frac;
            let (preferred, other) = if est_down <= est_up {
                (left, right)
            } else {
                (right, left)
            };
            st.open_nodes.push(other);
            push_single_child(st, preferred);
        }
    }
}

fn push_single_child(st: &mut TreeState, child: SearchNode) {
    if st.plunge_steps < MAX_PLUNGE_DEPTH {
        st.active_plunge = Some(child);
        st.plunge_steps += 1;
    } else {
        st.open_nodes.push(child);
        st.plunge_steps = 0;
    }
    st.record_open_nodes();
}
