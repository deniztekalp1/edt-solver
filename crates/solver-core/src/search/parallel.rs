//! Deterministic batch-parallel B&B execution and periodic parallel RINS polishing.

use crate::budget::Budget;
use crate::lp::{LpConfig, LpStatus};
use crate::search::MAX_CONFLICT_DEPTH;
use crate::search::branching::{BranchChoice, BranchCtx, BranchMut, select_branching_var};
use crate::search::conflict::{ConflictModel, learn_conflict_from_node};
use crate::search::heuristics::verify_original_solution;
use crate::search::leaf::record_unresolved_dual;
use crate::search::node::build_node_lp_config;
use crate::search::submip::{SubMipReq, try_rins_submip};
use crate::search::telemetry::run_timed_heuristic;
use crate::search::types::{BoundChange, BranchParentMeta, SearchNode, gap_closed, push_children};
use crate::search::worker::{
    BatchNodeOutcome, OptimalNodeResult, ParallelWorker, WorkerEvalEnv, WorkerNodeResult,
    eval_node_on_worker,
};
use crate::search::{LoopControl, TreeEnv, TreeState, check_stop_limits};
use crate::stats::{LpTelemetry, SolveStatus};
use crate::toggles::Component;
use std::sync::Arc;

struct WorkerBatchItem {
    outcome: BatchNodeOutcome,
    budget_throttled: bool,
    worker_work: u64,
}

fn outcome_lp_iters(res: &WorkerNodeResult) -> u64 {
    match res {
        WorkerNodeResult::FbbtInfeasible => 0,
        WorkerNodeResult::LpInfeasible { iters, .. }
        | WorkerNodeResult::Incomplete { iters }
        | WorkerNodeResult::UnresolvedNumerical { iters } => *iters,
        WorkerNodeResult::Optimal(opt) => opt.iters,
    }
}

fn collect_scoped_results<T>(
    handles: Vec<std::thread::ScopedJoinHandle<'_, Vec<T>>>,
) -> (Vec<T>, bool) {
    let mut out = Vec::new();
    let mut worker_failed = false;
    for h in handles {
        match h.join() {
            Ok(mut chunk) => out.append(&mut chunk),
            Err(_) => worker_failed = true,
        }
    }
    (out, worker_failed)
}

fn handle_worker_failure(st: &mut TreeState, batch_min_dual: f64, items: Vec<WorkerBatchItem>) {
    for item in items {
        crate::work::add(item.worker_work);
        st.metrics.lp_iters += outcome_lp_iters(&item.outcome.result);
        st.open_nodes.push(item.outcome.node);
    }
    st.worker_failed = true;
    st.incomplete = true;
    st.stop_reason = SolveStatus::Unknown;
    st.lost_node_min_dual = Some(
        st.lost_node_min_dual
            .map_or(batch_min_dual, |prev| prev.min(batch_min_dual)),
    );
}

fn run_worker_bucket(
    jobs: Vec<(usize, SearchNode)>,
    worker: &mut ParallelWorker,
    eval_env: WorkerEvalEnv<'_>,
    base_lp_cfg: &LpConfig,
    worker_iter_cap: Option<u64>,
    worker_work_cap: Option<u64>,
) -> Vec<WorkerBatchItem> {
    let mut worker_used_iters = 0u64;
    let mut out = Vec::with_capacity(jobs.len());
    for (b_idx, node) in jobs {
        let mut node_cfg = base_lp_cfg.clone();
        let mut throttled_cap = None;
        if let Some(worker_cap) = worker_iter_cap {
            let rem = worker_cap.saturating_sub(worker_used_iters);
            if rem == 0 {
                out.push(WorkerBatchItem {
                    outcome: BatchNodeOutcome {
                        batch_idx: b_idx,
                        node,
                        recovered: false,
                        extra_lp_tel: None,
                        result: WorkerNodeResult::Incomplete { iters: 0 },
                    },
                    budget_throttled: true,
                    worker_work: 0,
                });
                continue;
            }
            if rem < node_cfg.max_iters {
                node_cfg.max_iters = rem;
                throttled_cap = Some(rem);
            }
        }
        let node_env = WorkerEvalEnv {
            lp_cfg: &node_cfg,
            ..eval_env
        };
        let mut worker_work = 0u64;
        let outcome = {
            let _collect = crate::work::WorkCollect::with_limit(&mut worker_work, worker_work_cap);
            eval_node_on_worker(b_idx, node, worker, &node_env)
        };
        let used = outcome_lp_iters(&outcome.result);
        worker_used_iters = worker_used_iters.saturating_add(used);
        let budget_throttled = matches!(outcome.result, WorkerNodeResult::Incomplete { iters }
            if throttled_cap.is_some_and(|cap| iters >= cap));
        out.push(WorkerBatchItem {
            outcome,
            budget_throttled,
            worker_work,
        });
    }
    out
}

pub(super) fn run_parallel_batch_step(env: &TreeEnv<'_>, st: &mut TreeState) -> LoopControl {
    if check_stop_limits(env, st) {
        return LoopControl::Break;
    }

    let rem_global_lp = env
        .budget
        .lp_iter_limit()
        .map(|lim| lim.saturating_sub(st.metrics.lp_iters));
    if rem_global_lp.is_some_and(|rem| rem < 2) {
        return LoopControl::FallthroughToSerial;
    }

    let max_rem_nodes = env.effective_node_limit.map_or(usize::MAX, |cap| {
        cap.saturating_sub(st.nodes_processed) as usize
    });
    let target_batch = (env.num_workers * 4).min(max_rem_nodes);
    let mut batch = pop_parallel_batch(st, target_batch);
    if batch.is_empty() {
        return LoopControl::Break;
    }
    if batch.len() == 1 {
        st.active_plunge = batch.pop();
        return LoopControl::FallthroughToSerial;
    }

    let active_w = env.num_workers.min(batch.len());
    let worker_iter_cap = match rem_global_lp {
        Some(rem) if rem < active_w as u64 => {
            for node in batch {
                st.open_nodes.push(node);
            }
            return LoopControl::FallthroughToSerial;
        }
        Some(rem) => Some(rem / active_w as u64),
        None => None,
    };

    let batch_min_dual = batch
        .iter()
        .map(|n| n.dual_bound)
        .fold(f64::INFINITY, f64::min);

    let lp_cfg = build_node_lp_config(
        env.budget,
        st.metrics.lp_iters,
        env.config.seed,
        st.inc.min_obj,
        env.obj_is_integral,
    );
    let mut buckets: Vec<Vec<(usize, SearchNode)>> = (0..active_w).map(|_| Vec::new()).collect();
    for (b_idx, b_node) in batch.into_iter().enumerate() {
        buckets[b_idx % active_w].push((b_idx, b_node));
    }

    let rem_global_work = env
        .budget
        .work_limit()
        .map(|lim| lim.saturating_sub(crate::work::current()));
    let eval_env = WorkerEvalEnv {
        orig_problem: env.orig_problem,
        reduced: &st.reduced,
        map: &st.map,
        lp: &st.lp,
        root_lb: &st.root_lb,
        root_ub: &st.root_ub,
        conflicts: &st.conflicts,
        int_vars: &st.int_vars,
        orig_sense: env.orig_problem.obj_sense,
        obj_is_integral: env.obj_is_integral,
        inc_min_snap: st.inc.min_obj,
        budget: env.budget.with_work_limit(None),
        seed: env.config.seed,
        lp_cfg: &lp_cfg,
    };

    let (mut items, worker_failed) = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(active_w);
        for (worker, jobs) in st.par_workers.iter_mut().take(active_w).zip(buckets) {
            let base_cfg = &lp_cfg;
            handles.push(s.spawn(move || {
                run_worker_bucket(
                    jobs,
                    worker,
                    eval_env,
                    base_cfg,
                    worker_iter_cap,
                    rem_global_work,
                )
            }));
        }
        collect_scoped_results(handles)
    });
    for worker in st.par_workers.iter_mut().take(active_w) {
        st.metrics.drain_lp(&mut worker.lp_solver);
    }
    items.sort_by_key(|item| item.outcome.batch_idx);

    if worker_failed {
        handle_worker_failure(st, batch_min_dual, items);
        return LoopControl::Break;
    }

    if merge_parallel_outcomes(env, st, items) {
        return LoopControl::Break;
    }
    maybe_run_parallel_rins(env, st);
    log_parallel_progress(env, st);
    LoopControl::Continue
}

fn log_parallel_progress(env: &TreeEnv<'_>, st: &mut TreeState) {
    if env.config.verbose && st.nodes_processed >= st.last_log_nodes + 500 {
        st.last_log_nodes = (st.nodes_processed / 500) * 500;
        let cur_dual = st.current_dual_bound(None);
        println!(
            "nodes={} open={} dual={:.6} primal={:?} iters={} t={:.2}s",
            st.nodes_processed,
            st.open_nodes.len(),
            st.lp.to_orig_obj(cur_dual),
            st.inc.orig_obj,
            st.metrics.lp_iters,
            env.budget.elapsed_secs(),
        );
    }
}

fn pop_parallel_batch(st: &mut TreeState, target_batch: usize) -> Vec<SearchNode> {
    let mut batch = Vec::with_capacity(target_batch);
    if let Some(p_node) = st.active_plunge.take() {
        st.plunge_steps = 0;
        if st
            .inc
            .min_obj
            .is_none_or(|best_min| !gap_closed(best_min, p_node.dual_bound))
        {
            batch.push(p_node);
        } else {
            st.metrics.telemetry.search.nodes_pruned_bound += 1;
        }
    }
    while batch.len() < target_batch {
        let Some(top) = st.open_nodes.pop() else {
            break;
        };
        if let Some(best_min) = st.inc.min_obj
            && gap_closed(best_min, top.dual_bound)
        {
            st.metrics.telemetry.search.nodes_pruned_bound += 1 + st.open_nodes.len() as u64;
            st.open_nodes.clear();
            break;
        }
        batch.push(top);
    }
    batch
}

fn learn_fbbt_conflict(env: &TreeEnv<'_>, st: &mut TreeState, node: &SearchNode) {
    if node.depth <= MAX_CONFLICT_DEPTH {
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
}

/// Merges sorted parallel batch outcomes deterministically. Returns `true` to break the B&B loop.
fn merge_parallel_outcomes(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    items: Vec<WorkerBatchItem>,
) -> bool {
    let mut global_infeas_triggered = false;

    for item in items {
        crate::work::add(item.worker_work);
        let outcome = item.outcome;
        let iters = outcome_lp_iters(&outcome.result);
        if let Some(tel) = outcome.extra_lp_tel {
            st.metrics.telemetry.lp.merge(&tel);
        }
        if st.incomplete || global_infeas_triggered || item.budget_throttled {
            st.metrics.lp_iters += iters;
            st.open_nodes.push(outcome.node);
            continue;
        }
        st.nodes_processed += 1;
        if outcome.recovered {
            st.metrics.telemetry.search.numerical_recoveries += 1;
        }
        let d = outcome.node.depth as usize;
        if d > st.metrics.telemetry.search.max_depth {
            st.metrics.telemetry.search.max_depth = d;
        }
        match outcome.result {
            WorkerNodeResult::FbbtInfeasible => {
                st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
                learn_fbbt_conflict(env, st, &outcome.node);
            }
            WorkerNodeResult::LpInfeasible {
                iters,
                farkas_ray,
                node_lb: w_lb,
                node_ub: w_ub,
            } => {
                st.metrics.lp_iters += iters;
                st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
                if st.handle_lp_infeasible(
                    env,
                    &outcome.node,
                    farkas_ray.as_deref(),
                    (&w_lb, &w_ub),
                    false,
                ) {
                    global_infeas_triggered = true;
                }
            }
            WorkerNodeResult::Incomplete { iters } => {
                st.metrics.lp_iters += iters;
                st.open_nodes.push(outcome.node);
                st.incomplete = true;
            }
            WorkerNodeResult::UnresolvedNumerical { iters } => {
                st.metrics.lp_iters += iters;
                st.record_unresolved_node(outcome.node);
            }
            WorkerNodeResult::Optimal(opt) => {
                merge_optimal_outcome(env, st, &outcome.node, *opt);
            }
        }
    }

    if global_infeas_triggered {
        st.open_nodes.clear();
        st.active_plunge = None;
        return true;
    }
    if env.budget.is_work_exceeded() {
        st.incomplete = true;
        st.stop_reason = SolveStatus::WorkLimit;
        return true;
    }
    if env.budget.lp_iters_exceeded(st.metrics.lp_iters) {
        st.incomplete = true;
        st.stop_reason = SolveStatus::IterationLimit;
        return true;
    }
    if st.incomplete {
        if st.stop_reason != SolveStatus::Unknown
            && env.budget.lp_iter_limit().is_some()
            && !env.budget.is_time_exceeded()
        {
            st.stop_reason = SolveStatus::IterationLimit;
        }
        return true;
    }
    false
}

fn push_parallel_domain_fixed(
    st: &mut TreeState,
    node: &SearchNode,
    res: OptimalNodeResult,
    fix: (usize, bool, f64),
) {
    let (var, is_lower, bound) = fix;
    let mut changes = res.extra_changes;
    changes.push(BoundChange {
        col: var as u32,
        is_lower,
        bound,
        from_rc_fix: false,
    });
    st.open_nodes.push(SearchNode {
        id: crate::index::NodeId(st.next_node_id),
        depth: node.depth + 1,
        dual_bound: res.node_safe_min_dual,
        bound_changes: changes,
        basis: Some(Arc::new(res.basis)),
        branched_var: None,
        branch_dir: crate::search::types::BranchDir::Down,
        parent_lp_obj: res.node_lp_min_obj,
        parent_frac: 0.5,
    });
    st.next_node_id += 1;
    st.record_open_nodes();
}

fn mark_parallel_unresolved(env: &TreeEnv<'_>, st: &mut TreeState, min_dual: f64) {
    st.incomplete = true;
    st.stop_reason = SolveStatus::Unknown;
    record_unresolved_dual(
        &mut st.lost_node_min_dual,
        min_dual,
        env.orig_problem.obj_sense,
    );
}

fn merge_optimal_outcome(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    node: &SearchNode,
    mut res: OptimalNodeResult,
) {
    st.metrics.lp_iters += res.iters;
    if let Some(bvar) = node.branched_var {
        let gain = (res.node_lp_min_obj - node.parent_lp_obj).max(0.0);
        st.pseudocosts
            .record(bvar, node.branch_dir, gain, node.parent_frac);
    }
    if res.leaf_unresolved {
        if let Some(orig_vals) = res.int_orig_sol.take() {
            st.try_accept_incumbent(env.orig_problem, orig_vals, node.id, env.budget);
        }
        mark_parallel_unresolved(env, st, res.node_safe_min_dual);
        return;
    }
    if let Some(orig_vals) = res.int_orig_sol.take() {
        let accepted =
            st.try_accept_incumbent(env.orig_problem, orig_vals.clone(), node.id, env.budget);
        if accepted || verify_original_solution(env.orig_problem, &orig_vals).is_some() {
            st.metrics.telemetry.search.nodes_integral += 1;
            return;
        }
    }
    if res.rc_infeasible
        || st
            .inc
            .min_obj
            .is_some_and(|bm| gap_closed(bm, res.node_safe_min_dual))
    {
        st.metrics.telemetry.search.nodes_pruned_bound += 1;
        return;
    }
    let choice = select_branching_var(
        &BranchCtx {
            reduced: &st.reduced,
            node_lb: &st.root_lb,
            node_ub: &st.root_ub,
            primal: &res.primal,
            basis: &res.basis,
            int_vars: &st.int_vars,
            conflicts: &st.conflicts,
            parent_min_obj: res.node_lp_min_obj,
            inc_min_obj: st.inc.min_obj,
            enable_strong_branching: false,
            depth: node.depth,
            seed: env.config.seed,
            threads: 1,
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
        BranchChoice::Branch(bvar) => {
            let arc_basis = Arc::new(res.basis);
            let meta = BranchParentMeta {
                bvar,
                x_val: res.primal[bvar],
                depth: node.depth,
                dual_bound: res.node_safe_min_dual,
                parent_lp_obj: res.node_lp_min_obj,
                basis: &arc_basis,
            };
            push_children(
                &meta,
                &res.extra_changes,
                &mut st.next_node_id,
                &mut st.open_nodes,
            );
            st.record_open_nodes();
        }
        BranchChoice::Infeasible => st.metrics.telemetry.search.nodes_pruned_infeasible += 1,
        BranchChoice::AllIntegral => mark_parallel_unresolved(env, st, res.node_safe_min_dual),
        BranchChoice::DomainFixed {
            var,
            is_lower,
            bound,
        } => push_parallel_domain_fixed(st, node, res, (var, is_lower, bound)),
    }
}

fn maybe_run_parallel_rins(env: &TreeEnv<'_>, st: &mut TreeState) {
    if !env.config.enable_heuristics
        || !env.config.allow_submip
        || st.nodes_processed < st.next_par_rins_nodes
    {
        return;
    }
    let Some(inc_sol) = st.inc.orig_sol.clone() else {
        return;
    };
    st.next_par_rins_nodes = st.next_par_rins_nodes.saturating_mul(2);
    let rem_r = env.budget.remaining_secs();
    if rem_r <= 0.35
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
        || !env.config.toggles.is_enabled(Component::RinsSubmip)
    {
        return;
    }
    let Some(top) = st.open_nodes.peek() else {
        return;
    };
    if st
        .inc
        .min_obj
        .is_none_or(|best_min| gap_closed(best_min, top.dual_bound))
    {
        return;
    }
    let top_id = top.id;
    let mut r_lb = st.root_lb.clone();
    let mut r_ub = st.root_ub.clone();
    for bc in &top.bound_changes {
        let c = bc.col as usize;
        if bc.is_lower {
            r_lb[c] = r_lb[c].max(bc.bound);
        } else {
            r_ub[c] = r_ub[c].min(bc.bound);
        }
    }
    let r_max_iters = env.budget.remaining_lp_iters(st.metrics.lp_iters, 5_000) as u64;
    if r_max_iters == 0 {
        return;
    }
    let r_cfg = LpConfig {
        max_iters: r_max_iters,
        time_limit_s: env.budget.lp_time_limit_s(0.15),
        seed: env.config.seed.wrapping_add(st.nodes_processed),
        ..LpConfig::default()
    };
    let r_sol = st
        .lp_solver
        .solve_with_bounds(&r_lb, &r_ub, top.basis.as_deref(), &r_cfg);
    st.metrics.lp_iters += r_sol.iters;
    if r_sol.status == LpStatus::Optimal && !env.budget.lp_iters_exceeded(st.metrics.lp_iters) {
        let rins_time = (rem_r * 0.08).min(0.25);
        let rins_budget = match env.budget.lp_iter_limit() {
            Some(lim) => {
                let rem_iters = lim.saturating_sub(st.metrics.lp_iters);
                if rem_iters == 0 {
                    return;
                }
                Budget::from_config(
                    env.budget.is_deterministic(),
                    rins_time,
                    Some(60),
                    Some(rem_iters),
                )
                .with_work_limit(env.budget.work_limit())
                .with_clock_scale(env.budget.clock_scale())
            }
            None => env.budget.sub_budget(rins_time),
        };
        let mut sub_lp = LpTelemetry::default();
        run_timed_heuristic(
            Component::RinsSubmip,
            true,
            &mut st.metrics,
            |iters| {
                let req = SubMipReq {
                    orig_problem: env.orig_problem,
                    reduced: &st.reduced,
                    map: &st.map,
                    cur_lb: &r_lb,
                    cur_ub: &r_ub,
                    lp_primal: &r_sol.primal,
                    lp_reduced_costs: Some(&r_sol.reduced_costs),
                    max_nodes: 60,
                    budget: rins_budget,
                    seed: env.config.seed.wrapping_add(st.nodes_processed + 777),
                    toggles: &env.config.toggles,
                };
                try_rins_submip(&req, &inc_sol, iters, &mut sub_lp)
            },
            |sol| {
                st.inc
                    .try_accept(env.orig_problem, sol, top_id, env.budget, &mut st.trace)
            },
        );
        st.fathom_unresolved_nodes();
        st.metrics.telemetry.lp.merge(&sub_lp);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::presolve::PresolveMap;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::search::root::{RootEnv, RootOutcome, solve_root_with_restarts};
    use crate::search::types::{SearchConfig, SearchProblem};
    use crate::toggles::SolverToggles;

    #[test]
    fn worker_panic_forces_unknown_status_and_preserves_dual_bound() {
        // Fractional root MIP (LP opt = -1.5, MIP opt = -1.0) without presolve reduction
        // so root cleanly hands off to B&B TreeState.
        let prob = MipProblem::new(
            "panic_test".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1.0,
                },
                Variable {
                    name: "x2".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1.0,
                },
            ],
            vec![ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.5,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![1.0, 1.0, 1.0],
            }],
        );
        let map = PresolveMap {
            orig_num_vars: 3,
            reduced_to_orig: vec![0, 1, 2],
            fixed_values: Vec::new(),
            postsolve_ops: Vec::new(),
        };
        let cfg = SearchConfig {
            time_limit_s: 5.0,
            seed: 42,
            threads: 2,
            verbose: false,
            enable_strong_branching: false,
            enable_heuristics: false,
            max_nodes: None,
            allow_submip: false,
            toggles: SolverToggles::default(),
        };
        let sp = SearchProblem {
            orig: &prob,
            reduced: &prob,
            map: &map,
            initial_conflicts: &[],
        };
        let root_env = RootEnv {
            orig_problem: &prob,
            config: &cfg,
            debug_sol: None,
            budget: Budget::unbounded(),
            obj_is_integral: true,
        };
        let root_out = solve_root_with_restarts(&root_env, sp, Vec::new(), None);
        assert!(
            matches!(root_out, RootOutcome::Ready(_)),
            "expected root to hand off to B&B"
        );
        let RootOutcome::Ready(ready) = root_out else {
            return;
        };
        let (mut st, _, _, _) = TreeState::from_root(*ready, 2);

        // Simulate a parallel batch where one worker panics and drops its popped nodes,
        // leaving open_nodes empty.
        let (items, worker_failed) = std::thread::scope(|s| {
            let h1 = s.spawn(|| -> Vec<WorkerBatchItem> {
                std::panic::resume_unwind(Box::new("simulated worker crash"));
            });
            let h2 = s.spawn(|| -> Vec<WorkerBatchItem> { Vec::new() });
            collect_scoped_results(vec![h1, h2])
        });
        assert!(worker_failed, "panic in worker must be detected");
        let batch_min_dual = -1.5;
        handle_worker_failure(&mut st, batch_min_dual, items);
        assert!(st.open_nodes.is_empty());

        let out = st.finish();
        assert_eq!(
            out.status,
            SolveStatus::Unknown,
            "worker panic with empty open_nodes must return Unknown, never Optimal or Infeasible"
        );
        assert!(
            out.dual_bound.is_some_and(|db| db <= batch_min_dual + 1e-6),
            "dual bound {:?} must remain valid (<= {batch_min_dual})",
            out.dual_bound
        );
    }
}
