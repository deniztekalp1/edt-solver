//! Deterministic batch-parallel B&B execution and periodic parallel RINS polishing.

use crate::lp::{LpConfig, LpStatus};
use crate::search::MAX_CONFLICT_CLAUSES;
use crate::search::branching::{BranchChoice, BranchCtx, BranchMut, select_branching_var};
use crate::search::conflict::{ConflictModel, learn_conflict_from_node};
use crate::search::heuristics::verify_original_solution;
use crate::search::node::{
    BatchNodeOutcome, WorkerEvalEnv, WorkerNodeResult, build_node_lp_config, eval_node_on_worker,
};
use crate::search::submip::{SubMipReq, try_rins_submip};
use crate::search::telemetry::run_timed_heuristic;
use crate::search::types::{BranchParentMeta, SearchNode, gap_closed, push_children};
use crate::search::{LoopControl, TreeEnv, TreeState, check_stop_limits};
use crate::stats::{LpTelemetry, SolveStatus};
use crate::toggles::Component;
use std::sync::Arc;

pub(super) fn run_parallel_batch_step(env: &TreeEnv<'_>, st: &mut TreeState) -> LoopControl {
    if check_stop_limits(env, st) {
        return LoopControl::Break;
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

    let lp_cfg = build_node_lp_config(
        env.budget,
        st.metrics.lp_iters,
        env.config.seed,
        st.inc.min_obj,
        env.obj_is_integral,
    );
    let active_w = env.num_workers.min(batch.len());
    let mut buckets: Vec<Vec<(usize, SearchNode)>> = (0..active_w).map(|_| Vec::new()).collect();
    for (b_idx, b_node) in batch.into_iter().enumerate() {
        buckets[b_idx % active_w].push((b_idx, b_node));
    }

    let eval_env = WorkerEvalEnv {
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
        lp_cfg: &lp_cfg,
    };

    let mut outcomes: Vec<BatchNodeOutcome> = Vec::new();
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(active_w);
        for (worker, jobs) in st.par_workers.iter_mut().take(active_w).zip(buckets) {
            handles.push(s.spawn(move || {
                jobs.into_iter()
                    .map(|(b_idx, node)| eval_node_on_worker(b_idx, node, worker, &eval_env))
                    .collect::<Vec<_>>()
            }));
        }
        for h in handles {
            if let Ok(mut chunk) = h.join() {
                outcomes.append(&mut chunk);
            }
        }
    });
    for worker in st.par_workers.iter_mut().take(active_w) {
        st.metrics.drain_lp(&mut worker.lp_solver);
    }
    outcomes.sort_by_key(|o| o.batch_idx);

    if merge_parallel_outcomes(env, st, outcomes) {
        return LoopControl::Break;
    }
    maybe_run_parallel_rins(env, st);
    if env.config.verbose && st.nodes_processed >= st.last_log_nodes + 500 {
        st.last_log_nodes = (st.nodes_processed / 500) * 500;
        let cur_dual = st
            .open_nodes
            .peek()
            .map_or(st.root_min_dual, |n2| n2.dual_bound);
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
    LoopControl::Continue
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

/// Merges sorted parallel batch outcomes deterministically. Returns `true` to break the B&B loop.
fn merge_parallel_outcomes(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    outcomes: Vec<BatchNodeOutcome>,
) -> bool {
    let mut global_infeas_triggered = false;

    for outcome in outcomes {
        if st.incomplete || global_infeas_triggered {
            st.open_nodes.push(outcome.node);
            continue;
        }
        st.nodes_processed += 1;
        let d = outcome.node.depth as usize;
        if d > st.metrics.telemetry.search.max_depth {
            st.metrics.telemetry.search.max_depth = d;
        }
        match outcome.result {
            WorkerNodeResult::FbbtInfeasible => {
                st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
                if outcome.node.depth <= 16 && st.conflicts.len() < MAX_CONFLICT_CLAUSES {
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
                        &outcome.node.bound_changes,
                        true,
                        &mut st.conflict_ws,
                        (&mut st.fbbt, &mut st.conflicts),
                    );
                }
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
                ) {
                    global_infeas_triggered = true;
                }
            }
            WorkerNodeResult::Incomplete { iters } => {
                st.metrics.lp_iters += iters;
                st.open_nodes.push(outcome.node);
                st.incomplete = true;
            }
            WorkerNodeResult::Optimal {
                iters,
                node_lp_min_obj,
                node_safe_min_dual,
                primal,
                basis,
                extra_changes,
                rc_infeasible,
                int_orig_sol,
            } => {
                merge_optimal_outcome(
                    env,
                    st,
                    &outcome.node,
                    (iters, node_lp_min_obj, node_safe_min_dual, rc_infeasible),
                    (primal, basis, extra_changes, int_orig_sol),
                );
            }
        }
    }

    if global_infeas_triggered {
        st.open_nodes.clear();
        st.active_plunge = None;
        return true;
    }
    if st.incomplete {
        if env.budget.lp_iters_exceeded(st.metrics.lp_iters) {
            st.stop_reason = SolveStatus::IterationLimit;
        }
        return true;
    }
    false
}

fn merge_optimal_outcome(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    node: &SearchNode,
    meta_vals: (u64, f64, f64, bool),
    payload: (
        Vec<f64>,
        crate::lp::Basis,
        Vec<crate::search::types::BoundChange>,
        Option<Vec<f64>>,
    ),
) {
    let (iters, node_lp_min_obj, node_safe_min_dual, rc_infeasible) = meta_vals;
    let (primal, basis, extra_changes, int_orig_sol) = payload;
    st.metrics.lp_iters += iters;
    if let Some(bvar) = node.branched_var {
        let gain = (node_lp_min_obj - node.parent_lp_obj).max(0.0);
        st.pseudocosts
            .record(bvar, node.branch_dir, gain, node.parent_frac);
    }
    if let Some(orig_vals) = int_orig_sol {
        let accepted = st.inc.try_accept(
            env.orig_problem,
            orig_vals.clone(),
            node.id,
            env.budget,
            &mut st.trace,
        );
        if accepted || verify_original_solution(env.orig_problem, &orig_vals).is_some() {
            st.metrics.telemetry.search.nodes_integral += 1;
            return;
        }
    }
    if rc_infeasible
        || st
            .inc
            .min_obj
            .is_some_and(|bm| gap_closed(bm, node_safe_min_dual))
    {
        st.metrics.telemetry.search.nodes_pruned_bound += 1;
        return;
    }
    let choice = select_branching_var(
        &BranchCtx {
            reduced: &st.reduced,
            node_lb: &st.root_lb,
            node_ub: &st.root_ub,
            primal: &primal,
            basis: &basis,
            int_vars: &st.int_vars,
            conflicts: &st.conflicts,
            parent_min_obj: node_lp_min_obj,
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
            let arc_basis = Arc::new(basis);
            let meta = BranchParentMeta {
                bvar,
                x_val: primal[bvar],
                depth: node.depth,
                dual_bound: node_safe_min_dual,
                parent_lp_obj: node_lp_min_obj,
                basis: &arc_basis,
            };
            push_children(
                &meta,
                &extra_changes,
                &mut st.next_node_id,
                &mut st.open_nodes,
            );
            st.record_open_nodes();
        }
        BranchChoice::Infeasible => st.metrics.telemetry.search.nodes_pruned_infeasible += 1,
        BranchChoice::AllIntegral => st.metrics.telemetry.search.nodes_integral += 1,
        BranchChoice::DomainFixed { .. } => {}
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
    let r_cfg = LpConfig {
        max_iters: env.budget.remaining_lp_iters(st.metrics.lp_iters, 5_000) as u64,
        time_limit_s: env.budget.lp_time_limit_s(0.15),
        seed: env.config.seed.wrapping_add(st.nodes_processed),
        ..LpConfig::default()
    };
    let r_sol = st
        .lp_solver
        .solve_with_bounds(&r_lb, &r_ub, top.basis.as_deref(), &r_cfg);
    st.metrics.lp_iters += r_sol.iters;
    if r_sol.status == LpStatus::Optimal {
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
                    max_nodes: 60,
                    budget: env.budget.sub_budget((rem_r * 0.08).min(0.25)),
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
        st.metrics.telemetry.lp.merge(&sub_lp);
    }
}
