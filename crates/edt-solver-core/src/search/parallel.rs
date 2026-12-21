use crate::budget::{Budget, is_interrupted};
use crate::index::NodeId;
use crate::lp::LpStatus;
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::search::MAX_CONFLICT_DEPTH;
use crate::search::conflict::{ConflictModel, WatchState, learn_conflict_from_node};
use crate::search::node_lp::build_node_lp_config;
use crate::search::parallel_pool::{
    MAX_PLUNGE_NODES, OptimalStepOutcome, ParallelSepCandidate, RoundParams, SlotInput, SlotStep,
    SlotStepKind, StepNodeMeta, VirtualSlotOutcome, dispatch_tree_round, log_parallel_progress,
};
use crate::search::restart::{
    NodeSelectionMode, max_plunge_depth_for_mode, select_node_mode, within_best_bound_frontier,
};
use crate::search::submip::{SubMipReq, try_rins_submip};
use crate::search::telemetry::run_timed_heuristic;
use crate::search::tree_cuts::maybe_purge_tree_lp_cuts;
use crate::search::tree_sep::maybe_separate_tree_cuts_parallel;
use crate::search::types::{SearchNode, gap_closed};
use crate::search::{LoopControl, TreeEnv, TreeState, check_stop_limits};
use crate::stats::{LpTelemetry, SolveStatus};
use crate::toggles::Component;

fn assign_node_id(st: &mut TreeState<'_, '_>, node: &mut SearchNode) {
    if node.id == NodeId(0) {
        node.id = NodeId(st.next_node_id);
        st.next_node_id += 1;
    }
}

fn handle_worker_failure(
    st: &mut TreeState<'_, '_>,
    batch_min_dual: f64,
    outcomes: Vec<Option<VirtualSlotOutcome>>,
) {
    for outcome in outcomes.into_iter().flatten() {
        crate::work::add(outcome.worker_work);
        st.metrics.telemetry.lp.merge(&outcome.lp_tel);
        st.metrics.telemetry.lp_epochs.merge(&outcome.epoch_tel);
        st.metrics.telemetry.search.obj_prop_calls += outcome.obj_stats.calls;
        st.metrics.telemetry.search.obj_prop_tightenings += outcome.obj_stats.tightenings;
        st.metrics.telemetry.search.obj_prop_pruned += outcome.obj_stats.pruned;
        st.metrics.profiler.merge(&outcome.profiler);
        if outcome.slot_idx < st.slot_watches.len() {
            st.slot_watches[outcome.slot_idx] = outcome.watches;
        }
        for step in outcome.steps {
            st.metrics.lp_iters += step.iters;
            match step.kind {
                SlotStepKind::Optimal {
                    outcome: OptimalStepOutcome::Branched(mut sibling),
                    ..
                } => {
                    assign_node_id(st, &mut sibling);
                    st.push_open_node(sibling);
                }
                SlotStepKind::Incomplete { mut node, .. }
                | SlotStepKind::UnresolvedNumerical(mut node) => {
                    assign_node_id(st, &mut node);
                    st.push_open_node(node);
                }
                _ => {}
            }
        }
        if let Some(mut carry) = outcome.carry_next {
            assign_node_id(st, &mut carry);
            st.push_open_node(carry);
        }
    }
    st.worker_failed = true;
    st.incomplete = true;
    st.stop_reason = SolveStatus::Unknown;
    st.lost_node_min_dual = Some(
        st.lost_node_min_dual
            .map_or(batch_min_dual, |prev| prev.min(batch_min_dual)),
    );
}

fn pop_next_open_node(st: &mut TreeState<'_, '_>) -> Option<SearchNode> {
    if let Some(p_node) = st.active_plunge.take() {
        st.plunge_steps = 0;
        if st
            .inc
            .min_obj
            .is_none_or(|best_min| !gap_closed(best_min, p_node.dual_bound))
        {
            return Some(p_node);
        }
        st.metrics.telemetry.search.nodes_pruned_bound += 1;
    }
    let top = st.open_nodes.pop()?;
    if let Some(best_min) = st.inc.min_obj
        && gap_closed(best_min, top.dual_bound)
    {
        st.metrics.telemetry.search.nodes_pruned_bound += 1 + st.open_nodes.len() as u64;
        st.open_nodes.clear();
        return None;
    }
    Some(top)
}

fn fill_virtual_slots(
    st: &mut TreeState<'_, '_>,
    max_rem_nodes: usize,
) -> Vec<(usize, SearchNode)> {
    let num_slots = st.carried_plunge.len();
    let mut occupied = Vec::with_capacity(num_slots.min(max_rem_nodes));
    for v in 0..num_slots {
        if occupied.len() >= max_rem_nodes {
            break;
        }
        if let Some(node) = st.carried_plunge[v].take() {
            if st
                .inc
                .min_obj
                .is_none_or(|best_min| !gap_closed(best_min, node.dual_bound))
            {
                occupied.push((v, node));
                continue;
            }
            st.metrics.telemetry.search.nodes_pruned_bound += 1;
            st.carry_steps[v] = 0;
        }
        if let Some(node) = pop_next_open_node(st) {
            st.carry_steps[v] = 0;
            occupied.push((v, node));
        }
    }
    occupied
}

pub(super) fn run_parallel_batch_step(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
) -> LoopControl {
    if check_stop_limits(env, st) {
        return LoopControl::Break;
    }
    let rem_global_lp = env
        .budget
        .lp_iter_limit()
        .map(|lim| lim.saturating_sub(st.metrics.lp_iters));
    if rem_global_lp.is_some_and(|rem| rem < 2) {
        st.drain_carried_into_open();
        return LoopControl::FallthroughToSerial;
    }
    let max_rem_nodes = env.effective_node_limit.map_or(usize::MAX, |cap| {
        cap.saturating_sub(st.nodes_processed) as usize
    });
    if max_rem_nodes < 2 {
        st.drain_carried_into_open();
        return LoopControl::FallthroughToSerial;
    }

    let mut occupied = fill_virtual_slots(st, max_rem_nodes);
    if occupied.is_empty() {
        return LoopControl::Break;
    }
    if occupied.len() == 1 {
        if let Some((_, node)) = occupied.pop() {
            st.active_plunge = Some(node);
        }
        st.drain_carried_into_open();
        return LoopControl::FallthroughToSerial;
    }

    let active_slots = occupied.len();
    let slot_iter_cap = match rem_global_lp {
        Some(rem) if rem < active_slots as u64 => {
            for (_, node) in occupied {
                st.push_open_node(node);
            }
            st.drain_carried_into_open();
            return LoopControl::FallthroughToSerial;
        }
        Some(rem) => Some(rem / active_slots as u64),
        None => None,
    };

    let per_slot_node_cap = (max_rem_nodes / active_slots).clamp(1, MAX_PLUNGE_NODES);
    let batch_min_dual = occupied
        .iter()
        .map(|(_, n)| n.dual_bound)
        .fold(f64::INFINITY, f64::min);
    let lp_cfg = build_node_lp_config(
        env.budget,
        st.metrics.lp_iters,
        env.config.seed,
        st.inc.min_obj,
        env.obj_is_integral,
    );
    let rem_global_work = env
        .budget
        .work_limit()
        .map(|lim| lim.saturating_sub(crate::work::current()));
    let inputs: Vec<SlotInput> = occupied
        .into_iter()
        .map(|(slot_idx, start_node)| SlotInput {
            slot_idx,
            start_node,
            watches: std::mem::replace(&mut st.slot_watches[slot_idx], WatchState::new(0)),
        })
        .collect();
    let params = RoundParams {
        lp_cfg,
        slot_iter_cap,
        slot_work_cap: rem_global_work,
        max_plunge_nodes: per_slot_node_cap,
    };
    let (outcomes, worker_failed) = dispatch_tree_round(env, st, params, inputs);

    if worker_failed {
        handle_worker_failure(st, batch_min_dual, outcomes);
        return LoopControl::Break;
    }
    let merge_mark = ProfileMark::start();
    let (stop, sep_candidates) = merge_virtual_slot_outcomes(env, st, outcomes);
    st.metrics
        .profiler
        .record(ProfileComponent::ParallelMerge, merge_mark);
    if stop {
        return LoopControl::Break;
    }
    let epoch_before = st.lp_epoch.id;
    let _ = maybe_separate_tree_cuts_parallel(env, st, &sep_candidates);
    if st.lp_epoch.id == epoch_before {
        let _ = maybe_purge_tree_lp_cuts(env, st);
    }
    maybe_run_parallel_rins(env, st);
    log_parallel_progress(env, st);
    LoopControl::Continue
}

fn learn_fbbt_conflict(env: &TreeEnv<'_>, st: &mut TreeState<'_, '_>, node: &SearchNode) {
    if node.depth <= MAX_CONFLICT_DEPTH {
        let mark = ProfileMark::start();
        let model = ConflictModel {
            reduced: &st.reduced,
            map: &st.map,
            lp: &st.lp_epoch.lp,
            debug_sol: st.conflict_debug_sol(env),
        };
        node.bound_changes
            .materialize_into(&mut st.node_changes_buf);
        learn_conflict_from_node(
            &model,
            &mut st.root_lb,
            &mut st.root_ub,
            &st.node_changes_buf,
            true,
            &mut st.conflict_ws,
            (&mut st.fbbt, &mut st.conflicts),
        );
        st.refresh_obj_prop_baseline();
        st.metrics
            .profiler
            .record(ProfileComponent::ConflictAnalysis, mark);
    }
}

fn record_step_pseudocost(st: &mut TreeState<'_, '_>, meta: StepNodeMeta, node_lp_min_obj: f64) {
    if let Some(bvar) = meta.branched_var {
        let gain = (node_lp_min_obj - meta.parent_lp_obj).max(0.0);
        st.pseudocosts
            .record(bvar, meta.branch_dir, gain, meta.parent_frac);
    }
}

fn step_node_id(st: &mut TreeState<'_, '_>, start_node_id: NodeId, step_idx: usize) -> NodeId {
    if step_idx == 0 {
        start_node_id
    } else {
        let id = NodeId(st.next_node_id);
        st.next_node_id += 1;
        id
    }
}

fn merge_single_step(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    start_node_id: NodeId,
    step_idx: usize,
    step: SlotStep,
    global_infeas: &mut bool,
) -> bool {
    st.metrics.lp_iters += step.iters;
    if let Some(tel) = step.extra_lp_tel {
        st.metrics.telemetry.lp.merge(&tel);
    }
    if step.recovered {
        st.metrics.telemetry.search.numerical_recoveries += 1;
    }
    let throttled = matches!(
        step.kind,
        SlotStepKind::Incomplete {
            budget_throttled: true,
            ..
        }
    );
    if !throttled {
        st.nodes_processed += 1;
        let d = step.depth as usize;
        if d > st.metrics.telemetry.search.max_depth {
            st.metrics.telemetry.search.max_depth = d;
        }
    }

    match step.kind {
        SlotStepKind::FbbtInfeasible(node) => {
            st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
            learn_fbbt_conflict(env, st, &node);
            false
        }
        SlotStepKind::CutoffPruned => {
            st.metrics.telemetry.search.nodes_pruned_bound += 1;
            false
        }
        SlotStepKind::LpInfeasible {
            node,
            farkas_ray,
            node_lb,
            node_ub,
        } => {
            st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
            if st.handle_lp_infeasible(
                env,
                &node,
                farkas_ray.as_deref(),
                (&node_lb, &node_ub),
                false,
            ) {
                *global_infeas = true;
            }
            false
        }
        SlotStepKind::Incomplete {
            mut node,
            budget_throttled,
        } => {
            assign_node_id(st, &mut node);
            st.push_open_node(node);
            st.incomplete = true;
            if budget_throttled {
                st.stop_reason = SolveStatus::IterationLimit;
            }
            false
        }
        SlotStepKind::UnresolvedNumerical(mut node) => {
            assign_node_id(st, &mut node);
            st.record_unresolved_node(node);
            false
        }
        SlotStepKind::Optimal {
            meta,
            node_lp_min_obj,
            extra_incumbent,
            cut_obs,
            outcome,
        } => {
            if let Some(obs) = cut_obs {
                st.cut_cache
                    .pool
                    .apply_lp_activity_obs(&obs, &st.cut_cache.active);
            }
            record_step_pseudocost(st, meta, node_lp_min_obj);
            merge_optimal_step(
                env,
                st,
                (start_node_id, step_idx, step.depth),
                extra_incumbent,
                outcome,
            )
        }
    }
}

fn merge_optimal_step(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    pos: (NodeId, usize, u32),
    extra_incumbent: Option<Vec<f64>>,
    outcome: OptimalStepOutcome,
) -> bool {
    let (start_node_id, step_idx, depth) = pos;
    let mut nid_cache = None;
    let mut get_nid = |st: &mut TreeState<'_, '_>| {
        *nid_cache.get_or_insert_with(|| step_node_id(st, start_node_id, step_idx))
    };
    if let Some(orig_vals) = extra_incumbent {
        let nid = get_nid(st);
        st.try_accept_incumbent(
            env.orig_problem,
            orig_vals,
            nid,
            "tree:leaf_repair",
            env.budget,
        );
    }
    match outcome {
        OptimalStepOutcome::LeafUnresolved(min_dual)
        | OptimalStepOutcome::AllIntegralUnresolved(min_dual) => {
            let nid = get_nid(st);
            st.record_unresolved_dual_node(nid, depth, min_dual);
            false
        }
        OptimalStepOutcome::IntegralLeaf(orig_sol) => {
            let nid = get_nid(st);
            st.try_accept_incumbent(
                env.orig_problem,
                orig_sol,
                nid,
                "tree:lp_integral",
                env.budget,
            );
            st.metrics.telemetry.search.nodes_integral += 1;
            false
        }
        OptimalStepOutcome::PrunedByBound => {
            st.metrics.telemetry.search.nodes_pruned_bound += 1;
            false
        }
        OptimalStepOutcome::Branched(mut sibling) => {
            if st
                .inc
                .min_obj
                .is_some_and(|bm| gap_closed(bm, sibling.dual_bound))
            {
                st.metrics.telemetry.search.nodes_pruned_bound += 1;
            } else {
                assign_node_id(st, &mut sibling);
                st.push_open_node(sibling);
                st.record_open_nodes();
            }
            true
        }
    }
}

fn store_carried_plunge(
    st: &mut TreeState<'_, '_>,
    slot_idx: usize,
    mut carry: SearchNode,
    steps_plunged: u32,
) {
    assign_node_id(st, &mut carry);
    if st
        .inc
        .min_obj
        .is_some_and(|bm| gap_closed(bm, carry.dual_bound))
    {
        st.metrics.telemetry.search.nodes_pruned_bound += 1;
        st.carry_steps[slot_idx] = 0;
        return;
    }
    if st.incomplete {
        st.push_open_node(carry);
        st.carry_steps[slot_idx] = 0;
        st.record_open_nodes();
        return;
    }
    let cur_dual = st.current_dual_bound(Some(carry.dual_bound));
    let mode = select_node_mode(st.inc.min_obj, cur_dual);
    let new_steps = st.carry_steps[slot_idx].saturating_add(steps_plunged);
    let cap = max_plunge_depth_for_mode(mode);
    let frontier_ok = mode != NodeSelectionMode::PureBestBound
        || within_best_bound_frontier(
            carry.dual_bound,
            st.open_nodes.peek().map(|n| n.dual_bound),
            st.inc.min_obj,
        );
    if new_steps < cap && frontier_ok {
        st.carried_plunge[slot_idx] = Some(carry);
        st.carry_steps[slot_idx] = new_steps;
    } else {
        st.push_open_node(carry);
        st.carry_steps[slot_idx] = 0;
    }
    st.record_open_nodes();
}

fn merge_virtual_slot_outcomes(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    outcomes: Vec<Option<VirtualSlotOutcome>>,
) -> (bool, Vec<ParallelSepCandidate>) {
    let mut global_infeas_triggered = false;
    let mut sep_candidates = Vec::new();
    for mut outcome in outcomes.into_iter().flatten() {
        let slot_idx = outcome.slot_idx;
        if let Some(cand) = outcome.sep_candidate.take() {
            sep_candidates.push(cand);
        }
        crate::work::add(outcome.worker_work);
        st.metrics.telemetry.lp.merge(&outcome.lp_tel);
        st.metrics.telemetry.lp_epochs.merge(&outcome.epoch_tel);
        st.metrics.telemetry.search.obj_prop_calls += outcome.obj_stats.calls;
        st.metrics.telemetry.search.obj_prop_tightenings += outcome.obj_stats.tightenings;
        st.metrics.telemetry.search.obj_prop_pruned += outcome.obj_stats.pruned;
        st.metrics.profiler.merge(&outcome.profiler);
        if !global_infeas_triggered && st.replay.is_some() {
            st.record_virtual_slot_replay(&mut outcome);
        }
        st.slot_watches[slot_idx] = outcome.watches;
        let mut steps_plunged = 0u32;
        for (step_idx, step) in outcome.steps.into_iter().enumerate() {
            if global_infeas_triggered {
                st.metrics.lp_iters += step.iters;
            } else if merge_single_step(
                env,
                st,
                outcome.start_node_id,
                step_idx,
                step,
                &mut global_infeas_triggered,
            ) {
                steps_plunged = steps_plunged.saturating_add(1);
            }
        }
        if !global_infeas_triggered && let Some(carry) = outcome.carry_next {
            store_carried_plunge(st, slot_idx, carry, steps_plunged);
        } else {
            st.carry_steps[slot_idx] = 0;
        }
    }

    if global_infeas_triggered {
        st.clear_all_open_nodes();
        return (true, sep_candidates);
    }
    if is_interrupted() {
        st.incomplete = true;
        st.stop_reason = SolveStatus::Interrupted;
        return (true, sep_candidates);
    }
    if env.budget.is_work_exceeded() {
        st.incomplete = true;
        st.stop_reason = SolveStatus::WorkLimit;
        return (true, sep_candidates);
    }
    if env.budget.lp_iters_exceeded(st.metrics.lp_iters) {
        st.incomplete = true;
        st.stop_reason = SolveStatus::IterationLimit;
        return (true, sep_candidates);
    }
    if st.incomplete {
        if st.stop_reason != SolveStatus::Unknown
            && env.budget.lp_iter_limit().is_some()
            && !env.budget.is_time_exceeded()
        {
            st.stop_reason = SolveStatus::IterationLimit;
        }
        return (true, sep_candidates);
    }
    (false, sep_candidates)
}

fn maybe_run_parallel_rins(env: &TreeEnv<'_>, st: &mut TreeState<'_, '_>) {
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
    let Some(top) = st.open_nodes.peek().cloned() else {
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
    let Some((r_sol, r_lb, r_ub)) = st.solve_top_node_lp_for_rins(env, &top) else {
        return;
    };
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
                st.inc.try_accept(
                    env.orig_problem,
                    sol,
                    top_id,
                    "tree:rins_submip",
                    env.budget,
                    st.trace,
                )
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
    use crate::lp::LpConfig;
    use crate::presolve::PresolveMap;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::search::parallel_pool::{
        MAX_PLUNGE_ITERS, ParallelTreePool, RoundSnapshot, StaticTreeData,
    };
    use crate::search::root::{RootEnv, RootOutcome, solve_root_with_restarts};
    use crate::search::types::{BranchDir, SearchConfig, SearchProblem};
    use crate::toggles::SolverToggles;
    use std::sync::Arc;

    fn test_pool_from_state(env: &TreeEnv<'_>, st: &mut TreeState<'_, '_>) -> ParallelTreePool {
        let static_data = StaticTreeData {
            orig_problem: env.orig_problem.clone(),
            reduced: st.reduced.clone(),
            map: st.map.clone(),
            int_vars: st.int_vars.clone(),
            orig_sense: env.orig_problem.obj_sense,
            obj_is_integral: env.obj_is_integral,
            seed: env.config.seed,
        };
        ParallelTreePool::new(
            env.num_workers,
            static_data,
            &st.lp_epoch,
            &st.root_lb,
            &st.root_ub,
            &st.conflicts,
        )
    }

    fn make_panic_test_tree<'a>(
        threads: usize,
        trace: &'a mut crate::trace_log::TraceLog<'a>,
    ) -> Option<(MipProblem, SearchConfig, TreeState<'a, 'a>)> {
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
            threads,
            verbose: false,
            enable_strong_branching: false,
            enable_heuristics: false,
            max_nodes: None,
            allow_submip: false,
            toggles: SolverToggles::default(),
            lp_method: crate::lp::LpMethod::Auto,
            shadow_cut_pool: false,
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
            obj_lattice: None,
        };
        let root_out = solve_root_with_restarts(&root_env, sp, trace, None);
        let RootOutcome::Ready(ready) = root_out else {
            return None;
        };
        let (st, _, _, _) = TreeState::from_root(*ready, threads, true, trace, None);
        Some((prob, cfg, st))
    }

    #[test]
    fn persistent_pool_panic_forces_unknown_status_and_preserves_dual_bound() {
        let mut trace = crate::trace_log::TraceLog::default();
        let built = make_panic_test_tree(2, &mut trace);
        assert!(built.is_some(), "expected root to hand off to B&B");
        let Some((prob, cfg, mut st)) = built else {
            return;
        };
        let env = TreeEnv {
            orig_problem: &prob,
            config: &cfg,
            debug_sol: None,
            budget: Budget::unbounded(),
            obj_is_integral: true,
            obj_lattice: None,
            effective_node_limit: None,
            num_workers: 2,
        };
        let (max_activity, activity) = st.conflicts.activity_snapshot();
        let pseudocosts = Arc::new(st.pseudocosts.clone());
        let batch_min_dual = -1.5;
        let inputs = vec![
            SlotInput {
                slot_idx: 0,
                start_node: SearchNode {
                    id: NodeId(1),
                    parent_id: None,
                    depth: 1,
                    dual_bound: batch_min_dual,
                    bound_changes: crate::search::bound_chain::BoundChain::empty(),
                    basis: None,
                    branched_var: None,
                    branch_dir: BranchDir::Down,
                    parent_lp_obj: -1.5,
                    parent_frac: 0.5,
                },
                watches: WatchState::new(3),
            },
            SlotInput {
                slot_idx: 1,
                start_node: SearchNode {
                    id: NodeId(2),
                    parent_id: None,
                    depth: 1,
                    dual_bound: batch_min_dual,
                    bound_changes: crate::search::bound_chain::BoundChain::empty(),
                    basis: None,
                    branched_var: None,
                    branch_dir: BranchDir::Up,
                    parent_lp_obj: -1.5,
                    parent_frac: 0.5,
                },
                watches: WatchState::new(3),
            },
        ];

        let mut pool = test_pool_from_state(&env, &mut st);
        let (cached_lb, cached_ub, cached_conflicts) =
            pool.refresh_cached_refs(&st.root_lb, &st.root_ub, &st.conflicts);
        let snap = RoundSnapshot {
            lp_epoch: Arc::clone(&st.lp_epoch),
            root_basis: st.root_basis.clone(),
            root_lb: cached_lb,
            root_ub: cached_ub,
            conflicts: cached_conflicts,
            max_activity,
            activity: Arc::new(activity),
            pseudocosts,
            inc_min_snap: None,
            obj_prop: Arc::clone(&st.obj_prop.model),
            conflict_graph: None,
            obj_cutoff: None,
            root_cutoff_tightened: false,
            budget: Budget::unbounded(),
            lp_cfg: LpConfig::default(),
            slot_iter_cap: None,
            slot_work_cap: None,
            max_plunge_nodes: MAX_PLUNGE_NODES,
            max_plunge_iters: MAX_PLUNGE_ITERS,
            capture_replay: false,
            track_cut_activity: false,
            degenerate_slack_tol: 1e-6,
            sep_capture: crate::search::parallel_pool::SepCaptureMode::Off,
        };
        let (outcomes, worker_failed) = pool.execute_round_with_injected_panic(snap, inputs, 0);
        drop(pool);
        assert!(worker_failed, "panic in persistent worker must be detected");
        handle_worker_failure(&mut st, batch_min_dual, outcomes);

        let out = st.finish();
        assert_eq!(
            out.status,
            SolveStatus::Unknown,
            "worker panic must return Unknown, never Optimal or Infeasible"
        );
        assert!(
            out.dual_bound.is_some_and(|db| db <= batch_min_dual + 1e-6),
            "dual bound {:?} must remain valid (<= {batch_min_dual})",
            out.dual_bound
        );
    }

    #[test]
    fn persistent_pool_drops_cleanly_after_multiple_rounds() {
        let mut trace = crate::trace_log::TraceLog::default();
        let built = make_panic_test_tree(4, &mut trace);
        assert!(built.is_some(), "expected root to hand off to B&B");
        let Some((prob, cfg, mut st)) = built else {
            return;
        };
        let env = TreeEnv {
            orig_problem: &prob,
            config: &cfg,
            debug_sol: None,
            budget: Budget::unbounded(),
            obj_is_integral: true,
            obj_lattice: None,
            effective_node_limit: None,
            num_workers: 4,
        };
        let mut pool = test_pool_from_state(&env, &mut st);
        for _ in 0..3 {
            let (max_activity, activity) = st.conflicts.activity_snapshot();
            let (cached_lb, cached_ub, cached_conflicts) =
                pool.refresh_cached_refs(&st.root_lb, &st.root_ub, &st.conflicts);
            let snap = RoundSnapshot {
                lp_epoch: Arc::clone(&st.lp_epoch),
                root_basis: st.root_basis.clone(),
                root_lb: cached_lb,
                root_ub: cached_ub,
                conflicts: cached_conflicts,
                max_activity,
                activity: Arc::new(activity),
                pseudocosts: Arc::new(st.pseudocosts.clone()),
                inc_min_snap: None,
                obj_prop: Arc::clone(&st.obj_prop.model),
                conflict_graph: None,
                obj_cutoff: None,
                root_cutoff_tightened: false,
                budget: Budget::unbounded(),
                lp_cfg: LpConfig::default(),
                slot_iter_cap: None,
                slot_work_cap: None,
                max_plunge_nodes: MAX_PLUNGE_NODES,
                max_plunge_iters: MAX_PLUNGE_ITERS,
                capture_replay: false,
                track_cut_activity: false,
                degenerate_slack_tol: 1e-6,
                sep_capture: crate::search::parallel_pool::SepCaptureMode::Off,
            };
            let (outcomes, failed) = pool.execute_round(snap, Vec::new());
            assert!(!failed);
            assert!(outcomes.is_empty());
        }
        drop(pool);
    }
}
