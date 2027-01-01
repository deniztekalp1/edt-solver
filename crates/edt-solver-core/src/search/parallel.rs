use crate::budget::is_interrupted;
use crate::index::NodeId;
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::search::MAX_CONFLICT_DEPTH;
use crate::search::conflict::{ConflictModel, WatchState, learn_conflict_from_node};
use crate::search::heur_schedule::maybe_run_parallel_rins;
use crate::search::node_lp::build_node_lp_config;
use crate::search::parallel_pool::{
    MAX_PLUNGE_NODES, OptimalStepOutcome, ParallelSepCandidate, RoundParams, SlotInput, SlotStep,
    SlotStepKind, StepNodeMeta, VirtualSlotOutcome, dispatch_tree_round, log_parallel_progress,
};
use crate::search::restart::{
    NodeSelectionMode, max_plunge_depth_for_mode, select_node_mode, within_best_bound_frontier,
};
use crate::search::tree_cuts::maybe_purge_tree_lp_cuts;
use crate::search::tree_sep::maybe_separate_tree_cuts_parallel;
use crate::search::types::SearchNode;
use crate::search::{LoopControl, TreeEnv, TreeState, check_stop_limits};
use crate::stats::{BoundPruneSite, SolveStatus};

fn assign_node_id(st: &mut TreeState<'_, '_>, node: &mut SearchNode) {
    if node.id == NodeId(0) {
        node.id = NodeId(st.ctrl.next_node_id);
        st.ctrl.next_node_id += 1;
    }
}

fn merge_slot_outcome_stats(st: &mut TreeState<'_, '_>, outcome: &VirtualSlotOutcome) {
    crate::work::add(outcome.worker_work);
    let t = &mut st.metrics.telemetry;
    t.lp.merge(&outcome.lp_tel);
    t.lp_epochs.merge(&outcome.epoch_tel);
    t.search.obj_prop_calls += outcome.obj_stats.calls;
    t.search.obj_prop_tightenings += outcome.obj_stats.tightenings;
    t.search.obj_prop_pruned += outcome.obj_stats.pruned;
    st.metrics.profiler.merge(&outcome.profiler);
}

fn handle_worker_failure(
    st: &mut TreeState<'_, '_>,
    batch_min_dual: f64,
    outcomes: Vec<Option<VirtualSlotOutcome>>,
) {
    for outcome in outcomes.into_iter().flatten() {
        merge_slot_outcome_stats(st, &outcome);
        st.exec.with_parallel_mut(|p| {
            if outcome.slot_idx < p.slot_watches.len() {
                p.slot_watches[outcome.slot_idx] = outcome.watches;
            }
        });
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
                | SlotStepKind::UnresolvedNumerical { mut node, .. } => {
                    assign_node_id(st, &mut node);
                    st.push_open_node(node);
                }
                SlotStepKind::Optimal {
                    outcome:
                        OptimalStepOutcome::LeafUnresolved(_)
                        | OptimalStepOutcome::IntegralLeaf(_)
                        | OptimalStepOutcome::PrunedByBound(_, _)
                        | OptimalStepOutcome::AllIntegralUnresolved(_),
                    ..
                }
                | SlotStepKind::FbbtInfeasible(_)
                | SlotStepKind::CutoffPruned(_)
                | SlotStepKind::LpInfeasible { .. } => {}
            }
        }
        if let Some(mut carry) = outcome.carry_next {
            assign_node_id(st, &mut carry);
            st.push_open_node(carry);
        }
    }
    st.ctrl.worker_failed = true;
    st.ctrl.incomplete = true;
    st.ctrl.stop_reason = SolveStatus::Unknown;
    st.ctrl.lost_node_min_dual = Some(
        st.ctrl
            .lost_node_min_dual
            .map_or(batch_min_dual, |prev| prev.min(batch_min_dual)),
    );
}

fn pop_next_open_node(st: &mut TreeState<'_, '_>) -> Option<SearchNode> {
    if let Some(p_node) = st.exec.plunge_mut().active_node.take() {
        st.exec.plunge_mut().steps = 0;
        if !st.inc.bound_fathoms(p_node.dual_bound) {
            return Some(p_node);
        }
        st.record_pruned_node_weight(p_node.depth);
        st.record_bound_prune(BoundPruneSite::Queue, 1);
    }
    let top = st.ctrl.open_nodes.pop()?;
    if st.inc.bound_fathoms(top.dual_bound) {
        st.record_bound_prune(BoundPruneSite::Queue, 1 + st.ctrl.open_nodes.len() as u64);
        st.record_pruned_node_weight(top.depth);
        while let Some(n2) = st.ctrl.open_nodes.pop() {
            st.record_pruned_node_weight(n2.depth);
        }
        return None;
    }
    Some(top)
}

fn fill_virtual_slots(
    st: &mut TreeState<'_, '_>,
    max_rem_nodes: usize,
) -> Vec<(usize, SearchNode)> {
    let num_slots = st.exec.carried_plunge().len();
    let mut occupied = Vec::with_capacity(num_slots.min(max_rem_nodes));
    for v in 0..num_slots {
        if occupied.len() >= max_rem_nodes {
            break;
        }
        if let Some(node) = st
            .exec
            .parallel_mut()
            .and_then(|par| par.carried_plunge[v].take())
        {
            if !st.inc.bound_fathoms(node.dual_bound) {
                occupied.push((v, node));
                continue;
            }
            st.record_pruned_node_weight(node.depth);
            st.record_bound_prune(BoundPruneSite::Queue, 1);
            st.exec.with_parallel_mut(|p| p.carry_steps[v] = 0);
        }
        if let Some(node) = pop_next_open_node(st) {
            st.exec.with_parallel_mut(|p| p.carry_steps[v] = 0);
            occupied.push((v, node));
        }
    }
    occupied
}

pub(super) fn run_parallel_batch_step(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
) -> LoopControl {
    st.invalidate_plunge_cache();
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
    let max_rem_nodes = env.effective_node_limit.cap().map_or(usize::MAX, |c| {
        c.saturating_sub(st.ctrl.nodes_processed) as usize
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
            st.exec.plunge_mut().active_node = Some(node);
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
        st.inc.lp_dual_cutoff(env.obj_is_integral),
    );
    let rem_global_work = env
        .budget
        .work_limit()
        .map(|lim| lim.saturating_sub(crate::work::current()));
    let Some(par) = st.exec.parallel_mut() else {
        return LoopControl::FallthroughToSerial;
    };
    let inputs: Vec<SlotInput> = occupied
        .into_iter()
        .map(|(slot_idx, start_node)| SlotInput {
            slot_idx,
            start_node,
            watches: std::mem::replace(&mut par.slot_watches[slot_idx], WatchState::new(0)),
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
    let epoch_before = st.cuts.lp_epoch.id;
    let _ = maybe_separate_tree_cuts_parallel(env, st, &sep_candidates);
    if st.cuts.lp_epoch.id == epoch_before {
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
            reduced: &st.model.reduced,
            map: &st.model.map,
            lp: &st.cuts.lp_epoch.lp,
            debug_sol: st.conflict_debug_sol(env),
        };
        node.bound_changes
            .materialize_into(&mut st.buf.node_changes_buf);
        learn_conflict_from_node(
            &model,
            &mut st.model.root_lb,
            &mut st.model.root_ub,
            &st.buf.node_changes_buf,
            true,
            &mut st.prop.conflict_ws,
            (&mut st.prop.fbbt, &mut st.prop.conflicts),
        );
        st.refresh_obj_prop_baseline();
        st.metrics
            .profiler
            .record(ProfileComponent::ConflictAnalysis, mark);
    }
}

fn record_step_pseudocost(st: &mut TreeState<'_, '_>, meta: StepNodeMeta, node_lp_min_obj: f64) {
    if let Some(origin) = meta {
        let gain = (node_lp_min_obj - origin.parent_lp_obj).max(0.0);
        st.br
            .pseudocosts
            .record(origin.var, origin.dir, gain, origin.parent_frac);
    }
}

fn step_node_id(st: &mut TreeState<'_, '_>, start_node_id: NodeId, step_idx: usize) -> NodeId {
    if step_idx == 0 {
        start_node_id
    } else {
        let id = NodeId(st.ctrl.next_node_id);
        st.ctrl.next_node_id += 1;
        id
    }
}

fn merge_cutoff_pruned_step(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    depth: u32,
    farkas: Option<crate::search::conflict_dual::WorkerCutoffFarkas>,
    global_infeas: &mut bool,
) -> bool {
    st.record_pruned_node_weight(depth);
    st.record_bound_prune(BoundPruneSite::Other, 1);
    if let Some(cf) = farkas
        && st.handle_lp_infeasible_after_cutoff(env, &cf.ray, (&cf.node_lb, &cf.node_ub))
    {
        *global_infeas = true;
    }
    false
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
        st.ctrl.nodes_processed += 1;
        let d = step.depth as usize;
        if d > st.metrics.telemetry.search.max_depth {
            st.metrics.telemetry.search.max_depth = d;
        }
    }

    match step.kind {
        SlotStepKind::FbbtInfeasible(node) => {
            st.record_pruned_node_weight(step.depth);
            st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
            learn_fbbt_conflict(env, st, &node);
            false
        }
        SlotStepKind::CutoffPruned(farkas) => {
            merge_cutoff_pruned_step(env, st, step.depth, farkas, global_infeas)
        }
        SlotStepKind::LpInfeasible {
            node,
            farkas_ray,
            node_lb,
            node_ub,
        } => {
            st.record_pruned_node_weight(step.depth);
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
            st.ctrl.incomplete = true;
            if budget_throttled {
                st.ctrl.stop_reason = SolveStatus::IterationLimit;
            }
            false
        }
        SlotStepKind::UnresolvedNumerical {
            mut node,
            fallback_branch,
        } => {
            assign_node_id(st, &mut node);
            st.handle_numerical_error_node(node, fallback_branch);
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
                st.cuts
                    .cut_cache
                    .pool
                    .apply_lp_activity_obs(&obs, &st.cuts.cut_cache.active);
            }
            record_step_pseudocost(st, meta, node_lp_min_obj);
            merge_optimal_step(
                env,
                st,
                (start_node_id, step_idx, step.depth),
                extra_incumbent,
                outcome,
                global_infeas,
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
    global_infeas: &mut bool,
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
            st.record_pruned_node_weight(depth);
            st.metrics.telemetry.search.nodes_integral += 1;
            false
        }
        OptimalStepOutcome::PrunedByBound(site, dual_proof) => {
            st.record_pruned_node_weight(depth);
            st.metrics.telemetry.search.record_bound_prune(site, 1);
            if let Some(dp) = dual_proof {
                let mark = ProfileMark::start();
                let fathomed = st.commit_extracted_dual_proof(env, dp);
                st.metrics
                    .profiler
                    .record(ProfileComponent::ConflictAnalysis, mark);
                if fathomed {
                    *global_infeas = true;
                }
            }
            false
        }
        OptimalStepOutcome::Branched(mut sibling) => {
            if st.inc.bound_fathoms(sibling.dual_bound) {
                st.record_pruned_node_weight(sibling.depth);
                st.record_bound_prune(BoundPruneSite::Queue, 1);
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
    if st.inc.bound_fathoms(carry.dual_bound) {
        st.record_pruned_node_weight(carry.depth);
        st.record_bound_prune(BoundPruneSite::Queue, 1);
        st.exec.with_parallel_mut(|p| p.carry_steps[slot_idx] = 0);
        return;
    }
    if st.ctrl.incomplete {
        st.push_open_node(carry);
        st.exec.with_parallel_mut(|p| p.carry_steps[slot_idx] = 0);
        st.record_open_nodes();
        return;
    }
    let cur_dual = st.current_dual_bound(Some(carry.dual_bound));
    let mode = select_node_mode(st.inc.min_obj(), cur_dual);
    let new_steps = st
        .exec
        .parallel()
        .map_or(0, |p| p.carry_steps[slot_idx])
        .saturating_add(steps_plunged);
    let cap = max_plunge_depth_for_mode(mode);
    let frontier_ok = mode != NodeSelectionMode::PureBestBound
        || within_best_bound_frontier(
            carry.dual_bound,
            st.ctrl.open_nodes.peek().map(|n| n.dual_bound),
            st.inc.min_obj(),
        );
    if new_steps < cap && frontier_ok {
        st.exec.with_parallel_mut(|p| {
            p.carried_plunge[slot_idx] = Some(carry);
            p.carry_steps[slot_idx] = new_steps;
        });
    } else {
        st.push_open_node(carry);
        st.exec.with_parallel_mut(|p| p.carry_steps[slot_idx] = 0);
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
        merge_slot_outcome_stats(st, &outcome);
        st.exec
            .with_parallel_mut(|p| p.slot_watches[slot_idx] = outcome.watches);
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
            st.exec.with_parallel_mut(|p| p.carry_steps[slot_idx] = 0);
        }
    }

    if global_infeas_triggered {
        st.finish_global_fathom();
        return (true, sep_candidates);
    }
    let limit_stop = is_interrupted()
        .then_some(SolveStatus::Interrupted)
        .or_else(|| {
            env.budget
                .is_work_exceeded()
                .then_some(SolveStatus::WorkLimit)
        })
        .or_else(|| {
            env.budget
                .lp_iters_exceeded(st.metrics.lp_iters)
                .then_some(SolveStatus::IterationLimit)
        });
    if let Some(reason) = limit_stop {
        st.ctrl.incomplete = true;
        st.ctrl.stop_reason = reason;
        return (true, sep_candidates);
    }
    if st.ctrl.incomplete {
        if st.ctrl.stop_reason != SolveStatus::Unknown
            && env.budget.lp_iter_limit().is_some()
            && !env.budget.is_time_exceeded()
        {
            st.ctrl.stop_reason = SolveStatus::IterationLimit;
        }
        return (true, sep_candidates);
    }
    (false, sep_candidates)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::Budget;
    use crate::index::ColIdx;
    use crate::lp::LpConfig;
    use crate::presolve::PresolveMap;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::search::parallel_pool::{
        MAX_PLUNGE_ITERS, ParallelTreePool, RoundModelSnapshot, RoundSearchSnapshot, RoundSnapshot,
        SlotBudgetPolicy, SlotLimit, StaticTreeData,
    };
    use crate::search::root::{RootEnv, RootOutcome, solve_root_with_restarts};
    use crate::search::types::{SearchConfig, SearchProblem};
    use crate::toggles::SolverToggles;
    use std::sync::Arc;

    fn test_pool_from_state(env: &TreeEnv<'_>, st: &mut TreeState<'_, '_>) -> ParallelTreePool {
        let static_data = StaticTreeData {
            orig_problem: env.orig_problem.clone(),
            reduced: st.model.reduced.clone(),
            map: st.model.map.clone(),
            int_vars: st.model.int_vars.clone(),
            orig_sense: env.orig_problem.obj_sense,
            obj_is_integral: env.obj_is_integral,
            obj_lattice: env.obj_lattice,
            seed: env.config.seed,
        };
        ParallelTreePool::new(
            env.num_workers,
            static_data,
            &st.cuts.lp_epoch,
            &st.model.root_lb,
            &st.model.root_ub,
            &st.prop.conflicts,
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
            verbosity: crate::search::SearchVerbosity::Quiet,
            enable_strong_branching: false,
            enable_heuristics: false,
            max_nodes: None,
            role: crate::search::SearchRole::SubMip,
            toggles: SolverToggles::default(),
            lp_method: crate::lp::LpMethod::Auto,
            initial_primal_cutoff: None,
        };
        let sp = SearchProblem {
            orig: &prob,
            reduced: &prob,
            map: &map,
            initial_conflicts: &[],
            block_proj_cert: None,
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
        let (st, _, _, _) = TreeState::from_root(*ready, threads, true, trace);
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
            effective_node_limit: crate::search::NodeLimit::Unlimited,
            num_workers: 2,
        };
        let (max_activity, activity) = st.prop.conflicts.activity_snapshot();
        let pseudocosts = Arc::new(st.br.pseudocosts.clone());
        let batch_min_dual = -1.5;
        let inputs = vec![
            SlotInput {
                slot_idx: 0,
                start_node: SearchNode {
                    id: NodeId(1),
                    parent_id: None,
                    depth: 1,
                    dual_bound: batch_min_dual,
                    bound_changes: crate::search::tree_state::BoundChain::empty(),
                    basis: None,
                    origin: None,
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
                    bound_changes: crate::search::tree_state::BoundChain::empty(),
                    basis: None,
                    origin: None,
                },
                watches: WatchState::new(3),
            },
        ];

        let mut pool = test_pool_from_state(&env, &mut st);
        let (cached_lb, cached_ub, cached_conflicts) =
            pool.refresh_cached_refs(&st.model.root_lb, &st.model.root_ub, &st.prop.conflicts);
        let snap = RoundSnapshot {
            model: RoundModelSnapshot {
                lp_epoch: Arc::clone(&st.cuts.lp_epoch),
                root_basis: st.cuts.root_basis.clone(),
                root_lb: cached_lb,
                root_ub: cached_ub,
                obj_prop: Arc::clone(&st.prop.obj_prop.model),
                conflict_graph: None,
                root_cutoff_tightened: false,
            },
            search: RoundSearchSnapshot {
                conflicts: cached_conflicts,
                max_activity,
                activity: Arc::new(activity),
                pseudocosts,
                primal_bound: None,
                min_obj_offset: 0.0,
                obj_cutoff: None,
            },
            policy: SlotBudgetPolicy {
                budget: Budget::unbounded(),
                lp_cfg: LpConfig::default(),
                slot_iter_cap: SlotLimit::Unlimited,
                slot_work_cap: SlotLimit::Unlimited,
                max_plunge_nodes: MAX_PLUNGE_NODES,
                max_plunge_iters: MAX_PLUNGE_ITERS,
                track_cut_activity: false,
                degenerate_slack_tol: 1e-6,
                sep_capture: crate::search::parallel_pool::SepCaptureMode::Off,
                dual_proof_max_len: None,
            },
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
            effective_node_limit: crate::search::NodeLimit::Unlimited,
            num_workers: 4,
        };
        let mut pool = test_pool_from_state(&env, &mut st);
        for _ in 0..3 {
            let (max_activity, activity) = st.prop.conflicts.activity_snapshot();
            let (cached_lb, cached_ub, cached_conflicts) =
                pool.refresh_cached_refs(&st.model.root_lb, &st.model.root_ub, &st.prop.conflicts);
            let snap = RoundSnapshot {
                model: RoundModelSnapshot {
                    lp_epoch: Arc::clone(&st.cuts.lp_epoch),
                    root_basis: st.cuts.root_basis.clone(),
                    root_lb: cached_lb,
                    root_ub: cached_ub,
                    obj_prop: Arc::clone(&st.prop.obj_prop.model),
                    conflict_graph: None,
                    root_cutoff_tightened: false,
                },
                search: RoundSearchSnapshot {
                    conflicts: cached_conflicts,
                    max_activity,
                    activity: Arc::new(activity),
                    pseudocosts: Arc::new(st.br.pseudocosts.clone()),
                    primal_bound: None,
                    min_obj_offset: 0.0,
                    obj_cutoff: None,
                },
                policy: SlotBudgetPolicy {
                    budget: Budget::unbounded(),
                    lp_cfg: LpConfig::default(),
                    slot_iter_cap: SlotLimit::Unlimited,
                    slot_work_cap: SlotLimit::Unlimited,
                    max_plunge_nodes: MAX_PLUNGE_NODES,
                    max_plunge_iters: MAX_PLUNGE_ITERS,
                    track_cut_activity: false,
                    degenerate_slack_tol: 1e-6,
                    sep_capture: crate::search::parallel_pool::SepCaptureMode::Off,
                    dual_proof_max_len: None,
                },
            };
            let (outcomes, failed) = pool.execute_round(snap, Vec::new());
            assert!(!failed);
            assert!(outcomes.is_empty());
        }
        drop(pool);
    }
}
