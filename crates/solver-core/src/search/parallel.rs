use crate::budget::Budget;
use crate::index::NodeId;
use crate::lp::{LpConfig, LpStatus};
use crate::search::MAX_CONFLICT_DEPTH;
use crate::search::conflict::{ConflictModel, WatchState, learn_conflict_from_node};
use crate::search::leaf::record_unresolved_dual;
use crate::search::node::build_node_lp_config;
use crate::search::parallel_pool::{
    MAX_PLUNGE_NODES, OptimalStepOutcome, RoundParams, SlotInput, SlotStep, SlotStepKind,
    StepNodeMeta, VirtualSlotOutcome, dispatch_tree_round,
};
use crate::search::restart::{
    NodeSelectionMode, max_plunge_depth_for_mode, select_node_mode, within_best_bound_frontier,
};
use crate::search::submip::{SubMipReq, try_rins_submip};
use crate::search::telemetry::run_timed_heuristic;
use crate::search::types::{SearchNode, gap_closed};
use crate::search::{LoopControl, TreeEnv, TreeState, check_stop_limits};
use crate::stats::{LpTelemetry, SolveStatus};
use crate::toggles::Component;

impl TreeState {
    pub(super) fn drain_carried_into_open(&mut self) {
        for slot in &mut self.carried_plunge {
            if let Some(node) = slot.take() {
                self.open_nodes.push(node);
            }
        }
        self.carry_steps.fill(0);
    }

    pub(super) fn clear_all_open_nodes(&mut self) {
        self.open_nodes.clear();
        self.active_plunge = None;
        self.plunge_steps = 0;
        self.carried_plunge.fill(None);
        self.carry_steps.fill(0);
    }

    pub(super) fn fathom_carried_plunge(&mut self) {
        let Some(best_min) = self.inc.min_obj else {
            return;
        };
        for (v, slot) in self.carried_plunge.iter_mut().enumerate() {
            if slot
                .as_ref()
                .is_some_and(|n| gap_closed(best_min, n.dual_bound))
            {
                *slot = None;
                self.carry_steps[v] = 0;
                self.metrics.telemetry.search.nodes_pruned_bound += 1;
            }
        }
    }
}

fn assign_node_id(st: &mut TreeState, node: &mut SearchNode) {
    if node.id == NodeId(0) {
        node.id = NodeId(st.next_node_id);
        st.next_node_id += 1;
    }
}

fn handle_worker_failure(
    st: &mut TreeState,
    batch_min_dual: f64,
    outcomes: Vec<Option<VirtualSlotOutcome>>,
) {
    for outcome in outcomes.into_iter().flatten() {
        crate::work::add(outcome.worker_work);
        st.metrics.telemetry.lp.merge(&outcome.lp_tel);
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
                    st.open_nodes.push(sibling);
                }
                SlotStepKind::Incomplete { mut node, .. }
                | SlotStepKind::UnresolvedNumerical(mut node) => {
                    assign_node_id(st, &mut node);
                    st.open_nodes.push(node);
                }
                _ => {}
            }
        }
        if let Some(mut carry) = outcome.carry_next {
            assign_node_id(st, &mut carry);
            st.open_nodes.push(carry);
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

fn pop_next_open_node(st: &mut TreeState) -> Option<SearchNode> {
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

fn fill_virtual_slots(st: &mut TreeState, max_rem_nodes: usize) -> Vec<(usize, SearchNode)> {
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

pub(super) fn run_parallel_batch_step(env: &TreeEnv<'_>, st: &mut TreeState) -> LoopControl {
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
                st.open_nodes.push(node);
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
    if merge_virtual_slot_outcomes(env, st, outcomes) {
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
            st.total_open_nodes(),
            st.lp.to_orig_obj(cur_dual),
            st.inc.orig_obj,
            st.metrics.lp_iters,
            env.budget.elapsed_secs(),
        );
    }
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

fn mark_parallel_unresolved(env: &TreeEnv<'_>, st: &mut TreeState, min_dual: f64) {
    st.incomplete = true;
    st.stop_reason = SolveStatus::Unknown;
    record_unresolved_dual(
        &mut st.lost_node_min_dual,
        min_dual,
        env.orig_problem.obj_sense,
    );
}

fn record_step_pseudocost(st: &mut TreeState, meta: StepNodeMeta, node_lp_min_obj: f64) {
    if let Some(bvar) = meta.branched_var {
        let gain = (node_lp_min_obj - meta.parent_lp_obj).max(0.0);
        st.pseudocosts
            .record(bvar, meta.branch_dir, gain, meta.parent_frac);
    }
}

fn step_node_id(st: &mut TreeState, start_node_id: NodeId, step_idx: usize) -> NodeId {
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
    st: &mut TreeState,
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
            st.open_nodes.push(node);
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
            outcome,
        } => {
            record_step_pseudocost(st, meta, node_lp_min_obj);
            merge_optimal_step(env, st, start_node_id, step_idx, outcome)
        }
    }
}

fn merge_optimal_step(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    start_node_id: NodeId,
    step_idx: usize,
    outcome: OptimalStepOutcome,
) -> bool {
    match outcome {
        OptimalStepOutcome::LeafUnresolved {
            node_safe_min_dual,
            int_orig_sol,
        } => {
            if let Some(orig_vals) = int_orig_sol {
                let nid = step_node_id(st, start_node_id, step_idx);
                st.try_accept_incumbent(env.orig_problem, orig_vals, nid, env.budget);
            }
            mark_parallel_unresolved(env, st, node_safe_min_dual);
            false
        }
        OptimalStepOutcome::IntegralLeaf(orig_sol) => {
            let nid = step_node_id(st, start_node_id, step_idx);
            st.try_accept_incumbent(env.orig_problem, orig_sol, nid, env.budget);
            st.metrics.telemetry.search.nodes_integral += 1;
            false
        }
        OptimalStepOutcome::PrunedByBound => {
            st.metrics.telemetry.search.nodes_pruned_bound += 1;
            false
        }
        OptimalStepOutcome::AllIntegralUnresolved(min_dual) => {
            mark_parallel_unresolved(env, st, min_dual);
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
                st.open_nodes.push(sibling);
                st.record_open_nodes();
            }
            true
        }
    }
}

fn store_carried_plunge(
    st: &mut TreeState,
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
        st.open_nodes.push(carry);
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
        st.open_nodes.push(carry);
        st.carry_steps[slot_idx] = 0;
    }
    st.record_open_nodes();
}

fn merge_virtual_slot_outcomes(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    outcomes: Vec<Option<VirtualSlotOutcome>>,
) -> bool {
    let mut global_infeas_triggered = false;
    for mut outcome in outcomes.into_iter().flatten() {
        let slot_idx = outcome.slot_idx;
        crate::work::add(outcome.worker_work);
        st.metrics.telemetry.lp.merge(&outcome.lp_tel);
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
    use crate::search::parallel_pool::{
        MAX_PLUNGE_ITERS, ParallelTreePool, RoundSnapshot, StaticTreeData,
    };
    use crate::search::root::{RootEnv, RootOutcome, solve_root_with_restarts};
    use crate::search::types::{BranchDir, SearchConfig, SearchProblem};
    use crate::toggles::SolverToggles;
    use std::sync::Arc;

    fn test_pool_from_state(env: &TreeEnv<'_>, st: &mut TreeState) -> ParallelTreePool {
        let static_data = StaticTreeData {
            orig_problem: env.orig_problem.clone(),
            reduced: st.reduced.clone(),
            map: st.map.clone(),
            lp: st.lp.clone(),
            int_vars: st.int_vars.clone(),
            orig_sense: env.orig_problem.obj_sense,
            obj_is_integral: env.obj_is_integral,
            seed: env.config.seed,
        };
        ParallelTreePool::new(
            env.num_workers,
            static_data,
            &st.lp_solver,
            &st.root_lb,
            &st.root_ub,
            &st.conflicts,
        )
    }

    fn make_panic_test_tree(threads: usize) -> Option<(MipProblem, SearchConfig, TreeState)> {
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
        let RootOutcome::Ready(ready) = root_out else {
            return None;
        };
        let (st, _, _, _) = TreeState::from_root(*ready, threads, None);
        Some((prob, cfg, st))
    }

    #[test]
    fn persistent_pool_panic_forces_unknown_status_and_preserves_dual_bound() {
        let built = make_panic_test_tree(2);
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
                    bound_changes: Vec::new(),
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
                    bound_changes: Vec::new(),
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
            root_lb: cached_lb,
            root_ub: cached_ub,
            conflicts: cached_conflicts,
            max_activity,
            activity: Arc::new(activity),
            pseudocosts,
            inc_min_snap: None,
            budget: Budget::unbounded(),
            lp_cfg: LpConfig::default(),
            slot_iter_cap: None,
            slot_work_cap: None,
            max_plunge_nodes: MAX_PLUNGE_NODES,
            max_plunge_iters: MAX_PLUNGE_ITERS,
            capture_replay: false,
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
        let built = make_panic_test_tree(4);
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
            effective_node_limit: None,
            num_workers: 4,
        };
        let mut pool = test_pool_from_state(&env, &mut st);
        for _ in 0..3 {
            let (max_activity, activity) = st.conflicts.activity_snapshot();
            let (cached_lb, cached_ub, cached_conflicts) =
                pool.refresh_cached_refs(&st.root_lb, &st.root_ub, &st.conflicts);
            let snap = RoundSnapshot {
                root_lb: cached_lb,
                root_ub: cached_ub,
                conflicts: cached_conflicts,
                max_activity,
                activity: Arc::new(activity),
                pseudocosts: Arc::new(st.pseudocosts.clone()),
                inc_min_snap: None,
                budget: Budget::unbounded(),
                lp_cfg: LpConfig::default(),
                slot_iter_cap: None,
                slot_work_cap: None,
                max_plunge_nodes: MAX_PLUNGE_NODES,
                max_plunge_iters: MAX_PLUNGE_ITERS,
                capture_replay: false,
            };
            let (outcomes, failed) = pool.execute_round(snap, Vec::new());
            assert!(!failed);
            assert!(outcomes.is_empty());
        }
        drop(pool);
    }
}
