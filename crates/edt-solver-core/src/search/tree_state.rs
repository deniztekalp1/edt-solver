use crate::budget::{Budget, is_interrupted};
use crate::index::NodeId;
use crate::lp::{Basis, LpConfig, LpSolution, NodeBasis};
use crate::problem::MipProblem;
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::search::bound_chain::BoundChain;
use crate::search::conflict::{
    ConflictModel, FarkasLearnResult, learn_conflict_from_node, learn_farkas_conflict,
};
use crate::search::conflict_uip::{UipLearnResult, analyze_fbbt_uip_conflict};
use crate::search::fbbt_obj::{ObjPhaseOpts, ObjPropStatus};
use crate::search::leaf::{paranoia_assert_node_not_pruned, paranoia_check_node_bounds};
use crate::search::obj_prop_clique::{NODE_CLIQUE_MAX_DEPTH, propagate_clique_obj_at_node};
use crate::search::tree_cuts::{record_basis_migration_tel, resolve_node_basis_for_epoch};
use crate::search::types::{BoundChange, BranchDir, SearchNode, apply_node_bounds, gap_closed};
use crate::search::{BOUND_TOL, MAX_CONFLICT_DEPTH, MAX_UNRESOLVED_NODES, TreeEnv, TreeState};
use crate::stats::SolveStatus;
use std::sync::Arc;

pub(super) enum DomainProp {
    Feasible { cutoff_tightened: bool },
    FbbtInfeasible,
    SymmetryPruned,
    CutoffPruned,
}

impl TreeState<'_, '_> {
    pub(super) fn propagate_serial_node_domains(
        &mut self,
        env: &TreeEnv<'_>,
        depth: u32,
        dbg_in_node: bool,
    ) -> DomainProp {
        let obj_cutoff = self.current_obj_cutoff(env);
        let track_obj = obj_cutoff.is_some();
        if track_obj {
            self.fbbt.reset_obj_touch(self.obj_prop.model.num_terms());
            self.fbbt
                .record_obj_changes(&self.obj_prop.model, &self.node_changes_buf);
        }
        let prop_mark = ProfileMark::start();
        let fbbt_ok = self.fbbt.propagate_trailed_tracked(
            (&self.reduced, &self.lp_epoch.lp),
            (&mut self.node_lb, &mut self.node_ub),
            &self.node_changes_buf,
            &mut self.conflicts,
            track_obj.then_some(self.obj_prop.model.as_ref()),
        );
        self.metrics
            .profiler
            .record(ProfileComponent::Propagation, prop_mark);
        if !fbbt_ok {
            return DomainProp::FbbtInfeasible;
        }
        let ran_symmetry = self.symmetry.has_node_lex_symmetry();
        if ran_symmetry {
            let sym_mark = ProfileMark::start();
            let sym_ok = self.symmetry.propagate_node(
                &self.reduced,
                &self.lp_epoch.lp,
                &mut self.fbbt,
                &mut self.conflicts,
                (&mut self.node_lb, &mut self.node_ub),
                (dbg_in_node, env.debug_sol, &self.map.reduced_to_orig),
            );
            self.metrics
                .profiler
                .record(ProfileComponent::SymmetryProp, sym_mark);
            if !sym_ok {
                return DomainProp::SymmetryPruned;
            }
        }
        let Some(cutoff) = obj_cutoff else {
            return DomainProp::Feasible {
                cutoff_tightened: false,
            };
        };
        let obj_mark = ProfileMark::start();
        let (store, watches) = self.conflicts.split_mut();
        let out = self.fbbt.propagate_objective_phase(
            (&self.reduced, &self.lp_epoch.lp),
            &self.obj_prop.model,
            cutoff,
            (&mut self.node_lb, &mut self.node_ub),
            (store, watches),
            ObjPhaseOpts::full_node(self.lp_epoch.lp.num_rows, !ran_symmetry, true),
        );
        self.metrics.telemetry.search.obj_prop_calls += out.calls;
        self.metrics.telemetry.search.obj_prop_tightenings += out.tightenings;
        let mut cutoff_tightened = match out.status {
            ObjPropStatus::CutoffPruned => {
                self.metrics
                    .profiler
                    .record(ProfileComponent::Propagation, obj_mark);
                self.metrics.telemetry.search.obj_prop_pruned += 1;
                return DomainProp::CutoffPruned;
            }
            ObjPropStatus::Feasible { cutoff_tightened } => cutoff_tightened,
        };
        if depth <= NODE_CLIQUE_MAX_DEPTH
            && let Some(graph) = self.obj_prop.conflict_graph.as_deref()
            && !graph.is_empty()
        {
            let clq_out = propagate_clique_obj_at_node(
                (&self.reduced, &self.lp_epoch.lp),
                (&self.obj_prop.model, graph, cutoff),
                (&mut self.node_lb, &mut self.node_ub),
                &mut self.fbbt,
                (store, watches),
                true,
            );
            self.metrics.telemetry.search.obj_prop_calls += clq_out.calls;
            self.metrics.telemetry.search.obj_prop_tightenings += clq_out.tightenings;
            match clq_out.status {
                ObjPropStatus::CutoffPruned => {
                    self.metrics
                        .profiler
                        .record(ProfileComponent::Propagation, obj_mark);
                    self.metrics.telemetry.search.obj_prop_pruned += 1;
                    return DomainProp::CutoffPruned;
                }
                ObjPropStatus::Feasible {
                    cutoff_tightened: clq_t,
                } => cutoff_tightened |= clq_t,
            }
        }
        self.metrics
            .profiler
            .record(ProfileComponent::Propagation, obj_mark);
        DomainProp::Feasible { cutoff_tightened }
    }

    pub(super) fn apply_sb_common_deductions(
        &mut self,
        env: &TreeEnv<'_>,
        extra_changes: Option<&mut Vec<BoundChange>>,
        deductions: &[BoundChange],
        is_root: bool,
        dbg_in_node: bool,
    ) -> bool {
        if deductions.is_empty() {
            return true;
        }
        let (lb, ub) = if is_root {
            (&mut self.root_lb, &mut self.root_ub)
        } else {
            (&mut self.node_lb, &mut self.node_ub)
        };
        let mut changes = extra_changes;
        let mut any_improved = false;
        for &bc in deductions {
            let c = bc.col as usize;
            let improved = if bc.is_lower && bc.bound > lb[c] + BOUND_TOL {
                lb[c] = bc.bound;
                true
            } else if !bc.is_lower && bc.bound < ub[c] - BOUND_TOL {
                ub[c] = bc.bound;
                true
            } else {
                false
            };
            if lb[c] > ub[c] + BOUND_TOL {
                paranoia_assert_node_not_pruned(dbg_in_node, "sb_common_deduction_infeasible");
                return false;
            }
            any_improved |= improved;
            if improved && let Some(ref mut list) = changes {
                list.push(bc);
            }
        }
        if is_root && any_improved {
            if deductions.iter().any(|bc| bc.from_rc_fix) {
                self.mark_root_cutoff_tightened();
            }
            self.refresh_obj_prop_baseline();
        }
        let bounds = if is_root {
            (&self.root_lb[..], &self.root_ub[..])
        } else {
            (&self.node_lb[..], &self.node_ub[..])
        };
        paranoia_check_node_bounds(
            dbg_in_node,
            env.debug_sol,
            env.orig_problem,
            &self.map.reduced_to_orig,
            self.inc.min_obj,
            bounds,
            "sb_common_deductions",
        );
        true
    }

    pub(super) fn observe_shadow_node(
        &mut self,
        depth: u32,
        lp_sol: &LpSolution,
        node_min_obj: f64,
    ) {
        if let Some(ref mut shadow) = self.shadow {
            shadow.observe_tree_node(
                &self.lp_epoch.lp,
                (&self.node_lb, &self.node_ub),
                &lp_sol.basis,
                &lp_sol.primal,
                depth,
                node_min_obj,
            );
        }
    }

    pub(super) fn maybe_propagate_global_units(&mut self) -> bool {
        if self.global_unit_fixings >= self.last_global_prop_fixings + 4 {
            self.last_global_prop_fixings = self.global_unit_fixings;
            let mark = ProfileMark::start();
            let ok = self.fbbt.propagate_all_with_conflicts(
                &self.reduced,
                &self.lp_epoch.lp,
                &mut self.root_lb,
                &mut self.root_ub,
                &mut self.conflicts,
            );
            self.metrics
                .profiler
                .record(ProfileComponent::Propagation, mark);
            if !ok {
                return false;
            }
            self.refresh_obj_prop_baseline();
            self.conflicts
                .notify_root_fix(0, &self.root_lb, &self.root_ub);
        }
        true
    }

    pub(super) fn handle_fbbt_infeasible(&mut self, env: &TreeEnv<'_>, node: &SearchNode) -> bool {
        if node.depth > MAX_CONFLICT_DEPTH {
            return false;
        }
        let mark = ProfileMark::start();
        let model = ConflictModel {
            reduced: &self.reduced,
            map: &self.map,
            lp: &self.lp_epoch.lp,
            debug_sol: self.conflict_debug_sol(env),
        };
        let mut global_infeas = false;
        let mut need_prop = false;
        match analyze_fbbt_uip_conflict(
            &model,
            &mut self.root_lb,
            &mut self.root_ub,
            (&self.node_lb, &self.node_ub),
            &mut self.fbbt.trail,
            &mut self.conflicts,
        ) {
            UipLearnResult::GlobalInfeasible => global_infeas = true,
            UipLearnResult::UnitFixed => {
                self.global_unit_fixings += 1;
                need_prop = true;
            }
            UipLearnResult::ClauseAdded => {}
            UipLearnResult::NoClause => {
                node.bound_changes
                    .materialize_into(&mut self.node_changes_buf);
                learn_conflict_from_node(
                    &model,
                    &mut self.root_lb,
                    &mut self.root_ub,
                    &self.node_changes_buf,
                    true,
                    &mut self.conflict_ws,
                    (&mut self.fbbt, &mut self.conflicts),
                );
            }
        }
        self.metrics
            .profiler
            .record(ProfileComponent::ConflictAnalysis, mark);
        if need_prop {
            self.refresh_obj_prop_baseline();
        }
        global_infeas || (need_prop && !self.maybe_propagate_global_units())
    }

    pub(super) fn handle_lp_infeasible(
        &mut self,
        env: &TreeEnv<'_>,
        node: &SearchNode,
        farkas_ray: Option<&[(usize, f64)]>,
        w_bounds: (&[f64], &[f64]),
        use_trail: bool,
    ) -> bool {
        let mark = ProfileMark::start();
        let model = ConflictModel {
            reduced: &self.reduced,
            map: &self.map,
            lp: &self.lp_epoch.lp,
            debug_sol: self.conflict_debug_sol(env),
        };
        let mut learned_via_farkas = false;
        let mut unit_fixed = false;
        if let Some(ray) = farkas_ray {
            let trail = use_trail.then_some(&mut self.fbbt.trail);
            match learn_farkas_conflict(
                &model,
                ray,
                (&mut self.root_lb, &mut self.root_ub),
                w_bounds,
                trail,
                &mut self.conflict_ws,
                &mut self.conflicts,
            ) {
                FarkasLearnResult::GlobalInfeasible => {
                    self.metrics
                        .profiler
                        .record(ProfileComponent::ConflictAnalysis, mark);
                    return true;
                }
                FarkasLearnResult::UnitFixed => {
                    learned_via_farkas = true;
                    unit_fixed = true;
                    self.global_unit_fixings += 1;
                }
                FarkasLearnResult::ClauseAdded => learned_via_farkas = true,
                FarkasLearnResult::NoClause => {}
            }
        }
        if !learned_via_farkas && node.depth <= MAX_CONFLICT_DEPTH {
            node.bound_changes
                .materialize_into(&mut self.node_changes_buf);
            learn_conflict_from_node(
                &model,
                &mut self.root_lb,
                &mut self.root_ub,
                &self.node_changes_buf,
                false,
                &mut self.conflict_ws,
                (&mut self.fbbt, &mut self.conflicts),
            );
        }
        self.metrics
            .profiler
            .record(ProfileComponent::ConflictAnalysis, mark);
        if unit_fixed {
            self.refresh_obj_prop_baseline();
        }
        !self.maybe_propagate_global_units()
    }

    #[inline]
    pub(super) fn carried_plunge_count(&self) -> usize {
        self.carried_plunge.iter().filter(|s| s.is_some()).count()
    }

    #[inline]
    pub(super) fn total_open_nodes(&self) -> usize {
        self.open_nodes.len()
            + usize::from(self.active_plunge.is_some())
            + self.carried_plunge_count()
    }

    #[inline]
    pub(super) fn record_open_nodes(&mut self) {
        let open = self.total_open_nodes();
        if open > self.metrics.telemetry.search.peak_open_nodes {
            self.metrics.telemetry.search.peak_open_nodes = open;
        }
    }

    pub(super) fn push_open_node(&mut self, mut node: SearchNode) {
        const MAX_OPEN_BASIS_BYTES: usize = 256 * 1024 * 1024;
        if let Some(basis) = node.basis.take() {
            let open_cnt = self.open_nodes.len().saturating_add(1);
            let (no_dse_b, with_dse_b) = basis.compact_byte_estimates();
            if open_cnt.saturating_mul(with_dse_b) <= MAX_OPEN_BASIS_BYTES {
                node.basis = Some(basis.into_compact(true));
            } else if open_cnt.saturating_mul(no_dse_b) <= MAX_OPEN_BASIS_BYTES {
                node.basis = Some(basis.into_compact(false));
            }
        }
        self.open_nodes.push(node);
    }

    pub(super) fn make_domain_fixed_child(
        &mut self,
        parent_id: Option<NodeId>,
        child_depth: u32,
        objs: (f64, f64),
        basis: Option<Arc<Basis>>,
        bound_changes: BoundChain,
    ) -> SearchNode {
        let active_cuts = Arc::clone(&self.lp_epoch.active_cuts);
        let child = SearchNode {
            id: NodeId(self.next_node_id),
            parent_id,
            depth: child_depth,
            dual_bound: objs.1,
            bound_changes,
            basis: basis.map(|b| NodeBasis::full(b, active_cuts)),
            branched_var: None,
            branch_dir: BranchDir::Down,
            parent_lp_obj: objs.0,
            parent_frac: 0.5,
        };
        self.next_node_id += 1;
        child
    }

    pub(super) fn solve_top_node_lp_for_rins(
        &mut self,
        env: &TreeEnv<'_>,
        top: &SearchNode,
    ) -> Option<(LpSolution, Vec<f64>, Vec<f64>)> {
        let mut r_lb = vec![0.0; self.root_lb.len()];
        let mut r_ub = vec![0.0; self.root_ub.len()];
        top.bound_changes
            .materialize_into(&mut self.node_changes_buf);
        if !apply_node_bounds(
            &self.root_lb,
            &self.root_ub,
            &self.node_changes_buf,
            &mut r_lb,
            &mut r_ub,
        ) {
            return None;
        }
        let r_max_iters = env.budget.remaining_lp_iters(self.metrics.lp_iters, 5_000) as u64;
        if r_max_iters == 0 {
            return None;
        }
        let r_cfg = LpConfig {
            max_iters: r_max_iters,
            time_limit_s: env.budget.lp_time_limit_s(0.15),
            seed: env.config.seed.wrapping_add(self.nodes_processed),
            ..LpConfig::default()
        };
        let (r_basis, resolve_kind) = resolve_node_basis_for_epoch(
            top.basis.as_ref(),
            self.root_basis.as_deref(),
            true,
            &self.lp_epoch,
            &mut self.basis_unpack_buf,
        );
        let r_sol = self
            .lp_solver
            .solve_with_bounds(&r_lb, &r_ub, r_basis, &r_cfg);
        record_basis_migration_tel(
            &mut self.metrics.telemetry.lp_epochs,
            resolve_kind,
            r_sol.iters,
            r_sol.telemetry.refactorizations,
        );
        self.metrics.lp_iters += r_sol.iters;
        Some((r_sol, r_lb, r_ub))
    }

    pub(super) fn drain_carried_into_open(&mut self) {
        for idx in 0..self.carried_plunge.len() {
            if let Some(node) = self.carried_plunge[idx].take() {
                self.push_open_node(node);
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

    pub(super) fn record_unresolved_dual_node(
        &mut self,
        id: NodeId,
        depth: u32,
        dual_bound: f64,
    ) -> bool {
        self.record_unresolved_node(SearchNode::unresolved_dual(id, depth, dual_bound))
    }

    pub(super) fn record_unresolved_node(&mut self, node: SearchNode) -> bool {
        self.metrics.telemetry.search.numerical_errors += 1;
        if self
            .inc
            .min_obj
            .is_some_and(|bm| gap_closed(bm, node.dual_bound))
        {
            self.metrics.telemetry.search.nodes_pruned_bound += 1;
            self.metrics.telemetry.search.unresolved_nodes_fathomed += 1;
            return false;
        }
        self.unresolved_nodes.push(node);
        if self.unresolved_nodes.len() >= MAX_UNRESOLVED_NODES {
            self.incomplete = true;
            self.stop_reason = SolveStatus::Unknown;
            return true;
        }
        false
    }

    pub(super) fn fathom_unresolved_nodes(&mut self) {
        if self.unresolved_nodes.is_empty() {
            return;
        }
        let Some(best_min) = self.inc.min_obj else {
            return;
        };
        let before = self.unresolved_nodes.len();
        self.unresolved_nodes
            .retain(|n| !gap_closed(best_min, n.dual_bound));
        let fathomed = (before - self.unresolved_nodes.len()) as u64;
        if fathomed > 0 {
            self.metrics.telemetry.search.nodes_pruned_bound += fathomed;
            self.metrics.telemetry.search.unresolved_nodes_fathomed += fathomed;
        }
    }

    pub(super) fn try_accept_incumbent(
        &mut self,
        orig_problem: &MipProblem,
        orig_vals: Vec<f64>,
        node_id: NodeId,
        source: &str,
        budget: Budget,
    ) -> bool {
        let accepted =
            self.inc
                .try_accept(orig_problem, orig_vals, node_id, source, budget, self.trace);
        if accepted {
            self.fathom_unresolved_nodes();
        }
        accepted
    }

    pub(super) fn emit_dual_bound_and_heartbeat(&mut self, env: &TreeEnv<'_>) {
        let min_db = self.current_dual_bound(None);
        let clamped = self.inc.min_obj.map_or(min_db, |bm| min_db.min(bm));
        let want_dual = self.trace.would_improve_dual(clamped);
        let want_hb = self.trace.has_heartbeat_sink();
        if !want_dual && !want_hb {
            return;
        }
        let elapsed = env.budget.elapsed_secs();
        let orig_dual = clamped.is_finite().then(|| self.lp().to_orig_obj(clamped));
        if want_dual && let Some(d) = orig_dual {
            self.trace
                .record_dual_bound(self.nodes_processed, clamped, d, elapsed);
        }
        if want_hb {
            self.trace.maybe_heartbeat(
                elapsed,
                self.nodes_processed,
                self.metrics.lp_iters,
                crate::work::current(),
                self.inc.orig_obj,
                orig_dual,
            );
        }
    }

    pub(super) fn current_dual_bound(&self, extra_node_dual: Option<f64>) -> f64 {
        let mut min_db = extra_node_dual.unwrap_or(f64::INFINITY);
        if let Some(ref p_node) = self.active_plunge {
            min_db = min_db.min(p_node.dual_bound);
        }
        for c_node in self.carried_plunge.iter().flatten() {
            min_db = min_db.min(c_node.dual_bound);
        }
        if let Some(top) = self.open_nodes.peek() {
            min_db = min_db.min(top.dual_bound);
        }
        for u in &self.unresolved_nodes {
            min_db = min_db.min(u.dual_bound);
        }
        if let Some(lost_db) = self.lost_node_min_dual {
            min_db = min_db.min(lost_db);
        }
        if !min_db.is_finite() {
            min_db = self.root_min_dual;
        }
        min_db
    }
}

pub(super) fn check_stop_limits(env: &TreeEnv<'_>, st: &mut TreeState<'_, '_>) -> bool {
    if is_interrupted() {
        st.incomplete = true;
        st.stop_reason = SolveStatus::Interrupted;
        return true;
    }
    if env.budget.is_work_exceeded() {
        st.incomplete = true;
        st.stop_reason = SolveStatus::WorkLimit;
        return true;
    }
    if env.budget.is_time_exceeded() {
        st.incomplete = true;
        st.stop_reason = SolveStatus::TimeLimit;
        return true;
    }
    if env
        .effective_node_limit
        .is_some_and(|cap| st.nodes_processed >= cap)
    {
        st.incomplete = true;
        st.stop_reason = SolveStatus::NodeLimit;
        return true;
    }
    if env.budget.lp_iters_exceeded(st.metrics.lp_iters) {
        st.incomplete = true;
        st.stop_reason = SolveStatus::IterationLimit;
        return true;
    }
    false
}
