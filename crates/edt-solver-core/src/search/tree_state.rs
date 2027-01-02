use crate::budget::Budget;
use crate::index::NodeId;
use crate::lp::{Basis, LpConfig, LpProblem, LpSolution, LpStatus, NodeBasis};
use crate::problem::MipProblem;
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::replay::{
    BasisStatusSnapshot, LnsProblemSnapshot, LnsStateSnapshot, LpMatrixSnapshot,
    NumericalNodeSnapshot, REPLAY_SCHEMA_VERSION,
};
use crate::search::MAX_PLUNGE_DEPTH;
use crate::search::conflict::{
    ConflictModel, FarkasLearnResult, learn_conflict_from_node, learn_farkas_conflict,
};
use crate::search::conflict::{UipLearnResult, analyze_fbbt_uip_conflict};
use crate::search::leaf::{paranoia_assert_node_not_pruned, paranoia_check_node_bounds};
use crate::search::tree_cuts::{record_basis_migration_tel, resolve_node_basis_for_epoch};
use crate::search::types::gap_closed;
use crate::search::types::{BoundChange, BranchOrigin, Pseudocosts, SearchNode, apply_node_bounds};
use crate::search::{
    BOUND_TOL, MAX_CONFLICT_DEPTH, MAX_NUM_ERR_BRANCHES, MAX_UNRESOLVED_NODES, TreeEnv, TreeState,
};
use std::sync::Arc;

pub(super) enum DeductionTarget<'a> {
    Root,
    Node(&'a mut Vec<BoundChange>),
}

impl TreeState<'_, '_> {
    pub(super) fn apply_sb_common_deductions(
        &mut self,
        env: &TreeEnv<'_>,
        mut target: DeductionTarget<'_>,
        deductions: &[BoundChange],
        dbg_in_node: bool,
    ) -> bool {
        if deductions.is_empty() {
            return true;
        }
        let is_root = matches!(target, DeductionTarget::Root);
        let (lb, ub) = if is_root {
            (&mut self.model.root_lb, &mut self.model.root_ub)
        } else {
            (&mut self.buf.node_lb, &mut self.buf.node_ub)
        };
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
            if improved && let DeductionTarget::Node(ref mut list) = target {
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
            (&self.model.root_lb[..], &self.model.root_ub[..])
        } else {
            (&self.buf.node_lb[..], &self.buf.node_ub[..])
        };
        paranoia_check_node_bounds(
            dbg_in_node,
            env.debug_sol,
            env.orig_problem,
            &self.model.map.reduced_to_orig,
            self.inc.primal_bound(),
            bounds,
            "sb_common_deductions",
        );
        true
    }

    pub(super) fn apply_sb_deductions_or_prune(
        &mut self,
        env: &TreeEnv<'_>,
        depth: u32,
        extra_delta: &mut Vec<BoundChange>,
        extra_deductions: &[BoundChange],
        dbg_in_node: bool,
    ) -> Option<bool> {
        let before = extra_delta.len();
        if !self.apply_sb_common_deductions(
            env,
            DeductionTarget::Node(extra_delta),
            extra_deductions,
            dbg_in_node,
        ) {
            self.record_pruned_node_weight(depth);
            self.metrics.telemetry.search.nodes_pruned_infeasible += 1;
            self.exec.plunge_mut().steps = 0;
            return None;
        }
        Some(extra_delta.len() > before)
    }

    pub(super) fn maybe_propagate_global_units(&mut self) -> bool {
        if self.prop.global_unit_fixings >= self.prop.last_global_prop_fixings + 4 {
            self.invalidate_plunge_cache();
            self.prop.last_global_prop_fixings = self.prop.global_unit_fixings;
            let mark = ProfileMark::start();
            let ok = self.prop.fbbt.propagate_all_with_conflicts(
                &self.model.reduced,
                &self.cuts.lp_epoch.lp,
                &mut self.model.root_lb,
                &mut self.model.root_ub,
                &mut self.prop.conflicts,
            );
            self.metrics
                .profiler
                .record(ProfileComponent::Propagation, mark);
            if !ok {
                return false;
            }
            self.refresh_obj_prop_baseline();
            self.prop
                .conflicts
                .notify_root_fix(0, &self.model.root_lb, &self.model.root_ub);
        }
        true
    }

    pub(super) fn handle_fbbt_infeasible(&mut self, env: &TreeEnv<'_>, node: &SearchNode) -> bool {
        if node.depth > MAX_CONFLICT_DEPTH {
            return false;
        }
        let mark = ProfileMark::start();
        let model = ConflictModel {
            reduced: &self.model.reduced,
            map: &self.model.map,
            lp: &self.cuts.lp_epoch.lp,
            debug_sol: self.conflict_debug_sol(env),
        };
        let mut global_infeas = false;
        let mut need_prop = false;
        match analyze_fbbt_uip_conflict(
            &model,
            &mut self.model.root_lb,
            &mut self.model.root_ub,
            (&self.buf.node_lb, &self.buf.node_ub),
            &mut self.prop.fbbt.trail,
            &mut self.prop.conflicts,
        ) {
            UipLearnResult::GlobalInfeasible => global_infeas = true,
            UipLearnResult::UnitFixed => {
                self.prop.global_unit_fixings += 1;
                need_prop = true;
            }
            UipLearnResult::ClauseAdded => {}
            UipLearnResult::NoClause => {
                node.bound_changes
                    .materialize_into(&mut self.buf.node_changes_buf);
                if learn_conflict_from_node(
                    &model,
                    &mut self.model.root_lb,
                    &mut self.model.root_ub,
                    &self.buf.node_changes_buf,
                    true,
                    &mut self.prop.conflict_ws,
                    (&mut self.prop.fbbt, &mut self.prop.conflicts),
                ) {
                    self.prop.global_unit_fixings += 1;
                    need_prop = true;
                }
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
            reduced: &self.model.reduced,
            map: &self.model.map,
            lp: &self.cuts.lp_epoch.lp,
            debug_sol: self.conflict_debug_sol(env),
        };
        let mut learned_via_farkas = false;
        let mut unit_fixed = false;
        if let Some(ray) = farkas_ray {
            let trail = use_trail.then_some(&mut self.prop.fbbt.trail);
            match learn_farkas_conflict(
                &model,
                ray,
                (&mut self.model.root_lb, &mut self.model.root_ub),
                w_bounds,
                trail,
                &mut self.prop.conflict_ws,
                &mut self.prop.conflicts,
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
                    self.prop.global_unit_fixings += 1;
                }
                FarkasLearnResult::ClauseAdded => learned_via_farkas = true,
                FarkasLearnResult::NoClause => {}
            }
        }
        if !learned_via_farkas && node.depth <= MAX_CONFLICT_DEPTH {
            node.bound_changes
                .materialize_into(&mut self.buf.node_changes_buf);
            if learn_conflict_from_node(
                &model,
                &mut self.model.root_lb,
                &mut self.model.root_ub,
                &self.buf.node_changes_buf,
                false,
                &mut self.prop.conflict_ws,
                (&mut self.prop.fbbt, &mut self.prop.conflicts),
            ) {
                self.prop.global_unit_fixings += 1;
                unit_fixed = true;
            }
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
        self.exec
            .carried_plunge()
            .iter()
            .filter(|s| s.is_some())
            .count()
    }

    #[inline]
    pub(super) fn total_open_nodes(&self) -> usize {
        self.ctrl.open_nodes.len()
            + usize::from(self.exec.plunge().active_node.is_some())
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
            let open_cnt = self.ctrl.open_nodes.len().saturating_add(1);
            let (no_dse_b, with_dse_b) = basis.compact_byte_estimates();
            if open_cnt.saturating_mul(with_dse_b) <= MAX_OPEN_BASIS_BYTES {
                node.basis = Some(basis.into_compact(true));
            } else if open_cnt.saturating_mul(no_dse_b) <= MAX_OPEN_BASIS_BYTES {
                node.basis = Some(basis.into_compact(false));
            }
        }
        self.ctrl.open_nodes.push(node);
    }

    pub(super) fn make_domain_fixed_child(
        &mut self,
        parent_id: Option<NodeId>,
        child_depth: u32,
        objs: (f64, f64),
        basis: Option<Arc<Basis>>,
        bound_changes: BoundChain,
        branch_origin: BranchOrigin,
    ) -> SearchNode {
        let active_cuts = Arc::clone(&self.cuts.lp_epoch.active_cuts);
        let child = SearchNode {
            id: NodeId(self.ctrl.next_node_id),
            parent_id,
            depth: child_depth,
            dual_bound: objs.1,
            bound_changes,
            basis: basis.map(|b| NodeBasis::full(b, active_cuts)),
            origin: None,
            branch_origin,
        };
        self.ctrl.next_node_id += 1;
        child
    }

    pub(super) fn solve_top_node_lp_for_rins(
        &mut self,
        env: &TreeEnv<'_>,
        top: &SearchNode,
    ) -> Option<(LpSolution, Vec<f64>, Vec<f64>)> {
        let mut r_lb = vec![0.0; self.model.root_lb.len()];
        let mut r_ub = vec![0.0; self.model.root_ub.len()];
        top.bound_changes
            .materialize_into(&mut self.buf.node_changes_buf);
        if !apply_node_bounds(
            &self.model.root_lb,
            &self.model.root_ub,
            &self.buf.node_changes_buf,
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
            seed: env.config.seed.wrapping_add(self.ctrl.nodes_processed),
            ..LpConfig::default()
        };
        let (r_basis, resolve_kind) = resolve_node_basis_for_epoch(
            top.basis.as_ref(),
            self.cuts.root_basis.as_deref(),
            true,
            &self.cuts.lp_epoch,
            &mut self.buf.basis_unpack_buf,
        );
        let r_sol = self
            .cuts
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
        let Some(par) = self.exec.parallel_mut() else {
            return;
        };
        let drained: Vec<SearchNode> = par
            .carried_plunge
            .iter_mut()
            .filter_map(Option::take)
            .collect();
        par.carry_steps.fill(0);
        for node in drained {
            self.push_open_node(node);
        }
    }

    pub(super) fn clear_all_open_nodes(&mut self) {
        self.ctrl.open_nodes.clear();
        self.clear_serial_plunge();
        self.exec.with_parallel_mut(|p| {
            p.carried_plunge.fill(None);
            p.carry_steps.fill(0);
        });
    }

    #[inline]
    pub(super) fn record_pruned_node_weight(&mut self, depth: u32) {
        add_pruned_weight(&mut self.ctrl.pruned_tree_weight, depth);
    }

    pub(super) fn fathom_carried_plunge(&mut self) {
        let (Some(pb), Some(par)) = (self.inc.primal_bound(), self.exec.parallel_mut()) else {
            return;
        };
        let min_offset = self.inc.min_obj_offset();
        for (v, slot) in par.carried_plunge.iter_mut().enumerate() {
            if let Some(n) = slot.as_ref()
                && pb.fathoms_min_dual_with_offset(n.dual_bound, min_offset)
            {
                add_pruned_weight(&mut self.ctrl.pruned_tree_weight, n.depth);
                *slot = None;
                par.carry_steps[v] = 0;
                self.metrics
                    .telemetry
                    .search
                    .record_bound_prune(crate::stats::BoundPruneSite::Queue, 1);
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
        if self.inc.bound_fathoms(node.dual_bound) {
            self.record_pruned_node_weight(node.depth);
            self.record_bound_prune(crate::stats::BoundPruneSite::Other, 1);
            self.metrics.telemetry.search.unresolved_nodes_fathomed += 1;
            return false;
        }
        if self.ctrl.unresolved_nodes.len() >= MAX_UNRESOLVED_NODES {
            self.fathom_unresolved_nodes();
        }
        if self.ctrl.unresolved_nodes.len() >= MAX_UNRESOLVED_NODES {
            let folded_dual = if node.dual_bound.is_nan() {
                f64::NEG_INFINITY
            } else {
                node.dual_bound
            };
            self.ctrl.lost_node_min_dual = Some(
                self.ctrl
                    .lost_node_min_dual
                    .map_or(folded_dual, |prev| prev.min(folded_dual)),
            );
            self.ctrl.overflow_unresolved_nodes =
                self.ctrl.overflow_unresolved_nodes.saturating_add(1);
            return false;
        }
        self.ctrl.unresolved_nodes.push(node);
        false
    }

    pub(super) fn maybe_capture_lns_snapshot(
        &mut self,
        env: &TreeEnv<'_>,
        node_id: NodeId,
        depth: u32,
        node_safe_min_dual: f64,
        lp_primal: &[f64],
    ) {
        if self.ctrl.capture_flags.lns_written {
            return;
        }
        let Some(path) = env.config.capture.lns_snapshot.as_deref() else {
            return;
        };
        let (Some(inc_orig_sol), Some(inc_obj)) = (self.inc.orig_sol(), self.inc.orig_obj()) else {
            return;
        };
        let incumbent_primal: Vec<f64> = self
            .model
            .map
            .reduced_to_orig
            .iter()
            .map(|&orig_j| inc_orig_sol.get(orig_j).copied().unwrap_or(0.0))
            .collect();
        let snap = LnsStateSnapshot {
            schema_version: REPLAY_SCHEMA_VERSION,
            problem: LnsProblemSnapshot::from_mip(
                &self.model.reduced,
                Some(&self.model.root_lb),
                Some(&self.model.root_ub),
            ),
            incumbent_primal,
            incumbent_obj: inc_obj,
            lp_primal: lp_primal.to_vec(),
            dual_bound: self.lp().to_orig_obj(node_safe_min_dual),
            cutoff: self.inc.min_obj().map(|m| self.lp().to_orig_obj(m)),
            node_id: node_id.0,
            depth,
            seed: env.config.seed,
        };
        let _ = snap.save_json(path);
        self.ctrl.capture_flags.lns_written = true;
    }

    pub(super) fn maybe_capture_num_fail_snapshot(
        &mut self,
        env: &TreeEnv<'_>,
        node: &SearchNode,
        from_node_chain: bool,
        status: LpStatus,
    ) {
        if status != LpStatus::NumericalError || self.ctrl.capture_flags.num_fail_written {
            return;
        }
        let Some(path) = env.config.capture.num_fail_snapshot.as_deref() else {
            return;
        };
        if from_node_chain {
            node.bound_changes
                .materialize_into(&mut self.buf.node_changes_buf);
            let _ = apply_node_bounds(
                &self.model.root_lb,
                &self.model.root_ub,
                &self.buf.node_changes_buf,
                &mut self.buf.node_lb,
                &mut self.buf.node_ub,
            );
        }
        let (warm_ref, _) = resolve_node_basis_for_epoch(
            node.basis.as_ref(),
            self.cuts.root_basis.as_deref(),
            true,
            &self.cuts.lp_epoch,
            &mut self.buf.basis_unpack_buf,
        );
        let lp = &self.cuts.lp_epoch.lp;
        let warm_basis =
            warm_ref.map(|b| BasisStatusSnapshot::from_basis(b, lp.num_cols, lp.num_rows));
        let snap = NumericalNodeSnapshot {
            schema_version: REPLAY_SCHEMA_VERSION,
            lp: LpMatrixSnapshot::from_lp(lp),
            node_col_lb: self.buf.node_lb.clone(),
            node_col_ub: self.buf.node_ub.clone(),
            warm_basis,
            node_id: node.id.0,
            depth: node.depth,
            parent_dual_bound: node.dual_bound,
            failure_status: format!("{status:?}"),
        };
        let _ = snap.save_json(path);
        self.ctrl.capture_flags.num_fail_written = true;
    }

    pub(super) fn handle_numerical_error_node(
        &mut self,
        node: SearchNode,
        fallback_branch: Option<(usize, f64)>,
    ) -> bool {
        if self.inc.bound_fathoms(node.dual_bound) {
            return self.record_unresolved_node(node);
        }
        if let Some((bvar, split)) = fallback_branch
            && self.ctrl.num_err_branches < MAX_NUM_ERR_BRANCHES
        {
            self.ctrl.num_err_branches += 1;
            self.metrics.telemetry.search.numerical_recoveries += 1;
            let make_child = |id: u64, is_lower: bool, bound: f64| SearchNode {
                id: NodeId(id),
                parent_id: Some(node.id),
                depth: node.depth + 1,
                dual_bound: node.dual_bound,
                bound_changes: node.bound_changes.push_one(BoundChange {
                    col: bvar as u32,
                    is_lower,
                    bound,
                    from_rc_fix: false,
                }),
                basis: None,
                origin: None,
                branch_origin: BranchOrigin::Standard,
            };
            let left = make_child(self.ctrl.next_node_id, false, split);
            self.ctrl.next_node_id += 1;
            let right = make_child(self.ctrl.next_node_id, true, split + 1.0);
            self.ctrl.next_node_id += 1;
            self.push_open_node(left);
            self.push_open_node(right);
            self.record_open_nodes();
            return false;
        }
        self.record_unresolved_node(node)
    }

    pub(super) fn fathom_unresolved_nodes(&mut self) {
        let Some(pb) = self.inc.primal_bound() else {
            return;
        };
        let min_offset = self.inc.min_obj_offset();
        if !self.ctrl.unresolved_nodes.is_empty() {
            let before = self.ctrl.unresolved_nodes.len();
            let weight = &mut self.ctrl.pruned_tree_weight;
            self.ctrl.unresolved_nodes.retain(|n| {
                let pruned = pb.fathoms_min_dual_with_offset(n.dual_bound, min_offset);
                if pruned {
                    add_pruned_weight(weight, n.depth);
                }
                !pruned
            });
            let fathomed = (before - self.ctrl.unresolved_nodes.len()) as u64;
            if fathomed > 0 {
                self.record_bound_prune(crate::stats::BoundPruneSite::Other, fathomed);
                self.metrics.telemetry.search.unresolved_nodes_fathomed += fathomed;
            }
        }
        if !self.ctrl.worker_failed
            && self.ctrl.overflow_unresolved_nodes > 0
            && self
                .ctrl
                .lost_node_min_dual
                .is_some_and(|lost_db| pb.fathoms_min_dual_with_offset(lost_db, min_offset))
        {
            let fathomed = self.ctrl.overflow_unresolved_nodes;
            self.ctrl.overflow_unresolved_nodes = 0;
            self.ctrl.lost_node_min_dual = None;
            self.record_bound_prune(crate::stats::BoundPruneSite::Other, fathomed);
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
        self.br
            .dual_stagnation
            .observe(min_db.max(self.br.root_min_dual), self.ctrl.nodes_processed);
        let clamped = self.inc.min_obj().map_or(min_db, |bm| min_db.min(bm));
        let want_dual = self.trace.would_improve_dual(clamped);
        let want_hb = self.trace.has_heartbeat_sink();
        if !want_dual && !want_hb {
            return;
        }
        let elapsed = env.budget.elapsed_secs();
        let orig_dual = clamped.is_finite().then(|| self.lp().to_orig_obj(clamped));
        if want_dual && let Some(d) = orig_dual {
            self.trace
                .record_dual_bound(self.ctrl.nodes_processed, clamped, d, elapsed);
        }
        if want_hb {
            self.trace.maybe_heartbeat(
                elapsed,
                self.ctrl.nodes_processed,
                self.metrics.lp_iters,
                crate::work::current(),
                self.inc.orig_obj(),
                orig_dual,
            );
        }
    }

    pub(super) fn current_dual_bound(&self, extra_node_dual: Option<f64>) -> f64 {
        let mut min_db = extra_node_dual.unwrap_or(f64::INFINITY);
        if let Some(ref p_node) = self.exec.plunge().active_node {
            min_db = min_db.min(p_node.dual_bound);
        }
        for c_node in self.exec.carried_plunge().iter().flatten() {
            min_db = min_db.min(c_node.dual_bound);
        }
        if let Some(top) = self.ctrl.open_nodes.peek() {
            min_db = min_db.min(top.dual_bound);
        }
        for u in &self.ctrl.unresolved_nodes {
            min_db = min_db.min(u.dual_bound);
        }
        if let Some(lost_db) = self.ctrl.lost_node_min_dual {
            min_db = min_db.min(lost_db);
        }
        if !min_db.is_finite() {
            min_db = self.br.root_min_dual;
        }
        min_db
    }
}

#[inline]
fn add_pruned_weight(acc: &mut f64, depth: u32) {
    let w = 2.0_f64.powi(-depth.min(60).cast_signed());
    *acc = (*acc + w).min(1.0);
}

pub(super) fn select_numerr_fallback_branch_var(
    int_vars: &[usize],
    lp: &LpProblem,
    node_bounds: (&[f64], &[f64]),
    pseudocosts: &Pseudocosts,
) -> Option<(usize, f64)> {
    let (node_lb, node_ub) = node_bounds;
    let mut best: Option<(bool, f64, usize, usize, f64)> = None;
    for &j in int_vars {
        let (lb, ub) = (node_lb[j], node_ub[j]);
        if !lb.is_finite() || !ub.is_finite() || lb + 0.5 >= ub {
            continue;
        }
        let lb_i = (lb - BOUND_TOL).ceil();
        let ub_i = (ub + BOUND_TOL).floor();
        if !lb_i.is_finite() || !ub_i.is_finite() || lb_i + 0.5 >= ub_i {
            continue;
        }
        let split = lb_i + ((ub_i - lb_i) * 0.5).floor();
        let split_up = split + 1.0;
        if !(split.is_finite()
            && split_up.is_finite()
            && split.fract() == 0.0
            && (split_up - split).to_bits() == 1.0_f64.to_bits()
            && split >= lb_i
            && split_up <= ub_i
            && split < ub_i
            && split_up > lb_i)
        {
            continue;
        }
        let is_binary = (ub_i - lb_i) <= 1.5;
        let pscore = pseudocosts.product_score(j, 0.5);
        let degree = lp
            .col_starts
            .get(j + 1)
            .zip(lp.col_starts.get(j))
            .map_or(0, |(&end, &start)| end.saturating_sub(start));
        let better = best.is_none_or(|(b_bin, b_ps, b_deg, b_j, _)| {
            is_binary
                .cmp(&b_bin)
                .then_with(|| pscore.total_cmp(&b_ps))
                .then_with(|| degree.cmp(&b_deg))
                .then_with(|| b_j.cmp(&j))
                == std::cmp::Ordering::Greater
        });
        if better {
            best = Some((is_binary, pscore, degree, j, split));
        }
    }
    best.map(|(_, _, _, j, split)| (j, split))
}

/// Processed nodes without strict dual improvement before flat-dual plunging unlocks.
pub(super) const FLAT_DUAL_STAGNANT_NODES: u64 = 32;
/// Deeper plunge depth temporarily allowed during flat-dual plunge windows.
pub(super) const FLAT_DUAL_PLUNGE_DEPTH: u32 = 8;
/// Cycle length (in processed nodes) for flat-dual plunging vs best-bound scanning.
pub(super) const FLAT_DUAL_PLUNGE_CYCLE: u64 = 16;
/// Number of nodes per cycle devoted to deeper plunging when dual bound is flat.
pub(super) const FLAT_DUAL_PLUNGE_WINDOW: u64 = 8;

/// Tracks how many processed nodes have elapsed since the certified global dual bound
/// strictly improved (within `1e-6 * (1 + |db|)`).
#[derive(Debug, Clone)]
pub(super) struct DualStagnationTracker {
    best_dual: f64,
    last_improve_nodes: u64,
}

impl DualStagnationTracker {
    #[inline]
    pub(super) const fn new(initial_dual: f64, nodes_processed: u64) -> Self {
        Self {
            best_dual: initial_dual,
            last_improve_nodes: nodes_processed,
        }
    }

    #[inline]
    pub(super) fn observe(&mut self, cur_dual: f64, nodes_processed: u64) {
        if !cur_dual.is_finite() {
            return;
        }
        if !self.best_dual.is_finite() {
            self.best_dual = cur_dual;
            self.last_improve_nodes = nodes_processed;
            return;
        }
        let tol = 1e-6 * (1.0 + self.best_dual.abs());
        if cur_dual > self.best_dual + tol {
            self.best_dual = cur_dual;
            self.last_improve_nodes = nodes_processed;
        }
    }

    #[inline]
    pub(super) const fn stagnant_nodes(&self, nodes_processed: u64) -> u64 {
        nodes_processed.saturating_sub(self.last_improve_nodes)
    }
}

/// Deterministic adaptive node-selection regime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NodeSelectionMode {
    /// No feasible solution yet: deeper best-estimate plunging with periodic best-bound every 16 nodes.
    FeasibilitySeeking,
    /// Incumbent exists with relative gap > 5%: balanced hybrid plunging + best-bound.
    HybridBalanced,
    /// Incumbent exists with 2% < relative gap <= 5%: short plunges with strong best-bound bias.
    ProofClosing,
    /// Incumbent exists with relative gap <= 2%: best-bound with short frontier plunging to reuse LU factors.
    PureBestBound,
}

/// Deterministic relative gap `max(0, inc - dual) / max(|inc|, |dual|, 1)` in minimization space.
#[inline]
pub(super) fn relative_gap(inc_min: f64, dual_min: f64) -> f64 {
    if !inc_min.is_finite() || !dual_min.is_finite() {
        return f64::INFINITY;
    }
    let diff = (inc_min - dual_min).max(0.0);
    let denom = inc_min.abs().max(dual_min.abs()).max(1.0);
    diff / denom
}

/// Selects the deterministic node-selection regime from current incumbent and global dual bound.
#[inline]
pub(super) fn select_node_mode(inc_min_obj: Option<f64>, cur_dual: f64) -> NodeSelectionMode {
    let Some(inc) = inc_min_obj else {
        return NodeSelectionMode::FeasibilitySeeking;
    };
    let gap = relative_gap(inc, cur_dual);
    if gap <= 0.02 {
        NodeSelectionMode::PureBestBound
    } else if gap <= 0.05 {
        NodeSelectionMode::ProofClosing
    } else {
        NodeSelectionMode::HybridBalanced
    }
}

/// Maximum consecutive plunge steps allowed under `mode` when dual bound is moving.
#[inline]
pub(super) const fn max_plunge_depth_for_mode(mode: NodeSelectionMode) -> u32 {
    match mode {
        NodeSelectionMode::FeasibilitySeeking => MAX_PLUNGE_DEPTH + 4,
        NodeSelectionMode::HybridBalanced => MAX_PLUNGE_DEPTH,
        NodeSelectionMode::ProofClosing => 3,
        NodeSelectionMode::PureBestBound => 2,
    }
}

/// Returns `true` when the serial loop should interrupt plunging and pop the global best-bound node.
#[inline]
pub(super) const fn should_force_best_bound(mode: NodeSelectionMode, nodes_processed: u64) -> bool {
    match mode {
        NodeSelectionMode::PureBestBound => nodes_processed.is_multiple_of(3),
        NodeSelectionMode::ProofClosing => nodes_processed.is_multiple_of(8),
        NodeSelectionMode::FeasibilitySeeking => nodes_processed.is_multiple_of(16),
        NodeSelectionMode::HybridBalanced => nodes_processed.is_multiple_of(32),
    }
}

/// Returns `true` when flat-dual plunging is temporarily unlocked because the dual bound
/// has not strictly improved for `>= 32` processed nodes in `PureBestBound`/`ProofClosing`
/// while an open primal-dual gap remains.
#[inline]
pub(super) fn is_flat_dual_plunge_window(
    mode: NodeSelectionMode,
    inc_min_obj: Option<f64>,
    cur_dual: f64,
    stagnant_nodes: u64,
    nodes_processed: u64,
) -> bool {
    matches!(
        mode,
        NodeSelectionMode::PureBestBound | NodeSelectionMode::ProofClosing
    ) && stagnant_nodes >= FLAT_DUAL_STAGNANT_NODES
        && inc_min_obj
            .is_some_and(|inc| !gap_closed(inc, cur_dual) && relative_gap(inc, cur_dual) > 0.0)
        && (nodes_processed % FLAT_DUAL_PLUNGE_CYCLE) < FLAT_DUAL_PLUNGE_WINDOW
}

/// Effective plunge depth cap, relaxing to `FLAT_DUAL_PLUNGE_DEPTH` (8) during flat-dual
/// plunge windows so search can reach optimal integral leaves when the dual bound is flat.
#[inline]
pub(super) fn effective_plunge_depth(
    mode: NodeSelectionMode,
    inc_min_obj: Option<f64>,
    cur_dual: f64,
    stagnant_nodes: u64,
    nodes_processed: u64,
) -> u32 {
    if is_flat_dual_plunge_window(mode, inc_min_obj, cur_dual, stagnant_nodes, nodes_processed) {
        FLAT_DUAL_PLUNGE_DEPTH
    } else {
        max_plunge_depth_for_mode(mode)
    }
}

/// Stagnation-aware best-bound interruption policy: during a flat-dual plunge window,
/// forces best-bound only at the start of the cycle so the 8-step dive is not cut short.
#[inline]
pub(super) fn should_force_best_bound_adaptive(
    mode: NodeSelectionMode,
    inc_min_obj: Option<f64>,
    cur_dual: f64,
    stagnant_nodes: u64,
    nodes_processed: u64,
) -> bool {
    if is_flat_dual_plunge_window(mode, inc_min_obj, cur_dual, stagnant_nodes, nodes_processed) {
        nodes_processed.is_multiple_of(FLAT_DUAL_PLUNGE_CYCLE)
    } else {
        should_force_best_bound(mode, nodes_processed)
    }
}

/// Pops the next serial B&B node according to the active adaptive [`NodeSelectionMode`].
pub(super) fn pop_adaptive_serial_node(st: &mut TreeState<'_, '_>) -> Option<SearchNode> {
    let cur_dual = st.current_dual_bound(None).max(st.br.root_min_dual);
    let mode = select_node_mode(st.inc.min_obj(), cur_dual);
    let stagnant = st
        .br
        .dual_stagnation
        .stagnant_nodes(st.ctrl.nodes_processed);
    if should_force_best_bound_adaptive(
        mode,
        st.inc.min_obj(),
        cur_dual,
        stagnant,
        st.ctrl.nodes_processed,
    ) && !st.ctrl.open_nodes.is_empty()
    {
        if let Some(p_node) = st.exec.plunge_mut().active_node.take() {
            st.push_open_node(p_node);
        }
        st.exec.plunge_mut().steps = 0;
        return st.ctrl.open_nodes.pop();
    }
    if let Some(p_node) = st.exec.plunge_mut().active_node.take() {
        return Some(p_node);
    }
    st.exec.plunge_mut().steps = 0;
    st.ctrl.open_nodes.pop()
}

/// Returns `true` if `child_dual` stays close enough to the global best open bound
/// to justify short plunging under `PureBestBound` without drifting from the proof frontier.
#[inline]
pub(super) fn within_best_bound_frontier(
    child_dual: f64,
    best_open_dual: Option<f64>,
    inc_min_obj: Option<f64>,
) -> bool {
    let Some(best_open) = best_open_dual else {
        return true;
    };
    let gap_margin = inc_min_obj.map_or(0.0, |inc| 0.05 * (inc - best_open).max(0.0));
    let tol = gap_margin.max(1e-6 * (1.0 + best_open.abs()));
    child_dual <= best_open + tol
}

/// Pushes a single preferred child either into `active_plunge` or `open_nodes` per [`NodeSelectionMode`].
pub(super) fn push_adaptive_single_child(st: &mut TreeState<'_, '_>, child: SearchNode) {
    let cur_dual = st
        .current_dual_bound(Some(child.dual_bound))
        .max(st.br.root_min_dual);
    let mode = select_node_mode(st.inc.min_obj(), cur_dual);
    let stagnant = st
        .br
        .dual_stagnation
        .stagnant_nodes(st.ctrl.nodes_processed);
    let cap = effective_plunge_depth(
        mode,
        st.inc.min_obj(),
        cur_dual,
        stagnant,
        st.ctrl.nodes_processed,
    );
    let flat_plunge = cap > max_plunge_depth_for_mode(mode);
    let frontier_ok = flat_plunge
        || mode != NodeSelectionMode::PureBestBound
        || within_best_bound_frontier(
            child.dual_bound,
            st.ctrl.open_nodes.peek().map(|n| n.dual_bound),
            st.inc.min_obj(),
        );
    if st.exec.plunge().steps < cap && frontier_ok {
        let p = st.exec.plunge_mut();
        p.active_node = Some(child);
        p.steps += 1;
    } else {
        st.push_open_node(child);
        st.exec.plunge_mut().steps = 0;
    }
    st.record_open_nodes();
}

pub(super) use crate::search::types::BoundChain;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_dual_plunging_relaxes_only_when_dual_bound_is_stagnant() {
        let mut tracker = DualStagnationTracker::new(99.0, 1);
        // Moving dual strictly above tolerance 1e-6 * (1 + 99) = 1e-4 resets stagnation counter.
        tracker.observe(99.0 + 1e-3, 20);
        assert_eq!(tracker.stagnant_nodes(20), 0);
        assert_eq!(tracker.stagnant_nodes(51), 31);
        assert_eq!(
            effective_plunge_depth(
                NodeSelectionMode::PureBestBound,
                Some(100.0),
                99.001,
                tracker.stagnant_nodes(51),
                32,
            ),
            2,
            "stagnant < 32 nodes must keep PureBestBound plunge depth = 2"
        );

        // Flat dual for >= 32 nodes while gap > 0 unlocks depth 8 during plunge window.
        tracker.observe(99.001, 52);
        assert_eq!(tracker.stagnant_nodes(52), 32);
        assert_eq!(
            effective_plunge_depth(
                NodeSelectionMode::PureBestBound,
                Some(100.0),
                99.001,
                tracker.stagnant_nodes(52),
                33,
            ),
            FLAT_DUAL_PLUNGE_DEPTH,
            "stagnant >= 32 nodes in plunge window must relax depth to 8"
        );
        assert!(
            !should_force_best_bound_adaptive(
                NodeSelectionMode::PureBestBound,
                Some(100.0),
                99.001,
                tracker.stagnant_nodes(52),
                33,
            ),
            "must not interrupt plunge every 3 nodes during flat-dual plunge window"
        );
        assert!(
            should_force_best_bound_adaptive(
                NodeSelectionMode::PureBestBound,
                Some(100.0),
                99.001,
                tracker.stagnant_nodes(52),
                32,
            ),
            "cycle boundary starts plunge from best-bound node"
        );
        // Outside the 8-node plunge window (nodes 8..16 mod 16), reverts to best-bound depth 2.
        assert_eq!(
            effective_plunge_depth(
                NodeSelectionMode::PureBestBound,
                Some(100.0),
                99.001,
                tracker.stagnant_nodes(52),
                40,
            ),
            2
        );
        // ProofClosing also unlocks depth 8 when dual is stagnant.
        assert_eq!(
            effective_plunge_depth(NodeSelectionMode::ProofClosing, Some(100.0), 96.0, 32, 33,),
            FLAT_DUAL_PLUNGE_DEPTH
        );
        // Closed gap does NOT unlock plunging.
        assert_eq!(
            effective_plunge_depth(NodeSelectionMode::PureBestBound, Some(100.0), 100.0, 64, 33,),
            2
        );
        // Once dual improves strictly, stagnation resets immediately.
        tracker.observe(99.1, 60);
        assert_eq!(tracker.stagnant_nodes(60), 0);
        assert_eq!(
            effective_plunge_depth(
                NodeSelectionMode::PureBestBound,
                Some(100.0),
                99.1,
                tracker.stagnant_nodes(60),
                33,
            ),
            2
        );
    }

    fn bc(col: u32, is_lower: bool, bound: f64) -> BoundChange {
        BoundChange {
            bound,
            col,
            is_lower,
            from_rc_fix: false,
        }
    }

    fn rc_bc(col: u32, is_lower: bool, bound: f64) -> BoundChange {
        BoundChange {
            bound,
            col,
            is_lower,
            from_rc_fix: true,
        }
    }

    #[test]
    fn bound_chain_preserves_root_to_leaf_order_and_rc_flag() {
        let root = BoundChain::empty();
        assert!(!root.has_rc_fix());
        let p = root.extend_with(vec![bc(1, true, 1.0), rc_bc(2, false, 0.0)]);
        assert!(p.has_rc_fix());
        let left = p.push_one(bc(3, false, 4.0));
        let right = p.push_one(bc(3, true, 5.0));

        let mut buf = Vec::new();
        left.materialize_into(&mut buf);
        assert_eq!(buf.len(), 3);
        assert_eq!(buf[0].col, 1);
        assert_eq!(buf[1].col, 2);
        assert_eq!(buf[2].col, 3);
        assert_eq!(buf[2].bound, 4.0);

        right.materialize_into(&mut buf);
        assert_eq!(buf.len(), 3);
        assert_eq!(buf[2].bound, 5.0);
    }

    #[test]
    fn bound_chain_drops_deep_chain_without_stack_overflow() {
        let mut chain = BoundChain::empty();
        for i in 0..50_000u32 {
            chain = chain.push_one(bc(i, true, 1.0));
        }
        drop(chain);
    }

    #[test]
    fn bound_change_is_16_bytes() {
        assert_eq!(std::mem::size_of::<BoundChange>(), 16);
    }

    #[test]
    fn materialize_suffix_since_handles_zero_one_multi_and_mismatch() {
        let root = BoundChain::empty();
        let p = root.extend_with(vec![bc(0, true, 1.0), bc(1, false, 0.0)]);
        let c1 = p.push_one(bc(2, false, 3.0));
        let c2 = c1.extend_with(vec![bc(3, false, 0.0), bc(4, false, 0.0)]);
        let sibling = root.extend_with(vec![bc(0, true, 1.0), bc(1, false, 0.0)]);

        let mut buf = Vec::new();
        assert_eq!(p.len(), 2);
        assert_eq!(c1.len(), 3);
        assert_eq!(c2.len(), 5);

        assert!(p.materialize_suffix_since(&p, &mut buf));
        assert!(buf.is_empty());

        assert!(c1.materialize_suffix_since(&p, &mut buf));
        assert_eq!(buf.len(), 1);
        assert_eq!(buf[0].col, 2);

        assert!(c2.materialize_suffix_since(&p, &mut buf));
        assert_eq!(buf.len(), 3);
        assert_eq!(buf[0].col, 2);
        assert_eq!(buf[1].col, 3);
        assert_eq!(buf[2].col, 4);

        assert!(c1.materialize_suffix_since(&root, &mut buf));
        assert_eq!(buf.len(), 3);
        assert_eq!(buf[0].col, 0);
        assert_eq!(buf[2].col, 2);

        assert!(!c1.materialize_suffix_since(&sibling, &mut buf));
        assert!(buf.is_empty());
        assert!(!p.materialize_suffix_since(&c1, &mut buf));
        assert!(buf.is_empty());
    }
}
