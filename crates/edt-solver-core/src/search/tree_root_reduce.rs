use crate::cuts::{RootCutCache, ShadowCutPool};
use crate::index::NodeId;
use crate::paranoia::DebugSolution;
use crate::presolve::{PresolveMap, PresolveOutput, PresolveStatus, presolve_mip_with_options};
use crate::problem::{MipProblem, VarType};
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::search::leaf::paranoia_assert_node_not_pruned;
use crate::search::restart::can_safely_restart;
use crate::search::root::{RootEnv, RootState};
use crate::search::root_dual_archive::{RootDualArchive, apply_archived_root_rc_to_bounds};
use crate::search::root_reduction::{
    RootFixCounts, count_unfixed_all, count_unfixed_int, is_var_fixed, root_represolve_work_cap,
    should_accept_represolve, should_trigger_root_restart,
};
use crate::search::submip_fix_adapt::FixRateAdapter;
use crate::search::telemetry::SearchMetrics;
use crate::search::types::{IncumbentTracker, detect_exact_obj_lattice, to_min_obj};
use crate::search::{BOUND_TOL, MAX_ROOT_RESTARTS, TreeEnv, TreeState};
use crate::toggles::Component;
use crate::trace_log::TraceLog;

const EARLY_TREE_REDUCE_MAX_NODES: u64 = 400;

pub(super) struct TreeRootReductionState {
    pub(super) dual_archive: RootDualArchive,
    pub(super) model_generation: u64,
    pub(super) restarts_done: u32,
    pub(super) work_used: u64,
    pub(super) work_cap: Option<u64>,
    pub(super) root_lp_work: u64,
    pub(super) initial_unfixed_vars: usize,
    pub(super) initial_unfixed_ints: usize,
    pub(super) last_rc_inc: Option<f64>,
}

impl TreeRootReductionState {
    pub(super) fn from_ready(
        ready: &mut crate::search::root::RootReady,
        root_lb: &[f64],
        root_ub: &[f64],
    ) -> Self {
        Self {
            dual_archive: std::mem::take(&mut ready.dual_archive),
            model_generation: ready.model_generation,
            restarts_done: ready.root_restarts_done,
            work_used: ready.root_reduction_work_used,
            work_cap: ready.root_reduction_work_cap,
            root_lp_work: ready.root_lp_work,
            initial_unfixed_vars: count_unfixed_all(root_lb, root_ub),
            initial_unfixed_ints: count_unfixed_int(&ready.int_vars, root_lb, root_ub),
            last_rc_inc: ready.inc.min_obj(),
        }
    }
}

pub(super) struct RootResumeState {
    pub(super) reduced: MipProblem,
    pub(super) map: PresolveMap,
    pub(super) init_conflicts: Vec<(usize, bool, usize, bool)>,
    pub(super) inc: IncumbentTracker,
    pub(super) metrics: SearchMetrics,
    pub(super) root_min_dual: f64,
    pub(super) debug_sol: Option<DebugSolution>,
    pub(super) shadow: Option<ShadowCutPool>,
    pub(super) model_generation: u64,
    pub(super) rins_fix_adapter: FixRateAdapter,
    pub(super) restart_idx: u32,
    pub(super) work_used: u64,
    pub(super) work_cap: Option<u64>,
    pub(super) carried_nodes: u64,
}

impl RootResumeState {
    pub(super) fn into_root_state<'a, 'b>(
        self,
        env: &RootEnv<'_>,
        trace: &'a mut TraceLog<'b>,
    ) -> RootState<'a, 'b> {
        let reduced_obj_lattice = env
            .config
            .toggles
            .is_enabled(Component::Lattice)
            .then(|| detect_exact_obj_lattice(&self.reduced))
            .flatten();
        let mut inc = self.inc;
        inc.set_min_obj_offset(to_min_obj(
            env.orig_problem.obj_sense,
            self.reduced.obj_offset,
        ));
        let mut cut_cache = RootCutCache::default();
        cut_cache.ensure_generation(self.model_generation, 0);
        let mut dual_archive =
            RootDualArchive::new(env.config.toggles.is_enabled(Component::MultiDualRc));
        dual_archive.ensure_generation(self.model_generation, self.reduced.num_vars());
        RootState {
            reduced: self.reduced,
            map: self.map,
            init_conflicts: self.init_conflicts,
            inc,
            metrics: self.metrics,
            trace,
            root_min_dual: self.root_min_dual,
            reduced_obj_lattice,
            certified_root_min_dual: None,
            best_root_cut_obj: f64::NEG_INFINITY,
            debug_sol: self.debug_sol,
            root_rc_fixed_any: true,
            shadow: self.shadow,
            model_generation: self.model_generation,
            cut_cache,
            dual_archive,
            conflict_graph: None,
            rins_fix_adapter: self.rins_fix_adapter,
            block_proj_cert: None,
            root_reduction_work_used: self.work_used,
            root_reduction_work_cap: self.work_cap,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ArchivedRcOutcome {
    Continue,
    Fathomed,
}

pub(super) fn apply_tree_archived_rc_fixing(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
) -> ArchivedRcOutcome {
    let Some(inc_min) = st.inc.min_obj() else {
        return ArchivedRcOutcome::Continue;
    };
    if st
        .root_red
        .last_rc_inc
        .is_some_and(|prev| inc_min >= prev - 1e-9)
    {
        return ArchivedRcOutcome::Continue;
    }
    st.root_red.last_rc_inc = Some(inc_min);
    let dbg_better = env.debug_sol.filter(|dbg| {
        st.inc
            .debug_sol_is_strictly_better(dbg.min_obj(env.orig_problem))
    });
    let old_lb = st.root_lb.clone();
    let old_ub = st.root_ub.clone();
    let Ok(fixed) = apply_archived_root_rc_to_bounds(
        &st.root_red.dual_archive,
        (st.root_red.model_generation, &st.map),
        (inc_min, st.inc.min_obj_offset()),
        &mut st.root_lb,
        &mut st.root_ub,
        dbg_better,
    ) else {
        fathom_tree_from_root_rc(st);
        return ArchivedRcOutcome::Fathomed;
    };
    if fixed == 0 {
        return ArchivedRcOutcome::Continue;
    }
    st.metrics.telemetry.search.root_rc_fixings += fixed as u64;
    st.metrics.telemetry.search.root_rc_multi_dual_fixings += fixed as u64;
    st.invalidate_plunge_cache();
    let prop_ok = st.fbbt.propagate_all_with_conflicts(
        &st.reduced,
        &st.lp_epoch.lp,
        &mut st.root_lb,
        &mut st.root_ub,
        &mut st.conflicts,
    );
    if !prop_ok {
        paranoia_assert_node_not_pruned(dbg_better.is_some(), "tree_archived_rc_fbbt_pruned");
        fathom_tree_from_root_rc(st);
        return ArchivedRcOutcome::Fathomed;
    }
    st.mark_root_cutoff_tightened();
    st.refresh_obj_prop_baseline();
    notify_root_rc_fixes(st, &old_lb, &old_ub);
    ArchivedRcOutcome::Continue
}

fn notify_root_rc_fixes(st: &mut TreeState<'_, '_>, old_lb: &[f64], old_ub: &[f64]) {
    for j in 0..st.root_lb.len() {
        if (st.root_lb[j] - old_lb[j]).abs() > BOUND_TOL
            || (st.root_ub[j] - old_ub[j]).abs() > BOUND_TOL
        {
            st.conflicts.notify_root_fix(j, &st.root_lb, &st.root_ub);
            if !is_var_fixed(old_lb[j], old_ub[j])
                && is_var_fixed(st.root_lb[j], st.root_ub[j])
                && matches!(
                    st.reduced.vars[j].var_type,
                    VarType::Binary | VarType::Integer
                )
            {
                st.global_unit_fixings += 1;
            }
        }
    }
}

fn fathom_tree_from_root_rc(st: &mut TreeState<'_, '_>) {
    let rem = st.total_open_nodes() as u64 + st.unresolved_nodes.len() as u64;
    st.metrics
        .telemetry
        .search
        .record_bound_prune(crate::stats::BoundPruneSite::Other, rem.max(1));
    st.metrics.telemetry.search.unresolved_nodes_fathomed += st.unresolved_nodes.len() as u64;
    st.clear_all_open_nodes();
    st.unresolved_nodes.clear();
    st.pruned_tree_weight = 1.0;
    st.obj_prop.root_proven_optimal = true;
}

pub(super) enum EarlyTreeReduction {
    Proceed,
    TreeFathomed,
    Restart(Box<RootResumeState>),
}

fn early_tree_counts(st: &TreeState<'_, '_>) -> RootFixCounts {
    RootFixCounts {
        initial_unfixed_vars: st.root_red.initial_unfixed_vars,
        initial_unfixed_ints: st.root_red.initial_unfixed_ints,
        all_fixed: st
            .root_red
            .initial_unfixed_vars
            .saturating_sub(count_unfixed_all(&st.root_lb, &st.root_ub)),
        int_fixed: st
            .root_red
            .initial_unfixed_ints
            .saturating_sub(count_unfixed_int(&st.int_vars, &st.root_lb, &st.root_ub)),
        bounds_tightened: 0,
    }
}

pub(super) fn try_early_tree_root_reduction(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
) -> EarlyTreeReduction {
    let over_cap = st
        .root_red
        .work_cap
        .is_some_and(|cap| st.root_red.work_used >= cap);
    if !env.config.allow_submip
        || st.replay.is_some()
        || st.nodes_processed > EARLY_TREE_REDUCE_MAX_NODES
        || st.root_red.restarts_done >= MAX_ROOT_RESTARTS
        || over_cap
        || !can_safely_restart(st)
        || st.inc.primal_bound().is_none()
        || env.budget.is_stopped()
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        return EarlyTreeReduction::Proceed;
    }
    if !should_trigger_root_restart(
        early_tree_counts(st),
        st.root_red.restarts_done,
        st.root_red.root_lp_work,
    ) {
        return EarlyTreeReduction::Proceed;
    }

    let rp_mark = ProfileMark::start();
    let work_before = crate::work::current();
    let mut tightened = st.reduced.clone();
    for j in 0..tightened.num_vars() {
        tightened.vars[j].lb = st.root_lb[j];
        tightened.vars[j].ub = st.root_ub[j];
    }
    let sub_dbg = env
        .debug_sol
        .filter(|d| {
            st.inc
                .debug_sol_is_strictly_better(d.min_obj(env.orig_problem))
        })
        .map(|d| d.project(&st.map.reduced_to_orig));
    let mut re_toggles = env.config.toggles.clone();
    re_toggles.disable(Component::BlockProjection);
    re_toggles.disable(Component::AssignmentPricing);
    let repre_work_cap =
        root_represolve_work_cap(st.root_red.root_lp_work, st.lp_epoch.lp.row_vals.len());
    let repre_budget = env
        .budget
        .sub_budget_with_work(f64::INFINITY, repre_work_cap);
    let re_pre = presolve_mip_with_options(&tightened, sub_dbg.as_ref(), repre_budget, &re_toggles);
    let work_used = st
        .root_red
        .work_used
        .saturating_add(crate::work::current().saturating_sub(work_before));
    st.root_red.work_used = work_used;
    st.metrics
        .profiler
        .record(ProfileComponent::RootRestartPresolve, rp_mark);
    build_early_tree_outcome(env, st, re_pre, work_used)
}

fn build_early_tree_outcome(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    re_pre: PresolveOutput,
    work_used: u64,
) -> EarlyTreeReduction {
    match re_pre.status {
        PresolveStatus::Infeasible => {
            fathom_tree_from_root_rc(st);
            EarlyTreeReduction::TreeFathomed
        }
        PresolveStatus::Solved => {
            if let Some(sub_sol) = re_pre.fixed_solution {
                let orig_vals = st.map.unmap_solution(&sub_sol);
                st.inc.try_accept(
                    env.orig_problem,
                    orig_vals,
                    NodeId(0),
                    "tree_root_restart:presolve_fixed",
                    env.budget,
                    st.trace,
                );
            }
            fathom_tree_from_root_rc(st);
            EarlyTreeReduction::TreeFathomed
        }
        PresolveStatus::Reduced => {
            let (old_v, new_v) = (st.reduced.num_vars(), re_pre.reduced.num_vars());
            let (old_r, new_r) = (st.reduced.num_rows(), re_pre.reduced.num_rows());
            if !should_accept_represolve(old_v, new_v, old_r, new_r, false) {
                st.root_red.initial_unfixed_vars = count_unfixed_all(&st.root_lb, &st.root_ub);
                st.root_red.initial_unfixed_ints =
                    count_unfixed_int(&st.int_vars, &st.root_lb, &st.root_ub);
                return EarlyTreeReduction::Proceed;
            }
            let new_map = st.map.compose(&re_pre.map);
            let next_dbg = remap_early_tree_debug_sol(env.debug_sol, &st.map, &new_map, &re_pre);
            let cur_dual = st.current_dual_bound(None);
            let valid_dual = st.inc.min_obj().map_or(cur_dual, |bm| cur_dual.min(bm));
            let next_dual = if valid_dual.is_finite() {
                st.root_min_dual.max(valid_dual)
            } else {
                st.root_min_dual
            };
            st.metrics
                .telemetry
                .lp
                .merge(&st.lp_solver.take_telemetry());
            st.metrics.telemetry.search.root_restarts += 1;
            st.metrics.telemetry.search.root_restart_cols_removed += (old_v - new_v) as u64;
            EarlyTreeReduction::Restart(Box::new(RootResumeState {
                reduced: re_pre.reduced,
                map: new_map,
                init_conflicts: re_pre.binary_conflicts,
                inc: std::mem::take(&mut st.inc),
                metrics: st.metrics.clone(),
                root_min_dual: next_dual,
                debug_sol: next_dbg,
                shadow: st.shadow.take(),
                model_generation: st.root_red.model_generation.wrapping_add(1),
                rins_fix_adapter: st.heur.rins_fix_adapter,
                restart_idx: st.root_red.restarts_done + 1,
                work_used,
                work_cap: st.root_red.work_cap,
                carried_nodes: st.nodes_processed,
            }))
        }
    }
}

fn remap_early_tree_debug_sol(
    orig_dbg: Option<&DebugSolution>,
    old_map: &PresolveMap,
    new_map: &PresolveMap,
    re_pre: &PresolveOutput,
) -> Option<DebugSolution> {
    let mut cur_dbg = orig_dbg.cloned()?;
    let re_dbg = re_pre.debug_sol.as_ref()?;
    for &mid_j in &re_pre.map.reduced_to_orig {
        let orig_j = old_map.reduced_to_orig[mid_j];
        if let Some(&v) = re_dbg.values.get(mid_j)
            && let Some(slot) = cur_dbg.values.get_mut(orig_j)
        {
            *slot = v;
        }
    }
    let x_red: Vec<f64> = new_map
        .reduced_to_orig
        .iter()
        .map(|&orig_j| cur_dbg.values.get(orig_j).copied().unwrap_or(0.0))
        .collect();
    cur_dbg.set_orig_values(new_map.unmap_solution(&x_red));
    Some(cur_dbg)
}
