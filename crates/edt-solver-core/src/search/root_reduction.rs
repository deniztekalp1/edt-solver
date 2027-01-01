use crate::cuts::RootCutCache;
use crate::index::ColIdx;
use crate::index::NodeId;
use crate::lp::LpProblem;
use crate::lp::{DualSimplexSolver, LpConfig, LpStatus, ProbeParentSnapshot};
use crate::paranoia::DebugSolution;
use crate::presolve::{PresolveMap, PresolveOutput};
use crate::presolve::{PresolveStatus, presolve_mip_with_options};
use crate::problem::{MipProblem, VarType};
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::search::fbbt::FbbtWork;
use crate::search::leaf::paranoia_assert_node_not_pruned;
use crate::search::restart::can_safely_restart;
use crate::search::root::{RootEnv, RootIterData, RootState, paranoia_check_root_state};
use crate::search::root_dual_archive::{RootDualArchive, apply_archived_root_rc_to_bounds};
use crate::search::root_lp::finish_root_infeasible;
use crate::search::root_rc::{RestartAction, apply_root_restart_model};
use crate::search::submip::FixRateAdapter;
use crate::search::symmetry::{SymmetryData, detect_and_apply_root_symmetry};
use crate::search::symmetry_orbitope::try_root_symmetry_represolve;
use crate::search::telemetry::SearchMetrics;
use crate::search::types::{IncumbentTracker, detect_exact_obj_lattice};
use crate::search::types::{SearchOutput, round_min_dual, to_min_obj};
use crate::search::{BOUND_TOL, MAX_ROOT_RESTARTS};
use crate::search::{TreeEnv, TreeState};
use crate::stats::TraceEvent;
use crate::toggles::Component;
use crate::trace_log::TraceLog;
use crate::types::PrimalBound;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct RootFixCounts {
    pub(super) initial_unfixed_vars: usize,
    pub(super) initial_unfixed_ints: usize,
    pub(super) all_fixed: usize,
    pub(super) int_fixed: usize,
    pub(super) bounds_tightened: usize,
}

#[derive(Clone, Copy)]
struct RestartThreshold {
    min_vars: usize,
    all_denom: usize,
    min_ints: usize,
    int_denom: usize,
}

const EXPENSIVE_ROOT_LP_WORK: u64 = 100_000_000;

const INITIAL_RESTART_THRESHOLD: RestartThreshold = RestartThreshold {
    min_vars: 16,
    all_denom: 10,
    min_ints: 32,
    int_denom: 8,
};

const SUBSEQUENT_RESTART_THRESHOLD: RestartThreshold = RestartThreshold {
    min_vars: 32,
    all_denom: 10,
    min_ints: 32,
    int_denom: 10,
};

#[inline]
pub(super) fn is_var_fixed(lb: f64, ub: f64) -> bool {
    lb.is_finite() && ub.is_finite() && (ub - lb).abs() <= BOUND_TOL
}

pub(super) fn count_unfixed_all(lb: &[f64], ub: &[f64]) -> usize {
    lb.iter()
        .zip(ub.iter())
        .filter(|&(&l, &u)| !is_var_fixed(l, u))
        .count()
}

pub(super) fn count_unfixed_int(int_vars: &[usize], lb: &[f64], ub: &[f64]) -> usize {
    int_vars
        .iter()
        .filter(|&&j| !is_var_fixed(lb[j], ub[j]))
        .count()
}

pub(super) fn count_tightened_bounds(
    old_lb: &[f64],
    old_ub: &[f64],
    new_lb: &[f64],
    new_ub: &[f64],
) -> usize {
    (0..old_lb.len())
        .filter(|&j| {
            (new_lb[j] - old_lb[j]).abs() > BOUND_TOL || (new_ub[j] - old_ub[j]).abs() > BOUND_TOL
        })
        .count()
}

#[must_use]
const fn has_substantial_initial_tightening(
    counts: RootFixCounts,
    restart_idx: u32,
    root_lp_work: u64,
) -> bool {
    restart_idx == 0
        && root_lp_work < EXPENSIVE_ROOT_LP_WORK
        && counts.bounds_tightened >= 64
        && counts.bounds_tightened.saturating_mul(10) >= counts.initial_unfixed_vars
}

#[must_use]
pub(super) const fn should_trigger_root_restart(
    counts: RootFixCounts,
    restart_idx: u32,
    root_lp_work: u64,
) -> bool {
    if counts.initial_unfixed_vars == 0 {
        return false;
    }
    if root_lp_work >= EXPENSIVE_ROOT_LP_WORK {
        return counts.all_fixed >= 32
            && counts.all_fixed.saturating_mul(20)
                >= counts.initial_unfixed_vars.saturating_mul(3);
    }
    let t = if restart_idx == 0 {
        INITIAL_RESTART_THRESHOLD
    } else {
        SUBSEQUENT_RESTART_THRESHOLD
    };
    let frac_all = counts.all_fixed >= t.min_vars
        && counts.all_fixed.saturating_mul(t.all_denom) >= counts.initial_unfixed_vars;
    let frac_int = counts.int_fixed >= t.min_ints
        && counts.initial_unfixed_ints > 0
        && counts.int_fixed.saturating_mul(t.int_denom) >= counts.initial_unfixed_ints;
    frac_all || frac_int || has_substantial_initial_tightening(counts, restart_idx, root_lp_work)
}

#[must_use]
pub(super) const fn should_accept_represolve(
    old_vars: usize,
    new_vars: usize,
    old_rows: usize,
    new_rows: usize,
    substantial_bound_tightening: bool,
) -> bool {
    if new_vars >= old_vars {
        return false;
    }
    let vars_removed = old_vars - new_vars;
    let rows_removed = old_rows.saturating_sub(new_rows);
    substantial_bound_tightening
        || vars_removed >= 16
        || vars_removed.saturating_mul(50) >= old_vars
        || (old_rows > 0 && rows_removed.saturating_mul(20) >= old_rows)
}

#[must_use]
pub(super) fn root_represolve_work_cap(root_lp_work: u64, nnz: usize) -> u64 {
    let lp_scaled = root_lp_work.saturating_mul(2);
    let nnz_scaled = (nnz as u64).saturating_mul(400);
    lp_scaled.max(nnz_scaled).clamp(8_000_000, 60_000_000)
}

#[must_use]
pub(super) fn root_reduction_total_work_cap(initial_root_lp_work: u64, initial_nnz: usize) -> u64 {
    let lp_scaled = initial_root_lp_work.saturating_mul(6);
    let nnz_scaled = (initial_nnz as u64).saturating_mul(1_200);
    lp_scaled.max(nnz_scaled).clamp(30_000_000, 240_000_000)
}

pub(super) fn run_root_symmetry_phase(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lp: &mut LpProblem,
    restart_idx: u32,
) -> Result<SymmetryData, Box<SearchOutput>> {
    if !env.config.toggles.is_enabled(Component::Symmetry) {
        return Ok(SymmetryData::default());
    }
    let n = st.reduced.num_vars();
    let sym_mark = ProfileMark::start();
    let cutoff_active = restart_idx > 0 || st.root_rc_fixed_any;
    let sym_dbg = st.debug_sol.as_ref().filter(|dbg| {
        !cutoff_active
            || st
                .inc
                .debug_sol_is_strictly_better(dbg.min_obj(env.orig_problem))
    });
    let sym_res =
        detect_and_apply_root_symmetry(&st.reduced, lp, &st.map, sym_dbg, &mut st.init_conflicts);
    st.metrics
        .profiler
        .record(ProfileComponent::SymmetryProp, sym_mark);
    let Ok((sym, sym_fixed)) = sym_res else {
        return Err(finish_root_infeasible(st, restart_idx));
    };
    if restart_idx == 0 && sym_fixed >= 16 && (sym_fixed * 10 >= n || sym_fixed >= 64) {
        try_root_symmetry_represolve(env, st, lp, sym)
    } else {
        Ok(sym)
    }
}

pub(super) fn record_post_cut_root_bound(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &RootIterData,
    restart_idx: u32,
) {
    let this_min_dual = round_min_dual(
        iter.root_sol.safe_dual_bound.map_or_else(
            || to_min_obj(env.orig_problem.obj_sense, iter.root_sol.obj_value) - 1e-6,
            |orig_db| orig_db.to_min(env.orig_problem.obj_sense).value(),
        ),
        env.obj_is_integral,
    );
    let valid_min_dual = match (restart_idx > 0, st.inc.min_obj()) {
        (true, Some(bm)) => this_min_dual.min(bm),
        _ => this_min_dual,
    };
    st.root_min_dual = st.root_min_dual.max(valid_min_dual);
    paranoia_check_root_state(env, st, &iter.lp, true, "root_after_cuts");

    let orig_dual = iter.lp.to_orig_obj(st.root_min_dual);
    if restart_idx == 0 {
        st.trace.push(TraceEvent::RootBound {
            dual_bound: orig_dual,
            elapsed_s: env.budget.elapsed_secs(),
            work_units: crate::work::current(),
        });
        st.trace.seed_dual_bound(st.root_min_dual);
    } else {
        st.trace
            .record_dual_bound(0, st.root_min_dual, orig_dual, env.budget.elapsed_secs());
    }
    st.record_certified_root_dual(env, iter.root_sol.safe_dual_bound, restart_idx > 0);
}

pub(super) fn record_root_bound_after_cuts(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lp: &LpProblem,
    restart_idx: u32,
    obj_value: f64,
) {
    if !obj_value.is_finite() {
        return;
    }
    if restart_idx == 0 {
        st.metrics.telemetry.search.root_bound_after_cuts = Some(obj_value);
        return;
    }
    let sense = env.orig_problem.obj_sense;
    let cand_min = match st.inc.min_obj() {
        Some(bm) => to_min_obj(sense, obj_value).min(bm),
        None => to_min_obj(sense, obj_value),
    };
    let prev_min = st
        .metrics
        .telemetry
        .search
        .root_bound_after_cuts
        .map_or(f64::NEG_INFINITY, |v| to_min_obj(sense, v));
    if cand_min > prev_min {
        st.metrics.telemetry.search.root_bound_after_cuts = Some(lp.to_orig_obj(cand_min));
    }
}

pub(super) fn try_root_restart(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lp: &LpProblem,
    counts: RootFixCounts,
    restart_meta: (u32, u64),
) -> RestartAction {
    let (restart_idx, root_lp_work) = restart_meta;
    let over_work_cap = st
        .root_reduction_work_cap
        .is_some_and(|cap| st.root_reduction_work_used >= cap);
    if !env.config.allows_submip()
        || restart_idx >= MAX_ROOT_RESTARTS
        || over_work_cap
        || !should_trigger_root_restart(counts, restart_idx, root_lp_work)
        || env.budget.is_stopped()
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
        || st.inc.primal_bound().is_none()
    {
        return RestartAction::Proceed;
    }
    if st.root_bound_fathoms() {
        return RestartAction::Finished(st.finish_root_bound_closed(lp, env.budget, false));
    }

    let rp_mark = ProfileMark::start();
    let work_before = crate::work::current();
    let mut tightened = st.reduced.clone();
    for j in 0..tightened.num_vars() {
        tightened.vars[j].lb = lp.col_lb[j];
        tightened.vars[j].ub = lp.col_ub[j];
    }
    let sub_dbg = st
        .debug_sol
        .as_ref()
        .filter(|d| {
            st.inc
                .debug_sol_is_strictly_better(d.min_obj(env.orig_problem))
        })
        .map(|d| d.project(&st.map.reduced_to_orig));
    let mut re_toggles = env.config.toggles.clone();
    re_toggles.disable(Component::BlockProjection);
    re_toggles.disable(Component::AssignmentPricing);
    let repre_work_cap = root_represolve_work_cap(root_lp_work, lp.row_vals.len());
    let repre_budget = env
        .budget
        .sub_budget_with_work(f64::INFINITY, repre_work_cap);
    let re_pre = presolve_mip_with_options(&tightened, sub_dbg.as_ref(), repre_budget, &re_toggles);
    st.root_reduction_work_used = st
        .root_reduction_work_used
        .saturating_add(crate::work::current().saturating_sub(work_before));
    st.metrics
        .profiler
        .record(ProfileComponent::RootRestartPresolve, rp_mark);
    match re_pre.status {
        PresolveStatus::Infeasible => {
            RestartAction::Finished(st.finish_root_bound_closed(lp, env.budget, true))
        }
        PresolveStatus::Solved => {
            if let Some(sub_sol) = re_pre.fixed_solution {
                let orig_vals = st.map.unmap_solution(&sub_sol);
                st.inc.try_accept(
                    env.orig_problem,
                    orig_vals,
                    NodeId(0),
                    "root_restart:presolve_fixed",
                    env.budget,
                    st.trace,
                );
            }
            RestartAction::Finished(st.finish_root_bound_closed(lp, env.budget, true))
        }
        PresolveStatus::Reduced => {
            let (old_vars, new_vars) = (st.reduced.num_vars(), re_pre.reduced.num_vars());
            let (old_rows, new_rows) = (st.reduced.num_rows(), re_pre.reduced.num_rows());
            let substantial_tightening =
                has_substantial_initial_tightening(counts, restart_idx, root_lp_work);
            if should_accept_represolve(
                old_vars,
                new_vars,
                old_rows,
                new_rows,
                substantial_tightening,
            ) {
                st.metrics.telemetry.search.root_restart_cols_removed +=
                    (old_vars - new_vars) as u64;
                apply_root_restart_model(env, st, re_pre);
                RestartAction::Restart
            } else {
                RestartAction::Proceed
            }
        }
    }
}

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
    if !env.config.allows_submip()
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

const MIN_PROBE_RC: f64 = 1e-6;
const ROOT_PROBE_MAX_REL_GAP: f64 = 0.15;
const ROOT_PROBE_AT_BOUND_RC_FRAC: f64 = 0.40;
const ROOT_PROBE_MAX_CANDS: usize = 256;
const ROOT_PROBE_MAX_ITERS: usize = 25;
const ROOT_PROBE_MAX_CONSEC_MISS: usize = 8;
const ROOT_PROBE_FBBT_BATCH: usize = 16;
const ROOT_PROBE_MIN_WORK: u64 = 200_000;
const ROOT_PROBE_MAX_WORK: u64 = 4_000_000;

#[derive(Clone, Copy)]
struct NearCutoffCand {
    col: usize,
    at_one: bool,
}

fn select_root_probe_candidates(
    reduced: &crate::problem::MipProblem,
    lp: &LpProblem,
    primal: &[f64],
    reduced_costs: &[f64],
    gap: f64,
) -> Vec<NearCutoffCand> {
    let n = lp
        .num_cols
        .min(reduced.num_vars())
        .min(primal.len())
        .min(reduced_costs.len());
    let min_rc = (gap * ROOT_PROBE_AT_BOUND_RC_FRAC).max(MIN_PROBE_RC);
    let mut at_bound: Vec<(f64, usize, bool)> = Vec::new();

    for j in 0..n {
        if !matches!(reduced.vars[j].var_type, VarType::Binary | VarType::Integer) {
            continue;
        }
        let (lb, ub) = (lp.col_lb[j], lp.col_ub[j]);
        if lb < -BOUND_TOL || lb > BOUND_TOL || ub < 1.0 - BOUND_TOL || ub > 1.0 + BOUND_TOL {
            continue;
        }
        let (x, rc) = (primal[j], reduced_costs[j]);
        if !x.is_finite() || !rc.is_finite() {
            continue;
        }
        if x <= 1e-5 && rc >= min_rc {
            at_bound.push((rc, j, false));
        } else if x >= 1.0 - 1e-5 && -rc >= min_rc {
            at_bound.push((-rc, j, true));
        }
    }

    at_bound.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    at_bound
        .into_iter()
        .take(ROOT_PROBE_MAX_CANDS)
        .map(|(_, col, at_one)| NearCutoffCand { col, at_one })
        .collect()
}

struct ProbeEnv<'a> {
    env: &'a RootEnv<'a>,
    reduced: &'a crate::problem::MipProblem,
    lp: &'a LpProblem,
    pb: PrimalBound,
    dual_cutoff: Option<f64>,
    min_obj_offset: f64,
    reduced_to_orig: &'a [usize],
    dbg_better: Option<&'a DebugSolution>,
    snap: &'a ProbeParentSnapshot,
    parent_basis: &'a crate::lp::Basis,
}

fn probe_opposite_bound(
    p: &ProbeEnv<'_>,
    lp_solver: &mut DualSimplexSolver,
    bounds: (&mut [f64], &mut [f64]),
    lp_iters: &mut u64,
    cand: NearCutoffCand,
    seed: u64,
) -> bool {
    let max_it = p
        .env
        .budget
        .remaining_lp_iters(*lp_iters, ROOT_PROBE_MAX_ITERS) as u64;
    if max_it == 0 {
        return false;
    }
    let (lb, ub) = bounds;
    let col = cand.col;
    let (old_l, old_u) = (lb[col], ub[col]);
    if cand.at_one {
        ub[col] = 0.0;
    } else {
        lb[col] = 1.0;
    }
    let cfg = LpConfig {
        max_iters: max_it,
        time_limit_s: p.env.budget.lp_time_limit_s(f64::INFINITY),
        seed,
        dual_obj_cutoff: p.dual_cutoff,
        ..LpConfig::default()
    };
    let out = lp_solver.probe_with_snapshot(lb, ub, Some(p.snap), p.parent_basis, &cfg);
    lb[col] = old_l;
    ub[col] = old_u;
    *lp_iters += out.iters;
    out.status == LpStatus::Infeasible
        || out.safe_dual_bound.is_some_and(|db| {
            p.pb.fathoms_min_dual_with_offset(
                db.to_min(p.env.orig_problem.obj_sense).value(),
                p.min_obj_offset,
            )
        })
}

fn apply_binary_probe_fix(
    p: &ProbeEnv<'_>,
    bounds: (&mut [f64], &mut [f64]),
    cand: NearCutoffCand,
) {
    let (lb, ub) = bounds;
    let col = cand.col;
    let (new_l, new_u, label) = if cand.at_one {
        (1.0, ub[col], "root_lp_probe_lb")
    } else {
        (lb[col], 0.0, "root_lp_probe_ub")
    };
    if let Some(dbg) = p.dbg_better {
        dbg.check_var_bound(ColIdx(p.reduced_to_orig[col] as u32), new_l, new_u, label);
    }
    lb[col] = new_l;
    ub[col] = new_u;
}

fn run_probe_loop(
    p_env: &ProbeEnv<'_>,
    lp_solver: &mut DualSimplexSolver,
    fbbt: &mut FbbtWork,
    bounds: (&mut [f64], &mut [f64]),
    lp_iters: &mut u64,
    cands: Vec<NearCutoffCand>,
    meta: (u32, u64),
) -> (usize, bool) {
    let (rc_pass, work_deadline) = meta;
    let (prop_lb, prop_ub) = bounds;
    let mut fixed = 0usize;
    let mut since_fbbt = 0usize;
    let mut consec_miss = 0usize;

    for (idx, cand) in cands.into_iter().enumerate() {
        if consec_miss >= ROOT_PROBE_MAX_CONSEC_MISS
            || crate::work::current() >= work_deadline
            || p_env.env.budget.is_stopped()
            || p_env.env.budget.lp_iters_exceeded(*lp_iters)
        {
            break;
        }
        if is_var_fixed(prop_lb[cand.col], prop_ub[cand.col]) {
            continue;
        }
        let seed = p_env
            .env
            .config
            .seed
            .wrapping_add(u64::from(rc_pass) * 97 + (idx as u64) * 3 + 1);
        if probe_opposite_bound(p_env, lp_solver, (prop_lb, prop_ub), lp_iters, cand, seed) {
            apply_binary_probe_fix(p_env, (prop_lb, prop_ub), cand);
            fixed += 1;
            since_fbbt += 1;
            consec_miss = 0;
            if since_fbbt >= ROOT_PROBE_FBBT_BATCH {
                since_fbbt = 0;
                if !fbbt.propagate_all(p_env.reduced, p_env.lp, prop_lb, prop_ub) {
                    paranoia_assert_node_not_pruned(
                        p_env.dbg_better.is_some(),
                        "root_lp_probe_batch_fbbt",
                    );
                    return (fixed, true);
                }
            }
        } else {
            consec_miss += 1;
        }
    }
    (fixed, false)
}

pub(super) fn run_root_lp_probing(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    fbbt: &mut FbbtWork,
    prop_bounds: (&mut [f64], &mut [f64]),
    rc_pass: u32,
) -> Result<usize, Box<SearchOutput>> {
    let Some(pb) = st.inc.primal_bound() else {
        return Ok(0);
    };
    if iter.root_sol.status != LpStatus::Optimal
        || env.budget.is_stopped()
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        return Ok(0);
    }
    let Some(exact_db) = iter.root_sol.safe_dual_bound else {
        return Ok(0);
    };
    let min_dual = exact_db.to_min(env.orig_problem.obj_sense).value();
    let inc_min = pb.min_obj();
    let gap = inc_min - min_dual;
    if !gap.is_finite() || gap <= 0.0 || gap > ROOT_PROBE_MAX_REL_GAP * (1.0 + inc_min.abs()) {
        return Ok(0);
    }

    let cands = select_root_probe_candidates(
        &st.reduced,
        &iter.lp,
        &iter.root_sol.primal,
        &iter.root_sol.reduced_costs,
        gap,
    );
    if cands.is_empty() {
        return Ok(0);
    }
    let Some(snap) = iter.lp_solver.capture_probe_snapshot(&iter.root_sol.basis) else {
        return Ok(0);
    };

    let mark = ProfileMark::start();
    let work_cap = iter
        .root_lp_work
        .clamp(ROOT_PROBE_MIN_WORK, ROOT_PROBE_MAX_WORK);
    let work_deadline = crate::work::current().saturating_add(work_cap);
    let dbg_better = st.debug_sol.as_ref().filter(|dbg| {
        st.inc
            .debug_sol_is_strictly_better(dbg.min_obj(env.orig_problem))
    });
    let p_env = ProbeEnv {
        env,
        reduced: &st.reduced,
        lp: &iter.lp,
        pb,
        dual_cutoff: Some(pb.cut_dual_cutoff()),
        min_obj_offset: st.inc.min_obj_offset(),
        reduced_to_orig: &st.map.reduced_to_orig,
        dbg_better,
        snap: &snap,
        parent_basis: &iter.root_sol.basis,
    };

    let (prop_lb, prop_ub) = prop_bounds;
    let (fixed, fathomed) = run_probe_loop(
        &p_env,
        &mut iter.lp_solver,
        fbbt,
        (prop_lb, prop_ub),
        &mut st.metrics.lp_iters,
        cands,
        (rc_pass, work_deadline),
    );

    iter.lp_solver.restore_probe_snapshot(&snap);
    st.metrics
        .telemetry
        .lp
        .merge(&iter.lp_solver.take_telemetry());

    if fathomed {
        st.metrics
            .profiler
            .record(ProfileComponent::RootRcFix, mark);
        return Err(st.finish_root_bound_closed(&iter.lp, env.budget, true));
    }
    if fixed > 0 {
        st.metrics.telemetry.search.root_probe_fixings += fixed as u64;
        if !fbbt.propagate_all(&st.reduced, &iter.lp, prop_lb, prop_ub) {
            paranoia_assert_node_not_pruned(dbg_better.is_some(), "root_lp_probe_fbbt_pruned");
            st.metrics
                .profiler
                .record(ProfileComponent::RootRcFix, mark);
            return Err(st.finish_root_bound_closed(&iter.lp, env.budget, true));
        }
    }
    st.metrics
        .profiler
        .record(ProfileComponent::RootRcFix, mark);
    Ok(fixed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restart_trigger_distinguishes_actual_fixed_columns_and_restart_generation() {
        let mk =
            |initial_unfixed_vars, initial_unfixed_ints, all_fixed, int_fixed, bounds_tightened| {
                RootFixCounts {
                    initial_unfixed_vars,
                    initial_unfixed_ints,
                    all_fixed,
                    int_fixed,
                    bounds_tightened,
                }
            };
        let cheap = 1_000_000u64;
        let expensive = 200_000_000u64;
        assert!(should_trigger_root_restart(
            mk(2_000, 1_600, 0, 0, 200),
            0,
            cheap
        ));
        assert!(!should_trigger_root_restart(
            mk(2_000, 1_600, 0, 0, 199),
            0,
            cheap
        ));
        assert!(!should_trigger_root_restart(
            mk(2_000, 1_600, 0, 0, 500),
            0,
            expensive
        ));
        assert!(!should_trigger_root_restart(
            mk(2_000, 1_600, 100, 50, 100),
            0,
            cheap
        ));
        assert!(should_trigger_root_restart(
            mk(2_000, 1_600, 200, 50, 200),
            0,
            cheap
        ));
        assert!(!should_trigger_root_restart(
            mk(4_150, 4_150, 268, 268, 268),
            0,
            expensive
        ));
        assert!(should_trigger_root_restart(
            mk(4_150, 4_150, 623, 623, 623),
            0,
            expensive
        ));
        assert!(!should_trigger_root_restart(
            mk(13_837, 69, 45, 45, 45),
            0,
            expensive
        ));
        assert!(!should_trigger_root_restart(
            mk(500, 400, 19, 19, 19),
            0,
            cheap
        ));
        assert!(should_trigger_root_restart(
            mk(160, 160, 16, 16, 16),
            0,
            cheap
        ));
        assert!(!should_trigger_root_restart(
            mk(160, 160, 15, 15, 15),
            0,
            cheap
        ));
        assert!(!should_trigger_root_restart(
            mk(500, 500, 35, 35, 35),
            1,
            cheap
        ));
        assert!(should_trigger_root_restart(
            mk(500, 500, 50, 50, 50),
            1,
            cheap
        ));
    }

    #[test]
    fn represolve_acceptance_requires_meaningful_column_or_row_reduction() {
        assert!(!should_accept_represolve(1_000, 1_000, 500, 400, false));
        assert!(!should_accept_represolve(1_000, 995, 500, 495, false));
        assert!(should_accept_represolve(1_000, 995, 500, 495, true));
        assert!(should_accept_represolve(1_000, 984, 500, 500, false));
        assert!(should_accept_represolve(200, 196, 100, 100, false));
        assert!(should_accept_represolve(1_000, 999, 500, 470, false));
    }

    fn make_cover_problem(n: usize) -> crate::problem::MipProblem {
        use crate::index::ColIdx;
        use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
        let vars: Vec<Variable> = (0..n)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: if j == 0 { 10.0 } else { 50.0 },
            })
            .collect();
        let rows = vec![ConstraintRow {
            name: "cover".to_string(),
            sense: RowSense::Ge,
            lhs: 1.0,
            rhs: f64::INFINITY,
            cols: (0..n).map(|j| ColIdx(j as u32)).collect(),
            vals: vec![1.0; n],
        }];
        MipProblem::new(
            "cutoff_infeas_restart".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn cutoff_infeasible_root_restart_returns_optimal_incumbent_under_paranoia() {
        use crate::budget::Budget;
        use crate::cuts::RootCutCache;
        use crate::lp::LpMethod;
        use crate::paranoia::DebugSolution;
        use crate::presolve::PresolveMap;
        use crate::search::root_dual_archive::RootDualArchive;
        use crate::search::submip::FixRateAdapter;
        use crate::search::telemetry::{IncumbentTracker, SearchMetrics};
        use crate::search::types::SearchConfig;
        use crate::stats::SolveStatus;
        use crate::toggles::SolverToggles;

        let n = 20usize;
        let orig = make_cover_problem(n);
        let mut inc_vals = vec![0.0; n];
        inc_vals[0] = 1.0;
        let dbg = DebugSolution::new(inc_vals.clone(), 1e-6);
        let cfg = SearchConfig {
            time_limit_s: 5.0,
            seed: 42,
            threads: 1,
            verbose: false,
            enable_strong_branching: false,
            enable_heuristics: false,
            max_nodes: None,
            role: crate::search::SearchRole::TopLevel,
            toggles: SolverToggles::default(),
            lp_method: LpMethod::DualSimplex,
            initial_primal_cutoff: None,
        };
        let env = RootEnv {
            orig_problem: &orig,
            config: &cfg,
            debug_sol: Some(&dbg),
            budget: Budget::unbounded(),
            obj_is_integral: true,
            obj_lattice: None,
        };
        let mut lp = LpProblem::from_mip(&orig, None, None);
        lp.col_ub.fill(0.0);
        let mut trace = crate::trace_log::TraceLog::default();
        let mut inc = IncumbentTracker::default();
        assert!(inc.try_accept(
            &orig,
            inc_vals,
            NodeId(0),
            "test:inc",
            env.budget,
            &mut trace
        ));
        let mut st = RootState {
            reduced: orig.clone(),
            map: PresolveMap {
                orig_num_vars: n,
                reduced_to_orig: (0..n).collect(),
                fixed_values: vec![None; n],
                postsolve_ops: Vec::new(),
            },
            init_conflicts: Vec::new(),
            inc,
            metrics: SearchMetrics::start(),
            trace: &mut trace,
            root_min_dual: 10.0,
            reduced_obj_lattice: None,
            certified_root_min_dual: None,
            best_root_cut_obj: f64::NEG_INFINITY,
            debug_sol: Some(dbg.clone()),
            root_rc_fixed_any: true,
            model_generation: 0,
            cut_cache: RootCutCache::default(),
            dual_archive: RootDualArchive::new(true),
            conflict_graph: None,
            rins_fix_adapter: FixRateAdapter::default(),
            block_proj_cert: None,
            root_reduction_work_used: 0,
            root_reduction_work_cap: Some(100_000_000),
        };
        let counts = RootFixCounts {
            initial_unfixed_vars: n,
            initial_unfixed_ints: n,
            all_fixed: n,
            int_fixed: n,
            bounds_tightened: n,
        };
        let action = try_root_restart(&env, &mut st, &lp, counts, (0, 1_000_000));
        assert!(matches!(
            action,
            RestartAction::Finished(ref out)
                if out.status == SolveStatus::Optimal
                    && out.primal_bound == Some(10.0)
                    && out.dual_bound == Some(10.0)
        ));
    }

    fn make_cascading_root_problem() -> crate::problem::MipProblem {
        use crate::index::ColIdx;
        use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

        let profits = [
            -13.0, -11.0, -9.0, -8.0, -7.0, -6.0, -12.0, -10.0, -8.0, -7.0, -5.0, -4.0,
        ];
        let (n_core, n_exp, n_cont) = (profits.len(), 40usize, 20usize);
        let n_bin = n_core + n_exp;
        let mut vars = Vec::with_capacity(n_bin + n_cont);
        for (j, &p) in profits.iter().enumerate() {
            vars.push(Variable {
                name: format!("c{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: p,
            });
        }
        for k in 0..n_exp {
            vars.push(Variable {
                name: format!("y{k}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 15.0 + (k as f64),
            });
        }
        for k in 0..n_cont {
            vars.push(Variable {
                name: format!("f{k}"),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 5.0,
                obj: -0.2,
            });
        }
        let le_row = |name: String, rhs: f64, cols: Vec<usize>, vals: Vec<f64>| ConstraintRow {
            name,
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs,
            cols: cols.into_iter().map(|j| ColIdx(j as u32)).collect(),
            vals,
        };
        let mut rows = vec![
            le_row(
                "k1".into(),
                11.0,
                vec![0, 1, 2, 3, 4, 5],
                vec![7.0, 6.0, 5.0, 4.0, 4.0, 3.0],
            ),
            le_row(
                "k2".into(),
                11.0,
                vec![6, 7, 8, 9, 10, 11],
                vec![7.0, 6.0, 5.0, 4.0, 3.0, 2.0],
            ),
            le_row(
                "link1".into(),
                9.0,
                vec![0, 2, 4, 6, 8, 10, 12],
                vec![5.0, 4.0, 3.0, 5.0, 4.0, 2.0, -3.0],
            ),
            le_row(
                "link2".into(),
                9.0,
                vec![1, 3, 5, 7, 9, 11, 13],
                vec![5.0, 4.0, 3.0, 5.0, 4.0, 2.0, -3.0],
            ),
            le_row(
                "extra_cap".into(),
                14.0,
                (0..n_bin).collect(),
                (0..n_bin)
                    .map(|j| if j < n_core { 2.0 } else { -1.0 })
                    .collect(),
            ),
        ];
        for k in 0..n_cont {
            rows.push(le_row(
                format!("vub_{k}"),
                0.0,
                vec![n_bin + k, n_core + k],
                vec![1.0, -5.0],
            ));
        }
        MipProblem::new(
            "cascading_root_red".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn multi_pass_cascading_root_reduction_solves_to_exact_optimum_with_paranoia() {
        use crate::paranoia::DebugSolution;
        use crate::solve::{SolveConfig, solve_mip};
        use crate::stats::SolveStatus;

        let prob = make_cascading_root_problem();
        let mut toggles = crate::toggles::SolverToggles::default();
        for c in [
            Component::Gmi,
            Component::Cmir,
            Component::KnapsackCover,
            Component::FlowCover,
            Component::ZeroHalf,
            Component::CliqueCuts,
            Component::ImpliedBoundCuts,
            Component::McfCuts,
        ] {
            toggles.disable(c);
        }
        let cfg = SolveConfig {
            time_limit_s: 10.0,
            seed: 42,
            toggles,
            ..SolveConfig::default()
        };
        let base = solve_mip(&prob, &cfg);
        assert_eq!(base.stats.status, SolveStatus::Optimal);
        assert!(
            base.stats.telemetry.search.root_restarts >= 1,
            "expected at least one root reduction restart, got {:?}",
            base.stats.telemetry.search
        );
        assert!(base.stats.telemetry.search.root_restart_cols_removed > 0);
        let sol = base.solution.as_ref().map(|s| s.values.clone());
        assert!(sol.is_some());
        if let Some(vals) = sol {
            let dbg = DebugSolution::new(vals, 1e-6);
            let checked = solve_mip(
                &prob,
                &SolveConfig {
                    debug_solution: Some(dbg),
                    ..cfg
                },
            );
            assert_eq!(checked.stats.status, SolveStatus::Optimal);
            assert_eq!(checked.stats.primal_bound, base.stats.primal_bound);
            assert_eq!(checked.stats.dual_bound, base.stats.dual_bound);
            assert!(checked.stats.telemetry.search.root_final_cols.is_some());
        }
    }
}
