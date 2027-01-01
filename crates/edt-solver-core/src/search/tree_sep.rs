//! Below-root cut pool reactivation and globally certified fresh separation for B&B search.

use crate::budget::Timer;
use crate::cuts::tree_sep::{
    TreeFreshGmiInput, TreeFreshSepCtx, TreeFreshSepResult, TreePoolSelectCtx,
    select_tree_pool_cuts, separate_tree_fresh_cuts,
};
use crate::cuts::{Cut, CutId, GlobalCut};
use crate::lp::{Basis, LpSolution, LpStatus, remap_basis_to_epoch};
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::search::leaf::paranoia_assert_node_not_pruned;
use crate::search::node_lp::{build_node_lp_config, solve_node_lp_with_retry};
use crate::search::tree_cuts::{
    BasisResolveKind, ParallelSepCandidate, apply_lp_epoch_transition, compact_due_aged_cuts,
    record_basis_migration_tel, record_purged_tree_cuts, try_compact_saturated_tree_cuts,
};
use crate::search::types::{SearchNode, node_safe_dual, to_min_obj};
use crate::search::{TreeEnv, TreeState};
use crate::toggles::Component;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TreeSepAction {
    None,
    Tightened,
    PrunedInfeasible,
    PrunedByBound,
}

fn max_tree_active_cuts(orig_num_rows: usize) -> usize {
    (orig_num_rows / 4).clamp(64, 400)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct TreeCutSlots {
    pub(super) pool: usize,
    pub(super) fresh: usize,
}

const TREE_POOL_INHERITED_EXTRA: usize = 16;

fn tree_cut_slots(
    orig_num_rows: usize,
    initial_root_cuts: usize,
    active_cuts: usize,
) -> TreeCutSlots {
    let base_cap = max_tree_active_cuts(orig_num_rows);
    let pool_cap = base_cap.max(initial_root_cuts.saturating_add(TREE_POOL_INHERITED_EXTRA));
    TreeCutSlots {
        pool: pool_cap.saturating_sub(active_cuts),
        fresh: base_cap.saturating_sub(active_cuts),
    }
}

pub(super) fn effective_tree_cut_slots(env: &TreeEnv<'_>, st: &TreeState<'_, '_>) -> TreeCutSlots {
    let raw = tree_cut_slots(
        st.cuts.lp_epoch.orig_num_rows,
        st.cuts.tree_cuts.initial_root_cuts,
        st.cuts.lp_epoch.active_cuts.len(),
    );
    let pool_on = env.config.toggles.is_enabled(Component::TreePoolCuts)
        && env.config.toggles.is_enabled(Component::CutPool);
    let fresh_on = env.config.toggles.is_enabled(Component::TreeFreshCuts);
    TreeCutSlots {
        pool: if pool_on { raw.pool } else { 0 },
        fresh: if fresh_on { raw.fresh } else { 0 },
    }
}

fn insert_unselected_into_pool(
    st: &mut TreeState<'_, '_>,
    fresh_unselected: Vec<GlobalCut>,
    pool_enabled: bool,
) {
    if pool_enabled {
        for gc in fresh_unselected {
            let _ = st.cuts.cut_cache.pool.insert(gc);
        }
    }
}

fn install_tree_cuts_batched(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    pool_chosen: Vec<(CutId, Cut)>,
    fresh_selected: Vec<GlobalCut>,
    fresh_unselected: Vec<GlobalCut>,
) -> (usize, usize) {
    let pool_enabled = env.config.toggles.is_enabled(Component::CutPool);
    let mut batch = Vec::with_capacity(pool_chosen.len() + fresh_selected.len());
    let mut pool_meta = Vec::with_capacity(pool_chosen.len());
    for (id, cut) in pool_chosen {
        if !cut.vals.iter().any(|v| v.abs() > 1e-15) {
            continue;
        }
        pool_meta.push((id, cut.family));
        batch.push((cut.cols, cut.vals, f64::NEG_INFINITY, cut.rhs));
    }
    let mut fresh_kept = Vec::with_capacity(fresh_selected.len());
    for gc in fresh_selected {
        if !gc.cut().vals.iter().any(|v| v.abs() > 1e-15) {
            continue;
        }
        batch.push((
            gc.cut().cols.clone(),
            gc.cut().vals.clone(),
            f64::NEG_INFINITY,
            gc.cut().rhs,
        ));
        fresh_kept.push(gc);
    }
    if batch.is_empty() {
        st.cuts.cut_cache.pool.clear_selected_pins();
        insert_unselected_into_pool(st, fresh_unselected, pool_enabled);
        return (0, 0);
    }

    let (mut new_lp, mut new_active_cuts, retired) = compact_due_aged_cuts(env, st, batch.len());
    let first_new_row = new_lp.num_rows;
    let added = new_lp.add_rows_batch(&batch);
    if added == 0 {
        st.cuts.cut_cache.pool.clear_selected_pins();
        insert_unselected_into_pool(st, fresh_unselected, pool_enabled);
        return (0, 0);
    }

    let pool_added = added.min(pool_meta.len());
    for (k, &(id, fam)) in pool_meta.iter().take(pool_added).enumerate() {
        if st
            .cuts
            .cut_cache
            .pool
            .mark_in_lp(id, first_new_row + k, true)
        {
            st.metrics.telemetry.record_cut_applied(fam);
            new_active_cuts.push(id);
        }
    }
    st.cuts.cut_cache.pool.clear_selected_pins();
    let purged_count = retired.len();
    for id in retired {
        st.cuts.cut_cache.pool.retire_from_lp(id, pool_enabled);
    }
    let fresh_added = added.saturating_sub(pool_added);
    for (k, gc) in fresh_kept.into_iter().take(fresh_added).enumerate() {
        let fam = gc.cut().family;
        let id =
            st.cuts
                .cut_cache
                .pool
                .insert_in_lp(gc, first_new_row + pool_added + k, pool_enabled);
        st.metrics.telemetry.record_cut_applied(fam);
        new_active_cuts.push(id);
    }
    insert_unselected_into_pool(st, fresh_unselected, pool_enabled);
    let rebuild_work = apply_lp_epoch_transition(st, new_lp, new_active_cuts);
    record_purged_tree_cuts(st, purged_count, rebuild_work);
    st.metrics.cuts_applied = st.metrics.cuts_applied.saturating_add(added as u64);
    st.metrics.telemetry.lp_epochs.tree_cuts_from_pool = st
        .metrics
        .telemetry
        .lp_epochs
        .tree_cuts_from_pool
        .saturating_add(pool_added as u64);
    st.metrics.telemetry.lp_epochs.tree_cuts_fresh = st
        .metrics
        .telemetry
        .lp_epochs
        .tree_cuts_fresh
        .saturating_add(fresh_added as u64);
    (pool_added, fresh_added)
}

#[derive(Clone, Copy)]
struct SepScanSummary {
    work: u64,
    added: usize,
}

impl SepScanSummary {
    const fn opt(ran: bool, work: u64, added: usize) -> Option<Self> {
        if ran {
            Some(Self { work, added })
        } else {
            None
        }
    }
}

struct TreeResolveCtx<'a> {
    node_depth: u32,
    old_cuts: &'a Arc<[CutId]>,
    dbg_in_node: bool,
    pool_scan: Option<SepScanSummary>,
    fresh_scan: Option<SepScanSummary>,
    shared_w0: u64,
}

fn sync_non_optimal_basis(st: &TreeState<'_, '_>, warm: Option<Basis>, lp_sol: &mut LpSolution) {
    lp_sol.row_duals.clear();
    if let Some(remapped) = warm {
        lp_sol.basis = remapped;
    } else {
        lp_sol.reduced_costs.clear();
        lp_sol.safe_dual_bound = None;
        lp_sol.basis = st.cuts.root_basis.as_deref().cloned().unwrap_or_else(|| {
            Basis::all_logical(
                st.cuts.lp_epoch.lp.num_cols,
                st.cuts.lp_epoch.lp.num_rows,
                &st.cuts.lp_epoch.lp.col_lb,
                &st.cuts.lp_epoch.lp.col_ub,
                &st.cuts.lp_epoch.lp.obj,
            )
        });
    }
}

fn record_tree_sep_outcomes(
    st: &mut TreeState<'_, '_>,
    depth: u32,
    ran_pool: Option<(u64, bool)>,
    ran_fresh: Option<(u64, bool)>,
) {
    if let Some((work, productive)) = ran_pool {
        st.cuts
            .tree_cuts
            .sep
            .record_outcome(depth, st.ctrl.nodes_processed, work, productive);
    }
    if let Some((work, productive)) = ran_fresh {
        st.cuts
            .tree_cuts
            .fresh
            .record_outcome(depth, st.ctrl.nodes_processed, work, productive);
    }
}

fn run_tree_pool_select(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    primal: &[f64],
    max_add: usize,
) -> Vec<(CutId, Cut)> {
    st.metrics.telemetry.lp_epochs.tree_pool_scans = st
        .metrics
        .telemetry
        .lp_epochs
        .tree_pool_scans
        .saturating_add(1);
    let select_ctx = TreePoolSelectCtx {
        orig_problem: env.orig_problem,
        map: &st.model.map,
        lp: &st.cuts.lp_epoch.lp,
        primal,
        cur_inc_min_obj: st.inc.min_obj(),
        debug_sol: env.debug_sol,
        max_add,
    };
    select_tree_pool_cuts(
        &mut st.cuts.cut_cache.pool,
        &mut st.cuts.tree_cuts.sep,
        &select_ctx,
    )
}

#[derive(Clone, Copy)]
enum FreshGmiSource<'a> {
    None,
    StateNode(&'a Basis),
    External(TreeFreshGmiInput<'a>),
}

fn run_tree_fresh_sep(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    primal: &[f64],
    gmi_src: FreshGmiSource<'_>,
    preselected: &[Cut],
    max_add: usize,
) -> TreeFreshSepResult {
    st.metrics.telemetry.lp_epochs.tree_fresh_scans = st
        .metrics
        .telemetry
        .lp_epochs
        .tree_fresh_scans
        .saturating_add(1);
    let gmi = match gmi_src {
        FreshGmiSource::None => None,
        FreshGmiSource::StateNode(basis) => Some(TreeFreshGmiInput {
            basis,
            node_lb: &st.buf.node_lb,
            node_ub: &st.buf.node_ub,
        }),
        FreshGmiSource::External(input) => Some(input),
    };
    let fresh_ctx = TreeFreshSepCtx {
        orig_problem: env.orig_problem,
        reduced: &st.model.reduced,
        map: &st.model.map,
        lp: &st.cuts.lp_epoch.lp,
        orig_num_rows: st.cuts.lp_epoch.orig_num_rows,
        active_cuts: &st.cuts.lp_epoch.active_cuts,
        primal,
        gmi,
        preselected,
        lp_bounds_scope: st.cuts.lp_bounds_scope,
        cur_inc_min_obj: st.inc.min_obj(),
        toggles: &env.config.toggles,
        debug_sol: env.debug_sol,
        max_add,
    };
    separate_tree_fresh_cuts(
        &mut st.cuts.cut_cache,
        &fresh_ctx,
        &mut st.metrics.telemetry,
    )
}

fn record_resolve_outcomes(st: &mut TreeState<'_, '_>, ctx: &TreeResolveCtx<'_>, gained: bool) {
    let shared_work = crate::work::current().saturating_sub(ctx.shared_w0);
    let fold_scan = |scan: Option<SepScanSummary>| {
        scan.map(|s| {
            let work = s
                .work
                .saturating_add(if s.added > 0 { shared_work } else { 0 });
            (work, gained && s.added > 0)
        })
    };
    record_tree_sep_outcomes(
        st,
        ctx.node_depth,
        fold_scan(ctx.pool_scan),
        fold_scan(ctx.fresh_scan),
    );
}

fn resolve_after_tree_cuts(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    ctx: &TreeResolveCtx<'_>,
    lp_sol: &mut LpSolution,
    bounds_pair: (&mut f64, &mut f64),
) -> TreeSepAction {
    let warm = remap_basis_to_epoch(
        &lp_sol.basis,
        ctx.old_cuts,
        &st.cuts.lp_epoch.active_cuts,
        st.cuts.lp_epoch.orig_num_rows,
        st.cuts.lp_epoch.lp.num_cols,
    );
    let lp_cfg = build_node_lp_config(
        env.budget,
        st.metrics.lp_iters,
        env.config.seed.wrapping_add(st.ctrl.nodes_processed),
        st.inc.lp_dual_cutoff(env.obj_is_integral),
    );
    let lp_mark = ProfileMark::start();
    let lp_out = solve_node_lp_with_retry(
        &mut st.cuts.lp_solver,
        &st.cuts.lp_epoch.lp,
        (&st.buf.node_lb, &st.buf.node_ub),
        warm.as_ref().or(st.cuts.root_basis.as_deref()),
        &lp_cfg,
        env.budget,
        false,
    );
    let kind = if warm.is_some() {
        BasisResolveKind::Remapped
    } else {
        BasisResolveKind::Fallback
    };
    record_basis_migration_tel(
        &mut st.metrics.telemetry.lp_epochs,
        kind,
        lp_out.iters,
        lp_out.safe_dual_tel.refactorizations,
    );
    st.metrics
        .profiler
        .record_lp_split(ProfileComponent::NodeLp, lp_mark, &lp_out.safe_dual_tel);
    st.metrics.lp_iters += lp_out.iters;
    if let Some(tel) = lp_out.extra_tel {
        st.metrics.telemetry.lp.merge(&tel);
    }
    if lp_out.recovered {
        st.metrics.telemetry.search.numerical_recoveries += 1;
    }

    let (node_lp_min_obj, node_safe_min_dual) = bounds_pair;
    let prev_obj = *node_lp_min_obj;
    let (action, gained) = match lp_out.sol.status {
        LpStatus::Infeasible => {
            paranoia_assert_node_not_pruned(ctx.dbg_in_node, "tree_cut_infeasible");
            (TreeSepAction::PrunedInfeasible, true)
        }
        LpStatus::DualCutoff => {
            paranoia_assert_node_not_pruned(ctx.dbg_in_node, "tree_cut_dual_cutoff");
            (TreeSepAction::PrunedByBound, true)
        }
        LpStatus::Optimal => {
            let new_obj = to_min_obj(env.orig_problem.obj_sense, lp_out.sol.obj_value);
            let new_safe = node_safe_dual(
                &lp_out.sol,
                *node_safe_min_dual,
                env.orig_problem.obj_sense,
                env.obj_is_integral,
            );
            if ctx.dbg_in_node
                && let Some(dbg) = env.debug_sol
            {
                dbg.check_min_dual(env.orig_problem, new_safe, "tree_cut_safe_dual");
            }
            let gained = new_obj > prev_obj + 1e-6 * (1.0 + prev_obj.abs());
            *lp_sol = lp_out.sol;
            *node_lp_min_obj = new_obj;
            *node_safe_min_dual = new_safe;
            let act = if st.inc.bound_fathoms(*node_safe_min_dual) {
                TreeSepAction::PrunedByBound
            } else {
                TreeSepAction::Tightened
            };
            (act, gained)
        }
        LpStatus::Unbounded
        | LpStatus::IterationLimit
        | LpStatus::TimeLimit
        | LpStatus::NumericalError => {
            sync_non_optimal_basis(st, warm, lp_sol);
            (TreeSepAction::None, false)
        }
    };
    record_resolve_outcomes(st, ctx, gained);
    action
}

fn is_capacity_saturated(st: &TreeState<'_, '_>) -> bool {
    let raw = tree_cut_slots(
        st.cuts.lp_epoch.orig_num_rows,
        st.cuts.tree_cuts.initial_root_cuts,
        st.cuts.lp_epoch.active_cuts.len(),
    );
    raw.pool == 0 && raw.fresh == 0
}

pub(super) fn maybe_separate_tree_cuts_serial(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    node: &SearchNode,
    lp_sol: &mut LpSolution,
    bounds_pair: (&mut f64, &mut f64),
    dbg_in_node: bool,
) -> TreeSepAction {
    if env.budget.is_time_exceeded() || env.budget.lp_iters_exceeded(st.metrics.lp_iters) {
        return TreeSepAction::None;
    }
    let slots = effective_tree_cut_slots(env, st);
    if slots.pool == 0 && slots.fresh == 0 {
        if is_capacity_saturated(st) {
            let old_cuts = Arc::clone(&st.cuts.lp_epoch.active_cuts);
            if try_compact_saturated_tree_cuts(env, st) > 0 {
                let warm = remap_basis_to_epoch(
                    &lp_sol.basis,
                    &old_cuts,
                    &st.cuts.lp_epoch.active_cuts,
                    st.cuts.lp_epoch.orig_num_rows,
                    st.cuts.lp_epoch.lp.num_cols,
                );
                sync_non_optimal_basis(st, warm, lp_sol);
            }
        }
        return TreeSepAction::None;
    }

    let policy = st.cuts.cut_cache.pool.policy();
    let pool_w0 = crate::work::current();
    let ran_pool = slots.pool > 0
        && st.cuts.tree_cuts.sep.should_scan(
            node.depth,
            st.ctrl.nodes_processed,
            pool_w0,
            st.cuts.cut_cache.pool.has_pooled(),
        );
    let pool_chosen = if ran_pool {
        let cap = policy.tree_pool_max_reactivate.min(slots.pool);
        run_tree_pool_select(env, st, &lp_sol.primal, cap)
    } else {
        Vec::new()
    };
    let pool_scan_work = if ran_pool {
        crate::work::current().saturating_sub(pool_w0)
    } else {
        0
    };

    let rem_after_pool = slots.fresh.saturating_sub(pool_chosen.len());
    let fresh_w0 = crate::work::current();
    let ran_fresh = slots.fresh > 0
        && pool_chosen.len() < policy.tree_fresh_pool_yield_threshold
        && rem_after_pool > 0
        && st.cuts.tree_cuts.fresh.should_separate(
            node.depth,
            policy.tree_fresh_max_depth,
            st.ctrl.nodes_processed,
            fresh_w0,
        );
    let fresh_res = if ran_fresh {
        let preselected: Vec<Cut> = pool_chosen.iter().map(|(_, c)| c.clone()).collect();
        let max_add = policy.tree_fresh_max_add.min(rem_after_pool);
        let src = FreshGmiSource::StateNode(&lp_sol.basis);
        run_tree_fresh_sep(env, st, &lp_sol.primal, src, &preselected, max_add)
    } else {
        TreeFreshSepResult::default()
    };
    let fresh_scan_work = if ran_fresh {
        crate::work::current().saturating_sub(fresh_w0)
    } else {
        0
    };

    let shared_w0 = crate::work::current();
    let old_cuts = Arc::clone(&st.cuts.lp_epoch.active_cuts);
    let (pool_added, fresh_added) = if pool_chosen.is_empty() && fresh_res.selected.is_empty() {
        (0, 0)
    } else {
        install_tree_cuts_batched(
            env,
            st,
            pool_chosen,
            fresh_res.selected,
            fresh_res.unselected,
        )
    };
    if pool_added + fresh_added == 0 {
        record_tree_sep_outcomes(
            st,
            node.depth,
            ran_pool.then_some((pool_scan_work, false)),
            ran_fresh.then_some((fresh_scan_work, false)),
        );
        return TreeSepAction::None;
    }

    let resolve_ctx = TreeResolveCtx {
        node_depth: node.depth,
        old_cuts: &old_cuts,
        dbg_in_node,
        pool_scan: SepScanSummary::opt(ran_pool, pool_scan_work, pool_added),
        fresh_scan: SepScanSummary::opt(ran_fresh, fresh_scan_work, fresh_added),
        shared_w0,
    };
    resolve_after_tree_cuts(env, st, &resolve_ctx, lp_sol, bounds_pair)
}

fn pick_best_candidate(
    candidates: &[ParallelSepCandidate],
    pred: impl Fn(&ParallelSepCandidate) -> bool,
) -> Option<&ParallelSepCandidate> {
    candidates.iter().filter(|c| pred(c)).min_by(|a, b| {
        a.min_obj
            .total_cmp(&b.min_obj)
            .then_with(|| a.depth.cmp(&b.depth))
    })
}

pub(super) fn maybe_separate_tree_cuts_parallel(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    candidates: &[ParallelSepCandidate],
) -> usize {
    if candidates.is_empty()
        || env.budget.is_time_exceeded()
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        return 0;
    }
    let slots = effective_tree_cut_slots(env, st);
    if slots.pool == 0 && slots.fresh == 0 {
        if is_capacity_saturated(st) {
            let _ = try_compact_saturated_tree_cuts(env, st);
        }
        return 0;
    }

    let policy = st.cuts.cut_cache.pool.policy();
    let t0 = Timer::start();
    let w0 = crate::work::current();
    let pool_best = (slots.pool > 0 && st.cuts.cut_cache.pool.has_pooled())
        .then(|| {
            pick_best_candidate(candidates, |c| {
                st.cuts
                    .tree_cuts
                    .sep
                    .should_scan(c.depth, st.ctrl.nodes_processed, w0, true)
            })
        })
        .flatten();
    let pool_chosen = pool_best.map_or_else(Vec::new, |cand| {
        run_tree_pool_select(
            env,
            st,
            &cand.primal,
            policy.tree_pool_max_reactivate.min(slots.pool),
        )
    });
    let pool_scan_work = pool_best.map_or(0, |_| crate::work::current().saturating_sub(w0));

    let rem_after_pool = slots.fresh.saturating_sub(pool_chosen.len());
    let fresh_w0 = crate::work::current();
    let gmi_enabled = env.config.toggles.is_enabled(Component::Gmi);
    let fresh_best = (slots.fresh > 0
        && pool_chosen.len() < policy.tree_fresh_pool_yield_threshold
        && rem_after_pool > 0)
        .then(|| {
            pick_best_candidate(candidates, |c| {
                (!gmi_enabled || c.gmi_ctx.is_some())
                    && st.cuts.tree_cuts.fresh.should_separate(
                        c.depth,
                        policy.tree_fresh_max_depth,
                        st.ctrl.nodes_processed,
                        fresh_w0,
                    )
            })
        })
        .flatten();
    let fresh_res = fresh_best.map_or_else(TreeFreshSepResult::default, |cand| {
        let preselected: Vec<Cut> = pool_chosen.iter().map(|(_, c)| c.clone()).collect();
        let gmi = cand.gmi_ctx.as_deref().map_or(FreshGmiSource::None, |g| {
            FreshGmiSource::External(TreeFreshGmiInput {
                basis: &g.basis,
                node_lb: &g.node_lb,
                node_ub: &g.node_ub,
            })
        });
        let max_add = policy.tree_fresh_max_add.min(rem_after_pool);
        run_tree_fresh_sep(env, st, &cand.primal, gmi, &preselected, max_add)
    });
    let fresh_scan_work = fresh_best.map_or(0, |_| crate::work::current().saturating_sub(fresh_w0));
    if pool_best.is_none() && fresh_best.is_none() {
        return 0;
    }

    let install_w0 = crate::work::current();
    let (pool_added, fresh_added) = if pool_chosen.is_empty() && fresh_res.selected.is_empty() {
        (0, 0)
    } else {
        install_tree_cuts_batched(
            env,
            st,
            pool_chosen,
            fresh_res.selected,
            fresh_res.unselected,
        )
    };
    let dt = t0.elapsed_s();
    let now_w = crate::work::current();
    let install_work = now_w.saturating_sub(install_w0);
    let total_work = now_w.saturating_sub(w0);
    let tc = &mut st.cuts.tree_cuts;
    if let Some(c) = pool_best {
        let w = pool_scan_work.saturating_add(if pool_added > 0 { install_work } else { 0 });
        tc.sep
            .record_outcome(c.depth, st.ctrl.nodes_processed, w, pool_added > 0);
    }
    if let Some(c) = fresh_best {
        let w = fresh_scan_work.saturating_add(if fresh_added > 0 { install_work } else { 0 });
        tc.fresh
            .record_outcome(c.depth, st.ctrl.nodes_processed, w, fresh_added > 0);
    }
    let ep_tel = &mut st.metrics.telemetry.lp_epochs;
    ep_tel.tree_sep_merge_s += dt;
    ep_tel.tree_sep_merge_work = ep_tel.tree_sep_merge_work.saturating_add(total_work);
    pool_added + fresh_added
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::Budget;
    use crate::cuts::{Cut, GlobalCut};
    use crate::index::ColIdx;
    use crate::presolve::PresolveMap;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::search::node::run_serial_node_step;
    use crate::search::parallel::run_parallel_batch_step;
    use crate::search::restart::seed_root_children;
    use crate::search::root::{RootEnv, RootOutcome, solve_root_with_restarts};
    use crate::search::types::{SearchConfig, SearchOutput, SearchProblem};
    use crate::search::{LoopControl, TreeEnv, TreeState};
    use crate::stats::SolveStatus;
    use crate::toggles::SolverToggles;
    use crate::trace_log::TraceLog;

    fn make_reactivate_mip() -> MipProblem {
        let objs = [-7.0, -6.0, -5.0, -8.0, -4.0, -9.0, -3.0, -5.0];
        let vars = objs
            .iter()
            .enumerate()
            .map(|(i, &obj)| Variable {
                name: format!("x{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj,
            })
            .collect();
        let cols: Vec<ColIdx> = (0..8).map(|i| ColIdx(i as u32)).collect();
        let rows = vec![
            ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 11.5,
                cols: cols.clone(),
                vals: vec![4.0, 3.0, 2.0, 5.0, 2.0, 6.0, 1.0, 3.0],
            },
            ConstraintRow {
                name: "r1".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 3.5,
                cols,
                vals: vec![1.0; 8],
            },
        ];
        MipProblem::new(
            "reactivate_test".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[derive(Clone, Copy)]
    enum TreeSepFamily {
        Both,
        FreshOnly,
        None,
    }

    fn run_tree_sep_case(
        threads: usize,
        family: TreeSepFamily,
        seed_pooled_cut: bool,
    ) -> Option<SearchOutput> {
        let prob = make_reactivate_mip();
        let n = prob.num_vars();
        let map = PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: Vec::new(),
            postsolve_ops: Vec::new(),
        };
        let mut toggles = SolverToggles::default();
        if !matches!(family, TreeSepFamily::Both) {
            toggles.disable(Component::TreePoolCuts);
        }
        if matches!(family, TreeSepFamily::None) {
            toggles.disable(Component::TreeFreshCuts);
        }
        let cfg = SearchConfig {
            time_limit_s: 10.0,
            seed: 42,
            threads,
            verbosity: crate::search::SearchVerbosity::Quiet,
            enable_strong_branching: false,
            enable_heuristics: false,
            max_nodes: None,
            role: crate::search::SearchRole::SubMip,
            toggles,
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
        let mut trace = TraceLog::default();
        let root_env = RootEnv {
            orig_problem: &prob,
            config: &cfg,
            debug_sol: None,
            budget: Budget::unbounded(),
            obj_is_integral: true,
            obj_lattice: None,
        };
        let RootOutcome::Ready(ready) = solve_root_with_restarts(&root_env, sp, &mut trace, None)
        else {
            return None;
        };
        let env = TreeEnv {
            orig_problem: &prob,
            config: &cfg,
            debug_sol: None,
            budget: Budget::unbounded(),
            obj_is_integral: true,
            obj_lattice: None,
            effective_node_limit: crate::search::NodeLimit::Unlimited,
            num_workers: threads,
        };
        let (mut st, root_primal, root_basis, root_obj) =
            TreeState::from_root(*ready, threads, true, &mut trace);
        assert!(seed_root_children(
            &env,
            &mut st,
            &root_primal,
            &root_basis,
            root_obj
        ));
        if seed_pooled_cut {
            let pooled_cut = Cut {
                cols: (0..n).collect(),
                vals: vec![1.0; n],
                rhs: 3.0,
                efficacy: 0.2,
                norm: (n as f64).sqrt(),
                family: "cmir",
            };
            let _ = st.cuts.cut_cache.pool.insert(GlobalCut::global(pooled_cut));
        }
        while st.total_open_nodes() > 0 {
            if env.num_workers > 1 && st.total_open_nodes() >= 2 {
                match run_parallel_batch_step(&env, &mut st) {
                    LoopControl::Continue => continue,
                    LoopControl::Break => break,
                    LoopControl::FallthroughToSerial => {}
                }
            }
            st.drain_carried_into_open();
            if matches!(run_serial_node_step(&env, &mut st), LoopControl::Break) {
                break;
            }
        }
        Some(st.finish())
    }

    #[test]
    fn tree_pool_reactivation_fires_and_is_repeatable_on_4_threads() {
        let s_on = run_tree_sep_case(1, TreeSepFamily::Both, true);
        let s_off = run_tree_sep_case(1, TreeSepFamily::FreshOnly, true);
        let p_a = run_tree_sep_case(4, TreeSepFamily::Both, true);
        let p_b = run_tree_sep_case(4, TreeSepFamily::Both, true);
        assert!(s_on.is_some() && s_off.is_some() && p_a.is_some() && p_b.is_some());
        let (Some(s_on), Some(s_off), Some(p_a), Some(p_b)) = (s_on, s_off, p_a, p_b) else {
            return;
        };
        let prob = make_reactivate_mip();
        assert_eq!(s_on.status, SolveStatus::Optimal);
        assert_eq!(s_off.status, SolveStatus::Optimal);
        assert_eq!(p_a.status, SolveStatus::Optimal);
        assert_eq!(s_on.primal_bound(&prob), s_off.primal_bound(&prob));
        assert_eq!(s_on.primal_bound(&prob), p_a.primal_bound(&prob));
        assert!(s_on.telemetry.lp_epochs.tree_cuts_from_pool >= 1);
        assert_eq!(s_off.telemetry.lp_epochs.tree_cuts_from_pool, 0);
        assert_eq!(p_a.nodes, p_b.nodes);
        assert_eq!(p_a.lp_iters, p_b.lp_iters);
        assert_eq!(
            p_a.telemetry.lp_epochs.tree_cuts_from_pool,
            p_b.telemetry.lp_epochs.tree_cuts_from_pool
        );
    }

    #[test]
    fn sync_non_optimal_basis_fallback_clears_dual_and_avoids_rc_fix_panic() {
        use crate::search::submip::try_serial_local_rc_fix;
        use crate::types::ExactLpDual;

        let prob = make_reactivate_mip();
        let n = prob.num_vars();
        let map = PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: Vec::new(),
            postsolve_ops: Vec::new(),
        };
        let cfg = SearchConfig {
            time_limit_s: 10.0,
            seed: 42,
            threads: 1,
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
        let mut trace = TraceLog::default();
        let root_env = RootEnv {
            orig_problem: &prob,
            config: &cfg,
            debug_sol: None,
            budget: Budget::unbounded(),
            obj_is_integral: true,
            obj_lattice: None,
        };
        let root_out = solve_root_with_restarts(&root_env, sp, &mut trace, None);
        assert!(matches!(root_out, RootOutcome::Ready(_)));
        let RootOutcome::Ready(ready) = root_out else {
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
            num_workers: 1,
        };
        let (mut st, root_primal, root_basis, root_obj) =
            TreeState::from_root(*ready, 1, true, &mut trace);
        st.inc = crate::search::telemetry::IncumbentTracker::with_cutoff(
            ObjSense::Minimize,
            Some(root_obj + 5.0),
        );

        let mut lp_sol = LpSolution {
            status: LpStatus::Optimal,
            obj_value: root_obj,
            primal: root_primal,
            reduced_costs: vec![1.0; n],
            row_duals: vec![0.0; st.cuts.lp_epoch.lp.num_rows],
            basis: (*root_basis).clone(),
            iters: 0,
            farkas_ray: None,
            safe_dual_bound: Some(ExactLpDual(root_obj)),
            telemetry: crate::stats::LpTelemetry::default(),
        };

        sync_non_optimal_basis(&st, None, &mut lp_sol);
        assert_eq!(lp_sol.reduced_costs.len(), 0);
        assert_eq!(lp_sol.row_duals.len(), 0);
        assert!(lp_sol.safe_dual_bound.is_none());

        let mut extra = Vec::new();
        assert!(try_serial_local_rc_fix(&env, &mut st, &lp_sol, &mut extra, false).is_none());
        assert_eq!(extra.len(), 0);
    }

    #[test]
    fn tree_fresh_cuts_fire_and_disable_cleanly_on_1_and_4_threads() {
        let s_on = run_tree_sep_case(1, TreeSepFamily::FreshOnly, false);
        let s_off = run_tree_sep_case(1, TreeSepFamily::None, false);
        let p_a = run_tree_sep_case(4, TreeSepFamily::FreshOnly, false);
        let p_b = run_tree_sep_case(4, TreeSepFamily::FreshOnly, false);
        assert!(s_on.is_some() && s_off.is_some() && p_a.is_some() && p_b.is_some());
        let (Some(s_on), Some(s_off), Some(p_a), Some(p_b)) = (s_on, s_off, p_a, p_b) else {
            return;
        };
        let prob = make_reactivate_mip();
        assert_eq!(s_on.status, SolveStatus::Optimal);
        assert_eq!(s_off.status, SolveStatus::Optimal);
        assert_eq!(p_a.status, SolveStatus::Optimal);
        assert_eq!(s_on.primal_bound(&prob), s_off.primal_bound(&prob));
        assert_eq!(s_on.primal_bound(&prob), p_a.primal_bound(&prob));
        assert!(s_on.telemetry.lp_epochs.tree_fresh_scans >= 1);
        assert!(s_on.telemetry.lp_epochs.tree_cuts_fresh >= 1);
        assert_eq!(s_off.telemetry.lp_epochs.tree_fresh_scans, 0);
        assert_eq!(s_off.telemetry.lp_epochs.tree_cuts_fresh, 0);
        assert_eq!(p_a.nodes, p_b.nodes);
        assert_eq!(p_a.lp_iters, p_b.lp_iters);
        assert_eq!(
            p_a.telemetry.lp_epochs.tree_cuts_fresh,
            p_b.telemetry.lp_epochs.tree_cuts_fresh
        );
    }

    fn make_triple_cover_mip(num_triples: usize) -> MipProblem {
        let mut vars = Vec::with_capacity(num_triples * 3);
        let mut rows = Vec::with_capacity(num_triples);
        for k in 0..num_triples {
            let base = 3 * k;
            for (off, obj) in [-10.0, -9.0, -8.0].into_iter().enumerate() {
                vars.push(Variable {
                    name: format!("x{}", base + off),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj,
                });
            }
            rows.push(ConstraintRow {
                name: format!("triple_{k}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 5.0,
                cols: vec![
                    ColIdx(base as u32),
                    ColIdx((base + 1) as u32),
                    ColIdx((base + 2) as u32),
                ],
                vals: vec![2.0, 2.0, 2.0],
            });
        }
        MipProblem::new(
            "saturated_tree_pool_test".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    fn install_saturated_inherited_cuts(
        st: &mut TreeState<'_, '_>,
        inherited_root_cuts: usize,
        pool_enabled: bool,
    ) {
        let n = st.cuts.lp_epoch.lp.num_cols;
        let mut sat_lp = st.cuts.lp_epoch.lp.clone();
        let mut batch = Vec::with_capacity(inherited_root_cuts);
        for k in 0..inherited_root_cuts {
            let c0 = k % n;
            let c1 = (c0 + 1 + (k / n)) % n;
            let w1 = 1.0 + ((k / n) as f64) * 0.37;
            let (cols, vals) = if c0 < c1 {
                (vec![c0, c1], vec![1.0, w1])
            } else {
                (vec![c1, c0], vec![w1, 1.0])
            };
            batch.push((cols, vals, f64::NEG_INFINITY, 10.0 + (k as f64)));
        }
        let first_new_row = sat_lp.num_rows;
        let added = sat_lp.add_rows_batch(&batch);
        assert_eq!(added, inherited_root_cuts);
        let mut active_ids = st.cuts.lp_epoch.active_cuts.to_vec();
        for (k, (cols, vals, _, rhs)) in batch.into_iter().enumerate() {
            let norm = vals.iter().map(|v| v * v).sum::<f64>().sqrt();
            let cut = Cut {
                cols,
                vals,
                rhs,
                efficacy: 0.01,
                norm,
                family: "root_prior",
            };
            let id = st.cuts.cut_cache.pool.insert_in_lp(
                GlobalCut::global(cut),
                first_new_row + k,
                pool_enabled,
            );
            active_ids.push(id);
        }
        let _ = apply_lp_epoch_transition(st, sat_lp, active_ids);
        st.cuts.tree_cuts.initial_root_cuts = st.cuts.lp_epoch.active_cuts.len();
        assert!(
            st.cuts.tree_cuts.initial_root_cuts
                >= max_tree_active_cuts(st.cuts.lp_epoch.orig_num_rows),
            "test precondition: inherited root cuts must saturate max_tree_active_cuts"
        );
    }

    fn run_saturated_root_case(
        num_triples: usize,
        inherited_root_cuts: usize,
        threads: usize,
        toggles: SolverToggles,
        max_nodes: Option<u64>,
    ) -> Option<(SearchOutput, usize)> {
        let prob = make_triple_cover_mip(num_triples);
        let n = prob.num_vars();
        let map = PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: Vec::new(),
            postsolve_ops: Vec::new(),
        };
        let cfg = SearchConfig {
            time_limit_s: 10.0,
            seed: 42,
            threads,
            verbosity: crate::search::SearchVerbosity::Quiet,
            enable_strong_branching: false,
            enable_heuristics: false,
            max_nodes,
            role: crate::search::SearchRole::SubMip,
            toggles,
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
        let mut trace = TraceLog::default();
        let root_env = RootEnv {
            orig_problem: &prob,
            config: &cfg,
            debug_sol: None,
            budget: Budget::unbounded(),
            obj_is_integral: true,
            obj_lattice: None,
        };
        let RootOutcome::Ready(ready) = solve_root_with_restarts(&root_env, sp, &mut trace, None)
        else {
            return None;
        };
        let env = TreeEnv {
            orig_problem: &prob,
            config: &cfg,
            debug_sol: None,
            budget: Budget::unbounded(),
            obj_is_integral: true,
            obj_lattice: None,
            effective_node_limit: crate::search::NodeLimit::from_pair(max_nodes, None),
            num_workers: threads,
        };
        let pool_enabled = cfg.toggles.is_enabled(Component::CutPool);
        let (mut st, root_primal, root_basis, root_obj) =
            TreeState::from_root(*ready, threads, pool_enabled, &mut trace);

        install_saturated_inherited_cuts(&mut st, inherited_root_cuts, pool_enabled);

        let seeded_basis = st.cuts.root_basis.clone().unwrap_or(root_basis);
        assert!(seed_root_children(
            &env,
            &mut st,
            &root_primal,
            &seeded_basis,
            root_obj
        ));

        for k in 0..num_triples {
            let base = 3 * k;
            let cut = Cut {
                cols: vec![base, base + 1, base + 2],
                vals: vec![1.0, 1.0, 1.0],
                rhs: 2.0,
                efficacy: 0.28,
                norm: 3.0_f64.sqrt(),
                family: "cmir",
            };
            let _ = st.cuts.cut_cache.pool.insert(GlobalCut::global(cut));
        }

        while st.total_open_nodes() > 0 {
            if env.num_workers > 1 && st.total_open_nodes() >= 2 {
                match run_parallel_batch_step(&env, &mut st) {
                    LoopControl::Continue => continue,
                    LoopControl::Break => break,
                    LoopControl::FallthroughToSerial => {}
                }
            }
            st.drain_carried_into_open();
            if matches!(run_serial_node_step(&env, &mut st), LoopControl::Break) {
                break;
            }
        }
        let final_active = st.cuts.lp_epoch.active_cuts.len();
        Some((st.finish(), final_active))
    }

    #[test]
    fn saturated_root_cuts_still_reactivate_bounded_pool_cuts_without_unbounded_growth() {
        let inherited = 70usize;
        let num_triples = 24usize;
        let toggles_on = SolverToggles::default();

        let res_1t =
            run_saturated_root_case(num_triples, inherited, 1, toggles_on.clone(), Some(40));
        assert!(res_1t.is_some());
        let Some((out_1t, active_1t)) = res_1t else {
            return;
        };
        assert!(
            out_1t.telemetry.lp_epochs.tree_cuts_from_pool >= 1,
            "expected pool reactivation despite saturated inherited root cuts"
        );
        assert!(
            out_1t.telemetry.lp_epochs.tree_cuts_from_pool <= TREE_POOL_INHERITED_EXTRA as u64,
            "reactivated cuts ({}) must stay within hard extra allowance ({})",
            out_1t.telemetry.lp_epochs.tree_cuts_from_pool,
            TREE_POOL_INHERITED_EXTRA
        );
        assert!(
            active_1t <= inherited + TREE_POOL_INHERITED_EXTRA,
            "active cut rows ({active_1t}) grew beyond hard ceiling ({})",
            inherited + TREE_POOL_INHERITED_EXTRA
        );
        assert_eq!(
            out_1t.telemetry.lp_epochs.tree_fresh_scans, 0,
            "fresh tree separation must remain gated by max_tree_active_cuts when saturated"
        );

        let res_4t_a =
            run_saturated_root_case(num_triples, inherited, 4, toggles_on.clone(), Some(40));
        let res_4t_b = run_saturated_root_case(num_triples, inherited, 4, toggles_on, Some(40));
        assert!(res_4t_a.is_some() && res_4t_b.is_some());
        let (Some((out_4t_a, active_4t_a)), Some((out_4t_b, active_4t_b))) = (res_4t_a, res_4t_b)
        else {
            return;
        };
        assert!(out_4t_a.telemetry.lp_epochs.tree_cuts_from_pool >= 1);
        assert!(active_4t_a <= inherited + TREE_POOL_INHERITED_EXTRA);
        assert_eq!(active_4t_a, active_4t_b);
        assert_eq!(out_4t_a.nodes, out_4t_b.nodes);
        assert_eq!(
            out_4t_a.telemetry.lp_epochs.tree_cuts_from_pool,
            out_4t_b.telemetry.lp_epochs.tree_cuts_from_pool
        );
    }

    #[test]
    fn saturated_tree_pool_reactivation_preserves_optimum_and_respects_toggles() {
        let inherited = 70usize;
        let num_triples = 5usize;

        let t_on = SolverToggles::default();
        let on_res = run_saturated_root_case(num_triples, inherited, 1, t_on, None);

        let mut t_no_tree_pool = SolverToggles::default();
        t_no_tree_pool.disable(Component::TreePoolCuts);
        let no_tp_res = run_saturated_root_case(num_triples, inherited, 1, t_no_tree_pool, None);

        let mut t_no_cut_pool = SolverToggles::default();
        t_no_cut_pool.disable(Component::CutPool);
        let no_cp_res = run_saturated_root_case(num_triples, inherited, 1, t_no_cut_pool, None);

        assert!(on_res.is_some() && no_tp_res.is_some() && no_cp_res.is_some());
        let (
            Some((on_out, on_active)),
            Some((no_tp_out, no_tp_active)),
            Some((no_cp_out, no_cp_active)),
        ) = (on_res, no_tp_res, no_cp_res)
        else {
            return;
        };

        let prob = make_triple_cover_mip(num_triples);
        assert_eq!(on_out.status, SolveStatus::Optimal);
        assert_eq!(no_tp_out.status, SolveStatus::Optimal);
        assert_eq!(no_cp_out.status, SolveStatus::Optimal);
        assert_eq!(on_out.primal_bound(&prob), Some(-95.0));
        assert_eq!(no_tp_out.primal_bound(&prob), Some(-95.0));
        assert_eq!(no_cp_out.primal_bound(&prob), Some(-95.0));

        assert!(on_out.telemetry.lp_epochs.tree_cuts_from_pool >= 1);
        assert!(on_active <= inherited + TREE_POOL_INHERITED_EXTRA);
        assert_eq!(no_tp_out.telemetry.lp_epochs.tree_pool_scans, 0);
        assert_eq!(no_tp_out.telemetry.lp_epochs.tree_cuts_from_pool, 0);
        assert_eq!(no_tp_active, inherited);
        assert_eq!(no_cp_out.telemetry.lp_epochs.tree_pool_scans, 0);
        assert_eq!(no_cp_out.telemetry.lp_epochs.tree_cuts_from_pool, 0);
        assert_eq!(no_cp_active, inherited);
    }

    fn build_serial_test_cfg() -> SearchConfig {
        SearchConfig {
            time_limit_s: 10.0,
            seed: 42,
            threads: 1,
            verbosity: crate::search::SearchVerbosity::Quiet,
            enable_strong_branching: false,
            enable_heuristics: false,
            max_nodes: None,
            role: crate::search::SearchRole::SubMip,
            toggles: SolverToggles::default(),
            lp_method: crate::lp::LpMethod::Auto,
            initial_primal_cutoff: None,
        }
    }

    #[test]
    fn saturated_tree_cuts_compact_aged_cuts_instead_of_deadlocking() {
        use crate::cuts::CutRowObs;
        use crate::types::ExactLpDual;

        let prob = make_triple_cover_mip(8);
        let n = prob.num_vars();
        let map = PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: Vec::new(),
            postsolve_ops: Vec::new(),
        };
        let cfg = build_serial_test_cfg();
        let sp = SearchProblem {
            orig: &prob,
            reduced: &prob,
            map: &map,
            initial_conflicts: &[],
            block_proj_cert: None,
        };
        let mut trace = TraceLog::default();
        let root_env = RootEnv {
            orig_problem: &prob,
            config: &cfg,
            debug_sol: None,
            budget: Budget::unbounded(),
            obj_is_integral: true,
            obj_lattice: None,
        };
        let root_out = solve_root_with_restarts(&root_env, sp, &mut trace, None);
        assert!(matches!(root_out, RootOutcome::Ready(_)));
        let RootOutcome::Ready(ready) = root_out else {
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
            num_workers: 1,
        };
        let (mut st, root_primal, root_basis, root_obj) =
            TreeState::from_root(*ready, 1, true, &mut trace);

        let inherited = 70usize;
        install_saturated_inherited_cuts(&mut st, inherited + TREE_POOL_INHERITED_EXTRA, true);
        st.cuts.tree_cuts.initial_root_cuts = inherited;
        assert_eq!(
            effective_tree_cut_slots(&env, &st),
            TreeCutSlots { pool: 0, fresh: 0 }
        );

        let active_before = st.cuts.lp_epoch.active_cuts.len();
        let obs: Vec<CutRowObs> = (0..active_before)
            .map(|k| CutRowObs {
                is_tight: k >= 24,
                slack: if k < 24 { 1.0 } else { 0.0 },
                dual_abs: 0.0,
            })
            .collect();
        for _ in 0..10 {
            st.cuts
                .cut_cache
                .pool
                .apply_lp_activity_obs(&obs, &st.cuts.cut_cache.active);
        }
        st.ctrl.nodes_processed = st.cuts.tree_cuts.effective_spacing_nodes + 1;

        let node_basis = st
            .cuts
            .root_basis
            .as_deref()
            .cloned()
            .unwrap_or((*root_basis).clone());
        let mut lp_sol = LpSolution {
            status: LpStatus::Optimal,
            obj_value: root_obj,
            primal: root_primal,
            reduced_costs: vec![0.0; n],
            row_duals: vec![0.0; st.cuts.lp_epoch.lp.num_rows],
            basis: node_basis,
            iters: 1,
            farkas_ray: None,
            safe_dual_bound: Some(ExactLpDual(root_obj)),
            telemetry: crate::stats::LpTelemetry::default(),
        };
        let node = SearchNode::unresolved_dual(crate::index::NodeId(1), 1, root_obj);
        let (mut node_lp_obj, mut node_safe) = (root_obj, root_obj);

        let action = maybe_separate_tree_cuts_serial(
            &env,
            &mut st,
            &node,
            &mut lp_sol,
            (&mut node_lp_obj, &mut node_safe),
            false,
        );
        assert_eq!(action, TreeSepAction::None);
        assert!(st.metrics.telemetry.lp_epochs.tree_lp_cuts_purged >= 16);
        assert!(st.cuts.lp_epoch.active_cuts.len() < active_before);
        assert_eq!(lp_sol.basis.basic_vars.len(), st.cuts.lp_epoch.lp.num_rows);
        assert!(effective_tree_cut_slots(&env, &st).pool > 0);
    }
}
