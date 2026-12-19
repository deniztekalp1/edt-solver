//! Below-root cut pool reactivation integrated with immutable LP epochs and B&B search.

use crate::budget::Timer;
use crate::cuts::tree_sep::{TreePoolSelectCtx, select_tree_pool_cuts};
use crate::cuts::{Cut, CutId};
use crate::lp::{Basis, LpSolution, LpStatus, remap_basis_to_epoch};
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::search::leaf::paranoia_assert_node_not_pruned;
use crate::search::node_lp::{build_node_lp_config, solve_node_lp_with_retry};
use crate::search::tree_cuts::{
    BasisResolveKind, apply_lp_epoch_transition, record_basis_migration_tel,
};
use crate::search::types::{SearchNode, gap_closed, node_safe_dual, to_min_obj};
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

fn compact_due_aged_cuts(
    env: &TreeEnv<'_>,
    st: &TreeState<'_, '_>,
    extra_cap: usize,
) -> (crate::lp::LpProblem, Vec<CutId>, Vec<CutId>) {
    let policy = st.cut_cache.pool.policy();
    let orig_num_rows = st.lp_epoch.orig_num_rows;
    let m = st.lp_epoch.lp.num_rows;
    let active_len = st.lp_epoch.active_cuts.len();
    let purge_enabled = env.config.toggles.is_enabled(Component::TreeLpPurge);
    let aged_count = if purge_enabled {
        st.lp_epoch
            .active_cuts
            .iter()
            .enumerate()
            .filter(|&(idx, &id)| {
                orig_num_rows + idx < m
                    && st
                        .cut_cache
                        .pool
                        .should_retire_row(id, policy.tree_lp_age_limit, true)
            })
            .count()
    } else {
        0
    };

    let mut new_lp = st.lp_epoch.lp.clone();
    let mut new_active_cuts = Vec::with_capacity(active_len + extra_cap);
    if !purge_enabled || aged_count < (policy.tree_purge_min_aged / 2).max(8) {
        new_active_cuts.extend_from_slice(&st.lp_epoch.active_cuts);
        return (new_lp, new_active_cuts, Vec::new());
    }
    let mut keep_row = vec![true; m];
    let mut retired = Vec::with_capacity(aged_count);
    for (idx, &id) in st.lp_epoch.active_cuts.iter().enumerate() {
        let r = orig_num_rows + idx;
        if r < m
            && st
                .cut_cache
                .pool
                .should_retire_row(id, policy.tree_lp_age_limit, true)
        {
            keep_row[r] = false;
            retired.push(id);
        } else {
            new_active_cuts.push(id);
        }
    }
    new_lp.retain_rows(&keep_row);
    (new_lp, new_active_cuts, retired)
}

fn install_tree_pool_cuts_batched(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    chosen: Vec<(CutId, Cut)>,
) -> usize {
    let mut batch = Vec::with_capacity(chosen.len());
    let mut kept_ids = Vec::with_capacity(chosen.len());
    let mut kept_fams = Vec::with_capacity(chosen.len());
    for (id, cut) in chosen {
        if !cut.vals.iter().any(|v| v.abs() > 1e-15) {
            continue;
        }
        kept_ids.push(id);
        kept_fams.push(cut.family);
        batch.push((cut.cols, cut.vals, f64::NEG_INFINITY, cut.rhs));
    }
    if batch.is_empty() {
        return 0;
    }

    let (mut new_lp, mut new_active_cuts, retired) = compact_due_aged_cuts(env, st, batch.len());
    let first_new_row = new_lp.num_rows;
    let added = new_lp.add_rows_batch(&batch);
    if added == 0 {
        return 0;
    }

    for (k, (&id, &fam)) in kept_ids
        .iter()
        .zip(kept_fams.iter())
        .take(added)
        .enumerate()
    {
        st.cut_cache.pool.mark_in_lp(id, first_new_row + k, true);
        st.metrics.telemetry.record_cut_applied(fam);
        new_active_cuts.push(id);
    }
    let purged_count = retired.len();
    let pool_enabled = env.config.toggles.is_enabled(Component::CutPool);
    for id in retired {
        st.cut_cache.pool.retire_from_lp(id, pool_enabled);
    }
    let rebuild_work = apply_lp_epoch_transition(st, new_lp, new_active_cuts);
    st.tree_cuts.last_epoch_rebuild_work = rebuild_work;
    if purged_count > 0 {
        st.metrics.telemetry.lp_epochs.tree_lp_cuts_purged = st
            .metrics
            .telemetry
            .lp_epochs
            .tree_lp_cuts_purged
            .saturating_add(purged_count as u64);
        st.tree_cuts.last_purge_nodes = st.nodes_processed;
        st.tree_cuts.window_remap_ok_base = st.metrics.telemetry.lp_epochs.basis_remap_success;
        st.tree_cuts.window_remap_fb_base = st.metrics.telemetry.lp_epochs.basis_remap_fallback;
    }
    st.metrics.cuts_applied = st.metrics.cuts_applied.saturating_add(added as u64);
    st.metrics.telemetry.lp_epochs.tree_cuts_from_pool = st
        .metrics
        .telemetry
        .lp_epochs
        .tree_cuts_from_pool
        .saturating_add(added as u64);
    added
}

struct TreeResolveCtx<'a> {
    node_depth: u32,
    old_cuts: &'a Arc<[CutId]>,
    dbg_in_node: bool,
    w0: u64,
}

fn sync_non_optimal_basis(st: &TreeState<'_, '_>, warm: Option<Basis>, lp_sol: &mut LpSolution) {
    lp_sol.row_duals.clear();
    if let Some(remapped) = warm {
        lp_sol.basis = remapped;
    } else {
        lp_sol.reduced_costs.clear();
        lp_sol.safe_dual_bound = None;
        lp_sol.basis = st.root_basis.as_deref().cloned().unwrap_or_else(|| {
            Basis::all_logical(
                st.lp_epoch.lp.num_cols,
                st.lp_epoch.lp.num_rows,
                &st.lp_epoch.lp.col_lb,
                &st.lp_epoch.lp.col_ub,
                &st.lp_epoch.lp.obj,
            )
        });
    }
}

fn resolve_after_tree_pool_cuts(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    ctx: &TreeResolveCtx<'_>,
    lp_sol: &mut LpSolution,
    bounds_pair: (&mut f64, &mut f64),
) -> TreeSepAction {
    let warm = remap_basis_to_epoch(
        &lp_sol.basis,
        ctx.old_cuts,
        &st.lp_epoch.active_cuts,
        st.lp_epoch.orig_num_rows,
        st.lp_epoch.lp.num_cols,
    );
    let lp_cfg = build_node_lp_config(
        env.budget,
        st.metrics.lp_iters,
        env.config.seed.wrapping_add(st.nodes_processed),
        st.inc.min_obj,
        env.obj_is_integral,
    );
    let lp_mark = ProfileMark::start();
    let lp_out = solve_node_lp_with_retry(
        &mut st.lp_solver,
        &st.lp_epoch.lp,
        (&st.node_lb, &st.node_ub),
        warm.as_ref().or(st.root_basis.as_deref()),
        &lp_cfg,
        env.budget,
    );
    record_basis_migration_tel(
        &mut st.metrics.telemetry.lp_epochs,
        if warm.is_some() {
            BasisResolveKind::Remapped
        } else {
            BasisResolveKind::Fallback
        },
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
    let work_delta = crate::work::current().saturating_sub(ctx.w0);
    match lp_out.sol.status {
        LpStatus::Infeasible => {
            paranoia_assert_node_not_pruned(ctx.dbg_in_node, "tree_pool_cut_infeasible");
            st.tree_cuts
                .sep
                .record_outcome(ctx.node_depth, st.nodes_processed, work_delta, true);
            TreeSepAction::PrunedInfeasible
        }
        LpStatus::DualCutoff => {
            paranoia_assert_node_not_pruned(ctx.dbg_in_node, "tree_pool_cut_dual_cutoff");
            st.tree_cuts
                .sep
                .record_outcome(ctx.node_depth, st.nodes_processed, work_delta, true);
            TreeSepAction::PrunedByBound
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
                dbg.check_min_dual(env.orig_problem, new_safe, "tree_pool_cut_safe_dual");
            }
            let gained = new_obj > prev_obj + 1e-6 * (1.0 + prev_obj.abs());
            st.tree_cuts
                .sep
                .record_outcome(ctx.node_depth, st.nodes_processed, work_delta, gained);
            *lp_sol = lp_out.sol;
            *node_lp_min_obj = new_obj;
            *node_safe_min_dual = new_safe;
            if st
                .inc
                .min_obj
                .is_some_and(|bm| gap_closed(bm, *node_safe_min_dual))
            {
                TreeSepAction::PrunedByBound
            } else {
                TreeSepAction::Tightened
            }
        }
        _ => {
            sync_non_optimal_basis(st, warm, lp_sol);
            st.tree_cuts
                .sep
                .record_outcome(ctx.node_depth, st.nodes_processed, work_delta, false);
            TreeSepAction::None
        }
    }
}

pub(super) fn maybe_reactivate_tree_pool_cuts_serial(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    node: &SearchNode,
    lp_sol: &mut LpSolution,
    bounds_pair: (&mut f64, &mut f64),
    dbg_in_node: bool,
) -> TreeSepAction {
    if !env.config.toggles.is_enabled(Component::TreePoolCuts)
        || !env.config.toggles.is_enabled(Component::CutPool)
        || env.budget.is_time_exceeded()
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        return TreeSepAction::None;
    }
    let max_active = max_tree_active_cuts(st.lp_epoch.orig_num_rows);
    let rem_slots = max_active.saturating_sub(st.lp_epoch.active_cuts.len());
    if rem_slots == 0 {
        return TreeSepAction::None;
    }
    let w0 = crate::work::current();
    if !st.tree_cuts.sep.should_scan(
        node.depth,
        st.nodes_processed,
        w0,
        st.cut_cache.pool.has_pooled(),
    ) {
        return TreeSepAction::None;
    }

    let max_add = st
        .cut_cache
        .pool
        .policy()
        .tree_pool_max_reactivate
        .min(rem_slots);
    let select_ctx = TreePoolSelectCtx {
        orig_problem: env.orig_problem,
        map: &st.map,
        lp: &st.lp_epoch.lp,
        primal: &lp_sol.primal,
        cur_inc_min_obj: st.inc.min_obj,
        debug_sol: env.debug_sol,
        max_add,
    };
    let chosen = select_tree_pool_cuts(&mut st.cut_cache.pool, &mut st.tree_cuts.sep, &select_ctx);
    st.metrics.telemetry.lp_epochs.tree_pool_scans = st
        .metrics
        .telemetry
        .lp_epochs
        .tree_pool_scans
        .saturating_add(1);
    if chosen.is_empty() {
        let delta = crate::work::current().saturating_sub(w0);
        st.tree_cuts
            .sep
            .record_outcome(node.depth, st.nodes_processed, delta, false);
        return TreeSepAction::None;
    }

    let old_cuts = Arc::clone(&st.lp_epoch.active_cuts);
    let added = install_tree_pool_cuts_batched(env, st, chosen);
    if added == 0 {
        let delta = crate::work::current().saturating_sub(w0);
        st.tree_cuts
            .sep
            .record_outcome(node.depth, st.nodes_processed, delta, false);
        return TreeSepAction::None;
    }

    resolve_after_tree_pool_cuts(
        env,
        st,
        &TreeResolveCtx {
            node_depth: node.depth,
            old_cuts: &old_cuts,
            dbg_in_node,
            w0,
        },
        lp_sol,
        bounds_pair,
    )
}

pub(super) fn maybe_reactivate_tree_pool_cuts_parallel(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    candidates: &[(u32, f64, Vec<f64>)],
) -> usize {
    if candidates.is_empty()
        || !env.config.toggles.is_enabled(Component::TreePoolCuts)
        || !env.config.toggles.is_enabled(Component::CutPool)
        || env.budget.is_time_exceeded()
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        return 0;
    }
    let max_active = max_tree_active_cuts(st.lp_epoch.orig_num_rows);
    let rem_slots = max_active.saturating_sub(st.lp_epoch.active_cuts.len());
    if rem_slots == 0 || !st.cut_cache.pool.has_pooled() {
        return 0;
    }

    let cur_work = crate::work::current();
    let best = candidates
        .iter()
        .filter(|(depth, _, _)| {
            st.tree_cuts
                .sep
                .should_scan(*depth, st.nodes_processed, cur_work, true)
        })
        .min_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    let Some((depth, _, primal)) = best else {
        return 0;
    };

    let t0 = Timer::start();
    let w0 = crate::work::current();
    let max_add = st
        .cut_cache
        .pool
        .policy()
        .tree_pool_max_reactivate
        .min(rem_slots);
    let select_ctx = TreePoolSelectCtx {
        orig_problem: env.orig_problem,
        map: &st.map,
        lp: &st.lp_epoch.lp,
        primal,
        cur_inc_min_obj: st.inc.min_obj,
        debug_sol: env.debug_sol,
        max_add,
    };
    let chosen = select_tree_pool_cuts(&mut st.cut_cache.pool, &mut st.tree_cuts.sep, &select_ctx);
    st.metrics.telemetry.lp_epochs.tree_pool_scans = st
        .metrics
        .telemetry
        .lp_epochs
        .tree_pool_scans
        .saturating_add(1);
    let added = if chosen.is_empty() {
        0
    } else {
        install_tree_pool_cuts_batched(env, st, chosen)
    };
    let dt = t0.elapsed_s();
    let work_delta = crate::work::current().saturating_sub(w0);
    st.tree_cuts
        .sep
        .record_outcome(*depth, st.nodes_processed, work_delta, added > 0);
    st.metrics.telemetry.lp_epochs.tree_sep_merge_s += dt;
    st.metrics.telemetry.lp_epochs.tree_sep_merge_work = st
        .metrics
        .telemetry
        .lp_epochs
        .tree_sep_merge_work
        .saturating_add(work_delta);
    added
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

    fn run_with_pooled_cut(threads: usize, enable_pool_cuts: bool) -> Option<SearchOutput> {
        let prob = make_reactivate_mip();
        let n = prob.num_vars();
        let map = PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: Vec::new(),
            postsolve_ops: Vec::new(),
        };
        let mut toggles = SolverToggles::default();
        if !enable_pool_cuts {
            toggles.disable(Component::TreePoolCuts);
        }
        let cfg = SearchConfig {
            time_limit_s: 10.0,
            seed: 42,
            threads,
            verbose: false,
            enable_strong_branching: false,
            enable_heuristics: false,
            max_nodes: None,
            allow_submip: false,
            toggles,
            lp_method: crate::lp::LpMethod::Auto,
            shadow_cut_pool: false,
        };
        let sp = SearchProblem {
            orig: &prob,
            reduced: &prob,
            map: &map,
            initial_conflicts: &[],
        };
        let mut trace = TraceLog::default();
        let root_env = RootEnv {
            orig_problem: &prob,
            config: &cfg,
            debug_sol: None,
            budget: Budget::unbounded(),
            obj_is_integral: true,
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
            effective_node_limit: None,
            num_workers: threads,
        };
        let (mut st, root_primal, root_basis, root_obj) =
            TreeState::from_root(*ready, threads, true, &mut trace, None);
        assert!(seed_root_children(
            &env,
            &mut st,
            &root_primal,
            &root_basis,
            root_obj
        ));

        let pooled_cut = Cut {
            cols: (0..n).collect(),
            vals: vec![1.0; n],
            rhs: 3.0,
            efficacy: 0.2,
            norm: (n as f64).sqrt(),
            family: "cmir",
        };
        let _ = st.cut_cache.pool.insert(GlobalCut::global(pooled_cut));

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
        let s_on = run_with_pooled_cut(1, true);
        let s_off = run_with_pooled_cut(1, false);
        let p_a = run_with_pooled_cut(4, true);
        let p_b = run_with_pooled_cut(4, true);
        assert!(s_on.is_some() && s_off.is_some() && p_a.is_some() && p_b.is_some());
        let (Some(s_on), Some(s_off), Some(p_a), Some(p_b)) = (s_on, s_off, p_a, p_b) else {
            return;
        };
        assert_eq!(s_on.status, SolveStatus::Optimal);
        assert_eq!(s_off.status, SolveStatus::Optimal);
        assert_eq!(p_a.status, SolveStatus::Optimal);
        assert_eq!(s_on.primal_bound, s_off.primal_bound);
        assert_eq!(s_on.primal_bound, p_a.primal_bound);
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
        let mut trace = TraceLog::default();
        let root_env = RootEnv {
            orig_problem: &prob,
            config: &cfg,
            debug_sol: None,
            budget: Budget::unbounded(),
            obj_is_integral: true,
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
            effective_node_limit: None,
            num_workers: 1,
        };
        let (mut st, root_primal, root_basis, root_obj) =
            TreeState::from_root(*ready, 1, true, &mut trace, None);
        st.inc.min_obj = Some(root_obj + 5.0);

        let mut lp_sol = LpSolution {
            status: LpStatus::Optimal,
            obj_value: root_obj,
            primal: root_primal,
            reduced_costs: vec![1.0; n],
            row_duals: vec![0.0; st.lp_epoch.lp.num_rows],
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
}
