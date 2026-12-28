//! Deterministic in-tree (B&B node) primal heuristics with continuous work-bounded
//! missing-feasible recovery, productive-LNS reward scheduling, strict work-ratio
//! caps, and immediate post-incumbent 2-opt swap polishing.

use crate::index::NodeId;
use crate::lp::{DualSimplexSolver, LpSolution};
use crate::search::diving::{DIVE_MODE_COEFF_LOCK, try_diving_heuristic, try_rins_dive};
use crate::search::feas_jump::{FeasJumpConfig, FeasJumpInput, try_feasibility_jump_with_bounds};
pub(super) use crate::search::feas_pump::try_feasibility_pump;
use crate::search::heur_schedule::{InTreeHeurState, MissingFeasKind};
use crate::search::heuristics::{HeurCtx, try_rounding_heuristic};
use crate::search::polish::{SwapLpRepair, SwapPolishCtx, polish_binary_2opt};
use crate::search::submip::{
    SubMipOutcome, SubMipReq, relative_gap, try_rens_submip, try_rins_submip_with_target,
};
use crate::search::telemetry::{
    HeurRecordCtx, RecordedHeurOutcome, run_recorded_heuristic,
    run_recorded_submip_heuristic_outcome,
};
use crate::search::types::{IncumbentTracker, gap_closed};
use crate::search::{TreeEnv, TreeState};
use crate::stats::{HeurOutcome, LpTelemetry};
use crate::toggles::Component;

const IN_TREE_FJ_WORK_OPS: u64 = 450_000;
const IN_TREE_FJ_CAP_S: f64 = 0.10;
const POLISH_OPEN_GAP_THRESHOLD: f64 = 0.005;

#[inline]
fn node_pruned(inc: &IncumbentTracker, node_safe_min_dual: f64) -> bool {
    inc.min_obj()
        .is_some_and(|best_min| gap_closed(best_min, node_safe_min_dual))
}

#[inline]
fn current_global_min_dual(st: &TreeState<'_, '_>, node_safe_min_dual: f64) -> f64 {
    let tree_min = st.open_nodes.peek().map_or(node_safe_min_dual, |top| {
        top.dual_bound.min(node_safe_min_dual)
    });
    tree_min.max(st.root_min_dual)
}

#[inline]
fn budget_allows(env: &TreeEnv<'_>, st: &TreeState<'_, '_>, min_rem_s: f64) -> bool {
    env.budget.remaining_secs() > min_rem_s && !env.budget.lp_iters_exceeded(st.metrics.lp_iters)
}

struct NodeHeurInput<'a> {
    node_id: NodeId,
    safe_min_dual: f64,
    lp_sol: &'a LpSolution,
}

/// Runs periodic and post-incumbent node-level heuristics in serial B&B.
/// Returns `true` if the node is now pruned by bound.
pub(super) fn run_serial_node_heuristics(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    node_id: NodeId,
    safe_min_dual: f64,
    lp_sol: &LpSolution,
) -> bool {
    let n = NodeHeurInput {
        node_id,
        safe_min_dual,
        lp_sol,
    };
    if run_node_rounding(env, st, &n) {
        return true;
    }
    if st.inc.min_obj().is_none() && run_missing_feas_rotation(env, st, &n) {
        return true;
    }
    if env.config.allow_submip && run_post_incumbent_improvement(env, st, &n) {
        return true;
    }
    if env.config.allow_submip && run_serial_node_lns(env, st, &n) {
        return true;
    }
    env.config.allow_submip && run_post_incumbent_improvement(env, st, &n)
}

fn tree_heur_ctx(st: &TreeState<'_, '_>, node_safe_min_dual: f64) -> HeurRecordCtx {
    let min_dual = current_global_min_dual(st, node_safe_min_dual);
    let dual = min_dual.is_finite().then(|| st.lp().to_orig_obj(min_dual));
    HeurRecordCtx::tree(st.inc.orig_obj(), dual, st.pruned_tree_weight)
}

fn run_node_heur_with_ctx<F>(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    comp_src: (Component, &str),
    n: &NodeHeurInput<'_>,
    opts: (f64, u64, Option<f64>, u64),
    f: F,
) -> bool
where
    F: FnOnce(&HeurCtx<'_>, &mut DualSimplexSolver, &mut u64) -> Option<(f64, Vec<f64>)>,
{
    let (comp, src) = comp_src;
    let (cap_s, seed, best_min_obj, max_repair_iters) = opts;
    let hctx = tree_heur_ctx(st, n.safe_min_dual);
    run_recorded_heuristic(
        comp,
        env.config.toggles.is_enabled(comp),
        hctx,
        &mut st.metrics,
        |iters| {
            let ctx = HeurCtx {
                orig_problem: env.orig_problem,
                reduced: &st.reduced,
                map: &st.map,
                lp: &st.lp_epoch.lp,
                cur_lb: &st.node_lb,
                cur_ub: &st.node_ub,
                lp_primal: &n.lp_sol.primal,
                basis: &n.lp_sol.basis,
                down_locks: &st.down_locks,
                up_locks: &st.up_locks,
                budget: env.budget.sub_budget(cap_s),
                seed,
                best_min_obj,
                max_repair_iters,
            };
            f(&ctx, &mut st.lp_solver, iters)
        },
        |sol| {
            st.inc
                .try_accept_obj(env.orig_problem, sol, n.node_id, src, env.budget, st.trace)
        },
    )
}

fn run_node_submip<F>(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    comp: Component,
    n: &NodeHeurInput<'_>,
    opts: (bool, u64, f64, u64),
    f: F,
) -> RecordedHeurOutcome
where
    F: FnOnce(&SubMipReq<'_>, &mut u64, &mut LpTelemetry) -> SubMipOutcome,
{
    let (use_node_bounds, max_nodes, cap_s, seed) = opts;
    let src = format!("tree:{}", comp.as_str());
    let mut sub_lp = LpTelemetry::default();
    let hctx = tree_heur_ctx(st, n.safe_min_dual);
    let recorded = run_recorded_submip_heuristic_outcome(
        comp,
        env.config.toggles.is_enabled(comp),
        hctx,
        &mut st.metrics,
        |iters| {
            let (cur_lb, cur_ub) = if use_node_bounds {
                (&st.node_lb[..], &st.node_ub[..])
            } else {
                (&st.root_lb[..], &st.root_ub[..])
            };
            let req = SubMipReq {
                orig_problem: env.orig_problem,
                reduced: &st.reduced,
                map: &st.map,
                cur_lb,
                cur_ub,
                lp_primal: &n.lp_sol.primal,
                lp_reduced_costs: Some(&n.lp_sol.reduced_costs),
                max_nodes,
                budget: env.budget.sub_budget(cap_s),
                seed,
                toggles: &env.config.toggles,
            };
            f(&req, iters, &mut sub_lp)
        },
        |sol| {
            st.inc
                .try_accept_obj(env.orig_problem, sol, n.node_id, &src, env.budget, st.trace)
        },
    );
    st.metrics.telemetry.lp.merge(&sub_lp);
    recorded
}

fn run_node_rounding(env: &TreeEnv<'_>, st: &mut TreeState<'_, '_>, n: &NodeHeurInput<'_>) -> bool {
    let no_inc = st.inc.min_obj().is_none();
    let ms = st
        .nodes_processed
        .is_multiple_of(if no_inc { 8 } else { 32 });
    let ratio = if no_inc { 10 } else { 25 };
    if !st.heur.work_ok(
        st.metrics.lp_iters,
        ms,
        &st.heur.round,
        (ratio, 500),
        !no_inc,
    ) || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        return false;
    }
    let opts = (
        0.05,
        env.config.seed.wrapping_add(st.nodes_processed),
        st.inc.min_obj(),
        if no_inc { 800 } else { 250 },
    );
    let (has_cont, before) = (st.has_continuous, st.metrics.lp_iters);
    let imp = run_node_heur_with_ctx(
        env,
        st,
        (Component::Rounding, "tree:rounding"),
        n,
        opts,
        |ctx, s, iters| try_rounding_heuristic(ctx, s, has_cont, iters),
    );
    st.heur.round.lp_iters += st.metrics.lp_iters.saturating_sub(before);
    let delta = if st.inc.min_obj().is_none() {
        1_500
    } else {
        4_000
    };
    st.heur.round.next_lp_iters = st.metrics.lp_iters.saturating_add(delta);
    imp && node_pruned(&st.inc, n.safe_min_dual)
}
/// Continuously rotates across Diving, Objective/Pure Feasibility Pump, Compact RENS,
/// and Feasibility Jump while no incumbent exists, strictly bounded by the 18% LP-iter
/// aggregate work-ratio cap and deterministic LP-iteration spacing.
fn run_missing_feas_rotation(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    n: &NodeHeurInput<'_>,
) -> bool {
    if !st
        .heur
        .missing_feas_ready(st.metrics.lp_iters, st.nodes_processed)
        || !budget_allows(env, st, 0.20)
    {
        return false;
    }
    for offset in 0..4u32 {
        if !budget_allows(env, st, 0.20) {
            break;
        }
        let kind = st.heur.missing_feas_kind(offset);
        if matches!(kind, MissingFeasKind::Rens | MissingFeasKind::FeasJump)
            && !env.config.allow_submip
        {
            continue;
        }
        let (imp, did_work) = exec_missing_feas_strategy(env, st, n, kind);
        if imp {
            st.heur
                .record_missing_feas_round(st.metrics.lp_iters, offset + 1);
            return node_pruned(&st.inc, n.safe_min_dual);
        }
        if did_work {
            st.heur
                .record_missing_feas_round(st.metrics.lp_iters, offset + 1);
            return false;
        }
    }
    st.heur.record_missing_feas_round(st.metrics.lp_iters, 1);
    false
}

fn exec_missing_feas_dive_or_fp(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    n: &NodeHeurInput<'_>,
    rem: f64,
    is_dive: bool,
) -> Option<bool> {
    let slot = if is_dive {
        &mut st.heur.dive
    } else {
        &mut st.heur.fp
    };
    if !InTreeHeurState::missing_feas_slot_ready(slot, st.metrics.lp_iters) {
        return None;
    }
    let idx = slot.calls;
    slot.calls = idx.saturating_add(1);
    let imp = if is_dive {
        let mode = InTreeHeurState::dive_mode_for_call(idx);
        let steps = if mode == DIVE_MODE_COEFF_LOCK {
            260
        } else {
            140
        };
        let seed = InTreeHeurState::mix_seed(env.config.seed, 0, st.nodes_processed, idx, (17, 97));
        let opts = ((rem * 0.05).min(0.18), seed, None, 800);
        run_node_heur_with_ctx(
            env,
            st,
            (Component::Diving, "tree:diving"),
            n,
            opts,
            |ctx, s, it| try_diving_heuristic(ctx, s, mode, steps, it),
        )
    } else {
        let seed =
            InTreeHeurState::mix_seed(env.config.seed, 919, st.nodes_processed, idx, (19, 53));
        let opts = ((rem * 0.06).min(0.24), seed, None, 800);
        run_node_heur_with_ctx(
            env,
            st,
            (Component::Diving, "tree:feas_pump"),
            n,
            opts,
            |ctx, s, it| try_feasibility_pump(ctx, s, 30, it),
        )
    };
    let slot_after = if is_dive {
        &mut st.heur.dive
    } else {
        &mut st.heur.fp
    };
    InTreeHeurState::record_missing_feas_slot_outcome(slot_after, st.metrics.lp_iters, imp);
    Some(imp)
}

fn exec_missing_feas_strategy(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    n: &NodeHeurInput<'_>,
    kind: MissingFeasKind,
) -> (bool, bool) {
    let before = st.metrics.lp_iters;
    let rem = env.budget.remaining_secs();
    let (imp, lp_slot, always_work) = match kind {
        MissingFeasKind::Dive => {
            let Some(imp) = exec_missing_feas_dive_or_fp(env, st, n, rem, true) else {
                return (false, false);
            };
            (imp, &mut st.heur.dive.lp_iters, false)
        }
        MissingFeasKind::FeasPump => {
            let Some(imp) = exec_missing_feas_dive_or_fp(env, st, n, rem, false) else {
                return (false, false);
            };
            (imp, &mut st.heur.fp.lp_iters, false)
        }
        MissingFeasKind::Rens => {
            let idx = st.heur.rens.calls;
            st.heur.rens.calls = idx.saturating_add(1);
            let seed =
                InTreeHeurState::mix_seed(env.config.seed, 503, st.nodes_processed, idx, (13, 71));
            let opts = (true, 55, (rem * 0.08).min(0.28), seed);
            let imp = run_node_submip(env, st, Component::Rens, n, opts, try_rens_submip).improved;
            (imp, &mut st.heur.rens.lp_iters, false)
        }
        MissingFeasKind::FeasJump => {
            let idx = st.heur.fj.calls;
            st.heur.fj.calls = idx.saturating_add(1);
            let seed =
                InTreeHeurState::mix_seed(env.config.seed, 733, st.nodes_processed, idx, (31, 67));
            let opts = ((rem * 0.04).min(IN_TREE_FJ_CAP_S), seed, None, 0);
            let imp = run_node_heur_with_ctx(
                env,
                st,
                (Component::FeasJump, "tree:feas_jump"),
                n,
                opts,
                |ctx, s, it| {
                    let input = FeasJumpInput {
                        orig_problem: ctx.orig_problem,
                        reduced: ctx.reduced,
                        map: ctx.map,
                        lp: ctx.lp,
                        cur_lb: ctx.cur_lb,
                        cur_ub: ctx.cur_ub,
                        lp_seed: Some(ctx.lp_primal),
                        cfg: FeasJumpConfig {
                            max_work_ops: IN_TREE_FJ_WORK_OPS,
                            budget: ctx.budget,
                            seed: ctx.seed,
                            best_min_obj: None,
                        },
                    };
                    try_feasibility_jump_with_bounds(&input, Some(s), it)
                },
            );
            (
                imp,
                &mut st.heur.fj.lp_iters,
                env.config.toggles.is_enabled(Component::FeasJump),
            )
        }
    };
    let delta = st.metrics.lp_iters.saturating_sub(before);
    *lp_slot = lp_slot.saturating_add(delta);
    (imp, always_work || delta > 0)
}

fn run_post_incumbent_swap_polish(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    n: &NodeHeurInput<'_>,
) -> bool {
    let Some(inc_sol) = st.inc.clone_orig_sol() else {
        return false;
    };
    if !budget_allows(env, st, 0.08) {
        return false;
    }
    let has_cont = st.has_continuous;
    let before = st.metrics.lp_iters;
    let seed = env.config.seed.wrapping_add(613 + st.nodes_processed * 17);
    let hctx = tree_heur_ctx(st, n.safe_min_dual);
    let imp_swap = run_recorded_heuristic(
        Component::Polish2Opt,
        env.config.toggles.is_enabled(Component::Polish2Opt),
        hctx,
        &mut st.metrics,
        |iters| {
            let sctx = SwapPolishCtx {
                orig_problem: env.orig_problem,
                reduced: &st.reduced,
                map: &st.map,
                lp: &st.lp_epoch.lp,
                cur_lb: &st.root_lb,
                cur_ub: &st.root_ub,
                inc_orig_sol: &inc_sol,
                budget: env.budget.sub_budget(0.08),
                seed,
            };
            if has_cont {
                let mut rep = SwapLpRepair {
                    solver: &mut st.lp_solver,
                    basis: None,
                    reduced_costs: None,
                    max_repair_calls: 20,
                    repair_iter_cap: 150,
                };
                polish_binary_2opt(&sctx, Some(&mut rep), iters)
            } else {
                polish_binary_2opt(&sctx, None, iters)
            }
        },
        |sol| {
            st.inc.try_accept_obj(
                env.orig_problem,
                sol,
                n.node_id,
                "tree:polish_2opt",
                env.budget,
                st.trace,
            )
        },
    );
    st.heur.swap_polish_lp_iters += st.metrics.lp_iters.saturating_sub(before);
    if imp_swap {
        st.heur.last_polish_inc_obj = st.inc.min_obj();
        return node_pruned(&st.inc, n.safe_min_dual);
    }
    false
}

/// Immediate post-incumbent 2-opt binary swap polishing triggered right after a new
/// verified incumbent is accepted while open gap exceeds 0.5%.
fn run_post_incumbent_improvement(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    n: &NodeHeurInput<'_>,
) -> bool {
    let Some(best_min) = st.inc.min_obj() else {
        return false;
    };
    if st.heur.last_polish_inc_obj == Some(best_min) {
        return false;
    }
    st.heur.last_polish_inc_obj = Some(best_min);

    let global_dual = current_global_min_dual(st, n.safe_min_dual);
    if relative_gap(best_min, global_dual) <= POLISH_OPEN_GAP_THRESHOLD {
        return false;
    }
    run_post_incumbent_swap_polish(env, st, n)
}

fn run_periodic_rins_submip(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    n: &NodeHeurInput<'_>,
    global_dual: f64,
    open_gap: f64,
) -> bool {
    let submip_ms = matches!(
        st.nodes_processed,
        256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384
    );
    if !budget_allows(env, st, 0.20)
        || !st.heur.lns_ready(
            st.metrics.lp_iters,
            submip_ms,
            &st.heur.rins_submip,
            open_gap,
        )
    {
        return false;
    }
    let adaptive = env.config.allow_submip
        && env
            .config
            .toggles
            .is_enabled(Component::HeurAdaptiveFixRate);
    let rins_enabled = env.config.toggles.is_enabled(Component::RinsSubmip);
    let slow = st
        .heur
        .is_slow_node(st.metrics.lp_iters, st.nodes_processed);
    let max_passes = if slow { 3usize } else { 1 };
    let (mut pass, mut compact_retries) = (0usize, 0u8);
    while pass < max_passes {
        let (Some(cur_best), Some(inc_sol)) = (st.inc.min_obj(), st.inc.clone_orig_sol()) else {
            return false;
        };
        if pass > 0
            && (relative_gap(cur_best, global_dual) <= 0.02
                || !budget_allows(env, st, 0.25)
                || !st.heur.within_global_work_cap(st.metrics.lp_iters, true)
                || !st.heur.within_lns_work_cap(st.metrics.lp_iters))
        {
            break;
        }
        let (max_nodes, cap_lim) = if st.heur.rins_submip.is_productive() {
            (110, 0.28)
        } else {
            (80, 0.22)
        };
        let cap_s = (env.budget.remaining_secs() * 0.08).min(cap_lim);
        let seed = InTreeHeurState::mix_seed(
            env.config.seed,
            0,
            st.nodes_processed,
            st.heur
                .rins_submip
                .calls
                .wrapping_add(u32::from(compact_retries)),
            (31, 101),
        );
        let before = st.metrics.lp_iters;
        let opts = (false, max_nodes, cap_s, seed);
        let target = adaptive
            .then(|| st.heur.rins_fix_adapter.target())
            .flatten();
        let res = run_node_submip(env, st, Component::RinsSubmip, n, opts, |req, it, tel| {
            try_rins_submip_with_target(req, &inc_sol, target, it, tel)
        });
        if adaptive && rins_enabled {
            st.heur
                .rins_fix_adapter
                .record_outcome(res.outcome, res.fixing_rate_pct);
            if !res.improved
                && res.outcome == HeurOutcome::CompactCapExceeded
                && compact_retries < 1
            {
                compact_retries += 1;
                continue;
            }
        }
        let delta_lp = st.metrics.lp_iters.saturating_sub(before);
        InTreeHeurState::record_lns_outcome(
            &mut st.heur.rins_submip,
            st.metrics.lp_iters,
            delta_lp,
            res.improved,
            delta_lp == 0 && !res.improved,
            slow,
        );
        if !res.improved {
            break;
        }
        st.heur
            .sync_new_incumbent(st.inc.min_obj(), st.metrics.lp_iters);
        if node_pruned(&st.inc, n.safe_min_dual) {
            return true;
        }
        pass += 1;
    }
    false
}

fn run_serial_node_lns(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    n: &NodeHeurInput<'_>,
) -> bool {
    let Some(best_min) = st.inc.min_obj() else {
        return false;
    };
    st.heur
        .sync_new_incumbent(Some(best_min), st.metrics.lp_iters);
    let global_dual = current_global_min_dual(st, n.safe_min_dual);
    let open_gap = relative_gap(best_min, global_dual);
    if run_periodic_rins_submip(env, st, n, global_dual, open_gap) {
        return true;
    }

    let dive_ms = st.nodes_processed.is_multiple_of(256);
    if st.heur.rins_dive.zero_yield < 2
        && st.heur.work_ok(
            st.metrics.lp_iters,
            dive_ms,
            &st.heur.rins_dive,
            (25, 1_000),
            true,
        )
        && let Some(inc_sol2) = st.inc.clone_orig_sol()
        && budget_allows(env, st, 0.20)
    {
        let opts = (
            0.12,
            env.config.seed.wrapping_add(st.nodes_processed),
            st.inc.min_obj(),
            250,
        );
        let before = st.metrics.lp_iters;
        let imp = run_node_heur_with_ctx(
            env,
            st,
            (Component::RinsDive, "tree:rins_dive"),
            n,
            opts,
            |ctx, s, iters| try_rins_dive(ctx, s, &inc_sol2, iters),
        );
        st.heur.rins_dive.lp_iters += st.metrics.lp_iters.saturating_sub(before);
        st.heur.rins_dive.next_lp_iters = st.metrics.lp_iters.saturating_add(5_000);
        if imp {
            st.heur
                .sync_new_incumbent(st.inc.min_obj(), st.metrics.lp_iters);
            return node_pruned(&st.inc, n.safe_min_dual);
        }
        st.heur.rins_dive.zero_yield = st.heur.rins_dive.zero_yield.saturating_add(1);
    }
    false
}
