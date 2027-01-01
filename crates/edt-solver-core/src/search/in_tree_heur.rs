//! Deterministic in-tree (B&B node) primal heuristics with continuous work-bounded
//! missing-feasible recovery, productive-LNS reward scheduling, strict work-ratio
//! caps, and immediate post-incumbent 2-opt swap polishing.

use crate::budget::Budget;
use crate::index::NodeId;
use crate::lp::{DualSimplexSolver, LpSolution};
use crate::search::diving::try_rins_dive;
use crate::search::diving::{DiveMode, try_diving_heuristic};
use crate::search::feas_jump::{FeasJumpConfig, FeasJumpInput, try_feasibility_jump_with_bounds};
use crate::search::heur_schedule::{InTreeHeurState, MissingFeasKind};
use crate::search::heur_schedule::{STAGNANT_LNS_MIN_GAP, STAGNANT_LNS_MIN_NODES};
use crate::search::heuristics::{HeurCtx, try_rounding_heuristic};
use crate::search::polish::{SwapLpRepair, SwapPolishCtx, polish_binary_2opt};
use crate::search::submip::FixRateAdapter;
use crate::search::submip::{
    SubMipBudgetMode, SubMipOutcome, SubMipReq, relative_gap, try_rens_submip,
};
use crate::search::submip::{try_crossover_submip, try_rins_submip_with_target};
use crate::search::telemetry::{
    HeurRecordCtx, RecordedHeurOutcome, run_recorded_heuristic, run_recorded_named_heuristic,
    run_recorded_submip_heuristic_outcome,
};
use crate::search::types::IncumbentTracker;
use crate::search::{TreeEnv, TreeState};
use crate::stats::HeurOutcome;
use crate::stats::LpTelemetry;
use crate::toggles::Component;

pub(super) use crate::search::feas_pump::try_feasibility_pump;

const IN_TREE_FJ_WORK_OPS: u64 = 450_000;
const IN_TREE_DIVE_WORK_CAP: u64 = 4_000_000;
const IN_TREE_DIVE_LP_CAP: u64 = 3_000;
const IN_TREE_FP_WORK_CAP: u64 = 4_000_000;
const IN_TREE_FP_LP_CAP: u64 = 4_000;
const POLISH_OPEN_GAP_THRESHOLD: f64 = 0.005;
const ROUND_DEAD_REPAIR_MISS_LIMIT: u8 = 16;

#[inline]
pub(super) fn node_pruned(inc: &IncumbentTracker, node_safe_min_dual: f64) -> bool {
    inc.bound_fathoms(node_safe_min_dual)
}

#[inline]
fn current_global_min_dual(st: &TreeState<'_, '_>, node_safe_min_dual: f64) -> f64 {
    let tree_min = st.open_nodes.peek().map_or(node_safe_min_dual, |top| {
        top.dual_bound.min(node_safe_min_dual)
    });
    tree_min.max(st.root_min_dual)
}

#[inline]
pub(super) fn budget_allows(env: &TreeEnv<'_>, st: &TreeState<'_, '_>) -> bool {
    !env.budget.is_stopped() && !env.budget.lp_iters_exceeded(st.metrics.lp_iters)
}

pub(super) struct NodeHeurInput<'a> {
    pub(super) node_id: NodeId,
    pub(super) safe_min_dual: f64,
    pub(super) lp_sol: &'a LpSolution,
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
    if st.inc.min_obj().is_some() && run_serial_node_lns(env, st, &n) {
        return true;
    }
    env.config.allow_submip && run_post_incumbent_improvement(env, st, &n)
}

fn tree_heur_ctx(st: &TreeState<'_, '_>, node_safe_min_dual: f64) -> HeurRecordCtx {
    let min_dual = current_global_min_dual(st, node_safe_min_dual);
    let dual = min_dual.is_finite().then(|| st.lp().to_orig_obj(min_dual));
    HeurRecordCtx::tree(st.inc.orig_obj(), dual, st.pruned_tree_weight)
}

pub(super) fn run_node_heur_with_ctx<F>(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    comp_src: (Component, &str),
    n: &NodeHeurInput<'_>,
    opts: (Budget, u64, Option<f64>, u64),
    f: F,
) -> bool
where
    F: FnOnce(&HeurCtx<'_>, &mut DualSimplexSolver, &mut u64) -> Option<(f64, Vec<f64>)>,
{
    let (comp, src) = comp_src;
    run_node_heur_with_ctx_named(env, st, (comp, comp.as_str(), src), n, opts, f)
}

fn run_node_heur_with_ctx_named<F>(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    comp_src: (Component, &str, &str),
    n: &NodeHeurInput<'_>,
    opts: (Budget, u64, Option<f64>, u64),
    f: F,
) -> bool
where
    F: FnOnce(&HeurCtx<'_>, &mut DualSimplexSolver, &mut u64) -> Option<(f64, Vec<f64>)>,
{
    let (comp, tel_name, src) = comp_src;
    let (budget, seed, best_min_obj, max_repair_iters) = opts;
    let hctx = tree_heur_ctx(st, n.safe_min_dual);
    run_recorded_named_heuristic(
        tel_name,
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
                budget,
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

#[derive(Clone, Copy)]
pub(super) struct NodeSubMipOpts {
    pub(super) use_node_bounds: bool,
    pub(super) max_nodes: u64,
    pub(super) max_lp_iters: Option<u64>,
    pub(super) budget_mode: SubMipBudgetMode,
    pub(super) seed: u64,
}

pub(super) fn run_node_submip<F>(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    comp: Component,
    n: &NodeHeurInput<'_>,
    opts: NodeSubMipOpts,
    f: F,
) -> RecordedHeurOutcome
where
    F: FnOnce(&SubMipReq<'_>, &mut u64, &mut LpTelemetry) -> SubMipOutcome,
{
    let src = format!("tree:{}", comp.as_str());
    let mut sub_lp = LpTelemetry::default();
    let hctx = tree_heur_ctx(st, n.safe_min_dual);
    let primal_cutoff = (comp != Component::Rens)
        .then(|| st.inc.orig_obj())
        .flatten();
    let recorded = run_recorded_submip_heuristic_outcome(
        comp,
        env.config.toggles.is_enabled(comp),
        hctx,
        &mut st.metrics,
        |iters| {
            let (cur_lb, cur_ub) = if opts.use_node_bounds {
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
                max_nodes: opts.max_nodes,
                max_lp_iters: opts.max_lp_iters,
                budget_mode: opts.budget_mode,
                budget: env.budget.sub_budget(f64::INFINITY),
                seed: opts.seed,
                toggles: &env.config.toggles,
                root_lp_iters: st.heur.root_lp_iters,
                primal_cutoff,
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
    if !env.config.toggles.is_enabled(Component::Rounding) {
        return false;
    }
    let no_inc = st.inc.min_obj().is_none();
    let dead_repairs = st.has_continuous
        && st.heur.round.improved_calls == 0
        && st.heur.round.zero_yield >= ROUND_DEAD_REPAIR_MISS_LIMIT;
    let ms = st.nodes_processed.is_multiple_of(if dead_repairs {
        128
    } else if no_inc {
        8
    } else {
        32
    });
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
    let call_idx = st.heur.round.calls;
    st.heur.round.calls = call_idx.saturating_add(1);
    let max_repair_iters = if dead_repairs {
        if call_idx.is_multiple_of(16) { 100 } else { 0 }
    } else if no_inc {
        800
    } else {
        250
    };
    let opts = (
        env.budget.sub_budget(f64::INFINITY),
        env.config.seed.wrapping_add(st.nodes_processed),
        st.inc.min_obj(),
        max_repair_iters,
    );
    let (has_cont, before) = (st.has_continuous, st.metrics.lp_iters);
    let imp = run_node_heur_with_ctx(
        env,
        st,
        (Component::Rounding, "tree:rounding"),
        n,
        opts,
        |ctx, s, iters| try_rounding_heuristic(ctx, s, has_cont, false, iters),
    );
    let delta_lp = st.metrics.lp_iters.saturating_sub(before);
    st.heur.round.lp_iters += delta_lp;
    if imp {
        st.heur.round.improved_calls = st.heur.round.improved_calls.saturating_add(1);
        st.heur.round.zero_yield = 0;
    } else if has_cont && max_repair_iters > 0 && delta_lp > 0 {
        st.heur.round.zero_yield = st.heur.round.zero_yield.saturating_add(1);
    }
    let now_dead = has_cont
        && st.heur.round.improved_calls == 0
        && st.heur.round.zero_yield >= ROUND_DEAD_REPAIR_MISS_LIMIT;
    let delta = if now_dead {
        16_000
    } else if st.inc.min_obj().is_none() {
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
        || !budget_allows(env, st)
    {
        return false;
    }
    for offset in 0..4u32 {
        if !budget_allows(env, st) {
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
    is_dive: bool,
) -> Option<bool> {
    if !env.config.toggles.is_enabled(Component::Diving) {
        return None;
    }
    let rem_global = st.heur.remaining_global_heur_lp_iters(st.metrics.lp_iters);
    if rem_global == 0 {
        return None;
    }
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
        let steps = if mode == DiveMode::CoeffLock {
            260
        } else {
            140
        };
        let seed = InTreeHeurState::mix_seed(env.config.seed, 0, st.nodes_processed, idx, (17, 97));
        let budget = env
            .budget
            .sub_budget_with_lp_limit(
                f64::INFINITY,
                st.metrics.lp_iters,
                rem_global.min(IN_TREE_DIVE_LP_CAP),
            )
            .sub_budget_with_work(f64::INFINITY, IN_TREE_DIVE_WORK_CAP);
        let _work_guard = crate::work::WorkStopGuard::new(IN_TREE_DIVE_WORK_CAP);
        let opts = (budget, seed, None, 800);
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
        let budget = env
            .budget
            .sub_budget_with_lp_limit(
                f64::INFINITY,
                st.metrics.lp_iters,
                rem_global.min(IN_TREE_FP_LP_CAP),
            )
            .sub_budget_with_work(f64::INFINITY, IN_TREE_FP_WORK_CAP);
        let _work_guard = crate::work::WorkStopGuard::new(IN_TREE_FP_WORK_CAP);
        let opts = (budget, seed, None, 800);
        run_node_heur_with_ctx_named(
            env,
            st,
            (Component::Diving, "feas_pump", "tree:feas_pump"),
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
    let (imp, lp_slot, always_work) = match kind {
        MissingFeasKind::Dive => {
            let Some(imp) = exec_missing_feas_dive_or_fp(env, st, n, true) else {
                return (false, false);
            };
            (imp, &mut st.heur.dive.lp_iters, false)
        }
        MissingFeasKind::FeasPump => {
            let Some(imp) = exec_missing_feas_dive_or_fp(env, st, n, false) else {
                return (false, false);
            };
            (imp, &mut st.heur.fp.lp_iters, false)
        }
        MissingFeasKind::Rens => {
            if !env.config.toggles.is_enabled(Component::Rens)
                || !InTreeHeurState::missing_feas_slot_ready(&st.heur.rens, st.metrics.lp_iters)
            {
                return (false, false);
            }
            let rem_global = st.heur.remaining_global_heur_lp_iters(st.metrics.lp_iters);
            if rem_global == 0 {
                return (false, false);
            }
            let idx = st.heur.rens.calls;
            st.heur.rens.calls = idx.saturating_add(1);
            let seed =
                InTreeHeurState::mix_seed(env.config.seed, 503, st.nodes_processed, idx, (13, 71));
            let opts = NodeSubMipOpts {
                use_node_bounds: true,
                max_nodes: 80,
                max_lp_iters: Some(rem_global),
                budget_mode: SubMipBudgetMode::Standard,
                seed,
            };
            let res = run_node_submip(env, st, Component::Rens, n, opts, try_rens_submip);
            InTreeHeurState::record_missing_feas_slot_outcome(
                &mut st.heur.rens,
                st.metrics.lp_iters,
                res.improved,
            );
            (res.improved, &mut st.heur.rens.lp_iters, false)
        }
        MissingFeasKind::FeasJump => {
            if !env.config.toggles.is_enabled(Component::FeasJump) {
                return (false, false);
            }
            let idx = st.heur.fj.calls;
            st.heur.fj.calls = idx.saturating_add(1);
            let seed =
                InTreeHeurState::mix_seed(env.config.seed, 733, st.nodes_processed, idx, (31, 67));
            let budget = env
                .budget
                .sub_budget_with_work(f64::INFINITY, IN_TREE_FJ_WORK_OPS);
            let opts = (budget, seed, None, 0);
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
            (imp, &mut st.heur.fj.lp_iters, true)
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
    if !env.config.toggles.is_enabled(Component::Polish2Opt) {
        return false;
    }
    let Some(inc_sol) = st.inc.clone_orig_sol() else {
        return false;
    };
    if !budget_allows(env, st) {
        return false;
    }
    let has_cont = st.has_continuous;
    let polish_budget = if has_cont {
        let rem_lns = st.heur.remaining_lns_lp_iters(st.metrics.lp_iters);
        if rem_lns == 0 {
            return false;
        }
        env.budget
            .sub_budget_with_lp_limit(f64::INFINITY, st.metrics.lp_iters, rem_lns)
    } else {
        env.budget.sub_budget(f64::INFINITY)
    };
    let before = st.metrics.lp_iters;
    let seed = env.config.seed.wrapping_add(613 + st.nodes_processed * 17);
    let hctx = tree_heur_ctx(st, n.safe_min_dual);
    let imp_swap = run_recorded_heuristic(
        Component::Polish2Opt,
        true,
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
                budget: polish_budget,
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
    if !env.config.toggles.is_enabled(Component::Polish2Opt) {
        return false;
    }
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

fn run_serial_node_lns(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    n: &NodeHeurInput<'_>,
) -> bool {
    if !env.config.allow_submip {
        return false;
    }
    let Some(best_min) = st.inc.min_obj() else {
        return false;
    };
    st.heur
        .sync_new_incumbent(Some(best_min), st.metrics.lp_iters);
    let global_dual = current_global_min_dual(st, n.safe_min_dual);
    let open_gap = relative_gap(best_min, global_dual);
    run_periodic_lns_and_rins(env, st, n, global_dual, open_gap)
}

/// Runs periodic RINS / Crossover sub-MIP LNS (unblocked on small-gap stagnant dual bounds)
/// and RINS dive. Returns `true` if the current node is pruned by a new incumbent.
pub(super) fn run_periodic_lns_and_rins(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    n: &NodeHeurInput<'_>,
    global_dual: f64,
    open_gap: f64,
) -> bool {
    if run_periodic_rins_or_crossover(env, st, n, global_dual, open_gap) {
        return true;
    }
    if !env.config.toggles.is_enabled(Component::RinsDive) {
        return false;
    }
    let dive_ms = st.nodes_processed.is_multiple_of(256);
    let rem_global = st.heur.remaining_global_heur_lp_iters(st.metrics.lp_iters);
    if rem_global > 0
        && st.heur.rins_dive.zero_yield < 2
        && st.heur.work_ok(
            st.metrics.lp_iters,
            dive_ms,
            &st.heur.rins_dive,
            (25, 1_000),
            true,
        )
        && let Some(inc_sol2) = st.inc.clone_orig_sol()
        && budget_allows(env, st)
    {
        let dive_budget =
            env.budget
                .sub_budget_with_lp_limit(f64::INFINITY, st.metrics.lp_iters, rem_global);
        let opts = (
            dive_budget,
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

fn run_lns_candidate_submip(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    n: &NodeHeurInput<'_>,
    opts: NodeSubMipOpts,
    inc_sol: &[f64],
    flags: (bool, bool),
) -> (crate::search::telemetry::RecordedHeurOutcome, bool) {
    let (adaptive, try_crossover) = flags;
    if try_crossover
        && let Some((inc_a, inc_b)) = st
            .inc
            .clone_crossover_pair(st.heur.crossover_calls as usize)
    {
        st.heur.crossover_calls = st.heur.crossover_calls.saturating_add(1);
        let xres = run_node_submip(env, st, Component::RinsSubmip, n, opts, |req, it, tel| {
            try_crossover_submip(req, &inc_a, &inc_b, it, tel)
        });
        if xres.outcome != HeurOutcome::SkippedNoDisagreement {
            return (xres, true);
        }
    }
    let target = adaptive
        .then(|| st.heur.rins_fix_adapter.target())
        .flatten();
    let allow_wider = adaptive && st.heur.rins_fix_adapter.can_unfix_below_natural();
    let diversify_streak = if adaptive {
        st.heur.rins_fix_adapter.tight_stall_streak()
    } else {
        0
    };
    let res = run_node_submip(env, st, Component::RinsSubmip, n, opts, |req, it, tel| {
        try_rins_submip_with_target(req, inc_sol, target, allow_wider, diversify_streak, it, tel)
    });
    (res, false)
}

#[inline]
fn should_try_crossover(st: &TreeState<'_, '_>, pass: usize, compact_retries: u8) -> bool {
    pass == 0
        && compact_retries == 0
        && st.inc.pool_len() >= 2
        && !st.heur.rins_submip.is_productive()
        && st.heur.rins_submip.zero_yield >= 2
        && st.heur.rins_submip.calls % 4 == 3
}

fn build_lns_pass_opts(
    env: &TreeEnv<'_>,
    st: &TreeState<'_, '_>,
    compact_retries: u8,
    rem_lns_lp: u64,
    stagnant: bool,
) -> NodeSubMipOpts {
    let productive = st.heur.rins_submip.is_productive();
    let (max_nodes, budget_mode) = match (productive, stagnant) {
        (true, true) => (260, SubMipBudgetMode::Expanded),
        (false, true) => (200, SubMipBudgetMode::Expanded),
        (true, false) => (150, SubMipBudgetMode::Expanded),
        (false, false) => (90, SubMipBudgetMode::Standard),
    };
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
    NodeSubMipOpts {
        use_node_bounds: false,
        max_nodes,
        max_lp_iters: Some(rem_lns_lp),
        budget_mode,
        seed,
    }
}

fn run_periodic_rins_or_crossover(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    n: &NodeHeurInput<'_>,
    global_dual: f64,
    open_gap: f64,
) -> bool {
    if !env.config.toggles.is_enabled(Component::RinsSubmip) {
        return false;
    }
    let dual_stagnant = st.dual_stagnation.stagnant_nodes(st.nodes_processed);
    let stagnant = dual_stagnant >= STAGNANT_LNS_MIN_NODES && open_gap > STAGNANT_LNS_MIN_GAP;
    let submip_ms =
        matches!(
            st.nodes_processed,
            256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384
        ) || (stagnant && st.nodes_processed > 16384 && st.nodes_processed.is_multiple_of(16384));
    if !budget_allows(env, st)
        || !st.heur.lns_ready(
            st.metrics.lp_iters,
            submip_ms,
            &st.heur.rins_submip,
            open_gap,
            dual_stagnant,
        )
    {
        return false;
    }
    let adaptive = env.config.allow_submip
        && env
            .config
            .toggles
            .is_enabled(Component::HeurAdaptiveFixRate);
    let slow = st
        .heur
        .is_slow_node(st.metrics.lp_iters, st.nodes_processed);
    let max_passes = if slow || stagnant { 3usize } else { 1 };
    let (mut pass, mut compact_retries) = (0usize, 0u8);
    while pass < max_passes {
        let (Some(cur_best), Some(inc_sol)) = (st.inc.min_obj(), st.inc.clone_orig_sol()) else {
            return false;
        };
        let rem_lns_lp = st.heur.remaining_lns_lp_iters(st.metrics.lp_iters);
        if rem_lns_lp == 0 {
            break;
        }
        let pass_min_gap = if stagnant { STAGNANT_LNS_MIN_GAP } else { 0.02 };
        if pass > 0
            && (relative_gap(cur_best, global_dual) <= pass_min_gap || !budget_allows(env, st))
        {
            break;
        }
        let before = st.metrics.lp_iters;
        let try_crossover = should_try_crossover(st, pass, compact_retries);
        let opts = build_lns_pass_opts(env, st, compact_retries, rem_lns_lp, stagnant);
        let (res, ran_crossover) =
            run_lns_candidate_submip(env, st, n, opts, &inc_sol, (adaptive, try_crossover));
        let delta_lp = st.metrics.lp_iters.saturating_sub(before);
        if !ran_crossover && adaptive {
            st.heur
                .rins_fix_adapter
                .record_outcome(res.outcome, res.fixing_rate_pct);
            let cheap_retry = res.outcome == HeurOutcome::CompactCapExceeded
                || (delta_lp <= 500 && FixRateAdapter::should_immediate_retry(res.outcome));
            if !res.improved && cheap_retry && compact_retries < 1 {
                compact_retries += 1;
                continue;
            }
        }
        InTreeHeurState::record_lns_outcome(
            &mut st.heur.rins_submip,
            st.metrics.lp_iters,
            delta_lp,
            res.improved,
            delta_lp == 0 && !res.improved,
            slow,
            if stagnant { dual_stagnant } else { 0 },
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
