//! Deterministic in-tree (B&B node) primal heuristics with node-count and
//! LP-iteration work-based scheduling, strict work-ratio caps, and immediate
//! post-incumbent Local Branching + 2-opt swap polishing.

use crate::index::NodeId;
use crate::lp::{DualSimplexSolver, LpSolution};
use crate::search::diving::{DIVE_MODE_COEFF_LOCK, try_diving_heuristic, try_rins_dive};
use crate::search::feas_jump::{FeasJumpConfig, FeasJumpInput, try_feasibility_jump_with_bounds};
pub(super) use crate::search::feas_pump::try_feasibility_pump;
use crate::search::heur_schedule::InTreeHeurState;
use crate::search::heuristics::{HeurCtx, try_rounding_heuristic};
use crate::search::polish::{SwapLpRepair, SwapPolishCtx, polish_binary_2opt};
use crate::search::submip::{
    LocalBranchingInput, SubMipReq, relative_gap, try_local_branching_submip, try_rens_submip,
    try_rins_submip,
};
use crate::search::telemetry::run_timed_heuristic;
use crate::search::types::{IncumbentTracker, gap_closed};
use crate::search::{TreeEnv, TreeState};
use crate::stats::LpTelemetry;
use crate::toggles::Component;

const MAX_IN_TREE_FJ_CALLS: u32 = 8;
const IN_TREE_FJ_WORK_OPS: u64 = 400_000;
const IN_TREE_FJ_CAP_S: f64 = 0.08;
const MAX_IN_TREE_FP_CALLS: u32 = 5;
const MAX_IN_TREE_RENS_CALLS: u32 = 3;
const MAX_IN_TREE_DIVE_CALLS: u32 = 7;
const MAX_IN_TREE_RINS_SUBMIP_CALLS: u32 = 16;
const MAX_IN_TREE_LB_CALLS: u32 = 8;
const LB_OPEN_GAP_THRESHOLD: f64 = 0.005;
const LB_ESCALATE_GAP_THRESHOLD: f64 = 0.01;
const LB_MAX_FOLLOWUP_IMPROVEMENTS: usize = 2;

#[inline]
fn node_pruned(inc: &IncumbentTracker, node_safe_min_dual: f64) -> bool {
    inc.min_obj
        .is_some_and(|best_min| gap_closed(best_min, node_safe_min_dual))
}

#[inline]
fn current_global_min_dual(st: &TreeState, node_safe_min_dual: f64) -> f64 {
    let tree_min = st.open_nodes.peek().map_or(node_safe_min_dual, |top| {
        top.dual_bound.min(node_safe_min_dual)
    });
    tree_min.max(st.root_min_dual)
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
    st: &mut TreeState,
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
    if st.inc.min_obj.is_none()
        && (run_node_feas_jump(env, st, &n)
            || (st.inc.min_obj.is_none() && run_node_feas_pump(env, st, &n))
            || (st.inc.min_obj.is_none() && run_node_rens(env, st, &n))
            || (st.inc.min_obj.is_none() && run_node_diving(env, st, &n)))
    {
        return true;
    }
    if env.config.allow_submip && run_post_incumbent_improvement(env, st, &n) {
        return true;
    }
    if env.config.allow_submip && run_serial_node_rins(env, st, &n) {
        return true;
    }
    env.config.allow_submip && run_post_incumbent_improvement(env, st, &n)
}

fn run_node_heur_with_ctx<F>(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    comp: Component,
    n: &NodeHeurInput<'_>,
    opts: (f64, u64, Option<f64>, u64),
    f: F,
) -> bool
where
    F: FnOnce(&HeurCtx<'_>, &mut DualSimplexSolver, &mut u64) -> Option<(f64, Vec<f64>)>,
{
    let (cap_s, seed, best_min_obj, max_repair_iters) = opts;
    run_timed_heuristic(
        comp,
        env.config.toggles.is_enabled(comp),
        &mut st.metrics,
        |iters| {
            let ctx = HeurCtx {
                orig_problem: env.orig_problem,
                reduced: &st.reduced,
                map: &st.map,
                lp: &st.lp,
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
                .try_accept(env.orig_problem, sol, n.node_id, env.budget, &mut st.trace)
        },
    )
}

fn run_node_submip<F>(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    comp: Component,
    n: &NodeHeurInput<'_>,
    opts: (bool, u64, f64, u64),
    f: F,
) -> bool
where
    F: FnOnce(&SubMipReq<'_>, &mut u64, &mut LpTelemetry) -> Option<(f64, Vec<f64>)>,
{
    let (use_node_bounds, max_nodes, cap_s, seed) = opts;
    let mut sub_lp = LpTelemetry::default();
    let improved = run_timed_heuristic(
        comp,
        env.config.toggles.is_enabled(comp),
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
                max_nodes,
                budget: env.budget.sub_budget(cap_s),
                seed,
                toggles: &env.config.toggles,
            };
            f(&req, iters, &mut sub_lp)
        },
        |sol| {
            st.inc
                .try_accept(env.orig_problem, sol, n.node_id, env.budget, &mut st.trace)
        },
    );
    st.metrics.telemetry.lp.merge(&sub_lp);
    improved
}

#[inline]
fn can_run_heur(
    env: &TreeEnv<'_>,
    st: &TreeState,
    calls: u32,
    max_calls: u32,
    min_rem_s: f64,
) -> bool {
    calls < max_calls
        && env.budget.remaining_secs() > min_rem_s
        && !env.budget.lp_iters_exceeded(st.metrics.lp_iters)
}

fn run_node_rounding(env: &TreeEnv<'_>, st: &mut TreeState, n: &NodeHeurInput<'_>) -> bool {
    let no_inc = st.inc.min_obj.is_none();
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
        st.inc.min_obj,
        if no_inc { 800 } else { 250 },
    );
    let (has_cont, before) = (st.has_continuous, st.metrics.lp_iters);
    let imp = run_node_heur_with_ctx(env, st, Component::Rounding, n, opts, |ctx, s, iters| {
        try_rounding_heuristic(ctx, s, has_cont, iters)
    });
    st.heur.round.lp_iters += st.metrics.lp_iters.saturating_sub(before);
    let delta = if st.inc.min_obj.is_none() {
        1_500
    } else {
        4_000
    };
    st.heur.round.next_lp_iters = st.metrics.lp_iters.saturating_add(delta);
    imp && node_pruned(&st.inc, n.safe_min_dual)
}

fn run_node_feas_jump(env: &TreeEnv<'_>, st: &mut TreeState, n: &NodeHeurInput<'_>) -> bool {
    let ms = matches!(
        st.nodes_processed,
        32 | 64 | 128 | 256 | 1024 | 4096 | 8192 | 16384
    );
    if !env.config.allow_submip
        || !can_run_heur(env, st, st.heur.fj.calls, MAX_IN_TREE_FJ_CALLS, 0.3)
        || !st
            .heur
            .work_ok(st.metrics.lp_iters, ms, &st.heur.fj, (10, 2_000), false)
    {
        return false;
    }
    st.heur.fj.calls += 1;
    let seed = env.config.seed.wrapping_add(733 + st.nodes_processed * 31);
    let cap_s = (env.budget.remaining_secs() * 0.04).min(IN_TREE_FJ_CAP_S);
    let before = st.metrics.lp_iters;
    let imp = run_node_heur_with_ctx(
        env,
        st,
        Component::FeasJump,
        n,
        (cap_s, seed, None, 0),
        |ctx, s, iters| {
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
            try_feasibility_jump_with_bounds(&input, Some(s), iters)
        },
    );
    st.heur.fj.lp_iters += st.metrics.lp_iters.saturating_sub(before);
    st.heur.fj.next_lp_iters = st
        .metrics
        .lp_iters
        .saturating_add(InTreeHeurState::scaled_delta(
            4_000,
            st.heur.fj.calls,
            64_000,
        ));
    imp && node_pruned(&st.inc, n.safe_min_dual)
}

fn run_node_feas_pump(env: &TreeEnv<'_>, st: &mut TreeState, n: &NodeHeurInput<'_>) -> bool {
    let ms = matches!(st.nodes_processed, 16 | 128 | 512 | 2048 | 8192);
    if !env.config.allow_submip
        || !can_run_heur(env, st, st.heur.fp.calls, MAX_IN_TREE_FP_CALLS, 0.3)
        || !st
            .heur
            .work_ok(st.metrics.lp_iters, ms, &st.heur.fp, (10, 2_000), false)
    {
        return false;
    }
    st.heur.fp.calls += 1;
    let seed = env.config.seed.wrapping_add(919 + st.nodes_processed * 19);
    let cap_s = (env.budget.remaining_secs() * 0.05).min(0.12);
    let before = st.metrics.lp_iters;
    let imp = run_node_heur_with_ctx(
        env,
        st,
        Component::Diving,
        n,
        (cap_s, seed, None, 800),
        |ctx, s, iters| try_feasibility_pump(ctx, s, 25, iters),
    );
    st.heur.fp.lp_iters += st.metrics.lp_iters.saturating_sub(before);
    st.heur.fp.next_lp_iters = st
        .metrics
        .lp_iters
        .saturating_add(InTreeHeurState::scaled_delta(
            5_000,
            st.heur.fp.calls,
            64_000,
        ));
    imp && node_pruned(&st.inc, n.safe_min_dual)
}

fn run_node_rens(env: &TreeEnv<'_>, st: &mut TreeState, n: &NodeHeurInput<'_>) -> bool {
    let ms = matches!(st.nodes_processed, 64 | 512 | 4096);
    if !env.config.allow_submip
        || !can_run_heur(env, st, st.heur.rens.calls, MAX_IN_TREE_RENS_CALLS, 0.35)
        || !st
            .heur
            .work_ok(st.metrics.lp_iters, ms, &st.heur.rens, (10, 2_000), false)
    {
        return false;
    }
    st.heur.rens.calls += 1;
    let seed = env.config.seed.wrapping_add(503 + st.nodes_processed * 13);
    let cap_s = (env.budget.remaining_secs() * 0.08).min(0.18);
    let before = st.metrics.lp_iters;
    let imp = run_node_submip(
        env,
        st,
        Component::Rens,
        n,
        (true, 60, cap_s, seed),
        try_rens_submip,
    );
    st.heur.rens.lp_iters += st.metrics.lp_iters.saturating_sub(before);
    st.heur.rens.next_lp_iters = st
        .metrics
        .lp_iters
        .saturating_add(InTreeHeurState::scaled_delta(
            10_000,
            st.heur.rens.calls,
            80_000,
        ));
    imp && node_pruned(&st.inc, n.safe_min_dual)
}

fn run_node_diving(env: &TreeEnv<'_>, st: &mut TreeState, n: &NodeHeurInput<'_>) -> bool {
    let ms = matches!(
        st.nodes_processed,
        25 | 100 | 300 | 800 | 2000 | 5000 | 12000
    );
    if !can_run_heur(env, st, st.heur.dive.calls, MAX_IN_TREE_DIVE_CALLS, 0.25)
        || !st
            .heur
            .work_ok(st.metrics.lp_iters, ms, &st.heur.dive, (10, 2_000), false)
    {
        return false;
    }
    st.heur.dive.calls += 1;
    let extended = st.nodes_processed > 800 || st.heur.dive.calls > 4;
    let mode = [DIVE_MODE_COEFF_LOCK, 0, 1, 2, DIVE_MODE_COEFF_LOCK, 3, 4]
        [(st.heur.dive.calls as usize - 1).min(6)];
    let dive_steps = if mode == DIVE_MODE_COEFF_LOCK {
        240
    } else {
        120
    };
    let opts = (
        if extended { 0.15 } else { 0.18 },
        env.config.seed.wrapping_add(st.nodes_processed),
        None,
        800,
    );
    let before = st.metrics.lp_iters;
    let imp = run_node_heur_with_ctx(env, st, Component::Diving, n, opts, |ctx, s, iters| {
        try_diving_heuristic(ctx, s, mode, dive_steps, iters)
    });
    st.heur.dive.lp_iters += st.metrics.lp_iters.saturating_sub(before);
    st.heur.dive.next_lp_iters = st
        .metrics
        .lp_iters
        .saturating_add(InTreeHeurState::scaled_delta(
            3_500,
            st.heur.dive.calls,
            48_000,
        ));
    imp && node_pruned(&st.inc, n.safe_min_dual)
}

fn run_post_incumbent_swap_polish(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    n: &NodeHeurInput<'_>,
) -> bool {
    let Some(inc_sol) = st.inc.orig_sol.clone() else {
        return false;
    };
    if env.budget.remaining_secs() <= 0.08 || env.budget.lp_iters_exceeded(st.metrics.lp_iters) {
        return false;
    }
    let has_cont = st.has_continuous;
    let before = st.metrics.lp_iters;
    let seed = env.config.seed.wrapping_add(613 + st.nodes_processed * 17);
    let imp_swap = run_timed_heuristic(
        Component::Polish1Opt,
        env.config.toggles.is_enabled(Component::Polish1Opt),
        &mut st.metrics,
        |iters| {
            let sctx = SwapPolishCtx {
                orig_problem: env.orig_problem,
                reduced: &st.reduced,
                map: &st.map,
                lp: &st.lp,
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
            st.inc
                .try_accept(env.orig_problem, sol, n.node_id, env.budget, &mut st.trace)
        },
    );
    st.heur.lb_submip.lp_iters += st.metrics.lp_iters.saturating_sub(before);
    if imp_swap {
        st.heur.last_lb_inc_obj = st.inc.min_obj;
        return node_pruned(&st.inc, n.safe_min_dual);
    }
    false
}

/// Immediate post-incumbent improvement (2-opt binary swap polish + Local Branching Sub-MIP)
/// triggered right after a new verified incumbent is accepted while open gap exceeds 0.5%.
fn run_post_incumbent_improvement(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    n: &NodeHeurInput<'_>,
) -> bool {
    let Some(best_min) = st.inc.min_obj else {
        return false;
    };
    if st.heur.last_lb_inc_obj == Some(best_min) {
        return false;
    }
    st.heur.last_lb_inc_obj = Some(best_min);

    let global_dual = current_global_min_dual(st, n.safe_min_dual);
    if relative_gap(best_min, global_dual) <= LB_OPEN_GAP_THRESHOLD {
        return false;
    }
    if run_post_incumbent_swap_polish(env, st, n) {
        return true;
    }

    for pass in 0..=LB_MAX_FOLLOWUP_IMPROVEMENTS {
        let (Some(cur_best_min), Some(inc_sol)) = (st.inc.min_obj, st.inc.orig_sol.clone()) else {
            return false;
        };
        let min_gap = if pass == 0 {
            LB_OPEN_GAP_THRESHOLD
        } else {
            LB_ESCALATE_GAP_THRESHOLD
        };
        if relative_gap(cur_best_min, global_dual) <= min_gap
            || !can_run_heur(env, st, st.heur.lb_submip.calls, MAX_IN_TREE_LB_CALLS, 0.25)
            || !st.heur.work_ok(
                st.metrics.lp_iters,
                true,
                &st.heur.lb_submip,
                (10, 2_000),
                true,
            )
        {
            return false;
        }

        st.heur.lb_submip.calls += 1;
        let cap_s = (env.budget.remaining_secs() * if pass == 0 { 0.08 } else { 0.06 }).min(0.22);
        let seed = env
            .config
            .seed
            .wrapping_add(811 + u64::from(st.heur.lb_submip.calls) * 37);
        let before = st.metrics.lp_iters;
        let max_nodes = if st.reduced.num_vars() <= 300 { 65 } else { 45 };
        let radius_bump = pass * 4;
        let imp_lb = run_node_submip(
            env,
            st,
            Component::RinsSubmip,
            n,
            (false, max_nodes, cap_s, seed),
            |req, iters, tel| {
                let lb_in = LocalBranchingInput {
                    req: *req,
                    inc_orig_sol: &inc_sol,
                    best_min_obj: cur_best_min,
                    dual_min_bound: global_dual,
                    max_lp_iters: Some(3_500),
                    radius_bump,
                };
                try_local_branching_submip(&lb_in, iters, tel)
            },
        );
        st.heur.lb_submip.lp_iters += st.metrics.lp_iters.saturating_sub(before);
        if !imp_lb {
            break;
        }
        st.heur.last_lb_inc_obj = st.inc.min_obj;
        if node_pruned(&st.inc, n.safe_min_dual) {
            return true;
        }
    }
    false
}

fn run_serial_node_rins(env: &TreeEnv<'_>, st: &mut TreeState, n: &NodeHeurInput<'_>) -> bool {
    let Some(inc_sol) = st.inc.orig_sol.clone() else {
        return false;
    };
    let submip_ms = matches!(
        st.nodes_processed,
        256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384
    );
    if can_run_heur(
        env,
        st,
        st.heur.rins_submip.calls,
        MAX_IN_TREE_RINS_SUBMIP_CALLS,
        0.25,
    ) && st.heur.work_ok(
        st.metrics.lp_iters,
        submip_ms,
        &st.heur.rins_submip,
        (10, 2_000),
        true,
    ) {
        st.heur.rins_submip.calls += 1;
        let before = st.metrics.lp_iters;
        let imp = run_node_submip(
            env,
            st,
            Component::RinsSubmip,
            n,
            (
                false,
                80,
                0.22,
                env.config.seed.wrapping_add(st.nodes_processed),
            ),
            |req, it, tel| try_rins_submip(req, &inc_sol, it, tel),
        );
        st.heur.rins_submip.lp_iters += st.metrics.lp_iters.saturating_sub(before);
        st.heur.rins_submip.next_lp_iters =
            st.metrics
                .lp_iters
                .saturating_add(InTreeHeurState::scaled_delta(
                    10_000,
                    st.heur.rins_submip.calls,
                    96_000,
                ));
        if imp && node_pruned(&st.inc, n.safe_min_dual) {
            return true;
        }
    }

    if st.inc.min_obj != st.heur.last_rins_inc_obj {
        (st.heur.last_rins_inc_obj, st.heur.rins_zero_yield) = (st.inc.min_obj, 0);
    }
    let dive_ms = st.nodes_processed.is_multiple_of(256);
    if st.heur.rins_zero_yield < 2
        && st.heur.work_ok(
            st.metrics.lp_iters,
            dive_ms,
            &st.heur.rins_dive,
            (25, 1_000),
            true,
        )
        && let Some(inc_sol2) = st.inc.orig_sol.clone()
        && env.budget.remaining_secs() > 0.2
        && !env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        let opts = (
            0.12,
            env.config.seed.wrapping_add(st.nodes_processed),
            st.inc.min_obj,
            250,
        );
        let before = st.metrics.lp_iters;
        let imp = run_node_heur_with_ctx(env, st, Component::RinsDive, n, opts, |ctx, s, iters| {
            try_rins_dive(ctx, s, &inc_sol2, iters)
        });
        st.heur.rins_dive.lp_iters += st.metrics.lp_iters.saturating_sub(before);
        st.heur.rins_dive.next_lp_iters = st.metrics.lp_iters.saturating_add(5_000);
        if imp {
            (st.heur.last_rins_inc_obj, st.heur.rins_zero_yield) = (st.inc.min_obj, 0);
            return node_pruned(&st.inc, n.safe_min_dual);
        }
        st.heur.rins_zero_yield = st.heur.rins_zero_yield.saturating_add(1);
    }
    false
}
