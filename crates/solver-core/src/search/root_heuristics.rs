//! Root-node and periodic B&B node primal heuristic orchestration.

use crate::index::NodeId;
use crate::lp::LpSolution;
use crate::search::diving::{try_diving_heuristic, try_rins_dive};
use crate::search::feas_jump::{FeasJumpConfig, try_feasibility_jump};
use crate::search::heuristics::{
    HeurCtx, PolishCtx, polish_binary_incumbent, try_rounding_heuristic,
};
use crate::search::in_tree_heur::try_feasibility_pump;
use crate::search::root::{RootEnv, RootIterData, RootState};
use crate::search::submip::{SubMipReq, try_rens_submip, try_rins_submip};
use crate::search::telemetry::run_timed_heuristic;
use crate::search::types::gap_closed;
use crate::stats::LpTelemetry;
use crate::toggles::Component;

pub(super) fn run_pre_cut_heuristics(
    env: &RootEnv<'_>,
    st: &mut RootState,
    iter: &mut RootIterData,
    restart_idx: u32,
) {
    if !env.config.enable_heuristics || env.budget.remaining_secs() <= 0.2 {
        return;
    }
    let best_min_snap = st.inc.min_obj;
    run_timed_heuristic(
        Component::Rounding,
        env.config.toggles.is_enabled(Component::Rounding),
        &mut st.metrics,
        |iters| {
            let ctx = HeurCtx {
                orig_problem: env.orig_problem,
                reduced: &st.reduced,
                map: &st.map,
                lp: &iter.lean_lp,
                cur_lb: &iter.lean_lp.col_lb,
                cur_ub: &iter.lean_lp.col_ub,
                lp_primal: &iter.root_sol.primal,
                basis: &iter.root_sol.basis,
                down_locks: &iter.down_locks,
                up_locks: &iter.up_locks,
                budget: env.budget.sub_budget(0.12),
                seed: env.config.seed.wrapping_add(u64::from(restart_idx) * 31),
                best_min_obj: best_min_snap,
                max_repair_iters: 800,
            };
            try_rounding_heuristic(&ctx, &mut iter.lean_solver, iter.has_continuous, iters)
        },
        |sol| {
            st.inc
                .try_accept(env.orig_problem, sol, NodeId(0), env.budget, &mut st.trace)
        },
    );
    for (mode, steps, cap_s, seed_off) in [(0u8, 200usize, 0.12f64, 0u64), (4, 300, 0.15, 7)] {
        if st.inc.min_obj.is_some() {
            break;
        }
        run_timed_heuristic(
            Component::Diving,
            env.config.toggles.is_enabled(Component::Diving),
            &mut st.metrics,
            |iters| {
                let ctx = HeurCtx {
                    orig_problem: env.orig_problem,
                    reduced: &st.reduced,
                    map: &st.map,
                    lp: &iter.lean_lp,
                    cur_lb: &iter.lean_lp.col_lb,
                    cur_ub: &iter.lean_lp.col_ub,
                    lp_primal: &iter.root_sol.primal,
                    basis: &iter.root_sol.basis,
                    down_locks: &iter.down_locks,
                    up_locks: &iter.up_locks,
                    budget: env.budget.sub_budget(cap_s),
                    seed: env.config.seed.wrapping_add(seed_off),
                    best_min_obj: None,
                    max_repair_iters: 800,
                };
                try_diving_heuristic(&ctx, &mut iter.lean_solver, mode, steps, iters)
            },
            |sol| {
                st.inc
                    .try_accept(env.orig_problem, sol, NodeId(0), env.budget, &mut st.trace)
            },
        );
    }
    st.metrics
        .telemetry
        .lp
        .merge(&iter.lean_solver.take_telemetry());
}

pub(super) fn run_root_heuristics_phase(
    env: &RootEnv<'_>,
    st: &mut RootState,
    iter: &mut RootIterData,
    restart_idx: u32,
) {
    let inc_before_phase = st.inc.min_obj;
    let best_min_snap = st.inc.min_obj;
    run_timed_heuristic(
        Component::Rounding,
        env.config.toggles.is_enabled(Component::Rounding),
        &mut st.metrics,
        |iters| {
            let ctx = HeurCtx {
                orig_problem: env.orig_problem,
                reduced: &st.reduced,
                map: &st.map,
                lp: &iter.lp,
                cur_lb: &iter.lp.col_lb,
                cur_ub: &iter.lp.col_ub,
                lp_primal: &iter.root_sol.primal,
                basis: &iter.root_sol.basis,
                down_locks: &iter.down_locks,
                up_locks: &iter.up_locks,
                budget: env.budget.sub_budget(0.4),
                seed: env.config.seed.wrapping_add(u64::from(restart_idx) * 13),
                best_min_obj: best_min_snap,
                max_repair_iters: 800,
            };
            try_rounding_heuristic(&ctx, &mut iter.lp_solver, iter.has_continuous, iters)
        },
        |sol| {
            st.inc
                .try_accept(env.orig_problem, sol, NodeId(0), env.budget, &mut st.trace)
        },
    );

    run_root_diving_phase(env, st, iter, restart_idx);

    if env.config.allow_submip {
        run_root_heavy_heuristics(env, st, iter, restart_idx, inc_before_phase);
    }
    st.metrics
        .telemetry
        .lp
        .merge(&iter.lean_solver.take_telemetry());
    st.metrics
        .telemetry
        .lp
        .merge(&iter.lp_solver.take_telemetry());
}

fn run_root_diving_phase(
    env: &RootEnv<'_>,
    st: &mut RootState,
    iter: &mut RootIterData,
    restart_idx: u32,
) {
    let max_dive_budget = if restart_idx == 0 {
        (env.config.time_limit_s * 0.16).clamp(0.05, 0.8)
    } else {
        (env.config.time_limit_s * 0.06).clamp(0.03, 0.25)
    };
    let max_modes = if restart_idx == 0 { 4u8 } else { 2u8 };
    let mut zero_yield_post_inc_dives = 0u8;
    for mode in 0..max_modes {
        let rem_total = env.budget.remaining_secs();
        if rem_total <= 0.05 || env.budget.lp_iters_exceeded(st.metrics.lp_iters) {
            break;
        }
        if st.inc.min_obj.is_some() && zero_yield_post_inc_dives >= 2 {
            break;
        }
        if st
            .inc
            .min_obj
            .is_some_and(|best_min| gap_closed(best_min, st.root_min_dual))
        {
            break;
        }
        let had_inc = st.inc.min_obj.is_some();
        let slice_s = (max_dive_budget / f64::from(max_modes)).min(rem_total * 0.5);
        let improved = run_timed_heuristic(
            Component::Diving,
            env.config.toggles.is_enabled(Component::Diving),
            &mut st.metrics,
            |iters| {
                let ctx = HeurCtx {
                    orig_problem: env.orig_problem,
                    reduced: &st.reduced,
                    map: &st.map,
                    lp: &iter.lp,
                    cur_lb: &iter.lp.col_lb,
                    cur_ub: &iter.lp.col_ub,
                    lp_primal: &iter.root_sol.primal,
                    basis: &iter.root_sol.basis,
                    down_locks: &iter.down_locks,
                    up_locks: &iter.up_locks,
                    budget: env.budget.sub_budget(slice_s),
                    seed: env
                        .config
                        .seed
                        .wrapping_add(u64::from(mode) + u64::from(restart_idx) * 17),
                    best_min_obj: None,
                    max_repair_iters: 800,
                };
                try_diving_heuristic(&ctx, &mut iter.lp_solver, mode, 160, iters)
            },
            |sol| {
                st.inc
                    .try_accept(env.orig_problem, sol, NodeId(0), env.budget, &mut st.trace)
            },
        );
        if improved {
            zero_yield_post_inc_dives = 0;
        } else if had_inc {
            zero_yield_post_inc_dives += 1;
        }
    }
}

fn run_root_heavy_heuristics(
    env: &RootEnv<'_>,
    st: &mut RootState,
    iter: &mut RootIterData,
    restart_idx: u32,
    inc_before_phase: Option<f64>,
) {
    if restart_idx == 0 {
        let need_fj = st.inc.min_obj.is_none_or(|best_min| {
            !gap_closed(best_min, st.root_min_dual)
                && (best_min - st.root_min_dual) > 0.05 * (1.0 + best_min.abs())
        });
        let rem_fj = env.budget.remaining_secs();
        if need_fj && rem_fj > 0.25 && !env.budget.lp_iters_exceeded(st.metrics.lp_iters) {
            let (cap_s, work_budget) = if st.inc.min_obj.is_none() {
                ((rem_fj * 0.10).min(0.35), 2_500_000)
            } else {
                ((rem_fj * 0.04).min(0.12), 1_000_000)
            };
            let best_min_snap = st.inc.min_obj;
            run_timed_heuristic(
                Component::FeasJump,
                env.config.toggles.is_enabled(Component::FeasJump),
                &mut st.metrics,
                |iters| {
                    try_feasibility_jump(
                        env.orig_problem,
                        &st.reduced,
                        &st.map,
                        &iter.lean_lp,
                        Some(&iter.root_sol.primal),
                        Some(&mut iter.lean_solver),
                        FeasJumpConfig {
                            max_work_ops: work_budget,
                            budget: env.budget.sub_budget(cap_s),
                            seed: env.config.seed.wrapping_add(733),
                            best_min_obj: best_min_snap,
                        },
                        iters,
                    )
                },
                |sol| {
                    st.inc
                        .try_accept(env.orig_problem, sol, NodeId(0), env.budget, &mut st.trace)
                },
            );
        }

        run_root_feas_pump(env, st, iter);

        let rem_rens = env.budget.remaining_secs();
        let need_rens = st
            .inc
            .min_obj
            .is_none_or(|best_min| !gap_closed(best_min, st.root_min_dual));
        if need_rens && rem_rens > 0.25 && !env.budget.lp_iters_exceeded(st.metrics.lp_iters) {
            let rens_cap = if st.inc.min_obj.is_none() {
                (rem_rens * 0.14).min(0.45)
            } else {
                (rem_rens * 0.08).min(0.25)
            };
            let mut sub_lp = LpTelemetry::default();
            run_timed_heuristic(
                Component::Rens,
                env.config.toggles.is_enabled(Component::Rens),
                &mut st.metrics,
                |iters| {
                    let req = SubMipReq {
                        orig_problem: env.orig_problem,
                        reduced: &st.reduced,
                        map: &st.map,
                        cur_lb: &iter.lp.col_lb,
                        cur_ub: &iter.lp.col_ub,
                        lp_primal: &iter.root_sol.primal,
                        max_nodes: 100,
                        budget: env.budget.sub_budget(rens_cap),
                        seed: env.config.seed.wrapping_add(503),
                        toggles: &env.config.toggles,
                    };
                    try_rens_submip(&req, iters, &mut sub_lp)
                },
                |sol| {
                    st.inc
                        .try_accept(env.orig_problem, sol, NodeId(0), env.budget, &mut st.trace)
                },
            );
            st.metrics.telemetry.lp.merge(&sub_lp);
        }
    }

    run_root_incumbent_polish(env, st, iter, restart_idx, inc_before_phase);
}

fn run_root_feas_pump(env: &RootEnv<'_>, st: &mut RootState, iter: &mut RootIterData) {
    let rem_fp = env.budget.remaining_secs();
    if st.inc.min_obj.is_some()
        || rem_fp <= 0.25
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        return;
    }
    let fp_cap = (rem_fp * 0.12).min(0.35);
    run_timed_heuristic(
        Component::Diving,
        env.config.toggles.is_enabled(Component::Diving),
        &mut st.metrics,
        |iters| {
            let ctx = HeurCtx {
                orig_problem: env.orig_problem,
                reduced: &st.reduced,
                map: &st.map,
                lp: &iter.lp,
                cur_lb: &iter.lp.col_lb,
                cur_ub: &iter.lp.col_ub,
                lp_primal: &iter.root_sol.primal,
                basis: &iter.root_sol.basis,
                down_locks: &iter.down_locks,
                up_locks: &iter.up_locks,
                budget: env.budget.sub_budget(fp_cap),
                seed: env.config.seed.wrapping_add(919),
                best_min_obj: None,
                max_repair_iters: 800,
            };
            try_feasibility_pump(&ctx, &mut iter.lp_solver, 40, iters)
        },
        |sol| {
            st.inc
                .try_accept(env.orig_problem, sol, NodeId(0), env.budget, &mut st.trace)
        },
    );
}

fn run_root_incumbent_polish(
    env: &RootEnv<'_>,
    st: &mut RootState,
    iter: &mut RootIterData,
    restart_idx: u32,
    inc_before_phase: Option<f64>,
) {
    if let Some(inc_sol) = st.inc.orig_sol.clone() {
        let rem_total = env.budget.remaining_secs();
        if rem_total > 0.1
            && !env.budget.lp_iters_exceeded(st.metrics.lp_iters)
            && st
                .inc
                .min_obj
                .is_some_and(|best_min| !gap_closed(best_min, st.root_min_dual))
        {
            let best_min_snap = st.inc.min_obj;
            run_timed_heuristic(
                Component::RinsDive,
                env.config.toggles.is_enabled(Component::RinsDive),
                &mut st.metrics,
                |iters| {
                    let ctx = HeurCtx {
                        orig_problem: env.orig_problem,
                        reduced: &st.reduced,
                        map: &st.map,
                        lp: &iter.lp,
                        cur_lb: &iter.lp.col_lb,
                        cur_ub: &iter.lp.col_ub,
                        lp_primal: &iter.root_sol.primal,
                        basis: &iter.root_sol.basis,
                        down_locks: &iter.down_locks,
                        up_locks: &iter.up_locks,
                        budget: env.budget.sub_budget((rem_total * 0.1).min(0.25)),
                        seed: env
                            .config
                            .seed
                            .wrapping_add(99 + u64::from(restart_idx) * 29),
                        best_min_obj: best_min_snap,
                        max_repair_iters: 800,
                    };
                    try_rins_dive(&ctx, &mut iter.lp_solver, &inc_sol, iters)
                },
                |sol| {
                    st.inc
                        .try_accept(env.orig_problem, sol, NodeId(0), env.budget, &mut st.trace)
                },
            );
        }
    }
    if iter.has_continuous
        && let Some(inc_sol) = st.inc.orig_sol.clone()
    {
        let polish_calls = st
            .metrics
            .telemetry
            .heuristics
            .get(Component::Polish1Opt.as_str())
            .map_or(0, |h| h.calls);
        let inc_changed = match (inc_before_phase, st.inc.min_obj) {
            (None, Some(_)) => true,
            (Some(old), Some(cur)) => cur < old - 1e-9,
            _ => false,
        };
        let rem_total = env.budget.remaining_secs();
        if (restart_idx == 0 || polish_calls == 0 || inc_changed)
            && rem_total > 0.15
            && !env.budget.lp_iters_exceeded(st.metrics.lp_iters)
            && st
                .inc
                .min_obj
                .is_some_and(|best_min| !gap_closed(best_min, st.root_min_dual))
        {
            run_timed_heuristic(
                Component::Polish1Opt,
                env.config.toggles.is_enabled(Component::Polish1Opt),
                &mut st.metrics,
                |iters| {
                    let pctx = PolishCtx {
                        orig_problem: env.orig_problem,
                        reduced: &st.reduced,
                        map: &st.map,
                        lean_lp: &iter.lean_lp,
                        inc_orig_sol: &inc_sol,
                        budget: env.budget.sub_budget((rem_total * 0.14).min(0.55)),
                        seed: env
                            .config
                            .seed
                            .wrapping_add(177 + u64::from(restart_idx) * 37),
                    };
                    polish_binary_incumbent(&pctx, &mut iter.lean_solver, iters)
                },
                |sol| {
                    st.inc
                        .try_accept(env.orig_problem, sol, NodeId(0), env.budget, &mut st.trace)
                },
            );
        }
    }
    run_root_rins_submip_polish(env, st, iter, restart_idx);
}

fn run_root_rins_submip_polish(
    env: &RootEnv<'_>,
    st: &mut RootState,
    iter: &RootIterData,
    restart_idx: u32,
) {
    if let Some(inc_sol) = st.inc.orig_sol.clone() {
        let rem_total = env.budget.remaining_secs();
        if rem_total > 0.2
            && !env.budget.lp_iters_exceeded(st.metrics.lp_iters)
            && st
                .inc
                .min_obj
                .is_some_and(|best_min| !gap_closed(best_min, st.root_min_dual))
        {
            let mut sub_lp = LpTelemetry::default();
            run_timed_heuristic(
                Component::RinsSubmip,
                env.config.toggles.is_enabled(Component::RinsSubmip),
                &mut st.metrics,
                |iters| {
                    let req = SubMipReq {
                        orig_problem: env.orig_problem,
                        reduced: &st.reduced,
                        map: &st.map,
                        cur_lb: &iter.lp.col_lb,
                        cur_ub: &iter.lp.col_ub,
                        lp_primal: &iter.root_sol.primal,
                        max_nodes: 80,
                        budget: env.budget.sub_budget((rem_total * 0.10).min(0.30)),
                        seed: env
                            .config
                            .seed
                            .wrapping_add(401 + u64::from(restart_idx) * 43),
                        toggles: &env.config.toggles,
                    };
                    try_rins_submip(&req, &inc_sol, iters, &mut sub_lp)
                },
                |sol| {
                    st.inc
                        .try_accept(env.orig_problem, sol, NodeId(0), env.budget, &mut st.trace)
                },
            );
            st.metrics.telemetry.lp.merge(&sub_lp);
        }
    }
}

/// Runs periodic node-level heuristics in serial B&B. Returns `true` if node is now pruned by bound.
pub(super) fn run_serial_node_heuristics(
    env: &crate::search::TreeEnv<'_>,
    st: &mut crate::search::TreeState,
    node_id: NodeId,
    node_safe_min_dual: f64,
    lp_sol: &LpSolution,
) -> bool {
    crate::search::in_tree_heur::run_serial_node_heuristics(
        env,
        st,
        node_id,
        node_safe_min_dual,
        lp_sol,
    )
}
