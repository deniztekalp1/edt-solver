//! Root-node and periodic B&B node primal heuristic orchestration.

use crate::index::NodeId;
use crate::lp::LpSolution;
use crate::search::diving::{try_diving_heuristic, try_rins_dive};
use crate::search::feas_jump::{FeasJumpConfig, try_feasibility_jump};
use crate::search::heuristics::{
    HeurCtx, PolishCtx, polish_binary_incumbent, try_rounding_heuristic,
};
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

    let max_dive_budget = if restart_idx == 0 {
        (env.config.time_limit_s * 0.16).clamp(0.05, 0.8)
    } else {
        (env.config.time_limit_s * 0.06).clamp(0.03, 0.25)
    };
    let max_modes = if restart_idx == 0 { 4u8 } else { 2u8 };
    for mode in 0..max_modes {
        let rem_total = env.budget.remaining_secs();
        if rem_total <= 0.05 || env.budget.lp_iters_exceeded(st.metrics.lp_iters) {
            break;
        }
        if st
            .inc
            .min_obj
            .is_some_and(|best_min| gap_closed(best_min, st.root_min_dual))
        {
            break;
        }
        let slice_s = (max_dive_budget / f64::from(max_modes)).min(rem_total * 0.5);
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
    }

    if env.config.allow_submip {
        run_root_heavy_heuristics(env, st, iter, restart_idx);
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

fn run_root_heavy_heuristics(
    env: &RootEnv<'_>,
    st: &mut RootState,
    iter: &mut RootIterData,
    restart_idx: u32,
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

    run_root_incumbent_polish(env, st, iter, restart_idx);
}

fn run_root_incumbent_polish(
    env: &RootEnv<'_>,
    st: &mut RootState,
    iter: &mut RootIterData,
    restart_idx: u32,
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
        let rem_total = env.budget.remaining_secs();
        if rem_total > 0.15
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
    let pruned = |inc: &crate::search::types::IncumbentTracker| {
        inc.min_obj
            .is_some_and(|best_min| gap_closed(best_min, node_safe_min_dual))
    };

    let no_inc = st.inc.min_obj.is_none();
    let rounding_within_budget =
        no_inc || st.rounding_lp_iters.saturating_mul(25) <= st.metrics.lp_iters + 500;
    let should_round = if no_inc {
        st.nodes_processed.is_multiple_of(8)
    } else {
        st.nodes_processed.is_multiple_of(32) && rounding_within_budget
    };
    if should_round {
        let best_min_snap = st.inc.min_obj;
        let max_repair_iters = if no_inc { 800 } else { 250 };
        let iters_before = st.metrics.lp_iters;
        let improved = run_timed_heuristic(
            Component::Rounding,
            env.config.toggles.is_enabled(Component::Rounding),
            &mut st.metrics,
            |iters| {
                let ctx = HeurCtx {
                    orig_problem: env.orig_problem,
                    reduced: &st.reduced,
                    map: &st.map,
                    lp: &st.lp,
                    cur_lb: &st.node_lb,
                    cur_ub: &st.node_ub,
                    lp_primal: &lp_sol.primal,
                    basis: &lp_sol.basis,
                    down_locks: &st.down_locks,
                    up_locks: &st.up_locks,
                    budget: env.budget.sub_budget(0.05),
                    seed: env.config.seed.wrapping_add(st.nodes_processed),
                    best_min_obj: best_min_snap,
                    max_repair_iters,
                };
                try_rounding_heuristic(&ctx, &mut st.lp_solver, st.has_continuous, iters)
            },
            |sol| {
                st.inc
                    .try_accept(env.orig_problem, sol, node_id, env.budget, &mut st.trace)
            },
        );
        st.rounding_lp_iters += st.metrics.lp_iters.saturating_sub(iters_before);
        if improved && pruned(&st.inc) {
            return true;
        }
    }

    if st.inc.min_obj.is_none()
        && matches!(st.nodes_processed, 25 | 100 | 300 | 800)
        && env.budget.remaining_secs() > 0.25
        && !env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        let dive_mode = ((st.nodes_processed / 25) % 4) as u8;
        if run_timed_heuristic(
            Component::Diving,
            env.config.toggles.is_enabled(Component::Diving),
            &mut st.metrics,
            |iters| {
                let ctx = HeurCtx {
                    orig_problem: env.orig_problem,
                    reduced: &st.reduced,
                    map: &st.map,
                    lp: &st.lp,
                    cur_lb: &st.node_lb,
                    cur_ub: &st.node_ub,
                    lp_primal: &lp_sol.primal,
                    basis: &lp_sol.basis,
                    down_locks: &st.down_locks,
                    up_locks: &st.up_locks,
                    budget: env.budget.sub_budget(0.18),
                    seed: env.config.seed.wrapping_add(st.nodes_processed),
                    best_min_obj: None,
                    max_repair_iters: 800,
                };
                try_diving_heuristic(&ctx, &mut st.lp_solver, dive_mode, 120, iters)
            },
            |sol| {
                st.inc
                    .try_accept(env.orig_problem, sol, node_id, env.budget, &mut st.trace)
            },
        ) && pruned(&st.inc)
        {
            return true;
        }
    }

    env.config.allow_submip && run_serial_node_rins(env, st, node_id, node_safe_min_dual, lp_sol)
}

fn run_serial_node_rins(
    env: &crate::search::TreeEnv<'_>,
    st: &mut crate::search::TreeState,
    node_id: NodeId,
    node_safe_min_dual: f64,
    lp_sol: &LpSolution,
) -> bool {
    let pruned = |inc: &crate::search::types::IncumbentTracker| {
        inc.min_obj
            .is_some_and(|best_min| gap_closed(best_min, node_safe_min_dual))
    };
    let Some(inc_sol) = st.inc.orig_sol.clone() else {
        return false;
    };
    if matches!(
        st.nodes_processed,
        256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384
    ) && env.budget.remaining_secs() > 0.25
        && !env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        let mut sub_lp = LpTelemetry::default();
        let improved = run_timed_heuristic(
            Component::RinsSubmip,
            env.config.toggles.is_enabled(Component::RinsSubmip),
            &mut st.metrics,
            |iters| {
                let req = SubMipReq {
                    orig_problem: env.orig_problem,
                    reduced: &st.reduced,
                    map: &st.map,
                    cur_lb: &st.root_lb,
                    cur_ub: &st.root_ub,
                    lp_primal: &lp_sol.primal,
                    max_nodes: 80,
                    budget: env.budget.sub_budget(0.22),
                    seed: env.config.seed.wrapping_add(st.nodes_processed),
                    toggles: &env.config.toggles,
                };
                try_rins_submip(&req, &inc_sol, iters, &mut sub_lp)
            },
            |sol| {
                st.inc
                    .try_accept(env.orig_problem, sol, node_id, env.budget, &mut st.trace)
            },
        );
        st.metrics.telemetry.lp.merge(&sub_lp);
        if improved && pruned(&st.inc) {
            return true;
        }
    }
    let rins_within_budget = st.rins_dive_lp_iters.saturating_mul(25) <= st.metrics.lp_iters + 1000;
    if st.nodes_processed.is_multiple_of(256)
        && rins_within_budget
        && let Some(inc_sol2) = st.inc.orig_sol.clone()
        && env.budget.remaining_secs() > 0.2
        && !env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        let best_min_snap = st.inc.min_obj;
        let iters_before = st.metrics.lp_iters;
        let improved = run_timed_heuristic(
            Component::RinsDive,
            env.config.toggles.is_enabled(Component::RinsDive),
            &mut st.metrics,
            |iters| {
                let ctx = HeurCtx {
                    orig_problem: env.orig_problem,
                    reduced: &st.reduced,
                    map: &st.map,
                    lp: &st.lp,
                    cur_lb: &st.node_lb,
                    cur_ub: &st.node_ub,
                    lp_primal: &lp_sol.primal,
                    basis: &lp_sol.basis,
                    down_locks: &st.down_locks,
                    up_locks: &st.up_locks,
                    budget: env.budget.sub_budget(0.12),
                    seed: env.config.seed.wrapping_add(st.nodes_processed),
                    best_min_obj: best_min_snap,
                    max_repair_iters: 250,
                };
                try_rins_dive(&ctx, &mut st.lp_solver, &inc_sol2, iters)
            },
            |sol| {
                st.inc
                    .try_accept(env.orig_problem, sol, node_id, env.budget, &mut st.trace)
            },
        );
        st.rins_dive_lp_iters += st.metrics.lp_iters.saturating_sub(iters_before);
        if improved && pruned(&st.inc) {
            return true;
        }
    }
    false
}
