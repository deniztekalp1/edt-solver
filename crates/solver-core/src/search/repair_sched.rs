//! Deterministic work-bounded root/in-tree elastic-repair + elite-crossover scheduling
//! and crossover neighborhood bound preparation.

use crate::budget::Timer;
use crate::index::NodeId;
use crate::lp::LpSolution;
use crate::problem::{MipProblem, VarType};
use crate::search::heur_schedule::InTreeHeurState;
use crate::search::repair::{ElasticRepairCtx, try_elastic_feasibility_repair};
use crate::search::root::{RootEnv, RootIterData, RootState};
use crate::search::submip::{SubMipReq, relative_gap, try_elite_crossover_submip, try_rins_submip};
use crate::search::telemetry::SearchMetrics;
use crate::search::types::gap_closed;
use crate::search::{BOUND_TOL, FEAS_TOL};
use crate::search::{TreeEnv, TreeState};
use crate::stats::LpTelemetry;
use crate::toggles::Component;

const XOVER_MAX_FREE_INTS: usize = 240;

pub(super) fn unfix_infeasible_rows(
    reduced: &MipProblem,
    cur_lb: &[f64],
    cur_ub: &[f64],
    sub_lb: &mut [f64],
    sub_ub: &mut [f64],
    free_ints: &mut usize,
    max_free: usize,
) {
    for row in &reduced.rows {
        if *free_ints >= max_free {
            break;
        }
        let (mut min_a, mut max_a, mut mi, mut xi) = (0.0, 0.0, false, false);
        for (&col, &a) in row.cols.iter().zip(row.vals.iter()) {
            let c = col.as_usize();
            let (lo, hi) = if a >= 0.0 {
                (sub_lb[c], sub_ub[c])
            } else {
                (sub_ub[c], sub_lb[c])
            };
            if lo.is_finite() {
                min_a += a * lo;
            } else {
                mi = true;
            }
            if hi.is_finite() {
                max_a += a * hi;
            } else {
                xi = true;
            }
        }
        if (!xi && row.lhs.is_finite() && max_a < row.lhs - FEAS_TOL)
            || (!mi && row.rhs.is_finite() && min_a > row.rhs + FEAS_TOL)
        {
            for &col in &row.cols {
                let c = col.as_usize();
                if *free_ints < max_free
                    && matches!(reduced.vars[c].var_type, VarType::Binary | VarType::Integer)
                    && (sub_ub[c] - sub_lb[c]) <= BOUND_TOL
                    && (cur_ub[c] - cur_lb[c]) > BOUND_TOL
                {
                    (sub_lb[c], sub_ub[c]) = (cur_lb[c], cur_ub[c]);
                    *free_ints += 1;
                }
            }
        }
    }
}

/// Prepared crossover bounds and integer partition for [`try_elite_crossover_submip`].
pub(in crate::search) struct CrossoverBounds {
    pub(in crate::search) sub_lb: Vec<f64>,
    pub(in crate::search) sub_ub: Vec<f64>,
    pub(in crate::search) int_vars: Vec<(usize, f64, f64)>,
    pub(in crate::search) fixed_cnt: usize,
}

/// Prepares fixed/free crossover bounds for [`try_elite_crossover_submip`].
pub(in crate::search) fn prepare_crossover_bounds(
    req: &SubMipReq<'_>,
    x1_orig: &[f64],
    x2_orig: &[f64],
) -> Option<CrossoverBounds> {
    let (mut sub_lb, mut sub_ub) = (req.cur_lb.to_vec(), req.cur_ub.to_vec());
    let (mut int_vars, mut dis_vars, mut fixed_cnt) = (Vec::new(), Vec::new(), 0usize);
    for j in 0..req.reduced.num_vars() {
        if !matches!(
            req.reduced.vars[j].var_type,
            VarType::Binary | VarType::Integer
        ) || (req.cur_ub[j] - req.cur_lb[j]) <= BOUND_TOL
        {
            continue;
        }
        let orig_j = req.map.reduced_to_orig[j];
        let (v1, v2) = (x1_orig[orig_j].round(), x2_orig[orig_j].round());
        if v1 < req.cur_lb[j] - BOUND_TOL || v1 > req.cur_ub[j] + BOUND_TOL {
            continue;
        }
        let diff = (v1 - v2).abs();
        int_vars.push((j, v1, diff));
        if diff <= 1e-4 {
            (sub_lb[j], sub_ub[j]) = (v1, v1);
            fixed_cnt += 1;
        } else {
            dis_vars.push((j, v1));
        }
    }
    if int_vars.len() < 4 {
        return None;
    }
    let free_cnt = int_vars.len().saturating_sub(fixed_cnt);
    if free_cnt > XOVER_MAX_FREE_INTS {
        let mut to_pin: Vec<(usize, f64, f64)> = dis_vars
            .into_iter()
            .map(|(j, v1)| {
                let rc = req
                    .lp_reduced_costs
                    .and_then(|r| r.get(j).copied())
                    .filter(|v| v.is_finite())
                    .map_or(0.0, f64::abs);
                (
                    j,
                    v1,
                    rc + 0.5 * (1.0 - (req.lp_primal[j] - v1).abs().min(1.0)),
                )
            })
            .collect();
        to_pin.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        for &(j, v1, _) in to_pin.iter().take(free_cnt - XOVER_MAX_FREE_INTS) {
            (sub_lb[j], sub_ub[j]) = (v1, v1);
            fixed_cnt += 1;
        }
    }
    Some(CrossoverBounds {
        sub_lb,
        sub_ub,
        int_vars,
        fixed_cnt,
    })
}

/// Deterministic work-bounded schedule for in-tree elastic repair and elite crossover.
#[derive(Debug, Clone)]
pub(in crate::search) struct RepairSchedule {
    repair_calls: u32,
    repair_next_lp: u64,
    xover_calls: u32,
    xover_zero_streak: u8,
    xover_next_lp: u64,
    last_synced_inc: Option<f64>,
}

impl RepairSchedule {
    pub(in crate::search) const fn new(init_lp_iters: u64, root_inc_min: Option<f64>) -> Self {
        Self {
            repair_calls: 0,
            repair_next_lp: init_lp_iters.saturating_add(3_000),
            xover_calls: 0,
            xover_zero_streak: 0,
            xover_next_lp: init_lp_iters.saturating_add(3_500),
            last_synced_inc: root_inc_min,
        }
    }

    fn repair_ready(&self, total_lp: u64, nodes: u64, heur: &InTreeHeurState) -> bool {
        heur.within_global_work_cap(total_lp, false)
            && (total_lp >= self.repair_next_lp
                || (matches!(nodes, 4 | 16 | 48)
                    && total_lp >= self.repair_next_lp.saturating_sub(2_000)))
    }

    fn crossover_ready(&self, total_lp: u64, nodes: u64, heur: &InTreeHeurState, gap: f64) -> bool {
        gap > 0.005
            && heur.within_global_work_cap(total_lp, true)
            && heur.within_lns_work_cap(total_lp)
            && (total_lp >= self.xover_next_lp
                || (matches!(nodes, 64 | 256 | 1024) && self.xover_zero_streak < 3))
    }
}

fn record_heur(
    name: &str,
    metrics: &mut SearchMetrics,
    res: Option<(f64, Vec<f64>)>,
    sub_lp: &LpTelemetry,
    dt: f64,
    accept: impl FnOnce(Vec<f64>) -> bool,
) -> bool {
    metrics.heuristics_s += dt;
    metrics.telemetry.lp.merge(sub_lp);
    let (found, imp) = res.map_or((false, false), |(_, sol)| (true, accept(sol)));
    metrics.telemetry.record_heuristic(name, found, imp, dt);
    imp
}

/// Runs root-node elastic feasibility repair (when initial heuristics fail) and elite crossover.
pub(in crate::search) fn run_root_repair_and_crossover(
    env: &RootEnv<'_>,
    st: &mut RootState,
    iter: &RootIterData,
    restart_idx: u32,
) {
    if !env.config.enable_heuristics || env.budget.lp_iters_exceeded(st.metrics.lp_iters) {
        return;
    }
    if let Some(ref sol) = st.inc.orig_sol {
        st.elite_pool.try_insert(env.orig_problem, sol);
    }
    let rem = env.budget.remaining_secs();
    if st.inc.min_obj.is_none() && rem > 0.15 && env.config.toggles.is_enabled(Component::Repair) {
        let (mut sub_lp, t0) = (LpTelemetry::default(), Timer::start());
        let ctx = ElasticRepairCtx {
            orig_problem: env.orig_problem,
            reduced: &st.reduced,
            map: &st.map,
            cur_lb: &iter.lp.col_lb,
            cur_ub: &iter.lp.col_ub,
            lp_primal: &iter.root_sol.primal,
            lp_reduced_costs: Some(&iter.root_sol.reduced_costs),
            down_locks: &iter.down_locks,
            up_locks: &iter.up_locks,
            budget: env.budget.sub_budget((rem * 0.14).min(0.45)),
            seed: env
                .config
                .seed
                .wrapping_add(1_301 + u64::from(restart_idx) * 79),
            toggles: &env.config.toggles,
            allow_submip: env.config.allow_submip,
        };
        let res = try_elastic_feasibility_repair(&ctx, &mut st.metrics.lp_iters, &mut sub_lp);
        let imp = record_heur(
            "elastic_repair",
            &mut st.metrics,
            res,
            &sub_lp,
            t0.elapsed_s(),
            |sol| {
                st.elite_pool.try_insert(env.orig_problem, &sol);
                st.inc
                    .try_accept(env.orig_problem, sol, NodeId(0), env.budget, &mut st.trace)
            },
        );
        if imp {
            run_root_post_repair_rins(env, st, iter);
        }
    }
    run_root_elite_crossover(env, st, iter, restart_idx);
}

fn run_root_post_repair_rins(env: &RootEnv<'_>, st: &mut RootState, iter: &RootIterData) {
    if !env.config.allow_submip || !env.config.toggles.is_enabled(Component::RinsSubmip) {
        return;
    }
    let (Some(bm), Some(inc_sol)) = (st.inc.min_obj, st.inc.orig_sol.clone()) else {
        return;
    };
    if relative_gap(bm, st.root_min_dual) <= 0.005
        || env.budget.remaining_secs() <= 0.20
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        return;
    }
    let (mut tel, t0) = (LpTelemetry::default(), Timer::start());
    let req = SubMipReq {
        orig_problem: env.orig_problem,
        reduced: &st.reduced,
        map: &st.map,
        cur_lb: &iter.lp.col_lb,
        cur_ub: &iter.lp.col_ub,
        lp_primal: &iter.root_sol.primal,
        lp_reduced_costs: Some(&iter.root_sol.reduced_costs),
        max_nodes: 50,
        budget: env
            .budget
            .sub_budget((env.budget.remaining_secs() * 0.08).min(0.22)),
        seed: env.config.seed.wrapping_add(1_361),
        toggles: &env.config.toggles,
    };
    let res = try_rins_submip(&req, &inc_sol, &mut st.metrics.lp_iters, &mut tel);
    record_heur(
        Component::RinsSubmip.as_str(),
        &mut st.metrics,
        res,
        &tel,
        t0.elapsed_s(),
        |s| {
            st.elite_pool.try_insert(env.orig_problem, &s);
            st.inc
                .try_accept(env.orig_problem, s, NodeId(0), env.budget, &mut st.trace)
        },
    );
}

fn run_root_elite_crossover(
    env: &RootEnv<'_>,
    st: &mut RootState,
    iter: &RootIterData,
    r_idx: u32,
) {
    if !env.config.allow_submip
        || !env.config.toggles.is_enabled(Component::RinsSubmip)
        || !env.config.toggles.is_enabled(Component::Repair)
        || env.budget.remaining_secs() <= 0.20
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        return;
    }
    let Some((x1, x2, bm)) = st.elite_pool.select_crossover_pair(env.orig_problem, r_idx) else {
        return;
    };
    if relative_gap(bm, st.root_min_dual) <= 0.005 {
        return;
    }
    let (x1_c, x2_c, mut tel, t0) = (
        x1.to_vec(),
        x2.to_vec(),
        LpTelemetry::default(),
        Timer::start(),
    );
    let req = SubMipReq {
        orig_problem: env.orig_problem,
        reduced: &st.reduced,
        map: &st.map,
        cur_lb: &iter.lp.col_lb,
        cur_ub: &iter.lp.col_ub,
        lp_primal: &iter.root_sol.primal,
        lp_reduced_costs: Some(&iter.root_sol.reduced_costs),
        max_nodes: 60,
        budget: env
            .budget
            .sub_budget((env.budget.remaining_secs() * 0.08).min(0.25)),
        seed: env.config.seed.wrapping_add(1_409 + u64::from(r_idx) * 53),
        toggles: &env.config.toggles,
    };
    let res =
        try_elite_crossover_submip(&req, (&x1_c, &x2_c, bm), &mut st.metrics.lp_iters, &mut tel);
    record_heur(
        "elite_crossover",
        &mut st.metrics,
        res,
        &tel,
        t0.elapsed_s(),
        |sol| {
            st.elite_pool.try_insert(env.orig_problem, &sol);
            st.inc
                .try_accept(env.orig_problem, sol, NodeId(0), env.budget, &mut st.trace)
        },
    );
}

/// Runs work-bounded in-tree elastic repair (when missing incumbent) and elite crossover.
pub(in crate::search) fn run_node_repair_and_crossover(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    node_id: NodeId,
    safe_min_dual: f64,
    lp_sol: &LpSolution,
) -> bool {
    if st.inc.min_obj != st.repair_sched.last_synced_inc {
        st.repair_sched.last_synced_inc = st.inc.min_obj;
        if let Some(ref sol) = st.inc.orig_sol {
            st.elite_pool.try_insert(env.orig_problem, sol);
        }
        st.repair_sched.xover_zero_streak = 0;
    }
    if env.budget.remaining_secs() <= 0.18 || env.budget.lp_iters_exceeded(st.metrics.lp_iters) {
        return false;
    }
    if st.inc.min_obj.is_none()
        && env.config.toggles.is_enabled(Component::Repair)
        && st
            .repair_sched
            .repair_ready(st.metrics.lp_iters, st.nodes_processed, &st.heur)
    {
        return exec_node_repair(env, st, node_id, safe_min_dual, lp_sol);
    }
    env.config.allow_submip
        && env.config.toggles.is_enabled(Component::RinsSubmip)
        && env.config.toggles.is_enabled(Component::Repair)
        && st.elite_pool.len() >= 2
        && exec_node_crossover(env, st, node_id, safe_min_dual, lp_sol)
}

fn exec_node_repair(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    nid: NodeId,
    dual: f64,
    lp_sol: &LpSolution,
) -> bool {
    let (before, calls, mut tel, t0) = (
        st.metrics.lp_iters,
        st.repair_sched.repair_calls,
        LpTelemetry::default(),
        Timer::start(),
    );
    st.repair_sched.repair_calls = calls.saturating_add(1);
    let ctx = ElasticRepairCtx {
        orig_problem: env.orig_problem,
        reduced: &st.reduced,
        map: &st.map,
        cur_lb: &st.node_lb,
        cur_ub: &st.node_ub,
        lp_primal: &lp_sol.primal,
        lp_reduced_costs: Some(&lp_sol.reduced_costs),
        down_locks: &st.down_locks,
        up_locks: &st.up_locks,
        budget: env
            .budget
            .sub_budget((env.budget.remaining_secs() * 0.08).min(0.24)),
        seed: env
            .config
            .seed
            .wrapping_add(1_511 + st.nodes_processed * 23 + u64::from(calls) * 97),
        toggles: &env.config.toggles,
        allow_submip: env.config.allow_submip,
    };
    let res = try_elastic_feasibility_repair(&ctx, &mut st.metrics.lp_iters, &mut tel);
    let dt = t0.elapsed_s();
    st.heur.fp.lp_iters = st
        .heur
        .fp
        .lp_iters
        .saturating_add(st.metrics.lp_iters.saturating_sub(before));
    st.repair_sched.repair_next_lp = st
        .metrics
        .lp_iters
        .saturating_add(5_000u64.saturating_mul(1u64 << calls.min(3)));
    let (found, imp) = res.map_or((false, false), |(_, s)| {
        (
            true,
            st.try_accept_incumbent(env.orig_problem, s, nid, env.budget),
        )
    });
    st.metrics.heuristics_s += dt;
    st.metrics.telemetry.lp.merge(&tel);
    st.metrics
        .telemetry
        .record_heuristic("elastic_repair", found, imp, dt);
    if imp {
        st.repair_sched.last_synced_inc = st.inc.min_obj;
    }
    imp && st.inc.min_obj.is_some_and(|bm| gap_closed(bm, dual))
}

fn exec_node_crossover(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    nid: NodeId,
    dual: f64,
    lp_sol: &LpSolution,
) -> bool {
    let Some((x1, x2, bm)) = st
        .elite_pool
        .select_crossover_pair(env.orig_problem, st.repair_sched.xover_calls)
    else {
        return false;
    };
    let gd = st
        .open_nodes
        .peek()
        .map_or(dual, |t| t.dual_bound.min(dual))
        .max(st.root_min_dual);
    if !st.repair_sched.crossover_ready(
        st.metrics.lp_iters,
        st.nodes_processed,
        &st.heur,
        relative_gap(bm, gd),
    ) {
        return false;
    }
    let (x1_c, x2_c, before, calls) = (
        x1.to_vec(),
        x2.to_vec(),
        st.metrics.lp_iters,
        st.repair_sched.xover_calls,
    );
    st.repair_sched.xover_calls = calls.saturating_add(1);
    let (mut tel, t0) = (LpTelemetry::default(), Timer::start());
    let req = SubMipReq {
        orig_problem: env.orig_problem,
        reduced: &st.reduced,
        map: &st.map,
        cur_lb: &st.root_lb,
        cur_ub: &st.root_ub,
        lp_primal: &lp_sol.primal,
        lp_reduced_costs: Some(&lp_sol.reduced_costs),
        max_nodes: 60,
        budget: env
            .budget
            .sub_budget((env.budget.remaining_secs() * 0.08).min(0.22)),
        seed: env
            .config
            .seed
            .wrapping_add(1_607 + st.nodes_processed * 29 + u64::from(calls) * 103),
        toggles: &env.config.toggles,
    };
    let res =
        try_elite_crossover_submip(&req, (&x1_c, &x2_c, bm), &mut st.metrics.lp_iters, &mut tel);
    let dt = t0.elapsed_s();
    st.heur.rins_submip.lp_iters = st
        .heur
        .rins_submip
        .lp_iters
        .saturating_add(st.metrics.lp_iters.saturating_sub(before));
    let (found, imp) = res.map_or((false, false), |(_, s)| {
        (
            true,
            st.try_accept_incumbent(env.orig_problem, s, nid, env.budget),
        )
    });
    st.metrics.heuristics_s += dt;
    st.metrics.telemetry.lp.merge(&tel);
    st.metrics
        .telemetry
        .record_heuristic("elite_crossover", found, imp, dt);
    if imp {
        st.repair_sched.xover_zero_streak = 0;
        st.repair_sched.last_synced_inc = st.inc.min_obj;
        st.repair_sched.xover_next_lp = st.metrics.lp_iters.saturating_add(2_500);
        st.heur
            .sync_new_incumbent(st.inc.min_obj, st.metrics.lp_iters);
        return st.inc.min_obj.is_some_and(|m| gap_closed(m, dual));
    }
    st.repair_sched.xover_zero_streak = st.repair_sched.xover_zero_streak.saturating_add(1).min(5);
    st.repair_sched.xover_next_lp = st.metrics.lp_iters.saturating_add(
        6_000u64.saturating_mul(1u64 << u32::from(st.repair_sched.xover_zero_streak.min(4))),
    );
    false
}
