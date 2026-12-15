//! Deterministic in-tree (B&B node) primal heuristics, general-integer Objective Feasibility
//! Pump, and feasibility recovery.
//!
//! While no incumbent exists, schedules milestone-triggered in-tree Feasibility Jump,
//! Objective Feasibility Pump (via `DualSimplexSolver::solve_with_bounds_and_obj`),
//! in-tree RENS, and extended LP diving with strict per-call and cumulative work budgets.

use crate::index::NodeId;
use crate::lp::{Basis, DualSimplexSolver, LpConfig, LpSolution, LpStatus};
use crate::problem::VarType;
use crate::search::diving::{try_diving_heuristic, try_rins_dive};
use crate::search::feas_jump::{FeasJumpConfig, FeasJumpInput, try_feasibility_jump_with_bounds};
use crate::search::heuristics::{
    HeurCtx, polish_reduced_solution, try_rounding_heuristic, verify_original_solution,
};
use crate::search::submip::{SubMipReq, try_rens_submip, try_rins_submip};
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
const INT_TOL: f64 = 1e-6;

#[inline]
fn node_pruned(inc: &IncumbentTracker, node_safe_min_dual: f64) -> bool {
    inc.min_obj
        .is_some_and(|best_min| gap_closed(best_min, node_safe_min_dual))
}

#[inline]
fn xorshift64(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn round_and_hash_integers(
    cur_x: &[f64],
    cur_lb: &[f64],
    cur_ub: &[f64],
    int_cols: &[usize],
    x_tilde: &mut [f64],
) -> (f64, f64, u64) {
    let (mut max_frac, mut l1_dist, mut hash) = (0.0_f64, 0.0_f64, 0xcbf2_9ce4_8422_2325_u64);
    for &j in int_cols {
        let v = cur_x[j];
        let r = v.round().clamp(cur_lb[j], cur_ub[j]);
        x_tilde[j] = r;
        let diff = (v - r).abs();
        max_frac = max_frac.max(diff);
        l1_dist += diff;
        hash = (hash ^ (r as i64) as u64).wrapping_mul(0x0100_0000_01b3);
    }
    (max_frac, l1_dist, hash)
}

fn flip_int_var(j: usize, cur_val: f64, lb: f64, ub: f64, x_tilde: &mut [f64]) {
    let cur_t = x_tilde[j];
    let dir = if cur_t <= cur_val { 1.0 } else { -1.0 };
    let primary = (cur_t + dir).clamp(lb, ub);
    let target = if (primary - cur_t).abs() > 0.5 {
        primary
    } else {
        (cur_t - dir).clamp(lb, ub)
    };
    if (target - cur_t).abs() > 0.5 {
        x_tilde[j] = target;
    }
}

fn perturb_rounded_vector(
    ctx: &HeurCtx<'_>,
    cur_x: &[f64],
    int_cols: &[usize],
    strong_restart: bool,
    rng: &mut u64,
    x_tilde: &mut [f64],
) {
    if strong_restart {
        let mut flipped = 0usize;
        for &j in int_cols {
            let frac = (cur_x[j] - x_tilde[j]).abs();
            if ((xorshift64(rng) % 1000) as f64 / 1000.0) < frac + 0.15 {
                flip_int_var(j, cur_x[j], ctx.cur_lb[j], ctx.cur_ub[j], x_tilde);
                flipped += 1;
                if flipped >= int_cols.len().min(32) {
                    return;
                }
            }
        }
        if flipped > 0 {
            return;
        }
    }
    let mut ranked: Vec<(usize, f64)> = int_cols
        .iter()
        .map(|&j| (j, (cur_x[j] - x_tilde[j]).abs()))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let flip_count = (5 + (xorshift64(rng) as usize) % 10).min(ranked.len());
    for &(j, _) in ranked.iter().take(flip_count) {
        flip_int_var(j, cur_x[j], ctx.cur_lb[j], ctx.cur_ub[j], x_tilde);
    }
}

struct PumpWork {
    pump_lb: Vec<f64>,
    pump_ub: Vec<f64>,
    fp_obj: Vec<f64>,
    obj_norm: Vec<f64>,
}

impl PumpWork {
    fn new(ctx: &HeurCtx<'_>) -> Self {
        let scale = ctx.lp.obj.iter().fold(1.0_f64, |acc, &c| acc.max(c.abs()));
        Self {
            pump_lb: ctx.cur_lb.to_vec(),
            pump_ub: ctx.cur_ub.to_vec(),
            fp_obj: vec![0.0_f64; ctx.lp.num_cols],
            obj_norm: ctx.lp.obj.iter().map(|&c| c / scale).collect(),
        }
    }

    fn prepare_step(
        &mut self,
        ctx: &HeurCtx<'_>,
        cur_x: &[f64],
        x_tilde: &[f64],
        int_cols: &[usize],
        alpha: f64,
        perturbed: bool,
    ) {
        self.pump_lb.copy_from_slice(ctx.cur_lb);
        self.pump_ub.copy_from_slice(ctx.cur_ub);
        for (dst, &c) in self.fp_obj.iter_mut().zip(self.obj_norm.iter()) {
            *dst = alpha * c;
        }
        for &j in int_cols {
            let (xt, lb, ub) = (x_tilde[j], ctx.cur_lb[j], ctx.cur_ub[j]);
            if xt <= lb + 1e-9 {
                self.fp_obj[j] += 1.0;
            } else if xt >= ub - 1e-9 {
                self.fp_obj[j] -= 1.0;
            } else if !perturbed {
                let diff = cur_x[j] - xt;
                if diff > INT_TOL {
                    self.pump_lb[j] = xt;
                    self.fp_obj[j] += 1.0;
                } else if diff < -INT_TOL {
                    self.pump_ub[j] = xt;
                    self.fp_obj[j] -= 1.0;
                }
            }
        }
    }
}

fn verify_pump_candidate(ctx: &HeurCtx<'_>, candidate: &[f64]) -> Option<(f64, Vec<f64>)> {
    let mut polished = candidate.to_vec();
    polish_reduced_solution(ctx.reduced, &mut polished);
    let orig_sol = ctx.map.unmap_solution(&polished);
    verify_original_solution(ctx.orig_problem, &orig_sol).map(|obj| (obj, orig_sol))
}

fn solve_pump_lp(
    ctx: &HeurCtx<'_>,
    lp_solver: &mut DualSimplexSolver,
    work: &PumpWork,
    cur_basis: &Basis,
    pump_iter: usize,
    lp_iters_used: &mut u64,
) -> Option<LpSolution> {
    let step_iters = ctx.budget.remaining_lp_iters(*lp_iters_used, 1_000) as u64;
    if step_iters == 0 {
        return None;
    }
    let lp_cfg = LpConfig {
        max_iters: step_iters,
        time_limit_s: ctx.budget.lp_time_limit_s(0.08),
        seed: ctx.seed.wrapping_add(pump_iter as u64 + 1),
        ..LpConfig::default()
    };
    let mut sol = lp_solver.solve_with_bounds_and_obj(
        &work.pump_lb,
        &work.pump_ub,
        Some(&work.fp_obj),
        Some(cur_basis),
        &lp_cfg,
    );
    *lp_iters_used += sol.iters;
    if matches!(sol.status, LpStatus::NumericalError | LpStatus::Infeasible)
        && !ctx.budget.is_time_exceeded()
    {
        let retry_iters = ctx.budget.remaining_lp_iters(*lp_iters_used, 1_000) as u64;
        if retry_iters > 0 {
            let cfg = LpConfig {
                max_iters: retry_iters,
                use_scaling: true,
                ..lp_cfg
            };
            sol = lp_solver.solve_with_bounds_and_obj(
                ctx.cur_lb,
                ctx.cur_ub,
                Some(&work.fp_obj),
                None,
                &cfg,
            );
            *lp_iters_used += sol.iters;
        }
    }
    (sol.status == LpStatus::Optimal).then_some(sol)
}

/// Deterministic Objective Feasibility Pump (Fischetti-Glover-Lodi / Bertacco-Fischetti-Lodi)
/// operating via warm-started `DualSimplexSolver::solve_with_bounds_and_obj`.
pub(super) fn try_feasibility_pump(
    ctx: &HeurCtx<'_>,
    lp_solver: &mut DualSimplexSolver,
    max_pump_iters: usize,
    lp_iters_used: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    let n = ctx.lp.num_cols;
    if n == 0 || ctx.budget.remaining_secs() <= 0.02 || ctx.budget.lp_iters_exceeded(*lp_iters_used)
    {
        return None;
    }
    let int_cols: Vec<usize> = (0..n)
        .filter(|&j| {
            matches!(
                ctx.reduced.vars[j].var_type,
                VarType::Binary | VarType::Integer
            ) && (ctx.cur_ub[j] - ctx.cur_lb[j]) > 1e-9
        })
        .collect();
    if int_cols.is_empty() {
        return None;
    }

    let (mut cur_x, mut cur_basis) = (ctx.lp_primal.to_vec(), ctx.basis.clone());
    let mut x_tilde = cur_x.clone();
    let mut work = PumpWork::new(ctx);
    let mut seen_hashes = Vec::with_capacity(max_pump_iters);
    let mut rng = ctx.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let (mut alpha, mut stall_count, mut prev_l1) = (0.35_f64, 0u32, f64::INFINITY);
    let has_continuous = int_cols.len() < n;

    for pump_iter in 0..max_pump_iters {
        if ctx.budget.is_time_exceeded() || ctx.budget.lp_iters_exceeded(*lp_iters_used) {
            break;
        }
        let (max_frac, l1_dist, hash) =
            round_and_hash_integers(&cur_x, ctx.cur_lb, ctx.cur_ub, &int_cols, &mut x_tilde);
        if max_frac <= INT_TOL
            && let Some(found) = verify_pump_candidate(ctx, &cur_x)
        {
            return Some(found);
        }
        if !has_continuous
            && l1_dist <= 2.5
            && let Some(found) = verify_pump_candidate(ctx, &x_tilde)
        {
            return Some(found);
        }

        let is_cycle = seen_hashes.contains(&hash);
        let mut perturbed = false;
        if is_cycle || (pump_iter > 0 && l1_dist >= prev_l1 - 1e-5) {
            stall_count += 1;
            if is_cycle || stall_count >= 2 {
                let strong = stall_count >= 3;
                perturb_rounded_vector(ctx, &cur_x, &int_cols, strong, &mut rng, &mut x_tilde);
                perturbed = true;
                if strong {
                    (stall_count, alpha) = (0, 0.0);
                }
            }
        } else {
            stall_count = 0;
        }
        seen_hashes.push(hash);
        prev_l1 = l1_dist;

        work.prepare_step(ctx, &cur_x, &x_tilde, &int_cols, alpha, perturbed);
        alpha *= 0.80;

        let Some(sol) = solve_pump_lp(ctx, lp_solver, &work, &cur_basis, pump_iter, lp_iters_used)
        else {
            break;
        };
        cur_x = sol.primal;
        cur_basis = sol.basis;
    }

    let (max_frac, _, _) =
        round_and_hash_integers(&cur_x, ctx.cur_lb, ctx.cur_ub, &int_cols, &mut x_tilde);
    (max_frac <= INT_TOL)
        .then(|| verify_pump_candidate(ctx, &cur_x))
        .flatten()
}

struct NodeHeurInput<'a> {
    node_id: NodeId,
    safe_min_dual: f64,
    lp_sol: &'a LpSolution,
}

/// Runs periodic node-level heuristics in serial B&B. Returns `true` if node is now pruned by bound.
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
    env.config.allow_submip && run_serial_node_rins(env, st, &n)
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

fn run_node_rounding(env: &TreeEnv<'_>, st: &mut TreeState, n: &NodeHeurInput<'_>) -> bool {
    let no_inc = st.inc.min_obj.is_none();
    let ok = if no_inc {
        st.nodes_processed.is_multiple_of(8)
    } else {
        st.nodes_processed.is_multiple_of(32)
            && st.rounding_lp_iters.saturating_mul(25) <= st.metrics.lp_iters + 500
    };
    if !ok {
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
    st.rounding_lp_iters += st.metrics.lp_iters.saturating_sub(before);
    imp && node_pruned(&st.inc, n.safe_min_dual)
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

fn run_node_feas_jump(env: &TreeEnv<'_>, st: &mut TreeState, n: &NodeHeurInput<'_>) -> bool {
    let ms = matches!(
        st.nodes_processed,
        32 | 64 | 128 | 256 | 1024 | 4096 | 8192 | 16384
    );
    if !env.config.allow_submip
        || !ms
        || !can_run_heur(env, st, st.in_tree_fj_calls, MAX_IN_TREE_FJ_CALLS, 0.3)
        || st.in_tree_fj_lp_iters.saturating_mul(10) > st.metrics.lp_iters + 2_000
    {
        return false;
    }
    st.in_tree_fj_calls += 1;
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
    st.in_tree_fj_lp_iters += st.metrics.lp_iters.saturating_sub(before);
    imp && node_pruned(&st.inc, n.safe_min_dual)
}

fn run_node_feas_pump(env: &TreeEnv<'_>, st: &mut TreeState, n: &NodeHeurInput<'_>) -> bool {
    if !env.config.allow_submip
        || !matches!(st.nodes_processed, 16 | 128 | 512 | 2048 | 8192)
        || !can_run_heur(env, st, st.in_tree_fp_calls, MAX_IN_TREE_FP_CALLS, 0.3)
        || st.in_tree_fp_lp_iters.saturating_mul(10) > st.metrics.lp_iters + 2_000
    {
        return false;
    }
    st.in_tree_fp_calls += 1;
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
    st.in_tree_fp_lp_iters += st.metrics.lp_iters.saturating_sub(before);
    imp && node_pruned(&st.inc, n.safe_min_dual)
}

fn run_node_rens(env: &TreeEnv<'_>, st: &mut TreeState, n: &NodeHeurInput<'_>) -> bool {
    if !env.config.allow_submip
        || !matches!(st.nodes_processed, 64 | 512 | 4096)
        || !can_run_heur(env, st, st.in_tree_rens_calls, MAX_IN_TREE_RENS_CALLS, 0.35)
    {
        return false;
    }
    st.in_tree_rens_calls += 1;
    let seed = env.config.seed.wrapping_add(503 + st.nodes_processed * 13);
    let cap_s = (env.budget.remaining_secs() * 0.08).min(0.18);
    run_node_submip(
        env,
        st,
        Component::Rens,
        n,
        (true, 60, cap_s, seed),
        try_rens_submip,
    ) && node_pruned(&st.inc, n.safe_min_dual)
}

fn run_node_diving(env: &TreeEnv<'_>, st: &mut TreeState, n: &NodeHeurInput<'_>) -> bool {
    let ms = matches!(
        st.nodes_processed,
        25 | 100 | 300 | 800 | 2000 | 5000 | 12000
    );
    if !ms || !can_run_heur(env, st, st.in_tree_dive_calls, MAX_IN_TREE_DIVE_CALLS, 0.25) {
        return false;
    }
    let extended = st.nodes_processed > 800;
    if extended && st.in_tree_dive_lp_iters.saturating_mul(10) > st.metrics.lp_iters + 2_000 {
        return false;
    }
    st.in_tree_dive_calls += 1;
    let mode = match st.nodes_processed {
        2000 => 4,
        5000 => 1,
        12000 => 2,
        k => ((k / 25) % 4) as u8,
    };
    let opts = (
        if extended { 0.15 } else { 0.18 },
        env.config.seed.wrapping_add(st.nodes_processed),
        None,
        800,
    );
    let before = st.metrics.lp_iters;
    let imp = run_node_heur_with_ctx(env, st, Component::Diving, n, opts, |ctx, s, iters| {
        try_diving_heuristic(ctx, s, mode, 120, iters)
    });
    st.in_tree_dive_lp_iters += st.metrics.lp_iters.saturating_sub(before);
    imp && node_pruned(&st.inc, n.safe_min_dual)
}

fn run_serial_node_rins(env: &TreeEnv<'_>, st: &mut TreeState, n: &NodeHeurInput<'_>) -> bool {
    let Some(inc_sol) = st.inc.orig_sol.clone() else {
        return false;
    };
    let submip_ms = matches!(
        st.nodes_processed,
        256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384
    );
    if submip_ms
        && env.budget.remaining_secs() > 0.25
        && !env.budget.lp_iters_exceeded(st.metrics.lp_iters)
        && run_node_submip(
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
        )
        && node_pruned(&st.inc, n.safe_min_dual)
    {
        return true;
    }

    if st.inc.min_obj != st.last_rins_inc_obj {
        (st.last_rins_inc_obj, st.in_tree_rins_zero_yield) = (st.inc.min_obj, 0);
    }
    if st.nodes_processed.is_multiple_of(256)
        && st.in_tree_rins_zero_yield < 2
        && st.rins_dive_lp_iters.saturating_mul(25) <= st.metrics.lp_iters + 1000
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
        st.rins_dive_lp_iters += st.metrics.lp_iters.saturating_sub(before);
        if imp {
            (st.last_rins_inc_obj, st.in_tree_rins_zero_yield) = (st.inc.min_obj, 0);
            return node_pruned(&st.inc, n.safe_min_dual);
        }
        st.in_tree_rins_zero_yield = st.in_tree_rins_zero_yield.saturating_add(1);
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::Budget;
    use crate::index::ColIdx;
    use crate::lp::LpProblem;
    use crate::presolve::PresolveMap;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, Variable};
    use crate::search::types::compute_var_locks;

    #[test]
    fn feasibility_pump_finds_verified_feasible_on_equality_mip() {
        let vars = vec![
            Variable {
                name: "x0".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 4.0,
            },
            Variable {
                name: "x1".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 3.0,
            },
            Variable {
                name: "x2".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 2.0,
            },
            Variable {
                name: "y".to_string(),
                var_type: VarType::Integer,
                lb: 0.0,
                ub: 4.0,
                obj: 1.0,
            },
            Variable {
                name: "z".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 3.0,
                obj: 0.5,
            },
        ];
        let rows = vec![
            ConstraintRow {
                name: "sos1".to_string(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "bal".to_string(),
                sense: RowSense::Eq,
                lhs: 5.0,
                rhs: 5.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(3), ColIdx(4)],
                vals: vec![2.0, 3.0, 4.0, 1.0, -1.0],
            },
        ];
        let prob = MipProblem::new(
            "fp_eq_test".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let map = PresolveMap {
            orig_num_vars: prob.num_vars(),
            reduced_to_orig: (0..prob.num_vars()).collect(),
            fixed_values: vec![None; prob.num_vars()],
            postsolve_ops: Vec::new(),
        };
        let lp = LpProblem::from_mip(&prob, None, None);
        let (down_locks, up_locks) = compute_var_locks(&lp);
        let mut solver = DualSimplexSolver::new(&lp, true);
        let root_sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &LpConfig::default());
        assert_eq!(root_sol.status, LpStatus::Optimal);

        let ctx = HeurCtx {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            lp: &lp,
            cur_lb: &lp.col_lb,
            cur_ub: &lp.col_ub,
            lp_primal: &root_sol.primal,
            basis: &root_sol.basis,
            down_locks: &down_locks,
            up_locks: &up_locks,
            budget: Budget::unbounded(),
            seed: 42,
            best_min_obj: None,
            max_repair_iters: 800,
        };
        let mut iters1 = 0u64;
        let res1 = try_feasibility_pump(&ctx, &mut solver, 20, &mut iters1);
        let mut iters2 = 0u64;
        let mut solver2 = DualSimplexSolver::new(&lp, true);
        let res2 = try_feasibility_pump(&ctx, &mut solver2, 20, &mut iters2);
        assert!(res1.is_some(), "FP must find feasible on equality MIP");
        assert_eq!(res1, res2, "FP must be deterministic for fixed seed");
        if let Some((_, sol)) = res1 {
            assert!(verify_original_solution(&prob, &sol).is_some());
        }
    }
}
