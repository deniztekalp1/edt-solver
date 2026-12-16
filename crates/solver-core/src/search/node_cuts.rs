//! Selective shallow-node cutting planes on `[node_lb, node_ub]`.
//!
//! Runs local GMI, bound-substituted c-MIR, and lifted knapsack cover separation at
//! selected shallow B&B nodes (`1 <= depth <= 6`) on a temporary `LpProblem` clone so
//! local cuts NEVER leak into the global `LpProblem`, `DualSimplexSolver`, or sibling nodes.

use crate::budget::Timer;
use crate::index::ColIdx;
use crate::lp::{DualSimplexSolver, LpConfig, LpSolution, LpStatus, solve_lp_with_basis};
use crate::search::cut_pool::try_reactivate_global_pool_cuts;
use crate::search::heuristics::{polish_reduced_solution, verify_original_solution};
use crate::search::leaf::{
    debug_sol_in_node, paranoia_assert_node_not_pruned, paranoia_check_node_bounds,
};
use crate::search::node::{build_node_lp_config, node_safe_dual};
use crate::search::node_cut_sep::{
    LocalCut, LocalNodeMeta, LocalSepCtx, select_orthogonal_cuts, separate_all_local_cuts,
};
use crate::search::submip::{RcFixInput, apply_local_reduced_cost_fixing};
use crate::search::types::{SearchNode, gap_closed, is_integer_feasible};
use crate::search::{LoopControl, TreeEnv, TreeState};
use crate::toggles::Component;

const MAX_SHALLOW_DEPTH: u32 = 6;
const MAX_NODE_CUT_ROWS: usize = 4_000;
const MAX_NODE_CUT_COLS: usize = 6_000;
const MAX_NODE_CUT_LP_ITER_PCT: u64 = 12;
const MIN_FRAC_VARS: usize = 2;

fn should_try_node_cuts(env: &TreeEnv<'_>, st: &TreeState, depth: u32, primal: &[f64]) -> bool {
    let allow_depth =
        (1..=MAX_SHALLOW_DEPTH).contains(&depth) || (depth == 0 && st.restart.restarts_done > 0);
    if !env.enable_cuts
        || !env.config.toggles.is_enabled(Component::NodeCuts)
        || !allow_depth
        || st.lp.num_rows == 0
        || st.lp.num_rows > MAX_NODE_CUT_ROWS
        || st.lp.num_cols > MAX_NODE_CUT_COLS
        || env.budget.is_time_exceeded()
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
        || env.budget.remaining_lp_iters(st.metrics.lp_iters, 1) == 0
    {
        return false;
    }

    if st.node_cut_lp_iters > 0
        && st.node_cut_lp_iters.saturating_mul(100)
            > st.metrics.lp_iters.saturating_mul(MAX_NODE_CUT_LP_ITER_PCT)
    {
        return false;
    }

    let base_interval: u64 = if st.lp.num_rows <= 100 {
        match depth {
            1..=5 => 1,
            _ => 2,
        }
    } else if st.lp.num_rows <= 600 {
        match depth {
            1..=3 => 1,
            4 => 2,
            _ => 4,
        }
    } else {
        match depth {
            1..=2 => 1,
            3..=4 => 4,
            _ => 8,
        }
    };
    let interval = if st.node_cut_zero_gain_streak >= 16 {
        if depth >= 3 {
            return false;
        }
        base_interval * 8
    } else if st.node_cut_zero_gain_streak >= 8 {
        base_interval * 4
    } else if st.node_cut_zero_gain_streak >= 4 {
        base_interval * 2
    } else {
        base_interval
    };
    if interval > 1 && !st.nodes_processed.is_multiple_of(interval) {
        return false;
    }

    let mut frac_count = 0usize;
    for &j in &st.int_vars {
        let x = primal[j];
        if (x - x.round()).abs() > 1e-6 {
            frac_count += 1;
            if frac_count >= MIN_FRAC_VARS {
                return true;
            }
        }
    }
    false
}

fn paranoia_verify_local_cuts(env: &TreeEnv<'_>, st: &TreeState, cuts: &[LocalCut], label: &str) {
    if let Some(dbg) = env.debug_sol
        && dbg.in_reduced_box(&st.map.reduced_to_orig, &st.node_lb, &st.node_ub)
    {
        for cut in cuts {
            let orig_cols: Vec<ColIdx> = cut
                .cols
                .iter()
                .map(|&c| ColIdx(st.map.reduced_to_orig[c] as u32))
                .collect();
            dbg.check_le_cut(&orig_cols, &cut.vals, cut.rhs, label);
        }
    }
}

fn record_node_cut_round_stats(
    st: &mut TreeState,
    pool: &[LocalCut],
    selected: &[LocalCut],
    sep_s: f64,
) {
    for fam in ["node_gmi", "node_cmir", "node_cover"] {
        let generated = pool.iter().filter(|c| c.family == fam).count() as u64;
        if generated > 0 {
            st.metrics
                .telemetry
                .record_cut_generated(fam, generated, sep_s);
        }
    }
    let added = selected.len() as u64;
    st.node_cuts_applied += added;
    st.metrics.cuts_applied += added;
    for cut in selected {
        st.metrics.telemetry.record_cut_applied(cut.family);
    }
}

fn record_node_cut_bound_gain(st: &mut TreeState, selected: &[LocalCut], gain: f64) {
    if gain <= 0.0 || selected.is_empty() {
        return;
    }
    let share = gain / (selected.len() as f64);
    for cut in selected {
        st.metrics
            .telemetry
            .record_cut_bound_gain(cut.family, share);
    }
}

pub(super) fn try_admit_local_cut_primal(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    node_id: crate::index::NodeId,
    primal: &[f64],
) {
    if !is_integer_feasible(primal, &st.int_vars) {
        return;
    }
    if st.has_continuous {
        let max_iters = env.budget.remaining_lp_iters(st.metrics.lp_iters, 500) as u64;
        if max_iters > 0 && !env.budget.is_time_exceeded() {
            let mut fix_lb = st.node_lb.clone();
            let mut fix_ub = st.node_ub.clone();
            for &j in &st.int_vars {
                let r = primal[j].round().clamp(fix_lb[j], fix_ub[j]);
                fix_lb[j] = r;
                fix_ub[j] = r;
            }
            let mut unscaled = DualSimplexSolver::new(&st.lp, false);
            let cfg = LpConfig {
                use_scaling: false,
                primal_tol: 1e-9,
                dual_tol: 1e-9,
                max_iters,
                time_limit_s: env.budget.lp_time_limit_s(0.02),
                seed: env.config.seed.wrapping_add(node_id.0),
                ..LpConfig::default()
            };
            let exact = unscaled.solve_with_bounds(&fix_lb, &fix_ub, None, &cfg);
            st.metrics.lp_iters += exact.iters;
            st.metrics.telemetry.lp.merge(&unscaled.take_telemetry());
            if exact.status == LpStatus::Optimal {
                let mut polished = exact.primal;
                polish_reduced_solution(&st.reduced, &mut polished);
                let orig_vals = st.map.unmap_solution(&polished);
                if verify_original_solution(env.orig_problem, &orig_vals).is_some() {
                    st.try_accept_incumbent(env.orig_problem, orig_vals, node_id, env.budget);
                    return;
                }
            }
        }
    }
    let mut polished = primal.to_vec();
    polish_reduced_solution(&st.reduced, &mut polished);
    let orig_vals = st.map.unmap_solution(&polished);
    if verify_original_solution(env.orig_problem, &orig_vals).is_some() {
        st.try_accept_incumbent(env.orig_problem, orig_vals, node_id, env.budget);
    }
}

fn build_local_cut_lp_config(
    env: &TreeEnv<'_>,
    st: &TreeState,
    node_id: u64,
    depth: u32,
    round: usize,
) -> Option<LpConfig> {
    let per_node_cap = if st.lp.num_rows <= 150 {
        400
    } else if depth <= 2 {
        250
    } else {
        150
    };
    let pct_budget = st.metrics.lp_iters.saturating_mul(MAX_NODE_CUT_LP_ITER_PCT) / 100;
    let allowed_cap = if st.node_cut_lp_iters == 0 {
        per_node_cap.min(usize::try_from(pct_budget.max(120)).unwrap_or(usize::MAX))
    } else {
        let rem = pct_budget.saturating_sub(st.node_cut_lp_iters);
        per_node_cap.min(usize::try_from(rem).unwrap_or(usize::MAX))
    };
    if allowed_cap == 0 {
        return None;
    }
    let max_iters = env
        .budget
        .remaining_lp_iters(st.metrics.lp_iters, allowed_cap) as u64;
    if max_iters == 0 {
        return None;
    }
    let base = build_node_lp_config(
        env.budget,
        st.metrics.lp_iters,
        env.config
            .seed
            .wrapping_add(node_id.wrapping_mul(31))
            .wrapping_add(round as u64),
        st.inc.min_obj,
        env.obj_is_integral,
    );
    Some(LpConfig {
        max_iters,
        time_limit_s: env.budget.lp_time_limit_s(0.03),
        ..base
    })
}

/// Applies node-level local reduced-cost fixing on `[st.node_lb, st.node_ub]`.
pub(super) fn try_serial_local_rc_fix(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    lp_sol: &LpSolution,
    extra_changes: &mut Vec<crate::search::types::BoundChange>,
    dbg_in_node: bool,
) -> Option<LoopControl> {
    let best_min = st.inc.min_obj?;
    let exact_dual = lp_sol.safe_dual_bound?;
    let rc_in = RcFixInput {
        reduced: &st.reduced,
        reduced_costs: &lp_sol.reduced_costs,
        basis: &lp_sol.basis,
        exact_dual,
        orig_sense: env.orig_problem.obj_sense,
        inc_min_obj: best_min,
    };
    if !apply_local_reduced_cost_fixing(&rc_in, &mut st.node_lb, &mut st.node_ub, extra_changes) {
        let still_better = debug_sol_in_node(
            env.debug_sol,
            env.orig_problem,
            &st.map.reduced_to_orig,
            st.inc.min_obj,
            (&st.root_lb, &st.root_ub),
        );
        paranoia_assert_node_not_pruned(dbg_in_node && still_better, "node_local_rc_infeas");
        st.metrics.telemetry.search.nodes_pruned_bound += 1;
        if !st.maybe_propagate_global_units() {
            st.open_nodes.clear();
            st.active_plunge = None;
            return Some(LoopControl::Break);
        }
        st.plunge_steps = 0;
        return Some(LoopControl::Continue);
    }
    paranoia_check_node_bounds(
        dbg_in_node,
        env.debug_sol,
        env.orig_problem,
        &st.map.reduced_to_orig,
        st.inc.min_obj,
        (&st.node_lb, &st.node_ub),
        "node_local_rc_fix",
    );
    None
}

enum RoundOutcome {
    Fathomed,
    Done(Option<Box<LpSolution>>),
}

fn separate_followup_round(
    env: &TreeEnv<'_>,
    st: &TreeState,
    local_lp: &crate::lp::LpProblem,
    sol: &LpSolution,
    meta: &LocalNodeMeta,
    depth_and_limit: (u32, usize),
) -> (Vec<LocalCut>, Vec<LocalCut>, f64) {
    let (depth, cut_limit) = depth_and_limit;
    let next_t0 = Timer::start();
    let ctx_next = LocalSepCtx::build(
        &st.reduced,
        local_lp,
        &sol.primal,
        (&st.node_lb, &st.node_ub),
        meta.flags(),
        meta.orig_num_rows,
    );
    let pool = separate_all_local_cuts(&ctx_next, &sol.basis, &env.config.toggles, depth);
    let sep_s = next_t0.elapsed_s();
    paranoia_verify_local_cuts(env, st, &pool, "shallow_node_cut_r1");
    let sel = select_orthogonal_cuts(
        &pool,
        &local_lp.obj,
        ctx_next.max_cut_nnz,
        cut_limit,
        local_lp.num_rows,
    );
    (pool, sel, sep_s)
}

fn fathom_from_cut_lp(st: &mut TreeState, status: LpStatus, dbg_in_node: bool) -> RoundOutcome {
    let is_infeas = status == LpStatus::Infeasible;
    paranoia_assert_node_not_pruned(
        dbg_in_node,
        if is_infeas {
            "node_cuts_infeasible"
        } else {
            "node_cuts_dual_cutoff"
        },
    );
    st.node_cut_zero_gain_streak = 0;
    if is_infeas {
        st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
    } else {
        st.metrics.telemetry.search.nodes_pruned_bound += 1;
    }
    st.plunge_steps = 0;
    RoundOutcome::Fathomed
}

fn process_optimal_cut_lp(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    node_id: crate::index::NodeId,
    sol: &LpSolution,
    selected: &[LocalCut],
    dbg_in_node: bool,
    best_safe_dual: &mut f64,
) -> (bool, f64) {
    let cand_dual = node_safe_dual(
        sol,
        *best_safe_dual,
        env.orig_problem.obj_sense,
        env.obj_is_integral,
    );
    if dbg_in_node && let Some(dbg) = env.debug_sol {
        dbg.check_min_dual(env.orig_problem, cand_dual, "node_cuts_safe_dual");
    }
    let round_gain = (cand_dual - *best_safe_dual).max(0.0);
    record_node_cut_bound_gain(st, selected, round_gain);
    try_admit_local_cut_primal(env, st, node_id, &sol.primal);
    if cand_dual > *best_safe_dual {
        *best_safe_dual = cand_dual;
    }
    let fathomed = st
        .inc
        .min_obj
        .is_some_and(|bm| gap_closed(bm, *best_safe_dual));
    if fathomed {
        st.node_cut_zero_gain_streak = 0;
        st.metrics.telemetry.search.nodes_pruned_bound += 1;
        st.plunge_steps = 0;
    }
    (fathomed, round_gain)
}

fn run_local_cut_rounds(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    node: &SearchNode,
    meta: &LocalNodeMeta,
    seed: (Vec<LocalCut>, Vec<LocalCut>, f64, &crate::lp::Basis),
    dbg_in_node: bool,
    node_safe_min_dual: &mut f64,
) -> RoundOutcome {
    let (mut cur_pool, mut selected, mut cur_sep_s, init_basis) = seed;
    let mut local_lp = st.lp.clone();
    local_lp.col_lb.copy_from_slice(&st.node_lb);
    local_lp.col_ub.copy_from_slice(&st.node_ub);
    let mut local_basis = init_basis.clone();

    let mut best_safe_dual = *node_safe_min_dual;
    let mut best_cut_sol: Option<Box<LpSolution>> = None;
    let cut_limit = if node.depth <= 2 { 24 } else { 16 };
    let max_rounds = if st.lp.num_rows <= 100 {
        match node.depth {
            1..=2 => 4,
            3..=4 => 2,
            _ => 1,
        }
    } else if node.depth <= 2 && st.lp.num_rows <= 600 {
        3
    } else if node.depth <= 2 && st.lp.num_rows <= 1_500 {
        2
    } else {
        1
    };

    for round in 0..max_rounds {
        let batch: Vec<(Vec<usize>, Vec<f64>, f64, f64)> = selected
            .iter()
            .map(|c| (c.cols.clone(), c.vals.clone(), f64::NEG_INFINITY, c.rhs))
            .collect();
        let added = local_lp.add_rows_batch(&batch);
        if added == 0 {
            break;
        }
        local_basis.extend_for_new_rows(local_lp.num_cols, added);
        record_node_cut_round_stats(st, &cur_pool, &selected, cur_sep_s);

        let Some(lp_cfg) = build_local_cut_lp_config(env, st, node.id.0, node.depth, round) else {
            break;
        };
        let sol = solve_lp_with_basis(&local_lp, &local_basis, &lp_cfg);
        st.metrics.lp_iters += sol.iters;
        st.node_cut_lp_iters += sol.iters;
        st.metrics.telemetry.lp.merge(&sol.telemetry);

        match sol.status {
            LpStatus::Infeasible | LpStatus::DualCutoff => {
                return fathom_from_cut_lp(st, sol.status, dbg_in_node);
            }
            LpStatus::Optimal => {
                let prev_dual = best_safe_dual;
                let (fathomed, round_gain) = process_optimal_cut_lp(
                    env,
                    st,
                    node.id,
                    &sol,
                    &selected,
                    dbg_in_node,
                    &mut best_safe_dual,
                );
                if best_safe_dual > prev_dual {
                    *node_safe_min_dual = best_safe_dual;
                    best_cut_sol = Some(Box::new(sol.clone()));
                }
                if fathomed {
                    return RoundOutcome::Fathomed;
                }
                let should_next = round + 1 < max_rounds
                    && sol.iters <= 120
                    && round_gain >= 1e-4 * (1.0 + best_safe_dual.abs())
                    && !env.budget.is_time_exceeded()
                    && !env.budget.lp_iters_exceeded(st.metrics.lp_iters)
                    && st.node_cut_lp_iters.saturating_mul(100)
                        <= st.metrics.lp_iters.saturating_mul(MAX_NODE_CUT_LP_ITER_PCT);
                if !should_next {
                    break;
                }
                let (next_pool, next_sel, next_s) = separate_followup_round(
                    env,
                    st,
                    &local_lp,
                    &sol,
                    meta,
                    (node.depth, cut_limit),
                );
                if next_sel.is_empty() {
                    break;
                }
                cur_pool = next_pool;
                selected = next_sel;
                cur_sep_s = next_s;
                local_basis = sol.basis;
            }
            LpStatus::TimeLimit
            | LpStatus::IterationLimit
            | LpStatus::NumericalError
            | LpStatus::Unbounded => break,
        }
    }

    RoundOutcome::Done(best_cut_sol)
}

/// Attempts selective shallow-node cutting planes on `node` without mutating global `st.lp`.
///
/// Updates `*node_safe_min_dual` whenever local cuts tighten the safe dual bound, and returns
/// `true` if the node was fathomed (`Infeasible`, `DualCutoff`, or closed gap).
pub(super) fn try_shallow_node_cuts(
    env: &TreeEnv<'_>,
    st: &mut TreeState,
    node: &mut SearchNode,
    sol_and_dbg: (&LpSolution, bool),
    node_safe_min_dual: &mut f64,
) -> bool {
    let (lp_sol, dbg_in_node) = sol_and_dbg;
    if try_reactivate_global_pool_cuts(env, st, node, lp_sol, dbg_in_node, node_safe_min_dual) {
        return true;
    }
    if !should_try_node_cuts(env, st, node.depth, &lp_sol.primal) {
        return false;
    }

    let total_t0 = Timer::start();
    let meta = LocalNodeMeta::build(
        &st.reduced,
        &st.lp,
        (&st.root_lb, &st.root_ub),
        (&st.node_lb, &st.node_ub),
    );
    let cut_limit = if node.depth <= 2 { 24 } else { 16 };
    let sep_t0 = Timer::start();
    let ctx0 = LocalSepCtx::build(
        &st.reduced,
        &st.lp,
        &lp_sol.primal,
        (&st.node_lb, &st.node_ub),
        meta.flags(),
        meta.orig_num_rows,
    );
    let pool0 = separate_all_local_cuts(&ctx0, &lp_sol.basis, &env.config.toggles, node.depth);
    let sep_s0 = sep_t0.elapsed_s();
    paranoia_verify_local_cuts(env, st, &pool0, "shallow_node_cut_r0");
    let selected = select_orthogonal_cuts(
        &pool0,
        &st.lp.obj,
        ctx0.max_cut_nnz,
        cut_limit,
        st.lp.num_rows,
    );
    if env.config.toggles.is_enabled(Component::GlobalCutPool)
        && node.depth == 0
        && node.bound_changes.is_empty()
        && st.node_lb == st.root_lb
        && st.node_ub == st.root_ub
    {
        for cut in &selected {
            st.global_cut_pool.insert_global_cut(
                cut.cols.clone(),
                cut.vals.clone(),
                cut.rhs,
                cut.family,
                false,
                None,
            );
        }
    }
    if selected.is_empty() {
        st.node_cut_zero_gain_streak = st.node_cut_zero_gain_streak.saturating_add(1);
        st.metrics.cuts_s += total_t0.elapsed_s();
        return false;
    }

    let init_safe_dual = *node_safe_min_dual;
    let outcome = run_local_cut_rounds(
        env,
        st,
        node,
        &meta,
        (pool0, selected, sep_s0, &lp_sol.basis),
        dbg_in_node,
        node_safe_min_dual,
    );
    st.metrics.cuts_s += total_t0.elapsed_s();

    let best_cut_sol = match outcome {
        RoundOutcome::Fathomed => return true,
        RoundOutcome::Done(sol) => sol,
    };

    if *node_safe_min_dual - init_safe_dual >= 1e-5 * (1.0 + init_safe_dual.abs()) {
        st.node_cut_zero_gain_streak = 0;
    } else {
        st.node_cut_zero_gain_streak = st.node_cut_zero_gain_streak.saturating_add(1);
    }

    if let Some(ref cut_sol) = best_cut_sol
        && try_serial_local_rc_fix(env, st, cut_sol, &mut node.bound_changes, dbg_in_node).is_some()
    {
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use crate::budget::Budget;
    use crate::index::ColIdx;
    use crate::paranoia::DebugSolution;
    use crate::presolve::PresolveMap;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::search::run_branch_and_bound;
    use crate::search::types::{SearchConfig, SearchProblem};
    use crate::stats::SolveStatus;
    use crate::toggles::{Component, SolverToggles};

    fn bin(name: &str, obj: f64) -> Variable {
        Variable {
            name: name.to_string(),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj,
        }
    }

    fn le_row(name: &str, cols: &[u32], vals: &[f64], rhs: f64) -> ConstraintRow {
        ConstraintRow {
            name: name.to_string(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs,
            cols: cols.iter().copied().map(ColIdx).collect(),
            vals: vals.to_vec(),
        }
    }

    fn identity_map(n: usize) -> PresolveMap {
        PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: vec![None; n],
            postsolve_ops: Vec::new(),
        }
    }

    /// Evaluates every binary assignment exhaustively to obtain the exact true optimum and argmin.
    fn exhaustive_binary_optimum(prob: &MipProblem) -> (f64, Vec<f64>) {
        let n = prob.num_vars();
        let mut best_obj = f64::INFINITY;
        let mut best_sol = vec![0.0; n];
        for mask in 0u64..(1u64 << n) {
            let x: Vec<f64> = (0..n).map(|j| f64::from(((mask >> j) & 1) as u8)).collect();
            let mut feas = true;
            for row in &prob.rows {
                let act: f64 = row
                    .cols
                    .iter()
                    .zip(row.vals.iter())
                    .map(|(&c, &a)| a * x[c.as_usize()])
                    .sum();
                if act < row.lhs - 1e-9 || act > row.rhs + 1e-9 {
                    feas = false;
                    break;
                }
            }
            if feas {
                let obj = prob.eval_obj(&x);
                if obj < best_obj {
                    best_obj = obj;
                    best_sol = x;
                }
            }
        }
        (best_obj, best_sol)
    }

    /// Child-only cut exposure:
    /// Root LP has `x0 = 0.5` fractional (from `2*x0 + x1 + x2 + x3 <= 4`? Wait: we construct
    /// a problem where branching `x0 = 1` reduces a knapsack row `4*x0 + 2*x1 + 2*x2 + 2*x3 <= 7`
    /// to `2*x1 + 2*x2 + 2*x3 <= 3`, exposing a violated local cut `x1 + x2 + x3 <= 1` that is
    /// NOT valid on the sibling `x0 = 0` where `x1 = x2 = x3 = 1` (`sum = 3 <= 7/2`) is optimal!).
    fn make_child_exposed_sibling_asymmetric_mip() -> MipProblem {
        let vars = vec![
            bin("x0", -1.0),
            bin("x1", -10.0),
            bin("x2", -10.0),
            bin("x3", -10.0),
            bin("x4", -10.0),
            bin("x5", -10.0),
            bin("x6", -10.0),
            bin("x7", -4.0),
            bin("x8", -4.0),
        ];
        let rows = vec![
            // When x0 = 1: 2*x1 + 2*x2 + 2*x3 <= 3 => local cut x1 + x2 + x3 <= 1!
            // When x0 = 0: 2*x1 + 2*x2 + 2*x3 <= 7 => x1=x2=x3=1 is FEASIBLE (and optimal)!
            le_row("knap_a", &[0, 1, 2, 3], &[4.0, 2.0, 2.0, 2.0], 7.0),
            // Second independent block so child x0 = 1 has >= 2 fractional integer variables!
            le_row("knap_b", &[0, 4, 5, 6], &[4.0, 2.0, 2.0, 2.0], 7.0),
            // Fractional coupling on x0 at root LP
            le_row("knap_c", &[0, 7, 8], &[2.0, 2.0, 2.0], 3.0),
            le_row("cap_all", &[0, 1, 2, 3, 4, 5, 6, 7, 8], &[1.0; 9], 7.5),
        ];
        MipProblem::new(
            "child_exposed_asymmetric".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn shallow_node_cuts_fire_locally_and_never_leak_to_sibling() {
        let prob = make_child_exposed_sibling_asymmetric_mip();
        let (true_opt, true_sol) = exhaustive_binary_optimum(&prob);
        // On sibling x0 = 0: x1..x6=1, x7=1, x8=0 gives -64.0 (violates x0=1's local cuts!).
        assert!(
            (true_opt - (-64.0)).abs() < 1e-9,
            "expected true opt -64.0, got {true_opt} at {true_sol:?}"
        );
        assert_eq!(true_sol[0], 0.0);
        assert!(true_sol[1] + true_sol[2] + true_sol[3] >= 2.5);
        assert!(true_sol[4] + true_sol[5] + true_sol[6] >= 2.5);

        let map = identity_map(prob.num_vars());
        let dbg = DebugSolution::new(true_sol, 1e-6);

        let sp = SearchProblem {
            orig: &prob,
            reduced: &prob,
            map: &map,
            initial_conflicts: &[],
        };
        let cfg = SearchConfig {
            time_limit_s: 10.0,
            seed: 42,
            threads: 1,
            verbose: false,
            enable_strong_branching: false,
            enable_heuristics: false,
            max_nodes: None,
            allow_submip: true,
            toggles: SolverToggles::default(),
        };
        // Pass cut_hook = None so NO root cuts run; only shallow-node cuts run!
        let out = run_branch_and_bound(
            &sp,
            &cfg,
            Some(&dbg),
            Budget::deterministic(None, None),
            Vec::new(),
            None,
        );
        assert_eq!(out.status, SolveStatus::Optimal);
        assert!(
            (out.primal_bound.unwrap_or(0.0) - true_opt).abs() < 1e-6,
            "sibling optimum must be preserved (no local cut leak): got {:?}",
            out.primal_bound
        );
        assert!(
            (out.dual_bound.unwrap_or(0.0) - true_opt).abs() < 1e-6,
            "dual bound mismatch: got {:?}",
            out.dual_bound
        );
        assert!(
            out.cuts_applied >= 1,
            "expected shallow-node cuts to fire at child node (cuts_applied={})",
            out.cuts_applied
        );
    }

    #[test]
    fn shallow_node_cuts_tighten_or_prune_and_pass_paranoia() {
        // Asymmetric MIP where x0=1 exposes two violated odd-capacity local cuts that tighten
        // the child dual bound by a full 20 units (immediately pruning the x0=1 subtree!).
        let prob = make_child_exposed_sibling_asymmetric_mip();
        let (true_opt, true_sol) = exhaustive_binary_optimum(&prob);
        let map = identity_map(prob.num_vars());
        let dbg = DebugSolution::new(true_sol, 1e-6);
        let sp = SearchProblem {
            orig: &prob,
            reduced: &prob,
            map: &map,
            initial_conflicts: &[],
        };

        let mut no_cuts = SolverToggles::default();
        no_cuts.disable(Component::Gmi);
        no_cuts.disable(Component::Cmir);
        no_cuts.disable(Component::KnapsackCover);

        let cfg_off = SearchConfig {
            time_limit_s: 10.0,
            seed: 42,
            threads: 1,
            verbose: false,
            enable_strong_branching: false,
            enable_heuristics: false,
            max_nodes: None,
            allow_submip: true,
            toggles: no_cuts,
        };
        let cfg_on = SearchConfig {
            toggles: SolverToggles::default(),
            ..cfg_off.clone()
        };

        let out_off = run_branch_and_bound(
            &sp,
            &cfg_off,
            Some(&dbg),
            Budget::deterministic(None, None),
            Vec::new(),
            None,
        );
        let out_on = run_branch_and_bound(
            &sp,
            &cfg_on,
            Some(&dbg),
            Budget::deterministic(None, None),
            Vec::new(),
            None,
        );

        assert_eq!(out_off.status, SolveStatus::Optimal);
        assert_eq!(out_on.status, SolveStatus::Optimal);
        assert!((out_on.primal_bound.unwrap_or(0.0) - true_opt).abs() < 1e-6);
        assert!(
            out_on.cuts_applied >= 1,
            "expected shallow-node cuts to apply"
        );
        let node_cut_gain: f64 = out_on
            .telemetry
            .cuts_by_family
            .iter()
            .filter(|(k, _)| k.starts_with("node_"))
            .map(|(_, s)| s.bound_gain)
            .sum();
        assert!(
            node_cut_gain > 1e-3 || out_on.nodes < out_off.nodes,
            "expected positive local bound gain or fewer nodes: gain={node_cut_gain}, on={} off={}",
            out_on.nodes,
            out_off.nodes
        );
        assert!(
            out_on.nodes <= out_off.nodes,
            "shallow-node cuts should not increase nodes here: on={} off={}",
            out_on.nodes,
            out_off.nodes
        );
    }

    #[test]
    fn shallow_node_cuts_honor_strict_lp_iteration_limit_and_determinism() {
        let mut x = 0xBEEF_1234_5678u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let n = 24usize;
        let vars: Vec<Variable> = (0..n)
            .map(|j| bin(&format!("x{j}"), -(((next() % 13) + 3) as f64)))
            .collect();
        let mut rows = Vec::new();
        for i in 0..8 {
            let mut cols = Vec::new();
            let mut vals = Vec::new();
            let mut tw = 0.0;
            for j in 0..n {
                if (i + j) % 2 == 0 || next() % 3 == 0 {
                    let w = ((next() % 7) + 2) as f64;
                    cols.push(ColIdx(j as u32));
                    vals.push(w);
                    tw += w;
                }
            }
            rows.push(ConstraintRow {
                name: format!("r{i}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: (tw * 0.43).floor() + 0.5,
                cols,
                vals,
            });
        }
        let prob = MipProblem::new(
            "shallow_iter_cap".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let map = identity_map(n);
        let sp = SearchProblem {
            orig: &prob,
            reduced: &prob,
            map: &map,
            initial_conflicts: &[],
        };
        let cfg = SearchConfig {
            time_limit_s: 30.0,
            seed: 42,
            threads: 1,
            verbose: false,
            enable_strong_branching: true,
            enable_heuristics: false,
            max_nodes: None,
            allow_submip: true,
            toggles: SolverToggles::default(),
        };

        for cap in [50u64, 150u64, 400u64] {
            let a = run_branch_and_bound(
                &sp,
                &cfg,
                None,
                Budget::deterministic(None, Some(cap)),
                Vec::new(),
                None,
            );
            let b = run_branch_and_bound(
                &sp,
                &cfg,
                None,
                Budget::deterministic(None, Some(cap)),
                Vec::new(),
                None,
            );
            assert!(
                a.lp_iters <= cap,
                "cap={cap}: lp_iters={} exceeded limit (cuts_applied={})",
                a.lp_iters,
                a.cuts_applied
            );
            assert_eq!(a.lp_iters, b.lp_iters);
            assert_eq!(a.nodes, b.nodes);
            assert_eq!(a.cuts_applied, b.cuts_applied);
            assert_eq!(a.dual_bound, b.dual_bound);
            assert_eq!(a.primal_bound, b.primal_bound);
        }
    }
}
