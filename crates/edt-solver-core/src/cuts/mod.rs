//! Sound root cutting-plane separators (GMI, VUB-substituted c-MIR, flow-cover,
//! knapsack-cover, and zero-half) with fast O(nnz) orthogonality filtering and inactive-cut purging.
//!
//! Every generated cut is:
//! 1. Derived in unscaled original-reduced space with exact safe rounding/drop relaxation.
//! 2. Filtered for numerical conditioning (coefficient dynamic range, sparsity, efficacy, orthogonality).
//! 3. Verified live against `DebugSolution` under `--features paranoia` before being added.

mod clique;
mod cmir;
mod cmir_agg;
mod cover;
mod flow_cover;
mod gmi;
mod implied_bound;
mod manage;
mod mcf;
mod mcf_graph;
mod parallel_sep;
mod pool;
pub mod shadow;
mod zero_half;

pub use shadow::ShadowCutPool;

use crate::budget::Budget;
use crate::cuts::manage::{
    AppliedRound, CutLoopState, MAX_CUT_INACTIVE_AGE, RoundDecision, RoundOutcome,
    compute_loop_cut_limits, extended_max_rounds, max_primal_diff, prepare_round_capacity,
    publish_reusable_lp, purge_aged_cuts_shadow, purge_aged_cuts_with_duals,
    record_accepted_families, revert_appended_rows, update_cut_ages,
};
use crate::cuts::parallel_sep::separate_cut_pool_dispatch;
use crate::cuts::pool::{
    RootCutPrecomp, compute_cut_score, eval_min_obj, select_fair_orthogonal_cuts_with_mask,
};
use crate::index::ColIdx;
use crate::lp::{Basis, DualSimplexSolver, LpConfig, LpProblem, LpSolution, LpStatus, ReusableLp};
use crate::paranoia::DebugSolution;
use crate::presolve::PresolveMap;
use crate::problem::MipProblem;
use crate::profiler::{ComponentProfiler, ProfileComponent, ProfileMark};
use crate::stats::SubsystemTelemetry;
use crate::toggles::SolverToggles;
use crate::trace_log::TraceLog;

const GMI_FRAC_MIN: f64 = 2e-3;
const GMI_FRAC_MAX: f64 = 1.0 - 2e-3;
const CMIR_FRAC_MIN: f64 = 1e-4;
const CMIR_FRAC_MAX: f64 = 1.0 - 1e-4;
const MIN_EFFICACY: f64 = 5e-4;
const MAX_DYN_RANGE: f64 = 1e5;
const MAX_COSINE_SIM: f64 = 0.90;
const DROP_COEFF_TOL: f64 = 1e-10;
const RHS_SAFETY_EPS: f64 = 1e-8;

/// A validated linear cutting plane `sum_k vals[k] * x[cols[k]] <= rhs` in reduced variable space.
#[derive(Debug, Clone)]
pub struct Cut {
    pub cols: Vec<usize>,
    pub vals: Vec<f64>,
    pub rhs: f64,
    pub efficacy: f64,
    pub norm: f64,
    pub family: &'static str,
}

/// Configuration for the root cutting-plane loop.
#[derive(Debug, Clone)]
pub struct CutConfig {
    pub max_rounds: usize,
    pub max_cuts_per_round: usize,
    pub max_active_cuts: usize,
    pub time_budget_s: f64,
    pub restart_budget_frac: f64,
    pub tailoff_window: usize,
    pub tailoff_min_frac: f64,
    pub seed: u64,
    pub threads: usize,
    pub budget: Budget,
    pub toggles: SolverToggles,
}

impl Default for CutConfig {
    fn default() -> Self {
        Self {
            max_rounds: 16,
            max_cuts_per_round: 60,
            max_active_cuts: 300,
            time_budget_s: 1.5,
            restart_budget_frac: manage::DEFAULT_RESTART_BUDGET_FRAC,
            tailoff_window: manage::DEFAULT_TAILOFF_WINDOW,
            tailoff_min_frac: manage::DEFAULT_TAILOFF_MIN_FRAC,
            seed: 42,
            threads: 1,
            budget: Budget::wall_clock(1.5),
            toggles: SolverToggles::default(),
        }
    }
}

/// Read-only environment passed into [`run_root_cut_loop`].
#[derive(Debug)]
pub struct CutEnv<'a> {
    pub reduced: &'a MipProblem,
    pub map: &'a PresolveMap,
    pub debug_sol: Option<&'a DebugSolution>,
    pub cut_cfg: &'a CutConfig,
}

/// Detected Variable Upper Bound `x_cont <= coeff * x_bin + const_ub` (`coeff > 0`, `x_bin` binary).
#[derive(Debug, Clone, Copy)]
pub(super) struct VubInfo {
    pub(super) bin_col: usize,
    pub(super) coeff: f64,
    pub(super) const_ub: f64,
}

struct OptimalRoundCtx<'a> {
    orig_num_rows: usize,
    base_max_rounds: usize,
    round: usize,
    is_int: &'a [bool],
    round_budget: &'a Budget,
    time_budget_s: f64,
}

fn finish_optimal_round(
    ctx: &OptimalRoundCtx<'_>,
    lp: &mut LpProblem,
    basis: &mut Basis,
    state: &mut CutLoopState,
    solved: ReusableLp,
    applied: &AppliedRound,
    pctx: &mut CutLoopProfileCtx<'_, '_>,
) -> bool {
    let ReusableLp {
        solver: solver_opt,
        solution: mut sol,
    } = solved;
    let primal_move = max_primal_diff(&state.cur_primal, &sol.primal);
    let round_iters = sol.iters;
    basis.clone_from(&sol.basis);
    state.cur_primal.clone_from(&sol.primal);
    state.total_applied += applied.added;
    state.cut_families.extend_from_slice(&applied.row_families);
    let new_obj = eval_min_obj(lp, &state.cur_primal);
    let gain = if new_obj.is_finite() {
        (new_obj - state.best_obj).max(0.0)
    } else {
        0.0
    };
    if new_obj.is_finite() && new_obj > state.best_obj {
        state.best_obj = new_obj;
    }
    record_accepted_families(pctx.telemetry, &applied.families, gain, applied.added);
    if let Some(shadow) = pctx.shadow.as_deref_mut() {
        shadow.observe_root_vertex(lp, basis, &state.cur_primal, new_obj);
    }

    update_cut_ages(lp, basis, ctx.orig_num_rows, &mut state.cut_age);
    let sf = pctx
        .shadow
        .as_deref_mut()
        .map(|s| (s, &mut state.cut_families));
    let purge = purge_aged_cuts_with_duals(
        lp,
        basis,
        ctx.orig_num_rows,
        Some(&mut state.cut_age),
        sf,
        MAX_CUT_INACTIVE_AGE,
        Some(&mut sol.row_duals),
    );
    state.last_solved = if purge.dropped == 0 {
        Some(ReusableLp::new(solver_opt, sol))
    } else if purge.duals_compacted {
        sol.basis.clone_from(basis);
        Some(ReusableLp::new(None, sol))
    } else {
        None
    };

    let decision = state.should_continue_after_optimal(
        RoundOutcome {
            new_obj,
            primal_move,
            round_iters,
            added: applied.added,
            mean_efficacy: applied.mean_efficacy,
        },
        ctx.is_int,
        ctx.round_budget,
        ctx.time_budget_s,
    );
    match decision {
        RoundDecision::Stop => false,
        RoundDecision::Continue => ctx.round + 1 < ctx.base_max_rounds,
        RoundDecision::ContinueProductive => true,
    }
}

pub(crate) struct CutLoopProfileCtx<'a, 'b> {
    pub(crate) lp_iters: &'a mut u64,
    pub(crate) telemetry: &'a mut SubsystemTelemetry,
    pub(crate) profiler: &'a mut ComponentProfiler,
    pub(crate) best_root_cut_obj: &'a mut f64,
    pub(crate) trace: Option<&'a mut TraceLog<'b>>,
    pub(crate) primal_orig: Option<f64>,
    pub(crate) shadow: Option<&'a mut ShadowCutPool>,
    pub(crate) final_lp: Option<&'a mut Option<ReusableLp>>,
}

/// Runs multi-round root cutting planes on `lp`, updating `lp` and `basis` in place
/// and purging inactive cuts afterwards. Returns total number of cuts applied.
pub fn run_root_cut_loop(
    env: &CutEnv<'_>,
    lp: &mut LpProblem,
    basis: &mut Basis,
    initial_primal: &[f64],
    lp_iters: &mut u64,
    telemetry: &mut SubsystemTelemetry,
) -> usize {
    let mut profiler = ComponentProfiler::default();
    let mut best_root_cut_obj = f64::NEG_INFINITY;
    let mut ctx = CutLoopProfileCtx {
        lp_iters,
        telemetry,
        profiler: &mut profiler,
        best_root_cut_obj: &mut best_root_cut_obj,
        trace: None,
        primal_orig: None,
        shadow: None,
        final_lp: None,
    };
    run_root_cut_loop_profiled(env, lp, basis, initial_primal, &mut ctx)
}

fn emit_cut_round_heartbeat(
    env: &CutEnv<'_>,
    lp: &LpProblem,
    best_obj: f64,
    pctx: &mut CutLoopProfileCtx<'_, '_>,
) {
    if let Some(trace) = pctx.trace.as_deref_mut() {
        let dual_orig = best_obj.is_finite().then(|| lp.to_orig_obj(best_obj));
        trace.maybe_heartbeat(
            env.cut_cfg.budget.elapsed_secs(),
            1,
            *pctx.lp_iters,
            crate::work::current(),
            pctx.primal_orig,
            dual_orig,
        );
    }
}

fn solve_cut_round_lp(
    env: &CutEnv<'_>,
    lp: &LpProblem,
    basis: &Basis,
    round: usize,
    max_lp_iters: u64,
    round_budget: &Budget,
    pctx: &mut CutLoopProfileCtx<'_, '_>,
) -> (DualSimplexSolver, LpSolution) {
    let lp_cfg = LpConfig {
        max_iters: max_lp_iters,
        time_limit_s: round_budget.lp_time_limit_s(env.cut_cfg.time_budget_s),
        seed: env.cut_cfg.seed.wrapping_add(round as u64),
        ..LpConfig::default()
    };
    let lp_mark = ProfileMark::start();
    let mut solver = DualSimplexSolver::new(lp, lp_cfg.use_scaling);
    let sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, Some(basis), &lp_cfg);
    pctx.profiler
        .record_lp_split(ProfileComponent::CutLpResolve, lp_mark, &sol.telemetry);
    *pctx.lp_iters += sol.iters;
    pctx.telemetry.lp.merge(&solver.take_telemetry());
    (solver, sol)
}

enum CutRoundFlow {
    Continue,
    Break,
    ReturnEarly,
}

fn handle_cut_round_outcome(
    env: &CutEnv<'_>,
    opt_ctx: &OptimalRoundCtx<'_>,
    lp_basis: (&mut LpProblem, &mut Basis),
    state: &mut CutLoopState,
    round_res: (DualSimplexSolver, LpSolution, &AppliedRound),
    rollback_meta: (usize, bool),
    pctx: &mut CutLoopProfileCtx<'_, '_>,
) -> CutRoundFlow {
    let (lp, basis) = lp_basis;
    let (solver, sol, applied) = round_res;
    match sol.status {
        LpStatus::Optimal => {
            let keep_going = finish_optimal_round(
                opt_ctx,
                lp,
                basis,
                state,
                ReusableLp::new(Some(solver), sol),
                applied,
                pctx,
            );
            emit_cut_round_heartbeat(env, lp, state.best_obj, pctx);
            if keep_going {
                CutRoundFlow::Continue
            } else {
                CutRoundFlow::Break
            }
        }
        LpStatus::Infeasible | LpStatus::DualCutoff => {
            state.total_applied += applied.added;
            state.cut_families.extend_from_slice(&applied.row_families);
            record_accepted_families(pctx.telemetry, &applied.families, 0.0, applied.added);
            *pctx.best_root_cut_obj = (*pctx.best_root_cut_obj).max(state.best_obj);
            state.last_solved = Some(ReusableLp::new(Some(solver), sol));
            CutRoundFlow::ReturnEarly
        }
        _ => {
            revert_appended_rows(lp, basis, rollback_meta.0, rollback_meta.1);
            let keep = rollback_meta.0.saturating_sub(opt_ctx.orig_num_rows);
            state.cut_age.truncate(keep);
            state.cut_families.truncate(keep);
            CutRoundFlow::Break
        }
    }
}

fn run_single_cut_round(
    env: &CutEnv<'_>,
    pre: &mut RootCutPrecomp,
    lp_basis: (&mut LpProblem, &mut Basis),
    state: &mut CutLoopState,
    round_meta: (usize, usize, usize, usize),
    round_budget: &Budget,
    pctx: &mut CutLoopProfileCtx<'_, '_>,
) -> CutRoundFlow {
    let (lp, basis) = lp_basis;
    let (round, base_max_rounds, eff_max_active, eff_max_per_round) = round_meta;
    let orig_num_rows = pre.orig_num_rows;
    if round_budget.is_time_exceeded() || round_budget.lp_iters_exceeded(*pctx.lp_iters) {
        return CutRoundFlow::Break;
    }
    if round >= base_max_rounds {
        let sf = pctx
            .shadow
            .as_deref_mut()
            .map(|s| (s, &mut state.cut_families));
        if purge_aged_cuts_shadow(lp, basis, orig_num_rows, Some(&mut state.cut_age), sf, 0) > 0 {
            state.last_solved = None;
        }
    }
    let max_lp_iters = round_budget.remaining_lp_iters(*pctx.lp_iters, 15_000) as u64;
    let sf = pctx
        .shadow
        .as_deref_mut()
        .map(|s| (s, &mut state.cut_families));
    let cap = prepare_round_capacity(
        lp,
        basis,
        orig_num_rows,
        &mut state.cut_age,
        sf,
        eff_max_active,
        eff_max_per_round,
    );
    if cap.rows_dropped > 0 {
        state.last_solved = None;
    }
    if max_lp_iters == 0 || !cap.has_capacity {
        return CutRoundFlow::Break;
    }

    let prev_num_rows = lp.num_rows;
    let prev_trivially_infeasible = lp.trivially_infeasible;
    let sep_mark = ProfileMark::start();
    let applied = separate_and_apply_round(
        env,
        pre,
        (lp, basis),
        &state.cur_primal,
        (eff_max_active, eff_max_per_round),
        round_budget,
        pctx,
    );
    pctx.profiler
        .record(ProfileComponent::CutSeparation, sep_mark);
    if applied.added == 0 {
        return CutRoundFlow::Break;
    }

    let (solver, sol) = solve_cut_round_lp(env, lp, basis, round, max_lp_iters, round_budget, pctx);
    let opt_ctx = OptimalRoundCtx {
        orig_num_rows,
        base_max_rounds,
        round,
        is_int: &pre.is_int,
        round_budget,
        time_budget_s: env.cut_cfg.time_budget_s,
    };
    handle_cut_round_outcome(
        env,
        &opt_ctx,
        (lp, basis),
        state,
        (solver, sol, &applied),
        (prev_num_rows, prev_trivially_infeasible),
        pctx,
    )
}

pub(crate) fn run_root_cut_loop_profiled(
    env: &CutEnv<'_>,
    lp: &mut LpProblem,
    basis: &mut Basis,
    initial_primal: &[f64],
    pctx: &mut CutLoopProfileCtx<'_, '_>,
) -> usize {
    let round_budget = env.cut_cfg.budget.sub_budget(env.cut_cfg.time_budget_s);
    let n = lp.num_cols;
    let orig_num_rows = lp
        .orig_row_map
        .iter()
        .position(Option::is_none)
        .unwrap_or(lp.num_rows);
    if n == 0 || orig_num_rows == 0 {
        return 0;
    }
    if lp.num_rows > orig_num_rows {
        let mut prior_fams = vec!["prior"; lp.num_rows - orig_num_rows];
        let sf = pctx.shadow.as_deref_mut().map(|s| (s, &mut prior_fams));
        purge_aged_cuts_shadow(lp, basis, orig_num_rows, None, sf, 0);
    }
    let pre_mark = ProfileMark::start();
    let pre_opt = RootCutPrecomp::build(env.reduced, lp, orig_num_rows, &env.cut_cfg.toggles);
    pctx.profiler.record(ProfileComponent::CutPrecomp, pre_mark);
    let Some(mut pre) = pre_opt else {
        return 0;
    };

    let base_max_rounds = env.cut_cfg.max_rounds;
    let ext_max_rounds = extended_max_rounds(base_max_rounds);
    let (eff_max_active, eff_max_per_round, max_stall_cuts) = compute_loop_cut_limits(
        env.cut_cfg,
        orig_num_rows,
        pre.obj_norm,
        eval_min_obj(lp, initial_primal),
    );
    let mut state = CutLoopState::with_tailoff(
        lp,
        initial_primal,
        &pre.is_int,
        orig_num_rows,
        *pctx.best_root_cut_obj,
        (
            env.cut_cfg.tailoff_window,
            env.cut_cfg.tailoff_min_frac,
            max_stall_cuts,
        ),
    );

    for round in 0..ext_max_rounds {
        match run_single_cut_round(
            env,
            &mut pre,
            (lp, basis),
            &mut state,
            (round, base_max_rounds, eff_max_active, eff_max_per_round),
            &round_budget,
            pctx,
        ) {
            CutRoundFlow::Continue => {}
            CutRoundFlow::Break => break,
            CutRoundFlow::ReturnEarly => {
                publish_reusable_lp(lp, state.last_solved.take(), pctx.final_lp.as_deref_mut());
                return state.total_applied;
            }
        }
    }

    *pctx.best_root_cut_obj = (*pctx.best_root_cut_obj).max(state.best_obj);
    if lp.num_rows > orig_num_rows {
        let sf = pctx
            .shadow
            .as_deref_mut()
            .map(|s| (s, &mut state.cut_families));
        let duals_opt = state
            .last_solved
            .as_mut()
            .filter(|r| r.solution.status == LpStatus::Optimal)
            .map(|r| &mut r.solution.row_duals);
        let purge = purge_aged_cuts_with_duals(
            lp,
            basis,
            orig_num_rows,
            Some(&mut state.cut_age),
            sf,
            0,
            duals_opt,
        );
        if purge.dropped > 0 {
            if purge.duals_compacted
                && let Some(r) = state.last_solved.as_mut()
            {
                r.solver = None;
                r.solution.basis.clone_from(basis);
            } else {
                state.last_solved = None;
            }
        }
    }
    publish_reusable_lp(lp, state.last_solved.take(), pctx.final_lp.as_deref_mut());
    state.total_applied
}

fn verify_cuts_paranoia(env: &CutEnv<'_>, cuts: &[Cut], label: &str) {
    if let Some(dbg) = env.debug_sol {
        for cut in cuts {
            let orig_cols: Vec<ColIdx> = cut
                .cols
                .iter()
                .map(|&c| ColIdx(env.map.reduced_to_orig[c] as u32))
                .collect();
            dbg.check_le_cut(&orig_cols, &cut.vals, cut.rhs, label);
        }
    }
}

fn separate_cut_pool(
    env: &CutEnv<'_>,
    pre: &RootCutPrecomp,
    lp: &LpProblem,
    basis: &Basis,
    cur_primal: &[f64],
    round_budget: &Budget,
    telemetry: &mut SubsystemTelemetry,
) -> Vec<Cut> {
    separate_cut_pool_dispatch(env, pre, lp, basis, cur_primal, round_budget, telemetry)
}

fn separate_and_apply_round(
    env: &CutEnv<'_>,
    pre: &mut RootCutPrecomp,
    lp_basis: (&mut LpProblem, &mut Basis),
    cur_primal: &[f64],
    limits: (usize, usize),
    round_budget: &Budget,
    pctx: &mut CutLoopProfileCtx<'_, '_>,
) -> AppliedRound {
    let (lp, basis) = lp_basis;
    let empty = AppliedRound {
        added: 0,
        mean_efficacy: 0.0,
        families: Vec::new(),
        row_families: Vec::new(),
    };
    let pool = separate_cut_pool(
        env,
        pre,
        lp,
        basis,
        cur_primal,
        round_budget,
        pctx.telemetry,
    );
    if pool.is_empty() {
        return empty;
    }

    let scores: Vec<f64> = pool
        .iter()
        .map(|cut| compute_cut_score(cut, &lp.obj, pre.obj_norm, pre.max_cut_nnz))
        .collect();

    let (eff_max_active, eff_max_per_round) = limits;
    let remaining_slots = (pre.orig_num_rows + eff_max_active).saturating_sub(lp.num_rows);
    let budget = eff_max_per_round.min(remaining_slots);
    if budget == 0 {
        return empty;
    }

    let (selected, selected_mask) =
        select_fair_orthogonal_cuts_with_mask(&pool, &scores, budget, &mut pre.cos_work);
    if let Some(shadow) = pctx.shadow.as_deref_mut() {
        shadow.record_unselected(&pool, &selected_mask);
    }
    crate::work::add((pool.len() * 8 + selected.len() * 16) as u64);
    if selected.is_empty() {
        return empty;
    }
    verify_cuts_paranoia(env, &selected, "root_cut_plane");

    let families: Vec<&'static str> = selected.iter().map(|c| c.family).collect();
    let efficacies: Vec<f64> = selected.iter().map(|c| c.efficacy).collect();
    let batch: Vec<(Vec<usize>, Vec<f64>, f64, f64)> = selected
        .into_iter()
        .map(|c| (c.cols, c.vals, f64::NEG_INFINITY, c.rhs))
        .collect();
    let prev_infeas = lp.trivially_infeasible;
    let added = lp.add_rows_batch(&batch);
    if added == 0 {
        if !prev_infeas && lp.trivially_infeasible {
            let fam = families.first().copied().unwrap_or("root_cut");
            return AppliedRound {
                added: 1,
                mean_efficacy: 1.0,
                families: vec![(fam, 1)],
                row_families: Vec::new(),
            };
        }
        return empty;
    }
    let mean_efficacy = efficacies.iter().take(added).sum::<f64>() / (added as f64);
    let row_families: Vec<&'static str> = families.into_iter().take(added).collect();
    let mut fam_counts: Vec<(&'static str, usize)> = Vec::new();
    for &fam in &row_families {
        if let Some((_, cnt)) = fam_counts.iter_mut().find(|(f, _)| *f == fam) {
            *cnt += 1;
        } else {
            fam_counts.push((fam, 1));
        }
    }
    basis.extend_for_new_rows(lp.num_cols, added);
    AppliedRound {
        added,
        mean_efficacy,
        families: fam_counts,
        row_families,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuts::clique::{CliqueGraph, separate_clique_cuts};
    use crate::cuts::cmir::{AggPrecomp, find_next_aggregation_row, separate_cmir_cuts};
    use crate::cuts::cover::separate_knapsack_cover_cuts;
    use crate::cuts::flow_cover::separate_flow_cover_cuts;
    use crate::cuts::implied_bound::{ImpliedBoundTable, separate_implied_bound_cuts};
    use crate::cuts::manage::{clique_cap_reached, purge_aged_cuts};
    use crate::cuts::pool::{
        CutContext, DenseAcc, detect_integer_slack_rows, detect_vubs, select_fair_orthogonal_cuts,
    };
    use crate::cuts::zero_half::separate_zero_half_cuts;
    use crate::lp::{solve_lp, solve_lp_with_basis};
    use crate::presolve::presolve_mip;
    use crate::problem::{ConstraintRow, ObjSense, RowSense, VarType, Variable};
    use crate::toggles::Component;

    fn bin_var(name: &str, obj: f64) -> Variable {
        Variable {
            name: name.to_string(),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj,
        }
    }

    fn cont_var(name: &str, lb: f64, ub: f64, obj: f64) -> Variable {
        Variable {
            name: name.to_string(),
            var_type: VarType::Continuous,
            lb,
            ub,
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

    fn test_cut_ctx<'a>(
        lp: &'a LpProblem,
        primal: &'a [f64],
        is_int: &'a [bool],
        is_bin: &'a [bool],
        row_is_int_slack: &'a [bool],
        vubs: &'a [Option<VubInfo>],
    ) -> CutContext<'a> {
        CutContext {
            lp,
            primal,
            is_int,
            is_bin,
            row_is_int_slack,
            vubs,
            orig_num_rows: lp.num_rows,
            max_cut_nnz: 50,
        }
    }

    fn agg_choose(
        lp: &LpProblem,
        pre: &AggPrecomp,
        used: &[u32],
        allow_ineq: bool,
    ) -> Option<usize> {
        let primal = [1.0, 0.0, 0.0];
        let is_int = [false; 3];
        let row_int = vec![false; lp.num_rows];
        let vubs = [None; 3];
        let ctx = test_cut_ctx(lp, &primal, &is_int, &is_int, &row_int, &vubs);
        let mut base = DenseAcc::new(3);
        base.add(0, 1.0);
        find_next_aggregation_row(&ctx, pre, &base, used, 1, allow_ineq).map(|(r, _, _)| r)
    }

    #[test]
    fn dense_aggregation_matches_column_scan() {
        let vars = (0..3)
            .map(|j| cont_var(&format!("x{j}"), 0.0, 2.0, 0.0))
            .collect();
        let rows = (0..300)
            .map(|r| {
                let coeff = if r % 2 == 0 { 1.0 } else { -1.0 };
                let eq = r % 7 == 0;
                let len = if r % 3 == 0 { 3 } else { 2 };
                ConstraintRow {
                    name: format!("r{r}"),
                    sense: if eq { RowSense::Eq } else { RowSense::Ge },
                    lhs: if !eq && r % 5 == 0 {
                        coeff - 1.0
                    } else {
                        coeff
                    },
                    rhs: if eq { coeff } else { f64::INFINITY },
                    cols: (0..len).map(ColIdx).collect(),
                    vals: vec![coeff; len as usize],
                }
            })
            .collect();
        let mip = MipProblem::new(
            "dense".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        let ctx = test_cut_ctx(
            &lp,
            &[1.0, 0.0, 0.0],
            &[false; 3],
            &[false; 3],
            &[false; 300],
            &[None; 3],
        );
        let indexed = AggPrecomp::build(&ctx);
        assert!(indexed.partners.contains_key(&(0, true)));
        let mut scan = AggPrecomp::build(&ctx);
        scan.partners.clear();
        for a in [1.0, -1.0, 1e-6] {
            let mut base = DenseAcc::new(3);
            base.add(0, a);
            for allow_ineq in [true, false] {
                let mut used = [0; 300];
                loop {
                    let choose = |pre: &AggPrecomp| {
                        find_next_aggregation_row(&ctx, pre, &base, &used, 1, allow_ineq)
                    };
                    let expected = choose(&scan);
                    assert_eq!(choose(&indexed), expected);
                    let Some((r, _, _)) = expected else { break };
                    assert_eq!(used[r], 0);
                    used[r] = 1;
                }
            }
        }
    }

    #[test]
    fn aggregation_prefers_shortest_eligible_equality_then_column_order() {
        let vars = (0..3)
            .map(|j| cont_var(&format!("x{j}"), 0.0, 2.0, 0.0))
            .collect();
        let rows = [3, 2, 2]
            .into_iter()
            .enumerate()
            .map(|(r, len)| ConstraintRow {
                name: format!("r{r}"),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: (0..len).map(ColIdx).collect(),
                vals: vec![1.0; len as usize],
            })
            .collect();
        let mip = MipProblem::new(
            "agg".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        let pre = AggPrecomp {
            partners: std::collections::BTreeMap::new(),
            row_act: vec![1.0; 3],
            min_eq_len: vec![2, 2, 3],
            min_ineq_priority: vec![usize::MAX; 3],
            row_has_int: vec![false; 3],
            row_has_frac_int: vec![false; 3],
            row_active_cont: vec![1; 3],
        };
        assert_eq!(agg_choose(&lp, &pre, &[0, 0, 0], false), Some(1));
        assert_eq!(agg_choose(&lp, &pre, &[0, 1, 0], false), Some(2));
        assert_eq!(agg_choose(&lp, &pre, &[0, 1, 1], false), Some(0));
        assert_eq!(agg_choose(&lp, &pre, &[1, 1, 1], false), None);
    }

    #[test]
    fn aggregation_handles_inequality_only_and_mixed_priority_bounds() {
        let vars = (0..3)
            .map(|j| cont_var(&format!("x{j}"), 0.0, 2.0, 0.0))
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "ineq2".into(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            },
            ConstraintRow {
                name: "eq3".into(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "ineq3".into(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![1.0, 1.0, 1.0],
            },
        ];
        let mip = MipProblem::new(
            "agg_mixed".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        let pre = AggPrecomp {
            partners: std::collections::BTreeMap::new(),
            row_act: vec![1.0; 3],
            min_eq_len: vec![3, 3, 3],
            min_ineq_priority: vec![18, 18, 19],
            row_has_int: vec![false; 3],
            row_has_frac_int: vec![false; 3],
            row_active_cont: vec![1; 3],
        };
        assert_eq!(agg_choose(&lp, &pre, &[0, 0, 0], true), Some(1));
        assert_eq!(agg_choose(&lp, &pre, &[0, 1, 0], true), Some(0));
        assert_eq!(agg_choose(&lp, &pre, &[1, 1, 0], true), Some(2));
        assert_eq!(agg_choose(&lp, &pre, &[0, 1, 0], false), None);
    }

    #[test]
    fn aggregation_handles_inequality_only_priority_bounds() {
        let vars = (0..3)
            .map(|j| cont_var(&format!("y{j}"), 0.0, 2.0, 0.0))
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "i3".into(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "i2".into(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            },
        ];
        let mip = MipProblem::new(
            "agg_ineq".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        let pre = AggPrecomp {
            partners: std::collections::BTreeMap::new(),
            row_act: vec![1.0; 2],
            min_eq_len: vec![usize::MAX; 3],
            min_ineq_priority: vec![18, 18, 19],
            row_has_int: vec![false; 2],
            row_has_frac_int: vec![false; 2],
            row_active_cont: vec![1; 2],
        };
        assert_eq!(agg_choose(&lp, &pre, &[0, 0], false), None);
        assert_eq!(agg_choose(&lp, &pre, &[0, 0], true), Some(1));
    }

    #[test]
    fn gmi_cuts_tighten_fractional_root_lp_and_pass_paranoia() {
        let prob = MipProblem::new(
            "gmi_tiny".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin_var("x0", -1.0),
                bin_var("x1", -1.0),
                bin_var("x2", -1.0),
            ],
            vec![le_row("r0", &[0, 1, 2], &[2.0, 2.0, 2.0], 3.0)],
        );
        let dbg = DebugSolution::new(vec![1.0, 0.0, 0.0], 1e-6);
        let map = crate::presolve::PresolveMap {
            orig_num_vars: prob.num_vars(),
            reduced_to_orig: (0..prob.num_vars()).collect(),
            fixed_values: vec![None; prob.num_vars()],
            postsolve_ops: Vec::new(),
        };
        let mut lp = LpProblem::from_mip(&prob, None, None);
        let sol0 = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol0.status, LpStatus::Optimal);
        assert!((sol0.obj_value - (-1.5)).abs() < 1e-9);

        let mut basis = sol0.basis;
        let mut iters = 0u64;
        let mut telemetry = SubsystemTelemetry::default();
        let cfg = CutConfig::default();
        let env = CutEnv {
            reduced: &prob,
            map: &map,
            debug_sol: Some(&dbg),
            cut_cfg: &cfg,
        };
        let added = run_root_cut_loop(
            &env,
            &mut lp,
            &mut basis,
            &sol0.primal,
            &mut iters,
            &mut telemetry,
        );
        assert!(added >= 1);
        assert!(
            telemetry
                .cuts_by_family
                .values()
                .map(|s| s.applied)
                .sum::<u64>()
                >= 1
        );
        assert!(
            telemetry
                .cuts_by_family
                .values()
                .map(|s| s.bound_gain)
                .sum::<f64>()
                >= 0.49
        );
        assert!(telemetry.lp.solves >= 1);

        let sol1 = solve_lp_with_basis(&lp, &basis, &LpConfig::default());
        assert_eq!(sol1.status, LpStatus::Optimal);
        assert!((sol1.obj_value - (-1.0)).abs() < 1e-7);
    }

    #[test]
    fn vub_cmir_tightens_fixed_charge_relaxation_and_passes_paranoia() {
        let prob = MipProblem::new(
            "vub_cmir".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin_var("z0", 10.0),
                bin_var("z1", 10.0),
                bin_var("z2", 10.0),
                cont_var("y0", 0.0, 4.0, 1.0),
                cont_var("y1", 0.0, 4.0, 1.0),
                cont_var("y2", 0.0, 4.0, 1.0),
            ],
            vec![
                ConstraintRow {
                    name: "demand".into(),
                    sense: RowSense::Ge,
                    lhs: 5.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(3), ColIdx(4), ColIdx(5)],
                    vals: vec![1.0, 1.0, 1.0],
                },
                le_row("vub0", &[3, 0], &[1.0, -4.0], 0.0),
                le_row("vub1", &[4, 1], &[1.0, -4.0], 0.0),
                le_row("vub2", &[5, 2], &[1.0, -4.0], 0.0),
            ],
        );
        let dbg = DebugSolution::new(vec![1.0, 1.0, 0.0, 4.0, 1.0, 0.0], 1e-6);
        let pre = presolve_mip(&prob, Some(&dbg));
        let mut lp = LpProblem::from_mip(&pre.reduced, None, None);
        let sol0 = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol0.status, LpStatus::Optimal);
        assert!((sol0.obj_value - 17.5).abs() < 1e-7);

        let mut basis = sol0.basis;
        let mut iters = 0u64;
        let mut telemetry = SubsystemTelemetry::default();
        let cfg = CutConfig::default();
        let env = CutEnv {
            reduced: &pre.reduced,
            map: &pre.map,
            debug_sol: pre.debug_sol.as_ref().or(Some(&dbg)),
            cut_cfg: &cfg,
        };
        let added = run_root_cut_loop(
            &env,
            &mut lp,
            &mut basis,
            &sol0.primal,
            &mut iters,
            &mut telemetry,
        );
        assert!(added >= 1);
        let sol1 = solve_lp_with_basis(&lp, &basis, &LpConfig::default());
        assert_eq!(sol1.status, LpStatus::Optimal);
        assert!(sol1.obj_value >= 24.99, "got {}", sol1.obj_value);
    }

    #[test]
    fn knapsack_cover_and_zero_half_cuts_tighten_and_pass_paranoia() {
        let prob = MipProblem::new(
            "knap_zh".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin_var("x0", -1.0),
                bin_var("x1", -1.0),
                bin_var("x2", -1.0),
                bin_var("x3", -1.0),
            ],
            vec![le_row("k0", &[0, 1, 2, 3], &[3.0, 3.0, 3.0, 3.0], 5.0)],
        );
        let dbg = DebugSolution::new(vec![1.0, 0.0, 0.0, 0.0], 1e-6);
        let map = crate::presolve::PresolveMap {
            orig_num_vars: prob.num_vars(),
            reduced_to_orig: (0..prob.num_vars()).collect(),
            fixed_values: vec![None; prob.num_vars()],
            postsolve_ops: Vec::new(),
        };
        let lp = LpProblem::from_mip(&prob, None, None);
        let sol0 = solve_lp(&lp, &LpConfig::default());
        assert!((sol0.obj_value - (-5.0 / 3.0)).abs() < 1e-7);

        let is_bin = vec![true; lp.num_cols];
        let row_int = vec![true; lp.num_rows];
        let vubs = vec![None; lp.num_cols];
        let ctx = test_cut_ctx(&lp, &sol0.primal, &is_bin, &is_bin, &row_int, &vubs);
        let mut kc_pool = Vec::new();
        separate_knapsack_cover_cuts(&ctx, &mut kc_pool);
        assert!(!kc_pool.is_empty(), "expected lifted knapsack cover cut");
        for cut in &kc_pool {
            let orig_cols: Vec<ColIdx> = cut
                .cols
                .iter()
                .map(|&c| ColIdx(map.reduced_to_orig[c] as u32))
                .collect();
            dbg.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_knapsack_cover");
        }

        let odd_hole = MipProblem::new(
            "odd_hole".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin_var("x0", -1.0),
                bin_var("x1", -1.0),
                bin_var("x2", -1.0),
            ],
            vec![
                le_row("e01", &[0, 1], &[1.0, 1.0], 1.0),
                le_row("e12", &[1, 2], &[1.0, 1.0], 1.0),
                le_row("e02", &[0, 2], &[1.0, 1.0], 1.0),
            ],
        );
        let dbg2 = DebugSolution::new(vec![1.0, 0.0, 0.0], 1e-6);
        let lp2 = LpProblem::from_mip(&odd_hole, None, None);
        let sol2 = solve_lp(&lp2, &LpConfig::default());
        assert!((sol2.obj_value - (-1.5)).abs() < 1e-7);

        let is_int = vec![true; 3];
        let row_int2 = detect_integer_slack_rows(&lp2, &is_int);
        let vubs2 = vec![None; 3];
        let ctx2 = test_cut_ctx(&lp2, &sol2.primal, &is_int, &is_int, &row_int2, &vubs2);
        let mut zh_pool = Vec::new();
        separate_zero_half_cuts(&ctx2, &mut zh_pool);
        assert!(!zh_pool.is_empty(), "expected GF(2) zero-half odd-hole cut");
        for cut in &zh_pool {
            let orig_cols: Vec<ColIdx> = cut.cols.iter().map(|&c| ColIdx(c as u32)).collect();
            dbg2.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_zero_half");
        }
    }

    #[test]
    fn flow_cover_cuts_tighten_and_pass_paranoia() {
        let flow_prob = MipProblem::new(
            "flow_cover_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin_var("z0", 3.0),
                bin_var("z1", 3.0),
                cont_var("y0", 0.0, 4.0, -2.0),
                cont_var("y1", 0.0, 4.0, -2.0),
                cont_var("s", -0.5, 0.0, 0.0),
            ],
            vec![
                le_row("cap", &[2, 3, 4], &[1.0, 1.0, -1.0], 5.5),
                le_row("vub0", &[2, 0], &[1.0, -4.0], 0.0),
                le_row("vub1", &[3, 1], &[1.0, -4.0], 0.0),
            ],
        );
        let dbg_a = DebugSolution::new(vec![1.0, 1.0, 4.0, 1.5, 0.0], 1e-6);
        let dbg_b = DebugSolution::new(vec![1.0, 0.0, 4.0, 0.0, -0.5], 1e-6);
        let lp = LpProblem::from_mip(&flow_prob, None, None);
        let sol0 = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol0.status, LpStatus::Optimal);
        assert!((sol0.obj_value - (-6.875)).abs() < 1e-6);

        let is_int = vec![true, true, false, false, false];
        let row_int = vec![false; lp.num_rows];
        let vubs = detect_vubs(&flow_prob, &lp);
        let ctx = test_cut_ctx(&lp, &sol0.primal, &is_int, &is_int, &row_int, &vubs);
        let mut fc_pool = Vec::new();
        separate_flow_cover_cuts(&ctx, &mut fc_pool);
        assert!(!fc_pool.is_empty(), "expected violated flow-cover cut");
        for cut in &fc_pool {
            let orig_cols: Vec<ColIdx> = cut.cols.iter().map(|&c| ColIdx(c as u32)).collect();
            dbg_a.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_flow_cover_a");
            dbg_b.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_flow_cover_b");
        }
    }

    #[test]
    fn flow_cover_aggregates_multi_period_linking_equalities_and_passes_paranoia() {
        // 3-period lot-sizing: each balance equality has only 1 VUB arc (y_t <= 4 z_t),
        // linked by inventory variables s1, s2 appearing with opposite signs (-1 and +1).
        // Single-row flow-cover cannot fire; 2..=3 row linking aggregation must separate cuts.
        let prob = MipProblem::new(
            "lotsize_3p".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin_var("z1", 10.0),
                bin_var("z2", 10.0),
                bin_var("z3", 10.0),
                cont_var("y1", 0.0, 4.0, 1.0),
                cont_var("y2", 0.0, 4.0, 1.0),
                cont_var("y3", 0.0, 4.0, 1.0),
                cont_var("s1", 0.0, 20.0, 0.5),
                cont_var("s2", 0.0, 20.0, 0.5),
            ],
            vec![
                ConstraintRow {
                    name: "bal1".into(),
                    sense: RowSense::Eq,
                    lhs: 3.0,
                    rhs: 3.0,
                    cols: vec![ColIdx(3), ColIdx(6)],
                    vals: vec![1.0, -1.0],
                },
                ConstraintRow {
                    name: "bal2".into(),
                    sense: RowSense::Eq,
                    lhs: 3.0,
                    rhs: 3.0,
                    cols: vec![ColIdx(6), ColIdx(4), ColIdx(7)],
                    vals: vec![1.0, 1.0, -1.0],
                },
                ConstraintRow {
                    name: "bal3".into(),
                    sense: RowSense::Eq,
                    lhs: 3.0,
                    rhs: 3.0,
                    cols: vec![ColIdx(7), ColIdx(5)],
                    vals: vec![1.0, 1.0],
                },
                le_row("vub1", &[3, 0], &[1.0, -4.0], 0.0),
                le_row("vub2", &[4, 1], &[1.0, -4.0], 0.0),
                le_row("vub3", &[5, 2], &[1.0, -4.0], 0.0),
            ],
        );
        // Valid integer solutions: (z1=1,z2=1,z3=1, y1=3,y2=3,y3=3, s1=0,s2=0)
        // and (z1=1,z2=1,z3=1, y1=4,y2=4,y3=1, s1=1,s2=2).
        let dbg_a = DebugSolution::new(vec![1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 0.0, 0.0], 1e-6);
        let dbg_b = DebugSolution::new(vec![1.0, 1.0, 1.0, 4.0, 4.0, 1.0, 1.0, 2.0], 1e-6);

        let lp = LpProblem::from_mip(&prob, None, None);
        let sol0 = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol0.status, LpStatus::Optimal);
        assert!((sol0.obj_value - 31.5).abs() < 1e-6);

        let is_int = vec![true, true, true, false, false, false, false, false];
        let row_int = vec![false; lp.num_rows];
        let vubs = detect_vubs(&prob, &lp);
        let ctx = test_cut_ctx(&lp, &sol0.primal, &is_int, &is_int, &row_int, &vubs);
        let mut fc_pool = Vec::new();
        separate_flow_cover_cuts(&ctx, &mut fc_pool);
        assert!(
            !fc_pool.is_empty(),
            "expected aggregated multi-period flow-cover cuts"
        );
        for cut in &fc_pool {
            let orig_cols: Vec<ColIdx> = cut.cols.iter().map(|&c| ColIdx(c as u32)).collect();
            dbg_a.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_mp_fc_a");
            dbg_b.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_mp_fc_b");
        }
    }

    #[test]
    fn cut_scoring_prefers_sparse_and_objective_aligned_cuts() {
        let obj = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let obj_norm = 1.0;
        let aligned_sparse = Cut {
            cols: vec![0],
            vals: vec![1.0],
            rhs: 1.0,
            efficacy: 0.5,
            norm: 1.0,
            family: "cmir",
        };
        let orth_sparse = Cut {
            cols: vec![1],
            vals: vec![1.0],
            rhs: 1.0,
            efficacy: 0.5,
            norm: 1.0,
            family: "cmir",
        };
        let orth_dense = Cut {
            cols: vec![1, 2, 3, 4, 5],
            vals: vec![1.0; 5],
            rhs: 1.0,
            efficacy: 0.5,
            norm: 5.0_f64.sqrt(),
            family: "cmir",
        };
        let s_aligned = compute_cut_score(&aligned_sparse, &obj, obj_norm, 10);
        let s_orth = compute_cut_score(&orth_sparse, &obj, obj_norm, 10);
        let s_dense = compute_cut_score(&orth_dense, &obj, obj_norm, 10);
        assert!(s_aligned > s_orth, "{s_aligned} <= {s_orth}");
        assert!(s_orth > s_dense, "{s_orth} <= {s_dense}");
    }

    #[test]
    fn fair_selection_reserves_per_family_quotas_against_flooding() {
        let mut pool = Vec::new();
        let mut scores = Vec::new();
        // Flood 20 orthogonal cmir cuts with high score 2.0
        for j in 0..20 {
            pool.push(Cut {
                cols: vec![j],
                vals: vec![1.0],
                rhs: 1.0,
                efficacy: 2.0,
                norm: 1.0,
                family: Component::Cmir.as_str(),
            });
            scores.push(2.0);
        }
        // Add 3 flow_cover and 3 gmi cuts with lower score 0.8 on distinct coordinates
        for j in 20..23 {
            pool.push(Cut {
                cols: vec![j],
                vals: vec![1.0],
                rhs: 1.0,
                efficacy: 0.8,
                norm: 1.0,
                family: Component::FlowCover.as_str(),
            });
            scores.push(0.8);
        }
        for j in 23..26 {
            pool.push(Cut {
                cols: vec![j],
                vals: vec![1.0],
                rhs: 1.0,
                efficacy: 0.7,
                norm: 1.0,
                family: Component::Gmi.as_str(),
            });
            scores.push(0.7);
        }

        let mut cos_work = vec![0.0_f64; 30];
        let selected = select_fair_orthogonal_cuts(&pool, &scores, 12, &mut cos_work);
        assert_eq!(selected.len(), 12);
        let fc_cnt = selected
            .iter()
            .filter(|c| c.family == Component::FlowCover.as_str())
            .count();
        let gmi_cnt = selected
            .iter()
            .filter(|c| c.family == Component::Gmi.as_str())
            .count();
        assert!(fc_cnt >= 2, "expected flow_cover quota, got {fc_cnt}");
        assert!(gmi_cnt >= 2, "expected gmi quota, got {gmi_cnt}");
    }

    #[test]
    fn cut_aging_keeps_one_round_inactive_and_purges_persistently_inactive() {
        let prob = MipProblem::new(
            "aging".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![cont_var("x0", 0.0, 10.0, 1.0)],
            vec![le_row("r0", &[0], &[-1.0], -1.0)],
        );
        let mut lp = LpProblem::from_mip(&prob, None, None);
        let sol0 = solve_lp(&lp, &LpConfig::default());
        let mut basis = sol0.basis;
        let orig_m = lp.num_rows;

        // Add one loose (inactive) cut: x0 <= 5.0
        lp.add_row(&[0], &[1.0], f64::NEG_INFINITY, 5.0);
        basis.extend_for_new_rows(lp.num_cols, 1);
        let mut cut_age = vec![0u16; 1];

        // Round 1 inactive -> age becomes 1 -> NOT purged at MAX_CUT_INACTIVE_AGE (2)
        update_cut_ages(&lp, &basis, orig_m, &mut cut_age);
        assert_eq!(cut_age, vec![1]);
        assert_eq!(
            purge_aged_cuts(
                &mut lp,
                &mut basis,
                orig_m,
                Some(&mut cut_age),
                MAX_CUT_INACTIVE_AGE
            ),
            0
        );
        assert_eq!(lp.num_rows, orig_m + 1);

        // Round 2 inactive -> age becomes 2 -> purged cleanly!
        update_cut_ages(&lp, &basis, orig_m, &mut cut_age);
        assert_eq!(cut_age, vec![2]);
        assert_eq!(
            purge_aged_cuts(
                &mut lp,
                &mut basis,
                orig_m,
                Some(&mut cut_age),
                MAX_CUT_INACTIVE_AGE
            ),
            1
        );
        assert_eq!(lp.num_rows, orig_m);
        assert_eq!(cut_age, Vec::<u16>::new());
        assert_eq!(basis.basic_vars.len(), orig_m);
    }

    #[test]
    fn stalled_round_continuation_extends_only_while_fractionality_improves() {
        let prob = MipProblem::new(
            "stall".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin_var("x0", 1.0), bin_var("x1", 1.0)],
            vec![le_row("r0", &[0, 1], &[1.0, 1.0], 1.5)],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let is_int = [true, true];
        let budget = Budget::unbounded();

        // Case A: no fractionality improvement and no vertex movement -> stops at 5 stalled rounds.
        let mut st_a = CutLoopState::new(&lp, &[0.5, 0.5], &is_int, 1, f64::NEG_INFINITY);
        let stale = RoundOutcome {
            new_obj: 1.0,
            primal_move: 0.0,
            round_iters: 10,
            added: 10,
            mean_efficacy: 0.05,
        };
        for step in 1..=4 {
            assert_eq!(
                st_a.should_continue_after_optimal(stale, &is_int, &budget, 1.5),
                RoundDecision::Continue,
                "expected continuation at stalled round {step}"
            );
        }
        assert_eq!(
            st_a.should_continue_after_optimal(stale, &is_int, &budget, 1.5),
            RoundDecision::Stop
        );

        // Case B: fractionality improves every round -> continues past 2 and caps at 8.
        let mut st_b = CutLoopState::new(&lp, &[0.5, 0.5], &is_int, 1, f64::NEG_INFINITY);
        let moving = RoundOutcome {
            new_obj: 1.0,
            primal_move: 0.05,
            round_iters: 100,
            added: 20,
            mean_efficacy: 0.05,
        };
        for step in 1..=7 {
            st_b.cur_primal = vec![0.5 - 0.05 * f64::from(step), 0.5];
            assert_eq!(
                st_b.should_continue_after_optimal(moving, &is_int, &budget, 1.5),
                RoundDecision::Continue,
                "expected continuation at stalled round {step}"
            );
        }
        st_b.cur_primal = vec![0.1, 0.5];
        assert_eq!(
            st_b.should_continue_after_optimal(moving, &is_int, &budget, 1.5),
            RoundDecision::Stop
        );
    }

    #[test]
    fn interrupted_cut_round_reverts_appended_cuts_and_preserves_basis() {
        let prob = MipProblem::new(
            "revert_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin_var("z0", 10.0),
                bin_var("z1", 10.0),
                bin_var("z2", 10.0),
                cont_var("y0", 0.0, 4.0, 1.0),
                cont_var("y1", 0.0, 4.0, 1.0),
                cont_var("y2", 0.0, 4.0, 1.0),
            ],
            vec![
                ConstraintRow {
                    name: "demand".into(),
                    sense: RowSense::Ge,
                    lhs: 5.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(3), ColIdx(4), ColIdx(5)],
                    vals: vec![1.0, 1.0, 1.0],
                },
                le_row("vub0", &[3, 0], &[1.0, -4.0], 0.0),
                le_row("vub1", &[4, 1], &[1.0, -4.0], 0.0),
                le_row("vub2", &[5, 2], &[1.0, -4.0], 0.0),
            ],
        );
        let map = crate::presolve::PresolveMap {
            orig_num_vars: prob.num_vars(),
            reduced_to_orig: (0..prob.num_vars()).collect(),
            fixed_values: vec![None; prob.num_vars()],
            postsolve_ops: Vec::new(),
        };
        let mut lp = LpProblem::from_mip(&prob, None, None);
        let sol0 = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol0.status, LpStatus::Optimal);
        let orig_rows = lp.num_rows;
        let orig_basic_vars = sol0.basis.basic_vars.clone();
        let orig_var_status = sol0.basis.var_status.clone();

        // Force LP reoptimization to hit IterationLimit (1 iter) on round 0.
        let mut basis = sol0.basis;
        let mut lp_iters = 0u64;
        let mut telemetry = SubsystemTelemetry::default();
        let cfg = CutConfig {
            budget: Budget::deterministic(None, Some(1)),
            ..CutConfig::default()
        };
        let env = CutEnv {
            reduced: &prob,
            map: &map,
            debug_sol: None,
            cut_cfg: &cfg,
        };
        let added = run_root_cut_loop(
            &env,
            &mut lp,
            &mut basis,
            &sol0.primal,
            &mut lp_iters,
            &mut telemetry,
        );
        // Either round 0 completed in 1 iter (valid) or hit IterationLimit and reverted cleanly.
        if added == 0 {
            assert_eq!(lp.num_rows, orig_rows);
            assert_eq!(basis.basic_vars, orig_basic_vars);
            assert_eq!(basis.var_status, orig_var_status);
        }
        // Regardless, lp and basis must remain completely consistent and re-solvable.
        assert_eq!(basis.basic_vars.len(), lp.num_rows);
        assert_eq!(basis.var_status.len(), lp.num_cols + lp.num_rows);
        let verify_sol = solve_lp_with_basis(&lp, &basis, &LpConfig::default());
        assert_eq!(verify_sol.status, LpStatus::Optimal);

        // Also test revert_appended_rows directly on a multi-cut batch.
        let prev_rows = lp.num_rows;
        let prev_basic = basis.basic_vars.clone();
        let prev_status = basis.var_status.clone();
        let prev_infeas = lp.trivially_infeasible;
        lp.add_row(&[0, 1], &[1.0, 1.0], f64::NEG_INFINITY, 1.0);
        lp.add_row(&[1, 2], &[1.0, 1.0], f64::NEG_INFINITY, 1.0);
        basis.extend_for_new_rows(lp.num_cols, 2);
        assert_eq!(lp.num_rows, prev_rows + 2);

        revert_appended_rows(&mut lp, &mut basis, prev_rows, prev_infeas);
        assert_eq!(lp.num_rows, prev_rows);
        assert_eq!(basis.basic_vars, prev_basic);
        assert_eq!(basis.var_status, prev_status);
        let verify_after_revert = solve_lp_with_basis(&lp, &basis, &LpConfig::default());
        assert_eq!(verify_after_revert.status, LpStatus::Optimal);
    }

    #[test]
    fn multirow_cmir_eliminates_continuous_vars_and_passes_paranoia() {
        // 3-row mixed-integer network capacity problem:
        //   Row 0 (Eq, pure cont):   y1 + y2 = 5
        //   Row 1 (Le, mixed, 3var): y1 - 4 z1 - 4 z2 <= 0
        //   Row 2 (Le, mixed, 3var): y2 - 4 z3 - 4 z4 <= 0
        // No 2-var VUBs exist and every individual row has either 0 integers or RHS 0,
        // so single-row c-MIR finds NO cut. Eliminating y1 and y2 across all 3 rows yields
        // -4(z1+z2+z3+z4) <= -5 -> z1+z2+z3+z4 >= 2, closing LP bound 12.5 -> 20.0.
        let prob = MipProblem::new(
            "multirow_cmir_3row".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin_var("z1", 10.0),
                bin_var("z2", 10.0),
                bin_var("z3", 10.0),
                bin_var("z4", 10.0),
                cont_var("y1", 0.0, f64::INFINITY, 0.0),
                cont_var("y2", 0.0, f64::INFINITY, 0.0),
            ],
            vec![
                ConstraintRow {
                    name: "flow_bal".into(),
                    sense: RowSense::Eq,
                    lhs: 5.0,
                    rhs: 5.0,
                    cols: vec![ColIdx(4), ColIdx(5)],
                    vals: vec![1.0, 1.0],
                },
                le_row("cap1", &[4, 0, 1], &[1.0, -4.0, -4.0], 0.0),
                le_row("cap2", &[5, 2, 3], &[1.0, -4.0, -4.0], 0.0),
            ],
        );
        let dbg_opt_a = DebugSolution::new(vec![1.0, 0.0, 1.0, 0.0, 4.0, 1.0], 1e-6);
        let dbg_opt_b = DebugSolution::new(vec![1.0, 1.0, 0.0, 0.0, 5.0, 0.0], 1e-6);
        let map = crate::presolve::PresolveMap {
            orig_num_vars: prob.num_vars(),
            reduced_to_orig: (0..prob.num_vars()).collect(),
            fixed_values: vec![None; prob.num_vars()],
            postsolve_ops: Vec::new(),
        };

        let mut lp = LpProblem::from_mip(&prob, None, None);
        let is_int = vec![true, true, true, true, false, false];
        let row_int = vec![false; lp.num_rows];
        let vubs = detect_vubs(&prob, &lp);
        assert!(vubs.iter().all(Option::is_none));

        // Direct separator test at interior fractional LP optimum y1=2.5, y2=2.5.
        let frac_primal = vec![0.625, 0.0, 0.625, 0.0, 2.5, 2.5];
        let ctx = test_cut_ctx(&lp, &frac_primal, &is_int, &is_int, &row_int, &vubs);
        let mut cmir_pool = Vec::new();
        separate_cmir_cuts(&ctx, &mut cmir_pool);
        assert!(
            !cmir_pool.is_empty(),
            "expected violated 3-row continuous-elimination c-MIR cut"
        );
        for cut in &cmir_pool {
            let orig_cols: Vec<ColIdx> = cut.cols.iter().map(|&c| ColIdx(c as u32)).collect();
            dbg_opt_a.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_3row_cmir_a");
            dbg_opt_b.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_3row_cmir_b");
        }

        // End-to-end root cut loop with ONLY c-MIR enabled closes LP 12.5 -> 20.0.
        let sol0 = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol0.status, LpStatus::Optimal);
        assert!((sol0.obj_value - 12.5).abs() < 1e-7);

        let mut basis = sol0.basis;
        let mut lp_iters = 0u64;
        let mut telemetry = SubsystemTelemetry::default();
        let toggles_res =
            SolverToggles::from_disable_csv("gmi,flow_cover,knapsack_cover,zero_half");
        assert!(toggles_res.is_ok());
        let toggles = toggles_res.unwrap_or_default();
        let cfg = CutConfig {
            toggles,
            ..CutConfig::default()
        };
        let env = CutEnv {
            reduced: &prob,
            map: &map,
            debug_sol: Some(&dbg_opt_a),
            cut_cfg: &cfg,
        };
        let added = run_root_cut_loop(
            &env,
            &mut lp,
            &mut basis,
            &sol0.primal,
            &mut lp_iters,
            &mut telemetry,
        );
        assert!(added >= 1);
        let sol1 = solve_lp_with_basis(&lp, &basis, &LpConfig::default());
        assert_eq!(sol1.status, LpStatus::Optimal);
        assert!(
            sol1.obj_value >= 19.99,
            "expected c-MIR multi-row bound >= 20.0, got {}",
            sol1.obj_value
        );
    }

    fn assert_cut_valid_exhaustive(weights: &[f64], cap: f64, cut: &Cut) {
        let n = weights.len();
        for mask in 0u32..(1u32 << n) {
            let x: Vec<f64> = (0..n).map(|j| f64::from((mask >> j) & 1)).collect();
            let knap_lhs: f64 = weights.iter().zip(x.iter()).map(|(w, xi)| w * xi).sum();
            if knap_lhs <= cap + 1e-9 {
                let cut_lhs: f64 = cut
                    .cols
                    .iter()
                    .zip(cut.vals.iter())
                    .map(|(&c, &v)| v * x[c])
                    .sum();
                assert!(
                    cut_lhs <= cut.rhs + 1e-7,
                    "invalid lifted cover cut at x={x:?}: {cut_lhs} > {}",
                    cut.rhs
                );
            }
        }
    }

    #[test]
    fn exact_lifted_knapsack_cover_up_lifting_passes_exhaustive_and_paranoia() {
        // Exact sequential up-lifting on 10 x0 + 6 x1 + 6 x2 + 6 x3 <= 15.
        // Minimal cover C = {1,2,3} (rhs=2); exact up-lifting assigns alpha_0 = 2 > 1.
        let weights = [10.0, 6.0, 6.0, 6.0];
        let cap = 15.0;
        let prob_up = MipProblem::new(
            "knap_uplift".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin_var("x0", -1.0),
                bin_var("x1", -1.0),
                bin_var("x2", -1.0),
                bin_var("x3", -1.0),
            ],
            vec![le_row("k_up", &[0, 1, 2, 3], &weights, cap)],
        );
        let lp_up = LpProblem::from_mip(&prob_up, None, None);
        let primal_up = vec![0.2, 0.8, 0.8, 0.566_666_666_7];
        let is_bin4 = vec![true; 4];
        let row_int1 = vec![true];
        let vubs4 = vec![None; 4];
        let ctx_up = test_cut_ctx(&lp_up, &primal_up, &is_bin4, &is_bin4, &row_int1, &vubs4);
        let mut up_cuts = Vec::new();
        separate_knapsack_cover_cuts(&ctx_up, &mut up_cuts);
        assert!(!up_cuts.is_empty(), "expected up-lifted knapsack cover cut");

        let dbg_opt = DebugSolution::new(vec![0.0, 1.0, 1.0, 0.0], 1e-6);
        let mut saw_strong_uplift = false;
        for cut in &up_cuts {
            let orig_cols: Vec<ColIdx> = cut.cols.iter().map(|&c| ColIdx(c as u32)).collect();
            dbg_opt.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_uplift_paranoia");
            let mut coeff = [0.0_f64; 4];
            for (&c, &v) in cut.cols.iter().zip(cut.vals.iter()) {
                coeff[c] = v;
            }
            if coeff[0] > 1.5 * coeff[1].max(1e-9) {
                saw_strong_uplift = true;
            }
            assert_cut_valid_exhaustive(&weights, cap, cut);
        }
        assert!(
            saw_strong_uplift,
            "expected strictly stronger up-lifting coefficient alpha_0 = 2 on x0"
        );
    }

    #[test]
    fn exact_lifted_knapsack_cover_down_lifting_passes_exhaustive_and_paranoia() {
        // Exact sequential down-lifting (x0 = 1 in LP) + non-integer weights:
        //   30.3 x0 + 10.1 x1 + 10.1 x2 + 10.1 x3 + 25.2 x4 <= 55.5
        // Fixing x0 = 1 gives b' = 25.2, C' = {1,2,3}, up-lifts x4 with alpha_4 = 2,
        // and down-lifts x0 with gamma_0 = 3 -> facet 3 x0 + x1 + x2 + x3 + 2 x4 <= 5.
        let weights = [30.3, 10.1, 10.1, 10.1, 25.2];
        let cap = 55.5;
        let prob_dn = MipProblem::new(
            "knap_downlift".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin_var("x0", -1.0),
                bin_var("x1", -1.0),
                bin_var("x2", -1.0),
                bin_var("x3", -1.0),
                bin_var("x4", -1.0),
            ],
            vec![le_row("k_dn", &[0, 1, 2, 3, 4], &weights, cap)],
        );
        let lp_dn = LpProblem::from_mip(&prob_dn, None, None);
        let primal_dn = vec![1.0, 0.85, 0.85, 0.65, 0.05];
        let is_bin5 = vec![true; 5];
        let row_int1 = vec![true];
        let vubs5 = vec![None; 5];
        let ctx_dn = test_cut_ctx(&lp_dn, &primal_dn, &is_bin5, &is_bin5, &row_int1, &vubs5);
        let mut dn_cuts = Vec::new();
        separate_knapsack_cover_cuts(&ctx_dn, &mut dn_cuts);
        assert!(
            !dn_cuts.is_empty(),
            "expected down-lifted knapsack cover cut"
        );

        let dbg_feasa = DebugSolution::new(vec![1.0, 0.0, 0.0, 0.0, 1.0], 1e-6);
        let dbg_feasb = DebugSolution::new(vec![0.0, 1.0, 1.0, 1.0, 1.0], 1e-6);
        let mut saw_downlift_facet = false;
        for cut in &dn_cuts {
            let orig_cols: Vec<ColIdx> = cut.cols.iter().map(|&c| ColIdx(c as u32)).collect();
            dbg_feasa.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_downlift_a");
            dbg_feasb.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_downlift_b");
            let mut coeff = [0.0_f64; 5];
            for (&c, &v) in cut.cols.iter().zip(cut.vals.iter()) {
                coeff[c] = v;
            }
            if coeff[4] > 1.5 * coeff[1].max(1e-9) && coeff[0] > 2.5 * coeff[1].max(1e-9) {
                saw_downlift_facet = true;
            }
            assert_cut_valid_exhaustive(&weights, cap, cut);
        }
        assert!(
            saw_downlift_facet,
            "expected down-lifted facet 3 x0 + x1 + x2 + x3 + 2 x4 <= 5"
        );
    }

    #[test]
    fn clique_separator_finds_triangle_packing_and_passes_paranoia() {
        // Odd-cycle / triangle packing relaxation:
        //   min -x0 - x1 - x2 s.t. x0 + x1 <= 1, x1 + x2 <= 1, x0 + x2 <= 1.
        // LP optimum is (0.5, 0.5, 0.5) with obj = -1.5; exact 3-clique x0 + x1 + x2 <= 1
        // tightens LP to exact integer optimum -1.0.
        let prob = MipProblem::new(
            "triangle_clique".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin_var("x0", -1.0),
                bin_var("x1", -1.0),
                bin_var("x2", -1.0),
            ],
            vec![
                le_row("e01", &[0, 1], &[1.0, 1.0], 1.0),
                le_row("e12", &[1, 2], &[1.0, 1.0], 1.0),
                le_row("e02", &[0, 2], &[1.0, 1.0], 1.0),
            ],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let is_bin = vec![true; 3];
        let row_int = vec![true; 3];
        let vubs = vec![None; 3];
        let primal = vec![0.5, 0.5, 0.5];
        let graph = CliqueGraph::build(&lp, &is_bin, lp.num_rows);
        let ctx = test_cut_ctx(&lp, &primal, &is_bin, &is_bin, &row_int, &vubs);
        let mut cuts = Vec::new();
        separate_clique_cuts(&ctx, &graph, &mut cuts);
        assert!(!cuts.is_empty(), "expected violated 3-clique cut");

        let dbg_sols = [
            DebugSolution::new(vec![1.0, 0.0, 0.0], 1e-6),
            DebugSolution::new(vec![0.0, 1.0, 0.0], 1e-6),
            DebugSolution::new(vec![0.0, 0.0, 1.0], 1e-6),
        ];
        for cut in &cuts {
            let orig_cols: Vec<ColIdx> = cut.cols.iter().map(|&c| ColIdx(c as u32)).collect();
            for dbg in &dbg_sols {
                dbg.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_clique_triangle");
            }
            assert_eq!(cut.cols.len(), 3, "expected full 3-clique support");
        }

        // Also test complemented binary literals: x0 <= x1, x2 <= x1, x0 + x2 <= 1.
        // Clique {x0, 1 - x1, x2} yields x0 - x1 + x2 <= 0, violated at (0.5, 0.5, 0.5).
        let prob_comp = MipProblem::new(
            "comp_clique".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin_var("x0", -1.0), bin_var("x1", 1.0), bin_var("x2", -1.0)],
            vec![
                le_row("imp0", &[0, 1], &[1.0, -1.0], 0.0),
                le_row("imp2", &[2, 1], &[1.0, -1.0], 0.0),
                le_row("pack02", &[0, 2], &[1.0, 1.0], 1.0),
            ],
        );
        let lp_c = LpProblem::from_mip(&prob_comp, None, None);
        let graph_c = CliqueGraph::build(&lp_c, &is_bin, lp_c.num_rows);
        let ctx_c = test_cut_ctx(&lp_c, &primal, &is_bin, &is_bin, &row_int, &vubs);
        let mut comp_cuts = Vec::new();
        separate_clique_cuts(&ctx_c, &graph_c, &mut comp_cuts);
        assert!(
            !comp_cuts.is_empty(),
            "expected violated complemented 3-clique cut"
        );
        let dbg_comp = [
            DebugSolution::new(vec![0.0, 0.0, 0.0], 1e-6),
            DebugSolution::new(vec![1.0, 1.0, 0.0], 1e-6),
            DebugSolution::new(vec![0.0, 1.0, 1.0], 1e-6),
        ];
        for cut in &comp_cuts {
            let orig_cols: Vec<ColIdx> = cut.cols.iter().map(|&c| ColIdx(c as u32)).collect();
            for dbg in &dbg_comp {
                dbg.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_clique_comp");
            }
        }
    }

    #[test]
    fn implied_bound_separator_finds_vub_vlb_and_strengthening_with_paranoia() {
        // Direct VUB (from 2-var row with tighter col_ub):
        //   x0 in [0, 80], z in {0, 1}, row: x0 + 100 z <= 150.
        //   When z = 1 => x0 <= 50; direct implied-bound cut: x0 + 30 z <= 80.
        //   At (x0=80, z=0.5): row 80 + 50 = 130 <= 150, cut 80 + 15 = 95 > 80.
        // Direct VLB:
        //   x1 in [0, 100], row: -x1 + 40 z <= 10 (i.e. x1 >= 40 z - 10).
        //   When z = 1 => x1 >= 30; direct VLB cut: -x1 + 30 z <= 0.
        //   At (x1=10, z=0.5): row -10 + 20 = 10 <= 10, cut -10 + 15 = 5 > 0.
        // 1-row implied-bound strengthening:
        //   x2, x3 in [0, 6], x2 - 4 z <= 2, x3 - 4 z <= 2, and x2 + x3 <= 10.
        //   When z = 0 => x2 <= 2, x3 <= 2 => M_0 = 4 < 10 => x2 + x3 - 6 z <= 4.
        //   At (z=0.5, x2=4, x3=4): base row 8 <= 10, strengthened cut 8 - 3 = 5 > 4.
        let prob = MipProblem::new(
            "ib_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin_var("z", 0.0),
                cont_var("x0", 0.0, 80.0, -1.0),
                cont_var("x1", 0.0, 100.0, 1.0),
                cont_var("x2", 0.0, 6.0, -1.0),
                cont_var("x3", 0.0, 6.0, -1.0),
            ],
            vec![
                le_row("r_vub", &[1, 0], &[1.0, 100.0], 150.0),
                le_row("r_vlb", &[2, 0], &[-1.0, 40.0], 10.0),
                le_row("r_u2", &[3, 0], &[1.0, -4.0], 2.0),
                le_row("r_u3", &[4, 0], &[1.0, -4.0], 2.0),
                le_row("r_sum", &[3, 4], &[1.0, 1.0], 10.0),
            ],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let is_int = vec![true, false, false, false, false];
        let row_int = vec![false; 5];
        let vubs = vec![None; 5];
        let primal = vec![0.5, 80.0, 10.0, 4.0, 4.0];
        let table = ImpliedBoundTable::build(&lp, &is_int, lp.num_rows);
        let ctx = test_cut_ctx(&lp, &primal, &is_int, &is_int, &row_int, &vubs);
        let mut cuts = Vec::new();
        separate_implied_bound_cuts(&ctx, &table, &mut cuts);
        assert!(
            cuts.len() >= 3,
            "expected direct VUB, direct VLB, and 1-row strengthened cuts, got {}",
            cuts.len()
        );

        let dbg_z0 = DebugSolution::new(vec![0.0, 80.0, 0.0, 2.0, 2.0], 1e-6);
        let dbg_z1 = DebugSolution::new(vec![1.0, 50.0, 30.0, 5.0, 5.0], 1e-6);
        let mut saw_vub = false;
        let mut saw_vlb = false;
        let mut saw_strengthen = false;
        for cut in &cuts {
            let orig_cols: Vec<ColIdx> = cut.cols.iter().map(|&c| ColIdx(c as u32)).collect();
            dbg_z0.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_ib_z0");
            dbg_z1.check_le_cut(&orig_cols, &cut.vals, cut.rhs, "test_ib_z1");
            if cut.cols.contains(&1) && cut.cols.contains(&0) {
                saw_vub = true;
            }
            if cut.cols.contains(&2) && cut.cols.contains(&0) {
                saw_vlb = true;
            }
            if cut.cols.contains(&3) && cut.cols.contains(&4) && cut.cols.contains(&0) {
                saw_strengthen = true;
            }
        }
        assert!(saw_vub, "expected direct VUB implied-bound cut");
        assert!(saw_vlb, "expected direct VLB implied-bound cut");
        assert!(
            saw_strengthen,
            "expected 1-row strengthened implied-bound cut"
        );
    }

    #[test]
    fn degenerate_root_vertex_movement_continues_past_two_zero_gain_rounds_within_caps() {
        use crate::cuts::manage::MAX_STALL_LP_ITERS;

        let prob = MipProblem::new(
            "degen_stall".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin_var("x0", 1.0), bin_var("x1", 1.0)],
            vec![le_row("r0", &[0, 1], &[1.0, 1.0], 1.5)],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let is_int = [true, true];
        let budget = Budget::unbounded();

        // Constant fractionality (total_frac stays 1.0) and zero objective gain on a small
        // nonzero-objective LP with effective cuts and primal vertex movement -> continues up to 8 rounds.
        let mut st = CutLoopState::new(&lp, &[0.5, 0.5], &is_int, 1, f64::NEG_INFINITY);
        for round in 1..=7 {
            let outcome = RoundOutcome {
                new_obj: 1.0,
                primal_move: 0.02,
                round_iters: 50,
                added: 20,
                mean_efficacy: 0.05,
            };
            assert_eq!(
                st.should_continue_after_optimal(outcome, &is_int, &budget, 1.5),
                RoundDecision::Continue,
                "expected vertex-movement continuation at zero-gain round {round}"
            );
        }
        // Round 8 hits MAX_STALL_ROUNDS_DEGEN = 8.
        let round8 = RoundOutcome {
            new_obj: 1.0,
            primal_move: 0.02,
            round_iters: 50,
            added: 20,
            mean_efficacy: 0.05,
        };
        assert_eq!(
            st.should_continue_after_optimal(round8, &is_int, &budget, 1.5),
            RoundDecision::Stop
        );

        // Deterministic LP-iteration cap stops at MAX_STALL_ROUNDS_BASE = 5 when stall_lp_iters > MAX_STALL_LP_ITERS.
        let mut st_cap = CutLoopState::new(&lp, &[0.5, 0.5], &is_int, 1, f64::NEG_INFINITY);
        for round in 1..=4 {
            assert_eq!(
                st_cap.should_continue_after_optimal(
                    RoundOutcome {
                        new_obj: 1.0,
                        primal_move: 0.05,
                        round_iters: if round == 1 { MAX_STALL_LP_ITERS } else { 1 },
                        added: 10,
                        mean_efficacy: 0.05,
                    },
                    &is_int,
                    &budget,
                    1.5,
                ),
                RoundDecision::Continue,
                "expected continuation before MAX_STALL_ROUNDS_BASE at round {round}"
            );
        }
        assert_eq!(
            st_cap.should_continue_after_optimal(
                RoundOutcome {
                    new_obj: 1.0,
                    primal_move: 0.05,
                    round_iters: 1,
                    added: 10,
                    mean_efficacy: 0.05,
                },
                &is_int,
                &budget,
                1.5,
            ),
            RoundDecision::Stop
        );
    }

    #[test]
    fn tiny_row_active_cut_and_clique_caps_prevent_row_explosion() {
        let cfg = CutConfig {
            max_rounds: 24,
            max_cuts_per_round: 60,
            max_active_cuts: 450,
            ..CutConfig::default()
        };
        assert_eq!(manage::effective_cut_limits(&cfg, 39), (390, 39));
        assert_eq!(manage::effective_cut_limits(&cfg, 10), (100, 24));
        assert_eq!(manage::effective_cut_limits(&cfg, 500), (450, 60));
        assert!(!clique_cap_reached(39, 77));
        assert!(clique_cap_reached(39, 78));
        assert!(!clique_cap_reached(101, 250));

        // Build a 6-row (<= 100) binary packing model with two disjoint triangles.
        // Once active cuts reach 2 * orig_num_rows = 12, clique separation must stop.
        let prob = MipProblem::new(
            "tiny_clique_cap".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            (0..6).map(|j| bin_var(&format!("x{j}"), -1.0)).collect(),
            vec![
                le_row("a01", &[0, 1], &[1.0, 1.0], 1.0),
                le_row("a12", &[1, 2], &[1.0, 1.0], 1.0),
                le_row("a02", &[0, 2], &[1.0, 1.0], 1.0),
                le_row("b34", &[3, 4], &[1.0, 1.0], 1.0),
                le_row("b45", &[4, 5], &[1.0, 1.0], 1.0),
                le_row("b35", &[3, 5], &[1.0, 1.0], 1.0),
            ],
        );
        let mut lp = LpProblem::from_mip(&prob, None, None);
        let orig_rows = lp.num_rows;
        assert_eq!(orig_rows, 6);
        let is_bin = vec![true; 6];
        let row_int = vec![true; orig_rows];
        let vubs = vec![None; 6];
        let primal = vec![0.5; 6];
        let graph = CliqueGraph::build(&lp, &is_bin, orig_rows);

        // Before reaching 2 * orig_rows = 12 active cuts, clique cuts separate.
        let ctx_before = CutContext {
            lp: &lp,
            primal: &primal,
            is_int: &is_bin,
            is_bin: &is_bin,
            row_is_int_slack: &row_int,
            vubs: &vubs,
            orig_num_rows: orig_rows,
            max_cut_nnz: 50,
        };
        let mut cuts_before = Vec::new();
        separate_clique_cuts(&ctx_before, &graph, &mut cuts_before);
        assert!(
            !cuts_before.is_empty(),
            "expected clique cuts below 2 * orig_num_rows cap"
        );

        // Append 12 dummy cut rows so active_cuts == 2 * orig_rows -> clique separation stops.
        let dummy_rows: Vec<(Vec<usize>, Vec<f64>, f64, f64)> = (0..12)
            .map(|k| (vec![k % 6], vec![1.0], f64::NEG_INFINITY, 1.0))
            .collect();
        let added_dummy = lp.add_rows_batch(&dummy_rows);
        assert_eq!(added_dummy, 12);
        let ctx_at_cap = CutContext {
            lp: &lp,
            primal: &primal,
            is_int: &is_bin,
            is_bin: &is_bin,
            row_is_int_slack: &row_int,
            vubs: &vubs,
            orig_num_rows: orig_rows,
            max_cut_nnz: 50,
        };
        let mut cuts_at_cap = Vec::new();
        separate_clique_cuts(&ctx_at_cap, &graph, &mut cuts_at_cap);
        assert!(
            cuts_at_cap.is_empty(),
            "expected clique separation to stop at 2 * orig_num_rows active cuts"
        );
    }

    #[test]
    fn large_row_or_zero_obj_degenerate_lp_stops_at_base_stall_rounds() {
        let prob_zero = MipProblem::new(
            "zero_obj_degen".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin_var("x0", 0.0), bin_var("x1", 0.0)],
            vec![le_row("r0", &[0, 1], &[1.0, 1.0], 1.5)],
        );
        let lp_zero = LpProblem::from_mip(&prob_zero, None, None);
        let is_int = [true, true];
        let budget = Budget::unbounded();

        // Case 1: Large-row LP (9,965 rows, like cbs-cta) with zero objective and moving vertex
        // must stop at MAX_STALL_ROUNDS_BASE = 2 instead of dumping 8 zero-gain rounds.
        let mut st_large =
            CutLoopState::new(&lp_zero, &[0.5, 0.5], &is_int, 9_965, f64::NEG_INFINITY);
        let round_out = RoundOutcome {
            new_obj: 0.0,
            primal_move: 0.5,
            round_iters: 100,
            added: 60,
            mean_efficacy: 0.2,
        };
        assert_eq!(
            st_large.should_continue_after_optimal(round_out, &is_int, &budget, 2.0),
            RoundDecision::Continue
        );
        assert_eq!(
            st_large.should_continue_after_optimal(round_out, &is_int, &budget, 2.0),
            RoundDecision::Stop
        );

        // Case 2: Moderate-row LP (<= 4,000 rows) with zero objective and constant frac_count
        // also stops at MAX_STALL_ROUNDS_BASE = 2.
        let mut st_zero_obj =
            CutLoopState::new(&lp_zero, &[0.5, 0.5], &is_int, 500, f64::NEG_INFINITY);
        assert_eq!(
            st_zero_obj.should_continue_after_optimal(round_out, &is_int, &budget, 2.0),
            RoundDecision::Continue
        );
        assert_eq!(
            st_zero_obj.should_continue_after_optimal(round_out, &is_int, &budget, 2.0),
            RoundDecision::Stop
        );

        // Case 3: Moderate-row LP with nonzero objective continues while efficacy >= 5e-3 and
        // cumulative zero-gain cuts <= 320, then stops once cumulative cuts exceed 320.
        let prob_nz = MipProblem::new(
            "nz_degen".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin_var("x0", 23.26), bin_var("x1", 23.26)],
            vec![le_row("r0", &[0, 1], &[1.0, 1.0], 1.5)],
        );
        let lp_nz = LpProblem::from_mip(&prob_nz, None, None);
        let mut st_nz = CutLoopState::new(&lp_nz, &[0.5, 0.5], &is_int, 107, f64::NEG_INFINITY);
        for _ in 0..5 {
            // 5 * 60 = 300 <= 320 -> allowed.
            assert_eq!(
                st_nz.should_continue_after_optimal(
                    RoundOutcome {
                        new_obj: 23.26,
                        primal_move: 0.1,
                        round_iters: 100,
                        added: 60,
                        mean_efficacy: 0.02,
                    },
                    &is_int,
                    &budget,
                    2.0,
                ),
                RoundDecision::Continue
            );
        }
        // 6th zero-gain round pushes cumulative zero-gain cuts to 360 > 320 -> stops.
        assert_eq!(
            st_nz.should_continue_after_optimal(
                RoundOutcome {
                    new_obj: 23.26,
                    primal_move: 0.1,
                    round_iters: 100,
                    added: 60,
                    mean_efficacy: 0.02,
                },
                &is_int,
                &budget,
                2.0,
            ),
            RoundDecision::Stop
        );
    }

    #[test]
    fn productive_round_decision_distinguishes_steep_and_marginal_gain() {
        assert_eq!(extended_max_rounds(0), 0);
        assert_eq!(extended_max_rounds(16), 26);
        assert_eq!(extended_max_rounds(24), 34);
        assert_eq!(extended_max_rounds(195), 200);
        assert_eq!(extended_max_rounds(210), 210);

        let prob = MipProblem::new(
            "prod_state".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin_var("x0", 10.0), bin_var("x1", 10.0)],
            vec![le_row("r0", &[0, 1], &[1.0, 1.0], 1.5)],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let is_int = [true, true];
        let budget = Budget::unbounded();
        let mut st = CutLoopState::new(&lp, &[0.5, 0.5], &is_int, 1, f64::NEG_INFINITY);

        // Steep bound rise (10.0 -> 11.0: gain=1.0 >= 1e-4, rel_gain=1/11 >= 5e-4) -> ContinueProductive.
        assert_eq!(
            st.should_continue_after_optimal(
                RoundOutcome {
                    new_obj: 11.0,
                    primal_move: 0.1,
                    round_iters: 10,
                    added: 5,
                    mean_efficacy: 0.1,
                },
                &is_int,
                &budget,
                1.5,
            ),
            RoundDecision::ContinueProductive
        );
        // Tiny bound rise (11.0 -> 11.001: rel_gain < 5e-4) -> Continue (does not trigger extension).
        assert_eq!(
            st.should_continue_after_optimal(
                RoundOutcome {
                    new_obj: 11.001,
                    primal_move: 0.01,
                    round_iters: 10,
                    added: 5,
                    mean_efficacy: 0.01,
                },
                &is_int,
                &budget,
                1.5,
            ),
            RoundDecision::Continue
        );
    }

    #[test]
    fn productive_rounds_extend_cleanly_beyond_base_max_rounds() {
        // End-to-end check: a model with 4 independent triangle-packing blocks and
        // max_cuts_per_round = 1, max_rounds = 1 needs >1 round to cut all blocks.
        // Productive extension must run past max_rounds = 1 and lift the LP bound from -6.0 to -4.0.
        let mut vars = Vec::new();
        let mut rows = Vec::new();
        for b in 0..4u32 {
            let base = b * 3;
            for k in 0..3 {
                vars.push(bin_var(&format!("x{b}_{k}"), -1.0));
            }
            rows.push(le_row(
                &format!("e{b}_01"),
                &[base, base + 1],
                &[1.0, 1.0],
                1.0,
            ));
            rows.push(le_row(
                &format!("e{b}_12"),
                &[base + 1, base + 2],
                &[1.0, 1.0],
                1.0,
            ));
            rows.push(le_row(
                &format!("e{b}_02"),
                &[base, base + 2],
                &[1.0, 1.0],
                1.0,
            ));
        }
        let ext_prob = MipProblem::new(
            "prod_ext_e2e".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let map = crate::presolve::PresolveMap {
            orig_num_vars: ext_prob.num_vars(),
            reduced_to_orig: (0..ext_prob.num_vars()).collect(),
            fixed_values: vec![None; ext_prob.num_vars()],
            postsolve_ops: Vec::new(),
        };
        let mut ext_lp = LpProblem::from_mip(&ext_prob, None, None);
        let sol0 = solve_lp(&ext_lp, &LpConfig::default());
        assert_eq!(sol0.status, LpStatus::Optimal);
        assert!((sol0.obj_value - (-6.0)).abs() < 1e-6);

        let mut basis = sol0.basis;
        let mut lp_iters = 0u64;
        let mut telemetry = SubsystemTelemetry::default();
        let cfg = CutConfig {
            max_rounds: 1,
            max_cuts_per_round: 1,
            max_active_cuts: 20,
            budget: Budget::unbounded(),
            ..CutConfig::default()
        };
        let env = CutEnv {
            reduced: &ext_prob,
            map: &map,
            debug_sol: None,
            cut_cfg: &cfg,
        };
        let applied = run_root_cut_loop(
            &env,
            &mut ext_lp,
            &mut basis,
            &sol0.primal,
            &mut lp_iters,
            &mut telemetry,
        );
        assert!(
            applied >= 4,
            "expected productive extension beyond max_rounds=1 to apply >=4 cuts, got {applied}"
        );
        let sol1 = solve_lp_with_basis(&ext_lp, &basis, &LpConfig::default());
        assert_eq!(sol1.status, LpStatus::Optimal);
        assert!(
            sol1.obj_value >= -4.01,
            "expected productive extension to close bound to -4.0, got {}",
            sol1.obj_value
        );
    }

    #[test]
    fn cut_bound_gain_high_water_mark_ignores_oscillations_and_carries_across_restarts() {
        let vars = vec![bin_var("x0", -1.0), bin_var("x1", -1.0)];
        let rows = vec![le_row("r0", &[0, 1], &[1.0, 1.0], 1.5)];
        let prob = MipProblem::new(
            "hwm_gain_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let mut lp = LpProblem::from_mip(&prob, None, None);
        let is_int = vec![true, true];
        let mut st = CutLoopState::new(&lp, &[0.75, 0.75], &is_int, 1, f64::NEG_INFINITY);
        let mut basis = solve_lp(&lp, &LpConfig::default()).basis;
        let mut tel = SubsystemTelemetry::default();
        let budget = Budget::unbounded();
        let applied = AppliedRound {
            added: 1,
            families: vec![("gmi", 1)],
            mean_efficacy: 1.0,
            row_families: vec!["gmi"],
        };
        let num_rows = lp.num_rows;
        let make_sol = |x0: f64, x1: f64, b: &Basis| crate::lp::LpSolution {
            status: LpStatus::Optimal,
            obj_value: -(x0 + x1),
            safe_dual_bound: None,
            primal: vec![x0, x1],
            row_duals: vec![0.0; num_rows],
            reduced_costs: vec![0.0; 2],
            basis: b.clone(),
            iters: 1,
            farkas_ray: None,
            telemetry: crate::stats::LpTelemetry::default(),
        };

        let ctx0 = OptimalRoundCtx {
            orig_num_rows: 1,
            base_max_rounds: 4,
            round: 0,
            is_int: &is_int,
            round_budget: &budget,
            time_budget_s: 1.0,
        };
        let mut lp_iters = 0u64;
        let mut profiler = ComponentProfiler::default();
        let mut best_obj = f64::NEG_INFINITY;
        let mut pctx = CutLoopProfileCtx {
            lp_iters: &mut lp_iters,
            telemetry: &mut tel,
            profiler: &mut profiler,
            best_root_cut_obj: &mut best_obj,
            trace: None,
            primal_orig: None,
            shadow: None,
            final_lp: None,
        };
        for (x0, x1) in [(0.6, 0.6), (0.7, 0.7), (0.55, 0.55)] {
            let s = make_sol(x0, x1, &basis);
            let _ = finish_optimal_round(
                &ctx0,
                &mut lp,
                &mut basis,
                &mut st,
                ReusableLp::new(None, s),
                &applied,
                &mut pctx,
            );
        }

        let mut st_restart = CutLoopState::new(&lp, &[0.65, 0.65], &is_int, 1, st.best_obj);
        let s3 = make_sol(0.5, 0.5, &basis);
        let _ = finish_optimal_round(
            &ctx0,
            &mut lp,
            &mut basis,
            &mut st_restart,
            ReusableLp::new(None, s3),
            &applied,
            &mut pctx,
        );

        let gmi_gain = tel.cuts_by_family.get("gmi").map_or(0.0, |s| s.bound_gain);
        assert!(
            (gmi_gain - 0.5).abs() < 1e-9,
            "expected monotonic high-water bound_gain 0.5, got {gmi_gain}"
        );
    }

    #[test]
    fn tailoff_rule_handles_flat_then_rising_geometric_decay_and_oscillation() {
        let prob = MipProblem::new(
            "tailoff_seq".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin_var("x0", 10.0), bin_var("x1", 10.0)],
            vec![le_row("r0", &[0, 1], &[1.0, 1.0], 1.5)],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let is_int = [true, true];
        let budget = Budget::unbounded();
        let make_out = |obj: f64| RoundOutcome {
            new_obj: obj,
            primal_move: 0.05,
            round_iters: 10,
            added: 5,
            mean_efficacy: 0.05,
        };

        // 1. Flat then rising: 3 zero-gain rounds (init_obj=10.0) stay alive under stall_base=5,
        // then rising rounds trigger ContinueProductive once total > 0.
        let mut st_flat = CutLoopState::new(&lp, &[0.5, 0.5], &is_int, 1, f64::NEG_INFINITY);
        for _ in 0..3 {
            assert_eq!(
                st_flat.should_continue_after_optimal(make_out(10.0), &is_int, &budget, 10.0),
                RoundDecision::Continue
            );
        }
        for obj in [11.0, 12.0, 13.0, 14.0] {
            assert_eq!(
                st_flat.should_continue_after_optimal(make_out(obj), &is_int, &budget, 10.0),
                RoundDecision::ContinueProductive
            );
        }

        // 2. Geometric decay: large initial lift, then tiny increments stop once 5-round gain <= 1% of total.
        let mut st_decay = CutLoopState::new(&lp, &[0.5, 0.5], &is_int, 1, f64::NEG_INFINITY);
        let mut cur = 10.0;
        let mut step = 10.0;
        let mut stopped_at = None;
        for r in 0..25 {
            cur += step;
            step *= 0.25;
            if st_decay.should_continue_after_optimal(make_out(cur), &is_int, &budget, 10.0)
                == RoundDecision::Stop
            {
                stopped_at = Some(r);
                break;
            }
        }
        assert!(
            matches!(stopped_at, Some(5..=12)),
            "expected geometric decay to stop cleanly on tailing-off, got {stopped_at:?}"
        );

        // 3. Oscillating around a raised bound (10.0 -> 20.0 +/- 0.01): recent <= 0.01 * total -> Stop.
        let mut st_osc = CutLoopState::new(&lp, &[0.5, 0.5], &is_int, 1, f64::NEG_INFINITY);
        let mut osc_stopped = false;
        for r in 0..10 {
            let obj = if r % 2 == 0 { 20.01 } else { 19.99 };
            if st_osc.should_continue_after_optimal(make_out(obj), &is_int, &budget, 10.0)
                == RoundDecision::Stop
            {
                osc_stopped = true;
                break;
            }
        }
        assert!(
            osc_stopped,
            "expected oscillating bound to stop via tailing-off"
        );
    }

    #[test]
    fn root_cut_loop_publishes_reusable_final_lp_matching_fresh_solve() {
        let prob = MipProblem::new(
            "reuse_final_lp".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                bin_var("x0", -1.0),
                bin_var("x1", -2.0),
                bin_var("x2", -3.0),
            ],
            vec![le_row("r0", &[0, 1, 2], &[2.0, 2.0, 2.0], 3.0)],
        );
        let map = PresolveMap {
            orig_num_vars: 3,
            reduced_to_orig: vec![0, 1, 2],
            fixed_values: Vec::new(),
            postsolve_ops: Vec::new(),
        };
        let mut lp = LpProblem::from_mip(&prob, None, None);
        let init = solve_lp(&lp, &LpConfig::default());
        assert_eq!(init.status, LpStatus::Optimal);
        let mut basis = init.basis;
        let cut_cfg = CutConfig {
            max_rounds: 1,
            budget: Budget::deterministic(None, None),
            ..CutConfig::default()
        };
        let env = CutEnv {
            reduced: &prob,
            map: &map,
            debug_sol: None,
            cut_cfg: &cut_cfg,
        };
        let mut lp_iters = 0u64;
        let mut tel = SubsystemTelemetry::default();
        let mut prof = ComponentProfiler::default();
        let mut best_obj = f64::NEG_INFINITY;
        let mut final_lp = None;
        let mut pctx = CutLoopProfileCtx {
            lp_iters: &mut lp_iters,
            telemetry: &mut tel,
            profiler: &mut prof,
            best_root_cut_obj: &mut best_obj,
            trace: None,
            primal_orig: None,
            shadow: None,
            final_lp: Some(&mut final_lp),
        };
        let added = run_root_cut_loop_profiled(&env, &mut lp, &mut basis, &init.primal, &mut pctx);
        assert!(added > 0);
        assert!(final_lp.is_some());
        if let Some(ReusableLp {
            solver: reused_solver_opt,
            solution: reused_sol,
        }) = final_lp
        {
            if let Some(mut s) = reused_solver_opt {
                assert_eq!(s.shared_model().num_rows(), lp.num_rows);
                assert_eq!(s.take_telemetry().solves, 0);
            }
            let mut fresh = DualSimplexSolver::new(&lp, true);
            let fresh_sol =
                fresh.solve_with_bounds(&lp.col_lb, &lp.col_ub, Some(&basis), &LpConfig::default());
            assert_eq!(reused_sol.status, fresh_sol.status);
            assert!((reused_sol.obj_value - fresh_sol.obj_value).abs() < 1e-6);
            assert_eq!(reused_sol.row_duals.len(), lp.num_rows);
            assert_eq!(reused_sol.primal.len(), fresh_sol.primal.len());
            for (&a, &b) in reused_sol.primal.iter().zip(fresh_sol.primal.iter()) {
                assert!((a - b).abs() < 1e-6);
            }
            for (&a, &b) in reused_sol
                .reduced_costs
                .iter()
                .zip(fresh_sol.reduced_costs.iter())
            {
                assert!((a - b).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn purge_aged_cuts_with_duals_compacts_zero_dual_basic_cut() {
        let prob = MipProblem::new(
            "purge_duals".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin_var("x0", -1.0), bin_var("x1", -2.0)],
            vec![le_row("r0", &[0, 1], &[1.0, 1.0], 1.0)],
        );
        let mut lp = LpProblem::from_mip(&prob, None, None);
        lp.add_row(&[0, 1], &[1.0, 1.0], f64::NEG_INFINITY, 2.0);
        let mut sol = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol.status, LpStatus::Optimal);
        let mut ages = vec![1u16];
        let purge = purge_aged_cuts_with_duals(
            &mut lp,
            &mut sol.basis,
            1,
            Some(&mut ages),
            None,
            0,
            Some(&mut sol.row_duals),
        );
        assert_eq!(purge.dropped, 1);
        assert!(purge.duals_compacted);
        assert_eq!(lp.num_rows, 1);
        assert_eq!(sol.row_duals.len(), 1);
        assert_eq!(sol.basis.basic_vars.len(), 1);
    }

    #[test]
    fn publish_reusable_lp_rejects_row_count_mismatch() {
        let prob = MipProblem::new(
            "reuse_mismatch".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin_var("x0", -1.0), bin_var("x1", -1.0)],
            vec![le_row("r0", &[0, 1], &[1.0, 1.0], 1.5)],
        );
        let mut lp = LpProblem::from_mip(&prob, None, None);
        let mut solver = DualSimplexSolver::new(&lp, true);
        let sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &LpConfig::default());
        lp.add_row(&[0, 1], &[1.0, 1.0], f64::NEG_INFINITY, 1.0);
        let mut out = None;
        publish_reusable_lp(
            &lp,
            Some(ReusableLp {
                solver: Some(solver),
                solution: sol,
            }),
            Some(&mut out),
        );
        assert!(out.is_none());
    }
}
