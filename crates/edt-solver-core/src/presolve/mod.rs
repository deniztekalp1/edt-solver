//! Sound MILP presolve reductions with live `--features paranoia` verification.
//!
//! Implemented reductions:
//! 1. Integrality domain tightening (`ceil(lb)`, `floor(ub)`).
//! 2. Iterative Feasibility-Based Bound Tightening (FBBT) & redundant row elimination.
//! 3. Binary coefficient tightening on one-sided constraints.
//! 4. Strict dual-locking / zero-column variable fixing & parallel row merging.
//! 5. Exact 2-variable equality, singleton-column, and implied-free substitutions.
//! 6. Unbounded GF(2) parity presolve and budgeted deterministic binary probing.

mod aggregator;
mod block_proj;
mod block_proj_bound;
mod block_proj_stage;
mod clique_strengthen;
mod clique_strengthen_card;
mod clique_vub;
mod cliques;
mod coeff_tighten;
mod disj_simplify;
mod disj_simplify_cert;
mod dom_cols;
mod dom_rows;
mod dual_agg;
mod exact_sum;
mod fbbt;
mod gf2;
mod implications;
mod implications_probe;
mod integer_div;
mod integer_div_rref;
mod locks;
mod paired_probe;
mod paired_probe_engine;
mod parallel_cols;
mod postsolve;
mod probing;
mod probing_oneof;
mod probing_sp;
mod probing_sp_engine;
mod row_agg;
mod row_agg_stage;
mod row_enum;
mod schedule;
mod singleton_ineq;
mod sparsify;
mod state;
mod substitutions;
mod witness;

use crate::budget::Budget;
use crate::paranoia::DebugSolution;
use crate::presolve::{
    aggregator::{substitute_binary_forcing_eqs, substitute_implied_free_cols},
    dom_cols::run_dominated_rows_and_cols,
    dual_agg::apply_vub_dual_aggregation,
    fbbt::{merge_parallel_rows, run_fbbt_and_coeff_tightening, run_fbbt_dirty_seed},
    gf2::run_gf2_parity_presolve,
    locks::{apply_dual_locking, tighten_single_lock_rows_to_eq},
    paired_probe::run_paired_binary_probing,
    parallel_cols::eliminate_parallel_cols,
    row_enum::run_small_row_enumeration,
    schedule::{
        RoundTrack, col_struct_sig, dom_sig, gated_bool, gated_pass, progress_sig,
        run_disj_simplify_deep_pass, run_impl_and_clique_passes, run_integer_div_deep_pass,
        run_probing_deep_pass, run_timed_pass, should_rerun_heavy3, state_sig, timed_bool,
        timed_pass,
    },
    singleton_ineq::{eliminate_doubleton_ineq_cols, eliminate_singleton_ineq_cols},
    sparsify::{run_implied_int_and_gcd, run_sparsify},
    state::{PassResult, PresolveState},
    substitutions::{eliminate_singleton_eq_cols, substitute_two_var_equalities},
};
use crate::problem::MipProblem;
use crate::row_activity::{BOUND_TOL, INT_ROUND_TOL, MAX_FINITE_BOUND};
use crate::stats::PresolvePassStats;
use crate::toggles::{Component, SolverToggles};
use std::collections::BTreeMap;
use std::sync::Arc;

const FEAS_TOL: f64 = 1e-6;
const MAX_PRESOLVE_ROUNDS: usize = 256;
const MAX_FAST_SWEEPS_PER_ROUND: usize = 32;
const MAX_PROBE_VARS: usize = 2_048;
const MAX_PROBE_ROW_POPS: usize = 200_000;
const MAX_PROBING_CONFLICTS: usize = 4_000;
const MAX_EXPORTED_BINARY_CONFLICTS: usize = 4_096;
const MAX_PROBING_ROUNDS: u8 = 32;

/// Result status of presolve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresolveStatus {
    /// Problem reduced cleanly and still requires solving.
    Reduced,
    /// Problem proven infeasible during presolve.
    Infeasible,
    /// All variables fixed and verified feasible during presolve.
    Solved,
}

/// Statistics collected during presolve.
#[derive(Debug, Clone, Default)]
pub struct PresolveStats {
    pub rounds: usize,
    pub bounds_tightened: usize,
    pub coeffs_tightened: usize,
    pub vars_fixed: usize,
    pub vars_substituted: usize,
    pub rows_removed: usize,
    pub probing_fixings: usize,
    pub passes: BTreeMap<String, PresolvePassStats>,
}

pub use crate::presolve::block_proj::{
    BlockEnumResult, BlockProjMetrics, BlockProjOutcome, BlockProjStep, BlockProjectionCertData,
    BlockProjectionConfig, CompleteBlockTable, IncompleteConfigPool, ProjectedConfig,
    enumerate_block_complete, project_small_blocks,
};
pub use crate::presolve::block_proj_bound::{CheckedPriceBound, compute_checked_price_bound};
pub use crate::presolve::postsolve::{
    BlockProjectionOp, BlockWitnessTable, LinearSub, PostsolveError, PostsolveOp, PresolveMap,
    RowAggKind, RowAggregationOp,
};
pub use crate::presolve::row_agg::{
    RowAggModes, RowAggStep, aggregate_interchangeable_rows_once,
    aggregate_interchangeable_rows_once_forced_collision,
    aggregate_interchangeable_rows_with_modes,
    aggregate_interchangeable_rows_with_modes_forced_collision,
};

/// Output of `presolve_mip`.
#[derive(Debug, Clone)]
pub struct PresolveOutput {
    pub status: PresolveStatus,
    pub reduced: MipProblem,
    pub map: PresolveMap,
    pub stats: PresolveStats,
    /// If `status == PresolveStatus::Solved`, holds the verified original-space solution.
    pub fixed_solution: Option<Vec<f64>>,
    /// Tightened original-space lower bounds (useful for box dual bounds or debugging).
    pub orig_lb: Vec<f64>,
    /// Tightened original-space upper bounds.
    pub orig_ub: Vec<f64>,
    /// Globally valid 2-literal binary conflicts `(c0, v0, c1, v1)` (in reduced variable indices)
    /// meaning `!(x[c0] == v0 && x[c1] == v1)`, exported from probing, implications, and cliques.
    pub binary_conflicts: Vec<(usize, bool, usize, bool)>,
    /// Transformed debug witness (when a `--debug-solution` was provided), valid on `reduced`.
    pub debug_sol: Option<DebugSolution>,
    pub block_proj_cert: Option<Arc<BlockProjectionCertData>>,
}

/// Runs sound presolve reductions on `problem`.
#[must_use]
pub fn presolve_mip(problem: &MipProblem, debug_sol: Option<&DebugSolution>) -> PresolveOutput {
    presolve_mip_with_options(
        problem,
        debug_sol,
        Budget::unbounded(),
        &SolverToggles::default(),
    )
}

/// Runs sound presolve reductions on `problem`, stopping cleanly if `budget` expires.
#[must_use]
pub fn presolve_mip_with_budget(
    problem: &MipProblem,
    debug_sol: Option<&DebugSolution>,
    budget: Budget,
) -> PresolveOutput {
    presolve_mip_with_options(problem, debug_sol, budget, &SolverToggles::default())
}

fn run_presolve_fast_loop(
    st: &mut PresolveState<'_>,
    round: usize,
    budget: Budget,
    toggles: &SolverToggles,
    track: &mut RoundTrack,
    force_flush: bool,
) -> Option<bool> {
    let primal_only = toggles.is_primal_only_presolve();
    let max_sweeps = if round == 0 {
        1
    } else {
        MAX_FAST_SWEEPS_PER_ROUND
    };
    let mut fast_converged = false;
    let mut col_rows_cache: Option<Vec<Vec<usize>>> = None;
    let mut dirty_seed: Option<Vec<usize>> = None;
    let mut was_fixed: Vec<bool> = Vec::new();

    for sweep in 0..max_sweeps {
        let cur_p = progress_sig(st);
        let run_fbbt = dirty_seed.is_some()
            || sweep > 0
            || track
                .gate_fbbt
                .should_run(cur_p, track.nnz.cur_nnz, track.scale, force_flush);
        let (fbbt_res, fbbt_converged) = if run_fbbt {
            let res = run_timed_pass(
                st,
                "fbbt_coeff",
                &mut track.nnz,
                |(r, _)| *r == PassResult::Changed,
                |s| {
                    if let Some(seed) = dirty_seed.take() {
                        run_fbbt_dirty_seed(s, budget, &seed, &mut col_rows_cache)
                    } else {
                        run_fbbt_and_coeff_tightening(s, budget, &mut col_rows_cache)
                    }
                },
            );
            track
                .gate_fbbt
                .record(progress_sig(st), res.0 == PassResult::Changed);
            res
        } else {
            (PassResult::Unchanged, true)
        };
        let mut sweep_changed = match fbbt_res {
            PassResult::Infeasible => return None,
            PassResult::Changed => true,
            PassResult::Unchanged => false,
        };
        if budget.is_time_exceeded() {
            track.nnz.flush_if_dirty(st, "fbbt_coeff");
            return Some(false);
        }

        let cur_p2 = progress_sig(st);
        let run_dual = !primal_only
            && track
                .gate_dual_lock
                .should_run(cur_p2, track.nnz.cur_nnz, track.scale, force_flush);
        let dual_changed = if run_dual {
            if fbbt_converged && sweep + 1 < max_sweeps {
                let n = st.num_vars();
                was_fixed.resize(n, false);
                for (j, slot) in was_fixed.iter_mut().enumerate() {
                    *slot = st.is_fixed(j);
                }
            }
            let dc = timed_bool(st, "dual_locking", &mut track.nnz, |s| {
                apply_dual_locking(s, budget)
            });
            track.gate_dual_lock.record(progress_sig(st), dc);
            if dc && fbbt_converged && sweep + 1 < max_sweeps {
                dirty_seed = Some(
                    (0..was_fixed.len())
                        .filter(|&j| !was_fixed[j] && st.is_fixed(j))
                        .collect(),
                );
            }
            dc
        } else {
            false
        };
        if dual_changed {
            sweep_changed = true;
        }
        if budget.is_time_exceeded() {
            track.nnz.flush_if_dirty(st, "fbbt_coeff");
            return Some(false);
        }
        if !sweep_changed || (fbbt_converged && !dual_changed) {
            fast_converged = true;
            break;
        }
    }
    track.nnz.flush_if_dirty(st, "fbbt_coeff");
    Some(fast_converged)
}

fn run_presolve_round(
    st: &mut PresolveState<'_>,
    round: usize,
    budget: Budget,
    toggles: &SolverToggles,
    track: &mut RoundTrack,
    force_flush: bool,
) -> PassResult {
    let Some(fast_converged) =
        run_presolve_fast_loop(st, round, budget, toggles, track, force_flush)
    else {
        return PassResult::Infeasible;
    };
    if budget.is_time_exceeded() {
        return PassResult::Unchanged;
    }
    let mut slow_changed = false;
    if (round == 0 || fast_converged) && (force_flush || track.last_slow_sig != Some(state_sig(st)))
    {
        match run_presolve_slow_passes(st, budget, toggles, track, force_flush) {
            PassResult::Infeasible => return PassResult::Infeasible,
            PassResult::Changed => slow_changed = true,
            PassResult::Unchanged => {}
        }
        if !slow_changed && !force_flush {
            track.last_slow_sig = Some(state_sig(st));
        }
    }
    if slow_changed || !fast_converged {
        return PassResult::Changed;
    }
    run_presolve_deep_passes(st, budget, toggles, track, force_flush)
}

fn run_presolve_slow_passes(
    st: &mut PresolveState<'_>,
    budget: Budget,
    toggles: &SolverToggles,
    track: &mut RoundTrack,
    force_flush: bool,
) -> PassResult {
    let sf = (track.scale, force_flush);
    let mut changed = false;
    match gated_pass(
        st,
        "parallel_rows",
        &mut track.gate_par_rows,
        &mut track.nnz,
        sf,
        |s| merge_parallel_rows(s, budget),
    ) {
        PassResult::Infeasible => return PassResult::Infeasible,
        PassResult::Changed => changed = true,
        PassResult::Unchanged => {}
    }
    if toggles.is_enabled(Component::TwoVarSub) && !budget.is_time_exceeded() {
        if gated_bool(
            st,
            "bin_force_eq",
            &mut track.gate_bin_force,
            &mut track.nnz,
            sf,
            |s| substitute_binary_forcing_eqs(s, budget),
        ) {
            changed = true;
        }
        if !budget.is_time_exceeded() {
            match gated_pass(
                st,
                "two_var_sub",
                &mut track.gate_two_var,
                &mut track.nnz,
                sf,
                |s| substitute_two_var_equalities(s, budget),
            ) {
                PassResult::Infeasible => return PassResult::Infeasible,
                PassResult::Changed => changed = true,
                PassResult::Unchanged => {}
            }
        }
    }
    if toggles.is_enabled(Component::SingletonCol)
        && !budget.is_time_exceeded()
        && run_singleton_slow_passes(st, budget, track, sf)
    {
        changed = true;
    }
    if toggles.is_enabled(Component::ImpliedFree)
        && !budget.is_time_exceeded()
        && gated_bool(
            st,
            "implied_free",
            &mut track.gate_imp_free,
            &mut track.nnz,
            sf,
            |s| substitute_implied_free_cols(s, budget),
        )
    {
        changed = true;
    }
    if toggles.is_enabled(Component::ParallelCols)
        && should_rerun_heavy3(
            track.last_pcols_sig,
            col_struct_sig(st),
            track.nnz.cur_nnz,
            track.scale,
            force_flush,
        )
        && !budget.is_time_exceeded()
    {
        if timed_bool(st, "parallel_cols", &mut track.nnz, |s| {
            eliminate_parallel_cols(s, budget)
        }) {
            changed = true;
        }
        track.last_pcols_sig = Some(col_struct_sig(st));
    }
    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

fn run_singleton_slow_passes(
    st: &mut PresolveState<'_>,
    budget: Budget,
    track: &mut RoundTrack,
    sf: (usize, bool),
) -> bool {
    let mut changed = gated_bool(
        st,
        "singleton_col",
        &mut track.gate_sing_col,
        &mut track.nnz,
        sf,
        |s| eliminate_singleton_eq_cols(s, budget),
    );
    if !budget.is_time_exceeded() {
        changed |= gated_bool(
            st,
            "singleton_ineq",
            &mut track.gate_sing_ineq,
            &mut track.nnz,
            sf,
            |s| eliminate_singleton_ineq_cols(s, budget),
        );
    }
    if !budget.is_time_exceeded() {
        changed |= gated_bool(
            st,
            "doubleton_ineq",
            &mut track.gate_dbl_ineq,
            &mut track.nnz,
            sf,
            |s| eliminate_doubleton_ineq_cols(s, budget),
        );
    }
    changed
}

fn run_presolve_deep_passes(
    st: &mut PresolveState<'_>,
    budget: Budget,
    toggles: &SolverToggles,
    track: &mut RoundTrack,
    force_flush: bool,
) -> PassResult {
    let sf = (track.scale, force_flush);
    if !budget.is_time_exceeded() {
        let r = gated_pass(
            st,
            "impl_int_gcd",
            &mut track.gate_impl_gcd,
            &mut track.nnz,
            sf,
            |s| run_implied_int_and_gcd(s, budget),
        );
        if r != PassResult::Unchanged {
            return r;
        }
    }
    if toggles.is_enabled(Component::IntegerDiv) && !budget.is_time_exceeded() {
        let r = run_integer_div_deep_pass(st, budget, track, sf);
        if r != PassResult::Unchanged {
            return r;
        }
    }
    let allow_dual = !toggles.is_primal_only_presolve() && !budget.is_time_exceeded();
    if allow_dual
        && gated_bool(
            st,
            "vub_dual_agg",
            &mut track.gate_dual_agg,
            &mut track.nnz,
            sf,
            |s| apply_vub_dual_aggregation(s, budget),
        )
    {
        track.last_slow_sig = None;
        return PassResult::Changed;
    }
    if toggles.is_enabled(Component::DisjSimplify) && !budget.is_time_exceeded() {
        let r = run_disj_simplify_deep_pass(st, budget, track);
        if r != PassResult::Unchanged {
            return r;
        }
    }
    if toggles.is_enabled(Component::DomCols)
        && should_rerun_heavy3(
            track.last_dom_sig,
            dom_sig(st),
            track.nnz.cur_nnz,
            track.scale,
            force_flush,
        )
        && !budget.is_time_exceeded()
    {
        let r = timed_pass(st, "dom_cols", &mut track.nnz, |s| {
            run_dominated_rows_and_cols(s, budget)
        });
        track.last_dom_sig = Some(dom_sig(st));
        if r != PassResult::Unchanged {
            return r;
        }
    }
    if allow_dual
        && !budget.is_time_exceeded()
        && gated_bool(
            st,
            "single_lock_eq",
            &mut track.gate_single_lock,
            &mut track.nnz,
            sf,
            |s| tighten_single_lock_rows_to_eq(s, budget),
        )
    {
        track.last_slow_sig = None;
        return PassResult::Changed;
    }
    if toggles.is_enabled(Component::Sparsify)
        && track.sparsify_runs < 3
        && track.last_sparsify_sig != Some((st.stats.rows_removed, st.stats.vars_substituted))
        && !budget.is_time_exceeded()
    {
        track.sparsify_runs += 1;
        let r = timed_pass(st, "sparsify", &mut track.nnz, |s| run_sparsify(s, budget));
        track.last_sparsify_sig = Some((st.stats.rows_removed, st.stats.vars_substituted));
        if r != PassResult::Unchanged {
            return r;
        }
    }
    let r = run_impl_and_clique_passes(st, budget, toggles, track, force_flush);
    if r != PassResult::Unchanged {
        return r;
    }
    run_late_deep_passes(st, budget, toggles, track, sf)
}

fn run_late_deep_passes(
    st: &mut PresolveState<'_>,
    budget: Budget,
    toggles: &SolverToggles,
    track: &mut RoundTrack,
    sf: (usize, bool),
) -> PassResult {
    if toggles.is_enabled(Component::RowEnum) && !budget.is_time_exceeded() {
        let r = gated_pass(
            st,
            "row_enum",
            &mut track.gate_row_enum,
            &mut track.nnz,
            sf,
            |s| run_small_row_enumeration(s, budget),
        );
        if r != PassResult::Unchanged {
            return r;
        }
    }
    if toggles.is_enabled(Component::Gf2) && !track.gf2_done && !budget.is_time_exceeded() {
        track.gf2_done = true;
        let r = timed_pass(st, "gf2", &mut track.nnz, run_gf2_parity_presolve);
        if r != PassResult::Unchanged {
            return r;
        }
    }
    if toggles.is_enabled(Component::PairedProbe)
        && track.paired_probe_runs < 2
        && track.last_paired_probe_sig != Some(state_sig(st))
        && !budget.is_time_exceeded()
    {
        track.paired_probe_runs += 1;
        let r = timed_pass(st, "paired_probe", &mut track.nnz, |s| {
            run_paired_binary_probing(s, budget)
        });
        track.last_paired_probe_sig = Some(state_sig(st));
        if r != PassResult::Unchanged {
            return r;
        }
    }
    if toggles.is_enabled(Component::Probing)
        && !track.probing_exhausted
        && track.probing_rounds < MAX_PROBING_ROUNDS
        && !budget.is_time_exceeded()
    {
        return run_probing_deep_pass(st, budget, track);
    }
    PassResult::Unchanged
}

/// Runs sound presolve reductions on `problem` respecting `budget` and component `toggles`.
#[must_use]
pub fn presolve_mip_with_options(
    problem: &MipProblem,
    debug_sol: Option<&DebugSolution>,
    budget: Budget,
    toggles: &SolverToggles,
) -> PresolveOutput {
    crate::work::add((problem.num_rows() + problem.num_vars() + problem.num_nnz()).max(1) as u64);
    let mut st = match PresolveState::init(problem, debug_sol) {
        Ok(s) => s,
        Err(inf) => return *inf,
    };
    let mut track = RoundTrack::new(&st, problem.num_rows() + problem.num_vars());

    for round in 0..MAX_PRESOLVE_ROUNDS {
        if round > 0 && budget.is_time_exceeded() {
            break;
        }
        st.stats.rounds = round + 1;
        match run_presolve_round(&mut st, round, budget, toggles, &mut track, false) {
            PassResult::Infeasible => return st.into_infeasible(),
            PassResult::Changed => {}
            PassResult::Unchanged => {
                if track.has_pending_gated(&st) && !budget.is_time_exceeded() {
                    track.last_slow_sig = None;
                    match run_presolve_round(&mut st, round, budget, toggles, &mut track, true) {
                        PassResult::Infeasible => return st.into_infeasible(),
                        PassResult::Changed => continue,
                        PassResult::Unchanged => break,
                    }
                }
                break;
            }
        }
    }

    let mut out = st.finalize();
    if (toggles.is_enabled(Component::RowAggregation)
        || toggles.is_enabled(Component::RowAggregationOptional))
        && out.status == PresolveStatus::Reduced
        && !budget.is_time_exceeded()
    {
        out = row_agg_stage::apply_row_aggregation_stage(problem, out, budget, toggles);
    }
    if toggles.is_enabled(Component::BlockProjection)
        && out.status == PresolveStatus::Reduced
        && !budget.is_time_exceeded()
    {
        out = block_proj_stage::apply_block_projection_stage(problem, out, budget, toggles);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::problem::{ConstraintRow, ObjSense, RowSense, VarType, Variable};

    #[test]
    fn fbbt_tightens_bounds_and_substitutes_fixed_vars() {
        let prob = MipProblem::new(
            "fbbt_test".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -10.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Integer,
                    lb: 0.0,
                    ub: 10.0,
                    obj: -1.0,
                },
            ],
            vec![ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 4.0,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![5.0, 1.0],
            }],
        );
        let dbg = DebugSolution::new(vec![0.0, 4.0], 1e-6);
        let out = presolve_mip(&prob, Some(&dbg));
        assert_eq!(out.status, PresolveStatus::Solved);
        let sol = out.fixed_solution.unwrap_or_default();
        assert!((sol[0] - 0.0).abs() < 1e-9);
        assert!((sol[1] - 4.0).abs() < 1e-9);
    }

    #[test]
    fn binary_coeff_tightening_preserves_feasible_solutions() {
        let prob = MipProblem::new(
            "coeff_test".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1.0,
                },
            ],
            vec![ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 5.0,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![4.0, 3.0],
            }],
        );
        let dbg = DebugSolution::new(vec![1.0, 0.0], 1e-6);
        let mut toggles = SolverToggles::default();
        toggles.disable(Component::SingletonCol);
        toggles.disable(Component::ParallelCols);
        toggles.disable(Component::DomCols);
        let out = presolve_mip_with_options(&prob, Some(&dbg), Budget::unbounded(), &toggles);
        assert_eq!(out.status, PresolveStatus::Reduced);
        assert!(out.stats.coeffs_tightened >= 2);
        assert!((out.reduced.rows[0].rhs - 2.0).abs() < 1e-9);
    }

    #[test]
    fn two_var_substitution_parallel_rows_and_probing_are_sound() {
        let prob = MipProblem::new(
            "deep_pre".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 2.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 1.0,
                },
                Variable {
                    name: "x2".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -3.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "r0".to_string(),
                    sense: RowSense::Eq,
                    lhs: 1.0,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "r1".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0,
                    cols: vec![ColIdx(1), ColIdx(2)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "r2".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 2.0,
                    cols: vec![ColIdx(1), ColIdx(2)],
                    vals: vec![2.0, 2.0],
                },
                ConstraintRow {
                    name: "r3".to_string(),
                    sense: RowSense::Ge,
                    lhs: 1.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(2)],
                    vals: vec![1.0, 1.0],
                },
            ],
        );
        let dbg = DebugSolution::new(vec![1.0, 0.0, 1.0], 1e-6);
        let out = presolve_mip(&prob, Some(&dbg));
        assert_eq!(out.status, PresolveStatus::Solved);
        assert!(out.stats.vars_substituted >= 1);
        let sol = out.fixed_solution.unwrap_or_default();
        assert!((sol[0] - 1.0).abs() < 1e-9);
        assert!((sol[1] - 0.0).abs() < 1e-9);
        assert!((sol[2] - 1.0).abs() < 1e-9);
        assert!((prob.eval_obj(&sol) - (-1.0)).abs() < 1e-9);

        let mut no_cliques = SolverToggles::default();
        no_cliques.disable(Component::Cliques);
        no_cliques.disable(Component::CliqueStrengthen);
        no_cliques.disable(Component::Implications);
        let out_probe =
            presolve_mip_with_options(&prob, Some(&dbg), Budget::unbounded(), &no_cliques);
        assert_eq!(out_probe.status, PresolveStatus::Solved);
        assert!(out_probe.stats.probing_fixings >= 1);
    }

    #[test]
    fn gf2_xor_parity_presolve_solves_and_refutes_soundly() {
        let mut vars = Vec::new();
        for i in 0..3 {
            vars.push(Variable {
                name: format!("x{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 1.0,
            });
        }
        for i in 0..3 {
            vars.push(Variable {
                name: format!("k{i}"),
                var_type: VarType::Integer,
                lb: 0.0,
                ub: 5.0,
                obj: 0.0,
            });
        }
        let rows = vec![
            ConstraintRow {
                name: "xor0".to_string(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(3)],
                vals: vec![1.0, 1.0, -2.0],
            },
            ConstraintRow {
                name: "xor1".to_string(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(1), ColIdx(2), ColIdx(4)],
                vals: vec![1.0, 1.0, -2.0],
            },
            ConstraintRow {
                name: "xor2".to_string(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(5)],
                vals: vec![1.0, 1.0, 1.0, -2.0],
            },
        ];
        let prob = MipProblem::new(
            "gf2_sat".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars.clone(),
            rows.clone(),
        );
        let dbg = DebugSolution::new(vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0], 1e-6);
        let out = presolve_mip(&prob, Some(&dbg));
        assert_eq!(out.status, PresolveStatus::Solved);
        let sol = out.fixed_solution.unwrap_or_default();
        assert!((sol[0] - 0.0).abs() < 1e-9);
        assert!((sol[1] - 1.0).abs() < 1e-9);
        assert!((sol[2] - 0.0).abs() < 1e-9);

        let mut vars_inf = vars;
        vars_inf.push(Variable {
            name: "k3".to_string(),
            var_type: VarType::Integer,
            lb: 0.0,
            ub: 5.0,
            obj: 0.0,
        });
        let mut rows_inf = rows;
        rows_inf.push(ConstraintRow {
            name: "xor3".to_string(),
            sense: RowSense::Eq,
            lhs: 1.0,
            rhs: 1.0,
            cols: vec![ColIdx(0), ColIdx(2), ColIdx(6)],
            vals: vec![1.0, 1.0, -2.0],
        });
        let prob_inf = MipProblem::new(
            "gf2_unsat".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars_inf,
            rows_inf,
        );
        let out_inf = presolve_mip(&prob_inf, None);
        assert_eq!(out_inf.status, PresolveStatus::Infeasible);
    }

    #[test]
    fn singleton_pivot_keeps_first_tie_and_rejects_nonintegral_substitution() {
        let n = 1024_u32;
        let vars = (0..n)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 1.0,
            })
            .collect();
        let row = ConstraintRow {
            name: "pick".into(),
            sense: RowSense::Eq,
            lhs: 512.0,
            rhs: 512.0,
            cols: (0..n).map(ColIdx).collect(),
            vals: (0..n).map(|j| if j == n - 1 { 2.0 } else { 1.0 }).collect(),
        };
        let problem = MipProblem::new(
            "wide".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            vec![row],
        );
        let out = presolve_mip(&problem, None);
        let PostsolveOp::Linear(pivot) = &out.map.postsolve_ops[0] else {
            return;
        };
        assert_eq!(pivot.elim_orig, 0);
        assert_eq!(pivot.terms.len(), n as usize - 1);
        assert!(pivot.terms.contains(&(n as usize - 1, -2.0)));
    }

    #[test]
    fn singleton_pivot_skips_wide_row_with_no_integral_pivot() {
        let n = 1024_u32;
        let vars = (0..n)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 1.0,
            })
            .collect();
        let wide_row = ConstraintRow {
            name: "wide_non_div".into(),
            sense: RowSense::Eq,
            lhs: 6.0,
            rhs: 6.0,
            cols: (0..n).map(ColIdx).collect(),
            vals: (0..n).map(|j| if j >= n - 2 { 3.0 } else { 2.0 }).collect(),
        };
        let extra_row = ConstraintRow {
            name: "tie_y".into(),
            sense: RowSense::Ge,
            lhs: 1.0,
            rhs: f64::INFINITY,
            cols: vec![ColIdx(n - 2), ColIdx(n - 1)],
            vals: vec![1.0, 1.0],
        };
        let problem = MipProblem::new(
            "wide_no_pivot".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            vec![wide_row, extra_row],
        );
        let mut toggles = SolverToggles::default();
        toggles.disable(Component::ParallelCols);
        let out = presolve_mip_with_options(&problem, None, Budget::unbounded(), &toggles);
        assert_eq!(out.status, PresolveStatus::Reduced);
        assert!(out.map.postsolve_ops.is_empty());

        // With parallel columns enabled, the 1022 identical columns merge and presolve solves it.
        let out_full = presolve_mip(&problem, None);
        assert_eq!(out_full.status, PresolveStatus::Solved);
        if let Some(ref sol) = out_full.fixed_solution {
            assert!((problem.eval_obj(sol) - 2.0).abs() <= 1e-6);
        }
    }

    #[test]
    fn singleton_eq_col_and_implied_free_sub_are_sound() {
        let vars = vec![
            Variable {
                name: "x0".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -4.0,
            },
            Variable {
                name: "x1".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -5.0,
            },
            Variable {
                name: "x2".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -3.0,
            },
            Variable {
                name: "s".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: f64::INFINITY,
                obj: 1.0,
            },
            Variable {
                name: "w".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 10.0,
                obj: 1.0,
            },
        ];
        let rows = vec![
            ConstraintRow {
                name: "slack_eq".to_string(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(3)],
                vals: vec![2.0, 3.0, -1.0],
            },
            ConstraintRow {
                name: "def_w".to_string(),
                sense: RowSense::Eq,
                lhs: 0.0,
                rhs: 0.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(4)],
                vals: vec![1.0, 1.0, -2.0],
            },
            ConstraintRow {
                name: "use_w".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: vec![ColIdx(4), ColIdx(2)],
                vals: vec![1.0, 1.0],
            },
        ];
        let prob = MipProblem::new(
            "singleton_and_impfree".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let dbg = DebugSolution::new(vec![1.0, 1.0, 1.0, 4.0, 1.0], 1e-6);
        let out = presolve_mip(&prob, Some(&dbg));
        assert_ne!(out.status, PresolveStatus::Infeasible);
        assert!(out.stats.vars_substituted >= 2);
        let mut red_vals = vec![0.0; out.reduced.num_vars()];
        for (ri, &oi) in out.map.reduced_to_orig.iter().enumerate() {
            red_vals[ri] = match oi {
                0..=2 => 1.0,
                _ => 0.0,
            };
        }
        let orig = out.map.unmap_solution(&red_vals);
        assert!((orig[3] - 4.0).abs() < 1e-9, "s={}", orig[3]);
        assert!((orig[4] - 1.0).abs() < 1e-9, "w={}", orig[4]);
        let red_obj = out.reduced.obj_offset
            + out
                .reduced
                .vars
                .iter()
                .zip(red_vals.iter())
                .map(|(v, &x)| v.obj * x)
                .sum::<f64>();
        assert!((red_obj - (-7.0)).abs() < 1e-9, "red_obj={red_obj}");
    }

    #[test]
    fn slow_pass_cascade_runs_parallel_rows_after_two_var_sub() {
        // r_eq: x0 - x1 == 0  (two_var_sub eliminates x1 := x0)
        // r_a:  x0 + x2 + x3 <= 2
        // r_b:  x1 + x2 + x3 <= 2  (becomes x0 + x2 + x3 <= 2, parallel to r_a!)
        // Every variable has both up- and down-locks and [0, 1] bounds so fast passes do nothing;
        // without the last_slow_sig fix, parallel_rows never reruns after two_var_sub.
        let vars = (0..4)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 1.0,
                obj: -1.0,
            })
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "r_eq".into(),
                sense: RowSense::Eq,
                lhs: 0.0,
                rhs: 0.0,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, -1.0],
            },
            ConstraintRow {
                name: "r_a".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: vec![ColIdx(0), ColIdx(2), ColIdx(3)],
                vals: vec![1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "r_b".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: vec![ColIdx(1), ColIdx(2), ColIdx(3)],
                vals: vec![1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "r_c".into(),
                sense: RowSense::Ge,
                lhs: 0.5,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(2), ColIdx(3)],
                vals: vec![1.0, 2.0, -1.0],
            },
            ConstraintRow {
                name: "r_d".into(),
                sense: RowSense::Ge,
                lhs: 0.5,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(2), ColIdx(3)],
                vals: vec![-1.0, 1.0, 2.0],
            },
        ];
        let prob = MipProblem::new(
            "slow_cascade".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let mut toggles = SolverToggles::default();
        toggles.disable(Component::DomCols);
        toggles.disable(Component::SingletonCol);
        toggles.disable(Component::ImpliedFree);
        toggles.disable(Component::ParallelCols);
        let out = presolve_mip_with_options(&prob, None, Budget::unbounded(), &toggles);
        assert_eq!(out.status, PresolveStatus::Reduced);
        assert!(
            out.stats
                .passes
                .get("parallel_rows")
                .is_some_and(|p| p.rows_removed >= 1),
            "expected parallel_rows to merge duplicate row after two_var_sub, stats={:?}",
            out.stats.passes
        );
    }

    #[test]
    fn presolve_exports_valid_reduced_space_binary_implications_with_paranoia() {
        // Variable 0 is fixed to 1 by r_fix so surviving binary variables x1, x2, x3, x4
        // remap to shifted reduced indices. Probing is disabled to verify the structural
        // conflict bus exports implications & clique conflicts directly into binary_conflicts.
        let mk_bin = |name: &str, obj: f64| Variable {
            name: name.into(),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj,
        };
        let prob = MipProblem::new(
            "conflict_bus_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                mk_bin("fixed0", 0.0),
                mk_bin("x1", -3.0),
                mk_bin("x2", -2.0),
                mk_bin("x3", -4.0),
                mk_bin("x4", -1.0),
                mk_bin("x5", -0.5),
            ],
            vec![
                ConstraintRow {
                    name: "r_fix".into(),
                    sense: RowSense::Ge,
                    lhs: 1.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0)],
                    vals: vec![1.0],
                },
                // x1 <= x2  (x1=1 => x2=1, i.e. !(x1=1 && x2=0))
                ConstraintRow {
                    name: "r_impl".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(1), ColIdx(2)],
                    vals: vec![1.0, -1.0],
                },
                // Clique: x2 + x3 + x4 <= 1 (pairwise !(xi=1 && xj=1))
                ConstraintRow {
                    name: "r_clq".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0,
                    cols: vec![ColIdx(2), ColIdx(3), ColIdx(4)],
                    vals: vec![1.0, 1.0, 1.0],
                },
                ConstraintRow {
                    name: "r_cov".into(),
                    sense: RowSense::Ge,
                    lhs: 1.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(1), ColIdx(3), ColIdx(4)],
                    vals: vec![1.0, 1.0, 1.0],
                },
                ConstraintRow {
                    name: "r_knap_u".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 5.0,
                    cols: vec![ColIdx(1), ColIdx(2), ColIdx(3), ColIdx(4), ColIdx(5)],
                    vals: vec![2.0, 3.0, 2.0, 4.0, 3.0],
                },
                ConstraintRow {
                    name: "r_knap_l".into(),
                    sense: RowSense::Ge,
                    lhs: 2.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(1), ColIdx(2), ColIdx(3), ColIdx(4), ColIdx(5)],
                    vals: vec![1.0, 2.0, 3.0, 2.0, 4.0],
                },
            ],
        );
        let dbg = DebugSolution::new(vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0], 1e-6);
        let mut toggles = SolverToggles::default();
        toggles.disable(Component::Probing);
        let out = presolve_mip_with_options(&prob, Some(&dbg), Budget::unbounded(), &toggles);
        assert_eq!(out.status, PresolveStatus::Reduced);
        assert!(
            !out.binary_conflicts.is_empty(),
            "expected structural implications/cliques to populate binary_conflicts"
        );
        let witness = out.debug_sol.as_ref().unwrap_or(&dbg);
        let n_red = out.reduced.num_vars();
        for &(r0, v0, r1, v1) in &out.binary_conflicts {
            assert!(r0 < r1 && r1 < n_red);
            let x0 = witness.values[out.map.reduced_to_orig[r0]] > 0.5;
            let x1 = witness.values[out.map.reduced_to_orig[r1]] > 0.5;
            assert!(
                !(x0 == v0 && x1 == v1),
                "exported conflict ({r0}={v0}, {r1}={v1}) violated by debug_sol"
            );
        }
    }
}
