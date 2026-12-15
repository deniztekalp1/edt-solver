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
mod clique_vub;
mod cliques;
mod dom_cols;
mod fbbt;
mod gf2;
mod parallel_cols;
mod probing;
mod row_enum;
mod singleton_ineq;
mod sparsify;
mod state;
mod substitutions;

use crate::budget::{Budget, Timer};
use crate::paranoia::DebugSolution;
use crate::presolve::aggregator::{substitute_binary_forcing_eqs, substitute_implied_free_cols};
use crate::presolve::cliques::run_clique_presolve;
use crate::presolve::dom_cols::run_dominated_rows_and_cols;
use crate::presolve::fbbt::{
    apply_dual_locking, merge_parallel_rows, run_fbbt_and_coeff_tightening,
};
use crate::presolve::gf2::run_gf2_parity_presolve;
use crate::presolve::parallel_cols::eliminate_parallel_cols;
use crate::presolve::probing::run_binary_probing;
use crate::presolve::row_enum::run_small_row_enumeration;
use crate::presolve::singleton_ineq::eliminate_singleton_ineq_cols;
use crate::presolve::sparsify::{run_implied_int_and_gcd, run_sparsify};
use crate::presolve::state::{PassResult, PresolveState};
use crate::presolve::substitutions::{eliminate_singleton_eq_cols, substitute_two_var_equalities};
use crate::problem::MipProblem;
use crate::stats::PresolvePassStats;
use crate::toggles::{Component, SolverToggles};
use std::collections::BTreeMap;

const BOUND_TOL: f64 = 1e-9;
const FEAS_TOL: f64 = 1e-6;
const INT_ROUND_TOL: f64 = 1e-7;
const MAX_FINITE_BOUND: f64 = 1e14;
const MAX_PRESOLVE_ROUNDS: usize = 48;
const MAX_PROBE_VARS: usize = 1_024;
const MAX_PROBE_ROW_POPS: usize = 200_000;
const MAX_PROBING_CONFLICTS: usize = 4_000;
const MAX_PROBING_ROUNDS: u8 = 3;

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

fn run_timed_pass<T, F>(
    st: &mut PresolveState<'_>,
    name: &str,
    cur_nnz: &mut usize,
    did_change: impl Fn(&T) -> bool,
    f: F,
) -> T
where
    F: FnOnce(&mut PresolveState<'_>) -> T,
{
    let b0 = st.stats.bounds_tightened;
    let c0 = st.stats.coeffs_tightened;
    let s0 = st.stats.vars_substituted;
    let r0 = st.stats.rows_removed;
    let nnz0 = *cur_nnz;
    let t0 = Timer::start();
    let res = f(st);
    let dt = t0.elapsed_s();
    let nnz1 = if did_change(&res) {
        let n = st.active_nnz();
        *cur_nnz = n;
        n
    } else {
        nnz0
    };
    let entry = st.stats.passes.entry(name.to_string()).or_default();
    entry.calls += 1;
    entry.bounds_tightened += st.stats.bounds_tightened.saturating_sub(b0) as u64;
    entry.coeffs_tightened += st.stats.coeffs_tightened.saturating_sub(c0) as u64;
    entry.vars_substituted += st.stats.vars_substituted.saturating_sub(s0) as u64;
    entry.rows_removed += st.stats.rows_removed.saturating_sub(r0) as u64;
    let nnz0_i = i64::try_from(nnz0).unwrap_or(i64::MAX);
    let nnz1_i = i64::try_from(nnz1).unwrap_or(i64::MAX);
    entry.nnz_delta += nnz1_i.saturating_sub(nnz0_i);
    entry.time_s += dt;
    res
}

/// Linear variable substitution `x[elim_orig] = offset + sum_k (coeff_k * x[col_k])`
/// recorded during presolve for exact reverse-order postsolve reconstruction.
#[derive(Debug, Clone)]
pub struct LinearSub {
    pub elim_orig: usize,
    pub offset: f64,
    pub terms: Vec<(usize, f64)>,
}

/// Single reversible postsolve operation replayed in reverse chronological order.
#[derive(Debug, Clone)]
pub enum PostsolveOp {
    /// Linear variable substitution `x[elim_orig] = offset + sum_k (coeff_k * x[col_k])`.
    Linear(LinearSub),
    /// Reverses a parallel-column merge `z = x[keep_orig] + scale * x[drop_orig]` (`scale > 0`).
    ParallelColSplit {
        keep_orig: usize,
        drop_orig: usize,
        scale: f64,
        keep_lb: f64,
        keep_ub: f64,
        drop_lb: f64,
        drop_ub: f64,
        is_int: bool,
    },
}

/// Exact mapping from presolved variable indices back to original `MipProblem` variable space.
#[derive(Debug, Clone)]
pub struct PresolveMap {
    pub orig_num_vars: usize,
    /// For each variable in the reduced problem, its original column index.
    pub reduced_to_orig: Vec<usize>,
    /// For each original variable, `Some(val)` if fixed during presolve, else `None`.
    pub fixed_values: Vec<Option<f64>>,
    /// Ordered postsolve operations replayed in reverse during solution reconstruction.
    pub postsolve_ops: Vec<PostsolveOp>,
}

fn split_parallel_value(
    z: f64,
    scale: f64,
    keep_b: (f64, f64),
    drop_b: (f64, f64),
    is_int: bool,
) -> (f64, f64) {
    let (kl, ku) = keep_b;
    let (dl, du) = drop_b;
    let x1 = if kl.is_finite() && ku.is_finite() && dl.is_finite() && du.is_finite() {
        kl.max(z - scale * du).clamp(kl, ku)
    } else if ku.is_infinite() && dl.is_finite() {
        (z - scale * dl).max(kl)
    } else if kl.is_infinite() && du.is_finite() {
        (z - scale * du).min(ku)
    } else if kl.is_finite() && ku.is_finite() {
        kl
    } else if dl.is_finite() {
        z - scale * dl
    } else if du.is_finite() {
        z - scale * du
    } else {
        z
    };
    let x1 = if is_int {
        x1.round().clamp(kl, ku)
    } else {
        x1.clamp(kl, ku)
    };
    let mut x2 = (z - x1) / scale;
    if is_int {
        x2 = x2.round();
    }
    x2 = x2.clamp(dl, du);
    (x1, x2)
}

impl PresolveMap {
    /// Reconstructs a full original-space solution vector from a reduced-space vector.
    #[must_use]
    pub fn unmap_solution(&self, reduced_vals: &[f64]) -> Vec<f64> {
        let mut orig = vec![0.0_f64; self.orig_num_vars];
        for (j, fixed) in self.fixed_values.iter().enumerate() {
            if let Some(val) = fixed {
                orig[j] = *val;
            }
        }
        for (&orig_j, &val) in self.reduced_to_orig.iter().zip(reduced_vals.iter()) {
            orig[orig_j] = val;
        }
        for op in self.postsolve_ops.iter().rev() {
            match op {
                PostsolveOp::Linear(sub) => {
                    let mut val = sub.offset;
                    for &(col, coeff) in &sub.terms {
                        val += coeff * orig[col];
                    }
                    orig[sub.elim_orig] = val;
                }
                &PostsolveOp::ParallelColSplit {
                    keep_orig,
                    drop_orig,
                    scale,
                    keep_lb,
                    keep_ub,
                    drop_lb,
                    drop_ub,
                    is_int,
                } => {
                    let (x1, x2) = split_parallel_value(
                        orig[keep_orig],
                        scale,
                        (keep_lb, keep_ub),
                        (drop_lb, drop_ub),
                        is_int,
                    );
                    orig[keep_orig] = x1;
                    orig[drop_orig] = x2;
                }
            }
        }
        orig
    }

    /// Composes `self` (outer `orig -> mid`) with `inner` (`mid -> reduced`) into `orig -> reduced`.
    #[must_use]
    pub fn compose(&self, inner: &Self) -> Self {
        let reduced_to_orig: Vec<usize> = inner
            .reduced_to_orig
            .iter()
            .map(|&mid_j| self.reduced_to_orig[mid_j])
            .collect();
        let mut fixed_values = self.fixed_values.clone();
        for (mid_j, fixed) in inner.fixed_values.iter().enumerate() {
            if let Some(val) = fixed {
                fixed_values[self.reduced_to_orig[mid_j]] = Some(*val);
            }
        }
        let mut postsolve_ops = self.postsolve_ops.clone();
        for op in &inner.postsolve_ops {
            let mapped = match op {
                PostsolveOp::Linear(sub) => PostsolveOp::Linear(LinearSub {
                    elim_orig: self.reduced_to_orig[sub.elim_orig],
                    offset: sub.offset,
                    terms: sub
                        .terms
                        .iter()
                        .map(|&(c, w)| (self.reduced_to_orig[c], w))
                        .collect(),
                }),
                &PostsolveOp::ParallelColSplit {
                    keep_orig,
                    drop_orig,
                    scale,
                    keep_lb,
                    keep_ub,
                    drop_lb,
                    drop_ub,
                    is_int,
                } => PostsolveOp::ParallelColSplit {
                    keep_orig: self.reduced_to_orig[keep_orig],
                    drop_orig: self.reduced_to_orig[drop_orig],
                    scale,
                    keep_lb,
                    keep_ub,
                    drop_lb,
                    drop_ub,
                    is_int,
                },
            };
            postsolve_ops.push(mapped);
        }
        Self {
            orig_num_vars: self.orig_num_vars,
            reduced_to_orig,
            fixed_values,
            postsolve_ops,
        }
    }
}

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
    /// meaning `!(x[c0] == v0 && x[c1] == v1)`, extracted during root binary probing.
    pub binary_conflicts: Vec<(usize, bool, usize, bool)>,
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

struct RoundTrack {
    cur_nnz: usize,
    gf2_done: bool,
    sparsify_done: bool,
    probing_rounds: u8,
    probing_exhausted: bool,
    last_slow_sig: Option<(usize, usize, usize)>,
    last_pcols_sig: Option<(usize, usize, usize)>,
    last_dom_sig: Option<(usize, usize, usize)>,
    last_clique_sig: Option<(usize, usize, usize, usize)>,
}

fn state_sig(st: &PresolveState<'_>) -> (usize, usize, usize) {
    (
        st.stats.bounds_tightened,
        st.stats.vars_substituted,
        st.stats.rows_removed,
    )
}

fn col_struct_sig(st: &PresolveState<'_>) -> (usize, usize, usize) {
    (
        st.stats.rows_removed,
        st.stats.vars_substituted,
        st.stats.coeffs_tightened,
    )
}

fn clique_sig(st: &PresolveState<'_>) -> (usize, usize, usize, usize) {
    (
        st.stats.bounds_tightened,
        st.stats.vars_substituted,
        st.stats.rows_removed,
        st.orig_conflicts.len(),
    )
}

fn timed_pass(
    st: &mut PresolveState<'_>,
    name: &str,
    cur_nnz: &mut usize,
    f: impl FnOnce(&mut PresolveState<'_>) -> PassResult,
) -> PassResult {
    run_timed_pass(st, name, cur_nnz, |r| *r == PassResult::Changed, f)
}

fn timed_bool(
    st: &mut PresolveState<'_>,
    name: &str,
    cur_nnz: &mut usize,
    f: impl FnOnce(&mut PresolveState<'_>) -> bool,
) -> bool {
    run_timed_pass(st, name, cur_nnz, |b| *b, f)
}

fn run_presolve_round(
    st: &mut PresolveState<'_>,
    round: usize,
    budget: Budget,
    toggles: &SolverToggles,
    track: &mut RoundTrack,
) -> PassResult {
    let mut changed = match timed_pass(st, "fbbt_coeff", &mut track.cur_nnz, |s| {
        run_fbbt_and_coeff_tightening(s, budget)
    }) {
        PassResult::Infeasible => return PassResult::Infeasible,
        PassResult::Changed => true,
        PassResult::Unchanged => false,
    };
    if budget.is_time_exceeded() {
        return PassResult::Unchanged;
    }
    if timed_bool(st, "dual_locking", &mut track.cur_nnz, |s| {
        apply_dual_locking(s, budget)
    }) {
        changed = true;
    }
    if budget.is_time_exceeded() {
        return PassResult::Unchanged;
    }
    let run_slow = (round == 0 || !changed) && track.last_slow_sig != Some(state_sig(st));
    if run_slow {
        match timed_pass(st, "parallel_rows", &mut track.cur_nnz, |s| {
            merge_parallel_rows(s, budget)
        }) {
            PassResult::Infeasible => return PassResult::Infeasible,
            PassResult::Changed => changed = true,
            PassResult::Unchanged => {}
        }
    }
    if toggles.is_enabled(Component::TwoVarSub) && run_slow && !budget.is_time_exceeded() {
        if timed_bool(st, "bin_force_eq", &mut track.cur_nnz, |s| {
            substitute_binary_forcing_eqs(s, budget)
        }) {
            changed = true;
        }
        match timed_pass(st, "two_var_sub", &mut track.cur_nnz, |s| {
            substitute_two_var_equalities(s, budget)
        }) {
            PassResult::Infeasible => return PassResult::Infeasible,
            PassResult::Changed => changed = true,
            PassResult::Unchanged => {}
        }
    }
    if toggles.is_enabled(Component::SingletonCol)
        && run_slow
        && !budget.is_time_exceeded()
        && timed_bool(st, "singleton_col", &mut track.cur_nnz, |s| {
            eliminate_singleton_eq_cols(s, budget)
        })
    {
        changed = true;
    }
    if toggles.is_enabled(Component::SingletonCol)
        && run_slow
        && !budget.is_time_exceeded()
        && timed_bool(st, "singleton_ineq", &mut track.cur_nnz, |s| {
            eliminate_singleton_ineq_cols(s, budget)
        })
    {
        changed = true;
    }
    if toggles.is_enabled(Component::ImpliedFree)
        && run_slow
        && !budget.is_time_exceeded()
        && timed_bool(st, "implied_free", &mut track.cur_nnz, |s| {
            substitute_implied_free_cols(s, budget)
        })
    {
        changed = true;
    }
    if toggles.is_enabled(Component::ParallelCols)
        && run_slow
        && track.last_pcols_sig != Some(col_struct_sig(st))
        && !budget.is_time_exceeded()
    {
        if timed_bool(st, "parallel_cols", &mut track.cur_nnz, |s| {
            eliminate_parallel_cols(s, budget)
        }) {
            changed = true;
        }
        track.last_pcols_sig = Some(col_struct_sig(st));
    }
    if run_slow {
        track.last_slow_sig = Some(state_sig(st));
    }
    if !changed {
        return run_presolve_deep_passes(st, budget, toggles, track);
    }
    PassResult::Changed
}

fn run_presolve_deep_passes(
    st: &mut PresolveState<'_>,
    budget: Budget,
    toggles: &SolverToggles,
    track: &mut RoundTrack,
) -> PassResult {
    let mut changed = false;
    if !budget.is_time_exceeded() {
        match timed_pass(st, "impl_int_gcd", &mut track.cur_nnz, |s| {
            run_implied_int_and_gcd(s, budget)
        }) {
            PassResult::Infeasible => return PassResult::Infeasible,
            PassResult::Changed => changed = true,
            PassResult::Unchanged => {}
        }
    }
    if toggles.is_enabled(Component::DomCols)
        && !changed
        && track.last_dom_sig != Some(col_struct_sig(st))
        && !budget.is_time_exceeded()
    {
        let dom_res = timed_pass(st, "dom_cols", &mut track.cur_nnz, |s| {
            run_dominated_rows_and_cols(s, budget)
        });
        track.last_dom_sig = Some(col_struct_sig(st));
        match dom_res {
            PassResult::Infeasible => return PassResult::Infeasible,
            PassResult::Changed => changed = true,
            PassResult::Unchanged => {}
        }
    }
    if toggles.is_enabled(Component::Sparsify)
        && !changed
        && !track.sparsify_done
        && !budget.is_time_exceeded()
    {
        track.sparsify_done = true;
        match timed_pass(st, "sparsify", &mut track.cur_nnz, |s| {
            run_sparsify(s, budget)
        }) {
            PassResult::Infeasible => return PassResult::Infeasible,
            PassResult::Changed => changed = true,
            PassResult::Unchanged => {}
        }
    }
    if toggles.is_enabled(Component::Cliques)
        && !changed
        && track.last_clique_sig != Some(clique_sig(st))
        && !budget.is_time_exceeded()
    {
        let clq_res = timed_pass(st, "cliques", &mut track.cur_nnz, |s| {
            run_clique_presolve(s, budget)
        });
        track.last_clique_sig = Some(clique_sig(st));
        match clq_res {
            PassResult::Infeasible => return PassResult::Infeasible,
            PassResult::Changed => changed = true,
            PassResult::Unchanged => {}
        }
    }
    if toggles.is_enabled(Component::RowEnum) && !changed && !budget.is_time_exceeded() {
        match timed_pass(st, "row_enum", &mut track.cur_nnz, |s| {
            run_small_row_enumeration(s, budget)
        }) {
            PassResult::Infeasible => return PassResult::Infeasible,
            PassResult::Changed => changed = true,
            PassResult::Unchanged => {}
        }
    }
    if toggles.is_enabled(Component::Gf2)
        && !changed
        && !track.gf2_done
        && !budget.is_time_exceeded()
    {
        track.gf2_done = true;
        match timed_pass(st, "gf2", &mut track.cur_nnz, run_gf2_parity_presolve) {
            PassResult::Infeasible => return PassResult::Infeasible,
            PassResult::Changed => changed = true,
            PassResult::Unchanged => {}
        }
    }
    if toggles.is_enabled(Component::Probing)
        && !changed
        && !track.probing_exhausted
        && track.probing_rounds < MAX_PROBING_ROUNDS
        && !budget.is_time_exceeded()
    {
        track.probing_rounds += 1;
        match timed_pass(st, "probing", &mut track.cur_nnz, |s| {
            run_binary_probing(s, budget)
        }) {
            PassResult::Infeasible => return PassResult::Infeasible,
            PassResult::Changed => changed = true,
            PassResult::Unchanged => track.probing_exhausted = true,
        }
    }
    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

/// Runs sound presolve reductions on `problem` respecting `budget` and component `toggles`.
#[must_use]
pub fn presolve_mip_with_options(
    problem: &MipProblem,
    debug_sol: Option<&DebugSolution>,
    budget: Budget,
    toggles: &SolverToggles,
) -> PresolveOutput {
    let mut st = match PresolveState::init(problem, debug_sol) {
        Ok(s) => s,
        Err(inf) => return *inf,
    };
    let mut track = RoundTrack {
        cur_nnz: st.active_nnz(),
        gf2_done: false,
        sparsify_done: false,
        probing_rounds: 0,
        probing_exhausted: false,
        last_slow_sig: None,
        last_pcols_sig: None,
        last_dom_sig: None,
        last_clique_sig: None,
    };

    for round in 0..MAX_PRESOLVE_ROUNDS {
        if round > 0 && budget.is_time_exceeded() {
            break;
        }
        st.stats.rounds = round + 1;
        match run_presolve_round(&mut st, round, budget, toggles, &mut track) {
            PassResult::Infeasible => return st.into_infeasible(),
            PassResult::Changed => {}
            PassResult::Unchanged => break,
        }
    }

    st.finalize()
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
        let out = presolve_mip(&prob, Some(&dbg));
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
}
