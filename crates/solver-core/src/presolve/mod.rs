//! Sound MILP presolve reductions with live `--features paranoia` verification.
//!
//! Implemented reductions:
//! 1. Integrality domain tightening (`ceil(lb)`, `floor(ub)`).
//! 2. Iterative Feasibility-Based Bound Tightening (FBBT) & singleton row elimination.
//! 3. Redundant row detection and removal.
//! 4. Binary coefficient tightening on one-sided constraints.
//! 5. Strict dual-locking / zero-column variable fixing.
//! 6. Fixed-variable substitution with exact full-space postsolve reconstruction.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::paranoia::DebugSolution;
use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use crate::toggles::{Component, SolverToggles};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

const BOUND_TOL: f64 = 1e-9;
const FEAS_TOL: f64 = 1e-6;
const INT_ROUND_TOL: f64 = 1e-7;
const MAX_FINITE_BOUND: f64 = 1e14;
const MAX_PRESOLVE_ROUNDS: usize = 16;
const MAX_PROBE_VARS: usize = 256;
const MAX_PROBE_ROW_POPS: usize = 80_000;
const MAX_PROBING_CONFLICTS: usize = 4_000;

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
}

/// Linear variable substitution `x[elim_orig] = offset + sum_k (coeff_k * x[col_k])`
/// recorded during presolve for exact reverse-order postsolve reconstruction.
#[derive(Debug, Clone)]
pub struct LinearSub {
    pub elim_orig: usize,
    pub offset: f64,
    pub terms: Vec<(usize, f64)>,
}

/// Exact mapping from presolved variable indices back to original `MipProblem` variable space.
#[derive(Debug, Clone)]
pub struct PresolveMap {
    pub orig_num_vars: usize,
    /// For each variable in the reduced problem, its original column index.
    pub reduced_to_orig: Vec<usize>,
    /// For each original variable, `Some(val)` if fixed during presolve, else `None`.
    pub fixed_values: Vec<Option<f64>>,
    /// Ordered linear substitutions replayed in reverse during postsolve.
    pub substitutions: Vec<LinearSub>,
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
        for sub in self.substitutions.iter().rev() {
            let mut val = sub.offset;
            for &(col, coeff) in &sub.terms {
                val += coeff * orig[col];
            }
            orig[sub.elim_orig] = val;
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
        let mut substitutions = self.substitutions.clone();
        for sub in &inner.substitutions {
            substitutions.push(LinearSub {
                elim_orig: self.reduced_to_orig[sub.elim_orig],
                offset: sub.offset,
                terms: sub
                    .terms
                    .iter()
                    .map(|&(c, w)| (self.reduced_to_orig[c], w))
                    .collect(),
            });
        }
        Self {
            orig_num_vars: self.orig_num_vars,
            reduced_to_orig,
            fixed_values,
            substitutions,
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

/// Runs sound presolve reductions on `problem` respecting `budget` and component `toggles`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn presolve_mip_with_options(
    problem: &MipProblem,
    debug_sol: Option<&DebugSolution>,
    budget: Budget,
    toggles: &SolverToggles,
) -> PresolveOutput {
    let past_deadline = || budget.is_time_exceeded();
    let n = problem.num_vars();
    let mut stats = PresolveStats::default();

    let mut lb = vec![0.0_f64; n];
    let mut ub = vec![0.0_f64; n];

    // Step 1: Initial integrality domain tightening.
    for (j, var) in problem.vars.iter().enumerate() {
        let (l, u) = tighten_var_domain(var.var_type, var.lb, var.ub);
        if l > u + BOUND_TOL {
            return infeasible_output(problem, lb, ub, stats);
        }
        if let Some(dbg) = debug_sol {
            dbg.check_var_bound(ColIdx(j as u32), l, u, "presolve_init_domain");
        }
        lb[j] = l;
        ub[j] = u;
    }

    // Working copy of active rows, objective, and variable substitution status.
    let mut active_rows: Vec<bool> = problem
        .rows
        .iter()
        .map(|r| r.sense != RowSense::Free)
        .collect();
    let mut row_lhs: Vec<f64> = problem.rows.iter().map(|r| r.lhs).collect();
    let mut row_rhs: Vec<f64> = problem.rows.iter().map(|r| r.rhs).collect();
    let mut row_cols: Vec<Vec<usize>> = problem
        .rows
        .iter()
        .map(|r| r.cols.iter().map(|c| c.as_usize()).collect())
        .collect();
    let mut row_vals: Vec<Vec<f64>> = problem.rows.iter().map(|r| r.vals.clone()).collect();
    let mut work_obj: Vec<f64> = problem.vars.iter().map(|v| v.obj).collect();
    let mut new_obj_offset = problem.obj_offset;
    let mut substituted = vec![false; n];
    let mut substitutions: Vec<LinearSub> = Vec::new();
    let mut orig_conflicts: Vec<(usize, bool, usize, bool)> = Vec::new();
    let mut probing_done = false;
    let mut gf2_done = false;

    // Iterative FBBT + redundant row elimination + binary coefficient tightening + dual locking.
    for round in 0..MAX_PRESOLVE_ROUNDS {
        if round > 0 && past_deadline() {
            break;
        }
        stats.rounds = round + 1;
        let mut changed = false;
        let cur_m = active_rows.len();

        // Pass A: FBBT and redundancy/infeasibility checks over active rows.
        for i in 0..cur_m {
            if i.is_multiple_of(1024) && past_deadline() {
                break;
            }
            if !active_rows[i] {
                continue;
            }
            let act = compute_row_activity(&row_cols[i], &row_vals[i], &lb, &ub);

            // Row infeasibility check.
            if (act.inf_min == 0 && act.fin_min > row_rhs[i] + FEAS_TOL)
                || (act.inf_max == 0 && act.fin_max < row_lhs[i] - FEAS_TOL)
            {
                return infeasible_output(problem, lb, ub, stats);
            }

            // Row redundancy check.
            let lb_redundant =
                !row_lhs[i].is_finite() || (act.inf_min == 0 && act.fin_min >= row_lhs[i] - 1e-7);
            let ub_redundant =
                !row_rhs[i].is_finite() || (act.inf_max == 0 && act.fin_max <= row_rhs[i] + 1e-7);
            if lb_redundant && ub_redundant {
                active_rows[i] = false;
                stats.rows_removed += 1;
                changed = true;
                continue;
            }

            // Propagate implied variable bounds.
            let rhs = row_rhs[i];
            let lhs = row_lhs[i];
            for (&j, &a) in row_cols[i].iter().zip(row_vals[i].iter()) {
                if a.abs() <= 1e-9 {
                    continue;
                }
                let (mut new_l, mut new_u) = (lb[j], ub[j]);

                // From sum a_k x_k <= rhs:
                if rhs.is_finite()
                    && let Some(min_wo_j) = act.min_without(a, lb[j], ub[j])
                {
                    let bound = (rhs - min_wo_j) / a;
                    if bound.is_finite() && bound.abs() <= MAX_FINITE_BOUND {
                        if a > 0.0 {
                            new_u = new_u.min(bound);
                        } else {
                            new_l = new_l.max(bound);
                        }
                    }
                }

                // From sum a_k x_k >= lhs:
                if lhs.is_finite()
                    && let Some(max_wo_j) = act.max_without(a, lb[j], ub[j])
                {
                    let bound = (lhs - max_wo_j) / a;
                    if bound.is_finite() && bound.abs() <= MAX_FINITE_BOUND {
                        if a > 0.0 {
                            new_l = new_l.max(bound);
                        } else {
                            new_u = new_u.min(bound);
                        }
                    }
                }

                // Apply integrality rounding with safe tolerance.
                if matches!(problem.vars[j].var_type, VarType::Binary | VarType::Integer) {
                    if new_l.is_finite() && new_l > lb[j] + BOUND_TOL {
                        new_l = (new_l - INT_ROUND_TOL).ceil();
                    }
                    if new_u.is_finite() && new_u < ub[j] - BOUND_TOL {
                        new_u = (new_u + INT_ROUND_TOL).floor();
                    }
                }

                let improved_l = new_l > lb[j] + 1e-7 * (1.0 + lb[j].abs());
                let improved_u = new_u < ub[j] - 1e-7 * (1.0 + ub[j].abs());
                if improved_l || improved_u {
                    let eff_l = if improved_l { new_l } else { lb[j] };
                    let eff_u = if improved_u { new_u } else { ub[j] };
                    if eff_l > eff_u + BOUND_TOL {
                        return infeasible_output(problem, lb, ub, stats);
                    }
                    if let Some(dbg) = debug_sol {
                        dbg.check_var_bound(ColIdx(j as u32), eff_l, eff_u, "presolve_fbbt");
                    }
                    lb[j] = eff_l;
                    ub[j] = eff_u;
                    stats.bounds_tightened += 1;
                    changed = true;
                }
            }

            // Pass B: Binary coefficient tightening on one-sided rows (`<=` or `>=`).
            if !row_lhs[i].is_finite() && row_rhs[i].is_finite() {
                let act2 = compute_row_activity(&row_cols[i], &row_vals[i], &lb, &ub);
                if act2.inf_max == 0 {
                    let mut row_changed = false;
                    let mut cur_max = act2.fin_max;
                    let mut cur_rhs = row_rhs[i];
                    for idx in 0..row_cols[i].len() {
                        let j = row_cols[i][idx];
                        if problem.vars[j].var_type != VarType::Binary
                            || (ub[j] - lb[j]).abs() < 0.5
                        {
                            continue;
                        }
                        let a = row_vals[i][idx];
                        if a > 1e-7 {
                            // If x_j = 0, max activity is cur_max - a.
                            let max_at_0 = cur_max - a;
                            let slack = cur_rhs - max_at_0;
                            if slack > 1e-6 * (1.0 + cur_rhs.abs()) && slack < a - 1e-9 {
                                row_vals[i][idx] = a - slack;
                                cur_rhs -= slack;
                                cur_max -= slack;
                                stats.coeffs_tightened += 1;
                                row_changed = true;
                            }
                        } else if a < -1e-7 {
                            // Max activity uses x_j = 0; when x_j = 1, max activity is cur_max + a.
                            let max_at_1 = cur_max + a;
                            let slack = cur_rhs - max_at_1;
                            if slack > 1e-6 * (1.0 + cur_rhs.abs()) && slack < (-a) - 1e-9 {
                                row_vals[i][idx] = a + slack;
                                stats.coeffs_tightened += 1;
                                row_changed = true;
                            }
                        }
                    }
                    if row_changed {
                        row_rhs[i] = cur_rhs;
                        if let Some(dbg) = debug_sol {
                            let c_idxs: Vec<ColIdx> =
                                row_cols[i].iter().map(|&c| ColIdx(c as u32)).collect();
                            dbg.check_le_cut(
                                &c_idxs,
                                &row_vals[i],
                                cur_rhs,
                                "presolve_coeff_tightening_le",
                            );
                        }
                        changed = true;
                    }
                }
            } else if row_lhs[i].is_finite() && !row_rhs[i].is_finite() {
                // One-sided `>=` row: symmetric binary coefficient tightening.
                let act2 = compute_row_activity(&row_cols[i], &row_vals[i], &lb, &ub);
                if act2.inf_min == 0 {
                    let mut row_changed = false;
                    let mut cur_min = act2.fin_min;
                    let mut cur_lhs = row_lhs[i];
                    for idx in 0..row_cols[i].len() {
                        let j = row_cols[i][idx];
                        if problem.vars[j].var_type != VarType::Binary
                            || (ub[j] - lb[j]).abs() < 0.5
                        {
                            continue;
                        }
                        let a = row_vals[i][idx];
                        if a > 1e-7 {
                            // Min activity uses x_j = 0; when x_j = 1, min activity is cur_min + a.
                            let min_at_1 = cur_min + a;
                            let slack = min_at_1 - cur_lhs;
                            if slack > 1e-6 * (1.0 + cur_lhs.abs()) && slack < a - 1e-9 {
                                row_vals[i][idx] = a - slack;
                                stats.coeffs_tightened += 1;
                                row_changed = true;
                            }
                        } else if a < -1e-7 {
                            // Min activity uses x_j = 1; when x_j = 0, min activity is cur_min - a.
                            let min_at_0 = cur_min - a;
                            let slack = min_at_0 - cur_lhs;
                            if slack > 1e-6 * (1.0 + cur_lhs.abs()) && slack < (-a) - 1e-9 {
                                row_vals[i][idx] = a + slack;
                                cur_lhs += slack;
                                cur_min += slack;
                                stats.coeffs_tightened += 1;
                                row_changed = true;
                            }
                        }
                    }
                    if row_changed {
                        row_lhs[i] = cur_lhs;
                        if let Some(dbg) = debug_sol {
                            let c_idxs: Vec<ColIdx> =
                                row_cols[i].iter().map(|&c| ColIdx(c as u32)).collect();
                            let neg_vals: Vec<f64> = row_vals[i].iter().map(|&v| -v).collect();
                            dbg.check_le_cut(
                                &c_idxs,
                                &neg_vals,
                                -cur_lhs,
                                "presolve_coeff_tightening_ge",
                            );
                        }
                        changed = true;
                    }
                }
            }
        }

        if past_deadline() {
            break;
        }

        // Pass C: Strict dual-locking variable fixing.
        if apply_dual_locking(
            problem,
            &work_obj,
            &substituted,
            &active_rows,
            &row_lhs,
            &row_rhs,
            &row_cols,
            &row_vals,
            &mut lb,
            &mut ub,
            debug_sol,
            &mut stats,
        ) {
            changed = true;
        }

        if past_deadline() {
            break;
        }

        // Pass D: Parallel/duplicate row merging (only when fast passes slowed down or early round).
        if round == 0 || !changed {
            match merge_parallel_rows(
                &mut active_rows,
                &mut row_lhs,
                &mut row_rhs,
                &row_cols,
                &row_vals,
                &lb,
                &ub,
                &mut stats,
            ) {
                ParallelRowResult::Infeasible => {
                    return infeasible_output(problem, lb, ub, stats);
                }
                ParallelRowResult::Changed => changed = true,
                ParallelRowResult::Unchanged => {}
            }
        }

        // Pass E1: Exact 2-variable equality substitution (`a_1 x_1 + a_2 x_2 = b`).
        if toggles.is_enabled(Component::TwoVarSub) && (round == 0 || !changed) && !past_deadline()
        {
            match substitute_two_var_equalities(
                problem,
                &mut active_rows,
                &mut row_lhs,
                &mut row_rhs,
                &mut row_cols,
                &mut row_vals,
                &mut work_obj,
                &mut new_obj_offset,
                &mut lb,
                &mut ub,
                &mut substituted,
                &mut substitutions,
                debug_sol,
                &mut stats,
            ) {
                SubResult::Infeasible => return infeasible_output(problem, lb, ub, stats),
                SubResult::Changed => changed = true,
                SubResult::Unchanged => {}
            }
        }

        // Pass E2: Fold singleton continuous / exact-integer slack columns in equality rows into row bounds.
        if toggles.is_enabled(Component::SingletonCol)
            && (round == 0 || !changed)
            && !past_deadline()
            && eliminate_singleton_eq_cols(
                problem,
                &mut active_rows,
                &mut row_lhs,
                &mut row_rhs,
                &mut row_cols,
                &mut row_vals,
                &mut work_obj,
                &mut new_obj_offset,
                &lb,
                &ub,
                &mut substituted,
                &mut substitutions,
                debug_sol,
                budget,
                &mut stats,
            )
        {
            changed = true;
        }

        // Pass E3: Implied-free continuous column aggregation in small equality rows (bounded fill-in).
        if toggles.is_enabled(Component::ImpliedFree)
            && (round == 0 || !changed)
            && !past_deadline()
            && substitute_implied_free_cols(
                problem,
                &mut active_rows,
                &mut row_lhs,
                &mut row_rhs,
                &mut row_cols,
                &mut row_vals,
                &mut work_obj,
                &mut new_obj_offset,
                &lb,
                &ub,
                &mut substituted,
                &mut substitutions,
                debug_sol,
                budget,
                &mut stats,
            )
        {
            changed = true;
        }

        // Pass F: Unbounded GF(2) XOR/Parity Gauss-Jordan RREF over integer equality rows.
        if toggles.is_enabled(Component::Gf2) && !changed && !gf2_done && !past_deadline() {
            gf2_done = true;
            match run_gf2_parity_presolve(
                problem,
                &mut active_rows,
                &mut row_lhs,
                &mut row_rhs,
                &mut row_cols,
                &mut row_vals,
                &substituted,
                &mut lb,
                &mut ub,
                debug_sol,
                &mut stats,
            ) {
                Gf2Result::Infeasible => return infeasible_output(problem, lb, ub, stats),
                Gf2Result::Changed => changed = true,
                Gf2Result::Unchanged => {}
            }
        }

        // Pass G: Budgeted deterministic binary probing once cheaper passes converge.
        if toggles.is_enabled(Component::Probing) && !changed && !probing_done && !past_deadline() {
            probing_done = true;
            match run_binary_probing(
                problem,
                &active_rows,
                &row_lhs,
                &row_rhs,
                &row_cols,
                &row_vals,
                &substituted,
                &mut lb,
                &mut ub,
                &mut orig_conflicts,
                debug_sol,
                budget,
                &mut stats,
            ) {
                ProbeResult::Infeasible => return infeasible_output(problem, lb, ub, stats),
                ProbeResult::Changed => changed = true,
                ProbeResult::Unchanged => {}
            }
        }

        if !changed {
            break;
        }
    }

    // Build fixed-variable map and reduced problem.
    let mut fixed_values: Vec<Option<f64>> = vec![None; n];
    let mut orig_to_reduced: Vec<Option<usize>> = vec![None; n];
    let mut reduced_to_orig: Vec<usize> = Vec::new();
    let mut reduced_vars: Vec<Variable> = Vec::new();

    for j in 0..n {
        if substituted[j] {
            continue;
        }
        if lb[j] > ub[j] + BOUND_TOL {
            return infeasible_output(problem, lb, ub, stats);
        }
        if lb[j].is_finite() && ub[j].is_finite() && (ub[j] - lb[j]).abs() <= 1e-9 {
            let mut val = f64::midpoint(lb[j], ub[j]);
            if matches!(problem.vars[j].var_type, VarType::Binary | VarType::Integer) {
                val = val.round();
            }
            fixed_values[j] = Some(val);
            new_obj_offset += work_obj[j] * val;
            stats.vars_fixed += 1;
        } else {
            let r_idx = reduced_vars.len();
            orig_to_reduced[j] = Some(r_idx);
            reduced_to_orig.push(j);
            let mut v = problem.vars[j].clone();
            v.lb = lb[j];
            v.ub = ub[j];
            v.obj = work_obj[j];
            reduced_vars.push(v);
        }
    }

    // Substitute fixed variables out of remaining active rows.
    let mut reduced_rows: Vec<ConstraintRow> = Vec::new();
    for i in 0..active_rows.len() {
        if !active_rows[i] {
            continue;
        }
        let mut shift = 0.0_f64;
        let mut r_cols = Vec::new();
        let mut r_vals = Vec::new();
        for (&orig_j, &a) in row_cols[i].iter().zip(row_vals[i].iter()) {
            if a == 0.0 {
                continue;
            }
            if let Some(fval) = fixed_values[orig_j] {
                shift += a * fval;
            } else if let Some(red_j) = orig_to_reduced[orig_j] {
                r_cols.push(ColIdx(red_j as u32));
                r_vals.push(a);
            }
        }
        let new_lhs = if row_lhs[i].is_finite() {
            row_lhs[i] - shift
        } else {
            row_lhs[i]
        };
        let new_rhs = if row_rhs[i].is_finite() {
            row_rhs[i] - shift
        } else {
            row_rhs[i]
        };

        if r_cols.is_empty() {
            if 0.0 < new_lhs - FEAS_TOL || 0.0 > new_rhs + FEAS_TOL {
                return infeasible_output(problem, lb, ub, stats);
            }
            stats.rows_removed += 1;
            continue;
        }

        let sense = match (new_lhs.is_finite(), new_rhs.is_finite()) {
            (true, true) if (new_rhs - new_lhs).abs() <= 1e-12 => RowSense::Eq,
            (false, true) => RowSense::Le,
            (true, false) => RowSense::Ge,
            (true, true) => {
                if i < problem.rows.len() {
                    problem.rows[i].sense
                } else {
                    RowSense::Le
                }
            }
            (false, false) => RowSense::Free,
        };
        if sense == RowSense::Free {
            stats.rows_removed += 1;
            continue;
        }

        let name = if i < problem.rows.len() {
            problem.rows[i].name.clone()
        } else {
            format!("gf2_{i}")
        };
        reduced_rows.push(ConstraintRow {
            name,
            sense,
            lhs: new_lhs,
            rhs: new_rhs,
            cols: r_cols,
            vals: r_vals,
        });
    }

    let map = PresolveMap {
        orig_num_vars: n,
        reduced_to_orig,
        fixed_values,
        substitutions,
    };

    let reduced = MipProblem::new(
        problem.name.clone(),
        problem.obj_name.clone(),
        problem.obj_sense,
        new_obj_offset,
        reduced_vars,
        reduced_rows,
    );

    if reduced.num_vars() == 0 {
        let orig_vals = map.unmap_solution(&[]);
        // Verify on the original unmodified problem.
        let feasible = problem.rows.iter().all(|row| {
            if row.sense == RowSense::Free {
                return true;
            }
            let act: f64 = row
                .cols
                .iter()
                .zip(row.vals.iter())
                .map(|(&c, &a)| a * orig_vals[c.as_usize()])
                .sum();
            act >= row.lhs - FEAS_TOL && act <= row.rhs + FEAS_TOL
        });
        if feasible {
            return PresolveOutput {
                status: PresolveStatus::Solved,
                reduced,
                map,
                stats,
                fixed_solution: Some(orig_vals),
                orig_lb: lb,
                orig_ub: ub,
                binary_conflicts: Vec::new(),
            };
        }
        return infeasible_output(problem, lb, ub, stats);
    }

    // Remap surviving unfixed binary probing conflicts to reduced variable indices.
    let mut binary_conflicts: Vec<(usize, bool, usize, bool)> = Vec::new();
    for (c0, v0, c1, v1) in orig_conflicts {
        if let (Some(r0), Some(r1)) = (orig_to_reduced[c0], orig_to_reduced[c1])
            && r0 != r1
        {
            let pair = if r0 < r1 {
                (r0, v0, r1, v1)
            } else {
                (r1, v1, r0, v0)
            };
            binary_conflicts.push(pair);
        }
    }
    binary_conflicts.sort_unstable();
    binary_conflicts.dedup();

    PresolveOutput {
        status: PresolveStatus::Reduced,
        reduced,
        map,
        stats,
        fixed_solution: None,
        orig_lb: lb,
        orig_ub: ub,
        binary_conflicts,
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_dual_locking(
    problem: &MipProblem,
    work_obj: &[f64],
    substituted: &[bool],
    active_rows: &[bool],
    row_lhs: &[f64],
    row_rhs: &[f64],
    row_cols: &[Vec<usize>],
    row_vals: &[Vec<f64>],
    lb: &mut [f64],
    ub: &mut [f64],
    debug_sol: Option<&DebugSolution>,
    stats: &mut PresolveStats,
) -> bool {
    let n = problem.num_vars();
    let mut down_locks = vec![0u32; n];
    let mut up_locks = vec![0u32; n];

    for i in 0..active_rows.len() {
        if !active_rows[i] {
            continue;
        }
        let has_lhs = row_lhs[i].is_finite();
        let has_rhs = row_rhs[i].is_finite();
        for (&j, &a) in row_cols[i].iter().zip(row_vals[i].iter()) {
            if a > 1e-12 {
                if has_rhs {
                    up_locks[j] += 1;
                }
                if has_lhs {
                    down_locks[j] += 1;
                }
            } else if a < -1e-12 {
                if has_rhs {
                    down_locks[j] += 1;
                }
                if has_lhs {
                    up_locks[j] += 1;
                }
            }
        }
    }

    let obj_sign = match problem.obj_sense {
        ObjSense::Minimize => 1.0,
        ObjSense::Maximize => -1.0,
    };

    let mut changed = false;
    for j in 0..n {
        if substituted[j] || (ub[j] - lb[j]).abs() <= BOUND_TOL {
            continue;
        }
        let c_min = obj_sign * work_obj[j];
        // Only apply when objective strictly pushes toward the unlocked bound (safe for all optimal x*).
        if down_locks[j] == 0 && c_min > 1e-9 && lb[j].is_finite() {
            if let Some(dbg) = debug_sol {
                dbg.check_var_bound(ColIdx(j as u32), lb[j], lb[j], "presolve_dual_lock_lb");
            }
            ub[j] = lb[j];
            stats.bounds_tightened += 1;
            changed = true;
        } else if up_locks[j] == 0 && c_min < -1e-9 && ub[j].is_finite() {
            if let Some(dbg) = debug_sol {
                dbg.check_var_bound(ColIdx(j as u32), ub[j], ub[j], "presolve_dual_lock_ub");
            }
            lb[j] = ub[j];
            stats.bounds_tightened += 1;
            changed = true;
        }
    }
    changed
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParallelRowResult {
    Unchanged,
    Changed,
    Infeasible,
}

/// Detects and merges parallel/duplicate rows with identical unfixed column support and
/// proportional coefficients, tightening `[lhs, rhs]` and catching immediate conflicts.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn merge_parallel_rows(
    active_rows: &mut [bool],
    row_lhs: &mut [f64],
    row_rhs: &mut [f64],
    row_cols: &[Vec<usize>],
    row_vals: &[Vec<f64>],
    lb: &[f64],
    ub: &[f64],
    stats: &mut PresolveStats,
) -> ParallelRowResult {
    // Key: sorted `(col, quantized_normalized_coeff)` -> `(rep_row_idx, rep_first_val, rep_shift, rep_pairs)`
    type RowKey = Vec<(usize, i64)>;
    type RowEntry = (usize, f64, f64, Vec<(usize, f64)>);
    let mut table: BTreeMap<RowKey, RowEntry> = BTreeMap::new();
    let mut changed = false;

    for i in 0..active_rows.len() {
        if !active_rows[i] {
            continue;
        }
        let mut pairs: Vec<(usize, f64)> = Vec::new();
        let mut shift = 0.0_f64;
        let mut too_wide = false;
        for (&j, &a) in row_cols[i].iter().zip(row_vals[i].iter()) {
            if a.abs() <= 1e-13 {
                continue;
            }
            if lb[j].is_finite() && ub[j].is_finite() && (ub[j] - lb[j]).abs() <= BOUND_TOL {
                shift += a * f64::midpoint(lb[j], ub[j]);
            } else {
                pairs.push((j, a));
                if pairs.len() > 48 {
                    too_wide = true;
                    break;
                }
            }
        }
        if too_wide || pairs.len() < 2 {
            continue;
        }
        pairs.sort_by_key(|&(c, _)| c);
        let first_a = pairs[0].1;
        if first_a.abs() <= 1e-12 {
            continue;
        }
        let key: RowKey = pairs
            .iter()
            .map(|&(c, a)| {
                let ratio = (a / first_a).clamp(-1e9, 1e9);
                (c, (ratio * 1e6).round() as i64)
            })
            .collect();

        if let Some(&(rep, rep_first, rep_shift, ref rep_pairs)) = table.get(&key) {
            if !active_rows[rep] || rep_pairs.len() != pairs.len() {
                continue;
            }
            let scale = first_a / rep_first;
            if scale.abs() <= 1e-12 || !scale.is_finite() {
                continue;
            }
            let exact = rep_pairs
                .iter()
                .zip(pairs.iter())
                .all(|(&(rc, ra), &(c, a))| {
                    rc == c && (a - scale * ra).abs() <= 1e-10 * (1.0 + a.abs())
                });
            if !exact {
                continue;
            }

            // Convert row `i`'s shifted bounds `[lhs_i - shift, rhs_i - shift]` into row `rep`'s unshifted space.
            let eff_l = if row_lhs[i].is_finite() {
                row_lhs[i] - shift
            } else {
                f64::NEG_INFINITY
            };
            let eff_r = if row_rhs[i].is_finite() {
                row_rhs[i] - shift
            } else {
                f64::INFINITY
            };
            let (mapped_l, mapped_r) = if scale > 0.0 {
                (
                    if eff_l.is_finite() {
                        eff_l / scale + rep_shift
                    } else {
                        f64::NEG_INFINITY
                    },
                    if eff_r.is_finite() {
                        eff_r / scale + rep_shift
                    } else {
                        f64::INFINITY
                    },
                )
            } else {
                (
                    if eff_r.is_finite() {
                        eff_r / scale + rep_shift
                    } else {
                        f64::NEG_INFINITY
                    },
                    if eff_l.is_finite() {
                        eff_l / scale + rep_shift
                    } else {
                        f64::INFINITY
                    },
                )
            };

            row_lhs[rep] = row_lhs[rep].max(mapped_l);
            row_rhs[rep] = row_rhs[rep].min(mapped_r);
            if row_lhs[rep] > row_rhs[rep] + FEAS_TOL {
                return ParallelRowResult::Infeasible;
            }
            active_rows[i] = false;
            stats.rows_removed += 1;
            changed = true;
        } else {
            table.insert(key, (i, first_a, shift, pairs));
        }
    }

    if changed {
        ParallelRowResult::Changed
    } else {
        ParallelRowResult::Unchanged
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SubResult {
    Unchanged,
    Changed,
    Infeasible,
}

/// Substitutes variables out of 2-unfixed-variable equality rows `a_1 x_1 + a_2 x_2 = b`
/// when integrality and numerical conditioning are preserved exactly.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn substitute_two_var_equalities(
    problem: &MipProblem,
    active_rows: &mut [bool],
    row_lhs: &mut [f64],
    row_rhs: &mut [f64],
    row_cols: &mut [Vec<usize>],
    row_vals: &mut [Vec<f64>],
    work_obj: &mut [f64],
    obj_offset: &mut f64,
    lb: &mut [f64],
    ub: &mut [f64],
    substituted: &mut [bool],
    substitutions: &mut Vec<LinearSub>,
    debug_sol: Option<&DebugSolution>,
    stats: &mut PresolveStats,
) -> SubResult {
    let n = problem.num_vars();
    let m = active_rows.len();

    // Fast-skip before allocating O(n) column incidence lists if no active equality row exists.
    let has_eq = (0..m).any(|i| {
        active_rows[i]
            && row_lhs[i].is_finite()
            && row_rhs[i].is_finite()
            && (row_rhs[i] - row_lhs[i]).abs() <= 1e-11
            && row_cols[i].len() >= 2
    });
    if !has_eq {
        return SubResult::Unchanged;
    }

    // Build column-to-row incidence lists for active rows.
    let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..m {
        if !active_rows[i] {
            continue;
        }
        for (&j, &a) in row_cols[i].iter().zip(row_vals[i].iter()) {
            if a.abs() > 1e-13 && !substituted[j] {
                col_rows[j].push(i);
            }
        }
    }

    let mut changed = false;
    for i in 0..m {
        if !active_rows[i]
            || !row_lhs[i].is_finite()
            || !row_rhs[i].is_finite()
            || (row_rhs[i] - row_lhs[i]).abs() > 1e-11
        {
            continue;
        }

        let mut unfixed: [(usize, f64); 2] = [(0, 0.0); 2];
        let mut unfixed_cnt = 0usize;
        let mut shift = 0.0_f64;
        let mut too_many = false;

        for (&j, &a) in row_cols[i].iter().zip(row_vals[i].iter()) {
            if a.abs() <= 1e-13 || substituted[j] {
                continue;
            }
            if lb[j].is_finite() && ub[j].is_finite() && (ub[j] - lb[j]).abs() <= BOUND_TOL {
                shift += a * f64::midpoint(lb[j], ub[j]);
            } else if unfixed_cnt < 2 {
                unfixed[unfixed_cnt] = (j, a);
                unfixed_cnt += 1;
            } else {
                too_many = true;
                break;
            }
        }

        if too_many || unfixed_cnt != 2 {
            continue;
        }

        let (v0, a0) = unfixed[0];
        let (v1, a1) = unfixed[1];
        if v0 == v1 || a0.abs() < 1e-6 || a1.abs() < 1e-6 {
            continue;
        }
        let b_eff = f64::midpoint(row_lhs[i], row_rhs[i]) - shift;

        let is_int0 = matches!(
            problem.vars[v0].var_type,
            VarType::Binary | VarType::Integer
        );
        let is_int1 = matches!(
            problem.vars[v1].var_type,
            VarType::Binary | VarType::Integer
        );

        // Decide which variable `elim` to substitute in terms of `target`: `x_elim = alpha * x_target + beta`.
        let candidates: [(usize, f64, usize, f64, bool, bool); 2] = if !is_int0 && is_int1 {
            [
                (v0, a0, v1, a1, is_int0, is_int1),
                (v1, a1, v0, a0, is_int1, is_int0),
            ]
        } else if is_int0 && !is_int1 {
            [
                (v1, a1, v0, a0, is_int1, is_int0),
                (v0, a0, v1, a1, is_int0, is_int1),
            ]
        } else if col_rows[v0].len() <= col_rows[v1].len() {
            [
                (v0, a0, v1, a1, is_int0, is_int1),
                (v1, a1, v0, a0, is_int1, is_int0),
            ]
        } else {
            [
                (v1, a1, v0, a0, is_int1, is_int0),
                (v0, a0, v1, a1, is_int0, is_int1),
            ]
        };

        let mut chosen: Option<(usize, usize, f64, f64)> = None;
        for (elim, a_e, target, a_t, elim_int, target_int) in candidates {
            if col_rows[elim].len() > 32 {
                continue;
            }
            let raw_alpha = -a_t / a_e;
            let raw_beta = b_eff / a_e;
            if !raw_alpha.is_finite()
                || !raw_beta.is_finite()
                || raw_alpha.abs() < 1e-4
                || raw_alpha.abs() > 1e4
                || raw_beta.abs() > 1e12
            {
                continue;
            }
            if elim_int {
                // Only eliminate an integer/binary var if target is also integer/binary and
                // `alpha`, `beta` are exact integers (so integrality of `elim` is implied by `target`).
                if !target_int {
                    continue;
                }
                let ra = raw_alpha.round();
                let rb = raw_beta.round();
                if (raw_alpha - ra).abs() > 1e-9 || (raw_beta - rb).abs() > 1e-9 {
                    continue;
                }
                chosen = Some((elim, target, ra, rb));
                break;
            }
            chosen = Some((elim, target, raw_alpha, raw_beta));
            break;
        }

        let Some((elim, target, alpha, beta)) = chosen else {
            continue;
        };

        // Transfer `lb[elim] <= alpha * x_target + beta <= ub[elim]` onto `target`.
        let (mut new_l, mut new_u) = (lb[target], ub[target]);
        if alpha > 0.0 {
            if lb[elim].is_finite() {
                new_l = new_l.max((lb[elim] - beta) / alpha);
            }
            if ub[elim].is_finite() {
                new_u = new_u.min((ub[elim] - beta) / alpha);
            }
        } else {
            if ub[elim].is_finite() {
                new_l = new_l.max((ub[elim] - beta) / alpha);
            }
            if lb[elim].is_finite() {
                new_u = new_u.min((lb[elim] - beta) / alpha);
            }
        }
        if matches!(
            problem.vars[target].var_type,
            VarType::Binary | VarType::Integer
        ) {
            if new_l.is_finite() && new_l > lb[target] + BOUND_TOL {
                new_l = (new_l - INT_ROUND_TOL).ceil();
            }
            if new_u.is_finite() && new_u < ub[target] - BOUND_TOL {
                new_u = (new_u + INT_ROUND_TOL).floor();
            }
        }
        if new_l > new_u + BOUND_TOL {
            return SubResult::Infeasible;
        }
        if new_l > lb[target] + BOUND_TOL || new_u < ub[target] - BOUND_TOL {
            if let Some(dbg) = debug_sol {
                dbg.check_var_bound(ColIdx(target as u32), new_l, new_u, "presolve_two_var_sub");
            }
            lb[target] = new_l;
            ub[target] = new_u;
            stats.bounds_tightened += 1;
        }

        // Update objective: `obj_elim * (alpha * x_target + beta)`.
        *obj_offset += work_obj[elim] * beta;
        work_obj[target] += work_obj[elim] * alpha;
        work_obj[elim] = 0.0;

        // Deactivate equality row `i` and mark `elim` substituted.
        active_rows[i] = false;
        substituted[elim] = true;
        substitutions.push(LinearSub {
            elim_orig: elim,
            offset: beta,
            terms: vec![(target, alpha)],
        });
        stats.rows_removed += 1;
        stats.vars_substituted += 1;

        // Replace `elim` with `alpha * target + beta` in every other active row containing `elim`.
        let touched_rows = std::mem::take(&mut col_rows[elim]);
        for r in touched_rows {
            if !active_rows[r] {
                continue;
            }
            let Some(pos_e) = row_cols[r].iter().position(|&c| c == elim) else {
                continue;
            };
            let coeff_e = row_vals[r][pos_e];
            row_cols[r].swap_remove(pos_e);
            row_vals[r].swap_remove(pos_e);

            if row_lhs[r].is_finite() {
                row_lhs[r] -= coeff_e * beta;
            }
            if row_rhs[r].is_finite() {
                row_rhs[r] -= coeff_e * beta;
            }

            let add_t = coeff_e * alpha;
            if let Some(pos_t) = row_cols[r].iter().position(|&c| c == target) {
                let merged = row_vals[r][pos_t] + add_t;
                if merged.abs() <= 1e-13 {
                    row_cols[r].swap_remove(pos_t);
                    row_vals[r].swap_remove(pos_t);
                } else {
                    row_vals[r][pos_t] = merged;
                }
            } else if add_t.abs() > 1e-13 {
                row_cols[r].push(target);
                row_vals[r].push(add_t);
                col_rows[target].push(r);
            }
        }

        changed = true;
    }

    if changed {
        SubResult::Changed
    } else {
        SubResult::Unchanged
    }
}

/// Folds singleton continuous (or exact-integer) slack columns in equality rows into row bounds.
///
/// For an equality row `a_j x_j + sum_{k != j} a_k x_k = b` where `x_j` appears in no other
/// active row, eliminating `x_j` adds zero fill-in, updates objective terms linearly, converts the
/// equality row into the exact inequality/ranged row `b - a_j u_j <= sum a_k x_k <= b - a_j l_j`
/// (or deletes the row if `x_j` is free), and unlocks inequality cutting planes & tightening.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn eliminate_singleton_eq_cols(
    problem: &MipProblem,
    active_rows: &mut [bool],
    row_lhs: &mut [f64],
    row_rhs: &mut [f64],
    row_cols: &mut [Vec<usize>],
    row_vals: &mut [Vec<f64>],
    work_obj: &mut [f64],
    obj_offset: &mut f64,
    lb: &[f64],
    ub: &[f64],
    substituted: &mut [bool],
    substitutions: &mut Vec<LinearSub>,
    debug_sol: Option<&DebugSolution>,
    budget: Budget,
    stats: &mut PresolveStats,
) -> bool {
    let n = problem.num_vars();
    let m = active_rows.len();

    // Fast-skip if there are no active equality rows of length >= 2.
    let has_eq = (0..m).any(|i| {
        active_rows[i]
            && row_lhs[i].is_finite()
            && row_rhs[i].is_finite()
            && (row_rhs[i] - row_lhs[i]).abs() <= 1e-11
            && row_cols[i].len() >= 2
    });
    if !has_eq {
        return false;
    }

    // Count active-row degree for each column (saturating at 2 since we only need degree == 1).
    let mut col_deg = vec![0u8; n];
    for i in 0..m {
        if !active_rows[i] {
            continue;
        }
        for (&j, &a) in row_cols[i].iter().zip(row_vals[i].iter()) {
            if a.abs() > 1e-13 && !substituted[j] {
                col_deg[j] = col_deg[j].saturating_add(1).min(2);
            }
        }
    }

    let mut changed = false;
    for i in 0..m {
        if i.is_multiple_of(2048) && budget.is_time_exceeded() {
            break;
        }
        if !active_rows[i]
            || !row_lhs[i].is_finite()
            || !row_rhs[i].is_finite()
            || (row_rhs[i] - row_lhs[i]).abs() > 1e-11
            || row_cols[i].len() < 2
        {
            continue;
        }

        let rhs_b = f64::midpoint(row_lhs[i], row_rhs[i]);
        let mut row_max_abs = 0.0_f64;
        let mut row_min_abs = f64::INFINITY;
        let mut row_has_non_int = false;
        for (&j, &a) in row_cols[i].iter().zip(row_vals[i].iter()) {
            if !substituted[j] {
                let abs_a = a.abs();
                row_max_abs = row_max_abs.max(abs_a);
                if abs_a > 1e-13 {
                    row_min_abs = row_min_abs.min(abs_a);
                    if !matches!(problem.vars[j].var_type, VarType::Binary | VarType::Integer) {
                        row_has_non_int = true;
                    }
                }
            }
        }
        if row_max_abs <= 1e-12 {
            continue;
        }

        // Find the best numerically well-conditioned singleton column in row `i`.
        // Prefer free continuous > bounded continuous > exact-integral integer.
        let mut best_pos: Option<(u8, f64, usize)> = None;
        let mut failed_int_abs: BTreeSet<u64> = BTreeSet::new();
        for (pos, (&j, &a_j)) in row_cols[i].iter().zip(row_vals[i].iter()).enumerate() {
            if substituted[j] || col_deg[j] != 1 {
                continue;
            }
            if lb[j].is_finite() && ub[j].is_finite() && (ub[j] - lb[j]).abs() <= BOUND_TOL {
                continue;
            }
            let abs_j = a_j.abs();
            if abs_j < 1e-6 || abs_j < 1e-6 * row_max_abs {
                continue;
            }
            let obj_scale = work_obj[j] / a_j;
            if !obj_scale.is_finite() || obj_scale.abs() > 1e6 {
                continue;
            }
            let is_cont = problem.vars[j].var_type == VarType::Continuous;
            let is_free = !lb[j].is_finite() && !ub[j].is_finite();
            let priority = if is_cont && is_free {
                0
            } else if is_cont {
                1
            } else {
                2
            };
            let better = match best_pos {
                None => true,
                Some((bp, ba, _)) => priority < bp || (priority == bp && abs_j > ba),
            };
            // Check rank before scanning the row for implied integrality. Equal
            // coefficients keep the first valid pivot, so a cardinality row
            // needs just one full integrality scan.
            if !better {
                continue;
            }
            if !is_cont {
                // Only fold an integer singleton if integrality is strictly implied by the other terms.
                if row_has_non_int {
                    continue;
                }
                let abs_bits = abs_j.to_bits();
                if failed_int_abs.contains(&abs_bits) {
                    continue;
                }
                if row_min_abs < abs_j {
                    let min_ratio = row_min_abs / abs_j;
                    if (min_ratio - min_ratio.round()).abs() > 1e-9 {
                        failed_int_abs.insert(abs_bits);
                        continue;
                    }
                }
                let b_div = rhs_b / a_j;
                if (b_div - b_div.round()).abs() > 1e-9 {
                    failed_int_abs.insert(abs_bits);
                    continue;
                }
                let mut exact_int = true;
                for (p2, (&k, &a_k)) in row_cols[i].iter().zip(row_vals[i].iter()).enumerate() {
                    if p2 == pos || a_k.abs() <= 1e-13 || substituted[k] {
                        continue;
                    }
                    let k_is_int =
                        matches!(problem.vars[k].var_type, VarType::Binary | VarType::Integer);
                    let ratio = a_k / a_j;
                    if !k_is_int || (ratio - ratio.round()).abs() > 1e-9 {
                        exact_int = false;
                        break;
                    }
                }
                if !exact_int {
                    failed_int_abs.insert(abs_bits);
                    continue;
                }
            }
            best_pos = Some((priority, abs_j, pos));
        }

        let Some((_, _, piv_pos)) = best_pos else {
            continue;
        };

        let elim = row_cols[i][piv_pos];
        let a_j = row_vals[i][piv_pos];

        // Compute new row bounds for `sum_{k != elim} a_k x_k = rhs_b - a_j x_elim`.
        let (new_lhs, new_rhs) = if a_j > 0.0 {
            (
                if ub[elim].is_finite() {
                    rhs_b - a_j * ub[elim]
                } else {
                    f64::NEG_INFINITY
                },
                if lb[elim].is_finite() {
                    rhs_b - a_j * lb[elim]
                } else {
                    f64::INFINITY
                },
            )
        } else {
            (
                if lb[elim].is_finite() {
                    rhs_b - a_j * lb[elim]
                } else {
                    f64::NEG_INFINITY
                },
                if ub[elim].is_finite() {
                    rhs_b - a_j * ub[elim]
                } else {
                    f64::INFINITY
                },
            )
        };
        if (new_lhs.is_finite() && new_lhs.abs() > MAX_FINITE_BOUND)
            || (new_rhs.is_finite() && new_rhs.abs() > MAX_FINITE_BOUND)
        {
            continue;
        }

        // Remove `elim` from row `i` and collect postsolve terms.
        row_cols[i].swap_remove(piv_pos);
        row_vals[i].swap_remove(piv_pos);

        let obj_scale = work_obj[elim] / a_j;
        if obj_scale != 0.0 {
            *obj_offset += obj_scale * rhs_b;
        }
        let mut sub_terms: Vec<(usize, f64)> = Vec::with_capacity(row_cols[i].len());
        for (&k, &a_k) in row_cols[i].iter().zip(row_vals[i].iter()) {
            if a_k.abs() <= 1e-13 || substituted[k] {
                continue;
            }
            if obj_scale != 0.0 {
                work_obj[k] -= obj_scale * a_k;
            }
            sub_terms.push((k, -a_k / a_j));
        }
        work_obj[elim] = 0.0;
        substituted[elim] = true;
        substitutions.push(LinearSub {
            elim_orig: elim,
            offset: rhs_b / a_j,
            terms: sub_terms,
        });
        stats.vars_substituted += 1;

        row_lhs[i] = new_lhs;
        row_rhs[i] = new_rhs;
        if !new_lhs.is_finite() && !new_rhs.is_finite() {
            active_rows[i] = false;
            stats.rows_removed += 1;
        } else if let Some(dbg) = debug_sol {
            let c_idxs: Vec<ColIdx> = row_cols[i].iter().map(|&c| ColIdx(c as u32)).collect();
            if new_rhs.is_finite() {
                dbg.check_le_cut(&c_idxs, &row_vals[i], new_rhs, "presolve_singleton_col_le");
            }
            if new_lhs.is_finite() {
                let neg_v: Vec<f64> = row_vals[i].iter().map(|&v| -v).collect();
                dbg.check_le_cut(&c_idxs, &neg_v, -new_lhs, "presolve_singleton_col_ge");
            }
        }
        changed = true;
    }

    changed
}

/// Aggregates implied-free continuous columns in small equality rows with bounded fill-in
/// (Achterberg 2020 §3.4). Eliminates both the equality row and the continuous column.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn substitute_implied_free_cols(
    problem: &MipProblem,
    active_rows: &mut [bool],
    row_lhs: &mut [f64],
    row_rhs: &mut [f64],
    row_cols: &mut [Vec<usize>],
    row_vals: &mut [Vec<f64>],
    work_obj: &mut [f64],
    obj_offset: &mut f64,
    lb: &[f64],
    ub: &[f64],
    substituted: &mut [bool],
    substitutions: &mut Vec<LinearSub>,
    debug_sol: Option<&DebugSolution>,
    budget: Budget,
    stats: &mut PresolveStats,
) -> bool {
    const MAX_AGG_ROW_LEN: usize = 10;
    const MAX_AGG_COL_DEG: usize = 6;

    let n = problem.num_vars();
    let m = active_rows.len();

    // Fast-skip before allocating O(n) column incidence lists if no small equality row contains
    // an unfixed continuous variable (avoids 364k Vec allocations on pure-binary / wide models).
    let has_candidate_row = (0..m).any(|i| {
        active_rows[i]
            && row_lhs[i].is_finite()
            && row_rhs[i].is_finite()
            && (row_rhs[i] - row_lhs[i]).abs() <= 1e-11
            && (2..=MAX_AGG_ROW_LEN).contains(&row_cols[i].len())
            && row_cols[i].iter().any(|&j| {
                !substituted[j]
                    && problem.vars[j].var_type == VarType::Continuous
                    && !(lb[j].is_finite()
                        && ub[j].is_finite()
                        && (ub[j] - lb[j]).abs() <= BOUND_TOL)
            })
    });
    if !has_candidate_row {
        return false;
    }

    // Build column-to-row incidence lists for active rows.
    let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..m {
        if !active_rows[i] {
            continue;
        }
        for (&j, &a) in row_cols[i].iter().zip(row_vals[i].iter()) {
            if a.abs() > 1e-13 && !substituted[j] {
                col_rows[j].push(i);
            }
        }
    }

    let mut changed = false;
    for i in 0..m {
        if i.is_multiple_of(2048) && budget.is_time_exceeded() {
            break;
        }
        if !active_rows[i]
            || !row_lhs[i].is_finite()
            || !row_rhs[i].is_finite()
            || (row_rhs[i] - row_lhs[i]).abs() > 1e-11
            || row_cols[i].len() < 2
            || row_cols[i].len() > MAX_AGG_ROW_LEN
        {
            continue;
        }

        let rhs_b = f64::midpoint(row_lhs[i], row_rhs[i]);
        let row_len = row_cols[i].len();
        let mut row_max_abs = 0.0_f64;
        let mut any_sub = false;
        for (&j, &a) in row_cols[i].iter().zip(row_vals[i].iter()) {
            if substituted[j] {
                any_sub = true;
                break;
            }
            row_max_abs = row_max_abs.max(a.abs());
        }
        if any_sub || row_max_abs <= 1e-12 {
            continue;
        }

        let act = compute_row_activity(&row_cols[i], &row_vals[i], lb, ub);

        // Pick best implied-free continuous candidate in row `i` with smallest Markowitz fill-in.
        let mut best_cand: Option<(usize, f64, usize)> = None; // (fill_est, |a_j|, pos)
        for (pos, (&j, &a_j)) in row_cols[i].iter().zip(row_vals[i].iter()).enumerate() {
            if problem.vars[j].var_type != VarType::Continuous || substituted[j] {
                continue;
            }
            if lb[j].is_finite() && ub[j].is_finite() && (ub[j] - lb[j]).abs() <= BOUND_TOL {
                continue;
            }
            if a_j.abs() < 1e-6 || a_j.abs() < 1e-4 * row_max_abs {
                continue;
            }
            if (work_obj[j] / a_j).abs() > 1e6 {
                continue;
            }

            // Stop as soon as the column is too dense. A shared column may be
            // revisited from every equality, and rows can become inactive mid-pass.
            let col_deg = col_rows[j]
                .iter()
                .filter(|&&r| active_rows[r])
                .take(MAX_AGG_COL_DEG + 1)
                .count();
            if !(2..=MAX_AGG_COL_DEG).contains(&col_deg) {
                continue;
            }
            let fill_est = (row_len - 1) * (col_deg - 1);
            if fill_est > row_len + col_deg + 4 {
                continue;
            }

            // Verify `j` is implied free by equality row `i`: `imp_lb >= lb[j]` and `imp_ub <= ub[j]`.
            let min_wo = act.min_without(a_j, lb[j], ub[j]);
            let max_wo = act.max_without(a_j, lb[j], ub[j]);
            let (imp_lb, imp_ub) = if a_j > 0.0 {
                (
                    max_wo.map_or(f64::NEG_INFINITY, |mx| (rhs_b - mx) / a_j),
                    min_wo.map_or(f64::INFINITY, |mn| (rhs_b - mn) / a_j),
                )
            } else {
                (
                    min_wo.map_or(f64::NEG_INFINITY, |mn| (rhs_b - mn) / a_j),
                    max_wo.map_or(f64::INFINITY, |mx| (rhs_b - mx) / a_j),
                )
            };
            let lb_ok = !lb[j].is_finite() || (imp_lb.is_finite() && imp_lb >= lb[j] - 1e-9);
            let ub_ok = !ub[j].is_finite() || (imp_ub.is_finite() && imp_ub <= ub[j] + 1e-9);
            if !lb_ok || !ub_ok {
                continue;
            }

            // Verify substitution multipliers in all other active rows containing `j` are well-conditioned.
            let mut cond_ok = true;
            for &r2 in &col_rows[j] {
                if r2 == i || !active_rows[r2] {
                    continue;
                }
                if let Some(p2) = row_cols[r2].iter().position(|&c| c == j) {
                    let mult = row_vals[r2][p2] / a_j;
                    if !mult.is_finite() || mult.abs() > 1e4 {
                        cond_ok = false;
                        break;
                    }
                }
            }
            if !cond_ok {
                continue;
            }

            let better = match best_cand {
                None => true,
                Some((bf, ba, _)) => fill_est < bf || (fill_est == bf && a_j.abs() > ba),
            };
            if better {
                best_cand = Some((fill_est, a_j.abs(), pos));
            }
        }

        let Some((_, _, piv_pos)) = best_cand else {
            continue;
        };

        let elim = row_cols[i][piv_pos];
        let a_j = row_vals[i][piv_pos];
        let const_offset = rhs_b / a_j;

        // Collect substitution expression `x_elim = const_offset + sum (w_k * x_k)`.
        let mut sub_terms: Vec<(usize, f64)> = Vec::with_capacity(row_len - 1);
        for (p, (&k, &a_k)) in row_cols[i].iter().zip(row_vals[i].iter()).enumerate() {
            if p != piv_pos && a_k.abs() > 1e-13 {
                sub_terms.push((k, -a_k / a_j));
            }
        }

        // Update objective.
        let obj_e = work_obj[elim];
        if obj_e != 0.0 {
            *obj_offset += obj_e * const_offset;
            for &(k, w_k) in &sub_terms {
                work_obj[k] += obj_e * w_k;
            }
            work_obj[elim] = 0.0;
        }

        // Deactivate equality row `i` and record substitution.
        active_rows[i] = false;
        substituted[elim] = true;
        stats.rows_removed += 1;
        stats.vars_substituted += 1;

        // Substitute `x_elim` out of every other active row containing `elim`.
        let touched_rows = std::mem::take(&mut col_rows[elim]);
        for r2 in touched_rows {
            if r2 == i || !active_rows[r2] {
                continue;
            }
            let Some(pos_e) = row_cols[r2].iter().position(|&c| c == elim) else {
                continue;
            };
            let coeff_e = row_vals[r2][pos_e];
            row_cols[r2].swap_remove(pos_e);
            row_vals[r2].swap_remove(pos_e);

            if row_lhs[r2].is_finite() {
                row_lhs[r2] -= coeff_e * const_offset;
            }
            if row_rhs[r2].is_finite() {
                row_rhs[r2] -= coeff_e * const_offset;
            }

            for &(k, w_k) in &sub_terms {
                let add_k = coeff_e * w_k;
                if add_k.abs() <= 1e-13 {
                    continue;
                }
                if let Some(pos_k) = row_cols[r2].iter().position(|&c| c == k) {
                    let merged = row_vals[r2][pos_k] + add_k;
                    if merged.abs() <= 1e-13 {
                        row_cols[r2].swap_remove(pos_k);
                        row_vals[r2].swap_remove(pos_k);
                    } else {
                        row_vals[r2][pos_k] = merged;
                    }
                } else {
                    row_cols[r2].push(k);
                    row_vals[r2].push(add_k);
                    col_rows[k].push(r2);
                }
            }

            if let Some(dbg) = debug_sol {
                let c_idxs: Vec<ColIdx> = row_cols[r2].iter().map(|&c| ColIdx(c as u32)).collect();
                if row_rhs[r2].is_finite() {
                    dbg.check_le_cut(
                        &c_idxs,
                        &row_vals[r2],
                        row_rhs[r2],
                        "presolve_implied_free_le",
                    );
                }
                if row_lhs[r2].is_finite() {
                    let neg_v: Vec<f64> = row_vals[r2].iter().map(|&v| -v).collect();
                    dbg.check_le_cut(&c_idxs, &neg_v, -row_lhs[r2], "presolve_implied_free_ge");
                }
            }
        }

        substitutions.push(LinearSub {
            elim_orig: elim,
            offset: const_offset,
            terms: sub_terms,
        });
        changed = true;
    }

    changed
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Gf2Result {
    Unchanged,
    Changed,
    Infeasible,
}

/// Unbounded GF(2) XOR/Parity presolve over pure-integer equality rows `sum a_j x_j = b`.
///
/// Variables with even integer coefficients drop out identically mod 2, leaving an exact
/// linear system over GF(2). Gauss-Jordan RREF discovers:
/// - Weight-0 odd rows (`0 = 1 mod 2`) -> global infeasibility.
/// - Weight-1 rows (`x_j = p mod 2`) -> exact binary variable fixing or integer bound parity tightening.
/// - Weight-2 binary rows (`x_i ^ x_j = p`) -> exact 2-variable equalities (`x_i = x_j` or `x_i + x_j = 1`)
///   subsequently eliminated by `substitute_two_var_equalities`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_gf2_parity_presolve(
    problem: &MipProblem,
    active_rows: &mut Vec<bool>,
    row_lhs: &mut Vec<f64>,
    row_rhs: &mut Vec<f64>,
    row_cols: &mut Vec<Vec<usize>>,
    row_vals: &mut Vec<Vec<f64>>,
    substituted: &[bool],
    lb: &mut [f64],
    ub: &mut [f64],
    debug_sol: Option<&DebugSolution>,
    stats: &mut PresolveStats,
) -> Gf2Result {
    const MAX_GF2_COLS: usize = 4_096;
    const MAX_GF2_ROWS: usize = 4_096;
    const MAX_NEW_EQ_ROWS: usize = 256;

    let n = problem.num_vars();
    let cur_m = active_rows.len();
    if n == 0 || cur_m == 0 {
        return Gf2Result::Unchanged;
    }

    // Step 1: Extract all exact pure-integer equality rows and collect odd-coeff columns.
    let mut parsed_rows: Vec<(Vec<usize>, bool)> = Vec::new();
    let mut col_to_gf2: Vec<Option<usize>> = vec![None; n];
    let mut gf2_to_col: Vec<usize> = Vec::new();

    for i in 0..cur_m {
        if !active_rows[i] {
            continue;
        }
        if !row_lhs[i].is_finite()
            || !row_rhs[i].is_finite()
            || (row_rhs[i] - row_lhs[i]).abs() > 1e-9
        {
            continue;
        }
        let b = row_rhs[i];
        if b.abs() > 1e12 || (b - b.round()).abs() > 1e-9 {
            continue;
        }
        let mut rhs_odd = ((b.round() as i64) & 1) != 0;
        let mut odd_cols: Vec<usize> = Vec::new();
        let mut valid = true;

        for (&j, &a) in row_cols[i].iter().zip(row_vals[i].iter()) {
            if a.abs() <= 1e-12 {
                continue;
            }
            if substituted[j] || a.abs() > 1e12 || (a - a.round()).abs() > 1e-9 {
                valid = false;
                break;
            }
            let is_fixed = lb[j].is_finite() && ub[j].is_finite() && (ub[j] - lb[j]).abs() <= 1e-9;
            let is_int_var = matches!(problem.vars[j].var_type, VarType::Binary | VarType::Integer);
            if !is_int_var && !is_fixed {
                valid = false;
                break;
            }
            let ai = a.round() as i64;
            if (ai & 1) == 0 {
                // Even integer coefficient on an integer variable vanishes mod 2.
                if !is_int_var {
                    let fv = f64::midpoint(lb[j], ub[j]);
                    if (fv - fv.round()).abs() > 1e-9 {
                        valid = false;
                        break;
                    }
                }
                continue;
            }
            if is_fixed {
                let fv = f64::midpoint(lb[j], ub[j]);
                if fv.abs() > 1e12 || (fv - fv.round()).abs() > 1e-9 {
                    valid = false;
                    break;
                }
                if ((fv.round() as i64) & 1) != 0 {
                    rhs_odd = !rhs_odd;
                }
                continue;
            }
            odd_cols.push(j);
        }

        if !valid {
            continue;
        }
        if odd_cols.is_empty() {
            if rhs_odd {
                return Gf2Result::Infeasible;
            }
            continue;
        }

        // Deduplicate odd columns mod 2 (in case any duplicate entries exist).
        odd_cols.sort_unstable();
        let mut dedup_odd: Vec<usize> = Vec::with_capacity(odd_cols.len());
        let mut k = 0usize;
        while k < odd_cols.len() {
            let mut cnt = 1usize;
            while k + cnt < odd_cols.len() && odd_cols[k + cnt] == odd_cols[k] {
                cnt += 1;
            }
            if (cnt & 1) == 1 {
                dedup_odd.push(odd_cols[k]);
            }
            k += cnt;
        }
        if dedup_odd.is_empty() {
            if rhs_odd {
                return Gf2Result::Infeasible;
            }
            continue;
        }

        for &c in &dedup_odd {
            if col_to_gf2[c].is_none() {
                if gf2_to_col.len() >= MAX_GF2_COLS {
                    return Gf2Result::Unchanged;
                }
                col_to_gf2[c] = Some(gf2_to_col.len());
                gf2_to_col.push(c);
            }
        }
        parsed_rows.push((dedup_odd, rhs_odd));
        if parsed_rows.len() >= MAX_GF2_ROWS {
            break;
        }
    }

    if parsed_rows.len() < 2 || gf2_to_col.is_empty() {
        return Gf2Result::Unchanged;
    }

    // Step 2: Pack rows into a GF(2) bit-matrix and run exact Gauss-Jordan RREF.
    let num_rows = parsed_rows.len();
    let num_cols = gf2_to_col.len();
    let words = num_cols.div_ceil(64);
    let mut mat: Vec<Vec<u64>> = vec![vec![0u64; words]; num_rows];
    let mut rhs_bits: Vec<bool> = Vec::with_capacity(num_rows);

    for (r, (cols, rhs_odd)) in parsed_rows.iter().enumerate() {
        for &c in cols {
            if let Some(gc) = col_to_gf2[c] {
                mat[r][gc >> 6] ^= 1u64 << (gc & 63);
            }
        }
        rhs_bits.push(*rhs_odd);
    }

    let mut pivot_row = 0usize;
    for col in 0..num_cols {
        if pivot_row >= num_rows {
            break;
        }
        let w = col >> 6;
        let mask = 1u64 << (col & 63);
        let Some(found) = (pivot_row..num_rows).find(|&r| (mat[r][w] & mask) != 0) else {
            continue;
        };
        if found != pivot_row {
            mat.swap(found, pivot_row);
            rhs_bits.swap(found, pivot_row);
        }
        let piv_rhs = rhs_bits[pivot_row];
        let piv_vec = mat[pivot_row].clone();
        for r in 0..num_rows {
            if r != pivot_row && (mat[r][w] & mask) != 0 {
                for (dst, &src) in mat[r].iter_mut().zip(piv_vec.iter()) {
                    *dst ^= src;
                }
                rhs_bits[r] ^= piv_rhs;
            }
        }
        pivot_row += 1;
    }

    // Step 3: Extract contradictions, weight-1 fixings, and weight-2 binary equalities.
    let mut changed = false;
    let mut added_eqs = 0usize;

    for r in 0..num_rows {
        let mut set_bits: [usize; 3] = [0; 3];
        let mut cnt = 0usize;
        for (w_idx, &word) in mat[r].iter().enumerate() {
            let mut rem = word;
            while rem != 0 {
                let tz = rem.trailing_zeros() as usize;
                if cnt < 3 {
                    set_bits[cnt] = (w_idx << 6) + tz;
                }
                cnt += 1;
                rem &= rem - 1;
                if cnt > 2 {
                    break;
                }
            }
            if cnt > 2 {
                break;
            }
        }

        if cnt == 0 {
            if rhs_bits[r] {
                return Gf2Result::Infeasible;
            }
            continue;
        }

        if cnt == 1 {
            let c = gf2_to_col[set_bits[0]];
            let need_odd = rhs_bits[r];
            let is_bin = problem.vars[c].var_type == VarType::Binary
                && lb[c] >= -1e-9
                && ub[c] <= 1.0 + 1e-9;
            if is_bin {
                let val = if need_odd { 1.0 } else { 0.0 };
                let nl = lb[c].max(val);
                let nu = ub[c].min(val);
                if nl > nu + BOUND_TOL {
                    return Gf2Result::Infeasible;
                }
                if nl > lb[c] + 1e-7 || nu < ub[c] - 1e-7 {
                    if let Some(dbg) = debug_sol {
                        dbg.check_var_bound(ColIdx(c as u32), nl, nu, "presolve_gf2_fix");
                    }
                    lb[c] = nl;
                    ub[c] = nu;
                    stats.bounds_tightened += 1;
                    changed = true;
                }
            } else {
                let mut nl = lb[c];
                let mut nu = ub[c];
                if nl.is_finite() && (((nl.round() as i64) & 1) != 0) != need_odd {
                    nl += 1.0;
                }
                if nu.is_finite() && (((nu.round() as i64) & 1) != 0) != need_odd {
                    nu -= 1.0;
                }
                if nl > nu + BOUND_TOL {
                    return Gf2Result::Infeasible;
                }
                if nl > lb[c] + 1e-7 || nu < ub[c] - 1e-7 {
                    if let Some(dbg) = debug_sol {
                        dbg.check_var_bound(ColIdx(c as u32), nl, nu, "presolve_gf2_parity_bound");
                    }
                    lb[c] = nl;
                    ub[c] = nu;
                    stats.bounds_tightened += 1;
                    changed = true;
                }
            }
            continue;
        }

        if cnt == 2 && added_eqs < MAX_NEW_EQ_ROWS {
            let c0 = gf2_to_col[set_bits[0]];
            let c1 = gf2_to_col[set_bits[1]];
            let both_bin = problem.vars[c0].var_type == VarType::Binary
                && problem.vars[c1].var_type == VarType::Binary
                && lb[c0] >= -1e-9
                && ub[c0] <= 1.0 + 1e-9
                && lb[c1] >= -1e-9
                && ub[c1] <= 1.0 + 1e-9
                && (ub[c0] - lb[c0]) > 0.5
                && (ub[c1] - lb[c1]) > 0.5;
            if !both_bin {
                continue;
            }
            let (v1, rhs) = if rhs_bits[r] {
                // x_c0 ^ x_c1 = 1  <=>  x_c0 + x_c1 = 1
                (1.0, 1.0)
            } else {
                // x_c0 ^ x_c1 = 0  <=>  x_c0 - x_c1 = 0
                (-1.0, 0.0)
            };
            if let Some(dbg) = debug_sol {
                dbg.check_le_cut(
                    &[ColIdx(c0 as u32), ColIdx(c1 as u32)],
                    &[1.0, v1],
                    rhs,
                    "presolve_gf2_eq_le",
                );
                dbg.check_le_cut(
                    &[ColIdx(c0 as u32), ColIdx(c1 as u32)],
                    &[-1.0, -v1],
                    -rhs,
                    "presolve_gf2_eq_ge",
                );
            }
            active_rows.push(true);
            row_lhs.push(rhs);
            row_rhs.push(rhs);
            row_cols.push(vec![c0, c1]);
            row_vals.push(vec![1.0, v1]);
            added_eqs += 1;
            changed = true;
        }
    }

    if changed {
        Gf2Result::Changed
    } else {
        Gf2Result::Unchanged
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProbeResult {
    Unchanged,
    Changed,
    Infeasible,
}

/// Budgeted deterministic root binary probing using dirty-queue FBBT with an undo log.
///
/// Tentatively fixes high-degree binary variables to `0` and `1`:
/// - Both infeasible -> global infeasibility.
/// - One side infeasible -> fixes variable globally and commits implied bounds.
/// - Both feasible -> tightens any variable bound implied by BOTH branches.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_binary_probing(
    problem: &MipProblem,
    active_rows: &[bool],
    row_lhs: &[f64],
    row_rhs: &[f64],
    row_cols: &[Vec<usize>],
    row_vals: &[Vec<f64>],
    substituted: &[bool],
    lb: &mut [f64],
    ub: &mut [f64],
    orig_conflicts: &mut Vec<(usize, bool, usize, bool)>,
    debug_sol: Option<&DebugSolution>,
    budget: Budget,
    stats: &mut PresolveStats,
) -> ProbeResult {
    const MAX_PROBE_ROW_LEN: usize = 256;
    const MAX_PROBE_NONZEROS: usize = 1_500_000;

    let n = problem.num_vars();
    let m = active_rows.len();
    if n == 0 || m == 0 {
        return ProbeResult::Unchanged;
    }

    // Build column-to-row incidence lists for sparse active rows (skipping ultra-wide rows).
    let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..m {
        if !active_rows[i] || row_cols[i].len() > MAX_PROBE_ROW_LEN {
            continue;
        }
        for (&j, &a) in row_cols[i].iter().zip(row_vals[i].iter()) {
            if a.abs() > 1e-12 && !substituted[j] {
                col_rows[j].push(i);
            }
        }
    }

    // Select highest-degree unfixed binary variables deterministically.
    let mut cands: Vec<(usize, usize)> = Vec::new();
    for j in 0..n {
        if !substituted[j]
            && problem.vars[j].var_type == VarType::Binary
            && (ub[j] - lb[j]) > 0.5
            && !col_rows[j].is_empty()
        {
            cands.push((j, col_rows[j].len()));
        }
    }
    if cands.is_empty() {
        return ProbeResult::Unchanged;
    }
    cands.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    cands.truncate(MAX_PROBE_VARS);

    let mut queue: VecDeque<usize> = VecDeque::new();
    let mut in_queue = vec![false; m];
    let mut touched_mark = vec![0u32; n];
    let mut stamp = 1u32;
    let mut undo0: Vec<(usize, f64, f64)> = Vec::new();
    let mut undo1: Vec<(usize, f64, f64)> = Vec::new();
    let mut total_pops = 0usize;
    let mut total_nz = 0usize;
    let mut changed = false;

    for (j, _) in cands {
        if total_pops >= MAX_PROBE_ROW_POPS || total_nz >= MAX_PROBE_NONZEROS {
            break;
        }
        if budget.is_time_exceeded() {
            break;
        }
        if (ub[j] - lb[j]) <= 0.5 {
            continue;
        }

        // Probe branch 0: fix x_j = 0.
        undo0.clear();
        stamp = next_stamp_u32(stamp, &mut touched_mark);
        let orig_l = lb[j];
        let orig_u = ub[j];
        touched_mark[j] = stamp;
        undo0.push((j, orig_l, orig_u));
        ub[j] = 0.0;
        let (feas0, pops0, nz0) = probe_fbbt_step(
            problem,
            row_lhs,
            row_rhs,
            row_cols,
            row_vals,
            &col_rows,
            j,
            lb,
            ub,
            &mut queue,
            &mut in_queue,
            &mut touched_mark,
            stamp,
            &mut undo0,
            (MAX_PROBE_ROW_POPS - total_pops).min(400),
            MAX_PROBE_NONZEROS.saturating_sub(total_nz).min(60_000),
        );
        total_pops += pops0;
        total_nz += nz0;

        // Snapshot tightened bounds from branch 0 before restoring.
        let mut b0_bounds: Vec<(usize, f64, f64)> = Vec::with_capacity(undo0.len());
        if feas0 {
            for &(col, _, _) in &undo0 {
                b0_bounds.push((col, lb[col], ub[col]));
            }
        }
        for &(col, ol, ou) in undo0.iter().rev() {
            lb[col] = ol;
            ub[col] = ou;
        }

        // Probe branch 1: fix x_j = 1.
        undo1.clear();
        stamp = next_stamp_u32(stamp, &mut touched_mark);
        touched_mark[j] = stamp;
        undo1.push((j, lb[j], ub[j]));
        lb[j] = 1.0;
        let (feas1, pops1, nz1) = probe_fbbt_step(
            problem,
            row_lhs,
            row_rhs,
            row_cols,
            row_vals,
            &col_rows,
            j,
            lb,
            ub,
            &mut queue,
            &mut in_queue,
            &mut touched_mark,
            stamp,
            &mut undo1,
            (MAX_PROBE_ROW_POPS.saturating_sub(total_pops)).min(400),
            MAX_PROBE_NONZEROS.saturating_sub(total_nz).min(60_000),
        );
        total_pops += pops1;
        total_nz += nz1;

        if !feas0 && !feas1 {
            // Restore undo1 before returning infeasible.
            for &(col, ol, ou) in undo1.iter().rev() {
                lb[col] = ol;
                ub[col] = ou;
            }
            return ProbeResult::Infeasible;
        }

        if !feas0 && feas1 {
            // x_j = 0 is infeasible => keep branch 1 bounds globally!
            if let Some(dbg) = debug_sol {
                for &(col, _, _) in &undo1 {
                    dbg.check_var_bound(
                        ColIdx(col as u32),
                        lb[col],
                        ub[col],
                        "presolve_probe_fix1",
                    );
                }
            }
            stats.probing_fixings += 1;
            stats.bounds_tightened += undo1.len();
            changed = true;
            continue;
        }

        if feas0 && !feas1 {
            // Restore undo1, then apply branch 0 bounds globally!
            for &(col, ol, ou) in undo1.iter().rev() {
                lb[col] = ol;
                ub[col] = ou;
            }
            for &(col, nl, nu) in &b0_bounds {
                if let Some(dbg) = debug_sol {
                    dbg.check_var_bound(ColIdx(col as u32), nl, nu, "presolve_probe_fix0");
                }
                lb[col] = nl;
                ub[col] = nu;
            }
            stats.probing_fixings += 1;
            stats.bounds_tightened += b0_bounds.len();
            changed = true;
            continue;
        }

        // Both branches feasible: extract 2-literal binary implications and intersect common bounds.
        // `touched_mark[col] == stamp` currently marks all columns tightened in branch 1.
        if orig_conflicts.len() < MAX_PROBING_CONFLICTS {
            for &(col, l0, u0) in &b0_bounds {
                if col == j
                    || problem.vars[col].var_type != VarType::Binary
                    || orig_conflicts.len() >= MAX_PROBING_CONFLICTS
                {
                    continue;
                }
                if u0 < 0.5 && l0 < 0.5 {
                    // x_j = 0 => x_col = 0  <=>  !(x_j = 0 && x_col = 1)
                    if let Some(dbg) = debug_sol {
                        dbg.check_le_cut(
                            &[ColIdx(j as u32), ColIdx(col as u32)],
                            &[-1.0, 1.0],
                            0.0,
                            "presolve_probe_impl_00",
                        );
                    }
                    orig_conflicts.push((j, false, col, true));
                } else if l0 > 0.5 && u0 > 0.5 {
                    // x_j = 0 => x_col = 1  <=>  !(x_j = 0 && x_col = 0)
                    if let Some(dbg) = debug_sol {
                        dbg.check_le_cut(
                            &[ColIdx(j as u32), ColIdx(col as u32)],
                            &[-1.0, -1.0],
                            -1.0,
                            "presolve_probe_impl_01",
                        );
                    }
                    orig_conflicts.push((j, false, col, false));
                }
            }
            for &(col, _, _) in &undo1 {
                if col == j
                    || problem.vars[col].var_type != VarType::Binary
                    || orig_conflicts.len() >= MAX_PROBING_CONFLICTS
                {
                    continue;
                }
                if ub[col] < 0.5 && lb[col] < 0.5 {
                    // x_j = 1 => x_col = 0  <=>  !(x_j = 1 && x_col = 1)
                    if let Some(dbg) = debug_sol {
                        dbg.check_le_cut(
                            &[ColIdx(j as u32), ColIdx(col as u32)],
                            &[1.0, 1.0],
                            1.0,
                            "presolve_probe_impl_10",
                        );
                    }
                    orig_conflicts.push((j, true, col, true));
                } else if lb[col] > 0.5 && ub[col] > 0.5 {
                    // x_j = 1 => x_col = 1  <=>  !(x_j = 1 && x_col = 0)
                    if let Some(dbg) = debug_sol {
                        dbg.check_le_cut(
                            &[ColIdx(j as u32), ColIdx(col as u32)],
                            &[1.0, -1.0],
                            0.0,
                            "presolve_probe_impl_11",
                        );
                    }
                    orig_conflicts.push((j, true, col, false));
                }
            }
        }

        let mut common_updates: Vec<(usize, f64, f64)> = Vec::new();
        for &(col, l0, u0) in &b0_bounds {
            if col == j || touched_mark[col] != stamp {
                continue;
            }
            let common_l = l0.min(lb[col]);
            let common_u = u0.max(ub[col]);
            common_updates.push((col, common_l, common_u));
        }

        // Restore undo1 before applying only the globally valid common updates.
        for &(col, ol, ou) in undo1.iter().rev() {
            lb[col] = ol;
            ub[col] = ou;
        }

        for (col, cl, cu) in common_updates {
            let imp_l = cl > lb[col] + 1e-7 * (1.0 + lb[col].abs());
            let imp_u = cu < ub[col] - 1e-7 * (1.0 + ub[col].abs());
            if imp_l || imp_u {
                let eff_l = if imp_l { cl } else { lb[col] };
                let eff_u = if imp_u { cu } else { ub[col] };
                if eff_l > eff_u + BOUND_TOL {
                    return ProbeResult::Infeasible;
                }
                if let Some(dbg) = debug_sol {
                    dbg.check_var_bound(ColIdx(col as u32), eff_l, eff_u, "presolve_probe_common");
                }
                lb[col] = eff_l;
                ub[col] = eff_u;
                stats.bounds_tightened += 1;
                changed = true;
            }
        }
    }

    if changed {
        ProbeResult::Changed
    } else {
        ProbeResult::Unchanged
    }
}

fn next_stamp_u32(cur: u32, marks: &mut [u32]) -> u32 {
    let next = cur.wrapping_add(1);
    if next == 0 {
        marks.fill(0);
        1
    } else {
        next
    }
}

/// Runs dirty-queue FBBT seeded by `seed_col`, recording all modified columns in `undo`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn probe_fbbt_step(
    problem: &MipProblem,
    row_lhs: &[f64],
    row_rhs: &[f64],
    row_cols: &[Vec<usize>],
    row_vals: &[Vec<f64>],
    col_rows: &[Vec<usize>],
    seed_col: usize,
    lb: &mut [f64],
    ub: &mut [f64],
    queue: &mut VecDeque<usize>,
    in_queue: &mut [bool],
    touched_mark: &mut [u32],
    stamp: u32,
    undo: &mut Vec<(usize, f64, f64)>,
    max_pops: usize,
    max_nz: usize,
) -> (bool, usize, usize) {
    queue.clear();
    for &r in &col_rows[seed_col] {
        if !in_queue[r] {
            in_queue[r] = true;
            queue.push_back(r);
        }
    }

    let mut feasible = true;
    let mut pops = 0usize;
    let mut nz_scanned = 0usize;

    while let Some(i) = queue.pop_front() {
        in_queue[i] = false;
        pops += 1;
        nz_scanned += row_cols[i].len();
        if pops > max_pops || nz_scanned > max_nz {
            break;
        }

        let act = compute_row_activity(&row_cols[i], &row_vals[i], lb, ub);
        if (act.inf_min == 0 && act.fin_min > row_rhs[i] + FEAS_TOL)
            || (act.inf_max == 0 && act.fin_max < row_lhs[i] - FEAS_TOL)
        {
            feasible = false;
            break;
        }
        if act.inf_min > 1 && act.inf_max > 1 {
            continue;
        }

        let rhs = row_rhs[i];
        let lhs = row_lhs[i];
        for (&j, &a) in row_cols[i].iter().zip(row_vals[i].iter()) {
            if a.abs() <= 1e-9 {
                continue;
            }
            let (mut nl, mut nu) = (lb[j], ub[j]);
            if rhs.is_finite()
                && let Some(mwo) = act.min_without(a, lb[j], ub[j])
            {
                let b = (rhs - mwo) / a;
                if b.is_finite() && b.abs() <= MAX_FINITE_BOUND {
                    if a > 0.0 {
                        nu = nu.min(b);
                    } else {
                        nl = nl.max(b);
                    }
                }
            }
            if lhs.is_finite()
                && let Some(mwo) = act.max_without(a, lb[j], ub[j])
            {
                let b = (lhs - mwo) / a;
                if b.is_finite() && b.abs() <= MAX_FINITE_BOUND {
                    if a > 0.0 {
                        nl = nl.max(b);
                    } else {
                        nu = nu.min(b);
                    }
                }
            }
            if matches!(problem.vars[j].var_type, VarType::Binary | VarType::Integer) {
                if nl.is_finite() && nl > lb[j] + BOUND_TOL {
                    nl = (nl - INT_ROUND_TOL).ceil();
                }
                if nu.is_finite() && nu < ub[j] - BOUND_TOL {
                    nu = (nu + INT_ROUND_TOL).floor();
                }
            }
            let imp_l = nl > lb[j] + 1e-7 * (1.0 + lb[j].abs());
            let imp_u = nu < ub[j] - 1e-7 * (1.0 + ub[j].abs());
            if imp_l || imp_u {
                let eff_l = if imp_l { nl } else { lb[j] };
                let eff_u = if imp_u { nu } else { ub[j] };
                if eff_l > eff_u + BOUND_TOL {
                    feasible = false;
                    break;
                }
                if touched_mark[j] != stamp {
                    touched_mark[j] = stamp;
                    undo.push((j, lb[j], ub[j]));
                }
                lb[j] = eff_l;
                ub[j] = eff_u;
                for &r2 in &col_rows[j] {
                    if r2 != i && !in_queue[r2] {
                        in_queue[r2] = true;
                        queue.push_back(r2);
                    }
                }
            }
        }
        if !feasible {
            break;
        }
    }

    while let Some(r) = queue.pop_front() {
        in_queue[r] = false;
    }
    (feasible, pops, nz_scanned)
}

#[derive(Debug, Clone, Copy)]
struct RowActivity {
    fin_min: f64,
    fin_max: f64,
    inf_min: u32,
    inf_max: u32,
}

impl RowActivity {
    fn min_without(self, a: f64, l: f64, u: f64) -> Option<f64> {
        let term = if a > 0.0 { a * l } else { a * u };
        if term.is_finite() {
            if self.inf_min == 0 {
                Some(self.fin_min - term)
            } else {
                None
            }
        } else if self.inf_min == 1 {
            Some(self.fin_min)
        } else {
            None
        }
    }

    fn max_without(self, a: f64, l: f64, u: f64) -> Option<f64> {
        let term = if a > 0.0 { a * u } else { a * l };
        if term.is_finite() {
            if self.inf_max == 0 {
                Some(self.fin_max - term)
            } else {
                None
            }
        } else if self.inf_max == 1 {
            Some(self.fin_max)
        } else {
            None
        }
    }
}

fn compute_row_activity(cols: &[usize], vals: &[f64], lb: &[f64], ub: &[f64]) -> RowActivity {
    let mut fin_min = 0.0_f64;
    let mut fin_max = 0.0_f64;
    let mut inf_min = 0u32;
    let mut inf_max = 0u32;

    for (&j, &a) in cols.iter().zip(vals.iter()) {
        if a > 0.0 {
            let tmin = a * lb[j];
            let tmax = a * ub[j];
            if tmin.is_finite() {
                fin_min += tmin;
            } else {
                inf_min += 1;
            }
            if tmax.is_finite() {
                fin_max += tmax;
            } else {
                inf_max += 1;
            }
        } else if a < 0.0 {
            let tmin = a * ub[j];
            let tmax = a * lb[j];
            if tmin.is_finite() {
                fin_min += tmin;
            } else {
                inf_min += 1;
            }
            if tmax.is_finite() {
                fin_max += tmax;
            } else {
                inf_max += 1;
            }
        }
    }

    RowActivity {
        fin_min,
        fin_max,
        inf_min,
        inf_max,
    }
}

fn tighten_var_domain(var_type: VarType, lb: f64, ub: f64) -> (f64, f64) {
    match var_type {
        VarType::Continuous => (lb, ub),
        VarType::Binary => (lb.max(0.0).ceil(), ub.min(1.0).floor()),
        VarType::Integer => {
            let l = if lb.is_finite() {
                (lb - BOUND_TOL).ceil()
            } else {
                lb
            };
            let u = if ub.is_finite() {
                (ub + BOUND_TOL).floor()
            } else {
                ub
            };
            (l, u)
        }
    }
}

fn infeasible_output(
    problem: &MipProblem,
    orig_lb: Vec<f64>,
    orig_ub: Vec<f64>,
    stats: PresolveStats,
) -> PresolveOutput {
    let n = problem.num_vars();
    PresolveOutput {
        status: PresolveStatus::Infeasible,
        reduced: MipProblem::new(
            problem.name.clone(),
            problem.obj_name.clone(),
            problem.obj_sense,
            problem.obj_offset,
            Vec::new(),
            Vec::new(),
        ),
        map: PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: Vec::new(),
            fixed_values: vec![None; n],
            substitutions: Vec::new(),
        },
        stats,
        fixed_solution: None,
        orig_lb,
        orig_ub,
        binary_conflicts: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fbbt_tightens_bounds_and_substitutes_fixed_vars() {
        // x0 in {0,1}, x1 in [0, 10] integer
        // 5 x0 + x1 <= 4 -> forces x0 = 0 (since x1 >= 0 => 5 x0 <= 4 => x0 <= 0.8 => x0 = 0),
        // then x1 <= 4.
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
        // 4 x0 + 3 x1 <= 5 with x0, x1 binary.
        // max_act = 7. For x0=0, max_at_0 = 3 => slack = 2 => tightened to 2 x0 + 3 x1 <= 3!
        // Check all binary points:
        // (0,0): 0<=3 (was 0<=5)
        // (1,0): 2<=3 (was 4<=5)
        // (0,1): 3<=3 (was 3<=5)
        // (1,1): 5>3  (was 7>5)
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
        // Tightens 4 x0 + 3 x1 <= 5 -> 2 x0 + 3 x1 <= 3 -> 2 x0 + 2 x1 <= 2 (exact clique facet!).
        assert!((out.reduced.rows[0].rhs - 2.0).abs() < 1e-9);
    }

    #[test]
    fn two_var_substitution_parallel_rows_and_probing_are_sound() {
        // x0, x1, x2 binary:
        //   r0: x0 + x1 = 1             (2-var equality -> substitute x0 = 1 - x1)
        //   r1: x1 + x2 <= 1
        //   r2: 2 x1 + 2 x2 <= 2        (parallel duplicate of r1 -> merged)
        //   r3: x0 + x2 >= 1            (with x0 = 1 - x1 => -x1 + x2 >= 0 => x2 >= x1;
        //                                combined with x1 + x2 <= 1, probing x1=1 => x2>=1 and x2<=0 infeasible!
        //                                so probing fixes x1 = 0, x0 = 1!)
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
        // Unique optimal solution: x0=1, x1=0, x2=1, obj = 2 - 3 = -1.
        let dbg = DebugSolution::new(vec![1.0, 0.0, 1.0], 1e-6);
        let out = presolve_mip(&prob, Some(&dbg));
        assert_eq!(out.status, PresolveStatus::Solved);
        assert!(out.stats.vars_substituted >= 1);
        assert!(out.stats.probing_fixings >= 1);
        let sol = out.fixed_solution.unwrap_or_default();
        assert!((sol[0] - 1.0).abs() < 1e-9);
        assert!((sol[1] - 0.0).abs() < 1e-9);
        assert!((sol[2] - 1.0).abs() < 1e-9);
        assert!((prob.eval_obj(&sol) - (-1.0)).abs() < 1e-9);
    }

    #[test]
    fn gf2_xor_parity_presolve_solves_and_refutes_soundly() {
        // 3 binary vars x0, x1, x2 + 3 integer slacks k0, k1, k2 with XOR equations:
        //   x0 + x1 - 2 k0 = 1
        //   x1 + x2 - 2 k1 = 1
        //   x0 + x1 + x2 - 2 k2 = 1
        // Unique binary solution: x0=0, x1=1, x2=0 -> k0=0, k1=0, k2=0.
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

        // Now add x0 + x2 - 2 k3 = 1 -> inconsistent mod 2!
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
        // Many tied unit coefficients, then a larger coefficient that divides
        // the RHS but would require half-integral postsolve terms.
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
        let pivot = &out.map.substitutions[0];
        assert_eq!(pivot.elim_orig, 0);
        assert_eq!(pivot.terms.len(), n as usize - 1);
        assert!(pivot.terms.contains(&(n as usize - 1, -2.0)));
    }

    #[test]
    fn singleton_pivot_skips_wide_row_with_no_integral_pivot() {
        // Wide equality `2 x0 + ... + 2 x1021 + 3 y1 + 3 y2 = 6` with non-redundant
        // `y1 + y2 >= 1`. Both `y1` and `y2` have degree 2 (not singletons), `a_j = 2`
        // divides RHS `6` but not `3`, so `best_pos` stays `None` across all 1022
        // integer singletons without triggering O(L^2) scans or unsound folding.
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
        let out = presolve_mip(&problem, None);
        assert_eq!(out.status, PresolveStatus::Reduced);
        assert!(out.map.substitutions.is_empty());
    }

    #[test]
    fn singleton_eq_col_and_implied_free_sub_are_sound() {
        // Explicit continuous slack `s >= 0` in equality `2 x0 + 3 x1 - s = 1` (s is singleton col!),
        // plus implied-free continuous `w in [0, 10]` defined by `x0 + x1 - 2 w = 0` and used in `w + x2 <= 2`.
        // Note `x0=0, x1=1, s=2, w=0.5` and `x0=1, x1=1, s=4, w=1` are both feasible so FBBT cannot fix them.
        // Reference feasible solution: x0=1, x1=1, x2=1, s=4, w=1 (obj = -4 - 5 - 3 + 4 + 1 = -7).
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
        // Reference feasible solution: x0=1, x1=1, x2=1, s=4, w=1 (obj = -4 - 5 - 3 + 4 + 1 = -7).
        let dbg = DebugSolution::new(vec![1.0, 1.0, 1.0, 4.0, 1.0], 1e-6);
        let out = presolve_mip(&prob, Some(&dbg));
        assert_ne!(out.status, PresolveStatus::Infeasible);
        assert!(
            out.stats.vars_substituted >= 2,
            "expected both singleton slack s and implied-free w substituted, got {}",
            out.stats.vars_substituted
        );
        // Verify reduced solution maps back to exact original values!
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
