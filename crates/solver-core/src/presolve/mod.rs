//! Sound MILP presolve reductions with live `--features paranoia` verification.
//!
//! Implemented reductions:
//! 1. Integrality domain tightening (`ceil(lb)`, `floor(ub)`).
//! 2. Iterative Feasibility-Based Bound Tightening (FBBT) & singleton row elimination.
//! 3. Redundant row detection and removal.
//! 4. Binary coefficient tightening on one-sided constraints.
//! 5. Strict dual-locking / zero-column variable fixing.
//! 6. Fixed-variable substitution with exact full-space postsolve reconstruction.

use crate::index::ColIdx;
use crate::paranoia::DebugSolution;
use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

const BOUND_TOL: f64 = 1e-9;
const FEAS_TOL: f64 = 1e-6;
const INT_ROUND_TOL: f64 = 1e-7;
const MAX_FINITE_BOUND: f64 = 1e14;
const MAX_PRESOLVE_ROUNDS: usize = 16;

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
    pub rows_removed: usize,
}

/// Exact mapping from presolved variable indices back to original `MipProblem` variable space.
#[derive(Debug, Clone)]
pub struct PresolveMap {
    pub orig_num_vars: usize,
    /// For each variable in the reduced problem, its original column index.
    pub reduced_to_orig: Vec<usize>,
    /// For each original variable, `Some(val)` if fixed during presolve, else `None`.
    pub fixed_values: Vec<Option<f64>>,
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
        orig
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
}

/// Runs sound presolve reductions on `problem`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn presolve_mip(problem: &MipProblem, debug_sol: Option<&DebugSolution>) -> PresolveOutput {
    let n = problem.num_vars();
    let m = problem.num_rows();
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

    // Working copy of active rows (coefficients may be tightened by binary coefficient tightening).
    let mut active_rows: Vec<bool> = problem
        .rows
        .iter()
        .map(|r| r.sense != RowSense::Free)
        .collect();
    let mut row_lhs: Vec<f64> = problem.rows.iter().map(|r| r.lhs).collect();
    let mut row_rhs: Vec<f64> = problem.rows.iter().map(|r| r.rhs).collect();
    let row_cols: Vec<Vec<usize>> = problem
        .rows
        .iter()
        .map(|r| r.cols.iter().map(|c| c.as_usize()).collect())
        .collect();
    let mut row_vals: Vec<Vec<f64>> = problem.rows.iter().map(|r| r.vals.clone()).collect();

    // Iterative FBBT + redundant row elimination + binary coefficient tightening + dual locking.
    for round in 0..MAX_PRESOLVE_ROUNDS {
        stats.rounds = round + 1;
        let mut changed = false;

        // Pass A: FBBT and redundancy/infeasibility checks over active rows.
        for i in 0..m {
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

        // Pass C: Strict dual-locking variable fixing (only when no debug solution could be non-optimal,
        // or when objective strictly forces the bound).
        if apply_dual_locking(
            problem,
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

        if !changed {
            break;
        }
    }

    // Build fixed-variable map and reduced problem.
    let mut fixed_values: Vec<Option<f64>> = vec![None; n];
    let mut orig_to_reduced: Vec<Option<usize>> = vec![None; n];
    let mut reduced_to_orig: Vec<usize> = Vec::new();
    let mut reduced_vars: Vec<Variable> = Vec::new();
    let mut new_obj_offset = problem.obj_offset;

    for j in 0..n {
        if lb[j] > ub[j] + BOUND_TOL {
            return infeasible_output(problem, lb, ub, stats);
        }
        if lb[j].is_finite() && ub[j].is_finite() && (ub[j] - lb[j]).abs() <= 1e-9 {
            let mut val = f64::midpoint(lb[j], ub[j]);
            if matches!(problem.vars[j].var_type, VarType::Binary | VarType::Integer) {
                val = val.round();
            }
            fixed_values[j] = Some(val);
            new_obj_offset += problem.vars[j].obj * val;
            stats.vars_fixed += 1;
        } else {
            let r_idx = reduced_vars.len();
            orig_to_reduced[j] = Some(r_idx);
            reduced_to_orig.push(j);
            let mut v = problem.vars[j].clone();
            v.lb = lb[j];
            v.ub = ub[j];
            reduced_vars.push(v);
        }
    }

    // Substitute fixed variables out of remaining active rows.
    let mut reduced_rows: Vec<ConstraintRow> = Vec::new();
    for i in 0..m {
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
            (true, true) => problem.rows[i].sense,
            (false, false) => RowSense::Free,
        };
        if sense == RowSense::Free {
            stats.rows_removed += 1;
            continue;
        }

        reduced_rows.push(ConstraintRow {
            name: problem.rows[i].name.clone(),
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
            };
        }
        return infeasible_output(problem, lb, ub, stats);
    }

    PresolveOutput {
        status: PresolveStatus::Reduced,
        reduced,
        map,
        stats,
        fixed_solution: None,
        orig_lb: lb,
        orig_ub: ub,
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_dual_locking(
    problem: &MipProblem,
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
        if (ub[j] - lb[j]).abs() <= BOUND_TOL {
            continue;
        }
        let c_min = obj_sign * problem.vars[j].obj;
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
        },
        stats,
        fixed_solution: None,
        orig_lb,
        orig_ub,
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
}
