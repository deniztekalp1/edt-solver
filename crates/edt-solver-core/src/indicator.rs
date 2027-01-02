//! Sound big-M linearization of indicator constraints with outward directed rounding.
//!
//! For each indicator `z == active_val => lhs <= a^T x <= rhs`:
//! 1. Tightens variable bounds using outward-rounded FBBT on regular (unconditional) rows and
//!    any already-fixed active indicator rows.
//! 2. Drops indicators fixed to their inactive value and promotes indicators fixed to their
//!    active value directly to regular rows (no big-M needed).
//! 3. Linearizes remaining indicators using exact outward-rounded activity bounds (`U_off`/`L_off`)
//!    so no feasible solution of the original MILP is ever cut off.
//! 4. Returns [`IndicatorLinearization::Unsupported`] if any active indicator side still has
//!    unbounded worst-case activity (never invents an arbitrary unsafe big-M constant).

use crate::arith::add_directed;
use crate::index::ColIdx;
use crate::paranoia::DebugSolution;
use crate::problem::{ConstraintRow, IndicatorConstraint, MipProblem, RowSense, VarType};
use crate::row_activity::{
    BOUND_TOL, RowActivity, RowDirtyQueue, is_integral_var, mul_directed, round_int_bound,
    term_bounds,
};
use crate::solution::FEAS_TOL;

const MAX_ACTIVATION_ROUNDS: usize = 4;

/// Result of attempting to soundly linearize all indicator constraints on a [`MipProblem`].
#[derive(Debug)]
pub(crate) enum IndicatorLinearization {
    /// Proved infeasible during sound FBBT on unconditional rows / fixed indicator rows.
    Infeasible,
    /// All indicators were soundly eliminated or linearized into a standard MILP with
    /// identical variables, objective, and variable indices (and `indicators.is_empty()`).
    Linearized(MipProblem),
    /// One or more indicators have unbounded activity and cannot be soundly linearized.
    Unsupported,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IndState {
    Pending,
    Activated,
    Dropped,
}

#[inline]
fn scan_row_outward(row: &ConstraintRow, lb: &[f64], ub: &[f64]) -> RowActivity {
    let mut act = RowActivity::default();
    for (&col, &a) in row.cols.iter().zip(row.vals.iter()) {
        if a == 0.0 {
            continue;
        }
        let j = col.as_usize();
        let (b_min, b_max) = if a > 0.0 {
            (lb[j], ub[j])
        } else {
            (ub[j], lb[j])
        };
        match term_bounds(a, b_min) {
            Some((lo, _)) if act.fin_min.is_finite() => {
                let next = add_directed(act.fin_min, lo, false);
                act.fin_min = if next.is_finite() {
                    next
                } else {
                    f64::NEG_INFINITY
                };
            }
            Some(_) => {}
            None => act.inf_min = act.inf_min.saturating_add(1),
        }
        match term_bounds(a, b_max) {
            Some((_, hi)) if act.fin_max.is_finite() => {
                let next = add_directed(act.fin_max, hi, true);
                act.fin_max = if next.is_finite() {
                    next
                } else {
                    f64::INFINITY
                };
            }
            Some(_) => {}
            None => act.inf_max = act.inf_max.saturating_add(1),
        }
    }
    act
}

fn run_regular_fbbt(
    rows: &[&ConstraintRow],
    var_types: &[VarType],
    lb: &mut [f64],
    ub: &mut [f64],
    debug_sol: Option<&DebugSolution>,
) -> bool {
    let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); lb.len()];
    let mut queue = RowDirtyQueue::new(rows.len());
    for (r, row) in rows.iter().enumerate() {
        if row.sense == RowSense::Free {
            continue;
        }
        queue.push(r);
        for (&col, &a) in row.cols.iter().zip(row.vals.iter()) {
            if a != 0.0 {
                col_rows[col.as_usize()].push(r);
            }
        }
    }

    let max_pops = rows.len().saturating_mul(8).max(64);
    let mut pops = 0usize;
    while let Some(r) = queue.pop() {
        pops += 1;
        if pops > max_pops {
            break;
        }
        let row = rows[r];
        let act = scan_row_outward(row, lb, ub);
        if act.inf_min == 0
            && act.fin_min.is_finite()
            && row.rhs.is_finite()
            && act.fin_min > row.rhs + FEAS_TOL
        {
            return false;
        }
        if act.inf_max == 0
            && act.fin_max.is_finite()
            && row.lhs.is_finite()
            && act.fin_max < row.lhs - FEAS_TOL
        {
            return false;
        }

        let (check_rhs, check_lhs) = act.sides_can_tighten(row.lhs, row.rhs);
        if !check_rhs && !check_lhs {
            continue;
        }
        let sides = (check_lhs.then_some(row.lhs), check_rhs.then_some(row.rhs));
        for (&col, &a) in row.cols.iter().zip(row.vals.iter()) {
            if a.abs() <= BOUND_TOL {
                continue;
            }
            let j = col.as_usize();
            let Some(derived) =
                act.derive_tightened_directed(var_types[j], sides, a, (lb[j], ub[j]))
            else {
                continue;
            };
            if derived.eff_l > derived.eff_u + BOUND_TOL {
                return false;
            }
            lb[j] = derived.eff_l;
            ub[j] = derived.eff_u;
            if let Some(dbg) = debug_sol {
                dbg.check_var_bound(col, lb[j], ub[j], "indicator_fbbt");
            }
            for &nr in &col_rows[j] {
                queue.push(nr);
            }
        }
    }
    true
}

fn is_valid_binary_indicator_var(var_type: VarType, l: f64, u: f64) -> bool {
    is_integral_var(var_type) && l >= -BOUND_TOL && u <= 1.0 + BOUND_TOL
}

fn check_fixed_indicators<'a>(
    problem: &'a MipProblem,
    var_types: &[VarType],
    lb: &[f64],
    ub: &[f64],
    states: &mut [IndState],
    active_rows: &mut Vec<&'a ConstraintRow>,
) -> Result<bool, ()> {
    let mut newly_activated = false;
    for (idx, ind) in problem.indicators.iter().enumerate() {
        if states[idx] != IndState::Pending {
            continue;
        }
        let z = ind.bin_col.as_usize();
        if z >= lb.len() || !is_valid_binary_indicator_var(var_types[z], lb[z], ub[z]) {
            continue;
        }
        let fixed_one = lb[z] >= 1.0 - BOUND_TOL;
        let fixed_zero = ub[z] <= BOUND_TOL;
        if fixed_one && fixed_zero {
            return Err(());
        }
        if (fixed_one && ind.active_val) || (fixed_zero && !ind.active_val) {
            states[idx] = IndState::Activated;
            if ind.row.sense != RowSense::Free {
                active_rows.push(&ind.row);
                newly_activated = true;
            }
        } else if (fixed_one && !ind.active_val) || (fixed_zero && ind.active_val) {
            states[idx] = IndState::Dropped;
        }
    }
    Ok(newly_activated)
}

fn inactive_activity_bound(
    row: &ConstraintRow,
    bin_col: ColIdx,
    z_off: f64,
    lb: &[f64],
    ub: &[f64],
    is_max: bool,
) -> (Option<f64>, f64) {
    let mut acc = 0.0_f64;
    let mut a_z = 0.0_f64;
    let mut ok = true;
    for (&col, &a) in row.cols.iter().zip(row.vals.iter()) {
        if a == 0.0 {
            continue;
        }
        if col == bin_col {
            a_z += a;
            continue;
        }
        let j = col.as_usize();
        let b = if (a > 0.0) == is_max { ub[j] } else { lb[j] };
        let Some(term) = mul_directed(a, b, is_max) else {
            ok = false;
            continue;
        };
        acc = add_directed(acc, term, is_max);
        if !acc.is_finite() {
            ok = false;
        }
    }
    if ok && a_z != 0.0 && z_off != 0.0 {
        match mul_directed(a_z, z_off, is_max) {
            Some(term) => {
                acc = add_directed(acc, term, is_max);
                if !acc.is_finite() {
                    ok = false;
                }
            }
            None => ok = false,
        }
    }
    (ok.then_some(acc), a_z)
}

fn with_col_coeff(
    cols: &[ColIdx],
    vals: &[f64],
    target: ColIdx,
    new_coeff: f64,
) -> (Vec<ColIdx>, Vec<f64>) {
    let mut out_cols = Vec::with_capacity(cols.len() + 1);
    let mut out_vals = Vec::with_capacity(vals.len() + 1);
    let mut inserted = false;
    for (&c, &v) in cols.iter().zip(vals.iter()) {
        if c == target {
            if !inserted {
                inserted = true;
                if new_coeff != 0.0 {
                    out_cols.push(target);
                    out_vals.push(new_coeff);
                }
            }
            continue;
        }
        if !inserted && c > target {
            inserted = true;
            if new_coeff != 0.0 {
                out_cols.push(target);
                out_vals.push(new_coeff);
            }
        }
        out_cols.push(c);
        out_vals.push(v);
    }
    if !inserted && new_coeff != 0.0 {
        out_cols.push(target);
        out_vals.push(new_coeff);
    }
    (out_cols, out_vals)
}

fn linearize_upper_side(
    ind: &IndicatorConstraint,
    lb: &[f64],
    ub: &[f64],
) -> Result<Option<ConstraintRow>, ()> {
    let rhs = ind.row.rhs;
    let z_off = if ind.active_val { 0.0 } else { 1.0 };
    let (Some(u_off), a_z) = inactive_activity_bound(&ind.row, ind.bin_col, z_off, lb, ub, true)
    else {
        return Err(());
    };
    let m = add_directed(u_off, -rhs, true);
    if !m.is_finite() {
        return Err(());
    }
    let name = format!("{}__ind_le", ind.row.name);
    if m <= 0.0 {
        if a_z == 0.0 {
            return Ok(None);
        }
        return Ok(Some(ConstraintRow {
            name,
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs,
            cols: ind.row.cols.clone(),
            vals: ind.row.vals.clone(),
        }));
    }

    let (new_az, new_rhs) = if ind.active_val {
        let az = a_z + m;
        let delta_up = if a_z == 0.0 {
            m
        } else {
            add_directed(az, -a_z, true)
        };
        let nr = add_directed(rhs, delta_up, true).max(u_off);
        (az, nr)
    } else {
        let az = if a_z == 0.0 {
            -m
        } else {
            add_directed(a_z, -m, false)
        };
        (az, rhs)
    };
    if !new_az.is_finite() || !new_rhs.is_finite() {
        return Err(());
    }
    let (cols, vals) = with_col_coeff(&ind.row.cols, &ind.row.vals, ind.bin_col, new_az);
    Ok(Some(ConstraintRow {
        name,
        sense: RowSense::Le,
        lhs: f64::NEG_INFINITY,
        rhs: new_rhs,
        cols,
        vals,
    }))
}

fn linearize_lower_side(
    ind: &IndicatorConstraint,
    lb: &[f64],
    ub: &[f64],
) -> Result<Option<ConstraintRow>, ()> {
    let lhs = ind.row.lhs;
    let z_off = if ind.active_val { 0.0 } else { 1.0 };
    let (Some(l_off), a_z) = inactive_activity_bound(&ind.row, ind.bin_col, z_off, lb, ub, false)
    else {
        return Err(());
    };
    let m = add_directed(lhs, -l_off, true);
    if !m.is_finite() {
        return Err(());
    }
    let name = format!("{}__ind_ge", ind.row.name);
    if m <= 0.0 {
        if a_z == 0.0 {
            return Ok(None);
        }
        return Ok(Some(ConstraintRow {
            name,
            sense: RowSense::Ge,
            lhs,
            rhs: f64::INFINITY,
            cols: ind.row.cols.clone(),
            vals: ind.row.vals.clone(),
        }));
    }

    let (new_az, new_lhs) = if ind.active_val {
        let az = a_z - m;
        let delta_down = if a_z == 0.0 {
            -m
        } else {
            add_directed(az, -a_z, false)
        };
        let nl = add_directed(lhs, delta_down, false).min(l_off);
        (az, nl)
    } else {
        let az = if a_z == 0.0 {
            m
        } else {
            add_directed(a_z, m, true)
        };
        (az, lhs)
    };
    if !new_az.is_finite() || !new_lhs.is_finite() {
        return Err(());
    }
    let (cols, vals) = with_col_coeff(&ind.row.cols, &ind.row.vals, ind.bin_col, new_az);
    Ok(Some(ConstraintRow {
        name,
        sense: RowSense::Ge,
        lhs: new_lhs,
        rhs: f64::INFINITY,
        cols,
        vals,
    }))
}

fn init_bounds(
    problem: &MipProblem,
    debug_sol: Option<&DebugSolution>,
) -> Option<(Vec<VarType>, Vec<f64>, Vec<f64>)> {
    let n = problem.num_vars();
    let mut var_types = Vec::with_capacity(n);
    let mut lb = Vec::with_capacity(n);
    let mut ub = Vec::with_capacity(n);
    for (j, var) in problem.vars.iter().enumerate() {
        let mut l = var.lb;
        let mut u = var.ub;
        if is_integral_var(var.var_type) {
            if l.is_finite() {
                l = round_int_bound(l, true);
            }
            if u.is_finite() {
                u = round_int_bound(u, false);
            }
        }
        if l > u + BOUND_TOL {
            return None;
        }
        if let Some(dbg) = debug_sol {
            dbg.check_var_bound(ColIdx(j as u32), l, u, "indicator_init_bounds");
        }
        var_types.push(var.var_type);
        lb.push(l);
        ub.push(u);
    }
    Some((var_types, lb, ub))
}

/// Linearizes all indicator constraints on `problem` into standard linear rows using exact
/// outward-rounded activity bounds tightened by initial FBBT on regular rows.
#[must_use]
pub(crate) fn linearize_indicators(
    problem: &MipProblem,
    debug_sol: Option<&DebugSolution>,
) -> IndicatorLinearization {
    let Some((var_types, mut lb, mut ub)) = init_bounds(problem, debug_sol) else {
        return IndicatorLinearization::Infeasible;
    };

    let mut states = vec![IndState::Pending; problem.indicators.len()];
    let mut active_rows: Vec<&ConstraintRow> = problem
        .rows
        .iter()
        .filter(|r| r.sense != RowSense::Free)
        .collect();

    for round in 0..MAX_ACTIVATION_ROUNDS {
        let Ok(newly_activated) =
            check_fixed_indicators(problem, &var_types, &lb, &ub, &mut states, &mut active_rows)
        else {
            return IndicatorLinearization::Infeasible;
        };
        if round > 0 && !newly_activated {
            break;
        }
        if !run_regular_fbbt(&active_rows, &var_types, &mut lb, &mut ub, debug_sol) {
            return IndicatorLinearization::Infeasible;
        }
    }
    if check_fixed_indicators(problem, &var_types, &lb, &ub, &mut states, &mut active_rows).is_err()
    {
        return IndicatorLinearization::Infeasible;
    }

    let mut out_rows = Vec::with_capacity(problem.rows.len() + problem.indicators.len() * 2);
    out_rows.extend(problem.rows.iter().cloned());
    let mut unlinearized = 0usize;

    for (idx, ind) in problem.indicators.iter().enumerate() {
        if ind.row.sense == RowSense::Free || states[idx] == IndState::Dropped {
            continue;
        }
        if states[idx] == IndState::Activated {
            if let Some(dbg) = debug_sol {
                dbg.check_row(&ind.row, "indicator_fixed_active");
            }
            out_rows.push(ind.row.clone());
            continue;
        }
        let z = ind.bin_col.as_usize();
        if z >= lb.len() || !is_valid_binary_indicator_var(var_types[z], lb[z], ub[z]) {
            unlinearized += 1;
            continue;
        }
        let mut failed = false;
        if ind.row.rhs.is_finite() {
            match linearize_upper_side(ind, &lb, &ub) {
                Ok(Some(row)) => {
                    if let Some(dbg) = debug_sol {
                        dbg.check_row(&row, "indicator_linearize_le");
                    }
                    out_rows.push(row);
                }
                Ok(None) => {}
                Err(()) => failed = true,
            }
        }
        if !failed && ind.row.lhs.is_finite() {
            match linearize_lower_side(ind, &lb, &ub) {
                Ok(Some(row)) => {
                    if let Some(dbg) = debug_sol {
                        dbg.check_row(&row, "indicator_linearize_ge");
                    }
                    out_rows.push(row);
                }
                Ok(None) => {}
                Err(()) => failed = true,
            }
        }
        if failed {
            unlinearized += 1;
        }
    }

    if unlinearized > 0 {
        return IndicatorLinearization::Unsupported;
    }

    let mut vars = problem.vars.clone();
    for (j, var) in vars.iter_mut().enumerate() {
        var.lb = lb[j];
        var.ub = ub[j];
    }
    IndicatorLinearization::Linearized(MipProblem::new(
        problem.name.clone(),
        problem.obj_name.clone(),
        problem.obj_sense,
        problem.obj_offset,
        vars,
        out_rows,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::{ObjSense, Variable};
    use crate::solve::{SolveConfig, solve_mip};
    use crate::stats::SolveStatus;

    fn var(name: &str, vt: VarType, lb: f64, ub: f64, obj: f64) -> Variable {
        Variable {
            name: name.to_string(),
            var_type: vt,
            lb,
            ub,
            obj,
        }
    }

    fn row(name: &str, sense: RowSense, lhs: f64, rhs: f64, terms: &[(u32, f64)]) -> ConstraintRow {
        ConstraintRow {
            name: name.to_string(),
            sense,
            lhs,
            rhs,
            cols: terms.iter().map(|&(c, _)| ColIdx(c)).collect(),
            vals: terms.iter().map(|&(_, v)| v).collect(),
        }
    }

    #[test]
    fn solves_indicator_active_one_and_zero_and_eq_with_paranoia() {
        // min -x + 3*z1 + 2*z2
        // x in [0, 10], z1 in {0,1}, z2 in {0,1}
        // IF z1 == 1 => x <= 2
        // IF z2 == 0 => x <= 4
        // IF z1 == 0 => x == 6
        // Feasible choices:
        //   z1=0 => x=6 => must have z2=1 (since z2=0 => x<=4) => obj = -6 + 0 + 2 = -4
        //   z1=1 => x<=2 => z2=0 gives x=2 => obj = -2 + 3 + 0 = 1
        // Optimal: x=6, z1=0, z2=1, obj = -4.
        let prob = MipProblem::new(
            "ind_mix".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                var("x", VarType::Continuous, 0.0, 10.0, -1.0),
                var("z1", VarType::Binary, 0.0, 1.0, 3.0),
                var("z2", VarType::Binary, 0.0, 1.0, 2.0),
            ],
            vec![],
        )
        .with_indicators(vec![
            IndicatorConstraint {
                row: row("r1", RowSense::Le, f64::NEG_INFINITY, 2.0, &[(0, 1.0)]),
                bin_col: ColIdx(1),
                active_val: true,
            },
            IndicatorConstraint {
                row: row("r2", RowSense::Le, f64::NEG_INFINITY, 4.0, &[(0, 1.0)]),
                bin_col: ColIdx(2),
                active_val: false,
            },
            IndicatorConstraint {
                row: row("r3", RowSense::Eq, 6.0, 6.0, &[(0, 1.0)]),
                bin_col: ColIdx(1),
                active_val: false,
            },
        ]);

        let cfg = SolveConfig {
            debug_solution: Some(DebugSolution::new(vec![6.0, 0.0, 1.0], 1e-6)),
            ..SolveConfig::default()
        };
        let out = solve_mip(&prob, &cfg);
        assert_eq!(out.stats.status, SolveStatus::Optimal);
        assert!(out.solution.is_some());
        if let Some(sol) = out.solution.as_ref() {
            assert!((sol.obj_value - (-4.0)).abs() < 1e-6);
            assert!(crate::solution::verify_original_solution(&prob, &sol.values).is_some());
        }
    }

    #[test]
    fn fbbt_tightens_initially_unbounded_var_so_indicator_linearizes_soundly() {
        // min -y + 4*z
        // y in [0, +inf), z in {0,1}
        // regular row: y <= 8
        // IF z == 0 => y <= 3
        // Optimal: z=1, y=8 => obj = -8 + 4 = -4 (vs z=0, y=3 => obj = -3).
        let prob = MipProblem::new(
            "ind_fbbt_bound".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                var("y", VarType::Continuous, 0.0, f64::INFINITY, -1.0),
                var("z", VarType::Binary, 0.0, 1.0, 4.0),
            ],
            vec![row(
                "cap",
                RowSense::Le,
                f64::NEG_INFINITY,
                8.0,
                &[(0, 1.0)],
            )],
        )
        .with_indicators(vec![IndicatorConstraint {
            row: row("ind1", RowSense::Le, f64::NEG_INFINITY, 3.0, &[(0, 1.0)]),
            bin_col: ColIdx(1),
            active_val: false,
        }]);

        let out = solve_mip(&prob, &SolveConfig::default());
        assert_eq!(out.stats.status, SolveStatus::Optimal);
        assert!(out.solution.is_some());
        if let Some(sol) = out.solution.as_ref() {
            assert!((sol.obj_value - (-4.0)).abs() < 1e-6);
            assert!((sol.values[0] - 8.0).abs() < 1e-6);
            assert!((sol.values[1] - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn unbounded_indicator_without_finite_activity_returns_unknown() {
        // y in [0, +inf), no regular upper bound, IF z == 1 => y <= 5.
        let prob = MipProblem::new(
            "ind_unbounded".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                var("y", VarType::Continuous, 0.0, f64::INFINITY, -1.0),
                var("z", VarType::Binary, 0.0, 1.0, 1.0),
            ],
            vec![],
        )
        .with_indicators(vec![IndicatorConstraint {
            row: row("ind_inf", RowSense::Le, f64::NEG_INFINITY, 5.0, &[(0, 1.0)]),
            bin_col: ColIdx(1),
            active_val: true,
        }]);

        assert!(matches!(
            linearize_indicators(&prob, None),
            IndicatorLinearization::Unsupported
        ));
        let out = solve_mip(&prob, &SolveConfig::default());
        assert_eq!(out.stats.status, SolveStatus::Unknown);
        assert!(out.solution.is_none());
    }

    #[test]
    fn handles_self_referencing_indicator_and_ge_sense() {
        // min x + 2*z, x in [0, 10], z in {0,1}
        // IF z == 1 => x + 2*z >= 7   (so z=1 => x >= 5, obj = 5 + 2 = 7)
        // IF z == 0 => x >= 8         (so z=0 => x >= 8, obj = 8)
        // Optimal: z=1, x=5, obj = 7.
        let prob = MipProblem::new(
            "ind_self_ge".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                var("x", VarType::Continuous, 0.0, 10.0, 1.0),
                var("z", VarType::Binary, 0.0, 1.0, 2.0),
            ],
            vec![],
        )
        .with_indicators(vec![
            IndicatorConstraint {
                row: row(
                    "g1",
                    RowSense::Ge,
                    7.0,
                    f64::INFINITY,
                    &[(0, 1.0), (1, 2.0)],
                ),
                bin_col: ColIdx(1),
                active_val: true,
            },
            IndicatorConstraint {
                row: row("g2", RowSense::Ge, 8.0, f64::INFINITY, &[(0, 1.0)]),
                bin_col: ColIdx(1),
                active_val: false,
            },
        ]);

        let cfg = SolveConfig {
            debug_solution: Some(DebugSolution::new(vec![5.0, 1.0], 1e-6)),
            ..SolveConfig::default()
        };
        let out = solve_mip(&prob, &cfg);
        assert_eq!(out.stats.status, SolveStatus::Optimal);
        assert!(out.solution.is_some());
        if let Some(sol) = out.solution.as_ref() {
            assert!((sol.obj_value - 7.0).abs() < 1e-6);
            assert!((sol.values[0] - 5.0).abs() < 1e-6);
            assert!((sol.values[1] - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn fixed_binary_indicator_promotes_even_with_unbounded_activity() {
        // z fixed to 1 (Integer in [1,1]), y in [0, +inf):
        // IF z == 1 => y <= 5 must activate directly without big-M.
        // min -y => optimal y = 5, obj = -5.
        let prob = MipProblem::new(
            "ind_fixed_bin".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                var("y", VarType::Continuous, 0.0, f64::INFINITY, -1.0),
                var("z", VarType::Integer, 1.0, 1.0, 0.0),
            ],
            vec![],
        )
        .with_indicators(vec![IndicatorConstraint {
            row: row("ind_fix", RowSense::Le, f64::NEG_INFINITY, 5.0, &[(0, 1.0)]),
            bin_col: ColIdx(1),
            active_val: true,
        }]);

        let out = solve_mip(&prob, &SolveConfig::default());
        assert_eq!(out.stats.status, SolveStatus::Optimal);
        assert!(out.solution.is_some());
        if let Some(sol) = out.solution.as_ref() {
            assert!((sol.obj_value - (-5.0)).abs() < 1e-6);
        }
    }

    #[test]
    fn ranged_and_empty_contradictory_indicators_solve_correctly() {
        // min -x - 5*z, x in [0, 10], z in {0,1}
        // IF z == 1 => 0 <= -1 (contradiction, forces z = 0!)
        // IF z == 0 => 3 <= x <= 7 (ranged row, so optimal x = 7, z = 0, obj = -7)
        let prob = MipProblem::new(
            "ind_ranged_empty".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                var("x", VarType::Continuous, 0.0, 10.0, -1.0),
                var("z", VarType::Binary, 0.0, 1.0, -5.0),
            ],
            vec![],
        )
        .with_indicators(vec![
            IndicatorConstraint {
                row: row("contra", RowSense::Le, f64::NEG_INFINITY, -1.0, &[]),
                bin_col: ColIdx(1),
                active_val: true,
            },
            IndicatorConstraint {
                row: row("ranged", RowSense::Le, 3.0, 7.0, &[(0, 1.0)]),
                bin_col: ColIdx(1),
                active_val: false,
            },
        ]);

        let cfg = SolveConfig {
            debug_solution: Some(DebugSolution::new(vec![7.0, 0.0], 1e-6)),
            ..SolveConfig::default()
        };
        let out = solve_mip(&prob, &cfg);
        assert_eq!(out.stats.status, SolveStatus::Optimal);
        assert!(out.solution.is_some());
        if let Some(sol) = out.solution.as_ref() {
            assert!((sol.obj_value - (-7.0)).abs() < 1e-6);
            assert!((sol.values[0] - 7.0).abs() < 1e-6);
            assert!((sol.values[1] - 0.0).abs() < 1e-6);
            assert!(crate::solution::verify_original_solution(&prob, &sol.values).is_some());
        }
    }
}
