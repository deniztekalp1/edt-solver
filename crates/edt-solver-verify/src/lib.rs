//! Independent solution checker, `.sol` I/O, and MIPLIB `.solu` reference validator.

use edt_solver_core::problem::{MipProblem, ObjSense, RowSense, VarType};
use edt_solver_core::solve::Solution;
use edt_solver_core::stats::SolveStatus;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use thiserror::Error;

/// MIPLIB 2017 standard tolerances (`solchecker` defaults).
#[derive(Debug, Clone, Copy)]
pub struct CheckTolerances {
    pub integrality: f64,
    pub feasibility: f64,
    pub obj_rel: f64,
    pub obj_abs: f64,
}

impl Default for CheckTolerances {
    fn default() -> Self {
        Self {
            integrality: 1e-6,
            feasibility: 1e-6,
            obj_rel: 1e-4,
            obj_abs: 1e-6,
        }
    }
}

/// Detailed verification report for a candidate solution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckReport {
    pub passed: bool,
    pub computed_obj: f64,
    pub claimed_obj: Option<f64>,
    pub max_bound_viol: f64,
    pub max_int_viol: f64,
    pub max_row_viol: f64,
    pub obj_viol: f64,
    pub failures: Vec<String>,
}

/// Reference status from a MIPLIB `.solu` file.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SoluStatus {
    Optimal(f64),
    BestKnown(f64),
    Infeasible,
    Unbounded,
    Unknown,
}

/// Errors while reading/writing `.sol` or `.solu` files.
#[derive(Debug, Error)]
pub enum VerifyError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("parse error on line {line}: {message}")]
    Parse { line: usize, message: String },
}

#[inline]
fn neumaier_add(sum: &mut f64, comp: &mut f64, term: f64) -> bool {
    if !term.is_finite() {
        return false;
    }
    let t = *sum + term;
    if !t.is_finite() {
        return false;
    }
    if sum.abs() >= term.abs() {
        *comp += (*sum - t) + term;
    } else {
        *comp += (term - t) + *sum;
    }
    *sum = t;
    comp.is_finite()
}

fn eval_row_activity_compensated(
    cols: &[edt_solver_core::ColIdx],
    vals: &[f64],
    values: &[f64],
) -> Option<f64> {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for (&col, &coeff) in cols.iter().zip(vals.iter()) {
        let &x = values.get(col.as_usize())?;
        if !x.is_finite() || !coeff.is_finite() {
            return None;
        }
        let term = coeff * x;
        if !neumaier_add(&mut sum, &mut comp, term) {
            return None;
        }
    }
    let total = sum + comp;
    total.is_finite().then_some(total)
}

fn eval_obj_compensated(problem: &MipProblem, values: &[f64]) -> Option<f64> {
    if !problem.obj_offset.is_finite() {
        return None;
    }
    let mut sum = problem.obj_offset;
    let mut comp = 0.0_f64;
    for (var, &val) in problem.vars.iter().zip(values.iter()) {
        if !val.is_finite() || !var.obj.is_finite() {
            return None;
        }
        let term = var.obj * val;
        if !neumaier_add(&mut sum, &mut comp, term) {
            return None;
        }
    }
    let total = sum + comp;
    total.is_finite().then_some(total)
}

#[inline]
fn within_tol(viol: f64, tol: f64) -> bool {
    viol.is_finite() && tol.is_finite() && viol <= tol
}

fn bound_diff_nonneg(lhs: f64, rhs: f64, skip: bool) -> f64 {
    if skip {
        return 0.0;
    }
    let diff = lhs - rhs;
    if diff.is_nan() {
        f64::INFINITY
    } else {
        diff.max(0.0)
    }
}

fn check_row_feasibility(
    row: &edt_solver_core::problem::ConstraintRow,
    values: &[f64],
    tol: CheckTolerances,
    label: Option<&str>,
    max_row_viol: &mut f64,
    failures: &mut Vec<String>,
) {
    if row.sense == RowSense::Free {
        return;
    }
    let prefix = label.unwrap_or("row");
    let Some(activity) = eval_row_activity_compensated(&row.cols, &row.vals, values) else {
        *max_row_viol = f64::INFINITY;
        failures.push(format!(
            "{prefix} '{}' has non-finite term or activity",
            row.name
        ));
        return;
    };
    let low_viol = bound_diff_nonneg(row.lhs, activity, row.lhs == f64::NEG_INFINITY);
    let high_viol = bound_diff_nonneg(activity, row.rhs, row.rhs == f64::INFINITY);
    let rviol = low_viol.max(high_viol);
    *max_row_viol = max_row_viol.max(rviol);
    if !within_tol(rviol, tol.feasibility) {
        failures.push(format!(
            "{prefix} violation on '{}': activity={activity}, range=[{}, {}], viol={rviol:.3e}",
            row.name, row.lhs, row.rhs
        ));
    }
}

struct ViolAcc<'a> {
    max_bound_viol: &'a mut f64,
    max_int_viol: &'a mut f64,
    max_row_viol: &'a mut f64,
    failures: &'a mut Vec<String>,
}

fn check_indicators(
    problem: &MipProblem,
    values: &[f64],
    tol: CheckTolerances,
    acc: &mut ViolAcc<'_>,
) {
    for ind in &problem.indicators {
        let Some(&bin_val) = values.get(ind.bin_col.as_usize()) else {
            *acc.max_row_viol = f64::INFINITY;
            acc.failures.push(format!(
                "indicator '{}' references out-of-range binary variable {:?}",
                ind.row.name, ind.bin_col
            ));
            continue;
        };
        if !bin_val.is_finite() {
            *acc.max_row_viol = f64::INFINITY;
            acc.failures.push(format!(
                "indicator '{}' binary variable has non-finite value {bin_val}",
                ind.row.name
            ));
            continue;
        }
        let bin_int_viol = (bin_val - bin_val.round()).abs();
        let bin_range_viol = (0.0 - bin_val).max(bin_val - 1.0).max(0.0);
        *acc.max_int_viol = acc.max_int_viol.max(bin_int_viol);
        *acc.max_bound_viol = acc.max_bound_viol.max(bin_range_viol);
        if !within_tol(bin_int_viol, tol.integrality)
            || !within_tol(bin_range_viol, tol.feasibility)
        {
            acc.failures.push(format!(
                "indicator '{}' binary variable is not 0/1: val={bin_val}",
                ind.row.name
            ));
        }
        let active = if ind.active_val {
            bin_val >= 0.5
        } else {
            bin_val <= 0.5
        };
        if active {
            check_row_feasibility(
                &ind.row,
                values,
                tol,
                Some("indicator row"),
                acc.max_row_viol,
                acc.failures,
            );
        }
    }
}

/// Checks a candidate solution directly against the original unmodified `MipProblem`.
#[must_use]
pub fn check_solution(
    problem: &MipProblem,
    values: &[f64],
    claimed_obj: Option<f64>,
    tol: CheckTolerances,
) -> CheckReport {
    let mut failures = Vec::new();
    let mut max_bound_viol = 0.0_f64;
    let mut max_int_viol = 0.0_f64;
    let mut max_row_viol = 0.0_f64;

    if values.len() != problem.num_vars() {
        failures.push(format!(
            "solution length {} != num_vars {}",
            values.len(),
            problem.num_vars()
        ));
    }

    for (var, &val) in problem.vars.iter().zip(values.iter()) {
        if !val.is_finite() {
            max_bound_viol = f64::INFINITY;
            failures.push(format!(
                "variable '{}' has non-finite value {val}",
                var.name
            ));
            continue;
        }
        let lb_viol = bound_diff_nonneg(var.lb, val, var.lb == f64::NEG_INFINITY);
        let ub_viol = bound_diff_nonneg(val, var.ub, var.ub == f64::INFINITY);
        let bviol = lb_viol.max(ub_viol);
        max_bound_viol = max_bound_viol.max(bviol);
        if !within_tol(bviol, tol.feasibility) {
            failures.push(format!(
                "bound violation on '{}': val={val}, bounds=[{}, {}], viol={bviol:.3e}",
                var.name, var.lb, var.ub
            ));
        }

        if matches!(var.var_type, VarType::Binary | VarType::Integer) {
            let iviol = (val - val.round()).abs();
            max_int_viol = max_int_viol.max(iviol);
            if !within_tol(iviol, tol.integrality) {
                failures.push(format!(
                    "integrality violation on '{}': val={val}, viol={iviol:.3e}",
                    var.name
                ));
            }
        }
    }

    for row in &problem.rows {
        check_row_feasibility(row, values, tol, None, &mut max_row_viol, &mut failures);
    }

    check_indicators(
        problem,
        values,
        tol,
        &mut ViolAcc {
            max_bound_viol: &mut max_bound_viol,
            max_int_viol: &mut max_int_viol,
            max_row_viol: &mut max_row_viol,
            failures: &mut failures,
        },
    );

    let computed_obj_opt = eval_obj_compensated(problem, values);
    let computed_obj = computed_obj_opt.unwrap_or(f64::NAN);
    let mut obj_viol = 0.0_f64;
    if computed_obj_opt.is_none() {
        obj_viol = f64::INFINITY;
        failures.push("computed objective is non-finite".to_string());
    }
    if let Some(claimed) = claimed_obj {
        if !claimed.is_finite() {
            obj_viol = f64::INFINITY;
            failures.push(format!("claimed objective is non-finite: {claimed}"));
        } else if let Some(comp) = computed_obj_opt {
            obj_viol = (comp - claimed).abs();
            let allowed = tol.obj_abs.max(tol.obj_rel * comp.abs().max(claimed.abs()));
            if !within_tol(obj_viol, allowed) {
                failures.push(format!(
                    "objective mismatch: claimed={claimed}, computed={comp}, diff={obj_viol:.3e} > tol={allowed:.3e}"
                ));
            }
        }
    }

    CheckReport {
        passed: failures.is_empty(),
        computed_obj,
        claimed_obj,
        max_bound_viol,
        max_int_viol,
        max_row_viol,
        obj_viol,
        failures,
    }
}

/// Checks solver dual bound and status against a MIPLIB `.solu` ground-truth entry.
#[must_use]
pub fn check_against_solu(
    sense: ObjSense,
    status: SolveStatus,
    primal: Option<f64>,
    dual: Option<f64>,
    solu: SoluStatus,
    tol: CheckTolerances,
) -> Vec<String> {
    let mut failures = Vec::new();
    let slack = |ref_val: f64| tol.obj_abs.max(tol.obj_rel * ref_val.abs().max(1.0));

    match solu {
        SoluStatus::Optimal(opt) => {
            if status == SolveStatus::Infeasible {
                failures.push(format!(
                    "claimed INFEASIBLE on known OPTIMAL instance ({opt})"
                ));
            }
            if let Some(d) = dual {
                let valid = match sense {
                    ObjSense::Minimize => d <= opt + slack(opt),
                    ObjSense::Maximize => d >= opt - slack(opt),
                };
                if d.is_nan() || !valid {
                    failures.push(format!("invalid dual bound {d} vs known optimal {opt}"));
                }
            }
            if let Some(p) = primal {
                let valid = match sense {
                    ObjSense::Minimize => p >= opt - slack(opt),
                    ObjSense::Maximize => p <= opt + slack(opt),
                };
                if !p.is_finite() || !valid {
                    failures.push(format!("impossible primal {p} beats known optimal {opt}"));
                }
            }
        }
        SoluStatus::BestKnown(bks) => {
            if status == SolveStatus::Infeasible {
                failures.push(format!(
                    "claimed INFEASIBLE on known feasible instance (BKS={bks})"
                ));
            }
            if let Some(d) = dual {
                let valid = match sense {
                    ObjSense::Minimize => d <= bks + slack(bks),
                    ObjSense::Maximize => d >= bks - slack(bks),
                };
                if d.is_nan() || !valid {
                    failures.push(format!(
                        "invalid dual bound {d} exceeds known feasible BKS {bks}"
                    ));
                }
            }
        }
        SoluStatus::Infeasible => {
            if primal.is_some() || status == SolveStatus::Optimal {
                failures.push("claimed feasible/optimal on known INFEASIBLE instance".to_string());
            }
        }
        SoluStatus::Unbounded | SoluStatus::Unknown => {}
    }

    failures
}

/// Writes a solution in MIPLIB `.sol` format (`=obj= <val>` followed by nonzero `<var> <val>`).
///
/// # Errors
/// Returns `VerifyError::Io` if writing fails.
pub fn write_sol_file(
    path: &Path,
    problem: &MipProblem,
    sol: &Solution,
) -> Result<(), VerifyError> {
    let mut writer = BufWriter::new(File::create(path)?);
    writeln!(writer, "=obj= {:.15e}", sol.obj_value)?;
    for (var, &val) in problem.vars.iter().zip(sol.values.iter()) {
        if val != 0.0 {
            writeln!(writer, "{} {:.15e}", var.name, val)?;
        }
    }
    writer.flush()?;
    Ok(())
}

/// Reads a MIPLIB `.sol` file into a dense vector aligned with `problem.vars` (unspecified vars = 0.0).
///
/// # Errors
/// Returns `VerifyError` on I/O or malformed lines.
pub fn read_sol_file(
    path: &Path,
    problem: &MipProblem,
) -> Result<(Option<f64>, Vec<f64>), VerifyError> {
    let reader = BufReader::new(File::open(path)?);
    let mut values = vec![0.0_f64; problem.num_vars()];
    let mut claimed_obj = None;

    for (zero_idx, line_res) in reader.lines().enumerate() {
        let line_no = zero_idx + 1;
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        if tokens.len() < 2 {
            continue;
        }
        if tokens[0] == "=obj=" {
            let val: f64 = tokens[1].parse().map_err(|_| VerifyError::Parse {
                line: line_no,
                message: format!("invalid =obj= float '{}'", tokens[1]),
            })?;
            claimed_obj = Some(val);
            continue;
        }
        if tokens[0].starts_with('=') {
            continue;
        }
        if let Some(col) = problem.col_by_name(tokens[0]) {
            let val: f64 = tokens[1].parse().map_err(|_| VerifyError::Parse {
                line: line_no,
                message: format!("invalid value '{}' for variable '{}'", tokens[1], tokens[0]),
            })?;
            values[col.as_usize()] = val;
        }
    }

    Ok((claimed_obj, values))
}

/// Parses a MIPLIB `.solu` reference file into a map of instance name -> `SoluStatus`.
///
/// # Errors
/// Returns `VerifyError` on I/O or malformed entries.
pub fn read_solu_file(path: &Path) -> Result<FxHashMap<String, SoluStatus>, VerifyError> {
    let reader = BufReader::new(File::open(path)?);
    let mut map = FxHashMap::default();
    for (zero_idx, line_res) in reader.lines().enumerate() {
        let line_no = zero_idx + 1;
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        if tokens.len() < 2 {
            continue;
        }
        let status = match tokens[0] {
            "=opt=" => {
                let raw = tokens.get(2).ok_or_else(|| VerifyError::Parse {
                    line: line_no,
                    message: "=opt= entry missing objective value".to_string(),
                })?;
                let v: f64 = raw.parse().map_err(|_| VerifyError::Parse {
                    line: line_no,
                    message: format!("invalid =opt= value '{raw}'"),
                })?;
                SoluStatus::Optimal(v)
            }
            "=best=" => {
                let raw = tokens.get(2).ok_or_else(|| VerifyError::Parse {
                    line: line_no,
                    message: "=best= entry missing objective value".to_string(),
                })?;
                let v: f64 = raw.parse().map_err(|_| VerifyError::Parse {
                    line: line_no,
                    message: format!("invalid =best= value '{raw}'"),
                })?;
                SoluStatus::BestKnown(v)
            }
            "=inf=" => SoluStatus::Infeasible,
            "=unbd=" => SoluStatus::Unbounded,
            _ => SoluStatus::Unknown,
        };
        map.insert(tokens[1].to_string(), status);
    }
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;
    use edt_solver_core::ColIdx;
    use edt_solver_core::problem::{ConstraintRow, Variable};

    #[test]
    fn catches_integrality_and_row_violations() {
        let prob = MipProblem::new(
            "t".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![Variable {
                name: "x".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 5.0,
            }],
            vec![ConstraintRow {
                name: "r1".to_string(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0)],
                vals: vec![1.0],
            }],
        );

        let ok = check_solution(&prob, &[1.0], Some(5.0), CheckTolerances::default());
        assert!(ok.passed);

        let frac = check_solution(&prob, &[0.5], Some(2.5), CheckTolerances::default());
        assert!(!frac.passed);
        assert!(frac.max_int_viol > 0.4);
        assert!(frac.max_row_viol > 0.4);
    }

    #[test]
    fn solu_validator_rejects_invalid_dual_bound() {
        let errs = check_against_solu(
            ObjSense::Minimize,
            SolveStatus::TimeLimit,
            None,
            Some(12.0),
            SoluStatus::Optimal(10.0),
            CheckTolerances::default(),
        );
        assert_eq!(errs.len(), 1);
    }

    #[test]
    fn rejects_nan_claimed_obj_with_feasible_values() {
        let prob = MipProblem::new(
            "nan_obj".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![Variable {
                name: "X".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 10.0,
                obj: 1.0,
            }],
            vec![],
        );
        let report = check_solution(&prob, &[0.0], Some(f64::NAN), CheckTolerances::default());
        assert!(
            !report.passed,
            "claimed =obj= NaN must fail verification, got passed=true"
        );
    }

    #[test]
    fn rejects_overflow_cancellation_to_nan_in_row() {
        // 1e308 * x - 1e308 * y >= 1 with x = y = 2 produces (+inf - inf = NaN).
        let prob = MipProblem::new(
            "overflow_nan".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: 0.0,
                },
                Variable {
                    name: "y".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: 0.0,
                },
            ],
            vec![ConstraintRow {
                name: "r_overflow".to_string(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1e308, -1e308],
            }],
        );
        let report = check_solution(&prob, &[2.0, 2.0], Some(0.0), CheckTolerances::default());
        assert!(
            !report.passed,
            "1e308*2 - 1e308*2 >= 1 overflow to NaN must fail verification"
        );
    }

    #[test]
    fn compensated_summation_detects_massive_cancellation_accurately() {
        // 1e16 * x + 1 * y - 1e16 * z <= 0.5 with x=1, y=1, z=1 has exact activity 1.0 > 0.5.
        // Naive left-to-right summation evaluates (1e16 + 1.0) - 1e16 = 0.0 <= 0.5 (false pass!).
        let prob = MipProblem::new(
            "cancellation".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 1e16,
                },
                Variable {
                    name: "y".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 1.0,
                },
                Variable {
                    name: "z".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1e16,
                },
            ],
            vec![ConstraintRow {
                name: "cancel".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 0.5,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![1e16, 1.0, -1e16],
            }],
        );
        let report = check_solution(
            &prob,
            &[1.0, 1.0, 1.0],
            Some(1.0),
            CheckTolerances::default(),
        );
        assert!(
            !report.passed,
            "exact activity 1e16 + 1 - 1e16 = 1.0 violates rhs 0.5"
        );
        assert!(
            (report.computed_obj - 1.0).abs() < 1e-9,
            "compensated objective should be 1.0, got {}",
            report.computed_obj
        );
    }

    #[test]
    fn rejects_inf_values_and_nan_sol_file_roundtrip() {
        let prob = MipProblem::new(
            "inf_test".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![Variable {
                name: "X".to_string(),
                var_type: VarType::Continuous,
                lb: f64::NEG_INFINITY,
                ub: f64::INFINITY,
                obj: 1.0,
            }],
            vec![],
        );
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let rep = check_solution(&prob, &[bad], Some(0.0), CheckTolerances::default());
            assert!(!rep.passed, "non-finite variable {bad} must fail");
            assert!(
                rep.max_bound_viol.is_infinite(),
                "non-finite variable {bad} must record infinite max_bound_viol"
            );
        }
        let rep_inf_obj = check_solution(
            &prob,
            &[0.0],
            Some(f64::INFINITY),
            CheckTolerances::default(),
        );
        assert!(!rep_inf_obj.passed, "infinite claimed obj must fail");

        let tmp = std::env::temp_dir().join("solver_verify_nan_obj_test.sol");
        let write_res = std::fs::write(&tmp, "=obj= NaN\nX 0\n");
        assert!(write_res.is_ok(), "write temp sol failed: {write_res:?}");
        let parsed = read_sol_file(&tmp, &prob);
        let _ = std::fs::remove_file(&tmp);
        assert!(parsed.is_ok(), "parse temp sol failed: {parsed:?}");
        if let Ok((claimed, vals)) = parsed {
            let rep = check_solution(&prob, &vals, claimed, CheckTolerances::default());
            assert!(
                !rep.passed,
                "=obj= NaN from .sol file must fail check_solution"
            );
        }
    }

    #[test]
    fn checks_active_and_inactive_indicator_constraints() {
        use edt_solver_core::problem::IndicatorConstraint;

        // x in [0, 10], z1 in {0,1}, z2 in {0,1}
        // IF z1 == 1 => x <= 3
        // IF z2 == 0 => x == 5
        let prob = MipProblem::new(
            "ind_check".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: 1.0,
                },
                Variable {
                    name: "z1".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 0.0,
                },
                Variable {
                    name: "z2".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 0.0,
                },
            ],
            vec![],
        )
        .with_indicators(vec![
            IndicatorConstraint {
                row: ConstraintRow {
                    name: "ind_le".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 3.0,
                    cols: vec![ColIdx(0)],
                    vals: vec![1.0],
                },
                bin_col: ColIdx(1),
                active_val: true,
            },
            IndicatorConstraint {
                row: ConstraintRow {
                    name: "ind_eq".to_string(),
                    sense: RowSense::Eq,
                    lhs: 5.0,
                    rhs: 5.0,
                    cols: vec![ColIdx(0)],
                    vals: vec![1.0],
                },
                bin_col: ColIdx(2),
                active_val: false,
            },
        ]);

        // z1=0 (inactive), z2=0 (active => x==5): x=5 passes!
        let ok1 = check_solution(
            &prob,
            &[5.0, 0.0, 0.0],
            Some(5.0),
            CheckTolerances::default(),
        );
        assert!(ok1.passed, "expected pass: {:?}", ok1.failures);

        // z1=1 (active => x<=3), z2=1 (inactive): x=3 passes!
        let ok2 = check_solution(
            &prob,
            &[3.0, 1.0, 1.0],
            Some(3.0),
            CheckTolerances::default(),
        );
        assert!(ok2.passed, "expected pass: {:?}", ok2.failures);

        // z1=1 (active => x<=3), z2=1 (inactive): x=4 violates ind_le by 1.0!
        let bad1 = check_solution(
            &prob,
            &[4.0, 1.0, 1.0],
            Some(4.0),
            CheckTolerances::default(),
        );
        assert!(!bad1.passed);
        assert!((bad1.max_row_viol - 1.0).abs() < 1e-12);

        // z1=0 (inactive), z2=0 (active => x==5): x=4 violates ind_eq by 1.0!
        let bad2 = check_solution(
            &prob,
            &[4.0, 0.0, 0.0],
            Some(4.0),
            CheckTolerances::default(),
        );
        assert!(!bad2.passed);
        assert!((bad2.max_row_viol - 1.0).abs() < 1e-12);
    }
}
