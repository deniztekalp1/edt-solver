//! Independent solution checker, `.sol` I/O, and MIPLIB `.solu` reference validator.

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use solver_core::problem::{MipProblem, ObjSense, RowSense, VarType};
use solver_core::solve::Solution;
use solver_core::stats::SolveStatus;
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
            failures.push(format!(
                "variable '{}' has non-finite value {val}",
                var.name
            ));
            continue;
        }
        let lb_viol = (var.lb - val).max(0.0);
        let ub_viol = (val - var.ub).max(0.0);
        let bviol = lb_viol.max(ub_viol);
        max_bound_viol = max_bound_viol.max(bviol);
        if bviol > tol.feasibility {
            failures.push(format!(
                "bound violation on '{}': val={val}, bounds=[{}, {}], viol={bviol:.3e}",
                var.name, var.lb, var.ub
            ));
        }

        if matches!(var.var_type, VarType::Binary | VarType::Integer) {
            let iviol = (val - val.round()).abs();
            max_int_viol = max_int_viol.max(iviol);
            if iviol > tol.integrality {
                failures.push(format!(
                    "integrality violation on '{}': val={val}, viol={iviol:.3e}",
                    var.name
                ));
            }
        }
    }

    for row in &problem.rows {
        if row.sense == RowSense::Free {
            continue;
        }
        let mut activity = 0.0_f64;
        for (&col, &coeff) in row.cols.iter().zip(row.vals.iter()) {
            if let Some(&x) = values.get(col.as_usize()) {
                activity += coeff * x;
            }
        }
        let low_viol = (row.lhs - activity).max(0.0);
        let high_viol = (activity - row.rhs).max(0.0);
        let rviol = low_viol.max(high_viol);
        max_row_viol = max_row_viol.max(rviol);
        if rviol > tol.feasibility {
            failures.push(format!(
                "row violation on '{}': activity={activity}, range=[{}, {}], viol={rviol:.3e}",
                row.name, row.lhs, row.rhs
            ));
        }
    }

    let computed_obj = problem.eval_obj(values);
    let mut obj_viol = 0.0_f64;
    if let Some(claimed) = claimed_obj {
        obj_viol = (computed_obj - claimed).abs();
        let allowed = tol
            .obj_abs
            .max(tol.obj_rel * computed_obj.abs().max(claimed.abs()));
        if obj_viol > allowed {
            failures.push(format!(
                "objective mismatch: claimed={claimed}, computed={computed_obj}, diff={obj_viol:.3e} > tol={allowed:.3e}"
            ));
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
                let bad = match sense {
                    ObjSense::Minimize => d > opt + slack(opt),
                    ObjSense::Maximize => d < opt - slack(opt),
                };
                if bad {
                    failures.push(format!("invalid dual bound {d} vs known optimal {opt}"));
                }
            }
            if let Some(p) = primal {
                let bad = match sense {
                    ObjSense::Minimize => p < opt - slack(opt),
                    ObjSense::Maximize => p > opt + slack(opt),
                };
                if bad {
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
                let bad = match sense {
                    ObjSense::Minimize => d > bks + slack(bks),
                    ObjSense::Maximize => d < bks - slack(bks),
                };
                if bad {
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
    use solver_core::ColIdx;
    use solver_core::problem::{ConstraintRow, Variable};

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
}
