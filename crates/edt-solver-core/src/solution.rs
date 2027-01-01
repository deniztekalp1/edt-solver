//! Original-space solution verification and reduced-space solution polishing.

use crate::arith::neumaier_add;
use crate::problem::{MipProblem, RowSense, VarType};

pub(crate) const INT_TOL: f64 = 1e-6;
pub(crate) const FEAS_TOL: f64 = 1e-6;
pub(crate) const BOUND_TOL: f64 = 1e-9;

#[inline]
fn bound_viol(lhs: f64, rhs: f64, skip: bool) -> f64 {
    if skip {
        0.0
    } else {
        let d = lhs - rhs;
        if d.is_nan() {
            f64::INFINITY
        } else {
            d.max(0.0)
        }
    }
}

/// Verifies a full original-space solution vector against the unmodified `MipProblem`.
#[must_use]
pub fn verify_original_solution(orig_problem: &MipProblem, values: &[f64]) -> Option<f64> {
    if values.len() != orig_problem.num_vars() {
        return None;
    }

    for (var, &val) in orig_problem.vars.iter().zip(values.iter()) {
        let lb_viol = bound_viol(var.lb, val, var.lb == f64::NEG_INFINITY);
        let ub_viol = bound_viol(val, var.ub, var.ub == f64::INFINITY);
        if !val.is_finite() || lb_viol.max(ub_viol) > FEAS_TOL {
            return None;
        }
        if matches!(var.var_type, VarType::Binary | VarType::Integer)
            && (val - val.round()).abs() > INT_TOL
        {
            return None;
        }
    }

    for row in &orig_problem.rows {
        if row.sense == RowSense::Free {
            continue;
        }
        let (mut sum, mut comp) = (0.0_f64, 0.0_f64);
        for (&col, &coeff) in row.cols.iter().zip(row.vals.iter()) {
            let x = values[col.as_usize()];
            if !coeff.is_finite() || !x.is_finite() || !neumaier_add(&mut sum, &mut comp, coeff * x)
            {
                return None;
            }
        }
        let act = sum + comp;
        let low_viol = bound_viol(row.lhs, act, row.lhs == f64::NEG_INFINITY);
        let high_viol = bound_viol(act, row.rhs, row.rhs == f64::INFINITY);
        if !act.is_finite() || low_viol.max(high_viol) > FEAS_TOL {
            return None;
        }
    }

    if !orig_problem.obj_offset.is_finite() {
        return None;
    }
    let (mut obj_sum, mut obj_comp) = (orig_problem.obj_offset, 0.0_f64);
    for (var, &val) in orig_problem.vars.iter().zip(values.iter()) {
        if !var.obj.is_finite() || !neumaier_add(&mut obj_sum, &mut obj_comp, var.obj * val) {
            return None;
        }
    }
    let obj = obj_sum + obj_comp;
    obj.is_finite().then_some(obj)
}

/// Cleans near-integer values to exact integers and clamps tiny bound noise.
pub fn polish_reduced_solution(reduced: &MipProblem, values: &mut [f64]) {
    for (var, val) in reduced.vars.iter().zip(values.iter_mut()) {
        if matches!(var.var_type, VarType::Binary | VarType::Integer) {
            let r = val.round();
            if (*val - r).abs() <= 1e-5 {
                *val = r;
            }
        }
        if var.lb.is_finite() && *val < var.lb && var.lb - *val <= 1e-6 {
            *val = var.lb;
        }
        if var.ub.is_finite() && *val > var.ub && *val - var.ub <= 1e-6 {
            *val = var.ub;
        }
    }
}
