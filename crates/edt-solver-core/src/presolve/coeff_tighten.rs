//! Binary and general integer coefficient tightening for one-sided linear constraints.

use crate::presolve::BOUND_TOL;
use crate::presolve::state::{PresolveState, RowActivity};
use crate::problem::VarType;

#[inline]
fn integer_bounds(st: &PresolveState<'_>, j: usize) -> Option<(f64, f64)> {
    if !matches!(st.var_types[j], VarType::Binary | VarType::Integer) {
        return None;
    }
    let l = st.lb[j];
    let u = st.ub[j];
    if !l.is_finite() || !u.is_finite() || u - l < 0.5 {
        return None;
    }
    let lr = l.round();
    let ur = u.round();
    if (l - lr).abs() > BOUND_TOL || (u - ur).abs() > BOUND_TOL || ur - lr < 0.5 {
        return None;
    }
    Some((lr, ur))
}

fn compute_row_abs_act(cols: &[usize], vals: &[f64], lb: &[f64], ub: &[f64], for_max: bool) -> f64 {
    let mut sum = 0.0_f64;
    for (&j, &a) in cols.iter().zip(vals.iter()) {
        if a == 0.0 {
            continue;
        }
        let term = if (a > 0.0) == for_max {
            a * ub[j]
        } else {
            a * lb[j]
        };
        sum += term.abs();
    }
    sum
}

#[inline]
fn check_gen_int_step_safe(
    row_len: usize,
    bounds: (f64, f64),
    vals: (f64, f64, f64, f64, f64),
    abs_act: f64,
    err_accum: f64,
) -> Option<f64> {
    let (lj, uj) = bounds;
    let (a, slack, cur_side, new_side, cur_act) = vals;
    let bound_mag = lj.abs().max(uj.abs());
    if bound_mag > 1e6 || !new_side.is_finite() || new_side.abs() > 1e12 {
        return None;
    }
    if slack <= 1e-6 * (1.0 + new_side.abs()) {
        return None;
    }
    let scale_mag = cur_side
        .abs()
        .max(cur_act.abs())
        .max(new_side.abs())
        .max(a.abs() * bound_mag)
        .max(abs_act);
    let step_err = (row_len as f64 + 8.0) * f64::EPSILON * scale_mag;
    if !step_err.is_finite() || err_accum + step_err > 1e-9 {
        return None;
    }
    Some(err_accum + step_err)
}

/// Tightens coefficients of binary and finite-bounded general integer variables in a `<=` row.
pub(super) fn tighten_le_row_coeffs(
    st: &mut PresolveState<'_>,
    i: usize,
    act: RowActivity,
) -> bool {
    if act.inf_max != 0 {
        return false;
    }
    let row_len = st.row_cols[i].len();
    let mut row_changed = false;
    let mut cur_max = act.fin_max;
    let mut cur_rhs = st.row_rhs[i];
    let mut abs_act: Option<f64> = None;
    let mut err_accum = 0.0_f64;

    let mut min_nz = 1.0_f64;
    for &v in &st.row_vals[i] {
        let av = v.abs();
        if av > 0.0 && av < min_nz {
            min_nz = av;
        }
    }
    let err_cap = 1e-9 * min_nz;
    if !err_cap.is_finite() || err_cap <= 0.0 {
        return false;
    }

    for idx in 0..row_len {
        let j = st.row_cols[i][idx];
        let Some((lj, uj)) = integer_bounds(st, j) else {
            continue;
        };
        let a = st.row_vals[i][idx];
        if a > 1e-7 {
            let slack = cur_rhs - (cur_max - a);
            if slack <= 1e-6 * (1.0 + cur_rhs.abs()) || slack >= a - 1e-9 {
                continue;
            }
            let new_rhs = cur_rhs - slack * uj;
            let new_max = cur_max - slack * uj;
            let aa = *abs_act.get_or_insert_with(|| {
                compute_row_abs_act(&st.row_cols[i], &st.row_vals[i], &st.lb, &st.ub, true)
            });
            let Some(next_err) = check_gen_int_step_safe(
                row_len,
                (lj, uj),
                (a, slack, cur_rhs, new_rhs, cur_max),
                aa,
                err_accum,
            ) else {
                continue;
            };
            if next_err > err_cap {
                continue;
            }
            err_accum = next_err;
            st.row_vals[i][idx] = a - slack;
            cur_rhs = new_rhs;
            cur_max = new_max;
            st.stats.coeffs_tightened += 1;
            row_changed = true;
        } else if a < -1e-7 {
            let slack = cur_rhs - (cur_max + a);
            if slack <= 1e-6 * (1.0 + cur_rhs.abs()) || slack >= (-a) - 1e-9 {
                continue;
            }
            let new_rhs = cur_rhs + slack * lj;
            let new_max = cur_max + slack * lj;
            let aa = *abs_act.get_or_insert_with(|| {
                compute_row_abs_act(&st.row_cols[i], &st.row_vals[i], &st.lb, &st.ub, true)
            });
            let Some(next_err) = check_gen_int_step_safe(
                row_len,
                (lj, uj),
                (a, slack, cur_rhs, new_rhs, cur_max),
                aa,
                err_accum,
            ) else {
                continue;
            };
            if next_err > err_cap {
                continue;
            }
            err_accum = next_err;
            st.row_vals[i][idx] = a + slack;
            cur_rhs = new_rhs;
            cur_max = new_max;
            st.stats.coeffs_tightened += 1;
            row_changed = true;
        }
    }
    if row_changed {
        st.row_rhs[i] = cur_rhs;
        st.check_row_paranoia(
            i,
            "presolve_coeff_tightening_le",
            "presolve_coeff_tightening_ge",
        );
    }
    row_changed
}

/// Tightens coefficients of binary and finite-bounded general integer variables in a `>=` row.
pub(super) fn tighten_ge_row_coeffs(
    st: &mut PresolveState<'_>,
    i: usize,
    act: RowActivity,
) -> bool {
    if act.inf_min != 0 {
        return false;
    }
    let row_len = st.row_cols[i].len();
    let mut row_changed = false;
    let mut cur_min = act.fin_min;
    let mut cur_lhs = st.row_lhs[i];
    let mut abs_act: Option<f64> = None;
    let mut err_accum = 0.0_f64;

    let mut min_nz = 1.0_f64;
    for &v in &st.row_vals[i] {
        let av = v.abs();
        if av > 0.0 && av < min_nz {
            min_nz = av;
        }
    }
    let err_cap = 1e-9 * min_nz;
    if !err_cap.is_finite() || err_cap <= 0.0 {
        return false;
    }

    for idx in 0..row_len {
        let j = st.row_cols[i][idx];
        let Some((lj, uj)) = integer_bounds(st, j) else {
            continue;
        };
        let a = st.row_vals[i][idx];
        if a > 1e-7 {
            let slack = (cur_min + a) - cur_lhs;
            if slack <= 1e-6 * (1.0 + cur_lhs.abs()) || slack >= a - 1e-9 {
                continue;
            }
            let new_lhs = cur_lhs - slack * lj;
            let new_min = cur_min - slack * lj;
            let aa = *abs_act.get_or_insert_with(|| {
                compute_row_abs_act(&st.row_cols[i], &st.row_vals[i], &st.lb, &st.ub, false)
            });
            let Some(next_err) = check_gen_int_step_safe(
                row_len,
                (lj, uj),
                (a, slack, cur_lhs, new_lhs, cur_min),
                aa,
                err_accum,
            ) else {
                continue;
            };
            if next_err > err_cap {
                continue;
            }
            err_accum = next_err;
            st.row_vals[i][idx] = a - slack;
            cur_lhs = new_lhs;
            cur_min = new_min;
            st.stats.coeffs_tightened += 1;
            row_changed = true;
        } else if a < -1e-7 {
            let slack = (cur_min - a) - cur_lhs;
            if slack <= 1e-6 * (1.0 + cur_lhs.abs()) || slack >= (-a) - 1e-9 {
                continue;
            }
            let new_lhs = cur_lhs + slack * uj;
            let new_min = cur_min + slack * uj;
            let aa = *abs_act.get_or_insert_with(|| {
                compute_row_abs_act(&st.row_cols[i], &st.row_vals[i], &st.lb, &st.ub, false)
            });
            let Some(next_err) = check_gen_int_step_safe(
                row_len,
                (lj, uj),
                (a, slack, cur_lhs, new_lhs, cur_min),
                aa,
                err_accum,
            ) else {
                continue;
            };
            if next_err > err_cap {
                continue;
            }
            err_accum = next_err;
            st.row_vals[i][idx] = a + slack;
            cur_lhs = new_lhs;
            cur_min = new_min;
            st.stats.coeffs_tightened += 1;
            row_changed = true;
        }
    }
    if row_changed {
        st.row_lhs[i] = cur_lhs;
        st.check_row_paranoia(
            i,
            "presolve_coeff_tightening_le",
            "presolve_coeff_tightening_ge",
        );
    }
    row_changed
}

#[cfg(test)]
mod tests {
    use crate::budget::Budget;
    use crate::index::ColIdx;
    use crate::paranoia::DebugSolution;
    use crate::presolve::coeff_tighten::{tighten_ge_row_coeffs, tighten_le_row_coeffs};
    use crate::presolve::state::{PresolveState, compute_row_activity};
    use crate::presolve::{PresolveStatus, presolve_mip};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::solve::{SolveConfig, solve_mip};
    use crate::stats::SolveStatus;

    fn eval_row(cols: &[usize], vals: &[f64], pt: &[f64]) -> f64 {
        cols.iter().zip(vals.iter()).map(|(&c, &a)| a * pt[c]).sum()
    }

    struct GenIntCase {
        name: &'static str,
        sense: RowSense,
        b0: (f64, f64),
        b1: (f64, f64),
        coeffs: (f64, f64),
        side: f64,
    }

    fn build_gen_int_problem(c: &GenIntCase, lhs: f64, rhs: f64) -> MipProblem {
        MipProblem::new(
            c.name.into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".into(),
                    var_type: VarType::Integer,
                    lb: c.b0.0,
                    ub: c.b0.1,
                    obj: -1.0,
                },
                Variable {
                    name: "x1".into(),
                    var_type: VarType::Integer,
                    lb: c.b1.0,
                    ub: c.b1.1,
                    obj: 1.0,
                },
            ],
            vec![ConstraintRow {
                name: "r0".into(),
                sense: c.sense,
                lhs,
                rhs,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![c.coeffs.0, c.coeffs.1],
            }],
        )
    }

    fn verify_gen_int_case(c: &GenIntCase) {
        let (lhs, rhs) = match c.sense {
            RowSense::Le => (f64::NEG_INFINITY, c.side),
            RowSense::Ge => (c.side, f64::INFINITY),
            _ => return,
        };
        let (l0, u0) = c.b0;
        let (l1, u1) = c.b1;
        let (a0, a1) = c.coeffs;
        let prob = build_gen_int_problem(c, lhs, rhs);

        let mut feasible_pts = Vec::new();
        let mut infeasible_pts = Vec::new();
        for x0 in (l0 as i32)..=(u0 as i32) {
            for x1 in (l1 as i32)..=(u1 as i32) {
                let pt = [f64::from(x0), f64::from(x1)];
                let v = a0 * pt[0] + a1 * pt[1];
                if v >= lhs - 1e-9 && v <= rhs + 1e-9 {
                    feasible_pts.push(pt);
                } else {
                    infeasible_pts.push(pt);
                }
            }
        }
        assert!(!feasible_pts.is_empty(), "{}: need feasible points", c.name);
        assert!(
            !infeasible_pts.is_empty(),
            "{}: need infeasible points",
            c.name
        );

        for &pt in &feasible_pts {
            let dbg = DebugSolution::new(pt.to_vec(), 1e-6);
            let init = PresolveState::init(&prob, Some(&dbg));
            assert!(init.is_ok(), "{}: init unexpectedly failed", c.name);
            if let Ok(mut st) = init {
                let act = compute_row_activity(&st.row_cols[0], &st.row_vals[0], &st.lb, &st.ub);
                let tightened = match c.sense {
                    RowSense::Le => tighten_le_row_coeffs(&mut st, 0, act),
                    RowSense::Ge => tighten_ge_row_coeffs(&mut st, 0, act),
                    _ => false,
                };
                assert!(tightened, "{}: expected coefficient tightening", c.name);
                assert!(
                    st.row_vals[0][0].abs() < a0.abs() - 1.0,
                    "{}: expected |a0| to shrink from {a0}, got {}",
                    c.name,
                    st.row_vals[0][0]
                );
                for &fpt in &feasible_pts {
                    let v = eval_row(&st.row_cols[0], &st.row_vals[0], &fpt);
                    assert!(
                        v >= st.row_lhs[0] - 1e-9 && v <= st.row_rhs[0] + 1e-9,
                        "{}: feasible pt {fpt:?} cut off",
                        c.name
                    );
                }
                for &ipt in &infeasible_pts {
                    let v = eval_row(&st.row_cols[0], &st.row_vals[0], &ipt);
                    assert!(
                        v < st.row_lhs[0] - 1e-9 || v > st.row_rhs[0] + 1e-9,
                        "{}: infeasible pt {ipt:?} became feasible",
                        c.name
                    );
                }
            }
        }

        let best_obj = feasible_pts
            .iter()
            .map(|p| -p[0] + p[1])
            .fold(f64::INFINITY, f64::min);
        let out = solve_mip(&prob, &SolveConfig::default());
        assert_eq!(out.stats.status, SolveStatus::Optimal, "{}", c.name);
        assert!(
            (out.stats.primal_bound.unwrap_or(f64::NAN) - best_obj).abs() < 1e-6,
            "{}: expected opt {best_obj}, got {:?}",
            c.name,
            out.stats.primal_bound
        );
    }

    #[test]
    fn general_integer_coeff_tightening_exhaustive_all_four_cases() {
        let cases = [
            GenIntCase {
                name: "le_pos",
                sense: RowSense::Le,
                b0: (1.0, 4.0),
                b1: (0.0, 2.0),
                coeffs: (5.0, 2.0),
                side: 22.0,
            },
            GenIntCase {
                name: "le_neg",
                sense: RowSense::Le,
                b0: (-3.0, 2.0),
                b1: (0.0, 2.0),
                coeffs: (-5.0, 2.0),
                side: 17.0,
            },
            GenIntCase {
                name: "ge_pos",
                sense: RowSense::Ge,
                b0: (2.0, 5.0),
                b1: (-1.0, 1.0),
                coeffs: (5.0, 2.0),
                side: 10.0,
            },
            GenIntCase {
                name: "ge_neg",
                sense: RowSense::Ge,
                b0: (-1.0, 3.0),
                b1: (0.0, 2.0),
                coeffs: (-5.0, 2.0),
                side: -13.0,
            },
        ];
        for c in &cases {
            verify_gen_int_case(c);
        }
        let _ = Budget::unbounded();
    }

    #[test]
    fn general_integer_coeff_tightening_skips_huge_bounds_safely() {
        // Huge upper bound 1e9: shifting rhs by slack * 1e9 would lose precision.
        // Ensure tightening is skipped and exact feasible solution at x0 = 1e9 is preserved.
        let prob = MipProblem::new(
            "huge_int_bound".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".into(),
                    var_type: VarType::Integer,
                    lb: 0.0,
                    ub: 1e9,
                    obj: -1.0,
                },
                Variable {
                    name: "x1".into(),
                    var_type: VarType::Integer,
                    lb: 0.0,
                    ub: 2.0,
                    obj: -1.0,
                },
            ],
            vec![ConstraintRow {
                name: "r0".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 5e9 + 2.0,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![5.0, 2.0],
            }],
        );
        let dbg = DebugSolution::new(vec![1e9, 1.0], 1e-6);
        let pre = presolve_mip(&prob, Some(&dbg));
        assert_ne!(pre.status, PresolveStatus::Infeasible);
        assert_eq!(
            pre.stats.coeffs_tightened, 0,
            "huge-bound integer coeff tightening must be skipped"
        );
    }
}
