//! Dual-locking variable fixing and single-lock inequality tightening to equality.

use crate::budget::Budget;
use crate::presolve::BOUND_TOL;
use crate::presolve::exact_sum::ExactExpansion;
use crate::presolve::state::PresolveState;
use crate::presolve::substitutions::is_exact_int_row_pivot;
use crate::problem::{ObjSense, VarType};

pub(super) struct VarLocks {
    pub(super) down: Vec<u32>,
    pub(super) up: Vec<u32>,
    pub(super) down_row: Vec<u32>,
    pub(super) up_row: Vec<u32>,
}

pub(super) fn compute_var_locks(st: &PresolveState<'_>, budget: Budget) -> Option<VarLocks> {
    let n = st.num_vars();
    let mut down = vec![0u32; n];
    let mut up = vec![0u32; n];
    let mut down_row = vec![0u32; n];
    let mut up_row = vec![0u32; n];

    for i in 0..st.active_rows.len() {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return None;
        }
        if !st.active_rows[i] {
            continue;
        }
        let has_lhs = st.row_lhs[i].is_finite();
        let has_rhs = st.row_rhs[i].is_finite();
        let r_u32 = i as u32;
        for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
            if a > 0.0 {
                if has_rhs {
                    up[j] += 1;
                    up_row[j] = r_u32;
                }
                if has_lhs {
                    down[j] += 1;
                    down_row[j] = r_u32;
                }
            } else if a < 0.0 {
                if has_rhs {
                    down[j] += 1;
                    down_row[j] = r_u32;
                }
                if has_lhs {
                    up[j] += 1;
                    up_row[j] = r_u32;
                }
            }
        }
    }
    Some(VarLocks {
        down,
        up,
        down_row,
        up_row,
    })
}

/// Pass C: Dual-locking variable fixing for zero-lock variables with favorable or zero cost.
pub(super) fn apply_dual_locking(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    let Some(locks) = compute_var_locks(st, budget) else {
        return false;
    };
    let n = st.num_vars();
    let obj_sign = match st.problem.obj_sense {
        ObjSense::Minimize => 1.0,
        ObjSense::Maximize => -1.0,
    };

    let mut changed = false;
    for j in 0..n {
        if st.substituted[j] || (st.ub[j] - st.lb[j]).abs() <= BOUND_TOL {
            continue;
        }
        let c_min = obj_sign * st.work_obj[j];
        let fix_lb = locks.down[j] == 0 && st.lb[j].is_finite() && c_min >= 0.0;
        let fix_ub = !fix_lb && locks.up[j] == 0 && st.ub[j].is_finite() && c_min <= 0.0;
        if fix_lb {
            st.witness_fix_var(j, st.lb[j], "presolve_dual_lock_lb");
            st.ub[j] = st.lb[j];
            st.stats.bounds_tightened += 1;
            changed = true;
        } else if fix_ub {
            st.witness_fix_var(j, st.ub[j], "presolve_dual_lock_ub");
            st.lb[j] = st.ub[j];
            st.stats.bounds_tightened += 1;
            changed = true;
        }
    }
    if changed {
        st.verify_debug_witness("presolve_dual_locking");
    }
    changed
}

/// Pass C2 (dual-valid): If `x_j` has a single up-lock (resp. down-lock) row `r` with
/// favorable/zero cost `c_min <= 0` (resp. `c_min >= 0`), `r` implies `x_j <= ub[j]` (resp.
/// `>= lb[j]`), pushing `x_j` to equality on `r` preserves integrality, and either `r` has 2
/// unfixed variables or `x_j` has total degree 2 (guaranteeing immediate elimination), then `r`
/// is tightened to an equality. Simultaneous tightenings in one pass forbid any pivot `j_a` from
/// appearing in any other tightened row `r_b` (`a != b`), keeping every move independent.
pub(super) fn tighten_single_lock_rows_to_eq(st: &mut PresolveState<'_>, budget: Budget) -> bool {
    let Some(locks) = compute_var_locks(st, budget) else {
        return false;
    };
    let n = st.num_vars();
    let m = st.active_rows.len();
    let obj_sign = match st.problem.obj_sense {
        ObjSense::Minimize => 1.0,
        ObjSense::Maximize => -1.0,
    };
    let mut col_is_pivot = vec![false; n];
    let mut col_in_tightened = vec![false; n];
    let mut row_tightened = vec![false; m];
    let mut changed = false;

    for j in 0..n {
        if col_in_tightened[j] || st.substituted[j] || st.is_fixed(j) {
            continue;
        }
        let c_min = obj_sign * st.work_obj[j];
        let up_cand = (locks.up[j] == 1 && locks.down[j] >= 1 && c_min <= 0.0).then_some((
            locks.up_row[j] as usize,
            true,
            locks.down[j] == 1,
        ));
        let down_cand = (locks.down[j] == 1 && locks.up[j] >= 1 && c_min >= 0.0).then_some((
            locks.down_row[j] as usize,
            false,
            locks.up[j] == 1,
        ));
        let cands: [Option<(usize, bool, bool)>; 2] = match (up_cand, down_cand) {
            (Some(u), Some(d)) if st.row_cols[d.0].len() < st.row_cols[u.0].len() => {
                [Some(d), Some(u)]
            }
            (u, d) => [u, d],
        };
        let Some((r, _, _)) = cands.into_iter().flatten().find(|&(r, push_up, is_deg2)| {
            !row_tightened[r]
                && can_tighten_single_lock_row(st, r, j, push_up, is_deg2, &col_is_pivot)
        }) else {
            continue;
        };
        let bound = if st.row_rhs[r].is_finite() {
            st.row_lhs[r] = st.row_rhs[r];
            st.row_rhs[r]
        } else {
            st.row_rhs[r] = st.row_lhs[r];
            st.row_lhs[r]
        };
        st.witness_solve_row_for_col(r, j, bound, "presolve_single_lock_eq");
        st.check_row_paranoia(
            r,
            "presolve_single_lock_eq_le",
            "presolve_single_lock_eq_ge",
        );
        row_tightened[r] = true;
        col_is_pivot[j] = true;
        for &c in &st.row_cols[r] {
            col_in_tightened[c] = true;
        }
        changed = true;
    }
    if changed {
        st.verify_debug_witness("presolve_single_lock_eq");
    }
    changed
}

fn can_tighten_single_lock_row(
    st: &PresolveState<'_>,
    r: usize,
    j: usize,
    push_up: bool,
    is_deg2: bool,
    col_is_pivot: &[bool],
) -> bool {
    if !st.active_rows[r] || st.row_cols[r].len() < 2 || st.row_cols[r].len() > 256 {
        return false;
    }
    let has_lhs = st.row_lhs[r].is_finite();
    let has_rhs = st.row_rhs[r].is_finite();
    if has_lhs == has_rhs {
        return false;
    }
    let mut piv_pos = None;
    let mut piv_a = 0.0_f64;
    let mut unfixed = 0usize;
    for (p, (&c, &a)) in st.row_cols[r].iter().zip(st.row_vals[r].iter()).enumerate() {
        if col_is_pivot[c] {
            return false;
        }
        if a == 0.0 || st.substituted[c] || st.is_fixed(c) {
            continue;
        }
        unfixed += 1;
        if c == j {
            if piv_pos.is_some() {
                return false;
            }
            piv_pos = Some(p);
            piv_a = a;
        }
    }
    let Some(pos) = piv_pos else {
        return false;
    };
    if unfixed < 2 || (!is_deg2 && unfixed > 2) || piv_a.abs() < 1e-9 {
        return false;
    }
    let is_up_lock = (has_rhs && piv_a > 0.0) || (has_lhs && piv_a < 0.0);
    if is_up_lock != push_up {
        return false;
    }

    let bound = if has_rhs {
        st.row_rhs[r]
    } else {
        st.row_lhs[r]
    };
    let fav_bound = if push_up { st.ub[j] } else { st.lb[j] };
    let bound_ok = !fav_bound.is_finite()
        || single_lock_row_implies_favorable_bound_exact(st, r, j, has_rhs, bound, fav_bound);
    if !bound_ok {
        return false;
    }
    st.var_types[j] == VarType::Continuous || is_exact_int_row_pivot(st, r, pos, piv_a, bound)
}

/// Certifies with zero tolerance that in normalized row `d^T x <= rhs_norm`, pushing pivot `j`
/// to its favorable bound `fav_bound` always satisfies `d_j * fav_bound + min_{x_{-j}} d_{-j}^T x_{-j} >= rhs_norm`,
/// i.e. `rhs_norm - d_j * fav_bound - sum_{k != j} min(d_k * x_k) <= 0`.
fn single_lock_row_implies_favorable_bound_exact(
    st: &PresolveState<'_>,
    r: usize,
    j: usize,
    has_rhs: bool,
    bound: f64,
    fav_bound: f64,
) -> bool {
    let sign = if has_rhs { 1.0 } else { -1.0 };
    let mut exp = ExactExpansion::new();
    exp.add(sign * bound);
    for (&c, &a) in st.row_cols[r].iter().zip(st.row_vals[r].iter()) {
        if a == 0.0 {
            continue;
        }
        if st.substituted[c] {
            return false;
        }
        let d = sign * a;
        let x_val = if c == j {
            fav_bound
        } else if d > 0.0 {
            st.lb[c]
        } else {
            st.ub[c]
        };
        if !x_val.is_finite() {
            return false;
        }
        exp.add_prod(-d, x_val);
    }
    matches!(exp.exact_sign(), Some(-1 | 0))
}

#[cfg(test)]
mod tests {
    use crate::index::ColIdx;
    use crate::presolve::{PresolveStatus, presolve_mip};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::solve::{SolveConfig, solve_mip};

    #[test]
    fn single_lock_row_tightening_eliminates_binary_and_avoids_cycle() {
        let prob = MipProblem::new(
            "single_lock_bin".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 0.0,
                },
                Variable {
                    name: "x1".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 3.0,
                },
                Variable {
                    name: "y".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: -1.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "up".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "down".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(0), ColIdx(2)],
                    vals: vec![-10.0, 1.0],
                },
            ],
        );
        let pre = presolve_mip(&prob, None);
        assert!(
            pre.stats.vars_substituted >= 1,
            "single up-lock x0 must be substituted"
        );
        let out = solve_mip(&prob, &SolveConfig::default());
        assert!((out.stats.primal_bound.unwrap_or(f64::NAN) - (-10.0)).abs() < 1e-6);

        let cycle = MipProblem::new(
            "single_lock_cycle".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 5.0,
                    obj: 0.0,
                },
                Variable {
                    name: "x1".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 5.0,
                    obj: 0.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "c0".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, -1.0],
                },
                ConstraintRow {
                    name: "c1".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![-1.0, 1.0],
                },
            ],
        );
        let pre_c = presolve_mip(&cycle, None);
        assert_ne!(pre_c.status, PresolveStatus::Infeasible);
        let out_c = solve_mip(&cycle, &SolveConfig::default());
        assert_eq!(out_c.stats.primal_bound, Some(0.0));
    }

    #[test]
    fn single_lock_batch_shares_non_pivot_vars_soundly() {
        let batch = MipProblem::new(
            "single_lock_batch".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -3.0,
                },
                Variable {
                    name: "x1".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -2.0,
                },
                Variable {
                    name: "x2".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1.0,
                },
                Variable {
                    name: "y0".into(),
                    var_type: VarType::Integer,
                    lb: 0.0,
                    ub: 100.0,
                    obj: 0.0,
                },
                Variable {
                    name: "y1".into(),
                    var_type: VarType::Integer,
                    lb: 0.0,
                    ub: 100.0,
                    obj: 0.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "r0".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(3)],
                    vals: vec![1.0, 1.0, -1.0],
                },
                ConstraintRow {
                    name: "r1".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(0), ColIdx(2), ColIdx(4)],
                    vals: vec![1.0, 1.0, -1.0],
                },
                ConstraintRow {
                    name: "cap".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0,
                    cols: vec![ColIdx(3), ColIdx(4)],
                    vals: vec![1.0, 1.0],
                },
            ],
        );
        let pre_b = presolve_mip(&batch, None);
        assert!(
            pre_b.stats.vars_substituted >= 2,
            "both y0 and y1 must be substituted via batched single-lock tightening"
        );
        let out_b = solve_mip(&batch, &SolveConfig::default());
        assert!((out_b.stats.primal_bound.unwrap_or(f64::NAN) - (-2.0)).abs() < 1e-6);
    }
}
