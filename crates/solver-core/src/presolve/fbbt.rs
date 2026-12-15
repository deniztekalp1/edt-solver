//! FBBT, redundant row detection, binary coefficient tightening, dual locking, and parallel rows.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::state::{PassResult, PresolveState, compute_row_activity, implied_var_bounds};
use crate::presolve::{BOUND_TOL, FEAS_TOL};
use crate::problem::{ObjSense, VarType};
use std::collections::BTreeMap;

/// Runs Pass A (FBBT + redundancy) and Pass B (binary coefficient tightening) over all active rows.
pub(super) fn run_fbbt_and_coeff_tightening(
    st: &mut PresolveState<'_>,
    budget: Budget,
) -> PassResult {
    let mut changed = false;
    let cur_m = st.active_rows.len();

    for i in 0..cur_m {
        if i.is_multiple_of(1024) && budget.is_time_exceeded() {
            break;
        }
        if !st.active_rows[i] {
            continue;
        }
        let act = compute_row_activity(&st.row_cols[i], &st.row_vals[i], &st.lb, &st.ub);

        if (act.inf_min == 0 && act.fin_min > st.row_rhs[i] + FEAS_TOL)
            || (act.inf_max == 0 && act.fin_max < st.row_lhs[i] - FEAS_TOL)
        {
            return PassResult::Infeasible;
        }

        let lb_red =
            !st.row_lhs[i].is_finite() || (act.inf_min == 0 && act.fin_min >= st.row_lhs[i] - 1e-7);
        let ub_red =
            !st.row_rhs[i].is_finite() || (act.inf_max == 0 && act.fin_max <= st.row_rhs[i] + 1e-7);
        if lb_red && ub_red {
            st.active_rows[i] = false;
            st.stats.rows_removed += 1;
            changed = true;
            continue;
        }

        let lhs = st.row_lhs[i];
        let rhs = st.row_rhs[i];
        for idx in 0..st.row_cols[i].len() {
            let j = st.row_cols[i][idx];
            let a = st.row_vals[i][idx];
            if a.abs() <= 1e-9 {
                continue;
            }
            if let Some((eff_l, eff_u)) = implied_var_bounds(
                st.problem.vars[j].var_type,
                act,
                lhs,
                rhs,
                a,
                st.lb[j],
                st.ub[j],
            ) {
                if eff_l > eff_u + BOUND_TOL {
                    return PassResult::Infeasible;
                }
                if let Some(dbg) = st.debug_sol {
                    dbg.check_var_bound(ColIdx(j as u32), eff_l, eff_u, "presolve_fbbt");
                }
                st.lb[j] = eff_l;
                st.ub[j] = eff_u;
                st.stats.bounds_tightened += 1;
                changed = true;
            }
        }

        if tighten_binary_row_coeffs(st, i) {
            changed = true;
        }
    }

    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

fn tighten_binary_row_coeffs(st: &mut PresolveState<'_>, i: usize) -> bool {
    if !st.row_lhs[i].is_finite() && st.row_rhs[i].is_finite() {
        let act2 = compute_row_activity(&st.row_cols[i], &st.row_vals[i], &st.lb, &st.ub);
        if act2.inf_max != 0 {
            return false;
        }
        let mut row_changed = false;
        let mut cur_max = act2.fin_max;
        let mut cur_rhs = st.row_rhs[i];
        for idx in 0..st.row_cols[i].len() {
            let j = st.row_cols[i][idx];
            if st.problem.vars[j].var_type != VarType::Binary || (st.ub[j] - st.lb[j]).abs() < 0.5 {
                continue;
            }
            let a = st.row_vals[i][idx];
            if a > 1e-7 {
                let slack = cur_rhs - (cur_max - a);
                if slack > 1e-6 * (1.0 + cur_rhs.abs()) && slack < a - 1e-9 {
                    st.row_vals[i][idx] = a - slack;
                    cur_rhs -= slack;
                    cur_max -= slack;
                    st.stats.coeffs_tightened += 1;
                    row_changed = true;
                }
            } else if a < -1e-7 {
                let slack = cur_rhs - (cur_max + a);
                if slack > 1e-6 * (1.0 + cur_rhs.abs()) && slack < (-a) - 1e-9 {
                    st.row_vals[i][idx] = a + slack;
                    st.stats.coeffs_tightened += 1;
                    row_changed = true;
                }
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
        return row_changed;
    }

    if st.row_lhs[i].is_finite() && !st.row_rhs[i].is_finite() {
        let act2 = compute_row_activity(&st.row_cols[i], &st.row_vals[i], &st.lb, &st.ub);
        if act2.inf_min != 0 {
            return false;
        }
        let mut row_changed = false;
        let mut cur_min = act2.fin_min;
        let mut cur_lhs = st.row_lhs[i];
        for idx in 0..st.row_cols[i].len() {
            let j = st.row_cols[i][idx];
            if st.problem.vars[j].var_type != VarType::Binary || (st.ub[j] - st.lb[j]).abs() < 0.5 {
                continue;
            }
            let a = st.row_vals[i][idx];
            if a > 1e-7 {
                let slack = (cur_min + a) - cur_lhs;
                if slack > 1e-6 * (1.0 + cur_lhs.abs()) && slack < a - 1e-9 {
                    st.row_vals[i][idx] = a - slack;
                    st.stats.coeffs_tightened += 1;
                    row_changed = true;
                }
            } else if a < -1e-7 {
                let slack = (cur_min - a) - cur_lhs;
                if slack > 1e-6 * (1.0 + cur_lhs.abs()) && slack < (-a) - 1e-9 {
                    st.row_vals[i][idx] = a + slack;
                    cur_lhs += slack;
                    cur_min += slack;
                    st.stats.coeffs_tightened += 1;
                    row_changed = true;
                }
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
        return row_changed;
    }
    false
}

/// Pass C: Fixes unlocked variables strictly pushed by the objective toward a finite bound.
pub(super) fn apply_dual_locking(st: &mut PresolveState<'_>) -> bool {
    let n = st.num_vars();
    let mut down_locks = vec![0u32; n];
    let mut up_locks = vec![0u32; n];

    for i in 0..st.active_rows.len() {
        if !st.active_rows[i] {
            continue;
        }
        let has_lhs = st.row_lhs[i].is_finite();
        let has_rhs = st.row_rhs[i].is_finite();
        for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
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
        if down_locks[j] == 0 && c_min > 1e-9 && st.lb[j].is_finite() {
            if let Some(dbg) = st.debug_sol {
                dbg.check_var_bound(
                    ColIdx(j as u32),
                    st.lb[j],
                    st.lb[j],
                    "presolve_dual_lock_lb",
                );
            }
            st.ub[j] = st.lb[j];
            st.stats.bounds_tightened += 1;
            changed = true;
        } else if up_locks[j] == 0 && c_min < -1e-9 && st.ub[j].is_finite() {
            if let Some(dbg) = st.debug_sol {
                dbg.check_var_bound(
                    ColIdx(j as u32),
                    st.ub[j],
                    st.ub[j],
                    "presolve_dual_lock_ub",
                );
            }
            st.lb[j] = st.ub[j];
            st.stats.bounds_tightened += 1;
            changed = true;
        }
    }
    changed
}

struct ParallelRowSig {
    shift: f64,
    first_a: f64,
    key: Vec<(usize, i64)>,
    pairs: Vec<(usize, f64)>,
}

/// Pass D: Detects and merges parallel/duplicate rows with proportional unfixed coefficients.
pub(super) fn merge_parallel_rows(st: &mut PresolveState<'_>) -> PassResult {
    type RowKey = Vec<(usize, i64)>;
    type RowEntry = (usize, f64, f64, Vec<(usize, f64)>);
    let mut table: BTreeMap<RowKey, RowEntry> = BTreeMap::new();
    let mut changed = false;

    for i in 0..st.active_rows.len() {
        if !st.active_rows[i] {
            continue;
        }
        let Some(sig) = extract_parallel_row_sig(st, i) else {
            continue;
        };
        let ParallelRowSig {
            shift,
            first_a,
            key,
            pairs,
        } = sig;

        if let Some(&(rep, rep_first, rep_shift, ref rep_pairs)) = table.get(&key) {
            if !st.active_rows[rep] || rep_pairs.len() != pairs.len() {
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

            let (mapped_l, mapped_r) =
                map_row_bounds(st.row_lhs[i], st.row_rhs[i], shift, rep_shift, scale);
            st.row_lhs[rep] = st.row_lhs[rep].max(mapped_l);
            st.row_rhs[rep] = st.row_rhs[rep].min(mapped_r);
            if st.row_lhs[rep] > st.row_rhs[rep] + FEAS_TOL {
                return PassResult::Infeasible;
            }
            st.active_rows[i] = false;
            st.stats.rows_removed += 1;
            changed = true;
        } else {
            table.insert(key, (i, first_a, shift, pairs));
        }
    }

    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

fn extract_parallel_row_sig(st: &PresolveState<'_>, i: usize) -> Option<ParallelRowSig> {
    let mut pairs = Vec::new();
    let mut shift = 0.0_f64;
    for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
        if a.abs() <= 1e-13 {
            continue;
        }
        if st.is_fixed(j) {
            shift += a * f64::midpoint(st.lb[j], st.ub[j]);
        } else {
            pairs.push((j, a));
            if pairs.len() > 48 {
                return None;
            }
        }
    }
    if pairs.len() < 2 {
        return None;
    }
    pairs.sort_by_key(|&(c, _)| c);
    let first_a = pairs[0].1;
    if first_a.abs() <= 1e-12 {
        return None;
    }
    let key = pairs
        .iter()
        .map(|&(c, a)| (c, ((a / first_a).clamp(-1e9, 1e9) * 1e6).round() as i64))
        .collect();
    Some(ParallelRowSig {
        shift,
        first_a,
        key,
        pairs,
    })
}

fn map_row_bounds(lhs: f64, rhs: f64, shift: f64, rep_shift: f64, scale: f64) -> (f64, f64) {
    let eff_l = if lhs.is_finite() {
        lhs - shift
    } else {
        f64::NEG_INFINITY
    };
    let eff_r = if rhs.is_finite() {
        rhs - shift
    } else {
        f64::INFINITY
    };
    let map = |v: f64, inf_val: f64| {
        if v.is_finite() {
            v / scale + rep_shift
        } else {
            inf_val
        }
    };
    if scale > 0.0 {
        (map(eff_l, f64::NEG_INFINITY), map(eff_r, f64::INFINITY))
    } else {
        (map(eff_r, f64::NEG_INFINITY), map(eff_l, f64::INFINITY))
    }
}
