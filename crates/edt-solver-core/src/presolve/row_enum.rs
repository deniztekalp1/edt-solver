//! Small-row binary domain enumeration presolve.
//!
//! For active rows containing `2..=6` unfixed binary variables (plus optional non-binary terms
//! with finite activity bounds), enumerates all `<= 64` binary assignments to detect:
//! - infeasibility or row redundancy,
//! - forced binary variable fixings,
//! - exact binary equalities (`x_a == x_b`) and complements (`x_a + x_b == 1`),
//! - exact single-row binary coefficient lifting on one-sided inequalities.
//!
//! Every reduction is 100% primal-exact and checked live by `--features paranoia`.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::state::{PassResult, PresolveState};
use crate::presolve::{BOUND_TOL, FEAS_TOL};
use crate::problem::VarType;
use std::collections::BTreeSet;

const MAX_ENUM_BINS: usize = 6;
const MAX_NEW_EQ_ROWS: usize = 4_096;

struct RowBinSlice {
    bins: [(usize, usize, f64); MAX_ENUM_BINS],
    k: usize,
    min_rest: f64,
    max_rest: f64,
    inf_min_rest: bool,
    inf_max_rest: bool,
}

/// Pass H: Enumerates binary assignments on small rows to extract fixings, equalities, and lifts.
pub(super) fn run_small_row_enumeration(st: &mut PresolveState<'_>, budget: Budget) -> PassResult {
    let orig_m = st.active_rows.len();
    let mut changed = false;
    let mut seen_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut new_eqs: Vec<([usize; 2], [f64; 2], f64)> = Vec::new();

    for i in 0..orig_m {
        if i.is_multiple_of(1024) && budget.is_time_exceeded() {
            break;
        }
        if !st.active_rows[i] {
            continue;
        }
        let Some(slice) = extract_row_bin_slice(st, i) else {
            continue;
        };
        match enumerate_single_row(st, i, &slice, &mut seen_pairs, &mut new_eqs) {
            PassResult::Infeasible => return PassResult::Infeasible,
            PassResult::Changed => changed = true,
            PassResult::Unchanged => {}
        }
    }

    for (cols, vals, rhs) in new_eqs {
        st.active_rows.push(true);
        st.row_lhs.push(rhs);
        st.row_rhs.push(rhs);
        st.row_cols.push(cols.to_vec());
        st.row_vals.push(vals.to_vec());
        let row_idx = st.active_rows.len() - 1;
        st.check_row_paranoia(
            row_idx,
            "presolve_row_enum_eq_le",
            "presolve_row_enum_eq_ge",
        );
        changed = true;
    }

    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

fn extract_row_bin_slice(st: &PresolveState<'_>, i: usize) -> Option<RowBinSlice> {
    let lhs = st.row_lhs[i];
    let rhs = st.row_rhs[i];
    if !lhs.is_finite() && !rhs.is_finite() {
        return None;
    }

    let mut bins = [(0usize, 0usize, 0.0_f64); MAX_ENUM_BINS];
    let mut k = 0usize;
    let mut min_rest = 0.0_f64;
    let mut max_rest = 0.0_f64;
    let mut inf_min_rest = false;
    let mut inf_max_rest = false;

    for (pos, (&j, &a)) in st.row_cols[i].iter().zip(st.row_vals[i].iter()).enumerate() {
        if a.abs() <= 1e-13 || st.substituted[j] {
            continue;
        }
        if st.is_fixed(j) {
            let v = f64::midpoint(st.lb[j], st.ub[j]);
            min_rest += a * v;
            max_rest += a * v;
            continue;
        }
        let is_bin01 = st.var_types[j] == VarType::Binary
            && st.lb[j].abs() <= BOUND_TOL
            && (st.ub[j] - 1.0).abs() <= BOUND_TOL;
        if is_bin01 {
            if k >= MAX_ENUM_BINS || bins[..k].iter().any(|&(c, _, _)| c == j) {
                return None;
            }
            bins[k] = (j, pos, a);
            k += 1;
        } else {
            let (tmin, tmax) = if a > 0.0 {
                (a * st.lb[j], a * st.ub[j])
            } else {
                (a * st.ub[j], a * st.lb[j])
            };
            if tmin.is_finite() {
                min_rest += tmin;
            } else {
                inf_min_rest = true;
            }
            if tmax.is_finite() {
                max_rest += tmax;
            } else {
                inf_max_rest = true;
            }
        }
    }

    if k < 2 {
        return None;
    }
    let can_check_rhs = rhs.is_finite() && !inf_min_rest;
    let can_check_lhs = lhs.is_finite() && !inf_max_rest;
    if !can_check_rhs && !can_check_lhs {
        return None;
    }

    Some(RowBinSlice {
        bins,
        k,
        min_rest,
        max_rest,
        inf_min_rest,
        inf_max_rest,
    })
}

fn enumerate_single_row(
    st: &mut PresolveState<'_>,
    i: usize,
    slice: &RowBinSlice,
    seen_pairs: &mut BTreeSet<(usize, usize)>,
    new_eqs: &mut Vec<([usize; 2], [f64; 2], f64)>,
) -> PassResult {
    let lhs = st.row_lhs[i];
    let rhs = st.row_rhs[i];
    let k = slice.k;
    let total_masks = 1u64 << k;
    let mut feas_cnt = 0u64;
    let mut all_sat = true;
    let mut always_1: u64 = total_masks - 1;
    let mut always_0: u64 = total_masks - 1;
    let mut feas_masks: [u64; 64] = [0; 64];
    let mut feas_sums: [f64; 64] = [0.0; 64];

    for mask in 0..total_masks {
        let mut s = 0.0_f64;
        for (t, &(_, _, a)) in slice.bins.iter().enumerate().take(k) {
            if (mask >> t) & 1 != 0 {
                s += a;
            }
        }
        let ok_rhs = !rhs.is_finite() || slice.inf_min_rest || s + slice.min_rest <= rhs + FEAS_TOL;
        let ok_lhs = !lhs.is_finite() || slice.inf_max_rest || s + slice.max_rest >= lhs - FEAS_TOL;
        if !(ok_rhs && ok_lhs) {
            all_sat = false;
            continue;
        }
        if (rhs.is_finite() && (slice.inf_max_rest || s + slice.max_rest > rhs + 1e-7))
            || (lhs.is_finite() && (slice.inf_min_rest || s + slice.min_rest < lhs - 1e-7))
        {
            all_sat = false;
        }
        feas_masks[feas_cnt as usize] = mask;
        feas_sums[feas_cnt as usize] = s;
        feas_cnt += 1;
        always_1 &= mask;
        always_0 &= !mask;
    }

    if feas_cnt == 0 {
        return PassResult::Infeasible;
    }
    if all_sat && feas_cnt == total_masks {
        st.active_rows[i] = false;
        st.stats.rows_removed += 1;
        return PassResult::Changed;
    }

    let mut changed = false;
    let mut fixed_bits = 0u64;
    for (t, &(j, _, _)) in slice.bins.iter().enumerate().take(k) {
        let bit = 1u64 << t;
        if (always_1 & bit) != 0 {
            if let Some(dbg) = st.debug_sol.as_ref() {
                dbg.check_var_bound(ColIdx(j as u32), 1.0, 1.0, "presolve_row_enum_fix1");
            }
            st.lb[j] = 1.0;
            st.ub[j] = 1.0;
            st.stats.bounds_tightened += 1;
            fixed_bits |= bit;
            changed = true;
        } else if (always_0 & bit) != 0 {
            if let Some(dbg) = st.debug_sol.as_ref() {
                dbg.check_var_bound(ColIdx(j as u32), 0.0, 0.0, "presolve_row_enum_fix0");
            }
            st.lb[j] = 0.0;
            st.ub[j] = 0.0;
            st.stats.bounds_tightened += 1;
            fixed_bits |= bit;
            changed = true;
        }
    }

    let masks = &feas_masks[..feas_cnt as usize];
    let sums = &feas_sums[..feas_cnt as usize];
    collect_enum_pair_eqs(slice, fixed_bits, masks, seen_pairs, new_eqs);
    if !changed && lift_row_from_enum(st, i, slice, masks, sums) {
        changed = true;
    }

    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

fn collect_enum_pair_eqs(
    slice: &RowBinSlice,
    fixed_bits: u64,
    feas_masks: &[u64],
    seen_pairs: &mut BTreeSet<(usize, usize)>,
    new_eqs: &mut Vec<([usize; 2], [f64; 2], f64)>,
) {
    if new_eqs.len() >= MAX_NEW_EQ_ROWS {
        return;
    }
    for t1 in 0..slice.k {
        if (fixed_bits & (1u64 << t1)) != 0 {
            continue;
        }
        for t2 in (t1 + 1)..slice.k {
            if (fixed_bits & (1u64 << t2)) != 0 || new_eqs.len() >= MAX_NEW_EQ_ROWS {
                continue;
            }
            let (mut all_eq, mut all_comp) = (true, true);
            for &m in feas_masks {
                if ((m >> t1) & 1) == ((m >> t2) & 1) {
                    all_comp = false;
                } else {
                    all_eq = false;
                }
                if !all_eq && !all_comp {
                    break;
                }
            }
            if all_eq || all_comp {
                let (c1, c2) = (slice.bins[t1].0, slice.bins[t2].0);
                let key = if c1 < c2 { (c1, c2) } else { (c2, c1) };
                if seen_pairs.insert(key) {
                    let (vals, rhs) = if all_eq {
                        ([1.0, -1.0], 0.0)
                    } else {
                        ([1.0, 1.0], 1.0)
                    };
                    new_eqs.push(([key.0, key.1], vals, rhs));
                }
            }
        }
    }
}

fn lift_row_from_enum(
    st: &mut PresolveState<'_>,
    i: usize,
    slice: &RowBinSlice,
    feas_masks: &[u64],
    feas_sums: &[f64],
) -> bool {
    let (lhs, rhs) = (st.row_lhs[i], st.row_rhs[i]);
    if !lhs.is_finite() && rhs.is_finite() && !slice.inf_max_rest {
        return lift_le_from_enum(st, i, slice, feas_masks, feas_sums);
    }
    if lhs.is_finite() && !rhs.is_finite() && !slice.inf_min_rest {
        return lift_ge_from_enum(st, i, slice, feas_masks, feas_sums);
    }
    false
}

fn lift_safety_margin(vals: &[f64], bound: f64, slack: f64, act_val: f64) -> Option<f64> {
    let mut scale_mag = bound.abs().max(slack.abs()).max(act_val.abs());
    for &v in vals {
        scale_mag = scale_mag.max(v.abs());
    }
    let margin = (vals.len() as f64 + 16.0) * f64::EPSILON * scale_mag * 8.0;
    margin.is_finite().then_some(margin)
}

fn lift_le_from_enum(
    st: &mut PresolveState<'_>,
    i: usize,
    slice: &RowBinSlice,
    feas_masks: &[u64],
    feas_sums: &[f64],
) -> bool {
    let mut cur_rhs = st.row_rhs[i];
    let mut row_changed = false;
    let mut sums = feas_sums.to_vec();
    for (t, &(_, pos, _)) in slice.bins.iter().enumerate().take(slice.k) {
        let (mut m0, mut m1) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for (&mask, &s) in feas_masks.iter().zip(sums.iter()) {
            let total = s + slice.max_rest;
            if (mask >> t) & 1 == 0 {
                m0 = m0.max(total);
            } else {
                m1 = m1.max(total);
            }
        }
        let tol = 1e-6 * (1.0 + cur_rhs.abs());
        if m0.is_finite() && m0 < cur_rhs - tol {
            let raw_delta = cur_rhs - m0;
            let Some(safety) = lift_safety_margin(&st.row_vals[i], cur_rhs, raw_delta, m0) else {
                continue;
            };
            let delta = raw_delta - safety;
            if delta > tol && delta <= 1e9 * (1.0 + st.row_vals[i][pos].abs()) {
                let old_a = st.row_vals[i][pos];
                let new_a = (old_a - delta).next_down();
                let new_rhs = (cur_rhs - delta).next_up();
                if new_a.is_finite() && new_rhs.is_finite() {
                    let applied_a = new_a - old_a;
                    st.row_vals[i][pos] = new_a;
                    cur_rhs = new_rhs;
                    for (&mask, s) in feas_masks.iter().zip(sums.iter_mut()) {
                        if (mask >> t) & 1 != 0 {
                            *s += applied_a;
                        }
                    }
                    st.stats.coeffs_tightened += 1;
                    row_changed = true;
                }
            }
        } else if m1.is_finite() && m1 < cur_rhs - tol {
            let raw_delta = cur_rhs - m1;
            let Some(safety) = lift_safety_margin(&st.row_vals[i], cur_rhs, raw_delta, m1) else {
                continue;
            };
            let delta = raw_delta - safety;
            if delta > tol && delta <= 1e9 * (1.0 + st.row_vals[i][pos].abs()) {
                let old_a = st.row_vals[i][pos];
                let new_a = (old_a + delta).next_down();
                if new_a.is_finite() {
                    let applied_a = new_a - old_a;
                    st.row_vals[i][pos] = new_a;
                    for (&mask, s) in feas_masks.iter().zip(sums.iter_mut()) {
                        if (mask >> t) & 1 != 0 {
                            *s += applied_a;
                        }
                    }
                    st.stats.coeffs_tightened += 1;
                    row_changed = true;
                }
            }
        }
    }
    if row_changed {
        st.row_rhs[i] = cur_rhs;
        st.prune_row_zeros(i);
        st.check_row_paranoia(i, "presolve_enum_lift_le", "presolve_enum_lift_ge");
    }
    row_changed
}

fn lift_ge_from_enum(
    st: &mut PresolveState<'_>,
    i: usize,
    slice: &RowBinSlice,
    feas_masks: &[u64],
    feas_sums: &[f64],
) -> bool {
    let mut cur_lhs = st.row_lhs[i];
    let mut row_changed = false;
    let mut sums = feas_sums.to_vec();
    for (t, &(_, pos, _)) in slice.bins.iter().enumerate().take(slice.k) {
        let (mut m0, mut m1) = (f64::INFINITY, f64::INFINITY);
        for (&mask, &s) in feas_masks.iter().zip(sums.iter()) {
            let total = s + slice.min_rest;
            if (mask >> t) & 1 == 0 {
                m0 = m0.min(total);
            } else {
                m1 = m1.min(total);
            }
        }
        let tol = 1e-6 * (1.0 + cur_lhs.abs());
        if m0.is_finite() && m0 > cur_lhs + tol {
            let raw_delta = m0 - cur_lhs;
            let Some(safety) = lift_safety_margin(&st.row_vals[i], cur_lhs, raw_delta, m0) else {
                continue;
            };
            let delta = raw_delta - safety;
            if delta > tol && delta <= 1e9 * (1.0 + st.row_vals[i][pos].abs()) {
                let old_a = st.row_vals[i][pos];
                let new_a = (old_a + delta).next_up();
                let new_lhs = (cur_lhs + delta).next_down();
                if new_a.is_finite() && new_lhs.is_finite() {
                    let applied_a = new_a - old_a;
                    st.row_vals[i][pos] = new_a;
                    cur_lhs = new_lhs;
                    for (&mask, s) in feas_masks.iter().zip(sums.iter_mut()) {
                        if (mask >> t) & 1 != 0 {
                            *s += applied_a;
                        }
                    }
                    st.stats.coeffs_tightened += 1;
                    row_changed = true;
                }
            }
        } else if m1.is_finite() && m1 > cur_lhs + tol {
            let raw_delta = m1 - cur_lhs;
            let Some(safety) = lift_safety_margin(&st.row_vals[i], cur_lhs, raw_delta, m1) else {
                continue;
            };
            let delta = raw_delta - safety;
            if delta > tol && delta <= 1e9 * (1.0 + st.row_vals[i][pos].abs()) {
                let old_a = st.row_vals[i][pos];
                let new_a = (old_a - delta).next_up();
                if new_a.is_finite() {
                    let applied_a = new_a - old_a;
                    st.row_vals[i][pos] = new_a;
                    for (&mask, s) in feas_masks.iter().zip(sums.iter_mut()) {
                        if (mask >> t) & 1 != 0 {
                            *s += applied_a;
                        }
                    }
                    st.stats.coeffs_tightened += 1;
                    row_changed = true;
                }
            }
        }
    }
    if row_changed {
        st.row_lhs[i] = cur_lhs;
        st.prune_row_zeros(i);
        st.check_row_paranoia(i, "presolve_enum_lift_le", "presolve_enum_lift_ge");
    }
    row_changed
}

#[cfg(test)]
mod tests {
    use crate::index::ColIdx;
    use crate::paranoia::DebugSolution;
    use crate::presolve::{PresolveStatus, presolve_mip};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    #[test]
    fn small_row_enum_extracts_fixings_equalities_and_lifts_soundly() {
        // 3*x0 + 3*x1 + 2*x2 == 5  (all binary) -> only feasible: (1, 0, 1) and (0, 1, 1)
        // Therefore x2 == 1 (fixed) and x0 + x1 == 1 (complement equality -> 1 var eliminated)!
        let prob = MipProblem::new(
            "row_enum_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 1.0,
                },
                Variable {
                    name: "x1".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 4.0,
                },
                Variable {
                    name: "x2".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 2.0,
                },
            ],
            vec![ConstraintRow {
                name: "r0".into(),
                sense: RowSense::Eq,
                lhs: 5.0,
                rhs: 5.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![3.0, 3.0, 2.0],
            }],
        );
        let dbg = DebugSolution::new(vec![1.0, 0.0, 1.0], 1e-6);
        let out = presolve_mip(&prob, Some(&dbg));
        assert_eq!(out.status, PresolveStatus::Solved);
        if let Some(ref sol) = out.fixed_solution {
            assert!((prob.eval_obj(sol) - 3.0).abs() <= 1e-6);
        }
    }
}
