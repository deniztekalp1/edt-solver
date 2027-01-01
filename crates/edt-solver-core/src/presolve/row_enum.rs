//! Small-row binary domain enumeration and unbounded GF(2) XOR/Parity Gauss-Jordan RREF presolve.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::state::{PassResult, PresolveState};
use crate::presolve::{BOUND_TOL, FEAS_TOL};
use crate::problem::VarType;
use std::collections::BTreeSet;

const MAX_ENUM_BINS: usize = 6;
const MAX_NEW_EQ_ROWS: usize = 4_096;
const MAX_GF2_COLS: usize = 4_096;
const MAX_GF2_ROWS: usize = 4_096;
const MAX_GF2_NEW_EQ_ROWS: usize = 256;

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
    let mut new_eqs: Vec<(usize, usize, bool)> = Vec::new();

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
        if !enumerate_single_row(st, i, &slice, &mut seen_pairs, &mut new_eqs).fold(&mut changed) {
            return PassResult::Infeasible;
        }
    }
    for (c0, c1, complement) in new_eqs {
        st.add_binary_eq_row(
            c0,
            c1,
            complement,
            "presolve_row_enum_eq_le",
            "presolve_row_enum_eq_ge",
        );
        changed = true;
    }
    PassResult::from_bool(changed)
}

fn extract_row_bin_slice(st: &PresolveState<'_>, i: usize) -> Option<RowBinSlice> {
    let (lhs, rhs) = (st.row_lhs[i], st.row_rhs[i]);
    if !lhs.is_finite() && !rhs.is_finite() {
        return None;
    }
    let (mut bins, mut k) = ([(0usize, 0usize, 0.0_f64); MAX_ENUM_BINS], 0usize);
    let (mut min_rest, mut max_rest, mut inf_min_rest, mut inf_max_rest) = (0.0, 0.0, false, false);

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
    let can_check = (rhs.is_finite() && !inf_min_rest) || (lhs.is_finite() && !inf_max_rest);
    (k >= 2 && can_check).then_some(RowBinSlice {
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
    new_eqs: &mut Vec<(usize, usize, bool)>,
) -> PassResult {
    let (lhs, rhs, k) = (st.row_lhs[i], st.row_rhs[i], slice.k);
    let total_masks = 1u64 << k;
    let (mut feas_cnt, mut all_sat) = (0u64, true);
    let (mut always_1, mut always_0) = (total_masks - 1, total_masks - 1);
    let (mut feas_masks, mut feas_sums) = ([0u64; 64], [0.0_f64; 64]);

    for mask in 0..total_masks {
        let s: f64 = slice.bins[..k]
            .iter()
            .enumerate()
            .filter_map(|(t, &(_, _, a))| (((mask >> t) & 1) != 0).then_some(a))
            .sum();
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

    let (mut changed, mut fixed_bits) = (false, 0u64);
    for (t, &(j, _, _)) in slice.bins[..k].iter().enumerate() {
        let bit = 1u64 << t;
        let fix_val = if (always_1 & bit) != 0 {
            Some((1.0, "presolve_row_enum_fix1"))
        } else if (always_0 & bit) != 0 {
            Some((0.0, "presolve_row_enum_fix0"))
        } else {
            None
        };
        if let Some((v, lbl)) = fix_val {
            if let Some(dbg) = st.debug_sol.as_ref() {
                dbg.check_var_bound(ColIdx(j as u32), v, v, lbl);
            }
            st.lb[j] = v;
            st.ub[j] = v;
            st.stats.bounds_tightened += 1;
            fixed_bits |= bit;
            changed = true;
        }
    }

    let masks = &feas_masks[..feas_cnt as usize];
    let sums = &feas_sums[..feas_cnt as usize];
    collect_enum_pair_eqs(slice, fixed_bits, masks, seen_pairs, new_eqs);
    if !changed {
        let is_le = !lhs.is_finite() && rhs.is_finite() && !slice.inf_max_rest;
        let is_ge = lhs.is_finite() && !rhs.is_finite() && !slice.inf_min_rest;
        if (is_le || is_ge) && lift_one_sided_from_enum(st, i, slice, masks, sums, is_le) {
            changed = true;
        }
    }
    PassResult::from_bool(changed)
}

fn collect_enum_pair_eqs(
    slice: &RowBinSlice,
    fixed_bits: u64,
    feas_masks: &[u64],
    seen_pairs: &mut BTreeSet<(usize, usize)>,
    new_eqs: &mut Vec<(usize, usize, bool)>,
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
                    new_eqs.push((key.0, key.1, !all_eq));
                }
            }
        }
    }
}

fn lift_safety_margin(vals: &[f64], bound: f64, slack: f64, act_val: f64) -> Option<f64> {
    let scale_mag = vals.iter().fold(
        bound.abs().max(slack.abs()).max(act_val.abs()),
        |acc, &v| acc.max(v.abs()),
    );
    let margin = (vals.len() as f64 + 16.0) * f64::EPSILON * scale_mag * 8.0;
    margin.is_finite().then_some(margin)
}

fn lift_one_sided_from_enum(
    st: &mut PresolveState<'_>,
    i: usize,
    slice: &RowBinSlice,
    feas_masks: &[u64],
    feas_sums: &[f64],
    is_le: bool,
) -> bool {
    let (mut cur_bound, rest, sign) = if is_le {
        (st.row_rhs[i], slice.max_rest, 1.0_f64)
    } else {
        (st.row_lhs[i], slice.min_rest, -1.0_f64)
    };
    let mut row_changed = false;
    let mut sums = feas_sums.to_vec();
    for (t, &(_, pos, _)) in slice.bins[..slice.k].iter().enumerate() {
        let init = if is_le {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
        let (mut m0, mut m1) = (init, init);
        for (&mask, &s) in feas_masks.iter().zip(sums.iter()) {
            let total = s + rest;
            let dst = if (mask >> t) & 1 == 0 {
                &mut m0
            } else {
                &mut m1
            };
            *dst = if is_le {
                dst.max(total)
            } else {
                dst.min(total)
            };
        }
        let tol = 1e-6 * (1.0 + cur_bound.abs());
        let chosen = if m0.is_finite() && sign * (cur_bound - m0) > tol {
            Some((true, m0, sign * (cur_bound - m0)))
        } else if m1.is_finite() && sign * (cur_bound - m1) > tol {
            Some((false, m1, sign * (cur_bound - m1)))
        } else {
            None
        };
        let Some((lift_zero, act_m, raw_delta)) = chosen else {
            continue;
        };
        let Some(safety) = lift_safety_margin(&st.row_vals[i], cur_bound, raw_delta, act_m) else {
            continue;
        };
        let delta = raw_delta - safety;
        let old_a = st.row_vals[i][pos];
        if delta <= tol || delta > 1e9 * (1.0 + old_a.abs()) {
            continue;
        }
        let delta_a = if lift_zero {
            -sign * delta
        } else {
            sign * delta
        };
        let new_a = if is_le {
            (old_a + delta_a).next_down()
        } else {
            (old_a + delta_a).next_up()
        };
        let new_bound = if !lift_zero {
            cur_bound
        } else if is_le {
            (cur_bound - delta).next_up()
        } else {
            (cur_bound + delta).next_down()
        };
        if new_a.is_finite() && new_bound.is_finite() {
            let applied_a = new_a - old_a;
            st.row_vals[i][pos] = new_a;
            cur_bound = new_bound;
            for (&mask, s) in feas_masks.iter().zip(sums.iter_mut()) {
                if (mask >> t) & 1 != 0 {
                    *s += applied_a;
                }
            }
            st.stats.coeffs_tightened += 1;
            row_changed = true;
        }
    }
    if row_changed {
        if is_le {
            st.row_rhs[i] = cur_bound;
        } else {
            st.row_lhs[i] = cur_bound;
        }
        st.prune_row_zeros(i);
        st.check_row_paranoia(i, "presolve_enum_lift_le", "presolve_enum_lift_ge");
    }
    row_changed
}

struct Gf2System {
    parsed_rows: Vec<(Vec<usize>, bool)>,
    col_to_gf2: Vec<Option<usize>>,
    gf2_to_col: Vec<usize>,
}

/// Unbounded GF(2) XOR/Parity presolve over pure-integer equality rows `sum a_j x_j = b`.
pub(super) fn run_gf2_parity_presolve(st: &mut PresolveState<'_>) -> PassResult {
    if st.num_vars() == 0 || st.active_rows.is_empty() {
        return PassResult::Unchanged;
    }
    let system = match extract_gf2_system(st) {
        Ok(Some(sys)) => sys,
        Ok(None) => return PassResult::Unchanged,
        Err(()) => return PassResult::Infeasible,
    };
    let (mat, rhs_bits) = solve_gf2_rref(&system);
    apply_gf2_deductions(st, &system.gf2_to_col, &mat, &rhs_bits)
}

fn extract_gf2_system(st: &PresolveState<'_>) -> Result<Option<Gf2System>, ()> {
    let mut parsed_rows = Vec::new();
    let mut col_to_gf2 = vec![None; st.num_vars()];
    let mut gf2_to_col = Vec::new();

    for i in 0..st.active_rows.len() {
        if !st.is_eq_row(i, 1e-9) {
            continue;
        }
        let b = st.row_rhs[i];
        if b.abs() > 1e12 || (b - b.round()).abs() > 1e-9 {
            continue;
        }
        let Some((dedup_odd, rhs_odd)) = extract_row_parity(st, i, b) else {
            continue;
        };
        if dedup_odd.is_empty() {
            if rhs_odd {
                return Err(());
            }
            continue;
        }
        for &c in &dedup_odd {
            if col_to_gf2[c].is_none() {
                if gf2_to_col.len() >= MAX_GF2_COLS {
                    return Ok(None);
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
    Ok(
        (parsed_rows.len() >= 2 && !gf2_to_col.is_empty()).then_some(Gf2System {
            parsed_rows,
            col_to_gf2,
            gf2_to_col,
        }),
    )
}

fn extract_row_parity(st: &PresolveState<'_>, i: usize, b: f64) -> Option<(Vec<usize>, bool)> {
    let (mut rhs_odd, mut odd_cols) = (((b.round() as i64) & 1) != 0, Vec::new());
    for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
        if a.abs() <= 1e-12 {
            continue;
        }
        if st.substituted[j] || a.abs() > 1e12 || (a - a.round()).abs() > 1e-9 {
            return None;
        }
        let (is_fixed, is_int) = (
            st.is_fixed(j),
            matches!(st.var_types[j], VarType::Binary | VarType::Integer),
        );
        if !is_int && !is_fixed {
            return None;
        }
        if ((a.round() as i64) & 1) == 0 {
            if !is_int {
                let fv = f64::midpoint(st.lb[j], st.ub[j]);
                if (fv - fv.round()).abs() > 1e-9 {
                    return None;
                }
            }
            continue;
        }
        if is_fixed {
            let fv = f64::midpoint(st.lb[j], st.ub[j]);
            if fv.abs() > 1e12 || (fv - fv.round()).abs() > 1e-9 {
                return None;
            }
            rhs_odd ^= ((fv.round() as i64) & 1) != 0;
            continue;
        }
        odd_cols.push(j);
    }
    odd_cols.sort_unstable();
    let mut dedup_odd = Vec::with_capacity(odd_cols.len());
    for c in odd_cols {
        if dedup_odd.last().copied() == Some(c) {
            dedup_odd.pop();
        } else {
            dedup_odd.push(c);
        }
    }
    Some((dedup_odd, rhs_odd))
}

fn solve_gf2_rref(sys: &Gf2System) -> (Vec<Vec<u64>>, Vec<bool>) {
    let (num_rows, num_cols) = (sys.parsed_rows.len(), sys.gf2_to_col.len());
    let mut mat = vec![vec![0u64; num_cols.div_ceil(64)]; num_rows];
    let mut rhs_bits = Vec::with_capacity(num_rows);
    for (r, (cols, rhs_odd)) in sys.parsed_rows.iter().enumerate() {
        for &c in cols {
            if let Some(gc) = sys.col_to_gf2[c] {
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
        let (w, mask) = (col >> 6, 1u64 << (col & 63));
        let Some(found) = (pivot_row..num_rows).find(|&r| (mat[r][w] & mask) != 0) else {
            continue;
        };
        mat.swap(found, pivot_row);
        rhs_bits.swap(found, pivot_row);
        let (piv_rhs, piv_vec) = (rhs_bits[pivot_row], mat[pivot_row].clone());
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
    (mat, rhs_bits)
}

fn row_first_three_bits(row: &[u64]) -> (usize, [usize; 3]) {
    let (mut set_bits, mut cnt) = ([0usize; 3], 0usize);
    for (w_idx, &word) in row.iter().enumerate() {
        let mut rem = word;
        while rem != 0 {
            if cnt < 3 {
                set_bits[cnt] = (w_idx << 6) + rem.trailing_zeros() as usize;
            }
            cnt += 1;
            rem &= rem - 1;
            if cnt > 2 {
                return (cnt, set_bits);
            }
        }
    }
    (cnt, set_bits)
}

fn apply_gf2_deductions(
    st: &mut PresolveState<'_>,
    gf2_to_col: &[usize],
    mat: &[Vec<u64>],
    rhs_bits: &[bool],
) -> PassResult {
    let (mut changed, mut added_eqs) = (false, 0usize);
    for (r, row) in mat.iter().enumerate() {
        let (cnt, set_bits) = row_first_three_bits(row);
        match cnt {
            0 if rhs_bits[r] => return PassResult::Infeasible,
            1 => {
                if !apply_weight1_parity(st, gf2_to_col[set_bits[0]], rhs_bits[r])
                    .fold(&mut changed)
                {
                    return PassResult::Infeasible;
                }
            }
            2 if added_eqs < MAX_GF2_NEW_EQ_ROWS => {
                let (c0, c1) = (gf2_to_col[set_bits[0]], gf2_to_col[set_bits[1]]);
                let both_bin = [c0, c1].iter().all(|&c| {
                    st.var_types[c] == VarType::Binary
                        && st.lb[c] >= -1e-9
                        && st.ub[c] <= 1.0 + 1e-9
                        && (st.ub[c] - st.lb[c]) > 0.5
                });
                if both_bin {
                    st.add_binary_eq_row(
                        c0,
                        c1,
                        rhs_bits[r],
                        "presolve_gf2_eq_le",
                        "presolve_gf2_eq_ge",
                    );
                    added_eqs += 1;
                    changed = true;
                }
            }
            _ => {}
        }
    }
    PassResult::from_bool(changed)
}

fn apply_weight1_parity(st: &mut PresolveState<'_>, c: usize, need_odd: bool) -> PassResult {
    let is_bin = st.var_types[c] == VarType::Binary && st.lb[c] >= -1e-9 && st.ub[c] <= 1.0 + 1e-9;
    let (nl, nu, label) = if is_bin {
        let val = f64::from(u8::from(need_odd));
        (st.lb[c].max(val), st.ub[c].min(val), "presolve_gf2_fix")
    } else {
        let nl = if st.lb[c].is_finite() && (((st.lb[c].round() as i64) & 1) != 0) != need_odd {
            st.lb[c] + 1.0
        } else {
            st.lb[c]
        };
        let nu = if st.ub[c].is_finite() && (((st.ub[c].round() as i64) & 1) != 0) != need_odd {
            st.ub[c] - 1.0
        } else {
            st.ub[c]
        };
        (nl, nu, "presolve_gf2_parity_bound")
    };
    if nl > nu + BOUND_TOL {
        return PassResult::Infeasible;
    }
    if nl > st.lb[c] + 1e-7 || nu < st.ub[c] - 1e-7 {
        if let Some(dbg) = st.debug_sol.as_ref() {
            dbg.check_var_bound(ColIdx(c as u32), nl, nu, label);
        }
        st.lb[c] = nl;
        st.ub[c] = nu;
        st.stats.bounds_tightened += 1;
        return PassResult::Changed;
    }
    PassResult::Unchanged
}

#[cfg(test)]
mod tests {
    use crate::index::ColIdx;
    use crate::paranoia::DebugSolution;
    use crate::presolve::{PresolveStatus, presolve_mip};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    #[test]
    fn small_row_enum_extracts_fixings_equalities_and_lifts_soundly() {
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
