//! FBBT, redundant row detection, binary coefficient tightening, and parallel row merging.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::state::{PassResult, PresolveState, compute_row_activity, implied_var_bounds};
use crate::presolve::{BOUND_TOL, FEAS_TOL};
use crate::problem::VarType;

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
        let is_strict_ranged = st.row_lhs[i].is_finite()
            && st.row_rhs[i].is_finite()
            && st.row_rhs[i] - st.row_lhs[i] > 1e-9;
        if is_strict_ranged {
            if lb_red {
                st.row_lhs[i] = f64::NEG_INFINITY;
                changed = true;
            } else if ub_red {
                st.row_rhs[i] = f64::INFINITY;
                changed = true;
            }
        }

        let lhs = st.row_lhs[i];
        let rhs = st.row_rhs[i];
        for idx in 0..st.row_cols[i].len() {
            let j = st.row_cols[i][idx];
            let a = st.row_vals[i][idx];
            if a.abs() <= 1e-9 {
                continue;
            }
            if let Some((eff_l, eff_u)) =
                implied_var_bounds(st.var_types[j], act, lhs, rhs, a, st.lb[j], st.ub[j])
            {
                if eff_l > eff_u + BOUND_TOL {
                    return PassResult::Infeasible;
                }
                if let Some(dbg) = st.debug_sol {
                    dbg.check_var_bound(ColIdx(j as u32), eff_l, eff_u, "presolve_fbbt");
                }
                st.lb[j] = eff_l;
                st.ub[j] = eff_u;
                if st.var_types[j] == VarType::Integer
                    && eff_l >= -BOUND_TOL
                    && eff_u <= 1.0 + BOUND_TOL
                {
                    st.var_types[j] = VarType::Binary;
                }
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
            if st.var_types[j] != VarType::Binary || (st.ub[j] - st.lb[j]).abs() < 0.5 {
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
            if st.var_types[j] != VarType::Binary || (st.ub[j] - st.lb[j]).abs() < 0.5 {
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

struct ParallelRowSig {
    shift: f64,
    first_a: f64,
    pairs: Vec<(usize, f64)>,
}

#[inline]
pub(super) fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
pub(super) fn quantize_ratio_bits(ratio: f64) -> u64 {
    (ratio.clamp(-1e9, 1e9) * 1e5).round() as i64 as u64
}

/// Pass D: Detects and merges parallel/duplicate rows using zero-allocation `u64` hashing.
pub(super) fn merge_parallel_rows(st: &mut PresolveState<'_>, budget: Budget) -> PassResult {
    let mut buckets: Vec<(usize, u64, usize)> = Vec::new();
    for i in 0..st.active_rows.len() {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return PassResult::Unchanged;
        }
        if !st.active_rows[i] {
            continue;
        }
        if let Some((cnt, h)) = hash_row_for_parallel(st, i) {
            buckets.push((cnt, h, i));
        }
    }
    if buckets.len() < 2 {
        return PassResult::Unchanged;
    }
    buckets.sort_unstable();

    let mut changed = false;
    let mut start = 0usize;
    let mut processed = 0usize;
    while start < buckets.len() {
        if processed.is_multiple_of(1024) && budget.is_time_exceeded() {
            break;
        }
        let (cnt, h, _) = buckets[start];
        let mut end = start + 1;
        while end < buckets.len() && buckets[end].0 == cnt && buckets[end].1 == h {
            end += 1;
        }
        if end - start >= 2 {
            processed += end - start;
            match merge_parallel_row_bucket(st, &buckets[start..end]) {
                PassResult::Infeasible => return PassResult::Infeasible,
                PassResult::Changed => changed = true,
                PassResult::Unchanged => {}
            }
        }
        start = end;
    }

    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

const MAX_PARALLEL_ROW_LEN: usize = 16_384;

fn hash_row_for_parallel(st: &PresolveState<'_>, i: usize) -> Option<(usize, u64)> {
    let mut cnt = 0usize;
    let mut min_c = usize::MAX;
    let mut min_a = 0.0_f64;
    for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
        if a.abs() <= 1e-13 || st.substituted[j] || st.is_fixed(j) {
            continue;
        }
        cnt += 1;
        if cnt > MAX_PARALLEL_ROW_LEN {
            return None;
        }
        if j < min_c {
            min_c = j;
            min_a = a;
        }
    }
    if cnt < 2 || min_a.abs() <= 1e-12 {
        return None;
    }
    let mut h = 0u64;
    for (&j, &a) in st.row_cols[i].iter().zip(st.row_vals[i].iter()) {
        if a.abs() <= 1e-13 || st.substituted[j] || st.is_fixed(j) {
            continue;
        }
        let q = quantize_ratio_bits(a / min_a);
        let term = splitmix64((j as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ splitmix64(q));
        h = h.wrapping_add(term);
    }
    Some((cnt, h))
}

fn merge_parallel_row_bucket(
    st: &mut PresolveState<'_>,
    bucket: &[(usize, u64, usize)],
) -> PassResult {
    let mut reps: Vec<(usize, ParallelRowSig)> = Vec::new();
    let mut changed = false;

    for &(_, _, i) in bucket {
        if !st.active_rows[i] {
            continue;
        }
        let Some(sig) = extract_parallel_row_sig(st, i) else {
            continue;
        };
        let mut merged = false;
        for &(rep, ref rep_sig) in &reps {
            if !st.active_rows[rep] || rep_sig.pairs.len() != sig.pairs.len() {
                continue;
            }
            let scale = sig.first_a / rep_sig.first_a;
            if scale.abs() <= 1e-12 || !scale.is_finite() {
                continue;
            }
            let Some(err_bound) = check_parallel_err(st, &rep_sig.pairs, &sig.pairs, scale) else {
                continue;
            };
            let (mapped_l, mapped_r) = map_row_bounds(
                st.row_lhs[i],
                st.row_rhs[i],
                sig.shift,
                rep_sig.shift,
                scale,
                err_bound,
            );
            if mapped_l.is_nan() || mapped_r.is_nan() {
                continue;
            }
            st.row_lhs[rep] = st.row_lhs[rep].max(mapped_l);
            st.row_rhs[rep] = st.row_rhs[rep].min(mapped_r);
            if st.row_lhs[rep] > st.row_rhs[rep] + FEAS_TOL {
                return PassResult::Infeasible;
            }
            st.check_row_paranoia(
                rep,
                "presolve_parallel_rows_le",
                "presolve_parallel_rows_ge",
            );
            st.active_rows[i] = false;
            st.stats.rows_removed += 1;
            changed = true;
            merged = true;
            break;
        }
        if !merged {
            reps.push((i, sig));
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
        if a.abs() <= 1e-13 || st.substituted[j] {
            continue;
        }
        if st.is_fixed(j) {
            shift += a * f64::midpoint(st.lb[j], st.ub[j]);
        } else {
            pairs.push((j, a));
            if pairs.len() > MAX_PARALLEL_ROW_LEN {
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
    Some(ParallelRowSig {
        shift,
        first_a,
        pairs,
    })
}

fn check_parallel_err(
    st: &PresolveState<'_>,
    rep_pairs: &[(usize, f64)],
    sig_pairs: &[(usize, f64)],
    scale: f64,
) -> Option<f64> {
    let mut err_bound = 0.0_f64;
    for (&(rc, ra), &(c, a)) in rep_pairs.iter().zip(sig_pairs.iter()) {
        if rc != c {
            return None;
        }
        let diff = (a - scale * ra).abs();
        if diff == 0.0 {
            continue;
        }
        if diff > 1e-10 * (1.0 + a.abs()) {
            return None;
        }
        let lb = st.lb[c];
        let ub = st.ub[c];
        if !lb.is_finite() || !ub.is_finite() {
            return None;
        }
        err_bound += diff * lb.abs().max(ub.abs());
        if !err_bound.is_finite() || err_bound > 1e-9 {
            return None;
        }
    }
    Some(err_bound)
}

fn map_row_bounds(
    lhs: f64,
    rhs: f64,
    shift: f64,
    rep_shift: f64,
    scale: f64,
    err_bound: f64,
) -> (f64, f64) {
    let eff_l = if lhs.is_finite() {
        lhs - shift - err_bound
    } else {
        f64::NEG_INFINITY
    };
    let eff_r = if rhs.is_finite() {
        rhs - shift + err_bound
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

#[cfg(test)]
mod tests {
    use crate::index::ColIdx;
    use crate::presolve::{PresolveStatus, presolve_mip};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::solve::{SolveConfig, solve_mip};
    use crate::stats::SolveStatus;

    #[test]
    fn near_parallel_rows_on_unbounded_vars_are_not_merged() {
        // min y; s.t. x + y = 1e10; x + 1.00000000005 y = 10000000000.25; x, y >= 0
        // Exact optimum is x = y = 5e9 (within IEEE-754 representation of 1.00000000005).
        let prob = MipProblem::new(
            "near_parallel_rows".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: f64::INFINITY,
                    obj: 0.0,
                },
                Variable {
                    name: "y".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: f64::INFINITY,
                    obj: 1.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "r1".into(),
                    sense: RowSense::Eq,
                    lhs: 10_000_000_000.0,
                    rhs: 10_000_000_000.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "r2".into(),
                    sense: RowSense::Eq,
                    lhs: 10_000_000_000.25,
                    rhs: 10_000_000_000.25,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.000_000_000_05],
                },
            ],
        );
        let pre = presolve_mip(&prob, None);
        assert_ne!(pre.status, PresolveStatus::Infeasible);
        let out = solve_mip(&prob, &SolveConfig::default());
        assert_eq!(out.stats.status, SolveStatus::Optimal);
        let obj = out.stats.primal_bound.unwrap_or(f64::NAN);
        assert!(
            (obj - 5e9).abs() / 5e9 < 1e-6,
            "expected optimum near 5e9, got {obj}"
        );
    }
}
