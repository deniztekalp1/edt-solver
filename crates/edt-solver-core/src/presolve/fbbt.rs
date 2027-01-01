//! FBBT, redundant row detection, integer/binary coefficient tightening, and parallel row merging.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::state::{
    PassResult, PresolveState, RowActivity, compute_row_activity, count_unfixed_nz,
    implied_var_bounds, next_stamp,
};
use crate::presolve::{BOUND_TOL, FEAS_TOL, INT_ROUND_TOL};
use crate::problem::VarType;
use std::collections::VecDeque;

enum RowFbbtStep {
    Infeasible,
    Unchanged,
    Changed { recheck_self: bool },
}

/// Runs Pass A (FBBT + redundancy) and Pass B (binary & general integer coefficient tightening)
/// with an internal dirty-row propagation queue. Returns `(result, converged)`.
pub(super) fn run_fbbt_and_coeff_tightening(
    st: &mut PresolveState<'_>,
    budget: Budget,
    col_rows_cache: &mut Option<Vec<Vec<usize>>>,
) -> (PassResult, bool) {
    let cur_m = st.active_rows.len();
    let mut changed = false;
    let mut completed_sweep = true;
    let mut touched_cols: Vec<usize> = Vec::new();
    let mut col_touched = vec![false; st.num_vars()];
    let mut requeue_rows: Vec<usize> = Vec::new();

    for i in 0..cur_m {
        if i.is_multiple_of(1024) && budget.is_time_exceeded() {
            completed_sweep = false;
            break;
        }
        if !st.active_rows[i] {
            continue;
        }
        match process_fbbt_row(st, i, &mut touched_cols, Some(&mut col_touched)) {
            RowFbbtStep::Infeasible => return (PassResult::Infeasible, false),
            RowFbbtStep::Changed { recheck_self } => {
                changed = true;
                if recheck_self && st.active_rows[i] {
                    requeue_rows.push(i);
                }
            }
            RowFbbtStep::Unchanged => {}
        }
    }

    if !completed_sweep {
        return (PassResult::from_bool(changed), false);
    }

    // If only coefficients tightened without bound changes, recheck those rows directly first.
    if touched_cols.is_empty() && !requeue_rows.is_empty() {
        let mut next_requeue = Vec::new();
        for &i in &requeue_rows {
            if !st.active_rows[i] {
                continue;
            }
            match process_fbbt_row(st, i, &mut touched_cols, Some(&mut col_touched)) {
                RowFbbtStep::Infeasible => return (PassResult::Infeasible, false),
                RowFbbtStep::Changed { recheck_self } => {
                    changed = true;
                    if recheck_self && st.active_rows[i] {
                        next_requeue.push(i);
                    }
                }
                RowFbbtStep::Unchanged => {}
            }
        }
        requeue_rows = next_requeue;
    }

    if touched_cols.is_empty() && requeue_rows.is_empty() {
        return (PassResult::from_bool(changed), true);
    }

    let (prop_res, converged) =
        propagate_fbbt_dirty_queue(st, budget, &touched_cols, &requeue_rows, col_rows_cache);
    if prop_res.fold(&mut changed) {
        (PassResult::from_bool(changed), converged)
    } else {
        (PassResult::Infeasible, false)
    }
}

/// Propagates FBBT + coefficient tightening strictly from `seed_cols` using a cached incidence list.
pub(super) fn run_fbbt_dirty_seed(
    st: &mut PresolveState<'_>,
    budget: Budget,
    seed_cols: &[usize],
    col_rows_cache: &mut Option<Vec<Vec<usize>>>,
) -> (PassResult, bool) {
    if seed_cols.is_empty() {
        return (PassResult::Unchanged, true);
    }
    propagate_fbbt_dirty_queue(st, budget, seed_cols, &[], col_rows_cache)
}

fn propagate_fbbt_dirty_queue(
    st: &mut PresolveState<'_>,
    budget: Budget,
    seed_cols: &[usize],
    seed_rows: &[usize],
    col_rows_cache: &mut Option<Vec<Vec<usize>>>,
) -> (PassResult, bool) {
    let cur_m = st.active_rows.len();
    if col_rows_cache.is_none() {
        let Some(built) = st.build_col_incidence_budgeted(usize::MAX, 0.0, budget) else {
            return (PassResult::Unchanged, false);
        };
        *col_rows_cache = Some(built);
    }
    let Some(col_rows) = col_rows_cache.as_deref() else {
        return (PassResult::Unchanged, false);
    };
    let mut queue: VecDeque<usize> = VecDeque::new();
    let mut in_queue = vec![false; cur_m];
    let mut enqueue = |r: usize, active: &[bool]| {
        if active[r] && !in_queue[r] {
            in_queue[r] = true;
            queue.push_back(r);
        }
    };
    for &r in seed_rows {
        enqueue(r, &st.active_rows);
    }
    for &j in seed_cols {
        for &r in &col_rows[j] {
            enqueue(r, &st.active_rows);
        }
    }

    let max_pops = (cur_m * 4).clamp(4_096, 500_000);
    let mut pops = 0usize;
    let mut changed = false;
    let mut converged = true;
    let mut row_touched: Vec<usize> = Vec::new();

    while let Some(i) = queue.pop_front() {
        in_queue[i] = false;
        if !st.active_rows[i] {
            continue;
        }
        if pops >= max_pops || (pops.is_multiple_of(512) && budget.is_time_exceeded()) {
            converged = false;
            break;
        }
        pops += 1;
        row_touched.clear();
        match process_fbbt_row(st, i, &mut row_touched, None) {
            RowFbbtStep::Infeasible => return (PassResult::Infeasible, false),
            RowFbbtStep::Changed { recheck_self } => {
                changed = true;
                for &j in &row_touched {
                    for &r in &col_rows[j] {
                        if st.active_rows[r] && !in_queue[r] {
                            in_queue[r] = true;
                            queue.push_back(r);
                        }
                    }
                }
                if recheck_self && st.active_rows[i] && !in_queue[i] {
                    in_queue[i] = true;
                    queue.push_back(i);
                }
            }
            RowFbbtStep::Unchanged => {}
        }
    }

    (PassResult::from_bool(changed), converged)
}

fn process_fbbt_row(
    st: &mut PresolveState<'_>,
    i: usize,
    touched_cols: &mut Vec<usize>,
    mut col_touched: Option<&mut [bool]>,
) -> RowFbbtStep {
    let act = compute_row_activity(&st.row_cols[i], &st.row_vals[i], &st.lb, &st.ub);

    if (act.inf_min == 0 && act.fin_min > st.row_rhs[i] + FEAS_TOL)
        || (act.inf_max == 0 && act.fin_max < st.row_lhs[i] - FEAS_TOL)
    {
        return RowFbbtStep::Infeasible;
    }

    let lb_red =
        !st.row_lhs[i].is_finite() || (act.inf_min == 0 && act.fin_min >= st.row_lhs[i] - 1e-7);
    let ub_red =
        !st.row_rhs[i].is_finite() || (act.inf_max == 0 && act.fin_max <= st.row_rhs[i] + 1e-7);
    if lb_red && ub_red {
        st.active_rows[i] = false;
        st.stats.rows_removed += 1;
        return RowFbbtStep::Changed {
            recheck_self: false,
        };
    }

    let mut changed = false;
    if st.row_lhs[i].is_finite()
        && st.row_rhs[i].is_finite()
        && st.row_rhs[i] - st.row_lhs[i] > 1e-9
    {
        if lb_red {
            st.row_lhs[i] = f64::NEG_INFINITY;
            changed = true;
        } else if ub_red {
            st.row_rhs[i] = f64::INFINITY;
            changed = true;
        }
    }

    let (lhs, rhs) = (st.row_lhs[i], st.row_rhs[i]);
    let mut row_bounds_changed = false;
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
                return RowFbbtStep::Infeasible;
            }
            if let Some(dbg) = st.debug_sol.as_ref() {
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
            row_bounds_changed = true;
            changed = true;
            if let Some(marks) = col_touched.as_deref_mut() {
                if !marks[j] {
                    marks[j] = true;
                    touched_cols.push(j);
                }
            } else {
                touched_cols.push(j);
            }
        }
    }

    let is_le = !lhs.is_finite() && rhs.is_finite();
    let is_ge = lhs.is_finite() && !rhs.is_finite();
    let mut coeffs_changed = false;
    if is_le || is_ge {
        let coeff_act = if row_bounds_changed {
            compute_row_activity(&st.row_cols[i], &st.row_vals[i], &st.lb, &st.ub)
        } else {
            act
        };
        coeffs_changed = tighten_one_sided_row_coeffs(st, i, coeff_act, is_le);
        changed |= coeffs_changed;
    }

    if changed {
        RowFbbtStep::Changed {
            recheck_self: row_bounds_changed || coeffs_changed,
        }
    } else {
        RowFbbtStep::Unchanged
    }
}

#[inline]
fn integer_bounds(st: &PresolveState<'_>, j: usize) -> Option<(f64, f64)> {
    if !matches!(st.var_types[j], VarType::Binary | VarType::Integer) {
        return None;
    }
    let (l, u) = (st.lb[j], st.ub[j]);
    if !l.is_finite() || !u.is_finite() || u - l < 0.5 {
        return None;
    }
    let (lr, ur) = (l.round(), u.round());
    if (l - lr).abs() > BOUND_TOL || (u - ur).abs() > BOUND_TOL || ur - lr < 0.5 {
        return None;
    }
    Some((lr, ur))
}

/// Tightens coefficients of binary and finite-bounded general integer variables in a one-sided
/// `<=` (`is_le = true`) or `>=` (`is_le = false`) row.
fn tighten_one_sided_row_coeffs(
    st: &mut PresolveState<'_>,
    i: usize,
    act: RowActivity,
    is_le: bool,
) -> bool {
    if (is_le && act.inf_max != 0) || (!is_le && act.inf_min != 0) {
        return false;
    }
    let row_len = st.row_cols[i].len();
    let min_nz = st.row_vals[i]
        .iter()
        .map(|v| v.abs())
        .filter(|&av| av > 0.0)
        .fold(1.0_f64, f64::min);
    let err_cap = 1e-9 * min_nz;
    if !err_cap.is_finite() || err_cap <= 0.0 {
        return false;
    }

    let mut cur_act = if is_le { act.fin_max } else { act.fin_min };
    let mut cur_side = if is_le { st.row_rhs[i] } else { st.row_lhs[i] };
    let mut abs_act: Option<f64> = None;
    let mut err_accum = 0.0_f64;
    let mut row_changed = false;

    for idx in 0..row_len {
        let j = st.row_cols[i][idx];
        let a = st.row_vals[i][idx];
        let abs_a = a.abs();
        if abs_a <= 1e-7 {
            continue;
        }
        let Some((lj, uj)) = integer_bounds(st, j) else {
            continue;
        };
        let pos = a > 0.0;
        let slack = if is_le {
            cur_side - (cur_act - abs_a)
        } else {
            (cur_act + abs_a) - cur_side
        };
        if slack <= 1e-6 * (1.0 + cur_side.abs()) || slack >= abs_a - 1e-9 {
            continue;
        }
        let bound = if pos == is_le { uj } else { lj };
        let delta = if pos { -slack * bound } else { slack * bound };
        let new_side = cur_side + delta;
        let bound_mag = lj.abs().max(uj.abs());
        if bound_mag > 1e6
            || !new_side.is_finite()
            || new_side.abs() > 1e12
            || slack <= 1e-6 * (1.0 + new_side.abs())
        {
            continue;
        }
        let aa = *abs_act.get_or_insert_with(|| {
            st.row_cols[i]
                .iter()
                .zip(st.row_vals[i].iter())
                .filter(|&(_, &v)| v != 0.0)
                .map(|(&c, &v)| {
                    (v * if (v > 0.0) == is_le {
                        st.ub[c]
                    } else {
                        st.lb[c]
                    })
                    .abs()
                })
                .sum()
        });
        let scale_mag = cur_side
            .abs()
            .max(cur_act.abs())
            .max(new_side.abs())
            .max(abs_a * bound_mag)
            .max(aa);
        let next_err = err_accum + (row_len as f64 + 8.0) * f64::EPSILON * scale_mag;
        if !next_err.is_finite() || next_err > 1e-9 || next_err > err_cap {
            continue;
        }
        err_accum = next_err;
        st.row_vals[i][idx] = if pos { a - slack } else { a + slack };
        cur_side = new_side;
        cur_act += delta;
        st.stats.coeffs_tightened += 1;
        row_changed = true;
    }
    if row_changed {
        if is_le {
            st.row_rhs[i] = cur_side;
        } else {
            st.row_lhs[i] = cur_side;
        }
        st.check_row_paranoia(
            i,
            "presolve_coeff_tightening_le",
            "presolve_coeff_tightening_ge",
        );
    }
    row_changed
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
        if st.active_rows[i]
            && let Some((cnt, h)) = hash_row_for_parallel(st, i)
        {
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
            if !merge_parallel_row_bucket(st, &buckets[start..end]).fold(&mut changed) {
                return PassResult::Infeasible;
            }
        }
        start = end;
    }

    PassResult::from_bool(changed)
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

    PassResult::from_bool(changed)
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
    (first_a.abs() > 1e-12).then_some(ParallelRowSig {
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
        if diff > 1e-10 * (1.0 + a.abs()) || !st.lb[c].is_finite() || !st.ub[c].is_finite() {
            return None;
        }
        err_bound += diff * st.lb[c].abs().max(st.ub[c].abs());
        if !err_bound.is_finite() || err_bound > 1e-9 {
            return None;
        }
    }
    let rep_err = err_bound / scale.abs();
    (rep_err.is_finite() && rep_err <= 1e-9).then_some(err_bound)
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

// ---------- Equality-row sparsification, implied integrality, and pure-integer GCD ----------

const MAX_SPARSIFY_EQ_LEN: usize = 128;
const MAX_SPARSIFY_TARGET_LEN: usize = 4_096;
const MAX_SPARSIFY_COL_DEG: usize = 512;
const MAX_SPARSIFY_WORK: usize = 2_500_000;
const MAX_GCD_ROW_LEN: usize = 64;
const MAX_SPARSIFY_PIVOTS: usize = 3;

#[inline]
fn is_near_int(x: f64) -> bool {
    let xi = x.round();
    x.is_finite() && (x - xi).abs() <= 1e-12 * (1.0 + xi.abs())
}

#[inline]
fn is_clean_sparsify_ratio(r: f64) -> bool {
    r.is_finite()
        && (1e-4..=1e4).contains(&r.abs())
        && (is_near_int(r)
            || is_near_int(r * 2.0)
            || ((1.0 / r).round().abs() <= 16.0 && is_near_int(1.0 / r)))
}

struct EqSparsifyRow {
    terms: Vec<(usize, f64)>,
    rhs: f64,
    pivots: [usize; MAX_SPARSIFY_PIVOTS],
    num_pivots: usize,
}

struct SparsifyScratch {
    val_buf: Vec<f64>,
    mark: Vec<u32>,
    ratios: Vec<f64>,
}

/// Pass S1: Cancels nonzeros in target rows using short equality rows whenever `nnz` strictly drops.
pub(super) fn run_sparsify(st: &mut PresolveState<'_>, budget: Budget) -> PassResult {
    let (m, n) = (st.active_rows.len(), st.num_vars());
    if m < 2 || n == 0 {
        return PassResult::Unchanged;
    }
    let Some(col_rows) = st.build_col_incidence_budgeted(usize::MAX, 1e-13, budget) else {
        return PassResult::Unchanged;
    };
    let mut eq_rows = Vec::new();
    for i in 0..m {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return PassResult::Unchanged;
        }
        if st.is_eq_row(i, 1e-11) {
            let len = count_unfixed_nz(st, i);
            if (2..=MAX_SPARSIFY_EQ_LEN).contains(&len) {
                eq_rows.push((len, i));
            }
        }
    }
    if eq_rows.is_empty() {
        return PassResult::Unchanged;
    }
    eq_rows.sort_unstable();

    let mut scratch = SparsifyScratch {
        val_buf: vec![0.0_f64; n],
        mark: vec![0u32; n],
        ratios: Vec::with_capacity(MAX_SPARSIFY_EQ_LEN),
    };
    let (mut target_mark, mut stamp, mut t_stamp, mut work, mut changed) =
        (vec![0u32; m], 1u32, 1u32, 0usize, false);

    for (_, eq_r) in eq_rows {
        if work >= MAX_SPARSIFY_WORK || budget.is_time_exceeded() {
            break;
        }
        let Some(eq_row) = st
            .is_eq_row(eq_r, 1e-11)
            .then(|| extract_eq_for_sparsify(st, eq_r, &col_rows))
            .flatten()
        else {
            continue;
        };
        let eq_len = eq_row.terms.len();
        let t_s = next_stamp(&mut t_stamp, &mut target_mark);
        for &pivot_col in &eq_row.pivots[..eq_row.num_pivots] {
            if col_rows[pivot_col].len() > MAX_SPARSIFY_COL_DEG {
                continue;
            }
            for &target_r in &col_rows[pivot_col] {
                if work >= MAX_SPARSIFY_WORK {
                    break;
                }
                if target_r == eq_r || !st.active_rows[target_r] || target_mark[target_r] == t_s {
                    continue;
                }
                target_mark[target_r] = t_s;
                let target_len = st.row_cols[target_r].len();
                if target_len < eq_len.saturating_sub(2) || target_len > MAX_SPARSIFY_TARGET_LEN {
                    continue;
                }
                work += target_len + eq_len;
                let s = next_stamp(&mut stamp, &mut scratch.mark);
                changed |= try_cancel_row_with_eq(st, target_r, &eq_row, &mut scratch, s);
            }
        }
    }
    PassResult::from_bool(changed)
}

fn extract_eq_for_sparsify(
    st: &PresolveState<'_>,
    r: usize,
    col_rows: &[Vec<usize>],
) -> Option<EqSparsifyRow> {
    let (mut terms, mut shift) = (Vec::new(), 0.0_f64);
    for (&j, &a) in st.row_cols[r].iter().zip(&st.row_vals[r]) {
        if a.abs() <= 1e-13 || st.substituted[j] {
            continue;
        }
        if st.is_fixed(j) {
            shift += a * f64::midpoint(st.lb[j], st.ub[j]);
        } else {
            if terms.iter().any(|&(c, _)| c == j) {
                return None;
            }
            terms.push((j, a));
        }
    }
    let rhs = f64::midpoint(st.row_lhs[r], st.row_rhs[r]) - shift;
    if !(2..=MAX_SPARSIFY_EQ_LEN).contains(&terms.len()) || !rhs.is_finite() {
        return None;
    }
    let mut cands: Vec<usize> = terms
        .iter()
        .filter_map(|&(c, a)| (a.abs() >= 1e-6).then_some(c))
        .collect();
    if cands.is_empty() {
        return None;
    }
    cands.sort_by_key(|&c| (col_rows[c].len(), c));
    let mut pivots = [0usize; MAX_SPARSIFY_PIVOTS];
    let num_pivots = cands.len().min(MAX_SPARSIFY_PIVOTS);
    pivots[..num_pivots].copy_from_slice(&cands[..num_pivots]);
    Some(EqSparsifyRow {
        terms,
        rhs,
        pivots,
        num_pivots,
    })
}

#[inline]
fn is_safe_cancel_zero(st: &PresolveState<'_>, c: usize, new_v: f64, orig_v: f64) -> bool {
    new_v == 0.0
        || (new_v.abs() <= 1e-10 * (1.0 + orig_v.abs())
            && st.lb[c].is_finite()
            && st.ub[c].is_finite()
            && new_v.abs() * st.lb[c].abs().max(st.ub[c].abs()) <= 1e-11)
}

fn pick_mode_ratio(
    eq_terms: &[(usize, f64)],
    val_buf: &[f64],
    mark: &[u32],
    stamp: u32,
    ratios: &mut Vec<f64>,
) -> Option<f64> {
    ratios.clear();
    let mut overlap = 0usize;
    for &(c, ae) in eq_terms {
        if mark[c] == stamp {
            overlap += 1;
            let r = val_buf[c] / ae;
            if is_clean_sparsify_ratio(r) {
                ratios.push(r);
            }
        }
    }
    let fill_in = eq_terms.len() - overlap;
    if ratios.len() <= fill_in {
        return None;
    }
    ratios.sort_unstable_by(f64::total_cmp);
    let (mut best_count, mut best_scale, mut idx) = (0usize, 0.0_f64, 0usize);
    while idx < ratios.len() {
        let base = ratios[idx];
        let tol = 1e-10 * (1.0 + base.abs());
        let mut end = idx + 1;
        while end < ratios.len() && (ratios[end] - base).abs() <= tol {
            end += 1;
        }
        let (cnt, cand_scale) = (end - idx, ratios[idx + (end - idx) / 2]);
        let better = cnt > best_count
            || (cnt == best_count
                && (cand_scale.abs() < best_scale.abs() - 1e-12
                    || ((cand_scale.abs() - best_scale.abs()).abs() <= 1e-12
                        && cand_scale < best_scale)));
        if better {
            best_count = cnt;
            best_scale = cand_scale;
        }
        idx = end;
    }
    (best_count > fill_in).then_some(best_scale)
}

fn try_cancel_row_with_eq(
    st: &mut PresolveState<'_>,
    target_r: usize,
    eq: &EqSparsifyRow,
    scratch: &mut SparsifyScratch,
    stamp: u32,
) -> bool {
    let (val_buf, mark) = (&mut scratch.val_buf, &mut scratch.mark);
    let mut max_orig_abs = 0.0_f64;
    for (&j, &a) in st.row_cols[target_r].iter().zip(&st.row_vals[target_r]) {
        if a.abs() <= 1e-13 || st.substituted[j] {
            continue;
        }
        if mark[j] == stamp {
            return false;
        }
        mark[j] = stamp;
        val_buf[j] = a;
        max_orig_abs = max_orig_abs.max(a.abs());
    }
    let Some(scale) = pick_mode_ratio(&eq.terms, val_buf, mark, stamp, &mut scratch.ratios) else {
        return false;
    };
    let (mut cancels, mut fill_in, mut drop_err_sum, mut max_new_abs) =
        (0usize, 0usize, 0.0, max_orig_abs);
    for &(c, ae) in &eq.terms {
        if mark[c] == stamp {
            let new_v = val_buf[c] - scale * ae;
            if is_safe_cancel_zero(st, c, new_v, val_buf[c]) {
                cancels += 1;
                if new_v != 0.0 {
                    drop_err_sum += new_v.abs() * st.lb[c].abs().max(st.ub[c].abs());
                }
            } else {
                max_new_abs = max_new_abs.max(new_v.abs());
            }
        } else {
            if !st.lb[c].is_finite() || !st.ub[c].is_finite() {
                return false;
            }
            fill_in += 1;
            max_new_abs = max_new_abs.max((scale * ae).abs());
        }
    }
    if cancels <= fill_in
        || !drop_err_sum.is_finite()
        || drop_err_sum > 1e-9
        || max_new_abs > 1e6 * (1.0 + max_orig_abs)
    {
        return false;
    }

    for &(c, ae) in &eq.terms {
        if mark[c] == stamp {
            let new_v = val_buf[c] - scale * ae;
            val_buf[c] = if is_safe_cancel_zero(st, c, new_v, val_buf[c]) {
                0.0
            } else {
                new_v
            };
        } else {
            mark[c] = stamp;
            val_buf[c] = -scale * ae;
            st.row_cols[target_r].push(c);
            st.row_vals[target_r].push(0.0);
        }
    }
    let (mut new_cols, mut new_vals) = (
        Vec::with_capacity(st.row_cols[target_r].len()),
        Vec::with_capacity(st.row_cols[target_r].len()),
    );
    for &c in &st.row_cols[target_r] {
        if mark[c] == stamp {
            let v = val_buf[c];
            if v != 0.0 && (v.abs() > 1e-13 || !is_safe_cancel_zero(st, c, v, 0.0)) {
                new_cols.push(c);
                new_vals.push(v);
            }
        }
    }
    st.row_cols[target_r] = new_cols;
    st.row_vals[target_r] = new_vals;
    if st.row_lhs[target_r].is_finite() {
        st.row_lhs[target_r] -= scale * eq.rhs;
    }
    if st.row_rhs[target_r].is_finite() {
        st.row_rhs[target_r] -= scale * eq.rhs;
    }
    st.check_row_paranoia(target_r, "presolve_sparsify_le", "presolve_sparsify_ge");
    true
}

/// Pass S2: Promotes implied-integer continuous variables and tightens pure-integer rows by GCD.
pub(super) fn run_implied_int_and_gcd(st: &mut PresolveState<'_>, budget: Budget) -> PassResult {
    let mut changed = false;
    for i in 0..st.active_rows.len() {
        if i.is_multiple_of(1024) && budget.is_time_exceeded() {
            break;
        }
        if !st.active_rows[i] {
            continue;
        }
        if st.is_eq_row(i, 1e-11) && !check_implied_integer_eq(st, i).fold(&mut changed) {
            return PassResult::Infeasible;
        }
        if !check_pure_integer_gcd(st, i).fold(&mut changed) {
            return PassResult::Infeasible;
        }
    }
    PassResult::from_bool(changed)
}

fn check_implied_integer_eq(st: &mut PresolveState<'_>, i: usize) -> PassResult {
    let (mut cont_opt, mut int_terms, mut shift) = (None, Vec::new(), 0.0_f64);
    for (&j, &a) in st.row_cols[i].iter().zip(&st.row_vals[i]) {
        if a.abs() <= 1e-13 || st.substituted[j] {
            continue;
        }
        if st.is_fixed(j) {
            shift += a * f64::midpoint(st.lb[j], st.ub[j]);
        } else if st.var_types[j] == VarType::Continuous {
            if cont_opt.is_some() {
                return PassResult::Unchanged;
            }
            cont_opt = Some((j, a));
        } else {
            int_terms.push(a);
        }
    }
    let Some((y, a_y)) = cont_opt else {
        return PassResult::Unchanged;
    };
    if int_terms.is_empty() || a_y.abs() <= 1e-9 {
        return PassResult::Unchanged;
    }
    let rhs_eff = f64::midpoint(st.row_lhs[i], st.row_rhs[i]) - shift;
    let is_int_div = |num: f64| {
        let r = num / a_y;
        r.is_finite() && (r - r.round()).abs() <= 1e-9
    };
    if !is_int_div(rhs_eff) || !int_terms.iter().all(|&ak| is_int_div(ak)) {
        return PassResult::Unchanged;
    }
    let nl = if st.lb[y].is_finite() {
        (st.lb[y] - INT_ROUND_TOL).ceil()
    } else {
        st.lb[y]
    };
    let nu = if st.ub[y].is_finite() {
        (st.ub[y] + INT_ROUND_TOL).floor()
    } else {
        st.ub[y]
    };
    if nl > nu + BOUND_TOL {
        return PassResult::Infeasible;
    }
    if let Some(dbg) = st.debug_sol.as_ref() {
        dbg.check_var_bound(ColIdx(y as u32), nl, nu, "presolve_implied_int");
    }
    st.var_types[y] = if nl.abs() <= BOUND_TOL && (nu - 1.0).abs() <= BOUND_TOL {
        VarType::Binary
    } else {
        VarType::Integer
    };
    if nl > st.lb[y] + BOUND_TOL || nu < st.ub[y] - BOUND_TOL {
        st.lb[y] = nl;
        st.ub[y] = nu;
        st.stats.bounds_tightened += 1;
    }
    PassResult::Changed
}

fn check_pure_integer_gcd(st: &mut PresolveState<'_>, i: usize) -> PassResult {
    let (mut g, mut unfixed_cnt, mut shift) = (0u64, 0usize, 0.0_f64);
    for (&j, &a) in st.row_cols[i].iter().zip(&st.row_vals[i]) {
        if a.abs() <= 1e-13 || st.substituted[j] {
            continue;
        }
        if st.is_fixed(j) {
            shift += a * f64::midpoint(st.lb[j], st.ub[j]);
            continue;
        }
        unfixed_cnt += 1;
        let rounded = a.round();
        if st.var_types[j] == VarType::Continuous
            || unfixed_cnt > MAX_GCD_ROW_LEN
            || (a - rounded).abs() > 1e-9
            || rounded.abs() > 1e9
        {
            return PassResult::Unchanged;
        }
        let mag = rounded.abs() as u64;
        if mag > 0 {
            g = if g == 0 { mag } else { gcd_u64(g, mag) };
            if g == 1 {
                return PassResult::Unchanged;
            }
        }
    }
    if g <= 1 || unfixed_cnt < 2 {
        return PassResult::Unchanged;
    }
    let (gf, mut tightened) = (g as f64, false);
    let new_lhs = if st.row_lhs[i].is_finite() {
        let q = (st.row_lhs[i] - shift) / gf;
        let qc = (q - INT_ROUND_TOL).ceil();
        tightened |= qc > q + 1e-6;
        qc * gf + shift
    } else {
        st.row_lhs[i]
    };
    let new_rhs = if st.row_rhs[i].is_finite() {
        let q = (st.row_rhs[i] - shift) / gf;
        let qf = (q + INT_ROUND_TOL).floor();
        tightened |= qf < q - 1e-6;
        qf * gf + shift
    } else {
        st.row_rhs[i]
    };
    if !tightened {
        return PassResult::Unchanged;
    }
    if new_lhs > new_rhs + 1e-6 {
        return PassResult::Infeasible;
    }
    st.row_lhs[i] = new_lhs;
    st.row_rhs[i] = new_rhs;
    st.check_row_paranoia(i, "presolve_gcd_le", "presolve_gcd_ge");
    st.stats.coeffs_tightened += 1;
    PassResult::Changed
}

#[inline]
fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

#[cfg(test)]
mod tests {
    use super::{run_sparsify, tighten_one_sided_row_coeffs};
    use crate::budget::Budget;
    use crate::index::ColIdx;
    use crate::paranoia::DebugSolution;
    use crate::presolve::state::{PassResult, PresolveState, compute_row_activity};
    use crate::presolve::{PresolveStatus, presolve_mip};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::solve::{SolveConfig, solve_mip};
    use crate::stats::SolveStatus;

    #[test]
    fn near_parallel_rows_on_unbounded_vars_are_not_merged() {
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

    struct GenIntCase {
        name: &'static str,
        sense: RowSense,
        b0: (f64, f64),
        b1: (f64, f64),
        coeffs: (f64, f64),
        side: f64,
    }

    fn verify_gen_int_case(c: &GenIntCase) {
        let (lhs, rhs, is_le) = match c.sense {
            RowSense::Le => (f64::NEG_INFINITY, c.side, true),
            RowSense::Ge => (c.side, f64::INFINITY, false),
            RowSense::Eq | RowSense::Free => return,
        };
        let mk = |name: &str, (lb, ub), obj| Variable {
            name: name.into(),
            var_type: VarType::Integer,
            lb,
            ub,
            obj,
        };
        let prob = MipProblem::new(
            c.name.into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![mk("x0", c.b0, -1.0), mk("x1", c.b1, 1.0)],
            vec![ConstraintRow {
                name: "r0".into(),
                sense: c.sense,
                lhs,
                rhs,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![c.coeffs.0, c.coeffs.1],
            }],
        );
        let (mut feasible_pts, mut infeasible_pts) = (Vec::new(), Vec::new());
        for x0 in (c.b0.0 as i32)..=(c.b0.1 as i32) {
            for x1 in (c.b1.0 as i32)..=(c.b1.1 as i32) {
                let pt = [f64::from(x0), f64::from(x1)];
                let v = c.coeffs.0 * pt[0] + c.coeffs.1 * pt[1];
                if v >= lhs - 1e-9 && v <= rhs + 1e-9 {
                    feasible_pts.push(pt);
                } else {
                    infeasible_pts.push(pt);
                }
            }
        }
        assert!(
            !feasible_pts.is_empty() && !infeasible_pts.is_empty(),
            "{}",
            c.name
        );
        for &pt in &feasible_pts {
            let dbg = DebugSolution::new(pt.to_vec(), 1e-6);
            let init = PresolveState::init(&prob, Some(&dbg));
            assert!(init.is_ok(), "{}: init failed", c.name);
            let Ok(mut st) = init else { return };
            let act = compute_row_activity(&st.row_cols[0], &st.row_vals[0], &st.lb, &st.ub);
            assert!(
                tighten_one_sided_row_coeffs(&mut st, 0, act, is_le),
                "{}",
                c.name
            );
            assert!(
                st.row_vals[0][0].abs() < c.coeffs.0.abs() - 1.0,
                "{}",
                c.name
            );
            let ok = |p: [f64; 2]| {
                let v: f64 = st.row_cols[0]
                    .iter()
                    .zip(&st.row_vals[0])
                    .map(|(&col, &a)| a * p[col])
                    .sum();
                v >= st.row_lhs[0] - 1e-9 && v <= st.row_rhs[0] + 1e-9
            };
            assert!(
                feasible_pts.iter().all(|&p| ok(p)) && infeasible_pts.iter().all(|&p| !ok(p)),
                "{}",
                c.name
            );
        }
        let best_obj = feasible_pts
            .iter()
            .map(|p| -p[0] + p[1])
            .fold(f64::INFINITY, f64::min);
        let out = solve_mip(&prob, &SolveConfig::default());
        assert_eq!(out.stats.status, SolveStatus::Optimal, "{}", c.name);
        assert!(
            (out.stats.primal_bound.unwrap_or(f64::NAN) - best_obj).abs() < 1e-6,
            "{}",
            c.name
        );
    }

    #[test]
    fn sparsify_cancels_nonzeros_and_gcd_tightens_soundly() {
        let prob = MipProblem::new(
            "spar_gcd".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            (0..4)
                .map(|k| Variable {
                    name: format!("x{k}"),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1.0,
                })
                .collect(),
            vec![
                ConstraintRow {
                    name: "eq".into(),
                    sense: RowSense::Eq,
                    lhs: 1.0,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                    vals: vec![1.0, 1.0, 1.0],
                },
                ConstraintRow {
                    name: "dense".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 2.0,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(3)],
                    vals: vec![1.0, 1.0, 1.0, 1.0],
                },
                ConstraintRow {
                    name: "gcd".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 3.0,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(3)],
                    vals: vec![2.0, 2.0, 2.0],
                },
            ],
        );
        let dbg = DebugSolution::new(vec![0.0, 0.0, 1.0, 1.0], 1e-6);
        let out = presolve_mip(&prob, Some(&dbg));
        assert_ne!(out.status, PresolveStatus::Infeasible);
        assert!(out.reduced.rows.iter().map(|r| r.cols.len()).sum::<usize>() < 10);
    }

    #[test]
    fn mode_ratio_sparsify_picks_dominant_ratio_over_lowest_degree_pivot() {
        let prob = MipProblem::new(
            "mode_ratio".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            (0..6)
                .map(|k| Variable {
                    name: format!("v{k}"),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1.0,
                })
                .collect(),
            vec![
                ConstraintRow {
                    name: "eq".into(),
                    sense: RowSense::Eq,
                    lhs: 1.0,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(3), ColIdx(4)],
                    vals: vec![1.0, 1.0, 1.0, 1.0, 1.0],
                },
                ConstraintRow {
                    name: "target".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 5.0,
                    cols: vec![
                        ColIdx(0),
                        ColIdx(1),
                        ColIdx(2),
                        ColIdx(3),
                        ColIdx(4),
                        ColIdx(5),
                    ],
                    vals: vec![3.0, 2.0, 2.0, 2.0, 2.0, 1.0],
                },
                ConstraintRow {
                    name: "deg1".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 2.0,
                    cols: vec![ColIdx(1), ColIdx(2), ColIdx(3), ColIdx(4)],
                    vals: vec![1.0, 2.0, 3.0, 4.0],
                },
            ],
        );
        let dbg = DebugSolution::new(vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0], 1e-6);
        let Ok(mut st) = PresolveState::init(&prob, Some(&dbg)) else {
            return;
        };
        assert_eq!(
            run_sparsify(&mut st, Budget::unbounded()),
            PassResult::Changed
        );
        assert_eq!(st.row_cols[1].len(), 2);
        assert!((st.row_rhs[1] - 3.0).abs() < 1e-9);
    }

    #[test]
    fn sparsify_keeps_tiny_residual_on_unbounded_variable() {
        let prob = MipProblem::new(
            "unbounded_cancel".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 1e10,
                    obj: 0.0,
                },
                Variable {
                    name: "x1".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 1e10,
                    obj: 0.0,
                },
                Variable {
                    name: "x2".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: f64::INFINITY,
                    obj: 1.0,
                },
                Variable {
                    name: "x3".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: 0.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "eq".into(),
                    sense: RowSense::Eq,
                    lhs: 1e10,
                    rhs: 1e10,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                    vals: vec![1.0, 1.0, 1.0],
                },
                ConstraintRow {
                    name: "target".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1e10 + 0.25,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(3)],
                    vals: vec![1.0, 1.0, 1.000_000_000_05, 1.0],
                },
            ],
        );
        let dbg = DebugSolution::new(vec![5e9, 0.0, 5e9, 0.0], 1e-6);
        let Ok(mut st) = PresolveState::init(&prob, Some(&dbg)) else {
            return;
        };
        let _ = run_sparsify(&mut st, Budget::unbounded());
        let pos_x2 = st.row_cols[1].iter().position(|&c| c == 2);
        assert!(pos_x2.is_some());
        if let Some(p) = pos_x2 {
            assert!(st.row_vals[1][p] > 1e-11);
        }
    }

    #[test]
    fn general_integer_coeff_tightening_exhaustive_all_four_cases() {
        for c in [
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
        ] {
            verify_gen_int_case(&c);
        }
    }

    #[test]
    fn general_integer_coeff_tightening_skips_huge_bounds_safely() {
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
        assert_eq!(pre.stats.coeffs_tightened, 0);
    }
}
