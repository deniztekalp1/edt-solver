//! FBBT, redundant row detection, integer/binary coefficient tightening, and parallel row merging.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::state::{
    PassResult, PresolveState, RowActivity, count_unfixed_nz, next_stamp,
};
use crate::presolve::{BOUND_TOL, FEAS_TOL};
use crate::problem::VarType;
use crate::row_activity::{
    ColBoundDelta, IncRowAct, RowActSlot, RowDirtyQueue, round_int_bound, tighten_one_sided_coeffs,
};

pub(super) type ColRowEntries = Vec<Vec<(usize, u32)>>;

#[inline]
fn unfixed_row_terms<'a>(
    st: &'a PresolveState<'_>,
    i: usize,
) -> impl Iterator<Item = (usize, f64)> + 'a {
    st.row_cols[i]
        .iter()
        .copied()
        .zip(st.row_vals[i].iter().copied())
        .filter(|&(j, a)| a != 0.0 && !st.substituted[j] && !st.is_fixed(j))
}

#[inline]
fn visit_row_terms(
    st: &PresolveState<'_>,
    i: usize,
    mut on_unfixed: impl FnMut(usize, f64) -> bool,
) -> Option<f64> {
    let mut shift = 0.0_f64;
    for (&j, &a) in st.row_cols[i].iter().zip(&st.row_vals[i]) {
        if a == 0.0 || st.substituted[j] {
            continue;
        }
        if st.is_fixed(j) {
            shift += a * f64::midpoint(st.lb[j], st.ub[j]);
        } else if !on_unfixed(j, a) {
            return None;
        }
    }
    Some(shift)
}

enum RowFbbtStep {
    Infeasible,
    Unchanged,
    Changed {
        recheck_self: bool,
        coeffs_changed: bool,
    },
}

struct FbbtDelta {
    col: usize,
    is_lower: bool,
    prev: f64,
    new_b: f64,
}

fn build_col_entries_budgeted(st: &PresolveState<'_>, budget: Budget) -> Option<ColRowEntries> {
    let mut col_entries: ColRowEntries = vec![Vec::new(); st.num_vars()];
    for i in 0..st.active_rows.len() {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return None;
        }
        if !st.active_rows[i] {
            continue;
        }
        for (pos, (&j, &a)) in st.row_cols[i].iter().zip(st.row_vals[i].iter()).enumerate() {
            if a != 0.0 && !st.substituted[j] {
                col_entries[j].push((i, pos as u32));
            }
        }
    }
    Some(col_entries)
}

#[inline]
fn presolve_row_should_enqueue(
    act: IncRowAct,
    affects_min: bool,
    lhs: f64,
    rhs: f64,
    max_span: f64,
) -> bool {
    if act.side_can_trigger(affects_min, lhs, rhs, max_span, FEAS_TOL) {
        return true;
    }
    if affects_min {
        if lhs.is_finite() && act.inf_min == 0 {
            if act.fin_min >= lhs - 1e-6 {
                return true;
            }
            if !rhs.is_finite()
                && (!max_span.is_finite()
                    || (lhs - act.fin_min) <= max_span + 1e-6 * (1.0 + lhs.abs() + max_span))
            {
                return true;
            }
        }
    } else if rhs.is_finite() && act.inf_max == 0 {
        if act.fin_max <= rhs + 1e-6 {
            return true;
        }
        if !lhs.is_finite()
            && (!max_span.is_finite()
                || (act.fin_max - rhs) <= max_span + 1e-6 * (1.0 + rhs.abs() + max_span))
        {
            return true;
        }
    }
    false
}

struct FbbtSweepBuf {
    touched_cols: Vec<usize>,
    col_touched: Vec<bool>,
    deltas: Vec<FbbtDelta>,
    requeue: Vec<usize>,
    changed: bool,
}

impl FbbtSweepBuf {
    fn step_row(&mut self, st: &mut PresolveState<'_>, i: usize) -> bool {
        if !st.active_rows[i] {
            return true;
        }
        let (inc, span) =
            IncRowAct::scan_outward::<true>(&st.row_cols[i], &st.row_vals[i], &st.lb, &st.ub);
        self.deltas.clear();
        match process_fbbt_row(st, i, (inc, span), &mut self.deltas) {
            RowFbbtStep::Infeasible => false,
            RowFbbtStep::Changed { recheck_self, .. } => {
                self.changed = true;
                for d in &self.deltas {
                    if !std::mem::replace(&mut self.col_touched[d.col], true) {
                        self.touched_cols.push(d.col);
                    }
                }
                if recheck_self && st.active_rows[i] {
                    self.requeue.push(i);
                }
                true
            }
            RowFbbtStep::Unchanged => true,
        }
    }
}

/// Runs Pass A (FBBT + redundancy) and Pass B (binary & general integer coefficient tightening)
/// with an internal dirty-row propagation queue. Returns `(result, converged)`.
pub(super) fn run_fbbt_and_coeff_tightening(
    st: &mut PresolveState<'_>,
    budget: Budget,
    col_entries_cache: &mut Option<ColRowEntries>,
) -> (PassResult, bool) {
    let mut buf = FbbtSweepBuf {
        touched_cols: Vec::new(),
        col_touched: vec![false; st.num_vars()],
        deltas: Vec::new(),
        requeue: Vec::new(),
        changed: false,
    };

    for i in 0..st.active_rows.len() {
        if i.is_multiple_of(1024) && budget.is_time_exceeded() {
            return (PassResult::from_bool(buf.changed), false);
        }
        if !buf.step_row(st, i) {
            return (PassResult::Infeasible, false);
        }
    }

    // If only coefficients tightened without bound changes, recheck those rows directly first.
    if buf.touched_cols.is_empty() && !buf.requeue.is_empty() {
        let prev = std::mem::take(&mut buf.requeue);
        for i in prev {
            if !buf.step_row(st, i) {
                return (PassResult::Infeasible, false);
            }
        }
    }

    if buf.touched_cols.is_empty() && buf.requeue.is_empty() {
        return (PassResult::from_bool(buf.changed), true);
    }

    let (prop_res, converged) = propagate_fbbt_dirty_queue(
        st,
        budget,
        &buf.touched_cols,
        &buf.requeue,
        col_entries_cache,
    );
    if prop_res.fold(&mut buf.changed) {
        (PassResult::from_bool(buf.changed), converged)
    } else {
        (PassResult::Infeasible, false)
    }
}

/// Propagates FBBT + coefficient tightening strictly from `seed_cols` using a cached incidence list.
pub(super) fn run_fbbt_dirty_seed(
    st: &mut PresolveState<'_>,
    budget: Budget,
    seed_cols: &[usize],
    col_entries_cache: &mut Option<ColRowEntries>,
) -> (PassResult, bool) {
    if seed_cols.is_empty() {
        return (PassResult::Unchanged, true);
    }
    propagate_fbbt_dirty_queue(st, budget, seed_cols, &[], col_entries_cache)
}

fn propagate_fbbt_dirty_queue(
    st: &mut PresolveState<'_>,
    budget: Budget,
    seed_cols: &[usize],
    seed_rows: &[usize],
    col_entries_cache: &mut Option<ColRowEntries>,
) -> (PassResult, bool) {
    let cur_m = st.active_rows.len();
    if col_entries_cache.is_none() {
        let Some(built) = build_col_entries_budgeted(st, budget) else {
            return (PassResult::Unchanged, false);
        };
        *col_entries_cache = Some(built);
    }
    let Some(col_entries) = col_entries_cache.as_deref() else {
        return (PassResult::Unchanged, false);
    };
    let mut queue = RowDirtyQueue::new(cur_m);
    for &r in seed_rows {
        queue.push_if(r, st.active_rows[r]);
    }
    for &j in seed_cols {
        for &(r, _) in &col_entries[j] {
            queue.push_if(r, st.active_rows[r]);
        }
    }

    let mut slots = vec![RowActSlot::default(); cur_m];
    let mut spans = vec![f64::INFINITY; cur_m];
    let mut valid = vec![false; cur_m];

    let max_pops = (cur_m * 4).clamp(4_096, 500_000);
    let (mut pops, mut changed, mut converged) = (0usize, false, true);
    let mut row_deltas: Vec<FbbtDelta> = Vec::new();

    while let Some(i) = queue.pop() {
        if !st.active_rows[i] {
            continue;
        }
        if pops >= max_pops || (pops.is_multiple_of(512) && budget.is_time_exceeded()) {
            converged = false;
            break;
        }
        pops += 1;
        let mut inc = slots[i].to_act();
        if !valid[i]
            || inc.needs_exact_refresh()
            || inc.near_boundary_drift(st.row_lhs[i], st.row_rhs[i], FEAS_TOL)
        {
            let (a, sp) =
                IncRowAct::scan_outward::<true>(&st.row_cols[i], &st.row_vals[i], &st.lb, &st.ub);
            slots[i] = RowActSlot::from_act(a, 1, true);
            spans[i] = sp;
            valid[i] = true;
            inc = a;
        }
        #[cfg(feature = "paranoia")]
        inc.assert_sound_against::<true>(
            &st.row_cols[i],
            &st.row_vals[i],
            &st.lb,
            &st.ub,
            "presolve_fbbt",
        );

        row_deltas.clear();
        match process_fbbt_row(st, i, (inc, spans[i]), &mut row_deltas) {
            RowFbbtStep::Infeasible => return (PassResult::Infeasible, false),
            RowFbbtStep::Changed {
                recheck_self,
                coeffs_changed,
            } => {
                changed = true;
                for d in &row_deltas {
                    let cd = ColBoundDelta::new(d.prev, d.new_b);
                    for &(r, pos) in &col_entries[d.col] {
                        if !st.active_rows[r] {
                            continue;
                        }
                        if valid[r] {
                            let a = st.row_vals[r][pos as usize];
                            let affects_min = slots[r].apply_col_delta(a, d.is_lower, cd);
                            if !queue.is_queued(r)
                                && presolve_row_should_enqueue(
                                    slots[r].to_act(),
                                    affects_min,
                                    st.row_lhs[r],
                                    st.row_rhs[r],
                                    spans[r],
                                )
                            {
                                queue.push(r);
                            }
                        } else {
                            queue.push(r);
                        }
                    }
                }
                if coeffs_changed && st.active_rows[i] {
                    valid[i] = false;
                }
                queue.push_if(i, recheck_self && st.active_rows[i]);
            }
            RowFbbtStep::Unchanged => {}
        }
    }

    (PassResult::from_bool(changed), converged)
}

fn process_fbbt_row(
    st: &mut PresolveState<'_>,
    i: usize,
    inc_span: (IncRowAct, f64),
    deltas: &mut Vec<FbbtDelta>,
) -> RowFbbtStep {
    let (inc, max_span) = inc_span;
    let act = inc.as_row_activity();
    let (mut lhs, mut rhs) = (st.row_lhs[i], st.row_rhs[i]);
    if act.violated_side(lhs, rhs, FEAS_TOL).is_some() {
        return RowFbbtStep::Infeasible;
    }

    let (lb_red, ub_red) = act.side_redundancy(lhs, rhs, 1e-7);
    if lb_red && ub_red {
        st.active_rows[i] = false;
        st.stats.rows_removed += 1;
        return RowFbbtStep::Changed {
            recheck_self: false,
            coeffs_changed: false,
        };
    }

    let mut changed = false;
    if lhs.is_finite() && rhs.is_finite() && rhs - lhs > 1e-9 {
        if lb_red {
            lhs = f64::NEG_INFINITY;
            st.row_lhs[i] = lhs;
            changed = true;
        } else if ub_red {
            rhs = f64::INFINITY;
            st.row_rhs[i] = rhs;
            changed = true;
        }
    }

    let (check_rhs, check_lhs) = inc.sides_can_tighten_with_span(lhs, rhs, max_span);
    let mut row_bounds_changed = false;
    let mut coeff_inc = inc;
    if check_rhs || check_lhs {
        let sides = (check_lhs.then_some(lhs), check_rhs.then_some(rhs));
        for idx in 0..st.row_cols[i].len() {
            let j = st.row_cols[i][idx];
            let a = st.row_vals[i][idx];
            if a.abs() <= 1e-9 {
                continue;
            }
            let (old_l, old_u) = (st.lb[j], st.ub[j]);
            let Some(d) = act.derive_tightened_directed(st.var_types[j], sides, a, (old_l, old_u))
            else {
                continue;
            };
            if d.eff_l > d.eff_u + BOUND_TOL {
                return RowFbbtStep::Infeasible;
            }
            if let Some(dbg) = st.debug_sol.as_ref() {
                dbg.check_var_bound(ColIdx(j as u32), d.eff_l, d.eff_u, "presolve_fbbt");
            }
            if d.imp_l {
                st.lb[j] = d.eff_l;
                let _ = coeff_inc.apply_bound_delta(a, true, old_l, d.eff_l);
                deltas.push(FbbtDelta {
                    col: j,
                    is_lower: true,
                    prev: old_l,
                    new_b: d.eff_l,
                });
            }
            if d.imp_u {
                st.ub[j] = d.eff_u;
                let _ = coeff_inc.apply_bound_delta(a, false, old_u, d.eff_u);
                deltas.push(FbbtDelta {
                    col: j,
                    is_lower: false,
                    prev: old_u,
                    new_b: d.eff_u,
                });
            }
            if st.var_types[j] == VarType::Integer
                && d.eff_l >= -BOUND_TOL
                && d.eff_u <= 1.0 + BOUND_TOL
            {
                st.var_types[j] = VarType::Binary;
            }
            st.stats.bounds_tightened += 1;
            row_bounds_changed = true;
            changed = true;
        }
    }

    let coeffs_changed = lhs.is_finite() != rhs.is_finite() && {
        let coeff_act = if row_bounds_changed && coeff_inc.needs_exact_refresh() {
            IncRowAct::scan_outward::<true>(&st.row_cols[i], &st.row_vals[i], &st.lb, &st.ub)
                .0
                .as_row_activity()
        } else {
            coeff_inc.as_row_activity()
        };
        tighten_one_sided_row_coeffs(st, i, coeff_act, rhs.is_finite())
    };
    if changed || coeffs_changed {
        RowFbbtStep::Changed {
            recheck_self: row_bounds_changed || coeffs_changed,
            coeffs_changed,
        }
    } else {
        RowFbbtStep::Unchanged
    }
}

/// Tightens coefficients of binary and finite-bounded general integer variables in a one-sided
/// `<=` (`is_le = true`) or `>=` (`is_le = false`) row.
fn tighten_one_sided_row_coeffs(
    st: &mut PresolveState<'_>,
    i: usize,
    act: RowActivity,
    is_le: bool,
) -> bool {
    let side = if is_le {
        &mut st.row_rhs[i]
    } else {
        &mut st.row_lhs[i]
    };
    let n = tighten_one_sided_coeffs(
        (&st.row_cols[i], &mut st.row_vals[i]),
        (&st.var_types, &st.lb, &st.ub),
        side,
        act,
        is_le,
    );
    if n > 0 {
        st.stats.coeffs_tightened += n;
        st.check_row_paranoia(
            i,
            "presolve_coeff_tightening_le",
            "presolve_coeff_tightening_ge",
        );
    }
    n > 0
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
    let (mut cnt, mut min_c, mut min_a) = (0usize, usize::MAX, 0.0_f64);
    for (j, a) in unfixed_row_terms(st, i) {
        cnt += 1;
        if cnt > MAX_PARALLEL_ROW_LEN {
            return None;
        }
        if j < min_c {
            (min_c, min_a) = (j, a);
        }
    }
    if cnt < 2 || min_a.abs() <= 1e-12 {
        return None;
    }
    let h = unfixed_row_terms(st, i).fold(0u64, |acc, (j, a)| {
        let q = quantize_ratio_bits(a / min_a);
        let term = splitmix64((j as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ splitmix64(q));
        acc.wrapping_add(term)
    });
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
                (st.row_lhs[i], st.row_rhs[i]),
                (sig.shift, rep_sig.shift),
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
    let shift = visit_row_terms(st, i, |j, a| {
        pairs.push((j, a));
        pairs.len() <= MAX_PARALLEL_ROW_LEN
    })?;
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
    (lhs, rhs): (f64, f64),
    (shift, rep_shift): (f64, f64),
    scale: f64,
    err: f64,
) -> (f64, f64) {
    let map = |v: f64, e: f64, inf: f64| {
        if v.is_finite() {
            (v - shift + e) / scale + rep_shift
        } else {
            inf
        }
    };
    if scale > 0.0 {
        (
            map(lhs, -err, f64::NEG_INFINITY),
            map(rhs, err, f64::INFINITY),
        )
    } else {
        (
            map(rhs, err, f64::NEG_INFINITY),
            map(lhs, -err, f64::INFINITY),
        )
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
    let Some(col_rows) = st.build_col_incidence_budgeted(usize::MAX, budget) else {
        return PassResult::Unchanged;
    };
    let mut eq_rows = Vec::new();
    for i in 0..m {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            return PassResult::Unchanged;
        }
        if st.is_eq_row(i, 1e-11)
            && let len = count_unfixed_nz(st, i)
            && (2..=MAX_SPARSIFY_EQ_LEN).contains(&len)
        {
            eq_rows.push((len, i));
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
    let mut terms = Vec::new();
    let shift = visit_row_terms(st, r, |j, a| {
        if terms.iter().any(|&(c, _)| c == j) {
            return false;
        }
        terms.push((j, a));
        true
    })?;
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
        if a == 0.0 || st.substituted[j] {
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
        let (orig, new_v) = if mark[c] == stamp {
            (val_buf[c], val_buf[c] - scale * ae)
        } else {
            mark[c] = stamp;
            st.row_cols[target_r].push(c);
            (0.0, -scale * ae)
        };
        val_buf[c] = if orig != 0.0 && is_safe_cancel_zero(st, c, new_v, orig) {
            0.0
        } else {
            new_v
        };
    }
    let (new_cols, new_vals): (Vec<_>, Vec<_>) = st.row_cols[target_r]
        .iter()
        .filter_map(|&c| {
            let v = (mark[c] == stamp).then_some(val_buf[c])?;
            (v != 0.0 && (v.abs() > 1e-13 || !is_safe_cancel_zero(st, c, v, 0.0))).then_some((c, v))
        })
        .unzip();
    (st.row_cols[target_r], st.row_vals[target_r]) = (new_cols, new_vals);
    for side in [&mut st.row_lhs[target_r], &mut st.row_rhs[target_r]] {
        if side.is_finite() {
            *side -= scale * eq.rhs;
        }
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
        if (st.is_eq_row(i, 1e-11) && !check_implied_integer_eq(st, i).fold(&mut changed))
            || !check_pure_integer_gcd(st, i).fold(&mut changed)
        {
            return PassResult::Infeasible;
        }
    }
    PassResult::from_bool(changed)
}

fn check_implied_integer_eq(st: &mut PresolveState<'_>, i: usize) -> PassResult {
    let (mut cont_opt, mut int_terms) = (None, Vec::new());
    let Some(shift) = visit_row_terms(st, i, |j, a| {
        if st.var_types[j] == VarType::Continuous {
            if cont_opt.is_some() {
                return false;
            }
            cont_opt = Some((j, a));
        } else {
            int_terms.push(a);
        }
        true
    }) else {
        return PassResult::Unchanged;
    };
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
    let (nl, nu) = (
        round_int_bound(st.lb[y], true),
        round_int_bound(st.ub[y], false),
    );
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
    let (mut g, mut unfixed_cnt) = (0u64, 0usize);
    let Some(shift) = visit_row_terms(st, i, |j, a| {
        unfixed_cnt += 1;
        let rounded = a.round();
        if st.var_types[j] == VarType::Continuous
            || unfixed_cnt > MAX_GCD_ROW_LEN
            || (a - rounded).abs() > 1e-9
            || rounded.abs() > 1e9
        {
            return false;
        }
        g = gcd_u64(g, rounded.abs() as u64);
        g != 1
    }) else {
        return PassResult::Unchanged;
    };
    if g <= 1 || unfixed_cnt < 2 {
        return PassResult::Unchanged;
    }
    let (gf, mut tightened) = (g as f64, false);
    let mut tighten_side = |side: f64, is_lower: bool| {
        if !side.is_finite() {
            return side;
        }
        let q = (side - shift) / gf;
        let qr = round_int_bound(q, is_lower);
        tightened |= if is_lower {
            qr > q + 1e-6
        } else {
            qr < q - 1e-6
        };
        qr * gf + shift
    };
    let (new_lhs, new_rhs) = (
        tighten_side(st.row_lhs[i], true),
        tighten_side(st.row_rhs[i], false),
    );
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

    #[test]
    fn presolve_incremental_fbbt_and_coeff_tightening_preserve_boundary_witness() {
        // Boundary witness: x = (1, 1, 1, 2, 0.5) satisfies every row at or near equality.
        let prob = MipProblem::new(
            "presolve_inc_fbbt_witness".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".into(),
                    var_type: VarType::Binary,
                    lb: 1.0,
                    ub: 1.0,
                    obj: 0.0,
                },
                Variable {
                    name: "x1".into(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 0.0,
                },
                Variable {
                    name: "x2".into(),
                    var_type: VarType::Integer,
                    lb: 0.0,
                    ub: 10.0,
                    obj: 1.0,
                },
                Variable {
                    name: "x3".into(),
                    var_type: VarType::Integer,
                    lb: f64::NEG_INFINITY,
                    ub: f64::INFINITY,
                    obj: 0.0,
                },
                Variable {
                    name: "x4".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: 0.0,
                },
            ],
            vec![
                // Cancellation row: 1e14*x0 - 1e14*x1 + 0.3*x2 + 0.2*x4 <= 0.4
                ConstraintRow {
                    name: "cancel".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.4,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(4)],
                    vals: vec![1e14, -1e14, 0.3, 0.2],
                },
                // Infinite -> finite cascade: x3 - 2*x2 == 0
                ConstraintRow {
                    name: "link".into(),
                    sense: RowSense::Eq,
                    lhs: 0.0,
                    rhs: 0.0,
                    cols: vec![ColIdx(3), ColIdx(2)],
                    vals: vec![1.0, -2.0],
                },
                // Coeff-tightenable one-sided row: 5*x2 + 2*x3 <= 9  (at witness: 5 + 4 = 9)
                ConstraintRow {
                    name: "tighten".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 9.0,
                    cols: vec![ColIdx(2), ColIdx(3)],
                    vals: vec![5.0, 2.0],
                },
            ],
        );
        let witness = vec![1.0, 1.0, 1.0, 2.0, 0.5];
        let dbg = DebugSolution::new(witness.clone(), 1e-6);
        let Ok(mut st) = PresolveState::init(&prob, Some(&dbg)) else {
            return;
        };
        let mut cache = None;
        let (res, converged) =
            super::run_fbbt_and_coeff_tightening(&mut st, Budget::unbounded(), &mut cache);
        assert_eq!(res, PassResult::Changed);
        assert!(converged);
        // Dirty-seed follow-up must also keep the witness intact.
        let (res2, conv2) =
            super::run_fbbt_dirty_seed(&mut st, Budget::unbounded(), &[2, 3], &mut cache);
        assert_ne!(res2, PassResult::Infeasible);
        assert!(conv2);
        for (j, &w) in witness.iter().enumerate() {
            assert!(
                st.lb[j] <= w + 1e-9 && w <= st.ub[j] + 1e-9,
                "presolve FBBT cut off witness[{j}]={w}: [{}, {}]",
                st.lb[j],
                st.ub[j]
            );
        }
        // x1 must be fixed to 1.0, x2 ub tightened to <= 1.0, x3 ub tightened to <= 2.0.
        assert!((st.lb[1] - 1.0).abs() < 1e-9);
        assert!(st.ub[2] <= 1.0 + 1e-9);
        assert!(st.ub[3] <= 2.0 + 1e-9);
    }
}
