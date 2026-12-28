#[path = "row_agg_build.rs"]
mod build;

use crate::budget::Budget;
use crate::presolve::fbbt::splitmix64;
use crate::presolve::postsolve::{PresolveMap, RowAggKind};
use crate::presolve::row_agg::build::{CandidateGroup, rebuild_aggregated_problem};
use crate::problem::{MipProblem, RowSense, VarType};
use std::cmp::Ordering;

const ONE_BITS: u64 = 1.0_f64.to_bits();

/// Mode selector controlling which row kinds are eligible for aggregation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowAggModes {
    pub exact_one: bool,
    pub at_most_one: bool,
}

impl RowAggModes {
    pub const EXACT_ONE_ONLY: Self = Self {
        exact_one: true,
        at_most_one: false,
    };
    pub const AT_MOST_ONE_ONLY: Self = Self {
        exact_one: false,
        at_most_one: true,
    };
    pub const BOTH: Self = Self {
        exact_one: true,
        at_most_one: true,
    };

    #[inline]
    #[must_use]
    pub const fn any(self) -> bool {
        self.exact_one || self.at_most_one
    }
}

/// Result of one pass of exact interchangeable row aggregation.
#[derive(Debug, Clone)]
pub struct RowAggStep {
    pub reduced: MipProblem,
    pub map: PresolveMap,
    pub groups_merged: usize,
    pub rows_removed: usize,
    pub cols_removed: usize,
    pub nnz_delta: i64,
}

struct ColIncidence {
    col_entries: Vec<Vec<(usize, u64)>>,
    col_bad: Vec<bool>,
    row_has_dup: Vec<bool>,
}

struct ColFingerprints {
    sum_hash: Vec<u64>,
    xor_hash: Vec<u64>,
    deg: Vec<usize>,
}

struct SortedRow {
    row: usize,
    cols: Vec<usize>,
}

type CandidateBucket = (RowAggKind, usize, u64, u64, usize);

#[inline]
fn canonical_f64_bits(v: f64) -> u64 {
    if v == 0.0 {
        0.0_f64.to_bits()
    } else {
        v.to_bits()
    }
}

#[inline]
fn entry_hash(row_id: usize, val_bits: u64) -> u64 {
    let mixed = (row_id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ splitmix64(val_bits);
    splitmix64(mixed)
}

struct PrefilteredRows {
    cands: Vec<(RowAggKind, usize)>,
    col_in_cand: Vec<bool>,
}

fn prefilter_candidate_rows(
    problem: &MipProblem,
    modes: RowAggModes,
    budget: Budget,
) -> Option<PrefilteredRows> {
    let n = problem.num_vars();
    let mut col_exact_ok = vec![false; n];
    let mut col_at_most_ok = vec![false; n];
    for (c, v) in problem.vars.iter().enumerate() {
        let base_ok = matches!(v.var_type, VarType::Binary | VarType::Integer)
            && v.lb.is_finite()
            && v.lb == 0.0
            && v.obj.is_finite();
        if !base_ok {
            continue;
        }
        if (v.ub.is_finite() && v.ub >= 1.0) || v.ub == f64::INFINITY {
            col_exact_ok[c] = true;
        }
        if v.ub.is_finite() && v.ub.to_bits() == ONE_BITS {
            col_at_most_ok[c] = true;
        }
    }

    let mut cand_rows: Vec<(RowAggKind, usize)> = Vec::new();
    let mut col_in_cand = vec![false; n];
    let mut exact_cnt = 0usize;
    let mut at_most_cnt = 0usize;
    for (r, row) in problem.rows.iter().enumerate() {
        if r.is_multiple_of(4096) && budget.is_time_exceeded() {
            return None;
        }
        crate::work::add(1);
        if row.cols.len() < 2 || row.cols.len() != row.vals.len() {
            continue;
        }
        let kind = if modes.exact_one
            && row.sense == RowSense::Eq
            && row.lhs.to_bits() == ONE_BITS
            && row.rhs.to_bits() == ONE_BITS
        {
            RowAggKind::ExactlyOne
        } else if modes.at_most_one
            && row.sense == RowSense::Le
            && row.lhs == f64::NEG_INFINITY
            && row.rhs.to_bits() == ONE_BITS
        {
            RowAggKind::AtMostOne
        } else {
            continue;
        };
        if !row.vals.iter().all(|&a| a.to_bits() == ONE_BITS) {
            continue;
        }
        let cols_ok = match kind {
            RowAggKind::ExactlyOne => row
                .cols
                .iter()
                .all(|c| c.as_usize() < n && col_exact_ok[c.as_usize()]),
            RowAggKind::AtMostOne => row
                .cols
                .iter()
                .all(|c| c.as_usize() < n && col_at_most_ok[c.as_usize()]),
        };
        if !cols_ok {
            continue;
        }
        match kind {
            RowAggKind::ExactlyOne => exact_cnt += 1,
            RowAggKind::AtMostOne => at_most_cnt += 1,
        }
        cand_rows.push((kind, r));
        for &c in &row.cols {
            col_in_cand[c.as_usize()] = true;
        }
    }
    if exact_cnt < 2 && at_most_cnt < 2 {
        return None;
    }
    Some(PrefilteredRows {
        cands: cand_rows,
        col_in_cand,
    })
}

fn build_col_incidence(
    problem: &MipProblem,
    col_in_cand: &[bool],
    budget: Budget,
) -> Option<ColIncidence> {
    let n = problem.num_vars();
    let m = problem.num_rows();
    let mut col_entries: Vec<Vec<(usize, u64)>> = vec![Vec::new(); n];
    let mut last_row_seen = vec![usize::MAX; n];
    let mut col_bad = vec![false; n];
    let mut row_has_dup = vec![false; m];

    for (r, row) in problem.rows.iter().enumerate() {
        if r.is_multiple_of(4096) && budget.is_time_exceeded() {
            return None;
        }
        if row.sense == RowSense::Free {
            continue;
        }
        if row.cols.len() != row.vals.len() {
            return None;
        }
        let row_bounds_nan = row.lhs.is_nan() || row.rhs.is_nan();
        crate::work::add((row.cols.len() + 1) as u64);
        for (&col, &a) in row.cols.iter().zip(row.vals.iter()) {
            let c = col.as_usize();
            if c >= n {
                return None;
            }
            if !col_in_cand[c] {
                continue;
            }
            if last_row_seen[c] == r {
                col_bad[c] = true;
                row_has_dup[r] = true;
            } else {
                last_row_seen[c] = r;
            }
            if !a.is_finite() || row_bounds_nan {
                col_bad[c] = true;
            } else if a != 0.0 {
                col_entries[c].push((r, canonical_f64_bits(a)));
            }
        }
    }

    Some(ColIncidence {
        col_entries,
        col_bad,
        row_has_dup,
    })
}

fn cmp_option_key(
    problem: &MipProblem,
    col_entries: &[Vec<(usize, u64)>],
    r1: usize,
    c1: usize,
    r2: usize,
    c2: usize,
) -> Ordering {
    let o1 = canonical_f64_bits(problem.vars[c1].obj);
    let o2 = canonical_f64_bits(problem.vars[c2].obj);
    if o1 != o2 {
        return o1.cmp(&o2);
    }
    let e1 = &col_entries[c1];
    let e2 = &col_entries[c2];
    let len1 = e1.len().saturating_sub(1);
    let len2 = e2.len().saturating_sub(1);
    if len1 != len2 {
        return len1.cmp(&len2);
    }
    let mut i1 = 0usize;
    let mut i2 = 0usize;
    while i1 < e1.len() && i2 < e2.len() {
        if e1[i1].0 == r1 {
            i1 += 1;
            continue;
        }
        if e2[i2].0 == r2 {
            i2 += 1;
            continue;
        }
        let ord = e1[i1].cmp(&e2[i2]);
        if ord != Ordering::Equal {
            return ord;
        }
        i1 += 1;
        i2 += 1;
    }
    Ordering::Equal
}

fn cmp_sorted_rows(
    problem: &MipProblem,
    col_entries: &[Vec<(usize, u64)>],
    a: &SortedRow,
    b: &SortedRow,
) -> Ordering {
    for (&c1, &c2) in a.cols.iter().zip(b.cols.iter()) {
        let ord = cmp_option_key(problem, col_entries, a.row, c1, b.row, c2);
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

fn compute_col_fingerprints(
    inc: &ColIncidence,
    col_in_cand: &[bool],
    budget: Budget,
) -> Option<ColFingerprints> {
    let n = inc.col_entries.len();
    let mut sum_hash = vec![0u64; n];
    let mut xor_hash = vec![0u64; n];
    let mut deg = vec![0usize; n];
    for c in 0..n {
        if c.is_multiple_of(4096) && budget.is_time_exceeded() {
            return None;
        }
        if !col_in_cand[c] {
            continue;
        }
        let entries = &inc.col_entries[c];
        crate::work::add((entries.len() + 1) as u64);
        let mut s_h = 0u64;
        let mut x_h = 0u64;
        for &(r, bits) in entries {
            let h = entry_hash(r, bits);
            s_h = s_h.wrapping_add(h);
            x_h ^= h;
        }
        sum_hash[c] = s_h;
        xor_hash[c] = x_h;
        deg[c] = entries.len();
    }
    Some(ColFingerprints {
        sum_hash,
        xor_hash,
        deg,
    })
}

fn find_candidate_buckets(
    problem: &MipProblem,
    inc: &ColIncidence,
    pre_cands: &[(RowAggKind, usize)],
    budget: Budget,
    use_fingerprints: bool,
) -> Option<Vec<CandidateBucket>> {
    let n = problem.num_vars();
    let mut cand_rows: Vec<(RowAggKind, usize)> = Vec::with_capacity(pre_cands.len());
    let mut col_in_cand = vec![false; n];
    for &(kind, r) in pre_cands {
        let row = &problem.rows[r];
        if inc.row_has_dup[r] || row.cols.iter().any(|c| inc.col_bad[c.as_usize()]) {
            continue;
        }
        cand_rows.push((kind, r));
        for &c in &row.cols {
            col_in_cand[c.as_usize()] = true;
        }
    }
    if cand_rows.len() < 2 {
        return None;
    }

    let fps = if use_fingerprints {
        Some(compute_col_fingerprints(inc, &col_in_cand, budget)?)
    } else {
        None
    };

    let mut buckets: Vec<CandidateBucket> = Vec::with_capacity(cand_rows.len());
    for (idx, &(kind, r)) in cand_rows.iter().enumerate() {
        if idx.is_multiple_of(4096) && budget.is_time_exceeded() {
            return None;
        }
        let row = &problem.rows[r];
        let q = row.cols.len();
        crate::work::add((q + 1) as u64);
        let Some(ref fp) = fps else {
            buckets.push((kind, q, 0, 0, r));
            continue;
        };
        let self_h = entry_hash(r, ONE_BITS);
        let mut row_fp_sum = 0u64;
        let mut row_fp_xor = 0u64;
        for &col in &row.cols {
            let c = col.as_usize();
            let ext_sum = fp.sum_hash[c].wrapping_sub(self_h);
            let ext_xor = fp.xor_hash[c] ^ self_h;
            let ext_deg = fp.deg[c].saturating_sub(1) as u64;
            let obj_bits = canonical_f64_bits(problem.vars[c].obj);
            let opt_h = splitmix64(
                splitmix64(obj_bits)
                    ^ splitmix64(ext_deg).rotate_left(13)
                    ^ splitmix64(ext_sum).rotate_left(29)
                    ^ splitmix64(ext_xor).rotate_left(47),
            );
            row_fp_sum = row_fp_sum.wrapping_add(opt_h);
            row_fp_xor ^= opt_h;
        }
        buckets.push((kind, q, row_fp_sum, row_fp_xor, r));
    }

    buckets.sort_unstable();
    crate::work::add((buckets.len() as u64).saturating_mul(2));
    Some(buckets)
}

struct BucketCollector {
    col_stamp: Vec<u32>,
    stamp: u32,
    groups: Vec<CandidateGroup>,
}

fn extract_bucket_groups(
    problem: &MipProblem,
    inc: &ColIncidence,
    bucket: &[CandidateBucket],
    kind: RowAggKind,
    q: usize,
    budget: Budget,
    out: &mut BucketCollector,
) -> bool {
    let mut valid_rows: Vec<SortedRow> = Vec::with_capacity(bucket.len());
    for &(_, _, _, _, r) in bucket {
        if budget.is_time_exceeded() {
            return false;
        }
        let mut cols: Vec<usize> = problem.rows[r].cols.iter().map(|c| c.as_usize()).collect();
        cols.sort_unstable_by(|&c1, &c2| {
            cmp_option_key(problem, &inc.col_entries, r, c1, r, c2).then_with(|| c1.cmp(&c2))
        });
        crate::work::add((cols.len() as u64).saturating_mul(2));
        let has_dup_opt = cols.windows(2).any(|w| {
            cmp_option_key(problem, &inc.col_entries, r, w[0], r, w[1]) == Ordering::Equal
        });
        if !has_dup_opt {
            valid_rows.push(SortedRow { row: r, cols });
        }
    }
    if valid_rows.len() < 2 {
        return true;
    }

    valid_rows.sort_unstable_by(|a, b| {
        cmp_sorted_rows(problem, &inc.col_entries, a, b).then_with(|| a.row.cmp(&b.row))
    });
    crate::work::add((valid_rows.len() as u64).saturating_mul(q as u64));

    let mut run_start = 0usize;
    while run_start < valid_rows.len() {
        let mut run_end = run_start + 1;
        while run_end < valid_rows.len()
            && cmp_sorted_rows(
                problem,
                &inc.col_entries,
                &valid_rows[run_start],
                &valid_rows[run_end],
            ) == Ordering::Equal
        {
            run_end += 1;
        }
        if run_end - run_start >= 2 {
            out.stamp = out.stamp.wrapping_add(1);
            if out.stamp == 0 {
                out.col_stamp.fill(0);
                out.stamp = 1;
            }
            let mut kept_rows = Vec::with_capacity(run_end - run_start);
            let mut kept_cols = Vec::with_capacity(run_end - run_start);
            for sr in &valid_rows[run_start..run_end] {
                if sr.cols.iter().any(|&c| out.col_stamp[c] == out.stamp) {
                    continue;
                }
                for &c in &sr.cols {
                    out.col_stamp[c] = out.stamp;
                }
                kept_rows.push(sr.row);
                kept_cols.push(sr.cols.clone());
            }
            if kept_rows.len() >= 2 {
                out.groups.push(CandidateGroup {
                    kind,
                    rows: kept_rows,
                    row_cols: kept_cols,
                });
            }
        }
        run_start = run_end;
    }
    true
}

fn extract_exact_groups(
    problem: &MipProblem,
    inc: &ColIncidence,
    buckets: &[CandidateBucket],
    budget: Budget,
) -> Option<Vec<CandidateGroup>> {
    let mut out = BucketCollector {
        col_stamp: vec![0u32; problem.num_vars()],
        stamp: 0,
        groups: Vec::new(),
    };
    let mut start = 0usize;
    while start < buckets.len() {
        if budget.is_time_exceeded() {
            return None;
        }
        let (kind, q, fp_sum, fp_xor, _) = buckets[start];
        let mut end = start + 1;
        while end < buckets.len()
            && buckets[end].0 == kind
            && buckets[end].1 == q
            && buckets[end].2 == fp_sum
            && buckets[end].3 == fp_xor
        {
            end += 1;
        }
        if end - start >= 2
            && !extract_bucket_groups(
                problem,
                inc,
                &buckets[start..end],
                kind,
                q,
                budget,
                &mut out,
            )
        {
            return None;
        }
        start = end;
    }
    Some(out.groups)
}

fn select_disjoint_groups(mut groups: Vec<CandidateGroup>, n: usize) -> Vec<CandidateGroup> {
    groups.sort_unstable_by(|a, b| {
        b.saved_cols()
            .cmp(&a.saved_cols())
            .then_with(|| a.rows.cmp(&b.rows))
    });
    let mut used_col = vec![false; n];
    let mut selected = Vec::new();
    for grp in groups {
        if grp.row_cols.iter().flatten().any(|&c| used_col[c]) {
            continue;
        }
        for &c in grp.row_cols.iter().flatten() {
            used_col[c] = true;
        }
        selected.push(grp);
    }
    selected
}

fn aggregate_interchangeable_rows_impl(
    problem: &MipProblem,
    modes: RowAggModes,
    budget: Budget,
    use_fingerprints: bool,
) -> Option<RowAggStep> {
    if !modes.any()
        || !problem.obj_offset.is_finite()
        || problem.num_vars() < 4
        || problem.num_rows() < 2
        || budget.is_time_exceeded()
    {
        return None;
    }
    let pre = prefilter_candidate_rows(problem, modes, budget)?;
    let inc = build_col_incidence(problem, &pre.col_in_cand, budget)?;
    let buckets = find_candidate_buckets(problem, &inc, &pre.cands, budget, use_fingerprints)?;
    let groups = extract_exact_groups(problem, &inc, &buckets, budget)?;
    if groups.is_empty() || budget.is_time_exceeded() {
        return None;
    }
    let selected = select_disjoint_groups(groups, problem.num_vars());
    if selected.is_empty() || budget.is_time_exceeded() {
        return None;
    }
    rebuild_aggregated_problem(problem, &selected, budget)
}

/// Runs one exact pass of interchangeable row aggregation with the selected `modes`.
///
/// Returns `None` if no column-disjoint groups can be merged or if `budget` expires before
/// commit (never committing partial groups).
#[must_use]
pub fn aggregate_interchangeable_rows_with_modes(
    problem: &MipProblem,
    modes: RowAggModes,
    budget: Budget,
) -> Option<RowAggStep> {
    aggregate_interchangeable_rows_impl(problem, modes, budget, true)
}

#[doc(hidden)]
#[must_use]
pub fn aggregate_interchangeable_rows_with_modes_forced_collision(
    problem: &MipProblem,
    modes: RowAggModes,
    budget: Budget,
) -> Option<RowAggStep> {
    aggregate_interchangeable_rows_impl(problem, modes, budget, false)
}

/// Runs one exact pass of interchangeable exactly-one row aggregation on `problem`.
///
/// Returns `None` if no column-disjoint groups can be merged or if `budget` expires before
/// commit (never committing partial groups).
#[must_use]
pub fn aggregate_interchangeable_rows_once(
    problem: &MipProblem,
    budget: Budget,
) -> Option<RowAggStep> {
    aggregate_interchangeable_rows_with_modes(problem, RowAggModes::EXACT_ONE_ONLY, budget)
}

#[doc(hidden)]
#[must_use]
pub fn aggregate_interchangeable_rows_once_forced_collision(
    problem: &MipProblem,
    budget: Budget,
) -> Option<RowAggStep> {
    aggregate_interchangeable_rows_with_modes_forced_collision(
        problem,
        RowAggModes::EXACT_ONE_ONLY,
        budget,
    )
}
