//! Exact interchangeable exactly-one row aggregation presolve pass.
//!
//! Detects groups of `m >= 2` column-disjoint equality rows `sum_{k=0..q-1} x_{r,k} = 1`
//! (`q >= 2`) over nonnegative integer/binary variables (`lb == 0.0`, `ub >= 1.0` or `+inf`)
//! whose option profiles `(obj, external_incidence)` match bit-for-bit identically, and replaces
//! each group with `q` integer count variables `y_k in [0, m]` summing to `m`.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::fbbt::splitmix64;
use crate::presolve::postsolve::{PostsolveOp, PresolveMap, RowAggregationOp};
use crate::problem::{ConstraintRow, MipProblem, RowSense, VarType, Variable};
use std::cmp::Ordering;

const ONE_BITS: u64 = 1.0_f64.to_bits();

/// Result of one pass of exact interchangeable exactly-one row aggregation.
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

struct CandidateGroup {
    rows: Vec<usize>,
    row_cols: Vec<Vec<usize>>,
}

impl CandidateGroup {
    fn saved_cols(&self) -> usize {
        self.rows
            .len()
            .saturating_sub(1)
            .saturating_mul(self.row_cols[0].len())
    }
}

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

fn build_col_incidence(problem: &MipProblem, budget: Budget) -> Option<ColIncidence> {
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
    budget: Budget,
    use_fingerprints: bool,
) -> Option<Vec<(usize, u64, u64, usize)>> {
    let n = problem.num_vars();
    let col_eligible: Vec<bool> = problem
        .vars
        .iter()
        .enumerate()
        .map(|(c, v)| {
            !inc.col_bad[c]
                && matches!(v.var_type, VarType::Binary | VarType::Integer)
                && v.lb.is_finite()
                && v.lb == 0.0
                && ((v.ub.is_finite() && v.ub >= 1.0) || v.ub == f64::INFINITY)
                && v.obj.is_finite()
        })
        .collect();

    let mut cand_rows = Vec::new();
    let mut col_in_cand = vec![false; n];
    for (r, row) in problem.rows.iter().enumerate() {
        if r.is_multiple_of(4096) && budget.is_time_exceeded() {
            return None;
        }
        let is_cand = row.sense == RowSense::Eq
            && row.lhs.to_bits() == ONE_BITS
            && row.rhs.to_bits() == ONE_BITS
            && row.cols.len() >= 2
            && !inc.row_has_dup[r]
            && row.vals.iter().all(|&a| a.to_bits() == ONE_BITS)
            && row.cols.iter().all(|c| col_eligible[c.as_usize()]);
        if is_cand {
            cand_rows.push(r);
            for &c in &row.cols {
                col_in_cand[c.as_usize()] = true;
            }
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

    let mut buckets: Vec<(usize, u64, u64, usize)> = Vec::with_capacity(cand_rows.len());
    for (idx, &r) in cand_rows.iter().enumerate() {
        if idx.is_multiple_of(4096) && budget.is_time_exceeded() {
            return None;
        }
        let row = &problem.rows[r];
        let q = row.cols.len();
        crate::work::add((q + 1) as u64);
        let Some(ref fp) = fps else {
            buckets.push((q, 0, 0, r));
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
        buckets.push((q, row_fp_sum, row_fp_xor, r));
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
    bucket: &[(usize, u64, u64, usize)],
    q: usize,
    budget: Budget,
    out: &mut BucketCollector,
) -> bool {
    let mut valid_rows: Vec<SortedRow> = Vec::with_capacity(bucket.len());
    for &(_, _, _, r) in bucket {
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
    buckets: &[(usize, u64, u64, usize)],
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
        let (q, fp_sum, fp_xor, _) = buckets[start];
        let mut end = start + 1;
        while end < buckets.len()
            && buckets[end].0 == q
            && buckets[end].1 == fp_sum
            && buckets[end].2 == fp_xor
        {
            end += 1;
        }
        if end - start >= 2
            && !extract_bucket_groups(problem, inc, &buckets[start..end], q, budget, &mut out)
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

fn build_reduced_rows(
    problem: &MipProblem,
    row_is_rep: &[Option<usize>],
    row_removed: &[bool],
    orig_to_reduced: &[Option<usize>],
    rows_removed: usize,
    budget: Budget,
) -> Option<Vec<ConstraintRow>> {
    let mut reduced_rows: Vec<ConstraintRow> =
        Vec::with_capacity(problem.num_rows() - rows_removed);
    for (r, row) in problem.rows.iter().enumerate() {
        if r.is_multiple_of(4096) && budget.is_time_exceeded() {
            return None;
        }
        if row_removed[r] {
            continue;
        }
        crate::work::add((row.cols.len() + 1) as u64);
        let (r_cols, r_vals): (Vec<ColIdx>, Vec<f64>) = row
            .cols
            .iter()
            .zip(row.vals.iter())
            .filter_map(|(&c, &a)| orig_to_reduced[c.as_usize()].map(|rc| (ColIdx(rc as u32), a)))
            .unzip();
        let (sense, lhs, rhs, vals) = if let Some(gm) = row_is_rep[r] {
            let gm_f = gm as f64;
            (RowSense::Eq, gm_f, gm_f, vec![1.0; r_cols.len()])
        } else {
            (row.sense, row.lhs, row.rhs, r_vals)
        };
        reduced_rows.push(ConstraintRow {
            name: row.name.clone(),
            sense,
            lhs,
            rhs,
            cols: r_cols,
            vals,
        });
    }
    Some(reduced_rows)
}

fn rebuild_aggregated_problem(
    problem: &MipProblem,
    selected: &[CandidateGroup],
    budget: Budget,
) -> Option<RowAggStep> {
    let n = problem.num_vars();
    let m = problem.num_rows();
    let mut row_is_rep: Vec<Option<usize>> = vec![None; m];
    let mut row_removed = vec![false; m];
    let mut col_is_rep: Vec<Option<usize>> = vec![None; n];
    let mut col_removed = vec![false; n];
    let mut rows_removed = 0usize;
    let mut cols_removed = 0usize;

    for grp in selected {
        let gm = grp.rows.len();
        let gq = grp.row_cols[0].len();
        row_is_rep[grp.rows[0]] = Some(gm);
        for &r in &grp.rows[1..] {
            row_removed[r] = true;
            rows_removed += 1;
        }
        for &c in &grp.row_cols[0] {
            col_is_rep[c] = Some(gm);
        }
        for r_cols in &grp.row_cols[1..] {
            for &c in r_cols {
                col_removed[c] = true;
            }
        }
        cols_removed += (gm - 1) * gq;
    }

    let mut orig_to_reduced: Vec<Option<usize>> = vec![None; n];
    let mut reduced_to_orig: Vec<usize> = Vec::with_capacity(n - cols_removed);
    let mut reduced_vars: Vec<Variable> = Vec::with_capacity(n - cols_removed);
    for (c, var) in problem.vars.iter().enumerate() {
        if col_removed[c] {
            continue;
        }
        let red_c = reduced_vars.len();
        orig_to_reduced[c] = Some(red_c);
        reduced_to_orig.push(c);
        let mut new_var = var.clone();
        if let Some(gm) = col_is_rep[c] {
            new_var.var_type = VarType::Integer;
            new_var.lb = 0.0;
            new_var.ub = gm as f64;
        }
        reduced_vars.push(new_var);
    }
    crate::work::add(n as u64);

    let reduced_rows = build_reduced_rows(
        problem,
        &row_is_rep,
        &row_removed,
        &orig_to_reduced,
        rows_removed,
        budget,
    )?;

    let mut postsolve_ops = Vec::with_capacity(selected.len());
    for grp in selected {
        let num_rows = grp.rows.len();
        let num_options = grp.row_cols[0].len();
        let mut row_option_cols = Vec::with_capacity(num_rows * num_options);
        for cols in &grp.row_cols {
            row_option_cols.extend_from_slice(cols);
        }
        postsolve_ops.push(PostsolveOp::RowAggregation(RowAggregationOp {
            num_rows,
            num_options,
            row_option_cols,
        }));
    }

    if budget.is_time_exceeded() {
        return None;
    }

    let orig_nnz = i64::try_from(problem.num_nnz()).unwrap_or(i64::MAX);
    let reduced = MipProblem::new(
        problem.name.clone(),
        problem.obj_name.clone(),
        problem.obj_sense,
        problem.obj_offset,
        reduced_vars,
        reduced_rows,
    );
    let red_nnz = i64::try_from(reduced.num_nnz()).unwrap_or(i64::MAX);
    let nnz_delta = red_nnz.saturating_sub(orig_nnz);
    let map = PresolveMap {
        orig_num_vars: n,
        reduced_to_orig,
        fixed_values: vec![None; n],
        postsolve_ops,
    };

    Some(RowAggStep {
        reduced,
        map,
        groups_merged: selected.len(),
        rows_removed,
        cols_removed,
        nnz_delta,
    })
}

fn aggregate_interchangeable_rows_impl(
    problem: &MipProblem,
    budget: Budget,
    use_fingerprints: bool,
) -> Option<RowAggStep> {
    if !problem.obj_offset.is_finite()
        || problem.num_vars() < 4
        || problem.num_rows() < 2
        || budget.is_time_exceeded()
    {
        return None;
    }
    let inc = build_col_incidence(problem, budget)?;
    let buckets = find_candidate_buckets(problem, &inc, budget, use_fingerprints)?;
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

/// Runs one exact pass of interchangeable exactly-one row aggregation on `problem`.
///
/// Returns `None` if no column-disjoint groups can be merged or if `budget` expires before
/// commit (never committing partial groups).
#[must_use]
pub fn aggregate_interchangeable_rows_once(
    problem: &MipProblem,
    budget: Budget,
) -> Option<RowAggStep> {
    aggregate_interchangeable_rows_impl(problem, budget, true)
}

/// Runs the exact detector with all equal-length candidate rows forced into one hash bucket,
/// verifying that exact option-key comparison rejects mismatched keys even under hash collision.
#[doc(hidden)]
#[must_use]
pub fn aggregate_interchangeable_rows_once_forced_collision(
    problem: &MipProblem,
    budget: Budget,
) -> Option<RowAggStep> {
    aggregate_interchangeable_rows_impl(problem, budget, false)
}
