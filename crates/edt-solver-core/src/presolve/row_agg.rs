//! Exact interchangeable row aggregation (exactly-one and at-most-one), model rebuild, and stage.

use crate::budget::{Budget, Timer};
use crate::index::ColIdx;
use crate::paranoia::DebugSolution;
use crate::presolve::fbbt::splitmix64;
use crate::presolve::postsolve::{PostsolveOp, PresolveMap, RowAggKind, RowAggregationOp};
use crate::presolve::state::{infeasible_output, next_stamp, remap_binary_conflicts};
use crate::presolve::{
    MAX_EXPORTED_BINARY_CONFLICTS, PresolveOutput, PresolveStats, PresolveStatus,
    presolve_mip_with_options,
};
use crate::problem::{ConstraintRow, MipProblem, RowSense, VarType};
use crate::search::heuristics::verify_original_solution;
use crate::toggles::{Component, SolverToggles};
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

struct CandidateGroup {
    kind: RowAggKind,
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
    splitmix64((row_id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ splitmix64(val_bits))
}

type CandRowFilter = (Vec<(RowAggKind, usize)>, Vec<bool>);

fn prefilter_candidate_rows(
    problem: &MipProblem,
    modes: RowAggModes,
    budget: Budget,
) -> Option<CandRowFilter> {
    let n = problem.num_vars();
    let mut col_exact_ok = vec![false; n];
    let mut col_at_most_ok = vec![false; n];
    for (c, v) in problem.vars.iter().enumerate() {
        if matches!(v.var_type, VarType::Binary | VarType::Integer)
            && v.lb.is_finite()
            && v.lb == 0.0
            && v.obj.is_finite()
        {
            col_exact_ok[c] = (v.ub.is_finite() && v.ub >= 1.0) || v.ub == f64::INFINITY;
            col_at_most_ok[c] = v.ub.is_finite() && v.ub.to_bits() == ONE_BITS;
        }
    }

    let mut cand_rows = Vec::new();
    let mut col_in_cand = vec![false; n];
    let (mut exact_cnt, mut at_most_cnt) = (0usize, 0usize);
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
        let ok_mask = match kind {
            RowAggKind::ExactlyOne => &col_exact_ok,
            RowAggKind::AtMostOne => &col_at_most_ok,
        };
        if !row
            .cols
            .iter()
            .all(|c| c.as_usize() < n && ok_mask[c.as_usize()])
        {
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
    (exact_cnt >= 2 || at_most_cnt >= 2).then_some((cand_rows, col_in_cand))
}

fn build_col_incidence(
    problem: &MipProblem,
    col_in_cand: &[bool],
    budget: Budget,
) -> Option<ColIncidence> {
    let (n, m) = (problem.num_vars(), problem.num_rows());
    let mut col_entries = vec![Vec::new(); n];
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
    let ord =
        canonical_f64_bits(problem.vars[c1].obj).cmp(&canonical_f64_bits(problem.vars[c2].obj));
    if ord != Ordering::Equal {
        return ord;
    }
    let (e1, e2) = (&col_entries[c1], &col_entries[c2]);
    let ord = e1.len().saturating_sub(1).cmp(&e2.len().saturating_sub(1));
    if ord != Ordering::Equal {
        return ord;
    }
    let mut it1 = e1.iter().copied().filter(|&(r, _)| r != r1);
    let mut it2 = e2.iter().copied().filter(|&(r, _)| r != r2);
    while let (Some(a), Some(b)) = (it1.next(), it2.next()) {
        let o = a.cmp(&b);
        if o != Ordering::Equal {
            return o;
        }
    }
    Ordering::Equal
}

fn cmp_sorted_rows(
    problem: &MipProblem,
    col_entries: &[Vec<(usize, u64)>],
    a: &(usize, Vec<usize>),
    b: &(usize, Vec<usize>),
) -> Ordering {
    for (&c1, &c2) in a.1.iter().zip(b.1.iter()) {
        let ord = cmp_option_key(problem, col_entries, a.0, c1, b.0, c2);
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

fn find_candidate_buckets(
    problem: &MipProblem,
    inc: &ColIncidence,
    pre_cands: &[(RowAggKind, usize)],
    budget: Budget,
    use_fingerprints: bool,
) -> Option<Vec<CandidateBucket>> {
    let n = problem.num_vars();
    let mut cand_rows = Vec::with_capacity(pre_cands.len());
    let mut col_in_cand = vec![false; n];
    for &(kind, r) in pre_cands {
        let row = &problem.rows[r];
        if !inc.row_has_dup[r] && row.cols.iter().all(|c| !inc.col_bad[c.as_usize()]) {
            cand_rows.push((kind, r));
            for &c in &row.cols {
                col_in_cand[c.as_usize()] = true;
            }
        }
    }
    if cand_rows.len() < 2 {
        return None;
    }

    let fps = if use_fingerprints {
        let mut sum_h = vec![0u64; n];
        let mut xor_h = vec![0u64; n];
        for c in 0..n {
            if c.is_multiple_of(4096) && budget.is_time_exceeded() {
                return None;
            }
            if !col_in_cand[c] {
                continue;
            }
            let entries = &inc.col_entries[c];
            crate::work::add((entries.len() + 1) as u64);
            for &(r, bits) in entries {
                let h = entry_hash(r, bits);
                sum_h[c] = sum_h[c].wrapping_add(h);
                xor_h[c] ^= h;
            }
        }
        Some((sum_h, xor_h))
    } else {
        None
    };

    let mut buckets = Vec::with_capacity(cand_rows.len());
    for (idx, &(kind, r)) in cand_rows.iter().enumerate() {
        if idx.is_multiple_of(4096) && budget.is_time_exceeded() {
            return None;
        }
        let row = &problem.rows[r];
        let q = row.cols.len();
        crate::work::add((q + 1) as u64);
        let Some((ref sum_h, ref xor_h)) = fps else {
            buckets.push((kind, q, 0, 0, r));
            continue;
        };
        let self_h = entry_hash(r, ONE_BITS);
        let (mut fp_sum, mut fp_xor) = (0u64, 0u64);
        for &col in &row.cols {
            let c = col.as_usize();
            let opt_h = splitmix64(
                splitmix64(canonical_f64_bits(problem.vars[c].obj))
                    ^ splitmix64(inc.col_entries[c].len().saturating_sub(1) as u64).rotate_left(13)
                    ^ splitmix64(sum_h[c].wrapping_sub(self_h)).rotate_left(29)
                    ^ splitmix64(xor_h[c] ^ self_h).rotate_left(47),
            );
            fp_sum = fp_sum.wrapping_add(opt_h);
            fp_xor ^= opt_h;
        }
        buckets.push((kind, q, fp_sum, fp_xor, r));
    }
    buckets.sort_unstable();
    crate::work::add((buckets.len() as u64).saturating_mul(2));
    Some(buckets)
}

fn extract_exact_groups(
    problem: &MipProblem,
    inc: &ColIncidence,
    buckets: &[CandidateBucket],
    budget: Budget,
) -> Option<Vec<CandidateGroup>> {
    let mut col_stamp = vec![0u32; problem.num_vars()];
    let mut stamp = 0u32;
    let mut groups = Vec::new();
    let mut start = 0usize;
    while start < buckets.len() {
        if budget.is_time_exceeded() {
            return None;
        }
        let (kind, q, fp_sum, fp_xor, _) = buckets[start];
        let mut end = start + 1;
        while end < buckets.len()
            && (
                buckets[end].0,
                buckets[end].1,
                buckets[end].2,
                buckets[end].3,
            ) == (kind, q, fp_sum, fp_xor)
        {
            end += 1;
        }
        if end - start >= 2 {
            let mut valid_rows: Vec<(usize, Vec<usize>)> = Vec::with_capacity(end - start);
            for &(_, _, _, _, r) in &buckets[start..end] {
                if budget.is_time_exceeded() {
                    return None;
                }
                let mut cols: Vec<usize> =
                    problem.rows[r].cols.iter().map(|c| c.as_usize()).collect();
                cols.sort_unstable_by(|&c1, &c2| {
                    cmp_option_key(problem, &inc.col_entries, r, c1, r, c2)
                        .then_with(|| c1.cmp(&c2))
                });
                crate::work::add((cols.len() as u64).saturating_mul(2));
                if !cols.windows(2).any(|w| {
                    cmp_option_key(problem, &inc.col_entries, r, w[0], r, w[1]) == Ordering::Equal
                }) {
                    valid_rows.push((r, cols));
                }
            }
            if valid_rows.len() >= 2 {
                valid_rows.sort_unstable_by(|a, b| {
                    cmp_sorted_rows(problem, &inc.col_entries, a, b).then_with(|| a.0.cmp(&b.0))
                });
                crate::work::add((valid_rows.len() as u64).saturating_mul(q as u64));
                let mut rs = 0usize;
                while rs < valid_rows.len() {
                    let mut re = rs + 1;
                    while re < valid_rows.len()
                        && cmp_sorted_rows(
                            problem,
                            &inc.col_entries,
                            &valid_rows[rs],
                            &valid_rows[re],
                        ) == Ordering::Equal
                    {
                        re += 1;
                    }
                    if re - rs >= 2 {
                        let st_id = next_stamp(&mut stamp, &mut col_stamp);
                        let (mut kept_rows, mut kept_cols) = (Vec::new(), Vec::new());
                        for (r, cols) in &valid_rows[rs..re] {
                            if cols.iter().all(|&c| col_stamp[c] != st_id) {
                                for &c in cols {
                                    col_stamp[c] = st_id;
                                }
                                kept_rows.push(*r);
                                kept_cols.push(cols.clone());
                            }
                        }
                        if kept_rows.len() >= 2 {
                            groups.push(CandidateGroup {
                                kind,
                                rows: kept_rows,
                                row_cols: kept_cols,
                            });
                        }
                    }
                    rs = re;
                }
            }
        }
        start = end;
    }
    Some(groups)
}

fn build_aggregated_rows(
    problem: &MipProblem,
    orig_to_reduced: &[Option<usize>],
    row_is_rep: &[Option<(RowAggKind, usize)>],
    row_removed: &[bool],
    rows_removed: usize,
    budget: Budget,
) -> Option<Vec<ConstraintRow>> {
    let mut reduced_rows = Vec::with_capacity(problem.num_rows() - rows_removed);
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
            .zip(&row.vals)
            .filter_map(|(&c, &a)| orig_to_reduced[c.as_usize()].map(|rc| (ColIdx(rc as u32), a)))
            .unzip();
        let (sense, lhs, rhs, vals) = match row_is_rep[r] {
            Some((RowAggKind::ExactlyOne, gm)) => {
                (RowSense::Eq, gm as f64, gm as f64, vec![1.0; r_cols.len()])
            }
            Some((RowAggKind::AtMostOne, gm)) => (
                RowSense::Le,
                f64::NEG_INFINITY,
                gm as f64,
                vec![1.0; r_cols.len()],
            ),
            None => (row.sense, row.lhs, row.rhs, r_vals),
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
    (!budget.is_time_exceeded()).then_some(reduced_rows)
}

fn rebuild_aggregated_problem(
    problem: &MipProblem,
    selected: &[CandidateGroup],
    budget: Budget,
) -> Option<RowAggStep> {
    let (n, m) = (problem.num_vars(), problem.num_rows());
    let (mut row_is_rep, mut row_removed) = (vec![None; m], vec![false; m]);
    let (mut col_is_rep, mut col_removed) = (vec![None; n], vec![false; n]);
    let (mut rows_removed, mut cols_removed) = (0usize, 0usize);

    for grp in selected {
        let gm = grp.rows.len();
        row_is_rep[grp.rows[0]] = Some((grp.kind, gm));
        for &r in &grp.rows[1..] {
            row_removed[r] = true;
            rows_removed += 1;
        }
        for &c in &grp.row_cols[0] {
            col_is_rep[c] = Some(gm);
        }
        for &c in grp.row_cols[1..].iter().flatten() {
            col_removed[c] = true;
        }
        cols_removed += (gm - 1) * grp.row_cols[0].len();
    }

    let mut orig_to_reduced = vec![None; n];
    let mut reduced_to_orig = Vec::with_capacity(n - cols_removed);
    let mut reduced_vars = Vec::with_capacity(n - cols_removed);
    for (c, var) in problem.vars.iter().enumerate() {
        if col_removed[c] {
            continue;
        }
        orig_to_reduced[c] = Some(reduced_vars.len());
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

    let reduced_rows = build_aggregated_rows(
        problem,
        &orig_to_reduced,
        &row_is_rep,
        &row_removed,
        rows_removed,
        budget,
    )?;
    let postsolve_ops = selected
        .iter()
        .map(|grp| {
            PostsolveOp::RowAggregation(RowAggregationOp {
                kind: grp.kind,
                num_rows: grp.rows.len(),
                num_options: grp.row_cols[0].len(),
                row_option_cols: grp.row_cols.iter().flatten().copied().collect(),
            })
        })
        .collect();
    let orig_nnz = i64::try_from(problem.num_nnz()).unwrap_or(i64::MAX);
    let reduced = MipProblem::new(
        problem.name.clone(),
        problem.obj_name.clone(),
        problem.obj_sense,
        problem.obj_offset,
        reduced_vars,
        reduced_rows,
    );
    let nnz_delta = i64::try_from(reduced.num_nnz())
        .unwrap_or(i64::MAX)
        .saturating_sub(orig_nnz);
    Some(RowAggStep {
        reduced,
        map: PresolveMap {
            orig_num_vars: n,
            reduced_to_orig,
            fixed_values: vec![None; n],
            postsolve_ops,
        },
        groups_merged: selected.len(),
        rows_removed,
        cols_removed,
        nnz_delta,
    })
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
    let (pre_cands, col_in_cand) = prefilter_candidate_rows(problem, modes, budget)?;
    let inc = build_col_incidence(problem, &col_in_cand, budget)?;
    let buckets = find_candidate_buckets(problem, &inc, &pre_cands, budget, use_fingerprints)?;
    let mut groups = extract_exact_groups(problem, &inc, &buckets, budget)?;
    if groups.is_empty() || budget.is_time_exceeded() {
        return None;
    }
    groups.sort_unstable_by(|a, b| {
        b.saved_cols()
            .cmp(&a.saved_cols())
            .then_with(|| a.rows.cmp(&b.rows))
    });
    let mut used_col = vec![false; problem.num_vars()];
    let mut selected = Vec::new();
    for grp in groups {
        if grp.row_cols.iter().flatten().all(|&c| !used_col[c]) {
            for &c in grp.row_cols.iter().flatten() {
                used_col[c] = true;
            }
            selected.push(grp);
        }
    }
    if selected.is_empty() || budget.is_time_exceeded() {
        return None;
    }
    rebuild_aggregated_problem(problem, &selected, budget)
}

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

// ---------- Stage driver & shared post-stage cleanup ----------

fn verify_and_update_stage_debug_sol(
    problem: &MipProblem,
    dbg: &mut DebugSolution,
    old_map: &PresolveMap,
    step_map: &PresolveMap,
    step_reduced: &MipProblem,
    new_map: &PresolveMap,
    stage_name: &str,
) {
    let x_mid: Vec<f64> = old_map
        .reduced_to_orig
        .iter()
        .map(|&orig_j| dbg.values.get(orig_j).copied().unwrap_or(0.0))
        .collect();
    let x_red_opt = step_map.project_to_reduced(&x_mid);
    #[cfg(feature = "paranoia")]
    assert!(
        x_red_opt.is_some(),
        "PARANOIA: {stage_name} project_to_reduced failed on debug witness"
    );
    let Some(mut x_red) = x_red_opt else {
        return;
    };
    for (red_j, v) in x_red.iter_mut().enumerate() {
        if step_reduced.vars[red_j].var_type != VarType::Continuous
            && (*v - v.round()).abs() <= 1e-6
        {
            *v = v.round();
        }
    }
    #[cfg(feature = "paranoia")]
    let prev_min_obj = dbg.min_obj(problem);

    for (red_j, &orig_j) in new_map.reduced_to_orig.iter().enumerate() {
        if let Some(slot) = dbg.values.get_mut(orig_j) {
            *slot = x_red[red_j];
        }
    }
    let unmapped = new_map.try_unmap_solution(&x_red);
    #[cfg(feature = "paranoia")]
    {
        let red_verified = verify_original_solution(step_reduced, &x_red);
        assert!(
            red_verified.is_some(),
            "PARANOIA: {stage_name} witness violated reduced problem"
        );
        assert!(
            unmapped.is_ok(),
            "PARANOIA: {stage_name} try_unmap_solution failed: {unmapped:?}"
        );
        if let Ok(ref orig_vals) = unmapped {
            let orig_obj = verify_original_solution(problem, orig_vals);
            assert!(
                orig_obj.is_some(),
                "PARANOIA: {stage_name} unmapped witness infeasible on original problem"
            );
            if let (Some(o_obj), Some(r_obj)) = (orig_obj, red_verified) {
                assert!(
                    (o_obj - r_obj).abs() <= dbg.tol * 1.0_f64.max(o_obj.abs()).max(r_obj.abs()),
                    "PARANOIA: {stage_name} obj mismatch orig={o_obj} vs reduced={r_obj}"
                );
                let cur_min = crate::reformulate::lattice::to_min_val(problem.obj_sense, o_obj);
                assert!(
                    cur_min
                        <= prev_min_obj
                            + dbg.tol * 1.0_f64.max(prev_min_obj.abs()).max(cur_min.abs()),
                    "PARANOIA: {stage_name} worsened debug witness min_obj: {cur_min} > {prev_min_obj}"
                );
            }
        }
    }
    #[cfg(not(feature = "paranoia"))]
    let _ = (problem, stage_name);

    if let Ok(orig_vals) = unmapped {
        dbg.set_orig_values(orig_vals);
    }
}

pub(super) fn record_stage_pass(
    stats: &mut PresolveStats,
    name: &str,
    deltas: Option<(usize, usize, i64)>,
    elapsed_s: f64,
) {
    let entry = stats.passes.entry(name.to_string()).or_default();
    entry.calls += 1;
    entry.time_s += elapsed_s;
    if let Some((cols_removed, rows_removed, nnz_delta)) = deltas {
        entry.vars_substituted += cols_removed as u64;
        entry.rows_removed += rows_removed as u64;
        entry.nnz_delta += nnz_delta;
        stats.vars_substituted += cols_removed;
        stats.rows_removed += rows_removed;
    }
}

pub(super) fn merge_presolve_stats(dst: &mut PresolveStats, src: &PresolveStats) {
    dst.rounds += src.rounds;
    dst.bounds_tightened += src.bounds_tightened;
    dst.coeffs_tightened += src.coeffs_tightened;
    dst.vars_fixed += src.vars_fixed;
    dst.vars_substituted += src.vars_substituted;
    dst.rows_removed += src.rows_removed;
    dst.probing_fixings += src.probing_fixings;
    for (name, p) in &src.passes {
        let e = dst.passes.entry(name.clone()).or_default();
        e.calls += p.calls;
        e.bounds_tightened += p.bounds_tightened;
        e.coeffs_tightened += p.coeffs_tightened;
        e.vars_substituted += p.vars_substituted;
        e.rows_removed += p.rows_removed;
        e.nnz_delta += p.nnz_delta;
        e.time_s += p.time_s;
    }
}

pub(super) fn commit_stage_step(
    problem: &MipProblem,
    out: &mut PresolveOutput,
    stage_name: &str,
    step_map: &PresolveMap,
    step_reduced: MipProblem,
    deltas: (usize, usize, i64),
    elapsed_s: f64,
) {
    record_stage_pass(&mut out.stats, stage_name, Some(deltas), elapsed_s);
    let old_map = out.map.clone();
    let new_map = old_map.compose(step_map);
    if let Some(dbg) = out.debug_sol.as_mut() {
        verify_and_update_stage_debug_sol(
            problem,
            dbg,
            &old_map,
            step_map,
            &step_reduced,
            &new_map,
            stage_name,
        );
    }
    let mut old_to_new = vec![None; step_map.orig_num_vars];
    for (new_j, &old_j) in step_map.reduced_to_orig.iter().enumerate() {
        old_to_new[old_j] = Some(new_j);
    }
    out.binary_conflicts = remap_binary_conflicts(
        [out.binary_conflicts.as_slice(), &[], &[]],
        &old_to_new,
        &step_reduced.vars,
        &new_map.reduced_to_orig,
        out.debug_sol.as_ref(),
    );
    out.reduced = step_reduced;
    out.map = new_map;
}

pub(super) fn apply_row_aggregation_stage(
    problem: &MipProblem,
    mut out: PresolveOutput,
    budget: Budget,
    toggles: &SolverToggles,
) -> PresolveOutput {
    let modes = RowAggModes {
        exact_one: toggles.is_enabled(Component::RowAggregation),
        at_most_one: toggles.is_enabled(Component::RowAggregationOptional),
    };
    let t1 = Timer::start();
    let Some(step1) = aggregate_interchangeable_rows_with_modes(&out.reduced, modes, budget) else {
        record_stage_pass(&mut out.stats, "row_aggregation", None, t1.elapsed_s());
        return out;
    };
    let cleanup_enabled = toggles.is_enabled(Component::RowAggregationCleanup);
    let pre_fallback = cleanup_enabled.then(|| out.clone());
    commit_stage_step(
        problem,
        &mut out,
        "row_aggregation",
        &step1.map,
        step1.reduced,
        (step1.cols_removed, step1.rows_removed, step1.nnz_delta),
        t1.elapsed_s(),
    );

    if !budget.is_time_exceeded() {
        let t2 = Timer::start();
        if let Some(s2) = aggregate_interchangeable_rows_with_modes(&out.reduced, modes, budget) {
            commit_stage_step(
                problem,
                &mut out,
                "row_aggregation",
                &s2.map,
                s2.reduced,
                (s2.cols_removed, s2.rows_removed, s2.nnz_delta),
                t2.elapsed_s(),
            );
        } else {
            record_stage_pass(&mut out.stats, "row_aggregation", None, t2.elapsed_s());
        }
    }
    if !cleanup_enabled || budget.is_time_exceeded() {
        return out;
    }

    let cleanup = run_stage_cleanup_presolve(&out, budget, toggles);
    match cleanup.status {
        PresolveStatus::Infeasible => {
            merge_presolve_stats(&mut out.stats, &cleanup.stats);
            infeasible_output(problem, out.orig_lb, out.orig_ub, out.stats)
        }
        PresolveStatus::Solved => finish_cleanup_solved(problem, out, cleanup, pre_fallback),
        PresolveStatus::Reduced => finish_cleanup_reduced(problem, out, cleanup),
    }
}

pub(super) fn run_stage_cleanup_presolve(
    out: &PresolveOutput,
    budget: Budget,
    toggles: &SolverToggles,
) -> PresolveOutput {
    let mut cleanup_toggles = toggles.clone();
    cleanup_toggles.disable(Component::RowAggregation);
    cleanup_toggles.disable(Component::RowAggregationOptional);
    cleanup_toggles.disable(Component::BlockProjection);
    let cleanup_work = ((out.reduced.num_rows() + out.reduced.num_vars() + out.reduced.num_nnz())
        .max(1) as u64)
        .saturating_mul(64)
        .clamp(50_000, 5_000_000);
    let sub_dbg = out
        .debug_sol
        .as_ref()
        .map(|d| d.project(&out.map.reduced_to_orig));
    presolve_mip_with_options(
        &out.reduced,
        sub_dbg.as_ref(),
        budget.sub_budget_with_work(f64::INFINITY, cleanup_work),
        &cleanup_toggles,
    )
}

pub(super) fn finish_cleanup_solved(
    problem: &MipProblem,
    mut out: PresolveOutput,
    cleanup: PresolveOutput,
    pre_fallback: Option<PresolveOutput>,
) -> PresolveOutput {
    let composed_map = out.map.compose(&cleanup.map);
    let expected_obj = cleanup.reduced.obj_offset;
    let verified_orig = composed_map.try_unmap_solution(&[]).ok().filter(|vals| {
        verify_original_solution(problem, vals).is_some_and(|orig_obj| {
            let sc = 1.0_f64.max(orig_obj.abs()).max(expected_obj.abs());
            expected_obj.is_finite() && (orig_obj - expected_obj).abs() <= 1e-6 * sc
        })
    });
    let Some(orig_vals) = verified_orig else {
        return pre_fallback.unwrap_or(out);
    };
    merge_presolve_stats(&mut out.stats, &cleanup.stats);
    #[cfg(feature = "paranoia")]
    if let Some(dbg) = out.debug_sol.as_ref() {
        let prev_min = dbg.min_obj(problem);
        let cur_min = crate::reformulate::lattice::to_min_val(
            problem.obj_sense,
            problem.eval_obj(&orig_vals),
        );
        assert!(
            cur_min <= prev_min + dbg.tol * 1.0_f64.max(prev_min.abs()).max(cur_min.abs()),
            "PARANOIA: row_agg cleanup solved witness worse than debug_sol: {cur_min} > {prev_min}"
        );
    }
    let debug_sol = out.debug_sol.map(|d| d.with_orig_values(orig_vals.clone()));
    PresolveOutput {
        status: PresolveStatus::Solved,
        reduced: cleanup.reduced,
        map: composed_map,
        stats: out.stats,
        fixed_solution: Some(orig_vals),
        orig_lb: out.orig_lb,
        orig_ub: out.orig_ub,
        binary_conflicts: Vec::new(),
        debug_sol,
        block_proj_cert: None,
    }
}

pub(super) fn finish_cleanup_reduced(
    problem: &MipProblem,
    mut out: PresolveOutput,
    cleanup: PresolveOutput,
) -> PresolveOutput {
    let composed_map = out.map.compose(&cleanup.map);
    merge_presolve_stats(&mut out.stats, &cleanup.stats);
    if let (Some(dbg), Some(clean_dbg)) = (out.debug_sol.as_mut(), cleanup.debug_sol.as_ref()) {
        for &mid_j in &cleanup.map.reduced_to_orig {
            let orig_j = out.map.reduced_to_orig[mid_j];
            if let Some(&v) = clean_dbg.values.get(mid_j)
                && let Some(slot) = dbg.values.get_mut(orig_j)
            {
                *slot = v;
            }
        }
        let x_red: Vec<f64> = composed_map
            .reduced_to_orig
            .iter()
            .map(|&orig_j| dbg.values.get(orig_j).copied().unwrap_or(0.0))
            .collect();
        let unmapped = composed_map.try_unmap_solution(&x_red);
        #[cfg(feature = "paranoia")]
        {
            assert!(
                unmapped.is_ok(),
                "PARANOIA: row_agg cleanup try_unmap_solution failed: {unmapped:?}"
            );
            if let Ok(ref orig_vals) = unmapped {
                assert!(
                    verify_original_solution(problem, orig_vals).is_some(),
                    "PARANOIA: row_agg cleanup unmapped witness infeasible"
                );
            }
        }
        #[cfg(not(feature = "paranoia"))]
        let _ = problem;
        if let Ok(orig_vals) = unmapped {
            dbg.set_orig_values(orig_vals);
        }
    }

    let mut mid_to_clean = vec![None; cleanup.map.orig_num_vars];
    for (clean_j, &mid_j) in cleanup.map.reduced_to_orig.iter().enumerate() {
        mid_to_clean[mid_j] = Some(clean_j);
    }
    let mut merged_conflicts = remap_binary_conflicts(
        [out.binary_conflicts.as_slice(), &[], &[]],
        &mid_to_clean,
        &cleanup.reduced.vars,
        &composed_map.reduced_to_orig,
        out.debug_sol.as_ref(),
    );
    merged_conflicts.extend(cleanup.binary_conflicts);
    merged_conflicts.sort_unstable();
    merged_conflicts.dedup();
    merged_conflicts.truncate(MAX_EXPORTED_BINARY_CONFLICTS);

    PresolveOutput {
        status: PresolveStatus::Reduced,
        reduced: cleanup.reduced,
        map: composed_map,
        stats: out.stats,
        fixed_solution: None,
        orig_lb: out.orig_lb,
        orig_ub: out.orig_ub,
        binary_conflicts: merged_conflicts,
        debug_sol: out.debug_sol,
        block_proj_cert: None,
    }
}
