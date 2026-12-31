//! Capacity-density disjoint-cover packing and independent exact integer certificate verification
//! for `disj_simplify`.

use crate::budget::Budget;
use crate::presolve::disj_simplify::{
    CapRow, DisjRow, EXACT_TOL, ExtractedDisjData, exact_fixed_int, exact_int_i64, is_exact_bin01,
};
use crate::presolve::state::PresolveState;
use std::collections::BTreeMap;

const MAX_SUBSET_SIGS: usize = 256;
const MAX_SUBSET_COVERS: usize = 4_096;

struct PackScratch {
    used: Vec<u32>,
    stamp: u32,
    work: usize,
}

impl PackScratch {
    fn new(n: usize) -> Self {
        Self {
            used: vec![0u32; n],
            stamp: 0,
            work: 0,
        }
    }

    fn next_stamp(&mut self) -> u32 {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.used.fill(0);
            self.stamp = 1;
        }
        self.stamp
    }
}

#[inline]
fn cap_density_less(a: &CapRow, b: &CapRow) -> bool {
    let lhs = u128::from(a.cap) * (b.cols.len() as u128);
    let rhs = u128::from(b.cap) * (a.cols.len() as u128);
    lhs < rhs || (lhs == rhs && (a.cap < b.cap || (a.cap == b.cap && a.cols.len() < b.cols.len())))
}

#[inline]
fn is_sorted_subset(sub: &[usize], sup: &[usize]) -> bool {
    let mut j = 0usize;
    for &x in sub {
        while j < sup.len() && sup[j] < x {
            j += 1;
        }
        if j >= sup.len() || sup[j] != x {
            return false;
        }
    }
    true
}

/// Searches for a pairwise-disjoint subset of simplified binary covers whose count exceeds the
/// exact integer sum of capacities covering all their variables.
pub(super) fn check_capacity_contradiction(
    st: &PresolveState<'_>,
    data: &ExtractedDisjData,
    budget: Budget,
) -> bool {
    let n = st.num_vars();
    let mut best_cap: Vec<usize> = vec![usize::MAX; n];
    for (ci, cap) in data.cap_rows.iter().enumerate() {
        for &u in &cap.cols {
            let cur = best_cap[u];
            if cur == usize::MAX || cap_density_less(cap, &data.cap_rows[cur]) {
                best_cap[u] = ci;
            }
        }
    }

    let mut sig_groups: BTreeMap<Vec<usize>, Vec<usize>> = BTreeMap::new();
    let mut sig_buf: Vec<usize> = Vec::new();
    for (di, drow) in data.disj_rows.iter().enumerate() {
        if di.is_multiple_of(4096) && budget.is_time_exceeded() {
            return false;
        }
        sig_buf.clear();
        let mut all_covered = true;
        for &u in &drow.cols {
            let ci = best_cap[u];
            if ci == usize::MAX {
                all_covered = false;
                break;
            }
            sig_buf.push(ci);
        }
        if !all_covered || sig_buf.is_empty() {
            continue;
        }
        sig_buf.sort_unstable();
        sig_buf.dedup();
        sig_groups.entry(sig_buf.clone()).or_default().push(di);
    }

    let mut ps = PackScratch::new(n);
    for (sig, idxs) in &sig_groups {
        if budget.is_time_exceeded() {
            break;
        }
        if try_certify_group(st, data, sig, idxs, &mut ps) {
            crate::work::add(ps.work.max(1) as u64);
            return true;
        }
    }

    if !budget.is_time_exceeded()
        && sig_groups.len() >= 2
        && sig_groups.len() <= MAX_SUBSET_SIGS
        && data.disj_rows.len() <= MAX_SUBSET_COVERS
    {
        let entries: Vec<(&Vec<usize>, &Vec<usize>)> = sig_groups.iter().collect();
        let mut merged_idxs: Vec<usize> = Vec::new();
        for &(sig_sup, idxs_sup) in &entries {
            if budget.is_time_exceeded() {
                break;
            }
            merged_idxs.clear();
            merged_idxs.extend_from_slice(idxs_sup);
            for &(sig_sub, idxs_sub) in &entries {
                if sig_sub.len() < sig_sup.len() && is_sorted_subset(sig_sub, sig_sup) {
                    merged_idxs.extend_from_slice(idxs_sub);
                }
            }
            if merged_idxs.len() > idxs_sup.len()
                && try_certify_group(st, data, sig_sup, &merged_idxs, &mut ps)
            {
                crate::work::add(ps.work.max(1) as u64);
                return true;
            }
        }
    }

    crate::work::add(ps.work.max(1) as u64);
    false
}

fn prune_redundant_caps(
    sig: &[usize],
    idxs: &[usize],
    disj_rows: &[DisjRow],
    cap_rows: &[CapRow],
    n: usize,
) -> Vec<usize> {
    if sig.len() <= 1 || sig.len() > 128 {
        return sig.to_vec();
    }
    let mut needed = vec![false; n];
    for &di in idxs {
        for &u in &disj_rows[di].cols {
            needed[u] = true;
        }
    }
    let mut cov_cnt = vec![0u32; n];
    for &ci in sig {
        for &u in &cap_rows[ci].cols {
            if needed[u] {
                cov_cnt[u] = cov_cnt[u].saturating_add(1);
            }
        }
    }
    let mut order = sig.to_vec();
    order.sort_unstable_by(|&a, &b| {
        cap_rows[b]
            .cap
            .cmp(&cap_rows[a].cap)
            .then_with(|| cap_rows[a].cols.len().cmp(&cap_rows[b].cols.len()))
    });
    let mut kept = Vec::with_capacity(sig.len());
    for ci in order {
        let redundant = cap_rows[ci]
            .cols
            .iter()
            .all(|&u| !needed[u] || cov_cnt[u] >= 2);
        if redundant {
            for &u in &cap_rows[ci].cols {
                if needed[u] {
                    cov_cnt[u] -= 1;
                }
            }
        } else {
            kept.push(ci);
        }
    }
    kept.sort_unstable();
    kept
}

fn try_certify_group(
    st: &PresolveState<'_>,
    data: &ExtractedDisjData,
    sig: &[usize],
    idxs: &[usize],
    ps: &mut PackScratch,
) -> bool {
    let raw_cap: u64 = sig
        .iter()
        .fold(0u64, |acc, &ci| acc.saturating_add(data.cap_rows[ci].cap));
    if (idxs.len() as u64) <= raw_cap / 2 {
        return false;
    }
    let active_sig =
        prune_redundant_caps(sig, idxs, &data.disj_rows, &data.cap_rows, st.num_vars());
    let eff_cap: u64 = active_sig
        .iter()
        .fold(0u64, |acc, &ci| acc.saturating_add(data.cap_rows[ci].cap));
    if (idxs.len() as u64) <= eff_cap {
        return false;
    }

    let mut ordered = idxs.to_vec();
    ordered.sort_unstable_by_key(|&di| data.disj_rows[di].cols.len());

    let mark = ps.next_stamp();
    let mut chosen: Vec<usize> = Vec::new();
    for di in ordered {
        let cols = &data.disj_rows[di].cols;
        ps.work += cols.len();
        if cols.iter().all(|&u| ps.used[u] != mark) {
            for &u in cols {
                ps.used[u] = mark;
            }
            chosen.push(di);
        }
    }
    if (chosen.len() as u64) <= eff_cap {
        return false;
    }
    verify_disj_cap_certificate(st, &chosen, &active_sig, data)
}

/// Independent exact integer verifier of the infeasibility certificate directly against `st`.
fn verify_disj_cap_certificate(
    st: &PresolveState<'_>,
    chosen_disj: &[usize],
    active_caps: &[usize],
    data: &ExtractedDisjData,
) -> bool {
    let n = st.num_vars();
    let mut covered_by_caps = vec![false; n];
    let mut total_cap: i128 = 0;

    for &ci in active_caps {
        let cap_row = &data.cap_rows[ci];
        let Some((verified_cap, verified_cols)) =
            verify_exact_cap_row_in_state(st, cap_row.row, cap_row.negated)
        else {
            return false;
        };
        if verified_cap != cap_row.cap {
            return false;
        }
        total_cap += i128::from(verified_cap);
        for u in verified_cols {
            covered_by_caps[u] = true;
        }
    }

    let mut seen_disj_var = vec![false; n];
    let mut count: i128 = 0;
    for &di in chosen_disj {
        let drow = &data.disj_rows[di];
        if drow.cols.is_empty() || !verify_exact_disj_row_in_state(st, drow, &data.rules) {
            return false;
        }
        for &u in &drow.cols {
            if !is_exact_bin01(st, u) || seen_disj_var[u] || !covered_by_caps[u] {
                return false;
            }
            seen_disj_var[u] = true;
        }
        count += 1;
    }
    count > total_cap
}

fn verify_exact_cap_row_in_state(
    st: &PresolveState<'_>,
    row: usize,
    negated: bool,
) -> Option<(u64, Vec<usize>)> {
    if !st.active_rows[row] {
        return None;
    }
    let bound = if negated {
        st.row_lhs[row]
    } else {
        st.row_rhs[row]
    };
    let bound_i = exact_int_i64(bound)?;
    let target_coeff = if negated { -1.0 } else { 1.0 };
    let mut shift: i64 = 0;
    let mut cols = Vec::new();
    for (&c, &a) in st.row_cols[row].iter().zip(st.row_vals[row].iter()) {
        if a == 0.0 {
            continue;
        }
        if st.substituted[c] {
            return None;
        }
        if let Some(fv) = exact_fixed_int(st, c) {
            let ai = exact_int_i64(a)?;
            shift = shift.checked_add(ai.checked_mul(fv)?)?;
            continue;
        }
        if !is_exact_bin01(st, c) || (a - target_coeff).abs() > EXACT_TOL {
            return None;
        }
        cols.push(c);
    }
    cols.sort_unstable();
    if cols.windows(2).any(|w| w[0] == w[1]) {
        return None;
    }
    let eff = bound_i.checked_sub(shift)?;
    let cap_i = if negated { eff.checked_neg()? } else { eff };
    if cap_i < 0 {
        return None;
    }
    Some((cap_i as u64, cols))
}

fn verify_exact_disj_row_in_state(
    st: &PresolveState<'_>,
    drow: &DisjRow,
    rules: &[Vec<Vec<usize>>],
) -> bool {
    let row = drow.row;
    if !st.active_rows[row] {
        return false;
    }
    let bound = if drow.negated {
        st.row_rhs[row]
    } else {
        st.row_lhs[row]
    };
    let Some(bound_i) = exact_int_i64(bound) else {
        return false;
    };
    let target_coeff = if drow.negated { -1.0 } else { 1.0 };
    let mut shift: i64 = 0;
    let mut state_cols = Vec::new();
    for (&c, &a) in st.row_cols[row].iter().zip(st.row_vals[row].iter()) {
        if a == 0.0 {
            continue;
        }
        if st.substituted[c] {
            return false;
        }
        if let Some(fv) = exact_fixed_int(st, c) {
            let Some(ai) = exact_int_i64(a) else {
                return false;
            };
            let Some(next) = ai.checked_mul(fv).and_then(|p| shift.checked_add(p)) else {
                return false;
            };
            shift = next;
            continue;
        }
        if !is_exact_bin01(st, c) || (a - target_coeff).abs() > EXACT_TOL {
            return false;
        }
        state_cols.push(c);
    }
    state_cols.sort_unstable();
    if state_cols.windows(2).any(|w| w[0] == w[1]) {
        return false;
    }
    let Some(eff) = bound_i.checked_sub(shift) else {
        return false;
    };
    let req = if drow.negated {
        eff.checked_neg().unwrap_or(0)
    } else {
        eff
    };
    if req < 1 {
        return false;
    }
    if state_cols == drow.cols {
        return true;
    }
    if !is_sorted_subset(&drow.cols, &state_cols) {
        return false;
    }
    let mut covered: Vec<usize> = drow.cols.clone();
    loop {
        let mut added = false;
        for &u in &state_cols {
            if covered.binary_search(&u).is_ok() {
                continue;
            }
            let ok = rules[u]
                .iter()
                .any(|body| body.iter().all(|v| covered.binary_search(v).is_ok()));
            if ok {
                covered.push(u);
                covered.sort_unstable();
                added = true;
            }
        }
        if !added {
            break;
        }
    }
    covered == state_cols
}
