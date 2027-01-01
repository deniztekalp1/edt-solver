//! Disjunctive constraint simplification and certified capacity-contradiction detection.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::BOUND_TOL;
use crate::presolve::cliques::is_unfixed_bin01;
use crate::presolve::state::{PassResult, PresolveState, is_sorted_subset, next_stamp};
use std::collections::{BTreeMap, VecDeque};

const EXACT_TOL: f64 = 1e-12;
const MAX_RULE_BODY: usize = 4;
const MAX_RULES_PER_VAR: usize = 16;
const MAX_TOTAL_RULES: usize = 500_000;
const MAX_DISJ_ROWS: usize = 200_000;
const MAX_CAP_ROWS: usize = 100_000;
const MAX_DISJ_ROW_LEN: usize = 1_024;
const MAX_CAP_ROW_LEN: usize = 1_024;
const MAX_SUBSET_SIGS: usize = 256;
const MAX_SUBSET_COVERS: usize = 4_096;

#[derive(Debug, Clone)]
struct DisjRow {
    row: usize,
    can_mutate: bool,
    negated: bool,
    cols: Vec<usize>,
}

#[derive(Debug, Clone)]
struct CapRow {
    row: usize,
    negated: bool,
    cap: u64,
    cols: Vec<usize>,
}

struct ExtractedDisjData {
    rules: Vec<Vec<Vec<usize>>>,
    total_rules: usize,
    disj_rows: Vec<DisjRow>,
    cap_rows: Vec<CapRow>,
}

impl ExtractedDisjData {
    fn record_rule(&mut self, head: usize, body: &[usize]) {
        if self.total_rules >= MAX_TOTAL_RULES
            || body.is_empty()
            || body.len() > MAX_RULE_BODY
            || self.rules[head].len() >= MAX_RULES_PER_VAR
        {
            return;
        }
        let mut s = body.to_vec();
        s.sort_unstable();
        self.rules[head].push(s);
        self.total_rules += 1;
    }

    fn record_cap(&mut self, row: usize, negated: bool, cap: i64, bins: &[usize]) {
        if cap >= 1 && (cap as usize) < bins.len() && self.cap_rows.len() < MAX_CAP_ROWS {
            let mut cols = bins.to_vec();
            cols.sort_unstable();
            self.cap_rows.push(CapRow {
                row,
                negated,
                cap: cap as u64,
                cols,
            });
        }
    }

    fn classify_le_aux(
        &mut self,
        row: usize,
        eff_rhs: i64,
        pos_bins: &[usize],
        neg_bins: &[usize],
    ) {
        if eff_rhs <= 0 && pos_bins.len() == 1 && !neg_bins.is_empty() {
            self.record_rule(pos_bins[0], neg_bins);
        } else if neg_bins.is_empty() {
            self.record_cap(row, false, eff_rhs, pos_bins);
        }
    }

    fn classify_ge_aux(
        &mut self,
        row: usize,
        eff_lhs: i64,
        pos_bins: &[usize],
        neg_bins: &[usize],
    ) {
        if eff_lhs >= 0 && neg_bins.len() == 1 && !pos_bins.is_empty() {
            self.record_rule(neg_bins[0], pos_bins);
        } else if pos_bins.is_empty()
            && let Some(cap) = eff_lhs.checked_neg()
        {
            self.record_cap(row, true, cap, neg_bins);
        }
    }
}

pub(super) fn run_disj_simplify_presolve(st: &mut PresolveState<'_>, budget: Budget) -> PassResult {
    let n = st.num_vars();
    if n < 2 || st.active_rows.len() < 2 {
        return PassResult::Unchanged;
    }
    let Some(mut data) = extract_disj_data(st, budget) else {
        return PassResult::Unchanged;
    };
    if data.disj_rows.is_empty() || (data.total_rules == 0 && data.cap_rows.is_empty()) {
        return PassResult::Unchanged;
    }

    let mut changed = false;
    if data.total_rules > 0 {
        let topo_level = compute_rule_topo_levels(n, &data.rules);
        if !simplify_disjunctions(st, &mut data.disj_rows, &data.rules, &topo_level, budget)
            .fold(&mut changed)
        {
            return PassResult::Infeasible;
        }
    }
    if !budget.is_time_exceeded()
        && !data.cap_rows.is_empty()
        && check_capacity_contradiction(st, &data, budget)
    {
        return PassResult::Infeasible;
    }
    PassResult::from_bool(changed)
}

#[inline]
fn exact_int_i64(x: f64) -> Option<i64> {
    if !x.is_finite() || x.abs() > 1e15 {
        return None;
    }
    let r = x.round();
    ((x - r).abs() <= EXACT_TOL).then_some(r as i64)
}

#[inline]
fn exact_fixed_int(st: &PresolveState<'_>, col: usize) -> Option<i64> {
    if !st.is_fixed(col) {
        return None;
    }
    let (l, u) = (exact_int_i64(st.lb[col])?, exact_int_i64(st.ub[col])?);
    (l == u).then_some(l)
}

#[inline]
fn is_exact_bin01(st: &PresolveState<'_>, col: usize) -> bool {
    is_unfixed_bin01(st, col)
        && st.lb[col].abs() <= EXACT_TOL
        && (st.ub[col] - 1.0).abs() <= EXACT_TOL
}

fn scan_exact_unit_bin_row(
    st: &PresolveState<'_>,
    row: usize,
    col_mark: &mut [u32],
    stamp: u32,
    pos_bins: &mut Vec<usize>,
    neg_bins: &mut Vec<usize>,
) -> Option<(i64, usize)> {
    pos_bins.clear();
    neg_bins.clear();
    let (mut shift, mut scanned) = (0i64, 0usize);
    for (&c, &a) in st.row_cols[row].iter().zip(&st.row_vals[row]) {
        scanned += 1;
        if a == 0.0 {
            continue;
        }
        if st.substituted[c] || col_mark[c] == stamp {
            return None;
        }
        col_mark[c] = stamp;
        if let Some(fv) = exact_fixed_int(st, c) {
            shift = exact_int_i64(a)?
                .checked_mul(fv)
                .and_then(|p| shift.checked_add(p))?;
        } else if !is_exact_bin01(st, c) {
            return None;
        } else if (a - 1.0).abs() <= EXACT_TOL {
            pos_bins.push(c);
        } else if (a + 1.0).abs() <= EXACT_TOL {
            neg_bins.push(c);
        } else {
            return None;
        }
    }
    (pos_bins.len() + neg_bins.len() >= 2).then_some((shift, scanned))
}

#[inline]
fn first_nz_unit_bin_compatible(st: &PresolveState<'_>, row: usize) -> bool {
    st.row_cols[row]
        .iter()
        .zip(&st.row_vals[row])
        .find(|&(_, &a)| a != 0.0)
        .is_none_or(|(&c0, &a0)| {
            !st.substituted[c0]
                && (st.is_fixed(c0)
                    || ((a0.abs() - 1.0).abs() <= EXACT_TOL && is_exact_bin01(st, c0)))
        })
}

#[inline]
fn row_can_be_rule_or_cap_no_fixed(lhs: f64, rhs: f64, len: usize) -> bool {
    (rhs.is_finite() && rhs >= 1.0 - EXACT_TOL)
        || (lhs.is_finite() && lhs <= -1.0 + EXACT_TOL)
        || (len <= MAX_RULE_BODY + 1 && rhs.is_finite() && rhs <= EXACT_TOL)
        || (len <= MAX_RULE_BODY + 1 && lhs.is_finite() && lhs >= -EXACT_TOL)
}

fn has_candidate_disj_and_aux(st: &PresolveState<'_>) -> bool {
    let (mut saw_disj, mut saw_aux) = (false, false);
    for i in 0..st.active_rows.len() {
        let rlen = st.row_cols[i].len();
        if !st.active_rows[i] || rlen < 2 {
            continue;
        }
        let (lhs, rhs) = (st.row_lhs[i], st.row_rhs[i]);
        saw_disj |= rlen <= MAX_DISJ_ROW_LEN
            && ((lhs - 1.0).abs() <= EXACT_TOL || (rhs + 1.0).abs() <= EXACT_TOL);
        saw_aux |= rlen <= MAX_CAP_ROW_LEN && row_can_be_rule_or_cap_no_fixed(lhs, rhs, rlen);
        if saw_disj && saw_aux {
            return true;
        }
    }
    false
}

fn extract_disj_rows_only(
    st: &PresolveState<'_>,
    col_mark: &mut Vec<u32>,
    stamp: &mut u32,
    pos_bins: &mut Vec<usize>,
    neg_bins: &mut Vec<usize>,
    any_fixed: bool,
    budget: Budget,
) -> Option<(Vec<DisjRow>, usize)> {
    let n = st.num_vars();
    let mut disj_rows = Vec::new();
    let mut work = 0usize;

    for i in 0..st.active_rows.len() {
        if i.is_multiple_of(4096) && budget.is_time_exceeded() {
            return None;
        }
        if !st.active_rows[i] || !(2..=MAX_DISJ_ROW_LEN).contains(&st.row_cols[i].len()) {
            continue;
        }
        let (lhs, rhs) = (st.row_lhs[i], st.row_rhs[i]);
        if !any_fixed && (lhs - 1.0).abs() > EXACT_TOL && (rhs + 1.0).abs() > EXACT_TOL {
            continue;
        }
        let (lhs_int, rhs_int) = (exact_int_i64(lhs), exact_int_i64(rhs));
        if (lhs_int.is_none() && rhs_int.is_none()) || !first_nz_unit_bin_compatible(st, i) {
            continue;
        }
        if col_mark.is_empty() {
            col_mark.resize(n, 0);
        }
        let st_id = next_stamp(stamp, col_mark);
        let Some((shift, scanned)) =
            scan_exact_unit_bin_row(st, i, col_mark, st_id, pos_bins, neg_bins)
        else {
            continue;
        };
        work += scanned;

        if disj_rows.len() < MAX_DISJ_ROWS {
            if lhs_int.and_then(|bi| bi.checked_sub(shift)) == Some(1)
                && neg_bins.is_empty()
                && pos_bins.len() >= 2
            {
                let mut cols = pos_bins.clone();
                cols.sort_unstable();
                disj_rows.push(DisjRow {
                    row: i,
                    can_mutate: !rhs.is_finite(),
                    negated: false,
                    cols,
                });
            } else if rhs_int.and_then(|bi| bi.checked_sub(shift)) == Some(-1)
                && pos_bins.is_empty()
                && neg_bins.len() >= 2
            {
                let mut cols = neg_bins.clone();
                cols.sort_unstable();
                disj_rows.push(DisjRow {
                    row: i,
                    can_mutate: !lhs.is_finite(),
                    negated: true,
                    cols,
                });
            }
        }
    }
    Some((disj_rows, work))
}

fn extract_disj_data(st: &PresolveState<'_>, budget: Budget) -> Option<ExtractedDisjData> {
    let n = st.num_vars();
    let any_nz_fixed =
        (0..n).any(|j| !st.substituted[j] && st.is_fixed(j) && st.fixed_val(j).abs() > EXACT_TOL);
    if !any_nz_fixed && !has_candidate_disj_and_aux(st) {
        return None;
    }
    let (mut col_mark, mut stamp) = (Vec::new(), 0u32);
    let (mut pos_bins, mut neg_bins) = (Vec::new(), Vec::new());

    let (disj_rows, mut work) = extract_disj_rows_only(
        st,
        &mut col_mark,
        &mut stamp,
        &mut pos_bins,
        &mut neg_bins,
        any_nz_fixed,
        budget,
    )?;
    if disj_rows.is_empty() {
        crate::work::add(work.max(1) as u64);
        return None;
    }

    let mut data = ExtractedDisjData {
        rules: vec![Vec::new(); n],
        total_rules: 0,
        disj_rows,
        cap_rows: Vec::new(),
    };
    for i in 0..st.active_rows.len() {
        if i.is_multiple_of(4096) && budget.is_time_exceeded() {
            return None;
        }
        let rlen = st.row_cols[i].len();
        if !st.active_rows[i] || !(2..=MAX_CAP_ROW_LEN).contains(&rlen) {
            continue;
        }
        let (lhs, rhs) = (st.row_lhs[i], st.row_rhs[i]);
        if !any_nz_fixed && !row_can_be_rule_or_cap_no_fixed(lhs, rhs, rlen) {
            continue;
        }
        let (lhs_int, rhs_int) = (exact_int_i64(lhs), exact_int_i64(rhs));
        if (lhs_int.is_none() && rhs_int.is_none()) || !first_nz_unit_bin_compatible(st, i) {
            continue;
        }
        let st_id = next_stamp(&mut stamp, &mut col_mark);
        let Some((shift, scanned)) =
            scan_exact_unit_bin_row(st, i, &mut col_mark, st_id, &mut pos_bins, &mut neg_bins)
        else {
            continue;
        };
        work += scanned;

        if let Some(eff_rhs) = rhs_int.and_then(|bi| bi.checked_sub(shift)) {
            data.classify_le_aux(i, eff_rhs, &pos_bins, &neg_bins);
        }
        if let Some(eff_lhs) = lhs_int.and_then(|bi| bi.checked_sub(shift)) {
            data.classify_ge_aux(i, eff_lhs, &pos_bins, &neg_bins);
        }
    }

    crate::work::add(work.max(1) as u64);
    for list in &mut data.rules {
        if list.len() > 1 {
            list.sort_unstable();
            list.dedup();
        }
    }
    Some(data)
}

fn compute_rule_topo_levels(n: usize, rules: &[Vec<Vec<usize>>]) -> Vec<Option<u32>> {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut indeg = vec![0u32; n];
    for (u, u_rules) in rules.iter().enumerate() {
        for &v in u_rules.iter().flatten() {
            adj[u].push(v);
            indeg[v] = indeg[v].saturating_add(1);
        }
    }
    let mut level: Vec<Option<u32>> = vec![None; n];
    let mut q = VecDeque::new();
    for u in 0..n {
        if indeg[u] == 0 && !rules[u].is_empty() {
            level[u] = Some(0);
            q.push_back(u);
        }
    }
    while let Some(u) = q.pop_front() {
        let next_lvl = level[u].map_or(0, |l| l.saturating_add(1));
        for &v in &adj[u] {
            if indeg[v] > 0 {
                indeg[v] -= 1;
                if indeg[v] == 0 {
                    level[v] = Some(next_lvl);
                    q.push_back(v);
                }
            }
        }
    }
    level
}

fn simplify_disjunctions(
    st: &mut PresolveState<'_>,
    disj_rows: &mut [DisjRow],
    rules: &[Vec<Vec<usize>>],
    topo_level: &[Option<u32>],
    budget: Budget,
) -> PassResult {
    let mut in_row = vec![0u32; st.num_vars()];
    let mut stamp = 0u32;
    let (mut cands, mut removed_cols) = (Vec::new(), Vec::new());
    let (mut changed, mut work) = (false, 0usize);

    for (idx, drow) in disj_rows.iter_mut().enumerate() {
        if idx.is_multiple_of(2048) && budget.is_time_exceeded() {
            break;
        }
        let st_id = next_stamp(&mut stamp, &mut in_row);
        cands.clear();
        for &u in &drow.cols {
            in_row[u] = st_id;
            if let Some(lvl) = topo_level[u]
                && !rules[u].is_empty()
            {
                cands.push((lvl, u));
            }
        }
        if cands.is_empty() {
            continue;
        }
        cands.sort_unstable();
        removed_cols.clear();
        for &(_, u) in &cands {
            work += 1;
            let dominated = rules[u].iter().any(|body| {
                work += body.len();
                body.iter().all(|&v| v != u && in_row[v] == st_id)
            });
            if dominated {
                in_row[u] = 0;
                removed_cols.push(u);
            }
        }
        if removed_cols.is_empty() {
            continue;
        }
        drow.cols.retain(|&u| in_row[u] == st_id);
        if drow.cols.is_empty() {
            return PassResult::Infeasible;
        }
        if drow.can_mutate {
            let r = drow.row;
            let mut w = 0usize;
            for p in 0..st.row_cols[r].len() {
                let c = st.row_cols[r][p];
                if !is_exact_bin01(st, c) || in_row[c] == st_id {
                    st.row_cols[r][w] = c;
                    st.row_vals[r][w] = st.row_vals[r][p];
                    w += 1;
                }
            }
            st.row_cols[r].truncate(w);
            st.row_vals[r].truncate(w);
            st.check_row_paranoia(r, "presolve_disj_simp_le", "presolve_disj_simp_ge");
            st.stats.coeffs_tightened += removed_cols.len();
            changed = true;
        }
        if drow.cols.len() == 1 {
            let forced = drow.cols[0];
            if st.ub[forced] < 1.0 - BOUND_TOL {
                return PassResult::Infeasible;
            }
            if st.lb[forced] < 1.0 - BOUND_TOL {
                if let Some(dbg) = st.debug_sol.as_ref() {
                    dbg.check_var_bound(
                        ColIdx(forced as u32),
                        1.0,
                        st.ub[forced],
                        "presolve_disj_unit",
                    );
                }
                st.lb[forced] = 1.0;
                st.stats.bounds_tightened += 1;
                changed = true;
            }
        }
    }

    crate::work::add(work.max(1) as u64);
    PassResult::from_bool(changed)
}

// ---------- Capacity contradiction certification ----------

#[inline]
fn cap_density_less(a: &CapRow, b: &CapRow) -> bool {
    let lhs = u128::from(a.cap) * (b.cols.len() as u128);
    let rhs = u128::from(b.cap) * (a.cols.len() as u128);
    (lhs, a.cap, a.cols.len()) < (rhs, b.cap, b.cols.len())
}

fn check_capacity_contradiction(
    st: &PresolveState<'_>,
    data: &ExtractedDisjData,
    budget: Budget,
) -> bool {
    let n = st.num_vars();
    let mut best_cap = vec![usize::MAX; n];
    for (ci, cap) in data.cap_rows.iter().enumerate() {
        for &u in &cap.cols {
            let cur = best_cap[u];
            if cur == usize::MAX || cap_density_less(cap, &data.cap_rows[cur]) {
                best_cap[u] = ci;
            }
        }
    }

    let mut sig_groups: BTreeMap<Vec<usize>, Vec<usize>> = BTreeMap::new();
    let mut sig_buf = Vec::new();
    for (di, drow) in data.disj_rows.iter().enumerate() {
        if di.is_multiple_of(4096) && budget.is_time_exceeded() {
            return false;
        }
        sig_buf.clear();
        if drow.cols.iter().all(|&u| {
            let ci = best_cap[u];
            if ci == usize::MAX {
                false
            } else {
                sig_buf.push(ci);
                true
            }
        }) && !sig_buf.is_empty()
        {
            sig_buf.sort_unstable();
            sig_buf.dedup();
            sig_groups.entry(sig_buf.clone()).or_default().push(di);
        }
    }

    let (mut used, mut stamp, mut work) = (vec![0u32; n], 0u32, 0usize);
    for (sig, idxs) in &sig_groups {
        if budget.is_time_exceeded() {
            break;
        }
        if try_certify_group(st, data, sig, idxs, &mut used, &mut stamp, &mut work) {
            crate::work::add(work.max(1) as u64);
            return true;
        }
    }

    if !budget.is_time_exceeded()
        && sig_groups.len() >= 2
        && sig_groups.len() <= MAX_SUBSET_SIGS
        && data.disj_rows.len() <= MAX_SUBSET_COVERS
    {
        let entries: Vec<(&Vec<usize>, &Vec<usize>)> = sig_groups.iter().collect();
        let mut merged_idxs = Vec::new();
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
                && try_certify_group(
                    st,
                    data,
                    sig_sup,
                    &merged_idxs,
                    &mut used,
                    &mut stamp,
                    &mut work,
                )
            {
                crate::work::add(work.max(1) as u64);
                return true;
            }
        }
    }

    crate::work::add(work.max(1) as u64);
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
        if cap_rows[ci]
            .cols
            .iter()
            .all(|&u| !needed[u] || cov_cnt[u] >= 2)
        {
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
    used: &mut [u32],
    stamp: &mut u32,
    work: &mut usize,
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
    let mark = next_stamp(stamp, used);
    let mut chosen = Vec::new();
    for di in ordered {
        let cols = &data.disj_rows[di].cols;
        *work += cols.len();
        if cols.iter().all(|&u| used[u] != mark) {
            for &u in cols {
                used[u] = mark;
            }
            chosen.push(di);
        }
    }
    (chosen.len() as u64) > eff_cap && verify_disj_cap_certificate(st, &chosen, &active_sig, data)
}

fn extract_verified_unit_bin_row(
    st: &PresolveState<'_>,
    row: usize,
    negated: bool,
    bound: f64,
) -> Option<(i64, Vec<usize>)> {
    if !st.active_rows[row] {
        return None;
    }
    let bound_i = exact_int_i64(bound)?;
    let target_coeff = if negated { -1.0 } else { 1.0 };
    let mut shift = 0i64;
    let mut cols = Vec::new();
    for (&c, &a) in st.row_cols[row].iter().zip(&st.row_vals[row]) {
        if a == 0.0 {
            continue;
        }
        if st.substituted[c] {
            return None;
        }
        if let Some(fv) = exact_fixed_int(st, c) {
            shift = shift.checked_add(exact_int_i64(a)?.checked_mul(fv)?)?;
        } else if !is_exact_bin01(st, c) || (a - target_coeff).abs() > EXACT_TOL {
            return None;
        } else {
            cols.push(c);
        }
    }
    cols.sort_unstable();
    if cols.windows(2).any(|w| w[0] == w[1]) {
        return None;
    }
    let eff = bound_i.checked_sub(shift)?;
    let val = if negated { eff.checked_neg()? } else { eff };
    Some((val, cols))
}

fn verify_disj_cap_certificate(
    st: &PresolveState<'_>,
    chosen_disj: &[usize],
    active_caps: &[usize],
    data: &ExtractedDisjData,
) -> bool {
    let n = st.num_vars();
    let mut covered_by_caps = vec![false; n];
    let mut total_cap = 0i128;

    for &ci in active_caps {
        let cap_row = &data.cap_rows[ci];
        let bound = if cap_row.negated {
            st.row_lhs[cap_row.row]
        } else {
            st.row_rhs[cap_row.row]
        };
        let Some((cap_i, cols)) =
            extract_verified_unit_bin_row(st, cap_row.row, cap_row.negated, bound)
        else {
            return false;
        };
        if cap_i < 0 || (cap_i as u64) != cap_row.cap {
            return false;
        }
        total_cap += i128::from(cap_row.cap);
        for u in cols {
            covered_by_caps[u] = true;
        }
    }

    let mut seen_disj_var = vec![false; n];
    let mut count = 0i128;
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

fn verify_exact_disj_row_in_state(
    st: &PresolveState<'_>,
    drow: &DisjRow,
    rules: &[Vec<Vec<usize>>],
) -> bool {
    let bound = if drow.negated {
        st.row_rhs[drow.row]
    } else {
        st.row_lhs[drow.row]
    };
    let Some((req, state_cols)) = extract_verified_unit_bin_row(st, drow.row, drow.negated, bound)
    else {
        return false;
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
    let mut covered = drow.cols.clone();
    loop {
        let mut added = false;
        for &u in &state_cols {
            if covered.binary_search(&u).is_err()
                && rules[u]
                    .iter()
                    .any(|body| body.iter().all(|v| covered.binary_search(v).is_ok()))
            {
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
