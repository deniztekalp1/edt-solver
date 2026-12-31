//! Dependency-ordered binary disjunction simplification and exact capacity-cover contradiction check.
//!
//! Two primal-exact reductions:
//! 1. **Disjunction simplification**: Given binary implication-cover rules `x_u <= sum_{v in S} x_v`
//!    and binary covering rows `sum_{j in D} x_j >= 1`, whenever `u in D` and `S subseteq D \ {u}`,
//!    `x_u` is redundant in the cover and the row safely tightens to `sum_{j in D \ {u}} x_j >= 1`.
//!    Variables are processed in Kahn topological level order of the dependency DAG (`u -> v` for
//!    `v in S`) so the simplification is strictly permutation-invariant.
//! 2. **Exact cardinality contradiction** (delegated to `disj_simplify_cert`): Groups simplified
//!    binary covers by their tightest capacity-density covering rows and certifies exact integer
//!    contradictions directly against `PresolveState`.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::BOUND_TOL;
use crate::presolve::cliques::is_unfixed_bin01;
use crate::presolve::disj_simplify_cert::check_capacity_contradiction;
use crate::presolve::state::{PassResult, PresolveState};
use std::collections::VecDeque;

pub(super) const EXACT_TOL: f64 = 1e-12;
const MAX_RULE_BODY: usize = 4;
const MAX_RULES_PER_VAR: usize = 16;
const MAX_TOTAL_RULES: usize = 500_000;
const MAX_DISJ_ROWS: usize = 200_000;
const MAX_CAP_ROWS: usize = 100_000;
const MAX_DISJ_ROW_LEN: usize = 1_024;
const MAX_CAP_ROW_LEN: usize = 1_024;

#[derive(Debug, Clone)]
pub(super) struct DisjRow {
    pub(super) row: usize,
    pub(super) can_mutate: bool,
    pub(super) negated: bool,
    pub(super) cols: Vec<usize>,
}

#[derive(Debug, Clone)]
pub(super) struct CapRow {
    pub(super) row: usize,
    pub(super) negated: bool,
    pub(super) cap: u64,
    pub(super) cols: Vec<usize>,
}

pub(super) struct ExtractedDisjData {
    pub(super) rules: Vec<Vec<Vec<usize>>>,
    pub(super) total_rules: usize,
    pub(super) disj_rows: Vec<DisjRow>,
    pub(super) cap_rows: Vec<CapRow>,
}

impl ExtractedDisjData {
    fn new(n: usize, disj_rows: Vec<DisjRow>) -> Self {
        Self {
            rules: vec![Vec::new(); n],
            total_rules: 0,
            disj_rows,
            cap_rows: Vec::new(),
        }
    }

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

    fn classify_le_aux(
        &mut self,
        row: usize,
        eff_rhs: i64,
        pos_bins: &[usize],
        neg_bins: &[usize],
    ) {
        if eff_rhs <= 0 && pos_bins.len() == 1 && !neg_bins.is_empty() {
            self.record_rule(pos_bins[0], neg_bins);
            return;
        }
        if neg_bins.is_empty()
            && eff_rhs >= 1
            && (eff_rhs as usize) < pos_bins.len()
            && self.cap_rows.len() < MAX_CAP_ROWS
        {
            let mut cols = pos_bins.to_vec();
            cols.sort_unstable();
            self.cap_rows.push(CapRow {
                row,
                negated: false,
                cap: eff_rhs as u64,
                cols,
            });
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
            return;
        }
        if pos_bins.is_empty()
            && eff_lhs <= -1
            && let Some(cap_i) = eff_lhs.checked_neg()
            && (cap_i as usize) < neg_bins.len()
            && self.cap_rows.len() < MAX_CAP_ROWS
        {
            let mut cols = neg_bins.to_vec();
            cols.sort_unstable();
            self.cap_rows.push(CapRow {
                row,
                negated: true,
                cap: cap_i as u64,
                cols,
            });
        }
    }
}

/// Runs dependency-ordered binary disjunction simplification and exact capacity-cover
/// contradiction certification.
pub(super) fn run_disj_simplify_presolve(st: &mut PresolveState<'_>, budget: Budget) -> PassResult {
    let n = st.num_vars();
    let m = st.active_rows.len();
    if n < 2 || m < 2 {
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
        match simplify_disjunctions(st, &mut data.disj_rows, &data.rules, &topo_level, budget) {
            PassResult::Infeasible => return PassResult::Infeasible,
            PassResult::Changed => changed = true,
            PassResult::Unchanged => {}
        }
    }

    if !budget.is_time_exceeded()
        && !data.cap_rows.is_empty()
        && check_capacity_contradiction(st, &data, budget)
    {
        return PassResult::Infeasible;
    }

    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

#[inline]
pub(super) fn exact_int_i64(x: f64) -> Option<i64> {
    if !x.is_finite() || x.abs() > 1e15 {
        return None;
    }
    let r = x.round();
    ((x - r).abs() <= EXACT_TOL).then_some(r as i64)
}

#[inline]
pub(super) fn exact_fixed_int(st: &PresolveState<'_>, col: usize) -> Option<i64> {
    if !st.is_fixed(col) {
        return None;
    }
    let l = exact_int_i64(st.lb[col])?;
    let u = exact_int_i64(st.ub[col])?;
    (l == u).then_some(l)
}

#[inline]
pub(super) fn is_exact_bin01(st: &PresolveState<'_>, col: usize) -> bool {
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
    let mut shift: i64 = 0;
    let mut scanned = 0usize;
    for (&c, &a) in st.row_cols[row].iter().zip(st.row_vals[row].iter()) {
        scanned += 1;
        if a == 0.0 {
            continue;
        }
        if st.substituted[c] || col_mark[c] == stamp {
            return None;
        }
        col_mark[c] = stamp;
        if let Some(fv) = exact_fixed_int(st, c) {
            let ai = exact_int_i64(a)?;
            shift = ai.checked_mul(fv).and_then(|p| shift.checked_add(p))?;
            continue;
        }
        if !is_exact_bin01(st, c) {
            return None;
        }
        if (a - 1.0).abs() <= EXACT_TOL {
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
    if let Some((&c0, &a0)) = st.row_cols[row]
        .iter()
        .zip(st.row_vals[row].iter())
        .find(|&(_, &a)| a != 0.0)
    {
        if st.substituted[c0] {
            return false;
        }
        if !st.is_fixed(c0) && ((a0.abs() - 1.0).abs() > EXACT_TOL || !is_exact_bin01(st, c0)) {
            return false;
        }
    }
    true
}

/// Phase 1 fast screen: extracts binary covering rows `sum x_j >= 1` (or `-sum x_j <= -1`).
/// On models with no covering rows, exits in O(m) bound checks without touching rule or capacity rows.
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
    let m = st.active_rows.len();
    let mut disj_rows = Vec::new();
    let mut work = 0usize;

    for i in 0..m {
        if i.is_multiple_of(4096) && budget.is_time_exceeded() {
            return None;
        }
        if !st.active_rows[i] || !(2..=MAX_DISJ_ROW_LEN).contains(&st.row_cols[i].len()) {
            continue;
        }
        let lhs = st.row_lhs[i];
        let rhs = st.row_rhs[i];
        if !any_fixed && (lhs - 1.0).abs() > EXACT_TOL && (rhs + 1.0).abs() > EXACT_TOL {
            continue;
        }
        let lhs_int = exact_int_i64(lhs);
        let rhs_int = exact_int_i64(rhs);
        if lhs_int.is_none() && rhs_int.is_none() {
            continue;
        }
        if !first_nz_unit_bin_compatible(st, i) {
            continue;
        }

        if col_mark.is_empty() {
            col_mark.resize(n, 0);
        }
        *stamp = stamp.wrapping_add(1);
        if *stamp == 0 {
            col_mark.fill(0);
            *stamp = 1;
        }
        let Some((shift, scanned)) =
            scan_exact_unit_bin_row(st, i, col_mark, *stamp, pos_bins, neg_bins)
        else {
            continue;
        };
        work += scanned;

        if let Some(bi) = lhs_int
            && let Some(eff_lhs) = bi.checked_sub(shift)
            && eff_lhs == 1
            && neg_bins.is_empty()
            && pos_bins.len() >= 2
            && disj_rows.len() < MAX_DISJ_ROWS
        {
            let mut cols = pos_bins.clone();
            cols.sort_unstable();
            disj_rows.push(DisjRow {
                row: i,
                can_mutate: !rhs.is_finite(),
                negated: false,
                cols,
            });
        } else if let Some(bi) = rhs_int
            && let Some(eff_rhs) = bi.checked_sub(shift)
            && eff_rhs == -1
            && pos_bins.is_empty()
            && neg_bins.len() >= 2
            && disj_rows.len() < MAX_DISJ_ROWS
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
    Some((disj_rows, work))
}

#[inline]
fn row_can_be_rule_or_cap_no_fixed(lhs: f64, rhs: f64, len: usize) -> bool {
    let le_cap = rhs.is_finite() && rhs >= 1.0 - EXACT_TOL;
    let ge_cap = lhs.is_finite() && lhs <= -1.0 + EXACT_TOL;
    let le_rule = len <= MAX_RULE_BODY + 1 && rhs.is_finite() && rhs <= EXACT_TOL;
    let ge_rule = len <= MAX_RULE_BODY + 1 && lhs.is_finite() && lhs >= -EXACT_TOL;
    le_cap || ge_cap || le_rule || ge_rule
}

/// Zero-allocation O(m) bound-only screen: when no variable is fixed to a nonzero value,
/// both a candidate disjunction row and a candidate rule/capacity row must exist.
fn has_candidate_disj_and_aux(st: &PresolveState<'_>) -> bool {
    let mut saw_disj = false;
    let mut saw_aux = false;
    for i in 0..st.active_rows.len() {
        if !st.active_rows[i] {
            continue;
        }
        let rlen = st.row_cols[i].len();
        if rlen < 2 {
            continue;
        }
        let lhs = st.row_lhs[i];
        let rhs = st.row_rhs[i];
        if rlen <= MAX_DISJ_ROW_LEN
            && ((lhs - 1.0).abs() <= EXACT_TOL || (rhs + 1.0).abs() <= EXACT_TOL)
        {
            saw_disj = true;
        }
        if rlen <= MAX_CAP_ROW_LEN && row_can_be_rule_or_cap_no_fixed(lhs, rhs, rlen) {
            saw_aux = true;
        }
        if saw_disj && saw_aux {
            return true;
        }
    }
    false
}

fn extract_disj_data(st: &PresolveState<'_>, budget: Budget) -> Option<ExtractedDisjData> {
    let n = st.num_vars();
    let m = st.active_rows.len();
    let any_nz_fixed =
        (0..n).any(|j| !st.substituted[j] && st.is_fixed(j) && st.fixed_val(j).abs() > EXACT_TOL);
    if !any_nz_fixed && !has_candidate_disj_and_aux(st) {
        return None;
    }

    let mut col_mark: Vec<u32> = Vec::new();
    let mut stamp = 0u32;
    let mut pos_bins: Vec<usize> = Vec::new();
    let mut neg_bins: Vec<usize> = Vec::new();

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

    let mut data = ExtractedDisjData::new(n, disj_rows);
    for i in 0..m {
        if i.is_multiple_of(4096) && budget.is_time_exceeded() {
            return None;
        }
        let rlen = st.row_cols[i].len();
        if !st.active_rows[i] || !(2..=MAX_CAP_ROW_LEN).contains(&rlen) {
            continue;
        }
        let lhs = st.row_lhs[i];
        let rhs = st.row_rhs[i];
        if !any_nz_fixed && !row_can_be_rule_or_cap_no_fixed(lhs, rhs, rlen) {
            continue;
        }
        let lhs_int = exact_int_i64(lhs);
        let rhs_int = exact_int_i64(rhs);
        if lhs_int.is_none() && rhs_int.is_none() {
            continue;
        }
        if !first_nz_unit_bin_compatible(st, i) {
            continue;
        }

        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            col_mark.fill(0);
            stamp = 1;
        }
        let Some((shift, scanned)) =
            scan_exact_unit_bin_row(st, i, &mut col_mark, stamp, &mut pos_bins, &mut neg_bins)
        else {
            continue;
        };
        work += scanned;

        if let Some(bi) = rhs_int
            && let Some(eff_rhs) = bi.checked_sub(shift)
        {
            data.classify_le_aux(i, eff_rhs, &pos_bins, &neg_bins);
        }
        if let Some(bi) = lhs_int
            && let Some(eff_lhs) = bi.checked_sub(shift)
        {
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

/// Computes permutation-invariant Kahn topological levels on the dependency graph
/// `u -> v` (for every rule `u <= S` and `v in S`). Nodes in cycles keep `u32::MAX`.
fn compute_rule_topo_levels(n: usize, rules: &[Vec<Vec<usize>>]) -> Vec<u32> {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut indeg = vec![0u32; n];
    for (u, u_rules) in rules.iter().enumerate() {
        for body in u_rules {
            for &v in body {
                adj[u].push(v);
                indeg[v] = indeg[v].saturating_add(1);
            }
        }
    }
    let mut level = vec![u32::MAX; n];
    let mut q = VecDeque::new();
    for u in 0..n {
        if indeg[u] == 0 && !rules[u].is_empty() {
            level[u] = 0;
            q.push_back(u);
        }
    }
    while let Some(u) = q.pop_front() {
        let next_lvl = level[u].saturating_add(1);
        for &v in &adj[u] {
            if indeg[v] > 0 {
                indeg[v] -= 1;
                if indeg[v] == 0 {
                    level[v] = next_lvl;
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
    topo_level: &[u32],
    budget: Budget,
) -> PassResult {
    let n = st.num_vars();
    let mut in_row = vec![0u32; n];
    let mut stamp = 0u32;
    let mut cands: Vec<(u32, usize)> = Vec::new();
    let mut removed_cols: Vec<usize> = Vec::new();
    let mut changed = false;
    let mut work = 0usize;

    for (idx, drow) in disj_rows.iter_mut().enumerate() {
        if idx.is_multiple_of(2048) && budget.is_time_exceeded() {
            break;
        }
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            in_row.fill(0);
            stamp = 1;
        }
        cands.clear();
        for &u in &drow.cols {
            in_row[u] = stamp;
            if topo_level[u] < u32::MAX && !rules[u].is_empty() {
                cands.push((topo_level[u], u));
            }
        }
        if cands.is_empty() {
            continue;
        }
        cands.sort_unstable_by_key(|&(lvl, u)| (lvl, u));
        removed_cols.clear();
        for &(_, u) in &cands {
            work += 1;
            let dominated = rules[u].iter().any(|body| {
                work += body.len();
                body.iter().all(|&v| v != u && in_row[v] == stamp)
            });
            if dominated {
                in_row[u] = 0;
                removed_cols.push(u);
            }
        }
        if removed_cols.is_empty() {
            continue;
        }

        drow.cols.retain(|&u| in_row[u] == stamp);
        if drow.cols.is_empty() {
            return PassResult::Infeasible;
        }

        if drow.can_mutate {
            let r = drow.row;
            let mut w = 0usize;
            for p in 0..st.row_cols[r].len() {
                let c = st.row_cols[r][p];
                if !is_exact_bin01(st, c) || in_row[c] == stamp {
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
    if changed {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}
