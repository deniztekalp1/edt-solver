//! Paired binary probing for coupled demand-row conflict extraction and contradiction certificates.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::lp::safe_dual::{add_directed, term_bound_down};
use crate::presolve::cliques::is_unfixed_bin01;
use crate::presolve::locks::ExactExpansion;
use crate::presolve::state::{
    PassResult, PresolveState, bin_lit, compute_row_activity, implied_var_bounds, next_stamp,
};
use crate::presolve::{BOUND_TOL, MAX_PROBING_CONFLICTS};
use crate::problem::VarType;
use crate::row_activity::row_activity_contradicts;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

const EXACT_TOL: f64 = 1e-12;
const MAX_DEMAND_ROW_LEN: usize = 1_024;
const MAX_DEMAND_ROWS: usize = 512;
const MAX_COUPLE_ROW_LEN: usize = 128;
const MAX_COUPLE_DEMAND_VARS_PER_ROW: usize = 128;
const MAX_CAND_ROW_PAIRS: usize = 64;
const MAX_EMPTY_CAND_STREAK: usize = 16;

const MAX_PROBE_ROW_LEN: usize = 256;
const MAX_IMPL_DEGREE: usize = 128;
const MAX_PAIR_POPS: usize = 400;
const MAX_PAIR_NZ: usize = 25_000;
const MAX_TOTAL_PAIR_POPS: usize = 60_000;
const MAX_TOTAL_PAIR_NZ: usize = 1_200_000;
const MAX_TOTAL_PAIRS_PROBED: usize = 512;
const MAX_SAFE_COEFF: f64 = 1e9;
const MAX_SAFE_BOUND: f64 = 1e9;
const CONTRA_BOUND_TOL: f64 = 1e-5;

const ROW_SAFE: u8 = 1;
const ROW_HAS_LHS: u8 = 2;
const ROW_HAS_RHS: u8 = 4;

#[derive(Debug, Clone)]
struct DemandRow {
    row: usize,
    negated: bool,
    demand: u64,
    cols: Vec<usize>,
}

#[derive(Debug, Clone, Copy)]
struct CandRowPair {
    r1: usize,
    r2: usize,
    non_conflict_budget: u64,
    demand_sum: u64,
    len_sum: usize,
    min_shared_len: usize,
    shared_hits: usize,
}

#[derive(Debug, Clone, Copy, Default)]
struct PairedProbeTotals {
    pops: usize,
    nz: usize,
    probed: usize,
}

struct PairedProbeWork {
    col_rows: Vec<Vec<(u32, bool)>>,
    row_flags: Vec<u8>,
    impl_adj: Vec<Vec<u32>>,
    lit_queue: VecDeque<u32>,
    queue: VecDeque<usize>,
    in_queue: Vec<bool>,
    touched_mark: Vec<u32>,
    stamp: u32,
    undo: Vec<(usize, f64, f64)>,
    totals: PairedProbeTotals,
}

impl PairedProbeWork {
    fn build(st: &PresolveState<'_>, budget: Budget) -> Option<Self> {
        let (n, m) = (st.num_vars(), st.active_rows.len());
        let mut col_rows = vec![Vec::new(); n];
        let mut row_flags = vec![0u8; m];
        let (mut seen, mut seen_stamp) = (vec![0u32; n], 0u32);

        for i in 0..m {
            if i.is_multiple_of(8192) && budget.is_time_exceeded() {
                return None;
            }
            if !st.active_rows[i] || st.row_cols[i].len() > MAX_PROBE_ROW_LEN {
                continue;
            }
            let (lhs, rhs) = (st.row_lhs[i], st.row_rhs[i]);
            if (!lhs.is_finite() && !rhs.is_finite())
                || (lhs.is_finite() && lhs.abs() > 1e12)
                || (rhs.is_finite() && rhs.abs() > 1e12)
            {
                continue;
            }
            let st_id = next_stamp(&mut seen_stamp, &mut seen);
            let safe = st.row_cols[i].iter().zip(&st.row_vals[i]).all(|(&c, &a)| {
                if a == 0.0 {
                    return true;
                }
                let ok = !st.substituted[c]
                    && seen[c] != st_id
                    && a.is_finite()
                    && (1e-9..=MAX_SAFE_COEFF).contains(&a.abs())
                    && (!st.lb[c].is_finite() || st.lb[c].abs() <= MAX_SAFE_BOUND)
                    && (!st.ub[c].is_finite() || st.ub[c].abs() <= MAX_SAFE_BOUND);
                seen[c] = st_id;
                ok
            });
            if !safe {
                continue;
            }
            row_flags[i] = ROW_SAFE
                | if lhs.is_finite() { ROW_HAS_LHS } else { 0 }
                | if rhs.is_finite() { ROW_HAS_RHS } else { 0 };
            for (&c, &a) in st.row_cols[i].iter().zip(&st.row_vals[i]) {
                if a.abs() > 1e-12 && !st.substituted[c] {
                    col_rows[c].push((i as u32, a > 0.0));
                }
            }
        }

        let mut work = Self {
            col_rows,
            row_flags,
            impl_adj: vec![Vec::new(); n.saturating_mul(2)],
            lit_queue: VecDeque::new(),
            queue: VecDeque::new(),
            in_queue: vec![false; m],
            touched_mark: vec![0; n],
            stamp: 1,
            undo: Vec::new(),
            totals: PairedProbeTotals::default(),
        };
        for &(c0, v0, c1, v1) in st
            .orig_conflicts
            .iter()
            .chain(&st.impl_conflicts)
            .chain(&st.clique_conflicts)
        {
            if c0 < n && c1 < n && c0 != c1 {
                work.add_implication(c0, v0, c1, !v1);
            }
        }
        Some(work)
    }

    fn add_implication(&mut self, c0: usize, v0: bool, c1: usize, v1: bool) {
        if c0 == c1 {
            return;
        }
        for (from, to) in [
            (bin_lit(c0, v0), bin_lit(c1, v1)),
            (bin_lit(c1, !v1), bin_lit(c0, !v0)),
        ] {
            let list = &mut self.impl_adj[from as usize];
            if list.len() < MAX_IMPL_DEGREE && !list.contains(&to) {
                list.push(to);
            }
        }
    }

    #[inline]
    fn already_conflicts_11(&self, a: usize, b: usize) -> bool {
        self.impl_adj[bin_lit(a, true) as usize].contains(&bin_lit(b, false))
    }

    #[inline]
    fn budget_exhausted(&self) -> bool {
        self.totals.pops >= MAX_TOTAL_PAIR_POPS
            || self.totals.nz >= MAX_TOTAL_PAIR_NZ
            || self.totals.probed >= MAX_TOTAL_PAIRS_PROBED
    }

    fn enqueue_directional(&mut self, col: usize, dirs: (bool, bool), skip_row: usize) {
        let (lb_up, ub_dn) = dirs;
        for &(r_u32, pos) in &self.col_rows[col] {
            let r = r_u32 as usize;
            let f = self.row_flags[r];
            if r == skip_row || self.in_queue[r] || (f & ROW_SAFE) == 0 {
                continue;
            }
            let (has_l, has_r) = ((f & ROW_HAS_LHS) != 0, (f & ROW_HAS_RHS) != 0);
            if (lb_up && ((pos && has_r) || (!pos && has_l)))
                || (ub_dn && ((pos && has_l) || (!pos && has_r)))
            {
                self.in_queue[r] = true;
                self.queue.push_back(r);
            }
        }
    }

    fn drain_impls(
        &mut self,
        st: &mut PresolveState<'_>,
        stamp: u32,
        nz_scanned: &mut usize,
    ) -> bool {
        while let Some(lit) = self.lit_queue.pop_front() {
            let adj_len = self.impl_adj[lit as usize].len();
            *nz_scanned += adj_len;
            for idx in 0..adj_len {
                let to_lit = self.impl_adj[lit as usize][idx];
                let tc = (to_lit >> 1) as usize;
                if st.var_types[tc] != VarType::Binary || st.substituted[tc] {
                    continue;
                }
                let tv = if (to_lit & 1) != 0 { 1.0 } else { 0.0 };
                if st.lb[tc] > tv + CONTRA_BOUND_TOL || st.ub[tc] < tv - CONTRA_BOUND_TOL {
                    return false;
                }
                let (lb_up, ub_dn) = (tv > st.lb[tc] + BOUND_TOL, tv < st.ub[tc] - BOUND_TOL);
                if lb_up || ub_dn {
                    if self.touched_mark[tc] != stamp {
                        self.touched_mark[tc] = stamp;
                        self.undo.push((tc, st.lb[tc], st.ub[tc]));
                    }
                    st.lb[tc] = tv;
                    st.ub[tc] = tv;
                    self.lit_queue.push_back(to_lit);
                    self.enqueue_directional(tc, (lb_up, ub_dn), usize::MAX);
                }
            }
        }
        true
    }

    fn probe_pair_both_one(&mut self, st: &mut PresolveState<'_>, a: usize, b: usize) -> bool {
        self.undo.clear();
        self.queue.clear();
        self.lit_queue.clear();
        let stamp = next_stamp(&mut self.stamp, &mut self.touched_mark);
        for v in [a, b] {
            self.touched_mark[v] = stamp;
            self.undo.push((v, st.lb[v], st.ub[v]));
            st.lb[v] = 1.0;
            self.enqueue_directional(v, (true, false), usize::MAX);
            self.lit_queue.push_back(bin_lit(v, true));
        }

        let max_pops = MAX_TOTAL_PAIR_POPS
            .saturating_sub(self.totals.pops)
            .min(MAX_PAIR_POPS);
        let max_nz = MAX_TOTAL_PAIR_NZ
            .saturating_sub(self.totals.nz)
            .min(MAX_PAIR_NZ);
        let (mut contradiction, mut pops, mut nz_scanned) = (false, 0usize, 0usize);

        loop {
            if !self.drain_impls(st, stamp, &mut nz_scanned) {
                contradiction = true;
                break;
            }
            let Some(i) = self.queue.pop_front() else {
                break;
            };
            self.in_queue[i] = false;
            pops += 1;
            nz_scanned += st.row_cols[i].len();
            if pops > max_pops || nz_scanned > max_nz {
                break;
            }
            if row_activity_contradicts(
                &st.row_cols[i],
                &st.row_vals[i],
                &st.lb,
                &st.ub,
                st.row_lhs[i],
                st.row_rhs[i],
            ) {
                contradiction = true;
                break;
            }
            let act = compute_row_activity(&st.row_cols[i], &st.row_vals[i], &st.lb, &st.ub);
            if act.inf_min > 1 && act.inf_max > 1 {
                continue;
            }
            let (lhs, rhs) = (st.row_lhs[i], st.row_rhs[i]);
            for idx in 0..st.row_cols[i].len() {
                let (j, coeff) = (st.row_cols[i][idx], st.row_vals[i][idx]);
                if coeff.abs() <= 1e-9 {
                    continue;
                }
                if let Some((eff_l, eff_u)) =
                    implied_var_bounds(st.var_types[j], act, lhs, rhs, coeff, st.lb[j], st.ub[j])
                {
                    if eff_l > eff_u + CONTRA_BOUND_TOL {
                        contradiction = true;
                        break;
                    }
                    if eff_l > eff_u {
                        continue;
                    }
                    let dirs = (eff_l > st.lb[j] + BOUND_TOL, eff_u < st.ub[j] - BOUND_TOL);
                    if self.touched_mark[j] != stamp {
                        self.touched_mark[j] = stamp;
                        self.undo.push((j, st.lb[j], st.ub[j]));
                    }
                    st.lb[j] = eff_l;
                    st.ub[j] = eff_u;
                    if st.var_types[j] == VarType::Binary && (eff_u - eff_l).abs() <= BOUND_TOL {
                        self.lit_queue.push_back(bin_lit(j, eff_l > 0.5));
                    }
                    self.enqueue_directional(j, dirs, i);
                }
            }
            if contradiction {
                break;
            }
        }

        while let Some(r) = self.queue.pop_front() {
            self.in_queue[r] = false;
        }
        self.lit_queue.clear();
        for &(col, ol, ou) in self.undo.iter().rev() {
            st.lb[col] = ol;
            st.ub[col] = ou;
        }
        self.totals.pops += pops;
        self.totals.nz += nz_scanned;
        crate::work::add((pops + nz_scanned).max(1) as u64);
        contradiction
    }
}

pub(super) fn run_paired_binary_probing(st: &mut PresolveState<'_>, budget: Budget) -> PassResult {
    let n = st.num_vars();
    if n < 4 || st.active_rows.len() < 2 {
        return PassResult::Unchanged;
    }
    let Some(mut demands) = extract_demand_rows(st, budget) else {
        return PassResult::Unchanged;
    };
    if demands.len() < 2 {
        return PassResult::Unchanged;
    }
    if demands.len() > MAX_DEMAND_ROWS {
        demands.sort_unstable_by(|a, b| {
            let lhs = u128::from(b.demand) * (a.cols.len() as u128);
            let rhs = u128::from(a.demand) * (b.cols.len() as u128);
            lhs.cmp(&rhs)
                .then_with(|| a.cols.len().cmp(&b.cols.len()))
                .then_with(|| a.row.cmp(&b.row))
        });
        demands.truncate(MAX_DEMAND_ROWS);
    }

    let has_deficit = (0..demands.len()).any(|i| {
        ((i + 1)..demands.len()).any(|j| {
            demands[i].demand + demands[j].demand
                > demands[i].cols.len().max(demands[j].cols.len()) as u64
        })
    });
    if !has_deficit {
        return PassResult::Unchanged;
    }

    let (col_couple_rows, cand_pairs) = build_coupled_demand_pairs(st, &demands, budget);
    if cand_pairs.is_empty() || budget.is_time_exceeded() {
        return PassResult::Unchanged;
    }
    let Some(mut work) = PairedProbeWork::build(st, budget) else {
        return PassResult::Unchanged;
    };

    let mut existing: BTreeSet<(usize, bool, usize, bool)> = st
        .orig_conflicts
        .iter()
        .chain(&st.impl_conflicts)
        .chain(&st.clique_conflicts)
        .map(|&(c0, v0, c1, v1)| {
            if c0 < c1 {
                (c0, v0, c1, v1)
            } else {
                (c1, v1, c0, v0)
            }
        })
        .collect();
    let mut newly_found = Vec::new();
    let (mut in_b, mut b_stamp) = (vec![0u32; n], 0u32);
    let mut empty_streak = 0usize;

    for cand in cand_pairs.iter().take(MAX_CAND_ROW_PAIRS) {
        if work.budget_exhausted()
            || empty_streak >= MAX_EMPTY_CAND_STREAK
            || budget.is_time_exceeded()
        {
            break;
        }
        let (da, db) = (&demands[cand.r1], &demands[cand.r2]);
        let matching =
            build_pair_matching(st, da, db, &col_couple_rows, &work, &mut in_b, &mut b_stamp);
        let before = newly_found.len();
        let mut export = ConflictExport {
            existing: &mut existing,
            newly_found: &mut newly_found,
        };
        if evaluate_demand_pair(st, (da, db), &matching, &mut work, &mut export, budget) {
            return PassResult::Infeasible;
        }
        empty_streak = if newly_found.len() == before {
            empty_streak + 1
        } else {
            0
        };
    }

    let mut exported = 0usize;
    for (c0, c1) in newly_found {
        if st.orig_conflicts.len() >= MAX_PROBING_CONFLICTS {
            break;
        }
        st.orig_conflicts.push((c0, true, c1, true));
        exported += 1;
    }
    if exported > 0 {
        PassResult::Changed
    } else {
        PassResult::Unchanged
    }
}

struct ConflictExport<'a> {
    existing: &'a mut BTreeSet<(usize, bool, usize, bool)>,
    newly_found: &'a mut Vec<(usize, usize)>,
}

fn evaluate_demand_pair(
    st: &mut PresolveState<'_>,
    pair: (&DemandRow, &DemandRow),
    matching: &[(usize, usize)],
    work: &mut PairedProbeWork,
    export: &mut ConflictExport<'_>,
    budget: Budget,
) -> bool {
    let (da, db) = pair;
    let max_sum_if_all_conflict = (da.cols.len() + db.cols.len()).saturating_sub(matching.len());
    let demand_sum = (da.demand as usize).saturating_add(db.demand as usize);
    if demand_sum <= max_sum_if_all_conflict {
        return false;
    }
    let deficit = demand_sum - max_sum_if_all_conflict;
    let mut verified_pairs = Vec::new();
    let mut non_conflicts = 0usize;

    for &(a, b) in matching {
        if work.budget_exhausted() || budget.is_time_exceeded() {
            break;
        }
        let conflicts = if !is_unfixed_bin01(st, a) || !is_unfixed_bin01(st, b) {
            false
        } else if work.already_conflicts_11(a, b) {
            true
        } else {
            work.totals.probed += 1;
            work.probe_pair_both_one(st, a, b)
        };
        if conflicts {
            if let Some(dbg) = st.debug_sol.as_ref() {
                dbg.check_le_cut(
                    &[ColIdx(a as u32), ColIdx(b as u32)],
                    &[1.0, 1.0],
                    1.0,
                    "presolve_paired_probe_conflict",
                );
            }
            work.add_implication(a, true, b, false);
            let canon = if a < b { (a, b) } else { (b, a) };
            if export.existing.insert((canon.0, true, canon.1, true)) {
                export.newly_found.push(canon);
            }
            verified_pairs.push((a, b));
        } else {
            non_conflicts += 1;
            if non_conflicts >= deficit {
                break;
            }
        }
    }

    verified_pairs.len() == matching.len().saturating_sub(non_conflicts)
        && non_conflicts < deficit
        && verify_conflict_sum_certificate(st, da, db, &verified_pairs)
}

fn extract_demand_rows(st: &PresolveState<'_>, budget: Budget) -> Option<Vec<DemandRow>> {
    let n = st.num_vars();
    let mut out = Vec::new();
    let (mut seen, mut stamp, mut work) = (Vec::new(), 0u32, 0usize);

    for i in 0..st.active_rows.len() {
        if i.is_multiple_of(4096) && budget.is_time_exceeded() {
            return None;
        }
        let len = st.row_cols[i].len();
        if !st.active_rows[i] || !(3..=MAX_DEMAND_ROW_LEN).contains(&len) {
            continue;
        }
        let (lhs, rhs) = (st.row_lhs[i], st.row_rhs[i]);
        let try_ge = lhs.is_finite() && lhs >= 2.0 - 1e-6;
        let try_le = rhs.is_finite() && rhs <= -2.0 + 1e-6;
        if !try_ge && !try_le {
            continue;
        }
        if seen.is_empty() {
            seen.resize(n, 0);
        }
        let st_id = next_stamp(&mut stamp, &mut seen);
        let dup = st.row_cols[i].iter().any(|&c| {
            let hit = seen[c] == st_id;
            seen[c] = st_id;
            hit
        });
        if dup {
            continue;
        }
        work += len;
        if try_ge && let Some(dr) = extract_demand_side(st, i, false, lhs) {
            out.push(dr);
        }
        if try_le && let Some(dr) = extract_demand_side(st, i, true, -rhs) {
            out.push(dr);
        }
    }
    crate::work::add(work.max(1) as u64);
    Some(out)
}

fn extract_demand_side(
    st: &PresolveState<'_>,
    row: usize,
    negated: bool,
    raw_bound: f64,
) -> Option<DemandRow> {
    if !raw_bound.is_finite() || raw_bound > 1e12 {
        return None;
    }
    let sign = if negated { -1.0 } else { 1.0 };
    let mut cols = Vec::new();
    let mut other_hi_up = 0.0_f64;
    let mut exact = ExactExpansion::new();
    exact.add(raw_bound);
    let mut exact_ok = true;

    for (&c, &a_raw) in st.row_cols[row].iter().zip(&st.row_vals[row]) {
        if a_raw == 0.0 {
            continue;
        }
        if st.substituted[c] || !a_raw.is_finite() {
            return None;
        }
        let a = sign * a_raw;
        if is_unfixed_bin01(st, c) && (a - 1.0).abs() <= EXACT_TOL {
            cols.push(c);
            continue;
        }
        let hi = -term_bound_down(-a, st.lb[c], st.ub[c])?;
        other_hi_up = add_directed(other_hi_up, hi, true);
        if !hi.is_finite() || !other_hi_up.is_finite() {
            return None;
        }
        let b_used = if a > 0.0 { st.ub[c] } else { st.lb[c] };
        if b_used.is_finite() {
            exact.add_prod(-a, b_used);
        } else {
            exact_ok = false;
        }
    }

    if cols.len() < 3 {
        return None;
    }
    let rem_lo = add_directed(raw_bound, -other_hi_up, false);
    if !rem_lo.is_finite() || rem_lo < 2.0 - 1e-9 {
        return None;
    }
    let mut d = rem_lo.floor() as i64;
    if rem_lo - (d as f64) > 1e-5 {
        d += 1;
    } else if exact_ok
        && let Some(approx) = exact.approx_f64()
        && (approx - ((d + 1) as f64)).abs() <= 1e-9
    {
        exact.add(-((d + 1) as f64));
        if exact.exact_sign().is_some_and(|s| s >= 0) {
            d += 1;
        }
    }
    if d < 2 || (d as usize) >= cols.len() {
        return None;
    }
    cols.sort_unstable();
    Some(DemandRow {
        row,
        negated,
        demand: d as u64,
        cols,
    })
}

fn build_coupled_demand_pairs(
    st: &PresolveState<'_>,
    demands: &[DemandRow],
    budget: Budget,
) -> (Vec<Vec<usize>>, Vec<CandRowPair>) {
    let n = st.num_vars();
    let mut var_to_drows: Vec<Vec<u16>> = vec![Vec::new(); n];
    for (di, dr) in demands.iter().enumerate() {
        let Ok(di_u16) = u16::try_from(di) else {
            break;
        };
        for &c in &dr.cols {
            if var_to_drows[c].len() < 16 {
                var_to_drows[c].push(di_u16);
            }
        }
    }

    let mut col_couple_rows: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut pair_stats: BTreeMap<(u16, u16), (usize, usize)> = BTreeMap::new();
    let (mut row_dvars, mut row_drows) = (Vec::new(), Vec::new());

    for i in 0..st.active_rows.len() {
        if i.is_multiple_of(8192) && budget.is_time_exceeded() {
            break;
        }
        let rlen = st.row_cols[i].len();
        if !st.active_rows[i] || !(2..=MAX_COUPLE_ROW_LEN).contains(&rlen) {
            continue;
        }
        row_dvars.clear();
        for (&c, &a) in st.row_cols[i].iter().zip(&st.row_vals[i]) {
            if a != 0.0 && !var_to_drows[c].is_empty() {
                row_dvars.push(c);
                if row_dvars.len() > MAX_COUPLE_DEMAND_VARS_PER_ROW {
                    break;
                }
            }
        }
        if !(2..=MAX_COUPLE_DEMAND_VARS_PER_ROW).contains(&row_dvars.len()) {
            continue;
        }
        row_drows.clear();
        for &c in &row_dvars {
            if col_couple_rows[c].len() < 64 {
                col_couple_rows[c].push(i);
            }
            row_drows.extend_from_slice(&var_to_drows[c]);
        }
        row_drows.sort_unstable();
        row_drows.dedup();
        if !(2..=68).contains(&row_drows.len()) {
            continue;
        }
        for p in 0..row_drows.len() {
            let r1 = row_drows[p];
            for &r2 in &row_drows[(p + 1)..] {
                let (d1, d2) = (&demands[r1 as usize], &demands[r2 as usize]);
                if d1.demand + d2.demand > d1.cols.len().max(d2.cols.len()) as u64 {
                    let e = pair_stats.entry((r1, r2)).or_insert((usize::MAX, 0));
                    e.0 = e.0.min(rlen);
                    e.1 += 1;
                }
            }
        }
    }

    let mut cands: Vec<CandRowPair> = pair_stats
        .into_iter()
        .map(|((r1, r2), (min_shared_len, shared_hits))| {
            let (d1, d2) = (&demands[r1 as usize], &demands[r2 as usize]);
            let max_len = d1.cols.len().max(d2.cols.len()) as u64;
            CandRowPair {
                r1: r1 as usize,
                r2: r2 as usize,
                non_conflict_budget: d1.demand + d2.demand - max_len,
                demand_sum: d1.demand + d2.demand,
                len_sum: d1.cols.len() + d2.cols.len(),
                min_shared_len,
                shared_hits,
            }
        })
        .collect();
    cands.sort_unstable_by(|a, b| {
        a.non_conflict_budget
            .cmp(&b.non_conflict_budget)
            .then_with(|| a.min_shared_len.cmp(&b.min_shared_len))
            .then_with(|| b.shared_hits.cmp(&a.shared_hits))
            .then_with(|| b.demand_sum.cmp(&a.demand_sum))
            .then_with(|| a.len_sum.cmp(&b.len_sum))
            .then_with(|| a.r1.cmp(&b.r1))
            .then_with(|| a.r2.cmp(&b.r2))
    });
    (col_couple_rows, cands)
}

fn build_pair_matching(
    st: &PresolveState<'_>,
    da: &DemandRow,
    db: &DemandRow,
    col_couple_rows: &[Vec<usize>],
    work: &PairedProbeWork,
    in_b: &mut [u32],
    b_stamp: &mut u32,
) -> Vec<(usize, usize)> {
    let mark = next_stamp(b_stamp, in_b);
    for &b in &db.cols {
        in_b[b] = mark;
    }
    let mut edges: Vec<(u8, usize, usize, usize, usize)> = Vec::new();
    let mut counts: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    for &a in &da.cols {
        counts.clear();
        for &r in &col_couple_rows[a] {
            let rlen = st.row_cols[r].len();
            for &c in &st.row_cols[r] {
                if c != a && in_b[c] == mark {
                    let e = counts.entry(c).or_insert((usize::MAX, 0));
                    e.0 = e.0.min(rlen);
                    e.1 += 1;
                }
            }
        }
        for &to_lit in &work.impl_adj[bin_lit(a, true) as usize] {
            if (to_lit & 1) == 0 {
                let b = (to_lit >> 1) as usize;
                if b != a && in_b[b] == mark {
                    counts.entry(b).or_insert((2, 1));
                }
            }
        }
        for (&b, &(min_len, cnt)) in &counts {
            edges.push((
                u8::from(work.already_conflicts_11(a, b)),
                min_len,
                cnt,
                a,
                b,
            ));
        }
    }
    edges.sort_unstable_by(|x, y| {
        y.0.cmp(&x.0)
            .then_with(|| x.1.cmp(&y.1))
            .then_with(|| y.2.cmp(&x.2))
            .then_with(|| x.3.cmp(&y.3))
            .then_with(|| x.4.cmp(&y.4))
    });

    let (mut used_a, mut used_b) = (BTreeSet::new(), BTreeSet::new());
    let mut matching = Vec::with_capacity(da.cols.len().min(db.cols.len()));
    for &(_, _, _, a, b) in &edges {
        if used_a.insert(a) && used_b.insert(b) {
            matching.push((a, b));
        }
    }
    matching
}

fn verify_conflict_sum_certificate(
    st: &PresolveState<'_>,
    da: &DemandRow,
    db: &DemandRow,
    verified_pairs: &[(usize, usize)],
) -> bool {
    let raw_a = if da.negated {
        -st.row_rhs[da.row]
    } else {
        st.row_lhs[da.row]
    };
    let raw_b = if db.negated {
        -st.row_rhs[db.row]
    } else {
        st.row_lhs[db.row]
    };
    let (Some(va), Some(vb)) = (
        extract_demand_side(st, da.row, da.negated, raw_a),
        extract_demand_side(st, db.row, db.negated, raw_b),
    ) else {
        return false;
    };
    if va.demand != da.demand || vb.demand != db.demand || va.cols != da.cols || vb.cols != db.cols
    {
        return false;
    }
    let (mut used_a, mut used_b) = (BTreeSet::new(), BTreeSet::new());
    let valid_pairs = verified_pairs.iter().all(|&(a, b)| {
        a != b
            && va.cols.binary_search(&a).is_ok()
            && vb.cols.binary_search(&b).is_ok()
            && used_a.insert(a)
            && used_b.insert(b)
    });
    valid_pairs
        && i128::from(va.demand) + i128::from(vb.demand)
            > (va.cols.len() as i128) + (vb.cols.len() as i128) - (verified_pairs.len() as i128)
}
