//! Paired binary probing for coupled demand-row conflict extraction and contradiction certificates.

use crate::arith::{add_directed, term_bound_down};
use crate::budget::Budget;
use crate::index::ColIdx;
use crate::presolve::MAX_PROBING_CONFLICTS;
use crate::presolve::cliques::is_unfixed_bin01;
use crate::presolve::locks::ExactExpansion;
use crate::presolve::probe_engine::{
    MAX_ROW_COEFF_MAG, ProbeEngine, ProbeMode, StampBuf, all_conflicts, restore_undo,
};
use crate::presolve::state::{PassResult, PresolveState, bin_lit};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

const EXACT_TOL: f64 = 1e-12;
const MAX_DEMAND_ROW_LEN: usize = 1_024;
const MAX_DEMAND_ROWS: usize = 512;
const MAX_COUPLE_ROW_LEN: usize = 128;
const MAX_COUPLE_DEMAND_VARS_PER_ROW: usize = 128;
const MAX_CAND_ROW_PAIRS: usize = 64;
const MAX_EMPTY_CAND_STREAK: usize = 16;

const MAX_PAIR_POPS: usize = 400;
const MAX_PAIR_NZ: usize = 25_000;
const MAX_TOTAL_PAIR_POPS: usize = 60_000;
const MAX_TOTAL_PAIR_NZ: usize = 1_200_000;
const MAX_TOTAL_PAIRS_PROBED: usize = 512;

#[derive(Debug, Clone)]
struct DemandRow {
    row: usize,
    negated: bool,
    demand: u64,
    cols: Vec<usize>,
}

struct PairedContext<'a> {
    engine: &'a mut ProbeEngine,
    undo: Vec<(usize, f64, f64)>,
    probed: usize,
    existing: BTreeSet<(usize, bool, usize, bool)>,
    newly_found: Vec<(usize, usize)>,
}

impl PairedContext<'_> {
    #[inline]
    fn budget_exhausted(&self) -> bool {
        self.engine.totals.pops >= MAX_TOTAL_PAIR_POPS
            || self.engine.totals.nz >= MAX_TOTAL_PAIR_NZ
            || self.probed >= MAX_TOTAL_PAIRS_PROBED
    }

    fn probe_pair_both_one(&mut self, st: &mut PresolveState<'_>, a: usize, b: usize) -> bool {
        let limits = (
            MAX_TOTAL_PAIR_POPS
                .saturating_sub(self.engine.totals.pops)
                .min(MAX_PAIR_POPS),
            MAX_TOTAL_PAIR_NZ
                .saturating_sub(self.engine.totals.nz)
                .min(MAX_PAIR_NZ),
            false,
        );
        let (feas, _, _) =
            self.engine
                .propagate_seeds(st, &[(a, true), (b, true)], &mut self.undo, limits);
        restore_undo(&self.undo, &mut st.lb, &mut st.ub);
        !feas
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
    if demands.len() > MAX_DEMAND_ROWS {
        demands.sort_unstable_by(|a, b| {
            (u128::from(b.demand) * a.cols.len() as u128)
                .cmp(&(u128::from(a.demand) * b.cols.len() as u128))
                .then_with(|| a.cols.len().cmp(&b.cols.len()))
                .then_with(|| a.row.cmp(&b.row))
        });
        demands.truncate(MAX_DEMAND_ROWS);
    }
    let has_deficit = (0..demands.len()).any(|i| {
        demands[(i + 1)..].iter().any(|dj| {
            demands[i].demand + dj.demand > demands[i].cols.len().max(dj.cols.len()) as u64
        })
    });
    if !has_deficit {
        return PassResult::Unchanged;
    }

    let (col_couple_rows, cand_pairs) = build_coupled_demand_pairs(st, &demands, budget);
    if cand_pairs.is_empty() || budget.is_time_exceeded() {
        return PassResult::Unchanged;
    }
    let Some(mut engine) = ProbeEngine::build(st, budget, ProbeMode::SafePaired) else {
        return PassResult::Unchanged;
    };

    let existing = all_conflicts(st)
        .map(|(c0, v0, c1, v1)| {
            if c0 < c1 {
                (c0, v0, c1, v1)
            } else {
                (c1, v1, c0, v0)
            }
        })
        .collect();
    let mut ctx = PairedContext {
        engine: &mut engine,
        undo: Vec::new(),
        probed: 0,
        existing,
        newly_found: Vec::new(),
    };
    let (mut in_b, mut empty_streak) = (StampBuf::new(n), 0usize);

    for &(r1, r2) in cand_pairs.iter().take(MAX_CAND_ROW_PAIRS) {
        if ctx.budget_exhausted()
            || empty_streak >= MAX_EMPTY_CAND_STREAK
            || budget.is_time_exceeded()
        {
            break;
        }
        let (da, db) = (&demands[r1], &demands[r2]);
        let matching = build_pair_matching(st, da, db, &col_couple_rows, ctx.engine, &mut in_b);
        let before = ctx.newly_found.len();
        if evaluate_demand_pair(st, (da, db), &matching, &mut ctx, budget) {
            return PassResult::Infeasible;
        }
        empty_streak = usize::from(ctx.newly_found.len() == before) * (empty_streak + 1);
    }

    let avail = MAX_PROBING_CONFLICTS.saturating_sub(st.orig_conflicts.len());
    let before = st.orig_conflicts.len();
    st.orig_conflicts.extend(
        ctx.newly_found
            .into_iter()
            .take(avail)
            .map(|(c0, c1)| (c0, true, c1, true)),
    );
    PassResult::from_bool(st.orig_conflicts.len() > before)
}

fn evaluate_demand_pair(
    st: &mut PresolveState<'_>,
    pair: (&DemandRow, &DemandRow),
    matching: &[(usize, usize)],
    ctx: &mut PairedContext<'_>,
    budget: Budget,
) -> bool {
    let (da, db) = pair;
    let max_sum_if_all_conflict = (da.cols.len() + db.cols.len()).saturating_sub(matching.len());
    let demand_sum = (da.demand as usize).saturating_add(db.demand as usize);
    if demand_sum <= max_sum_if_all_conflict {
        return false;
    }
    let deficit = demand_sum - max_sum_if_all_conflict;
    let (mut verified_pairs, mut non_conflicts) = (Vec::new(), 0usize);

    for &(a, b) in matching {
        if ctx.budget_exhausted() || budget.is_time_exceeded() {
            break;
        }
        let conflicts = is_unfixed_bin01(st, a)
            && is_unfixed_bin01(st, b)
            && (ctx.engine.already_conflicts_11(a, b) || {
                ctx.probed += 1;
                ctx.probe_pair_both_one(st, a, b)
            });
        if conflicts {
            if let Some(dbg) = st.debug_sol.as_ref() {
                dbg.check_le_cut(
                    &[ColIdx(a as u32), ColIdx(b as u32)],
                    &[1.0, 1.0],
                    1.0,
                    "presolve_paired_probe_conflict",
                );
            }
            ctx.engine.add_lit_implication(
                crate::conflict_graph::BinLit::from_val(a, true),
                crate::conflict_graph::BinLit::from_val(b, false),
            );
            let canon = (a.min(b), a.max(b));
            if ctx.existing.insert((canon.0, true, canon.1, true)) {
                ctx.newly_found.push(canon);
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
    let (n, mut out, mut seen, mut work) = (st.num_vars(), Vec::new(), StampBuf::default(), 0usize);
    for i in 0..st.active_rows.len() {
        if i.is_multiple_of(4096) && budget.is_time_exceeded() {
            return None;
        }
        let len = st.row_cols[i].len();
        let (lhs, rhs) = (st.row_lhs[i], st.row_rhs[i]);
        let sides = [
            (false, lhs, lhs.is_finite() && lhs >= 2.0 - 1e-6),
            (true, -rhs, rhs.is_finite() && rhs <= -2.0 + 1e-6),
        ];
        if !st.active_rows[i]
            || !(3..=MAX_DEMAND_ROW_LEN).contains(&len)
            || (!sides[0].2 && !sides[1].2)
        {
            continue;
        }
        if seen.marks.is_empty() {
            seen = StampBuf::new(n);
        }
        let st_id = seen.next();
        if st.row_cols[i]
            .iter()
            .any(|&c| std::mem::replace(&mut seen.marks[c], st_id) == st_id)
        {
            continue;
        }
        work += len;
        out.extend(
            sides
                .into_iter()
                .filter(|s| s.2)
                .filter_map(|(neg, bnd, _)| extract_demand_side(st, i, neg, bnd)),
        );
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
    if !raw_bound.is_finite() || raw_bound > MAX_ROW_COEFF_MAG {
        return None;
    }
    let sign = if negated { -1.0 } else { 1.0 };
    let (mut cols, mut other_hi_up, mut exact, mut exact_ok) =
        (Vec::new(), 0.0_f64, ExactExpansion::new(), true);
    exact.add(raw_bound);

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

    let rem_lo = add_directed(raw_bound, -other_hi_up, false);
    if cols.len() < 3 || !rem_lo.is_finite() || rem_lo < 2.0 - 1e-9 {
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
        d += i64::from(exact.exact_sign().is_some_and(|s| s >= 0));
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
) -> (Vec<Vec<usize>>, Vec<(usize, usize)>) {
    let n = st.num_vars();
    let mut var_to_drows: Vec<Vec<u16>> = vec![Vec::new(); n];
    for (di, dr) in demands.iter().enumerate().take(usize::from(u16::MAX)) {
        for &c in &dr.cols {
            if var_to_drows[c].len() < 16 {
                var_to_drows[c].push(di as u16);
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
        row_dvars.extend(
            st.row_cols[i]
                .iter()
                .zip(&st.row_vals[i])
                .filter(|&(&c, &a)| a != 0.0 && !var_to_drows[c].is_empty())
                .map(|(&c, _)| c)
                .take(MAX_COUPLE_DEMAND_VARS_PER_ROW + 1),
        );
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
        for (p, &r1) in row_drows.iter().enumerate() {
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

    let mut ranked: Vec<_> = pair_stats
        .into_iter()
        .map(|((r1, r2), (min_len, hits))| {
            let (d1, d2) = (&demands[r1 as usize], &demands[r2 as usize]);
            let dsum = d1.demand + d2.demand;
            (
                dsum - d1.cols.len().max(d2.cols.len()) as u64,
                min_len,
                Reverse(hits),
                Reverse(dsum),
                d1.cols.len() + d2.cols.len(),
                r1 as usize,
                r2 as usize,
            )
        })
        .collect();
    ranked.sort_unstable();
    (
        col_couple_rows,
        ranked.into_iter().map(|t| (t.5, t.6)).collect(),
    )
}

fn build_pair_matching(
    st: &PresolveState<'_>,
    da: &DemandRow,
    db: &DemandRow,
    col_couple_rows: &[Vec<usize>],
    engine: &ProbeEngine,
    in_b: &mut StampBuf,
) -> Vec<(usize, usize)> {
    let mark = in_b.next();
    for &b in &db.cols {
        in_b.marks[b] = mark;
    }
    let mut edges = Vec::new();
    let mut counts: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    for &a in &da.cols {
        counts.clear();
        for &r in &col_couple_rows[a] {
            let rlen = st.row_cols[r].len();
            for &c in st.row_cols[r]
                .iter()
                .filter(|&&c| c != a && in_b.marks[c] == mark)
            {
                let e = counts.entry(c).or_insert((usize::MAX, 0));
                e.0 = e.0.min(rlen);
                e.1 += 1;
            }
        }
        for b in engine.impl_adj[bin_lit(a, true) as usize]
            .iter()
            .filter_map(|&l| ((l & 1) == 0).then_some((l >> 1) as usize))
            .filter(|&b| b != a && in_b.marks[b] == mark)
        {
            counts.entry(b).or_insert((2, 1));
        }
        edges.extend(counts.iter().map(|(&b, &(min_len, cnt))| {
            (
                Reverse(u8::from(engine.already_conflicts_11(a, b))),
                min_len,
                Reverse(cnt),
                a,
                b,
            )
        }));
    }
    edges.sort_unstable();
    let (mut used_a, mut used_b) = (BTreeSet::new(), BTreeSet::new());
    edges
        .into_iter()
        .filter_map(|(_, _, _, a, b)| (used_a.insert(a) && used_b.insert(b)).then_some((a, b)))
        .collect()
}

fn verify_conflict_sum_certificate(
    st: &PresolveState<'_>,
    da: &DemandRow,
    db: &DemandRow,
    verified_pairs: &[(usize, usize)],
) -> bool {
    let raw = |d: &DemandRow| {
        if d.negated {
            -st.row_rhs[d.row]
        } else {
            st.row_lhs[d.row]
        }
    };
    let (Some(va), Some(vb)) = (
        extract_demand_side(st, da.row, da.negated, raw(da)),
        extract_demand_side(st, db.row, db.negated, raw(db)),
    ) else {
        return false;
    };
    let (mut used_a, mut used_b) = (BTreeSet::new(), BTreeSet::new());
    va.demand == da.demand
        && vb.demand == db.demand
        && va.cols == da.cols
        && vb.cols == db.cols
        && verified_pairs.iter().all(|&(a, b)| {
            a != b
                && va.cols.binary_search(&a).is_ok()
                && vb.cols.binary_search(&b).is_ok()
                && used_a.insert(a)
                && used_b.insert(b)
        })
        && i128::from(va.demand) + i128::from(vb.demand)
            > (va.cols.len() as i128) + (vb.cols.len() as i128) - (verified_pairs.len() as i128)
}
