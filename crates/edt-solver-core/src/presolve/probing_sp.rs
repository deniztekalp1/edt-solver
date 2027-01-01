//! Set-partitioning & small-cover disjunctive binary probing powered by the shared `ProbeEngine`.

use crate::budget::Budget;
use crate::conflict_graph::BinLit;
#[cfg(test)]
use crate::index::ColIdx;
use crate::presolve::probe_engine::{
    MAX_PROBE_ROW_LEN, MAX_ROW_COEFF_MAG, ProbeEngine, ProbeMode, apply_var_bound,
    check_var_paranoia, extract_sp_eq_lits, is_unfixed_bin01_int, merge_row_terms, restore_undo,
};
use crate::presolve::state::{PassResult, PresolveState};
use crate::presolve::{BOUND_TOL, FEAS_TOL};
use crate::problem::VarType;

const MAX_IMPLICIT_CLIQUE_LEN: usize = 4_096;
const MAX_CARD_ROW_LEN: usize = 512;
const MAX_PROBE_SP_LEN: usize = 64;
const MAX_PROBE_COVER_LEN: usize = 16;
const MAX_COVER_CLAUSES: usize = 4_096;
const MAX_LONG_CLIQUES: usize = 16_384;
const MAX_LONG_ENTRIES: usize = 1_000_000;
const MAX_BUILD_WORK: usize = 4_000_000;

const BASE_SP_WORK: usize = 15_000_000;
const BASE_COVER_WORK: usize = 2_000_000;
const WORK_BONUS_PER_FIXING: usize = 100_000;
const MAX_SP_WORK: usize = 250_000_000;
const MAX_BRANCH_POPS: usize = 1_600;
const MAX_BRANCH_NZ: usize = 120_000;
const MAX_SP_ROUNDS: usize = 24;
const MAX_EMPTY_STREAK: [usize; 2] = [16, 8];

type DisjClause = (Vec<BinLit>, bool);
type LongHit = (u32, BinLit);
type LongCommon = (u32, Vec<BinLit>);

struct LongCliques {
    cliques: Vec<Vec<BinLit>>,
    lit_to_clique: Vec<Vec<u32>>,
    total_entries: usize,
}

impl LongCliques {
    fn new(num_vars: usize) -> Self {
        Self {
            cliques: Vec::new(),
            lit_to_clique: vec![Vec::new(); num_vars.saturating_mul(2)],
            total_entries: 0,
        }
    }

    fn push(&mut self, lits: Vec<BinLit>) {
        if let Ok(cid) = u32::try_from(self.cliques.len())
            && self.cliques.len() < MAX_LONG_CLIQUES
            && self.total_entries + lits.len() <= MAX_LONG_ENTRIES
        {
            for &l in &lits {
                self.lit_to_clique[l.index()].push(cid);
            }
            self.total_entries += lits.len();
            self.cliques.push(lits);
        }
    }

    fn collect_hits(
        &self,
        st: &PresolveState<'_>,
        undo: &[(usize, f64, f64)],
        hits: &mut Vec<LongHit>,
    ) -> bool {
        hits.clear();
        undo.iter()
            .filter_map(|&(col, ol, ou)| undo_fixed_bin_lit(st, col, ol, ou))
            .all(|lit| {
                self.lit_to_clique[lit.index()].iter().all(|&cid| {
                    if let Some(&(_, prev)) = hits.iter().find(|&&(c, _)| c == cid) {
                        prev == lit
                    } else {
                        hits.push((cid, lit));
                        true
                    }
                })
            })
    }

    fn is_forced(&self, lit: BinLit, hits: &[LongHit]) -> bool {
        let neg = lit.negated();
        self.lit_to_clique[neg.index()]
            .iter()
            .any(|&cid| hits.iter().any(|&(c, act)| c == cid && act != neg))
    }
}

struct SpDriver {
    engine: ProbeEngine,
    disj_clauses: Vec<DisjClause>,
    long: LongCliques,
    undo: Vec<(usize, f64, f64)>,
    long_hits: Vec<LongHit>,
    probe_work: usize,
}

#[inline]
const fn max_disj_len(is_sp: bool) -> usize {
    if is_sp {
        MAX_PROBE_SP_LEN
    } else {
        MAX_PROBE_COVER_LEN
    }
}

#[inline]
fn remaining_budget_work(budget: Budget) -> usize {
    let cur = crate::work::current();
    let rem = crate::work::stop_at().saturating_sub(cur);
    let rem = budget
        .work_limit()
        .map_or(rem, |lim| rem.min(lim.saturating_sub(cur)));
    usize::try_from(rem).unwrap_or(usize::MAX)
}

#[inline]
fn lit_state_st(st: &PresolveState<'_>, lit: BinLit) -> i8 {
    let col = lit.col();
    let sign = 1 - 2 * i8::from(lit.is_neg());
    (i8::from(st.lb[col] >= 1.0 - BOUND_TOL) - i8::from(st.ub[col] <= BOUND_TOL)) * sign
}

#[inline]
fn undo_fixed_bin_lit(st: &PresolveState<'_>, col: usize, ol: f64, ou: f64) -> Option<BinLit> {
    if !matches!(st.var_types[col], VarType::Binary | VarType::Integer)
        || ol.abs() > BOUND_TOL
        || (ou - 1.0).abs() > BOUND_TOL
    {
        return None;
    }
    (st.ub[col] <= BOUND_TOL)
        .then_some(BinLit::neg(col))
        .or_else(|| (st.lb[col] >= 1.0 - BOUND_TOL).then_some(BinLit::pos(col)))
}

fn scan_disj_and_long_cliques(
    st: &PresolveState<'_>,
    budget: Budget,
) -> Option<(Vec<DisjClause>, LongCliques)> {
    if budget.is_stopped() {
        return None;
    }
    let build_cap = MAX_BUILD_WORK.min(remaining_budget_work(budget));
    let (mut build_work, mut cover_count) = (0usize, 0usize);
    let (mut disj_clauses, mut long) = (Vec::new(), LongCliques::new(st.num_vars()));
    let (mut row_buf, mut bin_buf) = (Vec::new(), Vec::new());

    for i in 0..st.active_rows.len() {
        if (i.is_multiple_of(8_192) && budget.is_stopped()) || build_work >= build_cap {
            break;
        }
        if !st.active_rows[i] {
            continue;
        }
        let rlen = st.row_cols[i].len();
        build_work = build_work.saturating_add(rlen + 1);
        crate::work::add((rlen + 1) as u64);
        if build_work >= build_cap || budget.is_stopped() {
            break;
        }
        if !(2..=MAX_IMPLICIT_CLIQUE_LEN).contains(&rlen) {
            continue;
        }
        let is_eq = st.is_eq_row(i, 1e-11);
        if is_eq
            && rlen <= MAX_CARD_ROW_LEN
            && let Some(lits) = extract_sp_eq_lits(st, i, &mut row_buf, &mut bin_buf)
        {
            if lits.len() <= MAX_PROBE_SP_LEN {
                disj_clauses.push((lits, true));
            }
            continue;
        }
        let (rhs, lhs) = (st.row_rhs[i], st.row_lhs[i]);
        let need_cover = !is_eq && cover_count < MAX_COVER_CLAUSES && rlen <= MAX_CARD_ROW_LEN;
        let need_long = rlen > MAX_PROBE_ROW_LEN;
        if (!need_cover && !need_long)
            || (!rhs.is_finite() && !lhs.is_finite())
            || !merge_row_terms(st, i, &mut row_buf)
        {
            continue;
        }
        for (sign, bound) in [(1.0, rhs), (-1.0, lhs)] {
            let Some((lits, cap)) = bound
                .is_finite()
                .then(|| relax_row_to_bins(st, &row_buf, sign, &mut bin_buf))
                .flatten()
                .and_then(|(s, sc)| extract_unit_card_le(&bin_buf, sign, sign * (bound - s), sc))
            else {
                continue;
            };
            if need_long && cap == 1 && lits.len() > MAX_PROBE_ROW_LEN {
                long.push(lits);
            } else if need_cover
                && cover_count < MAX_COVER_CLAUSES
                && (2..=MAX_PROBE_COVER_LEN).contains(&lits.len())
                && cap as usize == lits.len() - 1
            {
                disj_clauses.push((lits.into_iter().map(BinLit::negated).collect(), false));
                cover_count += 1;
            }
        }
    }
    if disj_clauses.is_empty() || budget.is_stopped() {
        if build_work == 0 {
            crate::work::add(1);
        }
        return None;
    }
    Some((disj_clauses, long))
}

impl SpDriver {
    fn probe_branch_and_intersect(
        &mut self,
        st: &mut PresolveState<'_>,
        seed_lit: BinLit,
        work_cap: usize,
        common_lits: &mut Option<Vec<BinLit>>,
        common_long: &mut Option<Vec<LongCommon>>,
    ) -> bool {
        let rem = work_cap.saturating_sub(self.probe_work);
        let prev = self.engine.totals.pops + self.engine.totals.nz;
        let (mut feasible, _, _) = self.engine.propagate_seeds(
            st,
            &[(seed_lit.col(), seed_lit.val())],
            &mut self.undo,
            (rem.min(MAX_BRANCH_POPS), rem.min(MAX_BRANCH_NZ), false),
        );
        let delta = (self.engine.totals.pops + self.engine.totals.nz).saturating_sub(prev);
        self.probe_work = self.probe_work.saturating_add(delta.max(1));

        self.long_hits.clear();
        if feasible && !self.long.cliques.is_empty() {
            feasible = self.long.collect_hits(st, &self.undo, &mut self.long_hits);
            self.probe_work = self.probe_work.saturating_add(self.undo.len());
            crate::work::add(self.undo.len() as u64);
        }
        if feasible {
            if let Some(cur) = common_lits.as_mut() {
                cur.retain(|&u| {
                    lit_state_st(st, u) == 1 || self.long.is_forced(u, &self.long_hits)
                });
            } else {
                *common_lits = Some(
                    self.undo
                        .iter()
                        .filter_map(|&(c, ol, ou)| undo_fixed_bin_lit(st, c, ol, ou))
                        .collect(),
                );
            }
            intersect_long_cliques(&self.long_hits, common_long);
        }
        restore_undo(&self.undo, &mut st.lb, &mut st.ub);
        feasible
    }

    fn commit_and_apply(&mut self, st: &mut PresolveState<'_>, lits: &[BinLit]) -> DisjOutcome {
        let mut seeds = Vec::with_capacity(lits.len());
        for &lit in lits {
            let col = lit.col();
            if col < st.num_vars() && !st.substituted[col] {
                match lit_state_st(st, lit) {
                    -1 => return DisjOutcome::Infeasible,
                    0 => seeds.push((col, lit.val())),
                    _ => {}
                }
            }
        }
        if seeds.is_empty() {
            return DisjOutcome::Empty;
        }
        let (feas, _, _) = self.engine.propagate_seeds(
            st,
            &seeds,
            &mut self.undo,
            (MAX_BRANCH_POPS, MAX_BRANCH_NZ, false),
        );
        if !feas {
            restore_undo(&self.undo, &mut st.lb, &mut st.ub);
            return DisjOutcome::Infeasible;
        }

        let mut fixed = 0usize;
        for idx in 0..self.undo.len() {
            let (col, ol, ou) = self.undo[idx];
            if (st.lb[col] - ol).abs() <= BOUND_TOL && (st.ub[col] - ou).abs() <= BOUND_TOL {
                continue;
            }
            check_var_paranoia(st, col, st.lb[col], st.ub[col], "presolve_sp_probe");
            st.stats.bounds_tightened += 1;
            let Some(lit) = undo_fixed_bin_lit(st, col, ol, ou) else {
                continue;
            };
            st.stats.probing_fixings += 1;
            fixed += 1;
            for &cid in &self.long.lit_to_clique[lit.index()] {
                for &w in &self.long.cliques[cid as usize] {
                    if w == lit {
                        continue;
                    }
                    match lit_state_st(st, w) {
                        1 => return DisjOutcome::Infeasible,
                        0 => {
                            let c = w.col();
                            let (nl, nu) = if w.is_neg() {
                                (st.lb[c].max(1.0), st.ub[c])
                            } else {
                                (st.lb[c], st.ub[c].min(0.0))
                            };
                            apply_var_bound(st, c, nl, nu, "presolve_sp_probe");
                            st.stats.probing_fixings += 1;
                            fixed += 1;
                        }
                        _ => {}
                    }
                }
            }
        }
        DisjOutcome::Fixed(fixed)
    }
}

fn intersect_long_cliques(hits: &[LongHit], common_long: &mut Option<Vec<LongCommon>>) {
    if let Some(cur) = common_long.as_mut() {
        cur.retain_mut(|(cid, acts)| {
            hits.iter()
                .find(|&&(c, _)| c == *cid)
                .is_some_and(|&(_, l)| {
                    if !acts.contains(&l) {
                        acts.push(l);
                    }
                    true
                })
        });
    } else {
        let mut init: Vec<LongCommon> = Vec::with_capacity(hits.len());
        for &(cid, lit) in hits {
            if !init.iter().any(|(c, _)| *c == cid) {
                init.push((cid, vec![lit]));
            }
        }
        *common_long = Some(init);
    }
}

pub(super) fn run_set_partitioning_probing(
    st: &mut PresolveState<'_>,
    budget: Budget,
) -> PassResult {
    if st.num_vars() < 2 || st.active_rows.is_empty() {
        return PassResult::Unchanged;
    }
    let Some((disj_clauses, long)) = scan_disj_and_long_cliques(st, budget) else {
        return PassResult::Unchanged;
    };
    let Some(engine) = ProbeEngine::build(st, budget, ProbeMode::Standard) else {
        return PassResult::Unchanged;
    };
    let mut drv = SpDriver {
        engine,
        disj_clauses,
        long,
        undo: Vec::with_capacity(256),
        long_hits: Vec::new(),
        probe_work: 0,
    };

    let (mut total_fixed, mut order) = (0usize, Vec::with_capacity(drv.disj_clauses.len()));
    let (mut cands, mut failed, mut to_commit) =
        (Vec::with_capacity(MAX_PROBE_SP_LEN), Vec::new(), Vec::new());

    for _ in 0..MAX_SP_ROUNDS {
        let sp_limit = work_limit(total_fixed)
            .min(drv.probe_work.saturating_add(remaining_budget_work(budget)));
        if drv.probe_work >= sp_limit || budget.is_stopped() {
            break;
        }
        collect_active_disjunctions(st, &drv.disj_clauses, &mut order);
        let (mut round_fixed, mut empty_streak) = (0usize, [0usize; 2]);
        let cover_limit = drv.probe_work.saturating_add(BASE_COVER_WORK).min(sp_limit);

        for &(tier, _, disj_idx) in &order {
            let t = tier as usize;
            if t != 0 && round_fixed > 0 {
                break;
            }
            let limit = (if t == 0 {
                work_limit(total_fixed)
            } else {
                cover_limit
            })
            .min(drv.probe_work.saturating_add(remaining_budget_work(budget)));
            if drv.probe_work >= limit || budget.is_stopped() {
                if t == 0 || budget.is_stopped() {
                    break;
                }
                continue;
            }
            if empty_streak[t] >= MAX_EMPTY_STREAK[t] {
                continue;
            }
            match probe_one_disjunction(
                st,
                &mut drv,
                disj_idx,
                limit,
                budget,
                (&mut cands, &mut failed, &mut to_commit),
            ) {
                DisjOutcome::Infeasible => return PassResult::Infeasible,
                DisjOutcome::Fixed(cnt) => {
                    round_fixed += cnt;
                    total_fixed += cnt;
                    empty_streak[t] = 0;
                }
                DisjOutcome::Empty => empty_streak[t] += 1,
                DisjOutcome::Skipped => {}
            }
        }
        if round_fixed == 0 {
            break;
        }
    }
    PassResult::from_bool(total_fixed > 0)
}

#[inline]
fn work_limit(total_fixed: usize) -> usize {
    BASE_SP_WORK
        .saturating_add(total_fixed.saturating_mul(WORK_BONUS_PER_FIXING))
        .min(MAX_SP_WORK)
}

fn collect_active_disjunctions(
    st: &PresolveState<'_>,
    clauses: &[DisjClause],
    order: &mut Vec<(u8, usize, usize)>,
) {
    order.clear();
    for (idx, (lits, is_sp)) in clauses.iter().enumerate() {
        let mut unfixed = 0usize;
        let satisfied = lits.iter().any(|&l| {
            let s = lit_state_st(st, l);
            unfixed += usize::from(s == 0);
            s == 1
        });
        if !satisfied && (1..=max_disj_len(*is_sp)).contains(&unfixed) {
            order.push((u8::from(!*is_sp), unfixed, idx));
        }
    }
    order.sort_unstable();
}

enum DisjOutcome {
    Infeasible,
    Fixed(usize),
    Empty,
    Skipped,
}

fn probe_one_disjunction(
    st: &mut PresolveState<'_>,
    drv: &mut SpDriver,
    disj_idx: usize,
    cur_work_limit: usize,
    budget: Budget,
    scratch: (&mut Vec<BinLit>, &mut Vec<BinLit>, &mut Vec<BinLit>),
) -> DisjOutcome {
    let (cands, failed, to_commit) = scratch;
    cands.clear();
    let is_sp = drv.disj_clauses[disj_idx].1;
    for &l in &drv.disj_clauses[disj_idx].0 {
        match lit_state_st(st, l) {
            1 => return DisjOutcome::Skipped,
            0 => cands.push(l),
            _ => {}
        }
    }
    if cands.is_empty() {
        return DisjOutcome::Infeasible;
    }
    if cands.len() == 1 {
        return drv.commit_and_apply(st, &[cands[0]]);
    }
    if cands.len() > max_disj_len(is_sp) {
        return DisjOutcome::Skipped;
    }

    failed.clear();
    let (mut common_lits, mut common_long, mut aborted) = (None, None, false);
    let clq_work_cap = drv
        .probe_work
        .saturating_add(16_000_000)
        .min(cur_work_limit);

    for &lit in cands.iter() {
        let eff_cap =
            clq_work_cap.min(drv.probe_work.saturating_add(remaining_budget_work(budget)));
        let branch_cap = drv.probe_work.saturating_add(4_000_000).min(eff_cap);
        if drv.probe_work >= branch_cap || budget.is_stopped() {
            aborted = true;
            break;
        }
        let had_common = common_lits.is_some();
        let feas =
            drv.probe_branch_and_intersect(st, lit, branch_cap, &mut common_lits, &mut common_long);
        if !had_common && let Some(ref mut cur) = common_lits {
            cur.retain(|&u| !cands.iter().any(|&c| c.col() == u.col()));
        }
        if !feas {
            failed.push(lit.negated());
        }
        aborted = drv.probe_work >= eff_cap
            || budget.is_stopped()
            || (failed.is_empty()
                && common_lits.as_ref().is_some_and(Vec::is_empty)
                && common_long.as_ref().is_some_and(Vec::is_empty)
                && cands.len() > 16);
        if aborted {
            break;
        }
    }
    if !aborted && common_lits.is_none() {
        return DisjOutcome::Infeasible;
    }

    to_commit.clear();
    to_commit.extend_from_slice(failed);
    if !aborted {
        to_commit.extend(
            common_lits
                .into_iter()
                .flatten()
                .filter(|&u| lit_state_st(st, u) == 0),
        );
        for (cid, acts) in common_long.into_iter().flatten() {
            to_commit.extend(
                drv.long.cliques[cid as usize]
                    .iter()
                    .copied()
                    .filter(|&w| lit_state_st(st, w) == 0 && !acts.contains(&w))
                    .map(BinLit::negated),
            );
        }
    }
    if to_commit.is_empty() {
        DisjOutcome::Empty
    } else {
        drv.commit_and_apply(st, to_commit)
    }
}

fn extract_unit_card_le(
    unfixed: &[(usize, f64)],
    sign: f64,
    raw_rhs: f64,
    fixed_scale: f64,
) -> Option<(Vec<BinLit>, u32)> {
    let (mut rhs, mut sum_w, mut min_w, mut max_w) = (raw_rhs, 0.0_f64, f64::INFINITY, 0.0_f64);
    for &(_, a_raw) in unfixed {
        let a = sign * a_raw;
        let w = a.abs();
        sum_w += w;
        min_w = min_w.min(w);
        max_w = max_w.max(w);
        rhs += (-a).max(0.0);
    }
    let tol = FEAS_TOL * (1.0 + fixed_scale + sum_w + rhs.abs());
    let cap_f = ((rhs + tol) / min_w).floor();
    if !rhs.is_finite()
        || min_w <= 1e-12
        || max_w > MAX_ROW_COEFF_MAG
        || sum_w <= rhs + tol
        || (max_w - min_w) > 1e-8 * max_w
        || !(1.0..unfixed.len() as f64).contains(&cap_f)
    {
        return None;
    }
    let lits = unfixed
        .iter()
        .map(|&(c, a_raw)| BinLit::from_val(c, sign * a_raw > 0.0))
        .collect();
    Some((lits, cap_f as u32))
}

fn relax_row_to_bins(
    st: &PresolveState<'_>,
    row_terms: &[(usize, f64)],
    sign: f64,
    bin_out: &mut Vec<(usize, f64)>,
) -> Option<(f64, f64)> {
    bin_out.clear();
    let (mut shift, mut scale) = (0.0_f64, 0.0_f64);
    for &(c, a) in row_terms {
        if is_unfixed_bin01_int(st, c) {
            bin_out.push((c, a));
            continue;
        }
        if st.lb[c].is_nan() || st.ub[c].is_nan() {
            return None;
        }
        let bnd = if sign * a > 0.0 {
            st.lb[c].min(st.ub[c])
        } else {
            st.lb[c].max(st.ub[c])
        };
        let t = a * bnd;
        if !bnd.is_finite()
            || !t.is_finite()
            || t.abs() > MAX_ROW_COEFF_MAG
            || a.abs() > MAX_ROW_COEFF_MAG
        {
            return None;
        }
        shift += t;
        scale += t.abs() + a.abs();
    }
    (bin_out.len() >= 2).then_some((shift, scale))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paranoia::DebugSolution;
    use crate::presolve::{PresolveStatus, presolve_mip};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, Variable};
    use crate::solve::{SolveConfig, solve_mip};
    use crate::stats::SolveStatus;

    fn bin_var(name: &str, obj: f64) -> Variable {
        Variable {
            name: name.into(),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj,
        }
    }

    fn row(name: &str, sense: RowSense, lhs: f64, rhs: f64, terms: &[(u32, f64)]) -> ConstraintRow {
        ConstraintRow {
            name: name.into(),
            sense,
            lhs,
            rhs,
            cols: terms.iter().map(|&(c, _)| ColIdx(c)).collect(),
            vals: terms.iter().map(|&(_, v)| v).collect(),
        }
    }

    #[test]
    fn sp_disjunctive_probing_fixes_global_intersection_and_failed_branch() {
        let vars = vec![
            bin_var("x0", 1.0),
            bin_var("x1", 2.0),
            bin_var("x2", 3.0),
            bin_var("y0", 0.0),
            bin_var("y1", 0.0),
            bin_var("z", -10.0),
        ];
        let rows = vec![
            row(
                "sp",
                RowSense::Eq,
                1.0,
                1.0,
                &[(0, 1.0), (1, 1.0), (2, 1.0)],
            ),
            row(
                "x0_y0",
                RowSense::Le,
                f64::NEG_INFINITY,
                0.0,
                &[(0, 1.0), (3, -1.0)],
            ),
            row(
                "x0_y1",
                RowSense::Le,
                f64::NEG_INFINITY,
                0.0,
                &[(0, 1.0), (4, -1.0)],
            ),
            row(
                "y_clq",
                RowSense::Le,
                f64::NEG_INFINITY,
                1.0,
                &[(3, 1.0), (4, 1.0)],
            ),
            row(
                "x1_z",
                RowSense::Le,
                f64::NEG_INFINITY,
                1.0,
                &[(1, 1.0), (5, 1.0)],
            ),
            row(
                "x2_z",
                RowSense::Le,
                f64::NEG_INFINITY,
                1.0,
                &[(2, 1.0), (5, 1.0)],
            ),
        ];
        let prob = MipProblem::new(
            "sp_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let dbg = DebugSolution::new(vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0], 1e-6);
        let Ok(mut st) = PresolveState::init(&prob, Some(&dbg)) else {
            return;
        };
        assert_eq!(
            run_set_partitioning_probing(&mut st, Budget::unbounded()),
            PassResult::Changed
        );
        assert!(st.ub[0] <= BOUND_TOL && st.ub[5] <= BOUND_TOL);
        let out = solve_mip(&prob, &SolveConfig::default());
        assert_eq!(out.stats.status, SolveStatus::Optimal);
        assert!(
            out.stats
                .primal_bound
                .is_some_and(|v| (v - 2.0).abs() <= 1e-6)
        );
    }

    #[test]
    fn implicit_long_clique_above_512_proves_intersection_without_pairwise_expansion() {
        let n = 600usize;
        let vars: Vec<Variable> = (0..n)
            .map(|i| bin_var(&format!("c{i}"), if i < 3 { (i + 1) as f64 } else { -1.0 }))
            .collect();
        let long_terms: Vec<(u32, f64)> = (0..n).map(|i| (i as u32, 1.0)).collect();
        let rows = vec![
            row(
                "sp",
                RowSense::Eq,
                1.0,
                1.0,
                &[(0, 1.0), (1, 1.0), (2, 1.0)],
            ),
            row(
                "long_clq",
                RowSense::Le,
                f64::NEG_INFINITY,
                1.0,
                &long_terms,
            ),
        ];
        let prob = MipProblem::new(
            "long_clq_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let mut sol = vec![0.0; n];
        sol[0] = 1.0;
        let dbg = DebugSolution::new(sol, 1e-6);
        let Ok(mut st) = PresolveState::init(&prob, Some(&dbg)) else {
            return;
        };
        assert_eq!(
            run_set_partitioning_probing(&mut st, Budget::unbounded()),
            PassResult::Changed
        );
        assert!(st.ub[3..n].iter().all(|&ub| ub <= BOUND_TOL));
        let pre = presolve_mip(&prob, Some(&dbg));
        assert_eq!(pre.status, PresolveStatus::Solved);
        assert!(
            pre.fixed_solution
                .as_ref()
                .is_some_and(|s| (s[0] - 1.0).abs() <= 1e-9)
        );
    }

    #[test]
    fn mixed_row_relaxation_and_covering_disjunction_proves_fixings_soundly() {
        let vars = vec![
            bin_var("x0", 1.0),
            bin_var("x1", 2.0),
            bin_var("x2", 3.0),
            bin_var("z", -10.0),
            Variable {
                name: "s".into(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 10.0,
                obj: 0.0,
            },
        ];
        let rows = vec![
            row(
                "cov",
                RowSense::Ge,
                1.0,
                f64::INFINITY,
                &[(0, 1.0), (1, 1.0), (2, 1.0), (4, -1.0)],
            ),
            row(
                "p0",
                RowSense::Le,
                f64::NEG_INFINITY,
                1.0,
                &[(0, 1.0), (3, 1.0), (4, 1.0)],
            ),
            row(
                "p1",
                RowSense::Le,
                f64::NEG_INFINITY,
                1.0,
                &[(1, 1.0), (3, 1.0), (4, 1.0)],
            ),
            row(
                "p2",
                RowSense::Le,
                f64::NEG_INFINITY,
                1.0,
                &[(2, 1.0), (3, 1.0), (4, 1.0)],
            ),
        ];
        let prob = MipProblem::new(
            "mixed_cov".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let dbg = DebugSolution::new(vec![1.0, 0.0, 0.0, 0.0, 0.0], 1e-6);
        let Ok(mut st) = PresolveState::init(&prob, Some(&dbg)) else {
            return;
        };
        assert_eq!(
            run_set_partitioning_probing(&mut st, Budget::unbounded()),
            PassResult::Changed
        );
        assert!(st.ub[3] <= BOUND_TOL);
        let out = solve_mip(&prob, &SolveConfig::default());
        assert_eq!(out.stats.status, SolveStatus::Optimal);
        assert!(
            out.stats
                .primal_bound
                .is_some_and(|v| (v - 1.0).abs() <= 1e-6)
        );
    }

    #[test]
    fn sp_probing_is_bit_exact_deterministic_and_respects_budget_bailout() {
        let vars: Vec<Variable> = (0..8)
            .map(|i| bin_var(&format!("x{i}"), f64::from(i + 1)))
            .collect();
        let rows = vec![
            row(
                "sp0",
                RowSense::Eq,
                1.0,
                1.0,
                &[(0, 1.0), (1, 1.0), (2, 1.0)],
            ),
            row(
                "sp1",
                RowSense::Eq,
                1.0,
                1.0,
                &[(3, 1.0), (4, 1.0), (5, 1.0)],
            ),
            row(
                "imp0",
                RowSense::Le,
                f64::NEG_INFINITY,
                1.0,
                &[(0, 1.0), (6, 1.0)],
            ),
            row(
                "imp1",
                RowSense::Le,
                f64::NEG_INFINITY,
                1.0,
                &[(1, 1.0), (6, 1.0)],
            ),
            row(
                "imp2",
                RowSense::Le,
                f64::NEG_INFINITY,
                1.0,
                &[(2, 1.0), (6, 1.0)],
            ),
            row(
                "w",
                RowSense::Le,
                f64::NEG_INFINITY,
                3.0,
                &[(3, 2.0), (4, 2.0), (7, 2.0)],
            ),
        ];
        let prob = MipProblem::new(
            "det".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let (Ok(mut st1), Ok(mut st2), Ok(mut st3)) = (
            PresolveState::init(&prob, None),
            PresolveState::init(&prob, None),
            PresolveState::init(&prob, None),
        ) else {
            return;
        };
        let r1 = run_set_partitioning_probing(&mut st1, Budget::unbounded());
        let r2 = run_set_partitioning_probing(&mut st2, Budget::unbounded());
        assert_eq!(r1, PassResult::Changed);
        assert_eq!(
            (r1, st1.lb, st1.ub, st1.stats.probing_fixings),
            (r2, st2.lb, st2.ub, st2.stats.probing_fixings)
        );
        assert_eq!(
            run_set_partitioning_probing(&mut st3, Budget::wall_clock(0.0)),
            PassResult::Unchanged
        );
        assert_eq!(st3.stats.probing_fixings, 0);

        let Ok(mut st4) = PresolveState::init(&prob, None) else {
            return;
        };
        let ws = crate::work::WorkSession::new(Some(1));
        let det_budget = Budget::deterministic(None, None).with_work_limit(Some(1));
        assert_eq!(
            run_set_partitioning_probing(&mut st4, det_budget),
            PassResult::Unchanged
        );
        assert_eq!(st4.stats.probing_fixings, 0);
        assert!(
            ws.elapsed() <= 16,
            "1-work-unit budget must stop immediately after minimal scan work, got {}",
            ws.elapsed()
        );
    }

    #[test]
    fn extract_sp_eq_lits_rejects_large_fixed_scale_and_interval_uncertainty() {
        let vars = vec![
            Variable {
                name: "x_near_fix".into(),
                var_type: VarType::Continuous,
                lb: 1.0 - 4e-10,
                ub: 1.0 + 4e-10,
                obj: 0.0,
            },
            Variable {
                name: "x_exact_fix".into(),
                var_type: VarType::Continuous,
                lb: 1.0,
                ub: 1.0,
                obj: 0.0,
            },
            bin_var("b0", 0.0),
            bin_var("b1", 0.0),
            bin_var("b2", 0.0),
        ];
        let rows = vec![
            row(
                "near_fix_big_coeff",
                RowSense::Eq,
                4e9,
                4e9,
                &[(0, 4e9), (2, 1.0), (3, 1.0), (4, 1.0)],
            ),
            row(
                "exact_fix_big_coeff_mismatch_rhs",
                RowSense::Eq,
                4e9,
                4e9,
                &[(1, 4e9), (2, 1.0), (3, 1.0), (4, 1.0)],
            ),
            row(
                "exact_fix_big_coeff_mismatched_bin_coeffs",
                RowSense::Eq,
                4e9 + 1.0,
                4e9 + 1.0,
                &[(1, 4e9), (2, 1.0), (3, 2.0), (4, 1.0)],
            ),
            row(
                "near_fix_moderate_coeff_interval_unc",
                RowSense::Eq,
                2e5 + 1.0,
                2e5 + 1.0,
                &[(0, 2e5), (2, 1.0), (3, 1.0), (4, 1.0)],
            ),
            row(
                "clean_fixed_sp",
                RowSense::Eq,
                2.0,
                2.0,
                &[(1, 1.0), (2, 1.0), (3, 1.0), (4, 1.0)],
            ),
        ];
        let prob = MipProblem::new(
            "sp_tol_guard".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let Ok(st) = PresolveState::init(&prob, None) else {
            return;
        };
        let (mut row_buf, mut bin_buf) = (Vec::new(), Vec::new());
        for r in 0..4 {
            assert!(extract_sp_eq_lits(&st, r, &mut row_buf, &mut bin_buf).is_none());
        }
        assert_eq!(
            extract_sp_eq_lits(&st, 4, &mut row_buf, &mut bin_buf),
            Some(vec![BinLit::pos(2), BinLit::pos(3), BinLit::pos(4)])
        );
        assert!(merge_row_terms(&st, 0, &mut row_buf));
        let relaxed_le = relax_row_to_bins(&st, &row_buf, 1.0, &mut bin_buf);
        assert!(relaxed_le.is_some_and(|(shift, _)| (shift - 4e9 * (1.0 - 4e-10)).abs() <= 1e-6));
    }
}
