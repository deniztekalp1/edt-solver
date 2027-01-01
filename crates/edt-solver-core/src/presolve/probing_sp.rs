//! Set-partitioning & small-cover disjunctive binary probing engine.

use crate::budget::Budget;
use crate::conflict_graph::BinLit;
use crate::index::ColIdx;
use crate::presolve::state::{PassResult, PresolveState};
use crate::presolve::{BOUND_TOL, FEAS_TOL};
use crate::problem::VarType;
use std::collections::VecDeque;

const MAX_IMPLICIT_CLIQUE_LEN: usize = 4_096;
const MAX_EAGER_CLIQUE_LEN: usize = 512;
const MAX_CARD_ROW_LEN: usize = 512;
const MAX_WEIGHTED_ROW_LEN: usize = 64;
const MAX_PROBE_SP_LEN: usize = 64;
const MAX_PROBE_COVER_LEN: usize = 16;
const MAX_SP_CONSTRAINTS: usize = 250_000;
const MAX_SP_ENTRIES: usize = 2_000_000;
const MAX_COVER_CLAUSES: usize = 4_096;
const MAX_BUILD_WORK: usize = 4_000_000;

const BASE_SP_WORK: usize = 15_000_000;
const BASE_COVER_WORK: usize = 2_000_000;
const WORK_BONUS_PER_FIXING: usize = 100_000;
const MAX_SP_WORK: usize = 250_000_000;
const MAX_SP_ROUNDS: usize = 24;
const MAX_EMPTY_SP_STREAK: usize = 16;
const MAX_EMPTY_COVER_STREAK: usize = 8;
const MAX_ROW_COEFF_MAG: f64 = 1e12;

struct CardCons {
    lits: Vec<BinLit>,
    cap: u32,
    ones: u32,
}

impl CardCons {
    #[inline]
    fn is_long_clique(&self) -> bool {
        self.cap == 1 && self.lits.len() > MAX_EAGER_CLIQUE_LEN
    }
}

struct WeightedCons {
    lits: Vec<(BinLit, f64)>,
    rhs: f64,
    max_w: f64,
    cur_sum: f64,
}

struct DisjClause {
    lits: Vec<BinLit>,
    is_sp: bool,
}

struct LongCliqueCommon {
    cid: u32,
    activated: Vec<BinLit>,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VarAssign {
    Unfixed,
    Zero,
    One,
}

struct SpScratch {
    trail: Vec<BinLit>,
    popped_lits: Vec<BinLit>,
    w_undo: Vec<(u32, f64)>,
    long_hits: Vec<(u32, BinLit)>,
    queue: VecDeque<BinLit>,
}

impl SpScratch {
    fn clear(&mut self) {
        self.trail.clear();
        self.popped_lits.clear();
        self.w_undo.clear();
        self.long_hits.clear();
        self.queue.clear();
    }
}

#[inline]
fn remaining_budget_work(budget: Budget) -> usize {
    let cur = crate::work::current();
    let mut rem = crate::work::stop_at().saturating_sub(cur);
    if let Some(lim) = budget.work_limit() {
        rem = rem.min(lim.saturating_sub(cur));
    }
    usize::try_from(rem).unwrap_or(usize::MAX)
}

struct SpProbeEngine {
    val: Vec<VarAssign>,
    card_cons: Vec<CardCons>,
    lit_to_card: Vec<Vec<u32>>,
    w_cons: Vec<WeightedCons>,
    lit_to_w: Vec<Vec<u32>>,
    disj_clauses: Vec<DisjClause>,
    cover_count: usize,
    has_long_cliques: bool,
    total_entries: usize,
    sc: SpScratch,
    probe_work: usize,
}

impl SpProbeEngine {
    #[inline]
    fn charge_probe_work(&mut self, units: usize) {
        self.probe_work = self.probe_work.saturating_add(units);
        crate::work::add(units as u64);
    }

    fn build(st: &PresolveState<'_>, budget: Budget) -> Option<Self> {
        if budget.is_stopped() {
            return None;
        }
        let (n, m) = (st.num_vars(), st.active_rows.len());
        let build_cap = MAX_BUILD_WORK.min(remaining_budget_work(budget));
        let (mut build_work, mut has_probe_target) = (0usize, false);
        let (mut row_buf, mut bin_buf, mut sp_clauses) = (Vec::new(), Vec::new(), Vec::new());

        for i in 0..m {
            if (i.is_multiple_of(8_192) && budget.is_stopped()) || build_work >= build_cap {
                break;
            }
            if !st.active_rows[i] {
                continue;
            }
            let rlen = st.row_cols[i].len();
            let step = rlen + 1;
            build_work = build_work.saturating_add(step);
            crate::work::add(step as u64);
            if build_work >= build_cap || budget.is_stopped() {
                break;
            }
            if !(2..=MAX_CARD_ROW_LEN).contains(&rlen) {
                continue;
            }
            if st.is_eq_row(i, 1e-11)
                && let Some(lits) = extract_sp_eq_lits(st, i, &mut row_buf, &mut bin_buf)
            {
                has_probe_target |= lits.len() <= MAX_PROBE_SP_LEN;
                sp_clauses.push(DisjClause { lits, is_sp: true });
            } else if !has_probe_target
                && rlen <= MAX_PROBE_COVER_LEN
                && has_small_cover_row(st, i, &mut row_buf, &mut bin_buf)
            {
                has_probe_target = true;
            }
        }
        if !has_probe_target || budget.is_stopped() {
            if build_work == 0 {
                crate::work::add(1);
            }
            return None;
        }

        let num_lits = n.saturating_mul(2);
        let mut eng = Self {
            val: vec![VarAssign::Unfixed; n],
            card_cons: Vec::new(),
            lit_to_card: vec![Vec::new(); num_lits],
            w_cons: Vec::new(),
            lit_to_w: vec![Vec::new(); num_lits],
            disj_clauses: sp_clauses,
            cover_count: 0,
            has_long_cliques: false,
            total_entries: 0,
            sc: SpScratch {
                trail: Vec::with_capacity(256),
                popped_lits: Vec::with_capacity(256),
                w_undo: Vec::with_capacity(64),
                long_hits: Vec::new(),
                queue: VecDeque::with_capacity(256),
            },
            probe_work: 0,
        };
        eng.ingest_rows_and_conflicts(st, budget, &mut row_buf, &mut bin_buf)?;
        Some(eng)
    }

    fn ingest_rows_and_conflicts(
        &mut self,
        st: &PresolveState<'_>,
        budget: Budget,
        row_buf: &mut Vec<(usize, f64)>,
        bin_buf: &mut Vec<(usize, f64)>,
    ) -> Option<()> {
        if budget.is_stopped() {
            return None;
        }
        let (n, m) = (st.num_vars(), st.active_rows.len());
        let ingest_cap = MAX_BUILD_WORK.min(remaining_budget_work(budget));
        let mut ingest_work = 0usize;
        for i in 0..m {
            if (i.is_multiple_of(8_192) && budget.is_stopped()) || ingest_work >= ingest_cap {
                return (!budget.is_stopped()).then_some(());
            }
            if !st.active_rows[i] {
                continue;
            }
            let rlen = st.row_cols[i].len();
            if !(2..=MAX_IMPLICIT_CLIQUE_LEN).contains(&rlen) {
                continue;
            }
            ingest_work = ingest_work.saturating_add(rlen);
            crate::work::add(rlen as u64);
            if ingest_work > ingest_cap || self.at_capacity() || budget.is_stopped() {
                break;
            }
            let (is_eq, has_rhs, has_lhs) = (
                st.is_eq_row(i, 1e-11),
                st.row_rhs[i].is_finite(),
                st.row_lhs[i].is_finite(),
            );
            if (!has_rhs && !has_lhs) || !merge_row_terms(st, i, row_buf) {
                continue;
            }
            if has_rhs && let Some((shift, scale)) = relax_row_to_bins(st, row_buf, 1.0, bin_buf) {
                self.add_normalized_le_side(bin_buf, 1.0, st.row_rhs[i] - shift, scale, !is_eq);
            }
            if has_lhs && let Some((shift, scale)) = relax_row_to_bins(st, row_buf, -1.0, bin_buf) {
                self.add_normalized_le_side(bin_buf, -1.0, -(st.row_lhs[i] - shift), scale, !is_eq);
            }
        }
        if budget.is_stopped() {
            return None;
        }

        for &(c0, v0, c1, v1) in st
            .orig_conflicts
            .iter()
            .chain(&st.impl_conflicts)
            .chain(&st.clique_conflicts)
        {
            if self.at_capacity() || budget.is_stopped() {
                break;
            }
            if c0 != c1
                && c0 < n
                && c1 < n
                && is_unfixed_bin01_int(st, c0)
                && is_unfixed_bin01_int(st, c1)
            {
                crate::work::add(1);
                self.push_card(vec![BinLit::from_val(c0, v0), BinLit::from_val(c1, v1)], 1);
            }
        }
        (!budget.is_stopped()).then_some(())
    }

    #[inline]
    fn at_capacity(&self) -> bool {
        self.card_cons.len() + self.w_cons.len() >= MAX_SP_CONSTRAINTS
            || self.total_entries >= MAX_SP_ENTRIES
    }

    fn push_card(&mut self, lits: Vec<BinLit>, cap: u32) {
        let len_u32 = u32::try_from(lits.len()).unwrap_or(u32::MAX);
        if self.at_capacity()
            || lits.len() < 2
            || cap == 0
            || len_u32 <= cap
            || (cap != 1 && lits.len() > MAX_CARD_ROW_LEN)
            || lits.len() > MAX_IMPLICIT_CLIQUE_LEN
        {
            return;
        }
        let Ok(cid) = u32::try_from(self.card_cons.len()) else {
            return;
        };
        for &l in &lits {
            self.lit_to_card[l.index()].push(cid);
        }
        if cap == 1 && lits.len() > MAX_EAGER_CLIQUE_LEN {
            self.has_long_cliques = true;
        }
        self.total_entries += lits.len();
        self.card_cons.push(CardCons { lits, cap, ones: 0 });
    }

    fn push_weighted(&mut self, mut lits: Vec<(BinLit, f64)>, rhs: f64) {
        if self.at_capacity() || lits.len() < 2 {
            return;
        }
        lits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if lits.iter().map(|&(_, w)| w).sum::<f64>() <= rhs {
            return;
        }
        let max_w = lits[0].1;
        let Ok(cid) = u32::try_from(self.w_cons.len()) else {
            return;
        };
        for &(l, _) in &lits {
            self.lit_to_w[l.index()].push(cid);
        }
        self.total_entries += lits.len();
        self.w_cons.push(WeightedCons {
            lits,
            rhs,
            max_w,
            cur_sum: 0.0,
        });
    }

    fn add_normalized_le_side(
        &mut self,
        unfixed: &[(usize, f64)],
        sign: f64,
        raw_rhs: f64,
        fixed_scale: f64,
        record_cover: bool,
    ) {
        let Some((rhs, tol, min_w, max_w)) =
            normalized_le_stats(unfixed, sign, raw_rhs, fixed_scale)
        else {
            return;
        };
        if (max_w - min_w) <= 1e-8 * max_w {
            let cap_f = ((rhs + tol) / min_w).floor();
            if cap_f >= 1.0 && cap_f < unfixed.len() as f64 {
                let cap = cap_f as u32;
                let lits: Vec<BinLit> = unfixed
                    .iter()
                    .map(|&(c, a_raw)| BinLit::from_val(c, sign * a_raw > 0.0))
                    .collect();
                if record_cover
                    && self.cover_count < MAX_COVER_CLAUSES
                    && (2..=MAX_PROBE_COVER_LEN).contains(&lits.len())
                    && u32::try_from(lits.len() - 1).ok() == Some(cap)
                {
                    self.disj_clauses.push(DisjClause {
                        lits: lits.iter().map(|&l| l.negated()).collect(),
                        is_sp: false,
                    });
                    self.cover_count += 1;
                }
                self.push_card(lits, cap);
            }
        } else if unfixed.len() <= MAX_WEIGHTED_ROW_LEN {
            let lits = unfixed
                .iter()
                .map(|&(c, a_raw)| {
                    let a = sign * a_raw;
                    (BinLit::from_val(c, a > 0.0), a.abs())
                })
                .collect();
            self.push_weighted(lits, rhs + tol);
        }
    }

    #[inline]
    fn lit_state(&self, lit: BinLit) -> i8 {
        match self.val[lit.col()] {
            VarAssign::Unfixed => 0,
            VarAssign::Zero => {
                if lit.is_neg() {
                    1
                } else {
                    -1
                }
            }
            VarAssign::One => {
                if lit.is_neg() {
                    -1
                } else {
                    1
                }
            }
        }
    }

    #[inline]
    fn is_true_or_implicitly_forced(&self, lit: BinLit) -> bool {
        let st = self.lit_state(lit);
        if st != 0 || !self.has_long_cliques {
            return st == 1;
        }
        self.lit_to_card[lit.negated().index()].iter().any(|&cid| {
            let c = &self.card_cons[cid as usize];
            c.is_long_clique() && c.ones >= c.cap
        })
    }

    #[inline]
    fn assign_true(&mut self, lit: BinLit) -> bool {
        let col = lit.col();
        let want = if lit.is_neg() {
            VarAssign::Zero
        } else {
            VarAssign::One
        };
        if self.val[col] != VarAssign::Unfixed {
            return self.val[col] == want;
        }
        self.val[col] = want;
        self.sc.trail.push(lit);
        self.sc.queue.push_back(lit);
        true
    }

    fn propagate_queue(&mut self, speculative: bool, work_cap: usize) -> bool {
        while let Some(lit) = self.sc.queue.pop_front() {
            if speculative {
                self.sc.popped_lits.push(lit);
            }
            if !self.propagate_card_for_lit(lit, speculative)
                || !self.propagate_weighted_for_lit(lit, speculative)
            {
                self.sc.queue.clear();
                return false;
            }
            if self.probe_work >= work_cap {
                self.sc.queue.clear();
                return true;
            }
        }
        true
    }

    fn propagate_card_for_lit(&mut self, lit: BinLit, speculative: bool) -> bool {
        let card_len = self.lit_to_card[lit.index()].len();
        self.charge_probe_work(card_len + 1);
        let (mut done_cards, mut ok) = (0usize, true);

        for idx in 0..card_len {
            let cid_u32 = self.lit_to_card[lit.index()][idx];
            let cid = cid_u32 as usize;
            self.card_cons[cid].ones += 1;
            done_cards += 1;
            let (ones, cap) = (self.card_cons[cid].ones, self.card_cons[cid].cap);
            if ones > cap {
                ok = false;
                break;
            }
            if ones == cap {
                if speculative && self.card_cons[cid].is_long_clique() {
                    self.sc.long_hits.push((cid_u32, lit));
                    continue;
                }
                let len = self.card_cons[cid].lits.len();
                self.charge_probe_work(len);
                for k in 0..len {
                    let u = self.card_cons[cid].lits[k];
                    if self.lit_state(u) == 0 && !self.assign_true(u.negated()) {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
            }
        }
        if !ok && speculative {
            for idx in 0..done_cards {
                self.card_cons[self.lit_to_card[lit.index()][idx] as usize].ones -= 1;
            }
            self.sc.popped_lits.pop();
        }
        ok
    }

    fn propagate_weighted_for_lit(&mut self, lit: BinLit, speculative: bool) -> bool {
        let w_len = self.lit_to_w[lit.index()].len();
        self.charge_probe_work(w_len);
        for idx in 0..w_len {
            let cid_u32 = self.lit_to_w[lit.index()][idx];
            let cid = cid_u32 as usize;
            let prev_sum = self.w_cons[cid].cur_sum;
            let w_lit = self.w_cons[cid]
                .lits
                .iter()
                .find_map(|&(u, w)| (u == lit).then_some(w))
                .unwrap_or(0.0);
            if speculative {
                self.sc.w_undo.push((cid_u32, prev_sum));
            }
            let new_sum = prev_sum + w_lit;
            self.w_cons[cid].cur_sum = new_sum;
            let rhs = self.w_cons[cid].rhs;
            if new_sum > rhs {
                return false;
            }
            if new_sum + self.w_cons[cid].max_w > rhs {
                let len = self.w_cons[cid].lits.len();
                self.charge_probe_work(len);
                for k in 0..len {
                    let (u, w) = self.w_cons[cid].lits[k];
                    if new_sum + w <= rhs {
                        break;
                    }
                    if self.lit_state(u) == 0 && !self.assign_true(u.negated()) {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn rollback_speculative(&mut self) {
        self.sc.queue.clear();
        for &lit in self.sc.popped_lits.iter().rev() {
            for &cid_u32 in &self.lit_to_card[lit.index()] {
                self.card_cons[cid_u32 as usize].ones -= 1;
            }
        }
        for &(cid_u32, prev_sum) in self.sc.w_undo.iter().rev() {
            self.w_cons[cid_u32 as usize].cur_sum = prev_sum;
        }
        for &lit in self.sc.trail.iter().rev() {
            self.val[lit.col()] = VarAssign::Unfixed;
        }
        self.sc.clear();
    }

    fn probe_branch_and_intersect(
        &mut self,
        seed_lit: BinLit,
        work_cap: usize,
        common_lits: &mut Option<Vec<BinLit>>,
        common_long: &mut Option<Vec<LongCliqueCommon>>,
    ) -> bool {
        self.sc.clear();
        let feasible = self.assign_true(seed_lit) && self.propagate_queue(true, work_cap);
        if feasible {
            if let Some(cur) = common_lits.as_mut() {
                cur.retain(|&u| self.is_true_or_implicitly_forced(u));
            } else {
                *common_lits = Some(self.sc.trail.clone());
            }
            intersect_long_cliques(&self.sc.long_hits, common_long);
        }
        self.rollback_speculative();
        feasible
    }

    fn commit_lits(&mut self, lits: &[BinLit]) -> Result<Vec<BinLit>, ()> {
        self.sc.clear();
        if lits.iter().any(|&lit| !self.assign_true(lit))
            || !self.propagate_queue(false, usize::MAX)
        {
            return Err(());
        }
        Ok(std::mem::take(&mut self.sc.trail))
    }
}

fn intersect_long_cliques(hits: &[(u32, BinLit)], common_long: &mut Option<Vec<LongCliqueCommon>>) {
    if let Some(cur_lc) = common_long.as_mut() {
        cur_lc.retain_mut(|entry| {
            if let Some(&(_, act_lit)) = hits.iter().find(|&&(cid, _)| cid == entry.cid) {
                if !entry.activated.contains(&act_lit) {
                    entry.activated.push(act_lit);
                }
                true
            } else {
                false
            }
        });
    } else {
        let mut init = Vec::with_capacity(hits.len());
        for &(cid, act_lit) in hits {
            if !init.iter().any(|e: &LongCliqueCommon| e.cid == cid) {
                init.push(LongCliqueCommon {
                    cid,
                    activated: vec![act_lit],
                });
            }
        }
        *common_long = Some(init);
    }
}

// ---------- Top-level disjunctive probing driver & row extractors ----------

pub(super) fn run_set_partitioning_probing(
    st: &mut PresolveState<'_>,
    budget: Budget,
) -> PassResult {
    if st.num_vars() < 2 || st.active_rows.is_empty() {
        return PassResult::Unchanged;
    }
    let Some(mut eng) = SpProbeEngine::build(st, budget) else {
        return PassResult::Unchanged;
    };

    let mut total_fixed = 0usize;
    let mut order = Vec::with_capacity(eng.disj_clauses.len());
    let (mut cands, mut failed, mut to_commit) =
        (Vec::with_capacity(MAX_PROBE_SP_LEN), Vec::new(), Vec::new());

    for _round in 0..MAX_SP_ROUNDS {
        let global_cap = eng.probe_work.saturating_add(remaining_budget_work(budget));
        let sp_limit = work_limit(BASE_SP_WORK, total_fixed).min(global_cap);
        if eng.probe_work >= sp_limit || budget.is_stopped() {
            break;
        }
        collect_active_disjunctions(&eng, &mut order);
        if order.is_empty() {
            break;
        }
        let (mut round_fixed, mut sp_empty, mut cov_empty) = (0usize, 0usize, 0usize);
        let cover_round_limit = eng.probe_work.saturating_add(BASE_COVER_WORK).min(sp_limit);

        for &(tier, _, disj_idx) in &order {
            let is_sp = tier == 0;
            if !is_sp && round_fixed > 0 {
                break;
            }
            let cur_global_cap = eng.probe_work.saturating_add(remaining_budget_work(budget));
            let limit = if is_sp {
                work_limit(BASE_SP_WORK, total_fixed).min(cur_global_cap)
            } else {
                cover_round_limit.min(cur_global_cap)
            };
            if eng.probe_work >= limit || budget.is_stopped() {
                if is_sp || budget.is_stopped() {
                    break;
                }
                continue;
            }
            if (is_sp && sp_empty >= MAX_EMPTY_SP_STREAK)
                || (!is_sp && cov_empty >= MAX_EMPTY_COVER_STREAK)
            {
                continue;
            }
            match probe_one_disjunction(
                st,
                &mut eng,
                disj_idx,
                limit,
                budget,
                (&mut cands, &mut failed, &mut to_commit),
            ) {
                DisjOutcome::Infeasible => return PassResult::Infeasible,
                DisjOutcome::Fixed(cnt) => {
                    round_fixed += cnt;
                    total_fixed += cnt;
                    if is_sp {
                        sp_empty = 0;
                    } else {
                        cov_empty = 0;
                    }
                }
                DisjOutcome::Empty => {
                    if is_sp {
                        sp_empty += 1;
                    } else {
                        cov_empty += 1;
                    }
                }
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
fn work_limit(base: usize, total_fixed: usize) -> usize {
    base.saturating_add(total_fixed.saturating_mul(WORK_BONUS_PER_FIXING))
        .min(MAX_SP_WORK)
}

fn collect_active_disjunctions(eng: &SpProbeEngine, order: &mut Vec<(u8, usize, usize)>) {
    order.clear();
    for (idx, cl) in eng.disj_clauses.iter().enumerate() {
        let (mut has_one, mut unfixed) = (false, 0usize);
        for &l in &cl.lits {
            match eng.lit_state(l) {
                1 => {
                    has_one = true;
                    break;
                }
                0 => unfixed += 1,
                _ => {}
            }
        }
        let max_len = if cl.is_sp {
            MAX_PROBE_SP_LEN
        } else {
            MAX_PROBE_COVER_LEN
        };
        if !has_one && (1..=max_len).contains(&unfixed) {
            order.push((u8::from(!cl.is_sp), unfixed, idx));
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
    eng: &mut SpProbeEngine,
    disj_idx: usize,
    cur_work_limit: usize,
    budget: Budget,
    scratch: (&mut Vec<BinLit>, &mut Vec<BinLit>, &mut Vec<BinLit>),
) -> DisjOutcome {
    let (cands, failed, to_commit) = scratch;
    cands.clear();
    let is_sp = eng.disj_clauses[disj_idx].is_sp;
    for &l in &eng.disj_clauses[disj_idx].lits {
        match eng.lit_state(l) {
            1 => return DisjOutcome::Skipped,
            0 => cands.push(l),
            _ => {}
        }
    }
    if cands.is_empty() {
        return DisjOutcome::Infeasible;
    }
    if cands.len() == 1 {
        return eng
            .commit_lits(&[cands[0]])
            .ok()
            .filter(|committed| apply_committed_fixings(st, committed))
            .map_or(DisjOutcome::Infeasible, |committed| {
                DisjOutcome::Fixed(committed.len())
            });
    }
    if cands.len()
        > if is_sp {
            MAX_PROBE_SP_LEN
        } else {
            MAX_PROBE_COVER_LEN
        }
    {
        return DisjOutcome::Skipped;
    }

    failed.clear();
    let (mut common_lits, mut common_long, mut clique_aborted) = (None, None, false);
    let clq_work_cap = eng
        .probe_work
        .saturating_add(16_000_000)
        .min(cur_work_limit);

    for &lit in cands.iter() {
        let rem_cap = eng.probe_work.saturating_add(remaining_budget_work(budget));
        let eff_clq_cap = clq_work_cap.min(rem_cap);
        let branch_cap = eng.probe_work.saturating_add(4_000_000).min(eff_clq_cap);
        if eng.probe_work >= branch_cap || budget.is_stopped() {
            clique_aborted = true;
            break;
        }
        let had_common = common_lits.is_some();
        let feas =
            eng.probe_branch_and_intersect(lit, branch_cap, &mut common_lits, &mut common_long);
        if !had_common && let Some(ref mut cur) = common_lits {
            cur.retain(|&u| !cands.iter().any(|&c| c.col() == u.col()));
        }
        if !feas {
            failed.push(lit.negated());
        }
        if eng.probe_work >= eff_clq_cap
            || budget.is_stopped()
            || (failed.is_empty()
                && common_lits.as_ref().is_some_and(Vec::is_empty)
                && common_long.as_ref().is_some_and(Vec::is_empty)
                && cands.len() > 16)
        {
            clique_aborted = true;
            break;
        }
    }
    if !clique_aborted && common_lits.is_none() {
        return DisjOutcome::Infeasible;
    }

    to_commit.clear();
    to_commit.extend_from_slice(failed);
    if !clique_aborted {
        if let Some(ref cur_common) = common_lits {
            to_commit.extend(
                cur_common
                    .iter()
                    .copied()
                    .filter(|&u| eng.lit_state(u) == 0),
            );
        }
        if let Some(ref cur_long) = common_long {
            for entry in cur_long {
                for &w in &eng.card_cons[entry.cid as usize].lits {
                    if eng.lit_state(w) == 0 && !entry.activated.contains(&w) {
                        to_commit.push(w.negated());
                    }
                }
            }
        }
    }
    if to_commit.is_empty() {
        return DisjOutcome::Empty;
    }
    eng.commit_lits(to_commit)
        .ok()
        .filter(|committed| apply_committed_fixings(st, committed))
        .map_or(DisjOutcome::Infeasible, |committed| {
            DisjOutcome::Fixed(committed.len())
        })
}

fn apply_committed_fixings(st: &mut PresolveState<'_>, lits: &[BinLit]) -> bool {
    for &lit in lits {
        let col = lit.col();
        if col >= st.num_vars() || st.substituted[col] {
            continue;
        }
        let (nl, nu) = if lit.is_neg() {
            (st.lb[col], st.ub[col].min(0.0))
        } else {
            (st.lb[col].max(1.0), st.ub[col])
        };
        if nl > nu + BOUND_TOL {
            return false;
        }
        if (nl - st.lb[col]).abs() > BOUND_TOL || (nu - st.ub[col]).abs() > BOUND_TOL {
            if let Some(dbg) = st.debug_sol.as_ref() {
                dbg.check_var_bound(ColIdx(col as u32), nl, nu, "presolve_sp_probe");
            }
            st.lb[col] = nl;
            st.ub[col] = nu;
            st.stats.bounds_tightened += 1;
            st.stats.probing_fixings += 1;
        }
    }
    true
}

#[inline]
fn is_unfixed_bin01_int(st: &PresolveState<'_>, j: usize) -> bool {
    !st.substituted[j]
        && !st.is_fixed(j)
        && matches!(st.var_types[j], VarType::Binary | VarType::Integer)
        && st.lb[j].abs() <= BOUND_TOL
        && (st.ub[j] - 1.0).abs() <= BOUND_TOL
}

fn normalized_le_stats(
    unfixed: &[(usize, f64)],
    sign: f64,
    raw_rhs: f64,
    fixed_scale: f64,
) -> Option<(f64, f64, f64, f64)> {
    let (mut rhs, mut sum_w, mut min_w, mut max_w) = (raw_rhs, 0.0_f64, f64::INFINITY, 0.0_f64);
    for &(_, a_raw) in unfixed {
        let a = sign * a_raw;
        let w = a.abs();
        sum_w += w;
        min_w = min_w.min(w);
        max_w = max_w.max(w);
        if a < 0.0 {
            rhs += w;
        }
    }
    if !rhs.is_finite() || min_w <= 1e-12 || max_w > MAX_ROW_COEFF_MAG {
        return None;
    }
    let tol = FEAS_TOL * (1.0 + fixed_scale + sum_w + rhs.abs());
    (sum_w > rhs + tol).then_some((rhs, tol, min_w, max_w))
}

fn merge_row_terms(st: &PresolveState<'_>, row: usize, out: &mut Vec<(usize, f64)>) -> bool {
    out.clear();
    let (mut prev_c, mut strictly_sorted) = (0usize, true);
    for (&c, &a) in st.row_cols[row].iter().zip(&st.row_vals[row]) {
        if a == 0.0 {
            continue;
        }
        if st.substituted[c] || !a.is_finite() {
            return false;
        }
        if !out.is_empty() && c <= prev_c {
            strictly_sorted = false;
        }
        prev_c = c;
        out.push((c, a));
    }
    if out.len() < 2 {
        return false;
    }
    if strictly_sorted {
        return true;
    }
    out.sort_unstable_by_key(|&(c, _)| c);
    let mut w = 0usize;
    for idx in 0..out.len() {
        let (c, a) = out[idx];
        if w > 0 && out[w - 1].0 == c {
            out[w - 1].1 += a;
            if out[w - 1].1 == 0.0 {
                w -= 1;
            }
        } else {
            out[w] = (c, a);
            w += 1;
        }
    }
    out.truncate(w);
    out.len() >= 2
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

fn has_small_cover_row(
    st: &PresolveState<'_>,
    row: usize,
    row_buf: &mut Vec<(usize, f64)>,
    bin_buf: &mut Vec<(usize, f64)>,
) -> bool {
    let (has_rhs, has_lhs) = (st.row_rhs[row].is_finite(), st.row_lhs[row].is_finite());
    if (!has_rhs && !has_lhs) || !merge_row_terms(st, row, row_buf) {
        return false;
    }
    let check_side = |sign: f64, raw_bound: f64, bin_buf: &mut Vec<(usize, f64)>| {
        let Some((shift, scale)) = relax_row_to_bins(st, row_buf, sign, bin_buf) else {
            return false;
        };
        if !(2..=MAX_PROBE_COVER_LEN).contains(&bin_buf.len()) {
            return false;
        }
        let Some((rhs, tol, min_w, max_w)) =
            normalized_le_stats(bin_buf, sign, sign * (raw_bound - shift), scale)
        else {
            return false;
        };
        let cap_f = ((rhs + tol) / min_w).floor();
        (max_w - min_w) <= 1e-8 * max_w && cap_f >= 1.0 && (cap_f as usize) == bin_buf.len() - 1
    };
    (has_rhs && check_side(1.0, st.row_rhs[row], bin_buf))
        || (has_lhs && check_side(-1.0, st.row_lhs[row], bin_buf))
}

fn extract_sp_eq_lits(
    st: &PresolveState<'_>,
    row: usize,
    row_buf: &mut Vec<(usize, f64)>,
    bin_buf: &mut Vec<(usize, f64)>,
) -> Option<Vec<BinLit>> {
    if !merge_row_terms(st, row, row_buf) {
        return None;
    }
    bin_buf.clear();
    let (mut shift, mut fixed_scale, mut fixed_unc) = (0.0_f64, 0.0_f64, 0.0_f64);
    for &(c, a) in row_buf.iter() {
        if st.is_fixed(c) {
            let fv = st.fixed_val(c);
            let t = a * fv;
            if !t.is_finite() {
                return None;
            }
            shift += t;
            fixed_scale += t.abs() + a.abs();
            fixed_unc += a.abs() * (st.ub[c] - fv).abs().max((st.lb[c] - fv).abs());
        } else if is_unfixed_bin01_int(st, c) {
            bin_buf.push((c, a));
        } else {
            return None;
        }
    }
    if bin_buf.len() < 2 {
        return None;
    }
    let (eff_rhs, row_span, scale) = (
        st.row_rhs[row] - shift,
        (st.row_rhs[row] - st.row_lhs[row]).abs(),
        bin_buf[0].1.abs(),
    );
    if !eff_rhs.is_finite()
        || !row_span.is_finite()
        || !fixed_unc.is_finite()
        || !(1e-9..=MAX_ROW_COEFF_MAG).contains(&scale)
    {
        return None;
    }
    let coeff_tol = 1e-8 * scale;
    let mut lits = Vec::with_capacity(bin_buf.len());
    let mut norm_rhs = eff_rhs;
    for &(c, a) in bin_buf.iter() {
        if (a.abs() - scale).abs() > coeff_tol {
            return None;
        }
        if a < 0.0 {
            norm_rhs += a.abs();
        }
        lits.push(BinLit::from_val(c, a > 0.0));
    }
    let rhs_tol = 1e-8 * (scale + fixed_scale + eff_rhs.abs().max(norm_rhs.abs()))
        + fixed_unc
        + row_span
        + (bin_buf.len() as f64) * coeff_tol;
    if !rhs_tol.is_finite() || rhs_tol >= 1e-4 * scale {
        return None;
    }
    if (norm_rhs - scale).abs() <= rhs_tol {
        Some(lits)
    } else if (norm_rhs - (lits.len() as f64 - 1.0) * scale).abs() <= rhs_tol {
        for l in &mut lits {
            *l = l.negated();
        }
        Some(lits)
    } else {
        None
    }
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
