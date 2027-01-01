use crate::budget::Budget;
use crate::presolve::probing_sp::{
    extract_sp_eq_lits, has_small_cover_row, is_unfixed_bin01_int, merge_row_terms,
    normalized_le_stats, relax_row_to_bins,
};
use crate::presolve::state::PresolveState;
use std::collections::VecDeque;

pub(super) const MAX_IMPLICIT_CLIQUE_LEN: usize = 4_096;
pub(super) const MAX_EAGER_CLIQUE_LEN: usize = 512;
pub(super) const MAX_CARD_ROW_LEN: usize = 512;
pub(super) const MAX_WEIGHTED_ROW_LEN: usize = 64;
pub(super) const MAX_PROBE_SP_LEN: usize = 64;
pub(super) const MAX_PROBE_COVER_LEN: usize = 16;
const MAX_SP_CONSTRAINTS: usize = 250_000;
const MAX_SP_ENTRIES: usize = 2_000_000;
const MAX_COVER_CLAUSES: usize = 4_096;
const MAX_BUILD_WORK: usize = 4_000_000;

#[inline]
pub(super) const fn lit_pos(col: usize) -> u32 {
    (col as u32) << 1
}

#[inline]
pub(super) const fn lit_neg(col: usize) -> u32 {
    ((col as u32) << 1) | 1
}

#[inline]
pub(super) const fn lit_col(lit: u32) -> usize {
    (lit >> 1) as usize
}

#[inline]
pub(super) const fn lit_is_neg(lit: u32) -> bool {
    (lit & 1) == 1
}

pub(super) struct CardCons {
    pub(super) lits: Vec<u32>,
    pub(super) cap: u32,
    pub(super) ones: u32,
}

impl CardCons {
    #[inline]
    fn is_long_clique(&self) -> bool {
        self.cap == 1 && self.lits.len() > MAX_EAGER_CLIQUE_LEN
    }
}

pub(super) struct WeightedCons {
    lits: Vec<(u32, f64)>,
    rhs: f64,
    max_w: f64,
    cur_sum: f64,
}

pub(super) struct DisjClause {
    pub(super) lits: Vec<u32>,
    pub(super) is_sp: bool,
}

pub(super) struct LongCliqueCommon {
    pub(super) cid: u32,
    pub(super) activated: Vec<u32>,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VarAssign {
    Unfixed,
    Zero,
    One,
}

pub(super) struct SpProbeEngine {
    val: Vec<VarAssign>,
    pub(super) card_cons: Vec<CardCons>,
    lit_to_card: Vec<Vec<u32>>,
    w_cons: Vec<WeightedCons>,
    lit_to_w: Vec<Vec<u32>>,
    pub(super) disj_clauses: Vec<DisjClause>,
    cover_count: usize,
    has_long_cliques: bool,
    total_entries: usize,
    trail: Vec<u32>,
    popped_lits: Vec<u32>,
    w_undo: Vec<(u32, f64)>,
    long_hits: Vec<(u32, u32)>,
    queue: VecDeque<u32>,
    pub(super) build_work: usize,
    pub(super) work: usize,
}

impl SpProbeEngine {
    pub(super) fn build(st: &PresolveState<'_>, budget: Budget) -> Option<Self> {
        let n = st.num_vars();
        let m = st.active_rows.len();
        let mut build_work = 0usize;
        let mut row_buf: Vec<(usize, f64)> = Vec::new();
        let mut bin_buf: Vec<(usize, f64)> = Vec::new();

        let mut sp_clauses: Vec<DisjClause> = Vec::new();
        let mut has_probe_target = false;

        for i in 0..m {
            if i.is_multiple_of(8_192) && budget.is_time_exceeded() {
                return None;
            }
            if !st.active_rows[i] {
                continue;
            }
            let rlen = st.row_cols[i].len();
            build_work += rlen + 1;
            if build_work > MAX_BUILD_WORK {
                break;
            }
            if !(2..=MAX_CARD_ROW_LEN).contains(&rlen) {
                continue;
            }
            if st.is_eq_row(i, 1e-11)
                && let Some(lits) = extract_sp_eq_lits(st, i, &mut row_buf, &mut bin_buf)
            {
                if lits.len() <= MAX_PROBE_SP_LEN {
                    has_probe_target = true;
                }
                sp_clauses.push(DisjClause { lits, is_sp: true });
            } else if !has_probe_target
                && rlen <= MAX_PROBE_COVER_LEN
                && has_small_cover_row(st, i, &mut row_buf, &mut bin_buf)
            {
                has_probe_target = true;
            }
        }
        if !has_probe_target {
            crate::work::add(build_work.max(1) as u64);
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
            trail: Vec::with_capacity(256),
            popped_lits: Vec::with_capacity(256),
            w_undo: Vec::with_capacity(64),
            long_hits: Vec::new(),
            queue: VecDeque::with_capacity(256),
            build_work,
            work: 0,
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
        let m = st.active_rows.len();
        let n = st.num_vars();
        let mut ingest_work = 0usize;

        for i in 0..m {
            if i.is_multiple_of(8_192) && budget.is_time_exceeded() {
                return None;
            }
            if !st.active_rows[i] {
                continue;
            }
            let rlen = st.row_cols[i].len();
            if !(2..=MAX_IMPLICIT_CLIQUE_LEN).contains(&rlen) {
                continue;
            }
            ingest_work += rlen;
            if ingest_work > MAX_BUILD_WORK || self.at_capacity() {
                break;
            }
            let is_eq = st.is_eq_row(i, 1e-11);
            let has_rhs = st.row_rhs[i].is_finite();
            let has_lhs = st.row_lhs[i].is_finite();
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
        self.build_work += ingest_work;

        for &(c0, v0, c1, v1) in st
            .orig_conflicts
            .iter()
            .chain(&st.impl_conflicts)
            .chain(&st.clique_conflicts)
        {
            if self.at_capacity() {
                break;
            }
            if c0 != c1
                && c0 < n
                && c1 < n
                && is_unfixed_bin01_int(st, c0)
                && is_unfixed_bin01_int(st, c1)
            {
                let l0 = if v0 { lit_pos(c0) } else { lit_neg(c0) };
                let l1 = if v1 { lit_pos(c1) } else { lit_neg(c1) };
                self.push_card(vec![l0, l1], 1);
            }
        }
        Some(())
    }

    #[inline]
    fn at_capacity(&self) -> bool {
        self.card_cons.len() + self.w_cons.len() >= MAX_SP_CONSTRAINTS
            || self.total_entries >= MAX_SP_ENTRIES
    }

    fn push_card(&mut self, lits: Vec<u32>, cap: u32) {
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
            self.lit_to_card[l as usize].push(cid);
        }
        if cap == 1 && lits.len() > MAX_EAGER_CLIQUE_LEN {
            self.has_long_cliques = true;
        }
        self.total_entries += lits.len();
        self.card_cons.push(CardCons { lits, cap, ones: 0 });
    }

    fn push_weighted(&mut self, mut lits: Vec<(u32, f64)>, rhs: f64) {
        if self.at_capacity() || lits.len() < 2 {
            return;
        }
        lits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let sum_w: f64 = lits.iter().map(|&(_, w)| w).sum();
        if sum_w <= rhs {
            return;
        }
        let max_w = lits[0].1;
        let Ok(cid) = u32::try_from(self.w_cons.len()) else {
            return;
        };
        for &(l, _) in &lits {
            self.lit_to_w[l as usize].push(cid);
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
        if (max_w - min_w) <= 1e-8 * (1.0 + max_w) {
            let cap_f = ((rhs + tol) / min_w).floor();
            if cap_f >= 1.0 && cap_f < unfixed.len() as f64 {
                let cap = cap_f as u32;
                let mut lits = Vec::with_capacity(unfixed.len());
                for &(c, a_raw) in unfixed {
                    let a = sign * a_raw;
                    lits.push(if a > 0.0 { lit_pos(c) } else { lit_neg(c) });
                }
                if record_cover
                    && self.cover_count < MAX_COVER_CLAUSES
                    && (2..=MAX_PROBE_COVER_LEN).contains(&lits.len())
                    && u32::try_from(lits.len() - 1).ok() == Some(cap)
                {
                    let cover: Vec<u32> = lits.iter().map(|&l| l ^ 1).collect();
                    self.disj_clauses.push(DisjClause {
                        lits: cover,
                        is_sp: false,
                    });
                    self.cover_count += 1;
                }
                self.push_card(lits, cap);
            }
        } else if unfixed.len() <= MAX_WEIGHTED_ROW_LEN {
            let mut lits = Vec::with_capacity(unfixed.len());
            for &(c, a_raw) in unfixed {
                let a = sign * a_raw;
                lits.push((if a > 0.0 { lit_pos(c) } else { lit_neg(c) }, a.abs()));
            }
            self.push_weighted(lits, rhs + tol);
        }
    }

    #[inline]
    pub(super) fn lit_state(&self, lit: u32) -> i8 {
        match self.val[lit_col(lit)] {
            VarAssign::Unfixed => 0,
            VarAssign::Zero => {
                if lit_is_neg(lit) {
                    1
                } else {
                    -1
                }
            }
            VarAssign::One => {
                if lit_is_neg(lit) {
                    -1
                } else {
                    1
                }
            }
        }
    }

    #[inline]
    fn is_true_or_implicitly_forced(&self, lit: u32) -> bool {
        let st = self.lit_state(lit);
        if st == 1 {
            return true;
        }
        if st == -1 || !self.has_long_cliques {
            return false;
        }
        let neg = lit ^ 1;
        for &cid in &self.lit_to_card[neg as usize] {
            let c = &self.card_cons[cid as usize];
            if c.is_long_clique() && c.ones >= c.cap {
                return true;
            }
        }
        false
    }

    #[inline]
    fn assign_true(&mut self, lit: u32) -> bool {
        let col = lit_col(lit);
        let want = if lit_is_neg(lit) {
            VarAssign::Zero
        } else {
            VarAssign::One
        };
        let cur = self.val[col];
        if cur != VarAssign::Unfixed {
            return cur == want;
        }
        self.val[col] = want;
        self.trail.push(lit);
        self.queue.push_back(lit);
        true
    }

    fn propagate_queue(&mut self, speculative: bool, work_cap: usize) -> bool {
        while let Some(lit) = self.queue.pop_front() {
            if speculative {
                self.popped_lits.push(lit);
            }
            if !self.propagate_card_for_lit(lit, speculative) {
                self.queue.clear();
                return false;
            }
            if !self.propagate_weighted_for_lit(lit, speculative) {
                self.queue.clear();
                return false;
            }
            if self.work >= work_cap {
                self.queue.clear();
                return true;
            }
        }
        true
    }

    fn propagate_card_for_lit(&mut self, lit: u32, speculative: bool) -> bool {
        let card_len = self.lit_to_card[lit as usize].len();
        self.work += card_len + 1;
        let mut done_cards = 0usize;
        let mut ok = true;

        for idx in 0..card_len {
            let cid_u32 = self.lit_to_card[lit as usize][idx];
            let cid = cid_u32 as usize;
            self.card_cons[cid].ones += 1;
            done_cards += 1;
            let ones = self.card_cons[cid].ones;
            let cap = self.card_cons[cid].cap;
            if ones > cap {
                ok = false;
                break;
            }
            if ones == cap {
                if speculative && self.card_cons[cid].is_long_clique() {
                    self.long_hits.push((cid_u32, lit));
                    continue;
                }
                let len = self.card_cons[cid].lits.len();
                self.work += len;
                for k in 0..len {
                    let u = self.card_cons[cid].lits[k];
                    if self.lit_state(u) == 0 && !self.assign_true(u ^ 1) {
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
                let cid = self.lit_to_card[lit as usize][idx] as usize;
                self.card_cons[cid].ones -= 1;
            }
            self.popped_lits.pop();
        }
        ok
    }

    fn propagate_weighted_for_lit(&mut self, lit: u32, speculative: bool) -> bool {
        let w_len = self.lit_to_w[lit as usize].len();
        self.work += w_len;
        for idx in 0..w_len {
            let cid_u32 = self.lit_to_w[lit as usize][idx];
            let cid = cid_u32 as usize;
            let prev_sum = self.w_cons[cid].cur_sum;
            let mut w_lit = 0.0;
            for &(u, w) in &self.w_cons[cid].lits {
                if u == lit {
                    w_lit = w;
                    break;
                }
            }
            if speculative {
                self.w_undo.push((cid_u32, prev_sum));
            }
            let new_sum = prev_sum + w_lit;
            self.w_cons[cid].cur_sum = new_sum;
            let rhs = self.w_cons[cid].rhs;
            if new_sum > rhs {
                return false;
            }
            if new_sum + self.w_cons[cid].max_w > rhs {
                let len = self.w_cons[cid].lits.len();
                self.work += len;
                for k in 0..len {
                    let (u, w) = self.w_cons[cid].lits[k];
                    if new_sum + w <= rhs {
                        break;
                    }
                    if self.lit_state(u) == 0 && !self.assign_true(u ^ 1) {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn rollback_speculative(&mut self) {
        self.queue.clear();
        for &lit in self.popped_lits.iter().rev() {
            for &cid_u32 in &self.lit_to_card[lit as usize] {
                self.card_cons[cid_u32 as usize].ones -= 1;
            }
        }
        self.popped_lits.clear();
        for &(cid_u32, prev_sum) in self.w_undo.iter().rev() {
            self.w_cons[cid_u32 as usize].cur_sum = prev_sum;
        }
        self.w_undo.clear();
        for &lit in self.trail.iter().rev() {
            self.val[lit_col(lit)] = VarAssign::Unfixed;
        }
        self.trail.clear();
        self.long_hits.clear();
    }

    pub(super) fn probe_branch_and_intersect(
        &mut self,
        seed_lit: u32,
        work_cap: usize,
        common_lits: &mut Option<Vec<u32>>,
        common_long: &mut Option<Vec<LongCliqueCommon>>,
    ) -> bool {
        self.trail.clear();
        self.popped_lits.clear();
        self.w_undo.clear();
        self.long_hits.clear();
        self.queue.clear();

        let feasible = self.assign_true(seed_lit) && self.propagate_queue(true, work_cap);
        if feasible {
            if let Some(cur) = common_lits.as_mut() {
                cur.retain(|&u| self.is_true_or_implicitly_forced(u));
            } else {
                *common_lits = Some(self.trail.clone());
            }
            intersect_long_cliques(&self.long_hits, common_long);
        }
        self.rollback_speculative();
        feasible
    }

    pub(super) fn commit_lits(&mut self, lits: &[u32]) -> Result<Vec<u32>, ()> {
        self.trail.clear();
        self.popped_lits.clear();
        self.w_undo.clear();
        self.long_hits.clear();
        self.queue.clear();
        for &lit in lits {
            if !self.assign_true(lit) {
                return Err(());
            }
        }
        if !self.propagate_queue(false, usize::MAX) {
            return Err(());
        }
        Ok(std::mem::take(&mut self.trail))
    }
}

fn intersect_long_cliques(hits: &[(u32, u32)], common_long: &mut Option<Vec<LongCliqueCommon>>) {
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
