//! Certified cardinality/packing row indexing and budgeted conditional propagation
//! for implication-driven clique strengthening (`ConflictScope::Global` only).

use std::collections::VecDeque;

use crate::budget::Budget;
use crate::conflict_graph::{
    BinLit, BinaryConflictGraph, ImplicationWork, ImpliedFalseResult, MAX_PAIRWISE_CLIQUE_LEN,
};
use crate::index::ColIdx;
use crate::lp::safe_dual::{add_directed, term_bound_down};
use crate::presolve::cliques::is_unfixed_bin01;
use crate::presolve::state::PresolveState;

const MAX_EXTRACT_ROW_LEN: usize = 1_500;
const MAX_CARD_ROW_LEN: usize = 256;
const MAX_CARD_ROWS: usize = 100_000;
const MIN_BIN_COEFF: f64 = 1e-12;
const MAX_PROBES: usize = 4_096;
const MAX_PROBE_WORK: usize = 2_000_000;
const MAX_HOPS: u8 = 4;
const HOP_WORK_LIMIT: usize = 2_048;
const MAX_CARD_WAVES: usize = 4;
const MAX_NEW_CONFLICTS: usize = 64_000;
const MAX_MULTIHOP_PER_PROBE: usize = 64;
const MAX_EXPAND_DEG: usize = 512;

/// Outward-rounded packing/cardinality row `sum w_k l_k <= rhs_thresh` with `w_k > 0`.
pub(super) struct CardRow {
    pub(super) lits: Vec<(BinLit, f64)>,
    pub(super) rhs_thresh: f64,
}

/// Inverted index from binary literals to certified cardinality/packing rows.
pub(super) struct CardIndex {
    pub(super) rows: Vec<CardRow>,
    pub(super) lit_to_rows: Vec<Vec<u32>>,
}

impl CardIndex {
    #[must_use]
    pub(super) fn new(num_lits: usize) -> Self {
        Self {
            rows: Vec::new(),
            lit_to_rows: vec![Vec::new(); num_lits],
        }
    }

    pub(super) fn try_extract_side(
        &mut self,
        st: &PresolveState<'_>,
        graph: &BinaryConflictGraph,
        terms: &[(usize, f64)],
        raw_rhs: f64,
        graph_has_budget: bool,
    ) {
        if self.rows.len() >= MAX_CARD_ROWS
            || terms.len() < 2
            || terms.len() > MAX_EXTRACT_ROW_LEN
            || !raw_rhs.is_finite()
        {
            return;
        }
        let mut rhs_hi = raw_rhs;
        let mut err_scale = add_directed(1.0, raw_rhs.abs(), true);
        let mut lits: Vec<(BinLit, f64)> = Vec::new();

        for &(col, a) in terms {
            if col >= st.num_vars() || !a.is_finite() {
                return;
            }
            if a == 0.0 {
                continue;
            }
            if a.abs() > MIN_BIN_COEFF && is_unfixed_bin01(st, col) {
                if lits.len() >= MAX_CARD_ROW_LEN {
                    return;
                }
                if a > 0.0 {
                    lits.push((BinLit::pos(col), a));
                    err_scale = add_directed(err_scale, a, true);
                } else {
                    let w = -a;
                    rhs_hi = add_directed(rhs_hi, w, true);
                    err_scale = add_directed(err_scale, w, true);
                    lits.push((BinLit::neg(col), w));
                }
            } else {
                let Some(lo) = term_bound_down(a, st.lb[col], st.ub[col]) else {
                    return;
                };
                rhs_hi = add_directed(rhs_hi, -lo, true);
                err_scale = add_directed(err_scale, lo.abs(), true);
            }
            if !rhs_hi.is_finite() || !err_scale.is_finite() {
                return;
            }
        }
        if lits.len() < 2 {
            return;
        }
        let tol = 1e-7 * add_directed(err_scale, rhs_hi.abs(), true);
        if !tol.is_finite() || rhs_hi < -tol {
            return;
        }
        let rhs_thresh = add_directed(rhs_hi, tol, true);
        if !rhs_thresh.is_finite() {
            return;
        }
        let mut sum_w_lo = 0.0_f64;
        for &(_, w) in &lits {
            sum_w_lo = add_directed(sum_w_lo, w, false);
        }
        if sum_w_lo <= rhs_thresh {
            return;
        }
        lits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        // Skip pure at-most-one rows already represented in `graph` unless `graph` is saturated.
        let len = lits.len();
        let is_pure_clique = add_directed(lits[len - 2].1, lits[len - 1].1, false) > rhs_thresh;
        if is_pure_clique
            && graph_has_budget
            && (len > MAX_PAIRWISE_CLIQUE_LEN
                || lits.iter().all(|&(l, _)| graph.adj[l.index()].len() < 500))
        {
            return;
        }

        let Ok(rid) = u32::try_from(self.rows.len()) else {
            return;
        };
        for &(lit, _) in &lits {
            self.lit_to_rows[lit.index()].push(rid);
        }
        self.rows.push(CardRow { lits, rhs_thresh });
    }
}

/// Certifies whether `sum a_j x_j <= raw_rhs` reduces (after exact interval folding of fixed
/// variables) to a pure-binary uniform at-most-one clique `sum_{l in C} s * l <= s` with `|C| >= 2`.
pub(super) fn extract_uniform_clique(
    st: &PresolveState<'_>,
    terms: &[(usize, f64)],
    raw_rhs: f64,
) -> Option<Vec<BinLit>> {
    if !raw_rhs.is_finite() || terms.len() < 2 {
        return None;
    }
    let mut rhs_lo = raw_rhs;
    let mut rhs_hi = raw_rhs;
    let mut err_scale = add_directed(1.0, raw_rhs.abs(), true);
    let mut weighted: Vec<(f64, BinLit)> = Vec::new();

    for &(col, a) in terms {
        if col >= st.num_vars() || !a.is_finite() {
            return None;
        }
        if st.is_fixed(col) {
            let lo = term_bound_down(a, st.lb[col], st.ub[col])?;
            let hi = -term_bound_down(-a, st.lb[col], st.ub[col])?;
            rhs_lo = add_directed(rhs_lo, -hi, false);
            rhs_hi = add_directed(rhs_hi, -lo, true);
            err_scale = add_directed(err_scale, lo.abs().max(hi.abs()), true);
        } else if a.abs() > MIN_BIN_COEFF && is_unfixed_bin01(st, col) {
            if a > 0.0 {
                weighted.push((a, BinLit::pos(col)));
                err_scale = add_directed(err_scale, a, true);
            } else {
                let w = -a;
                rhs_lo = add_directed(rhs_lo, w, false);
                rhs_hi = add_directed(rhs_hi, w, true);
                err_scale = add_directed(err_scale, w, true);
                weighted.push((w, BinLit::neg(col)));
            }
        } else {
            return None;
        }
        if !rhs_lo.is_finite() || !rhs_hi.is_finite() || !err_scale.is_finite() {
            return None;
        }
    }
    if weighted.len() < 2 {
        return None;
    }
    let s = weighted[0].0;
    if s <= MIN_BIN_COEFF || !s.is_finite() {
        return None;
    }
    let tol = 1e-10 * (1.0 + s);
    if (rhs_hi - s).abs() > tol
        || (rhs_lo - s).abs() > tol
        || err_scale > 1e6 * (1.0 + s)
        || weighted.iter().any(|&(w, _)| (w - s).abs() > tol)
    {
        return None;
    }
    let mut lits: Vec<BinLit> = weighted.into_iter().map(|(_, l)| l).collect();
    lits.sort_unstable();
    Some(lits)
}

pub(super) fn has_duplicate_col(terms: &[(usize, f64)]) -> bool {
    if terms.len() <= 1 || terms.windows(2).all(|w| w[0].0 < w[1].0) {
        return false;
    }
    let mut cols: Vec<usize> = terms.iter().map(|&(c, _)| c).collect();
    cols.sort_unstable();
    cols.windows(2).any(|w| w[0] == w[1])
}

/// Result of Stage 2 conditional cardinality propagation.
pub(super) struct CardPropOutput {
    pub(super) failed_lits: Vec<BinLit>,
    pub(super) new_conflicts: Vec<(BinLit, BinLit)>,
}

/// Reusable scratch buffers for conditional cardinality probing.
struct ProbeState {
    false_stamp: Vec<u32>,
    cur_stamp: u32,
    row_stamp: Vec<u32>,
    cur_row_stamp: u32,
    impl_ws: ImplicationWork,
    newly_true: Vec<BinLit>,
    touched_rows: Vec<u32>,
    expand_queue: VecDeque<(BinLit, u8)>,
    probe_conflicts: Vec<(BinLit, BinLit)>,
    work: usize,
}

impl ProbeState {
    fn new(num_lits: usize, num_card_rows: usize) -> Self {
        Self {
            false_stamp: vec![0; num_lits],
            cur_stamp: 0,
            row_stamp: vec![0; num_card_rows],
            cur_row_stamp: 0,
            impl_ws: ImplicationWork::new(num_lits),
            newly_true: Vec::with_capacity(64),
            touched_rows: Vec::with_capacity(64),
            expand_queue: VecDeque::with_capacity(64),
            probe_conflicts: Vec::with_capacity(64),
            work: 0,
        }
    }

    fn next_probe_stamp(&mut self) {
        self.cur_stamp = self.cur_stamp.wrapping_add(1);
        if self.cur_stamp == 0 {
            self.false_stamp.fill(0);
            self.cur_stamp = 1;
        }
        self.newly_true.clear();
        self.touched_rows.clear();
        self.expand_queue.clear();
        self.probe_conflicts.clear();
    }

    fn next_row_stamp(&mut self) {
        self.cur_row_stamp = self.cur_row_stamp.wrapping_add(1);
        if self.cur_row_stamp == 0 {
            self.row_stamp.fill(0);
            self.cur_row_stamp = 1;
        }
        self.touched_rows.clear();
    }

    #[inline]
    fn is_false(&self, st: &PresolveState<'_>, lit: BinLit) -> bool {
        self.false_stamp[lit.index()] == self.cur_stamp || is_lit_fixed_false(st, lit)
    }

    #[inline]
    fn is_true(&self, st: &PresolveState<'_>, lit: BinLit) -> bool {
        self.false_stamp[lit.negated().index()] == self.cur_stamp || is_lit_fixed_true(st, lit)
    }

    #[inline]
    fn mark_false(&mut self, lit: BinLit) {
        self.false_stamp[lit.index()] = self.cur_stamp;
    }
}

#[inline]
pub(super) fn is_lit_fixed_true(st: &PresolveState<'_>, lit: BinLit) -> bool {
    let col = lit.col();
    st.is_fixed(col) && (st.fixed_val(col) > 0.5) == lit.val()
}

#[inline]
pub(super) fn is_lit_fixed_false(st: &PresolveState<'_>, lit: BinLit) -> bool {
    let col = lit.col();
    st.is_fixed(col) && (st.fixed_val(col) > 0.5) != lit.val()
}

#[inline]
pub(super) fn check_conflict_paranoia(st: &PresolveState<'_>, u: BinLit, v: BinLit, label: &str) {
    if let Some(dbg) = st.debug_sol.as_ref() {
        let (a0, rhs0) = if u.val() { (1.0, 0.0) } else { (-1.0, -1.0) };
        let (a1, rhs1) = if v.val() { (1.0, 0.0) } else { (-1.0, -1.0) };
        dbg.check_le_cut(
            &[ColIdx(u.col() as u32), ColIdx(v.col() as u32)],
            &[a0, a1],
            1.0 + rhs0 + rhs1,
            label,
        );
    }
}

/// Stage 2: budgeted conditional cardinality propagation over `graph` + `card_index`.
#[must_use]
pub(super) fn propagate_conditional_cardinality(
    st: &PresolveState<'_>,
    graph: &BinaryConflictGraph,
    card_index: &CardIndex,
    budget: Budget,
) -> CardPropOutput {
    let mut cands: Vec<(usize, BinLit)> = Vec::new();
    for col in 0..st.num_vars() {
        if !is_unfixed_bin01(st, col) {
            continue;
        }
        for lit in [BinLit::pos(col), BinLit::neg(col)] {
            let score = graph
                .degree_hint(lit)
                .saturating_add(card_index.lit_to_rows[lit.index()].len());
            if score > 0 {
                cands.push((score, lit));
            }
        }
    }
    if cands.is_empty() {
        return CardPropOutput {
            failed_lits: Vec::new(),
            new_conflicts: Vec::new(),
        };
    }
    cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut ps = ProbeState::new(graph.num_lits, card_index.rows.len());
    let mut failed_lits: Vec<BinLit> = Vec::new();
    let mut new_conflicts: Vec<(BinLit, BinLit)> = Vec::new();

    for (probe_idx, &(_, p)) in cands.iter().take(MAX_PROBES).enumerate() {
        if ps.work >= MAX_PROBE_WORK
            || new_conflicts.len() >= MAX_NEW_CONFLICTS
            || (probe_idx.is_multiple_of(64) && budget.is_time_exceeded())
        {
            break;
        }
        if probe_single_literal(st, graph, card_index, p, &mut ps) {
            failed_lits.push(p);
        } else {
            let rem = MAX_NEW_CONFLICTS.saturating_sub(new_conflicts.len());
            new_conflicts.extend(ps.probe_conflicts.iter().copied().take(rem));
        }
    }
    crate::work::add(ps.work.max(1) as u64);

    failed_lits.sort_unstable();
    failed_lits.dedup();
    CardPropOutput {
        failed_lits,
        new_conflicts,
    }
}

/// Probes `p = 1`. Returns `true` if `p = 1` leads to a global contradiction (`p = 0`).
fn probe_single_literal(
    st: &PresolveState<'_>,
    graph: &BinaryConflictGraph,
    card_index: &CardIndex,
    p: BinLit,
    ps: &mut ProbeState,
) -> bool {
    let res = graph.collect_implied_false(p, MAX_HOPS, HOP_WORK_LIMIT, &mut ps.impl_ws);
    ps.work += ps.impl_ws.implied_false().len().max(1);
    if res == ImpliedFalseResult::Contradiction {
        return true;
    }

    ps.next_probe_stamp();
    let mut multihop_recorded = 0usize;
    for i in 0..ps.impl_ws.implied_false().len() {
        let f = ps.impl_ws.implied_false()[i];
        if ps.is_true(st, f) {
            return true;
        }
        if !ps.is_false(st, f) {
            ps.mark_false(f);
            ps.newly_true.push(f.negated());
        }
        if f.col() != p.col()
            && multihop_recorded < MAX_MULTIHOP_PER_PROBE
            && is_unfixed_bin01(st, f.col())
            && !graph.conflicts(p, f)
        {
            check_conflict_paranoia(st, p, f, "presolve_clique_multihop");
            ps.probe_conflicts.push((p, f));
            multihop_recorded += 1;
        }
    }

    if card_index.rows.is_empty() {
        return false;
    }

    for _wave in 0..MAX_CARD_WAVES {
        if ps.newly_true.is_empty() || ps.work >= MAX_PROBE_WORK {
            break;
        }
        ps.next_row_stamp();
        for i in 0..ps.newly_true.len() {
            let t = ps.newly_true[i];
            for &rid in &card_index.lit_to_rows[t.index()] {
                let r_idx = rid as usize;
                if ps.row_stamp[r_idx] != ps.cur_row_stamp {
                    ps.row_stamp[r_idx] = ps.cur_row_stamp;
                    ps.touched_rows.push(rid);
                }
            }
        }
        ps.newly_true.clear();

        if propagate_touched_rows(st, graph, card_index, p, ps) {
            return true;
        }
    }
    false
}

/// Evaluates all touched cardinality rows for the current wave and expands newly deduced
/// literals through `graph`. Returns `true` on contradiction (`p = 0`).
fn propagate_touched_rows(
    st: &PresolveState<'_>,
    graph: &BinaryConflictGraph,
    card_index: &CardIndex,
    p: BinLit,
    ps: &mut ProbeState,
) -> bool {
    for idx in 0..ps.touched_rows.len() {
        if ps.work >= MAX_PROBE_WORK {
            return false;
        }
        let rid = ps.touched_rows[idx] as usize;
        let row = &card_index.rows[rid];
        ps.work += row.lits.len();

        let mut w_true_lo = 0.0_f64;
        for &(l_k, w_k) in &row.lits {
            if ps.is_true(st, l_k) {
                w_true_lo = add_directed(w_true_lo, w_k, false);
            }
        }
        if w_true_lo > row.rhs_thresh {
            return true;
        }

        for &(l_j, w_j) in &row.lits {
            if add_directed(w_true_lo, w_j, false) <= row.rhs_thresh {
                break;
            }
            if ps.is_true(st, l_j) || ps.is_false(st, l_j) {
                continue;
            }
            ps.mark_false(l_j);
            if l_j.col() != p.col() && is_unfixed_bin01(st, l_j.col()) {
                check_conflict_paranoia(st, p, l_j, "presolve_clique_card_prop");
                if !graph.conflicts(p, l_j) {
                    ps.probe_conflicts.push((p, l_j));
                }
            }
            let t_new = l_j.negated();
            ps.newly_true.push(t_new);
            ps.expand_queue.push_back((t_new, 0));
        }

        if expand_newly_true(st, graph, p, ps) {
            return true;
        }
    }
    false
}

/// Expands literals newly forced TRUE by cardinality propagation through `graph` conflicts.
fn expand_newly_true(
    st: &PresolveState<'_>,
    graph: &BinaryConflictGraph,
    p: BinLit,
    ps: &mut ProbeState,
) -> bool {
    while let Some((t, depth)) = ps.expand_queue.pop_front() {
        if ps.work >= MAX_PROBE_WORK {
            ps.expand_queue.clear();
            return false;
        }
        if graph.degree_hint(t) > MAX_EXPAND_DEG {
            continue;
        }
        let mut contradiction = false;
        graph.for_each_conflict(t, |v| {
            ps.work += 1;
            if contradiction {
                return;
            }
            if v == p || ps.is_true(st, v) {
                contradiction = true;
                return;
            }
            if !ps.is_false(st, v) {
                ps.mark_false(v);
                if v.col() != p.col() && is_unfixed_bin01(st, v.col()) {
                    check_conflict_paranoia(st, p, v, "presolve_clique_card_expand");
                    if !graph.conflicts(p, v) {
                        ps.probe_conflicts.push((p, v));
                    }
                }
                let next_t = v.negated();
                ps.newly_true.push(next_t);
                if depth == 0 {
                    ps.expand_queue.push_back((next_t, 1));
                }
            }
        });
        if contradiction {
            ps.expand_queue.clear();
            return true;
        }
    }
    false
}
