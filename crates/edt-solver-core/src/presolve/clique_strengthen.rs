//! Conflict-graph clique strengthening, conditional cardinality propagation,
//! and set-partitioning zero fixing.

use crate::budget::Budget;
use crate::conflict_graph::{
    BinLit, BinaryConflictGraph, ConflictScope, ImplicationWork, ImpliedFalseResult,
};
use crate::index::ColIdx;
use crate::lp::safe_dual::{add_directed, term_bound_down};
use crate::presolve::cliques::is_unfixed_bin01;
use crate::presolve::state::{PassResult, PresolveState, next_stamp};
use crate::presolve::{BOUND_TOL, MAX_EXPORTED_BINARY_CONFLICTS};
use std::collections::VecDeque;

const MAX_EXTRACT_WORK: usize = 4_000_000;
const INTERSECT_WORK_LIMIT: usize = 8_192;
const MAX_ADD_PER_ROW: usize = 64;
const MAX_TOTAL_ADDITIONS: usize = 32_768;
const MAX_STAGE3_WORK: usize = 4_000_000;
const MAX_EXTRACT_ROW_LEN: usize = 1_500;
const MAX_CARD_ROW_LEN: usize = 256;
const MAX_CARD_ROWS: usize = 100_000;
const MIN_BIN_COEFF: f64 = 1e-12;
const MIN_UNIFORM_CLIQUE_SCALE: f64 = 1e-6;
const MAX_PROBES: usize = 4_096;
const MAX_PROBE_WORK: usize = 2_000_000;
const MAX_HOPS: u8 = 4;
const HOP_WORK_LIMIT: usize = 2_048;
const MAX_CARD_WAVES: usize = 4;
const MAX_NEW_CONFLICTS: usize = 64_000;
const MAX_MULTIHOP_PER_PROBE: usize = 64;
const MAX_EXPAND_DEG: usize = 512;

struct CardRow {
    lits: Vec<(BinLit, f64)>,
    rhs_thresh: f64,
}

struct CardIndex {
    rows: Vec<CardRow>,
    lit_to_rows: Vec<Vec<u32>>,
}

impl CardIndex {
    fn new(num_lits: usize) -> Self {
        Self {
            rows: Vec::new(),
            lit_to_rows: vec![Vec::new(); num_lits],
        }
    }

    fn try_extract_side(
        &mut self,
        st: &PresolveState<'_>,
        graph: &BinaryConflictGraph,
        terms: &[(usize, f64)],
        raw_rhs: f64,
        graph_has_budget: bool,
    ) {
        if self.rows.len() >= MAX_CARD_ROWS
            || !(2..=MAX_EXTRACT_ROW_LEN).contains(&terms.len())
            || !raw_rhs.is_finite()
        {
            return;
        }
        let (mut rhs_hi, mut err_scale, mut lits) =
            (raw_rhs, add_directed(1.0, raw_rhs.abs(), true), Vec::new());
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
                let w = a.abs();
                if a < 0.0 {
                    rhs_hi = add_directed(rhs_hi, w, true);
                }
                err_scale = add_directed(err_scale, w, true);
                lits.push((BinLit::from_val(col, a > 0.0), w));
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
        let rhs_thresh = add_directed(rhs_hi, tol, true);
        if !tol.is_finite() || rhs_hi < -tol || !rhs_thresh.is_finite() {
            return;
        }
        let sum_w_lo = lits
            .iter()
            .fold(0.0_f64, |acc, &(_, w)| add_directed(acc, w, false));
        if sum_w_lo <= rhs_thresh {
            return;
        }
        lits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let len = lits.len();
        if graph_has_budget && add_directed(lits[len - 2].1, lits[len - 1].1, false) > rhs_thresh {
            let clique_lits: Vec<BinLit> = lits.iter().map(|&(l, _)| l).collect();
            if graph.has_clique_capacity(&clique_lits) {
                return;
            }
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

fn extract_uniform_clique(
    st: &PresolveState<'_>,
    terms: &[(usize, f64)],
    raw_rhs: f64,
) -> Option<(Vec<BinLit>, f64)> {
    if !raw_rhs.is_finite() || terms.len() < 2 {
        return None;
    }
    let (mut rhs_lo, mut rhs_hi, mut err_scale, mut weighted) =
        (raw_rhs, raw_rhs, raw_rhs.abs(), Vec::new());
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
            let w = a.abs();
            if a < 0.0 {
                rhs_lo = add_directed(rhs_lo, w, false);
                rhs_hi = add_directed(rhs_hi, w, true);
            }
            err_scale = add_directed(err_scale, w, true);
            weighted.push((w, BinLit::from_val(col, a > 0.0)));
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
    let tol = (1e-10 * s).min(1e-9);
    if s < MIN_UNIFORM_CLIQUE_SCALE
        || !s.is_finite()
        || (rhs_hi - s).abs() > tol
        || (rhs_lo - s).abs() > tol
        || err_scale > 1e6 * s
        || weighted.iter().any(|&(w, _)| (w - s).abs() > tol)
    {
        return None;
    }
    let mut lits: Vec<BinLit> = weighted.into_iter().map(|(_, l)| l).collect();
    lits.sort_unstable();
    Some((lits, s))
}

struct Stage1Data {
    graph: BinaryConflictGraph,
    card_index: CardIndex,
    sp_cliques: Vec<Vec<BinLit>>,
    mod_cliques: Vec<(usize, Vec<BinLit>)>,
}

pub(super) fn run_clique_strengthen_presolve(
    st: &mut PresolveState<'_>,
    budget: Budget,
) -> PassResult {
    let n = st.num_vars();
    if n < 2
        || (0..n).filter(|&j| is_unfixed_bin01(st, j)).count() < 2
        || !st.active_rows.iter().any(|&a| a)
    {
        return PassResult::Unchanged;
    }
    let Some(mut data) = build_stage1(st, budget) else {
        return PassResult::Unchanged;
    };
    data.graph.finalize(true);

    let mut changed = false;
    if !apply_forced_zeros(st, data.graph.forced_zero(), "presolve_clq_str_f0").fold(&mut changed) {
        return PassResult::Infeasible;
    }
    if budget.is_time_exceeded() {
        return PassResult::from_bool(changed);
    }
    let (failed_lits, new_conflicts) =
        propagate_conditional_cardinality(st, &data.graph, &data.card_index, budget);
    if !apply_forced_zeros(st, &failed_lits, "presolve_clq_str_failed").fold(&mut changed) {
        return PassResult::Infeasible;
    }

    let mut inserted_any = false;
    for &(u, v) in &new_conflicts {
        if is_unfixed_bin01(st, u.col()) && is_unfixed_bin01(st, v.col()) {
            inserted_any |= data.graph.add_conflict(u, v);
        }
    }
    if inserted_any {
        data.graph.finalize(true);
        if !apply_forced_zeros(st, data.graph.forced_zero(), "presolve_clq_str_cl2")
            .fold(&mut changed)
        {
            return PassResult::Infeasible;
        }
    }
    if !budget.is_time_exceeded() {
        let mut work = 0usize;
        if !apply_sp_fixings(st, &data.graph, &data.sp_cliques, budget, &mut work)
            .fold(&mut changed)
        {
            return PassResult::Infeasible;
        }
        if !budget.is_time_exceeded()
            && !strengthen_le_cliques(st, &data.graph, &mut data.mod_cliques, budget, &mut work)
                .fold(&mut changed)
        {
            return PassResult::Infeasible;
        }
        crate::work::add(work.max(1) as u64);
    }
    export_new_conflicts(st, &new_conflicts);
    PassResult::from_bool(changed)
}

fn build_stage1(st: &PresolveState<'_>, budget: Budget) -> Option<Stage1Data> {
    let mut graph = BinaryConflictGraph::new(st.num_vars(), ConflictScope::Global);
    let is_bin = |j: usize| is_unfixed_bin01(st, j);
    graph.ingest_binary_conflicts(&st.orig_conflicts, is_bin);
    graph.ingest_binary_conflicts(&st.impl_conflicts, is_bin);
    graph.ingest_binary_conflicts(&st.clique_conflicts, is_bin);

    let mut card_index = CardIndex::new(graph.num_lits);
    let (mut sp_cliques, mut mod_cliques) = (Vec::new(), Vec::new());
    let mut extract_work_rem = MAX_EXTRACT_WORK;
    let (mut pos_terms, mut neg_terms) = (Vec::new(), Vec::new());

    for i in 0..st.active_rows.len() {
        if i.is_multiple_of(4096) && budget.is_time_exceeded() {
            return None;
        }
        if !st.active_rows[i] {
            continue;
        }
        pos_terms.clear();
        pos_terms.extend(
            st.row_cols[i]
                .iter()
                .zip(&st.row_vals[i])
                .filter(|&(&j, &a)| !st.substituted[j] && a != 0.0)
                .map(|(&j, &a)| (j, a)),
        );
        if pos_terms.is_empty() || has_duplicate_col(&pos_terms) {
            continue;
        }
        let (has_rhs, has_lhs) = (st.row_rhs[i].is_finite(), st.row_lhs[i].is_finite());
        let row_span = if has_rhs && has_lhs {
            (st.row_rhs[i] - st.row_lhs[i]).abs()
        } else {
            f64::INFINITY
        };

        let mut process_side = |terms: &[(usize, f64)], raw_rhs: f64, has_other: bool| {
            let had_budget = extract_work_rem > 0;
            if had_budget {
                graph.extract_from_row_terms(
                    terms,
                    raw_rhs,
                    is_bin,
                    &st.lb,
                    &st.ub,
                    &mut extract_work_rem,
                );
            }
            card_index.try_extract_side(st, &graph, terms, raw_rhs, had_budget);
            if let Some((lits, scale)) = extract_uniform_clique(st, terms, raw_rhs) {
                let eq_tol = (1e-10 * scale).min(1e-9);
                if has_other && row_span <= eq_tol {
                    sp_cliques.push(lits);
                } else if !has_other {
                    mod_cliques.push((i, lits));
                }
            }
        };
        if has_rhs {
            process_side(&pos_terms, st.row_rhs[i], has_lhs);
        }
        if has_lhs {
            neg_terms.clear();
            neg_terms.extend(pos_terms.iter().map(|&(c, a)| (c, -a)));
            process_side(&neg_terms, -st.row_lhs[i], has_rhs);
        }
    }

    crate::work::add(MAX_EXTRACT_WORK.saturating_sub(extract_work_rem).max(1) as u64);
    if graph.is_empty() && card_index.rows.is_empty() && sp_cliques.is_empty() {
        return None;
    }
    Some(Stage1Data {
        graph,
        card_index,
        sp_cliques,
        mod_cliques,
    })
}

fn has_duplicate_col(terms: &[(usize, f64)]) -> bool {
    if terms.len() <= 1 || terms.windows(2).all(|w| w[0].0 < w[1].0) {
        return false;
    }
    let mut cols: Vec<usize> = terms.iter().map(|&(c, _)| c).collect();
    cols.sort_unstable();
    cols.windows(2).any(|w| w[0] == w[1])
}

// ---------- Stage 2: Conditional cardinality propagation ----------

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
    #[inline]
    fn is_false(&self, st: &PresolveState<'_>, lit: BinLit) -> bool {
        self.false_stamp[lit.index()] == self.cur_stamp || is_lit_fixed_val(st, lit, false)
    }

    #[inline]
    fn is_true(&self, st: &PresolveState<'_>, lit: BinLit) -> bool {
        self.false_stamp[lit.negated().index()] == self.cur_stamp || is_lit_fixed_val(st, lit, true)
    }

    #[inline]
    fn mark_false(&mut self, lit: BinLit) {
        self.false_stamp[lit.index()] = self.cur_stamp;
    }

    fn record_conflict(
        &mut self,
        st: &PresolveState<'_>,
        graph: &BinaryConflictGraph,
        p: BinLit,
        v: BinLit,
        label: &str,
    ) {
        if v.col() != p.col() && is_unfixed_bin01(st, v.col()) {
            if let Some(dbg) = st.debug_sol.as_ref() {
                let (a0, r0) = if p.val() { (1.0, 0.0) } else { (-1.0, -1.0) };
                let (a1, r1) = if v.val() { (1.0, 0.0) } else { (-1.0, -1.0) };
                dbg.check_le_cut(
                    &[ColIdx(p.col() as u32), ColIdx(v.col() as u32)],
                    &[a0, a1],
                    1.0 + r0 + r1,
                    label,
                );
            }
            if !graph.conflicts(p, v) {
                self.probe_conflicts.push((p, v));
            }
        }
    }
}

#[inline]
fn is_lit_fixed_val(st: &PresolveState<'_>, lit: BinLit, want_true: bool) -> bool {
    let col = lit.col();
    st.is_fixed(col) && ((st.fixed_val(col) > 0.5) == lit.val()) == want_true
}

fn propagate_conditional_cardinality(
    st: &PresolveState<'_>,
    graph: &BinaryConflictGraph,
    card_index: &CardIndex,
    budget: Budget,
) -> (Vec<BinLit>, Vec<(BinLit, BinLit)>) {
    let mut cands = Vec::new();
    for col in 0..st.num_vars() {
        if is_unfixed_bin01(st, col) {
            for lit in [BinLit::pos(col), BinLit::neg(col)] {
                let score = graph
                    .degree_hint(lit)
                    .saturating_add(card_index.lit_to_rows[lit.index()].len());
                if score > 0 {
                    cands.push((score, lit));
                }
            }
        }
    }
    if cands.is_empty() {
        return (Vec::new(), Vec::new());
    }
    cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut ps = ProbeState {
        false_stamp: vec![0; graph.num_lits],
        cur_stamp: 0,
        row_stamp: vec![0; card_index.rows.len()],
        cur_row_stamp: 0,
        impl_ws: ImplicationWork::new(graph.num_lits),
        newly_true: Vec::with_capacity(64),
        touched_rows: Vec::with_capacity(64),
        expand_queue: VecDeque::with_capacity(64),
        probe_conflicts: Vec::with_capacity(64),
        work: 0,
    };
    let (mut failed_lits, mut new_conflicts) = (Vec::new(), Vec::new());
    for (probe_idx, &(_, p)) in cands.iter().take(MAX_PROBES).enumerate() {
        if ps.work >= MAX_PROBE_WORK
            || new_conflicts.len() >= MAX_NEW_CONFLICTS
            || (probe_idx.is_multiple_of(64) && budget.is_time_exceeded())
        {
            break;
        }
        if probe_single_literal(st, graph, card_index, p, &mut ps)
            == ImpliedFalseResult::Contradiction
        {
            failed_lits.push(p);
        } else {
            let rem = MAX_NEW_CONFLICTS.saturating_sub(new_conflicts.len());
            new_conflicts.extend(ps.probe_conflicts.iter().copied().take(rem));
        }
    }
    crate::work::add(ps.work.max(1) as u64);
    failed_lits.sort_unstable();
    failed_lits.dedup();
    (failed_lits, new_conflicts)
}

fn probe_single_literal(
    st: &PresolveState<'_>,
    graph: &BinaryConflictGraph,
    card_index: &CardIndex,
    p: BinLit,
    ps: &mut ProbeState,
) -> ImpliedFalseResult {
    let res = graph.collect_implied_false(p, MAX_HOPS, HOP_WORK_LIMIT, &mut ps.impl_ws);
    ps.work += ps.impl_ws.implied_false().len().max(1);
    if res == ImpliedFalseResult::Contradiction {
        return ImpliedFalseResult::Contradiction;
    }

    next_stamp(&mut ps.cur_stamp, &mut ps.false_stamp);
    ps.newly_true.clear();
    ps.touched_rows.clear();
    ps.expand_queue.clear();
    ps.probe_conflicts.clear();

    let mut multihop = 0usize;
    for i in 0..ps.impl_ws.implied_false().len() {
        let f = ps.impl_ws.implied_false()[i];
        if ps.is_true(st, f) {
            return ImpliedFalseResult::Contradiction;
        }
        if !ps.is_false(st, f) {
            ps.mark_false(f);
            ps.newly_true.push(f.negated());
        }
        if multihop < MAX_MULTIHOP_PER_PROBE
            && f.col() != p.col()
            && is_unfixed_bin01(st, f.col())
            && !graph.conflicts(p, f)
        {
            ps.record_conflict(st, graph, p, f, "presolve_clique_multihop");
            multihop += 1;
        }
    }
    if card_index.rows.is_empty() {
        return ImpliedFalseResult::Consistent;
    }

    for _wave in 0..MAX_CARD_WAVES {
        if ps.newly_true.is_empty() || ps.work >= MAX_PROBE_WORK {
            break;
        }
        let rst = next_stamp(&mut ps.cur_row_stamp, &mut ps.row_stamp);
        ps.touched_rows.clear();
        for i in 0..ps.newly_true.len() {
            for &rid in &card_index.lit_to_rows[ps.newly_true[i].index()] {
                if ps.row_stamp[rid as usize] != rst {
                    ps.row_stamp[rid as usize] = rst;
                    ps.touched_rows.push(rid);
                }
            }
        }
        ps.newly_true.clear();
        if propagate_touched_rows(st, graph, card_index, p, ps) == ImpliedFalseResult::Contradiction
        {
            return ImpliedFalseResult::Contradiction;
        }
    }
    ImpliedFalseResult::Consistent
}

fn propagate_touched_rows(
    st: &PresolveState<'_>,
    graph: &BinaryConflictGraph,
    card_index: &CardIndex,
    p: BinLit,
    ps: &mut ProbeState,
) -> ImpliedFalseResult {
    for idx in 0..ps.touched_rows.len() {
        if ps.work >= MAX_PROBE_WORK {
            return ImpliedFalseResult::Consistent;
        }
        let row = &card_index.rows[ps.touched_rows[idx] as usize];
        ps.work += row.lits.len();

        let w_true_lo = row.lits.iter().fold(0.0_f64, |acc, &(l_k, w_k)| {
            if ps.is_true(st, l_k) {
                add_directed(acc, w_k, false)
            } else {
                acc
            }
        });
        if w_true_lo > row.rhs_thresh {
            return ImpliedFalseResult::Contradiction;
        }
        for &(l_j, w_j) in &row.lits {
            if add_directed(w_true_lo, w_j, false) <= row.rhs_thresh {
                break;
            }
            if !ps.is_true(st, l_j) && !ps.is_false(st, l_j) {
                ps.mark_false(l_j);
                ps.record_conflict(st, graph, p, l_j, "presolve_clique_card_prop");
                let t_new = l_j.negated();
                ps.newly_true.push(t_new);
                ps.expand_queue.push_back((t_new, 0));
            }
        }
        while let Some((t, depth)) = ps.expand_queue.pop_front() {
            if ps.work >= MAX_PROBE_WORK {
                ps.expand_queue.clear();
                return ImpliedFalseResult::Consistent;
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
                } else if !ps.is_false(st, v) {
                    ps.mark_false(v);
                    ps.record_conflict(st, graph, p, v, "presolve_clique_card_expand");
                    let next_t = v.negated();
                    ps.newly_true.push(next_t);
                    if depth == 0 {
                        ps.expand_queue.push_back((next_t, 1));
                    }
                }
            });
            if contradiction {
                ps.expand_queue.clear();
                return ImpliedFalseResult::Contradiction;
            }
        }
    }
    ImpliedFalseResult::Consistent
}

// ---------- Stage 3: Set-partitioning fixings & clique row strengthening ----------

enum FilteredClique {
    AllZero,
    HasOne,
    Infeasible,
}

fn filter_clique_lits(
    st: &PresolveState<'_>,
    orig: &[BinLit],
    out: &mut Vec<BinLit>,
) -> FilteredClique {
    out.clear();
    let mut fixed_ones = 0usize;
    for &u in orig {
        if st.substituted[u.col()] {
            continue;
        }
        if is_lit_fixed_val(st, u, true) {
            fixed_ones += 1;
            if fixed_ones >= 2 {
                return FilteredClique::Infeasible;
            }
        } else if !is_lit_fixed_val(st, u, false) && is_unfixed_bin01(st, u.col()) {
            out.push(u);
        }
    }
    if fixed_ones == 1 {
        FilteredClique::HasOne
    } else {
        FilteredClique::AllZero
    }
}

fn apply_sp_fixings(
    st: &mut PresolveState<'_>,
    graph: &BinaryConflictGraph,
    sp_cliques: &[Vec<BinLit>],
    budget: Budget,
    work: &mut usize,
) -> PassResult {
    let (mut changed, mut common, mut cur_lits) = (false, Vec::new(), Vec::new());
    for (idx, sp) in sp_cliques.iter().enumerate() {
        if *work >= MAX_STAGE3_WORK || (idx.is_multiple_of(512) && budget.is_time_exceeded()) {
            break;
        }
        let step = match filter_clique_lits(st, sp, &mut cur_lits) {
            FilteredClique::Infeasible => PassResult::Infeasible,
            FilteredClique::HasOne => apply_forced_zeros(st, &cur_lits, "presolve_clq_sp_one"),
            FilteredClique::AllZero if cur_lits.is_empty() => PassResult::Infeasible,
            FilteredClique::AllZero if cur_lits.len() == 1 => {
                fix_lit_zero(st, cur_lits[0].negated(), "presolve_clq_sp_unit")
            }
            FilteredClique::AllZero => {
                graph.intersect_conflicts(&cur_lits, INTERSECT_WORK_LIMIT, &mut common);
                *work += cur_lits.len() + common.len();
                if common.windows(2).any(|w| w[0].col() == w[1].col()) {
                    PassResult::Infeasible
                } else {
                    apply_forced_zeros(st, &common, "presolve_clq_sp_fix")
                }
            }
        };
        if !step.fold(&mut changed) {
            return PassResult::Infeasible;
        }
    }
    PassResult::from_bool(changed)
}

fn strengthen_le_cliques(
    st: &mut PresolveState<'_>,
    graph: &BinaryConflictGraph,
    mod_cliques: &mut [(usize, Vec<BinLit>)],
    budget: Budget,
    work: &mut usize,
) -> PassResult {
    mod_cliques.sort_unstable_by(|a, b| a.1.len().cmp(&b.1.len()).then_with(|| a.0.cmp(&b.0)));
    let (mut changed, mut total_additions) = (false, 0usize);
    let (mut common, mut cur_lits, mut cands) = (Vec::new(), Vec::new(), Vec::new());

    for (idx, (row, orig_lits)) in mod_cliques.iter().enumerate() {
        let row = *row;
        if *work >= MAX_STAGE3_WORK || (idx.is_multiple_of(512) && budget.is_time_exceeded()) {
            break;
        }
        if !st.active_rows[row] {
            continue;
        }
        match filter_clique_lits(st, orig_lits, &mut cur_lits) {
            FilteredClique::Infeasible => return PassResult::Infeasible,
            FilteredClique::HasOne => {
                if !apply_forced_zeros(st, &cur_lits, "presolve_clq_le_one").fold(&mut changed) {
                    return PassResult::Infeasible;
                }
                continue;
            }
            FilteredClique::AllZero if cur_lits.len() < 2 => continue,
            FilteredClique::AllZero => {}
        }
        graph.intersect_conflicts(&cur_lits, INTERSECT_WORK_LIMIT, &mut common);
        *work += cur_lits.len() + common.len();
        if common.windows(2).any(|w| w[0].col() == w[1].col()) {
            if !apply_forced_zeros(st, &cur_lits, "presolve_clq_le_comp").fold(&mut changed) {
                return PassResult::Infeasible;
            }
            continue;
        }
        if total_additions >= MAX_TOTAL_ADDITIONS || common.is_empty() {
            continue;
        }
        cands.clear();
        cands.extend(common.iter().copied().filter(|&v| {
            is_unfixed_bin01(st, v.col()) && !cur_lits.iter().any(|u| u.col() == v.col())
        }));
        if cands.is_empty() {
            continue;
        }
        cands.sort_unstable_by(|&a, &b| {
            graph
                .degree_hint(b)
                .cmp(&graph.degree_hint(a))
                .then_with(|| a.index().cmp(&b.index()))
        });

        let orig_len = cur_lits.len();
        let mut extended = cur_lits.clone();
        let max_add = MAX_ADD_PER_ROW.min(MAX_TOTAL_ADDITIONS.saturating_sub(total_additions));
        for &v in &cands {
            if extended.len() - orig_len >= max_add {
                break;
            }
            if !extended[orig_len..].iter().any(|u| u.col() == v.col()) {
                *work += extended.len() - orig_len;
                if extended[orig_len..].iter().all(|&u| graph.conflicts(v, u)) {
                    extended.push(v);
                }
            }
        }
        let added = extended.len() - orig_len;
        if added > 0 {
            extended.sort_unstable();
            let (mut cols, mut vals, mut rhs) = (
                Vec::with_capacity(extended.len()),
                Vec::with_capacity(extended.len()),
                1.0_f64,
            );
            for &l in &extended {
                cols.push(l.col());
                if l.is_neg() {
                    vals.push(-1.0);
                    rhs -= 1.0;
                } else {
                    vals.push(1.0);
                }
            }
            st.row_cols[row] = cols;
            st.row_vals[row] = vals;
            st.row_lhs[row] = f64::NEG_INFINITY;
            st.row_rhs[row] = rhs;
            st.check_row_paranoia(
                row,
                "presolve_clique_strengthen_le",
                "presolve_clique_strengthen_ge",
            );
            st.stats.coeffs_tightened += added;
            total_additions += added;
            changed = true;
        }
    }
    PassResult::from_bool(changed)
}

fn apply_forced_zeros(st: &mut PresolveState<'_>, lits: &[BinLit], label: &str) -> PassResult {
    let mut changed = false;
    for &lit in lits {
        if !fix_lit_zero(st, lit, label).fold(&mut changed) {
            return PassResult::Infeasible;
        }
    }
    PassResult::from_bool(changed)
}

fn fix_lit_zero(st: &mut PresolveState<'_>, lit: BinLit, label: &str) -> PassResult {
    let col = lit.col();
    if col >= st.num_vars() || st.substituted[col] {
        return PassResult::Unchanged;
    }
    let (nl, nu) = if lit.val() {
        (st.lb[col], st.ub[col].min(0.0))
    } else {
        (st.lb[col].max(1.0), st.ub[col])
    };
    if nl > nu + BOUND_TOL {
        return PassResult::Infeasible;
    }
    if (nl - st.lb[col]).abs() <= BOUND_TOL && (nu - st.ub[col]).abs() <= BOUND_TOL {
        return PassResult::Unchanged;
    }
    if let Some(dbg) = st.debug_sol.as_ref() {
        dbg.check_var_bound(ColIdx(col as u32), nl, nu, label);
    }
    st.lb[col] = nl;
    st.ub[col] = nu;
    st.stats.bounds_tightened += 1;
    PassResult::Changed
}

fn export_new_conflicts(st: &mut PresolveState<'_>, new_conflicts: &[(BinLit, BinLit)]) {
    if new_conflicts.is_empty() {
        return;
    }
    for &(u, v) in new_conflicts {
        if u.col() != v.col() && is_unfixed_bin01(st, u.col()) && is_unfixed_bin01(st, v.col()) {
            st.clique_conflicts.push(if u.col() < v.col() {
                (u.col(), u.val(), v.col(), v.val())
            } else {
                (v.col(), v.val(), u.col(), u.val())
            });
        }
    }
    st.clique_conflicts.sort_unstable();
    st.clique_conflicts.dedup();
    st.clique_conflicts.truncate(MAX_EXPORTED_BINARY_CONFLICTS);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::{LpConfig, LpProblem, LpStatus, solve_lp};
    use crate::paranoia::DebugSolution;
    use crate::presolve::{PresolveStatus, presolve_mip_with_options};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::solve::{SolveConfig, solve_mip};
    use crate::stats::SolveStatus;
    use crate::toggles::{Component, SolverToggles};

    struct Lcg(u64);
    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            self.0
        }
        fn next_usize(&mut self, bound: usize) -> usize {
            (self.next_u64() >> 16) as usize % bound
        }
        fn next_bool(&mut self) -> bool {
            (self.next_u64() & (1 << 32)) != 0
        }
    }

    fn bin(name: &str, obj: f64) -> Variable {
        Variable {
            name: name.into(),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj,
        }
    }
    fn le(name: &str, cols: Vec<u32>, vals: Vec<f64>, rhs: f64) -> ConstraintRow {
        ConstraintRow {
            name: name.into(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs,
            cols: cols.into_iter().map(ColIdx).collect(),
            vals,
        }
    }
    fn eq(name: &str, cols: Vec<u32>, vals: Vec<f64>, rhs: f64) -> ConstraintRow {
        ConstraintRow {
            name: name.into(),
            sense: RowSense::Eq,
            lhs: rhs,
            rhs,
            cols: cols.into_iter().map(ColIdx).collect(),
            vals,
        }
    }

    fn feasible_assignments_mip(prob: &MipProblem) -> Vec<u32> {
        let n = prob.num_vars();
        (0u32..(1u32 << n))
            .filter(|&mask| {
                prob.vars.iter().enumerate().take(n).all(|(j, var)| {
                    let x = f64::from((mask >> j) & 1);
                    x >= var.lb - 1e-6 && x <= var.ub + 1e-6
                }) && prob.rows.iter().all(|row| {
                    let act: f64 = row
                        .cols
                        .iter()
                        .zip(&row.vals)
                        .map(|(&c, &a)| a * f64::from((mask >> c.as_usize()) & 1))
                        .sum();
                    (!row.lhs.is_finite() || act >= row.lhs - 1e-6)
                        && (!row.rhs.is_finite() || act <= row.rhs + 1e-6)
                })
            })
            .collect()
    }

    fn feasible_assignments_state(st: &PresolveState<'_>) -> Vec<u32> {
        let n = st.num_vars();
        (0u32..(1u32 << n))
            .filter(|&mask| {
                (0..n).all(|j| {
                    let x = f64::from((mask >> j) & 1);
                    x >= st.lb[j] - 1e-6 && x <= st.ub[j] + 1e-6
                }) && (0..st.active_rows.len()).all(|i| {
                    !st.active_rows[i] || {
                        let act: f64 = st.row_cols[i]
                            .iter()
                            .zip(&st.row_vals[i])
                            .map(|(&c, &a)| a * f64::from((mask >> c) & 1))
                            .sum();
                        (!st.row_lhs[i].is_finite() || act >= st.row_lhs[i] - 1e-6)
                            && (!st.row_rhs[i].is_finite() || act <= st.row_rhs[i] + 1e-6)
                    }
                })
            })
            .collect()
    }

    fn lp_opt_val(prob: &MipProblem) -> f64 {
        let sol = solve_lp(&LpProblem::from_mip(prob, None, None), &LpConfig::default());
        assert_eq!(sol.status, LpStatus::Optimal);
        sol.obj_value
    }

    fn gen_random_binary_model(rng: &mut Lcg, seed: usize) -> MipProblem {
        let n = 5 + rng.next_usize(4);
        let vars: Vec<Variable> = (0..n).map(|j| bin(&format!("x{j}"), 1.0)).collect();
        let clique_rich = seed >= 200;
        let num_rows = if clique_rich {
            5 + rng.next_usize(6)
        } else {
            4 + rng.next_usize(7)
        };
        let mut rows = Vec::with_capacity(num_rows);
        for r in 0..num_rows {
            let kind = if clique_rich {
                match rng.next_usize(5) {
                    0..=2 => 0,
                    3 => 5,
                    _ => 4,
                }
            } else {
                rng.next_usize(6)
            };
            let max_len = if kind <= 1 { 2 } else { (n - 1).min(4) };
            let len = if kind <= 1 {
                2 + rng.next_usize(2)
            } else {
                2 + rng.next_usize(max_len.saturating_sub(1).max(1))
            };
            let mut cols: Vec<usize> = (0..n).collect();
            for k in 0..len {
                let swap = k + rng.next_usize(n - k);
                cols.swap(k, swap);
            }
            cols.truncate(len);
            cols.sort_unstable();
            let (mut vals, mut shift) = (Vec::with_capacity(len), 0.0_f64);
            for _ in 0..len {
                let w = if kind == 4 {
                    (1 + rng.next_usize(3)) as f64
                } else {
                    1.0
                };
                if rng.next_bool() {
                    vals.push(w);
                } else {
                    vals.push(-w);
                    shift -= w;
                }
            }
            let c_u32: Vec<u32> = cols.iter().map(|&c| c as u32).collect();
            rows.push(match kind {
                0 | 1 => le(&format!("c{r}"), c_u32, vals, 1.0 + shift),
                2 => eq(&format!("e{r}"), c_u32, vals, 1.0 + shift),
                3 => ConstraintRow {
                    name: format!("g{r}"),
                    sense: RowSense::Ge,
                    lhs: 1.0 - shift,
                    rhs: f64::INFINITY,
                    cols: cols.iter().map(|&c| ColIdx(c as u32)).collect(),
                    vals: vals.iter().map(|&v| -v).collect(),
                },
                4 => le(
                    &format!("p{r}"),
                    c_u32,
                    vals,
                    (2 + rng.next_usize(3)) as f64 + shift,
                ),
                _ => le(
                    &format!("k{r}"),
                    c_u32,
                    vals,
                    (1 + rng.next_usize(len.max(2) - 1)) as f64 + shift,
                ),
            });
        }
        MipProblem::new(
            format!("rand_clq_{seed}"),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn exhaustive_random_binary_models_preserve_feasible_set_and_fire() {
        let mut rng = Lcg(0xC110_57E4_2026_0001);
        let (mut fired_coeffs, mut fired_bounds, mut fired_infeas) = (0usize, 0usize, 0usize);
        for seed in 0..350usize {
            let prob = gen_random_binary_model(&mut rng, seed);
            let before = feasible_assignments_mip(&prob);
            let dbg = before.first().map(|&mask| {
                DebugSolution::new(
                    (0..prob.num_vars())
                        .map(|j| f64::from((mask >> j) & 1))
                        .collect(),
                    1e-6,
                )
            });
            let Ok(mut st) = PresolveState::init(&prob, dbg.as_ref()) else {
                assert_eq!(before, [] as [u32; 0]);
                continue;
            };
            match run_clique_strengthen_presolve(&mut st, Budget::unbounded()) {
                PassResult::Infeasible => {
                    assert_eq!(before, [] as [u32; 0]);
                    fired_infeas += 1;
                }
                PassResult::Changed | PassResult::Unchanged => {
                    assert_eq!(before, feasible_assignments_state(&st));
                    if st.stats.coeffs_tightened > 0 {
                        fired_coeffs += 1;
                    }
                    if st.stats.bounds_tightened > 0 {
                        fired_bounds += 1;
                    }
                }
            }
        }
        assert!(fired_coeffs >= 10 && fired_bounds + fired_infeas >= 10);
    }

    #[test]
    fn synthetic_triangle_clique_strengthens_lp_bound() {
        let prob = MipProblem::new(
            "triangle_clq".into(),
            "obj".into(),
            ObjSense::Maximize,
            0.0,
            vec![bin("x0", 10.0), bin("x1", 8.0), bin("x2", 5.0)],
            vec![
                le("r01", vec![0, 1], vec![1.0, 1.0], 1.0),
                le("r02", vec![0, 2], vec![1.0, 1.0], 1.0),
                le("r12", vec![1, 2], vec![1.0, 1.0], 1.0),
            ],
        );
        assert!((lp_opt_val(&prob) - 11.5).abs() < 1e-6);
        let dbg = DebugSolution::new(vec![1.0, 0.0, 0.0], 1e-6);
        let Ok(mut st) = PresolveState::init(&prob, Some(&dbg)) else {
            return;
        };
        assert_eq!(
            run_clique_strengthen_presolve(&mut st, Budget::unbounded()),
            PassResult::Changed
        );
        assert!(st.stats.coeffs_tightened >= 1);
        let pre = st.finalize();
        assert_eq!(pre.status, PresolveStatus::Reduced);
        assert!((lp_opt_val(&pre.reduced) - 10.0).abs() < 1e-6);
    }

    #[test]
    fn multihop_implication_and_conditional_cardinality_strengthen_lp() {
        let prob_mh = MipProblem::new(
            "multihop_clq".into(),
            "obj".into(),
            ObjSense::Maximize,
            0.0,
            vec![
                bin("x0", 10.0),
                bin("x1", 10.0),
                bin("x2", 10.0),
                bin("a", 0.0),
                bin("b", 0.0),
                bin("c", 0.0),
                bin("d", 0.0),
            ],
            vec![
                le("clq", vec![0, 1], vec![1.0, 1.0], 1.0),
                le("m0", vec![2, 3], vec![1.0, -1.0], 0.0),
                le("m1", vec![3, 4], vec![1.0, -1.0], 0.0),
                le("m2", vec![4, 0], vec![1.0, 1.0], 1.0),
                le("m3", vec![2, 5], vec![1.0, -1.0], 0.0),
                le("m4", vec![5, 6], vec![1.0, -1.0], 0.0),
                le("m5", vec![6, 1], vec![1.0, 1.0], 1.0),
            ],
        );
        assert!((lp_opt_val(&prob_mh) - 15.0).abs() < 1e-6);
        let dbg_mh = DebugSolution::new(vec![0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0], 1e-6);
        let Ok(mut st_mh) = PresolveState::init(&prob_mh, Some(&dbg_mh)) else {
            return;
        };
        assert_eq!(
            run_clique_strengthen_presolve(&mut st_mh, Budget::unbounded()),
            PassResult::Changed
        );
        assert!((lp_opt_val(&st_mh.finalize().reduced) - 10.0).abs() < 1e-6);

        let prob_card = MipProblem::new(
            "cond_card_clq".into(),
            "obj".into(),
            ObjSense::Maximize,
            0.0,
            vec![
                bin("x0", 10.0),
                bin("x1", 10.0),
                bin("x2", 10.0),
                bin("y0", 0.0),
                bin("y1", 0.0),
            ],
            vec![
                le("clq", vec![0, 1], vec![1.0, 1.0], 1.0),
                le("i0", vec![2, 3], vec![1.0, -1.0], 0.0),
                le("i1", vec![2, 4], vec![1.0, -1.0], 0.0),
                le("c0", vec![3, 4, 0], vec![1.0, 1.0, 1.0], 2.0),
                le("c1", vec![3, 4, 1], vec![1.0, 1.0, 1.0], 2.0),
            ],
        );
        assert!((lp_opt_val(&prob_card) - 17.5).abs() < 1e-6);
        let dbg_c = DebugSolution::new(vec![0.0, 0.0, 1.0, 1.0, 1.0], 1e-6);
        let Ok(mut st_c) = PresolveState::init(&prob_card, Some(&dbg_c)) else {
            return;
        };
        assert_eq!(
            run_clique_strengthen_presolve(&mut st_c, Budget::unbounded()),
            PassResult::Changed
        );
        assert!((lp_opt_val(&st_c.finalize().reduced) - 10.0).abs() < 1e-6);
    }

    #[test]
    fn catastrophic_cancellation_row_produces_no_false_conflicts_or_extensions() {
        for rhs in [0.0_f64, 1e-3] {
            let prob = MipProblem::new(
                "cancel_guard".into(),
                "obj".into(),
                ObjSense::Minimize,
                0.0,
                vec![
                    bin("x0", -1.0),
                    bin("x1", -1.0),
                    bin("x2", -1.0),
                    bin("x3", -1.0),
                ],
                vec![
                    le("cancel", vec![0, 1, 2], vec![1e9, -1e9, 5e-4], rhs),
                    le("clq", vec![0, 3], vec![1.0, 1.0], 1.0),
                    le("c23", vec![2, 3], vec![1.0, 1.0], 1.0),
                ],
            );
            let dbg = DebugSolution::new(vec![1.0, 1.0, 0.0, 0.0], 1e-6);
            let Ok(mut st) = PresolveState::init(&prob, Some(&dbg)) else {
                return;
            };
            assert_ne!(
                run_clique_strengthen_presolve(&mut st, Budget::unbounded()),
                PassResult::Infeasible
            );
            assert_eq!(st.row_cols[1].len(), 2);
            if rhs > 0.0 {
                assert!(feasible_assignments_state(&st).contains(&0b0111));
            }
        }
    }

    #[test]
    fn set_partitioning_eq1_zero_fixing_and_complementary_infeasibility() {
        let prob_sp = MipProblem::new(
            "sp_fix".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin("x0", 1.0), bin("x1", 2.0), bin("x2", -10.0)],
            vec![
                eq("sp", vec![0, 1], vec![1.0, 1.0], 1.0),
                le("c0", vec![2, 0], vec![1.0, 1.0], 1.0),
                le("c1", vec![2, 1], vec![1.0, 1.0], 1.0),
            ],
        );
        let dbg_sp = DebugSolution::new(vec![1.0, 0.0, 0.0], 1e-6);
        let Ok(mut st) = PresolveState::init(&prob_sp, Some(&dbg_sp)) else {
            return;
        };
        assert_eq!(
            run_clique_strengthen_presolve(&mut st, Budget::unbounded()),
            PassResult::Changed
        );
        assert!(st.is_fixed(2) && st.fixed_val(2).abs() < 1e-9);

        let prob_inf = MipProblem::new(
            "sp_comp_inf".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin("x0", 0.0), bin("x1", 0.0), bin("x2", 0.0)],
            vec![
                eq("sp", vec![0, 1], vec![1.0, 1.0], 1.0),
                le("c0", vec![2, 0], vec![1.0, 1.0], 1.0),
                le("c1", vec![2, 1], vec![1.0, 1.0], 1.0),
                le("c2", vec![2, 0], vec![-1.0, 1.0], 0.0),
                le("c3", vec![2, 1], vec![-1.0, 1.0], 0.0),
            ],
        );
        if let Ok(mut st_inf) = PresolveState::init(&prob_inf, None) {
            assert_eq!(
                run_clique_strengthen_presolve(&mut st_inf, Budget::unbounded()),
                PassResult::Infeasible
            );
        }

        let prob_le = MipProblem::new(
            "le_comp_fix".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin("x0", -5.0), bin("x1", -5.0), bin("x2", 1.0)],
            vec![
                le("clq", vec![0, 1], vec![1.0, 1.0], 1.0),
                le("c0", vec![2, 0], vec![1.0, 1.0], 1.0),
                le("c1", vec![2, 1], vec![1.0, 1.0], 1.0),
                le("c2", vec![2, 0], vec![-1.0, 1.0], 0.0),
                le("c3", vec![2, 1], vec![-1.0, 1.0], 0.0),
            ],
        );
        let dbg_le = DebugSolution::new(vec![0.0, 0.0, 0.0], 1e-6);
        if let Ok(mut st_le) = PresolveState::init(&prob_le, Some(&dbg_le)) {
            assert_eq!(
                run_clique_strengthen_presolve(&mut st_le, Budget::unbounded()),
                PassResult::Changed
            );
            assert!(st_le.is_fixed(0) && st_le.fixed_val(0).abs() < 1e-9);
            assert!(st_le.is_fixed(1) && st_le.fixed_val(1).abs() < 1e-9);
        }
    }

    #[test]
    fn paranoia_debug_solution_and_disable_toggle_ablation() {
        let prob = MipProblem::new(
            "toggle_ablation".into(),
            "obj".into(),
            ObjSense::Maximize,
            0.0,
            vec![
                bin("x0", 10.0),
                bin("x1", 9.0),
                bin("x2", 8.0),
                bin("y0", 1.0),
                bin("y1", 1.0),
            ],
            vec![
                le("clq", vec![0, 1], vec![1.0, 1.0], 1.0),
                le("i0", vec![2, 3], vec![1.0, -1.0], 0.0),
                le("i1", vec![2, 4], vec![1.0, -1.0], 0.0),
                le("c0", vec![3, 4, 0], vec![1.0, 1.0, 1.0], 2.0),
                le("c1", vec![3, 4, 1], vec![1.0, 1.0, 1.0], 2.0),
                le("cap", vec![3, 4, 0, 1], vec![1.0, 1.0, 1.0, 1.0], 2.0),
            ],
        );
        let dbg = DebugSolution::new(vec![1.0, 0.0, 0.0, 1.0, 0.0], 1e-6);
        assert!(
            presolve_mip_with_options(
                &prob,
                Some(&dbg),
                Budget::unbounded(),
                &SolverToggles::default()
            )
            .stats
            .passes
            .contains_key("clique_strengthen")
        );
        let toggles_off = SolverToggles::from_disable_csv("clique_strengthen")
            .ok()
            .unwrap_or_default();
        assert!(!toggles_off.is_enabled(Component::CliqueStrengthen));
        assert!(
            !presolve_mip_with_options(&prob, Some(&dbg), Budget::unbounded(), &toggles_off)
                .stats
                .passes
                .contains_key("clique_strengthen")
        );
        let out_on = solve_mip(&prob, &SolveConfig::default());
        let out_off = solve_mip(
            &prob,
            &SolveConfig {
                toggles: toggles_off,
                ..SolveConfig::default()
            },
        );
        assert_eq!(
            (out_on.stats.status, out_off.stats.status),
            (SolveStatus::Optimal, SolveStatus::Optimal)
        );
        assert!((out_on.stats.primal_bound.unwrap_or(f64::NAN) - 11.0).abs() < 1e-6);
        assert!((out_off.stats.primal_bound.unwrap_or(f64::NAN) - 11.0).abs() < 1e-6);
    }

    #[test]
    fn uniform_clique_rejects_tiny_scale_large_excess_and_tiny_ranged_rows() {
        let tiny_prob = MipProblem::new(
            "tiny_scale_non_clique".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![bin("x0", 1.0), bin("x1", 1.0), bin("x2", 1.0)],
            vec![
                le("tiny", vec![0, 1, 2], vec![7e-11, 7e-11, 7e-11], 1.5e-10),
                ConstraintRow {
                    name: "ranged_tiny".into(),
                    sense: RowSense::Le,
                    lhs: 0.0,
                    rhs: 1e-11,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1e-11, 1e-11],
                },
                le("c0", vec![2, 0], vec![1.0, 1.0], 1.0),
                le("c1", vec![2, 1], vec![1.0, 1.0], 1.0),
            ],
        );
        if let Ok(mut st_tiny) = PresolveState::init(&tiny_prob, None) {
            assert!(
                extract_uniform_clique(&st_tiny, &[(0, 7e-11), (1, 7e-11), (2, 7e-11)], 1.5e-10)
                    .is_none()
            );
            assert!(extract_uniform_clique(&st_tiny, &[(0, 1e-11), (1, 1e-11)], 1e-11).is_none());
            let _ = run_clique_strengthen_presolve(&mut st_tiny, Budget::unbounded());
            assert!(!st_tiny.is_fixed(2));
        }

        let large_prob = MipProblem::new(
            "large_scale_excess".into(),
            "obj".into(),
            ObjSense::Maximize,
            0.0,
            vec![
                bin("x0", 1.0),
                bin("x1", 10.0),
                bin("x2", 5.0),
                bin("x3", 1.0),
            ],
            vec![
                le(
                    "excess",
                    vec![0, 1, 3],
                    vec![1e8, 100_000_000.005, -1e8],
                    0.0,
                ),
                le("c20", vec![2, 0], vec![1.0, 1.0], 1.0),
                le("c21", vec![2, 1], vec![1.0, 1.0], 1.0),
                le("c23", vec![2, 3], vec![1.0, -1.0], 0.0),
            ],
        );
        if let Ok(mut st_large) = PresolveState::init(&large_prob, None) {
            assert!(
                extract_uniform_clique(
                    &st_large,
                    &[(0, 1e8), (1, 100_000_000.005), (3, -1e8)],
                    0.0
                )
                .is_none()
            );
            let _ = run_clique_strengthen_presolve(&mut st_large, Budget::unbounded());
            assert_eq!(st_large.row_cols[0], vec![0, 1, 3]);
            assert!(
                (st_large.row_vals[0][1] - 100_000_000.005).abs() < 1e-12
                    && st_large.row_rhs[0].abs() < 1e-12
            );
        }
    }
}
