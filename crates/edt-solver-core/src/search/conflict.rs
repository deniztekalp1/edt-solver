//! 2-watched binary & general-integer bound-disjunction conflict pool with subsumption filtering,
//! bounded aging/replacement, and VSIDS activity scores.

use crate::index::ColIdx;
use crate::problem::{MipProblem, VarType};
use crate::search::BOUND_TOL;
use crate::search::FEAS_TOL;
use crate::search::MAX_CONFLICT_CLAUSES;
use crate::search::conflict_trail::BoundDisjLit;
use crate::search::conflict_trail::{
    FbbtConflict, FbbtTrail, TrailEntry, TrailReason, explain_linear_infeasibility,
};
use crate::search::conflict_trail::{
    apply_unit_conflict, verify_clause_paranoia, verify_gen_clause_paranoia,
};
use crate::search::watched::{
    BinaryClauseIndex, LitSlots, bump_activity, clear_lit_slots, new_lit_slots, push_lit_slot,
    sort_evictable,
};

pub(super) use crate::search::conflict_trail::{
    ConflictModel, ConflictWorkspace, FarkasLearnResult, learn_conflict_from_node,
    learn_farkas_conflict,
};
pub(super) use crate::search::watched::{BinWatch, WatchEntry, WatchState};

pub(super) const MAX_CONFLICT_CLAUSE_LEN: usize = 24;
pub(super) const MAX_GEN_CLAUSES: usize = 512;
pub(super) const MAX_GEN_CLAUSE_LEN: usize = 16;
const PROTECTED_CLAUSE_LEN: usize = 3;

/// General-integer bound-disjunction nogood `\/_i (x[c_i] >= b_i  or  x[c_i] <= b_i)`.
#[derive(Debug, Clone)]
pub(super) struct GenClause {
    pub(super) lits: Vec<BoundDisjLit>,
    pub(super) activity: f64,
    pub(super) lbd: u16,
}

impl WatchState {
    /// Incrementally syncs watch lists from `store`, picking non-root-falsified watches.
    pub(super) fn sync_from(&mut self, store: &ConflictStore, root_lb: &[f64], root_ub: &[f64]) {
        self.sync_clauses(
            store.bin.epoch,
            store.num_cols(),
            &store.bin.clauses,
            (root_lb, root_ub),
        );
    }
}

/// Immutable-during-propagation clause store shared across serial and parallel propagators.
#[derive(Clone)]
pub(super) struct ConflictStore {
    bin: BinaryClauseIndex,
    gen_clauses: Vec<GenClause>,
    gen_col_clauses: LitSlots<usize>,
}

impl ConflictStore {
    fn new(num_cols: usize) -> Self {
        Self {
            bin: BinaryClauseIndex::new(num_cols),
            gen_clauses: Vec::new(),
            gen_col_clauses: new_lit_slots(num_cols),
        }
    }

    pub(super) fn num_cols(&self) -> usize {
        self.bin.num_cols()
    }
    pub(super) fn is_empty(&self) -> bool {
        self.bin.clauses.is_empty() && self.gen_clauses.is_empty()
    }
    pub(super) fn has_gen_clauses(&self) -> bool {
        !self.gen_clauses.is_empty()
    }
    #[inline]
    pub(super) fn clause(&self, cid: usize) -> &[(u32, bool)] {
        &self.bin.clauses[cid]
    }
    #[inline]
    pub(super) fn gen_clause(&self, gid: usize) -> &GenClause {
        &self.gen_clauses[gid]
    }
    #[inline]
    pub(super) fn bin_watches_for(&self, col: usize, fixed_val: bool) -> &[BinWatch] {
        self.bin.bin_watches_for(col, fixed_val)
    }
    #[inline]
    pub(super) fn gen_clauses_for(&self, col: usize, lb_increased: bool) -> &[usize] {
        self.gen_col_clauses
            .get(col)
            .map_or(&[], |slots| &slots[usize::from(lb_increased)])
    }
}

#[inline]
fn norm_activity(activity: &[f64], max_activity: f64, col: usize) -> f64 {
    if max_activity > 0.0 && col < activity.len() {
        activity[col] / max_activity
    } else {
        0.0
    }
}

/// Global pool of learned binary (2-watched) and general-integer bound-disjunction clauses
/// with subsumption filtering, bounded aging/replacement, and VSIDS activity scores.
pub(super) struct ConflictPool {
    store: ConflictStore,
    watches: WatchState,
    activity: Vec<f64>,
    pub(super) max_activity: f64,
    act_inc: f64,
    clause_act_inc: f64,
    gen_act_inc: f64,
    max_clauses: usize,
    max_gen_clauses: usize,
    total_learned: usize,
}

impl ConflictPool {
    pub(super) fn new(num_cols: usize) -> Self {
        Self::with_max_clauses(num_cols, MAX_CONFLICT_CLAUSES)
    }

    pub(super) fn with_max_clauses(num_cols: usize, max_clauses: usize) -> Self {
        let store = ConflictStore::new(num_cols);
        let mut watches = WatchState::new(num_cols);
        watches.epoch = store.bin.epoch;
        Self {
            store,
            watches,
            activity: vec![0.0; num_cols],
            max_activity: 0.0,
            act_inc: 1.0,
            clause_act_inc: 1.0,
            gen_act_inc: 1.0,
            max_clauses,
            max_gen_clauses: MAX_GEN_CLAUSES,
            total_learned: 0,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.store.bin.clauses.len()
    }
    pub(super) fn gen_len(&self) -> usize {
        self.store.gen_clauses.len()
    }
    pub(super) fn total_learned(&self) -> usize {
        self.total_learned
    }
    pub(super) fn max_clauses(&self) -> usize {
        self.max_clauses
    }
    pub(super) fn max_gen_clauses(&self) -> usize {
        self.max_gen_clauses
    }
    pub(super) fn epoch(&self) -> u64 {
        self.store.bin.epoch
    }
    pub(super) fn activity_view(&self) -> (f64, &[f64]) {
        (self.max_activity, &self.activity)
    }
    pub(super) fn activity_snapshot(&self) -> (f64, Vec<f64>) {
        (self.max_activity, self.activity.clone())
    }

    #[cfg(test)]
    pub(super) fn clause(&self, cid: usize) -> &[(u32, bool)] {
        &self.store.bin.clauses[cid]
    }

    pub(super) fn store(&self) -> &ConflictStore {
        &self.store
    }
    pub(super) fn split_mut(&mut self) -> (&ConflictStore, &mut WatchState) {
        (&self.store, &mut self.watches)
    }
    pub(super) fn normalized_activity(&self, col: usize) -> f64 {
        norm_activity(&self.activity, self.max_activity, col)
    }

    pub(super) fn bump_literals(&mut self, lits: &[(u32, bool)]) {
        for &(col, _) in lits {
            self.bump_col_raw(col as usize);
        }
        self.act_inc *= 1.05;
    }

    pub(super) fn bump_cols(&mut self, cols: &[u32]) {
        if !cols.is_empty() {
            for &col in cols {
                self.bump_col_raw(col as usize);
            }
            self.act_inc *= 1.05;
        }
    }

    fn bump_col_raw(&mut self, c: usize) {
        if c < self.activity.len() {
            let new_val = self.activity[c] + self.act_inc;
            self.max_activity = self.max_activity.max(new_val);
            if bump_activity(&mut self.activity, c, &mut self.act_inc) {
                self.max_activity *= 1e-100;
            }
        }
    }

    pub(super) fn bump_clause(&mut self, cid: usize) {
        if cid < self.store.bin.clauses.len() {
            let _ = bump_activity(
                &mut self.store.bin.clause_activity,
                cid,
                &mut self.clause_act_inc,
            );
            self.clause_act_inc *= 1.05;
        }
    }

    pub(super) fn bump_gen_clause(&mut self, gid: usize) {
        if let Some(cl) = self.store.gen_clauses.get_mut(gid) {
            cl.activity += self.gen_act_inc;
            if cl.activity > 1e100 {
                self.store
                    .gen_clauses
                    .iter_mut()
                    .for_each(|g| g.activity *= 1e-100);
                self.gen_act_inc *= 1e-100;
            }
            self.gen_act_inc *= 1.05;
        }
    }

    /// Re-syncs watch positions after global root bounds tighten so the Watch Invariant holds.
    pub(super) fn notify_root_fix(&mut self, _col: usize, root_lb: &[f64], root_ub: &[f64]) {
        if self.store.bin.clauses.is_empty() {
            return;
        }
        self.store.bin.epoch = self.store.bin.epoch.wrapping_add(1);
        self.watches.sync_from(&self.store, root_lb, root_ub);
    }

    pub(super) fn add_clause(&mut self, lits: Vec<(u32, bool)>) -> bool {
        if self.max_clauses == 0 {
            return false;
        }
        let Some(lits) = self
            .store
            .bin
            .normalize_clause(lits, MAX_CONFLICT_CLAUSE_LEN)
        else {
            return false;
        };
        if let Some(sub_cid) = self.store.bin.find_subsuming(&lits) {
            self.bump_literals(&lits);
            self.bump_clause(sub_cid);
            return false;
        }
        if self.store.bin.clauses.len() >= self.max_clauses {
            let (max_act, act) = (self.max_activity, &self.activity);
            let limits = (lits.len(), self.max_clauses, PROTECTED_CLAUSE_LEN);
            self.store
                .bin
                .compact(limits, &mut self.watches, &mut self.clause_act_inc, |c| {
                    norm_activity(act, max_act, c)
                });
            if self.store.bin.clauses.len() >= self.max_clauses {
                return false;
            }
        }
        self.bump_literals(&lits);
        let act = self.clause_act_inc;
        self.clause_act_inc *= 1.05;
        self.store.bin.push_clause(lits, act, &mut self.watches);
        self.total_learned = self.total_learned.saturating_add(1);
        true
    }

    pub(super) fn add_gen_clause(
        &mut self,
        reduced: &MipProblem,
        lits: Vec<BoundDisjLit>,
        lbd: u16,
    ) -> bool {
        if self.max_gen_clauses == 0
            || lits.len() < 2
            || lits.len() > MAX_GEN_CLAUSE_LEN
            || lits
                .iter()
                .any(|l| (l.col as usize) >= self.store.num_cols() || !l.bound.is_finite())
        {
            return false;
        }
        if let Some(bin_lits) = lits
            .iter()
            .map(|l| l.to_bin_nogood(reduced))
            .collect::<Option<Vec<_>>>()
        {
            return self.add_clause(bin_lits);
        }
        if let Some(dup_gid) = self.find_duplicate_gen_clause(&lits) {
            self.bump_gen_clause(dup_gid);
            return false;
        }
        if self.store.gen_clauses.len() >= self.max_gen_clauses {
            self.compact_gen_pool();
            if self.store.gen_clauses.len() >= self.max_gen_clauses {
                return false;
            }
        }
        let act = self.gen_act_inc;
        self.gen_act_inc *= 1.05;
        let lbd = lbd.max(1);
        self.push_gen_clause(GenClause {
            lits,
            activity: act,
            lbd,
        });
        self.total_learned = self.total_learned.saturating_add(1);
        true
    }

    fn push_gen_clause(&mut self, cl: GenClause) {
        let gid = self.store.gen_clauses.len();
        for lit in &cl.lits {
            push_lit_slot(
                &mut self.store.gen_col_clauses,
                (lit.col, !lit.is_lower),
                gid,
            );
        }
        self.store.gen_clauses.push(cl);
    }

    fn find_duplicate_gen_clause(&self, lits: &[BoundDisjLit]) -> Option<usize> {
        let first = lits.first()?;
        let slot = usize::from(!first.is_lower);
        self.store.gen_col_clauses[first.col as usize][slot]
            .iter()
            .copied()
            .find(|&gid| {
                let ex = &self.store.gen_clauses[gid].lits;
                ex.len() == lits.len()
                    && ex.iter().zip(lits).all(|(a, b)| {
                        a.col == b.col
                            && a.is_lower == b.is_lower
                            && (a.bound - b.bound).abs() <= BOUND_TOL
                    })
            })
    }

    fn compact_gen_pool(&mut self) {
        let clauses = &mut self.store.gen_clauses;
        if clauses.len() < self.max_gen_clauses {
            return;
        }
        for cl in clauses.iter_mut() {
            cl.activity *= 0.5;
        }
        self.gen_act_inc *= 0.5;
        let max_act = clauses.iter().map(|c| c.activity).fold(1e-12, f64::max);
        let mut order: Vec<(usize, f64, usize)> = clauses
            .iter()
            .enumerate()
            .map(|(gid, cl)| {
                let denom = (cl.lits.len() as f64) * f64::from(cl.lbd.max(1));
                (gid, (cl.activity / max_act) / denom, cl.lits.len())
            })
            .collect();
        sort_evictable(&mut order);
        let keep_n = (self.max_gen_clauses / 2).max(1);
        let mut kept: Vec<GenClause> = order
            .into_iter()
            .take(keep_n)
            .map(|(gid, _, _)| clauses[gid].clone())
            .collect();
        kept.sort_by_key(|a| a.lits.len());

        clauses.clear();
        clear_lit_slots(&mut self.store.gen_col_clauses);
        for cl in kept {
            self.push_gen_clause(cl);
        }
    }
}

const MAX_UIP_RESOLUTIONS: usize = 32;
const MAX_WORKING_CLAUSE_LEN: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum UipLearnResult {
    NoClause,
    ClauseAdded,
    UnitFixed,
    GlobalInfeasible,
}

fn explain_row_side(
    model: &ConflictModel<'_>,
    row_idx: usize,
    from_rhs: bool,
    root_bounds: (&[f64], &[f64]),
    cur_bounds: (&[f64], &[f64]),
    forced: Option<(usize, bool, f64)>,
) -> Option<Vec<BoundDisjLit>> {
    let lp = model.lp;
    let (sign, rhs) = if from_rhs {
        (1.0, lp.row_rhs[row_idx])
    } else {
        (-1.0, -lp.row_lhs[row_idx])
    };
    let iter = (lp.row_starts[row_idx]..lp.row_starts[row_idx + 1])
        .map(|pos| (lp.row_cols[pos], sign * lp.row_vals[pos]));
    explain_linear_infeasibility(model.reduced, iter, rhs, root_bounds, cur_bounds, forced)
}

fn build_initial_fbbt_conflict(
    model: &ConflictModel<'_>,
    store: &ConflictStore,
    root_bounds: (&[f64], &[f64]),
    node_bounds: (&[f64], &[f64]),
    conflict: FbbtConflict,
) -> Option<Vec<BoundDisjLit>> {
    match conflict {
        FbbtConflict::RowActivity { row_idx, from_rhs } => {
            explain_row_side(model, row_idx, from_rhs, root_bounds, node_bounds, None)
        }
        FbbtConflict::BinaryClause { cid } => Some(
            store
                .clause(cid)
                .iter()
                .map(|&(col, fv)| BoundDisjLit::from_bin_nogood(col, fv))
                .collect(),
        ),
        FbbtConflict::GenClause { gid } => Some(store.gen_clause(gid).lits.clone()),
        FbbtConflict::DirectBound | FbbtConflict::ObjectiveCutoff => None,
    }
}

/// Simplifies a bound-disjunction clause in place, dropping root-falsified literals and
/// merging duplicate `(col, is_lower)` literals to the weakest (most permissive) bound.
/// Returns `false` if the clause is tautological.
pub(super) fn simplify_bound_disj(
    reduced: &MipProblem,
    root_lb: &[f64],
    root_ub: &[f64],
    lits: &mut Vec<BoundDisjLit>,
) -> bool {
    lits.retain(|lit| !lit.is_falsified(root_lb, root_ub));
    if lits.iter().any(|lit| lit.is_satisfied(root_lb, root_ub)) {
        return false;
    }
    lits.sort_by(|a, b| {
        (a.col, a.is_lower)
            .cmp(&(b.col, b.is_lower))
            .then_with(|| a.bound.total_cmp(&b.bound))
    });
    lits.dedup_by(|cur, prev| {
        if prev.col == cur.col && prev.is_lower == cur.is_lower {
            prev.bound = if cur.is_lower {
                prev.bound.min(cur.bound)
            } else {
                prev.bound.max(cur.bound)
            };
            true
        } else {
            false
        }
    });
    !lits.windows(2).any(|pair| {
        if pair[0].col != pair[1].col || pair[0].is_lower || !pair[1].is_lower {
            return false;
        }
        let is_int = matches!(
            reduced.vars[pair[0].col as usize].var_type,
            VarType::Binary | VarType::Integer
        );
        pair[1].bound <= pair[0].bound + f64::from(is_int) + BOUND_TOL
    })
}

fn lit_falsify_info(
    reduced: &MipProblem,
    lit: BoundDisjLit,
    trail: &FbbtTrail,
) -> Option<(u32, bool)> {
    let c = lit.col as usize;
    if trail.is_levels_ready() && c < trail.lb_level.len() && lit.to_bin_nogood(reduced).is_some() {
        let (lvl, cut) = if lit.is_lower {
            (trail.ub_level[c], trail.ub_cutoff[c])
        } else {
            (trail.lb_level[c], trail.lb_cutoff[c])
        };
        if lvl > 0 {
            return Some((lvl, cut));
        }
    }
    trail
        .entries
        .iter()
        .find(|e| {
            e.col == lit.col
                && if lit.is_lower {
                    !e.is_lower && e.bound < lit.bound - FEAS_TOL
                } else {
                    e.is_lower && e.bound > lit.bound + FEAS_TOL
                }
        })
        .map(|e| (e.decision_level, e.from_cutoff))
}

fn clause_level_summary(
    reduced: &MipProblem,
    clause: &[BoundDisjLit],
    trail: &FbbtTrail,
) -> Option<(u32, usize, u16)> {
    let mut max_lvl = 0u32;
    let mut max_cnt = 0usize;
    let mut levels: Vec<u32> = Vec::with_capacity(clause.len());
    for &lit in clause {
        let (lvl, cutoff) = lit_falsify_info(reduced, lit, trail)?;
        if cutoff {
            return None;
        }
        match lvl.cmp(&max_lvl) {
            std::cmp::Ordering::Greater => (max_lvl, max_cnt) = (lvl, 1),
            std::cmp::Ordering::Equal => max_cnt += 1,
            std::cmp::Ordering::Less => {}
        }
        levels.push(lvl);
    }
    levels.sort_unstable();
    levels.dedup();
    Some((max_lvl, max_cnt, levels.len().min(u16::MAX as usize) as u16))
}

fn resolve_clause_reason<T: Copy>(
    cl: &[T],
    col: u32,
    col_of: impl Fn(T) -> u32,
    is_compl: impl Fn(T) -> bool,
    to_lit: impl Fn(T) -> BoundDisjLit,
) -> Option<Vec<BoundDisjLit>> {
    let mut out = Vec::with_capacity(cl.len().saturating_sub(1));
    let mut found_compl = false;
    for &item in cl {
        if col_of(item) == col {
            if !is_compl(item) {
                return None;
            }
            found_compl = true;
        } else {
            out.push(to_lit(item));
        }
    }
    found_compl.then_some(out)
}

fn explain_trail_entry(
    model: &ConflictModel<'_>,
    store: &ConflictStore,
    root_bounds: (&[f64], &[f64]),
    cur_bounds: (&[f64], &[f64]),
    lit: BoundDisjLit,
    e: TrailEntry,
) -> Option<Vec<BoundDisjLit>> {
    match e.reason {
        TrailReason::Decision | TrailReason::LocalCutoff | TrailReason::ObjectiveCutoff => None,
        TrailReason::BinaryClause(cid) => resolve_clause_reason(
            store.clause(cid),
            e.col,
            |(lc, _)| lc,
            |(_, fv)| {
                (fv && lit.is_lower && lit.bound >= 1.0 - BOUND_TOL)
                    || (!fv && !lit.is_lower && lit.bound <= BOUND_TOL)
            },
            |(lc, fv)| BoundDisjLit::from_bin_nogood(lc, fv),
        ),
        TrailReason::GenClause(gid) => resolve_clause_reason(
            &store.gen_clause(gid).lits,
            e.col,
            |gl| gl.col,
            |gl| {
                (lit.is_lower && !gl.is_lower && gl.bound < lit.bound - FEAS_TOL)
                    || (!lit.is_lower && gl.is_lower && lit.bound < gl.bound - FEAS_TOL)
            },
            |gl| gl,
        ),
        TrailReason::Row { row_idx, from_rhs } => explain_row_side(
            model,
            row_idx,
            from_rhs,
            root_bounds,
            cur_bounds,
            Some((e.col as usize, lit.is_lower, lit.bound)),
        ),
    }
}

fn find_relevant_clause_lit(clause: &[BoundDisjLit], e: TrailEntry) -> Option<usize> {
    clause.iter().position(|&lit| {
        lit.col == e.col
            && lit.is_lower != e.is_lower
            && if e.is_lower {
                e.bound > lit.bound + FEAS_TOL && e.prev_bound <= lit.bound + FEAS_TOL
            } else {
                e.bound < lit.bound - FEAS_TOL && e.prev_bound >= lit.bound - FEAS_TOL
            }
    })
}

/// Runs Achterberg 1-UIP backward resolution over `trail` starting from `clause`.
pub(super) fn resolve_to_1uip(
    model: &ConflictModel<'_>,
    store: &ConflictStore,
    root_bounds: (&[f64], &[f64]),
    node_bounds: (&[f64], &[f64]),
    trail: &FbbtTrail,
    mut clause: Vec<BoundDisjLit>,
) -> Option<(Vec<BoundDisjLit>, u16, Vec<u32>)> {
    let (rlb, rub) = root_bounds;
    if !simplify_bound_disj(model.reduced, rlb, rub, &mut clause) {
        return None;
    }
    if clause.is_empty() {
        return Some((clause, 0, Vec::new()));
    }
    let (mut max_lvl, mut max_cnt, mut lbd) = clause_level_summary(model.reduced, &clause, trail)?;

    let mut bumped: Vec<u32> = clause.iter().map(|l| l.col).collect();
    if max_cnt <= 1 || trail.entries.is_empty() {
        return Some((clause, lbd, bumped));
    }

    let (mut cur_lb, mut cur_ub) = (node_bounds.0.to_vec(), node_bounds.1.to_vec());
    let mut res_steps = 0usize;

    for e in trail.entries.iter().rev() {
        let c = e.col as usize;
        *if e.is_lower {
            &mut cur_lb[c]
        } else {
            &mut cur_ub[c]
        } = e.prev_bound;
        if max_cnt <= 1 || res_steps >= MAX_UIP_RESOLUTIONS {
            break;
        }
        if e.decision_level != max_lvl {
            continue;
        }
        let Some(pos) = find_relevant_clause_lit(&clause, *e) else {
            continue;
        };
        if e.from_cutoff
            || matches!(
                e.reason,
                TrailReason::LocalCutoff | TrailReason::ObjectiveCutoff
            )
        {
            return None;
        }
        if e.reason == TrailReason::Decision {
            continue;
        }
        let Some(reason_lits) = explain_trail_entry(
            model,
            store,
            root_bounds,
            (&cur_lb, &cur_ub),
            clause[pos],
            *e,
        ) else {
            continue;
        };
        if clause.len() + reason_lits.len() > MAX_WORKING_CLAUSE_LEN {
            continue;
        }
        bumped.push(e.col);
        bumped.extend(reason_lits.iter().map(|rl| rl.col));
        let mut next_clause = clause.clone();
        next_clause.swap_remove(pos);
        next_clause.extend(reason_lits);
        if !simplify_bound_disj(model.reduced, rlb, rub, &mut next_clause) {
            return None;
        }
        if next_clause.is_empty() {
            return Some((next_clause, 0, bumped));
        }
        (max_lvl, max_cnt, lbd) = clause_level_summary(model.reduced, &next_clause, trail)?;
        clause = next_clause;
        res_steps += 1;
    }

    Some((clause, lbd, bumped))
}

pub(super) fn commit_learned_disjunction(
    model: &ConflictModel<'_>,
    root_bounds: (&mut [f64], &mut [f64]),
    clause: Vec<BoundDisjLit>,
    lbd: u16,
    bumped: &[u32],
    conflicts: &mut ConflictPool,
    label: &str,
) -> UipLearnResult {
    let (root_lb, root_ub) = root_bounds;
    conflicts.bump_cols(bumped);
    if clause.is_empty() {
        return UipLearnResult::GlobalInfeasible;
    }
    if clause.len() == 1 {
        let lit = clause[0];
        let c = lit.col as usize;
        if let Some(bin_lit) = lit.to_bin_nogood(model.reduced) {
            apply_unit_conflict(model, bin_lit, root_lb, root_ub, label);
        } else {
            let (nl, nu) = if lit.is_lower {
                (root_lb[c].max(lit.bound), root_ub[c])
            } else {
                (root_lb[c], root_ub[c].min(lit.bound))
            };
            if let Some(dbg) = model.debug_sol {
                dbg.check_var_bound(ColIdx(model.map.reduced_to_orig[c] as u32), nl, nu, label);
            }
            if nl > nu + BOUND_TOL {
                return UipLearnResult::GlobalInfeasible;
            }
            (root_lb[c], root_ub[c]) = (nl, nu);
        }
        conflicts.notify_root_fix(c, root_lb, root_ub);
        return UipLearnResult::UnitFixed;
    }

    let added = if let Some(bin_lits) = clause
        .iter()
        .map(|l| l.to_bin_nogood(model.reduced))
        .collect::<Option<Vec<_>>>()
    {
        if bin_lits.len() > MAX_CONFLICT_CLAUSE_LEN {
            return UipLearnResult::NoClause;
        }
        verify_clause_paranoia(model, &bin_lits, label);
        conflicts.add_clause(bin_lits)
    } else {
        if clause.len() > MAX_GEN_CLAUSE_LEN {
            return UipLearnResult::NoClause;
        }
        verify_gen_clause_paranoia(model, &clause, label);
        conflicts.add_gen_clause(model.reduced, clause, lbd)
    };
    if added {
        UipLearnResult::ClauseAdded
    } else {
        UipLearnResult::NoClause
    }
}

/// Analyzes an FBBT node conflict using the recorded propagation trail and 1-UIP resolution.
pub(super) fn analyze_fbbt_uip_conflict(
    model: &ConflictModel<'_>,
    root_lb: &mut [f64],
    root_ub: &mut [f64],
    node_bounds: (&[f64], &[f64]),
    trail: &mut FbbtTrail,
    conflicts: &mut ConflictPool,
) -> UipLearnResult {
    let Some(conflict) = trail.conflict else {
        return UipLearnResult::NoClause;
    };
    crate::work::add(trail.entries.len().max(1) as u64);
    trail.materialize_levels(model.lp, conflicts.store());
    match conflict {
        FbbtConflict::BinaryClause { cid } => conflicts.bump_clause(cid),
        FbbtConflict::GenClause { gid } => conflicts.bump_gen_clause(gid),
        FbbtConflict::RowActivity { .. }
        | FbbtConflict::DirectBound
        | FbbtConflict::ObjectiveCutoff => {}
    }
    let Some(init) = build_initial_fbbt_conflict(
        model,
        conflicts.store(),
        (root_lb, root_ub),
        node_bounds,
        conflict,
    ) else {
        return UipLearnResult::NoClause;
    };
    let Some((clause, lbd, bumped)) = resolve_to_1uip(
        model,
        conflicts.store(),
        (root_lb, root_ub),
        node_bounds,
        trail,
        init,
    ) else {
        return UipLearnResult::NoClause;
    };
    commit_learned_disjunction(
        model,
        (root_lb, root_ub),
        clause,
        lbd,
        &bumped,
        conflicts,
        "fbbt_1uip_conflict",
    )
}

/// General-integer + 1-UIP Farkas conflict fallback when binary-only Farkas did not learn a clause.
pub(super) fn learn_farkas_uip_conflict(
    model: &ConflictModel<'_>,
    ws: &ConflictWorkspace,
    rhs: f64,
    root_bounds: (&mut [f64], &mut [f64]),
    node_bounds: (&[f64], &[f64]),
    trail: Option<&mut FbbtTrail>,
    conflicts: &mut ConflictPool,
) -> UipLearnResult {
    let (root_lb, root_ub) = root_bounds;
    let iter = ws.dense_terms();
    crate::work::add(iter.clone().count().max(1) as u64);
    let Some(mut init) = explain_linear_infeasibility(
        model.reduced,
        iter,
        rhs,
        (root_lb, root_ub),
        node_bounds,
        None,
    ) else {
        return UipLearnResult::NoClause;
    };
    if !simplify_bound_disj(model.reduced, root_lb, root_ub, &mut init) {
        return UipLearnResult::NoClause;
    }
    let (clause, lbd, bumped) = if let Some(tr) = trail {
        tr.materialize_levels(model.lp, conflicts.store());
        let Some(res) = resolve_to_1uip(
            model,
            conflicts.store(),
            (root_lb, root_ub),
            node_bounds,
            tr,
            init,
        ) else {
            return UipLearnResult::NoClause;
        };
        res
    } else {
        let b: Vec<u32> = init.iter().map(|l| l.col).collect();
        let lbd = init.len().min(u16::MAX as usize) as u16;
        (init, lbd, b)
    };
    commit_learned_disjunction(
        model,
        (root_lb, root_ub),
        clause,
        lbd,
        &bumped,
        conflicts,
        "farkas_1uip_conflict",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::lp::LpProblem;
    use crate::paranoia::DebugSolution;
    use crate::presolve::PresolveMap;
    use crate::problem::{ConstraintRow, ObjSense, RowSense, VarType, Variable};
    use crate::search::fbbt::FbbtWork;

    fn make_binary_row_mip(coeffs: &[f64], rhs: f64) -> (MipProblem, PresolveMap, LpProblem) {
        let n = coeffs.len();
        let vars: Vec<Variable> = (0..n)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -1.0,
            })
            .collect();
        let rows = vec![ConstraintRow {
            name: "r0".to_string(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs,
            cols: (0..n).map(|j| ColIdx(j as u32)).collect(),
            vals: coeffs.to_vec(),
        }];
        let reduced = MipProblem::new(
            "farkas_unit_test".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let map = PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: Vec::new(),
            postsolve_ops: Vec::new(),
        };
        let lp = LpProblem::from_mip(&reduced, None, None);
        (reduced, map, lp)
    }

    #[test]
    fn farkas_minimization_drops_redundant_literals_and_passes_paranoia() {
        let (reduced, map, lp) = make_binary_row_mip(&[10.0, 8.0, 3.0, 2.0, 1.0], 15.0);
        let dbg = DebugSolution::new(vec![1.0, 0.0, 1.0, 1.0, 0.0], 1e-6);
        let model = ConflictModel {
            reduced: &reduced,
            map: &map,
            lp: &lp,
            debug_sol: Some(&dbg),
        };
        let mut root_lb = vec![0.0; 5];
        let mut root_ub = vec![1.0; 5];
        let node_lb = vec![1.0; 5];
        let node_ub = vec![1.0; 5];
        let mut ws = ConflictWorkspace::new(&root_lb, &root_ub);
        let mut pool = ConflictPool::new(5);

        let res = learn_farkas_conflict(
            &model,
            &[(0, 1.0)],
            (&mut root_lb, &mut root_ub),
            (&node_lb, &node_ub),
            None,
            &mut ws,
            &mut pool,
        );
        assert_eq!(res, FarkasLearnResult::ClauseAdded);
        assert_eq!(pool.len(), 1);
        assert_eq!(pool.clause(0), &[(0, true), (1, true)]);
    }

    #[test]
    fn farkas_minimization_derives_unit_fixings_and_passes_paranoia() {
        let (reduced, map, lp) = make_binary_row_mip(&[10.0, 9.0, 2.0, 1.0], 7.0);
        let dbg = DebugSolution::new(vec![0.0, 0.0, 1.0, 1.0], 1e-6);
        let model = ConflictModel {
            reduced: &reduced,
            map: &map,
            lp: &lp,
            debug_sol: Some(&dbg),
        };
        let mut root_lb = vec![0.0; 4];
        let mut root_ub = vec![1.0; 4];
        let node_lb = vec![1.0; 4];
        let node_ub = vec![1.0; 4];
        let mut ws = ConflictWorkspace::new(&root_lb, &root_ub);
        let mut pool = ConflictPool::new(4);

        let res = learn_farkas_conflict(
            &model,
            &[(0, 1.0)],
            (&mut root_lb, &mut root_ub),
            (&node_lb, &node_ub),
            None,
            &mut ws,
            &mut pool,
        );
        assert_eq!(res, FarkasLearnResult::UnitFixed);
        assert_eq!(root_ub[0], 0.0);
        assert_eq!(root_ub[1], 0.0);
        assert_eq!(root_ub[2], 1.0);
        assert_eq!(root_ub[3], 1.0);
    }

    #[test]
    fn conflict_pool_subsumption_and_aging_retains_short_and_active_clauses() {
        let mut long_pool = ConflictPool::with_max_clauses(30, 8);
        let len24: Vec<(u32, bool)> = (0..24).map(|i| (i, true)).collect();
        let len25: Vec<(u32, bool)> = (0..25).map(|i| (i, true)).collect();
        assert!(long_pool.add_clause(len24));
        assert!(!long_pool.add_clause(len25));

        let mut pool = ConflictPool::with_max_clauses(20, 6);
        let c_bin = vec![(0, true), (1, true)];
        let c_tri = vec![(2, false), (3, true), (4, false)];
        assert!(pool.add_clause(c_bin.clone()));
        assert!(pool.add_clause(c_tri.clone()));

        assert!(!pool.add_clause(vec![(0, true), (1, true), (5, true), (6, false)]));
        assert_eq!(pool.len(), 2);

        let c_cold = vec![(5, true), (6, true), (7, true), (8, true), (9, true)];
        let c_mid1 = vec![(5, false), (6, true), (10, true), (11, true), (12, true)];
        let c_mid2 = vec![(6, false), (7, true), (13, true), (14, true), (15, true)];
        let c_hot = vec![
            (10, false),
            (11, false),
            (12, false),
            (13, false),
            (14, false),
        ];
        assert!(pool.add_clause(c_cold.clone()));
        assert!(pool.add_clause(c_mid1));
        assert!(pool.add_clause(c_mid2));
        assert!(pool.add_clause(c_hot.clone()));
        assert_eq!(pool.len(), 6);

        for _ in 0..8 {
            assert!(!pool.add_clause(vec![
                (10, false),
                (11, false),
                (12, false),
                (13, false),
                (14, false),
                (19, true),
            ]));
        }

        let c_new = vec![(15, false), (16, true), (17, true), (18, false)];
        assert!(pool.add_clause(c_new.clone()));
        assert!(pool.len() <= 6);

        let stored: Vec<&[(u32, bool)]> = (0..pool.len()).map(|i| pool.clause(i)).collect();
        assert!(stored.contains(&c_bin.as_slice()));
        assert!(stored.contains(&c_tri.as_slice()));
        assert!(stored.contains(&c_hot.as_slice()));
        assert!(stored.contains(&c_new.as_slice()));
        assert!(!stored.contains(&c_cold.as_slice()));

        let (reduced, _map, lp) = make_binary_row_mip(&[1.0; 20], 20.0);
        let mut fbbt = FbbtWork::new(lp.num_rows);
        let mut lb = vec![0.0; 20];
        let mut ub = vec![1.0; 20];
        assert!(fbbt.propagate_from_literals(
            &reduced,
            &lp,
            &mut lb,
            &mut ub,
            &[(0, true)],
            &mut pool
        ));
        assert_eq!(ub[1], 0.0, "c_bin must force x1 = 0 when x0 = 1");
    }

    #[test]
    fn total_learned_is_monotonic_across_compaction_and_counts_binary_and_gen_clauses() {
        let mut pool = ConflictPool::with_max_clauses(20, 4);
        assert_eq!(pool.total_learned(), 0);

        let bin_clauses = [
            vec![(0, true), (1, true), (2, true), (3, true)],
            vec![(0, false), (1, true), (4, true), (5, true)],
            vec![(2, false), (3, true), (6, true), (7, true)],
            vec![(4, false), (5, true), (8, true), (9, true)],
            vec![(6, false), (7, true), (10, true), (11, true)],
            vec![(8, false), (9, true), (12, true), (13, true)],
            vec![(10, false), (11, true), (14, true), (15, true)],
        ];
        for (i, cl) in bin_clauses.iter().enumerate() {
            assert!(pool.add_clause(cl.clone()));
            assert_eq!(pool.total_learned(), i + 1);
            assert!(pool.len() <= 4);
        }
        assert!(
            pool.len() < pool.total_learned(),
            "binary pool compaction must evict clauses without reducing total_learned"
        );
        let count_after_bin = pool.total_learned();
        assert!(!pool.add_clause(vec![(10, false), (11, true), (14, true), (15, true)]));
        assert_eq!(pool.total_learned(), count_after_bin);

        let vars: Vec<Variable> = (0..20)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: if j < 2 {
                    VarType::Binary
                } else {
                    VarType::Integer
                },
                lb: 0.0,
                ub: if j < 2 { 1.0 } else { 1000.0 },
                obj: 0.0,
            })
            .collect();
        let mip = MipProblem::new(
            "gen_total_learned_test".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            Vec::new(),
        );

        let bin_via_gen = vec![
            BoundDisjLit {
                col: 0,
                is_lower: false,
                bound: 0.0,
            },
            BoundDisjLit {
                col: 1,
                is_lower: true,
                bound: 1.0,
            },
        ];
        assert!(pool.add_gen_clause(&mip, bin_via_gen, 2));
        assert_eq!(pool.total_learned(), count_after_bin + 1);
        assert_eq!(pool.gen_len(), 0);

        let start_total = pool.total_learned();
        let n_gen = MAX_GEN_CLAUSES + 5;
        for k in 1..=n_gen {
            let lits = vec![
                BoundDisjLit {
                    col: 2,
                    is_lower: true,
                    bound: k as f64,
                },
                BoundDisjLit {
                    col: 3,
                    is_lower: false,
                    bound: (1000 - k) as f64,
                },
            ];
            assert!(pool.add_gen_clause(&mip, lits, 2));
            assert_eq!(pool.total_learned(), start_total + k);
        }
        assert!(
            pool.gen_len() < n_gen,
            "general pool compaction must evict clauses while total_learned stays monotonic"
        );
        let final_total = pool.total_learned();
        let dup_gen = vec![
            BoundDisjLit {
                col: 2,
                is_lower: true,
                bound: n_gen as f64,
            },
            BoundDisjLit {
                col: 3,
                is_lower: false,
                bound: (1000 - n_gen) as f64,
            },
        ];
        assert!(!pool.add_gen_clause(&mip, dup_gen, 2));
        assert_eq!(pool.total_learned(), final_total);
    }

    use crate::search::conflict_trail::apply_node_bounds_trailed;
    use crate::search::types::BoundChange;

    fn make_mip(
        vars: Vec<Variable>,
        rows: Vec<ConstraintRow>,
    ) -> (MipProblem, PresolveMap, LpProblem) {
        let n = vars.len();
        let reduced = MipProblem::new(
            "uip_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let map = PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: Vec::new(),
            postsolve_ops: Vec::new(),
        };
        let lp = LpProblem::from_mip(&reduced, None, None);
        (reduced, map, lp)
    }

    fn full_scan_propagate(clauses: &[Vec<(u32, bool)>], lb: &mut [f64], ub: &mut [f64]) -> bool {
        loop {
            let mut changed = false;
            for cl in clauses {
                let mut sat = false;
                let mut unass_cnt = 0usize;
                let mut unit = (0usize, false);
                for &(c_u32, fv) in cl {
                    let c = c_u32 as usize;
                    let is_one = lb[c] > 0.5;
                    let is_zero = ub[c] < 0.5;
                    if (fv && is_zero) || (!fv && is_one) {
                        sat = true;
                        break;
                    }
                    if !is_one && !is_zero {
                        unass_cnt += 1;
                        unit = (c, fv);
                    }
                }
                if sat || unass_cnt > 1 {
                    continue;
                }
                if unass_cnt == 0 {
                    return false;
                }
                let (uc, fv) = unit;
                if fv {
                    ub[uc] = 0.0;
                } else {
                    lb[uc] = 1.0;
                }
                if lb[uc] > ub[uc] + BOUND_TOL {
                    return false;
                }
                changed = true;
            }
            if !changed {
                break;
            }
        }
        true
    }

    #[test]
    fn watched_literals_propagate_unit_and_detect_conflict_identically_to_full_scan() {
        let n = 8usize;
        let vars: Vec<Variable> = (0..n)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 0.0,
            })
            .collect();
        let (reduced, _map, lp) = make_mip(vars, Vec::new());

        let clauses = vec![
            vec![(0, true), (1, false)],
            vec![(1, true), (2, true), (3, false)],
            vec![(0, true), (2, true), (3, true), (4, true)],
            vec![(3, true), (4, false), (5, true)],
            vec![(2, false), (5, true), (6, true), (7, false)],
            vec![(4, true), (6, true), (7, true)],
        ];
        let mut pool = ConflictPool::new(n);
        for cl in &clauses {
            assert!(pool.add_clause(cl.clone()));
        }
        let mut fbbt = FbbtWork::new(lp.num_rows);

        for v0 in 0u8..3 {
            for v2 in 0u8..3 {
                for v5 in 0u8..3 {
                    for v6 in 0u8..3 {
                        let mut lits = Vec::new();
                        for (col, val) in [(0u32, v0), (2, v2), (5, v5), (6, v6)] {
                            if val == 1 {
                                lits.push((col, false));
                            } else if val == 2 {
                                lits.push((col, true));
                            }
                        }
                        let mut lb_w = vec![0.0; n];
                        let mut ub_w = vec![1.0; n];
                        let ok_w = fbbt.propagate_from_literals(
                            &reduced, &lp, &mut lb_w, &mut ub_w, &lits, &mut pool,
                        );

                        let mut lb_ref = vec![0.0; n];
                        let mut ub_ref = vec![1.0; n];
                        for &(c, val) in &lits {
                            let b = if val { 1.0 } else { 0.0 };
                            lb_ref[c as usize] = b;
                            ub_ref[c as usize] = b;
                        }
                        let ok_ref = full_scan_propagate(&clauses, &mut lb_ref, &mut ub_ref);

                        assert_eq!(ok_w, ok_ref, "conflict mismatch for lits={lits:?}");
                        if ok_ref {
                            assert_eq!(lb_w, lb_ref, "lb mismatch for lits={lits:?}");
                            assert_eq!(ub_w, ub_ref, "ub mismatch for lits={lits:?}");
                        }
                    }
                }
            }
        }
    }

    fn le_row(name: &str, cols: &[u32], vals: &[f64], rhs: f64) -> ConstraintRow {
        ConstraintRow {
            name: name.into(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs,
            cols: cols.iter().map(|&c| ColIdx(c)).collect(),
            vals: vals.to_vec(),
        }
    }

    fn lb_change(col: u32, bound: f64) -> BoundChange {
        BoundChange {
            col,
            is_lower: true,
            bound,
            from_rc_fix: false,
        }
    }

    #[test]
    fn general_integer_bound_disjunction_learns_and_prunes_symmetric_branches_with_paranoia() {
        let vars: Vec<Variable> = (0..4)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Integer,
                lb: 0.0,
                ub: 5.0,
                obj: -1.0,
            })
            .collect();
        let rows = vec![
            le_row("r0", &[0, 1], &[1.0, -1.0], 0.0),
            le_row("r1", &[0, 2], &[1.0, -1.0], 0.0),
            le_row("r2", &[1, 2, 3], &[1.0, 1.0, 1.0], 5.0),
        ];
        let (reduced, map, lp) = make_mip(vars, rows);
        let dbg = DebugSolution::new(vec![1.0, 1.0, 1.0, 2.0], 1e-6);
        let model = ConflictModel {
            reduced: &reduced,
            map: &map,
            lp: &lp,
            debug_sol: Some(&dbg),
        };
        let (mut root_lb, mut root_ub) = (vec![0.0; 4], vec![5.0; 4]);
        let (mut node_lb, mut node_ub) = (vec![0.0; 4], vec![5.0; 4]);
        let mut pool = ConflictPool::new(4);
        let mut fbbt = FbbtWork::new(lp.num_rows);
        let changes = vec![lb_change(3, 2.0), lb_change(0, 2.0)];

        assert!(apply_node_bounds_trailed(
            &root_lb,
            &root_ub,
            &changes,
            &mut node_lb,
            &mut node_ub,
            &mut fbbt.trail,
        ));
        assert!(!fbbt.propagate_trailed(
            &reduced,
            &lp,
            &mut node_lb,
            &mut node_ub,
            &changes,
            &mut pool,
        ));

        let res = analyze_fbbt_uip_conflict(
            &model,
            &mut root_lb,
            &mut root_ub,
            (&node_lb, &node_ub),
            &mut fbbt.trail,
            &mut pool,
        );
        assert_eq!(res, UipLearnResult::ClauseAdded);
        assert_eq!(pool.gen_len(), 1);

        let empty_lp = LpProblem::from_mip(
            &MipProblem::new(
                "empty".into(),
                "obj".into(),
                ObjSense::Minimize,
                0.0,
                reduced.vars.clone(),
                Vec::new(),
            ),
            None,
            None,
        );
        let mut fbbt2 = FbbtWork::new(0);
        let (mut lb2, mut ub2) = (vec![0.0, 0.0, 0.0, 2.0], vec![5.0; 4]);
        assert!(fbbt2.propagate_from_changes(
            &reduced,
            &empty_lp,
            &mut lb2,
            &mut ub2,
            &[lb_change(3, 2.0)],
            &mut pool,
        ));
        assert!(
            ub2[0] <= 1.0 + BOUND_TOL,
            "expected x0 <= 1 from learned gen clause, got ub={}",
            ub2[0]
        );

        let (mut lb3, mut ub3) = (vec![2.0, 0.0, 0.0, 2.0], vec![5.0; 4]);
        assert!(
            !fbbt2.propagate_from_changes(
                &reduced, &empty_lp, &mut lb3, &mut ub3, &changes, &mut pool,
            )
        );
    }

    #[test]
    fn uip_resolution_resolves_propagated_chain_to_1uip_clause_and_passes_paranoia() {
        let vars: Vec<Variable> = (0..5)
            .map(|j| Variable {
                name: format!("v{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 0.0,
            })
            .collect();
        let rows = vec![
            le_row("r0", &[0, 1], &[1.0, -1.0], 0.0),
            le_row("r1", &[1, 2], &[1.0, -1.0], 0.0),
            le_row("r2", &[1, 3], &[1.0, -1.0], 0.0),
            le_row("r3", &[4, 2, 3], &[1.0, 1.0, 1.0], 2.0),
        ];
        let (reduced, map, lp) = make_mip(vars, rows);
        let dbg = DebugSolution::new(vec![0.0, 0.0, 1.0, 0.0, 1.0], 1e-6);
        let model = ConflictModel {
            reduced: &reduced,
            map: &map,
            lp: &lp,
            debug_sol: Some(&dbg),
        };
        let (mut root_lb, mut root_ub) = (vec![0.0; 5], vec![1.0; 5]);
        let (mut node_lb, mut node_ub) = (vec![0.0; 5], vec![1.0; 5]);
        let mut pool = ConflictPool::new(5);
        let mut fbbt = FbbtWork::new(lp.num_rows);
        let changes = vec![lb_change(4, 1.0), lb_change(0, 1.0)];

        assert!(apply_node_bounds_trailed(
            &root_lb,
            &root_ub,
            &changes,
            &mut node_lb,
            &mut node_ub,
            &mut fbbt.trail,
        ));
        assert!(!fbbt.propagate_trailed(
            &reduced,
            &lp,
            &mut node_lb,
            &mut node_ub,
            &changes,
            &mut pool,
        ));

        let res = analyze_fbbt_uip_conflict(
            &model,
            &mut root_lb,
            &mut root_ub,
            (&node_lb, &node_ub),
            &mut fbbt.trail,
            &mut pool,
        );
        assert_eq!(res, UipLearnResult::ClauseAdded);
        assert_eq!(pool.len(), 1);
        assert_eq!(
            pool.clause(0),
            &[(1, true), (4, true)],
            "expected 1-UIP clause !(x1=1 && y=1), got {:?}",
            pool.clause(0)
        );
        assert!(pool.normalized_activity(2) > 0.0);
        assert!(pool.normalized_activity(3) > 0.0);
    }
}
