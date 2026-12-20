//! 2-watched binary clause and general-integer bound-disjunction unit propagation for `FbbtWork`.

use crate::lp::LpProblem;
use crate::problem::{MipProblem, VarType};
use crate::search::BOUND_TOL;
use crate::search::conflict::{ConflictStore, WatchEntry, WatchState};
use crate::search::conflict_trail::{BoundDisjLit, FbbtConflict, TrailEntry, TrailReason};
use crate::search::fbbt::{FbbtWork, ProbePropOutcome, QueueOpts};

impl FbbtWork {
    pub(super) fn apply_bin_unit(
        &mut self,
        lp: &LpProblem,
        store: &ConflictStore,
        bounds: (&mut [f64], &mut [f64]),
        unit: (usize, bool, usize),
        opts: QueueOpts<'_>,
    ) -> bool {
        let (lb, ub) = bounds;
        let (uc, forbid_val, cid) = unit;
        let record_trail = opts.record_trail;
        let (prev, is_lower, new_bnd) = if forbid_val {
            let p = ub[uc];
            ub[uc] = 0.0;
            (p, false, 0.0)
        } else {
            let p = lb[uc];
            lb[uc] = 1.0;
            (p, true, 1.0)
        };
        if lb[uc] > ub[uc] + BOUND_TOL {
            if record_trail {
                if is_lower {
                    lb[uc] = prev;
                } else {
                    ub[uc] = prev;
                }
                self.trail.conflict = Some(FbbtConflict::BinaryClause { cid });
            }
            return false;
        }
        if record_trail {
            self.trail.push(TrailEntry {
                col: uc as u32,
                is_lower,
                bound: new_bnd,
                prev_bound: prev,
                decision_level: 0,
                from_cutoff: false,
                reason: TrailReason::BinaryClause(cid),
            });
        }
        self.record_obj_col_touch(opts.obj_prop, uc, is_lower);
        self.fixed_bin_queue.push_back(uc);
        if store.has_gen_clauses() {
            self.bound_change_queue.push_back((uc, is_lower));
        }
        self.enqueue_col_rows(lp, uc, None);
        true
    }

    fn propagate_long_watches(
        &mut self,
        lp: &LpProblem,
        bounds: (&mut [f64], &mut [f64]),
        pool: (&ConflictStore, &mut WatchState),
        lit: (usize, bool),
        opts: QueueOpts<'_>,
    ) -> ProbePropOutcome {
        let (lb, ub) = bounds;
        let (store, watches) = pool;
        let (c, fixed_val) = lit;
        let slot = usize::from(fixed_val);
        if c >= watches.watches.len() || watches.watches[c][slot].is_empty() {
            return ProbePropOutcome::Feasible { tightened: false };
        }
        let mut wlist = std::mem::take(&mut watches.watches[c][slot]);
        let (mut i, mut j, mut conflict, mut tightened) = (0usize, 0usize, false, false);
        let mut work = 0u64;

        while i < wlist.len() {
            let mut w = wlist[i];
            i += 1;
            work = work.saturating_add(1);
            let (bc, bf) = (w.blocker.0 as usize, w.blocker.1);
            if (bf && ub[bc] < 0.5) || (!bf && lb[bc] > 0.5) {
                wlist[j] = w;
                j += 1;
                continue;
            }
            let cid = w.cid as usize;
            let clause = store.clause(cid);
            let (p0, p1) = watches.watch_pos[cid];
            let (self_is_p0, other_pos) = if clause[p0 as usize] == (c as u32, fixed_val) {
                (true, p1)
            } else {
                (false, p0)
            };
            let other = clause[other_pos as usize];
            let (oc, of) = (other.0 as usize, other.1);
            if (of && ub[oc] < 0.5) || (!of && lb[oc] > 0.5) {
                w.blocker = other;
                wlist[j] = w;
                j += 1;
                continue;
            }
            let other_falsified = (of && lb[oc] > 0.5) || (!of && ub[oc] < 0.5);
            work = work.saturating_add(clause.len() as u64);
            let (sat_pos, repl_pos, unass_other) =
                scan_clause_replacement(clause, (p0, p1), other_falsified, lb, ub);
            if let Some(sk) = sat_pos {
                w.blocker = clause[sk];
                wlist[j] = w;
                j += 1;
                continue;
            }
            if !other_falsified {
                if let Some(rk) = repl_pos {
                    move_long_watch(watches, cid, self_is_p0, rk, other, clause[rk]);
                    continue;
                }
                wlist[j] = w;
                j += 1;
                if !self.apply_bin_unit(lp, store, (lb, ub), (oc, of, cid), opts) {
                    conflict = true;
                    break;
                }
                tightened = true;
            } else if let Some(rk) = repl_pos {
                if unass_other.is_some() {
                    move_long_watch(watches, cid, self_is_p0, rk, other, clause[rk]);
                    continue;
                }
                wlist[j] = w;
                j += 1;
                let (rc, rf) = (clause[rk].0 as usize, clause[rk].1);
                if !self.apply_bin_unit(lp, store, (lb, ub), (rc, rf, cid), opts) {
                    conflict = true;
                    break;
                }
                tightened = true;
            } else {
                wlist[j] = w;
                j += 1;
                if opts.record_trail {
                    self.trail.conflict = Some(FbbtConflict::BinaryClause { cid });
                }
                conflict = true;
                break;
            }
        }
        while i < wlist.len() {
            wlist[j] = wlist[i];
            i += 1;
            j += 1;
        }
        wlist.truncate(j);
        watches.watches[c][slot] = wlist;
        if work > 0 {
            crate::work::add(work);
        }
        if conflict {
            ProbePropOutcome::Infeasible
        } else {
            ProbePropOutcome::Feasible { tightened }
        }
    }

    pub(super) fn drain_conflict_units(
        &mut self,
        model: (&MipProblem, &LpProblem),
        bounds: (&mut [f64], &mut [f64]),
        pool: (&ConflictStore, &mut WatchState),
        opts: QueueOpts<'_>,
    ) -> ProbePropOutcome {
        let (reduced, lp) = model;
        let (store, watches) = pool;
        if store.is_empty() {
            self.fixed_bin_queue.clear();
            self.bound_change_queue.clear();
            return ProbePropOutcome::Feasible { tightened: false };
        }
        let (lb, ub) = bounds;
        let mut tightened = false;
        let mut bin_work = 0u64;
        loop {
            let mut progressed = false;
            while let Some(c) = self.fixed_bin_queue.pop_front() {
                progressed = true;
                bin_work = bin_work.saturating_add(1);
                if lb[c] > ub[c] + BOUND_TOL {
                    crate::work::add(bin_work);
                    return ProbePropOutcome::Infeasible;
                }
                let fixed_val = if lb[c] > 0.5 {
                    true
                } else if ub[c] < 0.5 {
                    false
                } else {
                    continue;
                };
                for bw in store.bin_watches_for(c, fixed_val) {
                    bin_work = bin_work.saturating_add(1);
                    let (oc, of) = (bw.other_col as usize, bw.other_forbid);
                    if (of && ub[oc] < 0.5) || (!of && lb[oc] > 0.5) {
                        continue;
                    }
                    if (of && lb[oc] > 0.5) || (!of && ub[oc] < 0.5) {
                        if opts.record_trail {
                            self.trail.conflict = Some(FbbtConflict::BinaryClause {
                                cid: bw.cid as usize,
                            });
                        }
                        crate::work::add(bin_work);
                        return ProbePropOutcome::Infeasible;
                    }
                    if !self.apply_bin_unit(lp, store, (lb, ub), (oc, of, bw.cid as usize), opts) {
                        crate::work::add(bin_work);
                        return ProbePropOutcome::Infeasible;
                    }
                    tightened = true;
                }
                match self.propagate_long_watches(
                    lp,
                    (lb, ub),
                    (store, watches),
                    (c, fixed_val),
                    opts,
                ) {
                    ProbePropOutcome::Infeasible => {
                        crate::work::add(bin_work);
                        return ProbePropOutcome::Infeasible;
                    }
                    ProbePropOutcome::Feasible { tightened: t } => tightened |= t,
                }
            }
            if !store.has_gen_clauses() || self.bound_change_queue.is_empty() {
                break;
            }
            match self.drain_gen_clauses((reduced, lp), (lb, ub), store, opts) {
                ProbePropOutcome::Infeasible => {
                    if bin_work > 0 {
                        crate::work::add(bin_work);
                    }
                    return ProbePropOutcome::Infeasible;
                }
                ProbePropOutcome::Feasible { tightened: t } => tightened |= t,
            }
            if !progressed && self.fixed_bin_queue.is_empty() {
                break;
            }
        }
        if bin_work > 0 {
            crate::work::add(bin_work);
        }
        ProbePropOutcome::Feasible { tightened }
    }

    fn drain_gen_clauses(
        &mut self,
        model: (&MipProblem, &LpProblem),
        bounds: (&mut [f64], &mut [f64]),
        store: &ConflictStore,
        opts: QueueOpts<'_>,
    ) -> ProbePropOutcome {
        let (lb, ub) = bounds;
        let mut tightened = false;
        let mut gen_work = 0u64;
        while let Some((c, lb_increased)) = self.bound_change_queue.pop_front() {
            for &gid in store.gen_clauses_for(c, lb_increased) {
                let lits = &store.gen_clause(gid).lits;
                gen_work = gen_work.saturating_add(lits.len() as u64 + 1);
                let mut satisfied = false;
                let mut non_falsified = 0usize;
                let mut unit_lit = None;
                for &lit in lits {
                    if lit.is_satisfied(lb, ub) {
                        satisfied = true;
                        break;
                    }
                    if !lit.is_falsified(lb, ub) {
                        non_falsified += 1;
                        unit_lit = Some(lit);
                        if non_falsified > 1 {
                            break;
                        }
                    }
                }
                if satisfied || non_falsified > 1 {
                    continue;
                }
                if non_falsified == 0 {
                    if opts.record_trail {
                        self.trail.conflict = Some(FbbtConflict::GenClause { gid });
                    }
                    crate::work::add(gen_work);
                    return ProbePropOutcome::Infeasible;
                }
                let Some(ul) = unit_lit else {
                    continue;
                };
                match self.apply_gen_unit(model, (lb, ub), (ul, gid), opts) {
                    ProbePropOutcome::Infeasible => {
                        crate::work::add(gen_work);
                        return ProbePropOutcome::Infeasible;
                    }
                    ProbePropOutcome::Feasible { tightened: t } => tightened |= t,
                }
            }
        }
        if gen_work > 0 {
            crate::work::add(gen_work);
        }
        ProbePropOutcome::Feasible { tightened }
    }

    fn apply_gen_unit(
        &mut self,
        model: (&MipProblem, &LpProblem),
        bounds: (&mut [f64], &mut [f64]),
        unit: (BoundDisjLit, usize),
        opts: QueueOpts<'_>,
    ) -> ProbePropOutcome {
        let (reduced, lp) = model;
        let (lb, ub) = bounds;
        let (ul, gid) = unit;
        let record_trail = opts.record_trail;
        let uc = ul.col as usize;
        let is_int = matches!(
            reduced.vars[uc].var_type,
            VarType::Binary | VarType::Integer
        );
        let tightened = if ul.is_lower {
            let nl = if is_int {
                (ul.bound - 1e-7).ceil()
            } else {
                ul.bound
            };
            if nl > ub[uc] + BOUND_TOL {
                if record_trail {
                    self.trail.conflict = Some(FbbtConflict::GenClause { gid });
                }
                return ProbePropOutcome::Infeasible;
            }
            if !lb[uc].is_finite() || nl > lb[uc] + 1e-7 * (1.0 + lb[uc].abs()) {
                let prev = lb[uc];
                lb[uc] = nl;
                if record_trail {
                    self.trail.push(TrailEntry {
                        col: uc as u32,
                        is_lower: true,
                        bound: nl,
                        prev_bound: prev,
                        decision_level: 0,
                        from_cutoff: false,
                        reason: TrailReason::GenClause(gid),
                    });
                }
                true
            } else {
                false
            }
        } else {
            let nu = if is_int {
                (ul.bound + 1e-7).floor()
            } else {
                ul.bound
            };
            if lb[uc] > nu + BOUND_TOL {
                if record_trail {
                    self.trail.conflict = Some(FbbtConflict::GenClause { gid });
                }
                return ProbePropOutcome::Infeasible;
            }
            if !ub[uc].is_finite() || nu < ub[uc] - 1e-7 * (1.0 + ub[uc].abs()) {
                let prev = ub[uc];
                ub[uc] = nu;
                if record_trail {
                    self.trail.push(TrailEntry {
                        col: uc as u32,
                        is_lower: false,
                        bound: nu,
                        prev_bound: prev,
                        decision_level: 0,
                        from_cutoff: false,
                        reason: TrailReason::GenClause(gid),
                    });
                }
                true
            } else {
                false
            }
        };
        if tightened {
            self.record_obj_col_touch(opts.obj_prop, uc, ul.is_lower);
            self.bound_change_queue.push_back((uc, ul.is_lower));
            if reduced.vars[uc].var_type == VarType::Binary && (ub[uc] - lb[uc]).abs() <= BOUND_TOL
            {
                self.fixed_bin_queue.push_back(uc);
            }
            self.enqueue_col_rows(lp, uc, None);
        }
        ProbePropOutcome::Feasible { tightened }
    }
}

fn move_long_watch(
    watches: &mut WatchState,
    cid: usize,
    self_is_p0: bool,
    new_pos: usize,
    other: (u32, bool),
    new_lit: (u32, bool),
) {
    if self_is_p0 {
        watches.watch_pos[cid].0 = new_pos as u8;
    } else {
        watches.watch_pos[cid].1 = new_pos as u8;
    }
    watches.watches[new_lit.0 as usize][usize::from(new_lit.1)].push(WatchEntry {
        cid: cid as u32,
        blocker: other,
    });
}

fn scan_clause_replacement(
    clause: &[(u32, bool)],
    watched: (u8, u8),
    other_falsified: bool,
    lb: &[f64],
    ub: &[f64],
) -> (Option<usize>, Option<usize>, Option<usize>) {
    let (p0, p1) = (watched.0 as usize, watched.1 as usize);
    let mut repl_pos = None;
    let mut unass_other = None;
    for (k, &(lc_u32, lfv)) in clause.iter().enumerate() {
        if k == p0 || k == p1 {
            continue;
        }
        let lc = lc_u32 as usize;
        if (lfv && ub[lc] < 0.5) || (!lfv && lb[lc] > 0.5) {
            return (Some(k), repl_pos, unass_other);
        }
        let is_falsified = (lfv && lb[lc] > 0.5) || (!lfv && ub[lc] < 0.5);
        if !is_falsified {
            if repl_pos.is_none() {
                repl_pos = Some(k);
                if !other_falsified {
                    break;
                }
            } else if unass_other.is_none() {
                unass_other = Some(k);
                break;
            }
        }
    }
    (None, repl_pos, unass_other)
}
