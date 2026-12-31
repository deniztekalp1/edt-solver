//! Achterberg 1-UIP conflict resolution over the node FBBT reason trail, committing globally
//! valid binary or general-integer bound-disjunction clauses with `--features paranoia` checks.

use crate::index::ColIdx;
use crate::lp::LpProblem;
use crate::problem::{MipProblem, VarType};
use crate::search::conflict::{
    ConflictModel, ConflictPool, ConflictStore, ConflictWorkspace, MAX_CONFLICT_CLAUSE_LEN,
    MAX_GEN_CLAUSE_LEN,
};
use crate::search::conflict_farkas::{
    apply_unit_conflict, verify_clause_paranoia, verify_gen_clause_paranoia,
};
use crate::search::conflict_trail::{
    BoundDisjLit, FbbtConflict, FbbtTrail, TrailEntry, TrailReason, explain_linear_infeasibility,
};
use crate::search::{BOUND_TOL, FEAS_TOL};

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
    reduced: &MipProblem,
    lp: &LpProblem,
    row_idx: usize,
    from_rhs: bool,
    root_bounds: (&[f64], &[f64]),
    cur_bounds: (&[f64], &[f64]),
    forced: Option<(usize, bool, f64)>,
) -> Option<Vec<BoundDisjLit>> {
    let start = lp.row_starts[row_idx];
    let end = lp.row_starts[row_idx + 1];
    let (sign, rhs) = if from_rhs {
        (1.0, lp.row_rhs[row_idx])
    } else {
        (-1.0, -lp.row_lhs[row_idx])
    };
    let iter = (start..end).map(|pos| (lp.row_cols[pos], sign * lp.row_vals[pos]));
    explain_linear_infeasibility(reduced, iter, rhs, root_bounds, cur_bounds, forced)
}

fn build_initial_fbbt_conflict(
    reduced: &MipProblem,
    lp: &LpProblem,
    store: &ConflictStore,
    root_bounds: (&[f64], &[f64]),
    node_bounds: (&[f64], &[f64]),
    conflict: FbbtConflict,
) -> Option<Vec<BoundDisjLit>> {
    match conflict {
        FbbtConflict::RowActivity { row_idx, from_rhs } => explain_row_side(
            reduced,
            lp,
            row_idx,
            from_rhs,
            root_bounds,
            node_bounds,
            None,
        ),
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
        a.col
            .cmp(&b.col)
            .then_with(|| a.is_lower.cmp(&b.is_lower))
            .then_with(|| a.bound.total_cmp(&b.bound))
    });
    let mut w = 0usize;
    for i in 0..lits.len() {
        let cur = lits[i];
        if w > 0 && lits[w - 1].col == cur.col && lits[w - 1].is_lower == cur.is_lower {
            if cur.is_lower {
                lits[w - 1].bound = lits[w - 1].bound.min(cur.bound);
            } else {
                lits[w - 1].bound = lits[w - 1].bound.max(cur.bound);
            }
        } else {
            lits[w] = cur;
            w += 1;
        }
    }
    lits.truncate(w);
    for pair in lits.windows(2) {
        if pair[0].col == pair[1].col && !pair[0].is_lower && pair[1].is_lower {
            let is_int = matches!(
                reduced.vars[pair[0].col as usize].var_type,
                VarType::Binary | VarType::Integer
            );
            let gap = if is_int { 1.0 + BOUND_TOL } else { BOUND_TOL };
            if pair[1].bound <= pair[0].bound + gap {
                return false;
            }
        }
    }
    true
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
    for e in &trail.entries {
        if e.col != lit.col {
            continue;
        }
        let falsifies = if lit.is_lower {
            !e.is_lower && e.bound < lit.bound - FEAS_TOL
        } else {
            e.is_lower && e.bound > lit.bound + FEAS_TOL
        };
        if falsifies {
            return Some((e.decision_level, e.from_cutoff));
        }
    }
    None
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
        if lvl > max_lvl {
            max_lvl = lvl;
            max_cnt = 1;
        } else if lvl == max_lvl {
            max_cnt += 1;
        }
        levels.push(lvl);
    }
    levels.sort_unstable();
    levels.dedup();
    Some((max_lvl, max_cnt, levels.len().min(u16::MAX as usize) as u16))
}

fn explain_trail_entry(
    reduced: &MipProblem,
    lp: &LpProblem,
    store: &ConflictStore,
    root_bounds: (&[f64], &[f64]),
    cur_bounds: (&[f64], &[f64]),
    lit: BoundDisjLit,
    e: TrailEntry,
) -> Option<Vec<BoundDisjLit>> {
    let col = e.col as usize;
    match e.reason {
        TrailReason::Decision | TrailReason::LocalCutoff | TrailReason::ObjectiveCutoff => None,
        TrailReason::BinaryClause(cid) => {
            let cl = store.clause(cid);
            let mut out = Vec::with_capacity(cl.len().saturating_sub(1));
            let mut found_compl = false;
            for &(lc, fv) in cl {
                if lc == e.col {
                    let compl = (fv && lit.is_lower && lit.bound >= 1.0 - BOUND_TOL)
                        || (!fv && !lit.is_lower && lit.bound <= BOUND_TOL);
                    if !compl {
                        return None;
                    }
                    found_compl = true;
                } else {
                    out.push(BoundDisjLit::from_bin_nogood(lc, fv));
                }
            }
            found_compl.then_some(out)
        }
        TrailReason::GenClause(gid) => {
            let cl = &store.gen_clause(gid).lits;
            let mut out = Vec::with_capacity(cl.len().saturating_sub(1));
            let mut found_compl = false;
            for &gl in cl {
                if gl.col == e.col {
                    let compl = if lit.is_lower && !gl.is_lower {
                        gl.bound < lit.bound - FEAS_TOL
                    } else if !lit.is_lower && gl.is_lower {
                        lit.bound < gl.bound - FEAS_TOL
                    } else {
                        false
                    };
                    if !compl {
                        return None;
                    }
                    found_compl = true;
                } else {
                    out.push(gl);
                }
            }
            found_compl.then_some(out)
        }
        TrailReason::Row { row_idx, from_rhs } => explain_row_side(
            reduced,
            lp,
            row_idx,
            from_rhs,
            root_bounds,
            cur_bounds,
            Some((col, lit.is_lower, lit.bound)),
        ),
    }
}

fn find_relevant_clause_lit(clause: &[BoundDisjLit], e: TrailEntry) -> Option<usize> {
    clause.iter().position(|&lit| {
        if lit.col != e.col {
            return false;
        }
        if e.is_lower {
            !lit.is_lower && e.bound > lit.bound + FEAS_TOL && e.prev_bound <= lit.bound + FEAS_TOL
        } else {
            lit.is_lower && e.bound < lit.bound - FEAS_TOL && e.prev_bound >= lit.bound - FEAS_TOL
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
    if !simplify_bound_disj(model.reduced, root_bounds.0, root_bounds.1, &mut clause) {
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

    let mut cur_lb = node_bounds.0.to_vec();
    let mut cur_ub = node_bounds.1.to_vec();
    let mut res_steps = 0usize;

    for e in trail.entries.iter().rev() {
        let c = e.col as usize;
        if e.is_lower {
            cur_lb[c] = e.prev_bound;
        } else {
            cur_ub[c] = e.prev_bound;
        }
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
            model.reduced,
            model.lp,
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
        if !simplify_bound_disj(
            model.reduced,
            root_bounds.0,
            root_bounds.1,
            &mut next_clause,
        ) {
            return None;
        }
        if next_clause.is_empty() {
            return Some((next_clause, 0, bumped));
        }
        let (nl, nc, n_lbd) = clause_level_summary(model.reduced, &next_clause, trail)?;
        clause = next_clause;
        max_lvl = nl;
        max_cnt = nc;
        lbd = n_lbd;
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
            conflicts.notify_root_fix(c, root_lb, root_ub);
            return UipLearnResult::UnitFixed;
        }
        let (nl, nu) = if lit.is_lower {
            (root_lb[c].max(lit.bound), root_ub[c])
        } else {
            (root_lb[c], root_ub[c].min(lit.bound))
        };
        if let Some(dbg) = model.debug_sol {
            let orig_c = ColIdx(model.map.reduced_to_orig[c] as u32);
            dbg.check_var_bound(orig_c, nl, nu, label);
        }
        if nl > nu + BOUND_TOL {
            return UipLearnResult::GlobalInfeasible;
        }
        root_lb[c] = nl;
        root_ub[c] = nu;
        conflicts.notify_root_fix(c, root_lb, root_ub);
        return UipLearnResult::UnitFixed;
    }

    let mut bin_lits = Vec::with_capacity(clause.len());
    let mut all_bin = true;
    for &lit in &clause {
        if let Some(bl) = lit.to_bin_nogood(model.reduced) {
            bin_lits.push(bl);
        } else {
            all_bin = false;
            break;
        }
    }
    if all_bin {
        if bin_lits.len() > MAX_CONFLICT_CLAUSE_LEN {
            return UipLearnResult::NoClause;
        }
        verify_clause_paranoia(model, &bin_lits, label);
        return if conflicts.add_clause(bin_lits) {
            UipLearnResult::ClauseAdded
        } else {
            UipLearnResult::NoClause
        };
    }

    if clause.len() > MAX_GEN_CLAUSE_LEN {
        return UipLearnResult::NoClause;
    }
    verify_gen_clause_paranoia(model, &clause, label);
    if conflicts.add_gen_clause(model.reduced, clause, lbd) {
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
    if let FbbtConflict::BinaryClause { cid } = conflict {
        conflicts.bump_clause(cid);
    } else if let FbbtConflict::GenClause { gid } = conflict {
        conflicts.bump_gen_clause(gid);
    }
    let Some(init_clause) = build_initial_fbbt_conflict(
        model.reduced,
        model.lp,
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
        init_clause,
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
    let Some(mut init_clause) = explain_linear_infeasibility(
        model.reduced,
        iter,
        rhs,
        (root_lb, root_ub),
        node_bounds,
        None,
    ) else {
        return UipLearnResult::NoClause;
    };
    if !simplify_bound_disj(model.reduced, root_lb, root_ub, &mut init_clause) {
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
            init_clause,
        ) else {
            return UipLearnResult::NoClause;
        };
        res
    } else {
        let b: Vec<u32> = init_clause.iter().map(|l| l.col).collect();
        let lbd = init_clause.len().min(u16::MAX as usize) as u16;
        (init_clause, lbd, b)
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
    use crate::paranoia::DebugSolution;
    use crate::presolve::PresolveMap;
    use crate::problem::{ConstraintRow, ObjSense, RowSense, Variable};
    use crate::search::conflict_trail::apply_node_bounds_trailed;
    use crate::search::fbbt::FbbtWork;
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
