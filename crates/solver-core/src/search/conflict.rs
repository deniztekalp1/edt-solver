//! Conflict-clause pool, VSIDS activity scores, Farkas dual-ray analysis, and FBBT conflict learning.

use crate::index::ColIdx;
use crate::lp::LpProblem;
use crate::paranoia::DebugSolution;
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, VarType};
use crate::search::MAX_CONFLICT_CLAUSES;
use crate::search::fbbt::FbbtWork;
use crate::search::types::BoundChange;
use std::collections::BTreeSet;

/// Global pool of learned binary conflict clauses (nogoods) with per-column incidence lists
/// and VSIDS conflict activity scores.
pub(super) struct ConflictPool {
    clauses: Vec<Vec<(u32, bool)>>,
    seen: BTreeSet<Vec<(u32, bool)>>,
    col_clauses: Vec<Vec<usize>>,
    activity: Vec<f64>,
    pub(super) max_activity: f64,
    act_inc: f64,
}

impl ConflictPool {
    pub(super) fn new(num_cols: usize) -> Self {
        Self {
            clauses: Vec::new(),
            seen: BTreeSet::new(),
            col_clauses: vec![Vec::new(); num_cols],
            activity: vec![0.0; num_cols],
            max_activity: 0.0,
            act_inc: 1.0,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.clauses.len()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.clauses.is_empty()
    }

    pub(super) fn clauses_for_col(&self, col: usize) -> &[usize] {
        &self.col_clauses[col]
    }

    pub(super) fn clause(&self, cid: usize) -> &[(u32, bool)] {
        &self.clauses[cid]
    }

    pub(super) fn normalized_activity(&self, col: usize) -> f64 {
        if self.max_activity > 0.0 && col < self.activity.len() {
            self.activity[col] / self.max_activity
        } else {
            0.0
        }
    }

    pub(super) fn bump_literals(&mut self, lits: &[(u32, bool)]) {
        for &(col, _) in lits {
            let c = col as usize;
            if c < self.activity.len() {
                self.activity[c] += self.act_inc;
                if self.activity[c] > self.max_activity {
                    self.max_activity = self.activity[c];
                }
                if self.activity[c] > 1e100 {
                    for a in &mut self.activity {
                        *a *= 1e-100;
                    }
                    self.max_activity *= 1e-100;
                    self.act_inc *= 1e-100;
                }
            }
        }
        self.act_inc *= 1.05;
    }

    pub(super) fn add_clause(&mut self, mut lits: Vec<(u32, bool)>) -> bool {
        if self.clauses.len() >= MAX_CONFLICT_CLAUSES || lits.len() < 2 || lits.len() > 12 {
            return false;
        }
        lits.sort_unstable();
        lits.dedup();
        if lits.len() < 2 || !self.seen.insert(lits.clone()) {
            return false;
        }
        self.bump_literals(&lits);
        let cid = self.clauses.len();
        for &(col, _) in &lits {
            self.col_clauses[col as usize].push(cid);
        }
        self.clauses.push(lits);
        true
    }
}

/// Reusable scratch buffers for Farkas dual-ray conflict analysis and FBBT conflict shrinking.
pub(super) struct ConflictWorkspace {
    pub(super) work_lb: Vec<f64>,
    pub(super) work_ub: Vec<f64>,
    dense: Vec<f64>,
    mark: Vec<u32>,
    idx: Vec<usize>,
    stamp: u32,
}

impl ConflictWorkspace {
    pub(super) fn new(root_lb: &[f64], root_ub: &[f64]) -> Self {
        let n = root_lb.len();
        Self {
            work_lb: root_lb.to_vec(),
            work_ub: root_ub.to_vec(),
            dense: vec![0.0; n],
            mark: vec![0; n],
            idx: Vec::new(),
            stamp: 1,
        }
    }

    fn clear_dense(&mut self) {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.mark.fill(0);
            self.stamp = 1;
        }
        self.idx.clear();
    }

    fn add_dense(&mut self, col: usize, val: f64) {
        if self.mark[col] == self.stamp {
            self.dense[col] += val;
        } else {
            self.mark[col] = self.stamp;
            self.dense[col] = val;
            self.idx.push(col);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FarkasLearnResult {
    NoClause,
    ClauseAdded,
    UnitFixed,
    GlobalInfeasible,
}

/// Shared read-only model context for conflict learning.
pub(super) struct ConflictModel<'a> {
    pub(super) reduced: &'a MipProblem,
    pub(super) map: &'a PresolveMap,
    pub(super) lp: &'a LpProblem,
    pub(super) debug_sol: Option<&'a DebugSolution>,
}

/// Extracts a minimized global binary conflict clause or unit fixing from an LP Farkas dual ray.
pub(super) fn learn_farkas_conflict(
    model: &ConflictModel<'_>,
    ray: &[(usize, f64)],
    root_lb: &mut [f64],
    root_ub: &mut [f64],
    node_bounds: (&[f64], &[f64]),
    ws: &mut ConflictWorkspace,
    conflicts: &mut ConflictPool,
) -> FarkasLearnResult {
    let Some((b, abs_b_sum)) = accumulate_farkas_ray(model.lp, ray, ws) else {
        return FarkasLearnResult::NoClause;
    };

    let (node_lb, node_ub) = node_bounds;
    let mut global_min_act = 0.0_f64;
    let mut abs_act_sum = abs_b_sum;
    let mut cands: Vec<(usize, bool, f64)> = Vec::new();
    let mut total_gain = 0.0_f64;

    for &j in &ws.idx {
        let aj = ws.dense[j];
        if aj.abs() <= 1e-12 {
            continue;
        }
        if aj > 0.0 {
            if !root_lb[j].is_finite() {
                return FarkasLearnResult::NoClause;
            }
            global_min_act += aj * root_lb[j];
            abs_act_sum += aj * root_lb[j].abs().max(1.0);
            if model.reduced.vars[j].var_type == VarType::Binary
                && root_lb[j] < 0.5
                && root_ub[j] > 0.5
                && node_lb[j] > 0.5
            {
                let gain = aj * (1.0 - root_lb[j]);
                if gain > 1e-12 {
                    cands.push((j, true, gain));
                    total_gain += gain;
                }
            }
        } else {
            if !root_ub[j].is_finite() {
                return FarkasLearnResult::NoClause;
            }
            global_min_act += aj * root_ub[j];
            abs_act_sum += (-aj) * root_ub[j].abs().max(1.0);
            if model.reduced.vars[j].var_type == VarType::Binary
                && root_lb[j] < 0.5
                && root_ub[j] > 0.5
                && node_ub[j] < 0.5
            {
                let gain = (-aj) * root_ub[j];
                if gain > 1e-12 {
                    cands.push((j, false, gain));
                    total_gain += gain;
                }
            }
        }
    }

    let tol = 1e-5 * (1.0 + b.abs() + global_min_act.abs() + 1e-3 * abs_act_sum);
    if global_min_act > b + tol {
        return FarkasLearnResult::GlobalInfeasible;
    }
    if global_min_act + total_gain <= b + tol {
        return FarkasLearnResult::NoClause;
    }

    cands.sort_by(|a, b_item| b_item.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b_item.0)));
    let mut lits = Vec::new();
    let mut acc = global_min_act;
    for (col, val, gain) in cands {
        lits.push((col as u32, val));
        acc += gain;
        if acc > b + tol {
            break;
        }
        if lits.len() >= 12 {
            return FarkasLearnResult::NoClause;
        }
    }
    if acc <= b + tol || lits.is_empty() {
        return FarkasLearnResult::NoClause;
    }

    if lits.len() == 1 {
        apply_unit_conflict(
            model,
            lits[0],
            root_lb,
            root_ub,
            ("farkas_unit_fix_zero", "farkas_unit_fix_one"),
        );
        conflicts.bump_literals(&lits);
        return FarkasLearnResult::UnitFixed;
    }

    verify_clause_paranoia(model, &lits, "farkas_conflict_clause");
    if conflicts.add_clause(lits) {
        FarkasLearnResult::ClauseAdded
    } else {
        FarkasLearnResult::NoClause
    }
}

fn accumulate_farkas_ray(
    lp: &LpProblem,
    ray: &[(usize, f64)],
    ws: &mut ConflictWorkspace,
) -> Option<(f64, f64)> {
    if ray.is_empty() {
        return None;
    }
    let max_y = ray.iter().map(|&(_, y)| y.abs()).fold(0.0_f64, f64::max);
    if max_y <= 1e-12 || !max_y.is_finite() {
        return None;
    }
    let inv_max_y = 1.0 / max_y;
    ws.clear_dense();

    let mut b = 0.0_f64;
    let mut abs_b_sum = 0.0_f64;
    for &(r, raw_y) in ray {
        if r >= lp.num_rows {
            return None;
        }
        let yr = raw_y * inv_max_y;
        if yr.abs() <= 1e-12 {
            continue;
        }
        let side = if yr > 0.0 {
            lp.row_rhs[r]
        } else {
            lp.row_lhs[r]
        };
        if !side.is_finite() {
            return None;
        }
        let term = yr * side;
        if !term.is_finite() {
            return None;
        }
        b += term;
        abs_b_sum += term.abs();
        for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
            ws.add_dense(lp.row_cols[pos], yr * lp.row_vals[pos]);
        }
    }
    if !b.is_finite() || ws.idx.is_empty() {
        return None;
    }
    Some((b, abs_b_sum))
}

/// Extracts and minimizes a globally valid binary conflict clause from an infeasible node.
pub(super) fn learn_conflict_from_node(
    model: &ConflictModel<'_>,
    root_lb: &mut [f64],
    root_ub: &mut [f64],
    changes: &[BoundChange],
    fbbt_failed: bool,
    ws: &mut ConflictWorkspace,
    fbbt_and_pool: (&mut FbbtWork, &mut ConflictPool),
) {
    let (fbbt, conflicts) = fbbt_and_pool;
    if changes.is_empty() || changes.len() > 20 {
        return;
    }

    let mut lits: Vec<(u32, bool)> = Vec::with_capacity(changes.len());
    for bc in changes {
        if bc.from_rc_fix {
            return;
        }
        let c = bc.col as usize;
        if model.reduced.vars[c].var_type != VarType::Binary {
            return;
        }
        let val = if bc.is_lower && bc.bound >= 0.5 {
            true
        } else if !bc.is_lower && bc.bound <= 0.5 {
            false
        } else {
            return;
        };
        if let Some(&(_, prev_v)) = lits.iter().find(|&&(col, _)| col == bc.col) {
            if prev_v != val {
                return;
            }
            continue;
        }
        lits.push((bc.col, val));
    }
    if lits.is_empty() {
        return;
    }

    if fbbt_failed {
        let mut idx = 0usize;
        while idx < lits.len() && lits.len() > 1 {
            let removed = lits.remove(idx);
            ws.work_lb.copy_from_slice(root_lb);
            ws.work_ub.copy_from_slice(root_ub);
            let still_infeas = !fbbt.propagate_from_literals(
                model.reduced,
                model.lp,
                &mut ws.work_lb,
                &mut ws.work_ub,
                &lits,
                conflicts,
            );
            if !still_infeas {
                lits.insert(idx, removed);
                idx += 1;
            }
        }
    } else if lits.len() > 8 {
        return;
    }

    if lits.len() == 1 {
        apply_unit_conflict(
            model,
            lits[0],
            root_lb,
            root_ub,
            ("conflict_unit_fix_zero", "conflict_unit_fix_one"),
        );
        return;
    }

    if lits.len() <= 10 {
        verify_clause_paranoia(model, &lits, "conflict_clause");
        conflicts.add_clause(lits);
    }
}

fn apply_unit_conflict(
    model: &ConflictModel<'_>,
    lit: (u32, bool),
    root_lb: &mut [f64],
    root_ub: &mut [f64],
    labels: (&str, &str),
) {
    let (col_u32, forbid_val) = lit;
    let c = col_u32 as usize;
    let orig_c = ColIdx(model.map.reduced_to_orig[c] as u32);
    if forbid_val {
        if root_ub[c] > 0.5 {
            if let Some(dbg) = model.debug_sol {
                dbg.check_var_bound(orig_c, root_lb[c], 0.0, labels.0);
            }
            root_ub[c] = 0.0;
        }
    } else if root_lb[c] < 0.5 {
        if let Some(dbg) = model.debug_sol {
            dbg.check_var_bound(orig_c, 1.0, root_ub[c], labels.1);
        }
        root_lb[c] = 1.0;
    }
}

fn verify_clause_paranoia(model: &ConflictModel<'_>, lits: &[(u32, bool)], label: &str) {
    if let Some(dbg) = model.debug_sol {
        let mut cols = Vec::with_capacity(lits.len());
        let mut vals = Vec::with_capacity(lits.len());
        let mut zero_cnt = 0usize;
        for &(col_u32, forbid_val) in lits {
            cols.push(ColIdx(model.map.reduced_to_orig[col_u32 as usize] as u32));
            if forbid_val {
                vals.push(1.0);
            } else {
                vals.push(-1.0);
                zero_cnt += 1;
            }
        }
        let rhs = ((lits.len() - 1) as f64) - (zero_cnt as f64);
        dbg.check_le_cut(&cols, &vals, rhs, label);
    }
}
