//! Conflict-clause pool, VSIDS activity scores, Farkas dual-ray analysis, and FBBT conflict learning.

use crate::index::ColIdx;
use crate::lp::LpProblem;
use crate::paranoia::DebugSolution;
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, VarType};
use crate::search::MAX_CONFLICT_CLAUSES;
use crate::search::fbbt::FbbtWork;
use crate::search::types::BoundChange;

const MAX_CONFLICT_CLAUSE_LEN: usize = 24;
const PROTECTED_CLAUSE_LEN: usize = 3;

/// Global pool of learned binary conflict clauses (nogoods) with per-literal incidence lists,
/// subsumption filtering, bounded aging/replacement, and VSIDS activity scores.
pub(super) struct ConflictPool {
    clauses: Vec<Vec<(u32, bool)>>,
    clause_activity: Vec<f64>,
    lit_clauses: Vec<[Vec<usize>; 2]>,
    activity: Vec<f64>,
    pub(super) max_activity: f64,
    act_inc: f64,
    clause_act_inc: f64,
    max_clauses: usize,
}

impl ConflictPool {
    pub(super) fn new(num_cols: usize) -> Self {
        Self::with_max_clauses(num_cols, MAX_CONFLICT_CLAUSES)
    }

    pub(super) fn with_max_clauses(num_cols: usize, max_clauses: usize) -> Self {
        Self {
            clauses: Vec::new(),
            clause_activity: Vec::new(),
            lit_clauses: vec![[Vec::new(), Vec::new()]; num_cols],
            activity: vec![0.0; num_cols],
            max_activity: 0.0,
            act_inc: 1.0,
            clause_act_inc: 1.0,
            max_clauses,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.clauses.len()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.clauses.is_empty()
    }

    pub(super) fn clauses_for_lit(&self, col: usize, forbid_val: bool) -> &[usize] {
        self.lit_clauses
            .get(col)
            .map_or(&[], |slots| &slots[usize::from(forbid_val)])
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
                self.max_activity = self.max_activity.max(self.activity[c]);
                if self.activity[c] > 1e100 {
                    rescale_activities(&mut self.activity, &mut self.act_inc);
                    self.max_activity *= 1e-100;
                }
            }
        }
        self.act_inc *= 1.05;
    }

    fn bump_clause(&mut self, cid: usize) {
        if let Some(a) = self.clause_activity.get_mut(cid) {
            *a += self.clause_act_inc;
            if *a > 1e100 {
                rescale_activities(&mut self.clause_activity, &mut self.clause_act_inc);
            }
            self.clause_act_inc *= 1.05;
        }
    }

    fn find_subsuming_clause(&self, lits: &[(u32, bool)]) -> Option<usize> {
        if lits.len() < 2 {
            return None;
        }
        for &(col_u32, val) in &lits[..lits.len() - 1] {
            for &cid in self.clauses_for_lit(col_u32 as usize, val) {
                let existing = &self.clauses[cid];
                if existing.len() <= lits.len()
                    && existing.first() == Some(&(col_u32, val))
                    && is_sorted_subset(existing, lits)
                {
                    return Some(cid);
                }
            }
        }
        None
    }

    fn push_indexed_clause(&mut self, lits: Vec<(u32, bool)>, act: f64) {
        let cid = self.clauses.len();
        for &(col, val) in &lits {
            self.lit_clauses[col as usize][usize::from(val)].push(cid);
        }
        self.clauses.push(lits);
        self.clause_activity.push(act);
    }

    fn compact_pool(&mut self, incoming_len: usize) {
        if self.max_clauses == 0 || self.clauses.len() < self.max_clauses {
            return;
        }
        self.clause_activity.iter_mut().for_each(|a| *a *= 0.5);
        self.clause_act_inc *= 0.5;
        let all_short = self.clauses.iter().all(|c| c.len() <= PROTECTED_CLAUSE_LEN);
        let protect_len = if incoming_len == 2 && all_short {
            2
        } else {
            PROTECTED_CLAUSE_LEN
        };
        let max_c_act = self.clause_activity.iter().copied().fold(1e-12, f64::max);

        let (mut kept, mut evictable) = (Vec::new(), Vec::new());
        for (cid, clause) in self.clauses.iter().enumerate() {
            if clause.len() <= protect_len {
                kept.push((clause.clone(), self.clause_activity[cid]));
            } else {
                let lf = clause.len() as f64;
                let avg: f64 = clause
                    .iter()
                    .map(|&(c, _)| self.normalized_activity(c as usize))
                    .sum::<f64>()
                    / lf;
                let score = (self.clause_activity[cid] / max_c_act + 0.25 * avg) / lf;
                evictable.push((cid, score, clause.len()));
            }
        }
        if evictable.is_empty() {
            return;
        }
        evictable.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| b.0.cmp(&a.0))
        });
        let max_slots = self
            .max_clauses
            .saturating_sub(1)
            .saturating_sub(kept.len());
        let take_n = (evictable.len() / 2).min(max_slots);
        for &(cid, _, _) in evictable.iter().take(take_n) {
            kept.push((self.clauses[cid].clone(), self.clause_activity[cid]));
        }
        kept.sort_by(|a, b| a.0.len().cmp(&b.0.len()).then_with(|| a.0.cmp(&b.0)));

        self.clauses.clear();
        self.clause_activity.clear();
        self.lit_clauses.iter_mut().for_each(|s| {
            s[0].clear();
            s[1].clear();
        });
        for (clause, act) in kept {
            if self.find_subsuming_clause(&clause).is_none() {
                self.push_indexed_clause(clause, act);
            }
        }
    }

    pub(super) fn add_clause(&mut self, mut lits: Vec<(u32, bool)>) -> bool {
        if self.max_clauses == 0 || lits.len() < 2 || lits.len() > MAX_CONFLICT_CLAUSE_LEN {
            return false;
        }
        lits.sort_unstable();
        lits.dedup();
        if lits.len() < 2
            || lits.windows(2).any(|w| w[0].0 == w[1].0)
            || lits
                .iter()
                .any(|&(c, _)| (c as usize) >= self.lit_clauses.len())
        {
            return false;
        }
        if let Some(sub_cid) = self.find_subsuming_clause(&lits) {
            self.bump_literals(&lits);
            self.bump_clause(sub_cid);
            return false;
        }
        if self.clauses.len() >= self.max_clauses {
            self.compact_pool(lits.len());
            if self.clauses.len() >= self.max_clauses {
                return false;
            }
        }
        self.bump_literals(&lits);
        let act = self.clause_act_inc;
        self.clause_act_inc *= 1.05;
        self.push_indexed_clause(lits, act);
        true
    }
}

fn rescale_activities(vals: &mut [f64], inc: &mut f64) {
    for a in vals {
        *a *= 1e-100;
    }
    *inc *= 1e-100;
}

fn is_sorted_subset(sub: &[(u32, bool)], sup: &[(u32, bool)]) -> bool {
    let (mut i, mut j) = (0usize, 0usize);
    while i < sub.len() && j < sup.len() {
        match sub[i].cmp(&sup[j]) {
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Less => return false,
        }
    }
    i == sub.len()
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

struct FarkasCands {
    global_min_act: f64,
    abs_act_sum: f64,
    total_gain: f64,
    cands: Vec<(u32, bool, f64)>,
}

fn collect_farkas_candidates(
    reduced: &MipProblem,
    ws: &ConflictWorkspace,
    root_bounds: (&[f64], &[f64]),
    node_bounds: (&[f64], &[f64]),
    abs_b_sum: f64,
) -> Option<FarkasCands> {
    let (root_lb, root_ub) = root_bounds;
    let (node_lb, node_ub) = node_bounds;
    let (mut global_min_act, mut abs_act_sum, mut total_gain) = (0.0_f64, abs_b_sum, 0.0_f64);
    let mut cands: Vec<(u32, bool, f64)> = Vec::new();
    for &j in &ws.idx {
        let aj = ws.dense[j];
        if aj.abs() <= 1e-12 {
            continue;
        }
        let unfixed =
            reduced.vars[j].var_type == VarType::Binary && root_lb[j] < 0.5 && root_ub[j] > 0.5;
        let (root_bnd, lit_gain) = if aj > 0.0 {
            if !root_lb[j].is_finite() {
                return None;
            }
            (
                root_lb[j],
                (unfixed && node_lb[j] > 0.5).then(|| (true, aj * (1.0 - root_lb[j]))),
            )
        } else {
            if !root_ub[j].is_finite() {
                return None;
            }
            (
                root_ub[j],
                (unfixed && node_ub[j] < 0.5).then(|| (false, (-aj) * root_ub[j])),
            )
        };
        global_min_act += aj * root_bnd;
        abs_act_sum += aj.abs() * root_bnd.abs().max(1.0);
        if let Some((val, gain)) = lit_gain
            && gain > 1e-12
        {
            cands.push((j as u32, val, gain));
            total_gain += gain;
        }
    }
    Some(FarkasCands {
        global_min_act,
        abs_act_sum,
        total_gain,
        cands,
    })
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
    let Some(mut fc) = collect_farkas_candidates(
        model.reduced,
        ws,
        (root_lb, root_ub),
        node_bounds,
        abs_b_sum,
    ) else {
        return FarkasLearnResult::NoClause;
    };

    let node_min_act = fc.global_min_act + fc.total_gain;
    let tol = 1e-5
        * (1.0 + b.abs() + fc.global_min_act.abs() + node_min_act.abs() + 1e-3 * fc.abs_act_sum);
    if b - fc.global_min_act < -tol {
        verify_farkas_ineq_paranoia(model, ws, b, "farkas_global_infeasible");
        return FarkasLearnResult::GlobalInfeasible;
    }
    if b - node_min_act >= -tol || fc.cands.is_empty() {
        return FarkasLearnResult::NoClause;
    }

    fc.cands.sort_by(|a, b_item| {
        b_item
            .2
            .total_cmp(&a.2)
            .then_with(|| {
                conflicts
                    .normalized_activity(b_item.0 as usize)
                    .total_cmp(&conflicts.normalized_activity(a.0 as usize))
            })
            .then_with(|| a.0.cmp(&b_item.0))
    });

    if b - (fc.global_min_act + fc.cands[0].2) < -tol {
        let mut units = Vec::new();
        for &(col, val, gain) in &fc.cands {
            if b - (fc.global_min_act + gain) < -tol {
                apply_unit_conflict(model, (col, val), root_lb, root_ub, "farkas_unit");
                units.push((col, val));
            }
        }
        conflicts.bump_literals(&units);
        return FarkasLearnResult::UnitFixed;
    }

    let lits = minimize_farkas_literals(&fc.cands, fc.global_min_act, b, tol);
    if lits.len() < 2 || lits.len() > MAX_CONFLICT_CLAUSE_LEN {
        return FarkasLearnResult::NoClause;
    }
    verify_clause_paranoia(model, &lits, "farkas_conflict_clause");
    if conflicts.add_clause(lits) {
        FarkasLearnResult::ClauseAdded
    } else {
        FarkasLearnResult::NoClause
    }
}

/// Deterministic reverse-order / largest-slack-first greedy literal-drop minimization on
/// the Farkas inequality `sum a_j x_j <= rhs` (slack `rhs - min_act < -tol`).
fn minimize_farkas_literals(
    cands: &[(u32, bool, f64)],
    global_min_act: f64,
    rhs: f64,
    tol: f64,
) -> Vec<(u32, bool)> {
    let total_gain: f64 = cands.iter().map(|c| c.2).sum();
    let mut slack = rhs - (global_min_act + total_gain);
    if slack >= -tol {
        return Vec::new();
    }
    let mut keep = vec![true; cands.len()];
    for i in (0..cands.len()).rev() {
        let relaxed_slack = slack + cands[i].2;
        if relaxed_slack < -tol {
            keep[i] = false;
            slack = relaxed_slack;
        }
    }
    let mut verified_act = global_min_act
        + cands
            .iter()
            .zip(&keep)
            .filter_map(|(c, &k)| k.then_some(c.2))
            .sum::<f64>();
    if rhs - verified_act >= -tol {
        for (c, k) in cands.iter().zip(&mut keep) {
            if !*k {
                *k = true;
                verified_act += c.2;
                if rhs - verified_act < -tol {
                    break;
                }
            }
        }
        if rhs - verified_act >= -tol {
            return Vec::new();
        }
    }
    cands
        .iter()
        .zip(&keep)
        .filter_map(|(&(col, val, _), &k)| k.then_some((col, val)))
        .collect()
}

fn accumulate_farkas_ray(
    lp: &LpProblem,
    ray: &[(usize, f64)],
    ws: &mut ConflictWorkspace,
) -> Option<(f64, f64)> {
    let max_y = ray.iter().map(|&(_, y)| y.abs()).fold(0.0_f64, f64::max);
    if max_y <= 1e-12 || !max_y.is_finite() {
        return None;
    }
    let inv_max_y = 1.0 / max_y;
    ws.clear_dense();
    let (mut b, mut abs_b_sum) = (0.0_f64, 0.0_f64);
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
        let term = yr * side;
        if !side.is_finite() || !term.is_finite() {
            return None;
        }
        b += term;
        abs_b_sum += term.abs();
        for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
            ws.add_dense(lp.row_cols[pos], yr * lp.row_vals[pos]);
        }
    }
    (b.is_finite() && !ws.idx.is_empty()).then_some((b, abs_b_sum))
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
    if changes.is_empty() || changes.len() > MAX_CONFLICT_CLAUSE_LEN {
        return;
    }
    let mut lits: Vec<(u32, bool)> = Vec::with_capacity(changes.len());
    for bc in changes {
        let c = bc.col as usize;
        if bc.from_rc_fix || model.reduced.vars[c].var_type != VarType::Binary {
            return;
        }
        let val = if bc.is_lower && bc.bound >= 0.5 {
            true
        } else if !bc.is_lower && bc.bound <= 0.5 {
            false
        } else {
            return;
        };
        if (val && root_ub[c] < 0.5) || (!val && root_lb[c] > 0.5) {
            return;
        }
        if (val && root_lb[c] > 0.5) || (!val && root_ub[c] < 0.5) {
            continue;
        }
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
    } else if lits.len() > 12 {
        return;
    }
    if lits.len() == 1 {
        apply_unit_conflict(model, lits[0], root_lb, root_ub, "conflict_unit");
        conflicts.bump_literals(&lits);
    } else if lits.len() <= MAX_CONFLICT_CLAUSE_LEN {
        verify_clause_paranoia(model, &lits, "conflict_clause");
        conflicts.add_clause(lits);
    }
}

fn apply_unit_conflict(
    model: &ConflictModel<'_>,
    lit: (u32, bool),
    root_lb: &mut [f64],
    root_ub: &mut [f64],
    label: &str,
) {
    let (c, forbid_val) = (lit.0 as usize, lit.1);
    let (new_lb, new_ub) = if forbid_val {
        (root_lb[c], root_ub[c].min(0.0))
    } else {
        (root_lb[c].max(1.0), root_ub[c])
    };
    if let Some(dbg) = model.debug_sol {
        let orig_c = ColIdx(model.map.reduced_to_orig[c] as u32);
        dbg.check_var_bound(orig_c, new_lb, new_ub, label);
    }
    root_lb[c] = new_lb;
    root_ub[c] = new_ub;
}

fn verify_farkas_ineq_paranoia(
    model: &ConflictModel<'_>,
    ws: &ConflictWorkspace,
    rhs: f64,
    label: &str,
) {
    let Some(dbg) = model.debug_sol else { return };
    let (cols, vals): (Vec<_>, Vec<_>) = ws
        .idx
        .iter()
        .filter_map(|&j| {
            let aj = ws.dense[j];
            (aj.abs() > 1e-12).then_some((ColIdx(model.map.reduced_to_orig[j] as u32), aj))
        })
        .unzip();
    dbg.check_le_cut(&cols, &vals, rhs, label);
}

fn verify_clause_paranoia(model: &ConflictModel<'_>, lits: &[(u32, bool)], label: &str) {
    let Some(dbg) = model.debug_sol else { return };
    let zero_cnt = lits.iter().filter(|&&(_, fv)| !fv).count();
    let (cols, vals): (Vec<_>, Vec<_>) = lits
        .iter()
        .map(|&(c, fv)| {
            let orig = ColIdx(model.map.reduced_to_orig[c as usize] as u32);
            (orig, if fv { 1.0 } else { -1.0 })
        })
        .unzip();
    let rhs = ((lits.len() - 1) as f64) - (zero_cnt as f64);
    dbg.check_le_cut(&cols, &vals, rhs, label);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::{ConstraintRow, ObjSense, RowSense, Variable};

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
            &mut root_lb,
            &mut root_ub,
            (&node_lb, &node_ub),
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
            &mut root_lb,
            &mut root_ub,
            (&node_lb, &node_ub),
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

        // Superset of c_bin must be skipped by subsumption filtering.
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

        // Repeatedly trigger subsumption on c_hot to boost its clause activity.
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

        // Inserting a new clause at capacity triggers compaction/aging.
        let c_new = vec![(15, false), (16, true), (17, true), (18, false)];
        assert!(pool.add_clause(c_new.clone()));
        assert!(pool.len() <= 6);

        let stored: Vec<&[(u32, bool)]> = (0..pool.len()).map(|i| pool.clause(i)).collect();
        assert!(
            stored.contains(&c_bin.as_slice()),
            "binary clause must be retained"
        );
        assert!(
            stored.contains(&c_tri.as_slice()),
            "ternary clause must be retained"
        );
        assert!(
            stored.contains(&c_hot.as_slice()),
            "high-activity clause must be retained"
        );
        assert!(
            stored.contains(&c_new.as_slice()),
            "new clause must be inserted"
        );
        assert!(
            !stored.contains(&c_cold.as_slice()),
            "cold long clause should be evicted"
        );

        // Verify FBBT conflict propagation uses the polarity-indexed pool cleanly.
        let (reduced, _map, lp) = make_binary_row_mip(&[1.0; 20], 20.0);
        let mut fbbt = FbbtWork::new(lp.num_rows);
        let mut lb = vec![0.0; 20];
        let mut ub = vec![1.0; 20];
        assert!(fbbt.propagate_from_literals(&reduced, &lp, &mut lb, &mut ub, &[(0, true)], &pool));
        assert_eq!(ub[1], 0.0, "c_bin must force x1 = 0 when x0 = 1");
    }
}
