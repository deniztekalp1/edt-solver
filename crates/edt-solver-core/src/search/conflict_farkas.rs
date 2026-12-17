//! Farkas dual-ray conflict extraction, node-level conflict shrinking fallback, and paranoia checks.

use crate::index::ColIdx;
use crate::lp::LpProblem;
use crate::paranoia::DebugSolution;
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, VarType};
use crate::search::conflict::{ConflictPool, MAX_CONFLICT_CLAUSE_LEN};
use crate::search::conflict_trail::{BoundDisjLit, FbbtTrail};
use crate::search::conflict_uip::{UipLearnResult, learn_farkas_uip_conflict};
use crate::search::fbbt::FbbtWork;
use crate::search::types::BoundChange;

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

    pub(super) fn dense_terms(&self) -> impl Iterator<Item = (usize, f64)> + Clone + '_ {
        self.idx.iter().map(|&j| (j, self.dense[j]))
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

/// Extracts a minimized global binary or general-integer 1-UIP conflict clause / unit fixing
/// from an LP Farkas dual ray.
pub(super) fn learn_farkas_conflict(
    model: &ConflictModel<'_>,
    ray: &[(usize, f64)],
    root_bounds: (&mut [f64], &mut [f64]),
    node_bounds: (&[f64], &[f64]),
    trail: Option<&mut FbbtTrail>,
    ws: &mut ConflictWorkspace,
    conflicts: &mut ConflictPool,
) -> FarkasLearnResult {
    let (root_lb, root_ub) = root_bounds;
    let Some((b, abs_b_sum)) = accumulate_farkas_ray(model.lp, ray, ws) else {
        return FarkasLearnResult::NoClause;
    };
    if let Some(mut fc) = collect_farkas_candidates(
        model.reduced,
        ws,
        (root_lb, root_ub),
        node_bounds,
        abs_b_sum,
    ) {
        let node_min_act = fc.global_min_act + fc.total_gain;
        let tol = 1e-5
            * (1.0
                + b.abs()
                + fc.global_min_act.abs()
                + node_min_act.abs()
                + 1e-3 * fc.abs_act_sum);
        if b - fc.global_min_act < -tol {
            verify_farkas_ineq_paranoia(model, ws, b, "farkas_global_infeasible");
            return FarkasLearnResult::GlobalInfeasible;
        }
        if b - node_min_act < -tol && !fc.cands.is_empty() {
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
                        conflicts.notify_root_fix(col as usize, root_lb, root_ub);
                        units.push((col, val));
                    }
                }
                conflicts.bump_literals(&units);
                return FarkasLearnResult::UnitFixed;
            }
            let lits = minimize_farkas_literals(&fc.cands, fc.global_min_act, b, tol);
            if lits.len() >= 2 && lits.len() <= MAX_CONFLICT_CLAUSE_LEN {
                verify_clause_paranoia(model, &lits, "farkas_conflict_clause");
                return if conflicts.add_clause(lits) {
                    FarkasLearnResult::ClauseAdded
                } else {
                    FarkasLearnResult::NoClause
                };
            }
        }
    }

    match learn_farkas_uip_conflict(
        model,
        ws,
        b,
        (root_lb, root_ub),
        node_bounds,
        trail,
        conflicts,
    ) {
        UipLearnResult::GlobalInfeasible => FarkasLearnResult::GlobalInfeasible,
        UipLearnResult::UnitFixed => FarkasLearnResult::UnitFixed,
        UipLearnResult::ClauseAdded => FarkasLearnResult::ClauseAdded,
        UipLearnResult::NoClause => FarkasLearnResult::NoClause,
    }
}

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
    let mut work = ray.len() as u64;
    for &(r, raw_y) in ray {
        if r >= lp.num_rows {
            crate::work::add(work.max(1));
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
            crate::work::add(work.max(1));
            return None;
        }
        b += term;
        abs_b_sum += term.abs();
        work = work.saturating_add((lp.row_starts[r + 1] - lp.row_starts[r]) as u64);
        for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
            ws.add_dense(lp.row_cols[pos], yr * lp.row_vals[pos]);
        }
    }
    crate::work::add(work.max(1));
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
    crate::work::add(changes.len() as u64);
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
    }
    if lits.len() == 1 {
        apply_unit_conflict(model, lits[0], root_lb, root_ub, "conflict_unit");
        conflicts.notify_root_fix(lits[0].0 as usize, root_lb, root_ub);
        conflicts.bump_literals(&lits);
    } else if lits.len() <= MAX_CONFLICT_CLAUSE_LEN {
        verify_clause_paranoia(model, &lits, "conflict_clause");
        conflicts.add_clause(lits);
    }
}

pub(super) fn apply_unit_conflict(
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

pub(super) fn verify_clause_paranoia(model: &ConflictModel<'_>, lits: &[(u32, bool)], label: &str) {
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

pub(super) fn verify_gen_clause_paranoia(
    model: &ConflictModel<'_>,
    lits: &[BoundDisjLit],
    label: &str,
) {
    let Some(dbg) = model.debug_sol else { return };
    let raw: Vec<(u32, bool, f64)> = lits.iter().map(|l| (l.col, l.is_lower, l.bound)).collect();
    dbg.check_bound_disjunction(&model.map.reduced_to_orig, &raw, label);
}
