//! Bounded archive of certified safe root LP duals for multi-dual reduced-cost domain fixing.
//!
//! Each retained snapshot stores only active integer/binary variable terms extracted from an
//! `LpStatus::Optimal` root LP solve whose `safe_dual_bound` was independently certified by
//! Neumaier-Shcherbina outward rounding. All snapshots are scoped to a single `model_generation`
//! and invalidated whenever a root restart re-presolves the reduced model.

use crate::index::ColIdx;
use crate::lp::{LpProblem, LpSolution, LpStatus};
use crate::paranoia::DebugSolution;
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, ObjSense, VarType};
use crate::search::BOUND_TOL;
use crate::search::leaf::paranoia_assert_node_not_pruned;

/// Maximum number of distinct certified root LP dual snapshots retained per model generation.
pub(crate) const MAX_ARCHIVED_DUALS: usize = 6;

const MIN_ACTIVE_RC: f64 = 1e-6;
const RC_REL_DIFF_TOL: f64 = 0.15;
const DUAL_DUP_REL_TOL: f64 = 1e-6;
const RC_INTERVAL_SAFETY: f64 = 1e-10;

/// One active integer-variable reduced-cost term from a certified safe dual.
///
/// For any feasible solution `x` satisfying the snapshot's global bounds and cuts:
/// - `rc > 0`: `obj(x) >= min_dual + rc * (x[col] - bound)` with `bound == snap_lb[col]`.
/// - `rc < 0`: `obj(x) >= min_dual + (-rc) * (bound - x[col])` with `bound == snap_ub[col]`.
#[derive(Debug, Clone, Copy)]
struct ActiveRcTerm {
    col: u32,
    rc: f64,
    bound: f64,
}

#[derive(Debug, Clone)]
struct CertifiedDualSnapshot {
    seq: u64,
    min_dual: f64,
    terms: Vec<ActiveRcTerm>,
}

/// Bounded per-generation archive of distinct certified root LP dual snapshots.
#[derive(Debug, Clone)]
pub(crate) struct RootDualArchive {
    enabled: bool,
    model_generation: u64,
    num_cols: usize,
    next_seq: u64,
    snapshots: Vec<CertifiedDualSnapshot>,
}

impl Default for RootDualArchive {
    fn default() -> Self {
        Self::new(true)
    }
}

impl RootDualArchive {
    #[must_use]
    pub(crate) const fn new(enabled: bool) -> Self {
        Self {
            enabled,
            model_generation: 0,
            num_cols: 0,
            next_seq: 0,
            snapshots: Vec::new(),
        }
    }

    pub(crate) fn ensure_generation(&mut self, model_generation: u64, num_cols: usize) {
        if self.model_generation != model_generation || self.num_cols != num_cols {
            self.snapshots.clear();
            self.next_seq = 0;
            self.model_generation = model_generation;
            self.num_cols = num_cols;
        }
    }

    #[cfg(test)]
    pub(crate) const fn len(&self) -> usize {
        self.snapshots.len()
    }

    #[cfg(test)]
    pub(crate) const fn is_empty(&self) -> bool {
        self.snapshots.is_empty()
    }

    /// Records a certified safe dual snapshot from an optimal root LP solve if distinct.
    ///
    /// Returns the sequence identifier of the stored (or matching/dominating) snapshot, or `None`
    /// if the archive is disabled, the solve is not `Optimal` with a finite certified
    /// `safe_dual_bound`, no unfixed integer variable has an active reduced cost, or the snapshot
    /// was dropped in favor of strictly stronger archived duals.
    pub(crate) fn try_record(
        &mut self,
        model_generation: u64,
        reduced: &MipProblem,
        lp: &LpProblem,
        sol: &LpSolution,
    ) -> Option<u64> {
        let n = reduced.num_vars();
        self.ensure_generation(model_generation, n);
        if !self.enabled || sol.status != LpStatus::Optimal {
            return None;
        }
        let exact_dual = sol.safe_dual_bound?;
        let min_dual = exact_dual.to_min(lp.orig_sense).value();
        if !min_dual.is_finite()
            || lp.num_cols != n
            || lp.col_lb.len() != n
            || lp.col_ub.len() != n
            || sol.reduced_costs.len() != n
        {
            return None;
        }

        let terms = extract_active_rc_terms(reduced, lp, &sol.reduced_costs);
        if terms.is_empty() {
            return None;
        }
        self.insert_snapshot(min_dual, terms)
    }

    fn alloc_seq(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        seq
    }

    fn insert_snapshot(&mut self, min_dual: f64, terms: Vec<ActiveRcTerm>) -> Option<u64> {
        let mut dominated_indices = Vec::new();
        for (idx, existing) in self.snapshots.iter().enumerate() {
            let rel = compare_snapshots(existing, min_dual, &terms);
            if rel.existing_dominates_cand {
                return Some(existing.seq);
            }
            if rel.cand_dominates_existing {
                dominated_indices.push(idx);
                continue;
            }
            if rel.near_duplicate {
                let tol = DUAL_DUP_REL_TOL * (1.0 + existing.min_dual.abs());
                if min_dual > existing.min_dual + tol {
                    let seq = self.alloc_seq();
                    self.snapshots[idx] = CertifiedDualSnapshot {
                        seq,
                        min_dual,
                        terms,
                    };
                    return Some(seq);
                }
                return Some(existing.seq);
            }
        }

        if let Some(&first_dom) = dominated_indices.first() {
            let seq = self.alloc_seq();
            self.snapshots[first_dom] = CertifiedDualSnapshot {
                seq,
                min_dual,
                terms,
            };
            for &extra_idx in dominated_indices.iter().skip(1).rev() {
                self.snapshots.swap_remove(extra_idx);
            }
            return Some(seq);
        }

        if self.snapshots.len() < MAX_ARCHIVED_DUALS {
            let seq = self.alloc_seq();
            self.snapshots.push(CertifiedDualSnapshot {
                seq,
                min_dual,
                terms,
            });
            return Some(seq);
        }

        let worst_idx = self
            .snapshots
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                a.min_dual
                    .total_cmp(&b.min_dual)
                    .then_with(|| a.seq.cmp(&b.seq))
            })
            .map(|(i, _)| i)?;
        let worst_dual = self.snapshots[worst_idx].min_dual;
        let tol = DUAL_DUP_REL_TOL * (1.0 + worst_dual.abs());
        if min_dual >= worst_dual - tol {
            let seq = self.alloc_seq();
            self.snapshots[worst_idx] = CertifiedDualSnapshot {
                seq,
                min_dual,
                terms,
            };
            Some(seq)
        } else {
            None
        }
    }
}

struct SnapshotRelation {
    existing_dominates_cand: bool,
    cand_dominates_existing: bool,
    near_duplicate: bool,
}

fn compare_snapshots(
    existing: &CertifiedDualSnapshot,
    cand_dual: f64,
    cand_terms: &[ActiveRcTerm],
) -> SnapshotRelation {
    let mut i = 0usize;
    let mut j = 0usize;
    let a = &existing.terms;
    let b = cand_terms;
    let mut a_has_novel = false;
    let mut b_has_novel = false;
    let mut near_dup = true;

    while i < a.len() && j < b.len() {
        match a[i].col.cmp(&b[j].col) {
            std::cmp::Ordering::Less => {
                a_has_novel = true;
                near_dup = false;
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                b_has_novel = true;
                near_dup = false;
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                let ta = a[i];
                let tb = b[j];
                if ta.rc.signum() == tb.rc.signum() {
                    let abs_a = ta.rc.abs();
                    let abs_b = tb.rc.abs();
                    let a_bound_stricter = if ta.rc > 0.0 {
                        ta.bound < tb.bound - BOUND_TOL
                    } else {
                        ta.bound > tb.bound + BOUND_TOL
                    };
                    let b_bound_stricter = if ta.rc > 0.0 {
                        tb.bound < ta.bound - BOUND_TOL
                    } else {
                        tb.bound > ta.bound + BOUND_TOL
                    };
                    if a_bound_stricter || abs_a > abs_b * (1.0 + 1e-6) {
                        a_has_novel = true;
                    }
                    if b_bound_stricter || abs_b > abs_a * (1.0 + 1e-6) {
                        b_has_novel = true;
                    }
                    let max_abs = abs_a.max(abs_b);
                    if (ta.bound - tb.bound).abs() > BOUND_TOL
                        || (abs_a - abs_b).abs() > RC_REL_DIFF_TOL * max_abs
                    {
                        near_dup = false;
                    }
                } else {
                    a_has_novel = true;
                    b_has_novel = true;
                    near_dup = false;
                }
                i += 1;
                j += 1;
            }
        }
    }
    if i < a.len() {
        a_has_novel = true;
        near_dup = false;
    }
    if j < b.len() {
        b_has_novel = true;
        near_dup = false;
    }

    SnapshotRelation {
        existing_dominates_cand: existing.min_dual >= cand_dual - 1e-9 && !b_has_novel,
        cand_dominates_existing: cand_dual >= existing.min_dual - 1e-9 && !a_has_novel,
        near_duplicate: near_dup,
    }
}

fn extract_active_rc_terms(
    reduced: &MipProblem,
    lp: &LpProblem,
    reduced_costs: &[f64],
) -> Vec<ActiveRcTerm> {
    let n = reduced.num_vars();
    let mut terms = Vec::new();
    for j in 0..n {
        if !matches!(reduced.vars[j].var_type, VarType::Binary | VarType::Integer) {
            continue;
        }
        let lb = lp.col_lb[j];
        let ub = lp.col_ub[j];
        if lb.is_finite() && ub.is_finite() && ub - lb <= 0.5 {
            continue;
        }
        let rc = reduced_costs[j];
        if !rc.is_finite() {
            continue;
        }
        if rc > MIN_ACTIVE_RC && lb.is_finite() {
            terms.push(ActiveRcTerm {
                col: j as u32,
                rc,
                bound: lb,
            });
        } else if rc < -MIN_ACTIVE_RC && ub.is_finite() {
            terms.push(ActiveRcTerm {
                col: j as u32,
                rc,
                bound: ub,
            });
        }
    }
    terms
}

/// Parameters for applying root reduced-cost fixing across the current LP dual and archived duals.
pub(crate) struct MultiDualRcFixInput<'a> {
    pub(crate) model_generation: u64,
    pub(crate) reduced: &'a MipProblem,
    pub(crate) map: &'a PresolveMap,
    pub(crate) orig_sense: ObjSense,
    pub(crate) min_obj_offset: f64,
    pub(crate) inc_min_obj: f64,
    pub(crate) current_sol: &'a LpSolution,
}

/// Outcome of multi-dual root reduced-cost fixing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MultiDualRcOutcome {
    Fixed {
        current_fixed: usize,
        extra_archived_fixed: usize,
    },
    Fathomed,
}

#[cfg(test)]
impl MultiDualRcOutcome {
    #[inline]
    #[must_use]
    pub(crate) const fn total_fixed(self) -> usize {
        match self {
            Self::Fixed {
                current_fixed,
                extra_archived_fixed,
            } => current_fixed + extra_archived_fixed,
            Self::Fathomed => 0,
        }
    }
}

#[inline]
fn rc_gap_tol(inc_min_obj: f64, min_obj_offset: f64) -> f64 {
    let off = if min_obj_offset.is_finite() {
        min_obj_offset
    } else {
        0.0
    };
    let unshifted = (inc_min_obj - off).abs();
    1e-4 * (1.0 + unshifted) + 1e-9 * inc_min_obj.abs()
}

fn apply_rc_term(
    term: ActiveRcTerm,
    gap: f64,
    map: &PresolveMap,
    lp: &mut LpProblem,
    debug_sol: Option<&DebugSolution>,
    tag: (&str, &str),
) -> Result<bool, ()> {
    let j = term.col as usize;
    if term.rc > MIN_ACTIVE_RC {
        if lp.col_lb[j] < term.bound - BOUND_TOL {
            #[cfg(feature = "paranoia")]
            panic!(
                "PARANOIA root multi-dual RC: global lb loosened on col {j} ({} < {})",
                lp.col_lb[j], term.bound
            );
            #[cfg(not(feature = "paranoia"))]
            return Ok(false);
        }
        let d_safe = term.rc - RC_INTERVAL_SAFETY * (1.0 + term.rc);
        let new_ub = (term.bound + gap / d_safe + 1e-6).floor();
        if !new_ub.is_finite() {
            return Ok(false);
        }
        if new_ub < lp.col_lb[j] - BOUND_TOL {
            paranoia_assert_node_not_pruned(debug_sol.is_some(), tag.0);
            return Err(());
        }
        if new_ub < lp.col_ub[j] - 0.5 {
            let orig_c = ColIdx(map.reduced_to_orig[j] as u32);
            if let Some(dbg) = debug_sol {
                dbg.check_var_bound(orig_c, lp.col_lb[j], new_ub, tag.0);
            }
            lp.col_ub[j] = new_ub;
            return Ok(true);
        }
    } else if term.rc < -MIN_ACTIVE_RC {
        if lp.col_ub[j] > term.bound + BOUND_TOL {
            #[cfg(feature = "paranoia")]
            panic!(
                "PARANOIA root multi-dual RC: global ub loosened on col {j} ({} > {})",
                lp.col_ub[j], term.bound
            );
            #[cfg(not(feature = "paranoia"))]
            return Ok(false);
        }
        let abs_d = -term.rc;
        let abs_d_safe = abs_d - RC_INTERVAL_SAFETY * (1.0 + abs_d);
        let new_lb = (term.bound - gap / abs_d_safe - 1e-6).ceil();
        if !new_lb.is_finite() {
            return Ok(false);
        }
        if new_lb > lp.col_ub[j] + BOUND_TOL {
            paranoia_assert_node_not_pruned(debug_sol.is_some(), tag.1);
            return Err(());
        }
        if new_lb > lp.col_lb[j] + 0.5 {
            let orig_c = ColIdx(map.reduced_to_orig[j] as u32);
            if let Some(dbg) = debug_sol {
                dbg.check_var_bound(orig_c, new_lb, lp.col_ub[j], tag.1);
            }
            lp.col_lb[j] = new_lb;
            return Ok(true);
        }
    }
    Ok(false)
}

fn apply_current_sol_rc(
    input: &MultiDualRcFixInput<'_>,
    lp: &mut LpProblem,
    debug_sol: Option<&DebugSolution>,
) -> Result<usize, ()> {
    if input.current_sol.status != LpStatus::Optimal {
        return Ok(0);
    }
    let Some(exact_dual) = input.current_sol.safe_dual_bound else {
        return Ok(0);
    };
    let root_min_dual = exact_dual.to_min(input.orig_sense).value();
    let gap =
        (input.inc_min_obj - root_min_dual) + rc_gap_tol(input.inc_min_obj, input.min_obj_offset);
    if !gap.is_finite() || gap < 0.0 {
        return Ok(0);
    }
    let n = lp.num_cols.min(input.reduced.num_vars());
    if input.current_sol.reduced_costs.len() < n {
        return Ok(0);
    }
    let mut fixed = 0usize;
    for j in 0..n {
        if !matches!(
            input.reduced.vars[j].var_type,
            VarType::Binary | VarType::Integer
        ) {
            continue;
        }
        let d = input.current_sol.reduced_costs[j];
        if !d.is_finite() {
            continue;
        }
        let term = if d > MIN_ACTIVE_RC && lp.col_lb[j].is_finite() {
            ActiveRcTerm {
                col: j as u32,
                rc: d,
                bound: lp.col_lb[j],
            }
        } else if d < -MIN_ACTIVE_RC && lp.col_ub[j].is_finite() {
            ActiveRcTerm {
                col: j as u32,
                rc: d,
                bound: lp.col_ub[j],
            }
        } else {
            continue;
        };
        if apply_rc_term(
            term,
            gap,
            input.map,
            lp,
            debug_sol,
            ("root_rc_fix_ub", "root_rc_fix_lb"),
        )? {
            fixed += 1;
        }
    }
    Ok(fixed)
}

/// Applies sound global reduced-cost fixing at the root using the current LP dual first,
/// followed by all other distinct certified safe dual snapshots in `archive`.
pub(crate) fn apply_multi_dual_root_rc_fixing(
    archive: &mut RootDualArchive,
    input: &MultiDualRcFixInput<'_>,
    lp: &mut LpProblem,
    debug_sol: Option<&DebugSolution>,
) -> MultiDualRcOutcome {
    archive.ensure_generation(input.model_generation, input.reduced.num_vars());
    // Record the current LP dual BEFORE mutating `lp.col_lb`/`lp.col_ub` so its stored bounds
    // match the exact bounds under which `current_sol.safe_dual_bound` was certified.
    let current_seq =
        archive.try_record(input.model_generation, input.reduced, lp, input.current_sol);

    let Ok(current_fixed) = apply_current_sol_rc(input, lp, debug_sol) else {
        return MultiDualRcOutcome::Fathomed;
    };
    if !archive.enabled || archive.snapshots.is_empty() {
        return MultiDualRcOutcome::Fixed {
            current_fixed,
            extra_archived_fixed: 0,
        };
    }

    let mut order: Vec<usize> = (0..archive.snapshots.len())
        .filter(|&i| Some(archive.snapshots[i].seq) != current_seq)
        .collect();
    order.sort_by(|&a, &b| {
        archive.snapshots[b]
            .min_dual
            .total_cmp(&archive.snapshots[a].min_dual)
            .then_with(|| archive.snapshots[b].seq.cmp(&archive.snapshots[a].seq))
    });

    let mut extra_archived_fixed = 0usize;
    let pad = rc_gap_tol(input.inc_min_obj, input.min_obj_offset);
    for idx in order {
        let snap = &archive.snapshots[idx];
        let gap = (input.inc_min_obj - snap.min_dual) + pad;
        if !gap.is_finite() || gap < 0.0 {
            continue;
        }
        for &term in &snap.terms {
            match apply_rc_term(
                term,
                gap,
                input.map,
                lp,
                debug_sol,
                ("root_rc_multi_dual_ub", "root_rc_multi_dual_lb"),
            ) {
                Ok(true) => extra_archived_fixed += 1,
                Ok(false) => {}
                Err(()) => return MultiDualRcOutcome::Fathomed,
            }
        }
    }

    MultiDualRcOutcome::Fixed {
        current_fixed,
        extra_archived_fixed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::{DualSimplexSolver, LpConfig};
    use crate::problem::{ConstraintRow, RowSense, Variable};
    use crate::search::types::to_min_obj;
    use crate::solve::{SolveConfig, solve_mip};
    use crate::stats::SolveStatus;
    use crate::toggles::Component;

    fn identity_map(n: usize) -> PresolveMap {
        PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: vec![None; n],
            postsolve_ops: Vec::new(),
        }
    }

    /// Builds a MIP with two complementary valid constraints `x1 + x3 >= 1` and `x0 + x3 >= 1`,
    /// binary `x0, x1, x3`, and general integer `x2 in [0, 4]`, parameterized by sense & offset.
    ///
    /// Optimal integer solution is `(x0=0, x1=0, x2=0, x3=1)` with canonical min obj `5 + min_off`.
    /// - Dual A (relaxation with `x1 + x3 >= 1`): `min_dual = 5 + min_off`, `rc = [5, 0, 2, 0]`.
    /// - Dual B (relaxation with `x0 + x3 >= 1`): `min_dual = 5 + min_off`, `rc = [0, 5, 2, 0]`.
    /// - Dual C (relaxation with `x0 + x1 + x3 >= 1` and `x0, x1` basic): `rc = [0, 0, 2, 0]`.
    fn complementary_dual_mip(sense: ObjSense, obj_offset: f64) -> MipProblem {
        let sign = match sense {
            ObjSense::Minimize => 1.0,
            ObjSense::Maximize => -1.0,
        };
        MipProblem::new(
            "complementary_dual_rc".to_string(),
            "obj".to_string(),
            sense,
            obj_offset,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: sign * 5.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: sign * 5.0,
                },
                Variable {
                    name: "x2".to_string(),
                    var_type: VarType::Integer,
                    lb: 0.0,
                    ub: 4.0,
                    obj: sign * 2.0,
                },
                Variable {
                    name: "x3".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: sign * 5.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "r0".to_string(),
                    sense: RowSense::Ge,
                    lhs: 1.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(3)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "r1".to_string(),
                    sense: RowSense::Ge,
                    lhs: 1.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(1), ColIdx(3)],
                    vals: vec![1.0, 1.0],
                },
            ],
        )
    }

    fn solve_subset_lp(prob: &MipProblem, keep_row: usize) -> (LpProblem, LpSolution) {
        let mut sub = prob.clone();
        sub.rows = vec![prob.rows[keep_row].clone()];
        let lp = LpProblem::from_mip(&sub, None, None);
        let mut solver = DualSimplexSolver::new(&lp, true);
        let sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &LpConfig::default());
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!(sol.safe_dual_bound.is_some());
        (lp, sol)
    }

    #[test]
    fn multi_dual_fixes_strictly_more_than_either_dual_alone_across_senses_and_offsets() {
        for (sense, offset) in [
            (ObjSense::Minimize, 0.0),
            (ObjSense::Minimize, 1_000_000.0),
            (ObjSense::Maximize, 0.0),
            (ObjSense::Maximize, -1_000_000.0),
            (ObjSense::Maximize, 500_000.0),
        ] {
            let prob = complementary_dual_mip(sense, offset);
            let map = identity_map(prob.num_vars());
            let min_off = to_min_obj(sense, offset);
            // Incumbent `(x0=0, x1=0, x2=1, x3=1)` has min_obj = min_off + 7.0 (gap = 2.0 vs dual 5.0).
            // Strictly better debug solution `(0, 0, 0, 1)` has min_obj = min_off + 5.0.
            let inc_min = min_off + 7.0;
            let dbg = DebugSolution::new(vec![0.0, 0.0, 0.0, 1.0], 1e-6);

            // Dual A (from row r1: x1 + x3 >= 1) has rc = [5, 0, 2, 0]: fixes x0=0 and x2<=1, NOT x1.
            let (lp_a, sol_a) = solve_subset_lp(&prob, 1);
            assert!(sol_a.reduced_costs[0] > 4.9 && sol_a.reduced_costs[1].abs() < 1e-6);

            // Dual B (from row r0: x0 + x3 >= 1) has rc = [0, 5, 2, 0]: fixes x1=0 and x2<=1, NOT x0.
            let (_lp_b, sol_b) = solve_subset_lp(&prob, 0);
            assert!(sol_b.reduced_costs[1] > 4.9 && sol_b.reduced_costs[0].abs() < 1e-6);

            // Dual A alone:
            let mut lp_only_a = LpProblem::from_mip(&prob, None, None);
            let mut arch_a = RootDualArchive::new(false);
            let out_a = apply_multi_dual_root_rc_fixing(
                &mut arch_a,
                &MultiDualRcFixInput {
                    model_generation: 0,
                    reduced: &prob,
                    map: &map,
                    orig_sense: sense,
                    min_obj_offset: min_off,
                    inc_min_obj: inc_min,
                    current_sol: &sol_a,
                },
                &mut lp_only_a,
                Some(&dbg),
            );
            assert_eq!(
                out_a,
                MultiDualRcOutcome::Fixed {
                    current_fixed: 2,
                    extra_archived_fixed: 0,
                }
            );
            assert_eq!(lp_only_a.col_ub[0], 0.0);
            assert_eq!(lp_only_a.col_ub[1], 1.0);
            assert_eq!(lp_only_a.col_ub[2], 1.0);

            // Dual B alone:
            let mut lp_only_b = LpProblem::from_mip(&prob, None, None);
            let mut arch_b = RootDualArchive::new(false);
            let out_b = apply_multi_dual_root_rc_fixing(
                &mut arch_b,
                &MultiDualRcFixInput {
                    model_generation: 0,
                    reduced: &prob,
                    map: &map,
                    orig_sense: sense,
                    min_obj_offset: min_off,
                    inc_min_obj: inc_min,
                    current_sol: &sol_b,
                },
                &mut lp_only_b,
                Some(&dbg),
            );
            assert_eq!(
                out_b,
                MultiDualRcOutcome::Fixed {
                    current_fixed: 2,
                    extra_archived_fixed: 0,
                }
            );
            assert_eq!(lp_only_b.col_ub[0], 1.0);
            assert_eq!(lp_only_b.col_ub[1], 0.0);
            assert_eq!(lp_only_b.col_ub[2], 1.0);

            // Retaining Dual A + applying Dual B fixes strictly more (both x0=0, x1=0, and x2<=1)!
            let mut lp_both = LpProblem::from_mip(&prob, None, None);
            let mut arch_both = RootDualArchive::new(true);
            assert!(arch_both.try_record(0, &prob, &lp_a, &sol_a).is_some());
            let out_both = apply_multi_dual_root_rc_fixing(
                &mut arch_both,
                &MultiDualRcFixInput {
                    model_generation: 0,
                    reduced: &prob,
                    map: &map,
                    orig_sense: sense,
                    min_obj_offset: min_off,
                    inc_min_obj: inc_min,
                    current_sol: &sol_b,
                },
                &mut lp_both,
                Some(&dbg),
            );
            assert_eq!(
                out_both,
                MultiDualRcOutcome::Fixed {
                    current_fixed: 2,
                    extra_archived_fixed: 1,
                }
            );
            assert_eq!(lp_both.col_ub[0], 0.0);
            assert_eq!(lp_both.col_ub[1], 0.0);
            assert_eq!(lp_both.col_ub[2], 1.0);
            assert!(out_both.total_fixed() > out_a.total_fixed());
            assert!(out_both.total_fixed() > out_b.total_fixed());
            assert_eq!(arch_both.len(), 2);
        }
    }

    #[test]
    fn archived_dual_fixes_variable_even_when_current_dual_fixes_zero() {
        // Current LP has a degenerate dual where x0 has rc=0 (fixing 0 vars),
        // while an earlier certified dual has rc(x0)=-5 at ub=1 (fixing x0 >= 1, lower bound!)
        // and general integer x1 in [0, 4] has rc(x1)=-2 at ub=4 (tightening x1 >= 3!).
        let prob = MipProblem::new(
            "lb_tighten_archived_only".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            250.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -5.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Integer,
                    lb: 0.0,
                    ub: 4.0,
                    obj: -2.0,
                },
                Variable {
                    name: "x2".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 0.0,
                },
            ],
            vec![ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 10.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![1.0, 1.0, 1.0],
            }],
        );
        let map = identity_map(3);
        let lp_a = LpProblem::from_mip(&prob, None, None);
        let mut solver_a = DualSimplexSolver::new(&lp_a, true);
        let sol_a =
            solver_a.solve_with_bounds(&lp_a.col_lb, &lp_a.col_ub, None, &LpConfig::default());
        assert_eq!(sol_a.status, LpStatus::Optimal);
        assert!(sol_a.safe_dual_bound.is_some());
        // Dual A has min_dual = 250 - 5 - 8 = 237, rc = [-5, -2, 0].
        assert!(sol_a.reduced_costs[0] < -4.9);
        assert!(sol_a.reduced_costs[1] < -1.9);

        // Build a second certified LP with an uncertified safe_dual_bound=None (e.g. numerical
        // recovery failure on final cut round) so current_sol fixes 0 vars on its own.
        let mut sol_b = sol_a.clone();
        sol_b.safe_dual_bound = None;

        let mut lp = lp_a.clone();
        let mut arch = RootDualArchive::new(true);
        assert!(arch.try_record(0, &prob, &lp_a, &sol_a).is_some());

        // Optimal solution is (1, 4, 0) with obj = 237; incumbent is 239 (gap = 2.0).
        // Dual A fixes x0 >= ceil(1 - 2/5) = 1 and tightens x1 >= ceil(4 - 2/2) = 3!
        let dbg = DebugSolution::new(vec![1.0, 4.0, 0.0], 1e-6);
        let out = apply_multi_dual_root_rc_fixing(
            &mut arch,
            &MultiDualRcFixInput {
                model_generation: 0,
                reduced: &prob,
                map: &map,
                orig_sense: ObjSense::Minimize,
                min_obj_offset: 250.0,
                inc_min_obj: 239.0,
                current_sol: &sol_b,
            },
            &mut lp,
            Some(&dbg),
        );
        assert_eq!(
            out,
            MultiDualRcOutcome::Fixed {
                current_fixed: 0,
                extra_archived_fixed: 2,
            }
        );
        assert_eq!(lp.col_lb[0], 1.0);
        assert_eq!(lp.col_lb[1], 3.0);
    }

    fn certify_dual_sol(
        lp: &LpProblem,
        base: &LpSolution,
        row_duals: Vec<f64>,
        reduced_costs: Vec<f64>,
    ) -> LpSolution {
        let mut sol = base.clone();
        sol.row_duals = row_duals;
        sol.reduced_costs = reduced_costs;
        let bound = crate::lp::compute_safe_dual_bound(
            lp.min_obj_offset,
            (&lp.col_lb, &lp.col_ub),
            (&lp.row_lhs, &lp.row_rhs),
            &sol.row_duals,
            &sol.reduced_costs,
        );
        assert!(bound.is_some(), "dual must certify");
        sol.safe_dual_bound = bound.map(crate::types::ExactLpDual);
        sol
    }

    #[test]
    fn contradictory_certified_duals_fathom_root_cleanly() {
        // min 5*x1 + 5*x2 s.t. x1 - x0 >= 0 (r0), x2 + x0 >= 1 (r1), x0,x1,x2 in {0,1}.
        // True MIP opt = 5.0. Under cutoff 2.0:
        // - y_A = (5, 0) certifies L_A = 0, rc_A(x0) = +5 => x0 <= 0 (does not fathom alone).
        // - y_B = (0, 5) certifies L_B = 0, rc_B(x0) = -5 => x0 >= 1 (does not fathom alone).
        // Retaining both immediately proves x0 <= 0 AND x0 >= 1 => Fathomed.
        let bin = |name: &str, obj: f64| Variable {
            name: name.to_string(),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj,
        };
        let prob = MipProblem::new(
            "contradictory_duals_fathom".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![bin("x0", 0.0), bin("x1", 5.0), bin("x2", 5.0)],
            vec![
                ConstraintRow {
                    name: "r0".to_string(),
                    sense: RowSense::Ge,
                    lhs: 0.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(1), ColIdx(0)],
                    vals: vec![1.0, -1.0],
                },
                ConstraintRow {
                    name: "r1".to_string(),
                    sense: RowSense::Ge,
                    lhs: 1.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(2), ColIdx(0)],
                    vals: vec![1.0, 1.0],
                },
            ],
        );
        let map = identity_map(3);
        let lp = LpProblem::from_mip(&prob, None, None);
        let base_sol = DualSimplexSolver::new(&lp, true).solve_with_bounds(
            &lp.col_lb,
            &lp.col_ub,
            None,
            &LpConfig::default(),
        );
        assert_eq!(base_sol.status, LpStatus::Optimal);

        let sol_a = certify_dual_sol(&lp, &base_sol, vec![5.0, 0.0], vec![5.0, 0.0, 5.0]);
        let sol_b = certify_dual_sol(&lp, &base_sol, vec![0.0, 5.0], vec![-5.0, 5.0, 0.0]);

        let mut lp_a_only = lp.clone();
        let mut arch_off = RootDualArchive::new(false);
        let out_a = apply_multi_dual_root_rc_fixing(
            &mut arch_off,
            &MultiDualRcFixInput {
                model_generation: 0,
                reduced: &prob,
                map: &map,
                orig_sense: ObjSense::Minimize,
                min_obj_offset: 0.0,
                inc_min_obj: 2.0,
                current_sol: &sol_a,
            },
            &mut lp_a_only,
            None,
        );
        assert_eq!(
            out_a,
            MultiDualRcOutcome::Fixed {
                current_fixed: 2,
                extra_archived_fixed: 0,
            }
        );

        let mut lp_both = lp.clone();
        let mut arch_both = RootDualArchive::new(true);
        assert!(arch_both.try_record(0, &prob, &lp, &sol_a).is_some());
        let out_both = apply_multi_dual_root_rc_fixing(
            &mut arch_both,
            &MultiDualRcFixInput {
                model_generation: 0,
                reduced: &prob,
                map: &map,
                orig_sense: ObjSense::Minimize,
                min_obj_offset: 0.0,
                inc_min_obj: 2.0,
                current_sol: &sol_b,
            },
            &mut lp_both,
            None,
        );
        assert_eq!(out_both, MultiDualRcOutcome::Fathomed);
    }

    #[test]
    fn archive_invalidates_on_model_generation_bump_and_rejects_uncertified_duals() {
        let prob = complementary_dual_mip(ObjSense::Minimize, 0.0);
        let (lp_a, mut sol_a) = solve_subset_lp(&prob, 1);
        let mut arch = RootDualArchive::new(true);

        // Uncertified dual (`safe_dual_bound: None`) must never be recorded.
        let mut uncertified = sol_a.clone();
        uncertified.safe_dual_bound = None;
        assert!(arch.try_record(0, &prob, &lp_a, &uncertified).is_none());
        assert!(arch.is_empty());

        // Non-optimal status must never be recorded even if safe_dual_bound is Some.
        sol_a.status = LpStatus::DualCutoff;
        assert!(arch.try_record(0, &prob, &lp_a, &sol_a).is_none());
        assert!(arch.is_empty());

        // Certified optimal dual records cleanly at generation 0.
        sol_a.status = LpStatus::Optimal;
        let seq0 = arch.try_record(0, &prob, &lp_a, &sol_a);
        assert!(seq0.is_some());
        assert_eq!(arch.len(), 1);

        // Duplicate recording does not grow the archive.
        let seq_dup = arch.try_record(0, &prob, &lp_a, &sol_a);
        assert_eq!(seq_dup, seq0);
        assert_eq!(arch.len(), 1);

        // Bumping `model_generation` (root restart / re-presolve) clears all prior snapshots.
        arch.ensure_generation(1, prob.num_vars());
        assert!(arch.is_empty());

        // Applying fixing at generation 1 with a new generation never reuses generation 0 snapshots.
        assert!(arch.try_record(0, &prob, &lp_a, &sol_a).is_some());
        assert_eq!(arch.len(), 1);
        let mut lp = LpProblem::from_mip(&prob, None, None);
        let map = identity_map(prob.num_vars());
        let mut empty_sol = sol_a;
        empty_sol.safe_dual_bound = None;
        let out = apply_multi_dual_root_rc_fixing(
            &mut arch,
            &MultiDualRcFixInput {
                model_generation: 1,
                reduced: &prob,
                map: &map,
                orig_sense: ObjSense::Minimize,
                min_obj_offset: 0.0,
                inc_min_obj: 7.0,
                current_sol: &empty_sol,
            },
            &mut lp,
            None,
        );
        assert_eq!(
            out,
            MultiDualRcOutcome::Fixed {
                current_fixed: 0,
                extra_archived_fixed: 0,
            }
        );
        assert!(arch.is_empty());
        assert_eq!(lp.col_ub[0], 1.0);
    }

    #[test]
    fn archive_respects_capacity_bound_and_keeps_strongest_distinct_duals() {
        let n = 10usize;
        let vars: Vec<Variable> = (0..n)
            .map(|i| Variable {
                name: format!("x{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 1.0,
            })
            .collect();
        let prob = MipProblem::new(
            "cap_test".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            Vec::new(),
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let base_sol = DualSimplexSolver::new(&lp, true).solve_with_bounds(
            &lp.col_lb,
            &lp.col_ub,
            None,
            &LpConfig::default(),
        );
        let mut arch = RootDualArchive::new(true);

        for k in 0..n {
            let mut sol = base_sol.clone();
            sol.reduced_costs = vec![0.0; n];
            sol.reduced_costs[k] = 5.0;
            sol.safe_dual_bound = Some(crate::types::ExactLpDual(k as f64));
            assert!(arch.try_record(0, &prob, &lp, &sol).is_some());
            assert!(arch.len() <= MAX_ARCHIVED_DUALS);
        }
        assert_eq!(arch.len(), MAX_ARCHIVED_DUALS);
        let min_retained = arch
            .snapshots
            .iter()
            .map(|s| s.min_dual)
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_retained >= (n - MAX_ARCHIVED_DUALS) as f64 - 1e-9,
            "archive should keep highest-dual snapshots, min retained was {min_retained}"
        );
    }

    #[test]
    fn end_to_end_solve_mip_multi_dual_matches_single_dual_with_debug_solution() {
        for (sense, offset) in [(ObjSense::Minimize, 123.5), (ObjSense::Maximize, -123.5)] {
            let prob = complementary_dual_mip(sense, offset);
            let dbg = DebugSolution::new(vec![0.0, 0.0, 0.0, 1.0], 1e-6);
            let cfg_on = SolveConfig {
                time_limit_s: 5.0,
                seed: 42,
                debug_solution: Some(dbg.clone()),
                ..SolveConfig::default()
            };
            let mut cfg_off = cfg_on.clone();
            cfg_off.toggles.disable(Component::MultiDualRc);

            let out_on = solve_mip(&prob, &cfg_on);
            let out_off = solve_mip(&prob, &cfg_off);
            assert_eq!(out_on.stats.status, SolveStatus::Optimal);
            assert_eq!(out_off.stats.status, SolveStatus::Optimal);
            let expected = match sense {
                ObjSense::Minimize => offset + 5.0,
                ObjSense::Maximize => offset - 5.0,
            };
            assert!(
                out_on
                    .stats
                    .primal_bound
                    .is_some_and(|v| (v - expected).abs() < 1e-6)
            );
            assert!(
                out_off
                    .stats
                    .primal_bound
                    .is_some_and(|v| (v - expected).abs() < 1e-6)
            );
        }
    }
}
