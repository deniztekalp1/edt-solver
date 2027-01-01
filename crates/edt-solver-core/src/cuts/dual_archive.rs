use crate::index::ColIdx;
use crate::lp::{LpProblem, LpSolution, LpStatus};
use crate::paranoia::DebugSolution;
use crate::paranoia::assert_node_not_pruned as paranoia_assert_node_not_pruned;
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, ObjSense, VarType};
use crate::solution::BOUND_TOL;

pub(crate) const MAX_ARCHIVED_DUALS: usize = 6;

const MIN_ACTIVE_RC: f64 = 1e-6;
const RC_REL_DIFF_TOL: f64 = 0.15;
const DUAL_DUP_REL_TOL: f64 = 1e-6;
const RC_INTERVAL_SAFETY: f64 = 1e-10;

#[derive(Debug, Clone, Copy)]
enum RcBound {
    AtLb { lb: f64, pos_rc: f64 },
    AtUb { ub: f64, neg_rc: f64 },
}

#[derive(Debug, Clone, Copy)]
struct ActiveRcTerm {
    col: u32,
    bound: RcBound,
}

#[derive(Debug, Clone)]
struct CertifiedDualSnapshot {
    seq: u64,
    min_dual: f64,
    terms: Vec<ActiveRcTerm>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RecordOutcome {
    Stored(u64),
    DominatedByExisting,
    DuplicateOf(u64),
    Skipped,
}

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

    pub(crate) fn try_record(
        &mut self,
        model_generation: u64,
        reduced: &MipProblem,
        lp: &LpProblem,
        sol: &LpSolution,
    ) -> RecordOutcome {
        let n = reduced.num_vars();
        self.ensure_generation(model_generation, n);
        if !self.enabled || sol.status != LpStatus::Optimal {
            return RecordOutcome::Skipped;
        }
        let Some(exact_dual) = sol.safe_dual_bound else {
            return RecordOutcome::Skipped;
        };
        let min_dual = exact_dual.to_min(lp.orig_sense).value();
        if !min_dual.is_finite()
            || lp.num_cols != n
            || lp.col_lb.len() != n
            || lp.col_ub.len() != n
            || sol.reduced_costs.len() != n
        {
            return RecordOutcome::Skipped;
        }

        let terms = extract_active_rc_terms(reduced, lp, &sol.reduced_costs);
        if terms.is_empty() {
            return RecordOutcome::Skipped;
        }
        self.insert_snapshot(min_dual, terms)
    }

    fn alloc_seq(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        seq
    }

    fn insert_snapshot(&mut self, min_dual: f64, terms: Vec<ActiveRcTerm>) -> RecordOutcome {
        let mut dominated_indices = Vec::new();
        for (idx, existing) in self.snapshots.iter().enumerate() {
            match compare_snapshots(existing, min_dual, &terms) {
                SnapshotRelation::ExistingDominatesCand => {
                    return RecordOutcome::DominatedByExisting;
                }
                SnapshotRelation::CandDominatesExisting => {
                    dominated_indices.push(idx);
                }
                SnapshotRelation::NearDuplicate => {
                    let tol = DUAL_DUP_REL_TOL * (1.0 + existing.min_dual.abs());
                    if min_dual > existing.min_dual + tol {
                        let seq = self.alloc_seq();
                        self.snapshots[idx] = CertifiedDualSnapshot {
                            seq,
                            min_dual,
                            terms,
                        };
                        return RecordOutcome::Stored(seq);
                    }
                    return RecordOutcome::DuplicateOf(existing.seq);
                }
                SnapshotRelation::Distinct => {}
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
            return RecordOutcome::Stored(seq);
        }

        if self.snapshots.len() < MAX_ARCHIVED_DUALS {
            let seq = self.alloc_seq();
            self.snapshots.push(CertifiedDualSnapshot {
                seq,
                min_dual,
                terms,
            });
            return RecordOutcome::Stored(seq);
        }

        let Some(worst_idx) = self
            .snapshots
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                a.min_dual
                    .total_cmp(&b.min_dual)
                    .then_with(|| a.seq.cmp(&b.seq))
            })
            .map(|(i, _)| i)
        else {
            return RecordOutcome::Skipped;
        };
        let worst_dual = self.snapshots[worst_idx].min_dual;
        let tol = DUAL_DUP_REL_TOL * (1.0 + worst_dual.abs());
        if min_dual >= worst_dual - tol {
            let seq = self.alloc_seq();
            self.snapshots[worst_idx] = CertifiedDualSnapshot {
                seq,
                min_dual,
                terms,
            };
            RecordOutcome::Stored(seq)
        } else {
            RecordOutcome::Skipped
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SnapshotRelation {
    ExistingDominatesCand,
    CandDominatesExisting,
    NearDuplicate,
    Distinct,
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
                match (a[i].bound, b[j].bound) {
                    (
                        RcBound::AtLb {
                            lb: lb_a,
                            pos_rc: abs_a,
                        },
                        RcBound::AtLb {
                            lb: lb_b,
                            pos_rc: abs_b,
                        },
                    ) => {
                        if lb_a < lb_b - BOUND_TOL || abs_a > abs_b * (1.0 + 1e-6) {
                            a_has_novel = true;
                        }
                        if lb_b < lb_a - BOUND_TOL || abs_b > abs_a * (1.0 + 1e-6) {
                            b_has_novel = true;
                        }
                        let max_abs = abs_a.max(abs_b);
                        if (lb_a - lb_b).abs() > BOUND_TOL
                            || (abs_a - abs_b).abs() > RC_REL_DIFF_TOL * max_abs
                        {
                            near_dup = false;
                        }
                    }
                    (
                        RcBound::AtUb {
                            ub: ub_a,
                            neg_rc: abs_a,
                        },
                        RcBound::AtUb {
                            ub: ub_b,
                            neg_rc: abs_b,
                        },
                    ) => {
                        if ub_a > ub_b + BOUND_TOL || abs_a > abs_b * (1.0 + 1e-6) {
                            a_has_novel = true;
                        }
                        if ub_b > ub_a + BOUND_TOL || abs_b > abs_a * (1.0 + 1e-6) {
                            b_has_novel = true;
                        }
                        let max_abs = abs_a.max(abs_b);
                        if (ub_a - ub_b).abs() > BOUND_TOL
                            || (abs_a - abs_b).abs() > RC_REL_DIFF_TOL * max_abs
                        {
                            near_dup = false;
                        }
                    }
                    _ => {
                        a_has_novel = true;
                        b_has_novel = true;
                        near_dup = false;
                    }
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

    if existing.min_dual >= cand_dual - 1e-9 && !b_has_novel {
        SnapshotRelation::ExistingDominatesCand
    } else if cand_dual >= existing.min_dual - 1e-9 && !a_has_novel {
        SnapshotRelation::CandDominatesExisting
    } else if near_dup {
        SnapshotRelation::NearDuplicate
    } else {
        SnapshotRelation::Distinct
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
                bound: RcBound::AtLb { lb, pos_rc: rc },
            });
        } else if rc < -MIN_ACTIVE_RC && ub.is_finite() {
            terms.push(ActiveRcTerm {
                col: j as u32,
                bound: RcBound::AtUb { ub, neg_rc: -rc },
            });
        }
    }
    terms
}

#[derive(Clone, Copy)]
pub(crate) struct MultiDualRcFixInput<'a> {
    pub(crate) model_generation: u64,
    pub(crate) reduced: &'a MipProblem,
    pub(crate) map: &'a PresolveMap,
    pub(crate) orig_sense: ObjSense,
    pub(crate) min_obj_offset: f64,
    pub(crate) inc_min_obj: f64,
    pub(crate) current_sol: &'a LpSolution,
}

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

fn apply_rc_term_slices(
    term: ActiveRcTerm,
    gap: f64,
    map: &PresolveMap,
    bounds: (&mut [f64], &mut [f64]),
    debug_sol: Option<&DebugSolution>,
    tag: (&str, &str),
) -> Result<bool, ()> {
    let (col_lb, col_ub) = bounds;
    let j = term.col as usize;
    match term.bound {
        RcBound::AtLb { lb, pos_rc } => {
            #[cfg(feature = "paranoia")]
            assert!(
                col_lb[j] >= lb - BOUND_TOL,
                "PARANOIA root multi-dual RC: global lb loosened on col {j} ({} < {lb})",
                col_lb[j]
            );
            if col_lb[j] < lb - BOUND_TOL {
                return Ok(false);
            }
            let d_safe = pos_rc - RC_INTERVAL_SAFETY * (1.0 + pos_rc);
            let new_ub = (lb + gap / d_safe + 1e-6).floor();
            if !new_ub.is_finite() {
                return Ok(false);
            }
            if new_ub < col_lb[j] - BOUND_TOL {
                paranoia_assert_node_not_pruned(debug_sol.is_some(), tag.0);
                return Err(());
            }
            if new_ub < col_ub[j] - 0.5 {
                let orig_c = ColIdx(map.reduced_to_orig[j] as u32);
                if let Some(dbg) = debug_sol {
                    dbg.check_var_bound(orig_c, col_lb[j], new_ub, tag.0);
                }
                col_ub[j] = new_ub;
                return Ok(true);
            }
        }
        RcBound::AtUb { ub, neg_rc } => {
            #[cfg(feature = "paranoia")]
            assert!(
                col_ub[j] <= ub + BOUND_TOL,
                "PARANOIA root multi-dual RC: global ub loosened on col {j} ({} > {ub})",
                col_ub[j]
            );
            if col_ub[j] > ub + BOUND_TOL {
                return Ok(false);
            }
            let abs_d_safe = neg_rc - RC_INTERVAL_SAFETY * (1.0 + neg_rc);
            let new_lb = (ub - gap / abs_d_safe - 1e-6).ceil();
            if !new_lb.is_finite() {
                return Ok(false);
            }
            if new_lb > col_ub[j] + BOUND_TOL {
                paranoia_assert_node_not_pruned(debug_sol.is_some(), tag.1);
                return Err(());
            }
            if new_lb > col_lb[j] + 0.5 {
                let orig_c = ColIdx(map.reduced_to_orig[j] as u32);
                if let Some(dbg) = debug_sol {
                    dbg.check_var_bound(orig_c, new_lb, col_ub[j], tag.1);
                }
                col_lb[j] = new_lb;
                return Ok(true);
            }
        }
    }
    Ok(false)
}

struct CapturedCurrentDual {
    min_dual: f64,
    terms: Vec<ActiveRcTerm>,
}

fn capture_current_sol_rc(
    input: &MultiDualRcFixInput<'_>,
    lp: &LpProblem,
) -> Option<CapturedCurrentDual> {
    if input.current_sol.status != LpStatus::Optimal {
        return None;
    }
    let exact_dual = input.current_sol.safe_dual_bound?;
    let min_dual = exact_dual.to_min(input.orig_sense).value();
    if !min_dual.is_finite() {
        return None;
    }
    let n = lp.num_cols.min(input.reduced.num_vars());
    if input.current_sol.reduced_costs.len() < n {
        return None;
    }
    let mut terms = Vec::new();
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
        if d > MIN_ACTIVE_RC && lp.col_lb[j].is_finite() {
            terms.push(ActiveRcTerm {
                col: j as u32,
                bound: RcBound::AtLb {
                    lb: lp.col_lb[j],
                    pos_rc: d,
                },
            });
        } else if d < -MIN_ACTIVE_RC && lp.col_ub[j].is_finite() {
            terms.push(ActiveRcTerm {
                col: j as u32,
                bound: RcBound::AtUb {
                    ub: lp.col_ub[j],
                    neg_rc: -d,
                },
            });
        }
    }
    Some(CapturedCurrentDual { min_dual, terms })
}

fn apply_captured_terms(
    terms: &[ActiveRcTerm],
    min_dual: f64,
    input: &MultiDualRcFixInput<'_>,
    lp: &mut LpProblem,
    debug_sol: Option<&DebugSolution>,
    tag: (&str, &str),
) -> Result<usize, ()> {
    let gap = (input.inc_min_obj - min_dual) + rc_gap_tol(input.inc_min_obj, input.min_obj_offset);
    if !gap.is_finite() || gap < 0.0 {
        return Ok(0);
    }
    let mut fixed = 0usize;
    for &term in terms {
        if apply_rc_term_slices(
            term,
            gap,
            input.map,
            (&mut lp.col_lb, &mut lp.col_ub),
            debug_sol,
            tag,
        )? {
            fixed += 1;
        }
    }
    Ok(fixed)
}

pub(crate) fn apply_multi_dual_root_rc_fixing(
    archive: &mut RootDualArchive,
    input: &MultiDualRcFixInput<'_>,
    lp: &mut LpProblem,
    debug_sol: Option<&DebugSolution>,
) -> MultiDualRcOutcome {
    archive.ensure_generation(input.model_generation, input.reduced.num_vars());
    let captured = capture_current_sol_rc(input, lp);
    let recorded = archive.try_record(input.model_generation, input.reduced, lp, input.current_sol);
    let skip_seq = match recorded {
        RecordOutcome::Stored(seq) => Some(seq),
        RecordOutcome::DominatedByExisting
        | RecordOutcome::DuplicateOf(_)
        | RecordOutcome::Skipped => None,
    };

    let current_fixed = if let Some(cur) = captured {
        let Ok(n_fixed) = apply_captured_terms(
            &cur.terms,
            cur.min_dual,
            input,
            lp,
            debug_sol,
            ("root_rc_fix_ub", "root_rc_fix_lb"),
        ) else {
            return MultiDualRcOutcome::Fathomed;
        };
        n_fixed
    } else {
        0
    };
    if !archive.enabled || archive.snapshots.is_empty() {
        return MultiDualRcOutcome::Fixed {
            current_fixed,
            extra_archived_fixed: 0,
        };
    }

    let mut order: Vec<usize> = (0..archive.snapshots.len())
        .filter(|&i| Some(archive.snapshots[i].seq) != skip_seq)
        .collect();
    order.sort_by(|&a, &b| {
        archive.snapshots[b]
            .min_dual
            .total_cmp(&archive.snapshots[a].min_dual)
            .then_with(|| archive.snapshots[b].seq.cmp(&archive.snapshots[a].seq))
    });

    let mut extra_archived_fixed = 0usize;
    for idx in order {
        let snap = &archive.snapshots[idx];
        let Ok(n_fixed) = apply_captured_terms(
            &snap.terms,
            snap.min_dual,
            input,
            lp,
            debug_sol,
            ("root_rc_multi_dual_ub", "root_rc_multi_dual_lb"),
        ) else {
            return MultiDualRcOutcome::Fathomed;
        };
        extra_archived_fixed += n_fixed;
    }

    MultiDualRcOutcome::Fixed {
        current_fixed,
        extra_archived_fixed,
    }
}

pub(crate) fn apply_archived_root_rc_to_bounds(
    archive: &RootDualArchive,
    model: (u64, &PresolveMap),
    inc_meta: (f64, f64),
    col_lb: &mut [f64],
    col_ub: &mut [f64],
    debug_sol: Option<&DebugSolution>,
) -> Result<usize, ()> {
    let ((model_gen, map), (inc_min, min_off)) = (model, inc_meta);
    if !archive.enabled
        || archive.snapshots.is_empty()
        || archive.model_generation != model_gen
        || archive.num_cols != col_lb.len()
        || !inc_min.is_finite()
    {
        return Ok(0);
    }
    let tol = rc_gap_tol(inc_min, min_off);
    let tag = ("tree_archived_rc_ub", "tree_archived_rc_lb");
    let mut fixed = 0usize;
    for snap in &archive.snapshots {
        let gap = (inc_min - snap.min_dual) + tol;
        if gap.is_finite() && gap >= 0.0 {
            for &term in &snap.terms {
                if apply_rc_term_slices(term, gap, map, (col_lb, col_ub), debug_sol, tag)? {
                    fixed += 1;
                }
            }
        }
    }
    Ok(fixed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::{DualSimplexSolver, LpConfig};
    use crate::problem::{ConstraintRow, RowSense, Variable};
    fn to_min_obj(sense: ObjSense, val: f64) -> f64 {
        match sense {
            ObjSense::Minimize => val,
            ObjSense::Maximize => -val,
        }
    }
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

    fn run_rc_case(
        arch: &mut RootDualArchive,
        input: &MultiDualRcFixInput<'_>,
        dbg: &DebugSolution,
    ) -> (LpProblem, MultiDualRcOutcome) {
        let mut lp = LpProblem::from_mip(input.reduced, None, None);
        let out = apply_multi_dual_root_rc_fixing(arch, input, &mut lp, Some(dbg));
        (lp, out)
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
            let inc_min = min_off + 7.0;
            let dbg = DebugSolution::new(vec![0.0, 0.0, 0.0, 1.0], 1e-6);

            let (lp_a, sol_a) = solve_subset_lp(&prob, 1);
            assert!(sol_a.reduced_costs[0] > 4.9 && sol_a.reduced_costs[1].abs() < 1e-6);
            let (_lp_b, sol_b) = solve_subset_lp(&prob, 0);
            assert!(sol_b.reduced_costs[1] > 4.9 && sol_b.reduced_costs[0].abs() < 1e-6);

            let inp_a = MultiDualRcFixInput {
                model_generation: 0,
                reduced: &prob,
                map: &map,
                orig_sense: sense,
                min_obj_offset: min_off,
                inc_min_obj: inc_min,
                current_sol: &sol_a,
            };
            let inp_b = MultiDualRcFixInput {
                current_sol: &sol_b,
                ..inp_a
            };

            let (lp_only_a, out_a) = run_rc_case(&mut RootDualArchive::new(false), &inp_a, &dbg);
            assert_eq!(
                out_a,
                MultiDualRcOutcome::Fixed {
                    current_fixed: 2,
                    extra_archived_fixed: 0,
                }
            );
            assert_eq!(
                (
                    lp_only_a.col_ub[0],
                    lp_only_a.col_ub[1],
                    lp_only_a.col_ub[2]
                ),
                (0.0, 1.0, 1.0)
            );

            let (lp_only_b, out_b) = run_rc_case(&mut RootDualArchive::new(false), &inp_b, &dbg);
            assert_eq!(
                out_b,
                MultiDualRcOutcome::Fixed {
                    current_fixed: 2,
                    extra_archived_fixed: 0,
                }
            );
            assert_eq!(
                (
                    lp_only_b.col_ub[0],
                    lp_only_b.col_ub[1],
                    lp_only_b.col_ub[2]
                ),
                (1.0, 0.0, 1.0)
            );

            let mut arch_both = RootDualArchive::new(true);
            assert!(matches!(
                arch_both.try_record(0, &prob, &lp_a, &sol_a),
                RecordOutcome::Stored(_)
            ));
            let (lp_both, out_both) = run_rc_case(&mut arch_both, &inp_b, &dbg);
            assert_eq!(
                out_both,
                MultiDualRcOutcome::Fixed {
                    current_fixed: 2,
                    extra_archived_fixed: 1,
                }
            );
            assert_eq!(
                (lp_both.col_ub[0], lp_both.col_ub[1], lp_both.col_ub[2]),
                (0.0, 0.0, 1.0)
            );
            assert!(
                out_both.total_fixed() > out_a.total_fixed()
                    && out_both.total_fixed() > out_b.total_fixed()
            );
            assert_eq!(arch_both.len(), 2);
        }
    }

    #[test]
    fn archived_dual_fixes_variable_even_when_current_dual_fixes_zero() {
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
        assert!(sol_a.reduced_costs[0] < -4.9);
        assert!(sol_a.reduced_costs[1] < -1.9);

        let mut sol_b = sol_a.clone();
        sol_b.safe_dual_bound = None;

        let mut lp = lp_a.clone();
        let mut arch = RootDualArchive::new(true);
        assert!(matches!(
            arch.try_record(0, &prob, &lp_a, &sol_a),
            RecordOutcome::Stored(_)
        ));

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
        assert!(matches!(
            arch_both.try_record(0, &prob, &lp, &sol_a),
            RecordOutcome::Stored(_)
        ));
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

        let mut uncertified = sol_a.clone();
        uncertified.safe_dual_bound = None;
        assert_eq!(
            arch.try_record(0, &prob, &lp_a, &uncertified),
            RecordOutcome::Skipped
        );
        assert!(arch.is_empty());

        sol_a.status = LpStatus::DualCutoff;
        assert_eq!(
            arch.try_record(0, &prob, &lp_a, &sol_a),
            RecordOutcome::Skipped
        );
        assert!(arch.is_empty());

        sol_a.status = LpStatus::Optimal;
        let rec0 = arch.try_record(0, &prob, &lp_a, &sol_a);
        assert_eq!(rec0, RecordOutcome::Stored(0));
        assert_eq!(arch.len(), 1);

        let dup_res = arch.try_record(0, &prob, &lp_a, &sol_a);
        assert!(
            dup_res == RecordOutcome::DominatedByExisting
                || dup_res == RecordOutcome::DuplicateOf(0)
        );
        assert_eq!(arch.len(), 1);

        arch.ensure_generation(1, prob.num_vars());
        assert!(arch.is_empty());

        assert!(matches!(
            arch.try_record(0, &prob, &lp_a, &sol_a),
            RecordOutcome::Stored(_)
        ));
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
            assert!(matches!(
                arch.try_record(0, &prob, &lp, &sol),
                RecordOutcome::Stored(_)
            ));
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
                debug_solution: Some(dbg),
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
