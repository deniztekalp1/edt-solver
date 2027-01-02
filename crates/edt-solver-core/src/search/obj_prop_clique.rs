use crate::conflict_graph::{
    BinLit, BinaryConflictGraph, ConflictScope, ImplicationWork, ImpliedFalseResult,
};
use crate::lp::LpProblem;
use crate::lp::safe_dual::{add_directed, term_bound_down};
use crate::problem::{MipProblem, VarType};
use crate::search::BOUND_TOL;
use crate::search::conflict::{ConflictPool, ConflictStore, WatchState};
use crate::search::conflict_trail::FbbtConflict;
use crate::search::fbbt::{ActBase, FbbtWork, PropBudget, QueueOpts};
use crate::search::fbbt_obj::{ObjPhaseOpts, ObjPropOutcome, ObjPropStatus};
use crate::search::obj_prop::ObjCutoff;
use crate::search::obj_prop::ObjPropModel;
use std::sync::Arc;

pub(super) const ROOT_CLIQUE_MAX_PROBES: usize = 8_192;
pub(super) const ROOT_CLIQUE_WORK_BUDGET: usize = 2_000_000;
pub(super) const TREE_ROOT_CLIQUE_MAX_PROBES: usize = 4_096;
pub(super) const TREE_ROOT_CLIQUE_WORK_BUDGET: usize = 1_000_000;
pub(super) const NODE_CLIQUE_MAX_DEPTH: u32 = 2;
pub(super) const NODE_CLIQUE_MAX_PROBES: usize = 256;
pub(super) const NODE_CLIQUE_WORK_BUDGET: usize = 50_000;

const GRAPH_BUILD_WORK_BUDGET: usize = 2_000_000;
const MAX_PROBE_HOPS: u8 = 2;
const MAX_SINGLE_PROBE_WORK: usize = 2_048;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct BinFix {
    pub(super) col: usize,
    pub(super) val: bool,
}

impl BinFix {
    #[inline]
    pub(super) const fn bound(self) -> f64 {
        if self.val { 1.0 } else { 0.0 }
    }
}

#[derive(Debug, Default)]
pub(super) struct CliqueObjPropOut {
    pub(super) pruned: bool,
    pub(super) fixed_cols: Vec<BinFix>,
    pub(super) calls: u64,
}

#[inline]
fn is_int_var(reduced: &MipProblem, col: usize) -> bool {
    matches!(
        reduced.vars[col].var_type,
        VarType::Binary | VarType::Integer
    )
}

#[inline]
fn is_unfixed_bin01(reduced: &MipProblem, lb: &[f64], ub: &[f64], col: usize) -> bool {
    is_int_var(reduced, col)
        && lb[col] >= -BOUND_TOL
        && lb[col] <= BOUND_TOL
        && ub[col] >= 1.0 - BOUND_TOL
        && ub[col] <= 1.0 + BOUND_TOL
}

#[must_use]
pub(super) fn build_global_conflict_graph(
    reduced: &MipProblem,
    lp: &LpProblem,
    init_conflicts: &[(usize, bool, usize, bool)],
) -> Arc<BinaryConflictGraph> {
    let n = lp.num_cols.min(reduced.num_vars());
    let mut is_int = Vec::with_capacity(n);
    let mut orig_lb = Vec::with_capacity(n);
    let mut orig_ub = Vec::with_capacity(n);
    for j in 0..n {
        is_int.push(is_int_var(reduced, j));
        orig_lb.push(reduced.vars[j].lb);
        orig_ub.push(reduced.vars[j].ub);
    }
    let orig_num_rows = if lp.orig_row_map.is_empty() {
        lp.num_rows
    } else {
        lp.orig_row_map
            .iter()
            .rposition(Option::is_some)
            .map_or(0, |last| last + 1)
    };
    let mut graph = BinaryConflictGraph::new(n, ConflictScope::Global);
    graph.ingest_binary_conflicts(init_conflicts, |c| {
        is_unfixed_bin01(reduced, &orig_lb, &orig_ub, c)
    });
    graph.extract_from_lp_rows(
        lp,
        &is_int,
        &orig_lb,
        &orig_ub,
        orig_num_rows,
        GRAPH_BUILD_WORK_BUDGET,
    );
    graph.finalize(true);
    Arc::new(graph)
}

struct CoverIndex {
    cliques: Vec<Vec<(BinLit, f64)>>,
    fav_clique: Vec<u32>,
    fav_singleton: Vec<f64>,
    base_min_lo: f64,
}

fn collect_forced_zero_fixings(
    reduced: &MipProblem,
    graph: &BinaryConflictGraph,
    bounds: (&[f64], &[f64]),
    n: usize,
    scheduled_fix: &mut [u8],
    fixed_cols: &mut Vec<BinFix>,
) -> bool {
    let (lb, ub) = bounds;
    for &lit in graph.forced_zero() {
        let j = lit.col();
        if j >= n || !is_int_var(reduced, j) {
            continue;
        }
        if lit.val() {
            if lb[j] > BOUND_TOL || scheduled_fix[j] == 2 {
                return false;
            }
            if ub[j] > BOUND_TOL && scheduled_fix[j] == 0 {
                scheduled_fix[j] = 1;
                fixed_cols.push(BinFix { col: j, val: false });
            }
        } else {
            if ub[j] < 1.0 - BOUND_TOL || scheduled_fix[j] == 1 {
                return false;
            }
            if lb[j] < 1.0 - BOUND_TOL && scheduled_fix[j] == 0 {
                scheduled_fix[j] = 2;
                fixed_cols.push(BinFix { col: j, val: true });
            }
        }
    }
    true
}

fn build_cover_and_base_bound(
    reduced: &MipProblem,
    lp: &LpProblem,
    graph: &BinaryConflictGraph,
    bounds: (&[f64], &[f64]),
    n: usize,
) -> Option<CoverIndex> {
    let (lb, ub) = bounds;
    let mut favorable: Vec<(BinLit, f64)> = Vec::new();
    for (j, &c) in lp.obj.iter().enumerate().take(n) {
        if !c.is_finite() {
            return None;
        }
        if c != 0.0 && is_unfixed_bin01(reduced, lb, ub, j) {
            if c < 0.0 {
                favorable.push((BinLit::pos(j), -c));
            } else {
                favorable.push((BinLit::neg(j), c));
            }
        }
    }
    if favorable.is_empty() {
        return None;
    }

    let (cliques, singletons) = graph.greedy_clique_cover(&favorable);
    let mut in_clique = vec![false; n];
    let mut fav_clique = vec![u32::MAX; n * 2];
    let mut fav_singleton = vec![0.0_f64; n * 2];
    for (cid, clq) in cliques.iter().enumerate() {
        for &(lit, _) in clq {
            in_clique[lit.col()] = true;
            fav_clique[lit.index()] = cid as u32;
        }
    }
    for &(lit, w) in &singletons {
        fav_singleton[lit.index()] = w;
    }

    let mut base_min_lo = lp.min_obj_offset;
    for j in 0..n {
        if in_clique[j] || lp.obj[j] == 0.0 {
            continue;
        }
        let lo = if is_unfixed_bin01(reduced, lb, ub, j) {
            lp.obj[j].min(0.0)
        } else {
            term_bound_down(lp.obj[j], lb[j], ub[j])?
        };
        base_min_lo = add_directed(base_min_lo, lo, false);
        if !base_min_lo.is_finite() {
            return None;
        }
    }
    for clq in &cliques {
        for &(lit, w) in clq {
            if lit.is_neg() {
                base_min_lo = add_directed(base_min_lo, w, false);
            }
        }
        base_min_lo = add_directed(base_min_lo, -clq[0].1, false);
        if !base_min_lo.is_finite() {
            return None;
        }
    }
    Some(CoverIndex {
        cliques,
        fav_clique,
        fav_singleton,
        base_min_lo,
    })
}

fn collect_probe_candidates(
    model: (&MipProblem, &LpProblem),
    graph: &BinaryConflictGraph,
    cover: &CoverIndex,
    bounds: (&[f64], &[f64]),
    scheduled_fix: &[u8],
    probe_cfg: (f64, usize),
) -> Vec<(bool, f64, usize, BinLit)> {
    let (reduced, lp) = model;
    let (lb, ub) = bounds;
    let (slack_est, max_probes) = probe_cfg;
    let n = scheduled_fix.len();
    let mut cands: Vec<(bool, f64, usize, BinLit)> = Vec::new();
    for j in 0..n {
        if scheduled_fix[j] != 0 || !is_unfixed_bin01(reduced, lb, ub, j) {
            continue;
        }
        for lit in [BinLit::pos(j), BinLit::neg(j)] {
            let neg = lit.negated();
            let imm_pen = if cover.fav_clique[lit.index()] != u32::MAX {
                let cid = cover.fav_clique[lit.index()] as usize;
                (cover.cliques[cid][0].1 - lp.obj[j].abs()).max(0.0)
            } else if cover.fav_clique[neg.index()] != u32::MAX {
                let cid = cover.fav_clique[neg.index()] as usize;
                if cover.cliques[cid][0].0 == neg {
                    let w_sec = cover.cliques[cid].get(1).map_or(0.0, |&(_, w)| w);
                    (cover.cliques[cid][0].1 - w_sec).max(0.0)
                } else {
                    0.0
                }
            } else {
                cover.fav_singleton[neg.index()]
            };
            let deg = graph.degree_hint(lit);
            if imm_pen > 0.0 || deg > 0 {
                cands.push((imm_pen > slack_est, imm_pen, deg, lit));
            }
        }
    }
    let cmp = |a: &(bool, f64, usize, BinLit), b: &(bool, f64, usize, BinLit)| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.total_cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.3.cmp(&b.3))
    };
    if cands.len() > max_probes {
        cands.select_nth_unstable_by(max_probes, cmp);
        cands.truncate(max_probes);
    }
    cands.sort_unstable_by(cmp);
    cands
}

fn eval_probe_penalty(
    cand_lit: BinLit,
    cover: &CoverIndex,
    impl_ws: &ImplicationWork,
    touched_stamp: &mut [u32],
    cur_stamp: &mut u32,
    touched_list: &mut Vec<u32>,
    work_used: &mut usize,
) -> Option<f64> {
    *cur_stamp = cur_stamp.wrapping_add(1);
    if *cur_stamp == 0 {
        touched_stamp.fill(0);
        *cur_stamp = 1;
    }
    let stamp = *cur_stamp;
    touched_list.clear();

    let mut mark_clique = |cid: u32| {
        if cid != u32::MAX && touched_stamp[cid as usize] != stamp {
            touched_stamp[cid as usize] = stamp;
            touched_list.push(cid);
        }
    };
    mark_clique(cover.fav_clique[cand_lit.index()]);

    let n_lits = cover.fav_singleton.len();
    let mut delta_lo = 0.0_f64;
    for &flit in impl_ws.implied_false() {
        let idx = flit.index();
        if idx >= n_lits {
            continue;
        }
        let sw = cover.fav_singleton[idx];
        if sw > 0.0 {
            delta_lo = add_directed(delta_lo, sw, false);
        }
        mark_clique(cover.fav_clique[idx]);
        mark_clique(cover.fav_clique[flit.negated().index()]);
    }

    for &cid in touched_list.iter() {
        let clq = &cover.cliques[cid as usize];
        *work_used += clq.len();
        let w_max = clq[0].1;
        let mut forced_true = 0u32;
        let mut w_forced = 0.0_f64;
        let mut w_rem = 0.0_f64;
        let mut found_rem = false;
        for &(m, wm) in clq {
            if m == cand_lit || impl_ws.is_false(m.negated()) {
                forced_true += 1;
                w_forced = wm;
                if forced_true >= 2 {
                    return None;
                }
            } else if !found_rem && !impl_ws.is_false(m) {
                w_rem = wm;
                found_rem = true;
            }
        }
        let pen = if forced_true == 1 {
            add_directed(w_max, -w_forced, false).max(0.0)
        } else {
            add_directed(w_max, -w_rem, false).max(0.0)
        };
        delta_lo = add_directed(delta_lo, pen, false);
    }
    Some(delta_lo)
}

#[must_use]
pub(super) fn propagate_clique_objective(
    reduced: &MipProblem,
    lp: &LpProblem,
    graph: &BinaryConflictGraph,
    cutoff: ObjCutoff,
    bounds: (&[f64], &[f64]),
    max_probes: usize,
    work_budget: usize,
) -> CliqueObjPropOut {
    let n = lp
        .num_cols
        .min(reduced.num_vars())
        .min(lp.obj.len())
        .min(graph.num_cols());
    if graph.scope() != ConflictScope::Global
        || graph.is_empty()
        || !lp.min_obj_offset.is_finite()
        || max_probes == 0
        || work_budget == 0
        || n == 0
        || bounds.0.len() < n
        || bounds.1.len() < n
    {
        return CliqueObjPropOut::default();
    }

    let mut scheduled_fix = vec![0u8; n];
    let mut fixed_cols = Vec::new();
    if !collect_forced_zero_fixings(
        reduced,
        graph,
        bounds,
        n,
        &mut scheduled_fix,
        &mut fixed_cols,
    ) {
        crate::work::add(graph.forced_zero().len().max(1) as u64);
        return CliqueObjPropOut {
            pruned: true,
            fixed_cols,
            calls: 1,
        };
    }

    let Some(cover) = build_cover_and_base_bound(reduced, lp, graph, bounds, n) else {
        crate::work::add(n.max(1) as u64);
        return CliqueObjPropOut {
            pruned: false,
            fixed_cols,
            calls: 1,
        };
    };
    if cover.base_min_lo > cutoff.cutoff_rhs {
        crate::work::add((n + cover.cliques.len()).max(1) as u64);
        return CliqueObjPropOut {
            pruned: true,
            fixed_cols,
            calls: 1,
        };
    }

    let slack_est = (cutoff.cutoff_rhs - cover.base_min_lo).max(0.0);
    let cands = collect_probe_candidates(
        (reduced, lp),
        graph,
        &cover,
        bounds,
        &scheduled_fix,
        (slack_est, max_probes),
    );
    let work_used = run_probe_loop(
        graph,
        &cover,
        cutoff,
        &cands,
        work_budget,
        (&mut scheduled_fix, &mut fixed_cols),
    );
    crate::work::add(work_used.max(1) as u64);
    CliqueObjPropOut {
        pruned: false,
        fixed_cols,
        calls: 1,
    }
}

fn run_probe_loop(
    graph: &BinaryConflictGraph,
    cover: &CoverIndex,
    cutoff: ObjCutoff,
    cands: &[(bool, f64, usize, BinLit)],
    work_budget: usize,
    out: (&mut [u8], &mut Vec<BinFix>),
) -> usize {
    let (scheduled_fix, fixed_cols) = out;
    let n = scheduled_fix.len();
    let mut impl_ws = ImplicationWork::new(n * 2);
    let mut touched_stamp = vec![0u32; cover.cliques.len()];
    let mut cur_stamp = 0u32;
    let mut touched_list = Vec::with_capacity(32);
    let mut work_used = (n + cover.cliques.len() + cands.len()).max(1);

    for &(_, _, _, cand_lit) in cands {
        let col = cand_lit.col();
        if work_used >= work_budget {
            break;
        }
        if scheduled_fix[col] != 0 {
            continue;
        }
        let probe_lim = MAX_SINGLE_PROBE_WORK.min(work_budget.saturating_sub(work_used));
        if probe_lim == 0 {
            break;
        }
        let res = graph.collect_implied_false(cand_lit, MAX_PROBE_HOPS, probe_lim, &mut impl_ws);
        work_used += impl_ws.implied_false().len().max(1);
        let fix_cand = res == ImpliedFalseResult::Contradiction
            || eval_probe_penalty(
                cand_lit,
                cover,
                &impl_ws,
                &mut touched_stamp,
                &mut cur_stamp,
                &mut touched_list,
                &mut work_used,
            )
            .is_none_or(|d| add_directed(cover.base_min_lo, d, false) > cutoff.cutoff_rhs);
        if fix_cand {
            let val = cand_lit.is_neg();
            scheduled_fix[col] = if val { 2 } else { 1 };
            fixed_cols.push(BinFix { col, val });
        }
    }
    work_used
}

const MAX_ROOT_ALT_ROUNDS: usize = 3;

#[inline]
const fn pruned_outcome(calls: u64, tightenings: u64) -> ObjPropOutcome {
    ObjPropOutcome {
        status: ObjPropStatus::CutoffPruned,
        calls,
        tightenings,
    }
}

fn apply_fixed_cols(
    fixed_cols: &[BinFix],
    lb: &mut [f64],
    ub: &mut [f64],
    mut record_buf: Option<&mut Vec<(usize, bool, f64, f64)>>,
) -> Option<u64> {
    if let Some(buf) = record_buf.as_deref_mut() {
        buf.clear();
    }
    let mut applied = 0u64;
    for &fix in fixed_cols {
        let col = fix.col;
        let is_lower = fix.val;
        let bound = fix.bound();
        let prev = if is_lower { lb[col] } else { ub[col] };
        let tightened = if is_lower && bound > lb[col] + BOUND_TOL {
            lb[col] = bound;
            true
        } else if !is_lower && bound < ub[col] - BOUND_TOL {
            ub[col] = bound;
            true
        } else {
            false
        };
        if lb[col] > ub[col] + BOUND_TOL {
            return None;
        }
        if tightened {
            applied += 1;
            if let Some(buf) = record_buf.as_deref_mut() {
                buf.push((col, is_lower, bound, prev));
            }
        }
    }
    Some(applied)
}

pub(super) fn run_root_obj_and_clique_rounds(
    model: (&MipProblem, &LpProblem),
    obj_prop: &ObjPropModel,
    graph: Option<&BinaryConflictGraph>,
    cutoff: ObjCutoff,
    bounds: (&mut [f64], &mut [f64]),
    mut fbbt_and_pool: (&mut FbbtWork, Option<&mut ConflictPool>),
    budget: (usize, usize),
) -> ObjPropOutcome {
    let (reduced, lp) = model;
    let (lb, ub) = bounds;
    let (mut calls, mut tight, mut any_tight) = (0u64, 0u64, false);

    for _ in 0..MAX_ROOT_ALT_ROUNDS {
        let lin = match fbbt_and_pool.1.as_deref_mut() {
            Some(pool) => {
                let (s, w) = pool.split_mut();
                fbbt_and_pool.0.propagate_objective_phase(
                    (reduced, lp),
                    obj_prop,
                    cutoff,
                    (lb, ub),
                    (s, w),
                    ObjPhaseOpts::full_root(lp.num_rows),
                )
            }
            None => fbbt_and_pool.0.propagate_objective_root_no_conflicts(
                (reduced, lp),
                obj_prop,
                cutoff,
                (lb, ub),
            ),
        };
        calls += lin.calls;
        tight += lin.tightenings;
        match lin.status {
            ObjPropStatus::CutoffPruned => return pruned_outcome(calls, tight),
            ObjPropStatus::Feasible { cutoff_tightened } => any_tight |= cutoff_tightened,
        }
        let Some(g) = graph.filter(|g| !g.is_empty()) else {
            break;
        };
        let clq = propagate_clique_objective(reduced, lp, g, cutoff, (lb, ub), budget.0, budget.1);
        calls += clq.calls;
        let Some(applied) = (!clq.pruned)
            .then(|| apply_fixed_cols(&clq.fixed_cols, lb, ub, None))
            .flatten()
        else {
            return pruned_outcome(calls, tight);
        };
        if applied == 0 {
            break;
        }
        tight += applied;
        any_tight = true;
        let ok = match fbbt_and_pool.1.as_deref_mut() {
            Some(pool) => fbbt_and_pool
                .0
                .propagate_all_with_conflicts(reduced, lp, lb, ub, pool),
            None => fbbt_and_pool.0.propagate_all(reduced, lp, lb, ub),
        };
        if !ok {
            return pruned_outcome(calls, tight);
        }
    }
    ObjPropOutcome {
        status: ObjPropStatus::Feasible {
            cutoff_tightened: any_tight,
        },
        calls,
        tightenings: tight,
    }
}

pub(super) fn propagate_clique_obj_at_node(
    model: (&MipProblem, &LpProblem),
    obj: (&ObjPropModel, &BinaryConflictGraph, ObjCutoff),
    bounds: (&mut [f64], &mut [f64]),
    fbbt_and_base: (&mut FbbtWork, ActBase<'_>),
    pool: (&ConflictStore, &mut WatchState),
    record_trail: bool,
) -> ObjPropOutcome {
    let ((reduced, lp), (obj_prop, graph, cutoff), (lb, ub), (fbbt, act_base), (store, watches)) =
        (model, obj, bounds, fbbt_and_base, pool);
    let clq = propagate_clique_objective(
        reduced,
        lp,
        graph,
        cutoff,
        (lb, ub),
        NODE_CLIQUE_MAX_PROBES,
        NODE_CLIQUE_WORK_BUDGET,
    );
    let Some(applied) = (!clq.pruned)
        .then(|| apply_fixed_cols(&clq.fixed_cols, lb, ub, Some(&mut fbbt.obj_tight_buf)))
        .flatten()
    else {
        if record_trail {
            fbbt.trail.conflict = Some(FbbtConflict::ObjectiveCutoff);
        }
        return pruned_outcome(clq.calls, 0);
    };
    if applied == 0 {
        return ObjPropOutcome {
            status: ObjPropStatus::Feasible {
                cutoff_tightened: false,
            },
            calls: clq.calls,
            tightenings: 0,
        };
    }

    let has_gen = store.has_gen_clauses();
    if matches!(act_base, ActBase::LazyCurrent) {
        fbbt.reset_act_cur(lp.num_rows);
    }
    fbbt.enqueue_obj_tightenings(
        (reduced, lp),
        obj_prop,
        (lb, ub),
        (has_gen, record_trail),
        act_base,
    );
    let mut budget = PropBudget::full(lp.num_rows);
    let q_out = fbbt.run_queue(
        (reduced, lp),
        (lb, ub),
        (store, watches),
        &mut budget,
        QueueOpts::with_obj_base(record_trail, Some(obj_prop), act_base),
    );
    fbbt.finish_queue();
    if !q_out.is_feasible() {
        if record_trail {
            fbbt.trail.conflict = Some(FbbtConflict::ObjectiveCutoff);
        }
        return pruned_outcome(clq.calls, applied);
    }
    ObjPropOutcome {
        status: ObjPropStatus::Feasible {
            cutoff_tightened: true,
        },
        calls: clq.calls,
        tightenings: applied,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::Budget;
    use crate::index::ColIdx;
    use crate::paranoia::DebugSolution;
    use crate::presolve::{PresolveStatus, presolve_mip_with_options};
    use crate::problem::{ConstraintRow, ObjSense, RowSense, Variable};
    use crate::search::fbbt::FbbtWork;
    use crate::search::fbbt_obj::ObjPropStatus;
    use crate::search::obj_prop::ObjPropModel;
    use crate::search::run_branch_and_bound;
    use crate::search::types::{SearchConfig, SearchProblem, to_min_obj};
    use crate::stats::SolveStatus;
    use crate::toggles::SolverToggles;

    fn mk_bin(name: &str, obj: f64) -> Variable {
        Variable {
            name: name.to_string(),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj,
        }
    }

    fn mk_le(name: &str, cols: &[u32], vals: &[f64], rhs: f64) -> ConstraintRow {
        ConstraintRow {
            name: name.to_string(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs,
            cols: cols.iter().copied().map(ColIdx).collect(),
            vals: vals.to_vec(),
        }
    }

    #[test]
    fn canonical_single_clique_max_example_fixes_x3_zero() {
        let mip = MipProblem::new(
            "turn15_canonical".into(),
            "obj".into(),
            ObjSense::Maximize,
            0.0,
            vec![mk_bin("x1", 10.0), mk_bin("x2", 8.0), mk_bin("x3", 5.0)],
            vec![
                mk_le("c12", &[0, 1], &[1.0, 1.0], 1.0),
                mk_le("c13", &[0, 2], &[1.0, 1.0], 1.0),
                mk_le("c23", &[1, 2], &[1.0, 1.0], 1.0),
            ],
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        let graph = build_global_conflict_graph(&mip, &lp, &[]);
        let cutoff = ObjCutoff::from_incumbent(-8.0, None, true).unwrap_or(ObjCutoff {
            inc_min_obj: -8.0,
            cutoff_rhs: -8.999,
        });
        let out = propagate_clique_objective(
            &mip,
            &lp,
            &graph,
            cutoff,
            (&lp.col_lb, &lp.col_ub),
            128,
            100_000,
        );
        assert!(!out.pruned);
        assert!(out.fixed_cols.contains(&BinFix { col: 2, val: false }));
        assert!(out.fixed_cols.contains(&BinFix { col: 0, val: true }));
        assert!(!out.fixed_cols.contains(&BinFix { col: 0, val: false }));
    }

    #[test]
    fn disjoint_multi_clique_fixes_x3_where_linear_box_fixes_nothing() {
        let mip = MipProblem::new(
            "multi_clique".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                mk_bin("x1", -10.0),
                mk_bin("x2", -8.0),
                mk_bin("x3", -5.0),
                mk_bin("y1", -10.0),
                mk_bin("y2", -9.0),
            ],
            vec![
                mk_le("cx", &[0, 1, 2], &[1.0, 1.0, 1.0], 1.0),
                mk_le("cy", &[3, 4], &[1.0, 1.0], 1.0),
            ],
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        let cutoff = ObjCutoff::from_incumbent(-18.0, None, true).unwrap_or(ObjCutoff {
            inc_min_obj: -18.0,
            cutoff_rhs: -18.999,
        });

        let model = ObjPropModel::build(&lp, &lp.col_lb, &lp.col_ub);
        let mut fbbt = FbbtWork::new(lp.num_rows);
        let (mut lb, mut ub) = (lp.col_lb.clone(), lp.col_ub.clone());
        let lin_out = fbbt.propagate_objective_root_no_conflicts(
            (&mip, &lp),
            &model,
            cutoff,
            (&mut lb, &mut ub),
        );
        assert_eq!(
            lin_out.status,
            ObjPropStatus::Feasible {
                cutoff_tightened: false
            }
        );

        let graph = build_global_conflict_graph(&mip, &lp, &[]);
        let out = propagate_clique_objective(
            &mip,
            &lp,
            &graph,
            cutoff,
            (&lp.col_lb, &lp.col_ub),
            128,
            100_000,
        );
        assert!(!out.pruned);
        assert!(out.fixed_cols.contains(&BinFix { col: 2, val: false }));
        assert!(out.fixed_cols.contains(&BinFix { col: 1, val: false }));
        assert!(out.fixed_cols.contains(&BinFix { col: 0, val: true }));
        assert!(!out.fixed_cols.contains(&BinFix { col: 0, val: false }));
    }

    #[test]
    fn mixed_sign_and_complemented_literal_clique_is_sound_and_fixes() {
        let mip = MipProblem::new(
            "mixed_sign_clique".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![mk_bin("x0", -10.0), mk_bin("x1", 8.0), mk_bin("x2", -4.0)],
            vec![mk_le("clq", &[0, 1, 2], &[1.0, -1.0, 1.0], 0.0)],
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        let graph = build_global_conflict_graph(&mip, &lp, &[]);
        let cutoff = ObjCutoff::from_incumbent(0.0, None, true).unwrap_or(ObjCutoff {
            inc_min_obj: 0.0,
            cutoff_rhs: -0.999,
        });
        let out = propagate_clique_objective(
            &mip,
            &lp,
            &graph,
            cutoff,
            (&lp.col_lb, &lp.col_ub),
            128,
            100_000,
        );
        assert!(!out.pruned);
        assert!(out.fixed_cols.contains(&BinFix { col: 2, val: false }));
        assert!(out.fixed_cols.contains(&BinFix { col: 1, val: true }));
        assert!(out.fixed_cols.contains(&BinFix { col: 0, val: true }));
        assert!(!out.fixed_cols.contains(&BinFix { col: 0, val: false }));
    }

    #[test]
    fn cutoff_dependent_graph_is_rejected() {
        let mip = MipProblem::new(
            "scope_guard".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![mk_bin("x0", -10.0), mk_bin("x1", -5.0)],
            Vec::new(),
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        let mut g = BinaryConflictGraph::new(2, ConflictScope::CutoffDependent);
        g.add_conflict(BinLit::pos(0), BinLit::pos(1));
        g.finalize(false);
        let cutoff = ObjCutoff::from_incumbent(-8.0, None, true).unwrap_or(ObjCutoff {
            inc_min_obj: -8.0,
            cutoff_rhs: -8.999,
        });
        let out = propagate_clique_objective(
            &mip,
            &lp,
            &g,
            cutoff,
            (&lp.col_lb, &lp.col_ub),
            128,
            100_000,
        );
        assert!(!out.pruned);
        assert_eq!(out.fixed_cols, []);
        assert_eq!(out.calls, 0);
    }

    fn make_random_conflict_mip(trial: usize, next: &mut impl FnMut() -> u64) -> MipProblem {
        let n = 8usize;
        let sense = if trial.is_multiple_of(2) {
            ObjSense::Minimize
        } else {
            ObjSense::Maximize
        };
        let offset = (next() % 11) as f64 - 5.0;
        let vars: Vec<Variable> = (0..n)
            .map(|j| mk_bin(&format!("x{j}"), (next() % 17) as f64 - 8.0))
            .collect();
        let mut rows = Vec::new();
        let m = 4 + (next() % 5) as usize;
        for r in 0..m {
            let k = 2 + (next() % 4) as usize;
            let mut cols = Vec::new();
            let mut vals = Vec::new();
            let mut neg_cnt = 0.0;
            for _ in 0..k {
                let c = (next() as usize) % n;
                if cols.contains(&ColIdx(c as u32)) {
                    continue;
                }
                let sign = if next().is_multiple_of(3) { -1.0 } else { 1.0 };
                if sign < 0.0 {
                    neg_cnt += 1.0;
                }
                cols.push(ColIdx(c as u32));
                vals.push(sign);
            }
            if cols.len() >= 2 {
                rows.push(ConstraintRow {
                    name: format!("r{r}"),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0 - neg_cnt,
                    cols,
                    vals,
                });
            }
        }
        MipProblem::new(
            format!("rand_clq_{trial}"),
            "obj".into(),
            sense,
            offset,
            vars,
            rows,
        )
    }

    #[test]
    fn exhaustive_random_binary_conflict_mips_never_eliminate_strictly_better_solution() {
        let mut rng = 0xC110_0E5E_ED42_9999u64;
        let mut next = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for trial in 0..80usize {
            let mip = make_random_conflict_mip(trial, &mut next);
            let n = mip.num_vars();
            let sense = mip.obj_sense;
            let lp = LpProblem::from_mip(&mip, None, None);
            let graph = build_global_conflict_graph(&mip, &lp, &[]);

            let mut feasible: Vec<(Vec<f64>, f64)> = Vec::new();
            for mask in 0u64..(1u64 << n) {
                let x: Vec<f64> = (0..n).map(|j| f64::from(((mask >> j) & 1) as u8)).collect();
                let ok = mip.rows.iter().all(|row| {
                    let act: f64 = row
                        .cols
                        .iter()
                        .zip(row.vals.iter())
                        .map(|(&c, &a)| a * x[c.as_usize()])
                        .sum();
                    act <= row.rhs + 1e-9
                });
                if ok {
                    let min_obj = to_min_obj(sense, mip.eval_obj(&x));
                    feasible.push((x, min_obj));
                }
            }
            if feasible.is_empty() {
                continue;
            }
            let inc_idx = (next() as usize) % feasible.len();
            let inc_min = feasible[inc_idx].1;
            let Some(cutoff) = ObjCutoff::from_incumbent(inc_min, None, true) else {
                continue;
            };
            let out = propagate_clique_objective(
                &mip,
                &lp,
                &graph,
                cutoff,
                (&lp.col_lb, &lp.col_ub),
                256,
                200_000,
            );
            let mut lb = lp.col_lb.clone();
            let mut ub = lp.col_ub;
            for &fix in &out.fixed_cols {
                if fix.val {
                    lb[fix.col] = lb[fix.col].max(1.0);
                } else {
                    ub[fix.col] = ub[fix.col].min(0.0);
                }
            }
            for (x, min_obj) in &feasible {
                if *min_obj < inc_min - 1e-5 {
                    assert!(
                        !out.pruned,
                        "trial {trial}: pruned strictly better solution (obj={min_obj} < inc={inc_min})"
                    );
                    for j in 0..n {
                        assert!(
                            x[j] >= lb[j] - 1e-7 && x[j] <= ub[j] + 1e-7,
                            "trial {trial}: col {j} value {} cut off by [{}, {}] for strictly better sol",
                            x[j],
                            lb[j],
                            ub[j]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn paranoia_end_to_end_with_tied_and_strictly_better_debug_solutions() {
        let mip = MipProblem::new(
            "paranoia_clique".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                mk_bin("x0", -10.0),
                mk_bin("x1", -10.0),
                mk_bin("x2", -5.0),
                mk_bin("y0", -10.0),
                mk_bin("y1", -9.0),
                mk_bin("y2", -4.0),
            ],
            vec![
                mk_le("cx", &[0, 1, 2], &[1.0, 1.0, 1.0], 1.0),
                mk_le("cy", &[3, 4, 5], &[1.0, 1.0, 1.0], 1.0),
                mk_le("couple", &[0, 4], &[1.0, 1.0], 1.0),
            ],
        );
        let tied_dbg = DebugSolution::new(vec![0.0, 1.0, 0.0, 1.0, 0.0, 0.0], 1e-6);
        let pre = presolve_mip_with_options(
            &mip,
            Some(&tied_dbg),
            Budget::unbounded(),
            &SolverToggles::default(),
        );
        assert_ne!(pre.status, PresolveStatus::Infeasible);
        if pre.status == PresolveStatus::Reduced {
            let cfg = SearchConfig {
                time_limit_s: 10.0,
                seed: 7,
                threads: 1,
                verbosity: crate::search::SearchVerbosity::Quiet,
                enable_strong_branching: true,
                enable_heuristics: true,
                max_nodes: None,
                role: crate::search::SearchRole::SubMip,
                toggles: SolverToggles::default(),
                lp_method: crate::lp::LpMethod::DualSimplex,
                initial_primal_cutoff: None,
                ..SearchConfig::default()
            };
            let sp = SearchProblem {
                orig: &mip,
                reduced: &pre.reduced,
                map: &pre.map,
                initial_conflicts: &pre.binary_conflicts,
                block_proj_cert: None,
            };
            let out = run_branch_and_bound(
                &sp,
                &cfg,
                pre.debug_sol.as_ref().or(Some(&tied_dbg)),
                Budget::wall_clock(10.0),
                Vec::new(),
                None,
            );
            assert_eq!(out.status, SolveStatus::Optimal);
            assert!((out.primal_bound(&mip).unwrap_or(0.0) - (-20.0)).abs() < 1e-6);
        }

        let lp = LpProblem::from_mip(&mip, None, None);
        let graph = build_global_conflict_graph(&mip, &lp, &[]);
        let cutoff = ObjCutoff::from_incumbent(-15.0, None, true).unwrap_or(ObjCutoff {
            inc_min_obj: -15.0,
            cutoff_rhs: -15.999,
        });
        let out = propagate_clique_objective(
            &mip,
            &lp,
            &graph,
            cutoff,
            (&lp.col_lb, &lp.col_ub),
            128,
            100_000,
        );
        assert!(!out.pruned);
        let mut lb = lp.col_lb.clone();
        let mut ub = lp.col_ub;
        for &fix in &out.fixed_cols {
            if fix.val {
                lb[fix.col] = lb[fix.col].max(1.0);
            } else {
                ub[fix.col] = ub[fix.col].min(0.0);
            }
        }
        tied_dbg.check_reduced_bounds(
            &(0..6).collect::<Vec<_>>(),
            &lb,
            &ub,
            "strictly_better_clique_obj",
        );
        assert!(out.fixed_cols.contains(&BinFix { col: 2, val: false }));
        assert!(out.fixed_cols.contains(&BinFix { col: 5, val: false }));
    }
}
