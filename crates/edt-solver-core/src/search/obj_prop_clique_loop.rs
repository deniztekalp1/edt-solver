//! Root alternating-round and shallow-node integration loops for clique-aware objective propagation.

use crate::conflict_graph::BinaryConflictGraph;
use crate::lp::LpProblem;
use crate::problem::MipProblem;
use crate::search::BOUND_TOL;
use crate::search::conflict::{ConflictPool, ConflictStore, WatchState};
use crate::search::conflict_trail::FbbtConflict;
use crate::search::fbbt::{FbbtWork, PropBudget, QueueOpts};
use crate::search::fbbt_obj::{ObjPhaseOpts, ObjPropOutcome, ObjPropStatus};
use crate::search::obj_prop::{ObjCutoff, ObjPropModel};
use crate::search::obj_prop_clique::{
    NODE_CLIQUE_MAX_PROBES, NODE_CLIQUE_WORK_BUDGET, propagate_clique_objective,
};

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
    fixed_cols: &[(usize, bool, f64)],
    lb: &mut [f64],
    ub: &mut [f64],
    mut record_buf: Option<&mut Vec<(usize, bool, f64, f64)>>,
) -> Option<u64> {
    if let Some(buf) = record_buf.as_deref_mut() {
        buf.clear();
    }
    let mut applied = 0u64;
    for &(col, is_lower, bound) in fixed_cols {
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

/// Runs alternating linear + clique objective propagation rounds with FBBT cascading at root.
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

/// Runs shallow-node clique objective propagation and cascades fixings with cutoff trail isolation.
pub(super) fn propagate_clique_obj_at_node(
    model: (&MipProblem, &LpProblem),
    obj: (&ObjPropModel, &BinaryConflictGraph, ObjCutoff),
    bounds: (&mut [f64], &mut [f64]),
    fbbt: &mut FbbtWork,
    pool: (&ConflictStore, &mut WatchState),
    record_trail: bool,
) -> ObjPropOutcome {
    let ((reduced, lp), (obj_prop, graph, cutoff), (lb, ub), (store, watches)) =
        (model, obj, bounds, pool);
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
    fbbt.enqueue_obj_tightenings((reduced, lp), obj_prop, (lb, ub), (has_gen, record_trail));
    let mut budget = PropBudget::full(lp.num_rows);
    let q_out = fbbt.run_queue(
        (reduced, lp),
        (lb, ub),
        (store, watches),
        &mut budget,
        QueueOpts::with_obj(record_trail, Some(obj_prop)),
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
