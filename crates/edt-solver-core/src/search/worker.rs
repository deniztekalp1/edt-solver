//! Thread-private parallel B&B worker evaluation using the shared node core helpers.

use crate::budget::Budget;
use crate::conflict_graph::BinaryConflictGraph;
use crate::cuts::CutRowObs;
use crate::lp::{Basis, DualSimplexSolver, LpConfig, LpSolution, LpStatus};
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, ObjSense};
use crate::profiler::{ComponentProfiler, ProfileComponent, ProfileMark};
use crate::search::bound_chain::BoundChain;
use crate::search::conflict::{ConflictStore, WatchState};
use crate::search::fbbt::FbbtWork;
use crate::search::fbbt_obj::{ObjPhaseOpts, ObjPropStatus};
use crate::search::leaf::{IntegralLeafOutcome, LeafBounds, LeafVerifyCtx, resolve_integral_leaf};
use crate::search::node_lp::{convert_node_outcome, solve_node_lp_with_retry};
use crate::search::obj_prop::{ObjCutoff, ObjPropModel};
use crate::search::obj_prop_clique::{NODE_CLIQUE_MAX_DEPTH, propagate_clique_obj_at_node};
use crate::search::parallel_pool::{
    ObjPropStats, RoundSnapshot, SlotInput, SlotStep, SlotStepKind, StaticTreeData,
    VirtualSlotOutcome, maybe_capture_sep_candidate,
};
use crate::search::replay::{WorkerReplaySnap, capture_worker_replay_snap};
use crate::search::submip::{RcFixInput, apply_local_reduced_cost_fixing};
use crate::search::tree_cuts::{
    LpEpochData, record_basis_migration_tel, resolve_node_basis_for_epoch,
};
use crate::search::types::{
    BoundChange, SearchNode, apply_node_bounds, gap_closed, is_integer_feasible, node_safe_dual,
    to_min_obj,
};
use crate::stats::{LpEpochTelemetry, LpTelemetry};
use std::sync::Arc;

pub(super) struct ParallelWorker {
    pub(super) epoch_id: u32,
    pub(super) lp_solver: DualSimplexSolver,
    pub(super) fbbt: FbbtWork,
    pub(super) node_lb: Vec<f64>,
    pub(super) node_ub: Vec<f64>,
    pub(super) node_changes_buf: Vec<BoundChange>,
    pub(super) basis_unpack_buf: Option<Basis>,
}

#[derive(Clone, Copy)]
pub(super) struct WorkerObjCtx<'a> {
    pub(super) model: &'a ObjPropModel,
    pub(super) conflict_graph: Option<&'a BinaryConflictGraph>,
    pub(super) cutoff: Option<ObjCutoff>,
    pub(super) root_cutoff_tightened: bool,
}

#[derive(Clone, Copy)]
pub(super) struct WorkerEvalEnv<'a> {
    pub(super) orig_problem: &'a MipProblem,
    pub(super) reduced: &'a MipProblem,
    pub(super) map: &'a PresolveMap,
    pub(super) lp_epoch: &'a LpEpochData,
    pub(super) root_basis: Option<&'a Basis>,
    pub(super) root_lb: &'a [f64],
    pub(super) root_ub: &'a [f64],
    pub(super) conflicts: &'a ConflictStore,
    pub(super) int_vars: &'a [usize],
    pub(super) orig_sense: ObjSense,
    pub(super) obj_is_integral: bool,
    pub(super) inc_min_snap: Option<f64>,
    pub(super) obj: WorkerObjCtx<'a>,
    pub(super) budget: Budget,
    pub(super) seed: u64,
    pub(super) lp_cfg: &'a LpConfig,
    pub(super) capture_replay: bool,
    pub(super) track_cut_activity: bool,
    pub(super) degenerate_slack_tol: f64,
}

pub(super) struct BatchNodeOutcome {
    pub(super) node: SearchNode,
    pub(super) recovered: bool,
    pub(super) extra_lp_tel: Option<LpTelemetry>,
    pub(super) result: WorkerNodeResult,
    pub(super) replay: Option<Box<WorkerReplaySnap>>,
}

pub(super) struct OptimalNodeResult {
    pub(super) iters: u64,
    pub(super) node_lp_min_obj: f64,
    pub(super) node_safe_min_dual: f64,
    pub(super) rc_infeasible: bool,
    pub(super) primal: Vec<f64>,
    pub(super) basis: Basis,
    pub(super) parent_chain: BoundChain,
    pub(super) extra_changes: Vec<BoundChange>,
    pub(super) int_orig_sol: Option<Vec<f64>>,
    pub(super) extra_incumbent: Option<Vec<f64>>,
    pub(super) cut_obs: Option<Vec<CutRowObs>>,
    pub(super) leaf_unresolved: bool,
}

pub(super) enum WorkerNodeResult {
    FbbtInfeasible,
    CutoffPruned {
        iters: u64,
    },
    LpInfeasible {
        iters: u64,
        farkas_ray: Option<Vec<(usize, f64)>>,
        node_lb: Vec<f64>,
        node_ub: Vec<f64>,
    },
    Incomplete {
        iters: u64,
    },
    UnresolvedNumerical {
        iters: u64,
    },
    Optimal(Box<OptimalNodeResult>),
}

fn resolve_worker_leaf(
    env: &WorkerEvalEnv<'_>,
    worker: &ParallelWorker,
    lp_sol: &LpSolution,
    safe_min_dual: f64,
    iters: &mut u64,
) -> IntegralLeafOutcome {
    let leaf_ctx = LeafVerifyCtx {
        orig_problem: env.orig_problem,
        reduced: env.reduced,
        map: env.map,
        lp: &env.lp_epoch.lp,
        int_vars: env.int_vars,
        obj_is_integral: env.obj_is_integral,
        budget: env.budget,
        seed: env.seed,
    };
    let bounds = LeafBounds {
        lb: &worker.node_lb,
        ub: &worker.node_ub,
        safe_min_dual,
        inc_min_obj: env.inc_min_snap,
    };
    let mut dummy_tel = LpTelemetry::default();
    resolve_integral_leaf(&leaf_ctx, bounds, lp_sol, iters, &mut dummy_tel)
}

struct WorkerLeafOut {
    is_cutoff: bool,
    int_orig_sol: Option<Vec<f64>>,
    extra_incumbent: Option<Vec<f64>>,
    leaf_unresolved: bool,
}

#[inline]
fn clamp_worker_dual(env: &WorkerEvalEnv<'_>, cutoff_tightened: bool, db: f64) -> f64 {
    if cutoff_tightened || env.obj.root_cutoff_tightened {
        env.inc_min_snap.map_or(db, |bm| db.min(bm))
    } else {
        db
    }
}

fn eval_worker_integral_leaf(
    env: &WorkerEvalEnv<'_>,
    worker: &ParallelWorker,
    lp_sol: &mut LpSolution,
    objs: (&mut f64, &mut f64),
    iters: &mut u64,
    cutoff_tightened: bool,
) -> Result<WorkerLeafOut, WorkerNodeResult> {
    let (node_lp_min_obj, node_safe_min_dual) = objs;
    let mut out = WorkerLeafOut {
        is_cutoff: false,
        int_orig_sol: None,
        extra_incumbent: None,
        leaf_unresolved: false,
    };
    match resolve_worker_leaf(env, worker, lp_sol, *node_safe_min_dual, iters) {
        IntegralLeafOutcome::Verified(vals) => out.int_orig_sol = Some(vals),
        IntegralLeafOutcome::Infeasible if cutoff_tightened => {
            return Err(WorkerNodeResult::CutoffPruned { iters: *iters });
        }
        IntegralLeafOutcome::Infeasible => {
            return Err(WorkerNodeResult::LpInfeasible {
                iters: *iters,
                farkas_ray: None,
                node_lb: worker.node_lb.clone(),
                node_ub: worker.node_ub.clone(),
            });
        }
        IntegralLeafOutcome::PrunedByBound(db) => {
            *node_safe_min_dual =
                clamp_worker_dual(env, cutoff_tightened, node_safe_min_dual.max(db));
            out.is_cutoff = true;
        }
        IntegralLeafOutcome::Fractional {
            lp_sol: tight_sol,
            incumbent,
        } => {
            out.extra_incumbent = incumbent;
            *lp_sol = *tight_sol;
            *node_lp_min_obj = to_min_obj(env.orig_sense, lp_sol.obj_value);
            *node_safe_min_dual = clamp_worker_dual(
                env,
                cutoff_tightened,
                node_safe_dual(
                    lp_sol,
                    *node_safe_min_dual,
                    env.orig_sense,
                    env.obj_is_integral,
                ),
            );
        }
        IntegralLeafOutcome::Unresolved {
            incumbent,
            safe_min_dual,
        } => {
            out.extra_incumbent = incumbent;
            *node_safe_min_dual =
                clamp_worker_dual(env, cutoff_tightened, node_safe_min_dual.max(safe_min_dual));
            out.leaf_unresolved = true;
        }
    }
    Ok(out)
}

fn finish_worker_lp(
    mut iters: u64,
    mut lp_sol: LpSolution,
    node: &SearchNode,
    worker: &mut ParallelWorker,
    env: &WorkerEvalEnv<'_>,
    cutoff_tightened: bool,
) -> WorkerNodeResult {
    let mut node_lp_min_obj = to_min_obj(env.orig_sense, lp_sol.obj_value);
    let mut node_safe_min_dual = clamp_worker_dual(
        env,
        cutoff_tightened,
        node_safe_dual(
            &lp_sol,
            node.dual_bound,
            env.orig_sense,
            env.obj_is_integral,
        ),
    );
    let mut is_cutoff = lp_sol.status == LpStatus::DualCutoff;
    let cut_obs = crate::search::parallel_pool::collect_worker_cut_obs(
        env.lp_epoch,
        &lp_sol,
        is_cutoff,
        env.track_cut_activity,
        env.degenerate_slack_tol,
    );
    let mut int_orig_sol = None;
    let mut extra_incumbent = None;
    let mut leaf_unresolved = false;
    if !is_cutoff && is_integer_feasible(&lp_sol.primal, env.int_vars) {
        match eval_worker_integral_leaf(
            env,
            worker,
            &mut lp_sol,
            (&mut node_lp_min_obj, &mut node_safe_min_dual),
            &mut iters,
            cutoff_tightened,
        ) {
            Ok(leaf) => {
                is_cutoff |= leaf.is_cutoff;
                int_orig_sol = leaf.int_orig_sol;
                extra_incumbent = leaf.extra_incumbent;
                leaf_unresolved = leaf.leaf_unresolved;
            }
            Err(early) => return early,
        }
    }
    let mut extra_changes = Vec::new();
    let parent_chain = if is_cutoff {
        BoundChain::empty()
    } else {
        node.bound_changes.clone()
    };
    let mut rc_infeasible = is_cutoff;
    if !is_cutoff
        && !leaf_unresolved
        && int_orig_sol.is_none()
        && let Some(best_min) = env.inc_min_snap
        && !gap_closed(best_min, node_safe_min_dual)
        && let Some(exact_dual) = lp_sol.safe_dual_bound
    {
        let rc_in = RcFixInput {
            reduced: env.reduced,
            reduced_costs: &lp_sol.reduced_costs,
            basis: &lp_sol.basis,
            exact_dual,
            orig_sense: env.orig_sense,
            inc_min_obj: best_min,
        };
        rc_infeasible = !apply_local_reduced_cost_fixing(
            &rc_in,
            &mut worker.node_lb,
            &mut worker.node_ub,
            &mut extra_changes,
        );
    }
    WorkerNodeResult::Optimal(Box::new(OptimalNodeResult {
        iters,
        node_lp_min_obj,
        node_safe_min_dual,
        primal: if is_cutoff { Vec::new() } else { lp_sol.primal },
        basis: lp_sol.basis,
        parent_chain,
        extra_changes,
        rc_infeasible,
        int_orig_sol,
        extra_incumbent,
        cut_obs,
        leaf_unresolved,
    }))
}

enum WorkerPropRes {
    Feasible { cutoff_tightened: bool },
    FbbtInfeasible,
    CutoffPruned,
}

fn propagate_worker_node_domains(
    node: &SearchNode,
    worker: &mut ParallelWorker,
    watches: &mut WatchState,
    env: &WorkerEvalEnv<'_>,
    obj_stats: &mut ObjPropStats,
) -> WorkerPropRes {
    let lp = &env.lp_epoch.lp;
    node.bound_changes
        .materialize_into(&mut worker.node_changes_buf);
    let bounds_ok = apply_node_bounds(
        env.root_lb,
        env.root_ub,
        &worker.node_changes_buf,
        &mut worker.node_lb,
        &mut worker.node_ub,
    );
    watches.sync_from(env.conflicts, env.root_lb, env.root_ub);
    let track_obj = env.obj.cutoff.is_some() && !env.obj.model.is_empty();
    if bounds_ok && track_obj {
        worker.fbbt.reset_obj_touch(env.obj.model.num_terms());
        worker
            .fbbt
            .record_obj_changes(env.obj.model, &worker.node_changes_buf);
    }
    let prop_ok = bounds_ok
        && worker.fbbt.propagate_from_changes_readonly_tracked(
            (env.reduced, lp),
            (&mut worker.node_lb, &mut worker.node_ub),
            &worker.node_changes_buf,
            (env.conflicts, watches),
            track_obj.then_some(env.obj.model),
        );
    if !prop_ok {
        return WorkerPropRes::FbbtInfeasible;
    }
    let Some(cutoff) = env.obj.cutoff.filter(|_| !env.obj.model.is_empty()) else {
        return WorkerPropRes::Feasible {
            cutoff_tightened: false,
        };
    };
    let out = worker.fbbt.propagate_objective_phase(
        (env.reduced, lp),
        env.obj.model,
        cutoff,
        (&mut worker.node_lb, &mut worker.node_ub),
        (env.conflicts, watches),
        ObjPhaseOpts::full_node(lp.num_rows, true, false),
    );
    obj_stats.calls += out.calls;
    obj_stats.tightenings += out.tightenings;
    let mut cutoff_tightened = match out.status {
        ObjPropStatus::CutoffPruned => {
            obj_stats.pruned += 1;
            return WorkerPropRes::CutoffPruned;
        }
        ObjPropStatus::Feasible { cutoff_tightened } => cutoff_tightened,
    };
    if node.depth <= NODE_CLIQUE_MAX_DEPTH
        && let Some(graph) = env.obj.conflict_graph.filter(|g| !g.is_empty())
    {
        let clq = propagate_clique_obj_at_node(
            (env.reduced, lp),
            (env.obj.model, graph, cutoff),
            (&mut worker.node_lb, &mut worker.node_ub),
            &mut worker.fbbt,
            (env.conflicts, watches),
            false,
        );
        obj_stats.calls += clq.calls;
        obj_stats.tightenings += clq.tightenings;
        match clq.status {
            ObjPropStatus::CutoffPruned => {
                obj_stats.pruned += 1;
                return WorkerPropRes::CutoffPruned;
            }
            ObjPropStatus::Feasible {
                cutoff_tightened: clq_t,
            } => cutoff_tightened |= clq_t,
        }
    }
    WorkerPropRes::Feasible { cutoff_tightened }
}

pub(super) fn eval_node_on_worker(
    node: SearchNode,
    worker: &mut ParallelWorker,
    watches: &mut WatchState,
    env: &WorkerEvalEnv<'_>,
    profiler: &mut ComponentProfiler,
    tel: (&mut LpEpochTelemetry, &mut ObjPropStats),
) -> BatchNodeOutcome {
    let (epoch_tel, obj_stats) = tel;
    let lp = &env.lp_epoch.lp;
    crate::work::add((lp.num_rows + lp.num_cols + 64) as u64);
    let prop_mark = ProfileMark::start();
    let cutoff_tightened =
        match propagate_worker_node_domains(&node, worker, watches, env, obj_stats) {
            WorkerPropRes::Feasible { cutoff_tightened } => cutoff_tightened,
            WorkerPropRes::FbbtInfeasible => {
                profiler.record(ProfileComponent::Propagation, prop_mark);
                return BatchNodeOutcome {
                    node,
                    recovered: false,
                    extra_lp_tel: None,
                    result: WorkerNodeResult::FbbtInfeasible,
                    replay: None,
                };
            }
            WorkerPropRes::CutoffPruned => {
                profiler.record(ProfileComponent::Propagation, prop_mark);
                return BatchNodeOutcome {
                    node,
                    recovered: false,
                    extra_lp_tel: None,
                    result: WorkerNodeResult::CutoffPruned { iters: 0 },
                    replay: None,
                };
            }
        };
    profiler.record(ProfileComponent::Propagation, prop_mark);

    let lp_mark = ProfileMark::start();
    let (warm_basis, resolve_kind) = resolve_node_basis_for_epoch(
        node.basis.as_ref(),
        env.root_basis,
        false,
        env.lp_epoch,
        &mut worker.basis_unpack_buf,
    );
    let lp_out = solve_node_lp_with_retry(
        &mut worker.lp_solver,
        lp,
        (&worker.node_lb, &worker.node_ub),
        warm_basis,
        env.lp_cfg,
        env.budget,
    );
    record_basis_migration_tel(
        epoch_tel,
        resolve_kind,
        lp_out.iters,
        lp_out.safe_dual_tel.refactorizations,
    );
    profiler.record_lp_split(ProfileComponent::NodeLp, lp_mark, &lp_out.safe_dual_tel);
    let iters = lp_out.iters;
    let lp_sol = lp_out.sol;
    let replay = env.capture_replay.then(|| {
        Box::new(capture_worker_replay_snap(
            &node,
            env.lp_cfg,
            &worker.node_lb,
            &worker.node_ub,
            &lp_sol,
            iters,
        ))
    });

    let result = match lp_sol.status {
        LpStatus::Infeasible if cutoff_tightened => WorkerNodeResult::CutoffPruned { iters },
        LpStatus::Infeasible => WorkerNodeResult::LpInfeasible {
            iters,
            farkas_ray: lp_sol.farkas_ray,
            node_lb: worker.node_lb.clone(),
            node_ub: worker.node_ub.clone(),
        },
        LpStatus::TimeLimit => WorkerNodeResult::Incomplete { iters },
        LpStatus::IterationLimit => {
            if env.budget.lp_iter_limit().is_some()
                || env.budget.is_stopped()
                || env.lp_cfg.max_iters < u64::MAX
            {
                WorkerNodeResult::Incomplete { iters }
            } else {
                WorkerNodeResult::UnresolvedNumerical { iters }
            }
        }
        LpStatus::NumericalError | LpStatus::Unbounded => {
            WorkerNodeResult::UnresolvedNumerical { iters }
        }
        LpStatus::DualCutoff | LpStatus::Optimal => {
            finish_worker_lp(iters, lp_sol, &node, worker, env, cutoff_tightened)
        }
    };

    BatchNodeOutcome {
        node,
        recovered: lp_out.recovered,
        extra_lp_tel: lp_out.extra_tel,
        result,
        replay,
    }
}

fn sync_worker_epoch(worker: &mut ParallelWorker, snap: &RoundSnapshot) {
    if worker.epoch_id != snap.lp_epoch.id {
        worker.lp_solver = DualSimplexSolver::from_shared_model(Arc::clone(&snap.lp_epoch.model));
        worker.fbbt = FbbtWork::new(snap.lp_epoch.lp.num_rows);
        worker.epoch_id = snap.lp_epoch.id;
    }
    worker.lp_solver.reset_slot_state();
    let _ = worker.lp_solver.take_telemetry();
}

fn make_worker_eval_env<'a>(
    static_data: &'a StaticTreeData,
    snap: &'a RoundSnapshot,
    lp_cfg: &'a LpConfig,
) -> WorkerEvalEnv<'a> {
    WorkerEvalEnv {
        orig_problem: &static_data.orig_problem,
        reduced: &static_data.reduced,
        map: &static_data.map,
        lp_epoch: &snap.lp_epoch,
        root_basis: snap.root_basis.as_deref(),
        root_lb: &snap.root_lb,
        root_ub: &snap.root_ub,
        conflicts: &snap.conflicts,
        int_vars: &static_data.int_vars,
        orig_sense: static_data.orig_sense,
        obj_is_integral: static_data.obj_is_integral,
        inc_min_snap: snap.inc_min_snap,
        obj: WorkerObjCtx {
            model: &snap.obj_prop,
            conflict_graph: snap.conflict_graph.as_deref(),
            cutoff: snap.obj_cutoff,
            root_cutoff_tightened: snap.root_cutoff_tightened,
        },
        budget: snap.budget,
        seed: static_data.seed,
        lp_cfg,
        capture_replay: snap.capture_replay,
        track_cut_activity: snap.track_cut_activity,
        degenerate_slack_tol: snap.degenerate_slack_tol,
    }
}

pub(super) fn eval_virtual_slot(
    mut input: SlotInput,
    worker: &mut ParallelWorker,
    static_data: &StaticTreeData,
    snap: &RoundSnapshot,
) -> VirtualSlotOutcome {
    sync_worker_epoch(worker, snap);

    let start_node_id = input.start_node.id;
    let mut cur_node = Some(input.start_node);
    let mut steps = Vec::with_capacity(snap.max_plunge_nodes);
    let mut slot_used_iters = 0u64;
    let mut slot_work = 0u64;
    let mut carry_next = None;
    let mut slot_profiler = ComponentProfiler::default();
    let mut slot_epoch_tel = LpEpochTelemetry::default();
    let mut slot_obj_stats = ObjPropStats::default();
    let mut sep_candidate = None;

    while let Some(node) = cur_node.take() {
        let Some((node_cfg, throttled_cap)) = snap.make_slot_lp_cfg(slot_used_iters) else {
            steps.push(SlotStep {
                depth: node.depth,
                iters: 0,
                recovered: false,
                extra_lp_tel: None,
                kind: SlotStepKind::Incomplete {
                    node,
                    budget_throttled: true,
                },
                replay: None,
            });
            break;
        };
        let eval_env = make_worker_eval_env(static_data, snap, &node_cfg);
        let rem_work_cap = snap.slot_work_cap.map(|cap| cap.saturating_sub(slot_work));
        let mut step_work = 0u64;
        let mut outcome = {
            let _collect = crate::work::WorkCollect::with_limit(&mut step_work, rem_work_cap);
            eval_node_on_worker(
                node,
                worker,
                &mut input.watches,
                &eval_env,
                &mut slot_profiler,
                (&mut slot_epoch_tel, &mut slot_obj_stats),
            )
        };
        if let Some(ref mut r) = outcome.replay {
            r.step_work = step_work;
        }
        slot_work = slot_work.saturating_add(step_work);
        let bq_mark = ProfileMark::start();
        if let WorkerNodeResult::Optimal(ref opt) = outcome.result {
            let bounds = (&worker.node_lb[..], &worker.node_ub[..]);
            maybe_capture_sep_candidate(snap, outcome.node.depth, opt, bounds, &mut sep_candidate);
        }
        let (step, next_dive) = convert_node_outcome(
            outcome,
            (&worker.node_lb, &worker.node_ub),
            throttled_cap,
            static_data,
            snap,
        );
        slot_profiler.record(ProfileComponent::BranchAndQueue, bq_mark);
        slot_used_iters = slot_used_iters.saturating_add(step.iters);
        steps.push(step);
        if let Some(dive_child) = next_dive {
            if snap.can_continue_plunge(steps.len(), slot_used_iters, slot_work) {
                cur_node = Some(dive_child);
            } else {
                carry_next = Some(dive_child);
            }
        }
    }

    VirtualSlotOutcome {
        slot_idx: input.slot_idx,
        start_node_id,
        watches: input.watches,
        steps,
        carry_next,
        worker_work: slot_work,
        lp_tel: worker.lp_solver.take_telemetry(),
        epoch_tel: slot_epoch_tel,
        sep_candidate,
        profiler: slot_profiler,
        obj_stats: slot_obj_stats,
    }
}
