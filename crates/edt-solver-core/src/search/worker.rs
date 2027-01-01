//! Thread-private parallel B&B worker evaluation using the shared node core helpers.

use crate::cuts::CutRowObs;
use crate::lp::{Basis, DualSimplexSolver, LpConfig, LpSolution, LpStatus};
use crate::profiler::{ComponentProfiler, ProfileComponent, ProfileMark};
use crate::search::conflict::WatchState;
use crate::search::conflict_dual::ExtractedCutoffDualProof;
use crate::search::conflict_dual::{
    WorkerCutoffFarkas, build_worker_cutoff_farkas, eval_worker_bound_prune_and_dual_proof,
};
use crate::search::conflict_trail::apply_node_bounds_trailed;
use crate::search::fbbt::FbbtWork;
use crate::search::fbbt_obj::{ObjBaseline, ObjPhaseOpts, ObjPropStatus, TrailMode};
use crate::search::leaf::{IntegralLeafOutcome, LeafBounds, LeafVerifyCtx, resolve_integral_leaf};
use crate::search::node_lp::{convert_node_outcome, solve_node_lp_with_retry};
use crate::search::obj_prop_clique::{NODE_CLIQUE_MAX_DEPTH, propagate_clique_obj_at_node};
use crate::search::parallel_pool::{
    ObjPropStats, RoundSnapshot, SlotInput, SlotStep, SlotStepKind, StaticTreeData,
    VirtualSlotOutcome, maybe_capture_sep_candidate,
};
use crate::search::submip::{RcFixInput, apply_local_reduced_cost_fixing};
use crate::search::tree_cuts::{record_basis_migration_tel, resolve_node_basis_for_epoch};
use crate::search::tree_state::BoundChain;
use crate::search::tree_state::select_numerr_fallback_branch_var;
use crate::search::types::{
    BoundChange, SearchNode, is_integer_feasible, node_safe_dual, to_min_obj,
};
use crate::stats::{BoundPruneSite, LpEpochTelemetry, LpTelemetry};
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
struct WorkerEvalEnv<'a> {
    st: &'a StaticTreeData,
    snap: &'a RoundSnapshot,
    lp_cfg: &'a LpConfig,
}

pub(super) struct BatchNodeOutcome {
    pub(super) node: SearchNode,
    pub(super) recovered: bool,
    pub(super) extra_lp_tel: Option<LpTelemetry>,
    pub(super) result: WorkerNodeResult,
}

pub(super) enum WorkerOptStatus {
    LeafUnresolved,
    IntegralLeaf(Vec<f64>),
    PrunedByBound {
        site: BoundPruneSite,
        dual_proof: Option<ExtractedCutoffDualProof>,
    },
    Fractional,
}

pub(super) struct OptimalNodeResult {
    pub(super) iters: u64,
    pub(super) node_lp_min_obj: f64,
    pub(super) node_safe_min_dual: f64,
    pub(super) status: WorkerOptStatus,
    pub(super) primal: Vec<f64>,
    pub(super) basis: Basis,
    pub(super) parent_chain: BoundChain,
    pub(super) extra_changes: Vec<BoundChange>,
    pub(super) extra_incumbent: Option<Vec<f64>>,
    pub(super) cut_obs: Option<Vec<CutRowObs>>,
    pub(super) cut_free_fallback: bool,
}

pub(super) enum WorkerNodeResult {
    FbbtInfeasible,
    CutoffPruned {
        iters: u64,
        farkas: Option<WorkerCutoffFarkas>,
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
        fallback_branch: Option<(usize, f64)>,
    },
    Optimal(Box<OptimalNodeResult>),
}

#[derive(Clone, Copy)]
struct WorkerLpFlags {
    cutoff_tightened: bool,
    cut_free_fallback: bool,
}

fn finish_worker_lp(
    mut iters: u64,
    mut lp_sol: LpSolution,
    node: &SearchNode,
    worker: &mut ParallelWorker,
    env: &WorkerEvalEnv<'_>,
    flags: WorkerLpFlags,
    profiler: &mut ComponentProfiler,
) -> WorkerNodeResult {
    let (cutoff_tightened, cut_free_fallback) = (flags.cutoff_tightened, flags.cut_free_fallback);
    let mut node_lp_min_obj = to_min_obj(env.st.orig_sense, lp_sol.obj_value);
    let mut node_safe_min_dual = clamp_worker_dual(
        env.snap,
        cutoff_tightened,
        node_safe_dual(
            &lp_sol,
            node.dual_bound,
            env.st.orig_sense,
            env.st.obj_is_integral,
        ),
    );
    let (mut bound_prune_site, dual_proof) = eval_worker_bound_prune_and_dual_proof(
        (env.st, env.snap),
        &lp_sol,
        node_safe_min_dual,
        (&worker.node_lb, &worker.node_ub),
        &mut worker.fbbt.trail,
        (cutoff_tightened, cut_free_fallback),
        profiler,
    );
    let cut_obs =
        (!cut_free_fallback && bound_prune_site.is_none() && env.snap.policy.track_cut_activity)
            .then(|| {
                crate::search::parallel_pool::collect_worker_cut_obs(
                    &env.snap.model.lp_epoch,
                    &lp_sol,
                    env.snap.policy.degenerate_slack_tol,
                )
            })
            .flatten();
    let (mut int_orig_sol, mut extra_incumbent, mut leaf_unresolved) = (None, None, false);
    if bound_prune_site.is_none() && is_integer_feasible(&lp_sol.primal, &env.st.int_vars) {
        match eval_worker_integral_leaf(
            env.st,
            env.snap,
            (&worker.node_lb, &worker.node_ub),
            &mut lp_sol,
            (&mut node_lp_min_obj, &mut node_safe_min_dual),
            &mut iters,
            cutoff_tightened,
        ) {
            Ok(leaf) => {
                if leaf.is_cutoff {
                    bound_prune_site = Some(BoundPruneSite::LpOpt);
                }
                int_orig_sol = leaf.int_orig_sol;
                extra_incumbent = leaf.extra_incumbent;
                leaf_unresolved = leaf.leaf_unresolved;
            }
            Err(early) => return early,
        }
    }
    let is_cutoff = bound_prune_site.is_some();
    let mut extra_changes = Vec::new();
    let parent_chain = if is_cutoff {
        BoundChain::empty()
    } else {
        node.bound_changes.clone()
    };
    if !is_cutoff
        && !leaf_unresolved
        && int_orig_sol.is_none()
        && !try_worker_local_rc_fix(env, worker, &lp_sol, node_safe_min_dual, &mut extra_changes)
    {
        bound_prune_site = Some(BoundPruneSite::Other);
    }
    let status = if let Some(site) = bound_prune_site {
        WorkerOptStatus::PrunedByBound { site, dual_proof }
    } else if leaf_unresolved {
        WorkerOptStatus::LeafUnresolved
    } else if let Some(sol) = int_orig_sol {
        WorkerOptStatus::IntegralLeaf(sol)
    } else {
        WorkerOptStatus::Fractional
    };
    WorkerNodeResult::Optimal(Box::new(OptimalNodeResult {
        iters,
        node_lp_min_obj,
        node_safe_min_dual,
        status,
        primal: if is_cutoff { Vec::new() } else { lp_sol.primal },
        basis: lp_sol.basis,
        parent_chain,
        extra_changes,
        extra_incumbent,
        cut_obs,
        cut_free_fallback,
    }))
}

fn try_worker_local_rc_fix(
    env: &WorkerEvalEnv<'_>,
    worker: &mut ParallelWorker,
    lp_sol: &LpSolution,
    node_safe_min_dual: f64,
    extra_changes: &mut Vec<BoundChange>,
) -> bool {
    let Some(pb) = env.snap.search.primal_bound else {
        return true;
    };
    if pb.fathoms_min_dual_with_offset(node_safe_min_dual, env.snap.search.min_obj_offset) {
        return true;
    }
    let Some(exact_dual) = lp_sol.safe_dual_bound else {
        return true;
    };
    let rc_in = RcFixInput {
        reduced: &env.st.reduced,
        reduced_costs: &lp_sol.reduced_costs,
        basis: &lp_sol.basis,
        exact_dual,
        orig_sense: env.st.orig_sense,
        inc_min_obj: pb.min_obj(),
    };
    apply_local_reduced_cost_fixing(
        &rc_in,
        &mut worker.node_lb,
        &mut worker.node_ub,
        extra_changes,
    )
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
    let (m, s) = (&env.snap.model, &env.snap.search);
    let lp = &m.lp_epoch.lp;
    node.bound_changes
        .materialize_into(&mut worker.node_changes_buf);
    let bounds_ok = apply_node_bounds_trailed(
        &m.root_lb,
        &m.root_ub,
        &worker.node_changes_buf,
        &mut worker.node_lb,
        &mut worker.node_ub,
        &mut worker.fbbt.trail,
    );
    watches.sync_from(&s.conflicts, &m.root_lb, &m.root_ub);
    let track_obj = s.obj_cutoff.is_some() && !m.obj_prop.is_empty();
    if bounds_ok && track_obj {
        worker.fbbt.reset_obj_touch(m.obj_prop.num_terms());
        worker
            .fbbt
            .record_obj_changes(&m.obj_prop, &worker.node_changes_buf);
    }
    let prop_ok = bounds_ok
        && worker.fbbt.propagate_from_changes_readonly_with_trail(
            (&env.st.reduced, lp),
            (&mut worker.node_lb, &mut worker.node_ub),
            &worker.node_changes_buf,
            (&s.conflicts, watches),
            track_obj.then_some(m.obj_prop.as_ref()),
            true,
        );
    if !prop_ok {
        return WorkerPropRes::FbbtInfeasible;
    }
    let Some(cutoff) = s.obj_cutoff.filter(|_| !m.obj_prop.is_empty()) else {
        return WorkerPropRes::Feasible {
            cutoff_tightened: false,
        };
    };
    let out = worker.fbbt.propagate_objective_phase(
        (&env.st.reduced, lp),
        &m.obj_prop,
        cutoff,
        (&mut worker.node_lb, &mut worker.node_ub),
        (&s.conflicts, watches),
        ObjPhaseOpts::full_node(lp.num_rows, ObjBaseline::RootTouched, TrailMode::Record),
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
        && let Some(graph) = m.conflict_graph.as_deref().filter(|g| !g.is_empty())
    {
        let clq = propagate_clique_obj_at_node(
            (&env.st.reduced, lp),
            (&m.obj_prop, graph, cutoff),
            (&mut worker.node_lb, &mut worker.node_ub),
            &mut worker.fbbt,
            (&s.conflicts, watches),
            true,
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

fn classify_worker_lp_result(
    lp_sol: LpSolution,
    iters: u64,
    node: &SearchNode,
    worker: &mut ParallelWorker,
    env: &WorkerEvalEnv<'_>,
    flags: WorkerLpFlags,
    profiler: &mut ComponentProfiler,
) -> WorkerNodeResult {
    match lp_sol.status {
        LpStatus::Infeasible if flags.cutoff_tightened => WorkerNodeResult::CutoffPruned {
            iters,
            farkas: build_worker_cutoff_farkas(
                env.snap,
                flags.cut_free_fallback,
                lp_sol.farkas_ray,
                (&worker.node_lb, &worker.node_ub),
            ),
        },
        LpStatus::Infeasible => WorkerNodeResult::LpInfeasible {
            iters,
            farkas_ray: lp_sol.farkas_ray,
            node_lb: worker.node_lb.clone(),
            node_ub: worker.node_ub.clone(),
        },
        LpStatus::TimeLimit => WorkerNodeResult::Incomplete { iters },
        LpStatus::IterationLimit => {
            if env.snap.policy.budget.lp_iter_limit().is_some()
                || env.snap.policy.budget.is_stopped()
                || env.lp_cfg.max_iters < u64::MAX
            {
                WorkerNodeResult::Incomplete { iters }
            } else {
                WorkerNodeResult::UnresolvedNumerical {
                    iters,
                    fallback_branch: None,
                }
            }
        }
        LpStatus::NumericalError => WorkerNodeResult::UnresolvedNumerical {
            iters,
            fallback_branch: select_numerr_fallback_branch_var(
                &env.st.int_vars,
                &env.snap.model.lp_epoch.lp,
                (&worker.node_lb, &worker.node_ub),
                &env.snap.search.pseudocosts,
            ),
        },
        LpStatus::Unbounded => WorkerNodeResult::UnresolvedNumerical {
            iters,
            fallback_branch: None,
        },
        LpStatus::DualCutoff | LpStatus::Optimal => {
            finish_worker_lp(iters, lp_sol, node, worker, env, flags, profiler)
        }
    }
}

fn early_worker_outcome(node: SearchNode, result: WorkerNodeResult) -> BatchNodeOutcome {
    BatchNodeOutcome {
        node,
        recovered: false,
        extra_lp_tel: None,
        result,
    }
}

fn eval_node_on_worker(
    node: SearchNode,
    worker: &mut ParallelWorker,
    watches: &mut WatchState,
    env: &WorkerEvalEnv<'_>,
    profiler: &mut ComponentProfiler,
    tel: (&mut LpEpochTelemetry, &mut ObjPropStats),
) -> BatchNodeOutcome {
    let (epoch_tel, obj_stats) = tel;
    let lp = &env.snap.model.lp_epoch.lp;
    crate::work::add((lp.num_rows + lp.num_cols + 64) as u64);
    let prop_mark = ProfileMark::start();
    let cutoff_tightened =
        match propagate_worker_node_domains(&node, worker, watches, env, obj_stats) {
            WorkerPropRes::Feasible { cutoff_tightened } => cutoff_tightened,
            WorkerPropRes::FbbtInfeasible => {
                profiler.record(ProfileComponent::Propagation, prop_mark);
                return early_worker_outcome(node, WorkerNodeResult::FbbtInfeasible);
            }
            WorkerPropRes::CutoffPruned => {
                profiler.record(ProfileComponent::Propagation, prop_mark);
                return early_worker_outcome(
                    node,
                    WorkerNodeResult::CutoffPruned {
                        iters: 0,
                        farkas: None,
                    },
                );
            }
        };
    profiler.record(ProfileComponent::Propagation, prop_mark);

    let lp_mark = ProfileMark::start();
    let (warm_basis, resolve_kind) = resolve_node_basis_for_epoch(
        node.basis.as_ref(),
        env.snap.model.root_basis.as_deref(),
        false,
        &env.snap.model.lp_epoch,
        &mut worker.basis_unpack_buf,
    );
    let lp_out = solve_node_lp_with_retry(
        &mut worker.lp_solver,
        lp,
        (&worker.node_lb, &worker.node_ub),
        warm_basis,
        env.lp_cfg,
        env.snap.policy.budget,
        true,
    );
    record_basis_migration_tel(
        epoch_tel,
        resolve_kind,
        lp_out.iters,
        lp_out.safe_dual_tel.refactorizations,
    );
    profiler.record_lp_split(ProfileComponent::NodeLp, lp_mark, &lp_out.safe_dual_tel);
    let (iters, lp_sol) = (lp_out.iters, lp_out.sol);
    let result = classify_worker_lp_result(
        lp_sol,
        iters,
        &node,
        worker,
        env,
        WorkerLpFlags {
            cutoff_tightened,
            cut_free_fallback: lp_out.cut_free_fallback,
        },
        profiler,
    );
    BatchNodeOutcome {
        node,
        recovered: lp_out.recovered,
        extra_lp_tel: lp_out.extra_tel,
        result,
    }
}

fn sync_worker_epoch(worker: &mut ParallelWorker, snap: &RoundSnapshot) {
    let ep = &snap.model.lp_epoch;
    if worker.epoch_id != ep.id {
        worker.lp_solver = DualSimplexSolver::from_shared_model(Arc::clone(&ep.model));
        worker.fbbt = FbbtWork::new(ep.lp.num_rows);
        worker.epoch_id = ep.id;
    }
    worker.lp_solver.reset_slot_state();
    let _ = worker.lp_solver.take_telemetry();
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
    let mut steps = Vec::with_capacity(snap.policy.max_plunge_nodes);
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
            });
            break;
        };
        let eval_env = WorkerEvalEnv {
            st: static_data,
            snap,
            lp_cfg: &node_cfg,
        };
        let rem_work_cap = snap
            .policy
            .slot_work_cap
            .cap()
            .map(|cap| cap.saturating_sub(slot_work));
        let mut step_work = 0u64;
        let outcome = {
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

struct WorkerLeafOut {
    is_cutoff: bool,
    int_orig_sol: Option<Vec<f64>>,
    extra_incumbent: Option<Vec<f64>>,
    leaf_unresolved: bool,
}

#[inline]
fn clamp_worker_dual(snap: &RoundSnapshot, cutoff_tightened: bool, db: f64) -> f64 {
    if cutoff_tightened || snap.model.root_cutoff_tightened {
        snap.search
            .primal_bound
            .map_or(db, |pb| db.min(pb.min_obj()))
    } else {
        db
    }
}

fn eval_worker_integral_leaf(
    st: &StaticTreeData,
    snap: &RoundSnapshot,
    node_bounds: (&[f64], &[f64]),
    lp_sol: &mut LpSolution,
    objs: (&mut f64, &mut f64),
    iters: &mut u64,
    cutoff_tightened: bool,
) -> Result<WorkerLeafOut, WorkerNodeResult> {
    let (node_lp_min_obj, node_safe_min_dual) = objs;
    let leaf_ctx = LeafVerifyCtx {
        orig_problem: &st.orig_problem,
        reduced: &st.reduced,
        map: &st.map,
        lp: &snap.model.lp_epoch.lp,
        int_vars: &st.int_vars,
        obj_is_integral: st.obj_is_integral,
        budget: snap.policy.budget,
        seed: st.seed,
    };
    let bounds = LeafBounds {
        lb: node_bounds.0,
        ub: node_bounds.1,
        safe_min_dual: *node_safe_min_dual,
        primal_bound: snap.search.primal_bound,
        min_obj_offset: snap.search.min_obj_offset,
    };
    let mut dummy_tel = LpTelemetry::default();
    let mut out = WorkerLeafOut {
        is_cutoff: false,
        int_orig_sol: None,
        extra_incumbent: None,
        leaf_unresolved: false,
    };
    match resolve_integral_leaf(&leaf_ctx, bounds, lp_sol, iters, &mut dummy_tel) {
        IntegralLeafOutcome::Verified(vals) => out.int_orig_sol = Some(vals),
        IntegralLeafOutcome::Infeasible if cutoff_tightened => {
            return Err(WorkerNodeResult::CutoffPruned {
                iters: *iters,
                farkas: None,
            });
        }
        IntegralLeafOutcome::Infeasible => {
            return Err(WorkerNodeResult::LpInfeasible {
                iters: *iters,
                farkas_ray: None,
                node_lb: node_bounds.0.to_vec(),
                node_ub: node_bounds.1.to_vec(),
            });
        }
        IntegralLeafOutcome::PrunedByBound(db) => {
            *node_safe_min_dual =
                clamp_worker_dual(snap, cutoff_tightened, node_safe_min_dual.max(db));
            out.is_cutoff = true;
        }
        IntegralLeafOutcome::Fractional {
            lp_sol: tight_sol,
            incumbent,
        } => {
            out.extra_incumbent = incumbent;
            *lp_sol = *tight_sol;
            *node_lp_min_obj = to_min_obj(st.orig_sense, lp_sol.obj_value);
            *node_safe_min_dual = clamp_worker_dual(
                snap,
                cutoff_tightened,
                node_safe_dual(
                    lp_sol,
                    *node_safe_min_dual,
                    st.orig_sense,
                    st.obj_is_integral,
                ),
            );
        }
        IntegralLeafOutcome::Unresolved {
            incumbent,
            safe_min_dual,
        } => {
            out.extra_incumbent = incumbent;
            *node_safe_min_dual = clamp_worker_dual(
                snap,
                cutoff_tightened,
                node_safe_min_dual.max(safe_min_dual),
            );
            out.leaf_unresolved = true;
        }
    }
    Ok(out)
}
