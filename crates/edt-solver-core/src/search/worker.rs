//! Thread-private parallel B&B worker evaluation using the shared node core helpers.

use crate::cuts::CutRowObs;
use crate::index::NodeId;
use crate::lp::{Basis, DualSimplexSolver, LpConfig, LpSolution};
use crate::profiler::{ComponentProfiler, ProfileComponent, ProfileMark};
use crate::search::conflict::WatchState;
use crate::search::conflict_dual::{
    build_worker_cutoff_farkas, eval_worker_bound_prune_and_dual_proof,
};
use crate::search::conflict_trail::apply_node_bounds_trailed;
use crate::search::fbbt::{ActBase, FbbtWork, TrailSeed};
use crate::search::fbbt_obj::ObjBaseline;
use crate::search::leaf::{LeafBounds, LeafVerifyCtx};
use crate::search::node_lp::{
    NodeLeafStep, NodeLpOutcome, clamp_cutoff_dual, classify_node_lp_status,
    maybe_certify_node_lp_for_rc_fix, node_lp_config_for_dual_floor, resolve_node_integral_leaf,
    solve_epoch_node_lp,
};
use crate::search::parallel_pool::{
    ObjPropStats, OptimalStepOutcome, RoundSnapshot, SlotInput, SlotStep, SlotStepKind,
    StaticTreeData, StepNodeMeta, VirtualSlotOutcome, collect_worker_cut_obs,
    maybe_capture_sep_candidate,
};
use crate::search::plunge_cache::propagate_node_obj_and_clique;
use crate::search::submip::{RcFixInput, apply_local_reduced_cost_fixing};
use crate::search::tree_state::BoundChain;
use crate::search::types::{
    BoundChange, BranchOrigin, BranchParentMeta, SearchNode, is_integer_feasible,
    make_branch_children, node_safe_dual, select_plunge_branch_var, to_min_obj,
};
use crate::stats::{BoundPruneSite, LpEpochTelemetry, LpTelemetry};
use crate::types::PrimalBound;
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
    throttled_cap: Option<u64>,
}

pub(super) enum WorkerOptStatus {
    Fractional,
}

pub(super) struct OptimalNodeResult {
    pub(super) node_safe_min_dual: f64,
    pub(super) status: WorkerOptStatus,
    pub(super) primal: Vec<f64>,
    pub(super) basis: Basis,
    pub(super) cut_free_fallback: bool,
}

#[derive(Default)]
struct WorkerStepMeta {
    depth: u32,
    iters: u64,
    lp_work: u64,
    branch_origin: BranchOrigin,
    recovered: bool,
    extra_lp_tel: Option<LpTelemetry>,
}

impl WorkerStepMeta {
    fn into_step(self, kind: SlotStepKind) -> SlotStep {
        SlotStep {
            depth: self.depth,
            iters: self.iters,
            lp_work: self.lp_work,
            branch_origin: self.branch_origin,
            recovered: self.recovered,
            extra_lp_tel: self.extra_lp_tel,
            kind,
        }
    }

    fn into_done(self, kind: SlotStepKind) -> WorkerEvalOut {
        WorkerEvalOut::Done(Box::new(self.into_step(kind)))
    }

    fn into_opt_done(
        self,
        meta: StepNodeMeta,
        node_lp_min_obj: f64,
        extra_incumbent: Option<Vec<f64>>,
        cut_obs: Option<Vec<CutRowObs>>,
        outcome: OptimalStepOutcome,
    ) -> WorkerEvalOut {
        self.into_done(SlotStepKind::Optimal {
            meta,
            node_lp_min_obj,
            extra_incumbent,
            cut_obs,
            outcome,
        })
    }
}

struct FractionalWorkerNode {
    step_meta: WorkerStepMeta,
    node_id: NodeId,
    origin: StepNodeMeta,
    node_lp_min_obj: f64,
    parent_chain: BoundChain,
    extra_changes: Vec<BoundChange>,
    extra_incumbent: Option<Vec<f64>>,
    cut_obs: Option<Vec<CutRowObs>>,
    opt: OptimalNodeResult,
}

enum WorkerEvalOut {
    Done(Box<SlotStep>),
    Fractional(Box<FractionalWorkerNode>),
}

enum WorkerLeafRes {
    Continue(Option<Vec<f64>>),
    Infeasible,
    Optimal(OptimalStepOutcome, Option<Vec<f64>>),
}

fn eval_worker_integral_leaf(
    env: &WorkerEvalEnv<'_>,
    bounds: (&[f64], &[f64]),
    lp_sol: &mut LpSolution,
    objs: (&mut f64, &mut f64),
    iters: &mut u64,
    cutoff_dep: bool,
) -> WorkerLeafRes {
    let (node_lp_min_obj, node_safe_min_dual) = objs;
    let clamp_min = cutoff_dep
        .then(|| env.snap.search.primal_bound.map(PrimalBound::min_obj))
        .flatten();
    let leaf_ctx = LeafVerifyCtx {
        orig_problem: &env.st.orig_problem,
        reduced: &env.st.reduced,
        map: &env.st.map,
        lp: &env.snap.model.lp_epoch.lp,
        int_vars: &env.st.int_vars,
        obj_is_integral: env.st.obj_is_integral,
        budget: env.snap.policy.budget,
        seed: env.st.seed,
    };
    let leaf_bounds = LeafBounds {
        lb: bounds.0,
        ub: bounds.1,
        safe_min_dual: *node_safe_min_dual,
        primal_bound: env.snap.search.primal_bound,
        min_obj_offset: env.snap.search.min_obj_offset,
    };
    let mut dummy_tel = LpTelemetry::default();
    match resolve_node_integral_leaf(
        &leaf_ctx,
        leaf_bounds,
        clamp_min,
        lp_sol,
        (node_lp_min_obj, node_safe_min_dual),
        iters,
        &mut dummy_tel,
    ) {
        NodeLeafStep::Verified(sol) => {
            WorkerLeafRes::Optimal(OptimalStepOutcome::IntegralLeaf(sol), None)
        }
        NodeLeafStep::Infeasible => WorkerLeafRes::Infeasible,
        NodeLeafStep::PrunedByBound => WorkerLeafRes::Optimal(
            OptimalStepOutcome::PrunedByBound(BoundPruneSite::LpOpt, None),
            None,
        ),
        NodeLeafStep::Unresolved(inc) => {
            WorkerLeafRes::Optimal(OptimalStepOutcome::LeafUnresolved(*node_safe_min_dual), inc)
        }
        NodeLeafStep::Fractional(inc) => {
            if env.snap.search.primal_bound.is_some_and(|pb| {
                pb.fathoms_min_dual_with_offset(*node_safe_min_dual, env.snap.search.min_obj_offset)
            }) {
                WorkerLeafRes::Optimal(
                    OptimalStepOutcome::PrunedByBound(BoundPruneSite::LpOpt, None),
                    inc,
                )
            } else {
                WorkerLeafRes::Continue(inc)
            }
        }
    }
}

fn finish_worker_lp(
    mut meta: WorkerStepMeta,
    mut lp_sol: LpSolution,
    node: SearchNode,
    worker: &mut ParallelWorker,
    env: &WorkerEvalEnv<'_>,
    flags: (bool, bool),
    profiler: &mut ComponentProfiler,
) -> WorkerEvalOut {
    let (cutoff_tightened, cut_free_fallback) = flags;
    let cutoff_dep = cutoff_tightened || env.snap.model.root_cutoff_tightened;
    let inc_min = env.snap.search.primal_bound.map(PrimalBound::min_obj);
    let mut node_lp_min_obj = to_min_obj(env.st.orig_sense, lp_sol.obj_value);
    let mut node_safe_min_dual = clamp_cutoff_dual(
        node_safe_dual(
            &lp_sol,
            node.dual_bound,
            env.st.orig_sense,
            env.st.obj_is_integral,
        ),
        cutoff_dep,
        inc_min,
    );
    let origin = (!cut_free_fallback).then_some(node.origin).flatten();
    let (bound_prune_site, dual_proof) = eval_worker_bound_prune_and_dual_proof(
        (env.st, env.snap),
        &lp_sol,
        node_safe_min_dual,
        (&worker.node_lb, &worker.node_ub),
        &mut worker.fbbt.trail,
        flags,
        profiler,
    );
    let cut_obs =
        (!cut_free_fallback && bound_prune_site.is_none() && env.snap.policy.track_cut_activity)
            .then(|| {
                collect_worker_cut_obs(
                    &env.snap.model.lp_epoch,
                    &lp_sol,
                    env.snap.policy.degenerate_slack_tol,
                )
            })
            .flatten();
    if let Some(site) = bound_prune_site {
        return meta.into_opt_done(
            origin,
            node_lp_min_obj,
            None,
            cut_obs,
            OptimalStepOutcome::PrunedByBound(site, dual_proof),
        );
    }

    let mut extra_incumbent = None;
    if is_integer_feasible(&lp_sol.primal, &env.st.int_vars) {
        match eval_worker_integral_leaf(
            env,
            (&worker.node_lb, &worker.node_ub),
            &mut lp_sol,
            (&mut node_lp_min_obj, &mut node_safe_min_dual),
            &mut meta.iters,
            cutoff_dep,
        ) {
            WorkerLeafRes::Continue(inc) => extra_incumbent = inc,
            WorkerLeafRes::Optimal(outcome, inc) => {
                return meta.into_opt_done(origin, node_lp_min_obj, inc, cut_obs, outcome);
            }
            WorkerLeafRes::Infeasible if cutoff_tightened => {
                return meta.into_done(SlotStepKind::CutoffPruned(None));
            }
            WorkerLeafRes::Infeasible => {
                return meta.into_done(SlotStepKind::LpInfeasible {
                    node,
                    farkas_ray: None,
                    node_lb: worker.node_lb.clone(),
                    node_ub: worker.node_ub.clone(),
                });
            }
        }
    }

    let mut extra_changes = Vec::new();
    if !try_worker_local_rc_fix(env, worker, &lp_sol, &mut extra_changes) {
        return meta.into_opt_done(
            origin,
            node_lp_min_obj,
            extra_incumbent,
            cut_obs,
            OptimalStepOutcome::PrunedByBound(BoundPruneSite::Other, None),
        );
    }

    WorkerEvalOut::Fractional(Box::new(FractionalWorkerNode {
        step_meta: meta,
        node_id: node.id,
        origin,
        node_lp_min_obj,
        parent_chain: node.bound_changes,
        extra_changes,
        extra_incumbent,
        cut_obs,
        opt: OptimalNodeResult {
            node_safe_min_dual,
            status: WorkerOptStatus::Fractional,
            primal: lp_sol.primal,
            basis: lp_sol.basis,
            cut_free_fallback,
        },
    }))
}

fn try_worker_local_rc_fix(
    env: &WorkerEvalEnv<'_>,
    worker: &mut ParallelWorker,
    lp_sol: &LpSolution,
    extra_changes: &mut Vec<BoundChange>,
) -> bool {
    let (Some(pb), Some(exact_dual)) = (env.snap.search.primal_bound, lp_sol.safe_dual_bound)
    else {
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

fn branch_worker_node(
    frac: FractionalWorkerNode,
    node_bounds: (&[f64], &[f64]),
    static_data: &StaticTreeData,
    snap: &RoundSnapshot,
) -> (SlotStep, Option<SearchNode>) {
    let depth = frac.step_meta.depth;
    let opt = frac.opt;
    let make_step = |outcome: OptimalStepOutcome| {
        frac.step_meta.into_step(SlotStepKind::Optimal {
            meta: frac.origin,
            node_lp_min_obj: frac.node_lp_min_obj,
            extra_incumbent: frac.extra_incumbent,
            cut_obs: frac.cut_obs,
            outcome,
        })
    };
    let Some(bvar) = select_plunge_branch_var(
        &static_data.int_vars,
        &opt.primal,
        node_bounds,
        &snap.search.pseudocosts,
        snap.search.max_activity,
        &snap.search.activity,
    ) else {
        return (
            make_step(OptimalStepOutcome::AllIntegralUnresolved(
                opt.node_safe_min_dual,
            )),
            None,
        );
    };
    let arc_basis = Arc::new(opt.basis);
    let branch_meta = BranchParentMeta {
        parent_id: frac.node_id,
        bvar,
        x_val: opt.primal[bvar],
        depth,
        dual_bound: opt.node_safe_min_dual,
        parent_lp_obj: frac.node_lp_min_obj,
        basis: &arc_basis,
        active_cuts: &snap.model.lp_epoch.active_cuts,
        record_pseudocost: !opt.cut_free_fallback,
        branch_origin: BranchOrigin::Standard,
    };
    let mut tmp_id = 0u64;
    let (mut left, mut right) = make_branch_children(
        &branch_meta,
        &frac.parent_chain,
        frac.extra_changes,
        &mut tmp_id,
    );
    left.id = NodeId(0);
    right.id = NodeId(0);
    let frac_down = (branch_meta.x_val - branch_meta.x_val.floor()).clamp(1e-4, 1.0 - 1e-4);
    let down_better = snap.search.pseudocosts.avg_down(bvar) * frac_down
        <= snap.search.pseudocosts.avg_up(bvar) * (1.0 - frac_down);
    let (dive_child, sibling) = if down_better {
        (left, right)
    } else {
        (right, left)
    };
    (
        make_step(OptimalStepOutcome::Branched(sibling)),
        Some(dive_child),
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
        && worker.fbbt.propagate_from_trail_with_base(
            (&env.st.reduced, lp),
            (&mut worker.node_lb, &mut worker.node_ub),
            TrailSeed::Full,
            (&s.conflicts, watches),
            track_obj.then_some(m.obj_prop.as_ref()),
            &m.row_act_base,
        );
    if !prop_ok {
        return WorkerPropRes::FbbtInfeasible;
    }
    let Some(cutoff) = s.obj_cutoff.filter(|_| !m.obj_prop.is_empty()) else {
        return WorkerPropRes::Feasible {
            cutoff_tightened: false,
        };
    };
    match propagate_node_obj_and_clique(
        (&env.st.reduced, lp, &m.obj_prop),
        (m.conflict_graph.as_deref(), cutoff, node.depth),
        Some(ObjBaseline::RootTouched),
        (&mut worker.node_lb, &mut worker.node_ub),
        (&mut worker.fbbt, ActBase::Root(&m.row_act_base)),
        (&s.conflicts, watches),
        obj_stats,
    ) {
        None => WorkerPropRes::CutoffPruned,
        Some((cutoff_tightened, _)) => WorkerPropRes::Feasible { cutoff_tightened },
    }
}

fn solve_worker_node_lp(
    worker: &mut ParallelWorker,
    node: &SearchNode,
    env: &WorkerEvalEnv<'_>,
    profiler: &mut ComponentProfiler,
    epoch_tel: &mut LpEpochTelemetry,
) -> crate::search::node_lp::NodeLpOut {
    let node_cfg = node_lp_config_for_dual_floor(env.lp_cfg, node.dual_bound);
    let mut lp_out = solve_epoch_node_lp(
        &mut worker.lp_solver,
        &env.snap.model.lp_epoch,
        (
            node.basis.as_ref(),
            env.snap.model.root_basis.as_deref(),
            false,
        ),
        &mut worker.basis_unpack_buf,
        (&worker.node_lb, &worker.node_ub),
        (&node_cfg, env.snap.policy.budget),
        (profiler, epoch_tel),
    );
    let inc_min = env.snap.search.primal_bound.map(PrimalBound::min_obj);
    maybe_certify_node_lp_for_rc_fix(
        &mut worker.lp_solver,
        &mut lp_out,
        &env.st.int_vars,
        inc_min,
    );
    lp_out
}

fn eval_node_on_worker(
    node: SearchNode,
    worker: &mut ParallelWorker,
    watches: &mut WatchState,
    env: &WorkerEvalEnv<'_>,
    profiler: &mut ComponentProfiler,
    tel: (&mut LpEpochTelemetry, &mut ObjPropStats),
) -> WorkerEvalOut {
    let (epoch_tel, obj_stats) = tel;
    let lp = &env.snap.model.lp_epoch.lp;
    crate::work::add((lp.num_rows + lp.num_cols + 64) as u64);
    let prop_mark = ProfileMark::start();
    let depth = node.depth;
    let cutoff_tightened =
        match propagate_worker_node_domains(&node, worker, watches, env, obj_stats) {
            WorkerPropRes::Feasible { cutoff_tightened } => cutoff_tightened,
            WorkerPropRes::FbbtInfeasible => {
                profiler.record(ProfileComponent::Propagation, prop_mark);
                return WorkerStepMeta {
                    depth,
                    ..WorkerStepMeta::default()
                }
                .into_done(SlotStepKind::FbbtInfeasible(node));
            }
            WorkerPropRes::CutoffPruned => {
                profiler.record(ProfileComponent::Propagation, prop_mark);
                return WorkerStepMeta {
                    depth,
                    ..WorkerStepMeta::default()
                }
                .into_done(SlotStepKind::CutoffPruned(None));
            }
        };
    profiler.record(ProfileComponent::Propagation, prop_mark);

    let lp_out = solve_worker_node_lp(worker, &node, env, profiler, epoch_tel);
    let meta = WorkerStepMeta {
        depth: node.depth,
        iters: lp_out.iters,
        lp_work: lp_out.lp_work,
        branch_origin: node.branch_origin,
        recovered: lp_out.recovered,
        extra_lp_tel: lp_out.extra_tel,
    };
    let iter_is_budget = env.snap.policy.budget.lp_iter_limit().is_some()
        || env.snap.policy.budget.is_stopped()
        || env.lp_cfg.max_iters < u64::MAX;
    match classify_node_lp_status(
        lp_out.sol,
        &env.st.int_vars,
        lp,
        (&worker.node_lb, &worker.node_ub),
        &env.snap.search.pseudocosts,
        (cutoff_tightened, iter_is_budget),
    ) {
        NodeLpOutcome::CutoffPruned { farkas_ray } => {
            let farkas = build_worker_cutoff_farkas(
                env.snap,
                lp_out.cut_free_fallback,
                farkas_ray,
                (&worker.node_lb, &worker.node_ub),
            );
            meta.into_done(SlotStepKind::CutoffPruned(farkas))
        }
        NodeLpOutcome::LpInfeasible { farkas_ray } => meta.into_done(SlotStepKind::LpInfeasible {
            node,
            farkas_ray,
            node_lb: worker.node_lb.clone(),
            node_ub: worker.node_ub.clone(),
        }),
        NodeLpOutcome::Incomplete { .. } => {
            let budget_throttled = env.throttled_cap.is_some_and(|cap| meta.iters >= cap);
            meta.into_done(SlotStepKind::Incomplete {
                node,
                budget_throttled,
            })
        }
        NodeLpOutcome::UnresolvedNumerical {
            status,
            fallback_branch,
        } => meta.into_done(SlotStepKind::UnresolvedNumerical {
            node,
            status,
            fallback_branch,
        }),
        NodeLpOutcome::Optimal(lp_sol) => finish_worker_lp(
            meta,
            *lp_sol,
            node,
            worker,
            env,
            (cutoff_tightened, lp_out.cut_free_fallback),
            profiler,
        ),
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
                lp_work: 0,
                branch_origin: BranchOrigin::Standard,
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
            throttled_cap,
        };
        let rem_work_cap = snap
            .policy
            .slot_work_cap
            .cap()
            .map(|cap| cap.saturating_sub(slot_work));
        let mut step_work = 0u64;
        let eval_out = {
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
        let (step, next_dive) = match eval_out {
            WorkerEvalOut::Done(step) => (*step, None),
            WorkerEvalOut::Fractional(frac) => {
                let bounds = (&worker.node_lb[..], &worker.node_ub[..]);
                maybe_capture_sep_candidate(
                    snap,
                    frac.step_meta.depth,
                    &frac.opt,
                    bounds,
                    &mut sep_candidate,
                );
                branch_worker_node(*frac, bounds, static_data, snap)
            }
        };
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
