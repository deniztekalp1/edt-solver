//! Thread-private parallel B&B worker evaluation using the shared node core helpers.

use crate::budget::Budget;
use crate::index::NodeId;
use crate::lp::{Basis, DualSimplexSolver, LpConfig, LpProblem, LpSolution, LpStatus};
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, ObjSense};
use crate::search::INT_TOL;
use crate::search::conflict::{ConflictStore, WatchState};
use crate::search::fbbt::FbbtWork;
use crate::search::leaf::{IntegralLeafOutcome, LeafBounds, LeafVerifyCtx, resolve_integral_leaf};
use crate::search::node::{apply_node_bounds, node_safe_dual, solve_node_lp_with_retry};
use crate::search::parallel_pool::{
    OptimalStepOutcome, RoundSnapshot, SlotInput, SlotStep, SlotStepKind, StaticTreeData,
    StepNodeMeta, VirtualSlotOutcome,
};
use crate::search::replay::{WorkerReplaySnap, capture_worker_replay_snap};
use crate::search::submip::{RcFixInput, apply_local_reduced_cost_fixing};
use crate::search::telemetry::SearchMetrics;
use crate::search::types::{
    BoundChange, BranchParentMeta, Pseudocosts, SearchNode, gap_closed, is_integer_feasible,
    make_branch_children, to_min_obj,
};
use crate::stats::LpTelemetry;
use std::sync::Arc;

pub(super) struct ParallelWorker {
    pub(super) lp_solver: DualSimplexSolver,
    pub(super) fbbt: FbbtWork,
    pub(super) node_lb: Vec<f64>,
    pub(super) node_ub: Vec<f64>,
}

#[derive(Clone, Copy)]
pub(super) struct WorkerEvalEnv<'a> {
    pub(super) orig_problem: &'a MipProblem,
    pub(super) reduced: &'a MipProblem,
    pub(super) map: &'a PresolveMap,
    pub(super) lp: &'a LpProblem,
    pub(super) root_lb: &'a [f64],
    pub(super) root_ub: &'a [f64],
    pub(super) conflicts: &'a ConflictStore,
    pub(super) int_vars: &'a [usize],
    pub(super) orig_sense: ObjSense,
    pub(super) obj_is_integral: bool,
    pub(super) inc_min_snap: Option<f64>,
    pub(super) budget: Budget,
    pub(super) seed: u64,
    pub(super) lp_cfg: &'a LpConfig,
    pub(super) capture_replay: bool,
}

/// Output of a node LP solve including retry/fallback metadata.
pub(super) struct NodeLpOut {
    pub(super) sol: LpSolution,
    pub(super) iters: u64,
    pub(super) recovered: bool,
    pub(super) extra_tel: Option<LpTelemetry>,
}

/// Runs one deterministic unscaled LP fallback solve using remaining budget.
pub(super) fn solve_unscaled_fallback(
    lp: &LpProblem,
    bounds: (&[f64], &[f64]),
    base_cfg: &LpConfig,
    rem_iters: u64,
    budget: Budget,
) -> (DualSimplexSolver, LpSolution) {
    let mut unscaled = DualSimplexSolver::new(lp, false);
    let cfg = LpConfig {
        max_iters: rem_iters,
        time_limit_s: budget.lp_time_limit_s(base_cfg.time_limit_s),
        seed: base_cfg.seed.wrapping_add(0x9e37_79b9),
        use_scaling: false,
        ..base_cfg.clone()
    };
    let mut sol = unscaled.solve_with_bounds(bounds.0, bounds.1, None, &cfg);
    sol.basis.dse_weights = None;
    (unscaled, sol)
}

/// Solves a root LP with scaling and retries once unscaled on `LpStatus::NumericalError`.
pub(super) fn solve_root_lp_with_recovery(
    lp: &LpProblem,
    budget: Budget,
    seed: u64,
    metrics: &mut SearchMetrics,
) -> (DualSimplexSolver, LpSolution) {
    let mut solver = DualSimplexSolver::new(lp, true);
    let base_cfg = LpConfig {
        max_iters: budget.remaining_lp_iters(metrics.lp_iters, 200_000) as u64,
        time_limit_s: budget.lp_time_limit_s(f64::INFINITY),
        seed,
        ..LpConfig::default()
    };
    let mut sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &base_cfg);
    metrics.lp_iters += sol.iters;
    metrics.telemetry.lp.merge(&solver.take_telemetry());
    if sol.status != LpStatus::NumericalError {
        return (solver, sol);
    }
    let retry_iters = budget.remaining_lp_iters(metrics.lp_iters, 200_000) as u64;
    if budget.is_time_exceeded() || retry_iters == 0 {
        return (solver, sol);
    }
    let (mut unscaled, retry_sol) =
        solve_unscaled_fallback(lp, (&lp.col_lb, &lp.col_ub), &base_cfg, retry_iters, budget);
    metrics.lp_iters += retry_sol.iters;
    metrics.telemetry.lp.merge(&unscaled.take_telemetry());
    if !matches!(
        retry_sol.status,
        LpStatus::NumericalError | LpStatus::TimeLimit | LpStatus::IterationLimit
    ) {
        metrics.telemetry.search.numerical_recoveries += 1;
        solver = unscaled;
    }
    sol = retry_sol;
    (solver, sol)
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
    pub(super) extra_changes: Vec<BoundChange>,
    pub(super) int_orig_sol: Option<Vec<f64>>,
    pub(super) leaf_unresolved: bool,
}

pub(super) enum WorkerNodeResult {
    FbbtInfeasible,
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

fn finish_worker_lp(
    mut iters: u64,
    mut lp_sol: LpSolution,
    node: &SearchNode,
    worker: &mut ParallelWorker,
    env: &WorkerEvalEnv<'_>,
) -> WorkerNodeResult {
    let mut node_lp_min_obj = to_min_obj(env.orig_sense, lp_sol.obj_value);
    let mut node_safe_min_dual = node_safe_dual(
        &lp_sol,
        node.dual_bound,
        env.orig_sense,
        env.obj_is_integral,
    );
    let is_cutoff = lp_sol.status == LpStatus::DualCutoff;
    let mut int_orig_sol = None;
    let mut leaf_unresolved = false;
    if !is_cutoff && is_integer_feasible(&lp_sol.primal, env.int_vars) {
        let leaf_ctx = LeafVerifyCtx {
            orig_problem: env.orig_problem,
            reduced: env.reduced,
            map: env.map,
            lp: env.lp,
            int_vars: env.int_vars,
            budget: env.budget,
            seed: env.seed,
        };
        let bounds = LeafBounds {
            lb: &worker.node_lb,
            ub: &worker.node_ub,
            safe_min_dual: node_safe_min_dual,
        };
        let mut dummy_tel = LpTelemetry::default();
        match resolve_integral_leaf(&leaf_ctx, bounds, &lp_sol, &mut iters, &mut dummy_tel) {
            IntegralLeafOutcome::Verified(vals) => int_orig_sol = Some(vals),
            IntegralLeafOutcome::Infeasible => {
                return WorkerNodeResult::LpInfeasible {
                    iters,
                    farkas_ray: None,
                    node_lb: worker.node_lb.clone(),
                    node_ub: worker.node_ub.clone(),
                };
            }
            IntegralLeafOutcome::Fractional(tight_sol) => {
                lp_sol = *tight_sol;
                node_lp_min_obj = to_min_obj(env.orig_sense, lp_sol.obj_value);
                node_safe_min_dual = node_safe_dual(
                    &lp_sol,
                    node_safe_min_dual,
                    env.orig_sense,
                    env.obj_is_integral,
                );
            }
            IntegralLeafOutcome::Unresolved { incumbent } => {
                int_orig_sol = incumbent;
                leaf_unresolved = true;
            }
        }
    }
    let mut extra_changes = if is_cutoff {
        Vec::new()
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
        extra_changes,
        rc_infeasible,
        int_orig_sol,
        leaf_unresolved,
    }))
}

pub(super) fn select_plunge_branch_var(
    int_vars: &[usize],
    primal: &[f64],
    pseudocosts: &Pseudocosts,
    max_activity: f64,
    activity: &[f64],
) -> Option<usize> {
    let mut best: Option<(usize, f64, f64)> = None;
    let mut max_pscore = 0.0_f64;
    let mut fracs: Vec<(usize, f64, f64)> = Vec::new();
    for &j in int_vars {
        let x = primal[j];
        let (f_down, f_up) = (x - x.floor(), x.ceil() - x);
        if f_down.min(f_up) > INT_TOL {
            let pscore = pseudocosts.product_score(j, f_down);
            max_pscore = max_pscore.max(pscore);
            fracs.push((j, f_down, pscore));
        }
    }
    let w = if max_pscore > 1e-6 {
        0.15 * max_pscore
    } else {
        1.0
    };
    for (j, f_down, mut score) in fracs {
        if max_activity > 0.0 && j < activity.len() {
            score += w * (activity[j] / max_activity);
        }
        let better = match best {
            None => true,
            Some((bj, bf, bs)) => {
                score
                    .total_cmp(&bs)
                    .then_with(|| (bf - 0.5).abs().total_cmp(&(f_down - 0.5).abs()))
                    .then_with(|| bj.cmp(&j))
                    == std::cmp::Ordering::Greater
            }
        };
        if better {
            best = Some((j, f_down, score));
        }
    }
    best.map(|(j, _, _)| j)
}

pub(super) fn eval_node_on_worker(
    node: SearchNode,
    worker: &mut ParallelWorker,
    watches: &mut WatchState,
    env: &WorkerEvalEnv<'_>,
) -> BatchNodeOutcome {
    crate::work::add((env.lp.num_rows + env.lp.num_cols + 64) as u64);
    let bounds_ok = apply_node_bounds(
        env.root_lb,
        env.root_ub,
        &node.bound_changes,
        &mut worker.node_lb,
        &mut worker.node_ub,
    );
    watches.sync_from(env.conflicts, env.root_lb, env.root_ub);
    if !bounds_ok
        || !worker.fbbt.propagate_from_changes_readonly(
            env.reduced,
            env.lp,
            (&mut worker.node_lb, &mut worker.node_ub),
            &node.bound_changes,
            (env.conflicts, watches),
        )
    {
        return BatchNodeOutcome {
            node,
            recovered: false,
            extra_lp_tel: None,
            result: WorkerNodeResult::FbbtInfeasible,
            replay: None,
        };
    }

    let lp_out = solve_node_lp_with_retry(
        &mut worker.lp_solver,
        env.lp,
        (&worker.node_lb, &worker.node_ub),
        node.basis.as_deref(),
        env.lp_cfg,
        env.budget,
    );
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
        LpStatus::Infeasible => WorkerNodeResult::LpInfeasible {
            iters,
            farkas_ray: lp_sol.farkas_ray,
            node_lb: worker.node_lb.clone(),
            node_ub: worker.node_ub.clone(),
        },
        LpStatus::TimeLimit | LpStatus::IterationLimit => WorkerNodeResult::Incomplete { iters },
        LpStatus::NumericalError | LpStatus::Unbounded => {
            WorkerNodeResult::UnresolvedNumerical { iters }
        }
        LpStatus::DualCutoff | LpStatus::Optimal => {
            finish_worker_lp(iters, lp_sol, &node, worker, env)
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

fn make_slot_lp_cfg(snap: &RoundSnapshot, slot_used_iters: u64) -> Option<(LpConfig, Option<u64>)> {
    let mut cfg = snap.lp_cfg.clone();
    let mut throttled_cap = None;
    if let Some(cap) = snap.slot_iter_cap {
        let rem = cap.saturating_sub(slot_used_iters);
        if rem == 0 {
            return None;
        }
        if rem < cfg.max_iters {
            cfg.max_iters = rem;
            throttled_cap = Some(rem);
        }
    }
    Some((cfg, throttled_cap))
}

fn can_continue_plunge(
    snap: &RoundSnapshot,
    steps_done: usize,
    slot_used_iters: u64,
    slot_work: u64,
) -> bool {
    steps_done < snap.max_plunge_nodes
        && slot_used_iters < snap.max_plunge_iters
        && snap.slot_iter_cap.is_none_or(|cap| slot_used_iters < cap)
        && snap.slot_work_cap.is_none_or(|cap| slot_work < cap)
        && !snap.budget.is_time_exceeded()
}

pub(super) fn eval_virtual_slot(
    mut input: SlotInput,
    worker: &mut ParallelWorker,
    static_data: &StaticTreeData,
    snap: &RoundSnapshot,
) -> VirtualSlotOutcome {
    worker.lp_solver.reset_slot_state();
    let _ = worker.lp_solver.take_telemetry();

    let start_node_id = input.start_node.id;
    let mut cur_node = Some(input.start_node);
    let mut steps = Vec::with_capacity(snap.max_plunge_nodes);
    let mut slot_used_iters = 0u64;
    let mut slot_work = 0u64;
    let mut carry_next = None;

    while let Some(node) = cur_node.take() {
        let Some((node_cfg, throttled_cap)) = make_slot_lp_cfg(snap, slot_used_iters) else {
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
        let eval_env = WorkerEvalEnv {
            orig_problem: &static_data.orig_problem,
            reduced: &static_data.reduced,
            map: &static_data.map,
            lp: &static_data.lp,
            root_lb: &snap.root_lb,
            root_ub: &snap.root_ub,
            conflicts: &snap.conflicts,
            int_vars: &static_data.int_vars,
            orig_sense: static_data.orig_sense,
            obj_is_integral: static_data.obj_is_integral,
            inc_min_snap: snap.inc_min_snap,
            budget: snap.budget,
            seed: static_data.seed,
            lp_cfg: &node_cfg,
            capture_replay: snap.capture_replay,
        };
        let rem_work_cap = snap.slot_work_cap.map(|cap| cap.saturating_sub(slot_work));
        let mut step_work = 0u64;
        let mut outcome = {
            let _collect = crate::work::WorkCollect::with_limit(&mut step_work, rem_work_cap);
            eval_node_on_worker(node, worker, &mut input.watches, &eval_env)
        };
        if let Some(ref mut r) = outcome.replay {
            r.step_work = step_work;
        }
        slot_work = slot_work.saturating_add(step_work);
        let (step, next_dive) = convert_node_outcome(outcome, throttled_cap, static_data, snap);
        slot_used_iters = slot_used_iters.saturating_add(step.iters);
        steps.push(step);
        if let Some(dive_child) = next_dive {
            if can_continue_plunge(snap, steps.len(), slot_used_iters, slot_work) {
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
    }
}

fn convert_node_outcome(
    outcome: BatchNodeOutcome,
    throttled_cap: Option<u64>,
    static_data: &StaticTreeData,
    snap: &RoundSnapshot,
) -> (SlotStep, Option<SearchNode>) {
    let depth = outcome.node.depth;
    let node_id = outcome.node.id;
    let recovered = outcome.recovered;
    let extra_lp_tel = outcome.extra_lp_tel;
    let replay = outcome.replay;
    let (iters, kind, dive) = match outcome.result {
        WorkerNodeResult::FbbtInfeasible => (0, SlotStepKind::FbbtInfeasible(outcome.node), None),
        WorkerNodeResult::LpInfeasible {
            iters,
            farkas_ray,
            node_lb,
            node_ub,
        } => (
            iters,
            SlotStepKind::LpInfeasible {
                node: outcome.node,
                farkas_ray,
                node_lb,
                node_ub,
            },
            None,
        ),
        WorkerNodeResult::Incomplete { iters } => (
            iters,
            SlotStepKind::Incomplete {
                node: outcome.node,
                budget_throttled: throttled_cap.is_some_and(|cap| iters >= cap),
            },
            None,
        ),
        WorkerNodeResult::UnresolvedNumerical { iters } => {
            (iters, SlotStepKind::UnresolvedNumerical(outcome.node), None)
        }
        WorkerNodeResult::Optimal(opt) => {
            let meta = StepNodeMeta::from_node(&outcome.node);
            let (opt_out, dive) = classify_optimal_step(node_id, depth, *opt, static_data, snap);
            (
                opt_out.0,
                SlotStepKind::Optimal {
                    meta,
                    node_lp_min_obj: opt_out.1,
                    outcome: opt_out.2,
                },
                dive,
            )
        }
    };
    (
        SlotStep {
            depth,
            iters,
            recovered,
            extra_lp_tel,
            kind,
            replay,
        },
        dive,
    )
}

fn classify_optimal_step(
    parent_id: NodeId,
    depth: u32,
    opt: OptimalNodeResult,
    static_data: &StaticTreeData,
    snap: &RoundSnapshot,
) -> ((u64, f64, OptimalStepOutcome), Option<SearchNode>) {
    let (iters, lp_obj) = (opt.iters, opt.node_lp_min_obj);
    if opt.leaf_unresolved {
        return (
            (
                iters,
                lp_obj,
                OptimalStepOutcome::LeafUnresolved {
                    node_safe_min_dual: opt.node_safe_min_dual,
                    int_orig_sol: opt.int_orig_sol,
                },
            ),
            None,
        );
    }
    if let Some(orig_sol) = opt.int_orig_sol {
        return (
            (iters, lp_obj, OptimalStepOutcome::IntegralLeaf(orig_sol)),
            None,
        );
    }
    if opt.rc_infeasible
        || snap
            .inc_min_snap
            .is_some_and(|bm| gap_closed(bm, opt.node_safe_min_dual))
    {
        return ((iters, lp_obj, OptimalStepOutcome::PrunedByBound), None);
    }
    let Some(bvar) = select_plunge_branch_var(
        &static_data.int_vars,
        &opt.primal,
        &snap.pseudocosts,
        snap.max_activity,
        &snap.activity,
    ) else {
        return (
            (
                iters,
                lp_obj,
                OptimalStepOutcome::AllIntegralUnresolved(opt.node_safe_min_dual),
            ),
            None,
        );
    };
    let arc_basis = Arc::new(opt.basis);
    let branch_meta = BranchParentMeta {
        parent_id,
        bvar,
        x_val: opt.primal[bvar],
        depth,
        dual_bound: opt.node_safe_min_dual,
        parent_lp_obj: lp_obj,
        basis: &arc_basis,
    };
    let mut tmp_id = 0u64;
    let (mut left, mut right) = make_branch_children(&branch_meta, opt.extra_changes, &mut tmp_id);
    left.id = NodeId(0);
    right.id = NodeId(0);
    let down_better = snap.pseudocosts.avg_down(bvar) * left.parent_frac
        <= snap.pseudocosts.avg_up(bvar) * right.parent_frac;
    let (dive_child, sibling) = if down_better {
        (left, right)
    } else {
        (right, left)
    };
    (
        (iters, lp_obj, OptimalStepOutcome::Branched(sibling)),
        Some(dive_child),
    )
}
