use crate::budget::Timer;
use crate::cuts::{
    CutConfig, CutEnv, CutLoopProfileCtx, root_cut_work_budget, run_root_cut_loop_profiled,
};
use crate::cuts::{RoundHeurFeedback, RoundHeurRequest};
use crate::index::NodeId;
use crate::lp::Basis;
use crate::lp::{DualSimplexSolver, LpProblem};
use crate::presolve::PresolveMap;
use crate::problem::MipProblem;
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::search::cdsearch::{CdSearchInput, try_cdsearch};
use crate::search::diving::{DiveMode, try_diving_heuristic, try_rins_dive};
use crate::search::feas_jump::{FeasJumpConfig, FeasJumpInput, try_feasibility_jump_with_bounds};
use crate::search::heuristics::{HeurCtx, try_rounding_heuristic};
use crate::search::heuristics::{PolishCtx, polish_binary_incumbent};
use crate::search::local_mip::{
    LocalMipConfig, LocalMipInput, post_lp_local_mip_efforts, pre_lp_local_mip_efforts,
    try_local_mip,
};
use crate::search::packing_heur::{PackingConfig, try_packing_incumbent};
use crate::search::polish::{SwapLpRepair, SwapPolishCtx, polish_binary_2opt};
use crate::search::root::{RootEnv, RootIterData, RootState};
use crate::search::root_heuristics::{accept_root, root_heur_ctx};
use crate::search::submip::FixRateAdapter;
use crate::search::submip::{
    SubMipBudgetMode, SubMipOutcome, SubMipReq, relative_gap, try_rins_submip_with_target,
};
use crate::search::telemetry::{
    HeurRecordCtx, RecordedHeurOutcome, run_recorded_heuristic,
    run_recorded_submip_heuristic_outcome,
};
use crate::search::types::IncumbentTracker;
use crate::search::types::{SearchOutput, certified_lattice_optimal, round_min_dual_to_lattice};
use crate::stats::{HeurCallRecord, HeurOutcome};
use crate::stats::{HeurPhase, LpTelemetry, SolveStatus, TraceEvent};
use crate::toggles::Component;

const LOCAL_MIP_MAX_NNZ: usize = 2_000_000;
const ROOT_RINS_MAX_PASSES: u64 = 5;
const ROOT_RINS_BASE_MAX_NODES: u64 = 120;
const ROOT_RINS_IMPROVE_BONUS_NODES: u64 = 50;

fn dispatch_local_mip(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lp: &LpProblem,
    init_x: Option<&[f64]>,
    lp_solver: Option<&mut DualSimplexSolver>,
    cfg: LocalMipConfig,
) {
    let phase = if init_x.is_none() {
        HeurPhase::PreLp
    } else {
        HeurPhase::RootPostCut
    };
    let dual = st
        .root_min_dual
        .is_finite()
        .then(|| lp.to_orig_obj(st.root_min_dual));
    let ctx = HeurRecordCtx::root(phase, st.inc.orig_obj(), dual);
    run_recorded_heuristic(
        Component::LocalMip,
        env.config.toggles.is_enabled(Component::LocalMip),
        ctx,
        &mut st.metrics,
        |iters| {
            let input = LocalMipInput {
                orig_problem: env.orig_problem,
                reduced: &st.reduced,
                map: &st.map,
                lp,
                init_x,
                cfg,
            };
            try_local_mip(&input, lp_solver, iters)
        },
        |sol| {
            let src = if init_x.is_none() {
                "root_pre_lp:local_mip"
            } else {
                "root:local_mip"
            };
            st.inc
                .try_accept_obj(env.orig_problem, sol, NodeId(0), src, env.budget, st.trace)
        },
    );
}

pub(super) fn run_pre_lp_packing_heur(env: &RootEnv<'_>, st: &mut RootState<'_, '_>) {
    let enabled = env.config.toggles.is_enabled(Component::PackingHeur);
    if !enabled
        || !env.config.enable_heuristics
        || !env.config.allows_submip()
        || st.inc.min_obj().is_some()
        || env.budget.is_time_exceeded()
    {
        return;
    }
    let cfg = PackingConfig::default();
    let sub_budget = env
        .budget
        .sub_budget_with_work(f64::INFINITY, cfg.max_work_units);
    let ctx = HeurRecordCtx::root(HeurPhase::PreLp, st.inc.orig_obj(), None);
    run_recorded_heuristic(
        Component::PackingHeur,
        enabled,
        ctx,
        &mut st.metrics,
        |_iters| try_packing_incumbent(env.orig_problem, &st.reduced, &st.map, sub_budget, cfg),
        |sol| {
            st.inc.try_accept_obj(
                env.orig_problem,
                sol,
                NodeId(0),
                "root_pre_lp:packing",
                env.budget,
                st.trace,
            )
        },
    );
}

pub(super) fn run_pre_lp_cdsearch(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lean_lp: &LpProblem,
    int_vars: &[usize],
) {
    if !env.config.enable_heuristics
        || !env.config.allows_submip()
        || st.inc.min_obj().is_some()
        || int_vars.is_empty()
        || lean_lp.num_rows == 0
        || env.budget.is_stopped()
    {
        return;
    }
    let work_cap = (lean_lp.row_vals.len().max(1) as u64)
        .saturating_mul(200)
        .clamp(20_000_000, 80_000_000);
    let sub_budget = env.budget.sub_budget_with_work(f64::INFINITY, work_cap);
    let init_conflicts = st.init_conflicts.clone();
    let ctx = HeurRecordCtx::root(HeurPhase::PreLp, st.inc.orig_obj(), None);
    run_recorded_heuristic(
        Component::FeasJump,
        env.config.toggles.is_enabled(Component::FeasJump),
        ctx,
        &mut st.metrics,
        |iters| {
            let input = CdSearchInput {
                orig_problem: env.orig_problem,
                reduced: &st.reduced,
                map: &st.map,
                lp: lean_lp,
                init_conflicts: &init_conflicts,
                budget: sub_budget,
                seed: env.config.seed.wrapping_add(1_301),
            };
            try_cdsearch(&input, iters)
        },
        |sol| {
            st.inc.try_accept_obj(
                env.orig_problem,
                sol,
                NodeId(0),
                "root_pre_lp:cdsearch",
                env.budget,
                st.trace,
            )
        },
    );
}

fn trivial_min_dual_bound(lp: &LpProblem) -> Option<f64> {
    let mut b = lp.min_obj_offset.is_finite().then_some(lp.min_obj_offset)?;
    for j in 0..lp.num_cols {
        let term = crate::lp::term_bound_down(lp.obj[j], lp.col_lb[j], lp.col_ub[j])?;
        b = crate::lp::add_directed(b, term, false);
        if !b.is_finite() {
            return None;
        }
    }
    Some(b)
}

pub(super) fn try_finish_pre_lp_trivial_optimal(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lp: &LpProblem,
) -> Option<Box<SearchOutput>> {
    let inc_min = st.inc.verified_min_obj()?;
    let inc_orig = st.inc.orig_obj()?;
    let triv_min = trivial_min_dual_bound(lp)?;
    let closed = if st.reduced_obj_lattice.is_some() {
        let rounded = round_min_dual_to_lattice(triv_min, st.reduced_obj_lattice);
        certified_lattice_optimal(inc_min, rounded, st.reduced_obj_lattice)
    } else {
        st.inc.bound_fathoms(triv_min)
    };
    if !closed {
        return None;
    }
    let dual_min = triv_min.min(inc_min);
    let dual_orig = lp.to_orig_obj(dual_min);
    st.root_min_dual = st.root_min_dual.max(dual_min);
    st.metrics.telemetry.root_lp_bound = Some(dual_orig);
    st.metrics.telemetry.search.root_bound_before_cuts = Some(dual_orig);
    st.metrics.telemetry.search.root_bound_after_cuts = Some(dual_orig);
    st.trace.seed_dual_bound(dual_min);
    st.trace.push(TraceEvent::RootBound {
        dual_bound: dual_orig,
        elapsed_s: env.budget.elapsed_secs(),
        work_units: crate::work::current(),
    });
    st.metrics.telemetry.search.pruned_tree_weight = 1.0;
    Some(Box::new(st.metrics.clone().finish(
        SolveStatus::Optimal,
        Some(inc_orig),
        Some(dual_orig),
        st.inc.clone_orig_sol(),
        1,
        st.trace.events(),
    )))
}

pub(super) fn run_pre_lp_local_mip(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lean_lp: &LpProblem,
    int_vars: &[usize],
) {
    let nnz = lean_lp.row_vals.len();
    if !env.config.enable_heuristics
        || !env.config.allows_submip()
        || st.inc.min_obj().is_some()
        || int_vars.is_empty()
        || lean_lp.num_rows == 0
        || nnz > LOCAL_MIP_MAX_NNZ
        || env.budget.is_stopped()
    {
        return;
    }
    let work_cap = (nnz as u64)
        .saturating_mul(200)
        .clamp(12_000_000, 200_000_000);
    let (max_effort, stall_effort) =
        pre_lp_local_mip_efforts(lean_lp.num_rows, int_vars.len(), nnz);
    let cfg = LocalMipConfig {
        max_effort: max_effort.max(32_000),
        stall_effort,
        budget: env.budget.sub_budget_with_work(f64::INFINITY, work_cap),
        seed: env.config.seed.wrapping_add(647),
        cutoff_min_obj: None,
    };
    dispatch_local_mip(env, st, lean_lp, None, None, cfg);
}

pub(super) fn run_root_local_mip_capped(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    min_gap: f64,
    work_cap: u64,
) {
    if work_cap == 0 {
        return;
    }
    let need = !st.root_bound_fathoms()
        && st
            .inc
            .min_obj()
            .is_none_or(|best_min| relative_gap(best_min, st.root_min_dual) > min_gap);
    let nnz = iter.lean_lp.row_vals.len();
    if !need
        || iter.int_vars.is_empty()
        || iter.lean_lp.num_rows == 0
        || nnz > LOCAL_MIP_MAX_NNZ
        || env.budget.is_stopped()
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        return;
    }
    let has_inc = st.inc.min_obj().is_some();
    let (max_effort, stall_effort) =
        post_lp_local_mip_efforts(iter.lean_lp.num_rows, iter.int_vars.len(), nnz, has_inc);
    let budget = env.budget.sub_budget_with_work(f64::INFINITY, work_cap);
    let cfg = LocalMipConfig {
        max_effort,
        stall_effort,
        budget,
        seed: env.config.seed.wrapping_add(823),
        cutoff_min_obj: st.inc.min_obj(),
    };
    let _work_guard = crate::work::WorkStopGuard::new(work_cap);
    dispatch_local_mip(
        env,
        st,
        &iter.lean_lp,
        Some(&iter.root_sol.primal),
        Some(&mut iter.lean_solver),
        cfg,
    );
}

const fn should_run_pre_lp_feas_jump(
    num_rows: usize,
    num_cols: usize,
    nnz: usize,
    num_int_vars: usize,
) -> bool {
    if num_int_vars == 0 {
        return false;
    }
    num_rows >= 4_000
        || (num_rows >= 1_500 && (nnz >= 15_000 || num_cols >= 8_000))
        || (num_rows >= 1_000 && nnz >= 40_000)
}

fn pre_lp_feas_jump_schedule(nnz: usize) -> [(u64, u64); 2] {
    let n = nnz as u64;
    [
        (701, n.saturating_mul(100).clamp(750_000, 10_000_000)),
        (1409, n.saturating_mul(250).clamp(1_500_000, 28_000_000)),
    ]
}

pub(super) fn run_pre_lp_feas_jump(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lean_lp: &LpProblem,
    int_vars: &[usize],
) {
    if !env.config.enable_heuristics
        || !env.config.allows_submip()
        || !env.config.toggles.is_enabled(Component::FeasJump)
        || st.inc.min_obj().is_some()
        || !should_run_pre_lp_feas_jump(
            lean_lp.num_rows,
            lean_lp.num_cols,
            lean_lp.row_vals.len(),
            int_vars.len(),
        )
    {
        return;
    }
    if env.budget.is_stopped() {
        return;
    }
    for (seed_offset, max_work_ops) in pre_lp_feas_jump_schedule(lean_lp.row_vals.len()) {
        if st.inc.min_obj().is_some() || env.budget.is_stopped() {
            break;
        }
        let pre_lp_budget = env.budget.sub_budget_with_work(f64::INFINITY, max_work_ops);
        let best_min_snap = st.inc.min_obj();
        let hctx = HeurRecordCtx::root(HeurPhase::PreLp, st.inc.orig_obj(), None);
        run_recorded_heuristic(
            Component::FeasJump,
            true,
            hctx,
            &mut st.metrics,
            |iters| {
                let input = FeasJumpInput::root(
                    env.orig_problem,
                    &st.reduced,
                    &st.map,
                    lean_lp,
                    None,
                    FeasJumpConfig {
                        max_work_ops,
                        budget: pre_lp_budget,
                        seed: env.config.seed.wrapping_add(seed_offset),
                        best_min_obj: best_min_snap,
                    },
                );
                try_feasibility_jump_with_bounds(&input, None, iters)
            },
            |sol| {
                st.inc.try_accept_obj(
                    env.orig_problem,
                    sol,
                    NodeId(0),
                    "root_pre_lp:feas_jump",
                    env.budget,
                    st.trace,
                )
            },
        );
    }
}

pub(super) fn run_root_submip<F>(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &RootIterData,
    comp: Component,
    opts: (u64, u64, SubMipBudgetMode),
    work_cap: u64,
    f: F,
) -> RecordedHeurOutcome
where
    F: FnOnce(&SubMipReq<'_>, &mut u64, &mut LpTelemetry) -> SubMipOutcome,
{
    let (max_nodes, seed, budget_mode) = opts;
    let src = format!("root:{}", comp.as_str());
    let mut sub_lp = LpTelemetry::default();
    let hctx = root_heur_ctx(HeurPhase::RootPostCut, st, iter);
    let primal_cutoff = (comp != Component::Rens)
        .then(|| st.inc.orig_obj())
        .flatten();
    let recorded = run_recorded_submip_heuristic_outcome(
        comp,
        env.config.toggles.is_enabled(comp),
        hctx,
        &mut st.metrics,
        |iters| {
            let budget = env.budget.sub_budget_with_work(f64::INFINITY, work_cap);
            let _work_guard = crate::work::WorkStopGuard::new(work_cap);
            let req = SubMipReq {
                orig_problem: env.orig_problem,
                reduced: &st.reduced,
                map: &st.map,
                cur_lb: &iter.lp.col_lb,
                cur_ub: &iter.lp.col_ub,
                lp_primal: &iter.root_sol.primal,
                lp_reduced_costs: Some(&iter.root_sol.reduced_costs),
                max_nodes,
                max_lp_iters: None,
                budget_mode,
                budget,
                seed,
                toggles: &env.config.toggles,
                root_lp_iters: iter.root_lp_iters,
                primal_cutoff,
            };
            f(&req, iters, &mut sub_lp)
        },
        |sol| accept_root(env, &mut st.inc, st.trace, sol, &src),
    );
    st.metrics.telemetry.lp.merge(&sub_lp);
    recorded
}

#[inline]
const fn root_rins_pass_max_nodes(had_improvement: bool) -> u64 {
    if had_improvement {
        ROOT_RINS_BASE_MAX_NODES + ROOT_RINS_IMPROVE_BONUS_NODES
    } else {
        ROOT_RINS_BASE_MAX_NODES
    }
}

pub(super) fn run_root_rins_submip_loop(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
    second_pass_min_gap: f64,
    work_cap: u64,
) {
    if !env.config.toggles.is_enabled(Component::RinsSubmip) || work_cap == 0 {
        return;
    }
    let adaptive = env.config.allows_submip()
        && env
            .config
            .toggles
            .is_enabled(Component::HeurAdaptiveFixRate);
    let (mut retries_used, mut had_improvement) = (0u8, false);
    let budget_mode = SubMipBudgetMode::Expanded;
    for pass in 0..ROOT_RINS_MAX_PASSES {
        let (Some(best_min), Some(inc_sol)) = (st.inc.min_obj(), st.inc.clone_orig_sol()) else {
            return;
        };
        if env.budget.is_stopped()
            || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
            || st.root_bound_fathoms()
            || (had_improvement && relative_gap(best_min, st.root_min_dual) <= second_pass_min_gap)
        {
            return;
        }
        let seed = env
            .config
            .seed
            .wrapping_add(401 + u64::from(restart_idx) * 43 + pass * 107);
        let target = adaptive.then(|| st.rins_fix_adapter.target()).flatten();
        let allow_wider = adaptive && st.rins_fix_adapter.can_unfix_below_natural();
        let diversify_streak = if adaptive {
            st.rins_fix_adapter.tight_stall_streak()
        } else {
            0
        };
        let allowance = iter.rins.remaining.min(work_cap);
        if allowance == 0 || env.budget.is_stopped() {
            return;
        }
        let before = crate::work::current();
        let max_nodes = root_rins_pass_max_nodes(had_improvement);
        let res = run_root_submip(
            env,
            st,
            iter,
            Component::RinsSubmip,
            (max_nodes, seed, budget_mode),
            allowance,
            |req, iters, sub_lp| {
                try_rins_submip_with_target(
                    req,
                    &inc_sol,
                    target,
                    allow_wider,
                    diversify_streak,
                    iters,
                    sub_lp,
                )
            },
        );
        iter.rins
            .charge(crate::work::current().saturating_sub(before));
        if adaptive {
            st.rins_fix_adapter
                .record_outcome(res.outcome, res.fixing_rate_pct);
        }
        if res.improved {
            had_improvement = true;
        } else if adaptive
            && retries_used < 1
            && FixRateAdapter::should_immediate_retry(res.outcome)
        {
            retries_used += 1;
        } else {
            break;
        }
    }
}

pub(super) fn run_root_1opt_polish(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
    inc_changed: bool,
    work_cap: u64,
) {
    let (true, Some(inc_sol)) = (iter.has_continuous, st.inc.clone_orig_sol()) else {
        return;
    };
    if work_cap == 0 {
        return;
    }
    let polish_calls = st
        .metrics
        .telemetry
        .heuristics
        .get(Component::Polish1Opt.as_str())
        .map_or(0, |h| h.calls);
    if !(restart_idx == 0 || polish_calls == 0 || inc_changed)
        || env.budget.is_stopped()
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
        || st.root_bound_fathoms()
    {
        return;
    }
    let hctx = root_heur_ctx(HeurPhase::RootPostCut, st, iter);
    run_recorded_heuristic(
        Component::Polish1Opt,
        env.config.toggles.is_enabled(Component::Polish1Opt),
        hctx,
        &mut st.metrics,
        |iters| {
            let budget = env.budget.sub_budget_with_work(f64::INFINITY, work_cap);
            let _work_guard = crate::work::WorkStopGuard::new(work_cap);
            let pctx = PolishCtx {
                orig_problem: env.orig_problem,
                reduced: &st.reduced,
                map: &st.map,
                lean_lp: &iter.lean_lp,
                inc_orig_sol: &inc_sol,
                budget,
                seed: env
                    .config
                    .seed
                    .wrapping_add(177 + u64::from(restart_idx) * 37),
            };
            polish_binary_incumbent(&pctx, &mut iter.lean_solver, iters)
        },
        |sol| accept_root(env, &mut st.inc, st.trace, sol, "root:polish_1opt"),
    );
}

pub(super) fn run_root_2opt_swap_polish(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_phase: (u32, HeurPhase),
    max_lp_repairs: u32,
    work_cap: u64,
) {
    let (restart_idx, phase) = restart_phase;
    if work_cap == 0 {
        return;
    }
    let Some(inc_sol) = st.inc.clone_orig_sol() else {
        return;
    };
    if env.budget.is_stopped() || env.budget.lp_iters_exceeded(st.metrics.lp_iters) {
        return;
    }
    let seed = env
        .config
        .seed
        .wrapping_add(313 + u64::from(restart_idx) * 41);
    let hctx = root_heur_ctx(phase, st, iter);
    run_recorded_heuristic(
        Component::Polish2Opt,
        env.config.toggles.is_enabled(Component::Polish2Opt),
        hctx,
        &mut st.metrics,
        |iters| {
            let budget = env.budget.sub_budget_with_work(f64::INFINITY, work_cap);
            let _work_guard = crate::work::WorkStopGuard::new(work_cap);
            let sctx = SwapPolishCtx {
                orig_problem: env.orig_problem,
                reduced: &st.reduced,
                map: &st.map,
                lp: &iter.lean_lp,
                cur_lb: &iter.lean_lp.col_lb,
                cur_ub: &iter.lean_lp.col_ub,
                inc_orig_sol: &inc_sol,
                budget,
                seed,
            };
            if iter.has_continuous {
                let mut rep = SwapLpRepair {
                    solver: &mut iter.lean_solver,
                    basis: None,
                    reduced_costs: None,
                    max_repair_calls: max_lp_repairs,
                    repair_iter_cap: 180,
                };
                polish_binary_2opt(&sctx, Some(&mut rep), iters)
            } else {
                polish_binary_2opt(&sctx, None, iters)
            }
        },
        |sol| accept_root(env, &mut st.inc, st.trace, sol, "root:polish_2opt"),
    );
}

const INTER_ROUND_WORK_FLOOR: u64 = 60_000;
const INTER_ROUND_WORK_CEIL: u64 = 2_000_000;
const INTER_ROUND_WORK_DIVISOR: u64 = 6;
const INTER_ROUND_DIVE_STEPS: usize = 120;

#[must_use]
pub(super) const fn inter_round_work_cap(cut_work_so_far: u64) -> u64 {
    let scaled = cut_work_so_far / INTER_ROUND_WORK_DIVISOR;
    if scaled < INTER_ROUND_WORK_FLOOR {
        INTER_ROUND_WORK_FLOOR
    } else if scaled > INTER_ROUND_WORK_CEIL {
        INTER_ROUND_WORK_CEIL
    } else {
        scaled
    }
}

#[must_use]
pub(super) const fn should_run_inter_round(
    round: usize,
    heur_work_spent: u64,
    cut_work_so_far: u64,
) -> bool {
    let milestone = round == 0 || round == 1 || (round >= 3 && (round - 3).is_multiple_of(4));
    milestone && heur_work_spent < inter_round_work_cap(cut_work_so_far)
}

pub(super) struct InterRoundHeurParams<'a> {
    pub(super) env: &'a RootEnv<'a>,
    pub(super) reduced: &'a MipProblem,
    pub(super) map: &'a PresolveMap,
    pub(super) lean_lp: &'a LpProblem,
    pub(super) lean_solver: &'a mut DualSimplexSolver,
    pub(super) lean_basis: Basis,
    pub(super) down_locks: &'a [u32],
    pub(super) up_locks: &'a [u32],
    pub(super) has_continuous: bool,
    pub(super) inc: &'a mut IncumbentTracker,
    pub(super) heuristics_s: &'a mut f64,
    pub(super) restart_idx: u32,
}

#[derive(Clone, Copy)]
struct RoundHeurRun<'a> {
    comp: Component,
    source: &'a str,
    seed: u64,
    work_cap: u64,
}

pub(super) struct InterRoundHeurView<'a> {
    params: InterRoundHeurParams<'a>,
    heur_work_spent: u64,
}

impl<'a> InterRoundHeurView<'a> {
    pub(super) const fn new(params: InterRoundHeurParams<'a>) -> Self {
        Self {
            params,
            heur_work_spent: 0,
        }
    }

    pub(super) fn run_round(&mut self, req: &mut RoundHeurRequest<'_, '_>) -> RoundHeurFeedback {
        if !self.params.env.config.enable_heuristics
            || !self
                .params
                .env
                .config
                .toggles
                .is_enabled(Component::InterRoundHeur)
        {
            return RoundHeurFeedback {
                primal_bound: self.params.inc.primal_bound(),
                gap_closed: false,
            };
        }
        if self.params.inc.bound_fathoms(req.cur_min_dual) {
            return RoundHeurFeedback {
                primal_bound: self.params.inc.primal_bound(),
                gap_closed: true,
            };
        }
        if self.params.env.budget.is_time_exceeded()
            || self.params.env.budget.lp_iters_exceeded(*req.lp_iters)
            || !should_run_inter_round(req.round, self.heur_work_spent, req.cut_work_so_far)
        {
            return RoundHeurFeedback {
                primal_bound: self.params.inc.primal_bound(),
                gap_closed: false,
            };
        }

        let total_cap = inter_round_work_cap(req.cut_work_so_far);
        let rem_work = total_cap.saturating_sub(self.heur_work_spent);
        let round_cap = (rem_work / 2).max(20_000).min(rem_work);
        let w0 = crate::work::current();
        let seed_base =
            self.params.env.config.seed.wrapping_add(
                u64::from(self.params.restart_idx) * 97 + (req.round as u64) * 31 + 503,
            );

        let has_cont = self.params.has_continuous;
        let round_work = (round_cap / 2).max(10_000).min(round_cap);
        self.run_one(
            req,
            RoundHeurRun {
                comp: Component::Rounding,
                source: "root_cut_round:rounding",
                seed: seed_base,
                work_cap: round_work,
            },
            |ctx, solver, iters| try_rounding_heuristic(ctx, solver, has_cont, false, iters),
        );

        let spent_now = crate::work::current().saturating_sub(w0);
        let gap_now = self.params.inc.bound_fathoms(req.cur_min_dual);
        if !gap_now
            && spent_now < round_cap
            && !self.params.env.budget.is_time_exceeded()
            && !self.params.env.budget.lp_iters_exceeded(*req.lp_iters)
        {
            self.run_dive_or_rins(req, seed_base, round_cap.saturating_sub(spent_now));
        }

        self.heur_work_spent = self
            .heur_work_spent
            .saturating_add(crate::work::current().saturating_sub(w0));

        let closed = self.params.inc.bound_fathoms(req.cur_min_dual);
        RoundHeurFeedback {
            primal_bound: self.params.inc.primal_bound(),
            gap_closed: closed,
        }
    }

    fn run_dive_or_rins(
        &mut self,
        req: &mut RoundHeurRequest<'_, '_>,
        seed_base: u64,
        dive_work: u64,
    ) {
        if let Some(orig_inc) = self.params.inc.clone_orig_sol() {
            if req.round == 1 || (req.round >= 7 && (req.round - 7).is_multiple_of(8)) {
                self.run_one(
                    req,
                    RoundHeurRun {
                        comp: Component::RinsDive,
                        source: "root_cut_round:rins_dive",
                        seed: seed_base.wrapping_add(13),
                        work_cap: dive_work,
                    },
                    |ctx, solver, iters| try_rins_dive(ctx, solver, &orig_inc, iters),
                );
            }
        } else if req.round == 0 || (req.round >= 3 && (req.round - 3).is_multiple_of(4)) {
            self.run_one(
                req,
                RoundHeurRun {
                    comp: Component::Diving,
                    source: "root_cut_round:diving",
                    seed: seed_base.wrapping_add(29),
                    work_cap: dive_work,
                },
                |ctx, solver, iters| {
                    try_diving_heuristic(
                        ctx,
                        solver,
                        DiveMode::CoeffLock,
                        INTER_ROUND_DIVE_STEPS,
                        iters,
                    )
                },
            );
        }
    }

    fn run_one<F>(&mut self, req: &mut RoundHeurRequest<'_, '_>, run: RoundHeurRun<'_>, f: F)
    where
        F: FnOnce(&HeurCtx<'_>, &mut DualSimplexSolver, &mut u64) -> Option<(f64, Vec<f64>)>,
    {
        if !self.params.env.config.toggles.is_enabled(run.comp)
            || self.params.env.budget.lp_iters_exceeded(*req.lp_iters)
        {
            return;
        }
        let t0 = Timer::start();
        let work_before = crate::work::current();
        let lp_before = *req.lp_iters;
        let mark = ProfileMark::start();
        let primal_before = self.params.inc.orig_obj();
        let best_min_snap = self.params.inc.min_obj();
        let dual_bound = req
            .cur_min_dual
            .is_finite()
            .then(|| self.params.lean_lp.to_orig_obj(req.cur_min_dual));
        let rem_lp_iters = self
            .params
            .env
            .budget
            .global_remaining_lp_iters(*req.lp_iters);
        let budget = self
            .params
            .env
            .budget
            .sub_budget_with_work(f64::INFINITY, run.work_cap);
        let ctx = HeurCtx {
            orig_problem: self.params.env.orig_problem,
            reduced: self.params.reduced,
            map: self.params.map,
            lp: self.params.lean_lp,
            cur_lb: &self.params.lean_lp.col_lb,
            cur_ub: &self.params.lean_lp.col_ub,
            lp_primal: req.primal,
            basis: &self.params.lean_basis,
            down_locks: self.params.down_locks,
            up_locks: self.params.up_locks,
            budget,
            seed: run.seed,
            best_min_obj: best_min_snap,
            max_repair_iters: rem_lp_iters.min(400),
        };
        let res = f(&ctx, self.params.lean_solver, req.lp_iters);
        let dt = t0.elapsed_s();
        let work_used = crate::work::current().saturating_sub(work_before);
        let lp_iters_used = (*req.lp_iters).saturating_sub(lp_before);
        *self.params.heuristics_s += dt;
        req.telemetry
            .lp
            .merge(&self.params.lean_solver.take_telemetry());
        req.profiler.record(ProfileComponent::Heuristics, mark);
        let found = res.is_some();
        let improved = if let Some((_, sol)) = res {
            self.params.inc.try_accept_opt_trace(
                self.params.env.orig_problem,
                sol,
                NodeId(0),
                run.source,
                self.params.env.budget,
                req.trace.as_deref_mut(),
            )
        } else {
            false
        };
        let outcome = if improved {
            HeurOutcome::Improved
        } else if found {
            HeurOutcome::FeasibleNoImprove
        } else {
            HeurOutcome::NoSolution
        };
        let rec = HeurCallRecord {
            termination: None,
            phase: HeurPhase::RootInterRound,
            component: run.comp.as_str().to_string(),
            work_before,
            work_used,
            lp_iters_used,
            fixing_rate_pct: None,
            compact_vars: 0,
            compact_nnz: 0,
            outcome,
            primal_before,
            primal_after: if improved {
                self.params.inc.orig_obj()
            } else {
                primal_before
            },
            dual_bound,
            pruned_tree_weight: 0.0,
        };
        req.telemetry.record_heur_call(rec, found, dt);
    }
}

fn build_root_cut_cfg(
    cut_cfg: &CutConfig,
    lp: &crate::lp::LpProblem,
    root_lp_work: u64,
    is_secondary_pass: bool,
    cut_budget_frac: Option<f64>,
) -> CutConfig {
    let mut call_cfg = cut_cfg.clone();
    let orig_num_rows = lp
        .orig_row_map
        .iter()
        .position(Option::is_none)
        .unwrap_or(lp.num_rows);
    let orig_nnz = lp
        .row_starts
        .get(orig_num_rows)
        .copied()
        .unwrap_or(lp.row_vals.len());
    let base_work = call_cfg
        .work_budget
        .unwrap_or_else(|| root_cut_work_budget(root_lp_work, orig_nnz));
    let frac = cut_budget_frac.unwrap_or(if is_secondary_pass {
        call_cfg.restart_budget_frac
    } else {
        1.0
    });
    call_cfg.work_budget = Some(((base_work as f64) * frac).round().max(1.0) as u64);
    call_cfg
}

pub(super) fn run_root_cuts_direct(
    cut_cfg: &CutConfig,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    cut_debug_sol: Option<&crate::paranoia::DebugSolution>,
    opts: (bool, Option<f64>, bool),
    final_lp: &mut Option<crate::lp::ReusableLp>,
    round_heur: Option<crate::cuts::RoundHeurHook<'_>>,
) -> usize {
    let (is_secondary_pass, cut_budget_frac, use_cutoff_scope) = opts;
    let call_cfg = build_root_cut_cfg(
        cut_cfg,
        &iter.lp,
        iter.root_lp_work,
        is_secondary_pass,
        cut_budget_frac,
    );
    let env = CutEnv {
        reduced: &st.reduced,
        map: &st.map,
        debug_sol: cut_debug_sol,
        cut_cfg: &call_cfg,
    };
    let mut pctx = CutLoopProfileCtx {
        lp_iters: &mut st.metrics.lp_iters,
        telemetry: &mut st.metrics.telemetry,
        profiler: &mut st.metrics.profiler,
        best_root_cut_obj: &mut st.best_root_cut_obj,
        trace: Some(&mut *st.trace),
        primal_orig: st.inc.orig_obj(),
        final_lp: Some(final_lp),
        dual_archive: Some(&mut st.dual_archive),
        model_generation: st.model_generation,
        cur_primal_bound: st.inc.primal_bound(),
        min_obj_offset: st.inc.min_obj_offset(),
        use_cutoff_scope,
        round_heur,
    };
    run_root_cut_loop_profiled(
        &env,
        &mut iter.lp,
        &mut iter.root_sol.basis,
        &mut st.cut_cache,
        &iter.root_sol.primal,
        &mut pctx,
    )
}

pub(super) fn invoke_root_cuts_with_inter_heur(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
    cut_cfg: &CutConfig,
    final_lp: &mut Option<crate::lp::ReusableLp>,
) -> usize {
    let use_cutoff_scope = restart_idx > 0 || st.root_rc_fixed_any;
    let cut_debug_sol = st
        .debug_sol
        .as_ref()
        .filter(|dbg| {
            !use_cutoff_scope
                || st
                    .inc
                    .debug_sol_is_strictly_better(dbg.min_obj(env.orig_problem))
        })
        .cloned();
    let primal_orig = st.inc.orig_obj();
    let cur_primal_bound = st.inc.primal_bound();
    let min_obj_offset = st.inc.min_obj_offset();
    let budget_frac = match restart_idx {
        0 => None,
        1 => Some(0.75),
        _ => Some(0.50),
    };
    let call_cfg = build_root_cut_cfg(
        cut_cfg,
        &iter.lp,
        iter.root_lp_work,
        restart_idx > 0,
        budget_frac,
    );
    let use_inter_heur =
        env.config.enable_heuristics && env.config.toggles.is_enabled(Component::InterRoundHeur);
    let mut inter_heur = use_inter_heur.then(|| {
        InterRoundHeurView::new(InterRoundHeurParams {
            env,
            reduced: &st.reduced,
            map: &st.map,
            lean_lp: &iter.lean_lp,
            lean_solver: &mut iter.lean_solver,
            lean_basis: iter.root_sol.basis.clone(),
            down_locks: &iter.down_locks,
            up_locks: &iter.up_locks,
            has_continuous: iter.has_continuous,
            inc: &mut st.inc,
            heuristics_s: &mut st.metrics.heuristics_s,
            restart_idx,
        })
    });
    let mut round_heur_cb = |req: &mut crate::cuts::RoundHeurRequest<'_, '_>| {
        inter_heur
            .as_mut()
            .map_or_else(Default::default, |v| v.run_round(req))
    };
    let round_heur: Option<crate::cuts::RoundHeurHook<'_>> =
        use_inter_heur.then_some(&mut round_heur_cb);
    let cut_env = CutEnv {
        reduced: &st.reduced,
        map: &st.map,
        debug_sol: cut_debug_sol.as_ref(),
        cut_cfg: &call_cfg,
    };
    let mut pctx = CutLoopProfileCtx {
        lp_iters: &mut st.metrics.lp_iters,
        telemetry: &mut st.metrics.telemetry,
        profiler: &mut st.metrics.profiler,
        best_root_cut_obj: &mut st.best_root_cut_obj,
        trace: Some(&mut *st.trace),
        primal_orig,
        final_lp: Some(final_lp),
        dual_archive: Some(&mut st.dual_archive),
        model_generation: st.model_generation,
        cur_primal_bound,
        min_obj_offset,
        use_cutoff_scope,
        round_heur,
    };
    run_root_cut_loop_profiled(
        &cut_env,
        &mut iter.lp,
        &mut iter.root_sol.basis,
        &mut st.cut_cache,
        &iter.root_sol.primal,
        &mut pctx,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pre_lp_gate_skips_pure_lps_and_small_fast_models() {
        assert!(!should_run_pre_lp_feas_jump(50_000, 50_000, 300_000, 0));
        assert!(!should_run_pre_lp_feas_jump(233, 2_013, 2_745, 2_013));
        assert!(!should_run_pre_lp_feas_jump(811, 1_276, 3_106, 170));
        assert!(!should_run_pre_lp_feas_jump(326, 6_080, 30_975, 6_080));
        assert!(!should_run_pre_lp_feas_jump(32, 4_484, 44_211, 4_484));
        assert!(!should_run_pre_lp_feas_jump(1_388, 2_376, 4_752, 2_376));
        assert!(!should_run_pre_lp_feas_jump(1_153, 1_704, 3_408, 1_704));
    }

    #[test]
    fn pre_lp_gate_triggers_on_medium_dense_and_large_milps() {
        assert!(should_run_pre_lp_feas_jump(1_820, 4_150, 18_200, 4_150));
        assert!(should_run_pre_lp_feas_jump(2_421, 72_732, 215_720, 72_732));
        assert!(should_run_pre_lp_feas_jump(3_132, 10_210, 175_784, 10_210));
        assert!(should_run_pre_lp_feas_jump(5_828, 4_618, 28_049, 4_618));
        assert!(should_run_pre_lp_feas_jump(43_305, 47_426, 262_251, 47_426));
        assert!(should_run_pre_lp_feas_jump(
            99_583, 128_968, 495_882, 128_968
        ));
        assert!(should_run_pre_lp_feas_jump(1_000, 2_000, 40_000, 500));
        assert!(!should_run_pre_lp_feas_jump(999, 2_000, 40_000, 500));
    }

    #[test]
    fn pre_lp_schedule_is_deterministic_bounded_and_escalating() {
        let small = pre_lp_feas_jump_schedule(1_000);
        assert_eq!(small, [(701, 750_000), (1409, 1_500_000)]);

        let mid = pre_lp_feas_jump_schedule(20_000);
        assert_eq!(mid, [(701, 2_000_000), (1409, 5_000_000)]);

        let huge = pre_lp_feas_jump_schedule(500_000);
        assert_eq!(huge, [(701, 10_000_000), (1409, 28_000_000)]);
        assert!(huge[0].1 < huge[1].1);
        assert_ne!(huge[0].0, huge[1].0);
    }

    #[test]
    fn inter_round_schedule_enforces_deterministic_work_cap_and_milestones() {
        assert_eq!(inter_round_work_cap(0), INTER_ROUND_WORK_FLOOR);
        assert_eq!(inter_round_work_cap(600_000), 100_000);
        assert_eq!(inter_round_work_cap(100_000_000), INTER_ROUND_WORK_CEIL);

        assert!(should_run_inter_round(0, 0, 100_000));
        assert!(should_run_inter_round(1, 0, 100_000));
        assert!(!should_run_inter_round(2, 0, 100_000));
        assert!(should_run_inter_round(3, 0, 100_000));
        assert!(!should_run_inter_round(4, 0, 100_000));
        assert!(should_run_inter_round(7, 0, 100_000));
        assert!(!should_run_inter_round(0, INTER_ROUND_WORK_FLOOR, 100_000));
    }
}
