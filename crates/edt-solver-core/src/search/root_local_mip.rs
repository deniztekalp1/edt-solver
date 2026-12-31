use crate::index::NodeId;
use crate::lp::{DualSimplexSolver, LpProblem};
use crate::search::cdsearch::{CdSearchInput, try_cdsearch};
use crate::search::feas_jump::{FeasJumpConfig, try_feasibility_jump};
use crate::search::heuristics::{PolishCtx, polish_binary_incumbent};
use crate::search::local_mip::{
    LocalMipConfig, LocalMipInput, post_lp_local_mip_efforts, pre_lp_local_mip_efforts,
    try_local_mip,
};
use crate::search::packing_heur::{PackingConfig, try_packing_incumbent};
use crate::search::polish::{SwapLpRepair, SwapPolishCtx, polish_binary_2opt};
use crate::search::root::{RootEnv, RootIterData, RootState};
use crate::search::root_heuristics::{accept_root, heur_time_scale, root_heur_ctx};
use crate::search::submip::{
    SubMipBudgetMode, SubMipOutcome, SubMipReq, relative_gap, try_rins_submip_with_target,
};
use crate::search::submip_fix_adapt::FixRateAdapter;
use crate::search::telemetry::{
    HeurRecordCtx, RecordedHeurOutcome, run_recorded_heuristic,
    run_recorded_submip_heuristic_outcome,
};
use crate::search::types::{SearchOutput, certified_lattice_optimal, round_min_dual_to_lattice};
use crate::stats::{HeurPhase, LpTelemetry, SolveStatus, TraceEvent};
use crate::toggles::Component;

const LOCAL_MIP_MAX_NNZ: usize = 2_000_000;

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
        || !env.config.allow_submip
        || st.inc.min_obj().is_some()
        || env.budget.is_time_exceeded()
    {
        return;
    }
    let cfg = PackingConfig::default();
    let sub_budget = env
        .budget
        .sub_budget_with_work(env.budget.remaining_secs(), cfg.max_work_units);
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
    let rem = env.budget.remaining_secs();
    if !env.config.enable_heuristics
        || !env.config.allow_submip
        || st.inc.min_obj().is_some()
        || int_vars.is_empty()
        || lean_lp.num_rows == 0
        || rem <= 0.25
    {
        return;
    }
    let work_cap = (lean_lp.row_vals.len().max(1) as u64)
        .saturating_mul(200)
        .clamp(20_000_000, 80_000_000);
    let sub_budget = env.budget.sub_budget_with_work(rem, work_cap);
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
    let (nnz, rem) = (lean_lp.row_vals.len(), env.budget.remaining_secs());
    if !env.config.enable_heuristics
        || !env.config.allow_submip
        || st.inc.min_obj().is_some()
        || int_vars.is_empty()
        || lean_lp.num_rows == 0
        || nnz > LOCAL_MIP_MAX_NNZ
        || rem <= 0.25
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
        budget: env.budget.sub_budget_with_work(rem, work_cap),
        seed: env.config.seed.wrapping_add(647),
        cutoff_min_obj: None,
    };
    dispatch_local_mip(env, st, lean_lp, None, None, cfg);
}

pub(super) fn run_root_local_mip_capped(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    scale: f64,
    min_gap: f64,
    work_cap: Option<u64>,
) {
    if work_cap == Some(0) {
        return;
    }
    let need = !st.root_bound_fathoms()
        && st
            .inc
            .min_obj()
            .is_none_or(|best_min| relative_gap(best_min, st.root_min_dual) > min_gap);
    let (nnz, rem) = (iter.lean_lp.row_vals.len(), env.budget.remaining_secs());
    if !need
        || iter.int_vars.is_empty()
        || iter.lean_lp.num_rows == 0
        || nnz > LOCAL_MIP_MAX_NNZ
        || rem <= 0.20
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        return;
    }
    let has_inc = st.inc.min_obj().is_some();
    let cap_s = if has_inc {
        (rem * 0.04).min(0.15 * scale)
    } else {
        (rem * 0.14).min(1.0 * scale)
    };
    let (max_effort, stall_effort) =
        post_lp_local_mip_efforts(iter.lean_lp.num_rows, iter.int_vars.len(), nnz, has_inc);
    let budget = match work_cap {
        Some(w) => env.budget.sub_budget_with_work(cap_s, w),
        None => env.budget.sub_budget(cap_s),
    };
    let cfg = LocalMipConfig {
        max_effort,
        stall_effort,
        budget,
        seed: env.config.seed.wrapping_add(823),
        cutoff_min_obj: st.inc.min_obj(),
    };
    let _work_guard = work_cap.map(crate::work::WorkStopGuard::new);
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
        || !env.config.allow_submip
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
    let rem = env.budget.remaining_secs();
    if rem <= 0.5 {
        return;
    }
    let cap_s = (rem * 0.06).min(0.30);
    let pre_lp_budget = env.budget.sub_budget(cap_s);
    for (seed_offset, max_work_ops) in pre_lp_feas_jump_schedule(lean_lp.row_vals.len()) {
        if st.inc.min_obj().is_some() || pre_lp_budget.is_time_exceeded() {
            break;
        }
        let best_min_snap = st.inc.min_obj();
        let hctx = HeurRecordCtx::root(HeurPhase::PreLp, st.inc.orig_obj(), None);
        run_recorded_heuristic(
            Component::FeasJump,
            true,
            hctx,
            &mut st.metrics,
            |iters| {
                try_feasibility_jump(
                    env.orig_problem,
                    &st.reduced,
                    &st.map,
                    lean_lp,
                    None,
                    None,
                    FeasJumpConfig {
                        max_work_ops,
                        budget: pre_lp_budget,
                        seed: env.config.seed.wrapping_add(seed_offset),
                        best_min_obj: best_min_snap,
                    },
                    iters,
                )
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
    opts: (u64, f64, u64, SubMipBudgetMode),
    work_cap: Option<u64>,
    f: F,
) -> RecordedHeurOutcome
where
    F: FnOnce(&SubMipReq<'_>, &mut u64, &mut LpTelemetry) -> SubMipOutcome,
{
    let (max_nodes, cap_s, seed, budget_mode) = opts;
    let src = format!("root:{}", comp.as_str());
    let mut sub_lp = LpTelemetry::default();
    let hctx = root_heur_ctx(HeurPhase::RootPostCut, st, iter);
    let recorded = run_recorded_submip_heuristic_outcome(
        comp,
        env.config.toggles.is_enabled(comp),
        hctx,
        &mut st.metrics,
        |iters| {
            let budget = match work_cap {
                Some(w) => env.budget.sub_budget_with_work(cap_s, w),
                None => env.budget.sub_budget(cap_s),
            };
            let _work_guard = work_cap.map(crate::work::WorkStopGuard::new);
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
            };
            f(&req, iters, &mut sub_lp)
        },
        |sol| accept_root(env, &mut st.inc, st.trace, sol, &src),
    );
    st.metrics.telemetry.lp.merge(&sub_lp);
    recorded
}

pub(super) fn run_root_rins_submip_loop(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
    second_pass_min_gap: f64,
    work_cap: Option<u64>,
) {
    if !env.config.toggles.is_enabled(Component::RinsSubmip) || work_cap == Some(0) {
        return;
    }
    let adaptive = env.config.allow_submip
        && env
            .config
            .toggles
            .is_enabled(Component::HeurAdaptiveFixRate);
    let scale = heur_time_scale(env);
    let extra = (scale - 1.0).max(0.0);
    let (mut retries_used, mut had_improvement) = (0u8, false);
    let max_passes = 3 + (extra.floor() as u64).min(2);
    let budget_mode = if scale > 1.5 {
        SubMipBudgetMode::Expanded
    } else {
        SubMipBudgetMode::Standard
    };
    for pass in 0..max_passes {
        let (Some(best_min), Some(inc_sol)) = (st.inc.min_obj(), st.inc.clone_orig_sol()) else {
            return;
        };
        let rem_total = env.budget.remaining_secs();
        if rem_total <= 0.2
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
        let allowance = iter.rins.remaining.min(work_cap.unwrap_or(u64::MAX));
        if allowance == 0 || env.budget.is_stopped() {
            return;
        }
        let before = crate::work::current();
        let imp_bonus = if had_improvement {
            (extra.min(1.0) * 50.0).round() as u64
        } else {
            0
        };
        let max_nodes = 80 + (extra * 15.0).round() as u64 + imp_bonus;
        let cap_s = (rem_total * (0.10 + 0.01 * extra.min(2.0))).min(0.30 + 0.65 * extra);
        let res = run_root_submip(
            env,
            st,
            iter,
            Component::RinsSubmip,
            (max_nodes, cap_s, seed, budget_mode),
            Some(allowance),
            |req, iters, sub_lp| {
                try_rins_submip_with_target(req, &inc_sol, target, allow_wider, iters, sub_lp)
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
    work_cap: Option<u64>,
) {
    let (true, Some(inc_sol)) = (iter.has_continuous, st.inc.clone_orig_sol()) else {
        return;
    };
    if work_cap == Some(0) {
        return;
    }
    let polish_calls = st
        .metrics
        .telemetry
        .heuristics
        .get(Component::Polish1Opt.as_str())
        .map_or(0, |h| h.calls);
    let rem_total = env.budget.remaining_secs();
    if !(restart_idx == 0 || polish_calls == 0 || inc_changed)
        || rem_total <= 0.15
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
        || st.root_bound_fathoms()
    {
        return;
    }
    let scale = heur_time_scale(env);
    let hctx = root_heur_ctx(HeurPhase::RootPostCut, st, iter);
    run_recorded_heuristic(
        Component::Polish1Opt,
        env.config.toggles.is_enabled(Component::Polish1Opt),
        hctx,
        &mut st.metrics,
        |iters| {
            let cap_s = (rem_total * 0.14).min(0.55 * scale);
            let budget = match work_cap {
                Some(w) => env.budget.sub_budget_with_work(cap_s, w),
                None => env.budget.sub_budget(cap_s),
            };
            let _work_guard = work_cap.map(crate::work::WorkStopGuard::new);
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
    cap_s: f64,
    max_lp_repairs: u32,
    work_cap: Option<u64>,
) {
    let (restart_idx, phase) = restart_phase;
    if work_cap == Some(0) {
        return;
    }
    let Some(inc_sol) = st.inc.clone_orig_sol() else {
        return;
    };
    let rem_total = env.budget.remaining_secs();
    if rem_total <= 0.08 || env.budget.lp_iters_exceeded(st.metrics.lp_iters) {
        return;
    }
    let slice_s = (rem_total * 0.10).min(cap_s);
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
            let budget = match work_cap {
                Some(w) => env.budget.sub_budget_with_work(slice_s, w),
                None => env.budget.sub_budget(slice_s),
            };
            let _work_guard = work_cap.map(crate::work::WorkStopGuard::new);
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
}
