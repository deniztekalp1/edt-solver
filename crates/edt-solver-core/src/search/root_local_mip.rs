use crate::index::NodeId;
use crate::lp::{DualSimplexSolver, LpProblem};
use crate::search::cdsearch::{CdSearchInput, try_cdsearch};
use crate::search::local_mip::{
    LocalMipConfig, LocalMipInput, post_lp_local_mip_efforts, pre_lp_local_mip_efforts,
    try_local_mip,
};
use crate::search::packing_heur::{PackingConfig, try_packing_incumbent};
use crate::search::root::{RootEnv, RootIterData, RootState};
use crate::search::submip::relative_gap;
use crate::search::telemetry::run_timed_heuristic;
use crate::search::types::{SearchOutput, gap_closed};
use crate::stats::{SolveStatus, TraceEvent};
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
    run_timed_heuristic(
        Component::LocalMip,
        env.config.toggles.is_enabled(Component::LocalMip),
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
                .try_accept(env.orig_problem, sol, NodeId(0), src, env.budget, st.trace)
        },
    );
}

pub(super) fn run_pre_lp_packing_heur(env: &RootEnv<'_>, st: &mut RootState<'_, '_>) {
    let enabled = env.config.toggles.is_enabled(Component::PackingHeur);
    if !enabled
        || !env.config.enable_heuristics
        || !env.config.allow_submip
        || st.inc.min_obj.is_some()
        || env.budget.is_time_exceeded()
    {
        return;
    }
    let cfg = PackingConfig::default();
    let sub_budget = env
        .budget
        .sub_budget_with_work(env.budget.remaining_secs(), cfg.max_work_units);
    run_timed_heuristic(
        Component::PackingHeur,
        enabled,
        &mut st.metrics,
        |_iters| try_packing_incumbent(env.orig_problem, &st.reduced, &st.map, sub_budget, cfg),
        |sol| {
            st.inc.try_accept(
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
        || st.inc.min_obj.is_some()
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
    run_timed_heuristic(
        Component::FeasJump,
        env.config.toggles.is_enabled(Component::FeasJump),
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
            st.inc.try_accept(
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
    let inc_min = st.inc.min_obj?;
    let inc_orig = st.inc.orig_obj?;
    let triv_min = trivial_min_dual_bound(lp)?;
    if !gap_closed(inc_min, triv_min) {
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
    });
    Some(Box::new(st.metrics.clone().finish(
        SolveStatus::Optimal,
        Some(inc_orig),
        Some(dual_orig),
        st.inc.orig_sol.clone(),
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
        || st.inc.min_obj.is_some()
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

pub(super) fn run_root_local_mip(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    scale: f64,
) {
    let need = st.inc.min_obj.is_none_or(|best_min| {
        !gap_closed(best_min, st.root_min_dual) && relative_gap(best_min, st.root_min_dual) > 0.05
    });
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
    let has_inc = st.inc.min_obj.is_some();
    let cap_s = if has_inc {
        (rem * 0.04).min(0.15 * scale)
    } else {
        (rem * 0.14).min(1.0 * scale)
    };
    let (max_effort, stall_effort) =
        post_lp_local_mip_efforts(iter.lean_lp.num_rows, iter.int_vars.len(), nnz, has_inc);
    let cfg = LocalMipConfig {
        max_effort,
        stall_effort,
        budget: env.budget.sub_budget(cap_s),
        seed: env.config.seed.wrapping_add(823),
        cutoff_min_obj: st.inc.min_obj,
    };
    dispatch_local_mip(
        env,
        st,
        &iter.lean_lp,
        Some(&iter.root_sol.primal),
        Some(&mut iter.lean_solver),
        cfg,
    );
}
