use crate::index::NodeId;
use crate::lp::{DualSimplexSolver, LpProblem};
use crate::search::local_mip::{
    LocalMipConfig, LocalMipInput, post_lp_local_mip_efforts, pre_lp_local_mip_efforts,
    try_local_mip,
};
use crate::search::root::{RootEnv, RootIterData, RootState};
use crate::search::submip::relative_gap;
use crate::search::telemetry::run_timed_heuristic;
use crate::search::types::gap_closed;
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
    let cap_s = (rem * 0.04).clamp(0.05, 0.25).min(rem * 0.4);
    let (max_effort, stall_effort) =
        pre_lp_local_mip_efforts(lean_lp.num_rows, int_vars.len(), nnz);
    let cfg = LocalMipConfig {
        max_effort,
        stall_effort,
        budget: env.budget.sub_budget(cap_s),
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
