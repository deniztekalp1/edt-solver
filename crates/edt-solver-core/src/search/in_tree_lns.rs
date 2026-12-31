use super::{
    NodeHeurInput, NodeSubMipOpts, budget_allows, node_pruned, run_node_heur_with_ctx,
    run_node_submip,
};
use crate::search::TreeEnv;
use crate::search::TreeState;
use crate::search::diving::try_rins_dive;
use crate::search::heur_schedule::{InTreeHeurState, STAGNANT_LNS_MIN_GAP, STAGNANT_LNS_MIN_NODES};
use crate::search::root_heuristics::heur_time_scale_bounded;
use crate::search::submip::{
    SubMipBudgetMode, relative_gap, try_crossover_submip, try_rins_submip_with_target,
};
use crate::search::submip_fix_adapt::FixRateAdapter;
use crate::stats::HeurOutcome;
use crate::toggles::Component;

/// Runs periodic RINS / Crossover sub-MIP LNS (unblocked on small-gap stagnant dual bounds)
/// and RINS dive. Returns `true` if the current node is pruned by a new incumbent.
pub(super) fn run_periodic_lns_and_rins(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    n: &NodeHeurInput<'_>,
    global_dual: f64,
    open_gap: f64,
) -> bool {
    if run_periodic_rins_or_crossover(env, st, n, global_dual, open_gap) {
        return true;
    }
    if !env.config.toggles.is_enabled(Component::RinsDive) {
        return false;
    }
    let dive_ms = st.nodes_processed.is_multiple_of(256);
    let rem_global = st.heur.remaining_global_heur_lp_iters(st.metrics.lp_iters);
    if rem_global > 0
        && st.heur.rins_dive.zero_yield < 2
        && st.heur.work_ok(
            st.metrics.lp_iters,
            dive_ms,
            &st.heur.rins_dive,
            (25, 1_000),
            true,
        )
        && let Some(inc_sol2) = st.inc.clone_orig_sol()
        && budget_allows(env, st, 0.20)
    {
        let opts = (
            0.12,
            env.config.seed.wrapping_add(st.nodes_processed),
            st.inc.min_obj(),
            250,
        );
        let dive_budget =
            env.budget
                .sub_budget_with_lp_limit(0.12, st.metrics.lp_iters, rem_global);
        let before = st.metrics.lp_iters;
        let imp = run_node_heur_with_ctx(
            env,
            st,
            (Component::RinsDive, "tree:rins_dive"),
            n,
            opts,
            |ctx, s, iters| {
                let mut capped = *ctx;
                capped.budget = dive_budget;
                try_rins_dive(&capped, s, &inc_sol2, iters)
            },
        );
        st.heur.rins_dive.lp_iters += st.metrics.lp_iters.saturating_sub(before);
        st.heur.rins_dive.next_lp_iters = st.metrics.lp_iters.saturating_add(5_000);
        if imp {
            st.heur
                .sync_new_incumbent(st.inc.min_obj(), st.metrics.lp_iters);
            return node_pruned(&st.inc, n.safe_min_dual);
        }
        st.heur.rins_dive.zero_yield = st.heur.rins_dive.zero_yield.saturating_add(1);
    }
    false
}

fn run_lns_candidate_submip(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    n: &NodeHeurInput<'_>,
    opts: NodeSubMipOpts,
    inc_sol: &[f64],
    flags: (bool, bool),
) -> (crate::search::telemetry::RecordedHeurOutcome, bool) {
    let (adaptive, try_crossover) = flags;
    if try_crossover
        && let Some((inc_a, inc_b)) = st
            .inc
            .clone_crossover_pair(st.heur.crossover_calls as usize)
    {
        st.heur.crossover_calls = st.heur.crossover_calls.saturating_add(1);
        let xres = run_node_submip(env, st, Component::RinsSubmip, n, opts, |req, it, tel| {
            try_crossover_submip(req, &inc_a, &inc_b, it, tel)
        });
        if xres.outcome != HeurOutcome::SkippedNoDisagreement {
            return (xres, true);
        }
    }
    let target = adaptive
        .then(|| st.heur.rins_fix_adapter.target())
        .flatten();
    let allow_wider = adaptive && st.heur.rins_fix_adapter.can_unfix_below_natural();
    let res = run_node_submip(env, st, Component::RinsSubmip, n, opts, |req, it, tel| {
        try_rins_submip_with_target(req, inc_sol, target, allow_wider, it, tel)
    });
    (res, false)
}

#[inline]
fn should_try_crossover(st: &TreeState<'_, '_>, pass: usize, compact_retries: u8) -> bool {
    pass == 0
        && compact_retries == 0
        && st.inc.pool_len() >= 2
        && !st.heur.rins_submip.is_productive()
        && st.heur.rins_submip.zero_yield >= 2
        && st.heur.rins_submip.calls % 4 == 3
}

fn build_lns_pass_opts(
    env: &TreeEnv<'_>,
    st: &TreeState<'_, '_>,
    compact_retries: u8,
    rem_lns_lp: u64,
    stagnant: bool,
) -> NodeSubMipOpts {
    let time_scale = heur_time_scale_bounded(env.config.time_limit_s, 6.0);
    let extra = (time_scale - 1.0).max(0.0);
    let productive = st.heur.rins_submip.is_productive();
    let (max_nodes, cap_lim, rem_frac, budget_mode) = match (productive, stagnant) {
        (true, true) => (260, 0.80 * time_scale, 0.14, SubMipBudgetMode::Expanded),
        (false, true) => (200, 0.65 * time_scale, 0.12, SubMipBudgetMode::Expanded),
        (true, false) => (
            110 + (extra.min(2.0) * 20.0).round() as u64,
            0.28 + 0.45 * extra,
            0.08 + 0.01 * extra.min(2.0),
            if time_scale > 1.5 {
                SubMipBudgetMode::Expanded
            } else {
                SubMipBudgetMode::Standard
            },
        ),
        (false, false) => (
            80 + (extra.min(2.0) * 5.0).round() as u64,
            0.22 + 0.28 * extra,
            0.08,
            SubMipBudgetMode::Standard,
        ),
    };
    let cap_s = (env.budget.remaining_secs() * rem_frac).min(cap_lim);
    let seed = InTreeHeurState::mix_seed(
        env.config.seed,
        0,
        st.nodes_processed,
        st.heur
            .rins_submip
            .calls
            .wrapping_add(u32::from(compact_retries)),
        (31, 101),
    );
    NodeSubMipOpts {
        use_node_bounds: false,
        max_nodes,
        max_lp_iters: Some(rem_lns_lp),
        budget_mode,
        cap_s,
        seed,
    }
}

fn run_periodic_rins_or_crossover(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    n: &NodeHeurInput<'_>,
    global_dual: f64,
    open_gap: f64,
) -> bool {
    if !env.config.toggles.is_enabled(Component::RinsSubmip) {
        return false;
    }
    let dual_stagnant = st.dual_stagnation.stagnant_nodes(st.nodes_processed);
    let stagnant = dual_stagnant >= STAGNANT_LNS_MIN_NODES && open_gap > STAGNANT_LNS_MIN_GAP;
    let submip_ms =
        matches!(
            st.nodes_processed,
            256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384
        ) || (stagnant && st.nodes_processed > 16384 && st.nodes_processed.is_multiple_of(16384));
    if !budget_allows(env, st, 0.20)
        || !st.heur.lns_ready(
            st.metrics.lp_iters,
            submip_ms,
            &st.heur.rins_submip,
            open_gap,
            dual_stagnant,
        )
    {
        return false;
    }
    let adaptive = env.config.allow_submip
        && env
            .config
            .toggles
            .is_enabled(Component::HeurAdaptiveFixRate);
    let slow = st
        .heur
        .is_slow_node(st.metrics.lp_iters, st.nodes_processed);
    let max_passes = if slow || stagnant { 3usize } else { 1 };
    let (mut pass, mut compact_retries) = (0usize, 0u8);
    while pass < max_passes {
        let (Some(cur_best), Some(inc_sol)) = (st.inc.min_obj(), st.inc.clone_orig_sol()) else {
            return false;
        };
        let rem_lns_lp = st.heur.remaining_lns_lp_iters(st.metrics.lp_iters);
        if rem_lns_lp == 0 {
            break;
        }
        let pass_min_gap = if stagnant { STAGNANT_LNS_MIN_GAP } else { 0.02 };
        if pass > 0
            && (relative_gap(cur_best, global_dual) <= pass_min_gap
                || !budget_allows(env, st, 0.25))
        {
            break;
        }
        let before = st.metrics.lp_iters;
        let try_crossover = should_try_crossover(st, pass, compact_retries);
        let opts = build_lns_pass_opts(env, st, compact_retries, rem_lns_lp, stagnant);
        let (res, ran_crossover) =
            run_lns_candidate_submip(env, st, n, opts, &inc_sol, (adaptive, try_crossover));
        let delta_lp = st.metrics.lp_iters.saturating_sub(before);
        if !ran_crossover && adaptive {
            st.heur
                .rins_fix_adapter
                .record_outcome(res.outcome, res.fixing_rate_pct);
            let cheap_retry = res.outcome == HeurOutcome::CompactCapExceeded
                || (delta_lp <= 500 && FixRateAdapter::should_immediate_retry(res.outcome));
            if !res.improved && cheap_retry && compact_retries < 1 {
                compact_retries += 1;
                continue;
            }
        }
        InTreeHeurState::record_lns_outcome(
            &mut st.heur.rins_submip,
            st.metrics.lp_iters,
            delta_lp,
            res.improved,
            delta_lp == 0 && !res.improved,
            slow,
            if stagnant { dual_stagnant } else { 0 },
        );
        if !res.improved {
            break;
        }
        st.heur
            .sync_new_incumbent(st.inc.min_obj(), st.metrics.lp_iters);
        if node_pruned(&st.inc, n.safe_min_dual) {
            return true;
        }
        pass += 1;
    }
    false
}
