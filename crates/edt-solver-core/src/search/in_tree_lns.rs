//! Post-incumbent in-tree diving, small-gap/stagnant RINS, and Crossover LNS orchestration.

use super::{NodeHeurInput, budget_allows, node_pruned, run_node_heur_with_ctx, run_node_submip};
use crate::budget::Budget;
use crate::search::TreeEnv;
use crate::search::TreeState;
use crate::search::diving::{try_diving_heuristic_with_incumbent, try_rins_dive};
use crate::search::heur_schedule::InTreeHeurState;
use crate::search::submip::{relative_gap, try_crossover_submip, try_rins_submip_with_target};
use crate::stats::HeurOutcome;
use crate::toggles::Component;

const POST_INC_DIVE_LOCAL_LP_CAP: u64 = 600;

fn post_inc_dive_budget(env: &TreeEnv<'_>, cur_lp_iters: u64, cap_s: f64) -> Option<Budget> {
    let local_cap = match env.budget.lp_iter_limit() {
        Some(glob) => {
            let rem = glob.saturating_sub(cur_lp_iters);
            if rem == 0 {
                return None;
            }
            rem.min(POST_INC_DIVE_LOCAL_LP_CAP)
        }
        None => POST_INC_DIVE_LOCAL_LP_CAP,
    };
    let eff_cap = cur_lp_iters.saturating_add(local_cap);
    let sub = env.budget.sub_budget(cap_s);
    Some(
        Budget::from_config(
            sub.is_deterministic(),
            sub.remaining_secs(),
            sub.node_limit(),
            Some(eff_cap),
        )
        .with_work_limit(sub.work_limit())
        .with_clock_scale(sub.clock_scale()),
    )
}

/// Periodic budgeted post-incumbent in-tree diving (rotating Guided + Vectorlength + Obj-direction)
/// gated by open gap > 5%, stalled RINS, strict 2% per-slot LP cap, and aggressive miss backoff.
pub(super) fn run_post_incumbent_diving(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    n: &NodeHeurInput<'_>,
    open_gap: f64,
) -> bool {
    if !budget_allows(env, st, 0.12)
        || !st
            .heur
            .post_inc_dive_ready(st.metrics.lp_iters, st.nodes_processed, open_gap)
    {
        return false;
    }
    let Some(inc_sol) = st.inc.clone_orig_sol() else {
        return false;
    };
    let rem = env.budget.remaining_secs();
    let cap_s = (rem * 0.04).min(0.12);
    let Some(dive_budget) = post_inc_dive_budget(env, st.metrics.lp_iters, cap_s) else {
        return false;
    };
    let idx = st.heur.post_inc_dive.calls;
    let mode = InTreeHeurState::post_inc_dive_mode(idx);
    let seed = InTreeHeurState::mix_seed(env.config.seed, 271, st.nodes_processed, idx, (23, 83));
    let before = st.metrics.lp_iters;
    let opts = (cap_s, seed, st.inc.min_obj(), 400);
    let imp = run_node_heur_with_ctx(
        env,
        st,
        (Component::Diving, "tree:post_inc_diving"),
        n,
        opts,
        |ctx, s, iters| {
            let mut capped = *ctx;
            capped.budget = dive_budget;
            try_diving_heuristic_with_incumbent(&capped, s, mode, 120, Some(&inc_sol), iters)
        },
    );
    let delta_lp = st.metrics.lp_iters.saturating_sub(before);
    InTreeHeurState::record_post_inc_dive_outcome(
        &mut st.heur.post_inc_dive,
        st.metrics.lp_iters,
        delta_lp,
        imp,
    );
    if imp {
        st.heur
            .sync_new_incumbent(st.inc.min_obj(), st.metrics.lp_iters);
        return node_pruned(&st.inc, n.safe_min_dual);
    }
    false
}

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
    let dive_ms = st.nodes_processed.is_multiple_of(256);
    if st.heur.rins_dive.zero_yield < 2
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
        let before = st.metrics.lp_iters;
        let imp = run_node_heur_with_ctx(
            env,
            st,
            (Component::RinsDive, "tree:rins_dive"),
            n,
            opts,
            |ctx, s, iters| try_rins_dive(ctx, s, &inc_sol2, iters),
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
    opts: (bool, u64, f64, u64),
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
    let res = run_node_submip(env, st, Component::RinsSubmip, n, opts, |req, it, tel| {
        try_rins_submip_with_target(req, inc_sol, target, it, tel)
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

fn run_periodic_rins_or_crossover(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    n: &NodeHeurInput<'_>,
    global_dual: f64,
    open_gap: f64,
) -> bool {
    let submip_ms = matches!(
        st.nodes_processed,
        256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384
    );
    let dual_stagnant = st.dual_stagnation.stagnant_nodes(st.nodes_processed);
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
    let rins_enabled = env.config.toggles.is_enabled(Component::RinsSubmip);
    let slow = st
        .heur
        .is_slow_node(st.metrics.lp_iters, st.nodes_processed);
    let max_passes = if slow { 3usize } else { 1 };
    let (mut pass, mut compact_retries) = (0usize, 0u8);
    while pass < max_passes {
        let (Some(cur_best), Some(inc_sol)) = (st.inc.min_obj(), st.inc.clone_orig_sol()) else {
            return false;
        };
        if pass > 0
            && (relative_gap(cur_best, global_dual) <= 0.02
                || !budget_allows(env, st, 0.25)
                || !st.heur.within_global_work_cap(st.metrics.lp_iters, true)
                || !st.heur.within_lns_work_cap(st.metrics.lp_iters))
        {
            break;
        }
        let (max_nodes, cap_lim) = if st.heur.rins_submip.is_productive() {
            (110, 0.28)
        } else {
            (80, 0.22)
        };
        let cap_s = (env.budget.remaining_secs() * 0.08).min(cap_lim);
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
        let before = st.metrics.lp_iters;
        let try_crossover = should_try_crossover(st, pass, compact_retries);
        let (res, ran_crossover) = run_lns_candidate_submip(
            env,
            st,
            n,
            (false, max_nodes, cap_s, seed),
            &inc_sol,
            (adaptive, try_crossover),
        );
        if !ran_crossover && adaptive && rins_enabled {
            st.heur
                .rins_fix_adapter
                .record_outcome(res.outcome, res.fixing_rate_pct);
            if !res.improved
                && res.outcome == HeurOutcome::CompactCapExceeded
                && compact_retries < 1
            {
                compact_retries += 1;
                continue;
            }
        }
        let delta_lp = st.metrics.lp_iters.saturating_sub(before);
        InTreeHeurState::record_lns_outcome(
            &mut st.heur.rins_submip,
            st.metrics.lp_iters,
            delta_lp,
            res.improved,
            delta_lp == 0 && !res.improved,
            slow,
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
