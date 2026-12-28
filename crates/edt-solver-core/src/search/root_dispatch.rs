//! Coordinate post-cut rounding, strict RINS and diving. Heavy heuristics and
//! tree search retain their existing budgets. No incumbent is ever withheld.
use super::heuristics::try_rounding_heuristic;
use super::rins_two_round::run_root_rins_two_round;
use super::root::{RootEnv, RootIterData, RootState};
use super::root_heuristics::{heur_time_scale, run_root_lp_heur};
use super::types::gap_closed;
use crate::stats::HeurPhase;
use crate::toggles::Component;
use crate::work::{WorkStopGuard, current};

/// Keep the old rounding + diving envelope. Leave one observed LP's worth
/// of headroom for the parent when approaching a finite global limit.
fn allowance(round: u64, dive: u64, left: u64, lp: u64) -> u64 {
    round.saturating_add(dive).min(left.saturating_sub(lp))
}

/// Only spend the early slot on a verified incumbent that has survived
/// pre-cut heuristics, separation and post-cut rounding without improvement.
fn stalled(start: Option<f64>, now: Option<f64>) -> bool {
    matches!((start,now), (Some(a),Some(b)) if a.is_finite() && a.to_bits()==b.to_bits())
}

pub(super) fn dispatch(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart: u32,
    caps: (u64, u64),
) -> u64 {
    let (round, dive) = caps;
    let start = current();
    let left = env
        .budget
        .work_limit()
        .unwrap_or(u64::MAX)
        .saturating_sub(start);
    let total = allowance(round, dive, left, iter.root_lp_work);
    if total == 0 || env.budget.is_stopped() || env.budget.lp_iters_exceeded(st.metrics.lp_iters) {
        return 0;
    }
    let deadline = start.saturating_add(total);
    let _stop = WorkStopGuard::new(total);
    let cont = iter.has_continuous;
    let before = st.inc.min_obj();
    {
        let cap = round.min(total);
        let _round_stop = WorkStopGuard::new(cap);
        run_root_lp_heur(
            env,
            st,
            iter,
            (Component::Rounding, HeurPhase::RootPostCut, "root:rounding"),
            (
                false,
                0.4 * heur_time_scale(env),
                env.config.seed.wrapping_add(u64::from(restart) * 13),
                before,
                Some(cap),
            ),
            |ctx, solver, iters| try_rounding_heuristic(ctx, solver, cont, iters),
        );
    }
    if stalled(iter.initial_incumbent, st.inc.min_obj()) && st.inc.has_verified_solution() {
        run_root_rins_two_round(env, st, iter, restart);
    }
    if st
        .inc
        .min_obj()
        .is_some_and(|p| gap_closed(p, st.root_min_dual))
    {
        return 0;
    }
    deadline.saturating_sub(current()).min(dive)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_unchanged_verified_objectives_are_stalled() {
        assert!(!stalled(None, None));
        assert!(!stalled(None, Some(4.)));
        assert!(!stalled(Some(5.), Some(4.)));
        assert!(!stalled(Some(f64::INFINITY), Some(f64::INFINITY)));
        assert!(stalled(Some(-5.), Some(-5.)));
    }
    #[test]
    fn no_new_budget_and_parent_reserve_survives() {
        assert_eq!(allowance(4, 8, 100, 20), 12);
        assert_eq!(allowance(4, 8, 25, 20), 5);
        assert_eq!(allowance(4, 8, 10, 20), 0);
        assert_eq!(allowance(u64::MAX, 8, 10, 1), 9);
    }
}
