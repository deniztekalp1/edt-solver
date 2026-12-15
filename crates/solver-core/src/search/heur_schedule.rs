//! Deterministic LP-iteration and node-milestone work scheduling for in-tree primal heuristics.
//!
//! Combines node-count milestones with LP-iteration delta triggers so slow-node
//! instances still invoke periodic primal improvement heuristics, while enforcing
//! strict global (20%) and per-heuristic work-ratio caps so LP search is never starved.

/// Per-heuristic deterministic call counter, cumulative LP work, and next LP-iter trigger.
#[derive(Debug, Clone, Default)]
pub(super) struct HeurSlot {
    pub(super) calls: u32,
    pub(super) lp_iters: u64,
    pub(super) next_lp_iters: u64,
}

impl HeurSlot {
    const fn with_next(next_lp_iters: u64) -> Self {
        Self {
            calls: 0,
            lp_iters: 0,
            next_lp_iters,
        }
    }
}

/// Deterministic scheduling, call-count, and work-budget state for in-tree heuristics.
#[derive(Debug, Clone)]
pub(super) struct InTreeHeurState {
    pub(super) round: HeurSlot,
    pub(super) rins_dive: HeurSlot,
    pub(super) rins_submip: HeurSlot,
    pub(super) lb_submip: HeurSlot,
    pub(super) fj: HeurSlot,
    pub(super) fp: HeurSlot,
    pub(super) rens: HeurSlot,
    pub(super) dive: HeurSlot,
    pub(super) rins_zero_yield: u8,
    pub(super) last_rins_inc_obj: Option<f64>,
    pub(super) last_lb_inc_obj: Option<f64>,
}

impl InTreeHeurState {
    pub(super) fn new(init_lp_iters: u64, root_inc_min_obj: Option<f64>) -> Self {
        Self {
            round: HeurSlot::with_next(init_lp_iters.saturating_add(1_500)),
            rins_dive: HeurSlot::with_next(init_lp_iters.saturating_add(4_000)),
            rins_submip: HeurSlot::with_next(init_lp_iters.saturating_add(6_000)),
            lb_submip: HeurSlot::with_next(init_lp_iters),
            fj: HeurSlot::with_next(init_lp_iters.saturating_add(4_000)),
            fp: HeurSlot::with_next(init_lp_iters.saturating_add(3_000)),
            rens: HeurSlot::with_next(init_lp_iters.saturating_add(6_000)),
            dive: HeurSlot::with_next(init_lp_iters.saturating_add(2_500)),
            rins_zero_yield: 0,
            last_rins_inc_obj: root_inc_min_obj,
            last_lb_inc_obj: root_inc_min_obj,
        }
    }

    pub(super) fn total_heur_lp_iters(&self) -> u64 {
        [
            self.round.lp_iters,
            self.rins_dive.lp_iters,
            self.rins_submip.lp_iters,
            self.lb_submip.lp_iters,
            self.fj.lp_iters,
            self.fp.lp_iters,
            self.rens.lp_iters,
            self.dive.lp_iters,
        ]
        .into_iter()
        .fold(0u64, u64::saturating_add)
    }

    /// Strict aggregate work-ratio cap: in-tree heuristics may use at most 20%
    /// of total LP iterations (+ a small initial allowance) so LP search is never starved.
    pub(super) fn within_global_work_cap(&self, total_lp_iters: u64, has_incumbent: bool) -> bool {
        let allowance = if has_incumbent { 1_500 } else { 3_000 };
        self.total_heur_lp_iters().saturating_mul(5) <= total_lp_iters.saturating_add(allowance)
    }

    #[inline]
    pub(super) fn scaled_delta(base: u64, calls: u32, max_delta: u64) -> u64 {
        base.saturating_mul(1u64 << calls.min(4)).min(max_delta)
    }

    pub(super) fn work_ok(
        &self,
        total_lp_iters: u64,
        node_milestone: bool,
        slot: &HeurSlot,
        cap: (u64, u64),
        has_incumbent: bool,
    ) -> bool {
        if !node_milestone && total_lp_iters < slot.next_lp_iters {
            return false;
        }
        let (ratio_denom, allowance) = cap;
        self.within_global_work_cap(total_lp_iters, has_incumbent)
            && slot.lp_iters.saturating_mul(ratio_denom) <= total_lp_iters.saturating_add(allowance)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lp_iter_work_triggers_fire_on_slow_nodes_and_enforce_work_ratio_caps() {
        let mut st = InTreeHeurState::new(1_000, Some(100.0));
        assert!(!st.work_ok(6_999, false, &st.rins_submip, (10, 2_000), true));
        assert!(st.work_ok(7_000, false, &st.rins_submip, (10, 2_000), true));

        st.rins_submip.lp_iters = 2_200;
        assert!(
            !st.within_global_work_cap(9_000, true),
            "global 20% work-ratio cap must block heuristics from starving LP search"
        );
        assert!(
            !st.work_ok(9_000, true, &st.rins_submip, (10, 2_000), true),
            "even node milestones must be blocked when work-ratio cap is exceeded"
        );
        assert!(st.within_global_work_cap(25_000, true));
        assert!(st.work_ok(25_000, false, &st.rins_submip, (10, 2_000), true));
        assert_eq!(InTreeHeurState::scaled_delta(6_000, 0, 96_000), 6_000);
        assert_eq!(InTreeHeurState::scaled_delta(6_000, 1, 96_000), 12_000);
        assert_eq!(InTreeHeurState::scaled_delta(6_000, 4, 96_000), 96_000);
        assert_eq!(InTreeHeurState::scaled_delta(6_000, 9, 96_000), 96_000);
    }
}
