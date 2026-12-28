//! Deterministic LP-iteration and node-milestone work scheduling for in-tree primal heuristics.
//!
//! Combines node-count milestones with LP-iteration delta triggers so slow-node
//! instances still invoke periodic primal recovery and improvement heuristics,
//! while enforcing strict aggregate (18%) and LNS (15%) LP-iteration work-ratio
//! caps so LP search is never starved.

use crate::search::diving::{DIVE_MODE_COEFF_LOCK, DIVE_MODE_GUIDED, DIVE_MODE_VECTORLENGTH};
use crate::search::submip_fix_adapt::FixRateAdapter;

/// Maximum aggregate in-tree heuristic LP-iteration share (`18%`).
pub(super) const MAX_GLOBAL_HEUR_WORK_PCT: u64 = 18;
/// Maximum aggregate LNS (`rins_submip` + 2-opt swap polish) LP-iteration share (`15%`).
pub(super) const MAX_LNS_WORK_PCT: u64 = 15;
/// Open-gap threshold (`2%`) for periodic slow-node LNS triggers.
pub(super) const PERIODIC_LNS_GAP_THRESHOLD: f64 = 0.02;
/// Minimum open gap (`0.01%`) for stagnant-dual small-gap LNS triggers.
pub(super) const STAGNANT_LNS_MIN_GAP: f64 = 1e-4;
/// Processed nodes without dual improvement required to unblock small-gap LNS.
pub(super) const STAGNANT_LNS_MIN_NODES: u64 = 24;
/// Minimum open gap (`5%`) for post-incumbent periodic in-tree diving.
pub(super) const POST_INC_DIVE_MIN_GAP: f64 = 0.05;
/// Base LP-iteration cooldown for post-incumbent in-tree diving.
pub(super) const POST_INC_DIVE_BASE_LP_DELTA: u64 = 12_000;
/// Shortened cooldown after an improving post-incumbent dive.
pub(super) const POST_INC_DIVE_REWARD_LP_DELTA: u64 = 4_000;
/// Maximum exponential backoff for consecutive zero-yield post-incumbent dives.
pub(super) const POST_INC_DIVE_MAX_BACKOFF_DELTA: u64 = 192_000;
/// Cap on zero-yield post-incumbent diving calls when diving has never improved.
pub(super) const POST_INC_DIVE_MAX_ZERO_YIELD_CALLS: u32 = 2;
/// Maximum global heuristic LP-iter share (`12%`) at which post-incumbent diving may fire,
/// preserving headroom inside the `18%` global cap so diving never locks out RINS/LNS.
pub(super) const POST_INC_DIVE_GLOBAL_HEADROOM_PCT: u64 = 12;
/// Base LP-iteration spacing for periodic slow-node LNS triggers.
pub(super) const LNS_BASE_LP_DELTA: u64 = 3_500;
/// Shortened LP-iteration cooldown after a strictly improving LNS call.
pub(super) const LNS_REWARD_LP_DELTA: u64 = 2_000;
/// Maximum LP-iteration backoff for consecutive zero-yield LNS calls.
pub(super) const LNS_MAX_BACKOFF_DELTA: u64 = 96_000;
/// Base LP-iteration spacing for ongoing missing-feasible recovery.
pub(super) const MISSING_FEAS_BASE_LP_DELTA: u64 = 4_000;

/// Rotating feasibility strategy dispatched while no incumbent is known.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MissingFeasKind {
    Dive,
    FeasPump,
    Rens,
    FeasJump,
}

/// Per-heuristic deterministic call counter, cumulative LP work, cooldown, and yield stats.
#[derive(Debug, Clone, Default)]
pub(super) struct HeurSlot {
    pub(super) calls: u32,
    pub(super) improved_calls: u32,
    pub(super) lp_iters: u64,
    pub(super) next_lp_iters: u64,
    pub(super) zero_yield: u8,
}

impl HeurSlot {
    const fn with_next(next_lp_iters: u64) -> Self {
        Self {
            calls: 0,
            improved_calls: 0,
            lp_iters: 0,
            next_lp_iters,
            zero_yield: 0,
        }
    }

    #[inline]
    pub(super) const fn is_productive(&self) -> bool {
        self.improved_calls > 0 && self.zero_yield == 0
    }
}

/// Deterministic scheduling, call-count, and work-budget state for in-tree heuristics.
#[derive(Debug, Clone)]
pub(super) struct InTreeHeurState {
    pub(super) init_lp_iters: u64,
    pub(super) root_lp_iters: u64,
    pub(super) round: HeurSlot,
    pub(super) rins_dive: HeurSlot,
    pub(super) rins_submip: HeurSlot,
    pub(super) post_inc_dive: HeurSlot,
    pub(super) crossover_calls: u32,
    pub(super) swap_polish_lp_iters: u64,
    pub(super) fj: HeurSlot,
    pub(super) fp: HeurSlot,
    pub(super) rens: HeurSlot,
    pub(super) dive: HeurSlot,
    pub(super) last_rins_inc_obj: Option<f64>,
    pub(super) last_polish_inc_obj: Option<f64>,
    pub(super) feas_phase: u32,
    pub(super) feas_rounds: u32,
    pub(super) feas_last_lp_iters: u64,
    pub(super) feas_next_lp_iters: u64,
    pub(super) rins_fix_adapter: FixRateAdapter,
}

impl InTreeHeurState {
    pub(super) fn new(
        init_lp_iters: u64,
        root_lp_iters: u64,
        root_inc_min_obj: Option<f64>,
        rins_fix_adapter: FixRateAdapter,
    ) -> Self {
        Self {
            init_lp_iters,
            root_lp_iters,
            round: HeurSlot::with_next(init_lp_iters.saturating_add(1_500)),
            rins_dive: HeurSlot::with_next(init_lp_iters.saturating_add(4_000)),
            rins_submip: HeurSlot::with_next(init_lp_iters.saturating_add(LNS_BASE_LP_DELTA)),
            post_inc_dive: HeurSlot::with_next(
                init_lp_iters.saturating_add(POST_INC_DIVE_BASE_LP_DELTA),
            ),
            crossover_calls: 0,
            swap_polish_lp_iters: 0,
            fj: HeurSlot::with_next(init_lp_iters.saturating_add(4_000)),
            fp: HeurSlot::with_next(init_lp_iters.saturating_add(3_000)),
            rens: HeurSlot::with_next(init_lp_iters.saturating_add(4_000)),
            dive: HeurSlot::with_next(init_lp_iters.saturating_add(2_500)),
            last_rins_inc_obj: root_inc_min_obj,
            last_polish_inc_obj: root_inc_min_obj,
            feas_phase: 0,
            feas_rounds: 0,
            feas_last_lp_iters: init_lp_iters,
            feas_next_lp_iters: init_lp_iters.saturating_add(2_500),
            rins_fix_adapter,
        }
    }

    #[inline]
    pub(super) fn is_slow_node(&self, total_lp_iters: u64, nodes_processed: u64) -> bool {
        let search_lp = total_lp_iters.saturating_sub(self.init_lp_iters);
        nodes_processed < 256 && search_lp >= nodes_processed.max(1).saturating_mul(600)
    }

    pub(super) fn total_heur_lp_iters(&self) -> u64 {
        [
            self.round.lp_iters,
            self.rins_dive.lp_iters,
            self.rins_submip.lp_iters,
            self.post_inc_dive.lp_iters,
            self.swap_polish_lp_iters,
            self.fj.lp_iters,
            self.fp.lp_iters,
            self.rens.lp_iters,
            self.dive.lp_iters,
        ]
        .into_iter()
        .fold(0u64, u64::saturating_add)
    }

    pub(super) fn lns_lp_iters(&self) -> u64 {
        self.rins_submip
            .lp_iters
            .saturating_add(self.swap_polish_lp_iters)
    }

    /// Strict aggregate work-ratio cap: in-tree heuristics use at most `18%`
    /// of total LP iterations so LP search is never starved.
    pub(super) fn within_global_work_cap(&self, total_lp_iters: u64, _has_incumbent: bool) -> bool {
        self.total_heur_lp_iters().saturating_mul(100)
            <= total_lp_iters.saturating_mul(MAX_GLOBAL_HEUR_WORK_PCT)
    }

    /// Strict aggregate LNS (`rins_submip` + 2-opt swap polish) LP-iteration cap (`<= 15%`).
    pub(super) fn within_lns_work_cap(&self, total_lp_iters: u64) -> bool {
        self.lns_lp_iters().saturating_mul(100) <= total_lp_iters.saturating_mul(MAX_LNS_WORK_PCT)
    }

    #[inline]
    pub(super) fn missing_feas_delta(rounds: u32) -> u64 {
        if rounds <= 8 {
            MISSING_FEAS_BASE_LP_DELTA
        } else if rounds <= 16 {
            5_500
        } else if rounds <= 32 {
            7_500
        } else {
            10_000
        }
    }

    /// Returns `true` when the continuous work-bounded missing-feasible scheduler should fire.
    pub(super) fn missing_feas_ready(&self, total_lp_iters: u64, nodes_processed: u64) -> bool {
        if !self.within_global_work_cap(total_lp_iters, false) {
            return false;
        }
        if total_lp_iters >= self.feas_next_lp_iters {
            return true;
        }
        matches!(nodes_processed, 2 | 8 | 24 | 64)
            && total_lp_iters >= self.feas_last_lp_iters.saturating_add(1_500)
    }

    /// Selects the next missing-feasible strategy in a deterministic 4-way rotation.
    #[inline]
    pub(super) fn missing_feas_kind(&self, offset: u32) -> MissingFeasKind {
        match self.feas_phase.wrapping_add(offset) % 4 {
            0 => MissingFeasKind::Dive,
            1 => MissingFeasKind::FeasPump,
            2 => MissingFeasKind::Rens,
            _ => MissingFeasKind::FeasJump,
        }
    }

    /// Continuously cycles diving modes (including coefficient-lock + vectorlength) without freezing.
    #[inline]
    pub(super) fn dive_mode_for_call(call_index: u32) -> u8 {
        const MODES: [u8; 8] = [
            DIVE_MODE_COEFF_LOCK,
            DIVE_MODE_VECTORLENGTH,
            0,
            1,
            2,
            DIVE_MODE_COEFF_LOCK,
            3,
            4,
        ];
        MODES[(call_index as usize) % MODES.len()]
    }

    /// Rotates post-incumbent diving across Guided, Vectorlength, and Objective-direction modes.
    #[inline]
    pub(super) fn post_inc_dive_mode(call_index: u32) -> u8 {
        const MODES: [u8; 3] = [DIVE_MODE_GUIDED, DIVE_MODE_VECTORLENGTH, 2];
        MODES[(call_index as usize) % MODES.len()]
    }

    /// Returns `true` when post-incumbent periodic in-tree diving is eligible to fire.
    /// Fires only when `open_gap > 5%`, RINS has genuinely stalled (`zero_yield >= 2` when RINS
    /// has never improved, or `zero_yield >= 4` if RINS previously proved productive), global
    /// heuristic share is <= 12% (leaving headroom so diving never locks out RINS), and per-slot
    /// LP work stays <= 2% of total LP iterations.
    pub(super) fn post_inc_dive_ready(
        &self,
        total_lp_iters: u64,
        nodes_processed: u64,
        open_gap: f64,
    ) -> bool {
        let rins_stalled = if self.rins_submip.improved_calls == 0 {
            self.rins_submip.zero_yield >= 2
        } else {
            self.rins_submip.zero_yield >= 4
        };
        if open_gap <= POST_INC_DIVE_MIN_GAP
            || !rins_stalled
            || (self.post_inc_dive.improved_calls == 0
                && self.post_inc_dive.calls >= POST_INC_DIVE_MAX_ZERO_YIELD_CALLS)
            || self.total_heur_lp_iters().saturating_mul(100)
                > total_lp_iters.saturating_mul(POST_INC_DIVE_GLOBAL_HEADROOM_PCT)
            || self.post_inc_dive.lp_iters.saturating_mul(50) > total_lp_iters.saturating_add(1_500)
        {
            return false;
        }
        total_lp_iters >= self.post_inc_dive.next_lp_iters
            && (nodes_processed >= 8 || self.is_slow_node(total_lp_iters, nodes_processed))
    }

    /// Updates post-incumbent diving slot with aggressive exponential backoff on misses.
    pub(super) fn record_post_inc_dive_outcome(
        slot: &mut HeurSlot,
        total_lp_iters: u64,
        delta_lp: u64,
        improved: bool,
    ) {
        slot.calls = slot.calls.saturating_add(1);
        slot.lp_iters = slot.lp_iters.saturating_add(delta_lp);
        let delta = if improved {
            slot.improved_calls = slot.improved_calls.saturating_add(1);
            slot.zero_yield = 0;
            POST_INC_DIVE_REWARD_LP_DELTA
        } else {
            slot.zero_yield = slot.zero_yield.saturating_add(1).min(5);
            let shift = u32::from(slot.zero_yield.min(3)).saturating_mul(2);
            POST_INC_DIVE_BASE_LP_DELTA
                .saturating_mul(1u64 << shift)
                .min(POST_INC_DIVE_MAX_BACKOFF_DELTA)
        };
        slot.next_lp_iters = total_lp_iters.saturating_add(delta);
    }

    /// Returns `true` if a missing-feasible LP heuristic slot is off its zero-yield backoff.
    #[inline]
    pub(super) const fn missing_feas_slot_ready(slot: &HeurSlot, total_lp_iters: u64) -> bool {
        slot.zero_yield < 2 || total_lp_iters >= slot.next_lp_iters
    }

    /// Updates a missing-feasible LP heuristic slot with exponential LP-iteration backoff on misses.
    pub(super) fn record_missing_feas_slot_outcome(
        slot: &mut HeurSlot,
        total_lp_iters: u64,
        improved: bool,
    ) {
        if improved {
            slot.improved_calls = slot.improved_calls.saturating_add(1);
            slot.zero_yield = 0;
            slot.next_lp_iters = total_lp_iters;
        } else {
            slot.zero_yield = slot.zero_yield.saturating_add(1).min(5);
            let backoff = MISSING_FEAS_BASE_LP_DELTA
                .saturating_mul(1u64 << u32::from(slot.zero_yield.saturating_sub(1).min(4)))
                .min(64_000);
            slot.next_lp_iters = total_lp_iters.saturating_add(backoff);
        }
    }

    /// Advances the missing-feasible rotation and schedules the next deterministic LP-iter trigger.
    pub(super) fn record_missing_feas_round(&mut self, total_lp_iters: u64, phase_advance: u32) {
        self.feas_phase = self.feas_phase.wrapping_add(phase_advance.max(1));
        self.feas_rounds = self.feas_rounds.saturating_add(1);
        self.feas_last_lp_iters = total_lp_iters;
        let delta = Self::missing_feas_delta(self.feas_rounds);
        self.feas_next_lp_iters = total_lp_iters.saturating_add(delta);
    }

    /// Resets LNS zero-yield streaks when a strictly better incumbent arrives from any source.
    pub(super) fn sync_new_incumbent(&mut self, inc_min_obj: Option<f64>, total_lp_iters: u64) {
        if inc_min_obj.is_some() && inc_min_obj != self.last_rins_inc_obj {
            self.last_rins_inc_obj = inc_min_obj;
            self.rins_dive.zero_yield = 0;
            self.rins_submip.zero_yield = 0;
            if self.post_inc_dive.improved_calls > 0 {
                self.post_inc_dive.zero_yield = self.post_inc_dive.zero_yield.min(1);
            }
            let soon = total_lp_iters.saturating_add(LNS_BASE_LP_DELTA);
            self.rins_submip.next_lp_iters = self.rins_submip.next_lp_iters.min(soon);
            self.rins_fix_adapter.on_new_incumbent();
        }
    }

    /// Returns `true` when an LNS slot (`rins_submip` / crossover) should run on this node.
    pub(super) fn lns_ready(
        &self,
        total_lp_iters: u64,
        node_milestone: bool,
        slot: &HeurSlot,
        open_gap: f64,
        dual_stagnant_nodes: u64,
    ) -> bool {
        if !self.within_global_work_cap(total_lp_iters, true)
            || !self.within_lns_work_cap(total_lp_iters)
        {
            return false;
        }
        let stagnant_small_gap = dual_stagnant_nodes >= STAGNANT_LNS_MIN_NODES
            && open_gap > STAGNANT_LNS_MIN_GAP
            && open_gap <= PERIODIC_LNS_GAP_THRESHOLD;
        let lp_due = total_lp_iters >= slot.next_lp_iters
            && (open_gap > PERIODIC_LNS_GAP_THRESHOLD
                || (slot.is_productive() && open_gap > 0.005)
                || stagnant_small_gap);
        let ms_due =
            node_milestone && slot.zero_yield < 4 && (open_gap > 0.005 || stagnant_small_gap);
        lp_due || ms_due
    }

    #[inline]
    pub(super) fn lns_cooldown(zero_yield: u8, improved: bool, slow_node: bool) -> u64 {
        if improved {
            LNS_REWARD_LP_DELTA
        } else {
            let base = if slow_node { LNS_BASE_LP_DELTA } else { 7_000 };
            base.saturating_mul(1u64 << u32::from(zero_yield.min(5)))
                .min(LNS_MAX_BACKOFF_DELTA)
        }
    }

    /// Updates an LNS slot after an invocation, rewarding improvements and smoothly backing off misses.
    pub(super) fn record_lns_outcome(
        slot: &mut HeurSlot,
        total_lp_iters: u64,
        delta_lp: u64,
        improved: bool,
        skipped_trivial: bool,
        slow_node: bool,
    ) {
        slot.calls = slot.calls.saturating_add(1);
        slot.lp_iters = slot.lp_iters.saturating_add(delta_lp);
        if improved {
            slot.improved_calls = slot.improved_calls.saturating_add(1);
            slot.zero_yield = 0;
        } else if skipped_trivial {
            slot.zero_yield = slot.zero_yield.saturating_add(2).min(6);
        } else {
            slot.zero_yield = slot.zero_yield.saturating_add(1).min(6);
        }
        let delta = Self::lns_cooldown(slot.zero_yield, improved, slow_node);
        slot.next_lp_iters = total_lp_iters.saturating_add(delta);
    }

    #[inline]
    pub(super) fn mix_seed(base: u64, salt: u64, node: u64, call_idx: u32, m: (u64, u64)) -> u64 {
        base.wrapping_add(salt)
            .wrapping_add(node.wrapping_mul(m.0))
            .wrapping_add(u64::from(call_idx).wrapping_mul(m.1))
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
        let mut st = InTreeHeurState::new(1_000, 1_000, Some(100.0), FixRateAdapter::default());
        assert!(!st.lns_ready(4_499, false, &st.rins_submip, 0.10, 0));
        assert!(st.lns_ready(4_500, false, &st.rins_submip, 0.10, 0));

        // Small gap (0.5%) is blocked when dual is moving, but unblocked when stagnant >= 24 nodes.
        assert!(!st.lns_ready(4_500, false, &st.rins_submip, 0.005, 10));
        assert!(st.lns_ready(4_500, false, &st.rins_submip, 0.005, 24));
        assert!(!st.lns_ready(4_500, false, &st.rins_submip, 0.000_05, 48));

        st.rins_submip.lp_iters = 2_200;
        assert!(
            !st.within_global_work_cap(9_000, true),
            "global 18% work-ratio cap must block heuristics from starving LP search"
        );
        assert!(
            !st.within_lns_work_cap(14_000),
            "LNS 15% work-ratio cap must block LNS above 15%"
        );
        assert!(
            !st.work_ok(9_000, true, &st.rins_submip, (10, 2_000), true),
            "even node milestones must be blocked when work-ratio cap is exceeded"
        );
        assert!(st.within_global_work_cap(25_000, true));
        assert!(st.within_lns_work_cap(25_000));
        assert!(st.lns_ready(25_000, false, &st.rins_submip, 0.10, 0));
    }

    #[test]
    fn missing_feasible_scheduler_continues_past_20_calls_under_18pct_work_cap() {
        let mut st = InTreeHeurState::new(1_000, 1_000, None, FixRateAdapter::default());
        let mut total_lp = 1_000u64;
        let mut fired = 0u32;
        let mut saw_kinds = [false; 4];
        let mut saw_modes = [false; 7];

        for step in 0..450u64 {
            total_lp += 1_000;
            if st.missing_feas_ready(total_lp, step + 1) {
                let kind = st.missing_feas_kind(0);
                let idx = match kind {
                    MissingFeasKind::Dive => {
                        let m = InTreeHeurState::dive_mode_for_call(st.dive.calls);
                        saw_modes[m as usize] = true;
                        st.dive.calls += 1;
                        st.dive.lp_iters += 400;
                        0
                    }
                    MissingFeasKind::FeasPump => {
                        st.fp.calls += 1;
                        st.fp.lp_iters += 500;
                        1
                    }
                    MissingFeasKind::Rens => {
                        st.rens.calls += 1;
                        st.rens.lp_iters += 600;
                        2
                    }
                    MissingFeasKind::FeasJump => {
                        st.fj.calls += 1;
                        3
                    }
                };
                saw_kinds[idx] = true;
                total_lp += 400;
                st.record_missing_feas_round(total_lp, 1);
                fired += 1;
                assert!(
                    st.total_heur_lp_iters() * 100 <= total_lp * MAX_GLOBAL_HEUR_WORK_PCT + 60_000,
                    "work ratio must remain tightly bounded"
                );
            }
        }
        assert!(
            fired > 30,
            "missing-feasible recovery must keep triggering past 20 calls, got {fired}"
        );
        assert!(
            saw_kinds.iter().all(|&s| s),
            "all 4 feasibility strategies must rotate: {saw_kinds:?}"
        );
        assert!(
            saw_modes.iter().all(|&s| s),
            "all diving modes including coeff-lock must rotate: {saw_modes:?}"
        );

        // Once heuristic work exceeds 18%, scheduler must block until LP search catches up.
        st.fp.lp_iters = total_lp;
        assert!(!st.missing_feas_ready(total_lp + 100_000, 999));
    }

    #[test]
    fn productive_lns_resets_cooldown_while_zero_yield_backs_off_smoothly() {
        let mut st = InTreeHeurState::new(10_000, 10_000, Some(100.0), FixRateAdapter::default());
        // Consecutive zero-yield calls back off smoothly on slow nodes: 7k -> 14k -> 28k -> 56k -> 96k.
        InTreeHeurState::record_lns_outcome(&mut st.rins_submip, 15_000, 400, false, false, true);
        assert_eq!(st.rins_submip.zero_yield, 1);
        assert_eq!(st.rins_submip.next_lp_iters, 22_000);

        InTreeHeurState::record_lns_outcome(&mut st.rins_submip, 22_000, 400, false, false, true);
        assert_eq!(st.rins_submip.zero_yield, 2);
        assert_eq!(st.rins_submip.next_lp_iters, 36_000);

        InTreeHeurState::record_lns_outcome(&mut st.rins_submip, 36_000, 400, false, false, true);
        assert_eq!(st.rins_submip.zero_yield, 3);
        assert_eq!(st.rins_submip.next_lp_iters, 64_000);

        // Strict improvement resets zero_yield and shortens cooldown to 2_000 LP iters!
        InTreeHeurState::record_lns_outcome(&mut st.rins_submip, 64_000, 500, true, false, true);
        assert_eq!(st.rins_submip.zero_yield, 0);
        assert!(st.rins_submip.is_productive());
        assert_eq!(st.rins_submip.next_lp_iters, 66_000);
        assert!(!st.lns_ready(65_999, false, &st.rins_submip, 0.15, 0));
        assert!(st.lns_ready(66_000, false, &st.rins_submip, 0.15, 0));
    }

    #[test]
    fn post_incumbent_diving_backs_off_exponentially_and_enforces_work_cap() {
        let mut st = InTreeHeurState::new(1_000, 1_000, Some(100.0), FixRateAdapter::default());
        // Blocked while RINS has not stalled (zero_yield < 2), even with gap > 5%.
        assert!(!st.post_inc_dive_ready(13_000, 10, 0.10));
        st.rins_submip.zero_yield = 1;
        assert!(!st.post_inc_dive_ready(13_000, 10, 0.10));

        // Once RINS stalls (zero_yield >= 2 with 0 improvements), requires open_gap > 5% and cooldown.
        st.rins_submip.zero_yield = 2;
        assert!(!st.post_inc_dive_ready(12_999, 10, 0.10));
        assert!(!st.post_inc_dive_ready(13_000, 10, 0.05));
        assert!(st.post_inc_dive_ready(13_000, 10, 0.10));

        // If RINS has previously improved, diving waits until zero_yield >= 4.
        st.rins_submip.improved_calls = 1;
        assert!(!st.post_inc_dive_ready(13_000, 10, 0.10));
        st.rins_submip.zero_yield = 4;
        assert!(st.post_inc_dive_ready(13_000, 10, 0.10));
        st.rins_submip.improved_calls = 0;
        st.rins_submip.zero_yield = 2;

        // Global 12% headroom guard blocks diving so it never starves the 18% RINS cap.
        st.rins_submip.lp_iters = 2_000;
        assert!(!st.post_inc_dive_ready(13_000, 10, 0.10));
        st.rins_submip.lp_iters = 0;

        // Aggressive 4x backoff on first miss: 13_000 + (12_000 << 2) = 61_000.
        InTreeHeurState::record_post_inc_dive_outcome(&mut st.post_inc_dive, 13_000, 300, false);
        assert_eq!(st.post_inc_dive.zero_yield, 1);
        assert_eq!(st.post_inc_dive.next_lp_iters, 61_000);
        assert!(!st.post_inc_dive_ready(60_999, 20, 0.10));
        assert!(st.post_inc_dive_ready(61_000, 20, 0.10));

        // Exceeding 2% slot cap blocks even past cooldown.
        st.post_inc_dive.lp_iters = 1_300;
        assert!(!st.post_inc_dive_ready(61_000, 20, 0.10));

        // Capped after POST_INC_DIVE_MAX_ZERO_YIELD_CALLS zero-yield calls with 0 hits.
        st.post_inc_dive.lp_iters = 100;
        st.post_inc_dive.calls = POST_INC_DIVE_MAX_ZERO_YIELD_CALLS;
        assert!(!st.post_inc_dive_ready(500_000, 100, 0.25));
    }
}
