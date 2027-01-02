//! Deterministic LP-iteration and node-milestone work scheduling for in-tree primal heuristics.
//!
//! Combines node-count milestones with LP-iteration delta triggers so slow-node
//! instances still invoke periodic primal recovery and improvement heuristics,
//! while enforcing strict aggregate (18%) and LNS (15%) LP-iteration work-ratio
//! caps so LP search is never starved.

use crate::budget::Budget;
use crate::lp::LpStatus;
use crate::presolve::{PresolveStatus, presolve_mip_with_options};
use crate::problem::MipProblem;
use crate::search::diving::DiveMode;
use crate::search::heuristics::verify_original_solution;
use crate::search::in_tree_heur::{budget_allows, tree_submip_req};
use crate::search::submip::{
    CompactSubMip, FixRateAdapter, SubMipBudgetMode, SubMipCaps, SubMipReq, try_rins_submip,
};
use crate::search::telemetry::{HeurRecordCtx, run_recorded_submip_heuristic};
use crate::search::types::{SearchConfig, SearchProblem, to_min_obj};
use crate::search::{TreeEnv, TreeState, run_branch_and_bound};
use crate::stats::{HeurOutcome, LpTelemetry, SolveStatus};
use crate::toggles::Component;
use crate::types::PrimalBound;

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
/// Base LP-iteration spacing for periodic slow-node LNS triggers.
pub(super) const LNS_BASE_LP_DELTA: u64 = 3_500;
/// Shortened LP-iteration cooldown after a strictly improving LNS call.
pub(super) const LNS_REWARD_LP_DELTA: u64 = 2_000;
/// Maximum LP-iteration backoff for consecutive zero-yield LNS calls.
pub(super) const LNS_MAX_BACKOFF_DELTA: u64 = 96_000;
/// Maximum LP-iteration cooldown for LNS calls during dual stagnation.
pub(super) const LNS_STAGNANT_MAX_COOLDOWN_DELTA: u64 = 20_000;
/// Tighter LP-iteration cooldown cap when dual is stagnant and LNS uses under half its cap.
pub(super) const LNS_STAGNANT_UNDER_CAP_COOLDOWN_DELTA: u64 = 10_000;
/// Base LP-iteration spacing for ongoing missing-feasible recovery.
pub(super) const MISSING_FEAS_BASE_LP_DELTA: u64 = 4_000;
/// Maximum LP-iteration backoff for consecutive zero-yield missing-feasible heuristic calls.
pub(super) const MISSING_FEAS_MAX_BACKOFF_DELTA: u64 = 24_000;

/// Rotating feasibility strategy dispatched while no incumbent is known.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MissingFeasKind {
    Dive,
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

#[inline]
pub(super) fn remaining_share_lp_iters(total: u64, used: u64, num: u64, den: u64) -> u64 {
    debug_assert!(num > 0 && num < den);
    let lhs = u128::from(num) * u128::from(total);
    let rhs = u128::from(den) * u128::from(used);
    if lhs <= rhs {
        return 0;
    }
    let rem = (lhs - rhs) / u128::from(den - num);
    u64::try_from(rem).unwrap_or(u64::MAX)
}

#[derive(Debug, Clone, Copy)]
struct MissingFeasSched {
    phase: u32,
    rounds: u32,
    last_lp_iters: u64,
    next_lp_iters: u64,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct IncWatermarks {
    pub(super) last_rins: Option<f64>,
    pub(super) last_polish: Option<f64>,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct HeurLpBase {
    pub(super) init: u64,
    pub(super) root: u64,
}

/// Deterministic scheduling, call-count, and work-budget state for in-tree heuristics.
#[derive(Debug, Clone)]
pub(super) struct InTreeHeurState {
    pub(super) lp_base: HeurLpBase,
    pub(super) round: HeurSlot,
    pub(super) rins_dive: HeurSlot,
    pub(super) rins_submip: HeurSlot,
    pub(super) crossover_calls: u32,
    pub(super) swap_polish_lp_iters: u64,
    pub(super) fj: HeurSlot,
    pub(super) rens: HeurSlot,
    pub(super) dive: HeurSlot,
    pub(super) inc: IncWatermarks,
    feas: MissingFeasSched,
    pub(super) rins_fix_adapter: FixRateAdapter,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LnsDualRegime {
    Moving,
    Stagnant,
    RootStagnant,
}

impl LnsDualRegime {
    #[inline]
    pub(super) const fn is_stagnant(self) -> bool {
        matches!(self, Self::Stagnant | Self::RootStagnant)
    }

    #[inline]
    pub(super) const fn is_root_stagnant(self) -> bool {
        matches!(self, Self::RootStagnant)
    }

    #[inline]
    pub(super) fn detect(
        dual_stagnant_nodes: u64,
        global_dual: f64,
        root_min_dual: f64,
        open_gap: f64,
    ) -> Self {
        if dual_stagnant_nodes < STAGNANT_LNS_MIN_NODES || open_gap <= STAGNANT_LNS_MIN_GAP {
            return Self::Moving;
        }
        let near_root = global_dual.is_finite()
            && root_min_dual.is_finite()
            && global_dual <= root_min_dual + 1e-5 * (1.0 + root_min_dual.abs());
        if near_root {
            Self::RootStagnant
        } else {
            Self::Stagnant
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LnsOutcome {
    Improved,
    NoImprove { skipped_trivial: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NodePace {
    Normal,
    Slow,
}

impl NodePace {
    #[inline]
    pub(super) const fn from_slow(slow: bool) -> Self {
        if slow { Self::Slow } else { Self::Normal }
    }
}

impl InTreeHeurState {
    pub(super) fn new(
        init_lp_iters: u64,
        root_lp_iters: u64,
        root_inc_min_obj: Option<f64>,
        rins_fix_adapter: FixRateAdapter,
    ) -> Self {
        Self {
            lp_base: HeurLpBase {
                init: init_lp_iters,
                root: root_lp_iters,
            },
            round: HeurSlot::with_next(init_lp_iters.saturating_add(1_500)),
            rins_dive: HeurSlot::with_next(init_lp_iters.saturating_add(4_000)),
            rins_submip: HeurSlot::with_next(init_lp_iters.saturating_add(LNS_BASE_LP_DELTA)),
            crossover_calls: 0,
            swap_polish_lp_iters: 0,
            fj: HeurSlot::with_next(init_lp_iters.saturating_add(4_000)),
            rens: HeurSlot::with_next(init_lp_iters.saturating_add(4_000)),
            dive: HeurSlot::with_next(init_lp_iters.saturating_add(2_500)),
            inc: IncWatermarks {
                last_rins: root_inc_min_obj,
                last_polish: root_inc_min_obj,
            },
            feas: MissingFeasSched {
                phase: 0,
                rounds: 0,
                last_lp_iters: init_lp_iters,
                next_lp_iters: init_lp_iters.saturating_add(2_500),
            },
            rins_fix_adapter,
        }
    }

    #[inline]
    pub(super) fn is_slow_node(&self, total_lp_iters: u64, nodes_processed: u64) -> bool {
        let search_lp = total_lp_iters.saturating_sub(self.lp_base.init);
        nodes_processed < 256 && search_lp >= nodes_processed.max(1).saturating_mul(600)
    }

    pub(super) fn total_heur_lp_iters(&self) -> u64 {
        [
            self.round.lp_iters,
            self.rins_dive.lp_iters,
            self.rins_submip.lp_iters,
            self.swap_polish_lp_iters,
            self.fj.lp_iters,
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

    #[inline]
    pub(super) fn remaining_global_heur_lp_iters(&self, total_lp_iters: u64) -> u64 {
        remaining_share_lp_iters(
            total_lp_iters,
            self.total_heur_lp_iters(),
            MAX_GLOBAL_HEUR_WORK_PCT,
            100,
        )
    }

    #[inline]
    pub(super) fn remaining_lns_lp_iters(&self, total_lp_iters: u64) -> u64 {
        remaining_share_lp_iters(total_lp_iters, self.lns_lp_iters(), MAX_LNS_WORK_PCT, 100)
            .min(self.remaining_global_heur_lp_iters(total_lp_iters))
    }

    #[inline]
    pub(super) const fn missing_feas_delta(rounds: u32) -> u64 {
        match rounds {
            0..=8 => MISSING_FEAS_BASE_LP_DELTA,
            9..=24 => 5_000,
            _ => 6_000,
        }
    }

    /// Returns `true` when the continuous work-bounded missing-feasible scheduler should fire.
    pub(super) fn missing_feas_ready(&self, total_lp_iters: u64, nodes_processed: u64) -> bool {
        let periodic_ms = matches!(nodes_processed, 2 | 8 | 24 | 64)
            || (nodes_processed > 64 && nodes_processed.is_multiple_of(64));
        self.within_global_work_cap(total_lp_iters, false)
            && (total_lp_iters >= self.feas.next_lp_iters
                || (periodic_ms && total_lp_iters >= self.feas.last_lp_iters.saturating_add(1_500)))
    }

    /// Adaptive `max_nodes` and budget mode for missing-feasible RENS sub-MIPs.
    ///
    /// Escalates up to `250` nodes once search has moved past initial nodes without
    /// an incumbent, while callers still enforce `remaining_global_heur_lp_iters` and `budget`.
    #[inline]
    pub(super) fn missing_feas_rens_budget(
        &self,
        total_lp_iters: u64,
        nodes_processed: u64,
    ) -> (u64, SubMipBudgetMode) {
        if nodes_processed < 64 && self.rens.calls < 2 {
            return (80, SubMipBudgetMode::Standard);
        }
        let rem = self.remaining_global_heur_lp_iters(total_lp_iters);
        let max_nodes = if nodes_processed >= 256 || self.rens.calls >= 4 {
            250
        } else {
            180
        };
        let mode = if rem >= 8_000 {
            SubMipBudgetMode::Expanded
        } else {
            SubMipBudgetMode::Standard
        };
        (max_nodes, mode)
    }

    /// Selects the next missing-feasible strategy in a deterministic 3-way rotation.
    #[inline]
    pub(super) fn missing_feas_kind(&self, offset: u32) -> MissingFeasKind {
        match self.feas.phase.wrapping_add(offset) % 3 {
            0 => MissingFeasKind::Dive,
            1 => MissingFeasKind::Rens,
            _ => MissingFeasKind::FeasJump,
        }
    }

    /// Continuously cycles diving modes (including coefficient-lock + vectorlength) without freezing.
    #[inline]
    pub(super) fn dive_mode_for_call(call_index: u32) -> DiveMode {
        const MODES: [DiveMode; 8] = [
            DiveMode::CoeffLock,
            DiveMode::VectorLength,
            DiveMode::Fractional,
            DiveMode::LockWeighted,
            DiveMode::ObjGuided,
            DiveMode::CoeffLock,
            DiveMode::UpBias,
            DiveMode::UpBiasSingle,
        ];
        MODES[(call_index as usize) % MODES.len()]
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
            slot.zero_yield = slot.zero_yield.saturating_add(1).min(7);
            let backoff = MISSING_FEAS_BASE_LP_DELTA
                .saturating_mul(1u64 << u32::from(slot.zero_yield.saturating_sub(1).min(6)))
                .min(MISSING_FEAS_MAX_BACKOFF_DELTA);
            slot.next_lp_iters = total_lp_iters.saturating_add(backoff);
        }
    }

    /// Advances the missing-feasible rotation and schedules the next deterministic LP-iter trigger.
    pub(super) fn record_missing_feas_round(&mut self, total_lp_iters: u64, phase_advance: u32) {
        self.feas.phase = self.feas.phase.wrapping_add(phase_advance.max(1));
        self.feas.rounds = self.feas.rounds.saturating_add(1);
        self.feas.last_lp_iters = total_lp_iters;
        let delta = Self::missing_feas_delta(self.feas.rounds);
        self.feas.next_lp_iters = total_lp_iters.saturating_add(delta);
    }

    /// Resets LNS zero-yield streaks when a strictly better incumbent arrives from any source.
    pub(super) fn sync_new_incumbent(&mut self, inc_min_obj: Option<f64>, total_lp_iters: u64) {
        if inc_min_obj.is_some() && inc_min_obj != self.inc.last_rins {
            self.inc.last_rins = inc_min_obj;
            self.rins_dive.zero_yield = 0;
            self.rins_submip.zero_yield = 0;
            let soon = total_lp_iters.saturating_add(LNS_BASE_LP_DELTA);
            self.rins_submip.next_lp_iters = self.rins_submip.next_lp_iters.min(soon);
            self.rins_fix_adapter.on_new_incumbent();
        }
    }

    /// Returns `true` when cumulative LNS LP iterations are below half of the allowed `15%` cap.
    #[inline]
    pub(super) fn lns_under_half_cap(&self, total_lp_iters: u64) -> bool {
        u128::from(self.lns_lp_iters()) * 200
            < u128::from(total_lp_iters) * u128::from(MAX_LNS_WORK_PCT)
    }

    /// State-aware LNS sub-MIP node limit and budget mode.
    ///
    /// Preserves the standard `90`-node budget on moving-dual trees so early calls do not
    /// drain the share cap, and escalates up to `300` nodes only when the dual bound is
    /// stagnant at `root_min_dual` while LNS share is below half of its `15%` cap.
    #[inline]
    pub(super) fn lns_submip_budget(
        &self,
        total_lp_iters: u64,
        regime: LnsDualRegime,
    ) -> (u64, SubMipBudgetMode) {
        let productive = self.rins_submip.is_productive();
        let under_half_cap = self.lns_under_half_cap(total_lp_iters);
        if regime.is_root_stagnant() && under_half_cap {
            return (300, SubMipBudgetMode::Expanded);
        }
        match (productive, regime.is_stagnant()) {
            (true, true) => (260, SubMipBudgetMode::Expanded),
            (false, true) => (200, SubMipBudgetMode::Expanded),
            (true, false) => (150, SubMipBudgetMode::Expanded),
            (false, false) => (90, SubMipBudgetMode::Standard),
        }
    }

    #[cfg(test)]
    pub(super) fn lns_ready(
        &self,
        total_lp_iters: u64,
        node_milestone: bool,
        slot: &HeurSlot,
        open_gap: f64,
        dual_stagnant_nodes: u64,
    ) -> bool {
        let regime =
            if dual_stagnant_nodes >= STAGNANT_LNS_MIN_NODES && open_gap > STAGNANT_LNS_MIN_GAP {
                LnsDualRegime::Stagnant
            } else {
                LnsDualRegime::Moving
            };
        self.lns_ready_for_regime(total_lp_iters, node_milestone, slot, open_gap, regime)
    }

    /// Returns `true` when an LNS slot (`rins_submip` / crossover) should run on this node.
    pub(super) fn lns_ready_for_regime(
        &self,
        total_lp_iters: u64,
        node_milestone: bool,
        slot: &HeurSlot,
        open_gap: f64,
        regime: LnsDualRegime,
    ) -> bool {
        if self.remaining_lns_lp_iters(total_lp_iters) == 0 {
            return false;
        }
        let stagnant_small_gap = regime.is_stagnant()
            && open_gap > STAGNANT_LNS_MIN_GAP
            && open_gap <= PERIODIC_LNS_GAP_THRESHOLD;
        let under_half_cap = self.lns_under_half_cap(total_lp_iters);
        let lp_due = total_lp_iters >= slot.next_lp_iters
            && (open_gap > PERIODIC_LNS_GAP_THRESHOLD
                || (slot.is_productive() && open_gap > 0.005)
                || stagnant_small_gap);
        let ms_unblocked = slot.zero_yield < 4 || (regime.is_root_stagnant() && under_half_cap);
        let ms_due = node_milestone && ms_unblocked && (open_gap > 0.005 || stagnant_small_gap);
        lp_due || ms_due
    }

    #[inline]
    pub(super) fn lns_cooldown(zero_yield: u8, outcome: LnsOutcome, pace: NodePace) -> u64 {
        if matches!(outcome, LnsOutcome::Improved) {
            LNS_REWARD_LP_DELTA
        } else {
            let base = match pace {
                NodePace::Slow => LNS_BASE_LP_DELTA,
                NodePace::Normal => 7_000,
            };
            base.saturating_mul(1u64 << u32::from(zero_yield.min(5)))
                .min(LNS_MAX_BACKOFF_DELTA)
        }
    }

    pub(super) fn record_lns_outcome(
        slot: &mut HeurSlot,
        total_lp_iters: u64,
        delta_lp: u64,
        outcome: LnsOutcome,
        pace: NodePace,
        dual_stagnant_nodes: u64,
        stagnant_cooldown_cap: u64,
    ) {
        slot.calls = slot.calls.saturating_add(1);
        slot.lp_iters = slot.lp_iters.saturating_add(delta_lp);
        match outcome {
            LnsOutcome::Improved => {
                slot.improved_calls = slot.improved_calls.saturating_add(1);
                slot.zero_yield = 0;
            }
            LnsOutcome::NoImprove { skipped_trivial } => {
                let bump = if skipped_trivial { 2 } else { 1 };
                slot.zero_yield = slot.zero_yield.saturating_add(bump).min(6);
            }
        }
        let stagnant_dual = dual_stagnant_nodes >= STAGNANT_LNS_MIN_NODES;
        let eff_pace = if stagnant_dual { NodePace::Slow } else { pace };
        let mut delta = Self::lns_cooldown(slot.zero_yield, outcome, eff_pace);
        if stagnant_dual && !matches!(outcome, LnsOutcome::Improved) {
            delta = delta.min(stagnant_cooldown_cap);
        }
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
        inc: IncState,
    ) -> bool {
        let (ratio_denom, allowance) = cap;
        (node_milestone || total_lp_iters >= slot.next_lp_iters)
            && self.within_global_work_cap(total_lp_iters, matches!(inc, IncState::Present))
            && slot.lp_iters.saturating_mul(ratio_denom) <= total_lp_iters.saturating_add(allowance)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum IncState {
    Missing,
    Present,
}

#[derive(Debug, Clone)]
pub(in crate::search) struct RawSubMipResult {
    pub(in crate::search) solution: Option<Vec<f64>>,
    pub(in crate::search) outcome: HeurOutcome,
    pub(in crate::search) termination: Option<SolveStatus>,
}

impl RawSubMipResult {
    #[inline]
    const fn none(termination: Option<SolveStatus>, outcome: HeurOutcome) -> Self {
        Self {
            solution: None,
            outcome,
            termination,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(in crate::search) enum SubMipOutcome {
    Skipped {
        outcome: HeurOutcome,
        fixing_rate_pct: Option<f64>,
    },
    PlainFeasible {
        solution: (f64, Vec<f64>),
    },
    Compact {
        solution: Option<(f64, Vec<f64>)>,
        outcome: HeurOutcome,
        termination: Option<SolveStatus>,
        fixing_rate_pct: Option<f64>,
        compact_vars: usize,
        compact_nnz: usize,
    },
}

impl SubMipOutcome {
    #[inline]
    pub(in crate::search) const fn skipped(
        outcome: HeurOutcome,
        fixing_rate_pct: Option<f64>,
    ) -> Self {
        Self::Skipped {
            outcome,
            fixing_rate_pct,
        }
    }

    #[inline]
    pub(in crate::search) const fn plain_feasible(solution: (f64, Vec<f64>)) -> Self {
        Self::PlainFeasible { solution }
    }

    #[inline]
    pub(in crate::search) const fn from_compact(
        solution: Option<(f64, Vec<f64>)>,
        raw_outcome: HeurOutcome,
        termination: Option<SolveStatus>,
        fixing_rate_pct: Option<f64>,
        compact_vars: usize,
        compact_nnz: usize,
    ) -> Self {
        let outcome = if solution.is_none()
            && matches!(
                raw_outcome,
                HeurOutcome::SubMipOptimalNoImprove | HeurOutcome::FeasibleNoImprove
            ) {
            HeurOutcome::NoSolution
        } else {
            raw_outcome
        };
        Self::Compact {
            solution,
            outcome,
            termination,
            fixing_rate_pct,
            compact_vars,
            compact_nnz,
        }
    }

    #[inline]
    pub(in crate::search) const fn outcome(&self) -> HeurOutcome {
        match *self {
            Self::Skipped { outcome, .. } | Self::Compact { outcome, .. } => outcome,
            Self::PlainFeasible { .. } => HeurOutcome::FeasibleNoImprove,
        }
    }

    #[inline]
    pub(in crate::search) const fn termination(&self) -> Option<SolveStatus> {
        match *self {
            Self::Compact { termination, .. } => termination,
            Self::Skipped { .. } | Self::PlainFeasible { .. } => None,
        }
    }

    #[cfg(test)]
    #[inline]
    pub(in crate::search) const fn fixing_rate_pct(&self) -> Option<f64> {
        match *self {
            Self::Skipped {
                fixing_rate_pct, ..
            }
            | Self::Compact {
                fixing_rate_pct, ..
            } => fixing_rate_pct,
            Self::PlainFeasible { .. } => None,
        }
    }

    #[cfg(test)]
    #[inline]
    pub(in crate::search) const fn compact_vars(&self) -> usize {
        match *self {
            Self::Compact { compact_vars, .. } => compact_vars,
            Self::Skipped { .. } | Self::PlainFeasible { .. } => 0,
        }
    }

    #[cfg(test)]
    #[inline]
    pub(in crate::search) const fn has_solution(&self) -> bool {
        match self {
            Self::PlainFeasible { .. } => true,
            Self::Compact { solution, .. } => solution.is_some(),
            Self::Skipped { .. } => false,
        }
    }

    #[cfg(test)]
    #[inline]
    pub(in crate::search) const fn solution(&self) -> Option<&(f64, Vec<f64>)> {
        match self {
            Self::PlainFeasible { solution } => Some(solution),
            Self::Compact { solution, .. } => solution.as_ref(),
            Self::Skipped { .. } => None,
        }
    }

    #[inline]
    pub(in crate::search) fn into_solution(self) -> Option<(f64, Vec<f64>)> {
        match self {
            Self::PlainFeasible { solution } => Some(solution),
            Self::Compact { solution, .. } => solution,
            Self::Skipped { .. } => None,
        }
    }
}

#[inline]
pub(in crate::search) fn fixing_rate_pct(fixed_cnt: usize, int_cnt: usize) -> Option<f64> {
    (int_cnt > 0).then(|| (fixed_cnt as f64) * 100.0 / (int_cnt as f64))
}

#[inline]
pub(in crate::search) const fn outcome_from_solve_status(
    status: SolveStatus,
    has_solution: bool,
) -> HeurOutcome {
    match (status, has_solution) {
        (SolveStatus::Optimal, true) => HeurOutcome::SubMipOptimalNoImprove,
        (SolveStatus::Infeasible, _) => HeurOutcome::Infeasible,
        (SolveStatus::WorkLimit, _) => HeurOutcome::WorkLimit,
        (SolveStatus::NodeLimit, _) => HeurOutcome::NodeLimit,
        (SolveStatus::IterationLimit, _) => HeurOutcome::LpIterLimit,
        (SolveStatus::TimeLimit | SolveStatus::Interrupted, _) => HeurOutcome::TimeLimit,
        (SolveStatus::Unbounded | SolveStatus::Unknown, true) => HeurOutcome::FeasibleNoImprove,
        (SolveStatus::Optimal | SolveStatus::Unbounded | SolveStatus::Unknown, false) => {
            HeurOutcome::NoSolution
        }
    }
}

#[inline]
pub(in crate::search) fn budget_skip_outcome(budget: Budget, lp_iters: u64) -> HeurOutcome {
    if budget.lp_iters_exceeded(lp_iters) {
        HeurOutcome::LpIterLimit
    } else if budget.is_work_exceeded() {
        HeurOutcome::WorkLimit
    } else {
        HeurOutcome::TimeLimit
    }
}

fn run_submip_bnb(
    req: &SubMipReq<'_>,
    sub_prob: &SearchProblem<'_>,
    sub_budget: Budget,
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> RawSubMipResult {
    let sub_cfg = SearchConfig {
        time_limit_s: sub_budget.remaining_secs(),
        seed: req.seed,
        threads: 1,
        verbosity: crate::search::SearchVerbosity::Quiet,
        enable_strong_branching: false,
        enable_heuristics: true,
        max_nodes: Some(req.max_nodes),
        role: crate::search::SearchRole::SubMip,
        toggles: req.toggles.without_tree_cuts(),
        lp_method: crate::lp::LpMethod::DualSimplex,
        lp_dualize: crate::lp::DualizePolicy::Auto,
        initial_primal_cutoff: req.primal_cutoff,
        capture: crate::replay::SnapshotCaptureConfig::default(),
    };
    let sub_out = run_branch_and_bound(sub_prob, &sub_cfg, None, sub_budget, Vec::new(), None);
    *lp_iters += sub_out.lp_iters;
    lp_tel.merge(&sub_out.telemetry.lp);
    let outcome = outcome_from_solve_status(sub_out.status, sub_out.solution.is_some());
    RawSubMipResult {
        solution: sub_out.solution,
        termination: Some(sub_out.status),
        outcome,
    }
}

fn presolve_submip(
    req: &SubMipReq<'_>,
    sub_mip: &MipProblem,
    sub_budget: Budget,
) -> crate::presolve::PresolveOutput {
    const LIGHT_DISABLE: [Component; 13] = [
        Component::Probing,
        Component::PairedProbe,
        Component::Sparsify,
        Component::DomCols,
        Component::RowEnum,
        Component::DisjSimplify,
        Component::IntegerDiv,
        Component::Gf2,
        Component::ParallelCols,
        Component::Cliques,
        Component::CliqueStrengthen,
        Component::Implications,
        Component::RowAggregation,
    ];
    let mut sub_toggles = req.toggles.clone();
    sub_toggles.disable(Component::BlockProjection);
    sub_toggles.disable(Component::AssignmentPricing);
    let light_pre = sub_mip.num_vars() > 4_000;
    let disable_list: &[Component] = if light_pre {
        &LIGHT_DISABLE
    } else if sub_mip.num_vars() > 500 {
        &[Component::Probing]
    } else {
        &[]
    };
    for &c in disable_list {
        sub_toggles.disable(c);
    }
    let pre_budget = if light_pre {
        sub_budget.sub_budget_with_work(f64::INFINITY, 6_000_000)
    } else {
        sub_budget
    };
    presolve_mip_with_options(sub_mip, None, pre_budget, &sub_toggles)
}

pub(in crate::search) fn solve_submip_raw(
    req: &SubMipReq<'_>,
    sub_mip: &MipProblem,
    caps: SubMipCaps,
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> RawSubMipResult {
    let eff_lp_cap = [
        caps.local_lp_iter_cap,
        req.max_lp_iters,
        req.budget
            .lp_iter_limit()
            .map(|glob| glob.saturating_sub(*lp_iters)),
    ]
    .into_iter()
    .flatten()
    .min();
    if eff_lp_cap == Some(0) {
        return RawSubMipResult::none(None, HeurOutcome::LpIterLimit);
    }
    let sub_budget = Budget::from_config(
        req.budget.is_deterministic(),
        req.budget.remaining_secs(),
        Some(req.max_nodes),
        eff_lp_cap,
    )
    .with_work_limit(req.budget.work_limit())
    .with_clock_scale(req.budget.clock_scale());

    let sub_pre = presolve_submip(req, sub_mip, sub_budget);
    match sub_pre.status {
        PresolveStatus::Infeasible => {
            RawSubMipResult::none(Some(SolveStatus::Infeasible), HeurOutcome::Infeasible)
        }
        PresolveStatus::Solved => {
            let Some(sol) = sub_pre.fixed_solution else {
                return RawSubMipResult::none(None, HeurOutcome::NoSolution);
            };
            if let Some(cutoff) = req.primal_cutoff {
                let cut_min = to_min_obj(sub_mip.obj_sense, cutoff);
                let sol_min = to_min_obj(sub_mip.obj_sense, sub_mip.eval_obj(&sol));
                if PrimalBound::CutoffOnly(cut_min).cutoff_rejects_candidate(sol_min) {
                    return RawSubMipResult::none(
                        Some(SolveStatus::Infeasible),
                        HeurOutcome::Infeasible,
                    );
                }
            }
            RawSubMipResult {
                solution: Some(sol),
                termination: Some(SolveStatus::Optimal),
                outcome: HeurOutcome::SubMipOptimalNoImprove,
            }
        }
        PresolveStatus::Reduced => {
            if sub_pre.reduced.num_vars() > caps.max_vars
                || sub_pre.reduced.num_rows() > caps.max_rows
            {
                return RawSubMipResult::none(None, HeurOutcome::CompactCapExceeded);
            }
            let sub_prob = SearchProblem {
                orig: sub_mip,
                reduced: &sub_pre.reduced,
                map: &sub_pre.map,
                initial_conflicts: &sub_pre.binary_conflicts,
                block_proj_cert: None,
            };
            run_submip_bnb(req, &sub_prob, sub_budget, lp_iters, lp_tel)
        }
    }
}

pub(in crate::search) fn solve_compact_submip(
    req: &SubMipReq<'_>,
    compact: &CompactSubMip,
    caps: SubMipCaps,
    fix_pct: Option<f64>,
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> SubMipOutcome {
    let raw = solve_submip_raw(req, &compact.mip, caps, lp_iters, lp_tel);
    let sol = raw.solution.and_then(|sub_sol| {
        let orig_sol = req.map.try_unmap_solution(&compact.expand(&sub_sol)).ok()?;
        verify_original_solution(req.orig_problem, &orig_sol).map(|obj| (obj, orig_sol))
    });
    SubMipOutcome::from_compact(
        sol,
        raw.outcome,
        raw.termination,
        fix_pct,
        compact.mip.num_vars(),
        compact.mip.num_nnz(),
    )
}

pub(in crate::search) fn maybe_run_parallel_rins(env: &TreeEnv<'_>, st: &mut TreeState<'_, '_>) {
    let Some(next_rins_nodes) = st.exec.parallel().map(|p| p.next_rins_nodes) else {
        return;
    };
    if !env.config.enable_heuristics
        || !env.config.allows_submip()
        || st.ctrl.nodes_processed < next_rins_nodes
    {
        return;
    }
    let Some(inc_sol) = st.inc.clone_orig_sol() else {
        return;
    };
    st.exec
        .with_parallel_mut(|p| p.next_rins_nodes = p.next_rins_nodes.saturating_mul(2));
    if !budget_allows(env, st) || !env.config.toggles.is_enabled(Component::RinsSubmip) {
        return;
    }
    let Some(top) = st.ctrl.open_nodes.peek().cloned() else {
        return;
    };
    if !st.inc.has_verified_solution() || st.inc.bound_fathoms(top.dual_bound) {
        return;
    }
    let Some((r_sol, r_lb, r_ub)) = st.solve_top_node_lp_for_rins(env, &top) else {
        return;
    };
    if r_sol.status != LpStatus::Optimal || env.budget.lp_iters_exceeded(st.metrics.lp_iters) {
        return;
    }
    st.maybe_capture_lns_snapshot(env, top.id, top.depth, top.dual_bound, &r_sol.primal);
    let rins_budget = match env.budget.lp_iter_limit() {
        Some(lim) => {
            let rem_iters = lim.saturating_sub(st.metrics.lp_iters);
            if rem_iters == 0 {
                return;
            }
            env.budget
                .sub_budget_with_lp_limit(f64::INFINITY, st.metrics.lp_iters, rem_iters)
        }
        None => env.budget.sub_budget(f64::INFINITY),
    };
    let mut sub_lp = LpTelemetry::default();
    let min_d = st.current_dual_bound(None);
    let hctx = HeurRecordCtx::tree(
        st.inc.orig_obj(),
        min_d.is_finite().then(|| st.lp().to_orig_obj(min_d)),
        st.ctrl.pruned_tree_weight,
    );
    let primal_cutoff = st.inc.orig_obj();
    let seed = env.config.seed.wrapping_add(st.ctrl.nodes_processed + 777);
    run_recorded_submip_heuristic(
        Component::RinsSubmip,
        true,
        hctx,
        &mut st.metrics,
        |iters| {
            let req = tree_submip_req(
                env,
                (&st.model.reduced, &st.model.map, st.heur.lp_base.root),
                (&r_lb, &r_ub),
                &r_sol,
                (60, None, SubMipBudgetMode::Standard, rins_budget, seed),
                primal_cutoff,
            );
            try_rins_submip(&req, &inc_sol, iters, &mut sub_lp)
        },
        |sol| {
            st.inc.try_accept_obj(
                env.orig_problem,
                sol,
                top.id,
                "tree:rins_submip",
                env.budget,
                st.trace,
            )
        },
    );
    st.fathom_unresolved_nodes();
    st.metrics.telemetry.lp.merge(&sub_lp);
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
        assert_eq!(
            st.remaining_lns_lp_iters(14_000),
            0,
            "LNS 15% work-ratio cap must block LNS above 15%"
        );
        assert!(
            !st.work_ok(9_000, true, &st.rins_submip, (10, 2_000), IncState::Present),
            "even node milestones must be blocked when work-ratio cap is exceeded"
        );
        assert!(st.within_global_work_cap(25_000, true));
        assert!(st.remaining_lns_lp_iters(25_000) > 0);
        assert!(st.lns_ready(25_000, false, &st.rins_submip, 0.10, 0));
    }

    #[test]
    fn missing_feasible_scheduler_continues_past_20_calls_under_18pct_work_cap() {
        let mut st = InTreeHeurState::new(1_000, 1_000, None, FixRateAdapter::default());
        let mut total_lp = 1_000u64;
        let mut fired = 0u32;
        let mut saw_kinds = [false; 3];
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
                    MissingFeasKind::Rens => {
                        st.rens.calls += 1;
                        st.rens.lp_iters += 600;
                        1
                    }
                    MissingFeasKind::FeasJump => {
                        st.fj.calls += 1;
                        2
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
            "all 3 feasibility strategies must rotate: {saw_kinds:?}"
        );
        assert!(
            saw_modes.iter().all(|&s| s),
            "all diving modes including coeff-lock must rotate: {saw_modes:?}"
        );

        // Once heuristic work exceeds 18%, scheduler must block until LP search catches up.
        st.rens.lp_iters = total_lp;
        assert!(!st.missing_feas_ready(total_lp + 100_000, 999));
    }

    #[test]
    fn productive_lns_resets_cooldown_while_zero_yield_backs_off_smoothly() {
        let mut st = InTreeHeurState::new(10_000, 10_000, Some(100.0), FixRateAdapter::default());
        // Consecutive zero-yield calls back off smoothly on slow nodes: 7k -> 14k -> 28k -> 56k -> 96k.
        InTreeHeurState::record_lns_outcome(
            &mut st.rins_submip,
            15_000,
            400,
            LnsOutcome::NoImprove {
                skipped_trivial: false,
            },
            NodePace::Slow,
            0,
            LNS_STAGNANT_MAX_COOLDOWN_DELTA,
        );
        assert_eq!(st.rins_submip.zero_yield, 1);
        assert_eq!(st.rins_submip.next_lp_iters, 22_000);

        InTreeHeurState::record_lns_outcome(
            &mut st.rins_submip,
            22_000,
            400,
            LnsOutcome::NoImprove {
                skipped_trivial: false,
            },
            NodePace::Slow,
            0,
            LNS_STAGNANT_MAX_COOLDOWN_DELTA,
        );
        assert_eq!(st.rins_submip.zero_yield, 2);
        assert_eq!(st.rins_submip.next_lp_iters, 36_000);

        InTreeHeurState::record_lns_outcome(
            &mut st.rins_submip,
            36_000,
            400,
            LnsOutcome::NoImprove {
                skipped_trivial: false,
            },
            NodePace::Slow,
            0,
            LNS_STAGNANT_MAX_COOLDOWN_DELTA,
        );
        assert_eq!(st.rins_submip.zero_yield, 3);
        assert_eq!(st.rins_submip.next_lp_iters, 64_000);

        // Strict improvement resets zero_yield and shortens cooldown to 2_000 LP iters!
        InTreeHeurState::record_lns_outcome(
            &mut st.rins_submip,
            64_000,
            500,
            LnsOutcome::Improved,
            NodePace::Slow,
            0,
            LNS_STAGNANT_MAX_COOLDOWN_DELTA,
        );
        assert_eq!(st.rins_submip.zero_yield, 0);
        assert!(st.rins_submip.is_productive());
        assert_eq!(st.rins_submip.next_lp_iters, 66_000);
        assert!(!st.lns_ready(65_999, false, &st.rins_submip, 0.15, 0));
        assert!(st.lns_ready(66_000, false, &st.rins_submip, 0.15, 0));
    }

    #[test]
    fn remaining_share_lp_iters_is_exact_tight_and_overflow_safe() {
        assert_eq!(remaining_share_lp_iters(0, 0, 15, 100), 0);
        assert_eq!(remaining_share_lp_iters(100, 15, 15, 100), 0);
        assert_eq!(remaining_share_lp_iters(100, 20, 15, 100), 0);

        for (total, used, num, den) in [
            (10_000u64, 0u64, 15u64, 100u64),
            (10_000, 1_000, 15, 100),
            (4_500, 200, 15, 100),
            (10_000, 1_500, 18, 100),
            (100, 14, 15, 100),
            (u64::MAX / 2, 0, 15, 100),
        ] {
            let delta = remaining_share_lp_iters(total, used, num, den);
            assert!(
                u128::from(used + delta) * u128::from(den)
                    <= u128::from(total + delta) * u128::from(num),
                "delta={delta} must satisfy cap for total={total}, used={used}, {num}/{den}"
            );
            assert!(
                u128::from(used + delta + 1) * u128::from(den)
                    > u128::from(total + delta + 1) * u128::from(num),
                "delta+1 must exceed cap for total={total}, used={used}, {num}/{den}"
            );
        }

        let mut st = InTreeHeurState::new(0, 0, Some(10.0), FixRateAdapter::default());
        st.rins_submip.lp_iters = 500;
        st.dive.lp_iters = 1_200;
        assert_eq!(st.remaining_global_heur_lp_iters(10_000), 121);
        assert_eq!(st.remaining_lns_lp_iters(10_000), 121);
    }

    #[test]
    fn stagnant_dual_caps_lns_cooldown_while_non_stagnant_backs_off() {
        let mut moving = HeurSlot::default();
        let mut stag = HeurSlot::default();
        for step in 0..5u64 {
            let cur_lp = (step + 1) * 100_000;
            InTreeHeurState::record_lns_outcome(
                &mut moving,
                cur_lp,
                500,
                LnsOutcome::NoImprove {
                    skipped_trivial: false,
                },
                NodePace::Normal,
                0,
                LNS_STAGNANT_MAX_COOLDOWN_DELTA,
            );
            InTreeHeurState::record_lns_outcome(
                &mut stag,
                cur_lp,
                500,
                LnsOutcome::NoImprove {
                    skipped_trivial: false,
                },
                NodePace::Normal,
                STAGNANT_LNS_MIN_NODES,
                LNS_STAGNANT_MAX_COOLDOWN_DELTA,
            );
        }
        assert_eq!(moving.next_lp_iters - 500_000, LNS_MAX_BACKOFF_DELTA);
        assert_eq!(stag.next_lp_iters - 500_000, 20_000);
    }

    #[test]
    fn missing_feas_slot_backoff_caps_at_24k_and_resets_on_improvement() {
        let mut slot = HeurSlot::default();
        let expected_deltas = [
            4_000u64, 8_000, 16_000, 24_000, 24_000, 24_000, 24_000, 24_000,
        ];
        let mut cur_lp = 10_000u64;
        for (i, &exp) in expected_deltas.iter().enumerate() {
            InTreeHeurState::record_missing_feas_slot_outcome(&mut slot, cur_lp, false);
            assert_eq!(slot.zero_yield, ((i + 1).min(7)) as u8);
            assert_eq!(slot.next_lp_iters - cur_lp, exp);
            assert!(slot.next_lp_iters - cur_lp <= MISSING_FEAS_MAX_BACKOFF_DELTA);
            if slot.zero_yield >= 2 {
                assert!(!InTreeHeurState::missing_feas_slot_ready(
                    &slot,
                    slot.next_lp_iters - 1
                ));
                assert!(InTreeHeurState::missing_feas_slot_ready(
                    &slot,
                    slot.next_lp_iters
                ));
            }
            cur_lp = slot.next_lp_iters;
        }
        InTreeHeurState::record_missing_feas_slot_outcome(&mut slot, cur_lp, true);
        assert_eq!(slot.zero_yield, 0);
        assert_eq!(slot.improved_calls, 1);
        assert_eq!(slot.next_lp_iters, cur_lp);
        assert!(InTreeHeurState::missing_feas_slot_ready(&slot, cur_lp));
    }

    #[test]
    fn missing_feas_rens_budget_and_milestones_lift_starvation_under_work_cap() {
        let mut st = InTreeHeurState::new(1_000, 1_000, None, FixRateAdapter::default());
        assert_eq!(
            st.missing_feas_rens_budget(20_000, 10),
            (80, SubMipBudgetMode::Standard)
        );
        assert_eq!(
            st.missing_feas_rens_budget(100_000, 64),
            (180, SubMipBudgetMode::Expanded)
        );
        assert_eq!(
            st.missing_feas_rens_budget(100_000, 256),
            (250, SubMipBudgetMode::Expanded)
        );
        // Periodic node-64 milestones trigger past initial nodes when LP headroom permits.
        st.record_missing_feas_round(10_000, 1);
        assert!(st.missing_feas_ready(11_500, 128));
        assert!(!st.missing_feas_ready(11_500, 129));
        // Tight global heuristic headroom stays strictly bounded by 18% cap.
        st.rens.lp_iters = 17_500;
        assert_eq!(
            st.missing_feas_rens_budget(100_000, 256),
            (250, SubMipBudgetMode::Standard)
        );
        st.rens.lp_iters = 18_500;
        assert!(!st.missing_feas_ready(100_000, 128));
    }

    #[test]
    fn state_aware_lns_lifts_root_stagnation_starvation_while_preserving_work_caps() {
        let mut st = InTreeHeurState::new(1_000, 1_000, Some(100.0), FixRateAdapter::default());
        assert_eq!(
            LnsDualRegime::detect(4, 50.0, 50.0, 0.20),
            LnsDualRegime::Moving
        );
        assert_eq!(
            LnsDualRegime::detect(STAGNANT_LNS_MIN_NODES, 50.0, 50.0, 0.20),
            LnsDualRegime::RootStagnant
        );
        assert_eq!(
            LnsDualRegime::detect(STAGNANT_LNS_MIN_NODES, 55.0, 50.0, 0.20),
            LnsDualRegime::Stagnant
        );

        let total_lp = 100_000u64;
        assert_eq!(
            st.lns_submip_budget(total_lp, LnsDualRegime::Moving),
            (90, SubMipBudgetMode::Standard)
        );
        st.rins_submip.lp_iters = 5_000; // 5% < 7.5% (half of 15% cap)
        assert!(st.lns_under_half_cap(total_lp));
        assert_eq!(
            st.lns_submip_budget(total_lp, LnsDualRegime::RootStagnant),
            (300, SubMipBudgetMode::Expanded)
        );
        // Milestones stay unblocked under half cap even after zero_yield >= 4.
        st.rins_submip.zero_yield = 5;
        st.rins_submip.next_lp_iters = total_lp + 50_000;
        assert!(st.lns_ready_for_regime(
            total_lp,
            true,
            &st.rins_submip,
            0.05,
            LnsDualRegime::RootStagnant,
        ));

        // Above half cap, escalation moderates and strict 15% cap still hard-blocks.
        st.rins_submip.lp_iters = 8_000;
        assert!(!st.lns_under_half_cap(total_lp));
        assert_eq!(
            st.lns_submip_budget(total_lp, LnsDualRegime::RootStagnant),
            (200, SubMipBudgetMode::Expanded)
        );
        st.rins_submip.lp_iters = 15_000;
        assert_eq!(st.remaining_lns_lp_iters(total_lp), 0);
        assert!(!st.lns_ready_for_regime(
            total_lp,
            true,
            &st.rins_submip,
            0.10,
            LnsDualRegime::RootStagnant,
        ));
    }

    #[test]
    fn outcome_from_solve_status_maps_all_submip_statuses() {
        assert_eq!(
            outcome_from_solve_status(SolveStatus::Infeasible, false),
            HeurOutcome::Infeasible
        );
        assert_eq!(
            outcome_from_solve_status(SolveStatus::Optimal, true),
            HeurOutcome::SubMipOptimalNoImprove
        );
        assert_eq!(
            outcome_from_solve_status(SolveStatus::Optimal, false),
            HeurOutcome::NoSolution
        );
        assert_eq!(
            outcome_from_solve_status(SolveStatus::NodeLimit, false),
            HeurOutcome::NodeLimit
        );
        assert_eq!(
            outcome_from_solve_status(SolveStatus::NodeLimit, true),
            HeurOutcome::NodeLimit
        );
        assert_eq!(
            outcome_from_solve_status(SolveStatus::WorkLimit, false),
            HeurOutcome::WorkLimit
        );
        assert_eq!(
            outcome_from_solve_status(SolveStatus::IterationLimit, false),
            HeurOutcome::LpIterLimit
        );
        assert_eq!(
            outcome_from_solve_status(SolveStatus::TimeLimit, false),
            HeurOutcome::TimeLimit
        );
        assert_eq!(
            outcome_from_solve_status(SolveStatus::Unknown, true),
            HeurOutcome::FeasibleNoImprove
        );
        assert_eq!(
            outcome_from_solve_status(SolveStatus::Unknown, false),
            HeurOutcome::NoSolution
        );
    }

    #[test]
    fn submip_raw_distinguishes_infeasible_cap_and_optimal() {
        use crate::index::ColIdx;
        use crate::presolve::PresolveMap;
        use crate::problem::{ConstraintRow, ObjSense, RowSense, VarType, Variable};
        use crate::toggles::SolverToggles;

        let make_vars = |n: usize| -> Vec<Variable> {
            (0..n)
                .map(|j| Variable {
                    name: format!("x{j}"),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -((j as f64) + 1.0),
                })
                .collect()
        };
        let prob = MipProblem::new(
            "submip_outcome_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            make_vars(4),
            vec![ConstraintRow {
                name: "cap".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: (0..4).map(|j| ColIdx(j as u32)).collect(),
                vals: vec![1.0; 4],
            }],
        );
        let infeas_prob = MipProblem::new(
            "submip_infeas".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            make_vars(2),
            vec![
                ConstraintRow {
                    name: "lo".into(),
                    sense: RowSense::Ge,
                    lhs: 2.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "hi".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
            ],
        );
        let map = PresolveMap {
            orig_num_vars: 4,
            reduced_to_orig: vec![0, 1, 2, 3],
            fixed_values: vec![None; 4],
            postsolve_ops: Vec::new(),
        };
        let (lb, ub, lp_primal) = (vec![0.0; 4], vec![1.0; 4], vec![0.5; 4]);
        let toggles = SolverToggles::default();
        let req = SubMipReq {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            cur_lb: &lb,
            cur_ub: &ub,
            lp_primal: &lp_primal,
            lp_reduced_costs: None,
            max_nodes: 20,
            max_lp_iters: None,
            budget_mode: SubMipBudgetMode::Standard,
            budget: Budget::deterministic(Some(20), Some(1_000)),
            seed: 42,
            toggles: &toggles,
            root_lp_iters: 0,
            primal_cutoff: None,
        };
        let (mut iters, mut tel) = (0u64, LpTelemetry::default());
        let caps_ok = SubMipCaps {
            max_vars: 100,
            max_rows: 100,
            local_lp_iter_cap: Some(500),
        };
        let res_infeas = solve_submip_raw(&req, &infeas_prob, caps_ok, &mut iters, &mut tel);
        assert_eq!(res_infeas.outcome, HeurOutcome::Infeasible);
        assert!(res_infeas.solution.is_none());

        let caps_tiny = SubMipCaps {
            max_vars: 1,
            max_rows: 1,
            local_lp_iter_cap: Some(500),
        };
        let res_cap = solve_submip_raw(&req, &prob, caps_tiny, &mut iters, &mut tel);
        assert_eq!(res_cap.outcome, HeurOutcome::CompactCapExceeded);

        let res_opt = solve_submip_raw(&req, &prob, caps_ok, &mut iters, &mut tel);
        assert_eq!(res_opt.outcome, HeurOutcome::SubMipOptimalNoImprove);
        assert!(res_opt.solution.is_some());
    }

    #[test]
    fn submip_primal_cutoff_fathoms_non_improving_and_keeps_improving() {
        use crate::index::ColIdx;
        use crate::presolve::PresolveMap;
        use crate::problem::{ConstraintRow, ObjSense, RowSense, VarType, Variable};
        use crate::toggles::SolverToggles;

        let vars: Vec<Variable> = (0..4u32)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -(f64::from(j) + 1.0),
            })
            .collect();
        let prob = MipProblem::new(
            "submip_cutoff_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            vec![ConstraintRow {
                name: "cap".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: (0..4).map(|j| ColIdx(j as u32)).collect(),
                vals: vec![1.0; 4],
            }],
        );
        let map = PresolveMap {
            orig_num_vars: 4,
            reduced_to_orig: vec![0, 1, 2, 3],
            fixed_values: vec![None; 4],
            postsolve_ops: Vec::new(),
        };
        let (lb, ub, lp_primal) = (vec![0.0; 4], vec![1.0; 4], vec![0.5; 4]);
        let toggles = SolverToggles::default();
        let base_req = SubMipReq {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            cur_lb: &lb,
            cur_ub: &ub,
            lp_primal: &lp_primal,
            lp_reduced_costs: None,
            max_nodes: 20,
            max_lp_iters: None,
            budget_mode: SubMipBudgetMode::Standard,
            budget: Budget::deterministic(Some(20), Some(1_000)),
            seed: 42,
            toggles: &toggles,
            root_lp_iters: 0,
            primal_cutoff: None,
        };
        let caps_ok = SubMipCaps {
            max_vars: 100,
            max_rows: 100,
            local_lp_iter_cap: Some(500),
        };
        let (mut iters, mut tel) = (0u64, LpTelemetry::default());

        let req_tight_cut = SubMipReq {
            primal_cutoff: Some(-7.0),
            ..base_req
        };
        let res_cut = solve_submip_raw(&req_tight_cut, &prob, caps_ok, &mut iters, &mut tel);
        assert_eq!(res_cut.outcome, HeurOutcome::Infeasible);
        assert!(res_cut.solution.is_none());

        let req_loose_cut = SubMipReq {
            primal_cutoff: Some(-6.0),
            ..base_req
        };
        let res_imp = solve_submip_raw(&req_loose_cut, &prob, caps_ok, &mut iters, &mut tel);
        assert!(res_imp.solution.is_some());
        if let Some(sol) = res_imp.solution {
            assert!((prob.eval_obj(&sol) - (-7.0)).abs() <= 1e-6);
        }
    }

    #[test]
    fn recorded_submip_tallies_outcomes_and_caps_heur_calls() {
        use crate::search::telemetry::SearchMetrics;
        use crate::stats::{HeurPhase, MAX_HEUR_CALL_RECORDS};

        let mut metrics = SearchMetrics::start();
        let hctx = HeurRecordCtx::root(HeurPhase::RootPostCut, Some(-7.0), Some(-8.0));
        let sol_vec = vec![0.0, 0.0, 1.0, 1.0];
        let imp_false = run_recorded_submip_heuristic(
            Component::RinsSubmip,
            true,
            hctx,
            &mut metrics,
            |_| {
                SubMipOutcome::from_compact(
                    Some((-7.0, sol_vec.clone())),
                    HeurOutcome::SubMipOptimalNoImprove,
                    Some(SolveStatus::Optimal),
                    Some(50.0),
                    4,
                    4,
                )
            },
            |_| None,
        );
        assert!(!imp_false);
        let imp_true = run_recorded_submip_heuristic(
            Component::RinsSubmip,
            true,
            hctx,
            &mut metrics,
            |_| {
                SubMipOutcome::from_compact(
                    Some((-7.0, sol_vec.clone())),
                    HeurOutcome::SubMipOptimalNoImprove,
                    Some(SolveStatus::Optimal),
                    Some(50.0),
                    4,
                    4,
                )
            },
            |_| Some(-7.0),
        );
        assert!(imp_true);
        assert_eq!(
            metrics.telemetry.heur_calls[1].termination,
            Some(SolveStatus::Optimal)
        );

        let hs = metrics
            .telemetry
            .heuristics
            .get(Component::RinsSubmip.as_str());
        assert!(hs.is_some());
        if let Some(hs) = hs {
            assert_eq!(hs.calls, 2);
            assert_eq!(hs.feasible, 2);
            assert_eq!(hs.improved, 1);
            assert_eq!(
                hs.outcomes.get(&HeurOutcome::SubMipOptimalNoImprove),
                Some(&1)
            );
            assert_eq!(hs.outcomes.get(&HeurOutcome::Improved), Some(&1));
        }
        assert_eq!(metrics.telemetry.heur_calls.len(), 2);
        assert_eq!(
            metrics.telemetry.heur_calls[0].outcome,
            HeurOutcome::SubMipOptimalNoImprove
        );
        assert_eq!(
            metrics.telemetry.heur_calls[1].outcome,
            HeurOutcome::Improved
        );

        for _ in 0..(MAX_HEUR_CALL_RECORDS + 20) {
            run_recorded_submip_heuristic(
                Component::Rens,
                true,
                hctx,
                &mut metrics,
                |_| SubMipOutcome::skipped(HeurOutcome::WorkLimit, None),
                |_| None,
            );
        }
        assert_eq!(metrics.telemetry.heur_calls.len(), MAX_HEUR_CALL_RECORDS);
        assert_eq!(
            metrics
                .telemetry
                .heuristics
                .get(Component::Rens.as_str())
                .map(|h| (h.calls, h.outcomes.get(&HeurOutcome::WorkLimit).copied())),
            Some((
                (MAX_HEUR_CALL_RECORDS + 20) as u64,
                Some((MAX_HEUR_CALL_RECORDS + 20) as u64)
            ))
        );
    }
}
