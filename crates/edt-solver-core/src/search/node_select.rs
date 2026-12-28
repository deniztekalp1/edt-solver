//! Adaptive deterministic node selection and dual-bound stagnation tracking.
//!
//! All transitions are pure functions of deterministic search counters, incumbent
//! objective, and certified dual bounds (never wall-clock time).

use crate::search::types::{SearchNode, gap_closed};
use crate::search::{MAX_PLUNGE_DEPTH, TreeState};

/// Processed nodes without strict dual improvement before flat-dual plunging unlocks.
pub(super) const FLAT_DUAL_STAGNANT_NODES: u64 = 32;
/// Deeper plunge depth temporarily allowed during flat-dual plunge windows.
pub(super) const FLAT_DUAL_PLUNGE_DEPTH: u32 = 8;
/// Cycle length (in processed nodes) for flat-dual plunging vs best-bound scanning.
pub(super) const FLAT_DUAL_PLUNGE_CYCLE: u64 = 16;
/// Number of nodes per cycle devoted to deeper plunging when dual bound is flat.
pub(super) const FLAT_DUAL_PLUNGE_WINDOW: u64 = 8;

/// Tracks how many processed nodes have elapsed since the certified global dual bound
/// strictly improved (within `1e-6 * (1 + |db|)`).
#[derive(Debug, Clone)]
pub(super) struct DualStagnationTracker {
    best_dual: f64,
    last_improve_nodes: u64,
}

impl DualStagnationTracker {
    #[inline]
    pub(super) const fn new(initial_dual: f64, nodes_processed: u64) -> Self {
        Self {
            best_dual: initial_dual,
            last_improve_nodes: nodes_processed,
        }
    }

    #[inline]
    pub(super) fn observe(&mut self, cur_dual: f64, nodes_processed: u64) {
        if !cur_dual.is_finite() {
            return;
        }
        if !self.best_dual.is_finite() {
            self.best_dual = cur_dual;
            self.last_improve_nodes = nodes_processed;
            return;
        }
        let tol = 1e-6 * (1.0 + self.best_dual.abs());
        if cur_dual > self.best_dual + tol {
            self.best_dual = cur_dual;
            self.last_improve_nodes = nodes_processed;
        }
    }

    #[inline]
    pub(super) const fn stagnant_nodes(&self, nodes_processed: u64) -> u64 {
        nodes_processed.saturating_sub(self.last_improve_nodes)
    }
}

/// Deterministic adaptive node-selection regime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NodeSelectionMode {
    /// No feasible solution yet: deeper best-estimate plunging with periodic best-bound every 16 nodes.
    FeasibilitySeeking,
    /// Incumbent exists with relative gap > 5%: balanced hybrid plunging + best-bound.
    HybridBalanced,
    /// Incumbent exists with 2% < relative gap <= 5%: short plunges with strong best-bound bias.
    ProofClosing,
    /// Incumbent exists with relative gap <= 2%: best-bound with short frontier plunging to reuse LU factors.
    PureBestBound,
}

/// Deterministic relative gap `max(0, inc - dual) / max(|inc|, |dual|, 1)` in minimization space.
#[inline]
pub(super) fn relative_gap(inc_min: f64, dual_min: f64) -> f64 {
    if !inc_min.is_finite() || !dual_min.is_finite() {
        return f64::INFINITY;
    }
    let diff = (inc_min - dual_min).max(0.0);
    let denom = inc_min.abs().max(dual_min.abs()).max(1.0);
    diff / denom
}

/// Selects the deterministic node-selection regime from current incumbent and global dual bound.
#[inline]
pub(super) fn select_node_mode(inc_min_obj: Option<f64>, cur_dual: f64) -> NodeSelectionMode {
    let Some(inc) = inc_min_obj else {
        return NodeSelectionMode::FeasibilitySeeking;
    };
    let gap = relative_gap(inc, cur_dual);
    if gap <= 0.02 {
        NodeSelectionMode::PureBestBound
    } else if gap <= 0.05 {
        NodeSelectionMode::ProofClosing
    } else {
        NodeSelectionMode::HybridBalanced
    }
}

/// Maximum consecutive plunge steps allowed under `mode` when dual bound is moving.
#[inline]
pub(super) const fn max_plunge_depth_for_mode(mode: NodeSelectionMode) -> u32 {
    match mode {
        NodeSelectionMode::FeasibilitySeeking => MAX_PLUNGE_DEPTH + 4,
        NodeSelectionMode::HybridBalanced => MAX_PLUNGE_DEPTH,
        NodeSelectionMode::ProofClosing => 3,
        NodeSelectionMode::PureBestBound => 2,
    }
}

/// Returns `true` when the serial loop should interrupt plunging and pop the global best-bound node.
#[inline]
pub(super) const fn should_force_best_bound(mode: NodeSelectionMode, nodes_processed: u64) -> bool {
    match mode {
        NodeSelectionMode::PureBestBound => nodes_processed.is_multiple_of(3),
        NodeSelectionMode::ProofClosing => nodes_processed.is_multiple_of(8),
        NodeSelectionMode::FeasibilitySeeking => nodes_processed.is_multiple_of(16),
        NodeSelectionMode::HybridBalanced => nodes_processed.is_multiple_of(32),
    }
}

/// Returns `true` when flat-dual plunging is temporarily unlocked because the dual bound
/// has not strictly improved for `>= 32` processed nodes in `PureBestBound`/`ProofClosing`
/// while an open primal-dual gap remains.
#[inline]
pub(super) fn is_flat_dual_plunge_window(
    mode: NodeSelectionMode,
    inc_min_obj: Option<f64>,
    cur_dual: f64,
    stagnant_nodes: u64,
    nodes_processed: u64,
) -> bool {
    matches!(
        mode,
        NodeSelectionMode::PureBestBound | NodeSelectionMode::ProofClosing
    ) && stagnant_nodes >= FLAT_DUAL_STAGNANT_NODES
        && inc_min_obj
            .is_some_and(|inc| !gap_closed(inc, cur_dual) && relative_gap(inc, cur_dual) > 0.0)
        && (nodes_processed % FLAT_DUAL_PLUNGE_CYCLE) < FLAT_DUAL_PLUNGE_WINDOW
}

/// Effective plunge depth cap, relaxing to `FLAT_DUAL_PLUNGE_DEPTH` (8) during flat-dual
/// plunge windows so search can reach optimal integral leaves when the dual bound is flat.
#[inline]
pub(super) fn effective_plunge_depth(
    mode: NodeSelectionMode,
    inc_min_obj: Option<f64>,
    cur_dual: f64,
    stagnant_nodes: u64,
    nodes_processed: u64,
) -> u32 {
    if is_flat_dual_plunge_window(mode, inc_min_obj, cur_dual, stagnant_nodes, nodes_processed) {
        FLAT_DUAL_PLUNGE_DEPTH
    } else {
        max_plunge_depth_for_mode(mode)
    }
}

/// Stagnation-aware best-bound interruption policy: during a flat-dual plunge window,
/// forces best-bound only at the start of the cycle so the 8-step dive is not cut short.
#[inline]
pub(super) fn should_force_best_bound_adaptive(
    mode: NodeSelectionMode,
    inc_min_obj: Option<f64>,
    cur_dual: f64,
    stagnant_nodes: u64,
    nodes_processed: u64,
) -> bool {
    if is_flat_dual_plunge_window(mode, inc_min_obj, cur_dual, stagnant_nodes, nodes_processed) {
        nodes_processed.is_multiple_of(FLAT_DUAL_PLUNGE_CYCLE)
    } else {
        should_force_best_bound(mode, nodes_processed)
    }
}

/// Pops the next serial B&B node according to the active adaptive [`NodeSelectionMode`].
pub(super) fn pop_adaptive_serial_node(st: &mut TreeState<'_, '_>) -> Option<SearchNode> {
    let cur_dual = st.current_dual_bound(None).max(st.root_min_dual);
    let mode = select_node_mode(st.inc.min_obj(), cur_dual);
    let stagnant = st.dual_stagnation.stagnant_nodes(st.nodes_processed);
    if should_force_best_bound_adaptive(
        mode,
        st.inc.min_obj(),
        cur_dual,
        stagnant,
        st.nodes_processed,
    ) && !st.open_nodes.is_empty()
    {
        if let Some(p_node) = st.active_plunge.take() {
            st.push_open_node(p_node);
        }
        st.plunge_steps = 0;
        return st.open_nodes.pop();
    }
    if let Some(p_node) = st.active_plunge.take() {
        return Some(p_node);
    }
    st.plunge_steps = 0;
    st.open_nodes.pop()
}

/// Returns `true` if `child_dual` stays close enough to the global best open bound
/// to justify short plunging under `PureBestBound` without drifting from the proof frontier.
#[inline]
pub(super) fn within_best_bound_frontier(
    child_dual: f64,
    best_open_dual: Option<f64>,
    inc_min_obj: Option<f64>,
) -> bool {
    let Some(best_open) = best_open_dual else {
        return true;
    };
    let gap_margin = inc_min_obj.map_or(0.0, |inc| 0.05 * (inc - best_open).max(0.0));
    let tol = gap_margin.max(1e-6 * (1.0 + best_open.abs()));
    child_dual <= best_open + tol
}

/// Pushes a single preferred child either into `active_plunge` or `open_nodes` per [`NodeSelectionMode`].
pub(super) fn push_adaptive_single_child(st: &mut TreeState<'_, '_>, child: SearchNode) {
    let cur_dual = st
        .current_dual_bound(Some(child.dual_bound))
        .max(st.root_min_dual);
    let mode = select_node_mode(st.inc.min_obj(), cur_dual);
    let stagnant = st.dual_stagnation.stagnant_nodes(st.nodes_processed);
    let cap = effective_plunge_depth(
        mode,
        st.inc.min_obj(),
        cur_dual,
        stagnant,
        st.nodes_processed,
    );
    let flat_plunge = cap > max_plunge_depth_for_mode(mode);
    let frontier_ok = flat_plunge
        || mode != NodeSelectionMode::PureBestBound
        || within_best_bound_frontier(
            child.dual_bound,
            st.open_nodes.peek().map(|n| n.dual_bound),
            st.inc.min_obj(),
        );
    if st.plunge_steps < cap && frontier_ok {
        st.active_plunge = Some(child);
        st.plunge_steps += 1;
    } else {
        st.push_open_node(child);
        st.plunge_steps = 0;
    }
    st.record_open_nodes();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_dual_plunging_relaxes_only_when_dual_bound_is_stagnant() {
        let mut tracker = DualStagnationTracker::new(99.0, 1);
        // Moving dual strictly above tolerance 1e-6 * (1 + 99) = 1e-4 resets stagnation counter.
        tracker.observe(99.0 + 1e-3, 20);
        assert_eq!(tracker.stagnant_nodes(20), 0);
        assert_eq!(tracker.stagnant_nodes(51), 31);
        assert_eq!(
            effective_plunge_depth(
                NodeSelectionMode::PureBestBound,
                Some(100.0),
                99.001,
                tracker.stagnant_nodes(51),
                32,
            ),
            2,
            "stagnant < 32 nodes must keep PureBestBound plunge depth = 2"
        );

        // Flat dual for >= 32 nodes while gap > 0 unlocks depth 8 during plunge window.
        tracker.observe(99.001, 52);
        assert_eq!(tracker.stagnant_nodes(52), 32);
        assert_eq!(
            effective_plunge_depth(
                NodeSelectionMode::PureBestBound,
                Some(100.0),
                99.001,
                tracker.stagnant_nodes(52),
                33,
            ),
            FLAT_DUAL_PLUNGE_DEPTH,
            "stagnant >= 32 nodes in plunge window must relax depth to 8"
        );
        assert!(
            !should_force_best_bound_adaptive(
                NodeSelectionMode::PureBestBound,
                Some(100.0),
                99.001,
                tracker.stagnant_nodes(52),
                33,
            ),
            "must not interrupt plunge every 3 nodes during flat-dual plunge window"
        );
        assert!(
            should_force_best_bound_adaptive(
                NodeSelectionMode::PureBestBound,
                Some(100.0),
                99.001,
                tracker.stagnant_nodes(52),
                32,
            ),
            "cycle boundary starts plunge from best-bound node"
        );
        // Outside the 8-node plunge window (nodes 8..16 mod 16), reverts to best-bound depth 2.
        assert_eq!(
            effective_plunge_depth(
                NodeSelectionMode::PureBestBound,
                Some(100.0),
                99.001,
                tracker.stagnant_nodes(52),
                40,
            ),
            2
        );
        // ProofClosing also unlocks depth 8 when dual is stagnant.
        assert_eq!(
            effective_plunge_depth(NodeSelectionMode::ProofClosing, Some(100.0), 96.0, 32, 33,),
            FLAT_DUAL_PLUNGE_DEPTH
        );
        // Closed gap does NOT unlock plunging.
        assert_eq!(
            effective_plunge_depth(NodeSelectionMode::PureBestBound, Some(100.0), 100.0, 64, 33,),
            2
        );
        // Once dual improves strictly, stagnation resets immediately.
        tracker.observe(99.1, 60);
        assert_eq!(tracker.stagnant_nodes(60), 0);
        assert_eq!(
            effective_plunge_depth(
                NodeSelectionMode::PureBestBound,
                Some(100.0),
                99.1,
                tracker.stagnant_nodes(60),
                33,
            ),
            2
        );
    }
}
