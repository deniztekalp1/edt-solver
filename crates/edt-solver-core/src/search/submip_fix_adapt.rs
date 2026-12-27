//! Failure-mode-driven fixing-rate adaptation for RINS sub-MIP neighborhoods.

use crate::stats::HeurOutcome;

pub(in crate::search) const MIN_FIX_PCT: f64 = 30.0;
pub(in crate::search) const MAX_FIX_PCT: f64 = 92.0;
const RELAX_STEP_PCT: f64 = 12.0;
const TIGHTEN_STEP_PCT: f64 = 12.0;
const BRACKET_MIN_SPAN_PCT: f64 = 3.0;

/// Bracketed target fixing-rate controller for RINS sub-MIPs.
#[allow(clippy::struct_field_names)]
#[derive(Debug, Clone, Copy, Default)]
pub(in crate::search) struct FixRateAdapter {
    target_fix_pct: Option<f64>,
    min_tight_pct: Option<f64>,
    max_loose_pct: Option<f64>,
}

impl FixRateAdapter {
    #[inline]
    pub(in crate::search) const fn target(&self) -> Option<f64> {
        self.target_fix_pct
    }

    /// Clears failure brackets for a new incumbent while keeping the warm target.
    #[inline]
    pub(in crate::search) fn on_new_incumbent(&mut self) {
        self.min_tight_pct = None;
        self.max_loose_pct = None;
    }

    pub(in crate::search) fn record_outcome(
        &mut self,
        outcome: HeurOutcome,
        actual_fix_pct: Option<f64>,
    ) {
        let actual = actual_fix_pct.filter(|v| v.is_finite());
        match outcome {
            HeurOutcome::Improved => {
                if let Some(a) = actual {
                    self.target_fix_pct = Some(a.clamp(MIN_FIX_PCT, MAX_FIX_PCT));
                }
                self.min_tight_pct = None;
                self.max_loose_pct = None;
            }
            HeurOutcome::Infeasible | HeurOutcome::SubMipOptimalNoImprove => {
                let base = actual.or(self.target_fix_pct).unwrap_or(85.0);
                let min_tight = self.min_tight_pct.map_or(base, |prev| prev.min(base));
                self.min_tight_pct = Some(min_tight);
                let next = match self.max_loose_pct {
                    Some(lo) if lo + BRACKET_MIN_SPAN_PCT < min_tight => {
                        f64::midpoint(lo, min_tight)
                    }
                    _ => (base - RELAX_STEP_PCT).max(MIN_FIX_PCT),
                };
                self.target_fix_pct = Some(next.clamp(MIN_FIX_PCT, MAX_FIX_PCT));
            }
            HeurOutcome::NodeLimit
            | HeurOutcome::LpIterLimit
            | HeurOutcome::WorkLimit
            | HeurOutcome::CompactCapExceeded => {
                let base = actual.or(self.target_fix_pct).unwrap_or(65.0);
                let max_loose = self.max_loose_pct.map_or(base, |prev| prev.max(base));
                self.max_loose_pct = Some(max_loose);
                let next = match self.min_tight_pct {
                    Some(hi) if max_loose + BRACKET_MIN_SPAN_PCT < hi => {
                        f64::midpoint(max_loose, hi)
                    }
                    _ => (base + TIGHTEN_STEP_PCT).min(MAX_FIX_PCT),
                };
                self.target_fix_pct = Some(next.clamp(MIN_FIX_PCT, MAX_FIX_PCT));
            }
            HeurOutcome::SkippedNoDisagreement => {
                let base = actual.or(self.target_fix_pct).unwrap_or(95.0);
                self.target_fix_pct = Some((base - 15.0).clamp(MIN_FIX_PCT, 80.0));
            }
            HeurOutcome::FeasibleNoImprove | HeurOutcome::TimeLimit | HeurOutcome::NoSolution => {}
        }
    }

    #[inline]
    pub(in crate::search) const fn should_immediate_retry(outcome: HeurOutcome) -> bool {
        matches!(
            outcome,
            HeurOutcome::CompactCapExceeded
                | HeurOutcome::SubMipOptimalNoImprove
                | HeurOutcome::Infeasible
                | HeurOutcome::SkippedNoDisagreement
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_target_near(adapter: &FixRateAdapter, expected: f64) {
        assert!(
            adapter.target().is_some(),
            "expected Some({expected}), got None"
        );
        if let Some(actual) = adapter.target() {
            assert!(
                (actual - expected).abs() < 1e-9,
                "expected target {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn tight_failure_relaxes_and_clamps_to_min() {
        let mut a = FixRateAdapter::default();
        assert_eq!(a.target(), None);

        a.record_outcome(HeurOutcome::SubMipOptimalNoImprove, Some(94.0));
        assert_target_near(&a, 82.0);

        a.record_outcome(HeurOutcome::Infeasible, Some(35.0));
        assert_target_near(&a, MIN_FIX_PCT);

        a.record_outcome(HeurOutcome::Infeasible, None);
        assert_target_near(&a, MIN_FIX_PCT);
    }

    #[test]
    fn loose_failure_tightens_and_clamps_to_max() {
        let mut a = FixRateAdapter::default();
        a.record_outcome(HeurOutcome::CompactCapExceeded, Some(59.4));
        assert_target_near(&a, 71.4);

        a.record_outcome(HeurOutcome::NodeLimit, Some(84.0));
        assert_target_near(&a, MAX_FIX_PCT);

        a.record_outcome(HeurOutcome::WorkLimit, None);
        assert_target_near(&a, MAX_FIX_PCT);

        let mut b = FixRateAdapter::default();
        b.record_outcome(HeurOutcome::LpIterLimit, None);
        assert_target_near(&b, 77.0);
    }

    #[test]
    fn tight_and_loose_failures_bisect_bracket() {
        let mut a = FixRateAdapter::default();
        a.record_outcome(HeurOutcome::NodeLimit, Some(60.0));
        assert_target_near(&a, 72.0);

        a.record_outcome(HeurOutcome::SubMipOptimalNoImprove, Some(90.0));
        assert_target_near(&a, 75.0);

        a.record_outcome(HeurOutcome::WorkLimit, Some(75.0));
        assert_target_near(&a, 82.5);

        a.record_outcome(HeurOutcome::Infeasible, Some(82.5));
        assert_target_near(&a, 78.75);
    }

    #[test]
    fn improved_recenters_and_clears_brackets() {
        let mut a = FixRateAdapter::default();
        a.record_outcome(HeurOutcome::NodeLimit, Some(60.0));
        a.record_outcome(HeurOutcome::Infeasible, Some(90.0));
        assert_target_near(&a, 75.0);

        a.record_outcome(HeurOutcome::Improved, Some(79.3));
        assert_target_near(&a, 79.3);

        // With brackets cleared, a subsequent tight failure steps down by 12 instead of bisecting 60..85.
        a.record_outcome(HeurOutcome::SubMipOptimalNoImprove, Some(85.0));
        assert_target_near(&a, 73.0);

        // Clamping on Improved outside [30, 92].
        a.record_outcome(HeurOutcome::Improved, Some(98.0));
        assert_target_near(&a, MAX_FIX_PCT);
        a.record_outcome(HeurOutcome::Improved, Some(15.0));
        assert_target_near(&a, MIN_FIX_PCT);
    }

    #[test]
    fn on_new_incumbent_clears_brackets_while_keeping_warm_target() {
        let mut a = FixRateAdapter::default();
        a.record_outcome(HeurOutcome::CompactCapExceeded, Some(60.0));
        a.record_outcome(HeurOutcome::SubMipOptimalNoImprove, Some(88.0));
        assert_target_near(&a, 74.0);

        a.on_new_incumbent();
        assert_target_near(&a, 74.0);

        // Brackets are gone, so NodeLimit at 74 steps to 86 instead of bisecting with old 88.
        a.record_outcome(HeurOutcome::NodeLimit, Some(74.0));
        assert_target_near(&a, 86.0);
    }

    #[test]
    fn skipped_no_disagreement_relaxes_and_neutral_outcomes_leave_target_unchanged() {
        let mut a = FixRateAdapter::default();
        a.record_outcome(HeurOutcome::SkippedNoDisagreement, Some(98.0));
        assert_target_near(&a, 80.0);

        a.record_outcome(HeurOutcome::FeasibleNoImprove, Some(50.0));
        assert_target_near(&a, 80.0);
        a.record_outcome(HeurOutcome::TimeLimit, Some(50.0));
        assert_target_near(&a, 80.0);
        a.record_outcome(HeurOutcome::NoSolution, Some(50.0));
        assert_target_near(&a, 80.0);

        a.record_outcome(HeurOutcome::SkippedNoDisagreement, Some(40.0));
        assert_target_near(&a, MIN_FIX_PCT);
    }

    #[test]
    fn immediate_retry_matches_cheap_informative_failures_only() {
        for retry in [
            HeurOutcome::CompactCapExceeded,
            HeurOutcome::SubMipOptimalNoImprove,
            HeurOutcome::Infeasible,
            HeurOutcome::SkippedNoDisagreement,
        ] {
            assert!(
                FixRateAdapter::should_immediate_retry(retry),
                "{retry:?} should trigger immediate retry"
            );
        }
        for no_retry in [
            HeurOutcome::Improved,
            HeurOutcome::FeasibleNoImprove,
            HeurOutcome::WorkLimit,
            HeurOutcome::NodeLimit,
            HeurOutcome::LpIterLimit,
            HeurOutcome::TimeLimit,
            HeurOutcome::NoSolution,
        ] {
            assert!(
                !FixRateAdapter::should_immediate_retry(no_retry),
                "{no_retry:?} must not trigger immediate retry"
            );
        }
    }

    #[test]
    fn adaptive_fix_rate_default_off_invariant_and_enabled_deterministic() {
        use crate::index::ColIdx;
        use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
        use crate::solve::{SolveConfig, solve_mip};
        use crate::stats::SolveStatus;
        use crate::toggles::{Component, SolverToggles};

        let n = 24usize;
        let vars: Vec<Variable> = (0..n)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -(((j * 7 + 3) % 13 + 2) as f64),
            })
            .collect();
        let rows = (0..4)
            .map(|r| ConstraintRow {
                name: format!("c{r}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 28.0,
                cols: (0..n).map(|j| ColIdx(j as u32)).collect(),
                vals: (0..n)
                    .map(|j| (((j * (r + 3) + r * 5) % 9) + 1) as f64)
                    .collect(),
            })
            .collect();
        let prob = MipProblem::new(
            "adapt_toggle_invariance".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );

        let def_out = solve_mip(&prob, &SolveConfig::default());
        let mut disabled_toggles = SolverToggles::default();
        disabled_toggles.disable(Component::HeurAdaptiveFixRate);
        let dis_out = solve_mip(
            &prob,
            &SolveConfig {
                toggles: disabled_toggles,
                ..SolveConfig::default()
            },
        );
        assert_eq!(def_out.stats.status, SolveStatus::Optimal);
        assert_eq!(def_out.stats.status, dis_out.stats.status);
        assert_eq!(def_out.stats.primal_bound, dis_out.stats.primal_bound);
        assert_eq!(def_out.stats.nodes, dis_out.stats.nodes);
        assert_eq!(def_out.stats.lp_iters, dis_out.stats.lp_iters);

        let mut enabled_toggles = SolverToggles::default();
        enabled_toggles.enable(Component::HeurAdaptiveFixRate);
        let en_a = solve_mip(
            &prob,
            &SolveConfig {
                toggles: enabled_toggles.clone(),
                ..SolveConfig::default()
            },
        );
        let en_b = solve_mip(
            &prob,
            &SolveConfig {
                toggles: enabled_toggles,
                ..SolveConfig::default()
            },
        );
        assert_eq!(en_a.stats.status, SolveStatus::Optimal);
        assert_eq!(en_a.stats.primal_bound, def_out.stats.primal_bound);
        assert_eq!(en_a.stats.nodes, en_b.stats.nodes);
        assert_eq!(en_a.stats.lp_iters, en_b.stats.lp_iters);
        assert_eq!(
            en_a.solution.as_ref().map(|s| &s.values),
            en_b.solution.as_ref().map(|s| &s.values)
        );
    }
}
