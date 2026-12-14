//! Execution budget and telemetry timer abstraction.
//!
//! This is the **only** module in `solver-core` permitted to construct or read
//! `std::time::Instant` (enforced via `clippy.toml`). All algorithmic stages must
//! check limits through [`Budget`] so that `--deterministic` mode never branches on
//! wall-clock time.

#![allow(clippy::disallowed_types)]

use std::time::{Duration, Instant};

/// Wall-clock stopwatch reserved strictly for telemetry and observability timings.
#[derive(Debug, Clone, Copy)]
pub struct Timer {
    start: Instant,
}

impl Timer {
    /// Starts a new stopwatch now.
    #[must_use]
    pub fn start() -> Self {
        Self {
            start: Instant::now(),
        }
    }

    /// Elapsed wall-clock seconds since [`Timer::start`].
    #[must_use]
    pub fn elapsed_s(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }
}

/// Execution budget supporting wall-clock limits and strictly deterministic work budgets.
///
/// When `deterministic` is `true`, [`Budget::is_time_exceeded`] unconditionally returns
/// `false`, [`Budget::remaining_secs`] returns `f64::INFINITY`, and
/// [`Budget::elapsed_fraction`] returns `0.0`, guaranteeing identical control flow
/// regardless of host CPU speed or load.
#[derive(Debug, Clone, Copy)]
pub struct Budget {
    deterministic: bool,
    started_at: Instant,
    deadline: Option<Instant>,
    node_limit: Option<u64>,
    lp_iter_limit: Option<u64>,
}

impl Budget {
    /// Builds a wall-clock budget with an optional finite time limit in seconds.
    #[must_use]
    pub fn wall_clock(time_limit_s: f64) -> Self {
        let now = Instant::now();
        let deadline = finite_deadline(now, time_limit_s);
        Self {
            deterministic: false,
            started_at: now,
            deadline,
            node_limit: None,
            lp_iter_limit: None,
        }
    }

    /// Builds a strictly deterministic budget bounded only by work limits (nodes / LP iters).
    #[must_use]
    pub fn deterministic(node_limit: Option<u64>, lp_iter_limit: Option<u64>) -> Self {
        Self {
            deterministic: true,
            started_at: Instant::now(),
            deadline: None,
            node_limit,
            lp_iter_limit,
        }
    }

    /// Builds a budget from top-level solver configuration.
    #[must_use]
    pub fn from_config(
        deterministic: bool,
        time_limit_s: f64,
        node_limit: Option<u64>,
        lp_iter_limit: Option<u64>,
    ) -> Self {
        let now = Instant::now();
        let deadline = if deterministic {
            None
        } else {
            finite_deadline(now, time_limit_s)
        };
        Self {
            deterministic,
            started_at: now,
            deadline,
            node_limit,
            lp_iter_limit,
        }
    }

    /// Builds an unbounded budget (useful in unit tests and internal sub-solves).
    #[must_use]
    pub fn unbounded() -> Self {
        Self {
            deterministic: true,
            started_at: Instant::now(),
            deadline: None,
            node_limit: None,
            lp_iter_limit: None,
        }
    }

    /// Returns `true` when wall-clock branching is disabled.
    #[must_use]
    pub const fn is_deterministic(&self) -> bool {
        self.deterministic
    }

    /// Returns `true` iff this is a wall-clock budget whose deadline has passed.
    #[must_use]
    pub fn is_time_exceeded(&self) -> bool {
        if self.deterministic {
            return false;
        }
        self.deadline.is_some_and(|d| Instant::now() >= d)
    }

    /// Remaining wall-clock seconds, or `f64::INFINITY` in deterministic / unbounded mode.
    #[must_use]
    pub fn remaining_secs(&self) -> f64 {
        if self.deterministic {
            return f64::INFINITY;
        }
        match self.deadline {
            Some(d) => d.saturating_duration_since(Instant::now()).as_secs_f64(),
            None => f64::INFINITY,
        }
    }

    /// Wall-clock seconds elapsed since this budget was created (for telemetry only).
    #[must_use]
    pub fn elapsed_secs(&self) -> f64 {
        self.started_at.elapsed().as_secs_f64()
    }

    /// Fraction of `total_budget_s` elapsed (`0.0` in deterministic mode).
    #[must_use]
    pub fn elapsed_fraction(&self, total_budget_s: f64) -> f64 {
        if self.deterministic || !total_budget_s.is_finite() || total_budget_s <= 0.0 {
            return 0.0;
        }
        (self.started_at.elapsed().as_secs_f64() / total_budget_s).clamp(0.0, 1.0)
    }

    /// Derives a child budget capped at `max_secs` from now (no-op deadline in deterministic mode).
    #[must_use]
    pub fn sub_budget(&self, max_secs: f64) -> Self {
        let now = Instant::now();
        if self.deterministic {
            return Self {
                deterministic: true,
                started_at: now,
                deadline: None,
                node_limit: self.node_limit,
                lp_iter_limit: self.lp_iter_limit,
            };
        }
        let local = finite_deadline(now, max_secs);
        let deadline = match (self.deadline, local) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        Self {
            deterministic: false,
            started_at: now,
            deadline,
            node_limit: self.node_limit,
            lp_iter_limit: self.lp_iter_limit,
        }
    }

    /// Returns the `LpConfig::time_limit_s` value to pass to an LP solve capped at `cap_s`.
    ///
    /// In deterministic mode returns `f64::INFINITY` so LP simplex stops only on `max_iters`.
    #[must_use]
    pub fn lp_time_limit_s(&self, cap_s: f64) -> f64 {
        if self.deterministic {
            return f64::INFINITY;
        }
        self.remaining_secs().min(cap_s).max(0.001)
    }

    /// Returns `true` if a configured node limit has been reached.
    #[must_use]
    pub const fn nodes_exceeded(&self, nodes: u64) -> bool {
        match self.node_limit {
            Some(lim) => nodes >= lim,
            None => false,
        }
    }

    /// Returns `true` if a configured LP iteration limit has been reached.
    #[must_use]
    pub const fn lp_iters_exceeded(&self, lp_iters: u64) -> bool {
        match self.lp_iter_limit {
            Some(lim) => lp_iters >= lim,
            None => false,
        }
    }

    /// Caps a single LP call's `max_iters` against the remaining global LP iteration budget.
    #[must_use]
    pub fn remaining_lp_iters(&self, used_iters: u64, default_cap: usize) -> usize {
        match self.lp_iter_limit {
            Some(lim) => {
                let rem = lim.saturating_sub(used_iters);
                usize::try_from(rem).unwrap_or(usize::MAX).min(default_cap)
            }
            None => default_cap,
        }
    }

    /// Optional configured node limit.
    #[must_use]
    pub const fn node_limit(&self) -> Option<u64> {
        self.node_limit
    }

    /// Optional configured LP iteration limit.
    #[must_use]
    pub const fn lp_iter_limit(&self) -> Option<u64> {
        self.lp_iter_limit
    }
}

fn finite_deadline(now: Instant, secs: f64) -> Option<Instant> {
    if !secs.is_finite() {
        return None;
    }
    let clamped = secs.clamp(0.0, 1e9);
    now.checked_add(Duration::from_secs_f64(clamped))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_budget_ignores_wall_clock_limits() {
        let b = Budget::from_config(true, 0.0, Some(100), Some(500));
        assert!(b.is_deterministic());
        assert!(!b.is_time_exceeded());
        assert!(b.remaining_secs().is_infinite());
        assert!(b.lp_time_limit_s(0.05).is_infinite());
        assert_eq!(b.elapsed_fraction(0.001).to_bits(), 0.0_f64.to_bits());

        let sub = b.sub_budget(0.0);
        assert!(sub.is_deterministic());
        assert!(!sub.is_time_exceeded());

        assert!(!b.nodes_exceeded(99));
        assert!(b.nodes_exceeded(100));
        assert!(!b.lp_iters_exceeded(499));
        assert!(b.lp_iters_exceeded(500));
        assert_eq!(b.remaining_lp_iters(480, 100), 20);
    }

    #[test]
    fn wall_clock_zero_budget_is_immediately_exceeded() {
        let b = Budget::wall_clock(0.0);
        assert!(!b.is_deterministic());
        assert!(b.is_time_exceeded());
        assert!(b.remaining_secs() <= 1e-6);
    }
}
