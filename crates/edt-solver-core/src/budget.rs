//! Execution budget and telemetry timer abstraction.
//!
//! This is the **only** module in `edt-solver-core` permitted to construct or read
//! `std::time::Instant` (enforced via `clippy.toml`). All algorithmic stages must
//! check limits through [`Budget`] so that `--deterministic` mode never branches on
//! wall-clock time.

#![expect(
    clippy::disallowed_types,
    reason = "Budget is the sole sanctioned wrapper around std::time::Instant"
)]

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

static INTERRUPTED: AtomicBool = AtomicBool::new(false);

/// Requests graceful interruption of any active solve in this process.
pub fn request_interrupt() {
    INTERRUPTED.store(true, Ordering::Release);
}

/// Clears the process-wide graceful interruption flag.
pub fn clear_interrupt() {
    INTERRUPTED.store(false, Ordering::Release);
}

/// Returns `true` if a graceful external interruption has been requested.
#[must_use]
pub fn is_interrupted() -> bool {
    INTERRUPTED.load(Ordering::Acquire)
}

#[derive(Debug, Clone, Copy)]
pub struct Timer {
    start: Instant,
    clock_scale: f64,
}

impl Timer {
    #[must_use]
    pub fn start() -> Self {
        Self {
            start: Instant::now(),
            clock_scale: 1.0,
        }
    }

    #[must_use]
    pub fn start_scaled(clock_scale: f64) -> Self {
        Self {
            start: Instant::now(),
            clock_scale: sanitize_clock_scale(clock_scale),
        }
    }

    #[must_use]
    pub fn elapsed_s(&self) -> f64 {
        self.start.elapsed().as_secs_f64() * self.clock_scale
    }

    #[inline]
    pub fn lap_s(&mut self) -> f64 {
        let now = Instant::now();
        let dt = now.saturating_duration_since(self.start).as_secs_f64() * self.clock_scale;
        self.start = now;
        dt
    }
}

#[derive(Debug, Clone, Copy)]
struct WallDeadline {
    limit_s: f64,
    deadline: Instant,
}

#[derive(Debug, Clone, Copy)]
enum ClockMode {
    Deterministic,
    WallClock(Option<WallDeadline>),
}

#[derive(Debug, Clone, Copy)]
enum CountCap {
    Unlimited,
    Max(u64),
}

impl CountCap {
    #[inline]
    const fn from_opt(v: Option<u64>) -> Self {
        match v {
            Some(lim) => Self::Max(lim),
            None => Self::Unlimited,
        }
    }

    #[inline]
    const fn as_opt(self) -> Option<u64> {
        match self {
            Self::Unlimited => None,
            Self::Max(lim) => Some(lim),
        }
    }

    #[inline]
    const fn exceeded(self, used: u64) -> bool {
        match self {
            Self::Unlimited => false,
            Self::Max(lim) => used >= lim,
        }
    }

    #[inline]
    fn tighten(self, cap: u64) -> Self {
        match self {
            Self::Unlimited => Self::Max(cap),
            Self::Max(existing) => Self::Max(existing.min(cap)),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Budget {
    clock: ClockMode,
    started_at: Instant,
    clock_scale: f64,
    nodes: CountCap,
    lp_iters: CountCap,
    work: CountCap,
}

impl Budget {
    #[must_use]
    pub fn wall_clock(time_limit_s: f64) -> Self {
        Self::from_config(false, time_limit_s, None, None)
    }

    #[must_use]
    pub fn deterministic(node_limit: Option<u64>, lp_iter_limit: Option<u64>) -> Self {
        Self {
            clock: ClockMode::Deterministic,
            started_at: Instant::now(),
            clock_scale: 1.0,
            nodes: CountCap::from_opt(node_limit),
            lp_iters: CountCap::from_opt(lp_iter_limit),
            work: CountCap::Unlimited,
        }
    }

    #[must_use]
    pub fn from_config(
        deterministic: bool,
        time_limit_s: f64,
        node_limit: Option<u64>,
        lp_iter_limit: Option<u64>,
    ) -> Self {
        let now = Instant::now();
        let clock = if deterministic {
            ClockMode::Deterministic
        } else {
            let wd = finite_secs(time_limit_s).and_then(|limit_s| {
                finite_deadline(now, limit_s, 1.0)
                    .map(|deadline| WallDeadline { limit_s, deadline })
            });
            ClockMode::WallClock(wd)
        };
        Self {
            clock,
            started_at: now,
            clock_scale: 1.0,
            nodes: CountCap::from_opt(node_limit),
            lp_iters: CountCap::from_opt(lp_iter_limit),
            work: CountCap::Unlimited,
        }
    }

    #[must_use]
    pub fn unbounded() -> Self {
        Self::deterministic(None, None)
    }

    #[must_use]
    pub const fn with_work_limit(mut self, work_limit: Option<u64>) -> Self {
        self.work = CountCap::from_opt(work_limit);
        self
    }

    #[must_use]
    pub fn with_clock_scale(mut self, clock_scale: f64) -> Self {
        let scale = sanitize_clock_scale(clock_scale);
        self.clock_scale = scale;
        if let ClockMode::WallClock(Some(wd)) = self.clock {
            let updated = finite_deadline(self.started_at, wd.limit_s, scale)
                .map(|deadline| WallDeadline { deadline, ..wd });
            self.clock = ClockMode::WallClock(updated);
        }
        self
    }

    #[must_use]
    pub const fn is_deterministic(&self) -> bool {
        matches!(self.clock, ClockMode::Deterministic)
    }

    #[must_use]
    pub fn is_work_exceeded(&self) -> bool {
        crate::work::stop_reached() || self.work.exceeded(crate::work::current())
    }

    #[must_use]
    pub fn is_time_exceeded(&self) -> bool {
        if is_interrupted() || self.is_work_exceeded() {
            return true;
        }
        match self.clock {
            ClockMode::Deterministic | ClockMode::WallClock(None) => false,
            ClockMode::WallClock(Some(wd)) => Instant::now() >= wd.deadline,
        }
    }

    #[must_use]
    pub fn is_stopped(&self) -> bool {
        is_interrupted() || self.is_time_exceeded() || self.is_work_exceeded()
    }

    #[must_use]
    pub fn remaining_secs(&self) -> f64 {
        if is_interrupted() || self.is_work_exceeded() {
            return 0.0;
        }
        match self.clock {
            ClockMode::Deterministic | ClockMode::WallClock(None) => f64::INFINITY,
            ClockMode::WallClock(Some(wd)) => {
                wd.deadline
                    .saturating_duration_since(Instant::now())
                    .as_secs_f64()
                    * self.clock_scale
            }
        }
    }

    /// Returns a [`Timer`] anchored at the exact same start instant and clock scale as `self`.
    #[must_use]
    pub const fn start_timer(&self) -> Timer {
        Timer {
            start: self.started_at,
            clock_scale: self.clock_scale,
        }
    }

    #[must_use]
    pub fn elapsed_secs(&self) -> f64 {
        self.started_at.elapsed().as_secs_f64() * self.clock_scale
    }

    #[must_use]
    pub fn elapsed_fraction(&self, total_budget_s: f64) -> f64 {
        if self.is_deterministic() || !total_budget_s.is_finite() || total_budget_s <= 0.0 {
            return 0.0;
        }
        (self.elapsed_secs() / total_budget_s).clamp(0.0, 1.0)
    }

    #[must_use]
    pub fn sub_budget(&self, max_secs: f64) -> Self {
        let now = Instant::now();
        let clock = match self.clock {
            ClockMode::Deterministic => ClockMode::Deterministic,
            ClockMode::WallClock(parent) => {
                let local = finite_secs(max_secs).and_then(|limit_s| {
                    finite_deadline(now, limit_s, self.clock_scale)
                        .map(|deadline| WallDeadline { limit_s, deadline })
                });
                let merged = match (parent, local) {
                    (Some(a), Some(b)) => Some(WallDeadline {
                        limit_s: a.limit_s.min(b.limit_s),
                        deadline: a.deadline.min(b.deadline),
                    }),
                    (a, b) => a.or(b),
                };
                ClockMode::WallClock(merged)
            }
        };
        Self {
            clock,
            started_at: now,
            clock_scale: self.clock_scale,
            nodes: self.nodes,
            lp_iters: self.lp_iters,
            work: self.work,
        }
    }

    /// Returns a child budget bounded by both `max_secs` and `max_extra_work` work units.
    #[must_use]
    pub fn sub_budget_with_work(&self, max_secs: f64, max_extra_work: u64) -> Self {
        let mut sub = self.sub_budget(max_secs);
        sub.work = sub
            .work
            .tighten(crate::work::current().saturating_add(max_extra_work));
        sub
    }

    /// Returns a child budget bounded by `max_secs` and at most `max_extra_lp` additional LP
    /// iterations beyond `cur_lp_iters`, never loosening an existing global LP-iteration limit.
    #[must_use]
    pub fn sub_budget_with_lp_limit(
        &self,
        max_secs: f64,
        cur_lp_iters: u64,
        max_extra_lp: u64,
    ) -> Self {
        let mut sub = self.sub_budget(max_secs);
        sub.lp_iters = sub
            .lp_iters
            .tighten(cur_lp_iters.saturating_add(max_extra_lp));
        sub
    }

    #[must_use]
    pub fn lp_time_limit_s(&self, cap_s: f64) -> f64 {
        if self.is_deterministic() {
            return f64::INFINITY;
        }
        (self.remaining_secs().min(cap_s) / self.clock_scale).max(0.001)
    }

    #[must_use]
    pub const fn nodes_exceeded(&self, nodes: u64) -> bool {
        self.nodes.exceeded(nodes)
    }

    #[must_use]
    pub const fn lp_iters_exceeded(&self, lp_iters: u64) -> bool {
        self.lp_iters.exceeded(lp_iters)
    }

    #[must_use]
    pub fn remaining_lp_iters(&self, used_iters: u64, default_cap: usize) -> usize {
        match self.lp_iters {
            CountCap::Max(lim) => usize::try_from(lim.saturating_sub(used_iters))
                .unwrap_or(usize::MAX)
                .min(default_cap),
            CountCap::Unlimited => default_cap,
        }
    }

    #[must_use]
    pub const fn global_remaining_lp_iters(&self, used_iters: u64) -> u64 {
        match self.lp_iters {
            CountCap::Max(lim) => lim.saturating_sub(used_iters),
            CountCap::Unlimited => u64::MAX,
        }
    }

    #[must_use]
    pub const fn node_limit(&self) -> Option<u64> {
        self.nodes.as_opt()
    }

    #[must_use]
    pub const fn lp_iter_limit(&self) -> Option<u64> {
        self.lp_iters.as_opt()
    }

    #[must_use]
    pub const fn work_limit(&self) -> Option<u64> {
        self.work.as_opt()
    }

    #[must_use]
    pub const fn clock_scale(&self) -> f64 {
        self.clock_scale
    }
}

fn sanitize_clock_scale(scale: f64) -> f64 {
    if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    }
}

fn finite_secs(secs: f64) -> Option<f64> {
    secs.is_finite().then_some(secs.clamp(0.0, 1e9))
}

fn finite_deadline(now: Instant, secs: f64, clock_scale: f64) -> Option<Instant> {
    if !secs.is_finite() {
        return None;
    }
    let real_secs = (secs / sanitize_clock_scale(clock_scale)).clamp(0.0, 1e9);
    now.checked_add(Duration::from_secs_f64(real_secs))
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
        assert_eq!(b.global_remaining_lp_iters(480), 20);
        assert_eq!(b.global_remaining_lp_iters(600), 0);

        let unlimited = Budget::wall_clock(60.0);
        assert_eq!(unlimited.global_remaining_lp_iters(1_000_000), u64::MAX);
    }

    #[test]
    fn wall_clock_zero_budget_is_immediately_exceeded() {
        let b = Budget::wall_clock(0.0);
        assert!(!b.is_deterministic());
        assert!(b.is_time_exceeded());
        assert!(b.is_stopped());
        assert!(b.remaining_secs() <= 1e-6);
    }

    #[test]
    fn work_limit_stops_deterministic_and_wall_clock_budgets() {
        let _session = crate::work::WorkSession::new(Some(100));
        let b = Budget::from_config(true, 0.0, None, None).with_work_limit(Some(100));
        assert!(!b.is_work_exceeded());
        assert!(!b.is_time_exceeded());
        assert!(!b.is_stopped());
        assert!(b.remaining_secs().is_infinite());

        crate::work::add(99);
        assert!(!b.is_work_exceeded());
        assert!(!b.is_stopped());

        crate::work::add(1);
        assert!(b.is_work_exceeded());
        assert!(b.is_time_exceeded());
        assert!(b.is_stopped());
        assert_eq!(b.remaining_secs().to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn clock_scale_scales_wall_clock_budget_and_is_ignored_in_deterministic_mode() {
        let det = Budget::from_config(true, 0.01, None, None).with_clock_scale(1000.0);
        assert_eq!(det.clock_scale().to_bits(), 1000.0_f64.to_bits());
        assert!(!det.is_time_exceeded());
        assert!(det.remaining_secs().is_infinite());
        assert!(det.lp_time_limit_s(1.0).is_infinite());
        assert_eq!(det.elapsed_fraction(0.001).to_bits(), 0.0_f64.to_bits());

        let wall = Budget::wall_clock(10.0).with_clock_scale(4.0);
        assert_eq!(wall.clock_scale().to_bits(), 4.0_f64.to_bits());
        assert!(wall.lp_time_limit_s(4.0) <= 1.0 + 1e-6);

        let sub = wall.sub_budget(2.0);
        assert_eq!(sub.clock_scale().to_bits(), 4.0_f64.to_bits());

        let invalid = Budget::wall_clock(10.0).with_clock_scale(-2.0);
        assert_eq!(invalid.clock_scale().to_bits(), 1.0_f64.to_bits());

        let timer = Timer::start_scaled(4.0);
        assert!(timer.elapsed_s() >= 0.0);
    }

    #[test]
    fn sub_budget_with_work_enforces_tighter_of_parent_and_child_work_caps() {
        let _session = crate::work::WorkSession::new(None);
        let parent = Budget::deterministic(None, None).with_work_limit(Some(500));
        let sub_tight = parent.sub_budget_with_work(10.0, 50);
        let sub_loose = parent.sub_budget_with_work(10.0, 1_000);
        assert_eq!(sub_tight.work_limit(), Some(50));
        assert_eq!(sub_loose.work_limit(), Some(500));

        crate::work::add(49);
        assert!(!sub_tight.is_time_exceeded());
        crate::work::add(1);
        assert!(sub_tight.is_time_exceeded());
        assert!(!sub_loose.is_time_exceeded());
    }

    #[test]
    fn sub_budget_with_lp_limit_enforces_tighter_of_parent_and_child_caps() {
        let parent = Budget::deterministic(None, Some(1_000));
        let tight = parent.sub_budget_with_lp_limit(1.0, 400, 200);
        let loose = parent.sub_budget_with_lp_limit(1.0, 400, 2_000);
        assert_eq!(tight.lp_iter_limit(), Some(600));
        assert_eq!(loose.lp_iter_limit(), Some(1_000));

        let unbounded = Budget::deterministic(None, None);
        let capped = unbounded.sub_budget_with_lp_limit(1.0, 400, 250);
        assert_eq!(capped.lp_iter_limit(), Some(650));
    }
}
