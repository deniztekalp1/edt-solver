use std::cell::Cell;

thread_local! {
    static WORK_COUNT: Cell<u64> = const { Cell::new(0) };
    static WORK_STOP: Cell<u64> = const { Cell::new(u64::MAX) };
}

#[inline]
pub fn add(units: u64) {
    WORK_COUNT.with(|c| c.set(c.get().saturating_add(units)));
}

#[inline]
#[must_use]
pub fn current() -> u64 {
    WORK_COUNT.with(Cell::get)
}

#[inline]
#[must_use]
pub fn stop_at() -> u64 {
    WORK_STOP.with(Cell::get)
}

#[inline]
#[must_use]
pub fn stop_reached() -> bool {
    WORK_COUNT.with(|c| WORK_STOP.with(|s| c.get() >= s.get()))
}

#[derive(Debug)]
pub struct WorkSession {
    prev_count: u64,
    prev_stop: u64,
}

impl WorkSession {
    #[must_use]
    pub fn new(limit: Option<u64>) -> Self {
        let prev_count = WORK_COUNT.with(|c| c.replace(0));
        let prev_stop = WORK_STOP.with(|s| s.replace(limit.unwrap_or(u64::MAX)));
        Self {
            prev_count,
            prev_stop,
        }
    }

    #[must_use]
    pub fn elapsed(&self) -> u64 {
        current()
    }
}

impl Drop for WorkSession {
    fn drop(&mut self) {
        WORK_COUNT.with(|c| c.set(self.prev_count));
        WORK_STOP.with(|s| s.set(self.prev_stop));
    }
}

#[derive(Debug)]
pub struct WorkCollect<'a> {
    dst: &'a mut u64,
    prev_count: u64,
    prev_stop: u64,
}

impl<'a> WorkCollect<'a> {
    #[must_use]
    pub fn new(dst: &'a mut u64) -> Self {
        Self::with_limit(dst, None)
    }

    #[must_use]
    pub fn with_limit(dst: &'a mut u64, local_limit: Option<u64>) -> Self {
        let prev_count = WORK_COUNT.with(|c| c.replace(0));
        let prev_stop = WORK_STOP.with(|s| s.replace(local_limit.unwrap_or(u64::MAX)));
        Self {
            dst,
            prev_count,
            prev_stop,
        }
    }
}

impl Drop for WorkCollect<'_> {
    fn drop(&mut self) {
        *self.dst = current();
        WORK_COUNT.with(|c| c.set(self.prev_count));
        WORK_STOP.with(|s| s.set(self.prev_stop));
    }
}

#[derive(Debug)]
pub struct WorkStopGuard {
    prev_stop: u64,
}

impl WorkStopGuard {
    #[must_use]
    pub fn new(delta: u64) -> Self {
        let cur = current();
        let prev_stop = WORK_STOP.with(|s| {
            let prev = s.get();
            s.set(prev.min(cur.saturating_add(delta)));
            prev
        });
        Self { prev_stop }
    }
}

impl Drop for WorkStopGuard {
    fn drop(&mut self) {
        WORK_STOP.with(|s| s.set(self.prev_stop));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_resets_and_restores_nested_state() {
        let outer = WorkSession::new(Some(1_000));
        assert_eq!(outer.elapsed(), 0);
        assert_eq!(stop_at(), 1_000);
        assert!(!stop_reached());

        add(250);
        assert_eq!(outer.elapsed(), 250);
        assert!(!stop_reached());

        {
            let inner = WorkSession::new(Some(50));
            assert_eq!(inner.elapsed(), 0);
            assert_eq!(stop_at(), 50);
            add(50);
            assert!(stop_reached());
            assert_eq!(inner.elapsed(), 50);
        }

        assert_eq!(outer.elapsed(), 250);
        assert_eq!(stop_at(), 1_000);
        assert!(!stop_reached());

        add(750);
        assert!(stop_reached());
        drop(outer);
    }

    #[test]
    fn collect_captures_worker_delta_and_restores_state() {
        let outer = WorkSession::new(Some(500));
        add(100);

        let mut delta = 0u64;
        {
            let _collect = WorkCollect::new(&mut delta);
            assert_eq!(current(), 0);
            assert_eq!(stop_at(), u64::MAX);
            assert!(!stop_reached());
            add(700);
            assert!(!stop_reached());
        }

        assert_eq!(delta, 700);
        assert_eq!(outer.elapsed(), 100);
        assert_eq!(stop_at(), 500);
        assert!(!stop_reached());

        add(delta);
        assert_eq!(outer.elapsed(), 800);
        assert!(stop_reached());
    }

    #[test]
    fn collect_with_local_limit_triggers_stop_reached() {
        let outer = WorkSession::new(Some(10_000));
        add(300);

        let mut delta = 0u64;
        {
            let _collect = WorkCollect::with_limit(&mut delta, Some(120));
            add(80);
            assert!(!stop_reached());
            add(40);
            assert!(stop_reached());
        }

        assert_eq!(delta, 120);
        assert_eq!(outer.elapsed(), 300);
        assert!(!stop_reached());
    }

    #[test]
    fn stop_guard_tightens_monotonically_and_restores() {
        let outer = WorkSession::new(Some(1_000));
        add(400);

        {
            let _g1 = WorkStopGuard::new(200);
            assert_eq!(stop_at(), 600);
            {
                let _g2 = WorkStopGuard::new(500);
                assert_eq!(stop_at(), 600);
                let _g3 = WorkStopGuard::new(50);
                assert_eq!(stop_at(), 450);
                add(50);
                assert!(stop_reached());
            }
            assert_eq!(stop_at(), 600);
            assert!(!stop_reached());
        }

        assert_eq!(stop_at(), 1_000);
        assert_eq!(outer.elapsed(), 450);
        assert!(!stop_reached());
    }

    #[test]
    fn add_saturates_at_u64_max() {
        let _s = WorkSession::new(None);
        add(u64::MAX - 5);
        add(100);
        assert_eq!(current(), u64::MAX);
        assert!(stop_reached());
    }
}
