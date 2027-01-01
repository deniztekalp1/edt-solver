//! Single-owner structured trace recorder with optional live streaming, lattice unscaling,
//! monotonic dual-bound deduplication, and sink-only heartbeats.

use crate::stats::TraceEvent;

/// Live trace callback invoked whenever an event is emitted.
pub type TraceSink<'a> = &'a mut dyn FnMut(&TraceEvent);

#[derive(Debug, Clone, Copy)]
struct HeartbeatState {
    interval_s: f64,
    last_s: f64,
}

struct LiveStream<'a> {
    sink: TraceSink<'a>,
    heartbeat: Option<HeartbeatState>,
}

#[derive(Debug, Clone, Copy, Default)]
enum DualWatermark {
    #[default]
    Unset,
    Min(f64),
}

/// Single-owner trace log carried through presolve, root, and B&B search.
pub struct TraceLog<'a> {
    events: Vec<TraceEvent>,
    stream: Option<LiveStream<'a>>,
    lattice_unscale: Option<(f64, f64)>,
    best_dual_min: DualWatermark,
}

impl std::fmt::Debug for TraceLog<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TraceLog")
            .field("events_len", &self.events.len())
            .field("has_sink", &self.stream.is_some())
            .field("lattice_unscale", &self.lattice_unscale)
            .field("best_dual_min", &self.best_dual_min)
            .field(
                "heartbeat_interval_s",
                &self
                    .stream
                    .as_ref()
                    .and_then(|s| s.heartbeat.map(|h| h.interval_s)),
            )
            .finish_non_exhaustive()
    }
}

impl Default for TraceLog<'_> {
    fn default() -> Self {
        Self::new(None, None)
    }
}

impl<'a> TraceLog<'a> {
    /// Creates an empty [`TraceLog`] with optional live `sink` and `heartbeat_interval_s`.
    #[must_use]
    pub fn new(sink: Option<TraceSink<'a>>, heartbeat_interval_s: Option<f64>) -> Self {
        let heartbeat = heartbeat_interval_s
            .filter(|iv| iv.is_finite() && *iv > 0.0)
            .map(|interval_s| HeartbeatState {
                interval_s,
                last_s: 0.0,
            });
        Self {
            events: Vec::new(),
            stream: sink.map(|sink| LiveStream { sink, heartbeat }),
            lattice_unscale: None,
            best_dual_min: DualWatermark::Unset,
        }
    }

    /// Creates a [`TraceLog`] pre-populated with existing events and no streaming sink.
    #[must_use]
    pub fn from_events(events: Vec<TraceEvent>) -> Self {
        Self {
            events,
            stream: None,
            lattice_unscale: None,
            best_dual_min: DualWatermark::Unset,
        }
    }

    /// Sets or clears the `(step, orig_offset)` lattice unscaler applied to live-streamed events.
    pub fn set_lattice_unscale(&mut self, unscale: Option<(f64, f64)>) {
        self.lattice_unscale = unscale;
    }

    #[must_use]
    pub fn events(&self) -> &[TraceEvent] {
        &self.events
    }

    pub fn take_events(&mut self) -> Vec<TraceEvent> {
        std::mem::take(&mut self.events)
    }

    pub fn replace_events(&mut self, events: Vec<TraceEvent>) {
        self.events = events;
    }

    #[must_use]
    pub fn into_events(self) -> Vec<TraceEvent> {
        self.events
    }

    /// Pushes `ev` to the in-memory trace and streams an unscaled copy to any attached sink.
    pub fn push(&mut self, ev: TraceEvent) {
        if self.stream.is_some() {
            let out = self.unscale_event(&ev);
            if let Some(stream) = self.stream.as_mut() {
                (stream.sink)(&out);
            }
        }
        self.events.push(ev);
    }

    /// Seeds the monotonic minimization-space dual bound high-water mark (e.g. on `RootBound`)
    /// without emitting a duplicate `DualBound` event.
    pub fn seed_dual_bound(&mut self, min_dual: f64) {
        if min_dual.is_finite() {
            self.best_dual_min = match self.best_dual_min {
                DualWatermark::Unset => DualWatermark::Min(min_dual),
                DualWatermark::Min(prev) => DualWatermark::Min(prev.max(min_dual)),
            };
        }
    }

    /// Returns `true` iff `min_dual` would strictly improve the monotonic dual bound high-water mark.
    #[inline]
    #[must_use]
    pub fn would_improve_dual(&self, min_dual: f64) -> bool {
        if !min_dual.is_finite() {
            return false;
        }
        match self.best_dual_min {
            DualWatermark::Unset => true,
            DualWatermark::Min(prev) => min_dual > prev + 1e-9 * (1.0 + prev.abs()),
        }
    }

    /// Returns `true` when both a live sink and a positive heartbeat interval are configured.
    #[inline]
    #[must_use]
    pub fn has_heartbeat_sink(&self) -> bool {
        self.stream.as_ref().is_some_and(|s| s.heartbeat.is_some())
    }

    /// Emits `TraceEvent::DualBound` iff `min_dual` strictly improves the monotonic high-water
    /// mark in minimization canonical space.
    pub fn record_dual_bound(
        &mut self,
        node: u64,
        min_dual: f64,
        orig_dual: f64,
        elapsed_s: f64,
    ) -> bool {
        if !min_dual.is_finite() || !orig_dual.is_finite() {
            return false;
        }
        let improved = self.would_improve_dual(min_dual);
        if improved {
            self.best_dual_min = DualWatermark::Min(min_dual);
            self.push(TraceEvent::DualBound {
                node,
                dual_bound: orig_dual,
                elapsed_s,
                work_units: crate::work::current(),
            });
        }
        improved
    }

    /// Emits a `TraceEvent::Heartbeat` ONLY to the live sink when `heartbeat_interval_s` has
    /// elapsed. Never pushes to `self.events` and never mutates deterministic work counters.
    pub fn maybe_heartbeat(
        &mut self,
        elapsed_s: f64,
        nodes: u64,
        lp_iters: u64,
        work_units: u64,
        primal_orig: Option<f64>,
        dual_orig: Option<f64>,
    ) -> bool {
        let Some(hb) = self.stream.as_mut().and_then(|s| s.heartbeat.as_mut()) else {
            return false;
        };
        if !elapsed_s.is_finite() || elapsed_s - hb.last_s < hb.interval_s {
            return false;
        }
        hb.last_s = elapsed_s;
        let ev = TraceEvent::Heartbeat {
            elapsed_s,
            nodes,
            lp_iters,
            work_units,
            primal_bound: primal_orig.filter(|v| v.is_finite()),
            dual_bound: dual_orig.filter(|v| v.is_finite()),
        };
        let out = self.unscale_event(&ev);
        if let Some(stream) = self.stream.as_mut() {
            (stream.sink)(&out);
        }
        true
    }

    fn unscale_val(&self, v: f64) -> f64 {
        match self.lattice_unscale {
            Some((step, offset)) if v.is_finite() => v * step + offset,
            _ => v,
        }
    }

    fn unscale_event(&self, ev: &TraceEvent) -> TraceEvent {
        if self.lattice_unscale.is_none() {
            return ev.clone();
        }
        match ev {
            TraceEvent::Start { .. } | TraceEvent::Finish { .. } => ev.clone(),
            TraceEvent::RootBound {
                dual_bound,
                elapsed_s,
                work_units,
            } => TraceEvent::RootBound {
                dual_bound: self.unscale_val(*dual_bound),
                elapsed_s: *elapsed_s,
                work_units: *work_units,
            },
            TraceEvent::Incumbent {
                node,
                primal_bound,
                elapsed_s,
                work_units,
                source,
            } => TraceEvent::Incumbent {
                node: *node,
                primal_bound: self.unscale_val(*primal_bound),
                elapsed_s: *elapsed_s,
                work_units: *work_units,
                source: source.clone(),
            },
            TraceEvent::DualBound {
                node,
                dual_bound,
                elapsed_s,
                work_units,
            } => TraceEvent::DualBound {
                node: *node,
                dual_bound: self.unscale_val(*dual_bound),
                elapsed_s: *elapsed_s,
                work_units: *work_units,
            },
            TraceEvent::Heartbeat {
                elapsed_s,
                nodes,
                lp_iters,
                work_units,
                primal_bound,
                dual_bound,
            } => TraceEvent::Heartbeat {
                elapsed_s: *elapsed_s,
                nodes: *nodes,
                lp_iters: *lp_iters,
                work_units: *work_units,
                primal_bound: primal_bound.map(|v| self.unscale_val(v)),
                dual_bound: dual_bound.map(|v| self.unscale_val(v)),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::NodeId;

    #[test]
    fn trace_log_dedups_dual_bounds_unscales_sink_and_keeps_heartbeats_sink_only() {
        let mut streamed = Vec::new();
        let mut sink = |ev: &TraceEvent| streamed.push(ev.clone());
        let mut log = TraceLog::new(Some(&mut sink), Some(1.0));
        log.set_lattice_unscale(Some((10.0, 5.0)));

        log.push(TraceEvent::RootBound {
            dual_bound: 2.0,
            elapsed_s: 0.2,
            work_units: 10,
        });
        log.seed_dual_bound(2.0);
        assert!(!log.record_dual_bound(1, 2.0, 2.0, 0.3));
        assert!(!log.record_dual_bound(2, 1.5, 1.5, 0.4));
        assert!(log.record_dual_bound(3, 3.0, 3.0, 0.5));
        assert!(!log.maybe_heartbeat(0.9, 3, 10, 50, Some(4.0), Some(3.0)));
        assert!(log.maybe_heartbeat(1.1, 4, 12, 60, Some(4.0), Some(3.0)));
        log.push(TraceEvent::Incumbent {
            node: NodeId(4),
            primal_bound: 4.0,
            elapsed_s: 1.2,
            work_units: 70,
            source: Some("root:diving".to_string()),
        });

        assert_eq!(log.events().len(), 3);
        assert!(
            !log.events()
                .iter()
                .any(|e| matches!(e, TraceEvent::Heartbeat { .. }))
        );

        assert_eq!(streamed.len(), 4);
        assert!(matches!(
            streamed[0],
            TraceEvent::RootBound { dual_bound, .. } if (dual_bound - 25.0).abs() < 1e-12
        ));
        assert!(matches!(
            streamed[1],
            TraceEvent::DualBound { node: 3, dual_bound, .. } if (dual_bound - 35.0).abs() < 1e-12
        ));
        assert!(matches!(
            streamed[2],
            TraceEvent::Heartbeat {
                primal_bound: Some(p),
                dual_bound: Some(d),
                ..
            } if (p - 45.0).abs() < 1e-12 && (d - 35.0).abs() < 1e-12
        ));
        assert!(matches!(
            &streamed[3],
            TraceEvent::Incumbent {
                primal_bound,
                source,
                ..
            } if (*primal_bound - 45.0).abs() < 1e-12 && source.as_deref() == Some("root:diving")
        ));
    }
}
