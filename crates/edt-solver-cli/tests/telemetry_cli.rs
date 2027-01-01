use edt_solver_core::budget::Timer;
use edt_solver_core::stats::{SolveStats, SolveStatus, TraceEvent};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

fn solver_bin() -> &'static str {
    env!("CARGO_BIN_EXE_edt-solver")
}

fn write_synthetic_mps(path: &Path, n: usize, m: usize) {
    let mut s = String::from("NAME          TELCLITEST\nROWS\n N  OBJ\n");
    for i in 0..m {
        let _ = writeln!(s, " L  R{i}");
    }
    s.push_str("COLUMNS\n    M0000     'MARKER'                 'INTORG'\n");
    let mut state = 0x5010_CAFE_BABEu64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut row_totals = vec![0.0_f64; m];
    for j in 0..n {
        let obj = -(((next() % 19) + 5) as f64);
        let _ = writeln!(s, "    X{j:03}      OBJ       {obj:.1}");
        for (i, total) in row_totals.iter_mut().enumerate() {
            if (i + j) % 2 == 0 || (next() % 3 == 0) {
                let w = ((next() % 11) + 2) as f64;
                let _ = writeln!(s, "    X{j:03}      R{i}        {w:.1}");
                *total += w;
            }
        }
    }
    s.push_str("    M0001     'MARKER'                 'INTEND'\nRHS\n");
    for (i, total) in row_totals.iter().enumerate() {
        let _ = writeln!(s, "    RHS1      R{i}        {:.1}", (total * 0.43).floor());
    }
    s.push_str("BOUNDS\n");
    for j in 0..n {
        let _ = writeln!(s, " BV BND1      X{j:03}");
    }
    s.push_str("ENDATA\n");
    assert!(fs::write(path, s).is_ok());
}

#[test]
fn cli_live_trace_streaming_writes_heartbeats_dual_bounds_and_sense_json() {
    let dir = std::env::temp_dir().join("edt_solver_cli_live_trace_test");
    let _ = fs::remove_dir_all(&dir);
    assert!(fs::create_dir_all(&dir).is_ok());
    let mps = dir.join("branching.mps");
    let json_path = dir.join("stats.json");
    let trace_path = dir.join("trace.jsonl");
    write_synthetic_mps(&mps, 34, 9);

    let out = Command::new(solver_bin())
        .args([
            "solve",
            mps.to_str().unwrap_or_default(),
            "--quiet",
            "--time-limit",
            "10",
            "--node-limit",
            "150",
            "--heartbeat-s",
            "0.0005",
            "--trace-jsonl",
            trace_path.to_str().unwrap_or_default(),
            "--json-out",
            json_path.to_str().unwrap_or_default(),
        ])
        .output();
    assert!(out.is_ok(), "failed to run edt-solver");
    if let Ok(res) = out {
        assert!(
            matches!(res.status.code(), Some(0 | 2)),
            "unexpected exit code {:?}: {}",
            res.status.code(),
            String::from_utf8_lossy(&res.stderr)
        );
    }

    let json_raw = fs::read_to_string(&json_path).unwrap_or_default();
    assert!(
        json_raw.contains("\"sense\": \"min\""),
        "expected sense='min' in JSON stats: {json_raw}"
    );
    let stats: Result<SolveStats, _> = serde_json::from_str(&json_raw);
    assert!(stats.is_ok(), "invalid stats JSON: {stats:?}");
    if let Ok(st) = stats {
        assert!(st.telemetry.profiler.contains_key("presolve"));
        assert!(st.telemetry.profiler.contains_key("node_lp"));
        assert!(st.telemetry.profiler.contains_key("safe_dual"));
    }

    let trace_raw = fs::read_to_string(&trace_path).unwrap_or_default();
    let events: Vec<TraceEvent> = trace_raw
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect();
    assert!(
        !events.is_empty() && events.len() == trace_raw.lines().count(),
        "every trace JSONL line must parse cleanly"
    );
    assert!(matches!(events.first(), Some(TraceEvent::Start { .. })));
    assert!(matches!(events.last(), Some(TraceEvent::Finish { .. })));
    assert!(
        events
            .iter()
            .any(|e| matches!(e, TraceEvent::Heartbeat { .. })),
        "expected at least one live Heartbeat event in trace.jsonl"
    );
    let incumbents: Vec<_> = events
        .iter()
        .filter_map(|e| {
            if let TraceEvent::Incumbent { source, .. } = e {
                Some(source.as_deref())
            } else {
                None
            }
        })
        .collect();
    assert!(
        !incumbents.is_empty(),
        "expected at least one Incumbent event in trace.jsonl"
    );
    assert!(
        incumbents
            .iter()
            .all(|src| src.is_some_and(|s| s.contains(':'))),
        "every Incumbent event must carry a phase:source tag, got {incumbents:?}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn incumbent_trace_event_serde_preserves_source_and_stays_backward_compatible() {
    let legacy = r#"{"event":"incumbent","node":3,"primal_bound":12.5,"elapsed_s":0.4}"#;
    let parsed: Result<TraceEvent, _> = serde_json::from_str(legacy);
    assert!(parsed.is_ok(), "legacy incumbent JSON failed: {parsed:?}");
    let parsed = parsed.unwrap_or_else(|_| unreachable!());
    assert!(matches!(
        parsed,
        TraceEvent::Incumbent {
            primal_bound,
            elapsed_s,
            source: None,
            ..
        } if (primal_bound - 12.5).abs() < 1e-12 && (elapsed_s - 0.4).abs() < 1e-12
    ));
    let serialized_none = serde_json::to_string(&parsed).unwrap_or_default();
    assert!(!serialized_none.contains("source"));

    let with_src = TraceEvent::Incumbent {
        node: edt_solver_core::index::NodeId(7),
        primal_bound: 9.0,
        elapsed_s: 1.5,
        work_units: 420,
        source: Some("tree:rins_submip".to_string()),
    };
    let encoded = serde_json::to_string(&with_src).unwrap_or_default();
    assert!(encoded.contains("\"source\":\"tree:rins_submip\""));
    let decoded: Result<TraceEvent, _> = serde_json::from_str(&encoded);
    assert!(decoded.is_ok(), "round-trip incumbent failed: {decoded:?}");
    assert!(matches!(
        decoded,
        Ok(TraceEvent::Incumbent {
            source: Some(ref s),
            ..
        }) if s == "tree:rins_submip"
    ));
}

#[cfg(unix)]
#[test]
fn cli_sigterm_exits_cleanly_with_interrupted_status_atomic_json_and_flushed_trace() {
    let dir = std::env::temp_dir().join("edt_solver_cli_sigterm_test");
    let _ = fs::remove_dir_all(&dir);
    assert!(fs::create_dir_all(&dir).is_ok());
    let mps = dir.join("hard.mps");
    let json_path = dir.join("stats.json");
    let trace_path = dir.join("trace.jsonl");
    write_synthetic_mps(&mps, 68, 16);

    let child_res = Command::new(solver_bin())
        .args([
            "solve",
            mps.to_str().unwrap_or_default(),
            "--quiet",
            "--time-limit",
            "30",
            "--heartbeat-s",
            "0.05",
            "--trace-jsonl",
            trace_path.to_str().unwrap_or_default(),
            "--json-out",
            json_path.to_str().unwrap_or_default(),
        ])
        .spawn();
    assert!(child_res.is_ok(), "failed to spawn edt-solver");
    let Ok(mut child) = child_res else {
        return;
    };

    let wait_timer = Timer::start();
    let mut saw_live_events = false;
    while wait_timer.elapsed_s() < 10.0 {
        if let Ok(raw) = fs::read_to_string(&trace_path)
            && raw.lines().count() >= 2
        {
            saw_live_events = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(
        saw_live_events,
        "expected live trace events to be flushed on disk while solve is running"
    );

    let pid_str = child.id().to_string();
    let kill_status = Command::new("kill").args(["-TERM", &pid_str]).status();
    assert!(
        kill_status.is_ok_and(|s| s.success()),
        "failed to send SIGTERM to pid {pid_str}"
    );

    let status_res = child.wait();
    assert!(status_res.is_ok(), "failed waiting for child exit");
    if let Ok(status) = status_res {
        assert_eq!(
            status.code(),
            Some(2),
            "expected graceful SIGTERM exit code 2, got {status:?}"
        );
    }

    let json_raw = fs::read_to_string(&json_path).unwrap_or_default();
    assert!(
        json_raw.contains("\"status\": \"INTERRUPTED\""),
        "expected INTERRUPTED status in --json-out: {json_raw}"
    );
    let parsed: Result<SolveStats, _> = serde_json::from_str(&json_raw);
    assert!(
        parsed.is_ok(),
        "invalid JSON written on SIGTERM: {parsed:?}"
    );
    if let Ok(stats) = parsed {
        assert_eq!(stats.status, SolveStatus::Interrupted);
        assert!(stats.dual_bound.is_some());
    }

    let trace_raw = fs::read_to_string(&trace_path).unwrap_or_default();
    let events: Vec<TraceEvent> = trace_raw
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect();
    assert_eq!(events.len(), trace_raw.lines().count());
    assert!(matches!(events.first(), Some(TraceEvent::Start { .. })));
    assert!(matches!(
        events.last(),
        Some(TraceEvent::Finish {
            status: SolveStatus::Interrupted,
            ..
        })
    ));

    let _ = fs::remove_dir_all(&dir);
}
