use edt_solver_core::replay_trace::{REPLAY_TRACE_SCHEMA_VERSION, ReplayRecord};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn solver_bin() -> &'static str {
    env!("CARGO_BIN_EXE_edt-solver")
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn write_multinode_mps(path: &Path) {
    let mut s = String::from("NAME          REPLAYTEST\nROWS\n N  OBJ\n");
    let (n, m) = (28usize, 8usize);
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
        let _ = writeln!(s, "    X{j:02}       OBJ       {obj:.1}");
        for (i, total) in row_totals.iter_mut().enumerate() {
            if (i + j) % 2 == 0 || (next() % 3 == 0) {
                let w = ((next() % 11) + 2) as f64;
                let _ = writeln!(s, "    X{j:02}       R{i}        {w:.1}");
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
        let _ = writeln!(s, " BV BND1      X{j:02}");
    }
    s.push_str("ENDATA\n");
    assert!(fs::write(path, s).is_ok());
}

fn run_solver_case(
    mps: &Path,
    threads: &str,
    json_out: &Path,
    sol_out: Option<&Path>,
    replay_out: Option<&Path>,
    max_bytes: Option<usize>,
) {
    let mut cmd = Command::new(solver_bin());
    cmd.args([
        "solve",
        mps.to_str().unwrap_or_default(),
        "--quiet",
        "--deterministic",
        "--seed",
        "42",
        "--threads",
        threads,
        "--node-limit",
        "128",
        "--lp-iteration-limit",
        "8000",
        "--json-out",
        json_out.to_str().unwrap_or_default(),
    ]);
    if let Some(sp) = sol_out {
        cmd.args(["--sol-out", sp.to_str().unwrap_or_default()]);
    }
    if let Some(rp) = replay_out {
        cmd.args(["--replay-trace", rp.to_str().unwrap_or_default()]);
    }
    if let Some(cap) = max_bytes {
        cmd.args(["--replay-trace-max-bytes", &cap.to_string()]);
    }
    let out = cmd.output();
    assert!(out.is_ok(), "failed to spawn solver");
    if let Ok(res) = out {
        assert!(
            matches!(res.status.code(), Some(0 | 2)),
            "unexpected exit code {:?}: {}",
            res.status.code(),
            String::from_utf8_lossy(&res.stderr)
        );
    }
}

#[test]
fn replay_trace_off_on_parity_deterministic_and_offline_replayable() {
    let dir = std::env::temp_dir().join("solver_replay_parity_test");
    let _ = fs::remove_dir_all(&dir);
    assert!(fs::create_dir_all(&dir).is_ok());
    let mps = dir.join("multinode.mps");
    write_multinode_mps(&mps);

    for threads in ["1", "4"] {
        let json_off = dir.join(format!("off_t{threads}.json"));
        let json_on1 = dir.join(format!("on1_t{threads}.json"));
        let json_on2 = dir.join(format!("on2_t{threads}.json"));
        let sol_off = dir.join(format!("off_t{threads}.sol"));
        let sol_on1 = dir.join(format!("on1_t{threads}.sol"));
        let trace1 = dir.join(format!("trace1_t{threads}.jsonl"));
        let trace2 = dir.join(format!("trace2_t{threads}.jsonl"));

        run_solver_case(&mps, threads, &json_off, Some(&sol_off), None, None);
        run_solver_case(
            &mps,
            threads,
            &json_on1,
            Some(&sol_on1),
            Some(&trace1),
            None,
        );
        run_solver_case(
            &mps,
            threads,
            &json_on2,
            Some(&sol_on1),
            Some(&trace2),
            None,
        );

        let v_off: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&json_off).unwrap_or_default())
                .unwrap_or_default();
        let v_on1: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&json_on1).unwrap_or_default())
                .unwrap_or_default();
        for key in [
            "status",
            "primal_bound",
            "dual_bound",
            "nodes",
            "lp_iters",
            "cuts_applied",
            "work_units",
        ] {
            assert_eq!(v_off.get(key), v_on1.get(key), "threads={threads} {key}");
        }
        assert_eq!(fs::read(&sol_off).ok(), fs::read(&sol_on1).ok());

        let b1 = fs::read(&trace1).unwrap_or_default();
        let b2 = fs::read(&trace2).unwrap_or_default();
        assert_ne!(b1.len(), 0);
        assert_eq!(b1, b2, "threads={threads} trace not byte-identical");

        let lines: Vec<ReplayRecord> = String::from_utf8_lossy(&b1)
            .lines()
            .filter_map(|l| serde_json::from_str(l).ok())
            .collect();
        assert!(lines.len() >= 3);
        assert!(matches!(
            lines.first(),
            Some(ReplayRecord::Header(h)) if h.schema_version == REPLAY_TRACE_SCHEMA_VERSION
        ));
        assert!(matches!(lines.last(), Some(ReplayRecord::Summary(_))));

        let script = repo_root().join("scripts/replay_counterfactual.py");
        let rep = Command::new("python3")
            .args([
                script.to_str().unwrap_or_default(),
                trace1.to_str().unwrap_or_default(),
                "--expect-seed",
                "42",
            ])
            .output();
        assert!(rep.is_ok());
        if let Ok(r) = rep {
            assert!(
                r.status.success(),
                "offline replay failed: {}",
                String::from_utf8_lossy(&r.stderr)
            );
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn replay_trace_enforces_explicit_byte_cap_and_reports_drops() {
    let dir = std::env::temp_dir().join("solver_replay_cap_test");
    let _ = fs::remove_dir_all(&dir);
    assert!(fs::create_dir_all(&dir).is_ok());
    let mps = dir.join("multinode.mps");
    write_multinode_mps(&mps);
    let json_path = dir.join("capped.json");
    let trace_path = dir.join("capped.jsonl");
    let cap = 3_000usize;

    run_solver_case(&mps, "1", &json_path, None, Some(&trace_path), Some(cap));

    let raw = fs::read(&trace_path).unwrap_or_default();
    assert!(
        raw.len() <= cap,
        "serialized replay trace {} bytes exceeded cap {cap}",
        raw.len()
    );
    let records: Vec<ReplayRecord> = String::from_utf8_lossy(&raw)
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect();
    let last = records.last();
    assert!(
        matches!(
            last,
            Some(ReplayRecord::Summary(s))
                if s.max_bytes == cap
                    && raw.len() <= s.bytes_used
                    && s.bytes_used <= cap
                    && s.truncated
                    && s.dropped_events > 0
                    && s.first_dropped_seq.is_some()
        ),
        "expected truncated summary with drops, got {last:?}"
    );
    let _ = fs::remove_dir_all(&dir);
}
