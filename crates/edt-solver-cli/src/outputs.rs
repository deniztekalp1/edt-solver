//! Live JSONL trace streaming, signal interruption setup, and atomic CLI output writers.

use edt_solver_core::budget::{clear_interrupt, request_interrupt};
use edt_solver_core::problem::MipProblem;
use edt_solver_core::solve::SolveOutput;
use edt_solver_core::stats::{SolveStats, TraceEvent};
use edt_solver_verify::{CheckTolerances, check_solution, write_sol_file};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Once;

static SIGNAL_HANDLER_INIT: Once = Once::new();

/// Installs a safe process-wide `SIGINT`/`SIGTERM` handler that requests graceful solver
/// interruption, and clears any stale interrupt flag before starting a new solve.
pub(crate) fn init_interrupt_handler() -> Result<(), String> {
    let mut init_err: Option<String> = None;
    SIGNAL_HANDLER_INIT.call_once(|| {
        if let Err(err) = ctrlc::set_handler(request_interrupt) {
            init_err = Some(format!("failed to install signal handler: {err}"));
        }
    });
    if let Some(err) = init_err {
        return Err(err);
    }
    clear_interrupt();
    Ok(())
}

/// Live line-flushed JSONL writer fed directly by `solve_mip_with_trace_sink`.
pub(crate) struct LiveTraceWriter {
    writer: BufWriter<File>,
    first_error: Option<String>,
}

impl LiveTraceWriter {
    pub(crate) fn create(path: &Path) -> Result<Self, String> {
        let file =
            File::create(path).map_err(|e| format!("failed to create --trace-jsonl: {e}"))?;
        Ok(Self {
            writer: BufWriter::new(file),
            first_error: None,
        })
    }

    pub(crate) fn write_event(&mut self, ev: &TraceEvent) {
        if self.first_error.is_some() {
            return;
        }
        let line = match serde_json::to_string(ev) {
            Ok(s) => s,
            Err(err) => {
                self.first_error = Some(format!("failed to serialize trace event: {err}"));
                return;
            }
        };
        if let Err(err) = writeln!(self.writer, "{line}").and_then(|()| self.writer.flush()) {
            self.first_error = Some(format!("failed to write trace event: {err}"));
        }
    }

    pub(crate) fn finish(mut self) -> Result<(), String> {
        if let Some(err) = self.first_error {
            return Err(err);
        }
        self.writer
            .flush()
            .map_err(|e| format!("failed to flush --trace-jsonl: {e}"))
    }
}

fn atomic_temp_path(target: &Path) -> PathBuf {
    let pid = std::process::id();
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("stats.json");
    let tmp_name = format!(".{file_name}.{pid}.tmp");
    match target.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    }
}

/// Atomically writes `stats` as pretty JSON to `target` via a sibling temp file + rename.
pub(crate) fn write_json_atomic(target: &Path, stats: &SolveStats) -> Result<(), String> {
    let tmp_path = atomic_temp_path(target);
    let write_res = (|| -> Result<(), String> {
        let file = File::create(&tmp_path)
            .map_err(|e| format!("failed to create temp file for --json-out: {e}"))?;
        let mut writer = BufWriter::new(file);
        serde_json::to_writer_pretty(&mut writer, stats)
            .map_err(|e| format!("failed to serialize stats JSON: {e}"))?;
        writer
            .flush()
            .map_err(|e| format!("failed to flush --json-out: {e}"))?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp_path, target) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("failed to finalize --json-out: {err}"));
    }
    Ok(())
}

/// Writes diagnostics (`--json-out`, `--replay-trace`) before solution verification so any
/// internal check failure leaves full telemetry on disk, then verifies and writes `--sol-out`.
pub(crate) fn write_solve_outputs(
    json_out: Option<&Path>,
    replay_trace: Option<&Path>,
    sol_out: Option<&Path>,
    problem: &MipProblem,
    output: &SolveOutput,
) -> Result<(), String> {
    if let Some(json_path) = json_out {
        write_json_atomic(json_path, &output.stats)?;
    }

    if let Some(replay_path) = replay_trace {
        let trace = output
            .replay_trace
            .as_ref()
            .ok_or_else(|| "missing replay trace output".to_string())?;
        let mut writer = BufWriter::new(
            File::create(replay_path)
                .map_err(|e| format!("failed to create --replay-trace: {e}"))?,
        );
        for rec in &trace.records {
            let line = serde_json::to_string(rec)
                .map_err(|e| format!("failed to serialize replay record: {e}"))?;
            writeln!(writer, "{line}")
                .map_err(|e| format!("failed to write replay record: {e}"))?;
        }
        writer
            .flush()
            .map_err(|e| format!("failed to flush --replay-trace: {e}"))?;
    }

    if let Some(ref sol) = output.solution {
        let report = check_solution(
            problem,
            &sol.values,
            Some(sol.obj_value),
            CheckTolerances::default(),
        );
        if !report.passed {
            return Err(format!(
                "internal solution check failed: {}",
                report.failures.join("; ")
            ));
        }
        if let Some(sol_path) = sol_out {
            write_sol_file(sol_path, problem, sol)
                .map_err(|e| format!("failed to write .sol: {e}"))?;
        }
    }
    Ok(())
}
