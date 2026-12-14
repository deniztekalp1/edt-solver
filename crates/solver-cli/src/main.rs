//! Command-line interface for the MIP solver (`solve`, `inspect`, `check`).
//!
//! Exit codes:
//! - `0`: Optimal/infeasible/unbounded proven, or `inspect`/`check` succeeded.
//! - `2`: Hit time limit or node limit without proving optimality.
//! - `10`: Verification failure, parse error, or I/O error.

use clap::{Parser, Subcommand};
use solver_core::lp::{LpConfig, LpProblem, LpStatus, solve_lp};
use solver_core::paranoia::DebugSolution;
use solver_core::solve::{SolveConfig, solve_mip};
use solver_core::stats::SolveStatus;
use solver_mps::read_mps_file;
use solver_verify::{CheckTolerances, check_solution, read_sol_file, write_sol_file};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(name = "solver", version, about = "Open-source Rust MIP solver")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Solve a MILP given as `.mps` or `.mps.gz`.
    Solve {
        /// Path to the input `.mps` or `.mps.gz` problem file.
        mps: PathBuf,
        /// Wall-clock time limit in seconds.
        #[arg(long, default_value_t = 60.0)]
        time_limit: f64,
        /// Number of worker threads (1 = deterministic single-threaded).
        #[arg(long, default_value_t = 1)]
        threads: usize,
        /// Fixed random seed for repeatable runs.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Write primal solution in MIPLIB `.sol` format.
        #[arg(long)]
        sol_out: Option<PathBuf>,
        /// Write machine-readable JSON stats.
        #[arg(long)]
        json_out: Option<PathBuf>,
        /// Write structured JSONL trace events for debugging.
        #[arg(long)]
        trace_jsonl: Option<PathBuf>,
        /// Known reference `.sol` file checked live under `--features paranoia`.
        #[arg(long)]
        debug_solution: Option<PathBuf>,
        /// Suppress stdout progress lines.
        #[arg(long)]
        quiet: bool,
    },
    /// Inspect structure and numerical conditioning of an `.mps` or `.mps.gz` file.
    Inspect {
        /// Path to the input `.mps` or `.mps.gz` problem file.
        mps: PathBuf,
        /// Emit machine-readable JSON instead of a human summary.
        #[arg(long)]
        json: bool,
    },
    /// Independently verify a `.sol` file against an `.mps` or `.mps.gz` file.
    Check {
        /// Path to the original `.mps` or `.mps.gz` file.
        mps: PathBuf,
        /// Path to the candidate `.sol` file.
        sol: PathBuf,
        /// Emit machine-readable JSON report.
        #[arg(long)]
        json: bool,
    },
    /// Solve only the continuous LP relaxation of an `.mps` or `.mps.gz` file.
    Lp {
        /// Path to the input `.mps` or `.mps.gz` file.
        mps: PathBuf,
        /// Wall-clock time limit in seconds.
        #[arg(long, default_value_t = 30.0)]
        time_limit: f64,
        /// Fixed random seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
}

fn main() -> ExitCode {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    match run(cli) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::from(10)
        }
    }
}

fn run(cli: Cli) -> Result<ExitCode, String> {
    match cli.command {
        Command::Solve {
            mps,
            time_limit,
            threads,
            seed,
            sol_out,
            json_out,
            trace_jsonl,
            debug_solution,
            quiet,
        } => run_solve(
            &mps,
            time_limit,
            threads,
            seed,
            sol_out.as_deref(),
            json_out.as_deref(),
            trace_jsonl.as_deref(),
            debug_solution.as_deref(),
            quiet,
        ),
        Command::Inspect { mps, json } => run_inspect(&mps, json),
        Command::Check { mps, sol, json } => run_check(&mps, &sol, json),
        Command::Lp {
            mps,
            time_limit,
            seed,
        } => run_lp(&mps, time_limit, seed),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_solve(
    mps: &Path,
    time_limit: f64,
    threads: usize,
    seed: u64,
    sol_out: Option<&Path>,
    json_out: Option<&Path>,
    trace_jsonl: Option<&Path>,
    debug_solution: Option<&Path>,
    quiet: bool,
) -> Result<ExitCode, String> {
    let parse_start = Instant::now();
    let problem = read_mps_file(mps).map_err(|e| format!("failed to parse MPS: {e}"))?;
    let parse_s = parse_start.elapsed().as_secs_f64();

    let debug_sol = match debug_solution {
        Some(path) => {
            let (_obj, vals) = read_sol_file(path, &problem)
                .map_err(|e| format!("failed to read --debug-solution: {e}"))?;
            Some(DebugSolution::new(vals, 1e-6))
        }
        None => None,
    };

    let config = SolveConfig {
        time_limit_s: time_limit,
        threads: threads.max(1),
        seed,
        debug_solution: debug_sol,
        verbose: !quiet,
    };

    let mut output = solve_mip(&problem, &config);
    output.stats.phases.parse_s = parse_s;
    output.stats.wall_time_s += parse_s;

    if let Some(ref sol) = output.solution {
        let report = check_solution(
            &problem,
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
            write_sol_file(sol_path, &problem, sol)
                .map_err(|e| format!("failed to write .sol: {e}"))?;
        }
    }

    if let Some(json_path) = json_out {
        let file =
            File::create(json_path).map_err(|e| format!("failed to create --json-out: {e}"))?;
        serde_json::to_writer_pretty(BufWriter::new(file), &output.stats)
            .map_err(|e| format!("failed to serialize stats JSON: {e}"))?;
    }

    if let Some(trace_path) = trace_jsonl {
        let mut writer = BufWriter::new(
            File::create(trace_path).map_err(|e| format!("failed to create --trace-jsonl: {e}"))?,
        );
        for ev in &output.trace {
            let line = serde_json::to_string(ev)
                .map_err(|e| format!("failed to serialize trace event: {e}"))?;
            writeln!(writer, "{line}").map_err(|e| format!("failed to write trace event: {e}"))?;
        }
    }

    if !quiet {
        println!(
            "instance={} status={:?} dual={:?} primal={:?} nodes={} time={:.4}s",
            output.stats.instance,
            output.stats.status,
            output.stats.dual_bound,
            output.stats.primal_bound,
            output.stats.nodes,
            output.stats.wall_time_s
        );
    }

    let code = match output.stats.status {
        SolveStatus::Optimal | SolveStatus::Infeasible | SolveStatus::Unbounded => {
            ExitCode::SUCCESS
        }
        SolveStatus::TimeLimit | SolveStatus::NodeLimit => ExitCode::from(2),
        SolveStatus::Unknown => ExitCode::from(10),
    };
    Ok(code)
}

fn run_inspect(mps: &Path, json: bool) -> Result<ExitCode, String> {
    let problem = read_mps_file(mps).map_err(|e| format!("failed to parse MPS: {e}"))?;
    let stats = problem.stats();
    if json {
        let out = serde_json::to_string_pretty(&stats)
            .map_err(|e| format!("failed to serialize stats: {e}"))?;
        println!("{out}");
    } else {
        println!("name:       {}", stats.name);
        println!("sense:      {:?}", stats.obj_sense);
        println!(
            "variables:  {} (bin={}, int={}, cont={}, unbounded={})",
            stats.num_vars,
            stats.num_binary,
            stats.num_integer,
            stats.num_continuous,
            stats.num_unbounded_vars
        );
        println!("rows:       {}", stats.num_rows);
        println!(
            "nonzeros:   {} (density={:.4}%)",
            stats.num_nnz,
            stats.density * 100.0
        );
        println!(
            "coeff |a|:  min={:.3e}, max={:.3e}, range={:.3e}",
            stats.min_abs_coeff, stats.max_abs_coeff, stats.coeff_dynamic_range
        );
    }
    Ok(ExitCode::SUCCESS)
}

fn run_check(mps: &Path, sol: &Path, json: bool) -> Result<ExitCode, String> {
    let problem = read_mps_file(mps).map_err(|e| format!("failed to parse MPS: {e}"))?;
    let (claimed_obj, values) =
        read_sol_file(sol, &problem).map_err(|e| format!("failed to parse .sol: {e}"))?;
    let report = check_solution(&problem, &values, claimed_obj, CheckTolerances::default());
    if json {
        let out = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        println!("{out}");
    } else if report.passed {
        println!(
            "PASS obj={:.12e} max_row_viol={:.3e} max_bound_viol={:.3e} max_int_viol={:.3e}",
            report.computed_obj, report.max_row_viol, report.max_bound_viol, report.max_int_viol
        );
    } else {
        println!("FAIL ({} violations):", report.failures.len());
        for f in &report.failures {
            println!("  - {f}");
        }
    }
    if report.passed {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::from(10))
    }
}

fn run_lp(mps: &Path, time_limit: f64, seed: u64) -> Result<ExitCode, String> {
    let t0 = Instant::now();
    let problem = read_mps_file(mps).map_err(|e| format!("failed to parse MPS: {e}"))?;
    let lp = LpProblem::from_mip(&problem, None, None);
    let config = LpConfig {
        time_limit_s: time_limit,
        seed,
        ..LpConfig::default()
    };
    let sol = solve_lp(&lp, &config);
    let elapsed = t0.elapsed().as_secs_f64();
    println!(
        "instance={} status={:?} obj={:.12e} safe_dual={:?} iters={} time={:.4}s",
        problem.name, sol.status, sol.obj_value, sol.safe_dual_bound, sol.iters, elapsed
    );
    match sol.status {
        LpStatus::Optimal | LpStatus::Infeasible | LpStatus::Unbounded => Ok(ExitCode::SUCCESS),
        LpStatus::IterationLimit | LpStatus::TimeLimit => Ok(ExitCode::from(2)),
        LpStatus::NumericalError => Ok(ExitCode::from(10)),
    }
}
