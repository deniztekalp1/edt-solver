//! Command-line interface for the MIP solver (`solve`, `inspect`, `check`, `lp`).
//!
//! Exit codes:
//! - `0`: Optimal/infeasible/unbounded proven, or `inspect`/`check` succeeded.
//! - `2`: Hit time limit, node limit, or LP iteration limit without proving optimality.
//! - `10`: Verification failure, parse error, or I/O error.

use clap::{Args, Parser, Subcommand};
use solver_core::budget::Timer;
use solver_core::lp::{LpConfig, LpProblem, LpStatus, solve_lp};
use solver_core::paranoia::DebugSolution;
use solver_core::solve::{SolveConfig, solve_mip};
use solver_core::stats::SolveStatus;
use solver_core::toggles::SolverToggles;
use solver_mps::read_mps_file;
use solver_verify::{CheckTolerances, check_solution, read_sol_file, write_sol_file};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(name = "solver", version, about = "Open-source Rust MIP solver")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Args)]
struct SolveArgs {
    /// Path to the input `.mps` or `.mps.gz` problem file.
    mps: PathBuf,
    /// Wall-clock time limit in seconds (ignored when `--deterministic` is set).
    #[arg(long, default_value_t = 60.0)]
    time_limit: f64,
    /// Number of worker threads (1 = deterministic single-threaded).
    #[arg(long, default_value_t = 1)]
    threads: usize,
    /// Fixed random seed for repeatable runs.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Disable wall-clock branching so execution depends strictly on deterministic work limits.
    #[arg(long)]
    deterministic: bool,
    /// Optional deterministic B&B node limit.
    #[arg(long)]
    node_limit: Option<u64>,
    /// Optional deterministic LP simplex iteration limit.
    #[arg(long)]
    lp_iteration_limit: Option<u64>,
    /// Comma-separated list of solver components to disable for A/B ablations.
    #[arg(long)]
    disable: Option<String>,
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
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Solve a MILP given as `.mps` or `.mps.gz`.
    Solve(Box<SolveArgs>),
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
        Command::Solve(args) => run_solve(&args),
        Command::Inspect { mps, json } => run_inspect(&mps, json),
        Command::Check { mps, sol, json } => run_check(&mps, &sol, json),
        Command::Lp {
            mps,
            time_limit,
            seed,
        } => run_lp(&mps, time_limit, seed),
    }
}

fn run_solve(args: &SolveArgs) -> Result<ExitCode, String> {
    let parse_timer = Timer::start();
    let problem = read_mps_file(&args.mps).map_err(|e| format!("failed to parse MPS: {e}"))?;
    let parse_s = parse_timer.elapsed_s();

    let debug_sol = match args.debug_solution.as_deref() {
        Some(path) => {
            let (_obj, vals) = read_sol_file(path, &problem)
                .map_err(|e| format!("failed to read --debug-solution: {e}"))?;
            Some(DebugSolution::new(vals, 1e-6))
        }
        None => None,
    };

    let toggles = match args.disable.as_deref() {
        Some(csv) => SolverToggles::from_disable_csv(csv)?,
        None => SolverToggles::default(),
    };

    let config = SolveConfig {
        time_limit_s: args.time_limit,
        threads: args.threads.max(1),
        seed: args.seed,
        deterministic: args.deterministic,
        node_limit: args.node_limit,
        lp_iter_limit: args.lp_iteration_limit,
        debug_solution: debug_sol,
        verbose: !args.quiet,
        toggles,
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
        if let Some(sol_path) = args.sol_out.as_deref() {
            write_sol_file(sol_path, &problem, sol)
                .map_err(|e| format!("failed to write .sol: {e}"))?;
        }
    }

    if let Some(json_path) = args.json_out.as_deref() {
        let file =
            File::create(json_path).map_err(|e| format!("failed to create --json-out: {e}"))?;
        serde_json::to_writer_pretty(BufWriter::new(file), &output.stats)
            .map_err(|e| format!("failed to serialize stats JSON: {e}"))?;
    }

    if let Some(trace_path) = args.trace_jsonl.as_deref() {
        let mut writer = BufWriter::new(
            File::create(trace_path).map_err(|e| format!("failed to create --trace-jsonl: {e}"))?,
        );
        for ev in &output.trace {
            let line = serde_json::to_string(ev)
                .map_err(|e| format!("failed to serialize trace event: {e}"))?;
            writeln!(writer, "{line}").map_err(|e| format!("failed to write trace event: {e}"))?;
        }
    }

    if !args.quiet {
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
        SolveStatus::TimeLimit | SolveStatus::NodeLimit | SolveStatus::IterationLimit => {
            ExitCode::from(2)
        }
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
    let t0 = Timer::start();
    let problem = read_mps_file(mps).map_err(|e| format!("failed to parse MPS: {e}"))?;
    let lp = LpProblem::from_mip(&problem, None, None);
    let config = LpConfig {
        time_limit_s: time_limit,
        seed,
        ..LpConfig::default()
    };
    let sol = solve_lp(&lp, &config);
    let elapsed = t0.elapsed_s();
    println!(
        "instance={} status={:?} obj={:.12e} safe_dual={:?} iters={} time={:.4}s",
        problem.name,
        sol.status,
        sol.obj_value,
        sol.safe_dual_bound.map(solver_core::ExactLpDual::value),
        sol.iters,
        elapsed
    );
    match sol.status {
        LpStatus::Optimal | LpStatus::DualCutoff | LpStatus::Infeasible | LpStatus::Unbounded => {
            Ok(ExitCode::SUCCESS)
        }
        LpStatus::IterationLimit | LpStatus::TimeLimit => Ok(ExitCode::from(2)),
        LpStatus::NumericalError => Ok(ExitCode::from(10)),
    }
}

#[cfg(test)]
mod tests {
    use solver_core::index::ColIdx;
    use solver_core::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use solver_core::solve::{SolveConfig, solve_mip};
    use solver_core::stats::{SolveStats, SolveStatus};

    #[test]
    fn solve_stats_telemetry_serializes_and_roundtrips_json() {
        let weights = [7.0, 6.0, 5.0, 5.0, 4.0, 4.0, 3.0, 3.0, 2.0, 2.0];
        let profits = [-11.0, -9.0, -8.0, -7.0, -6.0, -5.0, -4.0, -4.0, -3.0, -2.0];
        let vars: Vec<Variable> = profits
            .iter()
            .enumerate()
            .map(|(i, &profit)| Variable {
                name: format!("x{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: profit,
            })
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "cap1".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 15.0,
                cols: (0..weights.len()).map(|i| ColIdx(i as u32)).collect(),
                vals: weights.to_vec(),
            },
            ConstraintRow {
                name: "odd_pair".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 3.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(4), ColIdx(5), ColIdx(8)],
                vals: vec![2.0, 2.0, 2.0, 2.0, 2.0],
            },
        ];
        let prob = MipProblem::new(
            "cli_json_tel".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let out = solve_mip(&prob, &SolveConfig::default());
        assert_eq!(out.stats.status, SolveStatus::Optimal);

        let json = serde_json::to_string_pretty(&out.stats).unwrap_or_default();
        assert!(json.contains("\"lp\""));
        assert!(json.contains("\"search\""));
        assert!(json.contains("\"root_bound_before_cuts\""));
        assert!(json.contains("\"root_bound_after_cuts\""));
        assert!(json.contains("\"strong_branch_calls\""));
        assert!(json.contains("\"bound_gain\""));

        let decoded: Result<SolveStats, _> = serde_json::from_str(&json);
        assert!(decoded.is_ok(), "roundtrip failed: {decoded:?}");
        if let Ok(rt) = decoded {
            assert_eq!(rt.telemetry.lp.solves, out.stats.telemetry.lp.solves);
            assert_eq!(
                rt.telemetry.lp.warm_starts,
                out.stats.telemetry.lp.warm_starts
            );
            assert_eq!(
                rt.telemetry.search.max_depth,
                out.stats.telemetry.search.max_depth
            );
            assert_eq!(
                rt.telemetry.search.peak_open_nodes,
                out.stats.telemetry.search.peak_open_nodes
            );
        }
    }

    #[test]
    fn legacy_solve_stats_json_without_new_telemetry_deserializes() {
        let legacy = r#"{
            "solver": "solver",
            "version": "0.1.0",
            "instance": "old",
            "status": "OPTIMAL",
            "primal_bound": -10.0,
            "dual_bound": -10.0,
            "gap_pct": 0.0,
            "nodes": 5,
            "lp_iters": 42,
            "cuts_applied": 2,
            "wall_time_s": 0.01,
            "seed": 42,
            "threads": 1,
            "phases": {
                "parse_s": 0.001,
                "presolve_s": 0.001,
                "root_lp_s": 0.002,
                "cuts_s": 0.002,
                "search_s": 0.004
            },
            "telemetry": {
                "cuts_by_family": {
                    "gmi": { "generated": 4, "applied": 2, "time_s": 0.001 }
                }
            }
        }"#;
        let parsed: Result<SolveStats, _> = serde_json::from_str(legacy);
        assert!(parsed.is_ok(), "legacy JSON failed to parse: {parsed:?}");
        if let Ok(stats) = parsed {
            assert_eq!(stats.telemetry.lp.solves, 0);
            assert_eq!(stats.telemetry.search.strong_branch_calls, 0);
            assert_eq!(stats.telemetry.search.root_bound_after_cuts, None);
            assert!(
                stats
                    .telemetry
                    .cuts_by_family
                    .get("gmi")
                    .is_some_and(|c| c.bound_gain == 0.0)
            );
        }
    }
}
