//! Command-line interface for the MIP solver (`solve`, `inspect`, `check`, `lp`, `gpu-bench`).
//!
//! Exit codes:
//! - `0`: Optimal/infeasible/unbounded proven, or `inspect`/`check`/`gpu-bench` succeeded.
//! - `2`: Hit time, node, LP iteration, or work limit without proving optimality.
//! - `3`: Solver terminated with `Unknown` status.
//! - `10`: Verification failure, parse error, or I/O error.

mod outputs;

use clap::{Args, Parser, Subcommand, ValueEnum};
use edt_solver_core::budget::{Budget, Timer};
use edt_solver_core::gpu::{GpuBackend, GpuPrimalConfig, run_batched_primal_search};
use edt_solver_core::lp::{
    LpConfig, LpMethod, LpProblem, LpStatus, ScaledLpModel, solve_lp,
    solve_lp_barrier_with_crossover,
};
use edt_solver_core::paranoia::DebugSolution;
use edt_solver_core::presolve::{PresolveStatus, presolve_mip_with_budget};
use edt_solver_core::replay_trace::{DEFAULT_REPLAY_TRACE_MAX_BYTES, ReplayTraceConfig};
use edt_solver_core::solve::{SolveConfig, solve_mip_with_trace_sink};
use edt_solver_core::stats::{SolveStatus, TraceEvent};
use edt_solver_core::toggles::SolverToggles;
use edt_solver_mps::read_mps_file;
use edt_solver_verify::{CheckTolerances, check_solution, read_sol_file, write_sol_file};
use outputs::{
    LiveTraceWriter, install_interrupt_handler, verify_and_write_solution, write_diagnostic_outputs,
};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use tracing_subscriber::EnvFilter;

const DEFAULT_HEARTBEAT_S: f64 = 2.0;

#[derive(Debug, Parser)]
#[command(name = "edt-solver", version, about = "Open-source Rust MIP solver")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

fn parse_time_limit(raw: &str) -> Result<f64, String> {
    let val: f64 = raw
        .parse()
        .map_err(|_| format!("invalid --time-limit '{raw}'"))?;
    if !val.is_finite() || val < 0.0 {
        return Err(format!("--time-limit must be finite and >= 0, got '{raw}'"));
    }
    Ok(val)
}

fn parse_heartbeat_s(raw: &str) -> Result<f64, String> {
    let val: f64 = raw
        .parse()
        .map_err(|_| format!("invalid --heartbeat-s '{raw}'"))?;
    if !val.is_finite() || val < 0.0 {
        return Err(format!(
            "--heartbeat-s must be finite and >= 0, got '{raw}'"
        ));
    }
    Ok(val)
}

fn parse_primal_cutoff(raw: &str) -> Result<f64, String> {
    let val: f64 = raw
        .parse()
        .map_err(|_| format!("invalid --primal-cutoff '{raw}'"))?;
    if !val.is_finite() {
        return Err(format!("--primal-cutoff must be finite, got '{raw}'"));
    }
    Ok(val)
}

#[derive(Debug, Args)]
#[allow(clippy::struct_excessive_bools)]
struct SolveArgs {
    /// Path to the input `.mps` or `.mps.gz` problem file.
    mps: PathBuf,
    /// Wall-clock time limit in seconds (ignored when `--deterministic` is set).
    #[arg(long, default_value_t = 60.0, value_parser = parse_time_limit)]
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
    /// Optional deterministic work-unit limit.
    #[arg(long)]
    work_limit: Option<u64>,
    /// Comma-separated list of solver components to disable for A/B ablations.
    #[arg(long)]
    disable: Option<String>,
    /// Write primal solution in MIPLIB `.sol` format.
    #[arg(long)]
    sol_out: Option<PathBuf>,
    /// Write machine-readable JSON stats.
    #[arg(long)]
    json_out: Option<PathBuf>,
    /// Write structured JSONL trace events live as they occur.
    #[arg(long)]
    trace_jsonl: Option<PathBuf>,
    /// Live heartbeat interval in seconds when `--trace-jsonl` is enabled (0 disables; default 2.0).
    #[arg(long, value_parser = parse_heartbeat_s)]
    heartbeat_s: Option<f64>,
    /// Write opt-in versioned, byte-bounded counterfactual replay trace JSONL.
    #[arg(long)]
    replay_trace: Option<PathBuf>,
    /// Explicit serialized byte budget for `--replay-trace`.
    #[arg(long, default_value_t = DEFAULT_REPLAY_TRACE_MAX_BYTES)]
    replay_trace_max_bytes: usize,
    /// Known reference `.sol` file checked live under `--features paranoia`.
    #[arg(long)]
    debug_solution: Option<PathBuf>,
    /// Suppress stdout progress lines.
    #[arg(long)]
    quiet: bool,
    /// Run a deterministic pre-search batched GPU primal epoch (CPU fallback if built without `--features gpu`).
    #[arg(long)]
    gpu: bool,
    /// Stop after presolve without running LP or B&B search.
    #[arg(long)]
    presolve_only: bool,
    /// Root LP algorithm (`auto`, `dual`, or `barrier`).
    #[arg(long, value_enum, default_value_t = LpMethodArg::Auto)]
    lp_method: LpMethodArg,
    /// Opt-in read-only shadow cut pool study (retains unselected/retired cuts and emits telemetry).
    #[arg(long)]
    shadow_cut_pool: bool,
    /// Opt-in oracle primal cutoff in original objective space (prunes worse branches without emitting a fake .sol).
    #[arg(long, allow_hyphen_values = true, value_parser = parse_primal_cutoff)]
    primal_cutoff: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum LpMethodArg {
    Auto,
    Dual,
    Barrier,
}

impl From<LpMethodArg> for LpMethod {
    fn from(value: LpMethodArg) -> Self {
        match value {
            LpMethodArg::Auto => Self::Auto,
            LpMethodArg::Dual => Self::DualSimplex,
            LpMethodArg::Barrier => Self::Barrier,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum BackendArg {
    Auto,
    Gpu,
    Cpu,
}

impl From<BackendArg> for GpuBackend {
    fn from(value: BackendArg) -> Self {
        match value {
            BackendArg::Auto => Self::Auto,
            BackendArg::Gpu => Self::MetalGpu,
            BackendArg::Cpu => Self::CpuReference,
        }
    }
}

#[derive(Debug, Args)]
struct GpuBenchArgs {
    /// Path to the input `.mps` or `.mps.gz` problem file.
    mps: PathBuf,
    /// Number of parallel seeded trajectories to execute in a single batch.
    #[arg(long, default_value_t = 256)]
    trajectories: u32,
    /// Number of local-search steps per trajectory.
    #[arg(long, default_value_t = 120)]
    steps: u32,
    /// Fixed RNG seed for deterministic trajectory initialization and search.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Execution backend (`auto`, `gpu`, or `cpu`).
    #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
    backend: BackendArg,
    /// Emit machine-readable JSON instead of a human text summary.
    #[arg(long)]
    json: bool,
    /// Optional path to write the best verified primal solution in MIPLIB `.sol` format.
    #[arg(long)]
    sol_out: Option<PathBuf>,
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
        #[arg(long, default_value_t = 30.0, value_parser = parse_time_limit)]
        time_limit: f64,
        /// Fixed random seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// LP algorithm (`auto`, `dual`, or `barrier`).
        #[arg(long, value_enum, default_value_t = LpMethodArg::Auto)]
        lp_method: LpMethodArg,
    },
    /// Benchmark batched primal Feasibility Jump on Apple Metal GPU vs CPU reference.
    GpuBench(GpuBenchArgs),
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
            lp_method,
        } => run_lp(&mps, time_limit, seed, lp_method.into()),
        Command::GpuBench(args) => run_gpu_bench(&args),
    }
}

fn run_solve(args: &SolveArgs) -> Result<ExitCode, String> {
    install_interrupt_handler()?;
    edt_solver_core::budget::clear_interrupt();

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

    let toggles = args.disable.as_deref().map_or_else(
        || Ok(SolverToggles::default()),
        SolverToggles::from_disable_csv,
    )?;

    if args.gpu && !args.quiet && !cfg!(feature = "gpu") {
        eprintln!(
            "info: --gpu requested on build without `--features gpu`; using deterministic CPU multi-trajectory fallback"
        );
    }

    let config = SolveConfig {
        time_limit_s: args.time_limit,
        threads: args.threads.max(1),
        seed: args.seed,
        deterministic: args.deterministic,
        node_limit: args.node_limit,
        lp_iter_limit: args.lp_iteration_limit,
        work_limit: args.work_limit,
        clock_scale: 1.0,
        debug_solution: debug_sol,
        verbose: !args.quiet,
        enable_gpu: args.gpu,
        presolve_only: args.presolve_only,
        toggles,
        lp_method: args.lp_method.into(),
        replay_trace: args.replay_trace.is_some().then_some(ReplayTraceConfig {
            max_bytes: args.replay_trace_max_bytes,
        }),
        shadow_cut_pool: args.shadow_cut_pool,
        initial_primal_cutoff: args.primal_cutoff,
    };

    let mut live_trace = args
        .trace_jsonl
        .as_deref()
        .map(LiveTraceWriter::create)
        .transpose()?;
    let heartbeat_interval = if live_trace.is_some() {
        let iv = args.heartbeat_s.unwrap_or(DEFAULT_HEARTBEAT_S);
        (iv > 0.0).then_some(iv)
    } else {
        None
    };

    let mut output = if let Some(ref mut writer) = live_trace {
        let mut sink = |ev: &TraceEvent| writer.write_event(ev);
        solve_mip_with_trace_sink(&problem, &config, Some(&mut sink), heartbeat_interval)
    } else {
        solve_mip_with_trace_sink(&problem, &config, None, None)
    };
    if let Some(writer) = live_trace {
        writer.finish()?;
    }

    output.stats.phases.parse_s = parse_s;
    output.stats.wall_time_s += parse_s;

    write_diagnostic_outputs(
        args.json_out.as_deref(),
        args.replay_trace.as_deref(),
        &output,
    )?;
    verify_and_write_solution(args.sol_out.as_deref(), &problem, &output)?;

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

    Ok(exit_code_for_status(output.stats.status))
}

fn exit_code_for_status(status: SolveStatus) -> ExitCode {
    match status {
        SolveStatus::Optimal | SolveStatus::Infeasible | SolveStatus::Unbounded => {
            ExitCode::SUCCESS
        }
        SolveStatus::TimeLimit
        | SolveStatus::NodeLimit
        | SolveStatus::IterationLimit
        | SolveStatus::WorkLimit
        | SolveStatus::Interrupted => ExitCode::from(2),
        SolveStatus::Unknown => ExitCode::from(3),
    }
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

fn run_lp(mps: &Path, time_limit: f64, seed: u64, lp_method: LpMethod) -> Result<ExitCode, String> {
    let t0 = Timer::start();
    let problem = read_mps_file(mps).map_err(|e| format!("failed to parse MPS: {e}"))?;
    let lp = LpProblem::from_mip(&problem, None, None);
    let config = LpConfig {
        time_limit_s: time_limit,
        seed,
        ..LpConfig::default()
    };
    let sol = match lp_method {
        LpMethod::Barrier => solve_lp_barrier_with_crossover(&lp, &config).1,
        LpMethod::Auto | LpMethod::DualSimplex => solve_lp(&lp, &config),
    };
    let elapsed = t0.elapsed_s();
    println!(
        "instance={} status={:?} obj={:.12e} safe_dual={:?} iters={} time={:.4}s",
        problem.name,
        sol.status,
        sol.obj_value,
        sol.safe_dual_bound.map(edt_solver_core::ExactLpDual::value),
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

fn run_gpu_bench(args: &GpuBenchArgs) -> Result<ExitCode, String> {
    let parse_timer = Timer::start();
    let problem = read_mps_file(&args.mps).map_err(|e| format!("failed to parse MPS: {e}"))?;
    let parse_s = parse_timer.elapsed_s();

    let pre_timer = Timer::start();
    let pre = presolve_mip_with_budget(&problem, None, Budget::wall_clock(10.0));
    let presolve_s = pre_timer.elapsed_s();

    if pre.status == PresolveStatus::Infeasible {
        println!(
            "instance={} presolve=Infeasible parse={parse_s:.4}s presolve={presolve_s:.4}s",
            problem.name
        );
        return Ok(ExitCode::SUCCESS);
    }
    if pre.status == PresolveStatus::Solved {
        let obj = pre
            .fixed_solution
            .as_ref()
            .map(|vals| -> Result<f64, String> {
                let rep = check_solution(&problem, vals, None, CheckTolerances::default());
                if !rep.passed {
                    return Err(format!(
                        "presolve solution check failed: {}",
                        rep.failures.join("; ")
                    ));
                }
                Ok(rep.computed_obj)
            })
            .transpose()?;
        println!(
            "instance={} presolve=Solved verified_obj={obj:?} parse={parse_s:.4}s presolve={presolve_s:.4}s",
            problem.name
        );
        return Ok(ExitCode::SUCCESS);
    }

    let lp = LpProblem::from_mip(&pre.reduced, None, None);
    let scaled = ScaledLpModel::from_lp(&lp);
    let config = GpuPrimalConfig {
        trajectories: args.trajectories,
        steps: args.steps,
        seed: args.seed,
        backend: args.backend.into(),
    };
    let out = run_batched_primal_search(&problem, &pre.reduced, &pre.map, scaled, None, config);

    if let Some((obj, ref vals)) = out.best_solution {
        let verify_rep = check_solution(&problem, vals, Some(obj), CheckTolerances::default());
        if !verify_rep.passed {
            return Err(format!(
                "edt-solver-verify failed on GPU/CPU candidate: {}",
                verify_rep.failures.join("; ")
            ));
        }
        if let Some(sol_path) = args.sol_out.as_deref() {
            let sol = edt_solver_core::solve::Solution {
                obj_value: obj,
                values: vals.clone(),
            };
            write_sol_file(sol_path, &problem, &sol)
                .map_err(|e| format!("failed to write .sol: {e}"))?;
        }
    }

    print_gpu_bench_output(
        &problem.name,
        [pre.reduced.num_vars(), lp.num_rows, lp.row_vals.len()],
        [parse_s, presolve_s],
        &out.report,
        args.json,
    )?;

    Ok(ExitCode::SUCCESS)
}

fn print_gpu_bench_output(
    name: &str,
    dims: [usize; 3],
    timings: [f64; 2],
    r: &edt_solver_core::gpu::GpuPrimalReport,
    json: bool,
) -> Result<(), String> {
    let [cols, rows, nnz] = dims;
    let [parse_s, presolve_s] = timings;
    if json {
        let payload = serde_json::json!({
            "instance": name,
            "presolved_cols": cols,
            "presolved_rows": rows,
            "presolved_nnz": nnz,
            "parse_s": parse_s,
            "presolve_s": presolve_s,
            "report": r,
        });
        let text = serde_json::to_string_pretty(&payload)
            .map_err(|e| format!("failed to serialize gpu-bench JSON: {e}"))?;
        println!("{text}");
    } else {
        println!(
            "instance={} cols={} rows={} nnz={} backend={:?} adapter=\"{}\" \
             traj={} steps={} feasible={} verified={} distinct={} best_obj={:?} \
             upload={:.4}s kernel={:.4}s readback={:.4}s verify={:.4}s total={:.4}s \
             throughput={:.1} traj-steps/s",
            name,
            cols,
            rows,
            nnz,
            r.backend_used,
            r.adapter_name,
            r.trajectories_run,
            r.steps_per_trajectory,
            r.feasible_trajectories,
            r.verified_incumbents,
            r.distinct_verified_solutions,
            r.best_verified_obj,
            r.upload_s,
            r.kernel_s,
            r.readback_s,
            r.verify_s,
            r.total_s,
            r.traj_steps_per_sec,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use edt_solver_core::index::ColIdx;
    use edt_solver_core::problem::{
        ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable,
    };
    use edt_solver_core::solve::{SolveConfig, solve_mip};
    use edt_solver_core::stats::{SolveStats, SolveStatus};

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
        assert!(json.contains("\"work_units\""));
        assert!(out.stats.work_units > 0);
        assert!(json.contains("\"lp\""));
        assert!(json.contains("\"search\""));
        assert!(json.contains("\"root_bound_before_cuts\""));
        assert!(json.contains("\"root_bound_after_cuts\""));
        assert!(json.contains("\"strong_branch_calls\""));
        assert!(json.contains("\"bound_gain\""));

        let decoded: Result<SolveStats, _> = serde_json::from_str(&json);
        assert!(decoded.is_ok(), "roundtrip failed: {decoded:?}");
        if let Ok(rt) = decoded {
            assert_eq!(rt.work_units, out.stats.work_units);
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
    fn cli_rejects_enable_flag_and_supports_disabling_block_projection() {
        use super::{Cli, Command};
        use clap::Parser;
        use edt_solver_core::toggles::{Component, SolverToggles};

        assert!(
            Cli::try_parse_from(["edt-solver", "solve", "dummy.mps", "--block-projection"])
                .is_err(),
            "block projection runs automatically by default with no opt-in CLI flag"
        );
        let parsed = Cli::try_parse_from([
            "edt-solver",
            "solve",
            "dummy.mps",
            "--disable",
            "block_projection",
        ]);
        assert!(parsed.is_ok());
        if let Ok(cli) = parsed {
            match cli.command {
                Command::Solve(args) => {
                    let toggles = args
                        .disable
                        .as_deref()
                        .map(SolverToggles::from_disable_csv)
                        .transpose()
                        .ok()
                        .flatten();
                    assert!(toggles.is_some());
                    if let Some(t) = toggles {
                        assert!(!t.is_enabled(Component::BlockProjection));
                    }
                }
                other => assert!(matches!(other, Command::Solve(_))),
            }
        }
    }

    #[test]
    fn cli_parses_lp_method_barrier_flag() {
        use super::{Cli, Command, LpMethodArg};
        use clap::Parser;

        let parsed = Cli::try_parse_from([
            "edt-solver",
            "solve",
            "dummy.mps",
            "--lp-method",
            "barrier",
            "--disable",
            "barrier",
        ]);
        assert!(parsed.is_ok(), "failed to parse --lp-method: {parsed:?}");
        if let Ok(cli) = parsed {
            match cli.command {
                Command::Solve(args) => {
                    assert_eq!(args.lp_method, LpMethodArg::Barrier);
                    assert_eq!(args.disable.as_deref(), Some("barrier"));
                }
                other => assert!(matches!(other, Command::Solve(_))),
            }
        }
    }

    #[test]
    fn cli_parses_disable_and_rejects_removed_enable_flag() {
        use super::{Cli, Command};
        use clap::Parser;
        use edt_solver_core::toggles::{Component, SolverToggles};

        let parsed = Cli::try_parse_from([
            "edt-solver",
            "solve",
            "dummy.mps",
            "--disable",
            "row_aggregation_cleanup,heur_adaptive_fix_rate",
        ]);
        assert!(parsed.is_ok(), "failed to parse --disable: {parsed:?}");
        if let Ok(cli) = parsed {
            match cli.command {
                Command::Solve(args) => {
                    assert_eq!(
                        args.disable.as_deref(),
                        Some("row_aggregation_cleanup,heur_adaptive_fix_rate")
                    );
                    let toggles = args.disable.as_deref().map_or_else(
                        || Ok(SolverToggles::default()),
                        SolverToggles::from_disable_csv,
                    );
                    assert!(toggles.is_ok());
                    if let Ok(t) = toggles {
                        assert!(t.is_enabled(Component::RowAggregation));
                        assert!(!t.is_enabled(Component::RowAggregationCleanup));
                        assert!(!t.is_enabled(Component::HeurAdaptiveFixRate));
                    }
                }
                other => assert!(matches!(other, Command::Solve(_))),
            }
        }

        let rejected = Cli::try_parse_from([
            "edt-solver",
            "solve",
            "dummy.mps",
            "--enable",
            "row_aggregation",
        ]);
        assert!(rejected.is_err(), "--enable flag must be rejected by clap");
    }

    #[test]
    fn cli_parses_work_limit_flag() {
        use super::{Cli, Command};
        use clap::Parser;

        let parsed = Cli::try_parse_from([
            "edt-solver",
            "solve",
            "dummy.mps",
            "--deterministic",
            "--work-limit",
            "12345",
        ]);
        assert!(parsed.is_ok(), "failed to parse --work-limit: {parsed:?}");
        if let Ok(cli) = parsed {
            match cli.command {
                Command::Solve(args) => {
                    assert!(args.deterministic);
                    assert_eq!(args.work_limit, Some(12_345));
                }
                other => assert!(matches!(other, Command::Solve(_))),
            }
        }
    }

    #[test]
    fn cli_parses_replay_trace_flags() {
        use super::{Cli, Command};
        use clap::Parser;

        let parsed = Cli::try_parse_from([
            "edt-solver",
            "solve",
            "dummy.mps",
            "--replay-trace",
            "out.jsonl",
            "--replay-trace-max-bytes",
            "8192",
        ]);
        assert!(parsed.is_ok(), "failed to parse --replay-trace: {parsed:?}");
        if let Ok(cli) = parsed {
            match cli.command {
                Command::Solve(args) => {
                    assert_eq!(
                        args.replay_trace.as_deref(),
                        Some(std::path::Path::new("out.jsonl"))
                    );
                    assert_eq!(args.replay_trace_max_bytes, 8_192);
                }
                other => assert!(matches!(other, Command::Solve(_))),
            }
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
            assert_eq!(stats.work_units, 0);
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

    #[test]
    fn cli_rejects_invalid_time_limit_values() {
        use super::Cli;
        use clap::Parser;

        for bad in ["nan", "NaN", "inf", "-inf", "-1.0"] {
            assert!(
                Cli::try_parse_from(["edt-solver", "solve", "dummy.mps", "--time-limit", bad])
                    .is_err(),
                "solve accepted invalid --time-limit {bad}"
            );
            assert!(
                Cli::try_parse_from(["edt-solver", "lp", "dummy.mps", "--time-limit", bad])
                    .is_err(),
                "lp accepted invalid --time-limit {bad}"
            );
        }
        assert!(
            Cli::try_parse_from(["edt-solver", "solve", "dummy.mps", "--time-limit", "0"]).is_ok(),
            "solve rejected valid --time-limit 0"
        );
    }

    #[test]
    fn exit_code_for_status_separates_unknown_from_io_errors() {
        use super::exit_code_for_status;
        use std::process::ExitCode;

        let dbg = |code: ExitCode| format!("{code:?}");
        for status in [
            SolveStatus::Optimal,
            SolveStatus::Infeasible,
            SolveStatus::Unbounded,
        ] {
            assert_eq!(dbg(exit_code_for_status(status)), dbg(ExitCode::SUCCESS));
        }
        for status in [
            SolveStatus::TimeLimit,
            SolveStatus::NodeLimit,
            SolveStatus::IterationLimit,
            SolveStatus::WorkLimit,
            SolveStatus::Interrupted,
        ] {
            assert_eq!(dbg(exit_code_for_status(status)), dbg(ExitCode::from(2)));
        }
        assert_eq!(
            dbg(exit_code_for_status(SolveStatus::Unknown)),
            dbg(ExitCode::from(3))
        );
    }

    #[test]
    fn cli_parses_and_validates_heartbeat_s_flag() {
        use super::{Cli, Command};
        use clap::Parser;

        for bad in ["nan", "inf", "-0.5"] {
            assert!(
                Cli::try_parse_from(["edt-solver", "solve", "dummy.mps", "--heartbeat-s", bad])
                    .is_err(),
                "accepted invalid --heartbeat-s {bad}"
            );
        }
        let parsed = Cli::try_parse_from([
            "edt-solver",
            "solve",
            "dummy.mps",
            "--trace-jsonl",
            "t.jsonl",
            "--heartbeat-s",
            "0.25",
        ]);
        assert!(parsed.is_ok(), "failed to parse --heartbeat-s: {parsed:?}");
        if let Ok(cli) = parsed {
            match cli.command {
                Command::Solve(args) => assert_eq!(args.heartbeat_s, Some(0.25)),
                other => assert!(matches!(other, Command::Solve(_))),
            }
        }
    }

    #[test]
    fn diagnostic_outputs_persist_when_solution_verification_fails() {
        use super::outputs::{verify_and_write_solution, write_diagnostic_outputs};
        use edt_solver_core::solve::Solution;
        use std::fs;

        let prob = MipProblem::new(
            "check_fail_test".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![Variable {
                name: "x0".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -1.0,
            }],
            vec![ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 0.0,
                cols: vec![ColIdx(0)],
                vals: vec![1.0],
            }],
        );
        let mut out = solve_mip(&prob, &SolveConfig::default());
        out.solution = Some(Solution {
            obj_value: -1.0,
            values: vec![1.0],
        });

        let dir = std::env::temp_dir().join("edt_solver_write_before_check_test");
        let _ = fs::remove_dir_all(&dir);
        assert!(fs::create_dir_all(&dir).is_ok());
        let json_path = dir.join("stats.json");
        let sol_path = dir.join("bad.sol");

        assert!(write_diagnostic_outputs(Some(&json_path), None, &out).is_ok());
        let res = verify_and_write_solution(Some(&sol_path), &prob, &out);
        assert!(res.is_err(), "infeasible solution must fail verification");
        assert!(
            json_path.exists(),
            "--json-out must still be written before solution check fails"
        );
        assert!(
            !sol_path.exists(),
            "--sol-out must NOT be written when solution check fails"
        );
        let decoded: Result<SolveStats, _> =
            serde_json::from_str(&fs::read_to_string(&json_path).unwrap_or_default());
        assert!(decoded.is_ok(), "atomic --json-out must be valid JSON");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cli_parses_negative_primal_cutoff_flag() {
        use super::{Cli, Command};
        use clap::Parser;

        let parsed = Cli::try_parse_from([
            "edt-solver",
            "solve",
            "dummy.mps",
            "--primal-cutoff",
            "-42.5",
        ]);
        assert!(
            parsed.is_ok(),
            "failed to parse --primal-cutoff: {parsed:?}"
        );
        if let Ok(cli) = parsed {
            match cli.command {
                Command::Solve(args) => assert_eq!(args.primal_cutoff, Some(-42.5)),
                other => assert!(matches!(other, Command::Solve(_))),
            }
        }
    }
}
