//! Command-line interface for the MIP solver (`solve`, `inspect`, `check`, `lp`).
//!
//! Exit codes:
//! - `0`: Optimal/infeasible/unbounded proven, or `inspect`/`check` succeeded.
//! - `2`: Hit time, node, LP iteration, or work limit without proving optimality.
//! - `3`: Solver terminated with `Unknown` status.
//! - `10`: Verification failure, parse error, or I/O error.

mod outputs;

use clap::{Args, Parser, Subcommand, ValueEnum};
use edt_solver_core::budget::{Budget, Timer};
use edt_solver_core::lp::barrier::{BarrierConfig, BarrierPoint, BarrierStatus, solve_barrier};
use edt_solver_core::lp::{
    DualizePolicy, LpConfig, LpMethod, LpProblem, LpStatus, solve_lp,
    solve_lp_barrier_with_crossover,
};
use edt_solver_core::paranoia::DebugSolution;
use edt_solver_core::replay::SnapshotCaptureConfig;
use edt_solver_core::solve::{SolveConfig, solve_mip_with_trace_sink};
use edt_solver_core::stats::{LpTelemetry, SolveStatus, TraceEvent};
use edt_solver_core::toggles::SolverToggles;
use edt_solver_mps::read_mps_file;
use edt_solver_verify::{CheckTolerances, check_solution, read_sol_file};
use outputs::{
    LiveTraceWriter, install_interrupt_handler, verify_and_write_solution,
    write_diagnostic_outputs, write_json_atomic,
};
use serde::Serialize;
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
struct LogArgs {
    /// Suppress stdout progress lines.
    #[arg(long)]
    quiet: bool,
}

#[derive(Debug, Args)]
struct ExecArgs {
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
    #[command(flatten)]
    log: LogArgs,
    /// Stop after presolve without running LP or B&B search.
    #[arg(long)]
    presolve_only: bool,
    /// Root LP algorithm (`auto`, `dual`, or `barrier`).
    #[arg(long, value_enum, default_value_t = LpMethodArg::Auto)]
    lp_method: LpMethodArg,
    /// Root LP dualization policy (`auto`, `on`, or `off`).
    #[arg(long, value_enum, default_value_t = DualizePolicyArg::Auto)]
    lp_dualize: DualizePolicyArg,
}

#[derive(Debug, Args)]
struct LimitArgs {
    /// Optional deterministic B&B node limit.
    #[arg(long)]
    node_limit: Option<u64>,
    /// Optional deterministic LP simplex iteration limit.
    #[arg(long)]
    lp_iteration_limit: Option<u64>,
}

#[derive(Debug, Args)]
struct PolicyArgs {
    /// Optional deterministic work-unit limit.
    #[arg(long)]
    work_limit: Option<u64>,
    /// Comma-separated list of solver components or groups to disable for A/B ablations.
    #[arg(long)]
    disable: Option<String>,
}

#[derive(Debug, Args)]
struct OutputArgs {
    /// Write primal solution in MIPLIB `.sol` format.
    #[arg(long)]
    sol_out: Option<PathBuf>,
    /// Write machine-readable JSON stats.
    #[arg(long)]
    json_out: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct TraceArgs {
    /// Write structured JSONL trace events live as they occur.
    #[arg(long)]
    trace_jsonl: Option<PathBuf>,
    /// Live heartbeat interval in seconds when `--trace-jsonl` is enabled (0 disables; default 2.0).
    #[arg(long, value_parser = parse_heartbeat_s)]
    heartbeat_s: Option<f64>,
}

#[derive(Debug, Args)]
struct OracleArgs {
    /// Known reference `.sol` file checked live under `--features paranoia`.
    #[arg(long)]
    debug_solution: Option<PathBuf>,
    /// Opt-in oracle primal cutoff in original objective space (prunes worse branches without emitting a fake .sol).
    #[arg(long, allow_hyphen_values = true, value_parser = parse_primal_cutoff)]
    primal_cutoff: Option<f64>,
}

#[derive(Debug, Args)]
struct CaptureArgs {
    /// Capture counterfactual LNS state snapshot JSON at the first qualifying in-tree node.
    #[arg(long)]
    capture_lns_snapshot: Option<PathBuf>,
    /// Capture counterfactual numerical node failure snapshot JSON on the first node LP `NumericalError`.
    #[arg(long)]
    capture_num_fail_snapshot: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct SolveArgs {
    /// Path to the input `.mps` or `.mps.gz` problem file.
    mps: PathBuf,
    #[command(flatten)]
    exec: ExecArgs,
    #[command(flatten)]
    limits: LimitArgs,
    #[command(flatten)]
    policy: PolicyArgs,
    #[command(flatten)]
    outputs: OutputArgs,
    #[command(flatten)]
    trace: TraceArgs,
    #[command(flatten)]
    oracle: OracleArgs,
    #[command(flatten)]
    capture: CaptureArgs,
}

#[derive(Debug, Args)]
struct LpArgs {
    /// Path to the input `.mps` or `.mps.gz` problem file.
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
    /// LP dualization policy (`auto`, `on`, or `off`).
    #[arg(long, value_enum, default_value_t = DualizePolicyArg::Auto)]
    lp_dualize: DualizePolicyArg,
    /// Diagnostic only: run barrier without simplex crossover (requires `--lp-method barrier`).
    #[arg(long)]
    no_crossover: bool,
    /// Write machine-readable JSON report.
    #[arg(long)]
    json_out: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum LpMethodArg {
    Auto,
    Dual,
    Barrier,
}

impl LpMethodArg {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Dual => "dual",
            Self::Barrier => "barrier",
        }
    }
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum DualizePolicyArg {
    Auto,
    On,
    Off,
}

impl DualizePolicyArg {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
        }
    }
}

impl From<DualizePolicyArg> for DualizePolicy {
    fn from(value: DualizePolicyArg) -> Self {
        match value {
            DualizePolicyArg::Auto => Self::Auto,
            DualizePolicyArg::On => Self::Forced,
            DualizePolicyArg::Off => Self::Disabled,
        }
    }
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
    Lp(Box<LpArgs>),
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
        Command::Lp(args) => run_lp(&args),
    }
}

fn run_solve(args: &SolveArgs) -> Result<ExitCode, String> {
    install_interrupt_handler()?;
    edt_solver_core::budget::clear_interrupt();

    let parse_timer = Timer::start();
    let problem = read_mps_file(&args.mps).map_err(|e| format!("failed to parse MPS: {e}"))?;
    let parse_s = parse_timer.elapsed_s();

    let debug_sol = match args.oracle.debug_solution.as_deref() {
        Some(path) => {
            let (_obj, vals) = read_sol_file(path, &problem)
                .map_err(|e| format!("failed to read --debug-solution: {e}"))?;
            Some(DebugSolution::new(vals, 1e-6))
        }
        None => None,
    };

    let toggles = args.policy.disable.as_deref().map_or_else(
        || Ok(SolverToggles::default()),
        SolverToggles::from_disable_csv,
    )?;

    let config = SolveConfig {
        time_limit_s: args.exec.time_limit,
        threads: args.exec.threads.max(1),
        seed: args.exec.seed,
        deterministic: args.exec.deterministic,
        node_limit: args.limits.node_limit,
        lp_iter_limit: args.limits.lp_iteration_limit,
        work_limit: args.policy.work_limit,
        clock_scale: 1.0,
        debug_solution: debug_sol,
        verbosity: edt_solver_core::search::SearchVerbosity::from_bool(!args.exec.log.quiet),
        presolve_only: args.exec.presolve_only,
        toggles,
        lp_method: args.exec.lp_method.into(),
        lp_dualize: args.exec.lp_dualize.into(),
        initial_primal_cutoff: args.oracle.primal_cutoff,
        capture: SnapshotCaptureConfig {
            lns_snapshot: args.capture.capture_lns_snapshot.clone(),
            num_fail_snapshot: args.capture.capture_num_fail_snapshot.clone(),
        },
    };

    let mut live_trace = args
        .trace
        .trace_jsonl
        .as_deref()
        .map(LiveTraceWriter::create)
        .transpose()?;
    let heartbeat_interval = if live_trace.is_some() {
        let iv = args.trace.heartbeat_s.unwrap_or(DEFAULT_HEARTBEAT_S);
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

    write_diagnostic_outputs(args.outputs.json_out.as_deref(), &output)?;
    verify_and_write_solution(args.outputs.sol_out.as_deref(), &problem, &output)?;

    if !args.exec.log.quiet {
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
        if stats.num_indicators > 0 {
            println!("indicators: {}", stats.num_indicators);
        }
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

#[derive(Debug, Serialize)]
struct BarrierOnlyReport {
    instance: String,
    lp_method: &'static str,
    no_crossover: bool,
    status: String,
    iters: u32,
    l_nnz: usize,
    primal_rel_err: f64,
    dual_rel_err: f64,
    gap_rel_err: f64,
    primal_obj: Option<f64>,
    dual_obj: Option<f64>,
    wall_time_s: f64,
}

#[derive(Debug, Serialize)]
struct LpSolveReport {
    instance: String,
    lp_method: &'static str,
    lp_dualize: &'static str,
    no_crossover: bool,
    status: String,
    obj_value: Option<f64>,
    safe_dual_bound: Option<f64>,
    iters: u64,
    wall_time_s: f64,
    telemetry: LpTelemetry,
}

fn compute_barrier_objectives(lp: &LpProblem, pt: &BarrierPoint) -> (Option<f64>, Option<f64>) {
    let mut primal_min = lp.min_obj_offset;
    for j in 0..lp.num_cols {
        primal_min += lp.obj[j] * pt.primal[j];
    }
    let primal_obj = primal_min.is_finite().then(|| lp.to_orig_obj(primal_min));

    let mut dual_min = lp.min_obj_offset;
    let mut dual_valid = dual_min.is_finite();
    for r in 0..lp.num_rows {
        let y = pt.row_duals[r];
        if y.abs() <= 1e-12 {
            continue;
        }
        let b = if y > 0.0 {
            lp.row_lhs[r]
        } else {
            lp.row_rhs[r]
        };
        if b.is_finite() {
            dual_min += y * b;
        } else if y.abs() > 1e-9 {
            dual_valid = false;
        }
    }
    for j in 0..lp.num_cols {
        let rc = pt.reduced_costs[j];
        if rc.abs() <= 1e-12 {
            continue;
        }
        let b = if rc > 0.0 { lp.col_lb[j] } else { lp.col_ub[j] };
        if b.is_finite() {
            dual_min += rc * b;
        } else if rc.abs() > 1e-9 {
            dual_valid = false;
        }
    }
    let dual_obj = (dual_valid && dual_min.is_finite()).then(|| lp.to_orig_obj(dual_min));
    (primal_obj, dual_obj)
}

fn run_lp_barrier_only(
    instance: &str,
    lp: &LpProblem,
    args: &LpArgs,
    t0: Timer,
) -> Result<ExitCode, String> {
    let cfg = BarrierConfig {
        budget: Budget::wall_clock(args.time_limit),
        ..BarrierConfig::default()
    };
    let bar = solve_barrier(lp, &cfg);
    let elapsed = t0.elapsed_s();
    let (primal_obj, dual_obj) = bar
        .point
        .as_ref()
        .map_or((None, None), |pt| compute_barrier_objectives(lp, pt));
    println!(
        "instance={} status={:?} iters={} l_nnz={} primal_rel_err={:.3e} dual_rel_err={:.3e} gap_rel_err={:.3e} primal_obj={:?} dual_obj={:?} time={:.4}s",
        instance,
        bar.status,
        bar.iters,
        bar.factor_nnz,
        bar.primal_rel_err,
        bar.dual_rel_err,
        bar.gap_rel_err,
        primal_obj,
        dual_obj,
        elapsed
    );
    if let Some(json_path) = args.json_out.as_deref() {
        let report = BarrierOnlyReport {
            instance: instance.to_string(),
            lp_method: args.lp_method.as_str(),
            no_crossover: true,
            status: format!("{:?}", bar.status),
            iters: bar.iters,
            l_nnz: bar.factor_nnz,
            primal_rel_err: bar.primal_rel_err,
            dual_rel_err: bar.dual_rel_err,
            gap_rel_err: bar.gap_rel_err,
            primal_obj,
            dual_obj,
            wall_time_s: elapsed,
        };
        write_json_atomic(json_path, &report)?;
    }
    match bar.status {
        BarrierStatus::Optimal => Ok(ExitCode::SUCCESS),
        BarrierStatus::IterationLimit | BarrierStatus::TimeLimit => Ok(ExitCode::from(2)),
        BarrierStatus::FactorTooLarge | BarrierStatus::NumericalError => Ok(ExitCode::from(10)),
    }
}

fn run_lp(args: &LpArgs) -> Result<ExitCode, String> {
    let lp_method: LpMethod = args.lp_method.into();
    if args.no_crossover && lp_method != LpMethod::Barrier {
        return Err("--no-crossover is only supported with --lp-method barrier".to_string());
    }
    let t0 = Timer::start();
    let problem = read_mps_file(&args.mps).map_err(|e| format!("failed to parse MPS: {e}"))?;
    let lp = LpProblem::from_mip(&problem, None, None);
    if args.no_crossover {
        return run_lp_barrier_only(&problem.name, &lp, args, t0);
    }
    let config = LpConfig {
        time_limit_s: args.time_limit,
        seed: args.seed,
        dualize: args.lp_dualize.into(),
        ..LpConfig::default()
    };
    let sol = match lp_method {
        LpMethod::Barrier => solve_lp_barrier_with_crossover(&lp, &config).1,
        LpMethod::Auto | LpMethod::DualSimplex => solve_lp(&lp, &config),
    };
    let elapsed = t0.elapsed_s();
    let safe_dual = sol.safe_dual_bound.map(edt_solver_core::ExactLpDual::value);
    println!(
        "instance={} status={:?} obj={:.12e} safe_dual={:?} iters={} time={:.4}s",
        problem.name, sol.status, sol.obj_value, safe_dual, sol.iters, elapsed
    );
    if let Some(json_path) = args.json_out.as_deref() {
        let report = LpSolveReport {
            instance: problem.name,
            lp_method: args.lp_method.as_str(),
            lp_dualize: args.lp_dualize.as_str(),
            no_crossover: false,
            status: format!("{:?}", sol.status),
            obj_value: sol.obj_value.is_finite().then_some(sol.obj_value),
            safe_dual_bound: safe_dual.filter(|v| v.is_finite()),
            iters: sol.iters,
            wall_time_s: elapsed,
            telemetry: sol.telemetry,
        };
        write_json_atomic(json_path, &report)?;
    }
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
                        .policy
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
                Command::Lp(_) | Command::Check { .. } | Command::Inspect { .. } => {
                    assert!(matches!(cli.command, Command::Solve(_)));
                }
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
                    assert_eq!(args.exec.lp_method, LpMethodArg::Barrier);
                    assert_eq!(args.policy.disable.as_deref(), Some("barrier"));
                }
                Command::Lp(_) | Command::Check { .. } | Command::Inspect { .. } => {
                    assert!(matches!(cli.command, Command::Solve(_)));
                }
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
                        args.policy.disable.as_deref(),
                        Some("row_aggregation_cleanup,heur_adaptive_fix_rate")
                    );
                    let toggles = args.policy.disable.as_deref().map_or_else(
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
                Command::Lp(_) | Command::Check { .. } | Command::Inspect { .. } => {
                    assert!(matches!(cli.command, Command::Solve(_)));
                }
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
                    assert!(args.exec.deterministic);
                    assert_eq!(args.policy.work_limit, Some(12_345));
                }
                Command::Lp(_) | Command::Check { .. } | Command::Inspect { .. } => {
                    assert!(matches!(cli.command, Command::Solve(_)));
                }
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
                Command::Solve(args) => assert_eq!(args.trace.heartbeat_s, Some(0.25)),
                Command::Lp(_) | Command::Check { .. } | Command::Inspect { .. } => {
                    assert!(matches!(cli.command, Command::Solve(_)));
                }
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

        assert!(write_diagnostic_outputs(Some(&json_path), &out).is_ok());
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
                Command::Solve(args) => assert_eq!(args.oracle.primal_cutoff, Some(-42.5)),
                Command::Lp(_) | Command::Check { .. } | Command::Inspect { .. } => {
                    assert!(matches!(cli.command, Command::Solve(_)));
                }
            }
        }
    }

    #[test]
    fn cli_parses_lp_dualize_and_capture_flags() {
        use super::{Cli, Command, DualizePolicyArg};
        use clap::Parser;
        use edt_solver_core::lp::DualizePolicy;
        use std::path::PathBuf;

        let solve_parsed = Cli::try_parse_from([
            "edt-solver",
            "solve",
            "dummy.mps",
            "--lp-dualize",
            "on",
            "--capture-lns-snapshot",
            "lns.json",
            "--capture-num-fail-snapshot",
            "num.json",
        ]);
        assert!(solve_parsed.is_ok(), "solve parse failed: {solve_parsed:?}");
        if let Ok(cli) = solve_parsed {
            match cli.command {
                Command::Solve(args) => {
                    assert_eq!(args.exec.lp_dualize, DualizePolicyArg::On);
                    assert_eq!(
                        DualizePolicy::from(args.exec.lp_dualize),
                        DualizePolicy::Forced
                    );
                    assert_eq!(
                        args.capture.capture_lns_snapshot,
                        Some(PathBuf::from("lns.json"))
                    );
                    assert_eq!(
                        args.capture.capture_num_fail_snapshot,
                        Some(PathBuf::from("num.json"))
                    );
                }
                Command::Lp(_) | Command::Check { .. } | Command::Inspect { .. } => {
                    assert!(matches!(cli.command, Command::Solve(_)));
                }
            }
        }

        assert!(
            Cli::try_parse_from(["edt-solver", "solve", "dummy.mps", "--no-crossover"]).is_err(),
            "--no-crossover must only be accepted on the lp subcommand"
        );
    }

    #[test]
    fn cli_lp_barrier_no_crossover_and_dualize_json_reports() {
        use super::{Cli, Command, DualizePolicyArg, LpMethodArg, run_lp};
        use clap::Parser;
        use std::fs;

        let dir = std::env::temp_dir().join(format!(
            "edt_solver_cli_lp_diag_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        assert!(fs::create_dir_all(&dir).is_ok());
        let mps_path = dir.join("small.mps");
        let bar_json = dir.join("barrier_only.json");
        let dual_json = dir.join("dual_lp.json");
        let mps = "NAME          SMALL_LP\nROWS\n N  OBJ\n L  R1\n L  R2\nCOLUMNS\n    X1        OBJ       -3.0\n    X1        R1         2.0\n    X1        R2         1.0\n    X2        OBJ       -2.0\n    X2        R1         1.0\n    X2        R2         2.0\nRHS\n    RHS1      R1         8.0\n    RHS1      R2         7.0\nBOUNDS\n UP BND1      X1         5.0\n UP BND1      X2         5.0\nENDATA\n";
        assert!(fs::write(&mps_path, mps).is_ok());
        let mps_s = mps_path.to_str().unwrap_or("small.mps");

        let lp_parsed = Cli::try_parse_from([
            "edt-solver",
            "lp",
            mps_s,
            "--lp-method",
            "barrier",
            "--lp-dualize",
            "off",
            "--no-crossover",
            "--json-out",
            bar_json.to_str().unwrap_or("barrier_only.json"),
        ]);
        assert!(lp_parsed.is_ok(), "lp parse failed: {lp_parsed:?}");
        if let Ok(cli) = lp_parsed
            && let Command::Lp(args) = cli.command
        {
            assert_eq!(args.lp_method, LpMethodArg::Barrier);
            assert_eq!(args.lp_dualize, DualizePolicyArg::Off);
            assert!(args.no_crossover);
            assert!(run_lp(&args).is_ok());
            let v: serde_json::Value =
                serde_json::from_str(&fs::read_to_string(&bar_json).unwrap_or_default())
                    .unwrap_or(serde_json::Value::Null);
            assert_eq!(v["no_crossover"], true);
            assert_eq!(v["status"], "Optimal");
            assert!((v["primal_obj"].as_f64().unwrap_or(f64::NAN) - (-13.0)).abs() < 1e-4);
            assert!((v["dual_obj"].as_f64().unwrap_or(f64::NAN) - (-13.0)).abs() < 1e-4);
        }

        let dual_parsed = Cli::try_parse_from([
            "edt-solver",
            "lp",
            mps_s,
            "--lp-method",
            "dual",
            "--lp-dualize",
            "on",
            "--json-out",
            dual_json.to_str().unwrap_or("dual_lp.json"),
        ]);
        assert!(dual_parsed.is_ok());
        if let Ok(cli) = dual_parsed
            && let Command::Lp(args) = cli.command
        {
            assert!(run_lp(&args).is_ok());
            let v: serde_json::Value =
                serde_json::from_str(&fs::read_to_string(&dual_json).unwrap_or_default())
                    .unwrap_or(serde_json::Value::Null);
            assert_eq!(v["lp_dualize"], "on");
            assert_eq!(v["no_crossover"], false);
            assert_eq!(v["status"], "Optimal");
            assert!((v["obj_value"].as_f64().unwrap_or(f64::NAN) - (-13.0)).abs() < 1e-6);
        }

        let bad_nc = Cli::try_parse_from([
            "edt-solver",
            "lp",
            mps_s,
            "--lp-method",
            "dual",
            "--no-crossover",
        ]);
        assert!(bad_nc.is_ok());
        if let Ok(cli) = bad_nc
            && let Command::Lp(args) = cli.command
        {
            assert!(run_lp(&args).is_err());
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
