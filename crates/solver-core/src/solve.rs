//! Top-level MILP solver orchestrator connecting presolve, LP relaxation, cuts, and B&B search.

use crate::budget::{Budget, Timer};
use crate::cuts::{CutConfig, CutEnv, run_root_cut_loop};
use crate::gpu::{GpuPreSearch, apply_gpu_post_search, run_gpu_pre_search};
use crate::index::NodeId;
use crate::paranoia::DebugSolution;
use crate::presolve::{PresolveStatus, presolve_mip_with_options};
use crate::problem::{MipProblem, RowSense};
use crate::reformulate::components::{ComponentSolveEnv, solve_decomposed_components};
use crate::reformulate::lattice::{
    ScaledSearchModels, compute_box_dual_bound, finalize_search_outcome,
};
use crate::reformulate::{
    PatternReformulation, ReformulatedMip, try_pattern_reformulation_with_budget,
};
use crate::search::heuristics::verify_original_solution;
use crate::search::{SearchConfig, SearchProblem, run_branch_and_bound};
use crate::stats::{
    MatrixDimensions, PhaseTimings, SolveStats, SolveStatus, SubsystemTelemetry, TraceEvent,
    compute_primal_dual_integral,
};
use crate::toggles::{Component, SolverToggles};
use crate::types::VerifiedOutcome;

/// Runtime options passed from the CLI or library caller.
#[derive(Debug, Clone)]
pub struct SolveConfig {
    pub time_limit_s: f64,
    pub threads: usize,
    pub seed: u64,
    /// When `true`, wall-clock checks are disabled so runs depend strictly on work limits.
    pub deterministic: bool,
    /// Optional deterministic B&B node cap.
    pub node_limit: Option<u64>,
    /// Optional deterministic LP simplex iteration cap.
    pub lp_iter_limit: Option<u64>,
    pub debug_solution: Option<DebugSolution>,
    pub verbose: bool,
    /// When `true`, runs a deterministic pre-search batched GPU primal epoch after presolve.
    pub enable_gpu: bool,
    /// Optional per-component disable toggles for controlled ablations.
    pub toggles: SolverToggles,
}

impl Default for SolveConfig {
    fn default() -> Self {
        Self {
            time_limit_s: 60.0,
            threads: 1,
            seed: 42,
            deterministic: false,
            node_limit: None,
            lp_iter_limit: None,
            debug_solution: None,
            verbose: false,
            enable_gpu: false,
            toggles: SolverToggles::default(),
        }
    }
}

/// Primal solution vector in variable index order.
#[derive(Debug, Clone)]
pub struct Solution {
    pub obj_value: f64,
    pub values: Vec<f64>,
}

/// Full output returned by `solve_mip`.
#[derive(Debug, Clone)]
pub struct SolveOutput {
    pub stats: SolveStats,
    pub solution: Option<Solution>,
    pub trace: Vec<TraceEvent>,
}

struct FinishMetrics {
    nodes: u64,
    lp_iters: u64,
    cuts_applied: u64,
    phases: PhaseTimings,
    telemetry: SubsystemTelemetry,
}

impl FinishMetrics {
    fn presolve_only(presolve_s: f64, heuristics_s: f64, telemetry: SubsystemTelemetry) -> Self {
        Self {
            nodes: 0,
            lp_iters: 0,
            cuts_applied: 0,
            phases: PhaseTimings {
                presolve_s,
                heuristics_s,
                ..PhaseTimings::default()
            },
            telemetry,
        }
    }
}

#[derive(Clone, Copy)]
struct StageFlags {
    allow_pattern: bool,
    allow_components: bool,
}

/// Runs the MIP solver on `problem` with `config`.
#[must_use]
pub fn solve_mip(problem: &MipProblem, config: &SolveConfig) -> SolveOutput {
    solve_mip_inner(
        problem,
        config,
        StageFlags {
            allow_pattern: true,
            allow_components: true,
        },
    )
}

fn solve_mip_inner(problem: &MipProblem, config: &SolveConfig, flags: StageFlags) -> SolveOutput {
    let solve_timer = Timer::start();
    let budget = Budget::from_config(
        config.deterministic,
        config.time_limit_s,
        config.node_limit,
        config.lp_iter_limit,
    );
    let mut trace = vec![TraceEvent::Start {
        instance: problem.name.clone(),
        num_vars: problem.num_vars(),
        num_rows: problem.num_rows(),
        seed: config.seed,
    }];

    // Stage 1: Sound presolve reductions (checked live by --features paranoia), respecting budget.
    let presolve_timer = Timer::start();
    let presolve_cap = (config.time_limit_s * 0.45).clamp(0.2, 15.0);
    let pre = presolve_mip_with_options(
        problem,
        config.debug_solution.as_ref(),
        budget.sub_budget(presolve_cap),
        &config.toggles,
    );
    let presolve_s = presolve_timer.elapsed_s();
    let pre_telemetry = build_pre_telemetry(problem, &pre);

    if let Some(outcome) = resolve_presolve_outcome(problem, &pre, budget, solve_timer, &mut trace)
    {
        let zero_metrics = FinishMetrics::presolve_only(presolve_s, 0.0, pre_telemetry);
        return finish_output(problem, config, outcome, zero_metrics, solve_timer, trace);
    }

    // Stage 1.5: Exact identical-block pattern reformulation & connected-component decomposition.
    let ctx = ReformCtx {
        problem,
        config,
        pre: &pre,
        budget,
        solve_timer,
        presolve_s,
        pre_telemetry: &pre_telemetry,
    };
    if flags.allow_pattern
        && config.toggles.is_enabled(Component::PatternReformulation)
        && let Some(output) = try_stage_reformulation(&ctx, &mut trace)
    {
        return output;
    }
    if flags.allow_components
        && config.toggles.is_enabled(Component::ConnectedComponents)
        && let Some(output) = try_stage_components(&ctx, &mut trace)
    {
        return output;
    }

    // Stage 2: Exact Branch-and-Bound with warm-started Dual Simplex (and certified GCD lattice scaling).
    run_search_stage(&ctx, trace)
}

fn run_search_stage(ctx: &ReformCtx<'_>, mut trace: Vec<TraceEvent>) -> SolveOutput {
    let fallback_dual = compute_box_dual_bound(ctx.problem, &ctx.pre.orig_lb, &ctx.pre.orig_ub);
    let gpu_pre = ctx.config.enable_gpu.then(|| {
        run_gpu_pre_search(
            ctx.problem,
            ctx.pre,
            ctx.config.seed,
            ctx.budget,
            ctx.solve_timer,
            fallback_dual,
            &mut trace,
        )
    });
    if let Some(GpuPreSearch::EarlyOptimal {
        outcome,
        heuristics_s,
    }) = gpu_pre
    {
        let metrics =
            FinishMetrics::presolve_only(ctx.presolve_s, heuristics_s, ctx.pre_telemetry.clone());
        return ctx.finish(outcome, metrics, trace);
    }

    let (search_cfg, cut_cfg) = build_stage_configs(ctx.config, ctx.budget);
    let mut hook = |reduced: &MipProblem,
                    map: &crate::presolve::PresolveMap,
                    lp: &mut crate::lp::LpProblem,
                    basis: &mut crate::lp::Basis,
                    primal: &[f64],
                    dbg: Option<&DebugSolution>,
                    lp_iters: &mut u64,
                    telemetry: &mut SubsystemTelemetry| {
        let env = CutEnv {
            reduced,
            map,
            debug_sol: dbg,
            cut_cfg: &cut_cfg,
        };
        run_root_cut_loop(&env, lp, basis, primal, lp_iters, telemetry)
    };

    let scaled = ScaledSearchModels::try_build(ctx.problem, &ctx.pre.reduced);
    let (sp_orig, sp_reduced) = scaled
        .as_ref()
        .map_or((ctx.problem, &ctx.pre.reduced), |sc| {
            (&sc.scaled_orig, &sc.scaled_reduced)
        });
    let sp = SearchProblem {
        orig: sp_orig,
        reduced: sp_reduced,
        map: &ctx.pre.map,
        initial_conflicts: &ctx.pre.binary_conflicts,
    };
    let mut out = run_branch_and_bound(
        &sp,
        &search_cfg,
        ctx.config.debug_solution.as_ref(),
        ctx.budget,
        trace,
        Some(&mut hook),
    );

    let mut metrics = build_search_finish_metrics(&out, ctx.presolve_s, ctx.pre_telemetry);
    let outcome = finalize_search_outcome(
        ctx.problem,
        &ctx.pre.reduced,
        scaled.as_ref(),
        &mut out,
        fallback_dual,
        ctx.config.debug_solution.as_ref(),
    );
    let outcome = apply_gpu_post_search(
        ctx.problem,
        outcome,
        gpu_pre,
        &mut metrics.phases.heuristics_s,
        &mut out.trace,
    );
    ctx.finish(outcome, metrics, out.trace)
}

struct ReformCtx<'a> {
    problem: &'a MipProblem,
    config: &'a SolveConfig,
    pre: &'a crate::presolve::PresolveOutput,
    budget: Budget,
    solve_timer: Timer,
    presolve_s: f64,
    pre_telemetry: &'a SubsystemTelemetry,
}

impl ReformCtx<'_> {
    fn finish(&self, o: VerifiedOutcome, m: FinishMetrics, t: Vec<TraceEvent>) -> SolveOutput {
        finish_output(self.problem, self.config, o, m, self.solve_timer, t)
    }
}

fn try_stage_components(ctx: &ReformCtx<'_>, trace: &mut Vec<TraceEvent>) -> Option<SolveOutput> {
    let env = ComponentSolveEnv {
        orig_problem: ctx.problem,
        pre: ctx.pre,
        config: ctx.config,
        budget: ctx.budget,
        solve_timer: ctx.solve_timer,
        presolve_s: ctx.presolve_s,
    };
    let mut out_trace = std::mem::take(trace);
    let Some(comp_res) = solve_decomposed_components(&env, &mut out_trace, |sub, sub_cfg| {
        solve_mip_inner(
            sub,
            sub_cfg,
            StageFlags {
                allow_pattern: true,
                allow_components: false,
            },
        )
    }) else {
        *trace = out_trace;
        return None;
    };
    let metrics = FinishMetrics {
        nodes: comp_res.nodes,
        lp_iters: comp_res.lp_iters,
        cuts_applied: comp_res.cuts_applied,
        phases: comp_res.phases,
        telemetry: ctx.pre_telemetry.clone(),
    };
    Some(ctx.finish(comp_res.outcome, metrics, out_trace))
}

fn try_stage_reformulation(
    ctx: &ReformCtx<'_>,
    trace: &mut Vec<TraceEvent>,
) -> Option<SolveOutput> {
    match try_pattern_reformulation_with_budget(&ctx.pre.reduced, ctx.budget.sub_budget(0.25)) {
        PatternReformulation::Unchanged => None,
        PatternReformulation::Infeasible => {
            #[cfg(feature = "paranoia")]
            assert!(
                ctx.config.debug_solution.is_none(),
                "PARANOIA: pattern reformulation declared problem infeasible while debug_solution exists"
            );
            let zero_metrics =
                FinishMetrics::presolve_only(ctx.presolve_s, 0.0, ctx.pre_telemetry.clone());
            let outcome = VerifiedOutcome::new(
                ctx.problem.obj_sense,
                SolveStatus::Infeasible,
                None,
                None,
                None,
            );
            Some(ctx.finish(outcome, zero_metrics, std::mem::take(trace)))
        }
        PatternReformulation::Reformulated(ref_mip) => Some(solve_via_reformulation(
            ctx,
            &ref_mip,
            std::mem::take(trace),
        )),
    }
}

fn solve_via_reformulation(
    ctx: &ReformCtx<'_>,
    ref_mip: &ReformulatedMip,
    mut trace: Vec<TraceEvent>,
) -> SolveOutput {
    let pre_elapsed_s = ctx.solve_timer.elapsed_s();
    let mapped_dbg = ctx.config.debug_solution.as_ref().and_then(|dbg| {
        let pre_dbg = dbg.project(&ctx.pre.map.reduced_to_orig);
        let mapped = ref_mip.map_debug_solution(&pre_dbg);
        #[cfg(feature = "paranoia")]
        assert!(
            mapped.is_some(),
            "PARANOIA: pattern reformulation failed to map debug_solution into pattern space"
        );
        mapped
    });
    let sub_time = if ctx.config.deterministic {
        ctx.config.time_limit_s
    } else {
        ctx.budget.remaining_secs().max(0.0)
    };
    let sub_cfg = SolveConfig {
        time_limit_s: sub_time,
        debug_solution: mapped_dbg,
        ..ctx.config.clone()
    };
    let sub_out = solve_mip_inner(
        &ref_mip.model,
        &sub_cfg,
        StageFlags {
            allow_pattern: false,
            allow_components: false,
        },
    );

    let verified_sol = sub_out.solution.as_ref().and_then(|sol| {
        let pre_vals = ref_mip.reconstruct_presolved(&sol.values)?;
        let orig_vals = ctx.pre.map.unmap_solution(&pre_vals);
        let orig_obj = verify_original_solution(ctx.problem, &orig_vals)?;
        Some(Solution {
            obj_value: orig_obj,
            values: orig_vals,
        })
    });

    let mut status = sub_out.stats.status;
    let primal_bound = verified_sol.as_ref().map(|s| s.obj_value);
    if status == SolveStatus::Optimal && verified_sol.is_none() {
        status = SolveStatus::Unknown;
    }
    let dual_bound = match status {
        SolveStatus::Infeasible | SolveStatus::Unbounded => None,
        _ => sub_out
            .stats
            .dual_bound
            .or_else(|| compute_box_dual_bound(ctx.problem, &ctx.pre.orig_lb, &ctx.pre.orig_ub)),
    };

    let metrics = merge_reform_trace_and_metrics(
        ctx,
        sub_out,
        pre_elapsed_s,
        verified_sol.is_some(),
        &mut trace,
    );
    let outcome = VerifiedOutcome::new(
        ctx.problem.obj_sense,
        status,
        primal_bound,
        dual_bound,
        verified_sol,
    );
    ctx.finish(outcome, metrics, trace)
}

fn merge_reform_trace_and_metrics(
    ctx: &ReformCtx<'_>,
    sub_out: SolveOutput,
    pre_elapsed_s: f64,
    has_verified_sol: bool,
    trace: &mut Vec<TraceEvent>,
) -> FinishMetrics {
    for ev in sub_out.trace {
        match ev {
            TraceEvent::RootBound {
                dual_bound,
                elapsed_s,
            } => trace.push(TraceEvent::RootBound {
                dual_bound,
                elapsed_s: pre_elapsed_s + elapsed_s,
            }),
            TraceEvent::Incumbent {
                node,
                primal_bound,
                elapsed_s,
            } if has_verified_sol => trace.push(TraceEvent::Incumbent {
                node,
                primal_bound,
                elapsed_s: pre_elapsed_s + elapsed_s,
            }),
            TraceEvent::Start { .. } | TraceEvent::Finish { .. } | TraceEvent::Incumbent { .. } => {
            }
        }
    }

    let mut telemetry = sub_out.stats.telemetry;
    telemetry.matrix.orig_rows = ctx.pre_telemetry.matrix.orig_rows;
    telemetry.matrix.orig_cols = ctx.pre_telemetry.matrix.orig_cols;
    telemetry.matrix.orig_nnz = ctx.pre_telemetry.matrix.orig_nnz;
    telemetry.presolve_fixed_vars += ctx.pre_telemetry.presolve_fixed_vars;
    telemetry.presolve_removed_rows += ctx.pre_telemetry.presolve_removed_rows;
    telemetry.presolve_substitutions += ctx.pre_telemetry.presolve_substitutions;

    FinishMetrics {
        nodes: sub_out.stats.nodes,
        lp_iters: sub_out.stats.lp_iters,
        cuts_applied: sub_out.stats.cuts_applied,
        phases: PhaseTimings {
            parse_s: 0.0,
            presolve_s: ctx.presolve_s + sub_out.stats.phases.presolve_s,
            root_lp_s: sub_out.stats.phases.root_lp_s,
            cuts_s: sub_out.stats.phases.cuts_s,
            heuristics_s: sub_out.stats.phases.heuristics_s,
            search_s: sub_out.stats.phases.search_s,
        },
        telemetry,
    }
}

fn build_pre_telemetry(
    problem: &MipProblem,
    pre: &crate::presolve::PresolveOutput,
) -> SubsystemTelemetry {
    let (orig_rows, orig_nnz) = count_active_rows_nnz(problem);
    let (presolved_rows, presolved_nnz) = count_active_rows_nnz(&pre.reduced);
    SubsystemTelemetry {
        matrix: MatrixDimensions {
            orig_rows,
            orig_cols: problem.num_vars(),
            orig_nnz,
            presolved_rows,
            presolved_cols: pre.reduced.num_vars(),
            presolved_nnz,
        },
        presolve_fixed_vars: pre.stats.vars_fixed as u64,
        presolve_removed_rows: pre.stats.rows_removed as u64,
        presolve_substitutions: pre.stats.vars_substituted as u64,
        presolve_passes: pre.stats.passes.clone(),
        ..SubsystemTelemetry::default()
    }
}

fn count_active_rows_nnz(problem: &MipProblem) -> (usize, usize) {
    problem
        .rows
        .iter()
        .filter(|r| r.sense != RowSense::Free)
        .fold((0, 0), |(rows, nnz), r| (rows + 1, nnz + r.cols.len()))
}

fn build_search_finish_metrics(
    out: &crate::search::SearchOutput,
    presolve_s: f64,
    pre_telemetry: &SubsystemTelemetry,
) -> FinishMetrics {
    let mut telemetry = out.telemetry.clone();
    telemetry.matrix = pre_telemetry.matrix.clone();
    telemetry.presolve_fixed_vars = pre_telemetry.presolve_fixed_vars;
    telemetry.presolve_removed_rows = pre_telemetry.presolve_removed_rows;
    telemetry.presolve_substitutions = pre_telemetry.presolve_substitutions;
    telemetry.presolve_passes = pre_telemetry.presolve_passes.clone();
    FinishMetrics {
        nodes: out.nodes,
        lp_iters: out.lp_iters,
        cuts_applied: out.cuts_applied,
        phases: PhaseTimings {
            parse_s: 0.0,
            presolve_s,
            root_lp_s: out.root_lp_s,
            cuts_s: out.cuts_s,
            heuristics_s: out.heuristics_s,
            search_s: out.search_s,
        },
        telemetry,
    }
}

fn build_stage_configs(config: &SolveConfig, budget: Budget) -> (SearchConfig, CutConfig) {
    let search_cfg = SearchConfig {
        time_limit_s: config.time_limit_s,
        seed: config.seed,
        threads: config.threads.max(1),
        verbose: config.verbose,
        enable_strong_branching: true,
        enable_heuristics: true,
        max_nodes: config.node_limit,
        allow_submip: true,
        toggles: config.toggles.clone(),
    };
    let cut_cfg = CutConfig {
        max_rounds: 24,
        max_cuts_per_round: 60,
        max_active_cuts: 450,
        time_budget_s: (config.time_limit_s * 0.28).clamp(0.1, 2.0),
        seed: config.seed,
        budget,
        toggles: config.toggles.clone(),
    };
    (search_cfg, cut_cfg)
}

fn resolve_presolve_outcome(
    problem: &MipProblem,
    pre: &crate::presolve::PresolveOutput,
    budget: Budget,
    solve_timer: Timer,
    trace: &mut Vec<TraceEvent>,
) -> Option<VerifiedOutcome> {
    match pre.status {
        PresolveStatus::Infeasible => Some(VerifiedOutcome::new(
            problem.obj_sense,
            SolveStatus::Infeasible,
            None,
            None,
            None,
        )),
        PresolveStatus::Solved => pre.fixed_solution.as_ref().map(|vals| {
            let obj = problem.eval_obj(vals);
            trace.push(TraceEvent::Incumbent {
                node: NodeId(0),
                primal_bound: obj,
                elapsed_s: solve_timer.elapsed_s(),
            });
            VerifiedOutcome::new(
                problem.obj_sense,
                SolveStatus::Optimal,
                Some(obj),
                Some(obj),
                Some(Solution {
                    obj_value: obj,
                    values: vals.clone(),
                }),
            )
        }),
        PresolveStatus::Reduced => budget.is_time_exceeded().then(|| {
            VerifiedOutcome::new(
                problem.obj_sense,
                SolveStatus::TimeLimit,
                None,
                compute_box_dual_bound(problem, &pre.orig_lb, &pre.orig_ub),
                None,
            )
        }),
    }
}

fn finish_output(
    problem: &MipProblem,
    config: &SolveConfig,
    outcome: VerifiedOutcome,
    metrics: FinishMetrics,
    timer: Timer,
    mut trace: Vec<TraceEvent>,
) -> SolveOutput {
    let elapsed = timer.elapsed_s();
    let status = outcome.status();
    let primal_bound = outcome.primal_bound();
    let dual_bound = outcome.dual_bound();
    let solution = outcome.into_solution();
    let gap_pct = match (primal_bound, dual_bound) {
        (Some(p), Some(d)) => {
            let denom = p.abs().max(d.abs()).max(1e-10);
            Some(((p - d).abs() / denom) * 100.0)
        }
        _ => None,
    };

    trace.push(TraceEvent::Finish {
        status,
        primal_bound,
        dual_bound,
        elapsed_s: elapsed,
    });
    let primal_dual_integral = compute_primal_dual_integral(&trace);

    SolveOutput {
        stats: SolveStats {
            solver: "solver".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            instance: problem.name.clone(),
            status,
            primal_bound,
            dual_bound,
            gap_pct,
            primal_dual_integral,
            nodes: metrics.nodes,
            lp_iters: metrics.lp_iters,
            cuts_applied: metrics.cuts_applied,
            wall_time_s: elapsed,
            seed: config.seed,
            threads: config.threads,
            phases: metrics.phases,
            telemetry: metrics.telemetry,
        },
        solution,
        trace,
    }
}
