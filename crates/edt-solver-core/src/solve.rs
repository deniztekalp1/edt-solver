//! Top-level MILP solver orchestrator connecting presolve, LP relaxation, cuts, and B&B search.

#[path = "solve_metrics.rs"]
mod metrics;

use crate::budget::{Budget, Timer, is_interrupted};
use crate::cuts::{
    CutConfig, CutEnv, CutLoopProfileCtx, root_cut_work_budget, run_root_cut_loop_profiled,
};
use crate::gpu::{GpuPreSearch, apply_gpu_post_search, run_gpu_pre_search};
use crate::index::NodeId;
use crate::lp::LpMethod;
use crate::paranoia::DebugSolution;
use crate::presolve::{PresolveStatus, presolve_mip_with_options};
use crate::problem::MipProblem;
use crate::profiler::{ComponentProfile, ProfileComponent, ProfileMark, merge_profile_maps};
use crate::reformulate::lattice::{
    ScaledSearchModels, compute_box_dual_bound, finalize_search_outcome,
};
use crate::replay_trace::{
    REPLAY_TRACE_SCHEMA_VERSION, ReplayHeader, ReplayRecorder, ReplayTrace, ReplayTraceConfig,
    disabled_component_names, fingerprint_mip,
};
use crate::search::{CutHookArgs, SearchConfig, SearchProblem, run_branch_and_bound_with_trace};
use crate::solve::metrics::{
    FinishMetrics, build_pre_telemetry, build_search_finish_metrics, finish_output,
};
use crate::stats::{SolveStats, SolveStatus, SubsystemTelemetry, TraceEvent};
use crate::toggles::{Component, SolverToggles};
use crate::trace_log::{TraceLog, TraceSink};
use crate::types::VerifiedOutcome;
use crate::work::WorkSession;
use std::collections::BTreeMap;

/// Runtime options passed from the CLI or library caller.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct SolveConfig {
    pub time_limit_s: f64,
    pub threads: usize,
    pub seed: u64,
    /// When `true`, wall-clock checks are disabled so runs depend strictly on work limits.
    pub deterministic: bool,
    pub node_limit: Option<u64>,
    pub lp_iter_limit: Option<u64>,
    pub work_limit: Option<u64>,
    pub clock_scale: f64,
    pub debug_solution: Option<DebugSolution>,
    pub verbose: bool,
    /// When `true`, runs a deterministic pre-search batched GPU primal epoch after presolve.
    pub enable_gpu: bool,
    /// When `true`, stops immediately after Stage 1 presolve.
    pub presolve_only: bool,
    /// Optional per-component disable toggles for controlled ablations.
    pub toggles: SolverToggles,
    /// Root LP algorithm selection (`Auto`, `DualSimplex`, or `Barrier`).
    pub lp_method: LpMethod,
    /// Optional opt-in counterfactual replay trace capture (disabled by default).
    pub replay_trace: Option<ReplayTraceConfig>,
    /// Optional opt-in read-only shadow cut pool lifecycle study (`--shadow-cut-pool`).
    pub shadow_cut_pool: bool,
    /// Optional opt-in oracle primal cutoff in original objective space (`--primal-cutoff`).
    pub initial_primal_cutoff: Option<f64>,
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
            work_limit: None,
            clock_scale: 1.0,
            debug_solution: None,
            verbose: false,
            enable_gpu: false,
            presolve_only: false,
            toggles: SolverToggles::default(),
            lp_method: LpMethod::Auto,
            replay_trace: None,
            shadow_cut_pool: false,
            initial_primal_cutoff: None,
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
    pub replay_trace: Option<ReplayTrace>,
}

fn build_replay_header(problem: &MipProblem, config: &SolveConfig) -> Option<ReplayHeader> {
    let rc = config.replay_trace?;
    let lp_method = match config.lp_method {
        LpMethod::Auto => "auto",
        LpMethod::DualSimplex => "dual_simplex",
        LpMethod::Barrier => "barrier",
    };
    Some(ReplayHeader {
        schema_version: REPLAY_TRACE_SCHEMA_VERSION,
        instance: problem.name.clone(),
        model_fingerprint: fingerprint_mip(problem),
        seed: config.seed,
        threads: config.threads.max(1),
        deterministic: config.deterministic,
        node_limit: config.node_limit,
        lp_iter_limit: config.lp_iter_limit,
        work_limit: config.work_limit,
        max_bytes: rc.max_bytes,
        lp_method: lp_method.to_string(),
        disabled_components: disabled_component_names(&config.toggles),
    })
}

/// Runs the MIP solver on `problem` with `config`.
#[must_use]
pub fn solve_mip(problem: &MipProblem, config: &SolveConfig) -> SolveOutput {
    solve_mip_with_trace_sink(problem, config, None, None)
}

/// Runs the MIP solver with an optional live trace sink and periodic heartbeat interval.
///
/// Events streamed to `sink` are always unscaled into original problem space, and `Heartbeat`
/// events are emitted solely to `sink` (never added to `SolveOutput::trace`).
#[must_use]
pub fn solve_mip_with_trace_sink(
    problem: &MipProblem,
    config: &SolveConfig,
    mut sink: Option<TraceSink<'_>>,
    heartbeat_interval_s: Option<f64>,
) -> SolveOutput {
    let time_limit_s = sanitize_time_limit_s(config.time_limit_s);
    let work_session = WorkSession::new(config.work_limit);
    let budget = Budget::from_config(
        config.deterministic,
        time_limit_s,
        config.node_limit,
        config.lp_iter_limit,
    )
    .with_work_limit(config.work_limit)
    .with_clock_scale(config.clock_scale);
    let solve_timer = budget.start_timer();

    let run_ctx = AttemptEnv {
        time_limit_s,
        budget,
        solve_timer,
        work_session: &work_session,
        heartbeat_interval_s,
    };
    let has_sink = sink.is_some();
    let mut forward = |ev: &TraceEvent| {
        if let Some(s) = sink.as_deref_mut() {
            s(ev);
        }
    };
    let (out, reform_reduced) = run_solve_attempt(
        problem,
        config,
        &run_ctx,
        has_sink.then_some(&mut forward as TraceSink<'_>),
    );
    if out.stats.status == SolveStatus::Unknown && reform_reduced && !budget.is_stopped() {
        let mut fallback_config = config.clone();
        fallback_config.toggles.disable(Component::RowAggregation);
        fallback_config
            .toggles
            .disable(Component::RowAggregationOptional);
        fallback_config.toggles.disable(Component::BlockProjection);
        return run_solve_attempt(
            problem,
            &fallback_config,
            &run_ctx,
            has_sink.then_some(&mut forward as TraceSink<'_>),
        )
        .0;
    }
    out
}

struct AttemptEnv<'a> {
    time_limit_s: f64,
    budget: Budget,
    solve_timer: Timer,
    work_session: &'a WorkSession,
    heartbeat_interval_s: Option<f64>,
}

fn run_solve_attempt(
    problem: &MipProblem,
    config: &SolveConfig,
    env: &AttemptEnv<'_>,
    sink: Option<TraceSink<'_>>,
) -> (SolveOutput, bool) {
    let mut trace = TraceLog::new(sink, env.heartbeat_interval_s);
    trace.push(TraceEvent::Start {
        instance: problem.name.clone(),
        num_vars: problem.num_vars(),
        num_rows: problem.num_rows(),
        seed: config.seed,
    });

    let presolve_mark = ProfileMark::start_scaled(config.clock_scale);
    let presolve_cap = (env.time_limit_s * 0.45).clamp(0.2, 15.0);
    let pre = presolve_mip_with_options(
        problem,
        config.debug_solution.as_ref(),
        env.budget.sub_budget(presolve_cap),
        &config.toggles,
    );
    let row_agg_reduced = (config.toggles.is_enabled(Component::RowAggregation)
        || config.toggles.is_enabled(Component::RowAggregationOptional))
        && pre
            .stats
            .passes
            .get("row_aggregation")
            .is_some_and(|p| p.vars_substituted > 0);
    let block_proj_reduced = config.toggles.is_enabled(Component::BlockProjection)
        && pre
            .stats
            .passes
            .get("block_projection")
            .is_some_and(|p| p.vars_substituted > 0);
    let reform_reduced = row_agg_reduced || block_proj_reduced;
    let (pre_telemetry, presolve_s) = build_pre_telemetry(problem, &pre, presolve_mark);

    if let Some(outcome) = resolve_presolve_outcome(
        problem,
        &pre,
        config.initial_primal_cutoff,
        env.budget,
        env.solve_timer,
        &mut trace,
    ) {
        let replay = build_replay_header(problem, config).map(|h| ReplayRecorder::new(h).finish());
        let zero_metrics = FinishMetrics::presolve_only(presolve_s, 0.0, pre_telemetry, replay);
        return (
            finish_output(
                problem,
                config,
                outcome,
                zero_metrics,
                env.work_session.elapsed(),
                env.solve_timer,
                trace,
            ),
            reform_reduced,
        );
    }

    let ctx = SolveCtx {
        problem,
        config,
        pre: &pre,
        budget: env.budget,
        solve_timer: env.solve_timer,
        work_session: env.work_session,
        presolve_s,
        pre_telemetry: &pre_telemetry,
    };
    if config.presolve_only {
        return (finish_presolve_only(&ctx, trace), reform_reduced);
    }

    (run_search_stage(&ctx, trace), reform_reduced)
}

fn finish_gpu_early_optimal(
    ctx: &SolveCtx<'_>,
    outcome: VerifiedOutcome,
    heuristics_s: f64,
    heuristics_work: u64,
    trace: TraceLog<'_>,
) -> SolveOutput {
    let replay =
        build_replay_header(ctx.problem, ctx.config).map(|h| ReplayRecorder::new(h).finish());
    let mut tel = ctx.pre_telemetry.clone();
    let mut gpu_prof = BTreeMap::new();
    gpu_prof.insert(
        ProfileComponent::Heuristics.as_str().to_string(),
        ComponentProfile {
            calls: 1,
            time_s: heuristics_s,
            work_units: heuristics_work,
        },
    );
    merge_profile_maps(&mut tel.profiler, &gpu_prof);
    let metrics = FinishMetrics::presolve_only(ctx.presolve_s, heuristics_s, tel, replay);
    ctx.finish(outcome, metrics, trace)
}

fn invoke_root_cut_hook(cut_cfg: &CutConfig, args: &mut CutHookArgs<'_, '_>) -> usize {
    let mut call_cfg = cut_cfg.clone();
    let orig_num_rows = args
        .lp
        .orig_row_map
        .iter()
        .position(Option::is_none)
        .unwrap_or(args.lp.num_rows);
    let orig_nnz = args
        .lp
        .row_starts
        .get(orig_num_rows)
        .copied()
        .unwrap_or(args.lp.row_vals.len());
    let base_work = call_cfg
        .work_budget
        .unwrap_or_else(|| root_cut_work_budget(args.root_lp_work, orig_nnz));
    let frac = args.cut_budget_frac.unwrap_or(if args.is_secondary_pass {
        call_cfg.restart_budget_frac
    } else {
        1.0
    });
    let work_budget = ((base_work as f64) * frac).round().max(1.0) as u64;
    call_cfg.work_budget = Some(work_budget);
    let env = CutEnv {
        reduced: args.reduced,
        map: args.map,
        debug_sol: args.debug_sol,
        cut_cfg: &call_cfg,
    };
    let mut pctx = CutLoopProfileCtx {
        lp_iters: args.lp_iters,
        telemetry: args.telemetry,
        profiler: args.profiler,
        best_root_cut_obj: args.best_root_cut_obj,
        trace: Some(&mut *args.trace),
        primal_orig: args.primal_orig,
        shadow: args.shadow.as_deref_mut(),
        final_lp: Some(args.final_lp),
        dual_archive: Some(args.dual_archive),
        model_generation: args.model_generation,
        cur_primal_bound: args.cur_primal_bound,
        min_obj_offset: args.min_obj_offset,
        use_cutoff_scope: args.use_cutoff_scope,
        round_heur: args.round_heur.take(),
    };
    run_root_cut_loop_profiled(
        &env,
        args.lp,
        args.basis,
        args.cut_cache,
        args.primal,
        &mut pctx,
    )
}

fn run_search_stage(ctx: &SolveCtx<'_>, mut trace: TraceLog<'_>) -> SolveOutput {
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
        heuristics_work,
    }) = gpu_pre
    {
        return finish_gpu_early_optimal(ctx, outcome, heuristics_s, heuristics_work, trace);
    }

    let (mut search_cfg, cut_cfg) = build_stage_configs(ctx.config, ctx.budget);
    let mut hook = |args: &mut CutHookArgs<'_, '_>| invoke_root_cut_hook(&cut_cfg, args);

    let enable_lattice = ctx.config.toggles.is_enabled(Component::Lattice);
    let scaled = enable_lattice
        .then(|| ScaledSearchModels::try_build(ctx.problem, &ctx.pre.reduced))
        .flatten();
    if let (Some(sc), Some(cutoff)) = (scaled.as_ref(), search_cfg.initial_primal_cutoff) {
        search_cfg.initial_primal_cutoff = Some((cutoff - sc.orig_offset) / sc.step);
    }
    let (sp_orig, sp_reduced) = scaled
        .as_ref()
        .map_or((ctx.problem, &ctx.pre.reduced), |sc| {
            (&sc.scaled_orig, &sc.scaled_reduced)
        });
    let scaled_cert = ctx.pre.block_proj_cert.as_ref().map(|cert| {
        scaled.as_ref().map_or_else(
            || std::sync::Arc::clone(cert),
            |sc| std::sync::Arc::new(cert.with_obj_scale(sc.step, sc.orig_offset)),
        )
    });
    let sp = SearchProblem {
        orig: sp_orig,
        reduced: sp_reduced,
        map: &ctx.pre.map,
        initial_conflicts: &ctx.pre.binary_conflicts,
        block_proj_cert: scaled_cert.as_deref(),
    };
    let search_dbg = ctx
        .pre
        .debug_sol
        .as_ref()
        .or(ctx.config.debug_solution.as_ref());
    let replay_header = build_replay_header(ctx.problem, ctx.config);
    trace.set_lattice_unscale(scaled.as_ref().map(|sc| (sc.step, sc.orig_offset)));
    let mut out = run_branch_and_bound_with_trace(
        &sp,
        &search_cfg,
        search_dbg,
        ctx.budget,
        &mut trace,
        Some(&mut hook),
        replay_header,
    );
    trace.set_lattice_unscale(None);
    out.trace = trace.take_events();

    let outcome = finalize_search_outcome(
        ctx.problem,
        &ctx.pre.reduced,
        scaled.as_ref(),
        &mut out,
        fallback_dual,
        search_dbg,
        enable_lattice,
    );
    let mut metrics = build_search_finish_metrics(&out, ctx.presolve_s, ctx.pre_telemetry);
    let outcome = apply_gpu_post_search(
        ctx.problem,
        outcome,
        gpu_pre,
        &mut metrics.phases.heuristics_s,
        &mut metrics.telemetry,
        &mut out.trace,
    );
    trace.replace_events(out.trace);
    ctx.finish(outcome, metrics, trace)
}

struct SolveCtx<'a> {
    problem: &'a MipProblem,
    config: &'a SolveConfig,
    pre: &'a crate::presolve::PresolveOutput,
    budget: Budget,
    solve_timer: Timer,
    work_session: &'a WorkSession,
    presolve_s: f64,
    pre_telemetry: &'a SubsystemTelemetry,
}

impl SolveCtx<'_> {
    fn finish(&self, o: VerifiedOutcome, m: FinishMetrics, t: TraceLog<'_>) -> SolveOutput {
        finish_output(
            self.problem,
            self.config,
            o,
            m,
            self.work_session.elapsed(),
            self.solve_timer,
            t,
        )
    }
}

fn finish_presolve_only(ctx: &SolveCtx<'_>, trace: TraceLog<'_>) -> SolveOutput {
    let status = if is_interrupted() {
        SolveStatus::Interrupted
    } else if ctx.budget.is_work_exceeded() {
        SolveStatus::WorkLimit
    } else if ctx.budget.is_time_exceeded() {
        SolveStatus::TimeLimit
    } else {
        SolveStatus::NodeLimit
    };
    let dual = compute_box_dual_bound(ctx.problem, &ctx.pre.orig_lb, &ctx.pre.orig_ub);
    let outcome = VerifiedOutcome::new(ctx.problem.obj_sense, status, None, dual, None);
    let replay =
        build_replay_header(ctx.problem, ctx.config).map(|h| ReplayRecorder::new(h).finish());
    ctx.finish(
        outcome,
        FinishMetrics::presolve_only(ctx.presolve_s, 0.0, ctx.pre_telemetry.clone(), replay),
        trace,
    )
}

fn sanitize_time_limit_s(time_limit_s: f64) -> f64 {
    if time_limit_s.is_nan() {
        f64::INFINITY
    } else {
        time_limit_s.max(0.0)
    }
}

fn build_stage_configs(config: &SolveConfig, budget: Budget) -> (SearchConfig, CutConfig) {
    let time_limit_s = sanitize_time_limit_s(config.time_limit_s);
    let search_cfg = SearchConfig {
        time_limit_s,
        seed: config.seed,
        threads: config.threads.max(1),
        verbose: config.verbose,
        enable_strong_branching: true,
        enable_heuristics: true,
        max_nodes: config.node_limit,
        allow_submip: true,
        toggles: config.toggles.clone(),
        lp_method: config.lp_method,
        shadow_cut_pool: config.shadow_cut_pool,
        initial_primal_cutoff: config.initial_primal_cutoff,
    };
    let cut_cfg = CutConfig {
        max_rounds: 100,
        max_cuts_per_round: 200,
        max_active_cuts: 2_000,
        seed: config.seed,
        threads: config.threads.max(1),
        budget,
        toggles: config.toggles.clone(),
        ..CutConfig::default()
    };
    (search_cfg, cut_cfg)
}

fn resolve_presolve_outcome(
    problem: &MipProblem,
    pre: &crate::presolve::PresolveOutput,
    initial_primal_cutoff: Option<f64>,
    budget: Budget,
    solve_timer: Timer,
    trace: &mut TraceLog<'_>,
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
            if let Some(cutoff) = initial_primal_cutoff.filter(|v| v.is_finite()) {
                let min_obj = crate::reformulate::lattice::to_min_val(problem.obj_sense, obj);
                let min_cut = crate::reformulate::lattice::to_min_val(problem.obj_sense, cutoff);
                if min_obj >= min_cut - 1e-9 {
                    return VerifiedOutcome::new(
                        problem.obj_sense,
                        SolveStatus::Infeasible,
                        None,
                        None,
                        None,
                    );
                }
            }
            trace.push(TraceEvent::Incumbent {
                node: NodeId(0),
                primal_bound: obj,
                elapsed_s: solve_timer.elapsed_s(),
                work_units: crate::work::current(),
                source: Some("presolve:fixed".into()),
            });
            let sol = Some(Solution {
                obj_value: obj,
                values: vals.clone(),
            });
            VerifiedOutcome::new(
                problem.obj_sense,
                SolveStatus::Optimal,
                Some(obj),
                Some(obj),
                sol,
            )
        }),
        PresolveStatus::Reduced => budget.is_time_exceeded().then(|| {
            let dual = compute_box_dual_bound(problem, &pre.orig_lb, &pre.orig_ub);
            let status = if is_interrupted() {
                SolveStatus::Interrupted
            } else if budget.is_work_exceeded() {
                SolveStatus::WorkLimit
            } else {
                SolveStatus::TimeLimit
            };
            VerifiedOutcome::new(problem.obj_sense, status, None, dual, None)
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::problem::{ConstraintRow, ObjSense, RowSense, VarType, Variable};

    #[test]
    fn presolve_only_mode_stops_before_search_with_populated_telemetry() {
        let vars: Vec<Variable> = (0..6)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -(f64::from(j) + 1.0),
            })
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "cap".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 5.0,
                cols: (0..6).map(ColIdx).collect(),
                vals: vec![2.0; 6],
            },
            ConstraintRow {
                name: "pair".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            },
        ];
        let prob = MipProblem::new(
            "presolve_only_test".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let out = solve_mip(
            &prob,
            &SolveConfig {
                presolve_only: true,
                ..SolveConfig::default()
            },
        );
        assert_eq!(out.stats.status, SolveStatus::NodeLimit);
        assert_eq!(out.stats.nodes, 0);
        assert_eq!(out.stats.lp_iters, 0);
        assert_eq!(out.stats.telemetry.matrix.orig_rows, 2);
        assert_eq!(out.stats.telemetry.matrix.orig_cols, 6);
        assert!(out.stats.telemetry.matrix.presolved_cols <= 6);
        assert!(
            !out.stats.telemetry.presolve_passes.is_empty(),
            "presolve_passes telemetry should be populated"
        );
    }

    fn coupled_knapsack_problem(
        name: &str,
        sense: ObjSense,
        obj_scale: f64,
        obj_offset: f64,
    ) -> MipProblem {
        let base_profits = [
            13.0, 11.0, 9.0, 8.0, 7.0, 6.0, 12.0, 10.0, 8.0, 7.0, 5.0, 4.0,
        ];
        let sign = match sense {
            ObjSense::Minimize => -1.0,
            ObjSense::Maximize => 1.0,
        };
        let vars: Vec<Variable> = base_profits
            .iter()
            .enumerate()
            .map(|(i, &p)| Variable {
                name: format!("x{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: sign * p * obj_scale,
            })
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "k1".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 11.0,
                cols: vec![0, 1, 2, 3, 4, 5].into_iter().map(ColIdx).collect(),
                vals: vec![7.0, 6.0, 5.0, 4.0, 4.0, 3.0],
            },
            ConstraintRow {
                name: "k2".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 11.0,
                cols: vec![6, 7, 8, 9, 10, 11].into_iter().map(ColIdx).collect(),
                vals: vec![7.0, 6.0, 5.0, 4.0, 3.0, 2.0],
            },
            ConstraintRow {
                name: "link1".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 9.0,
                cols: vec![0, 2, 4, 6, 8, 10].into_iter().map(ColIdx).collect(),
                vals: vec![5.0, 4.0, 3.0, 5.0, 4.0, 2.0],
            },
            ConstraintRow {
                name: "link2".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 9.0,
                cols: vec![1, 3, 5, 7, 9, 11].into_iter().map(ColIdx).collect(),
                vals: vec![5.0, 4.0, 3.0, 5.0, 4.0, 2.0],
            },
        ];
        MipProblem::new(
            name.to_string(),
            "obj".to_string(),
            sense,
            obj_offset,
            vars,
            rows,
        )
    }

    fn assert_root_telemetry_matches_unscaled(sense: ObjSense, obj_scale: f64, obj_offset: f64) {
        let prob = coupled_knapsack_problem("lattice_tel", sense, obj_scale, obj_offset);
        let cfg_scaled = SolveConfig {
            time_limit_s: 10.0,
            threads: 1,
            seed: 42,
            ..SolveConfig::default()
        };
        let mut no_lattice_toggles = SolverToggles::default();
        no_lattice_toggles.disable(Component::Lattice);
        let cfg_unscaled = SolveConfig {
            toggles: no_lattice_toggles,
            ..cfg_scaled.clone()
        };

        let out_scaled = solve_mip(&prob, &cfg_scaled);
        let out_unscaled = solve_mip(&prob, &cfg_unscaled);

        assert_eq!(out_scaled.stats.status, SolveStatus::Optimal);
        assert_eq!(out_unscaled.stats.status, SolveStatus::Optimal);
        let primal = out_scaled.stats.primal_bound.unwrap_or(f64::NAN);
        let ref_primal = out_unscaled.stats.primal_bound.unwrap_or(f64::NAN);
        assert!(
            (primal - ref_primal).abs() < 1e-9,
            "primal mismatch: scaled={primal} unscaled={ref_primal}"
        );
        assert!(out_scaled.stats.dual_bound.is_some());
        assert!(out_unscaled.stats.dual_bound.is_some());
        let dual = out_scaled.stats.dual_bound.unwrap_or(f64::NAN);
        let ref_dual = out_unscaled.stats.dual_bound.unwrap_or(f64::NAN);
        match sense {
            ObjSense::Minimize => assert!(
                ref_dual <= primal + 1e-9,
                "unscaled min dual {ref_dual} exceeded primal {primal}"
            ),
            ObjSense::Maximize => assert!(
                ref_dual >= primal - 1e-9,
                "unscaled max dual {ref_dual} fell below primal {primal}"
            ),
        }
        assert!(
            (dual - ref_dual).abs() < 1e-4,
            "dual mismatch: scaled={dual} unscaled={ref_dual}"
        );

        let tel = &out_scaled.stats.telemetry;
        let ref_tel = &out_unscaled.stats.telemetry;

        assert!(tel.root_lp_bound.is_some());
        assert!(ref_tel.root_lp_bound.is_some());
        let rlp = tel.root_lp_bound.unwrap_or(f64::NAN);
        let ref_rlp = ref_tel.root_lp_bound.unwrap_or(f64::NAN);
        assert!(
            (rlp - ref_rlp).abs() < 1e-4,
            "root_lp_bound not unscaled: got {rlp}, expected {ref_rlp}"
        );

        assert!(tel.search.root_bound_before_cuts.is_some());
        let before = tel.search.root_bound_before_cuts.unwrap_or(f64::NAN);
        assert!(
            (before - ref_rlp).abs() < 1e-4,
            "root_bound_before_cuts not unscaled: got {before}, expected {ref_rlp}"
        );

        assert!(tel.search.root_bound_after_cuts.is_some());
        assert!(ref_tel.search.root_bound_after_cuts.is_some());
        let after = tel.search.root_bound_after_cuts.unwrap_or(f64::NAN);
        let ref_after = ref_tel.search.root_bound_after_cuts.unwrap_or(f64::NAN);
        match sense {
            ObjSense::Minimize => {
                assert!(
                    after >= before - 1e-4 && after <= dual + 1e-4,
                    "minimize root_bound_after_cuts out of [before={before}, dual={dual}]: got {after}"
                );
            }
            ObjSense::Maximize => {
                assert!(
                    after <= before + 1e-4 && after >= dual - 1e-4,
                    "maximize root_bound_after_cuts out of [dual={dual}, before={before}]: got {after}"
                );
            }
        }
        assert!(
            (after - ref_after).abs() < 1e-2 * obj_scale.max(1.0),
            "root_bound_after_cuts far from unscaled reference: got {after}, ref {ref_after}"
        );

        let cut_gain: f64 = tel.cuts_by_family.values().map(|c| c.bound_gain).sum();
        let observed_root_gain = match sense {
            ObjSense::Minimize => (after - before).max(0.0),
            ObjSense::Maximize => (before - after).max(0.0),
        };
        if observed_root_gain > 1e-3 * obj_scale {
            assert!(
                cut_gain >= 0.5 * observed_root_gain,
                "cuts_by_family bound_gain not unscaled: cut_gain={cut_gain}, observed_root_gain={observed_root_gain}"
            );
        }
    }

    #[test]
    fn root_telemetry_bounds_unscaled_under_lattice_minimize() {
        assert_root_telemetry_matches_unscaled(ObjSense::Minimize, 200.0, 17.5);
    }

    #[test]
    fn root_telemetry_bounds_unscaled_under_lattice_maximize() {
        assert_root_telemetry_matches_unscaled(ObjSense::Maximize, 50.0, 37.25);
    }

    #[test]
    fn lp_method_barrier_and_disable_toggle_match_dual_simplex() {
        let prob = coupled_knapsack_problem("barrier_toggle_test", ObjSense::Minimize, 1.0, 5.0);
        let out_dual = solve_mip(
            &prob,
            &SolveConfig {
                lp_method: LpMethod::DualSimplex,
                ..SolveConfig::default()
            },
        );
        let out_bar = solve_mip(
            &prob,
            &SolveConfig {
                lp_method: LpMethod::Barrier,
                ..SolveConfig::default()
            },
        );
        let mut disabled = SolverToggles::default();
        disabled.disable(Component::Barrier);
        let out_disabled = solve_mip(
            &prob,
            &SolveConfig {
                lp_method: LpMethod::Barrier,
                toggles: disabled,
                ..SolveConfig::default()
            },
        );
        assert_eq!(out_dual.stats.status, SolveStatus::Optimal);
        assert_eq!(out_bar.stats.status, SolveStatus::Optimal);
        assert_eq!(out_disabled.stats.status, SolveStatus::Optimal);
        let d_obj = out_dual.stats.primal_bound.unwrap_or(f64::NAN);
        let b_obj = out_bar.stats.primal_bound.unwrap_or(f64::NAN);
        let dis_obj = out_disabled.stats.primal_bound.unwrap_or(f64::NAN);
        assert!((d_obj - b_obj).abs() < 1e-6);
        assert!((d_obj - dis_obj).abs() < 1e-6);
    }

    #[test]
    fn solve_mip_with_nan_time_limit_does_not_panic() {
        let prob = coupled_knapsack_problem("nan_tl_test", ObjSense::Minimize, 1.0, 5.0);
        let out = solve_mip(
            &prob,
            &SolveConfig {
                time_limit_s: f64::NAN,
                ..SolveConfig::default()
            },
        );
        assert_eq!(out.stats.status, SolveStatus::Optimal);
    }

    #[test]
    fn solve_mip_root_cuts_are_invariant_across_wall_clock_time_limits() {
        let prob = coupled_knapsack_problem("cut_tl_invariance", ObjSense::Minimize, 1.0, 0.0);
        let run = |time_limit_s: f64, clock_scale: f64| {
            let out = solve_mip(
                &prob,
                &SolveConfig {
                    time_limit_s,
                    clock_scale,
                    node_limit: Some(1),
                    seed: 42,
                    deterministic: false,
                    ..SolveConfig::default()
                },
            );
            let s = out.stats.telemetry.search;
            (
                s.root_cut_rounds,
                out.stats.cuts_applied,
                s.root_cut_stop_reason,
                s.root_bound_after_cuts.map(f64::to_bits),
                out.stats.dual_bound.map(f64::to_bits),
            )
        };

        let r_10s = run(10.0, 1.0);
        let r_300s = run(300.0, 1.0);
        let r_scaled = run(300.0, 25.0);
        assert!(r_10s.0 >= 1, "expected root cut rounds to execute");
        assert!(r_10s.1 > 0, "expected root cuts to be applied");
        assert_eq!(r_10s, r_300s, "10s vs 300s solve_mip root cuts diverged");
        assert_eq!(
            r_10s, r_scaled,
            "1x vs 25x clock-scaled solve_mip root cuts diverged"
        );
    }

    #[test]
    fn initial_primal_cutoff_prunes_suboptimal_branches_and_never_emits_fake_solution() {
        for (sense, obj_scale, obj_offset) in [
            (ObjSense::Minimize, 1.0, 0.0),
            (ObjSense::Minimize, 200.0, 17.5),
            (ObjSense::Maximize, 50.0, 37.25),
        ] {
            let prob = coupled_knapsack_problem("cutoff_test", sense, obj_scale, obj_offset);
            let base = solve_mip(&prob, &SolveConfig::default());
            assert_eq!(base.stats.status, SolveStatus::Optimal);
            let opt = base.stats.primal_bound.unwrap_or(f64::NAN);
            assert!(opt.is_finite());

            let strict_cutoff = match sense {
                ObjSense::Minimize => opt - 10.0 * obj_scale,
                ObjSense::Maximize => opt + 10.0 * obj_scale,
            };
            let out_strict = solve_mip(
                &prob,
                &SolveConfig {
                    initial_primal_cutoff: Some(strict_cutoff),
                    ..SolveConfig::default()
                },
            );
            assert_eq!(
                out_strict.stats.status,
                SolveStatus::Infeasible,
                "sense={sense:?}: strict cutoff better than opt should fathom to Infeasible"
            );
            assert!(
                out_strict.solution.is_none(),
                "cutoff-only solve must never emit a fake solution"
            );
            assert!(
                out_strict.stats.primal_bound.is_none(),
                "cutoff-only solve must not report an unverified primal_bound"
            );

            let loose_cutoff = match sense {
                ObjSense::Minimize => opt + 2.0 * obj_scale,
                ObjSense::Maximize => opt - 2.0 * obj_scale,
            };
            let out_loose = solve_mip(
                &prob,
                &SolveConfig {
                    initial_primal_cutoff: Some(loose_cutoff),
                    ..SolveConfig::default()
                },
            );
            assert_eq!(out_loose.stats.status, SolveStatus::Optimal);
            assert!(out_loose.solution.is_some());
            assert!(
                (out_loose.stats.primal_bound.unwrap_or(f64::NAN) - opt).abs() < 1e-4 * obj_scale
            );
        }
    }

    fn cyclic_triple_problem(
        name: &str,
        sense: ObjSense,
        step: f64,
        offset: f64,
        with_cont_obj_var: bool,
    ) -> MipProblem {
        let n = match sense {
            ObjSense::Minimize => 10usize,
            ObjSense::Maximize => 8usize,
        };
        let mut vars: Vec<Variable> = (0..n)
            .map(|i| Variable {
                name: format!("x{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: if with_cont_obj_var { 0.0 } else { step },
            })
            .collect();
        let mut rows: Vec<ConstraintRow> = (0..n)
            .map(|i| {
                let cols = vec![
                    ColIdx(i as u32),
                    ColIdx(((i + 1) % n) as u32),
                    ColIdx(((i + 2) % n) as u32),
                ];
                match sense {
                    ObjSense::Minimize => ConstraintRow {
                        name: format!("t{i}"),
                        sense: RowSense::Ge,
                        lhs: 1.0,
                        rhs: f64::INFINITY,
                        cols,
                        vals: vec![1.0, 1.0, 1.0],
                    },
                    ObjSense::Maximize => ConstraintRow {
                        name: format!("t{i}"),
                        sense: RowSense::Le,
                        lhs: f64::NEG_INFINITY,
                        rhs: 1.0,
                        cols,
                        vals: vec![1.0, 1.0, 1.0],
                    },
                }
            })
            .collect();
        let prob_offset = if with_cont_obj_var {
            vars.push(Variable {
                name: "z".to_string(),
                var_type: VarType::Continuous,
                lb: f64::NEG_INFINITY,
                ub: f64::INFINITY,
                obj: 1.0,
            });
            let mut cols: Vec<ColIdx> = (0..n).map(|i| ColIdx(i as u32)).collect();
            let mut vals: Vec<f64> = vec![-step; n];
            cols.push(ColIdx(n as u32));
            vals.push(1.0);
            rows.push(ConstraintRow {
                name: "obj_def".to_string(),
                sense: RowSense::Eq,
                lhs: offset,
                rhs: offset,
                cols,
                vals,
            });
            0.0
        } else {
            offset
        };
        MipProblem::new(
            name.to_string(),
            "obj".to_string(),
            sense,
            prob_offset,
            vars,
            rows,
        )
    }

    fn toggles_without_cuts() -> SolverToggles {
        let mut t = SolverToggles::default();
        for c in [
            Component::Cmir,
            Component::FlowCover,
            Component::KnapsackCover,
            Component::CliqueCuts,
            Component::ImpliedBoundCuts,
            Component::ZeroHalf,
            Component::McfCuts,
            Component::Gmi,
        ] {
            t.disable(c);
        }
        t
    }

    fn assert_cyclic_triple_root_lattice(
        sense: ObjSense,
        step: f64,
        offset: f64,
        with_cont_z: bool,
    ) {
        let expected_int_sum = match sense {
            ObjSense::Minimize => 4.0,
            ObjSense::Maximize => 2.0,
        };
        let expected_opt = expected_int_sum * step + offset;
        let prob = cyclic_triple_problem("triple_lat", sense, step, offset, with_cont_z);
        let mut dbg_vals = match sense {
            ObjSense::Minimize => vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            ObjSense::Maximize => vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        };
        if with_cont_z {
            dbg_vals.push(expected_opt);
        }
        let dbg = DebugSolution::new(dbg_vals, 1e-6);

        let out_default = solve_mip(
            &prob,
            &SolveConfig {
                debug_solution: Some(dbg.clone()),
                ..SolveConfig::default()
            },
        );
        assert_eq!(out_default.stats.status, SolveStatus::Optimal);
        assert_eq!(
            out_default.stats.nodes, 1,
            "sense={sense:?} step={step} offset={offset} cont_z={with_cont_z}: expected root optimality in 1 node"
        );
        let pb = out_default.stats.primal_bound.unwrap_or(f64::NAN);
        assert!(
            (pb - expected_opt).abs() < 1e-6,
            "expected opt {expected_opt}, got {pb}"
        );

        let no_cuts = toggles_without_cuts();
        let out_no_cuts = solve_mip(
            &prob,
            &SolveConfig {
                toggles: no_cuts.clone(),
                debug_solution: Some(dbg.clone()),
                ..SolveConfig::default()
            },
        );
        assert_eq!(out_no_cuts.stats.status, SolveStatus::Optimal);
        assert_eq!(
            out_no_cuts.stats.nodes, 1,
            "sense={sense:?} step={step} offset={offset} cont_z={with_cont_z}: lattice must close root without cuts"
        );
        let rlp = out_no_cuts
            .stats
            .telemetry
            .root_lp_bound
            .unwrap_or(f64::NAN);
        let before_cuts = out_no_cuts
            .stats
            .telemetry
            .search
            .root_bound_before_cuts
            .unwrap_or(f64::NAN);
        let after_cuts = out_no_cuts
            .stats
            .telemetry
            .search
            .root_bound_after_cuts
            .unwrap_or(f64::NAN);
        assert!((before_cuts - rlp).abs() < 1e-6);
        assert!((after_cuts - rlp).abs() < 1e-6);
        match sense {
            ObjSense::Minimize => assert!(
                rlp > expected_opt - step + 1e-5 * step && rlp < expected_opt - 1e-4 * step,
                "raw root_lp_bound must stay strictly fractional below {expected_opt}, got {rlp}"
            ),
            ObjSense::Maximize => assert!(
                rlp > expected_opt + 1e-4 * step && rlp < expected_opt + step - 1e-5 * step,
                "raw root_lp_bound must stay strictly fractional above {expected_opt}, got {rlp}"
            ),
        }

        if with_cont_z {
            let mut no_cuts_no_lat = no_cuts;
            no_cuts_no_lat.disable(Component::Lattice);
            let out_no_lat = solve_mip(
                &prob,
                &SolveConfig {
                    toggles: no_cuts_no_lat,
                    debug_solution: Some(dbg),
                    ..SolveConfig::default()
                },
            );
            assert_eq!(out_no_lat.stats.status, SolveStatus::Optimal);
            assert!(
                out_no_lat.stats.nodes > 1,
                "sense={sense:?} step={step} offset={offset}: disabling Lattice should require branching"
            );
        }
    }

    #[test]
    fn root_lattice_closes_direct_and_continuous_obj_var_formulations_in_one_node() {
        for (sense, step, offset) in [
            (ObjSense::Minimize, 1.0, 0.0),
            (ObjSense::Maximize, 1.0, 0.0),
            (ObjSense::Minimize, 5.0, 0.25),
            (ObjSense::Maximize, 5.0, 17.5),
            (ObjSense::Minimize, 3.0, 17.5),
            (ObjSense::Maximize, 3.0, 0.25),
        ] {
            for with_cont_z in [false, true] {
                assert_cyclic_triple_root_lattice(sense, step, offset, with_cont_z);
            }
        }
    }

    #[test]
    fn surviving_continuous_objective_term_is_not_falsely_lattice_rounded() {
        let mut vars: Vec<Variable> = (0..5)
            .map(|i| Variable {
                name: format!("x{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 1.0,
            })
            .collect();
        vars.push(Variable {
            name: "y".to_string(),
            var_type: VarType::Continuous,
            lb: 0.0,
            ub: 1.0,
            obj: 0.5,
        });
        let mut rows: Vec<ConstraintRow> = (0..5)
            .map(|i| ConstraintRow {
                name: format!("e{i}"),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(i as u32), ColIdx(((i + 1) % 5) as u32)],
                vals: vec![1.0, 1.0],
            })
            .collect();
        rows.push(ConstraintRow {
            name: "link_y".to_string(),
            sense: RowSense::Ge,
            lhs: 2.2,
            rhs: f64::INFINITY,
            cols: vec![
                ColIdx(0),
                ColIdx(1),
                ColIdx(2),
                ColIdx(3),
                ColIdx(4),
                ColIdx(5),
            ],
            vals: vec![0.6, 0.6, 0.6, 0.6, 0.6, 1.0],
        });
        let prob = MipProblem::new(
            "cont_term_fractional_opt".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let dbg = DebugSolution::new(vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.4], 1e-6);
        let out = solve_mip(
            &prob,
            &SolveConfig {
                debug_solution: Some(dbg),
                ..SolveConfig::default()
            },
        );
        assert_eq!(out.stats.status, SolveStatus::Optimal);
        let pb = out.stats.primal_bound.unwrap_or(f64::NAN);
        let db = out.stats.dual_bound.unwrap_or(f64::NAN);
        assert!((pb - 3.2).abs() < 1e-5, "expected opt 3.2, got {pb}");
        assert!(db <= 3.2 + 1e-5, "dual bound must not exceed 3.2, got {db}");
    }

    #[test]
    fn near_integral_coefficient_on_large_domain_does_not_round_falsely() {
        let prob = MipProblem::new(
            "near_int_large_domain".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x".to_string(),
                    var_type: VarType::Integer,
                    lb: 0.0,
                    ub: 1e9,
                    obj: 1.000_000_000_5,
                },
                Variable {
                    name: "y".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 2.0,
                },
            ],
            vec![ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Ge,
                lhs: 2_000_000_001.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![2.0, 1.0],
            }],
        );
        let expected = 1_000_000_002.5_f64;
        let dbg = DebugSolution::new(vec![1_000_000_000.0, 1.0], 1e-6);
        let out = solve_mip(
            &prob,
            &SolveConfig {
                debug_solution: Some(dbg),
                ..SolveConfig::default()
            },
        );
        assert_eq!(out.stats.status, SolveStatus::Optimal);
        let pb = out.stats.primal_bound.unwrap_or(f64::NAN);
        let db = out.stats.dual_bound.unwrap_or(f64::NAN);
        assert!(
            (pb - expected).abs() < 1e-3,
            "expected {expected}, got {pb}"
        );
        assert!(
            db <= expected + 1e-3,
            "dual bound must not round past half-integer {expected}, got {db}"
        );
    }

    #[test]
    fn external_primal_cutoff_within_rel_gap_tol_does_not_falsely_return_infeasible() {
        let prob = cyclic_triple_problem(
            "cutoff_rel_gap_min",
            ObjSense::Minimize,
            1.0,
            999_996.0,
            false,
        );
        let opt = 1_000_000.0_f64;
        let cutoff = opt + 5e-7 * opt.abs();
        let out = solve_mip(
            &prob,
            &SolveConfig {
                initial_primal_cutoff: Some(cutoff),
                ..SolveConfig::default()
            },
        );
        assert_eq!(
            out.stats.status,
            SolveStatus::Optimal,
            "cutoff {cutoff} strictly above feasible opt {opt} must not falsely fathom as Infeasible"
        );
        assert!(out.solution.is_some());
        let pb = out.stats.primal_bound.unwrap_or(f64::NAN);
        assert!((pb - opt).abs() < 1e-6, "expected {opt}, got {pb}");

        let tight_cutoff = opt - 0.5;
        let out_infeas = solve_mip(
            &prob,
            &SolveConfig {
                initial_primal_cutoff: Some(tight_cutoff),
                ..SolveConfig::default()
            },
        );
        assert_eq!(out_infeas.stats.status, SolveStatus::Infeasible);
        assert!(out_infeas.solution.is_none());
    }
}
