//! Top-level MILP solver orchestrator connecting presolve, LP relaxation, cuts, and B&B search.

#[path = "solve_metrics.rs"]
mod metrics;

use crate::budget::{Budget, Timer};
use crate::cuts::{CutConfig, CutEnv, run_root_cut_loop};
use crate::gpu::{GpuPreSearch, apply_gpu_post_search, run_gpu_pre_search};
use crate::index::NodeId;
use crate::paranoia::DebugSolution;
use crate::presolve::{PresolveStatus, presolve_mip_with_options};
use crate::problem::MipProblem;
use crate::reformulate::components::{ComponentSolveEnv, solve_decomposed_components};
use crate::reformulate::lattice::{
    ScaledSearchModels, compute_box_dual_bound, finalize_search_outcome,
};
use crate::reformulate::{
    PatternReformulation, ReformulatedMip, try_pattern_reformulation_with_budget,
};
use crate::search::heuristics::verify_original_solution;
use crate::search::{SearchConfig, SearchProblem, run_branch_and_bound};
use crate::solve::metrics::{
    FinishMetrics, build_pre_telemetry, build_search_finish_metrics, count_active_rows_nnz,
    finish_output, merge_reform_trace_and_metrics,
};
use crate::stats::{SolveStats, SolveStatus, SubsystemTelemetry, TraceEvent};
use crate::toggles::{Component, SolverToggles};
use crate::types::VerifiedOutcome;

/// Runtime options passed from the CLI or library caller.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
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
    /// When `true`, stops immediately after Stage 1 presolve and Stage 1.5 pattern detection.
    pub presolve_only: bool,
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
            presolve_only: false,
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
    if config.presolve_only {
        return finish_presolve_only(&ctx, flags.allow_pattern, trace);
    }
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

    let enable_lattice = ctx.config.toggles.is_enabled(Component::Lattice);
    let scaled = enable_lattice
        .then(|| ScaledSearchModels::try_build(ctx.problem, &ctx.pre.reduced))
        .flatten();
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
        enable_lattice,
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

fn finish_pattern_infeasible(
    ctx: &ReformCtx<'_>,
    presolve_s: f64,
    trace: Vec<TraceEvent>,
) -> SolveOutput {
    #[cfg(feature = "paranoia")]
    assert!(
        ctx.config.debug_solution.is_none(),
        "PARANOIA: pattern reformulation declared problem infeasible while debug_solution exists"
    );
    let zero_metrics = FinishMetrics::presolve_only(presolve_s, 0.0, ctx.pre_telemetry.clone());
    let outcome = VerifiedOutcome::new(
        ctx.problem.obj_sense,
        SolveStatus::Infeasible,
        None,
        None,
        None,
    );
    ctx.finish(outcome, zero_metrics, trace)
}

fn finish_presolve_only(
    ctx: &ReformCtx<'_>,
    allow_pattern: bool,
    trace: Vec<TraceEvent>,
) -> SolveOutput {
    let (mut telemetry, mut presolve_s) = (ctx.pre_telemetry.clone(), ctx.presolve_s);
    if allow_pattern
        && ctx
            .config
            .toggles
            .is_enabled(Component::PatternReformulation)
    {
        let pat_timer = Timer::start();
        let pat =
            try_pattern_reformulation_with_budget(&ctx.pre.reduced, ctx.budget.sub_budget(0.25));
        presolve_s += pat_timer.elapsed_s();
        match pat {
            PatternReformulation::Unchanged => {}
            PatternReformulation::Infeasible => {
                return finish_pattern_infeasible(ctx, presolve_s, trace);
            }
            PatternReformulation::Reformulated(ref_mip) => {
                let (rows, nnz) = count_active_rows_nnz(&ref_mip.model);
                telemetry.matrix.presolved_rows = rows;
                telemetry.matrix.presolved_cols = ref_mip.model.num_vars();
                telemetry.matrix.presolved_nnz = nnz;
            }
        }
    }
    let status = if ctx.budget.is_time_exceeded() {
        SolveStatus::TimeLimit
    } else {
        SolveStatus::NodeLimit
    };
    let dual = compute_box_dual_bound(ctx.problem, &ctx.pre.orig_lb, &ctx.pre.orig_ub);
    let outcome = VerifiedOutcome::new(ctx.problem.obj_sense, status, None, dual, None);
    ctx.finish(
        outcome,
        FinishMetrics::presolve_only(presolve_s, 0.0, telemetry),
        trace,
    )
}

fn try_stage_reformulation(
    ctx: &ReformCtx<'_>,
    trace: &mut Vec<TraceEvent>,
) -> Option<SolveOutput> {
    match try_pattern_reformulation_with_budget(&ctx.pre.reduced, ctx.budget.sub_budget(0.25)) {
        PatternReformulation::Unchanged => None,
        PatternReformulation::Infeasible => Some(finish_pattern_infeasible(
            ctx,
            ctx.presolve_s,
            std::mem::take(trace),
        )),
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
        ctx.presolve_s,
        ctx.pre_telemetry,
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
            VerifiedOutcome::new(problem.obj_sense, SolveStatus::TimeLimit, None, dual, None)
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
}
