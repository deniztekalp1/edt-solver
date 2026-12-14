//! Exact deterministic Branch-and-Bound MIP search with warm-started Dual Simplex.
//!
//! Features:
//! - Compact delta bound representation + `Arc<Basis>` warm-starting.
//! - Hybrid bounded plunging + deterministic best-first (`BinaryHeap` by `(dual_bound, NodeId)`).
//! - Fast node-level FBBT propagation before LP solves.
//! - Reliability branching (limited strong branching + pseudocost product scoring).
//! - Reduced-cost fixing at root and child nodes.
//! - Root and periodic primal heuristics (rounding, LP-repair, LP-guided diving).

pub mod feas_jump;
pub mod heuristics;
mod telemetry;

use crate::budget::{Budget, Timer};
use crate::index::{ColIdx, NodeId};
use crate::lp::{Basis, DualSimplexSolver, LpConfig, LpProblem, LpStatus, VarStatus};
use crate::paranoia::DebugSolution;
use crate::presolve::{PresolveMap, PresolveStatus, presolve_mip_with_options};
use crate::problem::{MipProblem, ObjSense, VarType};
use crate::search::feas_jump::{FeasJumpConfig, try_feasibility_jump};
use crate::search::heuristics::{
    polish_binary_incumbent, polish_reduced_solution, try_diving_heuristic, try_feasibility_pump,
    try_rins_dive, try_rounding_heuristic, try_shift_and_propagate, verify_original_solution,
};
use crate::search::telemetry::{SearchMetrics, run_timed_heuristic};
use crate::stats::{SolveStatus, SubsystemTelemetry, TraceEvent};
use crate::toggles::{Component, SolverToggles};
use crate::types::ExactLpDual;
use std::cmp::Ordering;
use std::collections::{BTreeSet, BinaryHeap, VecDeque};
use std::sync::Arc;

const INT_TOL: f64 = 1e-6;
const BOUND_TOL: f64 = 1e-9;
const FEAS_TOL: f64 = 1e-6;
const ABS_GAP_TOL: f64 = 1e-6;
const REL_GAP_TOL: f64 = 1e-6;
const MAX_PLUNGE_DEPTH: u32 = 10;
const STRONG_BRANCH_MAX_CANDS: usize = 6;
const STRONG_BRANCH_ITER_LIMIT: u64 = 60;
const STRONG_BRANCH_RELIABLE_CNT: u32 = 4;
const MAX_ROOT_RESTARTS: u32 = 5;
const MAX_CONFLICT_CLAUSES: usize = 4_096;

/// Configuration options for the B&B search stage.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct SearchConfig {
    pub time_limit_s: f64,
    pub seed: u64,
    /// Number of worker threads (`1` = sequential zero-overhead path, `>1` = deterministic batch-parallel).
    pub threads: usize,
    pub verbose: bool,
    pub enable_strong_branching: bool,
    pub enable_heuristics: bool,
    /// Optional node cap (used by node-capped Sub-MIP heuristics such as RINS).
    pub max_nodes: Option<u64>,
    /// Whether heavy root/periodic heuristics (Feasibility Pump, Sub-MIP RINS, 1-opt polish) are enabled.
    pub allow_submip: bool,
    /// Per-component ablation toggles.
    pub toggles: SolverToggles,
}

/// Output produced by the B&B engine (in original problem space).
#[derive(Debug, Clone)]
pub struct SearchOutput {
    pub status: SolveStatus,
    pub primal_bound: Option<f64>,
    pub dual_bound: Option<f64>,
    pub solution: Option<Vec<f64>>,
    pub nodes: u64,
    pub lp_iters: u64,
    pub cuts_applied: u64,
    pub root_lp_s: f64,
    pub cuts_s: f64,
    pub heuristics_s: f64,
    pub search_s: f64,
    pub trace: Vec<TraceEvent>,
    pub telemetry: SubsystemTelemetry,
}

/// Single bound tightening applied on the path from root to a B&B node.
#[derive(Debug, Clone, Copy)]
struct BoundChange {
    col: u32,
    is_lower: bool,
    bound: f64,
    from_rc_fix: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BranchDir {
    Down,
    Up,
}

/// Open node stored in the best-first priority queue.
#[derive(Debug, Clone)]
struct SearchNode {
    id: NodeId,
    depth: u32,
    /// Provably valid lower bound in minimization canonical form.
    dual_bound: f64,
    /// Path of bound changes from the root bounds.
    bound_changes: Vec<BoundChange>,
    /// Parent's optimal basis for warm-starting Dual Simplex.
    basis: Option<Arc<Basis>>,
    /// Branching metadata for pseudocost updates.
    branched_var: Option<usize>,
    branch_dir: BranchDir,
    parent_lp_obj: f64,
    parent_frac: f64,
}

impl PartialEq for SearchNode {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for SearchNode {}

impl PartialOrd for SearchNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SearchNode {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap on `dual_bound`; on ties (e.g., flat-objective feasibility MIPs),
        // prefer deepest node first (DFS tie-breaking) to drive CDCL conflicts & primal solutions.
        other
            .dual_bound
            .total_cmp(&self.dual_bound)
            .then_with(|| self.depth.cmp(&other.depth))
            .then_with(|| other.id.cmp(&self.id))
    }
}

/// Pseudocost tracker for integer variables.
#[derive(Debug, Clone)]
struct Pseudocosts {
    down_sum: Vec<f64>,
    down_cnt: Vec<u32>,
    up_sum: Vec<f64>,
    up_cnt: Vec<u32>,
    global_down_sum: f64,
    global_down_cnt: u64,
    global_up_sum: f64,
    global_up_cnt: u64,
}

impl Pseudocosts {
    fn new(num_cols: usize) -> Self {
        Self {
            down_sum: vec![0.0; num_cols],
            down_cnt: vec![0; num_cols],
            up_sum: vec![0.0; num_cols],
            up_cnt: vec![0; num_cols],
            global_down_sum: 0.0,
            global_down_cnt: 0,
            global_up_sum: 0.0,
            global_up_cnt: 0,
        }
    }

    fn record(&mut self, col: usize, dir: BranchDir, gain: f64, frac: f64) {
        let unit_gain = (gain.max(0.0) / frac.max(1e-4)).min(1e9);
        match dir {
            BranchDir::Down => {
                self.down_sum[col] += unit_gain;
                self.down_cnt[col] = self.down_cnt[col].saturating_add(1);
                self.global_down_sum += unit_gain;
                self.global_down_cnt += 1;
            }
            BranchDir::Up => {
                self.up_sum[col] += unit_gain;
                self.up_cnt[col] = self.up_cnt[col].saturating_add(1);
                self.global_up_sum += unit_gain;
                self.global_up_cnt += 1;
            }
        }
    }

    fn avg_down(&self, col: usize) -> f64 {
        if self.down_cnt[col] > 0 {
            self.down_sum[col] / f64::from(self.down_cnt[col])
        } else if self.global_down_cnt > 0 {
            self.global_down_sum / (self.global_down_cnt as f64)
        } else {
            1.0
        }
    }

    fn avg_up(&self, col: usize) -> f64 {
        if self.up_cnt[col] > 0 {
            self.up_sum[col] / f64::from(self.up_cnt[col])
        } else if self.global_up_cnt > 0 {
            self.global_up_sum / (self.global_up_cnt as f64)
        } else {
            1.0
        }
    }

    fn is_unreliable(&self, col: usize) -> bool {
        self.down_cnt[col] < STRONG_BRANCH_RELIABLE_CNT
            || self.up_cnt[col] < STRONG_BRANCH_RELIABLE_CNT
    }

    fn product_score(&self, col: usize, frac_down: f64) -> f64 {
        let frac_up = 1.0 - frac_down;
        let d_down = (self.avg_down(col) * frac_down).max(1e-6);
        let d_up = (self.avg_up(col) * frac_up).max(1e-6);
        d_down * d_up
    }
}

/// Optional callback hook invoked after root LP to add valid cutting planes.
pub type CutHook<'a> = &'a mut dyn FnMut(
    &MipProblem,
    &PresolveMap,
    &mut LpProblem,
    &mut Basis,
    &[f64],
    Option<&DebugSolution>,
    &mut u64,
    &mut SubsystemTelemetry,
) -> usize;

/// Runs exact Branch-and-Bound on `reduced` (mapped to `orig_problem` via `map`).
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
#[must_use]
pub fn run_branch_and_bound(
    orig_problem: &MipProblem,
    reduced: &MipProblem,
    map: &PresolveMap,
    initial_conflicts: &[(usize, bool, usize, bool)],
    config: &SearchConfig,
    debug_sol: Option<&DebugSolution>,
    budget: Budget,
    mut trace: Vec<TraceEvent>,
    mut cut_hook: Option<CutHook<'_>>,
) -> SearchOutput {
    let mut cur_reduced = reduced.clone();
    let mut cur_map = map.clone();
    let mut cur_init_conflicts: Vec<(usize, bool, usize, bool)> = initial_conflicts.to_vec();
    let mut metrics = SearchMetrics::start();
    let obj_is_integral = is_objective_integral(orig_problem);
    let mut inc = IncumbentTracker::default();
    let mut root_min_dual = f64::NEG_INFINITY;

    // Root loop supporting true root restarts (re-presolving after heavy reduced-cost fixing).
    let (mut lp, mut lp_solver, root_sol, int_vars, down_locks, up_locks, has_continuous, mut fbbt) = {
        let mut restart_idx = 0u32;
        loop {
            let n = cur_reduced.num_vars();
            let mut lp = LpProblem::from_mip(&cur_reduced, None, None);
            let lean_lp = lp.clone();
            let int_vars: Vec<usize> = (0..n)
                .filter(|&j| {
                    matches!(
                        cur_reduced.vars[j].var_type,
                        VarType::Binary | VarType::Integer
                    )
                })
                .collect();
            let has_continuous = int_vars.len() < n;
            let (down_locks, up_locks) = compute_var_locks(&lp);

            // Pre-LP Feasibility Jump on huge-row models (LP-free, tight budget):
            // finds verified primals even when a 15k–300k-row root LP takes several seconds.
            if config.enable_heuristics
                && config.allow_submip
                && restart_idx == 0
                && inc.min_obj.is_none()
                && lp.num_rows >= 15_000
            {
                let rem = budget.remaining_secs();
                if rem > 0.5 {
                    let cap_s = (rem * 0.06).min(0.25);
                    let best_min_snap = inc.min_obj;
                    run_timed_heuristic(
                        Component::FeasJump,
                        config.toggles.is_enabled(Component::FeasJump),
                        &mut metrics,
                        |iters| {
                            try_feasibility_jump(
                                orig_problem,
                                &cur_reduced,
                                &cur_map,
                                &lean_lp,
                                None,
                                None,
                                FeasJumpConfig {
                                    max_work_ops: 1_500_000,
                                    budget: budget.sub_budget(cap_s),
                                    seed: config.seed.wrapping_add(701),
                                    best_min_obj: best_min_snap,
                                },
                                iters,
                            )
                        },
                        |sol| inc.try_accept(orig_problem, sol, NodeId(0), budget, &mut trace),
                    );
                }
            }

            // Phase 1: Solve root LP relaxation with a persistent lean LP solver.
            let root_t0 = Timer::start();
            let mut lean_solver = DualSimplexSolver::new(&lean_lp, true);
            let root_lp_cfg = LpConfig {
                max_iters: budget.remaining_lp_iters(metrics.lp_iters, 200_000) as u64,
                time_limit_s: budget.lp_time_limit_s(f64::INFINITY),
                seed: config.seed.wrapping_add(u64::from(restart_idx) * 1009),
                ..LpConfig::default()
            };
            let mut root_sol =
                lean_solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &root_lp_cfg);
            metrics.lp_iters += root_sol.iters;
            metrics.root_lp_s += root_t0.elapsed_s();

            match root_sol.status {
                LpStatus::Infeasible => {
                    if restart_idx > 0 && inc.orig_obj.is_some() {
                        return metrics.finish(
                            SolveStatus::Optimal,
                            inc.orig_obj,
                            inc.orig_obj,
                            inc.orig_sol,
                            1,
                            trace,
                        );
                    }
                    return metrics.finish(SolveStatus::Infeasible, None, None, None, 1, trace);
                }
                LpStatus::Unbounded => {
                    if int_vars.is_empty() || inc.orig_sol.is_some() {
                        return metrics.finish(SolveStatus::Unbounded, None, None, None, 1, trace);
                    }
                    let mut feas_orig = orig_problem.clone();
                    feas_orig.obj_offset = 0.0;
                    for v in &mut feas_orig.vars {
                        v.obj = 0.0;
                    }
                    let mut feas_reduced = cur_reduced.clone();
                    feas_reduced.obj_offset = 0.0;
                    for (j, v) in feas_reduced.vars.iter_mut().enumerate() {
                        v.obj = 0.0;
                        v.lb = lp.col_lb[j];
                        v.ub = lp.col_ub[j];
                    }
                    let feas_cfg = SearchConfig {
                        time_limit_s: budget.remaining_secs(),
                        seed: config.seed.wrapping_add(0x5A5A),
                        threads: 1,
                        verbose: false,
                        enable_strong_branching: config.enable_strong_branching,
                        enable_heuristics: true,
                        max_nodes: config.max_nodes,
                        allow_submip: false,
                        toggles: config.toggles.clone(),
                    };
                    let feas_out = run_branch_and_bound(
                        &feas_orig,
                        &feas_reduced,
                        &cur_map,
                        &cur_init_conflicts,
                        &feas_cfg,
                        None,
                        budget,
                        Vec::new(),
                        None,
                    );
                    metrics.lp_iters += feas_out.lp_iters;
                    let total_nodes = 1 + feas_out.nodes;
                    let resolved_status = match feas_out.status {
                        SolveStatus::Infeasible => SolveStatus::Infeasible,
                        SolveStatus::Optimal
                            if feas_out.solution.as_deref().is_some_and(|s| {
                                verify_original_solution(orig_problem, s).is_some()
                            }) =>
                        {
                            SolveStatus::Unbounded
                        }
                        SolveStatus::NodeLimit => SolveStatus::NodeLimit,
                        SolveStatus::IterationLimit => SolveStatus::IterationLimit,
                        _ => SolveStatus::TimeLimit,
                    };
                    return metrics.finish(resolved_status, None, None, None, total_nodes, trace);
                }
                LpStatus::TimeLimit | LpStatus::IterationLimit | LpStatus::NumericalError => {
                    let db = if root_min_dual.is_finite() {
                        Some(lp.to_orig_obj(root_min_dual))
                    } else {
                        root_sol.safe_dual_bound.map(ExactLpDual::value)
                    };
                    let status = if budget.lp_iters_exceeded(metrics.lp_iters)
                        || root_sol.status == LpStatus::IterationLimit
                    {
                        SolveStatus::IterationLimit
                    } else {
                        SolveStatus::TimeLimit
                    };
                    return metrics.finish(status, inc.orig_obj, db, inc.orig_sol, 1, trace);
                }
                LpStatus::Optimal => {}
            }

            // Check if root LP solution is already integer feasible!
            if is_integer_feasible(&root_sol.primal, &int_vars) {
                let mut polished = root_sol.primal.clone();
                polish_reduced_solution(&cur_reduced, &mut polished);
                let orig_vals = cur_map.unmap_solution(&polished);
                let accepted =
                    inc.try_accept(orig_problem, orig_vals, NodeId(0), budget, &mut trace);
                if accepted || (restart_idx > 0 && inc.orig_obj.is_some()) {
                    let obj = inc.orig_obj.unwrap_or(root_sol.obj_value);
                    if restart_idx == 0 {
                        trace.push(TraceEvent::RootBound {
                            dual_bound: obj,
                            elapsed_s: budget.elapsed_secs(),
                        });
                    }
                    return metrics.finish(
                        SolveStatus::Optimal,
                        Some(obj),
                        Some(obj),
                        inc.orig_sol,
                        1,
                        trace,
                    );
                }
            }

            // Pre-cut fast primal pass on the lean root LP (fast on pg5_34, tr12-30, beasleyC3, etc.).
            if config.enable_heuristics {
                let rem_pre = budget.remaining_secs();
                if rem_pre > 0.2 {
                    run_timed_heuristic(
                        Component::Rounding,
                        config.toggles.is_enabled(Component::Rounding),
                        &mut metrics,
                        |iters| {
                            try_rounding_heuristic(
                                orig_problem,
                                &cur_reduced,
                                &cur_map,
                                &lean_lp,
                                &mut lean_solver,
                                &lean_lp.col_lb,
                                &lean_lp.col_ub,
                                &root_sol.primal,
                                &root_sol.basis,
                                &down_locks,
                                &up_locks,
                                has_continuous,
                                budget.sub_budget(0.12),
                                config.seed.wrapping_add(u64::from(restart_idx) * 31),
                                iters,
                            )
                        },
                        |sol| inc.try_accept(orig_problem, sol, NodeId(0), budget, &mut trace),
                    );
                    if inc.min_obj.is_none() {
                        run_timed_heuristic(
                            Component::Diving,
                            config.toggles.is_enabled(Component::Diving),
                            &mut metrics,
                            |iters| {
                                try_diving_heuristic(
                                    orig_problem,
                                    &cur_reduced,
                                    &cur_map,
                                    &lean_lp,
                                    &mut lean_solver,
                                    &lean_lp.col_lb,
                                    &lean_lp.col_ub,
                                    &root_sol.primal,
                                    &root_sol.basis,
                                    &down_locks,
                                    &up_locks,
                                    0,
                                    200,
                                    budget.sub_budget(0.12),
                                    config.seed,
                                    iters,
                                )
                            },
                            |sol| inc.try_accept(orig_problem, sol, NodeId(0), budget, &mut trace),
                        );
                    }
                    if inc.min_obj.is_none() {
                        run_timed_heuristic(
                            Component::Diving,
                            config.toggles.is_enabled(Component::Diving),
                            &mut metrics,
                            |iters| {
                                try_diving_heuristic(
                                    orig_problem,
                                    &cur_reduced,
                                    &cur_map,
                                    &lean_lp,
                                    &mut lean_solver,
                                    &lean_lp.col_lb,
                                    &lean_lp.col_ub,
                                    &root_sol.primal,
                                    &root_sol.basis,
                                    &down_locks,
                                    &up_locks,
                                    4, // single-var up-biased setup diving on lean LP
                                    300,
                                    budget.sub_budget(0.15),
                                    config.seed.wrapping_add(7),
                                    iters,
                                )
                            },
                            |sol| inc.try_accept(orig_problem, sol, NodeId(0), budget, &mut trace),
                        );
                    }
                }
            }

            // Phase 2: Optional root cutting-plane rounds.
            let cuts_t0 = Timer::start();
            let mut lp_solver = if let Some(ref mut hook) = cut_hook {
                let added = hook(
                    &cur_reduced,
                    &cur_map,
                    &mut lp,
                    &mut root_sol.basis,
                    &root_sol.primal,
                    debug_sol,
                    &mut metrics.lp_iters,
                    &mut metrics.telemetry,
                );
                metrics.cuts_applied += added as u64;
                if added > 0 {
                    let mut cut_solver = DualSimplexSolver::new(&lp, true);
                    let cfg = LpConfig {
                        max_iters: budget.remaining_lp_iters(metrics.lp_iters, 100_000) as u64,
                        time_limit_s: budget.lp_time_limit_s(f64::INFINITY),
                        seed: config.seed,
                        ..LpConfig::default()
                    };
                    let after_cuts = cut_solver.solve_with_bounds(
                        &lp.col_lb,
                        &lp.col_ub,
                        Some(&root_sol.basis),
                        &cfg,
                    );
                    metrics.lp_iters += after_cuts.iters;
                    match after_cuts.status {
                        LpStatus::Infeasible => {
                            metrics.cuts_s += cuts_t0.elapsed_s();
                            if restart_idx > 0 && inc.orig_obj.is_some() {
                                return metrics.finish(
                                    SolveStatus::Optimal,
                                    inc.orig_obj,
                                    inc.orig_obj,
                                    inc.orig_sol,
                                    1,
                                    trace,
                                );
                            }
                            return metrics.finish(
                                SolveStatus::Infeasible,
                                None,
                                None,
                                None,
                                1,
                                trace,
                            );
                        }
                        LpStatus::Optimal => {
                            root_sol = after_cuts;
                            if is_integer_feasible(&root_sol.primal, &int_vars) {
                                let mut polished = root_sol.primal.clone();
                                polish_reduced_solution(&cur_reduced, &mut polished);
                                let orig_vals = cur_map.unmap_solution(&polished);
                                let accepted = inc.try_accept(
                                    orig_problem,
                                    orig_vals,
                                    NodeId(0),
                                    budget,
                                    &mut trace,
                                );
                                if accepted || (restart_idx > 0 && inc.orig_obj.is_some()) {
                                    let obj = inc.orig_obj.unwrap_or(root_sol.obj_value);
                                    metrics.cuts_s += cuts_t0.elapsed_s();
                                    if restart_idx == 0 {
                                        trace.push(TraceEvent::RootBound {
                                            dual_bound: obj,
                                            elapsed_s: budget.elapsed_secs(),
                                        });
                                    }
                                    return metrics.finish(
                                        SolveStatus::Optimal,
                                        Some(obj),
                                        Some(obj),
                                        inc.orig_sol,
                                        1,
                                        trace,
                                    );
                                }
                            }
                        }
                        _ => {}
                    }
                    cut_solver
                } else {
                    DualSimplexSolver::new(&lp, true)
                }
            } else {
                DualSimplexSolver::new(&lp, true)
            };
            metrics.cuts_s += cuts_t0.elapsed_s();

            // Update valid root dual lower bound (clamped <= incumbent on restarts after RC fixing!).
            let this_min_dual = round_min_dual(
                root_sol.safe_dual_bound.map_or_else(
                    || to_min_obj(orig_problem.obj_sense, root_sol.obj_value) - 1e-6,
                    |orig_db| orig_db.to_min(orig_problem.obj_sense).value(),
                ),
                obj_is_integral,
            );
            let valid_min_dual = if restart_idx > 0
                && let Some(best_min) = inc.min_obj
            {
                this_min_dual.min(best_min)
            } else {
                this_min_dual
            };
            root_min_dual = root_min_dual.max(valid_min_dual);

            if restart_idx == 0 {
                trace.push(TraceEvent::RootBound {
                    dual_bound: lp.to_orig_obj(root_min_dual),
                    elapsed_s: budget.elapsed_secs(),
                });
            }

            // Phase 3: Root primal heuristics (rounding + LP-repair + LP-guided diving).
            if config.enable_heuristics {
                run_timed_heuristic(
                    Component::Rounding,
                    config.toggles.is_enabled(Component::Rounding),
                    &mut metrics,
                    |iters| {
                        try_rounding_heuristic(
                            orig_problem,
                            &cur_reduced,
                            &cur_map,
                            &lp,
                            &mut lp_solver,
                            &lp.col_lb,
                            &lp.col_ub,
                            &root_sol.primal,
                            &root_sol.basis,
                            &down_locks,
                            &up_locks,
                            has_continuous,
                            budget.sub_budget(0.4),
                            config.seed.wrapping_add(u64::from(restart_idx) * 13),
                            iters,
                        )
                    },
                    |sol| inc.try_accept(orig_problem, sol, NodeId(0), budget, &mut trace),
                );

                // Run up to 4 diving strategies at root within a tight time slice.
                let max_dive_budget = if restart_idx == 0 {
                    (config.time_limit_s * 0.16).clamp(0.05, 0.8)
                } else {
                    (config.time_limit_s * 0.06).clamp(0.03, 0.25)
                };
                let max_modes = if restart_idx == 0 { 4u8 } else { 2u8 };
                for mode in 0..max_modes {
                    let rem_total = budget.remaining_secs();
                    if rem_total <= 0.05 || budget.lp_iters_exceeded(metrics.lp_iters) {
                        break;
                    }
                    if let Some(best_min) = inc.min_obj
                        && gap_closed(best_min, root_min_dual)
                    {
                        break;
                    }
                    let slice_s = (max_dive_budget / f64::from(max_modes)).min(rem_total * 0.5);
                    run_timed_heuristic(
                        Component::Diving,
                        config.toggles.is_enabled(Component::Diving),
                        &mut metrics,
                        |iters| {
                            try_diving_heuristic(
                                orig_problem,
                                &cur_reduced,
                                &cur_map,
                                &lp,
                                &mut lp_solver,
                                &lp.col_lb,
                                &lp.col_ub,
                                &root_sol.primal,
                                &root_sol.basis,
                                &down_locks,
                                &up_locks,
                                mode,
                                160,
                                budget.sub_budget(slice_s),
                                config
                                    .seed
                                    .wrapping_add(u64::from(mode) + u64::from(restart_idx) * 17),
                                iters,
                            )
                        },
                        |sol| inc.try_accept(orig_problem, sol, NodeId(0), budget, &mut trace),
                    );
                }

                // LP-seeded Feasibility Jump (Luteberget & Sartor 2023).
                if config.allow_submip && restart_idx == 0 {
                    let need_fj = inc.min_obj.is_none_or(|best_min| {
                        !gap_closed(best_min, root_min_dual)
                            && (best_min - root_min_dual) > 0.05 * (1.0 + best_min.abs())
                    });
                    let rem_fj = budget.remaining_secs();
                    if need_fj && rem_fj > 0.25 && !budget.lp_iters_exceeded(metrics.lp_iters) {
                        let (cap_s, work_budget) = if inc.min_obj.is_none() {
                            ((rem_fj * 0.10).min(0.35), 2_500_000)
                        } else {
                            ((rem_fj * 0.04).min(0.12), 1_000_000)
                        };
                        let best_min_snap = inc.min_obj;
                        run_timed_heuristic(
                            Component::FeasJump,
                            config.toggles.is_enabled(Component::FeasJump),
                            &mut metrics,
                            |iters| {
                                try_feasibility_jump(
                                    orig_problem,
                                    &cur_reduced,
                                    &cur_map,
                                    &lean_lp,
                                    Some(&root_sol.primal),
                                    Some(&mut lean_solver),
                                    FeasJumpConfig {
                                        max_work_ops: work_budget,
                                        budget: budget.sub_budget(cap_s),
                                        seed: config.seed.wrapping_add(733),
                                        best_min_obj: best_min_snap,
                                    },
                                    iters,
                                )
                            },
                            |sol| inc.try_accept(orig_problem, sol, NodeId(0), budget, &mut trace),
                        );
                    }
                }

                // Objective Feasibility Pump on the lean LP when no incumbent has been found yet!
                if config.allow_submip && restart_idx == 0 && inc.min_obj.is_none() {
                    let rem_fp = budget.remaining_secs();
                    if rem_fp > 0.2 && !budget.lp_iters_exceeded(metrics.lp_iters) {
                        run_timed_heuristic(
                            Component::FeasPump,
                            config.toggles.is_enabled(Component::FeasPump),
                            &mut metrics,
                            |iters| {
                                try_feasibility_pump(
                                    orig_problem,
                                    &cur_reduced,
                                    &cur_map,
                                    &lean_lp,
                                    &mut lean_solver,
                                    &lean_lp.col_lb,
                                    &lean_lp.col_ub,
                                    &root_sol.primal,
                                    &root_sol.basis,
                                    has_continuous,
                                    budget.sub_budget((rem_fp * 0.14).min(0.45)),
                                    config.seed.wrapping_add(313),
                                    iters,
                                )
                            },
                            |sol| inc.try_accept(orig_problem, sol, NodeId(0), budget, &mut trace),
                        );
                    }
                }

                // RENS (Relaxation Enforced Neighborhood Search).
                if config.allow_submip && restart_idx == 0 {
                    let rem_rens = budget.remaining_secs();
                    let need_rens = inc
                        .min_obj
                        .is_none_or(|best_min| !gap_closed(best_min, root_min_dual));
                    if need_rens && rem_rens > 0.25 && !budget.lp_iters_exceeded(metrics.lp_iters) {
                        let rens_cap = if inc.min_obj.is_none() {
                            (rem_rens * 0.14).min(0.45)
                        } else {
                            (rem_rens * 0.08).min(0.25)
                        };
                        run_timed_heuristic(
                            Component::Rens,
                            config.toggles.is_enabled(Component::Rens),
                            &mut metrics,
                            |iters| {
                                try_rens_submip(
                                    orig_problem,
                                    &cur_reduced,
                                    &cur_map,
                                    &lp.col_lb,
                                    &lp.col_ub,
                                    &root_sol.primal,
                                    100,
                                    budget.sub_budget(rens_cap),
                                    config.seed.wrapping_add(503),
                                    &config.toggles,
                                    iters,
                                )
                            },
                            |sol| inc.try_accept(orig_problem, sol, NodeId(0), budget, &mut trace),
                        );
                    }
                }

                // Shift-and-Propagate zero-LP fallback when still missing a first incumbent.
                if config.allow_submip && inc.min_obj.is_none() && restart_idx == 0 {
                    let rem_sp = budget.remaining_secs();
                    if rem_sp > 0.2 && !budget.lp_iters_exceeded(metrics.lp_iters) {
                        run_timed_heuristic(
                            Component::ShiftProp,
                            config.toggles.is_enabled(Component::ShiftProp),
                            &mut metrics,
                            |iters| {
                                try_shift_and_propagate(
                                    orig_problem,
                                    &cur_reduced,
                                    &cur_map,
                                    &lean_lp,
                                    &mut lean_solver,
                                    &lean_lp.col_lb,
                                    &lean_lp.col_ub,
                                    &root_sol.primal,
                                    &root_sol.basis,
                                    budget.sub_budget((rem_sp * 0.08).min(0.20)),
                                    config.seed.wrapping_add(617),
                                    iters,
                                )
                            },
                            |sol| inc.try_accept(orig_problem, sol, NodeId(0), budget, &mut trace),
                        );
                    }
                }

                // Root RINS dive, 1-opt binary polishing, and node-capped Sub-MIP RINS before RC fixing.
                if config.allow_submip
                    && let Some(ref inc_sol) = inc.orig_sol.clone()
                {
                    let rem_total = budget.remaining_secs();
                    if rem_total > 0.1
                        && !budget.lp_iters_exceeded(metrics.lp_iters)
                        && let Some(best_min) = inc.min_obj
                        && !gap_closed(best_min, root_min_dual)
                    {
                        run_timed_heuristic(
                            Component::RinsDive,
                            config.toggles.is_enabled(Component::RinsDive),
                            &mut metrics,
                            |iters| {
                                try_rins_dive(
                                    orig_problem,
                                    &cur_reduced,
                                    &cur_map,
                                    &lp,
                                    &mut lp_solver,
                                    &lp.col_lb,
                                    &lp.col_ub,
                                    &root_sol.primal,
                                    inc_sol,
                                    &root_sol.basis,
                                    &down_locks,
                                    &up_locks,
                                    budget.sub_budget((rem_total * 0.1).min(0.25)),
                                    config.seed.wrapping_add(99 + u64::from(restart_idx) * 29),
                                    iters,
                                )
                            },
                            |sol| inc.try_accept(orig_problem, sol, NodeId(0), budget, &mut trace),
                        );
                    }
                }
                if config.allow_submip
                    && has_continuous
                    && let Some(ref inc_sol) = inc.orig_sol.clone()
                {
                    let rem_total = budget.remaining_secs();
                    if rem_total > 0.15
                        && !budget.lp_iters_exceeded(metrics.lp_iters)
                        && let Some(best_min) = inc.min_obj
                        && !gap_closed(best_min, root_min_dual)
                    {
                        run_timed_heuristic(
                            Component::Polish1Opt,
                            config.toggles.is_enabled(Component::Polish1Opt),
                            &mut metrics,
                            |iters| {
                                polish_binary_incumbent(
                                    orig_problem,
                                    &cur_reduced,
                                    &cur_map,
                                    &lean_lp,
                                    &mut lean_solver,
                                    inc_sol,
                                    budget.sub_budget((rem_total * 0.14).min(0.55)),
                                    config.seed.wrapping_add(177 + u64::from(restart_idx) * 37),
                                    iters,
                                )
                            },
                            |sol| inc.try_accept(orig_problem, sol, NodeId(0), budget, &mut trace),
                        );
                    }
                }
                if config.allow_submip
                    && let Some(ref inc_sol) = inc.orig_sol.clone()
                {
                    let rem_total = budget.remaining_secs();
                    if rem_total > 0.2
                        && !budget.lp_iters_exceeded(metrics.lp_iters)
                        && let Some(best_min) = inc.min_obj
                        && !gap_closed(best_min, root_min_dual)
                    {
                        run_timed_heuristic(
                            Component::RinsSubmip,
                            config.toggles.is_enabled(Component::RinsSubmip),
                            &mut metrics,
                            |iters| {
                                try_rins_submip(
                                    orig_problem,
                                    &cur_reduced,
                                    &cur_map,
                                    &lp.col_lb,
                                    &lp.col_ub,
                                    &root_sol.primal,
                                    inc_sol,
                                    80,
                                    budget.sub_budget((rem_total * 0.10).min(0.30)),
                                    config.seed.wrapping_add(401 + u64::from(restart_idx) * 43),
                                    &config.toggles,
                                    iters,
                                )
                            },
                            |sol| inc.try_accept(orig_problem, sol, NodeId(0), budget, &mut trace),
                        );
                    }
                }
            }

            // Check if root heuristics already proved optimality!
            if let Some(best_min) = inc.min_obj
                && gap_closed(best_min, root_min_dual)
            {
                return metrics.finish(
                    SolveStatus::Optimal,
                    inc.orig_obj,
                    inc.orig_obj,
                    inc.orig_sol,
                    1,
                    trace,
                );
            }

            // Phase 3b: Iterative root reduced-cost fixing + FBBT + re-cut loop.
            let mut fbbt = FbbtWork::new(lp.num_rows);
            let mut total_rc_fixed = 0usize;
            for rc_pass in 0..5u32 {
                let Some(best_min) = inc.min_obj else {
                    break;
                };
                if gap_closed(best_min, root_min_dual) {
                    break;
                }
                let rem_total = budget.remaining_secs();
                if rem_total <= 0.25 || budget.lp_iters_exceeded(metrics.lp_iters) {
                    break;
                }

                if root_sol.status != LpStatus::Optimal {
                    break;
                }
                let Some(exact_root_dual) = root_sol.safe_dual_bound else {
                    break;
                };

                let fixed = apply_root_reduced_cost_fixing(
                    &cur_reduced,
                    &cur_map,
                    &mut lp,
                    &root_sol.reduced_costs,
                    &root_sol.basis,
                    exact_root_dual,
                    orig_problem.obj_sense,
                    best_min,
                    debug_sol,
                );
                if fixed == 0 {
                    break;
                }
                total_rc_fixed += fixed;

                // Propagate tightened root bounds via FBBT.
                let mut prop_lb = lp.col_lb.clone();
                let mut prop_ub = lp.col_ub.clone();
                if !fbbt.propagate_all(&cur_reduced, &lp, &mut prop_lb, &mut prop_ub) {
                    return metrics.finish(
                        SolveStatus::Optimal,
                        inc.orig_obj,
                        inc.orig_obj,
                        inc.orig_sol,
                        1,
                        trace,
                    );
                }
                lp.col_lb = prop_lb;
                lp.col_ub = prop_ub;

                // Re-solve root LP after reduced-cost fixing.
                let lp_cfg = LpConfig {
                    max_iters: budget.remaining_lp_iters(metrics.lp_iters, 20_000) as u64,
                    time_limit_s: budget.lp_time_limit_s((rem_total * 0.2).min(0.4)),
                    seed: config.seed.wrapping_add(u64::from(rc_pass) + 10),
                    ..LpConfig::default()
                };
                let next_sol = lp_solver.solve_with_bounds(
                    &lp.col_lb,
                    &lp.col_ub,
                    Some(&root_sol.basis),
                    &lp_cfg,
                );
                metrics.lp_iters += next_sol.iters;
                match next_sol.status {
                    LpStatus::Infeasible => {
                        return metrics.finish(
                            SolveStatus::Optimal,
                            inc.orig_obj,
                            inc.orig_obj,
                            inc.orig_sol,
                            1,
                            trace,
                        );
                    }
                    LpStatus::Optimal => {
                        root_sol = next_sol;
                        if is_integer_feasible(&root_sol.primal, &int_vars) {
                            let mut polished = root_sol.primal.clone();
                            polish_reduced_solution(&cur_reduced, &mut polished);
                            let orig_vals = cur_map.unmap_solution(&polished);
                            inc.try_accept(orig_problem, orig_vals, NodeId(0), budget, &mut trace);
                        }
                        if let Some(db) = root_sol.safe_dual_bound {
                            let clamped = round_min_dual(
                                db.to_min(orig_problem.obj_sense).value(),
                                obj_is_integral,
                            )
                            .min(best_min);
                            root_min_dual = root_min_dual.max(clamped);
                        }
                    }
                    _ => break,
                }

                // If we already fixed >= 15% of vars and have restart budget, jump straight to a clean re-presolve restart!
                if restart_idx < MAX_ROOT_RESTARTS
                    && total_rc_fixed >= 16
                    && total_rc_fixed * 10 >= cur_reduced.num_vars()
                {
                    break;
                }

                // Otherwise, if fixing reduced enough variables, run another quick cut pass + RINS polish!
                if fixed >= 8 {
                    if let Some(ref mut hook) = cut_hook {
                        let c_t0 = Timer::start();
                        let added = hook(
                            &cur_reduced,
                            &cur_map,
                            &mut lp,
                            &mut root_sol.basis,
                            &root_sol.primal,
                            debug_sol,
                            &mut metrics.lp_iters,
                            &mut metrics.telemetry,
                        );
                        metrics.cuts_s += c_t0.elapsed_s();
                        metrics.cuts_applied += added as u64;
                        if added > 0 {
                            lp_solver = DualSimplexSolver::new(&lp, true);
                            fbbt.resize(lp.num_rows);
                            let rem2 = budget.remaining_secs();
                            let cfg2 = LpConfig {
                                max_iters: budget.remaining_lp_iters(metrics.lp_iters, 20_000)
                                    as u64,
                                time_limit_s: budget.lp_time_limit_s((rem2 * 0.2).min(0.4)),
                                seed: config.seed.wrapping_add(u64::from(rc_pass) + 50),
                                ..LpConfig::default()
                            };
                            let after_c = lp_solver.solve_with_bounds(
                                &lp.col_lb,
                                &lp.col_ub,
                                Some(&root_sol.basis),
                                &cfg2,
                            );
                            metrics.lp_iters += after_c.iters;
                            if after_c.status == LpStatus::Infeasible {
                                return metrics.finish(
                                    SolveStatus::Optimal,
                                    inc.orig_obj,
                                    inc.orig_obj,
                                    inc.orig_sol,
                                    1,
                                    trace,
                                );
                            }
                            if after_c.status == LpStatus::Optimal {
                                root_sol = after_c;
                                if let Some(db) = root_sol.safe_dual_bound {
                                    let clamped = round_min_dual(
                                        db.to_min(orig_problem.obj_sense).value(),
                                        obj_is_integral,
                                    )
                                    .min(best_min);
                                    root_min_dual = root_min_dual.max(clamped);
                                }
                            }
                        }
                    }
                    if config.enable_heuristics
                        && let Some(ref inc_sol) = inc.orig_sol.clone()
                    {
                        let rem3 = budget.remaining_secs();
                        if rem3 > 0.15 && !budget.lp_iters_exceeded(metrics.lp_iters) {
                            run_timed_heuristic(
                                Component::RinsDive,
                                config.toggles.is_enabled(Component::RinsDive),
                                &mut metrics,
                                |iters| {
                                    try_rins_dive(
                                        orig_problem,
                                        &cur_reduced,
                                        &cur_map,
                                        &lp,
                                        &mut lp_solver,
                                        &lp.col_lb,
                                        &lp.col_ub,
                                        &root_sol.primal,
                                        inc_sol,
                                        &root_sol.basis,
                                        &down_locks,
                                        &up_locks,
                                        budget.sub_budget((rem3 * 0.08).min(0.2)),
                                        config.seed.wrapping_add(u64::from(rc_pass) + 200),
                                        iters,
                                    )
                                },
                                |sol| {
                                    inc.try_accept(orig_problem, sol, NodeId(0), budget, &mut trace)
                                },
                            );
                        }
                    }
                }

                if let Some(best_min) = inc.min_obj
                    && gap_closed(best_min, root_min_dual)
                {
                    return metrics.finish(
                        SolveStatus::Optimal,
                        inc.orig_obj,
                        inc.orig_obj,
                        inc.orig_sol,
                        1,
                        trace,
                    );
                }
            }

            // True Root Restart: re-run full presolve on the tightened MIP when RC fixing fixed >= 10%!
            let rem_restart = budget.remaining_secs();
            if config.allow_submip
                && restart_idx < MAX_ROOT_RESTARTS
                && total_rc_fixed >= 16
                && total_rc_fixed * 10 >= cur_reduced.num_vars()
                && rem_restart > 0.25
                && !budget.lp_iters_exceeded(metrics.lp_iters)
                && let Some(best_min) = inc.min_obj
                && !gap_closed(best_min, root_min_dual)
            {
                let mut tightened = cur_reduced.clone();
                for j in 0..tightened.num_vars() {
                    tightened.vars[j].lb = lp.col_lb[j];
                    tightened.vars[j].ub = lp.col_ub[j];
                }
                let sub_dbg = debug_sol.map(|d| d.project(&cur_map.reduced_to_orig));
                let re_pre = presolve_mip_with_options(
                    &tightened,
                    sub_dbg.as_ref(),
                    budget,
                    &config.toggles,
                );
                match re_pre.status {
                    PresolveStatus::Infeasible => {
                        return metrics.finish(
                            SolveStatus::Optimal,
                            inc.orig_obj,
                            inc.orig_obj,
                            inc.orig_sol,
                            1,
                            trace,
                        );
                    }
                    PresolveStatus::Solved => {
                        if let Some(sub_sol) = re_pre.fixed_solution {
                            let orig_vals = cur_map.unmap_solution(&sub_sol);
                            inc.try_accept(orig_problem, orig_vals, NodeId(0), budget, &mut trace);
                        }
                        return metrics.finish(
                            SolveStatus::Optimal,
                            inc.orig_obj,
                            inc.orig_obj,
                            inc.orig_sol,
                            1,
                            trace,
                        );
                    }
                    PresolveStatus::Reduced => {
                        if re_pre.reduced.num_vars() < cur_reduced.num_vars() {
                            cur_map = cur_map.compose(&re_pre.map);
                            cur_reduced = re_pre.reduced;
                            cur_init_conflicts = re_pre.binary_conflicts;
                            restart_idx += 1;
                            continue;
                        }
                    }
                }
            }

            break (
                lp,
                lp_solver,
                root_sol,
                int_vars,
                down_locks,
                up_locks,
                has_continuous,
                fbbt,
            );
        }
    };

    let n = cur_reduced.num_vars();
    let reduced = &cur_reduced;
    let map = &cur_map;

    // Save root bounds for fast node bound reconstruction (mutable so global unit conflicts can tighten them).
    let mut root_lb = lp.col_lb.clone();
    let mut root_ub = lp.col_ub.clone();
    let mut node_lb = root_lb.clone();
    let mut node_ub = root_ub.clone();
    let mut conflict_lb = root_lb.clone();
    let mut conflict_ub = root_ub.clone();
    let mut farkas_dense = vec![0.0_f64; n];
    let mut farkas_mark = vec![0u32; n];
    let mut farkas_idx: Vec<usize> = Vec::new();
    let mut farkas_stamp = 1u32;
    let mut conflicts = ConflictPool::new(n);
    for &(c0, v0, c1, v1) in &cur_init_conflicts {
        if c0 < n && c1 < n && c0 != c1 {
            conflicts.add_clause(vec![(c0 as u32, v0), (c1 as u32, v1)]);
        }
    }
    let mut pseudocosts = Pseudocosts::new(n);
    let mut sb_lp_iters = 0u64;
    let mut global_unit_fixings = 0usize;
    let mut last_global_prop_fixings = 0usize;

    // Initialize B&B tree with root children.
    let mut open_nodes: BinaryHeap<SearchNode> = BinaryHeap::new();
    let mut next_node_id = 1u64;
    let mut nodes_processed = 1u64;

    let root_basis = Arc::new(root_sol.basis);
    let root_min_obj = to_min_obj(orig_problem.obj_sense, root_sol.obj_value);

    // Pick initial branching variable at root.
    let mut sb_lb = root_lb.clone();
    let mut sb_ub = root_ub.clone();
    let branch_result = select_branching_var(
        reduced,
        &mut lp_solver,
        &root_lb,
        &root_ub,
        &mut sb_lb,
        &mut sb_ub,
        &root_sol.primal,
        &root_basis,
        &int_vars,
        &mut pseudocosts,
        &conflicts,
        root_min_obj,
        inc.min_obj,
        config.enable_strong_branching,
        0,
        config.seed,
        config.threads.max(1),
        budget,
        &mut metrics.lp_iters,
        &mut sb_lp_iters,
    );

    match branch_result {
        BranchChoice::Branch(bvar) => {
            push_children(
                bvar,
                root_sol.primal[bvar],
                0,
                root_min_dual,
                root_min_obj,
                &[],
                &root_basis,
                &mut next_node_id,
                &mut open_nodes,
            );
        }
        BranchChoice::DomainFixed {
            var,
            is_lower,
            bound,
        } => {
            let bc = vec![BoundChange {
                col: var as u32,
                is_lower,
                bound,
                from_rc_fix: false,
            }];
            open_nodes.push(SearchNode {
                id: NodeId(next_node_id),
                depth: 1,
                dual_bound: root_min_dual,
                bound_changes: bc,
                basis: Some(Arc::clone(&root_basis)),
                branched_var: None,
                branch_dir: BranchDir::Down,
                parent_lp_obj: root_min_obj,
                parent_frac: 0.5,
            });
            next_node_id += 1;
        }
        BranchChoice::Infeasible => {
            let (status, db) = if let Some(p) = inc.orig_obj {
                (SolveStatus::Optimal, Some(p))
            } else {
                (SolveStatus::Infeasible, None)
            };
            return metrics.finish(
                status,
                inc.orig_obj,
                db,
                inc.orig_sol,
                nodes_processed,
                trace,
            );
        }
        BranchChoice::AllIntegral => {}
    }

    // Main Branch-and-Bound loop with hybrid bounded plunging + best-first selection
    // (and deterministic batch-parallel node processing when `config.threads > 1`).
    let effective_node_limit = match (budget.node_limit(), config.max_nodes) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    let num_workers = config.threads.max(1);
    let mut par_workers: Vec<ParallelWorker> = if num_workers > 1 {
        (0..num_workers)
            .map(|_| ParallelWorker {
                lp_solver: lp_solver.clone(),
                fbbt: FbbtWork::new(lp.num_rows),
                node_lb: root_lb.clone(),
                node_ub: root_ub.clone(),
            })
            .collect()
    } else {
        Vec::new()
    };

    let mut active_plunge: Option<SearchNode> = None;
    let mut plunge_steps = 0u32;
    let mut incomplete = false;
    let mut stop_reason = SolveStatus::TimeLimit;
    let mut last_log_nodes = 0u64;
    let mut next_par_rins_nodes = 256u64;

    loop {
        // Deterministic Batch-Parallel B&B step once initial reliability pseudocosts are warmed up
        // (nodes 1..31 use Parallel Strong Branching on shallow nodes first!).
        if num_workers > 1
            && nodes_processed >= 32
            && open_nodes.len() + usize::from(active_plunge.is_some()) >= 2
        {
            if budget.is_time_exceeded() {
                incomplete = true;
                stop_reason = SolveStatus::TimeLimit;
                break;
            }
            if effective_node_limit.is_some_and(|cap| nodes_processed >= cap) {
                incomplete = true;
                stop_reason = SolveStatus::NodeLimit;
                break;
            }
            if budget.lp_iters_exceeded(metrics.lp_iters) {
                incomplete = true;
                stop_reason = SolveStatus::IterationLimit;
                break;
            }

            // Pop a deterministic batch (chunk 4 nodes per worker to amortize thread sync).
            let max_rem_nodes = effective_node_limit.map_or(usize::MAX, |cap| {
                cap.saturating_sub(nodes_processed) as usize
            });
            let target_batch = (num_workers * 4).min(max_rem_nodes);
            let mut batch: Vec<SearchNode> = Vec::with_capacity(target_batch);
            if let Some(p_node) = active_plunge.take() {
                plunge_steps = 0;
                if inc
                    .min_obj
                    .is_none_or(|best_min| !gap_closed(best_min, p_node.dual_bound))
                {
                    batch.push(p_node);
                }
            }
            while batch.len() < target_batch {
                let Some(top) = open_nodes.pop() else {
                    break;
                };
                if let Some(best_min) = inc.min_obj
                    && gap_closed(best_min, top.dual_bound)
                {
                    // Best-first heap: all remaining nodes have dual_bound >= top.dual_bound.
                    open_nodes.clear();
                    break;
                }
                batch.push(top);
            }

            if batch.is_empty() {
                break;
            }
            if batch.len() == 1 {
                active_plunge = batch.pop();
            } else {
                let lp_cfg = LpConfig {
                    max_iters: budget.remaining_lp_iters(metrics.lp_iters, 25_000) as u64,
                    time_limit_s: budget.lp_time_limit_s(f64::INFINITY),
                    seed: config.seed,
                    dual_obj_cutoff: inc.min_obj.map(|b| {
                        if obj_is_integral {
                            b - 0.999
                        } else {
                            b - ABS_GAP_TOL * 0.5
                        }
                    }),
                    ..LpConfig::default()
                };
                let inc_min_snap = inc.min_obj;
                let active_w = num_workers.min(batch.len());
                let mut buckets: Vec<Vec<(usize, SearchNode)>> =
                    (0..active_w).map(|_| Vec::new()).collect();
                for (b_idx, b_node) in batch.into_iter().enumerate() {
                    buckets[b_idx % active_w].push((b_idx, b_node));
                }

                // Snapshot read-only refs for parallel worker execution.
                let root_lb_ref = &root_lb;
                let root_ub_ref = &root_ub;
                let conflicts_ref = &conflicts;
                let lp_ref = &lp;
                let int_vars_ref = &int_vars;

                let mut outcomes: Vec<BatchNodeOutcome> = Vec::new();
                std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(active_w);
                    for (worker, jobs) in par_workers.iter_mut().take(active_w).zip(buckets) {
                        let cfg_clone = lp_cfg.clone();
                        handles.push(s.spawn(move || {
                            let mut local_out = Vec::with_capacity(jobs.len());
                            for (b_idx, node) in jobs {
                                local_out.push(eval_node_on_worker(
                                    b_idx,
                                    node,
                                    worker,
                                    reduced,
                                    map,
                                    lp_ref,
                                    root_lb_ref,
                                    root_ub_ref,
                                    conflicts_ref,
                                    int_vars_ref,
                                    orig_problem.obj_sense,
                                    obj_is_integral,
                                    inc_min_snap,
                                    &cfg_clone,
                                ));
                            }
                            local_out
                        }));
                    }
                    for h in handles {
                        if let Ok(mut chunk) = h.join() {
                            outcomes.append(&mut chunk);
                        }
                    }
                });

                // Merge worker results in exact deterministic `batch_idx` order!
                outcomes.sort_by_key(|o| o.batch_idx);
                let mut global_infeas_triggered = false;

                for outcome in outcomes {
                    if incomplete || global_infeas_triggered {
                        open_nodes.push(outcome.node);
                        continue;
                    }
                    nodes_processed += 1;
                    match outcome.result {
                        WorkerNodeResult::FbbtInfeasible => {
                            if outcome.node.depth <= 16 && conflicts.len() < MAX_CONFLICT_CLAUSES {
                                learn_conflict_from_node(
                                    reduced,
                                    map,
                                    &lp,
                                    &mut root_lb,
                                    &mut root_ub,
                                    &mut conflict_lb,
                                    &mut conflict_ub,
                                    &outcome.node.bound_changes,
                                    true,
                                    &mut fbbt,
                                    &mut conflicts,
                                    debug_sol,
                                );
                            }
                        }
                        WorkerNodeResult::LpInfeasible {
                            iters,
                            farkas_ray,
                            node_lb: w_lb,
                            node_ub: w_ub,
                        } => {
                            metrics.lp_iters += iters;
                            let mut learned_via_farkas = false;
                            if let Some(ref ray) = farkas_ray {
                                match learn_farkas_conflict(
                                    reduced,
                                    map,
                                    &lp,
                                    ray,
                                    &mut root_lb,
                                    &mut root_ub,
                                    &w_lb,
                                    &w_ub,
                                    &mut farkas_dense,
                                    &mut farkas_mark,
                                    &mut farkas_idx,
                                    &mut farkas_stamp,
                                    &mut conflicts,
                                    debug_sol,
                                ) {
                                    FarkasLearnResult::GlobalInfeasible => {
                                        global_infeas_triggered = true;
                                        continue;
                                    }
                                    FarkasLearnResult::UnitFixed => {
                                        learned_via_farkas = true;
                                        global_unit_fixings += 1;
                                    }
                                    FarkasLearnResult::ClauseAdded => {
                                        learned_via_farkas = true;
                                    }
                                    FarkasLearnResult::NoClause => {}
                                }
                            }
                            if !learned_via_farkas
                                && outcome.node.depth <= 12
                                && conflicts.len() < MAX_CONFLICT_CLAUSES
                            {
                                learn_conflict_from_node(
                                    reduced,
                                    map,
                                    &lp,
                                    &mut root_lb,
                                    &mut root_ub,
                                    &mut conflict_lb,
                                    &mut conflict_ub,
                                    &outcome.node.bound_changes,
                                    false,
                                    &mut fbbt,
                                    &mut conflicts,
                                    debug_sol,
                                );
                            }
                            if global_unit_fixings >= last_global_prop_fixings + 4 {
                                last_global_prop_fixings = global_unit_fixings;
                                if !fbbt.propagate_all(reduced, &lp, &mut root_lb, &mut root_ub) {
                                    global_infeas_triggered = true;
                                }
                            }
                        }
                        WorkerNodeResult::Incomplete { iters } => {
                            metrics.lp_iters += iters;
                            open_nodes.push(outcome.node);
                            incomplete = true;
                        }
                        WorkerNodeResult::Optimal {
                            iters,
                            node_lp_min_obj,
                            node_safe_min_dual,
                            primal,
                            basis,
                            extra_changes,
                            rc_infeasible,
                            int_orig_sol,
                        } => {
                            metrics.lp_iters += iters;
                            if let Some(bvar) = outcome.node.branched_var {
                                let gain = (node_lp_min_obj - outcome.node.parent_lp_obj).max(0.0);
                                pseudocosts.record(
                                    bvar,
                                    outcome.node.branch_dir,
                                    gain,
                                    outcome.node.parent_frac,
                                );
                            }
                            if let Some(orig_vals) = int_orig_sol {
                                let accepted = inc.try_accept(
                                    orig_problem,
                                    orig_vals.clone(),
                                    outcome.node.id,
                                    budget,
                                    &mut trace,
                                );
                                if accepted
                                    || verify_original_solution(orig_problem, &orig_vals).is_some()
                                {
                                    continue;
                                }
                            }
                            if rc_infeasible {
                                continue;
                            }
                            if let Some(best_min) = inc.min_obj
                                && gap_closed(best_min, node_safe_min_dual)
                            {
                                continue;
                            }
                            // Fast deterministic hybrid pseudocost + VSIDS branching.
                            let choice = select_branching_var(
                                reduced,
                                &mut lp_solver,
                                &root_lb,
                                &root_ub,
                                &mut sb_lb,
                                &mut sb_ub,
                                &primal,
                                &basis,
                                &int_vars,
                                &mut pseudocosts,
                                &conflicts,
                                node_lp_min_obj,
                                inc.min_obj,
                                false,
                                outcome.node.depth,
                                config.seed,
                                1,
                                budget,
                                &mut metrics.lp_iters,
                                &mut sb_lp_iters,
                            );
                            if let BranchChoice::Branch(bvar) = choice {
                                push_children(
                                    bvar,
                                    primal[bvar],
                                    outcome.node.depth,
                                    node_safe_min_dual,
                                    node_lp_min_obj,
                                    &extra_changes,
                                    &Arc::new(basis),
                                    &mut next_node_id,
                                    &mut open_nodes,
                                );
                            }
                        }
                    }
                }

                if global_infeas_triggered {
                    open_nodes.clear();
                    active_plunge = None;
                    break;
                }
                if incomplete {
                    if budget.lp_iters_exceeded(metrics.lp_iters) {
                        stop_reason = SolveStatus::IterationLimit;
                    }
                    break;
                }
                // Periodic geometric-schedule RINS Sub-MIP polish in parallel B&B mode.
                if config.enable_heuristics
                    && config.allow_submip
                    && nodes_processed >= next_par_rins_nodes
                    && let Some(ref inc_sol) = inc.orig_sol.clone()
                {
                    next_par_rins_nodes = next_par_rins_nodes.saturating_mul(2);
                    let rem_r = budget.remaining_secs();
                    if rem_r > 0.35
                        && !budget.lp_iters_exceeded(metrics.lp_iters)
                        && config.toggles.is_enabled(Component::RinsSubmip)
                        && let Some(top) = open_nodes.peek()
                        && let Some(best_min) = inc.min_obj
                        && !gap_closed(best_min, top.dual_bound)
                    {
                        let top_id = top.id;
                        let mut r_lb = root_lb.clone();
                        let mut r_ub = root_ub.clone();
                        for bc in &top.bound_changes {
                            let c = bc.col as usize;
                            if bc.is_lower {
                                r_lb[c] = r_lb[c].max(bc.bound);
                            } else {
                                r_ub[c] = r_ub[c].min(bc.bound);
                            }
                        }
                        let r_cfg = LpConfig {
                            max_iters: budget.remaining_lp_iters(metrics.lp_iters, 5_000) as u64,
                            time_limit_s: budget.lp_time_limit_s(0.15),
                            seed: config.seed.wrapping_add(nodes_processed),
                            ..LpConfig::default()
                        };
                        let r_sol =
                            lp_solver.solve_with_bounds(&r_lb, &r_ub, top.basis.as_deref(), &r_cfg);
                        metrics.lp_iters += r_sol.iters;
                        if r_sol.status == LpStatus::Optimal {
                            run_timed_heuristic(
                                Component::RinsSubmip,
                                true,
                                &mut metrics,
                                |iters| {
                                    try_rins_submip(
                                        orig_problem,
                                        reduced,
                                        map,
                                        &r_lb,
                                        &r_ub,
                                        &r_sol.primal,
                                        inc_sol,
                                        60,
                                        budget.sub_budget((rem_r * 0.08).min(0.25)),
                                        config.seed.wrapping_add(nodes_processed + 777),
                                        &config.toggles,
                                        iters,
                                    )
                                },
                                |sol| inc.try_accept(orig_problem, sol, top_id, budget, &mut trace),
                            );
                        }
                    }
                }
                if config.verbose && nodes_processed >= last_log_nodes + 500 {
                    last_log_nodes = (nodes_processed / 500) * 500;
                    let cur_dual = open_nodes.peek().map_or(root_min_dual, |n2| n2.dual_bound);
                    println!(
                        "nodes={} open={} dual={:.6} primal={:?} iters={} t={:.2}s",
                        nodes_processed,
                        open_nodes.len(),
                        lp.to_orig_obj(cur_dual),
                        inc.orig_obj,
                        metrics.lp_iters,
                        budget.elapsed_secs(),
                    );
                }
                continue;
            }
        }

        // Select next node: either continue plunging or pop best-bound node.
        let node = if let Some(p_node) = active_plunge.take() {
            p_node
        } else if let Some(top) = open_nodes.pop() {
            plunge_steps = 0;
            top
        } else {
            break;
        };

        // Check global optimality / cutoff before solving this node.
        if let Some(best_min) = inc.min_obj
            && gap_closed(best_min, node.dual_bound)
        {
            // Node pruned by bound; if we popped from best-first heap and no plunge active,
            // every remaining heap node also has dual_bound >= node.dual_bound -> done!
            if plunge_steps == 0
                && open_nodes
                    .peek()
                    .is_none_or(|n2| gap_closed(best_min, n2.dual_bound))
            {
                open_nodes.clear();
                break;
            }
            plunge_steps = 0;
            continue;
        }

        // Check time limit, node limit, and LP iteration limit.
        if budget.is_time_exceeded() {
            open_nodes.push(node);
            incomplete = true;
            stop_reason = SolveStatus::TimeLimit;
            break;
        }
        if effective_node_limit.is_some_and(|cap| nodes_processed >= cap) {
            open_nodes.push(node);
            incomplete = true;
            stop_reason = SolveStatus::NodeLimit;
            break;
        }
        if budget.lp_iters_exceeded(metrics.lp_iters) {
            open_nodes.push(node);
            incomplete = true;
            stop_reason = SolveStatus::IterationLimit;
            break;
        }

        nodes_processed += 1;

        if config.verbose && nodes_processed - last_log_nodes >= 500 {
            last_log_nodes = nodes_processed;
            let cur_min_db = open_nodes
                .peek()
                .map_or(node.dual_bound, |t| t.dual_bound.min(node.dual_bound));
            eprintln!(
                "nodes={} open={} dual={:.6} primal={:?} iters={} t={:.2}s",
                nodes_processed,
                open_nodes.len(),
                lp.to_orig_obj(cur_min_db),
                inc.orig_obj,
                metrics.lp_iters,
                budget.elapsed_secs()
            );
        }

        // Reconstruct node bounds from root bounds + path deltas.
        node_lb.copy_from_slice(&root_lb);
        node_ub.copy_from_slice(&root_ub);
        let mut domain_ok = true;
        for bc in &node.bound_changes {
            let c = bc.col as usize;
            if bc.is_lower {
                node_lb[c] = node_lb[c].max(bc.bound);
            } else {
                node_ub[c] = node_ub[c].min(bc.bound);
            }
            if node_lb[c] > node_ub[c] + BOUND_TOL {
                domain_ok = false;
                break;
            }
        }
        if !domain_ok {
            plunge_steps = 0;
            continue;
        }

        // Fast event-driven dirty-queue FBBT + conflict unit propagation seeded by node changes.
        if !fbbt.propagate_from_changes(
            reduced,
            &lp,
            &mut node_lb,
            &mut node_ub,
            &node.bound_changes,
            &conflicts,
        ) {
            // Learn a minimized conflict clause from this FBBT-infeasible node!
            if node.depth <= 20 && conflicts.len() < MAX_CONFLICT_CLAUSES {
                learn_conflict_from_node(
                    reduced,
                    map,
                    &lp,
                    &mut root_lb,
                    &mut root_ub,
                    &mut conflict_lb,
                    &mut conflict_ub,
                    &node.bound_changes,
                    true,
                    &mut fbbt,
                    &mut conflicts,
                    debug_sol,
                );
            }
            plunge_steps = 0;
            continue;
        }

        // Solve node LP via persistent DualSimplexSolver (zero matrix/scaling rebuilds).
        let lp_cfg = LpConfig {
            max_iters: budget.remaining_lp_iters(metrics.lp_iters, 25_000) as u64,
            time_limit_s: budget.lp_time_limit_s(f64::INFINITY),
            seed: config.seed,
            dual_obj_cutoff: inc.min_obj.map(|b| {
                if obj_is_integral {
                    b - 0.999
                } else {
                    b - ABS_GAP_TOL * 0.5
                }
            }),
            ..LpConfig::default()
        };

        let mut lp_sol =
            lp_solver.solve_with_bounds(&node_lb, &node_ub, node.basis.as_deref(), &lp_cfg);
        metrics.lp_iters += lp_sol.iters;

        // Retry from scratch if warm-start hit numerical trouble.
        if lp_sol.status == LpStatus::NumericalError {
            let retry_cfg = LpConfig {
                use_scaling: true,
                ..lp_cfg
            };
            lp_sol = lp_solver.solve_with_bounds(&node_lb, &node_ub, None, &retry_cfg);
            metrics.lp_iters += lp_sol.iters;
        }

        match lp_sol.status {
            LpStatus::Infeasible => {
                // Fathomed by infeasibility! First run Farkas Dual-Ray CDCL conflict analysis
                // (works at any B&B depth and minimizes clauses algebraically), with path fallback.
                let mut learned_via_farkas = false;
                if let Some(ref ray) = lp_sol.farkas_ray {
                    match learn_farkas_conflict(
                        reduced,
                        map,
                        &lp,
                        ray,
                        &mut root_lb,
                        &mut root_ub,
                        &node_lb,
                        &node_ub,
                        &mut farkas_dense,
                        &mut farkas_mark,
                        &mut farkas_idx,
                        &mut farkas_stamp,
                        &mut conflicts,
                        debug_sol,
                    ) {
                        FarkasLearnResult::GlobalInfeasible => {
                            open_nodes.clear();
                            active_plunge = None;
                            break;
                        }
                        FarkasLearnResult::UnitFixed => {
                            learned_via_farkas = true;
                            global_unit_fixings += 1;
                        }
                        FarkasLearnResult::ClauseAdded => {
                            learned_via_farkas = true;
                        }
                        FarkasLearnResult::NoClause => {}
                    }
                }
                if !learned_via_farkas && node.depth <= 12 && conflicts.len() < MAX_CONFLICT_CLAUSES
                {
                    learn_conflict_from_node(
                        reduced,
                        map,
                        &lp,
                        &mut root_lb,
                        &mut root_ub,
                        &mut conflict_lb,
                        &mut conflict_ub,
                        &node.bound_changes,
                        false,
                        &mut fbbt,
                        &mut conflicts,
                        debug_sol,
                    );
                }
                if global_unit_fixings >= last_global_prop_fixings + 4 {
                    last_global_prop_fixings = global_unit_fixings;
                    if !fbbt.propagate_all(reduced, &lp, &mut root_lb, &mut root_ub) {
                        open_nodes.clear();
                        active_plunge = None;
                        break;
                    }
                }
                plunge_steps = 0;
                continue;
            }
            LpStatus::TimeLimit
            | LpStatus::IterationLimit
            | LpStatus::NumericalError
            | LpStatus::Unbounded => {
                // Never fathom on incomplete LP solve: re-queue node and exit safely.
                open_nodes.push(node);
                incomplete = true;
                stop_reason = if budget.lp_iters_exceeded(metrics.lp_iters)
                    || lp_sol.status == LpStatus::IterationLimit
                {
                    SolveStatus::IterationLimit
                } else {
                    SolveStatus::TimeLimit
                };
                break;
            }
            LpStatus::Optimal => {}
        }

        let node_lp_min_obj = to_min_obj(orig_problem.obj_sense, lp_sol.obj_value);
        let node_safe_min_dual = round_min_dual(
            lp_sol
                .safe_dual_bound
                .map_or(node.dual_bound, |orig_db| {
                    orig_db.to_min(orig_problem.obj_sense).value()
                })
                .max(node.dual_bound),
            obj_is_integral,
        );

        // Update pseudocosts from parent -> child dual bound gain.
        if let Some(bvar) = node.branched_var {
            let gain = (node_lp_min_obj - node.parent_lp_obj).max(0.0);
            pseudocosts.record(bvar, node.branch_dir, gain, node.parent_frac);
        }

        // Bound pruning using verified safe dual bound.
        if let Some(best_min) = inc.min_obj
            && gap_closed(best_min, node_safe_min_dual)
        {
            plunge_steps = 0;
            continue;
        }

        // Check integer feasibility of LP solution.
        if is_integer_feasible(&lp_sol.primal, &int_vars) {
            let mut polished = lp_sol.primal.clone();
            polish_reduced_solution(reduced, &mut polished);
            let orig_vals = map.unmap_solution(&polished);
            if inc.try_accept(orig_problem, orig_vals, node.id, budget, &mut trace) {
                if global_unit_fixings >= last_global_prop_fixings + 4 {
                    last_global_prop_fixings = global_unit_fixings;
                    if !fbbt.propagate_all(reduced, &lp, &mut root_lb, &mut root_ub) {
                        open_nodes.clear();
                        active_plunge = None;
                        break;
                    }
                }
                plunge_steps = 0;
                continue;
            }
            // If verify_original_solution already succeeded without improving incumbent, fathom!
            if verify_original_solution(orig_problem, &map.unmap_solution(&polished)).is_some() {
                if global_unit_fixings >= last_global_prop_fixings + 4 {
                    last_global_prop_fixings = global_unit_fixings;
                    if !fbbt.propagate_all(reduced, &lp, &mut root_lb, &mut root_ub) {
                        open_nodes.clear();
                        active_plunge = None;
                        break;
                    }
                }
                plunge_steps = 0;
                continue;
            }
        }

        // Periodic fast rounding heuristic on shallow or periodic nodes.
        if config.enable_heuristics
            && (nodes_processed.is_multiple_of(32)
                || (inc.min_obj.is_none() && nodes_processed.is_multiple_of(8)))
            && run_timed_heuristic(
                Component::Rounding,
                config.toggles.is_enabled(Component::Rounding),
                &mut metrics,
                |iters| {
                    try_rounding_heuristic(
                        orig_problem,
                        reduced,
                        map,
                        &lp,
                        &mut lp_solver,
                        &node_lb,
                        &node_ub,
                        &lp_sol.primal,
                        &lp_sol.basis,
                        &down_locks,
                        &up_locks,
                        has_continuous,
                        budget.sub_budget(0.05),
                        config.seed.wrapping_add(nodes_processed),
                        iters,
                    )
                },
                |sol| inc.try_accept(orig_problem, sol, node.id, budget, &mut trace),
            )
            && let Some(best_min) = inc.min_obj
            && gap_closed(best_min, node_safe_min_dual)
        {
            plunge_steps = 0;
            continue;
        }

        // If no incumbent has been found yet, run a short diving heuristic at early B&B milestones.
        if config.enable_heuristics
            && inc.min_obj.is_none()
            && matches!(nodes_processed, 25 | 100 | 300 | 800)
            && budget.remaining_secs() > 0.25
            && !budget.lp_iters_exceeded(metrics.lp_iters)
        {
            let dive_mode = ((nodes_processed / 25) % 4) as u8;
            if run_timed_heuristic(
                Component::Diving,
                config.toggles.is_enabled(Component::Diving),
                &mut metrics,
                |iters| {
                    try_diving_heuristic(
                        orig_problem,
                        reduced,
                        map,
                        &lp,
                        &mut lp_solver,
                        &node_lb,
                        &node_ub,
                        &lp_sol.primal,
                        &lp_sol.basis,
                        &down_locks,
                        &up_locks,
                        dive_mode,
                        120,
                        budget.sub_budget(0.18),
                        config.seed.wrapping_add(nodes_processed),
                        iters,
                    )
                },
                |sol| inc.try_accept(orig_problem, sol, node.id, budget, &mut trace),
            ) && let Some(best_min) = inc.min_obj
                && gap_closed(best_min, node_safe_min_dual)
            {
                plunge_steps = 0;
                continue;
            }
        }

        // Geometric-schedule node-capped Sub-MIP RINS + periodic lightweight RINS dive during B&B.
        if config.enable_heuristics
            && config.allow_submip
            && let Some(ref inc_sol) = inc.orig_sol.clone()
        {
            if matches!(
                nodes_processed,
                256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384
            ) && budget.remaining_secs() > 0.25
                && !budget.lp_iters_exceeded(metrics.lp_iters)
                && run_timed_heuristic(
                    Component::RinsSubmip,
                    config.toggles.is_enabled(Component::RinsSubmip),
                    &mut metrics,
                    |iters| {
                        try_rins_submip(
                            orig_problem,
                            reduced,
                            map,
                            &root_lb,
                            &root_ub,
                            &lp_sol.primal,
                            inc_sol,
                            80,
                            budget.sub_budget(0.22),
                            config.seed.wrapping_add(nodes_processed),
                            &config.toggles,
                            iters,
                        )
                    },
                    |sol| inc.try_accept(orig_problem, sol, node.id, budget, &mut trace),
                )
                && let Some(best_min) = inc.min_obj
                && gap_closed(best_min, node_safe_min_dual)
            {
                plunge_steps = 0;
                continue;
            }
            if nodes_processed.is_multiple_of(256)
                && let Some(ref inc_sol2) = inc.orig_sol.clone()
                && budget.remaining_secs() > 0.2
                && !budget.lp_iters_exceeded(metrics.lp_iters)
                && run_timed_heuristic(
                    Component::RinsDive,
                    config.toggles.is_enabled(Component::RinsDive),
                    &mut metrics,
                    |iters| {
                        try_rins_dive(
                            orig_problem,
                            reduced,
                            map,
                            &lp,
                            &mut lp_solver,
                            &node_lb,
                            &node_ub,
                            &lp_sol.primal,
                            inc_sol2,
                            &lp_sol.basis,
                            &down_locks,
                            &up_locks,
                            budget.sub_budget(0.12),
                            config.seed.wrapping_add(nodes_processed),
                            iters,
                        )
                    },
                    |sol| inc.try_accept(orig_problem, sol, node.id, budget, &mut trace),
                )
                && let Some(best_min) = inc.min_obj
                && gap_closed(best_min, node_safe_min_dual)
            {
                plunge_steps = 0;
                continue;
            }
        }

        // Local reduced-cost fixing on this node's bounds using the EXACT unrounded LP dual bound
        // matching `lp_sol.reduced_costs` (type-enforced via `ExactLpDual`).
        let mut extra_changes = node.bound_changes;
        if let Some(best_min) = inc.min_obj
            && let Some(exact_node_dual) = lp_sol.safe_dual_bound
        {
            let rc_ok = apply_local_reduced_cost_fixing(
                reduced,
                &mut node_lb,
                &mut node_ub,
                &lp_sol.reduced_costs,
                &lp_sol.basis,
                exact_node_dual,
                orig_problem.obj_sense,
                best_min,
                &mut extra_changes,
            );
            if !rc_ok {
                if global_unit_fixings >= last_global_prop_fixings + 4 {
                    last_global_prop_fixings = global_unit_fixings;
                    if !fbbt.propagate_all(reduced, &lp, &mut root_lb, &mut root_ub) {
                        open_nodes.clear();
                        active_plunge = None;
                        break;
                    }
                }
                plunge_steps = 0;
                continue;
            }
        }

        // Select branching variable using full reliability + VSIDS hybrid branching.
        let child_basis = Arc::new(lp_sol.basis);
        let use_sb = config.enable_strong_branching
            && node.depth <= 12
            && sb_lp_iters <= (metrics.lp_iters / 4) + 6_000;
        let choice = select_branching_var(
            reduced,
            &mut lp_solver,
            &node_lb,
            &node_ub,
            &mut sb_lb,
            &mut sb_ub,
            &lp_sol.primal,
            &child_basis,
            &int_vars,
            &mut pseudocosts,
            &conflicts,
            node_lp_min_obj,
            inc.min_obj,
            use_sb,
            node.depth,
            config.seed,
            num_workers,
            budget,
            &mut metrics.lp_iters,
            &mut sb_lp_iters,
        );

        match choice {
            BranchChoice::Infeasible | BranchChoice::AllIntegral => {
                plunge_steps = 0;
            }
            BranchChoice::DomainFixed {
                var,
                is_lower,
                bound,
            } => {
                extra_changes.push(BoundChange {
                    col: var as u32,
                    is_lower,
                    bound,
                    from_rc_fix: false,
                });
                let child = SearchNode {
                    id: NodeId(next_node_id),
                    depth: node.depth + 1,
                    dual_bound: node_safe_min_dual,
                    bound_changes: extra_changes,
                    basis: Some(child_basis),
                    branched_var: None,
                    branch_dir: BranchDir::Down,
                    parent_lp_obj: node_lp_min_obj,
                    parent_frac: 0.5,
                };
                next_node_id += 1;
                if plunge_steps < MAX_PLUNGE_DEPTH {
                    active_plunge = Some(child);
                    plunge_steps += 1;
                } else {
                    open_nodes.push(child);
                    plunge_steps = 0;
                }
            }
            BranchChoice::Branch(bvar) => {
                let x_val = lp_sol.primal[bvar];
                let fl = x_val.floor();
                let cl = x_val.ceil();
                let frac_down = (x_val - fl).max(1e-6);
                let frac_up = (cl - x_val).max(1e-6);

                let mut left_changes = extra_changes.clone();
                left_changes.push(BoundChange {
                    col: bvar as u32,
                    is_lower: false,
                    bound: fl,
                    from_rc_fix: false,
                });
                let left = SearchNode {
                    id: NodeId(next_node_id),
                    depth: node.depth + 1,
                    dual_bound: node_safe_min_dual,
                    bound_changes: left_changes,
                    basis: Some(Arc::clone(&child_basis)),
                    branched_var: Some(bvar),
                    branch_dir: BranchDir::Down,
                    parent_lp_obj: node_lp_min_obj,
                    parent_frac: frac_down,
                };
                next_node_id += 1;

                let mut right_changes = extra_changes;
                right_changes.push(BoundChange {
                    col: bvar as u32,
                    is_lower: true,
                    bound: cl,
                    from_rc_fix: false,
                });
                let right = SearchNode {
                    id: NodeId(next_node_id),
                    depth: node.depth + 1,
                    dual_bound: node_safe_min_dual,
                    bound_changes: right_changes,
                    basis: Some(child_basis),
                    branched_var: Some(bvar),
                    branch_dir: BranchDir::Up,
                    parent_lp_obj: node_lp_min_obj,
                    parent_frac: frac_up,
                };
                next_node_id += 1;

                // Plunge toward the branch with lower expected bound degradation (or closer to integer).
                let est_down = pseudocosts.avg_down(bvar) * frac_down;
                let est_up = pseudocosts.avg_up(bvar) * frac_up;
                let (preferred, other) = if est_down <= est_up {
                    (left, right)
                } else {
                    (right, left)
                };

                if plunge_steps < MAX_PLUNGE_DEPTH {
                    open_nodes.push(other);
                    active_plunge = Some(preferred);
                    plunge_steps += 1;
                } else {
                    open_nodes.push(other);
                    open_nodes.push(preferred);
                    plunge_steps = 0;
                }
            }
        }
    }

    // Restore root bounds on LP (cleanliness).
    lp.col_lb = root_lb;
    lp.col_ub = root_ub;

    if !incomplete && active_plunge.is_none() && open_nodes.is_empty() {
        if let Some(p) = inc.orig_obj {
            metrics.finish(
                SolveStatus::Optimal,
                Some(p),
                Some(p),
                inc.orig_sol,
                nodes_processed,
                trace,
            )
        } else {
            metrics.finish(
                SolveStatus::Infeasible,
                None,
                None,
                None,
                nodes_processed,
                trace,
            )
        }
    } else {
        // Compute exact safe global dual bound over all remaining open nodes.
        let mut min_db = f64::INFINITY;
        if let Some(ref p_node) = active_plunge {
            min_db = min_db.min(p_node.dual_bound);
        }
        if let Some(top) = open_nodes.peek() {
            min_db = min_db.min(top.dual_bound);
        }
        if !min_db.is_finite() {
            min_db = root_min_dual;
        }
        if let Some(best_min) = inc.min_obj {
            min_db = min_db.min(best_min);
        }
        let orig_db = lp.to_orig_obj(min_db);
        metrics.finish(
            stop_reason,
            inc.orig_obj,
            Some(orig_db),
            inc.orig_sol,
            nodes_processed,
            trace,
        )
    }
}

#[derive(Default)]
struct IncumbentTracker {
    min_obj: Option<f64>,
    orig_obj: Option<f64>,
    orig_sol: Option<Vec<f64>>,
}

impl IncumbentTracker {
    fn try_accept(
        &mut self,
        orig_problem: &MipProblem,
        orig_vals: Vec<f64>,
        node_id: NodeId,
        budget: Budget,
        trace: &mut Vec<TraceEvent>,
    ) -> bool {
        let Some(orig_obj) = verify_original_solution(orig_problem, &orig_vals) else {
            return false;
        };
        let min_obj = to_min_obj(orig_problem.obj_sense, orig_obj);
        let improved = match self.min_obj {
            None => true,
            Some(best) => min_obj < best - 1e-9,
        };
        if improved {
            self.min_obj = Some(min_obj);
            self.orig_obj = Some(orig_obj);
            self.orig_sol = Some(orig_vals);
            trace.push(TraceEvent::Incumbent {
                node: node_id,
                primal_bound: orig_obj,
                elapsed_s: budget.elapsed_secs(),
            });
            return true;
        }
        false
    }
}

enum BranchChoice {
    Branch(usize),
    DomainFixed {
        var: usize,
        is_lower: bool,
        bound: f64,
    },
    Infeasible,
    AllIntegral,
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn select_branching_var(
    reduced: &MipProblem,
    lp_solver: &mut DualSimplexSolver,
    node_lb: &[f64],
    node_ub: &[f64],
    sb_lb: &mut [f64],
    sb_ub: &mut [f64],
    primal: &[f64],
    basis: &Basis,
    int_vars: &[usize],
    pseudocosts: &mut Pseudocosts,
    conflicts: &ConflictPool,
    parent_min_obj: f64,
    inc_min_obj: Option<f64>,
    enable_strong_branching: bool,
    depth: u32,
    seed: u64,
    threads: usize,
    budget: Budget,
    lp_iters: &mut u64,
    sb_lp_iters: &mut u64,
) -> BranchChoice {
    // Gather all fractional integer variables with hybrid pseudocost + VSIDS conflict scoring.
    let mut fracs: Vec<(usize, f64, f64)> = Vec::new();
    let mut max_pscore = 0.0_f64;
    for &j in int_vars {
        let x = primal[j];
        let fl = x.floor();
        let cl = x.ceil();
        let f_down = x - fl;
        let f_up = cl - x;
        let dist = f_down.min(f_up);
        if dist > INT_TOL {
            let pscore = pseudocosts.product_score(j, f_down);
            max_pscore = max_pscore.max(pscore);
            fracs.push((j, f_down, pscore));
        }
    }

    if fracs.is_empty() {
        return BranchChoice::AllIntegral;
    }

    // Blend VSIDS conflict activity: subtle 15% tie-breaker when objective gains exist,
    // dominant SAT-style conflict driver when objective is flat (e.g., feasibility MIPs).
    if conflicts.max_activity > 0.0 {
        let vsids_weight = if max_pscore > 1e-6 {
            0.15 * max_pscore
        } else {
            1.0
        };
        for item in &mut fracs {
            let v_norm = conflicts.normalized_activity(item.0);
            item.2 += vsids_weight * v_norm;
        }
    }

    // Sort by descending hybrid score (tie-break by closest to 0.5, then col index).
    fracs.sort_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| (a.1 - 0.5).abs().total_cmp(&(b.1 - 0.5).abs()))
            .then_with(|| a.0.cmp(&b.0))
    });

    // Deterministic reliability strong branching with lookahead cutoff and per-node iter cap.
    if enable_strong_branching
        && budget.remaining_secs() > 0.05
        && !budget.lp_iters_exceeded(*lp_iters)
        && fracs.len() > 1
    {
        let max_cands = if depth == 0 {
            STRONG_BRANCH_MAX_CANDS + 4
        } else {
            STRONG_BRANCH_MAX_CANDS
        };
        let mut sb_cands: Vec<(usize, f64)> = fracs
            .iter()
            .filter(|&&(j, _, _)| pseudocosts.is_unreliable(j))
            .take(max_cands)
            .map(|&(j, fd, _)| (j, fd))
            .collect();

        if sb_cands.is_empty() && depth == 0 {
            sb_cands = fracs.iter().take(4).map(|&(j, fd, _)| (j, fd)).collect();
        }

        let mut best_sb: Option<(usize, f64)> = None;
        let node_sb_iter_cap = if depth == 0 { 800u64 } else { 360u64 };
        let mut node_sb_iters = 0u64;
        let mut no_improve_streak = 0u32;

        if threads > 1 && sb_cands.len() >= 2 {
            // Deterministic Parallel Strong Branching via `std::thread::scope`:
            // evaluate all candidates concurrently, then fold in exact candidate index order!
            let n_par = threads.min(sb_cands.len());
            let mut par_results: Vec<(
                usize,
                usize,
                f64,
                crate::lp::LpSolution,
                crate::lp::LpSolution,
            )> = Vec::with_capacity(sb_cands.len());
            let mut cand_buckets: Vec<Vec<(usize, usize, f64)>> =
                (0..n_par).map(|_| Vec::new()).collect();
            for (c_idx, &(j, f_down)) in sb_cands.iter().enumerate() {
                cand_buckets[c_idx % n_par].push((c_idx, j, f_down));
            }
            let base_solver_ref = &*lp_solver;
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_par);
                for bucket in cand_buckets {
                    handles.push(s.spawn(move || {
                        let mut w_solver = base_solver_ref.clone();
                        let mut w_lb = node_lb.to_vec();
                        let mut w_ub = node_ub.to_vec();
                        let mut out = Vec::with_capacity(bucket.len());
                        for (c_idx, j, f_down) in bucket {
                            let x = primal[j];
                            let fl = x.floor();
                            let cl = x.ceil();
                            let old_l = w_lb[j];
                            let old_u = w_ub[j];
                            let cfg = LpConfig {
                                max_iters: STRONG_BRANCH_ITER_LIMIT,
                                time_limit_s: budget.lp_time_limit_s(f64::INFINITY),
                                seed,
                                ..LpConfig::default()
                            };
                            w_ub[j] = fl;
                            let sol_d = w_solver.solve_with_bounds(&w_lb, &w_ub, Some(basis), &cfg);
                            w_ub[j] = old_u;
                            w_lb[j] = cl;
                            let sol_u = w_solver.solve_with_bounds(&w_lb, &w_ub, Some(basis), &cfg);
                            w_lb[j] = old_l;
                            out.push((c_idx, j, f_down, sol_d, sol_u));
                        }
                        out
                    }));
                }
                for h in handles {
                    if let Ok(mut chunk) = h.join() {
                        par_results.append(&mut chunk);
                    }
                }
            });
            par_results.sort_by_key(|r| r.0);

            for (_, j, f_down, sol_d, sol_u) in par_results {
                let x = primal[j];
                let fl = x.floor();
                let cl = x.ceil();
                let f_up = 1.0 - f_down;
                *lp_iters += sol_d.iters + sol_u.iters;
                *sb_lp_iters += sol_d.iters + sol_u.iters;

                let down_pruned = sol_d.status == LpStatus::Infeasible
                    || (sol_d.status == LpStatus::Optimal
                        && inc_min_obj.is_some_and(|inc| {
                            sol_d.safe_dual_bound.is_some_and(|db| {
                                gap_closed(inc, db.to_min(reduced.obj_sense).value())
                            })
                        }));
                let up_pruned = sol_u.status == LpStatus::Infeasible
                    || (sol_u.status == LpStatus::Optimal
                        && inc_min_obj.is_some_and(|inc| {
                            sol_u.safe_dual_bound.is_some_and(|db| {
                                gap_closed(inc, db.to_min(reduced.obj_sense).value())
                            })
                        }));

                if down_pruned && up_pruned {
                    return BranchChoice::Infeasible;
                }
                if down_pruned {
                    return BranchChoice::DomainFixed {
                        var: j,
                        is_lower: true,
                        bound: cl,
                    };
                }
                if up_pruned {
                    return BranchChoice::DomainFixed {
                        var: j,
                        is_lower: false,
                        bound: fl,
                    };
                }

                let gain_d = if matches!(sol_d.status, LpStatus::Optimal | LpStatus::IterationLimit)
                {
                    let d_min = to_min_obj(reduced.obj_sense, sol_d.obj_value);
                    (d_min - parent_min_obj).max(0.0)
                } else {
                    0.0
                };
                let gain_u = if matches!(sol_u.status, LpStatus::Optimal | LpStatus::IterationLimit)
                {
                    let u_min = to_min_obj(reduced.obj_sense, sol_u.obj_value);
                    (u_min - parent_min_obj).max(0.0)
                } else {
                    0.0
                };

                if sol_d.status == LpStatus::Optimal {
                    pseudocosts.record(j, BranchDir::Down, gain_d, f_down);
                }
                if sol_u.status == LpStatus::Optimal {
                    pseudocosts.record(j, BranchDir::Up, gain_u, f_up);
                }

                let base_score = gain_d.max(1e-6) * gain_u.max(1e-6);
                let score = if base_score <= 1e-11 && conflicts.max_activity > 0.0 {
                    base_score + 1e-9 * conflicts.normalized_activity(j)
                } else {
                    base_score
                };
                if best_sb.is_none_or(|(_, bs)| score > bs) {
                    best_sb = Some((j, score));
                }
            }

            if let Some((j, _)) = best_sb {
                return BranchChoice::Branch(j);
            }
            return BranchChoice::Branch(fracs[0].0);
        }

        sb_lb.copy_from_slice(node_lb);
        sb_ub.copy_from_slice(node_ub);

        for (j, f_down) in sb_cands {
            if node_sb_iters >= node_sb_iter_cap || no_improve_streak >= 4 {
                break;
            }
            let x = primal[j];
            let fl = x.floor();
            let cl = x.ceil();
            let f_up = 1.0 - f_down;

            let old_l = sb_lb[j];
            let old_u = sb_ub[j];

            sb_ub[j] = fl;
            let cfg = LpConfig {
                max_iters: STRONG_BRANCH_ITER_LIMIT,
                time_limit_s: budget.lp_time_limit_s(f64::INFINITY),
                seed,
                ..LpConfig::default()
            };
            let sol_d = lp_solver.solve_with_bounds(sb_lb, sb_ub, Some(basis), &cfg);
            *lp_iters += sol_d.iters;
            *sb_lp_iters += sol_d.iters;
            node_sb_iters += sol_d.iters;
            sb_ub[j] = old_u;

            sb_lb[j] = cl;
            let cfg2 = LpConfig {
                max_iters: STRONG_BRANCH_ITER_LIMIT,
                time_limit_s: budget.lp_time_limit_s(f64::INFINITY),
                seed,
                ..LpConfig::default()
            };
            let sol_u = lp_solver.solve_with_bounds(sb_lb, sb_ub, Some(basis), &cfg2);
            *lp_iters += sol_u.iters;
            *sb_lp_iters += sol_u.iters;
            node_sb_iters += sol_u.iters;
            sb_lb[j] = old_l;

            let down_pruned = sol_d.status == LpStatus::Infeasible
                || (sol_d.status == LpStatus::Optimal
                    && inc_min_obj.is_some_and(|inc| {
                        sol_d
                            .safe_dual_bound
                            .is_some_and(|db| gap_closed(inc, db.to_min(reduced.obj_sense).value()))
                    }));
            let up_pruned = sol_u.status == LpStatus::Infeasible
                || (sol_u.status == LpStatus::Optimal
                    && inc_min_obj.is_some_and(|inc| {
                        sol_u
                            .safe_dual_bound
                            .is_some_and(|db| gap_closed(inc, db.to_min(reduced.obj_sense).value()))
                    }));

            if down_pruned && up_pruned {
                return BranchChoice::Infeasible;
            }
            if down_pruned {
                return BranchChoice::DomainFixed {
                    var: j,
                    is_lower: true,
                    bound: cl,
                };
            }
            if up_pruned {
                return BranchChoice::DomainFixed {
                    var: j,
                    is_lower: false,
                    bound: fl,
                };
            }

            let gain_d = if matches!(sol_d.status, LpStatus::Optimal | LpStatus::IterationLimit) {
                let d_min = to_min_obj(reduced.obj_sense, sol_d.obj_value);
                (d_min - parent_min_obj).max(0.0)
            } else {
                0.0
            };
            let gain_u = if matches!(sol_u.status, LpStatus::Optimal | LpStatus::IterationLimit) {
                let u_min = to_min_obj(reduced.obj_sense, sol_u.obj_value);
                (u_min - parent_min_obj).max(0.0)
            } else {
                0.0
            };

            if sol_d.status == LpStatus::Optimal {
                pseudocosts.record(j, BranchDir::Down, gain_d, f_down);
            }
            if sol_u.status == LpStatus::Optimal {
                pseudocosts.record(j, BranchDir::Up, gain_u, f_up);
            }

            let base_score = gain_d.max(1e-6) * gain_u.max(1e-6);
            let score = if base_score <= 1e-11 && conflicts.max_activity > 0.0 {
                base_score + 1e-9 * conflicts.normalized_activity(j)
            } else {
                base_score
            };
            if best_sb.is_none_or(|(_, bs)| score > bs) {
                best_sb = Some((j, score));
                no_improve_streak = 0;
            } else {
                no_improve_streak += 1;
            }
        }

        if let Some((j, _)) = best_sb {
            return BranchChoice::Branch(j);
        }
    }

    // Fallback: best pseudocost-scored fractional variable.
    BranchChoice::Branch(fracs[0].0)
}

#[allow(clippy::too_many_arguments)]
fn push_children(
    bvar: usize,
    x_val: f64,
    depth: u32,
    dual_bound: f64,
    parent_lp_obj: f64,
    base_changes: &[BoundChange],
    basis: &Arc<Basis>,
    next_node_id: &mut u64,
    open_nodes: &mut BinaryHeap<SearchNode>,
) {
    let fl = x_val.floor();
    let cl = x_val.ceil();
    let frac_down = (x_val - fl).max(1e-6);
    let frac_up = (cl - x_val).max(1e-6);

    let mut left_changes = base_changes.to_vec();
    left_changes.push(BoundChange {
        col: bvar as u32,
        is_lower: false,
        bound: fl,
        from_rc_fix: false,
    });
    open_nodes.push(SearchNode {
        id: NodeId(*next_node_id),
        depth: depth + 1,
        dual_bound,
        bound_changes: left_changes,
        basis: Some(Arc::clone(basis)),
        branched_var: Some(bvar),
        branch_dir: BranchDir::Down,
        parent_lp_obj,
        parent_frac: frac_down,
    });
    *next_node_id += 1;

    let mut right_changes = base_changes.to_vec();
    right_changes.push(BoundChange {
        col: bvar as u32,
        is_lower: true,
        bound: cl,
        from_rc_fix: false,
    });
    open_nodes.push(SearchNode {
        id: NodeId(*next_node_id),
        depth: depth + 1,
        dual_bound,
        bound_changes: right_changes,
        basis: Some(Arc::clone(basis)),
        branched_var: Some(bvar),
        branch_dir: BranchDir::Up,
        parent_lp_obj,
        parent_frac: frac_up,
    });
    *next_node_id += 1;
}

/// Global pool of learned binary conflict clauses (nogoods) with per-column incidence lists
/// and VSIDS conflict activity scores.
struct ConflictPool {
    /// Each clause stores forbidden `(col, forbidden_val)` pairs (at least one must differ).
    clauses: Vec<Vec<(u32, bool)>>,
    seen: BTreeSet<Vec<(u32, bool)>>,
    col_clauses: Vec<Vec<usize>>,
    activity: Vec<f64>,
    max_activity: f64,
    act_inc: f64,
}

impl ConflictPool {
    fn new(num_cols: usize) -> Self {
        Self {
            clauses: Vec::new(),
            seen: BTreeSet::new(),
            col_clauses: vec![Vec::new(); num_cols],
            activity: vec![0.0; num_cols],
            max_activity: 0.0,
            act_inc: 1.0,
        }
    }

    fn len(&self) -> usize {
        self.clauses.len()
    }

    fn normalized_activity(&self, col: usize) -> f64 {
        if self.max_activity > 0.0 && col < self.activity.len() {
            self.activity[col] / self.max_activity
        } else {
            0.0
        }
    }

    fn bump_literals(&mut self, lits: &[(u32, bool)]) {
        for &(col, _) in lits {
            let c = col as usize;
            if c < self.activity.len() {
                self.activity[c] += self.act_inc;
                if self.activity[c] > self.max_activity {
                    self.max_activity = self.activity[c];
                }
                if self.activity[c] > 1e100 {
                    for a in &mut self.activity {
                        *a *= 1e-100;
                    }
                    self.max_activity *= 1e-100;
                    self.act_inc *= 1e-100;
                }
            }
        }
        self.act_inc *= 1.05;
    }

    fn add_clause(&mut self, mut lits: Vec<(u32, bool)>) -> bool {
        if self.clauses.len() >= MAX_CONFLICT_CLAUSES || lits.len() < 2 || lits.len() > 12 {
            return false;
        }
        lits.sort_unstable();
        lits.dedup();
        if lits.len() < 2 || !self.seen.insert(lits.clone()) {
            return false;
        }
        self.bump_literals(&lits);
        let cid = self.clauses.len();
        for &(col, _) in &lits {
            self.col_clauses[col as usize].push(cid);
        }
        self.clauses.push(lits);
        true
    }
}

/// Reusable event-driven dirty-queue FBBT + conflict clause unit propagator.
struct FbbtWork {
    queue: VecDeque<usize>,
    in_queue: Vec<bool>,
    fixed_bin_queue: VecDeque<usize>,
}

impl FbbtWork {
    fn new(num_rows: usize) -> Self {
        Self {
            queue: VecDeque::with_capacity(num_rows.min(256)),
            in_queue: vec![false; num_rows],
            fixed_bin_queue: VecDeque::with_capacity(64),
        }
    }

    fn resize(&mut self, num_rows: usize) {
        self.queue.clear();
        self.fixed_bin_queue.clear();
        self.in_queue.resize(num_rows, false);
        self.in_queue.fill(false);
    }

    /// Runs event-driven FBBT seeded by all rows (used at root after reduced-cost fixing).
    fn propagate_all(
        &mut self,
        reduced: &MipProblem,
        lp: &LpProblem,
        lb: &mut [f64],
        ub: &mut [f64],
    ) -> bool {
        self.queue.clear();
        self.fixed_bin_queue.clear();
        self.in_queue.fill(false);
        for i in 0..lp.num_rows {
            self.queue.push_back(i);
            self.in_queue[i] = true;
        }
        let empty = ConflictPool::new(0);
        let ok = self.run_queue(reduced, lp, lb, ub, &empty, (lp.num_rows * 2).max(64));
        while let Some(r) = self.queue.pop_front() {
            self.in_queue[r] = false;
        }
        self.fixed_bin_queue.clear();
        ok
    }

    /// Runs event-driven FBBT + conflict unit propagation seeded by `changes`.
    fn propagate_from_changes(
        &mut self,
        reduced: &MipProblem,
        lp: &LpProblem,
        lb: &mut [f64],
        ub: &mut [f64],
        changes: &[BoundChange],
        conflicts: &ConflictPool,
    ) -> bool {
        if changes.is_empty() {
            return true;
        }
        self.queue.clear();
        self.fixed_bin_queue.clear();
        for bc in changes {
            let c = bc.col as usize;
            if reduced.vars[c].var_type == VarType::Binary && (ub[c] - lb[c]).abs() <= BOUND_TOL {
                self.fixed_bin_queue.push_back(c);
            }
            for &r in &lp.col_rows[lp.col_starts[c]..lp.col_starts[c + 1]] {
                if !self.in_queue[r] {
                    self.in_queue[r] = true;
                    self.queue.push_back(r);
                }
            }
        }
        let ok = self.run_queue(reduced, lp, lb, ub, conflicts, (lp.num_rows * 2).max(64));
        while let Some(r) = self.queue.pop_front() {
            self.in_queue[r] = false;
        }
        self.fixed_bin_queue.clear();
        ok
    }

    /// Runs event-driven FBBT + conflict unit propagation seeded by binary literals `[(col, val)]`.
    fn propagate_from_literals(
        &mut self,
        reduced: &MipProblem,
        lp: &LpProblem,
        lb: &mut [f64],
        ub: &mut [f64],
        lits: &[(u32, bool)],
        conflicts: &ConflictPool,
    ) -> bool {
        self.queue.clear();
        self.fixed_bin_queue.clear();
        for &(col_u32, val) in lits {
            let c = col_u32 as usize;
            let b = if val { 1.0 } else { 0.0 };
            lb[c] = lb[c].max(b);
            ub[c] = ub[c].min(b);
            if lb[c] > ub[c] + BOUND_TOL {
                return false;
            }
            self.fixed_bin_queue.push_back(c);
            for &r in &lp.col_rows[lp.col_starts[c]..lp.col_starts[c + 1]] {
                if !self.in_queue[r] {
                    self.in_queue[r] = true;
                    self.queue.push_back(r);
                }
            }
        }
        let ok = self.run_queue(reduced, lp, lb, ub, conflicts, (lp.num_rows * 2).max(64));
        while let Some(r) = self.queue.pop_front() {
            self.in_queue[r] = false;
        }
        self.fixed_bin_queue.clear();
        ok
    }

    #[allow(clippy::too_many_lines)]
    fn run_queue(
        &mut self,
        reduced: &MipProblem,
        lp: &LpProblem,
        lb: &mut [f64],
        ub: &mut [f64],
        conflicts: &ConflictPool,
        max_pops: usize,
    ) -> bool {
        let mut pops = 0usize;
        loop {
            // 1. Drain unit propagation over learned binary conflict clauses first (very fast!).
            if conflicts.clauses.is_empty() {
                self.fixed_bin_queue.clear();
            } else {
                while let Some(c) = self.fixed_bin_queue.pop_front() {
                    for &cid in &conflicts.col_clauses[c] {
                        let clause = &conflicts.clauses[cid];
                        let mut satisfied = false;
                        let mut unassigned_cnt = 0usize;
                        let mut unit_lit: (usize, bool) = (0, false);

                        for &(lc_u32, forbid_val) in clause {
                            let lc = lc_u32 as usize;
                            let is_fixed_one = lb[lc] > 0.5;
                            let is_fixed_zero = ub[lc] < 0.5;
                            if (forbid_val && is_fixed_zero) || (!forbid_val && is_fixed_one) {
                                satisfied = true;
                                break;
                            }
                            if !is_fixed_one && !is_fixed_zero {
                                unassigned_cnt += 1;
                                unit_lit = (lc, forbid_val);
                                if unassigned_cnt > 1 {
                                    break;
                                }
                            }
                        }
                        if satisfied || unassigned_cnt > 1 {
                            continue;
                        }
                        if unassigned_cnt == 0 {
                            return false;
                        }
                        // Unit propagation: force `unit_lit.0` away from `unit_lit.1`.
                        let (uc, forbid_val) = unit_lit;
                        if forbid_val {
                            ub[uc] = 0.0;
                        } else {
                            lb[uc] = 1.0;
                        }
                        if lb[uc] > ub[uc] + BOUND_TOL {
                            return false;
                        }
                        self.fixed_bin_queue.push_back(uc);
                        for &r2 in &lp.col_rows[lp.col_starts[uc]..lp.col_starts[uc + 1]] {
                            if !self.in_queue[r2] {
                                self.in_queue[r2] = true;
                                self.queue.push_back(r2);
                            }
                        }
                    }
                }
            }

            let Some(i) = self.queue.pop_front() else {
                break;
            };
            self.in_queue[i] = false;
            pops += 1;
            if pops > max_pops {
                break;
            }

            let start = lp.row_starts[i];
            let end = lp.row_starts[i + 1];
            let mut fin_min = 0.0_f64;
            let mut fin_max = 0.0_f64;
            let mut inf_min = 0u32;
            let mut inf_max = 0u32;

            for pos in start..end {
                let j = lp.row_cols[pos];
                let a = lp.row_vals[pos];
                let (tmin, tmax) = if a > 0.0 {
                    (a * lb[j], a * ub[j])
                } else {
                    (a * ub[j], a * lb[j])
                };
                if tmin.is_finite() {
                    fin_min += tmin;
                } else {
                    inf_min += 1;
                }
                if tmax.is_finite() {
                    fin_max += tmax;
                } else {
                    inf_max += 1;
                }
            }

            let lhs = lp.row_lhs[i];
            let rhs = lp.row_rhs[i];
            if (inf_min == 0 && fin_min > rhs + FEAS_TOL)
                || (inf_max == 0 && fin_max < lhs - FEAS_TOL)
            {
                return false;
            }
            if inf_min > 1 && inf_max > 1 {
                continue;
            }

            for pos in start..end {
                let j = lp.row_cols[pos];
                let a = lp.row_vals[pos];
                if a.abs() <= 1e-9 {
                    continue;
                }
                let (mut nl, mut nu) = (lb[j], ub[j]);

                if rhs.is_finite() {
                    let tmin = if a > 0.0 { a * lb[j] } else { a * ub[j] };
                    let min_wo = if tmin.is_finite() {
                        if inf_min == 0 {
                            Some(fin_min - tmin)
                        } else {
                            None
                        }
                    } else if inf_min == 1 {
                        Some(fin_min)
                    } else {
                        None
                    };
                    if let Some(mwo) = min_wo {
                        let b = (rhs - mwo) / a;
                        if b.is_finite() && b.abs() <= 1e14 {
                            if a > 0.0 {
                                nu = nu.min(b);
                            } else {
                                nl = nl.max(b);
                            }
                        }
                    }
                }

                if lhs.is_finite() {
                    let tmax = if a > 0.0 { a * ub[j] } else { a * lb[j] };
                    let max_wo = if tmax.is_finite() {
                        if inf_max == 0 {
                            Some(fin_max - tmax)
                        } else {
                            None
                        }
                    } else if inf_max == 1 {
                        Some(fin_max)
                    } else {
                        None
                    };
                    if let Some(mwo) = max_wo {
                        let b = (lhs - mwo) / a;
                        if b.is_finite() && b.abs() <= 1e14 {
                            if a > 0.0 {
                                nl = nl.max(b);
                            } else {
                                nu = nu.min(b);
                            }
                        }
                    }
                }

                if matches!(reduced.vars[j].var_type, VarType::Binary | VarType::Integer) {
                    if nl.is_finite() && nl > lb[j] + BOUND_TOL {
                        nl = (nl - 1e-7).ceil();
                    }
                    if nu.is_finite() && nu < ub[j] - BOUND_TOL {
                        nu = (nu + 1e-7).floor();
                    }
                }

                let mut tightened = false;
                if nl > lb[j] + 1e-7 * (1.0 + lb[j].abs()) {
                    lb[j] = nl;
                    tightened = true;
                }
                if nu < ub[j] - 1e-7 * (1.0 + ub[j].abs()) {
                    ub[j] = nu;
                    tightened = true;
                }
                if lb[j] > ub[j] + BOUND_TOL {
                    return false;
                }
                if tightened {
                    if reduced.vars[j].var_type == VarType::Binary
                        && (ub[j] - lb[j]).abs() <= BOUND_TOL
                    {
                        self.fixed_bin_queue.push_back(j);
                    }
                    for &r2 in &lp.col_rows[lp.col_starts[j]..lp.col_starts[j + 1]] {
                        if r2 != i && !self.in_queue[r2] {
                            self.in_queue[r2] = true;
                            self.queue.push_back(r2);
                        }
                    }
                }
            }
        }
        true
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FarkasLearnResult {
    NoClause,
    ClauseAdded,
    UnitFixed,
    GlobalInfeasible,
}

/// Extracts and algebraically minimizes a globally valid binary conflict clause from an LP
/// Farkas dual ray `y` (`a = y^T A`, `a^T x <= b` globally).
///
/// Works at arbitrary B&B depths and is self-verified directly against global `[root_lb, root_ub]`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn learn_farkas_conflict(
    reduced: &MipProblem,
    map: &PresolveMap,
    lp: &LpProblem,
    ray: &[(usize, f64)],
    root_lb: &mut [f64],
    root_ub: &mut [f64],
    node_lb: &[f64],
    node_ub: &[f64],
    dense: &mut [f64],
    mark: &mut [u32],
    idx: &mut Vec<usize>,
    stamp: &mut u32,
    conflicts: &mut ConflictPool,
    debug_sol: Option<&DebugSolution>,
) -> FarkasLearnResult {
    if ray.is_empty() {
        return FarkasLearnResult::NoClause;
    }

    let max_y = ray.iter().map(|&(_, y)| y.abs()).fold(0.0_f64, f64::max);
    if max_y <= 1e-12 || !max_y.is_finite() {
        return FarkasLearnResult::NoClause;
    }
    let inv_max_y = 1.0 / max_y;

    *stamp = stamp.wrapping_add(1);
    if *stamp == 0 {
        mark.fill(0);
        *stamp = 1;
    }
    let cur_stamp = *stamp;
    idx.clear();

    // Compute exact normalized global RHS `b = sum_{y_r > 0} y_r rhs_r + sum_{y_r < 0} y_r lhs_r`
    // and sparse row combination `a = y^T A`.
    let mut b = 0.0_f64;
    let mut abs_b_sum = 0.0_f64;
    for &(r, raw_y) in ray {
        if r >= lp.num_rows {
            return FarkasLearnResult::NoClause;
        }
        let yr = raw_y * inv_max_y;
        if yr.abs() <= 1e-12 {
            continue;
        }
        let side = if yr > 0.0 {
            if !lp.row_rhs[r].is_finite() {
                return FarkasLearnResult::NoClause;
            }
            lp.row_rhs[r]
        } else {
            if !lp.row_lhs[r].is_finite() {
                return FarkasLearnResult::NoClause;
            }
            lp.row_lhs[r]
        };
        let term = yr * side;
        if !term.is_finite() {
            return FarkasLearnResult::NoClause;
        }
        b += term;
        abs_b_sum += term.abs();

        for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
            let c = lp.row_cols[pos];
            let v = yr * lp.row_vals[pos];
            if mark[c] == cur_stamp {
                dense[c] += v;
            } else {
                mark[c] = cur_stamp;
                dense[c] = v;
                idx.push(c);
            }
        }
    }
    if !b.is_finite() || idx.is_empty() {
        return FarkasLearnResult::NoClause;
    }

    // Evaluate minimum possible activity over global `[root_lb, root_ub]`, collecting
    // binary variables fixed in this node that strictly increase `min(a^T x)`.
    let mut global_min_act = 0.0_f64;
    let mut abs_act_sum = abs_b_sum;
    let mut cands: Vec<(usize, bool, f64)> = Vec::new();
    let mut total_gain = 0.0_f64;

    for &j in idx.iter() {
        let aj = dense[j];
        if aj.abs() <= 1e-12 {
            continue;
        }
        if aj > 0.0 {
            if !root_lb[j].is_finite() {
                return FarkasLearnResult::NoClause;
            }
            let term = aj * root_lb[j];
            global_min_act += term;
            abs_act_sum += aj * root_lb[j].abs().max(1.0);
            if reduced.vars[j].var_type == VarType::Binary
                && root_lb[j] < 0.5
                && root_ub[j] > 0.5
                && node_lb[j] > 0.5
            {
                let gain = aj * (1.0 - root_lb[j]);
                if gain > 1e-12 {
                    cands.push((j, true, gain));
                    total_gain += gain;
                }
            }
        } else {
            if !root_ub[j].is_finite() {
                return FarkasLearnResult::NoClause;
            }
            let term = aj * root_ub[j];
            global_min_act += term;
            abs_act_sum += (-aj) * root_ub[j].abs().max(1.0);
            if reduced.vars[j].var_type == VarType::Binary
                && root_lb[j] < 0.5
                && root_ub[j] > 0.5
                && node_ub[j] < 0.5
            {
                let gain = (-aj) * root_ub[j];
                if gain > 1e-12 {
                    cands.push((j, false, gain));
                    total_gain += gain;
                }
            }
        }
    }

    let tol = 1e-5 * (1.0 + b.abs() + global_min_act.abs() + 1e-3 * abs_act_sum);
    if global_min_act > b + tol {
        return FarkasLearnResult::GlobalInfeasible;
    }
    if global_min_act + total_gain <= b + tol {
        return FarkasLearnResult::NoClause;
    }

    // Minimal conflict set: sort descending by gain and take shortest prefix exceeding `b + tol`.
    cands.sort_by(|a, b_item| b_item.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b_item.0)));
    let mut lits: Vec<(u32, bool)> = Vec::new();
    let mut acc = global_min_act;
    for (col, val, gain) in cands {
        lits.push((col as u32, val));
        acc += gain;
        if acc > b + tol {
            break;
        }
        if lits.len() >= 12 {
            return FarkasLearnResult::NoClause;
        }
    }
    if acc <= b + tol || lits.is_empty() {
        return FarkasLearnResult::NoClause;
    }

    if lits.len() == 1 {
        let (col_u32, forbid_val) = lits[0];
        let c = col_u32 as usize;
        let orig_c = ColIdx(map.reduced_to_orig[c] as u32);
        if forbid_val {
            if root_ub[c] > 0.5 {
                if let Some(dbg) = debug_sol {
                    dbg.check_var_bound(orig_c, root_lb[c], 0.0, "farkas_unit_fix_zero");
                }
                root_ub[c] = 0.0;
            }
        } else if root_lb[c] < 0.5 {
            if let Some(dbg) = debug_sol {
                dbg.check_var_bound(orig_c, 1.0, root_ub[c], "farkas_unit_fix_one");
            }
            root_lb[c] = 1.0;
        }
        conflicts.bump_literals(&lits);
        return FarkasLearnResult::UnitFixed;
    }

    if let Some(dbg) = debug_sol {
        let mut cols = Vec::with_capacity(lits.len());
        let mut vals = Vec::with_capacity(lits.len());
        let mut zero_cnt = 0usize;
        for &(col_u32, forbid_val) in &lits {
            cols.push(ColIdx(map.reduced_to_orig[col_u32 as usize] as u32));
            if forbid_val {
                vals.push(1.0);
            } else {
                vals.push(-1.0);
                zero_cnt += 1;
            }
        }
        let rhs = ((lits.len() - 1) as f64) - (zero_cnt as f64);
        dbg.check_le_cut(&cols, &vals, rhs, "farkas_conflict_clause");
    }
    if conflicts.add_clause(lits) {
        FarkasLearnResult::ClauseAdded
    } else {
        FarkasLearnResult::NoClause
    }
}

/// Extracts and minimizes a globally valid binary conflict clause from an infeasible node.
///
/// Only learns when EVERY bound change on the node path is an unconditional binary branching
/// decision (never from incumbent-dependent local reduced-cost fixings).
#[allow(clippy::too_many_arguments)]
fn learn_conflict_from_node(
    reduced: &MipProblem,
    map: &PresolveMap,
    lp: &LpProblem,
    root_lb: &mut [f64],
    root_ub: &mut [f64],
    work_lb: &mut [f64],
    work_ub: &mut [f64],
    changes: &[BoundChange],
    fbbt_failed: bool,
    fbbt: &mut FbbtWork,
    conflicts: &mut ConflictPool,
    debug_sol: Option<&DebugSolution>,
) {
    if changes.is_empty() || changes.len() > 20 {
        return;
    }

    // Require every bound change on the path to be a pure binary branching decision.
    let mut lits: Vec<(u32, bool)> = Vec::with_capacity(changes.len());
    for bc in changes {
        if bc.from_rc_fix {
            return;
        }
        let c = bc.col as usize;
        if reduced.vars[c].var_type != VarType::Binary {
            return;
        }
        let val = if bc.is_lower && bc.bound >= 0.5 {
            true
        } else if !bc.is_lower && bc.bound <= 0.5 {
            false
        } else {
            return;
        };
        if let Some(&(_, prev_v)) = lits.iter().find(|&&(col, _)| col == bc.col) {
            if prev_v != val {
                return;
            }
            continue;
        }
        lits.push((bc.col, val));
    }

    if lits.is_empty() {
        return;
    }

    // Greedily shrink `lits` via fast FBBT deletion whenever FBBT refutes `lits`.
    if fbbt_failed {
        let mut idx = 0usize;
        while idx < lits.len() && lits.len() > 1 {
            let removed = lits.remove(idx);
            work_lb.copy_from_slice(root_lb);
            work_ub.copy_from_slice(root_ub);
            let still_infeas =
                !fbbt.propagate_from_literals(reduced, lp, work_lb, work_ub, &lits, conflicts);
            if !still_infeas {
                lits.insert(idx, removed);
                idx += 1;
            }
        }
    } else if lits.len() > 8 {
        return;
    }

    if lits.len() == 1 {
        // Global unit conflict: fix variable permanently in root bounds!
        let (col_u32, forbid_val) = lits[0];
        let c = col_u32 as usize;
        let orig_c = ColIdx(map.reduced_to_orig[c] as u32);
        if forbid_val {
            if root_ub[c] > 0.5 {
                if let Some(dbg) = debug_sol {
                    dbg.check_var_bound(orig_c, root_lb[c], 0.0, "conflict_unit_fix_zero");
                }
                root_ub[c] = 0.0;
            }
        } else if root_lb[c] < 0.5 {
            if let Some(dbg) = debug_sol {
                dbg.check_var_bound(orig_c, 1.0, root_ub[c], "conflict_unit_fix_one");
            }
            root_lb[c] = 1.0;
        }
        return;
    }

    if lits.len() <= 10 {
        if let Some(dbg) = debug_sol {
            let mut cols = Vec::with_capacity(lits.len());
            let mut vals = Vec::with_capacity(lits.len());
            let mut zero_cnt = 0usize;
            for &(col_u32, forbid_val) in &lits {
                cols.push(ColIdx(map.reduced_to_orig[col_u32 as usize] as u32));
                if forbid_val {
                    vals.push(1.0);
                } else {
                    vals.push(-1.0);
                    zero_cnt += 1;
                }
            }
            let rhs = ((lits.len() - 1) as f64) - (zero_cnt as f64);
            dbg.check_le_cut(&cols, &vals, rhs, "conflict_clause");
        }
        conflicts.add_clause(lits);
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_root_reduced_cost_fixing(
    reduced: &MipProblem,
    map: &PresolveMap,
    lp: &mut LpProblem,
    reduced_costs: &[f64],
    basis: &Basis,
    exact_root_dual: ExactLpDual,
    orig_sense: ObjSense,
    inc_min_obj: f64,
    debug_sol: Option<&DebugSolution>,
) -> usize {
    let root_min_dual = exact_root_dual.to_min(orig_sense).value();
    // Add safety cushion so equal-objective optima are never cut off under paranoia mode.
    let gap = (inc_min_obj - root_min_dual) + 1e-4 * (1.0 + inc_min_obj.abs());
    if gap < 0.0 {
        return 0;
    }

    let mut fixed = 0usize;
    for j in 0..lp.num_cols {
        if !matches!(reduced.vars[j].var_type, VarType::Binary | VarType::Integer) {
            continue;
        }
        let d = reduced_costs[j];
        match basis.var_status[j] {
            VarStatus::AtLower if d > 1e-6 && lp.col_lb[j].is_finite() => {
                let new_ub = (lp.col_lb[j] + gap / d + 1e-6).floor();
                if new_ub < lp.col_ub[j] - 0.5 && new_ub >= lp.col_lb[j] - BOUND_TOL {
                    let orig_c = ColIdx(map.reduced_to_orig[j] as u32);
                    if let Some(dbg) = debug_sol {
                        dbg.check_var_bound(orig_c, lp.col_lb[j], new_ub, "root_rc_fix_ub");
                    }
                    lp.col_ub[j] = new_ub;
                    fixed += 1;
                }
            }
            VarStatus::AtUpper if d < -1e-6 && lp.col_ub[j].is_finite() => {
                let new_lb = (lp.col_ub[j] - gap / (-d) - 1e-6).ceil();
                if new_lb > lp.col_lb[j] + 0.5 && new_lb <= lp.col_ub[j] + BOUND_TOL {
                    let orig_c = ColIdx(map.reduced_to_orig[j] as u32);
                    if let Some(dbg) = debug_sol {
                        dbg.check_var_bound(orig_c, new_lb, lp.col_ub[j], "root_rc_fix_lb");
                    }
                    lp.col_lb[j] = new_lb;
                    fixed += 1;
                }
            }
            _ => {}
        }
    }
    fixed
}

#[allow(clippy::too_many_arguments)]
fn apply_local_reduced_cost_fixing(
    reduced: &MipProblem,
    node_lb: &mut [f64],
    node_ub: &mut [f64],
    reduced_costs: &[f64],
    basis: &Basis,
    exact_node_dual: ExactLpDual,
    orig_sense: ObjSense,
    inc_min_obj: f64,
    bound_changes: &mut Vec<BoundChange>,
) -> bool {
    let node_min_dual = exact_node_dual.to_min(orig_sense).value();
    let gap = (inc_min_obj - node_min_dual) + 1e-5 * (1.0 + inc_min_obj.abs());
    if gap < 0.0 {
        return false;
    }

    for j in 0..reduced.num_vars() {
        if !matches!(reduced.vars[j].var_type, VarType::Binary | VarType::Integer) {
            continue;
        }
        let d = reduced_costs[j];
        match basis.var_status[j] {
            VarStatus::AtLower if d > 1e-6 && node_lb[j].is_finite() => {
                let new_ub = (node_lb[j] + gap / d + 1e-6).floor();
                if new_ub < node_ub[j] - 0.5 {
                    if new_ub < node_lb[j] - BOUND_TOL {
                        return false;
                    }
                    node_ub[j] = new_ub;
                    bound_changes.push(BoundChange {
                        col: j as u32,
                        is_lower: false,
                        bound: new_ub,
                        from_rc_fix: true,
                    });
                }
            }
            VarStatus::AtUpper if d < -1e-6 && node_ub[j].is_finite() => {
                let new_lb = (node_ub[j] - gap / (-d) - 1e-6).ceil();
                if new_lb > node_lb[j] + 0.5 {
                    if new_lb > node_ub[j] + BOUND_TOL {
                        return false;
                    }
                    node_lb[j] = new_lb;
                    bound_changes.push(BoundChange {
                        col: j as u32,
                        is_lower: true,
                        bound: new_lb,
                        from_rc_fix: true,
                    });
                }
            }
            _ => {}
        }
    }
    true
}

fn compute_var_locks(lp: &LpProblem) -> (Vec<u32>, Vec<u32>) {
    let mut down = vec![0u32; lp.num_cols];
    let mut up = vec![0u32; lp.num_cols];
    for i in 0..lp.num_rows {
        let has_lhs = lp.row_lhs[i].is_finite();
        let has_rhs = lp.row_rhs[i].is_finite();
        for pos in lp.row_starts[i]..lp.row_starts[i + 1] {
            let j = lp.row_cols[pos];
            let a = lp.row_vals[pos];
            if a > 1e-12 {
                if has_rhs {
                    up[j] += 1;
                }
                if has_lhs {
                    down[j] += 1;
                }
            } else if a < -1e-12 {
                if has_rhs {
                    down[j] += 1;
                }
                if has_lhs {
                    up[j] += 1;
                }
            }
        }
    }
    (down, up)
}

fn is_integer_feasible(primal: &[f64], int_vars: &[usize]) -> bool {
    int_vars
        .iter()
        .all(|&j| (primal[j] - primal[j].round()).abs() <= INT_TOL)
}

const fn to_min_obj(sense: ObjSense, orig_obj: f64) -> f64 {
    match sense {
        ObjSense::Minimize => orig_obj,
        ObjSense::Maximize => -orig_obj,
    }
}

/// Returns `true` iff every feasible integer solution is guaranteed to have an integer objective value.
fn is_objective_integral(problem: &MipProblem) -> bool {
    if (problem.obj_offset - problem.obj_offset.round()).abs() > 1e-9 {
        return false;
    }
    for var in &problem.vars {
        if var.obj.abs() <= 1e-12 {
            continue;
        }
        if !matches!(var.var_type, VarType::Binary | VarType::Integer) {
            return false;
        }
        if (var.obj - var.obj.round()).abs() > 1e-9 {
            return false;
        }
    }
    true
}

/// Safely rounds up a minimization lower bound when the objective is provably integral.
fn round_min_dual(min_dual: f64, obj_is_integral: bool) -> f64 {
    if obj_is_integral && min_dual.is_finite() && min_dual.abs() < 1e14 {
        (min_dual - 1e-5).ceil()
    } else {
        min_dual
    }
}

/// Relaxation Enforced Neighborhood Search (RENS) Sub-MIP heuristic.
///
/// Fixes all integer variables already integral in `lp_primal`, restricts fractional integer
/// variables to `[floor(x*), ceil(x*)]`, presolves the resulting subproblem, and solves a
/// node-capped Sub-MIP. Works even before any primal incumbent exists.
#[allow(clippy::too_many_arguments)]
fn try_rens_submip(
    orig_problem: &MipProblem,
    reduced: &MipProblem,
    map: &PresolveMap,
    cur_lb: &[f64],
    cur_ub: &[f64],
    lp_primal: &[f64],
    max_nodes: u64,
    budget: Budget,
    seed: u64,
    toggles: &SolverToggles,
    lp_iters: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    if budget.remaining_secs() <= 0.03 || budget.lp_iters_exceeded(*lp_iters) {
        return None;
    }
    let n = reduced.num_vars();
    let mut sub_mip = reduced.clone();
    let mut fixed_cnt = 0usize;
    let mut int_cnt = 0usize;

    for j in 0..n {
        sub_mip.vars[j].lb = cur_lb[j];
        sub_mip.vars[j].ub = cur_ub[j];
        if !matches!(sub_mip.vars[j].var_type, VarType::Binary | VarType::Integer) {
            continue;
        }
        int_cnt += 1;
        let x = lp_primal[j];
        let r = x.round();
        if (x - r).abs() <= 1e-6 && r >= cur_lb[j] - 1e-9 && r <= cur_ub[j] + 1e-9 {
            sub_mip.vars[j].lb = r;
            sub_mip.vars[j].ub = r;
            fixed_cnt += 1;
        } else {
            let fl = x.floor().max(cur_lb[j]);
            let cl = x.ceil().min(cur_ub[j]);
            if fl <= cl + 1e-9 {
                sub_mip.vars[j].lb = fl;
                sub_mip.vars[j].ub = cl;
            }
        }
    }

    // Only worth solving as a RENS Sub-MIP when >= 35% of integer vars are fixed and >= 2 remain.
    if fixed_cnt * 100 < int_cnt * 35 || fixed_cnt + 2 > int_cnt {
        return None;
    }

    let sub_pre = presolve_mip_with_options(&sub_mip, None, budget, toggles);
    let cand_sub_sol = match sub_pre.status {
        PresolveStatus::Infeasible => return None,
        PresolveStatus::Solved => sub_pre.fixed_solution?,
        PresolveStatus::Reduced => {
            if sub_pre.reduced.num_vars() > 1_200 || sub_pre.reduced.num_rows() > 2_500 {
                return None;
            }
            let sub_cfg = SearchConfig {
                time_limit_s: budget.remaining_secs(),
                seed,
                threads: 1,
                verbose: false,
                enable_strong_branching: false,
                enable_heuristics: true,
                max_nodes: Some(max_nodes),
                allow_submip: false,
                toggles: toggles.clone(),
            };
            let sub_out = run_branch_and_bound(
                &sub_mip,
                &sub_pre.reduced,
                &sub_pre.map,
                &sub_pre.binary_conflicts,
                &sub_cfg,
                None,
                budget,
                Vec::new(),
                None,
            );
            *lp_iters += sub_out.lp_iters;
            sub_out.solution?
        }
    };

    let orig_sol = map.unmap_solution(&cand_sub_sol);
    verify_original_solution(orig_problem, &orig_sol).map(|obj| (obj, orig_sol))
}

/// Node-capped Sub-MIP Relaxation Induced Neighborhood Search (RINS):
/// fixes integer variables where the LP relaxation agrees with the current incumbent,
/// presolves the resulting small subproblem, and runs a bounded B&B search (`max_nodes`).
#[allow(clippy::too_many_arguments)]
fn try_rins_submip(
    orig_problem: &MipProblem,
    reduced: &MipProblem,
    map: &PresolveMap,
    cur_lb: &[f64],
    cur_ub: &[f64],
    lp_primal: &[f64],
    inc_orig_sol: &[f64],
    max_nodes: u64,
    budget: Budget,
    seed: u64,
    toggles: &SolverToggles,
    lp_iters: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    if budget.remaining_secs() <= 0.02 || budget.lp_iters_exceeded(*lp_iters) {
        return None;
    }
    let n = reduced.num_vars();
    let mut sub_mip = reduced.clone();
    for j in 0..n {
        sub_mip.vars[j].lb = cur_lb[j];
        sub_mip.vars[j].ub = cur_ub[j];
    }

    let mut int_vars: Vec<(usize, f64, f64)> = Vec::new(); // (col, inc_val, |lp - inc|)
    for j in 0..n {
        if !matches!(reduced.vars[j].var_type, VarType::Binary | VarType::Integer) {
            continue;
        }
        if (cur_ub[j] - cur_lb[j]) <= BOUND_TOL {
            continue;
        }
        let orig_j = map.reduced_to_orig[j];
        let inc_val = inc_orig_sol[orig_j].round();
        if inc_val >= cur_lb[j] - BOUND_TOL && inc_val <= cur_ub[j] + BOUND_TOL {
            int_vars.push((j, inc_val, (lp_primal[j] - inc_val).abs()));
        }
    }

    let int_cnt = int_vars.len();
    if int_cnt < 4 {
        return None;
    }

    let mut fixed_cnt = 0usize;
    for &(j, inc_val, diff) in &int_vars {
        if diff <= 1e-4 {
            sub_mip.vars[j].lb = inc_val;
            sub_mip.vars[j].ub = inc_val;
            fixed_cnt += 1;
        }
    }

    // If strict agreement fixed < 30% of integer vars, fix closest-agreeing vars up to 50% so sub-MIP is lean.
    let min_fix = (int_cnt * 3) / 10;
    if fixed_cnt < min_fix {
        int_vars.sort_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
        let target_fix = (int_cnt / 2).min(int_cnt.saturating_sub(2));
        for &(j, inc_val, diff) in &int_vars {
            if fixed_cnt >= target_fix || diff > 0.15 {
                break;
            }
            if (sub_mip.vars[j].ub - sub_mip.vars[j].lb) > BOUND_TOL {
                sub_mip.vars[j].lb = inc_val;
                sub_mip.vars[j].ub = inc_val;
                fixed_cnt += 1;
            }
        }
    }

    // Must leave at least 2 unfixed integer vars and fix at least 20% of integer vars.
    if fixed_cnt * 5 < int_cnt || fixed_cnt + 2 > int_cnt {
        return None;
    }

    let sub_pre = presolve_mip_with_options(&sub_mip, None, budget, toggles);
    let cand_sub_sol = match sub_pre.status {
        PresolveStatus::Infeasible => return None,
        PresolveStatus::Solved => sub_pre.fixed_solution?,
        PresolveStatus::Reduced => {
            if sub_pre.reduced.num_vars() > 700 || sub_pre.reduced.num_rows() > 1500 {
                return None;
            }
            let sub_cfg = SearchConfig {
                time_limit_s: budget.remaining_secs(),
                seed,
                threads: 1,
                verbose: false,
                enable_strong_branching: false,
                enable_heuristics: true,
                max_nodes: Some(max_nodes),
                allow_submip: false,
                toggles: toggles.clone(),
            };
            let sub_out = run_branch_and_bound(
                &sub_mip,
                &sub_pre.reduced,
                &sub_pre.map,
                &sub_pre.binary_conflicts,
                &sub_cfg,
                None,
                budget,
                Vec::new(),
                None,
            );
            *lp_iters += sub_out.lp_iters;
            sub_out.solution?
        }
    };

    let orig_sol = map.unmap_solution(&cand_sub_sol);
    verify_original_solution(orig_problem, &orig_sol).map(|obj| (obj, orig_sol))
}

fn gap_closed(inc_min_obj: f64, dual_min_bound: f64) -> bool {
    let diff = inc_min_obj - dual_min_bound;
    let tol = ABS_GAP_TOL.max(REL_GAP_TOL * inc_min_obj.abs().max(dual_min_bound.abs()));
    diff <= tol
}

/// Persistent worker state owned by each thread in deterministic batch-parallel B&B.
struct ParallelWorker {
    lp_solver: DualSimplexSolver,
    fbbt: FbbtWork,
    node_lb: Vec<f64>,
    node_ub: Vec<f64>,
}

struct BatchNodeOutcome {
    batch_idx: usize,
    node: SearchNode,
    result: WorkerNodeResult,
}

enum WorkerNodeResult {
    FbbtInfeasible,
    LpInfeasible {
        iters: u64,
        farkas_ray: Option<Vec<(usize, f64)>>,
        node_lb: Vec<f64>,
        node_ub: Vec<f64>,
    },
    Incomplete {
        iters: u64,
    },
    Optimal {
        iters: u64,
        node_lp_min_obj: f64,
        node_safe_min_dual: f64,
        primal: Vec<f64>,
        basis: Basis,
        extra_changes: Vec<BoundChange>,
        rc_infeasible: bool,
        int_orig_sol: Option<Vec<f64>>,
    },
}

/// Evaluates a single B&B node on a thread-private `ParallelWorker` (FBBT + Dual Simplex + RC fix).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn eval_node_on_worker(
    batch_idx: usize,
    node: SearchNode,
    worker: &mut ParallelWorker,
    reduced: &MipProblem,
    map: &PresolveMap,
    lp: &LpProblem,
    root_lb: &[f64],
    root_ub: &[f64],
    conflicts: &ConflictPool,
    int_vars: &[usize],
    orig_sense: ObjSense,
    obj_is_integral: bool,
    inc_min_snap: Option<f64>,
    lp_cfg: &LpConfig,
) -> BatchNodeOutcome {
    worker.node_lb.copy_from_slice(root_lb);
    worker.node_ub.copy_from_slice(root_ub);
    let mut bounds_ok = true;
    for bc in &node.bound_changes {
        let c = bc.col as usize;
        if bc.is_lower {
            worker.node_lb[c] = worker.node_lb[c].max(bc.bound);
        } else {
            worker.node_ub[c] = worker.node_ub[c].min(bc.bound);
        }
        if worker.node_lb[c] > worker.node_ub[c] + BOUND_TOL {
            bounds_ok = false;
            break;
        }
    }

    if !bounds_ok
        || !worker.fbbt.propagate_from_changes(
            reduced,
            lp,
            &mut worker.node_lb,
            &mut worker.node_ub,
            &node.bound_changes,
            conflicts,
        )
    {
        return BatchNodeOutcome {
            batch_idx,
            node,
            result: WorkerNodeResult::FbbtInfeasible,
        };
    }

    let mut lp_sol = worker.lp_solver.solve_with_bounds(
        &worker.node_lb,
        &worker.node_ub,
        node.basis.as_deref(),
        lp_cfg,
    );
    let mut iters = lp_sol.iters;

    if lp_sol.status == LpStatus::NumericalError {
        let retry_cfg = LpConfig {
            use_scaling: true,
            ..lp_cfg.clone()
        };
        lp_sol =
            worker
                .lp_solver
                .solve_with_bounds(&worker.node_lb, &worker.node_ub, None, &retry_cfg);
        iters += lp_sol.iters;
    }

    match lp_sol.status {
        LpStatus::Infeasible => BatchNodeOutcome {
            batch_idx,
            node,
            result: WorkerNodeResult::LpInfeasible {
                iters,
                farkas_ray: lp_sol.farkas_ray,
                node_lb: worker.node_lb.clone(),
                node_ub: worker.node_ub.clone(),
            },
        },
        LpStatus::TimeLimit
        | LpStatus::IterationLimit
        | LpStatus::NumericalError
        | LpStatus::Unbounded => BatchNodeOutcome {
            batch_idx,
            node,
            result: WorkerNodeResult::Incomplete { iters },
        },
        LpStatus::Optimal => {
            let node_lp_min_obj = to_min_obj(orig_sense, lp_sol.obj_value);
            let node_safe_min_dual = round_min_dual(
                lp_sol
                    .safe_dual_bound
                    .map_or(node.dual_bound, |orig_db| {
                        orig_db.to_min(orig_sense).value()
                    })
                    .max(node.dual_bound),
                obj_is_integral,
            );

            let int_orig_sol = if is_integer_feasible(&lp_sol.primal, int_vars) {
                let mut polished = lp_sol.primal.clone();
                polish_reduced_solution(reduced, &mut polished);
                Some(map.unmap_solution(&polished))
            } else {
                None
            };

            let mut extra_changes = node.bound_changes.clone();
            let mut rc_infeasible = false;
            if int_orig_sol.is_none()
                && let Some(best_min) = inc_min_snap
                && !gap_closed(best_min, node_safe_min_dual)
                && let Some(exact_node_dual) = lp_sol.safe_dual_bound
            {
                let rc_ok = apply_local_reduced_cost_fixing(
                    reduced,
                    &mut worker.node_lb,
                    &mut worker.node_ub,
                    &lp_sol.reduced_costs,
                    &lp_sol.basis,
                    exact_node_dual,
                    orig_sense,
                    best_min,
                    &mut extra_changes,
                );
                if !rc_ok {
                    rc_infeasible = true;
                }
            }

            BatchNodeOutcome {
                batch_idx,
                node,
                result: WorkerNodeResult::Optimal {
                    iters,
                    node_lp_min_obj,
                    node_safe_min_dual,
                    primal: lp_sol.primal,
                    basis: lp_sol.basis,
                    extra_changes,
                    rc_infeasible,
                    int_orig_sol,
                },
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::{ConstraintRow, RowSense, Variable};

    #[test]
    fn parallel_bnb_matches_single_thread_and_is_repeatable() {
        // Multi-node 0-1 knapsack/set-packing MILP requiring branching.
        let mut vars = Vec::new();
        let weights = [7.0, 6.0, 5.0, 5.0, 4.0, 4.0, 3.0, 3.0, 2.0, 2.0];
        let profits = [-11.0, -9.0, -8.0, -7.0, -6.0, -5.0, -4.0, -4.0, -3.0, -2.0];
        for (i, &profit) in profits.iter().enumerate() {
            vars.push(Variable {
                name: format!("x{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: profit,
            });
        }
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
                name: "cap2".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(3)],
                vals: vec![1.0, 1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "cap3".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: vec![ColIdx(4), ColIdx(5), ColIdx(6), ColIdx(7)],
                vals: vec![1.0, 1.0, 1.0, 1.0],
            },
        ];
        let prob = MipProblem::new(
            "par_test".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let pre =
            presolve_mip_with_options(&prob, None, Budget::unbounded(), &SolverToggles::default());
        assert_eq!(pre.status, PresolveStatus::Reduced);

        let run_with_threads = |threads: usize| {
            let cfg = SearchConfig {
                time_limit_s: 10.0,
                seed: 42,
                threads,
                verbose: false,
                enable_strong_branching: true,
                enable_heuristics: false,
                max_nodes: None,
                allow_submip: false,
                toggles: SolverToggles::default(),
            };
            run_branch_and_bound(
                &prob,
                &pre.reduced,
                &pre.map,
                &pre.binary_conflicts,
                &cfg,
                None,
                Budget::wall_clock(10.0),
                Vec::new(),
                None,
            )
        };

        let out1 = run_with_threads(1);
        let out4a = run_with_threads(4);
        let out4b = run_with_threads(4);

        assert_eq!(out1.status, SolveStatus::Optimal);
        assert_eq!(out4a.status, SolveStatus::Optimal);
        assert_eq!(out4b.status, SolveStatus::Optimal);
        assert!(
            (out1.primal_bound.unwrap_or(0.0) - out4a.primal_bound.unwrap_or(0.0)).abs() < 1e-6
        );
        // Deterministic repeatability at `--threads 4`:
        assert_eq!(out4a.nodes, out4b.nodes);
        assert_eq!(out4a.lp_iters, out4b.lp_iters);
        assert_eq!(out4a.primal_bound, out4b.primal_bound);
        assert_eq!(out4a.dual_bound, out4b.dual_bound);
    }
}
