//! Solver configuration and Factory v1 baseline stub solver.
//!
//! The stub solver is strictly sound:
//! - Detects trivial bound infeasibility (`lb > ub`, or empty integer interval `ceil(lb) > floor(ub)`).
//! - Computes a provably valid box-bound root dual bound when all objective-nonzero variables are bounded.
//! - Certifies optimality if all variables are fixed and all constraints are satisfied.
//! - Returns `TimeLimit` on nontrivial MILPs until the LP and branch-and-cut engines are implemented.

use crate::index::NodeId;
use crate::paranoia::DebugSolution;
use crate::problem::{MipProblem, ObjSense, RowSense, VarType};
use crate::stats::{PhaseTimings, SolveStats, SolveStatus, TraceEvent};
use std::time::Instant;

const BOUND_TOL: f64 = 1e-9;
const FEAS_TOL: f64 = 1e-6;

/// Runtime options passed from the CLI or library caller.
#[derive(Debug, Clone)]
pub struct SolveConfig {
    pub time_limit_s: f64,
    pub threads: usize,
    pub seed: u64,
    pub debug_solution: Option<DebugSolution>,
}

impl Default for SolveConfig {
    fn default() -> Self {
        Self {
            time_limit_s: 60.0,
            threads: 1,
            seed: 42,
            debug_solution: None,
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

/// Runs the MIP solver on `problem` with `config`.
#[must_use]
pub fn solve_mip(problem: &MipProblem, config: &SolveConfig) -> SolveOutput {
    let start = Instant::now();
    let mut trace = vec![TraceEvent::Start {
        instance: problem.name.clone(),
        num_vars: problem.num_vars(),
        num_rows: problem.num_rows(),
        seed: config.seed,
    }];

    let Some((eff_lb, eff_ub, all_fixed)) = tighten_var_domains(problem, config) else {
        return finish_output(
            problem,
            config,
            SolveStatus::Infeasible,
            None,
            None,
            None,
            start,
            trace,
        );
    };

    if has_infeasible_row_activity(problem, &eff_lb, &eff_ub) {
        return finish_output(
            problem,
            config,
            SolveStatus::Infeasible,
            None,
            None,
            None,
            start,
            trace,
        );
    }

    if all_fixed {
        return solve_all_fixed(problem, config, eff_lb, start, trace);
    }

    // Sound box-bound dual bound (valid for any feasible point in [eff_lb, eff_ub]).
    let dual_bound = compute_box_dual_bound(problem, &eff_lb, &eff_ub);
    if let Some(db) = dual_bound {
        trace.push(TraceEvent::RootBound {
            dual_bound: db,
            elapsed_s: start.elapsed().as_secs_f64(),
        });
    }

    finish_output(
        problem,
        config,
        SolveStatus::TimeLimit,
        None,
        dual_bound,
        None,
        start,
        trace,
    )
}

fn tighten_var_domains(
    problem: &MipProblem,
    config: &SolveConfig,
) -> Option<(Vec<f64>, Vec<f64>, bool)> {
    let mut eff_lb = Vec::with_capacity(problem.num_vars());
    let mut eff_ub = Vec::with_capacity(problem.num_vars());
    let mut all_fixed = true;

    for (idx, var) in problem.vars.iter().enumerate() {
        let (lb, ub) = match var.var_type {
            VarType::Continuous => (var.lb, var.ub),
            VarType::Binary => (var.lb.max(0.0).ceil(), var.ub.min(1.0).floor()),
            VarType::Integer => {
                let l = if var.lb.is_finite() {
                    (var.lb - BOUND_TOL).ceil()
                } else {
                    var.lb
                };
                let u = if var.ub.is_finite() {
                    (var.ub + BOUND_TOL).floor()
                } else {
                    var.ub
                };
                (l, u)
            }
        };

        if lb > ub + BOUND_TOL {
            return None;
        }
        if let Some(dbg) = &config.debug_solution {
            dbg.check_var_bound(crate::ColIdx(idx as u32), lb, ub, "domain_tightening");
        }
        if (ub - lb).abs() > BOUND_TOL {
            all_fixed = false;
        }
        eff_lb.push(lb);
        eff_ub.push(ub);
    }

    Some((eff_lb, eff_ub, all_fixed))
}

fn has_infeasible_row_activity(problem: &MipProblem, eff_lb: &[f64], eff_ub: &[f64]) -> bool {
    problem.rows.iter().any(|row| {
        if row.sense == RowSense::Free {
            return false;
        }
        let (min_act, max_act) = row_activity_bounds(&row.cols, &row.vals, eff_lb, eff_ub);
        min_act > row.rhs + FEAS_TOL || max_act < row.lhs - FEAS_TOL
    })
}

fn solve_all_fixed(
    problem: &MipProblem,
    config: &SolveConfig,
    eff_lb: Vec<f64>,
    start: Instant,
    mut trace: Vec<TraceEvent>,
) -> SolveOutput {
    let feasible = problem.rows.iter().all(|row| {
        if row.sense == RowSense::Free {
            return true;
        }
        let act: f64 = row
            .cols
            .iter()
            .zip(row.vals.iter())
            .map(|(&c, &a)| a * eff_lb[c.as_usize()])
            .sum();
        act >= row.lhs - FEAS_TOL && act <= row.rhs + FEAS_TOL
    });

    if feasible {
        let obj = problem.eval_obj(&eff_lb);
        trace.push(TraceEvent::Incumbent {
            node: NodeId(0),
            primal_bound: obj,
            elapsed_s: start.elapsed().as_secs_f64(),
        });
        finish_output(
            problem,
            config,
            SolveStatus::Optimal,
            Some(obj),
            Some(obj),
            Some(Solution {
                obj_value: obj,
                values: eff_lb,
            }),
            start,
            trace,
        )
    } else {
        finish_output(
            problem,
            config,
            SolveStatus::Infeasible,
            None,
            None,
            None,
            start,
            trace,
        )
    }
}

fn row_activity_bounds(cols: &[crate::ColIdx], vals: &[f64], lb: &[f64], ub: &[f64]) -> (f64, f64) {
    let mut min_act = 0.0_f64;
    let mut max_act = 0.0_f64;
    for (&c, &a) in cols.iter().zip(vals.iter()) {
        let l = lb[c.as_usize()];
        let u = ub[c.as_usize()];
        if a > 0.0 {
            min_act += a * l;
            max_act += a * u;
        } else if a < 0.0 {
            min_act += a * u;
            max_act += a * l;
        }
    }
    (min_act, max_act)
}

fn compute_box_dual_bound(problem: &MipProblem, lb: &[f64], ub: &[f64]) -> Option<f64> {
    let mut bound = problem.obj_offset;
    for (idx, var) in problem.vars.iter().enumerate() {
        let c = var.obj;
        if c == 0.0 {
            continue;
        }
        let contrib = match problem.obj_sense {
            ObjSense::Minimize => {
                if c > 0.0 {
                    c * lb[idx]
                } else {
                    c * ub[idx]
                }
            }
            ObjSense::Maximize => {
                if c > 0.0 {
                    c * ub[idx]
                } else {
                    c * lb[idx]
                }
            }
        };
        if !contrib.is_finite() {
            return None;
        }
        bound += contrib;
    }
    Some(bound)
}

#[allow(clippy::too_many_arguments)]
fn finish_output(
    problem: &MipProblem,
    config: &SolveConfig,
    status: SolveStatus,
    primal_bound: Option<f64>,
    dual_bound: Option<f64>,
    solution: Option<Solution>,
    start: Instant,
    mut trace: Vec<TraceEvent>,
) -> SolveOutput {
    let elapsed = start.elapsed().as_secs_f64();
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

    SolveOutput {
        stats: SolveStats {
            solver: "solver".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            instance: problem.name.clone(),
            status,
            primal_bound,
            dual_bound,
            gap_pct,
            nodes: 0,
            lp_iters: 0,
            cuts_applied: 0,
            wall_time_s: elapsed,
            seed: config.seed,
            threads: config.threads,
            phases: PhaseTimings {
                presolve_s: elapsed,
                ..PhaseTimings::default()
            },
        },
        solution,
        trace,
    }
}
