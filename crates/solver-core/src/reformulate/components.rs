//! Exact connected-component MILP decomposition.
//!
//! Splits a presolved MILP whose constraint-variable bipartite graph has multiple disconnected
//! blocks into independent subproblems, solves them smallest-first with strict budget sharing,
//! and combines bounds, statuses, and primal solutions with full mathematical soundness.

use crate::budget::{Budget, Timer};
use crate::index::{ColIdx, NodeId};
use crate::paranoia::DebugSolution;
use crate::presolve::PresolveOutput;
use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
use crate::reformulate::lattice::{
    compute_box_dual_bound, detect_exact_obj_lattice, from_min_val, gap_closed_min,
    round_min_dual_to_lattice, to_min_val,
};
use crate::search::heuristics::verify_original_solution;
use crate::solve::{Solution, SolveConfig, SolveOutput};
use crate::stats::{PhaseTimings, SolveStatus, TraceEvent};
use crate::types::VerifiedOutcome;
use std::collections::BTreeMap;

const FEAS_TOL: f64 = 1e-6;

/// One non-trivial connected component extracted from a presolved MILP.
#[derive(Debug, Clone)]
pub struct ComponentSubproblem {
    /// Self-contained subproblem with `obj_offset = 0.0` and original `obj_sense`.
    pub model: MipProblem,
    /// Mapping from local column index `0..model.num_vars()` to source variable index.
    pub orig_vars: Vec<usize>,
    /// Source row indices belonging to this component.
    pub orig_rows: Vec<usize>,
}

/// Closed-form solution for a singleton variable appearing in zero active constraints.
#[derive(Debug, Clone, Copy)]
pub struct TrivialVar {
    pub orig_var: usize,
    /// Optimal value (or a finite feasible witness when `unbounded` is `true`).
    pub optimal_val: f64,
    /// Contribution `obj * optimal_val` (finite when `!unbounded`).
    pub obj_contrib: f64,
    pub unbounded: bool,
}

/// Result of attempting exact connected-component decomposition on a MILP.
#[derive(Debug, Clone)]
pub enum ComponentDecomposition {
    /// Fewer than two connected components; solve monolithic model directly.
    Unchanged,
    /// An empty active constraint or contradictory variable bounds proved infeasibility.
    Infeasible,
    /// Problem partitioned into independent subproblems and/or closed-form singletons.
    Decomposed {
        components: Vec<ComponentSubproblem>,
        trivial: Vec<TrivialVar>,
        obj_offset: f64,
    },
}

fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn uf_union(parent: &mut [usize], a: usize, b: usize) {
    let (ra, rb) = (uf_find(parent, a), uf_find(parent, b));
    if ra < rb {
        parent[rb] = ra;
    } else if rb < ra {
        parent[ra] = rb;
    }
}

/// Partitions `problem` into exact variable- and constraint-disjoint connected components.
#[must_use]
pub fn decompose_connected_components(problem: &MipProblem) -> ComponentDecomposition {
    let n_vars = problem.num_vars();
    if n_vars < 2 {
        return ComponentDecomposition::Unchanged;
    }

    for var in &problem.vars {
        let (lb, ub) = effective_bounds(var);
        if lb > ub + FEAS_TOL {
            return ComponentDecomposition::Infeasible;
        }
    }

    let mut parent: Vec<usize> = (0..n_vars).collect();
    let mut active_rows: Vec<(usize, usize)> = Vec::new();
    for (r_idx, row) in problem.rows.iter().enumerate() {
        if row.sense == RowSense::Free {
            continue;
        }
        let mut first_col: Option<usize> = None;
        for (&col, &val) in row.cols.iter().zip(row.vals.iter()) {
            if val == 0.0 {
                continue;
            }
            let c = col.as_usize();
            if let Some(f) = first_col {
                uf_union(&mut parent, f, c);
            } else {
                first_col = Some(c);
            }
        }
        if let Some(rep) = first_col {
            active_rows.push((r_idx, rep));
        } else if (row.lhs.is_finite() && 0.0 < row.lhs - FEAS_TOL)
            || (row.rhs.is_finite() && 0.0 > row.rhs + FEAS_TOL)
        {
            return ComponentDecomposition::Infeasible;
        }
    }

    let mut comp_vars: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for j in 0..n_vars {
        comp_vars
            .entry(uf_find(&mut parent, j))
            .or_default()
            .push(j);
    }
    if comp_vars.len() < 2 {
        return ComponentDecomposition::Unchanged;
    }

    let mut comp_rows: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (r_idx, rep) in active_rows {
        comp_rows
            .entry(uf_find(&mut parent, rep))
            .or_default()
            .push(r_idx);
    }

    let mut components = Vec::new();
    let mut trivial = Vec::new();
    let mut var_to_local = vec![0usize; n_vars];
    for (root, vars) in comp_vars {
        let rows = comp_rows.remove(&root).unwrap_or_default();
        if vars.len() == 1 && rows.is_empty() {
            let v = vars[0];
            let Some(tv) = solve_trivial_var(v, &problem.vars[v], problem.obj_sense) else {
                return ComponentDecomposition::Infeasible;
            };
            trivial.push(tv);
        } else {
            components.push(build_component_subproblem(
                problem,
                components.len(),
                vars,
                rows,
                &mut var_to_local,
            ));
        }
    }

    ComponentDecomposition::Decomposed {
        components,
        trivial,
        obj_offset: problem.obj_offset,
    }
}

fn effective_bounds(var: &Variable) -> (f64, f64) {
    match var.var_type {
        VarType::Continuous => (var.lb, var.ub),
        VarType::Binary => (
            (var.lb.max(0.0) - FEAS_TOL).ceil(),
            (var.ub.min(1.0) + FEAS_TOL).floor(),
        ),
        VarType::Integer => (
            if var.lb.is_finite() {
                (var.lb - FEAS_TOL).ceil()
            } else {
                var.lb
            },
            if var.ub.is_finite() {
                (var.ub + FEAS_TOL).floor()
            } else {
                var.ub
            },
        ),
    }
}

fn solve_trivial_var(orig_var: usize, var: &Variable, sense: ObjSense) -> Option<TrivialVar> {
    let (lb, ub) = effective_bounds(var);
    if lb > ub + FEAS_TOL {
        return None;
    }
    let min_c = to_min_val(sense, var.obj);
    let (optimal_val, unbounded) = if min_c > 0.0 {
        if lb.is_finite() {
            (lb, false)
        } else {
            (if ub.is_finite() { ub.min(0.0) } else { 0.0 }, true)
        }
    } else if min_c < 0.0 {
        if ub.is_finite() {
            (ub, false)
        } else {
            (if lb.is_finite() { lb.max(0.0) } else { 0.0 }, true)
        }
    } else {
        let val = if lb <= 0.0 && 0.0 <= ub {
            0.0
        } else if lb.is_finite() {
            lb
        } else {
            ub
        };
        (val, false)
    };
    let obj_contrib = if var.obj == 0.0 {
        0.0
    } else {
        var.obj * optimal_val
    };
    Some(TrivialVar {
        orig_var,
        optimal_val,
        obj_contrib,
        unbounded,
    })
}

fn build_component_subproblem(
    problem: &MipProblem,
    comp_idx: usize,
    orig_vars: Vec<usize>,
    orig_rows: Vec<usize>,
    var_to_local: &mut [usize],
) -> ComponentSubproblem {
    let mut sub_vars = Vec::with_capacity(orig_vars.len());
    for (local_idx, &orig_j) in orig_vars.iter().enumerate() {
        var_to_local[orig_j] = local_idx;
        sub_vars.push(problem.vars[orig_j].clone());
    }
    let mut sub_rows = Vec::with_capacity(orig_rows.len());
    for &orig_r in &orig_rows {
        let row = &problem.rows[orig_r];
        let mut cols = Vec::with_capacity(row.cols.len());
        let mut vals = Vec::with_capacity(row.vals.len());
        for (&c, &v) in row.cols.iter().zip(row.vals.iter()) {
            if v != 0.0 {
                cols.push(ColIdx(var_to_local[c.as_usize()] as u32));
                vals.push(v);
            }
        }
        sub_rows.push(ConstraintRow {
            name: row.name.clone(),
            sense: row.sense,
            lhs: row.lhs,
            rhs: row.rhs,
            cols,
            vals,
        });
    }
    let model = MipProblem::new(
        format!("{}_comp{comp_idx}", problem.name),
        problem.obj_name.clone(),
        problem.obj_sense,
        0.0,
        sub_vars,
        sub_rows,
    );
    ComponentSubproblem {
        model,
        orig_vars,
        orig_rows,
    }
}

/// Aggregated result returned by [`solve_decomposed_components`].
#[derive(Debug, Clone)]
pub(crate) struct ComponentSolveResult {
    pub(crate) outcome: VerifiedOutcome,
    pub(crate) nodes: u64,
    pub(crate) lp_iters: u64,
    pub(crate) cuts_applied: u64,
    pub(crate) phases: PhaseTimings,
}

#[derive(Debug, Clone)]
struct CompOutcome {
    status: SolveStatus,
    dual_bound: Option<f64>,
    solution: Option<Vec<f64>>,
}

/// Parameters forwarded from `solve.rs` into [`solve_decomposed_components`].
pub(crate) struct ComponentSolveEnv<'a> {
    pub(crate) orig_problem: &'a MipProblem,
    pub(crate) pre: &'a PresolveOutput,
    pub(crate) config: &'a SolveConfig,
    pub(crate) budget: Budget,
    pub(crate) solve_timer: Timer,
    pub(crate) presolve_s: f64,
}

/// Decomposes `env.pre.reduced` into connected components and solves them via `solve_sub`.
///
/// Returns `None` when the problem has fewer than two connected components.
pub(crate) fn solve_decomposed_components<F>(
    env: &ComponentSolveEnv<'_>,
    trace: &mut Vec<TraceEvent>,
    mut solve_sub: F,
) -> Option<ComponentSolveResult>
where
    F: FnMut(&MipProblem, &SolveConfig) -> SolveOutput,
{
    let (mut components, trivial, obj_offset) = match decompose_connected_components(
        &env.pre.reduced,
    ) {
        ComponentDecomposition::Unchanged => return None,
        ComponentDecomposition::Infeasible => {
            #[cfg(feature = "paranoia")]
            assert!(
                env.config.debug_solution.is_none(),
                "PARANOIA: component decomposition declared problem infeasible while debug_solution exists"
            );
            return Some(ComponentSolveResult {
                outcome: VerifiedOutcome::new(
                    env.orig_problem.obj_sense,
                    SolveStatus::Infeasible,
                    None,
                    None,
                    None,
                ),
                nodes: 0,
                lp_iters: 0,
                cuts_applied: 0,
                phases: PhaseTimings {
                    presolve_s: env.presolve_s,
                    ..PhaseTimings::default()
                },
            });
        }
        ComponentDecomposition::Decomposed {
            components,
            trivial,
            obj_offset,
        } => (components, trivial, obj_offset),
    };

    components.sort_by_key(|c| {
        (
            c.model.num_vars() + c.model.num_rows(),
            c.orig_vars.first().copied().unwrap_or(0),
        )
    });

    let (outcomes, nodes, lp_iters, cuts_applied, phases) =
        run_components_loop(env, &components, &mut solve_sub);
    let combined = combine_component_outcomes(env, &components, &trivial, obj_offset, &outcomes);
    let elapsed = env.solve_timer.elapsed_s();
    if let Some(d) = combined.dual_bound() {
        trace.push(TraceEvent::RootBound {
            dual_bound: d,
            elapsed_s: elapsed,
        });
    }
    if let Some(p) = combined.primal_bound() {
        trace.push(TraceEvent::Incumbent {
            node: NodeId(0),
            primal_bound: p,
            elapsed_s: elapsed,
        });
    }
    Some(ComponentSolveResult {
        outcome: combined,
        nodes,
        lp_iters,
        cuts_applied,
        phases,
    })
}

fn run_components_loop<F>(
    env: &ComponentSolveEnv<'_>,
    components: &[ComponentSubproblem],
    solve_sub: &mut F,
) -> (Vec<CompOutcome>, u64, u64, u64, PhaseTimings)
where
    F: FnMut(&MipProblem, &SolveConfig) -> SolveOutput,
{
    let pre_dbg = env
        .config
        .debug_solution
        .as_ref()
        .map(|d| d.project(&env.pre.map.reduced_to_orig));
    let mut nodes = 0u64;
    let mut lp_iters = 0u64;
    let mut cuts_applied = 0u64;
    let mut phases = PhaseTimings {
        presolve_s: env.presolve_s,
        ..PhaseTimings::default()
    };
    let mut outcomes = Vec::with_capacity(components.len());
    for (idx, comp) in components.iter().enumerate() {
        let comp_dbg = pre_dbg.as_ref().map(|d| d.project(&comp.orig_vars));
        let outcome = match build_component_config(
            env.config,
            env.budget,
            components.len() - idx,
            nodes,
            lp_iters,
            comp_dbg,
        ) {
            Ok(sub_cfg) => {
                let sub_out = solve_sub(&comp.model, &sub_cfg);
                nodes = nodes.saturating_add(sub_out.stats.nodes);
                lp_iters = lp_iters.saturating_add(sub_out.stats.lp_iters);
                cuts_applied = cuts_applied.saturating_add(sub_out.stats.cuts_applied);
                add_phases(&mut phases, &sub_out.stats.phases);
                CompOutcome {
                    status: sub_out.stats.status,
                    dual_bound: sub_out.stats.dual_bound,
                    solution: sub_out.solution.map(|s| s.values),
                }
            }
            Err(status) => {
                let lb: Vec<f64> = comp.model.vars.iter().map(|v| v.lb).collect();
                let ub: Vec<f64> = comp.model.vars.iter().map(|v| v.ub).collect();
                CompOutcome {
                    status,
                    dual_bound: compute_box_dual_bound(&comp.model, &lb, &ub),
                    solution: None,
                }
            }
        };
        let is_infeas = outcome.status == SolveStatus::Infeasible;
        outcomes.push(outcome);
        if is_infeas {
            break;
        }
    }
    (outcomes, nodes, lp_iters, cuts_applied, phases)
}

fn build_component_config(
    config: &SolveConfig,
    budget: Budget,
    rem_count: usize,
    used_nodes: u64,
    used_lp_iters: u64,
    comp_dbg: Option<DebugSolution>,
) -> Result<SolveConfig, SolveStatus> {
    let time_limit_s = if config.deterministic {
        config.time_limit_s
    } else {
        let rem = budget.remaining_secs();
        if rem <= 0.0 {
            return Err(SolveStatus::TimeLimit);
        }
        if rem_count <= 1 {
            rem
        } else {
            (rem / rem_count as f64).max(rem.min(0.25))
        }
    };
    let node_limit = split_work_limit(
        config.node_limit,
        used_nodes,
        rem_count,
        SolveStatus::NodeLimit,
    )?;
    let lp_iter_limit = split_work_limit(
        config.lp_iter_limit,
        used_lp_iters,
        rem_count,
        SolveStatus::IterationLimit,
    )?;
    Ok(SolveConfig {
        time_limit_s,
        threads: config.threads,
        seed: config.seed,
        deterministic: config.deterministic,
        node_limit,
        lp_iter_limit,
        debug_solution: comp_dbg,
        verbose: config.verbose,
        toggles: config.toggles.clone(),
    })
}

fn split_work_limit(
    limit: Option<u64>,
    used: u64,
    rem_count: usize,
    exhausted: SolveStatus,
) -> Result<Option<u64>, SolveStatus> {
    let Some(lim) = limit else {
        return Ok(None);
    };
    let rem = lim.saturating_sub(used);
    if rem == 0 {
        return Err(exhausted);
    }
    let share = if rem_count <= 1 {
        rem
    } else {
        (rem / rem_count as u64).max(1)
    };
    Ok(Some(share))
}

fn combine_component_outcomes(
    env: &ComponentSolveEnv<'_>,
    components: &[ComponentSubproblem],
    trivial: &[TrivialVar],
    obj_offset: f64,
    outcomes: &[CompOutcome],
) -> VerifiedOutcome {
    let sense = env.orig_problem.obj_sense;
    if outcomes.iter().any(|o| o.status == SolveStatus::Infeasible) {
        #[cfg(feature = "paranoia")]
        assert!(
            env.config.debug_solution.is_none(),
            "PARANOIA: connected component declared infeasible while debug_solution exists"
        );
        return VerifiedOutcome::new(sense, SolveStatus::Infeasible, None, None, None);
    }

    let any_unbounded = trivial.iter().any(|t| t.unbounded)
        || outcomes.iter().any(|o| o.status == SolveStatus::Unbounded);
    if any_unbounded {
        let all_feasible = outcomes.len() == components.len()
            && outcomes
                .iter()
                .all(|o| o.status == SolveStatus::Unbounded || o.solution.is_some());
        let st = if all_feasible {
            SolveStatus::Unbounded
        } else {
            limiting_status(outcomes)
        };
        return VerifiedOutcome::new(sense, st, None, None, None);
    }

    let combined_dual = combine_dual_bounds(env, trivial, obj_offset, outcomes);
    let verified_sol = assemble_and_verify_solution(env, components, trivial, outcomes);
    let primal_bound = verified_sol.as_ref().map(|s| s.obj_value);

    let all_optimal = outcomes.len() == components.len()
        && outcomes.iter().all(|o| o.status == SolveStatus::Optimal);
    let can_claim_opt = matches!((primal_bound, combined_dual), (Some(p), Some(d)) if {
        let tol = 1e-4 * (1.0 + p.abs().max(d.abs()));
        let ok = match sense {
            ObjSense::Minimize => d <= p + tol && (p - d).abs() <= tol,
            ObjSense::Maximize => d >= p - tol && (d - p).abs() <= tol,
        };
        ok && (all_optimal || gap_closed_min(to_min_val(sense, p), to_min_val(sense, d)))
    });
    let status = if can_claim_opt {
        SolveStatus::Optimal
    } else if all_optimal {
        SolveStatus::Unknown
    } else {
        limiting_status(outcomes)
    };

    VerifiedOutcome::new(sense, status, primal_bound, combined_dual, verified_sol)
}

fn combine_dual_bounds(
    env: &ComponentSolveEnv<'_>,
    trivial: &[TrivialVar],
    obj_offset: f64,
    outcomes: &[CompOutcome],
) -> Option<f64> {
    let mut sum = obj_offset;
    for tv in trivial {
        if tv.unbounded || !tv.obj_contrib.is_finite() {
            return None;
        }
        sum += tv.obj_contrib;
    }
    for out in outcomes {
        sum += out.dual_bound?;
    }
    if !sum.is_finite() {
        return None;
    }
    let sense = env.orig_problem.obj_sense;
    let min_dual = round_min_dual_to_lattice(
        to_min_val(sense, sum),
        detect_exact_obj_lattice(&env.pre.reduced),
    );
    if let Some(dbg) = env.config.debug_solution.as_ref() {
        dbg.check_min_dual(env.orig_problem, min_dual, "components_combined_dual");
    }
    Some(from_min_val(sense, min_dual))
}

fn assemble_and_verify_solution(
    env: &ComponentSolveEnv<'_>,
    components: &[ComponentSubproblem],
    trivial: &[TrivialVar],
    outcomes: &[CompOutcome],
) -> Option<Solution> {
    if outcomes.len() != components.len() {
        return None;
    }
    let mut pre_vals = vec![0.0_f64; env.pre.reduced.num_vars()];
    for tv in trivial {
        pre_vals[tv.orig_var] = tv.optimal_val;
    }
    for (comp, out) in components.iter().zip(outcomes.iter()) {
        let sub_vals = out.solution.as_ref()?;
        if sub_vals.len() != comp.orig_vars.len() {
            return None;
        }
        for (&orig_j, &val) in comp.orig_vars.iter().zip(sub_vals.iter()) {
            pre_vals[orig_j] = val;
        }
    }
    let orig_vals = env.pre.map.unmap_solution(&pre_vals);
    let obj_value = verify_original_solution(env.orig_problem, &orig_vals)?;
    Some(Solution {
        obj_value,
        values: orig_vals,
    })
}

fn limiting_status(outcomes: &[CompOutcome]) -> SolveStatus {
    [
        SolveStatus::Unknown,
        SolveStatus::TimeLimit,
        SolveStatus::NodeLimit,
        SolveStatus::IterationLimit,
    ]
    .into_iter()
    .find(|&s| outcomes.iter().any(|o| o.status == s))
    .unwrap_or(SolveStatus::Unknown)
}

fn add_phases(dst: &mut PhaseTimings, src: &PhaseTimings) {
    dst.presolve_s += src.presolve_s;
    dst.root_lp_s += src.root_lp_s;
    dst.cuts_s += src.cuts_s;
    dst.heuristics_s += src.heuristics_s;
    dst.search_s += src.search_s;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reformulate::lattice::ObjLattice;
    use crate::solve::{SolveConfig, solve_mip};
    use crate::toggles::{Component, SolverToggles};

    fn mk_var(name: &str, var_type: VarType, lb: f64, ub: f64, obj: f64) -> Variable {
        Variable {
            name: name.to_string(),
            var_type,
            lb,
            ub,
            obj,
        }
    }

    fn mk_row(
        name: &str,
        sense: RowSense,
        lhs: f64,
        rhs: f64,
        cols: &[usize],
        vals: &[f64],
    ) -> ConstraintRow {
        ConstraintRow {
            name: name.to_string(),
            sense,
            lhs,
            rhs,
            cols: cols.iter().map(|&c| ColIdx(c as u32)).collect(),
            vals: vals.to_vec(),
        }
    }

    /// Three disconnected blocks (mixed binary, integer, continuous) with nonzero `obj_offset`.
    fn build_three_block_mip(sense: ObjSense) -> (MipProblem, Vec<f64>, f64) {
        let s = if sense == ObjSense::Minimize {
            1.0
        } else {
            -1.0
        };
        let vars = vec![
            mk_var("x0", VarType::Integer, 0.0, 2.0, 3.0 * s),
            mk_var("x1", VarType::Integer, 0.0, 2.0, 5.0 * s),
            mk_var("b0", VarType::Binary, 0.0, 1.0, 4.0 * s),
            mk_var("y1", VarType::Continuous, 0.0, 2.0, 2.0 * s),
            mk_var("z0", VarType::Binary, 0.0, 1.0, 10.0 * s),
            mk_var("z1", VarType::Binary, 0.0, 1.0, 15.0 * s),
        ];
        let rows = vec![
            mk_row("r0", RowSense::Ge, 5.0, f64::INFINITY, &[0, 1], &[2.0, 3.0]),
            mk_row("r1", RowSense::Ge, 2.5, f64::INFINITY, &[2, 3], &[1.0, 1.0]),
            mk_row("r2", RowSense::Ge, 3.0, f64::INFINITY, &[4, 5], &[2.0, 2.0]),
        ];
        let prob = MipProblem::new(
            "three_blocks".to_string(),
            "obj".to_string(),
            sense,
            7.25,
            vars,
            rows,
        );
        let opt_sol = vec![1.0, 1.0, 1.0, 1.5, 1.0, 1.0];
        let opt_obj = prob.eval_obj(&opt_sol);
        (prob, opt_sol, opt_obj)
    }

    #[test]
    fn three_disconnected_blocks_min_and_max_match_monolithic_and_paranoia() {
        for sense in [ObjSense::Minimize, ObjSense::Maximize] {
            let (prob, opt_sol, opt_obj) = build_three_block_mip(sense);
            let decomp = decompose_connected_components(&prob);
            assert!(matches!(decomp, ComponentDecomposition::Decomposed { .. }));
            if let ComponentDecomposition::Decomposed {
                components,
                trivial,
                ..
            } = decomp
            {
                assert_eq!(components.len(), 3);
                assert!(trivial.is_empty());
            }

            let dbg = DebugSolution::new(opt_sol.clone(), 1e-6);
            let cfg_comp = SolveConfig {
                time_limit_s: 10.0,
                debug_solution: Some(dbg.clone()),
                ..SolveConfig::default()
            };
            let out_comp = solve_mip(&prob, &cfg_comp);
            assert_eq!(out_comp.stats.status, SolveStatus::Optimal);
            let p_comp = out_comp.stats.primal_bound.unwrap_or(f64::NAN);
            assert!((p_comp - opt_obj).abs() < 1e-6);
            assert!(out_comp.solution.is_some());
            if let Some(s) = out_comp.solution.as_ref() {
                assert!(verify_original_solution(&prob, &s.values).is_some());
            }

            let mut no_comp = SolverToggles::default();
            no_comp.disable(Component::ConnectedComponents);
            let cfg_mono = SolveConfig {
                time_limit_s: 10.0,
                debug_solution: Some(dbg),
                toggles: no_comp,
                ..SolveConfig::default()
            };
            let out_mono = solve_mip(&prob, &cfg_mono);
            assert_eq!(out_mono.stats.status, SolveStatus::Optimal);
            let p_mono = out_mono.stats.primal_bound.unwrap_or(f64::NAN);
            assert!((p_comp - p_mono).abs() < 1e-6);
        }
    }

    #[test]
    fn unbounded_plus_infeasible_component_must_return_infeasible() {
        let vars = vec![
            mk_var("x0", VarType::Integer, 0.0, f64::INFINITY, -1.0),
            mk_var("x1", VarType::Integer, 0.0, f64::INFINITY, -1.0),
            mk_var("z0", VarType::Binary, 0.0, 1.0, 1.0),
            mk_var("z1", VarType::Binary, 0.0, 1.0, 1.0),
        ];
        let rows = vec![
            mk_row(
                "unb_row",
                RowSense::Ge,
                0.0,
                f64::INFINITY,
                &[0, 1],
                &[1.0, -1.0],
            ),
            mk_row("inf_row", RowSense::Eq, 1.0, 1.0, &[2, 3], &[2.0, 2.0]),
        ];
        let prob = MipProblem::new(
            "unb_plus_inf".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        assert!(matches!(
            decompose_connected_components(&prob),
            ComponentDecomposition::Decomposed { .. }
        ));

        let out = solve_mip(&prob, &SolveConfig::default());
        assert_eq!(out.stats.status, SolveStatus::Infeasible);
        assert!(out.solution.is_none());
    }

    #[test]
    fn unbounded_plus_unsolved_component_must_not_return_unbounded() {
        let vars = vec![
            mk_var("u0", VarType::Integer, 0.0, f64::INFINITY, -1.0),
            mk_var("u1", VarType::Integer, 0.0, f64::INFINITY, -1.0),
            mk_var("y0", VarType::Binary, 0.0, 1.0, 1.0),
            mk_var("y1", VarType::Binary, 0.0, 1.0, 1.0),
        ];
        let rows = vec![
            mk_row(
                "r_unb",
                RowSense::Ge,
                0.0,
                f64::INFINITY,
                &[0, 1],
                &[1.0, 1.0],
            ),
            mk_row("r_hard", RowSense::Eq, 1.0, 1.0, &[2, 3], &[2.0, 2.0]),
        ];
        let prob = MipProblem::new(
            "unb_plus_timeout".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let pre = crate::presolve::PresolveOutput {
            status: crate::presolve::PresolveStatus::Reduced,
            reduced: prob.clone(),
            map: crate::presolve::PresolveMap {
                orig_num_vars: prob.num_vars(),
                reduced_to_orig: (0..prob.num_vars()).collect(),
                fixed_values: vec![None; prob.num_vars()],
                postsolve_ops: Vec::new(),
            },
            orig_lb: vec![0.0; 4],
            orig_ub: vec![f64::INFINITY, f64::INFINITY, 1.0, 1.0],
            fixed_solution: None,
            stats: crate::presolve::PresolveStats::default(),
            binary_conflicts: Vec::new(),
        };
        let cfg = SolveConfig::default();
        let env = ComponentSolveEnv {
            orig_problem: &prob,
            pre: &pre,
            config: &cfg,
            budget: Budget::unbounded(),
            solve_timer: Timer::start(),
            presolve_s: 0.0,
        };
        let mut trace = Vec::new();
        let res = solve_decomposed_components(&env, &mut trace, |sub, _| {
            let status = if sub.vars[0].name.starts_with('u') {
                SolveStatus::Unbounded
            } else {
                SolveStatus::TimeLimit
            };
            SolveOutput {
                stats: crate::stats::SolveStats {
                    solver: "test".to_string(),
                    version: "0".to_string(),
                    instance: sub.name.clone(),
                    status,
                    primal_bound: None,
                    dual_bound: None,
                    gap_pct: None,
                    primal_dual_integral: 0.0,
                    nodes: 0,
                    lp_iters: 0,
                    cuts_applied: 0,
                    wall_time_s: 0.0,
                    seed: 0,
                    threads: 1,
                    phases: PhaseTimings::default(),
                    telemetry: crate::stats::SubsystemTelemetry::default(),
                },
                solution: None,
                trace: Vec::new(),
            }
        });
        assert!(res.is_some());
        if let Some(r) = res {
            assert_ne!(r.outcome.status(), SolveStatus::Unbounded);
            assert_eq!(r.outcome.status(), SolveStatus::TimeLimit);
        }
    }

    #[test]
    fn gcd_objective_lattice_closes_gap_at_root_with_paranoia() {
        // min 15*x0 + 25*x1 - 10*x2 s.t. 4*x0 + 4*x1 >= 3, x0 + x1 + 2*x2 <= 2, x in {0,1}^3
        // Note: all 3 variables stay active in reduced model!
        // With x2=1: x0+x1 <= 0 violates 4*x0+4*x1 >= 3, so integer opt is (1,0,0) -> obj=15.0.
        // LP allows x0=0.75, x1=0, x2=0.625 -> LP obj = 11.25 - 6.25 = 5.0;
        // Let's also test the direct root gap closure case: 4*x0 + 4*x1 >= 3, x2 == 0 -> LP=11.25 -> rounds to 15.0!
        let vars = vec![
            mk_var("x0", VarType::Binary, 0.0, 1.0, 15.0),
            mk_var("x1", VarType::Binary, 0.0, 1.0, 25.0),
            mk_var("x2", VarType::Binary, 0.0, 1.0, -10.0),
        ];
        let rows = vec![
            mk_row("r0", RowSense::Ge, 3.0, f64::INFINITY, &[0, 1], &[4.0, 4.0]),
            mk_row("r1", RowSense::Le, f64::NEG_INFINITY, 0.0, &[2], &[1.0]),
        ];
        let prob = MipProblem::new(
            "gcd_step5".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lat = detect_exact_obj_lattice(&prob);
        assert_eq!(
            lat,
            Some(ObjLattice {
                step: 5.0,
                offset: 0.0
            })
        );
        assert_eq!(round_min_dual_to_lattice(11.1, lat), 15.0);

        let dbg = DebugSolution::new(vec![1.0, 0.0, 0.0], 1e-6);
        let out = solve_mip(
            &prob,
            &SolveConfig {
                time_limit_s: 5.0,
                debug_solution: Some(dbg),
                ..SolveConfig::default()
            },
        );
        assert_eq!(out.stats.status, SolveStatus::Optimal);
        assert!((out.stats.primal_bound.unwrap_or(f64::NAN) - 15.0).abs() < 1e-6);
        assert!((out.stats.dual_bound.unwrap_or(f64::NAN) - 15.0).abs() < 1e-6);
        assert!(out.stats.nodes <= 1);
    }

    #[test]
    fn dyadic_objective_lattice_solves_and_rounds_exact() {
        let vars = vec![
            mk_var("x0", VarType::Integer, 0.0, 3.0, 0.5),
            mk_var("x1", VarType::Integer, 0.0, 3.0, 1.5),
            mk_var("x2", VarType::Binary, 0.0, 1.0, -2.5),
        ];
        let rows = vec![
            mk_row(
                "r0",
                RowSense::Ge,
                11.0,
                f64::INFINITY,
                &[0, 1],
                &[5.0, 5.0],
            ),
            mk_row("r1", RowSense::Le, f64::NEG_INFINITY, 0.0, &[2], &[1.0]),
        ];
        let prob = MipProblem::new(
            "dyadic_step_half".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lat = detect_exact_obj_lattice(&prob);
        assert_eq!(
            lat,
            Some(ObjLattice {
                step: 0.5,
                offset: 0.0
            })
        );
        assert_eq!(round_min_dual_to_lattice(1.1, lat), 1.5);

        let dbg = DebugSolution::new(vec![3.0, 0.0, 0.0], 1e-6);
        let out = solve_mip(
            &prob,
            &SolveConfig {
                time_limit_s: 5.0,
                debug_solution: Some(dbg),
                ..SolveConfig::default()
            },
        );
        assert_eq!(out.stats.status, SolveStatus::Optimal);
        assert!((out.stats.primal_bound.unwrap_or(f64::NAN) - 1.5).abs() < 1e-6);
        assert!((out.stats.dual_bound.unwrap_or(f64::NAN) - 1.5).abs() < 1e-6);
    }

    #[test]
    fn empty_infeasible_row_and_unbounded_plus_feasible_component_sound() {
        // Empty infeasible active row: 0 >= 1.0 -> Infeasible immediately.
        let inf_prob = MipProblem::new(
            "empty_row_inf".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                mk_var("x0", VarType::Binary, 0.0, 1.0, 1.0),
                mk_var("x1", VarType::Binary, 0.0, 1.0, 1.0),
            ],
            vec![mk_row("empty", RowSense::Ge, 1.0, f64::INFINITY, &[], &[])],
        );
        assert!(matches!(
            decompose_connected_components(&inf_prob),
            ComponentDecomposition::Infeasible
        ));

        // Unbounded component + feasible optimal component -> Unbounded.
        let unb_feas = MipProblem::new(
            "unb_plus_feas".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                mk_var("u0", VarType::Integer, 0.0, f64::INFINITY, -2.0),
                mk_var("u1", VarType::Integer, 0.0, f64::INFINITY, -1.0),
                mk_var("v0", VarType::Binary, 0.0, 1.0, 3.0),
                mk_var("v1", VarType::Binary, 0.0, 1.0, 4.0),
            ],
            vec![
                mk_row(
                    "r_u",
                    RowSense::Ge,
                    0.0,
                    f64::INFINITY,
                    &[0, 1],
                    &[1.0, -1.0],
                ),
                mk_row(
                    "r_v",
                    RowSense::Ge,
                    1.0,
                    f64::INFINITY,
                    &[2, 3],
                    &[1.0, 1.0],
                ),
            ],
        );
        let out = solve_mip(&unb_feas, &SolveConfig::default());
        assert_eq!(out.stats.status, SolveStatus::Unbounded);
    }
}
