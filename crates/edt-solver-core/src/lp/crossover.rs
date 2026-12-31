use std::sync::atomic::Ordering;

use crate::budget::Budget;
use crate::lp::barrier::{BarrierConfig, BarrierStatus, solve_barrier};
use crate::lp::barrier_std::BarrierPoint;
use crate::lp::cholesky::DEFAULT_MAX_FACTOR_NNZ;
use crate::lp::{Basis, DualSimplexSolver, LpConfig, LpProblem, LpSolution, LpStatus, VarStatus};

const FIXED_TOL: f64 = 1e-12;
const PIVOT_REL_TOL: f64 = 1e-3;
const BARRIER_USABLE_ERR: f64 = 1e-2;

/// Constructs a structurally nonsingular starting [`Basis`] from an interior-point [`BarrierPoint`].
///
/// # Panics
///
/// Panics if `lp.num_rows > VarStatus::MAX_BASIS_ROWS`.
#[must_use]
pub fn build_crossover_basis(lp: &LpProblem, point: &BarrierPoint) -> Basis {
    let n = lp.num_cols;
    let m = lp.num_rows;
    let total = n + m;
    if m == 0 {
        return Basis::all_logical(n, m, &lp.col_lb, &lp.col_ub, &lp.obj);
    }
    assert!(
        m <= VarStatus::MAX_BASIS_ROWS,
        "basis row count {m} exceeds VarStatus::MAX_BASIS_ROWS ({})",
        VarStatus::MAX_BASIS_ROWS
    );

    let row_act = compute_row_activities(lp, &point.primal);
    let candidates = rank_basis_candidates(lp, point, &row_act);
    let row_owner = match_basis_rows(lp, &candidates);

    let mut basic_vars = Vec::with_capacity(m);
    let mut var_status = vec![VarStatus::ZERO; total];
    for (r, slot) in row_owner.iter().enumerate() {
        let bv = slot.unwrap_or(n + r);
        basic_vars.push(bv);
        var_status[bv] = VarStatus::basic(r);
    }

    for j in 0..n {
        if !var_status[j].is_basic() {
            var_status[j] = nonbasic_status_from_point(
                point.primal[j],
                lp.col_lb[j],
                lp.col_ub[j],
                point.reduced_costs[j],
            );
        }
    }
    for r in 0..m {
        let v = n + r;
        if !var_status[v].is_basic() {
            var_status[v] = nonbasic_status_from_point(
                row_act[r],
                lp.row_lhs[r],
                lp.row_rhs[r],
                point.row_duals[r],
            );
        }
    }

    Basis {
        basic_vars,
        var_status,
        dse_weights: None,
    }
}

fn rank_basis_candidates(
    lp: &LpProblem,
    point: &BarrierPoint,
    row_act: &[f64],
) -> Vec<(usize, f64)> {
    let n = lp.num_cols;
    let m = lp.num_rows;
    let max_abs_y = point
        .row_duals
        .iter()
        .fold(1.0_f64, |acc, &y| acc.max(y.abs()));
    let mut candidates: Vec<(usize, f64)> = Vec::with_capacity(n + m);
    for j in 0..n {
        let (w, fixed) = score_var(
            point.primal[j],
            lp.col_lb[j],
            lp.col_ub[j],
            point.reduced_costs[j],
            1.0 + lp.obj[j].abs(),
        );
        if !fixed {
            candidates.push((j, w));
        }
    }
    for r in 0..m {
        let (w, fixed) = score_var(
            row_act[r],
            lp.row_lhs[r],
            lp.row_rhs[r],
            point.row_duals[r],
            max_abs_y,
        );
        if !fixed {
            candidates.push((n + r, w));
        }
    }
    candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    candidates
}

fn match_basis_rows(lp: &LpProblem, candidates: &[(usize, f64)]) -> Vec<Option<usize>> {
    let n = lp.num_cols;
    let m = lp.num_rows;
    let (row_max_a, col_max_a) = compute_matrix_scales(lp);
    let mut row_owner: Vec<Option<usize>> = vec![None; m];
    let mut visited = vec![0u32; m];
    let mut stamp = 0u32;
    let mut assigned = 0usize;

    for &(v, weight) in candidates {
        if assigned == m {
            break;
        }
        if v >= n {
            let r = v - n;
            if row_owner[r].is_none() {
                row_owner[r] = Some(v);
                assigned += 1;
            }
            continue;
        }
        if let Some(best_r) = find_best_free_row(lp, v, &row_owner, &row_max_a, &col_max_a) {
            row_owner[best_r] = Some(v);
            assigned += 1;
        } else if weight > 10.0 {
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                visited.fill(0);
                stamp = 1;
            }
            let mut budget = 64usize;
            if augment_dfs(
                lp,
                v,
                &mut row_owner,
                &col_max_a,
                &mut visited,
                stamp,
                &mut budget,
            ) {
                assigned += 1;
            }
        }
    }
    row_owner
}

/// Solves an LP using Barrier IPM + Crossover to a Dual Simplex vertex basis with certified `safe_dual_bound`.
///
/// Falls back cleanly to Dual Simplex from scratch if Barrier hits numerical trouble,
/// factor memory limits, or non-convergence.
#[must_use]
pub fn solve_lp_barrier_with_crossover(
    lp: &LpProblem,
    config: &LpConfig,
) -> (DualSimplexSolver, LpSolution) {
    let mut prof = crate::profiler::ComponentProfiler::default();
    solve_lp_barrier_with_crossover_profiled(lp, config, &mut prof)
}

#[must_use]
pub(crate) fn solve_lp_barrier_with_crossover_profiled(
    lp: &LpProblem,
    config: &LpConfig,
    profiler: &mut crate::profiler::ComponentProfiler,
) -> (DualSimplexSolver, LpSolution) {
    let (solver, sol, _pt) = solve_lp_barrier_with_crossover_and_point(lp, config, profiler);
    (solver, sol)
}

#[must_use]
pub(crate) fn solve_lp_barrier_with_crossover_and_point(
    lp: &LpProblem,
    config: &LpConfig,
    profiler: &mut crate::profiler::ComponentProfiler,
) -> (DualSimplexSolver, LpSolution, Option<Vec<f64>>) {
    use crate::profiler::{ProfileComponent, ProfileMark};
    if lp.num_rows == 0 || lp.trivially_infeasible {
        let mark = ProfileMark::start();
        let mut solver = DualSimplexSolver::new(lp, config.use_scaling);
        let sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, config);
        profiler.record_lp_split(ProfileComponent::RootLpSimplex, mark, &sol.telemetry);
        return (solver, sol, None);
    }

    let budget = if config.time_limit_s.is_finite() {
        Budget::wall_clock(config.time_limit_s)
    } else {
        Budget::unbounded()
    };
    let bar_cfg = BarrierConfig {
        max_iters: 80,
        tol: 1e-8,
        max_factor_nnz: DEFAULT_MAX_FACTOR_NNZ,
        use_scaling: config.use_scaling,
        budget,
        cancel_flag: config.cancel_flag.clone(),
    };

    let bar_mark = ProfileMark::start();
    let bar = solve_barrier(lp, &bar_cfg);
    profiler.record(ProfileComponent::RootLpBarrier, bar_mark);
    if bar.status == BarrierStatus::TimeLimit && (budget.is_time_exceeded() || is_cancelled(config))
    {
        let solver = DualSimplexSolver::new(lp, config.use_scaling);
        let sol = time_limit_solution(lp);
        return (solver, sol, bar.point.map(|p| p.primal));
    }

    let max_err = bar
        .primal_rel_err
        .max(bar.dual_rel_err)
        .max(bar.gap_rel_err);
    let captured_primal = bar
        .point
        .as_ref()
        .and_then(|p| (bar.primal_rel_err.max(bar.dual_rel_err) < 0.05).then(|| p.primal.clone()));
    if let Some(ref point) = bar.point
        && max_err < BARRIER_USABLE_ERR
        && !is_cancelled(config)
        && !budget.is_time_exceeded()
    {
        let cross_mark = ProfileMark::start();
        let basis = build_crossover_basis(lp, point);
        let mut solver = DualSimplexSolver::new(lp, config.use_scaling);
        let cleanup_cfg = LpConfig {
            time_limit_s: budget.lp_time_limit_s(config.time_limit_s),
            ..config.clone()
        };
        let sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, Some(&basis), &cleanup_cfg);
        profiler.record_lp_split(
            ProfileComponent::RootLpCrossover,
            cross_mark,
            &sol.telemetry,
        );
        if is_conclusive_or_stopped(sol.status, &budget, config) {
            return (solver, sol, captured_primal);
        }
    }

    let fb_mark = ProfileMark::start();
    let (solver, sol) = fallback_dual_simplex(lp, config, budget);
    profiler.record_lp_split(ProfileComponent::RootLpSimplex, fb_mark, &sol.telemetry);
    (solver, sol, captured_primal)
}

fn fallback_dual_simplex(
    lp: &LpProblem,
    config: &LpConfig,
    budget: Budget,
) -> (DualSimplexSolver, LpSolution) {
    let mut solver = DualSimplexSolver::new(lp, config.use_scaling);
    if budget.is_time_exceeded() || is_cancelled(config) {
        return (solver, time_limit_solution(lp));
    }
    let fb_cfg = LpConfig {
        time_limit_s: budget.lp_time_limit_s(config.time_limit_s),
        ..config.clone()
    };
    let sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &fb_cfg);
    if sol.status == LpStatus::NumericalError
        && config.use_scaling
        && !budget.is_time_exceeded()
        && !is_cancelled(config)
    {
        let mut unscaled = DualSimplexSolver::new(lp, false);
        let unscaled_cfg = LpConfig {
            use_scaling: false,
            time_limit_s: budget.lp_time_limit_s(config.time_limit_s),
            seed: config.seed.wrapping_add(0x9e37_79b9),
            ..config.clone()
        };
        let retry = unscaled.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &unscaled_cfg);
        if retry.status != LpStatus::NumericalError {
            return (unscaled, retry);
        }
    }
    (solver, sol)
}

fn is_conclusive_or_stopped(status: LpStatus, budget: &Budget, config: &LpConfig) -> bool {
    match status {
        LpStatus::Optimal | LpStatus::Infeasible | LpStatus::Unbounded | LpStatus::DualCutoff => {
            true
        }
        LpStatus::TimeLimit => budget.is_time_exceeded() || is_cancelled(config),
        LpStatus::IterationLimit | LpStatus::NumericalError => false,
    }
}

fn is_cancelled(config: &LpConfig) -> bool {
    config
        .cancel_flag
        .as_ref()
        .is_some_and(|flag| flag.load(Ordering::Relaxed))
}

fn time_limit_solution(lp: &LpProblem) -> LpSolution {
    LpSolution {
        status: LpStatus::TimeLimit,
        obj_value: f64::NAN,
        safe_dual_bound: None,
        primal: vec![0.0; lp.num_cols],
        row_duals: vec![0.0; lp.num_rows],
        reduced_costs: vec![0.0; lp.num_cols],
        basis: Basis::all_logical(lp.num_cols, lp.num_rows, &lp.col_lb, &lp.col_ub, &lp.obj),
        farkas_ray: None,
        iters: 0,
        telemetry: crate::stats::LpTelemetry::for_solve(),
    }
}

fn compute_row_activities(lp: &LpProblem, x: &[f64]) -> Vec<f64> {
    let mut act = vec![0.0_f64; lp.num_rows];
    for (r, slot) in act.iter_mut().enumerate() {
        let mut sum = 0.0_f64;
        for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
            sum += lp.row_vals[pos] * x[lp.row_cols[pos]];
        }
        *slot = sum;
    }
    act
}

fn compute_matrix_scales(lp: &LpProblem) -> (Vec<f64>, Vec<f64>) {
    let mut row_max = vec![1e-12_f64; lp.num_rows];
    for (r, slot) in row_max.iter_mut().enumerate() {
        for &v in &lp.row_vals[lp.row_starts[r]..lp.row_starts[r + 1]] {
            *slot = slot.max(v.abs());
        }
    }
    let mut col_max = vec![1e-12_f64; lp.num_cols];
    for (j, slot) in col_max.iter_mut().enumerate() {
        for &v in &lp.col_vals[lp.col_starts[j]..lp.col_starts[j + 1]] {
            *slot = slot.max(v.abs());
        }
    }
    (row_max, col_max)
}

fn score_var(val: f64, lb: f64, ub: f64, rc: f64, rc_scale: f64) -> (f64, bool) {
    let l_fin = lb.is_finite();
    let u_fin = ub.is_finite();
    if l_fin && u_fin && (ub - lb).abs() <= FIXED_TOL {
        return (0.0, true);
    }
    if !l_fin && !u_fin {
        return (1e18, false);
    }
    let d_lo = if l_fin {
        (val - lb).max(0.0)
    } else {
        f64::INFINITY
    };
    let d_hi = if u_fin {
        (ub - val).max(0.0)
    } else {
        f64::INFINITY
    };
    let dist = d_lo.min(d_hi) / (1.0 + val.abs());
    let rc_mag = rc.abs() / rc_scale.max(1.0);
    ((dist + 1e-12) / (rc_mag + 1e-12), false)
}

fn find_best_free_row(
    lp: &LpProblem,
    col: usize,
    row_owner: &[Option<usize>],
    row_max_a: &[f64],
    col_max_a: &[f64],
) -> Option<usize> {
    let min_piv = PIVOT_REL_TOL * col_max_a[col];
    let mut best: Option<(usize, f64)> = None;
    for pos in lp.col_starts[col]..lp.col_starts[col + 1] {
        let r = lp.col_rows[pos];
        if row_owner[r].is_some() {
            continue;
        }
        let a = lp.col_vals[pos].abs();
        if a < min_piv {
            continue;
        }
        let deg = (lp.row_starts[r + 1] - lp.row_starts[r]).max(1) as f64;
        let score = (a / row_max_a[r]) / deg.sqrt();
        if best.is_none_or(|(br, bs)| score > bs || (score.to_bits() == bs.to_bits() && r < br)) {
            best = Some((r, score));
        }
    }
    best.map(|(r, _)| r)
}

fn augment_dfs(
    lp: &LpProblem,
    col: usize,
    row_owner: &mut [Option<usize>],
    col_max_a: &[f64],
    visited: &mut [u32],
    stamp: u32,
    budget: &mut usize,
) -> bool {
    if *budget == 0 {
        return false;
    }
    let min_piv = PIVOT_REL_TOL * col_max_a[col];
    for pos in lp.col_starts[col]..lp.col_starts[col + 1] {
        let r = lp.col_rows[pos];
        if visited[r] == stamp || lp.col_vals[pos].abs() < min_piv {
            continue;
        }
        visited[r] = stamp;
        *budget = budget.saturating_sub(1);
        match row_owner[r] {
            None => {
                row_owner[r] = Some(col);
                return true;
            }
            Some(owner) if owner < lp.num_cols => {
                if augment_dfs(lp, owner, row_owner, col_max_a, visited, stamp, budget) {
                    row_owner[r] = Some(col);
                    return true;
                }
            }
            Some(_) => {}
        }
        if *budget == 0 {
            return false;
        }
    }
    false
}

fn nonbasic_status_from_point(val: f64, lb: f64, ub: f64, rc: f64) -> VarStatus {
    let l_fin = lb.is_finite();
    let u_fin = ub.is_finite();
    if l_fin && u_fin {
        if (ub - lb).abs() <= FIXED_TOL {
            VarStatus::FIXED
        } else {
            let d_lo = (val - lb).abs();
            let d_hi = (ub - val).abs();
            if d_lo + 1e-8 < d_hi {
                VarStatus::AT_LOWER
            } else if d_hi + 1e-8 < d_lo || rc < 0.0 {
                VarStatus::AT_UPPER
            } else {
                VarStatus::AT_LOWER
            }
        }
    } else if l_fin {
        VarStatus::AT_LOWER
    } else if u_fin {
        VarStatus::AT_UPPER
    } else {
        VarStatus::ZERO
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::lp::solve_lp;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    fn build_lp(
        name: &str,
        sense: ObjSense,
        offset: f64,
        vars: Vec<Variable>,
        rows: Vec<ConstraintRow>,
    ) -> LpProblem {
        let prob = MipProblem::new(
            name.to_string(),
            "obj".to_string(),
            sense,
            offset,
            vars,
            rows,
        );
        LpProblem::from_mip(&prob, None, None)
    }

    fn assert_barrier_matches_dual(lp: &LpProblem) {
        let cfg = LpConfig::default();
        let ref_sol = solve_lp(lp, &cfg);
        let (_solver, bar_sol) = solve_lp_barrier_with_crossover(lp, &cfg);
        assert_eq!(bar_sol.status, ref_sol.status);
        if ref_sol.status == LpStatus::Optimal {
            assert!(
                bar_sol.safe_dual_bound.is_some(),
                "crossover must return certified safe_dual_bound"
            );
            assert!(
                (bar_sol.obj_value - ref_sol.obj_value).abs()
                    < 1e-7 * (1.0 + ref_sol.obj_value.abs()),
                "obj mismatch: barrier={} vs dual={}",
                bar_sol.obj_value,
                ref_sol.obj_value
            );
            if let Some(db) = bar_sol.safe_dual_bound {
                match lp.orig_sense {
                    ObjSense::Minimize => assert!(db.value() <= bar_sol.obj_value + 1e-6),
                    ObjSense::Maximize => assert!(db.value() >= bar_sol.obj_value - 1e-6),
                }
            }
        }
    }

    #[test]
    fn barrier_crossover_matches_dual_on_boxed_ranged_eq_free_and_max_lps() {
        for sense in [ObjSense::Minimize, ObjSense::Maximize] {
            let vars = vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: -4.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Continuous,
                    lb: -3.0,
                    ub: 6.0,
                    obj: -1.5,
                },
                Variable {
                    name: "x2".to_string(),
                    var_type: VarType::Continuous,
                    lb: f64::NEG_INFINITY,
                    ub: f64::INFINITY,
                    obj: 2.0,
                },
                Variable {
                    name: "x3".to_string(),
                    var_type: VarType::Continuous,
                    lb: f64::NEG_INFINITY,
                    ub: 5.0,
                    obj: 1.0,
                },
            ];
            let rows = vec![
                ConstraintRow {
                    name: "r0".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 9.0,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                    vals: vec![1.0, 2.0, 1.0],
                },
                ConstraintRow {
                    name: "r1".to_string(),
                    sense: RowSense::Le,
                    lhs: 1.0,
                    rhs: 7.0,
                    cols: vec![ColIdx(0), ColIdx(3)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "r2".to_string(),
                    sense: RowSense::Eq,
                    lhs: 4.0,
                    rhs: 4.0,
                    cols: vec![ColIdx(1), ColIdx(2), ColIdx(3)],
                    vals: vec![1.0, -1.0, 2.0],
                },
                ConstraintRow {
                    name: "r3".to_string(),
                    sense: RowSense::Ge,
                    lhs: 2.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![2.0, 1.0],
                },
            ];
            let lp = build_lp("mixed", sense, 2.5, vars, rows);
            assert_barrier_matches_dual(&lp);
        }
    }

    #[test]
    fn barrier_crossover_matches_dual_on_degenerate_lp() {
        let vars: Vec<Variable> = (0..6)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 1.0,
                obj: -1.0,
            })
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "d0".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "d1".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "d2".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: vec![ColIdx(3), ColIdx(4), ColIdx(5)],
                vals: vec![1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "d3".to_string(),
                sense: RowSense::Eq,
                lhs: 4.0,
                rhs: 4.0,
                cols: (0..6).map(ColIdx).collect(),
                vals: vec![1.0; 6],
            },
        ];
        let lp = build_lp("degenerate", ObjSense::Minimize, 0.0, vars, rows);
        assert_barrier_matches_dual(&lp);
    }

    #[test]
    fn barrier_crossover_detects_infeasible_and_unbounded_lps_cleanly() {
        let infeas_vars = vec![
            Variable {
                name: "x0".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 2.0,
                obj: 1.0,
            },
            Variable {
                name: "x1".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 2.0,
                obj: 1.0,
            },
        ];
        let infeas_rows = vec![
            ConstraintRow {
                name: "le".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            },
            ConstraintRow {
                name: "ge".to_string(),
                sense: RowSense::Ge,
                lhs: 3.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            },
        ];
        let lp_infeas = build_lp("infeas", ObjSense::Minimize, 0.0, infeas_vars, infeas_rows);
        assert_barrier_matches_dual(&lp_infeas);

        let unb_vars = vec![
            Variable {
                name: "x0".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: f64::INFINITY,
                obj: -1.0,
            },
            Variable {
                name: "x1".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: f64::INFINITY,
                obj: -2.0,
            },
        ];
        let unb_rows = vec![ConstraintRow {
            name: "r0".to_string(),
            sense: RowSense::Ge,
            lhs: 1.0,
            rhs: f64::INFINITY,
            cols: vec![ColIdx(0), ColIdx(1)],
            vals: vec![1.0, 1.0],
        }];
        let lp_unb = build_lp("unb", ObjSense::Minimize, 0.0, unb_vars, unb_rows);
        assert_barrier_matches_dual(&lp_unb);
    }
}
