//! Barrier-to-Simplex crossover: initial basis matching, superbasic primal/dual push,
//! and certified Dual Simplex vertex cleanup.

mod push;

use std::sync::atomic::Ordering;

use crate::budget::Budget;
use crate::lp::barrier::{
    BarrierConfig, BarrierPoint, BarrierStatus, estimate_normal_eq_cost, solve_barrier,
};
use crate::lp::cholesky::{DEFAULT_MAX_FACTOR_NNZ, SymbolicCost};
use crate::lp::dualize::{DualizedLp, build_dual_lp};
use crate::lp::model::ScaledLpModel;
use crate::lp::{
    Basis, DualSimplexSolver, DualizePolicy, LpConfig, LpProblem, LpSolution, LpStatus,
    SafeDualPolicy, VarStatus, should_dualize, solve_lp_dualized,
};
use crate::profiler::{ComponentProfiler, ProfileComponent, ProfileMark};

use self::push::{crossover_push_work_cap, push_crossover_basis};

const BARRIER_USABLE_ERR: f64 = 1e-2;
const FIXED_TOL: f64 = 1e-12;
const MATCH_PIVOT_REL_TOL: f64 = 1e-3;
pub(crate) const DUAL_BARRIER_MIN_ASPECT: usize = 2;

/// Normal-equation formulation chosen for Barrier + Crossover.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BarrierForm {
    Primal,
    Dual,
}

#[must_use]
pub(crate) fn is_tall_for_dual_barrier(lp: &LpProblem) -> bool {
    lp.num_cols > 0 && lp.num_rows >= lp.num_cols.saturating_mul(DUAL_BARRIER_MIN_ASPECT)
}

#[must_use]
fn symbolic_cost_score(cost: SymbolicCost) -> u64 {
    let woodbury_pen = (cost.dense_cols as u64)
        .saturating_mul(cost.l_nnz as u64)
        .saturating_mul(4);
    cost.est_flops
        .saturating_add(woodbury_pen)
        .saturating_add((cost.l_nnz as u64).saturating_mul(4))
}

#[must_use]
pub(crate) fn probe_single_thread_barrier_form(
    lp: &LpProblem,
    use_scaling: bool,
    dualize: DualizePolicy,
    max_factor_nnz: usize,
) -> Option<(BarrierForm, SymbolicCost, Option<DualizedLp>)> {
    let use_dual = match dualize {
        DualizePolicy::Disabled => false,
        DualizePolicy::Forced => lp.num_cols > 0 && lp.num_rows > 0,
        DualizePolicy::Auto => is_tall_for_dual_barrier(lp),
    };
    if use_dual {
        let dualized = build_dual_lp(lp)?;
        let d_cost = estimate_normal_eq_cost(&dualized.dual_lp, use_scaling, max_factor_nnz)?;
        return Some((BarrierForm::Dual, d_cost, Some(dualized)));
    }
    let p_cost = estimate_normal_eq_cost(lp, use_scaling, max_factor_nnz)?;
    Some((BarrierForm::Primal, p_cost, None))
}

#[must_use]
pub(crate) fn choose_barrier_form(
    lp: &LpProblem,
    use_scaling: bool,
    dualize: DualizePolicy,
    max_factor_nnz: usize,
) -> Option<(BarrierForm, SymbolicCost, Option<DualizedLp>)> {
    let try_dual = match dualize {
        DualizePolicy::Disabled => false,
        DualizePolicy::Forced => lp.num_cols > 0 && lp.num_rows > 0,
        DualizePolicy::Auto => is_tall_for_dual_barrier(lp),
    };
    if try_dual && let Some(dualized) = build_dual_lp(lp) {
        if let Some(d_cost) =
            estimate_normal_eq_cost(&dualized.dual_lp, use_scaling, max_factor_nnz)
        {
            if dualize == DualizePolicy::Forced || d_cost.dense_cols <= 32 {
                return Some((BarrierForm::Dual, d_cost, Some(dualized)));
            }
            if let Some(p_cost) = estimate_normal_eq_cost(lp, use_scaling, max_factor_nnz)
                && symbolic_cost_score(p_cost) < symbolic_cost_score(d_cost)
            {
                return Some((BarrierForm::Primal, p_cost, None));
            }
            return Some((BarrierForm::Dual, d_cost, Some(dualized)));
        }
        if dualize == DualizePolicy::Forced {
            return None;
        }
    }
    let p_cost = estimate_normal_eq_cost(lp, use_scaling, max_factor_nnz)?;
    Some((BarrierForm::Primal, p_cost, None))
}

/// Constructs a vertex-ready starting [`Basis`] from an interior-point [`BarrierPoint`]
/// via scaled matching, LU singularity repair, and primal/dual superbasic push.
///
/// # Panics
///
/// Panics if `lp.num_rows > VarStatus::MAX_BASIS_ROWS`.
#[must_use]
pub fn build_crossover_basis(lp: &LpProblem, point: &BarrierPoint) -> Basis {
    let m = lp.num_rows;
    if m == 0 {
        return Basis::all_logical(lp.num_cols, 0, &lp.col_lb, &lp.col_ub, &lp.obj);
    }
    assert!(
        m <= VarStatus::MAX_BASIS_ROWS,
        "basis row count {m} exceeds VarStatus::MAX_BASIS_ROWS ({})",
        VarStatus::MAX_BASIS_ROWS
    );
    let model = ScaledLpModel::from_lp_with_scaling(lp, true);
    push_crossover_basis(&model, point, Budget::unbounded(), None).basis
}

/// Solves an LP using Barrier IPM + Crossover to a Dual Simplex vertex basis with certified `safe_dual_bound`.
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

fn crossover_budget(config: &LpConfig) -> Budget {
    if config.time_limit_s.is_finite() {
        Budget::wall_clock(config.time_limit_s)
    } else {
        Budget::unbounded()
    }
}

fn barrier_work_cap(lp: &LpProblem) -> u64 {
    (lp.row_vals.len() as u64)
        .saturating_add((lp.num_rows + lp.num_cols) as u64)
        .max(1_000)
        .saturating_mul(200_000)
        .max(50_000_000_000)
}

#[must_use]
pub(crate) fn solve_lp_barrier_with_crossover_and_point(
    lp: &LpProblem,
    config: &LpConfig,
    profiler: &mut ComponentProfiler,
) -> (DualSimplexSolver, LpSolution, Option<Vec<f64>>) {
    if lp.num_rows == 0 || lp.trivially_infeasible {
        let mark = ProfileMark::start();
        let mut solver = DualSimplexSolver::new(lp, config.use_scaling);
        let sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, config);
        profiler.record_lp_split(ProfileComponent::RootLpSimplex, mark, &sol.telemetry);
        return (solver, sol, None);
    }

    if config.dualize != DualizePolicy::Disabled
        && (config.dualize == DualizePolicy::Forced || is_tall_for_dual_barrier(lp))
        && let Some((BarrierForm::Dual, _cost, Some(dualized))) = choose_barrier_form(
            lp,
            config.use_scaling,
            config.dualize,
            DEFAULT_MAX_FACTOR_NNZ,
        )
    {
        return solve_lp_dual_barrier_with_crossover(lp, dualized, config, profiler);
    }

    solve_lp_primal_barrier_with_crossover(lp, config, profiler)
}

#[must_use]
pub(crate) fn solve_lp_barrier_with_form(
    lp: &LpProblem,
    form: BarrierForm,
    dualized: Option<DualizedLp>,
    config: &LpConfig,
    profiler: &mut ComponentProfiler,
) -> (DualSimplexSolver, LpSolution, Option<Vec<f64>>) {
    match (form, dualized) {
        (BarrierForm::Dual, Some(d)) => {
            solve_lp_dual_barrier_with_crossover(lp, d, config, profiler)
        }
        (BarrierForm::Dual, None) => match build_dual_lp(lp) {
            Some(d) => solve_lp_dual_barrier_with_crossover(lp, d, config, profiler),
            None => solve_lp_primal_barrier_with_crossover(lp, config, profiler),
        },
        (BarrierForm::Primal, _) => solve_lp_primal_barrier_with_crossover(lp, config, profiler),
    }
}

fn solve_lp_primal_barrier_with_crossover(
    lp: &LpProblem,
    config: &LpConfig,
    profiler: &mut ComponentProfiler,
) -> (DualSimplexSolver, LpSolution, Option<Vec<f64>>) {
    let budget = crossover_budget(config);
    let bar_cfg = BarrierConfig {
        max_iters: 80,
        tol: 1e-8,
        max_factor_nnz: DEFAULT_MAX_FACTOR_NNZ,
        use_scaling: config.use_scaling,
        budget: budget.sub_budget_with_work(config.time_limit_s, barrier_work_cap(lp)),
        cancel_flag: config.cancel_flag.clone(),
    };

    let bar_mark = ProfileMark::start();
    let bar = solve_barrier(lp, &bar_cfg);
    profiler.record(ProfileComponent::RootLpBarrier, bar_mark);
    if bar.status == BarrierStatus::TimeLimit && (budget.is_stopped() || is_cancelled(config)) {
        return (
            DualSimplexSolver::new(lp, config.use_scaling),
            time_limit_solution(lp),
            bar.point.map(|p| p.primal),
        );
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
        && !budget.is_stopped()
    {
        let cross_mark = ProfileMark::start();
        let model = ScaledLpModel::from_lp_with_scaling(lp, config.use_scaling);
        let push_budget =
            budget.sub_budget_with_work(config.time_limit_s, crossover_push_work_cap(&model));
        let pushed = push_crossover_basis(&model, point, push_budget, config.cancel_flag.as_ref());
        let mut solver = DualSimplexSolver::from_shared_model(model);
        if budget.is_stopped() || is_cancelled(config) {
            profiler.record(ProfileComponent::RootLpCrossover, cross_mark);
            return (solver, time_limit_solution(lp), captured_primal);
        }
        let cleanup_cfg = LpConfig {
            time_limit_s: budget.lp_time_limit_s(config.time_limit_s),
            dualize: DualizePolicy::Disabled,
            ..config.clone()
        };
        let sol =
            solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, Some(&pushed.basis), &cleanup_cfg);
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

fn run_dual_barrier_crossover_phase(
    lp: &LpProblem,
    dualized: DualizedLp,
    point: &BarrierPoint,
    config: &LpConfig,
    budget: Budget,
    profiler: &mut ComponentProfiler,
) -> Option<(DualSimplexSolver, LpSolution)> {
    let cross_mark = ProfileMark::start();
    let dual_model = ScaledLpModel::from_lp_with_scaling(&dualized.dual_lp, config.use_scaling);
    let push_budget =
        budget.sub_budget_with_work(config.time_limit_s, crossover_push_work_cap(&dual_model));
    let pushed = push_crossover_basis(&dual_model, point, push_budget, config.cancel_flag.as_ref());
    let mut dual_solver = DualSimplexSolver::from_shared_model(dual_model);
    if budget.is_stopped() || is_cancelled(config) {
        profiler.record(ProfileComponent::RootLpCrossover, cross_mark);
        return Some((
            DualSimplexSolver::new(lp, config.use_scaling),
            time_limit_solution(lp),
        ));
    }
    let dual_clean_cfg = LpConfig {
        time_limit_s: budget.lp_time_limit_s(config.time_limit_s),
        dual_obj_cutoff: None,
        safe_dual_mode: SafeDualPolicy::Skip,
        dualize: DualizePolicy::Disabled,
        ..config.clone()
    };
    let dual_sol = dual_solver.solve_with_bounds(
        &dualized.dual_lp.col_lb,
        &dualized.dual_lp.col_ub,
        Some(&pushed.basis),
        &dual_clean_cfg,
    );
    let dual_tel = dual_solver.take_telemetry();
    let primal_basis = (dual_sol.status == LpStatus::Optimal)
        .then(|| dualized.map_dual_basis_to_primal(&dual_sol.basis))
        .flatten();
    drop(dual_solver);
    drop(dualized);

    let Some(ref p_basis) = primal_basis else {
        profiler.record_lp_split(ProfileComponent::RootLpCrossover, cross_mark, &dual_tel);
        return (budget.is_stopped() || is_cancelled(config)).then(|| {
            (
                DualSimplexSolver::new(lp, config.use_scaling),
                time_limit_solution(lp),
            )
        });
    };
    if budget.is_stopped() || is_cancelled(config) {
        profiler.record_lp_split(ProfileComponent::RootLpCrossover, cross_mark, &dual_tel);
        return Some((
            DualSimplexSolver::new(lp, config.use_scaling),
            time_limit_solution(lp),
        ));
    }

    let rem_iters = config.max_iters.saturating_sub(dual_sol.iters).max(1);
    let clean_cfg = LpConfig {
        max_iters: rem_iters,
        time_limit_s: budget.lp_time_limit_s(config.time_limit_s),
        dualize: DualizePolicy::Disabled,
        ..config.clone()
    };
    let mut primal_solver = DualSimplexSolver::new(lp, config.use_scaling);
    let mut primal_sol =
        primal_solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, Some(p_basis), &clean_cfg);
    primal_sol.iters = dual_sol.iters.saturating_add(primal_sol.iters);
    primal_sol.telemetry.merge(&dual_tel);
    primal_solver.merge_accum_telemetry(&dual_tel);
    profiler.record_lp_split(
        ProfileComponent::RootLpCrossover,
        cross_mark,
        &primal_sol.telemetry,
    );
    is_conclusive_or_stopped(primal_sol.status, &budget, config)
        .then_some((primal_solver, primal_sol))
}

fn solve_lp_dual_barrier_with_crossover(
    lp: &LpProblem,
    dualized: DualizedLp,
    config: &LpConfig,
    profiler: &mut ComponentProfiler,
) -> (DualSimplexSolver, LpSolution, Option<Vec<f64>>) {
    let budget = crossover_budget(config);
    let bar_cfg = BarrierConfig {
        max_iters: 80,
        tol: 1e-8,
        max_factor_nnz: DEFAULT_MAX_FACTOR_NNZ,
        use_scaling: config.use_scaling,
        budget: budget
            .sub_budget_with_work(config.time_limit_s, barrier_work_cap(&dualized.dual_lp)),
        cancel_flag: config.cancel_flag.clone(),
    };

    let bar_mark = ProfileMark::start();
    let bar = solve_barrier(&dualized.dual_lp, &bar_cfg);
    profiler.record(ProfileComponent::RootLpBarrier, bar_mark);
    if bar.status == BarrierStatus::TimeLimit && (budget.is_stopped() || is_cancelled(config)) {
        return (
            DualSimplexSolver::new(lp, config.use_scaling),
            time_limit_solution(lp),
            None,
        );
    }

    let max_err = bar
        .primal_rel_err
        .max(bar.dual_rel_err)
        .max(bar.gap_rel_err);
    if let Some(ref point) = bar.point
        && max_err < BARRIER_USABLE_ERR
        && !is_cancelled(config)
        && !budget.is_stopped()
        && let Some((solver, sol)) =
            run_dual_barrier_crossover_phase(lp, dualized, point, config, budget, profiler)
    {
        return (solver, sol, None);
    }

    let fb_mark = ProfileMark::start();
    let (solver, sol) = fallback_dual_simplex(lp, config, budget);
    profiler.record_lp_split(ProfileComponent::RootLpSimplex, fb_mark, &sol.telemetry);
    (solver, sol, None)
}

fn fallback_dual_simplex(
    lp: &LpProblem,
    config: &LpConfig,
    budget: Budget,
) -> (DualSimplexSolver, LpSolution) {
    if budget.is_stopped() || is_cancelled(config) {
        return (
            DualSimplexSolver::new(lp, config.use_scaling),
            time_limit_solution(lp),
        );
    }
    let fb_cfg = LpConfig {
        time_limit_s: budget.lp_time_limit_s(config.time_limit_s),
        ..config.clone()
    };
    if should_dualize(lp, &fb_cfg) {
        return solve_lp_dualized(lp, &fb_cfg);
    }
    let mut solver = DualSimplexSolver::new(lp, config.use_scaling);
    let sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &fb_cfg);
    if sol.status == LpStatus::NumericalError
        && config.use_scaling
        && !budget.is_stopped()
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
        LpStatus::TimeLimit => budget.is_stopped() || is_cancelled(config),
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

// ---------------------------------------------------------------------------
// Initial basis matching from an interior-point barrier solution
// ---------------------------------------------------------------------------

#[inline]
fn is_fixed_bounds(lb: f64, ub: f64) -> bool {
    lb.is_finite() && ub.is_finite() && (ub - lb).abs() <= FIXED_TOL
}

#[inline]
fn bound_dist(val: f64, lb: f64, ub: f64) -> f64 {
    let d_lo = if lb.is_finite() {
        (val - lb).max(0.0)
    } else {
        f64::INFINITY
    };
    let d_hi = if ub.is_finite() {
        (ub - val).max(0.0)
    } else {
        f64::INFINITY
    };
    d_lo.min(d_hi)
}

fn dual_consistent_nonbasic_status(
    val: f64,
    lb: f64,
    ub: f64,
    rc: f64,
    dual_tol: f64,
) -> VarStatus {
    match (lb.is_finite(), ub.is_finite()) {
        (true, true) if (ub - lb).abs() <= FIXED_TOL => VarStatus::FIXED,
        (true, true) if rc > dual_tol => VarStatus::AT_LOWER,
        (true, true) if rc < -dual_tol => VarStatus::AT_UPPER,
        (true, true) => {
            let (d_lo, d_hi) = ((val - lb).abs(), (ub - val).abs());
            if d_lo + 1e-8 < d_hi {
                VarStatus::AT_LOWER
            } else if d_hi + 1e-8 < d_lo || rc < 0.0 {
                VarStatus::AT_UPPER
            } else {
                VarStatus::AT_LOWER
            }
        }
        (true, false) => VarStatus::AT_LOWER,
        (false, true) => VarStatus::AT_UPPER,
        (false, false) => VarStatus::ZERO,
    }
}

fn match_initial_basis_rows(model: &ScaledLpModel, x: &[f64], rc: &[f64]) -> Vec<Option<usize>> {
    let (n, m) = (model.num_cols(), model.num_rows());
    let (lb, ub, max_c) = (model.base_lb(), model.base_ub(), model.base_max_abs_cost());
    let mut row_owner: Vec<Option<usize>> = vec![None; m];
    let mut assigned = 0usize;

    let rc_face_tol = 1e-5 * max_c;
    for (r, slot) in row_owner.iter_mut().enumerate() {
        let v = n + r;
        if !is_fixed_bounds(lb[v], ub[v])
            && bound_dist(x[v], lb[v], ub[v]) > 1e-6 * (1.0 + x[v].abs())
            && rc[v].abs() <= rc_face_tol
        {
            *slot = Some(v);
            assigned += 1;
        }
    }

    if assigned < m {
        let mut candidates = Vec::with_capacity(n + m);
        for v in 0..(n + m) {
            if v >= n && row_owner[v - n].is_some() {
                continue;
            }
            if let Some(w) = score_scaled_var(x[v], lb[v], ub[v], rc[v], max_c) {
                candidates.push((v, w));
            }
        }
        candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        match_remaining_rows(model, &candidates, &mut row_owner, assigned);
    }
    row_owner
}

fn score_scaled_var(val: f64, lb: f64, ub: f64, rc: f64, max_c: f64) -> Option<f64> {
    if is_fixed_bounds(lb, ub) {
        return None;
    }
    if !lb.is_finite() && !ub.is_finite() {
        return Some(1e18);
    }
    let dist = bound_dist(val, lb, ub) / (1.0 + val.abs());
    let rc_mag = rc.abs() / max_c.max(1.0);
    Some((dist + 1e-12) / (rc_mag + 1e-12))
}

fn match_remaining_rows(
    model: &ScaledLpModel,
    candidates: &[(usize, f64)],
    row_owner: &mut [Option<usize>],
    mut assigned: usize,
) {
    let (n, m) = (model.num_cols(), model.num_rows());
    let (row_max_a, col_max_a) = compute_scaled_matrix_scales(model);
    let (mut visited, mut stamp) = (vec![0u32; m], 0u32);

    for &(v, weight) in candidates {
        if assigned == m {
            break;
        }
        if v >= n {
            if row_owner[v - n].is_none() {
                row_owner[v - n] = Some(v);
                assigned += 1;
            }
            continue;
        }
        if let Some(best_r) = find_best_free_row_scaled(model, v, row_owner, &row_max_a, &col_max_a)
        {
            row_owner[best_r] = Some(v);
            assigned += 1;
        } else if weight > 10.0 {
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                visited.fill(0);
                stamp = 1;
            }
            let mut budget = 64usize;
            if augment_dfs_scaled(
                model,
                v,
                row_owner,
                &col_max_a,
                &mut visited,
                stamp,
                &mut budget,
            ) {
                assigned += 1;
            }
        }
    }
}

fn compute_scaled_matrix_scales(model: &ScaledLpModel) -> (Vec<f64>, Vec<f64>) {
    let max_abs_slices = |starts: &[usize], vals: &[f64], len: usize| -> Vec<f64> {
        (0..len)
            .map(|i| {
                vals[starts[i]..starts[i + 1]]
                    .iter()
                    .fold(1e-12_f64, |acc, &v| acc.max(v.abs()))
            })
            .collect()
    };
    (
        max_abs_slices(model.row_starts(), model.row_vals(), model.num_rows()),
        max_abs_slices(model.col_starts(), model.col_vals(), model.num_cols()),
    )
}

fn find_best_free_row_scaled(
    model: &ScaledLpModel,
    col: usize,
    row_owner: &[Option<usize>],
    row_max_a: &[f64],
    col_max_a: &[f64],
) -> Option<usize> {
    let min_piv = MATCH_PIVOT_REL_TOL * col_max_a[col];
    let (col_starts, col_rows, col_vals) = (model.col_starts(), model.col_rows(), model.col_vals());
    let row_starts = model.row_starts();
    let mut best: Option<(usize, f64)> = None;
    for pos in col_starts[col]..col_starts[col + 1] {
        let r = col_rows[pos];
        let a = col_vals[pos].abs();
        if row_owner[r].is_some() || a < min_piv {
            continue;
        }
        let deg = (row_starts[r + 1] - row_starts[r]).max(1) as f64;
        let score = (a / row_max_a[r]) / deg.sqrt();
        if best.is_none_or(|(br, bs)| score > bs || (score.to_bits() == bs.to_bits() && r < br)) {
            best = Some((r, score));
        }
    }
    best.map(|(r, _)| r)
}

fn augment_dfs_scaled(
    model: &ScaledLpModel,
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
    let min_piv = MATCH_PIVOT_REL_TOL * col_max_a[col];
    let (col_starts, col_rows, col_vals) = (model.col_starts(), model.col_rows(), model.col_vals());
    let n = model.num_cols();
    for pos in col_starts[col]..col_starts[col + 1] {
        let r = col_rows[pos];
        if visited[r] == stamp || col_vals[pos].abs() < min_piv {
            continue;
        }
        visited[r] = stamp;
        *budget = budget.saturating_sub(1);
        match row_owner[r] {
            None => {
                row_owner[r] = Some(col);
                return true;
            }
            Some(owner) if owner < n => {
                if augment_dfs_scaled(model, owner, row_owner, col_max_a, visited, stamp, budget) {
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

    fn build_optimal_face_lp() -> LpProblem {
        let vars: Vec<Variable> = (0..12)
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
                name: "b0".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(3)],
                vals: vec![1.0, 1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "b0_dup".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(3)],
                vals: vec![1.0, 1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "b1".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: vec![ColIdx(4), ColIdx(5), ColIdx(6), ColIdx(7)],
                vals: vec![1.0, 1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "b2".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: vec![ColIdx(8), ColIdx(9), ColIdx(10), ColIdx(11)],
                vals: vec![1.0, 1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "eq_sum".to_string(),
                sense: RowSense::Eq,
                lhs: 6.0,
                rhs: 6.0,
                cols: (0..12).map(ColIdx).collect(),
                vals: vec![1.0; 12],
            },
        ];
        build_lp("opt_face", ObjSense::Minimize, 0.0, vars, rows)
    }

    #[test]
    fn superbasic_push_reaches_exact_vertex_on_degenerate_optimal_face() {
        let lp = build_optimal_face_lp();
        let det_cfg = LpConfig {
            time_limit_s: f64::INFINITY,
            ..LpConfig::default()
        };
        let ref_sol = solve_lp(&lp, &det_cfg);
        assert_eq!(ref_sol.status, LpStatus::Optimal);

        let bar = solve_barrier(&lp, &BarrierConfig::default());
        assert_eq!(bar.status, BarrierStatus::Optimal);
        assert!(bar.point.is_some());
        let Some(point) = bar.point.as_ref() else {
            return;
        };
        let interior_count = point.primal.iter().filter(|&&v| v > 0.1 && v < 0.9).count();
        assert!(
            interior_count >= 6,
            "expected barrier point in interior of optimal face, got {interior_count} interior vars"
        );

        let model = ScaledLpModel::from_lp_with_scaling(&lp, true);
        let pushed = push_crossover_basis(&model, point, Budget::unbounded(), None);
        assert!(
            pushed.primal_pushes + pushed.primal_pivots > 0,
            "expected primal superbasic push activity on optimal face"
        );

        let mut solver = DualSimplexSolver::from_shared_model(model);
        let sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, Some(&pushed.basis), &det_cfg);
        assert_eq!(sol.status, LpStatus::Optimal);
        assert_eq!(
            sol.iters, 0,
            "pushed optimal-face basis should need 0 cleanup pivots, got {}",
            sol.iters
        );
        assert!((sol.obj_value - ref_sol.obj_value).abs() <= 1e-9);
        assert!(sol.safe_dual_bound.is_some());
        if let Some(db) = sol.safe_dual_bound {
            assert!(db.value() <= sol.obj_value + 1e-9);
        }
    }

    #[test]
    fn barrier_crossover_is_deterministic_and_honors_work_limit() {
        let lp = build_optimal_face_lp();
        let det_cfg = LpConfig {
            time_limit_s: f64::INFINITY,
            ..LpConfig::default()
        };
        let (_s1, sol1) = solve_lp_barrier_with_crossover(&lp, &det_cfg);
        let (_s2, sol2) = solve_lp_barrier_with_crossover(&lp, &det_cfg);

        assert_eq!(sol1.status, LpStatus::Optimal);
        assert_eq!(sol2.status, LpStatus::Optimal);
        assert_eq!(sol1.iters, sol2.iters);
        assert_eq!(sol1.obj_value.to_bits(), sol2.obj_value.to_bits());
        assert_eq!(sol1.basis.basic_vars, sol2.basis.basic_vars);
        assert_eq!(sol1.basis.var_status, sol2.basis.var_status);
        assert_eq!(
            sol1.safe_dual_bound.map(|d| d.value().to_bits()),
            sol2.safe_dual_bound.map(|d| d.value().to_bits())
        );

        let bar = solve_barrier(&lp, &BarrierConfig::default());
        assert!(bar.point.is_some());
        let Some(point) = bar.point.as_ref() else {
            return;
        };
        let model = ScaledLpModel::from_lp_with_scaling(&lp, true);
        let _session = crate::work::WorkSession::new(Some(1));
        let stopped = push_crossover_basis(&model, point, Budget::unbounded(), None);
        assert!(stopped.stopped_early);
    }

    fn build_tall_skinny_lp(sense: ObjSense) -> LpProblem {
        let vars = vec![
            Variable {
                name: "x0".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 5.0,
                obj: -3.5,
            },
            Variable {
                name: "x1".to_string(),
                var_type: VarType::Continuous,
                lb: -4.0,
                ub: 3.0,
                obj: -1.25,
            },
            Variable {
                name: "x2".to_string(),
                var_type: VarType::Continuous,
                lb: 1.0,
                ub: f64::INFINITY,
                obj: 2.0,
            },
            Variable {
                name: "x3".to_string(),
                var_type: VarType::Continuous,
                lb: f64::NEG_INFINITY,
                ub: 2.0,
                obj: 0.75,
            },
            Variable {
                name: "x4".to_string(),
                var_type: VarType::Continuous,
                lb: f64::NEG_INFINITY,
                ub: f64::INFINITY,
                obj: 0.5,
            },
            Variable {
                name: "x5".to_string(),
                var_type: VarType::Continuous,
                lb: 2.0,
                ub: 2.0,
                obj: 1.5,
            },
        ];
        let mut rows = Vec::new();
        for k in 0..18usize {
            let a0 = 1.0 + (k % 3) as f64 * 0.5;
            let a1 = if k % 2 == 0 { 1.0 } else { -0.5 };
            let a2 = 0.25 + (k % 4) as f64 * 0.25;
            let (row_sense, lhs, rhs) = match k % 4 {
                0 => (RowSense::Le, f64::NEG_INFINITY, 14.0 + k as f64),
                1 => (RowSense::Ge, -6.0 - (k % 5) as f64, f64::INFINITY),
                2 => (RowSense::Le, -8.0, 16.0 + k as f64),
                _ => (RowSense::Le, f64::NEG_INFINITY, 18.0 + k as f64),
            };
            rows.push(ConstraintRow {
                name: format!("r{k}"),
                sense: row_sense,
                lhs,
                rhs,
                cols: vec![
                    ColIdx(0),
                    ColIdx(1),
                    ColIdx(2),
                    ColIdx(3),
                    ColIdx(4),
                    ColIdx(5),
                ],
                vals: vec![a0, a1, a2, -0.5, 0.25, 1.0],
            });
        }
        rows.push(ConstraintRow {
            name: "eq0".to_string(),
            sense: RowSense::Eq,
            lhs: 4.0,
            rhs: 4.0,
            cols: vec![ColIdx(0), ColIdx(2), ColIdx(4)],
            vals: vec![1.0, 1.0, 1.0],
        });
        build_lp("tall_skinny", sense, 1.75, vars, rows)
    }

    #[test]
    fn dual_normal_barrier_crossover_matches_dual_on_tall_skinny_min_and_max_lps() {
        for sense in [ObjSense::Minimize, ObjSense::Maximize] {
            let lp = build_tall_skinny_lp(sense);
            assert!(is_tall_for_dual_barrier(&lp));
            let probed = probe_single_thread_barrier_form(
                &lp,
                true,
                DualizePolicy::Auto,
                DEFAULT_MAX_FACTOR_NNZ,
            );
            assert!(matches!(probed, Some((BarrierForm::Dual, _, Some(_)))));

            let ref_cfg = LpConfig {
                dualize: DualizePolicy::Disabled,
                ..LpConfig::default()
            };
            let ref_sol = solve_lp(&lp, &ref_cfg);
            assert_eq!(ref_sol.status, LpStatus::Optimal);

            for dualize in [DualizePolicy::Auto, DualizePolicy::Forced] {
                let cfg = LpConfig {
                    dualize,
                    ..LpConfig::default()
                };
                let (_solver, sol) = solve_lp_barrier_with_crossover(&lp, &cfg);
                assert_eq!(sol.status, LpStatus::Optimal);
                assert!(sol.safe_dual_bound.is_some());
                let tol = 1e-7 * (1.0 + ref_sol.obj_value.abs());
                assert!(
                    (sol.obj_value - ref_sol.obj_value).abs() <= tol,
                    "sense={sense:?} dualize={dualize:?}: got {} vs {}",
                    sol.obj_value,
                    ref_sol.obj_value
                );
                if let Some(db) = sol.safe_dual_bound {
                    match lp.orig_sense {
                        ObjSense::Minimize => assert!(db.value() <= sol.obj_value + tol),
                        ObjSense::Maximize => assert!(db.value() >= sol.obj_value - tol),
                    }
                }
                let warm = crate::lp::solve_lp_with_basis(&lp, &sol.basis, &ref_cfg);
                assert_eq!(warm.status, LpStatus::Optimal);
                assert_eq!(warm.iters, 0);
            }
        }
    }

    #[test]
    fn dual_normal_barrier_crossover_handles_infeasible_tall_lp_cleanly() {
        let vars = vec![
            Variable {
                name: "x0".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 1.0,
                obj: 1.0,
            },
            Variable {
                name: "x1".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 1.0,
                obj: 2.0,
            },
        ];
        let rows = vec![
            ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 0.5,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            },
            ConstraintRow {
                name: "r1".to_string(),
                sense: RowSense::Ge,
                lhs: 1.5,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            },
            ConstraintRow {
                name: "r2".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.0,
                cols: vec![ColIdx(0)],
                vals: vec![1.0],
            },
            ConstraintRow {
                name: "r3".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.0,
                cols: vec![ColIdx(1)],
                vals: vec![1.0],
            },
        ];
        let lp = build_lp("tall_infeas", ObjSense::Minimize, 0.0, vars, rows);
        let cfg = LpConfig {
            dualize: DualizePolicy::Forced,
            ..LpConfig::default()
        };
        let (_solver, sol) = solve_lp_barrier_with_crossover(&lp, &cfg);
        assert_eq!(sol.status, LpStatus::Infeasible);
    }
}
