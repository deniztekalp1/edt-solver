use crate::lp::barrier::{CentralBarrierConfig, solve_barrier_central_point};
use crate::lp::{LpConfig, LpStatus};
use crate::problem::{MipProblem, VarType};
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::search::diving::{DiveMode, try_diving_heuristic};
use crate::search::feas_jump::{FeasJumpConfig, FeasJumpInput, try_feasibility_jump_with_bounds};
use crate::search::heuristics::{HeurCtx, RoundingMode, try_rounding_heuristic};
use crate::search::root::{RootEnv, RootIterData, RootState};
use crate::search::root_heuristics::{accept_root, root_heur_ctx};
use crate::search::submip::{SubMipBudgetMode, SubMipReq, relative_gap, try_rens_submip};
use crate::search::types::to_min_obj;
use crate::stats::{HeurCallRecord, HeurOutcome, HeurPhase, LpTelemetry};
use crate::toggles::Component;

const CR_INT_TOL: f64 = 1e-6;
const MIN_GAP_TO_RUN: f64 = 0.01;
const MIN_ROWS_FOR_DAMPED_BARRIER: usize = 80;
const MIN_NNZ_FOR_DAMPED_BARRIER: usize = 1_000;
const MIN_FRAC_INTS_FOR_DAMPED_BARRIER: usize = 4;

const BARRIER_MAX_ITERS: u32 = 20;
const BARRIER_TOL: f64 = 1e-3;
const BARRIER_MAX_FACTOR_NNZ: usize = 2_500_000;
const BARRIER_MAX_FACTOR_FLOPS: u64 = 250_000_000;
const BARRIER_MAX_DENSE_COLS: usize = 64;
const BARRIER_WORK_CAP: u64 = 4_500_000_000;

const ROUND_REPAIR_WORK_MIN: u64 = 4_000_000;
const ROUND_REPAIR_WORK_MAX: u64 = 80_000_000;
const CENTRAL_FJ_WORK_CAP: u64 = 3_000_000;
const SNAP_LP_MAX_ITERS: u64 = 1_500;
const SNAP_LP_WORK_MIN: u64 = 4_000_000;
const SNAP_LP_WORK_MAX: u64 = 40_000_000;
const SNAP_DIVE_WORK_MIN: u64 = 4_000_000;
const SNAP_DIVE_WORK_MAX: u64 = 20_000_000;
const SNAP_RENS_WORK_CAP: u64 = 12_000_000;
const SNAP_RENS_MAX_NODES: u64 = 60;

struct CentralRunTracker {
    found_feasible: bool,
    improved: bool,
    cur_min_dual: f64,
}

impl CentralRunTracker {
    fn accept_candidate(
        &mut self,
        env: &RootEnv<'_>,
        st: &mut RootState<'_, '_>,
        sol: Vec<f64>,
        src: &str,
    ) -> bool {
        self.found_feasible = true;
        if accept_root(env, &mut st.inc, st.trace, sol, src).is_some() {
            self.improved = true;
            return true;
        }
        false
    }

    fn gap_exceeds(&self, st: &RootState<'_, '_>, threshold: f64) -> bool {
        st.inc
            .min_obj()
            .is_none_or(|bm| relative_gap(bm, self.cur_min_dual) > threshold)
    }
}

fn count_free_and_frac_ints(
    reduced: &MipProblem,
    lb: &[f64],
    ub: &[f64],
    x: &[f64],
) -> (usize, usize) {
    let mut free = 0usize;
    let mut frac = 0usize;
    for (j, v) in reduced.vars.iter().enumerate() {
        if matches!(v.var_type, VarType::Binary | VarType::Integer) && (ub[j] - lb[j]) > 0.5 {
            free += 1;
            let val = x[j];
            if (val - val.round()).abs() > CR_INT_TOL {
                frac += 1;
            }
        }
    }
    (free, frac)
}

fn cur_root_min_dual(env: &RootEnv<'_>, iter: &RootIterData) -> f64 {
    iter.root_sol.safe_dual_bound.map_or_else(
        || to_min_obj(env.orig_problem.obj_sense, iter.root_sol.obj_value) - 1e-6,
        |orig_db| orig_db.to_min(env.orig_problem.obj_sense).value(),
    )
}

enum CentralPointAttempt {
    Found(Vec<f64>),
    Failed,
    Skipped,
}

fn has_any_enabled_sub_heur(toggles: &crate::toggles::SolverToggles) -> bool {
    toggles.is_enabled(Component::Rounding)
        || toggles.is_enabled(Component::FeasJump)
        || toggles.is_enabled(Component::Diving)
        || toggles.is_enabled(Component::Rens)
}

fn obtain_central_point(
    env: &RootEnv<'_>,
    iter: &RootIterData,
    frac_s: usize,
) -> CentralPointAttempt {
    if let Some(ref p) = iter.central_primal {
        return CentralPointAttempt::Found(p.clone());
    }
    if !env.config.toggles.is_enabled(Component::Barrier)
        || frac_s < MIN_FRAC_INTS_FOR_DAMPED_BARRIER
        || iter.lean_lp.num_rows < MIN_ROWS_FOR_DAMPED_BARRIER
        || iter.lean_lp.row_vals.len() < MIN_NNZ_FOR_DAMPED_BARRIER
    {
        return CentralPointAttempt::Skipped;
    }
    let _work_guard = crate::work::WorkStopGuard::new(BARRIER_WORK_CAP);
    let cfg = CentralBarrierConfig {
        max_iters: BARRIER_MAX_ITERS,
        tol: BARRIER_TOL,
        max_factor_nnz: BARRIER_MAX_FACTOR_NNZ,
        max_factor_flops: BARRIER_MAX_FACTOR_FLOPS,
        max_dense_cols: BARRIER_MAX_DENSE_COLS,
        max_gondzio: 1,
        use_scaling: true,
        budget: env
            .budget
            .sub_budget_with_work(f64::INFINITY, BARRIER_WORK_CAP),
    };
    let bar = solve_barrier_central_point(&iter.lean_lp, &cfg);
    match bar.point {
        Some(pt) if bar.primal_rel_err < 0.05 && bar.gap_rel_err < 0.15 => {
            CentralPointAttempt::Found(pt.primal)
        }
        _ => CentralPointAttempt::Failed,
    }
}

fn run_central_rounding_repair(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    x_cent: &[f64],
    seed_off: u64,
    tracker: &mut CentralRunTracker,
) {
    if !env.config.toggles.is_enabled(Component::Rounding)
        || st.root_bound_fathoms()
        || env.budget.is_stopped()
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        return;
    }
    let work_cap = iter
        .root_lp_work
        .clamp(ROUND_REPAIR_WORK_MIN, ROUND_REPAIR_WORK_MAX);
    let _work_guard = crate::work::WorkStopGuard::new(work_cap);
    let ctx = HeurCtx {
        orig_problem: env.orig_problem,
        reduced: &st.reduced,
        map: &st.map,
        lp: &iter.lean_lp,
        cur_lb: &iter.lean_lp.col_lb,
        cur_ub: &iter.lean_lp.col_ub,
        lp_primal: x_cent,
        basis: &iter.root_sol.basis,
        down_locks: &iter.down_locks,
        up_locks: &iter.up_locks,
        budget: env.budget.sub_budget_with_work(f64::INFINITY, work_cap),
        seed: env.config.seed.wrapping_add(seed_off),
        best_min_obj: st.inc.min_obj(),
        max_repair_iters: (iter.root_lp_iters / 2).clamp(800, 4_000),
    };
    if let Some((_obj, sol)) = try_rounding_heuristic(
        &ctx,
        &mut iter.lean_solver,
        iter.has_continuous,
        RoundingMode::WithShifted,
        &mut st.metrics.lp_iters,
    ) {
        tracker.accept_candidate(env, st, sol, "root:central_round");
    }
}

fn run_central_feas_jump(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    x_cent: &[f64],
    work_cap: u64,
    seed_off: u64,
    tracker: &mut CentralRunTracker,
) {
    if !env.config.toggles.is_enabled(Component::FeasJump)
        || st.root_bound_fathoms()
        || !tracker.gap_exceeds(st, MIN_GAP_TO_RUN)
        || env.budget.is_stopped()
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        return;
    }
    let _work_guard = crate::work::WorkStopGuard::new(work_cap);
    let cfg = FeasJumpConfig {
        max_work_ops: work_cap,
        budget: env.budget.sub_budget_with_work(f64::INFINITY, work_cap),
        seed: env.config.seed.wrapping_add(seed_off),
        best_min_obj: st.inc.min_obj(),
    };
    let input = FeasJumpInput::root(
        env.orig_problem,
        &st.reduced,
        &st.map,
        &iter.lean_lp,
        Some(x_cent),
        cfg,
    );
    if let Some((_obj, sol)) = try_feasibility_jump_with_bounds(
        &input,
        Some(&mut iter.lean_solver),
        &mut st.metrics.lp_iters,
    ) {
        tracker.accept_candidate(env, st, sol, "root:central_round");
    }
}

fn build_snapped_bounds(
    reduced: &MipProblem,
    base_lb: &[f64],
    base_ub: &[f64],
    x_cent: &[f64],
    thresh: f64,
) -> (Vec<f64>, Vec<f64>, usize) {
    let mut fix_lb = base_lb.to_vec();
    let mut fix_ub = base_ub.to_vec();
    let mut n_fixed = 0usize;
    for (j, v) in reduced.vars.iter().enumerate() {
        if matches!(v.var_type, VarType::Binary | VarType::Integer) && (fix_ub[j] - fix_lb[j]) > 0.5
        {
            let r = x_cent[j].round().clamp(fix_lb[j], fix_ub[j]);
            if (x_cent[j] - r).abs() <= thresh {
                fix_lb[j] = r;
                fix_ub[j] = r;
                n_fixed += 1;
            }
        }
    }
    (fix_lb, fix_ub, n_fixed)
}

struct SnappedLp {
    lb: Vec<f64>,
    ub: Vec<f64>,
    primal: Vec<f64>,
}

fn run_snapped_rens(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &RootIterData,
    snap: &SnappedLp,
    tracker: &mut CentralRunTracker,
) {
    if !env.config.toggles.is_enabled(Component::Rens)
        || st.root_bound_fathoms()
        || !tracker.gap_exceeds(st, 0.05)
        || env.budget.is_stopped()
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        return;
    }
    let mut sub_lp = LpTelemetry::default();
    let _guard = crate::work::WorkStopGuard::new(SNAP_RENS_WORK_CAP);
    let req = SubMipReq {
        orig_problem: env.orig_problem,
        reduced: &st.reduced,
        map: &st.map,
        cur_lb: &snap.lb,
        cur_ub: &snap.ub,
        lp_primal: &snap.primal,
        lp_reduced_costs: Some(&iter.root_sol.reduced_costs),
        max_nodes: SNAP_RENS_MAX_NODES,
        max_lp_iters: None,
        budget_mode: SubMipBudgetMode::Standard,
        budget: env
            .budget
            .sub_budget_with_work(f64::INFINITY, SNAP_RENS_WORK_CAP),
        seed: env.config.seed.wrapping_add(1701),
        toggles: &env.config.toggles,
        root_lp_iters: iter.root_lp_iters,
        primal_cutoff: None,
    };
    let sub = try_rens_submip(&req, &mut st.metrics.lp_iters, &mut sub_lp);
    st.metrics.telemetry.lp.merge(&sub_lp);
    if let Some((_obj, sol)) = sub.into_solution() {
        tracker.accept_candidate(env, st, sol, "root:central_round");
    }
}

fn try_snap_round_and_dive(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    snap: &SnappedLp,
    basis: &crate::lp::Basis,
    seed_off: u64,
    tracker: &mut CentralRunTracker,
) {
    let allow_round = env.config.toggles.is_enabled(Component::Rounding);
    let allow_dive = env.config.toggles.is_enabled(Component::Diving);
    if !allow_round && !allow_dive {
        return;
    }
    let dive_cap = (iter.root_lp_work / 2).clamp(SNAP_DIVE_WORK_MIN, SNAP_DIVE_WORK_MAX);
    let _guard = crate::work::WorkStopGuard::new(dive_cap);
    let ctx = HeurCtx {
        orig_problem: env.orig_problem,
        reduced: &st.reduced,
        map: &st.map,
        lp: &iter.lean_lp,
        cur_lb: &snap.lb,
        cur_ub: &snap.ub,
        lp_primal: &snap.primal,
        basis,
        down_locks: &iter.down_locks,
        up_locks: &iter.up_locks,
        budget: env.budget.sub_budget_with_work(f64::INFINITY, dive_cap),
        seed: env.config.seed.wrapping_add(seed_off),
        best_min_obj: st.inc.min_obj(),
        max_repair_iters: 1_200,
    };
    let round_sol = if allow_round {
        try_rounding_heuristic(
            &ctx,
            &mut iter.lean_solver,
            iter.has_continuous,
            RoundingMode::WithShifted,
            &mut st.metrics.lp_iters,
        )
    } else {
        None
    };
    if let Some((_obj, sol)) = round_sol {
        tracker.accept_candidate(env, st, sol, "root:central_round");
    } else if allow_dive
        && tracker.gap_exceeds(st, 0.05)
        && let Some((_obj, sol)) = try_diving_heuristic(
            &ctx,
            &mut iter.lean_solver,
            DiveMode::CoeffLock,
            150,
            &mut st.metrics.lp_iters,
        )
    {
        tracker.accept_candidate(env, st, sol, "root:central_round");
    }
}

fn run_central_snapping(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    x_cent: &[f64],
    free_ints: usize,
    tracker: &mut CentralRunTracker,
) {
    let any_snap_consumer = env.config.toggles.is_enabled(Component::Rounding)
        || env.config.toggles.is_enabled(Component::Diving)
        || env.config.toggles.is_enabled(Component::Rens);
    if !any_snap_consumer
        || st.root_bound_fathoms()
        || !tracker.gap_exceeds(st, 0.02)
        || env.budget.is_stopped()
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        return;
    }

    let mut best_snap: Option<SnappedLp> = None;
    let mut last_fixed = 0usize;

    for (idx, thresh) in [2e-2_f64, 8e-2_f64].into_iter().enumerate() {
        if st.root_bound_fathoms()
            || !tracker.gap_exceeds(st, 0.02)
            || env.budget.is_stopped()
            || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
        {
            break;
        }
        let (fix_lb, fix_ub, n_fixed) = build_snapped_bounds(
            &st.reduced,
            &iter.lean_lp.col_lb,
            &iter.lean_lp.col_ub,
            x_cent,
            thresh,
        );
        if n_fixed < 2 || n_fixed == free_ints || n_fixed == last_fixed {
            continue;
        }
        last_fixed = n_fixed;

        let snap_lp_cap = (iter.root_lp_work / 2).clamp(SNAP_LP_WORK_MIN, SNAP_LP_WORK_MAX);
        let lp_sol = {
            let _guard = crate::work::WorkStopGuard::new(snap_lp_cap);
            let max_iters = env
                .budget
                .remaining_lp_iters(st.metrics.lp_iters, SNAP_LP_MAX_ITERS as usize)
                as u64;
            if max_iters == 0 {
                break;
            }
            let cfg = LpConfig {
                max_iters,
                time_limit_s: env.budget.lp_time_limit_s(f64::INFINITY),
                seed: env.config.seed.wrapping_add(1400 + idx as u64),
                dual_obj_cutoff: st.inc.min_obj().map(|b| b - 1e-7),
                safe_dual_mode: crate::lp::SafeDualPolicy::Skip,
                ..LpConfig::default()
            };
            iter.lean_solver
                .solve_with_bounds(&fix_lb, &fix_ub, Some(&iter.root_sol.basis), &cfg)
        };
        st.metrics.lp_iters += lp_sol.iters;
        if lp_sol.status != LpStatus::Optimal {
            continue;
        }

        let snap = SnappedLp {
            lb: fix_lb,
            ub: fix_ub,
            primal: lp_sol.primal,
        };
        try_snap_round_and_dive(
            env,
            st,
            iter,
            &snap,
            &lp_sol.basis,
            1500 + idx as u64,
            tracker,
        );
        if n_fixed * 4 >= free_ints {
            best_snap = Some(snap);
        }
    }

    if let Some(ref snap) = best_snap {
        run_snapped_rens(env, st, iter, snap, tracker);
    }
}

pub(super) fn run_central_rounding_phase(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
) {
    if restart_idx > 0
        || !env.config.enable_heuristics
        || !env.config.allows_submip()
        || !env.config.toggles.is_enabled(Component::CentralRound)
        || !has_any_enabled_sub_heur(&env.config.toggles)
        || st.root_bound_fathoms()
        || env.budget.is_stopped()
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        return;
    }

    let cur_min_dual = cur_root_min_dual(env, iter);
    if st
        .inc
        .min_obj()
        .is_some_and(|bm| relative_gap(bm, cur_min_dual) <= MIN_GAP_TO_RUN)
    {
        return;
    }

    let (free_ints, frac_s) = count_free_and_frac_ints(
        &st.reduced,
        &iter.lean_lp.col_lb,
        &iter.lean_lp.col_ub,
        &iter.root_sol.primal,
    );
    if frac_s < 2 {
        return;
    }

    let hctx = root_heur_ctx(HeurPhase::RootPreCut, st, iter);
    let work_before = crate::work::current();
    let lp_before = st.metrics.lp_iters;
    let mark = ProfileMark::start();

    let mut tracker = CentralRunTracker {
        found_feasible: false,
        improved: false,
        cur_min_dual,
    };

    match obtain_central_point(env, iter, frac_s) {
        CentralPointAttempt::Skipped => return,
        CentralPointAttempt::Failed => {}
        CentralPointAttempt::Found(x_cent) => {
            run_central_rounding_repair(env, st, iter, &x_cent, 1301, &mut tracker);
            run_central_feas_jump(
                env,
                st,
                iter,
                &x_cent,
                CENTRAL_FJ_WORK_CAP,
                1601,
                &mut tracker,
            );
            run_central_snapping(env, st, iter, &x_cent, free_ints, &mut tracker);
        }
    }

    let (dt, work_used) = mark.elapsed();
    let lp_iters_used = st.metrics.lp_iters.saturating_sub(lp_before);
    st.metrics
        .profiler
        .record_raw(ProfileComponent::Heuristics, 1, dt, work_used);
    st.metrics.heuristics_s += dt;
    let outcome = if tracker.improved {
        HeurOutcome::Improved
    } else if tracker.found_feasible {
        HeurOutcome::FeasibleNoImprove
    } else {
        HeurOutcome::NoSolution
    };
    let rec = HeurCallRecord {
        termination: None,
        phase: hctx.phase,
        component: Component::CentralRound.as_str().to_string(),
        work_before,
        work_used,
        lp_iters_used,
        fixing_rate_pct: None,
        compact_vars: 0,
        compact_nnz: 0,
        outcome,
        primal_before: hctx.primal_before,
        primal_after: st.inc.orig_obj(),
        dual_bound: hctx.dual_bound,
        pruned_tree_weight: 0.0,
    };
    st.metrics
        .telemetry
        .record_heur_call(rec, tracker.found_feasible, dt);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::lp::LpProblem;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::solve::{SolveConfig, solve_mip};
    use crate::stats::SolveStatus;
    use crate::toggles::SolverToggles;

    fn make_central_rounding_mip() -> MipProblem {
        let num_blocks = 24usize;
        let vars_per_block = 5usize;
        let n_bin = num_blocks * vars_per_block;
        let n_cont = num_blocks;
        let mut vars = Vec::with_capacity(n_bin + n_cont);
        for b in 0..num_blocks {
            for k in 0..vars_per_block {
                vars.push(Variable {
                    name: format!("x_{b}_{k}"),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 10.0 + ((b + k) % 3) as f64,
                });
            }
        }
        for b in 0..n_cont {
            vars.push(Variable {
                name: format!("y_{b}"),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 5.0,
                obj: 1.0,
            });
        }

        let mut rows = Vec::new();
        for b in 0..num_blocks {
            let base = b * vars_per_block;
            let y_col = ColIdx((n_bin + b) as u32);
            for k in 0..vars_per_block {
                let next_k = (k + 1) % vars_per_block;
                rows.push(ConstraintRow {
                    name: format!("link_{b}_{k}"),
                    sense: RowSense::Ge,
                    lhs: 1.0,
                    rhs: f64::INFINITY,
                    cols: vec![
                        ColIdx((base + k) as u32),
                        ColIdx((base + next_k) as u32),
                        y_col,
                    ],
                    vals: vec![1.0, 1.0, 0.25],
                });
            }
            let mut cols = Vec::new();
            let mut vals = Vec::new();
            for j in 0..10usize {
                let idx = (base + j * 3) % n_bin;
                if !cols.contains(&ColIdx(idx as u32)) {
                    cols.push(ColIdx(idx as u32));
                    vals.push(1.0 + (j % 3) as f64);
                }
            }
            cols.push(y_col);
            vals.push(1.0);
            rows.push(ConstraintRow {
                name: format!("cover_{b}"),
                sense: RowSense::Ge,
                lhs: 4.5,
                rhs: f64::INFINITY,
                cols,
                vals,
            });
        }
        for g in 0..16usize {
            let mut cols = Vec::new();
            let mut vals = Vec::new();
            for k in 0..30usize {
                let col = ColIdx(((g * 7 + k * 3) % n_bin) as u32);
                if !cols.contains(&col) {
                    cols.push(col);
                    vals.push(1.0);
                }
            }
            rows.push(ConstraintRow {
                name: format!("agg_{g}"),
                sense: RowSense::Ge,
                lhs: 10.0,
                rhs: f64::INFINITY,
                cols,
                vals,
            });
        }

        MipProblem::new(
            "central_round_synthetic".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn central_round_toggle_and_deterministic_repeatability() {
        let prob = make_central_rounding_mip();
        let lp = LpProblem::from_mip(&prob, None, None);
        assert!(lp.num_rows >= MIN_ROWS_FOR_DAMPED_BARRIER);
        assert!(lp.row_vals.len() >= MIN_NNZ_FOR_DAMPED_BARRIER);

        let mut off_toggles = SolverToggles::default();
        off_toggles.disable(Component::CentralRound);
        let out_off = solve_mip(
            &prob,
            &SolveConfig {
                toggles: off_toggles,
                deterministic: true,
                node_limit: Some(5),
                seed: 42,
                ..SolveConfig::default()
            },
        );
        assert!(
            !out_off
                .stats
                .telemetry
                .heuristics
                .contains_key("central_round"),
            "central_round must not run when disabled"
        );

        let cfg_on = SolveConfig {
            deterministic: true,
            node_limit: Some(5),
            seed: 42,
            ..SolveConfig::default()
        };
        let r1 = solve_mip(&prob, &cfg_on);
        let r2 = solve_mip(&prob, &cfg_on);

        assert!(
            matches!(
                r1.stats.status,
                SolveStatus::Optimal | SolveStatus::NodeLimit
            ),
            "unexpected status {:?}",
            r1.stats.status
        );
        assert!(r1.stats.primal_bound.is_some());
        if let (Some(pb), Some(db), Some(sol)) = (
            r1.stats.primal_bound,
            r1.stats.dual_bound,
            r1.solution.as_ref(),
        ) {
            let verified = crate::search::heuristics::verify_original_solution(&prob, &sol.values);
            assert!(verified.is_some());
            assert!(relative_gap(pb, db) < 0.25, "gap too wide: pb={pb} db={db}");
        }
        assert_eq!(
            r1.stats
                .telemetry
                .heuristics
                .get("central_round")
                .map(|h| h.calls),
            Some(1),
            "expected central_round telemetry call when enabled"
        );
        assert_eq!(r1.stats.work_units, r2.stats.work_units);
        assert_eq!(r1.stats.lp_iters, r2.stats.lp_iters);
        assert_eq!(r1.stats.nodes, r2.stats.nodes);
        assert_eq!(
            r1.stats.primal_bound.map(f64::to_bits),
            r2.stats.primal_bound.map(f64::to_bits)
        );
        assert_eq!(
            r1.stats.dual_bound.map(f64::to_bits),
            r2.stats.dual_bound.map(f64::to_bits)
        );
    }

    #[test]
    fn central_round_respects_transitive_barrier_and_sub_heuristic_toggles() {
        let prob = make_central_rounding_mip();

        let mut no_barrier = SolverToggles::default();
        no_barrier.disable(Component::Barrier);
        let out_no_bar = solve_mip(
            &prob,
            &SolveConfig {
                toggles: no_barrier,
                deterministic: true,
                node_limit: Some(5),
                seed: 42,
                ..SolveConfig::default()
            },
        );
        assert!(
            !out_no_bar
                .stats
                .telemetry
                .heuristics
                .contains_key("central_round"),
            "disabling barrier must prevent central_round from running damped barrier"
        );

        let mut no_sub_heurs = SolverToggles::default();
        for c in [
            Component::Rounding,
            Component::FeasJump,
            Component::Diving,
            Component::Rens,
        ] {
            no_sub_heurs.disable(c);
        }
        let out_no_sub = solve_mip(
            &prob,
            &SolveConfig {
                toggles: no_sub_heurs,
                deterministic: true,
                node_limit: Some(5),
                seed: 42,
                ..SolveConfig::default()
            },
        );
        assert!(
            !out_no_sub
                .stats
                .telemetry
                .heuristics
                .contains_key("central_round"),
            "disabling rounding/feas_jump/diving/rens must prevent central_round from running"
        );
    }
}
