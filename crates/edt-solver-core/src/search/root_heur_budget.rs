use super::root_dispatch::dispatch;
use crate::search::diving::{DIVE_MODE_COEFF_LOCK, try_diving_heuristic};
use crate::search::feas_jump::{FeasJumpConfig, try_feasibility_jump};
use crate::search::heuristics::{HeurCtx, try_rounding_heuristic};
use crate::search::root::{RootEnv, RootIterData, RootState};
use crate::search::root_heuristics::{
    ROOT_POLISH_MIN_GAP, accept_root, root_heur_ctx, run_root_feas_pump, run_root_lp_heur,
    run_root_rins_dive,
};
use crate::search::root_local_mip::{
    run_root_1opt_polish, run_root_2opt_swap_polish, run_root_local_mip_capped,
    run_root_rins_submip_loop, run_root_submip,
};
use crate::search::submip::{SubMipBudgetMode, relative_gap, try_rens_submip};
use crate::search::telemetry::run_recorded_heuristic;
use crate::search::types::to_min_obj;
use crate::stats::HeurPhase;
use crate::toggles::Component;

const BUDGETED_LOCAL_MIP_MIN_GAP: f64 = 0.05;
const BUDGETED_RINS_SECOND_PASS_MIN_GAP: f64 = 0.001;
const ROOT_RENS_MAX_NODES: u64 = 150;

#[allow(clippy::struct_field_names)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RootHeurWorkBudget {
    pub(super) pre_cut_round_cap: u64,
    pub(super) pre_cut_dive_cap: u64,
    pub(super) post_cut_round_cap: u64,
    pub(super) post_cut_dive_cap: u64,
    pub(super) feas_jump_cap: u64,
    pub(super) submip_call_cap: u64,
    pub(super) feas_pump_cap: u64,
    pub(super) polish_cap: u64,
}

impl RootHeurWorkBudget {
    #[must_use]
    pub(super) fn new(root_lp_work: u64, restart_idx: u32, has_incumbent: bool) -> Self {
        let pre_cut_round_cap = if root_lp_work > 8_000_000 {
            (root_lp_work / 2).clamp(4_000_000, 12_000_000)
        } else {
            root_lp_work.clamp(1_000_000, 4_000_000)
        };
        let pre_cut_dive_cap = root_lp_work.clamp(1_000_000, 4_000_000);
        let post_cut_round_cap = if root_lp_work > 8_000_000 {
            (root_lp_work / 2).clamp(4_000_000, 16_000_000)
        } else {
            root_lp_work.clamp(1_000_000, 4_000_000)
        };
        let post_cut_dive_cap = match (restart_idx == 0, has_incumbent) {
            (true, true) => root_lp_work.saturating_mul(2).clamp(2_000_000, 8_000_000),
            (true, false) => root_lp_work.saturating_mul(3).clamp(4_000_000, 12_000_000),
            (false, _) => root_lp_work.clamp(1_500_000, 4_000_000),
        };
        let feas_jump_cap = Self::feas_jump_work_cap(has_incumbent);
        let submip_call_cap = if restart_idx == 0 {
            root_lp_work.saturating_mul(4).clamp(12_000_000, 80_000_000)
        } else {
            root_lp_work.saturating_mul(2).clamp(6_000_000, 40_000_000)
        };
        let feas_pump_cap = root_lp_work.saturating_mul(3).clamp(5_000_000, 12_000_000);
        let polish_cap = root_lp_work.saturating_mul(2).clamp(3_000_000, 8_000_000);
        Self {
            pre_cut_round_cap,
            pre_cut_dive_cap,
            post_cut_round_cap,
            post_cut_dive_cap,
            feas_jump_cap,
            submip_call_cap,
            feas_pump_cap,
            polish_cap,
        }
    }

    #[inline]
    #[must_use]
    pub(super) const fn feas_jump_work_cap(has_incumbent: bool) -> u64 {
        if has_incumbent { 1_000_000 } else { 2_500_000 }
    }

    #[inline]
    #[must_use]
    pub(super) const fn rens_submip_params() -> (u64, SubMipBudgetMode) {
        (ROOT_RENS_MAX_NODES, SubMipBudgetMode::Expanded)
    }

    #[inline]
    #[must_use]
    pub(super) fn remaining(deadline: u64) -> u64 {
        deadline.saturating_sub(crate::work::current())
    }
}

const fn budgeted_dive_modes(restart_idx: u32, started_with_inc: bool) -> &'static [u8] {
    match (started_with_inc, restart_idx == 0) {
        (true, false) => &[0, 2],
        _ => &[DIVE_MODE_COEFF_LOCK, 0, 1, 2],
    }
}

fn run_capped_lp_heur<F>(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    comp_src: (Component, HeurPhase, &str),
    opts: (bool, u64, Option<f64>, u64),
    f: F,
) -> bool
where
    F: FnOnce(&HeurCtx<'_>, &mut crate::lp::DualSimplexSolver, &mut u64) -> Option<(f64, Vec<f64>)>,
{
    let (use_lean, seed, best_min_obj, work_cap) = opts;
    if work_cap == 0 || env.budget.is_stopped() || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        return false;
    }
    let _work_guard = crate::work::WorkStopGuard::new(work_cap);
    run_root_lp_heur(
        env,
        st,
        iter,
        comp_src,
        (use_lean, seed, best_min_obj, work_cap),
        f,
    )
}

pub(super) fn run_budgeted_pre_cut_heuristics(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
) {
    let caps = RootHeurWorkBudget::new(iter.root_lp_work, restart_idx, st.inc.min_obj().is_some());
    let best_min_snap = st.inc.min_obj();
    let has_cont = iter.has_continuous;
    run_capped_lp_heur(
        env,
        st,
        iter,
        (
            Component::Rounding,
            HeurPhase::RootPreCut,
            "root_pre_cut:rounding",
        ),
        (
            true,
            env.config.seed.wrapping_add(u64::from(restart_idx) * 31),
            best_min_snap,
            caps.pre_cut_round_cap,
        ),
        |ctx, solver, iters| try_rounding_heuristic(ctx, solver, has_cont, true, iters),
    );

    if st.inc.min_obj().is_none() {
        run_capped_lp_heur(
            env,
            st,
            iter,
            (
                Component::Diving,
                HeurPhase::RootPreCut,
                "root_pre_cut:diving",
            ),
            (
                true,
                env.config.seed.wrapping_add(11),
                None,
                caps.pre_cut_dive_cap,
            ),
            |ctx, solver, iters| {
                try_diving_heuristic(ctx, solver, DIVE_MODE_COEFF_LOCK, 200, iters)
            },
        );
    }

    let cur_min_dual = iter.root_sol.safe_dual_bound.map_or_else(
        || to_min_obj(env.orig_problem.obj_sense, iter.root_sol.obj_value) - 1e-6,
        |orig_db| orig_db.to_min(env.orig_problem.obj_sense).value(),
    );
    if let Some(best_min) = st.inc.min_obj()
        && relative_gap(best_min, cur_min_dual) > ROOT_POLISH_MIN_GAP
    {
        run_root_2opt_swap_polish(
            env,
            st,
            iter,
            (restart_idx, HeurPhase::RootPreCut),
            20,
            caps.pre_cut_round_cap,
        );
    }
    crate::search::central_round::run_central_rounding_phase(env, st, iter, restart_idx);
    st.metrics
        .telemetry
        .lp
        .merge(&iter.lean_solver.take_telemetry());
}

pub(super) fn run_budgeted_root_heuristics_phase(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
) {
    let inc_before_phase = st.inc.min_obj();
    let initial =
        RootHeurWorkBudget::new(iter.root_lp_work, restart_idx, inc_before_phase.is_some());
    let available = dispatch(
        env,
        st,
        iter,
        restart_idx,
        (initial.post_cut_round_cap, initial.post_cut_dive_cap),
    );
    let mut caps =
        RootHeurWorkBudget::new(iter.root_lp_work, restart_idx, st.inc.min_obj().is_some());
    caps.post_cut_dive_cap = caps.post_cut_dive_cap.min(available);
    if caps.post_cut_dive_cap > 0 && !st.root_bound_fathoms() {
        run_budgeted_root_diving_phase(env, st, iter, restart_idx, caps);
    }

    if env.config.allow_submip && !st.root_bound_fathoms() {
        run_budgeted_heavy_heuristics(env, st, iter, restart_idx, inc_before_phase, caps);
    }

    st.metrics
        .telemetry
        .lp
        .merge(&iter.lean_solver.take_telemetry());
    st.metrics
        .telemetry
        .lp
        .merge(&iter.lp_solver.take_telemetry());
}

fn run_budgeted_root_diving_phase(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
    caps: RootHeurWorkBudget,
) {
    if caps.post_cut_dive_cap == 0 {
        return;
    }
    let started_with_inc = st.inc.min_obj().is_some();
    let stop_on_first_inc = !started_with_inc;
    let modes = budgeted_dive_modes(restart_idx, started_with_inc);
    let dive_deadline = crate::work::current().saturating_add(caps.post_cut_dive_cap);
    let mut zero_yield_dives = 0u8;
    for &mode in modes {
        let rem_work = RootHeurWorkBudget::remaining(dive_deadline);
        if rem_work == 0
            || env.budget.is_stopped()
            || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
            || zero_yield_dives >= 2
            || st.root_bound_fathoms()
        {
            break;
        }
        if stop_on_first_inc && st.inc.min_obj().is_some() {
            break;
        }
        let cur_tight_inc = st
            .inc
            .min_obj()
            .is_some_and(|bm| relative_gap(bm, st.root_min_dual) <= 0.05);
        let dive_steps = if mode == DIVE_MODE_COEFF_LOCK && !cur_tight_inc {
            320
        } else {
            160
        };
        let seed = env
            .config
            .seed
            .wrapping_add(u64::from(mode) + u64::from(restart_idx) * 17);
        let improved = run_capped_lp_heur(
            env,
            st,
            iter,
            (Component::Diving, HeurPhase::RootPostCut, "root:diving"),
            (false, seed, None, rem_work),
            |ctx, solver, iters| try_diving_heuristic(ctx, solver, mode, dive_steps, iters),
        );
        if improved {
            zero_yield_dives = 0;
        } else {
            zero_yield_dives += 1;
        }
        if stop_on_first_inc && st.inc.min_obj().is_some() {
            break;
        }
    }
}

fn run_budgeted_heavy_heuristics(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
    inc_before_phase: Option<f64>,
    caps: RootHeurWorkBudget,
) {
    if restart_idx == 0 {
        run_budgeted_feas_jump(env, st, iter);
        run_root_feas_pump(env, st, iter, caps.feas_pump_cap);
        run_budgeted_rens(env, st, iter, caps.submip_call_cap);
        run_root_local_mip_capped(env, st, iter, BUDGETED_LOCAL_MIP_MIN_GAP, caps.polish_cap);
    }

    run_budgeted_incumbent_polish(env, st, iter, restart_idx, inc_before_phase, caps);
}

fn run_budgeted_feas_jump(env: &RootEnv<'_>, st: &mut RootState<'_, '_>, iter: &mut RootIterData) {
    let need_fj = !st.root_bound_fathoms()
        && st
            .inc
            .min_obj()
            .is_none_or(|best_min| (best_min - st.root_min_dual) > 0.05 * (1.0 + best_min.abs()));
    if !need_fj || env.budget.is_stopped() || env.budget.lp_iters_exceeded(st.metrics.lp_iters) {
        return;
    }
    let work_budget = RootHeurWorkBudget::feas_jump_work_cap(st.inc.min_obj().is_some());
    let best_min_snap = st.inc.min_obj();
    let hctx = root_heur_ctx(HeurPhase::RootPostCut, st, iter);
    let _work_guard = crate::work::WorkStopGuard::new(work_budget);
    run_recorded_heuristic(
        Component::FeasJump,
        env.config.toggles.is_enabled(Component::FeasJump),
        hctx,
        &mut st.metrics,
        |iters| {
            try_feasibility_jump(
                env.orig_problem,
                &st.reduced,
                &st.map,
                &iter.lean_lp,
                Some(&iter.root_sol.primal),
                Some(&mut iter.lean_solver),
                FeasJumpConfig {
                    max_work_ops: work_budget,
                    budget: env.budget.sub_budget_with_work(f64::INFINITY, work_budget),
                    seed: env.config.seed.wrapping_add(733),
                    best_min_obj: best_min_snap,
                },
                iters,
            )
        },
        |sol| accept_root(env, &mut st.inc, st.trace, sol, "root:feas_jump"),
    );
}

fn run_budgeted_rens(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &RootIterData,
    call_cap: u64,
) {
    let need_rens = !st.root_bound_fathoms();
    if !need_rens
        || call_cap == 0
        || env.budget.is_stopped()
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
    {
        return;
    }
    let (max_nodes, mode) = RootHeurWorkBudget::rens_submip_params();
    run_root_submip(
        env,
        st,
        iter,
        Component::Rens,
        (max_nodes, env.config.seed.wrapping_add(503), mode),
        call_cap,
        try_rens_submip,
    );
}

fn run_budgeted_incumbent_polish(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
    inc_before_phase: Option<f64>,
    caps: RootHeurWorkBudget,
) {
    run_root_rins_dive(env, st, iter, restart_idx, caps.polish_cap);

    let inc_changed = match (inc_before_phase, st.inc.min_obj()) {
        (None, Some(_)) => true,
        (Some(old), Some(cur)) => cur < old - 1e-9,
        _ => false,
    };
    run_root_1opt_polish(env, st, iter, restart_idx, inc_changed, caps.polish_cap);
    if (restart_idx == 0 || inc_changed) && st.inc.min_obj().is_some() && !st.root_bound_fathoms() {
        run_root_2opt_swap_polish(
            env,
            st,
            iter,
            (restart_idx, HeurPhase::RootPostCut),
            35,
            caps.polish_cap,
        );
    }
    if restart_idx > 0 && inc_changed {
        st.rins_fix_adapter.on_new_incumbent();
    }
    run_root_rins_submip_loop(
        env,
        st,
        iter,
        restart_idx,
        BUDGETED_RINS_SECOND_PASS_MIN_GAP,
        caps.submip_call_cap,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_scaling_and_caps_stay_strictly_bounded_for_small_mid_and_huge_root_lp() {
        let tiny_no_inc = RootHeurWorkBudget::new(0, 0, false);
        assert_eq!(tiny_no_inc.pre_cut_round_cap, 1_000_000);
        assert_eq!(tiny_no_inc.pre_cut_dive_cap, 1_000_000);
        assert_eq!(tiny_no_inc.post_cut_round_cap, 1_000_000);
        assert_eq!(tiny_no_inc.post_cut_dive_cap, 4_000_000);
        assert_eq!(tiny_no_inc.feas_jump_cap, 2_500_000);
        assert_eq!(tiny_no_inc.submip_call_cap, 12_000_000);
        assert_eq!(tiny_no_inc.feas_pump_cap, 5_000_000);
        assert_eq!(tiny_no_inc.polish_cap, 3_000_000);

        let tiny_with_inc = RootHeurWorkBudget::new(100, 0, true);
        assert_eq!(tiny_with_inc.post_cut_dive_cap, 2_000_000);
        assert_eq!(tiny_with_inc.feas_jump_cap, 1_000_000);
        assert_eq!(tiny_with_inc.submip_call_cap, 12_000_000);
        assert_eq!(tiny_with_inc.feas_pump_cap, 5_000_000);
        assert_eq!(tiny_with_inc.polish_cap, 3_000_000);

        let mid_no_inc = RootHeurWorkBudget::new(3_000_000, 0, false);
        assert_eq!(mid_no_inc.pre_cut_round_cap, 3_000_000);
        assert_eq!(mid_no_inc.pre_cut_dive_cap, 3_000_000);
        assert_eq!(mid_no_inc.post_cut_round_cap, 3_000_000);
        assert_eq!(mid_no_inc.post_cut_dive_cap, 9_000_000);
        assert_eq!(mid_no_inc.submip_call_cap, 12_000_000);
        assert_eq!(mid_no_inc.feas_pump_cap, 9_000_000);
        assert_eq!(mid_no_inc.polish_cap, 6_000_000);

        let mid_with_inc = RootHeurWorkBudget::new(4_000_000, 0, true);
        assert_eq!(mid_with_inc.post_cut_dive_cap, 8_000_000);
        assert_eq!(mid_with_inc.submip_call_cap, 16_000_000);
        assert_eq!(mid_with_inc.feas_pump_cap, 12_000_000);
        assert_eq!(mid_with_inc.polish_cap, 8_000_000);

        let huge_no_inc = RootHeurWorkBudget::new(u64::MAX, 0, false);
        assert_eq!(huge_no_inc.pre_cut_round_cap, 12_000_000);
        assert_eq!(huge_no_inc.pre_cut_dive_cap, 4_000_000);
        assert_eq!(huge_no_inc.post_cut_round_cap, 16_000_000);
        assert_eq!(huge_no_inc.post_cut_dive_cap, 12_000_000);
        assert_eq!(huge_no_inc.submip_call_cap, 80_000_000);
        assert_eq!(huge_no_inc.feas_pump_cap, 12_000_000);
        assert_eq!(huge_no_inc.polish_cap, 8_000_000);

        let huge_with_inc = RootHeurWorkBudget::new(u64::MAX, 0, true);
        assert_eq!(huge_with_inc.post_cut_dive_cap, 8_000_000);
        assert_eq!(huge_with_inc.submip_call_cap, 80_000_000);

        let restart_tiny = RootHeurWorkBudget::new(0, 1, true);
        assert_eq!(restart_tiny.post_cut_dive_cap, 1_500_000);
        assert_eq!(restart_tiny.submip_call_cap, 6_000_000);
        assert_eq!(restart_tiny.feas_pump_cap, 5_000_000);
        assert_eq!(restart_tiny.polish_cap, 3_000_000);

        let restart_mid = RootHeurWorkBudget::new(3_500_000, 1, false);
        assert_eq!(restart_mid.post_cut_dive_cap, 3_500_000);
        assert_eq!(restart_mid.submip_call_cap, 7_000_000);

        let restart_huge = RootHeurWorkBudget::new(u64::MAX, 2, false);
        assert_eq!(restart_huge.post_cut_dive_cap, 4_000_000);
        assert_eq!(restart_huge.submip_call_cap, 40_000_000);
    }

    #[test]
    fn dive_modes_and_remaining_deadline_match_restart_and_incumbent_state() {
        assert_eq!(
            budgeted_dive_modes(0, true),
            &[DIVE_MODE_COEFF_LOCK, 0, 1, 2]
        );
        assert_eq!(
            budgeted_dive_modes(0, false),
            &[DIVE_MODE_COEFF_LOCK, 0, 1, 2]
        );
        assert_eq!(budgeted_dive_modes(1, true), &[0, 2]);
        assert_eq!(
            budgeted_dive_modes(1, false),
            &[DIVE_MODE_COEFF_LOCK, 0, 1, 2]
        );

        let _session = crate::work::WorkSession::new(None);
        crate::work::add(200);
        let deadline = crate::work::current().saturating_add(300);
        assert_eq!(RootHeurWorkBudget::remaining(deadline), 300);

        crate::work::add(120);
        assert_eq!(RootHeurWorkBudget::remaining(deadline), 180);

        crate::work::add(250);
        assert_eq!(RootHeurWorkBudget::remaining(deadline), 0);
    }

    #[test]
    fn root_heuristic_budgets_and_solve_trace_are_invariant_to_time_limit() {
        use crate::index::ColIdx;
        use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
        use crate::solve::{SolveConfig, solve_mip};

        assert_eq!(
            RootHeurWorkBudget::rens_submip_params(),
            (ROOT_RENS_MAX_NODES, SubMipBudgetMode::Expanded)
        );
        assert_eq!(RootHeurWorkBudget::feas_jump_work_cap(false), 2_500_000);
        assert_eq!(RootHeurWorkBudget::feas_jump_work_cap(true), 1_000_000);

        let num_bins = 24usize;
        let mut vars: Vec<Variable> = (0..num_bins)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -((j % 7) as f64 + 1.5),
            })
            .collect();
        vars.push(Variable {
            name: "s".to_string(),
            var_type: VarType::Continuous,
            lb: 0.0,
            ub: 5.0,
            obj: 0.25,
        });
        let mut rows = Vec::new();
        for g in 0..8usize {
            let mut cols = Vec::new();
            let mut vals = Vec::new();
            for k in 0..6usize {
                let j = (g * 3 + k) % num_bins;
                cols.push(ColIdx(j as u32));
                vals.push(((k + g) % 4 + 2) as f64);
            }
            cols.push(ColIdx(num_bins as u32));
            vals.push(-1.0);
            rows.push(ConstraintRow {
                name: format!("c{g}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 7.5,
                cols,
                vals,
            });
        }
        let prob = MipProblem::new(
            "root_heur_tl_invariance".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );

        let run = |time_limit_s: f64, deterministic: bool, clock_scale: f64| {
            let out = solve_mip(
                &prob,
                &SolveConfig {
                    time_limit_s,
                    deterministic,
                    clock_scale,
                    node_limit: Some(5),
                    seed: 42,
                    ..SolveConfig::default()
                },
            );
            let heur_work: Vec<(String, u64, u64, u64)> = out
                .stats
                .telemetry
                .heuristics
                .iter()
                .map(|(k, v)| (k.clone(), v.calls, v.work_units, v.lp_iters))
                .collect();
            (
                out.stats.status,
                out.stats.work_units,
                out.stats.lp_iters,
                out.stats.primal_bound.map(f64::to_bits),
                out.stats.dual_bound.map(f64::to_bits),
                heur_work,
            )
        };

        let r_10s = run(10.0, false, 1.0);
        let r_120s = run(120.0, false, 1.0);
        let r_inf = run(f64::INFINITY, false, 1.0);
        let r_det = run(10.0, true, 1.0);
        let r_scaled = run(120.0, false, 25.0);

        assert!(!r_10s.5.is_empty(), "expected root heuristics to execute");
        assert_eq!(r_10s, r_120s, "10s vs 120s timed runs diverged");
        assert_eq!(r_10s, r_inf, "10s vs infinite time limit diverged");
        assert_eq!(r_10s, r_det, "timed vs deterministic runs diverged");
        assert_eq!(r_10s, r_scaled, "1x vs 25x clock-scaled runs diverged");
    }
}
