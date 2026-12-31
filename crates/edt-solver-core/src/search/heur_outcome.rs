use crate::budget::Budget;
use crate::lp::LpStatus;
use crate::presolve::{PresolveStatus, presolve_mip_with_options};
use crate::problem::MipProblem;
use crate::search::heuristics::verify_original_solution;
use crate::search::submip::{
    CompactSubMip, SubMipBudgetMode, SubMipCaps, SubMipReq, try_rins_submip,
};
use crate::search::telemetry::{HeurRecordCtx, run_recorded_submip_heuristic};
use crate::search::types::{SearchConfig, SearchProblem};
use crate::search::{TreeEnv, TreeState, run_branch_and_bound};
use crate::stats::{HeurOutcome, LpTelemetry, SolveStatus};
use crate::toggles::Component;

#[derive(Debug, Clone)]
pub(in crate::search) struct RawSubMipResult {
    pub(in crate::search) solution: Option<Vec<f64>>,
    pub(in crate::search) outcome: HeurOutcome,
    pub(in crate::search) termination: Option<SolveStatus>,
}

#[derive(Debug, Clone, PartialEq)]
pub(in crate::search) struct SubMipOutcome {
    pub(in crate::search) solution: Option<(f64, Vec<f64>)>,
    pub(in crate::search) outcome: HeurOutcome,
    pub(in crate::search) termination: Option<SolveStatus>,
    pub(in crate::search) fixing_rate_pct: Option<f64>,
    pub(in crate::search) compact_vars: usize,
    pub(in crate::search) compact_nnz: usize,
}

impl SubMipOutcome {
    #[inline]
    pub(in crate::search) const fn skipped(
        outcome: HeurOutcome,
        fixing_rate_pct: Option<f64>,
    ) -> Self {
        Self {
            solution: None,
            termination: None,
            outcome,
            fixing_rate_pct,
            compact_vars: 0,
            compact_nnz: 0,
        }
    }

    #[inline]
    pub(in crate::search) const fn plain_feasible(sol: (f64, Vec<f64>)) -> Self {
        Self {
            solution: Some(sol),
            termination: None,
            outcome: HeurOutcome::FeasibleNoImprove,
            fixing_rate_pct: None,
            compact_vars: 0,
            compact_nnz: 0,
        }
    }

    #[inline]
    pub(in crate::search) const fn from_compact(
        solution: Option<(f64, Vec<f64>)>,
        raw_outcome: HeurOutcome,
        termination: Option<SolveStatus>,
        fixing_rate_pct: Option<f64>,
        compact_vars: usize,
        compact_nnz: usize,
    ) -> Self {
        let outcome = if solution.is_none()
            && matches!(
                raw_outcome,
                HeurOutcome::SubMipOptimalNoImprove | HeurOutcome::FeasibleNoImprove
            ) {
            HeurOutcome::NoSolution
        } else {
            raw_outcome
        };
        Self {
            solution,
            outcome,
            termination,
            fixing_rate_pct,
            compact_vars,
            compact_nnz,
        }
    }
}

#[inline]
pub(in crate::search) fn fixing_rate_pct(fixed_cnt: usize, int_cnt: usize) -> Option<f64> {
    (int_cnt > 0).then(|| (fixed_cnt as f64) * 100.0 / (int_cnt as f64))
}

#[inline]
pub(in crate::search) const fn outcome_from_solve_status(
    status: SolveStatus,
    has_solution: bool,
) -> HeurOutcome {
    match status {
        SolveStatus::Optimal => {
            if has_solution {
                HeurOutcome::SubMipOptimalNoImprove
            } else {
                HeurOutcome::NoSolution
            }
        }
        SolveStatus::Infeasible => HeurOutcome::Infeasible,
        SolveStatus::WorkLimit => HeurOutcome::WorkLimit,
        SolveStatus::NodeLimit => HeurOutcome::NodeLimit,
        SolveStatus::IterationLimit => HeurOutcome::LpIterLimit,
        SolveStatus::TimeLimit | SolveStatus::Interrupted => HeurOutcome::TimeLimit,
        SolveStatus::Unbounded | SolveStatus::Unknown => {
            if has_solution {
                HeurOutcome::FeasibleNoImprove
            } else {
                HeurOutcome::NoSolution
            }
        }
    }
}

#[inline]
pub(in crate::search) fn budget_skip_outcome(budget: Budget, lp_iters: u64) -> HeurOutcome {
    if budget.lp_iters_exceeded(lp_iters) {
        HeurOutcome::LpIterLimit
    } else if budget.is_work_exceeded() {
        HeurOutcome::WorkLimit
    } else {
        HeurOutcome::TimeLimit
    }
}

fn run_submip_bnb(
    req: &SubMipReq<'_>,
    sub_prob: &SearchProblem<'_>,
    sub_budget: Budget,
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> RawSubMipResult {
    let sub_cfg = SearchConfig {
        time_limit_s: sub_budget.remaining_secs(),
        seed: req.seed,
        threads: 1,
        verbose: false,
        enable_strong_branching: false,
        enable_heuristics: true,
        max_nodes: Some(req.max_nodes),
        allow_submip: false,
        toggles: req.toggles.without_tree_cuts(),
        lp_method: crate::lp::LpMethod::DualSimplex,
        shadow_cut_pool: false,
        initial_primal_cutoff: req.primal_cutoff,
    };
    let sub_out = run_branch_and_bound(sub_prob, &sub_cfg, None, sub_budget, Vec::new(), None);
    *lp_iters += sub_out.lp_iters;
    lp_tel.merge(&sub_out.telemetry.lp);
    let outcome = outcome_from_solve_status(sub_out.status, sub_out.solution.is_some());
    RawSubMipResult {
        solution: sub_out.solution,
        termination: Some(sub_out.status),
        outcome,
    }
}

fn presolve_submip(
    req: &SubMipReq<'_>,
    sub_mip: &MipProblem,
    sub_budget: Budget,
) -> crate::presolve::PresolveOutput {
    let mut sub_toggles = req.toggles.clone();
    sub_toggles.disable(Component::BlockProjection);
    sub_toggles.disable(Component::AssignmentPricing);
    let light_pre = sub_mip.num_vars() > 4_000;
    if light_pre {
        for c in [
            Component::Probing,
            Component::PairedProbe,
            Component::Sparsify,
            Component::DomCols,
            Component::RowEnum,
            Component::DisjSimplify,
            Component::IntegerDiv,
            Component::Gf2,
            Component::ParallelCols,
            Component::Cliques,
            Component::CliqueStrengthen,
            Component::Implications,
            Component::RowAggregation,
        ] {
            sub_toggles.disable(c);
        }
    } else if sub_mip.num_vars() > 500 {
        sub_toggles.disable(Component::Probing);
    }
    let pre_budget = if light_pre {
        sub_budget.sub_budget_with_work(f64::INFINITY, 6_000_000)
    } else {
        sub_budget
    };
    presolve_mip_with_options(sub_mip, None, pre_budget, &sub_toggles)
}

pub(in crate::search) fn solve_submip_raw(
    req: &SubMipReq<'_>,
    sub_mip: &MipProblem,
    caps: SubMipCaps,
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> RawSubMipResult {
    let local_cap = match (caps.local_lp_iter_cap, req.max_lp_iters) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    let eff_lp_cap = match (req.budget.lp_iter_limit(), local_cap) {
        (Some(glob), Some(loc)) => Some(glob.saturating_sub(*lp_iters).min(loc)),
        (Some(glob), None) => Some(glob.saturating_sub(*lp_iters)),
        (None, Some(loc)) => Some(loc),
        (None, None) => None,
    };
    if eff_lp_cap == Some(0) {
        return RawSubMipResult {
            solution: None,
            termination: None,
            outcome: HeurOutcome::LpIterLimit,
        };
    }
    let sub_budget = Budget::from_config(
        req.budget.is_deterministic(),
        req.budget.remaining_secs(),
        Some(req.max_nodes),
        eff_lp_cap,
    )
    .with_work_limit(req.budget.work_limit())
    .with_clock_scale(req.budget.clock_scale());

    let sub_pre = presolve_submip(req, sub_mip, sub_budget);
    match sub_pre.status {
        PresolveStatus::Infeasible => RawSubMipResult {
            solution: None,
            termination: Some(SolveStatus::Infeasible),
            outcome: HeurOutcome::Infeasible,
        },
        PresolveStatus::Solved => {
            let termination = sub_pre
                .fixed_solution
                .is_some()
                .then_some(SolveStatus::Optimal);
            let outcome = if sub_pre.fixed_solution.is_some() {
                HeurOutcome::SubMipOptimalNoImprove
            } else {
                HeurOutcome::NoSolution
            };
            RawSubMipResult {
                solution: sub_pre.fixed_solution,
                termination,
                outcome,
            }
        }
        PresolveStatus::Reduced => {
            if sub_pre.reduced.num_vars() > caps.max_vars
                || sub_pre.reduced.num_rows() > caps.max_rows
            {
                return RawSubMipResult {
                    solution: None,
                    termination: None,
                    outcome: HeurOutcome::CompactCapExceeded,
                };
            }
            let sub_prob = SearchProblem {
                orig: sub_mip,
                reduced: &sub_pre.reduced,
                map: &sub_pre.map,
                initial_conflicts: &sub_pre.binary_conflicts,
                block_proj_cert: None,
            };
            run_submip_bnb(req, &sub_prob, sub_budget, lp_iters, lp_tel)
        }
    }
}

pub(in crate::search) fn solve_compact_submip(
    req: &SubMipReq<'_>,
    compact: &CompactSubMip,
    caps: SubMipCaps,
    fix_pct: Option<f64>,
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> SubMipOutcome {
    let raw = solve_submip_raw(req, &compact.mip, caps, lp_iters, lp_tel);
    let sol = raw.solution.and_then(|sub_sol| {
        let orig_sol = req.map.try_unmap_solution(&compact.expand(&sub_sol)).ok()?;
        verify_original_solution(req.orig_problem, &orig_sol).map(|obj| (obj, orig_sol))
    });
    SubMipOutcome::from_compact(
        sol,
        raw.outcome,
        raw.termination,
        fix_pct,
        compact.mip.num_vars(),
        compact.mip.num_nnz(),
    )
}

pub(in crate::search) fn maybe_run_parallel_rins(env: &TreeEnv<'_>, st: &mut TreeState<'_, '_>) {
    if !env.config.enable_heuristics
        || !env.config.allow_submip
        || st.nodes_processed < st.next_par_rins_nodes
    {
        return;
    }
    let Some(inc_sol) = st.inc.clone_orig_sol() else {
        return;
    };
    st.next_par_rins_nodes = st.next_par_rins_nodes.saturating_mul(2);
    if env.budget.is_stopped()
        || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
        || !env.config.toggles.is_enabled(Component::RinsSubmip)
    {
        return;
    }
    let Some(top) = st.open_nodes.peek().cloned() else {
        return;
    };
    if !st.inc.has_verified_solution() || st.inc.bound_fathoms(top.dual_bound) {
        return;
    }
    let top_id = top.id;
    let Some((r_sol, r_lb, r_ub)) = st.solve_top_node_lp_for_rins(env, &top) else {
        return;
    };
    if r_sol.status == LpStatus::Optimal && !env.budget.lp_iters_exceeded(st.metrics.lp_iters) {
        let rins_budget = match env.budget.lp_iter_limit() {
            Some(lim) => {
                let rem_iters = lim.saturating_sub(st.metrics.lp_iters);
                if rem_iters == 0 {
                    return;
                }
                env.budget
                    .sub_budget_with_lp_limit(f64::INFINITY, st.metrics.lp_iters, rem_iters)
            }
            None => env.budget.sub_budget(f64::INFINITY),
        };
        let mut sub_lp = LpTelemetry::default();
        let min_d = st.current_dual_bound(None);
        let hctx = HeurRecordCtx::tree(
            st.inc.orig_obj(),
            min_d.is_finite().then(|| st.lp().to_orig_obj(min_d)),
            st.pruned_tree_weight,
        );
        let primal_cutoff = st.inc.orig_obj();
        run_recorded_submip_heuristic(
            Component::RinsSubmip,
            true,
            hctx,
            &mut st.metrics,
            |iters| {
                let req = SubMipReq {
                    orig_problem: env.orig_problem,
                    reduced: &st.reduced,
                    map: &st.map,
                    cur_lb: &r_lb,
                    cur_ub: &r_ub,
                    lp_primal: &r_sol.primal,
                    lp_reduced_costs: Some(&r_sol.reduced_costs),
                    max_nodes: 60,
                    max_lp_iters: None,
                    budget_mode: SubMipBudgetMode::Standard,
                    budget: rins_budget,
                    seed: env.config.seed.wrapping_add(st.nodes_processed + 777),
                    toggles: &env.config.toggles,
                    root_lp_iters: st.heur.root_lp_iters,
                    primal_cutoff,
                };
                try_rins_submip(&req, &inc_sol, iters, &mut sub_lp)
            },
            |sol| {
                st.inc.try_accept_obj(
                    env.orig_problem,
                    sol,
                    top_id,
                    "tree:rins_submip",
                    env.budget,
                    st.trace,
                )
            },
        );
        st.fathom_unresolved_nodes();
        st.metrics.telemetry.lp.merge(&sub_lp);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outcome_from_solve_status_maps_all_submip_statuses() {
        assert_eq!(
            outcome_from_solve_status(SolveStatus::Infeasible, false),
            HeurOutcome::Infeasible
        );
        assert_eq!(
            outcome_from_solve_status(SolveStatus::Optimal, true),
            HeurOutcome::SubMipOptimalNoImprove
        );
        assert_eq!(
            outcome_from_solve_status(SolveStatus::Optimal, false),
            HeurOutcome::NoSolution
        );
        assert_eq!(
            outcome_from_solve_status(SolveStatus::NodeLimit, false),
            HeurOutcome::NodeLimit
        );
        assert_eq!(
            outcome_from_solve_status(SolveStatus::NodeLimit, true),
            HeurOutcome::NodeLimit
        );
        assert_eq!(
            outcome_from_solve_status(SolveStatus::WorkLimit, false),
            HeurOutcome::WorkLimit
        );
        assert_eq!(
            outcome_from_solve_status(SolveStatus::IterationLimit, false),
            HeurOutcome::LpIterLimit
        );
        assert_eq!(
            outcome_from_solve_status(SolveStatus::TimeLimit, false),
            HeurOutcome::TimeLimit
        );
        assert_eq!(
            outcome_from_solve_status(SolveStatus::Unknown, true),
            HeurOutcome::FeasibleNoImprove
        );
        assert_eq!(
            outcome_from_solve_status(SolveStatus::Unknown, false),
            HeurOutcome::NoSolution
        );
    }

    #[test]
    fn submip_raw_distinguishes_infeasible_cap_and_optimal() {
        use crate::index::ColIdx;
        use crate::presolve::PresolveMap;
        use crate::problem::{ConstraintRow, ObjSense, RowSense, VarType, Variable};
        use crate::toggles::SolverToggles;

        let make_vars = |n: usize| -> Vec<Variable> {
            (0..n)
                .map(|j| Variable {
                    name: format!("x{j}"),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -((j as f64) + 1.0),
                })
                .collect()
        };
        let prob = MipProblem::new(
            "submip_outcome_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            make_vars(4),
            vec![ConstraintRow {
                name: "cap".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: (0..4).map(|j| ColIdx(j as u32)).collect(),
                vals: vec![1.0; 4],
            }],
        );
        let infeas_prob = MipProblem::new(
            "submip_infeas".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            make_vars(2),
            vec![
                ConstraintRow {
                    name: "lo".into(),
                    sense: RowSense::Ge,
                    lhs: 2.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "hi".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
            ],
        );
        let map = PresolveMap {
            orig_num_vars: 4,
            reduced_to_orig: vec![0, 1, 2, 3],
            fixed_values: vec![None; 4],
            postsolve_ops: Vec::new(),
        };
        let (lb, ub, lp_primal) = (vec![0.0; 4], vec![1.0; 4], vec![0.5; 4]);
        let toggles = SolverToggles::default();
        let req = SubMipReq {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            cur_lb: &lb,
            cur_ub: &ub,
            lp_primal: &lp_primal,
            lp_reduced_costs: None,
            max_nodes: 20,
            max_lp_iters: None,
            budget_mode: SubMipBudgetMode::Standard,
            budget: Budget::deterministic(Some(20), Some(1_000)),
            seed: 42,
            toggles: &toggles,
            root_lp_iters: 0,
            primal_cutoff: None,
        };
        let (mut iters, mut tel) = (0u64, LpTelemetry::default());
        let caps_ok = SubMipCaps {
            max_vars: 100,
            max_rows: 100,
            local_lp_iter_cap: Some(500),
        };
        let res_infeas = solve_submip_raw(&req, &infeas_prob, caps_ok, &mut iters, &mut tel);
        assert_eq!(res_infeas.outcome, HeurOutcome::Infeasible);
        assert!(res_infeas.solution.is_none());

        let caps_tiny = SubMipCaps {
            max_vars: 1,
            max_rows: 1,
            local_lp_iter_cap: Some(500),
        };
        let res_cap = solve_submip_raw(&req, &prob, caps_tiny, &mut iters, &mut tel);
        assert_eq!(res_cap.outcome, HeurOutcome::CompactCapExceeded);

        let res_opt = solve_submip_raw(&req, &prob, caps_ok, &mut iters, &mut tel);
        assert_eq!(res_opt.outcome, HeurOutcome::SubMipOptimalNoImprove);
        assert!(res_opt.solution.is_some());
    }

    #[test]
    fn submip_primal_cutoff_fathoms_non_improving_and_keeps_improving() {
        use crate::index::ColIdx;
        use crate::presolve::PresolveMap;
        use crate::problem::{ConstraintRow, ObjSense, RowSense, VarType, Variable};
        use crate::toggles::SolverToggles;

        let vars: Vec<Variable> = (0..4u32)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -(f64::from(j) + 1.0),
            })
            .collect();
        let prob = MipProblem::new(
            "submip_cutoff_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            vec![ConstraintRow {
                name: "cap".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: (0..4).map(|j| ColIdx(j as u32)).collect(),
                vals: vec![1.0; 4],
            }],
        );
        let map = PresolveMap {
            orig_num_vars: 4,
            reduced_to_orig: vec![0, 1, 2, 3],
            fixed_values: vec![None; 4],
            postsolve_ops: Vec::new(),
        };
        let (lb, ub, lp_primal) = (vec![0.0; 4], vec![1.0; 4], vec![0.5; 4]);
        let toggles = SolverToggles::default();
        let base_req = SubMipReq {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            cur_lb: &lb,
            cur_ub: &ub,
            lp_primal: &lp_primal,
            lp_reduced_costs: None,
            max_nodes: 20,
            max_lp_iters: None,
            budget_mode: SubMipBudgetMode::Standard,
            budget: Budget::deterministic(Some(20), Some(1_000)),
            seed: 42,
            toggles: &toggles,
            root_lp_iters: 0,
            primal_cutoff: None,
        };
        let caps_ok = SubMipCaps {
            max_vars: 100,
            max_rows: 100,
            local_lp_iter_cap: Some(500),
        };
        let (mut iters, mut tel) = (0u64, LpTelemetry::default());

        let req_tight_cut = SubMipReq {
            primal_cutoff: Some(-7.0),
            ..base_req
        };
        let res_cut = solve_submip_raw(&req_tight_cut, &prob, caps_ok, &mut iters, &mut tel);
        assert_eq!(res_cut.outcome, HeurOutcome::Infeasible);
        assert!(res_cut.solution.is_none());

        let req_loose_cut = SubMipReq {
            primal_cutoff: Some(-6.0),
            ..base_req
        };
        let res_imp = solve_submip_raw(&req_loose_cut, &prob, caps_ok, &mut iters, &mut tel);
        assert!(res_imp.solution.is_some());
        if let Some(sol) = res_imp.solution {
            assert!((prob.eval_obj(&sol) - (-7.0)).abs() <= 1e-6);
        }
    }

    #[test]
    fn recorded_submip_tallies_outcomes_and_caps_heur_calls() {
        use crate::search::telemetry::SearchMetrics;
        use crate::stats::{HeurPhase, MAX_HEUR_CALL_RECORDS};

        let mut metrics = SearchMetrics::start();
        let hctx = HeurRecordCtx::root(HeurPhase::RootPostCut, Some(-7.0), Some(-8.0));
        let sol_vec = vec![0.0, 0.0, 1.0, 1.0];
        let imp_false = run_recorded_submip_heuristic(
            Component::RinsSubmip,
            true,
            hctx,
            &mut metrics,
            |_| {
                SubMipOutcome::from_compact(
                    Some((-7.0, sol_vec.clone())),
                    HeurOutcome::SubMipOptimalNoImprove,
                    Some(SolveStatus::Optimal),
                    Some(50.0),
                    4,
                    4,
                )
            },
            |_| None,
        );
        assert!(!imp_false);
        let imp_true = run_recorded_submip_heuristic(
            Component::RinsSubmip,
            true,
            hctx,
            &mut metrics,
            |_| {
                SubMipOutcome::from_compact(
                    Some((-7.0, sol_vec.clone())),
                    HeurOutcome::SubMipOptimalNoImprove,
                    Some(SolveStatus::Optimal),
                    Some(50.0),
                    4,
                    4,
                )
            },
            |_| Some(-7.0),
        );
        assert!(imp_true);
        assert_eq!(
            metrics.telemetry.heur_calls[1].termination,
            Some(SolveStatus::Optimal)
        );

        let hs = metrics
            .telemetry
            .heuristics
            .get(Component::RinsSubmip.as_str());
        assert!(hs.is_some());
        if let Some(hs) = hs {
            assert_eq!(hs.calls, 2);
            assert_eq!(hs.feasible, 2);
            assert_eq!(hs.improved, 1);
            assert_eq!(
                hs.outcomes.get(&HeurOutcome::SubMipOptimalNoImprove),
                Some(&1)
            );
            assert_eq!(hs.outcomes.get(&HeurOutcome::Improved), Some(&1));
        }
        assert_eq!(metrics.telemetry.heur_calls.len(), 2);
        assert_eq!(
            metrics.telemetry.heur_calls[0].outcome,
            HeurOutcome::SubMipOptimalNoImprove
        );
        assert_eq!(
            metrics.telemetry.heur_calls[1].outcome,
            HeurOutcome::Improved
        );

        for _ in 0..(MAX_HEUR_CALL_RECORDS + 20) {
            run_recorded_submip_heuristic(
                Component::Rens,
                true,
                hctx,
                &mut metrics,
                |_| SubMipOutcome::skipped(HeurOutcome::WorkLimit, None),
                |_| None,
            );
        }
        assert_eq!(metrics.telemetry.heur_calls.len(), MAX_HEUR_CALL_RECORDS);
        assert_eq!(
            metrics
                .telemetry
                .heuristics
                .get(Component::Rens.as_str())
                .map(|h| (h.calls, h.outcomes.get(&HeurOutcome::WorkLimit).copied())),
            Some((
                (MAX_HEUR_CALL_RECORDS + 20) as u64,
                Some((MAX_HEUR_CALL_RECORDS + 20) as u64)
            ))
        );
    }
}
