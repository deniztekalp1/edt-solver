//! Certificate-guided exact common-target block reformulation orchestrator.

use crate::budget::{Budget, Timer};
use crate::index::NodeId;
use crate::lp::LpProblem;
use crate::problem::MipProblem;
use crate::reformulate::lattice::detect_exact_obj_lattice;
use crate::reformulate::rational::Rat128;
use crate::search::leaf::paranoia_assert_node_not_pruned;
use crate::search::root::{RootEnv, RootState};
use crate::search::root_lp::finish_root_infeasible;
use crate::search::target_reform_cert::{
    ExcludedTargetStep, VerifiedTargetBound, build_target_exclusion_cert,
    verify_target_exclusion_certificate,
};
use crate::search::target_reform_detect::{
    CommonTargetModel, TargetDir, detect_common_target_model, passes_cheap_screen,
};
use crate::search::target_reform_enum::{BlockPattern, EnumLimits, enumerate_all_blocks_patterns};
use crate::search::target_reform_primal::{
    construct_primal_for_target, lift_block_assignment_to_original,
};
use crate::search::target_reform_search::{ProjectedMaster, ProjectedSearchResult};
use crate::search::types::{ObjLattice, SearchOutput, round_min_dual_to_lattice};
use crate::stats::{HeurCallRecord, HeurOutcome, HeurPhase, TraceEvent};
use crate::toggles::{Component, SolverToggles};

const TARGET_REFORM_WORK_CAP: u64 = 10_000_000;
const TARGET_REFORM_TIME_CAP_S: f64 = 5.0;
const SEARCH_MAX_VISITS: usize = 250_000;
const REPLAY_MAX_VISITS: usize = 250_000;
const MAX_EXCLUSION_STEPS: usize = 8;

/// Standalone result of running common-target reformulation on a `MipProblem`.
#[derive(Debug, Clone)]
pub struct TargetReformOutcome {
    pub detected: bool,
    pub verified_bound: Option<VerifiedTargetBound>,
    pub primal_solution: Option<Vec<f64>>,
    pub excluded_targets: Vec<i64>,
}

enum ExclusionTrial {
    Infeasible { relax_fixed_local: bool },
    Feasible(Vec<BlockPattern>),
    Stop,
}

fn try_exclude_target(
    model: &CommonTargetModel,
    target: i64,
    limits: EnumLimits,
    budget: Budget,
) -> ExclusionTrial {
    for blk in &model.blocks {
        if !blk.target_row_is_eq && blk.agg_cert.bound != target {
            return ExclusionTrial::Stop;
        }
    }

    let any_fixed = model.blocks.iter().any(|b| !b.fixed_local.is_empty());
    if any_fixed {
        let Some(relaxed_pats) =
            enumerate_all_blocks_patterns(&model.blocks, target, false, limits, budget)
        else {
            return ExclusionTrial::Stop;
        };
        if relaxed_pats.iter().any(Vec::is_empty) {
            return ExclusionTrial::Infeasible {
                relax_fixed_local: true,
            };
        }
        let master =
            ProjectedMaster::build(&relaxed_pats, &model.cross_rows, &model.pair_implications);
        match master.solve(SEARCH_MAX_VISITS, budget) {
            ProjectedSearchResult::Infeasible { .. } => {
                return ExclusionTrial::Infeasible {
                    relax_fixed_local: true,
                };
            }
            ProjectedSearchResult::LimitReached { .. } | ProjectedSearchResult::Feasible(_) => {}
        }
    }

    let Some(exact_pats) =
        enumerate_all_blocks_patterns(&model.blocks, target, any_fixed, limits, budget)
    else {
        return ExclusionTrial::Stop;
    };
    if exact_pats.iter().any(Vec::is_empty) {
        return ExclusionTrial::Infeasible {
            relax_fixed_local: !any_fixed,
        };
    }
    let master = ProjectedMaster::build(&exact_pats, &model.cross_rows, &model.pair_implications);
    match master.solve(SEARCH_MAX_VISITS, budget) {
        ProjectedSearchResult::Infeasible { .. } => ExclusionTrial::Infeasible {
            relax_fixed_local: !any_fixed,
        },
        ProjectedSearchResult::Feasible(assign) => {
            let masks: Vec<BlockPattern> = assign
                .iter()
                .enumerate()
                .map(|(b_id, &p_idx)| exact_pats[b_id][p_idx])
                .collect();
            ExclusionTrial::Feasible(masks)
        }
        ProjectedSearchResult::LimitReached { .. } => ExclusionTrial::Stop,
    }
}

fn target_violates_opposite_bound(model: &CommonTargetModel, bound_t: i64) -> bool {
    match model.dir {
        TargetDir::MaxTarget => model.target_lb_int.is_some_and(|lb| bound_t < lb),
        TargetDir::MinTarget => model.target_ub_int.is_some_and(|ub| bound_t > ub),
    }
}

fn step_target(dir: TargetDir, t: i64) -> Option<i64> {
    match dir {
        TargetDir::MaxTarget => t.checked_sub(1),
        TargetDir::MinTarget => t.checked_add(1),
    }
}

/// Runs standalone common-target detection, certified dual exclusion, and primal construction.
#[must_use]
pub fn run_target_reform_standalone(
    prob: &MipProblem,
    toggles: &SolverToggles,
    enable_primal: bool,
    seed: u64,
    budget: Budget,
) -> TargetReformOutcome {
    if budget.is_stopped() || !passes_cheap_screen(prob) {
        return TargetReformOutcome {
            detected: false,
            verified_bound: None,
            primal_solution: None,
            excluded_targets: Vec::new(),
        };
    }
    let Some(model) = detect_common_target_model(prob) else {
        return TargetReformOutcome {
            detected: false,
            verified_bound: None,
            primal_solution: None,
            excluded_targets: Vec::new(),
        };
    };

    let limits = EnumLimits::default();
    let mut excluded_steps: Vec<ExcludedTargetStep> = Vec::new();
    let mut cur_bound = model.initial_target_bound;
    let mut feasible_hint: Option<(i64, Vec<BlockPattern>)> = None;

    for _ in 0..MAX_EXCLUSION_STEPS {
        if budget.is_stopped() || target_violates_opposite_bound(&model, cur_bound) {
            break;
        }
        match try_exclude_target(&model, cur_bound, limits, budget) {
            ExclusionTrial::Infeasible { relax_fixed_local } => {
                excluded_steps.push(ExcludedTargetStep {
                    target: cur_bound,
                    relax_fixed_local,
                });
                let Some(next_b) = step_target(model.dir, cur_bound) else {
                    break;
                };
                cur_bound = next_b;
            }
            ExclusionTrial::Feasible(masks) => {
                feasible_hint = Some((cur_bound, masks));
                break;
            }
            ExclusionTrial::Stop => break,
        }
    }

    let mut verified_bound = None;
    let mut active_steps = excluded_steps;
    let mut active_bound = cur_bound;
    loop {
        let cert = build_target_exclusion_cert(&model, active_steps.clone(), active_bound);
        if let Some(vb) =
            verify_target_exclusion_certificate(prob, &cert, REPLAY_MAX_VISITS, budget)
        {
            verified_bound = Some(vb);
            break;
        }
        let Some(last) = active_steps.pop() else {
            break;
        };
        active_bound = last.target;
    }

    let excluded_targets: Vec<i64> = active_steps.iter().map(|s| s.target).collect();
    let primal_solution = if !enable_primal
        || matches!(verified_bound, Some(VerifiedTargetBound::Infeasible))
        || budget.is_stopped()
    {
        None
    } else {
        let mut sol = None;
        if let Some((hint_t, ref masks)) = feasible_hint
            && hint_t == active_bound
        {
            sol = lift_block_assignment_to_original(
                prob, &model, hint_t, masks, toggles, seed, budget,
            );
        }
        if sol.is_none() && !target_violates_opposite_bound(&model, active_bound) {
            sol = construct_primal_for_target(prob, &model, active_bound, toggles, seed, budget);
        }
        sol
    };

    TargetReformOutcome {
        detected: true,
        verified_bound,
        primal_solution,
        excluded_targets,
    }
}

fn exact_bound_to_min_f64(
    exact_min: Rat128,
    reduced: &MipProblem,
    reduced_lattice: Option<ObjLattice>,
    lattice_enabled: bool,
) -> f64 {
    let lifted = if lattice_enabled {
        detect_exact_obj_lattice(reduced)
            .and_then(|lat| {
                let step = Rat128::from_f64_exact(lat.step)?;
                let off = Rat128::from_f64_exact(lat.offset)?;
                exact_min.ceil_to_lattice(step, off)
            })
            .unwrap_or(exact_min)
    } else {
        exact_min
    };
    let down = lifted.to_f64_down();
    if lattice_enabled {
        round_min_dual_to_lattice(down, reduced_lattice)
    } else {
        down
    }
}

fn apply_verified_bound(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    verified: Option<VerifiedTargetBound>,
) -> bool {
    match verified {
        Some(VerifiedTargetBound::Infeasible) => {
            if let Some(dbg) = st.debug_sol.as_ref()
                && st
                    .inc
                    .debug_sol_is_strictly_better(dbg.min_obj(env.orig_problem))
            {
                paranoia_assert_node_not_pruned(true, "target_reform_infeasible");
            }
            true
        }
        Some(VerifiedTargetBound::LowerBound {
            exact_min_bound, ..
        }) => {
            let lattice_enabled = env.config.toggles.is_enabled(Component::Lattice);
            let cert_min = exact_bound_to_min_f64(
                exact_min_bound,
                &st.reduced,
                st.reduced_obj_lattice,
                lattice_enabled,
            );
            if cert_min.is_finite() {
                st.root_min_dual = st.root_min_dual.max(cert_min);
                st.certified_root_min_dual = Some(
                    st.certified_root_min_dual
                        .map_or(cert_min, |prev| prev.max(cert_min)),
                );
                if let Some(dbg) = st.debug_sol.as_ref()
                    && st
                        .inc
                        .debug_sol_is_strictly_better(dbg.min_obj(env.orig_problem))
                {
                    dbg.check_min_dual(env.orig_problem, cert_min, "target_reform_certified_dual");
                }
            }
            false
        }
        None => false,
    }
}

fn record_target_reform_telemetry(
    st: &mut RootState<'_, '_>,
    primal_before: Option<f64>,
    work_before: u64,
    dt: f64,
    improved: bool,
    proven_infeas: bool,
) {
    let work_used = crate::work::current().saturating_sub(work_before);
    st.metrics.heuristics_s += dt;
    let outcome = if proven_infeas {
        HeurOutcome::Infeasible
    } else if improved {
        HeurOutcome::Improved
    } else {
        HeurOutcome::NoSolution
    };
    let rec = HeurCallRecord {
        termination: None,
        phase: HeurPhase::RootPreCut,
        component: Component::TargetReform.as_str().to_string(),
        work_before,
        work_used,
        lp_iters_used: 0,
        fixing_rate_pct: None,
        compact_vars: 0,
        compact_nnz: 0,
        outcome,
        primal_before,
        primal_after: st.inc.orig_obj(),
        dual_bound: None,
        pruned_tree_weight: 0.0,
    };
    st.metrics.telemetry.record_heur_call(rec, improved, dt);
}

fn finish_certified_root_optimal(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lean_lp: &LpProblem,
) -> Box<SearchOutput> {
    if let (Some(inc_min), Some(cert_dual)) =
        (st.inc.verified_min_obj(), st.certified_root_min_dual)
    {
        let dual_min = cert_dual.min(inc_min);
        let dual_orig = lean_lp.to_orig_obj(dual_min);
        st.metrics.telemetry.root_lp_bound = Some(dual_orig);
        st.metrics.telemetry.search.root_bound_before_cuts = Some(dual_orig);
        st.metrics.telemetry.search.root_bound_after_cuts = Some(dual_orig);
        st.trace.seed_dual_bound(dual_min);
        st.trace.push(TraceEvent::RootBound {
            dual_bound: dual_orig,
            elapsed_s: env.budget.elapsed_secs(),
            work_units: crate::work::current(),
        });
    }
    st.finish_root_bound_closed(lean_lp, env.budget, true)
}

/// Root pre-LP hook running certificate-guided common-target reformulation on `env.orig_problem`.
pub(super) fn run_pre_lp_target_reform(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lean_lp: &LpProblem,
) -> Option<Box<SearchOutput>> {
    if !env.config.toggles.is_enabled(Component::TargetReform)
        || !env.config.allow_submip
        || env.budget.is_stopped()
    {
        return None;
    }
    let work_before = crate::work::current();
    let t0 = Timer::start();
    let sub_budget = env.budget.sub_budget_with_work(
        env.budget.remaining_secs().min(TARGET_REFORM_TIME_CAP_S),
        TARGET_REFORM_WORK_CAP,
    );
    if !passes_cheap_screen(env.orig_problem) {
        return None;
    }

    let primal_before = st.inc.orig_obj();
    let outcome = run_target_reform_standalone(
        env.orig_problem,
        &env.config.toggles,
        env.config.enable_heuristics,
        env.config.seed,
        sub_budget,
    );
    if !outcome.detected {
        return None;
    }

    let proven_infeas = apply_verified_bound(env, st, outcome.verified_bound);
    let improved = outcome.primal_solution.is_some_and(|orig_sol| {
        st.inc
            .try_accept_obj(
                env.orig_problem,
                orig_sol,
                NodeId(0),
                "root_pre_lp:target_reform",
                env.budget,
                st.trace,
            )
            .is_some()
    });

    record_target_reform_telemetry(
        st,
        primal_before,
        work_before,
        t0.elapsed_s(),
        improved,
        proven_infeas,
    );

    if proven_infeas {
        return Some(finish_root_infeasible(st, 0));
    }
    if st.is_certified_root_optimal() {
        return Some(finish_certified_root_optimal(env, st, lean_lp));
    }
    None
}
