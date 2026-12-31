#[path = "assign_pricing_standalone.rs"]
mod standalone;

pub use standalone::{AssignPricingReport, AssignPricingStage, run_assignment_pricing_standalone};

use crate::budget::Budget;
use crate::index::NodeId;
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::reformulate::Rat128;
use crate::search::assign_pricing_detect::{
    AssignmentModel, ModelCoverage, detect_assignment_structure, passes_cheap_screen,
};
use crate::search::assign_pricing_dp::{
    PricedPattern, PricingLimits, ResidualEnumResult, enumerate_residual_patterns,
};
use crate::search::assign_pricing_master::{
    CgConfig, MasterBudgetSpec, Step5ChildEnv, build_master_mip, make_master_cfg,
    reconstruct_reduced_solution_refs, remaining_work_cap, run_column_generation,
    run_step5_master_child, seed_initial_columns, solve_master_mip, step5_remaining_work,
};
use crate::search::assign_pricing_zero_loss::{
    CertifiedSnapshot, ZeroLossSelection, select_zero_loss_patterns,
};
use crate::search::assign_pricing_zero_loss_search::{
    DEFAULT_ZERO_LOSS_MAX_VISITS, ZeroLossSearchCfg, ZeroLossSearchResult,
    search_zero_loss_compressed,
};
use crate::search::root::{RootEnv, RootIterData, RootState};
use crate::search::types::{ObjLattice, SearchOutput, round_min_dual_to_lattice};
use crate::stats::{HeurCallRecord, HeurOutcome, HeurPhase, LpTelemetry, SolveStatus, TraceEvent};
use crate::toggles::Component;

const DEFAULT_MAX_CG_ITERS: usize = 120;
const DEFAULT_MAX_POOL_COLS: usize = 4_000;
const DEFAULT_MAX_RESIDUAL_PATTERNS: usize = 50_000;
const DEFAULT_CG_WORK_CAP: u64 = 15_000_000;
const DEFAULT_RMP_WORK_CAP: u64 = 12_000_000;
const DEFAULT_RESIDUAL_WORK_CAP: u64 = 30_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AssignPricingConfig {
    pub max_cg_iters: usize,
    pub max_pool_cols: usize,
    pub max_residual_patterns: usize,
    pub cg_work_cap: u64,
    pub rmp_work_cap: u64,
    pub residual_work_cap: u64,
    pub pricing_limits: PricingLimits,
}

impl Default for AssignPricingConfig {
    fn default() -> Self {
        Self {
            max_cg_iters: DEFAULT_MAX_CG_ITERS,
            max_pool_cols: DEFAULT_MAX_POOL_COLS,
            max_residual_patterns: DEFAULT_MAX_RESIDUAL_PATTERNS,
            cg_work_cap: DEFAULT_CG_WORK_CAP,
            rmp_work_cap: DEFAULT_RMP_WORK_CAP,
            residual_work_cap: DEFAULT_RESIDUAL_WORK_CAP,
            pricing_limits: PricingLimits::default(),
        }
    }
}

struct TelemetrySnap {
    mark: ProfileMark,
    work_before: u64,
    lp_before: u64,
    primal_before: Option<f64>,
}

pub(super) fn lb_q_to_cert_min(lb_q: Rat128, lattice: Option<ObjLattice>) -> f64 {
    let raw_down = lb_q.to_f64_down();
    let Some(lat) = lattice else {
        return raw_down;
    };
    if let (Some(step), Some(off)) = (
        Rat128::from_f64_exact(lat.step),
        Rat128::from_f64_exact(lat.offset),
    ) && let Some(ceiled) = lb_q.ceil_to_lattice(step, off)
    {
        return ceiled.to_f64_down().max(raw_down);
    }
    round_min_dual_to_lattice(raw_down, Some(lat))
}

pub(super) fn rat_upper_for_incumbent(inc_min: f64) -> Option<Rat128> {
    if !inc_min.is_finite() {
        return None;
    }
    let hi = inc_min + 1e-6 * (1.0 + inc_min.abs());
    let den = 1_000_000i128;
    let scaled = hi * (den as f64);
    if !scaled.is_finite() || scaled.abs() > (i128::MAX as f64) * 0.25 {
        return None;
    }
    let r = Rat128::new(scaled.ceil() as i128, den)?;
    (r.to_f64_down() >= inc_min).then_some(r)
}

pub(super) fn enumerate_all_residual_types(
    model: &AssignmentModel,
    pi: &[Rat128],
    rc_stars: &[Rat128],
    gap: Rat128,
    cfg: &AssignPricingConfig,
    budget: Budget,
) -> (bool, Vec<Vec<PricedPattern>>, usize) {
    let mut all_complete = true;
    let mut pools = Vec::with_capacity(model.machine_types.len());
    let mut total = 0usize;
    for (tid, mt) in model.machine_types.iter().enumerate() {
        let rem_cap = cfg.max_residual_patterns.saturating_sub(total);
        if rem_cap == 0 || budget.is_stopped() {
            all_complete = false;
            pools.push(Vec::new());
            continue;
        }
        let Some(type_work) = remaining_work_cap(budget, cfg.pricing_limits.work_cap) else {
            all_complete = false;
            pools.push(Vec::new());
            continue;
        };
        let limits = PricingLimits {
            work_cap: type_work,
            ..cfg.pricing_limits
        };
        match enumerate_residual_patterns(mt, pi, rc_stars[tid], gap, rem_cap, limits) {
            ResidualEnumResult::Complete(pats) => {
                total += pats.len();
                pools.push(pats);
            }
            ResidualEnumResult::Incomplete(pats) => {
                all_complete = false;
                total += pats.len();
                pools.push(pats);
            }
        }
    }
    (
        all_complete && total <= cfg.max_residual_patterns,
        pools,
        total,
    )
}

fn record_cert_bound_on_root(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    cert_min: f64,
    context: &str,
) {
    if !cert_min.is_finite() {
        return;
    }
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
        dbg.check_min_dual(env.orig_problem, cert_min, context);
    }
}

fn try_accept_master_solution_refs(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    model: &AssignmentModel,
    pools: &[Vec<&PricedPattern>],
    master_sol: &[f64],
    source: &str,
) -> Option<f64> {
    let red = reconstruct_reduced_solution_refs(model, pools, master_sol)?;
    let orig = st.map.try_unmap_solution(&red).ok()?;
    st.inc.try_accept_obj(
        env.orig_problem,
        orig,
        NodeId(0),
        source,
        env.budget,
        st.trace,
    )
}

fn record_telemetry(
    st: &mut RootState<'_, '_>,
    snap: &TelemetrySnap,
    dual_bound: Option<f64>,
    improved: bool,
    outcome: HeurOutcome,
) {
    let (dt, work_used) = snap.mark.elapsed();
    let lp_iters_used = st.metrics.lp_iters.saturating_sub(snap.lp_before);
    st.metrics.heuristics_s += dt;
    st.metrics
        .profiler
        .record_raw(ProfileComponent::Heuristics, 1, dt, work_used);
    let rec = HeurCallRecord {
        phase: HeurPhase::RootPreCut,
        component: Component::AssignmentPricing.as_str().to_string(),
        work_before: snap.work_before,
        work_used,
        lp_iters_used,
        fixing_rate_pct: None,
        compact_vars: 0,
        compact_nnz: 0,
        termination: None,
        outcome: if improved {
            HeurOutcome::Improved
        } else {
            outcome
        },
        primal_before: snap.primal_before,
        primal_after: st.inc.orig_obj(),
        dual_bound,
        pruned_tree_weight: 0.0,
    };
    st.metrics.telemetry.record_heur_call(rec, improved, dt);
}

fn finish_root_closed(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &RootIterData,
    snap: &TelemetrySnap,
    improved: bool,
    exact: bool,
) -> Box<SearchOutput> {
    let dual_opt = st
        .root_min_dual
        .is_finite()
        .then(|| iter.lp.to_orig_obj(st.root_min_dual));
    if let Some(d) = dual_opt {
        st.trace.push(TraceEvent::RootBound {
            dual_bound: d,
            elapsed_s: env.budget.elapsed_secs(),
            work_units: crate::work::current(),
        });
        st.trace.seed_dual_bound(st.root_min_dual);
    }
    record_telemetry(
        st,
        snap,
        dual_opt,
        improved,
        HeurOutcome::SubMipOptimalNoImprove,
    );
    st.finish_root_bound_closed(&iter.lp, env.budget, exact)
}

fn run_step5_attempt(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    model: &AssignmentModel,
    pools: &[Vec<&PricedPattern>],
    step5_deadline: u64,
    spec: MasterBudgetSpec,
    labels: (&str, &str),
) -> bool {
    let Some(out) = run_step5_master_child(
        Step5ChildEnv {
            budget: env.budget,
            lp_iters: st.metrics.lp_iters,
            toggles: &env.config.toggles,
            step5_deadline,
        },
        model,
        pools,
        labels.0,
        spec,
    ) else {
        return false;
    };
    st.metrics.lp_iters += out.stats.lp_iters;
    st.metrics.telemetry.lp.merge(&out.stats.telemetry.lp);
    out.solution.is_some_and(|sol| {
        try_accept_master_solution_refs(env, st, model, pools, &sol.values, labels.1).is_some()
    })
}

#[derive(Clone, Copy)]
pub(super) struct Step5NarrowCtx<'a> {
    pub(super) model: &'a AssignmentModel,
    pub(super) pools: &'a [Vec<PricedPattern>],
    pub(super) cert: Option<CertifiedSnapshot<'a>>,
    pub(super) cfg: &'a AssignPricingConfig,
    pub(super) budget: Budget,
    pub(super) step5_deadline: u64,
    pub(super) cutoff: Option<f64>,
    pub(super) seed: u64,
}

pub(super) enum Step5NarrowAction<'a> {
    None,
    Found {
        pools: Vec<Vec<&'a PricedPattern>>,
        sol: Vec<f64>,
    },
    FallbackMip {
        pools: Vec<Vec<&'a PricedPattern>>,
        narrow_deadline: u64,
        spec: MasterBudgetSpec,
    },
}

pub(super) fn run_step5_narrow_zero_loss(ctx: Step5NarrowCtx<'_>) -> Step5NarrowAction<'_> {
    if ctx.model.coverage != ModelCoverage::Complete {
        return Step5NarrowAction::None;
    }
    let Some(snap) = ctx.cert else {
        return Step5NarrowAction::None;
    };
    let ZeroLossSelection::Ready {
        pools: narrow_pools,
        ..
    } = select_zero_loss_patterns(ctx.model, ctx.pools, snap)
    else {
        return Step5NarrowAction::None;
    };
    let Some(narrow_rem) = step5_remaining_work(ctx.budget, ctx.step5_deadline) else {
        return Step5NarrowAction::None;
    };
    let narrow_work = narrow_rem.min((ctx.cfg.rmp_work_cap / 2).max(1));
    let narrow_deadline = crate::work::current().saturating_add(narrow_work);
    let search_cfg = ZeroLossSearchCfg {
        work_cap: narrow_work,
        max_visits: DEFAULT_ZERO_LOSS_MAX_VISITS,
    };
    match search_zero_loss_compressed(ctx.model, &narrow_pools, snap.pi, search_cfg, ctx.budget) {
        ZeroLossSearchResult::Found(sol) => Step5NarrowAction::Found {
            pools: narrow_pools,
            sol,
        },
        ZeroLossSearchResult::ProvenInfeasible => Step5NarrowAction::None,
        ZeroLossSearchResult::Inconclusive => {
            let Some(mip_rem) = step5_remaining_work(ctx.budget, narrow_deadline) else {
                return Step5NarrowAction::None;
            };
            Step5NarrowAction::FallbackMip {
                pools: narrow_pools,
                narrow_deadline,
                spec: MasterBudgetSpec {
                    desired_work: mip_rem,
                    time_frac: 0.15,
                    max_time_s: 2.5,
                    node_limit: Some(1_000),
                    cutoff: ctx.cutoff,
                    seed: ctx.seed.wrapping_add(0xA553),
                },
            }
        }
    }
}

fn run_step5_restricted_master(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    model: &AssignmentModel,
    pools: &[Vec<PricedPattern>],
    cert: Option<CertifiedSnapshot<'_>>,
    cfg: &AssignPricingConfig,
) -> bool {
    if env.budget.is_stopped() {
        return false;
    }
    let Some(step5_cap) = remaining_work_cap(env.budget, cfg.rmp_work_cap) else {
        return false;
    };
    let step5_deadline = crate::work::current().saturating_add(step5_cap);
    let mut improved = false;

    match run_step5_narrow_zero_loss(Step5NarrowCtx {
        model,
        pools,
        cert,
        cfg,
        budget: env.budget,
        step5_deadline,
        cutoff: st.inc.min_obj(),
        seed: env.config.seed,
    }) {
        Step5NarrowAction::Found {
            pools: narrow_pools,
            sol,
        } => {
            improved |= try_accept_master_solution_refs(
                env,
                st,
                model,
                &narrow_pools,
                &sol,
                "root:assignment_pricing_zero_loss_search",
            )
            .is_some();
        }
        Step5NarrowAction::FallbackMip {
            pools: narrow_pools,
            narrow_deadline,
            spec,
        } => {
            improved |= run_step5_attempt(
                env,
                st,
                model,
                &narrow_pools,
                narrow_deadline,
                spec,
                ("assign_zero_loss_mip", "root:assignment_pricing_zero_loss"),
            );
        }
        Step5NarrowAction::None => {}
    }
    if st.is_certified_root_optimal() {
        return improved;
    }

    let Some(full_rem) = step5_remaining_work(env.budget, step5_deadline) else {
        return improved;
    };
    let full_refs: Vec<Vec<&PricedPattern>> =
        pools.iter().map(|pats| pats.iter().collect()).collect();
    improved |= run_step5_attempt(
        env,
        st,
        model,
        &full_refs,
        step5_deadline,
        MasterBudgetSpec {
            desired_work: full_rem,
            time_frac: 0.25,
            max_time_s: 5.0,
            node_limit: Some(2_000),
            cutoff: st.inc.min_obj(),
            seed: env.config.seed.wrapping_add(0xA551),
        },
        ("assign_rmp_mip", "root:assignment_pricing_rmp"),
    );
    improved
}

fn run_step6_residual_master(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    model: &AssignmentModel,
    cert: (Rat128, &[Rat128], &[Rat128]),
    cfg: &AssignPricingConfig,
) -> (bool, bool) {
    if env.budget.is_stopped() {
        return (false, false);
    }
    let (best_lb_q, best_pi, best_rc_stars) = cert;
    let Some(inc_min) = st.inc.verified_min_obj() else {
        return (false, false);
    };
    let Some(ub_q) = rat_upper_for_incumbent(inc_min) else {
        return (false, false);
    };
    let Some(raw_gap) = ub_q.checked_sub(best_lb_q) else {
        return (false, false);
    };
    let gap = if raw_gap.is_negative() {
        Rat128::ZERO
    } else {
        raw_gap
    };
    let (complete, res_pools, _) =
        enumerate_all_residual_types(model, best_pi, best_rc_stars, gap, cfg, env.budget);
    if !complete {
        return (false, false);
    }
    let Some(m_cfg) = make_master_cfg(
        env.budget,
        st.metrics.lp_iters,
        &env.config.toggles,
        MasterBudgetSpec {
            desired_work: cfg.residual_work_cap,
            time_frac: 0.45,
            max_time_s: 15.0,
            node_limit: Some(10_000),
            cutoff: None,
            seed: env.config.seed.wrapping_add(0xA552),
        },
    ) else {
        return (false, false);
    };
    let res_mip = build_master_mip(model, &res_pools, "assign_residual_mip");
    let out = solve_master_mip(&res_mip, &m_cfg);
    st.metrics.lp_iters += out.stats.lp_iters;
    st.metrics.telemetry.lp.merge(&out.stats.telemetry.lp);

    let improved = out.solution.is_some_and(|sol| {
        let refs: Vec<Vec<&PricedPattern>> =
            res_pools.iter().map(|pats| pats.iter().collect()).collect();
        try_accept_master_solution_refs(
            env,
            st,
            model,
            &refs,
            &sol.values,
            "root:assignment_pricing_residual",
        )
        .is_some()
    });
    if out.stats.status == SolveStatus::Optimal
        && let (Some(v_inc), Some(res_dual)) = (st.inc.verified_min_obj(), out.stats.dual_bound)
    {
        let proven_dual = res_dual.min(inc_min).min(v_inc);
        let rounded = round_min_dual_to_lattice(proven_dual, st.reduced_obj_lattice).min(v_inc);
        record_cert_bound_on_root(env, st, rounded, "assignment_pricing_residual_opt");
        if st.is_certified_root_optimal() || st.root_bound_fathoms() {
            return (improved, true);
        }
    }
    (improved, false)
}

pub(super) fn run_root_assignment_pricing(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &RootIterData,
) -> Option<Box<SearchOutput>> {
    if !passes_cheap_screen(&st.reduced)
        || env.budget.is_stopped()
        || (!env.budget.is_deterministic() && env.budget.remaining_secs() <= 0.1)
    {
        return None;
    }
    let snap = TelemetrySnap {
        mark: ProfileMark::start(),
        work_before: crate::work::current(),
        lp_before: st.metrics.lp_iters,
        primal_before: st.inc.orig_obj(),
    };
    let model = detect_assignment_structure(&st.reduced)?;
    let cfg = AssignPricingConfig::default();

    if st.is_certified_root_optimal() {
        return Some(finish_root_closed(env, st, iter, &snap, false, true));
    }

    let inc_reduced: Option<Vec<f64>> = st.inc.orig_sol().map(|orig| {
        st.map
            .reduced_to_orig
            .iter()
            .map(|&orig_j| orig.get(orig_j).copied().unwrap_or(0.0))
            .collect()
    });
    let init_pool = seed_initial_columns(&model, inc_reduced.as_deref());
    let cg_work = remaining_work_cap(env.budget, cfg.cg_work_cap)?;
    let cg_cfg = CgConfig {
        max_iters: cfg.max_cg_iters,
        max_pool_cols: cfg.max_pool_cols,
        top_k_per_type: 3,
        work_cap: cg_work,
        seed: env.config.seed.wrapping_add(0xA550),
        pricing_limits: cfg.pricing_limits,
    };

    let mut cg_lp_iters = st.metrics.lp_iters;
    let mut cg_lp_tel = LpTelemetry::default();
    let cg = run_column_generation(
        &model,
        init_pool,
        cg_cfg,
        env.budget,
        &mut cg_lp_iters,
        &mut cg_lp_tel,
        |lb_q| {
            let cert_min = lb_q_to_cert_min(lb_q, st.reduced_obj_lattice);
            record_cert_bound_on_root(env, st, cert_min, "assignment_pricing_cg_lb");
            st.is_certified_root_optimal()
        },
    );
    st.metrics.lp_iters = cg_lp_iters;
    st.metrics.telemetry.lp.merge(&cg_lp_tel);

    if st.is_certified_root_optimal() {
        return Some(finish_root_closed(env, st, iter, &snap, false, true));
    }

    let cert_snap = match (
        cg.best_lb_q,
        cg.best_pi.as_deref(),
        cg.best_rc_stars.as_deref(),
    ) {
        (Some(lb_q), Some(pi), Some(rc_stars)) if model.coverage == ModelCoverage::Complete => {
            Some(CertifiedSnapshot { lb_q, pi, rc_stars })
        }
        _ => None,
    };
    let mut improved =
        run_step5_restricted_master(env, st, &model, cg.pool.patterns_by_type(), cert_snap, &cfg);
    if st.is_certified_root_optimal() {
        return Some(finish_root_closed(env, st, iter, &snap, improved, true));
    }

    if !env.budget.is_stopped()
        && let Some(cert) = cert_snap
    {
        let (imp6, proved) =
            run_step6_residual_master(env, st, &model, (cert.lb_q, cert.pi, cert.rc_stars), &cfg);
        improved |= imp6;
        if proved {
            let exact = st.is_certified_root_optimal();
            return Some(finish_root_closed(env, st, iter, &snap, improved, exact));
        }
    }

    let dual_opt = st
        .root_min_dual
        .is_finite()
        .then(|| iter.lp.to_orig_obj(st.root_min_dual));
    let outcome = if improved {
        HeurOutcome::Improved
    } else if cg.best_lb_q.is_some() {
        HeurOutcome::FeasibleNoImprove
    } else {
        HeurOutcome::NoSolution
    };
    record_telemetry(st, &snap, dual_opt, improved, outcome);
    None
}
