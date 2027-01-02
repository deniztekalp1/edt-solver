use crate::budget::Timer;
use crate::cuts::{
    CutConfig, CutEnv, CutLoopHooks, CutLoopOutputs, CutLoopProfileCtx, CutLoopScope,
    RoundHeurFeedback, RoundHeurRequest, root_cut_work_budget, run_root_cut_loop_profiled,
};
use crate::index::NodeId;
use crate::lp::{Basis, DualSimplexSolver, LpProblem};
use crate::presolve::PresolveMap;
use crate::problem::MipProblem;
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::search::cdsearch::{CdSearchInput, try_cdsearch};
use crate::search::diving::{DiveMode, try_diving_heuristic, try_rins_dive};
use crate::search::feas_jump::{FeasJumpConfig, FeasJumpInput, try_feasibility_jump_with_bounds};
use crate::search::heuristics::{
    HeurCtx, PolishCtx, RoundingMode, polish_binary_incumbent, try_rounding_heuristic,
};
use crate::search::local_mip::{
    LocalMipConfig, LocalMipInput, post_lp_local_mip_efforts, pre_lp_local_mip_efforts,
    try_local_mip,
};
use crate::search::packing_heur::{PackingConfig, try_packing_incumbent};
use crate::search::polish::{SwapLpRepair, SwapPolishCtx, polish_binary_2opt};
use crate::search::root::{RootEnv, RootIterData, RootReformOutcome, RootState};
use crate::search::root_heuristics::{root_budget_allows, root_heur_dual, run_root_recorded};
use crate::search::submip::relative_gap;
use crate::search::telemetry::IncumbentTracker;
use crate::search::types::{SearchOutput, certified_lattice_optimal, round_min_dual_to_lattice};
use crate::stats::{HeurCallRecord, HeurOutcome, HeurPhase, SolveStatus, TraceEvent};
use crate::toggles::Component;

const LOCAL_MIP_MAX_NNZ: usize = 4_000_000;

fn dispatch_local_mip(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lp: &LpProblem,
    init_x: Option<&[f64]>,
    lp_solver: Option<&mut DualSimplexSolver>,
    cfg: LocalMipConfig,
    work_guard: Option<u64>,
) {
    let (phase, src) = if init_x.is_none() {
        (HeurPhase::PreLp, "root_pre_lp:local_mip")
    } else {
        (HeurPhase::RootPostCut, "root:local_mip")
    };
    let dual = st
        .dual
        .min_dual
        .is_finite()
        .then(|| lp.to_orig_obj(st.dual.min_dual));
    run_root_recorded(
        env,
        st,
        (Component::LocalMip, phase, src),
        dual,
        work_guard,
        |reduced, map, iters| {
            let input = LocalMipInput {
                orig_problem: env.orig_problem,
                reduced,
                map,
                lp,
                init_x,
                cfg,
            };
            try_local_mip(&input, lp_solver, iters)
        },
    );
}

pub(super) fn dispatch_feas_jump(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lp: &LpProblem,
    lp_seed: Option<&[f64]>,
    lp_solver: Option<&mut DualSimplexSolver>,
    meta: (HeurPhase, &str, Option<f64>),
    cfg: (u64, u64, bool),
) {
    let (phase, src, dual) = meta;
    let (max_work_ops, seed, guarded) = cfg;
    let best_min_obj = st.inc.min_obj();
    run_root_recorded(
        env,
        st,
        (Component::FeasJump, phase, src),
        dual,
        guarded.then_some(max_work_ops),
        |reduced, map, iters| {
            let input = FeasJumpInput::root(
                env.orig_problem,
                reduced,
                map,
                lp,
                lp_seed,
                FeasJumpConfig {
                    max_work_ops,
                    budget: env.budget.sub_budget_with_work(f64::INFINITY, max_work_ops),
                    seed,
                    best_min_obj,
                },
            );
            try_feasibility_jump_with_bounds(&input, lp_solver, iters)
        },
    );
}

fn pre_lp_heur_ready(env: &RootEnv<'_>, st: &RootState<'_, '_>) -> bool {
    env.config.enable_heuristics
        && env.config.allows_submip()
        && st.inc.min_obj().is_none()
        && !env.budget.is_stopped()
}

pub(super) fn run_pre_lp_packing_heur(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
) -> RootReformOutcome {
    if !env.config.enable_heuristics
        || !env.config.allows_submip()
        || st.inc.min_obj().is_some()
        || env.budget.is_time_exceeded()
    {
        return RootReformOutcome::Continue;
    }
    let cfg = PackingConfig::default();
    let sub_budget = env
        .budget
        .sub_budget_with_work(f64::INFINITY, cfg.max_work_units);
    run_root_recorded(
        env,
        st,
        (
            Component::PackingHeur,
            HeurPhase::PreLp,
            "root_pre_lp:packing",
        ),
        None,
        None,
        |reduced, map, _iters| {
            try_packing_incumbent(env.orig_problem, reduced, map, sub_budget, cfg)
        },
    );
    RootReformOutcome::Continue
}

pub(super) fn run_pre_lp_cdsearch(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lean_lp: &LpProblem,
    int_vars: &[usize],
) {
    if !pre_lp_heur_ready(env, st) || int_vars.is_empty() || lean_lp.num_rows == 0 {
        return;
    }
    let work_cap = (lean_lp.row_vals.len().max(1) as u64)
        .saturating_mul(200)
        .clamp(20_000_000, 80_000_000);
    let sub_budget = env.budget.sub_budget_with_work(f64::INFINITY, work_cap);
    let init_conflicts = st.init_conflicts.clone();
    run_root_recorded(
        env,
        st,
        (
            Component::FeasJump,
            HeurPhase::PreLp,
            "root_pre_lp:cdsearch",
        ),
        None,
        None,
        |reduced, map, iters| {
            let input = CdSearchInput {
                orig_problem: env.orig_problem,
                reduced,
                map,
                lp: lean_lp,
                init_conflicts: &init_conflicts,
                budget: sub_budget,
                seed: env.config.seed.wrapping_add(1_301),
            };
            try_cdsearch(&input, iters)
        },
    );
}

fn trivial_min_dual_bound(lp: &LpProblem) -> Option<f64> {
    let mut b = lp.min_obj_offset.is_finite().then_some(lp.min_obj_offset)?;
    for j in 0..lp.num_cols {
        let term = crate::lp::term_bound_down(lp.obj[j], lp.col_lb[j], lp.col_ub[j])?;
        b = crate::lp::add_directed(b, term, false);
        if !b.is_finite() {
            return None;
        }
    }
    Some(b)
}

pub(super) fn try_finish_pre_lp_trivial_optimal(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lp: &LpProblem,
) -> Option<Box<SearchOutput>> {
    let (inc_min, _inc_orig, triv_min) = (
        st.inc.verified_min_obj()?,
        st.inc.orig_obj()?,
        trivial_min_dual_bound(lp)?,
    );
    let closed = if st.dual.obj_lattice.is_some() {
        let rounded = round_min_dual_to_lattice(triv_min, st.dual.obj_lattice);
        certified_lattice_optimal(inc_min, rounded, st.dual.obj_lattice)
    } else {
        st.inc.bound_fathoms(triv_min)
    };
    if !closed {
        return None;
    }
    let dual_min = triv_min.min(inc_min);
    let dual_orig = lp.to_orig_obj(dual_min);
    st.dual.min_dual = st.dual.min_dual.max(dual_min);
    st.metrics.telemetry.root_lp_bound = Some(dual_orig);
    st.metrics.telemetry.search.root_bound_before_cuts = Some(dual_orig);
    st.metrics.telemetry.search.root_bound_after_cuts = Some(dual_orig);
    st.trace.seed_dual_bound(dual_min);
    st.trace.push(TraceEvent::RootBound {
        dual_bound: dual_orig,
        elapsed_s: env.budget.elapsed_secs(),
        work_units: crate::work::current(),
    });
    st.metrics.telemetry.search.pruned_tree_weight = 1.0;
    Some(Box::new(st.metrics.clone().finish(
        SolveStatus::Optimal,
        Some(dual_orig),
        st.inc.clone_orig_sol(),
        1,
        st.trace.events(),
    )))
}

pub(super) fn run_pre_lp_local_mip(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lean_lp: &LpProblem,
    int_vars: &[usize],
) {
    let nnz = lean_lp.row_vals.len();
    if !env.config.enable_heuristics
        || !env.config.allows_submip()
        || env.budget.is_stopped()
        || st.root_bound_fathoms()
        || int_vars.is_empty()
        || lean_lp.num_rows == 0
        || nnz > LOCAL_MIP_MAX_NNZ
    {
        return;
    }
    let work_cap = (nnz as u64)
        .saturating_mul(300)
        .clamp(20_000_000, 400_000_000);
    let (max_effort, stall_effort) =
        pre_lp_local_mip_efforts(lean_lp.num_rows, int_vars.len(), nnz);
    let cfg = LocalMipConfig {
        max_effort: max_effort.max(32_000),
        stall_effort,
        budget: env.budget.sub_budget_with_work(f64::INFINITY, work_cap),
        seed: env.config.seed.wrapping_add(647),
        cutoff_min_obj: st.inc.min_obj(),
    };
    dispatch_local_mip(env, st, lean_lp, None, None, cfg, None);
}

pub(super) fn run_root_local_mip_capped(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    min_gap: f64,
    work_cap: u64,
) {
    let nnz = iter.lean_lp.row_vals.len();
    let need = work_cap > 0
        && !st.root_bound_fathoms()
        && st
            .inc
            .min_obj()
            .is_none_or(|best_min| relative_gap(best_min, st.dual.min_dual) > min_gap);
    if !need
        || iter.aux.int_vars.is_empty()
        || iter.lean_lp.num_rows == 0
        || nnz > LOCAL_MIP_MAX_NNZ
        || !root_budget_allows(env, st)
    {
        return;
    }
    let (max_effort, stall_effort) = post_lp_local_mip_efforts(
        iter.lean_lp.num_rows,
        iter.aux.int_vars.len(),
        nnz,
        st.inc.min_obj().is_some(),
    );
    let cfg = LocalMipConfig {
        max_effort,
        stall_effort,
        budget: env.budget.sub_budget_with_work(f64::INFINITY, work_cap),
        seed: env.config.seed.wrapping_add(823),
        cutoff_min_obj: st.inc.min_obj(),
    };
    dispatch_local_mip(
        env,
        st,
        &iter.lean_lp,
        Some(&iter.root_sol.primal),
        Some(&mut iter.lean_solver),
        cfg,
        Some(work_cap),
    );
}

const fn should_run_pre_lp_feas_jump(
    num_rows: usize,
    num_cols: usize,
    nnz: usize,
    num_int_vars: usize,
) -> bool {
    num_int_vars > 0
        && (num_rows >= 4_000
            || (num_rows >= 1_500 && (nnz >= 15_000 || num_cols >= 8_000))
            || (num_rows >= 1_000 && nnz >= 40_000))
}

fn pre_lp_feas_jump_schedule(nnz: usize) -> [(u64, u64); 2] {
    let n = nnz as u64;
    [
        (701, n.saturating_mul(100).clamp(750_000, 10_000_000)),
        (1409, n.saturating_mul(250).clamp(1_500_000, 28_000_000)),
    ]
}

pub(super) fn run_pre_lp_feas_jump(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lean_lp: &LpProblem,
    int_vars: &[usize],
) {
    if !pre_lp_heur_ready(env, st)
        || !env.config.toggles.is_enabled(Component::FeasJump)
        || !should_run_pre_lp_feas_jump(
            lean_lp.num_rows,
            lean_lp.num_cols,
            lean_lp.row_vals.len(),
            int_vars.len(),
        )
    {
        return;
    }
    for (seed_offset, max_work_ops) in pre_lp_feas_jump_schedule(lean_lp.row_vals.len()) {
        if st.inc.min_obj().is_some() || env.budget.is_stopped() {
            break;
        }
        dispatch_feas_jump(
            env,
            st,
            lean_lp,
            None,
            None,
            (HeurPhase::PreLp, "root_pre_lp:feas_jump", None),
            (
                max_work_ops,
                env.config.seed.wrapping_add(seed_offset),
                false,
            ),
        );
    }
}

pub(super) fn run_root_1opt_polish(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
    inc_changed: bool,
    work_cap: u64,
) {
    let (true, Some(inc_sol)) = (iter.has_continuous, st.inc.clone_orig_sol()) else {
        return;
    };
    let polish_calls = st
        .metrics
        .telemetry
        .heuristics
        .get(Component::Polish1Opt.as_str())
        .map_or(0, |h| h.calls);
    if work_cap == 0
        || !(restart_idx == 0 || polish_calls == 0 || inc_changed)
        || !root_budget_allows(env, st)
        || st.root_bound_fathoms()
    {
        return;
    }
    let dual = root_heur_dual(st, iter);
    run_root_recorded(
        env,
        st,
        (
            Component::Polish1Opt,
            HeurPhase::RootPostCut,
            "root:polish_1opt",
        ),
        dual,
        Some(work_cap),
        |reduced, map, iters| {
            let pctx = PolishCtx {
                orig_problem: env.orig_problem,
                reduced,
                map,
                lean_lp: &iter.lean_lp,
                inc_orig_sol: &inc_sol,
                budget: env.budget.sub_budget_with_work(f64::INFINITY, work_cap),
                seed: env
                    .config
                    .seed
                    .wrapping_add(177 + u64::from(restart_idx) * 37),
            };
            polish_binary_incumbent(&pctx, &mut iter.lean_solver, iters)
        },
    );
}

pub(super) fn run_root_2opt_swap_polish(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_phase: (u32, HeurPhase),
    max_lp_repairs: u32,
    work_cap: u64,
) {
    let (restart_idx, phase) = restart_phase;
    let Some(inc_sol) = (work_cap > 0).then(|| st.inc.clone_orig_sol()).flatten() else {
        return;
    };
    if !root_budget_allows(env, st) {
        return;
    }
    let dual = root_heur_dual(st, iter);
    run_root_recorded(
        env,
        st,
        (Component::Polish2Opt, phase, "root:polish_2opt"),
        dual,
        Some(work_cap),
        |reduced, map, iters| {
            let sctx = SwapPolishCtx {
                orig_problem: env.orig_problem,
                reduced,
                map,
                lp: &iter.lean_lp,
                cur_lb: &iter.lean_lp.col_lb,
                cur_ub: &iter.lean_lp.col_ub,
                inc_orig_sol: &inc_sol,
                budget: env.budget.sub_budget_with_work(f64::INFINITY, work_cap),
                seed: env
                    .config
                    .seed
                    .wrapping_add(313 + u64::from(restart_idx) * 41),
            };
            let mut rep = iter.has_continuous.then_some(SwapLpRepair {
                solver: &mut iter.lean_solver,
                basis: None,
                reduced_costs: None,
                max_repair_calls: max_lp_repairs,
                repair_iter_cap: 180,
            });
            polish_binary_2opt(&sctx, rep.as_mut(), iters)
        },
    );
}

const INTER_ROUND_WORK_FLOOR: u64 = 60_000;
const INTER_ROUND_WORK_CEIL: u64 = 2_000_000;
const INTER_ROUND_WORK_DIVISOR: u64 = 6;
const INTER_ROUND_DIVE_STEPS: usize = 120;

#[must_use]
pub(super) fn inter_round_work_cap(cut_work_so_far: u64) -> u64 {
    (cut_work_so_far / INTER_ROUND_WORK_DIVISOR)
        .clamp(INTER_ROUND_WORK_FLOOR, INTER_ROUND_WORK_CEIL)
}

#[must_use]
pub(super) fn should_run_inter_round(
    round: usize,
    heur_work_spent: u64,
    cut_work_so_far: u64,
) -> bool {
    let milestone = round == 0 || round == 1 || (round >= 3 && (round - 3).is_multiple_of(4));
    milestone && heur_work_spent < inter_round_work_cap(cut_work_so_far)
}

pub(super) struct InterRoundHeurParams<'a> {
    pub(super) env: &'a RootEnv<'a>,
    pub(super) reduced: &'a MipProblem,
    pub(super) map: &'a PresolveMap,
    pub(super) lean_lp: &'a LpProblem,
    pub(super) lean_solver: &'a mut DualSimplexSolver,
    pub(super) lean_basis: Basis,
    pub(super) down_locks: &'a [u32],
    pub(super) up_locks: &'a [u32],
    pub(super) has_continuous: bool,
    pub(super) inc: &'a mut IncumbentTracker,
    pub(super) heuristics_s: &'a mut f64,
    pub(super) restart_idx: u32,
}

#[derive(Clone, Copy)]
struct RoundHeurRun<'a> {
    comp: Component,
    source: &'a str,
    seed: u64,
    work_cap: u64,
}

pub(super) struct InterRoundHeurView<'a> {
    params: InterRoundHeurParams<'a>,
    heur_work_spent: u64,
}

impl<'a> InterRoundHeurView<'a> {
    pub(super) const fn new(params: InterRoundHeurParams<'a>) -> Self {
        Self {
            params,
            heur_work_spent: 0,
        }
    }

    #[inline]
    fn feedback(&self, gap_closed: bool) -> RoundHeurFeedback {
        RoundHeurFeedback {
            primal_bound: self.params.inc.primal_bound(),
            gap_closed,
        }
    }

    pub(super) fn run_round(&mut self, req: &mut RoundHeurRequest<'_, '_>) -> RoundHeurFeedback {
        let cfg = &self.params.env.config;
        if !cfg.enable_heuristics || !cfg.toggles.is_enabled(Component::InterRoundHeur) {
            return self.feedback(false);
        }
        if self.params.inc.bound_fathoms(req.cur_min_dual) {
            return self.feedback(true);
        }
        if self.params.env.budget.is_time_exceeded()
            || self.params.env.budget.lp_iters_exceeded(*req.lp_iters)
            || !should_run_inter_round(req.round, self.heur_work_spent, req.cut_work_so_far)
        {
            return self.feedback(false);
        }

        let rem_work =
            inter_round_work_cap(req.cut_work_so_far).saturating_sub(self.heur_work_spent);
        let round_cap = (rem_work / 2).max(20_000).min(rem_work);
        let w0 = crate::work::current();
        let seed_base = cfg
            .seed
            .wrapping_add(u64::from(self.params.restart_idx) * 97 + (req.round as u64) * 31 + 503);
        let has_cont = self.params.has_continuous;
        self.run_one(
            req,
            RoundHeurRun {
                comp: Component::Rounding,
                source: "root_cut_round:rounding",
                seed: seed_base,
                work_cap: (round_cap / 2).max(10_000).min(round_cap),
            },
            |ctx, solver, iters| {
                try_rounding_heuristic(ctx, solver, has_cont, RoundingMode::Basic, iters)
            },
        );

        let spent_now = crate::work::current().saturating_sub(w0);
        if !self.params.inc.bound_fathoms(req.cur_min_dual)
            && spent_now < round_cap
            && !self.params.env.budget.is_time_exceeded()
            && !self.params.env.budget.lp_iters_exceeded(*req.lp_iters)
        {
            let dive_work = round_cap.saturating_sub(spent_now);
            if let Some(orig_inc) = self.params.inc.clone_orig_sol() {
                if req.round == 1 || (req.round >= 7 && (req.round - 7).is_multiple_of(8)) {
                    self.run_one(
                        req,
                        RoundHeurRun {
                            comp: Component::RinsDive,
                            source: "root_cut_round:rins_dive",
                            seed: seed_base.wrapping_add(13),
                            work_cap: dive_work,
                        },
                        |ctx, solver, iters| try_rins_dive(ctx, solver, &orig_inc, iters),
                    );
                }
            } else if req.round == 0 || (req.round >= 3 && (req.round - 3).is_multiple_of(4)) {
                self.run_one(
                    req,
                    RoundHeurRun {
                        comp: Component::Diving,
                        source: "root_cut_round:diving",
                        seed: seed_base.wrapping_add(29),
                        work_cap: dive_work,
                    },
                    |ctx, solver, iters| {
                        try_diving_heuristic(
                            ctx,
                            solver,
                            DiveMode::CoeffLock,
                            INTER_ROUND_DIVE_STEPS,
                            iters,
                        )
                    },
                );
            }
        }
        self.heur_work_spent = self
            .heur_work_spent
            .saturating_add(crate::work::current().saturating_sub(w0));
        self.feedback(self.params.inc.bound_fathoms(req.cur_min_dual))
    }

    fn run_one<F>(&mut self, req: &mut RoundHeurRequest<'_, '_>, run: RoundHeurRun<'_>, f: F)
    where
        F: FnOnce(&HeurCtx<'_>, &mut DualSimplexSolver, &mut u64) -> Option<(f64, Vec<f64>)>,
    {
        let p = &mut self.params;
        if !p.env.config.toggles.is_enabled(run.comp)
            || p.env.budget.lp_iters_exceeded(*req.lp_iters)
        {
            return;
        }
        let (t0, work_before, lp_before, mark) = (
            Timer::start(),
            crate::work::current(),
            *req.lp_iters,
            ProfileMark::start(),
        );
        let primal_before = p.inc.orig_obj();
        let dual_bound = req
            .cur_min_dual
            .is_finite()
            .then(|| p.lean_lp.to_orig_obj(req.cur_min_dual));
        let rem_lp = p.env.budget.global_remaining_lp_iters(*req.lp_iters);
        let ctx = HeurCtx {
            orig_problem: p.env.orig_problem,
            reduced: p.reduced,
            map: p.map,
            lp: p.lean_lp,
            cur_lb: &p.lean_lp.col_lb,
            cur_ub: &p.lean_lp.col_ub,
            lp_primal: req.primal,
            basis: &p.lean_basis,
            down_locks: p.down_locks,
            up_locks: p.up_locks,
            budget: p
                .env
                .budget
                .sub_budget_with_work(f64::INFINITY, run.work_cap),
            seed: run.seed,
            best_min_obj: p.inc.min_obj(),
            max_repair_iters: rem_lp.min(400),
        };
        let res = f(&ctx, p.lean_solver, req.lp_iters);
        let dt = t0.elapsed_s();
        let work_used = crate::work::current().saturating_sub(work_before);
        let lp_iters_used = (*req.lp_iters).saturating_sub(lp_before);
        *p.heuristics_s += dt;
        req.telemetry.lp.merge(&p.lean_solver.take_telemetry());
        req.profiler.record(ProfileComponent::Heuristics, mark);
        let found = res.is_some();
        let improved = res.is_some_and(|(_, sol)| {
            p.inc.try_accept_opt_trace(
                p.env.orig_problem,
                sol,
                NodeId(0),
                run.source,
                p.env.budget,
                req.trace.as_deref_mut(),
            )
        });
        let outcome = match (improved, found) {
            (true, _) => HeurOutcome::Improved,
            (false, true) => HeurOutcome::FeasibleNoImprove,
            (false, false) => HeurOutcome::NoSolution,
        };
        let rec = HeurCallRecord {
            termination: None,
            phase: HeurPhase::RootInterRound,
            component: run.comp.as_str().to_string(),
            work_before,
            work_used,
            lp_iters_used,
            fixing_rate_pct: None,
            compact_vars: 0,
            compact_nnz: 0,
            outcome,
            primal_before,
            primal_after: if improved {
                p.inc.orig_obj()
            } else {
                primal_before
            },
            dual_bound,
            pruned_tree_weight: 0.0,
        };
        req.telemetry.record_heur_call(rec, found, dt);
    }
}

fn build_root_cut_cfg(
    cut_cfg: &CutConfig,
    lp: &LpProblem,
    root_lp_work: u64,
    is_secondary_pass: bool,
    cut_budget_frac: Option<f64>,
) -> CutConfig {
    let mut call_cfg = cut_cfg.clone();
    let orig_num_rows = lp
        .orig_row_map
        .iter()
        .position(Option::is_none)
        .unwrap_or(lp.num_rows);
    let orig_nnz = lp
        .row_starts
        .get(orig_num_rows)
        .copied()
        .unwrap_or(lp.row_vals.len());
    let base_work = call_cfg
        .work_budget
        .unwrap_or_else(|| root_cut_work_budget(root_lp_work, orig_nnz));
    let frac = cut_budget_frac.unwrap_or(if is_secondary_pass {
        call_cfg.restart_budget_frac
    } else {
        1.0
    });
    call_cfg.work_budget = Some(((base_work as f64) * frac).round().max(1.0) as u64);
    call_cfg
}

macro_rules! run_root_cuts {
    ($st:expr, $iter:expr, $call_cfg:expr, $debug_sol:expr, $scope:expr, $primal_orig:expr, $final_lp:expr, $round_heur:expr) => {{
        let cut_env = CutEnv {
            reduced: &$st.reduced,
            map: &$st.map,
            debug_sol: $debug_sol,
            cut_cfg: &$call_cfg,
        };
        let mut pctx = CutLoopProfileCtx {
            lp_iters: &mut $st.metrics.lp_iters,
            telemetry: &mut $st.metrics.telemetry,
            profiler: &mut $st.metrics.profiler,
            best_root_cut_obj: &mut $st.cut.best_root_cut_obj,
            primal_orig: $primal_orig,
            scope: $scope,
            outputs: CutLoopOutputs {
                trace: Some(&mut *$st.trace),
                final_lp: Some($final_lp),
            },
            hooks: CutLoopHooks {
                dual_archive: Some(&mut $st.cut.dual_archive),
                round_heur: $round_heur,
            },
        };
        run_root_cut_loop_profiled(
            &cut_env,
            &mut $iter.lp,
            &mut $iter.root_sol.basis,
            &mut $st.cut.cut_cache,
            &$iter.root_sol.primal,
            &mut pctx,
        )
    }};
}

pub(super) fn run_root_cuts_direct(
    cut_cfg: &CutConfig,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    cut_debug_sol: Option<&crate::paranoia::DebugSolution>,
    opts: (bool, Option<f64>, bool),
    final_lp: &mut Option<crate::lp::ReusableLp>,
    round_heur: Option<crate::cuts::RoundHeurHook<'_>>,
) -> usize {
    let call_cfg = build_root_cut_cfg(cut_cfg, &iter.lp, iter.root_lp_work, opts.0, opts.1);
    let scope = CutLoopScope {
        model_generation: st.cut.model_generation,
        cur_primal_bound: st.inc.primal_bound(),
        min_obj_offset: st.inc.min_obj_offset(),
        use_cutoff_scope: opts.2,
    };
    let primal_orig = st.inc.orig_obj();
    run_root_cuts!(
        st,
        iter,
        call_cfg,
        cut_debug_sol,
        scope,
        primal_orig,
        final_lp,
        round_heur
    )
}

pub(super) fn invoke_root_cuts_with_inter_heur(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
    cut_cfg: &CutConfig,
    final_lp: &mut Option<crate::lp::ReusableLp>,
) -> usize {
    let use_cutoff_scope = restart_idx > 0 || st.cut.root_rc_fixed_any;
    let cut_debug_sol = st
        .debug_sol
        .as_ref()
        .filter(|dbg| {
            !use_cutoff_scope
                || st
                    .inc
                    .debug_sol_is_strictly_better(dbg.min_obj(env.orig_problem))
        })
        .cloned();
    let scope = CutLoopScope {
        model_generation: st.cut.model_generation,
        cur_primal_bound: st.inc.primal_bound(),
        min_obj_offset: st.inc.min_obj_offset(),
        use_cutoff_scope,
    };
    let primal_orig = st.inc.orig_obj();
    let budget_frac = match restart_idx {
        0 => None,
        1 => Some(0.75),
        _ => Some(0.50),
    };
    let call_cfg = build_root_cut_cfg(
        cut_cfg,
        &iter.lp,
        iter.root_lp_work,
        restart_idx > 0,
        budget_frac,
    );
    let use_inter_heur =
        env.config.enable_heuristics && env.config.toggles.is_enabled(Component::InterRoundHeur);
    let mut inter_heur = use_inter_heur.then(|| {
        InterRoundHeurView::new(InterRoundHeurParams {
            env,
            reduced: &st.reduced,
            map: &st.map,
            lean_lp: &iter.lean_lp,
            lean_solver: &mut iter.lean_solver,
            lean_basis: iter.root_sol.basis.clone(),
            down_locks: &iter.down_locks,
            up_locks: &iter.up_locks,
            has_continuous: iter.has_continuous,
            inc: &mut st.inc,
            heuristics_s: &mut st.metrics.heuristics_s,
            restart_idx,
        })
    });
    let mut round_heur_cb = |req: &mut RoundHeurRequest<'_, '_>| {
        inter_heur
            .as_mut()
            .map_or_else(Default::default, |v| v.run_round(req))
    };
    run_root_cuts!(
        st,
        iter,
        call_cfg,
        cut_debug_sol.as_ref(),
        scope,
        primal_orig,
        final_lp,
        use_inter_heur.then_some(&mut round_heur_cb)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pre_lp_gate_skips_pure_lps_and_small_fast_models() {
        assert!(!should_run_pre_lp_feas_jump(50_000, 50_000, 300_000, 0));
        assert!(!should_run_pre_lp_feas_jump(233, 2_013, 2_745, 2_013));
        assert!(!should_run_pre_lp_feas_jump(811, 1_276, 3_106, 170));
        assert!(!should_run_pre_lp_feas_jump(326, 6_080, 30_975, 6_080));
        assert!(!should_run_pre_lp_feas_jump(32, 4_484, 44_211, 4_484));
        assert!(!should_run_pre_lp_feas_jump(1_388, 2_376, 4_752, 2_376));
        assert!(!should_run_pre_lp_feas_jump(1_153, 1_704, 3_408, 1_704));
    }

    #[test]
    fn pre_lp_gate_triggers_on_medium_dense_and_large_milps() {
        assert!(should_run_pre_lp_feas_jump(1_820, 4_150, 18_200, 4_150));
        assert!(should_run_pre_lp_feas_jump(2_421, 72_732, 215_720, 72_732));
        assert!(should_run_pre_lp_feas_jump(3_132, 10_210, 175_784, 10_210));
        assert!(should_run_pre_lp_feas_jump(5_828, 4_618, 28_049, 4_618));
        assert!(should_run_pre_lp_feas_jump(43_305, 47_426, 262_251, 47_426));
        assert!(should_run_pre_lp_feas_jump(
            99_583, 128_968, 495_882, 128_968
        ));
        assert!(should_run_pre_lp_feas_jump(1_000, 2_000, 40_000, 500));
        assert!(!should_run_pre_lp_feas_jump(999, 2_000, 40_000, 500));
    }

    #[test]
    fn pre_lp_schedule_is_deterministic_bounded_and_escalating() {
        let small = pre_lp_feas_jump_schedule(1_000);
        assert_eq!(small, [(701, 750_000), (1409, 1_500_000)]);

        let mid = pre_lp_feas_jump_schedule(20_000);
        assert_eq!(mid, [(701, 2_000_000), (1409, 5_000_000)]);

        let huge = pre_lp_feas_jump_schedule(500_000);
        assert_eq!(huge, [(701, 10_000_000), (1409, 28_000_000)]);
        assert!(huge[0].1 < huge[1].1);
        assert_ne!(huge[0].0, huge[1].0);
    }

    #[test]
    fn inter_round_schedule_enforces_deterministic_work_cap_and_milestones() {
        assert_eq!(inter_round_work_cap(0), INTER_ROUND_WORK_FLOOR);
        assert_eq!(inter_round_work_cap(600_000), 100_000);
        assert_eq!(inter_round_work_cap(100_000_000), INTER_ROUND_WORK_CEIL);

        assert!(should_run_inter_round(0, 0, 100_000));
        assert!(should_run_inter_round(1, 0, 100_000));
        assert!(!should_run_inter_round(2, 0, 100_000));
        assert!(should_run_inter_round(3, 0, 100_000));
        assert!(!should_run_inter_round(4, 0, 100_000));
        assert!(should_run_inter_round(7, 0, 100_000));
        assert!(!should_run_inter_round(0, INTER_ROUND_WORK_FLOOR, 100_000));
    }

    #[test]
    fn local_mip_4m_nnz_effort_scaling_is_bounded_and_overflow_free() {
        assert_eq!(LOCAL_MIP_MAX_NNZ, 4_000_000);
        let (pre_max, pre_stall) = pre_lp_local_mip_efforts(50_000, 10_000, LOCAL_MIP_MAX_NNZ);
        assert!(pre_max > 0 && pre_stall > 0 && pre_stall <= pre_max);
        let (post_max_inc, post_stall_inc) =
            post_lp_local_mip_efforts(50_000, 10_000, LOCAL_MIP_MAX_NNZ, true);
        assert!(post_max_inc > 0 && post_stall_inc > 0 && post_stall_inc <= post_max_inc);
        let (post_max_no, post_stall_no) =
            post_lp_local_mip_efforts(50_000, 10_000, LOCAL_MIP_MAX_NNZ, false);
        assert!(post_max_no > 0 && post_stall_no > 0 && post_stall_no <= post_max_no);
    }

    fn make_pre_lp_cutoff_fixture() -> (MipProblem, PresolveMap) {
        use crate::index::ColIdx;
        use crate::problem::{ConstraintRow, ObjSense, RowSense, VarType, Variable};

        let bin = |name: &str, obj: f64| Variable {
            name: name.to_string(),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj,
        };
        let prob = MipProblem::new(
            "pre_lp_ungate_cutoff".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![bin("x0", -1.0), bin("x1", -2.0), bin("x2", -2.0)],
            vec![
                ConstraintRow {
                    name: "r0".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "r1".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(2)],
                    vals: vec![1.0, 1.0],
                },
            ],
        );
        let map = PresolveMap {
            orig_num_vars: 3,
            reduced_to_orig: vec![0, 1, 2],
            fixed_values: vec![None; 3],
            postsolve_ops: Vec::new(),
        };
        (prob, map)
    }

    #[test]
    fn pre_lp_local_mip_improves_existing_incumbent_and_skips_when_fathomed() {
        use crate::budget::Budget;
        use crate::lp::LpMethod;
        use crate::search::root::{RootCutDualState, RootModel};
        use crate::search::telemetry::SearchMetrics;
        use crate::search::types::{SearchConfig, SearchRole, SearchVerbosity};
        use crate::toggles::SolverToggles;
        use crate::trace_log::TraceLog;

        let (prob, map) = make_pre_lp_cutoff_fixture();
        let lean_lp = LpProblem::from_mip(&prob, None, None);
        let cfg = SearchConfig {
            time_limit_s: f64::INFINITY,
            seed: 42,
            threads: 1,
            verbosity: SearchVerbosity::Quiet,
            enable_strong_branching: true,
            enable_heuristics: true,
            max_nodes: None,
            role: SearchRole::TopLevel,
            toggles: SolverToggles::default(),
            lp_method: LpMethod::Auto,
            lp_dualize: crate::lp::DualizePolicy::Auto,
            initial_primal_cutoff: None,
            capture: crate::replay::SnapshotCaptureConfig::default(),
        };
        let env = RootEnv {
            orig_problem: &prob,
            config: &cfg,
            debug_sol: None,
            budget: Budget::unbounded(),
            obj_is_integral: true,
            obj_lattice: None,
        };
        let mut trace = TraceLog::default();
        let mut st = RootState::from_parts(
            &env,
            RootModel {
                reduced: prob.clone(),
                map,
                init_conflicts: Vec::new(),
            },
            IncumbentTracker::default(),
            SearchMetrics::start(),
            &mut trace,
            (f64::NEG_INFINITY, None, RootCutDualState::new(false, None)),
        );
        let int_vars = vec![0, 1, 2];

        assert!(st.inc.try_accept(
            &prob,
            vec![1.0, 0.0, 0.0],
            NodeId(0),
            "root_pre_lp:feas_jump",
            env.budget,
            st.trace,
        ));
        assert_eq!(st.inc.orig_obj(), Some(-1.0));

        run_pre_lp_local_mip(&env, &mut st, &lean_lp, &int_vars);
        let lmip_calls = |s: &RootState<'_, '_>| {
            s.metrics
                .telemetry
                .heuristics
                .get(Component::LocalMip.as_str())
                .map(|h| h.calls)
        };
        assert_eq!(lmip_calls(&st), Some(1));
        assert!(
            st.metrics
                .telemetry
                .heur_calls
                .iter()
                .any(|c| c.component == Component::LocalMip.as_str()
                    && c.phase == HeurPhase::PreLp)
        );
        assert_eq!(st.inc.orig_obj(), Some(-4.0));
        assert!(st.trace.events().iter().any(|ev| matches!(
            ev,
            TraceEvent::Incumbent { source: Some(s), .. } if s == "root_pre_lp:local_mip"
        )));

        st.dual.min_dual = -4.0;
        run_pre_lp_local_mip(&env, &mut st, &lean_lp, &int_vars);
        assert_eq!(lmip_calls(&st), Some(1));
    }
}
