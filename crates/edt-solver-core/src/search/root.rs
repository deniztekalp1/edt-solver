//! Root-node solve pipeline: pre-LP Feasibility Jump, root LP, cuts, and handoff to B&B.

use crate::budget::{Budget, Timer};
use crate::conflict_graph::BinaryConflictGraph;
use crate::cuts::dual_archive::RootDualArchive;
use crate::cuts::{CutConfig, RootCutCache};
use crate::lp::{DualSimplexSolver, LpProblem, LpSolution, LpStatus};
use crate::paranoia::DebugSolution;
use crate::presolve::{BlockProjectionCertData, PresolveMap};
use crate::problem::{MipProblem, VarType};
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::search::assign_pricing::run_root_assignment_pricing;
use crate::search::fbbt::FbbtWork;
use crate::search::leaf::{IntegralLeafOutcome, LeafBounds, LeafVerifyCtx, resolve_integral_leaf};
use crate::search::root_heuristics::{run_pre_cut_heuristics, run_root_heuristics_phase};
use crate::search::root_local_mip::invoke_root_cuts_with_inter_heur;
use crate::search::root_local_mip::{
    run_pre_lp_cdsearch, run_pre_lp_feas_jump, run_pre_lp_local_mip, run_pre_lp_packing_heur,
    try_finish_pre_lp_trivial_optimal,
};
use crate::search::root_lp::{
    fallback_post_cut_lp_solve, finish_root_bound_closed_impl, finish_root_dual_cutoff,
    finish_root_infeasible, handle_root_lp_status, solve_root_lp_dispatch,
};
use crate::search::root_rc::{RestartAction, run_root_rc_fix_loop};
use crate::search::root_reduction::RootResumeState;
use crate::search::root_reduction::{
    record_post_cut_root_bound, record_root_bound_after_cuts, root_reduction_total_work_cap,
    run_root_symmetry_phase, try_root_restart,
};
use crate::search::separator_decomp::run_pre_lp_separator_decomp;
use crate::search::submip::FixRateAdapter;
use crate::search::symmetry::SymmetryData;
use crate::search::target_reform::run_pre_lp_target_reform;
use crate::search::telemetry::{IncumbentTracker, SearchMetrics};
use crate::search::types::{
    ObjLattice, SearchConfig, SearchOutput, SearchProblem, certified_lattice_optimal,
    compute_var_locks, detect_exact_obj_lattice, round_min_dual_to_lattice, to_min_obj,
};
use crate::stats::{SolveStatus, TraceEvent};
use crate::toggles::Component;
use crate::trace_log::TraceLog;
use std::sync::Arc;

/// Discriminated work budget for root reduction and restart presolve.
#[derive(Clone, Copy, Debug, Default)]
pub(super) enum RootReductionBudget {
    #[default]
    Unlimited,
    Capped {
        used: u64,
        cap: u64,
    },
}

impl RootReductionBudget {
    #[inline]
    pub(super) fn set_cap(&mut self, cap: u64) {
        *self = Self::Capped { used: 0, cap };
    }

    #[inline]
    pub(super) fn add_used(&mut self, delta: u64) {
        if let Self::Capped { used, .. } = self {
            *used = used.saturating_add(delta);
        }
    }

    #[inline]
    pub(super) fn is_exhausted(self) -> bool {
        matches!(self, Self::Capped { used, cap } if used >= cap)
    }
}

pub(super) struct RootModel {
    pub(super) reduced: MipProblem,
    pub(super) map: PresolveMap,
    pub(super) init_conflicts: Vec<(usize, bool, usize, bool)>,
}

pub(super) struct RootLpBundle {
    pub(super) lp: LpProblem,
    pub(super) lp_solver: DualSimplexSolver,
    pub(super) root_sol: LpSolution,
    pub(super) int_vars: Vec<usize>,
    pub(super) down_locks: Vec<u32>,
    pub(super) up_locks: Vec<u32>,
    pub(super) has_continuous: bool,
    pub(super) root_lp_iters: u64,
    pub(super) root_lp_work: u64,
}

pub(super) struct RootCutDualState {
    pub(super) root_rc_fixed_any: bool,
    pub(super) model_generation: u64,
    pub(super) best_root_cut_obj: f64,
    pub(super) cut_cache: RootCutCache,
    pub(super) dual_archive: RootDualArchive,
    pub(super) conflict_graph: Option<Arc<BinaryConflictGraph>>,
    pub(super) block_proj_cert: Option<Arc<BlockProjectionCertData>>,
    pub(super) rins_fix_adapter: FixRateAdapter,
    pub(super) red_budget: RootReductionBudget,
}

impl RootCutDualState {
    pub(super) fn new(
        multi_dual_rc: bool,
        block_proj_cert: Option<Arc<BlockProjectionCertData>>,
    ) -> Self {
        Self {
            root_rc_fixed_any: false,
            model_generation: 0,
            best_root_cut_obj: f64::NEG_INFINITY,
            cut_cache: RootCutCache::default(),
            dual_archive: RootDualArchive::new(multi_dual_rc),
            conflict_graph: None,
            block_proj_cert,
            rins_fix_adapter: FixRateAdapter::default(),
            red_budget: RootReductionBudget::Unlimited,
        }
    }
}

/// Prepared root state handed off to the main B&B tree when root processing doesn't terminate early.
pub(super) struct RootReady {
    pub(super) model: RootModel,
    pub(super) lp: RootLpBundle,
    pub(super) cut: RootCutDualState,
    pub(super) fbbt: FbbtWork,
    pub(super) symmetry: SymmetryData,
    pub(super) root_min_dual: f64,
    pub(super) inc: IncumbentTracker,
    pub(super) metrics: SearchMetrics,
    pub(super) debug_sol: Option<DebugSolution>,
    pub(super) root_restarts_done: u32,
}

impl RootReady {
    fn from_state(
        st: RootState<'_, '_>,
        iter: RootIterData,
        fbbt: FbbtWork,
        restart_idx: u32,
    ) -> Self {
        Self {
            model: RootModel {
                reduced: st.reduced,
                map: st.map,
                init_conflicts: st.init_conflicts,
            },
            lp: RootLpBundle {
                lp: iter.lp,
                lp_solver: iter.aux.lp_solver,
                root_sol: iter.root_sol,
                int_vars: iter.aux.int_vars,
                down_locks: iter.down_locks,
                up_locks: iter.up_locks,
                has_continuous: iter.has_continuous,
                root_lp_iters: iter.root_lp_iters,
                root_lp_work: iter.root_lp_work,
            },
            cut: st.cut,
            fbbt,
            symmetry: iter.aux.symmetry,
            root_min_dual: st.dual.min_dual,
            inc: st.inc,
            metrics: st.metrics,
            debug_sol: st.debug_sol,
            root_restarts_done: restart_idx,
        }
    }
}

pub(super) enum RootOutcome {
    Finished(Box<SearchOutput>),
    Ready(Box<RootReady>),
}

/// Narrow outcome returned by root-level structural reformulation hooks.
pub(super) enum RootReformOutcome {
    Continue,
    Finished(Box<SearchOutput>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RootReformHook {
    SeparatorDecomp,
    TargetReform,
    PackingHeur,
    AssignmentPricing,
}

enum RootReformCtx<'a> {
    PreLp(&'a LpProblem),
    PostLp(&'a RootIterData),
}

fn dispatch_root_reform(
    hook: RootReformHook,
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    ctx: RootReformCtx<'_>,
) -> RootReformOutcome {
    match (hook, ctx) {
        (RootReformHook::SeparatorDecomp, RootReformCtx::PreLp(lean_lp)) => {
            run_pre_lp_separator_decomp(env, st, lean_lp)
        }
        (RootReformHook::TargetReform, RootReformCtx::PreLp(lean_lp)) => {
            run_pre_lp_target_reform(env, st, lean_lp)
        }
        (RootReformHook::PackingHeur, RootReformCtx::PreLp(_)) => run_pre_lp_packing_heur(env, st),
        (RootReformHook::AssignmentPricing, RootReformCtx::PostLp(iter)) => {
            if !env.config.allows_submip()
                || !env.config.toggles.is_enabled(Component::AssignmentPricing)
                || st.root_bound_fathoms()
            {
                return RootReformOutcome::Continue;
            }
            run_root_assignment_pricing(env, st, iter)
        }
        _ => RootReformOutcome::Continue,
    }
}

/// Shared read-only configuration for root processing.
pub(super) struct RootEnv<'a> {
    pub(super) orig_problem: &'a MipProblem,
    pub(super) config: &'a SearchConfig,
    pub(super) debug_sol: Option<&'a DebugSolution>,
    pub(super) budget: Budget,
    pub(super) obj_is_integral: bool,
    pub(super) obj_lattice: Option<ObjLattice>,
}

pub(super) struct RootDualState {
    pub(super) min_dual: f64,
    pub(super) obj_lattice: Option<ObjLattice>,
    pub(super) certified_min_dual: Option<f64>,
}

pub(super) struct RootState<'a, 'b> {
    pub(super) reduced: MipProblem,
    pub(super) map: PresolveMap,
    pub(super) init_conflicts: Vec<(usize, bool, usize, bool)>,
    pub(super) inc: IncumbentTracker,
    pub(super) metrics: SearchMetrics,
    pub(super) trace: &'a mut TraceLog<'b>,
    pub(super) dual: RootDualState,
    pub(super) debug_sol: Option<DebugSolution>,
    pub(super) cut: RootCutDualState,
}

impl RootState<'_, '_> {
    pub(super) fn refresh_reduced_obj_lattice(&mut self, env: &RootEnv<'_>) {
        self.dual.obj_lattice = env
            .config
            .toggles
            .is_enabled(Component::Lattice)
            .then(|| detect_exact_obj_lattice(&self.reduced))
            .flatten();
    }

    pub(super) fn record_certified_min_dual(
        &mut self,
        env: &RootEnv<'_>,
        cert_min: f64,
        label: &str,
    ) {
        self.dual.certified_min_dual = Some(
            self.dual
                .certified_min_dual
                .map_or(cert_min, |prev| prev.max(cert_min)),
        );
        if let Some(dbg) = self.debug_sol.as_ref()
            && self
                .inc
                .debug_sol_is_strictly_better(dbg.min_obj(env.orig_problem))
        {
            dbg.check_min_dual(env.orig_problem, cert_min, label);
        }
    }

    pub(super) fn record_certified_root_dual(
        &mut self,
        env: &RootEnv<'_>,
        safe_dual: Option<crate::types::ExactLpDual>,
        cutoff_dependent: bool,
    ) {
        let Some(orig_db) = safe_dual else {
            return;
        };
        let raw_min = orig_db.to_min(env.orig_problem.obj_sense).value();
        let rounded = round_min_dual_to_lattice(raw_min, self.dual.obj_lattice);
        let valid = if cutoff_dependent {
            self.inc.min_obj().map_or(rounded, |bm| rounded.min(bm))
        } else {
            rounded
        };
        if valid.is_finite() {
            self.record_certified_min_dual(env, valid, "root_certified_lattice_dual");
        }
    }

    pub(super) fn is_certified_root_optimal(&self) -> bool {
        matches!(
            (self.inc.verified_min_obj(), self.dual.certified_min_dual),
            (Some(inc_min), Some(cert_dual))
                if certified_lattice_optimal(inc_min, cert_dual, self.dual.obj_lattice)
        )
    }

    pub(super) fn root_bound_fathoms(&self) -> bool {
        self.is_certified_root_optimal() || self.inc.bound_fathoms(self.dual.min_dual)
    }

    pub(super) fn finish_root_bound_closed(
        &mut self,
        lp: &LpProblem,
        budget: Budget,
        proved_exact: bool,
    ) -> Box<SearchOutput> {
        finish_root_bound_closed_impl(self, lp, budget, proved_exact)
    }
}

pub(super) struct RootIterAux {
    pub(super) lp_solver: DualSimplexSolver,
    pub(super) int_vars: Vec<usize>,
    pub(super) symmetry: SymmetryData,
    pub(super) initial_incumbent: Option<f64>,
    pub(super) pre_cut_primal: Option<Vec<f64>>,
    pub(super) rins: super::rins_two_round::RootRins,
}

pub(super) struct RootIterData {
    pub(super) lp: LpProblem,
    pub(super) lean_lp: LpProblem,
    pub(super) lean_solver: DualSimplexSolver,
    pub(super) root_sol: LpSolution,
    pub(super) down_locks: Vec<u32>,
    pub(super) up_locks: Vec<u32>,
    pub(super) has_continuous: bool,
    pub(super) root_lp_work: u64,
    pub(super) root_lp_iters: u64,
    pub(super) central_primal: Option<Vec<f64>>,
    pub(super) aux: RootIterAux,
}

pub(super) fn paranoia_check_root_state(
    env: &RootEnv<'_>,
    st: &RootState<'_, '_>,
    lp: &LpProblem,
    check_dual: bool,
    context: &str,
) {
    if let Some(dbg) = st.debug_sol.as_ref()
        && st
            .inc
            .debug_sol_is_strictly_better(dbg.min_obj(env.orig_problem))
    {
        dbg.check_lp_feasible(&st.map.reduced_to_orig, lp, context);
        if check_dual {
            dbg.check_min_dual(env.orig_problem, st.dual.min_dual, "root_min_dual");
        }
    }
}

fn init_root_state<'a, 'b>(
    env: &RootEnv<'_>,
    prob: SearchProblem<'_>,
    trace: &'a mut TraceLog<'b>,
) -> RootState<'a, 'b> {
    let reduced_obj_lattice = env
        .config
        .toggles
        .is_enabled(Component::Lattice)
        .then(|| detect_exact_obj_lattice(prob.reduced))
        .flatten();
    let mut inc =
        IncumbentTracker::with_cutoff(env.orig_problem.obj_sense, env.config.initial_primal_cutoff);
    inc.set_min_obj_offset(to_min_obj(
        env.orig_problem.obj_sense,
        prob.reduced.obj_offset,
    ));
    RootState {
        reduced: prob.reduced.clone(),
        map: prob.map.clone(),
        init_conflicts: prob.initial_conflicts.to_vec(),
        inc,
        metrics: SearchMetrics::start(),
        trace,
        dual: RootDualState {
            min_dual: f64::NEG_INFINITY,
            obj_lattice: reduced_obj_lattice,
            certified_min_dual: None,
        },
        debug_sol: env.debug_sol.cloned(),
        cut: RootCutDualState::new(
            env.config.toggles.is_enabled(Component::MultiDualRc),
            prob.block_proj_cert.cloned().map(Arc::new),
        ),
    }
}

#[cfg(test)]
pub(super) use solve_root_with_restarts_ref as solve_root_with_restarts;

pub(super) fn solve_root_with_restarts_ref(
    env: &RootEnv<'_>,
    prob: SearchProblem<'_>,
    trace: &mut TraceLog<'_>,
    cut_cfg: Option<&CutConfig>,
) -> RootOutcome {
    let st = init_root_state(env, prob, trace);
    run_root_restart_loop(env, st, 0, cut_cfg)
}

pub(super) fn solve_root_from_resume(
    env: &RootEnv<'_>,
    resume: RootResumeState,
    trace: &mut TraceLog<'_>,
    cut_cfg: Option<&CutConfig>,
) -> RootOutcome {
    let restart_idx = resume.restart_idx;
    let st = resume.into_root_state(env, trace);
    run_root_restart_loop(env, st, restart_idx, cut_cfg)
}

fn run_root_restart_loop(
    env: &RootEnv<'_>,
    mut st: RootState<'_, '_>,
    mut restart_idx: u32,
    cut_cfg: Option<&CutConfig>,
) -> RootOutcome {
    let finish_root = |final_cols: usize, mut out: Box<SearchOutput>| {
        out.telemetry.search.root_final_cols = Some(final_cols);
        RootOutcome::Finished(out)
    };

    loop {
        let iter_work0 = crate::work::current();
        let mut iter = match solve_root_lp_phase(env, &mut st, restart_idx) {
            Ok(d) => d,
            Err(out) => return finish_root(st.reduced.num_vars(), out),
        };
        if restart_idx == 0 {
            st.cut.red_budget.set_cap(root_reduction_total_work_cap(
                iter.root_lp_work,
                iter.lean_lp.row_vals.len(),
            ));
        }

        run_pre_cut_heuristics(env, &mut st, &mut iter, restart_idx);

        if restart_idx == 0
            && let RootReformOutcome::Finished(early) = dispatch_root_reform(
                RootReformHook::AssignmentPricing,
                env,
                &mut st,
                RootReformCtx::PostLp(&iter),
            )
        {
            return finish_root(st.reduced.num_vars(), early);
        }

        crate::search::central_round::run_central_rounding_phase(
            env,
            &mut st,
            &mut iter,
            restart_idx,
        );
        st.metrics.drain_lp(&mut iter.lean_solver);

        if let Some(early) = apply_root_cuts_phase(env, &mut st, &mut iter, restart_idx, cut_cfg) {
            return finish_root(st.reduced.num_vars(), early);
        }

        record_post_cut_root_bound(env, &mut st, &iter, restart_idx);
        if st.is_certified_root_optimal() {
            let out = st.finish_root_bound_closed(&iter.lp, env.budget, true);
            return finish_root(st.reduced.num_vars(), out);
        }

        if env.config.enable_heuristics {
            run_root_heuristics_phase(env, &mut st, &mut iter, restart_idx);
        }

        if st.root_bound_fathoms() {
            let out = st.finish_root_bound_closed(&iter.lp, env.budget, false);
            return finish_root(st.reduced.num_vars(), out);
        }

        let mut fbbt = FbbtWork::new(iter.lp.num_rows);
        let rc_counts =
            match run_root_rc_fix_loop(env, &mut st, &mut iter, &mut fbbt, restart_idx, cut_cfg) {
                Ok(counts) => counts,
                Err(out) => return finish_root(st.reduced.num_vars(), out),
            };
        st.cut.root_rc_fixed_any |= rc_counts.all_fixed > 0 || rc_counts.bounds_tightened > 0;
        if restart_idx > 0 {
            st.cut
                .red_budget
                .add_used(crate::work::current().saturating_sub(iter_work0));
        }
        match try_root_restart(
            env,
            &mut st,
            &iter.lp,
            rc_counts,
            (restart_idx, iter.root_lp_work),
        ) {
            RestartAction::Restart => {
                restart_idx += 1;
                st.metrics.telemetry.search.root_restarts += 1;
            }
            RestartAction::Finished(out) => {
                return finish_root(st.reduced.num_vars(), out);
            }
            RestartAction::Proceed => {
                st.metrics.telemetry.search.root_final_cols = Some(st.reduced.num_vars());
                paranoia_check_root_state(env, &st, &iter.lp, false, "root_handoff_to_bnb");
                return RootOutcome::Ready(Box::new(RootReady::from_state(
                    st,
                    iter,
                    fbbt,
                    restart_idx,
                )));
            }
        }
    }
}

fn run_pre_lp_phase(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lean_lp: &LpProblem,
    int_vars: &[usize],
) -> Option<Box<SearchOutput>> {
    for hook in [
        RootReformHook::SeparatorDecomp,
        RootReformHook::TargetReform,
        RootReformHook::PackingHeur,
    ] {
        if let RootReformOutcome::Finished(early) =
            dispatch_root_reform(hook, env, st, RootReformCtx::PreLp(lean_lp))
        {
            return Some(early);
        }
    }
    run_pre_lp_feas_jump(env, st, lean_lp, int_vars);
    run_pre_lp_local_mip(env, st, lean_lp, int_vars);
    run_pre_lp_cdsearch(env, st, lean_lp, int_vars);
    if st.is_certified_root_optimal() {
        return Some(st.finish_root_bound_closed(lean_lp, env.budget, true));
    }
    try_finish_pre_lp_trivial_optimal(env, st, lean_lp)
}

fn solve_root_lp_phase(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    restart_idx: u32,
) -> Result<RootIterData, Box<SearchOutput>> {
    let setup_mark = ProfileMark::start();
    let mut lp = LpProblem::from_mip(&st.reduced, None, None);
    crate::work::add((lp.num_rows + lp.num_cols + lp.row_vals.len()).max(1) as u64);
    st.metrics
        .profiler
        .record(ProfileComponent::RootSetup, setup_mark);
    let symmetry = run_root_symmetry_phase(env, st, &mut lp, restart_idx)?;
    let n = st.reduced.num_vars();
    let setup2_mark = ProfileMark::start();
    let lean_lp = lp.clone();
    let int_vars: Vec<usize> = (0..n)
        .filter(|&j| {
            matches!(
                st.reduced.vars[j].var_type,
                VarType::Binary | VarType::Integer
            )
        })
        .collect();
    let has_continuous = int_vars.len() < n;
    let (down_locks, up_locks) = compute_var_locks(&lp);
    st.metrics
        .profiler
        .record(ProfileComponent::RootSetup, setup2_mark);

    if restart_idx == 0
        && let Some(early) = run_pre_lp_phase(env, st, &lean_lp, &int_vars)
    {
        return Err(early);
    }

    let (root_work0, root_lp_iters0, root_t0) =
        (crate::work::current(), st.metrics.lp_iters, Timer::start());
    let seed = env.config.seed.wrapping_add(u64::from(restart_idx) * 1009);
    let (lean_solver, mut root_sol, central_primal) =
        solve_root_lp_dispatch(env, st, &lean_lp, seed);
    st.metrics.root_lp_s += root_t0.elapsed_s();
    let root_lp_work = crate::work::current().saturating_sub(root_work0);
    let root_lp_iters = st
        .metrics
        .lp_iters
        .saturating_sub(root_lp_iters0)
        .max(root_sol.iters);

    if let Some(early) = handle_root_lp_status(env, st, &lp, &root_sol, &int_vars, restart_idx) {
        return Err(early);
    }

    if let Some(early) =
        try_finish_integral_root(env, st, &lp, &mut root_sol, &int_vars, (restart_idx, 0.0))
    {
        return Err(early);
    }

    st.cut
        .dual_archive
        .try_record(st.cut.model_generation, &st.reduced, &lp, &root_sol);

    let lp_solver = lean_solver.clone();
    let t = &env.config.toggles;
    let rinc = t.rins_two_round_config();
    let pre_cut_primal = (t.is_enabled(Component::RinsSubmip) && rinc.use_pre_cut_lp)
        .then(|| root_sol.primal.clone());
    let rins_cap = rinc.round_work_cap.max(
        root_lp_work
            .saturating_mul(6)
            .clamp(20_000_000, 120_000_000),
    );
    Ok(RootIterData {
        lp,
        lean_lp,
        lean_solver,
        root_sol,
        down_locks,
        up_locks,
        has_continuous,
        root_lp_work,
        root_lp_iters,
        central_primal,
        aux: RootIterAux {
            lp_solver,
            int_vars,
            symmetry,
            initial_incumbent: st.inc.verified_min_obj(),
            pre_cut_primal,
            rins: super::rins_two_round::RootRins::new(rins_cap),
        },
    })
}

fn apply_root_cuts_phase(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
    cut_cfg: Option<&CutConfig>,
) -> Option<Box<SearchOutput>> {
    let cuts_t0 = Timer::start();
    let Some(cut_cfg) = cut_cfg else {
        record_root_bound_after_cuts(env, st, &iter.lp, restart_idx, iter.root_sol.obj_value);
        st.metrics.cuts_s += cuts_t0.elapsed_s();
        return None;
    };

    let mut final_lp = None;
    let added =
        invoke_root_cuts_with_inter_heur(env, st, iter, restart_idx, cut_cfg, &mut final_lp);
    st.metrics.cuts_applied += added as u64;
    if added == 0 {
        record_root_bound_after_cuts(env, st, &iter.lp, restart_idx, iter.root_sol.obj_value);
        if iter.aux.lp_solver.shared_model().num_rows() != iter.lp.num_rows {
            iter.aux.lp_solver = DualSimplexSolver::new(&iter.lp, true);
        }
        st.metrics.cuts_s += cuts_t0.elapsed_s();
        return None;
    }

    let (cut_solver, after_cuts) = match final_lp {
        Some(r) => (
            r.solver
                .unwrap_or_else(|| DualSimplexSolver::new(&iter.lp, true)),
            r.solution,
        ),
        None => fallback_post_cut_lp_solve(env, st, iter),
    };

    match after_cuts.status {
        LpStatus::Infeasible => {
            st.metrics.cuts_s += cuts_t0.elapsed_s();
            return Some(finish_root_infeasible(st, restart_idx));
        }
        LpStatus::DualCutoff => {
            if st.inc.primal_bound().is_some_and(|pb| {
                after_cuts.safe_dual_bound.is_some_and(|db| {
                    pb.fathoms_min_dual_with_offset(
                        db.to_min(env.orig_problem.obj_sense).value(),
                        st.inc.min_obj_offset(),
                    )
                })
            }) {
                st.metrics.cuts_s += cuts_t0.elapsed_s();
                return Some(finish_root_dual_cutoff(st, &iter.lp, &after_cuts));
            }
            let (fb_solver, fb_sol) = fallback_post_cut_lp_solve(env, st, iter);
            iter.aux.lp_solver = fb_solver;
            if fb_sol.status == LpStatus::Optimal {
                record_root_bound_after_cuts(env, st, &iter.lp, restart_idx, fb_sol.obj_value);
                iter.root_sol = fb_sol;
                st.cut.dual_archive.try_record(
                    st.cut.model_generation,
                    &st.reduced,
                    &iter.lp,
                    &iter.root_sol,
                );
            }
            st.metrics.cuts_s += cuts_t0.elapsed_s();
            return None;
        }
        LpStatus::Optimal => {
            record_root_bound_after_cuts(env, st, &iter.lp, restart_idx, after_cuts.obj_value);
            iter.root_sol = after_cuts;
            st.cut.dual_archive.try_record(
                st.cut.model_generation,
                &st.reduced,
                &iter.lp,
                &iter.root_sol,
            );
            if let Some(early) = try_finish_integral_root(
                env,
                st,
                &iter.lp,
                &mut iter.root_sol,
                &iter.aux.int_vars,
                (restart_idx, cuts_t0.elapsed_s()),
            ) {
                return Some(early);
            }
        }
        LpStatus::Unbounded
        | LpStatus::IterationLimit
        | LpStatus::TimeLimit
        | LpStatus::NumericalError => {}
    }

    iter.aux.lp_solver = cut_solver;
    st.metrics.cuts_s += cuts_t0.elapsed_s();
    None
}

fn tighten_root_dual(st: &mut RootState<'_, '_>, restart_idx: u32, dual: f64) {
    let valid_dual = match (restart_idx > 0, st.inc.min_obj()) {
        (true, Some(bm)) => dual.min(bm),
        _ => dual,
    };
    st.dual.min_dual = st.dual.min_dual.max(valid_dual);
}

fn finish_root_pruned(
    st: &mut RootState<'_, '_>,
    restart_idx: u32,
    extra_cuts_s: f64,
    by_bound: bool,
) -> Option<Box<SearchOutput>> {
    if by_bound && st.inc.min_obj().is_none() {
        return None;
    }
    st.metrics.cuts_s += extra_cuts_s;
    st.metrics.telemetry.search.pruned_tree_weight = 1.0;
    if by_bound {
        st.metrics
            .telemetry
            .search
            .record_bound_prune(crate::stats::BoundPruneSite::LpOpt, 1);
    } else {
        st.metrics.telemetry.search.nodes_pruned_infeasible += 1;
    }
    let (status, db, s) = if (by_bound || restart_idx > 0) && st.inc.has_verified_solution() {
        let (pb, s) = st.inc.take_verified();
        (SolveStatus::Optimal, pb, s)
    } else {
        (SolveStatus::Infeasible, None, None)
    };
    Some(Box::new(st.metrics.clone().finish(
        status,
        db,
        s,
        1,
        st.trace.events(),
    )))
}

fn accept_root_leaf(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    vals: Vec<f64>,
    src: &str,
) -> bool {
    st.inc.try_accept(
        env.orig_problem,
        vals,
        crate::index::NodeId(0),
        src,
        env.budget,
        st.trace,
    )
}

fn try_finish_integral_root(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lp: &LpProblem,
    sol: &mut LpSolution,
    int_vars: &[usize],
    restart_meta: (u32, f64),
) -> Option<Box<SearchOutput>> {
    let (restart_idx, extra_cuts_s) = restart_meta;
    if !crate::search::types::is_integer_feasible(&sol.primal, int_vars) {
        return None;
    }
    let root_min_dual = crate::search::types::node_safe_dual(
        sol,
        f64::NEG_INFINITY,
        env.orig_problem.obj_sense,
        env.obj_is_integral,
    );
    let leaf_ctx = LeafVerifyCtx {
        orig_problem: env.orig_problem,
        reduced: &st.reduced,
        map: &st.map,
        lp,
        int_vars,
        obj_is_integral: env.obj_is_integral,
        budget: env.budget,
        seed: env.config.seed,
    };
    let bounds = LeafBounds {
        lb: &lp.col_lb,
        ub: &lp.col_ub,
        safe_min_dual: root_min_dual,
        primal_bound: st.inc.primal_bound(),
        min_obj_offset: st.inc.min_obj_offset(),
    };
    let orig_vals = match resolve_integral_leaf(
        &leaf_ctx,
        bounds,
        sol,
        &mut st.metrics.lp_iters,
        &mut st.metrics.telemetry.lp,
    ) {
        IntegralLeafOutcome::Verified(vals) => vals,
        IntegralLeafOutcome::Infeasible => {
            return finish_root_pruned(st, restart_idx, extra_cuts_s, false);
        }
        IntegralLeafOutcome::PrunedByBound(db) => {
            tighten_root_dual(st, restart_idx, db);
            return finish_root_pruned(st, restart_idx, extra_cuts_s, true);
        }
        IntegralLeafOutcome::Fractional {
            lp_sol: tight_sol,
            incumbent,
        } => {
            if let Some(vals) = incumbent {
                accept_root_leaf(env, st, vals, "root:leaf_repair");
            }
            let tight_dual = crate::search::types::node_safe_dual(
                &tight_sol,
                root_min_dual,
                env.orig_problem.obj_sense,
                env.obj_is_integral,
            );
            tighten_root_dual(st, restart_idx, tight_dual);
            *sol = *tight_sol;
            return None;
        }
        IntegralLeafOutcome::Unresolved {
            incumbent,
            safe_min_dual,
        } => {
            if let Some(vals) = incumbent {
                accept_root_leaf(env, st, vals, "root:leaf_repair");
            }
            tighten_root_dual(st, restart_idx, safe_min_dual);
            return None;
        }
    };
    let accepted = accept_root_leaf(env, st, orig_vals, "root:lp_integral");
    if !(accepted || (restart_idx > 0 && st.inc.has_verified_solution())) {
        if st.inc.min_obj().is_some() && !st.inc.has_verified_solution() {
            return finish_root_pruned(st, restart_idx, extra_cuts_s, true);
        }
        return None;
    }
    let (pb, sol_vec) = st.inc.take_verified();
    let obj = pb.unwrap_or(sol.obj_value);
    st.metrics.cuts_s += extra_cuts_s;
    st.metrics.telemetry.search.nodes_integral += 1;
    st.metrics.telemetry.search.pruned_tree_weight = 1.0;
    if restart_idx == 0 {
        st.trace.push(TraceEvent::RootBound {
            dual_bound: obj,
            elapsed_s: env.budget.elapsed_secs(),
            work_units: crate::work::current(),
        });
        st.trace
            .seed_dual_bound(to_min_obj(env.orig_problem.obj_sense, obj));
    }
    Some(Box::new(st.metrics.clone().finish(
        SolveStatus::Optimal,
        Some(obj),
        sol_vec,
        1,
        st.trace.events(),
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::{ColIdx, NodeId};
    use crate::lp::{LpConfig, LpMethod, solve_lp};
    use crate::problem::{ConstraintRow, ObjSense, RowSense, Variable};
    use crate::toggles::SolverToggles;
    use crate::types::ExactLpDual;

    #[test]
    fn try_finish_integral_root_does_not_declare_optimal_without_safe_dual_bound() {
        let prob = MipProblem::new(
            "uncertified_root_leaf".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 1.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: 1.0,
                },
            ],
            vec![ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Ge,
                lhs: 5.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1e7, 1.0],
            }],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let mut sol = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!(crate::search::types::is_integer_feasible(&sol.primal, &[0]));
        sol.safe_dual_bound = None;
        sol.obj_value = 5.0;

        let cfg = SearchConfig {
            time_limit_s: 5.0,
            seed: 42,
            threads: 1,
            verbosity: crate::search::SearchVerbosity::Quiet,
            enable_strong_branching: false,
            enable_heuristics: false,
            max_nodes: None,
            role: crate::search::SearchRole::SubMip,
            toggles: SolverToggles::default(),
            lp_method: LpMethod::DualSimplex,
            initial_primal_cutoff: None,
        };
        let env = RootEnv {
            orig_problem: &prob,
            config: &cfg,
            debug_sol: None,
            budget: Budget::unbounded(),
            obj_is_integral: false,
            obj_lattice: None,
        };
        let mut trace_log = crate::trace_log::TraceLog::default();
        let mut st = RootState {
            reduced: prob.clone(),
            map: identity_map(2),
            init_conflicts: Vec::new(),
            inc: crate::search::telemetry::IncumbentTracker::default(),
            metrics: SearchMetrics::start(),
            trace: &mut trace_log,
            dual: RootDualState {
                min_dual: f64::NEG_INFINITY,
                obj_lattice: None,
                certified_min_dual: None,
            },
            debug_sol: None,
            cut: RootCutDualState::new(false, None),
        };

        let out = try_finish_integral_root(&env, &mut st, &lp, &mut sol, &[0], (0, 0.0));
        assert!(
            out.is_none(),
            "must not declare Optimal when sol.safe_dual_bound is None and unscaled repair leaves gap open"
        );
    }

    fn identity_map(n: usize) -> PresolveMap {
        PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: vec![None; n],
            postsolve_ops: Vec::new(),
        }
    }

    fn base_config(toggles: SolverToggles, cutoff: Option<f64>) -> SearchConfig {
        SearchConfig {
            time_limit_s: 5.0,
            seed: 42,
            threads: 1,
            verbosity: crate::search::SearchVerbosity::Quiet,
            enable_strong_branching: false,
            enable_heuristics: false,
            max_nodes: None,
            role: crate::search::SearchRole::SubMip,
            toggles,
            lp_method: LpMethod::DualSimplex,
            initial_primal_cutoff: cutoff,
        }
    }

    fn lattice_problem(sense: ObjSense, step: f64, offset: f64) -> MipProblem {
        MipProblem::new(
            "root_lattice_unit".to_string(),
            "obj".to_string(),
            sense,
            offset,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: step,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 2.0 * step,
                },
            ],
            Vec::new(),
        )
    }

    #[test]
    fn missing_safe_dual_never_certifies_root_optimality() {
        let prob = lattice_problem(ObjSense::Minimize, 5.0, 0.25);
        let cfg = base_config(SolverToggles::default(), None);
        let env = RootEnv {
            orig_problem: &prob,
            config: &cfg,
            debug_sol: None,
            budget: Budget::unbounded(),
            obj_is_integral: false,
            obj_lattice: None,
        };
        let map = identity_map(2);
        let sp = SearchProblem {
            orig: &prob,
            reduced: &prob,
            map: &map,
            initial_conflicts: &[],
            block_proj_cert: None,
        };
        let mut trace = TraceLog::default();
        let mut st = init_root_state(&env, sp, &mut trace);
        assert_eq!(
            st.dual.obj_lattice,
            Some(ObjLattice {
                step: 5.0,
                offset: 0.25,
            })
        );
        assert!(st.inc.try_accept(
            &prob,
            vec![1.0, 0.0],
            NodeId(0),
            "test:inc",
            env.budget,
            st.trace,
        ));

        st.record_certified_root_dual(&env, None, false);
        assert_eq!(st.dual.certified_min_dual, None);
        assert!(!st.is_certified_root_optimal());
        assert!(!st.root_bound_fathoms());

        st.record_certified_root_dual(&env, Some(ExactLpDual(1.1)), false);
        assert_eq!(st.dual.certified_min_dual, Some(5.25));
        assert!(st.is_certified_root_optimal());
        assert!(st.root_bound_fathoms());
    }

    #[test]
    fn lattice_toggle_disabled_leaves_reduced_lattice_none_and_skips_rounding() {
        let prob = lattice_problem(ObjSense::Minimize, 5.0, 0.25);
        let mut toggles = SolverToggles::default();
        toggles.disable(Component::Lattice);
        let cfg = base_config(toggles, None);
        let env = RootEnv {
            orig_problem: &prob,
            config: &cfg,
            debug_sol: None,
            budget: Budget::unbounded(),
            obj_is_integral: false,
            obj_lattice: None,
        };
        let map = identity_map(2);
        let sp = SearchProblem {
            orig: &prob,
            reduced: &prob,
            map: &map,
            initial_conflicts: &[],
            block_proj_cert: None,
        };
        let mut trace = TraceLog::default();
        let mut st = init_root_state(&env, sp, &mut trace);
        assert_eq!(st.dual.obj_lattice, None);
        assert!(st.inc.try_accept(
            &prob,
            vec![1.0, 0.0],
            NodeId(0),
            "test:inc",
            env.budget,
            st.trace,
        ));

        st.record_certified_root_dual(&env, Some(ExactLpDual(1.1)), false);
        assert_eq!(st.dual.certified_min_dual, Some(1.1));
        assert!(!st.is_certified_root_optimal());
        assert!(!st.root_bound_fathoms());

        st.refresh_reduced_obj_lattice(&env);
        assert_eq!(st.dual.obj_lattice, None);

        let cfg_on = base_config(SolverToggles::default(), None);
        let env_on = RootEnv {
            config: &cfg_on,
            ..env
        };
        st.refresh_reduced_obj_lattice(&env_on);
        assert_eq!(
            st.dual.obj_lattice,
            Some(ObjLattice {
                step: 5.0,
                offset: 0.25,
            })
        );
    }

    #[test]
    fn cutoff_only_state_never_certifies_optimal_and_does_not_apply_rel_gap_tol() {
        for (sense, opt, cutoff, raw_dual, rounded_min) in [
            (
                ObjSense::Minimize,
                1_000_000.0_f64,
                1_000_000.5_f64,
                999_999.4_f64,
                1_000_000.0_f64,
            ),
            (
                ObjSense::Maximize,
                1_000_000.0_f64,
                999_999.5_f64,
                1_000_000.6_f64,
                -1_000_000.0_f64,
            ),
        ] {
            let prob = lattice_problem(sense, 1.0, opt);
            let cfg = base_config(SolverToggles::default(), Some(cutoff));
            let env = RootEnv {
                orig_problem: &prob,
                config: &cfg,
                debug_sol: None,
                budget: Budget::unbounded(),
                obj_is_integral: true,
                obj_lattice: detect_exact_obj_lattice(&prob),
            };
            let map = identity_map(2);
            let sp = SearchProblem {
                orig: &prob,
                reduced: &prob,
                map: &map,
                initial_conflicts: &[],
                block_proj_cert: None,
            };
            let mut trace = TraceLog::default();
            let mut st = init_root_state(&env, sp, &mut trace);
            st.dual.min_dual = rounded_min;
            st.record_certified_root_dual(&env, Some(ExactLpDual(raw_dual)), false);

            assert!(crate::search::types::gap_closed(
                to_min_obj(sense, cutoff),
                rounded_min
            ));
            assert_eq!(st.inc.verified_min_obj(), None);
            assert!(!st.is_certified_root_optimal());
            assert!(
                !st.root_bound_fathoms(),
                "sense={sense:?}: cutoff slightly better/worse within rel tol must not falsely fathom"
            );

            st.dual.min_dual = to_min_obj(sense, cutoff);
            assert!(st.root_bound_fathoms());
            assert!(!st.is_certified_root_optimal());
            assert_eq!(
                st.inc.fathomed_status(),
                crate::stats::SolveStatus::Infeasible
            );
        }
    }

    #[test]
    fn continuous_or_near_integral_reduced_obj_never_rounds_and_cutoff_clamping_holds() {
        let cont_prob = MipProblem::new(
            "cont_obj".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 1.0,
                },
                Variable {
                    name: "y0".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: 0.5,
                },
            ],
            Vec::new(),
        );
        let near_int_prob = MipProblem::new(
            "near_int_large".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Integer,
                    lb: 0.0,
                    ub: 1e9,
                    obj: 1.000_000_000_5,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 1.0,
                },
            ],
            Vec::new(),
        );
        let cfg = base_config(SolverToggles::default(), None);
        let map = identity_map(2);
        for prob in [&cont_prob, &near_int_prob] {
            let env = RootEnv {
                orig_problem: prob,
                config: &cfg,
                debug_sol: None,
                budget: Budget::unbounded(),
                obj_is_integral: false,
                obj_lattice: None,
            };
            let sp = SearchProblem {
                orig: prob,
                reduced: prob,
                map: &map,
                initial_conflicts: &[],
                block_proj_cert: None,
            };
            let mut trace = TraceLog::default();
            let mut st = init_root_state(&env, sp, &mut trace);
            assert_eq!(st.dual.obj_lattice, None);
            assert!(st.inc.try_accept(
                prob,
                vec![1.0, 1.0],
                NodeId(0),
                "test:inc",
                env.budget,
                st.trace,
            ));
            st.record_certified_root_dual(&env, Some(ExactLpDual(1.2)), false);
            assert_eq!(st.dual.certified_min_dual, Some(1.2));
            assert!(!st.is_certified_root_optimal());

            let inc_min = st.inc.min_obj().unwrap_or(0.0);
            st.record_certified_root_dual(&env, Some(ExactLpDual(inc_min + 5.0)), true);
            assert_eq!(st.dual.certified_min_dual, Some(inc_min));
        }
    }

    #[test]
    fn certified_root_optimal_rejects_one_step_gap_under_large_offset() {
        for sense in [ObjSense::Minimize, ObjSense::Maximize] {
            for (step, offset) in [(1.0_f64, 1_000_000.0_f64), (5.0_f64, 10_000_000.0_f64)] {
                let prob = lattice_problem(sense, step, offset);
                let cfg = base_config(SolverToggles::default(), None);
                let env = RootEnv {
                    orig_problem: &prob,
                    config: &cfg,
                    debug_sol: None,
                    budget: Budget::unbounded(),
                    obj_is_integral: true,
                    obj_lattice: detect_exact_obj_lattice(&prob),
                };
                let map = identity_map(2);
                let sp = SearchProblem {
                    orig: &prob,
                    reduced: &prob,
                    map: &map,
                    initial_conflicts: &[],
                    block_proj_cert: None,
                };
                let mut trace = TraceLog::default();
                let mut st = init_root_state(&env, sp, &mut trace);
                let (worse_sol, opt_sol, opt_orig_dual) = match sense {
                    ObjSense::Minimize => (vec![0.0, 1.0], vec![1.0, 0.0], offset + step),
                    ObjSense::Maximize => (vec![1.0, 0.0], vec![0.0, 1.0], offset + 2.0 * step),
                };
                assert!(st.inc.try_accept(
                    &prob,
                    worse_sol,
                    NodeId(0),
                    "test:worse",
                    env.budget,
                    st.trace,
                ));
                st.record_certified_root_dual(&env, Some(ExactLpDual(opt_orig_dual)), false);
                st.dual.min_dual = to_min_obj(sense, opt_orig_dual);
                assert!(
                    !st.is_certified_root_optimal(),
                    "sense={sense:?} step={step}: 1-step gap under large offset must NOT certify optimal"
                );
                assert!(
                    !st.root_bound_fathoms(),
                    "sense={sense:?} step={step}: offset-aware fathoming must NOT close 1-step gap"
                );

                assert!(st.inc.try_accept(
                    &prob,
                    opt_sol,
                    NodeId(0),
                    "test:opt",
                    env.budget,
                    st.trace,
                ));
                assert!(
                    st.is_certified_root_optimal(),
                    "sense={sense:?} step={step}: exact match at lattice point MUST certify optimal"
                );
                assert!(st.root_bound_fathoms());
            }
        }
    }
}
