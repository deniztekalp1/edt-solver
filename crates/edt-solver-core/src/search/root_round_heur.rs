use crate::budget::Timer;
use crate::cuts::{RoundHeurFeedback, RoundHeurRequest};
use crate::index::NodeId;
use crate::lp::{Basis, DualSimplexSolver, LpProblem};
use crate::presolve::PresolveMap;
use crate::problem::MipProblem;
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::search::diving::{DIVE_MODE_COEFF_LOCK, try_diving_heuristic, try_rins_dive};
use crate::search::heuristics::{HeurCtx, try_rounding_heuristic};
use crate::search::root::{RootEnv, RootIterData, RootState};
use crate::search::types::{CutHook, CutHookArgs, IncumbentTracker};
use crate::stats::{HeurCallRecord, HeurOutcome, HeurPhase};
use crate::toggles::Component;

const INTER_ROUND_WORK_FLOOR: u64 = 60_000;
const INTER_ROUND_WORK_CEIL: u64 = 2_000_000;
const INTER_ROUND_WORK_DIVISOR: u64 = 6;
const INTER_ROUND_DIVE_STEPS: usize = 120;

#[must_use]
pub(super) const fn inter_round_work_cap(cut_work_so_far: u64) -> u64 {
    let scaled = cut_work_so_far / INTER_ROUND_WORK_DIVISOR;
    if scaled < INTER_ROUND_WORK_FLOOR {
        INTER_ROUND_WORK_FLOOR
    } else if scaled > INTER_ROUND_WORK_CEIL {
        INTER_ROUND_WORK_CEIL
    } else {
        scaled
    }
}

#[must_use]
pub(super) const fn should_run_inter_round(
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

    pub(super) fn run_round(&mut self, req: &mut RoundHeurRequest<'_, '_>) -> RoundHeurFeedback {
        if !self.params.env.config.enable_heuristics
            || !self
                .params
                .env
                .config
                .toggles
                .is_enabled(Component::InterRoundHeur)
        {
            return RoundHeurFeedback {
                primal_bound: self.params.inc.primal_bound(),
                gap_closed: false,
            };
        }
        if self.params.inc.bound_fathoms(req.cur_min_dual) {
            return RoundHeurFeedback {
                primal_bound: self.params.inc.primal_bound(),
                gap_closed: true,
            };
        }
        if self.params.env.budget.is_time_exceeded()
            || self.params.env.budget.lp_iters_exceeded(*req.lp_iters)
            || !should_run_inter_round(req.round, self.heur_work_spent, req.cut_work_so_far)
        {
            return RoundHeurFeedback {
                primal_bound: self.params.inc.primal_bound(),
                gap_closed: false,
            };
        }

        let total_cap = inter_round_work_cap(req.cut_work_so_far);
        let rem_work = total_cap.saturating_sub(self.heur_work_spent);
        let round_cap = (rem_work / 2).max(20_000).min(rem_work);
        let w0 = crate::work::current();
        let seed_base =
            self.params.env.config.seed.wrapping_add(
                u64::from(self.params.restart_idx) * 97 + (req.round as u64) * 31 + 503,
            );

        let has_cont = self.params.has_continuous;
        let round_work = (round_cap / 2).max(10_000).min(round_cap);
        self.run_one(
            req,
            RoundHeurRun {
                comp: Component::Rounding,
                source: "root_cut_round:rounding",
                seed: seed_base,
                work_cap: round_work,
            },
            |ctx, solver, iters| try_rounding_heuristic(ctx, solver, has_cont, false, iters),
        );

        let spent_now = crate::work::current().saturating_sub(w0);
        let gap_now = self.params.inc.bound_fathoms(req.cur_min_dual);
        if !gap_now
            && spent_now < round_cap
            && !self.params.env.budget.is_time_exceeded()
            && !self.params.env.budget.lp_iters_exceeded(*req.lp_iters)
        {
            self.run_dive_or_rins(req, seed_base, round_cap.saturating_sub(spent_now));
        }

        self.heur_work_spent = self
            .heur_work_spent
            .saturating_add(crate::work::current().saturating_sub(w0));

        let closed = self.params.inc.bound_fathoms(req.cur_min_dual);
        RoundHeurFeedback {
            primal_bound: self.params.inc.primal_bound(),
            gap_closed: closed,
        }
    }

    fn run_dive_or_rins(
        &mut self,
        req: &mut RoundHeurRequest<'_, '_>,
        seed_base: u64,
        dive_work: u64,
    ) {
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
                        DIVE_MODE_COEFF_LOCK,
                        INTER_ROUND_DIVE_STEPS,
                        iters,
                    )
                },
            );
        }
    }

    fn run_one<F>(&mut self, req: &mut RoundHeurRequest<'_, '_>, run: RoundHeurRun<'_>, f: F)
    where
        F: FnOnce(&HeurCtx<'_>, &mut DualSimplexSolver, &mut u64) -> Option<(f64, Vec<f64>)>,
    {
        if !self.params.env.config.toggles.is_enabled(run.comp)
            || self.params.env.budget.lp_iters_exceeded(*req.lp_iters)
        {
            return;
        }
        let t0 = Timer::start();
        let work_before = crate::work::current();
        let lp_before = *req.lp_iters;
        let mark = ProfileMark::start();
        let primal_before = self.params.inc.orig_obj();
        let best_min_snap = self.params.inc.min_obj();
        let dual_bound = req
            .cur_min_dual
            .is_finite()
            .then(|| self.params.lean_lp.to_orig_obj(req.cur_min_dual));
        let rem_lp_iters = self
            .params
            .env
            .budget
            .global_remaining_lp_iters(*req.lp_iters);
        let budget = self
            .params
            .env
            .budget
            .sub_budget_with_work(f64::INFINITY, run.work_cap);
        let ctx = HeurCtx {
            orig_problem: self.params.env.orig_problem,
            reduced: self.params.reduced,
            map: self.params.map,
            lp: self.params.lean_lp,
            cur_lb: &self.params.lean_lp.col_lb,
            cur_ub: &self.params.lean_lp.col_ub,
            lp_primal: req.primal,
            basis: &self.params.lean_basis,
            down_locks: self.params.down_locks,
            up_locks: self.params.up_locks,
            budget,
            seed: run.seed,
            best_min_obj: best_min_snap,
            max_repair_iters: rem_lp_iters.min(400),
        };
        let res = f(&ctx, self.params.lean_solver, req.lp_iters);
        let dt = t0.elapsed_s();
        let work_used = crate::work::current().saturating_sub(work_before);
        let lp_iters_used = (*req.lp_iters).saturating_sub(lp_before);
        *self.params.heuristics_s += dt;
        req.telemetry
            .lp
            .merge(&self.params.lean_solver.take_telemetry());
        req.profiler.record(ProfileComponent::Heuristics, mark);
        let found = res.is_some();
        let improved = if let Some((_, sol)) = res {
            self.params.inc.try_accept_opt_trace(
                self.params.env.orig_problem,
                sol,
                NodeId(0),
                run.source,
                self.params.env.budget,
                req.trace.as_deref_mut(),
            )
        } else {
            false
        };
        let outcome = if improved {
            HeurOutcome::Improved
        } else if found {
            HeurOutcome::FeasibleNoImprove
        } else {
            HeurOutcome::NoSolution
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
                self.params.inc.orig_obj()
            } else {
                primal_before
            },
            dual_bound,
            pruned_tree_weight: 0.0,
        };
        req.telemetry.record_heur_call(rec, found, dt);
    }
}

pub(super) fn invoke_root_cuts_with_inter_heur(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
    hook: &mut CutHook<'_>,
    final_lp: &mut Option<crate::lp::ReusableLp>,
) -> usize {
    let cur_primal_bound = st.inc.primal_bound();
    let min_obj_offset = st.inc.min_obj_offset();
    let primal_orig = st.inc.orig_obj();
    let use_cutoff_scope = restart_idx > 0 || st.root_rc_fixed_any;
    let cut_debug_sol = st.debug_sol.as_ref().filter(|dbg| {
        !use_cutoff_scope
            || st
                .inc
                .debug_sol_is_strictly_better(dbg.min_obj(env.orig_problem))
    });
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
    let mut round_heur_cb = |req: &mut crate::cuts::RoundHeurRequest<'_, '_>| {
        inter_heur
            .as_mut()
            .map_or_else(Default::default, |v| v.run_round(req))
    };
    let round_heur: Option<crate::cuts::RoundHeurHook<'_>> =
        use_inter_heur.then_some(&mut round_heur_cb);
    hook(&mut CutHookArgs {
        reduced: &st.reduced,
        map: &st.map,
        lp: &mut iter.lp,
        basis: &mut iter.root_sol.basis,
        primal: &iter.root_sol.primal,
        debug_sol: cut_debug_sol,
        lp_iters: &mut st.metrics.lp_iters,
        telemetry: &mut st.metrics.telemetry,
        profiler: &mut st.metrics.profiler,
        best_root_cut_obj: &mut st.best_root_cut_obj,
        trace: st.trace,
        primal_orig,
        is_secondary_pass: restart_idx > 0,
        cut_budget_frac: match restart_idx {
            0 => None,
            1 => Some(0.75),
            _ => Some(0.50),
        },
        shadow: st.shadow.as_mut(),
        final_lp,
        cut_cache: &mut st.cut_cache,
        dual_archive: &mut st.dual_archive,
        model_generation: st.model_generation,
        cur_primal_bound,
        min_obj_offset,
        use_cutoff_scope,
        root_lp_work: iter.root_lp_work,
        round_heur,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
