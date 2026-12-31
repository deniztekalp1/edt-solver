use crate::lp::{LpSolution, LpStatus};
use crate::profiler::{ComponentProfiler, ProfileComponent, ProfileMark};
use crate::reformulate::ObjLattice;
use crate::search::conflict::{
    ConflictModel, FarkasLearnResult, MAX_CONFLICT_CLAUSE_LEN, learn_farkas_conflict,
};
use crate::search::conflict_dual::{
    ActivityView, DualProofExtractCtx, DualProofLpData, ExtractedCutoffDualProof,
    dual_proof_max_clause_len, dual_proof_max_gen_len, dual_proof_work_allowed,
    extract_dual_proof_clause,
};
use crate::search::conflict_trail::{BoundDisjLit, FbbtTrail};
use crate::search::conflict_uip::{
    UipLearnResult, commit_learned_disjunction, resolve_to_1uip, simplify_bound_disj,
};
use crate::search::leaf::paranoia_assert_node_not_pruned;
use crate::search::obj_prop::ObjCutoff;
use crate::search::parallel_pool::{RoundSnapshot, StaticTreeData};
use crate::search::{TreeEnv, TreeState};
use crate::stats::BoundPruneSite;
use crate::types::PrimalBound;

pub(super) fn dual_proof_cutoff_rhs(
    pb: PrimalBound,
    obj_lattice: Option<ObjLattice>,
    obj_is_integral: bool,
) -> Option<f64> {
    let rhs = match pb {
        PrimalBound::Verified(inc_min) => {
            if let Some(obj_cut) = ObjCutoff::from_incumbent(inc_min, obj_lattice, obj_is_integral)
                && obj_cut.cutoff_rhs < inc_min - 1e-4
            {
                obj_cut.cutoff_rhs
            } else {
                inc_min - 5e-7
            }
        }
        PrimalBound::CutoffOnly(c) => {
            if !c.is_finite() {
                return None;
            }
            c + 1e-6 * (1.0 + c.abs())
        }
    };
    rhs.is_finite().then_some(rhs)
}

pub(super) fn maybe_refine_with_1uip(
    ctx: &DualProofExtractCtx<'_>,
    root_bounds: (&[f64], &[f64]),
    node_bounds: (&[f64], &[f64]),
    trail: Option<&mut FbbtTrail>,
    init_clause: Vec<BoundDisjLit>,
    allow_uip: bool,
) -> (Vec<BoundDisjLit>, u16, Vec<u32>, bool) {
    let init_len = init_clause.len();
    if init_len >= 2
        && allow_uip
        && let Some(tr) = trail
    {
        tr.materialize_levels(ctx.lp, ctx.store);
        let dummy_map = crate::presolve::PresolveMap {
            orig_num_vars: 0,
            reduced_to_orig: Vec::new(),
            fixed_values: Vec::new(),
            postsolve_ops: Vec::new(),
        };
        let model = ConflictModel {
            reduced: ctx.reduced,
            map: &dummy_map,
            lp: ctx.lp,
            debug_sol: None,
        };
        if let Some((uip_cl, uip_lbd, uip_bumped)) = resolve_to_1uip(
            &model,
            ctx.store,
            root_bounds,
            node_bounds,
            tr,
            init_clause.clone(),
        ) {
            let uip_fits = uip_cl.len() <= MAX_CONFLICT_CLAUSE_LEN;
            let init_fits = init_len <= MAX_CONFLICT_CLAUSE_LEN;
            if uip_cl.len() < init_len || (uip_fits && !init_fits) || uip_cl.len() == init_len {
                let shrunk = uip_cl.len() < init_len;
                return (uip_cl, uip_lbd, uip_bumped, shrunk);
            }
        }
    }
    let bumped = init_clause.iter().map(|l| l.col).collect();
    let lbd = init_len.min(u16::MAX as usize) as u16;
    (init_clause, lbd, bumped, false)
}

pub(super) struct WorkerCutoffFarkas {
    pub(super) ray: Vec<(usize, f64)>,
    pub(super) node_lb: Vec<f64>,
    pub(super) node_ub: Vec<f64>,
}

pub(super) fn build_worker_cutoff_farkas(
    snap: &RoundSnapshot,
    cut_free_fallback: bool,
    farkas_ray: Option<Vec<(usize, f64)>>,
    node_bounds: (&[f64], &[f64]),
) -> Option<WorkerCutoffFarkas> {
    if cut_free_fallback || !snap.dual_proof_work_allowed() {
        return None;
    }
    farkas_ray.map(|ray| WorkerCutoffFarkas {
        ray,
        node_lb: node_bounds.0.to_vec(),
        node_ub: node_bounds.1.to_vec(),
    })
}

pub(super) fn eval_worker_bound_prune_and_dual_proof(
    tree: (&StaticTreeData, &RoundSnapshot),
    lp_sol: &LpSolution,
    node_safe_min_dual: f64,
    node_bounds: (&[f64], &[f64]),
    trail: &mut FbbtTrail,
    flags: (bool, bool),
    profiler: &mut ComponentProfiler,
) -> (Option<BoundPruneSite>, Option<ExtractedCutoffDualProof>) {
    let (st, snap) = tree;
    let (cutoff_tightened, cut_free_fallback) = flags;
    let site = if lp_sol.status == LpStatus::DualCutoff {
        Some(BoundPruneSite::LpCutoff)
    } else if snap
        .primal_bound
        .is_some_and(|pb| pb.fathoms_min_dual_with_offset(node_safe_min_dual, snap.min_obj_offset))
    {
        Some(BoundPruneSite::LpOpt)
    } else {
        None
    };
    if site.is_none() || cut_free_fallback {
        return (site, None);
    }
    let Some(max_clause_len) = snap.dual_proof_max_len else {
        return (site, None);
    };
    let Some(pb) = snap.primal_bound else {
        return (site, None);
    };
    let Some(cutoff_rhs) = dual_proof_cutoff_rhs(pb, st.obj_lattice, st.obj_is_integral) else {
        return (site, None);
    };
    let Some(exact_dual) = lp_sol.safe_dual_bound else {
        return (site, None);
    };
    let z_node = exact_dual.to_min(st.orig_sense).value();
    if !z_node.is_finite() || z_node <= cutoff_rhs {
        return (site, None);
    }
    let dp_mark = ProfileMark::start();
    let ctx = DualProofExtractCtx {
        reduced: &st.reduced,
        lp: &snap.lp_epoch.lp,
        scaled_model: &snap.lp_epoch.model,
        store: &snap.conflicts,
        activity: ActivityView {
            max_activity: snap.max_activity,
            activity: &snap.activity,
        },
    };
    let lp_data = DualProofLpData {
        row_duals: &lp_sol.row_duals,
        reduced_costs: &lp_sol.reduced_costs,
        z_node,
        cutoff_rhs,
        allow_uip: !cutoff_tightened,
        max_clause_len,
    };
    let dp = extract_dual_proof_clause(
        &ctx,
        &lp_data,
        (&snap.root_lb, &snap.root_ub),
        node_bounds,
        Some(trail),
    );
    profiler.record(ProfileComponent::ConflictAnalysis, dp_mark);
    (site, Some(dp))
}

impl TreeState<'_, '_> {
    pub(super) fn finish_global_fathom(&mut self) {
        self.pruned_tree_weight = 1.0;
        self.clear_all_open_nodes();
        self.unresolved_nodes.clear();
    }

    #[inline]
    pub(super) fn dual_proof_work_allowed(&self) -> bool {
        dual_proof_work_allowed(
            self.metrics
                .profiler
                .work_units(ProfileComponent::ConflictAnalysis),
            crate::work::current(),
        )
    }

    #[inline]
    pub(super) fn worker_dual_proof_max_len(&self) -> Option<usize> {
        self.dual_proof_work_allowed()
            .then(|| dual_proof_max_clause_len(&self.conflicts))
    }

    pub(super) fn handle_lp_infeasible_after_cutoff(
        &mut self,
        env: &TreeEnv<'_>,
        ray: &[(usize, f64)],
        node_bounds: (&[f64], &[f64]),
    ) -> bool {
        if !self.dual_proof_work_allowed() {
            return false;
        }
        let mark = ProfileMark::start();
        self.metrics.telemetry.search.dual_proof_attempts += 1;
        let dual_proof_dbg = env.debug_sol.filter(|dbg| {
            self.inc
                .debug_sol_is_strictly_better(dbg.min_obj(env.orig_problem))
        });
        let model = ConflictModel {
            reduced: &self.reduced,
            map: &self.map,
            lp: &self.lp_epoch.lp,
            debug_sol: dual_proof_dbg,
        };
        let res = learn_farkas_conflict(
            &model,
            ray,
            (&mut self.root_lb, &mut self.root_ub),
            node_bounds,
            None,
            &mut self.conflict_ws,
            &mut self.conflicts,
        );
        self.metrics
            .profiler
            .record(ProfileComponent::ConflictAnalysis, mark);
        match res {
            FarkasLearnResult::NoClause => false,
            FarkasLearnResult::ClauseAdded => {
                self.mark_root_cutoff_tightened();
                self.metrics.telemetry.search.dual_proof_clauses += 1;
                false
            }
            FarkasLearnResult::UnitFixed => {
                self.mark_root_cutoff_tightened();
                self.metrics.telemetry.search.dual_proof_units += 1;
                self.global_unit_fixings += 1;
                self.refresh_obj_prop_baseline();
                if self.maybe_propagate_global_units() {
                    false
                } else {
                    paranoia_assert_node_not_pruned(
                        dual_proof_dbg.is_some(),
                        "cutoff_farkas_unit_global_fathomed",
                    );
                    self.metrics.telemetry.search.dual_proof_global_fathoms += 1;
                    true
                }
            }
            FarkasLearnResult::GlobalInfeasible => {
                paranoia_assert_node_not_pruned(
                    dual_proof_dbg.is_some(),
                    "cutoff_farkas_global_fathomed",
                );
                self.mark_root_cutoff_tightened();
                self.metrics.telemetry.search.dual_proof_global_fathoms += 1;
                true
            }
        }
    }

    pub(super) fn handle_lp_bound_fathomed(
        &mut self,
        env: &TreeEnv<'_>,
        lp_sol: &LpSolution,
        cutoff_tightened: bool,
    ) -> bool {
        if !self.dual_proof_work_allowed() {
            return false;
        }
        let Some(pb) = self.inc.primal_bound() else {
            return false;
        };
        let Some(cutoff_rhs) = dual_proof_cutoff_rhs(pb, env.obj_lattice, env.obj_is_integral)
        else {
            return false;
        };
        let Some(exact_dual) = lp_sol.safe_dual_bound else {
            return false;
        };
        let z_node = exact_dual.to_min(env.orig_problem.obj_sense).value();
        if !z_node.is_finite() || z_node <= cutoff_rhs {
            return false;
        }

        let mark = ProfileMark::start();
        let (max_activity, activity) = self.conflicts.activity_view();
        let max_clause_len = dual_proof_max_clause_len(&self.conflicts);
        let ctx = DualProofExtractCtx {
            reduced: &self.reduced,
            lp: &self.lp_epoch.lp,
            scaled_model: &self.lp_epoch.model,
            store: self.conflicts.store(),
            activity: ActivityView {
                max_activity,
                activity,
            },
        };
        let lp_data = DualProofLpData {
            row_duals: &lp_sol.row_duals,
            reduced_costs: &lp_sol.reduced_costs,
            z_node,
            cutoff_rhs,
            allow_uip: !cutoff_tightened,
            max_clause_len,
        };
        let extracted = extract_dual_proof_clause(
            &ctx,
            &lp_data,
            (&self.root_lb, &self.root_ub),
            (&self.node_lb, &self.node_ub),
            Some(&mut self.fbbt.trail),
        );
        let global_fathomed = self.commit_extracted_dual_proof(env, extracted);
        self.metrics
            .profiler
            .record(ProfileComponent::ConflictAnalysis, mark);
        global_fathomed
    }

    pub(super) fn commit_extracted_dual_proof(
        &mut self,
        env: &TreeEnv<'_>,
        extracted: ExtractedCutoffDualProof,
    ) -> bool {
        self.metrics.telemetry.search.dual_proof_attempts += 1;
        if extracted.cert_failed {
            self.metrics.telemetry.search.dual_proof_cert_failed += 1;
        }
        if extracted.uip_shrunk {
            self.metrics.telemetry.search.dual_proof_uip_shrunk += 1;
        }
        let Some(mut clause) = extracted.clause else {
            return false;
        };
        if !simplify_bound_disj(&self.reduced, &self.root_lb, &self.root_ub, &mut clause) {
            return false;
        }
        let final_len = clause.len();
        if final_len >= 2 {
            let all_bin = clause
                .iter()
                .all(|l| l.to_bin_nogood(&self.reduced).is_some());
            let cap = if all_bin {
                dual_proof_max_clause_len(&self.conflicts)
            } else {
                dual_proof_max_gen_len(&self.conflicts)
            };
            if final_len > cap {
                return false;
            }
        }
        let dual_proof_dbg = env.debug_sol.filter(|dbg| {
            self.inc
                .debug_sol_is_strictly_better(dbg.min_obj(env.orig_problem))
        });
        let model = ConflictModel {
            reduced: &self.reduced,
            map: &self.map,
            lp: &self.lp_epoch.lp,
            debug_sol: dual_proof_dbg,
        };
        let uip_res = commit_learned_disjunction(
            &model,
            (&mut self.root_lb, &mut self.root_ub),
            clause,
            extracted.lbd,
            &extracted.bumped,
            &mut self.conflicts,
            "dual_proof_conflict",
        );
        match uip_res {
            UipLearnResult::NoClause => false,
            UipLearnResult::ClauseAdded => {
                self.mark_root_cutoff_tightened();
                self.metrics.telemetry.search.dual_proof_clauses += 1;
                self.metrics.telemetry.search.dual_proof_total_len += final_len as u64;
                false
            }
            UipLearnResult::UnitFixed => {
                self.mark_root_cutoff_tightened();
                self.metrics.telemetry.search.dual_proof_units += 1;
                self.global_unit_fixings += 1;
                self.refresh_obj_prop_baseline();
                if self.maybe_propagate_global_units() {
                    false
                } else {
                    paranoia_assert_node_not_pruned(
                        dual_proof_dbg.is_some(),
                        "dual_proof_unit_global_fathomed",
                    );
                    self.metrics.telemetry.search.dual_proof_global_fathoms += 1;
                    true
                }
            }
            UipLearnResult::GlobalInfeasible => {
                paranoia_assert_node_not_pruned(
                    dual_proof_dbg.is_some(),
                    "dual_proof_global_fathomed",
                );
                self.mark_root_cutoff_tightened();
                self.metrics.telemetry.search.dual_proof_global_fathoms += 1;
                true
            }
        }
    }
}
