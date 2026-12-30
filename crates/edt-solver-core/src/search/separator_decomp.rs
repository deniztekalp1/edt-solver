//! Pre-LP small-separator coloring decomposition and root pipeline integration.

use crate::budget::{Budget, Timer};
use crate::index::NodeId;
use crate::lp::LpProblem;
use crate::problem::MipProblem;
use crate::reformulate::lattice::detect_exact_obj_lattice;
use crate::reformulate::rational::Rat128;
use crate::search::leaf::paranoia_assert_node_not_pruned;
use crate::search::root::{RootEnv, RootState};
use crate::search::root_lp::finish_root_infeasible;
use crate::search::separator_blocks::{Block, biconnected_components, glue_block_colorings};
use crate::search::separator_cert::{
    CertEdge, CertVertex, NonKColorableCert, VerifiedColorBound, verify_non_k_colorable_certificate,
};
use crate::search::separator_color::{
    KColorResult, ObstructionSubgraph, check_k_colorable, dsatur_greedy, shrink_obstruction,
};
use crate::search::separator_detect::{ColoringModel, extract_coloring_model, passes_cheap_screen};
use crate::search::types::{ObjLattice, SearchOutput, round_min_dual_to_lattice};
use crate::stats::{HeurCallRecord, HeurOutcome, HeurPhase, TraceEvent};
use crate::toggles::Component;

const SEPARATOR_WORK_CAP: u64 = 5_000_000;
const SEPARATOR_TIME_CAP_S: f64 = 5.0;
const BLOCK_PRIMAL_VISITS: usize = 5_000;
const PER_BLOCK_DUAL_VISITS: usize = 25_000;
const TOTAL_DUAL_VISITS: usize = 200_000;
const SHRINK_DELETE_VISITS: usize = 2_000;
const REPLAY_MAX_VISITS: usize = 100_000;

/// Builds a self-contained [`NonKColorableCert`] for `obs` from `model`.
#[must_use]
pub fn build_certificate(
    model: &ColoringModel,
    obs: &ObstructionSubgraph,
    k: usize,
) -> Option<NonKColorableCert> {
    let sub_verts: Vec<CertVertex> = obs
        .orig_verts
        .iter()
        .map(|&vert| CertVertex {
            x_cols: model.x_cols[vert].clone(),
            choice_row: model.choice_rows[vert],
            act_rows: model.act_rows.get(vert).cloned().unwrap_or_default(),
        })
        .collect();
    let mut sub_edges = Vec::with_capacity(obs.local_edges.len());
    for &(lu, lv) in &obs.local_edges {
        let gu = obs.orig_verts[lu];
        let gv = obs.orig_verts[lv];
        let conflict_rows = model.find_edge_witnesses(gu, gv)?.to_vec();
        sub_edges.push(CertEdge {
            u: lu,
            v: lv,
            conflict_rows,
        });
    }
    Some(NonKColorableCert {
        num_colors: model.num_colors,
        color_cols: model.color_cols.clone(),
        color_cost: model.color_cost,
        k,
        sub_verts,
        sub_edges,
    })
}

fn lift_and_accept_coloring(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    model: &ColoringModel,
    num_colors: usize,
    colors: &[usize],
) -> bool {
    if num_colors > model.num_colors || colors.len() != model.num_verts {
        return false;
    }
    let mut red_sol = vec![0.0; st.reduced.num_vars()];
    for &(col_idx, val) in &model.rest_default_vals {
        red_sol[col_idx] = val;
    }
    let mut used = vec![false; model.num_colors];
    for (vert, &c_slot) in colors.iter().enumerate() {
        if c_slot >= model.num_colors {
            return false;
        }
        red_sol[model.x_cols[vert][c_slot]] = 1.0;
        used[c_slot] = true;
    }
    for (slot, &c_col) in model.color_cols.iter().enumerate() {
        if used[slot] {
            red_sol[c_col] = 1.0;
        }
    }
    let Ok(orig_sol) = st.map.try_unmap_solution(&red_sol) else {
        return false;
    };
    st.inc
        .try_accept_obj(
            env.orig_problem,
            orig_sol,
            NodeId(0),
            "root_pre_lp:separator_decomp",
            env.budget,
            st.trace,
        )
        .is_some()
}

fn run_primal_coloring(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    model: &ColoringModel,
    blocks: &[Block],
    sub_budget: Budget,
) -> bool {
    let k_colors = model.num_colors;
    let mut improved = false;
    let mut best_colors = usize::MAX;

    if let Some((used, colors)) = dsatur_greedy(&model.adj, sub_budget)
        && used <= k_colors
        && lift_and_accept_coloring(env, st, model, used, &colors)
    {
        improved = true;
        best_colors = used;
    }

    let need_glue =
        best_colors > k_colors || (best_colors > 2 && blocks.len() > 1 && blocks.len() <= 2048);
    if !need_glue || sub_budget.is_stopped() || blocks.is_empty() {
        return improved;
    }
    let target = best_colors.saturating_sub(1).min(k_colors);
    if target == 0 {
        return improved;
    }

    let mut block_cols = Vec::with_capacity(blocks.len());
    let mut max_used = 0usize;
    for block in blocks {
        if sub_budget.is_stopped() {
            return improved;
        }
        let Some((bu, mut bc)) = dsatur_greedy(&block.local_adj, sub_budget) else {
            return improved;
        };
        let mut used = bu;
        if used > target
            && block.verts.len() <= 48
            && let KColorResult::Colorable(exact_c) =
                check_k_colorable(&block.local_adj, target, BLOCK_PRIMAL_VISITS, sub_budget)
        {
            used = exact_c.iter().copied().max().map_or(0, |m| m + 1);
            bc = exact_c;
        }
        if used > k_colors || used >= best_colors {
            return improved;
        }
        max_used = max_used.max(used);
        block_cols.push(bc);
    }
    if max_used < best_colors
        && let Some((glued_u, glued_c)) =
            glue_block_colorings(model.num_verts, &model.adj, blocks, &block_cols)
        && glued_u <= k_colors
        && lift_and_accept_coloring(env, st, model, glued_u, &glued_c)
    {
        improved = true;
    }
    improved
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

enum DualStepOutcome {
    ProvenInfeasible,
    CertifiedLowerBound,
    NoProof,
}

fn prove_blocks_non_k_colorable(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    model: &ColoringModel,
    blocks: &[Block],
    trial_k: usize,
    sub_budget: Budget,
) -> DualStepOutcome {
    let mut total_visits = 0usize;
    for block in blocks {
        if sub_budget.is_stopped() || total_visits >= TOTAL_DUAL_VISITS {
            break;
        }
        if block.verts.len() <= trial_k
            || block.local_adj.iter().map(Vec::len).max().unwrap_or(0) < trial_k
        {
            continue;
        }
        let cap = PER_BLOCK_DUAL_VISITS.min(TOTAL_DUAL_VISITS - total_visits);
        match check_k_colorable(&block.local_adj, trial_k, cap, sub_budget) {
            KColorResult::Uncolorable { visits } => {
                total_visits += visits;
                let obs = shrink_obstruction(block, trial_k, SHRINK_DELETE_VISITS, sub_budget);
                let Some(cert) = build_certificate(model, &obs, trial_k) else {
                    continue;
                };
                match verify_non_k_colorable_certificate(
                    &st.reduced,
                    &cert,
                    REPLAY_MAX_VISITS,
                    sub_budget,
                ) {
                    Some(VerifiedColorBound::Infeasible) => {
                        if let Some(dbg) = st.debug_sol.as_ref()
                            && st
                                .inc
                                .debug_sol_is_strictly_better(dbg.min_obj(env.orig_problem))
                        {
                            paranoia_assert_node_not_pruned(true, "separator_decomp_infeasible");
                        }
                        return DualStepOutcome::ProvenInfeasible;
                    }
                    Some(VerifiedColorBound::LowerBound {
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
                                dbg.check_min_dual(
                                    env.orig_problem,
                                    cert_min,
                                    "separator_decomp_certified_dual",
                                );
                            }
                            return DualStepOutcome::CertifiedLowerBound;
                        }
                    }
                    None => {}
                }
            }
            KColorResult::Colorable(_) => {
                total_visits += 1;
            }
            KColorResult::BudgetExceeded => {
                total_visits += cap;
            }
        }
    }
    DualStepOutcome::NoProof
}

fn record_separator_telemetry(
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
        phase: HeurPhase::PreLp,
        component: Component::SeparatorDecomp.as_str().to_string(),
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

/// Runs automatic pre-LP small-separator coloring decomposition (primal + certified dual).
pub(super) fn run_pre_lp_separator_decomp(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    lean_lp: &LpProblem,
) -> Option<Box<SearchOutput>> {
    if !env.config.toggles.is_enabled(Component::SeparatorDecomp)
        || !env.config.allow_submip
        || env.budget.is_stopped()
    {
        return None;
    }
    let work_before = crate::work::current();
    let t0 = Timer::start();
    let sub_budget = env.budget.sub_budget_with_work(
        env.budget.remaining_secs().min(SEPARATOR_TIME_CAP_S),
        SEPARATOR_WORK_CAP,
    );
    if !passes_cheap_screen(&st.reduced, sub_budget) {
        return None;
    }
    let model = extract_coloring_model(&st.reduced, sub_budget)?;
    let blocks = biconnected_components(&model.adj);
    if blocks.is_empty() {
        return None;
    }

    let primal_before = st.inc.orig_obj();
    let improved = if env.config.enable_heuristics {
        run_primal_coloring(env, st, &model, &blocks, sub_budget)
    } else {
        false
    };

    let k_colors = model.num_colors;
    let fixed_feas = model.color_cols.is_empty();
    let max_trial_k = if st.inc.has_verified_solution() {
        if fixed_feas {
            0
        } else {
            k_colors.saturating_sub(1)
        }
    } else {
        k_colors
    };
    let mut trial_k = if fixed_feas {
        k_colors
    } else {
        model
            .max_raw_clique
            .saturating_sub(1)
            .clamp(1, max_trial_k.max(1))
    };
    let mut proven_infeas = false;

    while max_trial_k > 0
        && trial_k <= max_trial_k
        && !st.is_certified_root_optimal()
        && !sub_budget.is_stopped()
    {
        match prove_blocks_non_k_colorable(env, st, &model, &blocks, trial_k, sub_budget) {
            DualStepOutcome::ProvenInfeasible => {
                proven_infeas = true;
                break;
            }
            DualStepOutcome::CertifiedLowerBound => {
                trial_k += 1;
            }
            DualStepOutcome::NoProof => {
                if !fixed_feas && trial_k > 1 && st.certified_root_min_dual.is_none() {
                    trial_k = 1;
                } else {
                    break;
                }
            }
        }
    }

    let dt = t0.elapsed_s();
    record_separator_telemetry(st, primal_before, work_before, dt, improved, proven_infeas);

    if proven_infeas {
        return Some(finish_root_infeasible(st, 0));
    }
    if st.is_certified_root_optimal() {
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
        return Some(st.finish_root_bound_closed(lean_lp, env.budget, true));
    }
    None
}
