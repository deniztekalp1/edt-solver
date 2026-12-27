//! RENS/RINS Sub-MIP heuristics and root/local reduced-cost bound fixing.

#[path = "submip_rins.rs"]
mod rins_relax;

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::lp::{Basis, LpProblem, LpSolution, VarStatus};
use crate::paranoia::DebugSolution;
use crate::presolve::{PresolveMap, PresolveStatus, presolve_mip_with_options};
use crate::problem::{MipProblem, ObjSense, VarType};
use crate::search::heuristics::verify_original_solution;
use crate::search::leaf::{
    debug_sol_in_node, paranoia_assert_node_not_pruned, paranoia_check_node_bounds,
};
use crate::search::types::{BoundChange, SearchConfig};
use crate::search::{BOUND_TOL, LoopControl, TreeEnv, TreeState, run_branch_and_bound};
use crate::stats::LpTelemetry;
use crate::toggles::{Component, SolverToggles};
use crate::types::ExactLpDual;

use rins_relax::CompactPropBudget;
pub(super) use rins_relax::CompactSubMip;

const STANDARD_MAX_VARS: usize = 80_000;
pub(super) const MAX_COMPACT_NNZ: usize = 300_000;
const MAX_SCAN_WORK: usize = 2 * MAX_COMPACT_NNZ;
const LARGE_PARENT_MIN_FIXED_PCT: usize = 70;
const LARGE_PARENT_PROP_PASSES: usize = 2;
const LARGE_PARENT_PROP_ENTRY_BUDGET: usize = 600_000;
const LARGE_PARENT_MAX_LP_ITERS: u64 = 2_500;
pub(super) const LARGE_PARENT_MAX_NODES: u64 = 25;

const LARGE_PARENT_PROP_BUDGET: CompactPropBudget = CompactPropBudget {
    max_passes: LARGE_PARENT_PROP_PASSES,
    max_entry_visits: LARGE_PARENT_PROP_ENTRY_BUDGET,
};

pub(super) fn can_scan_neighborhood(n: usize, reduced_nnz: usize) -> bool {
    n.saturating_add(reduced_nnz) <= MAX_SCAN_WORK
}

pub(super) fn is_large_parent(n: usize, reduced_nnz: usize) -> bool {
    n > STANDARD_MAX_VARS || reduced_nnz > MAX_COMPACT_NNZ
}

pub(super) fn large_parent_lp_cap(budget: Budget, lp_iters: u64) -> Option<u64> {
    match budget.lp_iter_limit() {
        Some(glob) => {
            let share_cap = glob.saturating_sub(lp_iters) / 4;
            (share_cap >= 200).then_some(LARGE_PARENT_MAX_LP_ITERS.min(share_cap))
        }
        None => Some(LARGE_PARENT_MAX_LP_ITERS),
    }
}

pub(super) fn large_parent_passes_screen(int_n: usize, fix_n: usize, max_v: usize) -> bool {
    fix_n * 100 >= int_n * LARGE_PARENT_MIN_FIXED_PCT && int_n.saturating_sub(fix_n) <= max_v
}

/// Relative primal-dual gap in `[0, +inf)`.
#[inline]
pub(super) fn relative_gap(inc_min_obj: f64, dual_min_bound: f64) -> f64 {
    if !inc_min_obj.is_finite() || !dual_min_bound.is_finite() {
        return f64::INFINITY;
    }
    let diff = (inc_min_obj - dual_min_bound).max(0.0);
    let denom = 1.0_f64.max(inc_min_obj.abs()).max(dual_min_bound.abs());
    diff / denom
}

/// Parameters for root/local reduced-cost fixing.
pub(super) struct RcFixInput<'a> {
    pub(super) reduced: &'a MipProblem,
    pub(super) reduced_costs: &'a [f64],
    pub(super) basis: &'a Basis,
    pub(super) exact_dual: ExactLpDual,
    pub(super) orig_sense: ObjSense,
    pub(super) inc_min_obj: f64,
}

/// Applies sound global reduced-cost fixing at the root node.
pub(super) fn apply_root_reduced_cost_fixing(
    input: &RcFixInput<'_>,
    map: &PresolveMap,
    lp: &mut LpProblem,
    debug_sol: Option<&DebugSolution>,
) -> usize {
    let root_min_dual = input.exact_dual.to_min(input.orig_sense).value();
    let gap = (input.inc_min_obj - root_min_dual) + 1e-4 * (1.0 + input.inc_min_obj.abs());
    if gap < 0.0 {
        return 0;
    }

    let mut fixed = 0usize;
    for j in 0..lp.num_cols {
        if !matches!(
            input.reduced.vars[j].var_type,
            VarType::Binary | VarType::Integer
        ) {
            continue;
        }
        let d = input.reduced_costs[j];
        match input.basis.var_status[j] {
            VarStatus::AT_LOWER if d > 1e-6 && lp.col_lb[j].is_finite() => {
                let new_ub = (lp.col_lb[j] + gap / d + 1e-6).floor();
                if new_ub < lp.col_ub[j] - 0.5 && new_ub >= lp.col_lb[j] - BOUND_TOL {
                    let orig_c = ColIdx(map.reduced_to_orig[j] as u32);
                    if let Some(dbg) = debug_sol {
                        dbg.check_var_bound(orig_c, lp.col_lb[j], new_ub, "root_rc_fix_ub");
                    }
                    lp.col_ub[j] = new_ub;
                    fixed += 1;
                }
            }
            VarStatus::AT_UPPER if d < -1e-6 && lp.col_ub[j].is_finite() => {
                let new_lb = (lp.col_ub[j] - gap / (-d) - 1e-6).ceil();
                if new_lb > lp.col_lb[j] + 0.5 && new_lb <= lp.col_ub[j] + BOUND_TOL {
                    let orig_c = ColIdx(map.reduced_to_orig[j] as u32);
                    if let Some(dbg) = debug_sol {
                        dbg.check_var_bound(orig_c, new_lb, lp.col_ub[j], "root_rc_fix_lb");
                    }
                    lp.col_lb[j] = new_lb;
                    fixed += 1;
                }
            }
            _ => {}
        }
    }
    fixed
}

/// Applies local reduced-cost fixing on a B&B node's bounds using the exact unrounded LP dual bound.
pub(super) fn apply_local_reduced_cost_fixing(
    input: &RcFixInput<'_>,
    node_lb: &mut [f64],
    node_ub: &mut [f64],
    bound_changes: &mut Vec<BoundChange>,
) -> bool {
    let node_min_dual = input.exact_dual.to_min(input.orig_sense).value();
    let gap = (input.inc_min_obj - node_min_dual) + 1e-5 * (1.0 + input.inc_min_obj.abs());
    if gap < 0.0 {
        return false;
    }

    let n = input.reduced.num_vars();
    if input.reduced_costs.len() < n || input.basis.var_status.len() < n {
        return true;
    }
    for j in 0..n {
        if !matches!(
            input.reduced.vars[j].var_type,
            VarType::Binary | VarType::Integer
        ) {
            continue;
        }
        let d = input.reduced_costs[j];
        match input.basis.var_status[j] {
            VarStatus::AT_LOWER if d > 1e-6 && node_lb[j].is_finite() => {
                let new_ub = (node_lb[j] + gap / d + 1e-6).floor();
                if new_ub < node_ub[j] - 0.5 {
                    if new_ub < node_lb[j] - BOUND_TOL {
                        return false;
                    }
                    node_ub[j] = new_ub;
                    bound_changes.push(BoundChange {
                        col: j as u32,
                        is_lower: false,
                        bound: new_ub,
                        from_rc_fix: true,
                    });
                }
            }
            VarStatus::AT_UPPER if d < -1e-6 && node_ub[j].is_finite() => {
                let new_lb = (node_ub[j] - gap / (-d) - 1e-6).ceil();
                if new_lb > node_lb[j] + 0.5 {
                    if new_lb > node_ub[j] + BOUND_TOL {
                        return false;
                    }
                    node_lb[j] = new_lb;
                    bound_changes.push(BoundChange {
                        col: j as u32,
                        is_lower: true,
                        bound: new_lb,
                        from_rc_fix: true,
                    });
                }
            }
            _ => {}
        }
    }
    true
}

/// Applies node-level local reduced-cost fixing on `[st.node_lb, st.node_ub]`.
pub(super) fn try_serial_local_rc_fix(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    lp_sol: &LpSolution,
    extra_changes: &mut Vec<BoundChange>,
    dbg_in_node: bool,
) -> Option<LoopControl> {
    let best_min = st.inc.min_obj?;
    let exact_dual = lp_sol.safe_dual_bound?;
    let rc_in = RcFixInput {
        reduced: &st.reduced,
        reduced_costs: &lp_sol.reduced_costs,
        basis: &lp_sol.basis,
        exact_dual,
        orig_sense: env.orig_problem.obj_sense,
        inc_min_obj: best_min,
    };
    if !apply_local_reduced_cost_fixing(&rc_in, &mut st.node_lb, &mut st.node_ub, extra_changes) {
        let still_better = debug_sol_in_node(
            env.debug_sol,
            env.orig_problem,
            &st.map.reduced_to_orig,
            st.inc.min_obj,
            (&st.root_lb, &st.root_ub),
        );
        paranoia_assert_node_not_pruned(dbg_in_node && still_better, "node_local_rc_infeas");
        st.metrics.telemetry.search.nodes_pruned_bound += 1;
        if !st.maybe_propagate_global_units() {
            st.open_nodes.clear();
            st.active_plunge = None;
            return Some(LoopControl::Break);
        }
        st.plunge_steps = 0;
        return Some(LoopControl::Continue);
    }
    paranoia_check_node_bounds(
        dbg_in_node,
        env.debug_sol,
        env.orig_problem,
        &st.map.reduced_to_orig,
        st.inc.min_obj,
        (&st.node_lb, &st.node_ub),
        "node_local_rc_fix",
    );
    None
}

/// Shared parameters for node-capped Sub-MIP primal heuristics (RENS / RINS).
#[derive(Clone, Copy)]
pub(super) struct SubMipReq<'a> {
    pub(super) orig_problem: &'a MipProblem,
    pub(super) reduced: &'a MipProblem,
    pub(super) map: &'a PresolveMap,
    pub(super) cur_lb: &'a [f64],
    pub(super) cur_ub: &'a [f64],
    pub(super) lp_primal: &'a [f64],
    pub(super) lp_reduced_costs: Option<&'a [f64]>,
    pub(super) max_nodes: u64,
    pub(super) budget: Budget,
    pub(super) seed: u64,
    pub(super) toggles: &'a SolverToggles,
}

#[derive(Clone, Copy)]
pub(super) struct SubMipCaps {
    pub(super) max_vars: usize,
    pub(super) max_rows: usize,
    pub(super) local_lp_iter_cap: Option<u64>,
    pub(super) skip_presolve: bool,
}

fn run_submip_bnb(
    req: &SubMipReq<'_>,
    sub_prob: &crate::search::types::SearchProblem<'_>,
    sub_budget: Budget,
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> Option<Vec<f64>> {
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
    };
    let sub_out = run_branch_and_bound(sub_prob, &sub_cfg, None, sub_budget, Vec::new(), None);
    *lp_iters += sub_out.lp_iters;
    lp_tel.merge(&sub_out.telemetry.lp);
    sub_out.solution
}

pub(super) fn solve_submip_raw(
    req: &SubMipReq<'_>,
    sub_mip: &MipProblem,
    caps: SubMipCaps,
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> Option<Vec<f64>> {
    let eff_lp_cap = match (req.budget.lp_iter_limit(), caps.local_lp_iter_cap) {
        (Some(glob), Some(loc)) => Some(glob.saturating_sub(*lp_iters).min(loc)),
        (Some(glob), None) => Some(glob.saturating_sub(*lp_iters)),
        (None, Some(loc)) => Some(loc),
        (None, None) => None,
    };
    if eff_lp_cap == Some(0) {
        return None;
    }
    let sub_budget = Budget::from_config(
        req.budget.is_deterministic(),
        req.budget.remaining_secs(),
        Some(req.max_nodes),
        eff_lp_cap,
    )
    .with_work_limit(req.budget.work_limit())
    .with_clock_scale(req.budget.clock_scale());

    if caps.skip_presolve {
        if sub_mip.num_vars() > caps.max_vars || sub_mip.num_rows() > caps.max_rows {
            return None;
        }
        let id_map = PresolveMap {
            orig_num_vars: sub_mip.num_vars(),
            reduced_to_orig: (0..sub_mip.num_vars()).collect(),
            fixed_values: vec![None; sub_mip.num_vars()],
            postsolve_ops: Vec::new(),
        };
        let sub_prob = crate::search::types::SearchProblem {
            orig: sub_mip,
            reduced: sub_mip,
            map: &id_map,
            initial_conflicts: &[],
        };
        run_submip_bnb(req, &sub_prob, sub_budget, lp_iters, lp_tel)
    } else {
        let mut sub_toggles = req.toggles.clone();
        if sub_mip.num_vars() > 500 {
            sub_toggles.disable(Component::Probing);
        }
        let sub_pre = presolve_mip_with_options(sub_mip, None, sub_budget, &sub_toggles);
        match sub_pre.status {
            PresolveStatus::Infeasible => None,
            PresolveStatus::Solved => sub_pre.fixed_solution,
            PresolveStatus::Reduced => {
                if sub_pre.reduced.num_vars() > caps.max_vars
                    || sub_pre.reduced.num_rows() > caps.max_rows
                {
                    return None;
                }
                let sub_prob = crate::search::types::SearchProblem {
                    orig: sub_mip,
                    reduced: &sub_pre.reduced,
                    map: &sub_pre.map,
                    initial_conflicts: &sub_pre.binary_conflicts,
                };
                run_submip_bnb(req, &sub_prob, sub_budget, lp_iters, lp_tel)
            }
        }
    }
}

pub(super) fn solve_compact_submip(
    req: &SubMipReq<'_>,
    compact: &CompactSubMip,
    caps: SubMipCaps,
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> Option<(f64, Vec<f64>)> {
    let sub_sol = solve_submip_raw(req, &compact.mip, caps, lp_iters, lp_tel)?;
    let orig_sol = req.map.unmap_solution(&compact.expand(&sub_sol));
    verify_original_solution(req.orig_problem, &orig_sol).map(|obj| (obj, orig_sol))
}

fn rens_caps(int_cnt: usize, fixed_cnt: usize) -> (usize, usize) {
    if fixed_cnt * 100 >= int_cnt * 60 {
        (12_000, 14_000)
    } else if fixed_cnt * 2 >= int_cnt {
        (3_000, 4_000)
    } else {
        (1_200, 2_500)
    }
}

pub(super) fn rins_caps(int_cnt: usize, fixed_cnt: usize) -> (usize, usize) {
    let free_ints = int_cnt.saturating_sub(fixed_cnt);
    if free_ints <= 160 && fixed_cnt * 5 >= int_cnt {
        (14_000, 28_000)
    } else if free_ints <= 250 && fixed_cnt * 2 >= int_cnt {
        (12_000, 20_000)
    } else if free_ints <= 600 && fixed_cnt * 2 >= int_cnt {
        (8_000, 8_000)
    } else {
        (2_000, 3_000)
    }
}

pub(super) fn compact_submip_for_parent(
    reduced: &MipProblem,
    lb: &[f64],
    ub: &[f64],
    max_vars: usize,
    max_rows: usize,
    large_parent: bool,
) -> Option<CompactSubMip> {
    if large_parent {
        rins_relax::build_compact_rins_submip_budgeted(
            reduced,
            lb,
            ub,
            max_vars,
            max_rows,
            LARGE_PARENT_PROP_BUDGET,
        )
    } else {
        rins_relax::build_compact_rins_submip(reduced, lb, ub, max_vars, max_rows)
    }
}

fn build_rens_compact_budgeted(
    req: &SubMipReq<'_>,
    bounds: (&mut [f64], &mut [f64]),
    int_cnt: usize,
    fixed_cnt: &mut usize,
    large_parent: bool,
) -> Option<(CompactSubMip, usize, usize)> {
    let (sub_lb, sub_ub) = bounds;
    let (mv, mr) = rens_caps(int_cnt, *fixed_cnt);
    let compact = compact_submip_for_parent(req.reduced, sub_lb, sub_ub, mv, mr, large_parent);
    if !large_parent && (compact.is_none() || *fixed_cnt * 100 > int_cnt * 85) {
        let stages: &[(usize, usize)] = if req.reduced.num_vars() <= 4_000 {
            &[(30, 320), (55, 650)]
        } else {
            &[(30, 320)]
        };
        for &(pct, max_free) in stages {
            if rins_relax::relax_overfixed_rens_binaries(
                req,
                (sub_lb, sub_ub),
                fixed_cnt,
                pct,
                max_free,
            ) == 0
            {
                continue;
            }
            let (rv, rr) = rens_caps(int_cnt, *fixed_cnt);
            if let Some(c) =
                rins_relax::build_compact_rins_submip(req.reduced, sub_lb, sub_ub, rv, rr)
            {
                return Some((c, rv, rr));
            }
        }
    }
    compact.map(|c| (c, mv, mr))
}

fn collect_rins_int_vars(req: &SubMipReq<'_>, inc_orig_sol: &[f64]) -> Vec<(usize, f64, f64)> {
    let mut int_vars = Vec::new();
    for j in 0..req.reduced.num_vars() {
        if !matches!(
            req.reduced.vars[j].var_type,
            VarType::Binary | VarType::Integer
        ) || (req.cur_ub[j] - req.cur_lb[j]) <= BOUND_TOL
        {
            continue;
        }
        let inc_val = inc_orig_sol[req.map.reduced_to_orig[j]].round();
        if inc_val >= req.cur_lb[j] - BOUND_TOL && inc_val <= req.cur_ub[j] + BOUND_TOL {
            int_vars.push((j, inc_val, (req.lp_primal[j] - inc_val).abs()));
        }
    }
    int_vars
}

/// Relaxation Enforced Neighborhood Search (RENS) Sub-MIP heuristic with bound-propagating
/// compaction and relaxed size caps (up to 12,000 cols) when `>= 60%` of integers are integral.
pub(super) fn try_rens_submip(
    req: &SubMipReq<'_>,
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> Option<(f64, Vec<f64>)> {
    if req.budget.remaining_secs() <= 0.03 || req.budget.lp_iters_exceeded(*lp_iters) {
        return None;
    }
    let n = req.reduced.num_vars();
    let reduced_nnz = req.reduced.num_nnz();
    if !can_scan_neighborhood(n, reduced_nnz) {
        return None;
    }
    let large_parent = is_large_parent(n, reduced_nnz);
    let lp_cap_override = if large_parent {
        Some(large_parent_lp_cap(req.budget, *lp_iters)?)
    } else {
        None
    };
    let (mut sub_lb, mut sub_ub, mut fixed_cnt, mut int_cnt) =
        (req.cur_lb.to_vec(), req.cur_ub.to_vec(), 0usize, 0usize);
    for j in 0..n {
        if !matches!(
            req.reduced.vars[j].var_type,
            VarType::Binary | VarType::Integer
        ) {
            continue;
        }
        int_cnt += 1;
        let (x, r) = (req.lp_primal[j], req.lp_primal[j].round());
        if (x - r).abs() <= 1e-6 && r >= req.cur_lb[j] - 1e-9 && r <= req.cur_ub[j] + 1e-9 {
            (sub_lb[j], sub_ub[j]) = (r, r);
            fixed_cnt += 1;
        } else {
            let (fl, cl) = (x.floor().max(req.cur_lb[j]), x.ceil().min(req.cur_ub[j]));
            if fl <= cl + 1e-9 {
                (sub_lb[j], sub_ub[j]) = (fl, cl);
            }
        }
    }

    if int_cnt < 2 || fixed_cnt >= int_cnt || fixed_cnt * 100 < int_cnt * 35 {
        return None;
    }
    if large_parent {
        let (max_vars, _) = rens_caps(int_cnt, fixed_cnt);
        if !large_parent_passes_screen(int_cnt, fixed_cnt, max_vars) {
            return None;
        }
    }
    let (compact, max_vars, max_rows) = build_rens_compact_budgeted(
        req,
        (&mut sub_lb, &mut sub_ub),
        int_cnt,
        &mut fixed_cnt,
        large_parent,
    )?;
    let large_sub = compact.mip.num_vars() > 3_000;
    let mut sub_req = *req;
    let local_lp_iter_cap = if let Some(lp_cap) = lp_cap_override {
        sub_req.max_nodes = sub_req.max_nodes.min(LARGE_PARENT_MAX_NODES);
        Some(lp_cap)
    } else {
        if large_sub {
            sub_req.max_nodes = sub_req.max_nodes.min(40);
        }
        Some(if large_sub { 4_500 } else { 6_000 })
    };
    let caps = SubMipCaps {
        max_vars,
        max_rows,
        local_lp_iter_cap,
        skip_presolve: compact.mip.num_vars() > 4_000,
    };
    solve_compact_submip(&sub_req, &compact, caps, lp_iters, lp_tel)
}

/// Node-capped Sub-MIP Relaxation Induced Neighborhood Search (RINS) with relaxed unfixing.
pub(super) fn try_rins_submip(
    req: &SubMipReq<'_>,
    inc_orig_sol: &[f64],
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> Option<(f64, Vec<f64>)> {
    if req.budget.remaining_secs() <= 0.02 || req.budget.lp_iters_exceeded(*lp_iters) {
        return None;
    }
    let n = req.reduced.num_vars();
    let reduced_nnz = req.reduced.num_nnz();
    if !can_scan_neighborhood(n, reduced_nnz) {
        return None;
    }
    let large_parent = is_large_parent(n, reduced_nnz);
    let lp_cap_override = if large_parent {
        Some(large_parent_lp_cap(req.budget, *lp_iters)?)
    } else {
        None
    };
    let (mut sub_lb, mut sub_ub) = (req.cur_lb.to_vec(), req.cur_ub.to_vec());
    let mut int_vars = collect_rins_int_vars(req, inc_orig_sol);
    let int_cnt = int_vars.len();
    if int_cnt < 4 {
        return None;
    }
    let mut fixed_cnt = 0usize;
    for &(j, inc_val, diff) in &int_vars {
        if diff <= 1e-4 {
            (sub_lb[j], sub_ub[j]) = (inc_val, inc_val);
            fixed_cnt += 1;
        }
    }
    if !large_parent && fixed_cnt * 10 < int_cnt * 3 {
        int_vars.sort_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
        let target_fix = (int_cnt / 2).min(int_cnt.saturating_sub(2));
        for &(j, inc_val, diff) in &int_vars {
            if fixed_cnt >= target_fix || diff > 0.15 {
                break;
            }
            if (sub_ub[j] - sub_lb[j]) > BOUND_TOL {
                (sub_lb[j], sub_ub[j]) = (inc_val, inc_val);
                fixed_cnt += 1;
            }
        }
    }

    if large_parent {
        let (max_vars, _) = rins_caps(int_cnt, fixed_cnt);
        if !large_parent_passes_screen(int_cnt, fixed_cnt, max_vars) {
            return None;
        }
    } else {
        rins_relax::relax_overfixed_rins_binaries(
            req,
            inc_orig_sol,
            &int_vars,
            (&mut sub_lb, &mut sub_ub),
            &mut fixed_cnt,
        );
    }

    if fixed_cnt * 5 < int_cnt || fixed_cnt + 2 > int_cnt {
        return None;
    }
    let (max_vars, max_rows) = rins_caps(int_cnt, fixed_cnt);
    let compact = compact_submip_for_parent(
        req.reduced,
        &sub_lb,
        &sub_ub,
        max_vars,
        max_rows,
        large_parent,
    )?;
    let large_sub = compact.mip.num_vars() > 4_000;
    let mut sub_req = *req;
    let local_lp_iter_cap = if let Some(lp_cap) = lp_cap_override {
        sub_req.max_nodes = sub_req.max_nodes.min(LARGE_PARENT_MAX_NODES);
        Some(lp_cap)
    } else {
        if large_sub {
            sub_req.max_nodes = sub_req.max_nodes.min(30);
        }
        Some(if large_sub { 3_500 } else { 5_000 })
    };
    let caps = SubMipCaps {
        max_vars,
        max_rows,
        local_lp_iter_cap,
        skip_presolve: large_sub,
    };
    solve_compact_submip(&sub_req, &compact, caps, lp_iters, lp_tel)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::{ConstraintRow, RowSense, Variable};

    #[test]
    fn relaxed_fixing_rins_unfixes_overconstrained_binaries_and_improves_incumbent() {
        // 10-binary assignment/knapsack problem:
        //   min 10*x0 + 2*x1 + 10*x2 + 1*x3 + 0*x4..x9
        //   s.t. x0 + x1 = 1  (tight row at incumbent x0=1, x1=0)
        //        x2 + x3 = 1  (tight row at incumbent x2=1, x3=0)
        //        x4 + x5 + x6 + x7 + x8 + x9 <= 3
        // Incumbent: x0=1, x2=1, rest 0 (obj = 20).
        // LP primal agrees with incumbent on 9/10 binaries (90% > 85%), disagreeing ONLY on x2=0.5!
        // Standard RINS fixes all 9 agreeing binaries (including x0=1, x1=0, x3=0), making x2=1
        // forced and leaving ZERO improving moves. Relaxed-fixing RINS must unfix prioritized
        // agreeing binaries (x3 sharing tight row with disagreeing x2, and nonzero-obj x0, x1)
        // to restore a 25%..65% free window and find a strictly better verified solution!
        let costs = [10.0, 2.0, 10.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let vars: Vec<Variable> = costs
            .iter()
            .enumerate()
            .map(|(j, &obj)| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj,
            })
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "assign0".to_string(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            },
            ConstraintRow {
                name: "assign1".to_string(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(2), ColIdx(3)],
                vals: vec![1.0, 1.0],
            },
            ConstraintRow {
                name: "dummy".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 3.0,
                cols: (4..10).map(|j| ColIdx(j as u32)).collect(),
                vals: vec![1.0; 6],
            },
        ];
        let prob = MipProblem::new(
            "rins_relax_test".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let map = PresolveMap {
            orig_num_vars: prob.num_vars(),
            reduced_to_orig: (0..prob.num_vars()).collect(),
            fixed_values: vec![None; prob.num_vars()],
            postsolve_ops: Vec::new(),
        };
        let lb = vec![0.0; 10];
        let ub = vec![1.0; 10];
        let inc = vec![1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let lp_primal = vec![1.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(verify_original_solution(&prob, &inc), Some(20.0));

        let toggles = SolverToggles::default();
        let req = SubMipReq {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            cur_lb: &lb,
            cur_ub: &ub,
            lp_primal: &lp_primal,
            lp_reduced_costs: None,
            max_nodes: 50,
            budget: Budget::deterministic(Some(50), Some(1_000)),
            seed: 42,
            toggles: &toggles,
        };
        let mut iters_a = 0u64;
        let mut tel_a = LpTelemetry::default();
        let res_a = try_rins_submip(&req, &inc, &mut iters_a, &mut tel_a);
        let mut iters_b = 0u64;
        let mut tel_b = LpTelemetry::default();
        let res_b = try_rins_submip(&req, &inc, &mut iters_b, &mut tel_b);

        assert_eq!(res_a, res_b, "relaxed-fixing RINS must be deterministic");
        assert!(iters_a <= 1_000, "LP iter budget must be strictly enforced");
        assert!(
            res_a.is_some(),
            "relaxed-fixing RINS must find a feasible solution"
        );
        if let Some((obj, sol)) = res_a {
            assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
            assert!(
                obj < 20.0 - 1e-6,
                "relaxed-fixing RINS must unfix agreeing binaries to beat incumbent 20.0, got {obj}"
            );
        }
    }

    fn make_vub_compact_mip() -> MipProblem {
        let mut vars = Vec::new();
        for i in 0..8 {
            vars.push(Variable {
                name: format!("y{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: if i < 6 { 5.0 } else { 1.0 },
            });
        }
        for i in 0..8 {
            for k in 0..10 {
                vars.push(Variable {
                    name: format!("f_{i}_{k}"),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: 0.1,
                });
            }
        }
        let mut rows = Vec::new();
        for i in 0..8 {
            for k in 0..10 {
                let f_col = 8 + i * 10 + k;
                rows.push(ConstraintRow {
                    name: format!("vub_{i}_{k}"),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(f_col as u32), ColIdx(i as u32)],
                    vals: vec![1.0, -10.0],
                });
            }
        }
        rows.push(ConstraintRow {
            name: "demand".to_string(),
            sense: RowSense::Ge,
            lhs: 5.0,
            rhs: f64::INFINITY,
            cols: (8..88).map(|j| ColIdx(j as u32)).collect(),
            vals: vec![1.0; 80],
        });
        MipProblem::new(
            "vub_compact_test".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn compact_submip_propagates_fixed_vub_continuous_vars_below_caps() {
        check_vub_neighborhood(&make_vub_compact_mip());
    }

    #[test]
    fn large_parent_with_small_residual_neighborhood() {
        let mut prob = make_vub_compact_mip();
        let mut fixed = prob.vars[8].clone();
        fixed.ub = 0.0;
        prob.vars.resize(80_001, fixed);
        check_vub_neighborhood(&prob);
    }

    fn check_vub_neighborhood(prob: &MipProblem) {
        let lb = vec![0.0; prob.num_vars()];
        let mut ub = vec![10.0; 88];
        ub.resize(prob.num_vars(), 0.0);
        for u in ub.iter_mut().take(8) {
            *u = 1.0;
        }
        // Fix y_0..y_5 = 0.
        for u in ub.iter_mut().take(6) {
            *u = 0.0;
        }
        let compact = rins_relax::build_compact_rins_submip(prob, &lb, &ub, 25, 25);
        assert!(
            compact.is_some(),
            "bound propagation must collapse 88 vars x 81 rows to <= 22 vars x 21 rows"
        );
        if let Some(c) = compact {
            assert_eq!(c.mip.num_vars(), 22);
            assert_eq!(c.mip.num_rows(), 21);
        }

        // Verify RENS succeeds cleanly on the same VUB structure with >= 60% integral binaries.
        let map = PresolveMap {
            orig_num_vars: prob.num_vars(),
            reduced_to_orig: (0..prob.num_vars()).collect(),
            fixed_values: vec![None; prob.num_vars()],
            postsolve_ops: Vec::new(),
        };
        for u in ub.iter_mut().take(6) {
            *u = 1.0;
        }
        let mut lp_primal = vec![0.0; prob.num_vars()];
        lp_primal[6] = 0.5;
        lp_primal[7] = 0.5;
        lp_primal[8 + 60] = 5.0;
        let toggles = SolverToggles::default();
        let req = SubMipReq {
            orig_problem: prob,
            reduced: prob,
            map: &map,
            cur_lb: &lb,
            cur_ub: &ub,
            lp_primal: &lp_primal,
            lp_reduced_costs: None,
            max_nodes: 30,
            budget: Budget::deterministic(Some(30), Some(1_000)),
            seed: 42,
            toggles: &toggles,
        };
        let mut iters = 0u64;
        let mut tel = LpTelemetry::default();
        let res = try_rens_submip(&req, &mut iters, &mut tel);
        assert!(res.is_some(), "compact RENS must solve VUB sub-MIP");
        assert!(iters <= 1_000);
        if let Some((obj, sol)) = res {
            assert_eq!(verify_original_solution(prob, &sol), Some(obj));
        }
    }

    fn make_large_budget_mip() -> MipProblem {
        let mut vars: Vec<Variable> = (0..120)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -f64::from(j % 7 + 1),
            })
            .collect();
        let pad = Variable {
            name: "pad".into(),
            var_type: VarType::Continuous,
            lb: 0.0,
            ub: 0.0,
            obj: 0.0,
        };
        vars.resize(80_120, pad);

        let mut rows = Vec::new();
        for r in 0..8 {
            let cols: Vec<ColIdx> = (96..120).map(|j| ColIdx(j as u32)).collect();
            let vals: Vec<f64> = (0..24)
                .map(|k| f64::from(((k * (r + 3) + r * 5) % 11) + 1))
                .collect();
            let rhs = vals.iter().sum::<f64>() * 0.45;
            rows.push(ConstraintRow {
                name: format!("knap_{r}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs,
                cols,
                vals,
            });
        }
        MipProblem::new(
            "large_budget_guard".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn large_parent_tight_budget_caps_share_and_skips_when_low() {
        let prob = make_large_budget_mip();
        let n = prob.num_vars();
        let map = PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: vec![None; n],
            postsolve_ops: Vec::new(),
        };
        let lb = vec![0.0; n];
        let mut ub = vec![0.0; n];
        for u in ub.iter_mut().take(120) {
            *u = 1.0;
        }
        let mut lp_primal = vec![0.0; n];
        for x in lp_primal.iter_mut().take(120).skip(96) {
            *x = 0.5;
        }
        let inc = vec![0.0; n];
        assert_eq!(verify_original_solution(&prob, &inc), Some(0.0));

        let toggles = SolverToggles::default();
        let req = SubMipReq {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            cur_lb: &lb,
            cur_ub: &ub,
            lp_primal: &lp_primal,
            lp_reduced_costs: None,
            max_nodes: 50,
            budget: Budget::deterministic(Some(50), Some(1_000)),
            seed: 42,
            toggles: &toggles,
        };

        let mut rens_iters = 0u64;
        let mut tel = LpTelemetry::default();
        let rens_res = try_rens_submip(&req, &mut rens_iters, &mut tel);
        assert!(
            rens_iters <= 250,
            "large-parent RENS must use <= 25% of remaining budget (250), used {rens_iters}"
        );
        if let Some((obj, sol)) = rens_res {
            assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
        }

        let mut rins_iters = 0u64;
        let mut tel = LpTelemetry::default();
        let rins_res = try_rins_submip(&req, &inc, &mut rins_iters, &mut tel);
        assert!(
            rins_iters <= 250,
            "large-parent RINS must use <= 25% of remaining budget (250), used {rins_iters}"
        );
        if let Some((obj, sol)) = rins_res {
            assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
        }

        let mut low_rens_iters = 204u64;
        let mut tel = LpTelemetry::default();
        assert!(try_rens_submip(&req, &mut low_rens_iters, &mut tel).is_none());
        assert_eq!(low_rens_iters, 204);

        let mut low_rins_iters = 204u64;
        let mut tel = LpTelemetry::default();
        assert!(try_rins_submip(&req, &inc, &mut low_rins_iters, &mut tel).is_none());
        assert_eq!(low_rins_iters, 204);
    }
}
