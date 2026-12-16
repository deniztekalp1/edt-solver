//! RENS/RINS/Local-Branching Sub-MIP heuristics and root/local reduced-cost bound fixing.

#[path = "submip_rins.rs"]
mod rins_relax;

pub(super) use rins_relax::{CompactSubMip, build_compact_rins_submip};

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::lp::{Basis, LpProblem, VarStatus};
use crate::paranoia::DebugSolution;
use crate::presolve::{PresolveMap, PresolveStatus, presolve_mip_with_options};
use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType};
use crate::search::heuristics::verify_original_solution;
use crate::search::types::{BoundChange, SearchConfig, is_objective_integral, to_min_obj};
use crate::search::{BOUND_TOL, run_branch_and_bound};
use crate::stats::LpTelemetry;
use crate::toggles::{Component, SolverToggles};
use crate::types::ExactLpDual;

const LB_MIN_GAP: f64 = 0.005;
const LB_MAX_VARS: usize = 10_000;
const LB_MAX_ROWS: usize = 6_000;
const LB_MAX_NNZ: usize = 100_000;
const LB_DENSE_BIN_THRESHOLD: usize = 2_500;
const LB_PRESOLVE_VAR_LIMIT: usize = 1_200;
const LB_DEFAULT_LP_ITER_CAP: u64 = 4_000;
const RINS_MAX_ORIG_VARS: usize = 80_000;
const RINS_MAX_ORIG_NNZ: usize = 300_000;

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
            VarStatus::AtLower if d > 1e-6 && lp.col_lb[j].is_finite() => {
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
            VarStatus::AtUpper if d < -1e-6 && lp.col_ub[j].is_finite() => {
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

    for j in 0..input.reduced.num_vars() {
        if !matches!(
            input.reduced.vars[j].var_type,
            VarType::Binary | VarType::Integer
        ) {
            continue;
        }
        let d = input.reduced_costs[j];
        match input.basis.var_status[j] {
            VarStatus::AtLower if d > 1e-6 && node_lb[j].is_finite() => {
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
            VarStatus::AtUpper if d < -1e-6 && node_ub[j].is_finite() => {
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

/// Shared parameters for node-capped Sub-MIP primal heuristics (RENS / RINS / Local Branching).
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
        toggles: req.toggles.clone(),
    };
    let sub_out = run_branch_and_bound(sub_prob, &sub_cfg, None, sub_budget, Vec::new(), None);
    *lp_iters += sub_out.lp_iters;
    lp_tel.merge(&sub_out.telemetry.lp);
    sub_out.solution
}

fn solve_submip_raw(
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
    );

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
    if n > RINS_MAX_ORIG_VARS || req.reduced.num_nnz() > RINS_MAX_ORIG_NNZ {
        return None;
    }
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
    let (compact, max_vars, max_rows) =
        rins_relax::build_rens_compact(req, &mut sub_lb, &mut sub_ub, int_cnt, &mut fixed_cnt)?;
    let large = compact.mip.num_vars() > 3_000;
    let mut sub_req = *req;
    if large {
        sub_req.max_nodes = sub_req.max_nodes.min(40);
    }
    let caps = SubMipCaps {
        max_vars,
        max_rows,
        local_lp_iter_cap: Some(if large { 4_500 } else { 6_000 }),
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
    if n > RINS_MAX_ORIG_VARS || req.reduced.num_nnz() > RINS_MAX_ORIG_NNZ {
        return None;
    }
    let (mut sub_lb, mut sub_ub) = (req.cur_lb.to_vec(), req.cur_ub.to_vec());
    let mut int_vars: Vec<(usize, f64, f64)> = Vec::new();
    for j in 0..n {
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
    if fixed_cnt * 10 < int_cnt * 3 {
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

    rins_relax::relax_overfixed_rins_binaries(
        req,
        inc_orig_sol,
        &int_vars,
        (&mut sub_lb, &mut sub_ub),
        &mut fixed_cnt,
    );

    if fixed_cnt * 5 < int_cnt || fixed_cnt + 2 > int_cnt {
        return None;
    }
    let free_ints = int_cnt.saturating_sub(fixed_cnt);
    let (max_vars, max_rows) = if free_ints <= 160 && fixed_cnt * 5 >= int_cnt {
        (14_000, 28_000)
    } else if free_ints <= 250 && fixed_cnt * 2 >= int_cnt {
        (12_000, 20_000)
    } else if free_ints <= 600 && fixed_cnt * 2 >= int_cnt {
        (8_000, 8_000)
    } else {
        (2_000, 3_000)
    };
    let compact =
        rins_relax::build_compact_rins_submip(req.reduced, &sub_lb, &sub_ub, max_vars, max_rows)?;
    let large = compact.mip.num_vars() > 4_000;
    let mut sub_req = *req;
    if large {
        sub_req.max_nodes = sub_req.max_nodes.min(30);
    }
    let caps = SubMipCaps {
        max_vars,
        max_rows,
        local_lp_iter_cap: Some(if large { 3_500 } else { 5_000 }),
        skip_presolve: large,
    };
    solve_compact_submip(&sub_req, &compact, caps, lp_iters, lp_tel)
}

/// Recombines two diverse verified incumbents `(x1_orig, x2_orig)` via a bounded compact sub-MIP
/// with low-reduced-cost neighborhood relaxation and a strict objective cutoff.
pub(super) fn try_elite_crossover_submip(
    req: &SubMipReq<'_>,
    pair: (&[f64], &[f64], f64),
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> Option<(f64, Vec<f64>)> {
    let (x1_orig, x2_orig, best_min_obj) = pair;
    if req.budget.remaining_secs() <= 0.02
        || req.budget.lp_iters_exceeded(*lp_iters)
        || req.reduced.num_vars() > RINS_MAX_ORIG_VARS
        || req.reduced.num_nnz() > RINS_MAX_ORIG_NNZ
    {
        return None;
    }
    let mut cb = crate::search::repair::prepare_crossover_bounds(req, x1_orig, x2_orig)?;
    rins_relax::relax_overfixed_rins_binaries(
        req,
        x1_orig,
        &cb.int_vars,
        (&mut cb.sub_lb, &mut cb.sub_ub),
        &mut cb.fixed_cnt,
    );
    if cb.fixed_cnt + 2 > cb.int_vars.len() {
        return None;
    }
    let mut compact =
        rins_relax::build_compact_rins_submip(req.reduced, &cb.sub_lb, &cb.sub_ub, 10_000, 14_000)?;
    if let Some(cut) = build_obj_cutoff_row(req.orig_problem, &compact.mip, best_min_obj) {
        compact.mip.rows.push(cut);
    }
    let mut sub_req = *req;
    sub_req.max_nodes = sub_req.max_nodes.min(60);
    let caps = SubMipCaps {
        max_vars: 10_000,
        max_rows: 14_001,
        local_lp_iter_cap: Some(3_500),
        skip_presolve: compact.mip.num_vars() > 3_000,
    };
    let (orig_obj, orig_sol) = solve_compact_submip(&sub_req, &compact, caps, lp_iters, lp_tel)?;
    (to_min_obj(req.orig_problem.obj_sense, orig_obj) < best_min_obj - 1e-7)
        .then_some((orig_obj, orig_sol))
}

/// Parameters for [`try_local_branching_submip`].
pub(super) struct LocalBranchingInput<'a> {
    pub(super) req: SubMipReq<'a>,
    pub(super) inc_orig_sol: &'a [f64],
    pub(super) best_min_obj: f64,
    pub(super) dual_min_bound: f64,
    pub(super) max_lp_iters: Option<u64>,
    pub(super) radius_bump: usize,
}

fn choose_lb_radius(free_bins: usize, num_rows: usize, gap: f64, radius_bump: usize) -> usize {
    if free_bins < 20 {
        let base = (free_bins / 2).max(2);
        return if radius_bump == 0 {
            base
        } else {
            (base + radius_bump).min((free_bins * 2) / 3).max(base)
        };
    }
    let base: usize = if free_bins <= 60 {
        10
    } else if free_bins <= 200 {
        12
    } else if free_bins <= 800 && num_rows <= 600 {
        16
    } else {
        12
    };
    let bumped = (if gap > 0.20 { base + 4 } else { base }).saturating_add(radius_bump);
    bumped.clamp(10, (free_bins / 2).clamp(10, 36))
}

fn build_obj_cutoff_row(
    orig_problem: &MipProblem,
    sub_mip: &MipProblem,
    best_min_obj: f64,
) -> Option<ConstraintRow> {
    let mut cols = Vec::new();
    let mut vals = Vec::new();
    for (j, var) in sub_mip.vars.iter().enumerate() {
        if !var.obj.is_finite() {
            return None;
        }
        if var.obj.abs() > 1e-12 {
            cols.push(ColIdx(j as u32));
            vals.push(var.obj);
        }
    }
    if cols.is_empty() || cols.len() > LB_MAX_VARS || !sub_mip.obj_offset.is_finite() {
        return None;
    }
    let delta = if is_objective_integral(orig_problem) {
        0.5
    } else {
        1e-5 * (1.0 + best_min_obj.abs())
    };
    match orig_problem.obj_sense {
        ObjSense::Minimize => {
            let rhs = (best_min_obj - delta) - sub_mip.obj_offset;
            rhs.is_finite().then_some(ConstraintRow {
                name: "_lb_obj_cutoff".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs,
                cols,
                vals,
            })
        }
        ObjSense::Maximize => {
            let lhs = (-best_min_obj + delta) - sub_mip.obj_offset;
            lhs.is_finite().then_some(ConstraintRow {
                name: "_lb_obj_cutoff".to_string(),
                sense: RowSense::Ge,
                lhs,
                rhs: f64::INFINITY,
                cols,
                vals,
            })
        }
    }
}

/// Deterministic Fischetti-Lodi Local Branching Sub-MIP heuristic.
///
/// Adds the binary Hamming neighborhood constraint
/// `sum_{j in B: x*_j=0} x_j + sum_{j in B: x*_j=1} (1 - x_j) <= k`
/// and a strict objective cutoff row, solving with tight node/time/LP-iter caps
/// and verifying every returned candidate in original space.
pub(super) fn try_local_branching_submip(
    input: &LocalBranchingInput<'_>,
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> Option<(f64, Vec<f64>)> {
    let req = &input.req;
    if !req.toggles.is_enabled(Component::LocalBranching)
        || req.budget.remaining_secs() <= 0.03
        || req.budget.lp_iters_exceeded(*lp_iters)
    {
        return None;
    }
    let gap = relative_gap(input.best_min_obj, input.dual_min_bound);
    if gap <= LB_MIN_GAP {
        return None;
    }
    let (n, m, nnz) = (
        req.reduced.num_vars(),
        req.reduced.num_rows(),
        req.reduced.num_nnz(),
    );
    if n == 0 || n > LB_MAX_VARS || m > LB_MAX_ROWS || nnz > LB_MAX_NNZ {
        return None;
    }
    let (mut lb_cols, mut lb_vals, mut ones_cnt) = (Vec::new(), Vec::new(), 0usize);
    for j in 0..n {
        if req.reduced.vars[j].var_type != VarType::Binary
            || (req.cur_ub[j] - req.cur_lb[j]) <= BOUND_TOL
            || req.cur_lb[j] > BOUND_TOL
            || req.cur_ub[j] < 1.0 - BOUND_TOL
        {
            continue;
        }
        lb_cols.push(ColIdx(j as u32));
        if input.inc_orig_sol[req.map.reduced_to_orig[j]].round() >= 0.5 {
            lb_vals.push(-1.0);
            ones_cnt += 1;
        } else {
            lb_vals.push(1.0);
        }
    }
    let free_bins = lb_cols.len();
    if !(4..=8_000).contains(&free_bins)
        || (free_bins > LB_DENSE_BIN_THRESHOLD && m > 500 && nnz > m.saturating_mul(50))
    {
        return None;
    }

    let radius = choose_lb_radius(free_bins, m, gap, input.radius_bump);
    let mut sub_mip = req.reduced.clone();
    for j in 0..n {
        sub_mip.vars[j].lb = req.cur_lb[j];
        sub_mip.vars[j].ub = req.cur_ub[j];
    }
    sub_mip.rows.push(ConstraintRow {
        name: "_lb_hamming".to_string(),
        sense: RowSense::Le,
        lhs: f64::NEG_INFINITY,
        rhs: (radius as f64) - (ones_cnt as f64),
        cols: lb_cols,
        vals: lb_vals,
    });
    if let Some(cut_row) = build_obj_cutoff_row(req.orig_problem, &sub_mip, input.best_min_obj) {
        sub_mip.rows.push(cut_row);
    }

    let skip_presolve = n > LB_PRESOLVE_VAR_LIMIT;
    let caps = SubMipCaps {
        max_vars: LB_MAX_VARS,
        max_rows: LB_MAX_ROWS + 2,
        local_lp_iter_cap: Some(input.max_lp_iters.unwrap_or(LB_DEFAULT_LP_ITER_CAP)),
        skip_presolve,
    };
    let (orig_obj, orig_sol) = solve_submip_raw(req, &sub_mip, caps, lp_iters, lp_tel)
        .map(|s| req.map.unmap_solution(&s))
        .and_then(|o| verify_original_solution(req.orig_problem, &o).map(|obj| (obj, o)))?;
    (to_min_obj(req.orig_problem.obj_sense, orig_obj) < input.best_min_obj - 1e-7)
        .then_some((orig_obj, orig_sol))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::Variable;

    fn make_lb_test_mip() -> MipProblem {
        // Knapsack-like binary MIP with 12 variables:
        //   min sum c_j x_j  s.t.  sum w_j x_j >= 10
        // Initial incumbent turns on expensive items (obj = 24),
        // while swapping <= 6 binaries reaches much cheaper verified feasible solutions.
        let costs = [8.0, 8.0, 8.0, 2.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0];
        let weights = [4.0, 3.0, 3.0, 2.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0];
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
                name: "demand".to_string(),
                sense: RowSense::Ge,
                lhs: 10.0,
                rhs: f64::INFINITY,
                cols: (0..weights.len()).map(|j| ColIdx(j as u32)).collect(),
                vals: weights.to_vec(),
            },
            ConstraintRow {
                name: "card".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 5.0,
                cols: (0..weights.len()).map(|j| ColIdx(j as u32)).collect(),
                vals: vec![1.0; weights.len()],
            },
        ];
        MipProblem::new(
            "lb_test".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn local_branching_submip_improves_open_gap_incumbent_and_skips_closed_gap() {
        let prob = make_lb_test_mip();
        let map = PresolveMap {
            orig_num_vars: prob.num_vars(),
            reduced_to_orig: (0..prob.num_vars()).collect(),
            fixed_values: vec![None; prob.num_vars()],
            postsolve_ops: Vec::new(),
        };
        let lb = vec![0.0; prob.num_vars()];
        let ub = vec![1.0; prob.num_vars()];
        let lp_primal = vec![0.0; prob.num_vars()];
        // Suboptimal verified incumbent: x0=1, x1=1, x2=1 (weight=10, obj=24).
        let init_inc = vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(verify_original_solution(&prob, &init_inc), Some(24.0));

        let toggles = SolverToggles::default();
        // When gap <= 0.5% (e.g. dual = 23.95), local branching must not trigger.
        let closed_in = LocalBranchingInput {
            req: SubMipReq {
                orig_problem: &prob,
                reduced: &prob,
                map: &map,
                cur_lb: &lb,
                cur_ub: &ub,
                lp_primal: &lp_primal,
                lp_reduced_costs: None,
                max_nodes: 40,
                budget: Budget::deterministic(Some(40), Some(1_000)),
                seed: 42,
                toggles: &toggles,
            },
            inc_orig_sol: &init_inc,
            best_min_obj: 24.0,
            dual_min_bound: 23.95,
            max_lp_iters: Some(1_000),
            radius_bump: 0,
        };
        let mut closed_iters = 0u64;
        let mut closed_tel = LpTelemetry::default();
        assert!(
            try_local_branching_submip(&closed_in, &mut closed_iters, &mut closed_tel).is_none()
        );
        assert_eq!(closed_iters, 0);

        // When gap > 0.5% (dual = 10.0), local branching must find a strictly better verified
        // solution within Hamming radius k=6 and strictly respect the deterministic LP iter cap.
        let open_in = LocalBranchingInput {
            req: SubMipReq {
                orig_problem: &prob,
                reduced: &prob,
                map: &map,
                cur_lb: &lb,
                cur_ub: &ub,
                lp_primal: &lp_primal,
                lp_reduced_costs: None,
                max_nodes: 40,
                budget: Budget::deterministic(Some(40), Some(1_000)),
                seed: 42,
                toggles: &toggles,
            },
            inc_orig_sol: &init_inc,
            best_min_obj: 24.0,
            dual_min_bound: 10.0,
            max_lp_iters: Some(1_000),
            radius_bump: 0,
        };
        let mut iters_a = 0u64;
        let mut tel_a = LpTelemetry::default();
        let res_a = try_local_branching_submip(&open_in, &mut iters_a, &mut tel_a);
        let mut iters_b = 0u64;
        let mut tel_b = LpTelemetry::default();
        let res_b = try_local_branching_submip(&open_in, &mut iters_b, &mut tel_b);

        assert_eq!(res_a, res_b, "local branching must be deterministic");
        assert!(iters_a <= 1_000, "LP iter budget must never be exceeded");
        assert!(
            res_a.is_some(),
            "local branching must improve open-gap incumbent"
        );
        if let Some((obj, sol)) = res_a {
            assert!(obj < 24.0 - 1e-6, "expected strict improvement, got {obj}");
            assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
            let hamming: usize = init_inc
                .iter()
                .zip(sol.iter())
                .filter(|&(&a, &b)| (a - b).abs() > 0.5)
                .count();
            assert!(
                hamming <= 6,
                "solution exceeded Hamming radius 6: {hamming}"
            );
        }
    }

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
        let prob = make_vub_compact_mip();
        let lb = vec![0.0; 88];
        let mut ub = vec![10.0; 88];
        for u in ub.iter_mut().take(8) {
            *u = 1.0;
        }
        // Fix y_0..y_5 = 0.
        for u in ub.iter_mut().take(6) {
            *u = 0.0;
        }
        let compact = rins_relax::build_compact_rins_submip(&prob, &lb, &ub, 25, 25);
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
        let mut lp_primal = vec![0.0; 88];
        lp_primal[6] = 0.5;
        lp_primal[7] = 0.5;
        lp_primal[8 + 60] = 5.0;
        let toggles = SolverToggles::default();
        let req = SubMipReq {
            orig_problem: &prob,
            reduced: &prob,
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
            assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
        }
    }
}
