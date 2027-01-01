//! RENS/RINS Sub-MIP heuristics and root/local reduced-cost bound fixing.

#[path = "submip_lns.rs"]
mod lns;

use crate::budget::Budget;
use crate::lp::{Basis, LpSolution, VarStatus};
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, ObjSense, VarType};
use crate::search::leaf::{
    debug_sol_in_node, paranoia_assert_node_not_pruned, paranoia_check_node_bounds,
};
use crate::search::types::BoundChange;
use crate::search::{BOUND_TOL, LoopControl, TreeEnv, TreeState};
use crate::stats::{HeurOutcome, LpTelemetry};
use crate::toggles::SolverToggles;
use crate::types::ExactLpDual;
use lns::{CompactPropBudget, build_compact_rins_submip_budgeted, precheck_submip};

pub(super) use crate::search::heur_schedule::{
    SubMipOutcome, budget_skip_outcome, fixing_rate_pct, solve_compact_submip,
};

pub(super) use lns::{
    CompactSubMip, build_compact_rins_submip, effective_submip_limits, try_crossover_submip,
};

const STANDARD_MAX_VARS: usize = 80_000;
pub(super) const MAX_COMPACT_NNZ: usize = 400_000;
const MAX_SCAN_WORK: usize = 2_500_000;
const LARGE_PARENT_MIN_FIXED_PCT: usize = 70;
const SMALL_FREE_INT_CAP: usize = 250;
const TINY_FREE_INT_CAP: usize = 150;
const LARGE_PARENT_PROP_PASSES: usize = 2;
const LARGE_PARENT_PROP_ENTRY_BUDGET: usize = 2_000_000;
const LARGE_PARENT_MAX_LP_ITERS: u64 = 8_000;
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
    let free_ints = int_n.saturating_sub(fix_n);
    free_ints <= max_v
        && (fix_n * 100 >= int_n * LARGE_PARENT_MIN_FIXED_PCT
            || (free_ints <= SMALL_FREE_INT_CAP && fix_n >= 2))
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

/// Applies node-level local reduced-cost fixing on `[st.buf.node_lb, st.buf.node_ub]`.
pub(super) fn try_serial_local_rc_fix(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    lp_sol: &LpSolution,
    extra_changes: &mut Vec<BoundChange>,
    dbg_in_node: bool,
) -> Option<LoopControl> {
    let best_min = st.inc.min_obj()?;
    let exact_dual = lp_sol.safe_dual_bound?;
    let rc_in = RcFixInput {
        reduced: &st.model.reduced,
        reduced_costs: &lp_sol.reduced_costs,
        basis: &lp_sol.basis,
        exact_dual,
        orig_sense: env.orig_problem.obj_sense,
        inc_min_obj: best_min,
    };
    if !apply_local_reduced_cost_fixing(
        &rc_in,
        &mut st.buf.node_lb,
        &mut st.buf.node_ub,
        extra_changes,
    ) {
        let still_better = debug_sol_in_node(
            env.debug_sol,
            env.orig_problem,
            &st.model.map.reduced_to_orig,
            st.inc.primal_bound(),
            (&st.model.root_lb, &st.model.root_ub),
        );
        paranoia_assert_node_not_pruned(dbg_in_node && still_better, "node_local_rc_infeas");
        st.metrics
            .telemetry
            .search
            .record_bound_prune(crate::stats::BoundPruneSite::Other, 1);
        if !st.maybe_propagate_global_units() {
            st.ctrl.open_nodes.clear();
            st.exec.plunge_mut().active_node = None;
            return Some(LoopControl::Break);
        }
        st.exec.plunge_mut().steps = 0;
        return Some(LoopControl::Continue);
    }
    paranoia_check_node_bounds(
        dbg_in_node,
        env.debug_sol,
        env.orig_problem,
        &st.model.map.reduced_to_orig,
        st.inc.primal_bound(),
        (&st.buf.node_lb, &st.buf.node_ub),
        "node_local_rc_fix",
    );
    None
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SubMipBudgetMode {
    Standard,
    Expanded,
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
    pub(super) max_lp_iters: Option<u64>,
    pub(super) budget_mode: SubMipBudgetMode,
    pub(super) budget: Budget,
    pub(super) seed: u64,
    pub(super) toggles: &'a SolverToggles,
    pub(super) root_lp_iters: u64,
    pub(super) primal_cutoff: Option<f64>,
}

#[derive(Clone, Copy)]
pub(super) struct SubMipCaps {
    pub(super) max_vars: usize,
    pub(super) max_rows: usize,
    pub(super) local_lp_iter_cap: Option<u64>,
}

pub(super) fn rens_caps(int_cnt: usize, fixed_cnt: usize) -> (usize, usize) {
    let free_ints = int_cnt.saturating_sub(fixed_cnt);
    if free_ints <= TINY_FREE_INT_CAP && fixed_cnt * 100 >= int_cnt * 35 {
        (150_000, 100_000)
    } else if free_ints <= SMALL_FREE_INT_CAP && fixed_cnt * 100 >= int_cnt * 35 {
        (60_000, 90_000)
    } else if fixed_cnt * 100 >= int_cnt * 60 {
        (12_000, 14_000)
    } else if fixed_cnt * 2 >= int_cnt {
        (3_000, 4_000)
    } else {
        (1_200, 2_500)
    }
}

pub(super) fn rins_caps(int_cnt: usize, fixed_cnt: usize) -> (usize, usize) {
    let free_ints = int_cnt.saturating_sub(fixed_cnt);
    if free_ints <= TINY_FREE_INT_CAP && fixed_cnt * 5 >= int_cnt {
        (150_000, 100_000)
    } else if free_ints <= SMALL_FREE_INT_CAP && fixed_cnt * 5 >= int_cnt {
        (60_000, 90_000)
    } else if free_ints <= 800 && fixed_cnt * 2 >= int_cnt {
        (35_000, 50_000)
    } else if fixed_cnt * 100 >= int_cnt * 60 {
        (20_000, 30_000)
    } else {
        (4_000, 6_000)
    }
}

pub(super) fn compact_submip_for_parent(
    reduced: &MipProblem,
    lb: &[f64],
    ub: &[f64],
    max_vars: usize,
    max_rows: usize,
    large_parent: bool,
) -> Result<CompactSubMip, HeurOutcome> {
    if large_parent {
        build_compact_rins_submip_budgeted(
            reduced,
            lb,
            ub,
            max_vars,
            max_rows,
            LARGE_PARENT_PROP_BUDGET,
        )
    } else {
        build_compact_rins_submip(reduced, lb, ub, max_vars, max_rows)
    }
}

fn build_rens_compact_budgeted(
    req: &SubMipReq<'_>,
    bounds: (&mut [f64], &mut [f64]),
    int_cnt: usize,
    fixed_cnt: &mut usize,
    large_parent: bool,
) -> Result<(CompactSubMip, usize, usize), HeurOutcome> {
    let (sub_lb, sub_ub) = bounds;
    let (mv, mr) = rens_caps(int_cnt, *fixed_cnt);
    let compact = compact_submip_for_parent(req.reduced, sub_lb, sub_ub, mv, mr, large_parent);
    if !large_parent && (compact.is_err() || *fixed_cnt * 100 > int_cnt * 85) {
        let stages: &[(usize, usize)] = if req.reduced.num_vars() <= 4_000 {
            &[(30, 320), (55, 650)]
        } else {
            &[(30, 320)]
        };
        let mut last_err = compact.as_ref().err().copied();
        for &(pct, max_free) in stages {
            if relax_overfixed_rens_binaries(req, (sub_lb, sub_ub), fixed_cnt, pct, max_free) == 0 {
                continue;
            }
            let (rv, rr) = rens_caps(int_cnt, *fixed_cnt);
            match build_compact_rins_submip(req.reduced, sub_lb, sub_ub, rv, rr) {
                Ok(c) => return Ok((c, rv, rr)),
                Err(e) => last_err = Some(e),
            }
        }
        if let Err(orig_e) = compact {
            return Err(last_err.unwrap_or(orig_e));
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

fn collect_rens_bounds(req: &SubMipReq<'_>, n: usize) -> (Vec<f64>, Vec<f64>, usize, usize) {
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
    (sub_lb, sub_ub, fixed_cnt, int_cnt)
}

pub(super) fn try_rens_submip(
    req: &SubMipReq<'_>,
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> SubMipOutcome {
    let (n, large_parent, lp_cap_override) = match precheck_submip(req, *lp_iters) {
        Ok(v) => v,
        Err(skip) => return skip,
    };
    let (mut sub_lb, mut sub_ub, mut fixed_cnt, int_cnt) = collect_rens_bounds(req, n);

    if int_cnt < 2 || fixed_cnt >= int_cnt || fixed_cnt * 100 < int_cnt * 35 {
        return SubMipOutcome::skipped(
            HeurOutcome::SkippedNoDisagreement,
            fixing_rate_pct(fixed_cnt, int_cnt),
        );
    }
    if large_parent
        && !large_parent_passes_screen(int_cnt, fixed_cnt, rens_caps(int_cnt, fixed_cnt).0)
    {
        return SubMipOutcome::skipped(
            HeurOutcome::CompactCapExceeded,
            fixing_rate_pct(fixed_cnt, int_cnt),
        );
    }
    let orig_fixed_cnt = fixed_cnt;
    let orig_bounds = (!large_parent).then(|| (sub_lb.clone(), sub_ub.clone()));
    let (compact, max_vars, max_rows) = match build_rens_compact_budgeted(
        req,
        (&mut sub_lb, &mut sub_ub),
        int_cnt,
        &mut fixed_cnt,
        large_parent,
    ) {
        Ok(built) => built,
        Err(HeurOutcome::Infeasible) if !large_parent => {
            if let Some((mut retry_lb, mut retry_ub)) = orig_bounds {
                let mut retry_fixed = orig_fixed_cnt;
                let (_, fallback_lp) =
                    lns::effective_submip_limits(req, 0, 0, lp_cap_override, true);
                if let Some(retried) = lns::retry_infeasible_rens(
                    req,
                    (&mut retry_lb, &mut retry_ub),
                    (int_cnt, orig_fixed_cnt),
                    &mut retry_fixed,
                    fallback_lp,
                    lp_iters,
                    lp_tel,
                ) {
                    return retried;
                }
            }
            return SubMipOutcome::skipped(
                HeurOutcome::Infeasible,
                fixing_rate_pct(orig_fixed_cnt, int_cnt),
            );
        }
        Err(outcome) => {
            return SubMipOutcome::skipped(outcome, fixing_rate_pct(fixed_cnt, int_cnt));
        }
    };
    let fix_pct = fixing_rate_pct(fixed_cnt, int_cnt);
    let mut sub_req = *req;
    let (eff_nodes, local_lp_cap) = lns::effective_submip_limits(
        req,
        compact.mip.num_vars(),
        compact.mip.num_nnz(),
        lp_cap_override,
        true,
    );
    sub_req.max_nodes = eff_nodes;
    let caps = SubMipCaps {
        max_vars,
        max_rows,
        local_lp_iter_cap: Some(local_lp_cap),
    };
    let before_iters = *lp_iters;
    let first = solve_compact_submip(&sub_req, &compact, caps, fix_pct, lp_iters, lp_tel);
    let first_iters = lp_iters.saturating_sub(before_iters);
    if first.outcome == HeurOutcome::Infeasible
        && !large_parent
        && first_iters <= local_lp_cap / 2
        && let Some(retried) = lns::retry_infeasible_rens(
            req,
            (&mut sub_lb, &mut sub_ub),
            (int_cnt, orig_fixed_cnt),
            &mut fixed_cnt,
            local_lp_cap.saturating_sub(first_iters),
            lp_iters,
            lp_tel,
        )
    {
        return retried;
    }
    first
}

#[derive(Clone, Copy)]
struct RinsFixPolicy {
    large_parent: bool,
    target_fix_pct: Option<f64>,
    allow_unfix_wider: bool,
    diversify_streak: u8,
}

fn apply_rins_fixing(
    req: &SubMipReq<'_>,
    inc_orig_sol: &[f64],
    int_vars: &mut [(usize, f64, f64)],
    bounds: (&mut [f64], &mut [f64]),
    policy: RinsFixPolicy,
) -> usize {
    let (sub_lb, sub_ub) = bounds;
    let int_cnt = int_vars.len();
    let mut fixed_cnt = 0usize;
    for &(j, inc_val, diff) in int_vars.iter() {
        if diff <= 1e-4 {
            (sub_lb[j], sub_ub[j]) = (inc_val, inc_val);
            fixed_cnt += 1;
        }
    }
    if let Some(target) = policy.target_fix_pct {
        let cur_pct = (fixed_cnt as f64) * 100.0 / (int_cnt as f64);
        if cur_pct < target - 3.0 {
            int_vars.sort_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
            let min_free = if int_cnt >= 6 { 4 } else { 2 };
            let target_fixed = (((int_cnt as f64) * target / 100.0).round() as usize)
                .min(int_cnt.saturating_sub(min_free));
            for &(j, inc_val, diff) in int_vars.iter() {
                if fixed_cnt >= target_fixed || diff > 0.48 {
                    break;
                }
                if (sub_ub[j] - sub_lb[j]) > BOUND_TOL {
                    (sub_lb[j], sub_ub[j]) = (inc_val, inc_val);
                    fixed_cnt += 1;
                }
            }
        } else if cur_pct > target + 3.0 && !policy.large_parent && policy.allow_unfix_wider {
            let target_free_pct = (100.0 - target).clamp(8.0, 70.0);
            relax_rins_binaries_to_free_pct(
                req,
                inc_orig_sol,
                int_vars,
                (sub_lb, sub_ub),
                &mut fixed_cnt,
                Some(target_free_pct),
                policy.diversify_streak,
            );
        }
    } else {
        if !policy.large_parent && fixed_cnt * 10 < int_cnt * 3 {
            int_vars.sort_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
            let target_fix = (int_cnt / 2).min(int_cnt.saturating_sub(2));
            for &(j, inc_val, diff) in int_vars.iter() {
                if fixed_cnt >= target_fix || diff > 0.15 {
                    break;
                }
                if (sub_ub[j] - sub_lb[j]) > BOUND_TOL {
                    (sub_lb[j], sub_ub[j]) = (inc_val, inc_val);
                    fixed_cnt += 1;
                }
            }
        }
        if !policy.large_parent {
            relax_rins_binaries_to_free_pct(
                req,
                inc_orig_sol,
                int_vars,
                (sub_lb, sub_ub),
                &mut fixed_cnt,
                None,
                policy.diversify_streak,
            );
        }
    }
    fixed_cnt
}

pub(super) fn try_rins_submip_with_target(
    req: &SubMipReq<'_>,
    inc_orig_sol: &[f64],
    target_fix_pct: Option<f64>,
    allow_unfix_wider: bool,
    diversify_streak: u8,
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> SubMipOutcome {
    let (_n, large_parent, lp_cap_override) = match precheck_submip(req, *lp_iters) {
        Ok(v) => v,
        Err(skip) => return skip,
    };
    let (mut sub_lb, mut sub_ub) = (req.cur_lb.to_vec(), req.cur_ub.to_vec());
    let mut int_vars = collect_rins_int_vars(req, inc_orig_sol);
    let int_cnt = int_vars.len();
    if int_cnt < 4 {
        return SubMipOutcome::skipped(HeurOutcome::SkippedNoDisagreement, None);
    }
    let fixed_cnt = apply_rins_fixing(
        req,
        inc_orig_sol,
        &mut int_vars,
        (&mut sub_lb, &mut sub_ub),
        RinsFixPolicy {
            large_parent,
            target_fix_pct,
            allow_unfix_wider,
            diversify_streak,
        },
    );
    let fix_pct = fixing_rate_pct(fixed_cnt, int_cnt);
    if large_parent
        && !large_parent_passes_screen(int_cnt, fixed_cnt, rins_caps(int_cnt, fixed_cnt).0)
    {
        return SubMipOutcome::skipped(HeurOutcome::CompactCapExceeded, fix_pct);
    }
    if fixed_cnt * 5 < int_cnt || fixed_cnt + 2 > int_cnt {
        return SubMipOutcome::skipped(HeurOutcome::SkippedNoDisagreement, fix_pct);
    }
    let (max_vars, max_rows) = rins_caps(int_cnt, fixed_cnt);
    let compact = match compact_submip_for_parent(
        req.reduced,
        &sub_lb,
        &sub_ub,
        max_vars,
        max_rows,
        large_parent,
    ) {
        Ok(c) => c,
        Err(outcome) => return SubMipOutcome::skipped(outcome, fix_pct),
    };
    let mut sub_req = *req;
    let (eff_nodes, local_lp_cap) = lns::effective_submip_limits(
        req,
        compact.mip.num_vars(),
        compact.mip.num_nnz(),
        lp_cap_override,
        false,
    );
    sub_req.max_nodes = eff_nodes;
    let caps = SubMipCaps {
        max_vars,
        max_rows,
        local_lp_iter_cap: Some(local_lp_cap),
    };
    solve_compact_submip(&sub_req, &compact, caps, fix_pct, lp_iters, lp_tel)
}

/// Node-capped Sub-MIP Relaxation Induced Neighborhood Search (RINS) with relaxed unfixing.
pub(super) fn try_rins_submip(
    req: &SubMipReq<'_>,
    inc_orig_sol: &[f64],
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> SubMipOutcome {
    try_rins_submip_with_target(req, inc_orig_sol, None, false, 0, lp_iters, lp_tel)
}

const RINS_MAX_UNFIXED_BINS: usize = 350;
const RINS_ADAPTIVE_MAX_UNFIXED_BINS: usize = 1_500;
const RINS_WIDENED_MAX_UNFIXED_BINS: usize = 2_000;
const RINS_DIVERSIFY_MIN_STREAK: u8 = 3;

pub(super) fn unfix_top_scored(
    mut scored: Vec<(usize, f64, u64)>,
    need_unfix: usize,
    req: &SubMipReq<'_>,
    bounds: (&mut [f64], &mut [f64]),
    fixed_cnt: &mut usize,
) -> usize {
    let (lb, ub) = bounds;
    scored.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.0.cmp(&b.0))
    });
    let mut unfixed = 0usize;
    for &(j, _, _) in scored.iter().take(need_unfix) {
        (lb[j], ub[j]) = (req.cur_lb[j], req.cur_ub[j]);
        *fixed_cnt = fixed_cnt.saturating_sub(1);
        unfixed += 1;
    }
    unfixed
}

#[inline]
pub(super) fn det_tie_hash(seed: u64, col: usize) -> u64 {
    let mut z = seed
        .wrapping_add((col as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB)
}

#[inline]
pub(super) fn rc_release_term(rc: Option<&[f64]>, col: usize, max_rc: f64, coupled: bool) -> f64 {
    let Some(rcs) = rc else { return 0.0 };
    if max_rc <= 1e-9 || col >= rcs.len() || !rcs[col].is_finite() {
        return 0.0;
    }
    let norm = (rcs[col].abs() / max_rc).clamp(0.0, 1.0);
    let low_bonus = 4.0 / (1.0 + 4.0 * norm);
    let high_pen = if !coupled && norm > 0.25 {
        3.0 * norm
    } else {
        0.0
    };
    low_bonus - high_pen
}

pub(super) fn max_finite_rc(rc: Option<&[f64]>, cols: impl Iterator<Item = usize>) -> f64 {
    let Some(rcs) = rc else { return 0.0 };
    cols.fold(0.0_f64, |acc, j| {
        if j < rcs.len() && rcs[j].is_finite() {
            acc.max(rcs[j].abs())
        } else {
            acc
        }
    })
}

fn compute_rins_row_scores(
    req: &SubMipReq<'_>,
    inc_orig_sol: &[f64],
    is_dis: &[bool],
    is_fb: &[bool],
) -> Vec<f64> {
    let mut row_score = vec![0.0_f64; req.reduced.num_vars()];
    for row in &req.reduced.rows {
        let (mut act, mut has_dis) = (0.0_f64, false);
        for (&col, &a) in row.cols.iter().zip(row.vals.iter()) {
            let c = col.as_usize();
            act += a * inc_orig_sol[req.map.reduced_to_orig[c]];
            has_dis |= is_dis[c];
        }
        let tight = (row.lhs.is_finite() && (act - row.lhs).abs() <= 1e-5)
            || (row.rhs.is_finite() && (row.rhs - act).abs() <= 1e-5);
        let w = match (tight, has_dis) {
            (true, true) => 6.0,
            (false, true) => 2.0,
            (true, false) => 0.5,
            (false, false) => continue,
        };
        for &col in &row.cols {
            let c = col.as_usize();
            if is_fb[c] {
                row_score[c] = (row_score[c] + w).min(48.0);
            }
        }
    }
    row_score
}

pub(super) fn relax_rins_binaries_to_free_pct(
    req: &SubMipReq<'_>,
    inc_orig_sol: &[f64],
    int_vars: &[(usize, f64, f64)],
    bounds: (&mut [f64], &mut [f64]),
    fixed_cnt: &mut usize,
    target_free_pct: Option<f64>,
    diversify_streak: u8,
) -> usize {
    let (lb, ub) = bounds;
    let n = req.reduced.num_vars();
    let (mut is_dis, mut is_fb, mut bin_cnt) = (vec![false; n], vec![false; n], 0usize);
    let mut fixed_bins: Vec<(usize, f64, f64)> = Vec::new();
    for &(j, inc_val, diff) in int_vars {
        let fixed_now = (ub[j] - lb[j]) <= BOUND_TOL;
        is_dis[j] = !fixed_now && diff > 1e-4;
        if req.reduced.vars[j].var_type == VarType::Binary {
            bin_cnt += 1;
            if fixed_now {
                is_fb[j] = true;
                fixed_bins.push((j, inc_val, diff));
            }
        }
    }
    let raw_target_free = if let Some(pct) = target_free_pct {
        if bin_cnt < 4 || fixed_bins.is_empty() {
            return 0;
        }
        (((bin_cnt as f64) * pct / 100.0).round() as usize).max(2)
    } else {
        if bin_cnt < 6 || fixed_bins.len() * 100 <= bin_cnt * 85 {
            return 0;
        }
        let min_free = (bin_cnt * 25).div_ceil(100).max(4);
        let max_free = ((bin_cnt * 65) / 100).max(min_free);
        ((bin_cnt * 35) / 100).clamp(min_free, max_free)
    };
    let max_unfix = if target_free_pct.is_some() {
        if diversify_streak >= RINS_DIVERSIFY_MIN_STREAK {
            RINS_WIDENED_MAX_UNFIXED_BINS
        } else {
            RINS_ADAPTIVE_MAX_UNFIXED_BINS
        }
    } else if n > 10_000 {
        450
    } else {
        RINS_MAX_UNFIXED_BINS
    };
    let target_free = raw_target_free
        .min(max_unfix)
        .min(bin_cnt.saturating_sub(2));
    let need_unfix = target_free.saturating_sub(bin_cnt.saturating_sub(fixed_bins.len()));
    if need_unfix == 0 {
        return 0;
    }

    let row_score = compute_rins_row_scores(req, inc_orig_sol, &is_dis, &is_fb);
    let sign = match req.orig_problem.obj_sense {
        ObjSense::Minimize => 1.0,
        ObjSense::Maximize => -1.0,
    };
    let max_obj = fixed_bins.iter().fold(1.0_f64, |acc, &(j, _, _)| {
        acc.max(req.reduced.vars[j].obj.abs())
    });
    let max_rc = max_finite_rc(req.lp_reduced_costs, fixed_bins.iter().map(|&(j, _, _)| j));
    let base_jit_w = if max_rc > 1e-9 { 0.35 } else { 1.5 };
    let (jit_w, row_weight, div_seed) = if diversify_streak >= RINS_DIVERSIFY_MIN_STREAK {
        (
            24.0_f64.max(base_jit_w),
            0.25,
            req.seed
                .wrapping_add(u64::from(diversify_streak).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        )
    } else {
        (base_jit_w, 1.0, req.seed)
    };
    let scored: Vec<(usize, f64, u64)> = fixed_bins
        .into_iter()
        .map(|(j, inc_val, diff)| {
            let c = sign * req.reduced.vars[j].obj;
            let obj_b = if (c > 1e-12 && inc_val > 0.5) || (c < -1e-12 && inc_val < 0.5) {
                2.0 + c.abs() / max_obj
            } else if c.abs() > 1e-12 {
                1.0 + 0.5 * (c.abs() / max_obj)
            } else {
                0.0
            };
            let rc_b = rc_release_term(req.lp_reduced_costs, j, max_rc, row_score[j] >= 4.0);
            let h = det_tie_hash(div_seed, j);
            let jitter = jit_w * ((h & 1023) as f64 / 1024.0);
            (
                j,
                row_weight * row_score[j] + obj_b + rc_b + 0.25 * diff + jitter,
                h,
            )
        })
        .collect();
    unfix_top_scored(scored, need_unfix, req, (lb, ub), fixed_cnt)
}

/// Unfixes a prioritized subset of RENS-fixed binaries when fixing all LP-integral
/// binaries over-constrains the sub-MIP (common on set-partitioning / scheduling MIPs).
pub(super) fn relax_overfixed_rens_binaries(
    req: &SubMipReq<'_>,
    bounds: (&mut [f64], &mut [f64]),
    fixed_cnt: &mut usize,
    target_pct: usize,
    max_free: usize,
) -> usize {
    let (lb, ub) = bounds;
    let n = req.reduced.num_vars();
    let (mut is_frac, mut is_rens_fixed) = (vec![false; n], vec![false; n]);
    let (mut rens_fixed_bins, mut bin_cnt) = (Vec::new(), 0usize);

    for j in 0..n {
        if !matches!(
            req.reduced.vars[j].var_type,
            VarType::Binary | VarType::Integer
        ) {
            continue;
        }
        let x = req.lp_primal[j];
        if (x - x.round()).abs() > 1e-6 {
            is_frac[j] = true;
        }
        if req.reduced.vars[j].var_type == VarType::Binary
            && (req.cur_ub[j] - req.cur_lb[j]) > BOUND_TOL
        {
            bin_cnt += 1;
            if (ub[j] - lb[j]) <= BOUND_TOL {
                is_rens_fixed[j] = true;
                rens_fixed_bins.push(j);
            }
        }
    }
    if bin_cnt < 6 || rens_fixed_bins.is_empty() {
        return 0;
    }

    let cur_free = bin_cnt.saturating_sub(rens_fixed_bins.len());
    let target_free = ((bin_cnt * target_pct) / 100)
        .clamp(24, max_free)
        .min(bin_cnt.saturating_sub(2));
    let need_unfix = target_free.saturating_sub(cur_free);
    if need_unfix == 0 {
        return 0;
    }

    let mut row_score = vec![0.0_f64; n];
    for row in &req.reduced.rows {
        let has_frac = row.cols.iter().any(|c| is_frac[c.as_usize()]);
        if !has_frac {
            continue;
        }
        for &col in &row.cols {
            let c = col.as_usize();
            if is_rens_fixed[c] {
                row_score[c] = (row_score[c] + 4.0).min(32.0);
            }
        }
    }

    let max_obj = rens_fixed_bins
        .iter()
        .fold(1.0_f64, |acc, &j| acc.max(req.reduced.vars[j].obj.abs()));
    let max_rc = max_finite_rc(req.lp_reduced_costs, rens_fixed_bins.iter().copied());
    let jit_w = if max_rc > 1e-9 { 0.45 } else { 2.0 };
    let scored: Vec<(usize, f64, u64)> = rens_fixed_bins
        .into_iter()
        .map(|j| {
            let obj_bonus = 1.5 / (1.0 + req.reduced.vars[j].obj.abs() / max_obj);
            let rc_b = rc_release_term(req.lp_reduced_costs, j, max_rc, row_score[j] >= 4.0);
            let h = det_tie_hash(req.seed, j);
            let jitter = jit_w * ((h & 1023) as f64 / 1024.0);
            (j, row_score[j] + obj_bonus + rc_b + jitter, h)
        })
        .collect();
    unfix_top_scored(scored, need_unfix, req, (lb, ub), fixed_cnt)
}

pub(in crate::search) const MIN_FIX_PCT: f64 = 30.0;
pub(in crate::search) const MAX_FIX_PCT: f64 = 92.0;
const RELAX_STEP_PCT: f64 = 12.0;
const TIGHTEN_STEP_PCT: f64 = 12.0;
const BRACKET_MIN_SPAN_PCT: f64 = 3.0;

#[derive(Debug, Clone, Copy, Default)]
struct FixBracket {
    min_tight: Option<f64>,
    max_loose: Option<f64>,
}

#[derive(Debug, Clone, Copy, Default)]
pub(in crate::search) struct FixRateAdapter {
    target_fix_pct: Option<f64>,
    bracket: FixBracket,
    tight_stall_streak: u8,
}

impl FixRateAdapter {
    #[inline]
    pub(in crate::search) const fn target(&self) -> Option<f64> {
        self.target_fix_pct
    }

    #[inline]
    pub(in crate::search) const fn can_unfix_below_natural(&self) -> bool {
        self.bracket.min_tight.is_some()
    }

    #[inline]
    pub(in crate::search) const fn tight_stall_streak(&self) -> u8 {
        self.tight_stall_streak
    }

    #[inline]
    pub(in crate::search) fn on_new_incumbent(&mut self) {
        self.bracket = FixBracket::default();
        self.tight_stall_streak = 0;
    }

    pub(in crate::search) fn record_outcome(
        &mut self,
        outcome: HeurOutcome,
        actual_fix_pct: Option<f64>,
    ) {
        let actual = actual_fix_pct.filter(|v| v.is_finite());
        match outcome {
            HeurOutcome::Improved => {
                if let Some(a) = actual {
                    self.target_fix_pct = Some(a.clamp(MIN_FIX_PCT, MAX_FIX_PCT));
                }
                self.on_new_incumbent();
            }
            HeurOutcome::Infeasible | HeurOutcome::SubMipOptimalNoImprove => {
                self.tight_stall_streak = self.tight_stall_streak.saturating_add(1).min(8);
                let base = actual.or(self.target_fix_pct).unwrap_or(85.0);
                let min_tight = self.bracket.min_tight.map_or(base, |prev| prev.min(base));
                self.bracket.min_tight = Some(min_tight);
                let next = match self.bracket.max_loose {
                    Some(lo) if lo + BRACKET_MIN_SPAN_PCT < min_tight => {
                        f64::midpoint(lo, min_tight)
                    }
                    _ => (base - RELAX_STEP_PCT).max(MIN_FIX_PCT),
                };
                self.target_fix_pct = Some(next.clamp(MIN_FIX_PCT, MAX_FIX_PCT));
            }
            HeurOutcome::NodeLimit
            | HeurOutcome::LpIterLimit
            | HeurOutcome::WorkLimit
            | HeurOutcome::CompactCapExceeded => {
                self.tight_stall_streak = 0;
                let base = actual.or(self.target_fix_pct).unwrap_or(65.0);
                let max_loose = self.bracket.max_loose.map_or(base, |prev| prev.max(base));
                self.bracket.max_loose = Some(max_loose);
                let next = match self.bracket.min_tight {
                    Some(hi) if max_loose + BRACKET_MIN_SPAN_PCT < hi => {
                        f64::midpoint(max_loose, hi)
                    }
                    _ => (base + TIGHTEN_STEP_PCT).min(MAX_FIX_PCT),
                };
                self.target_fix_pct = Some(next.clamp(MIN_FIX_PCT, MAX_FIX_PCT));
            }
            HeurOutcome::SkippedNoDisagreement => {
                self.tight_stall_streak = self.tight_stall_streak.saturating_add(1).min(8);
                let base = actual.or(self.target_fix_pct).unwrap_or(95.0);
                self.target_fix_pct = Some((base - 15.0).clamp(MIN_FIX_PCT, 80.0));
            }
            HeurOutcome::AlreadyExhausted
            | HeurOutcome::FeasibleNoImprove
            | HeurOutcome::TimeLimit
            | HeurOutcome::NoSolution => {}
        }
    }

    #[inline]
    pub(in crate::search) const fn should_immediate_retry(outcome: HeurOutcome) -> bool {
        matches!(
            outcome,
            HeurOutcome::CompactCapExceeded
                | HeurOutcome::SubMipOptimalNoImprove
                | HeurOutcome::Infeasible
                | HeurOutcome::SkippedNoDisagreement
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::problem::{ConstraintRow, RowSense, Variable};
    use crate::search::heuristics::verify_original_solution;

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
            max_lp_iters: None,
            budget_mode: SubMipBudgetMode::Standard,
            budget: Budget::deterministic(Some(50), Some(1_000)),
            seed: 42,
            toggles: &toggles,
            root_lp_iters: 0,
            primal_cutoff: None,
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
            res_a.solution.is_some(),
            "relaxed-fixing RINS must find a feasible solution"
        );
        if let Some((obj, sol)) = res_a.solution {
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
        let compact = build_compact_rins_submip(prob, &lb, &ub, 25, 25);
        assert!(
            compact.is_ok(),
            "bound propagation must collapse 88 vars x 81 rows to <= 22 vars x 21 rows"
        );
        if let Ok(c) = compact {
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
            max_lp_iters: None,
            budget_mode: SubMipBudgetMode::Standard,
            budget: Budget::deterministic(Some(30), Some(1_000)),
            seed: 42,
            toggles: &toggles,
            root_lp_iters: 0,
            primal_cutoff: None,
        };
        let mut iters = 0u64;
        let mut tel = LpTelemetry::default();
        let res = try_rens_submip(&req, &mut iters, &mut tel);
        assert!(
            res.solution.is_some(),
            "compact RENS must solve VUB sub-MIP"
        );
        assert!(iters <= 1_000);
        if let Some((obj, sol)) = res.solution {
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
            max_lp_iters: None,
            budget_mode: SubMipBudgetMode::Standard,
            budget: Budget::deterministic(Some(50), Some(1_000)),
            seed: 42,
            toggles: &toggles,
            root_lp_iters: 0,
            primal_cutoff: None,
        };

        let mut rens_iters = 0u64;
        let mut tel = LpTelemetry::default();
        let rens_res = try_rens_submip(&req, &mut rens_iters, &mut tel);
        assert!(
            rens_iters <= 250,
            "large-parent RENS must use <= 25% of remaining budget (250), used {rens_iters}"
        );
        if let Some((obj, sol)) = rens_res.solution {
            assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
        }

        let mut rins_iters = 0u64;
        let mut tel = LpTelemetry::default();
        let rins_res = try_rins_submip(&req, &inc, &mut rins_iters, &mut tel);
        assert!(
            rins_iters <= 250,
            "large-parent RINS must use <= 25% of remaining budget (250), used {rins_iters}"
        );
        if let Some((obj, sol)) = rins_res.solution {
            assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
        }

        let mut low_rens_iters = 204u64;
        let mut tel = LpTelemetry::default();
        let low_rens = try_rens_submip(&req, &mut low_rens_iters, &mut tel);
        assert!(low_rens.solution.is_none());
        assert_eq!(low_rens.outcome, HeurOutcome::LpIterLimit);
        assert_eq!(low_rens_iters, 204);

        let mut low_rins_iters = 204u64;
        let mut tel = LpTelemetry::default();
        let low_rins = try_rins_submip(&req, &inc, &mut low_rins_iters, &mut tel);
        assert!(low_rins.solution.is_none());
        assert_eq!(low_rins.outcome, HeurOutcome::LpIterLimit);
        assert_eq!(low_rins_iters, 204);
    }

    fn make_rins_target_test_mip() -> (MipProblem, PresolveMap) {
        let n = 20usize;
        let vars: Vec<Variable> = (0..n)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -((j % 5 + 1) as f64),
            })
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "knap0".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 8.0,
                cols: (0..n).map(|j| ColIdx(j as u32)).collect(),
                vals: vec![1.0; n],
            },
            ConstraintRow {
                name: "knap1".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 5.0,
                cols: (0..10).map(|j| ColIdx(j as u32)).collect(),
                vals: vec![1.0; 10],
            },
        ];
        let prob = MipProblem::new(
            "rins_target_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let map = PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: vec![None; n],
            postsolve_ops: Vec::new(),
        };
        (prob, map)
    }

    #[test]
    fn rins_with_target_respects_tighter_and_looser_fixing_rates_deterministically() {
        let (prob, map) = make_rins_target_test_mip();
        let n = prob.num_vars();
        let (lb, ub, inc) = (vec![0.0; n], vec![1.0; n], vec![0.0; n]);
        let mut lp_loose = vec![0.0; n];
        for (k, slot) in lp_loose.iter_mut().enumerate().skip(8) {
            *slot = 0.10 + 0.03 * ((k - 8) as f64);
        }
        let toggles = SolverToggles::default();
        let req_loose = SubMipReq {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            cur_lb: &lb,
            cur_ub: &ub,
            lp_primal: &lp_loose,
            lp_reduced_costs: None,
            max_nodes: 40,
            max_lp_iters: None,
            budget_mode: SubMipBudgetMode::Standard,
            budget: Budget::deterministic(Some(40), Some(1_000)),
            seed: 42,
            toggles: &toggles,
            root_lp_iters: 0,
            primal_cutoff: None,
        };
        let (mut it0, mut tel0) = (0u64, LpTelemetry::default());
        let base_loose =
            try_rins_submip_with_target(&req_loose, &inc, None, false, 0, &mut it0, &mut tel0);
        let (mut it1, mut tel1) = (0u64, LpTelemetry::default());
        let tight_a = try_rins_submip_with_target(
            &req_loose,
            &inc,
            Some(75.0),
            false,
            0,
            &mut it1,
            &mut tel1,
        );
        let (mut it2, mut tel2) = (0u64, LpTelemetry::default());
        let tight_b = try_rins_submip_with_target(
            &req_loose,
            &inc,
            Some(75.0),
            false,
            0,
            &mut it2,
            &mut tel2,
        );

        assert_eq!(tight_a, tight_b, "tight target RINS must be deterministic");
        assert_eq!(it1, it2);
        assert_eq!(base_loose.fixing_rate_pct, Some(40.0));
        assert_eq!(tight_a.fixing_rate_pct, Some(75.0));
        assert!(tight_a.compact_vars < base_loose.compact_vars);
        if let Some((obj, sol)) = tight_a.solution {
            assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
        }

        let mut lp_tight = vec![0.0; n];
        for slot in lp_tight.iter_mut().skip(16) {
            *slot = 0.5;
        }
        let req_tight = SubMipReq {
            lp_primal: &lp_tight,
            ..req_loose
        };
        let (mut it3, mut tel3) = (0u64, LpTelemetry::default());
        let base_tight =
            try_rins_submip_with_target(&req_tight, &inc, None, false, 0, &mut it3, &mut tel3);
        let (mut it4, mut tel4) = (0u64, LpTelemetry::default());
        let relax_a =
            try_rins_submip_with_target(&req_tight, &inc, Some(50.0), true, 0, &mut it4, &mut tel4);
        let (mut it5, mut tel5) = (0u64, LpTelemetry::default());
        let relax_b =
            try_rins_submip_with_target(&req_tight, &inc, Some(50.0), true, 0, &mut it5, &mut tel5);

        assert_eq!(relax_a, relax_b, "looser target RINS must be deterministic");
        assert_eq!(it4, it5);
        assert_eq!(base_tight.fixing_rate_pct, Some(80.0));
        assert_eq!(relax_a.fixing_rate_pct, Some(50.0));
        assert!(relax_a.compact_vars > base_tight.compact_vars);
        if let Some((obj, sol)) = relax_a.solution {
            assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
        }
    }

    #[test]
    fn large_parent_screen_and_caps_allow_few_free_integers_with_many_continuous() {
        assert!(can_scan_neighborhood(190_281, 761_514));
        assert!(large_parent_passes_screen(117, 53, 150_000));
        assert_eq!(rens_caps(117, 53), (150_000, 100_000));
        assert_eq!(rins_caps(117, 53), (150_000, 100_000));

        let n_bin = 16usize;
        let n_cont = 4_500usize;
        let mut vars = Vec::with_capacity(n_bin + n_cont);
        for j in 0..n_bin {
            vars.push(Variable {
                name: format!("b{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: if j < 12 { 10.0 } else { 1.0 },
            });
        }
        for k in 0..n_cont {
            vars.push(Variable {
                name: format!("c{k}"),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 2.0,
                obj: 0.1,
            });
        }
        let rows = vec![
            ConstraintRow {
                name: "cov".to_string(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(12), ColIdx(13), ColIdx(14), ColIdx(15)],
                vals: vec![1.0, 1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "cont_link".to_string(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(12), ColIdx(n_bin as u32)],
                vals: vec![1.0, 1.0],
            },
        ];
        let prob = MipProblem::new(
            "many_cont_rens".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let n = prob.num_vars();
        let map = PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: vec![None; n],
            postsolve_ops: Vec::new(),
        };
        let lb = vec![0.0; n];
        let mut ub = vec![2.0; n];
        for slot in ub.iter_mut().take(n_bin) {
            *slot = 1.0;
        }
        let mut lp_primal = vec![0.0; n];
        for slot in lp_primal.iter_mut().take(n_bin).skip(12) {
            *slot = 0.25;
        }
        lp_primal[n_bin] = 0.75;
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
            max_lp_iters: None,
            budget_mode: SubMipBudgetMode::Standard,
            budget: Budget::deterministic(Some(30), Some(2_000)),
            seed: 42,
            toggles: &toggles,
            root_lp_iters: 100,
            primal_cutoff: None,
        };
        let (mut it1, mut tel1) = (0u64, LpTelemetry::default());
        let res1 = try_rens_submip(&req, &mut it1, &mut tel1);
        let (mut it2, mut tel2) = (0u64, LpTelemetry::default());
        let res2 = try_rens_submip(&req, &mut it2, &mut tel2);
        assert_eq!(res1, res2);
        assert!(
            res1.solution.is_some(),
            "RENS must solve continuous-heavy model with lightweight presolve, got {:?}",
            res1.outcome
        );
        if let Some((obj, sol)) = res1.solution {
            assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
            assert!((obj - 1.0).abs() <= 1e-6);
        }
    }

    #[test]
    fn rins_caps_is_monotone_in_fixed_count_and_smooth_across_medium_free_ints() {
        for int_cnt in [100usize, 500, 1_000, 2_000, 5_000] {
            let mut prev = rins_caps(int_cnt, 0);
            for fixed_cnt in 1..=int_cnt {
                let cur = rins_caps(int_cnt, fixed_cnt);
                assert!(
                    cur.0 >= prev.0 && cur.1 >= prev.1,
                    "rins_caps must be monotonically non-decreasing in fixed_cnt: int_cnt={int_cnt}, fixed={fixed_cnt}, prev={prev:?}, cur={cur:?}"
                );
                prev = cur;
            }
        }
        let at_250 = rins_caps(1_000, 750);
        let at_251 = rins_caps(1_000, 749);
        assert_eq!(at_250, (60_000, 90_000));
        assert_eq!(at_251, (35_000, 50_000));
        assert!(at_250.0 / at_251.0 <= 2);
        assert_eq!(rins_caps(2_000, 1_200), (35_000, 50_000));
        assert_eq!(rins_caps(2_000, 1_199), (4_000, 6_000));
        assert_eq!(rins_caps(3_000, 1_800), (20_000, 30_000));
    }

    use super::lns::propagate_submip_bounds;

    #[test]
    fn rins_relax_prefers_low_rc_over_high_rc_while_releasing_tight_coupled_vars() {
        // 10 zero-cost binaries: x0 disagrees with incumbent (0.5 vs 1.0); x1..x9 are fixed (90% > 85%).
        // x9 has HIGH reduced cost (100.0) but sits on tight equality x0 + x9 = 1 coupled to x0.
        // x1, x2 have LOW reduced cost (0.01); x3..x8 have HIGH reduced cost (100.0) and are uncoupled.
        let vars: Vec<Variable> = (0..10)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 0.0,
            })
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "tight_couple".into(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(9)],
                vals: vec![1.0, 1.0],
            },
            ConstraintRow {
                name: "loose".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 8.0,
                cols: (1..9).map(|j| ColIdx(j as u32)).collect(),
                vals: vec![1.0; 8],
            },
        ];
        let prob = MipProblem::new(
            "rc_lns".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let map = PresolveMap {
            orig_num_vars: 10,
            reduced_to_orig: (0..10).collect(),
            fixed_values: vec![None; 10],
            postsolve_ops: Vec::new(),
        };
        let (cur_lb, cur_ub) = (vec![0.0; 10], vec![1.0; 10]);
        let inc = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let lp_primal = vec![0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let rcs = vec![
            0.0, 0.01, 0.01, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0,
        ];
        let toggles = SolverToggles::default();
        let req = SubMipReq {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            cur_lb: &cur_lb,
            cur_ub: &cur_ub,
            lp_primal: &lp_primal,
            lp_reduced_costs: Some(&rcs),
            max_nodes: 30,
            max_lp_iters: None,
            budget_mode: crate::search::submip::SubMipBudgetMode::Standard,
            budget: Budget::unbounded(),
            seed: 42,
            toggles: &toggles,
            root_lp_iters: 0,
            primal_cutoff: None,
        };
        let int_vars: Vec<(usize, f64, f64)> = (0..10)
            .map(|j| (j, inc[j], (lp_primal[j] - inc[j]).abs()))
            .collect();
        let mut sub_lb = vec![0.0; 10];
        let mut sub_ub = vec![0.0; 10];
        sub_ub[0] = 1.0; // x0 free (disagrees); x1..x9 fixed at 0
        let mut fixed_cnt = 9usize;

        let unfixed = relax_rins_binaries_to_free_pct(
            &req,
            &inc,
            &int_vars,
            (&mut sub_lb, &mut sub_ub),
            &mut fixed_cnt,
            None,
            0,
        );
        assert_eq!(unfixed, 3, "must restore 4 free binaries (3 newly unfixed)");
        assert!(
            sub_ub[9] > 0.5,
            "tight-row coupled variable x9 must be unfixed despite high reduced cost"
        );
        assert!(
            sub_ub[1] > 0.5 && sub_ub[2] > 0.5,
            "low-reduced-cost variables x1, x2 must be preferred over high-RC x3..x8"
        );
        for (j, &u) in sub_ub.iter().enumerate().take(9).skip(3) {
            assert!(
                u <= 0.5,
                "uncoupled high-RC variable x{j} must remain fixed"
            );
        }
    }

    fn make_vub_budget_mip() -> MipProblem {
        let mut vars = vec![
            Variable {
                name: "y0".into(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 1.0,
            },
            Variable {
                name: "y1".into(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 1.0,
            },
        ];
        for k in 0..21 {
            vars.push(Variable {
                name: format!("f{k}"),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 10.0,
                obj: 0.1,
            });
        }
        let mut rows = Vec::new();
        for k in 0..20 {
            rows.push(ConstraintRow {
                name: format!("vub0_{k}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 0.0,
                cols: vec![ColIdx((2 + k) as u32), ColIdx(0)],
                vals: vec![1.0, -10.0],
            });
        }
        rows.push(ConstraintRow {
            name: "vub1".into(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 0.0,
            cols: vec![ColIdx(22), ColIdx(1)],
            vals: vec![1.0, -10.0],
        });
        rows.push(ConstraintRow {
            name: "demand".into(),
            sense: RowSense::Ge,
            lhs: 2.0,
            rhs: f64::INFINITY,
            cols: vec![ColIdx(22)],
            vals: vec![1.0],
        });
        MipProblem::new(
            "prop_budget_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn compact_prop_budget_stops_cleanly_on_entry_exhaustion_without_false_infeasibility() {
        let prob = make_vub_budget_mip();
        let lb = vec![0.0; prob.num_vars()];
        let mut ub = vec![10.0; prob.num_vars()];
        ub[0] = 0.0;
        ub[1] = 1.0;

        let tight = CompactPropBudget {
            max_passes: 2,
            max_entry_visits: 10,
        };
        let mut prop_lb = lb.clone();
        let mut prop_ub = ub.clone();
        assert!(
            propagate_submip_bounds(&prob, &mut prop_lb, &mut prop_ub, tight).is_ok(),
            "entry-visit exhaustion must return Ok(()) (sound partial bounds), never false infeasible"
        );
        for k in 0..5 {
            assert!(
                prop_ub[2 + k] <= BOUND_TOL,
                "first 5 VUB rows within entry budget must propagate f{k} to 0"
            );
        }
        for k in 5..20 {
            assert!(
                (prop_ub[2 + k] - 10.0).abs() <= 1e-9,
                "rows beyond entry budget must remain untouched (f{k} ub = {})",
                prop_ub[2 + k]
            );
        }

        let mut zero_lb = lb.clone();
        let mut zero_ub = ub.clone();
        let zero_budget = CompactPropBudget {
            max_passes: 2,
            max_entry_visits: 0,
        };
        assert!(propagate_submip_bounds(&prob, &mut zero_lb, &mut zero_ub, zero_budget).is_ok());
        assert_eq!(zero_ub, ub);

        let partial = build_compact_rins_submip_budgeted(&prob, &lb, &ub, 30, 30, tight);
        let full = build_compact_rins_submip(&prob, &lb, &ub, 30, 30);
        assert!(partial.is_ok() && full.is_ok());
        if let (Ok(partial), Ok(full)) = (partial, full) {
            assert_eq!(full.mip.num_vars(), 1);
            assert_eq!(partial.mip.num_vars(), 17);
        }
    }

    #[test]
    fn diversify_streak_keeps_row_score_intact_below_three_and_rotates_at_three() {
        let n = 20usize;
        let vars: Vec<Variable> = (0..n)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 0.0,
            })
            .collect();
        let mut rows: Vec<ConstraintRow> = (1..=3)
            .map(|k| ConstraintRow {
                name: format!("tight_{k}"),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(k as u32)],
                vals: vec![1.0, 1.0],
            })
            .collect();
        rows.push(ConstraintRow {
            name: "loose".into(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 16.0,
            cols: (4..n).map(|j| ColIdx(j as u32)).collect(),
            vals: vec![1.0; n - 4],
        });
        let prob = MipProblem::new(
            "rins_div_guard".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let map = PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: vec![None; n],
            postsolve_ops: Vec::new(),
        };
        let (cur_lb, cur_ub) = (vec![0.0; n], vec![1.0; n]);
        let mut inc = vec![0.0; n];
        inc[0] = 1.0;
        let mut lp_primal = vec![0.0; n];
        lp_primal[0] = 0.5;
        let rcs = vec![0.1; n];
        let toggles = SolverToggles::default();
        let req = SubMipReq {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            cur_lb: &cur_lb,
            cur_ub: &cur_ub,
            lp_primal: &lp_primal,
            lp_reduced_costs: Some(&rcs),
            max_nodes: 30,
            max_lp_iters: None,
            budget_mode: crate::search::submip::SubMipBudgetMode::Standard,
            budget: Budget::unbounded(),
            seed: 42,
            toggles: &toggles,
            root_lp_iters: 0,
            primal_cutoff: None,
        };
        let int_vars: Vec<(usize, f64, f64)> = (0..n)
            .map(|j| (j, inc[j], (lp_primal[j] - inc[j]).abs()))
            .collect();

        let run_streak = |streak: u8| -> Vec<usize> {
            let mut sub_lb = vec![0.0; n];
            let mut sub_ub = vec![0.0; n];
            sub_ub[0] = 1.0;
            let mut fixed_cnt = n - 1;
            let _ = relax_rins_binaries_to_free_pct(
                &req,
                &inc,
                &int_vars,
                (&mut sub_lb, &mut sub_ub),
                &mut fixed_cnt,
                Some(20.0),
                streak,
            );
            (1..n).filter(|&j| sub_ub[j] > 0.5).collect()
        };

        let s0 = run_streak(0);
        let s1 = run_streak(1);
        let s2 = run_streak(2);
        let s3 = run_streak(3);
        let s4 = run_streak(4);
        assert_eq!(s0, vec![1, 2, 3], "streak 0 must pick tight-coupled vars");
        assert_eq!(s1, s0, "streak 1 must preserve exact row_score ordering");
        assert_eq!(s2, s0, "streak 2 must preserve exact row_score ordering");
        assert_ne!(
            s3, s0,
            "streak >= 3 must rotate unfixed block away from stalled set"
        );
        assert_ne!(s4, s3, "distinct streaks >= 3 must rotate across blocks");
    }

    fn assert_target_near(adapter: &FixRateAdapter, expected: f64) {
        assert!(
            adapter.target().is_some(),
            "expected Some({expected}), got None"
        );
        if let Some(actual) = adapter.target() {
            assert!(
                (actual - expected).abs() < 1e-9,
                "expected target {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn tight_failure_relaxes_and_clamps_to_min() {
        let mut a = FixRateAdapter::default();
        assert_eq!(a.target(), None);

        a.record_outcome(HeurOutcome::SubMipOptimalNoImprove, Some(94.0));
        assert_target_near(&a, 82.0);

        a.record_outcome(HeurOutcome::Infeasible, Some(35.0));
        assert_target_near(&a, MIN_FIX_PCT);

        a.record_outcome(HeurOutcome::Infeasible, None);
        assert_target_near(&a, MIN_FIX_PCT);
    }

    #[test]
    fn loose_failure_tightens_and_clamps_to_max() {
        let mut a = FixRateAdapter::default();
        a.record_outcome(HeurOutcome::CompactCapExceeded, Some(59.4));
        assert_target_near(&a, 71.4);

        a.record_outcome(HeurOutcome::NodeLimit, Some(84.0));
        assert_target_near(&a, MAX_FIX_PCT);

        a.record_outcome(HeurOutcome::WorkLimit, None);
        assert_target_near(&a, MAX_FIX_PCT);

        let mut b = FixRateAdapter::default();
        b.record_outcome(HeurOutcome::LpIterLimit, None);
        assert_target_near(&b, 77.0);
    }

    #[test]
    fn tight_and_loose_failures_bisect_bracket() {
        let mut a = FixRateAdapter::default();
        a.record_outcome(HeurOutcome::NodeLimit, Some(60.0));
        assert_target_near(&a, 72.0);

        a.record_outcome(HeurOutcome::SubMipOptimalNoImprove, Some(90.0));
        assert_target_near(&a, 75.0);

        a.record_outcome(HeurOutcome::WorkLimit, Some(75.0));
        assert_target_near(&a, 82.5);

        a.record_outcome(HeurOutcome::Infeasible, Some(82.5));
        assert_target_near(&a, 78.75);
    }

    #[test]
    fn improved_recenters_and_clears_brackets() {
        let mut a = FixRateAdapter::default();
        a.record_outcome(HeurOutcome::NodeLimit, Some(60.0));
        a.record_outcome(HeurOutcome::Infeasible, Some(90.0));
        assert_target_near(&a, 75.0);

        a.record_outcome(HeurOutcome::Improved, Some(79.3));
        assert_target_near(&a, 79.3);

        a.record_outcome(HeurOutcome::SubMipOptimalNoImprove, Some(85.0));
        assert_target_near(&a, 73.0);

        a.record_outcome(HeurOutcome::Improved, Some(98.0));
        assert_target_near(&a, MAX_FIX_PCT);
        a.record_outcome(HeurOutcome::Improved, Some(15.0));
        assert_target_near(&a, MIN_FIX_PCT);
    }

    #[test]
    fn on_new_incumbent_clears_brackets_while_keeping_warm_target() {
        let mut a = FixRateAdapter::default();
        a.record_outcome(HeurOutcome::CompactCapExceeded, Some(60.0));
        a.record_outcome(HeurOutcome::SubMipOptimalNoImprove, Some(88.0));
        assert_target_near(&a, 74.0);

        a.on_new_incumbent();
        assert_target_near(&a, 74.0);

        a.record_outcome(HeurOutcome::NodeLimit, Some(74.0));
        assert_target_near(&a, 86.0);
        assert!(!a.can_unfix_below_natural());
        a.record_outcome(HeurOutcome::SubMipOptimalNoImprove, Some(88.0));
        assert!(a.can_unfix_below_natural());
        a.record_outcome(HeurOutcome::Improved, Some(80.0));
        assert!(!a.can_unfix_below_natural());
    }

    #[test]
    fn skipped_no_disagreement_relaxes_and_neutral_outcomes_leave_target_unchanged() {
        let mut a = FixRateAdapter::default();
        a.record_outcome(HeurOutcome::SkippedNoDisagreement, Some(98.0));
        assert_target_near(&a, 80.0);

        a.record_outcome(HeurOutcome::FeasibleNoImprove, Some(50.0));
        assert_target_near(&a, 80.0);
        a.record_outcome(HeurOutcome::TimeLimit, Some(50.0));
        assert_target_near(&a, 80.0);
        a.record_outcome(HeurOutcome::NoSolution, Some(50.0));
        assert_target_near(&a, 80.0);

        a.record_outcome(HeurOutcome::SkippedNoDisagreement, Some(40.0));
        assert_target_near(&a, MIN_FIX_PCT);
    }

    #[test]
    fn immediate_retry_matches_cheap_informative_failures_only() {
        for retry in [
            HeurOutcome::CompactCapExceeded,
            HeurOutcome::SubMipOptimalNoImprove,
            HeurOutcome::Infeasible,
            HeurOutcome::SkippedNoDisagreement,
        ] {
            assert!(
                FixRateAdapter::should_immediate_retry(retry),
                "{retry:?} should trigger immediate retry"
            );
        }
        for no_retry in [
            HeurOutcome::Improved,
            HeurOutcome::FeasibleNoImprove,
            HeurOutcome::WorkLimit,
            HeurOutcome::NodeLimit,
            HeurOutcome::LpIterLimit,
            HeurOutcome::TimeLimit,
            HeurOutcome::NoSolution,
        ] {
            assert!(
                !FixRateAdapter::should_immediate_retry(no_retry),
                "{no_retry:?} must not trigger immediate retry"
            );
        }
    }

    #[test]
    fn adaptive_fix_rate_default_on_and_disable_toggle_are_optimal_and_deterministic() {
        use crate::index::ColIdx;
        use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
        use crate::solve::{SolveConfig, solve_mip};
        use crate::stats::SolveStatus;
        use crate::toggles::{Component, SolverToggles};

        let n = 24usize;
        let vars: Vec<Variable> = (0..n)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -(((j * 7 + 3) % 13 + 2) as f64),
            })
            .collect();
        let rows = (0..4)
            .map(|r| ConstraintRow {
                name: format!("c{r}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 28.0,
                cols: (0..n).map(|j| ColIdx(j as u32)).collect(),
                vals: (0..n)
                    .map(|j| (((j * (r + 3) + r * 5) % 9) + 1) as f64)
                    .collect(),
            })
            .collect();
        let prob = MipProblem::new(
            "adapt_toggle_invariance".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );

        let def_toggles = SolverToggles::default();
        assert!(def_toggles.is_enabled(Component::HeurAdaptiveFixRate));
        let def_a = solve_mip(&prob, &SolveConfig::default());
        let def_b = solve_mip(&prob, &SolveConfig::default());
        assert_eq!(def_a.stats.status, SolveStatus::Optimal);
        assert_eq!(def_a.stats.status, def_b.stats.status);
        assert_eq!(def_a.stats.primal_bound, def_b.stats.primal_bound);
        assert_eq!(def_a.stats.nodes, def_b.stats.nodes);
        assert_eq!(def_a.stats.lp_iters, def_b.stats.lp_iters);
        assert_eq!(
            def_a.solution.as_ref().map(|s| &s.values),
            def_b.solution.as_ref().map(|s| &s.values)
        );

        let disabled_toggles = SolverToggles::from_disable_csv("heur_adaptive_fix_rate");
        assert!(disabled_toggles.is_ok());
        let Ok(disabled_toggles) = disabled_toggles else {
            return;
        };
        assert!(!disabled_toggles.is_enabled(Component::HeurAdaptiveFixRate));
        let dis_a = solve_mip(
            &prob,
            &SolveConfig {
                toggles: disabled_toggles.clone(),
                ..SolveConfig::default()
            },
        );
        let dis_b = solve_mip(
            &prob,
            &SolveConfig {
                toggles: disabled_toggles,
                ..SolveConfig::default()
            },
        );
        assert_eq!(dis_a.stats.status, SolveStatus::Optimal);
        assert_eq!(dis_a.stats.primal_bound, def_a.stats.primal_bound);
        assert_eq!(dis_a.stats.nodes, dis_b.stats.nodes);
        assert_eq!(dis_a.stats.lp_iters, dis_b.stats.lp_iters);
        assert_eq!(
            dis_a.solution.as_ref().map(|s| &s.values),
            dis_b.solution.as_ref().map(|s| &s.values)
        );
    }

    fn make_rins_cutoff_case(
        sense: crate::problem::ObjSense,
        offset: f64,
        presolve_solvable: bool,
    ) -> MipProblem {
        use crate::index::ColIdx;
        use crate::problem::{ConstraintRow, ObjSense, RowSense};

        let sign = if sense == ObjSense::Minimize {
            1.0
        } else {
            -1.0
        };
        let coeffs = [10.0, 1.0, 2.0, 4.0, 3.0, 5.0];
        let vars: Vec<Variable> = coeffs
            .iter()
            .enumerate()
            .map(|(j, &c)| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -sign * c,
            })
            .collect();
        let rows = if presolve_solvable {
            vec![ConstraintRow {
                name: "eq_sum".into(),
                sense: RowSense::Eq,
                lhs: 2.0,
                rhs: 2.0,
                cols: vec![ColIdx(0), ColIdx(2), ColIdx(3)],
                vals: vec![1.0, 1.0, 1.0],
            }]
        } else {
            vec![
                ConstraintRow {
                    name: "cap1".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 2.0,
                    cols: (2..6).map(|j| ColIdx(j as u32)).collect(),
                    vals: vec![1.0; 4],
                },
                ConstraintRow {
                    name: "cap2".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 3.0,
                    cols: (2..6).map(|j| ColIdx(j as u32)).collect(),
                    vals: vec![2.0, 2.0, 1.0, 2.0],
                },
            ]
        };
        MipProblem::new(
            "rins_cutoff".into(),
            "obj".into(),
            sense,
            offset,
            vars,
            rows,
        )
    }

    #[test]
    fn try_rins_submip_enforces_cutoff_across_compaction_offsets_senses_and_presolve() {
        use crate::presolve::PresolveMap;
        use crate::problem::ObjSense;
        use crate::toggles::SolverToggles;

        for (sense, offset, presolve_solvable, expected_opt, looser_cut) in [
            (ObjSense::Minimize, 100.0, false, 82.0, 83.0),
            (ObjSense::Maximize, -50.0, false, -32.0, -33.0),
            (ObjSense::Minimize, 25.0, true, 3.0, 4.0),
            (ObjSense::Maximize, 25.0, true, 47.0, 46.0),
        ] {
            let prob = make_rins_cutoff_case(sense, offset, presolve_solvable);
            let n = prob.num_vars();
            let map = PresolveMap {
                orig_num_vars: n,
                reduced_to_orig: (0..n).collect(),
                fixed_values: vec![None; n],
                postsolve_ops: Vec::new(),
            };
            let (lb, ub) = (vec![0.0; n], vec![1.0; n]);
            let inc = vec![1.0, 0.0, 1.0, 0.0, 0.0, 0.0];
            let lp_primal = vec![1.0, 0.0, 0.5, 0.5, 0.5, 0.5];
            let toggles = SolverToggles::default();
            let base_req = SubMipReq {
                orig_problem: &prob,
                reduced: &prob,
                map: &map,
                cur_lb: &lb,
                cur_ub: &ub,
                lp_primal: &lp_primal,
                lp_reduced_costs: None,
                max_nodes: 30,
                max_lp_iters: None,
                budget_mode: SubMipBudgetMode::Standard,
                budget: Budget::deterministic(Some(30), Some(2_000)),
                seed: 42,
                toggles: &toggles,
                root_lp_iters: 0,
                primal_cutoff: Some(expected_opt),
            };
            let (mut iters, mut tel) = (0u64, LpTelemetry::default());
            let tight = try_rins_submip(&base_req, &inc, &mut iters, &mut tel);
            assert!(
                tight.solution.is_none(),
                "cutoff={expected_opt} ({sense:?}, presolve={presolve_solvable}) must reject non-improving optimum"
            );
            assert_eq!(tight.outcome, HeurOutcome::Infeasible);

            let loose_req = SubMipReq {
                primal_cutoff: Some(looser_cut),
                ..base_req
            };
            let loose = try_rins_submip(&loose_req, &inc, &mut iters, &mut tel);
            let got_obj = loose.solution.as_ref().map(|(o, _)| *o);
            assert!(
                got_obj.is_some_and(|o| (o - expected_opt).abs() <= 1e-6),
                "looser cutoff={looser_cut} ({sense:?}, presolve={presolve_solvable}) expected {expected_opt}, got {got_obj:?}"
            );
        }
    }
}
