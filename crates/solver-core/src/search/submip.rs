//! RENS/RINS Sub-MIP heuristics and root/local reduced-cost bound fixing.

use crate::budget::Budget;
use crate::index::ColIdx;
use crate::lp::{Basis, LpProblem, VarStatus};
use crate::paranoia::DebugSolution;
use crate::presolve::{PresolveMap, PresolveStatus, presolve_mip_with_options};
use crate::problem::{MipProblem, ObjSense, VarType};
use crate::search::heuristics::verify_original_solution;
use crate::search::types::{BoundChange, SearchConfig};
use crate::search::{BOUND_TOL, run_branch_and_bound};
use crate::stats::LpTelemetry;
use crate::toggles::SolverToggles;
use crate::types::ExactLpDual;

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

/// Shared parameters for node-capped Sub-MIP primal heuristics (RENS / RINS).
pub(super) struct SubMipReq<'a> {
    pub(super) orig_problem: &'a MipProblem,
    pub(super) reduced: &'a MipProblem,
    pub(super) map: &'a PresolveMap,
    pub(super) cur_lb: &'a [f64],
    pub(super) cur_ub: &'a [f64],
    pub(super) lp_primal: &'a [f64],
    pub(super) max_nodes: u64,
    pub(super) budget: Budget,
    pub(super) seed: u64,
    pub(super) toggles: &'a SolverToggles,
}

fn solve_submip_candidate(
    req: &SubMipReq<'_>,
    sub_mip: &MipProblem,
    size_caps: (usize, usize),
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> Option<(f64, Vec<f64>)> {
    let sub_pre = presolve_mip_with_options(sub_mip, None, req.budget, req.toggles);
    let cand_sub_sol = match sub_pre.status {
        PresolveStatus::Infeasible => return None,
        PresolveStatus::Solved => sub_pre.fixed_solution?,
        PresolveStatus::Reduced => {
            if sub_pre.reduced.num_vars() > size_caps.0 || sub_pre.reduced.num_rows() > size_caps.1
            {
                return None;
            }
            let sub_cfg = SearchConfig {
                time_limit_s: req.budget.remaining_secs(),
                seed: req.seed,
                threads: 1,
                verbose: false,
                enable_strong_branching: false,
                enable_heuristics: true,
                max_nodes: Some(req.max_nodes),
                allow_submip: false,
                toggles: req.toggles.clone(),
            };
            let sub_prob = crate::search::types::SearchProblem {
                orig: sub_mip,
                reduced: &sub_pre.reduced,
                map: &sub_pre.map,
                initial_conflicts: &sub_pre.binary_conflicts,
            };
            let sub_out =
                run_branch_and_bound(&sub_prob, &sub_cfg, None, req.budget, Vec::new(), None);
            *lp_iters += sub_out.lp_iters;
            lp_tel.merge(&sub_out.telemetry.lp);
            sub_out.solution?
        }
    };

    let orig_sol = req.map.unmap_solution(&cand_sub_sol);
    verify_original_solution(req.orig_problem, &orig_sol).map(|obj| (obj, orig_sol))
}

/// Relaxation Enforced Neighborhood Search (RENS) Sub-MIP heuristic.
pub(super) fn try_rens_submip(
    req: &SubMipReq<'_>,
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> Option<(f64, Vec<f64>)> {
    if req.budget.remaining_secs() <= 0.03 || req.budget.lp_iters_exceeded(*lp_iters) {
        return None;
    }
    let n = req.reduced.num_vars();
    let mut sub_mip = req.reduced.clone();
    let mut fixed_cnt = 0usize;
    let mut int_cnt = 0usize;

    for j in 0..n {
        sub_mip.vars[j].lb = req.cur_lb[j];
        sub_mip.vars[j].ub = req.cur_ub[j];
        if !matches!(sub_mip.vars[j].var_type, VarType::Binary | VarType::Integer) {
            continue;
        }
        int_cnt += 1;
        let x = req.lp_primal[j];
        let r = x.round();
        if (x - r).abs() <= 1e-6 && r >= req.cur_lb[j] - 1e-9 && r <= req.cur_ub[j] + 1e-9 {
            sub_mip.vars[j].lb = r;
            sub_mip.vars[j].ub = r;
            fixed_cnt += 1;
        } else {
            let fl = x.floor().max(req.cur_lb[j]);
            let cl = x.ceil().min(req.cur_ub[j]);
            if fl <= cl + 1e-9 {
                sub_mip.vars[j].lb = fl;
                sub_mip.vars[j].ub = cl;
            }
        }
    }

    if fixed_cnt * 100 < int_cnt * 35 || fixed_cnt + 2 > int_cnt {
        return None;
    }
    solve_submip_candidate(req, &sub_mip, (1_200, 2_500), lp_iters, lp_tel)
}

/// Node-capped Sub-MIP Relaxation Induced Neighborhood Search (RINS).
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
    let mut sub_mip = req.reduced.clone();
    for j in 0..n {
        sub_mip.vars[j].lb = req.cur_lb[j];
        sub_mip.vars[j].ub = req.cur_ub[j];
    }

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
            sub_mip.vars[j].lb = inc_val;
            sub_mip.vars[j].ub = inc_val;
            fixed_cnt += 1;
        }
    }

    let min_fix = (int_cnt * 3) / 10;
    if fixed_cnt < min_fix {
        int_vars.sort_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
        let target_fix = (int_cnt / 2).min(int_cnt.saturating_sub(2));
        for &(j, inc_val, diff) in &int_vars {
            if fixed_cnt >= target_fix || diff > 0.15 {
                break;
            }
            if (sub_mip.vars[j].ub - sub_mip.vars[j].lb) > BOUND_TOL {
                sub_mip.vars[j].lb = inc_val;
                sub_mip.vars[j].ub = inc_val;
                fixed_cnt += 1;
            }
        }
    }

    if fixed_cnt * 5 < int_cnt || fixed_cnt + 2 > int_cnt {
        return None;
    }
    solve_submip_candidate(req, &sub_mip, (700, 1_500), lp_iters, lp_tel)
}
