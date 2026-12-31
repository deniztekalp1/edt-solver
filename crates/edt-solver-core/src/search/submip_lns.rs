//! RENS infeasibility retry, Crossover LNS, and root-LP-scaled sub-MIP iteration caps.

use super::rins_relax::{
    det_tie_hash, max_finite_rc, rc_release_term, relax_rins_binaries_to_free_pct, unfix_top_scored,
};
use super::{
    LARGE_PARENT_MAX_NODES, SubMipCaps, SubMipOutcome, SubMipReq, budget_skip_outcome,
    can_scan_neighborhood, compact_submip_for_parent, fixing_rate_pct, is_large_parent,
    large_parent_lp_cap, large_parent_passes_screen, rens_caps, rins_caps, solve_compact_submip,
};
use crate::problem::VarType;
use crate::search::BOUND_TOL;
use crate::stats::{HeurOutcome, LpTelemetry};

const RENS_INFEAS_RETRY_UNFIX_PCT: usize = 30;
const RENS_INFEAS_RETRY_MAX_UNFIX: usize = 320;

pub(super) fn precheck_submip(
    req: &SubMipReq<'_>,
    lp_iters: u64,
    min_secs: f64,
) -> Result<(usize, bool, Option<u64>), SubMipOutcome> {
    if req.max_lp_iters == Some(0) {
        return Err(SubMipOutcome::skipped(HeurOutcome::LpIterLimit, None));
    }
    if req.budget.remaining_secs() <= min_secs || req.budget.lp_iters_exceeded(lp_iters) {
        return Err(SubMipOutcome::skipped(
            budget_skip_outcome(req.budget, lp_iters),
            None,
        ));
    }
    let (n, reduced_nnz) = (req.reduced.num_vars(), req.reduced.num_nnz());
    if !can_scan_neighborhood(n, reduced_nnz) {
        return Err(SubMipOutcome::skipped(
            HeurOutcome::CompactCapExceeded,
            None,
        ));
    }
    let large_parent = is_large_parent(n, reduced_nnz);
    let lp_cap_override = if large_parent {
        let Some(cap) = large_parent_lp_cap(req.budget, lp_iters) else {
            return Err(SubMipOutcome::skipped(HeurOutcome::LpIterLimit, None));
        };
        Some(cap)
    } else {
        None
    };
    Ok((n, large_parent, lp_cap_override))
}

/// Scales RINS/Crossover local LP-iteration cap smoothly with observed root LP cost
/// while strictly bounded inside `[5_000, 12_000]` (or `[3_500, 9_000]` for large sub-MIPs)
/// so medium models never shrink below the 5,000-iter baseline cap.
#[inline]
pub(in crate::search) fn scaled_rins_lp_cap(root_lp_iters: u64, large_sub: bool) -> u64 {
    if large_sub {
        (root_lp_iters / 3).clamp(3_500, 9_000)
    } else {
        (root_lp_iters / 2).clamp(5_000, 12_000)
    }
}

/// Unfixes `unfix_pct`% of currently-fixed RENS binaries after an infeasible compact sub-MIP,
/// prioritizing binaries coupled to fractional variables, loosely locked in their flip direction,
/// high-degree, and with small reduced costs.
fn relax_rens_infeasible_binaries(
    req: &SubMipReq<'_>,
    bounds: (&mut [f64], &mut [f64]),
    fixed_cnt: &mut usize,
    unfix_pct: usize,
    max_unfix: usize,
) -> usize {
    let (lb, ub) = bounds;
    let n = req.reduced.num_vars();
    let (mut is_frac, mut is_fixed_bin) = (vec![false; n], vec![false; n]);
    let mut fixed_bins = Vec::new();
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
            && (ub[j] - lb[j]) <= BOUND_TOL
        {
            is_fixed_bin[j] = true;
            fixed_bins.push(j);
        }
    }
    if fixed_bins.len() < 2 {
        return 0;
    }
    let need_unfix = ((fixed_bins.len() * unfix_pct).div_ceil(100))
        .clamp(1, max_unfix)
        .min(fixed_bins.len().saturating_sub(1));

    let mut frac_score = vec![0.0_f64; n];
    let mut col_deg = vec![0u32; n];
    let mut opp_locks = vec![0u32; n];
    for row in &req.reduced.rows {
        let has_frac = row.cols.iter().any(|c| is_frac[c.as_usize()]);
        let has_lhs = row.lhs.is_finite();
        let has_rhs = row.rhs.is_finite();
        for (&col, &a) in row.cols.iter().zip(row.vals.iter()) {
            let c = col.as_usize();
            if !is_fixed_bin[c] {
                continue;
            }
            col_deg[c] = col_deg[c].saturating_add(1);
            if has_frac {
                frac_score[c] = (frac_score[c] + 4.0).min(32.0);
            }
            // Flipping from 0 -> 1 incurs up-locks; flipping from 1 -> 0 incurs down-locks.
            let flipping_up = lb[c] < 0.5;
            let opposes = if flipping_up {
                (a > 1e-12 && has_rhs) || (a < -1e-12 && has_lhs)
            } else {
                (a > 1e-12 && has_lhs) || (a < -1e-12 && has_rhs)
            };
            if opposes {
                opp_locks[c] = opp_locks[c].saturating_add(1);
            }
        }
    }
    let max_deg = f64::from(fixed_bins.iter().fold(1u32, |acc, &j| acc.max(col_deg[j])));
    let max_rc = max_finite_rc(req.lp_reduced_costs, fixed_bins.iter().copied());
    let scored: Vec<(usize, f64, u64)> = fixed_bins
        .into_iter()
        .map(|j| {
            let deg_b = 2.5 * (f64::from(col_deg[j]) / max_deg);
            let lock_b = 3.0 / (1.0 + f64::from(opp_locks[j]));
            let rc_b = rc_release_term(req.lp_reduced_costs, j, max_rc, frac_score[j] >= 4.0);
            let h = det_tie_hash(req.seed.wrapping_add(0x51A7), j);
            let jitter = 0.25 * ((h & 1023) as f64 / 1024.0);
            (j, frac_score[j] + deg_b + lock_b + rc_b + jitter, h)
        })
        .collect();
    unfix_top_scored(scored, need_unfix, req, (lb, ub), fixed_cnt)
}

/// Performs a single work-bounded retry when RENS proves `Infeasible` in tiny work by
/// unfixing ~30% of the fixed binaries within the same sub-MIP LP-iteration budget.
pub(super) fn retry_infeasible_rens(
    req: &SubMipReq<'_>,
    bounds: (&mut [f64], &mut [f64]),
    int_cnt: usize,
    fixed_cnt: &mut usize,
    rem_local_lp_cap: u64,
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> Option<SubMipOutcome> {
    if rem_local_lp_cap < 200
        || req.budget.remaining_secs() <= 0.03
        || req.budget.is_work_exceeded()
        || req.budget.lp_iters_exceeded(*lp_iters)
    {
        return None;
    }
    let (sub_lb, sub_ub) = bounds;
    let unfixed = relax_rens_infeasible_binaries(
        req,
        (sub_lb, sub_ub),
        fixed_cnt,
        RENS_INFEAS_RETRY_UNFIX_PCT,
        RENS_INFEAS_RETRY_MAX_UNFIX,
    );
    if unfixed == 0 {
        return None;
    }
    let (max_vars, max_rows) = rens_caps(int_cnt, *fixed_cnt);
    let compact =
        compact_submip_for_parent(req.reduced, sub_lb, sub_ub, max_vars, max_rows, false).ok()?;
    let fix_pct = fixing_rate_pct(*fixed_cnt, int_cnt);
    let mut sub_req = *req;
    sub_req.seed = req.seed.wrapping_add(0x9E37_79B9);
    sub_req.max_nodes = sub_req.max_nodes.min(40);
    let caps = SubMipCaps {
        max_vars,
        max_rows,
        local_lp_iter_cap: Some(rem_local_lp_cap),
        skip_presolve: compact.mip.num_vars() > 4_000,
    };
    Some(solve_compact_submip(
        &sub_req, &compact, caps, fix_pct, lp_iters, lp_tel,
    ))
}

/// Crossover LNS sub-MIP: fixes integer variables where two distinct verified incumbents
/// agree, optionally relaxes over-constrained agreeing binaries, and solves a bounded sub-MIP.
pub(in crate::search) fn try_crossover_submip(
    req: &SubMipReq<'_>,
    inc_a: &[f64],
    inc_b: &[f64],
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> SubMipOutcome {
    let (n, large_parent, lp_cap_override) = match precheck_submip(req, *lp_iters, 0.02) {
        Ok(v) => v,
        Err(skip) => return skip,
    };

    let (mut sub_lb, mut sub_ub) = (req.cur_lb.to_vec(), req.cur_ub.to_vec());
    let mut int_vars = Vec::new();
    let mut fixed_cnt = 0usize;
    for j in 0..n {
        if !matches!(
            req.reduced.vars[j].var_type,
            VarType::Binary | VarType::Integer
        ) || (req.cur_ub[j] - req.cur_lb[j]) <= BOUND_TOL
        {
            continue;
        }
        let orig_j = req.map.reduced_to_orig[j];
        let va = inc_a[orig_j].round();
        let vb = inc_b[orig_j].round();
        if va < req.cur_lb[j] - BOUND_TOL || va > req.cur_ub[j] + BOUND_TOL {
            continue;
        }
        let diff = (va - vb).abs();
        int_vars.push((j, va, diff));
        if diff <= 1e-4 {
            sub_lb[j] = va;
            sub_ub[j] = va;
            fixed_cnt += 1;
        }
    }
    let int_cnt = int_vars.len();
    if int_cnt < 4 || fixed_cnt == 0 {
        return SubMipOutcome::skipped(
            HeurOutcome::SkippedNoDisagreement,
            fixing_rate_pct(fixed_cnt, int_cnt),
        );
    }
    if !large_parent && fixed_cnt * 100 > int_cnt * 85 {
        relax_rins_binaries_to_free_pct(
            req,
            inc_a,
            &int_vars,
            (&mut sub_lb, &mut sub_ub),
            &mut fixed_cnt,
            None,
        );
    }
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
    let large_sub = compact.mip.num_vars() > 4_000;
    let mut sub_req = *req;
    let local_lp_iter_cap = if let Some(lp_cap) = lp_cap_override {
        sub_req.max_nodes = sub_req.max_nodes.min(LARGE_PARENT_MAX_NODES);
        Some(lp_cap)
    } else {
        if large_sub {
            sub_req.max_nodes = sub_req.max_nodes.min(30);
        }
        Some(scaled_rins_lp_cap(req.root_lp_iters, large_sub))
    };
    let caps = SubMipCaps {
        max_vars,
        max_rows,
        local_lp_iter_cap,
        skip_presolve: large_sub,
    };
    solve_compact_submip(&sub_req, &compact, caps, fix_pct, lp_iters, lp_tel)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::Budget;
    use crate::index::ColIdx;
    use crate::presolve::PresolveMap;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, Variable};
    use crate::search::heuristics::verify_original_solution;
    use crate::search::submip::try_rens_submip;
    use crate::toggles::SolverToggles;

    fn make_rens_infeas_trap_mip() -> MipProblem {
        let vars: Vec<Variable> = (0..10)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: if j == 0 { 5.0 } else { 1.0 },
            })
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "r0".into(),
                sense: RowSense::Eq,
                lhs: 2.0,
                rhs: 2.0,
                cols: vec![ColIdx(0), ColIdx(6), ColIdx(7), ColIdx(8), ColIdx(9)],
                vals: vec![2.0, 1.0, 1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "r1".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.0,
                cols: vec![ColIdx(6), ColIdx(7), ColIdx(8)],
                vals: vec![1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "r2".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.0,
                cols: vec![ColIdx(7), ColIdx(8), ColIdx(9)],
                vals: vec![1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "r3".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.0,
                cols: vec![ColIdx(6), ColIdx(8), ColIdx(9)],
                vals: vec![1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "r4".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.0,
                cols: vec![ColIdx(6), ColIdx(7), ColIdx(9)],
                vals: vec![1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "dummy".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 3.0,
                cols: vec![ColIdx(1), ColIdx(2), ColIdx(3), ColIdx(4), ColIdx(5)],
                vals: vec![1.0; 5],
            },
        ];
        MipProblem::new(
            "rens_infeas_retry_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn rens_infeasibility_retry_unfixes_binaries_and_recovers_feasibility() {
        let prob = make_rens_infeas_trap_mip();
        let map = PresolveMap {
            orig_num_vars: 10,
            reduced_to_orig: (0..10).collect(),
            fixed_values: vec![None; 10],
            postsolve_ops: Vec::new(),
        };
        let (lb, ub) = (vec![0.0; 10], vec![1.0; 10]);
        let lp_primal = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5];
        let toggles = SolverToggles::default();
        let req = SubMipReq {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            cur_lb: &lb,
            cur_ub: &ub,
            lp_primal: &lp_primal,
            lp_reduced_costs: None,
            max_nodes: 40,
            max_lp_iters: None,
            budget: Budget::deterministic(Some(40), Some(1_000)),
            seed: 42,
            toggles: &toggles,
            root_lp_iters: 0,
        };
        let (mut iters1, mut tel1) = (0u64, LpTelemetry::default());
        let res1 = try_rens_submip(&req, &mut iters1, &mut tel1);
        let (mut iters2, mut tel2) = (0u64, LpTelemetry::default());
        let res2 = try_rens_submip(&req, &mut iters2, &mut tel2);

        assert_eq!(res1, res2, "RENS infeasibility retry must be deterministic");
        assert!(iters1 <= 1_000, "LP iter cap must be respected");
        assert!(
            res1.solution.is_some(),
            "RENS infeasibility retry must unfix x0 and recover feasibility, got {:?}",
            res1.outcome
        );
        if let Some((obj, sol)) = res1.solution {
            assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
            assert!(
                (sol[0] - 1.0).abs() < 1e-6,
                "x0 must be unfixed and set to 1"
            );
        }
    }

    #[test]
    fn crossover_lns_agrees_on_common_binaries_and_improves_objective() {
        // 8-binary problem with two independent assignment pairs + 4 common binaries:
        //   min 10*x0 + 2*x1 + 10*x2 + 1*x3 + 5*x4 + 5*x5 + 5*x6 + 5*x7
        //   s.t. x0 + x1 = 1, x2 + x3 = 1, x4 + x5 = 1, x6 + x7 = 1.
        // Incumbent A: (1, 0, 0, 1,  0, 1, 0, 1) -> obj = 10 + 1 + 5 + 5 = 21.
        // Incumbent B: (0, 1, 1, 0,  0, 1, 0, 1) -> obj =  2 + 10 + 5 + 5 = 22.
        // They agree on x4..x7 (50% fixed) and disagree on x0..x3 (50% free).
        // Crossover fixes x4..x7 and solves x0..x3 to find (0, 1, 0, 1,  0, 1, 0, 1) -> obj = 13!
        let costs = [10.0, 2.0, 10.0, 1.0, 5.0, 5.0, 5.0, 5.0];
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
        let rows: Vec<ConstraintRow> = (0..4)
            .map(|p| ConstraintRow {
                name: format!("pair{p}"),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx((2 * p) as u32), ColIdx((2 * p + 1) as u32)],
                vals: vec![1.0, 1.0],
            })
            .collect();
        let prob = MipProblem::new(
            "crossover_lns_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let map = PresolveMap {
            orig_num_vars: 8,
            reduced_to_orig: (0..8).collect(),
            fixed_values: vec![None; 8],
            postsolve_ops: Vec::new(),
        };
        let (lb, ub) = (vec![0.0; 8], vec![1.0; 8]);
        let lp_primal = vec![0.5; 8];
        let inc_a = vec![1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
        let inc_b = vec![0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0];
        assert_eq!(verify_original_solution(&prob, &inc_a), Some(21.0));
        assert_eq!(verify_original_solution(&prob, &inc_b), Some(22.0));

        let toggles = SolverToggles::default();
        let req = SubMipReq {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            cur_lb: &lb,
            cur_ub: &ub,
            lp_primal: &lp_primal,
            lp_reduced_costs: None,
            max_nodes: 40,
            max_lp_iters: None,
            budget: Budget::deterministic(Some(40), Some(1_000)),
            seed: 42,
            toggles: &toggles,
            root_lp_iters: 16_000,
        };
        let (mut it1, mut tel1) = (0u64, LpTelemetry::default());
        let res1 = try_crossover_submip(&req, &inc_a, &inc_b, &mut it1, &mut tel1);
        let (mut it2, mut tel2) = (0u64, LpTelemetry::default());
        let res2 = try_crossover_submip(&req, &inc_a, &inc_b, &mut it2, &mut tel2);

        assert_eq!(res1, res2, "Crossover LNS must be deterministic");
        assert_eq!(res1.fixing_rate_pct, Some(50.0));
        assert!(res1.solution.is_some());
        if let Some((obj, sol)) = res1.solution {
            assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
            assert!(
                (obj - 13.0).abs() < 1e-6,
                "expected combined optimum 13.0, got {obj}"
            );
            assert_eq!(
                &sol[4..8],
                &[0.0, 1.0, 0.0, 1.0],
                "common binaries stay fixed"
            );
        }
        assert_eq!(scaled_rins_lp_cap(0, false), 5_000);
        assert_eq!(scaled_rins_lp_cap(16_000, false), 8_000);
        assert_eq!(scaled_rins_lp_cap(40_000, false), 12_000);
    }
}
