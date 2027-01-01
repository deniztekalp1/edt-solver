//! RENS infeasibility retry, Crossover LNS, and root-LP-scaled sub-MIP iteration caps.

use super::{
    LARGE_PARENT_MAX_NODES, SubMipBudgetMode, SubMipCaps, SubMipOutcome, SubMipReq,
    budget_skip_outcome, can_scan_neighborhood, compact_submip_for_parent, fixing_rate_pct,
    is_large_parent, large_parent_lp_cap, large_parent_passes_screen, rens_caps, rins_caps,
    solve_compact_submip,
};
use super::{
    det_tie_hash, max_finite_rc, rc_release_term, relax_rins_binaries_to_free_pct, unfix_top_scored,
};
use crate::index::ColIdx;
use crate::problem::VarType;
use crate::problem::{ConstraintRow, MipProblem, Variable};
use crate::row_activity::{RowActivity, scan_col_idx};
use crate::search::BOUND_TOL;
use crate::stats::{HeurOutcome, LpTelemetry};

const RENS_INFEAS_RETRY_UNFIX_PCT: usize = 30;
const RENS_INFEAS_RETRY_STAGE1_UNFIX: usize = 320;
const RENS_INFEAS_RETRY_STAGE2_EXTRA: usize = 880;
const RENS_STAGE2_WIDE_PARENT_VARS: usize = 20_000;
const RENS_STAGE2_WIDE_COMPACT_VARS: usize = 900;
const RENS_STAGE2_STANDARD_LP_CAP: u64 = 1_500;
const LPFACE_MAX_FREE_INTS: usize = 2_500;
const LPFACE_RC_TOL: f64 = 1e-6;

#[inline]
const fn should_skip_rens_stage2(
    stage_idx: usize,
    budget_mode: SubMipBudgetMode,
    reduced_vars: usize,
    compact_vars: usize,
) -> bool {
    stage_idx == 1
        && matches!(budget_mode, SubMipBudgetMode::Standard)
        && reduced_vars > RENS_STAGE2_WIDE_PARENT_VARS
        && compact_vars > RENS_STAGE2_WIDE_COMPACT_VARS
}

#[inline]
fn rens_stage_lp_cap(stage_idx: usize, budget_mode: SubMipBudgetMode, rem_after: u64) -> u64 {
    if stage_idx == 1 && matches!(budget_mode, SubMipBudgetMode::Standard) {
        rem_after.min(RENS_STAGE2_STANDARD_LP_CAP)
    } else {
        rem_after
    }
}

pub(super) fn precheck_submip(
    req: &SubMipReq<'_>,
    lp_iters: u64,
) -> Result<(usize, bool, Option<u64>), SubMipOutcome> {
    if req.max_lp_iters == Some(0) {
        return Err(SubMipOutcome::skipped(HeurOutcome::LpIterLimit, None));
    }
    if req.budget.is_stopped() || req.budget.lp_iters_exceeded(lp_iters) {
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

pub(in crate::search) fn effective_submip_limits(
    req: &SubMipReq<'_>,
    compact_vars: usize,
    compact_nnz: usize,
    lp_cap_override: Option<u64>,
    is_rens: bool,
) -> (u64, u64) {
    let huge_sub = compact_vars > 25_000 || compact_nnz > 200_000;
    let large_sub = compact_vars > 4_000 || compact_nnz > 60_000;
    let mut max_nodes = if huge_sub {
        req.max_nodes.min(20)
    } else if large_sub {
        req.max_nodes.min(40)
    } else {
        req.max_nodes
    };
    let (lo, hi, num, den) = match (is_rens, req.budget_mode, large_sub, huge_sub) {
        (_, SubMipBudgetMode::Expanded, _, true) => (4_000, 12_000, 1, 2),
        (true, SubMipBudgetMode::Expanded, true, false) => (5_000, 16_000, 2, 3),
        (true, SubMipBudgetMode::Expanded, false, false) => (8_000, 22_000, 1, 1),
        (true, SubMipBudgetMode::Standard, _, true) => (3_500, 4_500, 1, 2),
        (true, SubMipBudgetMode::Standard, true, false) => (4_500, 4_500, 1, 1),
        (true, SubMipBudgetMode::Standard, false, false) => (6_000, 6_000, 1, 1),
        (false, SubMipBudgetMode::Expanded, true, false) => (5_000, 15_000, 1, 2),
        (false, SubMipBudgetMode::Expanded, false, false) => (10_000, 24_000, 1, 1),
        (false, SubMipBudgetMode::Standard, _, true) => (3_500, 8_000, 1, 3),
        (false, SubMipBudgetMode::Standard, true, false) => (3_500, 9_000, 1, 3),
        (false, SubMipBudgetMode::Standard, false, false) => (5_000, 12_000, 1, 2),
    };
    let mut lp_cap = (req.root_lp_iters.saturating_mul(num) / den).clamp(lo, hi);
    if large_sub && let Some(cap) = lp_cap_override {
        max_nodes = max_nodes.min(LARGE_PARENT_MAX_NODES);
        lp_cap = lp_cap.min(cap);
    }
    lp_cap = lp_cap.min(req.max_lp_iters.unwrap_or(u64::MAX));
    (max_nodes, lp_cap)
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

fn build_lpface_bounds(req: &SubMipReq<'_>, int_cnt: usize) -> Option<(Vec<f64>, Vec<f64>, usize)> {
    let rcs = req.lp_reduced_costs?;
    let n = req.reduced.num_vars();
    if rcs.len() < n {
        return None;
    }
    let (mut lb, mut ub) = (req.cur_lb.to_vec(), req.cur_ub.to_vec());
    let mut fixed_cnt = 0usize;
    let mut on_face_integral: Vec<(usize, f64, f64, u64)> = Vec::new();
    for j in 0..n {
        if !matches!(
            req.reduced.vars[j].var_type,
            VarType::Binary | VarType::Integer
        ) {
            continue;
        }
        let x = req.lp_primal[j];
        let r = x.round();
        let rc = rcs[j];
        let integral =
            (x - r).abs() <= 1e-6 && r >= req.cur_lb[j] - 1e-9 && r <= req.cur_ub[j] + 1e-9;
        if integral {
            let off_face = rc.is_finite()
                && (((r - req.cur_lb[j]).abs() <= 1e-6 && rc > LPFACE_RC_TOL)
                    || ((req.cur_ub[j] - r).abs() <= 1e-6 && rc < -LPFACE_RC_TOL));
            if off_face {
                (lb[j], ub[j]) = (r, r);
                fixed_cnt += 1;
            } else {
                let score = if rc.is_finite() { rc.abs() } else { 0.0 };
                let h = det_tie_hash(req.seed.wrapping_add(0xFACE), j);
                on_face_integral.push((j, r, score, h));
            }
        } else {
            let (fl, cl) = (x.floor().max(req.cur_lb[j]), x.ceil().min(req.cur_ub[j]));
            if fl <= cl + 1e-9 {
                (lb[j], ub[j]) = (fl, cl);
            }
        }
    }
    let min_fixed = (int_cnt * 35).div_ceil(100);
    let target_fixed = min_fixed.max(int_cnt.saturating_sub(LPFACE_MAX_FREE_INTS));
    if fixed_cnt < target_fixed && !on_face_integral.is_empty() {
        on_face_integral.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| {
                    req.reduced.vars[b.0]
                        .obj
                        .abs()
                        .total_cmp(&req.reduced.vars[a.0].obj.abs())
                })
                .then_with(|| a.3.cmp(&b.3))
                .then_with(|| a.0.cmp(&b.0))
        });
        for (j, r, _, _) in on_face_integral {
            if fixed_cnt >= target_fixed {
                break;
            }
            (lb[j], ub[j]) = (r, r);
            fixed_cnt += 1;
        }
    }
    Some((lb, ub, fixed_cnt))
}

fn try_lpface_rens_fallback(
    req: &SubMipReq<'_>,
    int_cnt: usize,
    prev_fixed_cnt: usize,
    rem_local_lp_cap: u64,
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> Option<SubMipOutcome> {
    let (lb, ub, fixed_cnt) = build_lpface_bounds(req, int_cnt)?;
    let free_ints = int_cnt.saturating_sub(fixed_cnt);
    if free_ints < 2 || fixed_cnt * 100 < int_cnt * 20 || fixed_cnt + 4 >= prev_fixed_cnt {
        return None;
    }
    let (max_vars, max_rows) = rens_caps(int_cnt, fixed_cnt);
    let compact =
        compact_submip_for_parent(req.reduced, &lb, &ub, max_vars, max_rows, false).ok()?;
    let fix_pct = fixing_rate_pct(fixed_cnt, int_cnt);
    let mut sub_req = *req;
    sub_req.seed = req.seed.wrapping_add(0x7F4A_7C15);
    sub_req.max_nodes = sub_req.max_nodes.min(60);
    let caps = SubMipCaps {
        max_vars,
        max_rows,
        local_lp_iter_cap: Some(rem_local_lp_cap),
    };
    Some(solve_compact_submip(
        &sub_req, &compact, caps, fix_pct, lp_iters, lp_tel,
    ))
}

pub(super) fn retry_infeasible_rens(
    req: &SubMipReq<'_>,
    bounds: (&mut [f64], &mut [f64]),
    counts: (usize, usize),
    fixed_cnt: &mut usize,
    rem_local_lp_cap: u64,
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> Option<SubMipOutcome> {
    let (int_cnt, orig_fixed_cnt) = counts;
    if rem_local_lp_cap < 200 || req.budget.is_stopped() || req.budget.lp_iters_exceeded(*lp_iters)
    {
        return None;
    }
    let before_lp = *lp_iters;
    if let Some(face_res) = try_lpface_rens_fallback(
        req,
        int_cnt,
        orig_fixed_cnt,
        rem_local_lp_cap,
        lp_iters,
        lp_tel,
    ) {
        let used = lp_iters.saturating_sub(before_lp);
        if face_res.outcome != HeurOutcome::Infeasible
            || used > rem_local_lp_cap / 2
            || rem_local_lp_cap.saturating_sub(used) < 200
        {
            return Some(face_res);
        }
    }
    let (sub_lb, sub_ub) = bounds;
    let mut last_res: Option<SubMipOutcome> = None;
    for (stage_idx, stage_cap) in [
        RENS_INFEAS_RETRY_STAGE1_UNFIX,
        RENS_INFEAS_RETRY_STAGE2_EXTRA,
    ]
    .into_iter()
    .enumerate()
    {
        let rem_after = rem_local_lp_cap.saturating_sub(lp_iters.saturating_sub(before_lp));
        if rem_after < 200 || req.budget.is_stopped() || req.budget.lp_iters_exceeded(*lp_iters) {
            break;
        }
        let unfixed = relax_rens_infeasible_binaries(
            req,
            (sub_lb, sub_ub),
            fixed_cnt,
            RENS_INFEAS_RETRY_UNFIX_PCT,
            stage_cap,
        );
        if unfixed == 0 {
            break;
        }
        let (max_vars, max_rows) = rens_caps(int_cnt, *fixed_cnt);
        let Ok(compact) =
            compact_submip_for_parent(req.reduced, sub_lb, sub_ub, max_vars, max_rows, false)
        else {
            continue;
        };
        if should_skip_rens_stage2(
            stage_idx,
            req.budget_mode,
            req.reduced.num_vars(),
            compact.mip.num_vars(),
        ) {
            break;
        }
        let fix_pct = fixing_rate_pct(*fixed_cnt, int_cnt);
        let mut sub_req = *req;
        sub_req.seed = req
            .seed
            .wrapping_add(0x9E37_79B9)
            .wrapping_add((stage_idx as u64) * 0x517C_C1B7);
        sub_req.max_nodes = sub_req.max_nodes.min(50);
        let stage_lp_cap = rens_stage_lp_cap(stage_idx, req.budget_mode, rem_after);
        let caps = SubMipCaps {
            max_vars,
            max_rows,
            local_lp_iter_cap: Some(stage_lp_cap),
        };
        let stage_before = *lp_iters;
        let res = solve_compact_submip(&sub_req, &compact, caps, fix_pct, lp_iters, lp_tel);
        let stage_used = lp_iters.saturating_sub(stage_before);
        if res.outcome != HeurOutcome::Infeasible || stage_used > stage_lp_cap / 2 {
            return Some(res);
        }
        last_res = Some(res);
    }
    last_res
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
    let (n, large_parent, lp_cap_override) = match precheck_submip(req, *lp_iters) {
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
            0,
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
    let mut sub_req = *req;
    let (eff_nodes, local_lp_cap) = effective_submip_limits(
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

const PROP_MAX_PASSES: usize = 6;
const PROP_ACT_LIMIT: f64 = 1e12;
const PROP_FEAS_TOL: f64 = 1e-5;

#[derive(Clone, Copy)]
pub(super) struct CompactPropBudget {
    pub(super) max_passes: usize,
    pub(super) max_entry_visits: usize,
}

impl CompactPropBudget {
    pub(super) const STANDARD: Self = Self {
        max_passes: PROP_MAX_PASSES,
        max_entry_visits: usize::MAX,
    };
}

pub(in crate::search) struct CompactSubMip {
    pub(in crate::search) mip: MipProblem,
    pub(super) sub_to_red: Vec<usize>,
    pub(super) fixed_vals: Vec<f64>,
}

impl CompactSubMip {
    pub(in crate::search) fn expand(&self, sub_sol: &[f64]) -> Vec<f64> {
        let mut out = self.fixed_vals.clone();
        for (&red_j, &val) in self.sub_to_red.iter().zip(sub_sol.iter()) {
            out[red_j] = val;
        }
        out
    }
}

#[inline]
fn apply_tighten_bound(
    is_int: bool,
    tighten_ub: bool,
    lb: &mut f64,
    ub: &mut f64,
    cand: f64,
) -> Option<bool> {
    if tighten_ub {
        let b = if is_int { (cand + 1e-6).floor() } else { cand };
        if b < *lb - PROP_FEAS_TOL {
            return None;
        }
        let b = b.max(*lb);
        let signif = b - *lb <= BOUND_TOL
            || is_int
            || !ub.is_finite()
            || (*ub - b) > 1e-4 * (1.0 + ub.abs());
        if b < *ub - 1e-7 && signif {
            *ub = b;
            return Some(true);
        }
    } else {
        let b = if is_int { (cand - 1e-6).ceil() } else { cand };
        if b > *ub + PROP_FEAS_TOL {
            return None;
        }
        let b = b.min(*ub);
        let signif = *ub - b <= BOUND_TOL
            || is_int
            || !lb.is_finite()
            || (b - *lb) > 1e-4 * (1.0 + lb.abs());
        if b > *lb + 1e-7 && signif {
            *lb = b;
            return Some(true);
        }
    }
    Some(false)
}

fn tighten_from_side(
    row: &ConstraintRow,
    act: RowActivity,
    is_rhs: bool,
    is_int: &[bool],
    lb: &mut [f64],
    ub: &mut [f64],
) -> Option<usize> {
    let (bound, fin_act, inf_cnt) = if is_rhs {
        (row.rhs, act.fin_min, act.inf_min)
    } else {
        (row.lhs, act.fin_max, act.inf_max)
    };
    if !bound.is_finite()
        || inf_cnt > 1
        || !fin_act.is_finite()
        || fin_act.abs() > PROP_ACT_LIMIT
        || bound.abs() > PROP_ACT_LIMIT
    {
        return Some(0);
    }
    let mut changed = 0usize;
    for (&col, &a) in row.cols.iter().zip(row.vals.iter()) {
        let c = col.as_usize();
        if a.abs() <= 1e-9 || ub[c] - lb[c] <= BOUND_TOL {
            continue;
        }
        let rest = if is_rhs {
            act.min_without(a, lb[c], ub[c])
        } else {
            act.max_without(a, lb[c], ub[c])
        };
        let Some(rest) = rest else {
            continue;
        };
        let cand = (bound - rest) / a;
        if cand.is_finite()
            && apply_tighten_bound(is_int[c], (a > 0.0) == is_rhs, &mut lb[c], &mut ub[c], cand)?
        {
            changed += 1;
        }
    }
    Some(changed)
}

pub(super) fn propagate_submip_bounds(
    reduced: &MipProblem,
    lb: &mut [f64],
    ub: &mut [f64],
    budget: CompactPropBudget,
) -> Result<(), HeurOutcome> {
    let is_int: Vec<bool> = reduced
        .vars
        .iter()
        .map(|v| matches!(v.var_type, VarType::Binary | VarType::Integer))
        .collect();
    let mut entry_visits = 0usize;

    for _pass in 0..budget.max_passes {
        let mut changed = 0usize;
        for row in &reduced.rows {
            if budget.max_entry_visits < usize::MAX {
                let next = entry_visits.saturating_add(row.cols.len());
                if entry_visits >= budget.max_entry_visits || next > budget.max_entry_visits {
                    return Ok(());
                }
                entry_visits = next;
            }
            let act = scan_col_idx(&row.cols, &row.vals, lb, ub);
            if (act.inf_max == 0 && row.lhs.is_finite() && act.fin_max < row.lhs - PROP_FEAS_TOL)
                || (act.inf_min == 0
                    && row.rhs.is_finite()
                    && act.fin_min > row.rhs + PROP_FEAS_TOL)
            {
                return Err(HeurOutcome::Infeasible);
            }
            let Some(rhs_chg) = tighten_from_side(row, act, true, &is_int, lb, ub) else {
                return Err(HeurOutcome::Infeasible);
            };
            changed += rhs_chg;
            if rhs_chg == 0 {
                let Some(lhs_chg) = tighten_from_side(row, act, false, &is_int, lb, ub) else {
                    return Err(HeurOutcome::Infeasible);
                };
                changed += lhs_chg;
            }
        }
        if changed == 0 {
            break;
        }
    }
    Ok(())
}

fn build_compact_rows(
    reduced: &MipProblem,
    red_to_sub: &[usize],
    fixed_vals: &[f64],
    prop_lb: &[f64],
    prop_ub: &[f64],
    max_active_rows: usize,
) -> Result<Vec<ConstraintRow>, HeurOutcome> {
    let mut rows = Vec::new();
    let mut remaining = crate::search::submip::MAX_COMPACT_NNZ;
    for row in &reduced.rows {
        let (mut fixed_act, mut rem_min, mut rem_max) = (0.0_f64, 0.0_f64, 0.0_f64);
        let (mut rem_min_inf, mut rem_max_inf) = (false, false);
        let (mut cols, mut vals) = (Vec::new(), Vec::new());
        for (&col, &a) in row.cols.iter().zip(row.vals.iter()) {
            let c = col.as_usize();
            let sub_c = red_to_sub[c];
            if sub_c == usize::MAX {
                fixed_act += a * fixed_vals[c];
            } else {
                cols.push(ColIdx(sub_c as u32));
                vals.push(a);
                let (lo_x, hi_x) = if a >= 0.0 {
                    (prop_lb[c], prop_ub[c])
                } else {
                    (prop_ub[c], prop_lb[c])
                };
                if lo_x.is_finite() {
                    rem_min += a * lo_x;
                } else {
                    rem_min_inf = true;
                }
                if hi_x.is_finite() {
                    rem_max += a * hi_x;
                } else {
                    rem_max_inf = true;
                }
            }
        }
        let lhs = if row.lhs.is_finite() {
            row.lhs - fixed_act
        } else {
            f64::NEG_INFINITY
        };
        let rhs = if row.rhs.is_finite() {
            row.rhs - fixed_act
        } else {
            f64::INFINITY
        };
        if cols.is_empty() {
            if (lhs.is_finite() && lhs > PROP_FEAS_TOL) || (rhs.is_finite() && rhs < -PROP_FEAS_TOL)
            {
                return Err(HeurOutcome::Infeasible);
            }
            continue;
        }
        let lhs_red = !lhs.is_finite() || (!rem_min_inf && rem_min >= lhs - 1e-7);
        let rhs_red = !rhs.is_finite() || (!rem_max_inf && rem_max <= rhs + 1e-7);
        if lhs_red && rhs_red {
            continue;
        }
        if rows.len() >= max_active_rows {
            return Err(HeurOutcome::CompactCapExceeded);
        }
        remaining = remaining
            .checked_sub(cols.len())
            .ok_or(HeurOutcome::CompactCapExceeded)?;
        rows.push(ConstraintRow {
            name: row.name.clone(),
            sense: row.sense,
            lhs,
            rhs,
            cols,
            vals,
        });
    }
    Ok(rows)
}

pub(in crate::search) fn build_compact_rins_submip(
    reduced: &MipProblem,
    lb: &[f64],
    ub: &[f64],
    max_free_vars: usize,
    max_active_rows: usize,
) -> Result<CompactSubMip, HeurOutcome> {
    build_compact_rins_submip_budgeted(
        reduced,
        lb,
        ub,
        max_free_vars,
        max_active_rows,
        CompactPropBudget::STANDARD,
    )
}

pub(super) fn build_compact_rins_submip_budgeted(
    reduced: &MipProblem,
    lb: &[f64],
    ub: &[f64],
    max_free_vars: usize,
    max_active_rows: usize,
    budget: CompactPropBudget,
) -> Result<CompactSubMip, HeurOutcome> {
    let (mut prop_lb, mut prop_ub) = (lb.to_vec(), ub.to_vec());
    propagate_submip_bounds(reduced, &mut prop_lb, &mut prop_ub, budget)?;

    let n = reduced.num_vars();
    let (mut red_to_sub, mut sub_to_red, mut fixed_vals) =
        (vec![usize::MAX; n], Vec::new(), vec![0.0_f64; n]);
    let (mut vars, mut obj_offset) = (Vec::new(), reduced.obj_offset);

    for j in 0..n {
        if prop_lb[j].is_finite()
            && prop_ub[j].is_finite()
            && (prop_ub[j] - prop_lb[j]) <= BOUND_TOL
        {
            let v = prop_lb[j];
            fixed_vals[j] = v;
            obj_offset += reduced.vars[j].obj * v;
        } else {
            let sub_j = sub_to_red.len();
            if sub_j >= max_free_vars {
                return Err(HeurOutcome::CompactCapExceeded);
            }
            red_to_sub[j] = sub_j;
            sub_to_red.push(j);
            let orig_v = &reduced.vars[j];
            vars.push(Variable {
                name: orig_v.name.clone(),
                var_type: orig_v.var_type,
                lb: prop_lb[j],
                ub: prop_ub[j],
                obj: orig_v.obj,
            });
        }
    }
    if sub_to_red.is_empty() || !obj_offset.is_finite() {
        return Err(HeurOutcome::SkippedNoDisagreement);
    }

    let rows = build_compact_rows(
        reduced,
        &red_to_sub,
        &fixed_vals,
        &prop_lb,
        &prop_ub,
        max_active_rows,
    )?;
    let mip = MipProblem::new(
        reduced.name.clone(),
        reduced.obj_name.clone(),
        reduced.obj_sense,
        obj_offset,
        vars,
        rows,
    );
    Ok(CompactSubMip {
        mip,
        sub_to_red,
        fixed_vals,
    })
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
            budget_mode: SubMipBudgetMode::Standard,
            budget: Budget::deterministic(Some(40), Some(1_000)),
            seed: 42,
            toggles: &toggles,
            root_lp_iters: 0,
            primal_cutoff: None,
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
            budget_mode: SubMipBudgetMode::Standard,
            budget: Budget::deterministic(Some(40), Some(1_000)),
            seed: 42,
            toggles: &toggles,
            root_lp_iters: 16_000,
            primal_cutoff: None,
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
    }

    #[test]
    fn effective_submip_limits_respects_budget_mode_and_share_cap() {
        let prob = make_lpface_test_mip();
        let map = PresolveMap {
            orig_num_vars: 12,
            reduced_to_orig: (0..12).collect(),
            fixed_values: vec![None; 12],
            postsolve_ops: Vec::new(),
        };
        let (lb, ub, lp_primal) = (vec![0.0; 12], vec![1.0; 12], vec![0.5; 12]);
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
            budget_mode: SubMipBudgetMode::Standard,
            budget: Budget::deterministic(Some(40), Some(1_000)),
            seed: 42,
            toggles: &toggles,
            root_lp_iters: 16_000,
            primal_cutoff: None,
        };
        assert_eq!(
            effective_submip_limits(&req, 500, 1_000, None, false).1,
            8_000
        );
        let req0 = SubMipReq {
            root_lp_iters: 0,
            ..req
        };
        assert_eq!(
            effective_submip_limits(&req0, 500, 1_000, None, false).1,
            5_000
        );
        let req_big = SubMipReq {
            root_lp_iters: 40_000,
            ..req
        };
        assert_eq!(
            effective_submip_limits(&req_big, 500, 1_000, None, false).1,
            12_000
        );
        assert_eq!(
            effective_submip_limits(&req_big, 30_000, 250_000, Some(600), true).1,
            600
        );
        let req_exp = SubMipReq {
            budget_mode: SubMipBudgetMode::Expanded,
            ..req_big
        };
        let (_, norm_lp) = effective_submip_limits(&req_exp, 500, 1_000, None, true);
        let (_, large_lp) = effective_submip_limits(&req_exp, 6_000, 80_000, None, true);
        let (_, huge_lp) = effective_submip_limits(&req_exp, 30_000, 250_000, None, true);
        assert!(norm_lp >= large_lp && large_lp >= huge_lp);
    }

    fn make_lpface_test_mip() -> MipProblem {
        let vars: Vec<Variable> = (0..12)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: if j < 6 { 1.0 } else { 6.0 },
            })
            .collect();
        let mut rows = vec![ConstraintRow {
            name: "part".into(),
            sense: RowSense::Eq,
            lhs: 2.0,
            rhs: 2.0,
            cols: (0..6).map(ColIdx).collect(),
            vals: vec![1.0; 6],
        }];
        for (idx, cols) in [[0, 1, 2], [1, 2, 3], [0, 2, 3], [0, 1, 3]]
            .into_iter()
            .enumerate()
        {
            rows.push(ConstraintRow {
                name: format!("trap_{idx}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.0,
                cols: cols.into_iter().map(ColIdx).collect(),
                vals: vec![1.0; 3],
            });
        }
        rows.push(ConstraintRow {
            name: "subopt".into(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 3.0,
            cols: (6..12).map(ColIdx).collect(),
            vals: vec![1.0; 6],
        });
        MipProblem::new(
            "lpface_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn lpface_rens_fallback_recovers_optimal_on_degenerate_set_partitioning() {
        let prob = make_lpface_test_mip();
        let map = PresolveMap {
            orig_num_vars: 12,
            reduced_to_orig: (0..12).collect(),
            fixed_values: vec![None; 12],
            postsolve_ops: Vec::new(),
        };
        let (lb, ub) = (vec![0.0; 12], vec![1.0; 12]);
        let lp_primal = vec![0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let lp_rcs = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0];
        let toggles = SolverToggles::default();
        let req = SubMipReq {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            cur_lb: &lb,
            cur_ub: &ub,
            lp_primal: &lp_primal,
            lp_reduced_costs: Some(&lp_rcs),
            max_nodes: 40,
            max_lp_iters: None,
            budget_mode: SubMipBudgetMode::Standard,
            budget: Budget::deterministic(Some(40), Some(2_000)),
            seed: 42,
            toggles: &toggles,
            root_lp_iters: 100,
            primal_cutoff: None,
        };
        let (mut it1, mut tel1) = (0u64, LpTelemetry::default());
        let res1 = try_rens_submip(&req, &mut it1, &mut tel1);
        let (mut it2, mut tel2) = (0u64, LpTelemetry::default());
        let res2 = try_rens_submip(&req, &mut it2, &mut tel2);

        assert_eq!(res1, res2, "LP-Face RENS fallback must be deterministic");
        assert!(
            res1.solution.is_some(),
            "LP-Face fallback must free zero-RC x4/x5 and recover feasibility, got {:?}",
            res1.outcome
        );
        if let Some((obj, sol)) = res1.solution {
            assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
            assert!(
                (obj - 2.0).abs() <= 1e-6,
                "expected optimal obj 2.0, got {obj}"
            );
            assert!(sol[6..12].iter().all(|&v| v.abs() <= 1e-6));
        }
    }

    #[test]
    fn rens_stage2_wide_parent_guard_and_lp_cap_match_mode_thresholds() {
        assert!(!should_skip_rens_stage2(
            0,
            SubMipBudgetMode::Standard,
            72_732,
            1_300
        ));
        assert!(should_skip_rens_stage2(
            1,
            SubMipBudgetMode::Standard,
            20_001,
            901
        ));
        assert!(!should_skip_rens_stage2(
            1,
            SubMipBudgetMode::Standard,
            20_000,
            901
        ));
        assert!(!should_skip_rens_stage2(
            1,
            SubMipBudgetMode::Standard,
            20_001,
            900
        ));
        assert!(!should_skip_rens_stage2(
            1,
            SubMipBudgetMode::Expanded,
            72_732,
            1_300
        ));

        assert_eq!(
            rens_stage_lp_cap(0, SubMipBudgetMode::Standard, 5_000),
            5_000
        );
        assert_eq!(
            rens_stage_lp_cap(1, SubMipBudgetMode::Standard, 5_000),
            1_500
        );
        assert_eq!(rens_stage_lp_cap(1, SubMipBudgetMode::Standard, 800), 800);
        assert_eq!(
            rens_stage_lp_cap(1, SubMipBudgetMode::Expanded, 5_000),
            5_000
        );
    }

    fn make_staged_rens_mip(n: usize, key_col: usize, couple_key_to_frac: bool) -> MipProblem {
        let vars: Vec<Variable> = (0..n)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: if j == key_col { 5.0 } else { 1.0 },
            })
            .collect();
        let mut rows = vec![ConstraintRow {
            name: "trap_eq".into(),
            sense: RowSense::Eq,
            lhs: 2.0,
            rhs: 2.0,
            cols: vec![
                ColIdx(key_col as u32),
                ColIdx(0),
                ColIdx(1),
                ColIdx(2),
                ColIdx(3),
            ],
            vals: vec![2.0, 1.0, 1.0, 1.0, 1.0],
        }];
        for (idx, tri) in [[0, 1, 2], [1, 2, 3], [0, 2, 3], [0, 1, 3]]
            .into_iter()
            .enumerate()
        {
            rows.push(ConstraintRow {
                name: format!("c{idx}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.0,
                cols: tri.into_iter().map(ColIdx).collect(),
                vals: vec![1.0; 3],
            });
        }
        if !couple_key_to_frac {
            for d in 0..400usize {
                let col = 4 + d;
                rows.push(ConstraintRow {
                    name: format!("decoy{d}"),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 2.0,
                    cols: vec![ColIdx(0), ColIdx(col as u32)],
                    vals: vec![1.0, 1.0],
                });
            }
        }
        let start = if couple_key_to_frac { 5 } else { 404 };
        for base in (start..n.saturating_sub(4)).step_by(5) {
            if (base..base + 5).contains(&key_col) {
                continue;
            }
            rows.push(ConstraintRow {
                name: format!("g{base}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 3.0,
                cols: (base..base + 5).map(|c| ColIdx(c as u32)).collect(),
                vals: vec![1.0; 5],
            });
        }
        MipProblem::new(
            "rens_staged_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn rens_staged_retry_keeps_stage1_compact_and_escalates_to_stage2_when_needed() {
        let n = 1_600usize;
        let map = PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: vec![None; n],
            postsolve_ops: Vec::new(),
        };
        let (lb, ub) = (vec![0.0; n], vec![1.0; n]);
        let mut lp_primal = vec![0.0; n];
        lp_primal[0..4].fill(0.5);
        let toggles = SolverToggles::default();

        let prob_s1 = make_staged_rens_mip(n, 4, true);
        let req_s1 = SubMipReq {
            orig_problem: &prob_s1,
            reduced: &prob_s1,
            map: &map,
            cur_lb: &lb,
            cur_ub: &ub,
            lp_primal: &lp_primal,
            lp_reduced_costs: None,
            max_nodes: 40,
            max_lp_iters: None,
            budget_mode: SubMipBudgetMode::Standard,
            budget: Budget::deterministic(Some(40), Some(2_000)),
            seed: 42,
            toggles: &toggles,
            root_lp_iters: 100,
            primal_cutoff: None,
        };
        let (mut it1, mut tel1) = (0u64, LpTelemetry::default());
        let res_s1 = try_rens_submip(&req_s1, &mut it1, &mut tel1);
        assert!(
            res_s1.solution.is_some(),
            "Stage 1 (+320) must recover feasibility, got {:?}",
            res_s1.outcome
        );
        assert!(
            res_s1.compact_vars <= 700,
            "Stage 1 must stay compact (<= 700 vars), got {}",
            res_s1.compact_vars
        );

        let key_col = n - 1;
        let prob_s2 = make_staged_rens_mip(n, key_col, false);
        let mut rcs = vec![0.0; n];
        rcs[key_col] = 1_000.0;
        let req_s2 = SubMipReq {
            orig_problem: &prob_s2,
            reduced: &prob_s2,
            lp_reduced_costs: Some(&rcs),
            budget_mode: SubMipBudgetMode::Expanded,
            budget: Budget::deterministic(Some(40), Some(4_000)),
            ..req_s1
        };
        let (mut it2, mut tel2) = (0u64, LpTelemetry::default());
        let res_s2 = try_rens_submip(&req_s2, &mut it2, &mut tel2);
        assert!(
            res_s2.solution.is_some(),
            "Stage 2 (+880) must escalate and recover feasibility, got {:?}",
            res_s2.outcome
        );
        if let Some((obj, sol)) = res_s2.solution {
            assert_eq!(verify_original_solution(&prob_s2, &sol), Some(obj));
            assert!((sol[key_col] - 1.0).abs() < 1e-6);
        }
    }
}
