//! Relaxed-fixing and bound-propagating compact sub-MIP extraction helpers for RINS/RENS.

use crate::index::ColIdx;
use crate::problem::{ConstraintRow, MipProblem, ObjSense, VarType, Variable};
use crate::search::BOUND_TOL;
use crate::search::submip::SubMipReq;
use crate::stats::HeurOutcome;

const RINS_MAX_UNFIXED_BINS: usize = 350;
const RINS_ADAPTIVE_MAX_UNFIXED_BINS: usize = 1_500;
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
        RINS_ADAPTIVE_MAX_UNFIXED_BINS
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
    let jit_w = if max_rc > 1e-9 { 0.35 } else { 1.5 };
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
            let h = det_tie_hash(req.seed, j);
            let jitter = jit_w * ((h & 1023) as f64 / 1024.0);
            (j, row_score[j] + obj_b + rc_b + 0.25 * diff + jitter, h)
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

/// Compact sub-MIP with fixed and propagated variables substituted out.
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
fn apply_tighten_ub(is_int: bool, lb: f64, ub: &mut f64, cand: f64) -> Option<bool> {
    let b = if is_int { (cand + 1e-6).floor() } else { cand };
    if b < lb - PROP_FEAS_TOL {
        return None;
    }
    let b = b.max(lb);
    let fixes = b - lb <= BOUND_TOL;
    let signif = !ub.is_finite() || (*ub - b) > 1e-4 * (1.0 + ub.abs());
    if b < *ub - 1e-7 && (fixes || is_int || signif) {
        *ub = b;
        Some(true)
    } else {
        Some(false)
    }
}

#[inline]
fn apply_tighten_lb(is_int: bool, lb: &mut f64, ub: f64, cand: f64) -> Option<bool> {
    let b = if is_int { (cand - 1e-6).ceil() } else { cand };
    if b > ub + PROP_FEAS_TOL {
        return None;
    }
    let b = b.min(ub);
    let fixes = ub - b <= BOUND_TOL;
    let signif = !lb.is_finite() || (b - *lb) > 1e-4 * (1.0 + lb.abs());
    if b > *lb + 1e-7 && (fixes || is_int || signif) {
        *lb = b;
        Some(true)
    } else {
        Some(false)
    }
}

fn row_activity_bounds(row: &ConstraintRow, lb: &[f64], ub: &[f64]) -> (f64, usize, f64, usize) {
    let (mut min_act, mut max_act, mut min_inf, mut max_inf) = (0.0_f64, 0.0_f64, 0usize, 0usize);
    for (&col, &a) in row.cols.iter().zip(row.vals.iter()) {
        if a.abs() <= 1e-12 {
            continue;
        }
        let c = col.as_usize();
        let (lo_x, hi_x) = if a > 0.0 {
            (lb[c], ub[c])
        } else {
            (ub[c], lb[c])
        };
        if lo_x.is_finite() {
            min_act += a * lo_x;
        } else {
            min_inf += 1;
        }
        if hi_x.is_finite() {
            max_act += a * hi_x;
        } else {
            max_inf += 1;
        }
    }
    (min_act, min_inf, max_act, max_inf)
}

#[derive(Clone, Copy)]
struct SideProp {
    bound: f64,
    act: f64,
    inf_cnt: usize,
    is_rhs: bool,
}

fn tighten_from_side(
    row: &ConstraintRow,
    is_int: &[bool],
    lb: &mut [f64],
    ub: &mut [f64],
    side: SideProp,
) -> Option<usize> {
    if !side.bound.is_finite()
        || side.inf_cnt > 1
        || !side.act.is_finite()
        || side.act.abs() > PROP_ACT_LIMIT
        || side.bound.abs() > PROP_ACT_LIMIT
    {
        return Some(0);
    }
    let mut changed = 0usize;
    for (&col, &a) in row.cols.iter().zip(row.vals.iter()) {
        if a.abs() <= 1e-9 {
            continue;
        }
        let c = col.as_usize();
        if ub[c] - lb[c] <= BOUND_TOL {
            continue;
        }
        let ref_x = if (a > 0.0) == side.is_rhs {
            lb[c]
        } else {
            ub[c]
        };
        let term_inf = !ref_x.is_finite();
        if side.inf_cnt == 1 && !term_inf {
            continue;
        }
        let rest = if term_inf {
            side.act
        } else {
            side.act - a * ref_x
        };
        let cand = (side.bound - rest) / a;
        if !cand.is_finite() {
            continue;
        }
        let tighten_ub = (a > 0.0) == side.is_rhs;
        let res = if tighten_ub {
            apply_tighten_ub(is_int[c], lb[c], &mut ub[c], cand)?
        } else {
            apply_tighten_lb(is_int[c], &mut lb[c], ub[c], cand)?
        };
        if res {
            changed += 1;
        }
    }
    Some(changed)
}

/// Fast O(nnz) iterative row-activity bound propagation over fixed sub-MIP bounds.
/// Returns `false` if the fixed bounds are proven infeasible.
fn propagate_submip_bounds(
    reduced: &MipProblem,
    lb: &mut [f64],
    ub: &mut [f64],
    budget: CompactPropBudget,
) -> bool {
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
                    return true;
                }
                entry_visits = next;
            }
            let (min_act, min_inf, max_act, max_inf) = row_activity_bounds(row, lb, ub);
            if (max_inf == 0 && row.lhs.is_finite() && max_act < row.lhs - PROP_FEAS_TOL)
                || (min_inf == 0 && row.rhs.is_finite() && min_act > row.rhs + PROP_FEAS_TOL)
            {
                return false;
            }
            let rhs_side = SideProp {
                bound: row.rhs,
                act: min_act,
                inf_cnt: min_inf,
                is_rhs: true,
            };
            let Some(rhs_chg) = tighten_from_side(row, &is_int, lb, ub, rhs_side) else {
                return false;
            };
            changed += rhs_chg;
            if rhs_chg == 0 {
                let lhs_side = SideProp {
                    bound: row.lhs,
                    act: max_act,
                    inf_cnt: max_inf,
                    is_rhs: false,
                };
                let Some(lhs_chg) = tighten_from_side(row, &is_int, lb, ub, lhs_side) else {
                    return false;
                };
                changed += lhs_chg;
            }
        }
        if changed == 0 {
            break;
        }
    }
    true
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
    let mut remaining = super::MAX_COMPACT_NNZ;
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

/// Propagates fixed bounds, substitutes all fixed columns (`ub - lb <= BOUND_TOL`)
/// into row bounds, drops trivially redundant rows, and returns a compact `MipProblem`
/// over only the remaining free columns and active rows.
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
    if !propagate_submip_bounds(reduced, &mut prop_lb, &mut prop_ub, budget) {
        return Err(HeurOutcome::Infeasible);
    }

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
    use crate::presolve::PresolveMap;
    use crate::problem::RowSense;
    use crate::toggles::SolverToggles;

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
            propagate_submip_bounds(&prob, &mut prop_lb, &mut prop_ub, tight),
            "entry-visit exhaustion must return true (sound partial bounds), never false infeasible"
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
        assert!(propagate_submip_bounds(
            &prob,
            &mut zero_lb,
            &mut zero_ub,
            zero_budget
        ));
        assert_eq!(zero_ub, ub);

        let partial = build_compact_rins_submip_budgeted(&prob, &lb, &ub, 30, 30, tight);
        let full = build_compact_rins_submip(&prob, &lb, &ub, 30, 30);
        assert!(partial.is_ok() && full.is_ok());
        if let (Ok(partial), Ok(full)) = (partial, full) {
            assert_eq!(full.mip.num_vars(), 1);
            assert_eq!(partial.mip.num_vars(), 17);
        }
    }
}
