//! Relaxed-fixing and bound-propagating compact sub-MIP extraction helpers for RINS/RENS.
//!
//! When standard agreeing-variable fixing pins `> 85%` of free binary variables,
//! `relax_overfixed_rins_binaries` deterministically unfixes a prioritized subset
//! (preferring variables sharing tight rows with disagreeing variables or carrying
//! nonzero objective coefficients) to restore a tractable `25%..65%` free-binary
//! window. `build_compact_rins_submip` propagates fixed bounds through rows and
//! substitutes fixed variables directly into row bounds BEFORE checking sub-MIP
//! size caps, collapsing large structured models (e.g. VUB/flow/lot-sizing) into
//! small tractable sub-MIPs.

use crate::index::ColIdx;
use crate::problem::{ConstraintRow, MipProblem, ObjSense, VarType, Variable};
use crate::search::BOUND_TOL;
use crate::search::submip::SubMipReq;

const RINS_MAX_UNFIXED_BINS: usize = 350;
const PROP_MAX_PASSES: usize = 6;
const PROP_ACT_LIMIT: f64 = 1e12;
const PROP_FEAS_TOL: f64 = 1e-5;

#[inline]
fn det_tie_hash(seed: u64, col: usize) -> u64 {
    let mut z = seed
        .wrapping_add((col as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB)
}

/// Unfixes prioritized agreeing binaries when `> 85%` of free binaries are fixed,
/// restoring a tractable `25%..65%` free-binary window.
pub(super) fn relax_overfixed_rins_binaries(
    req: &SubMipReq<'_>,
    inc_orig_sol: &[f64],
    int_vars: &[(usize, f64, f64)],
    bounds: (&mut [f64], &mut [f64]),
    fixed_cnt: &mut usize,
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
    if bin_cnt < 6 || fixed_bins.len() * 100 <= bin_cnt * 85 {
        return 0;
    }

    let min_free = (bin_cnt * 25).div_ceil(100).max(4);
    let max_free = ((bin_cnt * 65) / 100).max(min_free);
    let max_unfix = if n > 10_000 {
        450
    } else {
        RINS_MAX_UNFIXED_BINS
    };
    let target_free = ((bin_cnt * 35) / 100)
        .clamp(min_free, max_free)
        .min(max_unfix)
        .min(bin_cnt.saturating_sub(2));
    let cur_free = bin_cnt.saturating_sub(fixed_bins.len());
    let need_unfix = target_free.saturating_sub(cur_free);
    if need_unfix == 0 {
        return 0;
    }

    let mut row_score = vec![0.0_f64; n];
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

    let sign = if req.orig_problem.obj_sense == ObjSense::Minimize {
        1.0
    } else {
        -1.0
    };
    let max_obj = fixed_bins.iter().fold(1.0_f64, |acc, &(j, _, _)| {
        acc.max(req.reduced.vars[j].obj.abs())
    });
    let mut scored: Vec<(usize, f64, u64)> = fixed_bins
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
            let h = det_tie_hash(req.seed, j);
            let jitter = 1.5 * ((h & 1023) as f64 / 1024.0);
            (j, row_score[j] + obj_b + 0.25 * diff + jitter, h)
        })
        .collect();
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
    let mut rens_fixed_bins = Vec::new();
    let mut bin_cnt = 0usize;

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
    let mut scored: Vec<(usize, f64, u64)> = rens_fixed_bins
        .into_iter()
        .map(|j| {
            let obj_bonus = 1.5 / (1.0 + req.reduced.vars[j].obj.abs() / max_obj);
            let h = det_tie_hash(req.seed, j);
            let jitter = 2.0 * ((h & 1023) as f64 / 1024.0);
            (j, row_score[j] + obj_bonus + jitter, h)
        })
        .collect();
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

/// Compact sub-MIP with fixed and propagated variables substituted out.
pub(super) struct CompactSubMip {
    pub(super) mip: MipProblem,
    pub(super) sub_to_red: Vec<usize>,
    pub(super) fixed_vals: Vec<f64>,
}

impl CompactSubMip {
    pub(super) fn expand(&self, sub_sol: &[f64]) -> Vec<f64> {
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
    let (mut min_act, mut max_act) = (0.0_f64, 0.0_f64);
    let (mut min_inf, mut max_inf) = (0usize, 0usize);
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
fn propagate_submip_bounds(reduced: &MipProblem, lb: &mut [f64], ub: &mut [f64]) -> bool {
    let is_int: Vec<bool> = reduced
        .vars
        .iter()
        .map(|v| matches!(v.var_type, VarType::Binary | VarType::Integer))
        .collect();

    for _pass in 0..PROP_MAX_PASSES {
        let mut changed = 0usize;
        for row in &reduced.rows {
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
) -> Option<Vec<ConstraintRow>> {
    let mut rows = Vec::new();
    for row in &reduced.rows {
        let mut fixed_act = 0.0_f64;
        let (mut rem_min, mut rem_max) = (0.0_f64, 0.0_f64);
        let (mut rem_min_inf, mut rem_max_inf) = (false, false);
        let mut cols = Vec::new();
        let mut vals = Vec::new();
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
                return None;
            }
            continue;
        }
        let lhs_red = !lhs.is_finite() || (!rem_min_inf && rem_min >= lhs - 1e-7);
        let rhs_red = !rhs.is_finite() || (!rem_max_inf && rem_max <= rhs + 1e-7);
        if lhs_red && rhs_red {
            continue;
        }
        if rows.len() >= max_active_rows {
            return None;
        }
        rows.push(ConstraintRow {
            name: row.name.clone(),
            sense: row.sense,
            lhs,
            rhs,
            cols,
            vals,
        });
    }
    Some(rows)
}

/// Propagates fixed bounds, substitutes all fixed columns (`ub - lb <= BOUND_TOL`)
/// into row bounds, drops trivially redundant rows, and returns a compact `MipProblem`
/// over only the remaining free columns and active rows.
pub(super) fn build_compact_rins_submip(
    reduced: &MipProblem,
    lb: &[f64],
    ub: &[f64],
    max_free_vars: usize,
    max_active_rows: usize,
) -> Option<CompactSubMip> {
    let mut prop_lb = lb.to_vec();
    let mut prop_ub = ub.to_vec();
    if !propagate_submip_bounds(reduced, &mut prop_lb, &mut prop_ub) {
        return None;
    }

    let n = reduced.num_vars();
    let mut red_to_sub = vec![usize::MAX; n];
    let mut sub_to_red = Vec::new();
    let mut fixed_vals = vec![0.0_f64; n];
    let mut vars = Vec::new();
    let mut obj_offset = reduced.obj_offset;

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
                return None;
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
        return None;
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
    Some(CompactSubMip {
        mip,
        sub_to_red,
        fixed_vals,
    })
}

/// Builds a compacted RENS sub-MIP, automatically unfixing over-constrained LP-integral
/// binaries when strict RENS is infeasible or pins `> 85%` of integers.
pub(super) fn build_rens_compact(
    req: &SubMipReq<'_>,
    sub_lb: &mut [f64],
    sub_ub: &mut [f64],
    int_cnt: usize,
    fixed_cnt: &mut usize,
) -> Option<(CompactSubMip, usize, usize)> {
    let caps = |fc: usize| {
        if fc * 100 >= int_cnt * 60 {
            (12_000, 14_000)
        } else if fc * 2 >= int_cnt {
            (3_000, 4_000)
        } else {
            (1_200, 2_500)
        }
    };
    let (mut mv, mut mr) = caps(*fixed_cnt);
    let mut compact = build_compact_rins_submip(req.reduced, sub_lb, sub_ub, mv, mr);
    if compact.is_none() || *fixed_cnt * 100 > int_cnt * 85 {
        let stages: &[(usize, usize)] = if req.reduced.num_vars() <= 4_000 {
            &[(30, 320), (55, 650)]
        } else {
            &[(30, 320)]
        };
        for &(pct, max_free) in stages {
            let unfixed =
                relax_overfixed_rens_binaries(req, (sub_lb, sub_ub), fixed_cnt, pct, max_free);
            if unfixed == 0 {
                continue;
            }
            let (rv, rr) = caps(*fixed_cnt);
            if let Some(c) = build_compact_rins_submip(req.reduced, sub_lb, sub_ub, rv, rr) {
                (mv, mr, compact) = (rv, rr, Some(c));
                break;
            }
        }
    }
    compact.map(|c| (c, mv, mr))
}
