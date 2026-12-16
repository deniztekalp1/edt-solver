//! Relaxed-fixing and compact sub-MIP extraction helpers for RINS.
//!
//! When standard agreeing-variable fixing pins `> 85%` of free binary variables,
//! `relax_overfixed_rins_binaries` deterministically unfixes a prioritized subset
//! (preferring variables sharing tight rows with disagreeing variables or carrying
//! nonzero objective coefficients) to restore a tractable `25%..65%` free-binary
//! window. `build_compact_rins_submip` substitutes fixed variables directly into
//! row bounds so large models with high fixing ratios become tiny sub-MIPs.

use crate::index::ColIdx;
use crate::problem::{ConstraintRow, MipProblem, ObjSense, VarType, Variable};
use crate::search::BOUND_TOL;
use crate::search::submip::SubMipReq;

const RINS_MAX_UNFIXED_BINS: usize = 350;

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
    let target_free = ((bin_cnt * 35) / 100)
        .clamp(min_free, max_free)
        .min(RINS_MAX_UNFIXED_BINS)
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
            (
                j,
                row_score[j] + obj_b + 0.25 * diff,
                det_tie_hash(req.seed, j),
            )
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

/// Compact RINS sub-MIP with fixed variables substituted out.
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

/// Substitutes all fixed columns (`ub - lb <= BOUND_TOL`) into row bounds and returns
/// a compact `MipProblem` over only the remaining free columns and active rows.
pub(super) fn build_compact_rins_submip(
    reduced: &MipProblem,
    lb: &[f64],
    ub: &[f64],
    max_free_vars: usize,
) -> Option<CompactSubMip> {
    let n = reduced.num_vars();
    let mut red_to_sub = vec![usize::MAX; n];
    let mut sub_to_red = Vec::new();
    let mut fixed_vals = vec![0.0_f64; n];
    let mut vars = Vec::new();
    let mut obj_offset = reduced.obj_offset;

    for j in 0..n {
        if lb[j].is_finite() && ub[j].is_finite() && (ub[j] - lb[j]) <= BOUND_TOL {
            let v = lb[j];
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
                lb: lb[j],
                ub: ub[j],
                obj: orig_v.obj,
            });
        }
    }
    if sub_to_red.is_empty() || !obj_offset.is_finite() {
        return None;
    }

    let mut rows = Vec::new();
    for row in &reduced.rows {
        let mut fixed_act = 0.0_f64;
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
            if (lhs.is_finite() && lhs > 1e-6) || (rhs.is_finite() && rhs < -1e-6) {
                return None;
            }
            continue;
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
