#[path = "submip_compact.rs"]
mod compact;

pub(super) use compact::{CompactPropBudget, build_compact_rins_submip_budgeted};
pub(in crate::search) use compact::{CompactSubMip, build_compact_rins_submip};

use crate::problem::{ObjSense, VarType};
use crate::search::BOUND_TOL;
use crate::search::submip::SubMipReq;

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

#[cfg(test)]
mod tests {
    use super::compact::propagate_submip_bounds;
    use super::*;
    use crate::budget::Budget;
    use crate::index::ColIdx;
    use crate::presolve::PresolveMap;
    use crate::problem::{ConstraintRow, MipProblem, RowSense, Variable};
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
}
