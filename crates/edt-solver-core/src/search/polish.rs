//! Assignment-preserving 2-opt / swap binary polishing heuristic.
//!
//! Single-variable 1-opt polishing cannot move on tight set-partitioning,
//! set-packing, set-covering, or assignment rows (`sum x_j = 1` or `<= 1`).
//! This module finds deterministic binary swap pairs `(i: 1->0, j: 0->1)` sharing
//! a tight row (`a_i * a_j > 0`) that strictly improve the objective (either
//! directly, via quick 1-variable combinatorial repair, or via warm-started
//! continuous LP repair), verifying every accepted solution in original space.

use crate::budget::Budget;
use crate::lp::{Basis, DualSimplexSolver, LpConfig, LpProblem, LpStatus};
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, ObjSense, VarType};
use crate::search::heuristics::{FEAS_TOL, polish_reduced_solution, verify_original_solution};
use std::collections::BTreeSet;

const TIGHT_TOL: f64 = 1e-5;
const MAX_PASSES: u8 = 4;
const MAX_WORK_OPS: u64 = 2_500_000;
const MAX_ONES_PER_ROW: usize = 24;
const MAX_ZEROS_PER_ROW: usize = 64;
const MAX_PAIRS_PER_PASS: usize = 600;
const MAX_REPAIR_SCAN: usize = 32;

/// Read-only context for [`polish_binary_2opt`].
#[derive(Debug, Clone, Copy)]
pub struct SwapPolishCtx<'a> {
    pub orig_problem: &'a MipProblem,
    pub reduced: &'a MipProblem,
    pub map: &'a PresolveMap,
    pub lp: &'a LpProblem,
    pub cur_lb: &'a [f64],
    pub cur_ub: &'a [f64],
    pub inc_orig_sol: &'a [f64],
    pub budget: Budget,
    pub seed: u64,
}

/// Optional warm-started Dual Simplex repair state for mixed-integer 2-opt swaps.
pub struct SwapLpRepair<'a> {
    pub solver: &'a mut DualSimplexSolver,
    pub basis: Option<Basis>,
    pub reduced_costs: Option<Vec<f64>>,
    pub max_repair_calls: u32,
    pub repair_iter_cap: usize,
}

impl std::fmt::Debug for SwapLpRepair<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SwapLpRepair")
            .field("max_repair_calls", &self.max_repair_calls)
            .field("repair_iter_cap", &self.repair_iter_cap)
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Copy)]
struct SwapCand {
    i: usize,
    j: usize,
    score: f64,
    slack_opening: bool,
}

struct SparseDelta {
    vals: Vec<f64>,
    stamp: Vec<u32>,
    cur_stamp: u32,
    touched: Vec<usize>,
}

impl SparseDelta {
    fn new(m: usize) -> Self {
        Self {
            vals: vec![0.0; m],
            stamp: vec![0; m],
            cur_stamp: 0,
            touched: Vec::with_capacity(64),
        }
    }

    fn reset(&mut self) {
        self.touched.iter().for_each(|&r| self.vals[r] = 0.0);
        self.touched.clear();
        self.cur_stamp = self.cur_stamp.wrapping_add(1);
        if self.cur_stamp == 0 {
            self.stamp.fill(0);
            self.cur_stamp = 1;
        }
    }

    fn add_col(&mut self, lp: &LpProblem, col: usize, scale: f64) -> u64 {
        let (start, end) = (lp.col_starts[col], lp.col_starts[col + 1]);
        for pos in start..end {
            let r = lp.col_rows[pos];
            if self.stamp[r] != self.cur_stamp {
                self.stamp[r] = self.cur_stamp;
                self.touched.push(r);
            }
            self.vals[r] += scale * lp.col_vals[pos];
        }
        (end - start) as u64
    }
}

struct BestPolish {
    orig_obj: f64,
    min_obj: f64,
    orig_sol: Option<Vec<f64>>,
}

struct SwapWork {
    x: Vec<f64>,
    act: Vec<f64>,
    is_free_bin: Vec<bool>,
    row_has_cont: Vec<bool>,
    delta: SparseDelta,
    repair_lb: Vec<f64>,
    repair_ub: Vec<f64>,
    obj_sign: f64,
    best: BestPolish,
    work_ops: u64,
    lp_repairs_done: u32,
}

impl SwapWork {
    fn init(ctx: &SwapPolishCtx<'_>) -> Option<Self> {
        let n = ctx.reduced.num_vars();
        let m = ctx.lp.num_rows;
        if n < 2 || m == 0 {
            return None;
        }
        let mut x = vec![0.0_f64; n];
        let mut is_free_bin = vec![false; n];
        let mut free_bins = 0usize;
        for j in 0..n {
            let raw = ctx.inc_orig_sol[ctx.map.reduced_to_orig[j]];
            let vt = ctx.reduced.vars[j].var_type;
            let val = if matches!(vt, VarType::Binary | VarType::Integer) {
                raw.round()
            } else {
                raw
            };
            x[j] = val;
            if vt == VarType::Binary
                && ctx.cur_lb[j] <= 1e-9
                && ctx.cur_ub[j] >= 1.0 - 1e-9
                && (val.abs() <= 1e-9 || (val - 1.0).abs() <= 1e-9)
            {
                is_free_bin[j] = true;
                free_bins += 1;
            }
        }
        if free_bins < 2 {
            return None;
        }

        let row_has_cont: Vec<bool> = (0..m)
            .map(|r| {
                (ctx.lp.row_starts[r]..ctx.lp.row_starts[r + 1]).any(|pos| {
                    let c = ctx.lp.row_cols[pos];
                    ctx.reduced.vars[c].var_type == VarType::Continuous
                        && (ctx.cur_ub[c] - ctx.cur_lb[c]) > 1e-9
                })
            })
            .collect();
        let act = compute_activities(ctx.lp, &x)?;
        if act
            .iter()
            .enumerate()
            .any(|(r, &a)| row_viol(ctx.lp, r, a) > 1e-4)
        {
            return None;
        }
        let obj_sign = if ctx.orig_problem.obj_sense == ObjSense::Minimize {
            1.0
        } else {
            -1.0
        };
        let best_orig_obj = ctx.orig_problem.eval_obj(ctx.inc_orig_sol);
        Some(Self {
            x,
            act,
            is_free_bin,
            row_has_cont,
            delta: SparseDelta::new(m),
            repair_lb: ctx.cur_lb.to_vec(),
            repair_ub: ctx.cur_ub.to_vec(),
            obj_sign,
            best: BestPolish {
                orig_obj: best_orig_obj,
                min_obj: obj_sign * best_orig_obj,
                orig_sol: None,
            },
            work_ops: 0,
            lp_repairs_done: 0,
        })
    }

    fn reset_delta(&mut self) {
        self.delta.reset();
    }

    fn add_col_delta(&mut self, lp: &LpProblem, col: usize, scale: f64) {
        self.work_ops += self.delta.add_col(lp, col, scale);
    }

    fn try_accept_orig(&mut self, orig_problem: &MipProblem, orig_cand: Vec<f64>) -> bool {
        let Some(orig_obj) = verify_original_solution(orig_problem, &orig_cand) else {
            return false;
        };
        let min_obj = self.obj_sign * orig_obj;
        if min_obj >= self.best.min_obj - 1e-7 {
            return false;
        }
        (self.best.min_obj, self.best.orig_obj, self.best.orig_sol) =
            (min_obj, orig_obj, Some(orig_cand));
        true
    }

    fn try_accept_current(&mut self, ctx: &SwapPolishCtx<'_>) -> bool {
        self.try_accept_orig(ctx.orig_problem, ctx.map.unmap_solution(&self.x))
    }
}

fn compute_activities(lp: &LpProblem, x: &[f64]) -> Option<Vec<f64>> {
    let mut act = vec![0.0_f64; lp.num_rows];
    for (r, slot) in act.iter_mut().enumerate() {
        let (mut sum, mut comp) = (0.0_f64, 0.0_f64);
        for pos in lp.row_starts[r]..lp.row_starts[r + 1] {
            let term = lp.row_vals[pos] * x[lp.row_cols[pos]];
            let t = sum + term;
            comp += if sum.abs() >= term.abs() {
                (sum - t) + term
            } else {
                (term - t) + sum
            };
            sum = t;
        }
        let val = sum + comp;
        if !val.is_finite() {
            return None;
        }
        *slot = val;
    }
    Some(act)
}

#[inline]
fn row_viol(lp: &LpProblem, r: usize, new_act: f64) -> f64 {
    if !new_act.is_finite() {
        return f64::INFINITY;
    }
    (lp.row_lhs[r] - new_act)
        .max(new_act - lp.row_rhs[r])
        .max(0.0)
}

/// Deterministic assignment-preserving 2-opt swap binary polishing.
#[must_use]
pub fn polish_binary_2opt(
    ctx: &SwapPolishCtx<'_>,
    mut lp_repair: Option<&mut SwapLpRepair<'_>>,
    lp_iters_used: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    if ctx.budget.is_stopped() || ctx.budget.lp_iters_exceeded(*lp_iters_used) {
        return None;
    }
    let mut w = SwapWork::init(ctx)?;
    for _pass in 0..MAX_PASSES {
        if w.work_ops >= MAX_WORK_OPS
            || ctx.budget.is_time_exceeded()
            || ctx.budget.lp_iters_exceeded(*lp_iters_used)
        {
            break;
        }
        let imp1 = run_fast_binary_1opt_pass(ctx, &mut w);
        let imp2 = run_2opt_swap_pass(ctx, &mut w, lp_repair.as_deref_mut(), lp_iters_used);
        if !imp1 && !imp2 {
            break;
        }
        if let Some(fresh) = compute_activities(ctx.lp, &w.x) {
            w.act = fresh;
        }
    }
    w.best.orig_sol.map(|sol| (w.best.orig_obj, sol))
}

fn run_fast_binary_1opt_pass(ctx: &SwapPolishCtx<'_>, w: &mut SwapWork) -> bool {
    let lp = ctx.lp;
    let mut cands: Vec<(usize, f64, f64)> = Vec::new();
    for j in 0..lp.num_cols {
        if !w.is_free_bin[j] {
            continue;
        }
        let c = lp.obj[j];
        if w.x[j] > 0.5 && c > 1e-7 {
            cands.push((j, -1.0, c));
        } else if w.x[j] < 0.5 && c < -1e-7 {
            cands.push((j, 1.0, -c));
        }
    }
    cands.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

    let mut improved = false;
    for (j, dir, _) in cands {
        if w.work_ops >= MAX_WORK_OPS || ctx.budget.is_time_exceeded() {
            break;
        }
        let (start, end) = (lp.col_starts[j], lp.col_starts[j + 1]);
        w.work_ops += (end - start) as u64;
        if (start..end).any(|pos| {
            row_viol(
                lp,
                lp.col_rows[pos],
                w.act[lp.col_rows[pos]] + dir * lp.col_vals[pos],
            ) > FEAS_TOL
        }) {
            continue;
        }
        let old_x = w.x[j];
        w.x[j] = if dir > 0.0 { 1.0 } else { 0.0 };
        if w.try_accept_current(ctx) {
            for pos in start..end {
                w.act[lp.col_rows[pos]] += dir * lp.col_vals[pos];
            }
            improved = true;
        } else {
            w.x[j] = old_x;
        }
    }
    improved
}

fn collect_tight_row_swaps(
    ctx: &SwapPolishCtx<'_>,
    w: &mut SwapWork,
    rc: Option<&[f64]>,
    allow_lp_repair: bool,
) -> Vec<SwapCand> {
    let lp = ctx.lp;
    let mut seen: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut out: Vec<SwapCand> = Vec::new();
    let mut ones: Vec<(usize, f64, f64)> = Vec::new();
    let mut zeros: Vec<(usize, f64, f64)> = Vec::new();

    for r in 0..lp.num_rows {
        if w.work_ops >= MAX_WORK_OPS || out.len() >= MAX_PAIRS_PER_PASS * 2 {
            break;
        }
        let tight_low = lp.row_lhs[r].is_finite() && w.act[r] <= lp.row_lhs[r] + TIGHT_TOL;
        let tight_high = lp.row_rhs[r].is_finite() && w.act[r] >= lp.row_rhs[r] - TIGHT_TOL;
        if !tight_low && !tight_high {
            continue;
        }
        ones.clear();
        zeros.clear();
        let start = lp.row_starts[r];
        let end = lp.row_starts[r + 1];
        w.work_ops += (end - start) as u64;
        for pos in start..end {
            let col = lp.row_cols[pos];
            let coeff = lp.row_vals[pos];
            if !w.is_free_bin[col] || coeff.abs() <= 1e-12 {
                continue;
            }
            let key = rc.map_or(lp.obj[col], |r_c| r_c[col] + 0.5 * lp.obj[col]);
            if w.x[col] > 0.5 {
                ones.push((col, coeff, key));
            } else {
                zeros.push((col, coeff, key));
            }
        }
        if ones.is_empty() || zeros.is_empty() {
            continue;
        }
        ones.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        zeros.sort_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0)));

        for &(i, a_i, _) in ones.iter().take(MAX_ONES_PER_ROW) {
            for &(j, a_j, _) in zeros.iter().take(MAX_ZEROS_PER_ROW) {
                if a_i * a_j <= 0.0 || !seen.insert((i, j)) {
                    continue;
                }
                let delta_obj = lp.obj[j] - lp.obj[i];
                let rc_gain = rc.map_or(0.0, |r_c| r_c[i] - r_c[j]);
                let opens_slack =
                    (tight_high && (a_j - a_i) < -1e-7) || (tight_low && (a_j - a_i) > 1e-7);
                let cand = if delta_obj < -1e-7 {
                    Some(((-delta_obj) + 0.1 * rc_gain.max(0.0), false))
                } else if allow_lp_repair && rc_gain > 1e-6 {
                    Some((rc_gain, false))
                } else if opens_slack && delta_obj <= 1e-7 {
                    Some((1e-6 + (a_i - a_j).abs() * 1e-7, true))
                } else {
                    None
                };
                if let Some((score, slack_opening)) = cand {
                    out.push(SwapCand {
                        i,
                        j,
                        score,
                        slack_opening,
                    });
                }
            }
        }
    }

    out.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.i.cmp(&b.i))
            .then_with(|| a.j.cmp(&b.j))
    });
    out.truncate(MAX_PAIRS_PER_PASS);
    out
}

fn run_2opt_swap_pass(
    ctx: &SwapPolishCtx<'_>,
    w: &mut SwapWork,
    mut lp_repair: Option<&mut SwapLpRepair<'_>>,
    lp_iters_used: &mut u64,
) -> bool {
    let allow_lp = lp_repair
        .as_ref()
        .is_some_and(|r| w.lp_repairs_done < r.max_repair_calls);
    let rc_snap: Option<Vec<f64>> = lp_repair.as_ref().and_then(|r| r.reduced_costs.clone());
    let cands = collect_tight_row_swaps(ctx, w, rc_snap.as_deref(), allow_lp);
    if cands.is_empty() {
        return false;
    }

    let mut improved = false;
    for cand in cands {
        if w.work_ops >= MAX_WORK_OPS
            || ctx.budget.is_time_exceeded()
            || ctx.budget.lp_iters_exceeded(*lp_iters_used)
        {
            break;
        }
        if w.x[cand.i] < 0.5 || w.x[cand.j] > 0.5 {
            continue;
        }
        if evaluate_swap_candidate(ctx, w, cand, lp_repair.as_deref_mut(), lp_iters_used) {
            improved = true;
        }
    }
    improved
}

fn evaluate_swap_candidate(
    ctx: &SwapPolishCtx<'_>,
    w: &mut SwapWork,
    cand: SwapCand,
    lp_repair: Option<&mut SwapLpRepair<'_>>,
    lp_iters_used: &mut u64,
) -> bool {
    let lp = ctx.lp;
    w.reset_delta();
    w.add_col_delta(lp, cand.i, -1.0);
    w.add_col_delta(lp, cand.j, 1.0);

    let (mut viol_cnt, mut first_viol_row, mut all_viol_have_cont) = (0usize, 0usize, true);
    for &r in &w.delta.touched {
        if row_viol(lp, r, w.act[r] + w.delta.vals[r]) > FEAS_TOL {
            if viol_cnt == 0 {
                first_viol_row = r;
            }
            viol_cnt += 1;
            all_viol_have_cont &= w.row_has_cont[r];
        }
    }

    let delta_obj = lp.obj[cand.j] - lp.obj[cand.i];
    if viol_cnt == 0 {
        if delta_obj < -1e-7 {
            (w.x[cand.i], w.x[cand.j]) = (0.0, 1.0);
            if w.try_accept_current(ctx) {
                for &r in &w.delta.touched {
                    w.act[r] += w.delta.vals[r];
                }
                return true;
            }
            (w.x[cand.i], w.x[cand.j]) = (1.0, 0.0);
            return false;
        }
        return cand.slack_opening && try_slack_followup_3opt(ctx, w, cand.i, cand.j, delta_obj);
    }

    if viol_cnt == 1 && delta_obj < -1e-7 && !all_viol_have_cont {
        return try_single_row_binary_repair(ctx, w, cand.i, cand.j, first_viol_row, delta_obj);
    }
    all_viol_have_cont
        && lp_repair.is_some_and(|rep| {
            w.lp_repairs_done < rep.max_repair_calls
                && try_swap_lp_repair(ctx, w, cand.i, cand.j, rep, lp_iters_used)
        })
}

/// Checks if a feasible slack-opening swap `(i: 1->0, j: 0->1)` enables a 3rd binary `k` to flip
/// for a strict net objective improvement.
fn try_slack_followup_3opt(
    ctx: &SwapPolishCtx<'_>,
    w: &mut SwapWork,
    i: usize,
    j: usize,
    swap_delta_obj: f64,
) -> bool {
    let lp = ctx.lp;
    let slack_rows: Vec<(usize, bool, bool)> = w
        .delta
        .touched
        .iter()
        .filter_map(|&r| {
            let opened_high = lp.row_rhs[r].is_finite()
                && w.act[r] >= lp.row_rhs[r] - TIGHT_TOL
                && w.delta.vals[r] < -1e-7;
            let opened_low = lp.row_lhs[r].is_finite()
                && w.act[r] <= lp.row_lhs[r] + TIGHT_TOL
                && w.delta.vals[r] > 1e-7;
            (opened_high || opened_low).then_some((r, opened_low, opened_high))
        })
        .take(4)
        .collect();

    for (r, opened_low, opened_high) in slack_rows {
        let (start, end) = (lp.row_starts[r], lp.row_starts[r + 1]);
        for pos in start..end.min(start + MAX_REPAIR_SCAN) {
            let k = lp.row_cols[pos];
            if k == i || k == j || !w.is_free_bin[k] {
                continue;
            }
            let dir = if w.x[k] > 0.5 { -1.0 } else { 1.0 };
            let a_k = lp.row_vals[pos];
            let helps = (opened_high && dir * a_k > 0.0) || (opened_low && dir * a_k < 0.0);
            if swap_delta_obj + dir * lp.obj[k] < -1e-7
                && helps
                && verify_and_apply_triple(ctx, w, i, j, k, dir)
            {
                return true;
            }
        }
    }
    false
}

/// Repairs a single violated row `viol_row` after `(i: 1->0, j: 0->1)` using one binary flip `k`.
fn try_single_row_binary_repair(
    ctx: &SwapPolishCtx<'_>,
    w: &mut SwapWork,
    i: usize,
    j: usize,
    viol_row: usize,
    swap_delta_obj: f64,
) -> bool {
    let lp = ctx.lp;
    let cur_new_act = w.act[viol_row] + w.delta.vals[viol_row];
    let need_up = lp.row_lhs[viol_row].is_finite() && cur_new_act < lp.row_lhs[viol_row] - FEAS_TOL;
    let mut checked = 0usize;
    for pos in lp.row_starts[viol_row]..lp.row_starts[viol_row + 1] {
        if checked >= MAX_REPAIR_SCAN || w.work_ops >= MAX_WORK_OPS {
            break;
        }
        let k = lp.row_cols[pos];
        if k == i || k == j || !w.is_free_bin[k] {
            continue;
        }
        let dir = if w.x[k] > 0.5 { -1.0 } else { 1.0 };
        let eff = dir * lp.row_vals[pos];
        if (need_up && eff <= 1e-9)
            || (!need_up && eff >= -1e-9)
            || swap_delta_obj + dir * lp.obj[k] >= -1e-7
            || row_viol(lp, viol_row, cur_new_act + eff) > FEAS_TOL
        {
            continue;
        }
        checked += 1;
        if verify_and_apply_triple(ctx, w, i, j, k, dir) {
            return true;
        }
    }
    false
}

fn verify_and_apply_triple(
    ctx: &SwapPolishCtx<'_>,
    w: &mut SwapWork,
    i: usize,
    j: usize,
    k: usize,
    dir_k: f64,
) -> bool {
    let lp = ctx.lp;
    w.reset_delta();
    w.add_col_delta(lp, i, -1.0);
    w.add_col_delta(lp, j, 1.0);
    w.add_col_delta(lp, k, dir_k);
    if w.delta
        .touched
        .iter()
        .any(|&r| row_viol(lp, r, w.act[r] + w.delta.vals[r]) > FEAS_TOL)
    {
        return false;
    }
    let old_k = w.x[k];
    (w.x[i], w.x[j], w.x[k]) = (0.0, 1.0, if dir_k > 0.0 { 1.0 } else { 0.0 });
    if w.try_accept_current(ctx) {
        w.delta
            .touched
            .iter()
            .for_each(|&r| w.act[r] += w.delta.vals[r]);
        return true;
    }
    (w.x[i], w.x[j], w.x[k]) = (1.0, 0.0, old_k);
    false
}

fn try_swap_lp_repair(
    ctx: &SwapPolishCtx<'_>,
    w: &mut SwapWork,
    i: usize,
    j: usize,
    rep: &mut SwapLpRepair<'_>,
    lp_iters_used: &mut u64,
) -> bool {
    let max_iters = ctx
        .budget
        .remaining_lp_iters(*lp_iters_used, rep.repair_iter_cap) as u64;
    if max_iters == 0 || ctx.budget.is_stopped() {
        return false;
    }
    w.lp_repairs_done += 1;
    w.repair_lb.copy_from_slice(ctx.cur_lb);
    w.repair_ub.copy_from_slice(ctx.cur_ub);
    for (col, var) in ctx.reduced.vars.iter().enumerate() {
        if matches!(var.var_type, VarType::Binary | VarType::Integer) {
            let v = if col == i {
                0.0
            } else if col == j {
                1.0
            } else {
                w.x[col]
            };
            (w.repair_lb[col], w.repair_ub[col]) = (v, v);
        }
    }
    let cfg = LpConfig {
        max_iters,
        time_limit_s: ctx.budget.lp_time_limit_s(f64::INFINITY),
        seed: ctx.seed.wrapping_add(u64::from(w.lp_repairs_done)),
        dual_obj_cutoff: Some(w.best.min_obj - 1e-6),
        skip_safe_dual: true,
        ..LpConfig::default()
    };
    let sol = rep
        .solver
        .solve_with_bounds(&w.repair_lb, &w.repair_ub, rep.basis.as_ref(), &cfg);
    *lp_iters_used += sol.iters;
    if sol.status != LpStatus::Optimal {
        return false;
    }
    let mut repaired = sol.primal;
    polish_reduced_solution(ctx.reduced, &mut repaired);
    if !w.try_accept_orig(ctx.orig_problem, ctx.map.unmap_solution(&repaired)) {
        return false;
    }
    w.x = repaired;
    if let Some(fresh) = compute_activities(ctx.lp, &w.x) {
        w.act = fresh;
    }
    (rep.basis, rep.reduced_costs) = (Some(sol.basis), Some(sol.reduced_costs));
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::problem::{ConstraintRow, RowSense, Variable};
    use crate::search::heuristics::{PolishCtx, polish_binary_incumbent};

    fn make_set_partitioning_problem() -> MipProblem {
        // Two assignment / set-partitioning rows:
        //   r0: x0 + x1 + x2 = 1
        //   r1: x3 + x4 + x5 = 1
        // Plus coupling packing row:
        //   r2: x1 + x4 <= 1
        // Objectives (minimize):
        //   x0=10, x1=2, x2=5, x3=10, x4=3, x5=6
        // Initial incumbent: x0=1, x3=1 (obj = 20).
        // 1-opt cannot move at all because r0 and r1 are exact equalities (= 1).
        // 2-opt swaps (x0->0, x1->1) -> obj=12, then (x3->0, x5->1) -> obj=8 (optimal!).
        let costs = [10.0, 2.0, 5.0, 10.0, 3.0, 6.0];
        let vars: Vec<Variable> = costs
            .iter()
            .enumerate()
            .map(|(idx, &obj)| Variable {
                name: format!("x{idx}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj,
            })
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "part0".to_string(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "part1".to_string(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(3), ColIdx(4), ColIdx(5)],
                vals: vec![1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "pack".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.0,
                cols: vec![ColIdx(1), ColIdx(4)],
                vals: vec![1.0, 1.0],
            },
        ];
        MipProblem::new(
            "set_part_2opt".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn two_opt_swap_improves_set_partitioning_where_1opt_is_stuck() {
        let prob = make_set_partitioning_problem();
        let lp = LpProblem::from_mip(&prob, None, None);
        let map = PresolveMap {
            orig_num_vars: prob.num_vars(),
            reduced_to_orig: (0..prob.num_vars()).collect(),
            fixed_values: vec![None; prob.num_vars()],
            postsolve_ops: Vec::new(),
        };
        let init_inc = vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        assert_eq!(verify_original_solution(&prob, &init_inc), Some(20.0));

        // 1-opt alone is completely stuck on equality rows (= 1).
        let mut lean_solver = DualSimplexSolver::new(&lp, true);
        let pctx = PolishCtx {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            lean_lp: &lp,
            inc_orig_sol: &init_inc,
            budget: Budget::unbounded(),
            seed: 42,
        };
        let mut iters_1opt = 0u64;
        assert!(
            polish_binary_incumbent(&pctx, &mut lean_solver, &mut iters_1opt).is_none(),
            "1-opt must be stuck on set-partitioning equality rows"
        );

        // 2-opt swap polishing must find the optimal assignment (x1=1, x5=1 -> obj=8)
        // deterministically with zero LP iterations.
        let sctx = SwapPolishCtx {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            lp: &lp,
            cur_lb: &lp.col_lb,
            cur_ub: &lp.col_ub,
            inc_orig_sol: &init_inc,
            budget: Budget::unbounded(),
            seed: 42,
        };
        let mut iters_2opt_a = 0u64;
        let res_a = polish_binary_2opt(&sctx, None, &mut iters_2opt_a);
        let mut iters_2opt_b = 0u64;
        let res_b = polish_binary_2opt(&sctx, None, &mut iters_2opt_b);

        assert_eq!(res_a, res_b, "2-opt polishing must be deterministic");
        assert_eq!(iters_2opt_a, 0, "pure-binary 2-opt needs zero LP iters");
        assert!(
            res_a.is_some(),
            "2-opt must improve set-partitioning incumbent"
        );
        if let Some((best_obj, best_sol)) = res_a {
            assert!(
                (best_obj - 8.0).abs() <= 1e-6,
                "expected optimal obj 8.0, got {best_obj}"
            );
            assert_eq!(verify_original_solution(&prob, &best_sol), Some(best_obj));
        }
    }
}
