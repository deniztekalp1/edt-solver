//! Shared sparse primal-search kernel, exact activity utilities, and fixed-integer LP repair
//! pipeline used by `feas_jump`, `local_mip`, `polish`, and `heuristics`.

use crate::budget::Budget;
use crate::lp::{Basis, DualSimplexSolver, LpConfig, LpProblem, LpStatus};
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, VarType};
use crate::search::heuristics::{FEAS_TOL, polish_reduced_solution, verify_original_solution};
use crate::search::types::to_min_obj;
use crate::types::SplitMix64;

pub(super) const BOUND_TOL: f64 = 1e-9;
pub(super) const COEFF_EPS: f64 = 1e-12;
pub(super) const MAX_VAR_MAG: f64 = 1e12;

#[inline]
pub(super) fn neumaier_add(sum: &mut f64, comp: &mut f64, term: f64) -> bool {
    let t = *sum + term;
    if !term.is_finite() || !t.is_finite() {
        return false;
    }
    *comp += if sum.abs() >= term.abs() {
        (*sum - t) + term
    } else {
        (term - t) + *sum
    };
    *sum = t;
    comp.is_finite()
}

pub(super) fn neumaier_dot(
    init: f64,
    vals: &[f64],
    cols: Option<&[usize]>,
    x: &[f64],
) -> Option<f64> {
    if !init.is_finite() {
        return None;
    }
    let (mut sum, mut comp) = (init, 0.0_f64);
    for (i, &c) in vals.iter().enumerate() {
        let v = x[cols.map_or(i, |cs| cs[i])];
        if !c.is_finite() || !neumaier_add(&mut sum, &mut comp, c * v) {
            return None;
        }
    }
    let total = sum + comp;
    total.is_finite().then_some(total)
}

pub(super) fn compute_csr_activities(
    starts: &[usize],
    cols: &[usize],
    vals: &[f64],
    x: &[f64],
    act: &mut [f64],
) -> bool {
    for (r, slot) in act.iter_mut().enumerate() {
        let (s, e) = (starts[r], starts[r + 1]);
        let Some(val) = neumaier_dot(0.0, &vals[s..e], Some(&cols[s..e]), x) else {
            return false;
        };
        *slot = val;
    }
    true
}

pub(super) fn compute_lp_activities(lp: &LpProblem, x: &[f64]) -> Option<Vec<f64>> {
    let mut act = vec![0.0_f64; lp.num_rows];
    compute_csr_activities(&lp.row_starts, &lp.row_cols, &lp.row_vals, x, &mut act).then_some(act)
}

#[inline]
pub(super) fn raw_row_violation(act: f64, lhs: f64, rhs: f64) -> f64 {
    if act.is_finite() {
        (lhs - act).max(act - rhs).max(0.0)
    } else {
        f64::INFINITY
    }
}

#[inline]
pub(super) fn row_violation(act: f64, lhs: f64, rhs: f64) -> f64 {
    let v = raw_row_violation(act, lhs, rhs);
    if v > FEAS_TOL { v } else { 0.0 }
}

#[inline]
pub(super) fn clamp_bounds(val: f64, lb: f64, ub: f64) -> f64 {
    if val.is_nan() {
        val
    } else {
        val.max(lb).min(ub)
    }
}

#[inline]
pub(super) fn snap_to_domain(raw: f64, lb: f64, ub: f64, is_int: bool) -> f64 {
    let mut v = clamp_bounds(
        if raw.is_finite() && raw.abs() <= MAX_VAR_MAG {
            raw
        } else {
            0.0
        },
        lb,
        ub,
    );
    if is_int {
        let r = clamp_bounds(v.round(), lb, ub);
        v = if lb.is_finite() && r < lb - BOUND_TOL {
            clamp_bounds(lb.ceil(), lb, ub)
        } else if ub.is_finite() && r > ub + BOUND_TOL {
            clamp_bounds(ub.floor(), lb, ub)
        } else {
            r
        };
    }
    if v.is_finite() && v.abs() <= MAX_VAR_MAG {
        v
    } else {
        clamp_bounds(0.0, lb, ub)
    }
}

#[inline]
pub(super) fn is_fixed_bound(lb: f64, ub: f64, tol: f64) -> bool {
    (ub - lb).abs() <= tol
}

#[inline]
pub(super) fn is_binary_domain(is_int: bool, lb: f64, ub: f64) -> bool {
    is_int && lb >= -BOUND_TOL && ub <= 1.0 + BOUND_TOL && (ub - lb) <= 1.0 + BOUND_TOL
}

pub(super) fn is_int_mask(reduced: &MipProblem) -> (Vec<bool>, bool) {
    let mut has_cont = false;
    let mask = reduced
        .vars
        .iter()
        .map(|v| {
            let int = matches!(v.var_type, VarType::Binary | VarType::Integer);
            has_cont |= !int;
            int
        })
        .collect();
    (mask, has_cont)
}

#[inline]
pub(super) fn sample_idx(len: usize, limit: usize, k: usize, rng: &mut SplitMix64) -> usize {
    if len <= limit { k } else { rng.gen_range(len) }
}

#[inline]
pub(super) fn random_in_box(lb: f64, ub: f64, max_span: f64, rng: &mut SplitMix64) -> Option<f64> {
    let span = ub - lb;
    (lb.is_finite() && ub.is_finite() && span >= 0.0 && span <= max_span)
        .then(|| lb + (((rng.next_u64() & 0xFFFF) as f64) / 65535.0) * span)
}

pub(super) fn decay_weights_if_over(w: &mut [f64], max_w: &mut f64, limit: f64, floor: f64) {
    if *max_w <= limit {
        return;
    }
    *max_w = floor;
    for slot in w.iter_mut() {
        *slot = (*slot * 0.5).max(floor);
        *max_w = max_w.max(*slot);
    }
}

#[inline]
pub(super) fn viol_progress_score(v0: f64, v1: f64, w: f64, frac_scale: f64) -> f64 {
    if v0 == 0.0 && v1 == 0.0 {
        0.0
    } else if v0 > 0.0 && v1 == 0.0 {
        w
    } else if v0 == 0.0 {
        -w
    } else {
        frac_scale * w * ((v0 - v1) / v0.max(v1))
    }
}

#[inline]
pub(super) fn better_scored(
    sc: f64,
    tie: f64,
    idx: usize,
    cur: (f64, f64, usize),
    tol: f64,
) -> bool {
    let (csc, ctie, cidx) = cur;
    sc > csc + tol
        || ((sc - csc).abs() <= tol
            && (tie > ctie + 1e-9 || ((tie - ctie).abs() <= 1e-9 && idx < cidx)))
}

#[inline]
pub(super) fn imp_limit(best_min_obj: Option<f64>, rel: bool) -> Option<f64> {
    best_min_obj.map(|b| b - if rel { 1e-7 * (1.0 + b.abs()) } else { 1e-7 })
}

#[derive(Debug)]
pub(super) struct SparseSet {
    pub(super) items: Vec<usize>,
    pub(super) pos: Vec<usize>,
}

impl SparseSet {
    pub(super) fn new(universe: usize) -> Self {
        Self {
            items: Vec::with_capacity(universe.min(1024)),
            pos: vec![usize::MAX; universe],
        }
    }

    pub(super) fn clear(&mut self) {
        for &id in &self.items {
            self.pos[id] = usize::MAX;
        }
        self.items.clear();
    }

    #[inline]
    pub(super) fn contains(&self, id: usize) -> bool {
        self.pos[id] != usize::MAX
    }

    #[inline]
    pub(super) fn set(&mut self, id: usize, present: bool) {
        let cur = self.pos[id];
        if present && cur == usize::MAX {
            self.pos[id] = self.items.len();
            self.items.push(id);
        } else if !present && cur != usize::MAX {
            self.items.swap_remove(cur);
            if let Some(&moved) = self.items.get(cur) {
                self.pos[moved] = cur;
            }
            self.pos[id] = usize::MAX;
        }
    }
}

#[derive(Debug)]
pub(super) struct StampList {
    pub(super) items: Vec<usize>,
    mark: Vec<u32>,
    stamp: u32,
}

impl StampList {
    pub(super) fn new(universe: usize, init_cap: usize) -> Self {
        Self {
            items: Vec::with_capacity(init_cap),
            mark: vec![0u32; universe],
            stamp: 1,
        }
    }

    pub(super) fn reset(&mut self) {
        self.items.clear();
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.mark.fill(0);
            self.stamp = 1;
        }
    }

    #[inline]
    pub(super) fn is_marked(&self, id: usize) -> bool {
        self.mark[id] == self.stamp
    }

    #[inline]
    pub(super) fn insert(&mut self, id: usize) -> bool {
        if self.mark[id] == self.stamp {
            return false;
        }
        self.mark[id] = self.stamp;
        self.items.push(id);
        true
    }
}

#[derive(Debug)]
pub(super) struct PrimalAssign<'a> {
    pub(super) col_lb: &'a [f64],
    pub(super) col_ub: &'a [f64],
    pub(super) x: Vec<f64>,
    pub(super) act: Vec<f64>,
    pub(super) cur_min_obj: f64,
    pub(super) viol: SparseSet,
    pub(super) best_viol_rows: usize,
}

impl<'a> PrimalAssign<'a> {
    pub(super) fn new(lp: &LpProblem, col_lb: &'a [f64], col_ub: &'a [f64]) -> Self {
        Self {
            col_lb,
            col_ub,
            x: vec![0.0; lp.num_cols],
            act: vec![0.0; lp.num_rows],
            cur_min_obj: lp.min_obj_offset,
            viol: SparseSet::new(lp.num_rows),
            best_viol_rows: usize::MAX,
        }
    }

    #[inline]
    pub(super) fn is_fixed(&self, j: usize) -> bool {
        is_fixed_bound(self.col_lb[j], self.col_ub[j], BOUND_TOL)
    }

    pub(super) fn recompute(&mut self, lp: &LpProblem) {
        self.act.fill(0.0);
        self.cur_min_obj = lp.min_obj_offset;
        for j in 0..lp.num_cols {
            let xj = self.x[j];
            if xj != 0.0 {
                self.cur_min_obj += lp.obj[j] * xj;
                for pos in lp.col_starts[j]..lp.col_starts[j + 1] {
                    self.act[lp.col_rows[pos]] += lp.col_vals[pos] * xj;
                }
            }
        }
        self.viol.clear();
        for r in 0..lp.num_rows {
            if row_violation(self.act[r], lp.row_lhs[r], lp.row_rhs[r]) > 0.0 {
                self.viol.set(r, true);
            }
        }
        self.best_viol_rows = self.best_viol_rows.min(self.viol.items.len());
    }

    pub(super) fn restore_x(&mut self, lp: &LpProblem, target_x: &[f64]) -> u64 {
        self.x.copy_from_slice(target_x);
        self.recompute(lp);
        (lp.row_vals.len() as u64 / 4).max(1)
    }

    pub(super) fn apply_delta(
        &mut self,
        lp: &LpProblem,
        j: usize,
        new_val: f64,
        mut dirty: Option<&mut StampList>,
    ) -> u64 {
        let delta = new_val - self.x[j];
        if delta == 0.0 {
            return 0;
        }
        self.x[j] = new_val;
        self.cur_min_obj += lp.obj[j] * delta;
        let (start, end) = (lp.col_starts[j], lp.col_starts[j + 1]);
        for pos in start..end {
            let r = lp.col_rows[pos];
            if let Some(d) = dirty.as_deref_mut() {
                d.insert(r);
            }
            self.act[r] += lp.col_vals[pos] * delta;
            self.viol.set(
                r,
                row_violation(self.act[r], lp.row_lhs[r], lp.row_rhs[r]) > 0.0,
            );
        }
        self.best_viol_rows = self.best_viol_rows.min(self.viol.items.len());
        (end - start) as u64
    }
}

#[derive(Debug)]
pub(super) struct VerifiedInc {
    pub(super) orig_obj: f64,
    pub(super) min_obj: f64,
    pub(super) orig_sol: Vec<f64>,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ProblemView<'a> {
    pub(super) orig_problem: &'a MipProblem,
    pub(super) reduced: &'a MipProblem,
    pub(super) map: &'a PresolveMap,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct LpRepairCfg {
    pub(super) budget: Budget,
    pub(super) seed: u64,
    pub(super) max_iters_cap: usize,
    pub(super) dual_obj_cutoff: Option<f64>,
    pub(super) min_obj_limit: Option<f64>,
}

#[derive(Debug)]
pub(super) struct LpRepairSol {
    pub(super) inc: VerifiedInc,
    pub(super) primal: Vec<f64>,
    pub(super) basis: Basis,
    pub(super) reduced_costs: Vec<f64>,
}

pub(super) fn fill_fixed_int_bounds(
    reduced: &MipProblem,
    cur_lb: &[f64],
    cur_ub: &[f64],
    cand_x: &[f64],
    fix_lb: &mut Vec<f64>,
    fix_ub: &mut Vec<f64>,
) {
    fix_lb.clear();
    fix_lb.extend_from_slice(cur_lb);
    fix_ub.clear();
    fix_ub.extend_from_slice(cur_ub);
    for (j, var) in reduced.vars.iter().enumerate() {
        if matches!(var.var_type, VarType::Binary | VarType::Integer) {
            let v = snap_to_domain(cand_x[j], cur_lb[j], cur_ub[j], true);
            (fix_lb[j], fix_ub[j]) = (v, v);
        }
    }
}

impl ProblemView<'_> {
    pub(super) fn verify_orig(
        self,
        orig_sol: Vec<f64>,
        min_obj_limit: Option<f64>,
    ) -> Option<VerifiedInc> {
        let orig_obj = verify_original_solution(self.orig_problem, &orig_sol)?;
        let min_obj = to_min_obj(self.orig_problem.obj_sense, orig_obj);
        min_obj_limit
            .is_none_or(|lim| min_obj < lim)
            .then_some(VerifiedInc {
                orig_obj,
                min_obj,
                orig_sol,
            })
    }

    pub(super) fn verify_reduced(
        self,
        reduced_x: &[f64],
        min_obj_limit: Option<f64>,
    ) -> Option<VerifiedInc> {
        let mut polished = reduced_x.to_vec();
        polish_reduced_solution(self.reduced, &mut polished);
        self.verify_orig(self.map.unmap_solution(&polished), min_obj_limit)
    }

    /// Solves an LP under `bounds` (optionally fixing integers to `fix_ints_from`) and verifies
    /// the resulting primal solution in original space.
    pub(super) fn solve_lp_repair(
        self,
        lp_solver: &mut DualSimplexSolver,
        bounds: (&[f64], &[f64]),
        fix_ints_from: Option<&[f64]>,
        basis: Option<&Basis>,
        cfg: LpRepairCfg,
        lp_iters: &mut u64,
    ) -> Option<LpRepairSol> {
        let max_iters = cfg.budget.remaining_lp_iters(*lp_iters, cfg.max_iters_cap) as u64;
        if max_iters == 0 || cfg.budget.is_stopped() || cfg.budget.lp_iters_exceeded(*lp_iters) {
            return None;
        }
        let (mut flb, mut fub) = (Vec::new(), Vec::new());
        let (lb, ub) = if let Some(cx) = fix_ints_from {
            fill_fixed_int_bounds(self.reduced, bounds.0, bounds.1, cx, &mut flb, &mut fub);
            (flb.as_slice(), fub.as_slice())
        } else {
            bounds
        };
        let lp_cfg = LpConfig {
            max_iters,
            time_limit_s: cfg.budget.lp_time_limit_s(f64::INFINITY),
            seed: cfg.seed,
            dual_obj_cutoff: cfg.dual_obj_cutoff,
            skip_safe_dual: true,
            ..LpConfig::default()
        };
        let sol = lp_solver.solve_with_bounds(lb, ub, basis, &lp_cfg);
        *lp_iters += sol.iters;
        if sol.status != LpStatus::Optimal {
            return None;
        }
        let mut primal = sol.primal;
        polish_reduced_solution(self.reduced, &mut primal);
        let inc = self.verify_orig(self.map.unmap_solution(&primal), cfg.min_obj_limit)?;
        Some(LpRepairSol {
            inc,
            primal,
            basis: sol.basis,
            reduced_costs: sol.reduced_costs,
        })
    }
}
