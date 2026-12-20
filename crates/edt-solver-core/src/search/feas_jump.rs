//! Feasibility Jump (Luteberget & Sartor 2023): an LP-free, deterministic Lagrangian
//! local-search primal heuristic for general Mixed-Integer Linear Programs.
//!
//! Operates directly on the sparse CSC/CSR representation of the presolved MIP:
//! - Maintains exact row activities and dynamic Lagrangian constraint weights.
//! - Computes the exact global minimizer `v*` of the piecewise-linear convex single-variable
//!   Lagrangian violation function in `O(d log d)` via a sorted slope sweep (`O(d)` for binaries).
//! - Escapes local minima by incrementing weights on currently violated rows and taking a
//!   short tabu-guarded escape move.
//! - Once feasible, verifies the unmapped original-space solution, performs greedy
//!   feasibility-preserving objective polishing, and continues searching for strictly better
//!   feasible solutions using a virtual objective cutoff constraint.

#[path = "feas_jump_obj.rs"]
mod obj_improve;

use crate::budget::Budget;
use crate::lp::{DualSimplexSolver, LpConfig, LpProblem, LpStatus};
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, VarType};
use crate::search::heuristics::{polish_reduced_solution, verify_original_solution};

const FEAS_TOL: f64 = 1e-6;
pub(super) const BOUND_TOL: f64 = 1e-9;
pub(super) const MAX_WEIGHT_BEFORE_DECAY: f64 = 1e6;
const MAX_SCAN_ROWS: usize = 16;
const MAX_CAND_VARS: usize = 48;
const MAX_ROW_SAMPLE: usize = 16;

/// Configuration for a Feasibility Jump run (budgeted deterministically by work ops + budget).
#[derive(Debug, Clone, Copy)]
pub struct FeasJumpConfig {
    /// Deterministic upper bound on matrix nonzeros scanned (keeps runs repeatable).
    pub max_work_ops: u64,
    /// Execution budget (deterministic mode ignores wall-clock time).
    pub budget: Budget,
    /// Explicit RNG seed.
    pub seed: u64,
    /// Optional incumbent minimization objective to beat if already known.
    pub best_min_obj: Option<f64>,
}

/// Borrowed problem, local bounds, and warm-start inputs for [`try_feasibility_jump_with_bounds`].
#[derive(Debug, Clone, Copy)]
pub struct FeasJumpInput<'a> {
    pub orig_problem: &'a MipProblem,
    pub reduced: &'a MipProblem,
    pub map: &'a PresolveMap,
    pub lp: &'a LpProblem,
    pub cur_lb: &'a [f64],
    pub cur_ub: &'a [f64],
    pub lp_seed: Option<&'a [f64]>,
    pub cfg: FeasJumpConfig,
}

/// Runs LP-free Feasibility Jump on `reduced`/`lp`, optionally seeded from `lp_seed`
/// (e.g., the root LP relaxation) and optionally polishing continuous variables via `lp_solver`.
///
/// Returns `Some((orig_obj, orig_solution))` for the best verified feasible solution found.
#[allow(clippy::too_many_arguments)]
pub fn try_feasibility_jump(
    orig_problem: &MipProblem,
    reduced: &MipProblem,
    map: &PresolveMap,
    lp: &LpProblem,
    lp_seed: Option<&[f64]>,
    lp_solver: Option<&mut DualSimplexSolver>,
    cfg: FeasJumpConfig,
    lp_iters: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    let input = FeasJumpInput {
        orig_problem,
        reduced,
        map,
        lp,
        cur_lb: &lp.col_lb,
        cur_ub: &lp.col_ub,
        lp_seed,
        cfg,
    };
    try_feasibility_jump_with_bounds(&input, lp_solver, lp_iters)
}

/// Runs LP-free Feasibility Jump under local bounds `[input.cur_lb, input.cur_ub]` with optional
/// warm-start primal vector `input.lp_seed` and optional LP continuous-variable repair.
///
/// Returns `Some((orig_obj, orig_solution))` for the best verified feasible solution found.
#[allow(clippy::too_many_lines)]
pub fn try_feasibility_jump_with_bounds(
    input: &FeasJumpInput<'_>,
    mut lp_solver: Option<&mut DualSimplexSolver>,
    lp_iters: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    let (orig_problem, reduced, map, lp, cfg) = (
        input.orig_problem,
        input.reduced,
        input.map,
        input.lp,
        input.cfg,
    );
    let (n, m) = (lp.num_cols, lp.num_rows);
    if n == 0
        || m == 0
        || input.cur_lb.len() != n
        || input.cur_ub.len() != n
        || cfg.budget.is_time_exceeded()
    {
        return None;
    }

    let is_int: Vec<bool> = reduced
        .vars
        .iter()
        .map(|v| matches!(v.var_type, VarType::Binary | VarType::Integer))
        .collect();
    let has_continuous = is_int.iter().any(|&b| !b);

    // Precompute row scales so badly scaled constraints do not distort Lagrangian weights.
    let row_scale: Vec<f64> = (0..m)
        .map(|r| {
            lp.row_vals[lp.row_starts[r]..lp.row_starts[r + 1]]
                .iter()
                .fold(1.0_f64, |acc, &v| acc.max(v.abs()))
        })
        .collect();
    let max_abs_obj = lp.obj.iter().fold(1.0_f64, |acc, &c| acc.max(c.abs()));

    let mut state = FjState::new(
        lp,
        input.cur_lb,
        input.cur_ub,
        &row_scale,
        max_abs_obj,
        cfg.seed,
    );

    let mut best_inc: Option<obj_improve::BestFjInc> = None;
    let mut best_min_obj = cfg.best_min_obj;
    let mut work_ops = 0u64;

    // Build deterministic starting points:
    // Pass 0: LP-rounded seed (if provided) or cost-directed bound seed.
    // Pass 1 (if still no feasible point and budget remains): neutral zero/midpoint seed.
    let num_restarts = 2usize;

    for restart in 0..num_restarts {
        if work_ops >= cfg.max_work_ops || cfg.budget.is_time_exceeded() || best_inc.is_some() {
            break;
        }

        state.reset_start(lp, &is_int, input.lp_seed, restart);
        let restart_budget = if restart == 0 {
            (cfg.max_work_ops * 2) / 3
        } else {
            cfg.max_work_ops
        };

        let mut step = 0u64;
        let mut last_moved = vec![0u64; n];
        let mut best_near_x: Option<Vec<f64>> = None;
        let mut best_near_viols = usize::MAX;
        let obj_cutoff: Option<f64> = best_min_obj.map(|b| b - 1e-4 * (1.0 + b.abs()));
        let mut obj_weight = if obj_cutoff.is_some() {
            1.0 / max_abs_obj
        } else {
            0.0
        };

        while work_ops < restart_budget {
            if step.is_multiple_of(16) && cfg.budget.is_time_exceeded() {
                break;
            }
            step += 1;

            if state.viol_rows.len() < best_near_viols && state.viol_rows.len() <= 64 {
                best_near_viols = state.viol_rows.len();
                best_near_x = Some(state.x.clone());
            }

            if state.viol_rows.is_empty() {
                obj_improve::greedy_objective_polish(
                    &mut state,
                    lp,
                    &is_int,
                    &mut work_ops,
                    restart_budget,
                    cfg.budget,
                );
                work_ops += (lp.row_vals.len() as u64 / 4).max(1);
                if let Some((orig_obj, min_obj, orig_sol)) =
                    verify_and_eval(orig_problem, reduced, map, &state.x, best_min_obj)
                {
                    best_min_obj = Some(min_obj);
                    best_inc = Some(obj_improve::BestFjInc {
                        orig_obj: Some(orig_obj),
                        min_obj,
                        orig_sol: Some(orig_sol),
                        reduced_x: state.x.clone(),
                    });
                    break;
                }
                // Even if feasible solution matched existing cfg.best_min_obj, seed the
                // objective-improvement jump phase from it so we can push strictly below best_min_obj.
                if let Some(prev_min) = best_min_obj
                    && verify_and_eval(orig_problem, reduced, map, &state.x, None).is_some()
                {
                    best_inc = Some(obj_improve::BestFjInc {
                        orig_obj: None,
                        min_obj: prev_min,
                        orig_sol: None,
                        reduced_x: state.x.clone(),
                    });
                    break;
                }
                break;
            }

            state.collect_candidates(lp, &mut work_ops);
            let eff_obj_cut = if obj_weight > 0.0 { obj_cutoff } else { None };
            let mut best_move: Option<(usize, f64, f64, f64)> = None;
            for idx in 0..state.cand_vars.len() {
                let j = state.cand_vars[idx];
                if state.is_fixed(j) {
                    continue;
                }
                let (cand_val, score, obj_imp) = state.best_jump_for_var(
                    lp,
                    j,
                    is_int[j],
                    eff_obj_cut,
                    obj_weight,
                    &mut work_ops,
                );
                if score > 1e-9 && (cand_val - state.x[j]).abs() > 1e-12 {
                    let better = best_move.is_none_or(|(bj, _, bs, bo)| {
                        score > bs * (1.0 + 1e-9)
                            || ((score - bs).abs() <= 1e-9 * bs.max(1.0)
                                && (obj_imp > bo + 1e-9
                                    || ((obj_imp - bo).abs() <= 1e-9 && j < bj)))
                    });
                    if better {
                        best_move = Some((j, cand_val, score, obj_imp));
                    }
                }
            }

            if let Some((j, new_val, _, _)) = best_move {
                state.apply_jump(lp, j, new_val, &mut work_ops);
                last_moved[j] = step;
                continue;
            }

            work_ops += (state.viol_rows.len() as u64).max(1);
            state.bump_violated_weights();
            if eff_obj_cut.is_some_and(|cut| state.cur_min_obj > cut) {
                obj_weight = (obj_weight * 1.15).min(1e4 / max_abs_obj);
            }

            if let Some((j, new_val)) =
                state.select_escape_move(lp, &is_int, step, &last_moved, &mut work_ops)
            {
                state.apply_jump(lp, j, new_val, &mut work_ops);
                last_moved[j] = step;
            } else {
                break;
            }
        }

        // Mixed-integer continuous LP repair: if we found a near-feasible integer assignment
        // on a medium-sized mixed-integer problem, solve 1 LP with integers fixed!
        if best_inc.is_none()
            && has_continuous
            && lp.num_rows <= 15_000
            && !cfg.budget.is_time_exceeded()
            && let Some(ref mut solver) = lp_solver
            && let Some(px) = best_near_x.as_ref()
            && let Some((orig_obj, min_obj, orig_sol, rep_x)) = try_lp_continuous_repair(
                input,
                solver,
                px,
                &is_int,
                best_min_obj,
                cfg.seed.wrapping_add(restart as u64 + 77),
                lp_iters,
            )
        {
            best_min_obj = Some(min_obj);
            best_inc = Some(obj_improve::BestFjInc {
                orig_obj: Some(orig_obj),
                min_obj,
                orig_sol: Some(orig_sol),
                reduced_x: rep_x,
            });
        }
    }

    if let Some(mut inc) = best_inc {
        let max_obj_work_ops = cfg.max_work_ops;
        if work_ops < max_obj_work_ops && !cfg.budget.is_time_exceeded() {
            state.restore_x(lp, &inc.reduced_x, &mut work_ops);
            let mut obj_ctx = obj_improve::ObjImproveCtx {
                input,
                state: &mut state,
                is_int: &is_int,
                has_continuous,
                best: &mut inc,
                work_ops: &mut work_ops,
                max_obj_work_ops,
            };
            obj_improve::run_obj_improvement_phase(&mut obj_ctx, lp_solver, lp_iters);
        }
        crate::work::add(work_ops.max(1));
        return match (inc.orig_obj, inc.orig_sol) {
            (Some(obj), Some(sol)) => Some((obj, sol)),
            _ => None,
        };
    }

    crate::work::add(work_ops.max(1));
    None
}

pub(super) struct FjState<'a> {
    pub(super) col_lb: &'a [f64],
    pub(super) col_ub: &'a [f64],
    pub(super) x: Vec<f64>,
    pub(super) act: Vec<f64>,
    pub(super) cur_min_obj: f64,
    pub(super) row_w: Vec<f64>,
    row_scale: Vec<f64>,
    max_weight: f64,
    pub(super) viol_rows: Vec<usize>,
    viol_pos: Vec<usize>,
    best_viol_rows: usize,
    pub(super) cand_vars: Vec<usize>,
    pub(super) cand_mark: Vec<u32>,
    pub(super) cand_stamp: u32,
    pub(super) dirty_rows: Vec<usize>,
    dirty_row_mark: Vec<u32>,
    dirty_row_stamp: u32,
    pub(super) obj_vars: Vec<usize>,
    bp_buf: Vec<(f64, f64)>,
    rng: u64,
    pub(super) max_abs_obj: f64,
}

impl<'a> FjState<'a> {
    fn new(
        lp: &LpProblem,
        col_lb: &'a [f64],
        col_ub: &'a [f64],
        row_scale: &[f64],
        max_abs_obj: f64,
        seed: u64,
    ) -> Self {
        let n = lp.num_cols;
        let m = lp.num_rows;
        let row_w: Vec<f64> = row_scale.iter().map(|&s| 1.0 / s).collect();
        let mut obj_vars: Vec<usize> = (0..n)
            .filter(|&j| {
                lp.obj[j].abs() > 1e-12
                    && !(col_lb[j].is_finite()
                        && col_ub[j].is_finite()
                        && (col_ub[j] - col_lb[j]).abs() <= BOUND_TOL)
            })
            .collect();
        if obj_vars.len() <= 200_000 {
            obj_vars.sort_by(|&a, &b| {
                lp.obj[b]
                    .abs()
                    .total_cmp(&lp.obj[a].abs())
                    .then_with(|| a.cmp(&b))
            });
        }
        Self {
            col_lb,
            col_ub,
            x: vec![0.0; n],
            act: vec![0.0; m],
            cur_min_obj: lp.min_obj_offset,
            row_w,
            row_scale: row_scale.to_vec(),
            max_weight: 1.0,
            viol_rows: Vec::new(),
            viol_pos: vec![usize::MAX; m],
            best_viol_rows: usize::MAX,
            cand_vars: Vec::with_capacity(MAX_CAND_VARS),
            cand_mark: vec![0u32; n],
            cand_stamp: 1,
            dirty_rows: Vec::with_capacity(64),
            dirty_row_mark: vec![0u32; m],
            dirty_row_stamp: 1,
            obj_vars,
            bp_buf: Vec::with_capacity(128),
            rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            max_abs_obj,
        }
    }

    pub(super) fn clear_dirty_rows(&mut self) {
        self.dirty_rows.clear();
        self.dirty_row_stamp = self.dirty_row_stamp.wrapping_add(1);
        if self.dirty_row_stamp == 0 {
            self.dirty_row_mark.fill(0);
            self.dirty_row_stamp = 1;
        }
    }

    #[inline]
    pub(super) fn is_fixed(&self, j: usize) -> bool {
        let lb = self.col_lb[j];
        let ub = self.col_ub[j];
        lb.is_finite() && ub.is_finite() && (ub - lb).abs() <= BOUND_TOL
    }

    pub(super) fn next_u64(&mut self) -> u64 {
        let mut z = self.rng;
        z ^= z << 13;
        z ^= z >> 7;
        z ^= z << 17;
        self.rng = z;
        z
    }

    pub(super) fn reset_weights(&mut self) {
        for (w, &s) in self.row_w.iter_mut().zip(self.row_scale.iter()) {
            *w = 1.0 / s;
        }
        self.max_weight = 1.0;
    }

    pub(super) fn reset_cand_marks(&mut self) {
        self.cand_stamp = self.cand_stamp.wrapping_add(1);
        if self.cand_stamp == 0 {
            self.cand_mark.fill(0);
            self.cand_stamp = 1;
        }
    }

    pub(super) fn restore_x(&mut self, lp: &LpProblem, target_x: &[f64], work_ops: &mut u64) {
        self.x.copy_from_slice(target_x);
        self.recompute_activities(lp);
        *work_ops += (lp.row_vals.len() as u64 / 4).max(1);
    }

    fn recompute_activities(&mut self, lp: &LpProblem) {
        let (n, m) = (lp.num_cols, lp.num_rows);
        self.act.fill(0.0);
        self.cur_min_obj = lp.min_obj_offset;
        for j in 0..n {
            let xj = self.x[j];
            if xj == 0.0 {
                continue;
            }
            self.cur_min_obj += lp.obj[j] * xj;
            for pos in lp.col_starts[j]..lp.col_starts[j + 1] {
                self.act[lp.col_rows[pos]] += lp.col_vals[pos] * xj;
            }
        }
        self.viol_rows.clear();
        self.viol_pos.fill(usize::MAX);
        for r in 0..m {
            if row_violation(self.act[r], lp.row_lhs[r], lp.row_rhs[r]) > 0.0 {
                self.viol_pos[r] = self.viol_rows.len();
                self.viol_rows.push(r);
            }
        }
        self.best_viol_rows = self.best_viol_rows.min(self.viol_rows.len());
    }

    fn reset_start(
        &mut self,
        lp: &LpProblem,
        is_int: &[bool],
        lp_seed: Option<&[f64]>,
        restart: usize,
    ) {
        let n = lp.num_cols;
        let m = lp.num_rows;
        for r in 0..m {
            self.row_w[r] = 1.0 / self.row_scale[r];
        }
        self.max_weight = 1.0;

        for j in 0..n {
            let lb = self.col_lb[j];
            let ub = self.col_ub[j];
            let raw = if restart == 0
                && let Some(seed_x) = lp_seed
            {
                seed_x[j]
            } else if restart == 0 && lp.obj[j] > 1e-12 && lb.is_finite() {
                lb
            } else if restart == 0 && lp.obj[j] < -1e-12 && ub.is_finite() {
                ub
            } else if lb <= 0.0 && ub >= 0.0 {
                0.0
            } else if restart > 0 && lb.is_finite() && ub.is_finite() {
                f64::midpoint(lb, ub)
            } else if lb.is_finite() {
                lb
            } else if ub.is_finite() {
                ub
            } else {
                0.0
            };
            let mut v = clamp_to_bounds(raw, lb, ub);
            if is_int[j] {
                v = clamp_to_bounds(v.round(), lb, ub);
            }
            self.x[j] = v;
        }

        // Compute initial row activities, objective, and violated-row set.
        self.recompute_activities(lp);
    }

    pub(super) fn collect_candidates(&mut self, lp: &LpProblem, work_ops: &mut u64) {
        self.reset_cand_marks();
        let stamp = self.cand_stamp;
        self.cand_vars.clear();

        let num_viol = self.viol_rows.len();
        let scan_count = num_viol.min(MAX_SCAN_ROWS);

        for s in 0..scan_count {
            let r = if num_viol <= MAX_SCAN_ROWS {
                self.viol_rows[s]
            } else {
                let idx = (self.next_u64() as usize) % num_viol;
                self.viol_rows[idx]
            };
            let start = lp.row_starts[r];
            let end = lp.row_starts[r + 1];
            let rlen = end - start;
            if rlen == 0 {
                continue;
            }
            if rlen <= MAX_ROW_SAMPLE {
                *work_ops += rlen as u64;
                for &c in &lp.row_cols[start..end] {
                    if self.cand_mark[c] != stamp && !self.is_fixed(c) {
                        self.cand_mark[c] = stamp;
                        self.cand_vars.push(c);
                        if self.cand_vars.len() >= MAX_CAND_VARS {
                            return;
                        }
                    }
                }
            } else {
                *work_ops += MAX_ROW_SAMPLE as u64;
                for _ in 0..MAX_ROW_SAMPLE {
                    let pos = start + ((self.next_u64() as usize) % rlen);
                    let c = lp.row_cols[pos];
                    if self.cand_mark[c] != stamp && !self.is_fixed(c) {
                        self.cand_mark[c] = stamp;
                        self.cand_vars.push(c);
                        if self.cand_vars.len() >= MAX_CAND_VARS {
                            return;
                        }
                    }
                }
            }
        }
    }

    /// Computes the exact optimal single-variable jump value `v*` minimizing weighted
    /// constraint violation plus the virtual objective cutoff `obj_w * max(0, c^T x - cut)`,
    /// returning `(v*, score_reduction, obj_improvement)`.
    #[allow(clippy::too_many_lines)]
    pub(super) fn best_jump_for_var(
        &mut self,
        lp: &LpProblem,
        j: usize,
        var_is_int: bool,
        obj_cut: Option<f64>,
        obj_w: f64,
        work_ops: &mut u64,
    ) -> (f64, f64, f64) {
        let lb = self.col_lb[j];
        let ub = self.col_ub[j];
        let cur_x = self.x[j];
        let c_j = lp.obj[j];
        let start = lp.col_starts[j];
        let end = lp.col_starts[j + 1];
        let col_len = end - start;
        *work_ops += (col_len as u64).max(1);

        // Ultra-fast O(col_len) exact path for binary variables in {0, 1}.
        if var_is_int && lb >= -BOUND_TOL && ub <= 1.0 + BOUND_TOL && (ub - lb) <= 1.0 + BOUND_TOL {
            let cand_v = if cur_x < 0.5 { 1.0 } else { 0.0 };
            let delta = cand_v - cur_x;
            let (mut old_cost, mut new_cost) = if let Some(cut) = obj_cut {
                (
                    obj_w * (self.cur_min_obj - cut).max(0.0),
                    obj_w * (self.cur_min_obj + c_j * delta - cut).max(0.0),
                )
            } else {
                (0.0, 0.0)
            };
            for pos in start..end {
                let r = lp.col_rows[pos];
                let a = lp.col_vals[pos];
                let w = self.row_w[r];
                let old_a = self.act[r];
                let new_a = old_a + a * delta;
                old_cost += w * row_violation(old_a, lp.row_lhs[r], lp.row_rhs[r]);
                new_cost += w * row_violation(new_a, lp.row_lhs[r], lp.row_rhs[r]);
            }
            return (cand_v, old_cost - new_cost, -c_j * delta);
        }

        // General continuous or integer variable: O(d log d) exact convex slope sweep!
        self.bp_buf.clear();
        let mut init_slope = 0.0_f64;

        // Include virtual objective cutoff `c_j * v + obj_base <= cut` directly in the slope sweep.
        if let Some(cut) = obj_cut
            && c_j.abs() > 1e-12
        {
            let obj_base = self.cur_min_obj - c_j * cur_x;
            let bp = (cut - obj_base) / c_j;
            if bp.is_finite() {
                let w_c = obj_w * c_j.abs();
                if c_j < 0.0 {
                    init_slope -= w_c;
                }
                self.bp_buf.push((bp, w_c));
            }
        }

        for pos in start..end {
            let r = lp.col_rows[pos];
            let a = lp.col_vals[pos];
            let abs_a = a.abs();
            if abs_a <= 1e-12 {
                continue;
            }
            let w_a = self.row_w[r] * abs_a;
            let base = self.act[r] - a * cur_x;
            let lhs = lp.row_lhs[r];
            let rhs = lp.row_rhs[r];

            let (lo_b, hi_b) = if a > 0.0 { (lhs, rhs) } else { (rhs, lhs) };
            if lo_b.is_finite() {
                let bp = (lo_b - base) / a;
                if bp.is_finite() {
                    init_slope -= w_a;
                    self.bp_buf.push((bp, w_a));
                }
            }
            if hi_b.is_finite() {
                let bp = (hi_b - base) / a;
                if bp.is_finite() {
                    self.bp_buf.push((bp, w_a));
                }
            }
        }

        if self.bp_buf.is_empty() {
            return (cur_x, 0.0, 0.0);
        }

        self.bp_buf.sort_by(|a, b| a.0.total_cmp(&b.0));

        // Walk sorted breakpoints to find exact minimizer where subgradient crosses 0.
        let mut slope = init_slope;
        let mut raw_opt = if slope >= 0.0 {
            if lb.is_finite() { lb } else { self.bp_buf[0].0 }
        } else {
            let mut found = if ub.is_finite() {
                ub
            } else {
                self.bp_buf[self.bp_buf.len() - 1].0
            };
            for &(bp, delta_s) in &self.bp_buf {
                slope += delta_s;
                if slope >= 0.0 {
                    found = bp;
                    break;
                }
            }
            found
        };

        raw_opt = clamp_to_bounds(raw_opt, lb, ub);
        if !raw_opt.is_finite() {
            return (cur_x, 0.0, 0.0);
        }

        let eval_at = |v: f64| -> f64 {
            let delta = v - cur_x;
            let mut cost = if let Some(cut) = obj_cut {
                obj_w * (self.cur_min_obj + c_j * delta - cut).max(0.0)
            } else {
                0.0
            };
            for pos in start..end {
                let r = lp.col_rows[pos];
                let new_a = self.act[r] + lp.col_vals[pos] * delta;
                cost += self.row_w[r] * row_violation(new_a, lp.row_lhs[r], lp.row_rhs[r]);
            }
            cost
        };

        let old_cost = eval_at(cur_x);
        let (best_v, best_cost) = if var_is_int {
            let vf = clamp_to_bounds(raw_opt.floor(), lb, ub);
            let vc = clamp_to_bounds(raw_opt.ceil(), lb, ub);
            let cf = eval_at(vf);
            if (vc - vf).abs() > 0.5 {
                let cc = eval_at(vc);
                if cc < cf { (vc, cc) } else { (vf, cf) }
            } else {
                (vf, cf)
            }
        } else {
            (raw_opt, eval_at(raw_opt))
        };

        *work_ops += col_len as u64;
        (best_v, old_cost - best_cost, -c_j * (best_v - cur_x))
    }

    pub(super) fn apply_jump(
        &mut self,
        lp: &LpProblem,
        j: usize,
        new_val: f64,
        work_ops: &mut u64,
    ) {
        let delta = new_val - self.x[j];
        if delta == 0.0 {
            return;
        }
        self.x[j] = new_val;
        self.cur_min_obj += lp.obj[j] * delta;

        let start = lp.col_starts[j];
        let end = lp.col_starts[j + 1];
        *work_ops += (end - start) as u64;

        for pos in start..end {
            let r = lp.col_rows[pos];
            if self.dirty_row_mark[r] != self.dirty_row_stamp {
                self.dirty_row_mark[r] = self.dirty_row_stamp;
                self.dirty_rows.push(r);
            }
            let new_act = self.act[r] + lp.col_vals[pos] * delta;
            self.act[r] = new_act;
            let is_v = row_violation(new_act, lp.row_lhs[r], lp.row_rhs[r]) > 0.0;
            let cur_pos = self.viol_pos[r];
            if is_v && cur_pos == usize::MAX {
                self.viol_pos[r] = self.viol_rows.len();
                self.viol_rows.push(r);
            } else if !is_v && cur_pos != usize::MAX {
                if let Some(moved_r) = self.viol_rows.pop()
                    && cur_pos < self.viol_rows.len()
                {
                    self.viol_rows[cur_pos] = moved_r;
                    self.viol_pos[moved_r] = cur_pos;
                }
                self.viol_pos[r] = usize::MAX;
            }
        }
        self.best_viol_rows = self.best_viol_rows.min(self.viol_rows.len());
    }

    pub(super) fn bump_violated_weights(&mut self) {
        for &r in &self.viol_rows {
            let nw = self.row_w[r] + (1.0 / self.row_scale[r]);
            self.row_w[r] = nw;
            if nw > self.max_weight {
                self.max_weight = nw;
            }
        }
        if self.max_weight > MAX_WEIGHT_BEFORE_DECAY {
            for w in &mut self.row_w {
                *w = (*w * 0.5).max(1e-12);
            }
            self.max_weight *= 0.5;
        }
    }

    pub(super) fn select_escape_move(
        &mut self,
        lp: &LpProblem,
        is_int: &[bool],
        step: u64,
        last_moved: &[u64],
        work_ops: &mut u64,
    ) -> Option<(usize, f64)> {
        let num_viol = self.viol_rows.len();
        if num_viol == 0 {
            return None;
        }
        let max_tries = num_viol.min(8);
        let start_r_idx = (self.next_u64() as usize) % num_viol;
        for attempt in 0..max_tries {
            let r = self.viol_rows[(start_r_idx + attempt) % num_viol];
            let start = lp.row_starts[r];
            let end = lp.row_starts[r + 1];
            let rlen = end - start;
            if rlen == 0 {
                continue;
            }

            let need_increase = lp.row_lhs[r].is_finite() && self.act[r] < lp.row_lhs[r] - FEAS_TOL;
            let target_bound = if need_increase {
                lp.row_lhs[r]
            } else {
                lp.row_rhs[r]
            };
            let gap = target_bound - self.act[r];

            let mut best: Option<(u8, u64, usize, f64)> = None;
            let checks = rlen.min(MAX_ROW_SAMPLE);
            *work_ops += checks as u64;

            for k in 0..checks {
                let pos = if rlen <= MAX_ROW_SAMPLE {
                    start + k
                } else {
                    start + ((self.next_u64() as usize) % rlen)
                };
                let j = lp.row_cols[pos];
                let a = lp.row_vals[pos];
                if a.abs() <= 1e-12 || self.is_fixed(j) {
                    continue;
                }
                let lb = self.col_lb[j];
                let ub = self.col_ub[j];
                let raw_target = self.x[j] + gap / a;
                let mut new_val = clamp_to_bounds(raw_target, lb, ub);
                if is_int[j] {
                    new_val = if raw_target > self.x[j] {
                        clamp_to_bounds(raw_target.ceil(), lb, ub)
                    } else {
                        clamp_to_bounds(raw_target.floor(), lb, ub)
                    };
                }
                if (new_val - self.x[j]).abs() <= 1e-12 {
                    continue;
                }
                let tabu_pen = u8::from(step.saturating_sub(last_moved[j]) <= 3);
                let better = match best {
                    None => true,
                    Some((bt, bl, _, _)) => tabu_pen < bt || (tabu_pen == bt && last_moved[j] < bl),
                };
                if better {
                    best = Some((tabu_pen, last_moved[j], j, new_val));
                }
            }

            if let Some((_, _, j, v)) = best {
                return Some((j, v));
            }
        }
        None
    }
}

#[inline]
pub(super) fn row_violation(act: f64, lhs: f64, rhs: f64) -> f64 {
    if lhs.is_finite() && act < lhs - FEAS_TOL {
        lhs - act
    } else if rhs.is_finite() && act > rhs + FEAS_TOL {
        act - rhs
    } else {
        0.0
    }
}

#[inline]
pub(super) fn clamp_to_bounds(val: f64, lb: f64, ub: f64) -> f64 {
    let mut v = val;
    if lb.is_finite() && v < lb {
        v = lb;
    }
    if ub.is_finite() && v > ub {
        v = ub;
    }
    v
}

pub(super) fn verify_and_eval(
    orig_problem: &MipProblem,
    reduced: &MipProblem,
    map: &PresolveMap,
    reduced_x: &[f64],
    best_min_obj: Option<f64>,
) -> Option<(f64, f64, Vec<f64>)> {
    let mut polished = reduced_x.to_vec();
    polish_reduced_solution(reduced, &mut polished);
    let orig_vals = map.unmap_solution(&polished);
    let orig_obj = verify_original_solution(orig_problem, &orig_vals)?;
    let min_obj = match orig_problem.obj_sense {
        crate::problem::ObjSense::Minimize => orig_obj,
        crate::problem::ObjSense::Maximize => -orig_obj,
    };
    if best_min_obj.is_some_and(|b| min_obj >= b - 1e-7 * (1.0 + b.abs())) {
        return None;
    }
    Some((orig_obj, min_obj, orig_vals))
}

/// Solves a single LP fixing integer variables at `candidate_x` to repair continuous variables.
pub(super) fn try_lp_continuous_repair(
    input: &FeasJumpInput<'_>,
    lp_solver: &mut DualSimplexSolver,
    candidate_x: &[f64],
    is_int: &[bool],
    best_min_obj: Option<f64>,
    seed: u64,
    lp_iters: &mut u64,
) -> Option<(f64, f64, Vec<f64>, Vec<f64>)> {
    let (budget, lp) = (input.cfg.budget, input.lp);
    let max_iters = budget.remaining_lp_iters(*lp_iters, 10_000) as u64;
    if max_iters == 0 || budget.remaining_secs() <= 0.02 || budget.lp_iters_exceeded(*lp_iters) {
        return None;
    }
    let (mut fix_lb, mut fix_ub) = (input.cur_lb.to_vec(), input.cur_ub.to_vec());
    for j in 0..lp.num_cols {
        if is_int[j] {
            let v = clamp_to_bounds(candidate_x[j].round(), input.cur_lb[j], input.cur_ub[j]);
            (fix_lb[j], fix_ub[j]) = (v, v);
        }
    }
    let lp_cfg = LpConfig {
        max_iters,
        time_limit_s: budget.lp_time_limit_s(0.25),
        seed,
        skip_safe_dual: true,
        ..LpConfig::default()
    };
    let sol = lp_solver.solve_with_bounds(&fix_lb, &fix_ub, None, &lp_cfg);
    *lp_iters += sol.iters;
    if sol.status != LpStatus::Optimal {
        return None;
    }
    let (o, m, s) = verify_and_eval(
        input.orig_problem,
        input.reduced,
        input.map,
        &sol.primal,
        best_min_obj,
    )?;
    Some((o, m, s, sol.primal))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::problem::{ConstraintRow, ObjSense, RowSense, Variable};

    #[test]
    fn feasibility_jump_finds_feasible_and_improves_objective() {
        // Set covering + general integer capacity MIP:
        // min 3 x0 + 2 x1 + 5 x2 + 1 y
        // s.t. x0 + x1 >= 1
        //      x1 + x2 >= 1
        //      2 x0 + 3 x1 + 4 x2 - y <= 3
        //      y in {0..5}, x in {0, 1}.
        // Optimal: x0=0, x1=1, x2=0, y=0 -> obj = 2.0.
        let vars = vec![
            Variable {
                name: "x0".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 3.0,
            },
            Variable {
                name: "x1".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 2.0,
            },
            Variable {
                name: "x2".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 5.0,
            },
            Variable {
                name: "y".to_string(),
                var_type: VarType::Integer,
                lb: 0.0,
                ub: 5.0,
                obj: 1.0,
            },
        ];
        let rows = vec![
            ConstraintRow {
                name: "c1".to_string(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            },
            ConstraintRow {
                name: "c2".to_string(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(1), ColIdx(2)],
                vals: vec![1.0, 1.0],
            },
            ConstraintRow {
                name: "c3".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 3.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(3)],
                vals: vec![2.0, 3.0, 4.0, -1.0],
            },
        ];
        let prob = MipProblem::new(
            "fj_test".to_string(),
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
        let lp = LpProblem::from_mip(&prob, None, None);
        let mut lp_iters = 0u64;
        let res = try_feasibility_jump(
            &prob,
            &prob,
            &map,
            &lp,
            None,
            None,
            FeasJumpConfig {
                max_work_ops: 200_000,
                budget: Budget::unbounded(),
                seed: 42,
                best_min_obj: None,
            },
            &mut lp_iters,
        );
        assert!(
            res.is_some(),
            "Feasibility Jump must find feasible solution"
        );
        if let Some((orig_obj, sol)) = res {
            assert!(verify_original_solution(&prob, &sol).is_some());
            assert!(
                orig_obj <= 2.0 + 1e-6,
                "expected optimal obj 2.0, got {orig_obj}"
            );
        }
    }

    #[test]
    fn viol_pos_inverse_index_matches_viol_rows_and_tracks_best_viol_rows() {
        let vars = vec![
            Variable {
                name: "x0".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 1.0,
            },
            Variable {
                name: "x1".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 1.0,
            },
        ];
        let rows = vec![
            ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0)],
                vals: vec![1.0],
            },
            ConstraintRow {
                name: "r1".to_string(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(1)],
                vals: vec![1.0],
            },
            ConstraintRow {
                name: "r2".to_string(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            },
        ];
        let prob = MipProblem::new(
            "viol_pos_test".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let row_scale = vec![1.0; lp.num_rows];
        let mut st = FjState::new(&lp, &lp.col_lb, &lp.col_ub, &row_scale, 1.0, 7);
        let is_int = vec![true, true];
        st.reset_start(&lp, &is_int, Some(&[0.0, 0.0]), 0);
        let assert_invariants = |s: &FjState<'_>| {
            for (idx, &r) in s.viol_rows.iter().enumerate() {
                assert_eq!(s.viol_pos[r], idx);
            }
            for r in 0..lp.num_rows {
                if s.viol_pos[r] == usize::MAX {
                    assert!(!s.viol_rows.contains(&r));
                } else {
                    assert_eq!(s.viol_rows[s.viol_pos[r]], r);
                }
            }
        };
        assert_eq!(st.viol_rows.len(), 3);
        assert_eq!(st.best_viol_rows, 3);
        assert_invariants(&st);

        let mut ops = 0u64;
        st.apply_jump(&lp, 0, 1.0, &mut ops); // satisfies r0 (head) and r2 (tail), leaving r1
        assert_eq!(st.viol_rows, vec![1]);
        assert_eq!(st.best_viol_rows, 1);
        assert_invariants(&st);

        st.apply_jump(&lp, 1, 1.0, &mut ops); // satisfies r1
        assert_eq!(st.viol_rows, Vec::<usize>::new());
        assert_eq!(st.best_viol_rows, 0);
        assert_invariants(&st);

        st.apply_jump(&lp, 0, 0.0, &mut ops); // re-violates r0
        assert_eq!(st.viol_rows, vec![0]);
        assert_eq!(st.best_viol_rows, 0);
        assert_invariants(&st);
    }

    #[test]
    fn feasibility_jump_respects_local_node_bounds_and_warm_start() {
        // min 3 x0 + 2 x1 + 5 x2 s.t. x0 + x1 >= 1, x1 + x2 >= 1, x in {0, 1}.
        // Local node bound fixes x1 = 0 -> only feasible solution is x0 = 1, x1 = 0, x2 = 1 (obj 8).
        let vars = vec![
            Variable {
                name: "x0".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 3.0,
            },
            Variable {
                name: "x1".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 2.0,
            },
            Variable {
                name: "x2".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 5.0,
            },
        ];
        let rows = vec![
            ConstraintRow {
                name: "c1".to_string(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            },
            ConstraintRow {
                name: "c2".to_string(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(1), ColIdx(2)],
                vals: vec![1.0, 1.0],
            },
        ];
        let prob = MipProblem::new(
            "fj_local_bounds".to_string(),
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
        let lp = LpProblem::from_mip(&prob, None, None);
        let node_lb = vec![0.0, 0.0, 0.0];
        let node_ub = vec![1.0, 0.0, 1.0];
        let seed_x = vec![0.4, 0.0, 0.6];
        let mut lp_iters = 0u64;
        let input = FeasJumpInput {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            lp: &lp,
            cur_lb: &node_lb,
            cur_ub: &node_ub,
            lp_seed: Some(&seed_x),
            cfg: FeasJumpConfig {
                max_work_ops: 50_000,
                budget: Budget::unbounded(),
                seed: 42,
                best_min_obj: None,
            },
        };
        let res = try_feasibility_jump_with_bounds(&input, None, &mut lp_iters);
        assert!(res.is_some(), "FJ must find feasible under local bounds");
        if let Some((obj, sol)) = res {
            assert!(verify_original_solution(&prob, &sol).is_some());
            assert!(sol[1].abs() <= 1e-6, "local ub x1=0 must be respected");
            assert!((obj - 8.0).abs() <= 1e-6, "expected obj 8.0, got {obj}");
        }
    }

    #[test]
    fn objective_guided_feas_jump_escapes_trivial_zero_incumbent() {
        // Facility-opening + coupled-flow MIP where x = 0 is a trivial feasible incumbent (obj = 0).
        // Each binary facility y_i has positive opening cost +4, while 3 coupled flow variables
        // x_{i,k} in [0, 1] linked via x_{i,k} <= y_i each have negative cost -3 (net -5 per facility).
        // Pure 1-variable greedy polish cannot move from x = 0 because every x_{i,k} is blocked
        // by y_i = 0 and opening y_i alone increases cost by +4.
        // The objective-guided improvement phase must escape obj = 0 and find a strictly negative
        // verified feasible solution deterministically.
        let mut vars = Vec::new();
        let mut rows = Vec::new();
        for f in 0..3 {
            let y_idx = vars.len();
            vars.push(Variable {
                name: format!("y{f}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 4.0,
            });
            for k in 0..3 {
                let x_idx = vars.len();
                vars.push(Variable {
                    name: format!("x{f}_{k}"),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -3.0,
                });
                rows.push(ConstraintRow {
                    name: format!("link_{f}_{k}"),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(x_idx as u32), ColIdx(y_idx as u32)],
                    vals: vec![1.0, -1.0],
                });
            }
        }
        let prob = MipProblem::new(
            "fj_obj_improve".to_string(),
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
        let lp = LpProblem::from_mip(&prob, None, None);
        let zero_seed = vec![0.0; prob.num_vars()];
        assert_eq!(verify_original_solution(&prob, &zero_seed), Some(0.0));

        let run_once = || {
            let mut lp_iters = 0u64;
            try_feasibility_jump(
                &prob,
                &prob,
                &map,
                &lp,
                Some(&zero_seed),
                None,
                FeasJumpConfig {
                    max_work_ops: 200_000,
                    budget: Budget::unbounded(),
                    seed: 42,
                    best_min_obj: None,
                },
                &mut lp_iters,
            )
        };
        let res_a = run_once();
        let res_b = run_once();
        assert_eq!(res_a, res_b, "objective-guided FJ must be deterministic");
        assert!(res_a.is_some(), "FJ must return a verified solution");
        if let Some((obj, sol)) = res_a {
            assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
            assert!(
                obj <= -5.0 + 1e-6,
                "objective-guided FJ must escape trivial 0.0 incumbent and reach <= -5.0, got {obj}"
            );
        }
    }
}
