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

use crate::budget::Budget;
use crate::lp::{DualSimplexSolver, LpConfig, LpProblem, LpStatus};
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, VarType};
use crate::search::heuristics::{polish_reduced_solution, verify_original_solution};

const FEAS_TOL: f64 = 1e-6;
const BOUND_TOL: f64 = 1e-9;
const MAX_WEIGHT_BEFORE_DECAY: f64 = 1e6;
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

/// Runs LP-free Feasibility Jump on `reduced`/`lp`, optionally seeded from `lp_seed`
/// (e.g., the root LP relaxation) and optionally polishing continuous variables via `lp_solver`.
///
/// Returns `Some((orig_obj, orig_solution))` for the best verified feasible solution found.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn try_feasibility_jump(
    orig_problem: &MipProblem,
    reduced: &MipProblem,
    map: &PresolveMap,
    lp: &LpProblem,
    lp_seed: Option<&[f64]>,
    mut lp_solver: Option<&mut DualSimplexSolver>,
    cfg: FeasJumpConfig,
    lp_iters: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    let n = lp.num_cols;
    let m = lp.num_rows;
    if n == 0 || m == 0 || cfg.budget.is_time_exceeded() {
        return None;
    }

    let is_int: Vec<bool> = reduced
        .vars
        .iter()
        .map(|v| matches!(v.var_type, VarType::Binary | VarType::Integer))
        .collect();
    let has_continuous = is_int.iter().any(|&b| !b);

    // Precompute row scales so badly scaled constraints do not distort Lagrangian weights.
    let mut row_scale = vec![1.0_f64; m];
    for (r, slot) in row_scale.iter_mut().enumerate() {
        let mut mx = 0.0_f64;
        for &v in &lp.row_vals[lp.row_starts[r]..lp.row_starts[r + 1]] {
            mx = mx.max(v.abs());
        }
        if mx > 1.0 {
            *slot = mx;
        }
    }
    let max_abs_obj = lp
        .obj
        .iter()
        .fold(0.0_f64, |acc, &c| acc.max(c.abs()))
        .max(1.0);

    let mut state = FjState::new(lp, &is_int, &row_scale, max_abs_obj, cfg.seed);

    let mut best_orig_sol: Option<Vec<f64>> = None;
    let mut best_orig_obj: Option<f64> = None;
    let mut best_min_obj = cfg.best_min_obj;
    let mut work_ops = 0u64;

    // Build deterministic starting points:
    // Pass 0: LP-rounded seed (if provided) or cost-directed bound seed.
    // Pass 1 (if still no incumbent and budget remains): neutral zero/midpoint seed.
    let num_restarts = 2usize;

    for restart in 0..num_restarts {
        if work_ops >= cfg.max_work_ops || cfg.budget.is_time_exceeded() {
            break;
        }
        if restart > 0 && best_orig_sol.is_some() {
            break;
        }

        state.reset_start(lp, &is_int, lp_seed, restart);
        let restart_budget = if restart == 0 {
            (cfg.max_work_ops * 2) / 3
        } else {
            cfg.max_work_ops
        };

        let mut step = 0u64;
        let mut last_moved = vec![0u64; n];
        let mut best_near_x: Option<Vec<f64>> = None;
        let mut best_near_viols = usize::MAX;
        let mut obj_cutoff: Option<f64> = best_min_obj.map(|b| b - 1e-4 * (1.0 + b.abs()));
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
                // Feasible in reduced space! Polish greedily, unmap, and verify on original problem.
                state.greedy_objective_polish(
                    lp,
                    &is_int,
                    &mut work_ops,
                    restart_budget,
                    cfg.budget,
                );
                work_ops += (lp.row_vals.len() as u64).max(1);
                if cfg.budget.is_time_exceeded() {
                    // Still verify once before exiting so we never discard a feasible solution.
                    if let Some((orig_obj, min_obj, orig_sol)) =
                        verify_and_eval(orig_problem, reduced, map, lp, &state.x, best_min_obj)
                    {
                        best_min_obj = Some(min_obj);
                        best_orig_obj = Some(orig_obj);
                        best_orig_sol = Some(orig_sol);
                    }
                    break;
                }
                let improved_inc = if let Some((orig_obj, min_obj, orig_sol)) =
                    verify_and_eval(orig_problem, reduced, map, lp, &state.x, best_min_obj)
                {
                    best_min_obj = Some(min_obj);
                    best_orig_obj = Some(orig_obj);
                    best_orig_sol = Some(orig_sol);
                    obj_cutoff = Some(min_obj - 1e-3 * (1.0 + min_obj.abs()));
                    obj_weight = (state.avg_weight() * 2.0 / max_abs_obj).max(1e-6);
                    true
                } else {
                    false
                };

                if !improved_inc && obj_cutoff.is_some() {
                    obj_weight = (obj_weight * 1.5).clamp(1e-6, 1e4 / max_abs_obj);
                }
                if !state.take_objective_step(lp, &is_int, &mut work_ops) {
                    break;
                }
                continue;
            }

            // Collect candidate variables from up to MAX_SCAN_ROWS violated rows.
            state.collect_candidates(lp, &mut work_ops);

            // Evaluate exact optimal single-variable jump for each candidate, including the exact
            // piecewise-linear virtual objective cutoff `sum c_j x_j <= obj_cutoff` whenever set.
            let eff_obj_cut = if obj_weight > 0.0 { obj_cutoff } else { None };

            let mut best_move: Option<(usize, f64, f64, f64)> = None; // (j, new_val, score, obj_imp)
            for idx in 0..state.cand_vars.len() {
                let j = state.cand_vars[idx];
                if lp.col_lb[j].is_finite()
                    && lp.col_ub[j].is_finite()
                    && (lp.col_ub[j] - lp.col_lb[j]).abs() <= BOUND_TOL
                {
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
                    let better = match best_move {
                        None => true,
                        Some((bj, _, bs, bo)) => {
                            score > bs * (1.0 + 1e-9)
                                || ((score - bs).abs() <= 1e-9 * bs.max(1.0)
                                    && (obj_imp > bo + 1e-9
                                        || ((obj_imp - bo).abs() <= 1e-9 && j < bj)))
                        }
                    };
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

            // Local minimum: increment Lagrangian weights on all currently violated rows.
            work_ops += (state.viol_rows.len() as u64).max(1);
            state.bump_violated_weights();
            if eff_obj_cut.is_some_and(|cut| state.cur_min_obj > cut) {
                obj_weight = (obj_weight * 1.15).min(1e4 / max_abs_obj);
            }

            // Take a tabu-guarded escape move on one violated row.
            if let Some((j, new_val)) =
                state.select_escape_move(lp, &is_int, step, &last_moved, &mut work_ops)
            {
                state.apply_jump(lp, j, new_val, &mut work_ops);
                last_moved[j] = step;
            } else {
                break;
            }
        }

        // Mixed-integer continuous LP repair: if we found a feasible or near-feasible integer
        // assignment on a medium-sized mixed-integer problem, solve 1 LP with integers fixed!
        if has_continuous
            && lp.num_rows <= 15_000
            && !cfg.budget.is_time_exceeded()
            && let Some(ref mut solver) = lp_solver
        {
            let probe_x = if state.viol_rows.is_empty() {
                Some(&state.x)
            } else {
                best_near_x.as_ref()
            };
            if let Some(px) = probe_x
                && let Some((orig_obj, min_obj, orig_sol)) = try_lp_continuous_repair(
                    orig_problem,
                    reduced,
                    map,
                    lp,
                    solver,
                    px,
                    &is_int,
                    best_min_obj,
                    cfg.budget,
                    cfg.seed.wrapping_add(restart as u64 + 77),
                    lp_iters,
                )
            {
                best_min_obj = Some(min_obj);
                best_orig_obj = Some(orig_obj);
                best_orig_sol = Some(orig_sol);
            }
        }
    }

    match (best_orig_obj, best_orig_sol) {
        (Some(obj), Some(sol)) => Some((obj, sol)),
        _ => None,
    }
}

struct FjState {
    x: Vec<f64>,
    act: Vec<f64>,
    cur_min_obj: f64,
    row_w: Vec<f64>,
    row_scale: Vec<f64>,
    max_weight: f64,
    viol_rows: Vec<usize>,
    in_viol: Vec<bool>,
    cand_vars: Vec<usize>,
    cand_mark: Vec<u32>,
    cand_stamp: u32,
    bp_buf: Vec<(f64, f64)>,
    rng: u64,
    max_abs_obj: f64,
}

impl FjState {
    fn new(
        lp: &LpProblem,
        _is_int: &[bool],
        row_scale: &[f64],
        max_abs_obj: f64,
        seed: u64,
    ) -> Self {
        let n = lp.num_cols;
        let m = lp.num_rows;
        let row_w: Vec<f64> = row_scale.iter().map(|&s| 1.0 / s).collect();
        Self {
            x: vec![0.0; n],
            act: vec![0.0; m],
            cur_min_obj: lp.min_obj_offset,
            row_w,
            row_scale: row_scale.to_vec(),
            max_weight: 1.0,
            viol_rows: Vec::new(),
            in_viol: vec![false; m],
            cand_vars: Vec::with_capacity(MAX_CAND_VARS),
            cand_mark: vec![0u32; n],
            cand_stamp: 1,
            bp_buf: Vec::with_capacity(128),
            rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            max_abs_obj,
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut z = self.rng;
        z ^= z << 13;
        z ^= z >> 7;
        z ^= z << 17;
        self.rng = z;
        z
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
            let lb = lp.col_lb[j];
            let ub = lp.col_ub[j];
            let raw = if restart == 0
                && let Some(seed_x) = lp_seed
            {
                seed_x[j]
            } else if restart == 0 {
                // Cost-directed feasible bound start.
                if lp.obj[j] > 1e-12 && lb.is_finite() {
                    lb
                } else if lp.obj[j] < -1e-12 && ub.is_finite() {
                    ub
                } else if lb <= 0.0 && ub >= 0.0 {
                    0.0
                } else if lb.is_finite() {
                    lb
                } else if ub.is_finite() {
                    ub
                } else {
                    0.0
                }
            } else {
                // Second restart: neutral 0 / nearest bound / opposite binary bias.
                if lb <= 0.0 && ub >= 0.0 {
                    0.0
                } else if lb.is_finite() && ub.is_finite() {
                    f64::midpoint(lb, ub)
                } else if lb.is_finite() {
                    lb
                } else if ub.is_finite() {
                    ub
                } else {
                    0.0
                }
            };
            let mut v = clamp_to_bounds(raw, lb, ub);
            if is_int[j] {
                v = clamp_to_bounds(v.round(), lb, ub);
            }
            self.x[j] = v;
        }

        // Compute initial row activities, objective, and violated-row set.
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
        self.in_viol.fill(false);
        for r in 0..m {
            if row_violation(self.act[r], lp.row_lhs[r], lp.row_rhs[r]) > 0.0 {
                self.in_viol[r] = true;
                self.viol_rows.push(r);
            }
        }
    }

    fn avg_weight(&self) -> f64 {
        if self.viol_rows.is_empty() {
            1.0
        } else {
            let sum: f64 = self.viol_rows.iter().map(|&r| self.row_w[r]).sum();
            (sum / self.viol_rows.len() as f64).max(1e-6)
        }
    }

    fn collect_candidates(&mut self, lp: &LpProblem, work_ops: &mut u64) {
        self.cand_stamp = self.cand_stamp.wrapping_add(1);
        if self.cand_stamp == 0 {
            self.cand_mark.fill(0);
            self.cand_stamp = 1;
        }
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
                    if self.cand_mark[c] != stamp {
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
                    if self.cand_mark[c] != stamp {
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
    fn best_jump_for_var(
        &mut self,
        lp: &LpProblem,
        j: usize,
        var_is_int: bool,
        obj_cut: Option<f64>,
        obj_w: f64,
        work_ops: &mut u64,
    ) -> (f64, f64, f64) {
        let lb = lp.col_lb[j];
        let ub = lp.col_ub[j];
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

            if a > 0.0 {
                if lhs.is_finite() {
                    let bp = (lhs - base) / a;
                    if bp.is_finite() {
                        init_slope -= w_a;
                        self.bp_buf.push((bp, w_a));
                    }
                }
                if rhs.is_finite() {
                    let bp = (rhs - base) / a;
                    if bp.is_finite() {
                        self.bp_buf.push((bp, w_a));
                    }
                }
            } else {
                if rhs.is_finite() {
                    let bp = (rhs - base) / a;
                    if bp.is_finite() {
                        init_slope -= w_a;
                        self.bp_buf.push((bp, w_a));
                    }
                }
                if lhs.is_finite() {
                    let bp = (lhs - base) / a;
                    if bp.is_finite() {
                        self.bp_buf.push((bp, w_a));
                    }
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

    fn apply_jump(&mut self, lp: &LpProblem, j: usize, new_val: f64, work_ops: &mut u64) {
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
            let new_act = self.act[r] + lp.col_vals[pos] * delta;
            self.act[r] = new_act;
            let is_v = row_violation(new_act, lp.row_lhs[r], lp.row_rhs[r]) > 0.0;
            if is_v && !self.in_viol[r] {
                self.in_viol[r] = true;
                self.viol_rows.push(r);
            } else if !is_v && self.in_viol[r] {
                self.in_viol[r] = false;
                if let Some(p) = self.viol_rows.iter().position(|&rr| rr == r) {
                    self.viol_rows.swap_remove(p);
                }
            }
        }
    }

    fn bump_violated_weights(&mut self) {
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

    fn select_escape_move(
        &mut self,
        lp: &LpProblem,
        is_int: &[bool],
        step: u64,
        last_moved: &[u64],
        work_ops: &mut u64,
    ) -> Option<(usize, f64)> {
        if self.viol_rows.is_empty() {
            return None;
        }
        let r_idx = (self.next_u64() as usize) % self.viol_rows.len();
        let r = self.viol_rows[r_idx];
        let start = lp.row_starts[r];
        let end = lp.row_starts[r + 1];
        let rlen = end - start;
        if rlen == 0 {
            return None;
        }

        let need_increase = lp.row_lhs[r].is_finite() && self.act[r] < lp.row_lhs[r] - FEAS_TOL;
        let target_bound = if need_increase {
            lp.row_lhs[r]
        } else {
            lp.row_rhs[r]
        };
        let gap = target_bound - self.act[r];

        let mut best: Option<(u8, u64, usize, f64)> = None; // (tabu_pen, last_step, j, new_val)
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
            if a.abs() <= 1e-12 {
                continue;
            }
            let lb = lp.col_lb[j];
            let ub = lp.col_ub[j];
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

        best.map(|(_, _, j, v)| (j, v))
    }

    /// Single deterministic pass moving variables with nonzero objective in the improving
    /// direction as far as all touching rows allow while keeping feasibility intact.
    fn greedy_objective_polish(
        &mut self,
        lp: &LpProblem,
        is_int: &[bool],
        work_ops: &mut u64,
        work_budget: u64,
        budget: Budget,
    ) {
        for j in 0..lp.num_cols {
            if *work_ops >= work_budget || (j.is_multiple_of(512) && budget.is_time_exceeded()) {
                break;
            }
            let c = lp.obj[j];
            if c.abs() <= 1e-12 {
                continue;
            }
            let cur_x = self.x[j];
            let lb = lp.col_lb[j];
            let ub = lp.col_ub[j];
            let start = lp.col_starts[j];
            let end = lp.col_starts[j + 1];
            *work_ops += (end - start) as u64;

            if c > 0.0 {
                // Want to decrease x[j] toward lb.
                let mut min_v = lb;
                for pos in start..end {
                    let r = lp.col_rows[pos];
                    let a = lp.col_vals[pos];
                    let base = self.act[r] - a * cur_x;
                    if a > 1e-12 && lp.row_lhs[r].is_finite() {
                        min_v = min_v.max((lp.row_lhs[r] - base) / a);
                    } else if a < -1e-12 && lp.row_rhs[r].is_finite() {
                        min_v = min_v.max((lp.row_rhs[r] - base) / a);
                    }
                }
                if is_int[j] && min_v.is_finite() {
                    min_v = (min_v - 1e-9).ceil();
                }
                if min_v.is_finite() && min_v >= lb - BOUND_TOL && min_v < cur_x - 1e-9 {
                    let v = clamp_to_bounds(min_v, lb, ub);
                    self.apply_jump(lp, j, v, work_ops);
                }
            } else {
                // Want to increase x[j] toward ub.
                let mut max_v = ub;
                for pos in start..end {
                    let r = lp.col_rows[pos];
                    let a = lp.col_vals[pos];
                    let base = self.act[r] - a * cur_x;
                    if a > 1e-12 && lp.row_rhs[r].is_finite() {
                        max_v = max_v.min((lp.row_rhs[r] - base) / a);
                    } else if a < -1e-12 && lp.row_lhs[r].is_finite() {
                        max_v = max_v.min((lp.row_lhs[r] - base) / a);
                    }
                }
                if is_int[j] && max_v.is_finite() {
                    max_v = (max_v + 1e-9).floor();
                }
                if max_v.is_finite() && max_v <= ub + BOUND_TOL && max_v > cur_x + 1e-9 {
                    let v = clamp_to_bounds(max_v, lb, ub);
                    self.apply_jump(lp, j, v, work_ops);
                }
            }
        }
    }

    /// Picks a variable with nonzero objective that can move in the strictly improving direction
    /// to escape the current feasible solution and search for a strictly better incumbent.
    fn take_objective_step(&mut self, lp: &LpProblem, is_int: &[bool], work_ops: &mut u64) -> bool {
        let n = lp.num_cols;
        let start_idx = (self.next_u64() as usize) % n;
        let probes = n.min(256);
        let mut best: Option<(f64, usize, f64)> = None;
        for k in 0..probes {
            let j = (start_idx + k) % n;
            let c = lp.obj[j];
            if c.abs() <= 1e-12 {
                continue;
            }
            let cur_x = self.x[j];
            let lb = lp.col_lb[j];
            let ub = lp.col_ub[j];
            let target = if c > 0.0 {
                if is_int[j] {
                    clamp_to_bounds(cur_x - 1.0, lb, ub)
                } else if lb.is_finite() {
                    lb
                } else {
                    cur_x - 1.0
                }
            } else if is_int[j] {
                clamp_to_bounds(cur_x + 1.0, lb, ub)
            } else if ub.is_finite() {
                ub
            } else {
                cur_x + 1.0
            };
            let delta = target - cur_x;
            if delta.abs() <= 1e-12 {
                continue;
            }
            let gain = -c * delta / self.max_abs_obj;
            if best.is_none_or(|(bg, _, _)| gain > bg) {
                best = Some((gain, j, target));
            }
        }
        if let Some((_, j, target)) = best {
            self.apply_jump(lp, j, target, work_ops);
            true
        } else {
            false
        }
    }
}

#[inline]
fn row_violation(act: f64, lhs: f64, rhs: f64) -> f64 {
    if lhs.is_finite() && act < lhs - FEAS_TOL {
        lhs - act
    } else if rhs.is_finite() && act > rhs + FEAS_TOL {
        act - rhs
    } else {
        0.0
    }
}

#[inline]
fn clamp_to_bounds(val: f64, lb: f64, ub: f64) -> f64 {
    let mut v = val;
    if lb.is_finite() && v < lb {
        v = lb;
    }
    if ub.is_finite() && v > ub {
        v = ub;
    }
    v
}

fn verify_and_eval(
    orig_problem: &MipProblem,
    reduced: &MipProblem,
    map: &PresolveMap,
    lp: &LpProblem,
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
    let _ = lp;
    if best_min_obj.is_some_and(|b| min_obj >= b - 1e-7 * (1.0 + b.abs())) {
        return None;
    }
    Some((orig_obj, min_obj, orig_vals))
}

#[allow(clippy::too_many_arguments)]
fn try_lp_continuous_repair(
    orig_problem: &MipProblem,
    reduced: &MipProblem,
    map: &PresolveMap,
    lp: &LpProblem,
    lp_solver: &mut DualSimplexSolver,
    candidate_x: &[f64],
    is_int: &[bool],
    best_min_obj: Option<f64>,
    budget: Budget,
    seed: u64,
    lp_iters: &mut u64,
) -> Option<(f64, f64, Vec<f64>)> {
    if budget.remaining_secs() <= 0.02 || budget.lp_iters_exceeded(*lp_iters) {
        return None;
    }
    let mut fix_lb = lp.col_lb.clone();
    let mut fix_ub = lp.col_ub.clone();
    for j in 0..lp.num_cols {
        if is_int[j] {
            let v = clamp_to_bounds(candidate_x[j].round(), lp.col_lb[j], lp.col_ub[j]);
            fix_lb[j] = v;
            fix_ub[j] = v;
        }
    }
    let max_iters = budget.remaining_lp_iters(*lp_iters, 10_000) as u64;
    if max_iters == 0 {
        return None;
    }
    let lp_cfg = LpConfig {
        max_iters,
        time_limit_s: budget.lp_time_limit_s(0.25),
        seed,
        ..LpConfig::default()
    };
    let sol = lp_solver.solve_with_bounds(&fix_lb, &fix_ub, None, &lp_cfg);
    *lp_iters += sol.iters;
    if sol.status != LpStatus::Optimal {
        return None;
    }
    verify_and_eval(orig_problem, reduced, map, lp, &sol.primal, best_min_obj)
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
        if let Some((obj, sol)) = res {
            assert!(verify_original_solution(&prob, &sol).is_some());
            assert!(obj <= 2.0 + 1e-6, "expected optimal obj 2.0, got {obj}");
        }
    }
}
