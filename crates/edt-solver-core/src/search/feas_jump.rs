//! Feasibility Jump (Luteberget & Sartor 2023): an LP-free, deterministic
//! local-search primal heuristic for general Mixed-Integer Linear Programs.
//!
//! Operates directly on the sparse CSC/CSR representation of the presolved MIP:
//! - Maintains exact row activities, scale-free dynamic step weights, and an incremental
//!   `good_vars` candidate set refreshed on touched rows across four deterministic starts.
//! - Scores jumps by scale-invariant make/break plus normalized violation progress using
//!   exact row-satisfying targets (`O(d)` flips for binaries) and a convex slope sweep.
//! - Escapes local minima by bumping weights on violated rows before falling back to a
//!   tabu-guarded escape move or wide-row fallback kick.
//! - Once feasible, verifies the unmapped original-space solution, performs greedy
//!   feasibility-preserving objective polishing, and continues searching for strictly better
//!   feasible solutions using a virtual objective cutoff constraint.

#[path = "feas_jump_obj.rs"]
mod obj_improve;
#[path = "feas_jump_score.rs"]
mod score;

use crate::budget::Budget;
use crate::lp::{DualSimplexSolver, LpProblem};
use crate::presolve::PresolveMap;
use crate::problem::MipProblem;
use crate::search::local_model::{
    BOUND_TOL, COEFF_EPS, LpRepairCfg, PrimalAssign, ProblemView, SparseSet, StampList,
    VerifiedInc, clamp_bounds, decay_weights_if_over, imp_limit, is_binary_domain, is_fixed_bound,
    is_int_mask, row_violation,
};
use crate::search::types::compute_var_locks;

pub(super) const FEAS_TOL: f64 = crate::search::heuristics::FEAS_TOL;
pub(super) const MAX_WEIGHT_BEFORE_DECAY: f64 = 1e6;
const MAX_CAND_VARS_MIN: usize = 64;
const MAX_CAND_VARS_MAX: usize = 160;
const WEIGHT_BUMPS_BEFORE_ESCAPE: u32 = 3;
const STALL_STEPS_BEFORE_RESTART: u32 = 450;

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

impl<'a> FeasJumpInput<'a> {
    #[must_use]
    pub fn root(
        orig_problem: &'a MipProblem,
        reduced: &'a MipProblem,
        map: &'a PresolveMap,
        lp: &'a LpProblem,
        lp_seed: Option<&'a [f64]>,
        cfg: FeasJumpConfig,
    ) -> Self {
        Self {
            orig_problem,
            reduced,
            map,
            lp,
            cur_lb: &lp.col_lb,
            cur_ub: &lp.col_ub,
            lp_seed,
            cfg,
        }
    }

    #[inline]
    pub(super) fn view(&self) -> ProblemView<'a> {
        ProblemView {
            orig_problem: self.orig_problem,
            reduced: self.reduced,
            map: self.map,
        }
    }
}

/// Runs LP-free Feasibility Jump under local bounds `[input.cur_lb, input.cur_ub]` with optional
/// warm-start primal vector `input.lp_seed` and optional LP continuous-variable repair.
///
/// Returns `Some((orig_obj, orig_solution))` for the best verified feasible solution found.
pub fn try_feasibility_jump_with_bounds(
    input: &FeasJumpInput<'_>,
    mut lp_solver: Option<&mut DualSimplexSolver>,
    lp_iters: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    let (lp, cfg) = (input.lp, input.cfg);
    if lp.num_cols == 0
        || lp.num_rows == 0
        || input.cur_lb.len() != lp.num_cols
        || input.cur_ub.len() != lp.num_cols
        || cfg.budget.is_time_exceeded()
    {
        return None;
    }

    let (is_int, has_continuous) = is_int_mask(input.reduced);
    let max_abs_obj = lp.obj.iter().fold(1.0_f64, |acc, &c| acc.max(c.abs()));

    let mut state = FjState::new(lp, input.cur_lb, input.cur_ub, max_abs_obj, cfg.seed);
    let mut best_inc: Option<obj_improve::BestFjInc> = None;
    let mut best_min_obj = cfg.best_min_obj;
    let mut work_ops = 0u64;
    let mut global_near = (None, usize::MAX);

    for restart in 0..4usize {
        if work_ops >= cfg.max_work_ops || cfg.budget.is_time_exceeded() || best_inc.is_some() {
            break;
        }
        let rem_ops = cfg.max_work_ops.saturating_sub(work_ops);
        let share = rem_ops / (4 - restart) as u64;
        let restart_budget = match restart {
            0 => work_ops.saturating_add((rem_ops / 2).max(share)),
            3 => cfg.max_work_ops,
            _ => work_ops.saturating_add(share),
        };
        let mut rctx = FjRestartCtx {
            input,
            is_int: &is_int,
            has_continuous,
            state: &mut state,
            global_near: &mut global_near,
            best_min_obj: &mut best_min_obj,
            work_ops: &mut work_ops,
        };
        best_inc = run_fj_restart(
            &mut rctx,
            (restart, 4, restart_budget),
            lp_solver.as_deref_mut(),
            lp_iters,
        );
    }

    if let Some(mut inc) = best_inc {
        if work_ops < cfg.max_work_ops && !cfg.budget.is_time_exceeded() {
            work_ops += state.assign.restore_x(lp, &inc.reduced_x);
            let mut obj_ctx = obj_improve::ObjImproveCtx {
                input,
                state: &mut state,
                is_int: &is_int,
                has_continuous,
                best: &mut inc,
                work_ops: &mut work_ops,
                max_obj_work_ops: cfg.max_work_ops,
            };
            obj_improve::run_obj_improvement_phase(&mut obj_ctx, lp_solver, lp_iters);
        }
        crate::work::add(work_ops.max(1));
        return inc.inc.map(|v| (v.orig_obj, v.orig_sol));
    }

    crate::work::add(work_ops.max(1));
    None
}

struct FjRestartCtx<'a, 'b> {
    input: &'a FeasJumpInput<'a>,
    is_int: &'a [bool],
    has_continuous: bool,
    state: &'b mut FjState<'a>,
    global_near: &'b mut (Option<Vec<f64>>, usize),
    best_min_obj: &'b mut Option<f64>,
    work_ops: &'b mut u64,
}

fn try_accept_fj_feasible(
    rctx: &mut FjRestartCtx<'_, '_>,
    restart_budget: u64,
) -> Option<obj_improve::BestFjInc> {
    let (lp, cfg) = (rctx.input.lp, rctx.input.cfg);
    obj_improve::greedy_objective_polish(
        rctx.state,
        lp,
        rctx.is_int,
        false,
        rctx.work_ops,
        restart_budget,
        cfg.budget,
    );
    *rctx.work_ops += (lp.row_vals.len() as u64 / 4).max(1);
    let view = rctx.input.view();
    if let Some(v) = view.verify_reduced(&rctx.state.assign.x, imp_limit(*rctx.best_min_obj, true))
    {
        let min_obj = v.min_obj;
        *rctx.best_min_obj = Some(min_obj);
        return Some(obj_improve::BestFjInc {
            inc: Some(v),
            min_obj,
            reduced_x: rctx.state.assign.x.clone(),
        });
    }
    let prev_min = (*rctx.best_min_obj)?;
    view.verify_reduced(&rctx.state.assign.x, None)
        .map(|_| obj_improve::BestFjInc {
            inc: None,
            min_obj: prev_min,
            reduced_x: rctx.state.assign.x.clone(),
        })
}

fn try_fj_bump_or_escape(
    rctx: &mut FjRestartCtx<'_, '_>,
    step: u64,
    last_moved: &mut [u64],
    obj_cutoff: Option<f64>,
    obj_step_w: &mut f64,
    consecutive_bumps: &mut u32,
) -> bool {
    let lp = rctx.input.lp;
    *rctx.work_ops += (rctx.state.assign.viol.items.len() as u64).max(1);
    rctx.state.bump_step_weights();
    if *obj_step_w > 0.0 && obj_cutoff.is_some_and(|cut| rctx.state.assign.cur_min_obj > cut) {
        *obj_step_w = (*obj_step_w + 0.25).min(16.0);
    }
    let updated_goal = (*obj_step_w > 0.0)
        .then_some(obj_cutoff)
        .flatten()
        .map(|cut| (cut, *obj_step_w));
    rctx.state
        .refresh_viol_row_vars(lp, rctx.is_int, updated_goal, rctx.work_ops);
    *consecutive_bumps = consecutive_bumps.saturating_add(1);
    if !rctx.state.cands.good.items.is_empty() || *consecutive_bumps < WEIGHT_BUMPS_BEFORE_ESCAPE {
        return true;
    }
    *consecutive_bumps = 0;
    let Some((j, new_val)) = rctx
        .state
        .select_escape_move(lp, rctx.is_int, step, last_moved, rctx.work_ops)
        .or_else(|| {
            rctx.state
                .select_fallback_kick(lp, rctx.is_int, rctx.work_ops)
        })
    else {
        return false;
    };
    rctx.state.meta.dirty.reset();
    rctx.state.apply_jump(lp, j, new_val, rctx.work_ops);
    last_moved[j] = step;
    rctx.state
        .refresh_dirty_neighbors(lp, rctx.is_int, j, updated_goal, rctx.work_ops);
    true
}

fn run_fj_restart(
    rctx: &mut FjRestartCtx<'_, '_>,
    sched: (usize, usize, u64),
    lp_solver: Option<&mut DualSimplexSolver>,
    lp_iters: &mut u64,
) -> Option<obj_improve::BestFjInc> {
    let (restart, num_restarts, restart_budget) = sched;
    let (lp, cfg) = (rctx.input.lp, rctx.input.cfg);
    let repair_viol_cap = (lp.num_rows / 4).max(128);
    rctx.state.reset_start(
        lp,
        rctx.is_int,
        rctx.input.lp_seed,
        restart,
        rctx.global_near.0.as_deref(),
    );
    let mut step = 0u64;
    let mut last_moved = vec![0u64; lp.num_cols];
    let (mut best_near_x, mut best_near_viols) = (None, usize::MAX);
    let (mut stall_steps, mut consecutive_bumps) = (0u32, 0u32);
    let obj_cutoff = rctx.best_min_obj.map(|b| b - 1e-4 * (1.0 + b.abs()));
    let mut obj_step_w = if obj_cutoff.is_some() { 0.5_f64 } else { 0.0 };

    rctx.state.init_good_vars(
        lp,
        rctx.is_int,
        obj_cutoff.map(|c| (c, obj_step_w)),
        rctx.work_ops,
        restart_budget,
    );

    while *rctx.work_ops < restart_budget {
        if step.is_multiple_of(16) && cfg.budget.is_time_exceeded() {
            break;
        }
        step += 1;
        let cur_viols = rctx.state.assign.viol.items.len();
        if cur_viols < best_near_viols {
            (best_near_viols, stall_steps) = (cur_viols, 0);
            if cur_viols <= repair_viol_cap {
                best_near_x = Some(rctx.state.assign.x.clone());
            }
            if cur_viols < rctx.global_near.1 {
                *rctx.global_near = (Some(rctx.state.assign.x.clone()), cur_viols);
            }
        } else {
            stall_steps = stall_steps.saturating_add(1);
            if stall_steps >= STALL_STEPS_BEFORE_RESTART && restart + 1 < num_restarts {
                break;
            }
        }

        if rctx.state.assign.viol.items.is_empty() {
            if let Some(inc) = try_accept_fj_feasible(rctx, restart_budget) {
                return Some(inc);
            }
            break;
        }

        let goal = (obj_step_w > 0.0)
            .then_some(obj_cutoff)
            .flatten()
            .map(|c| (c, obj_step_w));
        if let Some((j, new_val)) =
            rctx.state
                .pick_best_good_var(lp, rctx.is_int, step, &last_moved, goal, rctx.work_ops)
        {
            rctx.state.meta.dirty.reset();
            rctx.state.apply_jump(lp, j, new_val, rctx.work_ops);
            last_moved[j] = step;
            consecutive_bumps = 0;
            rctx.state
                .refresh_dirty_neighbors(lp, rctx.is_int, j, goal, rctx.work_ops);
            continue;
        }
        if !try_fj_bump_or_escape(
            rctx,
            step,
            &mut last_moved,
            obj_cutoff,
            &mut obj_step_w,
            &mut consecutive_bumps,
        ) {
            break;
        }
    }

    if !rctx.has_continuous || lp.num_rows > 25_000 || cfg.budget.is_time_exceeded() {
        return None;
    }
    let (solver, px) = (lp_solver?, best_near_x.as_deref()?);
    let seed = cfg.seed.wrapping_add(restart as u64 + 77);
    let (inc, rep_x) =
        try_lp_continuous_repair(rctx.input, solver, px, *rctx.best_min_obj, seed, lp_iters)?;
    let min_obj = inc.min_obj;
    *rctx.best_min_obj = Some(min_obj);
    Some(obj_improve::BestFjInc {
        inc: Some(inc),
        min_obj,
        reduced_x: rep_x,
    })
}

pub(super) struct FjCandidates {
    pub(super) good: SparseSet,
    pub(super) var_jump_val: Vec<f64>,
    pub(super) var_jump_score: Vec<f64>,
    pub(super) var_jump_obj: Vec<f64>,
    pub(super) list: StampList,
    pub(super) max_vars: usize,
}

impl FjCandidates {
    pub(super) fn reset_good(&mut self) {
        self.good.clear();
        self.var_jump_score.fill(0.0);
    }
}

pub(super) struct FjWeights {
    pub(super) row_w: Vec<f64>,
    pub(super) step_w: Vec<f64>,
    pub(super) row_scale: Vec<f64>,
    max_weight: f64,
    max_step_w: f64,
}

impl FjWeights {
    fn reset_row_weights(&mut self) {
        for (w, &s) in self.row_w.iter_mut().zip(self.row_scale.iter()) {
            *w = 1.0 / s;
        }
        self.max_weight = 1.0;
    }

    fn reset_all(&mut self) {
        self.reset_row_weights();
        self.step_w.fill(1.0);
        self.max_step_w = 1.0;
    }
}

pub(super) struct FjSearchMeta {
    down_locks: Vec<u32>,
    up_locks: Vec<u32>,
    pub(super) dirty: StampList,
    pub(super) obj_vars: Vec<usize>,
    bp_buf: Vec<(f64, f64)>,
    rng: u64,
    pub(super) max_abs_obj: f64,
}

pub(super) struct FjState<'a> {
    pub(super) assign: PrimalAssign<'a>,
    pub(super) weights: FjWeights,
    pub(super) cands: FjCandidates,
    pub(super) meta: FjSearchMeta,
}

impl<'a> FjState<'a> {
    fn new(
        lp: &LpProblem,
        col_lb: &'a [f64],
        col_ub: &'a [f64],
        max_abs_obj: f64,
        seed: u64,
    ) -> Self {
        let (n, m) = (lp.num_cols, lp.num_rows);
        let row_scale: Vec<f64> = (0..m)
            .map(|r| {
                lp.row_vals[lp.row_starts[r]..lp.row_starts[r + 1]]
                    .iter()
                    .fold(1.0_f64, |acc, &v| acc.max(v.abs()))
            })
            .collect();
        let row_w: Vec<f64> = row_scale.iter().map(|&s| 1.0 / s).collect();
        let mut obj_vars: Vec<usize> = (0..n)
            .filter(|&j| {
                lp.obj[j].abs() > COEFF_EPS && !is_fixed_bound(col_lb[j], col_ub[j], BOUND_TOL)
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
        let max_cand_vars = (n / 32).clamp(MAX_CAND_VARS_MIN, MAX_CAND_VARS_MAX);
        let (down_locks, up_locks) = compute_var_locks(lp);
        Self {
            assign: PrimalAssign::new(lp, col_lb, col_ub),
            weights: FjWeights {
                row_w,
                step_w: vec![1.0; m],
                row_scale,
                max_weight: 1.0,
                max_step_w: 1.0,
            },
            cands: FjCandidates {
                good: SparseSet::new(n),
                var_jump_val: vec![0.0; n],
                var_jump_score: vec![0.0; n],
                var_jump_obj: vec![0.0; n],
                list: StampList::new(n, max_cand_vars),
                max_vars: max_cand_vars,
            },
            meta: FjSearchMeta {
                down_locks,
                up_locks,
                dirty: StampList::new(m, 64),
                obj_vars,
                bp_buf: Vec::with_capacity(128),
                rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
                max_abs_obj,
            },
        }
    }

    pub(super) fn next_u64(&mut self) -> u64 {
        let mut z = self.meta.rng;
        z ^= z << 13;
        z ^= z >> 7;
        z ^= z << 17;
        self.meta.rng = z;
        z
    }

    pub(super) fn reset_weights(&mut self) {
        self.weights.reset_row_weights();
    }

    pub(super) fn bump_violated_weights(&mut self) {
        for &r in &self.assign.viol.items {
            self.weights.row_w[r] += 1.0 / self.weights.row_scale[r];
            self.weights.max_weight = self.weights.max_weight.max(self.weights.row_w[r]);
        }
        decay_weights_if_over(
            &mut self.weights.row_w,
            &mut self.weights.max_weight,
            MAX_WEIGHT_BEFORE_DECAY,
            1e-12,
        );
    }

    pub(super) fn bump_step_weights(&mut self) {
        for &r in &self.assign.viol.items {
            self.weights.step_w[r] += 1.0;
            self.weights.max_step_w = self.weights.max_step_w.max(self.weights.step_w[r]);
        }
        decay_weights_if_over(
            &mut self.weights.step_w,
            &mut self.weights.max_step_w,
            MAX_WEIGHT_BEFORE_DECAY,
            1e-6,
        );
    }

    fn reset_start(
        &mut self,
        lp: &LpProblem,
        is_int: &[bool],
        lp_seed: Option<&[f64]>,
        restart: usize,
        near_x: Option<&[f64]>,
    ) {
        self.weights.reset_all();
        self.cands.reset_good();
        for j in 0..lp.num_cols {
            let (lb, ub) = (self.assign.col_lb[j], self.assign.col_ub[j]);
            let raw = self.initial_var_value(lp, is_int[j], j, lp_seed, restart, near_x);
            let mut v = clamp_bounds(raw, lb, ub);
            if is_int[j] {
                v = clamp_bounds(v.round(), lb, ub);
            }
            self.assign.x[j] = v;
        }
        self.assign.recompute(lp);
    }

    fn initial_var_value(
        &mut self,
        lp: &LpProblem,
        var_is_int: bool,
        j: usize,
        lp_seed: Option<&[f64]>,
        restart: usize,
        near_x: Option<&[f64]>,
    ) -> f64 {
        let (lb, ub) = (self.assign.col_lb[j], self.assign.col_ub[j]);
        let neutral = clamp_bounds(0.0, lb, ub);
        let finite_box = lb.is_finite() && ub.is_finite();
        match restart {
            0 => lp_seed.map_or_else(
                || {
                    if lp.obj[j] > COEFF_EPS && lb.is_finite() {
                        lb
                    } else if lp.obj[j] < -COEFF_EPS && ub.is_finite() {
                        ub
                    } else {
                        neutral
                    }
                },
                |s| s[j],
            ),
            1 if self.meta.up_locks[j] < self.meta.down_locks[j] && ub.is_finite() => ub,
            1 if self.meta.down_locks[j] < self.meta.up_locks[j] && lb.is_finite() => lb,
            1 if lb <= 0.0 && ub >= 0.0 => 0.0,
            1 | 2 if finite_box => f64::midpoint(lb, ub),
            1 | 2 => neutral,
            _ => {
                if let Some(nx) = near_x {
                    let base = nx[j];
                    if !self.assign.is_fixed(j) && self.next_u64().trailing_zeros() >= 3 {
                        if var_is_int && finite_box && ub - lb <= 1.0 + BOUND_TOL {
                            if base < 0.5 { ub } else { lb }
                        } else if finite_box {
                            let frac = ((self.next_u64() & 255) as f64) / 255.0;
                            lb + frac * (ub - lb)
                        } else {
                            base
                        }
                    } else {
                        base
                    }
                } else if finite_box {
                    if (self.next_u64() & 1) == 0 { lb } else { ub }
                } else {
                    neutral
                }
            }
        }
    }

    fn eval_col_cost(
        &self,
        lp: &LpProblem,
        j: usize,
        v: f64,
        obj_cut: Option<f64>,
        obj_w: f64,
    ) -> f64 {
        let delta = v - self.assign.x[j];
        let mut cost = obj_cut.map_or(0.0, |cut| {
            obj_w * (self.assign.cur_min_obj + lp.obj[j] * delta - cut).max(0.0)
        });
        for pos in lp.col_starts[j]..lp.col_starts[j + 1] {
            let r = lp.col_rows[pos];
            let new_a = self.assign.act[r] + lp.col_vals[pos] * delta;
            cost += self.weights.row_w[r] * row_violation(new_a, lp.row_lhs[r], lp.row_rhs[r]);
        }
        cost
    }

    fn collect_convex_breakpoints(
        &mut self,
        lp: &LpProblem,
        j: usize,
        obj_cut: Option<f64>,
        obj_w: f64,
    ) -> f64 {
        self.meta.bp_buf.clear();
        let (cur_x, c_j) = (self.assign.x[j], lp.obj[j]);
        let mut init_slope = 0.0_f64;
        if let Some(cut) = obj_cut
            && c_j.abs() > COEFF_EPS
        {
            let bp = (cut - (self.assign.cur_min_obj - c_j * cur_x)) / c_j;
            if bp.is_finite() {
                let w_c = obj_w * c_j.abs();
                if c_j < 0.0 {
                    init_slope -= w_c;
                }
                self.meta.bp_buf.push((bp, w_c));
            }
        }
        for pos in lp.col_starts[j]..lp.col_starts[j + 1] {
            let (r, a) = (lp.col_rows[pos], lp.col_vals[pos]);
            let abs_a = a.abs();
            if abs_a <= COEFF_EPS {
                continue;
            }
            let w_a = self.weights.row_w[r] * abs_a;
            let base = self.assign.act[r] - a * cur_x;
            let (lo_b, hi_b) = if a > 0.0 {
                (lp.row_lhs[r], lp.row_rhs[r])
            } else {
                (lp.row_rhs[r], lp.row_lhs[r])
            };
            if lo_b.is_finite() {
                let bp = (lo_b - base) / a;
                if bp.is_finite() {
                    init_slope -= w_a;
                    self.meta.bp_buf.push((bp, w_a));
                }
            }
            if hi_b.is_finite() {
                let bp = (hi_b - base) / a;
                if bp.is_finite() {
                    self.meta.bp_buf.push((bp, w_a));
                }
            }
        }
        init_slope
    }

    /// Computes the exact optimal single-variable jump `v*` minimizing weighted constraint
    /// violation plus `obj_w * max(0, c^T x - cut)`.
    pub(super) fn best_jump_for_var(
        &mut self,
        lp: &LpProblem,
        j: usize,
        var_is_int: bool,
        obj_cut: Option<f64>,
        obj_w: f64,
        work_ops: &mut u64,
    ) -> (f64, f64, f64) {
        let (lb, ub, cur_x, c_j) = (
            self.assign.col_lb[j],
            self.assign.col_ub[j],
            self.assign.x[j],
            lp.obj[j],
        );
        let col_len = lp.col_starts[j + 1] - lp.col_starts[j];
        *work_ops += (col_len as u64).max(1);

        if is_binary_domain(var_is_int, lb, ub) {
            let cand_v = if cur_x < 0.5 { 1.0 } else { 0.0 };
            let old_cost = self.eval_col_cost(lp, j, cur_x, obj_cut, obj_w);
            let new_cost = self.eval_col_cost(lp, j, cand_v, obj_cut, obj_w);
            return (cand_v, old_cost - new_cost, -c_j * (cand_v - cur_x));
        }

        let mut slope = self.collect_convex_breakpoints(lp, j, obj_cut, obj_w);
        if self.meta.bp_buf.is_empty() {
            return (cur_x, 0.0, 0.0);
        }
        self.meta.bp_buf.sort_by(|a, b| a.0.total_cmp(&b.0));

        let raw_opt = if slope >= 0.0 {
            if lb.is_finite() {
                lb
            } else {
                self.meta.bp_buf[0].0
            }
        } else {
            let mut found = if ub.is_finite() {
                ub
            } else {
                self.meta.bp_buf[self.meta.bp_buf.len() - 1].0
            };
            for &(bp, delta_s) in &self.meta.bp_buf {
                slope += delta_s;
                if slope >= 0.0 {
                    found = bp;
                    break;
                }
            }
            found
        };
        let raw_opt = clamp_bounds(raw_opt, lb, ub);
        if !raw_opt.is_finite() {
            return (cur_x, 0.0, 0.0);
        }

        let old_cost = self.eval_col_cost(lp, j, cur_x, obj_cut, obj_w);
        let (best_v, best_cost) = if var_is_int {
            let (vf, vc) = (
                clamp_bounds(raw_opt.floor(), lb, ub),
                clamp_bounds(raw_opt.ceil(), lb, ub),
            );
            let cf = self.eval_col_cost(lp, j, vf, obj_cut, obj_w);
            if (vc - vf).abs() > 0.5 {
                let cc = self.eval_col_cost(lp, j, vc, obj_cut, obj_w);
                if cc < cf { (vc, cc) } else { (vf, cf) }
            } else {
                (vf, cf)
            }
        } else {
            (raw_opt, self.eval_col_cost(lp, j, raw_opt, obj_cut, obj_w))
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
        *work_ops += self
            .assign
            .apply_delta(lp, j, new_val, Some(&mut self.meta.dirty));
    }
}

pub(super) fn try_lp_continuous_repair(
    input: &FeasJumpInput<'_>,
    lp_solver: &mut DualSimplexSolver,
    candidate_x: &[f64],
    best_min_obj: Option<f64>,
    seed: u64,
    lp_iters: &mut u64,
) -> Option<(VerifiedInc, Vec<f64>)> {
    let cfg = LpRepairCfg {
        budget: input.cfg.budget,
        seed,
        max_iters_cap: 10_000,
        dual_obj_cutoff: None,
        min_obj_limit: imp_limit(best_min_obj, true),
    };
    input
        .view()
        .solve_lp_repair(
            lp_solver,
            (input.cur_lb, input.cur_ub),
            Some(candidate_x),
            None,
            cfg,
            lp_iters,
        )
        .map(|sol| (sol.inc, sol.primal))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::problem::{ConstraintRow, ObjSense, RowSense, VarType, Variable};
    use crate::search::heuristics::verify_original_solution;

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
        let input = FeasJumpInput::root(
            &prob,
            &prob,
            &map,
            &lp,
            None,
            FeasJumpConfig {
                max_work_ops: 200_000,
                budget: Budget::unbounded(),
                seed: 42,
                best_min_obj: None,
            },
        );
        let res = try_feasibility_jump_with_bounds(&input, None, &mut lp_iters);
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
        let mut st = FjState::new(&lp, &lp.col_lb, &lp.col_ub, 1.0, 7);
        let is_int = vec![true, true];
        st.reset_start(&lp, &is_int, Some(&[0.0, 0.0]), 0, None);
        let assert_invariants = |s: &FjState<'_>| {
            for (idx, &r) in s.assign.viol.items.iter().enumerate() {
                assert_eq!(s.assign.viol.pos[r], idx);
            }
            for r in 0..lp.num_rows {
                if s.assign.viol.pos[r] == usize::MAX {
                    assert!(!s.assign.viol.items.contains(&r));
                } else {
                    assert_eq!(s.assign.viol.items[s.assign.viol.pos[r]], r);
                }
            }
        };
        assert_eq!(st.assign.viol.items.len(), 3);
        assert_eq!(st.assign.best_viol_rows, 3);
        assert_invariants(&st);

        let mut ops = 0u64;
        st.apply_jump(&lp, 0, 1.0, &mut ops); // satisfies r0 (head) and r2 (tail), leaving r1
        assert_eq!(st.assign.viol.items, vec![1]);
        assert_eq!(st.assign.best_viol_rows, 1);
        assert_invariants(&st);

        st.apply_jump(&lp, 1, 1.0, &mut ops); // satisfies r1
        assert_eq!(st.assign.viol.items, Vec::<usize>::new());
        assert_eq!(st.assign.best_viol_rows, 0);
        assert_invariants(&st);

        st.apply_jump(&lp, 0, 0.0, &mut ops); // re-violates r0
        assert_eq!(st.assign.viol.items, vec![0]);
        assert_eq!(st.assign.best_viol_rows, 0);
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
            let input = FeasJumpInput::root(
                &prob,
                &prob,
                &map,
                &lp,
                Some(&zero_seed),
                FeasJumpConfig {
                    max_work_ops: 200_000,
                    budget: Budget::unbounded(),
                    seed: 42,
                    best_min_obj: None,
                },
            );
            try_feasibility_jump_with_bounds(&input, None, &mut lp_iters)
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

    fn make_big_m_fj_mip() -> MipProblem {
        let vars = vec![
            Variable {
                name: "y".into(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 10.0,
            },
            Variable {
                name: "x".into(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 100.0,
                obj: 0.0,
            },
            Variable {
                name: "z".into(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 1.0,
            },
        ];
        let rows = vec![
            ConstraintRow {
                name: "big_m".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 0.0,
                cols: vec![ColIdx(1), ColIdx(0)],
                vals: vec![1.0, -1e5],
            },
            ConstraintRow {
                name: "demand_x".into(),
                sense: RowSense::Ge,
                lhs: 10.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(1)],
                vals: vec![1.0],
            },
            ConstraintRow {
                name: "conflict".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(2)],
                vals: vec![1.0, 1.0],
            },
        ];
        MipProblem::new(
            "fj_big_m_scale_inv".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn scale_invariant_fj_ignores_big_m_row_scale_distortion() {
        let prob = make_big_m_fj_mip();
        let map = PresolveMap {
            orig_num_vars: 3,
            reduced_to_orig: vec![0, 1, 2],
            fixed_values: vec![None; 3],
            postsolve_ops: Vec::new(),
        };
        let lp = LpProblem::from_mip(&prob, None, None);

        let mut st = FjState::new(&lp, &lp.col_lb, &lp.col_ub, 10.0, 42);
        let is_int = vec![true, false, true];
        st.reset_start(&lp, &is_int, Some(&[0.0, 10.0, 0.0]), 0, None);
        let (sc_big_m, _) = st.eval_scale_free_jump_score(&lp, 0, 1.0, None);
        assert!(
            (sc_big_m - 1.0).abs() <= 1e-9,
            "scale-invariant score must weight big-M row at full 1.0, got {sc_big_m}"
        );

        let run_once = || {
            let mut iters = 0u64;
            let seed_x = [0.0, 10.0, 1.0];
            let input = FeasJumpInput::root(
                &prob,
                &prob,
                &map,
                &lp,
                Some(&seed_x),
                FeasJumpConfig {
                    max_work_ops: 50_000,
                    budget: Budget::unbounded(),
                    seed: 42,
                    best_min_obj: None,
                },
            );
            try_feasibility_jump_with_bounds(&input, None, &mut iters)
        };
        let (res_a, res_b) = (run_once(), run_once());
        assert_eq!(res_a, res_b);
        assert!(res_a.is_some());
        if let Some((obj, sol)) = res_a {
            assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
            assert!((sol[0] - 1.0).abs() <= 1e-6);
            assert!(sol[1] >= 10.0 - 1e-6);
        }
    }

    #[test]
    fn fallback_kick_finds_movable_var_on_wide_bound_locked_row() {
        let n = 300usize;
        let vars: Vec<Variable> = (0..n)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: if j + 1 == n { 1.0 } else { 0.0 },
                obj: 1.0,
            })
            .collect();
        let rows = vec![ConstraintRow {
            name: "wide".to_string(),
            sense: RowSense::Ge,
            lhs: 1.0,
            rhs: f64::INFINITY,
            cols: (0..n).map(|j| ColIdx(j as u32)).collect(),
            vals: vec![1.0; n],
        }];
        let prob = MipProblem::new(
            "fj_wide_fallback".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let mut st = FjState::new(&lp, &lp.col_lb, &lp.col_ub, 1.0, 9);
        let is_int = vec![true; n];
        st.reset_start(&lp, &is_int, Some(&vec![0.0; n]), 0, None);
        let mut ops = 0u64;
        let kick = st.select_fallback_kick(&lp, &is_int, &mut ops);
        assert_eq!(kick, Some((n - 1, 1.0)));
    }
}
