//! Bounded objective-guided improvement phase for Feasibility Jump.
//!
//! Once Feasibility Jump locates a verified feasible incumbent, this module adds
//! a properly scaled soft objective-cutoff constraint `c^T x <= best_min_obj - delta`
//! into the Lagrangian weight system and executes bounded jump trajectories with
//! short anti-bounce tabu and adaptive cutoff tightening to find strictly better
//! verified incumbents.

use crate::budget::Budget;
use crate::lp::{DualSimplexSolver, LpProblem};
use crate::search::feas_jump::{
    BOUND_TOL, FeasJumpInput, FjState, MAX_WEIGHT_BEFORE_DECAY, clamp_to_bounds, row_violation,
    try_lp_continuous_repair, verify_and_eval,
};

const MAX_OBJ_IMPROVEMENTS: u32 = 4_096;
const MAX_OBJ_STEPS: u64 = 12_000;
const STALL_RESET_STEPS: u32 = 64;
const MAX_STALL_RESETS: u32 = 6;
const OBJ_SAMPLE_SIZE: usize = 40;
const OBJ_MIX_SAMPLE: usize = 12;
const DIRTY_POLISH_ROW_CAP: usize = 4_096;
const DIRTY_POLISH_VAR_CAP: usize = 8_192;

/// Best verified incumbent tracked across Feasibility Jump phases.
pub(super) struct BestFjInc {
    pub(super) orig_obj: Option<f64>,
    pub(super) min_obj: f64,
    pub(super) orig_sol: Option<Vec<f64>>,
    pub(super) reduced_x: Vec<f64>,
}

impl BestFjInc {
    fn set(&mut self, orig_obj: f64, min_obj: f64, orig_sol: Vec<f64>, reduced_x: Vec<f64>) {
        (self.orig_obj, self.min_obj, self.orig_sol, self.reduced_x) =
            (Some(orig_obj), min_obj, Some(orig_sol), reduced_x);
    }
}

/// Mutable state bundled for the objective-improvement jump phase.
pub(super) struct ObjImproveCtx<'a, 'b> {
    pub(super) input: &'a FeasJumpInput<'a>,
    pub(super) state: &'a mut FjState<'b>,
    pub(super) is_int: &'a [bool],
    pub(super) has_continuous: bool,
    pub(super) best: &'a mut BestFjInc,
    pub(super) work_ops: &'a mut u64,
    pub(super) max_obj_work_ops: u64,
}

#[inline]
fn compute_obj_delta(best_min_obj: f64, step_frac: f64) -> f64 {
    let scale = 1.0 + best_min_obj.abs();
    (step_frac * scale).max(1e-3 * scale)
}

#[inline]
fn init_obj_weights(delta: f64, max_abs_obj: f64) -> (f64, f64) {
    // Keep initial soft objective weight moderate relative to unit constraint weights
    // so repairing a violated coupling row (e.g. opening a facility binary) isn't blocked.
    let eff_scale = delta.max(1.0).max(max_abs_obj * 0.02);
    let base_step = (0.5 / eff_scale).clamp(1e-8, 50.0);
    (base_step, base_step)
}

#[inline]
fn can_improve_var(lp: &LpProblem, state: &FjState<'_>, j: usize) -> bool {
    let c = lp.obj[j];
    let x = state.assign.x[j];
    (c > 1e-12 && (!state.assign.col_lb[j].is_finite() || x > state.assign.col_lb[j] + BOUND_TOL))
        || (c < -1e-12
            && (!state.assign.col_ub[j].is_finite() || x < state.assign.col_ub[j] - BOUND_TOL))
}

#[inline]
fn improving_step_target(lp: &LpProblem, state: &FjState<'_>, j: usize, is_int: bool) -> f64 {
    let (c, cur_x, lb, ub) = (
        lp.obj[j],
        state.assign.x[j],
        state.assign.col_lb[j],
        state.assign.col_ub[j],
    );
    let (dir, lim) = if c > 0.0 { (-1.0, lb) } else { (1.0, ub) };
    if is_int {
        clamp_to_bounds(cur_x + dir, lb, ub)
    } else if lim.is_finite() {
        lim
    } else {
        cur_x + dir
    }
}

/// Samples up to `limit` improving objective variables into `state.cands.vars`,
/// mixing top-|c_j| prefix variables with randomized coverage across all `obj_vars`.
fn sample_improving_obj_vars(
    lp: &LpProblem,
    state: &mut FjState<'_>,
    limit: usize,
    clear_existing: bool,
) {
    if clear_existing {
        state.reset_cand_marks();
        state.cands.vars.clear();
    }
    let m = state.meta.obj_vars.len();
    if m == 0 {
        return;
    }
    let stamp = state.cands.stamp;
    let mut added = 0usize;
    let top_quota = (limit / 2).min(m);
    for idx in 0..m.min(512) {
        let j = state.meta.obj_vars[idx];
        if state.cands.mark[j] == stamp || state.is_fixed(j) || !can_improve_var(lp, state, j) {
            continue;
        }
        state.cands.mark[j] = stamp;
        state.cands.vars.push(j);
        added += 1;
        if added >= top_quota {
            break;
        }
    }
    let probes = m.min(limit.saturating_mul(4));
    let start = (state.next_u64() as usize) % m;
    for k in 0..probes {
        if added >= limit {
            break;
        }
        let j = state.meta.obj_vars[(start + k) % m];
        if state.cands.mark[j] == stamp || state.is_fixed(j) || !can_improve_var(lp, state, j) {
            continue;
        }
        state.cands.mark[j] = stamp;
        state.cands.vars.push(j);
        added += 1;
    }
}

/// Single-variable feasibility-preserving greedy objective move for column `j`.
pub(super) fn greedy_polish_col(
    state: &mut FjState<'_>,
    lp: &LpProblem,
    j: usize,
    is_int: bool,
    work_ops: &mut u64,
) -> bool {
    let c = lp.obj[j];
    if c.abs() <= 1e-12 {
        return false;
    }
    let cur_x = state.assign.x[j];
    let (lb, ub) = (state.assign.col_lb[j], state.assign.col_ub[j]);
    let (start, end) = (lp.col_starts[j], lp.col_starts[j + 1]);
    *work_ops += (end - start) as u64;

    let want_dec = c > 0.0;
    let mut bound_v = if want_dec { lb } else { ub };
    for pos in start..end {
        let (r, a) = (lp.col_rows[pos], lp.col_vals[pos]);
        let base = state.assign.act[r] - a * cur_x;
        let row_b = if (a > 1e-12) == want_dec {
            lp.row_lhs[r]
        } else {
            lp.row_rhs[r]
        };
        if a.abs() > 1e-12 && row_b.is_finite() {
            let cand = (row_b - base) / a;
            bound_v = if want_dec {
                bound_v.max(cand)
            } else {
                bound_v.min(cand)
            };
        }
    }
    if is_int && bound_v.is_finite() {
        bound_v = if want_dec {
            (bound_v - 1e-9).ceil()
        } else {
            (bound_v + 1e-9).floor()
        };
    }
    let moves = bound_v.is_finite()
        && if want_dec {
            bound_v >= lb - BOUND_TOL && bound_v < cur_x - 1e-9
        } else {
            bound_v <= ub + BOUND_TOL && bound_v > cur_x + 1e-9
        };
    if moves {
        state.apply_jump(lp, j, clamp_to_bounds(bound_v, lb, ub), work_ops);
        return true;
    }
    false
}

/// Deterministic pass over nonzero-objective variables moving each in the improving
/// direction as far as all touching rows allow while keeping feasibility intact.
pub(super) fn greedy_objective_polish(
    state: &mut FjState<'_>,
    lp: &LpProblem,
    is_int: &[bool],
    work_ops: &mut u64,
    work_budget: u64,
    budget: Budget,
) {
    let obj_len = state.meta.obj_vars.len();
    let max_passes = if obj_len <= 20_000 { 2 } else { 1 };
    for _pass in 0..max_passes {
        let mut moved = false;
        for idx in 0..obj_len {
            if *work_ops >= work_budget || (idx.is_multiple_of(256) && budget.is_time_exceeded()) {
                return;
            }
            let j = state.meta.obj_vars[idx];
            if greedy_polish_col(state, lp, j, is_int[j], work_ops) {
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }
}

/// Incrementally polishes nonzero-objective variables appearing in rows touched since the
/// last feasible point—harvesting all newly unlocked flow/coupled variables in O(touched nnz).
fn dirty_row_greedy_polish(ctx: &mut ObjImproveCtx<'_, '_>) {
    let (lp, cfg) = (ctx.input.lp, ctx.input.cfg);
    if ctx.state.meta.obj_vars.len() <= 1_024 {
        greedy_objective_polish(
            ctx.state,
            lp,
            ctx.is_int,
            ctx.work_ops,
            ctx.max_obj_work_ops,
            cfg.budget,
        );
        ctx.state.clear_dirty_rows();
        return;
    }
    for _round in 0..2 {
        if ctx.state.meta.dirty_rows.is_empty()
            || *ctx.work_ops >= ctx.max_obj_work_ops
            || cfg.budget.is_time_exceeded()
        {
            break;
        }
        let rows_snap = std::mem::take(&mut ctx.state.meta.dirty_rows);
        ctx.state.clear_dirty_rows();
        ctx.state.reset_cand_marks();
        ctx.state.cands.vars.clear();
        let stamp = ctx.state.cands.stamp;
        for &r in rows_snap.iter().take(DIRTY_POLISH_ROW_CAP) {
            let (s, e) = (lp.row_starts[r], lp.row_starts[r + 1]);
            for &c in &lp.row_cols[s..e.min(s + 256)] {
                if ctx.state.cands.mark[c] != stamp
                    && lp.obj[c].abs() > 1e-12
                    && !ctx.state.is_fixed(c)
                {
                    ctx.state.cands.mark[c] = stamp;
                    ctx.state.cands.vars.push(c);
                    if ctx.state.cands.vars.len() >= DIRTY_POLISH_VAR_CAP {
                        break;
                    }
                }
            }
            if ctx.state.cands.vars.len() >= DIRTY_POLISH_VAR_CAP {
                break;
            }
        }
        let mut moved = false;
        let cnt = ctx.state.cands.vars.len();
        for idx in 0..cnt {
            if *ctx.work_ops >= ctx.max_obj_work_ops
                || (idx.is_multiple_of(128) && cfg.budget.is_time_exceeded())
            {
                return;
            }
            let j = ctx.state.cands.vars[idx];
            if greedy_polish_col(ctx.state, lp, j, ctx.is_int[j], ctx.work_ops) {
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }
    ctx.state.clear_dirty_rows();
}

/// Picks the least-disruptive objective-improving move when currently feasible
/// (`viol_rows.is_empty()`) so the soft cutoff search escapes the incumbent cleanly.
fn select_least_disruptive_obj_kick(
    ctx: &mut ObjImproveCtx<'_, '_>,
    step: u64,
    last_moved: &[u64],
) -> Option<(usize, f64)> {
    let lp = ctx.input.lp;
    sample_improving_obj_vars(lp, ctx.state, OBJ_SAMPLE_SIZE, true);
    let mut best: Option<(u8, f64, usize, f64)> = None;
    for idx in 0..ctx.state.cands.vars.len() {
        let j = ctx.state.cands.vars[idx];
        let target = improving_step_target(lp, ctx.state, j, ctx.is_int[j]);
        let delta = target - ctx.state.assign.x[j];
        if delta.abs() <= 1e-12 {
            continue;
        }
        let obj_gain = (-lp.obj[j] * delta) / ctx.state.meta.max_abs_obj;
        if obj_gain <= 1e-12 {
            continue;
        }
        let (start, end) = (lp.col_starts[j], lp.col_starts[j + 1]);
        *ctx.work_ops += (end - start) as u64;
        let mut viol_cost = 0.0_f64;
        for pos in start..end {
            let r = lp.col_rows[pos];
            let new_a = ctx.state.assign.act[r] + lp.col_vals[pos] * delta;
            viol_cost +=
                ctx.state.weights.row_w[r] * row_violation(new_a, lp.row_lhs[r], lp.row_rhs[r]);
        }
        let ratio = obj_gain / (1.0 + viol_cost);
        let tabu = u8::from(step.saturating_sub(last_moved[j]) <= 3);
        let better = best.is_none_or(|(bt, br, bj, _)| {
            tabu < bt
                || (tabu == bt && (ratio > br + 1e-12 || ((ratio - br).abs() <= 1e-12 && j < bj)))
        });
        if better {
            best = Some((tabu, ratio, j, target));
        }
    }
    best.map(|(_, _, j, target)| (j, target))
}

struct ObjPhaseParams {
    step_frac: f64,
    delta: f64,
    obj_cutoff: f64,
    obj_weight: f64,
    obj_weight_step: f64,
}

impl ObjPhaseParams {
    fn new(best_min_obj: f64, step_frac: f64, max_abs_obj: f64) -> Self {
        let delta = compute_obj_delta(best_min_obj, step_frac);
        let (obj_weight, obj_weight_step) = init_obj_weights(delta, max_abs_obj);
        Self {
            step_frac,
            delta,
            obj_cutoff: best_min_obj - delta,
            obj_weight,
            obj_weight_step,
        }
    }

    fn bump_weight(&mut self, mult: f64) {
        let max_w = (MAX_WEIGHT_BEFORE_DECAY / self.delta.max(1.0)).max(1.0);
        self.obj_weight = (self.obj_weight + self.obj_weight_step * mult).min(max_w);
    }
}

/// Evaluates `state.cands.vars` under the soft objective-cutoff row, respecting short anti-bounce tabu.
fn pick_best_obj_phase_move(
    ctx: &mut ObjImproveCtx<'_, '_>,
    p: &ObjPhaseParams,
    step: u64,
    last_moved: &[u64],
) -> Option<(usize, f64)> {
    let lp = ctx.input.lp;
    let best_min_obj = ctx.best.min_obj;
    let mut best_move: Option<(usize, f64, f64, f64)> = None;
    for idx in 0..ctx.state.cands.vars.len() {
        let j = ctx.state.cands.vars[idx];
        if ctx.state.is_fixed(j) {
            continue;
        }
        let (cand_val, score, obj_imp) = ctx.state.best_jump_for_var(
            lp,
            j,
            ctx.is_int[j],
            Some(p.obj_cutoff),
            p.obj_weight,
            ctx.work_ops,
        );
        if score <= 1e-9 || (cand_val - ctx.state.assign.x[j]).abs() <= 1e-12 {
            continue;
        }
        let is_recent_tabu = step.saturating_sub(last_moved[j]) <= 2;
        let new_obj = ctx.state.assign.cur_min_obj - obj_imp;
        if is_recent_tabu && new_obj >= best_min_obj - 1e-7 * (1.0 + best_min_obj.abs()) {
            continue;
        }
        let better = best_move.is_none_or(|(bj, _, bs, bo)| {
            score > bs * (1.0 + 1e-9)
                || ((score - bs).abs() <= 1e-9 * bs.max(1.0)
                    && (obj_imp > bo + 1e-9 || ((obj_imp - bo).abs() <= 1e-9 && j < bj)))
        });
        if better {
            best_move = Some((j, cand_val, score, obj_imp));
        }
    }
    best_move.map(|(j, val, _, _)| (j, val))
}

enum FeasStepOutcome {
    Improved,
    Stepped,
    Stop,
}

struct PendingBest {
    min_obj: f64,
    x: Vec<f64>,
    dirty: bool,
    unverified: u32,
}

fn handle_feasible_obj_step(
    ctx: &mut ObjImproveCtx<'_, '_>,
    p: &mut ObjPhaseParams,
    pending: &mut PendingBest,
    step: u64,
    last_moved: &mut [u64],
) -> FeasStepOutcome {
    let (inp, lp, cfg) = (ctx.input, ctx.input.lp, ctx.input.cfg);
    dirty_row_greedy_polish(ctx);
    let tol = 1e-7 * (1.0 + pending.min_obj.abs());
    if ctx.state.assign.cur_min_obj < pending.min_obj - tol {
        pending.unverified += 1;
        let stride = if inp.orig_problem.num_nnz() <= 200_000 {
            1
        } else {
            32
        };
        if pending.unverified >= stride {
            *ctx.work_ops += (lp.row_vals.len() as u64 / 16).clamp(1, 50_000);
            if let Some((o, m, s)) = verify_and_eval(
                inp.orig_problem,
                inp.reduced,
                inp.map,
                &ctx.state.assign.x,
                Some(ctx.best.min_obj),
            ) {
                ctx.best.set(o, m, s, ctx.state.assign.x.clone());
                pending.min_obj = m;
                pending.x.copy_from_slice(&ctx.state.assign.x);
                (pending.dirty, pending.unverified) = (false, 0);
            } else {
                pending.unverified = 0;
                ctx.state.restore_x(lp, &pending.x, ctx.work_ops);
            }
        } else {
            pending.min_obj = ctx.state.assign.cur_min_obj;
            pending.x.copy_from_slice(&ctx.state.assign.x);
            pending.dirty = true;
            *ctx.work_ops += (lp.num_cols as u64 / 32).max(1);
        }
        ctx.state.reset_weights();
        *p = ObjPhaseParams::new(
            pending.min_obj,
            (p.step_frac * 1.5).min(0.50),
            ctx.state.meta.max_abs_obj,
        );
        return FeasStepOutcome::Improved;
    }
    if cfg.budget.is_time_exceeded() {
        return FeasStepOutcome::Stop;
    }
    sample_improving_obj_vars(lp, ctx.state, OBJ_SAMPLE_SIZE, true);
    if let Some((j, v)) = pick_best_obj_phase_move(ctx, p, step, last_moved) {
        ctx.state.apply_jump(lp, j, v, ctx.work_ops);
        last_moved[j] = step;
        return FeasStepOutcome::Stepped;
    }
    p.bump_weight(2.0);
    if let Some((j, v)) = select_least_disruptive_obj_kick(ctx, step, last_moved) {
        ctx.state.apply_jump(lp, j, v, ctx.work_ops);
        last_moved[j] = step;
        return FeasStepOutcome::Stepped;
    }
    FeasStepOutcome::Stop
}

fn record_near_improved(
    ctx: &ObjImproveCtx<'_, '_>,
    ref_min_obj: f64,
    best_near: &mut Option<(usize, f64, Vec<f64>)>,
) {
    let a = &ctx.state.assign;
    if ctx.has_continuous
        && a.viol_rows.len() <= 32
        && a.cur_min_obj < ref_min_obj - 1e-5 * (1.0 + ref_min_obj.abs())
        && best_near.as_ref().is_none_or(|(bv, bo, _)| {
            a.viol_rows.len() < *bv || (a.viol_rows.len() == *bv && a.cur_min_obj < *bo)
        })
    {
        *best_near = Some((a.viol_rows.len(), a.cur_min_obj, a.x.clone()));
    }
}

/// Runs the bounded objective-improvement jump phase starting from a verified incumbent.
/// Defers full original-space postsolve verification to exit to avoid `O(orig_nnz)` per step.
pub(super) fn run_obj_improvement_phase(
    ctx: &mut ObjImproveCtx<'_, '_>,
    lp_solver: Option<&mut DualSimplexSolver>,
    lp_iters: &mut u64,
) {
    let (lp, cfg) = (ctx.input.lp, ctx.input.cfg);
    if ctx.state.meta.obj_vars.is_empty()
        || *ctx.work_ops >= ctx.max_obj_work_ops
        || cfg.budget.is_time_exceeded()
    {
        return;
    }

    ctx.state.reset_weights();
    ctx.state.clear_dirty_rows();
    let mut pending = PendingBest {
        min_obj: ctx.best.min_obj,
        x: ctx.best.reduced_x.clone(),
        dirty: false,
        unverified: 0,
    };
    let mut p = ObjPhaseParams::new(pending.min_obj, 0.10, ctx.state.meta.max_abs_obj);
    let mut last_moved = vec![0u64; lp.num_cols];
    let mut best_near_imp_x: Option<(usize, f64, Vec<f64>)> = None;
    let (mut step, mut stalled, mut resets, mut improvements) = (0u64, 0u32, 0u32, 0u32);

    while *ctx.work_ops < ctx.max_obj_work_ops
        && step < MAX_OBJ_STEPS
        && improvements < MAX_OBJ_IMPROVEMENTS
    {
        if step.is_multiple_of(16) && cfg.budget.is_time_exceeded() {
            break;
        }
        step += 1;

        if ctx.state.assign.viol_rows.is_empty() {
            match handle_feasible_obj_step(ctx, &mut p, &mut pending, step, &mut last_moved) {
                FeasStepOutcome::Improved => {
                    improvements += 1;
                    (stalled, resets) = (0, 0);
                    continue;
                }
                FeasStepOutcome::Stepped => continue,
                FeasStepOutcome::Stop => break,
            }
        }

        record_near_improved(ctx, pending.min_obj, &mut best_near_imp_x);
        stalled += 1;
        if stalled >= STALL_RESET_STEPS {
            resets += 1;
            if resets >= MAX_STALL_RESETS {
                break;
            }
            ctx.state.restore_x(lp, &pending.x, ctx.work_ops);
            ctx.state.reset_weights();
            ctx.state.clear_dirty_rows();
            p = ObjPhaseParams::new(
                pending.min_obj,
                (p.step_frac * 0.5).max(1e-3),
                ctx.state.meta.max_abs_obj,
            );
            last_moved.fill(0);
            stalled = 0;
            continue;
        }

        ctx.state.collect_candidates(lp, false, ctx.work_ops);
        if ctx.state.assign.cur_min_obj > p.obj_cutoff {
            sample_improving_obj_vars(lp, ctx.state, OBJ_MIX_SAMPLE, false);
        }
        if let Some((j, v)) = pick_best_obj_phase_move(ctx, &p, step, &last_moved) {
            ctx.state.apply_jump(lp, j, v, ctx.work_ops);
            last_moved[j] = step;
            continue;
        }

        *ctx.work_ops += (ctx.state.assign.viol_rows.len() as u64).max(1);
        ctx.state.bump_violated_weights();
        if ctx.state.assign.cur_min_obj > p.obj_cutoff {
            p.bump_weight(1.0);
        }
        if let Some((j, v)) =
            ctx.state
                .select_escape_move(lp, ctx.is_int, step, &last_moved, ctx.work_ops)
        {
            ctx.state.apply_jump(lp, j, v, ctx.work_ops);
            last_moved[j] = step;
        } else {
            stalled = STALL_RESET_STEPS;
        }
    }

    finalize_obj_improvement(ctx, pending, best_near_imp_x.as_ref(), lp_solver, lp_iters);
}

fn finalize_obj_improvement(
    ctx: &mut ObjImproveCtx<'_, '_>,
    pending: PendingBest,
    best_near: Option<&(usize, f64, Vec<f64>)>,
    lp_solver: Option<&mut DualSimplexSolver>,
    lp_iters: &mut u64,
) {
    let (inp, lp, cfg) = (ctx.input, ctx.input.lp, ctx.input.cfg);
    if pending.dirty
        && let Some((o, m, s)) = verify_and_eval(
            inp.orig_problem,
            inp.reduced,
            inp.map,
            &pending.x,
            Some(ctx.best.min_obj),
        )
    {
        ctx.best.set(o, m, s, pending.x);
    }
    if ctx.has_continuous
        && lp.num_rows <= 15_000
        && !cfg.budget.is_time_exceeded()
        && let Some(solver) = lp_solver
        && let Some(target_x) = best_near
            .map(|(_, _, x)| x.as_slice())
            .or_else(|| pending.dirty.then_some(ctx.best.reduced_x.as_slice()))
        && let Some((o, m, s, rx)) = try_lp_continuous_repair(
            inp,
            solver,
            target_x,
            ctx.is_int,
            Some(ctx.best.min_obj),
            cfg.seed.wrapping_add(199),
            lp_iters,
        )
    {
        ctx.best.set(o, m, s, rx);
    }
}
