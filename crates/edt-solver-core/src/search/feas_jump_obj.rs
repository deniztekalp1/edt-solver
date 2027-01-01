//! Bounded objective-guided improvement phase for Feasibility Jump.

use crate::budget::Budget;
use crate::lp::{DualSimplexSolver, LpProblem};
use crate::search::feas_jump::{
    FeasJumpInput, FjState, MAX_WEIGHT_BEFORE_DECAY, try_lp_continuous_repair,
};
use crate::search::local_model::{
    BOUND_TOL, COEFF_EPS, VerifiedInc, better_scored, clamp_bounds, imp_limit, row_violation,
};

const MAX_OBJ_IMPROVEMENTS: u32 = 4_096;
const MAX_OBJ_STEPS: u64 = 12_000;
const STALL_RESET_STEPS: u32 = 64;
const MAX_STALL_RESETS: u32 = 6;
const OBJ_SAMPLE_SIZE: usize = 40;
const OBJ_MIX_SAMPLE: usize = 12;

pub(super) struct BestFjInc {
    pub(super) inc: Option<VerifiedInc>,
    pub(super) min_obj: f64,
    pub(super) reduced_x: Vec<f64>,
}

impl BestFjInc {
    fn set(&mut self, inc: VerifiedInc, reduced_x: Vec<f64>) {
        (self.min_obj, self.inc, self.reduced_x) = (inc.min_obj, Some(inc), reduced_x);
    }

    fn verify_and_update(&mut self, input: &FeasJumpInput<'_>, x: &[f64]) -> bool {
        let Some(inc) = input
            .view()
            .verify_reduced(x, imp_limit(Some(self.min_obj), true))
        else {
            return false;
        };
        self.set(inc, x.to_vec());
        true
    }
}

pub(super) struct ObjImproveCtx<'a, 'b> {
    pub(super) input: &'a FeasJumpInput<'a>,
    pub(super) state: &'a mut FjState<'b>,
    pub(super) is_int: &'a [bool],
    pub(super) has_continuous: bool,
    pub(super) best: &'a mut BestFjInc,
    pub(super) work_ops: &'a mut u64,
    pub(super) max_obj_work_ops: u64,
}

fn sample_improving_obj_vars(lp: &LpProblem, state: &mut FjState<'_>, limit: usize, clear: bool) {
    if clear {
        state.cands.list.reset();
    }
    let m = state.meta.obj_vars.len();
    if m == 0 {
        return;
    }
    let (mut added, start) = (0usize, (state.next_u64() as usize) % m);
    for (quota, range, shifted) in [
        ((limit / 2).min(m), m.min(512), false),
        (limit, m.min(limit * 4), true),
    ] {
        for k in 0..range {
            if added >= quota {
                break;
            }
            let j = state.meta.obj_vars[if shifted { (start + k) % m } else { k }];
            let (c, x) = (lp.obj[j], state.assign.x[j]);
            let can_imp = (c > COEFF_EPS && x > state.assign.col_lb[j] + BOUND_TOL)
                || (c < -COEFF_EPS && x < state.assign.col_ub[j] - BOUND_TOL);
            if can_imp && !state.assign.is_fixed(j) && state.cands.list.insert(j) {
                added += 1;
            }
        }
    }
}

fn greedy_polish_col(
    state: &mut FjState<'_>,
    lp: &LpProblem,
    j: usize,
    is_int: bool,
    work_ops: &mut u64,
) -> bool {
    let c = lp.obj[j];
    if c.abs() <= COEFF_EPS {
        return false;
    }
    let (cur_x, lb, ub) = (
        state.assign.x[j],
        state.assign.col_lb[j],
        state.assign.col_ub[j],
    );
    let (start, end) = (lp.col_starts[j], lp.col_starts[j + 1]);
    *work_ops += (end - start) as u64;

    let want_dec = c > 0.0;
    let mut bound_v = if want_dec { lb } else { ub };
    for pos in start..end {
        let (r, a) = (lp.col_rows[pos], lp.col_vals[pos]);
        let row_b = if (a > COEFF_EPS) == want_dec {
            lp.row_lhs[r]
        } else {
            lp.row_rhs[r]
        };
        if a.abs() > COEFF_EPS && row_b.is_finite() {
            let cand = (row_b - (state.assign.act[r] - a * cur_x)) / a;
            bound_v = if want_dec {
                bound_v.max(cand)
            } else {
                bound_v.min(cand)
            };
        }
    }
    if is_int && bound_v.is_finite() {
        bound_v = if want_dec {
            (bound_v - BOUND_TOL).ceil()
        } else {
            (bound_v + BOUND_TOL).floor()
        };
    }
    let ok = bound_v.is_finite()
        && if want_dec {
            bound_v >= lb - BOUND_TOL && bound_v < cur_x - BOUND_TOL
        } else {
            bound_v <= ub + BOUND_TOL && bound_v > cur_x + BOUND_TOL
        };
    if ok {
        state.apply_jump(lp, j, clamp_bounds(bound_v, lb, ub), work_ops);
    }
    ok
}

pub(super) fn greedy_objective_polish(
    state: &mut FjState<'_>,
    lp: &LpProblem,
    is_int: &[bool],
    use_dirty: bool,
    work_ops: &mut u64,
    work_budget: u64,
    budget: Budget,
) {
    let full = !use_dirty || state.meta.obj_vars.len() <= 1_024;
    let max_passes = if !full || state.meta.obj_vars.len() <= 20_000 {
        2
    } else {
        1
    };
    for _ in 0..max_passes {
        let mut moved = false;
        let count = if full {
            state.meta.obj_vars.len()
        } else {
            if state.meta.dirty.items.is_empty()
                || *work_ops >= work_budget
                || budget.is_time_exceeded()
            {
                break;
            }
            let rows_snap = std::mem::take(&mut state.meta.dirty.items);
            state.meta.dirty.reset();
            state.cands.list.reset();
            'rows: for &r in rows_snap.iter().take(4_096) {
                let (s, e) = (lp.row_starts[r], lp.row_starts[r + 1]);
                for &c in &lp.row_cols[s..e.min(s + 256)] {
                    if lp.obj[c].abs() > COEFF_EPS
                        && !state.assign.is_fixed(c)
                        && state.cands.list.insert(c)
                        && state.cands.list.items.len() >= 8_192
                    {
                        break 'rows;
                    }
                }
            }
            state.cands.list.items.len()
        };
        for idx in 0..count {
            if *work_ops >= work_budget || (idx.is_multiple_of(128) && budget.is_time_exceeded()) {
                state.meta.dirty.reset();
                return;
            }
            let j = if full {
                state.meta.obj_vars[idx]
            } else {
                state.cands.list.items[idx]
            };
            moved |= greedy_polish_col(state, lp, j, is_int[j], work_ops);
        }
        if !moved {
            break;
        }
    }
    if use_dirty {
        state.meta.dirty.reset();
    }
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
        let scale = 1.0 + best_min_obj.abs();
        let delta = (step_frac * scale).max(1e-3 * scale);
        let eff_scale = delta.max(1.0).max(max_abs_obj * 0.02);
        let base_step = (0.5 / eff_scale).clamp(1e-8, 50.0);
        Self {
            step_frac,
            delta,
            obj_cutoff: best_min_obj - delta,
            obj_weight: base_step,
            obj_weight_step: base_step,
        }
    }

    fn bump_weight(&mut self, mult: f64) {
        let max_w = (MAX_WEIGHT_BEFORE_DECAY / self.delta.max(1.0)).max(1.0);
        self.obj_weight = (self.obj_weight + self.obj_weight_step * mult).min(max_w);
    }
}

fn select_least_disruptive_obj_kick(
    ctx: &mut ObjImproveCtx<'_, '_>,
    step: u64,
    last_moved: &[u64],
) -> Option<(usize, f64)> {
    let lp = ctx.input.lp;
    sample_improving_obj_vars(lp, ctx.state, OBJ_SAMPLE_SIZE, true);
    let mut best: Option<(u8, f64, usize, f64)> = None;
    for idx in 0..ctx.state.cands.list.items.len() {
        let j = ctx.state.cands.list.items[idx];
        let (c, cur_x, lb, ub) = (
            lp.obj[j],
            ctx.state.assign.x[j],
            ctx.state.assign.col_lb[j],
            ctx.state.assign.col_ub[j],
        );
        let (dir, lim) = if c > 0.0 { (-1.0, lb) } else { (1.0, ub) };
        let target = if ctx.is_int[j] {
            clamp_bounds(cur_x + dir, lb, ub)
        } else if lim.is_finite() {
            lim
        } else {
            cur_x + dir
        };
        let delta = target - cur_x;
        let obj_gain = (-c * delta) / ctx.state.meta.max_abs_obj;
        if delta.abs() <= COEFF_EPS || obj_gain <= COEFF_EPS {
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
        if best.is_none_or(|(bt, br, bj, _)| {
            tabu < bt || (tabu == bt && better_scored(ratio, 0.0, j, (br, 0.0, bj), COEFF_EPS))
        }) {
            best = Some((tabu, ratio, j, target));
        }
    }
    best.map(|(_, _, j, target)| (j, target))
}

fn pick_best_obj_phase_move(
    ctx: &mut ObjImproveCtx<'_, '_>,
    p: &ObjPhaseParams,
    step: u64,
    last_moved: &[u64],
) -> Option<(usize, f64)> {
    let (lp, best_min_obj) = (ctx.input.lp, ctx.best.min_obj);
    let mut best_move: Option<(usize, f64, f64, f64)> = None;
    for idx in 0..ctx.state.cands.list.items.len() {
        let j = ctx.state.cands.list.items[idx];
        if ctx.state.assign.is_fixed(j) {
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
        if score <= 1e-9 || (cand_val - ctx.state.assign.x[j]).abs() <= COEFF_EPS {
            continue;
        }
        let new_obj = ctx.state.assign.cur_min_obj - obj_imp;
        if step.saturating_sub(last_moved[j]) <= 2
            && new_obj >= best_min_obj - 1e-7 * (1.0 + best_min_obj.abs())
        {
            continue;
        }
        if best_move.is_none_or(|(bj, _, bs, bo)| {
            better_scored(score, obj_imp, j, (bs, bo, bj), 1e-9 * bs.max(1.0))
        }) {
            best_move = Some((j, cand_val, score, obj_imp));
        }
    }
    best_move.map(|(j, v, _, _)| (j, v))
}

fn handle_feasible_obj_step(
    ctx: &mut ObjImproveCtx<'_, '_>,
    p: &mut ObjPhaseParams,
    pending: &mut (f64, Vec<f64>, bool, u32),
    step: u64,
    last_moved: &mut [u64],
) -> Option<bool> {
    let (inp, lp, cfg) = (ctx.input, ctx.input.lp, ctx.input.cfg);
    greedy_objective_polish(
        ctx.state,
        lp,
        ctx.is_int,
        true,
        ctx.work_ops,
        ctx.max_obj_work_ops,
        cfg.budget,
    );
    if ctx.state.assign.cur_min_obj < pending.0 - 1e-7 * (1.0 + pending.0.abs()) {
        pending.3 += 1;
        let stride = if inp.orig_problem.num_nnz() <= 200_000 {
            1
        } else {
            32
        };
        if pending.3 >= stride {
            *ctx.work_ops += (lp.row_vals.len() as u64 / 16).clamp(1, 50_000);
            if ctx.best.verify_and_update(inp, &ctx.state.assign.x) {
                pending.0 = ctx.best.min_obj;
                pending.1.copy_from_slice(&ctx.state.assign.x);
                (pending.2, pending.3) = (false, 0);
            } else {
                pending.3 = 0;
                *ctx.work_ops += ctx.state.assign.restore_x(lp, &pending.1);
            }
        } else {
            (pending.0, pending.2) = (ctx.state.assign.cur_min_obj, true);
            pending.1.copy_from_slice(&ctx.state.assign.x);
            *ctx.work_ops += (lp.num_cols as u64 / 32).max(1);
        }
        ctx.state.reset_weights();
        *p = ObjPhaseParams::new(
            pending.0,
            (p.step_frac * 1.5).min(0.50),
            ctx.state.meta.max_abs_obj,
        );
        return Some(true);
    }
    if cfg.budget.is_time_exceeded() {
        return None;
    }
    sample_improving_obj_vars(lp, ctx.state, OBJ_SAMPLE_SIZE, true);
    if let Some((j, v)) = pick_best_obj_phase_move(ctx, p, step, last_moved) {
        ctx.state.apply_jump(lp, j, v, ctx.work_ops);
        last_moved[j] = step;
        return Some(false);
    }
    p.bump_weight(2.0);
    let (j, v) = select_least_disruptive_obj_kick(ctx, step, last_moved)?;
    ctx.state.apply_jump(lp, j, v, ctx.work_ops);
    last_moved[j] = step;
    Some(false)
}

fn try_infeas_obj_step(
    ctx: &mut ObjImproveCtx<'_, '_>,
    p: &mut ObjPhaseParams,
    step: u64,
    last_moved: &mut [u64],
) -> bool {
    let lp = ctx.input.lp;
    ctx.state.collect_candidates(lp, false, ctx.work_ops);
    if ctx.state.assign.cur_min_obj > p.obj_cutoff {
        sample_improving_obj_vars(lp, ctx.state, OBJ_MIX_SAMPLE, false);
    }
    if let Some((j, v)) = pick_best_obj_phase_move(ctx, p, step, last_moved) {
        ctx.state.apply_jump(lp, j, v, ctx.work_ops);
        last_moved[j] = step;
        return true;
    }
    *ctx.work_ops += (ctx.state.assign.viol.items.len() as u64).max(1);
    ctx.state.bump_violated_weights();
    if ctx.state.assign.cur_min_obj > p.obj_cutoff {
        p.bump_weight(1.0);
    }
    if let Some((j, v)) =
        ctx.state
            .select_escape_move(lp, ctx.is_int, step, last_moved, ctx.work_ops)
    {
        ctx.state.apply_jump(lp, j, v, ctx.work_ops);
        last_moved[j] = step;
        return true;
    }
    false
}

pub(super) fn run_obj_improvement_phase(
    ctx: &mut ObjImproveCtx<'_, '_>,
    lp_solver: Option<&mut DualSimplexSolver>,
    lp_iters: &mut u64,
) {
    let (inp, lp, cfg) = (ctx.input, ctx.input.lp, ctx.input.cfg);
    if ctx.state.meta.obj_vars.is_empty()
        || *ctx.work_ops >= ctx.max_obj_work_ops
        || cfg.budget.is_time_exceeded()
    {
        return;
    }
    ctx.state.reset_weights();
    ctx.state.meta.dirty.reset();
    let mut pending = (ctx.best.min_obj, ctx.best.reduced_x.clone(), false, 0u32);
    let (mut last_moved, mut best_near_imp) = (vec![0u64; lp.num_cols], None);
    let mut p = ObjPhaseParams::new(pending.0, 0.10, ctx.state.meta.max_abs_obj);
    let (mut step, mut stalled, mut resets, mut improvements) = (0u64, 0u32, 0u32, 0u32);

    while *ctx.work_ops < ctx.max_obj_work_ops
        && step < MAX_OBJ_STEPS
        && improvements < MAX_OBJ_IMPROVEMENTS
    {
        if step.is_multiple_of(16) && cfg.budget.is_time_exceeded() {
            break;
        }
        step += 1;
        if ctx.state.assign.viol.items.is_empty() {
            match handle_feasible_obj_step(ctx, &mut p, &mut pending, step, &mut last_moved) {
                Some(true) => {
                    improvements += 1;
                    (stalled, resets) = (0, 0);
                }
                Some(false) => {}
                None => break,
            }
            continue;
        }
        let a = &ctx.state.assign;
        if ctx.has_continuous
            && a.viol.items.len() <= 32
            && a.cur_min_obj < pending.0 - 1e-5 * (1.0 + pending.0.abs())
            && best_near_imp
                .as_ref()
                .is_none_or(|(bv, bo, _): &(usize, f64, Vec<f64>)| {
                    a.viol.items.len() < *bv || (a.viol.items.len() == *bv && a.cur_min_obj < *bo)
                })
        {
            best_near_imp = Some((a.viol.items.len(), a.cur_min_obj, a.x.clone()));
        }
        stalled += 1;
        if stalled >= STALL_RESET_STEPS {
            resets += 1;
            if resets >= MAX_STALL_RESETS {
                break;
            }
            *ctx.work_ops += ctx.state.assign.restore_x(lp, &pending.1);
            ctx.state.reset_weights();
            ctx.state.meta.dirty.reset();
            p = ObjPhaseParams::new(
                pending.0,
                (p.step_frac * 0.5).max(1e-3),
                ctx.state.meta.max_abs_obj,
            );
            last_moved.fill(0);
            stalled = 0;
            continue;
        }
        if !try_infeas_obj_step(ctx, &mut p, step, &mut last_moved) {
            stalled = STALL_RESET_STEPS;
        }
    }

    if pending.2 {
        ctx.best.verify_and_update(inp, &pending.1);
    }
    if ctx.has_continuous
        && lp.num_rows <= 15_000
        && !cfg.budget.is_time_exceeded()
        && let Some(solver) = lp_solver
        && let Some(target_x) = best_near_imp
            .as_ref()
            .map(|(_, _, x)| x.as_slice())
            .or_else(|| pending.2.then_some(ctx.best.reduced_x.as_slice()))
        && let Some((inc, rx)) = try_lp_continuous_repair(
            inp,
            solver,
            target_x,
            Some(ctx.best.min_obj),
            cfg.seed.wrapping_add(199),
            lp_iters,
        )
    {
        ctx.best.set(inc, rx);
    }
}
