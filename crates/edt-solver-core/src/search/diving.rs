//! Propagation-guided LP diving and RINS diving primal heuristics.

use crate::lp::{DualSimplexSolver, LpConfig, LpProblem, LpStatus};
use crate::problem::MipProblem;
use crate::problem::VarType;
use crate::row_activity::{RowActivity, implied_var_bounds, scan};
use crate::search::heuristics::{
    FEAS_TOL, HeurCtx, INT_TOL, polish_reduced_solution, verify_original_solution,
};
use crate::search::types::to_min_obj;
use std::collections::VecDeque;

/// Strategy for selecting and rounding fractional integer variables during LP diving.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum DiveMode {
    /// Nearest integer, scored by smallest fractionality.
    Fractional = 0,
    /// Fewer opposing locks, weighted by fractionality.
    LockWeighted = 1,
    /// Objective-improving direction, scored by fractionality.
    ObjGuided = 2,
    /// Upward-biased rounding (`frac_down >= 0.15 -> ceil`).
    UpBias = 3,
    /// Upward-biased single-variable stepping with deeper backtrack sensitivity.
    UpBiasSingle = 4,
    /// Minimum opposing locks, breaking ties by lowest fractionality.
    CoeffLock = 5,
    /// Minimizes `(opposing_locks + 1) / (col_nnz + 1)` scaled by fractionality.
    VectorLength = 6,
    /// Rounds toward an incumbent solution, falling back to fractionality.
    Guided = 7,
}

impl DiveMode {
    #[inline]
    #[must_use]
    pub const fn seed_offset(self) -> u64 {
        self as u8 as u64
    }
}

#[inline]
fn opposite_rounding(x: f64, target: f64, lb: f64, ub: f64) -> Option<f64> {
    let alt = if (target - x.floor()).abs() < 0.5 {
        x.ceil()
    } else {
        x.floor()
    };
    (alt >= lb - 1e-9 && alt <= ub + 1e-9 && (alt - target).abs() > 0.5).then_some(alt)
}

#[inline]
fn undo_bounds(saved: &[(usize, f64, f64)], lb: &mut [f64], ub: &mut [f64]) {
    for &(j, old_l, old_u) in saved.iter().rev() {
        lb[j] = old_l;
        ub[j] = old_u;
    }
}

struct LastDiveBranch {
    col: usize,
    alt_val: f64,
    saved_bounds: Vec<(usize, f64, f64)>,
    prev_primal: Vec<f64>,
    prev_basis: crate::lp::Basis,
}

enum StepStatus {
    Advanced,
    Infeasible,
    Abort,
}

fn attempt_dive_step(
    ctx: &HeurCtx<'_>,
    lp_solver: &mut DualSimplexSolver,
    prop: &mut DivePropWork,
    fracs: &[(usize, f64, f64)],
    opts: (usize, usize),
    dm: &mut DiveMut<'_>,
    scratch: (&mut Vec<LastDiveBranch>, &mut Vec<usize>),
) -> StepStatus {
    let (batch_size, max_pops) = opts;
    let (branch_stack, fixed_cols) = scratch;
    let single_alt = if batch_size == 1 && ctx.best_min_obj.is_none() {
        let (j, target, _) = fracs[0];
        opposite_rounding(dm.cur_primal[j], target, dm.dive_lb[j], dm.dive_ub[j])
            .map(|alt| (j, alt))
    } else {
        None
    };
    dm.saved_bounds.clear();
    fixed_cols.clear();
    for &(j, target, _) in fracs.iter().take(batch_size) {
        dm.saved_bounds.push((j, dm.dive_lb[j], dm.dive_ub[j]));
        dm.dive_lb[j] = target;
        dm.dive_ub[j] = target;
        fixed_cols.push(j);
    }
    let prop_ok = prop.propagate_with_undo(
        ctx.reduced,
        ctx.lp,
        fixed_cols,
        (dm.dive_lb, dm.dive_ub),
        dm.saved_bounds,
        max_pops,
    );
    let sol_opt = if prop_ok {
        let Some(sol) = solve_dive_lp(
            ctx,
            lp_solver,
            dm.dive_lb,
            dm.dive_ub,
            dm.cur_basis,
            None,
            dm.lp_iters_used,
        ) else {
            return StepStatus::Abort;
        };
        Some(sol)
    } else {
        None
    };
    if let Some(sol) = sol_opt {
        if sol.status == LpStatus::Optimal && !lp_hit_cutoff(ctx, sol.obj_value) {
            if let Some((col, alt_val)) = single_alt {
                let prev_primal = std::mem::replace(dm.cur_primal, sol.primal);
                let prev_basis = std::mem::replace(dm.cur_basis, sol.basis);
                if branch_stack.len() >= 3 {
                    branch_stack.remove(0);
                }
                branch_stack.push(LastDiveBranch {
                    col,
                    alt_val,
                    saved_bounds: dm.saved_bounds.clone(),
                    prev_primal,
                    prev_basis,
                });
            } else {
                branch_stack.clear();
                *dm.cur_primal = sol.primal;
                *dm.cur_basis = sol.basis;
            }
            return StepStatus::Advanced;
        }
        let is_infeas = matches!(sol.status, LpStatus::Infeasible | LpStatus::DualCutoff)
            || (sol.status == LpStatus::Optimal && lp_hit_cutoff(ctx, sol.obj_value));
        return if is_infeas {
            StepStatus::Infeasible
        } else {
            StepStatus::Abort
        };
    }
    StepStatus::Infeasible
}

/// LP-guided fractional/coefficient/vectorlength/guided diving heuristic starting
/// from a warm-started LP solution.
#[must_use]
pub fn try_diving_heuristic(
    ctx: &HeurCtx<'_>,
    lp_solver: &mut DualSimplexSolver,
    mode: DiveMode,
    max_dive_steps: usize,
    lp_iters_used: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    try_diving_heuristic_with_incumbent(ctx, lp_solver, mode, max_dive_steps, None, lp_iters_used)
}

/// LP-guided diving heuristic with an optional incumbent solution for [`DiveMode::Guided`].
#[must_use]
pub fn try_diving_heuristic_with_incumbent(
    ctx: &HeurCtx<'_>,
    lp_solver: &mut DualSimplexSolver,
    mode: DiveMode,
    max_dive_steps: usize,
    inc_orig_sol: Option<&[f64]>,
    lp_iters_used: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    let mut dive_lb = ctx.cur_lb.to_vec();
    let mut dive_ub = ctx.cur_ub.to_vec();
    let mut cur_primal = ctx.lp_primal.to_vec();
    let mut cur_basis = ctx.basis.clone();
    let mut fracs: Vec<(usize, f64, f64)> = Vec::new();
    let mut single_var_cooldown: u8 = if mode == DiveMode::UpBiasSingle {
        u8::MAX
    } else {
        0
    };
    let mut backtracks_left = if ctx.best_min_obj.is_none() {
        16u32
    } else {
        8u32
    };
    let mut backtrack_lp_iters = 0u64;
    let mut branch_stack: Vec<LastDiveBranch> = Vec::with_capacity(3);
    let mut prop = DivePropWork::new(ctx.lp.num_rows);
    let mut saved_bounds: Vec<(usize, f64, f64)> = Vec::new();
    let mut fixed_cols: Vec<usize> = Vec::new();
    let max_pops = (ctx.lp.num_rows / 2).clamp(64, 400);

    for _step in 0..max_dive_steps {
        if ctx.budget.is_time_exceeded() || ctx.budget.lp_iters_exceeded(*lp_iters_used) {
            return None;
        }
        collect_dive_fracs(
            ctx,
            &cur_primal,
            (&dive_lb, &dive_ub),
            mode,
            inc_orig_sol,
            &mut fracs,
        );
        if fracs.is_empty() {
            polish_reduced_solution(ctx.reduced, &mut cur_primal);
            let orig_sol = ctx.map.unmap_solution(&cur_primal);
            return verify_original_solution(ctx.orig_problem, &orig_sol)
                .map(|obj| (obj, orig_sol));
        }

        let single_var_mode = single_var_cooldown > 0;
        let batch_size = choose_dive_batch_size(mode, single_var_mode, &fracs);
        let mut dm = DiveMut {
            dive_lb: &mut dive_lb,
            dive_ub: &mut dive_ub,
            saved_bounds: &mut saved_bounds,
            cur_primal: &mut cur_primal,
            cur_basis: &mut cur_basis,
            lp_iters_used,
        };
        match attempt_dive_step(
            ctx,
            lp_solver,
            &mut prop,
            &fracs,
            (batch_size, max_pops),
            &mut dm,
            (&mut branch_stack, &mut fixed_cols),
        ) {
            StepStatus::Advanced => {
                if !matches!(mode, DiveMode::UpBiasSingle | DiveMode::CoeffLock) {
                    single_var_cooldown = single_var_cooldown.saturating_sub(1);
                }
                continue;
            }
            StepStatus::Abort => return None,
            StepStatus::Infeasible => {}
        }

        undo_bounds(dm.saved_bounds, dm.dive_lb, dm.dive_ub);
        if batch_size > 1 {
            single_var_cooldown = 4;
            continue;
        }
        if !recover_infeasible_dive_step(
            ctx,
            lp_solver,
            &mut prop,
            fracs[0].1,
            max_pops,
            (
                &mut backtracks_left,
                &mut backtrack_lp_iters,
                &mut branch_stack,
                &mut single_var_cooldown,
            ),
            &mut dm,
        ) {
            return None;
        }
    }
    None
}

fn recover_infeasible_dive_step(
    ctx: &HeurCtx<'_>,
    lp_solver: &mut DualSimplexSolver,
    prop: &mut DivePropWork,
    best_target: f64,
    max_pops: usize,
    bt: (&mut u32, &mut u64, &mut Vec<LastDiveBranch>, &mut u8),
    dm: &mut DiveMut<'_>,
) -> bool {
    let (backtracks_left, backtrack_lp_iters, branch_stack, single_var_cooldown) = bt;
    if *backtracks_left > 0 {
        *backtracks_left -= 1;
        if try_dive_backtrack(ctx, lp_solver, prop, best_target, max_pops, dm) {
            if let Some(top) = branch_stack.last_mut() {
                top.saved_bounds.extend_from_slice(dm.saved_bounds);
            }
            return true;
        }
    }
    while ctx.best_min_obj.is_none()
        && *backtracks_left > 0
        && let Some(parent) = branch_stack.pop()
    {
        *backtracks_left -= 1;
        if try_parent_backtrack(
            ctx,
            lp_solver,
            prop,
            parent,
            max_pops,
            backtrack_lp_iters,
            dm,
        ) {
            if let Some(top) = branch_stack.last_mut() {
                top.saved_bounds.extend_from_slice(dm.saved_bounds);
            }
            *single_var_cooldown = (*single_var_cooldown).max(4);
            return true;
        }
    }
    false
}

struct DiveMut<'a> {
    dive_lb: &'a mut [f64],
    dive_ub: &'a mut [f64],
    saved_bounds: &'a mut Vec<(usize, f64, f64)>,
    cur_primal: &'a mut Vec<f64>,
    cur_basis: &'a mut crate::lp::Basis,
    lp_iters_used: &'a mut u64,
}

fn try_dive_backtrack(
    ctx: &HeurCtx<'_>,
    lp_solver: &mut DualSimplexSolver,
    prop: &mut DivePropWork,
    best_target: f64,
    max_pops: usize,
    st: &mut DiveMut<'_>,
) -> bool {
    let (j, old_lb, old_ub) = st.saved_bounds[0];
    let Some(alt) = opposite_rounding(st.cur_primal[j], best_target, old_lb, old_ub) else {
        return false;
    };
    st.saved_bounds.clear();
    st.saved_bounds.push((j, st.dive_lb[j], st.dive_ub[j]));
    st.dive_lb[j] = alt;
    st.dive_ub[j] = alt;
    if !prop.propagate_with_undo(
        ctx.reduced,
        ctx.lp,
        &[j],
        (st.dive_lb, st.dive_ub),
        st.saved_bounds,
        max_pops,
    ) {
        undo_bounds(st.saved_bounds, st.dive_lb, st.dive_ub);
        return false;
    }
    let Some(sol) = solve_dive_lp(
        ctx,
        lp_solver,
        st.dive_lb,
        st.dive_ub,
        st.cur_basis,
        None,
        st.lp_iters_used,
    ) else {
        undo_bounds(st.saved_bounds, st.dive_lb, st.dive_ub);
        return false;
    };
    if sol.status == LpStatus::Optimal && !lp_hit_cutoff(ctx, sol.obj_value) {
        *st.cur_primal = sol.primal;
        *st.cur_basis = sol.basis;
        true
    } else {
        undo_bounds(st.saved_bounds, st.dive_lb, st.dive_ub);
        false
    }
}

fn try_parent_backtrack(
    ctx: &HeurCtx<'_>,
    lp_solver: &mut DualSimplexSolver,
    prop: &mut DivePropWork,
    parent: LastDiveBranch,
    max_pops: usize,
    backtrack_lp_iters: &mut u64,
    st: &mut DiveMut<'_>,
) -> bool {
    let rem_repair = ctx.max_repair_iters.saturating_sub(*backtrack_lp_iters);
    if rem_repair == 0 || ctx.budget.is_time_exceeded() {
        return false;
    }
    undo_bounds(&parent.saved_bounds, st.dive_lb, st.dive_ub);
    *st.cur_primal = parent.prev_primal;
    *st.cur_basis = parent.prev_basis;

    let j = parent.col;
    st.saved_bounds.clear();
    st.saved_bounds.push((j, st.dive_lb[j], st.dive_ub[j]));
    st.dive_lb[j] = parent.alt_val;
    st.dive_ub[j] = parent.alt_val;
    if !prop.propagate_with_undo(
        ctx.reduced,
        ctx.lp,
        &[j],
        (st.dive_lb, st.dive_ub),
        st.saved_bounds,
        max_pops,
    ) {
        undo_bounds(st.saved_bounds, st.dive_lb, st.dive_ub);
        return false;
    }
    let before = *st.lp_iters_used;
    let Some(sol) = solve_dive_lp(
        ctx,
        lp_solver,
        st.dive_lb,
        st.dive_ub,
        st.cur_basis,
        Some(rem_repair as usize),
        st.lp_iters_used,
    ) else {
        undo_bounds(st.saved_bounds, st.dive_lb, st.dive_ub);
        return false;
    };
    *backtrack_lp_iters =
        backtrack_lp_iters.saturating_add(st.lp_iters_used.saturating_sub(before));
    if sol.status == LpStatus::Optimal && !lp_hit_cutoff(ctx, sol.obj_value) {
        *st.cur_primal = sol.primal;
        *st.cur_basis = sol.basis;
        true
    } else {
        undo_bounds(st.saved_bounds, st.dive_lb, st.dive_ub);
        false
    }
}

#[inline]
fn lp_hit_cutoff(ctx: &HeurCtx<'_>, orig_obj: f64) -> bool {
    ctx.best_min_obj
        .is_some_and(|b| to_min_obj(ctx.orig_problem.obj_sense, orig_obj) >= b - 1e-7)
}

fn solve_dive_lp(
    ctx: &HeurCtx<'_>,
    lp_solver: &mut DualSimplexSolver,
    lb: &[f64],
    ub: &[f64],
    basis: &crate::lp::Basis,
    override_cap: Option<usize>,
    lp_iters_used: &mut u64,
) -> Option<crate::lp::LpSolution> {
    let default_cap = if ctx.max_repair_iters > 0 {
        (ctx.max_repair_iters as usize).clamp(100, 1_200)
    } else {
        1_200
    };
    let step_cap = override_cap.map_or(default_cap, |c| c.min(default_cap));
    let max_iters = ctx.budget.remaining_lp_iters(*lp_iters_used, step_cap) as u64;
    if max_iters == 0 {
        return None;
    }
    let cfg = LpConfig {
        max_iters,
        time_limit_s: ctx.budget.lp_time_limit_s(f64::INFINITY),
        seed: ctx.seed,
        dual_obj_cutoff: ctx.best_min_obj.map(|b| b - 1e-7),
        safe_dual_mode: crate::lp::SafeDualPolicy::Skip,
        ..LpConfig::default()
    };
    let sol = lp_solver.solve_with_bounds(lb, ub, Some(basis), &cfg);
    *lp_iters_used += sol.iters;
    Some(sol)
}

/// Relaxation Induced Neighborhood Search (RINS) diving: fixes integer variables where
/// `ctx.lp_primal` agrees with `inc_orig_sol`, then dives on the small remaining subproblem.
#[must_use]
pub fn try_rins_dive(
    ctx: &HeurCtx<'_>,
    lp_solver: &mut DualSimplexSolver,
    inc_orig_sol: &[f64],
    lp_iters_used: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    if ctx.budget.is_stopped() || ctx.budget.lp_iters_exceeded(*lp_iters_used) {
        return None;
    }
    let mut sub_lb = ctx.cur_lb.to_vec();
    let mut sub_ub = ctx.cur_ub.to_vec();
    let mut fixed_cnt = 0usize;
    let mut int_cnt = 0usize;

    for j in 0..ctx.reduced.num_vars() {
        if !matches!(
            ctx.reduced.vars[j].var_type,
            VarType::Binary | VarType::Integer
        ) {
            continue;
        }
        int_cnt += 1;
        let inc_val = inc_orig_sol[ctx.map.reduced_to_orig[j]].round();
        if (ctx.lp_primal[j] - inc_val).abs() <= 1e-4
            && inc_val >= sub_lb[j] - 1e-9
            && inc_val <= sub_ub[j] + 1e-9
        {
            sub_lb[j] = inc_val;
            sub_ub[j] = inc_val;
            fixed_cnt += 1;
        }
    }

    if int_cnt == 0 || fixed_cnt == 0 || fixed_cnt == int_cnt {
        return None;
    }

    let max_iters = ctx.budget.remaining_lp_iters(*lp_iters_used, 600) as u64;
    if max_iters == 0 {
        return None;
    }
    let cfg = LpConfig {
        max_iters,
        time_limit_s: ctx.budget.lp_time_limit_s(f64::INFINITY),
        seed: ctx.seed,
        dual_obj_cutoff: ctx.best_min_obj.map(|b| b - 1e-7),
        safe_dual_mode: crate::lp::SafeDualPolicy::Skip,
        ..LpConfig::default()
    };
    let sol = lp_solver.solve_with_bounds(&sub_lb, &sub_ub, Some(ctx.basis), &cfg);
    *lp_iters_used += sol.iters;
    if sol.status != LpStatus::Optimal || lp_hit_cutoff(ctx, sol.obj_value) {
        return None;
    }

    let sub_ctx = HeurCtx {
        cur_lb: &sub_lb,
        cur_ub: &sub_ub,
        lp_primal: &sol.primal,
        basis: &sol.basis,
        ..*ctx
    };
    try_diving_heuristic(&sub_ctx, lp_solver, DiveMode::ObjGuided, 80, lp_iters_used)
}

#[inline]
fn score_vectorlength_var(
    ctx: &HeurCtx<'_>,
    j: usize,
    fl: f64,
    cl: f64,
    frac_down: f64,
    frac_up: f64,
) -> (f64, f64) {
    let col_nnz = ctx.lp.col_starts[j + 1].saturating_sub(ctx.lp.col_starts[j]);
    let denom = (col_nnz + 1) as f64;
    let score_down = ((f64::from(ctx.down_locks[j]) + 1.0) / denom) * (frac_down + 0.05);
    let score_up = ((f64::from(ctx.up_locks[j]) + 1.0) / denom) * (frac_up + 0.05);
    match score_down.total_cmp(&score_up) {
        std::cmp::Ordering::Less => (fl, score_down),
        std::cmp::Ordering::Greater => (cl, score_up),
        std::cmp::Ordering::Equal => {
            if ctx.lp.obj[j] >= 0.0 {
                (fl, score_down)
            } else {
                (cl, score_up)
            }
        }
    }
}

#[inline]
fn score_guided_var(
    ctx: &HeurCtx<'_>,
    j: usize,
    x: f64,
    bounds: (f64, f64),
    inc_orig_sol: Option<&[f64]>,
) -> (f64, f64) {
    let (fl, cl) = (x.floor(), x.ceil());
    let (frac_down, frac_up) = (x - fl, cl - x);
    let min_frac = frac_down.min(frac_up);
    if let Some(inc) = inc_orig_sol {
        let orig_j = ctx.map.reduced_to_orig[j];
        if orig_j < inc.len() {
            let inc_val = inc[orig_j].round();
            if inc_val >= bounds.0 - 1e-9 && inc_val <= bounds.1 + 1e-9 {
                let target = if inc_val <= x { fl } else { cl };
                return (target, (x - inc_val).abs());
            }
        }
        return (if frac_down <= frac_up { fl } else { cl }, min_frac + 1.0);
    }
    (if frac_down <= frac_up { fl } else { cl }, min_frac)
}

pub(super) fn collect_dive_fracs(
    ctx: &HeurCtx<'_>,
    cur_primal: &[f64],
    dive_bounds: (&[f64], &[f64]),
    mode: DiveMode,
    inc_orig_sol: Option<&[f64]>,
    fracs: &mut Vec<(usize, f64, f64)>,
) {
    let (dive_lb, dive_ub) = dive_bounds;
    fracs.clear();
    for j in 0..ctx.reduced.num_vars() {
        if !matches!(
            ctx.reduced.vars[j].var_type,
            VarType::Binary | VarType::Integer
        ) {
            continue;
        }
        let x = cur_primal[j];
        let (fl, cl) = (x.floor(), x.ceil());
        let (frac_down, frac_up) = (x - fl, cl - x);
        let min_frac = frac_down.min(frac_up);
        if min_frac <= INT_TOL {
            continue;
        }
        let (target, score) = match mode {
            DiveMode::Fractional => (if frac_down <= frac_up { fl } else { cl }, min_frac),
            DiveMode::LockWeighted => match ctx.up_locks[j].cmp(&ctx.down_locks[j]) {
                std::cmp::Ordering::Less => {
                    (cl, frac_up * (1.0 + 0.1 * f64::from(ctx.up_locks[j])))
                }
                std::cmp::Ordering::Greater => {
                    (fl, frac_down * (1.0 + 0.1 * f64::from(ctx.down_locks[j])))
                }
                std::cmp::Ordering::Equal => {
                    (if frac_down <= frac_up { fl } else { cl }, min_frac * 1.5)
                }
            },
            DiveMode::ObjGuided => {
                if ctx.lp.obj[j] > 1e-9 {
                    (fl, frac_down)
                } else if ctx.lp.obj[j] < -1e-9 {
                    (cl, frac_up)
                } else {
                    (if frac_down <= frac_up { fl } else { cl }, min_frac + 0.25)
                }
            }
            DiveMode::CoeffLock => match ctx.up_locks[j].cmp(&ctx.down_locks[j]) {
                std::cmp::Ordering::Less => (cl, f64::from(ctx.up_locks[j]) + frac_up),
                std::cmp::Ordering::Greater => (fl, f64::from(ctx.down_locks[j]) + frac_down),
                std::cmp::Ordering::Equal => {
                    if frac_down <= frac_up {
                        (fl, f64::from(ctx.down_locks[j]) + frac_down)
                    } else {
                        (cl, f64::from(ctx.up_locks[j]) + frac_up)
                    }
                }
            },
            DiveMode::VectorLength => score_vectorlength_var(ctx, j, fl, cl, frac_down, frac_up),
            DiveMode::Guided => score_guided_var(ctx, j, x, (dive_lb[j], dive_ub[j]), inc_orig_sol),
            DiveMode::UpBias | DiveMode::UpBiasSingle => {
                if frac_down >= 0.15 {
                    (cl, frac_up)
                } else {
                    (fl, frac_down + 0.2)
                }
            }
        };
        fracs.push((j, target.clamp(dive_lb[j], dive_ub[j]), score));
    }
    fracs.sort_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
}

#[inline]
pub(super) fn choose_dive_batch_size(
    mode: DiveMode,
    single_var_mode: bool,
    fracs: &[(usize, f64, f64)],
) -> usize {
    if mode == DiveMode::CoeffLock {
        if single_var_mode {
            return 1;
        }
        let zero_locks = fracs.iter().take(8).take_while(|f| f.2 < 1.0).count();
        return zero_locks.max(1);
    }
    if single_var_mode {
        1
    } else if mode == DiveMode::Guided {
        (fracs.len() / 16).clamp(1, 8)
    } else {
        (fracs.len() / 12).clamp(1, 16)
    }
}

pub(super) struct DivePropWork {
    queue: VecDeque<usize>,
    in_queue: Vec<bool>,
}

impl DivePropWork {
    pub(super) fn new(num_rows: usize) -> Self {
        Self {
            queue: VecDeque::new(),
            in_queue: vec![false; num_rows],
        }
    }

    pub(super) fn propagate_with_undo(
        &mut self,
        reduced: &MipProblem,
        lp: &LpProblem,
        seed_cols: &[usize],
        bounds: (&mut [f64], &mut [f64]),
        undo: &mut Vec<(usize, f64, f64)>,
        max_pops: usize,
    ) -> bool {
        let (lb, ub) = bounds;
        self.queue.clear();
        for &c in seed_cols {
            for &r in &lp.col_rows[lp.col_starts[c]..lp.col_starts[c + 1]] {
                if !self.in_queue[r] {
                    self.in_queue[r] = true;
                    self.queue.push_back(r);
                }
            }
        }

        let mut pops = 0usize;
        let mut ok = true;
        while let Some(i) = self.queue.pop_front() {
            self.in_queue[i] = false;
            pops += 1;
            if pops > max_pops {
                break;
            }
            if !self.propagate_row(reduced, lp, i, (lb, ub), undo) {
                ok = false;
                break;
            }
        }
        while let Some(r) = self.queue.pop_front() {
            self.in_queue[r] = false;
        }
        ok
    }

    fn propagate_row(
        &mut self,
        reduced: &MipProblem,
        lp: &LpProblem,
        i: usize,
        bounds: (&mut [f64], &mut [f64]),
        undo: &mut Vec<(usize, f64, f64)>,
    ) -> bool {
        let (lb, ub) = bounds;
        let start = lp.row_starts[i];
        let end = lp.row_starts[i + 1];
        let act = scan::<false>(&lp.row_cols[start..end], &lp.row_vals[start..end], lb, ub);
        let RowActivity {
            fin_min,
            fin_max,
            inf_min,
            inf_max,
        } = act;
        let (lhs, rhs) = (lp.row_lhs[i], lp.row_rhs[i]);
        if (inf_min == 0 && fin_min > rhs + FEAS_TOL) || (inf_max == 0 && fin_max < lhs - FEAS_TOL)
        {
            return false;
        }
        if inf_min > 1 && inf_max > 1 {
            return true;
        }

        for pos in start..end {
            let (j, a) = (lp.row_cols[pos], lp.row_vals[pos]);
            if a.abs() <= 1e-9 {
                continue;
            }
            if let Some((eff_l, eff_u)) =
                implied_var_bounds(reduced.vars[j].var_type, act, lhs, rhs, a, lb[j], ub[j])
            {
                if eff_l > eff_u + 1e-9 {
                    return false;
                }
                undo.push((j, lb[j], ub[j]));
                lb[j] = eff_l;
                ub[j] = eff_u;
                for &r2 in &lp.col_rows[lp.col_starts[j]..lp.col_starts[j + 1]] {
                    if r2 != i && !self.in_queue[r2] {
                        self.in_queue[r2] = true;
                        self.queue.push_back(r2);
                    }
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::Budget;
    use crate::index::ColIdx;
    use crate::lp::LpProblem;
    use crate::presolve::PresolveMap;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, Variable};
    use crate::search::types::compute_var_locks;

    fn make_backtrack_trap_mip() -> MipProblem {
        // Unique root LP optimum: x = (0.2, 0.6, 0.6, 0.0), obj = 3.2.
        // Greedy rounding first fixes x0 = 0 (LP stays feasible at x=(0, 0.5, 0.5, 1)).
        // At depth 1, BOTH x1 = 0 and x1 = 1 are LP-infeasible (since x0=0 forces x1=x2=0.5).
        // 1-level parent backtracking flips x0 -> 1, recovering the feasible integer solution
        // x = (1, 1, 1, 0), obj = 12.0!
        let costs = [10.0, 1.0, 1.0, 5.0];
        let vars: Vec<Variable> = costs
            .iter()
            .enumerate()
            .map(|(j, &obj)| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj,
            })
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "sum_eq".to_string(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(1), ColIdx(2), ColIdx(0)],
                vals: vec![1.0, 1.0, -1.0],
            },
            ConstraintRow {
                name: "diff_pos".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 0.0,
                cols: vec![ColIdx(1), ColIdx(2), ColIdx(0)],
                vals: vec![1.0, -1.0, -1.0],
            },
            ConstraintRow {
                name: "diff_neg".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 0.0,
                cols: vec![ColIdx(2), ColIdx(1), ColIdx(0)],
                vals: vec![1.0, -1.0, -1.0],
            },
            ConstraintRow {
                name: "lift".to_string(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(3)],
                vals: vec![5.0, 1.0],
            },
        ];
        MipProblem::new(
            "dive_backtrack_trap".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn diving_one_level_backtrack_recovers_feasibility_from_infeasible_greedy_branch() {
        let prob = make_backtrack_trap_mip();
        let lp = LpProblem::from_mip(&prob, None, None);
        let (down_locks, up_locks) = compute_var_locks(&lp);
        let map = PresolveMap {
            orig_num_vars: prob.num_vars(),
            reduced_to_orig: (0..prob.num_vars()).collect(),
            fixed_values: vec![None; prob.num_vars()],
            postsolve_ops: Vec::new(),
        };
        let mut solver = DualSimplexSolver::new(&lp, true);
        let root_sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &LpConfig::default());
        assert_eq!(root_sol.status, LpStatus::Optimal);
        assert!(
            (root_sol.primal[0] - 0.2).abs() < 1e-5,
            "expected root LP x0=0.2, got {:?}",
            root_sol.primal
        );

        // With max_repair_iters = 0, 1-level parent backtrack is disabled so greedy branch x0=0 traps.
        let ctx_no_bt = HeurCtx {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            lp: &lp,
            cur_lb: &lp.col_lb,
            cur_ub: &lp.col_ub,
            lp_primal: &root_sol.primal,
            basis: &root_sol.basis,
            down_locks: &down_locks,
            up_locks: &up_locks,
            budget: Budget::deterministic(None, Some(500)),
            seed: 42,
            best_min_obj: None,
            max_repair_iters: 0,
        };
        let mut iters_no_bt = 0u64;
        assert!(
            try_diving_heuristic(
                &ctx_no_bt,
                &mut solver,
                DiveMode::Fractional,
                30,
                &mut iters_no_bt,
            )
            .is_none(),
            "without 1-level parent backtrack, greedy x0=0 branch must fail"
        );

        // With max_repair_iters > 0 and inc.is_none(), 1-level backtrack flips x0 -> 1 and succeeds!
        let ctx_bt = HeurCtx {
            max_repair_iters: 200,
            ..ctx_no_bt
        };
        let mut iters_bt = 0u64;
        let res = try_diving_heuristic(
            &ctx_bt,
            &mut solver,
            DiveMode::Fractional,
            30,
            &mut iters_bt,
        );
        assert!(iters_bt <= 500, "LP iter limit must be strictly enforced");
        assert!(
            res.is_some(),
            "1-level parent backtrack must recover feasible solution"
        );
        if let Some((obj, sol)) = res {
            assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
            assert!((obj - 12.0).abs() <= 1e-6, "expected obj 12.0, got {obj}");
        }

        // Coefficient-lock diving mode must also find a verified feasible solution and respect budget.
        let mut iters_lock = 0u64;
        let res_lock = try_diving_heuristic(
            &ctx_bt,
            &mut solver,
            DiveMode::CoeffLock,
            30,
            &mut iters_lock,
        );
        assert!(iters_lock <= 500);
        assert!(
            res_lock.is_some(),
            "coefficient-lock diving must find verified feasible solution"
        );
        if let Some((lock_obj, lock_sol)) = res_lock {
            assert_eq!(verify_original_solution(&prob, &lock_sol), Some(lock_obj));
        }
    }

    fn make_set_cover_dive_mip() -> MipProblem {
        let costs = [3.0, 3.0, 3.0, 4.0, 4.0, 5.0];
        let vars: Vec<Variable> = costs
            .iter()
            .enumerate()
            .map(|(j, &obj)| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj,
            })
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "r0".into(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(3)],
                vals: vec![1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "r1".into(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(1), ColIdx(2), ColIdx(3)],
                vals: vec![1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "r2".into(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(2), ColIdx(3)],
                vals: vec![1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "r3".into(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(3), ColIdx(4), ColIdx(5)],
                vals: vec![1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "r4".into(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(4)],
                vals: vec![1.0, 1.0],
            },
        ];
        MipProblem::new(
            "dive_vl_guided_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn vectorlength_and_guided_diving_produce_deterministic_valid_improving_solutions() {
        let prob = make_set_cover_dive_mip();
        let lp = LpProblem::from_mip(&prob, None, None);
        let (down_locks, up_locks) = compute_var_locks(&lp);
        let map = PresolveMap {
            orig_num_vars: prob.num_vars(),
            reduced_to_orig: (0..prob.num_vars()).collect(),
            fixed_values: vec![None; prob.num_vars()],
            postsolve_ops: Vec::new(),
        };
        let mut solver = DualSimplexSolver::new(&lp, true);
        let root_sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &LpConfig::default());
        assert_eq!(root_sol.status, LpStatus::Optimal);

        let inc = vec![1.0, 1.0, 1.0, 0.0, 1.0, 1.0];
        assert_eq!(verify_original_solution(&prob, &inc), Some(18.0));

        let ctx = HeurCtx {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            lp: &lp,
            cur_lb: &lp.col_lb,
            cur_ub: &lp.col_ub,
            lp_primal: &root_sol.primal,
            basis: &root_sol.basis,
            down_locks: &down_locks,
            up_locks: &up_locks,
            budget: Budget::deterministic(None, Some(500)),
            seed: 42,
            best_min_obj: Some(18.0),
            max_repair_iters: 200,
        };

        // Check scoring directly: vectorlength prefers x3 -> 1 on uniform fractionality.
        let mut fracs = Vec::new();
        let unif = vec![0.5; 6];
        collect_dive_fracs(
            &ctx,
            &unif,
            (&lp.col_lb, &lp.col_ub),
            DiveMode::VectorLength,
            None,
            &mut fracs,
        );
        assert_eq!(fracs[0].0, 3, "vectorlength must rank highest-nnz x3 first");
        assert!((fracs[0].1 - 1.0).abs() < 1e-9);

        // Check guided scoring directly: variable closest to incumbent value ranks first.
        let near_inc = vec![0.2, 0.9, 0.6, 0.4, 0.5, 0.3];
        collect_dive_fracs(
            &ctx,
            &near_inc,
            (&lp.col_lb, &lp.col_ub),
            DiveMode::Guided,
            Some(&inc),
            &mut fracs,
        );
        assert_eq!(
            fracs[0].0, 1,
            "guided diving must prioritize x1 (0.9 closest to inc 1.0)"
        );
        assert!((fracs[0].1 - 1.0).abs() < 1e-9);

        // End-to-end deterministic vectorlength dive.
        let (mut it_vl1, mut it_vl2) = (0u64, 0u64);
        let vl1 = try_diving_heuristic(&ctx, &mut solver, DiveMode::VectorLength, 40, &mut it_vl1);
        let mut solver2 = DualSimplexSolver::new(&lp, true);
        let vl2 = try_diving_heuristic(&ctx, &mut solver2, DiveMode::VectorLength, 40, &mut it_vl2);
        assert_eq!(vl1, vl2, "vectorlength diving must be deterministic");
        assert!(vl1.is_some(), "vectorlength diving must find improving sol");
        if let Some((obj, sol)) = vl1 {
            assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
            assert!(obj < 18.0 - 1e-6, "must beat incumbent 18.0, got {obj}");
        }

        // End-to-end deterministic guided dive with a feasible incumbent that guides away from x5.
        let inc_guide = vec![1.0, 0.0, 0.0, 1.0, 0.0, 1.0]; // obj = 12.0, optimal is 7.0 (x0=1,x3=1)
        assert_eq!(verify_original_solution(&prob, &inc_guide), Some(12.0));
        let ctx_g = HeurCtx {
            best_min_obj: Some(12.0),
            ..ctx
        };
        let (mut it_g1, mut it_g2) = (0u64, 0u64);
        let g1 = try_diving_heuristic_with_incumbent(
            &ctx_g,
            &mut solver,
            DiveMode::Guided,
            40,
            Some(&inc_guide),
            &mut it_g1,
        );
        let mut solver3 = DualSimplexSolver::new(&lp, true);
        let g2 = try_diving_heuristic_with_incumbent(
            &ctx_g,
            &mut solver3,
            DiveMode::Guided,
            40,
            Some(&inc_guide),
            &mut it_g2,
        );
        assert_eq!(g1, g2, "guided diving must be deterministic");
        assert!(g1.is_some(), "guided diving must find improving sol");
        if let Some((obj, sol)) = g1 {
            assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
            assert!(obj < 12.0 - 1e-6, "must beat incumbent 12.0, got {obj}");
        }
    }

    #[test]
    fn diving_multi_level_backtrack_unwinds_past_depth_one_trap() {
        let costs = [10.0, 10.0, 1.0, 1.0, 5.0, 5.0];
        let vars: Vec<Variable> = costs
            .iter()
            .enumerate()
            .map(|(j, &obj)| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj,
            })
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "sum_eq".to_string(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(2), ColIdx(3), ColIdx(0)],
                vals: vec![1.0, 1.0, -1.0],
            },
            ConstraintRow {
                name: "diff_pos".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 0.0,
                cols: vec![ColIdx(2), ColIdx(3), ColIdx(0)],
                vals: vec![1.0, -1.0, -1.0],
            },
            ConstraintRow {
                name: "diff_neg".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 0.0,
                cols: vec![ColIdx(3), ColIdx(2), ColIdx(0)],
                vals: vec![1.0, -1.0, -1.0],
            },
            ConstraintRow {
                name: "lift0".to_string(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(4)],
                vals: vec![5.0, 1.0],
            },
            ConstraintRow {
                name: "lift1".to_string(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(1), ColIdx(5)],
                vals: vec![4.0, 1.0],
            },
        ];
        let prob = MipProblem::new(
            "dive_multilevel_bt".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let (down_locks, up_locks) = compute_var_locks(&lp);
        let map = PresolveMap {
            orig_num_vars: prob.num_vars(),
            reduced_to_orig: (0..prob.num_vars()).collect(),
            fixed_values: vec![None; prob.num_vars()],
            postsolve_ops: Vec::new(),
        };
        let mut solver = DualSimplexSolver::new(&lp, true);
        let root_sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &LpConfig::default());
        assert_eq!(root_sol.status, LpStatus::Optimal);
        let ctx = HeurCtx {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            lp: &lp,
            cur_lb: &lp.col_lb,
            cur_ub: &lp.col_ub,
            lp_primal: &root_sol.primal,
            basis: &root_sol.basis,
            down_locks: &down_locks,
            up_locks: &up_locks,
            budget: Budget::deterministic(None, Some(800)),
            seed: 42,
            best_min_obj: None,
            max_repair_iters: 400,
        };
        let mut iters = 0u64;
        let res = try_diving_heuristic(&ctx, &mut solver, DiveMode::UpBiasSingle, 40, &mut iters);
        assert!(
            res.is_some(),
            "3-level branch_stack must unwind past x1 to flip x0 -> 1"
        );
        if let Some((obj, sol)) = res {
            assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
            assert!((sol[0] - 1.0).abs() <= 1e-6);
        }
    }
}
