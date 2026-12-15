//! Propagation-guided LP diving and RINS diving primal heuristics.

use crate::lp::{DualSimplexSolver, LpConfig, LpProblem, LpStatus};
use crate::problem::{MipProblem, VarType};
use crate::search::heuristics::{
    FEAS_TOL, HeurCtx, INT_TOL, polish_reduced_solution, verify_original_solution,
};
use crate::search::types::to_min_obj;
use std::collections::VecDeque;

#[inline]
fn improved_bounds(nl: f64, nu: f64, cur_l: f64, cur_u: f64) -> (bool, bool) {
    let imp_l = nl.is_finite() && (!cur_l.is_finite() || nl > cur_l + 1e-7 * (1.0 + cur_l.abs()));
    let imp_u = nu.is_finite() && (!cur_u.is_finite() || nu < cur_u - 1e-7 * (1.0 + cur_u.abs()));
    (imp_l, imp_u)
}

struct DivePropWork {
    queue: VecDeque<usize>,
    in_queue: Vec<bool>,
}

impl DivePropWork {
    fn new(num_rows: usize) -> Self {
        Self {
            queue: VecDeque::new(),
            in_queue: vec![false; num_rows],
        }
    }

    fn propagate_with_undo(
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
        let (mut fin_min, mut fin_max) = (0.0_f64, 0.0_f64);
        let (mut inf_min, mut inf_max) = (0u32, 0u32);

        for pos in start..end {
            let j = lp.row_cols[pos];
            let a = lp.row_vals[pos];
            let (tmin, tmax) = if a > 0.0 {
                (a * lb[j], a * ub[j])
            } else {
                (a * ub[j], a * lb[j])
            };
            if tmin.is_finite() {
                fin_min += tmin;
            } else {
                inf_min += 1;
            }
            if tmax.is_finite() {
                fin_max += tmax;
            } else {
                inf_max += 1;
            }
        }

        let lhs = lp.row_lhs[i];
        let rhs = lp.row_rhs[i];
        if (inf_min == 0 && fin_min > rhs + FEAS_TOL) || (inf_max == 0 && fin_max < lhs - FEAS_TOL)
        {
            return false;
        }
        if inf_min > 1 && inf_max > 1 {
            return true;
        }

        for pos in start..end {
            let j = lp.row_cols[pos];
            let a = lp.row_vals[pos];
            if a.abs() <= 1e-9 {
                continue;
            }
            let (mut nl, mut nu) = (lb[j], ub[j]);
            if rhs.is_finite()
                && let Some(mwo) = act_without(
                    fin_min,
                    inf_min,
                    if a > 0.0 { a * lb[j] } else { a * ub[j] },
                )
            {
                let b = (rhs - mwo) / a;
                if b.is_finite() && b.abs() <= 1e14 {
                    if a > 0.0 {
                        nu = nu.min(b);
                    } else {
                        nl = nl.max(b);
                    }
                }
            }
            if lhs.is_finite()
                && let Some(mwo) = act_without(
                    fin_max,
                    inf_max,
                    if a > 0.0 { a * ub[j] } else { a * lb[j] },
                )
            {
                let b = (lhs - mwo) / a;
                if b.is_finite() && b.abs() <= 1e14 {
                    if a > 0.0 {
                        nl = nl.max(b);
                    } else {
                        nu = nu.min(b);
                    }
                }
            }
            if matches!(reduced.vars[j].var_type, VarType::Binary | VarType::Integer) {
                if nl.is_finite() && nl > lb[j] + 1e-9 {
                    nl = (nl - 1e-7).ceil();
                }
                if nu.is_finite() && nu < ub[j] - 1e-9 {
                    nu = (nu + 1e-7).floor();
                }
            }
            let (imp_l, imp_u) = improved_bounds(nl, nu, lb[j], ub[j]);
            if imp_l || imp_u {
                let eff_l = if imp_l { nl } else { lb[j] };
                let eff_u = if imp_u { nu } else { ub[j] };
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

#[inline]
fn act_without(fin_sum: f64, inf_cnt: u32, term: f64) -> Option<f64> {
    if term.is_finite() {
        (inf_cnt == 0).then_some(fin_sum - term)
    } else {
        (inf_cnt == 1).then_some(fin_sum)
    }
}

fn collect_dive_fracs(
    ctx: &HeurCtx<'_>,
    cur_primal: &[f64],
    dive_lb: &[f64],
    dive_ub: &[f64],
    mode: u8,
    fracs: &mut Vec<(usize, f64, f64)>,
) {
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
            0 => (if frac_down <= frac_up { fl } else { cl }, min_frac),
            1 => match ctx.up_locks[j].cmp(&ctx.down_locks[j]) {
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
            2 => {
                if ctx.lp.obj[j] > 1e-9 {
                    (fl, frac_down)
                } else if ctx.lp.obj[j] < -1e-9 {
                    (cl, frac_up)
                } else {
                    (if frac_down <= frac_up { fl } else { cl }, min_frac + 0.25)
                }
            }
            _ => {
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

/// LP-guided fractional/coefficient diving heuristic starting from a warm-started LP solution.
#[must_use]
pub fn try_diving_heuristic(
    ctx: &HeurCtx<'_>,
    lp_solver: &mut DualSimplexSolver,
    mode: u8,
    max_dive_steps: usize,
    lp_iters_used: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    let mut dive_lb = ctx.cur_lb.to_vec();
    let mut dive_ub = ctx.cur_ub.to_vec();
    let mut cur_primal = ctx.lp_primal.to_vec();
    let mut cur_basis = ctx.basis.clone();

    let mut fracs: Vec<(usize, f64, f64)> = Vec::new();
    let mut single_var_mode = mode == 4;
    let mut backtracks_left = 8u32;
    let mut prop = DivePropWork::new(ctx.lp.num_rows);
    let mut saved_bounds: Vec<(usize, f64, f64)> = Vec::new();
    let mut fixed_cols: Vec<usize> = Vec::new();
    let max_pops = (ctx.lp.num_rows / 2).clamp(64, 400);

    for _step in 0..max_dive_steps {
        if ctx.budget.is_time_exceeded() || ctx.budget.lp_iters_exceeded(*lp_iters_used) {
            return None;
        }
        collect_dive_fracs(ctx, &cur_primal, &dive_lb, &dive_ub, mode, &mut fracs);
        if fracs.is_empty() {
            polish_reduced_solution(ctx.reduced, &mut cur_primal);
            let orig_sol = ctx.map.unmap_solution(&cur_primal);
            return verify_original_solution(ctx.orig_problem, &orig_sol)
                .map(|obj| (obj, orig_sol));
        }

        let batch_size = if single_var_mode {
            1
        } else {
            (fracs.len() / 12).clamp(1, 16)
        };
        saved_bounds.clear();
        fixed_cols.clear();
        for &(j, target, _) in fracs.iter().take(batch_size) {
            saved_bounds.push((j, dive_lb[j], dive_ub[j]));
            dive_lb[j] = target;
            dive_ub[j] = target;
            fixed_cols.push(j);
        }

        let prop_ok = prop.propagate_with_undo(
            ctx.reduced,
            ctx.lp,
            &fixed_cols,
            (&mut dive_lb, &mut dive_ub),
            &mut saved_bounds,
            max_pops,
        );
        let sol_opt = if prop_ok {
            Some(solve_dive_lp(
                ctx,
                lp_solver,
                &dive_lb,
                &dive_ub,
                &cur_basis,
                lp_iters_used,
            )?)
        } else {
            None
        };

        let is_infeas = sol_opt.as_ref().is_none_or(|s| {
            matches!(s.status, LpStatus::Infeasible | LpStatus::DualCutoff)
                || (s.status == LpStatus::Optimal && lp_hit_cutoff(ctx, s.obj_value))
        });
        if let Some(sol) = sol_opt
            && sol.status == LpStatus::Optimal
            && !lp_hit_cutoff(ctx, sol.obj_value)
        {
            cur_primal = sol.primal;
            cur_basis = sol.basis;
            if mode != 4 {
                single_var_mode = false;
            }
            continue;
        }
        if !is_infeas {
            return None;
        }
        for &(j, old_l, old_u) in saved_bounds.iter().rev() {
            dive_lb[j] = old_l;
            dive_ub[j] = old_u;
        }
        if batch_size > 1 {
            single_var_mode = true;
            continue;
        }
        if backtracks_left == 0 {
            return None;
        }
        backtracks_left -= 1;
        let mut dm = DiveMut {
            dive_lb: &mut dive_lb,
            dive_ub: &mut dive_ub,
            saved_bounds: &mut saved_bounds,
            cur_primal: &mut cur_primal,
            cur_basis: &mut cur_basis,
            lp_iters_used,
        };
        if !try_dive_backtrack(ctx, lp_solver, &mut prop, fracs[0].1, max_pops, &mut dm) {
            return None;
        }
    }
    None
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
    let alt = if (best_target - st.cur_primal[j].floor()).abs() < 0.5 {
        st.cur_primal[j].ceil()
    } else {
        st.cur_primal[j].floor()
    };
    if !(alt >= old_lb - 1e-9 && alt <= old_ub + 1e-9 && (alt - best_target).abs() > 0.5) {
        return false;
    }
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
        return false;
    }
    let Some(sol) = solve_dive_lp(
        ctx,
        lp_solver,
        st.dive_lb,
        st.dive_ub,
        st.cur_basis,
        st.lp_iters_used,
    ) else {
        return false;
    };
    if sol.status == LpStatus::Optimal && !lp_hit_cutoff(ctx, sol.obj_value) {
        *st.cur_primal = sol.primal;
        *st.cur_basis = sol.basis;
        true
    } else {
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
    lp_iters_used: &mut u64,
) -> Option<crate::lp::LpSolution> {
    let max_iters = ctx.budget.remaining_lp_iters(*lp_iters_used, 1200) as u64;
    if max_iters == 0 {
        return None;
    }
    let cfg = LpConfig {
        max_iters,
        time_limit_s: ctx.budget.lp_time_limit_s(f64::INFINITY),
        seed: ctx.seed,
        dual_obj_cutoff: ctx.best_min_obj.map(|b| b - 1e-7),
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
    if ctx.budget.remaining_secs() <= 0.01 || ctx.budget.lp_iters_exceeded(*lp_iters_used) {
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
        time_limit_s: ctx
            .budget
            .lp_time_limit_s(ctx.budget.remaining_secs() * 0.4),
        seed: ctx.seed,
        dual_obj_cutoff: ctx.best_min_obj.map(|b| b - 1e-7),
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
    try_diving_heuristic(&sub_ctx, lp_solver, 2, 80, lp_iters_used)
}
