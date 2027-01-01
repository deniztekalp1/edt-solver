use crate::budget::Budget;
use crate::lp::{DualSimplexSolver, LpConfig, LpProblem, LpStatus};
use crate::presolve::PresolveMap;
use crate::problem::VarType;
use crate::problem::{MipProblem, ObjSense};
use crate::search::heuristics::{polish_reduced_solution, verify_original_solution};
use crate::types::SplitMix64;

const REFRESH_INTERVAL: u64 = 100_000;
const WORK_FLUSH_MASK: u64 = 63;
const MAX_LIFTS_PER_VISIT: usize = 256;
const MAX_LP_POLISH_CALLS: u32 = 4;

#[derive(Debug, Clone, Copy)]
pub struct LocalMipConfig {
    pub max_effort: u64,
    pub stall_effort: u64,
    pub budget: Budget,
    pub seed: u64,
    pub cutoff_min_obj: Option<f64>,
}

#[derive(Debug, Clone, Copy)]
pub struct LocalMipInput<'a> {
    pub orig_problem: &'a MipProblem,
    pub reduced: &'a MipProblem,
    pub map: &'a PresolveMap,
    pub lp: &'a LpProblem,
    pub init_x: Option<&'a [f64]>,
    pub cfg: LocalMipConfig,
}

#[derive(Debug)]
pub(super) struct LocalMipState {
    pub(super) x: Vec<f64>,
    pub(super) gap: Vec<f64>,
    pub(super) cur_obj: f64,
    pub(super) w: Vec<f64>,
    pub(super) max_w: f64,
    pub(super) w_obj: f64,
    pub(super) unsat: Vec<usize>,
    pub(super) unsat_pos: Vec<usize>,
    pub(super) allow_inc: Vec<u64>,
    pub(super) allow_dec: Vec<u64>,
    pub(super) move_idx: u64,
    pub(super) effort: u64,
    pub(super) pending_work: u64,
    pub(super) last_progress_effort: u64,
    pub(super) min_unsat: usize,
    pub(super) obj_bound: Option<f64>,
    pub(super) rng: SplitMix64,
}

impl LocalMipState {
    fn new(model: &HalfRowModel, seed: u64, cutoff_min_obj: Option<f64>) -> Self {
        Self {
            x: vec![0.0; model.num_cols],
            gap: vec![0.0; model.num_rows],
            cur_obj: model.obj_offset,
            w: vec![1.0; model.num_rows],
            max_w: 1.0,
            w_obj: 1.0,
            unsat: Vec::with_capacity(model.num_rows.min(1024)),
            unsat_pos: vec![usize::MAX; model.num_rows],
            allow_inc: vec![0; model.num_cols],
            allow_dec: vec![0; model.num_cols],
            move_idx: 0,
            effort: 0,
            pending_work: 0,
            last_progress_effort: 0,
            min_unsat: usize::MAX,
            obj_bound: cutoff_min_obj.map(strict_obj_target),
            rng: SplitMix64::new(seed),
        }
    }

    #[inline]
    pub(super) fn charge(&mut self, units: u64) {
        self.effort = self.effort.saturating_add(units);
        self.pending_work = self.pending_work.saturating_add(units);
    }

    #[inline]
    fn flush_work(&mut self) {
        if self.pending_work > 0 {
            crate::work::add((self.pending_work >> 3).max(1));
            self.pending_work = 0;
        }
    }

    #[inline]
    fn add_unsat(&mut self, row: usize) {
        if self.unsat_pos[row] == usize::MAX {
            self.unsat_pos[row] = self.unsat.len();
            self.unsat.push(row);
        }
    }

    #[inline]
    fn remove_unsat(&mut self, row: usize) {
        let pos = self.unsat_pos[row];
        if pos != usize::MAX {
            let last_idx = self.unsat.len() - 1;
            if pos != last_idx {
                let moved = self.unsat[last_idx];
                self.unsat[pos] = moved;
                self.unsat_pos[moved] = pos;
            }
            self.unsat.pop();
            self.unsat_pos[row] = usize::MAX;
        }
    }

    fn refresh_exact(&mut self, model: &HalfRowModel) {
        self.unsat.clear();
        self.unsat_pos.fill(usize::MAX);
        for i in 0..model.num_rows {
            let (mut sum, mut comp) = (0.0_f64, 0.0_f64);
            for pos in model.row_starts[i]..model.row_starts[i + 1] {
                let term = model.row_vals[pos] * self.x[model.row_cols[pos]];
                let t = sum + term;
                if sum.abs() >= term.abs() {
                    comp += (sum - t) + term;
                } else {
                    comp += (term - t) + sum;
                }
                sum = t;
            }
            let g = (sum + comp) - model.rhs[i];
            self.gap[i] = g;
            if g > HALF_ROW_TOL {
                self.add_unsat(i);
            }
        }
        let (mut obj_sum, mut obj_comp) = (model.obj_offset, 0.0_f64);
        for j in 0..model.num_cols {
            let term = model.cost[j] * self.x[j];
            let t = obj_sum + term;
            if obj_sum.abs() >= term.abs() {
                obj_comp += (obj_sum - t) + term;
            } else {
                obj_comp += (term - t) + obj_sum;
            }
            obj_sum = t;
        }
        self.cur_obj = obj_sum + obj_comp;
        self.charge((model.row_vals.len() + model.num_cols).max(1) as u64);
    }

    pub(super) fn apply_move(&mut self, model: &HalfRowModel, j: usize, new_val: f64) {
        let delta = new_val - self.x[j];
        if delta.abs() <= COEFF_EPS {
            return;
        }
        self.x[j] = new_val;
        self.cur_obj += model.cost[j] * delta;
        let (s, e) = (model.col_starts[j], model.col_starts[j + 1]);
        for pos in s..e {
            let row = model.col_rows[pos];
            let new_g = self.gap[row] + model.col_vals[pos] * delta;
            self.gap[row] = new_g;
            if new_g > HALF_ROW_TOL {
                self.add_unsat(row);
            } else {
                self.remove_unsat(row);
            }
        }
        self.move_idx += 1;
        let tenure = 4 + (self.rng.next_u64() % 7);
        if delta > 0.0 {
            self.allow_dec[j] = self.move_idx + tenure;
        } else {
            self.allow_inc[j] = self.move_idx + tenure;
        }
        self.charge((e - s).max(1) as u64);
    }

    pub(super) fn bump_weights(&mut self) {
        let mut max_w = self.max_w;
        for &row in &self.unsat {
            self.w[row] += 1.0;
            max_w = max_w.max(self.w[row]);
        }
        if self.obj_bound.is_some_and(|b| self.cur_obj > b) {
            self.w_obj += 1.0;
            max_w = max_w.max(self.w_obj);
        }
        self.max_w = max_w;
        if self.max_w > MAX_WEIGHT {
            self.decay_weights();
        }
        self.charge(self.unsat.len().max(1) as u64);
    }

    fn decay_weights(&mut self) {
        let mut next_max = 1.0_f64;
        for w in &mut self.w {
            *w = (*w * 0.5).max(1.0);
            next_max = next_max.max(*w);
        }
        self.w_obj = (self.w_obj * 0.5).max(1.0);
        self.max_w = next_max.max(self.w_obj);
    }

    fn init_assignment(&mut self, model: &HalfRowModel, init_x: Option<&[f64]>, restart_idx: u32) {
        for j in 0..model.num_cols {
            let (l, u) = (model.lb[j], model.ub[j]);
            let base = if restart_idx == 0 {
                init_x.and_then(|s| s.get(j).copied()).unwrap_or(0.0)
            } else if restart_idx % 2 == 1 {
                restart_cost_seed(l, u, model.cost[j], &mut self.rng)
            } else {
                restart_random_seed(l, u, init_x.and_then(|s| s.get(j).copied()), &mut self.rng)
            };
            self.x[j] = snap_to_domain(base, l, u, model.is_int[j]);
        }
        self.allow_inc.fill(0);
        self.allow_dec.fill(0);
        if restart_idx > 0 {
            self.decay_weights();
        }
        self.min_unsat = usize::MAX;
        self.last_progress_effort = self.effort;
        self.refresh_exact(model);
    }
}

#[must_use]
pub(crate) fn pre_lp_local_mip_efforts(num_rows: usize, num_int: usize, nnz: usize) -> (u64, u64) {
    let nnz_u64 = nnz.max(1) as u64;
    if num_int < 100 && num_rows < 30 {
        let max_effort = nnz_u64.saturating_mul(100).clamp(15_000, 120_000);
        return (max_effort, (max_effort / 3).max(5_000));
    }
    let max_effort = nnz_u64.saturating_mul(600).clamp(5_000_000, 120_000_000);
    let stall_effort = (max_effort / 5).clamp(500_000, 15_000_000);
    (max_effort, stall_effort)
}

#[must_use]
pub(crate) fn post_lp_local_mip_efforts(
    num_rows: usize,
    num_int: usize,
    nnz: usize,
    has_inc: bool,
) -> (u64, u64) {
    let nnz_u64 = nnz.max(1) as u64;
    if num_int < 100 && num_rows < 30 {
        let max_effort = nnz_u64.saturating_mul(100).clamp(15_000, 120_000);
        return (max_effort, (max_effort / 3).max(5_000));
    }
    if has_inc {
        let max_effort = nnz_u64.saturating_mul(200).clamp(2_000_000, 25_000_000);
        let stall_effort = (max_effort / 4).clamp(400_000, 5_000_000);
        (max_effort, stall_effort)
    } else {
        let max_effort = nnz_u64.saturating_mul(1200).clamp(8_000_000, 180_000_000);
        let stall_effort = (max_effort / 6).clamp(1_000_000, 20_000_000);
        (max_effort, stall_effort)
    }
}

#[derive(Debug)]
struct VerifiedInc {
    orig_obj: f64,
    min_obj: f64,
    orig_sol: Vec<f64>,
}

fn verify_candidate(
    input: &LocalMipInput<'_>,
    reduced_x: &[f64],
    best_min_obj: Option<f64>,
) -> Option<VerifiedInc> {
    let mut polished = reduced_x.to_vec();
    polish_reduced_solution(input.reduced, &mut polished);
    let orig_sol = input.map.unmap_solution(&polished);
    let orig_obj = verify_original_solution(input.orig_problem, &orig_sol)?;
    let min_obj = match input.orig_problem.obj_sense {
        ObjSense::Minimize => orig_obj,
        ObjSense::Maximize => -orig_obj,
    };
    if best_min_obj.is_some_and(|b| min_obj >= b - 1e-7 * (1.0 + b.abs())) {
        return None;
    }
    Some(VerifiedInc {
        orig_obj,
        min_obj,
        orig_sol,
    })
}

fn try_lp_continuous_polish(
    input: &LocalMipInput<'_>,
    model: &HalfRowModel,
    lp_solver: &mut DualSimplexSolver,
    reduced_x: &[f64],
    best_and_seed: (Option<f64>, u64),
    lp_iters: &mut u64,
) -> Option<(VerifiedInc, Vec<f64>)> {
    let (best_min_obj, seed) = best_and_seed;
    let budget = input.cfg.budget;
    let max_iters = budget.remaining_lp_iters(*lp_iters, 5_000) as u64;
    if max_iters == 0 || budget.is_time_exceeded() || budget.lp_iters_exceeded(*lp_iters) {
        return None;
    }
    let (mut fix_lb, mut fix_ub) = (model.lb.clone(), model.ub.clone());
    for j in 0..model.num_cols {
        if model.is_int[j] {
            let v = snap_to_domain(reduced_x[j], model.lb[j], model.ub[j], true);
            (fix_lb[j], fix_ub[j]) = (v, v);
        }
    }
    let lp_cfg = LpConfig {
        max_iters,
        time_limit_s: budget.lp_time_limit_s(f64::INFINITY),
        seed,
        skip_safe_dual: true,
        ..LpConfig::default()
    };
    let sol = lp_solver.solve_with_bounds(&fix_lb, &fix_ub, None, &lp_cfg);
    *lp_iters += sol.iters;
    if sol.status != LpStatus::Optimal {
        return None;
    }
    let verified = verify_candidate(input, &sol.primal, best_min_obj)?;
    Some((verified, sol.primal))
}

fn handle_feasible_visit(
    input: &LocalMipInput<'_>,
    model: &HalfRowModel,
    st: &mut LocalMipState,
    best: &mut Option<VerifiedInc>,
    best_min_obj: &mut Option<f64>,
    lp_polish_state: (&mut Option<&mut DualSimplexSolver>, &mut u32, &mut u64),
) -> bool {
    let (lp_solver, lp_polish_calls, lp_iters) = lp_polish_state;
    if st.move_idx > 0 {
        st.refresh_exact(model);
        if !st.unsat.is_empty() {
            return false;
        }
    }
    let mut lifted = false;
    for _ in 0..MAX_LIFTS_PER_VISIT {
        if st.effort >= input.cfg.max_effort || input.cfg.budget.is_time_exceeded() {
            break;
        }
        if !lift_move(model, st) {
            break;
        }
        lifted = true;
    }
    if lifted {
        st.refresh_exact(model);
        if !st.unsat.is_empty() {
            return false;
        }
    }
    let mut verified_any = false;
    if let Some(inc) = verify_candidate(input, &st.x, *best_min_obj) {
        *best_min_obj = Some(inc.min_obj);
        st.obj_bound = Some(strict_obj_target(inc.min_obj));
        st.last_progress_effort = st.effort;
        *best = Some(inc);
        verified_any = true;
    }
    if model.has_continuous
        && input.lp.num_rows <= 15_000
        && *lp_polish_calls < MAX_LP_POLISH_CALLS
        && let Some(solver) = lp_solver.as_deref_mut()
    {
        *lp_polish_calls += 1;
        let p_seed = input
            .cfg
            .seed
            .wrapping_add(u64::from(*lp_polish_calls) * 97);
        if let Some((inc, polished_x)) = try_lp_continuous_polish(
            input,
            model,
            solver,
            &st.x,
            (*best_min_obj, p_seed),
            lp_iters,
        ) {
            *best_min_obj = Some(inc.min_obj);
            st.obj_bound = Some(strict_obj_target(inc.min_obj));
            st.last_progress_effort = st.effort;
            *best = Some(inc);
            st.x = polished_x;
            st.refresh_exact(model);
            verified_any = true;
        }
    }
    verified_any
}

#[must_use]
pub fn try_local_mip(
    input: &LocalMipInput<'_>,
    mut lp_solver: Option<&mut DualSimplexSolver>,
    lp_iters: &mut u64,
) -> Option<(f64, Vec<f64>)> {
    let cfg = input.cfg;
    if cfg.max_effort == 0 || cfg.budget.is_time_exceeded() {
        return None;
    }
    let model = HalfRowModel::from_lp(input.reduced, input.lp)?;
    let mut st = LocalMipState::new(&model, cfg.seed, cfg.cutoff_min_obj);
    let mut best: Option<VerifiedInc> = None;
    let mut best_min_obj = cfg.cutoff_min_obj;
    let mut lp_polish_calls = 0u32;
    let mut restart_idx = 0u32;
    let mut false_feas_strikes = 0u32;
    let stall_limit = cfg.stall_effort.max(1);

    st.init_assignment(&model, input.init_x, restart_idx);

    while st.effort < cfg.max_effort {
        if (st.move_idx & WORK_FLUSH_MASK) == 0 {
            st.flush_work();
            if cfg.budget.is_time_exceeded() {
                break;
            }
        }
        if st.move_idx > 0 && st.move_idx.is_multiple_of(REFRESH_INTERVAL) {
            st.refresh_exact(&model);
        }

        if st.unsat.is_empty() {
            let verified = handle_feasible_visit(
                input,
                &model,
                &mut st,
                &mut best,
                &mut best_min_obj,
                (&mut lp_solver, &mut lp_polish_calls, lp_iters),
            );
            if !st.unsat.is_empty() {
                continue;
            }
            if model.obj_vars.is_empty() && best.is_some() {
                break;
            }
            false_feas_strikes = if verified { 0 } else { false_feas_strikes + 1 };
            let max_restarts = if best.is_some() { 3 } else { 8 };
            if false_feas_strikes >= 4 || !breakthrough_move(&model, &mut st) {
                restart_idx += 1;
                if restart_idx >= max_restarts {
                    break;
                }
                false_feas_strikes = 0;
                st.init_assignment(&model, input.init_x, restart_idx);
            }
            continue;
        }

        if st.unsat.len() < st.min_unsat {
            st.min_unsat = st.unsat.len();
            st.last_progress_effort = st.effort;
        }
        let max_restarts = if best.is_some() { 3 } else { 8 };
        if st.effort.saturating_sub(st.last_progress_effort) >= stall_limit {
            restart_idx += 1;
            if restart_idx >= max_restarts {
                break;
            }
            st.init_assignment(&model, input.init_x, restart_idx);
            continue;
        }
        if !tight_move(&model, &mut st) {
            restart_idx += 1;
            if restart_idx >= max_restarts {
                break;
            }
            st.init_assignment(&model, input.init_x, restart_idx);
        }
    }

    st.flush_work();
    best.map(|inc| (inc.orig_obj, inc.orig_sol))
}

const BMS_OBJ_WINDOW: usize = 1_000;
const BMS_UNSAT_ROWS: usize = 10;
const BMS_UNSAT_OPS: usize = 2_250;
const BMS_SAT_ROWS: usize = 1;
const BMS_SAT_OPS: usize = 80;
const BMS_RANDOM_OPS: usize = 250;
const MAX_ROW_PROBES: usize = 256;
const MAX_LIFT_STEP: f64 = 1e9;

#[derive(Debug, Clone, Copy)]
struct MoveEval {
    hard_score: f64,
    obj_tie: f64,
    achieves_feas: bool,
}

#[inline]
fn is_tabu(st: &LocalMipState, j: usize, delta: f64) -> bool {
    if delta > 0.0 {
        st.move_idx < st.allow_inc[j]
    } else {
        st.move_idx < st.allow_dec[j]
    }
}

#[inline]
fn propose_tight_val(
    model: &HalfRowModel,
    x_j: f64,
    gap_i: f64,
    a_ij: f64,
    j: usize,
) -> Option<f64> {
    if a_ij.abs() <= COEFF_EPS || model.is_fixed[j] {
        return None;
    }
    let raw = x_j - gap_i / a_ij;
    if !raw.is_finite() {
        return None;
    }
    let target = if model.is_int[j] {
        if a_ij > 0.0 { raw.floor() } else { raw.ceil() }
    } else {
        raw
    };
    let val = clamp_bounds(target, model.lb[j], model.ub[j]);
    if !val.is_finite() || val.abs() > MAX_VAR_MAG || (val - x_j).abs() <= COEFF_EPS {
        return None;
    }
    Some(val)
}

fn eval_move_score(
    model: &HalfRowModel,
    st: &mut LocalMipState,
    j: usize,
    new_val: f64,
) -> MoveEval {
    let delta = new_val - st.x[j];
    let s = model.col_starts[j];
    let e = model.col_starts[j + 1];
    let mut hard = 0.0_f64;
    let mut made = 0usize;
    let mut broke = 0usize;

    for pos in s..e {
        let row = model.col_rows[pos];
        let old_g = st.gap[row];
        let new_g = old_g + model.col_vals[pos] * delta;
        let was_sat = old_g <= HALF_ROW_TOL;
        let now_sat = new_g <= HALF_ROW_TOL;
        if !was_sat && now_sat {
            hard += st.w[row];
            made += 1;
        } else if was_sat && !now_sat {
            hard -= st.w[row];
            broke += 1;
        } else if !was_sat && !now_sat {
            if new_g < old_g - 1e-12 {
                let frac = ((old_g - new_g) / old_g.max(1e-9)).min(1.0);
                hard += 0.25 * st.w[row] * frac;
            } else if new_g > old_g + 1e-12 {
                let frac = ((new_g - old_g) / new_g.max(1e-9)).min(1.0);
                hard -= 0.25 * st.w[row] * frac;
            }
        }
    }

    let delta_obj = model.cost[j] * delta;
    if let Some(bound) = st.obj_bound {
        let old_ok = st.cur_obj <= bound;
        let new_ok = st.cur_obj + delta_obj <= bound;
        if !old_ok && new_ok {
            hard += st.w_obj;
        } else if old_ok && !new_ok {
            hard -= st.w_obj;
        } else if !old_ok && !new_ok && delta_obj < -1e-12 {
            let frac = ((-delta_obj) / (st.cur_obj - bound).max(1e-9)).min(1.0);
            hard += 0.1 * st.w_obj * frac;
        }
    }

    st.charge((e - s).max(1) as u64);
    MoveEval {
        hard_score: hard,
        obj_tie: -delta_obj / model.max_abs_cost,
        achieves_feas: broke == 0 && made >= st.unsat.len(),
    }
}

#[inline]
fn is_better_candidate(cand: (usize, MoveEval), cur: Option<(usize, f64, MoveEval)>) -> bool {
    let (j, ev) = cand;
    let Some((bj, _, bev)) = cur else {
        return true;
    };
    let tol = 1e-9 * ev.hard_score.abs().max(bev.hard_score.abs()).max(1.0);
    if ev.hard_score > bev.hard_score + tol {
        return true;
    }
    if (ev.hard_score - bev.hard_score).abs() <= tol {
        if ev.obj_tie > bev.obj_tie + 1e-9 {
            return true;
        }
        if (ev.obj_tie - bev.obj_tie).abs() <= 1e-9 {
            return j < bj;
        }
    }
    false
}

pub(super) fn lift_move(model: &HalfRowModel, st: &mut LocalMipState) -> bool {
    let n_obj = model.obj_vars.len();
    if n_obj == 0 {
        return false;
    }
    let samples = n_obj.min(BMS_OBJ_WINDOW);
    let mut best: Option<(usize, f64, f64)> = None;

    for idx in 0..samples {
        let col = if n_obj <= BMS_OBJ_WINDOW {
            model.obj_vars[idx]
        } else {
            model.obj_vars[st.rng.gen_range(n_obj)]
        };
        let cost = model.cost[col];
        let xj = st.x[col];
        let inc = cost < 0.0;
        let mut limit = if inc {
            (model.ub[col] - xj).min(MAX_LIFT_STEP)
        } else {
            (xj - model.lb[col]).min(MAX_LIFT_STEP)
        };
        if !limit.is_finite() || limit <= 1e-9 {
            continue;
        }
        let col_start = model.col_starts[col];
        let col_end = model.col_starts[col + 1];
        for pos in col_start..col_end {
            let coeff = model.col_vals[pos];
            let slack = (-st.gap[model.col_rows[pos]]).max(0.0);
            if inc && coeff > COEFF_EPS {
                limit = limit.min(slack / coeff);
            } else if !inc && coeff < -COEFF_EPS {
                limit = limit.min(slack / (-coeff));
            }
            if limit <= 1e-9 {
                break;
            }
        }
        st.charge((col_end - col_start).max(1) as u64);
        if model.is_int[col] {
            limit = limit.floor();
        }
        if limit <= 1e-9 {
            continue;
        }
        let delta = if inc { limit } else { -limit };
        let new_val = clamp_bounds(xj + delta, model.lb[col], model.ub[col]);
        if !new_val.is_finite() || new_val.abs() > MAX_VAR_MAG {
            continue;
        }
        let gain = -cost * (new_val - xj);
        if gain > 1e-9
            && best.is_none_or(|(bj, _, bg)| {
                gain > bg + 1e-9 || ((gain - bg).abs() <= 1e-9 && col < bj)
            })
        {
            best = Some((col, new_val, gain));
        }
    }

    if let Some((j, new_val, _)) = best {
        st.apply_move(model, j, new_val);
        return true;
    }
    false
}

fn propose_breakthrough_val(
    model: &HalfRowModel,
    j: usize,
    xj: f64,
    cur_obj: f64,
    target_obj: f64,
) -> Option<f64> {
    let c = model.cost[j];
    let inc = c < 0.0;
    let raw_step = if cur_obj > target_obj {
        (target_obj - cur_obj) / c
    } else if inc {
        1.0
    } else {
        -1.0
    };
    let candidate = if model.is_int[j] {
        let step = if inc {
            raw_step.ceil().max(1.0)
        } else {
            raw_step.floor().min(-1.0)
        };
        let target = clamp_bounds(xj + step, model.lb[j], model.ub[j]);
        if (target - xj).abs() > 1e-9 {
            target
        } else {
            let unit = if inc { xj + 1.0 } else { xj - 1.0 };
            clamp_bounds(unit, model.lb[j], model.ub[j])
        }
    } else {
        let step = if raw_step.is_finite() && raw_step.abs() > 1e-9 {
            raw_step.clamp(-MAX_LIFT_STEP, MAX_LIFT_STEP)
        } else if inc {
            1.0
        } else {
            -1.0
        };
        clamp_bounds(xj + step, model.lb[j], model.ub[j])
    };
    if !candidate.is_finite()
        || candidate.abs() > MAX_VAR_MAG
        || (candidate - xj).abs() <= COEFF_EPS
    {
        return None;
    }
    if -c * (candidate - xj) <= 1e-12 {
        return None;
    }
    Some(candidate)
}

pub(super) fn breakthrough_move(model: &HalfRowModel, st: &mut LocalMipState) -> bool {
    let n_obj = model.obj_vars.len();
    if n_obj == 0 {
        return false;
    }
    let target_obj = st
        .obj_bound
        .unwrap_or_else(|| strict_obj_target(st.cur_obj))
        .min(strict_obj_target(st.cur_obj));
    st.obj_bound = Some(target_obj);

    let samples = n_obj.min(BMS_OBJ_WINDOW);
    let mut best_nt: Option<(usize, f64, f64)> = None;
    let mut best_any: Option<(usize, f64, f64)> = None;

    for idx in 0..samples {
        let j = if n_obj <= BMS_OBJ_WINDOW {
            model.obj_vars[idx]
        } else {
            model.obj_vars[st.rng.gen_range(n_obj)]
        };
        let xj = st.x[j];
        let Some(new_val) = propose_breakthrough_val(model, j, xj, st.cur_obj, target_obj) else {
            continue;
        };
        let delta = new_val - xj;
        let s = model.col_starts[j];
        let e = model.col_starts[j + 1];
        let mut break_pen = 0.0_f64;
        for pos in s..e {
            let row = model.col_rows[pos];
            let new_g = st.gap[row] + model.col_vals[pos] * delta;
            if new_g > HALF_ROW_TOL {
                break_pen += st.w[row];
            }
        }
        st.charge((e - s).max(1) as u64);
        let gain = (-model.cost[j] * delta) / model.max_abs_cost;
        let score = gain / (1.0 + break_pen);
        let upd = |slot: &mut Option<(usize, f64, f64)>| {
            if slot.is_none_or(|(bj, _, bs)| {
                score > bs + 1e-12 || ((score - bs).abs() <= 1e-12 && j < bj)
            }) {
                *slot = Some((j, new_val, score));
            }
        };
        if !is_tabu(st, j, delta) {
            upd(&mut best_nt);
        }
        upd(&mut best_any);
    }

    if let Some((j, new_val, _)) = best_nt.or(best_any) {
        st.apply_move(model, j, new_val);
        return true;
    }
    st.bump_weights();
    false
}

fn scan_row_tight_moves(
    model: &HalfRowModel,
    st: &mut LocalMipState,
    row: usize,
    op_budget: &mut usize,
    allow_tabu: bool,
    best: &mut Option<(usize, f64, MoveEval)>,
) {
    let s = model.row_starts[row];
    let e = model.row_starts[row + 1];
    let rlen = e - s;
    if rlen == 0 || *op_budget == 0 {
        return;
    }
    let gap_i = st.gap[row];
    let probes = rlen.min(MAX_ROW_PROBES).min(*op_budget);
    for k in 0..probes {
        let pos = if rlen <= probes {
            s + k
        } else {
            s + st.rng.gen_range(rlen)
        };
        let j = model.row_cols[pos];
        let a = model.row_vals[pos];
        let Some(new_val) = propose_tight_val(model, st.x[j], gap_i, a, j) else {
            continue;
        };
        *op_budget = op_budget.saturating_sub(1);
        let delta = new_val - st.x[j];
        let tabu = is_tabu(st, j, delta);
        if tabu && !allow_tabu {
            let ev = eval_move_score(model, st, j, new_val);
            if ev.achieves_feas && is_better_candidate((j, ev), *best) {
                *best = Some((j, new_val, ev));
            }
        } else {
            let ev = eval_move_score(model, st, j, new_val);
            if is_better_candidate((j, ev), *best) {
                *best = Some((j, new_val, ev));
            }
        }
        if *op_budget == 0 {
            break;
        }
    }
}

fn try_unsat_tight_moves(model: &HalfRowModel, st: &mut LocalMipState) -> Option<(usize, f64)> {
    let n_unsat = st.unsat.len();
    let row_samples = n_unsat.min(BMS_UNSAT_ROWS);
    let mut ops = BMS_UNSAT_OPS;
    let mut best: Option<(usize, f64, MoveEval)> = None;

    for idx in 0..row_samples {
        if ops == 0 {
            break;
        }
        let row = if n_unsat <= BMS_UNSAT_ROWS {
            st.unsat[idx]
        } else {
            st.unsat[st.rng.gen_range(n_unsat)]
        };
        scan_row_tight_moves(model, st, row, &mut ops, false, &mut best);
    }

    let (j, val, ev) = best?;
    if ev.hard_score > 1e-9 || (ev.achieves_feas && ev.hard_score >= -1e-9) {
        Some((j, val))
    } else {
        None
    }
}

fn try_sat_tight_moves(model: &HalfRowModel, st: &mut LocalMipState) -> Option<(usize, f64)> {
    if model.num_rows <= st.unsat.len() {
        return None;
    }
    let mut ops = BMS_SAT_OPS;
    let mut best: Option<(usize, f64, MoveEval)> = None;
    let mut found_sat = 0usize;

    for _ in 0..8 {
        if found_sat >= BMS_SAT_ROWS || ops == 0 {
            break;
        }
        let row = st.rng.gen_range(model.num_rows);
        if st.gap[row] <= HALF_ROW_TOL {
            found_sat += 1;
            scan_row_tight_moves(model, st, row, &mut ops, false, &mut best);
        }
    }

    let (j, val, ev) = best?;
    if ev.hard_score > 1e-9 {
        Some((j, val))
    } else {
        None
    }
}

fn try_random_escape_move(model: &HalfRowModel, st: &mut LocalMipState) -> Option<(usize, f64)> {
    let n_unsat = st.unsat.len();
    if n_unsat == 0 {
        return None;
    }
    let mut ops = BMS_RANDOM_OPS;
    let mut best_nt: Option<(usize, f64, MoveEval)> = None;
    let mut best_any: Option<(usize, f64, MoveEval)> = None;
    let row_draws = n_unsat.min(6);

    for _ in 0..row_draws {
        if ops == 0 {
            break;
        }
        let row = st.unsat[st.rng.gen_range(n_unsat)];
        let s = model.row_starts[row];
        let e = model.row_starts[row + 1];
        let rlen = e - s;
        let probes = rlen.min(64).min(ops);
        let gap_i = st.gap[row];
        for k in 0..probes {
            let pos = if rlen <= probes {
                s + k
            } else {
                s + st.rng.gen_range(rlen)
            };
            let j = model.row_cols[pos];
            let a = model.row_vals[pos];
            let Some(new_val) = propose_tight_val(model, st.x[j], gap_i, a, j) else {
                continue;
            };
            ops = ops.saturating_sub(1);
            let ev = eval_move_score(model, st, j, new_val);
            if !is_tabu(st, j, new_val - st.x[j]) && is_better_candidate((j, ev), best_nt) {
                best_nt = Some((j, new_val, ev));
            }
            if is_better_candidate((j, ev), best_any) {
                best_any = Some((j, new_val, ev));
            }
            if ops == 0 {
                break;
            }
        }
    }

    best_nt.or(best_any).map(|(j, val, _)| (j, val))
}

pub(super) fn tight_move(model: &HalfRowModel, st: &mut LocalMipState) -> bool {
    if let Some((j, val)) = try_unsat_tight_moves(model, st) {
        st.apply_move(model, j, val);
        return true;
    }
    if let Some((j, val)) = try_sat_tight_moves(model, st) {
        st.apply_move(model, j, val);
        return true;
    }
    st.bump_weights();
    if let Some((j, val)) = try_random_escape_move(model, st) {
        st.apply_move(model, j, val);
        return true;
    }
    false
}

const HALF_ROW_TOL: f64 = 5e-7;
const COEFF_EPS: f64 = 1e-12;
const MAX_VAR_MAG: f64 = 1e12;
const MAX_WEIGHT: f64 = 1e8;
const BOUND_EPS: f64 = 1e-12;

#[derive(Debug)]
pub(super) struct HalfRowModel {
    pub(super) num_cols: usize,
    pub(super) num_rows: usize,
    pub(super) lb: Vec<f64>,
    pub(super) ub: Vec<f64>,
    pub(super) is_int: Vec<bool>,
    pub(super) is_fixed: Vec<bool>,
    pub(super) has_continuous: bool,
    pub(super) cost: Vec<f64>,
    pub(super) obj_offset: f64,
    pub(super) max_abs_cost: f64,
    pub(super) obj_vars: Vec<usize>,
    pub(super) rhs: Vec<f64>,
    pub(super) row_starts: Vec<usize>,
    pub(super) row_cols: Vec<usize>,
    pub(super) row_vals: Vec<f64>,
    pub(super) col_starts: Vec<usize>,
    pub(super) col_rows: Vec<usize>,
    pub(super) col_vals: Vec<f64>,
}

impl HalfRowModel {
    pub(super) fn from_lp(reduced: &MipProblem, lp: &LpProblem) -> Option<Self> {
        let num_cols = lp.num_cols;
        if num_cols == 0 || lp.num_rows == 0 || reduced.num_vars() != num_cols {
            return None;
        }
        let mut is_int = Vec::with_capacity(num_cols);
        let mut is_fixed = Vec::with_capacity(num_cols);
        let mut obj_vars = Vec::new();
        let mut has_continuous = false;
        let mut max_abs_cost = 1.0_f64;

        for j in 0..num_cols {
            let (l, u) = (lp.col_lb[j], lp.col_ub[j]);
            if l.is_finite() && u.is_finite() && l > u + 1e-9 {
                return None;
            }
            let int_j = matches!(reduced.vars[j].var_type, VarType::Binary | VarType::Integer);
            has_continuous |= !int_j;
            let fixed_j = l.is_finite() && u.is_finite() && (u - l).abs() <= BOUND_EPS;
            let c = lp.obj[j];
            max_abs_cost = max_abs_cost.max(c.abs());
            if !fixed_j && c.abs() > COEFF_EPS {
                obj_vars.push(j);
            }
            is_int.push(int_j);
            is_fixed.push(fixed_j);
        }

        let mut csr = HalfRowCsrBuilder::with_capacity(num_cols, lp.num_rows, lp.row_vals.len());
        for r in 0..lp.num_rows {
            let (s, e) = (lp.row_starts[r], lp.row_starts[r + 1]);
            if s == e {
                continue;
            }
            if lp.row_rhs[r].is_finite() {
                csr.push_row(&lp.row_cols[s..e], &lp.row_vals[s..e], 1.0, lp.row_rhs[r]);
            }
            if lp.row_lhs[r].is_finite() {
                csr.push_row(&lp.row_cols[s..e], &lp.row_vals[s..e], -1.0, -lp.row_lhs[r]);
            }
        }

        let num_rows = csr.rhs.len();
        if num_rows == 0 {
            return None;
        }
        let (col_starts, col_rows, col_vals) = csr.build_csc(num_cols, num_rows);

        Some(Self {
            num_cols,
            num_rows,
            lb: lp.col_lb.clone(),
            ub: lp.col_ub.clone(),
            is_int,
            is_fixed,
            has_continuous,
            cost: lp.obj.clone(),
            obj_offset: lp.min_obj_offset,
            max_abs_cost,
            obj_vars,
            rhs: csr.rhs,
            row_starts: csr.row_starts,
            row_cols: csr.row_cols,
            row_vals: csr.row_vals,
            col_starts,
            col_rows,
            col_vals,
        })
    }
}

struct HalfRowCsrBuilder {
    rhs: Vec<f64>,
    row_starts: Vec<usize>,
    row_cols: Vec<usize>,
    row_vals: Vec<f64>,
    col_counts: Vec<usize>,
}

impl HalfRowCsrBuilder {
    fn with_capacity(num_cols: usize, orig_rows: usize, orig_nnz: usize) -> Self {
        let mut row_starts = Vec::with_capacity(orig_rows * 2 + 1);
        row_starts.push(0);
        Self {
            rhs: Vec::with_capacity(orig_rows * 2),
            row_starts,
            row_cols: Vec::with_capacity(orig_nnz * 2),
            row_vals: Vec::with_capacity(orig_nnz * 2),
            col_counts: vec![0usize; num_cols],
        }
    }

    fn push_row(&mut self, cols: &[usize], vals: &[f64], sign: f64, bound: f64) {
        let before = self.row_cols.len();
        for (&c, &v) in cols.iter().zip(vals.iter()) {
            let coeff = sign * v;
            if coeff.abs() > COEFF_EPS {
                self.row_cols.push(c);
                self.row_vals.push(coeff);
                self.col_counts[c] += 1;
            }
        }
        if self.row_cols.len() > before {
            self.rhs.push(bound);
            self.row_starts.push(self.row_cols.len());
        }
    }

    fn build_csc(&self, num_cols: usize, num_rows: usize) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
        let mut col_starts = Vec::with_capacity(num_cols + 1);
        let mut acc = 0usize;
        col_starts.push(0);
        for &cnt in &self.col_counts {
            acc += cnt;
            col_starts.push(acc);
        }
        let mut col_rows = vec![0usize; acc];
        let mut col_vals = vec![0.0_f64; acc];
        let mut cursor = col_starts[..num_cols].to_vec();
        for r in 0..num_rows {
            for pos in self.row_starts[r]..self.row_starts[r + 1] {
                let c = self.row_cols[pos];
                let dst = cursor[c];
                col_rows[dst] = r;
                col_vals[dst] = self.row_vals[pos];
                cursor[c] = dst + 1;
            }
        }
        (col_starts, col_rows, col_vals)
    }
}

#[inline]
fn strict_obj_target(min_obj: f64) -> f64 {
    min_obj - 1e-5 * (1.0 + min_obj.abs())
}

#[inline]
fn clamp_bounds(val: f64, lb: f64, ub: f64) -> f64 {
    val.max(lb).min(ub)
}

#[inline]
fn snap_to_domain(raw: f64, lb: f64, ub: f64, is_int: bool) -> f64 {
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
        v = if lb.is_finite() && r < lb - 1e-9 {
            clamp_bounds(lb.ceil(), lb, ub)
        } else if ub.is_finite() && r > ub + 1e-9 {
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

pub(super) fn restart_cost_seed(lb: f64, ub: f64, cost: f64, rng: &mut SplitMix64) -> f64 {
    if rng.gen_range(4) == 0 && lb.is_finite() && ub.is_finite() && (ub - lb) <= 1e6 {
        let frac = (rng.next_u64() & 0xFFFF) as f64 / 65535.0;
        return lb + frac * (ub - lb);
    }
    if cost > COEFF_EPS && lb.is_finite() {
        lb
    } else if cost < -COEFF_EPS && ub.is_finite() {
        ub
    } else {
        0.0
    }
}

pub(super) fn restart_random_seed(
    lb: f64,
    ub: f64,
    init_v: Option<f64>,
    rng: &mut SplitMix64,
) -> f64 {
    if lb.is_finite() && ub.is_finite() && (ub - lb) <= 1e6 {
        let frac = (rng.next_u64() & 0xFFFF) as f64 / 65535.0;
        lb + frac * (ub - lb)
    } else {
        init_v.unwrap_or(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::problem::{ConstraintRow, RowSense, VarType, Variable};
    use crate::solve::{SolveConfig, solve_mip};
    use crate::stats::SolveStatus;
    use crate::toggles::{Component, SolverToggles};

    fn identity_map(n: usize) -> PresolveMap {
        PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: vec![None; n],
            postsolve_ops: Vec::new(),
        }
    }

    fn make_set_cover_knapsack() -> MipProblem {
        let vars = vec![
            Variable {
                name: "x0".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 4.0,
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
                name: "x3".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 3.0,
            },
        ];
        let rows = vec![
            ConstraintRow {
                name: "c0".to_string(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            },
            ConstraintRow {
                name: "c1".to_string(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(1), ColIdx(2)],
                vals: vec![1.0, 1.0],
            },
            ConstraintRow {
                name: "c2".to_string(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(2), ColIdx(3)],
                vals: vec![1.0, 1.0],
            },
            ConstraintRow {
                name: "cap".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 6.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(3)],
                vals: vec![3.0, 2.0, 4.0, 2.0],
            },
        ];
        MipProblem::new(
            "lmip_set_cover".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    fn make_mixed_int_cont() -> MipProblem {
        let vars = vec![
            Variable {
                name: "y0".to_string(),
                var_type: VarType::Integer,
                lb: 0.0,
                ub: 5.0,
                obj: 4.0,
            },
            Variable {
                name: "y1".to_string(),
                var_type: VarType::Integer,
                lb: 0.0,
                ub: 5.0,
                obj: 3.0,
            },
            Variable {
                name: "c0".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 10.0,
                obj: 1.0,
            },
        ];
        let rows = vec![
            ConstraintRow {
                name: "demand".to_string(),
                sense: RowSense::Ge,
                lhs: 5.5,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![2.0, 1.5, 1.0],
            },
            ConstraintRow {
                name: "link".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 0.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![-2.0, -2.0, 1.0],
            },
        ];
        MipProblem::new(
            "lmip_mixed".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    fn make_maximize_knapsack() -> MipProblem {
        let vars = vec![
            Variable {
                name: "x0".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 10.0,
            },
            Variable {
                name: "x1".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 7.0,
            },
            Variable {
                name: "x2".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 6.0,
            },
            Variable {
                name: "x3".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 4.0,
            },
        ];
        let rows = vec![ConstraintRow {
            name: "knap".to_string(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 7.0,
            cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(3)],
            vals: vec![4.0, 3.0, 3.0, 2.0],
        }];
        MipProblem::new(
            "lmip_max".to_string(),
            "obj".to_string(),
            ObjSense::Maximize,
            1.5,
            vars,
            rows,
        )
    }

    #[test]
    fn binary_set_covering_knapsack_finds_optimal_verified_solution() {
        let prob = make_set_cover_knapsack();
        let map = identity_map(prob.num_vars());
        let lp = LpProblem::from_mip(&prob, None, None);
        let cfg = LocalMipConfig {
            max_effort: 100_000,
            stall_effort: 25_000,
            budget: Budget::unbounded(),
            seed: 42,
            cutoff_min_obj: None,
        };
        let input = LocalMipInput {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            lp: &lp,
            init_x: None,
            cfg,
        };
        let mut lp_iters = 0u64;
        let res = try_local_mip(&input, None, &mut lp_iters);
        assert!(res.is_some());
        if let Some((obj, sol)) = res {
            assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
            assert!((obj - 5.0).abs() <= 1e-6, "expected optimal 5.0, got {obj}");
        }
    }

    #[test]
    fn mixed_integer_continuous_model_with_lp_polish_finds_verified_solution() {
        let prob = make_mixed_int_cont();
        let map = identity_map(prob.num_vars());
        let lp = LpProblem::from_mip(&prob, None, None);
        let mut solver = DualSimplexSolver::new(&lp, true);
        let cfg = LocalMipConfig {
            max_effort: 120_000,
            stall_effort: 30_000,
            budget: Budget::unbounded(),
            seed: 7,
            cutoff_min_obj: None,
        };
        let input = LocalMipInput {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            lp: &lp,
            init_x: None,
            cfg,
        };
        let mut lp_iters = 0u64;
        let res = try_local_mip(&input, Some(&mut solver), &mut lp_iters);
        assert!(res.is_some());
        if let Some((obj, sol)) = res {
            assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
            assert!(
                obj <= 9.5 + 1e-6,
                "expected strong objective <= 9.5, got {obj}"
            );
        }
    }

    #[test]
    fn maximize_sense_optimizes_in_correct_direction() {
        let prob = make_maximize_knapsack();
        let map = identity_map(prob.num_vars());
        let lp = LpProblem::from_mip(&prob, None, None);
        let cfg = LocalMipConfig {
            max_effort: 80_000,
            stall_effort: 20_000,
            budget: Budget::unbounded(),
            seed: 19,
            cutoff_min_obj: None,
        };
        let input = LocalMipInput {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            lp: &lp,
            init_x: None,
            cfg,
        };
        let mut lp_iters = 0u64;
        let res = try_local_mip(&input, None, &mut lp_iters);
        assert!(res.is_some());
        if let Some((obj, sol)) = res {
            assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
            assert!((obj - 18.5).abs() <= 1e-6, "expected max 18.5, got {obj}");
        }
    }

    #[test]
    fn cutoff_improvement_hunts_strictly_better_incumbent() {
        let prob = make_set_cover_knapsack();
        let map = identity_map(prob.num_vars());
        let lp = LpProblem::from_mip(&prob, None, None);
        let start = vec![1.0, 0.0, 1.0, 0.0];
        let cfg = LocalMipConfig {
            max_effort: 100_000,
            stall_effort: 25_000,
            budget: Budget::unbounded(),
            seed: 123,
            cutoff_min_obj: Some(9.0),
        };
        let input = LocalMipInput {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            lp: &lp,
            init_x: Some(&start),
            cfg,
        };
        let mut lp_iters = 0u64;
        let res = try_local_mip(&input, None, &mut lp_iters);
        assert!(res.is_some());
        if let Some((obj, sol)) = res {
            assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
            assert!(
                obj < 9.0 - 1e-6,
                "expected strict improvement < 9.0, got {obj}"
            );
        }
    }

    #[test]
    fn deterministic_repeatability_with_fixed_seed() {
        let prob = make_mixed_int_cont();
        let map = identity_map(prob.num_vars());
        let lp = LpProblem::from_mip(&prob, None, None);
        let run = || {
            let cfg = LocalMipConfig {
                max_effort: 60_000,
                stall_effort: 15_000,
                budget: Budget::unbounded(),
                seed: 2025,
                cutoff_min_obj: None,
            };
            let input = LocalMipInput {
                orig_problem: &prob,
                reduced: &prob,
                map: &map,
                lp: &lp,
                init_x: None,
                cfg,
            };
            let mut iters = 0u64;
            try_local_mip(&input, None, &mut iters)
        };
        let a = run();
        let b = run();
        assert!(a.is_some());
        assert_eq!(
            a.as_ref().map(|(o, _)| o.to_bits()),
            b.as_ref().map(|(o, _)| o.to_bits())
        );
        assert_eq!(
            a.as_ref()
                .map(|(_, s)| s.iter().map(|v| v.to_bits()).collect::<Vec<_>>()),
            b.as_ref()
                .map(|(_, s)| s.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
        );
    }

    #[test]
    fn component_toggle_disables_local_mip_in_full_solve() {
        let prob = make_set_cover_knapsack();
        let toggles = SolverToggles::from_disable_csv("local_mip");
        assert!(toggles.is_ok());
        let Ok(toggles) = toggles else {
            return;
        };
        assert!(!toggles.is_enabled(Component::LocalMip));
        let out = solve_mip(
            &prob,
            &SolveConfig {
                toggles,
                ..SolveConfig::default()
            },
        );
        assert_eq!(out.stats.status, SolveStatus::Optimal);
        assert!(
            !out.stats
                .telemetry
                .heuristics
                .contains_key(Component::LocalMip.as_str()),
            "disabled local_mip should not appear in heuristic telemetry"
        );
    }
}
