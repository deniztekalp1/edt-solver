use crate::budget::Budget;
use crate::lp::{DualSimplexSolver, LpConfig, LpProblem, LpStatus};
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, ObjSense};
use crate::search::heuristics::{polish_reduced_solution, verify_original_solution};
use crate::search::local_mip_model::{
    COEFF_EPS, HALF_ROW_TOL, HalfRowModel, MAX_WEIGHT, SplitMix64, restart_cost_seed,
    restart_random_seed, snap_to_domain, strict_obj_target,
};
use crate::search::local_mip_moves::{breakthrough_move, lift_move, tight_move};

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
