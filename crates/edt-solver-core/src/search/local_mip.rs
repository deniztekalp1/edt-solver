use crate::budget::Budget;
use crate::lp::{DualSimplexSolver, LpProblem, csr_to_csc};
use crate::presolve::PresolveMap;
use crate::problem::MipProblem;
use crate::search::local_model::{
    COEFF_EPS, LpRepairCfg, MAX_VAR_MAG, ProblemView, SparseSet, VerifiedInc, better_scored,
    clamp_bounds, compute_csr_activities, decay_weights_if_over, imp_limit, is_fixed_bound,
    is_int_mask, neumaier_dot, random_in_box, sample_idx, snap_to_domain,
};
use crate::types::SplitMix64;

const REFRESH_INTERVAL: u64 = 100_000;
const WORK_FLUSH_MASK: u64 = 63;
const MAX_LIFTS_PER_VISIT: usize = 256;
const MAX_LP_POLISH_CALLS: u32 = 4;
const ADAPTIVE_EFFORT_MAX_MULT: u64 = 4;
const BMS_OBJ_WINDOW: usize = 1_000;
const BMS_UNSAT_ROWS: usize = 10;
const BMS_UNSAT_OPS: usize = 2_250;
const BMS_SAT_ROWS: usize = 1;
const BMS_SAT_OPS: usize = 80;
const BMS_RANDOM_OPS: usize = 250;
const MAX_ROW_PROBES: usize = 256;
const MAX_LIFT_STEP: f64 = 1e9;
const HALF_ROW_TOL: f64 = 5e-7;
const MAX_WEIGHT: f64 = 1e8;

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
struct EffortTrack {
    move_idx: u64,
    effort: u64,
    effective_max_effort: u64,
    pending_work: u64,
    last_progress_effort: u64,
    min_unsat: usize,
}

#[derive(Debug)]
struct TabuBounds {
    inc: Vec<u64>,
    dec: Vec<u64>,
}

#[derive(Debug)]
struct LocalMipState {
    x: Vec<f64>,
    gap: Vec<f64>,
    cur_obj: f64,
    w: Vec<f64>,
    max_w: f64,
    w_obj: f64,
    unsat: SparseSet,
    tabu: TabuBounds,
    track: EffortTrack,
    obj_bound: Option<f64>,
    rng: SplitMix64,
}

impl LocalMipState {
    fn new(model: &HalfRowModel<'_>, cfg: LocalMipConfig) -> Self {
        Self {
            x: vec![0.0; model.num_cols],
            gap: vec![0.0; model.num_rows],
            cur_obj: model.obj_offset,
            w: vec![1.0; model.num_rows],
            max_w: 1.0,
            w_obj: 1.0,
            unsat: SparseSet::new(model.num_rows),
            tabu: TabuBounds {
                inc: vec![0; model.num_cols],
                dec: vec![0; model.num_cols],
            },
            track: EffortTrack {
                move_idx: 0,
                effort: 0,
                effective_max_effort: cfg.max_effort,
                pending_work: 0,
                last_progress_effort: 0,
                min_unsat: usize::MAX,
            },
            obj_bound: cfg.cutoff_min_obj.map(strict_obj_target),
            rng: SplitMix64::new(cfg.seed),
        }
    }

    #[inline]
    fn charge(&mut self, units: u64) {
        self.track.effort = self.track.effort.saturating_add(units);
        self.track.pending_work = self.track.pending_work.saturating_add(units);
    }

    #[inline]
    fn flush_work(&mut self) {
        if self.track.pending_work > 0 {
            crate::work::add((self.track.pending_work >> 3).max(1));
            self.track.pending_work = 0;
        }
    }

    fn refresh_exact(&mut self, model: &HalfRowModel<'_>) {
        self.unsat.clear();
        let _ = compute_csr_activities(
            &model.mat.csr_starts,
            &model.mat.csr_cols,
            &model.mat.csr_vals,
            &self.x,
            &mut self.gap,
        );
        for (i, g) in self.gap.iter_mut().enumerate() {
            *g -= model.mat.rhs[i];
            if *g > HALF_ROW_TOL {
                self.unsat.set(i, true);
            }
        }
        if let Some(obj) = neumaier_dot(model.obj_offset, model.obj_cost, None, &self.x) {
            self.cur_obj = obj;
        }
        self.charge((model.mat.csr_vals.len() + model.num_cols).max(1) as u64);
    }

    fn apply_move(&mut self, model: &HalfRowModel<'_>, j: usize, new_val: f64) {
        let delta = new_val - self.x[j];
        if delta.abs() <= COEFF_EPS {
            return;
        }
        self.x[j] = new_val;
        self.cur_obj += model.obj_cost[j] * delta;
        let (s, e) = (model.mat.csc_starts[j], model.mat.csc_starts[j + 1]);
        for pos in s..e {
            let row = model.mat.csc_rows[pos];
            self.gap[row] += model.mat.csc_vals[pos] * delta;
            self.unsat.set(row, self.gap[row] > HALF_ROW_TOL);
        }
        self.track.move_idx += 1;
        let expire = self.track.move_idx + 4 + (self.rng.next_u64() % 7);
        if delta > 0.0 {
            self.tabu.dec[j] = expire;
        } else {
            self.tabu.inc[j] = expire;
        }
        self.charge((e - s).max(1) as u64);
    }

    fn bump_weights(&mut self) {
        for &row in &self.unsat.items {
            self.w[row] += 1.0;
            self.max_w = self.max_w.max(self.w[row]);
        }
        if self.obj_bound.is_some_and(|b| self.cur_obj > b) {
            self.w_obj += 1.0;
            self.max_w = self.max_w.max(self.w_obj);
        }
        if self.max_w > MAX_WEIGHT {
            self.decay_weights();
        }
        self.charge(self.unsat.items.len().max(1) as u64);
    }

    fn decay_weights(&mut self) {
        self.max_w = f64::INFINITY;
        decay_weights_if_over(&mut self.w, &mut self.max_w, 0.0, 1.0);
        self.w_obj = (self.w_obj * 0.5).max(1.0);
        self.max_w = self.max_w.max(self.w_obj);
    }

    fn init_assignment(
        &mut self,
        model: &HalfRowModel<'_>,
        init_x: Option<&[f64]>,
        restart_idx: u32,
    ) {
        let init_slice = init_x.filter(|s| s.len() >= model.num_cols);
        for j in 0..model.num_cols {
            let (l, u, init_j) = (model.lb[j], model.ub[j], init_slice.map_or(0.0, |s| s[j]));
            let base = if restart_idx == 0 {
                init_j
            } else if restart_idx % 2 == 1 {
                if self.rng.gen_range(4) == 0
                    && let Some(r) = random_in_box(l, u, 1e6, &mut self.rng)
                {
                    r
                } else if model.obj_cost[j] > COEFF_EPS && l.is_finite() {
                    l
                } else if model.obj_cost[j] < -COEFF_EPS && u.is_finite() {
                    u
                } else {
                    0.0
                }
            } else {
                random_in_box(l, u, 1e6, &mut self.rng).unwrap_or(init_j)
            };
            self.x[j] = snap_to_domain(base, l, u, model.is_int[j]);
        }
        self.tabu.inc.fill(0);
        self.tabu.dec.fill(0);
        if restart_idx > 0 {
            self.decay_weights();
        }
        (self.track.min_unsat, self.track.last_progress_effort) = (usize::MAX, self.track.effort);
        self.refresh_exact(model);
    }
}

#[inline]
fn effort_pair(
    num_rows: usize,
    num_int: usize,
    nnz: usize,
    max_spec: (u64, u64, u64),
    stall_spec: (u64, u64, u64),
) -> (u64, u64) {
    let (ms, ss) = if num_int < 100 && num_rows < 30 {
        ((100, 15_000, 120_000), (3, 5_000, u64::MAX))
    } else {
        (max_spec, stall_spec)
    };
    let max_e = (nnz.max(1) as u64).saturating_mul(ms.0).clamp(ms.1, ms.2);
    (max_e, (max_e / ss.0).clamp(ss.1, ss.2))
}

#[must_use]
pub(crate) fn pre_lp_local_mip_efforts(num_rows: usize, num_int: usize, nnz: usize) -> (u64, u64) {
    effort_pair(
        num_rows,
        num_int,
        nnz,
        (600, 5_000_000, 120_000_000),
        (5, 500_000, 15_000_000),
    )
}

#[must_use]
pub(crate) fn post_lp_local_mip_efforts(
    num_rows: usize,
    num_int: usize,
    nnz: usize,
    has_inc: bool,
) -> (u64, u64) {
    let (ms, ss) = if has_inc {
        ((200, 2_000_000, 25_000_000), (4, 400_000, 5_000_000))
    } else {
        ((1_200, 8_000_000, 180_000_000), (6, 1_000_000, 20_000_000))
    };
    effort_pair(num_rows, num_int, nnz, ms, ss)
}

#[inline]
fn extend_effort_cap(effective_max_effort: u64, base_max_effort: u64) -> u64 {
    let cap = base_max_effort.saturating_mul(ADAPTIVE_EFFORT_MAX_MULT);
    let step = (base_max_effort / 2).max(1);
    effective_max_effort.saturating_add(step).min(cap)
}

fn record_incumbent(
    st: &mut LocalMipState,
    best: &mut Option<VerifiedInc>,
    best_min_obj: &mut Option<f64>,
    inc: VerifiedInc,
) {
    *best_min_obj = Some(inc.min_obj);
    st.obj_bound = Some(strict_obj_target(inc.min_obj));
    st.track.last_progress_effort = st.track.effort;
    *best = Some(inc);
}

fn handle_feasible_visit(
    input: &LocalMipInput<'_>,
    model: &HalfRowModel<'_>,
    st: &mut LocalMipState,
    best: &mut Option<VerifiedInc>,
    best_min_obj: &mut Option<f64>,
    lp_polish_state: (&mut Option<&mut DualSimplexSolver>, &mut u32, &mut u64),
) -> bool {
    let (lp_solver, lp_polish_calls, lp_iters) = lp_polish_state;
    if st.track.move_idx > 0 {
        st.refresh_exact(model);
        if !st.unsat.items.is_empty() {
            return false;
        }
    }
    let mut lifted = false;
    for _ in 0..MAX_LIFTS_PER_VISIT {
        if st.track.effort >= st.track.effective_max_effort
            || input.cfg.budget.is_time_exceeded()
            || !lift_move(model, st)
        {
            break;
        }
        lifted = true;
    }
    if lifted {
        st.refresh_exact(model);
        if !st.unsat.items.is_empty() {
            return false;
        }
    }
    let view = ProblemView {
        orig_problem: input.orig_problem,
        reduced: input.reduced,
        map: input.map,
    };
    let mut verified_any = false;
    if let Some(inc) = view.verify_reduced(&st.x, imp_limit(*best_min_obj, true)) {
        record_incumbent(st, best, best_min_obj, inc);
        verified_any = true;
    }
    if model.has_continuous
        && input.lp.num_rows <= 15_000
        && *lp_polish_calls < MAX_LP_POLISH_CALLS
        && let Some(solver) = lp_solver.as_deref_mut()
    {
        *lp_polish_calls += 1;
        let cfg = LpRepairCfg {
            budget: input.cfg.budget,
            seed: input
                .cfg
                .seed
                .wrapping_add(u64::from(*lp_polish_calls) * 97),
            max_iters_cap: 5_000,
            dual_obj_cutoff: None,
            min_obj_limit: imp_limit(*best_min_obj, true),
        };
        if let Some(sol) = view.solve_lp_repair(
            solver,
            (model.lb, model.ub),
            Some(&st.x),
            None,
            cfg,
            lp_iters,
        ) {
            record_incumbent(st, best, best_min_obj, sol.inc);
            st.x = sol.primal;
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
    let mut st = LocalMipState::new(&model, cfg);
    let (mut best, mut best_min_obj) = (None, cfg.cutoff_min_obj);
    let (mut lp_polish_calls, mut restart_idx, mut false_feas_strikes) = (0u32, 0u32, 0u32);
    let stall_limit = cfg.stall_effort.max(1);

    st.init_assignment(&model, input.init_x, restart_idx);

    while st.track.effort < st.track.effective_max_effort {
        if (st.track.move_idx & WORK_FLUSH_MASK) == 0 {
            st.flush_work();
            if cfg.budget.is_time_exceeded() {
                break;
            }
        }
        if st.track.move_idx > 0 && st.track.move_idx.is_multiple_of(REFRESH_INTERVAL) {
            st.refresh_exact(&model);
        }

        let need_restart = if st.unsat.items.is_empty() {
            let verified = handle_feasible_visit(
                input,
                &model,
                &mut st,
                &mut best,
                &mut best_min_obj,
                (&mut lp_solver, &mut lp_polish_calls, lp_iters),
            );
            if !st.unsat.items.is_empty() {
                continue;
            }
            if model.obj_vars.is_empty() && best.is_some() {
                break;
            }
            if verified {
                st.track.effective_max_effort =
                    extend_effort_cap(st.track.effective_max_effort, cfg.max_effort);
                false_feas_strikes = 0;
            } else {
                false_feas_strikes += 1;
            }
            let stuck = false_feas_strikes >= 4 || !breakthrough_move(&model, &mut st);
            if stuck {
                false_feas_strikes = 0;
            }
            stuck
        } else {
            if st.unsat.items.len() < st.track.min_unsat {
                (st.track.min_unsat, st.track.last_progress_effort) =
                    (st.unsat.items.len(), st.track.effort);
            }
            st.track
                .effort
                .saturating_sub(st.track.last_progress_effort)
                >= stall_limit
                || !tight_move(&model, &mut st)
        };
        if need_restart {
            restart_idx += 1;
            if restart_idx >= if best.is_some() { 3 } else { 8 } {
                break;
            }
            st.init_assignment(&model, input.init_x, restart_idx);
        }
    }

    st.flush_work();
    best.map(|inc| (inc.orig_obj, inc.orig_sol))
}

#[derive(Debug, Clone, Copy)]
struct MoveEval {
    hard_score: f64,
    obj_tie: f64,
    achieves_feas: bool,
}

#[inline]
fn is_tabu(st: &LocalMipState, j: usize, delta: f64) -> bool {
    st.track.move_idx
        < if delta > 0.0 {
            st.tabu.inc[j]
        } else {
            st.tabu.dec[j]
        }
}

#[inline]
fn propose_tight_val(
    model: &HalfRowModel<'_>,
    x_j: f64,
    gap_i: f64,
    a_ij: f64,
    j: usize,
) -> Option<f64> {
    if a_ij.abs() <= COEFF_EPS || model.is_fixed[j] {
        return None;
    }
    let raw = x_j - gap_i / a_ij;
    let target = if !model.is_int[j] {
        raw
    } else if a_ij > 0.0 {
        raw.floor()
    } else {
        raw.ceil()
    };
    let val = clamp_bounds(target, model.lb[j], model.ub[j]);
    (raw.is_finite()
        && val.is_finite()
        && val.abs() <= MAX_VAR_MAG
        && (val - x_j).abs() > COEFF_EPS)
        .then_some(val)
}

fn eval_move_score(
    model: &HalfRowModel<'_>,
    st: &mut LocalMipState,
    j: usize,
    new_val: f64,
) -> MoveEval {
    let delta = new_val - st.x[j];
    let (s, e) = (model.mat.csc_starts[j], model.mat.csc_starts[j + 1]);
    let (mut hard, mut made, mut broke) = (0.0_f64, 0usize, 0usize);

    for pos in s..e {
        let row = model.mat.csc_rows[pos];
        let old_g = st.gap[row];
        let new_g = old_g + model.mat.csc_vals[pos] * delta;
        match (old_g <= HALF_ROW_TOL, new_g <= HALF_ROW_TOL) {
            (false, true) => {
                hard += st.w[row];
                made += 1;
            }
            (true, false) => {
                hard -= st.w[row];
                broke += 1;
            }
            (false, false) if (old_g - new_g).abs() > COEFF_EPS => {
                hard += 0.25
                    * st.w[row]
                    * ((old_g - new_g) / old_g.max(new_g).max(1e-9)).clamp(-1.0, 1.0);
            }
            (true, true) | (false, false) => {}
        }
    }

    let delta_obj = model.obj_cost[j] * delta;
    if let Some(bound) = st.obj_bound {
        match (st.cur_obj <= bound, st.cur_obj + delta_obj <= bound) {
            (false, true) => hard += st.w_obj,
            (true, false) => hard -= st.w_obj,
            (false, false) if delta_obj < -COEFF_EPS => {
                hard += 0.1 * st.w_obj * ((-delta_obj) / (st.cur_obj - bound).max(1e-9)).min(1.0);
            }
            (true, true) | (false, false) => {}
        }
    }

    st.charge((e - s).max(1) as u64);
    MoveEval {
        hard_score: hard,
        obj_tie: -delta_obj / model.obj_max_abs,
        achieves_feas: broke == 0 && made >= st.unsat.items.len(),
    }
}

#[inline]
fn is_better_candidate(cand: (usize, MoveEval), cur: Option<(usize, f64, MoveEval)>) -> bool {
    let (j, ev) = cand;
    cur.is_none_or(|(bj, _, bev)| {
        let tol = 1e-9 * ev.hard_score.abs().max(bev.hard_score.abs()).max(1.0);
        better_scored(
            ev.hard_score,
            ev.obj_tie,
            j,
            (bev.hard_score, bev.obj_tie, bj),
            tol,
        )
    })
}

fn lift_move(model: &HalfRowModel<'_>, st: &mut LocalMipState) -> bool {
    let n_obj = model.obj_vars.len();
    let mut best: ScoredStep = None;
    for idx in 0..n_obj.min(BMS_OBJ_WINDOW) {
        let col = model.obj_vars[sample_idx(n_obj, BMS_OBJ_WINDOW, idx, &mut st.rng)];
        let (cost, xj) = (model.obj_cost[col], st.x[col]);
        let inc = cost < 0.0;
        let mut limit = (if inc {
            model.ub[col] - xj
        } else {
            xj - model.lb[col]
        })
        .min(MAX_LIFT_STEP);
        if !limit.is_finite() || limit <= 1e-9 {
            continue;
        }
        let (s, e) = (model.mat.csc_starts[col], model.mat.csc_starts[col + 1]);
        for pos in s..e {
            let coeff = if inc {
                model.mat.csc_vals[pos]
            } else {
                -model.mat.csc_vals[pos]
            };
            if coeff > COEFF_EPS {
                limit = limit.min((-st.gap[model.mat.csc_rows[pos]]).max(0.0) / coeff);
                if limit <= 1e-9 {
                    break;
                }
            }
        }
        st.charge((e - s).max(1) as u64);
        if model.is_int[col] {
            limit = limit.floor();
        }
        let new_val = clamp_bounds(
            xj + if inc { limit } else { -limit },
            model.lb[col],
            model.ub[col],
        );
        let gain = -cost * (new_val - xj);
        if limit > 1e-9
            && new_val.is_finite()
            && new_val.abs() <= MAX_VAR_MAG
            && gain > 1e-9
            && best.is_none_or(|(bj, _, bg)| better_scored(gain, 0.0, col, (bg, 0.0, bj), 1e-9))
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
    model: &HalfRowModel<'_>,
    j: usize,
    xj: f64,
    cur_obj: f64,
    target_obj: f64,
) -> Option<f64> {
    let c = model.obj_cost[j];
    let inc = c < 0.0;
    let dir = if inc { 1.0 } else { -1.0 };
    let raw_step = if cur_obj > target_obj {
        (target_obj - cur_obj) / c
    } else {
        dir
    };
    let step = if model.is_int[j] {
        if inc {
            raw_step.ceil().max(1.0)
        } else {
            raw_step.floor().min(-1.0)
        }
    } else if raw_step.is_finite() && raw_step.abs() > 1e-9 {
        raw_step.clamp(-MAX_LIFT_STEP, MAX_LIFT_STEP)
    } else {
        dir
    };
    let mut cand = clamp_bounds(xj + step, model.lb[j], model.ub[j]);
    if model.is_int[j] && (cand - xj).abs() <= 1e-9 {
        cand = clamp_bounds(xj + dir, model.lb[j], model.ub[j]);
    }
    (cand.is_finite()
        && cand.abs() <= MAX_VAR_MAG
        && (cand - xj).abs() > COEFF_EPS
        && -c * (cand - xj) > COEFF_EPS)
        .then_some(cand)
}

type ScoredStep = Option<(usize, f64, f64)>;

fn breakthrough_move(model: &HalfRowModel<'_>, st: &mut LocalMipState) -> bool {
    let n_obj = model.obj_vars.len();
    if n_obj == 0 {
        return false;
    }
    let target_obj = st
        .obj_bound
        .unwrap_or_else(|| strict_obj_target(st.cur_obj))
        .min(strict_obj_target(st.cur_obj));
    st.obj_bound = Some(target_obj);

    let (mut best_nt, mut best_any): (ScoredStep, ScoredStep) = (None, None);
    for idx in 0..n_obj.min(BMS_OBJ_WINDOW) {
        let j = model.obj_vars[sample_idx(n_obj, BMS_OBJ_WINDOW, idx, &mut st.rng)];
        let xj = st.x[j];
        let Some(new_val) = propose_breakthrough_val(model, j, xj, st.cur_obj, target_obj) else {
            continue;
        };
        let delta = new_val - xj;
        let (s, e) = (model.mat.csc_starts[j], model.mat.csc_starts[j + 1]);
        let break_pen: f64 = (s..e)
            .filter_map(|pos| {
                let row = model.mat.csc_rows[pos];
                (st.gap[row] + model.mat.csc_vals[pos] * delta > HALF_ROW_TOL).then_some(st.w[row])
            })
            .sum();
        st.charge((e - s).max(1) as u64);
        let score = ((-model.obj_cost[j] * delta) / model.obj_max_abs) / (1.0 + break_pen);
        let upd = |slot: &mut ScoredStep| {
            if slot.is_none_or(|(bj, _, bs)| better_scored(score, 0.0, j, (bs, 0.0, bj), COEFF_EPS))
            {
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

fn scan_row_moves(
    model: &HalfRowModel<'_>,
    st: &mut LocalMipState,
    row: usize,
    max_probes: usize,
    op_budget: &mut usize,
    best_primary: &mut Option<(usize, f64, MoveEval)>,
    mut best_fallback: Option<&mut Option<(usize, f64, MoveEval)>>,
) {
    let (s, e) = (model.mat.csr_starts[row], model.mat.csr_starts[row + 1]);
    let rlen = e - s;
    let probes = rlen.min(max_probes).min(*op_budget);
    let gap_i = st.gap[row];
    for k in 0..probes {
        let pos = s + sample_idx(rlen, probes, k, &mut st.rng);
        let (j, a) = (model.mat.csr_cols[pos], model.mat.csr_vals[pos]);
        let Some(new_val) = propose_tight_val(model, st.x[j], gap_i, a, j) else {
            continue;
        };
        *op_budget = op_budget.saturating_sub(1);
        let ev = eval_move_score(model, st, j, new_val);
        if (!is_tabu(st, j, new_val - st.x[j]) || (best_fallback.is_none() && ev.achieves_feas))
            && is_better_candidate((j, ev), *best_primary)
        {
            *best_primary = Some((j, new_val, ev));
        }
        if let Some(fb) = best_fallback.as_deref_mut()
            && is_better_candidate((j, ev), *fb)
        {
            *fb = Some((j, new_val, ev));
        }
        if *op_budget == 0 {
            break;
        }
    }
}

fn tight_move(model: &HalfRowModel<'_>, st: &mut LocalMipState) -> bool {
    let n_unsat = st.unsat.items.len();
    let (mut ops, mut best) = (BMS_UNSAT_OPS, None);
    for idx in 0..n_unsat.min(BMS_UNSAT_ROWS) {
        if ops == 0 {
            break;
        }
        let row = st.unsat.items[sample_idx(n_unsat, BMS_UNSAT_ROWS, idx, &mut st.rng)];
        scan_row_moves(model, st, row, MAX_ROW_PROBES, &mut ops, &mut best, None);
    }
    let mut mv = best
        .filter(|(_, _, ev)| ev.hard_score > 1e-9 || (ev.achieves_feas && ev.hard_score >= -1e-9))
        .map(|(j, v, _)| (j, v));
    if mv.is_none() && model.num_rows > n_unsat {
        let (mut s_ops, mut found, mut s_best) = (BMS_SAT_OPS, 0usize, None);
        for _ in 0..8 {
            if found >= BMS_SAT_ROWS || s_ops == 0 {
                break;
            }
            let row = st.rng.gen_range(model.num_rows);
            if st.gap[row] <= HALF_ROW_TOL {
                found += 1;
                scan_row_moves(
                    model,
                    st,
                    row,
                    MAX_ROW_PROBES,
                    &mut s_ops,
                    &mut s_best,
                    None,
                );
            }
        }
        mv = s_best
            .filter(|(_, _, ev)| ev.hard_score > 1e-9)
            .map(|(j, v, _)| (j, v));
    }
    if mv.is_none() {
        st.bump_weights();
        let (mut r_ops, mut best_nt, mut best_any) = (BMS_RANDOM_OPS, None, None);
        for _ in 0..n_unsat.min(6) {
            if r_ops == 0 {
                break;
            }
            let row = st.unsat.items[st.rng.gen_range(n_unsat)];
            scan_row_moves(
                model,
                st,
                row,
                64,
                &mut r_ops,
                &mut best_nt,
                Some(&mut best_any),
            );
        }
        mv = best_nt.or(best_any).map(|(j, v, _)| (j, v));
    }
    if let Some((j, val)) = mv {
        st.apply_move(model, j, val);
        return true;
    }
    false
}

#[derive(Debug)]
struct HalfRowMatrix {
    rhs: Vec<f64>,
    csr_starts: Vec<usize>,
    csr_cols: Vec<usize>,
    csr_vals: Vec<f64>,
    csc_starts: Vec<usize>,
    csc_rows: Vec<usize>,
    csc_vals: Vec<f64>,
}

#[derive(Debug)]
struct HalfRowModel<'a> {
    num_cols: usize,
    num_rows: usize,
    lb: &'a [f64],
    ub: &'a [f64],
    is_int: Vec<bool>,
    is_fixed: Vec<bool>,
    has_continuous: bool,
    obj_cost: &'a [f64],
    obj_offset: f64,
    obj_max_abs: f64,
    obj_vars: Vec<usize>,
    mat: HalfRowMatrix,
}

impl<'a> HalfRowModel<'a> {
    fn from_lp(reduced: &MipProblem, lp: &'a LpProblem) -> Option<Self> {
        let num_cols = lp.num_cols;
        if num_cols == 0 || lp.num_rows == 0 || reduced.num_vars() != num_cols {
            return None;
        }
        let (is_int, has_continuous) = is_int_mask(reduced);
        let (mut is_fixed, mut obj_vars, mut obj_max_abs) =
            (Vec::with_capacity(num_cols), Vec::new(), 1.0_f64);
        for j in 0..num_cols {
            let (l, u, c) = (lp.col_lb[j], lp.col_ub[j], lp.obj[j]);
            if l.is_finite() && u.is_finite() && l > u + 1e-9 {
                return None;
            }
            let fixed_j = is_fixed_bound(l, u, COEFF_EPS);
            obj_max_abs = obj_max_abs.max(c.abs());
            if !fixed_j && c.abs() > COEFF_EPS {
                obj_vars.push(j);
            }
            is_fixed.push(fixed_j);
        }

        let (mut rhs, mut csr_starts) = (Vec::with_capacity(lp.num_rows * 2), vec![0usize]);
        let (mut csr_cols, mut csr_vals) = (
            Vec::with_capacity(lp.row_vals.len() * 2),
            Vec::with_capacity(lp.row_vals.len() * 2),
        );
        for r in 0..lp.num_rows {
            let (s, e) = (lp.row_starts[r], lp.row_starts[r + 1]);
            for (sign, bound) in [(1.0, lp.row_rhs[r]), (-1.0, -lp.row_lhs[r])] {
                if s >= e || !bound.is_finite() {
                    continue;
                }
                let before = csr_cols.len();
                for pos in s..e {
                    let coeff = sign * lp.row_vals[pos];
                    if coeff.abs() > COEFF_EPS {
                        csr_cols.push(lp.row_cols[pos]);
                        csr_vals.push(coeff);
                    }
                }
                if csr_cols.len() > before {
                    rhs.push(bound);
                    csr_starts.push(csr_cols.len());
                }
            }
        }

        let num_rows = rhs.len();
        if num_rows == 0 {
            return None;
        }
        let (csc_starts, csc_rows, csc_vals) =
            csr_to_csc(num_rows, num_cols, &csr_starts, &csr_cols, &csr_vals);

        Some(Self {
            num_cols,
            num_rows,
            lb: &lp.col_lb,
            ub: &lp.col_ub,
            is_int,
            is_fixed,
            has_continuous,
            obj_cost: &lp.obj,
            obj_offset: lp.min_obj_offset,
            obj_max_abs,
            obj_vars,
            mat: HalfRowMatrix {
                rhs,
                csr_starts,
                csr_cols,
                csr_vals,
                csc_starts,
                csc_rows,
                csc_vals,
            },
        })
    }
}

#[inline]
fn strict_obj_target(min_obj: f64) -> f64 {
    min_obj - 1e-5 * (1.0 + min_obj.abs())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::problem::{ConstraintRow, ObjSense, RowSense, VarType, Variable};
    use crate::search::heuristics::verify_original_solution;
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

    fn make_multi_pair_descent(num_pairs: usize) -> MipProblem {
        let mut vars = Vec::with_capacity(num_pairs * 2);
        let mut rows = Vec::with_capacity(num_pairs);
        for k in 0..num_pairs {
            vars.push(Variable {
                name: format!("a{k}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 10.0,
            });
            vars.push(Variable {
                name: format!("b{k}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 1.0,
            });
            rows.push(ConstraintRow {
                name: format!("cov{k}"),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx((2 * k) as u32), ColIdx((2 * k + 1) as u32)],
                vals: vec![1.0, 1.0],
            });
        }
        MipProblem::new(
            "lmip_pair_descent".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn adaptive_effort_extension_descends_beyond_base_cap() {
        let num_pairs = 12;
        let prob = make_multi_pair_descent(num_pairs);
        let map = identity_map(prob.num_vars());
        let lp = LpProblem::from_mip(&prob, None, None);

        let mut subopt = vec![0.0; num_pairs * 2];
        for k in 0..num_pairs {
            subopt[2 * k] = 1.0;
        }
        assert_eq!(verify_original_solution(&prob, &subopt), Some(120.0));

        let base_effort = 350u64;
        let descend_input = LocalMipInput {
            orig_problem: &prob,
            reduced: &prob,
            map: &map,
            lp: &lp,
            init_x: Some(&subopt),
            cfg: LocalMipConfig {
                max_effort: base_effort,
                stall_effort: 200,
                budget: Budget::unbounded(),
                seed: 314,
                cutoff_min_obj: Some(120.0),
            },
        };
        let mut iters = 0u64;
        let (res, descent_work) = {
            let _session = crate::work::WorkSession::new(None);
            let w0 = crate::work::current();
            let out = try_local_mip(&descend_input, None, &mut iters);
            (out, crate::work::current().saturating_sub(w0))
        };
        assert!(res.is_some());
        assert!(
            descent_work > base_effort / 8,
            "actively descending run should extend past base max_effort (work={descent_work}, base_work={})",
            base_effort / 8
        );
        if let Some((obj, sol)) = res {
            assert_eq!(verify_original_solution(&prob, &sol), Some(obj));
            assert!(
                obj < 100.0,
                "expected multi-step descent < 100.0, got {obj}"
            );
        }
    }

    #[test]
    fn adaptive_effort_extension_stops_promptly_on_infeasible_stall() {
        let unsat_prob = MipProblem::new(
            "lmip_unsat_stall".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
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
            ],
            vec![
                ConstraintRow {
                    name: "ge".to_string(),
                    sense: RowSense::Ge,
                    lhs: 2.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "le".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
            ],
        );
        let unsat_map = identity_map(2);
        let unsat_lp = LpProblem::from_mip(&unsat_prob, None, None);
        let stall_input = LocalMipInput {
            orig_problem: &unsat_prob,
            reduced: &unsat_prob,
            map: &unsat_map,
            lp: &unsat_lp,
            init_x: None,
            cfg: LocalMipConfig {
                max_effort: 50_000,
                stall_effort: 150,
                budget: Budget::unbounded(),
                seed: 314,
                cutoff_min_obj: None,
            },
        };
        let mut iters = 0u64;
        let (stall_res, stall_work) = {
            let _session = crate::work::WorkSession::new(None);
            let w0 = crate::work::current();
            let out = try_local_mip(&stall_input, None, &mut iters);
            (out, crate::work::current().saturating_sub(w0))
        };
        assert!(stall_res.is_none());
        assert!(
            stall_work < 1_000,
            "stalling run should stop promptly without burning max_effort (work={stall_work})"
        );
    }
}
