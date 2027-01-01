//! Sparse Revised Dual Simplex LP solver.
//!
//! Features:
//! - Exact Dual Phase I via auxiliary bounded box (zero Big-M constants, handles free/unbounded vars).
//! - Dual Phase II with Dual Steepest-Edge (DSE) pricing, Harris two-pass ratio test, and
//!   Bound-Flipping Ratio Test (BFRT).
//! - Hyper-sparse BTRAN + row-wise CSR pricing for fast iterations on sparse MIPLIB instances.
//! - Exact power-of-two Ruiz equilibration scaling (zero mantissa rounding error).
//! - Deterministic cost perturbation anti-cycling with mandatory unperturbed cleanup.
//! - Neumaier-Shcherbina safe dual bounding on the unscaled, unperturbed problem.
//! - Full basis warm-starting for child B&B nodes and cutting-plane rounds.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::budget::{Budget, Timer};
use crate::lp::dual_feas::{Progress, ProgressGuard, carried_nonbasic_status};
use crate::lp::farkas_cert::{FarkasScratch, try_certify_farkas_infeasible};
use crate::lp::leaving_row::{InfeasRowTracker, LeavingRowChoice};
use crate::lp::lu::{BasisFactor, SparseVec};
use crate::lp::model::{ScaledLpModel, scale_bound};
use crate::lp::ratio_test::{MoveDir, RatioCandidate, RatioTestChoice};
use crate::lp::safe_dual::{
    RecoverBasis, SafeDualInput, SafeDualScratch, eval_unscaled_rc_and_safe_dual_into,
    try_recover_safe_dual_into,
};
use crate::lp::sift::{ColdStartBasisPolicy, PrimalDevexOutcome, SiftState};
use crate::lp::{
    Basis, LpConfig, LpProblem, LpSolution, LpStatus, SolverTelemetryAcc, VarStatus, VarStatusKind,
    clamp_row_dual, compute_safe_dual_bound, default_nonbasic_status,
};
use crate::problem::ObjSense;
use crate::stats::LpTelemetry;
use crate::types::ExactLpDual;

pub(super) const PIVOT_TOL: f64 = 1e-9;
const STALL_PERTURB_THRESHOLD: u64 = 40;
const MAX_REFACTOR_FREQ: usize = 240;
pub(super) const MAX_CLEAN_PRIMAL_RESIDUAL: f64 = 1e-7;

#[inline]
pub(super) const fn factor_reuse_eta_cap(refactor_freq: usize) -> usize {
    (refactor_freq * 3) / 4
}

/// Persistent stateful Revised Dual Simplex LP solver.
///
/// Shares immutable Ruiz-scaled CSC/CSR problem data via `Arc<ScaledLpModel>` and
/// reuses private scratch buffers and live LU basis factorizations across B&B nodes,
/// strong-branching probes, diving steps, and polishing solves.
#[derive(Debug, Clone)]
pub struct DualSimplexSolver {
    pub(super) model: Arc<ScaledLpModel>,

    // Active unscaled structural bounds for the current solve (updated per node/probe).
    pub(super) cur_col_lb: Vec<f64>,
    pub(super) cur_col_ub: Vec<f64>,

    // Working scaled bounds/costs for `num_total = n + m`.
    pub(super) cost_dirty: bool,
    pub(super) lb: Vec<f64>,
    pub(super) ub: Vec<f64>,
    pub(super) cost: Vec<f64>,
    pub(super) max_abs_cost: f64,

    // Active basis and primal/dual state.
    pub(super) basic_vars: Vec<usize>,
    pub(super) basic_lb: Vec<f64>,
    pub(super) basic_ub: Vec<f64>,
    pub(super) var_status: Vec<VarStatus>,
    pub(super) move_dir: Vec<MoveDir>,
    pub(super) x_basic: Vec<f64>,
    pub(super) dual_y: Vec<f64>,
    pub(super) reduced_costs: Vec<f64>,
    pub(super) dse_weights: Vec<f64>,
    pub(super) factor_valid: bool,

    // Basis factorization and reusable scratch buffers.
    pub(super) factor: BasisFactor,
    farkas_scratch: FarkasScratch,
    safe_dual_scratch: SafeDualScratch,
    in_phase_i: bool,
    pub(super) rho: SparseVec,
    rho_pairs: Vec<(usize, f64)>,
    pub(super) col_entries: Vec<(usize, f64)>,
    pub(super) alpha_q: SparseVec,
    pub(super) tau: SparseVec,
    pub(super) tau_dense: Vec<f64>,
    pub(super) tau_at_alpha: Vec<f64>,
    pub(super) flip_rhs: Vec<f64>,
    flip_deltas: Vec<(usize, f64)>,
    flip_sparse_rhs: Vec<(usize, f64)>,
    flip_out: SparseVec,
    pub(super) row_alpha_vals: Vec<f64>,
    pub(super) row_alpha_idx: Vec<usize>,
    pub(super) row_alpha_mark: Vec<u32>,
    pub(super) row_alpha_stamp: u32,
    pub(super) candidates: Vec<RatioCandidate>,
    pub(super) cand_heap: Vec<RatioCandidate>,
    pub(super) flips_buf: Vec<usize>,

    pub(super) infeas: InfeasRowTracker,
    pub(super) sift: SiftState,

    // Per-solve anti-cycling / telemetry state.
    pub(super) iters: u64,
    pub(super) sample_counter: u64,
    pub(super) rng_state: u64,
    pub(super) budget: Budget,
    pub(super) config: LpConfig,
    pub(super) last_farkas_ray: Option<Vec<(usize, f64)>>,
    pub(super) solve_telemetry: LpTelemetry,
    pub(super) accum_telemetry: SolverTelemetryAcc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum RefactorCause {
    BasisChange = 0,
    UpdateLimit = 1,
    Numerical = 2,
    Certificate = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PhaseResult {
    Optimal,
    Infeasible,
    DualCutoff,
    IterationLimit,
    TimeLimit,
    NumericalError,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SafeDualMode {
    Skip,
    CurrentBasis,
    AllowRefactor,
    RecoverBeforeRefactor,
}

/// Entry point for a one-shot Revised Dual Simplex LP solve.
#[must_use]
pub fn solve_dual_simplex(
    lp: &LpProblem,
    initial_basis: Option<&Basis>,
    config: &LpConfig,
) -> LpSolution {
    let n = lp.num_cols;
    let m = lp.num_rows;

    if lp.trivially_infeasible
        || has_infeasible_bounds_slices(&lp.col_lb, &lp.col_ub, &lp.row_lhs, &lp.row_rhs)
    {
        let basis = initial_basis
            .cloned()
            .unwrap_or_else(|| Basis::all_logical(n, m, &lp.col_lb, &lp.col_ub, &lp.obj));
        return LpSolution::trivially_infeasible(n, m, basis);
    }

    if m == 0 {
        return solve_zero_row_from_slices(
            lp.orig_sense,
            lp.min_obj_offset,
            &lp.col_lb,
            &lp.col_ub,
            &lp.obj,
        );
    }

    let mut solver = DualSimplexSolver::new(lp, config.use_scaling);
    solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, initial_basis, config)
}

pub(super) fn has_infeasible_bounds_slices(
    col_lb: &[f64],
    col_ub: &[f64],
    row_lhs: &[f64],
    row_rhs: &[f64],
) -> bool {
    for (&l, &u) in col_lb.iter().zip(col_ub.iter()) {
        if l > u + 1e-9 {
            return true;
        }
    }
    for (&l, &r) in row_lhs.iter().zip(row_rhs.iter()) {
        if l > r + 1e-9 {
            return true;
        }
    }
    false
}

pub(super) const fn to_orig_obj_sense(orig_sense: ObjSense, min_obj: f64) -> f64 {
    match orig_sense {
        ObjSense::Minimize => min_obj,
        ObjSense::Maximize => -min_obj,
    }
}

fn solve_zero_row_from_slices(
    orig_sense: ObjSense,
    min_obj_offset: f64,
    col_lb: &[f64],
    col_ub: &[f64],
    obj: &[f64],
) -> LpSolution {
    let n = obj.len();
    let mut primal = vec![0.0; n];
    let mut var_status = Vec::with_capacity(n);
    let mut min_obj = min_obj_offset;

    for j in 0..n {
        let l = col_lb[j];
        let u = col_ub[j];
        let c = obj[j];
        if c > 0.0 {
            if !l.is_finite() {
                return LpSolution::zero_row_unbounded(orig_sense, primal, obj);
            }
            primal[j] = l;
            var_status.push(if (u - l).abs() <= 1e-12 {
                VarStatus::FIXED
            } else {
                VarStatus::AT_LOWER
            });
            min_obj += c * l;
        } else if c < 0.0 {
            if !u.is_finite() {
                return LpSolution::zero_row_unbounded(orig_sense, primal, obj);
            }
            primal[j] = u;
            var_status.push(if (u - l).abs() <= 1e-12 {
                VarStatus::FIXED
            } else {
                VarStatus::AT_UPPER
            });
            min_obj += c * u;
        } else if l.is_finite() {
            primal[j] = l;
            var_status.push(if (u - l).abs() <= 1e-12 {
                VarStatus::FIXED
            } else {
                VarStatus::AT_LOWER
            });
        } else if u.is_finite() {
            primal[j] = u;
            var_status.push(VarStatus::AT_UPPER);
        } else {
            primal[j] = 0.0;
            var_status.push(VarStatus::ZERO);
        }
    }

    let orig_obj = to_orig_obj_sense(orig_sense, min_obj);
    let safe_dual_bound =
        compute_safe_dual_bound(min_obj_offset, (col_lb, col_ub), (&[], &[]), &[], obj)
            .map(|min_db| ExactLpDual(to_orig_obj_sense(orig_sense, min_db)));
    LpSolution {
        status: LpStatus::Optimal,
        obj_value: orig_obj,
        safe_dual_bound,
        primal,
        row_duals: Vec::new(),
        reduced_costs: obj.to_vec(),
        basis: Basis {
            basic_vars: Vec::new(),
            var_status,
            dse_weights: Some(Vec::new()),
        },
        farkas_ray: None,
        iters: 0,
        telemetry: LpTelemetry::for_solve(),
    }
}

impl DualSimplexSolver {
    /// Builds a persistent `DualSimplexSolver` for the fixed matrix structure of `lp`.
    #[must_use]
    pub fn new(lp: &LpProblem, use_scaling: bool) -> Self {
        Self::from_shared_model(ScaledLpModel::from_lp_with_scaling(lp, use_scaling))
    }

    /// Builds a persistent `DualSimplexSolver` sharing an immutable [`ScaledLpModel`].
    #[must_use]
    pub fn from_shared_model(model: Arc<ScaledLpModel>) -> Self {
        let n = model.num_cols();
        let m = model.num_rows();
        let total = model.num_total();

        let lb = model.base_lb().to_vec();
        let ub = model.base_ub().to_vec();
        let cost = model.base_cost().to_vec();
        let max_abs_cost = model.base_max_abs_cost();
        let cur_col_lb = model.orig_col_lb().to_vec();
        let cur_col_ub = model.orig_col_ub().to_vec();
        let b = Basis::all_logical(n, m, &lb[..n], &ub[..n], &cost[..n]);
        let basic_lb: Vec<f64> = b.basic_vars.iter().map(|&v| lb[v]).collect();
        let basic_ub: Vec<f64> = b.basic_vars.iter().map(|&v| ub[v]).collect();

        let move_dir: Vec<MoveDir> = b
            .var_status
            .iter()
            .map(|&st| MoveDir::from_status(st))
            .collect();

        Self {
            model,
            cur_col_lb,
            cur_col_ub,
            cost_dirty: false,
            lb,
            ub,
            cost,
            max_abs_cost,
            basic_vars: b.basic_vars,
            basic_lb,
            basic_ub,
            var_status: b.var_status,
            move_dir,
            x_basic: vec![0.0; m],
            dual_y: vec![0.0; m],
            reduced_costs: vec![0.0; total],
            dse_weights: vec![1.0; m],
            factor_valid: false,
            factor: BasisFactor::new(m),
            farkas_scratch: FarkasScratch::default(),
            safe_dual_scratch: SafeDualScratch::default(),
            in_phase_i: false,
            rho: SparseVec::default(),
            rho_pairs: Vec::new(),
            col_entries: Vec::new(),
            alpha_q: SparseVec::default(),
            tau: SparseVec::default(),
            tau_dense: vec![0.0; m],
            tau_at_alpha: Vec::new(),
            flip_rhs: vec![0.0; m],
            flip_deltas: Vec::new(),
            flip_sparse_rhs: Vec::new(),
            flip_out: SparseVec::default(),
            row_alpha_vals: vec![0.0; total],
            row_alpha_idx: Vec::new(),
            row_alpha_mark: vec![0; total],
            row_alpha_stamp: 1,
            candidates: Vec::new(),
            cand_heap: Vec::new(),
            flips_buf: Vec::new(),
            infeas: InfeasRowTracker::new(m),
            sift: SiftState::default(),
            iters: 0,
            sample_counter: 0,
            rng_state: 1,
            budget: Budget::unbounded(),
            config: LpConfig::default(),
            last_farkas_ray: None,
            solve_telemetry: LpTelemetry::default(),
            accum_telemetry: SolverTelemetryAcc::default(),
        }
    }

    /// Returns a cloned handle to this solver's shared immutable [`ScaledLpModel`].
    #[inline]
    #[must_use]
    pub fn shared_model(&self) -> Arc<ScaledLpModel> {
        Arc::clone(&self.model)
    }

    /// Creates a fresh solver workspace sharing the exact same immutable [`ScaledLpModel`]
    /// without copying the active LU basis factorization or scratch buffers.
    #[inline]
    #[must_use]
    pub fn clone_fresh_workspace(&self) -> Self {
        Self::from_shared_model(Arc::clone(&self.model))
    }

    #[inline]
    pub(super) fn is_cancelled(&self) -> bool {
        crate::budget::is_interrupted()
            || self
                .config
                .cancel_flag
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Relaxed))
    }

    /// Drains and returns accumulated LP telemetry since construction or the previous drain.
    pub fn take_telemetry(&mut self) -> LpTelemetry {
        std::mem::take(&mut self.accum_telemetry.0)
    }

    pub(super) fn merge_accum_telemetry(&mut self, tel: &LpTelemetry) {
        self.accum_telemetry.0.merge(tel);
    }

    pub fn reset_slot_state(&mut self) {
        self.factor_valid = false;
        self.sample_counter = 0;
        self.sift.invalidate_all();
    }

    /// Solves the LP under updated structural variable bounds `[col_lb, col_ub]`,
    /// reusing the precomputed scaling, scratch buffers, and live basis factorization
    /// whenever `initial_basis` matches the active factorized basis.
    pub fn solve_with_bounds(
        &mut self,
        col_lb: &[f64],
        col_ub: &[f64],
        initial_basis: Option<&Basis>,
        config: &LpConfig,
    ) -> LpSolution {
        self.solve_with_bounds_and_obj(col_lb, col_ub, None, initial_basis, config)
    }

    /// Solves the LP under updated variable bounds `[col_lb, col_ub]` and an optional
    /// temporary minimization objective vector `obj_override` (e.g. for Feasibility Pump).
    pub fn solve_with_bounds_and_obj(
        &mut self,
        col_lb: &[f64],
        col_ub: &[f64],
        obj_override: Option<&[f64]>,
        initial_basis: Option<&Basis>,
        config: &LpConfig,
    ) -> LpSolution {
        let solve_timer = Timer::start();
        self.solve_telemetry = LpTelemetry::for_solve();
        let mut sol = self.solve_with_bounds_and_obj_inner(
            col_lb,
            col_ub,
            obj_override,
            initial_basis,
            config,
        );
        sol.telemetry.solve_time_s = solve_timer.elapsed_s();
        self.accum_telemetry.0.merge(&sol.telemetry);
        sol
    }

    pub(super) fn prepare_solve(
        &mut self,
        col_lb: &[f64],
        col_ub: &[f64],
        obj_override: Option<&[f64]>,
        config: &LpConfig,
    ) {
        let n = self.model.num_cols();
        let m = self.model.num_rows();
        self.budget = if config.time_limit_s.is_finite() {
            Budget::wall_clock(config.time_limit_s)
        } else {
            Budget::unbounded()
        };
        self.iters = 0;
        self.last_farkas_ray = None;
        self.config = config.clone();
        let rng = config.seed ^ 0x9E37_79B9_7F4A_7C15;
        self.rng_state = if rng == 0 { 1 } else { rng };

        // Update unscaled & scaled structural bounds.
        self.cur_col_lb.copy_from_slice(col_lb);
        self.cur_col_ub.copy_from_slice(col_ub);
        let col_scale = self.model.col_scale();
        for j in 0..n {
            let inv_cs = 1.0 / col_scale[j];
            self.lb[j] = scale_bound(col_lb[j], inv_cs);
            self.ub[j] = scale_bound(col_ub[j], inv_cs);
        }

        // Update scaled costs if overridden or dirty from a previous custom/interrupted solve.
        if let Some(custom_obj) = obj_override {
            let mut max_c = 1.0_f64;
            for j in 0..n {
                let c = custom_obj[j] * col_scale[j];
                max_c = max_c.max(c.abs());
                self.cost[j] = c;
            }
            for i in 0..m {
                self.cost[n + i] = 0.0;
            }
            self.max_abs_cost = max_c;
            self.cost_dirty = true;
            self.factor_valid = false;
        } else if self.cost_dirty {
            self.cost.copy_from_slice(self.model.base_cost());
            self.max_abs_cost = self.model.base_max_abs_cost();
            self.cost_dirty = false;
            self.factor_valid = false;
        }
    }

    #[allow(clippy::too_many_lines)]
    fn solve_with_bounds_and_obj_inner(
        &mut self,
        col_lb: &[f64],
        col_ub: &[f64],
        obj_override: Option<&[f64]>,
        initial_basis: Option<&Basis>,
        config: &LpConfig,
    ) -> LpSolution {
        let n = self.model.num_cols();
        let m = self.model.num_rows();
        let total = self.model.num_total();

        if self.model.trivially_infeasible()
            || has_infeasible_bounds_slices(
                col_lb,
                col_ub,
                self.model.orig_row_lhs(),
                self.model.orig_row_rhs(),
            )
        {
            let active_obj = obj_override.unwrap_or_else(|| self.model.orig_obj());
            let basis = initial_basis
                .cloned()
                .unwrap_or_else(|| Basis::all_logical(n, m, col_lb, col_ub, active_obj));
            return LpSolution::trivially_infeasible(n, m, basis);
        }

        if m == 0 {
            let active_obj = obj_override.unwrap_or_else(|| self.model.orig_obj());
            return solve_zero_row_from_slices(
                self.model.orig_sense(),
                self.model.min_obj_offset(),
                col_lb,
                col_ub,
                active_obj,
            );
        }

        let t_setup = Timer::start();
        let fac_before = self.solve_telemetry.factor_time_s;
        let rec_before = self.solve_telemetry.recompute_time_s;

        self.prepare_solve(col_lb, col_ub, obj_override, config);
        self.sift.clear_active();

        let refactor_freq = self.refactor_freq();
        let can_reuse_factor = obj_override.is_none()
            && self.factor_valid
            && self.factor.num_etas() < factor_reuse_eta_cap(refactor_freq)
            && initial_basis.is_some_and(|b| b.matches_basic_set(&self.basic_vars, total));

        let mut keep_nonbasic_positions = true;
        if can_reuse_factor && let Some(b) = initial_basis {
            self.solve_telemetry.warm_starts = 1;
            self.sync_basic_bounds();
            b.apply_reused_status_and_weights(
                &self.basic_vars,
                &mut self.var_status,
                &mut self.dse_weights,
            );
            self.align_nonbasic_statuses();
        } else {
            if let Some(b) =
                initial_basis.filter(|b| b.basic_vars.len() == m && b.var_status.len() == total)
            {
                self.solve_telemetry.warm_starts = 1;
                self.basic_vars.copy_from_slice(&b.basic_vars);
                self.var_status.copy_from_slice(&b.var_status);
                if let Some(ref w) = b.dse_weights
                    && w.len() == m
                {
                    self.dse_weights.copy_from_slice(w);
                } else {
                    self.dse_weights.fill(1.0);
                }
            } else {
                keep_nonbasic_positions = false;
                let b = Basis::all_logical(n, m, &self.lb[..n], &self.ub[..n], &self.cost[..n]);
                self.basic_vars = b.basic_vars;
                self.var_status = b.var_status;
                self.dse_weights.fill(1.0);
                if m >= 32
                    && obj_override.is_none()
                    && self.cold_start_basis_policy(obj_override)
                        == ColdStartBasisPolicy::TriangularCrash
                {
                    self.apply_triangular_crash_basis();
                }
            }
            self.refactorize_and_recompute(true, RefactorCause::BasisChange);
            if !keep_nonbasic_positions {
                for st in self.var_status.iter_mut().filter(|st| !st.is_basic()) {
                    *st = VarStatus::ZERO;
                }
            }
            self.align_nonbasic_statuses();
            if self.budget.is_time_exceeded() || self.is_cancelled() {
                let setup_dt = t_setup.elapsed_s();
                let inner_dt = (self.solve_telemetry.factor_time_s - fac_before)
                    + (self.solve_telemetry.recompute_time_s - rec_before);
                self.solve_telemetry.setup_teardown_time_s += (setup_dt - inner_dt).max(0.0);
                self.factor_valid = false;
                return self.build_solution(LpStatus::TimeLimit, obj_override);
            }
        }

        if self.should_use_sifting(obj_override) {
            let setup_dt = t_setup.elapsed_s();
            let inner_dt = (self.solve_telemetry.factor_time_s - fac_before)
                + (self.solve_telemetry.recompute_time_s - rec_before);
            self.solve_telemetry.setup_teardown_time_s += (setup_dt - inner_dt).max(0.0);
            let cutoff = self.config.dual_obj_cutoff;
            let sifted_res =
                self.solve_sifted_phases(keep_nonbasic_positions, false, cutoff, obj_override);
            self.sift.clear_active();
            self.factor_valid = obj_override.is_none()
                && matches!(
                    sifted_res,
                    PhaseResult::Optimal | PhaseResult::DualCutoff | PhaseResult::Infeasible
                );
            return match sifted_res {
                PhaseResult::Optimal => self.build_solution(LpStatus::Optimal, obj_override),
                PhaseResult::DualCutoff => self.build_solution(LpStatus::DualCutoff, obj_override),
                PhaseResult::Infeasible => {
                    if self.last_farkas_ray.is_none() && self.max_dual_infeas() > self.dual_tol() {
                        self.resolve_dual_infeasible(obj_override)
                    } else {
                        self.build_solution(LpStatus::Infeasible, obj_override)
                    }
                }
                PhaseResult::IterationLimit => {
                    self.build_solution(LpStatus::IterationLimit, obj_override)
                }
                PhaseResult::TimeLimit => self.build_solution(LpStatus::TimeLimit, obj_override),
                PhaseResult::NumericalError => {
                    self.build_solution(LpStatus::NumericalError, obj_override)
                }
            };
        }

        let dual_tol_scaled = self.dual_tol();
        let need_phase1 = self.max_dual_infeas() > dual_tol_scaled;
        if need_phase1 {
            let setup_dt = t_setup.elapsed_s();
            let inner_dt = (self.solve_telemetry.factor_time_s - fac_before)
                + (self.solve_telemetry.recompute_time_s - rec_before);
            self.solve_telemetry.setup_teardown_time_s += (setup_dt - inner_dt).max(0.0);

            let phase1_status = self.run_dual_phase_i(keep_nonbasic_positions);
            match phase1_status {
                PhaseResult::Optimal => {}
                PhaseResult::IterationLimit => {
                    self.factor_valid = false;
                    return self.build_solution(LpStatus::IterationLimit, obj_override);
                }
                PhaseResult::TimeLimit => {
                    self.factor_valid = false;
                    return self.build_solution(LpStatus::TimeLimit, obj_override);
                }
                PhaseResult::NumericalError => {
                    self.factor_valid = false;
                    return self.build_solution(LpStatus::NumericalError, obj_override);
                }
                PhaseResult::Infeasible | PhaseResult::DualCutoff => {
                    self.factor_valid = false;
                    return self.resolve_dual_infeasible(obj_override);
                }
            }
            let t_primal = Timer::start();
            self.recompute_primal();
            self.solve_telemetry.setup_teardown_time_s += t_primal.elapsed_s();
        } else {
            self.recompute_primal();
            let setup_dt = t_setup.elapsed_s();
            let inner_dt = (self.solve_telemetry.factor_time_s - fac_before)
                + (self.solve_telemetry.recompute_time_s - rec_before);
            self.solve_telemetry.setup_teardown_time_s += (setup_dt - inner_dt).max(0.0);
        }
        let cutoff = self.config.dual_obj_cutoff;
        let phase2_res = self.run_dual_phase_ii(true, cutoff, obj_override, false);

        self.factor_valid = obj_override.is_none()
            && matches!(
                phase2_res,
                PhaseResult::Optimal | PhaseResult::DualCutoff | PhaseResult::Infeasible
            );

        match phase2_res {
            PhaseResult::Optimal => self.build_solution(LpStatus::Optimal, obj_override),
            PhaseResult::DualCutoff => self.build_solution(LpStatus::DualCutoff, obj_override),
            PhaseResult::Infeasible => self.build_solution(LpStatus::Infeasible, obj_override),
            PhaseResult::IterationLimit => {
                self.build_solution(LpStatus::IterationLimit, obj_override)
            }
            PhaseResult::TimeLimit => self.build_solution(LpStatus::TimeLimit, obj_override),
            PhaseResult::NumericalError => {
                self.build_solution(LpStatus::NumericalError, obj_override)
            }
        }
    }

    /// Exact Dual Phase I using auxiliary box bounds `[-1, 1]` so the Phase I LP is
    /// always feasible and bounded, with optimal objective 0 iff a dual-feasible basis exists.
    ///
    /// The auxiliary bounds fix every boxed variable, which erases the bound it sat at;
    /// `keep_positions` puts it back afterwards.
    pub(super) fn run_dual_phase_i(&mut self, keep_positions: bool) -> PhaseResult {
        let t_p1_setup = Timer::start();
        let orig_lb = self.lb.clone();
        let orig_ub = self.ub.clone();
        let orig_status = keep_positions.then(|| self.var_status.clone());
        let saved_sift_ex = if self.sift.active {
            let prev_rhs = self.sift.excluded_rhs.clone();
            let prev_obj = self.sift.excluded_obj;
            self.sift.excluded_rhs.fill(0.0);
            self.sift.excluded_obj = 0.0;
            Some((prev_rhs, prev_obj))
        } else {
            None
        };

        for v in 0..self.model.num_total() {
            let l_fin = orig_lb[v].is_finite();
            let u_fin = orig_ub[v].is_finite();
            let (pl, pu) = match (l_fin, u_fin) {
                (true, true) => (0.0, 0.0),
                (true, false) => (0.0, 1.0),
                (false, true) => (-1.0, 0.0),
                (false, false) => (-1.0, 1.0),
            };
            self.lb[v] = pl;
            self.ub[v] = pu;
        }

        self.sync_basic_bounds();
        self.align_nonbasic_statuses();
        self.recompute_primal();
        self.solve_telemetry.setup_teardown_time_s += t_p1_setup.elapsed_s();

        self.in_phase_i = true;
        let res = self.run_dual_phase_ii(true, None, None, false);
        self.in_phase_i = false;

        let t_p1_end = Timer::start();
        let fac_before = self.solve_telemetry.factor_time_s;
        let rec_before = self.solve_telemetry.recompute_time_s;
        let p1_primal_feas =
            res == PhaseResult::Optimal && self.select_leaving_row(false).is_none();
        let p1_linear_obj = self.current_min_obj() - self.model.min_obj_offset();

        self.lb = orig_lb;
        self.ub = orig_ub;
        if let Some((prev_rhs, prev_obj)) = saved_sift_ex {
            self.sift.excluded_rhs = prev_rhs;
            self.sift.excluded_obj = prev_obj;
        }
        self.sync_basic_bounds();

        match res {
            PhaseResult::IterationLimit | PhaseResult::TimeLimit | PhaseResult::NumericalError => {
                self.solve_telemetry.setup_teardown_time_s += t_p1_end.elapsed_s();
                return res;
            }
            _ => {}
        }

        self.refactorize_and_recompute(false, RefactorCause::Certificate);
        if let Some(orig_status) = orig_status {
            for (st, orig) in self.var_status.iter_mut().zip(orig_status) {
                if *st == VarStatus::FIXED && !orig.is_basic() {
                    *st = orig;
                }
            }
        }
        self.align_nonbasic_statuses();
        let max_d_inf = self.max_dual_infeas();
        let end_dt = t_p1_end.elapsed_s();
        let inner_dt = (self.solve_telemetry.factor_time_s - fac_before)
            + (self.solve_telemetry.recompute_time_s - rec_before);
        self.solve_telemetry.setup_teardown_time_s += (end_dt - inner_dt).max(0.0);
        if max_d_inf <= self.dual_tol() * 100.0 {
            PhaseResult::Optimal
        } else if p1_primal_feas && p1_linear_obj < -self.dual_tol() {
            PhaseResult::Infeasible
        } else {
            PhaseResult::NumericalError
        }
    }

    /// Resolves a dual-infeasible LP by solving with `c = 0` to distinguish
    /// Primal Infeasible from Unbounded.
    pub(super) fn resolve_dual_infeasible_status(&mut self) -> LpStatus {
        let saved_cost = self.cost.clone();
        let saved_max_c = self.max_abs_cost;
        self.cost.fill(0.0);
        self.max_abs_cost = 1.0;

        // With c = 0, every basis is dual feasible with d = 0.
        self.dual_y.fill(0.0);
        self.reduced_costs.fill(0.0);
        self.align_nonbasic_statuses();
        self.recompute_primal();

        let res = self.run_dual_phase_ii(false, None, None, false);
        self.cost = saved_cost;
        self.max_abs_cost = saved_max_c;
        self.factor_valid = false;

        match res {
            PhaseResult::Optimal => LpStatus::Unbounded,
            PhaseResult::Infeasible => LpStatus::Infeasible,
            PhaseResult::IterationLimit => LpStatus::IterationLimit,
            PhaseResult::TimeLimit => LpStatus::TimeLimit,
            _ => LpStatus::NumericalError,
        }
    }

    fn resolve_dual_infeasible(&mut self, obj_override: Option<&[f64]>) -> LpSolution {
        let status = self.resolve_dual_infeasible_status();
        self.build_solution(status, obj_override)
    }

    /// Pivot loop of [`Self::run_dual_phase_ii`]; `saved_cost` holds the true costs while shifted.
    #[allow(clippy::too_many_lines)]
    pub(super) fn dual_phase_ii_loop(
        &mut self,
        allow_perturb: bool,
        dual_cutoff: Option<f64>,
        obj_override: Option<&[f64]>,
        is_probe: bool,
        saved_cost: &mut Option<Vec<f64>>,
    ) -> PhaseResult {
        let m = self.model.num_rows();
        let refactor_freq = self.refactor_freq();
        let mut stall_iters = 0u64;
        let mut perturbed = false;
        let mut pert_base_mag = 0.0_f64;
        let mut guard = ProgressGuard::default();
        let mut signs_checked_at = None;
        let t_init = Timer::start();
        let mut cur_obj = self.current_min_obj();
        let mut cleanup_attempts = 0u32;
        let mut last_cutoff_refactor_iter: Option<u64> = None;
        self.rebuild_infeas_rows();
        self.solve_telemetry.setup_teardown_time_s += t_init.elapsed_s();

        loop {
            if self.iters >= self.config.max_iters {
                return PhaseResult::IterationLimit;
            }
            if (self.iters.is_multiple_of(128)
                && (self.budget.is_time_exceeded() || self.is_cancelled()))
                || crate::work::stop_reached()
            {
                return PhaseResult::TimeLimit;
            }

            // Early dual cutoff pruning (only when unperturbed and certified by safe dual bound).
            let cutoff_stride = if self.sift.active { 256 } else { 16 };
            if !perturbed
                && let Some(cut) = dual_cutoff
                && self.iters.is_multiple_of(cutoff_stride)
                && cur_obj > cut + 1e-6 * (1.0 + cut.abs())
            {
                if self
                    .compute_current_safe_min_dual_no_refactor(obj_override)
                    .is_some_and(|db| db > cut)
                {
                    return PhaseResult::DualCutoff;
                }
                // Only refactorize for cutoff certification if etas accumulated and cooldown elapsed.
                if !self.sift.active
                    && self.factor.num_etas() > 0
                    && last_cutoff_refactor_iter
                        .is_none_or(|prev| self.iters.saturating_sub(prev) >= 64)
                {
                    self.refactorize_and_recompute(false, RefactorCause::Certificate);
                    last_cutoff_refactor_iter = Some(self.iters);
                    cur_obj = self.current_min_obj();
                    if self.max_dual_infeas() <= self.dual_tol() * 10.0
                        && cur_obj > cut + 1e-6 * (1.0 + cut.abs())
                        && self
                            .compute_current_safe_min_dual_no_refactor(obj_override)
                            .is_some_and(|db| db > cut)
                    {
                        return PhaseResult::DualCutoff;
                    }
                }
            }

            if signs_checked_at != Some(self.solve_telemetry.refactorizations) {
                signs_checked_at = Some(self.solve_telemetry.refactorizations);
                let t_signs = Timer::start();
                self.shift_all_signs(saved_cost);
                self.solve_telemetry.recompute_time_s += t_signs.elapsed_s();
            }

            self.sample_counter = self.sample_counter.wrapping_add(1);
            let mut t_pivot = self.sample_counter.is_multiple_of(64).then(Timer::start);
            let leaving = self.select_leaving_row(guard.bland());
            if let Some(ref mut t) = t_pivot {
                self.solve_telemetry.leaving_row_time_s += t.lap_s() * 64.0;
            }
            let Some(LeavingRowChoice {
                row_p: p,
                leaving_sign,
                violation,
            }) = leaving
            else {
                let mut duals_recomputed = false;
                let t_opt = Timer::start();
                if !perturbed && let Some(orig_c) = saved_cost.take() {
                    self.cost = orig_c;
                    self.recompute_duals();
                    duals_recomputed = true;
                    perturbed = self.max_dual_infeas() > self.dual_tol();
                }
                if perturbed {
                    if let Some(orig_c) = saved_cost.take() {
                        self.cost = orig_c;
                    }
                    perturbed = false;
                    pert_base_mag = 0.0;
                    stall_iters = 0;
                    let fac_b = self.solve_telemetry.factor_time_s;
                    let rec_b = self.solve_telemetry.recompute_time_s;
                    let can_reuse_clean_lu = self.factor.num_etas() == 0
                        || (!self.factor.needs_refactor(refactor_freq)
                            && self.factor.num_etas() < refactor_freq / 2
                            && self.max_primal_row_residual() <= MAX_CLEAN_PRIMAL_RESIDUAL);
                    if can_reuse_clean_lu {
                        if !duals_recomputed {
                            self.recompute_duals();
                        }
                    } else {
                        self.refactorize_and_recompute(false, RefactorCause::Certificate);
                    }
                    let dual_tol = self.dual_tol();
                    let primal_feas = self.select_leaving_row(false).is_none();
                    let max_dinf = self.max_dual_infeas();
                    let inner = (self.solve_telemetry.factor_time_s - fac_b)
                        + (self.solve_telemetry.recompute_time_s - rec_b);
                    self.solve_telemetry.recompute_time_s += (t_opt.elapsed_s() - inner).max(0.0);
                    if primal_feas && max_dinf <= dual_tol * 10.0 {
                        return PhaseResult::Optimal;
                    }
                    if primal_feas
                        && max_dinf > dual_tol
                        && (self.has_unbounded_dual_infeas(dual_tol) || cleanup_attempts >= 1)
                    {
                        if self.sift.active {
                            match self.run_primal_devex_phase_ii(512, false) {
                                PrimalDevexOutcome::Optimal => return PhaseResult::Optimal,
                                PrimalDevexOutcome::TimeLimit => return PhaseResult::TimeLimit,
                                PrimalDevexOutcome::IterationLimit => {
                                    return PhaseResult::IterationLimit;
                                }
                                PrimalDevexOutcome::NeedDualCleanup => {
                                    cur_obj = self.current_min_obj();
                                    continue;
                                }
                                PrimalDevexOutcome::Fallback => {}
                            }
                        } else {
                            let p_res = self.run_primal_phase_ii_cleanup();
                            match p_res {
                                PhaseResult::Optimal => return PhaseResult::Optimal,
                                PhaseResult::TimeLimit | PhaseResult::IterationLimit => {
                                    return p_res;
                                }
                                _ => {}
                            }
                        }
                    }
                    let t_rep = Timer::start();
                    if guard.on_cleanup() == Progress::Exhausted {
                        self.solve_telemetry.recompute_time_s += t_rep.elapsed_s();
                        return PhaseResult::NumericalError;
                    }
                    self.repair_dual_infeas_nonbasic();
                    guard.invalidate();
                    signs_checked_at = None;
                    let need_p1_cleanup = self.max_dual_infeas() > dual_tol * 20.0;
                    self.solve_telemetry.recompute_time_s += t_rep.elapsed_s();
                    if need_p1_cleanup {
                        if cleanup_attempts >= 4 {
                            return PhaseResult::NumericalError;
                        }
                        cleanup_attempts += 1;
                        let p1 = self.run_dual_phase_i(true);
                        if p1 != PhaseResult::Optimal {
                            return if p1 == PhaseResult::Infeasible {
                                PhaseResult::NumericalError
                            } else {
                                p1
                            };
                        }
                    }
                    let t_rp = Timer::start();
                    self.recompute_primal();
                    cur_obj = self.current_min_obj();
                    self.solve_telemetry.recompute_time_s += t_rp.elapsed_s();
                    continue;
                }

                let fac_b = self.solve_telemetry.factor_time_s;
                let rec_b = self.solve_telemetry.recompute_time_s;
                if self.factor.num_etas() > 0 {
                    let fast_ok = !self.factor.needs_refactor(refactor_freq)
                        && self.max_dual_infeas() <= self.dual_tol() * 10.0
                        && (is_probe
                            || self.max_primal_row_residual() <= MAX_CLEAN_PRIMAL_RESIDUAL);
                    if !fast_ok {
                        self.refactorize_and_recompute(false, RefactorCause::Certificate);
                        cur_obj = self.current_min_obj();
                        if self.select_leaving_row(false).is_some() {
                            let inner = (self.solve_telemetry.factor_time_s - fac_b)
                                + (self.solve_telemetry.recompute_time_s - rec_b);
                            self.solve_telemetry.recompute_time_s +=
                                (t_opt.elapsed_s() - inner).max(0.0);
                            continue;
                        }
                    }
                }
                let final_dinf = self.max_dual_infeas();
                let inner = (self.solve_telemetry.factor_time_s - fac_b)
                    + (self.solve_telemetry.recompute_time_s - rec_b);
                self.solve_telemetry.recompute_time_s += (t_opt.elapsed_s() - inner).max(0.0);
                if final_dinf > self.dual_tol() * 10.0 {
                    return PhaseResult::NumericalError;
                }
                return PhaseResult::Optimal;
            };

            self.factor.btran_unit(p, &mut self.rho);
            if let Some(ref mut t) = t_pivot {
                self.solve_telemetry.btran_time_s += t.lap_s() * 64.0;
            }

            self.compute_pivot_row();
            if let Some(ref mut t) = t_pivot {
                self.solve_telemetry.pricing_time_s += t.lap_s() * 64.0;
            }

            let ratio_res = self.dual_ratio_test(leaving_sign, violation, perturbed, guard.bland());
            if let Some(ref mut t) = t_pivot {
                self.solve_telemetry.ratio_test_time_s += t.lap_s() * 64.0;
            }
            let Some(RatioTestChoice {
                entering_var: q,
                alpha_pq,
                has_flips,
            }) = ratio_res
            else {
                let t_farkas = Timer::start();
                let fac_b = self.solve_telemetry.factor_time_s;
                let rec_b = self.solve_telemetry.recompute_time_s;
                if (self.factor.num_etas() > 0 || perturbed)
                    && !self.in_phase_i
                    && let Some(ray) = try_certify_farkas_infeasible(
                        &self.model,
                        &self.cur_col_lb,
                        &self.cur_col_ub,
                        &self.rho,
                        leaving_sign,
                        &mut self.farkas_scratch,
                    )
                {
                    self.solve_telemetry.recompute_time_s += t_farkas.elapsed_s();
                    self.last_farkas_ray = Some(ray);
                    return PhaseResult::Infeasible;
                }
                if self.sift.active && !self.in_phase_i {
                    if let Some(ray) = try_certify_farkas_infeasible(
                        &self.model,
                        &self.cur_col_lb,
                        &self.cur_col_ub,
                        &self.rho,
                        leaving_sign,
                        &mut self.farkas_scratch,
                    ) {
                        self.last_farkas_ray = Some(ray);
                    } else {
                        self.sift.last_infeas_sign = leaving_sign;
                    }
                    self.solve_telemetry.recompute_time_s += t_farkas.elapsed_s();
                    return PhaseResult::Infeasible;
                }
                if self.factor.num_etas() > 0 {
                    self.refactorize_and_recompute(false, RefactorCause::Certificate);
                    cur_obj = self.current_min_obj();
                    let inner = (self.solve_telemetry.factor_time_s - fac_b)
                        + (self.solve_telemetry.recompute_time_s - rec_b);
                    self.solve_telemetry.recompute_time_s +=
                        (t_farkas.elapsed_s() - inner).max(0.0);
                    continue;
                }
                if perturbed {
                    if let Some(orig_c) = saved_cost.take() {
                        self.cost = orig_c;
                    }
                    perturbed = false;
                    pert_base_mag = 0.0;
                    self.refactorize_and_recompute(false, RefactorCause::Certificate);
                    self.repair_dual_infeas_nonbasic();
                    guard.invalidate();
                    signs_checked_at = None;
                    self.recompute_primal();
                    cur_obj = self.current_min_obj();
                    let inner = (self.solve_telemetry.factor_time_s - fac_b)
                        + (self.solve_telemetry.recompute_time_s - rec_b);
                    self.solve_telemetry.recompute_time_s +=
                        (t_farkas.elapsed_s() - inner).max(0.0);
                    continue;
                }
                if !self.in_phase_i {
                    let Some(ray) = try_certify_farkas_infeasible(
                        &self.model,
                        &self.cur_col_lb,
                        &self.cur_col_ub,
                        &self.rho,
                        leaving_sign,
                        &mut self.farkas_scratch,
                    ) else {
                        self.solve_telemetry.recompute_time_s += t_farkas.elapsed_s();
                        return PhaseResult::NumericalError;
                    };
                    self.last_farkas_ray = Some(ray);
                }
                self.solve_telemetry.recompute_time_s += t_farkas.elapsed_s();
                return PhaseResult::Infeasible;
            };

            let joint_tau_nnz = self.ftran_var_col_maybe_joint_tau(q);
            if let Some(ref mut t) = t_pivot {
                self.solve_telemetry.ftran_time_s += t.lap_s() * 64.0;
            }

            let mut pivot_ftran = 0.0_f64;
            for (&idx, &val) in self.alpha_q.indices.iter().zip(self.alpha_q.values.iter()) {
                if idx == p {
                    pivot_ftran = val;
                    break;
                }
            }
            let piv_mag = pivot_ftran.abs().max(alpha_pq.abs());
            let piv_tol = (1e-4 * 1.0_f64.max(piv_mag)).min(1e-2 * piv_mag);
            if pivot_ftran.abs() <= PIVOT_TOL || (pivot_ftran - alpha_pq).abs() > piv_tol {
                if self.factor.num_etas() > 0 {
                    self.refactorize_and_recompute(false, RefactorCause::Numerical);
                    cur_obj = self.current_min_obj();
                    continue;
                }
                // Even on a fresh basis, pivot is numerically tiny: try removing perturbation or abort.
                if perturbed {
                    if let Some(orig_c) = saved_cost.take() {
                        self.cost = orig_c;
                    }
                    perturbed = false;
                    pert_base_mag = 0.0;
                    self.refactorize_and_recompute(false, RefactorCause::Numerical);
                    self.repair_dual_infeas_nonbasic();
                    guard.invalidate();
                    signs_checked_at = None;
                    self.recompute_primal();
                    cur_obj = self.current_min_obj();
                    continue;
                }
                return PhaseResult::NumericalError;
            }

            let mut rho_norm_sq = 0.0_f64;
            for &v in &self.rho.values {
                rho_norm_sq += v * v;
            }
            let need_tau = self.alpha_q.len() > 1;
            let tau_nnz = if let Some(tnnz) = joint_tau_nnz {
                tnnz
            } else if need_tau {
                self.rho_pairs.clear();
                for (&r, &v) in self.rho.indices.iter().zip(self.rho.values.iter()) {
                    self.rho_pairs.push((r, v));
                }
                if let Some(ref mut t) = t_pivot {
                    self.solve_telemetry.pivot_update_time_s += t.lap_s() * 64.0;
                }
                self.factor.ftran_sparse(&self.rho_pairs, &mut self.tau);
                if let Some(ref mut t) = t_pivot {
                    self.solve_telemetry.ftran_time_s += t.lap_s() * 64.0;
                }
                self.tau.len()
            } else {
                0
            };

            if has_flips {
                if let Some(ref mut t) = t_pivot {
                    self.solve_telemetry.pivot_update_time_s += t.lap_s() * 64.0;
                }
                guard.on_flips(&self.flips_buf);
                self.apply_bound_flips();
                if let Some(ref mut t) = t_pivot {
                    let dt = t.lap_s() * 64.0;
                    self.solve_telemetry.flip_ftran_time_s += dt;
                    self.solve_telemetry.ftran_time_s += dt;
                }
            }

            // 8. Execute basis exchange: v_p leaves to bound, q enters at position p.
            let v_p = self.basic_vars[p];
            let target_vp = if leaving_sign < 0.0 {
                self.basic_lb[p]
            } else {
                self.basic_ub[p]
            };
            let primal_diff = self.x_basic[p] - target_vp;
            let delta_xq = primal_diff / pivot_ftran;
            let xq_old = self.nonbasic_val(q);
            let inv_piv = 1.0 / pivot_ftran;

            if need_tau {
                self.apply_primal_dse_update(
                    p,
                    delta_xq,
                    inv_piv,
                    rho_norm_sq,
                    joint_tau_nnz.is_some(),
                );
            }
            self.x_basic[p] = xq_old + delta_xq;
            self.dse_weights[p] = (rho_norm_sq * inv_piv * inv_piv).max(1e-4);

            // Update reduced costs and dual multipliers. The sign invariant fixes the sign of
            // `lambda`, so the dual step never moves backwards.
            let raw_lambda = self.reduced_costs[q] / alpha_pq;
            let lambda = if leaving_sign < 0.0 {
                raw_lambda.min(0.0)
            } else {
                raw_lambda.max(0.0)
            };
            if lambda != 0.0 {
                self.step_reduced_costs(lambda);
                for (&r, &v) in self.rho.indices.iter().zip(self.rho.values.iter()) {
                    self.dual_y[r] += lambda * v;
                }
            }
            self.reduced_costs[q] = 0.0;
            self.reduced_costs[v_p] = -lambda;
            self.shift_after_step(saved_cost);

            // Commit basis status change and row-indexed basic bound cache.
            self.basic_vars[p] = q;
            self.basic_lb[p] = self.lb[q];
            self.basic_ub[p] = self.ub[q];
            let q_status = self.var_status[q];
            self.set_var_status(q, VarStatus::basic(p));
            let vp_status = if (self.ub[v_p] - self.lb[v_p]).abs() <= 1e-12 {
                VarStatus::FIXED
            } else if leaving_sign < 0.0 {
                VarStatus::AT_LOWER
            } else {
                VarStatus::AT_UPPER
            };
            self.set_var_status(v_p, vp_status);
            guard.on_pivot((q, q_status), (v_p, vp_status));
            self.track_infeas_row(p);

            // Under cost perturbation, if the leaving variable exited with near-zero reduced cost,
            // give it a small dual-feasible shift so it cannot immediately bounce back at ratio 0.
            if perturbed
                && !guard.bland()
                && pert_base_mag > 0.0
                && self.reduced_costs[v_p].abs() < pert_base_mag * 0.1
            {
                let u = self.next_rand_unit();
                let shift = match self.var_status[v_p] {
                    VarStatus::AT_LOWER => pert_base_mag * (0.25 + u),
                    VarStatus::AT_UPPER => -pert_base_mag * (0.25 + u),
                    _ => 0.0,
                };
                if shift != 0.0 {
                    self.cost[v_p] += shift;
                    self.reduced_costs[v_p] += shift;
                }
            }

            self.iters += 1;
            crate::work::add(
                ((m / 4)
                    + self.rho.len()
                    + self.row_alpha_idx.len()
                    + self.alpha_q.len()
                    + tau_nnz
                    + 1) as u64,
            );

            // Incremental objective tracking and one-time Koberstein anti-cycling perturbation.
            let step_obj = (lambda * primal_diff).abs();
            cur_obj += step_obj;
            let is_stalled = if perturbed {
                step_obj <= 1e-15 * (1.0 + pert_base_mag)
            } else {
                step_obj <= 1e-12 * (1.0 + cur_obj.abs())
            };
            if is_stalled {
                self.solve_telemetry.degenerate_pivots += 1;
                stall_iters += 1;
                if allow_perturb
                    && !perturbed
                    && !guard.bland()
                    && stall_iters >= STALL_PERTURB_THRESHOLD
                {
                    saved_cost.get_or_insert_with(|| self.cost.clone());
                    guard.on_perturbation();
                    pert_base_mag = self.apply_cost_perturbation();
                    perturbed = true;
                    stall_iters = 0;
                    cur_obj = self.current_min_obj();
                } else if perturbed && stall_iters >= (m as u64).saturating_mul(10).max(20_000) {
                    return PhaseResult::NumericalError;
                }
            } else {
                stall_iters = 0;
            }

            let refactorizations = self.solve_telemetry.refactorizations;
            match guard.record(
                &self.var_status,
                refactorizations,
                allow_perturb && !perturbed,
            ) {
                Progress::Continue => {}
                Progress::TriggerPerturb => {
                    saved_cost.get_or_insert_with(|| self.cost.clone());
                    guard.on_perturbation();
                    pert_base_mag = self.apply_cost_perturbation();
                    perturbed = true;
                    stall_iters = 0;
                    cur_obj = self.current_min_obj();
                    let _ = guard.record(&self.var_status, refactorizations, false);
                }
                Progress::Exhausted => return PhaseResult::NumericalError,
            }

            let ft_ok = self.factor.update_forrest_tomlin(p, pivot_ftran);
            if let Some(ref mut t) = t_pivot {
                self.solve_telemetry.pivot_update_time_s += t.lap_s() * 64.0;
            }
            if !ft_ok || self.factor.needs_refactor(refactor_freq) {
                self.refactorize_and_recompute(
                    false,
                    if ft_ok {
                        RefactorCause::UpdateLimit
                    } else {
                        RefactorCause::Numerical
                    },
                );
                cur_obj = self.current_min_obj();
            }
        }
    }

    #[inline]
    pub(super) fn set_var_status(&mut self, v: usize, st: VarStatus) {
        self.var_status[v] = st;
        self.move_dir[v] = MoveDir::from_status(st);
    }

    pub(super) fn sync_move_dir(&mut self) {
        for (dst, &st) in self.move_dir.iter_mut().zip(self.var_status.iter()) {
            *dst = MoveDir::from_status(st);
        }
    }

    pub(super) fn sync_basic_bounds(&mut self) {
        for (p, &v) in self.basic_vars.iter().enumerate() {
            self.basic_lb[p] = self.lb[v];
            self.basic_ub[p] = self.ub[v];
        }
    }

    fn apply_bound_flips(&mut self) {
        let n = self.model.num_cols();
        let m = self.model.num_rows();
        let col_starts = self.model.col_starts();
        let col_rows = self.model.col_rows();
        let col_vals = self.model.col_vals();

        self.flip_deltas.clear();
        let mut flip_entries_est = 0usize;
        for idx in 0..self.flips_buf.len() {
            let j = self.flips_buf[idx];
            let delta = match self.var_status[j] {
                VarStatus::AT_LOWER => {
                    self.var_status[j] = VarStatus::AT_UPPER;
                    self.move_dir[j] = MoveDir::Decrease;
                    self.ub[j] - self.lb[j]
                }
                VarStatus::AT_UPPER => {
                    self.var_status[j] = VarStatus::AT_LOWER;
                    self.move_dir[j] = MoveDir::Increase;
                    self.lb[j] - self.ub[j]
                }
                _ => continue,
            };
            if delta == 0.0 {
                continue;
            }
            self.flip_deltas.push((j, delta));
            flip_entries_est += if j < n {
                col_starts[j + 1] - col_starts[j]
            } else {
                1
            };
        }

        if self.flip_deltas.is_empty() {
            return;
        }
        self.solve_telemetry.bound_flips += self.flip_deltas.len() as u64;

        if self.factor.prefer_hypersparse_flip(flip_entries_est) {
            self.flip_sparse_rhs.clear();
            for &(j, delta) in &self.flip_deltas {
                if j < n {
                    for pos in col_starts[j]..col_starts[j + 1] {
                        self.flip_sparse_rhs
                            .push((col_rows[pos], col_vals[pos] * delta));
                    }
                } else {
                    self.flip_sparse_rhs.push((j - n, -delta));
                }
            }
            self.factor
                .ftran_flip_ordered_sparse(&self.flip_sparse_rhs, &mut self.flip_out);
            self.infeas.prepare_batch_update(self.flip_out.len());
            for idx_pos in 0..self.flip_out.indices.len() {
                let i = self.flip_out.indices[idx_pos];
                let d = self.flip_out.values[idx_pos];
                self.x_basic[i] -= d;
                self.track_infeas_row(i);
            }
        } else {
            self.flip_rhs.fill(0.0);
            for &(j, delta) in &self.flip_deltas {
                if j < n {
                    for pos in col_starts[j]..col_starts[j + 1] {
                        self.flip_rhs[col_rows[pos]] += col_vals[pos] * delta;
                    }
                } else {
                    self.flip_rhs[j - n] -= delta;
                }
            }
            self.factor.ftran_dense(&mut self.flip_rhs);
            self.infeas.mark_all_dirty();
            let mut out_nnz = 0usize;
            for i in 0..m {
                let d = self.flip_rhs[i];
                if d != 0.0 {
                    out_nnz += 1;
                    self.x_basic[i] -= d;
                    self.track_infeas_row(i);
                }
            }
            self.factor
                .record_flip_dense_density(flip_entries_est, out_nnz);
        }
    }

    pub(super) fn ftran_var_col(&mut self, var: usize) {
        let n = self.model.num_cols();
        if var < n {
            let col_starts = self.model.col_starts();
            let col_rows = self.model.col_rows();
            let col_vals = self.model.col_vals();
            let start = col_starts[var];
            let end = col_starts[var + 1];
            self.col_entries.clear();
            for pos in start..end {
                self.col_entries.push((col_rows[pos], col_vals[pos]));
            }
            self.factor
                .ftran_sparse_save_spike(&self.col_entries, &mut self.alpha_q);
        } else {
            let r = var - n;
            let col_entries = [(r, -1.0)];
            self.factor
                .ftran_sparse_save_spike(&col_entries, &mut self.alpha_q);
        }
    }

    /// Computes exact maximum unscaled primal row residual `||A x - s||_inf`.
    pub(super) fn max_primal_row_residual(&mut self) -> f64 {
        let n = self.model.num_cols();
        let m = self.model.num_rows();
        let col_starts = self.model.col_starts();
        let col_rows = self.model.col_rows();
        let col_vals = self.model.col_vals();
        if self.sift.active {
            for r in 0..m {
                self.flip_rhs[r] = -self.sift.excluded_rhs[r];
            }
            for i in 0..self.sift.work_cols.len() {
                let j = self.sift.work_cols[i];
                let x = self.var_status[j]
                    .basic_pos()
                    .map_or_else(|| self.nonbasic_val(j), |p| self.x_basic[p]);
                if x == 0.0 {
                    continue;
                }
                for pos in col_starts[j]..col_starts[j + 1] {
                    self.flip_rhs[col_rows[pos]] += col_vals[pos] * x;
                }
            }
        } else {
            self.flip_rhs.fill(0.0);
            for j in 0..n {
                let x = self.var_status[j]
                    .basic_pos()
                    .map_or_else(|| self.nonbasic_val(j), |p| self.x_basic[p]);
                if x == 0.0 {
                    continue;
                }
                for pos in col_starts[j]..col_starts[j + 1] {
                    self.flip_rhs[col_rows[pos]] += col_vals[pos] * x;
                }
            }
        }
        let row_scale = self.model.row_scale();
        let mut max_res = 0.0_f64;
        for r in 0..m {
            let s = self.var_status[n + r]
                .basic_pos()
                .map_or_else(|| self.nonbasic_val(n + r), |p| self.x_basic[p]);
            let unscaled_res = (self.flip_rhs[r] - s).abs() / row_scale[r];
            if unscaled_res > max_res {
                max_res = unscaled_res;
            }
        }
        max_res
    }

    pub(super) fn refactorize_and_recompute(
        &mut self,
        reset_dse_if_singular: bool,
        cause: RefactorCause,
    ) {
        let m = self.model.num_rows();
        let n = self.model.num_cols();
        let mut cur_cause = cause;

        loop {
            let t_fac = Timer::start();
            let basic_vars = &self.basic_vars;
            let col_starts = self.model.col_starts();
            let col_rows = self.model.col_rows();
            let col_vals = self.model.col_vals();

            let res = self.factor.factorize(m, |pos, out| {
                let v = basic_vars[pos];
                if v < n {
                    for idx in col_starts[v]..col_starts[v + 1] {
                        out.push((col_rows[idx], col_vals[idx]));
                    }
                } else {
                    out.push((v - n, -1.0));
                }
            });
            self.solve_telemetry.refactorizations += 1;
            crate::work::add((res.lu_nnz + m) as u64);
            let fac_dt = t_fac.elapsed_s();
            self.solve_telemetry
                .record_refactor(cur_cause as u8, fac_dt);

            if res.singular_cols.is_empty() {
                break;
            }
            self.solve_telemetry.singular_rebuilds += 1;
            cur_cause = RefactorCause::Numerical;

            // Repair singular basis positions by inserting the unmatched logical variables.
            for (&s_pos, &s_row) in res.singular_cols.iter().zip(res.singular_rows.iter()) {
                let old_v = self.basic_vars[s_pos];
                let old_st =
                    default_nonbasic_status(self.lb[old_v], self.ub[old_v], self.cost[old_v]);
                self.set_var_status(old_v, old_st);

                let logical = n + s_row;
                // If that logical was somehow already basic elsewhere, swap cleanly.
                let prev_logical_st = self.var_status[logical];
                if let Some(other_pos) = prev_logical_st.basic_pos() {
                    self.basic_vars[other_pos] = old_v;
                    self.set_var_status(old_v, prev_logical_st);
                }
                self.basic_vars[s_pos] = logical;
                self.set_var_status(logical, VarStatus::basic(s_pos));
                if reset_dse_if_singular {
                    self.dse_weights[s_pos] = 1.0;
                }
            }
        }

        let t_recomp = Timer::start();
        self.sync_basic_bounds();
        self.recompute_duals();
        self.recompute_primal();
        self.solve_telemetry.recompute_time_s += t_recomp.elapsed_s();
    }

    pub(super) fn recompute_duals(&mut self) {
        let m = self.model.num_rows();
        let n = self.model.num_cols();
        let col_starts = self.model.col_starts();
        let col_rows = self.model.col_rows();
        let col_vals = self.model.col_vals();

        for p in 0..m {
            self.dual_y[p] = self.cost[self.basic_vars[p]];
        }
        self.factor.btran_dense(&mut self.dual_y);

        if self.sift.active {
            for &j in &self.sift.work_cols {
                if self.var_status[j].is_basic() {
                    self.reduced_costs[j] = 0.0;
                } else {
                    let mut dot = 0.0_f64;
                    for pos in col_starts[j]..col_starts[j + 1] {
                        dot += col_vals[pos] * self.dual_y[col_rows[pos]];
                    }
                    self.reduced_costs[j] = self.cost[j] - dot;
                }
            }
        } else {
            for j in 0..n {
                if self.var_status[j].is_basic() {
                    self.reduced_costs[j] = 0.0;
                } else {
                    let mut dot = 0.0_f64;
                    for pos in col_starts[j]..col_starts[j + 1] {
                        dot += col_vals[pos] * self.dual_y[col_rows[pos]];
                    }
                    self.reduced_costs[j] = self.cost[j] - dot;
                }
            }
        }
        for r in 0..m {
            let v = n + r;
            if self.var_status[v].is_basic() {
                self.reduced_costs[v] = 0.0;
            } else {
                self.reduced_costs[v] = self.cost[v] + self.dual_y[r];
            }
        }
    }

    pub(super) fn recompute_primal(&mut self) {
        let m = self.model.num_rows();
        let n = self.model.num_cols();
        let col_starts = self.model.col_starts();
        let col_rows = self.model.col_rows();
        let col_vals = self.model.col_vals();
        if self.sift.active {
            self.x_basic.copy_from_slice(&self.sift.excluded_rhs);
            for i in 0..self.sift.work_cols.len() {
                let j = self.sift.work_cols[i];
                if self.var_status[j].is_basic() {
                    continue;
                }
                let xj = self.nonbasic_val(j);
                if xj == 0.0 {
                    continue;
                }
                for pos in col_starts[j]..col_starts[j + 1] {
                    self.x_basic[col_rows[pos]] -= col_vals[pos] * xj;
                }
            }
        } else {
            self.x_basic.fill(0.0);
            for j in 0..n {
                if self.var_status[j].is_basic() {
                    continue;
                }
                let xj = self.nonbasic_val(j);
                if xj == 0.0 {
                    continue;
                }
                for pos in col_starts[j]..col_starts[j + 1] {
                    self.x_basic[col_rows[pos]] -= col_vals[pos] * xj;
                }
            }
        }
        for r in 0..m {
            let v = n + r;
            if self.var_status[v].is_basic() {
                continue;
            }
            let xv = self.nonbasic_val(v);
            if xv != 0.0 {
                self.x_basic[r] += xv;
            }
        }

        self.factor.ftran_dense(&mut self.x_basic);
        self.rebuild_infeas_rows();
    }

    /// Makes nonbasic statuses consistent with the current bounds and reduced costs, moving a
    /// variable off its stored position only where [`carried_nonbasic_status`] requires it.
    pub(super) fn align_nonbasic_statuses(&mut self) {
        if self.sift.active {
            self.sift_align_nonbasic_statuses();
            return;
        }
        let dual_tol = self.dual_tol();
        for v in 0..self.model.num_total() {
            if self.var_status[v].is_basic() {
                self.move_dir[v] = MoveDir::Blocked;
                continue;
            }
            let st = carried_nonbasic_status(
                self.lb[v],
                self.ub[v],
                self.reduced_costs[v],
                dual_tol,
                self.var_status[v],
            );
            self.set_var_status(v, st);
        }
    }

    /// Revised Primal Simplex Phase II cleanup starting from an already primal-feasible basis
    /// (used right after unperturbing Dual Simplex to eliminate residual dual infeasibility on
    /// one-sided or free variables without destroying primal feasibility).
    #[allow(clippy::too_many_lines)]
    fn run_primal_phase_ii_cleanup(&mut self) -> PhaseResult {
        let m = self.model.num_rows();
        let total = self.model.num_total();
        let refactor_freq = self.refactor_freq();
        let p_tol = self.config.primal_tol;
        let mut primal_iters = 0u64;
        let mut primal_stall = 0u64;
        let max_primal_iters = 512u64;
        let max_primal_stall = 48u64;

        loop {
            if self.iters >= self.config.max_iters || primal_iters >= max_primal_iters {
                return PhaseResult::NumericalError;
            }
            if (primal_iters.is_multiple_of(128)
                && (self.budget.is_time_exceeded() || self.is_cancelled()))
                || crate::work::stop_reached()
            {
                return PhaseResult::TimeLimit;
            }

            self.sample_counter = self.sample_counter.wrapping_add(1);
            let mut t_ppiv = self.sample_counter.is_multiple_of(64).then(Timer::start);
            let d_tol = self.dual_tol();
            let mut best_q: Option<(usize, f64, f64)> = None;
            for v in 0..total {
                let d = self.reduced_costs[v];
                let (dir, viol) = match self.var_status[v] {
                    VarStatus::AT_LOWER if d < -d_tol => (1.0, -d),
                    VarStatus::AT_UPPER if d > d_tol => (-1.0, d),
                    VarStatus::ZERO if d.abs() > d_tol => {
                        if d < 0.0 {
                            (1.0, -d)
                        } else {
                            (-1.0, d)
                        }
                    }
                    _ => continue,
                };
                if best_q.is_none_or(|(_, _, bv)| viol > bv) {
                    best_q = Some((v, dir, viol));
                }
            }
            if let Some(ref mut t) = t_ppiv {
                self.solve_telemetry.pricing_time_s += t.lap_s() * 64.0;
            }

            let Some((q, enter_dir, _)) = best_q else {
                if self.factor.num_etas() > 0 {
                    let clean_ok = !self.factor.needs_refactor(refactor_freq)
                        && self.max_primal_row_residual() <= MAX_CLEAN_PRIMAL_RESIDUAL;
                    if !clean_ok {
                        self.refactorize_and_recompute(false, RefactorCause::Certificate);
                        if self.max_dual_infeas() > d_tol * 10.0 {
                            continue;
                        }
                    }
                }
                self.rebuild_infeas_rows();
                if self.select_leaving_row(false).is_some() {
                    return PhaseResult::NumericalError;
                }
                return PhaseResult::Optimal;
            };

            self.ftran_var_col(q);
            if let Some(ref mut t) = t_ppiv {
                self.solve_telemetry.ftran_time_s += t.lap_s() * 64.0;
            }

            let max_theta = if self.lb[q].is_finite() && self.ub[q].is_finite() {
                (self.ub[q] - self.lb[q]).max(0.0)
            } else {
                f64::INFINITY
            };
            let mut harris_theta = max_theta;

            for (&i, &a_i) in self.alpha_q.indices.iter().zip(self.alpha_q.values.iter()) {
                let move_coeff = enter_dir * a_i; // x_B[i] changes by -move_coeff * theta
                if move_coeff.abs() <= PIVOT_TOL {
                    continue;
                }
                let v_i = self.basic_vars[i];
                if move_coeff > 0.0 && self.lb[v_i].is_finite() {
                    let slack = (self.x_basic[i] - self.lb[v_i]).max(0.0);
                    let r_harris = (slack + p_tol) / move_coeff;
                    if r_harris < harris_theta {
                        harris_theta = r_harris;
                    }
                } else if move_coeff < 0.0 && self.ub[v_i].is_finite() {
                    let slack = (self.ub[v_i] - self.x_basic[i]).max(0.0);
                    let r_harris = (slack + p_tol) / (-move_coeff);
                    if r_harris < harris_theta {
                        harris_theta = r_harris;
                    }
                }
            }

            if !harris_theta.is_finite() {
                // Primal unbounded direction -> bail back to Dual Phase I/II.
                return PhaseResult::NumericalError;
            }

            // Pass 2: pick largest |alpha| among rows hitting bound within harris_theta.
            let mut best_leave: Option<(usize, f64, f64, f64)> = None; // (p, alpha_pq, theta, leaving_sign)
            for (&i, &a_i) in self.alpha_q.indices.iter().zip(self.alpha_q.values.iter()) {
                let move_coeff = enter_dir * a_i;
                if move_coeff.abs() <= PIVOT_TOL {
                    continue;
                }
                let v_i = self.basic_vars[i];
                let (theta, l_sign) = if move_coeff > 0.0 && self.lb[v_i].is_finite() {
                    (
                        ((self.x_basic[i] - self.lb[v_i]).max(0.0)) / move_coeff,
                        -1.0,
                    )
                } else if move_coeff < 0.0 && self.ub[v_i].is_finite() {
                    (
                        ((self.ub[v_i] - self.x_basic[i]).max(0.0)) / (-move_coeff),
                        1.0,
                    )
                } else {
                    continue;
                };
                if theta <= harris_theta + 1e-12
                    && best_leave.is_none_or(|(_, ba, _, _)| a_i.abs() > ba.abs())
                {
                    best_leave = Some((i, a_i, theta, l_sign));
                }
            }

            if let Some(ref mut t) = t_ppiv {
                self.solve_telemetry.ratio_test_time_s += t.lap_s() * 64.0;
            }
            if best_leave.is_none() || (max_theta.is_finite() && max_theta < harris_theta - 1e-12) {
                let delta_q = enter_dir * max_theta;
                for (&i, &a_i) in self.alpha_q.indices.iter().zip(self.alpha_q.values.iter()) {
                    self.x_basic[i] -= a_i * delta_q;
                }
                self.set_var_status(
                    q,
                    if enter_dir > 0.0 {
                        VarStatus::AT_UPPER
                    } else {
                        VarStatus::AT_LOWER
                    },
                );
                if let Some(ref mut t) = t_ppiv {
                    self.solve_telemetry.pivot_update_time_s += t.lap_s() * 64.0;
                }
                self.iters += 1;
                primal_iters += 1;
                primal_stall = 0;
                continue;
            }

            let Some((p, pivot_ftran, theta, leaving_sign)) = best_leave else {
                return PhaseResult::NumericalError;
            };
            if theta <= 1e-12 {
                self.solve_telemetry.degenerate_pivots += 1;
                primal_stall += 1;
                if primal_stall >= max_primal_stall {
                    return PhaseResult::NumericalError;
                }
            } else {
                primal_stall = 0;
            }
            if pivot_ftran.abs() <= PIVOT_TOL {
                if self.factor.num_etas() > 0 {
                    self.refactorize_and_recompute(false, RefactorCause::Numerical);
                    continue;
                }
                return PhaseResult::NumericalError;
            }

            self.factor.btran_unit(p, &mut self.rho);
            if let Some(ref mut t) = t_ppiv {
                self.solve_telemetry.btran_time_s += t.lap_s() * 64.0;
            }
            self.compute_pivot_row();
            if let Some(ref mut t) = t_ppiv {
                self.solve_telemetry.pricing_time_s += t.lap_s() * 64.0;
            }

            let xq_old = self.nonbasic_val(q);
            let delta_xq = enter_dir * theta;
            for (&i, &a_i) in self.alpha_q.indices.iter().zip(self.alpha_q.values.iter()) {
                if i != p {
                    self.x_basic[i] -= a_i * delta_xq;
                }
            }
            self.x_basic[p] = xq_old + delta_xq;

            let v_p = self.basic_vars[p];
            let lambda = self.reduced_costs[q] / pivot_ftran;
            if lambda != 0.0 {
                for &j in &self.row_alpha_idx {
                    self.reduced_costs[j] -= lambda * self.row_alpha_vals[j];
                }
                for (&r, &v) in self.rho.indices.iter().zip(self.rho.values.iter()) {
                    self.dual_y[r] += lambda * v;
                }
            }
            self.reduced_costs[q] = 0.0;
            self.reduced_costs[v_p] = -lambda;

            self.basic_vars[p] = q;
            self.basic_lb[p] = self.lb[q];
            self.basic_ub[p] = self.ub[q];
            self.set_var_status(q, VarStatus::basic(p));
            let vp_status = if (self.ub[v_p] - self.lb[v_p]).abs() <= 1e-12 {
                VarStatus::FIXED
            } else if leaving_sign < 0.0 {
                VarStatus::AT_LOWER
            } else {
                VarStatus::AT_UPPER
            };
            self.set_var_status(v_p, vp_status);

            self.iters += 1;
            primal_iters += 1;
            crate::work::add(
                ((m / 4) + self.rho.len() + self.row_alpha_idx.len() + self.alpha_q.len() + 1)
                    as u64,
            );

            let ft_ok = self.factor.update_forrest_tomlin(p, pivot_ftran);
            if let Some(ref mut t) = t_ppiv {
                self.solve_telemetry.pivot_update_time_s += t.lap_s() * 64.0;
            }
            if !ft_ok || self.factor.needs_refactor(refactor_freq) {
                self.refactorize_and_recompute(
                    false,
                    if ft_ok {
                        RefactorCause::UpdateLimit
                    } else {
                        RefactorCause::Numerical
                    },
                );
            }
        }
    }

    pub(super) fn max_dual_infeas(&self) -> f64 {
        let mut max_inf = 0.0_f64;
        let var_inf = |v: usize| -> f64 {
            let d = self.reduced_costs[v];
            match self.var_status[v].kind() {
                VarStatusKind::AtLower => (-d).max(0.0),
                VarStatusKind::AtUpper => d.max(0.0),
                VarStatusKind::Zero => d.abs(),
                VarStatusKind::Basic(_) | VarStatusKind::Fixed => 0.0,
            }
        };
        if self.sift.active {
            let n = self.model.num_cols();
            for &v in &self.sift.work_cols {
                max_inf = max_inf.max(var_inf(v));
            }
            for v in n..self.model.num_total() {
                max_inf = max_inf.max(var_inf(v));
            }
            return max_inf;
        }
        for v in 0..self.model.num_total() {
            max_inf = max_inf.max(var_inf(v));
        }
        max_inf
    }

    #[inline]
    pub(super) fn refactor_freq(&self) -> usize {
        (self.model.num_rows() / 3).clamp(32, MAX_REFACTOR_FREQ)
    }

    pub(super) fn dual_tol(&self) -> f64 {
        self.config.dual_tol * (1.0 + 1e-3 * self.max_abs_cost).min(1e3)
    }

    pub(super) fn nonbasic_val(&self, v: usize) -> f64 {
        match self.var_status[v].kind() {
            VarStatusKind::AtLower | VarStatusKind::Fixed => self.lb[v],
            VarStatusKind::AtUpper => self.ub[v],
            VarStatusKind::Zero | VarStatusKind::Basic(_) => 0.0,
        }
    }

    pub(super) fn current_min_obj(&self) -> f64 {
        let mut obj = self.model.min_obj_offset();
        for p in 0..self.model.num_rows() {
            let v = self.basic_vars[p];
            if self.cost[v] != 0.0 {
                obj += self.cost[v] * self.x_basic[p];
            }
        }
        if self.sift.active {
            obj += self.sift.excluded_obj;
            let n = self.model.num_cols();
            for &v in &self.sift.work_cols {
                if !self.var_status[v].is_basic() && self.cost[v] != 0.0 {
                    obj += self.cost[v] * self.nonbasic_val(v);
                }
            }
            for v in n..self.model.num_total() {
                if !self.var_status[v].is_basic() && self.cost[v] != 0.0 {
                    obj += self.cost[v] * self.nonbasic_val(v);
                }
            }
            return obj;
        }
        for v in 0..self.model.num_total() {
            if !self.var_status[v].is_basic() && self.cost[v] != 0.0 {
                obj += self.cost[v] * self.nonbasic_val(v);
            }
        }
        obj
    }

    fn apply_cost_perturbation(&mut self) -> f64 {
        let base_mag = (1e-6 * self.max_abs_cost).clamp(1e-6, 1e-4);
        if self.sift.active {
            self.sift_apply_cost_perturbation(base_mag);
            return base_mag;
        }
        for v in 0..self.model.num_total() {
            let shift = match self.var_status[v].kind() {
                VarStatusKind::AtLower => {
                    let u = self.next_rand_unit();
                    base_mag * (0.25 + u)
                }
                VarStatusKind::AtUpper => {
                    let u = self.next_rand_unit();
                    -base_mag * (0.25 + u)
                }
                VarStatusKind::Basic(_) | VarStatusKind::Fixed | VarStatusKind::Zero => 0.0,
            };
            if shift != 0.0 {
                self.cost[v] += shift;
                self.reduced_costs[v] += shift;
            }
        }
        base_mag
    }

    pub(super) fn next_rand_unit(&mut self) -> f64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        (x >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }

    fn eval_unscaled_safe_dual_into(
        &mut self,
        obj_override: Option<&[f64]>,
        want_safe_bound: bool,
        need_rc: bool,
    ) -> Option<f64> {
        let m = self.model.num_rows();
        let row_scale = self.model.row_scale();
        let (lhs, rhs) = (self.model.orig_row_lhs(), self.model.orig_row_rhs());
        let mut row_duals = std::mem::take(&mut self.safe_dual_scratch.row_duals);
        row_duals.resize(m, 0.0);
        for i in 0..m {
            row_duals[i] = clamp_row_dual(self.dual_y[i] * row_scale[i], lhs[i], rhs[i]);
        }
        let safe_in = SafeDualInput::from_model(
            &self.model,
            &self.cur_col_lb,
            &self.cur_col_ub,
            obj_override,
        );
        let (safe, col_stats) = eval_unscaled_rc_and_safe_dual_into(
            &safe_in,
            &row_duals,
            want_safe_bound,
            need_rc,
            &mut self.safe_dual_scratch,
        );
        self.safe_dual_scratch.row_duals = row_duals;
        self.solve_telemetry.safe_dual_fast_cols += col_stats.fast_cols;
        self.solve_telemetry.safe_dual_exact_cols += col_stats.exact_cols;
        safe
    }

    fn try_recover_cert_into(
        &mut self,
        obj_override: Option<&[f64]>,
        need_rc: bool,
        safe: &mut Option<f64>,
    ) {
        let safe_in = SafeDualInput::from_model(
            &self.model,
            &self.cur_col_lb,
            &self.cur_col_ub,
            obj_override,
        );
        let base_duals = std::mem::take(&mut self.safe_dual_scratch.row_duals);
        let base_rc_vec = if need_rc {
            Some(std::mem::take(&mut self.safe_dual_scratch.rc))
        } else {
            None
        };
        let basis = RecoverBasis {
            base_duals: &base_duals,
            base_rc: base_rc_vec.as_deref(),
            basic_vars: &self.basic_vars,
            col_scale: self.model.col_scale(),
            row_scale: self.model.row_scale(),
        };
        let factor = &mut self.factor;
        let recovered = try_recover_safe_dual_into(
            &safe_in,
            &basis,
            need_rc,
            &mut self.safe_dual_scratch,
            |dy| {
                factor.btran_dense(dy);
            },
        );
        if let Some(bound) = recovered {
            *safe = Some(bound);
        } else {
            self.safe_dual_scratch.row_duals = base_duals;
            if let Some(rc) = base_rc_vec {
                self.safe_dual_scratch.rc = rc;
            }
        }
    }

    fn unscaled_duals_and_safe_bound_into(
        &mut self,
        obj_override: Option<&[f64]>,
        mode: SafeDualMode,
        need_rc: bool,
    ) -> Option<f64> {
        let want_safe_bound = !matches!(mode, SafeDualMode::Skip);
        let sd_mark = want_safe_bound.then(crate::profiler::ProfileMark::start);
        let mut safe = self.eval_unscaled_safe_dual_into(obj_override, want_safe_bound, need_rc);
        let mut tried_recover = false;
        if matches!(mode, SafeDualMode::RecoverBeforeRefactor) && safe.is_none() {
            tried_recover = true;
            self.solve_telemetry.safe_dual_recover_calls += 1;
            self.try_recover_cert_into(obj_override, need_rc, &mut safe);
        }
        let mut refactored = false;
        if matches!(
            mode,
            SafeDualMode::AllowRefactor | SafeDualMode::RecoverBeforeRefactor
        ) && safe.is_none()
            && self.factor.num_etas() > 0
        {
            refactored = true;
            self.solve_telemetry.safe_dual_refactor_calls += 1;
            self.refactorize_and_recompute(false, RefactorCause::Certificate);
            safe = self.eval_unscaled_safe_dual_into(obj_override, true, need_rc);
        }
        if want_safe_bound && safe.is_none() && (!tried_recover || refactored) {
            self.solve_telemetry.safe_dual_recover_calls += 1;
            self.try_recover_cert_into(obj_override, need_rc, &mut safe);
        }
        if let Some(mark) = sd_mark {
            let (dt, dw) = mark.elapsed();
            self.solve_telemetry.safe_dual_calls += 1;
            self.solve_telemetry.safe_dual_time_s += dt;
            self.solve_telemetry.safe_dual_work =
                self.solve_telemetry.safe_dual_work.saturating_add(dw);
        }
        safe
    }

    fn compute_current_safe_min_dual_no_refactor(
        &mut self,
        obj_override: Option<&[f64]>,
    ) -> Option<f64> {
        self.unscaled_duals_and_safe_bound_into(obj_override, SafeDualMode::CurrentBasis, false)
    }

    pub(super) fn compute_current_safe_min_dual(
        &mut self,
        obj_override: Option<&[f64]>,
    ) -> Option<f64> {
        self.unscaled_duals_and_safe_bound_into(
            obj_override,
            SafeDualMode::RecoverBeforeRefactor,
            false,
        )
    }

    fn build_solution(&mut self, status: LpStatus, obj_override: Option<&[f64]>) -> LpSolution {
        let t_build = Timer::start();
        let sd_before = self.solve_telemetry.safe_dual_time_s;
        let n = self.model.num_cols();
        let col_scale = self.model.col_scale();
        let mut primal = vec![0.0_f64; n];
        for j in 0..n {
            let scaled_x = self.var_status[j]
                .basic_pos()
                .map_or_else(|| self.nonbasic_val(j), |p| self.x_basic[p]);
            let mut x = scaled_x * col_scale[j];
            if x < self.cur_col_lb[j] && self.cur_col_lb[j] - x <= 1e-7 {
                x = self.cur_col_lb[j];
            } else if x > self.cur_col_ub[j] && x - self.cur_col_ub[j] <= 1e-7 {
                x = self.cur_col_ub[j];
            }
            primal[j] = x;
        }
        let safe_mode = if self.config.skip_safe_dual
            || !matches!(
                status,
                LpStatus::Optimal
                    | LpStatus::DualCutoff
                    | LpStatus::IterationLimit
                    | LpStatus::TimeLimit
            ) {
            SafeDualMode::Skip
        } else if self.config.recover_safe_dual_before_refactor {
            SafeDualMode::RecoverBeforeRefactor
        } else {
            SafeDualMode::AllowRefactor
        };
        let min_safe_dual = self.unscaled_duals_and_safe_bound_into(obj_override, safe_mode, true);
        let row_duals = self.safe_dual_scratch.row_duals.clone();
        let reduced_costs = self.safe_dual_scratch.rc.clone();
        let active_obj = obj_override.unwrap_or_else(|| self.model.orig_obj());
        let min_primal_obj = match status {
            LpStatus::Optimal => {
                self.model.min_obj_offset() + (0..n).map(|j| active_obj[j] * primal[j]).sum::<f64>()
            }
            LpStatus::Infeasible => f64::INFINITY,
            LpStatus::Unbounded => f64::NEG_INFINITY,
            _ => self.current_min_obj(),
        };
        let orig_sense = self.model.orig_sense();
        let basis = Basis {
            basic_vars: self.basic_vars.clone(),
            var_status: self.var_status.clone(),
            dse_weights: Some(self.dse_weights.clone()),
        };
        let farkas_ray = (status == LpStatus::Infeasible)
            .then(|| self.last_farkas_ray.clone())
            .flatten();
        let sd_delta = self.solve_telemetry.safe_dual_time_s - sd_before;
        self.solve_telemetry.setup_teardown_time_s += (t_build.elapsed_s() - sd_delta).max(0.0);
        LpSolution {
            status,
            obj_value: to_orig_obj_sense(orig_sense, min_primal_obj),
            safe_dual_bound: min_safe_dual
                .map(|min_db| ExactLpDual(to_orig_obj_sense(orig_sense, min_db))),
            primal,
            row_duals,
            reduced_costs,
            basis,
            farkas_ray,
            iters: self.iters,
            telemetry: self.solve_telemetry,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ColIdx;
    use crate::lp::{solve_lp, solve_lp_with_basis};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    #[test]
    fn solves_bounded_and_ranged_lp_to_exact_optimum() {
        // min -5 x0 - 4 x1
        // s.t. 6 x0 + 4 x1 <= 24
        //      1 x0 + 2 x1 <= 6
        //      -1 x0 + 1 x1 <= 1
        //      0 <= x0 <= 10, 0 <= x1 <= 2
        // Optimal: x0 = 3, x1 = 1.5, obj = -21.0
        let prob = MipProblem::new(
            "tiny_lp".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: -5.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 2.0,
                    obj: -4.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "r0".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 24.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![6.0, 4.0],
                },
                ConstraintRow {
                    name: "r1".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 6.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 2.0],
                },
                ConstraintRow {
                    name: "r2".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![-1.0, 1.0],
                },
            ],
        );

        let lp = LpProblem::from_mip(&prob, None, None);
        let sol = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!((sol.obj_value - (-21.0)).abs() < 1e-9);
        assert!((sol.primal[0] - 3.0).abs() < 1e-9);
        assert!((sol.primal[1] - 1.5).abs() < 1e-9);
        assert!((sol.safe_dual_bound.map_or(0.0, ExactLpDual::value) - (-21.0)).abs() < 1e-7);

        // Warm-start child branch: x1 <= 1.0 -> optimal x0 = 10/3, x1 = 1, obj = -62/3
        let mut child_lp = lp.clone();
        child_lp.col_ub[1] = 1.0;
        let child_sol = solve_lp_with_basis(&child_lp, &sol.basis, &LpConfig::default());
        assert_eq!(child_sol.status, LpStatus::Optimal);
        assert!((child_sol.obj_value - (-62.0 / 3.0)).abs() < 1e-8);
        assert!(child_sol.iters <= 3);

        // Verify persistent DualSimplexSolver matches across bound changes and obj override.
        let mut persistent = DualSimplexSolver::new(&lp, true);
        let s0 = persistent.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &LpConfig::default());
        assert_eq!(s0.status, LpStatus::Optimal);
        assert!((s0.obj_value - (-21.0)).abs() < 1e-9);
        let s1 = persistent.solve_with_bounds(
            &child_lp.col_lb,
            &child_lp.col_ub,
            Some(&s0.basis),
            &LpConfig::default(),
        );
        assert_eq!(s1.status, LpStatus::Optimal);
        assert!((s1.obj_value - (-62.0 / 3.0)).abs() < 1e-8);
        // Custom objective min +x0 + x1 -> optimal at (0, 0), obj = 0.
        let s2 = persistent.solve_with_bounds_and_obj(
            &lp.col_lb,
            &lp.col_ub,
            Some(&[1.0, 1.0]),
            Some(&s1.basis),
            &LpConfig::default(),
        );
        assert_eq!(s2.status, LpStatus::Optimal);
        assert!(s2.obj_value.abs() < 1e-9);
        // Back to original objective and bounds -> exact -21.0.
        let s3 = persistent.solve_with_bounds(
            &lp.col_lb,
            &lp.col_ub,
            Some(&s2.basis),
            &LpConfig::default(),
        );
        assert_eq!(s3.status, LpStatus::Optimal);
        assert!((s3.obj_value - (-21.0)).abs() < 1e-9);
    }

    #[test]
    fn handles_free_vars_equality_rows_infeasible_and_unbounded() {
        // Free variable x0, equality x0 + x1 = 5, x1 >= 0, min 2 x0 + 5 x1 -> unbounded!
        let unbd = MipProblem::new(
            "unbd".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Continuous,
                    lb: f64::NEG_INFINITY,
                    ub: f64::INFINITY,
                    obj: 2.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: f64::INFINITY,
                    obj: 5.0,
                },
            ],
            vec![ConstraintRow {
                name: "eq".to_string(),
                sense: RowSense::Eq,
                lhs: 5.0,
                rhs: 5.0,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            }],
        );
        // Wait: x0 = 5 - x1, obj = 2(5 - x1) + 5 x1 = 10 + 3 x1 >= 10 (bounded at x1=0, x0=5!).
        let lp_bounded = LpProblem::from_mip(&unbd, None, None);
        let sol_b = solve_lp(&lp_bounded, &LpConfig::default());
        assert_eq!(sol_b.status, LpStatus::Optimal);
        assert!((sol_b.obj_value - 10.0).abs() < 1e-9);
        assert!((sol_b.primal[0] - 5.0).abs() < 1e-9);
        assert!((sol_b.primal[1] - 0.0).abs() < 1e-9);

        // Now flip obj of x1 to 1.0: obj = 10 - x1 -> truly unbounded!
        let mut lp_unbd = lp_bounded.clone();
        lp_unbd.obj[1] = 1.0;
        let sol_u = solve_lp(&lp_unbd, &LpConfig::default());
        assert_eq!(sol_u.status, LpStatus::Unbounded);

        // Infeasible LP: x0 + x1 = 5, x0 + x1 <= 4.
        let mut lp_inf = lp_bounded;
        lp_inf.add_row(&[0, 1], &[1.0, 1.0], f64::NEG_INFINITY, 4.0);
        let sol_i = solve_lp(&lp_inf, &LpConfig::default());
        assert_eq!(sol_i.status, LpStatus::Infeasible);
        assert!(
            sol_i.farkas_ray.is_some(),
            "infeasible LP should return Farkas ray"
        );
        if let Some(ray) = sol_i.farkas_ray {
            let mut b = 0.0_f64;
            let mut a = vec![0.0_f64; lp_inf.num_cols];
            for (r, yr) in ray {
                b += if yr > 0.0 {
                    yr * lp_inf.row_rhs[r]
                } else {
                    yr * lp_inf.row_lhs[r]
                };
                for pos in lp_inf.row_starts[r]..lp_inf.row_starts[r + 1] {
                    a[lp_inf.row_cols[pos]] += yr * lp_inf.row_vals[pos];
                }
            }
            let min_act: f64 = a
                .iter()
                .enumerate()
                .map(|(j, &aj)| {
                    if aj > 0.0 {
                        aj * lp_inf.col_lb[j]
                    } else if aj < 0.0 {
                        aj * lp_inf.col_ub[j]
                    } else {
                        0.0
                    }
                })
                .sum();
            assert!(
                min_act > b + 1e-6,
                "Farkas ray must certify infeasibility: min_act={min_act} <= b={b}"
            );
        }
    }

    #[test]
    fn warm_starts_after_appending_cut_row() {
        // min -x0 - x1 s.t. x0 + x1 <= 2.5, x0 <= 1.5, x1 <= 1.5, x >= 0 -> obj = -2.5
        let prob = MipProblem::new(
            "cut_test".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 1.5,
                    obj: -1.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 1.5,
                    obj: -1.0,
                },
            ],
            vec![ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.5,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            }],
        );
        let mut lp = LpProblem::from_mip(&prob, None, None);
        let sol1 = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol1.status, LpStatus::Optimal);
        assert!((sol1.obj_value - (-2.5)).abs() < 1e-9);

        // Append cut x0 + x1 <= 2.0 and warm-start!
        lp.add_row(&[0, 1], &[1.0, 1.0], f64::NEG_INFINITY, 2.0);
        let mut basis = sol1.basis;
        basis.extend_for_new_rows(lp.num_cols, 1);
        let sol2 = solve_lp_with_basis(&lp, &basis, &LpConfig::default());
        assert_eq!(sol2.status, LpStatus::Optimal);
        assert!((sol2.obj_value - (-2.0)).abs() < 1e-9);
        assert!(sol2.iters <= 2);
    }

    #[test]
    fn triangular_crash_basis_and_degenerate_lp_solve_accurately() {
        // 48-row equality chain (triggers m >= 32 triangular crash basis) plus
        // duplicate zero-cost / tied-cost columns to stress dual degeneracy & cleanup.
        let m = 48usize;
        let mut vars = Vec::new();
        for i in 0..m {
            vars.push(Variable {
                name: format!("x{i}"),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 10.0,
                obj: 0.0,
            });
            // Tied-cost parallel columns with same objective = 1.0 to create heavy dual degeneracy.
            vars.push(Variable {
                name: format!("y{i}"),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 5.0,
                obj: 1.0,
            });
            vars.push(Variable {
                name: format!("z{i}"),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 5.0,
                obj: 1.0,
            });
        }
        let mut rows = Vec::new();
        for i in 0..m {
            let mut cols = vec![
                ColIdx((3 * i) as u32),
                ColIdx((3 * i + 1) as u32),
                ColIdx((3 * i + 2) as u32),
            ];
            let mut vals = vec![1.0, 1.0, 1.0];
            if i > 0 {
                cols.push(ColIdx((3 * (i - 1)) as u32));
                vals.push(-0.5);
            }
            // Equality rows: x_i + y_i + z_i - 0.5 x_{i-1} = 2.0
            rows.push(ConstraintRow {
                name: format!("eq{i}"),
                sense: RowSense::Eq,
                lhs: 2.0,
                rhs: 2.0,
                cols,
                vals,
            });
        }
        // Capacity cap on x_i forcing y_i + z_i >= 1.0 for every i -> optimal obj = m * 1.0 = 48.0.
        for i in 0..m {
            let mut cols = vec![ColIdx((3 * i) as u32)];
            let mut vals = vec![1.0];
            if i > 0 {
                cols.push(ColIdx((3 * (i - 1)) as u32));
                vals.push(-0.5);
            }
            rows.push(ConstraintRow {
                name: format!("cap{i}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.0,
                cols,
                vals,
            });
        }

        let prob = MipProblem::new(
            "crash_degen".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let sol = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!(
            (sol.obj_value - 48.0).abs() < 1e-6,
            "expected obj=48.0, got {}",
            sol.obj_value
        );
    }

    #[test]
    fn safe_dual_bound_handles_tiny_reduced_cost_and_large_bounds() {
        // Astra counterexample: min -1e-13 * x, 0 <= x <= 1e12 -> optimal = -0.1.
        // Test both direct compute_safe_dual_bound and full LP solve (0-row and 1-row).
        let db_direct = compute_safe_dual_bound(0.0, (&[0.0], &[1e12]), (&[], &[]), &[], &[-1e-13]);
        assert!(
            db_direct.is_some_and(|v| v <= -0.1 + 1e-12),
            "safe dual bound must be <= -0.1, got {db_direct:?}"
        );

        // Full LP with a redundant row so it goes through DualSimplexSolver.
        let prob = MipProblem::new(
            "tiny_cost_large_ub".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![Variable {
                name: "x".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 1e12,
                obj: -1e-13,
            }],
            vec![ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2e12,
                cols: vec![ColIdx(0)],
                vals: vec![1.0],
            }],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let sol = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!(
            sol.safe_dual_bound
                .is_some_and(|db| db.value() <= -0.1 + 1e-12),
            "safe dual bound must be Some(<= -0.1), got {:?}",
            sol.safe_dual_bound
        );

        // Zero-row LP variant: min -1e-13 * x, 0 <= x <= 1e12.
        let prob_zero_row = MipProblem::new(
            "tiny_cost_zero_row".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![Variable {
                name: "x".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 1e12,
                obj: -1e-13,
            }],
            vec![],
        );
        let lp0 = LpProblem::from_mip(&prob_zero_row, None, None);
        let sol0 = solve_lp(&lp0, &LpConfig::default());
        assert_eq!(sol0.status, LpStatus::Optimal);
        assert!(
            (sol0.obj_value - (-0.1)).abs() < 1e-9,
            "zero-row LP obj must be -0.1, got {}",
            sol0.obj_value
        );
        assert!(
            sol0.safe_dual_bound
                .is_some_and(|db| db.value() <= -0.1 + 1e-12),
            "zero-row safe dual bound must be <= -0.1, got {:?}",
            sol0.safe_dual_bound
        );
    }

    #[test]
    fn safe_dual_bound_rejects_unbounded_var_with_tiny_reduced_cost() {
        // Unbounded above variable x >= 0 with tiny negative reduced cost -1e-14 (and -1e-9):
        // dual objective is -inf, so safe_dual_bound MUST return None.
        let db_tiny =
            compute_safe_dual_bound(0.0, (&[0.0], &[f64::INFINITY]), (&[], &[]), &[], &[-1e-14]);
        assert!(
            db_tiny.is_none(),
            "unbounded var with d=-1e-14 must return None, got {db_tiny:?}"
        );

        let db_small =
            compute_safe_dual_bound(0.0, (&[0.0], &[f64::INFINITY]), (&[], &[]), &[], &[-1e-9]);
        assert!(
            db_small.is_none(),
            "unbounded var with d=-1e-9 must return None, got {db_small:?}"
        );

        // Unbounded below variable x <= 0 with tiny positive reduced cost +1e-14:
        let db_lb = compute_safe_dual_bound(
            0.0,
            (&[f64::NEG_INFINITY], &[0.0]),
            (&[], &[]),
            &[],
            &[1e-14],
        );
        assert!(
            db_lb.is_none(),
            "unbounded-below var with d=+1e-14 must return None, got {db_lb:?}"
        );

        // Non-finite dual / reduced cost must return None.
        let db_nan = compute_safe_dual_bound(0.0, (&[0.0], &[1.0]), (&[], &[]), &[], &[f64::NAN]);
        assert!(db_nan.is_none(), "NaN reduced cost must return None");

        let db_inf_y = compute_safe_dual_bound(
            0.0,
            (&[0.0], &[1.0]),
            (&[0.0], &[1.0]),
            &[f64::INFINITY],
            &[0.0],
        );
        assert!(db_inf_y.is_none(), "infinite row dual must return None");

        // Clamping one-sided <= row dual (+1e-9 -> 0.0) before computing reduced costs.
        let raw_y = [1e-9_f64];
        let clamped_y = [clamp_row_dual(raw_y[0], f64::NEG_INFINITY, 5.0)];
        assert_eq!(clamped_y[0], 0.0);
        let safe_in = SafeDualInput {
            min_obj_offset: 0.0,
            obj: &[2.0],
            col_lb: &[1.0],
            col_ub: &[f64::INFINITY],
            row_lhs: &[f64::NEG_INFINITY],
            row_rhs: &[5.0],
            col_starts: &[0, 1],
            col_rows: &[0],
            col_vals: &[1.0],
            row_starts: &[],
            row_cols: &[],
            row_vals: &[],
            all_vals_finite_nz: true,
            nonzero_obj_cols: None,
        };
        let mut scratch = SafeDualScratch::default();
        let (db, _) =
            eval_unscaled_rc_and_safe_dual_into(&safe_in, &clamped_y, true, true, &mut scratch);
        let rc = &scratch.rc;
        assert!((rc[0] - 2.0).abs() < 1e-15);
        assert!(
            db.is_some_and(|v| (v - 2.0).abs() < 1e-12),
            "clamped <= row dual must produce valid bound 2.0, got {db:?}"
        );
    }

    #[test]
    fn dual_cutoff_does_not_return_optimal_with_infeasible_primal() {
        // Astra counterexample: min x, x >= 1, 0 <= x <= 2, solved with dual_obj_cutoff = -1.0.
        // At iter 0, dual basis has cur_obj = 0.0 > -1.0 and x = 0.0 (violates x >= 1!).
        // Must return LpStatus::DualCutoff (never Optimal) with certified safe_dual_bound >= -1.0.
        let prob = MipProblem::new(
            "dual_cutoff_counterexample".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![Variable {
                name: "x".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 2.0,
                obj: 1.0,
            }],
            vec![ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0)],
                vals: vec![1.0],
            }],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let cfg = LpConfig {
            dual_obj_cutoff: Some(-1.0),
            ..LpConfig::default()
        };
        let sol = solve_lp(&lp, &cfg);
        assert_eq!(
            sol.status,
            LpStatus::DualCutoff,
            "dual cutoff must return DualCutoff, got {:?} with x={:?}",
            sol.status,
            sol.primal
        );
        assert!(
            sol.safe_dual_bound.is_some_and(|db| db.value() >= -1.0),
            "dual cutoff must return a valid safe_dual_bound >= cutoff, got {:?}",
            sol.safe_dual_bound
        );
        let tel = sol.telemetry;
        assert_eq!(
            tel.refactor_basis_change
                + tel.refactor_update_limit
                + tel.refactor_numerical
                + tel.refactor_certificate,
            tel.refactorizations
        );
        assert!(tel.refactor_basis_change >= 1);
        assert_eq!(
            tel.refactor_certificate, 0,
            "clean cold-start DualCutoff certifies directly via weak duality without extra Certificate refactor"
        );
    }

    #[test]
    fn short_warm_starts_record_sampled_pivot_timings() {
        // Repeatedly warm-start a tiny LP taking ~1-2 pivots per solve until >= 64 total pivots.
        // Persistent cross-solve sampling must record nonzero btran, pricing, and ftran timings.
        let prob = MipProblem::new(
            "short_warm_tel".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: -5.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 2.0,
                    obj: -4.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "r0".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 24.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![6.0, 4.0],
                },
                ConstraintRow {
                    name: "r1".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 6.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 2.0],
                },
            ],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let mut solver = DualSimplexSolver::new(&lp, true);
        let cfg = LpConfig::default();

        let s0 = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &cfg);
        assert_eq!(s0.status, LpStatus::Optimal);
        let base_basis = s0.basis.clone();
        let mut total_iters = s0.iters;
        let mut cur_basis = base_basis;

        // Alternate ub[1] between 0.5 and 2.0 to force 1-2 pivots per warm-start solve.
        let mut ub_a = lp.col_ub.clone();
        ub_a[1] = 0.5;
        let ub_b = lp.col_ub.clone();
        let mut step = 0usize;
        while total_iters < 80 {
            let ub = if step.is_multiple_of(2) { &ub_a } else { &ub_b };
            let s = solver.solve_with_bounds(&lp.col_lb, ub, Some(&cur_basis), &cfg);
            assert_eq!(s.status, LpStatus::Optimal);
            assert!(s.iters < 64, "each warm start should be short (<64 iters)");
            total_iters += s.iters;
            cur_basis = s.basis;
            step += 1;
            assert!(step < 200, "expected >= 80 total pivots across warm starts");
        }

        let tel = solver.take_telemetry();
        for (name, val) in [
            ("btran", tel.btran_time_s),
            ("pricing", tel.pricing_time_s),
            ("ratio_test", tel.ratio_test_time_s),
            ("leaving_row", tel.leaving_row_time_s),
            ("pivot_update", tel.pivot_update_time_s),
            ("setup_teardown", tel.setup_teardown_time_s),
            ("ftran", tel.ftran_time_s),
        ] {
            assert!(
                val > 0.0 && val.is_finite(),
                "expected nonzero finite {name}_time_s over {total_iters} pivots, got {val}"
            );
        }
        assert!(tel.recompute_time_s >= 0.0 && tel.recompute_time_s.is_finite());
        assert_eq!(
            tel.refactor_basis_change
                + tel.refactor_update_limit
                + tel.refactor_numerical
                + tel.refactor_certificate,
            tel.refactorizations,
            "refactorization cause counters must partition total refactorizations"
        );
    }

    #[test]
    fn shifted_safe_dual_recovers_finite_bound_with_unbounded_basic_var() {
        // Basic variable y >= 0 (ub = +inf) with non-power-of-two coefficients so BTRAN yields
        // tiny floating-point cancellation on y's reduced cost: shifted dual must certify a valid
        // finite lower bound <= exact optimum without relaxing Neumaier-Shcherbina soundness.
        let prob = MipProblem::new(
            "unbd_basic_safe_dual".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: 1.0,
                },
                Variable {
                    name: "y".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: f64::INFINITY,
                    obj: 3.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "r0".to_string(),
                    sense: RowSense::Ge,
                    lhs: 7.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 3.0],
                },
                ConstraintRow {
                    name: "r1".to_string(),
                    sense: RowSense::Ge,
                    lhs: 11.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![7.0, 1.0],
                },
            ],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let sol = solve_lp(&lp, &LpConfig::default());
        assert_eq!(sol.status, LpStatus::Optimal);
        // Exact optimum at intersection: x + 3y = 7, 7x + y = 11 -> x = 1.3, y = 1.9, obj = 7.0.
        let Some(db) = sol.safe_dual_bound.map(ExactLpDual::value) else {
            assert!(
                sol.safe_dual_bound.is_some(),
                "must recover finite safe dual bound with unbounded basic variable"
            );
            return;
        };
        assert!(
            (7.0 - 1e-5..=7.0 + 1e-12).contains(&db),
            "expected valid safe dual bound near 7.0, got {db}"
        );
    }

    #[test]
    fn clone_shares_arc_model_and_isolates_workspace_mutations() {
        let prob = MipProblem::new(
            "shared_arc_isolation".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: -5.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 2.0,
                    obj: -4.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "r0".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 24.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![6.0, 4.0],
                },
                ConstraintRow {
                    name: "r1".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 6.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 2.0],
                },
                ConstraintRow {
                    name: "r2".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![-1.0, 1.0],
                },
            ],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let cfg = LpConfig::default();

        let mut original = DualSimplexSolver::new(&lp, true);
        let mut control = DualSimplexSolver::new(&lp, true);
        let root_sol = original.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &cfg);
        let ctrl_root = control.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &cfg);
        assert_eq!(root_sol.status, LpStatus::Optimal);
        assert!((root_sol.obj_value - (-21.0)).abs() < 1e-9);
        assert_sols_bit_identical(&root_sol, &ctrl_root);

        let mut cloned = original.clone();
        let mut fresh = original.clone_fresh_workspace();
        assert!(Arc::ptr_eq(
            &original.shared_model(),
            &cloned.shared_model()
        ));
        assert!(Arc::ptr_eq(&original.shared_model(), &fresh.shared_model()));

        // Mutate bounds & objective heavily on the clone and fresh workspace.
        let mut tight_ub = lp.col_ub.clone();
        tight_ub[1] = 1.0;
        let clone_sol =
            cloned.solve_with_bounds(&lp.col_lb, &tight_ub, Some(&root_sol.basis), &cfg);
        assert_eq!(clone_sol.status, LpStatus::Optimal);
        assert!((clone_sol.obj_value - (-62.0 / 3.0)).abs() < 1e-8);

        let override_sol =
            cloned.solve_with_bounds_and_obj(&lp.col_lb, &lp.col_ub, Some(&[1.0, 1.0]), None, &cfg);
        assert_eq!(override_sol.status, LpStatus::Optimal);
        assert!(override_sol.obj_value.abs() < 1e-9);

        let fresh_sol = fresh.solve_with_bounds(&[0.0, 0.0], &[0.0, 2.0], None, &cfg);
        assert_eq!(fresh_sol.status, LpStatus::Optimal);
        assert!((fresh_sol.obj_value - (-4.0)).abs() < 1e-9);

        // Original solver state must remain completely unaffected and bit-identical to `control`.
        let orig_again =
            original.solve_with_bounds(&lp.col_lb, &lp.col_ub, Some(&root_sol.basis), &cfg);
        let ctrl_again =
            control.solve_with_bounds(&lp.col_lb, &lp.col_ub, Some(&ctrl_root.basis), &cfg);
        assert_eq!(orig_again.status, LpStatus::Optimal);
        assert_sols_bit_identical(&orig_again, &ctrl_again);
        assert_eq!(orig_again.iters, 0);
    }

    fn assert_sols_bit_identical(a: &LpSolution, b: &LpSolution) {
        assert_eq!(a.status, b.status);
        assert_eq!(a.iters, b.iters);
        assert_eq!(a.obj_value.to_bits(), b.obj_value.to_bits());
        assert_eq!(
            a.safe_dual_bound.map(|d| d.value().to_bits()),
            b.safe_dual_bound.map(|d| d.value().to_bits())
        );
        for (&va, &vb) in a.primal.iter().zip(b.primal.iter()) {
            assert_eq!(va.to_bits(), vb.to_bits());
        }
        for (&va, &vb) in a.row_duals.iter().zip(b.row_duals.iter()) {
            assert_eq!(va.to_bits(), vb.to_bits());
        }
        for (&va, &vb) in a.reduced_costs.iter().zip(b.reduced_costs.iter()) {
            assert_eq!(va.to_bits(), vb.to_bits());
        }
    }

    #[test]
    fn from_shared_model_matches_new_bit_identically() {
        let prob = MipProblem::new(
            "shared_model_equivalence".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            3.25,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 100.0,
                    obj: -2.5,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 50.0,
                    obj: -7.0,
                },
                Variable {
                    name: "x2".to_string(),
                    var_type: VarType::Continuous,
                    lb: 1.0,
                    ub: 20.0,
                    obj: 1.25,
                },
            ],
            vec![
                ConstraintRow {
                    name: "r0".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 5000.0,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                    vals: vec![1e3, 2e2, 5.0],
                },
                ConstraintRow {
                    name: "r1".to_string(),
                    sense: RowSense::Ge,
                    lhs: 10.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                    vals: vec![0.01, 1.5, 2.0],
                },
                ConstraintRow {
                    name: "r2".to_string(),
                    sense: RowSense::Eq,
                    lhs: 12.0,
                    rhs: 12.0,
                    cols: vec![ColIdx(0), ColIdx(2)],
                    vals: vec![2.0, 3.0],
                },
            ],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let cfg = LpConfig::default();

        // Scaled path: `ScaledLpModel::from_lp` vs `DualSimplexSolver::new(&lp, true)`.
        let shared = ScaledLpModel::from_lp(&lp);
        let mut s_shared = DualSimplexSolver::from_shared_model(Arc::clone(&shared));
        let mut s_direct = DualSimplexSolver::new(&lp, true);
        assert!(Arc::ptr_eq(&s_shared.shared_model(), &shared));

        let sol_shared = s_shared.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &cfg);
        let sol_direct = s_direct.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &cfg);
        assert_eq!(sol_shared.status, LpStatus::Optimal);
        assert_sols_bit_identical(&sol_shared, &sol_direct);

        // Unscaled path: `ScaledLpModel::from_lp_with_scaling(&lp, false)` vs `new(&lp, false)`.
        let unscaled_model = ScaledLpModel::from_lp_with_scaling(&lp, false);
        let mut s_u_shared = DualSimplexSolver::from_shared_model(unscaled_model);
        let mut s_u_direct = DualSimplexSolver::new(&lp, false);
        let sol_u_shared = s_u_shared.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &cfg);
        let sol_u_direct = s_u_direct.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &cfg);
        assert_eq!(sol_u_shared.status, LpStatus::Optimal);
        assert_sols_bit_identical(&sol_u_shared, &sol_u_direct);
    }

    #[test]
    fn bound_flip_telemetry_and_deterministic_repeatability() {
        // Build both a small (dense flip path) and a large hyper-sparse (`m = 420 >= MIN_HYPERSPARSE_DIM`)
        // block-diagonal LP with tightly bounded variables to exercise both dense and ordered-sparse
        // bound-flip FTRAN paths, verify telemetry recording, and confirm deterministic repeatability.
        for &num_blocks in &[4usize, 140usize] {
            let m = num_blocks * 3;
            let n = num_blocks * 9;
            let mut vars = Vec::with_capacity(n);
            for b in 0..num_blocks {
                for k in 0..9usize {
                    let obj = if k % 2 == 0 {
                        -1.0 - ((b + k) % 5) as f64 * 0.4
                    } else {
                        0.5 + ((b * 3 + k) % 4) as f64 * 0.3
                    };
                    vars.push(Variable {
                        name: format!("x_{b}_{k}"),
                        var_type: VarType::Continuous,
                        lb: 0.0,
                        ub: 0.5 + (k % 3) as f64 * 0.25,
                        obj,
                    });
                }
            }
            let mut rows = Vec::with_capacity(m);
            for b in 0..num_blocks {
                let base = (b * 9) as u32;
                rows.push(ConstraintRow {
                    name: format!("r_{b}_0"),
                    sense: RowSense::Ge,
                    lhs: 3.2,
                    rhs: f64::INFINITY,
                    cols: (0u32..6).map(|k| ColIdx(base + k)).collect(),
                    vals: vec![1.0, 1.2, 0.9, 1.1, 1.0, 0.8],
                });
                rows.push(ConstraintRow {
                    name: format!("r_{b}_1"),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 2.8,
                    cols: (3u32..9).map(|k| ColIdx(base + k)).collect(),
                    vals: vec![1.0, 0.7, 1.3, 1.0, 0.9, 1.1],
                });
                rows.push(ConstraintRow {
                    name: format!("r_{b}_2"),
                    sense: RowSense::Eq,
                    lhs: 1.5,
                    rhs: 1.5,
                    cols: vec![
                        ColIdx(base),
                        ColIdx(base + 2),
                        ColIdx(base + 5),
                        ColIdx(base + 7),
                        ColIdx(base + 8),
                    ],
                    vals: vec![1.0, -0.5, 1.0, 0.75, -0.25],
                });
            }
            let prob = MipProblem::new(
                format!("bfrt_tel_{m}"),
                "obj".to_string(),
                ObjSense::Minimize,
                0.0,
                vars,
                rows,
            );
            let lp = LpProblem::from_mip(&prob, None, None);
            let cfg = LpConfig::default();

            let mut s1 = DualSimplexSolver::new(&lp, true);
            let mut s2 = DualSimplexSolver::new(&lp, true);
            let sol1 = s1.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &cfg);
            let sol2 = s2.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &cfg);

            assert_eq!(sol1.status, LpStatus::Optimal);
            assert_sols_bit_identical(&sol1, &sol2);
            assert_eq!(sol1.telemetry.bound_flips, sol2.telemetry.bound_flips);
            assert!(
                sol1.telemetry.bound_flips > 0,
                "expected BFRT bound flips for m={m}, got 0"
            );
            assert!(sol1.telemetry.flip_ftran_time_s >= 0.0);
            assert!(sol1.telemetry.flip_ftran_time_s.is_finite());
            assert!(
                sol1.telemetry.ftran_time_s + 1e-12 >= sol1.telemetry.flip_ftran_time_s,
                "ftran_time_s ({}) must include flip_ftran_time_s ({})",
                sol1.telemetry.ftran_time_s,
                sol1.telemetry.flip_ftran_time_s
            );
        }
    }

    #[test]
    fn genuine_unbounded_lp_still_returns_unbounded() {
        let prob = MipProblem::new(
            "genuine_unbounded".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: f64::INFINITY,
                    obj: -2.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: f64::INFINITY,
                    obj: -1.0,
                },
            ],
            vec![ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, -1.0],
            }],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let cfg = LpConfig::default();
        for use_scaling in [false, true] {
            let mut solver = DualSimplexSolver::new(&lp, use_scaling);
            let sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &cfg);
            assert_eq!(sol.status, LpStatus::Unbounded);
        }
    }

    #[test]
    fn phase_i_without_negative_recession_ray_returns_numerical_error_not_unbounded() {
        let prob = MipProblem::new(
            "bounded_phase_i_breakdown".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: f64::INFINITY,
                    obj: 2.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: f64::INFINITY,
                    obj: 1.0,
                },
            ],
            vec![ConstraintRow {
                name: "eq0".to_string(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            }],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let cfg = LpConfig {
            use_scaling: false,
            ..LpConfig::default()
        };
        let mut solver = DualSimplexSolver::new(&lp, false);
        solver.prepare_solve(&lp.col_lb, &lp.col_ub, None, &cfg);
        solver.basic_vars = vec![0];
        solver.var_status = vec![VarStatus::basic(0), VarStatus::AT_LOWER, VarStatus::FIXED];
        solver.refactorize_and_recompute(true, RefactorCause::BasisChange);
        assert!(solver.max_dual_infeas() > 0.5);

        assert_eq!(
            solver.run_dual_phase_ii(false, None, None, false),
            PhaseResult::NumericalError
        );

        solver.reduced_costs.fill(0.0);
        assert_eq!(solver.run_dual_phase_i(true), PhaseResult::NumericalError);
    }

    #[test]
    fn recover_before_refactor_matches_optimal_and_records_per_cause_factor_timing() {
        let prob = MipProblem::new(
            "recover_and_timing".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: 2.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: f64::INFINITY,
                    obj: 3.0,
                },
            ],
            vec![ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Ge,
                lhs: 4.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            }],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let mut solver = DualSimplexSolver::new(&lp, true);
        let cfg = LpConfig {
            recover_safe_dual_before_refactor: true,
            ..LpConfig::default()
        };
        let sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &cfg);
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!((sol.obj_value - 8.0).abs() <= 1e-8);
        assert!(sol.safe_dual_bound.is_some());
        let tel = solver.take_telemetry();
        let sum_cause = tel.factor_basis_change_s
            + tel.factor_update_limit_s
            + tel.factor_numerical_s
            + tel.factor_certificate_s;
        assert!((tel.factor_time_s - sum_cause).abs() <= 1e-12);
        assert_eq!(
            tel.refactorizations,
            tel.refactor_basis_change
                + tel.refactor_update_limit
                + tel.refactor_numerical
                + tel.refactor_certificate
        );
    }

    #[test]
    fn packed_basis_warm_start_reuses_lu_factor_across_permuted_basic_order() {
        // Row 0 forces x1 >= 3 and row 1 forces x0 >= 2, so the solver places [x1, x0]
        // (descending variable order) in `basic_vars`, while `PackedBasis::unpack` emits
        // ascending `[x0, x1]`. Reusing the unpacked basis must hit `can_reuse_factor`.
        let prob = MipProblem::new(
            "permuted_pack_reuse".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: 2.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: 3.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "r0".to_string(),
                    sense: RowSense::Ge,
                    lhs: 3.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(1)],
                    vals: vec![1.0],
                },
                ConstraintRow {
                    name: "r1".to_string(),
                    sense: RowSense::Ge,
                    lhs: 2.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0)],
                    vals: vec![1.0],
                },
            ],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let mut solver = DualSimplexSolver::new(&lp, true);
        let cfg = LpConfig::default();
        let sol1 = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &cfg);
        assert_eq!(sol1.status, LpStatus::Optimal);
        assert!((sol1.obj_value - 13.0).abs() <= 1e-8);
        let _ = solver.take_telemetry();

        let packed = crate::lp::PackedBasis::from_basis(&sol1.basis, true);
        let unpacked = packed.unpack();
        assert_eq!(unpacked.basic_vars, vec![0, 1]);
        assert_eq!(sol1.basis.basic_vars, vec![1, 0]);
        assert!(unpacked.matches_basic_set(&sol1.basis.basic_vars, 4));

        // Re-solve with slightly tightened bounds using the permuted unpacked basis.
        let lb2 = vec![2.5, 3.5];
        let sol2 = solver.solve_with_bounds(&lb2, &lp.col_ub, Some(&unpacked), &cfg);
        assert_eq!(sol2.status, LpStatus::Optimal);
        assert!((sol2.obj_value - 15.5).abs() <= 1e-8);
        assert!(sol2.safe_dual_bound.is_some());
        let tel2 = solver.take_telemetry();
        assert_eq!(tel2.warm_starts, 1);
        assert_eq!(tel2.refactor_basis_change, 0);
    }

    fn make_independent_ge_lp(m: usize) -> LpProblem {
        let mut vars = Vec::with_capacity(m + 1);
        for i in 0..m {
            vars.push(Variable {
                name: format!("x{i}"),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 10.0,
                obj: 2.0,
            });
        }
        vars.push(Variable {
            name: "alt0".to_string(),
            var_type: VarType::Continuous,
            lb: 0.0,
            ub: 10.0,
            obj: 2.0,
        });
        let mut rows = Vec::with_capacity(m);
        rows.push(ConstraintRow {
            name: "r0".to_string(),
            sense: RowSense::Ge,
            lhs: 1.0,
            rhs: f64::INFINITY,
            cols: vec![ColIdx(0), ColIdx(m as u32)],
            vals: vec![1.0, 1.0],
        });
        for i in 1..m {
            rows.push(ConstraintRow {
                name: format!("r{i}"),
                sense: RowSense::Ge,
                lhs: 1.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(i as u32)],
                vals: vec![1.0],
            });
        }
        let prob = MipProblem::new(
            format!("indep_ge_{m}"),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        LpProblem::from_mip(&prob, None, None)
    }

    #[test]
    fn cert_opt_fast_and_basis_reuse_skip_refactor_between_half_and_three_quarters_freq() {
        let m = 20;
        let lp = make_independent_ge_lp(m);
        let cfg = LpConfig {
            use_scaling: false,
            ..LpConfig::default()
        };
        let mut solver = DualSimplexSolver::new(&lp, false);

        let sol1 = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &cfg);
        assert_eq!(sol1.status, LpStatus::Optimal);
        assert!((sol1.obj_value - 40.0).abs() <= 1e-8);
        assert!(
            sol1.safe_dual_bound
                .is_some_and(|db| (db.value() - 40.0).abs() <= 1e-7)
        );
        let refactor_freq = solver.refactor_freq();
        assert_eq!(solver.factor.num_etas(), m);
        assert!(m >= refactor_freq / 2 && m < factor_reuse_eta_cap(refactor_freq));
        let tel1 = solver.take_telemetry();
        assert_eq!(tel1.refactor_certificate, 0);

        let mut ub2 = lp.col_ub.clone();
        ub2[0] = 5.0;
        let sol2 = solver.solve_with_bounds(&lp.col_lb, &ub2, Some(&sol1.basis), &cfg);
        assert_eq!(sol2.status, LpStatus::Optimal);
        assert!((sol2.obj_value - 40.0).abs() <= 1e-8);
        assert!(
            sol2.safe_dual_bound
                .is_some_and(|db| (db.value() - 40.0).abs() <= 1e-7)
        );
        let tel2 = solver.take_telemetry();
        assert_eq!(tel2.warm_starts, 1);
        assert_eq!(tel2.refactor_basis_change, 0);
        assert_eq!(tel2.refactor_certificate, 0);

        let probe = solver.probe_with_snapshot(&lp.col_lb, &ub2, None, &sol1.basis, &cfg);
        assert_eq!(probe.status, LpStatus::Optimal);
        assert!((probe.obj_value - 40.0).abs() <= 1e-8);
        let tel3 = solver.take_telemetry();
        assert_eq!(tel3.refactor_basis_change, 0);
        assert_eq!(tel3.refactor_certificate, 0);
    }

    #[test]
    fn cert_opt_fast_falls_back_to_refactor_when_primal_residual_exceeds_tol() {
        let lp = make_independent_ge_lp(20);
        let cfg = LpConfig {
            use_scaling: false,
            ..LpConfig::default()
        };
        let mut solver = DualSimplexSolver::new(&lp, false);
        let sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &cfg);
        assert_eq!(sol.status, LpStatus::Optimal);
        assert_eq!(solver.factor.num_etas(), 20);
        let _ = solver.take_telemetry();

        solver.x_basic[0] += 1e-5;
        solver.rebuild_infeas_rows();
        assert!(solver.max_primal_row_residual() > 1e-7);

        solver.solve_telemetry = LpTelemetry::for_solve();
        let res = solver.run_dual_phase_ii(false, None, None, false);
        assert_eq!(res, PhaseResult::Optimal);
        assert_eq!(solver.solve_telemetry.refactor_certificate, 1);
        assert_eq!(solver.factor.num_etas(), 0);
        assert!(solver.max_primal_row_residual() <= 1e-12);
    }

    #[test]
    fn unperturbation_reuses_clean_lu_and_falls_back_on_residual_or_eta_limit() {
        let cfg = LpConfig {
            use_scaling: false,
            ..LpConfig::default()
        };

        let lp_clean = make_independent_ge_lp(10);
        let mut solver_clean = DualSimplexSolver::new(&lp_clean, false);
        let sol_clean =
            solver_clean.solve_with_bounds(&lp_clean.col_lb, &lp_clean.col_ub, None, &cfg);
        assert_eq!(sol_clean.status, LpStatus::Optimal);
        assert_eq!(solver_clean.factor.num_etas(), 10);
        let dual_tol = solver_clean.dual_tol();

        let mut true_cost = solver_clean.cost.clone();
        true_cost[10] = 2.0 - 5.0 * dual_tol;
        solver_clean.solve_telemetry = LpTelemetry::for_solve();
        let mut saved_cost = Some(true_cost);
        let res_clean = solver_clean.dual_phase_ii_loop(false, None, None, false, &mut saved_cost);
        assert_eq!(res_clean, PhaseResult::Optimal);
        assert_eq!(solver_clean.solve_telemetry.refactor_certificate, 0);
        assert_eq!(solver_clean.factor.num_etas(), 10);
        assert!(solver_clean.compute_current_safe_min_dual(None).is_some());

        let mut solver_dirty = DualSimplexSolver::new(&lp_clean, false);
        let _ = solver_dirty.solve_with_bounds(&lp_clean.col_lb, &lp_clean.col_ub, None, &cfg);
        solver_dirty.x_basic[0] += 1e-5;
        solver_dirty.rebuild_infeas_rows();
        let mut true_cost_dirty = solver_dirty.cost.clone();
        true_cost_dirty[10] = 2.0 - 5.0 * dual_tol;
        solver_dirty.solve_telemetry = LpTelemetry::for_solve();
        let mut saved_cost_dirty = Some(true_cost_dirty);
        let res_dirty =
            solver_dirty.dual_phase_ii_loop(false, None, None, false, &mut saved_cost_dirty);
        assert_eq!(res_dirty, PhaseResult::Optimal);
        assert_eq!(solver_dirty.solve_telemetry.refactor_certificate, 1);
        assert_eq!(solver_dirty.factor.num_etas(), 0);
        assert!(solver_dirty.max_primal_row_residual() <= 1e-12);

        let lp_high_eta = make_independent_ge_lp(20);
        let mut solver_high_eta = DualSimplexSolver::new(&lp_high_eta, false);
        let _ =
            solver_high_eta.solve_with_bounds(&lp_high_eta.col_lb, &lp_high_eta.col_ub, None, &cfg);
        assert_eq!(solver_high_eta.factor.num_etas(), 20);
        let mut true_cost_high = solver_high_eta.cost.clone();
        true_cost_high[20] = 2.0 - 5.0 * solver_high_eta.dual_tol();
        solver_high_eta.solve_telemetry = LpTelemetry::for_solve();
        let mut saved_cost_high = Some(true_cost_high);
        let res_high =
            solver_high_eta.dual_phase_ii_loop(false, None, None, false, &mut saved_cost_high);
        assert_eq!(res_high, PhaseResult::Optimal);
        assert_eq!(solver_high_eta.solve_telemetry.refactor_certificate, 1);
        assert_eq!(solver_high_eta.factor.num_etas(), 0);
    }
}
