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

use crate::budget::{Budget, Timer};
use crate::lp::lu::{BasisFactor, SparseVec};
use crate::lp::model::{ScaledLpModel, scale_bound};
use crate::lp::probe::solve_zero_row_from_slices;
use crate::lp::safe_dual::SafeDualScratch;
use crate::lp::sift::{ColdStartBasisPolicy, SiftState};
use crate::lp::simplex_phase::{
    FarkasScratch, PerturbPolicy, SolveContext, carried_nonbasic_status,
};
use crate::lp::simplex_pricing::{InfeasRowTracker, MoveDir, RatioCandidate};
use crate::lp::{
    Basis, LpConfig, LpProblem, LpSolution, LpStatus, SolverTelemetryAcc, VarStatus, VarStatusKind,
    default_nonbasic_status,
};
use crate::problem::ObjSense;
use crate::stats::LpTelemetry;

pub(super) const PIVOT_TOL: f64 = 1e-9;
const MAX_REFACTOR_FREQ: usize = 240;
pub(super) const MAX_CLEAN_PRIMAL_RESIDUAL: f64 = 1e-7;

#[inline]
pub(super) const fn factor_reuse_eta_cap(refactor_freq: usize) -> usize {
    (refactor_freq * 3) / 4
}

// ---------------------------------------------------------------------------
// Cohesive DualSimplexSolver sub-structs
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(super) struct BoundsCost {
    pub(super) cur_col_lb: Vec<f64>,
    pub(super) cur_col_ub: Vec<f64>,
    pub(super) cost_dirty: bool,
    pub(super) lb: Vec<f64>,
    pub(super) ub: Vec<f64>,
    pub(super) cost: Vec<f64>,
    pub(super) max_abs_cost: f64,
}

#[derive(Debug, Clone)]
pub(super) struct BasisState {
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
}

#[derive(Debug, Clone)]
pub(super) struct FtranScratch {
    pub(super) rho: SparseVec,
    pub(super) rho_pairs: Vec<(usize, f64)>,
    pub(super) col_entries: Vec<(usize, f64)>,
    pub(super) alpha_q: SparseVec,
    pub(super) tau: SparseVec,
    pub(super) tau_dense: Vec<f64>,
    pub(super) tau_at_alpha: Vec<f64>,
    pub(super) flip_rhs: Vec<f64>,
    pub(super) flip_deltas: Vec<(usize, f64)>,
    pub(super) flip_sparse_rhs: Vec<(usize, f64)>,
    pub(super) flip_out: SparseVec,
}

#[derive(Debug, Clone)]
pub(super) struct PricingScratch {
    pub(super) row_alpha_vals: Vec<f64>,
    pub(super) row_alpha_idx: Vec<usize>,
    pub(super) row_alpha_mark: Vec<u32>,
    pub(super) row_alpha_stamp: u32,
    pub(super) candidates: Vec<RatioCandidate>,
    pub(super) cand_heap: Vec<RatioCandidate>,
    pub(super) flips_buf: Vec<usize>,
    pub(super) farkas_scratch: FarkasScratch,
    pub(super) safe_dual_scratch: SafeDualScratch,
}

#[derive(Debug, Clone)]
pub(super) struct SolveMeta {
    pub(super) in_phase_i: bool,
    pub(super) iters: u64,
    pub(super) sample_counter: u64,
    pub(super) rng_state: u64,
    pub(super) budget: Budget,
    pub(super) config: LpConfig,
    pub(super) last_farkas_ray: Option<Vec<(usize, f64)>>,
    pub(super) solve_telemetry: LpTelemetry,
    pub(super) accum_telemetry: SolverTelemetryAcc,
}

/// Persistent stateful Revised Dual Simplex LP solver.
///
/// Shares immutable Ruiz-scaled CSC/CSR problem data via `Arc<ScaledLpModel>` and
/// reuses private scratch buffers and live LU basis factorizations across B&B nodes,
/// strong-branching probes, diving steps, and polishing solves.
#[derive(Debug, Clone)]
pub struct DualSimplexSolver {
    pub(super) model: Arc<ScaledLpModel>,
    pub(super) bc: BoundsCost,
    pub(super) basis: BasisState,
    pub(super) factor: BasisFactor,
    pub(super) ftran: FtranScratch,
    pub(super) pricing: PricingScratch,
    pub(super) infeas: InfeasRowTracker,
    pub(super) sift: SiftState,
    pub(super) meta: SolveMeta,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum RefactorCause {
    BasisChange = 0,
    UpdateLimit = 1,
    Numerical = 2,
    SimplexVerify = 3,
    Unperturb = 4,
    DualCutoffVerify = 5,
    FarkasVerify = 6,
    PhaseICleanup = 7,
    SafeDualRecover = 8,
    SiftVerify = 9,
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

impl PhaseResult {
    #[inline]
    pub(super) const fn to_lp_status(self) -> LpStatus {
        match self {
            Self::Optimal => LpStatus::Optimal,
            Self::Infeasible => LpStatus::Infeasible,
            Self::DualCutoff => LpStatus::DualCutoff,
            Self::IterationLimit => LpStatus::IterationLimit,
            Self::TimeLimit => LpStatus::TimeLimit,
            Self::NumericalError => LpStatus::NumericalError,
        }
    }
}

/// Entry point for a one-shot Revised Dual Simplex LP solve.
#[must_use]
pub fn solve_dual_simplex(
    lp: &LpProblem,
    initial_basis: Option<&Basis>,
    config: &LpConfig,
) -> LpSolution {
    let (n, m) = (lp.num_cols, lp.num_rows);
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
    col_lb
        .iter()
        .zip(col_ub.iter())
        .any(|(&l, &u)| l > u + 1e-9)
        || row_lhs
            .iter()
            .zip(row_rhs.iter())
            .any(|(&l, &r)| l > r + 1e-9)
}

pub(super) const fn to_orig_obj_sense(orig_sense: ObjSense, min_obj: f64) -> f64 {
    match orig_sense {
        ObjSense::Minimize => min_obj,
        ObjSense::Maximize => -min_obj,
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
        let (n, m, total) = (model.num_cols(), model.num_rows(), model.num_total());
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
            bc: BoundsCost {
                cur_col_lb,
                cur_col_ub,
                cost_dirty: false,
                lb,
                ub,
                cost,
                max_abs_cost,
            },
            basis: BasisState {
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
            },
            factor: BasisFactor::new(m),
            ftran: FtranScratch {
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
            },
            pricing: PricingScratch {
                row_alpha_vals: vec![0.0; total],
                row_alpha_idx: Vec::new(),
                row_alpha_mark: vec![0; total],
                row_alpha_stamp: 1,
                candidates: Vec::new(),
                cand_heap: Vec::new(),
                flips_buf: Vec::new(),
                farkas_scratch: FarkasScratch::default(),
                safe_dual_scratch: SafeDualScratch::default(),
            },
            infeas: InfeasRowTracker::new(m),
            sift: SiftState::default(),
            meta: SolveMeta {
                in_phase_i: false,
                iters: 0,
                sample_counter: 0,
                rng_state: 1,
                budget: Budget::unbounded(),
                config: LpConfig::default(),
                last_farkas_ray: None,
                solve_telemetry: LpTelemetry::default(),
                accum_telemetry: SolverTelemetryAcc::default(),
            },
        }
    }

    #[inline]
    #[must_use]
    pub fn shared_model(&self) -> Arc<ScaledLpModel> {
        Arc::clone(&self.model)
    }

    #[inline]
    #[must_use]
    pub fn clone_fresh_workspace(&self) -> Self {
        Self::from_shared_model(Arc::clone(&self.model))
    }

    #[inline]
    pub(super) fn is_cancelled(&self) -> bool {
        self.meta.config.is_cancelled()
    }

    pub fn take_telemetry(&mut self) -> LpTelemetry {
        std::mem::take(&mut self.meta.accum_telemetry.0)
    }

    pub(super) fn merge_accum_telemetry(&mut self, tel: &LpTelemetry) {
        self.meta.accum_telemetry.0.merge(tel);
    }

    pub fn reset_slot_state(&mut self) {
        self.basis.factor_valid = false;
        self.meta.sample_counter = 0;
        self.sift.invalidate_all();
    }

    #[inline]
    pub(super) fn factor_recomp_times(&self) -> (f64, f64) {
        (
            self.meta.solve_telemetry.factor_time_s,
            self.meta.solve_telemetry.recompute_time_s,
        )
    }

    #[inline]
    pub(super) fn record_setup_excl(&mut self, timer: Timer, fac_b: f64, rec_b: f64) {
        let inner = (self.meta.solve_telemetry.factor_time_s - fac_b)
            + (self.meta.solve_telemetry.recompute_time_s - rec_b);
        self.meta.solve_telemetry.setup_teardown_time_s += (timer.elapsed_s() - inner).max(0.0);
    }

    #[inline]
    pub(super) fn record_recompute_excl(&mut self, timer: Timer, fac_b: f64, rec_b: f64) {
        let inner = (self.meta.solve_telemetry.factor_time_s - fac_b)
            + (self.meta.solve_telemetry.recompute_time_s - rec_b);
        self.meta.solve_telemetry.recompute_time_s += (timer.elapsed_s() - inner).max(0.0);
    }

    #[inline]
    pub(super) fn active_col_count(&self) -> usize {
        if self.sift.active {
            self.sift.work_cols.len()
        } else {
            self.model.num_cols()
        }
    }

    #[inline]
    pub(super) fn active_col_at(&self, idx: usize) -> usize {
        if self.sift.active {
            self.sift.work_cols[idx]
        } else {
            idx
        }
    }

    #[inline]
    pub(super) fn active_var_count(&self) -> usize {
        self.active_col_count() + self.model.num_rows()
    }

    #[inline]
    pub(super) fn active_var_at(&self, idx: usize) -> usize {
        let nc = self.active_col_count();
        if idx < nc {
            self.active_col_at(idx)
        } else {
            self.model.num_cols() + (idx - nc)
        }
    }

    #[inline]
    pub(super) fn any_active_var(&self, mut f: impl FnMut(usize) -> bool) -> bool {
        (0..self.active_var_count()).any(|idx| f(self.active_var_at(idx)))
    }

    #[inline]
    fn for_each_active_var(&self, mut f: impl FnMut(usize)) {
        for idx in 0..self.active_var_count() {
            f(self.active_var_at(idx));
        }
    }

    pub fn solve_with_bounds(
        &mut self,
        col_lb: &[f64],
        col_ub: &[f64],
        initial_basis: Option<&Basis>,
        config: &LpConfig,
    ) -> LpSolution {
        self.solve_with_bounds_and_obj(col_lb, col_ub, None, initial_basis, config)
    }

    pub fn solve_with_bounds_and_obj(
        &mut self,
        col_lb: &[f64],
        col_ub: &[f64],
        obj_override: Option<&[f64]>,
        initial_basis: Option<&Basis>,
        config: &LpConfig,
    ) -> LpSolution {
        let solve_timer = Timer::start();
        self.meta.solve_telemetry = LpTelemetry::for_solve();
        let mut sol = self.solve_with_bounds_and_obj_inner(
            col_lb,
            col_ub,
            obj_override,
            initial_basis,
            config,
        );
        sol.telemetry.solve_time_s = solve_timer.elapsed_s();
        self.meta.accum_telemetry.0.merge(&sol.telemetry);
        sol
    }

    pub(super) fn prepare_solve(
        &mut self,
        col_lb: &[f64],
        col_ub: &[f64],
        obj_override: Option<&[f64]>,
        config: &LpConfig,
    ) {
        let (n, m) = (self.model.num_cols(), self.model.num_rows());
        self.meta.budget = if config.time_limit_s.is_finite() {
            Budget::wall_clock(config.time_limit_s)
        } else {
            Budget::unbounded()
        };
        self.meta.iters = 0;
        self.meta.last_farkas_ray = None;
        self.meta.config = config.clone();
        let rng = config.seed ^ 0x9E37_79B9_7F4A_7C15;
        self.meta.rng_state = if rng == 0 { 1 } else { rng };

        self.bc.cur_col_lb.copy_from_slice(col_lb);
        self.bc.cur_col_ub.copy_from_slice(col_ub);
        let col_scale = self.model.col_scale();
        for j in 0..n {
            let inv_cs = 1.0 / col_scale[j];
            self.bc.lb[j] = scale_bound(col_lb[j], inv_cs);
            self.bc.ub[j] = scale_bound(col_ub[j], inv_cs);
        }

        if let Some(custom_obj) = obj_override {
            let mut max_c = 1.0_f64;
            for j in 0..n {
                let c = custom_obj[j] * col_scale[j];
                max_c = max_c.max(c.abs());
                self.bc.cost[j] = c;
            }
            for i in 0..m {
                self.bc.cost[n + i] = 0.0;
            }
            self.bc.max_abs_cost = max_c;
            self.bc.cost_dirty = true;
            self.basis.factor_valid = false;
        } else if self.bc.cost_dirty {
            self.bc.cost.copy_from_slice(self.model.base_cost());
            self.bc.max_abs_cost = self.model.base_max_abs_cost();
            self.bc.cost_dirty = false;
            self.basis.factor_valid = false;
        }
    }

    fn load_initial_basis(
        &mut self,
        initial_basis: Option<&Basis>,
        obj_override: Option<&[f64]>,
    ) -> Result<bool, LpStatus> {
        let (n, m, total) = (
            self.model.num_cols(),
            self.model.num_rows(),
            self.model.num_total(),
        );
        let refactor_freq = self.refactor_freq();
        let can_reuse = obj_override.is_none()
            && self.basis.factor_valid
            && self.factor.num_etas() < factor_reuse_eta_cap(refactor_freq)
            && initial_basis.is_some_and(|b| b.matches_basic_set(&self.basis.basic_vars, total));

        if can_reuse && let Some(b) = initial_basis {
            self.meta.solve_telemetry.warm_starts = 1;
            self.sync_basic_bounds();
            b.apply_reused_status_and_weights(
                &self.basis.basic_vars,
                &mut self.basis.var_status,
                &mut self.basis.dse_weights,
            );
            self.align_nonbasic_statuses();
            return Ok(true);
        }

        let keep_nonbasic_positions = if let Some(b) =
            initial_basis.filter(|b| b.basic_vars.len() == m && b.var_status.len() == total)
        {
            self.meta.solve_telemetry.warm_starts = 1;
            self.basis.basic_vars.copy_from_slice(&b.basic_vars);
            self.basis.var_status.copy_from_slice(&b.var_status);
            if let Some(ref w) = b.dse_weights
                && w.len() == m
            {
                self.basis.dse_weights.copy_from_slice(w);
            } else {
                self.basis.dse_weights.fill(1.0);
            }
            true
        } else {
            let b =
                Basis::all_logical(n, m, &self.bc.lb[..n], &self.bc.ub[..n], &self.bc.cost[..n]);
            self.basis.basic_vars = b.basic_vars;
            self.basis.var_status = b.var_status;
            self.basis.dse_weights.fill(1.0);
            if m >= 32
                && obj_override.is_none()
                && self.cold_start_basis_policy(obj_override)
                    == ColdStartBasisPolicy::TriangularCrash
            {
                self.apply_triangular_crash_basis();
            }
            false
        };

        self.refactorize_and_recompute(true, RefactorCause::BasisChange);
        if !keep_nonbasic_positions {
            for st in self.basis.var_status.iter_mut().filter(|st| !st.is_basic()) {
                *st = VarStatus::ZERO;
            }
        }
        self.align_nonbasic_statuses();
        if self.meta.budget.is_time_exceeded() || self.is_cancelled() {
            self.basis.factor_valid = false;
            return Err(LpStatus::TimeLimit);
        }
        Ok(keep_nonbasic_positions)
    }

    fn finish_sifted_solve(
        &mut self,
        keep_nonbasic_positions: bool,
        obj_override: Option<&[f64]>,
    ) -> LpSolution {
        let cutoff = self.meta.config.dual_obj_cutoff;
        let sifted_res = self.solve_sifted_phases(
            keep_nonbasic_positions,
            SolveContext::FullSolve,
            cutoff,
            obj_override,
        );
        self.sift.clear_active();
        self.basis.factor_valid = obj_override.is_none()
            && matches!(
                sifted_res,
                PhaseResult::Optimal | PhaseResult::DualCutoff | PhaseResult::Infeasible
            );
        if sifted_res == PhaseResult::Infeasible
            && self.meta.last_farkas_ray.is_none()
            && self.max_dual_infeas() > self.dual_tol()
        {
            return self.resolve_dual_infeasible(obj_override);
        }
        self.build_solution(sifted_res.to_lp_status(), obj_override)
    }

    fn solve_with_bounds_and_obj_inner(
        &mut self,
        col_lb: &[f64],
        col_ub: &[f64],
        obj_override: Option<&[f64]>,
        initial_basis: Option<&Basis>,
        config: &LpConfig,
    ) -> LpSolution {
        let (n, m) = (self.model.num_cols(), self.model.num_rows());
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
        let (fac_b, rec_b) = self.factor_recomp_times();
        self.prepare_solve(col_lb, col_ub, obj_override, config);
        self.sift.clear_active();

        let keep_nonbasic_positions = match self.load_initial_basis(initial_basis, obj_override) {
            Ok(keep) => keep,
            Err(status) => {
                self.record_setup_excl(t_setup, fac_b, rec_b);
                return self.build_solution(status, obj_override);
            }
        };

        if self.should_use_sifting(obj_override) {
            self.record_setup_excl(t_setup, fac_b, rec_b);
            return self.finish_sifted_solve(keep_nonbasic_positions, obj_override);
        }

        if self.max_dual_infeas() > self.dual_tol() {
            self.record_setup_excl(t_setup, fac_b, rec_b);
            match self.run_dual_phase_i(keep_nonbasic_positions) {
                PhaseResult::Optimal => {}
                PhaseResult::Infeasible | PhaseResult::DualCutoff => {
                    self.basis.factor_valid = false;
                    return self.resolve_dual_infeasible(obj_override);
                }
                res @ (PhaseResult::IterationLimit
                | PhaseResult::TimeLimit
                | PhaseResult::NumericalError) => {
                    self.basis.factor_valid = false;
                    return self.build_solution(res.to_lp_status(), obj_override);
                }
            }
            let t_primal = Timer::start();
            self.recompute_primal();
            self.meta.solve_telemetry.setup_teardown_time_s += t_primal.elapsed_s();
        } else {
            self.recompute_primal();
            self.record_setup_excl(t_setup, fac_b, rec_b);
        }

        let cutoff = self.meta.config.dual_obj_cutoff;
        let phase2_res = self.run_dual_phase_ii(
            PerturbPolicy::Allowed,
            cutoff,
            obj_override,
            SolveContext::FullSolve,
        );
        self.basis.factor_valid = obj_override.is_none()
            && matches!(
                phase2_res,
                PhaseResult::Optimal | PhaseResult::DualCutoff | PhaseResult::Infeasible
            );
        self.build_solution(phase2_res.to_lp_status(), obj_override)
    }

    pub(super) fn run_dual_phase_i(&mut self, keep_positions: bool) -> PhaseResult {
        let t_p1_setup = Timer::start();
        let orig_lb = self.bc.lb.clone();
        let orig_ub = self.bc.ub.clone();
        let orig_status = keep_positions.then(|| self.basis.var_status.clone());
        let saved_sift_ex = self.sift.active.then(|| {
            let prev = (self.sift.excluded_rhs.clone(), self.sift.excluded_obj);
            self.sift.excluded_rhs.fill(0.0);
            self.sift.excluded_obj = 0.0;
            prev
        });

        for v in 0..self.model.num_total() {
            let (pl, pu) = match (orig_lb[v].is_finite(), orig_ub[v].is_finite()) {
                (true, true) => (0.0, 0.0),
                (true, false) => (0.0, 1.0),
                (false, true) => (-1.0, 0.0),
                (false, false) => (-1.0, 1.0),
            };
            self.bc.lb[v] = pl;
            self.bc.ub[v] = pu;
        }
        self.sync_basic_bounds();
        self.align_nonbasic_statuses();
        self.recompute_primal();
        self.meta.solve_telemetry.setup_teardown_time_s += t_p1_setup.elapsed_s();

        self.meta.in_phase_i = true;
        let res =
            self.run_dual_phase_ii(PerturbPolicy::Allowed, None, None, SolveContext::FullSolve);
        self.meta.in_phase_i = false;

        let t_p1_end = Timer::start();
        let (fac_b, rec_b) = self.factor_recomp_times();
        let p1_primal_feas =
            res == PhaseResult::Optimal && self.select_leaving_row(false).is_none();
        let p1_linear_obj = self.current_min_obj() - self.model.min_obj_offset();

        self.bc.lb = orig_lb;
        self.bc.ub = orig_ub;
        if let Some((prev_rhs, prev_obj)) = saved_sift_ex {
            self.sift.excluded_rhs = prev_rhs;
            self.sift.excluded_obj = prev_obj;
        }
        self.sync_basic_bounds();

        match res {
            PhaseResult::IterationLimit | PhaseResult::TimeLimit | PhaseResult::NumericalError => {
                self.meta.solve_telemetry.setup_teardown_time_s += t_p1_end.elapsed_s();
                return res;
            }
            PhaseResult::Optimal | PhaseResult::Infeasible | PhaseResult::DualCutoff => {}
        }

        self.refactorize_and_recompute(false, RefactorCause::PhaseICleanup);
        if let Some(orig_status) = orig_status {
            for (st, orig) in self.basis.var_status.iter_mut().zip(orig_status) {
                if *st == VarStatus::FIXED && !orig.is_basic() {
                    *st = orig;
                }
            }
        }
        self.align_nonbasic_statuses();
        let max_d_inf = self.max_dual_infeas();
        self.record_setup_excl(t_p1_end, fac_b, rec_b);
        if max_d_inf <= self.dual_tol() * 100.0 {
            PhaseResult::Optimal
        } else if p1_primal_feas && p1_linear_obj < -self.dual_tol() {
            PhaseResult::Infeasible
        } else {
            PhaseResult::NumericalError
        }
    }

    pub(super) fn resolve_dual_infeasible_status(&mut self) -> LpStatus {
        let saved_cost = self.bc.cost.clone();
        let saved_max_c = self.bc.max_abs_cost;
        self.bc.cost.fill(0.0);
        self.bc.max_abs_cost = 1.0;

        self.basis.dual_y.fill(0.0);
        self.basis.reduced_costs.fill(0.0);
        self.align_nonbasic_statuses();
        self.recompute_primal();

        let res =
            self.run_dual_phase_ii(PerturbPolicy::Disabled, None, None, SolveContext::FullSolve);
        self.bc.cost = saved_cost;
        self.bc.max_abs_cost = saved_max_c;
        self.basis.factor_valid = false;

        match res {
            PhaseResult::Optimal => LpStatus::Unbounded,
            PhaseResult::Infeasible => LpStatus::Infeasible,
            PhaseResult::IterationLimit => LpStatus::IterationLimit,
            PhaseResult::TimeLimit => LpStatus::TimeLimit,
            PhaseResult::DualCutoff | PhaseResult::NumericalError => LpStatus::NumericalError,
        }
    }

    fn resolve_dual_infeasible(&mut self, obj_override: Option<&[f64]>) -> LpSolution {
        let status = self.resolve_dual_infeasible_status();
        self.build_solution(status, obj_override)
    }

    #[inline]
    pub(super) fn set_var_status(&mut self, v: usize, st: VarStatus) {
        self.basis.var_status[v] = st;
        self.basis.move_dir[v] = MoveDir::from_status(st);
    }

    pub(super) fn sync_move_dir(&mut self) {
        for (dst, &st) in self
            .basis
            .move_dir
            .iter_mut()
            .zip(self.basis.var_status.iter())
        {
            *dst = MoveDir::from_status(st);
        }
    }

    pub(super) fn sync_basic_bounds(&mut self) {
        for (p, &v) in self.basis.basic_vars.iter().enumerate() {
            self.basis.basic_lb[p] = self.bc.lb[v];
            self.basis.basic_ub[p] = self.bc.ub[v];
        }
    }

    /// Computes exact maximum unscaled primal row residual `||A x - s||_inf`.
    pub(super) fn max_primal_row_residual(&mut self) -> f64 {
        let (n, m) = (self.model.num_cols(), self.model.num_rows());
        let (col_starts, col_rows, col_vals) = (
            self.model.col_starts(),
            self.model.col_rows(),
            self.model.col_vals(),
        );
        if self.sift.active {
            for r in 0..m {
                self.ftran.flip_rhs[r] = -self.sift.excluded_rhs[r];
            }
        } else {
            self.ftran.flip_rhs.fill(0.0);
        }
        for idx in 0..self.active_col_count() {
            let j = self.active_col_at(idx);
            let x = self.basis.var_status[j]
                .basic_pos()
                .map_or_else(|| self.nonbasic_val(j), |p| self.basis.x_basic[p]);
            if x != 0.0 {
                for pos in col_starts[j]..col_starts[j + 1] {
                    self.ftran.flip_rhs[col_rows[pos]] += col_vals[pos] * x;
                }
            }
        }
        let row_scale = self.model.row_scale();
        let mut max_res = 0.0_f64;
        for r in 0..m {
            let s = self.basis.var_status[n + r]
                .basic_pos()
                .map_or_else(|| self.nonbasic_val(n + r), |p| self.basis.x_basic[p]);
            max_res = max_res.max((self.ftran.flip_rhs[r] - s).abs() / row_scale[r]);
        }
        max_res
    }

    pub(super) fn refactorize_and_recompute(
        &mut self,
        reset_dse_if_singular: bool,
        cause: RefactorCause,
    ) {
        let (m, n) = (self.model.num_rows(), self.model.num_cols());
        let mut cur_cause = cause;

        loop {
            let t_fac = Timer::start();
            let basic_vars = &self.basis.basic_vars;
            let (col_starts, col_rows, col_vals) = (
                self.model.col_starts(),
                self.model.col_rows(),
                self.model.col_vals(),
            );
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
            self.meta.solve_telemetry.refactorizations += 1;
            crate::work::add((res.lu_nnz + m) as u64);
            self.meta
                .solve_telemetry
                .record_refactor(cur_cause as u8, t_fac.elapsed_s());

            if res.singular_cols.is_empty() {
                break;
            }
            self.meta.solve_telemetry.singular_rebuilds += 1;
            cur_cause = RefactorCause::Numerical;

            for (&s_pos, &s_row) in res.singular_cols.iter().zip(res.singular_rows.iter()) {
                let old_v = self.basis.basic_vars[s_pos];
                let old_st = default_nonbasic_status(
                    self.bc.lb[old_v],
                    self.bc.ub[old_v],
                    self.bc.cost[old_v],
                );
                self.set_var_status(old_v, old_st);

                let logical = n + s_row;
                let prev_logical_st = self.basis.var_status[logical];
                if let Some(other_pos) = prev_logical_st.basic_pos() {
                    self.basis.basic_vars[other_pos] = old_v;
                    self.set_var_status(old_v, prev_logical_st);
                }
                self.basis.basic_vars[s_pos] = logical;
                self.set_var_status(logical, VarStatus::basic(s_pos));
                if reset_dse_if_singular {
                    self.basis.dse_weights[s_pos] = 1.0;
                }
            }
        }

        let t_recomp = Timer::start();
        self.sync_basic_bounds();
        self.recompute_duals();
        self.recompute_primal();
        self.meta.solve_telemetry.recompute_time_s += t_recomp.elapsed_s();
    }

    pub(super) fn recompute_duals(&mut self) {
        let (m, n) = (self.model.num_rows(), self.model.num_cols());
        let (col_starts, col_rows, col_vals) = (
            self.model.col_starts(),
            self.model.col_rows(),
            self.model.col_vals(),
        );
        for p in 0..m {
            self.basis.dual_y[p] = self.bc.cost[self.basis.basic_vars[p]];
        }
        self.factor.btran_dense(&mut self.basis.dual_y);

        for idx in 0..self.active_col_count() {
            let j = self.active_col_at(idx);
            if self.basis.var_status[j].is_basic() {
                self.basis.reduced_costs[j] = 0.0;
            } else {
                let mut dot = 0.0_f64;
                for pos in col_starts[j]..col_starts[j + 1] {
                    dot += col_vals[pos] * self.basis.dual_y[col_rows[pos]];
                }
                self.basis.reduced_costs[j] = self.bc.cost[j] - dot;
            }
        }
        for r in 0..m {
            let v = n + r;
            self.basis.reduced_costs[v] = if self.basis.var_status[v].is_basic() {
                0.0
            } else {
                self.bc.cost[v] + self.basis.dual_y[r]
            };
        }
    }

    pub(super) fn recompute_primal(&mut self) {
        let (m, n) = (self.model.num_rows(), self.model.num_cols());
        let (col_starts, col_rows, col_vals) = (
            self.model.col_starts(),
            self.model.col_rows(),
            self.model.col_vals(),
        );
        if self.sift.active {
            self.basis.x_basic.copy_from_slice(&self.sift.excluded_rhs);
        } else {
            self.basis.x_basic.fill(0.0);
        }
        for idx in 0..self.active_col_count() {
            let j = self.active_col_at(idx);
            if self.basis.var_status[j].is_basic() {
                continue;
            }
            let xj = self.nonbasic_val(j);
            if xj != 0.0 {
                for pos in col_starts[j]..col_starts[j + 1] {
                    self.basis.x_basic[col_rows[pos]] -= col_vals[pos] * xj;
                }
            }
        }
        for r in 0..m {
            let v = n + r;
            if !self.basis.var_status[v].is_basic() {
                let xv = self.nonbasic_val(v);
                if xv != 0.0 {
                    self.basis.x_basic[r] += xv;
                }
            }
        }
        self.factor.ftran_dense(&mut self.basis.x_basic);
        self.rebuild_infeas_rows();
    }

    pub(super) fn align_nonbasic_statuses(&mut self) {
        let dual_tol = self.dual_tol();
        for idx in 0..self.active_var_count() {
            let v = self.active_var_at(idx);
            if self.basis.var_status[v].is_basic() {
                self.basis.move_dir[v] = MoveDir::Blocked;
                continue;
            }
            let st = carried_nonbasic_status(
                self.bc.lb[v],
                self.bc.ub[v],
                self.basis.reduced_costs[v],
                dual_tol,
                self.basis.var_status[v],
            );
            self.set_var_status(v, st);
        }
    }

    pub(super) fn max_dual_infeas(&self) -> f64 {
        let mut max_inf = 0.0_f64;
        self.for_each_active_var(|v| {
            let d = self.basis.reduced_costs[v];
            let inf = match self.basis.var_status[v].kind() {
                VarStatusKind::AtLower => (-d).max(0.0),
                VarStatusKind::AtUpper => d.max(0.0),
                VarStatusKind::Zero => d.abs(),
                VarStatusKind::Basic(_) | VarStatusKind::Fixed => 0.0,
            };
            max_inf = max_inf.max(inf);
        });
        max_inf
    }

    #[inline]
    pub(super) fn refactor_freq(&self) -> usize {
        (self.model.num_rows() / 3).clamp(32, MAX_REFACTOR_FREQ)
    }

    pub(super) fn dual_tol(&self) -> f64 {
        self.meta.config.dual_tol * (1.0 + 1e-3 * self.bc.max_abs_cost).min(1e3)
    }

    pub(super) fn nonbasic_val(&self, v: usize) -> f64 {
        match self.basis.var_status[v].kind() {
            VarStatusKind::AtLower | VarStatusKind::Fixed => self.bc.lb[v],
            VarStatusKind::AtUpper => self.bc.ub[v],
            VarStatusKind::Zero | VarStatusKind::Basic(_) => 0.0,
        }
    }

    pub(super) fn current_min_obj(&self) -> f64 {
        let mut obj = self.model.min_obj_offset();
        for p in 0..self.model.num_rows() {
            let v = self.basis.basic_vars[p];
            if self.bc.cost[v] != 0.0 {
                obj += self.bc.cost[v] * self.basis.x_basic[p];
            }
        }
        if self.sift.active {
            obj += self.sift.excluded_obj;
        }
        self.for_each_active_var(|v| {
            if !self.basis.var_status[v].is_basic() && self.bc.cost[v] != 0.0 {
                obj += self.bc.cost[v] * self.nonbasic_val(v);
            }
        });
        obj
    }

    pub(super) fn apply_cost_perturbation(&mut self) -> f64 {
        let base_mag = (1e-6 * self.bc.max_abs_cost).clamp(1e-6, 1e-4);
        for idx in 0..self.active_var_count() {
            let v = self.active_var_at(idx);
            let shift = match self.basis.var_status[v].kind() {
                VarStatusKind::AtLower => base_mag * (0.25 + self.next_rand_unit()),
                VarStatusKind::AtUpper => -base_mag * (0.25 + self.next_rand_unit()),
                VarStatusKind::Basic(_) | VarStatusKind::Fixed | VarStatusKind::Zero => 0.0,
            };
            if shift != 0.0 {
                self.bc.cost[v] += shift;
                self.basis.reduced_costs[v] += shift;
            }
        }
        base_mag
    }

    pub(super) fn next_rand_unit(&mut self) -> f64 {
        let mut x = self.meta.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.meta.rng_state = x;
        (x >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }

    pub(super) fn apply_bound_flips(&mut self) {
        let (n, m) = (self.model.num_cols(), self.model.num_rows());
        let col_starts = self.model.col_starts();

        self.ftran.flip_deltas.clear();
        let mut flip_entries_est = 0usize;
        for idx in 0..self.pricing.flips_buf.len() {
            let j = self.pricing.flips_buf[idx];
            let delta = match self.basis.var_status[j].kind() {
                VarStatusKind::AtLower => {
                    self.basis.var_status[j] = VarStatus::AT_UPPER;
                    self.basis.move_dir[j] = MoveDir::Decrease;
                    self.bc.ub[j] - self.bc.lb[j]
                }
                VarStatusKind::AtUpper => {
                    self.basis.var_status[j] = VarStatus::AT_LOWER;
                    self.basis.move_dir[j] = MoveDir::Increase;
                    self.bc.lb[j] - self.bc.ub[j]
                }
                VarStatusKind::Basic(_) | VarStatusKind::Fixed | VarStatusKind::Zero => continue,
            };
            if delta == 0.0 {
                continue;
            }
            self.ftran.flip_deltas.push((j, delta));
            flip_entries_est += if j < n {
                col_starts[j + 1] - col_starts[j]
            } else {
                1
            };
        }
        if self.ftran.flip_deltas.is_empty() {
            return;
        }
        self.meta.solve_telemetry.bound_flips += self.ftran.flip_deltas.len() as u64;

        if self.factor.prefer_hypersparse_flip(flip_entries_est) {
            self.ftran.flip_sparse_rhs.clear();
            let rhs = &mut self.ftran.flip_sparse_rhs;
            for &(j, delta) in &self.ftran.flip_deltas {
                scatter_scaled_col(&self.model, j, delta, |r, v| rhs.push((r, v)));
            }
            self.factor
                .ftran_flip_ordered_sparse(&self.ftran.flip_sparse_rhs, &mut self.ftran.flip_out);
            self.infeas.prepare_batch_update(self.ftran.flip_out.len());
            for idx_pos in 0..self.ftran.flip_out.indices.len() {
                let (i, d) = (
                    self.ftran.flip_out.indices[idx_pos],
                    self.ftran.flip_out.values[idx_pos],
                );
                self.basis.x_basic[i] -= d;
                self.track_infeas_row(i);
            }
        } else {
            self.ftran.flip_rhs.fill(0.0);
            let rhs = &mut self.ftran.flip_rhs;
            for &(j, delta) in &self.ftran.flip_deltas {
                scatter_scaled_col(&self.model, j, delta, |r, v| rhs[r] += v);
            }
            self.factor.ftran_dense(&mut self.ftran.flip_rhs);
            self.infeas.mark_all_dirty();
            let mut out_nnz = 0usize;
            for i in 0..m {
                let d = self.ftran.flip_rhs[i];
                if d != 0.0 {
                    out_nnz += 1;
                    self.basis.x_basic[i] -= d;
                    self.track_infeas_row(i);
                }
            }
            self.factor
                .record_flip_dense_density(flip_entries_est, out_nnz);
        }
    }
}

#[inline]
fn scatter_scaled_col(
    model: &ScaledLpModel,
    j: usize,
    delta: f64,
    mut emit: impl FnMut(usize, f64),
) {
    let n = model.num_cols();
    if j < n {
        let (cs, cr, cv) = (model.col_starts(), model.col_rows(), model.col_vals());
        for pos in cs[j]..cs[j + 1] {
            emit(cr[pos], cv[pos] * delta);
        }
    } else {
        emit(j - n, -delta);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ColIdx;
    use crate::lp::safe_dual::{SafeDualEvalRequest, SafeDualInput, eval_unscaled_safe_dual_into};
    use crate::lp::{clamp_row_dual, compute_safe_dual_bound, solve_lp, solve_lp_with_basis};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::types::ExactLpDual;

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
            csc: crate::lp::safe_dual::CscView {
                starts: &[0, 1],
                rows: &[0],
                vals: &[1.0],
            },
            csr: crate::lp::safe_dual::CsrView::EMPTY,
            all_vals_finite_nz: true,
            nonzero_obj_cols: None,
        };
        let mut scratch = SafeDualScratch::default();
        let (db, _) = eval_unscaled_safe_dual_into(
            &safe_in,
            &clamped_y,
            SafeDualEvalRequest::SafeBoundAndReducedCosts,
            &mut scratch,
        );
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
        solver.basis.basic_vars = vec![0];
        solver.basis.var_status = vec![VarStatus::basic(0), VarStatus::AT_LOWER, VarStatus::FIXED];
        solver.refactorize_and_recompute(true, RefactorCause::BasisChange);
        assert!(solver.max_dual_infeas() > 0.5);

        assert_eq!(
            solver.run_dual_phase_ii(PerturbPolicy::Disabled, None, None, SolveContext::FullSolve),
            PhaseResult::NumericalError
        );

        solver.basis.reduced_costs.fill(0.0);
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
            safe_dual_mode: crate::lp::SafeDualPolicy::RecoverBeforeRefactor,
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

        solver.basis.x_basic[0] += 1e-5;
        solver.rebuild_infeas_rows();
        assert!(solver.max_primal_row_residual() > 1e-7);

        solver.meta.solve_telemetry = LpTelemetry::for_solve();
        let res =
            solver.run_dual_phase_ii(PerturbPolicy::Disabled, None, None, SolveContext::FullSolve);
        assert_eq!(res, PhaseResult::Optimal);
        assert_eq!(solver.meta.solve_telemetry.refactor_certificate, 1);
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

        let mut true_cost = solver_clean.bc.cost.clone();
        true_cost[10] = 2.0 - 5.0 * dual_tol;
        solver_clean.meta.solve_telemetry = LpTelemetry::for_solve();
        let mut saved_cost = Some(true_cost);
        let res_clean = solver_clean.dual_phase_ii_loop(
            PerturbPolicy::Disabled,
            None,
            None,
            SolveContext::FullSolve,
            &mut saved_cost,
        );
        assert_eq!(res_clean, PhaseResult::Optimal);
        assert_eq!(solver_clean.meta.solve_telemetry.refactor_certificate, 0);
        assert_eq!(solver_clean.factor.num_etas(), 10);
        assert!(solver_clean.compute_current_safe_min_dual(None).is_some());

        let mut solver_dirty = DualSimplexSolver::new(&lp_clean, false);
        let _ = solver_dirty.solve_with_bounds(&lp_clean.col_lb, &lp_clean.col_ub, None, &cfg);
        solver_dirty.basis.x_basic[0] += 1e-5;
        solver_dirty.rebuild_infeas_rows();
        let mut true_cost_dirty = solver_dirty.bc.cost.clone();
        true_cost_dirty[10] = 2.0 - 5.0 * dual_tol;
        solver_dirty.meta.solve_telemetry = LpTelemetry::for_solve();
        let mut saved_cost_dirty = Some(true_cost_dirty);
        let res_dirty = solver_dirty.dual_phase_ii_loop(
            PerturbPolicy::Disabled,
            None,
            None,
            SolveContext::FullSolve,
            &mut saved_cost_dirty,
        );
        assert_eq!(res_dirty, PhaseResult::Optimal);
        assert_eq!(solver_dirty.meta.solve_telemetry.refactor_certificate, 1);
        assert_eq!(solver_dirty.factor.num_etas(), 0);
        assert!(solver_dirty.max_primal_row_residual() <= 1e-12);

        let lp_high_eta = make_independent_ge_lp(20);
        let mut solver_high_eta = DualSimplexSolver::new(&lp_high_eta, false);
        let _ =
            solver_high_eta.solve_with_bounds(&lp_high_eta.col_lb, &lp_high_eta.col_ub, None, &cfg);
        assert_eq!(solver_high_eta.factor.num_etas(), 20);
        let mut true_cost_high = solver_high_eta.bc.cost.clone();
        true_cost_high[20] = 2.0 - 5.0 * solver_high_eta.dual_tol();
        solver_high_eta.meta.solve_telemetry = LpTelemetry::for_solve();
        let mut saved_cost_high = Some(true_cost_high);
        let res_high = solver_high_eta.dual_phase_ii_loop(
            PerturbPolicy::Disabled,
            None,
            None,
            SolveContext::FullSolve,
            &mut saved_cost_high,
        );
        assert_eq!(res_high, PhaseResult::Optimal);
        assert_eq!(solver_high_eta.meta.solve_telemetry.refactor_certificate, 1);
        assert_eq!(solver_high_eta.factor.num_etas(), 0);
    }
}
