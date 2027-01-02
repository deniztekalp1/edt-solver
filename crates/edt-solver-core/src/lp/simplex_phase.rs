//! Dual Simplex Phase II pivot loop, dual-feasibility/anti-cycling guard, primal cleanup,
//! bound-flip application, and exact outward-rounded Farkas infeasibility certification.

use std::collections::BTreeSet;

use crate::budget::Timer;
use crate::lp::dual_simplex::{
    DualSimplexSolver, MAX_CLEAN_PRIMAL_RESIDUAL, PIVOT_TOL, PhaseResult, RefactorCause,
};
use crate::lp::lu::SparseVec;
use crate::lp::sift::PrimalDevexOutcome;
use crate::lp::simplex_pricing::{LeavingRowChoice, RatioPricingRule, RatioTestChoice};
use crate::lp::{
    ScaledLpModel, VarStatus, VarStatusKind, add_directed, default_nonbasic_status, term_bound_down,
};

const STALL_PERTURB_THRESHOLD: u64 = 40;
const NORM_THRESHOLD: f64 = f64::MIN_POSITIVE * ((1u64 << 53) as f64);
const RAY_DROP_TOL: f64 = 1e-12;
const CERT_REL_MARGIN: f64 = 1e-9;

// ---------------------------------------------------------------------------
// ProgressGuard & nonbasic status carry-over (anti-cycling)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::lp) enum PerturbPolicy {
    Disabled,
    Allowed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::lp) enum SolveContext {
    FullSolve,
    Probe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Progress {
    Continue,
    TriggerPerturb,
    Exhausted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum GuardPhase {
    #[default]
    Normal,
    Perturbed,
    Bland {
        cleaned: bool,
    },
}

#[derive(Debug, Default)]
pub(super) struct ProgressGuard {
    seen: BTreeSet<u64>,
    hash: u64,
    synced_at: Option<u64>,
    phase: GuardPhase,
}

impl ProgressGuard {
    pub(super) fn bland(&self) -> bool {
        matches!(self.phase, GuardPhase::Bland { .. })
    }

    pub(super) fn on_perturbation(&mut self) {
        if self.phase == GuardPhase::Normal {
            self.phase = GuardPhase::Perturbed;
            self.seen.clear();
        }
    }

    pub(super) fn on_cleanup(&mut self) -> Progress {
        match self.phase {
            GuardPhase::Bland { cleaned: true } => Progress::Exhausted,
            GuardPhase::Bland { cleaned: false } => {
                self.phase = GuardPhase::Bland { cleaned: true };
                self.seen.clear();
                Progress::Continue
            }
            GuardPhase::Normal | GuardPhase::Perturbed => Progress::Continue,
        }
    }

    pub(super) fn invalidate(&mut self) {
        self.synced_at = None;
    }

    fn toggle(&mut self, var: usize, at_upper: bool) {
        self.hash ^= zobrist_key(var, at_upper);
    }

    pub(super) fn on_flips(&mut self, flips: &[usize]) {
        for &j in flips {
            self.toggle(j, false);
            self.toggle(j, true);
        }
    }

    pub(super) fn on_pivot(&mut self, entering: (usize, VarStatus), leaving: (usize, VarStatus)) {
        for (v, st) in [entering, leaving] {
            if let Some(at_upper) = bound_side(st) {
                self.toggle(v, at_upper);
            }
        }
    }

    pub(super) fn record(
        &mut self,
        statuses: &[VarStatus],
        refactorizations: u64,
        allow_perturb: bool,
    ) -> Progress {
        if self.synced_at != Some(refactorizations) {
            self.synced_at = Some(refactorizations);
            self.hash = 0;
            for (v, &st) in statuses.iter().enumerate() {
                if let Some(at_upper) = bound_side(st) {
                    self.toggle(v, at_upper);
                }
            }
        }
        if self.seen.insert(self.hash) {
            return Progress::Continue;
        }
        match self.phase {
            GuardPhase::Bland { .. } => Progress::Exhausted,
            GuardPhase::Normal if allow_perturb => Progress::TriggerPerturb,
            GuardPhase::Normal | GuardPhase::Perturbed => {
                self.phase = GuardPhase::Bland { cleaned: false };
                self.seen.clear();
                Progress::Continue
            }
        }
    }
}

fn bound_side(st: VarStatus) -> Option<bool> {
    match st.kind() {
        VarStatusKind::Basic(_) => None,
        VarStatusKind::AtUpper => Some(true),
        VarStatusKind::AtLower | VarStatusKind::Fixed | VarStatusKind::Zero => Some(false),
    }
}

fn zobrist_key(var: usize, at_upper: bool) -> u64 {
    let mut z = ((var as u64) << 1 | u64::from(at_upper)).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[must_use]
pub(super) fn carried_nonbasic_status(
    l: f64,
    u: f64,
    d: f64,
    dual_tol: f64,
    prev: VarStatus,
) -> VarStatus {
    let st = default_nonbasic_status(l, u, d);
    let both_bounds =
        matches!(st, VarStatus::AT_LOWER | VarStatus::AT_UPPER) && l.is_finite() && u.is_finite();
    let has_position = matches!(prev, VarStatus::AT_LOWER | VarStatus::AT_UPPER);
    if both_bounds && has_position && d.abs() <= dual_tol {
        prev
    } else {
        st
    }
}

// ---------------------------------------------------------------------------
// Exact outward-rounded Farkas infeasibility certification
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
pub(in crate::lp) struct FarkasScratch {
    a_lo: Vec<f64>,
    a_hi: Vec<f64>,
    mark: Vec<u32>,
    stamp: u32,
    touched: Vec<usize>,
}

impl Clone for FarkasScratch {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl FarkasScratch {
    fn reset_for_cols(&mut self, n: usize) -> u32 {
        if self.a_lo.len() < n {
            self.a_lo.resize(n, 0.0);
            self.a_hi.resize(n, 0.0);
            self.mark.resize(n, 0);
        }
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.mark.fill(0);
            self.stamp = 1;
        }
        self.touched.clear();
        self.stamp
    }
}

#[inline]
fn mul_directed(a: f64, b: f64, up: bool) -> Option<f64> {
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    if a == 0.0 || b == 0.0 {
        return Some(0.0);
    }
    let p = a * b;
    let e = a.mul_add(b, -p);
    if !p.is_finite() || !e.is_finite() {
        return None;
    }
    let out = if p.abs() >= NORM_THRESHOLD {
        if up {
            if e > 0.0 { p.next_up() } else { p }
        } else if e < 0.0 {
            p.next_down()
        } else {
            p
        }
    } else if up {
        p.next_up()
    } else {
        p.next_down()
    };
    out.is_finite().then_some(out)
}

fn accumulate_ray_cols(
    model: &ScaledLpModel,
    ray: &[(usize, f64)],
    scratch: &mut FarkasScratch,
) -> Option<usize> {
    let n = model.num_cols();
    let (row_starts, row_cols, orig_row_vals) =
        (model.row_starts(), model.row_cols(), model.orig_row_vals());
    let stamp = scratch.reset_for_cols(n);
    let mut touched_nnz = 0usize;

    for &(r, yr) in ray {
        let (start, end) = (row_starts[r], row_starts[r + 1]);
        touched_nnz = touched_nnz.saturating_add(end - start);
        for pos in start..end {
            let (j, coeff) = (row_cols[pos] as usize, orig_row_vals[pos]);
            if j >= n || !coeff.is_finite() {
                return None;
            }
            if coeff == 0.0 {
                continue;
            }
            let (p_lo, p_hi) = (
                mul_directed(yr, coeff, false)?,
                mul_directed(yr, coeff, true)?,
            );
            if scratch.mark[j] == stamp {
                let next_lo = add_directed(scratch.a_lo[j], p_lo, false);
                let next_hi = add_directed(scratch.a_hi[j], p_hi, true);
                if !next_lo.is_finite() || !next_hi.is_finite() {
                    return None;
                }
                scratch.a_lo[j] = next_lo;
                scratch.a_hi[j] = next_hi;
            } else {
                scratch.mark[j] = stamp;
                scratch.touched.push(j);
                scratch.a_lo[j] = p_lo;
                scratch.a_hi[j] = p_hi;
            }
        }
    }
    Some(touched_nnz)
}

pub(in crate::lp) fn try_certify_farkas_infeasible(
    model: &ScaledLpModel,
    col_lb: &[f64],
    col_ub: &[f64],
    rho: &SparseVec,
    leaving_sign: f64,
    scratch: &mut FarkasScratch,
) -> Option<Vec<(usize, f64)>> {
    let (n, m) = (model.num_cols(), model.num_rows());
    if col_lb.len() != n
        || col_ub.len() != n
        || !leaving_sign.is_finite()
        || leaving_sign == 0.0
        || rho.indices.is_empty()
    {
        return None;
    }

    let (row_scale, row_lhs, row_rhs) = (
        model.row_scale(),
        model.orig_row_lhs(),
        model.orig_row_rhs(),
    );
    let ray_sign = -leaving_sign;
    let mut ray = Vec::with_capacity(rho.indices.len());
    let mut b_up = 0.0_f64;

    for (&r, &val) in rho.indices.iter().zip(rho.values.iter()) {
        if r >= m || !val.is_finite() {
            return None;
        }
        let yr = ray_sign * val * row_scale[r];
        if !yr.is_finite() {
            return None;
        }
        if yr.abs() <= RAY_DROP_TOL {
            continue;
        }
        let side = if yr > 0.0 { row_rhs[r] } else { row_lhs[r] };
        if !side.is_finite() {
            return None;
        }
        b_up = add_directed(b_up, mul_directed(yr, side, true)?, true);
        if !b_up.is_finite() {
            return None;
        }
        ray.push((r, yr));
    }
    if ray.is_empty() {
        return None;
    }

    let touched_nnz = accumulate_ray_cols(model, &ray, scratch)?;
    let mut min_act_down = 0.0_f64;
    for &j in &scratch.touched {
        let (raw_lb, raw_ub) = (col_lb[j], col_ub[j]);
        if raw_lb.is_nan() || raw_ub.is_nan() {
            return None;
        }
        let (lb, ub) = (raw_lb.min(raw_ub), raw_lb.max(raw_ub));
        let lo_term = term_bound_down(scratch.a_lo[j], lb, ub)?;
        let hi_term = term_bound_down(scratch.a_hi[j], lb, ub)?;
        min_act_down = add_directed(min_act_down, lo_term.min(hi_term), false);
        if !min_act_down.is_finite() {
            return None;
        }
    }

    crate::work::add((ray.len() + touched_nnz + scratch.touched.len()).max(1) as u64);
    let scale = 1.0 + b_up.abs().max(min_act_down.abs());
    let thresh = add_directed(b_up, CERT_REL_MARGIN * scale, true);
    (min_act_down.is_finite() && thresh.is_finite() && min_act_down > thresh).then_some(ray)
}

// ---------------------------------------------------------------------------
// Dual Phase II loop context & helpers
// ---------------------------------------------------------------------------

struct PhaseIiCtx {
    refactor_freq: usize,
    stall_iters: u64,
    perturbed: bool,
    pert_base_mag: f64,
    guard: ProgressGuard,
    signs_checked_at: Option<u64>,
    cur_obj: f64,
    cleanup_attempts: u32,
    last_cutoff_refactor_iter: Option<u64>,
}

#[derive(Clone, Copy)]
struct DualPivotStep {
    row_p: usize,
    leaving_sign: f64,
    entering_q: usize,
    alpha_pq: f64,
    pivot_ftran: f64,
    rho_norm_sq: f64,
    need_tau: bool,
    tau_aligned: bool,
    tau_nnz: usize,
}

impl DualSimplexSolver {
    /// Runs Dual Simplex Phase II on the current `lb`, `ub`, `cost`.
    pub(super) fn run_dual_phase_ii(
        &mut self,
        perturb: PerturbPolicy,
        dual_cutoff: Option<f64>,
        obj_override: Option<&[f64]>,
        solve_ctx: SolveContext,
    ) -> PhaseResult {
        let mut saved_cost = None;
        let res = self.dual_phase_ii_loop(
            perturb,
            dual_cutoff,
            obj_override,
            solve_ctx,
            &mut saved_cost,
        );
        if let Some(true_cost) = saved_cost {
            self.bc.cost = true_cost;
            self.bc.cost_dirty = true;
        }
        res
    }

    fn shift_wrong_sign(&mut self, v: usize, saved_cost: &mut Option<Vec<f64>>) {
        let d = self.basis.reduced_costs[v];
        let wrong_sign = match self.basis.var_status[v].kind() {
            VarStatusKind::AtLower => d < 0.0,
            VarStatusKind::AtUpper => d > 0.0,
            VarStatusKind::Zero => d != 0.0,
            VarStatusKind::Basic(_) | VarStatusKind::Fixed => false,
        };
        if wrong_sign {
            if saved_cost.is_none() {
                *saved_cost = Some(self.bc.cost.clone());
            }
            self.bc.cost[v] -= d;
            self.basis.reduced_costs[v] = 0.0;
        }
    }

    fn step_reduced_costs(&mut self, lambda: f64) {
        for &j in &self.pricing.row_alpha_idx {
            let before = self.basis.reduced_costs[j];
            let after = before - lambda * self.pricing.row_alpha_vals[j];
            self.basis.reduced_costs[j] = after;
            if before * after <= 0.0 && after != 0.0 {
                self.pricing.flips_buf.push(j);
            }
        }
    }

    fn shift_after_step(&mut self, saved_cost: &mut Option<Vec<f64>>) {
        for i in 0..self.pricing.flips_buf.len() {
            let v = self.pricing.flips_buf[i];
            self.shift_wrong_sign(v, saved_cost);
        }
    }

    fn shift_all_signs(&mut self, saved_cost: &mut Option<Vec<f64>>) {
        let accepted = self.dual_tol() * 10.0;
        for idx in 0..self.active_var_count() {
            let v = self.active_var_at(idx);
            if self.basis.reduced_costs[v].abs() <= accepted {
                self.shift_wrong_sign(v, saved_cost);
            }
        }
    }

    pub(super) fn repair_dual_infeas_nonbasic(&mut self) {
        let d_tol = self.dual_tol();
        for idx in 0..self.active_var_count() {
            let v = self.active_var_at(idx);
            self.repair_single_nonbasic(v, d_tol);
        }
    }

    #[inline]
    fn repair_single_nonbasic(&mut self, v: usize, d_tol: f64) {
        match self.basis.var_status[v].kind() {
            VarStatusKind::AtLower
                if self.bc.ub[v].is_finite()
                    && (self.bc.ub[v] - self.bc.lb[v]).abs() > 1e-12
                    && self.basis.reduced_costs[v] < -d_tol =>
            {
                self.set_var_status(v, VarStatus::AT_UPPER);
            }
            VarStatusKind::AtUpper
                if self.bc.lb[v].is_finite()
                    && (self.bc.ub[v] - self.bc.lb[v]).abs() > 1e-12
                    && self.basis.reduced_costs[v] > d_tol =>
            {
                self.set_var_status(v, VarStatus::AT_LOWER);
            }
            VarStatusKind::Basic(_)
            | VarStatusKind::AtLower
            | VarStatusKind::AtUpper
            | VarStatusKind::Fixed
            | VarStatusKind::Zero => {}
        }
    }

    fn has_unbounded_dual_infeas(&self, d_tol: f64) -> bool {
        self.any_active_var(|v| {
            let d = self.basis.reduced_costs[v];
            match self.basis.var_status[v].kind() {
                VarStatusKind::AtLower => d < -d_tol && !self.bc.ub[v].is_finite(),
                VarStatusKind::AtUpper => d > d_tol && !self.bc.lb[v].is_finite(),
                VarStatusKind::Zero => d.abs() > d_tol,
                VarStatusKind::Basic(_) | VarStatusKind::Fixed => false,
            }
        })
    }

    fn certify_farkas(&mut self, leaving_sign: f64) -> Option<Vec<(usize, f64)>> {
        try_certify_farkas_infeasible(
            &self.model,
            &self.bc.cur_col_lb,
            &self.bc.cur_col_ub,
            &self.ftran.rho,
            leaving_sign,
            &mut self.pricing.farkas_scratch,
        )
    }

    fn unperturb_and_refactor(
        &mut self,
        ctx: &mut PhaseIiCtx,
        cause: RefactorCause,
        saved_cost: &mut Option<Vec<f64>>,
    ) {
        if let Some(orig_c) = saved_cost.take() {
            self.bc.cost = orig_c;
        }
        ctx.perturbed = false;
        ctx.pert_base_mag = 0.0;
        self.refactorize_and_recompute(false, cause);
        self.repair_dual_infeas_nonbasic();
        ctx.guard.invalidate();
        ctx.signs_checked_at = None;
        self.recompute_primal();
        ctx.cur_obj = self.current_min_obj();
    }

    fn check_early_dual_cutoff(
        &mut self,
        ctx: &mut PhaseIiCtx,
        dual_cutoff: Option<f64>,
        obj_override: Option<&[f64]>,
    ) -> bool {
        let cutoff_stride = if self.sift.active { 256 } else { 16 };
        let Some(cut) = dual_cutoff else {
            return false;
        };
        if ctx.perturbed
            || !self.meta.iters.is_multiple_of(cutoff_stride)
            || ctx.cur_obj <= cut + 1e-6 * (1.0 + cut.abs())
        {
            return false;
        }
        if self
            .compute_current_safe_min_dual_no_refactor(obj_override)
            .is_some_and(|db| db > cut)
        {
            return true;
        }
        if !self.sift.active
            && self.factor.num_etas() > 0
            && ctx
                .last_cutoff_refactor_iter
                .is_none_or(|prev| self.meta.iters.saturating_sub(prev) >= 64)
        {
            self.refactorize_and_recompute(false, RefactorCause::DualCutoffVerify);
            ctx.last_cutoff_refactor_iter = Some(self.meta.iters);
            ctx.cur_obj = self.current_min_obj();
            if self.max_dual_infeas() <= self.dual_tol() * 10.0
                && ctx.cur_obj > cut + 1e-6 * (1.0 + cut.abs())
                && self
                    .compute_current_safe_min_dual_no_refactor(obj_override)
                    .is_some_and(|db| db > cut)
            {
                return true;
            }
        }
        false
    }

    fn handle_unperturb_cleanup(
        &mut self,
        ctx: &mut PhaseIiCtx,
        saved_cost: &mut Option<Vec<f64>>,
        duals_recomputed: bool,
        t_opt: Timer,
    ) -> Option<PhaseResult> {
        if let Some(orig_c) = saved_cost.take() {
            self.bc.cost = orig_c;
        }
        ctx.perturbed = false;
        ctx.pert_base_mag = 0.0;
        ctx.stall_iters = 0;

        let (fac_b, rec_b) = self.factor_recomp_times();
        let can_reuse_clean_lu = self.factor.num_etas() == 0
            || (!self.factor.needs_refactor(ctx.refactor_freq)
                && self.factor.num_etas() < ctx.refactor_freq / 2
                && self.max_primal_row_residual() <= MAX_CLEAN_PRIMAL_RESIDUAL);
        if can_reuse_clean_lu {
            if !duals_recomputed {
                self.recompute_duals();
            }
        } else {
            self.refactorize_and_recompute(false, RefactorCause::Unperturb);
        }
        let dual_tol = self.dual_tol();
        let primal_feas = self.select_leaving_row(false).is_none();
        let max_dinf = self.max_dual_infeas();
        self.record_recompute_excl(t_opt, fac_b, rec_b);
        if primal_feas && max_dinf <= dual_tol * 10.0 {
            return Some(PhaseResult::Optimal);
        }
        if primal_feas
            && max_dinf > dual_tol
            && (self.has_unbounded_dual_infeas(dual_tol) || ctx.cleanup_attempts >= 1)
            && let Some(done) = self.try_primal_cleanup_after_unperturb(ctx)
        {
            return Some(done);
        }

        let t_rep = Timer::start();
        if ctx.guard.on_cleanup() == Progress::Exhausted {
            self.meta.solve_telemetry.recompute_time_s += t_rep.elapsed_s();
            return Some(PhaseResult::NumericalError);
        }
        self.repair_dual_infeas_nonbasic();
        ctx.guard.invalidate();
        ctx.signs_checked_at = None;
        let need_p1_cleanup = self.max_dual_infeas() > dual_tol * 20.0;
        self.meta.solve_telemetry.recompute_time_s += t_rep.elapsed_s();
        if need_p1_cleanup {
            if ctx.cleanup_attempts >= 4 {
                return Some(PhaseResult::NumericalError);
            }
            ctx.cleanup_attempts += 1;
            let p1 = self.run_dual_phase_i(true);
            if p1 != PhaseResult::Optimal {
                return Some(if p1 == PhaseResult::Infeasible {
                    PhaseResult::NumericalError
                } else {
                    p1
                });
            }
        }
        let t_rp = Timer::start();
        self.recompute_primal();
        ctx.cur_obj = self.current_min_obj();
        self.meta.solve_telemetry.recompute_time_s += t_rp.elapsed_s();
        None
    }

    fn try_primal_cleanup_after_unperturb(&mut self, ctx: &mut PhaseIiCtx) -> Option<PhaseResult> {
        if self.sift.active {
            match self.run_primal_devex_phase_ii(512, false) {
                PrimalDevexOutcome::Optimal => Some(PhaseResult::Optimal),
                PrimalDevexOutcome::TimeLimit => Some(PhaseResult::TimeLimit),
                PrimalDevexOutcome::IterationLimit => Some(PhaseResult::IterationLimit),
                PrimalDevexOutcome::NeedDualCleanup => {
                    ctx.cur_obj = self.current_min_obj();
                    None
                }
                PrimalDevexOutcome::Fallback => None,
            }
        } else {
            match self.run_primal_phase_ii_cleanup() {
                PhaseResult::Optimal => Some(PhaseResult::Optimal),
                PhaseResult::TimeLimit => Some(PhaseResult::TimeLimit),
                PhaseResult::IterationLimit => Some(PhaseResult::IterationLimit),
                PhaseResult::Infeasible | PhaseResult::DualCutoff | PhaseResult::NumericalError => {
                    None
                }
            }
        }
    }

    fn handle_primal_feasible_candidate(
        &mut self,
        ctx: &mut PhaseIiCtx,
        is_probe: bool,
        saved_cost: &mut Option<Vec<f64>>,
    ) -> Option<PhaseResult> {
        let mut duals_recomputed = false;
        let t_opt = Timer::start();
        if !ctx.perturbed
            && let Some(orig_c) = saved_cost.take()
        {
            self.bc.cost = orig_c;
            self.recompute_duals();
            duals_recomputed = true;
            ctx.perturbed = self.max_dual_infeas() > self.dual_tol();
        }
        if ctx.perturbed {
            return self.handle_unperturb_cleanup(ctx, saved_cost, duals_recomputed, t_opt);
        }

        let (fac_b, rec_b) = self.factor_recomp_times();
        if self.factor.num_etas() > 0 {
            let fast_ok = !self.factor.needs_refactor(ctx.refactor_freq)
                && self.max_dual_infeas() <= self.dual_tol() * 10.0
                && (is_probe || self.max_primal_row_residual() <= MAX_CLEAN_PRIMAL_RESIDUAL);
            if !fast_ok {
                self.refactorize_and_recompute(false, RefactorCause::SimplexVerify);
                ctx.cur_obj = self.current_min_obj();
                if self.select_leaving_row(false).is_some() {
                    self.record_recompute_excl(t_opt, fac_b, rec_b);
                    return None;
                }
            }
        }
        let final_dinf = self.max_dual_infeas();
        self.record_recompute_excl(t_opt, fac_b, rec_b);
        if final_dinf > self.dual_tol() * 10.0 {
            Some(PhaseResult::NumericalError)
        } else {
            Some(PhaseResult::Optimal)
        }
    }

    fn handle_ratio_none(
        &mut self,
        ctx: &mut PhaseIiCtx,
        leaving_sign: f64,
        saved_cost: &mut Option<Vec<f64>>,
    ) -> Option<PhaseResult> {
        let t_farkas = Timer::start();
        let (fac_b, rec_b) = self.factor_recomp_times();
        if (self.factor.num_etas() > 0 || ctx.perturbed)
            && !self.meta.in_phase_i
            && let Some(ray) = self.certify_farkas(leaving_sign)
        {
            self.meta.solve_telemetry.recompute_time_s += t_farkas.elapsed_s();
            self.meta.last_farkas_ray = Some(ray);
            return Some(PhaseResult::Infeasible);
        }
        if self.sift.active && !self.meta.in_phase_i {
            if let Some(ray) = self.certify_farkas(leaving_sign) {
                self.meta.last_farkas_ray = Some(ray);
            } else {
                self.sift.last_infeas_sign = leaving_sign;
            }
            self.meta.solve_telemetry.recompute_time_s += t_farkas.elapsed_s();
            return Some(PhaseResult::Infeasible);
        }
        if self.factor.num_etas() > 0 {
            self.refactorize_and_recompute(false, RefactorCause::FarkasVerify);
            ctx.cur_obj = self.current_min_obj();
            self.record_recompute_excl(t_farkas, fac_b, rec_b);
            return None;
        }
        if ctx.perturbed {
            self.unperturb_and_refactor(ctx, RefactorCause::Unperturb, saved_cost);
            self.record_recompute_excl(t_farkas, fac_b, rec_b);
            return None;
        }
        if !self.meta.in_phase_i {
            let Some(ray) = self.certify_farkas(leaving_sign) else {
                self.meta.solve_telemetry.recompute_time_s += t_farkas.elapsed_s();
                return Some(PhaseResult::NumericalError);
            };
            self.meta.last_farkas_ray = Some(ray);
        }
        self.meta.solve_telemetry.recompute_time_s += t_farkas.elapsed_s();
        Some(PhaseResult::Infeasible)
    }

    fn check_pivot_stability(
        &mut self,
        ctx: &mut PhaseIiCtx,
        p: usize,
        alpha_pq: f64,
        saved_cost: &mut Option<Vec<f64>>,
    ) -> Result<f64, Option<PhaseResult>> {
        let mut pivot_ftran = 0.0_f64;
        for (&idx, &val) in self
            .ftran
            .alpha_q
            .indices
            .iter()
            .zip(self.ftran.alpha_q.values.iter())
        {
            if idx == p {
                pivot_ftran = val;
                break;
            }
        }
        let piv_mag = pivot_ftran.abs().max(alpha_pq.abs());
        let piv_tol = (1e-4 * 1.0_f64.max(piv_mag)).min(1e-2 * piv_mag);
        if pivot_ftran.abs() > PIVOT_TOL && (pivot_ftran - alpha_pq).abs() <= piv_tol {
            return Ok(pivot_ftran);
        }
        if self.factor.num_etas() > 0 {
            self.refactorize_and_recompute(false, RefactorCause::Numerical);
            ctx.cur_obj = self.current_min_obj();
            return Err(None);
        }
        if ctx.perturbed {
            self.unperturb_and_refactor(ctx, RefactorCause::Numerical, saved_cost);
            return Err(None);
        }
        Err(Some(PhaseResult::NumericalError))
    }

    fn compute_tau_for_pivot(
        &mut self,
        joint_tau_nnz: Option<usize>,
        t_pivot: &mut Option<Timer>,
    ) -> (f64, bool, usize) {
        let rho_norm_sq: f64 = self.ftran.rho.values.iter().map(|&v| v * v).sum();
        let need_tau = self.ftran.alpha_q.len() > 1;
        let tau_nnz = if let Some(tnnz) = joint_tau_nnz {
            tnnz
        } else if need_tau {
            self.ftran.rho_pairs.clear();
            for (&r, &v) in self
                .ftran
                .rho
                .indices
                .iter()
                .zip(self.ftran.rho.values.iter())
            {
                self.ftran.rho_pairs.push((r, v));
            }
            if let Some(t) = t_pivot.as_mut() {
                self.meta.solve_telemetry.pivot_update_time_s += t.lap_s() * 64.0;
            }
            self.factor
                .ftran_sparse(&self.ftran.rho_pairs, &mut self.ftran.tau);
            if let Some(t) = t_pivot.as_mut() {
                self.meta.solve_telemetry.ftran_time_s += t.lap_s() * 64.0;
            }
            self.ftran.tau.len()
        } else {
            0
        };
        (rho_norm_sq, need_tau, tau_nnz)
    }

    fn commit_dual_pivot(
        &mut self,
        ctx: &mut PhaseIiCtx,
        step: DualPivotStep,
        saved_cost: &mut Option<Vec<f64>>,
    ) -> f64 {
        let p = step.row_p;
        let q = step.entering_q;
        let v_p = self.basis.basic_vars[p];
        let target_vp = if step.leaving_sign < 0.0 {
            self.basis.basic_lb[p]
        } else {
            self.basis.basic_ub[p]
        };
        let primal_diff = self.basis.x_basic[p] - target_vp;
        let delta_xq = primal_diff / step.pivot_ftran;
        let xq_old = self.nonbasic_val(q);
        let inv_piv = 1.0 / step.pivot_ftran;

        if step.need_tau {
            self.apply_primal_dse_update(p, delta_xq, inv_piv, step.rho_norm_sq, step.tau_aligned);
        }
        self.basis.x_basic[p] = xq_old + delta_xq;
        self.basis.dse_weights[p] = (step.rho_norm_sq * inv_piv * inv_piv).max(1e-4);

        let raw_lambda = self.basis.reduced_costs[q] / step.alpha_pq;
        let lambda = if step.leaving_sign < 0.0 {
            raw_lambda.min(0.0)
        } else {
            raw_lambda.max(0.0)
        };
        if lambda != 0.0 {
            self.step_reduced_costs(lambda);
            for (&r, &v) in self
                .ftran
                .rho
                .indices
                .iter()
                .zip(self.ftran.rho.values.iter())
            {
                self.basis.dual_y[r] += lambda * v;
            }
        }
        self.basis.reduced_costs[q] = 0.0;
        self.basis.reduced_costs[v_p] = -lambda;
        self.shift_after_step(saved_cost);

        self.basis.basic_vars[p] = q;
        self.basis.basic_lb[p] = self.bc.lb[q];
        self.basis.basic_ub[p] = self.bc.ub[q];
        let q_status = self.basis.var_status[q];
        self.set_var_status(q, VarStatus::basic(p));
        let vp_status = if (self.bc.ub[v_p] - self.bc.lb[v_p]).abs() <= 1e-12 {
            VarStatus::FIXED
        } else if step.leaving_sign < 0.0 {
            VarStatus::AT_LOWER
        } else {
            VarStatus::AT_UPPER
        };
        self.set_var_status(v_p, vp_status);
        ctx.guard.on_pivot((q, q_status), (v_p, vp_status));
        self.track_infeas_row(p);

        if ctx.perturbed
            && !ctx.guard.bland()
            && ctx.pert_base_mag > 0.0
            && self.basis.reduced_costs[v_p].abs() < ctx.pert_base_mag * 0.1
        {
            let u = self.next_rand_unit();
            let shift = match self.basis.var_status[v_p].kind() {
                VarStatusKind::AtLower => ctx.pert_base_mag * (0.25 + u),
                VarStatusKind::AtUpper => -ctx.pert_base_mag * (0.25 + u),
                VarStatusKind::Basic(_) | VarStatusKind::Fixed | VarStatusKind::Zero => 0.0,
            };
            if shift != 0.0 {
                self.bc.cost[v_p] += shift;
                self.basis.reduced_costs[v_p] += shift;
            }
        }

        self.meta.iters += 1;
        crate::work::add(
            ((self.model.num_rows() / 4)
                + self.ftran.rho.len()
                + self.pricing.row_alpha_idx.len()
                + self.ftran.alpha_q.len()
                + step.tau_nnz
                + 1) as u64,
        );
        (lambda * primal_diff).abs()
    }

    fn activate_perturbation(&mut self, ctx: &mut PhaseIiCtx, saved_cost: &mut Option<Vec<f64>>) {
        saved_cost.get_or_insert_with(|| self.bc.cost.clone());
        ctx.guard.on_perturbation();
        ctx.pert_base_mag = self.apply_cost_perturbation();
        ctx.perturbed = true;
        ctx.stall_iters = 0;
        ctx.cur_obj = self.current_min_obj();
    }

    fn post_pivot_step(
        &mut self,
        ctx: &mut PhaseIiCtx,
        step: DualPivotStep,
        step_obj: f64,
        allow_perturb: bool,
        saved_cost: &mut Option<Vec<f64>>,
        t_pivot: &mut Option<Timer>,
    ) -> Option<PhaseResult> {
        let m = self.model.num_rows();
        ctx.cur_obj += step_obj;
        let is_stalled = if ctx.perturbed {
            step_obj <= 1e-15 * (1.0 + ctx.pert_base_mag)
        } else {
            step_obj <= 1e-12 * (1.0 + ctx.cur_obj.abs())
        };
        if is_stalled {
            self.meta.solve_telemetry.degenerate_pivots += 1;
            ctx.stall_iters += 1;
            if allow_perturb
                && !ctx.perturbed
                && !ctx.guard.bland()
                && ctx.stall_iters >= STALL_PERTURB_THRESHOLD
            {
                self.activate_perturbation(ctx, saved_cost);
            } else if ctx.perturbed && ctx.stall_iters >= (m as u64).saturating_mul(10).max(20_000)
            {
                return Some(PhaseResult::NumericalError);
            }
        } else {
            ctx.stall_iters = 0;
        }

        let refactorizations = self.meta.solve_telemetry.refactorizations;
        match ctx.guard.record(
            &self.basis.var_status,
            refactorizations,
            allow_perturb && !ctx.perturbed,
        ) {
            Progress::Continue => {}
            Progress::TriggerPerturb => {
                self.activate_perturbation(ctx, saved_cost);
                let _ = ctx
                    .guard
                    .record(&self.basis.var_status, refactorizations, false);
            }
            Progress::Exhausted => return Some(PhaseResult::NumericalError),
        }

        let ft_ok = self
            .factor
            .update_forrest_tomlin(step.row_p, step.pivot_ftran);
        if let Some(t) = t_pivot.as_mut() {
            self.meta.solve_telemetry.pivot_update_time_s += t.lap_s() * 64.0;
        }
        if !ft_ok || self.factor.needs_refactor(ctx.refactor_freq) {
            let cause = if ft_ok {
                RefactorCause::UpdateLimit
            } else {
                RefactorCause::Numerical
            };
            self.refactorize_and_recompute(false, cause);
            ctx.cur_obj = self.current_min_obj();
        }
        None
    }

    pub(super) fn dual_phase_ii_loop(
        &mut self,
        perturb: PerturbPolicy,
        dual_cutoff: Option<f64>,
        obj_override: Option<&[f64]>,
        solve_ctx: SolveContext,
        saved_cost: &mut Option<Vec<f64>>,
    ) -> PhaseResult {
        let t_init = Timer::start();
        let mut ctx = PhaseIiCtx {
            refactor_freq: self.refactor_freq(),
            stall_iters: 0,
            perturbed: false,
            pert_base_mag: 0.0,
            guard: ProgressGuard::default(),
            signs_checked_at: None,
            cur_obj: self.current_min_obj(),
            cleanup_attempts: 0,
            last_cutoff_refactor_iter: None,
        };
        self.rebuild_infeas_rows();
        self.meta.solve_telemetry.setup_teardown_time_s += t_init.elapsed_s();

        loop {
            if self.meta.iters >= self.meta.config.max_iters {
                return PhaseResult::IterationLimit;
            }
            if (self.meta.iters.is_multiple_of(128)
                && (self.meta.budget.is_time_exceeded() || self.is_cancelled()))
                || crate::work::stop_reached()
            {
                return PhaseResult::TimeLimit;
            }
            if self.check_early_dual_cutoff(&mut ctx, dual_cutoff, obj_override) {
                return PhaseResult::DualCutoff;
            }
            if ctx.signs_checked_at != Some(self.meta.solve_telemetry.refactorizations) {
                ctx.signs_checked_at = Some(self.meta.solve_telemetry.refactorizations);
                let t_signs = Timer::start();
                self.shift_all_signs(saved_cost);
                self.meta.solve_telemetry.recompute_time_s += t_signs.elapsed_s();
            }

            if let Some(done) = self.dual_phase_ii_step(&mut ctx, perturb, solve_ctx, saved_cost) {
                return done;
            }
        }
    }

    fn dual_phase_ii_step(
        &mut self,
        ctx: &mut PhaseIiCtx,
        perturb: PerturbPolicy,
        solve_ctx: SolveContext,
        saved_cost: &mut Option<Vec<f64>>,
    ) -> Option<PhaseResult> {
        let allow_perturb = perturb == PerturbPolicy::Allowed;
        let is_probe = solve_ctx == SolveContext::Probe;
        self.meta.sample_counter = self.meta.sample_counter.wrapping_add(1);
        let mut t_pivot = self
            .meta
            .sample_counter
            .is_multiple_of(64)
            .then(Timer::start);
        let leaving = self.select_leaving_row(ctx.guard.bland());
        if let Some(t) = t_pivot.as_mut() {
            self.meta.solve_telemetry.leaving_row_time_s += t.lap_s() * 64.0;
        }
        let Some(LeavingRowChoice {
            row_p: p,
            leaving_sign,
            violation,
        }) = leaving
        else {
            return self.handle_primal_feasible_candidate(ctx, is_probe, saved_cost);
        };

        self.factor.btran_unit(p, &mut self.ftran.rho);
        if let Some(t) = t_pivot.as_mut() {
            self.meta.solve_telemetry.btran_time_s += t.lap_s() * 64.0;
        }
        self.compute_pivot_row();
        if let Some(t) = t_pivot.as_mut() {
            self.meta.solve_telemetry.pricing_time_s += t.lap_s() * 64.0;
        }
        let ratio_rule = if ctx.guard.bland() {
            RatioPricingRule::Bland
        } else {
            RatioPricingRule::HarrisBfrt
        };
        let ratio_res = self.dual_ratio_test(leaving_sign, violation, ctx.perturbed, ratio_rule);
        if let Some(t) = t_pivot.as_mut() {
            self.meta.solve_telemetry.ratio_test_time_s += t.lap_s() * 64.0;
        }
        let Some(RatioTestChoice {
            entering_var: q,
            alpha_pq,
            has_flips,
        }) = ratio_res
        else {
            return self.handle_ratio_none(ctx, leaving_sign, saved_cost);
        };

        let joint_tau_nnz = self.ftran_var_col_maybe_joint_tau(q);
        if let Some(t) = t_pivot.as_mut() {
            self.meta.solve_telemetry.ftran_time_s += t.lap_s() * 64.0;
        }
        let pivot_ftran = match self.check_pivot_stability(ctx, p, alpha_pq, saved_cost) {
            Ok(piv) => piv,
            Err(res) => return res,
        };
        let (rho_norm_sq, need_tau, tau_nnz) =
            self.compute_tau_for_pivot(joint_tau_nnz, &mut t_pivot);

        if has_flips {
            if let Some(t) = t_pivot.as_mut() {
                self.meta.solve_telemetry.pivot_update_time_s += t.lap_s() * 64.0;
            }
            ctx.guard.on_flips(&self.pricing.flips_buf);
            self.apply_bound_flips();
            if let Some(t) = t_pivot.as_mut() {
                let dt = t.lap_s() * 64.0;
                self.meta.solve_telemetry.flip_ftran_time_s += dt;
                self.meta.solve_telemetry.ftran_time_s += dt;
            }
        }

        let step = DualPivotStep {
            row_p: p,
            leaving_sign,
            entering_q: q,
            alpha_pq,
            pivot_ftran,
            rho_norm_sq,
            need_tau,
            tau_aligned: joint_tau_nnz.is_some(),
            tau_nnz,
        };
        let step_obj = self.commit_dual_pivot(ctx, step, saved_cost);
        self.post_pivot_step(ctx, step, step_obj, allow_perturb, saved_cost, &mut t_pivot)
    }

    pub(super) fn ftran_var_col(&mut self, var: usize) {
        let n = self.model.num_cols();
        if var < n {
            let (col_starts, col_rows, col_vals) = (
                self.model.col_starts(),
                self.model.col_rows(),
                self.model.col_vals(),
            );
            self.ftran.col_entries.clear();
            for pos in col_starts[var]..col_starts[var + 1] {
                self.ftran.col_entries.push((col_rows[pos], col_vals[pos]));
            }
            self.factor
                .ftran_sparse_save_spike(&self.ftran.col_entries, &mut self.ftran.alpha_q);
        } else {
            let col_entries = [(var - n, -1.0)];
            self.factor
                .ftran_sparse_save_spike(&col_entries, &mut self.ftran.alpha_q);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ColIdx;
    use crate::lp::{LpConfig, LpProblem, LpStatus};
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    #[test]
    fn carried_status_gives_up_the_position_only_when_it_must() {
        const INF: f64 = f64::INFINITY;
        const TOL: f64 = 1e-7;
        let (lo, up) = (VarStatus::AT_LOWER, VarStatus::AT_UPPER);
        let (fixed, zero) = (VarStatus::FIXED, VarStatus::ZERO);
        let cases = [
            ((0.0, 1.0), 0.0, up, up),
            ((0.0, 1.0), 1e-12, up, up),
            ((0.0, 1.0), -1e-12, lo, lo),
            ((0.0, 1.0), TOL, up, up),
            ((0.0, 1.0), 1.0, up, lo),
            ((0.0, 1.0), -1.0, lo, up),
            ((0.0, INF), 0.0, up, lo),
            ((-INF, 1.0), 0.0, lo, up),
            ((-INF, INF), 0.0, up, zero),
            ((1.0, 1.0), 0.0, up, fixed),
            ((0.0, 1.0), 0.0, fixed, lo),
            ((0.0, 1.0), -1.0, fixed, up),
            ((0.0, 1.0), 0.0, zero, lo),
        ];
        for ((l, u), d, prev, want) in cases {
            assert_eq!(carried_nonbasic_status(l, u, d, TOL, prev), want);
        }
    }

    #[test]
    fn guard_switches_to_bland_on_a_repeat_when_perturb_disallowed_and_gives_up_on_the_next() {
        let start = [
            VarStatus::AT_LOWER,
            VarStatus::AT_UPPER,
            VarStatus::basic(0),
        ];
        let after = [
            VarStatus::basic(0),
            VarStatus::AT_UPPER,
            VarStatus::AT_LOWER,
        ];
        let mut guard = ProgressGuard::default();
        for expected_bland in [false, true] {
            assert_eq!(guard.record(&start, 0, false), Progress::Continue);
            guard.on_pivot((0, start[0]), (2, after[2]));
            assert_eq!(guard.record(&after, 0, false), Progress::Continue);
            assert_eq!(guard.bland(), expected_bland);
            guard.on_pivot((2, after[2]), (0, start[0]));
            if !expected_bland {
                assert_eq!(guard.record(&start, 0, false), Progress::Continue);
                assert!(guard.bland());
            }
        }
        assert_eq!(guard.record(&start, 0, false), Progress::Exhausted);
    }

    #[test]
    fn guard_triggers_perturbation_before_bland_when_allowed() {
        let start = [
            VarStatus::AT_LOWER,
            VarStatus::AT_UPPER,
            VarStatus::basic(0),
        ];
        let after = [
            VarStatus::basic(0),
            VarStatus::AT_UPPER,
            VarStatus::AT_LOWER,
        ];
        let mut guard = ProgressGuard::default();

        assert_eq!(guard.record(&start, 0, true), Progress::Continue);
        guard.on_pivot((0, start[0]), (2, after[2]));
        assert_eq!(guard.record(&after, 0, true), Progress::Continue);
        guard.on_pivot((2, after[2]), (0, start[0]));
        assert_eq!(guard.record(&start, 0, true), Progress::TriggerPerturb);
        assert!(!guard.bland());

        guard.on_perturbation();
        assert_eq!(guard.record(&start, 0, false), Progress::Continue);
        assert!(!guard.bland());

        guard.on_pivot((0, start[0]), (2, after[2]));
        assert_eq!(guard.record(&after, 0, true), Progress::Continue);
        guard.on_pivot((2, after[2]), (0, start[0]));
        assert_eq!(guard.record(&start, 0, true), Progress::Continue);
        assert!(guard.bland());

        assert_eq!(guard.record(&start, 0, true), Progress::Continue);
        guard.on_pivot((0, start[0]), (2, after[2]));
        assert_eq!(guard.record(&after, 0, true), Progress::Continue);
        guard.on_pivot((2, after[2]), (0, start[0]));
        assert_eq!(guard.record(&start, 0, true), Progress::Exhausted);
    }

    #[test]
    fn incremental_hash_equals_rebuilt_hash() {
        let before = [
            VarStatus::AT_LOWER,
            VarStatus::AT_UPPER,
            VarStatus::basic(0),
            VarStatus::AT_LOWER,
        ];
        let after = [
            VarStatus::basic(0),
            VarStatus::AT_LOWER,
            VarStatus::AT_UPPER,
            VarStatus::AT_UPPER,
        ];
        let mut tracked = ProgressGuard::default();
        assert_eq!(tracked.record(&before, 0, true), Progress::Continue);
        tracked.on_flips(&[1, 3]);
        tracked.on_pivot((0, before[0]), (2, after[2]));
        let mut rebuilt = ProgressGuard::default();
        assert_eq!(rebuilt.record(&after, 0, true), Progress::Continue);
        assert_eq!(tracked.hash, rebuilt.hash);
    }

    fn sparse_rho(entries: &[(usize, f64)]) -> SparseVec {
        let mut s = SparseVec::default();
        for &(i, v) in entries {
            s.push(i, v);
        }
        s
    }

    #[test]
    fn certifies_infeasible_lp_with_etas_without_certificate_refactorization() {
        let vars = vec![
            Variable {
                name: "x0".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 10.0,
                obj: -3.0,
            },
            Variable {
                name: "x1".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 10.0,
                obj: -2.0,
            },
            Variable {
                name: "x2".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 10.0,
                obj: -1.0,
            },
        ];
        let rows = vec![
            ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 6.0,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            },
            ConstraintRow {
                name: "r1".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 8.0,
                cols: vec![ColIdx(1), ColIdx(2)],
                vals: vec![1.0, 2.0],
            },
            ConstraintRow {
                name: "r2".to_string(),
                sense: RowSense::Ge,
                lhs: 4.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(2)],
                vals: vec![1.0, 1.0],
            },
        ];
        let mip = MipProblem::new(
            "farkas_eta_fastpath".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        let cfg = LpConfig::default();

        let mut solver = DualSimplexSolver::new(&lp, true);
        let root = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &cfg);
        assert_eq!(root.status, LpStatus::Optimal);
        let _ = solver.take_telemetry();

        let mut child1_ub = lp.col_ub.clone();
        child1_ub[0] = 2.0;
        let sol1 = solver.solve_with_bounds(&lp.col_lb, &child1_ub, Some(&root.basis), &cfg);
        assert_eq!(sol1.status, LpStatus::Optimal);
        assert!(solver.factor.num_etas() > 0);
        let _ = solver.take_telemetry();

        let mut child2_ub = child1_ub;
        child2_ub[2] = 1.5;
        let sol2 = solver.solve_with_bounds(&lp.col_lb, &child2_ub, Some(&sol1.basis), &cfg);
        assert_eq!(sol2.status, LpStatus::Infeasible);
        assert!(sol2.farkas_ray.is_some());
        let tel2 = solver.take_telemetry();
        assert_eq!(tel2.refactor_certificate, 0);
        assert_eq!(tel2.refactor_basis_change, 0);
    }

    #[test]
    fn never_falsely_certifies_feasible_nearly_feasible_or_unbounded_lps() {
        let mip = MipProblem::new(
            "tight_feasible".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 0.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 0.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "r0".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 2.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "r1".to_string(),
                    sense: RowSense::Ge,
                    lhs: 2.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
            ],
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        let model = ScaledLpModel::from_lp_with_scaling(&lp, false);
        let mut scratch = FarkasScratch::default();

        let mut check_reject = |lb: &[f64], ub: &[f64], entries: &[(usize, f64)]| {
            let rho = sparse_rho(entries);
            assert!(
                try_certify_farkas_infeasible(&model, lb, ub, &rho, 1.0, &mut scratch).is_none()
            );
        };
        check_reject(&lp.col_lb, &lp.col_ub, &[(0, -1.0), (1, 1.0)]);
        check_reject(&lp.col_lb, &lp.col_ub, &[(0, -1.0 - 1e-10), (1, 1.0)]);
        check_reject(&[1.0 + 1e-12, 1.0], &[2.0, 2.0], &[(0, -1.0)]);
        check_reject(
            &[0.0, f64::NEG_INFINITY],
            &[1.0, f64::INFINITY],
            &[(0, -1.0 / 3.0), (1, 1.0 / 3.0)],
        );
        check_reject(&lp.col_lb, &lp.col_ub, &[(0, 1.0)]);
    }

    #[test]
    fn handles_extreme_scaling_and_ranged_negative_rows_soundly() {
        let mip = MipProblem::new(
            "extreme_scale_ranged".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Continuous,
                    lb: -10.0,
                    ub: 10.0,
                    obj: 1.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 1e6,
                    obj: -1.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "r0".to_string(),
                    sense: RowSense::Le,
                    lhs: -2e8,
                    rhs: 1e8,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1e8, -1e-8],
                },
                ConstraintRow {
                    name: "r1".to_string(),
                    sense: RowSense::Ge,
                    lhs: 2e8,
                    rhs: 3e8,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1e8, -1e-8],
                },
            ],
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        let model = ScaledLpModel::from_lp_with_scaling(&lp, true);
        let mut scratch = FarkasScratch::default();
        let rs = model.row_scale();
        let rho_valid = sparse_rho(&[(0, 1.0 / rs[0]), (1, -1.0 / rs[1])]);
        assert!(
            try_certify_farkas_infeasible(
                &model,
                &lp.col_lb,
                &lp.col_ub,
                &rho_valid,
                -1.0,
                &mut scratch,
            )
            .is_some()
        );

        let mut lp_feas = lp;
        lp_feas.row_rhs[0] = 2.5e8;
        let model_feas = ScaledLpModel::from_lp_with_scaling(&lp_feas, true);
        let rs_f = model_feas.row_scale();
        let rho_same = sparse_rho(&[(0, 1.0 / rs_f[0]), (1, -1.0 / rs_f[1])]);
        assert!(
            try_certify_farkas_infeasible(
                &model_feas,
                &lp_feas.col_lb,
                &lp_feas.col_ub,
                &rho_same,
                -1.0,
                &mut scratch,
            )
            .is_none()
        );
    }

    #[test]
    fn uses_tightened_node_bounds_not_root_model_bounds() {
        let mip = MipProblem::new(
            "node_bounds_check".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![Variable {
                name: "x0".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 10.0,
                obj: 1.0,
            }],
            vec![ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Ge,
                lhs: 5.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0)],
                vals: vec![1.0],
            }],
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        let model = ScaledLpModel::from_lp_with_scaling(&lp, true);
        let mut scratch = FarkasScratch::default();
        let rs = model.row_scale();
        let rho = sparse_rho(&[(0, -1.0 / rs[0])]);
        assert!(
            try_certify_farkas_infeasible(&model, &[0.0], &[10.0], &rho, -1.0, &mut scratch)
                .is_none()
        );
        assert!(
            try_certify_farkas_infeasible(&model, &[0.0], &[4.0], &rho, -1.0, &mut scratch)
                .is_some()
        );
    }
}
