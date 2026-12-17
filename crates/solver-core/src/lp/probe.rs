//! Rollback strong-branching probes and live-LU unscaled BTRAN on [`DualSimplexSolver`].
//!
//! Captures a factored parent-node snapshot once per B&B node so sibling down/up
//! strong-branching probes roll back `U` + Forrest-Tomlin etas in place without
//! recomputing LU factorizations or allocating primal/dual/basis vectors.

use crate::budget::{Budget, Timer};
use crate::lp::dual_simplex::{
    MAX_REFACTOR_FREQ, PhaseResult, RefactorCause, has_infeasible_bounds_slices, to_orig_obj_sense,
};
use crate::lp::lu::{BasisFactor, SparseVec};
use crate::lp::model::scale_bound;
use crate::lp::{Basis, DualSimplexSolver, LpConfig, LpStatus, VarStatus, compute_safe_dual_bound};
use crate::problem::ObjSense;
use crate::stats::LpTelemetry;
use crate::types::ExactLpDual;

mod footprint;

/// Payload budget per parent checkpoint, shared by sibling probe workers.
/// Excludes allocator metadata and the workers' own pre-existing workspace.
const SNAPSHOT_BYTES: usize = 32 * 1024 * 1024;

/// Lightweight strong-branching LP probe result avoiding primal/dual/basis allocations.
#[derive(Debug, Clone, Copy)]
pub struct LpProbeOutcome {
    pub status: LpStatus,
    /// Objective value in the original problem's sense (and including `obj_offset`).
    pub obj_value: f64,
    /// Verified safe dual bound in the original problem's sense (Neumaier-Shcherbina).
    pub safe_dual_bound: Option<ExactLpDual>,
    /// Total simplex iterations performed (Phase I + Phase II).
    pub iters: u64,
}

/// Factored parent-node simplex state captured once per B&B node for zero-refactor probes.
#[derive(Debug, Clone)]
pub struct ProbeParentSnapshot {
    basic_vars: Vec<usize>,
    var_status: Vec<VarStatus>,
    x_basic: Vec<f64>,
    nonbasic_vals: Vec<f64>,
    dual_y: Vec<f64>,
    reduced_costs: Vec<f64>,
    dse_weights: Vec<f64>,
    factor: BasisFactor,
    refactor_count_at_snap: u64,
}

impl ProbeParentSnapshot {
    /// Total refactorizations recorded on the solver when this snapshot was captured.
    #[inline]
    #[must_use]
    pub const fn refactor_count_at_snap(&self) -> u64 {
        self.refactor_count_at_snap
    }

    /// LU nonzeros in the captured parent basis factorization.
    #[inline]
    #[must_use]
    pub const fn lu_nnz(&self) -> usize {
        self.factor.lu_nnz()
    }
}

impl DualSimplexSolver {
    /// Ensures `parent_basis` is loaded and cleanly factored on `self`, returning a reusable
    /// rollback snapshot if the cloned payload fits the per-parent budget.
    pub fn capture_probe_snapshot(&mut self, parent_basis: &Basis) -> Option<ProbeParentSnapshot> {
        self.capture_with_budget(parent_basis, SNAPSHOT_BYTES)
    }

    fn capture_with_budget(
        &mut self,
        parent_basis: &Basis,
        budget: usize,
    ) -> Option<ProbeParentSnapshot> {
        let m = self.model.num_rows();
        let total = self.model.num_total();
        if m == 0 || parent_basis.basic_vars.len() != m || parent_basis.var_status.len() != total {
            return None;
        }

        if self.cost_dirty {
            self.cost.copy_from_slice(self.model.base_cost());
            self.max_abs_cost = self.model.base_max_abs_cost();
            self.cost_dirty = false;
            self.factor_valid = false;
        }

        let refactor_freq = (m / 3).clamp(32, MAX_REFACTOR_FREQ);
        let eta_cap = (refactor_freq / 4).max(1);
        let already_factored = self.factor_valid
            && self.factor.num_etas() < eta_cap
            && self.basic_vars == parent_basis.basic_vars;

        if already_factored {
            let status_changed = self.var_status != parent_basis.var_status;
            self.var_status.copy_from_slice(&parent_basis.var_status);
            if let Some(ref w) = parent_basis.dse_weights
                && w.len() == m
            {
                self.dse_weights.copy_from_slice(w);
            }
            if status_changed {
                self.recompute_primal();
            }
        } else {
            self.basic_vars.copy_from_slice(&parent_basis.basic_vars);
            self.var_status.copy_from_slice(&parent_basis.var_status);
            if let Some(ref w) = parent_basis.dse_weights
                && w.len() == m
            {
                self.dse_weights.copy_from_slice(w);
            } else {
                self.dse_weights.fill(1.0);
            }
            self.solve_telemetry = LpTelemetry::default();
            self.refactorize_and_recompute(true, RefactorCause::BasisChange);
            self.accum_telemetry.0.merge(&self.solve_telemetry);
            self.factor_valid = true;
        }

        if self.snapshot_bytes() > budget {
            return None;
        }

        let n = self.model.num_cols();
        let nonbasic_vals: Vec<f64> = (0..n)
            .map(|j| {
                if matches!(self.var_status[j], VarStatus::Basic(_)) {
                    0.0
                } else {
                    self.nonbasic_val(j)
                }
            })
            .collect();

        Some(ProbeParentSnapshot {
            basic_vars: self.basic_vars.clone(),
            var_status: self.var_status.clone(),
            x_basic: self.x_basic.clone(),
            nonbasic_vals,
            dual_y: self.dual_y.clone(),
            reduced_costs: self.reduced_costs.clone(),
            dse_weights: self.dse_weights.clone(),
            factor: self.factor.clone(),
            refactor_count_at_snap: self.accum_telemetry.0.refactorizations,
        })
    }

    /// Restores the factored parent simplex state from `snapshot` without refactoring.
    pub fn restore_probe_snapshot(&mut self, snapshot: &ProbeParentSnapshot) {
        let m = self.model.num_rows();
        let total = self.model.num_total();
        if snapshot.basic_vars.len() != m || snapshot.var_status.len() != total {
            return;
        }
        if self.cost_dirty {
            self.cost.copy_from_slice(self.model.base_cost());
            self.max_abs_cost = self.model.base_max_abs_cost();
            self.cost_dirty = false;
        }
        self.basic_vars.copy_from_slice(&snapshot.basic_vars);
        self.sync_basic_bounds();
        self.var_status.copy_from_slice(&snapshot.var_status);
        self.x_basic.copy_from_slice(&snapshot.x_basic);
        self.dual_y.copy_from_slice(&snapshot.dual_y);
        self.reduced_costs.copy_from_slice(&snapshot.reduced_costs);
        self.dse_weights.copy_from_slice(&snapshot.dse_weights);
        restore_factor_from(&mut self.factor, &snapshot.factor);
        self.factor_valid = true;
    }

    /// Runs a lightweight strong-branching LP probe under bounds `[col_lb, col_ub]`.
    ///
    /// When `snapshot` is `Some`, restores the factored parent state in place (zero LU
    /// refactorizations) before running Dual Simplex and returns [`LpProbeOutcome`] without
    /// allocating primal, dual, reduced-cost, or basis vectors.
    pub fn probe_with_snapshot(
        &mut self,
        col_lb: &[f64],
        col_ub: &[f64],
        snapshot: Option<&ProbeParentSnapshot>,
        parent_basis: &Basis,
        config: &LpConfig,
    ) -> LpProbeOutcome {
        let solve_timer = Timer::start();
        self.solve_telemetry = LpTelemetry::for_solve();
        let outcome =
            self.probe_with_snapshot_inner(col_lb, col_ub, snapshot, parent_basis, config);
        self.solve_telemetry.solve_time_s = solve_timer.elapsed_s();
        self.accum_telemetry.0.merge(&self.solve_telemetry);
        outcome
    }

    fn probe_with_snapshot_inner(
        &mut self,
        col_lb: &[f64],
        col_ub: &[f64],
        snapshot: Option<&ProbeParentSnapshot>,
        parent_basis: &Basis,
        config: &LpConfig,
    ) -> LpProbeOutcome {
        let m = self.model.num_rows();
        if self.model.trivially_infeasible()
            || has_infeasible_bounds_slices(
                col_lb,
                col_ub,
                self.model.orig_row_lhs(),
                self.model.orig_row_rhs(),
            )
        {
            return LpProbeOutcome {
                status: LpStatus::Infeasible,
                obj_value: f64::INFINITY,
                safe_dual_bound: None,
                iters: 0,
            };
        }

        if m == 0 {
            return self.probe_zero_row(col_lb, col_ub);
        }

        self.prepare_probe_bounds_and_config(col_lb, col_ub, config);
        if !self.load_probe_basis(snapshot, parent_basis) {
            self.factor_valid = false;
            return self.build_probe_outcome(LpStatus::TimeLimit);
        }

        let dual_tol_scaled = self.dual_tol();
        let mut ran_phase1 = false;
        if self.max_dual_infeas() > dual_tol_scaled {
            ran_phase1 = true;
            match self.run_dual_phase_i() {
                PhaseResult::Optimal => {}
                PhaseResult::IterationLimit => {
                    self.factor_valid = false;
                    return self.build_probe_outcome(LpStatus::IterationLimit);
                }
                PhaseResult::TimeLimit => {
                    self.factor_valid = false;
                    return self.build_probe_outcome(LpStatus::TimeLimit);
                }
                PhaseResult::NumericalError => {
                    self.factor_valid = false;
                    return self.build_probe_outcome(LpStatus::NumericalError);
                }
                PhaseResult::Infeasible | PhaseResult::DualCutoff => {
                    self.factor_valid = false;
                    let status = self.resolve_dual_infeasible_status();
                    return self.build_probe_outcome(status);
                }
            }
        }

        if let Some(snap) = snapshot
            && !ran_phase1
            && snap.x_basic.len() == m
            && snap.nonbasic_vals.len() == self.model.num_cols()
        {
            self.update_primal_from_snapshot(snap);
        } else {
            self.recompute_primal();
        }
        let cutoff = self.config.dual_obj_cutoff;
        let phase2_res = self.run_dual_phase_ii(true, cutoff, None, true);
        self.factor_valid = matches!(
            phase2_res,
            PhaseResult::Optimal | PhaseResult::DualCutoff | PhaseResult::Infeasible
        );
        let status = match phase2_res {
            PhaseResult::Optimal => LpStatus::Optimal,
            PhaseResult::DualCutoff => LpStatus::DualCutoff,
            PhaseResult::Infeasible => LpStatus::Infeasible,
            PhaseResult::IterationLimit => LpStatus::IterationLimit,
            PhaseResult::TimeLimit => LpStatus::TimeLimit,
            PhaseResult::NumericalError => LpStatus::NumericalError,
        };
        self.build_probe_outcome(status)
    }

    fn prepare_probe_bounds_and_config(
        &mut self,
        col_lb: &[f64],
        col_ub: &[f64],
        config: &LpConfig,
    ) {
        let n = self.model.num_cols();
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

        self.cur_col_lb.copy_from_slice(col_lb);
        self.cur_col_ub.copy_from_slice(col_ub);
        let col_scale = self.model.col_scale();
        for j in 0..n {
            let inv_cs = 1.0 / col_scale[j];
            self.lb[j] = scale_bound(col_lb[j], inv_cs);
            self.ub[j] = scale_bound(col_ub[j], inv_cs);
        }

        if self.cost_dirty {
            self.cost.copy_from_slice(self.model.base_cost());
            self.max_abs_cost = self.model.base_max_abs_cost();
            self.cost_dirty = false;
            self.factor_valid = false;
        }
    }

    /// Loads parent basis from `snapshot` (zero refactor) or warm-starts from `parent_basis`.
    /// Returns `false` if time limit expired during fallback refactorization.
    fn load_probe_basis(
        &mut self,
        snapshot: Option<&ProbeParentSnapshot>,
        parent_basis: &Basis,
    ) -> bool {
        let n = self.model.num_cols();
        let m = self.model.num_rows();
        let total = self.model.num_total();

        if let Some(snap) = snapshot
            && snap.basic_vars.len() == m
            && snap.var_status.len() == total
        {
            self.solve_telemetry.warm_starts = 1;
            self.basic_vars.copy_from_slice(&snap.basic_vars);
            self.sync_basic_bounds();
            self.var_status.copy_from_slice(&snap.var_status);
            self.dual_y.copy_from_slice(&snap.dual_y);
            self.reduced_costs.copy_from_slice(&snap.reduced_costs);
            self.dse_weights.copy_from_slice(&snap.dse_weights);
            restore_factor_from(&mut self.factor, &snap.factor);
            self.factor_valid = true;
            self.align_nonbasic_statuses();
            return true;
        }

        let refactor_freq = (m / 3).clamp(32, MAX_REFACTOR_FREQ);
        let basis_ok = parent_basis.basic_vars.len() == m && parent_basis.var_status.len() == total;
        let can_reuse = self.factor_valid
            && self.factor.num_etas() < refactor_freq / 2
            && basis_ok
            && parent_basis.basic_vars == self.basic_vars;

        if can_reuse {
            self.solve_telemetry.warm_starts = 1;
            self.sync_basic_bounds();
            self.var_status.copy_from_slice(&parent_basis.var_status);
            if let Some(ref w) = parent_basis.dse_weights
                && w.len() == m
            {
                self.dse_weights.copy_from_slice(w);
            }
            self.align_nonbasic_statuses();
            return true;
        }

        if basis_ok {
            self.solve_telemetry.warm_starts = 1;
            self.basic_vars.copy_from_slice(&parent_basis.basic_vars);
            self.var_status.copy_from_slice(&parent_basis.var_status);
            if let Some(ref w) = parent_basis.dse_weights
                && w.len() == m
            {
                self.dse_weights.copy_from_slice(w);
            } else {
                self.dse_weights.fill(1.0);
            }
        } else {
            let b = Basis::all_logical(n, m, &self.lb[..n], &self.ub[..n], &self.cost[..n]);
            self.basic_vars = b.basic_vars;
            self.var_status = b.var_status;
            self.dse_weights.fill(1.0);
        }
        self.refactorize_and_recompute(true, RefactorCause::BasisChange);
        self.align_nonbasic_statuses();
        !self.budget.is_time_exceeded()
    }

    fn probe_zero_row(&self, col_lb: &[f64], col_ub: &[f64]) -> LpProbeOutcome {
        let orig_sense = self.model.orig_sense();
        let orig_obj = self.model.orig_obj();
        let mut min_obj = self.model.min_obj_offset();
        for j in 0..orig_obj.len() {
            let (l, u, c) = (col_lb[j], col_ub[j], orig_obj[j]);
            if c > 0.0 {
                if !l.is_finite() {
                    return LpProbeOutcome {
                        status: LpStatus::Unbounded,
                        obj_value: match orig_sense {
                            ObjSense::Minimize => f64::NEG_INFINITY,
                            ObjSense::Maximize => f64::INFINITY,
                        },
                        safe_dual_bound: None,
                        iters: 0,
                    };
                }
                min_obj += c * l;
            } else if c < 0.0 {
                if !u.is_finite() {
                    return LpProbeOutcome {
                        status: LpStatus::Unbounded,
                        obj_value: match orig_sense {
                            ObjSense::Minimize => f64::NEG_INFINITY,
                            ObjSense::Maximize => f64::INFINITY,
                        },
                        safe_dual_bound: None,
                        iters: 0,
                    };
                }
                min_obj += c * u;
            }
        }
        let safe_dual_bound = compute_safe_dual_bound(
            self.model.min_obj_offset(),
            (col_lb, col_ub),
            (&[], &[]),
            &[],
            orig_obj,
        )
        .map(|min_db| ExactLpDual(to_orig_obj_sense(orig_sense, min_db)));
        LpProbeOutcome {
            status: LpStatus::Optimal,
            obj_value: to_orig_obj_sense(orig_sense, min_obj),
            safe_dual_bound,
            iters: 0,
        }
    }

    fn update_primal_from_snapshot(&mut self, snap: &ProbeParentSnapshot) {
        let n = self.model.num_cols();
        let m = self.model.num_rows();
        let col_starts = self.model.col_starts();
        let col_rows = self.model.col_rows();
        let col_vals = self.model.col_vals();
        // Charge the actual scatter work. A full rebuild also visits logical
        // columns, so reserve one pass over those plus the structural entries.
        let mut remaining = m + col_vals.len() / 2;
        let mut changed = false;
        for j in 0..n {
            if matches!(self.var_status[j], VarStatus::Basic(_)) {
                continue;
            }
            let delta = self.nonbasic_val(j) - snap.nonbasic_vals[j];
            if delta == 0.0 {
                continue;
            }
            let range = col_starts[j]..col_starts[j + 1];
            if !delta.is_finite() || range.len() > remaining {
                self.recompute_primal();
                return;
            }
            remaining -= range.len();
            if !changed {
                self.flip_rhs.resize(m, 0.0);
                self.flip_rhs.fill(0.0);
                changed = true;
            }
            for pos in range {
                self.flip_rhs[col_rows[pos]] -= col_vals[pos] * delta;
            }
        }
        self.x_basic.copy_from_slice(&snap.x_basic);
        if changed {
            self.factor.ftran_dense(&mut self.flip_rhs);
            for (xb, &dx) in self.x_basic.iter_mut().zip(&self.flip_rhs) {
                *xb += dx;
            }
        }
        self.rebuild_infeas_rows();
    }

    fn build_probe_outcome(&mut self, status: LpStatus) -> LpProbeOutcome {
        let want_safe = matches!(status, LpStatus::Optimal | LpStatus::DualCutoff);
        let min_safe_dual = want_safe
            .then(|| self.compute_current_safe_min_dual(None))
            .flatten();
        let min_primal_obj = match status {
            LpStatus::Optimal => self.unscaled_primal_min_obj(),
            LpStatus::Infeasible => f64::INFINITY,
            LpStatus::Unbounded => f64::NEG_INFINITY,
            _ => self.current_min_obj(),
        };
        let orig_sense = self.model.orig_sense();
        LpProbeOutcome {
            status,
            obj_value: to_orig_obj_sense(orig_sense, min_primal_obj),
            safe_dual_bound: min_safe_dual
                .map(|min_db| ExactLpDual(to_orig_obj_sense(orig_sense, min_db))),
            iters: self.iters,
        }
    }

    fn unscaled_primal_min_obj(&self) -> f64 {
        let n = self.model.num_cols();
        let orig_obj = self.model.orig_obj();
        let col_scale = self.model.col_scale();
        let mut obj = self.model.min_obj_offset();
        for j in 0..n {
            let cj = orig_obj[j];
            if cj == 0.0 {
                continue;
            }
            let scaled_x = match self.var_status[j] {
                VarStatus::Basic(p) => self.x_basic[p],
                _ => self.nonbasic_val(j),
            };
            let mut x = scaled_x * col_scale[j];
            if x < self.cur_col_lb[j] && self.cur_col_lb[j] - x <= 1e-7 {
                x = self.cur_col_lb[j];
            } else if x > self.cur_col_ub[j] && x - self.cur_col_ub[j] <= 1e-7 {
                x = self.cur_col_ub[j];
            }
            obj += cj * x;
        }
        obj
    }

    /// Computes exact unscaled BTRAN vector `rho_unscaled = B^{-T} e_{basic_pos}` directly
    /// from the live Ruiz-scaled LU factorization (including all active Forrest-Tomlin etas).
    ///
    /// In scaled space, `B_s = R * B * D_B` where `(D_B)_{p,p} = col_scale[v_p]` for structural
    /// `v_p < n` and `1 / row_scale[v_p - n]` for logical `v_p >= n`. Hence:
    /// `B^{-T} e_p = (D_B)_{p,p} * R * (B_s^{-T} e_p)`.
    ///
    /// Returns `false` if no valid factorization is active, `basic_pos >= num_rows`, or any
    /// rescaled value is non-finite.
    pub fn btran_unscaled_unit(&mut self, basic_pos: usize, out: &mut SparseVec) -> bool {
        out.clear();
        let m = self.model.num_rows();
        if !self.factor_valid || basic_pos >= m || self.basic_vars.len() != m {
            return false;
        }
        let n = self.model.num_cols();
        let v_p = self.basic_vars[basic_pos];
        let row_scale = self.model.row_scale();
        let col_scale = self.model.col_scale();
        let basis_col_scale = if v_p < n {
            col_scale[v_p]
        } else {
            let r_idx = v_p - n;
            if r_idx >= m {
                return false;
            }
            1.0 / row_scale[r_idx]
        };
        if !basis_col_scale.is_finite() {
            return false;
        }

        self.factor.btran_unit(basic_pos, &mut self.rho);
        for (&r, &val) in self.rho.indices.iter().zip(self.rho.values.iter()) {
            let unscaled = val * row_scale[r] * basis_col_scale;
            if !unscaled.is_finite() {
                out.clear();
                return false;
            }
            if unscaled != 0.0 {
                out.push(r, unscaled);
            }
        }
        true
    }
}

/// Restores `dst` from `src` in place, reusing allocated `Vec` capacities and skipping `L`
/// (and `U` if untouched) whenever `factor_epoch` proves they are already identical.
fn restore_factor_from(dst: &mut BasisFactor, src: &BasisFactor) {
    if dst.dim != src.dim {
        dst.clone_from(src);
        return;
    }

    let same_l = src.factor_epoch != 0 && dst.factor_epoch == src.factor_epoch;
    if same_l && dst.update_count == src.update_count {
        restore_adaptive_from(&mut dst.adaptive, &src.adaptive);
        dst.last_spike.clear();
        return;
    }

    if !same_l {
        dst.row_perm.clone_from(&src.row_perm);
        dst.row_inv.clone_from(&src.row_inv);
        dst.col_perm.clone_from(&src.col_perm);
        dst.col_inv.clone_from(&src.col_inv);
        dst.l_col_starts.clone_from(&src.l_col_starts);
        dst.l_col_rows.clone_from(&src.l_col_rows);
        dst.l_col_vals.clone_from(&src.l_col_vals);
        dst.l_row_starts.clone_from(&src.l_row_starts);
        dst.l_row_cols.clone_from(&src.l_row_cols);
        dst.l_row_vals.clone_from(&src.l_row_vals);
        dst.lu_nnz = src.lu_nnz;
        dst.initial_u_nnz = src.initial_u_nnz;
        dst.factor_epoch = src.factor_epoch;
    }

    dst.u_diag.clone_from(&src.u_diag);
    dst.u_cols.clone_from(&src.u_cols);
    dst.u_rows.clone_from(&src.u_rows);
    dst.u_nnz = src.u_nnz;
    dst.update_count = src.update_count;

    dst.ft_eta_rows.clone_from(&src.ft_eta_rows);
    dst.ft_eta_starts.clone_from(&src.ft_eta_starts);
    dst.ft_eta_cols.clone_from(&src.ft_eta_cols);
    dst.ft_eta_vals.clone_from(&src.ft_eta_vals);
    dst.ft_eta_sigs.clone_from(&src.ft_eta_sigs);
    dst.last_spike.clear();
    restore_adaptive_from(&mut dst.adaptive, &src.adaptive);
}

fn restore_adaptive_from(
    dst: &mut crate::lp::lu_adaptive::AdaptiveState,
    src: &crate::lp::lu_adaptive::AdaptiveState,
) {
    dst.ftran_col = src.ftran_col;
    dst.ftran_tau = src.ftran_tau;
    dst.ftran_flip = src.ftran_flip;
    dst.btran = src.btran;
    dst.mode = src.mode;
    if dst.active_bits.len() != src.active_bits.len() {
        dst.active_bits.resize(src.active_bits.len(), 0);
    }
    if dst.summary_bits.len() != src.summary_bits.len() {
        dst.summary_bits.resize(src.summary_bits.len(), 0);
    }
    dst.u_moved_mark.clone_from(&src.u_moved_mark);
    dst.u_moved_stamp = src.u_moved_stamp;
    dst.u_moved_order.clone_from(&src.u_moved_order);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ColIdx;
    use crate::lp::LpProblem;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};

    fn make_multi_probe_lp() -> LpProblem {
        // Multi-variable fractional LP where sibling down/up probes exercise
        // Optimal, Infeasible, DualCutoff, and IterationLimit outcomes.
        let vars = vec![
            Variable {
                name: "x0".to_string(),
                var_type: VarType::Integer,
                lb: 0.0,
                ub: 5.0,
                obj: -7.0,
            },
            Variable {
                name: "x1".to_string(),
                var_type: VarType::Integer,
                lb: 0.0,
                ub: 5.0,
                obj: -5.0,
            },
            Variable {
                name: "x2".to_string(),
                var_type: VarType::Integer,
                lb: 0.0,
                ub: 5.0,
                obj: -4.0,
            },
            Variable {
                name: "x3".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 10.0,
                obj: -1.0,
            },
            Variable {
                name: "x4".to_string(),
                var_type: VarType::Integer,
                lb: 0.0,
                ub: 5.0,
                obj: 6.0,
            },
        ];
        let rows = vec![
            ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 11.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![3.0, 2.0, 1.0],
            },
            ConstraintRow {
                name: "r1".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 9.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(3)],
                vals: vec![1.0, 3.0, 2.0, 1.0],
            },
            ConstraintRow {
                name: "r2".to_string(),
                sense: RowSense::Ge,
                lhs: 3.5,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, 1.0],
            },
            ConstraintRow {
                name: "r3".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 7.5,
                cols: vec![ColIdx(2), ColIdx(3), ColIdx(4)],
                vals: vec![2.0, 1.0, -1.0],
            },
        ];
        let mip = MipProblem::new(
            "multi_probe".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        LpProblem::from_mip(&mip, None, None)
    }

    fn assert_probe_matches_ref(
        lp: &LpProblem,
        solver: &mut DualSimplexSolver,
        snap_ref: Option<&ProbeParentSnapshot>,
        root_basis: &Basis,
        bounds: (&[f64], &[f64]),
        pcfg: &LpConfig,
        expected_status: LpStatus,
    ) {
        let base_cfg = LpConfig::default();
        let probe_out = solver.probe_with_snapshot(bounds.0, bounds.1, snap_ref, root_basis, pcfg);
        let mut ref_solver = DualSimplexSolver::new(lp, true);
        let _ = ref_solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &base_cfg);
        let ref_sol = ref_solver.solve_with_bounds(bounds.0, bounds.1, Some(root_basis), pcfg);

        assert_eq!(probe_out.status, expected_status);
        assert_eq!(probe_out.status, ref_sol.status);
        assert_eq!(probe_out.iters, ref_sol.iters);
        if ref_sol.obj_value.is_finite() {
            assert!(
                (probe_out.obj_value - ref_sol.obj_value).abs() < 1e-9,
                "obj mismatch: {} vs {}",
                probe_out.obj_value,
                ref_sol.obj_value
            );
        } else {
            assert_eq!(
                probe_out.obj_value.is_infinite(),
                ref_sol.obj_value.is_infinite()
            );
        }
        if matches!(expected_status, LpStatus::Optimal | LpStatus::DualCutoff) {
            assert_eq!(
                probe_out.safe_dual_bound.is_some(),
                ref_sol.safe_dual_bound.is_some()
            );
            if let (Some(p_db), Some(r_db)) = (probe_out.safe_dual_bound, ref_sol.safe_dual_bound) {
                assert!(
                    (p_db.value() - r_db.value()).abs() < 1e-9,
                    "safe_dual_bound mismatch: {} vs {}",
                    p_db.value(),
                    r_db.value()
                );
            }
        } else {
            assert!(probe_out.safe_dual_bound.is_none());
        }
    }

    #[test]
    fn sparse_scatter_handles_more_than_32_nonbasic_bound_changes() {
        // Independent rows x_i + y_i = 1/2, min sum(x_i + 2 y_i).
        let m = 64;
        let n = m * 2;
        let lp = LpProblem {
            orig_sense: ObjSense::Minimize,
            min_obj_offset: 0.0,
            num_cols: n,
            num_rows: m,
            obj: (0..n).map(|j| if j < m { 1.0 } else { 2.0 }).collect(),
            col_lb: vec![0.0; n],
            col_ub: vec![1.0; n],
            row_lhs: vec![0.5; m],
            row_rhs: vec![0.5; m],
            orig_row_map: vec![None; m],
            col_starts: (0..=n).collect(),
            col_rows: (0..m).chain(0..m).collect(),
            col_vals: vec![1.0; n],
            row_starts: (0..=n).step_by(2).collect(),
            row_cols: (0..m).flat_map(|i| [i, i + m]).collect(),
            row_vals: vec![1.0; n],
            trivially_infeasible: false,
        };
        let mut solver = DualSimplexSolver::new(&lp, false);
        let cfg = LpConfig::default();
        let root = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &cfg);
        assert_eq!(root.obj_value, 32.0);
        let snapshot = solver.capture_probe_snapshot(&root.basis);
        assert!(snapshot.is_some());
        let mut lb = lp.col_lb.clone();
        for k in [48, 0, 1, 64] {
            lb.fill(0.0);
            lb[m..m + k].fill(0.25);
            let out =
                solver.probe_with_snapshot(&lb, &lp.col_ub, snapshot.as_ref(), &root.basis, &cfg);
            assert_eq!(out.status, LpStatus::Optimal);
            assert_eq!(out.obj_value, 32.0 + 0.25 * k as f64);
            assert!(
                out.safe_dual_bound
                    .is_some_and(|v| v.value() <= out.obj_value)
            );
        }
    }

    #[test]
    fn checkpoint_budget_accounts_for_actual_payload_and_falls_back() {
        let lp = make_multi_probe_lp();
        let cfg = LpConfig::default();
        let mut solver = DualSimplexSolver::new(&lp, true);
        let root = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &cfg);
        assert!(solver.capture_with_budget(&root.basis, 0).is_none());
        let bytes = solver.snapshot_bytes();
        assert!(solver.capture_with_budget(&root.basis, bytes - 1).is_none());
        assert!(solver.capture_with_budget(&root.basis, bytes).is_some());
        let mut reference = solver.clone();
        let warm = reference.solve_with_bounds(&lp.col_lb, &lp.col_ub, Some(&root.basis), &cfg);
        let fallback = solver.probe_with_snapshot(&lp.col_lb, &lp.col_ub, None, &root.basis, &cfg);
        assert_eq!(fallback.status, root.status);
        assert_eq!(fallback.obj_value, warm.obj_value);
        assert_eq!(fallback.iters, warm.iters);
        let bytes = solver.snapshot_bytes();
        solver.factor.last_spike.push((0, 1.0));
        assert_eq!(solver.snapshot_bytes(), bytes + size_of::<(usize, f64)>());
    }

    #[test]
    fn probe_with_snapshot_matches_solve_with_bounds_and_avoids_refactors() {
        let lp = make_multi_probe_lp();
        let base_cfg = LpConfig::default();

        let mut solver = DualSimplexSolver::new(&lp, true);
        let root = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &base_cfg);
        assert_eq!(root.status, LpStatus::Optimal);

        let snap = solver.capture_probe_snapshot(&root.basis);
        assert!(snap.is_some(), "small LP should capture rollback snapshot");
        let snap_ref = snap.as_ref();
        let _ = solver.take_telemetry();

        let (lb_opt_d, mut ub_opt_d) = (lp.col_lb.clone(), lp.col_ub.clone());
        ub_opt_d[0] = 2.0;
        let (mut lb_opt_u, ub_opt_u) = (lp.col_lb.clone(), lp.col_ub.clone());
        lb_opt_u[0] = 3.0;
        let (mut lb_cut, ub_cut) = (lp.col_lb.clone(), lp.col_ub.clone());
        lb_cut[4] = 2.0;
        let cfg_cut = LpConfig {
            dual_obj_cutoff: Some(root.obj_value + 1.0),
            ..base_cfg.clone()
        };
        let (mut lb_lim, mut ub_lim) = (lp.col_lb.clone(), lp.col_ub.clone());
        lb_lim[2] = 3.0;
        ub_lim[0] = 1.0;
        let cfg_lim = LpConfig {
            max_iters: 1,
            ..base_cfg.clone()
        };
        let (lb_inf, mut ub_inf) = (lp.col_lb.clone(), lp.col_ub.clone());
        ub_inf[0] = 1.0;
        ub_inf[1] = 1.0;

        let probes: [(&[f64], &[f64], &LpConfig, LpStatus); 4] = [
            (&lb_opt_d, &ub_opt_d, &base_cfg, LpStatus::Optimal),
            (&lb_opt_u, &ub_opt_u, &base_cfg, LpStatus::Optimal),
            (&lb_cut, &ub_cut, &cfg_cut, LpStatus::DualCutoff),
            (&lb_lim, &ub_lim, &cfg_lim, LpStatus::IterationLimit),
        ];
        for (plb, pub_, pcfg, status) in probes {
            assert_probe_matches_ref(
                &lp,
                &mut solver,
                snap_ref,
                &root.basis,
                (plb, pub_),
                pcfg,
                status,
            );
        }
        let tel_before_inf = solver.take_telemetry();
        assert_eq!(
            tel_before_inf.refactorizations, 0,
            "Optimal/DualCutoff/IterationLimit sibling probes must incur 0 LU refactorizations"
        );

        // Infeasible probe matches solve_with_bounds (0 basis-change refactors).
        assert_probe_matches_ref(
            &lp,
            &mut solver,
            snap_ref,
            &root.basis,
            (&lb_inf, &ub_inf),
            &base_cfg,
            LpStatus::Infeasible,
        );
        assert_eq!(solver.take_telemetry().refactor_basis_change, 0);

        // Follow-up Optimal sibling probe restores L+U cleanly with 0 LU refactorizations.
        assert_probe_matches_ref(
            &lp,
            &mut solver,
            snap_ref,
            &root.basis,
            (&lb_opt_d, &ub_opt_d),
            &base_cfg,
            LpStatus::Optimal,
        );
        assert_eq!(solver.take_telemetry().refactorizations, 0);
    }

    fn make_skewed_btran_lp() -> LpProblem {
        let vars = vec![
            Variable {
                name: "x0".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 100.0,
                obj: -12.0,
            },
            Variable {
                name: "x1".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 100.0,
                obj: -5.0,
            },
            Variable {
                name: "x2".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 100.0,
                obj: -3.0,
            },
        ];
        let rows = vec![
            ConstraintRow {
                name: "tight_huge".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.5e4,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![1e4, 2e2, 5.0],
            },
            ConstraintRow {
                name: "tight_tiny".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.5e-3,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![1e-4, 3e-4, 2e-4],
            },
            ConstraintRow {
                name: "slack_mixed".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 5e3,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![1e2, 1e-2, 1e3],
            },
            ConstraintRow {
                name: "loose_logical".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1e6,
                cols: vec![ColIdx(0), ColIdx(2)],
                vals: vec![1e3, 1e-3],
            },
        ];
        let mip = MipProblem::new(
            "skewed_btran".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        LpProblem::from_mip(&mip, None, None)
    }

    fn assert_btran_matches_unscaled_basis(
        lp: &LpProblem,
        solver: &mut DualSimplexSolver,
        basic_vars: &[usize],
    ) {
        let (n, m) = (lp.num_cols, lp.num_rows);
        let mut rho = SparseVec::default();
        for p in 0..m {
            assert!(
                solver.btran_unscaled_unit(p, &mut rho),
                "btran_unscaled_unit failed at p={p}"
            );
            let mut dense_rho = vec![0.0_f64; m];
            for (&r, &v) in rho.indices.iter().zip(rho.values.iter()) {
                dense_rho[r] = v;
            }
            let mut max_err = 0.0_f64;
            for (q, &v_q) in basic_vars.iter().enumerate() {
                let dot = if v_q < n {
                    let mut acc = 0.0_f64;
                    for pos in lp.col_starts[v_q]..lp.col_starts[v_q + 1] {
                        acc += lp.col_vals[pos] * dense_rho[lp.col_rows[pos]];
                    }
                    acc
                } else {
                    -dense_rho[v_q - n]
                };
                let target = if q == p { 1.0 } else { 0.0 };
                max_err = max_err.max((dot - target).abs());
            }
            assert!(
                max_err < 1e-11,
                "unscaled BTRAN residual too large at p={p} (v={}): {max_err:e}",
                basic_vars[p]
            );
        }
        assert!(!solver.btran_unscaled_unit(m, &mut rho));
    }

    #[test]
    fn btran_unscaled_unit_matches_unscaled_basis_transpose_on_skewed_lp() {
        let lp = make_skewed_btran_lp();
        let mut solver = DualSimplexSolver::new(&lp, true);

        let model = solver.shared_model();
        assert!(
            model.row_scale().iter().any(|&s| (s - 1.0).abs() > 1e-9),
            "expected non-unit Ruiz row_scale, got {:?}",
            model.row_scale()
        );
        assert!(
            model.col_scale().iter().any(|&s| (s - 1.0).abs() > 1e-9),
            "expected non-unit Ruiz col_scale, got {:?}",
            model.col_scale()
        );

        let sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &LpConfig::default());
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!(
            sol.basis.basic_vars.iter().any(|&v| v < lp.num_cols),
            "basis must include structural vars"
        );
        assert!(
            sol.basis.basic_vars.iter().any(|&v| v >= lp.num_cols),
            "basis must include logical vars"
        );

        assert_btran_matches_unscaled_basis(&lp, &mut solver, &sol.basis.basic_vars);

        // Also verify after warm-started FT updates (live etas in BasisFactor).
        let mut child_ub = lp.col_ub.clone();
        child_ub[0] = (sol.primal[0] * 0.5).max(0.1);
        let child_sol = solver.solve_with_bounds(
            &lp.col_lb,
            &child_ub,
            Some(&sol.basis),
            &LpConfig::default(),
        );
        assert_eq!(child_sol.status, LpStatus::Optimal);
        assert_btran_matches_unscaled_basis(&lp, &mut solver, &child_sol.basis.basic_vars);
    }

    #[test]
    fn dual_cutoff_certifies_without_redundant_certificate_refactors() {
        // Construct a 64-variable LP where tightening bounds from an optimal parent basis requires
        // > 16 dual pivots, so the iter % 16 DualCutoff check fires with active FT etas and
        // certifies via weak duality without redundant Certificate refactorizations.
        let n = 64usize;
        let mut vars = Vec::with_capacity(n);
        let mut rows = Vec::with_capacity(n + 1);
        for j in 0..n {
            vars.push(Variable {
                name: format!("x{j}"),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 1.0,
                obj: -(1.0 + 0.05 * ((j % 7) as f64)),
            });
            rows.push(ConstraintRow {
                name: format!("cap_{j}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 1.4,
                cols: vec![
                    ColIdx(j as u32),
                    ColIdx(((j + 1) % n) as u32),
                    ColIdx(((j + 3) % n) as u32),
                ],
                vals: vec![1.0, 0.7, 0.5],
            });
        }
        rows.push(ConstraintRow {
            name: "sum_cap".to_string(),
            sense: RowSense::Le,
            lhs: f64::NEG_INFINITY,
            rhs: 28.0,
            cols: (0..n).map(|j| ColIdx(j as u32)).collect(),
            vals: vec![1.0; n],
        });

        let mip = MipProblem::new(
            "cutoff_cert".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        let mut solver = DualSimplexSolver::new(&lp, true);
        let base_cfg = LpConfig::default();
        let root = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &base_cfg);
        assert_eq!(root.status, LpStatus::Optimal);

        // Tighten upper bounds on many currently basic positive variables so resolving primal
        // infeasibility takes > 16 dual pivots and crosses `cut` mid-solve with active FT etas.
        let mut child_ub = lp.col_ub.clone();
        for (j, &val) in root.primal.iter().enumerate() {
            if val > 0.25 && j < n - 6 {
                child_ub[j] = 0.0;
            }
        }
        let cut = root.obj_value + 1.0;
        let cut_cfg = LpConfig {
            dual_obj_cutoff: Some(cut),
            ..base_cfg
        };
        let sol = solver.solve_with_bounds(&lp.col_lb, &child_ub, Some(&root.basis), &cut_cfg);
        assert_eq!(sol.status, LpStatus::DualCutoff);
        assert!(
            sol.iters >= 16,
            "expected >= 16 pivots before DualCutoff so FT etas are active, got {}",
            sol.iters
        );
        assert!(
            sol.safe_dual_bound.is_some(),
            "DualCutoff must return a certified safe_dual_bound"
        );
        let safe_db = sol
            .safe_dual_bound
            .map_or(f64::NEG_INFINITY, ExactLpDual::value);
        assert!(
            safe_db > cut,
            "safe_dual_bound {safe_db} must strictly exceed cutoff {cut}"
        );
        assert!(
            sol.telemetry.refactor_certificate <= 1,
            "expected <= 1 Certificate refactor, got {}",
            sol.telemetry.refactor_certificate
        );
    }
}
