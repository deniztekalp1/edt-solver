//! Inactive-cut purging, adaptive cut budgeting, continuation guards, and round rollback helpers.

use crate::cuts::CutConfig;
use crate::cuts::RootCutCache;
use crate::cuts::pool::eval_min_obj;
use crate::cuts::pool::{RootCutPrecomp, select_fair_orthogonal_indices};
use crate::cuts::root_loop::separate_cut_pool_dispatch;
use crate::cuts::root_loop::{CutLoopProfileCtx, RoundCutLimits, RoundTarget};
use crate::cuts::store::{CutId, GlobalCut};
use crate::cuts::{Cut, CutEnv, CutScope};
use crate::index::ColIdx;
use crate::lp::{Basis, LpProblem, ReusableLp, VarStatus, csr_to_csc};
use crate::profiler::{ProfileComponent, ProfileMark};
use crate::stats::{RootCutStopReason, SubsystemTelemetry};
use crate::toggles::Component;

pub(super) const TINY_ROW_CLIQUE_THRESHOLD: usize = 100;
pub(super) const MAX_STALL_ROUNDS_ZERO_OBJ: usize = 2;
pub(super) const MAX_STALL_ROUNDS_BASE: usize = 5;
pub(super) const MAX_STALL_ROUNDS_DEGEN: usize = 8;
pub(super) const PRIMAL_MOVE_TOL: f64 = 1e-4;
pub(super) const MAX_STALL_LP_ITERS: u64 = 12_000;
pub(super) const MAX_STALL_WORK_FRAC: f64 = 0.65;
pub(super) const MAX_DEGEN_STALL_ROWS: usize = 4_000;
pub(super) const MIN_DEGEN_MEAN_EFFICACY: f64 = 5e-3;
pub(super) const MAX_STALL_CUTS_APPLIED: usize = 320;
pub(super) const PRODUCTIVE_REL_GAIN: f64 = 5e-4;
pub(super) const PRODUCTIVE_ABS_GAIN: f64 = 1e-4;
pub(super) const MAX_EXTENDED_EXTRA_ROUNDS: usize = 10;
pub(super) const MAX_EXTENDED_ROUNDS_CAP: usize = 200;
pub(super) const DEFAULT_TAILOFF_WINDOW: usize = 8;
pub(super) const DEFAULT_TAILOFF_MIN_FRAC: f64 = 0.01;
pub(super) const DEFAULT_RESTART_BUDGET_FRAC: f64 = 0.25;

pub(super) struct AppliedRound {
    pub(super) added: usize,
    pub(super) first_new_row: usize,
    pub(super) mean_efficacy: f64,
    pub(super) row_efficacies: Vec<f64>,
    pub(super) families: Vec<(&'static str, usize)>,
    pub(super) row_families: Vec<&'static str>,
}

pub(super) fn record_accepted_families_dual_weighted(
    telemetry: &mut SubsystemTelemetry,
    applied: &AppliedRound,
    row_duals: &[f64],
    gain: f64,
) {
    for &(fam, cnt) in &applied.families {
        for _ in 0..cnt {
            telemetry.record_cut_applied(fam);
        }
    }
    if gain <= 0.0 || applied.added == 0 {
        return;
    }
    let mut fam_weights: Vec<(&'static str, f64)> = Vec::new();
    let mut total_w = 0.0_f64;
    for (k, &fam) in applied.row_families.iter().enumerate() {
        let r = applied.first_new_row + k;
        let dual_abs = row_duals.get(r).copied().unwrap_or(0.0).abs();
        let eff = applied
            .row_efficacies
            .get(k)
            .copied()
            .unwrap_or(1.0)
            .max(1e-6);
        let w = dual_abs * eff;
        total_w += w;
        if let Some((_, fw)) = fam_weights.iter_mut().find(|(f, _)| *f == fam) {
            *fw += w;
        } else {
            fam_weights.push((fam, w));
        }
    }
    if total_w > 1e-12 {
        for (fam, w) in fam_weights {
            if w > 0.0 {
                telemetry.record_cut_bound_gain(fam, gain * (w / total_w));
            }
        }
    } else {
        let denom = applied.added as f64;
        for &(fam, cnt) in &applied.families {
            telemetry.record_cut_bound_gain(fam, gain * (cnt as f64) / denom);
        }
    }
}

pub(super) struct RoundCapacity {
    pub(super) has_capacity: bool,
    pub(super) rows_dropped: usize,
}

#[derive(Default)]
pub(super) struct PurgeOutcome {
    pub(super) dropped: usize,
    pub(super) duals_compacted: bool,
}

pub(super) fn publish_reusable_lp(
    lp: &LpProblem,
    solved: Option<ReusableLp>,
    out: Option<&mut Option<ReusableLp>>,
) {
    if let (Some(slot), Some(reusable)) = (out, solved)
        && reusable.solution.row_duals.len() == lp.num_rows
        && reusable.solution.basis.basic_vars.len() == lp.num_rows
        && reusable.solution.basis.var_status.len() == lp.num_cols + lp.num_rows
    {
        let valid_solver = reusable
            .solver
            .filter(|s| s.shared_model().num_rows() == lp.num_rows);
        *slot = Some(ReusableLp {
            solver: valid_solver,
            solution: reusable.solution,
        });
    }
}

/// Outcome of a single completed `Optimal` cutting-plane round.
#[derive(Debug, Clone, Copy)]
pub(super) struct RoundOutcome {
    pub(super) new_obj: f64,
    pub(super) primal_move: f64,
    pub(super) round_iters: u64,
    pub(super) added: usize,
    pub(super) mean_efficacy: f64,
}

/// Loop continuation decision after an `Optimal` cutting-plane round.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RoundDecision {
    Stop(RootCutStopReason),
    Continue,
    ContinueProductive,
}

/// Computes `(effective_max_active, effective_max_per_round)` scaled to `orig_num_rows`.
pub(super) fn effective_cut_limits(cut_cfg: &CutConfig, orig_num_rows: usize) -> (usize, usize) {
    let max_active = cut_cfg
        .max_active_cuts
        .min(orig_num_rows.saturating_mul(10).max(80));
    let max_per_round = cut_cfg.max_cuts_per_round.min(orig_num_rows.max(24));
    (max_active, max_per_round)
}

pub(super) fn compute_loop_cut_limits(
    cut_cfg: &CutConfig,
    orig_num_rows: usize,
    obj_norm: f64,
    init_obj: f64,
) -> (usize, usize, usize) {
    let (eff_max_active, raw_max_per_round) = effective_cut_limits(cut_cfg, orig_num_rows);
    let mut eff_max_per_round = if obj_norm <= 1e-12 || init_obj.abs() <= 1e-6 {
        raw_max_per_round.min(60)
    } else {
        raw_max_per_round
    };
    if orig_num_rows >= 8_000 {
        eff_max_per_round = eff_max_per_round.min(60);
    } else if orig_num_rows >= 3_000 {
        eff_max_per_round = eff_max_per_round.min(100);
    }
    let max_stall_cuts = eff_max_per_round
        .saturating_mul(6)
        .max(MAX_STALL_CUTS_APPLIED);
    (eff_max_active, eff_max_per_round, max_stall_cuts)
}

/// Returns `true` when tiny-row models (`orig_num_rows <= 100`) have hit their clique-cut cap.
pub(super) const fn clique_cap_reached(orig_num_rows: usize, active_cuts: usize) -> bool {
    orig_num_rows <= TINY_ROW_CLIQUE_THRESHOLD && active_cuts >= orig_num_rows.saturating_mul(2)
}

/// Maximum total cut rounds allowed when productive extension triggers.
pub(super) fn extended_max_rounds(base_max_rounds: usize) -> usize {
    if base_max_rounds == 0 {
        return 0;
    }
    base_max_rounds
        .saturating_add(MAX_EXTENDED_EXTRA_ROUNDS)
        .min(MAX_EXTENDED_ROUNDS_CAP)
        .max(base_max_rounds)
}

pub(super) fn max_primal_diff(old_primal: &[f64], new_primal: &[f64]) -> f64 {
    old_primal
        .iter()
        .zip(new_primal.iter())
        .map(|(&a, &b)| (b - a).abs())
        .fold(0.0_f64, f64::max)
}

pub(super) fn fractionality_stats(primal: &[f64], is_int: &[bool]) -> (usize, f64) {
    let mut frac_count = 0usize;
    let mut total_frac = 0.0_f64;
    for (&x, &is_i) in primal.iter().zip(is_int.iter()) {
        if !is_i {
            continue;
        }
        let dist = (x - x.round()).abs();
        if dist > 1e-6 {
            frac_count += 1;
            total_frac += dist;
        }
    }
    (frac_count, total_frac)
}

struct CutStallState {
    best_frac_count: usize,
    best_total_frac: f64,
    stall_rounds: usize,
    frac_stall_rounds: usize,
    stall_lp_iters: u64,
    stall_cuts_applied: usize,
    max_stall_cuts: usize,
}

impl CutStallState {
    const fn reset(&mut self, frac_count: usize, total_frac: f64) {
        self.stall_rounds = 0;
        self.frac_stall_rounds = 0;
        self.stall_lp_iters = 0;
        self.stall_cuts_applied = 0;
        self.best_frac_count = frac_count;
        self.best_total_frac = total_frac;
    }
}

struct CutTailoffState {
    obj_hist: Vec<f64>,
    window: usize,
    min_frac: f64,
}

/// Mutable state across root cutting-plane rounds.
pub(super) struct CutLoopState {
    pub(super) orig_num_rows: usize,
    pub(super) cur_primal: Vec<f64>,
    pub(super) prev_obj: f64,
    pub(super) best_obj: f64,
    pub(super) total_applied: usize,
    pub(super) cut_families: Vec<&'static str>,
    pub(super) init_obj: f64,
    pub(super) last_solved: Option<ReusableLp>,
    stall: CutStallState,
    tailoff: CutTailoffState,
}

impl CutLoopState {
    #[cfg(test)]
    pub(super) fn new(
        lp: &LpProblem,
        initial_primal: &[f64],
        is_int: &[bool],
        orig_num_rows: usize,
        prior_best_obj: f64,
    ) -> Self {
        Self::with_tailoff(
            lp,
            initial_primal,
            is_int,
            orig_num_rows,
            prior_best_obj,
            (
                DEFAULT_TAILOFF_WINDOW,
                DEFAULT_TAILOFF_MIN_FRAC,
                MAX_STALL_CUTS_APPLIED,
            ),
        )
    }

    pub(super) fn with_tailoff(
        lp: &LpProblem,
        initial_primal: &[f64],
        is_int: &[bool],
        orig_num_rows: usize,
        prior_best_obj: f64,
        tailoff: (usize, f64, usize),
    ) -> Self {
        let (window, min_frac, max_stall_cuts) = tailoff;
        let (best_frac_count, best_total_frac) = fractionality_stats(initial_primal, is_int);
        let init_obj = eval_min_obj(lp, initial_primal);
        let best_obj = if init_obj.is_finite() {
            init_obj.max(prior_best_obj)
        } else {
            prior_best_obj
        };
        Self {
            orig_num_rows,
            cur_primal: initial_primal.to_vec(),
            prev_obj: init_obj,
            best_obj,
            total_applied: 0,
            cut_families: vec!["prior"; lp.num_rows.saturating_sub(orig_num_rows)],
            init_obj,
            last_solved: None,
            stall: CutStallState {
                best_frac_count,
                best_total_frac,
                stall_rounds: 0,
                frac_stall_rounds: 0,
                stall_lp_iters: 0,
                stall_cuts_applied: 0,
                max_stall_cuts,
            },
            tailoff: CutTailoffState {
                obj_hist: Vec::new(),
                window,
                min_frac,
            },
        }
    }

    pub(super) fn should_continue_after_optimal(
        &mut self,
        outcome: RoundOutcome,
        is_int: &[bool],
        work_frac: f64,
    ) -> RoundDecision {
        let prev_obj = self.prev_obj;
        let gain = outcome.new_obj - prev_obj;
        let rel_gain = gain / (1.0 + prev_obj.abs());
        self.prev_obj = outcome.new_obj;

        let (frac_count, total_frac) = fractionality_stats(&self.cur_primal, is_int);
        if frac_count == 0 {
            return RoundDecision::Stop(RootCutStopReason::Integral);
        }

        self.tailoff.obj_hist.push(outcome.new_obj);
        let total = outcome.new_obj - self.init_obj;
        let scale = 1e-9 * (1.0 + outcome.new_obj.abs());
        if self.tailoff.window > 0
            && total > scale
            && self.tailoff.obj_hist.len() > self.tailoff.window
        {
            let prev_w =
                self.tailoff.obj_hist[self.tailoff.obj_hist.len() - 1 - self.tailoff.window];
            if outcome.new_obj - prev_w <= self.tailoff.min_frac * total {
                return RoundDecision::Stop(RootCutStopReason::Tailoff);
            }
            return RoundDecision::ContinueProductive;
        }

        if rel_gain >= 1e-5 || gain >= 1e-5 {
            self.stall.reset(frac_count, total_frac);
            return if rel_gain >= PRODUCTIVE_REL_GAIN && gain >= PRODUCTIVE_ABS_GAIN {
                RoundDecision::ContinueProductive
            } else {
                RoundDecision::Continue
            };
        }

        let frac_count_decreased = frac_count < self.stall.best_frac_count;
        let frac_improved = frac_count_decreased
            || (self.stall.best_total_frac - total_frac)
                > 1e-3 * (1.0 + self.stall.best_total_frac);
        if frac_count_decreased {
            self.stall.best_frac_count = frac_count;
        }
        if total_frac < self.stall.best_total_frac {
            self.stall.best_total_frac = total_frac;
        }
        let vertex_moved = outcome.primal_move > PRIMAL_MOVE_TOL;

        self.stall.stall_rounds += 1;
        self.stall.stall_lp_iters = self
            .stall
            .stall_lp_iters
            .saturating_add(outcome.round_iters);
        self.stall.stall_cuts_applied = self.stall.stall_cuts_applied.saturating_add(outcome.added);
        if frac_improved || vertex_moved {
            self.stall.frac_stall_rounds = 0;
        } else {
            self.stall.frac_stall_rounds += 1;
        }

        let stall_base = if prev_obj.abs() <= 1e-6 {
            MAX_STALL_ROUNDS_ZERO_OBJ
        } else {
            MAX_STALL_ROUNDS_BASE
        };
        if self.stall.stall_rounds >= MAX_STALL_ROUNDS_DEGEN {
            return RoundDecision::Stop(RootCutStopReason::StallRounds);
        }
        if self.stall.frac_stall_rounds >= stall_base {
            return RoundDecision::Stop(RootCutStopReason::StallFracRounds);
        }
        if work_frac > MAX_STALL_WORK_FRAC {
            return RoundDecision::Stop(RootCutStopReason::StallWorkFrac);
        }
        if self.stall.stall_rounds >= stall_base {
            let degen_allowed = self.orig_num_rows <= MAX_DEGEN_STALL_ROWS
                && (frac_count_decreased
                    || (prev_obj.abs() > 1e-6
                        && outcome.mean_efficacy >= MIN_DEGEN_MEAN_EFFICACY
                        && self.stall.stall_cuts_applied <= self.stall.max_stall_cuts));
            if !degen_allowed {
                return RoundDecision::Stop(RootCutStopReason::StallDegenDisallowed);
            }
            if self.stall.stall_lp_iters > MAX_STALL_LP_ITERS {
                return RoundDecision::Stop(RootCutStopReason::StallLpIters);
            }
        }
        RoundDecision::Continue
    }
}

#[derive(Clone, Copy)]
pub(super) struct PurgeParams {
    pub(super) orig_num_rows: usize,
    pub(super) min_lp_age: u16,
    pub(super) protect_degenerate: bool,
    pub(super) retain_in_pool: bool,
}

pub(super) fn prepare_round_capacity(
    lp: &mut LpProblem,
    basis: &mut Basis,
    cache: &mut RootCutCache,
    orig_num_rows: usize,
    retain_in_pool: bool,
    limits: (usize, usize),
) -> RoundCapacity {
    let (eff_max_active, eff_max_per_round) = limits;
    let rows_dropped = if lp.num_rows + eff_max_per_round > orig_num_rows + eff_max_active {
        purge_pool_cuts_with_duals(
            lp,
            basis,
            cache,
            PurgeParams {
                orig_num_rows,
                min_lp_age: 0,
                protect_degenerate: false,
                retain_in_pool,
            },
            None,
        )
        .dropped
    } else if lp.num_rows > orig_num_rows + (eff_max_active / 2).min(200) {
        purge_pool_cuts_with_duals(
            lp,
            basis,
            cache,
            PurgeParams {
                orig_num_rows,
                min_lp_age: 1,
                protect_degenerate: retain_in_pool,
                retain_in_pool,
            },
            None,
        )
        .dropped
    } else {
        0
    };
    RoundCapacity {
        has_capacity: lp.num_rows < orig_num_rows + eff_max_active,
        rows_dropped,
    }
}

pub(super) fn purge_pool_cuts_with_duals(
    lp: &mut LpProblem,
    basis: &mut Basis,
    cache: &mut RootCutCache,
    params: PurgeParams,
    opt_row_duals: Option<&mut Vec<f64>>,
) -> PurgeOutcome {
    let n = lp.num_cols;
    let m = lp.num_rows;
    let orig_num_rows = params.orig_num_rows;
    if m <= orig_num_rows || basis.basic_vars.len() != m || basis.var_status.len() != n + m {
        return PurgeOutcome::default();
    }

    let mut keep_row = vec![true; m];
    let mut dropped = 0usize;
    for r in orig_num_rows..m {
        if !basis.var_status[n + r].is_basic() {
            continue;
        }
        let retire = cache
            .active
            .row_cuts
            .get(r - orig_num_rows)
            .is_none_or(|&id| {
                cache
                    .pool
                    .should_retire_row(id, params.min_lp_age, params.protect_degenerate)
            });
        if retire {
            keep_row[r] = false;
            dropped += 1;
        }
    }
    if dropped == 0 {
        return PurgeOutcome::default();
    }

    let duals_compacted = if let Some(duals) = opt_row_duals {
        if duals.len() == m && (orig_num_rows..m).all(|r| keep_row[r] || duals[r] == 0.0) {
            let mut compacted = Vec::with_capacity(m - dropped);
            for (r, &keep) in keep_row.iter().enumerate() {
                if keep {
                    compacted.push(duals[r]);
                }
            }
            *duals = compacted;
            true
        } else {
            false
        }
    } else {
        false
    };

    compact_lp_and_basis(lp, basis, &keep_row);
    let dropped_ids = cache.active.compact_rows(&keep_row);
    for id in dropped_ids {
        cache.pool.retire_from_lp(id, params.retain_in_pool);
    }
    cache.pool.sync_lp_rows(&cache.active);
    PurgeOutcome {
        dropped,
        duals_compacted,
    }
}

/// Reverts the trailing cut rows appended during an interrupted cut round (`IterationLimit`,
/// `TimeLimit`, etc.), restoring `lp` and `basis` to the last certified optimal state.
pub(super) fn revert_appended_rows(
    lp: &mut LpProblem,
    basis: &mut Basis,
    prev_num_rows: usize,
    prev_trivially_infeasible: bool,
) {
    if lp.num_rows <= prev_num_rows {
        return;
    }
    let n = lp.num_cols;
    lp.row_lhs.truncate(prev_num_rows);
    lp.row_rhs.truncate(prev_num_rows);
    lp.orig_row_map.truncate(prev_num_rows);
    lp.row_starts.truncate(prev_num_rows + 1);
    let prev_nnz = lp.row_starts[prev_num_rows];
    lp.row_cols.truncate(prev_nnz);
    lp.row_vals.truncate(prev_nnz);
    lp.num_rows = prev_num_rows;
    lp.trivially_infeasible = prev_trivially_infeasible;

    let (col_starts, col_rows, col_vals) =
        csr_to_csc(lp.num_rows, n, &lp.row_starts, &lp.row_cols, &lp.row_vals);
    lp.col_starts = col_starts;
    lp.col_rows = col_rows;
    lp.col_vals = col_vals;

    basis.basic_vars.truncate(prev_num_rows);
    basis.var_status.truncate(n + prev_num_rows);
    if let Some(ref mut dse) = basis.dse_weights {
        dse.truncate(prev_num_rows);
    }
}

fn compact_lp_and_basis(lp: &mut LpProblem, basis: &mut Basis, keep_row: &[bool]) {
    let n = lp.num_cols;
    let m = lp.num_rows;
    let mut old_to_new: Vec<Option<usize>> = vec![None; m];
    let mut new_m = 0usize;
    for r in 0..m {
        if keep_row[r] {
            old_to_new[r] = Some(new_m);
            new_m += 1;
        }
    }

    lp.retain_rows(keep_row);

    assert!(
        new_m <= VarStatus::MAX_BASIS_ROWS,
        "basis row count {new_m} exceeds VarStatus::MAX_BASIS_ROWS ({})",
        VarStatus::MAX_BASIS_ROWS
    );
    let mut new_basic_vars = Vec::with_capacity(new_m);
    let mut new_var_status = vec![VarStatus::AT_LOWER; n + new_m];
    new_var_status[..n].copy_from_slice(&basis.var_status[..n]);
    for r in 0..m {
        if let Some(nr) = old_to_new[r] {
            new_var_status[n + nr] = basis.var_status[n + r];
        }
    }

    let mut new_dse = Vec::with_capacity(new_m);
    let old_dse = basis.dse_weights.as_deref();
    for (pos, &v) in basis.basic_vars.iter().enumerate() {
        let remapped = if v < n {
            Some(v)
        } else {
            old_to_new[v - n].map(|nr| n + nr)
        };
        if let Some(new_v) = remapped {
            let new_pos = new_basic_vars.len();
            new_basic_vars.push(new_v);
            new_var_status[new_v] = VarStatus::basic(new_pos);
            new_dse.push(old_dse.and_then(|d| d.get(pos).copied()).unwrap_or(1.0));
        }
    }

    basis.basic_vars = new_basic_vars;
    basis.var_status = new_var_status;
    basis.dse_weights = Some(new_dse);
}

pub(super) fn purge_prior_lp_cuts(
    lp: &mut LpProblem,
    basis: &mut Basis,
    cache: &mut RootCutCache,
    orig_num_rows: usize,
    pool_enabled: bool,
) {
    if lp.num_rows <= orig_num_rows {
        return;
    }
    purge_pool_cuts_with_duals(
        lp,
        basis,
        cache,
        PurgeParams {
            orig_num_rows,
            min_lp_age: 0,
            protect_degenerate: false,
            retain_in_pool: pool_enabled,
        },
        None,
    );
}

pub(crate) fn compute_cut_score(cut: &Cut, obj: &[f64], obj_norm: f64, max_cut_nnz: usize) -> f64 {
    let nnz = cut.cols.len() as f64;
    let denom_nnz = max_cut_nnz.max(1) as f64;
    let density = (nnz / denom_nnz).clamp(0.0, 1.0);
    let sparsity_mult = 1.0 - 0.15 * density;

    let obj_parallel = if obj_norm > 1e-12 && cut.norm > 1e-12 {
        let mut dot = 0.0_f64;
        for (&c, &v) in cut.cols.iter().zip(cut.vals.iter()) {
            dot += obj[c] * v;
        }
        (dot.abs() / (obj_norm * cut.norm)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let obj_mult = 1.0 + 0.25 * obj_parallel;

    cut.efficacy * sparsity_mult * obj_mult
}

pub(super) fn active_cut_scope(use_cutoff_scope: bool, cur_inc_min_obj: Option<f64>) -> CutScope {
    if use_cutoff_scope && let Some(cutoff_min_obj) = cur_inc_min_obj {
        CutScope::CutoffDependent { cutoff_min_obj }
    } else {
        CutScope::Global
    }
}

pub(super) fn prepare_root_cut_precomp(
    env: &CutEnv<'_>,
    target: &mut RoundTarget<'_>,
    orig_num_rows: usize,
    pool_enabled: bool,
    pctx: &mut CutLoopProfileCtx<'_, '_, '_>,
) -> Option<RootCutPrecomp> {
    let scope = active_cut_scope(
        pctx.scope.use_cutoff_scope,
        pctx.scope
            .cur_primal_bound
            .map(crate::types::PrimalBound::min_obj),
    );
    target
        .cache
        .ensure_generation(pctx.scope.model_generation, orig_num_rows);
    sync_existing_lp_cuts(target.lp, target.cache, orig_num_rows, scope, pool_enabled);
    purge_prior_lp_cuts(
        target.lp,
        target.basis,
        target.cache,
        orig_num_rows,
        pool_enabled,
    );
    let pre_mark = ProfileMark::start();
    let pre_opt = target.cache.take_or_build_precomp(
        pctx.scope.model_generation,
        env.reduced,
        target.lp,
        orig_num_rows,
        &env.cut_cfg.toggles,
    );
    pctx.profiler.record(ProfileComponent::CutPrecomp, pre_mark);
    if pre_opt.is_none() {
        pctx.telemetry.cut_pool = target.cache.pool.stats();
    }
    pre_opt
}

pub(super) fn sync_existing_lp_cuts(
    lp: &LpProblem,
    cache: &mut RootCutCache,
    orig_num_rows: usize,
    scope: CutScope,
    pool_enabled: bool,
) {
    let cur_cuts = lp.num_rows.saturating_sub(orig_num_rows);
    if cache.active.orig_num_rows == orig_num_rows && cache.active.row_cuts.len() == cur_cuts {
        return;
    }
    cache.active.orig_num_rows = orig_num_rows;
    if cache.active.row_cuts.len() > cur_cuts {
        for id in cache.active.truncate_to_lp_rows(lp.num_rows) {
            cache.pool.retire_from_lp(id, false);
        }
    }
    for r in (orig_num_rows + cache.active.row_cuts.len())..lp.num_rows {
        if let Some(id) = cache
            .pool
            .insert_lp_row(lp, r, "prior", scope, pool_enabled)
        {
            cache.active.push(id);
        }
    }
}

fn verify_cut_paranoia(env: &CutEnv<'_>, cut: &Cut, label: &str) {
    if let Some(dbg) = env.debug_sol {
        let orig_cols: Vec<ColIdx> = cut
            .cols
            .iter()
            .map(|&c| ColIdx(env.map.reduced_to_orig[c] as u32))
            .collect();
        dbg.check_le_cut(&orig_cols, &cut.vals, cut.rhs, label);
    }
}

pub(super) fn verify_cuts_paranoia(env: &CutEnv<'_>, cuts: &[Cut], label: &str) {
    if env.debug_sol.is_some() {
        for cut in cuts {
            verify_cut_paranoia(env, cut, label);
        }
    }
}

fn verify_selected_cuts_paranoia(env: &CutEnv<'_>, selected: &[(Option<CutId>, Cut)], label: &str) {
    if env.debug_sol.is_some() {
        for (_, cut) in selected {
            verify_cut_paranoia(env, cut, label);
        }
    }
}

enum SelectedCutSource {
    Pooled(CutId),
    Fresh(Cut),
}

fn apply_selected_cuts(
    env: &CutEnv<'_>,
    target: &mut RoundTarget<'_>,
    selected: Vec<(Option<CutId>, Cut)>,
    scope: CutScope,
    pool_enabled: bool,
) -> AppliedRound {
    let first_new_row = target.lp.num_rows;
    let empty = AppliedRound {
        added: 0,
        first_new_row,
        mean_efficacy: 0.0,
        row_efficacies: Vec::new(),
        families: Vec::new(),
        row_families: Vec::new(),
    };
    verify_selected_cuts_paranoia(env, &selected, "root_cut_plane");

    let prev_infeas = target.lp.trivially_infeasible;
    let mut row_families = Vec::with_capacity(selected.len());
    let mut row_efficacies = Vec::with_capacity(selected.len());
    let mut batch = Vec::with_capacity(selected.len());
    let mut kept_sources: Vec<SelectedCutSource> = Vec::with_capacity(selected.len());
    for (pool_id_opt, cut) in selected {
        if !cut.vals.iter().any(|v| v.abs() > 1e-15) {
            continue;
        }
        row_families.push(cut.family);
        row_efficacies.push(cut.efficacy);
        let source = match pool_id_opt {
            Some(id) => SelectedCutSource::Pooled(id),
            None => SelectedCutSource::Fresh(cut.clone()),
        };
        kept_sources.push(source);
        batch.push((cut.cols, cut.vals, f64::NEG_INFINITY, cut.rhs));
    }
    let added = target.lp.add_rows_batch(&batch);
    if added == 0 {
        target.cache.pool.clear_selected_pins();
        if !prev_infeas && target.lp.trivially_infeasible {
            let fam = row_families.first().copied().unwrap_or("root_cut");
            return AppliedRound {
                added: 1,
                first_new_row,
                mean_efficacy: 1.0,
                row_efficacies: vec![1.0],
                families: vec![(fam, 1)],
                row_families: Vec::new(),
            };
        }
        return empty;
    }

    let mut assigned_ids: Vec<Option<CutId>> = vec![None; added];
    let mut fresh_pending: Vec<(usize, Cut)> = Vec::new();
    for (k, source) in kept_sources.into_iter().take(added).enumerate() {
        let lp_row = first_new_row + k;
        match source {
            SelectedCutSource::Pooled(existing_id) => {
                if target.cache.pool.mark_in_lp(existing_id, lp_row, true) {
                    assigned_ids[k] = Some(existing_id);
                }
            }
            SelectedCutSource::Fresh(cut) => {
                fresh_pending.push((k, cut));
            }
        }
    }
    target.cache.pool.clear_selected_pins();
    for (k, cut) in fresh_pending {
        let Some(gcut) = GlobalCut::try_certify(cut, scope) else {
            continue;
        };
        let id = target
            .cache
            .pool
            .insert_in_lp(gcut, first_new_row + k, pool_enabled);
        assigned_ids[k] = Some(id);
    }
    for id in assigned_ids.into_iter().flatten() {
        target.cache.active.push(id);
    }
    row_families.truncate(added);
    row_efficacies.truncate(added);
    let mean_efficacy = row_efficacies.iter().sum::<f64>() / (added as f64);
    let mut fam_counts: Vec<(&'static str, usize)> = Vec::new();
    for &fam in &row_families {
        if let Some((_, cnt)) = fam_counts.iter_mut().find(|(f, _)| *f == fam) {
            *cnt += 1;
        } else {
            fam_counts.push((fam, 1));
        }
    }
    target.basis.extend_for_new_rows(target.lp.num_cols, added);
    AppliedRound {
        added,
        first_new_row,
        mean_efficacy,
        row_efficacies,
        families: fam_counts,
        row_families,
    }
}

pub(super) fn separate_and_apply_round(
    env: &CutEnv<'_>,
    pre: &mut RootCutPrecomp,
    target: &mut RoundTarget<'_>,
    cur_primal: &[f64],
    limits: RoundCutLimits,
    work_frac: f64,
    pctx: &mut CutLoopProfileCtx<'_, '_, '_>,
) -> AppliedRound {
    let empty = AppliedRound {
        added: 0,
        first_new_row: target.lp.num_rows,
        mean_efficacy: 0.0,
        row_efficacies: Vec::new(),
        families: Vec::new(),
        row_families: Vec::new(),
    };
    let pool_enabled = env.cut_cfg.toggles.is_enabled(Component::CutPool);
    let scope = active_cut_scope(
        pctx.scope.use_cutoff_scope,
        pctx.scope
            .cur_primal_bound
            .map(crate::types::PrimalBound::min_obj),
    );

    let mut candidates = separate_cut_pool_dispatch(
        env,
        pre,
        target.lp,
        target.basis,
        cur_primal,
        work_frac,
        pctx.telemetry,
    );
    let mut cand_pool_id: Vec<Option<CutId>> = vec![None; candidates.len()];
    if pool_enabled {
        let pooled = target.cache.pool.separate(
            cur_primal,
            pctx.scope
                .cur_primal_bound
                .map(crate::types::PrimalBound::min_obj),
            limits.max_per_round * 2,
        );
        for (id, cut) in pooled {
            candidates.push(cut);
            cand_pool_id.push(Some(id));
        }
    }
    if candidates.is_empty() {
        return empty;
    }

    let scores: Vec<f64> = candidates
        .iter()
        .map(|cut| compute_cut_score(cut, &target.lp.obj, pre.obj_norm, pre.max_cut_nnz))
        .collect();
    let remaining_slots =
        (pre.orig_num_rows + limits.max_active).saturating_sub(target.lp.num_rows);
    let budget = limits.max_per_round.min(remaining_slots);
    if budget == 0 {
        target.cache.pool.clear_selected_pins();
        return empty;
    }

    let (selected_idx, selected_mask) =
        select_fair_orthogonal_indices(&candidates, &scores, budget, &mut pre.cos_work);
    crate::work::add((candidates.len() * 8 + selected_idx.len() * 16) as u64);
    let applied = if selected_idx.is_empty() {
        target.cache.pool.clear_selected_pins();
        empty
    } else {
        let selected: Vec<(Option<CutId>, Cut)> = selected_idx
            .iter()
            .map(|&i| (cand_pool_id[i], candidates[i].clone()))
            .collect();
        let res = apply_selected_cuts(env, target, selected, scope, pool_enabled);
        target.cache.pool.clear_selected_pins();
        res
    };
    if pool_enabled {
        for (i, cut) in candidates.iter().enumerate() {
            if !selected_mask[i]
                && cand_pool_id[i].is_none()
                && let Some(gcut) = GlobalCut::try_certify(cut.clone(), scope)
            {
                let _ = target.cache.pool.insert(gcut);
            }
        }
    }
    applied
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::cuts::{CutConfig, CutLocation, CutPolicy};
    use crate::lp::{Basis, LpProblem};
    use crate::presolve::PresolveMap;
    use crate::problem::{MipProblem, ObjSense, VarType, Variable};

    #[test]
    fn apply_selected_cuts_preserves_pooled_id_after_fresh_under_tight_cap() {
        let prob = MipProblem::new(
            "tight_batch".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".into(),
                    obj: -1.0,
                    lb: 0.0,
                    ub: 2.0,
                    var_type: VarType::Integer,
                },
                Variable {
                    name: "x1".into(),
                    obj: -1.0,
                    lb: 0.0,
                    ub: 2.0,
                    var_type: VarType::Integer,
                },
            ],
            vec![],
        );
        let map = PresolveMap {
            orig_num_vars: 2,
            reduced_to_orig: vec![0, 1],
            fixed_values: vec![],
            postsolve_ops: vec![],
        };
        let cut_cfg = CutConfig::default();
        let env = CutEnv {
            reduced: &prob,
            map: &map,
            debug_sol: None,
            cut_cfg: &cut_cfg,
        };
        let mut lp = LpProblem::from_mip(&prob, None, None);
        let mut basis =
            Basis::all_logical(lp.num_cols, lp.num_rows, &lp.col_lb, &lp.col_ub, &lp.obj);
        let mut policy = CutPolicy::default();
        policy.limits.max_cuts = 1;
        let mut cache = RootCutCache::new(0, policy);
        let pooled_cut = Cut {
            cols: vec![0],
            vals: vec![1.0],
            rhs: 1.0,
            efficacy: 1.0,
            norm: 1.0,
            family: "cmir",
        };
        let pooled_id = cache.pool.insert(GlobalCut::global(pooled_cut));
        let sep = cache.pool.separate(&[2.0, 2.0], None, 1);
        assert_eq!(sep.len(), 1);
        assert_eq!(sep[0].0, pooled_id);

        let fresh_cut = Cut {
            cols: vec![1],
            vals: vec![1.0],
            rhs: 1.0,
            efficacy: 1.0,
            norm: 1.0,
            family: "gmi",
        };
        let mut target = RoundTarget {
            lp: &mut lp,
            basis: &mut basis,
            cache: &mut cache,
        };
        let applied = apply_selected_cuts(
            &env,
            &mut target,
            vec![(None, fresh_cut), (Some(pooled_id), sep[0].1.clone())],
            CutScope::Global,
            true,
        );
        assert_eq!(applied.added, 2);
        assert_eq!(target.cache.active.row_cuts.len(), 2);
        assert_eq!(target.cache.active.row_cuts[1], pooled_id);
        let fresh_id = target.cache.active.row_cuts[0];
        assert!(matches!(
            target.cache.pool.get(fresh_id).map(|e| e.location),
            Some(CutLocation::InLp { lp_row: 0, .. })
        ));
        assert!(matches!(
            target.cache.pool.get(pooled_id).map(|e| e.location),
            Some(CutLocation::InLp { lp_row: 1, .. })
        ));
    }
}
