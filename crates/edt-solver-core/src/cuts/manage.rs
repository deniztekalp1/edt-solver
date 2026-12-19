//! Active-cut aging, inactive-cut purging, adaptive cut budgeting,
//! continuation guards, and interrupted-round rollback helpers.

use crate::budget::Budget;
use crate::cuts::CutConfig;
use crate::cuts::pool::eval_min_obj;
use crate::cuts::shadow::ShadowCutPool;
use crate::lp::{Basis, LpProblem, ReusableLp, VarStatus, csr_to_csc};
use crate::stats::SubsystemTelemetry;

/// Number of consecutive optimal cut rounds a cut may remain basic (inactive) before removal.
pub(super) const MAX_CUT_INACTIVE_AGE: u16 = 2;
pub(super) const TINY_ROW_CLIQUE_THRESHOLD: usize = 100;
pub(super) const MAX_STALL_ROUNDS_ZERO_OBJ: usize = 2;
pub(super) const MAX_STALL_ROUNDS_BASE: usize = 5;
pub(super) const MAX_STALL_ROUNDS_DEGEN: usize = 8;
pub(super) const PRIMAL_MOVE_TOL: f64 = 1e-4;
pub(super) const MAX_STALL_LP_ITERS: u64 = 12_000;
pub(super) const MAX_STALL_TIME_FRAC: f64 = 0.65;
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
    pub(super) mean_efficacy: f64,
    pub(super) families: Vec<(&'static str, usize)>,
    pub(super) row_families: Vec<&'static str>,
}

pub(super) fn record_accepted_families(
    telemetry: &mut SubsystemTelemetry,
    round_families: &[(&'static str, usize)],
    gain: f64,
    added: usize,
) {
    let denom = added as f64;
    for &(fam, cnt) in round_families {
        for _ in 0..cnt {
            telemetry.record_cut_applied(fam);
        }
        if gain > 0.0 && denom > 0.0 {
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
    Stop,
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
    let eff_max_per_round = if obj_norm <= 1e-12 || init_obj.abs() <= 1e-6 {
        raw_max_per_round.min(60)
    } else {
        raw_max_per_round
    };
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

/// Mutable state across root cutting-plane rounds.
pub(super) struct CutLoopState {
    pub(super) orig_num_rows: usize,
    pub(super) cur_primal: Vec<f64>,
    pub(super) prev_obj: f64,
    pub(super) best_obj: f64,
    pub(super) best_frac_count: usize,
    pub(super) best_total_frac: f64,
    pub(super) stall_rounds: usize,
    pub(super) frac_stall_rounds: usize,
    pub(super) stall_lp_iters: u64,
    pub(super) stall_cuts_applied: usize,
    pub(super) total_applied: usize,
    pub(super) cut_age: Vec<u16>,
    pub(super) cut_families: Vec<&'static str>,
    pub(super) init_obj: f64,
    pub(super) obj_hist: Vec<f64>,
    pub(super) tailoff_window: usize,
    pub(super) tailoff_min_frac: f64,
    pub(super) max_stall_cuts: usize,
    pub(super) last_solved: Option<ReusableLp>,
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
        let (tailoff_window, tailoff_min_frac, max_stall_cuts) = tailoff;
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
            best_frac_count,
            best_total_frac,
            stall_rounds: 0,
            frac_stall_rounds: 0,
            stall_lp_iters: 0,
            stall_cuts_applied: 0,
            total_applied: 0,
            cut_age: vec![0; lp.num_rows.saturating_sub(orig_num_rows)],
            cut_families: vec!["prior"; lp.num_rows.saturating_sub(orig_num_rows)],
            init_obj,
            obj_hist: Vec::new(),
            tailoff_window,
            tailoff_min_frac,
            max_stall_cuts,
            last_solved: None,
        }
    }

    pub(super) fn should_continue_after_optimal(
        &mut self,
        outcome: RoundOutcome,
        is_int: &[bool],
        round_budget: &Budget,
        time_budget_s: f64,
    ) -> RoundDecision {
        let prev_obj = self.prev_obj;
        let gain = outcome.new_obj - prev_obj;
        let rel_gain = gain / (1.0 + prev_obj.abs());
        self.prev_obj = outcome.new_obj;

        let (frac_count, total_frac) = fractionality_stats(&self.cur_primal, is_int);
        if frac_count == 0 {
            return RoundDecision::Stop;
        }

        self.obj_hist.push(outcome.new_obj);
        let total = outcome.new_obj - self.init_obj;
        let scale = 1e-9 * (1.0 + outcome.new_obj.abs());
        if self.tailoff_window > 0 && total > scale && self.obj_hist.len() > self.tailoff_window {
            let prev_w = self.obj_hist[self.obj_hist.len() - 1 - self.tailoff_window];
            if outcome.new_obj - prev_w <= self.tailoff_min_frac * total {
                return RoundDecision::Stop;
            }
            return RoundDecision::ContinueProductive;
        }

        if rel_gain >= 1e-5 || gain >= 1e-5 {
            self.stall_rounds = 0;
            self.frac_stall_rounds = 0;
            self.stall_lp_iters = 0;
            self.stall_cuts_applied = 0;
            self.best_frac_count = frac_count;
            self.best_total_frac = total_frac;
            return if rel_gain >= PRODUCTIVE_REL_GAIN && gain >= PRODUCTIVE_ABS_GAIN {
                RoundDecision::ContinueProductive
            } else {
                RoundDecision::Continue
            };
        }

        let frac_count_decreased = frac_count < self.best_frac_count;
        let frac_improved = frac_count_decreased
            || (self.best_total_frac - total_frac) > 1e-3 * (1.0 + self.best_total_frac);
        if frac_count_decreased {
            self.best_frac_count = frac_count;
        }
        if total_frac < self.best_total_frac {
            self.best_total_frac = total_frac;
        }
        let vertex_moved = outcome.primal_move > PRIMAL_MOVE_TOL;

        self.stall_rounds += 1;
        self.stall_lp_iters = self.stall_lp_iters.saturating_add(outcome.round_iters);
        self.stall_cuts_applied = self.stall_cuts_applied.saturating_add(outcome.added);
        if frac_improved || vertex_moved {
            self.frac_stall_rounds = 0;
        } else {
            self.frac_stall_rounds += 1;
        }

        let stall_base = if prev_obj.abs() <= 1e-6 {
            MAX_STALL_ROUNDS_ZERO_OBJ
        } else {
            MAX_STALL_ROUNDS_BASE
        };
        if self.stall_rounds >= MAX_STALL_ROUNDS_DEGEN
            || self.frac_stall_rounds >= stall_base
            || round_budget.elapsed_fraction(time_budget_s) > MAX_STALL_TIME_FRAC
        {
            return RoundDecision::Stop;
        }
        if self.stall_rounds >= stall_base {
            let degen_allowed = self.orig_num_rows <= MAX_DEGEN_STALL_ROWS
                && (frac_count_decreased
                    || (prev_obj.abs() > 1e-6
                        && outcome.mean_efficacy >= MIN_DEGEN_MEAN_EFFICACY
                        && self.stall_cuts_applied <= self.max_stall_cuts));
            if !degen_allowed || self.stall_lp_iters > MAX_STALL_LP_ITERS {
                return RoundDecision::Stop;
            }
        }
        RoundDecision::Continue
    }
}

pub(super) fn prepare_round_capacity(
    lp: &mut LpProblem,
    basis: &mut Basis,
    orig_num_rows: usize,
    cut_age: &mut Vec<u16>,
    mut shadow_fams: Option<(&mut ShadowCutPool, &mut Vec<&'static str>)>,
    effective_max_active: usize,
    effective_max_per_round: usize,
) -> RoundCapacity {
    let rows_dropped =
        if lp.num_rows + effective_max_per_round > orig_num_rows + effective_max_active {
            purge_aged_cuts_shadow(
                lp,
                basis,
                orig_num_rows,
                Some(cut_age),
                shadow_fams.as_deref_mut_tuple(),
                0,
            )
        } else if lp.num_rows > orig_num_rows + (effective_max_active / 2).min(200) {
            purge_aged_cuts_shadow(
                lp,
                basis,
                orig_num_rows,
                Some(cut_age),
                shadow_fams.as_deref_mut_tuple(),
                1,
            )
        } else {
            0
        };
    RoundCapacity {
        has_capacity: lp.num_rows < orig_num_rows + effective_max_active,
        rows_dropped,
    }
}

pub(super) trait ShadowFamsExt {
    fn as_deref_mut_tuple(&mut self) -> Option<(&mut ShadowCutPool, &mut Vec<&'static str>)>;
}

impl ShadowFamsExt for Option<(&mut ShadowCutPool, &mut Vec<&'static str>)> {
    fn as_deref_mut_tuple(&mut self) -> Option<(&mut ShadowCutPool, &mut Vec<&'static str>)> {
        self.as_mut().map(|(s, f)| (&mut **s, &mut **f))
    }
}

/// Updates per-cut inactivity ages after an `Optimal` LP reoptimization.
///
/// Active (nonbasic) cuts reset their age to `0`; inactive (`Basic`) cuts increment their age.
pub(super) fn update_cut_ages(
    lp: &LpProblem,
    basis: &Basis,
    orig_num_rows: usize,
    cut_age: &mut Vec<u16>,
) {
    let n = lp.num_cols;
    let m = lp.num_rows;
    let num_cuts = m.saturating_sub(orig_num_rows);
    cut_age.resize(num_cuts, 0);
    if basis.var_status.len() != n + m {
        return;
    }
    for (idx, age) in cut_age.iter_mut().enumerate() {
        let r = orig_num_rows + idx;
        if basis.var_status[n + r].is_basic() {
            *age = age.saturating_add(1);
        } else {
            *age = 0;
        }
    }
}

#[cfg(test)]
pub(super) fn purge_aged_cuts(
    lp: &mut LpProblem,
    basis: &mut Basis,
    orig_num_rows: usize,
    cut_age: Option<&mut Vec<u16>>,
    min_age: u16,
) -> usize {
    purge_aged_cuts_shadow(lp, basis, orig_num_rows, cut_age, None, min_age)
}

pub(super) fn purge_aged_cuts_shadow(
    lp: &mut LpProblem,
    basis: &mut Basis,
    orig_num_rows: usize,
    cut_age: Option<&mut Vec<u16>>,
    shadow_fams: Option<(&mut ShadowCutPool, &mut Vec<&'static str>)>,
    min_age: u16,
) -> usize {
    purge_aged_cuts_with_duals(
        lp,
        basis,
        orig_num_rows,
        cut_age,
        shadow_fams,
        min_age,
        None,
    )
    .dropped
}

pub(super) fn purge_aged_cuts_with_duals(
    lp: &mut LpProblem,
    basis: &mut Basis,
    orig_num_rows: usize,
    cut_age: Option<&mut Vec<u16>>,
    shadow_fams: Option<(&mut ShadowCutPool, &mut Vec<&'static str>)>,
    min_age: u16,
    opt_row_duals: Option<&mut Vec<f64>>,
) -> PurgeOutcome {
    let n = lp.num_cols;
    let m = lp.num_rows;
    if m <= orig_num_rows || basis.basic_vars.len() != m || basis.var_status.len() != n + m {
        return PurgeOutcome::default();
    }

    let mut keep_row = vec![true; m];
    let mut dropped = 0usize;
    for r in orig_num_rows..m {
        if !basis.var_status[n + r].is_basic() {
            continue;
        }
        let age = cut_age
            .as_deref()
            .and_then(|ages| ages.get(r - orig_num_rows).copied())
            .unwrap_or(u16::MAX);
        if age >= min_age {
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

    if let Some((shadow, fams)) = shadow_fams {
        for (idx, &keep) in keep_row[orig_num_rows..].iter().enumerate() {
            if !keep {
                let fam = fams.get(idx).copied().unwrap_or("root_cut");
                shadow.record_retired_row(lp, orig_num_rows + idx, fam);
            }
        }
        let mut new_fams = Vec::with_capacity(m - orig_num_rows - dropped);
        for (idx, &keep) in keep_row[orig_num_rows..].iter().enumerate() {
            if keep {
                new_fams.push(fams.get(idx).copied().unwrap_or("root_cut"));
            }
        }
        *fams = new_fams;
    }

    compact_lp_and_basis(lp, basis, &keep_row);
    if let Some(ages) = cut_age {
        let mut new_ages = Vec::with_capacity(lp.num_rows.saturating_sub(orig_num_rows));
        for (idx, &keep) in keep_row[orig_num_rows..].iter().enumerate() {
            if keep {
                new_ages.push(ages.get(idx).copied().unwrap_or(0));
            }
        }
        *ages = new_ages;
    }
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

    let mut new_lhs = Vec::with_capacity(new_m);
    let mut new_rhs = Vec::with_capacity(new_m);
    let mut new_orig_map = Vec::with_capacity(new_m);
    let mut new_row_starts = Vec::with_capacity(new_m + 1);
    let mut new_row_cols = Vec::with_capacity(lp.row_cols.len());
    let mut new_row_vals = Vec::with_capacity(lp.row_vals.len());
    new_row_starts.push(0);

    for r in 0..m {
        if !keep_row[r] {
            continue;
        }
        new_lhs.push(lp.row_lhs[r]);
        new_rhs.push(lp.row_rhs[r]);
        new_orig_map.push(lp.orig_row_map[r]);
        let start = lp.row_starts[r];
        let end = lp.row_starts[r + 1];
        new_row_cols.extend_from_slice(&lp.row_cols[start..end]);
        new_row_vals.extend_from_slice(&lp.row_vals[start..end]);
        new_row_starts.push(new_row_cols.len());
    }

    let (col_starts, col_rows, col_vals) =
        csr_to_csc(new_m, n, &new_row_starts, &new_row_cols, &new_row_vals);

    lp.num_rows = new_m;
    lp.row_lhs = new_lhs;
    lp.row_rhs = new_rhs;
    lp.orig_row_map = new_orig_map;
    lp.row_starts = new_row_starts;
    lp.row_cols = new_row_cols;
    lp.row_vals = new_row_vals;
    lp.col_starts = col_starts;
    lp.col_rows = col_rows;
    lp.col_vals = col_vals;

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
