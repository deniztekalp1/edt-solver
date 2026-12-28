//! Strict neighborhood strategy within the root RINS portfolio.
//!
//! Runs at root with exact forward
//! incumbent projection through `PresolveMap::project_to_reduced`, deterministic
//! per-round work caps, no recursive sub-MIPs, and strict original-space verification.

use crate::index::NodeId;
use crate::problem::VarType;
use crate::search::BOUND_TOL;
use crate::search::heur_outcome::{SubMipOutcome, budget_skip_outcome, fixing_rate_pct};

use crate::search::root::{RootEnv, RootIterData, RootState};
use crate::search::submip::{
    LARGE_PARENT_MAX_NODES, MAX_COMPACT_NNZ, SubMipCaps, SubMipReq, can_scan_neighborhood,
    compact_submip_for_parent, is_large_parent, large_parent_lp_cap, large_parent_passes_screen,
    rins_caps, solve_compact_submip,
};
use crate::search::telemetry::{HeurRecordCtx, run_recorded_submip_heuristic_outcome};
use crate::search::types::gap_closed;
use crate::stats::{HeurOutcome, HeurPhase, LpTelemetry};
use crate::toggles::Component;
use serde::{Deserialize, Serialize};

/// Policy controlling which integer variables remain free in a two-round RINS sub-MIP.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RinsTwoRoundPolicy {
    /// Free only integer variables where `|lp_val - inc_val| > disagreement_tol`.
    DisagreementOnly,
    /// Free disagreements plus active incumbent support (`|inc_val| > 1e-6`).
    DisagreementSupport,
    /// Free disagreements, active incumbent support, and a deterministic `sample_pct`%
    /// hash sample of remaining integer variables (with a fresh seed on round 2).
    DisagreementSupportSample { sample_pct: u8 },
}

/// Configuration for the bounded two-round RINS incumbent improvement heuristic.
#[derive(Debug, Clone, Copy)]
pub struct RinsTwoRoundConfig {
    pub policy: RinsTwoRoundPolicy,
    pub disagreement_tol: f64,
    pub use_pre_cut_lp: bool,
    pub retry_on_miss: bool,
    pub round_work_cap: u64,
    pub max_nodes: u64,
    pub max_free_frac_pct: u8,
}

impl Default for RinsTwoRoundConfig {
    fn default() -> Self {
        Self {
            policy: RinsTwoRoundPolicy::DisagreementOnly,
            disagreement_tol: 1e-4,
            use_pre_cut_lp: false,
            retry_on_miss: false,
            round_work_cap: 20_000_000,
            max_nodes: 80,
            max_free_frac_pct: 80,
        }
    }
}

impl PartialEq for RinsTwoRoundConfig {
    fn eq(&self, other: &Self) -> bool {
        self.policy == other.policy
            && self.disagreement_tol.to_bits() == other.disagreement_tol.to_bits()
            && self.use_pre_cut_lp == other.use_pre_cut_lp
            && self.retry_on_miss == other.retry_on_miss
            && self.round_work_cap == other.round_work_cap
            && self.max_nodes == other.max_nodes
            && self.max_free_frac_pct == other.max_free_frac_pct
    }
}

impl Eq for RinsTwoRoundConfig {}

/// Per-round diagnostic record emitted into `SubsystemTelemetry::rins_two_round`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RinsRoundDiag {
    pub round: u8,
    pub had_incumbent: bool,
    pub skip_reason: Option<String>,
    pub lp_source: String,
    pub total_ints: usize,
    pub fixed_ints: usize,
    pub free_ints: usize,
    pub compact_vars: usize,
    pub compact_rows: usize,
    pub compact_nnz: usize,
    pub work_before: u64,
    pub work_used: u64,
    pub parent_dual: f64,
    pub inc_before: Option<f64>,
    pub accepted_obj: Option<f64>,
}

impl RinsRoundDiag {
    fn new(
        round: u8,
        lp_source: &str,
        work_before: u64,
        parent_dual: f64,
        inc_before: Option<f64>,
    ) -> Self {
        Self {
            round,
            had_incumbent: inc_before.is_some(),
            skip_reason: None,
            lp_source: lp_source.to_string(),
            total_ints: 0,
            fixed_ints: 0,
            free_ints: 0,
            compact_vars: 0,
            compact_rows: 0,
            compact_nnz: 0,
            work_before,
            work_used: 0,
            parent_dual,
            inc_before,
            accepted_obj: None,
        }
    }
}

#[derive(Clone, Copy)]
struct IntCand {
    col: usize,
    inc_val: f64,
    in_bounds: bool,
    is_disagreement: bool,
    is_support: bool,
}

#[inline]
fn det_sample_hash(seed: u64, col: usize) -> u64 {
    let mut z = seed
        .wrapping_add((col as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB)
}

fn collect_int_cands(req: &SubMipReq<'_>, red_inc: &[f64], disagreement_tol: f64) -> Vec<IntCand> {
    let n = req.reduced.num_vars();
    let mut cands = Vec::new();
    for j in 0..n {
        if !matches!(
            req.reduced.vars[j].var_type,
            VarType::Binary | VarType::Integer
        ) || (req.cur_ub[j] - req.cur_lb[j]) <= BOUND_TOL
        {
            continue;
        }
        let inc_val = red_inc[j].round();
        let in_bounds = inc_val.is_finite()
            && inc_val >= req.cur_lb[j] - BOUND_TOL
            && inc_val <= req.cur_ub[j] + BOUND_TOL;
        let diff = if j < req.lp_primal.len() && req.lp_primal[j].is_finite() && inc_val.is_finite()
        {
            (req.lp_primal[j] - inc_val).abs()
        } else {
            f64::INFINITY
        };
        cands.push(IntCand {
            col: j,
            inc_val,
            in_bounds,
            is_disagreement: !in_bounds || diff > disagreement_tol,
            is_support: inc_val.is_finite() && inc_val.abs() > 1e-6,
        });
    }
    cands
}

fn apply_policy_fixings(
    cands: &[IntCand],
    policy: RinsTwoRoundPolicy,
    round_seed: u64,
    cur_lb: &[f64],
    cur_ub: &[f64],
) -> (Vec<f64>, Vec<f64>, usize) {
    let mut sub_lb = cur_lb.to_vec();
    let mut sub_ub = cur_ub.to_vec();
    let mut fixed_cnt = 0usize;
    for c in cands {
        if !c.in_bounds {
            continue;
        }
        let free = match policy {
            RinsTwoRoundPolicy::DisagreementOnly => c.is_disagreement,
            RinsTwoRoundPolicy::DisagreementSupport => c.is_disagreement || c.is_support,
            RinsTwoRoundPolicy::DisagreementSupportSample { sample_pct } => {
                c.is_disagreement
                    || c.is_support
                    || (sample_pct > 0
                        && (det_sample_hash(round_seed, c.col) % 100) < u64::from(sample_pct))
            }
        };
        if !free {
            sub_lb[c.col] = c.inc_val;
            sub_ub[c.col] = c.inc_val;
            fixed_cnt += 1;
        }
    }
    (sub_lb, sub_ub, fixed_cnt)
}

fn select_bounds_with_guard(
    cands: &[IntCand],
    cfg: RinsTwoRoundConfig,
    round_seed: u64,
    cur_lb: &[f64],
    cur_ub: &[f64],
) -> (Vec<f64>, Vec<f64>, usize) {
    let total_ints = cands.len();
    let max_free_pct = usize::from(cfg.max_free_frac_pct.min(100));
    let (sub_lb, sub_ub, fixed_cnt) =
        apply_policy_fixings(cands, cfg.policy, round_seed, cur_lb, cur_ub);
    let free_ints = total_ints.saturating_sub(fixed_cnt);
    if !matches!(cfg.policy, RinsTwoRoundPolicy::DisagreementOnly)
        && free_ints.saturating_mul(100) > total_ints.saturating_mul(max_free_pct)
    {
        return apply_policy_fixings(
            cands,
            RinsTwoRoundPolicy::DisagreementOnly,
            round_seed,
            cur_lb,
            cur_ub,
        );
    }
    (sub_lb, sub_ub, fixed_cnt)
}

struct CompactRinsBuild {
    compact: crate::search::submip::CompactSubMip,
    max_vars: usize,
    max_rows: usize,
    sub_lb: Vec<f64>,
    sub_ub: Vec<f64>,
}

fn build_rins_two_round_compact(
    req: &SubMipReq<'_>,
    red_inc: &[f64],
    cfg: RinsTwoRoundConfig,
    large_parent: bool,
    diag: &mut RinsRoundDiag,
    history: &NeighborhoodHistory,
) -> Result<CompactRinsBuild, HeurOutcome> {
    let cands = collect_int_cands(req, red_inc, cfg.disagreement_tol);
    let total_ints = cands.len();
    diag.total_ints = total_ints;
    if total_ints < 4 {
        diag.skip_reason = Some("too_few_ints".to_string());
        return Err(HeurOutcome::SkippedNoDisagreement);
    }

    let (sub_lb, sub_ub, fixed_ints) =
        select_bounds_with_guard(&cands, cfg, req.seed, req.cur_lb, req.cur_ub);
    if history.contains(&sub_lb, &sub_ub) {
        diag.skip_reason = Some("already_exhausted".to_string());
        return Err(HeurOutcome::AlreadyExhausted);
    }
    let free_ints = total_ints.saturating_sub(fixed_ints);
    diag.fixed_ints = fixed_ints;
    diag.free_ints = free_ints;

    if free_ints < 2 {
        diag.skip_reason = Some("too_few_free".to_string());
        return Err(HeurOutcome::SkippedNoDisagreement);
    }
    let max_free_pct = usize::from(cfg.max_free_frac_pct.min(100));
    if fixed_ints == 0 || free_ints.saturating_mul(100) > total_ints.saturating_mul(max_free_pct) {
        diag.skip_reason = Some("too_many_free".to_string());
        return Err(HeurOutcome::SkippedNoDisagreement);
    }

    let (max_vars, max_rows) = rins_caps(total_ints, fixed_ints);
    if large_parent && !large_parent_passes_screen(total_ints, fixed_ints, max_vars) {
        diag.skip_reason = Some("large_parent_screen".to_string());
        return Err(HeurOutcome::CompactCapExceeded);
    }

    crate::work::add(req.reduced.num_nnz().max(1) as u64);
    let compact = match compact_submip_for_parent(
        req.reduced,
        &sub_lb,
        &sub_ub,
        max_vars,
        max_rows,
        large_parent,
    ) {
        Ok(c) => c,
        Err(outcome) => {
            diag.skip_reason = Some("compact_failed".to_string());
            return Err(outcome);
        }
    };

    diag.compact_vars = compact.mip.num_vars();
    diag.compact_rows = compact.mip.num_rows();
    diag.compact_nnz = compact.mip.num_nnz();
    if diag.compact_nnz > MAX_COMPACT_NNZ {
        diag.skip_reason = Some("compact_nnz_cap".to_string());
        return Err(HeurOutcome::CompactCapExceeded);
    }
    Ok(CompactRinsBuild {
        compact,
        max_vars,
        max_rows,
        sub_lb,
        sub_ub,
    })
}

fn try_rins_two_round_step(
    req: &SubMipReq<'_>,
    inc_orig_sol: &[f64],
    cfg: RinsTwoRoundConfig,
    progress: (&mut RinsRoundDiag, &mut NeighborhoodHistory),
    lp_iters: &mut u64,
    lp_tel: &mut LpTelemetry,
) -> SubMipOutcome {
    let (diag, history) = progress;
    if req.budget.is_time_exceeded()
        || req.budget.remaining_secs() <= 0.02
        || req.budget.lp_iters_exceeded(*lp_iters)
    {
        diag.skip_reason = Some("budget".to_string());
        return SubMipOutcome::skipped(budget_skip_outcome(req.budget, *lp_iters), None);
    }
    let n = req.reduced.num_vars();
    let reduced_nnz = req.reduced.num_nnz();
    if !can_scan_neighborhood(n, reduced_nnz) {
        diag.skip_reason = Some("scan_too_large".to_string());
        return SubMipOutcome::skipped(HeurOutcome::CompactCapExceeded, None);
    }
    crate::work::add(n.saturating_add(reduced_nnz).max(1) as u64);

    let Some(red_inc) = req.map.project_to_reduced(inc_orig_sol) else {
        diag.skip_reason = Some("project_failed".to_string());
        return SubMipOutcome::skipped(HeurOutcome::NoSolution, None);
    };
    if red_inc.len() != n {
        diag.skip_reason = Some("project_len_mismatch".to_string());
        return SubMipOutcome::skipped(HeurOutcome::NoSolution, None);
    }

    let large_parent = is_large_parent(n, reduced_nnz);
    let lp_cap_override = if large_parent {
        let Some(cap) = large_parent_lp_cap(req.budget, *lp_iters) else {
            diag.skip_reason = Some("large_parent_lp_cap".to_string());
            return SubMipOutcome::skipped(HeurOutcome::LpIterLimit, None);
        };
        Some(cap)
    } else {
        None
    };

    let built = match build_rins_two_round_compact(req, &red_inc, cfg, large_parent, diag, history)
    {
        Ok(built) => built,
        Err(outcome) => {
            return SubMipOutcome::skipped(
                outcome,
                fixing_rate_pct(diag.fixed_ints, diag.total_ints),
            );
        }
    };
    let fix_pct = fixing_rate_pct(diag.fixed_ints, diag.total_ints);

    let large_sub = diag.compact_vars > 4_000;
    let mut sub_req = *req;
    let local_lp_iter_cap = if let Some(lp_cap) = lp_cap_override {
        sub_req.max_nodes = sub_req.max_nodes.min(LARGE_PARENT_MAX_NODES);
        Some(lp_cap)
    } else {
        if large_sub {
            sub_req.max_nodes = sub_req.max_nodes.min(30);
        }
        Some(if large_sub { 3_500 } else { 5_000 })
    };
    let caps = SubMipCaps {
        max_vars: built.max_vars,
        max_rows: built.max_rows,
        local_lp_iter_cap,
        skip_presolve: large_sub,
    };

    let result = solve_compact_submip(&sub_req, &built.compact, caps, fix_pct, lp_iters, lp_tel);
    if matches!(
        result.termination,
        Some(crate::stats::SolveStatus::Optimal | crate::stats::SolveStatus::Infeasible)
    ) {
        history.record_exhausted(built.sub_lb, built.sub_ub);
    }
    result
}

fn should_continue_round2(cfg: RinsTwoRoundConfig, improved: bool, diag: &RinsRoundDiag) -> bool {
    if improved {
        return true;
    }
    if !cfg.retry_on_miss {
        return false;
    }
    match diag.skip_reason.as_deref() {
        None => true,
        Some("compact_failed") => matches!(
            cfg.policy,
            RinsTwoRoundPolicy::DisagreementSupportSample { .. }
        ),
        _ => false,
    }
}

fn exec_rins_two_round_iter(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &RootIterData,
    lp_primal: &[f64],
    meta: (u8, &str, f64, f64),
    cfg: RinsTwoRoundConfig,
    history: &mut NeighborhoodHistory,
) -> (bool, RinsRoundDiag) {
    let (round, lp_source, parent_dual, scale) = meta;
    let inc_sol = st.inc.clone_orig_sol().unwrap_or_default();
    let rem_total = env.budget.remaining_secs();
    let work_before = crate::work::current();
    let mut diag = RinsRoundDiag::new(
        round,
        lp_source,
        work_before,
        parent_dual,
        st.inc.orig_obj(),
    );
    let round_seed = env
        .config
        .seed
        .wrapping_add(1_709)
        .wrapping_add(u64::from(round).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let slice_s = (rem_total * 0.12).min(0.40 * scale);
    let round_budget = env.budget.sub_budget_with_work(slice_s, cfg.round_work_cap);
    let src = if round == 0 {
        "root:rins_two_round:r1"
    } else {
        "root:rins_two_round:r2"
    };
    let mut sub_lp = LpTelemetry::default();
    let hctx = HeurRecordCtx::root(
        HeurPhase::RootPostCut,
        st.inc.orig_obj(),
        parent_dual.is_finite().then_some(parent_dual),
    );
    let result = {
        let _work_guard = crate::work::WorkStopGuard::new(cfg.round_work_cap);
        run_recorded_submip_heuristic_outcome(
            Component::RinsSubmip,
            true,
            hctx,
            &mut st.metrics,
            |iters| {
                let req = SubMipReq {
                    orig_problem: env.orig_problem,
                    reduced: &st.reduced,
                    map: &st.map,
                    cur_lb: &iter.lp.col_lb,
                    cur_ub: &iter.lp.col_ub,
                    lp_primal,
                    lp_reduced_costs: None,
                    max_nodes: cfg.max_nodes,
                    budget: round_budget,
                    seed: round_seed,
                    toggles: &env.config.toggles,
                    root_lp_iters: iter.root_lp_iters,
                };
                try_rins_two_round_step(
                    &req,
                    &inc_sol,
                    cfg,
                    (&mut diag, history),
                    iters,
                    &mut sub_lp,
                )
            },
            |sol| {
                st.inc
                    .try_accept_obj(env.orig_problem, sol, NodeId(0), src, env.budget, st.trace)
            },
        )
    };
    if env
        .config
        .toggles
        .is_enabled(Component::HeurAdaptiveFixRate)
    {
        st.rins_fix_adapter
            .record_outcome(result.outcome, result.fixing_rate_pct);
    }
    let improved = result.improved;
    st.metrics.telemetry.lp.merge(&sub_lp);
    diag.work_used = crate::work::current().saturating_sub(work_before);
    diag.accepted_obj = improved.then(|| st.inc.orig_obj()).flatten();
    (improved, diag)
}

pub(super) fn run_root_rins_two_round(
    env: &RootEnv<'_>,
    st: &mut RootState<'_, '_>,
    iter: &mut RootIterData,
    restart_idx: u32,
    dispatch_deadline: u64,
) {
    if restart_idx != 0
        || iter.rins.strict_tried
        || !env.config.allow_submip
        || !env.config.toggles.is_enabled(Component::RinsSubmip)
    {
        return;
    }
    if !st.inc.has_verified_solution()
        || st
            .inc
            .min_obj()
            .is_some_and(|bm| gap_closed(bm, st.root_min_dual))
    {
        return;
    }
    iter.rins.strict_tried = true;

    let mut cfg = env.config.toggles.rins_two_round_config();
    let (lp_primal, lp_source) = match (cfg.use_pre_cut_lp, iter.pre_cut_primal.as_deref()) {
        (true, Some(pre)) if pre.len() == st.reduced.num_vars() => (pre, "pre_cut"),
        _ => (iter.root_sol.primal.as_slice(), "post_cut"),
    };
    let time_limit_s = if env.config.time_limit_s.is_nan() {
        10.0
    } else {
        env.config.time_limit_s.max(0.0)
    };
    let scale = (time_limit_s / 10.0).clamp(1.0, 4.0);
    let parent_dual = iter.lp.to_orig_obj(st.root_min_dual);

    let mut history = NeighborhoodHistory::default();
    for round in 0..2u8 {
        let rem_dispatch = dispatch_deadline.saturating_sub(crate::work::current());
        cfg.round_work_cap = iter.rins.remaining.min(rem_dispatch);
        if cfg.round_work_cap == 0 || env.budget.is_stopped() {
            break;
        }
        let Some(best_min) = st.inc.min_obj() else {
            break;
        };
        if !st.inc.has_verified_solution()
            || gap_closed(best_min, st.root_min_dual)
            || env.budget.is_time_exceeded()
            || env.budget.remaining_secs() <= 0.05
            || env.budget.lp_iters_exceeded(st.metrics.lp_iters)
        {
            break;
        }
        let (improved, diag) = exec_rins_two_round_iter(
            env,
            st,
            iter,
            lp_primal,
            (round, lp_source, parent_dual, scale),
            cfg,
            &mut history,
        );
        iter.rins.charge(diag.work_used);
        let keep_going = round == 0 && should_continue_round2(cfg, improved, &diag);
        st.metrics.telemetry.rins_two_round.push(diag);
        if !keep_going {
            break;
        }
    }
}

// Scoped to one invocation with immutable reduced model, objective, LP and map.
// Only skips heuristic work. Never infer a bound or prune the parent from this.
#[derive(Default)]
struct NeighborhoodHistory {
    exhausted_bounds: Option<(Vec<f64>, Vec<f64>)>,
}

impl NeighborhoodHistory {
    fn contains(&self, lower: &[f64], upper: &[f64]) -> bool {
        self.exhausted_bounds.as_ref().is_some_and(|(lo, hi)| {
            lo.len() == lower.len()
                && hi.len() == upper.len()
                && lower.len() == upper.len()
                && lo.iter().zip(lower).all(|(old, new)| new >= old)
                && hi.iter().zip(upper).all(|(old, new)| new <= old)
        })
    }

    fn record_exhausted(&mut self, lower: Vec<f64>, upper: Vec<f64>) {
        self.exhausted_bounds = Some((lower, upper));
    }
}

/// Strict disagreement and relaxed RINS spend a single root allowance.
/// Only charge work inside RINS, even when polishing runs between calls.
pub(super) struct RootRins {
    strict_tried: bool,
    pub(super) remaining: u64,
}
impl RootRins {
    pub(super) const fn new(remaining: u64) -> Self {
        Self {
            strict_tried: false,
            remaining,
        }
    }
    pub(super) fn charge(&mut self, work: u64) {
        self.remaining = self.remaining.saturating_sub(work);
    }
}

#[cfg(test)]
mod tests {
    mod history_tests {
        use super::super::*;
        use crate::budget::Budget;
        use crate::index::ColIdx;
        use crate::presolve::PresolveMap;
        use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, Variable};
        use crate::stats::SolveStatus;
        use crate::toggles::SolverToggles;

        fn binary_problem(n: u32, rows: Vec<ConstraintRow>) -> MipProblem {
            let vars = (0..n)
                .map(|j| Variable {
                    name: format!("x{j}"),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -(f64::from(j) + 1.0),
                })
                .collect();
            MipProblem::new(
                "rins_history_test".into(),
                "obj".into(),
                ObjSense::Minimize,
                0.0,
                vars,
                rows,
            )
        }

        fn id_map(n: usize) -> PresolveMap {
            PresolveMap {
                orig_num_vars: n,
                reduced_to_orig: (0..n).collect(),
                fixed_values: vec![None; n],
                postsolve_ops: Vec::new(),
            }
        }

        fn run_step_for_test(
            prob: &MipProblem,
            lp_primal: &[f64],
            history: &mut NeighborhoodHistory,
        ) -> (SubMipOutcome, RinsRoundDiag) {
            let n = prob.num_vars();
            let map = id_map(n);
            let toggles = SolverToggles::default();
            let cfg = RinsTwoRoundConfig::default();
            let (lb, ub) = (vec![0.0; n], vec![1.0; n]);
            let inc_sol = vec![0.0; n];
            let req = SubMipReq {
                orig_problem: prob,
                reduced: prob,
                map: &map,
                cur_lb: &lb,
                cur_ub: &ub,
                lp_primal,
                lp_reduced_costs: None,
                max_nodes: 20,
                budget: Budget::deterministic(Some(20), Some(1_000)),
                seed: 7,
                toggles: &toggles,
                root_lp_iters: 0,
            };
            let mut diag = RinsRoundDiag::new(0, "post_cut", 0, -2.0, Some(0.0));
            let (mut iters, mut lp_tel) = (0u64, LpTelemetry::default());
            let res = try_rins_two_round_step(
                &req,
                &inc_sol,
                cfg,
                (&mut diag, history),
                &mut iters,
                &mut lp_tel,
            );
            (res, diag)
        }

        #[test]
        fn strict_and_relaxed_calls_cannot_refill_the_allowance() {
            let mut bank = RootRins::new(100);
            bank.charge(40);
            bank.charge(25);
            assert_eq!(bank.remaining, 35);
            bank.charge(40);
            assert_eq!(bank.remaining, 0);
        }

        #[test]
        fn containment_requires_same_domain_and_proven_completion() {
            let mut h = NeighborhoodHistory::default();
            assert!(!h.contains(&[0., 1.], &[0., 1.]));
            h.record_exhausted(vec![0., 1.], vec![1., 1.]);
            assert!(h.contains(&[0., 1.], &[0., 1.]));
            assert!(h.contains(&[0., 1.], &[1., 1.]));
            assert!(!h.contains(&[1., 0.], &[1., 1.]));
            assert!(!h.contains(&[0., 1.], &[2., 1.]));
            assert!(!h.contains(&[0.], &[1.]));
            assert!(!h.contains(&[f64::NAN, 1.], &[1., 1.]));
            assert!(!h.contains(&[0., 1.], &[1., f64::NAN]));
        }

        #[test]
        fn optimal_step_records_exhausted_and_failed_compaction_preserves_prior() {
            let prob_opt = binary_problem(
                4,
                vec![ConstraintRow {
                    name: "cap".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                }],
            );
            let lp_primal = [0.5, 0.5, 0.0, 0.0];
            let mut history = NeighborhoodHistory::default();

            let (res_opt, _) = run_step_for_test(&prob_opt, &lp_primal, &mut history);
            assert_eq!(res_opt.termination, Some(SolveStatus::Optimal));
            assert!(history.contains(&[0.0, 0.0, 0.0, 0.0], &[1.0, 1.0, 0.0, 0.0]));

            let (res_skip, diag_skip) = run_step_for_test(&prob_opt, &lp_primal, &mut history);
            assert_eq!(res_skip.outcome, HeurOutcome::AlreadyExhausted);
            assert_eq!(diag_skip.skip_reason.as_deref(), Some("already_exhausted"));

            let prob_compact_fail = binary_problem(
                4,
                vec![ConstraintRow {
                    name: "bad_fixed".into(),
                    sense: RowSense::Ge,
                    lhs: 2.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(2), ColIdx(3)],
                    vals: vec![1.0, 1.0],
                }],
            );
            let (res_fail, diag_fail) =
                run_step_for_test(&prob_compact_fail, &[0.5, 0.5, 0.5, 0.0], &mut history);
            assert_eq!(res_fail.termination, None);
            assert_eq!(diag_fail.skip_reason.as_deref(), Some("compact_failed"));
            assert!(history.contains(&[0.0, 0.0, 0.0, 0.0], &[1.0, 1.0, 0.0, 0.0]));
        }

        #[test]
        fn infeasible_step_records_exhausted_bounds() {
            let prob_infeas = binary_problem(
                5,
                vec![ConstraintRow {
                    name: "odd_parity".into(),
                    sense: RowSense::Eq,
                    lhs: 3.0,
                    rhs: 3.0,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                    vals: vec![2.0, 2.0, 2.0],
                }],
            );
            let mut history = NeighborhoodHistory::default();
            let (res_infeas, _) =
                run_step_for_test(&prob_infeas, &[0.5, 0.5, 0.5, 0.0, 0.0], &mut history);
            assert_eq!(res_infeas.termination, Some(SolveStatus::Infeasible));
            assert!(history.contains(&[0.0, 0.0, 0.0, 0.0, 0.0], &[1.0, 1.0, 1.0, 0.0, 0.0]));
        }
    }
}
