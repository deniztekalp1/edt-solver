//! Sound reliability branching with pre-probe FBBT, weaker-bound common deductions,
//! certified child dual reuse, variance-aware pseudocosts, and deterministic serial/parallel SB.

use crate::budget::{Budget, Timer};
use crate::lp::{
    Basis, DualSimplexSolver, LpConfig, LpProbeOutcome, LpProblem, LpStatus, ProbeParentSnapshot,
};
use crate::problem::{MipProblem, ObjSense};
use crate::profiler::{ComponentProfiler, ProfileComponent, ProfileMark};
use crate::search::conflict::ConflictPool;
use crate::search::fbbt::FbbtWork;
use crate::search::fbbt_obj::ProbePropResult;
use crate::search::obj_prop::{ObjCutoff, ObjPropModel};
pub(super) use crate::search::types::PseudocostVariance;
use crate::search::types::{
    BoundChange, BranchDir, BranchOrigin, Pseudocosts, collect_fractional_vars, round_min_dual,
    to_min_obj,
};
use crate::search::{BOUND_TOL, STRONG_BRANCH_ITER_LIMIT, STRONG_BRANCH_MAX_CANDS};
use crate::stats::{LpTelemetry, StrongBranchEconomics, SubsystemTelemetry};
use crate::types::PrimalBound;

pub(super) enum BranchDecision {
    Branch {
        var: usize,
        down_cert_dual: Option<f64>,
        up_cert_dual: Option<f64>,
        extra_deductions: Vec<BoundChange>,
        origin: BranchOrigin,
    },
    DomainFixed {
        var: usize,
        is_lower: bool,
        bound: f64,
        from_cutoff: bool,
        cert_dual: Option<f64>,
        extra_deductions: Vec<BoundChange>,
    },
    Infeasible {
        from_cutoff: bool,
    },
    AllIntegral,
}

/// Reusable zero-per-probe-allocation scratch buffers for pre-probe FBBT and common deductions.
pub(super) struct SbScratch {
    down_lb: Vec<f64>,
    down_ub: Vec<f64>,
    up_lb: Vec<f64>,
    up_ub: Vec<f64>,
    fbbt: FbbtWork,
    in_node_batch: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BoundSide {
    Lower,
    Upper,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BoundSource {
    Branch,
    Cutoff,
}

#[inline]
const fn mk_bc(col: usize, side: BoundSide, bound: f64, source: BoundSource) -> BoundChange {
    BoundChange {
        col: col as u32,
        is_lower: matches!(side, BoundSide::Lower),
        bound,
        from_rc_fix: matches!(source, BoundSource::Cutoff),
    }
}

impl SbScratch {
    pub(super) fn new(num_cols: usize, num_rows: usize) -> Self {
        Self {
            down_lb: vec![0.0; num_cols],
            down_ub: vec![0.0; num_cols],
            up_lb: vec![0.0; num_cols],
            up_ub: vec![0.0; num_cols],
            fbbt: FbbtWork::new(num_rows),
            in_node_batch: false,
        }
    }

    pub(super) fn resize(&mut self, num_cols: usize, num_rows: usize) {
        if self.down_lb.len() != num_cols {
            self.down_lb.resize(num_cols, 0.0);
            self.down_ub.resize(num_cols, 0.0);
            self.up_lb.resize(num_cols, 0.0);
            self.up_ub.resize(num_cols, 0.0);
        }
        self.fbbt = FbbtWork::new(num_rows);
        self.in_node_batch = false;
    }

    #[inline]
    pub(super) fn begin_node_probes(&mut self, num_rows: usize) {
        self.fbbt.reset_act_node_base(num_rows);
        self.in_node_batch = true;
    }

    #[inline]
    pub(super) fn end_node_probes(&mut self) {
        self.in_node_batch = false;
    }

    fn run_probe_fbbt(
        &mut self,
        ctx: &SoundBranchCtx<'_>,
        branch: (usize, bool, f64),
        down: bool,
    ) -> ProbePropResult {
        if !self.in_node_batch {
            self.fbbt.reset_act_node_base(ctx.lp.num_rows);
        }
        let (var, is_lower, bound) = branch;
        let (lb, ub) = if down {
            (&mut self.down_lb, &mut self.down_ub)
        } else {
            (&mut self.up_lb, &mut self.up_ub)
        };
        lb.copy_from_slice(ctx.base.node_lb);
        ub.copy_from_slice(ctx.base.node_ub);
        if is_lower {
            lb[var] = lb[var].max(bound);
        } else {
            ub[var] = ub[var].min(bound);
        }
        if lb[var] > ub[var] + BOUND_TOL {
            return ProbePropResult::Infeasible;
        }
        let side = if is_lower {
            BoundSide::Lower
        } else {
            BoundSide::Upper
        };
        self.fbbt.propagate_probe_with_obj(
            (ctx.base.reduced, ctx.lp),
            (lb, ub),
            (ctx.base.node_lb, ctx.base.node_ub),
            &[mk_bc(var, side, bound, BoundSource::Branch)],
            ctx.base.conflicts,
            (ctx.obj_prop, ctx.obj_cutoff),
        )
    }

    /// Sound complementary-branch common deductions using the WEAKER shared bound:
    /// `common_lb = min(down_lb, up_lb)` and `common_ub = max(down_ub, up_ub)`.
    fn collect_common_deductions(
        &self,
        branch_var: usize,
        node_lb: &[f64],
        node_ub: &[f64],
        from_cutoff: bool,
        out: &mut Vec<BoundChange>,
    ) {
        let source = if from_cutoff {
            BoundSource::Cutoff
        } else {
            BoundSource::Branch
        };
        for k in 0..node_lb.len() {
            if k == branch_var {
                continue;
            }
            let common_lb = self.down_lb[k].min(self.up_lb[k]);
            if common_lb.is_finite() && common_lb > node_lb[k] + 1e-7 * (1.0 + node_lb[k].abs()) {
                out.push(mk_bc(k, BoundSide::Lower, common_lb, source));
            }
            let common_ub = self.down_ub[k].max(self.up_ub[k]);
            if common_ub.is_finite() && common_ub < node_ub[k] - 1e-7 * (1.0 + node_ub[k].abs()) {
                out.push(mk_bc(k, BoundSide::Upper, common_ub, source));
            }
        }
    }
}

pub(super) struct BranchCtx<'a> {
    pub(super) reduced: &'a MipProblem,
    pub(super) node_lb: &'a [f64],
    pub(super) node_ub: &'a [f64],
    pub(super) primal: &'a [f64],
    pub(super) basis: &'a Basis,
    pub(super) int_vars: &'a [usize],
    pub(super) conflicts: &'a ConflictPool,
    pub(super) parent_min_obj: f64,
    pub(super) primal_bound: Option<PrimalBound>,
    pub(super) min_obj_offset: f64,
    pub(super) enable_strong_branching: bool,
    pub(super) depth: u32,
    pub(super) nodes_processed: u64,
    pub(super) seed: u64,
    pub(super) threads: usize,
    pub(super) budget: Budget,
}

/// Extended context for [`select_branching_decision`] with LP matrix & objective integrality.
pub(super) struct SoundBranchCtx<'a> {
    pub(super) base: BranchCtx<'a>,
    pub(super) lp: &'a LpProblem,
    pub(super) obj_is_integral: bool,
    pub(super) obj_prop: &'a ObjPropModel,
    pub(super) obj_cutoff: Option<ObjCutoff>,
    pub(super) parent_cutoff_tightened: bool,
}

pub(super) struct SoundBranchMut<'a> {
    pub(super) lp_solver: &'a mut DualSimplexSolver,
    pub(super) sb_scratch: &'a mut SbScratch,
    pub(super) pseudocosts: &'a mut Pseudocosts,
    pub(super) pc_var: &'a mut PseudocostVariance,
    pub(super) lp_iters: &'a mut u64,
    pub(super) sb_lp_iters: &'a mut u64,
    pub(super) telemetry: &'a mut SubsystemTelemetry,
    pub(super) profiler: &'a mut ComponentProfiler,
}

fn rank_fractional_vars(ctx: &BranchCtx<'_>, pc: &Pseudocosts) -> Vec<(usize, f64, f64)> {
    let (mut fracs, max_pscore) =
        collect_fractional_vars(ctx.int_vars, ctx.primal, (ctx.node_lb, ctx.node_ub), pc);
    let w = if max_pscore > 1e-6 {
        0.15 * max_pscore
    } else {
        1.0
    };
    if ctx.conflicts.max_activity > 0.0 {
        for item in &mut fracs {
            item.2 += w * ctx.conflicts.normalized_activity(item.0);
        }
    }
    fracs.sort_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| (a.1 - 0.5).abs().total_cmp(&(b.1 - 0.5).abs()))
            .then_with(|| a.0.cmp(&b.0))
    });
    fracs
}

/// Deterministic slow-LP strong-branching cost guard thresholds.
const SB_SLOW_WORK_GRACE: u64 = 12_000_000;
const SB_SLOW_WORK_SHARE_DIV: u64 = 5;
const SB_ROOT_NODE_WORK_CAP: u64 = 12_000_000;
const SB_TREE_NODE_WORK_CAP: u64 = 5_000_000;
const SB_EXPENSIVE_CAND_WORK: u64 = 1_000_000;
const SB_THROTTLED_PROBE_LIMIT: u64 = STRONG_BRANCH_ITER_LIMIT / 2;
const SB_PC_AGING_INTERVAL: u64 = 2_000;

#[derive(Default, Clone, Copy)]
struct SbNodeProgress {
    iters: u64,
    work: u64,
    probed_cands: u64,
    resolved_cands: u64,
    streak: u32,
    best_low_gain: bool,
}

#[inline]
const fn sb_slow_lp_budget_exceeded(
    depth: u32,
    cands_probed: u64,
    yield_events: u64,
    sb_work: u64,
    node_lp_work: u64,
) -> bool {
    if depth == 0 || sb_work < SB_SLOW_WORK_GRACE || cands_probed == 0 {
        return false;
    }
    if sb_work / cands_probed < SB_EXPENSIVE_CAND_WORK || yield_events >= cands_probed {
        return false;
    }
    let tree_lp_work = sb_work.saturating_add(node_lp_work);
    sb_work.saturating_mul(SB_SLOW_WORK_SHARE_DIV) > tree_lp_work
}

#[inline]
const fn sb_node_work_cap(depth: u32) -> u64 {
    if depth == 0 {
        SB_ROOT_NODE_WORK_CAP
    } else {
        SB_TREE_NODE_WORK_CAP
    }
}

#[inline]
const fn sb_is_expensive_node(depth: u32, probed_cands: u64, node_work: u64) -> bool {
    depth > 0 && probed_cands > 0 && node_work / probed_cands >= SB_EXPENSIVE_CAND_WORK
}

#[inline]
const fn sb_probe_iter_limit(depth: u32, probed_cands: u64, node_work: u64) -> u64 {
    if sb_is_expensive_node(depth, probed_cands, node_work) {
        SB_THROTTLED_PROBE_LIMIT
    } else {
        STRONG_BRANCH_ITER_LIMIT
    }
}

#[inline]
const fn sb_should_stop_node(depth: u32, prog: SbNodeProgress) -> bool {
    let iter_cap = if depth == 0 { 800u64 } else { 360u64 };
    if prog.iters >= iter_cap || prog.streak >= 4 {
        return true;
    }
    let min_cands = if depth == 0 { 2 } else { 1 };
    if prog.probed_cands >= min_cands && prog.work >= sb_node_work_cap(depth) {
        return true;
    }
    if sb_is_expensive_node(depth, prog.probed_cands, prog.work) {
        if prog.streak >= 2 {
            return true;
        }
        if prog.probed_cands >= 2 && (prog.resolved_cands == 0 || prog.best_low_gain) {
            return true;
        }
    }
    false
}

#[inline]
fn pair_had_resolved_probe(p: &ProbePairOut) -> bool {
    let resolved = |s: Option<&LpProbeOutcome>| {
        s.is_some_and(|o| {
            matches!(
                o.status,
                LpStatus::Optimal | LpStatus::Infeasible | LpStatus::DualCutoff
            )
        })
    };
    resolved(p.sol_d.as_ref()) || resolved(p.sol_u.as_ref())
}

/// Selects the next branching decision with pre-probe FBBT, weaker-bound common deductions,
/// certified child dual reuse, and variance-aware pseudocost reliability.
pub(super) fn select_branching_decision(
    ctx: &SoundBranchCtx<'_>,
    state: &mut SoundBranchMut<'_>,
) -> BranchDecision {
    if ctx.base.nodes_processed
        >= state
            .pseudocosts
            .last_refresh_nodes()
            .saturating_add(SB_PC_AGING_INTERVAL)
    {
        state.pseudocosts.age_weights(ctx.base.nodes_processed);
    }
    let fracs = rank_fractional_vars(&ctx.base, state.pseudocosts);
    if fracs.is_empty() {
        return BranchDecision::AllIntegral;
    }
    let sb_econ = state.telemetry.search.sb_economics;
    let yield_events = sb_econ
        .certified_prunes
        .saturating_add(sb_econ.bound_tightenings);
    let node_lp_work = state.profiler.work_units(ProfileComponent::NodeLp);
    let can_sb = ctx.base.enable_strong_branching
        && !sb_slow_lp_budget_exceeded(
            ctx.base.depth,
            sb_econ.candidates_probed,
            yield_events,
            sb_econ.work_units,
            node_lp_work,
        )
        && ctx.base.budget.remaining_secs() > 0.05
        && !ctx.base.budget.lp_iters_exceeded(*state.lp_iters)
        && fracs.len() > 1;
    if can_sb {
        let max_cands = STRONG_BRANCH_MAX_CANDS + usize::from(ctx.base.depth == 0) * 4;
        let mut sb_cands: Vec<(usize, f64)> = fracs
            .iter()
            .filter(|&&(j, _, _)| state.pc_var.is_unreliable(state.pseudocosts, j))
            .take(max_cands)
            .map(|&(j, fd, _)| (j, fd))
            .collect();
        if sb_cands.is_empty() && ctx.base.depth == 0 {
            sb_cands.extend(fracs.iter().take(4).map(|&(j, fd, _)| (j, fd)));
        }
        if !sb_cands.is_empty() {
            let (sb_t0, sb_mark, sb_before) =
                (Timer::start(), ProfileMark::start(), *state.sb_lp_iters);
            state.telemetry.search.strong_branch_calls += 1;
            let res = if ctx.base.threads > 1 && sb_cands.len() >= 2 {
                run_parallel_strong_branching(ctx, state, &sb_cands)
            } else {
                run_serial_strong_branching(ctx, state, &sb_cands)
            };
            let (_, sb_work) = sb_mark.elapsed();
            state
                .profiler
                .record(ProfileComponent::StrongBranching, sb_mark);
            state.telemetry.search.strong_branch_time_s += sb_t0.elapsed_s();
            state.telemetry.search.strong_branch_lp_iters +=
                state.sb_lp_iters.saturating_sub(sb_before);
            let sb_econ = &mut state.telemetry.search.sb_economics;
            sb_econ.work_units = sb_econ.work_units.saturating_add(sb_work);
            if let Some(BranchDecision::Branch { var, .. }) = &res
                && *var != sb_cands[0].0
            {
                sb_econ.selection_flips = sb_econ.selection_flips.saturating_add(1);
            }
            if let Some(decision) = res {
                return decision;
            }
        }
    }
    best_sb_to_decision(
        Some((fracs[0].0, 0.0, None, None)),
        Vec::new(),
        BranchOrigin::Standard,
    )
    .unwrap_or(BranchDecision::AllIntegral)
}

/// Returns a certified child dual bound ONLY when `sol` terminated at `Optimal` or `DualCutoff`
/// with a valid `safe_dual_bound`.
#[inline]
pub(super) fn certified_child_min_dual(
    sol: &LpProbeOutcome,
    sense: ObjSense,
    obj_is_integral: bool,
) -> Option<f64> {
    matches!(sol.status, LpStatus::Optimal | LpStatus::DualCutoff)
        .then_some(sol.safe_dual_bound)
        .flatten()
        .map(|db| round_min_dual(db.to_min(sense).value(), obj_is_integral))
}

/// Returns `true` iff the probe LP provably prunes the child branch.
/// NEVER prunes on `IterationLimit`, `TimeLimit`, `NumericalError`, or `Unbounded`.
#[inline]
pub(super) fn is_probe_pruned(
    sol: &LpProbeOutcome,
    primal_bound: Option<PrimalBound>,
    min_obj_offset: f64,
    sense: ObjSense,
    obj_is_integral: bool,
) -> bool {
    sol.status == LpStatus::Infeasible
        || primal_bound.is_some_and(|pb| {
            certified_child_min_dual(sol, sense, obj_is_integral)
                .is_some_and(|db| pb.fathoms_min_dual_with_offset(db, min_obj_offset))
        })
}

enum SbEval {
    Immediate(BranchDecision),
    Scored(f64, Option<f64>, Option<f64>),
}

#[derive(Default)]
struct SbPairObs {
    certified_prunes: u64,
    bound_tightenings: u64,
    pseudocost_updates: u64,
    inconclusive_probes: u64,
}

impl SbPairObs {
    fn add_to(&self, econ: &mut StrongBranchEconomics) {
        econ.certified_prunes = econ.certified_prunes.saturating_add(self.certified_prunes);
        econ.bound_tightenings = econ
            .bound_tightenings
            .saturating_add(self.bound_tightenings);
        econ.pseudocost_updates = econ
            .pseudocost_updates
            .saturating_add(self.pseudocost_updates);
        econ.inconclusive_probes = econ
            .inconclusive_probes
            .saturating_add(self.inconclusive_probes);
    }
}

#[inline]
fn is_inconclusive_probe(sol: Option<&LpProbeOutcome>, gain: f64) -> bool {
    match sol {
        None => true,
        Some(s) => match s.status {
            LpStatus::Optimal | LpStatus::Infeasible | LpStatus::DualCutoff => false,
            LpStatus::IterationLimit => gain <= 1e-9,
            LpStatus::TimeLimit | LpStatus::NumericalError | LpStatus::Unbounded => true,
        },
    }
}

fn count_exhausted_inconclusive(ctx: &SoundBranchCtx<'_>, p: &ProbePairOut) -> u64 {
    let sense = ctx.base.reduced.obj_sense;
    let gain_of = |sol: Option<&LpProbeOutcome>| match sol {
        Some(s) if matches!(s.status, LpStatus::Optimal | LpStatus::IterationLimit) => {
            (to_min_obj(sense, s.obj_value) - ctx.base.parent_min_obj).max(0.0)
        }
        _ => 0.0,
    };
    let mut cnt = 0u64;
    if p.down_prop.is_feasible()
        && is_inconclusive_probe(p.sol_d.as_ref(), gain_of(p.sol_d.as_ref()))
    {
        cnt += 1;
    }
    if p.up_prop.is_feasible() && is_inconclusive_probe(p.sol_u.as_ref(), gain_of(p.sol_u.as_ref()))
    {
        cnt += 1;
    }
    cnt
}

fn score_sb_pair(
    ctx: &SoundBranchCtx<'_>,
    pc: &mut Pseudocosts,
    pc_var: &mut PseudocostVariance,
    cand: (usize, f64),
    down: (ProbePropResult, Option<&LpProbeOutcome>),
    up: (ProbePropResult, Option<&LpProbeOutcome>),
    extra: &mut Vec<BoundChange>,
) -> (SbEval, SbPairObs) {
    let sense = ctx.base.reduced.obj_sense;
    let (int_obj, pb, min_offset) = (
        ctx.obj_is_integral,
        ctx.base.primal_bound,
        ctx.base.min_obj_offset,
    );
    let ((j, f_down), (d_prop, sol_d), (u_prop, sol_u)) = (cand, down, up);
    let d_tainted = ctx.parent_cutoff_tightened || d_prop.cutoff_tightened();
    let u_tainted = ctx.parent_cutoff_tightened || u_prop.cutoff_tightened();
    let d_lp_infeas = sol_d.is_some_and(|s| s.status == LpStatus::Infeasible);
    let u_lp_infeas = sol_u.is_some_and(|s| s.status == LpStatus::Infeasible);
    let d_infeas = matches!(d_prop, ProbePropResult::Infeasible) || (d_lp_infeas && !d_tainted);
    let u_infeas = matches!(u_prop, ProbePropResult::Infeasible) || (u_lp_infeas && !u_tainted);
    let d_pruned = d_infeas
        || d_prop.is_cutoff_pruned()
        || d_lp_infeas
        || sol_d.is_some_and(|s| is_probe_pruned(s, pb, min_offset, sense, int_obj));
    let u_pruned = u_infeas
        || u_prop.is_cutoff_pruned()
        || u_lp_infeas
        || sol_u.is_some_and(|s| is_probe_pruned(s, pb, min_offset, sense, int_obj));
    let mut obs = SbPairObs {
        certified_prunes: u64::from(d_pruned) + u64::from(u_pruned),
        ..SbPairObs::default()
    };
    let clamp = |db: Option<f64>, tainted: bool| {
        if tainted {
            db.map(|v| pb.map_or(v, |b| v.min(b.min_obj())))
        } else {
            db
        }
    };
    let d_cert = clamp(
        sol_d.and_then(|s| certified_child_min_dual(s, sense, int_obj)),
        d_tainted,
    );
    let u_cert = clamp(
        sol_u.and_then(|s| certified_child_min_dual(s, sense, int_obj)),
        u_tainted,
    );
    if d_pruned && u_pruned {
        return (
            SbEval::Immediate(BranchDecision::Infeasible {
                from_cutoff: !d_infeas || !u_infeas,
            }),
            obs,
        );
    }
    if d_pruned || u_pruned {
        obs.bound_tightenings = 1;
        let x = ctx.base.primal[j];
        let from_cutoff = if d_pruned {
            !d_infeas || u_tainted
        } else {
            !u_infeas || d_tainted
        };
        return (
            SbEval::Immediate(BranchDecision::DomainFixed {
                var: j,
                is_lower: d_pruned,
                bound: if d_pruned { x.ceil() } else { x.floor() },
                from_cutoff,
                cert_dual: if d_pruned { u_cert } else { d_cert },
                extra_deductions: std::mem::take(extra),
            }),
            obs,
        );
    }
    let gain = |opt: Option<&LpProbeOutcome>| match opt {
        Some(s) if matches!(s.status, LpStatus::Optimal | LpStatus::IterationLimit) => {
            (to_min_obj(sense, s.obj_value) - ctx.base.parent_min_obj).max(0.0)
        }
        _ => 0.0,
    };
    let (gd, gu) = (gain(sol_d), gain(sol_u));
    for (sol, dir, g, f) in [
        (sol_d, BranchDir::Down, gd, f_down),
        (sol_u, BranchDir::Up, gu, 1.0 - f_down),
    ] {
        if sol.is_some_and(|s| s.status == LpStatus::Optimal) {
            pc.record(j, dir, g, f);
            pc_var.record(j, dir, g, f);
            obs.pseudocost_updates += 1;
        } else if is_inconclusive_probe(sol, g) {
            obs.inconclusive_probes += 1;
        }
    }
    let base = gd.max(1e-6) * gu.max(1e-6);
    let vsids = if base <= 1e-11 && ctx.base.conflicts.max_activity > 0.0 {
        1e-9 * ctx.base.conflicts.normalized_activity(j)
    } else {
        0.0
    };
    (SbEval::Scored(base + vsids, d_cert, u_cert), obs)
}

struct ProbePairOut {
    down_prop: ProbePropResult,
    up_prop: ProbePropResult,
    sol_d: Option<LpProbeOutcome>,
    sol_u: Option<LpProbeOutcome>,
    iters: u64,
    exhausted: bool,
}

fn probe_lp_cfg(ctx: &SoundBranchCtx<'_>, max_iters: u64) -> LpConfig {
    LpConfig {
        max_iters,
        time_limit_s: ctx.base.budget.lp_time_limit_s(f64::INFINITY),
        seed: ctx.base.seed,
        dual_obj_cutoff: ctx
            .base
            .primal_bound
            .map(|pb| pb.lp_dual_cutoff(ctx.obj_is_integral)),
        ..LpConfig::default()
    }
}

fn probe_candidate_pair(
    solver: &mut DualSimplexSolver,
    sc: &mut SbScratch,
    ctx_snap: (&SoundBranchCtx<'_>, Option<&ProbeParentSnapshot>),
    col: usize,
    mut cap_fn: impl FnMut(u64) -> u64,
    common_out: &mut Vec<BoundChange>,
) -> ProbePairOut {
    let (ctx, snap) = ctx_snap;
    let x = ctx.base.primal[col];
    let d_out = sc.run_probe_fbbt(ctx, (col, false, x.floor()), true);
    let u_out = sc.run_probe_fbbt(ctx, (col, true, x.ceil()), false);
    let (d_ok, u_ok) = (d_out.is_feasible(), u_out.is_feasible());
    if d_out.tightened() && u_out.tightened() {
        let from_cutoff =
            ctx.parent_cutoff_tightened || d_out.cutoff_tightened() || u_out.cutoff_tightened();
        sc.collect_common_deductions(
            col,
            ctx.base.node_lb,
            ctx.base.node_ub,
            from_cutoff,
            common_out,
        );
    }
    let (mut iters, mut exh) = (0u64, false);
    let mut run = |ok: bool, lb: &[f64], ub: &[f64]| -> Option<LpProbeOutcome> {
        if !ok || exh {
            return None;
        }
        let cap = cap_fn(iters);
        if cap == 0 {
            exh = true;
            return None;
        }
        let s = solver.probe_with_snapshot(lb, ub, snap, ctx.base.basis, &probe_lp_cfg(ctx, cap));
        iters = iters.saturating_add(s.iters);
        Some(s)
    };
    let sol_d = run(d_ok, &sc.down_lb, &sc.down_ub);
    let sol_u = run(u_ok, &sc.up_lb, &sc.up_ub);
    ProbePairOut {
        down_prop: d_out,
        up_prop: u_out,
        sol_d,
        sol_u,
        iters,
        exhausted: exh,
    }
}

type BestSb = Option<(usize, f64, Option<f64>, Option<f64>)>;

fn apply_sb_eval(
    ctx: &SoundBranchCtx<'_>,
    st: &mut SoundBranchMut<'_>,
    cand: (usize, f64),
    p: &ProbePairOut,
    extra: &mut Vec<BoundChange>,
    best: &mut BestSb,
) -> Result<bool, BranchDecision> {
    let (dc, dt, dp) = p.down_prop.obj_stats();
    let (uc, ut, up_p) = p.up_prop.obj_stats();
    st.telemetry.search.obj_prop_calls += dc + uc;
    st.telemetry.search.obj_prop_tightenings += dt + ut;
    st.telemetry.search.obj_prop_pruned += dp + up_p;
    let down = (p.down_prop, p.sol_d.as_ref());
    let up = (p.up_prop, p.sol_u.as_ref());
    let (eval, obs) = score_sb_pair(ctx, st.pseudocosts, st.pc_var, cand, down, up, extra);
    obs.add_to(&mut st.telemetry.search.sb_economics);
    match eval {
        SbEval::Immediate(dec) => Err(dec),
        SbEval::Scored(sc, dc, uc) if best.is_none_or(|(_, bs, _, _)| sc > bs) => {
            *best = Some((cand.0, sc, dc, uc));
            Ok(true)
        }
        SbEval::Scored(..) => Ok(false),
    }
}

fn best_sb_to_decision(
    best: BestSb,
    extra_deductions: Vec<BoundChange>,
    origin: BranchOrigin,
) -> Option<BranchDecision> {
    let (var, _, down_cert_dual, up_cert_dual) = best?;
    Some(BranchDecision::Branch {
        var,
        down_cert_dual,
        up_cert_dual,
        extra_deductions,
        origin,
    })
}

type WorkerSbItem = (usize, usize, f64, ProbePairOut, Vec<BoundChange>);
type WorkerSbChunk = (Vec<WorkerSbItem>, LpTelemetry, u64);

fn eval_sb_worker_bucket(
    bucket: Vec<(usize, usize, f64)>,
    base_solver_ref: &DualSimplexSolver,
    snap: Option<&ProbeParentSnapshot>,
    ctx: &SoundBranchCtx<'_>,
    worker_cap: Option<u64>,
    worker_work_cap: u64,
) -> WorkerSbChunk {
    let mut work = 0u64;
    let collect = crate::work::WorkCollect::new(&mut work);
    let mut w_solver = snap.map_or_else(
        || base_solver_ref.clone(),
        |_| base_solver_ref.clone_fresh_workspace(),
    );
    let mut sc = SbScratch::new(ctx.lp.num_cols, ctx.lp.num_rows);
    let (mut used, mut probed, mut out) = (0u64, 0u64, Vec::with_capacity(bucket.len()));
    for (c_idx, col, fd) in bucket {
        let cur_work = crate::work::current();
        if probed >= 1 && cur_work >= worker_work_cap {
            break;
        }
        let mut common = Vec::new();
        let lim = sb_probe_iter_limit(ctx.base.depth, probed, cur_work);
        let pair = probe_candidate_pair(
            &mut w_solver,
            &mut sc,
            (ctx, snap),
            col,
            |spent| worker_cap.map_or(lim, |c| c.saturating_sub(used + spent).min(lim)),
            &mut common,
        );
        used = used.saturating_add(pair.iters);
        probed = probed.saturating_add(1);
        let done = pair.exhausted;
        out.push((c_idx, col, fd, pair, common));
        if done {
            break;
        }
    }
    drop(collect);
    (out, w_solver.take_telemetry(), work)
}

fn run_parallel_strong_branching(
    ctx: &SoundBranchCtx<'_>,
    state: &mut SoundBranchMut<'_>,
    sb_cands: &[(usize, f64)],
) -> Option<BranchDecision> {
    let n_par = ctx.base.threads.min(sb_cands.len());
    let worker_cap = match ctx.base.budget.lp_iter_limit() {
        Some(lim) => {
            let rem = lim.saturating_sub(*state.lp_iters);
            if rem == 0 {
                return None;
            }
            if rem < n_par as u64 {
                return run_serial_strong_branching(ctx, state, sb_cands);
            }
            Some(rem / n_par as u64)
        }
        None => None,
    };
    let worker_work_cap = (sb_node_work_cap(ctx.base.depth) / (n_par as u64).max(1)).max(1);
    let mut buckets: Vec<Vec<(usize, usize, f64)>> = vec![Vec::new(); n_par];
    for (i, &(j, fd)) in sb_cands.iter().enumerate() {
        buckets[i % n_par].push((i, j, fd));
    }
    let lp = &mut *state.lp_solver;
    let snap = lp.capture_probe_snapshot_for_workers(ctx.base.basis, n_par);
    let (mut par_results, mut failed) = (Vec::with_capacity(sb_cands.len()), false);
    let (base_ref, snap_ref) = (&*lp, snap.as_ref());
    std::thread::scope(|s| {
        let handles: Vec<_> = buckets
            .into_iter()
            .map(|b| {
                s.spawn(move || {
                    eval_sb_worker_bucket(b, base_ref, snap_ref, ctx, worker_cap, worker_work_cap)
                })
            })
            .collect();
        for h in handles {
            if let Ok((mut chunk, tel, work)) = h.join() {
                crate::work::add(work);
                state.telemetry.lp.merge(&tel);
                par_results.append(&mut chunk);
            } else {
                failed = true;
            }
        }
    });
    par_results.sort_by_key(|r| r.0);
    for (_, _, _, pair, _) in &par_results {
        *state.lp_iters += pair.iters;
        *state.sb_lp_iters += pair.iters;
    }
    if failed {
        return None;
    }
    let (mut extra, mut best) = (Vec::new(), None);
    for (_, col, fd, pair, common) in par_results {
        let econ = &mut state.telemetry.search.sb_economics;
        econ.candidates_probed = econ.candidates_probed.saturating_add(1);
        econ.bound_tightenings = econ.bound_tightenings.saturating_add(common.len() as u64);
        if pair.exhausted {
            let inc = count_exhausted_inconclusive(ctx, &pair);
            econ.inconclusive_probes = econ.inconclusive_probes.saturating_add(inc);
        } else {
            extra.extend(common);
            if let Err(dec) = apply_sb_eval(ctx, state, (col, fd), &pair, &mut extra, &mut best) {
                return Some(dec);
            }
        }
    }
    best_sb_to_decision(best, extra, BranchOrigin::StrongBranch)
}

fn run_serial_strong_branching(
    ctx: &SoundBranchCtx<'_>,
    state: &mut SoundBranchMut<'_>,
    sb_cands: &[(usize, f64)],
) -> Option<BranchDecision> {
    let snap = state.lp_solver.capture_probe_snapshot(ctx.base.basis);
    state.sb_scratch.begin_node_probes(ctx.lp.num_rows);
    let work_start = crate::work::current();
    let sb_work_before = state.telemetry.search.sb_economics.work_units;
    let node_lp_work = state.profiler.work_units(ProfileComponent::NodeLp);
    let mut prog = SbNodeProgress::default();
    let (mut extra, mut best, mut early) = (Vec::new(), None, None);
    for &(j, fd) in sb_cands {
        prog.work = crate::work::current().saturating_sub(work_start);
        prog.best_low_gain = best.is_none_or(|(_, bs, _, _)| bs <= 1e-11);
        if sb_should_stop_node(ctx.base.depth, prog) {
            break;
        }
        if prog.probed_cands >= 1 {
            let econ = state.telemetry.search.sb_economics;
            let yield_events = econ.certified_prunes.saturating_add(econ.bound_tightenings);
            if sb_slow_lp_budget_exceeded(
                ctx.base.depth,
                econ.candidates_probed,
                yield_events,
                sb_work_before.saturating_add(prog.work),
                node_lp_work,
            ) {
                break;
            }
        }
        let base_iters = *state.lp_iters;
        let lim = sb_probe_iter_limit(ctx.base.depth, prog.probed_cands, prog.work) as usize;
        let extra_before = extra.len();
        let pair = probe_candidate_pair(
            state.lp_solver,
            state.sb_scratch,
            (ctx, snap.as_ref()),
            j,
            |spent| ctx.base.budget.remaining_lp_iters(base_iters + spent, lim) as u64,
            &mut extra,
        );
        let new_common = (extra.len() - extra_before) as u64;
        *state.lp_iters += pair.iters;
        *state.sb_lp_iters += pair.iters;
        prog.iters = prog.iters.saturating_add(pair.iters);
        prog.probed_cands = prog.probed_cands.saturating_add(1);
        prog.resolved_cands = prog
            .resolved_cands
            .saturating_add(u64::from(pair_had_resolved_probe(&pair)));
        let econ = &mut state.telemetry.search.sb_economics;
        econ.candidates_probed = econ.candidates_probed.saturating_add(1);
        econ.bound_tightenings = econ.bound_tightenings.saturating_add(new_common);
        if pair.exhausted {
            let inc = count_exhausted_inconclusive(ctx, &pair);
            econ.inconclusive_probes = econ.inconclusive_probes.saturating_add(inc);
            break;
        }
        match apply_sb_eval(ctx, state, (j, fd), &pair, &mut extra, &mut best) {
            Err(dec) => {
                early = Some(dec);
                break;
            }
            Ok(true) => prog.streak = 0,
            Ok(false) => prog.streak += 1,
        }
    }
    state.sb_scratch.end_node_probes();
    if let Some(ref s) = snap {
        state.lp_solver.restore_probe_snapshot(s);
    }
    early.or_else(|| best_sb_to_decision(best, extra, BranchOrigin::StrongBranch))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::lp::VarStatus;
    use crate::paranoia::DebugSolution;
    use crate::problem::{ConstraintRow, RowSense, VarType, Variable};
    use crate::types::ExactLpDual;

    fn make_common_deduction_mip() -> (MipProblem, LpProblem) {
        let vars = vec![
            Variable {
                name: "x".to_string(),
                var_type: VarType::Integer,
                lb: 0.0,
                ub: 10.0,
                obj: 0.0,
            },
            Variable {
                name: "y".to_string(),
                var_type: VarType::Integer,
                lb: 0.0,
                ub: 20.0,
                obj: -1.0,
            },
        ];
        let rows = vec![
            ConstraintRow {
                name: "r1".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 7.0,
                cols: vec![ColIdx(1), ColIdx(0)],
                vals: vec![1.0, -1.0],
            },
            ConstraintRow {
                name: "r2".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 19.0,
                cols: vec![ColIdx(1), ColIdx(0)],
                vals: vec![1.0, 3.0],
            },
            ConstraintRow {
                name: "r3".to_string(),
                sense: RowSense::Ge,
                lhs: 6.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(1), ColIdx(0)],
                vals: vec![1.0, 1.0],
            },
            ConstraintRow {
                name: "r4".to_string(),
                sense: RowSense::Ge,
                lhs: 2.0,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(1), ColIdx(0)],
                vals: vec![1.0, -1.0],
            },
        ];
        let mip = MipProblem::new(
            "common_deduct".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        (mip, lp)
    }

    #[test]
    fn complementary_common_deduction_inherits_weaker_bound_and_passes_paranoia() {
        let (mip, lp) = make_common_deduction_mip();
        check_common_deduction(&mip, &lp);
    }

    #[test]
    fn unrelated_rows_do_not_disable_sibling_propagation() {
        let (mut mip, _) = make_common_deduction_mip();
        let mut inactive = mip.rows[0].clone();
        mip.vars.push(mip.vars[0].clone());
        mip.vars.push(mip.vars[1].clone());
        inactive.cols = vec![ColIdx(2), ColIdx(3)];
        mip.rows.resize(4097, inactive);
        let lp = LpProblem::from_mip(&mip, None, None);
        assert!(lp.num_rows > 4000);
        check_common_deduction(&mip, &lp);
    }

    fn check_common_deduction(mip: &MipProblem, lp: &LpProblem) {
        let n = lp.num_cols;
        let node_lb = vec![0.0; n];
        let node_ub = lp.col_ub.clone();
        let mut primal = vec![3.5, 10.0];
        primal.resize(n, 0.0);
        let basis = Basis {
            basic_vars: Vec::new(),
            var_status: vec![VarStatus::AT_LOWER; n],
            dse_weights: None,
        };
        let conflicts = ConflictPool::new(n);
        let obj_prop = ObjPropModel::build(lp, &node_lb, &node_ub);
        let ctx = SoundBranchCtx {
            base: BranchCtx {
                reduced: mip,
                node_lb: &node_lb,
                node_ub: &node_ub,
                primal: &primal,
                basis: &basis,
                int_vars: &[0, 1],
                conflicts: &conflicts,
                parent_min_obj: -12.0,
                primal_bound: None,
                min_obj_offset: 0.0,
                enable_strong_branching: true,
                depth: 0,
                nodes_processed: 0,
                seed: 42,
                threads: 1,
                budget: Budget::deterministic(None, None),
            },
            lp,
            obj_is_integral: true,
            obj_prop: &obj_prop,
            obj_cutoff: None,
            parent_cutoff_tightened: false,
        };
        let mut scratch = SbScratch::new(n, lp.num_rows);

        assert!(
            scratch
                .run_probe_fbbt(&ctx, (0, false, 3.0), true)
                .tightened()
        );
        assert!((scratch.down_lb[1] - 3.0).abs() < 1e-9);
        assert!((scratch.down_ub[1] - 10.0).abs() < 1e-9);

        assert!(
            scratch
                .run_probe_fbbt(&ctx, (0, true, 4.0), false)
                .tightened()
        );
        assert!((scratch.up_lb[1] - 6.0).abs() < 1e-9);
        assert!((scratch.up_ub[1] - 7.0).abs() < 1e-9);

        if n > 2 {
            assert_eq!(&scratch.down_ub[2..], &node_ub[2..]);
            return;
        }
        let mut common = Vec::new();
        scratch.collect_common_deductions(0, &node_lb, &node_ub, false, &mut common);
        let mut applied_lb = node_lb;
        let mut applied_ub = node_ub;
        for bc in &common {
            let c = bc.col as usize;
            if bc.is_lower {
                applied_lb[c] = applied_lb[c].max(bc.bound);
            } else {
                applied_ub[c] = applied_ub[c].min(bc.bound);
            }
        }
        assert!(
            (applied_lb[1] - 3.0).abs() < 1e-9,
            "got lb={}",
            applied_lb[1]
        );
        assert!(
            (applied_ub[1] - 10.0).abs() < 1e-9,
            "got ub={}",
            applied_ub[1]
        );

        let dbg = DebugSolution::new(vec![3.0, 10.0], 1e-6);
        dbg.check_reduced_bounds(&[0, 1], &applied_lb, &applied_ub, "common_deduction_test");
        let dbg_low = DebugSolution::new(vec![3.0, 3.0], 1e-6);
        dbg_low.check_reduced_bounds(&[0, 1], &applied_lb, &applied_ub, "common_deduction_low");
    }

    fn fake_lp_sol(status: LpStatus, obj_value: f64, safe_dual: Option<f64>) -> LpProbeOutcome {
        LpProbeOutcome {
            status,
            obj_value,
            safe_dual_bound: safe_dual.map(ExactLpDual),
            iters: 10,
        }
    }

    #[test]
    fn interrupted_probe_never_prunes_or_certifies_dual_bound() {
        let (mip, lp) = make_common_deduction_mip();
        let node_lb = vec![0.0, 0.0];
        let node_ub = vec![10.0, 20.0];
        let primal = vec![3.5, 10.0];
        let basis = Basis {
            basic_vars: Vec::new(),
            var_status: vec![VarStatus::AT_LOWER; 2],
            dse_weights: None,
        };
        let conflicts = ConflictPool::new(2);
        let obj_prop = ObjPropModel::build(&lp, &node_lb, &node_ub);
        let ctx = SoundBranchCtx {
            base: BranchCtx {
                reduced: &mip,
                node_lb: &node_lb,
                node_ub: &node_ub,
                primal: &primal,
                basis: &basis,
                int_vars: &[0, 1],
                conflicts: &conflicts,
                parent_min_obj: -12.0,
                primal_bound: Some(PrimalBound::Verified(-10.0)),
                min_obj_offset: 0.0,
                enable_strong_branching: true,
                depth: 1,
                nodes_processed: 0,
                seed: 42,
                threads: 1,
                budget: Budget::deterministic(None, None),
            },
            lp: &lp,
            obj_is_integral: true,
            obj_prop: &obj_prop,
            obj_cutoff: None,
            parent_cutoff_tightened: false,
        };

        let iter_lim = fake_lp_sol(LpStatus::IterationLimit, -5.0, Some(-5.0));
        let time_lim = fake_lp_sol(LpStatus::TimeLimit, -5.0, Some(-5.0));
        let num_err = fake_lp_sol(LpStatus::NumericalError, -5.0, Some(-5.0));
        let opt_below = fake_lp_sol(LpStatus::Optimal, -11.0, Some(-11.0));
        let opt_cutoff = fake_lp_sol(LpStatus::Optimal, -9.0, Some(-9.0));

        let pb = Some(PrimalBound::Verified(-10.0));
        for stopped in [&iter_lim, &time_lim, &num_err] {
            assert!(!is_probe_pruned(stopped, pb, 0.0, ObjSense::Minimize, true));
            assert!(certified_child_min_dual(stopped, ObjSense::Minimize, true).is_none());
        }
        assert!(is_probe_pruned(
            &opt_cutoff,
            pb,
            0.0,
            ObjSense::Minimize,
            true
        ));
        assert!(!is_probe_pruned(
            &opt_below,
            pb,
            0.0,
            ObjSense::Minimize,
            true
        ));
        assert_eq!(
            certified_child_min_dual(&opt_below, ObjSense::Minimize, true),
            Some(-11.0)
        );

        let mut pc = Pseudocosts::new(2);
        let mut pc_var = PseudocostVariance::new(2);
        let mut extra = Vec::new();
        let ok_probe = ProbePropResult::Feasible {
            tightened: false,
            cutoff_tightened: false,
            calls: 0,
            tightenings: 0,
        };
        let (eval, obs) = score_sb_pair(
            &ctx,
            &mut pc,
            &mut pc_var,
            (0, 0.5),
            (ok_probe, Some(&iter_lim)),
            (ok_probe, Some(&opt_below)),
            &mut extra,
        );
        assert!(
            matches!(eval, SbEval::Scored(_, None, Some(d)) if (d - (-11.0)).abs() < 1e-9),
            "IterationLimit probe must never prune or certify dual; Optimal child must certify -11.0"
        );
        assert_eq!(obs.pseudocost_updates, 1);
    }

    #[test]
    fn variance_aware_pseudocost_extends_reliability_only_for_high_variance_vars() {
        let mut pc = Pseudocosts::new(2);
        let mut pv = PseudocostVariance::new(2);

        let high_var_gains = [0.1, 100.0, 0.1, 100.0, 0.1, 100.0];
        for (i, &hv) in high_var_gains.iter().enumerate() {
            pc.record(0, BranchDir::Down, 10.0, 0.5);
            pv.record(0, BranchDir::Down, 10.0, 0.5);
            pc.record(0, BranchDir::Up, 10.0, 0.5);
            pv.record(0, BranchDir::Up, 10.0, 0.5);

            pc.record(1, BranchDir::Down, hv, 0.5);
            pv.record(1, BranchDir::Down, hv, 0.5);
            pc.record(1, BranchDir::Up, hv, 0.5);
            pv.record(1, BranchDir::Up, hv, 0.5);

            let cnt = (i + 1) as u32;
            if cnt == crate::search::types::STRONG_BRANCH_RELIABLE_CNT {
                assert!(!pv.is_unreliable(&pc, 0));
                assert!(pv.is_unreliable(&pc, 1));
            }
            if cnt == crate::search::types::STRONG_BRANCH_RELIABLE_CNT + 2 {
                assert!(!pv.is_unreliable(&pc, 1));
            }
        }
    }

    fn assert_untightened_probe_case(sense: RowSense, lhs: f64, rhs: f64, expected: (bool, bool)) {
        let (exp_d, exp_u) = expected;
        let vars = vec![
            Variable {
                name: "x".to_string(),
                var_type: VarType::Integer,
                lb: 0.0,
                ub: 10.0,
                obj: 0.0,
            },
            Variable {
                name: "y".to_string(),
                var_type: VarType::Integer,
                lb: 0.0,
                ub: 20.0,
                obj: -1.0,
            },
        ];
        let rows = vec![ConstraintRow {
            name: "r0".to_string(),
            sense,
            lhs,
            rhs,
            cols: vec![ColIdx(0), ColIdx(1)],
            vals: vec![1.0, 1.0],
        }];
        let mip = MipProblem::new(
            "no_tighten".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let lp = LpProblem::from_mip(&mip, None, None);
        let node_lb = vec![0.0, 0.0];
        let node_ub = vec![10.0, 20.0];
        let primal = vec![3.5, 10.0];
        let basis = Basis {
            basic_vars: Vec::new(),
            var_status: vec![VarStatus::AT_LOWER; 2],
            dse_weights: None,
        };
        let conflicts = ConflictPool::new(2);
        let obj_prop = ObjPropModel::build(&lp, &node_lb, &node_ub);
        let ctx = SoundBranchCtx {
            base: BranchCtx {
                reduced: &mip,
                node_lb: &node_lb,
                node_ub: &node_ub,
                primal: &primal,
                basis: &basis,
                int_vars: &[0, 1],
                conflicts: &conflicts,
                parent_min_obj: -12.0,
                primal_bound: None,
                min_obj_offset: 0.0,
                enable_strong_branching: true,
                depth: 0,
                nodes_processed: 0,
                seed: 42,
                threads: 1,
                budget: Budget::deterministic(None, None),
            },
            lp: &lp,
            obj_is_integral: true,
            obj_prop: &obj_prop,
            obj_cutoff: None,
            parent_cutoff_tightened: false,
        };
        let mut scratch = SbScratch::new(2, lp.num_rows);
        assert_eq!(
            scratch
                .run_probe_fbbt(&ctx, (0, false, 3.0), true)
                .tightened(),
            exp_d
        );
        assert_eq!(
            scratch
                .run_probe_fbbt(&ctx, (0, true, 4.0), false)
                .tightened(),
            exp_u
        );

        let mut full_scan = Vec::new();
        scratch.collect_common_deductions(0, &node_lb, &node_ub, false, &mut full_scan);
        assert!(full_scan.is_empty());

        let mut solver = DualSimplexSolver::new(&lp, false);
        let mut common_out = Vec::new();
        let pair = probe_candidate_pair(
            &mut solver,
            &mut scratch,
            (&ctx, None),
            0,
            |_| 0,
            &mut common_out,
        );
        assert!(pair.down_prop.is_feasible());
        assert!(pair.up_prop.is_feasible());
        assert!(common_out.is_empty());
    }

    #[test]
    fn untightened_probe_skips_common_deductions_without_losing_any() {
        assert_untightened_probe_case(RowSense::Le, f64::NEG_INFINITY, 100.0, (false, false));
        assert_untightened_probe_case(RowSense::Ge, 6.0, f64::INFINITY, (true, false));
    }

    #[test]
    fn strong_branch_economics_populates_deterministically_on_mip_solve() {
        use crate::solve::{SolveConfig, solve_mip};
        use crate::stats::SolveStatus;

        let profits = [
            -13.0, -11.0, -9.0, -8.0, -7.0, -6.0, -12.0, -10.0, -8.0, -7.0, -5.0, -4.0,
        ];
        let vars: Vec<Variable> = profits
            .iter()
            .enumerate()
            .map(|(i, &profit)| Variable {
                name: format!("x{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: profit,
            })
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "k1".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 11.0,
                cols: vec![0, 1, 2, 3, 4, 5].into_iter().map(ColIdx).collect(),
                vals: vec![7.0, 6.0, 5.0, 4.0, 4.0, 3.0],
            },
            ConstraintRow {
                name: "k2".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 11.0,
                cols: vec![6, 7, 8, 9, 10, 11].into_iter().map(ColIdx).collect(),
                vals: vec![7.0, 6.0, 5.0, 4.0, 3.0, 2.0],
            },
            ConstraintRow {
                name: "link1".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 9.0,
                cols: vec![0, 2, 4, 6, 8, 10].into_iter().map(ColIdx).collect(),
                vals: vec![5.0, 4.0, 3.0, 5.0, 4.0, 2.0],
            },
            ConstraintRow {
                name: "link2".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 9.0,
                cols: vec![1, 3, 5, 7, 9, 11].into_iter().map(ColIdx).collect(),
                vals: vec![5.0, 4.0, 3.0, 5.0, 4.0, 2.0],
            },
        ];
        let prob = MipProblem::new(
            "sb_econ_mip".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let toggles = crate::toggles::SolverToggles::from_disable_csv("cuts").unwrap_or_default();
        let cfg = SolveConfig {
            time_limit_s: 10.0,
            threads: 1,
            seed: 42,
            toggles,
            ..SolveConfig::default()
        };
        let out_a = solve_mip(&prob, &cfg);
        let out_b = solve_mip(&prob, &cfg);
        assert_eq!(out_a.stats.status, SolveStatus::Optimal);
        assert_eq!(out_b.stats.status, SolveStatus::Optimal);

        let econ_a = out_a.stats.telemetry.search.sb_economics;
        let econ_b = out_b.stats.telemetry.search.sb_economics;
        assert_eq!(econ_a, econ_b, "SB economics must be deterministic");
        assert!(out_a.stats.telemetry.search.strong_branch_calls >= 1);
        assert!(econ_a.work_units > 0, "expected positive SB work_units");
        assert!(
            econ_a.candidates_probed >= 1,
            "expected >= 1 SB candidate probed"
        );
        assert!(
            econ_a.pseudocost_updates + econ_a.certified_prunes >= 1,
            "expected SB observations or prunes"
        );
        assert!(
            econ_a.child_lp_work > 0,
            "expected SB child LP work to be tracked"
        );
        // Parallel SB must also remain deterministic across repeated runs.
        let par_cfg = SolveConfig { threads: 2, ..cfg };
        let par_a = solve_mip(&prob, &par_cfg);
        let par_b = solve_mip(&prob, &par_cfg);
        assert_eq!(par_a.stats.status, SolveStatus::Optimal);
        assert_eq!(par_a.stats.status, par_b.stats.status);
        assert_eq!(par_a.stats.nodes, par_b.stats.nodes);
        assert_eq!(par_a.stats.lp_iters, par_b.stats.lp_iters);
        assert_eq!(
            par_a.stats.telemetry.search.sb_economics,
            par_b.stats.telemetry.search.sb_economics
        );
    }

    #[test]
    fn slow_lp_sb_guard_bounds_slow_nodes_preserves_cheap_and_self_regulates() {
        let (mip, lp) = make_common_deduction_mip();
        let mut solver = DualSimplexSolver::new(&lp, true);
        let root_sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &LpConfig::default());
        assert_eq!(root_sol.status, LpStatus::Optimal);
        let primal = vec![2.5, 4.5];
        let conflicts = ConflictPool::new(2);
        let obj_prop = ObjPropModel::build(&lp, &lp.col_lb, &lp.col_ub);

        let make_ctx = |depth: u32| SoundBranchCtx {
            base: BranchCtx {
                reduced: &mip,
                node_lb: &lp.col_lb,
                node_ub: &lp.col_ub,
                primal: &primal,
                basis: &root_sol.basis,
                int_vars: &[0, 1],
                conflicts: &conflicts,
                parent_min_obj: root_sol.obj_value,
                primal_bound: None,
                min_obj_offset: 0.0,
                enable_strong_branching: true,
                depth,
                nodes_processed: 0,
                seed: 42,
                threads: 1,
                budget: Budget::deterministic(None, None),
            },
            lp: &lp,
            obj_is_integral: true,
            obj_prop: &obj_prop,
            obj_cutoff: None,
            parent_cutoff_tightened: false,
        };

        let run_case = |solver: &mut DualSimplexSolver,
                        depth: u32,
                        cands_probed: u64,
                        yield_events: u64,
                        sb_work: u64,
                        node_lp_work: u64|
         -> u64 {
            let mut sb_scratch = SbScratch::new(2, lp.num_rows);
            let mut pc = Pseudocosts::new(2);
            let mut pc_var = PseudocostVariance::new(2);
            let (mut lp_iters, mut sb_lp_iters) = (10_000u64, 2_000u64);
            let mut telemetry = SubsystemTelemetry::default();
            telemetry.search.sb_economics.candidates_probed = cands_probed;
            telemetry.search.sb_economics.bound_tightenings = yield_events;
            telemetry.search.sb_economics.work_units = sb_work;
            let mut profiler = ComponentProfiler::default();
            profiler.record_raw(ProfileComponent::NodeLp, 1, 0.0, node_lp_work);
            let _ = select_branching_decision(
                &make_ctx(depth),
                &mut SoundBranchMut {
                    lp_solver: solver,
                    sb_scratch: &mut sb_scratch,
                    pseudocosts: &mut pc,
                    pc_var: &mut pc_var,
                    lp_iters: &mut lp_iters,
                    sb_lp_iters: &mut sb_lp_iters,
                    telemetry: &mut telemetry,
                    profiler: &mut profiler,
                },
            );
            telemetry.search.strong_branch_calls
        };

        // 1) Below work grace: depth > 0 SB still executes even with slow probes.
        assert_eq!(run_case(&mut solver, 1, 5, 0, SB_SLOW_WORK_GRACE - 1, 0), 1);
        // 2) Cheap/medium-LP tree (avg work/cand < 1M): depth > 0 SB is untouched even at high share.
        assert_eq!(run_case(&mut solver, 1, 25, 0, 20_000_000, 1_000_000), 1);
        // 3) Slow-LP tree (>= 1M work/cand) with poor yield past grace and >20% share:
        //    depth > 0 skips SB, while root (depth == 0) preserves SB.
        assert_eq!(run_case(&mut solver, 1, 15, 0, 20_000_000, 10_000_000), 0);
        assert_eq!(run_case(&mut solver, 0, 15, 0, 20_000_000, 10_000_000), 1);
        // 4) High-yield slow-LP tree (>= 1 prune/tightening per candidate): SB is preserved.
        assert_eq!(run_case(&mut solver, 1, 15, 15, 20_000_000, 10_000_000), 1);
        // 5) Self-regulation: once node LP work catches up (<= 20% SB share), depth > 0 SB resumes.
        assert_eq!(run_case(&mut solver, 1, 15, 0, 20_000_000, 80_000_000), 1);
    }

    #[test]
    fn slow_lp_per_node_guard_throttles_and_stops_expensive_poor_probes() {
        assert_eq!(
            sb_probe_iter_limit(0, 2, 4_000_000),
            STRONG_BRANCH_ITER_LIMIT
        );
        assert_eq!(
            sb_probe_iter_limit(2, 2, 1_600_000),
            STRONG_BRANCH_ITER_LIMIT
        );
        assert_eq!(
            sb_probe_iter_limit(2, 2, 2_400_000),
            SB_THROTTLED_PROBE_LIMIT
        );

        let cheap_prog = SbNodeProgress {
            iters: 120,
            work: 1_600_000,
            probed_cands: 2,
            resolved_cands: 0,
            streak: 2,
            best_low_gain: true,
        };
        assert!(!sb_should_stop_node(2, cheap_prog));

        let slow_poor_prog = SbNodeProgress {
            iters: 120,
            work: 2_400_000,
            probed_cands: 2,
            resolved_cands: 0,
            streak: 1,
            best_low_gain: false,
        };
        assert!(sb_should_stop_node(2, slow_poor_prog));

        let slow_cap_prog = SbNodeProgress {
            iters: 60,
            work: SB_TREE_NODE_WORK_CAP,
            probed_cands: 1,
            resolved_cands: 1,
            streak: 0,
            best_low_gain: false,
        };
        assert!(sb_should_stop_node(2, slow_cap_prog));
        assert!(!sb_should_stop_node(0, slow_cap_prog));
    }

    #[test]
    fn select_branching_decision_ages_pseudocosts_deterministically_at_interval() {
        let (mip, lp) = make_common_deduction_mip();
        let mut solver = DualSimplexSolver::new(&lp, true);
        let root_sol = solver.solve_with_bounds(&lp.col_lb, &lp.col_ub, None, &LpConfig::default());
        assert_eq!(root_sol.status, LpStatus::Optimal);
        let primal = vec![2.5, 4.5];
        let conflicts = ConflictPool::new(2);
        let obj_prop = ObjPropModel::build(&lp, &lp.col_lb, &lp.col_ub);

        let mut pc = Pseudocosts::new(2);
        let mut pc_var = PseudocostVariance::new(2);
        for _ in 0..16 {
            pc.record(0, BranchDir::Down, 1.0, 0.5);
            pc.record(0, BranchDir::Up, 1.0, 0.5);
            pc.record(1, BranchDir::Down, 0.5, 0.5);
            pc.record(1, BranchDir::Up, 0.5, 0.5);
            pc_var.record(0, BranchDir::Down, 1.0, 0.5);
            pc_var.record(0, BranchDir::Up, 1.0, 0.5);
            pc_var.record(1, BranchDir::Down, 0.5, 0.5);
            pc_var.record(1, BranchDir::Up, 0.5, 0.5);
        }
        let mut sb_scratch = SbScratch::new(2, lp.num_rows);
        let (mut lp_iters, mut sb_lp_iters) = (1_000u64, 0u64);
        let mut telemetry = SubsystemTelemetry::default();
        let mut profiler = ComponentProfiler::default();

        for &(nodes_processed, expected_refresh) in &[
            (SB_PC_AGING_INTERVAL - 1, 0),
            (SB_PC_AGING_INTERVAL, SB_PC_AGING_INTERVAL),
        ] {
            let ctx = SoundBranchCtx {
                base: BranchCtx {
                    reduced: &mip,
                    node_lb: &lp.col_lb,
                    node_ub: &lp.col_ub,
                    primal: &primal,
                    basis: &root_sol.basis,
                    int_vars: &[0, 1],
                    conflicts: &conflicts,
                    parent_min_obj: root_sol.obj_value,
                    primal_bound: None,
                    min_obj_offset: 0.0,
                    enable_strong_branching: true,
                    depth: 1,
                    nodes_processed,
                    seed: 42,
                    threads: 1,
                    budget: Budget::deterministic(None, None),
                },
                lp: &lp,
                obj_is_integral: true,
                obj_prop: &obj_prop,
                obj_cutoff: None,
                parent_cutoff_tightened: false,
            };
            let _ = select_branching_decision(
                &ctx,
                &mut SoundBranchMut {
                    lp_solver: &mut solver,
                    sb_scratch: &mut sb_scratch,
                    pseudocosts: &mut pc,
                    pc_var: &mut pc_var,
                    lp_iters: &mut lp_iters,
                    sb_lp_iters: &mut sb_lp_iters,
                    telemetry: &mut telemetry,
                    profiler: &mut profiler,
                },
            );
            assert_eq!(pc.last_refresh_nodes(), expected_refresh);
            assert!((pc.avg_down(0) - 2.0).abs() < 1e-12);
            assert!(!pc_var.is_unreliable(&pc, 0));
            assert_eq!(telemetry.search.strong_branch_calls, 0);
        }
    }
}
