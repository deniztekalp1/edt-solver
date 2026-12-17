//! Sound reliability branching with pre-probe FBBT, weaker-bound common deductions,
//! certified child dual reuse, variance-aware pseudocosts, and deterministic serial/parallel SB.

use crate::budget::{Budget, Timer};
use crate::lp::{
    Basis, DualSimplexSolver, LpConfig, LpProbeOutcome, LpProblem, LpStatus, ProbeParentSnapshot,
};
use crate::problem::{MipProblem, ObjSense};
use crate::search::conflict::ConflictPool;
use crate::search::fbbt::{FbbtWork, ProbePropOutcome};
use crate::search::types::{
    BoundChange, BranchDir, Pseudocosts, gap_closed, round_min_dual, to_min_obj,
};
use crate::search::{
    ABS_GAP_TOL, BOUND_TOL, INT_TOL, STRONG_BRANCH_ITER_LIMIT, STRONG_BRANCH_MAX_CANDS,
    STRONG_BRANCH_RELIABLE_CNT,
};
use crate::stats::{LpTelemetry, SubsystemTelemetry};

const VARIANCE_REL_STD_THRESHOLD: f64 = 0.75;
const VARIANCE_EXTRA_REL_CNT: u32 = 2;

/// Legacy branching outcome kept compatible with `parallel.rs`.
#[allow(dead_code)]
pub(super) enum BranchChoice {
    Branch(usize),
    DomainFixed {
        var: usize,
        is_lower: bool,
        bound: f64,
    },
    Infeasible,
    AllIntegral,
}

/// Rich branching outcome carrying sound common deductions and certified child dual bounds.
pub(super) enum BranchDecision {
    Branch {
        var: usize,
        down_cert_dual: Option<f64>,
        up_cert_dual: Option<f64>,
        extra_deductions: Vec<BoundChange>,
    },
    DomainFixed {
        var: usize,
        is_lower: bool,
        bound: f64,
        from_cutoff: bool,
        cert_dual: Option<f64>,
        extra_deductions: Vec<BoundChange>,
    },
    Infeasible,
    AllIntegral,
}

/// Welford online variance companion to [`Pseudocosts`] (`[0] = Down`, `[1] = Up`).
#[derive(Debug, Clone)]
pub(super) struct PseudocostVariance {
    mean: [Vec<f64>; 2],
    m2: [Vec<f64>; 2],
    cnt: [Vec<u32>; 2],
}

impl PseudocostVariance {
    pub(super) fn new(num_cols: usize) -> Self {
        Self {
            mean: [vec![0.0; num_cols], vec![0.0; num_cols]],
            m2: [vec![0.0; num_cols], vec![0.0; num_cols]],
            cnt: [vec![0; num_cols], vec![0; num_cols]],
        }
    }

    pub(super) fn record(&mut self, col: usize, dir: BranchDir, gain: f64, frac: f64) {
        let d = usize::from(dir == BranchDir::Up);
        let unit_gain = (gain.max(0.0) / frac.max(1e-4)).min(1e9);
        let c = self.cnt[d][col].saturating_add(1);
        self.cnt[d][col] = c;
        let delta = unit_gain - self.mean[d][col];
        self.mean[d][col] += delta / f64::from(c);
        self.m2[d][col] += delta * (unit_gain - self.mean[d][col]);
    }

    pub(super) fn is_unreliable(&self, pc: &Pseudocosts, col: usize) -> bool {
        let max_cnt = STRONG_BRANCH_RELIABLE_CNT + VARIANCE_EXTRA_REL_CNT;
        pc.is_unreliable(col)
            || (0..2).any(|d| {
                let c = self.cnt[d][col];
                let mean = self.mean[d][col].abs().max(1e-6);
                c >= 2
                    && c < max_cnt
                    && (self.m2[d][col] / f64::from(c - 1)).max(0.0).sqrt()
                        > VARIANCE_REL_STD_THRESHOLD * mean
            })
    }
}

/// Reusable zero-per-probe-allocation scratch buffers for pre-probe FBBT and common deductions.
pub(super) struct SbScratch {
    down_lb: Vec<f64>,
    down_ub: Vec<f64>,
    up_lb: Vec<f64>,
    up_ub: Vec<f64>,
    fbbt: FbbtWork,
}

#[inline]
const fn mk_bc(col: usize, is_lower: bool, bound: f64) -> BoundChange {
    BoundChange {
        col: col as u32,
        is_lower,
        bound,
        from_rc_fix: false,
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
        }
    }

    fn run_probe_fbbt(
        &mut self,
        ctx: &SoundBranchCtx<'_>,
        branch: (usize, bool, f64),
        down: bool,
    ) -> ProbePropOutcome {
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
            return ProbePropOutcome::Infeasible;
        }
        self.fbbt.propagate_from_changes_synced(
            (ctx.base.reduced, ctx.lp),
            lb,
            ub,
            (ctx.base.node_lb, ctx.base.node_ub),
            &[mk_bc(var, is_lower, bound)],
            ctx.base.conflicts,
        )
    }

    /// Sound complementary-branch common deductions using the WEAKER shared bound:
    /// `common_lb = min(down_lb, up_lb)` and `common_ub = max(down_ub, up_ub)`.
    fn collect_common_deductions(
        &self,
        branch_var: usize,
        node_lb: &[f64],
        node_ub: &[f64],
        out: &mut Vec<BoundChange>,
    ) {
        for k in 0..node_lb.len() {
            if k == branch_var {
                continue;
            }
            let common_lb = self.down_lb[k].min(self.up_lb[k]);
            if common_lb.is_finite() && common_lb > node_lb[k] + 1e-7 * (1.0 + node_lb[k].abs()) {
                out.push(mk_bc(k, true, common_lb));
            }
            let common_ub = self.down_ub[k].max(self.up_ub[k]);
            if common_ub.is_finite() && common_ub < node_ub[k] - 1e-7 * (1.0 + node_ub[k].abs()) {
                out.push(mk_bc(k, false, common_ub));
            }
        }
    }
}

/// Bundled context for [`select_branching_var`] (kept compatible with `parallel.rs`).
pub(super) struct BranchCtx<'a> {
    pub(super) reduced: &'a MipProblem,
    pub(super) node_lb: &'a [f64],
    pub(super) node_ub: &'a [f64],
    pub(super) primal: &'a [f64],
    pub(super) basis: &'a Basis,
    pub(super) int_vars: &'a [usize],
    pub(super) conflicts: &'a ConflictPool,
    pub(super) parent_min_obj: f64,
    pub(super) inc_min_obj: Option<f64>,
    pub(super) enable_strong_branching: bool,
    pub(super) depth: u32,
    pub(super) seed: u64,
    pub(super) threads: usize,
    pub(super) budget: Budget,
}

#[allow(dead_code)]
pub(super) struct BranchMut<'a> {
    pub(super) lp_solver: &'a mut DualSimplexSolver,
    pub(super) sb_lb: &'a mut [f64],
    pub(super) sb_ub: &'a mut [f64],
    pub(super) pseudocosts: &'a mut Pseudocosts,
    pub(super) lp_iters: &'a mut u64,
    pub(super) sb_lp_iters: &'a mut u64,
    pub(super) telemetry: &'a mut SubsystemTelemetry,
}

/// Extended context for [`select_branching_decision`] with LP matrix & objective integrality.
pub(super) struct SoundBranchCtx<'a> {
    pub(super) base: BranchCtx<'a>,
    pub(super) lp: &'a LpProblem,
    pub(super) obj_is_integral: bool,
}

pub(super) struct SoundBranchMut<'a> {
    pub(super) lp_solver: &'a mut DualSimplexSolver,
    pub(super) sb_scratch: &'a mut SbScratch,
    pub(super) pseudocosts: &'a mut Pseudocosts,
    pub(super) pc_var: &'a mut PseudocostVariance,
    pub(super) lp_iters: &'a mut u64,
    pub(super) sb_lp_iters: &'a mut u64,
    pub(super) telemetry: &'a mut SubsystemTelemetry,
}

fn rank_fractional_vars(ctx: &BranchCtx<'_>, pc: &Pseudocosts) -> Vec<(usize, f64, f64)> {
    let mut fracs: Vec<(usize, f64, f64)> = Vec::new();
    let mut max_pscore = 0.0_f64;
    for &j in ctx.int_vars {
        let x = ctx.primal[j];
        let (f_down, f_up) = (x - x.floor(), x.ceil() - x);
        if f_down.min(f_up) > INT_TOL {
            let pscore = pc.product_score(j, f_down);
            max_pscore = max_pscore.max(pscore);
            fracs.push((j, f_down, pscore));
        }
    }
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

/// Fast pseudocost + VSIDS branching selection (used by `parallel.rs`).
pub(super) fn select_branching_var(ctx: &BranchCtx<'_>, state: &mut BranchMut<'_>) -> BranchChoice {
    let fracs = rank_fractional_vars(ctx, state.pseudocosts);
    fracs
        .first()
        .map_or(BranchChoice::AllIntegral, |&(j, _, _)| {
            BranchChoice::Branch(j)
        })
}

/// Selects the next branching decision with pre-probe FBBT, weaker-bound common deductions,
/// certified child dual reuse, and variance-aware pseudocost reliability.
pub(super) fn select_branching_decision(
    ctx: &SoundBranchCtx<'_>,
    state: &mut SoundBranchMut<'_>,
) -> BranchDecision {
    let fracs = rank_fractional_vars(&ctx.base, state.pseudocosts);
    if fracs.is_empty() {
        return BranchDecision::AllIntegral;
    }
    let can_sb = ctx.base.enable_strong_branching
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
            let (sb_t0, sb_before) = (Timer::start(), *state.sb_lp_iters);
            state.telemetry.search.strong_branch_calls += 1;
            let res = if ctx.base.threads > 1 && sb_cands.len() >= 2 {
                run_parallel_strong_branching(ctx, state, &sb_cands)
            } else {
                run_serial_strong_branching(ctx, state, &sb_cands)
            };
            state.telemetry.search.strong_branch_time_s += sb_t0.elapsed_s();
            state.telemetry.search.strong_branch_lp_iters +=
                state.sb_lp_iters.saturating_sub(sb_before);
            if let Some(decision) = res {
                return decision;
            }
        }
    }
    best_sb_to_decision(Some((fracs[0].0, 0.0, None, None)), Vec::new())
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
    inc_min_obj: Option<f64>,
    sense: ObjSense,
    obj_is_integral: bool,
) -> bool {
    sol.status == LpStatus::Infeasible
        || inc_min_obj.is_some_and(|inc| {
            certified_child_min_dual(sol, sense, obj_is_integral)
                .is_some_and(|db| gap_closed(inc, db))
        })
}

enum SbEval {
    Immediate(BranchDecision),
    Scored(f64, Option<f64>, Option<f64>),
}

fn score_sb_pair(
    ctx: &SoundBranchCtx<'_>,
    pc: &mut Pseudocosts,
    pc_var: &mut PseudocostVariance,
    cand: (usize, f64),
    down: (bool, Option<&LpProbeOutcome>),
    up: (bool, Option<&LpProbeOutcome>),
    extra: &mut Vec<BoundChange>,
) -> SbEval {
    let sense = ctx.base.reduced.obj_sense;
    let (int_obj, inc) = (ctx.obj_is_integral, ctx.base.inc_min_obj);
    let ((j, f_down), (d_ok, sol_d), (u_ok, sol_u)) = (cand, down, up);
    let d_infeas = !d_ok || sol_d.is_some_and(|s| s.status == LpStatus::Infeasible);
    let u_infeas = !u_ok || sol_u.is_some_and(|s| s.status == LpStatus::Infeasible);
    let d_pruned = d_infeas || sol_d.is_some_and(|s| is_probe_pruned(s, inc, sense, int_obj));
    let u_pruned = u_infeas || sol_u.is_some_and(|s| is_probe_pruned(s, inc, sense, int_obj));
    let d_cert = sol_d.and_then(|s| certified_child_min_dual(s, sense, int_obj));
    let u_cert = sol_u.and_then(|s| certified_child_min_dual(s, sense, int_obj));
    if d_pruned && u_pruned {
        return SbEval::Immediate(BranchDecision::Infeasible);
    }
    if d_pruned || u_pruned {
        let x = ctx.base.primal[j];
        return SbEval::Immediate(BranchDecision::DomainFixed {
            var: j,
            is_lower: d_pruned,
            bound: if d_pruned { x.ceil() } else { x.floor() },
            from_cutoff: if d_pruned { !d_infeas } else { !u_infeas },
            cert_dual: if d_pruned { u_cert } else { d_cert },
            extra_deductions: std::mem::take(extra),
        });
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
        }
    }
    let base = gd.max(1e-6) * gu.max(1e-6);
    let vsids = if base <= 1e-11 && ctx.base.conflicts.max_activity > 0.0 {
        1e-9 * ctx.base.conflicts.normalized_activity(j)
    } else {
        0.0
    };
    SbEval::Scored(base + vsids, d_cert, u_cert)
}

struct ProbePairOut {
    down_fbbt_ok: bool,
    up_fbbt_ok: bool,
    sol_d: Option<LpProbeOutcome>,
    sol_u: Option<LpProbeOutcome>,
    iters: u64,
    exhausted: bool,
}

fn probe_lp_cfg(ctx: &SoundBranchCtx<'_>, max_iters: u64) -> LpConfig {
    let eps = if ctx.obj_is_integral {
        0.999
    } else {
        ABS_GAP_TOL * 0.5
    };
    LpConfig {
        max_iters,
        time_limit_s: ctx.base.budget.lp_time_limit_s(f64::INFINITY),
        seed: ctx.base.seed,
        dual_obj_cutoff: ctx.base.inc_min_obj.map(|b| b - eps),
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
        sc.collect_common_deductions(col, ctx.base.node_lb, ctx.base.node_ub, common_out);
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
        down_fbbt_ok: d_ok,
        up_fbbt_ok: u_ok,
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
    let down = (p.down_fbbt_ok, p.sol_d.as_ref());
    let up = (p.up_fbbt_ok, p.sol_u.as_ref());
    match score_sb_pair(ctx, st.pseudocosts, st.pc_var, cand, down, up, extra) {
        SbEval::Immediate(dec) => Err(dec),
        SbEval::Scored(sc, dc, uc) if best.is_none_or(|(_, bs, _, _)| sc > bs) => {
            *best = Some((cand.0, sc, dc, uc));
            Ok(true)
        }
        SbEval::Scored(..) => Ok(false),
    }
}

fn best_sb_to_decision(best: BestSb, extra_deductions: Vec<BoundChange>) -> Option<BranchDecision> {
    let (var, _, down_cert_dual, up_cert_dual) = best?;
    Some(BranchDecision::Branch {
        var,
        down_cert_dual,
        up_cert_dual,
        extra_deductions,
    })
}

type WorkerSbChunk = (
    Vec<(usize, usize, f64, ProbePairOut, Vec<BoundChange>)>,
    LpTelemetry,
);

fn eval_sb_worker_bucket(
    bucket: Vec<(usize, usize, f64)>,
    base_solver_ref: &DualSimplexSolver,
    snap: Option<&ProbeParentSnapshot>,
    ctx: &SoundBranchCtx<'_>,
    worker_cap: Option<u64>,
) -> WorkerSbChunk {
    let mut w_solver = snap.map_or_else(
        || base_solver_ref.clone(),
        |_| base_solver_ref.clone_fresh_workspace(),
    );
    let lim = STRONG_BRANCH_ITER_LIMIT;
    let mut sc = SbScratch::new(ctx.lp.num_cols, ctx.lp.num_rows);
    let (mut used, mut out) = (0u64, Vec::with_capacity(bucket.len()));
    for (c_idx, col, fd) in bucket {
        let mut common = Vec::new();
        let pair = probe_candidate_pair(
            &mut w_solver,
            &mut sc,
            (ctx, snap),
            col,
            |spent| worker_cap.map_or(lim, |c| c.saturating_sub(used + spent).min(lim)),
            &mut common,
        );
        used = used.saturating_add(pair.iters);
        let done = pair.exhausted;
        out.push((c_idx, col, fd, pair, common));
        if done {
            break;
        }
    }
    (out, w_solver.take_telemetry())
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
            .map(|b| s.spawn(move || eval_sb_worker_bucket(b, base_ref, snap_ref, ctx, worker_cap)))
            .collect();
        for h in handles {
            if let Ok((mut chunk, tel)) = h.join() {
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
        if !pair.exhausted {
            extra.extend(common);
            if let Err(dec) = apply_sb_eval(ctx, state, (col, fd), &pair, &mut extra, &mut best) {
                return Some(dec);
            }
        }
    }
    best_sb_to_decision(best, extra)
}

fn run_serial_strong_branching(
    ctx: &SoundBranchCtx<'_>,
    state: &mut SoundBranchMut<'_>,
    sb_cands: &[(usize, f64)],
) -> Option<BranchDecision> {
    let node_cap = if ctx.base.depth == 0 { 800u64 } else { 360u64 };
    let snap = state.lp_solver.capture_probe_snapshot(ctx.base.basis);
    let (mut node_iters, mut streak) = (0u64, 0u32);
    let (mut extra, mut best, mut early) = (Vec::new(), None, None);
    for &(j, fd) in sb_cands {
        if node_iters >= node_cap || streak >= 4 {
            break;
        }
        let base_iters = *state.lp_iters;
        let lim = STRONG_BRANCH_ITER_LIMIT as usize;
        let pair = probe_candidate_pair(
            state.lp_solver,
            state.sb_scratch,
            (ctx, snap.as_ref()),
            j,
            |spent| ctx.base.budget.remaining_lp_iters(base_iters + spent, lim) as u64,
            &mut extra,
        );
        *state.lp_iters += pair.iters;
        *state.sb_lp_iters += pair.iters;
        node_iters += pair.iters;
        if pair.exhausted {
            break;
        }
        match apply_sb_eval(ctx, state, (j, fd), &pair, &mut extra, &mut best) {
            Err(dec) => {
                early = Some(dec);
                break;
            }
            Ok(true) => streak = 0,
            Ok(false) => streak += 1,
        }
    }
    if let Some(ref s) = snap {
        state.lp_solver.restore_probe_snapshot(s);
    }
    early.or_else(|| best_sb_to_decision(best, extra))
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
            var_status: vec![VarStatus::AtLower; n],
            dse_weights: None,
        };
        let conflicts = ConflictPool::new(n);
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
                inc_min_obj: None,
                enable_strong_branching: true,
                depth: 0,
                seed: 42,
                threads: 1,
                budget: Budget::deterministic(None, None),
            },
            lp,
            obj_is_integral: true,
        };
        let mut scratch = SbScratch::new(n, lp.num_rows);

        assert_eq!(
            scratch.run_probe_fbbt(&ctx, (0, false, 3.0), true),
            ProbePropOutcome::Feasible { tightened: true }
        );
        assert!((scratch.down_lb[1] - 3.0).abs() < 1e-9);
        assert!((scratch.down_ub[1] - 10.0).abs() < 1e-9);

        assert_eq!(
            scratch.run_probe_fbbt(&ctx, (0, true, 4.0), false),
            ProbePropOutcome::Feasible { tightened: true }
        );
        assert!((scratch.up_lb[1] - 6.0).abs() < 1e-9);
        assert!((scratch.up_ub[1] - 7.0).abs() < 1e-9);

        if n > 2 {
            assert_eq!(&scratch.down_ub[2..], &node_ub[2..]);
            return;
        }
        let mut common = Vec::new();
        scratch.collect_common_deductions(0, &node_lb, &node_ub, &mut common);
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
            var_status: vec![VarStatus::AtLower; 2],
            dse_weights: None,
        };
        let conflicts = ConflictPool::new(2);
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
                inc_min_obj: Some(-10.0),
                enable_strong_branching: true,
                depth: 1,
                seed: 42,
                threads: 1,
                budget: Budget::deterministic(None, None),
            },
            lp: &lp,
            obj_is_integral: true,
        };

        let iter_lim = fake_lp_sol(LpStatus::IterationLimit, -5.0, Some(-5.0));
        let time_lim = fake_lp_sol(LpStatus::TimeLimit, -5.0, Some(-5.0));
        let num_err = fake_lp_sol(LpStatus::NumericalError, -5.0, Some(-5.0));
        let opt_below = fake_lp_sol(LpStatus::Optimal, -11.0, Some(-11.0));
        let opt_cutoff = fake_lp_sol(LpStatus::Optimal, -9.0, Some(-9.0));

        assert!(!is_probe_pruned(
            &iter_lim,
            Some(-10.0),
            ObjSense::Minimize,
            true
        ));
        assert!(!is_probe_pruned(
            &time_lim,
            Some(-10.0),
            ObjSense::Minimize,
            true
        ));
        assert!(!is_probe_pruned(
            &num_err,
            Some(-10.0),
            ObjSense::Minimize,
            true
        ));
        assert!(certified_child_min_dual(&iter_lim, ObjSense::Minimize, true).is_none());
        assert!(certified_child_min_dual(&time_lim, ObjSense::Minimize, true).is_none());
        assert!(certified_child_min_dual(&num_err, ObjSense::Minimize, true).is_none());

        assert!(is_probe_pruned(
            &opt_cutoff,
            Some(-10.0),
            ObjSense::Minimize,
            true
        ));
        assert!(!is_probe_pruned(
            &opt_below,
            Some(-10.0),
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
        let eval = score_sb_pair(
            &ctx,
            &mut pc,
            &mut pc_var,
            (0, 0.5),
            (true, Some(&iter_lim)),
            (true, Some(&opt_below)),
            &mut extra,
        );
        assert!(
            matches!(eval, SbEval::Scored(_, None, Some(d)) if (d - (-11.0)).abs() < 1e-9),
            "IterationLimit probe must never prune or certify dual; Optimal child must certify -11.0"
        );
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
            if cnt == STRONG_BRANCH_RELIABLE_CNT {
                assert!(!pv.is_unreliable(&pc, 0));
                assert!(pv.is_unreliable(&pc, 1));
            }
            if cnt == STRONG_BRANCH_RELIABLE_CNT + VARIANCE_EXTRA_REL_CNT {
                assert!(!pv.is_unreliable(&pc, 1));
            }
        }
    }

    fn assert_untightened_probe_case(
        sense: RowSense,
        lhs: f64,
        rhs: f64,
        exp_d: ProbePropOutcome,
        exp_u: ProbePropOutcome,
    ) {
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
            var_status: vec![VarStatus::AtLower; 2],
            dse_weights: None,
        };
        let conflicts = ConflictPool::new(2);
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
                inc_min_obj: None,
                enable_strong_branching: true,
                depth: 0,
                seed: 42,
                threads: 1,
                budget: Budget::deterministic(None, None),
            },
            lp: &lp,
            obj_is_integral: true,
        };
        let mut scratch = SbScratch::new(2, lp.num_rows);
        assert_eq!(scratch.run_probe_fbbt(&ctx, (0, false, 3.0), true), exp_d);
        assert_eq!(scratch.run_probe_fbbt(&ctx, (0, true, 4.0), false), exp_u);

        let mut full_scan = Vec::new();
        scratch.collect_common_deductions(0, &node_lb, &node_ub, &mut full_scan);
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
        assert!(pair.down_fbbt_ok);
        assert!(pair.up_fbbt_ok);
        assert!(common_out.is_empty());
    }

    #[test]
    fn untightened_probe_skips_common_deductions_without_losing_any() {
        assert_untightened_probe_case(
            RowSense::Le,
            f64::NEG_INFINITY,
            100.0,
            ProbePropOutcome::Feasible { tightened: false },
            ProbePropOutcome::Feasible { tightened: false },
        );
        assert_untightened_probe_case(
            RowSense::Ge,
            6.0,
            f64::INFINITY,
            ProbePropOutcome::Feasible { tightened: true },
            ProbePropOutcome::Feasible { tightened: false },
        );
    }
}
