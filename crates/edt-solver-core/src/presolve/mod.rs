//! Sound MILP presolve reductions with live `--features paranoia` verification.
//!
//! Implemented reductions:
//! 1. Integrality domain tightening (`ceil(lb)`, `floor(ub)`).
//! 2. Iterative Feasibility-Based Bound Tightening (FBBT) & redundant row elimination.
//! 3. Binary coefficient tightening on one-sided constraints.
//! 4. Strict dual-locking / zero-column variable fixing & parallel row merging.
//! 5. Exact 2-variable equality, singleton-column, and implied-free substitutions.
//! 6. Unbounded GF(2) parity presolve and budgeted deterministic binary probing.

mod aggregator;
mod block_proj;
mod block_proj_enum;
mod bound_side;
mod clique_strengthen;
mod cliques;
mod disj_simplify;
mod dom_cols;
mod fbbt;
mod implications;
mod integer_div;
mod locks;
mod paired_probe;
mod postsolve;
mod probe_engine;
mod probing;
mod probing_sp;
mod row_agg;
mod row_enum;
mod state;
mod substitutions;

use crate::budget::{Budget, Timer};
use crate::paranoia::DebugSolution;
use crate::presolve::state::{PassResult, PresolveState};
use crate::problem::MipProblem;
use crate::row_activity::{BOUND_TOL, INT_ROUND_TOL, MAX_FINITE_BOUND};
use crate::stats::PresolvePassStats;
use crate::toggles::{Component, SolverToggles};
use std::collections::BTreeMap;
use std::sync::Arc;

const FEAS_TOL: f64 = 1e-6;
const MAX_PRESOLVE_ROUNDS: usize = 256;
const MAX_FAST_SWEEPS_PER_ROUND: usize = 32;
const MAX_PROBE_VARS: usize = 2_048;
const MAX_PROBE_ROW_POPS: usize = 200_000;
const MAX_PROBING_CONFLICTS: usize = 4_000;
const MAX_EXPORTED_BINARY_CONFLICTS: usize = 4_096;
const MAX_PROBING_ROUNDS: u8 = 32;

/// Result status of presolve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresolveStatus {
    /// Problem reduced cleanly and still requires solving.
    Reduced,
    /// Problem proven infeasible during presolve.
    Infeasible,
    /// All variables fixed and verified feasible during presolve.
    Solved,
}

/// Statistics collected during presolve.
#[derive(Debug, Clone, Default)]
pub struct PresolveStats {
    pub rounds: usize,
    pub bounds_tightened: usize,
    pub coeffs_tightened: usize,
    pub vars_fixed: usize,
    pub vars_substituted: usize,
    pub rows_removed: usize,
    pub probing_fixings: usize,
    pub passes: BTreeMap<String, PresolvePassStats>,
}

pub use crate::presolve::block_proj::{
    BlockEnumResult, BlockProjMetrics, BlockProjOutcome, BlockProjStep, BlockProjectionCertData,
    BlockProjectionConfig, CheckedPriceBound, CompleteBlockTable, IncompleteConfigPool,
    ProjectedConfig, compute_checked_price_bound, enumerate_block_complete, project_small_blocks,
};
pub use crate::presolve::postsolve::{
    BlockProjectionOp, BlockWitnessTable, LinearSub, PostsolveError, PostsolveOp, PresolveMap,
    RowAggKind, RowAggregationOp,
};
pub use crate::presolve::row_agg::{
    RowAggModes, RowAggStep, aggregate_interchangeable_rows_once,
    aggregate_interchangeable_rows_once_forced_collision,
    aggregate_interchangeable_rows_with_modes,
    aggregate_interchangeable_rows_with_modes_forced_collision,
};

/// Discriminated view of a [`PresolveOutput`]'s logical result.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PresolveOutcome<'a> {
    /// Problem proven infeasible during presolve.
    Infeasible,
    /// All variables fixed to a verified original-space feasible solution.
    Solved(&'a [f64]),
    /// Problem reduced and still requires search.
    Reduced,
}

pub(super) type BinaryConflict = (usize, bool, usize, bool);

/// Output of `presolve_mip`.
#[derive(Debug, Clone)]
pub struct PresolveOutput {
    pub status: PresolveStatus,
    pub reduced: MipProblem,
    pub map: PresolveMap,
    pub stats: PresolveStats,
    /// If `status == PresolveStatus::Solved`, holds the verified original-space solution.
    pub fixed_solution: Option<Vec<f64>>,
    /// Tightened original-space lower bounds (useful for box dual bounds or debugging).
    pub orig_lb: Vec<f64>,
    /// Tightened original-space upper bounds.
    pub orig_ub: Vec<f64>,
    /// Globally valid 2-literal binary conflicts `(c0, v0, c1, v1)` (in reduced variable indices)
    /// meaning `!(x[c0] == v0 && x[c1] == v1)`, exported from probing, implications, and cliques.
    pub binary_conflicts: Vec<BinaryConflict>,
    /// Transformed debug witness (when a `--debug-solution` was provided), valid on `reduced`.
    pub debug_sol: Option<DebugSolution>,
    pub block_proj_cert: Option<Arc<BlockProjectionCertData>>,
}

impl PresolveOutput {
    pub(super) fn build(
        status: PresolveStatus,
        model: (MipProblem, PresolveMap),
        stats: PresolveStats,
        orig_bounds: (Vec<f64>, Vec<f64>),
        payload: (Option<Vec<f64>>, Vec<BinaryConflict>),
        debug_sol: Option<DebugSolution>,
    ) -> Self {
        Self {
            status,
            reduced: model.0,
            map: model.1,
            stats,
            fixed_solution: payload.0,
            orig_lb: orig_bounds.0,
            orig_ub: orig_bounds.1,
            binary_conflicts: payload.1,
            debug_sol,
            block_proj_cert: None,
        }
    }

    /// Returns the discriminated presolve outcome, pairing `PresolveStatus::Solved`
    /// with its verified original-space solution slice.
    #[must_use]
    pub fn outcome(&self) -> PresolveOutcome<'_> {
        match (self.status, self.fixed_solution.as_deref()) {
            (PresolveStatus::Infeasible, _) => PresolveOutcome::Infeasible,
            (PresolveStatus::Solved, Some(vals)) => PresolveOutcome::Solved(vals),
            (PresolveStatus::Solved, None) | (PresolveStatus::Reduced, _) => {
                PresolveOutcome::Reduced
            }
        }
    }
}

/// Runs sound presolve reductions on `problem`.
#[must_use]
pub fn presolve_mip(problem: &MipProblem, debug_sol: Option<&DebugSolution>) -> PresolveOutput {
    presolve_mip_with_options(
        problem,
        debug_sol,
        Budget::unbounded(),
        &SolverToggles::default(),
    )
}

/// Runs sound presolve reductions on `problem`, stopping cleanly if `budget` expires.
#[must_use]
pub fn presolve_mip_with_budget(
    problem: &MipProblem,
    debug_sol: Option<&DebugSolution>,
    budget: Budget,
) -> PresolveOutput {
    presolve_mip_with_options(problem, debug_sol, budget, &SolverToggles::default())
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
enum PassId {
    Fbbt = 0,
    DualLock,
    ParRows,
    BinForce,
    TwoVar,
    SingCol,
    SingIneq,
    DblIneq,
    ImpFree,
    ImplGcd,
    IntDiv,
    DualAgg,
    SingleLock,
    RowEnum,
}

const PASS_NAMES: [&str; 14] = [
    "fbbt_coeff",
    "dual_locking",
    "parallel_rows",
    "bin_force_eq",
    "two_var_sub",
    "singleton_col",
    "singleton_ineq",
    "doubleton_ineq",
    "implied_free",
    "impl_int_gcd",
    "integer_div",
    "vub_dual_agg",
    "single_lock_eq",
    "row_enum",
];

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
enum SigPass {
    Slow = 0,
    ParCols,
    Dom,
    Impl,
    Clique,
    CliqueStrengthen,
    DisjSimplify,
    PairedProbe,
    IntDivSubsys,
    Sparsify,
    SpProbe,
}

#[derive(Clone, Copy)]
enum SigKind {
    State,
    ColStruct,
    Dom,
    Sparsify,
    Clique,
}

fn state_sig_of(st: &PresolveState<'_>, kind: SigKind) -> [usize; 4] {
    let s = &st.stats;
    match kind {
        SigKind::State => [
            s.bounds_tightened,
            s.vars_substituted,
            s.rows_removed,
            st.row_cols.len(),
        ],
        SigKind::ColStruct => [s.rows_removed, s.vars_substituted, s.coeffs_tightened, 0],
        SigKind::Dom => [s.bounds_tightened, s.rows_removed, s.vars_substituted, 0],
        SigKind::Sparsify => [s.rows_removed, s.vars_substituted, 0, 0],
        SigKind::Clique => [
            s.bounds_tightened,
            s.vars_substituted,
            s.rows_removed,
            st.orig_conflicts.len(),
        ],
    }
}

#[inline]
fn nnz_delta(before: usize, after: usize) -> i64 {
    i64::try_from(after)
        .unwrap_or(i64::MAX)
        .saturating_sub(i64::try_from(before).unwrap_or(i64::MAX))
}

struct NnzTrack {
    cur_nnz: usize,
    fixed_cnt: usize,
    dirty: bool,
}

impl NnzTrack {
    fn flush_if_dirty(&mut self, st: &mut PresolveState<'_>, attr_pass: &str) {
        if !self.dirty {
            return;
        }
        let (nnz0, nnz1) = (self.cur_nnz, st.active_nnz());
        (self.cur_nnz, self.fixed_cnt, self.dirty) = (nnz1, count_fixed_unsub(st), false);
        let delta = nnz_delta(nnz0, nnz1);
        if delta != 0 {
            st.stats
                .passes
                .entry(attr_pass.to_string())
                .or_default()
                .nnz_delta += delta;
        }
    }
}

fn count_fixed_unsub(st: &PresolveState<'_>) -> usize {
    (0..st.num_vars())
        .filter(|&j| !st.substituted[j] && st.is_fixed(j))
        .count()
}

#[derive(Clone, Copy, Default)]
struct PassGate {
    last_sig: Option<usize>,
    empty_streak: u16,
}

impl PassGate {
    fn should_run(&self, cur_prog: usize, cur_nnz: usize, scale: usize, force: bool) -> bool {
        let Some(prev) = self.last_sig else {
            return true;
        };
        cur_prog != prev
            && (force
                || cur_nnz <= 50_000
                || self.empty_streak == 0
                || cur_prog.saturating_sub(prev)
                    >= (scale / 250)
                        .clamp(16, 256)
                        .saturating_mul(usize::from(self.empty_streak.min(4))))
    }

    fn record(&mut self, new_prog: usize, changed: bool) {
        self.last_sig = Some(new_prog);
        self.empty_streak = if changed {
            0
        } else {
            self.empty_streak.saturating_add(1)
        };
    }
}

#[derive(Clone, Copy, Default)]
struct SigSlot {
    last: Option<[usize; 4]>,
    runs: u8,
}

impl SigSlot {
    fn should_rerun_heavy(
        &self,
        cur: [usize; 4],
        cur_nnz: usize,
        scale: usize,
        force: bool,
    ) -> bool {
        let Some(prev) = self.last else { return true };
        cur != prev
            && (force
                || cur_nnz <= 80_000
                || (0..4)
                    .map(|k| cur[k].saturating_sub(prev[k]))
                    .sum::<usize>()
                    >= (scale / 100).max(64))
    }
}

struct RoundTrack {
    nnz: NnzTrack,
    scale: usize,
    gates: [PassGate; 14],
    sigs: [SigSlot; 11],
    gf2_done: bool,
    probe_cursor: usize,
    probing_rounds: u8,
    probing_empty_rounds: u8,
}

impl RoundTrack {
    fn new(st: &PresolveState<'_>, scale: usize) -> Self {
        Self {
            nnz: NnzTrack {
                cur_nnz: st.active_nnz(),
                fixed_cnt: count_fixed_unsub(st),
                dirty: false,
            },
            scale,
            gates: [PassGate::default(); 14],
            sigs: [SigSlot::default(); 11],
            gf2_done: false,
            probe_cursor: 0,
            probing_rounds: 0,
            probing_empty_rounds: 0,
        }
    }

    fn has_pending_gated(&self, st: &PresolveState<'_>) -> bool {
        let (p, cs) = (progress_sig(st), state_sig_of(st, SigKind::Clique));
        let pend =
            |id: SigPass, cur: [usize; 4]| self.sigs[id as usize].last.is_some_and(|v| v != cur);
        self.gates
            .iter()
            .any(|g| g.last_sig.is_some_and(|prev| prev != p))
            || pend(SigPass::ParCols, state_sig_of(st, SigKind::ColStruct))
            || pend(SigPass::Dom, state_sig_of(st, SigKind::Dom))
            || pend(SigPass::Impl, cs)
            || pend(SigPass::Clique, cs)
            || (self.sigs[SigPass::CliqueStrengthen as usize].runs < 3
                && pend(SigPass::CliqueStrengthen, cs))
    }

    fn should_run(&self, id: PassId, st: &PresolveState<'_>, force: bool) -> bool {
        self.gates[id as usize].should_run(progress_sig(st), self.nnz.cur_nnz, self.scale, force)
    }

    fn run_res(
        &mut self,
        st: &mut PresolveState<'_>,
        name: &str,
        f: impl FnOnce(&mut PresolveState<'_>) -> PassResult,
    ) -> PassResult {
        run_timed_pass(st, name, &mut self.nnz, |r| *r == PassResult::Changed, f)
    }

    fn gated_pass(
        &mut self,
        st: &mut PresolveState<'_>,
        id: PassId,
        force: bool,
        f: impl FnOnce(&mut PresolveState<'_>) -> PassResult,
    ) -> PassResult {
        if !self.should_run(id, st, force) {
            return PassResult::Unchanged;
        }
        let r = self.run_res(st, PASS_NAMES[id as usize], f);
        self.gates[id as usize].record(progress_sig(st), r == PassResult::Changed);
        r
    }

    fn gated_bool(
        &mut self,
        st: &mut PresolveState<'_>,
        id: PassId,
        force: bool,
        f: impl FnOnce(&mut PresolveState<'_>) -> bool,
    ) -> bool {
        self.gated_pass(st, id, force, |s| PassResult::from_bool(f(s))) == PassResult::Changed
    }
}

#[inline]
fn progress_sig(st: &PresolveState<'_>) -> usize {
    let s = &st.stats;
    s.bounds_tightened
        + s.coeffs_tightened
        + s.vars_substituted
        + s.rows_removed
        + st.orig_conflicts.len()
}

fn run_timed_pass<T>(
    st: &mut PresolveState<'_>,
    name: &str,
    nnz: &mut NnzTrack,
    did_change: impl Fn(&T) -> bool,
    f: impl FnOnce(&mut PresolveState<'_>) -> T,
) -> T {
    let (b0, c0, s0, r0, nnz0) = (
        st.stats.bounds_tightened,
        st.stats.coeffs_tightened,
        st.stats.vars_substituted,
        st.stats.rows_removed,
        nnz.cur_nnz,
    );
    crate::work::add((nnz0 + st.active_rows.len() + st.num_vars()).max(1) as u64);
    let t0 = Timer::start();
    let res = f(st);
    let dt = t0.elapsed_s();
    let nnz1 = if did_change(&res) {
        let structural = st.stats.rows_removed != r0 || st.stats.vars_substituted != s0;
        let bounds_only = !structural && st.stats.bounds_tightened != b0;
        update_nnz_after_pass(st, name, nnz, (structural, bounds_only))
    } else {
        nnz0
    };
    let entry = st.stats.passes.entry(name.to_string()).or_default();
    entry.calls += 1;
    entry.bounds_tightened += st.stats.bounds_tightened.saturating_sub(b0) as u64;
    entry.coeffs_tightened += st.stats.coeffs_tightened.saturating_sub(c0) as u64;
    entry.vars_substituted += st.stats.vars_substituted.saturating_sub(s0) as u64;
    entry.rows_removed += st.stats.rows_removed.saturating_sub(r0) as u64;
    entry.nnz_delta += nnz_delta(nnz0, nnz1);
    entry.time_s += dt;
    res
}

fn update_nnz_after_pass(
    st: &PresolveState<'_>,
    name: &str,
    nnz: &mut NnzTrack,
    change: (bool, bool),
) -> usize {
    let (structural, bounds_only) = change;
    if nnz.cur_nnz > 50_000 && matches!(name, "fbbt_coeff" | "dual_locking") {
        nnz.dirty |= structural || bounds_only;
        return nnz.cur_nnz;
    }
    let row_edit = matches!(
        name,
        "sparsify"
            | "gf2"
            | "integer_div"
            | "implications"
            | "disj_simplify"
            | "row_enum"
            | "cliques"
            | "clique_strengthen"
            | "probing"
            | "paired_probe"
    );
    let need_scan = if structural {
        nnz.fixed_cnt = count_fixed_unsub(st);
        true
    } else if bounds_only {
        let new_fixed = count_fixed_unsub(st);
        let changed = new_fixed != nnz.fixed_cnt;
        nnz.fixed_cnt = new_fixed;
        changed || row_edit
    } else {
        row_edit
    };
    if need_scan {
        (nnz.cur_nnz, nnz.dirty) = (st.active_nnz(), false);
    }
    nnz.cur_nnz
}

fn run_heavy_pass(
    st: &mut PresolveState<'_>,
    sig_id: SigPass,
    budget: Budget,
    toggles: &SolverToggles,
    track: &mut RoundTrack,
    force: bool,
) -> PassResult {
    use Component as C;
    use SigKind as K;
    use SigPass as S;
    type PassFn = fn(&mut PresolveState<'_>, Budget) -> PassResult;
    let (comp, name, kind, max_runs, heavy, func): (C, &str, K, u8, bool, PassFn) = match sig_id {
        S::ParCols => (
            C::ParallelCols,
            "parallel_cols",
            K::ColStruct,
            u8::MAX,
            true,
            |s, b| PassResult::from_bool(aggregator::eliminate_parallel_cols(s, b)),
        ),
        S::DisjSimplify => (
            C::DisjSimplify,
            "disj_simplify",
            K::State,
            2,
            false,
            disj_simplify::run_disj_simplify_presolve,
        ),
        S::Dom => (
            C::DomCols,
            "dom_cols",
            K::Dom,
            u8::MAX,
            true,
            dom_cols::run_dominated_rows_and_cols,
        ),
        S::Sparsify => (
            C::Sparsify,
            "sparsify",
            K::Sparsify,
            3,
            false,
            fbbt::run_sparsify,
        ),
        S::Impl => (
            C::Implications,
            "implications",
            K::Clique,
            u8::MAX,
            true,
            implications::run_implication_presolve,
        ),
        S::Clique => (
            C::Cliques,
            "cliques",
            K::Clique,
            u8::MAX,
            true,
            cliques::run_clique_presolve,
        ),
        S::CliqueStrengthen => (
            C::CliqueStrengthen,
            "clique_strengthen",
            K::Clique,
            3,
            true,
            clique_strengthen::run_clique_strengthen_presolve,
        ),
        S::PairedProbe => (
            C::PairedProbe,
            "paired_probe",
            K::State,
            2,
            false,
            paired_probe::run_paired_binary_probing,
        ),
        S::Slow | S::IntDivSubsys | S::SpProbe => return PassResult::Unchanged,
    };
    if !toggles.is_enabled(comp) || budget.is_time_exceeded() {
        return PassResult::Unchanged;
    }
    let (cur, slot) = (state_sig_of(st, kind), track.sigs[sig_id as usize]);
    let allowed = slot.runs < max_runs
        && if heavy {
            slot.should_rerun_heavy(cur, track.nnz.cur_nnz, track.scale, force)
        } else {
            slot.last != Some(cur)
        };
    if !allowed {
        return PassResult::Unchanged;
    }
    if max_runs < u8::MAX {
        track.sigs[sig_id as usize].runs += 1;
    }
    let r = track.run_res(st, name, |s| func(s, budget));
    track.sigs[sig_id as usize].last = Some(state_sig_of(st, kind));
    r
}

fn run_presolve_fast_loop(
    st: &mut PresolveState<'_>,
    round: usize,
    budget: Budget,
    toggles: &SolverToggles,
    track: &mut RoundTrack,
    force: bool,
) -> Option<bool> {
    let primal_only = toggles.is_primal_only_presolve();
    let max_sweeps = if round == 0 {
        1
    } else {
        MAX_FAST_SWEEPS_PER_ROUND
    };
    let (mut fast_converged, mut col_rows_cache, mut dirty_seed, mut was_fixed) =
        (false, None, None::<Vec<usize>>, Vec::new());

    for sweep in 0..max_sweeps {
        let (fbbt_res, fbbt_conv) = if dirty_seed.is_some()
            || sweep > 0
            || track.should_run(PassId::Fbbt, st, force)
        {
            let res = run_timed_pass(
                st,
                PASS_NAMES[PassId::Fbbt as usize],
                &mut track.nnz,
                |(r, _)| *r == PassResult::Changed,
                |s| match dirty_seed.take() {
                    Some(seed) => fbbt::run_fbbt_dirty_seed(s, budget, &seed, &mut col_rows_cache),
                    None => fbbt::run_fbbt_and_coeff_tightening(s, budget, &mut col_rows_cache),
                },
            );
            track.gates[PassId::Fbbt as usize]
                .record(progress_sig(st), res.0 == PassResult::Changed);
            res
        } else {
            (PassResult::Unchanged, true)
        };
        let mut sweep_changed = false;
        if !fbbt_res.fold(&mut sweep_changed) {
            return None;
        }
        if budget.is_time_exceeded() {
            break;
        }

        let dual_changed = if !primal_only && track.should_run(PassId::DualLock, st, force) {
            let track_seed = fbbt_conv && sweep + 1 < max_sweeps;
            if track_seed {
                was_fixed.resize(st.num_vars(), false);
                for (j, slot) in was_fixed.iter_mut().enumerate() {
                    *slot = st.is_fixed(j);
                }
            }
            let dc = track.gated_bool(st, PassId::DualLock, true, |s| {
                locks::apply_dual_locking(s, budget)
            });
            if dc && track_seed {
                dirty_seed = Some(
                    (0..was_fixed.len())
                        .filter(|&j| !was_fixed[j] && st.is_fixed(j))
                        .collect(),
                );
            }
            dc
        } else {
            false
        };
        sweep_changed |= dual_changed;
        if budget.is_time_exceeded() {
            break;
        }
        if !sweep_changed || (fbbt_conv && !dual_changed) {
            fast_converged = true;
            break;
        }
    }
    track
        .nnz
        .flush_if_dirty(st, PASS_NAMES[PassId::Fbbt as usize]);
    Some(fast_converged)
}

fn run_presolve_round(
    st: &mut PresolveState<'_>,
    round: usize,
    budget: Budget,
    toggles: &SolverToggles,
    track: &mut RoundTrack,
    force: bool,
) -> PassResult {
    let Some(fast_converged) = run_presolve_fast_loop(st, round, budget, toggles, track, force)
    else {
        return PassResult::Infeasible;
    };
    if budget.is_time_exceeded() {
        return PassResult::Unchanged;
    }
    let mut slow_changed = false;
    if (round == 0 || fast_converged)
        && (force
            || track.sigs[SigPass::Slow as usize].last != Some(state_sig_of(st, SigKind::State)))
    {
        if !run_presolve_slow_passes(st, budget, toggles, track, force).fold(&mut slow_changed) {
            return PassResult::Infeasible;
        }
        if !slow_changed && !force {
            track.sigs[SigPass::Slow as usize].last = Some(state_sig_of(st, SigKind::State));
        }
    }
    if slow_changed || !fast_converged {
        return PassResult::Changed;
    }
    run_presolve_deep_passes(st, budget, toggles, track, force)
}

fn run_presolve_slow_passes(
    st: &mut PresolveState<'_>,
    budget: Budget,
    toggles: &SolverToggles,
    track: &mut RoundTrack,
    force: bool,
) -> PassResult {
    let mut changed = false;
    if !track
        .gated_pass(st, PassId::ParRows, force, |s| {
            fbbt::merge_parallel_rows(s, budget)
        })
        .fold(&mut changed)
    {
        return PassResult::Infeasible;
    }
    if toggles.is_enabled(Component::TwoVarSub) && !budget.is_time_exceeded() {
        changed |= track.gated_bool(st, PassId::BinForce, force, |s| {
            aggregator::substitute_binary_forcing_eqs(s, budget)
        });
        if !budget.is_time_exceeded()
            && !track
                .gated_pass(st, PassId::TwoVar, force, |s| {
                    substitutions::substitute_two_var_equalities(s, budget)
                })
                .fold(&mut changed)
        {
            return PassResult::Infeasible;
        }
    }
    if toggles.is_enabled(Component::SingletonCol) {
        for (id, f) in [
            (
                PassId::SingCol,
                substitutions::eliminate_singleton_eq_cols
                    as fn(&mut PresolveState<'_>, Budget) -> bool,
            ),
            (
                PassId::SingIneq,
                substitutions::eliminate_singleton_ineq_cols,
            ),
            (
                PassId::DblIneq,
                substitutions::eliminate_doubleton_ineq_cols,
            ),
        ] {
            if !budget.is_time_exceeded() {
                changed |= track.gated_bool(st, id, force, |s| f(s, budget));
            }
        }
    }
    if toggles.is_enabled(Component::ImpliedFree) && !budget.is_time_exceeded() {
        changed |= track.gated_bool(st, PassId::ImpFree, force, |s| {
            aggregator::substitute_implied_free_cols(s, budget)
        });
    }
    changed |=
        run_heavy_pass(st, SigPass::ParCols, budget, toggles, track, force) == PassResult::Changed;
    PassResult::from_bool(changed)
}

fn run_presolve_deep_passes(
    st: &mut PresolveState<'_>,
    budget: Budget,
    toggles: &SolverToggles,
    track: &mut RoundTrack,
    force: bool,
) -> PassResult {
    if !budget.is_time_exceeded() {
        let r = track.gated_pass(st, PassId::ImplGcd, force, |s| {
            fbbt::run_implied_int_and_gcd(s, budget)
        });
        if r != PassResult::Unchanged {
            return r;
        }
    }
    if toggles.is_enabled(Component::IntegerDiv) && !budget.is_time_exceeded() {
        let slot = track.sigs[SigPass::IntDivSubsys as usize];
        let run_subsys = slot.runs < 6 && slot.last != Some(state_sig_of(st, SigKind::Dom));
        let mut did_run = false;
        let r = track.gated_pass(st, PassId::IntDiv, force, |s| {
            did_run = run_subsys;
            integer_div::run_integer_div_presolve(s, budget, run_subsys)
        });
        if did_run {
            let s = &mut track.sigs[SigPass::IntDivSubsys as usize];
            s.runs += 1;
            s.last = Some(state_sig_of(st, SigKind::Dom));
        }
        if r != PassResult::Unchanged {
            return r;
        }
    }
    let allow_dual = !toggles.is_primal_only_presolve();
    for (dual_id, dual_fn, specs) in [
        (
            PassId::DualAgg,
            locks::apply_vub_dual_aggregation as fn(&mut PresolveState<'_>, Budget) -> bool,
            &[SigPass::DisjSimplify, SigPass::Dom][..],
        ),
        (
            PassId::SingleLock,
            locks::tighten_single_lock_rows_to_eq,
            &[
                SigPass::Sparsify,
                SigPass::Impl,
                SigPass::Clique,
                SigPass::CliqueStrengthen,
            ][..],
        ),
    ] {
        if allow_dual
            && !budget.is_time_exceeded()
            && track.gated_bool(st, dual_id, force, |s| dual_fn(s, budget))
        {
            track.sigs[SigPass::Slow as usize].last = None;
            return PassResult::Changed;
        }
        for &sig_id in specs {
            let r = run_heavy_pass(st, sig_id, budget, toggles, track, force);
            if r != PassResult::Unchanged {
                return r;
            }
        }
    }
    run_late_deep_passes(st, budget, toggles, track, force)
}

fn run_late_deep_passes(
    st: &mut PresolveState<'_>,
    budget: Budget,
    toggles: &SolverToggles,
    track: &mut RoundTrack,
    force: bool,
) -> PassResult {
    if toggles.is_enabled(Component::RowEnum) && !budget.is_time_exceeded() {
        let r = track.gated_pass(st, PassId::RowEnum, force, |s| {
            row_enum::run_small_row_enumeration(s, budget)
        });
        if r != PassResult::Unchanged {
            return r;
        }
    }
    if toggles.is_enabled(Component::Gf2) && !track.gf2_done && !budget.is_time_exceeded() {
        track.gf2_done = true;
        let r = track.run_res(st, "gf2", row_enum::run_gf2_parity_presolve);
        if r != PassResult::Unchanged {
            return r;
        }
    }
    let r = run_heavy_pass(st, SigPass::PairedProbe, budget, toggles, track, force);
    if r != PassResult::Unchanged {
        return r;
    }
    if !toggles.is_enabled(Component::Probing)
        || track.probing_empty_rounds >= 3
        || track.probing_rounds >= MAX_PROBING_ROUNDS
        || budget.is_time_exceeded()
    {
        return PassResult::Unchanged;
    }
    track.probing_rounds += 1;
    let (b0, s0, cs) = (
        st.stats.bounds_tightened,
        st.stats.vars_substituted,
        state_sig_of(st, SigKind::Clique),
    );
    let sp = track.sigs[SigPass::SpProbe as usize];
    if (sp.runs == 0 && sp.last != Some(cs))
        || (sp.runs == 1 && sp.should_rerun_heavy(cs, track.nnz.cur_nnz, track.scale, false))
    {
        let sp_res = track.run_res(st, "sp_probing", |s| {
            probing_sp::run_set_partitioning_probing(s, budget)
        });
        track.sigs[SigPass::SpProbe as usize].last = Some(state_sig_of(st, SigKind::Clique));
        if sp_res != PassResult::Unchanged {
            track.sigs[SigPass::SpProbe as usize].runs = 0;
            track.probing_empty_rounds = 0;
            return sp_res;
        }
        track.sigs[SigPass::SpProbe as usize].runs = sp.runs.saturating_add(1);
    }
    let mut cursor = track.probe_cursor;
    let r = track.run_res(st, "probing", |s| {
        probing::run_binary_probing(s, budget, &mut cursor)
    });
    track.probe_cursor = cursor;
    let prog = st.stats.bounds_tightened > b0 || st.stats.vars_substituted > s0;
    track.probing_empty_rounds = if r == PassResult::Unchanged || !prog {
        track.probing_empty_rounds.saturating_add(1)
    } else {
        0
    };
    r
}

/// Runs sound presolve reductions on `problem` respecting `budget` and component `toggles`.
#[must_use]
pub fn presolve_mip_with_options(
    problem: &MipProblem,
    debug_sol: Option<&DebugSolution>,
    budget: Budget,
    toggles: &SolverToggles,
) -> PresolveOutput {
    crate::work::add((problem.num_rows() + problem.num_vars() + problem.num_nnz()).max(1) as u64);
    let mut st = match PresolveState::init(problem, debug_sol) {
        Ok(s) => s,
        Err(inf) => return *inf,
    };
    let mut track = RoundTrack::new(&st, problem.num_rows() + problem.num_vars());

    for round in 0..MAX_PRESOLVE_ROUNDS {
        if round > 0 && budget.is_time_exceeded() {
            break;
        }
        st.stats.rounds = round + 1;
        let mut r = run_presolve_round(&mut st, round, budget, toggles, &mut track, false);
        if r == PassResult::Unchanged && track.has_pending_gated(&st) && !budget.is_time_exceeded()
        {
            track.sigs[SigPass::Slow as usize].last = None;
            r = run_presolve_round(&mut st, round, budget, toggles, &mut track, true);
        }
        match r {
            PassResult::Infeasible => return st.into_infeasible(),
            PassResult::Changed => {}
            PassResult::Unchanged => break,
        }
    }

    let mut out = st.finalize();
    if out.status == PresolveStatus::Reduced && !budget.is_time_exceeded() {
        if toggles.is_enabled(Component::RowAggregation)
            || toggles.is_enabled(Component::RowAggregationOptional)
        {
            out = row_agg::apply_row_aggregation_stage(problem, out, budget, toggles);
        }
        if out.status == PresolveStatus::Reduced
            && toggles.is_enabled(Component::BlockProjection)
            && !budget.is_time_exceeded()
        {
            out = block_proj::apply_block_projection_stage(problem, out, budget, toggles);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::problem::{ConstraintRow, ObjSense, RowSense, VarType, Variable};

    #[test]
    fn fbbt_tightens_bounds_and_substitutes_fixed_vars() {
        let prob = MipProblem::new(
            "fbbt_test".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -10.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Integer,
                    lb: 0.0,
                    ub: 10.0,
                    obj: -1.0,
                },
            ],
            vec![ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 4.0,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![5.0, 1.0],
            }],
        );
        let dbg = DebugSolution::new(vec![0.0, 4.0], 1e-6);
        let out = presolve_mip(&prob, Some(&dbg));
        assert_eq!(out.status, PresolveStatus::Solved);
        let sol = out.fixed_solution.unwrap_or_default();
        assert!((sol[0] - 0.0).abs() < 1e-9);
        assert!((sol[1] - 4.0).abs() < 1e-9);
    }

    #[test]
    fn binary_coeff_tightening_preserves_feasible_solutions() {
        let prob = MipProblem::new(
            "coeff_test".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1.0,
                },
            ],
            vec![ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 5.0,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![4.0, 3.0],
            }],
        );
        let dbg = DebugSolution::new(vec![1.0, 0.0], 1e-6);
        let mut toggles = SolverToggles::default();
        toggles.disable(Component::SingletonCol);
        toggles.disable(Component::ParallelCols);
        toggles.disable(Component::DomCols);
        let out = presolve_mip_with_options(&prob, Some(&dbg), Budget::unbounded(), &toggles);
        assert_eq!(out.status, PresolveStatus::Reduced);
        assert!(out.stats.coeffs_tightened >= 2);
        assert!((out.reduced.rows[0].rhs - 2.0).abs() < 1e-9);
    }

    #[test]
    fn two_var_substitution_parallel_rows_and_probing_are_sound() {
        let prob = MipProblem::new(
            "deep_pre".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 2.0,
                },
                Variable {
                    name: "x1".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: 1.0,
                },
                Variable {
                    name: "x2".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -3.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "r0".to_string(),
                    sense: RowSense::Eq,
                    lhs: 1.0,
                    rhs: 1.0,
                    cols: vec![ColIdx(0), ColIdx(1)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "r1".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0,
                    cols: vec![ColIdx(1), ColIdx(2)],
                    vals: vec![1.0, 1.0],
                },
                ConstraintRow {
                    name: "r2".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 2.0,
                    cols: vec![ColIdx(1), ColIdx(2)],
                    vals: vec![2.0, 2.0],
                },
                ConstraintRow {
                    name: "r3".to_string(),
                    sense: RowSense::Ge,
                    lhs: 1.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0), ColIdx(2)],
                    vals: vec![1.0, 1.0],
                },
            ],
        );
        let dbg = DebugSolution::new(vec![1.0, 0.0, 1.0], 1e-6);
        let out = presolve_mip(&prob, Some(&dbg));
        assert_eq!(out.status, PresolveStatus::Solved);
        assert!(out.stats.vars_substituted >= 1);
        let sol = out.fixed_solution.unwrap_or_default();
        assert!((sol[0] - 1.0).abs() < 1e-9);
        assert!((sol[1] - 0.0).abs() < 1e-9);
        assert!((sol[2] - 1.0).abs() < 1e-9);
        assert!((prob.eval_obj(&sol) - (-1.0)).abs() < 1e-9);

        let mut no_cliques = SolverToggles::default();
        no_cliques.disable(Component::Cliques);
        no_cliques.disable(Component::CliqueStrengthen);
        no_cliques.disable(Component::Implications);
        let out_probe =
            presolve_mip_with_options(&prob, Some(&dbg), Budget::unbounded(), &no_cliques);
        assert_eq!(out_probe.status, PresolveStatus::Solved);
        assert!(out_probe.stats.probing_fixings >= 1);
    }

    #[test]
    fn gf2_xor_parity_presolve_solves_and_refutes_soundly() {
        let mut vars = Vec::new();
        for i in 0..3 {
            vars.push(Variable {
                name: format!("x{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 1.0,
            });
        }
        for i in 0..3 {
            vars.push(Variable {
                name: format!("k{i}"),
                var_type: VarType::Integer,
                lb: 0.0,
                ub: 5.0,
                obj: 0.0,
            });
        }
        let rows = vec![
            ConstraintRow {
                name: "xor0".to_string(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(3)],
                vals: vec![1.0, 1.0, -2.0],
            },
            ConstraintRow {
                name: "xor1".to_string(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(1), ColIdx(2), ColIdx(4)],
                vals: vec![1.0, 1.0, -2.0],
            },
            ConstraintRow {
                name: "xor2".to_string(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(5)],
                vals: vec![1.0, 1.0, 1.0, -2.0],
            },
        ];
        let prob = MipProblem::new(
            "gf2_sat".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars.clone(),
            rows.clone(),
        );
        let dbg = DebugSolution::new(vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0], 1e-6);
        let out = presolve_mip(&prob, Some(&dbg));
        assert_eq!(out.status, PresolveStatus::Solved);
        let sol = out.fixed_solution.unwrap_or_default();
        assert!((sol[0] - 0.0).abs() < 1e-9);
        assert!((sol[1] - 1.0).abs() < 1e-9);
        assert!((sol[2] - 0.0).abs() < 1e-9);

        let mut vars_inf = vars;
        vars_inf.push(Variable {
            name: "k3".to_string(),
            var_type: VarType::Integer,
            lb: 0.0,
            ub: 5.0,
            obj: 0.0,
        });
        let mut rows_inf = rows;
        rows_inf.push(ConstraintRow {
            name: "xor3".to_string(),
            sense: RowSense::Eq,
            lhs: 1.0,
            rhs: 1.0,
            cols: vec![ColIdx(0), ColIdx(2), ColIdx(6)],
            vals: vec![1.0, 1.0, -2.0],
        });
        let prob_inf = MipProblem::new(
            "gf2_unsat".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars_inf,
            rows_inf,
        );
        let out_inf = presolve_mip(&prob_inf, None);
        assert_eq!(out_inf.status, PresolveStatus::Infeasible);
    }

    #[test]
    fn singleton_pivot_keeps_first_tie_and_rejects_nonintegral_substitution() {
        let n = 1024_u32;
        let vars = (0..n)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 1.0,
            })
            .collect();
        let row = ConstraintRow {
            name: "pick".into(),
            sense: RowSense::Eq,
            lhs: 512.0,
            rhs: 512.0,
            cols: (0..n).map(ColIdx).collect(),
            vals: (0..n).map(|j| if j == n - 1 { 2.0 } else { 1.0 }).collect(),
        };
        let problem = MipProblem::new(
            "wide".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            vec![row],
        );
        let out = presolve_mip(&problem, None);
        let PostsolveOp::Linear(pivot) = &out.map.postsolve_ops[0] else {
            return;
        };
        assert_eq!(pivot.elim_orig, 0);
        assert_eq!(pivot.terms.len(), n as usize - 1);
        assert!(pivot.terms.contains(&(n as usize - 1, -2.0)));
    }

    #[test]
    fn singleton_pivot_skips_wide_row_with_no_integral_pivot() {
        let n = 1024_u32;
        let vars = (0..n)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: 1.0,
            })
            .collect();
        let wide_row = ConstraintRow {
            name: "wide_non_div".into(),
            sense: RowSense::Eq,
            lhs: 6.0,
            rhs: 6.0,
            cols: (0..n).map(ColIdx).collect(),
            vals: (0..n).map(|j| if j >= n - 2 { 3.0 } else { 2.0 }).collect(),
        };
        let extra_row = ConstraintRow {
            name: "tie_y".into(),
            sense: RowSense::Ge,
            lhs: 1.0,
            rhs: f64::INFINITY,
            cols: vec![ColIdx(n - 2), ColIdx(n - 1)],
            vals: vec![1.0, 1.0],
        };
        let problem = MipProblem::new(
            "wide_no_pivot".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            vec![wide_row, extra_row],
        );
        let mut toggles = SolverToggles::default();
        toggles.disable(Component::ParallelCols);
        let out = presolve_mip_with_options(&problem, None, Budget::unbounded(), &toggles);
        assert_eq!(out.status, PresolveStatus::Reduced);
        assert!(out.map.postsolve_ops.is_empty());

        // With parallel columns enabled, the 1022 identical columns merge and presolve solves it.
        let out_full = presolve_mip(&problem, None);
        assert_eq!(out_full.status, PresolveStatus::Solved);
        if let Some(ref sol) = out_full.fixed_solution {
            assert!((problem.eval_obj(sol) - 2.0).abs() <= 1e-6);
        }
    }

    #[test]
    fn singleton_eq_col_and_implied_free_sub_are_sound() {
        let vars = vec![
            Variable {
                name: "x0".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -4.0,
            },
            Variable {
                name: "x1".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -5.0,
            },
            Variable {
                name: "x2".to_string(),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -3.0,
            },
            Variable {
                name: "s".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: f64::INFINITY,
                obj: 1.0,
            },
            Variable {
                name: "w".to_string(),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 10.0,
                obj: 1.0,
            },
        ];
        let rows = vec![
            ConstraintRow {
                name: "slack_eq".to_string(),
                sense: RowSense::Eq,
                lhs: 1.0,
                rhs: 1.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(3)],
                vals: vec![2.0, 3.0, -1.0],
            },
            ConstraintRow {
                name: "def_w".to_string(),
                sense: RowSense::Eq,
                lhs: 0.0,
                rhs: 0.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(4)],
                vals: vec![1.0, 1.0, -2.0],
            },
            ConstraintRow {
                name: "use_w".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: vec![ColIdx(4), ColIdx(2)],
                vals: vec![1.0, 1.0],
            },
        ];
        let prob = MipProblem::new(
            "singleton_and_impfree".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let dbg = DebugSolution::new(vec![1.0, 1.0, 1.0, 4.0, 1.0], 1e-6);
        let out = presolve_mip(&prob, Some(&dbg));
        assert_ne!(out.status, PresolveStatus::Infeasible);
        assert!(out.stats.vars_substituted >= 2);
        let mut red_vals = vec![0.0; out.reduced.num_vars()];
        for (ri, &oi) in out.map.reduced_to_orig.iter().enumerate() {
            red_vals[ri] = match oi {
                0..=2 => 1.0,
                _ => 0.0,
            };
        }
        let orig = out.map.unmap_solution(&red_vals);
        assert!((orig[3] - 4.0).abs() < 1e-9, "s={}", orig[3]);
        assert!((orig[4] - 1.0).abs() < 1e-9, "w={}", orig[4]);
        let red_obj = out.reduced.obj_offset
            + out
                .reduced
                .vars
                .iter()
                .zip(red_vals.iter())
                .map(|(v, &x)| v.obj * x)
                .sum::<f64>();
        assert!((red_obj - (-7.0)).abs() < 1e-9, "red_obj={red_obj}");
    }

    #[test]
    fn slow_pass_cascade_runs_parallel_rows_after_two_var_sub() {
        // r_eq: x0 - x1 == 0  (two_var_sub eliminates x1 := x0)
        // r_a:  x0 + x2 + x3 <= 2
        // r_b:  x1 + x2 + x3 <= 2  (becomes x0 + x2 + x3 <= 2, parallel to r_a!)
        // Every variable has both up- and down-locks and [0, 1] bounds so fast passes do nothing;
        // without the last_slow_sig fix, parallel_rows never reruns after two_var_sub.
        let vars = (0..4)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Continuous,
                lb: 0.0,
                ub: 1.0,
                obj: -1.0,
            })
            .collect();
        let rows = vec![
            ConstraintRow {
                name: "r_eq".into(),
                sense: RowSense::Eq,
                lhs: 0.0,
                rhs: 0.0,
                cols: vec![ColIdx(0), ColIdx(1)],
                vals: vec![1.0, -1.0],
            },
            ConstraintRow {
                name: "r_a".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: vec![ColIdx(0), ColIdx(2), ColIdx(3)],
                vals: vec![1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "r_b".into(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: vec![ColIdx(1), ColIdx(2), ColIdx(3)],
                vals: vec![1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "r_c".into(),
                sense: RowSense::Ge,
                lhs: 0.5,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(2), ColIdx(3)],
                vals: vec![1.0, 2.0, -1.0],
            },
            ConstraintRow {
                name: "r_d".into(),
                sense: RowSense::Ge,
                lhs: 0.5,
                rhs: f64::INFINITY,
                cols: vec![ColIdx(0), ColIdx(2), ColIdx(3)],
                vals: vec![-1.0, 1.0, 2.0],
            },
        ];
        let prob = MipProblem::new(
            "slow_cascade".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let mut toggles = SolverToggles::default();
        toggles.disable(Component::DomCols);
        toggles.disable(Component::SingletonCol);
        toggles.disable(Component::ImpliedFree);
        toggles.disable(Component::ParallelCols);
        let out = presolve_mip_with_options(&prob, None, Budget::unbounded(), &toggles);
        assert_eq!(out.status, PresolveStatus::Reduced);
        assert!(
            out.stats
                .passes
                .get("parallel_rows")
                .is_some_and(|p| p.rows_removed >= 1),
            "expected parallel_rows to merge duplicate row after two_var_sub, stats={:?}",
            out.stats.passes
        );
    }

    #[test]
    fn presolve_exports_valid_reduced_space_binary_implications_with_paranoia() {
        // Variable 0 is fixed to 1 by r_fix so surviving binary variables x1, x2, x3, x4
        // remap to shifted reduced indices. Probing is disabled to verify the structural
        // conflict bus exports implications & clique conflicts directly into binary_conflicts.
        let mk_bin = |name: &str, obj: f64| Variable {
            name: name.into(),
            var_type: VarType::Binary,
            lb: 0.0,
            ub: 1.0,
            obj,
        };
        let prob = MipProblem::new(
            "conflict_bus_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![
                mk_bin("fixed0", 0.0),
                mk_bin("x1", -3.0),
                mk_bin("x2", -2.0),
                mk_bin("x3", -4.0),
                mk_bin("x4", -1.0),
                mk_bin("x5", -0.5),
            ],
            vec![
                ConstraintRow {
                    name: "r_fix".into(),
                    sense: RowSense::Ge,
                    lhs: 1.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(0)],
                    vals: vec![1.0],
                },
                // x1 <= x2  (x1=1 => x2=1, i.e. !(x1=1 && x2=0))
                ConstraintRow {
                    name: "r_impl".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 0.0,
                    cols: vec![ColIdx(1), ColIdx(2)],
                    vals: vec![1.0, -1.0],
                },
                // Clique: x2 + x3 + x4 <= 1 (pairwise !(xi=1 && xj=1))
                ConstraintRow {
                    name: "r_clq".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 1.0,
                    cols: vec![ColIdx(2), ColIdx(3), ColIdx(4)],
                    vals: vec![1.0, 1.0, 1.0],
                },
                ConstraintRow {
                    name: "r_cov".into(),
                    sense: RowSense::Ge,
                    lhs: 1.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(1), ColIdx(3), ColIdx(4)],
                    vals: vec![1.0, 1.0, 1.0],
                },
                ConstraintRow {
                    name: "r_knap_u".into(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 5.0,
                    cols: vec![ColIdx(1), ColIdx(2), ColIdx(3), ColIdx(4), ColIdx(5)],
                    vals: vec![2.0, 3.0, 2.0, 4.0, 3.0],
                },
                ConstraintRow {
                    name: "r_knap_l".into(),
                    sense: RowSense::Ge,
                    lhs: 2.0,
                    rhs: f64::INFINITY,
                    cols: vec![ColIdx(1), ColIdx(2), ColIdx(3), ColIdx(4), ColIdx(5)],
                    vals: vec![1.0, 2.0, 3.0, 2.0, 4.0],
                },
            ],
        );
        let dbg = DebugSolution::new(vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0], 1e-6);
        let mut toggles = SolverToggles::default();
        toggles.disable(Component::Probing);
        let out = presolve_mip_with_options(&prob, Some(&dbg), Budget::unbounded(), &toggles);
        assert_eq!(out.status, PresolveStatus::Reduced);
        assert!(
            !out.binary_conflicts.is_empty(),
            "expected structural implications/cliques to populate binary_conflicts"
        );
        let witness = out.debug_sol.as_ref().unwrap_or(&dbg);
        let n_red = out.reduced.num_vars();
        for &(r0, v0, r1, v1) in &out.binary_conflicts {
            assert!(r0 < r1 && r1 < n_red);
            let x0 = witness.values[out.map.reduced_to_orig[r0]] > 0.5;
            let x1 = witness.values[out.map.reduced_to_orig[r1]] > 0.5;
            assert!(
                !(x0 == v0 && x1 == v1),
                "exported conflict ({r0}={v0}, {r1}={v1}) violated by debug_sol"
            );
        }
    }
}
