//! Core types, node queue ordering, pseudocost tracking, incumbent tracking, and shared B&B helpers.

use crate::index::{CutId, NodeId};
use crate::lp::{Basis, DualizePolicy, LpMethod, LpProblem, LpSolution, NodeBasis};
use crate::presolve::{BlockProjectionCertData, PresolveMap};
use crate::problem::{MipProblem, ObjSense, VarType};
pub use crate::reformulate::{
    ObjLattice, certified_lattice_optimal, detect_exact_obj_lattice, round_min_dual_to_lattice,
};
use crate::replay::SnapshotCaptureConfig;
use crate::stats::{SolveStatus, SubsystemTelemetry, TraceEvent};
use crate::toggles::SolverToggles;
use std::cmp::Ordering;
use std::sync::Arc;

pub(super) const INT_TOL: f64 = 1e-6;
pub(super) const SUB_INT_TOL: f64 = 1e-12;
pub(super) const BOUND_TOL: f64 = 1e-9;
pub(super) const STRONG_BRANCH_RELIABLE_CNT: u32 = 4;

/// Problem views handed to `run_branch_and_bound`.
#[derive(Debug, Clone, Copy)]
pub struct SearchProblem<'a> {
    pub orig: &'a MipProblem,
    pub reduced: &'a MipProblem,
    pub map: &'a PresolveMap,
    pub initial_conflicts: &'a [(usize, bool, usize, bool)],
    pub block_proj_cert: Option<&'a BlockProjectionCertData>,
}

/// Whether a B&B invocation is the top-level MIP solve or a nested Sub-MIP.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchRole {
    /// Top-level MIP solve (may invoke Sub-MIP heuristics and root reformulations).
    TopLevel,
    /// Nested Sub-MIP solve (recursion guard: no nested Sub-MIPs or heavy root stages).
    SubMip,
}

impl SearchRole {
    #[must_use]
    pub const fn allows_submip(self) -> bool {
        matches!(self, Self::TopLevel)
    }
}

/// Logging verbosity for the B&B search stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SearchVerbosity {
    #[default]
    Quiet,
    Verbose,
}

impl SearchVerbosity {
    #[must_use]
    pub const fn from_bool(verbose: bool) -> Self {
        if verbose { Self::Verbose } else { Self::Quiet }
    }

    #[must_use]
    pub const fn is_verbose(self) -> bool {
        matches!(self, Self::Verbose)
    }
}

/// Configuration options for the B&B search stage.
#[derive(Debug, Clone)]
pub struct SearchConfig {
    pub time_limit_s: f64,
    pub seed: u64,
    /// Number of worker threads (`1` = sequential zero-overhead path, `>1` = deterministic batch-parallel).
    pub threads: usize,
    pub verbosity: SearchVerbosity,
    pub enable_strong_branching: bool,
    pub enable_heuristics: bool,
    /// Optional node cap (used by node-capped Sub-MIP heuristics such as RINS).
    pub max_nodes: Option<u64>,
    /// Whether this search is a top-level solve or a nested Sub-MIP.
    pub role: SearchRole,
    /// Per-component ablation toggles.
    pub toggles: SolverToggles,
    /// Root LP algorithm selection policy.
    pub lp_method: LpMethod,
    /// Root LP dualization policy (`Auto`, `Forced`, or `Disabled`).
    pub lp_dualize: DualizePolicy,
    /// Optional opt-in oracle primal cutoff in original objective space (`--primal-cutoff`).
    pub initial_primal_cutoff: Option<f64>,
    /// Optional counterfactual replay snapshot capture targets.
    pub capture: SnapshotCaptureConfig,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            time_limit_s: 60.0,
            seed: 42,
            threads: 1,
            verbosity: SearchVerbosity::Quiet,
            enable_strong_branching: true,
            enable_heuristics: true,
            max_nodes: None,
            role: SearchRole::TopLevel,
            toggles: SolverToggles::default(),
            lp_method: LpMethod::Auto,
            lp_dualize: DualizePolicy::Auto,
            initial_primal_cutoff: None,
            capture: SnapshotCaptureConfig::default(),
        }
    }
}

impl SearchConfig {
    #[must_use]
    pub const fn allows_submip(&self) -> bool {
        self.role.allows_submip()
    }
}

/// Output produced by the B&B engine (in original problem space).
#[derive(Debug, Clone)]
pub struct SearchOutput {
    pub status: SolveStatus,
    pub dual_bound: Option<f64>,
    pub solution: Option<Vec<f64>>,
    pub nodes: u64,
    pub lp_iters: u64,
    pub cuts_applied: u64,
    pub root_lp_s: f64,
    pub cuts_s: f64,
    pub heuristics_s: f64,
    pub search_s: f64,
    pub trace: Vec<TraceEvent>,
    pub telemetry: SubsystemTelemetry,
}

impl SearchOutput {
    /// Evaluates the primal objective of `self.solution` in `problem`'s objective space.
    #[must_use]
    pub fn primal_bound(&self, problem: &MipProblem) -> Option<f64> {
        self.solution.as_deref().map(|s| problem.eval_obj(s))
    }
}

/// Single bound tightening applied on the path from root to a B&B node.
#[derive(Debug, Clone, Copy)]
pub(super) struct BoundChange {
    pub(super) bound: f64,
    pub(super) col: u32,
    pub(super) is_lower: bool,
    pub(super) from_rc_fix: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BranchDir {
    Down,
    Up,
}

/// Whether a B&B node was spawned by strong branching or standard branching/setup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum BranchOrigin {
    StrongBranch,
    #[default]
    Standard,
}

/// Branching metadata recorded only for nodes created by a variable branch.
#[derive(Debug, Clone, Copy)]
pub(super) struct PseudocostOrigin {
    pub(super) var: usize,
    pub(super) dir: BranchDir,
    pub(super) parent_lp_obj: f64,
    pub(super) parent_frac: f64,
}

/// Open node stored in the best-first priority queue.
#[derive(Debug)]
struct BoundSegment {
    parent: Option<Arc<Self>>,
    changes: Box<[BoundChange]>,
    total_len: u32,
    has_rc_fix: bool,
}

impl Drop for BoundSegment {
    fn drop(&mut self) {
        let mut cur = self.parent.take();
        while let Some(arc) = cur {
            let Ok(mut seg) = Arc::try_unwrap(arc) else {
                break;
            };
            cur = seg.parent.take();
        }
    }
}

/// Immutable O(1)-cloneable chain of [`BoundChange`] deltas from root to a B&B node.
#[derive(Debug, Clone, Default)]
pub(super) struct BoundChain {
    tail: Option<Arc<BoundSegment>>,
}

impl BoundChain {
    #[inline]
    pub(super) const fn empty() -> Self {
        Self { tail: None }
    }

    pub(super) fn from_vec(changes: Vec<BoundChange>) -> Self {
        Self::empty().extend_with(changes)
    }

    fn push_boxed(&self, changes: Box<[BoundChange]>, has_rc: bool) -> Self {
        let total_len = self
            .len()
            .saturating_add(changes.len())
            .min(u32::MAX as usize) as u32;
        Self {
            tail: Some(Arc::new(BoundSegment {
                parent: self.tail.clone(),
                changes,
                total_len,
                has_rc_fix: self.has_rc_fix() || has_rc,
            })),
        }
    }

    pub(super) fn extend_with(&self, delta: Vec<BoundChange>) -> Self {
        if delta.is_empty() {
            return self.clone();
        }
        let has_rc = delta.iter().any(|bc| bc.from_rc_fix);
        self.push_boxed(delta.into_boxed_slice(), has_rc)
    }

    pub(super) fn push_one(&self, bc: BoundChange) -> Self {
        self.push_boxed(Box::new([bc]), bc.from_rc_fix)
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.tail.as_ref().map_or(0, |seg| seg.total_len as usize)
    }

    #[inline]
    pub(super) fn has_rc_fix(&self) -> bool {
        self.tail.as_ref().is_some_and(|seg| seg.has_rc_fix)
    }

    #[inline]
    fn tails_ptr_eq(a: Option<&Arc<BoundSegment>>, b: Option<&Arc<BoundSegment>>) -> bool {
        match (a, b) {
            (None, None) => true,
            (Some(sa), Some(sb)) => Arc::ptr_eq(sa, sb),
            _ => false,
        }
    }

    /// If `prefix` is a pointer-identical ancestor of `self`, writes ONLY the suffix
    /// bound changes added after `prefix` in ancestor-to-leaf order into `out` and
    /// returns `true`. Otherwise leaves `out` cleared and returns `false`.
    pub(super) fn materialize_suffix_since(
        &self,
        prefix: &Self,
        out: &mut Vec<BoundChange>,
    ) -> bool {
        out.clear();
        if Self::tails_ptr_eq(self.tail.as_ref(), prefix.tail.as_ref()) {
            return true;
        }
        let target_len = prefix.len();
        if self.len() < target_len {
            return false;
        }
        if let Some(seg) = self.tail.as_ref()
            && Self::tails_ptr_eq(seg.parent.as_ref(), prefix.tail.as_ref())
        {
            out.extend_from_slice(&seg.changes);
            return true;
        }
        let mut segments: Vec<&[BoundChange]> = Vec::new();
        let mut cur = self.tail.as_ref();
        let mut matched = false;
        while let Some(seg) = cur {
            if let Some(pref_seg) = prefix.tail.as_ref()
                && Arc::ptr_eq(seg, pref_seg)
            {
                matched = true;
                break;
            }
            if (seg.total_len as usize) <= target_len {
                return false;
            }
            segments.push(&seg.changes);
            cur = seg.parent.as_ref();
        }
        if !matched && prefix.tail.is_some() {
            return false;
        }
        for s in segments.into_iter().rev() {
            out.extend_from_slice(s);
        }
        true
    }

    /// Materializes all bound changes in exact root-to-leaf order into `out`.
    pub(super) fn materialize_into(&self, out: &mut Vec<BoundChange>) {
        out.clear();
        let total = self.len();
        if total == 0 {
            return;
        }
        out.reserve(total);
        let mut stack: [&[BoundChange]; 64] = [&[]; 64];
        let mut stack_len = 0usize;
        let mut overflow: Vec<&[BoundChange]> = Vec::new();
        let mut cur = self.tail.as_deref();
        while let Some(seg) = cur {
            if stack_len < stack.len() {
                stack[stack_len] = &seg.changes;
                stack_len += 1;
            } else {
                overflow.push(&seg.changes);
            }
            cur = seg.parent.as_deref();
        }
        for seg in overflow.into_iter().rev() {
            out.extend_from_slice(seg);
        }
        for seg in stack[..stack_len].iter().rev() {
            out.extend_from_slice(seg);
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct SearchNode {
    pub(super) id: NodeId,
    pub(super) parent_id: Option<NodeId>,
    pub(super) depth: u32,
    /// Provably valid lower bound in minimization canonical form.
    pub(super) dual_bound: f64,
    /// Persistent root-to-node bound-change chain.
    pub(super) bound_changes: BoundChain,
    /// Parent's optimal basis for warm-starting Dual Simplex (full on plunge, compact when queued).
    pub(super) basis: Option<NodeBasis>,
    /// Branching metadata for pseudocost updates (`None` for root, domain-fixed, or fallback nodes).
    pub(super) origin: Option<PseudocostOrigin>,
    /// Whether this node was produced directly by a strong-branching decision.
    pub(super) branch_origin: BranchOrigin,
}

impl SearchNode {
    pub(super) fn unresolved_dual(id: NodeId, depth: u32, dual_bound: f64) -> Self {
        Self {
            id,
            parent_id: None,
            depth,
            dual_bound,
            bound_changes: BoundChain::empty(),
            basis: None,
            origin: None,
            branch_origin: BranchOrigin::Standard,
        }
    }
}

impl PartialEq for SearchNode {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for SearchNode {}

impl PartialOrd for SearchNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SearchNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .dual_bound
            .total_cmp(&self.dual_bound)
            .then_with(|| self.depth.cmp(&other.depth))
            .then_with(|| other.id.cmp(&self.id))
    }
}

/// Pseudocost tracker for integer variables.
#[derive(Debug, Clone)]
pub(super) struct Pseudocosts {
    down_sum: Vec<f64>,
    down_cnt: Vec<u32>,
    up_sum: Vec<f64>,
    up_cnt: Vec<u32>,
    global_down_sum: f64,
    global_down_cnt: u64,
    global_up_sum: f64,
    global_up_cnt: u64,
    last_refresh_nodes: u64,
}

impl Pseudocosts {
    pub(super) fn new(num_cols: usize) -> Self {
        Self {
            down_sum: vec![0.0; num_cols],
            down_cnt: vec![0; num_cols],
            up_sum: vec![0.0; num_cols],
            up_cnt: vec![0; num_cols],
            global_down_sum: 0.0,
            global_down_cnt: 0,
            global_up_sum: 0.0,
            global_up_cnt: 0,
            last_refresh_nodes: 0,
        }
    }

    #[inline]
    pub(super) const fn last_refresh_nodes(&self) -> u64 {
        self.last_refresh_nodes
    }

    /// Exact-mean-preserving pseudocost aging in deep trees: halves sample counts above
    /// `STRONG_BRANCH_RELIABLE_CNT` so recent subtree observations adapt faster without
    /// re-marking already-reliable variables as unreliable for strong branching.
    pub(super) fn age_weights(&mut self, nodes_processed: u64) {
        self.last_refresh_nodes = nodes_processed;
        for (sum, cnt) in self.down_sum.iter_mut().zip(&mut self.down_cnt) {
            if *cnt > STRONG_BRANCH_RELIABLE_CNT {
                let avg = *sum / f64::from(*cnt);
                *cnt = (*cnt / 2).max(STRONG_BRANCH_RELIABLE_CNT);
                *sum = avg * f64::from(*cnt);
            }
        }
        for (sum, cnt) in self.up_sum.iter_mut().zip(&mut self.up_cnt) {
            if *cnt > STRONG_BRANCH_RELIABLE_CNT {
                let avg = *sum / f64::from(*cnt);
                *cnt = (*cnt / 2).max(STRONG_BRANCH_RELIABLE_CNT);
                *sum = avg * f64::from(*cnt);
            }
        }
        let min_global = u64::from(STRONG_BRANCH_RELIABLE_CNT);
        if self.global_down_cnt > min_global {
            let avg = self.global_down_sum / (self.global_down_cnt as f64);
            self.global_down_cnt = (self.global_down_cnt / 2).max(min_global);
            self.global_down_sum = avg * (self.global_down_cnt as f64);
        }
        if self.global_up_cnt > min_global {
            let avg = self.global_up_sum / (self.global_up_cnt as f64);
            self.global_up_cnt = (self.global_up_cnt / 2).max(min_global);
            self.global_up_sum = avg * (self.global_up_cnt as f64);
        }
    }

    pub(super) fn record(&mut self, col: usize, dir: BranchDir, gain: f64, frac: f64) {
        let unit_gain = (gain.max(0.0) / frac.max(1e-4)).min(1e9);
        match dir {
            BranchDir::Down => {
                self.down_sum[col] += unit_gain;
                self.down_cnt[col] = self.down_cnt[col].saturating_add(1);
                self.global_down_sum += unit_gain;
                self.global_down_cnt += 1;
            }
            BranchDir::Up => {
                self.up_sum[col] += unit_gain;
                self.up_cnt[col] = self.up_cnt[col].saturating_add(1);
                self.global_up_sum += unit_gain;
                self.global_up_cnt += 1;
            }
        }
    }

    pub(super) fn avg_down(&self, col: usize) -> f64 {
        if self.down_cnt[col] > 0 {
            self.down_sum[col] / f64::from(self.down_cnt[col])
        } else if self.global_down_cnt > 0 {
            self.global_down_sum / (self.global_down_cnt as f64)
        } else {
            1.0
        }
    }

    pub(super) fn avg_up(&self, col: usize) -> f64 {
        if self.up_cnt[col] > 0 {
            self.up_sum[col] / f64::from(self.up_cnt[col])
        } else if self.global_up_cnt > 0 {
            self.global_up_sum / (self.global_up_cnt as f64)
        } else {
            1.0
        }
    }

    pub(super) fn is_unreliable(&self, col: usize) -> bool {
        self.down_cnt[col] < STRONG_BRANCH_RELIABLE_CNT
            || self.up_cnt[col] < STRONG_BRANCH_RELIABLE_CNT
    }

    pub(super) fn product_score(&self, col: usize, frac_down: f64) -> f64 {
        let frac_up = 1.0 - frac_down;
        let d_down = (self.avg_down(col) * frac_down).max(1e-6);
        let d_up = (self.avg_up(col) * frac_up).max(1e-6);
        d_down * d_up
    }
}

const VARIANCE_REL_STD_THRESHOLD: f64 = 0.75;
const VARIANCE_EXTRA_REL_CNT: u32 = 2;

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

pub(super) struct BranchParentMeta<'a> {
    pub(super) parent_id: NodeId,
    pub(super) bvar: usize,
    pub(super) x_val: f64,
    pub(super) depth: u32,
    pub(super) dual_bound: f64,
    pub(super) parent_lp_obj: f64,
    pub(super) basis: &'a Arc<Basis>,
    pub(super) active_cuts: &'a Arc<[CutId]>,
    pub(super) record_pseudocost: bool,
    pub(super) branch_origin: BranchOrigin,
}

/// Builds `(left_down, right_up)` child nodes for branching on `meta.bvar`.
pub(super) fn make_branch_children(
    meta: &BranchParentMeta<'_>,
    parent_chain: &BoundChain,
    extra_delta: Vec<BoundChange>,
    next_node_id: &mut u64,
) -> (SearchNode, SearchNode) {
    let fl = meta.x_val.floor();
    let cl = meta.x_val.ceil();
    let frac_down = (meta.x_val - fl).max(1e-6);
    let frac_up = (cl - meta.x_val).max(1e-6);

    let shared_prefix = parent_chain.extend_with(extra_delta);
    let left_changes = shared_prefix.push_one(BoundChange {
        col: meta.bvar as u32,
        is_lower: false,
        bound: fl,
        from_rc_fix: false,
    });
    let left = SearchNode {
        id: NodeId(*next_node_id),
        parent_id: Some(meta.parent_id),
        depth: meta.depth + 1,
        dual_bound: meta.dual_bound,
        bound_changes: left_changes,
        basis: Some(NodeBasis::full(
            Arc::clone(meta.basis),
            Arc::clone(meta.active_cuts),
        )),
        origin: meta.record_pseudocost.then_some(PseudocostOrigin {
            var: meta.bvar,
            dir: BranchDir::Down,
            parent_lp_obj: meta.parent_lp_obj,
            parent_frac: frac_down,
        }),
        branch_origin: meta.branch_origin,
    };
    *next_node_id += 1;

    let right_changes = shared_prefix.push_one(BoundChange {
        col: meta.bvar as u32,
        is_lower: true,
        bound: cl,
        from_rc_fix: false,
    });
    let right = SearchNode {
        id: NodeId(*next_node_id),
        parent_id: Some(meta.parent_id),
        depth: meta.depth + 1,
        dual_bound: meta.dual_bound,
        bound_changes: right_changes,
        basis: Some(NodeBasis::full(
            Arc::clone(meta.basis),
            Arc::clone(meta.active_cuts),
        )),
        origin: meta.record_pseudocost.then_some(PseudocostOrigin {
            var: meta.bvar,
            dir: BranchDir::Up,
            parent_lp_obj: meta.parent_lp_obj,
            parent_frac: frac_up,
        }),
        branch_origin: meta.branch_origin,
    };
    *next_node_id += 1;
    (left, right)
}

pub(super) fn compute_var_locks(lp: &LpProblem) -> (Vec<u32>, Vec<u32>) {
    let mut down = vec![0u32; lp.num_cols];
    let mut up = vec![0u32; lp.num_cols];
    for i in 0..lp.num_rows {
        let has_lhs = lp.row_lhs[i].is_finite();
        let has_rhs = lp.row_rhs[i].is_finite();
        for pos in lp.row_starts[i]..lp.row_starts[i + 1] {
            let j = lp.row_cols[pos];
            let a = lp.row_vals[pos];
            if a > 1e-12 {
                if has_rhs {
                    up[j] += 1;
                }
                if has_lhs {
                    down[j] += 1;
                }
            } else if a < -1e-12 {
                if has_rhs {
                    down[j] += 1;
                }
                if has_lhs {
                    up[j] += 1;
                }
            }
        }
    }
    (down, up)
}

pub(super) fn is_integer_feasible(primal: &[f64], int_vars: &[usize]) -> bool {
    int_vars
        .iter()
        .all(|&j| (primal[j] - primal[j].round()).abs() <= INT_TOL)
}

#[inline]
pub(super) fn is_strictly_fractional_in_bounds(x: f64, lb: f64, ub: f64, tol: f64) -> bool {
    let (fl, cl) = (x.floor(), x.ceil());
    (x - fl).min(cl - x) > tol && fl + 0.5 < cl && fl >= lb - BOUND_TOL && cl <= ub + BOUND_TOL
}

pub(super) fn has_sub_int_fractional(
    primal: &[f64],
    lb: &[f64],
    ub: &[f64],
    int_vars: &[usize],
) -> bool {
    int_vars
        .iter()
        .any(|&j| is_strictly_fractional_in_bounds(primal[j], lb[j], ub[j], SUB_INT_TOL))
}

pub(super) fn collect_fractional_vars(
    int_vars: &[usize],
    primal: &[f64],
    node_bounds: (&[f64], &[f64]),
    pc: &Pseudocosts,
) -> (Vec<(usize, f64, f64)>, f64) {
    let mut fracs: Vec<(usize, f64, f64)> = Vec::new();
    let mut max_pscore = 0.0_f64;
    for &j in int_vars {
        let x = primal[j];
        let (f_down, f_up) = (x - x.floor(), x.ceil() - x);
        if f_down.min(f_up) > INT_TOL {
            let pscore = pc.product_score(j, f_down);
            max_pscore = max_pscore.max(pscore);
            fracs.push((j, f_down, pscore));
        }
    }
    if fracs.is_empty() {
        let (node_lb, node_ub) = node_bounds;
        for &j in int_vars {
            let x = primal[j];
            if is_strictly_fractional_in_bounds(x, node_lb[j], node_ub[j], SUB_INT_TOL) {
                let f_down = x - x.floor();
                let pscore = pc.product_score(j, f_down);
                max_pscore = max_pscore.max(pscore);
                fracs.push((j, f_down, pscore));
            }
        }
    }
    (fracs, max_pscore)
}

pub(super) fn select_plunge_branch_var(
    int_vars: &[usize],
    primal: &[f64],
    node_bounds: (&[f64], &[f64]),
    pseudocosts: &Pseudocosts,
    max_activity: f64,
    activity: &[f64],
) -> Option<usize> {
    let mut best: Option<(usize, f64, f64)> = None;
    let (fracs, max_pscore) = collect_fractional_vars(int_vars, primal, node_bounds, pseudocosts);
    let w = if max_pscore > 1e-6 {
        0.15 * max_pscore
    } else {
        1.0
    };
    for (j, f_down, mut score) in fracs {
        if max_activity > 0.0 && j < activity.len() {
            score += w * (activity[j] / max_activity);
        }
        let better = match best {
            None => true,
            Some((bj, bf, bs)) => {
                score
                    .total_cmp(&bs)
                    .then_with(|| (bf - 0.5).abs().total_cmp(&(f_down - 0.5).abs()))
                    .then_with(|| bj.cmp(&j))
                    == Ordering::Greater
            }
        };
        if better {
            best = Some((j, f_down, score));
        }
    }
    best.map(|(j, _, _)| j)
}

pub(super) fn apply_node_bounds(
    root_lb: &[f64],
    root_ub: &[f64],
    changes: &[BoundChange],
    node_lb: &mut [f64],
    node_ub: &mut [f64],
) -> bool {
    node_lb.copy_from_slice(root_lb);
    node_ub.copy_from_slice(root_ub);
    for bc in changes {
        let c = bc.col as usize;
        if bc.is_lower {
            node_lb[c] = node_lb[c].max(bc.bound);
        } else {
            node_ub[c] = node_ub[c].min(bc.bound);
        }
        if node_lb[c] > node_ub[c] + BOUND_TOL {
            return false;
        }
    }
    true
}

pub(super) fn node_safe_dual(sol: &LpSolution, dual: f64, sense: ObjSense, integral: bool) -> f64 {
    let db = sol
        .safe_dual_bound
        .map_or(dual, |d| d.to_min(sense).value());
    round_min_dual(db.max(dual), integral)
}

pub(super) const fn to_min_obj(sense: ObjSense, orig_obj: f64) -> f64 {
    match sense {
        ObjSense::Minimize => orig_obj,
        ObjSense::Maximize => -orig_obj,
    }
}

/// Returns `true` iff every feasible integer solution is guaranteed to have an integer objective value.
pub(super) fn is_objective_integral(problem: &MipProblem) -> bool {
    let mut err_bound = (problem.obj_offset - problem.obj_offset.round()).abs();
    if !err_bound.is_finite() || err_bound > 1e-9 {
        return false;
    }
    for var in &problem.vars {
        if var.obj == 0.0 {
            continue;
        }
        if !var.obj.is_finite() || !matches!(var.var_type, VarType::Binary | VarType::Integer) {
            return false;
        }
        let diff = (var.obj - var.obj.round()).abs();
        if diff == 0.0 {
            continue;
        }
        if !var.lb.is_finite() || !var.ub.is_finite() {
            return false;
        }
        err_bound += diff * var.lb.abs().max(var.ub.abs());
        if !err_bound.is_finite() || err_bound > 1e-9 {
            return false;
        }
    }
    true
}

/// Safely rounds up a minimization lower bound when the objective is provably integral.
pub(super) fn round_min_dual(min_dual: f64, obj_is_integral: bool) -> f64 {
    if obj_is_integral && min_dual.is_finite() && min_dual.abs() < 1e14 {
        (min_dual - 1e-5).ceil()
    } else {
        min_dual
    }
}

pub(super) fn gap_closed(inc_min_obj: f64, dual_min_bound: f64) -> bool {
    crate::types::min_obj_gap_closed(inc_min_obj, dual_min_bound)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::Variable;

    fn single_var_prob(var_type: VarType, lb: f64, ub: f64, obj: f64) -> MipProblem {
        MipProblem::new(
            "int_obj_test".into(),
            "obj".into(),
            ObjSense::Minimize,
            0.0,
            vec![Variable {
                name: "x".into(),
                var_type,
                lb,
                ub,
                obj,
            }],
            Vec::new(),
        )
    }

    #[test]
    fn objective_integrality_rejects_near_integer_on_large_or_unbounded_domain() {
        // 1.0000000005 * 1e9 = 1e9 + 0.5 (half-integer!) — must NOT be certified integral.
        let large_dom = single_var_prob(VarType::Integer, 0.0, 1e9, 1.000_000_000_5);
        assert!(!is_objective_integral(&large_dom));

        // Near-integer coefficient on an unbounded integer variable must NOT be certified integral.
        let unbounded_near = single_var_prob(VarType::Integer, 0.0, f64::INFINITY, 1.000_000_000_5);
        assert!(!is_objective_integral(&unbounded_near));

        // Tiny nonzero coefficient on a continuous variable must NOT be certified integral.
        let tiny_cont = single_var_prob(VarType::Continuous, 0.0, f64::INFINITY, 1e-13);
        assert!(!is_objective_integral(&tiny_cont));

        // Exact integer coefficient on an unbounded integer variable IS integral.
        let exact_unbounded = single_var_prob(VarType::Integer, 0.0, f64::INFINITY, 3.0);
        assert!(is_objective_integral(&exact_unbounded));

        // Tiny drift on a binary variable with total domain error <= 1e-9 IS safely integral.
        let tiny_bin = single_var_prob(VarType::Binary, 0.0, 1.0, 1.0 + 1e-12);
        assert!(is_objective_integral(&tiny_bin));
    }

    fn multi_var_prob(sense: ObjSense, offset: f64, vars: Vec<Variable>) -> MipProblem {
        MipProblem::new(
            "lattice_test".into(),
            "obj".into(),
            sense,
            offset,
            vars,
            Vec::new(),
        )
    }

    fn mk_var(name: &str, var_type: VarType, lb: f64, ub: f64, obj: f64) -> Variable {
        Variable {
            name: name.into(),
            var_type,
            lb,
            ub,
            obj,
        }
    }

    #[test]
    fn exact_obj_lattice_detects_integer_and_dyadic_gcds_and_rounds_dual() {
        let int_prob = multi_var_prob(
            ObjSense::Minimize,
            0.0,
            vec![
                mk_var("x0", VarType::Integer, 0.0, 10.0, 15.0),
                mk_var("x1", VarType::Binary, 0.0, 1.0, 25.0),
                mk_var("x2", VarType::Integer, -5.0, 5.0, -10.0),
            ],
        );
        let lat_int = detect_exact_obj_lattice(&int_prob);
        assert_eq!(
            lat_int,
            Some(ObjLattice {
                step: 5.0,
                offset: 0.0
            })
        );
        assert_eq!(round_min_dual_to_lattice(11.1, lat_int), 15.0);
        // Must not over-round an exact lattice point with tiny LP noise.
        assert!(round_min_dual_to_lattice(10.000_001, lat_int) < 10.01);

        let dyadic_prob = multi_var_prob(
            ObjSense::Minimize,
            0.25,
            vec![
                mk_var("y0", VarType::Integer, 0.0, 10.0, 0.5),
                mk_var("y1", VarType::Integer, 0.0, 10.0, 1.5),
                mk_var("y2", VarType::Binary, 0.0, 1.0, -2.5),
            ],
        );
        let lat_dyadic = detect_exact_obj_lattice(&dyadic_prob);
        assert_eq!(
            lat_dyadic,
            Some(ObjLattice {
                step: 0.5,
                offset: 0.25
            })
        );
        assert_eq!(round_min_dual_to_lattice(1.1, lat_dyadic), 1.25);

        let dyadic_zero_off = multi_var_prob(
            ObjSense::Minimize,
            0.0,
            vec![
                mk_var("z0", VarType::Integer, 0.0, 10.0, 0.5),
                mk_var("z1", VarType::Integer, 0.0, 10.0, 1.5),
                mk_var("z2", VarType::Integer, 0.0, 10.0, -2.5),
            ],
        );
        let lat_half = detect_exact_obj_lattice(&dyadic_zero_off);
        assert_eq!(
            lat_half,
            Some(ObjLattice {
                step: 0.5,
                offset: 0.0
            })
        );
        assert_eq!(round_min_dual_to_lattice(1.1, lat_half), 1.5);

        // Maximize with offset: feasible values are 0.3 + 5*z -> min-space offset is -0.3.
        let max_prob = multi_var_prob(
            ObjSense::Maximize,
            0.3,
            vec![
                mk_var("m0", VarType::Integer, 0.0, 10.0, 5.0),
                mk_var("m1", VarType::Integer, 0.0, 10.0, 10.0),
            ],
        );
        let lat_max = detect_exact_obj_lattice(&max_prob);
        assert_eq!(
            lat_max,
            Some(ObjLattice {
                step: 5.0,
                offset: -0.3
            })
        );
        // LP max upper bound 14.1 -> min_dual = -14.1 -> rounds to -10.3 (orig max dual 10.3).
        assert!((round_min_dual_to_lattice(-14.1, lat_max) - (-10.3)).abs() < 1e-12);
    }

    #[test]
    fn exact_obj_lattice_rejects_near_integer_and_continuous_objectives() {
        // Adversarial near-integer c = [1.0000000005, 2.0] on large variable ub = 1e9.
        let near_int = multi_var_prob(
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".into(),
                    var_type: VarType::Integer,
                    lb: 0.0,
                    ub: 1e9,
                    obj: 1.000_000_000_5,
                },
                Variable {
                    name: "x1".into(),
                    var_type: VarType::Integer,
                    lb: 0.0,
                    ub: 1e9,
                    obj: 2.0,
                },
            ],
        );
        assert_eq!(detect_exact_obj_lattice(&near_int), None);
        assert_eq!(round_min_dual_to_lattice(11.1, None), 11.1);

        // Continuous variable with nonzero objective MUST be rejected.
        let cont_obj = multi_var_prob(
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".into(),
                    var_type: VarType::Integer,
                    lb: 0.0,
                    ub: 10.0,
                    obj: 10.0,
                },
                Variable {
                    name: "c0".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: 5.0,
                },
            ],
        );
        assert_eq!(detect_exact_obj_lattice(&cont_obj), None);

        // Continuous variable with ZERO objective is allowed.
        let cont_zero = multi_var_prob(
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "x0".into(),
                    var_type: VarType::Integer,
                    lb: 0.0,
                    ub: 10.0,
                    obj: 10.0,
                },
                Variable {
                    name: "c0".into(),
                    var_type: VarType::Continuous,
                    lb: 0.0,
                    ub: 10.0,
                    obj: 0.0,
                },
            ],
        );
        assert_eq!(
            detect_exact_obj_lattice(&cont_zero),
            Some(ObjLattice {
                step: 10.0,
                offset: 0.0
            })
        );
    }

    #[test]
    fn pseudocost_aging_preserves_exact_means_and_reliability_floor() {
        let mut pc = Pseudocosts::new(3);
        for _ in 0..10 {
            pc.record(0, BranchDir::Down, 5.0, 0.5);
            pc.record(0, BranchDir::Up, 2.0, 0.5);
        }
        for _ in 0..3 {
            pc.record(1, BranchDir::Down, 3.0, 0.5);
            pc.record(1, BranchDir::Up, 3.0, 0.5);
        }
        for _ in 0..5 {
            pc.record(2, BranchDir::Down, 4.0, 0.5);
            pc.record(2, BranchDir::Up, 6.0, 0.5);
        }

        let mut unaged = pc.clone();
        pc.age_weights(2_000);
        assert_eq!(pc.last_refresh_nodes(), 2_000);

        assert!((pc.avg_down(0) - 10.0).abs() < 1e-12);
        assert!((pc.avg_up(0) - 4.0).abs() < 1e-12);
        assert!((pc.avg_down(2) - 8.0).abs() < 1e-12);
        assert!((pc.avg_up(2) - 12.0).abs() < 1e-12);

        assert!(!pc.is_unreliable(0));
        assert!(pc.is_unreliable(1));
        assert!(!pc.is_unreliable(2));

        pc.record(0, BranchDir::Down, 50.0, 0.5);
        unaged.record(0, BranchDir::Down, 50.0, 0.5);
        assert!(pc.avg_down(0) > unaged.avg_down(0) + 5.0);
    }
}
