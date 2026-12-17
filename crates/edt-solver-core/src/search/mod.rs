//! Exact deterministic Branch-and-Bound MIP search with warm-started Dual Simplex.
//!
//! Features:
//! - Compact delta bound representation + `Arc<Basis>` warm-starting.
//! - Hybrid bounded plunging + deterministic best-first (`BinaryHeap` by `(dual_bound, NodeId)`).
//! - Fast node-level FBBT + conflict clause unit propagation before LP solves.
//! - Reliability branching (limited strong branching + pseudocost/VSIDS hybrid scoring).
//! - Reduced-cost fixing at root and child nodes, plus true root restarts.
//! - Root and periodic primal heuristics (rounding, diving, Feasibility Jump, RENS, RINS, 1-opt polish).

mod branching;
mod conflict;
mod conflict_farkas;
mod conflict_trail;
mod conflict_uip;
pub mod diving;
mod fbbt;
mod fbbt_watch;
pub mod feas_jump;
mod feas_pump;
mod heur_schedule;
pub mod heuristics;
mod in_tree_heur;
mod leaf;
pub mod local_mip;
mod local_mip_model;
mod local_mip_moves;
mod node;
mod parallel;
mod parallel_pool;
pub mod polish;
mod replay;
mod restart;
mod root;
mod root_heuristics;
mod root_local_mip;
mod root_lp;
mod root_rc;
mod submip;
mod symmetry;
mod symmetry_detect;
mod symmetry_model;
mod symmetry_verify;
mod telemetry;
mod types;
mod worker;

pub use crate::search::types::{CutHook, SearchConfig, SearchOutput, SearchProblem};

use crate::budget::Budget;
use crate::index::NodeId;
use crate::lp::{Basis, DualSimplexSolver, LpProblem};
use crate::paranoia::DebugSolution;
use crate::presolve::PresolveMap;
use crate::problem::MipProblem;
use crate::replay_trace::{ReplayHeader, ReplayRecorder};
use crate::search::branching::{PseudocostVariance, SbScratch};
use crate::search::conflict::{
    ConflictModel, ConflictPool, ConflictWorkspace, FarkasLearnResult, WatchState,
    learn_conflict_from_node, learn_farkas_conflict,
};
use crate::search::conflict_uip::{UipLearnResult, analyze_fbbt_uip_conflict};
use crate::search::fbbt::FbbtWork;
use crate::search::heur_schedule::InTreeHeurState;
use crate::search::node::run_serial_node_step;
use crate::search::parallel::run_parallel_batch_step;
use crate::search::parallel_pool::ParallelTreePool;
use crate::search::replay::init_replay_state;
use crate::search::restart::{
    RestartExec, RestartState, maybe_run_search_restart, seed_root_children,
};
use crate::search::root::{RootEnv, RootOutcome, RootReady, solve_root_with_restarts};
use crate::search::symmetry::SymmetryData;
use crate::search::telemetry::SearchMetrics;
use crate::search::types::{
    IncumbentTracker, Pseudocosts, SearchNode, gap_closed, is_objective_integral, to_min_obj,
};
use crate::stats::{SolveStatus, TraceEvent};
use std::collections::BinaryHeap;
use std::sync::Arc;

const INT_TOL: f64 = 1e-6;
const SUB_INT_TOL: f64 = 1e-12;
const BOUND_TOL: f64 = 1e-9;
const FEAS_TOL: f64 = 1e-6;
const ABS_GAP_TOL: f64 = 1e-6;
const REL_GAP_TOL: f64 = 1e-6;
const MAX_PLUNGE_DEPTH: u32 = 10;
const STRONG_BRANCH_MAX_CANDS: usize = 6;
const STRONG_BRANCH_ITER_LIMIT: u64 = 60;
const STRONG_BRANCH_RELIABLE_CNT: u32 = 4;
const MAX_ROOT_RESTARTS: u32 = 5;
const MAX_CONFLICT_CLAUSES: usize = 4_096;
const MAX_CONFLICT_DEPTH: u32 = 256;
const MAX_UNRESOLVED_NODES: usize = 1_024;

/// Immutable search environment shared throughout the B&B tree.
struct TreeEnv<'a> {
    orig_problem: &'a MipProblem,
    config: &'a SearchConfig,
    debug_sol: Option<&'a DebugSolution>,
    budget: Budget,
    obj_is_integral: bool,
    effective_node_limit: Option<u64>,
    num_workers: usize,
}

/// Mutable state owned by the B&B tree loop.
struct TreeState {
    reduced: MipProblem,
    map: PresolveMap,
    lp: LpProblem,
    lp_solver: DualSimplexSolver,
    int_vars: Vec<usize>,
    down_locks: Vec<u32>,
    up_locks: Vec<u32>,
    has_continuous: bool,
    root_lb: Vec<f64>,
    root_ub: Vec<f64>,
    node_lb: Vec<f64>,
    node_ub: Vec<f64>,
    sb_scratch: SbScratch,
    fbbt: FbbtWork,
    symmetry: SymmetryData,
    conflicts: ConflictPool,
    conflict_ws: ConflictWorkspace,
    pseudocosts: Pseudocosts,
    pc_var: PseudocostVariance,
    restart: RestartState,
    root_basis: Option<Arc<Basis>>,
    sb_lp_iters: u64,
    global_unit_fixings: usize,
    last_global_prop_fixings: usize,
    open_nodes: BinaryHeap<SearchNode>,
    unresolved_nodes: Vec<SearchNode>,
    next_node_id: u64,
    nodes_processed: u64,
    root_min_dual: f64,
    inc: IncumbentTracker,
    metrics: SearchMetrics,
    trace: Vec<TraceEvent>,
    par_pool: Option<ParallelTreePool>,
    carried_plunge: Vec<Option<SearchNode>>,
    carry_steps: Vec<u32>,
    slot_watches: Vec<WatchState>,
    active_plunge: Option<SearchNode>,
    plunge_steps: u32,
    incomplete: bool,
    worker_failed: bool,
    lost_node_min_dual: Option<f64>,
    stop_reason: SolveStatus,
    last_log_nodes: u64,
    next_par_rins_nodes: u64,
    heur: InTreeHeurState,
    replay: Option<ReplayRecorder>,
    replay_base_lb: Vec<f64>,
    replay_base_ub: Vec<f64>,
}

impl TreeState {
    fn from_root(
        ready: RootReady,
        num_workers: usize,
        replay_header: Option<ReplayHeader>,
    ) -> (Self, Vec<f64>, Arc<Basis>, f64) {
        let n = ready.reduced.num_vars();
        let root_lb = ready.lp.col_lb.clone();
        let root_ub = ready.lp.col_ub.clone();
        let (replay, replay_base_lb, replay_base_ub) =
            init_replay_state(replay_header, &ready, &root_lb, &root_ub);
        let mut conflicts = ConflictPool::new(n);
        for &(c0, v0, c1, v1) in &ready.init_conflicts {
            if c0 < n && c1 < n && c0 != c1 {
                conflicts.add_clause(vec![(c0 as u32, v0), (c1 as u32, v1)]);
            }
        }
        let num_slots = if num_workers > 1 { num_workers * 2 } else { 0 };
        let carried_plunge = vec![None; num_slots];
        let carry_steps = vec![0u32; num_slots];
        let slot_watches = (0..num_slots).map(|_| WatchState::new(n)).collect();
        let root_basis = Arc::new(ready.root_sol.basis);
        let root_primal = ready.root_sol.primal;
        let root_obj = ready.root_sol.obj_value;
        let conflict_ws = ConflictWorkspace::new(&root_lb, &root_ub);

        let init_heur = InTreeHeurState::new(ready.metrics.lp_iters, ready.inc.min_obj);
        let restart = RestartState::new(
            &ready.int_vars,
            &root_lb,
            &root_ub,
            conflicts.len(),
            ready.root_min_dual,
        );
        let sb_scratch = SbScratch::new(n, ready.lp.num_rows);
        let state = Self {
            reduced: ready.reduced,
            map: ready.map,
            lp: ready.lp,
            lp_solver: ready.lp_solver,
            int_vars: ready.int_vars,
            down_locks: ready.down_locks,
            up_locks: ready.up_locks,
            has_continuous: ready.has_continuous,
            node_lb: root_lb.clone(),
            node_ub: root_ub.clone(),
            sb_scratch,
            root_lb,
            root_ub,
            fbbt: ready.fbbt,
            symmetry: ready.symmetry,
            conflicts,
            conflict_ws,
            pseudocosts: Pseudocosts::new(n),
            pc_var: PseudocostVariance::new(n),
            restart,
            root_basis: Some(Arc::clone(&root_basis)),
            sb_lp_iters: 0,
            global_unit_fixings: 0,
            last_global_prop_fixings: 0,
            open_nodes: BinaryHeap::new(),
            unresolved_nodes: Vec::new(),
            next_node_id: 1,
            nodes_processed: 1,
            root_min_dual: ready.root_min_dual,
            inc: ready.inc,
            metrics: ready.metrics,
            trace: ready.trace,
            par_pool: None,
            carried_plunge,
            carry_steps,
            slot_watches,
            active_plunge: None,
            plunge_steps: 0,
            incomplete: false,
            worker_failed: false,
            lost_node_min_dual: None,
            stop_reason: SolveStatus::TimeLimit,
            last_log_nodes: 0,
            next_par_rins_nodes: 256,
            heur: init_heur,
            replay,
            replay_base_lb,
            replay_base_ub,
        };
        (state, root_primal, root_basis, root_obj)
    }

    fn maybe_propagate_global_units(&mut self) -> bool {
        if self.global_unit_fixings >= self.last_global_prop_fixings + 4 {
            self.last_global_prop_fixings = self.global_unit_fixings;
            if !self.fbbt.propagate_all_with_conflicts(
                &self.reduced,
                &self.lp,
                &mut self.root_lb,
                &mut self.root_ub,
                &mut self.conflicts,
            ) {
                return false;
            }
            self.conflicts
                .notify_root_fix(0, &self.root_lb, &self.root_ub);
        }
        true
    }

    pub(super) fn handle_fbbt_infeasible(&mut self, env: &TreeEnv<'_>, node: &SearchNode) -> bool {
        if node.depth > MAX_CONFLICT_DEPTH {
            return false;
        }
        let model = ConflictModel {
            reduced: &self.reduced,
            map: &self.map,
            lp: &self.lp,
            debug_sol: env.debug_sol,
        };
        match analyze_fbbt_uip_conflict(
            &model,
            &mut self.root_lb,
            &mut self.root_ub,
            (&self.node_lb, &self.node_ub),
            &mut self.fbbt.trail,
            &mut self.conflicts,
        ) {
            UipLearnResult::GlobalInfeasible => return true,
            UipLearnResult::UnitFixed => {
                self.global_unit_fixings += 1;
                return !self.maybe_propagate_global_units();
            }
            UipLearnResult::ClauseAdded => {}
            UipLearnResult::NoClause => learn_conflict_from_node(
                &model,
                &mut self.root_lb,
                &mut self.root_ub,
                &node.bound_changes,
                true,
                &mut self.conflict_ws,
                (&mut self.fbbt, &mut self.conflicts),
            ),
        }
        false
    }

    fn handle_lp_infeasible(
        &mut self,
        env: &TreeEnv<'_>,
        node: &SearchNode,
        farkas_ray: Option<&[(usize, f64)]>,
        w_bounds: (&[f64], &[f64]),
        use_trail: bool,
    ) -> bool {
        let model = ConflictModel {
            reduced: &self.reduced,
            map: &self.map,
            lp: &self.lp,
            debug_sol: env.debug_sol,
        };
        let mut learned_via_farkas = false;
        if let Some(ray) = farkas_ray {
            let trail = use_trail.then_some(&mut self.fbbt.trail);
            match learn_farkas_conflict(
                &model,
                ray,
                (&mut self.root_lb, &mut self.root_ub),
                w_bounds,
                trail,
                &mut self.conflict_ws,
                &mut self.conflicts,
            ) {
                FarkasLearnResult::GlobalInfeasible => return true,
                FarkasLearnResult::UnitFixed => {
                    learned_via_farkas = true;
                    self.global_unit_fixings += 1;
                }
                FarkasLearnResult::ClauseAdded => learned_via_farkas = true,
                FarkasLearnResult::NoClause => {}
            }
        }
        if !learned_via_farkas && node.depth <= MAX_CONFLICT_DEPTH {
            learn_conflict_from_node(
                &model,
                &mut self.root_lb,
                &mut self.root_ub,
                &node.bound_changes,
                false,
                &mut self.conflict_ws,
                (&mut self.fbbt, &mut self.conflicts),
            );
        }
        !self.maybe_propagate_global_units()
    }

    #[inline]
    pub(super) fn carried_plunge_count(&self) -> usize {
        self.carried_plunge.iter().filter(|s| s.is_some()).count()
    }

    #[inline]
    pub(super) fn total_open_nodes(&self) -> usize {
        self.open_nodes.len()
            + usize::from(self.active_plunge.is_some())
            + self.carried_plunge_count()
    }

    #[inline]
    pub(super) fn record_open_nodes(&mut self) {
        let open = self.total_open_nodes();
        if open > self.metrics.telemetry.search.peak_open_nodes {
            self.metrics.telemetry.search.peak_open_nodes = open;
        }
    }

    pub(super) fn record_unresolved_dual_node(
        &mut self,
        id: NodeId,
        depth: u32,
        dual_bound: f64,
    ) -> bool {
        self.record_unresolved_node(SearchNode::unresolved_dual(id, depth, dual_bound))
    }

    pub(super) fn record_unresolved_node(&mut self, node: SearchNode) -> bool {
        self.metrics.telemetry.search.numerical_errors += 1;
        if self
            .inc
            .min_obj
            .is_some_and(|bm| gap_closed(bm, node.dual_bound))
        {
            self.metrics.telemetry.search.nodes_pruned_bound += 1;
            self.metrics.telemetry.search.unresolved_nodes_fathomed += 1;
            return false;
        }
        self.unresolved_nodes.push(node);
        if self.unresolved_nodes.len() >= MAX_UNRESOLVED_NODES {
            self.incomplete = true;
            self.stop_reason = SolveStatus::Unknown;
            return true;
        }
        false
    }

    pub(super) fn fathom_unresolved_nodes(&mut self) {
        if self.unresolved_nodes.is_empty() {
            return;
        }
        let Some(best_min) = self.inc.min_obj else {
            return;
        };
        let before = self.unresolved_nodes.len();
        self.unresolved_nodes
            .retain(|n| !gap_closed(best_min, n.dual_bound));
        let fathomed = (before - self.unresolved_nodes.len()) as u64;
        if fathomed > 0 {
            self.metrics.telemetry.search.nodes_pruned_bound += fathomed;
            self.metrics.telemetry.search.unresolved_nodes_fathomed += fathomed;
        }
    }

    pub(super) fn try_accept_incumbent(
        &mut self,
        orig_problem: &MipProblem,
        orig_vals: Vec<f64>,
        node_id: NodeId,
        budget: Budget,
    ) -> bool {
        let accepted =
            self.inc
                .try_accept(orig_problem, orig_vals, node_id, budget, &mut self.trace);
        if accepted {
            self.fathom_unresolved_nodes();
        }
        accepted
    }

    pub(super) fn current_dual_bound(&self, extra_node_dual: Option<f64>) -> f64 {
        let mut min_db = extra_node_dual.unwrap_or(f64::INFINITY);
        if let Some(ref p_node) = self.active_plunge {
            min_db = min_db.min(p_node.dual_bound);
        }
        for c_node in self.carried_plunge.iter().flatten() {
            min_db = min_db.min(c_node.dual_bound);
        }
        if let Some(top) = self.open_nodes.peek() {
            min_db = min_db.min(top.dual_bound);
        }
        for u in &self.unresolved_nodes {
            min_db = min_db.min(u.dual_bound);
        }
        if let Some(lost_db) = self.lost_node_min_dual {
            min_db = min_db.min(lost_db);
        }
        if !min_db.is_finite() {
            min_db = self.root_min_dual;
        }
        min_db
    }

    fn finish(mut self) -> SearchOutput {
        self.par_pool = None;
        self.fathom_unresolved_nodes();
        self.fathom_carried_plunge();
        self.metrics.telemetry.search.unresolved_nodes_remaining = self.unresolved_nodes.len();
        self.metrics
            .telemetry
            .lp
            .merge(&self.lp_solver.take_telemetry());
        self.lp.col_lb = std::mem::take(&mut self.root_lb);
        self.lp.col_ub = std::mem::take(&mut self.root_ub);
        let replay_trace = self.replay.take().map(ReplayRecorder::finish);

        let mut out = if !self.incomplete
            && !self.worker_failed
            && self.active_plunge.is_none()
            && self.carried_plunge_count() == 0
            && self.open_nodes.is_empty()
            && self.unresolved_nodes.is_empty()
        {
            if let Some(p) = self.inc.orig_obj {
                self.metrics.finish(
                    SolveStatus::Optimal,
                    Some(p),
                    Some(p),
                    self.inc.orig_sol,
                    self.nodes_processed,
                    self.trace,
                )
            } else {
                self.metrics.finish(
                    SolveStatus::Infeasible,
                    None,
                    None,
                    None,
                    self.nodes_processed,
                    self.trace,
                )
            }
        } else {
            let mut min_db = self.current_dual_bound(None);
            if let Some(best_min) = self.inc.min_obj {
                min_db = min_db.min(best_min);
            }
            let status =
                if self.worker_failed || (!self.incomplete && !self.unresolved_nodes.is_empty()) {
                    SolveStatus::Unknown
                } else {
                    self.stop_reason
                };
            let orig_db = self.lp.to_orig_obj(min_db);
            self.metrics.finish(
                status,
                self.inc.orig_obj,
                Some(orig_db),
                self.inc.orig_sol,
                self.nodes_processed,
                self.trace,
            )
        };
        out.replay_trace = replay_trace;
        out
    }
}

/// Runs exact Branch-and-Bound on `prob.reduced` (mapped to `prob.orig` via `prob.map`).
#[must_use]
pub fn run_branch_and_bound(
    prob: &SearchProblem<'_>,
    config: &SearchConfig,
    debug_sol: Option<&DebugSolution>,
    budget: Budget,
    trace: Vec<TraceEvent>,
    cut_hook: Option<CutHook<'_>>,
) -> SearchOutput {
    run_branch_and_bound_with_replay(prob, config, debug_sol, budget, trace, cut_hook, None)
}

/// Runs exact Branch-and-Bound with optional opt-in counterfactual replay trace recording.
#[must_use]
pub fn run_branch_and_bound_with_replay(
    prob: &SearchProblem<'_>,
    config: &SearchConfig,
    debug_sol: Option<&DebugSolution>,
    budget: Budget,
    trace: Vec<TraceEvent>,
    cut_hook: Option<CutHook<'_>>,
    replay_header: Option<ReplayHeader>,
) -> SearchOutput {
    let obj_is_integral = is_objective_integral(prob.orig);
    let root_env = RootEnv {
        orig_problem: prob.orig,
        config,
        debug_sol,
        budget,
        obj_is_integral,
    };
    let mut ready = match solve_root_with_restarts(&root_env, *prob, trace, cut_hook) {
        RootOutcome::Finished(mut out) => {
            out.replay_trace = replay_header.map(|h| ReplayRecorder::new(h).finish());
            return *out;
        }
        RootOutcome::Ready(r) => *r,
    };
    let ready_dbg = ready.debug_sol.take();

    let env = TreeEnv {
        orig_problem: prob.orig,
        config,
        debug_sol: ready_dbg.as_ref().or(debug_sol),
        budget,
        obj_is_integral,
        effective_node_limit: match (budget.node_limit(), config.max_nodes) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        },
        num_workers: config.threads.max(1),
    };
    let (mut st, root_primal, root_basis, root_obj) =
        TreeState::from_root(ready, env.num_workers, replay_header);

    let root_min_obj = to_min_obj(prob.orig.obj_sense, root_obj);
    if !seed_root_children(&env, &mut st, &root_primal, &root_basis, root_min_obj) {
        return st.finish();
    }

    loop {
        match maybe_run_search_restart(&env, &mut st) {
            RestartExec::TreeFinished => break,
            RestartExec::Restarted => continue,
            RestartExec::NoRestart => {}
        }
        if env.num_workers > 1 && st.nodes_processed >= 32 && st.total_open_nodes() >= 2 {
            match run_parallel_batch_step(&env, &mut st) {
                LoopControl::Break => break,
                LoopControl::Continue => continue,
                LoopControl::FallthroughToSerial => {}
            }
        }
        for (slot, carry) in st.carried_plunge.iter_mut().enumerate() {
            if let Some(node) = carry.take() {
                st.open_nodes.push(node);
                st.carry_steps[slot] = 0;
            }
        }
        if matches!(run_serial_node_step(&env, &mut st), LoopControl::Break) {
            break;
        }
    }

    st.finish()
}

enum LoopControl {
    Continue,
    Break,
    FallthroughToSerial,
}

fn check_stop_limits(env: &TreeEnv<'_>, st: &mut TreeState) -> bool {
    if env.budget.is_work_exceeded() {
        st.incomplete = true;
        st.stop_reason = SolveStatus::WorkLimit;
        return true;
    }
    if env.budget.is_time_exceeded() {
        st.incomplete = true;
        st.stop_reason = SolveStatus::TimeLimit;
        return true;
    }
    if env
        .effective_node_limit
        .is_some_and(|cap| st.nodes_processed >= cap)
    {
        st.incomplete = true;
        st.stop_reason = SolveStatus::NodeLimit;
        return true;
    }
    if env.budget.lp_iters_exceeded(st.metrics.lp_iters) {
        st.incomplete = true;
        st.stop_reason = SolveStatus::IterationLimit;
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::ColIdx;
    use crate::presolve::{PresolveStatus, presolve_mip_with_options};
    use crate::problem::{ConstraintRow, ObjSense, RowSense, VarType, Variable};
    use crate::search::types::BranchDir;
    use crate::toggles::SolverToggles;

    #[test]
    fn parallel_bnb_matches_single_thread_and_is_repeatable() {
        let mut vars = Vec::new();
        let weights = [7.0, 6.0, 5.0, 5.0, 4.0, 4.0, 3.0, 3.0, 2.0, 2.0];
        let profits = [-11.0, -9.0, -8.0, -7.0, -6.0, -5.0, -4.0, -4.0, -3.0, -2.0];
        for (i, &profit) in profits.iter().enumerate() {
            vars.push(Variable {
                name: format!("x{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: profit,
            });
        }
        let rows = vec![
            ConstraintRow {
                name: "cap1".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 15.0,
                cols: (0..weights.len()).map(|i| ColIdx(i as u32)).collect(),
                vals: weights.to_vec(),
            },
            ConstraintRow {
                name: "cap2".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2), ColIdx(3)],
                vals: vec![1.0, 1.0, 1.0, 1.0],
            },
            ConstraintRow {
                name: "cap3".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: vec![ColIdx(4), ColIdx(5), ColIdx(6), ColIdx(7)],
                vals: vec![1.0, 1.0, 1.0, 1.0],
            },
        ];
        let prob = MipProblem::new(
            "par_test".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        );
        let pre =
            presolve_mip_with_options(&prob, None, Budget::unbounded(), &SolverToggles::default());
        assert_eq!(pre.status, PresolveStatus::Reduced);

        let run_with_threads = |threads: usize| {
            let cfg = SearchConfig {
                time_limit_s: 10.0,
                seed: 42,
                threads,
                verbose: false,
                enable_strong_branching: true,
                enable_heuristics: false,
                max_nodes: None,
                allow_submip: false,
                toggles: SolverToggles::default(),
                lp_method: crate::lp::LpMethod::Auto,
            };
            let sp = SearchProblem {
                orig: &prob,
                reduced: &pre.reduced,
                map: &pre.map,
                initial_conflicts: &pre.binary_conflicts,
            };
            run_branch_and_bound(&sp, &cfg, None, Budget::wall_clock(10.0), Vec::new(), None)
        };

        let out1 = run_with_threads(1);
        let out4a = run_with_threads(4);
        let out4b = run_with_threads(4);

        assert_eq!(out1.status, SolveStatus::Optimal);
        assert_eq!(out4a.status, SolveStatus::Optimal);
        assert_eq!(out4b.status, SolveStatus::Optimal);
        assert!(
            (out1.primal_bound.unwrap_or(0.0) - out4a.primal_bound.unwrap_or(0.0)).abs() < 1e-6
        );
        assert_eq!(out4a.nodes, out4b.nodes);
        assert_eq!(out4a.lp_iters, out4b.lp_iters);
        assert_eq!(out4a.primal_bound, out4b.primal_bound);
        assert_eq!(out4a.dual_bound, out4b.dual_bound);
    }

    fn make_50v10_style_mip() -> MipProblem {
        let n = 50usize;
        let m = 10usize;
        let mut x = 0x5010_CAFE_BABEu64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let vars: Vec<Variable> = (0..n)
            .map(|j| Variable {
                name: format!("x{j}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj: -(((next() % 19) + 5) as f64),
            })
            .collect();
        let mut rows = Vec::with_capacity(m);
        for i in 0..m {
            let mut cols = Vec::new();
            let mut vals = Vec::new();
            let mut total_w = 0.0_f64;
            for j in 0..n {
                if (i + j) % 2 == 0 || (next() % 3 == 0) {
                    let w = ((next() % 11) + 2) as f64;
                    cols.push(ColIdx(j as u32));
                    vals.push(w);
                    total_w += w;
                }
            }
            rows.push(ConstraintRow {
                name: format!("r{i}"),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: (total_w * 0.42).floor(),
                cols,
                vals,
            });
        }
        MipProblem::new(
            "synth_50v10".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn deterministic_lp_iter_limit_is_never_exceeded_on_1_and_4_threads() {
        let prob = make_50v10_style_mip();
        let pre =
            presolve_mip_with_options(&prob, None, Budget::unbounded(), &SolverToggles::default());
        assert_eq!(pre.status, PresolveStatus::Reduced);

        for cap in [500u64, 2_000u64] {
            for threads in [1usize, 4usize] {
                let cfg = SearchConfig {
                    time_limit_s: 30.0,
                    seed: 42,
                    threads,
                    verbose: false,
                    enable_strong_branching: true,
                    enable_heuristics: false,
                    max_nodes: None,
                    allow_submip: false,
                    toggles: SolverToggles::default(),
                    lp_method: crate::lp::LpMethod::Auto,
                };
                let sp = SearchProblem {
                    orig: &prob,
                    reduced: &pre.reduced,
                    map: &pre.map,
                    initial_conflicts: &pre.binary_conflicts,
                };
                let out = run_branch_and_bound(
                    &sp,
                    &cfg,
                    None,
                    Budget::deterministic(None, Some(cap)),
                    Vec::new(),
                    None,
                );
                assert!(
                    out.lp_iters <= cap,
                    "threads={threads}, cap={cap}: lp_iters={} exceeded limit (nodes={}, status={:?})",
                    out.lp_iters,
                    out.nodes,
                    out.status
                );
            }
        }
    }

    #[test]
    fn deterministic_lp_iter_limit_holds_with_heuristics_and_submip_enabled() {
        let prob = make_50v10_style_mip();
        let pre =
            presolve_mip_with_options(&prob, None, Budget::unbounded(), &SolverToggles::default());
        assert_eq!(pre.status, PresolveStatus::Reduced);

        for cap in [300u64, 1_500u64] {
            let cfg = SearchConfig {
                time_limit_s: 30.0,
                seed: 42,
                threads: 1,
                verbose: false,
                enable_strong_branching: true,
                enable_heuristics: true,
                max_nodes: None,
                allow_submip: true,
                toggles: SolverToggles::default(),
                lp_method: crate::lp::LpMethod::Auto,
            };
            let sp = SearchProblem {
                orig: &prob,
                reduced: &pre.reduced,
                map: &pre.map,
                initial_conflicts: &pre.binary_conflicts,
            };
            let out_a = run_branch_and_bound(
                &sp,
                &cfg,
                None,
                Budget::deterministic(None, Some(cap)),
                Vec::new(),
                None,
            );
            let out_b = run_branch_and_bound(
                &sp,
                &cfg,
                None,
                Budget::deterministic(None, Some(cap)),
                Vec::new(),
                None,
            );
            assert!(
                out_a.lp_iters <= cap,
                "heuristics+submip cap={cap}: lp_iters={} exceeded limit (nodes={}, status={:?})",
                out_a.lp_iters,
                out_a.nodes,
                out_a.status
            );
            assert_eq!(out_a.lp_iters, out_b.lp_iters);
            assert_eq!(out_a.nodes, out_b.nodes);
            assert_eq!(out_a.primal_bound, out_b.primal_bound);
        }
    }

    fn make_unresolved_test_tree() -> Option<(MipProblem, TreeState)> {
        let prob = MipProblem::new(
            "unresolved_test".to_string(),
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
                Variable {
                    name: "x2".to_string(),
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
                rhs: 2.5,
                cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                vals: vec![1.0, 1.0, 1.0],
            }],
        );
        let map = PresolveMap {
            orig_num_vars: 3,
            reduced_to_orig: vec![0, 1, 2],
            fixed_values: Vec::new(),
            postsolve_ops: Vec::new(),
        };
        let cfg = SearchConfig {
            time_limit_s: 5.0,
            seed: 42,
            threads: 1,
            verbose: false,
            enable_strong_branching: false,
            enable_heuristics: false,
            max_nodes: None,
            allow_submip: false,
            toggles: SolverToggles::default(),
            lp_method: crate::lp::LpMethod::Auto,
        };
        let sp = SearchProblem {
            orig: &prob,
            reduced: &prob,
            map: &map,
            initial_conflicts: &[],
        };
        let root_env = RootEnv {
            orig_problem: &prob,
            config: &cfg,
            debug_sol: None,
            budget: Budget::unbounded(),
            obj_is_integral: true,
        };
        let root_out = solve_root_with_restarts(&root_env, sp, Vec::new(), None);
        assert!(
            matches!(root_out, RootOutcome::Ready(_)),
            "expected fractional root LP to hand off to B&B"
        );
        let RootOutcome::Ready(ready) = root_out else {
            return None;
        };
        let (st, _, _, _) = TreeState::from_root(*ready, 1, None);
        Some((prob, st))
    }

    fn dummy_unresolved_node(id: u64, dual_bound: f64) -> SearchNode {
        SearchNode {
            id: NodeId(id),
            parent_id: None,
            depth: 1,
            dual_bound,
            bound_changes: Vec::new(),
            basis: None,
            branched_var: None,
            branch_dir: BranchDir::Down,
            parent_lp_obj: dual_bound,
            parent_frac: 0.5,
        }
    }

    #[test]
    fn unresolved_numerical_node_forces_unknown_and_preserves_dual_bound() {
        let Some((prob, mut st)) = make_unresolved_test_tree() else {
            return;
        };
        assert!(!st.record_unresolved_node(dummy_unresolved_node(1, -2.5)));
        assert!(!st.incomplete);
        assert!(st.try_accept_incumbent(
            &prob,
            vec![1.0, 0.0, 0.0],
            NodeId(2),
            Budget::unbounded()
        ));
        assert_eq!(st.unresolved_nodes.len(), 1);
        assert!((st.current_dual_bound(None) - (-2.5)).abs() < 1e-9);

        let out = st.finish();
        assert_eq!(out.status, SolveStatus::Unknown);
        assert_eq!(out.primal_bound, Some(-1.0));
        assert!(out.dual_bound.is_some_and(|db| (db - (-2.5)).abs() < 1e-6));
        assert_eq!(out.telemetry.search.numerical_errors, 1);
        assert_eq!(out.telemetry.search.unresolved_nodes_fathomed, 0);
        assert_eq!(out.telemetry.search.unresolved_nodes_remaining, 1);
    }

    #[test]
    fn unresolved_numerical_node_fathomed_by_later_incumbent_proves_optimal() {
        let Some((prob, mut st)) = make_unresolved_test_tree() else {
            return;
        };
        assert!(!st.record_unresolved_node(dummy_unresolved_node(1, -2.0)));
        assert!(st.try_accept_incumbent(
            &prob,
            vec![1.0, 0.0, 0.0],
            NodeId(2),
            Budget::unbounded()
        ));
        assert_eq!(st.unresolved_nodes.len(), 1);
        assert_eq!(st.metrics.telemetry.search.unresolved_nodes_fathomed, 0);

        assert!(st.try_accept_incumbent(
            &prob,
            vec![1.0, 1.0, 0.0],
            NodeId(3),
            Budget::unbounded()
        ));
        assert_eq!(st.unresolved_nodes.len(), 0);
        assert_eq!(st.metrics.telemetry.search.unresolved_nodes_fathomed, 1);

        let out = st.finish();
        assert_eq!(out.status, SolveStatus::Optimal);
        assert_eq!(out.primal_bound, Some(-2.0));
        assert_eq!(out.dual_bound, Some(-2.0));
        assert_eq!(out.telemetry.search.numerical_errors, 1);
        assert_eq!(out.telemetry.search.unresolved_nodes_fathomed, 1);
        assert_eq!(out.telemetry.search.unresolved_nodes_remaining, 0);
    }

    #[test]
    fn unresolved_numerical_node_with_no_incumbent_never_proves_infeasible() {
        let Some((_prob, mut st)) = make_unresolved_test_tree() else {
            return;
        };
        assert!(!st.record_unresolved_node(dummy_unresolved_node(1, -2.5)));
        assert!(st.inc.orig_obj.is_none());
        assert!(st.open_nodes.is_empty());

        let out = st.finish();
        assert_eq!(out.status, SolveStatus::Unknown);
        assert!(out.primal_bound.is_none());
        assert!(out.dual_bound.is_some_and(|db| (db - (-2.5)).abs() < 1e-6));
        assert_eq!(out.telemetry.search.numerical_errors, 1);
        assert_eq!(out.telemetry.search.unresolved_nodes_remaining, 1);
    }

    #[test]
    fn unresolved_numerical_node_cap_stops_gracefully_with_unknown() {
        let Some((_prob, mut st)) = make_unresolved_test_tree() else {
            return;
        };
        for i in 1..MAX_UNRESOLVED_NODES {
            assert!(!st.record_unresolved_node(dummy_unresolved_node(i as u64, -2.5)));
        }
        assert!(
            st.record_unresolved_node(dummy_unresolved_node(MAX_UNRESOLVED_NODES as u64, -2.5))
        );
        assert!(st.incomplete);
        assert_eq!(st.stop_reason, SolveStatus::Unknown);

        let out = st.finish();
        assert_eq!(out.status, SolveStatus::Unknown);
        assert_eq!(
            out.telemetry.search.unresolved_nodes_remaining,
            MAX_UNRESOLVED_NODES
        );
    }

    #[test]
    fn record_unresolved_dual_node_fathoms_on_later_incumbent_and_stays_unknown_otherwise() {
        let Some((prob, mut st_fathom)) = make_unresolved_test_tree() else {
            return;
        };
        assert!(!st_fathom.record_unresolved_dual_node(NodeId(7), 2, -2.0));
        assert!(!st_fathom.incomplete);
        assert_eq!(st_fathom.unresolved_nodes.len(), 1);
        assert!(st_fathom.try_accept_incumbent(
            &prob,
            vec![1.0, 1.0, 0.0],
            NodeId(8),
            Budget::unbounded()
        ));
        assert_eq!(st_fathom.unresolved_nodes.len(), 0);
        let out_opt = st_fathom.finish();
        assert_eq!(out_opt.status, SolveStatus::Optimal);
        assert_eq!(out_opt.primal_bound, Some(-2.0));
        assert_eq!(out_opt.dual_bound, Some(-2.0));

        let Some((prob, mut st_unk)) = make_unresolved_test_tree() else {
            return;
        };
        assert!(!st_unk.record_unresolved_dual_node(NodeId(9), 2, -2.5));
        assert!(st_unk.try_accept_incumbent(
            &prob,
            vec![1.0, 0.0, 0.0],
            NodeId(10),
            Budget::unbounded()
        ));
        let out_unk = st_unk.finish();
        assert_eq!(out_unk.status, SolveStatus::Unknown);
        assert_eq!(out_unk.primal_bound, Some(-1.0));
        assert!(
            out_unk
                .dual_bound
                .is_some_and(|db| (db - (-2.5)).abs() < 1e-6)
        );
        assert_eq!(out_unk.telemetry.search.unresolved_nodes_remaining, 1);
    }
}
