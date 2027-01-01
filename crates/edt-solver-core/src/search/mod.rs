//! Exact deterministic Branch-and-Bound MIP search with warm-started Dual Simplex.
//!
//! Features:
//! - Compact delta bound representation + `Arc<Basis>` warm-starting.
//! - Hybrid bounded plunging + deterministic best-first (`BinaryHeap` by `(dual_bound, NodeId)`).
//! - Fast node-level FBBT + conflict clause unit propagation before LP solves.
//! - Reliability branching (limited strong branching + pseudocost/VSIDS hybrid scoring).
//! - Reduced-cost fixing at root and child nodes, plus true root restarts.
//! - Root and periodic primal heuristics (rounding, diving, Feasibility Jump, RENS, RINS, 1-opt polish).

pub mod assign_pricing;
pub mod assign_pricing_detect;
pub mod assign_pricing_dp;
pub mod assign_pricing_master;
pub mod assign_pricing_zero_loss;
pub mod assign_pricing_zero_loss_search;
mod bound_chain;
mod branching;
mod cdsearch;
mod cdsearch_prop;
mod central_round;
mod conflict;
mod conflict_dual;
mod conflict_dual_tree;
mod conflict_farkas;
mod conflict_trail;
mod conflict_uip;
pub mod diving;
mod fbbt;
mod fbbt_obj;
mod fbbt_watch;
pub mod feas_jump;
mod feas_pump;
mod heur_outcome;
mod heur_schedule;
pub mod heuristics;
mod in_tree_heur;
mod leaf;
pub mod local_mip;
mod local_mip_model;
mod local_mip_moves;
mod node;
mod node_lp;
mod node_select;
mod obj_prop;
mod obj_prop_clique;
mod obj_prop_clique_loop;
pub mod packing_heur;
mod packing_heur_solve;
mod parallel;
mod parallel_pool;
mod plunge_cache;
pub mod polish;
mod replay;
mod restart;
pub mod rins_two_round;
mod root;
mod root_dispatch;
pub(crate) mod root_dual_archive;
mod root_heur_budget;
mod root_heuristics;
mod root_local_mip;
mod root_lp;
mod root_probe;
mod root_rc;
mod root_reduction;
mod root_round_heur;
pub mod separator_blocks;
pub mod separator_cert;
pub mod separator_color;
pub mod separator_decomp;
pub mod separator_detect;
mod separator_detect_fixed;
mod submip;
mod submip_fix_adapt;
mod symmetry;
mod symmetry_cascade;
mod symmetry_detect;
mod symmetry_ir;
mod symmetry_model;
mod symmetry_orbit_fix;
mod symmetry_orbitope;
mod symmetry_remap;
mod symmetry_verify;
pub mod target_reform;
pub mod target_reform_cert;
pub mod target_reform_detect;
pub mod target_reform_enum;
pub mod target_reform_primal;
pub mod target_reform_search;
mod telemetry;
mod tree_cuts;
mod tree_root_reduce;
mod tree_sep;
mod tree_state;
mod types;
mod worker;

pub use crate::search::types::{CutHook, CutHookArgs, SearchConfig, SearchOutput, SearchProblem};

use crate::budget::Budget;
use crate::cuts::{CutScope, RootCutCache, ShadowCutPool};
use crate::lp::{Basis, DualSimplexSolver, LpProblem};
use crate::paranoia::DebugSolution;
use crate::presolve::PresolveMap;
use crate::problem::MipProblem;
use crate::replay_trace::{ReplayHeader, ReplayRecorder};
use crate::search::branching::{PseudocostVariance, SbScratch};
use crate::search::conflict::{ConflictPool, ConflictWorkspace, WatchState};
use crate::search::fbbt::FbbtWork;
use crate::search::fbbt_obj::TreeObjPropState;
use crate::search::heur_schedule::InTreeHeurState;
use crate::search::node::run_serial_node_step;
use crate::search::node_lp::check_stop_limits;
use crate::search::node_select::DualStagnationTracker;
use crate::search::obj_prop::ObjPropModel;
use crate::search::parallel::run_parallel_batch_step;
use crate::search::parallel_pool::ParallelTreePool;
use crate::search::plunge_cache::PlungeCacheState;
use crate::search::replay::init_replay_state;
use crate::search::restart::{
    RestartExec, RestartState, maybe_run_search_restart, seed_root_children,
};
use crate::search::root::{
    RootEnv, RootOutcome, RootReady, solve_root_from_resume, solve_root_with_restarts_ref,
};
use crate::search::symmetry::SymmetryData;
use crate::search::telemetry::SearchMetrics;
use crate::search::tree_cuts::{LpEpochData, TreeCutManageState, build_initial_lp_epoch};
use crate::search::tree_root_reduce::{
    ArchivedRcOutcome, EarlyTreeReduction, RootResumeState, TreeRootReductionState,
    apply_tree_archived_rc_fixing, try_early_tree_root_reduction,
};
use crate::search::types::{
    BoundChange, IncumbentTracker, ObjLattice, Pseudocosts, SearchNode, detect_exact_obj_lattice,
    is_objective_integral, to_min_obj,
};
use crate::stats::{SolveStatus, TraceEvent};
use crate::trace_log::TraceLog;
use std::collections::BinaryHeap;
use std::sync::Arc;

const INT_TOL: f64 = 1e-6;
const SUB_INT_TOL: f64 = 1e-12;
const BOUND_TOL: f64 = 1e-9;
const FEAS_TOL: f64 = 1e-6;
const MAX_PLUNGE_DEPTH: u32 = 10;
const STRONG_BRANCH_MAX_CANDS: usize = 6;
const STRONG_BRANCH_ITER_LIMIT: u64 = 60;
const STRONG_BRANCH_RELIABLE_CNT: u32 = 4;
const MAX_ROOT_RESTARTS: u32 = 4;
const MAX_CONFLICT_CLAUSES: usize = 4_096;
const MAX_CONFLICT_DEPTH: u32 = 256;
const MAX_UNRESOLVED_NODES: usize = 1_024;
const MAX_NUM_ERR_BRANCHES: usize = 64;

/// Immutable search environment shared throughout the B&B tree.
struct TreeEnv<'a> {
    orig_problem: &'a MipProblem,
    config: &'a SearchConfig,
    debug_sol: Option<&'a DebugSolution>,
    budget: Budget,
    obj_is_integral: bool,
    obj_lattice: Option<ObjLattice>,
    effective_node_limit: Option<u64>,
    num_workers: usize,
}

/// Mutable state owned by the B&B tree loop.
struct TreeState<'a, 'b> {
    reduced: MipProblem,
    map: PresolveMap,
    lp_epoch: Arc<LpEpochData>,
    lp_solver: DualSimplexSolver,
    int_vars: Vec<usize>,
    down_locks: Vec<u32>,
    up_locks: Vec<u32>,
    has_continuous: bool,
    root_lb: Vec<f64>,
    root_ub: Vec<f64>,
    node_lb: Vec<f64>,
    node_ub: Vec<f64>,
    node_changes_buf: Vec<BoundChange>,
    basis_unpack_buf: Option<Basis>,
    sb_scratch: SbScratch,
    fbbt: FbbtWork,
    symmetry: SymmetryData,
    conflicts: ConflictPool,
    conflict_ws: ConflictWorkspace,
    pseudocosts: Pseudocosts,
    pc_var: PseudocostVariance,
    restart: RestartState,
    dual_stagnation: DualStagnationTracker,
    root_basis: Option<Arc<Basis>>,
    sb_lp_iters: u64,
    global_unit_fixings: usize,
    last_global_prop_fixings: usize,
    open_nodes: BinaryHeap<SearchNode>,
    unresolved_nodes: Vec<SearchNode>,
    num_err_branches: usize,
    next_node_id: u64,
    nodes_processed: u64,
    pruned_tree_weight: f64,
    root_min_dual: f64,
    inc: IncumbentTracker,
    metrics: SearchMetrics,
    trace: &'a mut TraceLog<'b>,
    par_pool: Option<ParallelTreePool>,
    carried_plunge: Vec<Option<SearchNode>>,
    carry_steps: Vec<u32>,
    slot_watches: Vec<WatchState>,
    active_plunge: Option<SearchNode>,
    plunge_steps: u32,
    plunge_cache: Option<PlungeCacheState>,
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
    shadow: Option<ShadowCutPool>,
    cut_cache: RootCutCache,
    tree_cuts: TreeCutManageState,
    lp_bounds_scope: CutScope,
    obj_prop: TreeObjPropState,
    root_red: TreeRootReductionState,
}

impl<'a, 'b> TreeState<'a, 'b> {
    #[inline]
    pub(super) fn lp(&self) -> &LpProblem {
        &self.lp_epoch.lp
    }

    fn compute_lp_bounds_scope(
        root_rc_fixed_any: bool,
        model_generation: u64,
        inc_min_obj: Option<f64>,
    ) -> CutScope {
        if root_rc_fixed_any || model_generation > 0 {
            match inc_min_obj {
                Some(cutoff_min_obj) => CutScope::CutoffDependent { cutoff_min_obj },
                None => CutScope::Local(crate::index::NodeId(0)),
            }
        } else {
            CutScope::Global
        }
    }

    fn init_root_conflicts(n: usize, init: &[(usize, bool, usize, bool)]) -> ConflictPool {
        let cap = MAX_CONFLICT_CLAUSES.saturating_add(init.len().min(MAX_CONFLICT_CLAUSES));
        let mut conflicts = ConflictPool::with_max_clauses(n, cap);
        for &(c0, v0, c1, v1) in init {
            if c0 < n && c1 < n && c0 != c1 {
                conflicts.add_clause(vec![(c0 as u32, v0), (c1 as u32, v1)]);
            }
        }
        conflicts
    }

    fn init_root_components(
        ready: &mut RootReady,
        n: usize,
        root_lb: &[f64],
        root_ub: &[f64],
        conflicts_learned: usize,
    ) -> (InTreeHeurState, RestartState, CutScope, TreeObjPropState) {
        let heur = InTreeHeurState::new(
            ready.metrics.lp_iters,
            ready.root_lp_iters,
            ready.inc.min_obj(),
            ready.rins_fix_adapter,
        );
        let restart = RestartState::new(
            &ready.int_vars,
            root_lb,
            root_ub,
            conflicts_learned,
            ready.root_min_dual,
        );
        let lp_bounds_scope = Self::compute_lp_bounds_scope(
            ready.root_rc_fixed_any,
            ready.cut_cache.pool.model_generation(),
            ready.inc.min_obj(),
        );
        let obj_prop = TreeObjPropState::new(
            Arc::new(ObjPropModel::build(&ready.lp, root_lb, root_ub)),
            ready.conflict_graph.take(),
            ready.root_rc_fixed_any,
        );
        let _ = n;
        (heur, restart, lp_bounds_scope, obj_prop)
    }

    fn from_root(
        mut ready: RootReady,
        num_workers: usize,
        pool_enabled: bool,
        trace: &'a mut TraceLog<'b>,
        replay_header: Option<ReplayHeader>,
    ) -> (Self, Vec<f64>, Arc<Basis>, f64) {
        let n = ready.reduced.num_vars();
        let (root_lb, root_ub) = (ready.lp.col_lb.clone(), ready.lp.col_ub.clone());
        let (replay, replay_base_lb, replay_base_ub) =
            init_replay_state(replay_header, &ready, &root_lb, &root_ub);
        let conflicts = Self::init_root_conflicts(n, &ready.init_conflicts);
        let num_slots = if num_workers > 1 { num_workers * 2 } else { 0 };
        let (heur, restart, lp_bounds_scope, obj_prop) = Self::init_root_components(
            &mut ready,
            n,
            &root_lb,
            &root_ub,
            conflicts.total_learned(),
        );
        let root_red = TreeRootReductionState::from_ready(&mut ready, &root_lb, &root_ub);
        let root_basis = Arc::new(ready.root_sol.basis);
        let (root_primal, root_obj) = (ready.root_sol.primal, ready.root_sol.obj_value);
        let sb_scratch = SbScratch::new(n, ready.lp.num_rows);
        let lp_epoch = build_initial_lp_epoch(
            ready.lp,
            ready.lp_solver.shared_model(),
            &mut ready.cut_cache,
            lp_bounds_scope,
            pool_enabled,
        );
        let tree_cuts = TreeCutManageState::new(
            ready.cut_cache.pool.policy(),
            n,
            lp_epoch.active_cuts.len(),
            crate::work::current(),
        );
        let state = Self {
            reduced: ready.reduced,
            map: ready.map,
            lp_epoch,
            lp_solver: ready.lp_solver,
            int_vars: ready.int_vars,
            down_locks: ready.down_locks,
            up_locks: ready.up_locks,
            has_continuous: ready.has_continuous,
            node_lb: root_lb.clone(),
            node_ub: root_ub.clone(),
            node_changes_buf: Vec::new(),
            basis_unpack_buf: None,
            sb_scratch,
            conflict_ws: ConflictWorkspace::new(&root_lb, &root_ub),
            root_lb,
            root_ub,
            fbbt: ready.fbbt,
            symmetry: ready.symmetry,
            conflicts,
            pseudocosts: Pseudocosts::new(n),
            pc_var: PseudocostVariance::new(n),
            restart,
            dual_stagnation: DualStagnationTracker::new(ready.root_min_dual, 1),
            root_basis: Some(Arc::clone(&root_basis)),
            sb_lp_iters: 0,
            global_unit_fixings: 0,
            last_global_prop_fixings: 0,
            open_nodes: BinaryHeap::new(),
            unresolved_nodes: Vec::new(),
            num_err_branches: 0,
            next_node_id: 1,
            nodes_processed: 1,
            pruned_tree_weight: 0.0,
            root_min_dual: ready.root_min_dual,
            inc: ready.inc,
            metrics: ready.metrics,
            trace,
            par_pool: None,
            carried_plunge: vec![None; num_slots],
            carry_steps: vec![0u32; num_slots],
            slot_watches: (0..num_slots).map(|_| WatchState::new(n)).collect(),
            active_plunge: None,
            plunge_steps: 0,
            plunge_cache: None,
            incomplete: false,
            worker_failed: false,
            lost_node_min_dual: None,
            stop_reason: SolveStatus::TimeLimit,
            last_log_nodes: 0,
            next_par_rins_nodes: 256,
            heur,
            replay,
            replay_base_lb,
            replay_base_ub,
            shadow: ready.shadow,
            cut_cache: ready.cut_cache,
            tree_cuts,
            lp_bounds_scope,
            obj_prop,
            root_red,
        };
        (state, root_primal, root_basis, root_obj)
    }

    fn finish(mut self) -> SearchOutput {
        self.par_pool = None;
        self.fathom_unresolved_nodes();
        self.fathom_carried_plunge();
        self.metrics.telemetry.search.pruned_tree_weight = self.pruned_tree_weight;
        self.metrics.telemetry.search.unresolved_nodes_remaining = self.unresolved_nodes.len();
        self.metrics
            .telemetry
            .lp
            .merge(&self.lp_solver.take_telemetry());
        self.metrics.telemetry.cut_pool = self.cut_cache.pool.stats();
        if let Some(shadow) = self.shadow.take() {
            self.metrics.telemetry.shadow_cuts = Some(shadow.into_report());
        }
        let replay_trace = self.replay.take().map(ReplayRecorder::finish);

        let mut out = if !self.incomplete
            && !self.worker_failed
            && self.active_plunge.is_none()
            && self.carried_plunge_count() == 0
            && self.open_nodes.is_empty()
            && self.unresolved_nodes.is_empty()
        {
            let status = self.inc.fathomed_status();
            let (pb, sol) = self.inc.take_verified();
            self.metrics.finish(
                status,
                pb,
                pb,
                sol,
                self.nodes_processed,
                self.trace.events(),
            )
        } else {
            let mut min_db = self.current_dual_bound(None);
            if let Some(best_min) = self.inc.min_obj() {
                min_db = min_db.min(best_min);
            }
            let status =
                if self.worker_failed || (!self.incomplete && !self.unresolved_nodes.is_empty()) {
                    SolveStatus::Unknown
                } else {
                    self.stop_reason
                };
            let orig_db = self.lp().to_orig_obj(min_db);
            let (pb, sol) = self.inc.take_verified();
            self.metrics.finish(
                status,
                pb,
                Some(orig_db),
                sol,
                self.nodes_processed,
                self.trace.events(),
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
    let mut trace_log = TraceLog::from_events(trace);
    let mut out = run_branch_and_bound_with_trace(
        prob,
        config,
        debug_sol,
        budget,
        &mut trace_log,
        cut_hook,
        replay_header,
    );
    out.trace = trace_log.into_events();
    out
}

/// Runs exact Branch-and-Bound recording structured trace events directly into `trace`.
#[must_use]
pub fn run_branch_and_bound_with_trace(
    prob: &SearchProblem<'_>,
    config: &SearchConfig,
    debug_sol: Option<&DebugSolution>,
    budget: Budget,
    trace: &mut TraceLog<'_>,
    mut cut_hook: Option<CutHook<'_>>,
    mut replay_header: Option<ReplayHeader>,
) -> SearchOutput {
    let obj_is_integral = is_objective_integral(prob.orig);
    let obj_lattice = detect_exact_obj_lattice(prob.orig);
    let root_env = RootEnv {
        orig_problem: prob.orig,
        config,
        debug_sol,
        budget,
        obj_is_integral,
        obj_lattice,
    };
    let mut resume: Option<RootResumeState> = None;
    let mut carried_nodes = 0u64;

    loop {
        let root_out = match resume.take() {
            None => solve_root_with_restarts_ref(&root_env, *prob, trace, &mut cut_hook),
            Some(r) => solve_root_from_resume(&root_env, r, trace, &mut cut_hook),
        };
        let mut ready = match root_out {
            RootOutcome::Finished(mut out) => {
                out.nodes = out.nodes.saturating_add(carried_nodes);
                out.replay_trace = replay_header
                    .take()
                    .map(|h| ReplayRecorder::new(h).finish());
                return *out;
            }
            RootOutcome::Ready(r) => *r,
        };
        let ready_dbg = ready.debug_sol.take();

        let env = TreeEnv {
            orig_problem: prob.orig,
            config,
            debug_sol: ready_dbg.as_ref(),
            budget,
            obj_is_integral,
            obj_lattice,
            effective_node_limit: match (budget.node_limit(), config.max_nodes) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            },
            num_workers: config.threads.max(1),
        };
        let (mut st, root_primal, root_basis, root_obj) = TreeState::from_root(
            ready,
            env.num_workers,
            config
                .toggles
                .is_enabled(crate::toggles::Component::CutPool),
            trace,
            replay_header.take(),
        );
        st.nodes_processed = st.nodes_processed.saturating_add(carried_nodes);

        let root_min_obj = to_min_obj(prob.orig.obj_sense, root_obj);
        if !seed_root_children(&env, &mut st, &root_primal, &root_basis, root_min_obj) {
            return st.finish();
        }

        if let Some(next) = run_tree_loop(&env, &mut st) {
            carried_nodes = next.carried_nodes;
            resume = Some(*next);
            continue;
        }
        return st.finish();
    }
}

fn run_tree_loop(env: &TreeEnv<'_>, st: &mut TreeState<'_, '_>) -> Option<Box<RootResumeState>> {
    loop {
        if apply_tree_archived_rc_fixing(env, st) == ArchivedRcOutcome::Fathomed
            || !st.maybe_propagate_root_objective(env)
        {
            return None;
        }
        match try_early_tree_root_reduction(env, st) {
            EarlyTreeReduction::TreeFathomed => return None,
            EarlyTreeReduction::Restart(next) => return Some(next),
            EarlyTreeReduction::Proceed => {}
        }
        match maybe_run_search_restart(env, st) {
            RestartExec::TreeFinished => return None,
            RestartExec::Restarted => {
                st.metrics.telemetry.search.tree_restarts =
                    st.metrics.telemetry.search.tree_restarts.saturating_add(1);
                st.emit_dual_bound_and_heartbeat(env);
                continue;
            }
            RestartExec::NoRestart => {}
        }
        if env.num_workers > 1 && st.nodes_processed >= 32 && st.total_open_nodes() >= 2 {
            match run_parallel_batch_step(env, st) {
                LoopControl::Break => return None,
                LoopControl::Continue => {
                    st.emit_dual_bound_and_heartbeat(env);
                    continue;
                }
                LoopControl::FallthroughToSerial => {}
            }
        }
        st.drain_carried_into_open();
        if matches!(run_serial_node_step(env, st), LoopControl::Break) {
            return None;
        }
        st.emit_dual_bound_and_heartbeat(env);
    }
}

enum LoopControl {
    Continue,
    Break,
    FallthroughToSerial,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::{ColIdx, NodeId};
    use crate::presolve::{PresolveStatus, presolve_mip_with_options};
    use crate::problem::{ConstraintRow, ObjSense, RowSense, VarType, Variable};
    use crate::search::root::solve_root_with_restarts;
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
                shadow_cut_pool: false,
                initial_primal_cutoff: None,
            };
            let sp = SearchProblem {
                orig: &prob,
                reduced: &pre.reduced,
                map: &pre.map,
                initial_conflicts: &pre.binary_conflicts,
                block_proj_cert: None,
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
                    shadow_cut_pool: false,
                    initial_primal_cutoff: None,
                };
                let sp = SearchProblem {
                    orig: &prob,
                    reduced: &pre.reduced,
                    map: &pre.map,
                    initial_conflicts: &pre.binary_conflicts,
                    block_proj_cert: None,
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
                shadow_cut_pool: false,
                initial_primal_cutoff: None,
            };
            let sp = SearchProblem {
                orig: &prob,
                reduced: &pre.reduced,
                map: &pre.map,
                initial_conflicts: &pre.binary_conflicts,
                block_proj_cert: None,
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

    fn make_unresolved_test_tree<'a>(
        trace: &'a mut TraceLog<'a>,
    ) -> Option<(MipProblem, TreeState<'a, 'a>)> {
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
            shadow_cut_pool: false,
            initial_primal_cutoff: None,
        };
        let sp = SearchProblem {
            orig: &prob,
            reduced: &prob,
            map: &map,
            initial_conflicts: &[],
            block_proj_cert: None,
        };
        let root_env = RootEnv {
            orig_problem: &prob,
            config: &cfg,
            debug_sol: None,
            budget: Budget::unbounded(),
            obj_is_integral: true,
            obj_lattice: None,
        };
        let root_out = solve_root_with_restarts(&root_env, sp, trace, None);
        assert!(
            matches!(root_out, RootOutcome::Ready(_)),
            "expected fractional root LP to hand off to B&B"
        );
        let RootOutcome::Ready(ready) = root_out else {
            return None;
        };
        let (st, _, _, _) = TreeState::from_root(*ready, 1, true, trace, None);
        Some((prob, st))
    }

    fn dummy_unresolved_node(id: u64, dual_bound: f64) -> SearchNode {
        SearchNode {
            id: NodeId(id),
            parent_id: None,
            depth: 1,
            dual_bound,
            bound_changes: bound_chain::BoundChain::empty(),
            basis: None,
            branched_var: None,
            branch_dir: BranchDir::Down,
            parent_lp_obj: dual_bound,
            parent_frac: 0.5,
        }
    }

    #[test]
    fn unresolved_numerical_node_forces_unknown_and_preserves_dual_bound() {
        let mut trace = TraceLog::default();
        let Some((prob, mut st)) = make_unresolved_test_tree(&mut trace) else {
            return;
        };
        assert!(!st.record_unresolved_node(dummy_unresolved_node(1, -2.5)));
        assert!(!st.incomplete);
        assert!(st.try_accept_incumbent(
            &prob,
            vec![1.0, 0.0, 0.0],
            NodeId(2),
            "test",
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
        let mut trace = TraceLog::default();
        let Some((prob, mut st)) = make_unresolved_test_tree(&mut trace) else {
            return;
        };
        assert!(!st.record_unresolved_node(dummy_unresolved_node(1, -2.0)));
        assert!(st.try_accept_incumbent(
            &prob,
            vec![1.0, 0.0, 0.0],
            NodeId(2),
            "test",
            Budget::unbounded()
        ));
        assert_eq!(st.unresolved_nodes.len(), 1);
        assert_eq!(st.metrics.telemetry.search.unresolved_nodes_fathomed, 0);

        assert!(st.try_accept_incumbent(
            &prob,
            vec![1.0, 1.0, 0.0],
            NodeId(3),
            "test",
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
        let mut trace = TraceLog::default();
        let Some((_prob, mut st)) = make_unresolved_test_tree(&mut trace) else {
            return;
        };
        assert!(!st.record_unresolved_node(dummy_unresolved_node(1, -2.5)));
        assert!(st.inc.orig_obj().is_none());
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
        let mut trace = TraceLog::default();
        let Some((_prob, mut st)) = make_unresolved_test_tree(&mut trace) else {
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
        let mut trace_fathom = TraceLog::default();
        let Some((prob, mut st_fathom)) = make_unresolved_test_tree(&mut trace_fathom) else {
            return;
        };
        assert!(!st_fathom.record_unresolved_dual_node(NodeId(7), 2, -2.0));
        assert!(!st_fathom.incomplete);
        assert_eq!(st_fathom.unresolved_nodes.len(), 1);
        assert!(st_fathom.try_accept_incumbent(
            &prob,
            vec![1.0, 1.0, 0.0],
            NodeId(8),
            "test",
            Budget::unbounded()
        ));
        assert_eq!(st_fathom.unresolved_nodes.len(), 0);
        let out_opt = st_fathom.finish();
        assert_eq!(out_opt.status, SolveStatus::Optimal);
        assert_eq!(out_opt.primal_bound, Some(-2.0));
        assert_eq!(out_opt.dual_bound, Some(-2.0));

        let mut trace_unk = TraceLog::default();
        let Some((prob, mut st_unk)) = make_unresolved_test_tree(&mut trace_unk) else {
            return;
        };
        assert!(!st_unk.record_unresolved_dual_node(NodeId(9), 2, -2.5));
        assert!(st_unk.try_accept_incumbent(
            &prob,
            vec![1.0, 0.0, 0.0],
            NodeId(10),
            "test",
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

    fn make_small_branching_mip() -> MipProblem {
        let weights = [7.0, 6.0, 5.0, 5.0, 4.0, 4.0, 3.0, 3.0, 2.0, 2.0];
        let profits = [-11.0, -9.0, -8.0, -7.0, -6.0, -5.0, -4.0, -4.0, -3.0, -2.0];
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
                vals: vec![1.0; 4],
            },
            ConstraintRow {
                name: "cap3".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 2.0,
                cols: vec![ColIdx(4), ColIdx(5), ColIdx(6), ColIdx(7)],
                vals: vec![1.0; 4],
            },
        ];
        MipProblem::new(
            "pruned_weight_full".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    #[test]
    fn pruned_tree_weight_reaches_one_on_fathomed_tree_and_stays_bounded_on_partial_tree() {
        let prob = make_50v10_style_mip();
        let pre =
            presolve_mip_with_options(&prob, None, Budget::unbounded(), &SolverToggles::default());
        assert_eq!(pre.status, PresolveStatus::Reduced);
        let sp = SearchProblem {
            orig: &prob,
            reduced: &pre.reduced,
            map: &pre.map,
            initial_conflicts: &pre.binary_conflicts,
            block_proj_cert: None,
        };
        let cfg_partial = SearchConfig {
            time_limit_s: 10.0,
            seed: 42,
            threads: 1,
            verbose: false,
            enable_strong_branching: true,
            enable_heuristics: true,
            max_nodes: Some(15),
            allow_submip: false,
            toggles: SolverToggles::default(),
            lp_method: crate::lp::LpMethod::Auto,
            shadow_cut_pool: false,
            initial_primal_cutoff: None,
        };
        let out_partial = run_branch_and_bound(
            &sp,
            &cfg_partial,
            None,
            Budget::deterministic(Some(15), None),
            Vec::new(),
            None,
        );
        let w_partial = out_partial.telemetry.search.pruned_tree_weight;
        assert!(
            (0.0..=1.0).contains(&w_partial),
            "partial pruned_tree_weight out of [0, 1]: {w_partial}"
        );
        if out_partial.status == SolveStatus::NodeLimit {
            assert!(
                w_partial < 1.0,
                "incomplete tree should have pruned_tree_weight < 1.0, got {w_partial}"
            );
        }

        let small = make_small_branching_mip();
        let pre_s =
            presolve_mip_with_options(&small, None, Budget::unbounded(), &SolverToggles::default());
        assert_eq!(pre_s.status, PresolveStatus::Reduced);
        let sp_s = SearchProblem {
            orig: &small,
            reduced: &pre_s.reduced,
            map: &pre_s.map,
            initial_conflicts: &pre_s.binary_conflicts,
            block_proj_cert: None,
        };
        for threads in [1usize, 4usize] {
            let cfg_full = SearchConfig {
                threads,
                enable_heuristics: false,
                max_nodes: None,
                ..cfg_partial.clone()
            };
            let out_full = run_branch_and_bound(
                &sp_s,
                &cfg_full,
                None,
                Budget::wall_clock(10.0),
                Vec::new(),
                None,
            );
            assert_eq!(out_full.status, SolveStatus::Optimal);
            assert!(out_full.nodes > 1, "expected multi-node tree");
            assert!(
                (out_full.telemetry.search.pruned_tree_weight - 1.0).abs() < 1e-12,
                "threads={threads}: expected pruned_tree_weight == 1.0, got {}",
                out_full.telemetry.search.pruned_tree_weight
            );
        }
    }

    #[test]
    fn numerr_fallback_selector_prefers_binaries_and_splits_soundly() {
        let two_53 = (1u64 << 53) as f64;
        let prob = MipProblem::new(
            "numerr_select".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vec![
                Variable {
                    name: "g0".to_string(),
                    var_type: VarType::Integer,
                    lb: -3.0,
                    ub: 0.0,
                    obj: -1.0,
                },
                Variable {
                    name: "b1".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1.0,
                },
                Variable {
                    name: "b2".to_string(),
                    var_type: VarType::Binary,
                    lb: 0.0,
                    ub: 1.0,
                    obj: -1.0,
                },
                Variable {
                    name: "u3".to_string(),
                    var_type: VarType::Integer,
                    lb: 0.0,
                    ub: f64::INFINITY,
                    obj: -1.0,
                },
                Variable {
                    name: "ulp2_mid".to_string(),
                    var_type: VarType::Integer,
                    lb: 0.0,
                    ub: 1.9e16,
                    obj: -1.0,
                },
                Variable {
                    name: "ulp2_pair".to_string(),
                    var_type: VarType::Integer,
                    lb: two_53 + 2.0,
                    ub: two_53 + 4.0,
                    obj: -1.0,
                },
            ],
            vec![
                ConstraintRow {
                    name: "r0".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 5.0,
                    cols: vec![ColIdx(0), ColIdx(1), ColIdx(2)],
                    vals: vec![1.0, 1.0, 1.0],
                },
                ConstraintRow {
                    name: "r1".to_string(),
                    sense: RowSense::Le,
                    lhs: f64::NEG_INFINITY,
                    rhs: 5.0,
                    cols: vec![ColIdx(0), ColIdx(2)],
                    vals: vec![1.0, 1.0],
                },
            ],
        );
        let lp = LpProblem::from_mip(&prob, None, None);
        let int_vars = vec![0, 1, 2, 3, 4, 5];
        let mut pc = Pseudocosts::new(6);

        let lb = vec![-3.0, 0.0, 0.0, 0.0, 0.0, two_53 + 2.0];
        let ub = vec![0.0, 1.0, 1.0, f64::INFINITY, 1.9e16, two_53 + 4.0];
        assert_eq!(
            tree_state::select_numerr_fallback_branch_var(&int_vars, &lp, (&lb, &ub), &pc),
            Some((2, 0.0))
        );

        pc.record(1, BranchDir::Down, 10.0, 0.5);
        pc.record(1, BranchDir::Up, 10.0, 0.5);
        pc.record(2, BranchDir::Down, 1.0, 0.5);
        pc.record(2, BranchDir::Up, 1.0, 0.5);
        assert_eq!(
            tree_state::select_numerr_fallback_branch_var(&int_vars, &lp, (&lb, &ub), &pc),
            Some((1, 0.0))
        );

        let lb_fix = vec![-3.0, 1.0, 0.0, 0.0, 0.0, two_53 + 2.0];
        let ub_fix = vec![0.0, 1.0, 0.0, f64::INFINITY, 1.9e16, two_53 + 4.0];
        assert_eq!(
            tree_state::select_numerr_fallback_branch_var(&int_vars, &lp, (&lb_fix, &ub_fix), &pc),
            Some((0, -2.0))
        );

        let lb_all = vec![-1.0, 1.0, 0.0, 0.0, 0.0, two_53 + 2.0];
        let ub_all = vec![-1.0, 1.0, 0.0, f64::INFINITY, 1.9e16, two_53 + 4.0];
        assert_eq!(
            tree_state::select_numerr_fallback_branch_var(&int_vars, &lp, (&lb_all, &ub_all), &pc),
            None
        );
    }

    #[test]
    fn numerr_fallback_branches_preserve_debug_sol_and_respect_cap() {
        let mut trace = TraceLog::default();
        let Some((prob, mut st)) = make_unresolved_test_tree(&mut trace) else {
            return;
        };
        let parent = dummy_unresolved_node(1, -2.5);
        let dbg_sol = crate::paranoia::DebugSolution::new(vec![1.0, 1.0, 0.0], 1e-6);
        assert!(dbg_sol.in_reduced_box(&st.map.reduced_to_orig, &st.root_lb, &st.root_ub));

        assert!(!st.handle_numerical_error_node(parent, Some((0, 0.0))));
        assert_eq!(st.num_err_branches, 1);
        assert_eq!(st.unresolved_nodes.len(), 0);
        assert_eq!(st.metrics.telemetry.search.numerical_errors, 0);
        assert_eq!(st.metrics.telemetry.search.numerical_recoveries, 1);
        assert_eq!(st.open_nodes.len(), 2);

        let mut children = Vec::new();
        while let Some(c) = st.open_nodes.pop() {
            assert_eq!(c.depth, 2);
            assert_eq!(c.dual_bound, -2.5);
            assert!(c.basis.is_none());
            assert!(c.branched_var.is_none());
            children.push(c);
        }
        let mut contains_dbg = 0usize;
        for c in &children {
            let mut changes = Vec::new();
            c.bound_changes.materialize_into(&mut changes);
            let mut clb = vec![0.0; 3];
            let mut cub = vec![0.0; 3];
            assert!(types::apply_node_bounds(
                &st.root_lb,
                &st.root_ub,
                &changes,
                &mut clb,
                &mut cub
            ));
            if dbg_sol.in_reduced_box(&st.map.reduced_to_orig, &clb, &cub) {
                contains_dbg += 1;
            }
        }
        assert_eq!(
            contains_dbg, 1,
            "exact integer split must partition feasible space with debug_sol in exactly one child"
        );

        for i in 2..=MAX_NUM_ERR_BRANCHES {
            assert!(!st.handle_numerical_error_node(
                dummy_unresolved_node(i as u64, -2.5),
                Some((0, 0.0))
            ));
        }
        assert_eq!(st.num_err_branches, MAX_NUM_ERR_BRANCHES);
        assert_eq!(st.unresolved_nodes.len(), 0);
        assert_eq!(st.metrics.telemetry.search.numerical_errors, 0);

        assert!(!st.handle_numerical_error_node(dummy_unresolved_node(999, -2.5), Some((0, 0.0))));
        assert_eq!(st.unresolved_nodes.len(), 1);
        assert_eq!(st.metrics.telemetry.search.numerical_errors, 1);

        assert!(st.try_accept_incumbent(
            &prob,
            vec![1.0, 1.0, 0.0],
            NodeId(1000),
            "test",
            Budget::unbounded()
        ));
        assert!(!st.handle_numerical_error_node(dummy_unresolved_node(1001, -2.0), None));
        assert_eq!(st.unresolved_nodes.len(), 1);
        assert_eq!(st.metrics.telemetry.search.numerical_errors, 2);
        assert_eq!(st.metrics.telemetry.search.unresolved_nodes_fathomed, 1);

        st.clear_all_open_nodes();
        let out = st.finish();
        assert_eq!(out.status, SolveStatus::Unknown);
        assert_eq!(out.telemetry.search.unresolved_nodes_remaining, 1);
    }
}
