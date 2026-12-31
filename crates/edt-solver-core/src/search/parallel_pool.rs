use crate::budget::Budget;
use crate::conflict_graph::BinaryConflictGraph;
use crate::cuts::CutRowObs;
use crate::index::NodeId;
use crate::lp::{Basis, DualSimplexSolver, LpConfig};
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, ObjSense};
use crate::profiler::ComponentProfiler;
use crate::reformulate::ObjLattice;
use crate::search::conflict::{ConflictPool, ConflictStore, WatchState};
use crate::search::conflict_dual::ExtractedCutoffDualProof;
use crate::search::conflict_dual_tree::WorkerCutoffFarkas;
use crate::search::fbbt::FbbtWork;
use crate::search::obj_prop::{ObjCutoff, ObjPropModel};
use crate::search::replay::WorkerReplaySnap;
use crate::search::tree_cuts::LpEpochData;
pub(super) use crate::search::tree_cuts::{
    ParallelSepCandidate, SepCaptureMode, maybe_capture_sep_candidate,
};
use crate::search::types::{BranchDir, Pseudocosts, SearchNode};
use crate::search::worker::{ParallelWorker, eval_virtual_slot};
use crate::search::{TreeEnv, TreeState};
use crate::stats::{BoundPruneSite, LpEpochTelemetry, LpTelemetry};
use crate::types::PrimalBound;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

pub(super) const MAX_PLUNGE_NODES: usize = 4;
pub(super) const MAX_PLUNGE_ITERS: u64 = 400;

pub(super) struct StaticTreeData {
    pub(super) orig_problem: MipProblem,
    pub(super) reduced: MipProblem,
    pub(super) map: PresolveMap,
    pub(super) int_vars: Vec<usize>,
    pub(super) orig_sense: ObjSense,
    pub(super) obj_is_integral: bool,
    pub(super) obj_lattice: Option<ObjLattice>,
    pub(super) seed: u64,
}

pub(super) struct RoundSnapshot {
    pub(super) lp_epoch: Arc<LpEpochData>,
    pub(super) root_basis: Option<Arc<Basis>>,
    pub(super) root_lb: Arc<Vec<f64>>,
    pub(super) root_ub: Arc<Vec<f64>>,
    pub(super) conflicts: Arc<ConflictStore>,
    pub(super) max_activity: f64,
    pub(super) activity: Arc<Vec<f64>>,
    pub(super) pseudocosts: Arc<Pseudocosts>,
    pub(super) primal_bound: Option<PrimalBound>,
    pub(super) min_obj_offset: f64,
    pub(super) obj_prop: Arc<ObjPropModel>,
    pub(super) conflict_graph: Option<Arc<BinaryConflictGraph>>,
    pub(super) obj_cutoff: Option<ObjCutoff>,
    pub(super) root_cutoff_tightened: bool,
    pub(super) budget: Budget,
    pub(super) lp_cfg: LpConfig,
    pub(super) slot_iter_cap: Option<u64>,
    pub(super) slot_work_cap: Option<u64>,
    pub(super) max_plunge_nodes: usize,
    pub(super) max_plunge_iters: u64,
    pub(super) capture_replay: bool,
    pub(super) track_cut_activity: bool,
    pub(super) degenerate_slack_tol: f64,
    pub(super) sep_capture: SepCaptureMode,
    pub(super) dual_proof_max_len: Option<usize>,
}

impl RoundSnapshot {
    #[inline]
    pub(super) fn dual_proof_work_allowed(&self) -> bool {
        self.dual_proof_max_len.is_some()
    }

    pub(super) fn make_slot_lp_cfg(&self, slot_used_iters: u64) -> Option<(LpConfig, Option<u64>)> {
        let mut cfg = self.lp_cfg.clone();
        let mut throttled_cap = None;
        if let Some(cap) = self.slot_iter_cap {
            let rem = cap.saturating_sub(slot_used_iters);
            if rem == 0 {
                return None;
            }
            if rem < cfg.max_iters {
                cfg.max_iters = rem;
                throttled_cap = Some(rem);
            }
        }
        Some((cfg, throttled_cap))
    }

    pub(super) fn can_continue_plunge(
        &self,
        steps_done: usize,
        slot_used_iters: u64,
        slot_work: u64,
    ) -> bool {
        steps_done < self.max_plunge_nodes
            && slot_used_iters < self.max_plunge_iters
            && self.slot_iter_cap.is_none_or(|cap| slot_used_iters < cap)
            && self.slot_work_cap.is_none_or(|cap| slot_work < cap)
            && !self.budget.is_time_exceeded()
    }
}

pub(super) fn collect_worker_cut_obs(
    lp_epoch: &LpEpochData,
    lp_sol: &crate::lp::LpSolution,
    is_cutoff: bool,
    track_cut_activity: bool,
    degenerate_slack_tol: f64,
) -> Option<Vec<CutRowObs>> {
    (!is_cutoff && track_cut_activity && !lp_epoch.active_cuts.is_empty()).then(|| {
        crate::cuts::observe_lp_cut_activity(
            &lp_epoch.lp,
            lp_epoch.orig_num_rows,
            lp_epoch.active_cuts.len(),
            &lp_sol.basis,
            &lp_sol.primal,
            &lp_sol.row_duals,
            degenerate_slack_tol,
        )
    })
}

pub(super) fn log_parallel_progress(env: &TreeEnv<'_>, st: &mut TreeState<'_, '_>) {
    if env.config.verbose && st.nodes_processed >= st.last_log_nodes + 500 {
        st.last_log_nodes = (st.nodes_processed / 500) * 500;
        let cur_dual = st.current_dual_bound(None);
        println!(
            "nodes={} open={} dual={:.6} primal={:?} iters={} t={:.2}s",
            st.nodes_processed,
            st.total_open_nodes(),
            st.lp().to_orig_obj(cur_dual),
            st.inc.orig_obj(),
            st.metrics.lp_iters,
            env.budget.elapsed_secs(),
        );
    }
}

pub(super) struct SlotInput {
    pub(super) slot_idx: usize,
    pub(super) start_node: SearchNode,
    pub(super) watches: WatchState,
}

pub(super) struct RoundParams {
    pub(super) lp_cfg: LpConfig,
    pub(super) slot_iter_cap: Option<u64>,
    pub(super) slot_work_cap: Option<u64>,
    pub(super) max_plunge_nodes: usize,
}

#[derive(Clone, Copy)]
pub(super) struct StepNodeMeta {
    pub(super) branched_var: Option<usize>,
    pub(super) branch_dir: BranchDir,
    pub(super) parent_lp_obj: f64,
    pub(super) parent_frac: f64,
}

impl StepNodeMeta {
    pub(super) fn from_node(node: &SearchNode) -> Self {
        Self {
            branched_var: node.branched_var,
            branch_dir: node.branch_dir,
            parent_lp_obj: node.parent_lp_obj,
            parent_frac: node.parent_frac,
        }
    }
}

pub(super) enum OptimalStepOutcome {
    LeafUnresolved(f64),
    IntegralLeaf(Vec<f64>),
    PrunedByBound(BoundPruneSite, Option<ExtractedCutoffDualProof>),
    AllIntegralUnresolved(f64),
    Branched(SearchNode),
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct ObjPropStats {
    pub(super) calls: u64,
    pub(super) tightenings: u64,
    pub(super) pruned: u64,
}

pub(super) enum SlotStepKind {
    FbbtInfeasible(SearchNode),
    CutoffPruned(Option<WorkerCutoffFarkas>),
    LpInfeasible {
        node: SearchNode,
        farkas_ray: Option<Vec<(usize, f64)>>,
        node_lb: Vec<f64>,
        node_ub: Vec<f64>,
    },
    Incomplete {
        node: SearchNode,
        budget_throttled: bool,
    },
    UnresolvedNumerical {
        node: SearchNode,
        fallback_branch: Option<(usize, f64)>,
    },
    Optimal {
        meta: StepNodeMeta,
        node_lp_min_obj: f64,
        extra_incumbent: Option<Vec<f64>>,
        cut_obs: Option<Vec<CutRowObs>>,
        outcome: OptimalStepOutcome,
    },
}

pub(super) struct SlotStep {
    pub(super) depth: u32,
    pub(super) iters: u64,
    pub(super) recovered: bool,
    pub(super) extra_lp_tel: Option<LpTelemetry>,
    pub(super) kind: SlotStepKind,
    pub(super) replay: Option<Box<WorkerReplaySnap>>,
}

pub(super) struct VirtualSlotOutcome {
    pub(super) slot_idx: usize,
    pub(super) start_node_id: NodeId,
    pub(super) watches: WatchState,
    pub(super) steps: Vec<SlotStep>,
    pub(super) carry_next: Option<SearchNode>,
    pub(super) worker_work: u64,
    pub(super) lp_tel: LpTelemetry,
    pub(super) epoch_tel: LpEpochTelemetry,
    pub(super) sep_candidate: Option<ParallelSepCandidate>,
    pub(super) profiler: ComponentProfiler,
    pub(super) obj_stats: ObjPropStats,
}

struct RoundJob {
    snap: RoundSnapshot,
    slots: Vec<Mutex<Option<SlotInput>>>,
    next_slot: AtomicUsize,
    abort: AtomicBool,
    results: Vec<Mutex<Option<VirtualSlotOutcome>>>,
    #[cfg(test)]
    inject_panic_slot: Option<usize>,
}

struct PoolSync {
    generation: u64,
    shutdown: bool,
    active_round: Option<Arc<RoundJob>>,
    workers_done: usize,
    worker_panicked: bool,
}

struct PoolShared {
    state: Mutex<PoolSync>,
    work_cv: Condvar,
    done_cv: Condvar,
}

pub(super) struct ParallelTreePool {
    num_threads: usize,
    shared: Arc<PoolShared>,
    handles: Vec<JoinHandle<()>>,
    cached_root_lb: Arc<Vec<f64>>,
    cached_root_ub: Arc<Vec<f64>>,
    cached_conflict_key: (usize, usize, u64),
    cached_conflicts: Arc<ConflictStore>,
}

impl ParallelTreePool {
    pub(super) fn new(
        num_threads: usize,
        static_data: StaticTreeData,
        initial_epoch: &LpEpochData,
        root_lb: &[f64],
        root_ub: &[f64],
        conflicts: &ConflictPool,
    ) -> Self {
        let num_threads = num_threads.max(1);
        let num_rows = initial_epoch.lp.num_rows;
        let num_cols = initial_epoch.lp.num_cols;
        let shared_static = Arc::new(static_data);
        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolSync {
                generation: 0,
                shutdown: false,
                active_round: None,
                workers_done: 0,
                worker_panicked: false,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });

        let mut handles = Vec::with_capacity(num_threads);
        for _ in 0..num_threads {
            let worker = ParallelWorker {
                epoch_id: initial_epoch.id,
                lp_solver: DualSimplexSolver::from_shared_model(Arc::clone(&initial_epoch.model)),
                fbbt: FbbtWork::new(num_rows),
                node_lb: vec![0.0; num_cols],
                node_ub: vec![0.0; num_cols],
                node_changes_buf: Vec::new(),
                basis_unpack_buf: None,
            };
            let thread_static = Arc::clone(&shared_static);
            let thread_shared = Arc::clone(&shared);
            handles.push(std::thread::spawn(move || {
                worker_thread_loop(num_threads, worker, &thread_static, &thread_shared);
            }));
        }

        Self {
            num_threads,
            shared,
            handles,
            cached_root_lb: Arc::new(root_lb.to_vec()),
            cached_root_ub: Arc::new(root_ub.to_vec()),
            cached_conflict_key: (conflicts.len(), conflicts.gen_len(), conflicts.epoch()),
            cached_conflicts: Arc::new(conflicts.store().clone()),
        }
    }

    pub(super) fn refresh_cached_refs(
        &mut self,
        root_lb: &[f64],
        root_ub: &[f64],
        conflicts: &ConflictPool,
    ) -> (Arc<Vec<f64>>, Arc<Vec<f64>>, Arc<ConflictStore>) {
        if self.cached_root_lb.as_slice() != root_lb {
            self.cached_root_lb = Arc::new(root_lb.to_vec());
        }
        if self.cached_root_ub.as_slice() != root_ub {
            self.cached_root_ub = Arc::new(root_ub.to_vec());
        }
        let key = (conflicts.len(), conflicts.gen_len(), conflicts.epoch());
        if self.cached_conflict_key != key {
            self.cached_conflict_key = key;
            self.cached_conflicts = Arc::new(conflicts.store().clone());
        }
        (
            Arc::clone(&self.cached_root_lb),
            Arc::clone(&self.cached_root_ub),
            Arc::clone(&self.cached_conflicts),
        )
    }

    pub(super) fn execute_round(
        &mut self,
        snap: RoundSnapshot,
        inputs: Vec<SlotInput>,
    ) -> (Vec<Option<VirtualSlotOutcome>>, bool) {
        self.execute_round_inner(
            snap,
            inputs,
            #[cfg(test)]
            None,
        )
    }

    fn execute_round_inner(
        &mut self,
        snap: RoundSnapshot,
        inputs: Vec<SlotInput>,
        #[cfg(test)] inject_panic_slot: Option<usize>,
    ) -> (Vec<Option<VirtualSlotOutcome>>, bool) {
        let count = inputs.len();
        let slots = inputs
            .into_iter()
            .map(|inp| Mutex::new(Some(inp)))
            .collect();
        let results = (0..count).map(|_| Mutex::new(None)).collect();
        let job = Arc::new(RoundJob {
            snap,
            slots,
            next_slot: AtomicUsize::new(0),
            abort: AtomicBool::new(false),
            results,
            #[cfg(test)]
            inject_panic_slot,
        });

        let mut guard = self
            .shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.shutdown || guard.worker_panicked {
            return ((0..count).map(|_| None).collect(), true);
        }
        guard.active_round = Some(Arc::clone(&job));
        guard.workers_done = 0;
        guard.worker_panicked = false;
        guard.generation = guard.generation.wrapping_add(1);
        self.shared.work_cv.notify_all();

        while guard.workers_done < self.num_threads {
            guard = self
                .shared
                .done_cv
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        guard.active_round = None;
        let panicked = guard.worker_panicked;
        drop(guard);

        let outcomes = job
            .results
            .iter()
            .map(|slot| {
                slot.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take()
            })
            .collect();
        (outcomes, panicked)
    }
}

impl Drop for ParallelTreePool {
    fn drop(&mut self) {
        {
            let mut guard = self
                .shared
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.shutdown = true;
            guard.active_round = None;
            self.shared.work_cv.notify_all();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

fn compute_sep_capture(env: &TreeEnv<'_>, st: &TreeState<'_, '_>) -> SepCaptureMode {
    let policy = st.cut_cache.pool.policy();
    let cur_work = crate::work::current();
    let slots = crate::search::tree_sep::effective_tree_cut_slots(env, st);
    let pool_due = slots.pool > 0
        && st.cut_cache.pool.has_pooled()
        && st
            .tree_cuts
            .sep
            .has_round_budget(st.nodes_processed, cur_work);
    let fresh_due = slots.fresh > 0
        && st
            .tree_cuts
            .fresh
            .has_round_budget(st.nodes_processed, cur_work);
    if fresh_due
        && env
            .config
            .toggles
            .is_enabled(crate::toggles::Component::Gmi)
    {
        SepCaptureMode::PrimalAndGmi {
            max_depth: policy.tree_fresh_max_depth,
        }
    } else if pool_due || fresh_due {
        SepCaptureMode::PrimalOnly
    } else {
        SepCaptureMode::Off
    }
}

pub(super) fn dispatch_tree_round(
    env: &TreeEnv<'_>,
    st: &mut TreeState<'_, '_>,
    params: RoundParams,
    inputs: Vec<SlotInput>,
) -> (Vec<Option<VirtualSlotOutcome>>, bool) {
    let lp_epoch = Arc::clone(&st.lp_epoch);
    let root_basis = st.root_basis.clone();
    let (max_activity, activity) = st.conflicts.activity_snapshot();
    let pseudocosts = Arc::new(st.pseudocosts.clone());
    let primal_bound = st.inc.primal_bound();
    let min_obj_offset = st.inc.min_obj_offset();
    let obj_prop = Arc::clone(&st.obj_prop.model);
    let conflict_graph = st.obj_prop.conflict_graph.clone();
    let obj_cutoff = st.current_obj_cutoff(env);
    let root_cutoff_tightened = st.obj_prop.root_cutoff_tightened;
    let capture_replay = st.replay.is_some();
    let track_cut_activity = env
        .config
        .toggles
        .is_enabled(crate::toggles::Component::TreeLpPurge)
        && !lp_epoch.active_cuts.is_empty();
    let degenerate_slack_tol = st.cut_cache.pool.policy().degenerate_slack_tol;
    let sep_capture = compute_sep_capture(env, st);
    let dual_proof_max_len = st.worker_dual_proof_max_len();
    let (reduced, map, int_vars) = (&st.reduced, &st.map, &st.int_vars);
    let (root_lb, root_ub, conflicts) = (&st.root_lb, &st.root_ub, &st.conflicts);
    let pool = st.par_pool.get_or_insert_with(|| {
        let static_data = StaticTreeData {
            orig_problem: env.orig_problem.clone(),
            reduced: reduced.clone(),
            map: map.clone(),
            int_vars: int_vars.clone(),
            orig_sense: env.orig_problem.obj_sense,
            obj_is_integral: env.obj_is_integral,
            obj_lattice: env.obj_lattice,
            seed: env.config.seed,
        };
        ParallelTreePool::new(
            env.num_workers,
            static_data,
            &lp_epoch,
            root_lb,
            root_ub,
            conflicts,
        )
    });
    let (cached_lb, cached_ub, cached_conflicts) =
        pool.refresh_cached_refs(root_lb, root_ub, conflicts);
    let snap = RoundSnapshot {
        lp_epoch,
        root_basis,
        root_lb: cached_lb,
        root_ub: cached_ub,
        conflicts: cached_conflicts,
        max_activity,
        activity: Arc::new(activity),
        pseudocosts,
        primal_bound,
        min_obj_offset,
        obj_prop,
        conflict_graph,
        obj_cutoff,
        root_cutoff_tightened,
        budget: env.budget.with_work_limit(None),
        lp_cfg: params.lp_cfg,
        slot_iter_cap: params.slot_iter_cap,
        slot_work_cap: params.slot_work_cap,
        max_plunge_nodes: params.max_plunge_nodes,
        max_plunge_iters: MAX_PLUNGE_ITERS,
        capture_replay,
        track_cut_activity,
        degenerate_slack_tol,
        sep_capture,
        dual_proof_max_len,
    };
    pool.execute_round(snap, inputs)
}

fn worker_thread_loop(
    num_threads: usize,
    mut worker: ParallelWorker,
    static_data: &StaticTreeData,
    shared: &PoolShared,
) {
    let mut seen_gen = 0u64;
    loop {
        let job = {
            let mut guard = shared
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            while !guard.shutdown && guard.generation == seen_gen {
                guard = shared
                    .work_cv
                    .wait(guard)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            if guard.shutdown {
                break;
            }
            seen_gen = guard.generation;
            guard.active_round.clone()
        };

        let failed = if let Some(round) = job {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run_worker_round(&mut worker, static_data, &round);
            }));
            if res.is_err() {
                round.abort.store(true, Ordering::Relaxed);
                true
            } else {
                false
            }
        } else {
            false
        };

        let mut guard = shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if failed {
            guard.worker_panicked = true;
        }
        guard.workers_done += 1;
        if guard.workers_done == num_threads {
            shared.done_cv.notify_one();
        }
    }
}

fn run_worker_round(worker: &mut ParallelWorker, static_data: &StaticTreeData, round: &RoundJob) {
    loop {
        if round.abort.load(Ordering::Relaxed) {
            break;
        }
        let idx = round.next_slot.fetch_add(1, Ordering::Relaxed);
        if idx >= round.slots.len() {
            break;
        }
        let input = round.slots[idx]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        let Some(slot_input) = input else {
            continue;
        };
        #[cfg(test)]
        if round.inject_panic_slot == Some(slot_input.slot_idx) {
            std::panic::resume_unwind(Box::new("simulated persistent worker crash"));
        }
        let outcome = eval_virtual_slot(slot_input, worker, static_data, &round.snap);
        let mut res_guard = round.results[idx]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *res_guard = Some(outcome);
    }
}

#[cfg(test)]
impl ParallelTreePool {
    pub(super) fn execute_round_with_injected_panic(
        &mut self,
        snap: RoundSnapshot,
        inputs: Vec<SlotInput>,
        panic_slot: usize,
    ) -> (Vec<Option<VirtualSlotOutcome>>, bool) {
        self.execute_round_inner(snap, inputs, Some(panic_slot))
    }
}
