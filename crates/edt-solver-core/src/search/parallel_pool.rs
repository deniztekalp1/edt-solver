use crate::budget::Budget;
use crate::conflict_graph::BinaryConflictGraph;
use crate::cuts::CutRowObs;
use crate::index::NodeId;
use crate::lp::{Basis, DualSimplexSolver, LpConfig};
use crate::presolve::PresolveMap;
use crate::problem::{MipProblem, ObjSense};
use crate::profiler::ComponentProfiler;
use crate::reformulate::ObjLattice;
use crate::row_activity::RowActBaseline;
use crate::search::conflict::{ConflictPool, ConflictStore, WatchState};
use crate::search::conflict_dual::ExtractedCutoffDualProof;
use crate::search::conflict_dual::WorkerCutoffFarkas;
use crate::search::fbbt::FbbtWork;
use crate::search::obj_prop::{ObjCutoff, ObjPropModel};
use crate::search::tree_cuts::LpEpochData;
pub(super) use crate::search::tree_cuts::{
    ParallelSepCandidate, SepCaptureMode, maybe_capture_sep_candidate,
};
use crate::search::types::{Pseudocosts, SearchNode};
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

#[derive(Clone, Copy, Debug)]
pub(super) enum SlotLimit {
    Unlimited,
    Capped(u64),
}

impl SlotLimit {
    #[inline]
    pub(super) fn from_opt(cap: Option<u64>) -> Self {
        cap.map_or(Self::Unlimited, Self::Capped)
    }

    #[inline]
    pub(super) fn cap(self) -> Option<u64> {
        match self {
            Self::Unlimited => None,
            Self::Capped(c) => Some(c),
        }
    }
}

pub(super) struct RoundModelSnapshot {
    pub(super) lp_epoch: Arc<LpEpochData>,
    pub(super) root_basis: Option<Arc<Basis>>,
    pub(super) root_lb: Arc<Vec<f64>>,
    pub(super) root_ub: Arc<Vec<f64>>,
    pub(super) obj_prop: Arc<ObjPropModel>,
    pub(super) row_act_base: Arc<RowActBaseline>,
    pub(super) conflict_graph: Option<Arc<BinaryConflictGraph>>,
    pub(super) root_cutoff_tightened: bool,
}

pub(super) struct RoundSearchSnapshot {
    pub(super) conflicts: Arc<ConflictStore>,
    pub(super) max_activity: f64,
    pub(super) activity: Arc<Vec<f64>>,
    pub(super) pseudocosts: Arc<Pseudocosts>,
    pub(super) primal_bound: Option<PrimalBound>,
    pub(super) min_obj_offset: f64,
    pub(super) obj_cutoff: Option<ObjCutoff>,
}

pub(super) struct SlotBudgetPolicy {
    pub(super) budget: Budget,
    pub(super) lp_cfg: LpConfig,
    pub(super) slot_iter_cap: SlotLimit,
    pub(super) slot_work_cap: SlotLimit,
    pub(super) max_plunge_nodes: usize,
    pub(super) max_plunge_iters: u64,
    pub(super) track_cut_activity: bool,
    pub(super) degenerate_slack_tol: f64,
    pub(super) sep_capture: SepCaptureMode,
    pub(super) dual_proof_max_len: Option<usize>,
}

pub(super) struct RoundSnapshot {
    pub(super) model: RoundModelSnapshot,
    pub(super) search: RoundSearchSnapshot,
    pub(super) policy: SlotBudgetPolicy,
}

impl RoundSnapshot {
    #[inline]
    pub(super) fn dual_proof_work_allowed(&self) -> bool {
        self.policy.dual_proof_max_len.is_some()
    }

    pub(super) fn make_slot_lp_cfg(&self, slot_used_iters: u64) -> Option<(LpConfig, Option<u64>)> {
        let mut cfg = self.policy.lp_cfg.clone();
        let mut throttled_cap = None;
        if let Some(cap) = self.policy.slot_iter_cap.cap() {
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
        let p = &self.policy;
        steps_done < p.max_plunge_nodes
            && slot_used_iters < p.max_plunge_iters
            && p.slot_iter_cap.cap().is_none_or(|c| slot_used_iters < c)
            && p.slot_work_cap.cap().is_none_or(|c| slot_work < c)
            && !p.budget.is_time_exceeded()
    }
}

pub(super) fn collect_worker_cut_obs(
    lp_epoch: &LpEpochData,
    lp_sol: &crate::lp::LpSolution,
    degenerate_slack_tol: f64,
) -> Option<Vec<CutRowObs>> {
    (!lp_epoch.active_cuts.is_empty()).then(|| {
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
    if env.config.verbosity.is_verbose() && st.ctrl.nodes_processed >= st.ctrl.last_log_nodes + 500
    {
        st.ctrl.last_log_nodes = (st.ctrl.nodes_processed / 500) * 500;
        let cur_dual = st.current_dual_bound(None);
        println!(
            "nodes={} open={} dual={:.6} primal={:?} iters={} t={:.2}s",
            st.ctrl.nodes_processed,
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

pub(super) type StepNodeMeta = Option<crate::search::types::PseudocostOrigin>;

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
        status: crate::lp::LpStatus,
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
    pub(super) lp_work: u64,
    pub(super) branch_origin: crate::search::types::BranchOrigin,
    pub(super) recovered: bool,
    pub(super) extra_lp_tel: Option<LpTelemetry>,
    pub(super) kind: SlotStepKind,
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

fn lock_or_recover<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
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

        let mut guard = lock_or_recover(&self.shared.state);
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
            .map(|slot| lock_or_recover(slot).take())
            .collect();
        (outcomes, panicked)
    }
}

impl Drop for ParallelTreePool {
    fn drop(&mut self) {
        {
            let mut guard = lock_or_recover(&self.shared.state);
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
    let policy = st.cuts.cut_cache.pool.policy();
    let cur_work = crate::work::current();
    let slots = crate::search::tree_sep::effective_tree_cut_slots(env, st);
    let pool_due = slots.pool > 0
        && st.cuts.cut_cache.pool.has_pooled()
        && st
            .cuts
            .tree_cuts
            .sep
            .has_round_budget(st.ctrl.nodes_processed, cur_work);
    let fresh_due = slots.fresh > 0
        && st
            .cuts
            .tree_cuts
            .fresh
            .has_round_budget(st.ctrl.nodes_processed, cur_work);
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
    let (max_activity, activity) = st.prop.conflicts.activity_snapshot();
    let (obj_cutoff, sep_capture, dual_proof_max_len) = (
        st.current_obj_cutoff(env),
        compute_sep_capture(env, st),
        st.worker_dual_proof_max_len(),
    );
    let lp_epoch = Arc::clone(&st.cuts.lp_epoch);
    let (reduced, map, int_vars) = (&st.model.reduced, &st.model.map, &st.model.int_vars);
    let (root_lb, root_ub, conflicts) = (&st.model.root_lb, &st.model.root_ub, &st.prop.conflicts);
    let Some(par) = st.exec.parallel_mut() else {
        return ((0..inputs.len()).map(|_| None).collect(), true);
    };
    let pool = par.pool.get_or_insert_with(|| {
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
    let track_cut_activity = env
        .config
        .toggles
        .is_enabled(crate::toggles::Component::TreeLpPurge)
        && !lp_epoch.active_cuts.is_empty();
    let snap = RoundSnapshot {
        model: RoundModelSnapshot {
            lp_epoch,
            root_basis: st.cuts.root_basis.clone(),
            root_lb: cached_lb,
            root_ub: cached_ub,
            obj_prop: Arc::clone(&st.prop.obj_prop.model),
            row_act_base: Arc::clone(&st.prop.row_act_base),
            conflict_graph: st.prop.obj_prop.conflict_graph.clone(),
            root_cutoff_tightened: st.prop.obj_prop.root_cutoff_tightened,
        },
        search: RoundSearchSnapshot {
            conflicts: cached_conflicts,
            max_activity,
            activity: Arc::new(activity),
            pseudocosts: Arc::new(st.br.pseudocosts.clone()),
            primal_bound: st.inc.primal_bound(),
            min_obj_offset: st.inc.min_obj_offset(),
            obj_cutoff,
        },
        policy: SlotBudgetPolicy {
            budget: env.budget.with_work_limit(None),
            lp_cfg: params.lp_cfg,
            slot_iter_cap: SlotLimit::from_opt(params.slot_iter_cap),
            slot_work_cap: SlotLimit::from_opt(params.slot_work_cap),
            max_plunge_nodes: params.max_plunge_nodes,
            max_plunge_iters: MAX_PLUNGE_ITERS,
            track_cut_activity,
            degenerate_slack_tol: st.cuts.cut_cache.pool.policy().degenerate_slack_tol,
            sep_capture,
            dual_proof_max_len,
        },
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
            let mut guard = lock_or_recover(&shared.state);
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

        let failed = job.is_some_and(|round| {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run_worker_round(&mut worker, static_data, &round);
            }));
            if res.is_err() {
                round.abort.store(true, Ordering::Relaxed);
                true
            } else {
                false
            }
        });

        let mut guard = lock_or_recover(&shared.state);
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
        let Some(slot_input) = lock_or_recover(&round.slots[idx]).take() else {
            continue;
        };
        #[cfg(test)]
        if round.inject_panic_slot == Some(slot_input.slot_idx) {
            std::panic::resume_unwind(Box::new("simulated persistent worker crash"));
        }
        let outcome = eval_virtual_slot(slot_input, worker, static_data, &round.snap);
        *lock_or_recover(&round.results[idx]) = Some(outcome);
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
