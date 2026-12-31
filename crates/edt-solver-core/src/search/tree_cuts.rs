//! Immutable LP epoch snapshots and lazy `O(n + m)` basis migration for B&B tree search.

use crate::budget::{Budget, Timer};
use crate::cuts::tree_sep::{TreeFreshSepState, TreePoolSepState};
use crate::cuts::{CutId, CutPolicy, CutScope, RootCutCache};
use crate::lp::{
    Basis, DualSimplexSolver, LpConfig, LpProblem, LpSolution, LpStatus, NodeBasis, ScaledLpModel,
    remap_basis_to_epoch,
};
use crate::replay_trace::EpochReason;
use crate::search::fbbt::FbbtWork;
use crate::search::{TreeEnv, TreeState};
use crate::stats::{LpEpochTelemetry, LpTelemetry};
use crate::toggles::Component;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub(super) struct TreeCutManageState {
    pub(super) initial_root_cuts: usize,
    pub(super) last_purge_nodes: u64,
    pub(super) effective_spacing_nodes: u64,
    pub(super) last_epoch_rebuild_work: u64,
    pub(super) window_remap_ok_base: u64,
    pub(super) window_remap_fb_base: u64,
    pub(super) sep: TreePoolSepState,
    pub(super) fresh: TreeFreshSepState,
}

impl TreeCutManageState {
    #[must_use]
    pub(super) fn new(
        policy: CutPolicy,
        num_cols: usize,
        initial_root_cuts: usize,
        tree_start_work: u64,
    ) -> Self {
        Self {
            initial_root_cuts,
            last_purge_nodes: 0,
            effective_spacing_nodes: policy.tree_purge_min_spacing_nodes,
            last_epoch_rebuild_work: 0,
            window_remap_ok_base: 0,
            window_remap_fb_base: 0,
            sep: TreePoolSepState::new(num_cols, tree_start_work),
            fresh: TreeFreshSepState::new(tree_start_work),
        }
    }
}

#[derive(Debug)]
pub(crate) struct LpEpochData {
    pub(crate) id: u32,
    pub(crate) orig_num_rows: usize,
    pub(crate) lp: LpProblem,
    pub(crate) model: Arc<ScaledLpModel>,
    pub(crate) active_cuts: Arc<[CutId]>,
}

impl LpEpochData {
    #[must_use]
    pub(crate) fn initial(
        lp: LpProblem,
        model: Arc<ScaledLpModel>,
        orig_num_rows: usize,
        active_cuts: Vec<CutId>,
    ) -> Self {
        Self {
            id: 0,
            orig_num_rows,
            lp,
            model,
            active_cuts: Arc::from(active_cuts),
        }
    }

    #[must_use]
    pub(crate) fn approx_bytes(&self) -> usize {
        let lp_bytes = self.lp.approx_bytes();
        let model_bytes = self.model.approx_bytes();
        let cuts_bytes = self.active_cuts.len() * std::mem::size_of::<CutId>();
        std::mem::size_of::<Self>() + lp_bytes + model_bytes + cuts_bytes
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BasisResolveKind {
    SameEpoch,
    Remapped,
    Fallback,
}

pub(crate) fn resolve_node_basis_for_epoch<'a>(
    node_basis: Option<&'a NodeBasis>,
    root_basis: Option<&'a Basis>,
    fallback_when_none: bool,
    cur_epoch: &LpEpochData,
    scratch: &'a mut Option<Basis>,
) -> (Option<&'a Basis>, BasisResolveKind) {
    let Some(nb) = node_basis else {
        let b = if fallback_when_none { root_basis } else { None };
        return (b, BasisResolveKind::SameEpoch);
    };
    if nb.matches_epoch(&cur_epoch.active_cuts) {
        return (Some(nb.resolve(scratch)), BasisResolveKind::SameEpoch);
    }
    let old_cuts: &[CutId] = nb.active_cuts().as_ref();
    let old_basis = nb.resolve(scratch);
    match remap_basis_to_epoch(
        old_basis,
        old_cuts,
        &cur_epoch.active_cuts,
        cur_epoch.orig_num_rows,
        cur_epoch.lp.num_cols,
    ) {
        Some(remapped) => {
            let slot = scratch.insert(remapped);
            (Some(slot), BasisResolveKind::Remapped)
        }
        None => (root_basis, BasisResolveKind::Fallback),
    }
}

pub(crate) fn record_basis_migration_tel(
    tel: &mut LpEpochTelemetry,
    kind: BasisResolveKind,
    lp_iters: u64,
    refactors: u64,
) {
    match kind {
        BasisResolveKind::SameEpoch => return,
        BasisResolveKind::Remapped => {
            tel.basis_remap_success = tel.basis_remap_success.saturating_add(1);
        }
        BasisResolveKind::Fallback => {
            tel.basis_remap_fallback = tel.basis_remap_fallback.saturating_add(1);
        }
    }
    tel.post_remap_lp_iters = tel.post_remap_lp_iters.saturating_add(lp_iters);
    tel.post_remap_refactors = tel.post_remap_refactors.saturating_add(refactors);
}

pub(super) fn build_initial_lp_epoch(
    lp: LpProblem,
    model: Arc<ScaledLpModel>,
    cut_cache: &mut RootCutCache,
    lp_bounds_scope: CutScope,
    pool_enabled: bool,
) -> Arc<LpEpochData> {
    let orig_num_rows = lp
        .orig_row_map
        .iter()
        .position(Option::is_none)
        .unwrap_or(lp.num_rows);
    let num_cuts = lp.num_rows.saturating_sub(orig_num_rows);
    if cut_cache.active.orig_num_rows != orig_num_rows {
        for id in cut_cache.active.row_cuts.drain(..) {
            cut_cache.pool.retire_from_lp(id, false);
        }
        cut_cache.active.orig_num_rows = orig_num_rows;
    }
    if cut_cache.active.row_cuts.len() > num_cuts {
        for id in cut_cache.active.truncate_to_lp_rows(lp.num_rows) {
            cut_cache.pool.retire_from_lp(id, false);
        }
    }
    for r in (orig_num_rows + cut_cache.active.row_cuts.len())..lp.num_rows {
        if let Some(id) =
            cut_cache
                .pool
                .insert_lp_row(&lp, r, "root_prior", lp_bounds_scope, pool_enabled)
        {
            cut_cache.active.push(id);
        }
    }
    if cut_cache.active.row_cuts.len() != num_cuts {
        for id in cut_cache.active.row_cuts.drain(..) {
            cut_cache.pool.retire_from_lp(id, false);
        }
        let all_rows = lp.num_rows;
        cut_cache.active.orig_num_rows = all_rows;
        return Arc::new(LpEpochData::initial(lp, model, all_rows, Vec::new()));
    }
    let active_cuts = cut_cache.active.row_cuts.clone();
    Arc::new(LpEpochData::initial(lp, model, orig_num_rows, active_cuts))
}

pub(super) fn apply_lp_epoch_transition(
    st: &mut TreeState<'_, '_>,
    new_lp: LpProblem,
    new_active_cuts: Vec<CutId>,
) -> u64 {
    let t0 = Timer::start();
    let w0 = crate::work::current();
    let prev_bytes = st.lp_epoch.approx_bytes();
    let orig_num_rows = st.lp_epoch.orig_num_rows;
    debug_assert_eq!(
        new_lp.num_rows,
        orig_num_rows + new_active_cuts.len(),
        "new LP row count must equal orig_num_rows + new_active_cuts.len()"
    );

    let rebuild_work_units = (new_lp
        .row_vals
        .len()
        .saturating_mul(12)
        .saturating_add(new_lp.num_rows.saturating_mul(8))
        .saturating_add(new_lp.num_cols.saturating_mul(8))) as u64;
    crate::work::add(rebuild_work_units);

    let new_model = ScaledLpModel::from_lp_with_scaling(&new_lp, st.lp_epoch.model.use_scaling());
    let next_id = st.lp_epoch.id.saturating_add(1);
    let next_epoch = Arc::new(LpEpochData {
        id: next_id,
        orig_num_rows,
        lp: new_lp,
        model: Arc::clone(&new_model),
        active_cuts: Arc::from(new_active_cuts),
    });

    if let Some(rb) = st.root_basis.as_ref() {
        st.root_basis = remap_basis_to_epoch(
            rb,
            &st.lp_epoch.active_cuts,
            &next_epoch.active_cuts,
            orig_num_rows,
            next_epoch.lp.num_cols,
        )
        .map(Arc::new);
    }

    st.metrics
        .telemetry
        .lp
        .merge(&st.lp_solver.take_telemetry());
    st.lp_solver = DualSimplexSolver::from_shared_model(new_model);
    st.fbbt = FbbtWork::new(next_epoch.lp.num_rows);
    st.invalidate_plunge_cache();
    st.sb_scratch
        .resize(next_epoch.lp.num_cols, next_epoch.lp.num_rows);
    st.cut_cache.active.orig_num_rows = orig_num_rows;
    st.cut_cache.active.row_cuts = next_epoch.active_cuts.to_vec();
    st.cut_cache.pool.sync_lp_rows(&st.cut_cache.active);

    let next_bytes = next_epoch.approx_bytes();
    let historical_cut_bytes = collect_historical_cut_slice_bytes(st, &next_epoch.active_cuts);
    let live_bytes = prev_bytes
        .saturating_add(next_bytes)
        .saturating_add(historical_cut_bytes);

    st.lp_epoch = next_epoch;
    st.start_replay_epoch(EpochReason::CutEpoch);

    let dt = t0.elapsed_s();
    let work_used = crate::work::current().saturating_sub(w0);
    let tel = &mut st.metrics.telemetry.lp_epochs;
    tel.epoch_transitions = tel.epoch_transitions.saturating_add(1);
    tel.lp_epoch_rebuild_s += dt;
    tel.lp_epoch_rebuild_work = tel.lp_epoch_rebuild_work.saturating_add(work_used);
    tel.peak_live_epoch_bytes = tel.peak_live_epoch_bytes.max(live_bytes);
    work_used
}

fn purge_cost_benefit_passes(
    st: &TreeState<'_, '_>,
    aged_nnz: usize,
    remaps_total: u64,
    fallback_count: u64,
) -> bool {
    let total_nnz = st.lp_epoch.lp.row_vals.len().max(1) as u64;
    let horizon_nodes = st.total_open_nodes().clamp(16, 128) as u64;
    let avg_iters = (st.metrics.lp_iters / st.nodes_processed.max(1)).clamp(2, 50);
    let expected_saved = (aged_nnz as u64)
        .saturating_mul(horizon_nodes)
        .saturating_mul(avg_iters);
    let rebuild_cost = if st.tree_cuts.last_epoch_rebuild_work > 0 {
        st.tree_cuts.last_epoch_rebuild_work
    } else {
        total_nnz.saturating_mul(24)
    };
    let fb_rate = if remaps_total >= 8 {
        (fallback_count as f64) / (remaps_total as f64)
    } else {
        0.05
    };
    let frontier_penalty =
        ((st.total_open_nodes().min(128) as f64) * fb_rate * (total_nnz as f64) * 2.0) as u64;
    expected_saved > rebuild_cost.saturating_add(frontier_penalty)
}

fn is_cut_safe_to_retire(st: &TreeState<'_, '_>, idx: usize, id: CutId, min_age: u16) -> bool {
    let r = st.lp_epoch.orig_num_rows + idx;
    if r >= st.lp_epoch.lp.num_rows || !st.cut_cache.pool.should_retire_row(id, min_age, true) {
        return false;
    }
    if let Some(rb) = st.root_basis.as_deref()
        && rb.var_status.len() == st.lp_epoch.lp.num_cols + st.lp_epoch.lp.num_rows
    {
        let slack_var = st.lp_epoch.lp.num_cols + r;
        if let Some(&status) = rb.var_status.get(slack_var)
            && !status.is_basic()
        {
            return false;
        }
    }
    true
}

fn remap_fallback_brake_active(st: &TreeState<'_, '_>) -> bool {
    let policy = st.cut_cache.pool.policy();
    if st.tree_cuts.effective_spacing_nodes > policy.tree_purge_min_spacing_nodes {
        return true;
    }
    let tel = st.metrics.telemetry.lp_epochs;
    let win_ok = tel
        .basis_remap_success
        .saturating_sub(st.tree_cuts.window_remap_ok_base);
    let win_fb = tel
        .basis_remap_fallback
        .saturating_sub(st.tree_cuts.window_remap_fb_base);
    let total = win_ok.saturating_add(win_fb);
    total >= 16 && (win_fb as f64) / (total as f64) > policy.tree_purge_max_fallback_rate
}

pub(super) fn maybe_purge_tree_lp_cuts(env: &TreeEnv<'_>, st: &mut TreeState<'_, '_>) -> usize {
    if !env.config.toggles.is_enabled(Component::TreeLpPurge) {
        return 0;
    }
    let policy = st.cut_cache.pool.policy();
    let active_len = st.lp_epoch.active_cuts.len();
    if active_len < policy.tree_purge_min_aged {
        return 0;
    }
    if st.nodes_processed
        < st.tree_cuts
            .last_purge_nodes
            .saturating_add(st.tree_cuts.effective_spacing_nodes)
    {
        return 0;
    }

    let tel = st.metrics.telemetry.lp_epochs;
    let win_ok = tel
        .basis_remap_success
        .saturating_sub(st.tree_cuts.window_remap_ok_base);
    let win_fb = tel
        .basis_remap_fallback
        .saturating_sub(st.tree_cuts.window_remap_fb_base);
    let remaps_total = win_ok.saturating_add(win_fb);
    if remaps_total >= 16 {
        let fb_rate = (win_fb as f64) / (remaps_total as f64);
        if fb_rate > policy.tree_purge_max_fallback_rate {
            st.tree_cuts.effective_spacing_nodes = st
                .tree_cuts
                .effective_spacing_nodes
                .saturating_mul(2)
                .min(2_048);
            st.tree_cuts.last_purge_nodes = st.nodes_processed;
            st.tree_cuts.window_remap_ok_base = tel.basis_remap_success;
            st.tree_cuts.window_remap_fb_base = tel.basis_remap_fallback;
            return 0;
        }
    }

    let orig_num_rows = st.lp_epoch.orig_num_rows;
    let m = st.lp_epoch.lp.num_rows;
    let mut aged_count = 0usize;
    let mut aged_nnz = 0usize;
    for (idx, &id) in st.lp_epoch.active_cuts.iter().enumerate() {
        let r = orig_num_rows + idx;
        if is_cut_safe_to_retire(st, idx, id, policy.tree_lp_age_limit) {
            aged_count += 1;
            aged_nnz += st.lp_epoch.lp.row_starts[r + 1] - st.lp_epoch.lp.row_starts[r];
        }
    }

    if aged_count < policy.tree_purge_min_aged
        || (aged_count as f64) < (active_len as f64) * policy.tree_purge_min_frac
        || !purge_cost_benefit_passes(st, aged_nnz, remaps_total, win_fb)
    {
        return 0;
    }

    let mut keep_row = vec![true; m];
    for (idx, &id) in st.lp_epoch.active_cuts.iter().enumerate() {
        let r = orig_num_rows + idx;
        if is_cut_safe_to_retire(st, idx, id, policy.tree_lp_age_limit) {
            keep_row[r] = false;
        }
    }

    let mut new_lp = st.lp_epoch.lp.clone();
    new_lp.retain_rows(&keep_row);
    let mut new_active_cuts = Vec::with_capacity(active_len - aged_count);
    let mut retired_ids = Vec::with_capacity(aged_count);
    for (idx, &id) in st.lp_epoch.active_cuts.iter().enumerate() {
        let r = orig_num_rows + idx;
        if keep_row.get(r).copied().unwrap_or(true) {
            new_active_cuts.push(id);
        } else {
            retired_ids.push(id);
        }
    }
    let pool_enabled = env.config.toggles.is_enabled(Component::CutPool);
    for id in retired_ids {
        st.cut_cache.pool.retire_from_lp(id, pool_enabled);
    }
    let rebuild_work = apply_lp_epoch_transition(st, new_lp, new_active_cuts);
    st.metrics.telemetry.lp_epochs.tree_lp_cuts_purged = st
        .metrics
        .telemetry
        .lp_epochs
        .tree_lp_cuts_purged
        .saturating_add(aged_count as u64);
    st.tree_cuts.last_purge_nodes = st.nodes_processed;
    st.tree_cuts.last_epoch_rebuild_work = rebuild_work;
    st.tree_cuts.window_remap_ok_base = st.metrics.telemetry.lp_epochs.basis_remap_success;
    st.tree_cuts.window_remap_fb_base = st.metrics.telemetry.lp_epochs.basis_remap_fallback;
    aged_count
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SepCaptureMode {
    Off,
    PrimalOnly,
    PrimalAndGmi { max_depth: u32 },
}

pub(super) struct ParallelGmiCtx {
    pub(super) node_lb: Vec<f64>,
    pub(super) node_ub: Vec<f64>,
    pub(super) basis: Basis,
}

pub(super) struct ParallelSepCandidate {
    pub(super) depth: u32,
    pub(super) min_obj: f64,
    pub(super) primal: Vec<f64>,
    pub(super) gmi_ctx: Option<Box<ParallelGmiCtx>>,
}

pub(super) fn maybe_capture_sep_candidate(
    snap: &crate::search::parallel_pool::RoundSnapshot,
    depth: u32,
    opt: &crate::search::worker::OptimalNodeResult,
    node_bounds: (&[f64], &[f64]),
    best: &mut Option<ParallelSepCandidate>,
) {
    if snap.sep_capture != SepCaptureMode::Off
        && !opt.rc_infeasible
        && !opt.leaf_unresolved
        && !opt.cut_free_fallback
        && opt.int_orig_sol.is_none()
        && !opt.primal.is_empty()
        && !snap.primal_bound.is_some_and(|pb| {
            pb.fathoms_min_dual_with_offset(opt.node_safe_min_dual, snap.min_obj_offset)
        })
        && best.as_ref().is_none_or(|prev| {
            opt.node_safe_min_dual
                .total_cmp(&prev.min_obj)
                .then_with(|| depth.cmp(&prev.depth))
                == std::cmp::Ordering::Less
        })
    {
        let gmi_ctx = match snap.sep_capture {
            SepCaptureMode::PrimalAndGmi { max_depth } if depth <= max_depth => {
                Some(Box::new(ParallelGmiCtx {
                    node_lb: node_bounds.0.to_vec(),
                    node_ub: node_bounds.1.to_vec(),
                    basis: opt.basis.clone(),
                }))
            }
            _ => None,
        };
        *best = Some(ParallelSepCandidate {
            depth,
            min_obj: opt.node_safe_min_dual,
            primal: opt.primal.clone(),
            gmi_ctx,
        });
    }
}

pub(super) fn compact_due_aged_cuts(
    env: &TreeEnv<'_>,
    st: &TreeState<'_, '_>,
    extra_cap: usize,
) -> (LpProblem, Vec<CutId>, Vec<CutId>) {
    let policy = st.cut_cache.pool.policy();
    let orig_num_rows = st.lp_epoch.orig_num_rows;
    let m = st.lp_epoch.lp.num_rows;
    let active_len = st.lp_epoch.active_cuts.len();
    let purge_enabled =
        env.config.toggles.is_enabled(Component::TreeLpPurge) && !remap_fallback_brake_active(st);
    let aged_count = if purge_enabled {
        st.lp_epoch
            .active_cuts
            .iter()
            .enumerate()
            .filter(|&(idx, &id)| is_cut_safe_to_retire(st, idx, id, policy.tree_lp_age_limit))
            .count()
    } else {
        0
    };

    let mut new_lp = st.lp_epoch.lp.clone();
    let mut new_active_cuts = Vec::with_capacity(active_len + extra_cap);
    if !purge_enabled || aged_count < (policy.tree_purge_min_aged / 2).max(8) {
        new_active_cuts.extend_from_slice(&st.lp_epoch.active_cuts);
        return (new_lp, new_active_cuts, Vec::new());
    }
    let mut keep_row = vec![true; m];
    let mut retired = Vec::with_capacity(aged_count);
    for (idx, &id) in st.lp_epoch.active_cuts.iter().enumerate() {
        let r = orig_num_rows + idx;
        if is_cut_safe_to_retire(st, idx, id, policy.tree_lp_age_limit) {
            keep_row[r] = false;
            retired.push(id);
        } else {
            new_active_cuts.push(id);
        }
    }
    new_lp.retain_rows(&keep_row);
    (new_lp, new_active_cuts, retired)
}

fn collect_historical_cut_slice_bytes(st: &TreeState<'_, '_>, cur_cuts: &Arc<[CutId]>) -> usize {
    let mut seen_ptrs: Vec<usize> = Vec::new();
    let mut total = 0usize;
    let cur_ptr = Arc::as_ptr(cur_cuts).cast::<()>() as usize;
    let mut visit = |basis: Option<&NodeBasis>| {
        let Some(cuts) = basis.map(NodeBasis::active_cuts) else {
            return;
        };
        let ptr = Arc::as_ptr(cuts).cast::<()>() as usize;
        if ptr != cur_ptr && !seen_ptrs.contains(&ptr) {
            seen_ptrs.push(ptr);
            total = total.saturating_add(cuts.len() * std::mem::size_of::<CutId>());
        }
    };
    if let Some(ref p) = st.active_plunge {
        visit(p.basis.as_ref());
    }
    for node in &st.open_nodes {
        visit(node.basis.as_ref());
    }
    for node in st.carried_plunge.iter().flatten() {
        visit(node.basis.as_ref());
    }
    total
}

fn cut_free_row_count(lp: &LpProblem) -> usize {
    lp.orig_row_map
        .iter()
        .position(Option::is_none)
        .unwrap_or(lp.num_rows)
        .min(lp.num_rows)
}

pub(super) fn pad_cut_free_solution(
    sol: &mut LpSolution,
    orig_m: usize,
    full_n: usize,
    full_m: usize,
) {
    let extra_rows = full_m.saturating_sub(orig_m);
    if extra_rows == 0 {
        return;
    }
    if sol.basis.basic_vars.len() == orig_m && sol.basis.var_status.len() == full_n + orig_m {
        sol.basis.extend_for_new_rows(full_n, extra_rows);
    }
    sol.basis.dse_weights = None;
    if sol.row_duals.len() == orig_m {
        sol.row_duals.resize(full_m, 0.0);
    }
}

/// Solves the exact cut-free relaxation (`0..orig_m` rows only) when a cut-augmented node LP
/// fails with `NumericalError`, padding `basis` and `row_duals` back to `lp.num_rows`.
pub(super) fn try_cut_free_fallback(
    lp: &LpProblem,
    bounds: (&[f64], &[f64]),
    base_cfg: &LpConfig,
    rem_iters: u64,
    budget: Budget,
) -> (Option<LpSolution>, u64, LpTelemetry, LpTelemetry) {
    let orig_m = cut_free_row_count(lp);
    if orig_m >= lp.num_rows || rem_iters == 0 || budget.is_time_exceeded() {
        return (None, 0, LpTelemetry::default(), LpTelemetry::default());
    }
    let mut cf_lp = lp.clone();
    let mut keep = vec![true; lp.num_rows];
    keep[orig_m..lp.num_rows].fill(false);
    cf_lp.retain_rows(&keep);

    let mut total_iters = 0u64;
    let mut acc_tel = LpTelemetry::default();
    let mut safe_tel = LpTelemetry::default();
    let mut stop_sol = None;
    for (use_scaling, salt) in [(true, 0x517c_c1b7u64), (false, 0x2545_f491u64)] {
        let rem = rem_iters.saturating_sub(total_iters);
        if rem == 0 || budget.is_time_exceeded() {
            break;
        }
        let mut solver = DualSimplexSolver::new(&cf_lp, use_scaling);
        let cfg = LpConfig {
            max_iters: rem,
            time_limit_s: budget.lp_time_limit_s(base_cfg.time_limit_s),
            seed: base_cfg.seed.wrapping_add(salt),
            use_scaling,
            ..base_cfg.clone()
        };
        let mut sol = solver.solve_with_bounds(bounds.0, bounds.1, None, &cfg);
        total_iters = total_iters.saturating_add(sol.iters);
        safe_tel.merge(&sol.telemetry);
        acc_tel.merge(&solver.take_telemetry());
        match sol.status {
            LpStatus::Optimal | LpStatus::DualCutoff | LpStatus::Infeasible => {
                pad_cut_free_solution(&mut sol, orig_m, lp.num_cols, lp.num_rows);
                return (Some(sol), total_iters, acc_tel, safe_tel);
            }
            LpStatus::TimeLimit | LpStatus::IterationLimit => {
                pad_cut_free_solution(&mut sol, orig_m, lp.num_cols, lp.num_rows);
                stop_sol = Some(sol);
                break;
            }
            LpStatus::NumericalError | LpStatus::Unbounded => {}
        }
    }
    (stop_sol, total_iters, acc_tel, safe_tel)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::Budget;
    use crate::index::ColIdx;
    use crate::presolve::PresolveMap;
    use crate::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
    use crate::replay_trace::{ReplayHeader, ReplayRecord, ReplayTraceConfig};
    use crate::search::node::run_serial_node_step;
    use crate::search::parallel::run_parallel_batch_step;
    use crate::search::restart::seed_root_children;
    use crate::search::root::{RootEnv, RootOutcome, solve_root_with_restarts};
    use crate::search::types::{SearchConfig, SearchOutput, SearchProblem};
    use crate::search::{LoopControl, TreeEnv, TreeState};
    use crate::stats::SolveStatus;
    use crate::toggles::SolverToggles;
    use crate::trace_log::TraceLog;

    fn make_epoch_test_mip() -> MipProblem {
        let objs = [-7.0, -6.0, -5.0, -8.0, -4.0, -9.0, -3.0, -5.0, -6.0, -4.0];
        let vars = objs
            .iter()
            .enumerate()
            .map(|(i, &obj)| Variable {
                name: format!("x{i}"),
                var_type: VarType::Binary,
                lb: 0.0,
                ub: 1.0,
                obj,
            })
            .collect();
        let cols: Vec<ColIdx> = (0..10).map(|i| ColIdx(i as u32)).collect();
        let rows = vec![
            ConstraintRow {
                name: "r0".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 15.5,
                cols: cols.clone(),
                vals: vec![4.0, 3.0, 2.0, 5.0, 2.0, 6.0, 1.0, 3.0, 4.0, 2.0],
            },
            ConstraintRow {
                name: "r1".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 11.5,
                cols: cols.clone(),
                vals: vec![2.0, 4.0, 3.0, 2.0, 3.0, 3.0, 2.0, 4.0, 1.0, 3.0],
            },
            ConstraintRow {
                name: "r2".to_string(),
                sense: RowSense::Le,
                lhs: f64::NEG_INFINITY,
                rhs: 4.5,
                cols,
                vals: vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            },
        ];
        MipProblem::new(
            "epoch_test".to_string(),
            "obj".to_string(),
            ObjSense::Minimize,
            0.0,
            vars,
            rows,
        )
    }

    fn make_replay_header(prob: &MipProblem, seed: u64, threads: usize) -> ReplayHeader {
        ReplayHeader {
            schema_version: crate::replay_trace::REPLAY_TRACE_SCHEMA_VERSION,
            instance: "epoch_test".to_string(),
            model_fingerprint: crate::replay_trace::fingerprint_mip(prob),
            seed,
            threads,
            deterministic: true,
            node_limit: None,
            lp_iter_limit: None,
            work_limit: None,
            max_bytes: ReplayTraceConfig::default().max_bytes,
            lp_method: "auto".to_string(),
            disabled_components: Vec::new(),
        }
    }

    fn run_forced_epoch_solve(
        prob: &MipProblem,
        threads: usize,
        with_replay: bool,
    ) -> Option<SearchOutput> {
        let n = prob.num_vars();
        let map = PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: Vec::new(),
            postsolve_ops: Vec::new(),
        };
        let mut toggles = SolverToggles::default();
        toggles.disable(Component::TreeFreshCuts);
        let cfg = SearchConfig {
            time_limit_s: 10.0,
            seed: 42,
            threads,
            verbose: false,
            enable_strong_branching: false,
            enable_heuristics: false,
            max_nodes: None,
            allow_submip: false,
            toggles,
            lp_method: crate::lp::LpMethod::Auto,
            shadow_cut_pool: false,
            initial_primal_cutoff: None,
        };
        let sp = SearchProblem {
            orig: prob,
            reduced: prob,
            map: &map,
            initial_conflicts: &[],
            block_proj_cert: None,
        };
        let mut trace = TraceLog::default();
        let root_env = RootEnv {
            orig_problem: prob,
            config: &cfg,
            debug_sol: None,
            budget: Budget::unbounded(),
            obj_is_integral: true,
            obj_lattice: None,
        };
        let RootOutcome::Ready(ready) = solve_root_with_restarts(&root_env, sp, &mut trace, None)
        else {
            return None;
        };
        let replay_header = with_replay.then(|| make_replay_header(prob, cfg.seed, threads));
        let env = TreeEnv {
            orig_problem: prob,
            config: &cfg,
            debug_sol: None,
            budget: Budget::unbounded(),
            obj_is_integral: true,
            obj_lattice: None,
            effective_node_limit: None,
            num_workers: threads,
        };
        let (mut st, root_primal, root_basis, root_obj) =
            TreeState::from_root(*ready, threads, true, &mut trace, replay_header);
        assert!(seed_root_children(
            &env,
            &mut st,
            &root_primal,
            &root_basis,
            root_obj
        ));

        let base_lp = st.lp().clone();
        let mut epoch1_lp = base_lp.clone();
        let added = epoch1_lp.add_rows_batch(&[
            ((0..n).collect(), vec![1.0; n], f64::NEG_INFINITY, 4.0),
            (vec![0, 1], vec![1.0, 1.0], f64::NEG_INFINITY, 2.0),
        ]);
        assert_eq!(added, 2);
        apply_lp_epoch_transition(&mut st, epoch1_lp, vec![CutId(100), CutId(101)]);

        let mut transitioned_epoch2 = false;
        while st.total_open_nodes() > 0 {
            if !transitioned_epoch2 && st.nodes_processed >= 4 {
                let mut epoch2_lp = base_lp.clone();
                let added2 = epoch2_lp.add_rows_batch(&[(
                    vec![2, 3],
                    vec![1.0, 1.0],
                    f64::NEG_INFINITY,
                    2.0,
                )]);
                assert_eq!(added2, 1);
                apply_lp_epoch_transition(&mut st, epoch2_lp, vec![CutId(102)]);
                transitioned_epoch2 = true;
            }
            if env.num_workers > 1 && st.total_open_nodes() >= 2 {
                match run_parallel_batch_step(&env, &mut st) {
                    LoopControl::Continue => continue,
                    LoopControl::Break => break,
                    LoopControl::FallthroughToSerial => {}
                }
            }
            st.drain_carried_into_open();
            if matches!(run_serial_node_step(&env, &mut st), LoopControl::Break) {
                break;
            }
        }
        Some(st.finish())
    }

    #[test]
    fn forced_cut_epochs_emit_replay_epoch_and_are_deterministic_across_1_and_4_threads() {
        let prob = make_epoch_test_mip();
        let out_1t_opt = run_forced_epoch_solve(&prob, 1, true);
        let out_4t_a_opt = run_forced_epoch_solve(&prob, 4, true);
        let out_4t_b_opt = run_forced_epoch_solve(&prob, 4, false);
        assert!(out_1t_opt.is_some() && out_4t_a_opt.is_some() && out_4t_b_opt.is_some());
        let (Some(out_1t), Some(out_4t_a), Some(out_4t_b)) =
            (out_1t_opt, out_4t_a_opt, out_4t_b_opt)
        else {
            return;
        };

        assert_eq!(out_1t.status, SolveStatus::Optimal);
        assert_eq!(out_4t_a.status, SolveStatus::Optimal);
        assert_eq!(out_4t_b.status, SolveStatus::Optimal);
        assert_eq!(out_1t.primal_bound, out_4t_a.primal_bound);
        assert_eq!(out_4t_a.primal_bound, out_4t_b.primal_bound);

        assert_eq!(out_4t_a.nodes, out_4t_b.nodes);
        assert_eq!(out_4t_a.lp_iters, out_4t_b.lp_iters);
        assert_eq!(
            out_4t_a.telemetry.lp_epochs.basis_remap_success,
            out_4t_b.telemetry.lp_epochs.basis_remap_success
        );
        assert_eq!(
            out_4t_a.telemetry.lp_epochs.basis_remap_fallback,
            out_4t_b.telemetry.lp_epochs.basis_remap_fallback
        );
        assert_eq!(
            out_4t_a.telemetry.lp_epochs.post_remap_lp_iters,
            out_4t_b.telemetry.lp_epochs.post_remap_lp_iters
        );
        assert_eq!(
            out_4t_a.telemetry.lp_epochs.post_remap_refactors,
            out_4t_b.telemetry.lp_epochs.post_remap_refactors
        );

        for out in [&out_1t, &out_4t_a] {
            let ep = out.telemetry.lp_epochs;
            assert!(ep.epoch_transitions >= 2);
            assert!(
                ep.basis_remap_success + ep.basis_remap_fallback > 0,
                "expected basis migration events after forced cut epochs"
            );
            assert!(ep.peak_live_epoch_bytes > 0);
        }

        assert!(out_1t.replay_trace.is_some());
        let Some(replay) = out_1t.replay_trace.as_ref() else {
            return;
        };
        let cut_epochs: Vec<_> = replay
            .records
            .iter()
            .filter_map(|ev| match ev {
                ReplayRecord::Epoch(e) if e.reason == EpochReason::CutEpoch => Some(e),
                _ => None,
            })
            .collect();
        assert!(cut_epochs.len() >= 2);
        assert_eq!(cut_epochs[0].num_cut_rows, 2);
        assert_eq!(cut_epochs[1].num_cut_rows, 1);
        assert_ne!(
            cut_epochs[0].matrix_fingerprint,
            cut_epochs[1].matrix_fingerprint
        );
        let post_epoch_nodes = replay
            .records
            .iter()
            .filter(|ev| matches!(ev, ReplayRecord::NodeLp(n) if n.epoch >= cut_epochs[0].epoch))
            .count();
        assert!(post_epoch_nodes > 0);
    }

    fn install_synthetic_tree_cuts(
        st: &mut TreeState<'_, '_>,
        n: usize,
        count: usize,
    ) -> Vec<CutId> {
        use crate::cuts::{Cut, GlobalCut};
        let orig_rows = st.lp_epoch.orig_num_rows;
        let mut lp_with_cuts = st.lp().clone();
        let mut cut_ids = Vec::with_capacity(count);
        for k in 0..count {
            let col0 = k % n;
            let col1 = (k + 1) % n;
            let rhs = 2.0 + (k as f64) * 0.01;
            let cut = Cut {
                cols: vec![col0, col1],
                vals: vec![1.0, 1.0],
                rhs,
                efficacy: 0.1,
                norm: std::f64::consts::SQRT_2,
                family: "test_tree",
            };
            let added = lp_with_cuts.add_rows_batch(&[(
                cut.cols.clone(),
                cut.vals.clone(),
                f64::NEG_INFINITY,
                cut.rhs,
            )]);
            assert_eq!(added, 1);
            let id = st
                .cut_cache
                .pool
                .insert_in_lp(GlobalCut::global(cut), orig_rows + k, true);
            cut_ids.push(id);
        }
        apply_lp_epoch_transition(st, lp_with_cuts, cut_ids.clone());
        cut_ids
    }

    fn test_search_config(threads: usize) -> SearchConfig {
        SearchConfig {
            time_limit_s: 10.0,
            seed: 42,
            threads,
            verbose: false,
            enable_strong_branching: false,
            enable_heuristics: false,
            max_nodes: None,
            allow_submip: false,
            toggles: SolverToggles::default(),
            lp_method: crate::lp::LpMethod::Auto,
            shadow_cut_pool: false,
            initial_primal_cutoff: None,
        }
    }

    fn test_tree_env<'a>(prob: &'a MipProblem, cfg: &'a SearchConfig) -> TreeEnv<'a> {
        TreeEnv {
            orig_problem: prob,
            config: cfg,
            debug_sol: None,
            budget: Budget::unbounded(),
            obj_is_integral: true,
            obj_lattice: None,
            effective_node_limit: None,
            num_workers: cfg.threads,
        }
    }

    #[test]
    fn tree_lp_purge_protects_degenerate_cuts_retires_aged_to_pool_and_backs_off_on_fallbacks() {
        use crate::cuts::{CutLocation, CutRowObs};

        let prob = make_epoch_test_mip();
        let n = prob.num_vars();
        let map = PresolveMap {
            orig_num_vars: n,
            reduced_to_orig: (0..n).collect(),
            fixed_values: Vec::new(),
            postsolve_ops: Vec::new(),
        };
        let cfg = test_search_config(1);
        let sp = SearchProblem {
            orig: &prob,
            reduced: &prob,
            map: &map,
            initial_conflicts: &[],
            block_proj_cert: None,
        };
        let mut trace = TraceLog::default();
        let root_env = RootEnv {
            orig_problem: &prob,
            config: &cfg,
            debug_sol: None,
            budget: Budget::unbounded(),
            obj_is_integral: true,
            obj_lattice: None,
        };
        let RootOutcome::Ready(ready) = solve_root_with_restarts(&root_env, sp, &mut trace, None)
        else {
            return;
        };
        let env = test_tree_env(&prob, &cfg);
        let (mut st, root_primal, root_basis, root_obj) =
            TreeState::from_root(*ready, 1, true, &mut trace, None);
        assert!(seed_root_children(
            &env,
            &mut st,
            &root_primal,
            &root_basis,
            root_obj
        ));

        let orig_rows = st.lp_epoch.orig_num_rows;
        let cut_ids = install_synthetic_tree_cuts(&mut st, n, 40);

        let obs: Vec<CutRowObs> = (0..40usize)
            .map(|k| CutRowObs {
                is_tight: k >= 36,
                slack: if k < 36 { 0.5 } else { 0.0 },
                dual_abs: 0.0,
            })
            .collect();
        for _ in 0..10 {
            st.cut_cache
                .pool
                .apply_lp_activity_obs(&obs, &st.cut_cache.active);
        }
        st.nodes_processed = 200;
        st.metrics.lp_iters = 4_000;
        st.tree_cuts.last_epoch_rebuild_work = 100;

        st.metrics.telemetry.lp_epochs.basis_remap_success = 10;
        st.metrics.telemetry.lp_epochs.basis_remap_fallback = 10;
        let prev_spacing = st.tree_cuts.effective_spacing_nodes;
        assert_eq!(maybe_purge_tree_lp_cuts(&env, &mut st), 0);
        assert_eq!(st.tree_cuts.effective_spacing_nodes, prev_spacing * 2);

        st.nodes_processed = 500;
        let mut off_cfg = test_search_config(1);
        off_cfg.toggles.disable(Component::TreeLpPurge);
        let off_env = test_tree_env(&prob, &off_cfg);
        assert_eq!(maybe_purge_tree_lp_cuts(&off_env, &mut st), 0);

        let purged = maybe_purge_tree_lp_cuts(&env, &mut st);
        assert_eq!(purged, 36);
        assert!(st.metrics.telemetry.lp_epochs.lp_epoch_rebuild_work > 0);
        assert_eq!(st.lp().num_rows, orig_rows + 4);
        assert_eq!(st.lp_epoch.active_cuts.as_ref(), &cut_ids[36..40]);
        assert_eq!(st.metrics.telemetry.lp_epochs.tree_lp_cuts_purged, 36);
        for &id in &cut_ids[..36] {
            let entry = st.cut_cache.pool.get(id);
            assert!(
                entry.is_some_and(|e| matches!(e.location, CutLocation::Pooled { pool_age: 0 })),
                "purged cut {id:?} must return to GlobalCutPool as Pooled {{ pool_age: 0 }}"
            );
        }
        for &id in &cut_ids[36..40] {
            let entry = st.cut_cache.pool.get(id);
            assert!(
                entry.is_some_and(|e| matches!(e.location, CutLocation::InLp { .. })),
                "degenerate zero-slack cut {id:?} must stay InLp"
            );
        }
    }

    #[test]
    fn live_tree_lp_purge_is_deterministic_across_parallel_runs() {
        let prob = make_epoch_test_mip();
        let run_once = |threads: usize| -> Option<SearchOutput> {
            let n = prob.num_vars();
            let map = PresolveMap {
                orig_num_vars: n,
                reduced_to_orig: (0..n).collect(),
                fixed_values: Vec::new(),
                postsolve_ops: Vec::new(),
            };
            let cfg = test_search_config(threads);
            let sp = SearchProblem {
                orig: &prob,
                reduced: &prob,
                map: &map,
                initial_conflicts: &[],
                block_proj_cert: None,
            };
            let mut trace = TraceLog::default();
            let root_env = RootEnv {
                orig_problem: &prob,
                config: &cfg,
                debug_sol: None,
                budget: Budget::unbounded(),
                obj_is_integral: true,
                obj_lattice: None,
            };
            let RootOutcome::Ready(ready) =
                solve_root_with_restarts(&root_env, sp, &mut trace, None)
            else {
                return None;
            };
            let env = TreeEnv {
                orig_problem: &prob,
                config: &cfg,
                debug_sol: None,
                budget: Budget::unbounded(),
                obj_is_integral: true,
                obj_lattice: None,
                effective_node_limit: None,
                num_workers: threads,
            };
            let (mut st, root_primal, root_basis, root_obj) =
                TreeState::from_root(*ready, threads, true, &mut trace, None);
            assert!(seed_root_children(
                &env,
                &mut st,
                &root_primal,
                &root_basis,
                root_obj
            ));
            let _ = install_synthetic_tree_cuts(&mut st, n, 36);
            st.tree_cuts.effective_spacing_nodes = 4;
            st.tree_cuts.last_epoch_rebuild_work = 1;
            while st.total_open_nodes() > 0 {
                if env.num_workers > 1 && st.total_open_nodes() >= 2 {
                    match run_parallel_batch_step(&env, &mut st) {
                        LoopControl::Continue => continue,
                        LoopControl::Break => break,
                        LoopControl::FallthroughToSerial => {}
                    }
                }
                st.drain_carried_into_open();
                if matches!(run_serial_node_step(&env, &mut st), LoopControl::Break) {
                    break;
                }
            }
            Some(st.finish())
        };

        let a = run_once(4);
        let b = run_once(4);
        let s = run_once(1);
        assert!(a.is_some() && b.is_some() && s.is_some());
        let (Some(a), Some(b), Some(s)) = (a, b, s) else {
            return;
        };
        assert_eq!(a.status, SolveStatus::Optimal);
        assert_eq!(s.status, SolveStatus::Optimal);
        assert_eq!(a.primal_bound, s.primal_bound);
        assert_eq!(a.nodes, b.nodes);
        assert_eq!(a.lp_iters, b.lp_iters);
        assert_eq!(
            a.telemetry.lp_epochs.tree_lp_cuts_purged,
            b.telemetry.lp_epochs.tree_lp_cuts_purged
        );
        assert!(
            a.telemetry.lp_epochs.tree_lp_cuts_purged > 0
                || s.telemetry.lp_epochs.tree_lp_cuts_purged > 0,
            "expected live in-tree purge to retire inactive synthetic cuts"
        );
    }

    #[test]
    fn cut_free_fallback_pads_basis_duals_and_farkas_safely_for_all_consumers() {
        let prob = make_epoch_test_mip();
        let n = prob.num_vars();
        let base_lp = LpProblem::from_mip(&prob, None, None);
        let orig_m = base_lp.num_rows;
        let mut lp_with_cuts = base_lp.clone();
        let added = lp_with_cuts.add_rows_batch(&[
            ((0..n).collect(), vec![1.0; n], f64::NEG_INFINITY, 4.0),
            (vec![0, 1, 2], vec![1.0, 1.0, 1.0], f64::NEG_INFINITY, 2.0),
        ]);
        assert_eq!(added, 2);
        assert_eq!(lp_with_cuts.num_rows, orig_m + 2);
        assert_eq!(cut_free_row_count(&lp_with_cuts), orig_m);

        let cfg = LpConfig::default();
        let (cf_sol_opt, cf_iters, cf_tel, _safe_tel) = try_cut_free_fallback(
            &lp_with_cuts,
            (&lp_with_cuts.col_lb, &lp_with_cuts.col_ub),
            &cfg,
            5_000,
            Budget::unbounded(),
        );
        assert!(cf_tel.solves >= 1);
        assert!(cf_iters <= 5_000);
        assert!(
            cf_sol_opt.is_some(),
            "expected cut-free fallback to solve relaxation cleanly"
        );
        let Some(cf_sol) = cf_sol_opt else {
            return;
        };
        assert_eq!(cf_sol.status, LpStatus::Optimal);
        assert_eq!(cf_sol.basis.basic_vars.len(), lp_with_cuts.num_rows);
        assert_eq!(cf_sol.basis.var_status.len(), n + lp_with_cuts.num_rows);
        assert!(cf_sol.basis.dse_weights.is_none());
        assert_eq!(cf_sol.row_duals.len(), lp_with_cuts.num_rows);
        assert_eq!(cf_sol.row_duals[orig_m], 0.0);
        assert_eq!(cf_sol.row_duals[orig_m + 1], 0.0);
        assert!(cf_sol.safe_dual_bound.is_some());

        // Downstream cut-activity observer must not panic on padded dimensions.
        let obs = crate::cuts::observe_lp_cut_activity(
            &lp_with_cuts,
            orig_m,
            2,
            &cf_sol.basis,
            &cf_sol.primal,
            &cf_sol.row_duals,
            1e-6,
        );
        assert_eq!(obs.len(), 2);

        // Downstream local reduced-cost fixing must accept the padded basis + safe dual.
        let mut lb = lp_with_cuts.col_lb.clone();
        let mut ub = lp_with_cuts.col_ub.clone();
        let mut rc_changes = Vec::new();
        let Some(exact_dual) = cf_sol.safe_dual_bound else {
            return;
        };
        let rc_in = crate::search::submip::RcFixInput {
            reduced: &prob,
            reduced_costs: &cf_sol.reduced_costs,
            basis: &cf_sol.basis,
            exact_dual,
            orig_sense: prob.obj_sense,
            inc_min_obj: 0.0,
        };
        assert!(crate::search::submip::apply_local_reduced_cost_fixing(
            &rc_in,
            &mut lb,
            &mut ub,
            &mut rc_changes,
        ));

        // Extended cut-free basis must be a valid nonsingular warm-start basis for the full LP.
        let mut full_solver = DualSimplexSolver::new(&lp_with_cuts, true);
        let warm_sol = full_solver.solve_with_bounds(
            &lp_with_cuts.col_lb,
            &lp_with_cuts.col_ub,
            Some(&cf_sol.basis),
            &cfg,
        );
        assert_eq!(warm_sol.status, LpStatus::Optimal);
    }

    #[test]
    fn cut_free_fallback_infeasible_farkas_ray_stays_in_original_rows() {
        let prob = make_epoch_test_mip();
        let n = prob.num_vars();
        let mut lp_with_cuts = LpProblem::from_mip(&prob, None, None);
        let orig_m = lp_with_cuts.num_rows;
        assert_eq!(
            lp_with_cuts.add_rows_batch(&[(
                (0..n).collect(),
                vec![1.0; n],
                f64::NEG_INFINITY,
                4.0
            )]),
            1
        );
        let inf_lb = vec![1.0; n];
        let inf_ub = vec![1.0; n];
        let (inf_sol_opt, _, _, _) = try_cut_free_fallback(
            &lp_with_cuts,
            (&inf_lb, &inf_ub),
            &LpConfig::default(),
            5_000,
            Budget::unbounded(),
        );
        assert!(inf_sol_opt.is_some());
        let Some(inf_sol) = inf_sol_opt else {
            return;
        };
        assert_eq!(inf_sol.status, LpStatus::Infeasible);
        assert_eq!(inf_sol.basis.basic_vars.len(), lp_with_cuts.num_rows);
        assert_eq!(inf_sol.basis.var_status.len(), n + lp_with_cuts.num_rows);
        if let Some(ray) = inf_sol.farkas_ray.as_deref() {
            assert!(ray.iter().all(|&(r, _)| r < orig_m));
        }
    }
}
