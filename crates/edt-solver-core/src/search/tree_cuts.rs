//! Immutable LP epoch snapshots and lazy `O(n + m)` basis migration for B&B tree search.

use crate::budget::Timer;
use crate::cuts::{CutId, CutScope, RootCutCache};
use crate::lp::{
    Basis, DualSimplexSolver, LpProblem, NodeBasis, ScaledLpModel, remap_basis_to_epoch,
};
use crate::replay_trace::EpochReason;
use crate::search::TreeState;
use crate::search::fbbt::FbbtWork;
use crate::stats::LpEpochTelemetry;
use std::sync::Arc;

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
                .insert_lp_row(&lp, r, "root_prior", CutScope::Global, pool_enabled)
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

#[allow(dead_code)]
pub(super) fn apply_lp_epoch_transition(
    st: &mut TreeState<'_, '_>,
    new_lp: LpProblem,
    new_active_cuts: Vec<CutId>,
) {
    let t0 = Timer::start();
    let w0 = crate::work::current();
    let prev_bytes = st.lp_epoch.approx_bytes();
    let orig_num_rows = st.lp_epoch.orig_num_rows;
    debug_assert_eq!(
        new_lp.num_rows,
        orig_num_rows + new_active_cuts.len(),
        "new LP row count must equal orig_num_rows + new_active_cuts.len()"
    );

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
        let cfg = SearchConfig {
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
        };
        let sp = SearchProblem {
            orig: prob,
            reduced: prob,
            map: &map,
            initial_conflicts: &[],
        };
        let mut trace = TraceLog::default();
        let root_env = RootEnv {
            orig_problem: prob,
            config: &cfg,
            debug_sol: None,
            budget: Budget::unbounded(),
            obj_is_integral: true,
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
}
