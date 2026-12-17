use crate::index::NodeId;
use crate::lp::{LpConfig, LpSolution, LpStatus};
use crate::replay_trace::{
    EpochReason, EpochStartInput, NodeLpRecordInput, ReplayHeader, ReplayRecorder,
};
use crate::search::TreeState;
use crate::search::node_lp::NodeLpOut;
use crate::search::parallel_pool::{OptimalStepOutcome, SlotStepKind, VirtualSlotOutcome};
use crate::search::root::RootReady;
use crate::search::types::SearchNode;

pub(super) struct WorkerReplaySnap {
    pub(super) parent_id: Option<NodeId>,
    pub(super) depth: u32,
    pub(super) dual_cutoff_active: bool,
    pub(super) has_rc_fix_delta: bool,
    pub(super) node_lb: Vec<f64>,
    pub(super) node_ub: Vec<f64>,
    pub(super) lp_status: LpStatus,
    pub(super) lp_iters: u64,
    pub(super) lp_obj: f64,
    pub(super) step_work: u64,
    pub(super) farkas_ray: Option<Vec<(usize, f64)>>,
}

pub(super) fn capture_worker_replay_snap(
    node: &SearchNode,
    lp_cfg: &LpConfig,
    node_lb: &[f64],
    node_ub: &[f64],
    lp_sol: &LpSolution,
    lp_iters: u64,
) -> WorkerReplaySnap {
    WorkerReplaySnap {
        parent_id: node.parent_id,
        depth: node.depth,
        dual_cutoff_active: lp_cfg.dual_obj_cutoff.is_some(),
        has_rc_fix_delta: node.bound_changes.iter().any(|bc| bc.from_rc_fix),
        node_lb: node_lb.to_vec(),
        node_ub: node_ub.to_vec(),
        lp_status: lp_sol.status,
        lp_iters,
        lp_obj: lp_sol.obj_value,
        step_work: 0,
        farkas_ray: lp_sol.farkas_ray.clone(),
    }
}

pub(super) fn init_replay_state(
    replay_header: Option<ReplayHeader>,
    ready: &RootReady,
    root_lb: &[f64],
    root_ub: &[f64],
) -> (Option<ReplayRecorder>, Vec<f64>, Vec<f64>) {
    match replay_header {
        Some(header) => {
            let mut rec = ReplayRecorder::new(header);
            rec.start_epoch(&EpochStartInput {
                reason: EpochReason::InitialTree,
                reduced: &ready.reduced,
                lp: &ready.lp,
                base_lb: root_lb,
                base_ub: root_ub,
                int_vars: &ready.int_vars,
                incumbent_min_obj: ready.inc.min_obj,
                incumbent_dependent_bounds: ready.root_rc_fixed_any,
            });
            (Some(rec), root_lb.to_vec(), root_ub.to_vec())
        }
        None => (None, Vec::new(), Vec::new()),
    }
}

impl TreeState<'_, '_> {
    pub(super) fn start_replay_epoch(&mut self, reason: EpochReason) {
        if let Some(ref mut rec) = self.replay {
            let inc_dep = rec.epoch_incumbent_dependent();
            self.replay_base_lb.clone_from(&self.root_lb);
            self.replay_base_ub.clone_from(&self.root_ub);
            rec.start_epoch(&EpochStartInput {
                reason,
                reduced: &self.reduced,
                lp: &self.lp,
                base_lb: &self.replay_base_lb,
                base_ub: &self.replay_base_ub,
                int_vars: &self.int_vars,
                incumbent_min_obj: self.inc.min_obj,
                incumbent_dependent_bounds: inc_dep,
            });
        }
    }

    pub(super) fn record_serial_replay(
        &mut self,
        node: &SearchNode,
        dual_cutoff_active: bool,
        lp_out: &NodeLpOut,
        work_before: u64,
    ) {
        let Some(ref mut rec) = self.replay else {
            return;
        };
        let node_work = crate::work::current().saturating_sub(work_before);
        let has_rc_fix_delta = node.bound_changes.iter().any(|bc| bc.from_rc_fix);
        rec.record_node_lp(&NodeLpRecordInput {
            worker: 0,
            node_id: node.id.0,
            parent_id: node.parent_id.map(|p| p.0),
            depth: node.depth,
            incumbent_min_obj: self.inc.min_obj,
            dual_cutoff_active,
            has_rc_fix_delta,
            lp: &self.lp,
            base_lb: &self.replay_base_lb,
            base_ub: &self.replay_base_ub,
            node_lb: &self.node_lb,
            node_ub: &self.node_ub,
            lp_status: lp_out.sol.status,
            lp_iters: lp_out.iters,
            lp_obj: lp_out.sol.obj_value,
            work_units: crate::work::current(),
            node_work,
            farkas_ray: lp_out.sol.farkas_ray.as_deref(),
        });
    }

    pub(super) fn record_virtual_slot_replay(&mut self, outcome: &mut VirtualSlotOutcome) {
        if self.replay.is_none() {
            return;
        }
        let mut prev_replay_id = None;
        for (step_idx, step) in outcome.steps.iter_mut().enumerate() {
            let Some(snap) = step.replay.as_deref() else {
                continue;
            };
            let Some(rid) = self.record_worker_replay(
                outcome.slot_idx as u32,
                outcome.start_node_id,
                step_idx,
                prev_replay_id,
                snap,
            ) else {
                continue;
            };
            prev_replay_id = Some(rid);
            if let SlotStepKind::Optimal {
                outcome: OptimalStepOutcome::Branched(sibling),
                ..
            } = &mut step.kind
            {
                sibling.parent_id = Some(NodeId(rid));
            }
        }
        if let (Some(rid), Some(carry)) = (prev_replay_id, outcome.carry_next.as_mut()) {
            carry.parent_id = Some(NodeId(rid));
        }
    }

    pub(super) fn record_worker_replay(
        &mut self,
        worker: u32,
        start_node_id: NodeId,
        step_idx: usize,
        prev_replay_id: Option<u64>,
        snap: &WorkerReplaySnap,
    ) -> Option<u64> {
        let rec = self.replay.as_mut()?;
        let node_id = if step_idx == 0 {
            start_node_id.0
        } else {
            rec.alloc_virtual_node_id()
        };
        let parent_id = if step_idx == 0 {
            snap.parent_id.map(|p| p.0)
        } else {
            prev_replay_id
        };
        rec.record_node_lp(&NodeLpRecordInput {
            worker,
            node_id,
            parent_id,
            depth: snap.depth,
            incumbent_min_obj: self.inc.min_obj,
            dual_cutoff_active: snap.dual_cutoff_active,
            has_rc_fix_delta: snap.has_rc_fix_delta,
            lp: &self.lp,
            base_lb: &self.replay_base_lb,
            base_ub: &self.replay_base_ub,
            node_lb: &snap.node_lb,
            node_ub: &snap.node_ub,
            lp_status: snap.lp_status,
            lp_iters: snap.lp_iters,
            lp_obj: snap.lp_obj,
            work_units: crate::work::current(),
            node_work: snap.step_work,
            farkas_ray: snap.farkas_ray.as_deref(),
        });
        Some(node_id)
    }
}
